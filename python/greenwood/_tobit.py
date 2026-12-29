r"""Tobit regression: a linear model for a response censored at a lower limit, an upper one, or
both.

The latent response is $y^* = x^\top \beta + \sigma \varepsilon$, with a standard normal or
logistic error, and only $y = \min(\max(y^*, a), b)$ is observed. The likelihood is the
location-scale one of the AFT models, on the response itself rather than its log, so the fit reuses
their row terms and Newton-Raphson.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.stats import logistic, norm

from ._backends import to_dataframe
from ._cox import DesignSpec, _design_matrix_spec
from ._ingest import as_1d, missing_mask
from ._outcome import _column_getter, split_formula  # pyright: ignore[reportPrivateUsage]
from ._parametric import _newton_maximize, _row_pieces  # pyright: ignore[reportPrivateUsage]
from ._repr import dropped_note

Array = npt.NDArray[Any]

__all__ = ["Tobit"]

# The AFT error names of the two Tobit distributions.
_ERRORS = {"gaussian": "lognormal", "logistic": "loglogistic"}


def _tobit_terms(
    theta: Array, x: Array, y: Array, code: Array, w: Array, dist: str
) -> tuple[float, Array, Array]:
    """Log-likelihood of the Tobit model with its gradient and Hessian in `(beta, log sigma)`.

    `y` holds each row's value, or the limit it's censored at. `code` is 1 for an exact row, 2 for
    one censored at the lower limit, and 0 for one censored at the upper limit. The density is on
    the scale of the response, so exact rows carry the Jacobian `-log(sigma)`.
    """
    p = x.shape[1]
    s = float(theta[p])
    sigma = np.exp(s)
    z = (y - x @ theta[:p]) / sigma
    g, g1, _, g11, _, _ = _row_pieces(_ERRORS[dist], z, z, code)
    exact = (code == 1).astype(float)
    loglik = float(np.sum(w * g) - s * np.sum(w * exact))
    if not np.isfinite(loglik):
        return -np.inf, np.zeros(0), np.zeros((0, 0))
    b = g1 * z
    gradient = np.append(x.T @ (-w * g1 / sigma), -np.sum(w * b) - np.sum(w * exact))
    h_bb = (x * (w * g11 / sigma**2)[:, None]).T @ x
    h_bs = x.T @ (w * (g11 * z + g1) / sigma)
    h_ss = float(np.sum(w * (g11 * z**2 + b)))
    hessian = np.block([[h_bb, h_bs[:, None]], [h_bs[None, :], np.array([[h_ss]])]])
    return loglik, gradient, hessian


def _cdf(dist: str, z: Array) -> Array:
    return norm.cdf(z) if dist == "gaussian" else logistic.cdf(z)


def _partial_mean(dist: str, z: Array) -> Array:
    r"""$H(z)$ with $\int_\alpha^\beta u f(u) du = H(\beta) - H(\alpha)$ for the standard error.

    For the normal, $H(z) = -\phi(z)$. For the logistic, $H(z) = z F(z) - \log(1 + e^z)$, which
    is 0 at both infinities and is computed from the tail on the side of `z`.
    """
    if dist == "gaussian":
        return -norm.pdf(z)
    with np.errstate(invalid="ignore", over="ignore"):
        upper = -z * logistic.cdf(-z) - np.log1p(np.exp(-z))
        lower = z * logistic.cdf(z) - np.log1p(np.exp(z))
    return np.where(np.isinf(z), 0.0, np.where(z > 0, upper, lower))


def _censored_mean(dist: str, mu: Array, sigma: float, left: float, right: float) -> Array:
    r"""The mean of the observed response, $E[\min(\max(y^*, a), b)]$, at locations `mu`."""
    alpha = (left - mu) / sigma
    beta = (right - mu) / sigma
    f_alpha = _cdf(dist, alpha)
    f_beta = _cdf(dist, beta)
    below = left * f_alpha if np.isfinite(left) else np.zeros_like(mu)
    above = right * (1.0 - f_beta) if np.isfinite(right) else np.zeros_like(mu)
    inside = mu * (f_beta - f_alpha) + sigma * (
        _partial_mean(dist, beta) - _partial_mean(dist, alpha)
    )
    return below + above + inside


def _read_column(data: Any, name: str) -> Array:
    if data is None:
        raise ValueError(f"The column name {name!r} needs the `data` argument.")
    return as_1d(_column_getter(data, [name])(name))


def _as_float(values: Any, what: str) -> Array:
    arr = as_1d(values)
    missing = missing_mask(arr)
    out = np.full(arr.shape[0], np.nan)
    try:
        out[~missing] = np.asarray(arr[~missing], dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"`{what}` must be numeric.") from error
    return out


class Tobit:
    r"""Tobit regression for a censored continuous response.

    A Tobit model is a linear regression for a response that's only seen within limits. A
    measurement below an assay's limit of detection, for instance, is recorded at the limit. The
    model says the response comes from a latent $y^* = x^\top \beta + \sigma \varepsilon$, with a
    standard normal (or logistic) error $\varepsilon$, and that only
    $y = \min(\max(y^*, a), b)$ is observed, for a lower limit $a$ and an upper limit $b$.

    Each coefficient is the change in the latent response for a unit change in its covariate. That
    is the effect on the response without the limits, not on the observed values, which the limits
    pull in. `predict(type="mean")` gives the mean of the observed response.

    Parameters
    ----------
    left
        The lower limit. A value at or below it is censored there. The default is `0.0`. Use
        `-np.inf` for no lower limit.
    right
        The upper limit. A value at or above it is censored there. The default is `np.inf`, no
        upper limit.
    dist
        The error distribution: `"gaussian"` (the default) or `"logistic"`.
    conf_level
        Confidence level for the coefficient intervals. The default is `0.95`.

    Returns
    -------
    Tobit
        An unfitted estimator. Call `fit()` to estimate it.

    Details
    -------
    A row at or below `left` adds $\log F((a - x^\top \beta) / \sigma)$ to the log-likelihood, a
    row at or above `right` adds $\log(1 - F((b - x^\top \beta) / \sigma))$, and any other row
    adds the log density $\log f((y - x^\top \beta) / \sigma) - \log \sigma$, where $F$ and $f$
    are the error's distribution and density functions. The likelihood is maximized by
    Newton-Raphson in the coefficients and $\log \sigma$, starting from least squares. The standard
    errors come from the inverse of the observed information.

    Examples
    --------
    Ten patients in each of two arms have a lab value with a lower limit of detection of 8. Values
    at the limit are only known to lie at or below it:

    ```{python}
    import polars as pl
    import greenwood as gw

    lab = pl.DataFrame({
        "arm": ["A"] * 10 + ["B"] * 10,
        "value": [8.0, 8.0, 8.0, 8.0, 8.9, 9.5, 9.9, 10.3, 11.0, 11.2,
                  8.0, 9.2, 9.9, 10.0, 10.6, 10.6, 11.3, 11.8, 12.9, 13.0],
    })

    gw.Tobit(left=8.0).fit("value ~ arm", data=lab)
    ```
    """

    def __init__(
        self,
        *,
        left: float = 0.0,
        right: float = np.inf,
        dist: str = "gaussian",
        conf_level: float = 0.95,
    ) -> None:
        if dist not in _ERRORS:
            raise ValueError(f"dist must be 'gaussian' or 'logistic', got {dist!r}.")
        left = float(left)
        right = float(right)
        if np.isnan(left) or np.isnan(right) or not left < right:
            raise ValueError(f"left must be below right, got left={left} and right={right}.")
        if not 0.0 < conf_level < 1.0:
            raise ValueError(f"conf_level must be in (0, 1), got {conf_level}.")
        self.left = left
        self.right = right
        self.dist = dist
        self.conf_level = conf_level
        self.coef_: Array | None = None

    def __repr__(self) -> str:
        if self.coef_ is None:
            return (
                f"Tobit(left={self.left}, right={self.right}, dist={self.dist!r}, "
                f"conf_level={self.conf_level}) <unfitted>"
            )
        from ._repr import align_table, fixed, num

        rows = [
            [num(c), num(se), fixed(z, 3), num(p)]
            for c, se, z, p in zip(self.coef_, self.std_error_, self.z_, self.p_value_, strict=True)
        ]
        table = align_table(["coef", "se(coef)", "z", "p"], rows, list(self.term_names_))
        return "\n".join(
            [
                f"Tobit (censored regression, dist={self.dist!r}, "
                f"left={num(self.left)}, right={num(self.right)})",
                "",
                table,
                "",
                f"Scale = {num(self.scale_)} (se of log(scale) = {num(self.log_scale_se_)})",
                f"n = {self.n_} ({self.n_left_} left-censored, {self.n_uncensored_} uncensored, "
                f"{self.n_right_} right-censored){dropped_note(self)}",
                f"Log-likelihood = {num(self.loglik_)}",
            ]
        )

    def fit(
        self,
        response: Any,
        covariates: Any = None,
        *,
        data: Any = None,
        weights: Any = None,
    ) -> Tobit:
        r"""Fit the Tobit model.

        Parameters
        ----------
        response
            The response: a formula such as `"value ~ arm + age"` whose left side names a column of
            `data`, a column name, or an array of values. A formula's right side sets
            `covariates`. Values at or below `left` and at or above `right` are censored at the
            limit.
        covariates
            The covariates: a formula's right side (e.g., `"arm + age"`), a list of column names in
            `data`, a dataframe, or a 2-D array. The default, `None`, fits an intercept alone. An
            intercept is always added.
        data
            A data frame (pandas, Polars, PyArrow, ...) holding the columns named by `response`,
            `covariates`, and `weights`.
        weights
            Case weights: a column name in `data` or an array. The default is no weights.

        Returns
        -------
        Tobit
            The fitted estimator, with the coefficients (`coef_`, `std_error_`{.gd-no-link}, `z_`,
            `p_value_`, `conf_low_`{.gd-no-link}, `conf_high_`{.gd-no-link}), the scale (`scale_`
            and `log_scale_se_`), the variance of the coefficients and the log scale (`vcov_`), the
            log-likelihood (`loglik_`, `aic_`, `bic_`), and the counts (`n_`, `n_left_`,
            `n_uncensored_`, `n_right_`). Rows with a missing response, covariate, or weight are
            dropped, and `n_dropped_` counts them.

        Examples
        --------
        Fit a Tobit model to a lab value with a lower limit of detection of 8:

        ```{python}
        import polars as pl
        import greenwood as gw

        lab = pl.DataFrame({
            "arm": ["A"] * 10 + ["B"] * 10,
            "value": [8.0, 8.0, 8.0, 8.0, 8.9, 9.5, 9.9, 10.3, 11.0, 11.2,
                      8.0, 9.2, 9.9, 10.0, 10.6, 10.6, 11.3, 11.8, 12.9, 13.0],
        })

        fit = gw.Tobit(left=8.0).fit("value ~ arm", data=lab)
        fit.to_frame()
        ```
        """
        if isinstance(response, str) and "~" in response:
            lhs, rhs = split_formula(response)
            if not lhs:
                raise ValueError(f"The formula {response!r} has no response.")
            if covariates is not None and rhs is not None:
                raise ValueError("Give the covariates in the formula or in `covariates`, not both.")
            if rhs is not None:
                covariates = rhs
            y = _as_float(_read_column(data, lhs), "response")
        elif isinstance(response, str):
            y = _as_float(_read_column(data, response), "response")
        else:
            y = _as_float(response, "response")
        n_input = y.shape[0]

        if weights is None:
            w = np.ones(n_input)
        elif isinstance(weights, str):
            w = _as_float(_read_column(data, weights), "weights")
        else:
            w = _as_float(weights, "weights")
        if w.shape[0] != n_input:
            raise ValueError("`weights` must have one value per row of the response.")

        if covariates is None:
            design = np.zeros((n_input, 0))
            cov_names: list[str] = []
            spec: DesignSpec | None = None
        else:
            if isinstance(covariates, (list, tuple)):
                import narwhals as nw  # pyright: ignore[reportMissingImports]

                names = [str(c) for c in covariates]  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
                if data is None:
                    raise ValueError("A list of covariate names needs the `data` argument.")
                covariates = nw.from_native(data).lazy().select(names).collect().to_native()
            design, cov_names, spec = _design_matrix_spec(covariates, data)
            if design.shape[0] != n_input:
                raise ValueError("Covariates and response must have the same number of rows.")

        keep = ~np.isnan(y) & ~np.isnan(w) & ~np.isnan(design).any(axis=1)
        if np.any(w[keep] < 0) or not np.all(np.isfinite(w[keep])):
            raise ValueError("`weights` must be finite and non-negative.")
        y, w, design = y[keep], w[keep], design[keep]
        if y.shape[0] == 0:
            raise ValueError("No complete rows to fit.")

        code = np.where(y <= self.left, 2, np.where(y >= self.right, 0, 1))
        y_fit = np.where(code == 2, self.left, np.where(code == 0, self.right, y))
        if not np.any((code == 1) & (w > 0)):
            raise ValueError("A Tobit model needs at least one value between the limits.")
        x = np.column_stack([np.ones(y.shape[0]), design])
        n_coef = x.shape[1]

        sqrt_w = np.sqrt(w)
        beta, *_ = np.linalg.lstsq(x * sqrt_w[:, None], y_fit * sqrt_w, rcond=None)
        spread = float(np.sqrt(np.sum(w * (y_fit - x @ beta) ** 2) / np.sum(w)))
        theta0 = np.append(np.asarray(beta, dtype=float), np.log(max(spread, 1e-3)))
        theta, loglik, info, converged = _newton_maximize(
            theta0, lambda th: _tobit_terms(th, x, y_fit, code, w, self.dist)
        )
        if not converged:
            import warnings

            warnings.warn("The Tobit fit didn't converge.", stacklevel=2)
        vcov = np.linalg.inv((info + info.T) / 2.0)

        self._x = x
        self._spec = spec
        self.term_names_ = ["(Intercept)", *cov_names]
        self.coef_ = theta[:n_coef]
        self.vcov_ = vcov
        self.std_error_ = np.sqrt(np.clip(np.diag(vcov)[:n_coef], 0.0, None))
        self.scale_ = float(np.exp(theta[n_coef]))
        self.log_scale_se_ = float(np.sqrt(max(vcov[n_coef, n_coef], 0.0)))
        self.scale_se_ = self.scale_ * self.log_scale_se_
        self.loglik_ = loglik
        n_params = n_coef + 1
        self.aic_ = -2.0 * loglik + 2.0 * n_params
        self.bic_ = -2.0 * loglik + np.log(y.shape[0]) * n_params
        self.n_ = int(y.shape[0])
        self.n_dropped_ = n_input - self.n_
        self.n_left_ = int(np.sum(code == 2))
        self.n_right_ = int(np.sum(code == 0))
        self.n_uncensored_ = int(np.sum(code == 1))

        z = float(norm.ppf(1.0 - (1.0 - self.conf_level) / 2.0))
        self.z_ = self.coef_ / self.std_error_
        self.p_value_ = 2.0 * norm.sf(np.abs(self.z_))
        self.conf_low_ = self.coef_ - z * self.std_error_
        self.conf_high_ = self.coef_ + z * self.std_error_
        return self

    def _fitted(self) -> Array:
        if self.coef_ is None:
            raise RuntimeError("Call fit() first.")
        return self.coef_

    def _design(self, newdata: Any) -> Array:
        if newdata is None:
            return self._x
        if self._spec is None:
            import narwhals as nw  # pyright: ignore[reportMissingImports]

            n = (
                newdata.shape[0]
                if isinstance(newdata, np.ndarray)
                else len(nw.from_native(newdata, eager_only=True))
            )
            return np.ones((n, 1))
        design = self._spec.transform(newdata)
        return np.column_stack([np.ones(design.shape[0]), design])

    def predict(self, newdata: Any = None, *, type: str = "lp") -> Array:
        r"""Predict the latent or the observed mean response.

        Parameters
        ----------
        newdata
            The covariates to predict for, in the form the model was fit with (a dataframe for a
            formula or a list of names, or a 2-D array). The default, `None`, predicts for the rows
            the model was fit to.
        type
            `"lp"` (the default) for the linear predictor $x^\top \beta$, the mean of the latent
            response. `"mean"` for the mean of the observed response, which the limits pull in:
            $a F(\alpha) + b (1 - F(\beta)) + \mu (F(\beta) - F(\alpha)) + \sigma \int_\alpha^\beta
            u f(u) du$, with $\mu = x^\top \beta$, $\alpha = (a - \mu) / \sigma$, and
            $\beta = (b - \mu) / \sigma$.

        Returns
        -------
        numpy.ndarray
            One prediction per row.

        Examples
        --------
        ```{python}
        import polars as pl
        import greenwood as gw

        lab = pl.DataFrame({
            "arm": ["A"] * 10 + ["B"] * 10,
            "value": [8.0, 8.0, 8.0, 8.0, 8.9, 9.5, 9.9, 10.3, 11.0, 11.2,
                      8.0, 9.2, 9.9, 10.0, 10.6, 10.6, 11.3, 11.8, 12.9, 13.0],
        })
        fit = gw.Tobit(left=8.0).fit("value ~ arm", data=lab)

        arms = pl.DataFrame({"arm": ["A", "B"]})
        fit.predict(arms), fit.predict(arms, type="mean")
        ```
        """
        coef = self._fitted()
        if type not in ("lp", "mean"):
            raise ValueError(f"type must be 'lp' or 'mean', got {type!r}.")
        mu = self._design(newdata) @ coef
        if type == "lp":
            return mu
        return _censored_mean(self.dist, mu, self.scale_, self.left, self.right)

    def to_frame(self, *, format: str | None = None) -> Any:
        """Return the coefficient table as a DataFrame.

        Parameters
        ----------
        format
            Output format: `None` (default), `"pandas"`, `"polars"`, or `"pyarrow"`. When `None`, a
            backend is auto-detected (Polars, then Pandas, then PyArrow).

        Returns
        -------
        pandas.DataFrame, polars.DataFrame, or pyarrow.Table
            One row per coefficient, including the intercept, with the columns `term`, `estimate`,
            `std_error`, `statistic`, `p_value`, `conf_low`, and `conf_high`.

        Examples
        --------
        ```{python}
        import polars as pl
        import greenwood as gw

        lab = pl.DataFrame({
            "arm": ["A"] * 10 + ["B"] * 10,
            "value": [8.0, 8.0, 8.0, 8.0, 8.9, 9.5, 9.9, 10.3, 11.0, 11.2,
                      8.0, 9.2, 9.9, 10.0, 10.6, 10.6, 11.3, 11.8, 12.9, 13.0],
        })
        gw.Tobit(left=8.0).fit("value ~ arm", data=lab).to_frame(format="polars")
        ```
        """
        self._fitted()
        return to_dataframe(
            {
                "term": self.term_names_,
                "estimate": self.coef_,
                "std_error": self.std_error_,
                "statistic": self.z_,
                "p_value": self.p_value_,
                "conf_low": self.conf_low_,
                "conf_high": self.conf_high_,
            },
            format=format,
        )


def _tidy_tobit(model: Tobit, *, format: str | None = None, **_: Any) -> Any:
    return model.to_frame(format=format)


def _glance_tobit(model: Tobit, *, format: str | None = None, **_: Any) -> Any:
    model._fitted()  # pyright: ignore[reportPrivateUsage]
    return to_dataframe(
        {
            "dist": [model.dist],
            "left": [model.left],
            "right": [model.right],
            "n": [model.n_],
            "n_left": [model.n_left_],
            "n_uncensored": [model.n_uncensored_],
            "n_right": [model.n_right_],
            "scale": [model.scale_],
            "loglik": [model.loglik_],
            "aic": [model.aic_],
            "bic": [model.bic_],
        },
        format=format,
    )


def _register_adapters() -> None:
    from .summaries import register_glance, register_tidier

    register_tidier("greenwood._tobit.Tobit", _tidy_tobit)
    register_glance("greenwood._tobit.Tobit", _glance_tobit)


_register_adapters()
