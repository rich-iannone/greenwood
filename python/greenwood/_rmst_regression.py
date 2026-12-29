r"""Regression models for the restricted mean survival time.

The restricted mean survival time (RMST) up to a horizon $\tau$ is the mean of $\min(T, \tau)$,
the area under the survival curve from 0 to $\tau$. `RMSTRegression` models it given covariates,
with an identity link (each coefficient is a difference in RMST) or a log link (each exponentiated
coefficient is a ratio). The restricted mean time lost (RMTL), $\tau$ minus the RMST, can be
modeled instead.

Two methods are offered. Inverse probability of censoring weighting (IPCW, Tian, Zhao, and Wei,
2014) fits a weighted regression to the rows whose restricted time is known, with each weighted by
the inverse of a Kaplan-Meier estimate of the censoring distribution. The pseudo-value method
(Andersen, Hansen, and Klein, 2004) replaces every row's restricted time by its jackknife
pseudo-value from the Kaplan-Meier RMST and fits a generalized estimating equation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from scipy.stats import norm

from ._backends import to_dataframe
from ._cox import _design_matrix_spec, _missing_mask, _to_labels
from ._outcome import bind_fit_inputs
from ._repr import dropped_note

if TYPE_CHECKING:
    from ._cox import DesignSpec
    from ._outcome import Outcome
    from ._surv import Surv

__all__ = ["RMSTRegression"]

Array = npt.NDArray[Any]

_METHODS = ("ipcw", "pseudo")
_LINKS = ("identity", "log")
_ESTIMANDS = ("rmst", "rmtl")


def _censoring_weights(time: Array, event: Array, group: Array) -> Array:
    r"""The IPCW weights $\delta_i / \hat G(y_i)$ within each censoring group.

    `time` and `event` are already restricted to $\tau$, so a row that reaches $\tau$ counts as an
    event. $\hat G$ is the Kaplan-Meier curve of the censoring times in the row's group, taken at
    the row's own time, so it includes the censorings tied with it.
    """
    weights = np.zeros(time.shape[0])
    for level in np.unique(group):
        rows = np.flatnonzero(group == level)
        t = time[rows]
        censored = ~event[rows]
        grid = np.unique(t)
        at_risk = t.shape[0] - np.searchsorted(np.sort(t), grid, side="left")
        n_censored = np.bincount(np.searchsorted(grid, t[censored]), minlength=grid.shape[0])
        curve = np.cumprod(1.0 - n_censored / at_risk)
        g = curve[np.searchsorted(grid, t)]
        weights[rows] = np.where(event[rows], 1.0 / np.where(event[rows], g, 1.0), 0.0)
    return weights


def _ipcw_meat(x: Array, score: Array, time: Array, event: Array, group: Array) -> Array:
    r"""The middle of the IPCW sandwich, with the influence of the estimated censoring curves.

    Within each group, row $i$'s influence is
    $\kappa_i = s_i + (1 - \delta_i) S_i / R_i - \sum_{y_j \le y_i} (1 - \delta_j) S_j / R_j^2$,
    where $s_i$ is its score, $S_i$ the sum of the scores of the rows with $y_j \ge y_i$, and $R_i$
    the number of them.
    """
    p = x.shape[1]
    meat = np.zeros((p, p))
    for level in np.unique(group):
        rows = np.flatnonzero(group == level)
        order = rows[np.argsort(time[rows], kind="stable")]
        t = time[order]
        s = score[order]
        m = t.shape[0]
        first = np.searchsorted(t, t, side="left")
        last = np.searchsorted(t, t, side="right") - 1
        tail = np.cumsum(s[::-1], axis=0)[::-1]
        at_risk = (m - first).astype(float)
        upper = tail[first]
        censored = (~event[order]).astype(float)[:, None]
        second = upper * censored / at_risk[:, None]
        third = np.cumsum(second / at_risk[:, None], axis=0)[last]
        kappa = s + second - third
        meat += kappa.T @ kappa
    return meat


def _fit_log_link(
    x: Array, y: Array, w: Array, *, gauss_newton: bool, max_iter: int = 200
) -> tuple[Array, bool]:
    r"""Solve a log-link estimating equation by Newton steps with step halving.

    With `gauss_newton=False` it's the quasi-Poisson equation $\sum_i w_i x_i (y_i - \mu_i) = 0$,
    the IPCW one. With `gauss_newton=True` it's the Gaussian one with a log link,
    $\sum_i \mu_i x_i (y_i - \mu_i) = 0$, the pseudo-value one. Both start from the mean.
    """
    mean = float(np.sum(w * y) / np.sum(w))
    if not mean > 0.0:
        raise ValueError("A log link needs a positive mean response.")
    beta = np.zeros(x.shape[1])
    beta[0] = np.log(mean)

    def objective(b: Array) -> float:
        eta = x @ b
        if gauss_newton:
            return float(-np.sum(w * (y - np.exp(eta)) ** 2))
        return float(np.sum(w * (y * eta - np.exp(eta))))

    current = objective(beta)
    for _ in range(max_iter):
        mu = np.exp(x @ beta)
        if gauss_newton:
            gradient = x.T @ (w * mu * (y - mu))
            info = (x * (w * mu**2)[:, None]).T @ x
        else:
            gradient = x.T @ (w * (y - mu))
            info = (x * (w * mu)[:, None]).T @ x
        step = np.linalg.solve(info, gradient)
        size = 1.0
        while True:
            trial = beta + size * step
            value = objective(trial)
            if np.isfinite(value) and value >= current - 1e-12 * abs(current):
                break
            size /= 2.0
            if size < 1e-10:
                return beta, True
        beta, current = trial, value
        if np.max(np.abs(size * step)) < 1e-12 * max(1.0, float(np.max(np.abs(beta)))):
            return beta, True
    return beta, False


def _km_rmst_pseudo(time: Array, event: Array, tau: float) -> tuple[float, Array]:
    r"""The Kaplan-Meier RMST up to $\tau$ and each row's infinitesimal-jackknife pseudo-value.

    Row $i$'s influence on the RMST is
    $\sum_{t_j \le y_i} a_j W_j - \delta_i [y_i \le \tau] b_{j(i)} W_{j(i)}$, over the distinct
    event times $t_j \le \tau$, with $a_j = d_j / (n_j (n_j - d_j))$, $b_j = 1 / (n_j - d_j)$, and
    $W_j = \int_{t_j}^\tau S(t) dt$. Its pseudo-value is the RMST plus $n$ times its influence.
    """
    n = time.shape[0]
    sorted_time = np.sort(time)
    grid = np.unique(time[event & (time <= tau)])
    at_risk = (n - np.searchsorted(sorted_time, grid, side="left")).astype(float)
    deaths = np.bincount(
        np.searchsorted(grid, time[event & (time <= tau)]), minlength=grid.shape[0]
    ).astype(float)
    surv = np.cumprod(1.0 - deaths / at_risk)
    edges = np.append(grid, tau)
    pieces = surv * np.diff(edges)
    rmst = float((grid[0] if grid.shape[0] else tau) + np.sum(pieces))
    after = np.cumsum(pieces[::-1])[::-1]
    survivors = at_risk - deaths
    safe = np.where(survivors > 0.0, survivors, 1.0)
    a = np.where(survivors > 0.0, deaths / (at_risk * safe), 0.0)
    b = np.where(survivors > 0.0, 1.0 / safe, 0.0)
    risk_part = np.append(0.0, np.cumsum(a * after))[np.searchsorted(grid, time, side="right")]
    own = np.zeros(n)
    counted = event & (time <= tau)
    j = np.searchsorted(grid, time[counted])
    own[counted] = b[j] * after[j]
    return rmst, rmst + n * (risk_part - own)


class RMSTRegression:
    r"""Regression for the restricted mean survival time.

    The restricted mean survival time (RMST) up to a horizon $\tau$ is the mean of
    $\min(T, \tau)$, the area under the survival curve from 0 to $\tau$. `RMSTRegression` models
    it given covariates, $g(\mathrm{E}[\min(T, \tau) \mid x]) = x^\top \beta$. With the identity
    link each coefficient is a difference in RMST, in the units of time. With the log link each
    exponentiated coefficient is a ratio of RMSTs. The model needs no proportional hazards, so it
    suits curves that cross.

    The restricted mean time lost (RMTL), $\tau$ minus the RMST, can be modeled instead with
    `estimand="rmtl"`.

    Parameters
    ----------
    tau
        The horizon, a positive time no later than the largest time in the data.
    method
        `"ipcw"` (the default) for inverse probability of censoring weighting, or `"pseudo"` for
        pseudo-values with a generalized estimating equation.
    link
        `"identity"` (the default) or `"log"`.
    estimand
        `"rmst"` (the default) for the restricted mean survival time, or `"rmtl"` for the
        restricted mean time lost.
    conf_level
        Confidence level for the coefficient intervals. The default is `0.95`.

    Returns
    -------
    RMSTRegression
        An unfitted estimator. Call `fit()` to estimate it.

    Details
    -------
    Each row's restricted time is $y_i = \min(T_i, \tau)$. It's known for a row with an event
    before $\tau$ and for one still followed at $\tau$, and those rows have $\delta_i = 1$. It's
    unknown for a row censored before $\tau$.

    With `method="ipcw"`, the rows with $\delta_i = 1$ are weighted by $1 / \hat G(y_i)$, where
    $\hat G$ is the Kaplan-Meier estimate of the censoring distribution, and the rest get no
    weight. The coefficients solve $\sum_i w_i x_i (y_i - \mu_i) = 0$, which is weighted least
    squares for the identity link. The standard errors come from a sandwich that includes the
    uncertainty in $\hat G$. `censoring_strata=` in `fit()` estimates $\hat G$ within each
    stratum, which is needed when censoring differs between the groups, as it often does between
    the arms of a trial.

    With `method="pseudo"`, each row's restricted time is replaced by its pseudo-value
    $\hat\mu + n (\partial \hat\mu / \partial w_i)$, from the influence of the row on the
    Kaplan-Meier RMST $\hat\mu$. The pseudo-values are regressed with a generalized estimating
    equation under independence, Gaussian with the chosen link, and the standard errors are the
    robust (sandwich) ones.

    Examples
    --------
    The RMST up to 350 days in the lung data, by sex and age:

    ```{python}
    import greenwood as gw

    lung = gw.load_dataset("lung", backend="polars")

    gw.RMSTRegression(tau=350).fit("Surv(time, status) ~ sex + age", data=lung)
    ```
    """

    def __init__(
        self,
        *,
        tau: float,
        method: str = "ipcw",
        link: str = "identity",
        estimand: str = "rmst",
        conf_level: float = 0.95,
    ) -> None:
        tau = float(tau)
        if not (np.isfinite(tau) and tau > 0.0):
            raise ValueError(f"tau must be a positive number, got {tau}.")
        if method not in _METHODS:
            raise ValueError(f"method must be 'ipcw' or 'pseudo', got {method!r}.")
        if link not in _LINKS:
            raise ValueError(f"link must be 'identity' or 'log', got {link!r}.")
        if estimand not in _ESTIMANDS:
            raise ValueError(f"estimand must be 'rmst' or 'rmtl', got {estimand!r}.")
        if not 0.0 < conf_level < 1.0:
            raise ValueError(f"conf_level must be in (0, 1), got {conf_level}.")
        self.tau = tau
        self.method = method
        self.link = link
        self.estimand = estimand
        self.conf_level = conf_level
        self.coef_: Array | None = None

    def __repr__(self) -> str:
        if self.coef_ is None:
            return (
                f"RMSTRegression(tau={self.tau:g}, method={self.method!r}, "
                f"link={self.link!r}, estimand={self.estimand!r}) <unfitted>"
            )
        from ._repr import align_table, fixed, num

        rows = [
            [num(c), num(se), fixed(z, 3), num(p)]
            for c, se, z, p in zip(self.coef_, self.std_error_, self.z_, self.p_value_, strict=True)
        ]
        table = align_table(["coef", "se(coef)", "z", "p"], rows, list(self.term_names_))
        method = "IPCW" if self.method == "ipcw" else "pseudo-values"
        lines = [
            f"RMSTRegression ({self.estimand.upper()} at tau = {num(self.tau)}, {method}, "
            f"{self.link} link)",
            "",
            table,
            "",
            f"n = {self.n_}, events = {self.n_event_}{dropped_note(self)}",
        ]
        if self.method == "ipcw":
            k = self.n_censoring_strata_
            lines.append(
                "Censoring weights from one Kaplan-Meier curve"
                if k == 1
                else f"Censoring weights from a Kaplan-Meier curve in each of {k} strata"
            )
        return "\n".join(lines)

    def fit(
        self,
        surv: Surv | Outcome | str,
        covariates: Any = None,
        *,
        data: Any = None,
        censoring_strata: Any = None,
    ) -> RMSTRegression:
        r"""Fit the RMST regression.

        Parameters
        ----------
        surv
            A right-censored `Surv` response, built with `gw.Surv(time=..., event=...)`. An
            `Outcome` or a formula string such as `'Surv(time, status == 2) ~ arm + age'` is also
            accepted, with its columns read from `data`. The right-hand side sets `covariates`.
        covariates
            A dataframe (pandas or polars), a 2-D array, a formula string (e.g., `"arm + age"`)
            evaluated against `data`, or a list of column names in `data`. The default, `None`,
            fits an intercept alone. An intercept is always added.
        data
            A data frame (pandas, Polars, PyArrow, DuckDB, a lazy frame, ...) holding the columns
            named by the response, `covariates`, and `censoring_strata`. When `surv`{.gd-no-link}
            is an `Outcome` or a formula, rows with a missing value in any column used are dropped
            before fitting.
        censoring_strata
            For `method="ipcw"`, the groups within which the censoring distribution is estimated:
            a column name in `data` or an array. The default, `None`, uses one curve for every row.

        Returns
        -------
        RMSTRegression
            The fitted estimator, with the coefficients (`coef_`, `std_error_`{.gd-no-link}, `z_`,
            `p_value_`, `conf_low_`{.gd-no-link}, `conf_high_`{.gd-no-link}), their variance
            (`vcov_`), and the counts (`n_`, `n_event_`, `n_dropped_`). An IPCW fit keeps its
            weights in `weights_` and a pseudo-value fit its pseudo-values in `pseudo_values_`.

        Examples
        --------
        In the lung data, the censoring weights can come from a curve for each sex:

        ```{python}
        import greenwood as gw

        lung = gw.load_dataset("lung", backend="polars")

        fit = gw.RMSTRegression(tau=350).fit(
            "Surv(time, status) ~ sex + age", data=lung, censoring_strata="sex"
        )
        fit.to_frame()
        ```
        """
        if censoring_strata is not None and self.method == "pseudo":
            raise ValueError("censoring_strata is only used with method='ipcw'.")
        bound = bind_fit_inputs(
            surv,
            data=data,
            designs={"covariates": covariates},
            labels={"censoring_strata": censoring_strata},
            rhs_to="covariates",
            estimator="RMSTRegression",
        )
        surv = bound.surv
        covariates = bound.designs["covariates"]
        data = bound.data
        strata = bound.labels["censoring_strata"]

        from ._surv import CensoringType

        if surv.type is not CensoringType.RIGHT:
            raise NotImplementedError(
                f"RMSTRegression supports right-censored responses, not {surv.type.value!r}."
            )
        n_input = surv.n
        if covariates is None:
            design = np.zeros((n_input, 0))
            cov_names: list[str] = []
            spec: DesignSpec | None = None
        else:
            design, cov_names, spec = _design_matrix_spec(covariates, data)
            if design.shape[0] != n_input:
                raise ValueError("Covariates and response must have the same number of rows.")
        labels = (
            np.zeros(n_input, dtype=object)
            if strata is None
            else _to_labels(strata, n_input, "censoring_strata")
        )

        time = np.asarray(surv.stop, dtype=float)
        event = np.asarray(surv.event, dtype=bool)
        keep = ~np.isnan(design).any(axis=1) & ~np.isnan(time) & ~_missing_mask(labels)
        design, time, event, labels = design[keep], time[keep], event[keep], labels[keep]
        if time.shape[0] == 0:
            raise ValueError("No complete rows to fit.")
        if np.any(time < 0.0):
            raise ValueError("Survival times must be non-negative.")
        _, group = np.unique(labels.astype(str), return_inverse=True)
        for level in np.unique(group):
            if self.tau > float(np.max(time[group == level])):
                where = "" if strata is None else " in every censoring stratum"
                raise ValueError(
                    f"tau ({self.tau:g}) must be no later than the largest time{where}."
                )

        x = np.column_stack([np.ones(time.shape[0]), design])
        restricted = np.minimum(time, self.tau)
        known = event | (time >= self.tau)

        if self.method == "ipcw":
            weights = _censoring_weights(restricted, known, group)
            response = restricted if self.estimand == "rmst" else self.tau - restricted
            if self.link == "identity":
                xw = x * weights[:, None]
                beta = np.linalg.solve(xw.T @ x, xw.T @ response)
                fitted = x @ beta
                bread = x.T @ x
            else:
                beta, converged = _fit_log_link(x, response, weights, gauss_newton=False)
                self._warn_unconverged(converged)
                fitted = np.exp(x @ beta)
                bread = (x * fitted[:, None]).T @ x
            score = x * (weights * (response - fitted))[:, None]
            meat = _ipcw_meat(x, score, restricted, known, group)
            self.weights_: Array | None = weights
            self.pseudo_values_: Array | None = None
        else:
            _, pseudo = _km_rmst_pseudo(time, event, self.tau)
            response = pseudo if self.estimand == "rmst" else self.tau - pseudo
            ones = np.ones(time.shape[0])
            if self.link == "identity":
                beta = np.linalg.solve(x.T @ x, x.T @ response)
                fitted = x @ beta
                bread = x.T @ x
                score = x * (response - fitted)[:, None]
            else:
                beta, converged = _fit_log_link(x, response, ones, gauss_newton=True)
                self._warn_unconverged(converged)
                fitted = np.exp(x @ beta)
                bread = (x * (fitted**2)[:, None]).T @ x
                score = x * (fitted * (response - fitted))[:, None]
            meat = score.T @ score
            self.weights_ = None
            self.pseudo_values_ = pseudo

        inverse = np.linalg.inv(bread)
        vcov = inverse @ meat @ inverse
        vcov = (vcov + vcov.T) / 2.0

        self._x = x
        self._spec = spec
        self.term_names_ = ["(Intercept)", *cov_names]
        self.coef_ = np.asarray(beta, dtype=float)
        self.vcov_ = vcov
        self.std_error_ = np.sqrt(np.clip(np.diag(vcov), 0.0, None))
        self.n_ = int(time.shape[0])
        self.n_event_ = int(event.sum())
        self.n_dropped_ = bound.n_dropped + n_input - self.n_
        self.n_censoring_strata_ = int(np.unique(group).shape[0])

        z = float(norm.ppf(1.0 - (1.0 - self.conf_level) / 2.0))
        self.z_ = self.coef_ / self.std_error_
        self.p_value_ = 2.0 * norm.sf(np.abs(self.z_))
        self.conf_low_ = self.coef_ - z * self.std_error_
        self.conf_high_ = self.coef_ + z * self.std_error_
        return self

    @staticmethod
    def _warn_unconverged(converged: bool) -> None:
        if not converged:
            import warnings

            warnings.warn("The log-link RMST regression didn't converge.", stacklevel=3)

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

    def predict(self, newdata: Any = None, *, type: str = "response") -> Array:
        r"""Predict the restricted mean or the linear predictor.

        Parameters
        ----------
        newdata
            The covariates to predict for, in the form the model was fit with (a dataframe for a
            formula or a list of names, or a 2-D array). The default, `None`, predicts for the rows
            the model was fit to.
        type
            `"response"` (the default) for the RMST (or the RMTL, with `estimand="rmtl"`) up to
            `tau`, or `"lp"` for the linear predictor $x^\top \beta$. The two are the same with the
            identity link. With the log link the response is $\exp(x^\top \beta)$.

        Returns
        -------
        numpy.ndarray
            One prediction per row.

        Examples
        --------
        ```{python}
        import polars as pl
        import greenwood as gw

        lung = gw.load_dataset("lung", backend="polars")
        fit = gw.RMSTRegression(tau=350, link="log").fit("Surv(time, status) ~ sex", data=lung)

        fit.predict(pl.DataFrame({"sex": [1, 2]}))
        ```
        """
        coef = self._fitted()
        if type not in ("response", "lp"):
            raise ValueError(f"type must be 'response' or 'lp', got {type!r}.")
        eta = self._design(newdata) @ coef
        if type == "lp" or self.link == "identity":
            return eta
        return np.exp(eta)

    def to_frame(self, *, format: str | None = None, exponentiate: bool = False) -> Any:
        """Return the coefficient table as a DataFrame.

        Parameters
        ----------
        format
            Output format: `None` (default), `"pandas"`, `"polars"`, or `"pyarrow"`. When `None`, a
            backend is auto-detected (Polars, then Pandas, then PyArrow).
        exponentiate
            For a log-link model, give the estimates and the confidence limits as ratios,
            exponentiated. The standard errors, statistics, and p-values stay on the log scale.
            The default is `False`.

        Returns
        -------
        pandas.DataFrame, polars.DataFrame, or pyarrow.Table
            One row per coefficient, including the intercept, with the columns `term`, `estimate`,
            `std_error`, `statistic`, `p_value`, `conf_low`, and `conf_high`.

        Examples
        --------
        ```{python}
        import greenwood as gw

        lung = gw.load_dataset("lung", backend="polars")
        fit = gw.RMSTRegression(tau=350, link="log").fit(
            "Surv(time, status) ~ sex + age", data=lung
        )

        fit.to_frame(exponentiate=True)
        ```
        """
        coef = self._fitted()
        if exponentiate and self.link != "log":
            raise ValueError("exponentiate=True needs a log-link model.")
        scale = np.exp if exponentiate else np.asarray
        return to_dataframe(
            {
                "term": self.term_names_,
                "estimate": scale(coef),
                "std_error": self.std_error_,
                "statistic": self.z_,
                "p_value": self.p_value_,
                "conf_low": scale(self.conf_low_),
                "conf_high": scale(self.conf_high_),
            },
            format=format,
        )


def _tidy_rmst_regression(
    model: RMSTRegression,
    *,
    format: str | None = None,
    exponentiate: bool = False,
    **_: Any,
) -> Any:
    return model.to_frame(format=format, exponentiate=exponentiate)


def _glance_rmst_regression(model: RMSTRegression, *, format: str | None = None, **_: Any) -> Any:
    model._fitted()  # pyright: ignore[reportPrivateUsage]
    return to_dataframe(
        {
            "method": [model.method],
            "link": [model.link],
            "estimand": [model.estimand],
            "tau": [model.tau],
            "n": [model.n_],
            "n_event": [model.n_event_],
        },
        format=format,
    )


def _register_adapters() -> None:
    from .summaries import register_glance, register_tidier

    register_tidier("greenwood._rmst_regression.RMSTRegression", _tidy_rmst_regression)
    register_glance("greenwood._rmst_regression.RMSTRegression", _glance_rmst_regression)


_register_adapters()
