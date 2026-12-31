r"""Discrete-time survival model.

`DiscreteTime` models survival measured in whole periods (months, school years, waves of a
panel), where many subjects can fail in the same period. The hazard in period $j$ is the
probability of failing in it given survival to its start,
$h_j(x) = g^{-1}(\alpha_j + x^\top \beta)$, with one intercept $\alpha_j$ per period. The model is
fit by maximum likelihood as a binomial regression on the person-period data, one row per subject
and period at risk.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from scipy.special import expit
from scipy.stats import chi2, norm

from ._backends import to_dataframe
from ._cox import DesignSpec, _design_matrix_spec
from ._outcome import bind_fit_inputs
from ._repr import dropped_note

if TYPE_CHECKING:
    from ._outcome import Outcome
    from ._surv import Surv

__all__ = ["DiscreteTime"]

Array = npt.NDArray[Any]

_LINKS = ("logit", "cloglog")
_EPS = float(np.finfo(float).eps)


def _link(link: str, h: Array) -> Array:
    """The linear predictor at the hazard `h`."""
    return np.log(h / (1.0 - h)) if link == "logit" else np.log(-np.log1p(-h))


def _hazard(link: str, eta: Array) -> Array:
    """The hazard at the linear predictor `eta`."""
    return expit(eta) if link == "logit" else -np.expm1(-np.exp(eta))


def _log_hazard_survival(link: str, eta: Array) -> tuple[Array, Array]:
    """`log(h)` and `log(1 - h)`, computed without cancellation in the tails."""
    if link == "logit":
        return -np.logaddexp(0.0, -eta), -np.logaddexp(0.0, eta)
    rate = np.exp(eta)
    return np.log(-np.expm1(-rate)), -rate


def _hazard_slope(link: str, eta: Array) -> Array:
    """The derivative of the hazard in `eta`."""
    if link == "logit":
        h = expit(eta)
        return h * (1.0 - h)
    return np.exp(eta - np.exp(eta))


def _survival_slope(link: str, eta: Array) -> Array:
    """The derivative of `log(1 - h)` in `eta`."""
    return -expit(eta) if link == "logit" else -np.exp(eta)


def _person_periods(entry: Array, stop: Array, event: Array) -> tuple[Array, Array, Array]:
    """Expand subjects into person-period rows.

    A subject entering after period `entry` and leaving in period `stop` is at risk in periods
    `entry + 1` to `stop`. Its row for period `stop` holds the event, and a subject censored in a
    period is counted as surviving it. Returns the subject of each row, its period, and its event
    indicator.
    """
    counts = (stop - entry).astype(np.int64)
    subject = np.repeat(np.arange(stop.shape[0]), counts)
    first = np.concatenate([[0], np.cumsum(counts)[:-1]])
    period = entry[subject].astype(np.int64) + np.arange(subject.shape[0]) - first[subject] + 1
    y = ((period == stop[subject]) & event[subject]).astype(float)
    return subject, period, y


def _binomial_fit(
    link: str,
    design: Array,
    y: Array,
    w: Array,
    start: Array,
    max_iter: int,
    tol: float,
) -> tuple[Array, float, Array, bool]:
    """Fit the binomial model by Fisher scoring, halving a step that lowers the likelihood.

    Returns the coefficients, the log-likelihood, the inverse expected information, and whether
    the largest step fell below `tol`.
    """

    def loglik(beta: Array) -> float:
        log_h, log_s = _log_hazard_survival(link, design @ beta)
        return float(np.sum(w * (y * log_h + (1.0 - y) * log_s)))

    def information(eta: Array) -> tuple[Array, Array]:
        # As in a binomial GLM, the hazard and its slope are kept off 0 and 1, so a period whose
        # hazard runs off to 0 or 1 still has finite information.
        h = np.clip(_hazard(link, eta), _EPS, 1.0 - _EPS)
        slope = np.maximum(_hazard_slope(link, eta), _EPS)
        scale = w * slope / (h * (1.0 - h))
        score = design.T @ (scale * (y - h))
        info = (design * (scale * slope)[:, None]).T @ design
        return score, info

    beta = start.copy()
    current = loglik(beta)
    converged = False
    for _ in range(max_iter):
        score, info = information(design @ beta)
        try:
            step = np.linalg.solve(info, score)
        except np.linalg.LinAlgError:
            break
        for _ in range(30):
            trial = loglik(beta + step)
            if trial >= current - 1e-12 * abs(current):
                break
            step = step / 2.0
        beta = beta + step
        current = loglik(beta)
        if np.max(np.abs(step)) < tol:
            converged = True
            break
    _, info = information(design @ beta)
    return beta, current, np.linalg.inv(info), converged


class DiscreteTime:
    r"""Discrete-time survival model.

    Survival measured in whole periods, such as months of a subscription, years of school, or
    waves of a panel survey, has many subjects failing in the same period. `DiscreteTime` models
    the hazard in period $j$, the probability of failing in it given survival to its start, as

    $$h_j(x) = g^{-1}(\alpha_j + x^\top \beta),$$

    with one intercept $\alpha_j$ per period, so the baseline hazard is left free. Survival to the
    end of period $j$ is $S_j(x) = \prod_{k \le j} \{1 - h_k(x)\}$.

    Parameters
    ----------
    link
        The link $g$. `"logit"` (the default) gives proportional odds of failing in each period,
        so $\exp(\beta)$ is an odds ratio. `"cloglog"` (complementary log-log) gives the grouped
        proportional hazards model: if the times were continuous with proportional hazards and are
        only seen in periods, this is the model they follow, and $\exp(\beta)$ is a hazard ratio.
    conf_level
        Confidence level for the coefficient limits and predictions (the default is `0.95`).

    Returns
    -------
    DiscreteTime
        The fitted model (after calling `~~greenwood.DiscreteTime.fit()`), with the coefficients
        in `coef_` (and `std_error_`{.gd-no-link}, `z_`, `p_value_`, `conf_low_`{.gd-no-link},
        `conf_high_`{.gd-no-link}, `vcov_`), the periods in `periods_`, `loglik_`, `aic_`,
        `bic_`, `n_`, `n_event_`, and the likelihood ratio test of the covariates in `lr_stat_`
        and `lr_p_value_`.

    Details
    -------
    The response is a `Surv` whose times are whole periods of 1 or more: the period of the event,
    or the last period a censored subject was seen in. A subject censored in a period is counted
    as surviving it. A counting-process response `(start, stop]` gives delayed entry, and a
    subject entering after period `start` is at risk from period `start + 1`.

    Each subject is expanded to one row per period at risk, with an event indicator that is 1
    only in the period of the event. The likelihood of the model is then a binomial one over these
    rows, and it's maximized by Fisher scoring. The standard errors come from the inverse of the
    expected information. A period with no events (or in which everyone at risk fails) has a
    hazard of 0 (or 1), which the fit can only approach, and a warning says so. Grouping the
    periods more coarsely avoids this.

    Examples
    --------
    Group the lung survival times into quarters of a year, with follow-up ending after two years,
    and fit the model:

    ```{python}
    import greenwood as gw
    import polars as pl

    lung = gw.load_dataset("lung", backend="polars")
    quarter = (pl.col("time") / 91.3125).ceil()
    lung = lung.with_columns(
        quarter=pl.min_horizontal(quarter, 8),
        dead=((pl.col("status") == 2) & (quarter <= 8)).cast(pl.Int64),
    )

    dt = gw.DiscreteTime().fit("Surv(quarter, dead) ~ age + sex", data=lung)
    dt
    ```

    The hazard of a subject with every covariate at 0, one row per quarter:

    ```{python}
    dt.baseline_hazard(format="polars")
    ```
    """

    def __init__(self, link: str = "logit", *, conf_level: float = 0.95) -> None:
        if link not in _LINKS:
            raise ValueError(f"link must be 'logit' or 'cloglog', got {link!r}.")
        if not 0.0 < conf_level < 1.0:
            raise ValueError(f"conf_level must be in (0, 1), got {conf_level}.")
        self.link = link
        self.conf_level = conf_level

    def __repr__(self) -> str:
        if getattr(self, "coef_", None) is None:
            return f"DiscreteTime(link={self.link!r}, conf_level={self.conf_level}) <unfitted>"
        from ._repr import align_table, fixed, num

        ratio = "odds_ratio" if self.link == "logit" else "hazard_ratio"
        rows = [
            [num(c), num(float(np.exp(c))), num(se), fixed(z, 3), num(p)]
            for c, se, z, p in zip(self.coef_, self.std_error_, self.z_, self.p_value_, strict=True)
        ]
        lines = [f"DiscreteTime ({self.link} link, {len(self.periods_)} periods)", ""]
        if rows:
            header = ["coef", ratio, "se(coef)", "z", "p"]
            lines += [align_table(header, rows, list(self.term_names_)), ""]
        lines += [
            f"n = {self.n_}, events = {self.n_event_}{dropped_note(self)}",
            f"Log-likelihood = {num(self.loglik_)}",
            f"AIC = {num(self.aic_)}",
        ]
        if rows:
            lines.append(
                f"Likelihood ratio test = {num(self.lr_stat_)} on {len(rows)} df, "
                f"p = {num(self.lr_p_value_)}"
            )
        return "\n".join(lines)

    def fit(
        self,
        surv: Surv | Outcome | str,
        covariates: Any = None,
        *,
        data: Any = None,
        weights: Any = None,
        max_iter: int = 50,
        tol: float = 1e-9,
    ) -> DiscreteTime:
        """Fit the discrete-time model by maximum likelihood.

        Parameters
        ----------
        surv
            A right-censored or counting-process `Surv` response whose times are whole periods
            (1 or more). An `Outcome` or a formula string such as `'Surv(period, event) ~ age'`
            is also accepted, with its columns read from `data`. The right-hand side sets
            `covariates`.
        covariates
            A dataframe (pandas or polars), a 2-D array, or a formula string. A list of column
            names in `data` also works. With a right-hand side of `1`, the model has only the period
            intercepts, and its survival is the Kaplan-Meier estimate on the periods.
        data
            A data frame (pandas, Polars, PyArrow, DuckDB, a lazy frame, ...) holding the columns
            named by the response and `covariates`. When `surv`{.gd-no-link} is an `Outcome` or a
            formula, rows with a missing value in any column used are dropped before fitting.
        weights
            Case weights, one per subject (a column name in `data`, or an array). Must be finite
            and strictly positive. Default is `None` (all weights `1`).
        max_iter
            The largest number of Fisher scoring iterations (the default is `50`).
        tol
            The convergence tolerance on the largest change in a parameter (the default is
            `1e-9`).

        Returns
        -------
        DiscreteTime
            The fitted model (for method chaining).

        Examples
        --------
        ```{python}
        import greenwood as gw
        import polars as pl

        lung = gw.load_dataset("lung", backend="polars")
        lung = lung.with_columns(year=(pl.col("time") / 365.25).ceil())

        dt = gw.DiscreteTime(link="cloglog").fit("Surv(year, status) ~ age + sex", data=lung)
        dt.to_frame(format="polars")
        ```
        """
        bound = bind_fit_inputs(
            surv,
            data=data,
            labels={"weights": weights},
            designs={"covariates": covariates},
            rhs_to="covariates",
            estimator="DiscreteTime",
        )
        surv = bound.surv
        covariates = bound.designs["covariates"]
        data = bound.data
        self._n_input = bound.n_input
        self.n_dropped_ = bound.n_dropped

        from ._surv import CensoringType

        if surv.type not in (CensoringType.RIGHT, CensoringType.COUNTING):
            raise NotImplementedError(
                f"DiscreteTime supports right-censored or counting-process data, "
                f"not {surv.type.value!r}."
            )
        if covariates is None:
            design = np.empty((surv.n, 0))
            cov_names: list[str] = []
            self._design_spec = DesignSpec(kind="array", names=())
        else:
            design, cov_names, self._design_spec = _design_matrix_spec(covariates, data)
            if design.shape[0] != surv.n:
                raise ValueError("Covariates and response must have the same number of rows.")
        weight = bound.labels["weights"]
        weight = np.ones(surv.n) if weight is None else np.asarray(weight, dtype=float)

        stop = np.asarray(surv.stop, dtype=float)
        entry = np.where(np.isfinite(surv.entry), surv.entry, 0.0)
        event = np.asarray(surv.event, dtype=bool)
        keep = ~np.isnan(design).any(axis=1)
        design, stop, entry, event, weight = (
            design[keep],
            stop[keep],
            entry[keep],
            event[keep],
            weight[keep],
        )
        if np.any(stop < 1) or np.any(stop != np.round(stop)):
            raise ValueError(
                "DiscreteTime needs times that are whole periods of 1 or more, such as the month "
                "of each event. Group continuous times into periods first."
            )
        if np.any(entry != np.round(entry)) or np.any(entry < 0) or np.any(entry >= stop):
            raise ValueError(
                "DiscreteTime needs entry times that are whole periods of 0 or more, below the "
                "exit times."
            )
        if not np.any(event):
            raise ValueError("DiscreteTime needs at least one event.")

        subject, period, y = _person_periods(entry, stop, event)
        n_periods = int(stop.max())
        w = weight[subject]
        at_risk = np.bincount(period - 1, weights=w, minlength=n_periods)
        events = np.bincount(period - 1, weights=w * y, minlength=n_periods)
        empty = np.flatnonzero(at_risk <= 0)
        if empty.size:
            raise ValueError(
                f"No one is at risk in period {empty[0] + 1}, so its hazard can't be estimated."
            )
        for j in range(n_periods):
            if events[j] <= 0:
                warnings.warn(
                    f"Period {j + 1} has no events, so its hazard is estimated as about 0.",
                    stacklevel=2,
                )
            elif events[j] >= at_risk[j]:
                warnings.warn(
                    f"Everyone at risk in period {j + 1} has the event, so its hazard is "
                    "estimated as about 1.",
                    stacklevel=2,
                )

        dummies = np.zeros((period.shape[0], n_periods))
        dummies[np.arange(period.shape[0]), period - 1] = 1.0
        x_long = np.column_stack([dummies, design[subject]])
        # Start each period at its crude hazard, and the coefficients at 0.
        crude = np.clip(events / at_risk, 1e-4, 1.0 - 1e-4)
        start_alpha = _link(self.link, crude)
        start = np.concatenate([start_alpha, np.zeros(design.shape[1])])
        beta, ll, vcov, converged = _binomial_fit(self.link, x_long, y, w, start, max_iter, tol)
        if not converged and np.all((events > 0) & (events < at_risk)):
            warnings.warn(f"DiscreteTime didn't converge in {max_iter} iterations.", stacklevel=2)
        _, ll_null, _, _ = _binomial_fit(self.link, dummies, y, w, start_alpha, max_iter, tol)

        k = n_periods
        p = design.shape[1]
        self.periods_ = np.arange(1, k + 1)
        self._intercept = beta[:k]
        self._full_coef = beta
        self._full_vcov = vcov
        self.term_names_ = list(cov_names)
        self.coef_ = beta[k:]
        self.vcov_ = vcov[k:, k:]
        self.std_error_ = np.sqrt(np.diag(self.vcov_))
        with np.errstate(divide="ignore", invalid="ignore"):
            self.z_ = self.coef_ / self.std_error_
        self.p_value_ = 2.0 * norm.sf(np.abs(self.z_))
        z_val = float(norm.ppf(1.0 - (1.0 - self.conf_level) / 2.0))
        self.conf_low_ = self.coef_ - z_val * self.std_error_
        self.conf_high_ = self.coef_ + z_val * self.std_error_
        self.loglik_ = ll
        self.loglik_null_ = ll_null
        self.lr_stat_ = 2.0 * (ll - ll_null)
        self.lr_p_value_ = float(chi2.sf(self.lr_stat_, p)) if p > 0 else float("nan")
        self.n_ = int(stop.shape[0])
        self.n_dropped_ = max(self._n_input - self.n_, 0)
        self.n_event_ = int(event.sum())
        self.n_rows_ = int(period.shape[0])
        self.df_ = k + p
        self.aic_ = -2.0 * ll + 2.0 * self.df_
        self.bic_ = -2.0 * ll + np.log(float(self.n_)) * self.df_
        self.converged_ = converged
        self._x = design
        return self

    def _check_fitted(self) -> None:
        if getattr(self, "coef_", None) is None:
            raise RuntimeError("DiscreteTime is not fitted yet. Call fit() first.")

    def _new_design(self, newdata: Any) -> Array:
        """The covariate design of `newdata`, with no columns for a model without covariates."""
        if self.coef_.size:
            return self._design_spec.transform(newdata)
        if isinstance(newdata, np.ndarray):
            return np.empty((np.asarray(newdata).shape[0], 0))
        import narwhals as nw  # pyright: ignore[reportMissingImports]  # installed + typed; pyright quirk

        frame: Any = nw.from_native(newdata)
        if isinstance(frame, nw.LazyFrame):
            frame = frame.collect()
        return np.empty((int(frame.shape[0]), 0))

    def baseline_hazard(self, *, format: str | None = None) -> Any:
        r"""The hazard in each period of a subject with every covariate at 0.

        Each row holds a period, its intercept $\alpha_j$ with its standard error, and the hazard
        $g^{-1}(\alpha_j)$ with limits built on the link scale.

        Parameters
        ----------
        format
            Output format: `None`, `"pandas"`, `"polars"`, or `"pyarrow"`.

        Returns
        -------
        pandas.DataFrame, polars.DataFrame, or pyarrow.Table
            The columns `period`, `intercept`, `std_error`, `hazard`, `conf_low`, and
            `conf_high`.

        Examples
        --------
        ```{python}
        import greenwood as gw
        import polars as pl

        lung = gw.load_dataset("lung", backend="polars")
        lung = lung.with_columns(year=(pl.col("time") / 365.25).ceil())

        dt = gw.DiscreteTime().fit("Surv(year, status) ~ age + sex", data=lung)
        dt.baseline_hazard(format="polars")
        ```
        """
        self._check_fitted()
        k = self.periods_.shape[0]
        alpha = self._intercept
        se = np.sqrt(np.diag(self._full_vcov)[:k])
        z_val = float(norm.ppf(1.0 - (1.0 - self.conf_level) / 2.0))
        return to_dataframe(
            {
                "period": self.periods_.astype(np.int64),
                "intercept": alpha,
                "std_error": se,
                "hazard": _hazard(self.link, alpha),
                "conf_low": _hazard(self.link, alpha - z_val * se),
                "conf_high": _hazard(self.link, alpha + z_val * se),
            },
            format=format,
        )

    def predict(
        self,
        newdata: Any = None,
        *,
        type: str = "survival",
        times: Any = None,
        ci: bool = False,
        format: str | None = None,
    ) -> Any:
        r"""Predict the hazard or survival in each period.

        Parameters
        ----------
        newdata
            Covariate values for the subjects to predict for. If `None` (the default), the
            subjects the model was fit to. A data frame may also hold other columns. The
            covariates are picked out by name and coded as they were at fit time.
        type
            `"survival"` (the default) for $S_j(x)$, the probability of surviving to the end of
            period $j$. `"hazard"` for $h_j(x)$, the probability of failing in period $j$ after
            surviving to its start. `"lp"` for the linear predictor $x^\top \beta$ (without the
            period intercepts), as an array.
        times
            The periods to predict at, whole numbers from 1 to the last period. The default is
            every period.
        ci
            If `True`, add `_lower` and `_upper` limits for each subject. The hazard's limits are
            built on the link scale. Survival's come from the delta method on the scale of
            $\log\{-\log S_j(x)\}$, so they stay between 0 and 1.
        format
            Output format for the frame: `None`, `"pandas"`, `"polars"`, or `"pyarrow"`.

        Returns
        -------
        ndarray or DataFrame
            For `"lp"`, an array with one value per subject. Otherwise a frame with a `period`
            column and one `subject_i` column per subject (with `subject_i_lower` and
            `subject_i_upper` when `ci=True`).

        Examples
        --------
        ```{python}
        import greenwood as gw
        import polars as pl

        lung = gw.load_dataset("lung", backend="polars")
        lung = lung.with_columns(year=(pl.col("time") / 365.25).ceil())
        dt = gw.DiscreteTime().fit("Surv(year, status) ~ age + sex", data=lung)

        newdata = pl.DataFrame({"age": [55, 70], "sex": [1, 2]})
        dt.predict(newdata, type="survival", times=[1, 2, 3], ci=True, format="polars")
        ```
        """
        self._check_fitted()
        if type not in ("survival", "hazard", "lp"):
            raise ValueError(f"type must be 'survival', 'hazard', or 'lp', got {type!r}.")
        x = self._x if newdata is None else self._new_design(newdata)
        lp = x @ self.coef_ if self.coef_.size else np.zeros(x.shape[0])
        if type == "lp":
            return lp
        k = self.periods_.shape[0]
        if times is None:
            at = self.periods_.copy()
        else:
            at = np.atleast_1d(np.asarray(times, dtype=float))
            if np.any(at != np.round(at)) or np.any(at < 1) or np.any(at > k):
                raise ValueError(f"times must be whole periods from 1 to {k}, got {at.tolist()}.")
            at = at.astype(np.int64)
        eta = self._intercept[:, None] + lp[None, :]  # (periods, subjects)
        z_val = float(norm.ppf(1.0 - (1.0 - self.conf_level) / 2.0))
        cols: dict[str, Any] = {"period": at}
        for i in range(x.shape[0]):
            # The gradient of each period's linear predictor in the period intercepts and the
            # coefficients.
            gradient = np.column_stack([np.eye(k), np.tile(x[i], (k, 1))])
            if type == "hazard":
                estimate = _hazard(self.link, eta[:, i])
                se = np.sqrt(np.einsum("ij,jk,ik->i", gradient, self._full_vcov, gradient))
                lower = _hazard(self.link, eta[:, i] - z_val * se)
                upper = _hazard(self.link, eta[:, i] + z_val * se)
            else:
                _, log_s = _log_hazard_survival(self.link, eta[:, i])
                cum_log_s = np.cumsum(log_s)
                estimate = np.exp(cum_log_s)
                slope = _survival_slope(self.link, eta[:, i])
                grad_log_s = np.cumsum(gradient * slope[:, None], axis=0)
                se_log_s = np.sqrt(
                    np.einsum("ij,jk,ik->i", grad_log_s, self._full_vcov, grad_log_s)
                )
                cumhaz = -cum_log_s
                se_log_h = se_log_s / cumhaz
                lower = np.exp(-np.exp(np.log(cumhaz) + z_val * se_log_h))
                upper = np.exp(-np.exp(np.log(cumhaz) - z_val * se_log_h))
            cols[f"subject_{i + 1}"] = estimate[at - 1]
            if ci:
                cols[f"subject_{i + 1}_lower"] = lower[at - 1]
                cols[f"subject_{i + 1}_upper"] = upper[at - 1]
        return to_dataframe(cols, format=format)

    def _coefficient_columns(self) -> dict[str, Any]:
        return {
            "term": self.term_names_,
            "estimate": self.coef_.tolist(),
            "std_error": self.std_error_.tolist(),
            "statistic": self.z_.tolist(),
            "p_value": self.p_value_.tolist(),
            "conf_low": self.conf_low_.tolist(),
            "conf_high": self.conf_high_.tolist(),
        }

    def to_frame(self, *, format: str | None = None) -> Any:
        """Return the coefficient table as a DataFrame.

        One row per covariate (without the period intercepts, which are in
        `~~greenwood.DiscreteTime.baseline_hazard()`), with the estimate on the link scale, its
        standard error, the Wald statistic and p-value, and confidence limits.

        Parameters
        ----------
        format
            Output format: `None`, `"pandas"`, `"polars"`, or `"pyarrow"`.

        Returns
        -------
        pandas.DataFrame, polars.DataFrame, or pyarrow.Table
            The columns `term`, `estimate`, `std_error`, `statistic`, `p_value`, `conf_low`, and
            `conf_high`.

        Examples
        --------
        ```{python}
        import greenwood as gw
        import polars as pl

        lung = gw.load_dataset("lung", backend="polars")
        lung = lung.with_columns(year=(pl.col("time") / 365.25).ceil())

        dt = gw.DiscreteTime().fit("Surv(year, status) ~ age + sex", data=lung)
        dt.to_frame(format="polars")
        ```
        """
        self._check_fitted()
        return to_dataframe(self._coefficient_columns(), format=format)


def _tidy_discrete_time(model: DiscreteTime, *, format: str | None = None, **_: Any) -> Any:
    return model.to_frame(format=format)


def _glance_discrete_time(model: DiscreteTime, *, format: str | None = None, **_: Any) -> Any:
    return to_dataframe(
        {
            "link": [model.link],
            "n_periods": [int(model.periods_.shape[0])],
            "n": [model.n_],
            "nevent": [model.n_event_],
            "loglik": [model.loglik_],
            "aic": [model.aic_],
            "bic": [model.bic_],
            "df": [model.df_],
            "lr_statistic": [model.lr_stat_],
        },
        format=format,
    )


def _register_adapters() -> None:
    from .summaries import register_glance, register_tidier

    register_tidier("greenwood._discrete_time.DiscreteTime", _tidy_discrete_time)
    register_glance("greenwood._discrete_time.DiscreteTime", _glance_discrete_time)


_register_adapters()
