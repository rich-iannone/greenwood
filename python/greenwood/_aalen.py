r"""Aalen additive hazards model.

The Aalen additive model specifies the hazard as a linear (additive) function of covariates
with time-varying coefficients:

$$
h(t \mid x) = \beta_0(t) + \beta_1(t)\,x_1 + \cdots + \beta_p(t)\,x_p
$$

Unlike the Cox model, which assumes a multiplicative (proportional) effect, the Aalen model
allows each covariate to have a completely non-parametric, time-varying influence on the hazard.
The primary estimands are the cumulative regression coefficients
$B_j(t) = \int_0^t \beta_j(s)\,ds$, estimated by ordinary least squares at each event time.

Validated against R's `survival::aareg`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from scipy.stats import norm as norm_dist

from ._backends import to_dataframe
from ._outcome import bind_fit_inputs
from ._repr import dropped_note

if TYPE_CHECKING:
    from ._outcome import Outcome
    from ._surv import Surv

__all__ = ["AalenAdditive"]

Array = npt.NDArray[Any]


class AalenAdditive:
    r"""Aalen additive hazards model with time-varying coefficients.

    The additive hazards model is an alternative to Cox regression when the proportional
    hazards assumption fails. Instead of modeling the log-hazard ratio as constant over time,
    it models the hazard itself as a sum of covariate-specific, time-varying functions:

    $$
    h(t \mid x) = \beta_0(t) + \sum_{j=1}^{p} \beta_j(t)\,x_j
    $$

    Estimation proceeds by ordinary least squares at each event time: for each death, the
    coefficient increment $d\hat{B}(t)$ is obtained by regressing the event indicator on
    the at-risk covariate matrix. Cumulative coefficients $\hat{B}(t)$ are obtained by
    summing these increments.

    Parameters
    ----------
    nmin
        Minimum risk-set size. Event times where the risk set has fewer than `nmin`
        subjects are dropped (late-tail instability). Defaults to `3 * (p + 1)` where
        `p` is the number of covariates.
    test
        Weighting scheme for the summary test statistics. `"aalen"` (default) uses
        equal weights, `"variance"` uses inverse-variance weights, and `"nrisk"` uses
        the number at risk.
    qrtol
        QR decomposition tolerance for detecting rank deficiency (default `1e-7`).

    Examples
    --------
    Fit the Aalen additive model on the lung dataset:

    ```{python}
    import greenwood as gw

    lung = gw.load_dataset("lung", backend="polars")

    aalen = gw.AalenAdditive().fit("Surv(time, status) ~ age + sex", data=lung)
    aalen
    ```
    """

    def __init__(
        self,
        *,
        nmin: int | None = None,
        test: str = "aalen",
        qrtol: float = 1e-7,
    ) -> None:
        if test not in ("aalen", "variance", "nrisk"):
            raise ValueError(f"test must be 'aalen', 'variance', or 'nrisk', got {test!r}.")
        self.nmin = nmin
        self.test = test
        self.qrtol = qrtol

    def __repr__(self) -> str:
        if getattr(self, "coef_increments_", None) is None:
            return "AalenAdditive() <unfitted>"
        from ._repr import align_table, num

        rows = [
            [num(sl), num(co), num(se), num(z), num(p, digits=3)]
            for sl, co, se, z, p in zip(
                self.summary_slope_,
                self.summary_coef_,
                self.summary_se_,
                self.summary_z_,
                self.summary_p_,
                strict=True,
            )
        ]
        table = align_table(
            ["slope", "coef", "se(coef)", "z", "p"],
            rows,
            list(self.term_names_),
        )
        return "\n".join(
            [
                f"AalenAdditive (additive hazards, test={self.test!r})",
                "",
                table,
                "",
                f"n = {self.n_}, events = {self.n_event_}, "
                f"event times used = {self.n_event_times_used_}{dropped_note(self)}",
            ]
        )

    def fit(
        self, surv: Surv | Outcome | str, covariates: Any = None, *, data: Any = None
    ) -> AalenAdditive:
        r"""Fit the Aalen additive hazards model.

        At each event time, an OLS regression of the event indicator on the at-risk design
        matrix produces one coefficient increment per covariate. The cumulative sum of
        these increments gives the cumulative regression function $\hat{B}(t)$.

        Parameters
        ----------
        surv
            A right-censored or counting-process `Surv` response.
            An `Outcome` or a formula string such as `'Surv(time, status == 2) ~ age + sex'` is also
            accepted, with its columns read from `data`. The right-hand side sets `covariates`.
        covariates
            A dataframe (pandas or polars), 2-D array, or formula string evaluated against
            `data`.
            A list of column names in `data` also works.
        data
            A data frame (pandas, Polars, PyArrow, DuckDB, a lazy frame, ...) holding the columns
            named by the response and `covariates`. When `surv` is an `Outcome` or a formula, rows
            with a missing value in any column used are dropped before fitting. Covariate formula
            strings and lists of column names are also resolved here.

        Returns
        -------
        AalenAdditive
            The fitted estimator.

        Examples
        --------
        Fit the Aalen additive model on the `lung` dataset with two covariates. The
        summary shows the cumulative-regression test for each covariate:

        ```{python}
        import greenwood as gw

        lung = gw.load_dataset("lung", backend="polars")

        aalen = gw.AalenAdditive().fit("Surv(time, status) ~ age + sex", data=lung)
        aalen
        ```

        The formula interface combines the response and covariates in a single string:

        ```{python}
        aalen2 = gw.AalenAdditive().fit(
            "Surv(time, status == 2) ~ age + sex", data=lung
        )
        aalen2
        ```
        """
        bound = bind_fit_inputs(
            surv,
            data=data,
            designs={"covariates": covariates},
            rhs_to="covariates",
            required=("covariates",),
            estimator="AalenAdditive",
        )
        surv = bound.surv
        covariates = bound.designs["covariates"]
        data = bound.data
        self._n_input = bound.n_input
        self.n_dropped_ = bound.n_dropped

        from ._cox import _at_risk_sums, _design_matrix_spec
        from ._surv import CensoringType

        if surv.type not in (CensoringType.RIGHT, CensoringType.COUNTING):
            raise NotImplementedError(
                f"AalenAdditive supports right-censored and counting-process responses, "
                f"not {surv.type.value!r}."
            )

        x_raw, covariate_names, self._design_spec = _design_matrix_spec(covariates, data)
        if x_raw.shape[0] != surv.n:
            raise ValueError("Covariates and response must have the same number of rows.")

        keep = ~np.isnan(x_raw).any(axis=1)
        x_raw = x_raw[keep]
        entry = surv.entry[keep]
        exit_ = surv.stop[keep]
        event = surv.event[keep].astype(bool)

        if not event.any():
            raise ValueError("No events remain after dropping missing rows.")

        n = x_raw.shape[0]
        p = x_raw.shape[1]
        nmin = self.nmin if self.nmin is not None else 3 * p

        term_names = ["Intercept"] + list(covariate_names)
        pp1 = p + 1

        event_order = np.argsort(exit_[event], kind="stable")
        event_indices = np.nonzero(event)[0][event_order]

        # The distinct event times, and the time of each event among them.
        ev_times, at = np.unique(exit_[event_indices], return_inverse=True)
        m = ev_times.size

        # The number at risk and the means and covariances of the covariates of those at risk, all
        # from sums over the rows at risk. The covariates are centered on their overall means
        # first, which keeps the covariances accurate.
        center = x_raw.mean(axis=0)
        xc = x_raw - center
        n_risk = _at_risk_sums(entry, exit_, np.ones(n, dtype=np.int64), ev_times)
        usable = n_risk >= max(nmin, 1)
        safe_n = np.maximum(n_risk, 1)[:, None]
        mean_c = _at_risk_sums(entry, exit_, xc, ev_times) / safe_n
        cross = (xc[:, :, None] * xc[:, None, :]).reshape(n, p * p)
        cov_x = _at_risk_sums(entry, exit_, cross, ev_times).reshape(m, p, p) / safe_n[:, :, None]
        cov_x -= mean_c[:, :, None] * mean_c[:, None, :]
        means = mean_c + center

        # A time is skipped when the covariates at risk are collinear: some column of the
        # covariance matrix is, to within `qrtol` of its length, a combination of the ones before.
        vmat = np.zeros((m, p, p))
        if p > 0 and usable.any():
            # The sums leave rounding error where a covariance is exactly zero, as it is for a
            # covariate that is constant among those at risk. Exact integer sums of the ranks of
            # each covariate's values settle this: the ranks at risk are all c exactly when their
            # sum is c N and the sum of their squares is c times that. Such a column is zeroed. The
            # sums are exact while they stay below 2^62, and past that only a single row at risk
            # counts as constant.
            codes = np.column_stack(
                [np.unique(x_raw[:, j], return_inverse=True)[1].astype(np.int64) for j in range(p)]
            )
            exact = n * codes.max(axis=0).astype(float) ** 2 < 2.0**62
            s1 = _at_risk_sums(entry, exit_, codes, ev_times)
            s2 = _at_risk_sums(entry, exit_, codes**2, ev_times)
            n_col = np.maximum(n_risk, 1)[:, None]
            constant = (s1 % n_col == 0) & (s2 == s1 // n_col * s1) & exact
            usable &= n_risk > 1
            t_idx, j_idx = np.nonzero(constant)
            cov_x[t_idx, j_idx, :] = 0.0
            cov_x[t_idx, :, j_idx] = 0.0

            # Times with a pivot close to `qrtol`, where rounding could tip the decision, are
            # recomputed from the rows at risk.
            idx = np.nonzero(usable)[0]
            ratio = _pivot_ratios(cov_x[idx])
            recheck = (ratio > 1e-3 * self.qrtol) & (ratio < 1e3 * self.qrtol)
            for j in idx[recheck]:
                rows_at_risk = (entry < ev_times[j]) & (exit_ >= ev_times[j])
                xr = x_raw[rows_at_risk]
                means[j] = xr.sum(axis=0) / n_risk[j]
                centred = xr - means[j]
                cov_x[j] = centred.T @ centred / n_risk[j]
            ratio[recheck] = _pivot_ratios(cov_x[idx[recheck]])

            usable[idx] = ratio >= self.qrtol
            vmat[usable] = np.linalg.inv(cov_x[usable])
            usable &= np.all(np.diagonal(vmat, axis1=1, axis2=2) > 0, axis=1)

        twt = np.zeros((m, pp1))
        nr = n_risk[usable].astype(float)
        vm, mu = vmat[usable], means[usable]
        twt[usable, 0] = nr / (1.0 + np.einsum("tp,tpq,tq->t", mu, vm, mu))
        twt[usable, 1:] = nr[:, None] / np.diagonal(vm, axis1=1, axis2=2)

        # Each event's increment: slopes V^{-1} (x_i - m) / N and an intercept of 1 / N - m' slopes.
        keep_event = usable[at]
        k = at[keep_event]
        rows = event_indices[keep_event]
        slopes = np.einsum("tpq,tq->tp", vmat[k], x_raw[rows] - means[k]) / n_risk[k, None]
        b0 = 1.0 / n_risk[k] - np.einsum("tp,tp->t", means[k], slopes)
        if k.size == 0:
            raise ValueError("No usable event times (risk sets too small or rank-deficient).")

        self.event_times_ = ev_times[k]
        self.nrisk_ = n_risk[k]
        self.coef_increments_ = np.column_stack([b0, slopes])
        self.cumulative_coefs_ = np.cumsum(self.coef_increments_, axis=0)
        tweight = twt[k]
        self.tweight_ = tweight

        n_events_used = k.size

        if self.test == "nrisk":
            tw = self.nrisk_.astype(float)[:, np.newaxis] * np.ones((1, pp1))
        else:
            tw = tweight

        tx = tw * self.coef_increments_
        test_statistic = tx.sum(axis=0)
        test_var: Array = tx.T @ tx

        # The summary coefficient is a weighted average of the increments for the Aalen weights,
        # and the average weighted increment for the number-at-risk weights.
        scale = tw.sum(axis=0) if self.test != "nrisk" else np.full(pp1, float(n_events_used))

        ctx = np.cumsum(tx, axis=0)
        times_col = self.event_times_
        if tw.ndim == 2 and tw.shape[1] > 1:
            tempwt = (tw * times_col[:, np.newaxis] ** 2).sum(axis=0)
        else:
            tempwt = np.array([(tw.ravel() * times_col**2).sum()])
        with np.errstate(divide="ignore", invalid="ignore"):
            slope = np.where(
                tempwt > 0,
                (ctx * times_col[:, np.newaxis]).sum(axis=0) / tempwt,
                0.0,
            )

        se1 = np.sqrt(np.diag(test_var))
        with np.errstate(divide="ignore", invalid="ignore"):
            coef = np.where(scale > 0, test_statistic / scale, 0.0)
            se_coef = np.where(scale > 0, se1 / scale, 0.0)
            z = np.where(se1 > 0, test_statistic / se1, 0.0)
        p_values: Array = 2.0 * norm_dist.sf(np.abs(z))

        self.term_names_ = term_names
        self.n_ = n
        self.n_dropped_ = max(getattr(self, "_n_input", self.n_) - self.n_, 0)
        self.n_event_ = int(event.sum())
        self.n_unique_event_times_ = len(np.unique(exit_[event]))
        self.n_event_times_used_ = n_events_used
        self.summary_slope_ = slope
        self.summary_coef_ = coef
        self.summary_se_ = se_coef
        self.summary_z_ = z
        self.summary_p_ = p_values
        self.test_statistic_ = test_statistic
        self.test_var_ = test_var

        self._x = x_raw
        self._entry = entry
        self._exit = exit_
        self._event = event

        return self

    def predict(
        self,
        newdata: Any = None,
        *,
        type: str = "survival",
        times: Any = None,
        format: str | None = None,
    ) -> Any:
        r"""Predict survival or cumulative hazard from the fitted Aalen additive model.

        The cumulative hazard for a subject with covariates $x$ at time $t$ is

        $$
        \hat{H}(t \mid x) = \hat{B}_0(t) + \sum_{j=1}^{p} \hat{B}_j(t)\,x_j
        $$

        where $\hat{B}_j(t)$ are the estimated cumulative regression coefficients. Survival follows
        as $\hat{S}(t \mid x) = \exp(-\hat{H}(t \mid x))$.

        Because the additive hazard model can produce negative cumulative hazard increments for some
        covariate patterns, predicted cumulative hazards are clipped at zero.

        Parameters
        ----------
        newdata
            Covariate values for prediction. A DataFrame, 2-D array, or `None`. When `None`,
            predictions are made for the training data subjects.
            A data frame may also hold other columns. The covariates are picked out by name and
            coded as they were at fit time, so the frame the model was fit on can be passed as is.
        type
            Prediction type: `"survival"` (default) or `"cumhaz"`.
        times
            Query times at which to evaluate predictions. An array-like of positive floats. When
            `None`, the model's fitted event times are used.
        format
            Output format: `None` (auto-detect), `"pandas"`, `"polars"`, or `"pyarrow"`.

        Returns
        -------
        DataFrame
            Columns `time` and `subject_1`, `subject_2`, etc., one row per query time.

        Examples
        --------
        ```{python}
        import greenwood as gw

        lung = gw.load_dataset("lung", backend="polars")
        aalen = gw.AalenAdditive().fit("Surv(time, status) ~ age + sex", data=lung)

        aalen.predict(lung[:3], times=[180, 365], format="polars")
        ```
        """

        x = self._x if newdata is None else self._design_spec.transform(newdata)

        if times is None:
            query = self.event_times_
        else:
            query = np.atleast_1d(np.asarray(times, dtype=float))

        idx = np.searchsorted(self.event_times_, query, side="right") - 1

        n_times = len(query)
        n_subj = x.shape[0]
        x_aug = np.column_stack([np.ones(n_subj), x])

        cumhaz = np.empty((n_times, n_subj))
        for i, j in enumerate(idx):
            if j < 0:
                cumhaz[i, :] = 0.0
            else:
                cumhaz[i, :] = x_aug @ self.cumulative_coefs_[j]

        cumhaz = np.clip(cumhaz, 0.0, None)

        if type == "cumhaz":
            columns: dict[str, Any] = {"time": query}
            for i in range(n_subj):
                columns[f"subject_{i + 1}"] = cumhaz[:, i]
            return to_dataframe(columns, format=format)
        if type == "survival":
            surv = np.exp(-cumhaz)
            columns = {"time": query}
            for i in range(n_subj):
                columns[f"subject_{i + 1}"] = surv[:, i]
            return to_dataframe(columns, format=format)
        raise ValueError(f"Unknown predict type {type!r}; use 'survival' or 'cumhaz'.")

    def cumulative_coefficients(self, *, format: str | None = None) -> Any:
        r"""Return the cumulative regression coefficients $\hat{B}(t)$ as a DataFrame.

        Each row corresponds to an event time. The cumulative coefficient for covariate $j$
        at time $t$ is $\hat{B}_j(t) = \sum_{s \le t} d\hat{B}_j(s)$, the running total
        of OLS increments up to time $t$.

        Parameters
        ----------
        format
            Output format: `None` (default), `"pandas"`, `"polars"`, or `"pyarrow"`.

        Returns
        -------
        DataFrame
            Columns: `time` and one column per term (Intercept plus covariates).
        """
        columns: dict[str, Any] = {"time": self.event_times_}
        for j, name in enumerate(self.term_names_):
            columns[name] = self.cumulative_coefs_[:, j]
        return to_dataframe(columns, format=format)

    def to_frame(self, *, format: str | None = None) -> Any:
        """Return the summary test table as a DataFrame.

        One row per term with the slope (weighted average of increments), its standard error,
        z-statistic, and p-value.

        Parameters
        ----------
        format
            Output format: `None` (default), `"pandas"`, `"polars"`, or `"pyarrow"`.

        Returns
        -------
        DataFrame
            Columns: `term`, `slope`, `coef`, `se`, `z`, `p`.
        """
        return to_dataframe(
            {
                "term": self.term_names_,
                "slope": self.summary_slope_,
                "coef": self.summary_coef_,
                "se": self.summary_se_,
                "z": self.summary_z_,
                "p": self.summary_p_,
            },
            format=format,
        )


def _pivot_ratios(cov: Array) -> Array:
    """The smallest QR pivot of each matrix relative to its column's length.

    A column of zeros counts as having length 1, so its ratio is 0.
    """
    pivots = np.abs(np.diagonal(np.linalg.qr(cov, mode="r"), axis1=1, axis2=2))
    lengths = np.linalg.norm(cov, axis=1)
    lengths[lengths == 0.0] = 1.0
    return np.min(pivots / lengths, axis=1)


def _tidy_aalen(model: AalenAdditive, *, format: str | None = None, **_: Any) -> Any:
    return model.to_frame(format=format)


def _glance_aalen(model: AalenAdditive, *, format: str | None = None, **_: Any) -> Any:
    return to_dataframe(
        {
            "n": [model.n_],
            "nevent": [model.n_event_],
            "n_event_times_used": [model.n_event_times_used_],
            "test": [model.test],
        },
        format=format,
    )


def _register_adapters() -> None:
    from .summaries import register_glance, register_tidier

    register_tidier("greenwood._aalen.AalenAdditive", _tidy_aalen)
    register_glance("greenwood._aalen.AalenAdditive", _glance_aalen)


_register_adapters()
