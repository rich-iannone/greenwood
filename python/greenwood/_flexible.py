r"""Royston-Parmar flexible parametric survival models.

A Royston-Parmar model puts a restricted cubic spline in $\log(\text{time})$ on a transformed
survival scale:

$$
\eta(t \mid x) = s(\log t; \gamma) + x^\top \beta,
$$

with $S(t \mid x) = g(\eta)$ for a scale-specific link $g$. Two scales are available, matching R's
`flexsurv::flexsurvspline(scale=)`:

- `scale="hazard"` (default): $g(\eta) = \exp(-\exp(\eta))$, so $\eta$ is the log cumulative
  hazard and $\exp(\beta)$ is a **hazard ratio**, constant over time (proportional hazards).
- `scale="odds"`: $g(\eta) = 1 / (1 + \exp(\eta))$, so $\eta$ is the log odds of failure and
  $\exp(\beta)$ is an **odds ratio**, constant over time (proportional odds). Useful when hazards
  are not proportional but the odds ratio is, which shows up as converging (rather than parallel)
  survival curves across groups.

The spline $s$ has boundary knots at the extreme uncensored log times and internal knots at
quantiles in between; its flexibility is set by `df` (the number of spline terms, equivalently one
more than the number of internal knots). With `df=1` the spline is linear in $\log t$, which makes
the model exactly a 2-parameter AFT distribution: Weibull under `scale="hazard"`, log-logistic
under `scale="odds"`. Larger `df` relaxes the parametric shape while keeping smooth,
extrapolatable survival and hazard curves.

Coefficients are fit by maximum likelihood for right-censored data.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize
from scipy.stats import norm

from ._backends import to_dataframe
from ._cox import DesignSpec, _design_matrix_spec
from ._outcome import bind_fit_inputs
from ._parametric import _num_hessian
from ._repr import dropped_note
from ._simulate import draw_uniforms, simulation_frame

if TYPE_CHECKING:
    from ._outcome import Outcome
    from ._surv import Surv

__all__ = ["RoystonParmar"]

Array = npt.NDArray[Any]


def _cube_plus(a: Array) -> Array:
    return np.where(a > 0.0, a, 0.0) ** 3


def _square_plus(a: Array) -> Array:
    return np.where(a > 0.0, a, 0.0) ** 2


def _rcs_basis(u: Array, knots: Array) -> tuple[Array, Array]:
    r"""Restricted cubic spline basis and its derivative at `u`.

    `knots` is the sorted knot vector (boundary knots first and last, internal in between).
    Returns `(basis, deriv)`, each with columns $[1, u, v_1, \ldots, v_m]$ where $v_j$ are the
    Royston-Parmar internal-knot terms; `deriv` holds the columnwise $d/du$.
    """
    kmin, kmax = float(knots[0]), float(knots[-1])
    internal = knots[1:-1]
    n = u.shape[0]
    ncol = 2 + internal.shape[0]
    basis = np.empty((n, ncol))
    deriv = np.empty((n, ncol))
    basis[:, 0], deriv[:, 0] = 1.0, 0.0
    basis[:, 1], deriv[:, 1] = u, 1.0
    for j, kj in enumerate(internal):
        lam = (kmax - float(kj)) / (kmax - kmin)
        basis[:, 2 + j] = (
            _cube_plus(u - kj) - lam * _cube_plus(u - kmin) - (1.0 - lam) * _cube_plus(u - kmax)
        )
        deriv[:, 2 + j] = 3.0 * (
            _square_plus(u - kj)
            - lam * _square_plus(u - kmin)
            - (1.0 - lam) * _square_plus(u - kmax)
        )
    return basis, deriv


_VALID_SCALES = frozenset({"hazard", "odds"})


def _link_log_survival(scale: str, eta: Array) -> Array:
    r"""$g(\eta) = \log S(t \mid \eta)$ for the given scale.

    Every other quantity (log-likelihood, hazard, cumulative hazard, quantile) is defined in
    terms of this one function and its derivative (`_link_log_neg_dlogS`), so adding a new scale
    only means adding a branch here and there.
    """
    if scale == "hazard":  # complementary log-log (proportional hazards): H(t) = exp(eta)
        return -np.exp(eta)
    # "odds" (proportional odds, logit link): S(t) = 1 / (1 + exp(eta))
    return -np.logaddexp(0.0, eta)


def _link_log_neg_dlogS(scale: str, eta: Array) -> Array:
    r"""$\log(-g'(\eta))$, the log-hazard once multiplied by the spline derivative and $1/t$."""
    if scale == "hazard":
        return eta  # g'(eta) = -exp(eta), so -g'(eta) = exp(eta), log(.) = eta
    # "odds": g'(eta) = -sigmoid(eta), so -g'(eta) = sigmoid(eta) = 1 / (1 + exp(-eta))
    return -np.logaddexp(0.0, -eta)


def _link_eta_target(scale: str, p: float) -> float:
    r"""Solve $g(\eta) = \log(1 - p)$ for $\eta$: the quantile root-finding target."""
    if scale == "hazard":
        return float(np.log(-np.log1p(-p)))
    return float(np.log(p) - np.log1p(-p))  # logit(p), the "odds" case


class RoystonParmar:
    """Royston-Parmar flexible parametric survival model (hazard or odds scale).

    The Royston-Parmar model offers a middle ground between rigid parametric models (like
    Weibull) and fully non-parametric methods (like Kaplan-Meier). It models a transformed
    baseline survival function as a smooth spline on the log-time scale, combined with covariate
    effects that are proportional on that transformed scale. This allows flexible baseline
    shapes while keeping interpretable, constant-over-time covariate effects. It's a key
    advantage over fully parametric AFT models.

    Two scales are available via `scale=`:

    - `"hazard"` (default): proportional hazards, on the log cumulative hazard scale.
      `exp(coef)` is a hazard ratio.
    - `"odds"`: proportional odds, on the log odds of failure scale. `exp(coef)` is an odds
      ratio. Useful when the proportional-hazards assumption fails but the odds ratio still
      looks roughly constant over time, which shows up as survival curves that converge rather
      than stay parallel.

    The model uses restricted cubic splines with a fixed number of degrees of freedom (controlled
    by knots placed at quantiles of event times). A low df value (e.g., df=1) reproduces a
    2-parameter AFT distribution exactly (Weibull under `"hazard"`, log-logistic under `"odds"`);
    higher df values (e.g., df=3 or 4) provide greater flexibility. Call
    `~~greenwood.RoystonParmar.fit()` with a right-censored `Surv` response and a design matrix. The
    model reports spline and covariate coefficients, fitted knot locations, log-likelihood, and
    supports predictions of survival at specified times and covariate values.

    The implementation uses maximum likelihood estimation with constraints that ensure the
    transformed baseline is monotone increasing in time (required for both scales: cumulative
    hazard and the odds of failure both increase over time for any valid model). Results can be
    exported to tidy DataFrames or accessed as coefficient arrays.

    Parameters
    ----------
    df
        Spline degrees of freedom: the number of spline terms beyond the intercept, equal to
        one more than the number of internal knots. `df=1` is a 2-parameter AFT model (Weibull or
        log-logistic, depending on `scale`); `df=3` (two internal knots) is a common flexible
        default.
    scale
        `"hazard"` (default, proportional hazards) or `"odds"` (proportional odds).
    conf_level
        Confidence level for coefficient intervals (default 0.95).

    Returns
    -------
    Fitted estimator
        Call `~~greenwood.RoystonParmar.fit()` to produce a fitted estimator with cached results
        (`coef_`, `std_error_`{.gd-no-link}, `z_`, `p_value_`, `conf_low_`{.gd-no-link},
        `conf_high_`{.gd-no-link}, `knots_`, `loglik_`, `aic_`, `bic_`), accessible as arrays or
        exported to DataFrames.

    Details
    -------
    Call `fit(surv, covariates)` with a right-censored `Surv` response and a covariate design
    (a dataframe, a 2-D array, or a formula string with `data`). Results are exposed as arrays
    (`coef_`, `std_error_`{.gd-no-link}, ...), the fitted `knots_`, and tidy frames via
    `~~greenwood.RoystonParmar.to_frame()` (optionally `format=`).

    Examples
    --------
    Fit a flexible model to the bundled `lung` dataset with three spline degrees of freedom and
    `age` and `sex` as covariates. Printing the fitted object reports the spline and covariate
    coefficients and the log-likelihood.

    ```{python}
    import greenwood as gw

    # Load the data
    lung = gw.load_dataset("lung", backend="polars")

    # Fit a flexible model with three spline terms
    rp = gw.RoystonParmar(df=3).fit("Surv(time, status) ~ age + sex", data=lung)
    rp
    ```

    Fit on the proportional-odds scale instead, giving odds-ratio coefficients:

    ```{python}
    # Fit a flexible proportional-odds model
    rp_odds = gw.RoystonParmar(df=3, scale="odds").fit("Surv(time, status) ~ age + sex", data=lung)
    rp_odds
    ```
    """

    def __init__(self, df: int = 3, *, scale: str = "hazard", conf_level: float = 0.95) -> None:
        if df < 1:
            raise ValueError(f"df must be at least 1, got {df}.")
        if scale not in _VALID_SCALES:
            raise ValueError(f"scale must be one of {sorted(_VALID_SCALES)}, got {scale!r}.")
        if not 0.0 < conf_level < 1.0:
            raise ValueError(f"conf_level must be in (0, 1), got {conf_level}.")
        self.df = df
        self.scale = scale
        self.conf_level = conf_level

    def __repr__(self) -> str:
        if getattr(self, "coef_", None) is None:
            return (
                f"RoystonParmar(df={self.df}, scale={self.scale!r}, "
                f"conf_level={self.conf_level}) <unfitted>"
            )
        from ._repr import align_table, fixed, num

        rows = [
            [num(c), num(se), fixed(z, 3), num(p)]
            for c, se, z, p in zip(self.coef_, self.std_error_, self.z_, self.p_value_, strict=True)
        ]
        table = align_table(["coef", "se(coef)", "z", "p"], rows, list(self.term_names_))
        ratio_kind = "hazard ratio" if self.scale == "hazard" else "odds ratio"
        return "\n".join(
            [
                f"RoystonParmar (flexible parametric survival, df={self.df}, "
                f"scale={self.scale!r}, exp(coef) = {ratio_kind})",
                "",
                table,
                "",
                f"n = {self.n_}, events = {self.n_event_}{dropped_note(self)}",
                f"Log-likelihood = {num(self.loglik_)}",
            ]
        )

    def fit(
        self, surv: Surv | Outcome | str, covariates: Any = None, *, data: Any = None
    ) -> RoystonParmar:
        """Fit the Royston-Parmar flexible parametric model to survival data.

        Fits a flexible parametric survival model to a right-censored response and optional
        covariates. The model uses restricted cubic splines on the log-time scale to flexibly
        estimate the baseline cumulative hazard, combined with proportional-hazards covariate
        effects. This combines the interpretability of proportional-hazards regression with the
        flexibility of non-parametric methods.

        The spline flexibility is controlled by `df` (degrees of freedom): `df=1` recovers a
        Weibull model; higher `df` values provide more flexibility to capture non-standard
        baseline hazard shapes. An intercept is added automatically. Covariates are optional;
        if omitted, the fit is a flexible univariate survival model (baseline hazard only).

        Parameters
        ----------
        surv
            A right-censored `Surv` response, built with `gw.Surv(time=..., event=...)`.
            An `Outcome` or a formula string such as `'Surv(time, status == 2) ~ age + sex'` is also
            accepted, with its columns read from `data`. The right-hand side sets `covariates`.
        covariates
            Optional. A dataframe (pandas or polars), a 2-D array, or a formula string
            (e.g., `"age + sex"`) evaluated against the `data` argument. If `None` (default),
            fits a univariate model with no covariates.
            A list of column names in `data` also works.
        data
            A data frame (pandas, Polars, PyArrow, DuckDB, a lazy frame, ...) holding the columns
            named by the response and `covariates`. When `surv`{.gd-no-link} is an `Outcome` or a
            formula, rows with a missing value in any column used are dropped before fitting.
            Covariate formula strings and lists of column names are also resolved here.

        Returns
        -------
        RoystonParmar
            The fitted estimator object itself (for method chaining) with cached coefficient
            arrays (`coef_`, `std_error_`{.gd-no-link}, `z_`, `p_value_`), fitted knot locations
            (`knots_`), and model fit statistics.

        Details
        -------
        The Royston-Parmar model parameterizes the log cumulative hazard as a restricted
        cubic spline in log-time, with proportional-hazards covariate effects added linearly.
        Knots are placed at quantiles of observed event times. Maximum likelihood estimation
        is used; constraints ensure that the log cumulative hazard is monotone increasing
        (required for a valid hazard function).

        The model is useful when baseline hazard shape is unknown but important, yet you want
        interpretable proportional-hazards effects of covariates.

        Examples
        --------
        Fit a flexible Royston-Parmar model with three degrees of freedom (two internal knots)
        on the bundled `lung` dataset with `age` and `sex` as covariates:

        ```{python}
        import greenwood as gw

        lung = gw.load_dataset("lung", backend="polars")

        # Fit the model with three spline degrees of freedom
        rp = gw.RoystonParmar(df=3).fit("Surv(time, status) ~ age + sex", data=lung)
        rp
        ```

        Fit a more flexible model with five degrees of freedom:

        ```{python}
        # Increase spline flexibility to five degrees of freedom
        rp_flexible = gw.RoystonParmar(df=5).fit("Surv(time, status) ~ age + sex", data=lung)
        rp_flexible
        ```

        Fit a univariate flexible model without covariates:

        ```{python}
        # Fit a baseline-only model with no covariates
        rp_univariate = gw.RoystonParmar(df=3).fit("Surv(time, status)", data=lung)
        rp_univariate
        ```
        """
        bound = bind_fit_inputs(
            surv,
            data=data,
            designs={"covariates": covariates},
            rhs_to="covariates",
            estimator="RoystonParmar",
        )
        surv = bound.surv
        covariates = bound.designs["covariates"]
        data = bound.data
        self._n_input = bound.n_input
        self.n_dropped_ = bound.n_dropped

        from ._nonparametric import KaplanMeier, NelsonAalen
        from ._surv import CensoringType

        if surv.type is not CensoringType.RIGHT:
            raise NotImplementedError(
                f"RoystonParmar currently supports right-censored responses, not "
                f"{surv.type.value!r}."
            )

        time = surv.stop
        event = surv.event
        if covariates is None:
            design = np.empty((surv.n, 0))
            cov_names: list[str] = []
            self._design_spec = DesignSpec(kind="array", names=())
        else:
            design, cov_names, self._design_spec = _design_matrix_spec(covariates, data)
            if design.shape[0] != surv.n:
                raise ValueError("Covariates and response must have the same number of rows.")

        complete = ~np.isnan(design).any(axis=1) if design.shape[1] else np.ones(surv.n, bool)
        keep = (time > 0) & complete
        time, event, design = time[keep], event[keep], design[keep]
        if not event.any():
            raise ValueError("No events remain after dropping missing rows.")

        u = np.log(time)
        event_u = u[event.astype(bool)]
        n_internal = self.df - 1
        probs = np.linspace(0.0, 1.0, n_internal + 2)  # includes 0 and 1 (boundary)
        knots = np.quantile(event_u, probs)
        self.knots_ = knots

        basis, deriv = _rcs_basis(u, knots)
        n_spline = basis.shape[1]
        n_cov = design.shape[1]

        scale = self.scale

        def neg_loglik(theta: Array) -> float:
            gamma = theta[:n_spline]
            beta = theta[n_spline:]
            eta = basis @ gamma + (design @ beta if n_cov else 0.0)
            sprime = deriv @ gamma
            if np.any(sprime <= 0.0):  # pragma: no cover
                return 1e12  # pragma: no cover
            log_s = _link_log_survival(scale, eta)
            log_neg_dlogs = _link_log_neg_dlogS(scale, eta)
            ll = log_s + event * (log_neg_dlogs + np.log(sprime) - u)
            return -float(ll.sum())

        # Initialize the spline by least squares against a non-parametric estimate on the same
        # transformed scale: log(Nelson-Aalen cumulative hazard) for "hazard", logit(1 - KM
        # survival) (log odds of failure) for "odds".
        if scale == "hazard":
            na = NelsonAalen().fit(surv)
            init_time = na.time_
            init_eta = np.log(na.cumhaz_)
            pos = na.cumhaz_ > 0
        else:
            km = KaplanMeier().fit(surv)
            init_time = km.time_
            with np.errstate(divide="ignore"):
                init_eta = np.log((1.0 - km.survival_) / km.survival_)
            pos = (km.survival_ > 0) & (km.survival_ < 1)
        b_init, _ = _rcs_basis(np.log(init_time[pos]), knots)
        gamma0, *_ = np.linalg.lstsq(b_init, init_eta[pos], rcond=None)
        x0 = np.concatenate([gamma0, np.zeros(n_cov)])

        result = minimize(neg_loglik, x0, method="BFGS", options={"gtol": 1e-7, "maxiter": 2000})
        theta = result.x
        vcov = np.linalg.inv(_num_hessian(neg_loglik, theta))

        self._knots = knots
        self._x = design
        self.term_names_ = [f"gamma{i}" for i in range(n_spline)] + cov_names
        self.coef_ = theta
        self.vcov_ = vcov
        self.std_error_ = np.sqrt(np.diag(vcov))
        self.loglik_ = -float(result.fun)
        self.n_ = int(keep.sum())
        self.n_dropped_ = max(getattr(self, "_n_input", self.n_) - self.n_, 0)
        self.n_event_ = int(event.sum())
        self._n_spline = n_spline

        z = float(norm.ppf(1.0 - (1.0 - self.conf_level) / 2.0))
        self.z_ = self.coef_ / self.std_error_
        self.p_value_ = 2.0 * norm.sf(np.abs(self.z_))
        self.conf_low_ = self.coef_ - z * self.std_error_
        self.conf_high_ = self.coef_ + z * self.std_error_
        return self

    def _eta(self, times: Array, x_row: Array) -> tuple[Array, Array]:
        """Log cumulative hazard and spline derivative at `times` for one covariate row."""
        u = np.log(times)
        basis, deriv = _rcs_basis(u, self._knots)
        gamma = self.coef_[: self._n_spline]
        beta = self.coef_[self._n_spline :]
        lp = float(x_row @ beta) if beta.size else 0.0
        return basis @ gamma + lp, deriv @ gamma

    def predict(
        self,
        newdata: Any = None,
        *,
        type: str = "survival",
        times: Any = None,
        format: str | None = None,
    ) -> Any:
        r"""Predict survival probability, hazard, or cumulative hazard from the fitted model.

        Generates predictions from a fitted Royston-Parmar flexible parametric model. Pass
        `newdata=None` to predict for a baseline subject (all covariates set to 0, or training
        data mean if covariates are centered).

        The Royston-Parmar model flexibly estimates the baseline cumulative hazard via splines,
        then multiplies by $\exp(\eta)$ for each subject's covariate-adjusted log-hazard $\eta$.
        This produces smooth, covariate-adjusted survival and hazard curves.

        Three prediction types are available:

        1. **Survival** (`type="survival"`): Survival probabilities $S(t \mid x)$ at specified
           times. Useful for survival curves and prognosis.

        2. **Hazard** (`type="hazard"`): Instantaneous hazard $h(t \mid x)$ at specified times.
           Shows the rate of events at each time.

        3. **Cumulative hazard** (`type="cumhaz"`): Cumulative hazard $H(t \mid x)$ at specified
           times. Useful for risk quantification and comparisons.

        Parameters
        ----------
        newdata
            Covariate values for prediction. A DataFrame (Pandas or Polars), 2-D array, or
            `None` (the default). If `None`, uses baseline (all covariates `0` or the training
            data mean). Must have the same columns/features as the training data.
            A data frame may also hold other columns. The covariates are picked out by name and
            coded as they were at fit time, so the frame the model was fit on can be passed as is.
        type
            Prediction type (default `"survival"`):

            - `"survival"`: Survival probabilities $S(t \mid x) = \exp(-H(t \mid x))$. Returns a
              frame with `time` column and one column per subject.
            - `"hazard"`: Instantaneous hazard $h(t \mid x) = dH(t \mid x)/dt$. Returns a frame
              with `time` column and one column per subject.
            - `"cumhaz"`: Cumulative hazard $H(t \mid x)$. Returns a frame with `time` column and
              one column per subject.

        times
            Query times at which to evaluate curves. An array-like of floats. Required unless
            a default grid is used. If None, may raise an error or use a default grid.
        format
            Output format for the returned frame: `None` (default), `"pandas"`, `"polars"`,
            or `"pyarrow"`. When `None`, a backend is auto-detected (Polars, then Pandas,
            then PyArrow).

        Returns
        -------
        DataFrame
            A DataFrame with columns `time` (query times) and `subject_1`, `subject_2`, etc.
            containing predictions for each subject (one row per query time). All three
            prediction types return the same DataFrame structure with different values.

        Raises
        ------
        ValueError
            If `type=` is not one of `"survival"`, `"hazard"`, or `"cumhaz"`.

        Details
        -------
        The Royston-Parmar model represents log cumulative hazard as a smooth spline function
        in log-time, with proportional-hazards covariate effects: $H(t \mid x) = \exp(\eta(t, x))$,
        where $\eta(t, x) = \text{spline}(\log t) + x^\top \beta$. The spline basis and knot
        locations are fitted to the training data; predictions use these fixed basis functions.

        Hazard is computed numerically as the derivative of cumulative hazard, so predictions
        may be slightly noisy if times are coarsely spaced. For smooth hazard predictions,
        use a fine query grid.

        Predictions assume the model is well-specified and fit the training data adequately.

        Examples
        --------
        Read predicted survival probabilities off the fitted curves at chosen times. Here are
        the estimates at 180 and 365 days for the first two subjects; pass `format=` to choose
        the backend (here, Polars):

        ```{python}
        import greenwood as gw

        # Load the data
        lung = gw.load_dataset("lung", backend="polars")
        rp = gw.RoystonParmar(df=3).fit("Surv(time, status) ~ age + sex", data=lung)

        # Predict survival probabilities at 180 and 365 days for two subjects
        rp.predict(
            lung[:2], type="survival", times=[180, 365], format="polars"
        )
        ```

        Predict the instantaneous hazard (force of mortality) at those same times:

        ```{python}
        # Predict instantaneous hazard at the same time points
        rp.predict(
            lung[:2], type="hazard", times=[180, 365], format="polars"
        )
        ```

        Predict cumulative hazard (total risk accumulated by time t):

        ```{python}
        # Predict cumulative hazard at the same time points
        rp.predict(
            lung[:2], type="cumhaz", times=[180, 365], format="polars"
        )
        ```

        Predict for a baseline subject (covariates all zero):

        ```{python}
        # Predict for a baseline subject with all covariates set to zero
        rp.predict(type="survival", times=[180, 365], format="polars")
        ```
        """
        if newdata is None:
            x = np.zeros((1, max(self.coef_.size - self._n_spline, 0)))
        else:
            x = self._design_spec.transform(newdata)
        query = np.atleast_1d(np.asarray(times, dtype=float))
        columns: dict[str, Array] = {"time": query}
        for i in range(x.shape[0]):
            eta, sprime = self._eta(query, x[i])
            log_s = _link_log_survival(self.scale, eta)
            if type == "cumhaz":
                columns[f"subject_{i + 1}"] = -log_s
            elif type == "survival":
                columns[f"subject_{i + 1}"] = np.exp(log_s)
            elif type == "hazard":
                log_neg_dlogs = _link_log_neg_dlogS(self.scale, eta)
                columns[f"subject_{i + 1}"] = np.exp(log_neg_dlogs) * sprime / query
            else:
                raise ValueError(
                    f"Unknown predict type {type!r}; use 'survival', 'hazard', or 'cumhaz'."
                )
        return to_dataframe(columns, format=format)

    def predict_quantile(
        self,
        newdata: Any = None,
        *,
        p: Any = 0.5,
        ci: bool = False,
        format: str | None = None,
    ) -> Any:
        r"""Predict survival-time quantiles for each subject.

        The quantile at failure probability $p$ is the time $t$ at which $S(t \mid x) = 1 - p$,
        found by solving $\exp(s(\log t) + x^\top \beta) = -\log(1 - p)$ via root-finding on the
        smooth spline-based log cumulative hazard.

        When `ci=True`, confidence intervals are computed via the delta method on the log cumulative
        hazard. At the quantile, the variance of the log-quantile is
        $\text{Var}(\eta) / (\partial \eta / \partial \log t)^2$, where the denominator is the
        spline derivative evaluated at the quantile.

        Parameters
        ----------
        newdata
            Covariate values for prediction. A DataFrame (Pandas or Polars), 2-D array, or `None`
            (the default). If `None`, uses baseline (all covariates 0).
            A data frame may also hold other columns. The covariates are picked out by name and
            coded as they were at fit time, so the frame the model was fit on can be passed as is.
        p
            Failure probability or probabilities at which to compute quantiles. Can be a scalar
            (e.g., `0.5` for median) or array-like (e.g., `[0.25, 0.5, 0.75]` for quartiles). Must
            be in (0, 1). Default is `0.5`.
        ci
            If `True`, include confidence intervals. Default is `False`.
        format
            Output format: `None` (auto-detect), `"pandas"`, `"polars"`, or `"pyarrow"`.

        Returns
        -------
        DataFrame
            A DataFrame with a `p` column listing the failure probabilities, and columns
            `subject_1`, `subject_2`, etc. containing the corresponding quantile for each
            subject. With `ci=True`, additional `subject_N_lower` and `subject_N_upper`
            columns are included.

        Examples
        --------
        ```{python}
        import greenwood as gw

        lung = gw.load_dataset("lung", backend="polars")
        rp = gw.RoystonParmar(df=3).fit("Surv(time, status) ~ age + sex", data=lung)

        # Predicted survival-time quartiles for three subjects
        rp.predict_quantile(lung[:3], p=[0.25, 0.5, 0.75], format="polars")
        ```

        With confidence intervals at the median:

        ```{python}
        rp.predict_quantile(lung[:3], p=0.5, ci=True, format="polars")
        ```
        """
        from scipy.optimize import brentq

        p_arr = np.atleast_1d(np.asarray(p, dtype=float))
        if np.any(p_arr <= 0.0) or np.any(p_arr >= 1.0):
            raise ValueError("p must be in (0, 1).")

        if newdata is None:
            x = np.zeros((1, max(self.coef_.size - self._n_spline, 0)))
        else:
            x = self._design_spec.transform(newdata)

        gamma = self.coef_[: self._n_spline]
        beta = self.coef_[self._n_spline :]
        knots = self._knots

        lo = float(knots[0]) - 5.0
        hi = float(knots[-1]) + 5.0

        n_subj = x.shape[0]
        n_p = len(p_arr)
        quantiles = np.full((n_p, n_subj), np.nan)

        for i in range(n_subj):
            lp = float(x[i] @ beta) if beta.size else 0.0

            for k, pk in enumerate(p_arr):
                target = _link_eta_target(self.scale, float(pk))

                def _root_fn(u: float, _lp: float = lp, _tgt: float = target) -> float:
                    basis, _ = _rcs_basis(np.array([u]), knots)
                    return float((basis @ gamma)[0]) + _lp - _tgt

                try:
                    u_q: float = brentq(_root_fn, lo, hi)  # type: ignore[assignment]
                    quantiles[k, i] = np.exp(u_q)
                except ValueError:
                    pass

        columns: dict[str, Any] = {"p": p_arr}

        if ci:
            z_val = float(norm.ppf(1.0 - (1.0 - self.conf_level) / 2.0))
            lower = np.full((n_p, n_subj), np.nan)
            upper = np.full((n_p, n_subj), np.nan)

            for k in range(n_p):
                for i in range(n_subj):
                    if np.isnan(quantiles[k, i]):
                        continue

                    u_q = np.log(quantiles[k, i])
                    basis_q, deriv_q = _rcs_basis(np.array([u_q]), knots)
                    d_eta_d_u = float((deriv_q @ gamma)[0])

                    grad_eta = np.zeros(len(self.coef_))
                    grad_eta[: self._n_spline] = basis_q.ravel()
                    if beta.size:
                        grad_eta[self._n_spline :] = x[i]

                    var_eta = float(grad_eta @ self.vcov_ @ grad_eta)
                    se_log_q = np.sqrt(max(var_eta, 0.0)) / abs(d_eta_d_u)

                    lower[k, i] = np.exp(u_q - z_val * se_log_q)
                    upper[k, i] = np.exp(u_q + z_val * se_log_q)

            for i in range(n_subj):
                columns[f"subject_{i + 1}"] = quantiles[:, i]
                columns[f"subject_{i + 1}_lower"] = lower[:, i]
                columns[f"subject_{i + 1}_upper"] = upper[:, i]
        else:
            for i in range(n_subj):
                columns[f"subject_{i + 1}"] = quantiles[:, i]

        return to_dataframe(columns, format=format)

    def predict_median(
        self,
        newdata: Any = None,
        *,
        ci: bool = False,
        format: str | None = None,
    ) -> Any:
        r"""Predict the median survival time for each subject.

        Convenience wrapper around `predict_quantile(p=0.5)`. See
        `~~greenwood.RoystonParmar.predict_quantile` for full documentation.

        Parameters
        ----------
        newdata
            Covariate values for prediction. A DataFrame (Pandas or Polars), 2-D array,
            or `None` (the default). If `None`, uses baseline (all covariates 0).
            A data frame may also hold other columns. The covariates are picked out by name and
            coded as they were at fit time, so the frame the model was fit on can be passed as is.
        ci
            If `True`, include confidence intervals. Default is `False`.
        format
            Output format: `None` (auto-detect), `"pandas"`, `"polars"`, or `"pyarrow"`.

        Returns
        -------
        DataFrame
            A single-row DataFrame with columns `p`, `subject_1`, `subject_2`, etc.
            containing the median survival time for each subject. With `ci=True`,
            additional `subject_N_lower` and `subject_N_upper` columns are included.

        Examples
        --------
        ```{python}
        import greenwood as gw

        lung = gw.load_dataset("lung", backend="polars")
        rp = gw.RoystonParmar(df=3).fit("Surv(time, status) ~ age + sex", data=lung)

        rp.predict_median(lung[:3], format="polars")
        ```

        With confidence intervals:

        ```{python}
        rp.predict_median(lung[:3], ci=True, format="polars")
        ```
        """
        return self.predict_quantile(newdata, p=0.5, ci=ci, format=format)

    def predict_expectation(
        self,
        newdata: Any = None,
        *,
        tau: float,
        ci: bool = False,
        format: str | None = None,
    ) -> Any:
        r"""Predict the expected (restricted mean) survival time for each subject.

        The restricted mean survival time (RMST) up to horizon $\tau$ is
        $\mathrm{RMST}_i(\tau) = \int_0^{\tau} S(t \mid x_i)\, dt$, where
        $S(t \mid x_i) = \exp(-\exp(s(\log t) + x_i^\top \beta))$ is the smooth spline-based
        survival function. The integral is computed by numerical quadrature.

        When `ci=True`, confidence intervals are computed via the delta method. The gradient of the
        RMST in the parameters is the integral of $\partial S(t \mid x_i) / \partial \theta$ over
        $[0, \tau]$, and the limits are the estimate plus or minus the normal quantile times the
        standard error.

        Parameters
        ----------
        newdata
            Covariate values for prediction. A DataFrame (Pandas or Polars), 2-D array, or `None`
            (the default). If `None`, uses baseline (all covariates 0).
            A data frame may also hold other columns. The covariates are picked out by name and
            coded as they were at fit time, so the frame the model was fit on can be passed as is.
        tau
            The restriction time (time horizon). Must be positive.
        ci
            If `True`, include confidence intervals. Default is `False`.
        format
            Output format: `None` (auto-detect), `"pandas"`, `"polars"`, or `"pyarrow"`.

        Returns
        -------
        DataFrame
            A DataFrame with a `tau` column and columns `subject_1`, `subject_2`, etc. containing
            the RMST for each subject. With `ci=True`, additional `subject_N_lower` and
            `subject_N_upper` columns are included.

        Examples
        --------
        ```{python}
        import greenwood as gw

        lung = gw.load_dataset("lung", backend="polars")
        rp = gw.RoystonParmar(df=3).fit("Surv(time, status) ~ age + sex", data=lung)

        # Expected survival time up to one year for three subjects
        rp.predict_expectation(lung[:3], tau=365, format="polars")
        ```

        With confidence intervals:

        ```{python}
        rp.predict_expectation(lung[:3], tau=365, ci=True, format="polars")
        ```
        """
        from scipy.integrate import quad

        tau_val = float(tau)
        if tau_val <= 0.0:
            raise ValueError(f"tau must be positive, got {tau_val}.")

        if newdata is None:
            x = np.zeros((1, max(self.coef_.size - self._n_spline, 0)))
        else:
            x = self._design_spec.transform(newdata)

        gamma = self.coef_[: self._n_spline]
        beta = self.coef_[self._n_spline :]
        knots = self._knots

        n_subj = x.shape[0]
        rmst = np.full(n_subj, np.nan)

        for i in range(n_subj):
            lp = float(x[i] @ beta) if beta.size else 0.0

            def _sf(t: float, _lp: float = lp) -> float:
                if t <= 0.0:
                    return 1.0
                u = np.log(t)
                basis, _ = _rcs_basis(np.array([u]), knots)
                eta = float((basis @ gamma)[0]) + _lp
                return float(np.exp(_link_log_survival(self.scale, np.array([eta]))[0]))

            val, _ = quad(_sf, 0.0, tau_val, limit=200)
            rmst[i] = val

        tau_arr = np.atleast_1d(np.asarray(tau_val, dtype=float))
        columns: dict[str, Any] = {"tau": tau_arr}

        if ci:
            z_val = float(norm.ppf(1.0 - (1.0 - self.conf_level) / 2.0))
            lower = np.full(n_subj, np.nan)
            upper = np.full(n_subj, np.nan)

            for i in range(n_subj):
                lp = float(x[i] @ beta) if beta.size else 0.0

                # The gradient of the RMST in the parameters is the integral over [0, tau] of
                # dS/dtheta = (dS/deta) * deta/dtheta, so the delta method keeps the covariance of
                # S at different times.
                def _ds_dtheta(t: float, j: int, _lp: float = lp, _xi: Array = x[i]) -> float:
                    if t <= 0.0:
                        return 0.0
                    basis, _ = _rcs_basis(np.array([np.log(t)]), knots)
                    eta_arr = np.array([float((basis @ gamma)[0]) + _lp])
                    s_val = float(np.exp(_link_log_survival(self.scale, eta_arr)[0]))
                    neg_dlogs = float(np.exp(_link_log_neg_dlogS(self.scale, eta_arr)[0]))
                    d_eta = basis[0, j] if j < self._n_spline else _xi[j - self._n_spline]
                    return -s_val * neg_dlogs * float(d_eta)

                grad = np.array(
                    [
                        quad(_ds_dtheta, 0.0, tau_val, args=(j,), limit=200)[0]
                        for j in range(len(self.coef_))
                    ]
                )
                var_sum = float(grad @ self.vcov_ @ grad)

                se_rmst = np.sqrt(max(var_sum, 0.0))
                lower[i] = rmst[i] - z_val * se_rmst
                upper[i] = rmst[i] + z_val * se_rmst

            for i in range(n_subj):
                columns[f"subject_{i + 1}"] = np.array([rmst[i]])
                columns[f"subject_{i + 1}_lower"] = np.array([lower[i]])
                columns[f"subject_{i + 1}_upper"] = np.array([upper[i]])
        else:
            for i in range(n_subj):
                columns[f"subject_{i + 1}"] = np.array([rmst[i]])

        return to_dataframe(columns, format=format)

    def _inverse_times(self, x: Array, p: Array) -> Array:
        r"""Survival times at failure probabilities `p` (one row per replicate) for design `x`.

        Each time solves $s(\log t; \gamma) = g^{-1}(1 - p) - x^\top \beta$, found by bisection
        on all the draws at once. The spline increases in $\\log t$ and is linear beyond the
        boundary knots, so the bracket is widened until it holds every root.
        """
        gamma = self.coef_[: self._n_spline]
        beta = self.coef_[self._n_spline :]
        knots = self._knots
        lp = x @ beta if beta.size else np.zeros(x.shape[0])
        hazard = self.scale == "hazard"
        target = np.log(-np.log1p(-p)) if hazard else np.log(p) - np.log1p(-p)
        target = target - lp[None, :]

        def above(u: Array) -> Array:
            basis, _ = _rcs_basis(u.ravel(), knots)
            return (basis @ gamma).reshape(u.shape) > target

        width = float(knots[-1] - knots[0]) + 10.0
        lo = np.full(p.shape, float(knots[0]) - 5.0)
        hi = np.full(p.shape, float(knots[-1]) + 5.0)
        for _ in range(60):
            low_high = above(lo)
            high_low = ~above(hi)
            if not (low_high.any() or high_low.any()):
                break
            lo = np.where(low_high, lo - width, lo)
            hi = np.where(high_low, hi + width, hi)
            width *= 2.0
        else:
            raise ValueError("The fitted spline doesn't reach every draw, so it can't be inverted.")
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            up = above(mid)
            hi = np.where(up, mid, hi)
            lo = np.where(up, lo, mid)
            if np.all(hi - lo <= 1e-13 * np.maximum(np.abs(mid), 1.0)):
                break
        return np.exp(0.5 * (lo + hi))

    def simulate(
        self,
        newdata: Any = None,
        *,
        n_sim: int = 1,
        censor_time: Any = None,
        seed: int | None = None,
        format: str | None = None,
    ) -> Any:
        r"""Simulate survival times from the fitted model.

        Each subject's time is drawn from its fitted distribution by the inverse transform. A
        draw $u$ from the uniform distribution on $(0, 1)$ gives the time $\hat{t}_u$ at which
        the subject's survival curve falls to $1 - u$, the quantile at failure probability $u$
        (see `predict_quantile()`). The spline is linear in $\log t$ beyond its boundary knots,
        so a draw in either tail extrapolates the curve. The draws use the estimates as if they
        were the true values, so the times vary through the draws alone.

        Parameters
        ----------
        newdata
            Covariate values of the subjects to simulate, one per row. A DataFrame (Pandas or
            Polars), 2-D array, or `None` (the default). If `None`, the rows the model was fit on
            are used, so each replicate has the size and covariates of the training data. (This
            differs from `predict()`, where `None` gives a baseline subject.)
        n_sim
            The number of replicates. Default is `1`.
        censor_time
            A censoring time, as one number for every subject or one per subject. A simulated
            time beyond it is cut back to it and censored (status 0). Default is `None`, which
            leaves every time observed.
        seed
            Seed for the random number generator, so that the draws can be repeated.
        format
            Output format: `None` (auto-detect), `"pandas"`, `"polars"`, or `"pyarrow"`.

        Returns
        -------
        DataFrame
            One row per subject in each replicate, ordered by replicate: `sim` (the replicate,
            from 1), `subject` (the row of `newdata`, from 1), `time`, and `status` (1 for an
            event and 0 for a censored time).

        Examples
        --------
        Draw two survival times for each of three patients, with censoring at two years:

        ```{python}
        import greenwood as gw

        lung = gw.load_dataset("lung", backend="polars")
        rp = gw.RoystonParmar(df=3).fit("Surv(time, status) ~ age + sex", data=lung)

        rp.simulate(lung[:3], n_sim=2, censor_time=730, seed=1, format="polars")
        ```
        """
        x = self._x if newdata is None else self._design_spec.transform(newdata)
        p = draw_uniforms(n_sim, x.shape[0], seed)
        time = self._inverse_times(x, p)
        return simulation_frame(time, np.ones(time.shape), censor_time=censor_time, format=format)

    def _coefficient_columns(self) -> dict[str, Any]:
        return {
            "term": self.term_names_,
            "estimate": self.coef_,
            "std_error": self.std_error_,
            "statistic": self.z_,
            "p_value": self.p_value_,
            "conf_low": self.conf_low_,
            "conf_high": self.conf_high_,
        }

    def to_frame(self, *, format: str | None = None) -> Any:
        """Return the coefficient table as a DataFrame.

        Exports one row per spline or covariate term with coefficient estimates, standard errors,
        Wald statistics, p-values, and confidence limits.

        Parameters
        ----------
        format
            Output format: `None` (default), `"pandas"`, `"polars"`, or `"pyarrow"`. When `None`, a
            backend is auto-detected (Polars, then Pandas, then PyArrow).

        Returns
        -------
        pandas.DataFrame, polars.DataFrame, or pyarrow.Table
            A tidy table with columns `term`, `estimate`, `std_error`, `statistic`, `p_value`,
            `conf_low`, and `conf_high`.

        Raises
        ------
        ImportError
            If the requested (or, when auto-detecting, any) DataFrame library is not installed.

        Examples
        --------
        Fit a Royston-Parmar model and export the coefficient table as a Polars frame:

        ```{python}
        import greenwood as gw

        # Load the data
        lung = gw.load_dataset("lung", backend="polars")
        rp = gw.RoystonParmar(df=3).fit("Surv(time, status) ~ age + sex", data=lung)

        # Export the coefficient table as a Polars DataFrame
        rp.to_frame(format="polars")
        ```

        Request a different backend with `format=`:

        ```{python}
        # Export the same table as a Pandas DataFrame
        rp.to_frame(format="pandas")
        ```
        """
        return to_dataframe(self._coefficient_columns(), format=format)


def _tidy_rp(model: RoystonParmar, *, format: str | None = None, **_: Any) -> Any:
    return model.to_frame(format=format)


def _glance_rp(model: RoystonParmar, *, format: str | None = None, **_: Any) -> Any:
    n_params = len(model.coef_)
    return to_dataframe(
        {
            "scale": [model.scale],
            "n": [model.n_],
            "nevent": [model.n_event_],
            "loglik": [model.loglik_],
            "aic": [-2.0 * model.loglik_ + 2.0 * n_params],
            "bic": [-2.0 * model.loglik_ + np.log(model.n_event_) * n_params],
            "df": [n_params],
            "n_knots": [model._n_spline - 1],
        },
        format=format,
    )


def _register_adapters() -> None:
    from .summaries import register_glance, register_tidier

    register_tidier("greenwood._flexible.RoystonParmar", _tidy_rp)
    register_glance("greenwood._flexible.RoystonParmar", _glance_rp)


_register_adapters()
