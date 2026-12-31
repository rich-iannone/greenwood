r"""Univariate parametric survival distributions.

`Parametric` fits a parametric survival distribution to right-, left-, or interval-censored data
(or counting-process data with delayed entry) by maximum likelihood, without covariates. This is
the one-sample analogue of `AFT`: instead of modelling how covariates shift the survival-time
distribution, `Parametric` estimates the distribution parameters themselves (e.g., Weibull shape
and scale).

Four families are supported:

- `"weibull"`: shape `k` and scale `\lambda`; $S(t) = \exp\!\bigl(-(t/\lambda)^k\bigr)$.
- `"exponential"`: rate `\lambda`; constant hazard $h(t) = \lambda$.
- `"lognormal"`: location `\mu` and scale `\sigma` of $\log T$.
- `"loglogistic"`: scale `\alpha` and shape `\beta`; $S(t) = 1/(1+(t/\alpha)^\beta)$.

Internally every family is fitted in the AFT location-scale parameterisation
($\log T = \mu + \sigma\varepsilon$) and results are reported in the natural
parameterisation of each distribution.

The standalone helper `compare_distributions()` fits all four families to the same data and
returns an AIC/BIC comparison table for model selection.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from scipy.stats import norm

from ._backends import to_dataframe
from ._outcome import bind_fit_inputs
from ._parametric import (
    _aft_newton,
    _censored_times,
    _entry_times,
    _error_quantile,
    _log_density_survival,
    _log_entry,
    _mean_survival_aft,
    _Response,
)
from ._repr import dropped_note
from ._simulate import draw_uniforms, positive_count, simulation_frame

if TYPE_CHECKING:
    from ._outcome import Outcome
    from ._surv import Surv

__all__ = ["Parametric", "compare_distributions"]

Array = npt.NDArray[Any]

# Distribution parameter names in display order.
_PARAM_NAMES: dict[str, list[str]] = {
    "weibull": ["shape", "scale"],
    "exponential": ["rate"],
    "lognormal": ["mu", "sigma"],
    "loglogistic": ["alpha", "beta"],
}


class Parametric:
    r"""Univariate parametric survival distribution.

    Fits a parametric survival distribution to right-, left-, or interval-censored data, or to
    counting-process data with delayed entry, by maximum likelihood, without covariates. The
    result is a fully specified distribution that provides survival, hazard, density, quantile,
    and mean-life predictions.

    Use this when you want to explore which distributional family best describes your data (Weibull
    vs. log-normal vs. log-logistic) before moving to regression modelling, or when the scientific
    question is simply "what is the median survival time and its uncertainty?"

    Parameters
    ----------
    dist
        Distribution family: `"weibull"` (default), `"exponential"`, `"lognormal"`, or
        `"loglogistic"`. For the generalized gamma, fit `AFT(dist="gengamma")`, which estimates
        its shape along with the scale.
    conf_level
        Confidence level for parameter intervals (default `0.95`).

    Returns
    -------
    Parametric
        The fitted estimator (after calling `~~greenwood.Parametric.fit()`), with attributes
        `params_`, `std_error_`{.gd-no-link}, `conf_low_`{.gd-no-link}, `conf_high_`{.gd-no-link},
        `loglik_`, `aic_`, `bic_`, `n_`, and `n_event_`.

    Details
    -------
    Internally every family is fitted in the AFT location–scale parameterisation
    ($\log T = \mu + \sigma\varepsilon$), and results are reported back in the natural
    parameterisation of each distribution (e.g., Weibull shape and scale). Standard errors
    are obtained via the delta method applied to the observed information matrix.

    Model selection between families is straightforward: lower AIC (or BIC) indicates a
    better fit. Use `compare_distributions()` to rank all four families at once.

    Examples
    --------
    Fit a Weibull distribution to the lung cancer dataset and inspect the parameter
    estimates:

    ```{python}
    import greenwood as gw

    # Load data and name the response columns
    lung = gw.load_dataset("lung", backend="polars")
    death = gw.Outcome.surv(time="time", event="status")

    # Fit a Weibull distribution and display the parameter estimates
    fit = gw.Parametric(dist="weibull").fit(death, data=lung)
    fit
    ```

    To quickly compare all four distributions and pick the best-fitting family, use the
    companion function `compare_distributions()`:

    ```{python}
    # Compare all four distribution families by AIC
    gw.compare_distributions(death, data=lung, format="polars")
    ```
    """

    def __init__(self, dist: str = "weibull", *, conf_level: float = 0.95) -> None:
        if dist == "gengamma":
            raise ValueError(
                "Parametric fits the four two-parameter families, not the generalized gamma. Use "
                "AFT(dist='gengamma'), which estimates the shape Q along with the scale."
            )
        if dist not in _PARAM_NAMES:
            raise ValueError(f"dist must be one of {sorted(_PARAM_NAMES)}, got {dist!r}.")
        if not 0.0 < conf_level < 1.0:
            raise ValueError(f"conf_level must be in (0, 1), got {conf_level}.")
        self.dist = dist
        self.conf_level = conf_level

    # -- repr ----------------------------------------------------------------

    def __repr__(self) -> str:
        if not hasattr(self, "params_"):
            return f"Parametric(dist={self.dist!r}, conf_level={self.conf_level}) <unfitted>"
        from ._repr import align_table, num

        names = list(self.params_.keys())
        rows = [[num(self.params_[n]), num(self.std_error_[n])] for n in names]
        table = align_table(["estimate", "std_error"], rows, names)
        return "\n".join(
            [
                f"Parametric ({self.dist} distribution)",
                "",
                table,
                "",
                f"n = {self.n_}, events = {self.n_event_}{dropped_note(self)}",
                f"Log-likelihood = {num(self.loglik_)}",
                f"AIC = {num(self.aic_)}, BIC = {num(self.bic_)}",
            ]
        )

    # -- fit -----------------------------------------------------------------

    def fit(self, surv: Surv | Outcome | str, *, data: Any = None) -> Parametric:
        r"""Fit the distribution to censored survival data by maximum likelihood.

        Maximises the likelihood of the parametric model $\log T = \mu + \sigma\varepsilon$
        (intercept-only AFT) over the observed and censored times. The result is stored on the
        fitted object and reported in the natural parameterisation of each distribution.

        Parameters
        ----------
        surv
            A `Surv` response. A right-censored one is built with `Surv(time=..., event=...)`, a
            left-censored one with `type="left"`, and an interval-censored one with
            `type="interval"` or `type="interval2"`. An interval whose lower bound is 0 (or
            missing) is left-censored at its upper bound, and one whose bounds are equal is an exact
            time. A counting-process (start, stop] response gives each row an entry time, and
            its likelihood is conditioned on surviving to it (left truncation). An
            `Outcome` or a formula string such as `'Surv(time, status == 2)'` is also accepted,
            with its columns read from `data`.
        data
            A data frame (pandas, Polars, PyArrow, DuckDB, a lazy frame, ...) holding the columns
            named by the response. When `surv`{.gd-no-link} is an `Outcome` or a formula, rows with
            a missing value in any column used are dropped before fitting. A missing interval
            bound is the exception, since it leaves that side of the interval open.

        Returns
        -------
        Parametric
            The fitted object (for method chaining), with attributes `params_`,
            `std_error_`{.gd-no-link}, `loglik_`, `aic_`, `bic_`, etc.

        Examples
        --------
        Fit a log-normal distribution and view the estimated parameters with their standard
        errors:

        ```{python}
        import greenwood as gw

        # Load data and name the response columns
        lung = gw.load_dataset("lung", backend="polars")
        death = gw.Outcome.surv(time="time", event="status")

        # Fit a log-normal distribution
        gw.Parametric(dist="lognormal").fit(death, data=lung)
        ```

        If deaths were only recorded at visits every 90 days, each one is known to lie between
        the visits on either side of it. A missing `upper` keeps a censored patient
        right-censored:

        ```{python}
        import polars as pl

        visit = ((pl.col("time") - 1) // 90) * 90
        died = pl.col("status") == 2
        visits = lung.with_columns(
            lower=pl.when(died).then(visit).otherwise(pl.col("time")),
            upper=pl.when(died).then(visit + 90),
        )
        visit_death = gw.Outcome.surv(time="lower", time2="upper", type="interval2")

        gw.Parametric(dist="lognormal").fit(visit_death, data=visits)
        ```
        """
        bound = bind_fit_inputs(
            surv,
            data=data,
            estimator="Parametric",
        )
        surv = bound.surv
        data = bound.data
        self._n_input = bound.n_input
        self.n_dropped_ = bound.n_dropped

        time, time2, code = _censored_times(surv, estimator="Parametric")
        entry = _entry_times(surv)
        with np.errstate(invalid="ignore"):
            keep = ~np.isnan(code) & ~np.isnan(entry) & (time > 0)
        time, time2, code, entry = time[keep], time2[keep], code[keep], entry[keep]
        response = _Response(np.log(time), np.log(time2), code, _log_entry(entry))

        # The intercept-only AFT model, fit by Newton-Raphson with its exact information.
        has_scale = self.dist != "exponential"
        x = np.ones((time.shape[0], 1))
        params, loglik, info, converged = _aft_newton(x, response, self.dist)
        if not converged:
            warnings.warn(f"The {self.dist} fit didn't converge.", stacklevel=2)
        vcov_raw = np.linalg.inv((info + info.T) / 2.0)

        # Store the AFT location-scale parameterisation.
        self._mu = float(params[0])
        self._log_sigma = float(params[1]) if has_scale else 0.0
        self._sigma = float(np.exp(self._log_sigma))
        self._vcov_raw = vcov_raw  # on (mu, log_sigma) scale
        self.loglik_ = loglik
        self.n_ = int(keep.sum())
        self.n_dropped_ = max(getattr(self, "_n_input", self.n_) - self.n_, 0)
        # Every row that isn't right-censored holds an event, at a known time or within bounds.
        self.n_event_ = int(np.sum(code != 0))

        # Natural parameters, SEs, and CIs.
        self._compute_natural_params()

        # AIC / BIC.
        n_params = 2 if has_scale else 1
        self.aic_ = -2.0 * self.loglik_ + 2.0 * n_params
        self.bic_ = -2.0 * self.loglik_ + np.log(self.n_) * n_params

        return self

    def _compute_natural_params(self) -> None:
        """Derive natural distribution parameters and SEs from the AFT fit."""
        mu = self._mu
        sigma = self._sigma
        vcov = self._vcov_raw
        z_val = float(norm.ppf(1.0 - (1.0 - self.conf_level) / 2.0))

        if self.dist == "weibull":
            shape = 1.0 / sigma
            scale = np.exp(mu)
            # Delta method SEs: shape = exp(-log_sigma), scale = exp(mu).
            se_shape = shape * np.sqrt(vcov[1, 1])
            se_scale = scale * np.sqrt(vcov[0, 0])
            self.params_ = {"shape": shape, "scale": scale}
            self.std_error_ = {"shape": se_shape, "scale": se_scale}
            self.conf_low_ = {"shape": shape - z_val * se_shape, "scale": scale - z_val * se_scale}
            self.conf_high_ = {
                "shape": shape + z_val * se_shape,
                "scale": scale + z_val * se_scale,
            }

        elif self.dist == "exponential":
            rate = np.exp(-mu)
            se_rate = rate * np.sqrt(vcov[0, 0])
            self.params_ = {"rate": rate}
            self.std_error_ = {"rate": se_rate}
            self.conf_low_ = {"rate": rate - z_val * se_rate}
            self.conf_high_ = {"rate": rate + z_val * se_rate}

        elif self.dist == "lognormal":
            se_mu = np.sqrt(vcov[0, 0])
            se_sigma = sigma * np.sqrt(vcov[1, 1])
            self.params_ = {"mu": mu, "sigma": sigma}
            self.std_error_ = {"mu": se_mu, "sigma": se_sigma}
            self.conf_low_ = {"mu": mu - z_val * se_mu, "sigma": sigma - z_val * se_sigma}
            self.conf_high_ = {"mu": mu + z_val * se_mu, "sigma": sigma + z_val * se_sigma}

        else:  # loglogistic
            alpha = np.exp(mu)
            beta = 1.0 / sigma
            se_alpha = alpha * np.sqrt(vcov[0, 0])
            se_beta = beta * np.sqrt(vcov[1, 1])
            self.params_ = {"alpha": alpha, "beta": beta}
            self.std_error_ = {"alpha": se_alpha, "beta": se_beta}
            self.conf_low_ = {
                "alpha": alpha - z_val * se_alpha,
                "beta": beta - z_val * se_beta,
            }
            self.conf_high_ = {
                "alpha": alpha + z_val * se_alpha,
                "beta": beta + z_val * se_beta,
            }

        self.vcov_ = vcov

    # -- prediction methods --------------------------------------------------

    def survival(self, times: Any) -> Array:
        r"""Survival function $S(t) = P(T > t)$ at the given times.

        Returns the probability that a subject survives beyond each requested time under the
        fitted parametric distribution. Unlike the non-parametric Kaplan–Meier estimate, this
        gives a smooth curve that can be evaluated at any time point, including beyond the
        last observed event.

        Parameters
        ----------
        times
            Query times (array-like of positive floats).

        Returns
        -------
        ndarray
            Survival probabilities, same length as `times`.

        Details
        -------
        The survival probability is computed from the fitted location–scale model as
        $S(t) = 1 - F_\varepsilon\!\bigl((\log t - \mu)/\sigma\bigr)$, where
        $F_\varepsilon$ is the CDF of the standardised error distribution.

        Examples
        --------
        Evaluate the fitted Weibull survival function at a few clinically relevant time
        points (100, 200, 365, and 500 days):

        ```{python}
        import greenwood as gw

        # Load data and fit a Weibull distribution
        lung = gw.load_dataset("lung", backend="polars")
        death = gw.Outcome.surv(time="time", event="status")
        fit = gw.Parametric(dist="weibull").fit(death, data=lung)
        # Evaluate survival probabilities at selected time points
        fit.survival(times=[100, 200, 365, 500])
        ```
        """
        t = np.atleast_1d(np.asarray(times, dtype=float))
        z = (np.log(t) - self._mu) / self._sigma
        _, log_s = _log_density_survival(self.dist, z)
        return np.exp(log_s)

    def cumulative_hazard(self, times: Any) -> Array:
        r"""Cumulative hazard function $H(t) = -\log S(t)$ at the given times.

        The cumulative hazard summarises the total accumulated risk up to time $t$. It
        increases monotonically from zero and is unbounded. A steeper rise indicates higher
        event rates over that interval.

        Parameters
        ----------
        times
            Query times (array-like of positive floats).

        Returns
        -------
        ndarray
            Cumulative hazard values, same length as `times`.

        Details
        -------
        Computed as the negative log of the survival function: $H(t) = -\log S(t)$. For
        a Weibull distribution this simplifies to $H(t) = (t/\lambda)^k$.

        Examples
        --------
        Compute the cumulative hazard at several time points under a fitted Weibull model:

        ```{python}
        import greenwood as gw

        # Load data and fit a Weibull distribution
        lung = gw.load_dataset("lung", backend="polars")
        death = gw.Outcome.surv(time="time", event="status")
        fit = gw.Parametric(dist="weibull").fit(death, data=lung)

        # Compute cumulative hazard at selected time points
        fit.cumulative_hazard(times=[100, 200, 365, 500])
        ```
        """
        return -np.log(self.survival(times))

    def hazard(self, times: Any) -> Array:
        r"""Hazard function $h(t) = f(t) / S(t)$ at the given times.

        The hazard (or hazard rate) gives the instantaneous risk of the event at time $t$,
        conditional on survival up to that time. Its shape reveals whether risk is increasing,
        decreasing, or constant over time. This shape is a signature feature of each
        distribution family.

        Parameters
        ----------
        times
            Query times (array-like of positive floats).

        Returns
        -------
        ndarray
            Hazard rate values, same length as `times`.

        Details
        -------
        The hazard is the ratio of the density to the survival function:
        $h(t) = f(t) / S(t)$. For a Weibull distribution, the hazard is monotone (increasing
        when shape > 1, decreasing when shape < 1, constant when shape = 1). For a
        log-logistic distribution, the hazard is non-monotone (rises then falls when
        shape > 1).

        Examples
        --------
        Evaluate the instantaneous hazard rate at several time points under a fitted Weibull
        model:

        ```{python}
        import greenwood as gw

        # Load data and fit a Weibull distribution
        lung = gw.load_dataset("lung", backend="polars")
        death = gw.Outcome.surv(time="time", event="status")
        fit = gw.Parametric(dist="weibull").fit(death, data=lung)

        # Evaluate the instantaneous hazard rate at selected time points
        fit.hazard(times=[100, 200, 365, 500])
        ```
        """
        t = np.atleast_1d(np.asarray(times, dtype=float))
        z = (np.log(t) - self._mu) / self._sigma
        log_f, log_s = _log_density_survival(self.dist, z)
        # f_T(t) = f_eps(z) / (sigma * t), h(t) = f_T(t) / S(t)
        log_hazard = log_f - log_s - np.log(self._sigma) - np.log(t)
        return np.exp(log_hazard)

    def density(self, times: Any) -> Array:
        r"""Probability density function $f(t)$ at the given times.

        Returns the density of the survival-time distribution. The density is the derivative
        of the CDF, so $f(t)\,dt$ gives the probability of the event occurring in a small
        interval around $t$. Useful for plotting the fitted distribution against a histogram
        of observed times.

        Parameters
        ----------
        times
            Query times (array-like of positive floats).

        Returns
        -------
        ndarray
            Density values, same length as `times`.

        Details
        -------
        Computed from the standardised density as
        $f_T(t) = f_\varepsilon(z) / (\sigma\,t)$, where
        $z = (\log t - \mu)/\sigma$.

        Examples
        --------
        Evaluate the Weibull density at a grid of time points:

        ```{python}
        import greenwood as gw

        # Load data and fit a Weibull distribution
        lung = gw.load_dataset("lung", backend="polars")
        death = gw.Outcome.surv(time="time", event="status")
        fit = gw.Parametric(dist="weibull").fit(death, data=lung)

        # Evaluate the density at selected time points
        fit.density(times=[100, 200, 365, 500])
        ```
        """
        t = np.atleast_1d(np.asarray(times, dtype=float))
        z = (np.log(t) - self._mu) / self._sigma
        log_f, _ = _log_density_survival(self.dist, z)
        # f_T(t) = f_eps(z) / (sigma * t)
        return np.exp(log_f - np.log(self._sigma) - np.log(t))

    def quantile(self, p: Any) -> Array:
        r"""Quantile function: survival-time quantiles at failure probabilities `p`.

        The quantile $t_p$ satisfies $P(T \le t_p) = p$, so `p=0.5` gives the median survival
        time, `p=0.25` the first quartile, etc. This is the inverse of the CDF and provides
        clinically interpretable time-to-event summaries.

        Parameters
        ----------
        p
            Failure probabilities in `(0, 1)`. Scalar or array-like.

        Returns
        -------
        ndarray
            Survival times corresponding to each probability.

        Details
        -------
        The quantile is computed analytically by inverting the standardised error distribution:
        $t_p = \exp\!\bigl(\mu + \sigma\,F_\varepsilon^{-1}(p)\bigr)$.

        Examples
        --------
        Compute the first quartile, median, and third quartile of survival time under a
        fitted Weibull model:

        ```{python}
        import greenwood as gw

        # Load data and fit a Weibull distribution
        lung = gw.load_dataset("lung", backend="polars")
        death = gw.Outcome.surv(time="time", event="status")
        fit = gw.Parametric(dist="weibull").fit(death, data=lung)

        # Compute the quartile survival times
        fit.quantile(p=[0.25, 0.5, 0.75])
        ```
        """
        p_arr = np.atleast_1d(np.asarray(p, dtype=float))
        w = _error_quantile(self.dist, p_arr)
        return np.exp(self._mu + self._sigma * w)

    def mean(self) -> float:
        r"""Expected survival time $E[T]$.

        Returns the mean (expected) survival time under the fitted distribution. This is the
        area under the survival curve from zero to infinity. For skewed survival distributions,
        the mean can differ substantially from the median.

        Returns
        -------
        float
            The mean survival time under the fitted distribution. Returns `inf` for
            log-logistic when $\beta \le 1$ (the mean is undefined in that regime).

        Details
        -------
        Closed-form expressions are used for each family:

        - Weibull / Exponential: $E[T] = e^\mu\,\Gamma(1 + \sigma)$
        - Log-normal: $E[T] = \exp(\mu + \sigma^2/2)$
        - Log-logistic ($\beta > 1$): $E[T] = \alpha\pi/\beta\,/\,\sin(\pi/\beta)$

        Examples
        --------
        Compute the mean survival time under a fitted Weibull model:

        ```{python}
        import greenwood as gw

        # Load data and fit a Weibull distribution
        lung = gw.load_dataset("lung", backend="polars")
        death = gw.Outcome.surv(time="time", event="status")
        fit = gw.Parametric(dist="weibull").fit(death, data=lung)

        # Compute the expected survival time
        fit.mean()
        ```
        """
        mu_arr = np.array([self._mu])
        return float(_mean_survival_aft(self.dist, mu_arr, self._sigma)[0])

    def median(self) -> float:
        r"""Median survival time (the 50th-percentile time).

        Returns the time at which half of subjects are expected to have experienced the event
        under the fitted distribution. The median is often preferred over the mean for
        reporting survival times because it is less sensitive to heavy tails.

        Returns
        -------
        float
            The time at which $S(t) = 0.5$.

        Examples
        --------
        Compute the median survival time under a fitted Weibull model:

        ```{python}
        import greenwood as gw

        # Load data and fit a Weibull distribution
        lung = gw.load_dataset("lung", backend="polars")
        death = gw.Outcome.surv(time="time", event="status")
        fit = gw.Parametric(dist="weibull").fit(death, data=lung)

        # Compute the median survival time
        fit.median()
        ```
        """
        return float(self.quantile(0.5)[0])

    def simulate(
        self,
        n: int | None = None,
        *,
        n_sim: int = 1,
        censor_time: Any = None,
        seed: int | None = None,
        format: str | None = None,
    ) -> Any:
        r"""Simulate survival times from the fitted distribution.

        Each time is drawn by the inverse transform. A draw $u$ from the uniform distribution on
        $(0, 1)$ gives the time $t_u = \exp(\hat{\mu} + \hat{\sigma} w_u)$, the quantile of the
        fitted distribution at failure probability $u$ (see `quantile()`). The draws use the
        estimates as if they were the true values, so the times vary through the draws alone.

        Parameters
        ----------
        n
            The number of times in each replicate. Default is `None`, which uses the number of
            observations the distribution was fit to.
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
            from 1), `subject` (from 1), `time`, and `status` (1 for an event and 0 for a
            censored time).

        Examples
        --------
        Draw five times from a Weibull distribution fit to `lung`, with censoring at one year:

        ```{python}
        import greenwood as gw

        lung = gw.load_dataset("lung", backend="polars")
        death = gw.Outcome.surv(time="time", event="status")
        fit = gw.Parametric(dist="weibull").fit(death, data=lung)

        fit.simulate(n=5, censor_time=365, seed=1, format="polars")
        ```
        """
        size = positive_count(self.n_ if n is None else n, "n")
        p = draw_uniforms(n_sim, size, seed)
        time = self.quantile(p)
        return simulation_frame(time, np.ones(time.shape), censor_time=censor_time, format=format)

    # -- export --------------------------------------------------------------

    def to_frame(self, *, format: str | None = None) -> Any:
        """Return the parameter estimates as a tidy DataFrame.

        One row per parameter, with columns `param`, `estimate`, `std_error`, `conf_low`, and
        `conf_high`.

        Parameters
        ----------
        format
            Output format: `None` (auto-detect), `"pandas"`, `"polars"`, or `"pyarrow"`.

        Returns
        -------
        DataFrame
            A tidy parameter table.

        Examples
        --------
        Export the parameter estimates as a Polars DataFrame for further analysis or
        reporting:

        ```{python}
        import greenwood as gw

        # Load data and fit a Weibull distribution
        lung = gw.load_dataset("lung", backend="polars")
        death = gw.Outcome.surv(time="time", event="status")
        fit = gw.Parametric(dist="weibull").fit(death, data=lung)

        # Export the parameter estimates as a Polars DataFrame
        fit.to_frame(format="polars")
        ```
        """
        names = list(self.params_.keys())
        return to_dataframe(
            {
                "param": names,
                "estimate": [self.params_[n] for n in names],
                "std_error": [self.std_error_[n] for n in names],
                "conf_low": [self.conf_low_[n] for n in names],
                "conf_high": [self.conf_high_[n] for n in names],
            },
            format=format,
        )


# ---------------------------------------------------------------------------
# Model comparison
# ---------------------------------------------------------------------------


def compare_distributions(
    surv: Surv | Outcome | str,
    *,
    data: Any = None,
    dists: list[str] | None = None,
    format: str | None = None,
) -> Any:
    r"""Fit multiple parametric distributions and return an AIC/BIC comparison table.

    This is the primary model-selection helper for univariate parametric survival analysis. It fits
    each distribution by maximum likelihood, then ranks them by AIC (lower is better). Use this
    early in an analysis to decide which distributional family best describes your data before
    moving on to regression modelling with `AFT`.

    Parameters
    ----------
    surv
        A right-, left-, or interval-censored `Surv` response, or a counting-process one for
        delayed entry. An `Outcome` or a formula response such as `'Surv(time, status == 2)'` is
        also accepted, with its columns read from `data`.
    data
        A data frame (pandas, Polars, PyArrow, DuckDB, a lazy frame, ...) holding the columns named
        by the response. When `surv`{.gd-no-link} is an `Outcome` or a formula, rows with a missing
        value in a response column are dropped first.
    dists
        Distribution families to compare. The default is all four:
        `["weibull", "exponential", "lognormal", "loglogistic"]`.
    format
        Output format: `None` (auto-detect), `"pandas"`, `"polars"`, or `"pyarrow"`.

    Returns
    -------
    DataFrame
        One row per distribution, sorted by AIC, with columns `dist`, `n_params`, `loglik`,
        `aic`{.gd-no-link}, and `bic`{.gd-no-link}.

    Details
    -------
    AIC (Akaike Information Criterion) and BIC (Bayesian Information Criterion) both penalise
    model complexity but differ in how strongly. AIC penalises by $2k$ (where $k$ is the number
    of parameters), while BIC penalises by $k \log n$, giving a stronger preference for simpler
    models when the sample size is large. The table is sorted by AIC, but when AIC and BIC
    disagree the more parsimonious model (favoured by BIC) is often the safer choice.

    Examples
    --------
    Compare all four distribution families on the lung cancer dataset and see which one
    fits best:

    ```{python}
    import greenwood as gw

    # Load data and name the response columns
    lung = gw.load_dataset("lung", backend="polars")
    death = gw.Outcome.surv(time="time", event="status")

    # Compare all four distributions by AIC
    gw.compare_distributions(death, data=lung, format="polars")
    ```
    """
    surv = bind_fit_inputs(surv, data=data, estimator="compare_distributions()").surv
    if dists is None:
        dists = ["weibull", "exponential", "lognormal", "loglogistic"]

    fits = [Parametric(d).fit(surv) for d in dists]

    rows_dist: list[str] = []
    rows_npar: list[int] = []
    rows_ll: list[float] = []
    rows_aic: list[float] = []
    rows_bic: list[float] = []
    for fit in fits:
        rows_dist.append(fit.dist)
        rows_npar.append(len(fit.params_))
        rows_ll.append(fit.loglik_)
        rows_aic.append(fit.aic_)
        rows_bic.append(fit.bic_)

    # Sort by AIC (best first).
    order = sorted(range(len(rows_aic)), key=lambda i: rows_aic[i])

    return to_dataframe(
        {
            "dist": [rows_dist[i] for i in order],
            "n_params": [rows_npar[i] for i in order],
            "loglik": [rows_ll[i] for i in order],
            "aic": [rows_aic[i] for i in order],
            "bic": [rows_bic[i] for i in order],
        },
        format=format,
    )


# ---------------------------------------------------------------------------
# Tidy / glance adapters
# ---------------------------------------------------------------------------


def _tidy_parametric(model: Parametric, *, format: str | None = None, **_: Any) -> Any:
    return model.to_frame(format=format)


def _glance_parametric(model: Parametric, *, format: str | None = None, **_: Any) -> Any:
    return to_dataframe(
        {
            "dist": [model.dist],
            "n": [model.n_],
            "nevent": [model.n_event_],
            "loglik": [model.loglik_],
            "aic": [model.aic_],
            "bic": [model.bic_],
        },
        format=format,
    )


def _register_adapters() -> None:
    from .summaries import register_glance, register_tidier

    register_tidier("greenwood._univariate.Parametric", _tidy_parametric)
    register_glance("greenwood._univariate.Parametric", _glance_parametric)


_register_adapters()
