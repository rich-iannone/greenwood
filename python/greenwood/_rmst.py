r"""Restricted Mean Survival Time (RMST) comparisons between groups.

Compares RMST across two or more groups, providing:

- RMST differences with confidence intervals
- Hypothesis tests for RMST equality
- Stratified RMST comparisons
- Ratio and percentage difference estimands

All methods use Greenwood-based variance estimation, consistent with the
Kaplan-Meier RMST calculations in `_nonparametric`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from scipy.stats import norm

from ._backends import to_dataframe
from ._nonparametric import _Block, _rmst_block
from ._outcome import bind_fit_inputs
from ._strata import group_levels

if TYPE_CHECKING:
    from ._outcome import Outcome
    from ._surv import Surv

__all__ = ["rmst_test", "rmst_diff", "RMSTResult", "pairwise_rmst_test"]

Array = npt.NDArray[Any]


@dataclass(frozen=True)
class RMSTResult:
    """Results of an RMST comparison test or difference calculation.

    This class stores the results of RMST group comparisons in a structured format,
    including point estimates, confidence intervals, and hypothesis test statistics.

    Attributes
    ----------
    estimate
        The point estimate of RMST difference, ratio, or percentage difference between groups.
    lower_ci
        Lower bound of the confidence interval for the estimate.
    upper_ci
        Upper bound of the confidence interval for the estimate.
    se
        Standard error of the estimate.
    statistic
        Test statistic (z-score for Wald test). For `hypothesis="equality"` it tests the null
        hypothesis of no difference. For the margin hypotheses it is the distance from the margin
        in standard errors (see `rmst_test()`).
    p_value
        The p-value of the test. For `hypothesis="equality"` it is two-sided, and small values
        (typically < 0.05) indicate a difference between groups. For `"noninferiority"` and
        `"equivalence"` it is one-sided, and small values support non-inferiority or
        equivalence.
    method
        Human-readable description of the comparison method, e.g.,
        `"RMST difference (tau=365)"`.
    group1
        Label of the first group (minuend in difference).
    group2
        Label of the second group (subtrahend in difference).
    rmst1
        RMST estimate for group 1 at tau.
    se1
        Standard error of RMST for group 1.
    rmst2
        RMST estimate for group 2 at tau.
    se2
        Standard error of RMST for group 2.
    tau
        The restriction time tau used in the RMST calculation.
    estimand
        The type of estimand: `"difference"`, `"ratio"`, or `"percentage_difference"`.
    stratified
        Whether this is a stratified comparison (True) or pooled (False).
    conf_level
        Confidence level used for interval estimation (the default is `0.95`).
    hypothesis
        The hypothesis tested: `"equality"` (the default), `"noninferiority"`, or
        `"equivalence"`.
    margin
        The non-inferiority or equivalence margin, or `None` for `hypothesis="equality"`.

    Examples
    --------
    Compare RMST between two groups:

    ```{python}
    import greenwood as gw

    # Load the data
    lung = gw.load_dataset("lung", backend="polars")

    # Compare one-year RMST between sex groups
    result = gw.rmst_test("Surv(time, status) ~ sex", tau=365, data=lung)
    result
    ```

    Access individual components:

    ```{python}
    result.estimate  # difference between groups
    result.p_value   # significance
    result.se        # standard error
    ```
    """

    estimate: float
    se: float
    lower_ci: float
    upper_ci: float
    statistic: float
    p_value: float
    method: str
    group1: Any
    group2: Any
    rmst1: float
    se1: float
    rmst2: float
    se2: float
    tau: float
    estimand: str = "difference"
    stratified: bool = False
    conf_level: float = 0.95
    hypothesis: str = "equality"
    margin: float | None = None

    def __repr__(self) -> str:
        ci_pct = int(self.conf_level * 100)
        return (
            f"RMSTResult(method={self.method!r}, estimate={self.estimate:.4f}, "
            f"se={self.se:.4f}, {ci_pct}% CI=[{self.lower_ci:.4f}, {self.upper_ci:.4f}], "
            f"p_value={self.p_value:.4g})"
        )


def _subset_surv(surv: Surv, mask: npt.NDArray[np.bool_]) -> Surv:
    """Subset a Surv object by a boolean mask."""
    if surv.type.value in ("right", "counting"):
        return surv[mask]
    raise NotImplementedError(  # pragma: no cover
        f"_subset_surv does not support Surv type {surv.type.value!r}"
    )


def _stratified_rmst_group_values(
    surv: Surv,
    tau: float,
    group: Any,
    strata: Any,
    label1: Any,
    label2: Any,
) -> tuple[float, float, float, float]:
    """Return inverse-variance-pooled (rmst1, se1, rmst2, se2) across strata.

    Per-stratum differences are pooled with inverse-variance weights based on the
    variance of the difference (`var_s = se1_s^2 + se2_s^2`). This matches the
    standard stratified RMST estimator (e.g. survRM2):

        w_s     = 1 / (se1_s^2 + se2_s^2)
        W       = sum(w_s)
        rmst1   = sum(w_s * rmst1_s) / W          (consistent display value)
        rmst2   = sum(w_s * rmst2_s) / W          (consistent display value)
        se_k    = sqrt(sum(w_s^2 * se_k_s^2)) / W (propagated SE)

    Strata where either group is absent are skipped.
    """
    from ._ingest import to_1d_array as _to_1d_array

    group_arr = _to_1d_array(group, dtype=object)
    strata_arr = _to_1d_array(strata, dtype=object)
    strata_levels = sorted(set(strata_arr.tolist()), key=lambda v: (str(type(v)), v))

    rmst1_vals: list[float] = []
    se1_vals: list[float] = []
    rmst2_vals: list[float] = []
    se2_vals: list[float] = []

    for s in strata_levels:
        s_mask = strata_arr == s
        s_group = group_arr[s_mask]
        present = set(s_group.tolist())
        if label1 not in present or label2 not in present:
            continue  # Skip strata that lack one of the two groups

        surv_sub = _subset_surv(surv, s_mask)
        rmst_dict, _ = _rmst_group_values(surv_sub, tau, s_group)

        rmst1_s, se1_s = rmst_dict[label1]
        rmst2_s, se2_s = rmst_dict[label2]

        if se1_s <= 0 or se2_s <= 0:  # pragma: no cover
            continue  # pragma: no cover

        rmst1_vals.append(rmst1_s)
        se1_vals.append(se1_s)
        rmst2_vals.append(rmst2_s)
        se2_vals.append(se2_s)

    if not rmst1_vals:
        raise ValueError(
            "No usable strata found: each stratum must contain both group levels with "
            "positive standard errors."
        )

    se1_arr = np.array(se1_vals)
    se2_arr = np.array(se2_vals)
    rmst1_arr = np.array(rmst1_vals)
    rmst2_arr = np.array(rmst2_vals)

    # Weights based on variance of the per-stratum difference
    var_diff = se1_arr**2 + se2_arr**2
    w = 1.0 / var_diff
    W = float(w.sum())

    # Pooled RMST display values (same weights for both groups → difference is consistent)
    rmst1_pooled = float(np.dot(w, rmst1_arr) / W)
    rmst2_pooled = float(np.dot(w, rmst2_arr) / W)

    # Propagated SEs using the difference-based weights
    se1_pooled = float(np.sqrt(np.dot(w**2, se1_arr**2)) / W)
    se2_pooled = float(np.sqrt(np.dot(w**2, se2_arr**2)) / W)

    return rmst1_pooled, se1_pooled, rmst2_pooled, se2_pooled


def _rmst_group_values(
    surv: Surv, tau: float, group: Any, *, levels: list[Any] | None = None
) -> tuple[dict[Any, tuple[float, float]], list[Any]]:
    """Compute RMST and SE for each group.

    Returns (rmst_dict, group_labels) where rmst_dict maps group label to (rmst, se) tuple.
    """
    from ._core import tabulate_groups

    et = tabulate_groups(surv, group, None, levels=levels)

    # The event table has a 'strata' column when group is provided
    if et.strata is None:  # pragma: no cover
        msg = "event_table should have strata when group is provided"
        raise ValueError(msg)

    # The group labels, in the order of the event table's blocks
    group_labels = list(dict.fromkeys(et.strata.tolist()))

    rmst_dict: dict[Any, tuple[float, float]] = {}

    # For each group, build a _Block and compute RMST
    for label in group_labels:
        mask = et.strata == label

        # Extract data for this group from event table
        group_time = et.time[mask]
        group_n_risk = et.n_risk[mask]
        group_n_event = et.n_event[mask]
        group_n_censor = et.n_censor[mask]

        # Build survival curve for this group
        with np.errstate(divide="ignore", invalid="ignore"):
            factor = np.where(group_n_risk > 0, 1.0 - group_n_event / group_n_risk, 1.0)
        surv_hat = np.cumprod(factor)

        # Build a _Block for this group
        block = _Block(
            label=label,
            time=group_time,
            n_risk=group_n_risk,
            n_event=group_n_event,
            n_censor=group_n_censor,
            surv=surv_hat,
            std_error=np.full_like(group_time, np.nan),  # Not used for RMST
            conf_low=np.full_like(group_time, np.nan),  # Not used for RMST
            conf_high=np.full_like(group_time, np.nan),  # Not used for RMST
            cumhaz=np.full_like(group_time, np.nan),  # Not used for RMST
            cumhaz_var=np.full_like(group_time, np.nan),  # Not used for RMST
        )

        rmst_val, se_val = _rmst_block(block, float(tau))
        rmst_dict[label] = (rmst_val, se_val)

    return rmst_dict, group_labels


_HYPOTHESES = ("equality", "noninferiority", "equivalence")


def _check_margin(hypothesis: str, margin: float | None, estimand: str) -> None:
    """Validate `hypothesis` and `margin` together."""
    if hypothesis not in _HYPOTHESES:
        raise ValueError(f"`hypothesis` must be one of {_HYPOTHESES}, got {hypothesis!r}.")
    if hypothesis == "equality":
        if margin is not None:
            raise ValueError(
                "`margin` applies only to hypothesis='noninferiority' or 'equivalence'."
            )
        return
    if margin is None or isinstance(margin, bool) or not np.isfinite(margin):
        raise ValueError(f"hypothesis={hypothesis!r} needs a finite `margin`.")
    if estimand == "ratio":
        if not 0.0 < margin < 1.0:
            raise ValueError(
                f"With estimand='ratio', `margin` must be a ratio between 0 and 1, got {margin!r}."
            )
    elif margin <= 0:
        raise ValueError(f"`margin` must be positive, got {margin!r}.")


def _margin_test(
    theta: float, se: float, margin: float, hypothesis: str, estimand: str
) -> tuple[float, float]:
    """The one-sided z statistic and p-value against the margin, on the test scale.

    `theta` and `se` are on the test scale (the log scale for the ratio). Non-inferiority tests
    `theta <= lower` against `theta > lower`. Equivalence runs that test and the mirror one at
    `upper`, and keeps the smaller statistic.
    """
    lower = float(np.log(margin)) if estimand == "ratio" else -margin
    upper = -lower
    distance = theta - lower
    if hypothesis == "equivalence":
        distance = min(distance, upper - theta)
    statistic = distance / se if se > 0 else float(np.inf * np.sign(distance))
    return statistic, float(norm.sf(statistic))


def rmst_test(
    surv: Surv | Outcome | str,
    tau: float,
    group: Any = None,
    *,
    data: Any = None,
    estimand: str = "difference",
    strata: Any | None = None,
    conf_level: float = 0.95,
    hypothesis: str = "equality",
    margin: float | None = None,
) -> RMSTResult:
    r"""Test for equality of RMST across two or more groups.

    Compares restricted mean survival time (RMST) up to a fixed time tau across groups
    using a z-test or t-test. Provides point estimate, standard error, confidence interval,
    and p-value for the null hypothesis of equal RMST.

    For two groups, this is equivalent to a z-test on the RMST difference (default) or
    log-ratio (if estimand="ratio").

    Parameters
    ----------
    surv
        A right-censored `Surv` response (time-to-event data).
        An `Outcome` or a formula string such as `'Surv(time, status == 2) ~ sex'` is also accepted,
        with its columns read from `data`. The right-hand side names the `group` column(s) and
        `strata(x)` terms set `strata`.
    tau
        The restriction time, typically a clinically relevant horizon (e.g., 365, 1825).
    group
        Group membership for each observation. Can be array-like or categorical variable.
    estimand
        Type of estimand: `"difference"` (default, RMST1 - RMST2), `"ratio"` (RMST1 / RMST2),
        or `"percentage_difference"` ((RMST1 - RMST2) / RMST2 * 100).
    strata
        (Optional) Stratification variable for stratified RMST comparison. If provided,
        per-group RMST estimates are computed separately within each stratum and then
        combined using inverse-variance weights (Kaplan-Meier Greenwood variance).
        Strata in which either group is absent are skipped.
    conf_level
        Confidence level for confidence intervals (the default is `0.95` for 95% CI).
    hypothesis
        The hypothesis to test. `"equality"` (the default) tests for no difference between the
        groups, with a two-sided p-value. `"noninferiority"` tests whether the first group's RMST
        is no worse than the second's by more than `margin`. `"equivalence"` tests whether the
        two differ by less than `margin` in either direction. Both give a one-sided p-value, and
        a small one supports non-inferiority or equivalence.
    margin
        The non-inferiority or equivalence margin, needed with `hypothesis="noninferiority"` or
        `"equivalence"`. On the scale of the estimand: a positive number of time units for
        `"difference"`, a positive number of percent for `"percentage_difference"`, and a ratio
        between 0 and 1 for `"ratio"`.
    data
        A data frame (pandas, Polars, PyArrow, DuckDB, a lazy frame, ...) holding the columns named
        by the response, `group`, and `strata`. When `surv`{.gd-no-link} is an `Outcome` or a
        formula, rows with a missing value in any column used are dropped first, along with the
        matching rows of any arrays passed alongside.

    Returns
    -------
    RMSTResult
        A result object containing estimate, standard error, confidence interval,
        test statistic, and p-value.

    Raises
    ------
    ValueError
        `margin` is missing for a margin hypothesis, given with `hypothesis="equality"`, or out of
        range for the estimand.

    Details
    -------
    For two groups (i=1,2), the RMST difference is:

    $$
    \Delta = \mathrm{RMST}_1(\tau) - \mathrm{RMST}_2(\tau)
    $$

    with standard error:

    $$
    \mathrm{SE}(\Delta) = \sqrt{\mathrm{SE}(\mathrm{RMST}_1)^2 + \mathrm{SE}(\mathrm{RMST}_2)^2}
    $$

    assuming independence. The z-statistic is $Z = \Delta / \mathrm{SE}(\Delta)$, with
    two-tailed p-value from the standard normal.

    For ratio estimand, the log-ratio variance uses the delta method:

    $$
    \mathrm{SE}(\log R) = \sqrt{\frac{\mathrm{SE}_1^2}{\mathrm{RMST}_1^2} +
    \frac{\mathrm{SE}_2^2}{\mathrm{RMST}_2^2}}
    $$

    When `strata` is provided, per-group RMST values within each stratum are combined
    using inverse-variance (Greenwood) weights:

    $$
    \widehat{\mathrm{RMST}}_k = \frac{\sum_s w_{ks}\, \mathrm{RMST}_{ks}}{\sum_s w_{ks}},
    \quad w_{ks} = \frac{1}{\mathrm{SE}_{ks}^2}
    $$

    The stratified SE is $1 / \sqrt{\sum_s w_{ks}}$. The test statistic is then
    computed from the pooled group-level estimates.

    With a margin $m$, write $\theta$ for the estimate on the test scale (the log scale for the
    ratio) and $\ell$ for the lower bound: $-m$ for the difference and the percentage
    difference, $\log m$ for the ratio. Higher RMST is better, so non-inferiority of the first
    group tests $H_0: \theta \le \ell$ against $H_1: \theta > \ell$, with

    $$
    Z = \frac{\hat\theta - \ell}{\mathrm{SE}(\hat\theta)}
    $$

    and the upper-tail p-value $1 - \Phi(Z)$. Equivalence adds the mirror bound $u = -\ell$ and
    runs the two one-sided tests (TOST) of Schuirmann (1987). The statistic is the smaller of
    $(\hat\theta - \ell) / \mathrm{SE}$ and $(u - \hat\theta) / \mathrm{SE}$, so the p-value is
    the larger of the two one-sided p-values. Equivalence at level $\alpha$ is the same as the
    $1 - 2\alpha$ confidence interval lying between the bounds. For the ratio, the bounds are
    $m$ and $1 / m$.

    The tests treat the first group as the new treatment and the second as the reference. To
    swap them, reorder the group levels (for example, with a categorical column).

    References
    ----------
    Schuirmann D.J. (1987). A comparison of the two one-sided tests procedure and the power
    approach for assessing the equivalence of average bioavailability. *Journal of
    Pharmacokinetics and Biopharmaceutics*, 15(6), 657-680.

    Uno H., Wittes J., Fu H., Solomon S.D., Claggett B., Tian L., Cai T., Pfeffer M.A., Evans
    S.R. and Wei L.-J. (2015). Alternatives to hazard ratios for comparing the efficacy or safety
    of therapies in noninferiority studies. *Annals of Internal Medicine*, 163(2), 127-134.

    Examples
    --------
    Test whether the two sexes in the lung cancer dataset have significantly different
    one-year RMST:

    ```{python}
    import greenwood as gw

    # Load the data
    lung = gw.load_dataset("lung", backend="polars")

    # Test for one-year RMST difference between sex groups
    result = gw.rmst_test("Surv(time, status) ~ sex", tau=365, data=lung)
    result
    ```

    Individual components of the result are accessible as attributes. For example, the
    point estimate and its p-value:

    ```{python}
    # Extract the RMST difference estimate
    result.estimate
    ```

    ```{python}
    # Extract the p-value for the hypothesis test
    result.p_value
    ```

    To express the comparison as a ratio instead of a difference, set `estimand="ratio"`. This
    reports $\text{RMST}_1 / \text{RMST}_2$ with a log-scale confidence interval:

    ```{python}
    # Compare RMST as a ratio instead of a difference
    gw.rmst_test("Surv(time, status) ~ sex", tau=365, estimand="ratio", data=lung)
    ```

    Test whether the one-year RMST of men (`sex=1`, the first group) is no more than 60 days
    below that of women. The p-value is one-sided:

    ```{python}
    gw.rmst_test(
        "Surv(time, status) ~ sex", tau=365, hypothesis="noninferiority", margin=60, data=lung
    )
    ```
    """
    bound = bind_fit_inputs(
        surv,
        data=data,
        labels={"group": group, "strata": strata},
        rhs_to="group",
        required=("group",),
        estimator="rmst_test()",
    )
    surv = bound.surv
    group = bound.labels["group"]
    strata = bound.labels["strata"]

    if estimand not in {"difference", "ratio", "percentage_difference"}:
        raise ValueError(
            f"estimand must be 'difference', 'ratio', or 'percentage_difference', got {estimand!r}"
        )
    _check_margin(hypothesis, margin, estimand)

    # RMST values and SEs for each group, in group order
    group_labels = group_levels(bound, "group")
    rmst_dict, _ = _rmst_group_values(surv, tau, group, levels=group_labels)

    if len(group_labels) < 2:
        raise ValueError("RMST comparison requires at least two groups")

    if len(group_labels) > 2:
        raise ValueError(
            "rmst_test supports two groups; use rmst_pairwise_test for multiple groups"
        )

    label1, label2 = group_labels
    rmst1, se1 = rmst_dict[label1]
    rmst2, se2 = rmst_dict[label2]

    # When strata are provided, replace per-group RMST values with the
    # inverse-variance pooled estimates across strata.
    if strata is not None:
        rmst1, se1, rmst2, se2 = _stratified_rmst_group_values(
            surv, tau, group, strata, label1, label2
        )

    # Compute estimate and SE based on estimand
    z_critical = norm.ppf(1.0 - (1.0 - conf_level) / 2.0)

    lower_ci: float
    upper_ci: float
    statistic: float
    # The estimate and its standard error on the test scale, for a margin test.
    theta: float
    se_theta: float

    if estimand == "difference":
        estimate = rmst1 - rmst2
        se = np.sqrt(se1**2 + se2**2)
        lower_ci = estimate - z_critical * se
        upper_ci = estimate + z_critical * se
        statistic = estimate / se if se > 0 else np.inf
        theta, se_theta = float(estimate), float(se)
    elif estimand == "ratio":
        if rmst2 <= 0:  # pragma: no cover
            raise ValueError("RMST2 must be positive for ratio estimand")  # pragma: no cover
        estimate = rmst1 / rmst2
        # Log-ratio SE using delta method
        se_log_ratio = np.sqrt((se1 / rmst1) ** 2 + (se2 / rmst2) ** 2)
        se = estimate * se_log_ratio
        # For CI, use log scale then exponentiate
        log_estimate = np.log(estimate)
        log_lower = log_estimate - z_critical * se_log_ratio
        log_upper = log_estimate + z_critical * se_log_ratio
        lower_ci = float(np.exp(log_lower))
        upper_ci = float(np.exp(log_upper))
        statistic = float(log_estimate / se_log_ratio)
        theta, se_theta = float(log_estimate), float(se_log_ratio)
    else:  # percentage_difference
        if rmst2 <= 0:  # pragma: no cover
            msg = "RMST2 must be positive for percentage_difference estimand"
            raise ValueError(msg)
        estimate = (rmst1 - rmst2) / rmst2 * 100.0
        # SE = (1/RMST2) * SE(RMST1 - RMST2) * 100
        se = np.sqrt(se1**2 + se2**2) / rmst2 * 100.0
        lower_ci = estimate - z_critical * se
        upper_ci = estimate + z_critical * se
        statistic = estimate / se if se > 0 else np.inf
        theta, se_theta = float(estimate), float(se)

    p_value = float(2.0 * (1.0 - norm.cdf(np.abs(statistic))))
    if margin is not None:
        statistic, p_value = _margin_test(theta, se_theta, margin, hypothesis, estimand)

    method = f"RMST {estimand} (tau={tau})"
    if strata is not None:
        method = f"Stratified {method}"
    if margin is not None:
        kind = "non-inferiority" if hypothesis == "noninferiority" else "equivalence"
        method = f"{method}, {kind} margin {margin:g}"

    return RMSTResult(
        estimate=estimate,
        se=se,
        lower_ci=lower_ci,
        upper_ci=upper_ci,
        statistic=statistic,
        p_value=p_value,
        method=method,
        group1=label1,
        group2=label2,
        rmst1=rmst1,
        se1=se1,
        rmst2=rmst2,
        se2=se2,
        tau=tau,
        estimand=estimand,
        stratified=strata is not None,
        conf_level=conf_level,
        hypothesis=hypothesis,
        margin=margin,
    )


def rmst_diff(
    surv: Surv | Outcome | str,
    tau: float,
    group: Any = None,
    *,
    data: Any = None,
    strata: Any | None = None,
    conf_level: float = 0.95,
) -> Any:
    """Compute the RMST difference between two groups and return a tidy DataFrame.

    A convenience wrapper around `rmst_test()` with `estimand="difference"` that returns the result
    as a single-row DataFrame rather than an `RMSTResult` object. This is useful when you want to
    feed the comparison directly into a summary table or pipeline.

    Parameters
    ----------
    surv
        A right-censored `Surv` response, built with `gw.Surv(time=..., event=...)`.
        An `Outcome` or a formula string such as `'Surv(time, status == 2) ~ sex'` is also accepted,
        with its columns read from `data`. The right-hand side names the `group` column(s) and
        `strata(x)` terms set `strata`.
    tau
        The restriction time. Should be a clinically meaningful horizon (e.g., 365 days for one-year
        RMST).
    group
        Group labels, one per observation. Must have exactly two unique levels.
    strata
        Stratification variable for stratified RMST comparison. If provided, per-group RMST
        estimates are computed within each stratum and pooled with inverse-variance weights.
    conf_level
        Confidence level for the confidence interval (the default is `0.95`).
    data
        A data frame (pandas, Polars, PyArrow, DuckDB, a lazy frame, ...) holding the columns named
        by the response, `group`, and `strata`. When `surv`{.gd-no-link} is an `Outcome` or a
        formula, rows with a missing value in any column used are dropped first, along with the
        matching rows of any arrays passed alongside.

    Returns
    -------
    DataFrame
        A single-row DataFrame with columns `group1`, `group2`, `rmst1`, `rmst2`, `difference`,
        `se`, `lower_ci`, `upper_ci`, `statistic`, and `p_value`.

    Examples
    --------
    Compute the one-year RMST difference between sexes in the lung cancer dataset:

    ```{python}
    import greenwood as gw

    # Load the data
    lung = gw.load_dataset("lung", backend="polars")

    # Compute the one-year RMST difference as a tidy DataFrame
    gw.rmst_diff("Surv(time, status) ~ sex", tau=365, data=lung)
    ```
    """
    bound = bind_fit_inputs(
        surv,
        data=data,
        labels={"group": group, "strata": strata},
        rhs_to="group",
        required=("group",),
        estimator="rmst_diff()",
    )
    surv = bound.surv
    group = bound.labels["group"]
    strata = bound.labels["strata"]

    result = rmst_test(
        surv, tau, group, estimand="difference", strata=strata, conf_level=conf_level
    )

    data = {
        "group1": [result.group1],
        "group2": [result.group2],
        "rmst1": [result.rmst1],
        "rmst2": [result.rmst2],
        "difference": [result.estimate],
        "se": [result.se],
        "lower_ci": [result.lower_ci],
        "upper_ci": [result.upper_ci],
        "statistic": [result.statistic],
        "p_value": [result.p_value],
    }

    return to_dataframe(data)


def _p_adjust(pvalues: list[float], method: str) -> list[float]:
    """Adjust p-values for multiple comparisons: `holm`, `bh`, `bonferroni`, or `none`."""
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    if method == "none":
        return p.tolist()
    if method == "bonferroni":
        return np.minimum(p * m, 1.0).tolist()
    order = np.argsort(p)
    out = np.empty(m)
    if method == "holm":
        running = 0.0
        for rank, i in enumerate(order):
            running = max(running, (m - rank) * p[i])
            out[i] = min(running, 1.0)
        return out.tolist()
    if method == "bh":  # Benjamini-Hochberg
        running = 1.0
        for rank in range(m - 1, -1, -1):
            i = order[rank]
            running = min(running, m / (rank + 1) * p[i])
            out[i] = min(running, 1.0)
        return out.tolist()
    raise ValueError(f"Unknown correction {method!r}; use 'holm', 'bh', 'bonferroni', or 'none'.")


def pairwise_rmst_test(
    surv: Surv | Outcome | str,
    tau: float,
    group: Any = None,
    *,
    data: Any = None,
    estimand: str = "difference",
    strata: Any | None = None,
    correction: str = "holm",
    conf_level: float = 0.95,
    hypothesis: str = "equality",
    margin: float | None = None,
    format: str | None = None,
) -> Any:
    r"""Pairwise RMST tests for all group pairs with multiple-comparison correction.

    Compares RMST between all pairs of groups, with optional multiple-comparison adjustment. This
    answers the question: "Which pairs of groups have significantly different RMST?" when you have
    more than two groups.

    Parameters
    ----------
    surv
        A right-censored `Surv` response (time-to-event data).
        An `Outcome` or a formula string such as `'Surv(time, status == 2) ~ sex'` is also accepted,
        with its columns read from `data`. The right-hand side names the `group` column(s) and
        `strata(x)` terms set `strata`.
    tau
        The restriction time for RMST calculation.
    group
        Group labels, one per observation. Can be array-like or categorical variable.
        Must have at least 2 unique levels to create pairs.
    estimand
        Type of estimand: `"difference"` (default), `"ratio"`, or `"percentage_difference"`.
    strata
        (Optional) Stratification variable. Each pairwise test is stratified by this factor.
    correction
        Multiple-comparison adjustment: `"holm"` (default), `"bh"`, `"bonferroni"`, or `"none"`.
    conf_level
        Confidence level for intervals (the default is `0.95`).
    hypothesis, margin
        The hypothesis of each comparison and its margin, as in `rmst_test()`. With
        `"noninferiority"`, each pair tests the first group of the pair against the second.
    format
        Output format: None (auto-detect), `"pandas"`, `"polars"`, or `"pyarrow"`.
    data
        A data frame (pandas, Polars, PyArrow, DuckDB, a lazy frame, ...) holding the columns named
        by the response, `group`, and `strata`. When `surv`{.gd-no-link} is an `Outcome` or a
        formula, rows with a missing value in any column used are dropped first, along with the
        matching rows of any arrays passed alongside.

    Returns
    -------
    DataFrame
        One row per pair of groups with columns `group1`, `group2`, `rmst1`, `rmst2`,
        `estimate`, `se`, `lower_ci`, `upper_ci`, `statistic`, `p_value`, and `p_adjusted`.

    Details
    -------
    All $\binom{k}{2}$ pairwise comparisons are performed, where $k$ is the number of unique group
    levels. The raw p-values are then adjusted for multiplicity using the chosen correction method.
    Holm's step-down procedure (the default) controls the family-wise error rate without assuming
    independence between tests.

    Examples
    --------
    Compare one-year RMST across sex groups in the lung cancer dataset with Holm correction:

    ```{python}
    import greenwood as gw

    # Load the data
    lung = gw.load_dataset("lung", backend="polars")

    # Run pairwise RMST comparisons with Holm-adjusted p-values
    gw.pairwise_rmst_test("Surv(time, status) ~ sex", tau=365, format="polars", data=lung)
    ```
    """
    bound = bind_fit_inputs(
        surv,
        data=data,
        labels={"group": group, "strata": strata},
        rhs_to="group",
        required=("group",),
        estimator="pairwise_rmst_test()",
    )
    surv = bound.surv
    group = bound.labels["group"]
    strata = bound.labels["strata"]
    _check_margin(hypothesis, margin, estimand)

    import itertools

    from ._ingest import to_1d_array as _to_1d_array

    group_arr = _to_1d_array(group, dtype=object)
    groups = group_levels(bound, "group")

    if len(groups) < 2:
        raise ValueError("pairwise_rmst_test needs at least two groups.")

    rows: list[dict[str, Any]] = []
    raw_p: list[float] = []

    for g1, g2 in itertools.combinations(groups, 2):
        # Create a subset with only the two groups
        mask = (group_arr == g1) | (group_arr == g2)

        # Create subset Surv object based on type
        if surv.type.value in ("right", "counting"):
            surv_sub = surv[mask]
        else:  # pragma: no cover
            raise NotImplementedError(  # pragma: no cover
                f"pairwise_rmst_test does not support {surv.type.value}"
            )

        group_sub = group_arr[mask]

        if strata is not None:
            from ._ingest import to_1d_array as to_1d

            strata_arr = to_1d(strata, dtype=object)
            strata_sub = strata_arr[mask]
        else:
            strata_sub = None

        # Run test on subset
        result = rmst_test(
            surv_sub,
            tau,
            group_sub,
            estimand=estimand,
            strata=strata_sub,
            conf_level=conf_level,
            hypothesis=hypothesis,
            margin=margin,
        )

        raw_p.append(result.p_value)
        rows.append(
            {
                "group1": result.group1,
                "group2": result.group2,
                "rmst1": result.rmst1,
                "rmst2": result.rmst2,
                "estimate": result.estimate,
                "se": result.se,
                "lower_ci": result.lower_ci,
                "upper_ci": result.upper_ci,
                "statistic": result.statistic,
                "p_value": result.p_value,
            }
        )

    for row, p_adj in zip(rows, _p_adjust(raw_p, correction), strict=True):
        row["p_adjusted"] = p_adj

    columns = {key: [row[key] for row in rows] for key in rows[0]}
    return to_dataframe(columns, format=format)
