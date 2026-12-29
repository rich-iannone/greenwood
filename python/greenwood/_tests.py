r"""Group comparison tests: the log-rank statistic and its weighted versions.

`logrank_test` compares survival across two or more groups using the weighted log-rank
statistic. By default the weight is the Fleming-Harrington $S(t-)^\rho \, (1 - S(t-))^\gamma$
evaluated on the pooled Kaplan-Meier estimate, so `rho=0, gamma=0` is the standard log-rank
test and `rho=1, gamma=0` is the G-rho Peto-Peto test. This matches R's `survival::survdiff`
(which exposes the `rho` parameter). The `weighting=` argument selects the Gehan-Breslow,
Tarone-Ware, Peto-Peto, modified Peto-Peto, and modestly weighted (Magirr-Burman) weights
instead.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from scipy.stats import chi2

from ._backends import to_dataframe
from ._outcome import bind_fit_inputs
from ._strata import group_levels

if TYPE_CHECKING:
    from ._outcome import Outcome
    from ._surv import Surv

__all__ = [
    "logrank_test",
    "maxcombo_test",
    "pairwise_logrank_test",
    "trend_test",
    "MaxComboResult",
    "TestResult",
]

Array = npt.NDArray[Any]

_WEIGHTINGS = {
    "fleming_harrington": "Fleming-Harrington",
    "gehan_breslow": "Gehan-Breslow",
    "tarone_ware": "Tarone-Ware",
    "peto_peto": "Peto-Peto",
    "modified_peto_peto": "Modified Peto-Peto",
    "modestly_weighted": "Modestly weighted log-rank",
}


@dataclass(frozen=True)
class _Weighting:
    """The weight function of a weighted log-rank test, checked by `_weighting()`."""

    kind: str = "fleming_harrington"
    rho: float = 0.0
    gamma: float = 0.0
    s_star: float | None = None
    t_star: float | None = None

    def label(self, noun: str = "test") -> str:
        """The test's name, such as "Log-rank test" or "G-rho test (rho=1, gamma=0)"."""
        if self.kind == "fleming_harrington":
            if self.rho == 0.0 and self.gamma == 0.0:
                return f"Log-rank {noun}"
            return f"G-rho {noun} (rho={self.rho:g}, gamma={self.gamma:g})"
        if self.kind == "modestly_weighted":
            if self.s_star is not None:
                return f"Modestly weighted log-rank {noun} (s_star={self.s_star:g})"
            return f"Modestly weighted log-rank {noun} (t_star={self.t_star:g})"
        return f"{_WEIGHTINGS[self.kind]} {noun}"


def _weighting(
    weighting: str,
    rho: float,
    gamma: float,
    s_star: float | None,
    t_star: float | None,
) -> _Weighting:
    """Check the weight arguments of the log-rank tests and bundle them."""
    if weighting not in _WEIGHTINGS:
        choices = ", ".join(repr(k) for k in _WEIGHTINGS)
        raise ValueError(f"Unknown weighting {weighting!r}; use one of {choices}.")
    for name, value in (("rho", rho), ("gamma", gamma)):
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"`{name}` must be a finite number of at least 0, not {value!r}.")
    if weighting != "fleming_harrington" and (rho != 0.0 or gamma != 0.0):
        raise ValueError("`rho` and `gamma` apply only to weighting='fleming_harrington'.")
    if weighting != "modestly_weighted":
        if s_star is not None or t_star is not None:
            raise ValueError("`s_star` and `t_star` apply only to weighting='modestly_weighted'.")
        return _Weighting(kind=weighting, rho=float(rho), gamma=float(gamma))
    if (s_star is None) == (t_star is None):
        raise ValueError("weighting='modestly_weighted' needs exactly one of `s_star` or `t_star`.")
    if s_star is not None and not 0.0 < s_star <= 1.0:
        raise ValueError(f"`s_star` must be a survival probability in (0, 1], not {s_star!r}.")
    if t_star is not None and not np.isfinite(t_star):
        raise ValueError(f"`t_star` must be a finite time, not {t_star!r}.")
    return _Weighting(
        kind=weighting,
        s_star=None if s_star is None else float(s_star),
        t_star=None if t_star is None else float(t_star),
    )


def _event_weights(spec: _Weighting, times: Array, n_risk: Array, n_event: Array) -> Array:
    r"""The weight at each event time, from the pooled numbers at risk and events.

    The Fleming-Harrington and modestly weighted tests use the left-continuous Kaplan-Meier
    estimate $S(t-)$. The Peto-Peto weights use $\tilde S(t) = \prod_{t_j \le t} (1 - d_j /
    (n_j + 1))$, which includes the events at $t$.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        surv_pool = np.cumprod(np.where(n_risk > 0, 1.0 - n_event / n_risk, 1.0))
    surv_left = np.concatenate(([1.0], surv_pool[:-1]))
    kind = spec.kind
    if kind == "fleming_harrington":
        return surv_left**spec.rho * (1.0 - surv_left) ** spec.gamma
    if kind == "gehan_breslow":
        return n_risk.astype(float)
    if kind == "tarone_ware":
        return np.sqrt(n_risk)
    if kind in ("peto_peto", "modified_peto_peto"):
        surv_tilde = np.cumprod(1.0 - n_event / (n_risk + 1.0))
        if kind == "peto_peto":
            return surv_tilde
        return surv_tilde * n_risk / (n_risk + 1.0)
    # Modestly weighted: 1 / max(S(t-), s*), with s* = S(t*-) when given a time.
    if spec.s_star is not None:
        floor = spec.s_star
    else:
        before = np.flatnonzero(times < spec.t_star)
        floor = float(surv_pool[before[-1]]) if before.size else 1.0
    return 1.0 / np.maximum(surv_left, floor)


def _stratified(method: str) -> str:
    """Prefix a test's name with "Stratified", lowercasing its first word unless it's a name."""
    first = method.split(" ", 1)[0]
    if first in ("Log-rank", "Linear", "Modified", "Modestly"):
        method = f"{method[0].lower()}{method[1:]}"
    return f"Stratified {method}"


@dataclass(frozen=True)
class TestResult:
    """The outcome of a log-rank group comparison test.

    This class stores the results of `logrank_test` or `pairwise_logrank_test` in a
    structured format. Access test statistics, significance (p-value), and per-group
    observed vs. expected event counts.

    Attributes
    ----------
    statistic
        The chi-square test statistic. Larger values indicate stronger evidence against the
        null hypothesis of equal survival across groups.
    df
        Degrees of freedom for the chi-square distribution (number of groups minus one for
        `logrank_test`, always 1 for pairwise tests).
    p_value
        Upper-tail chi-square p-value. The probability of observing a chi-square statistic
        this large or larger under the null hypothesis of equal survival. Small p-values
        (typically p < 0.05) indicate significant differences between groups.
    method
        Human-readable description of the test method and its configuration, e.g.,
        "Log-rank test", "Stratified log-rank test", "G-rho test (rho=1, gamma=0)".
    observed
        Dictionary mapping each group label to its observed (actual) weighted event count.
        Useful for understanding which groups contribute more events.
    expected
        Dictionary mapping each group label to its expected event count under the null
        hypothesis of equal survival. Comparison of observed vs. expected reveals which
        groups have more or fewer events than expected.

    Details
    -------
    For a significant result (p_value < 0.05), examine the `observed` and `expected`
    dictionaries to see which groups experienced more or fewer events than expected. Groups
    with observed > expected have worse (shorter) survival; groups with observed < expected
    have better (longer) survival.

    Examples
    --------
    Run a log-rank test and examine results:

    ```{python}
    import greenwood as gw

    # Load the data
    lung = gw.load_dataset("lung", backend="polars")

    # Run a log-rank test comparing survival by sex
    result = gw.logrank_test("Surv(time, status) ~ sex", data=lung)
    result
    ```

    Access individual components. The chi-square statistic:

    ```{python}
    result.statistic
    ```

    The p-value for significance:

    ```{python}
    result.p_value
    ```

    Observed event counts per group (actual events in data):

    ```{python}
    result.observed
    ```

    Expected event counts per group (under null hypothesis):

    ```{python}
    result.expected
    ```

    Test description:

    ```{python}
    result.method
    ```
    """

    statistic: float
    df: int
    p_value: float
    method: str
    observed: dict[Any, float] = field(default_factory=dict)
    expected: dict[Any, float] = field(default_factory=dict)

    def __repr__(self) -> str:
        return (
            f"TestResult(method={self.method!r}, statistic={self.statistic:.4f}, "
            f"df={self.df}, p_value={self.p_value:.4g})"
        )


@dataclass(frozen=True)
class MaxComboResult:
    """The outcome of a MaxCombo weighted log-rank test.

    The MaxCombo test is designed to detect survival differences under non-proportional
    hazards by combining multiple Fleming-Harrington weight functions. The test statistic
    is the maximum absolute Z across the weight set, and the p-value accounts for the
    correlation between the Z-statistics.

    Attributes
    ----------
    statistic
        The MaxCombo test statistic: the maximum absolute Z-statistic across the weight
        functions.
    p_value
        P-value from the multivariate normal distribution. The probability of observing
        a max |Z| this large or larger under the null hypothesis.
    z_statistics
        Dictionary mapping each (rho, gamma) weight tuple to its Z-statistic.
    correlation
        Correlation matrix between the Z-statistics under H0, as a NumPy array.
    method
        Human-readable description of the test.

    Examples
    --------
    Run a MaxCombo test on the `lung` dataset, comparing survival by sex. The result
    holds the Z-statistics for each weight function and the combined p-value:

    ```{python}
    import greenwood as gw

    lung = gw.load_dataset("lung", backend="polars")

    mc = gw.maxcombo_test("Surv(time, status) ~ sex", data=lung)
    mc
    ```

    Inspect the per-weight Z-statistics:

    ```{python}
    mc.z_statistics
    ```
    """

    statistic: float
    p_value: float
    z_statistics: dict[tuple[float, float], float]
    correlation: Array
    method: str

    def __repr__(self) -> str:
        weights = list(self.z_statistics.keys())
        return (
            f"MaxComboResult(statistic={self.statistic:.4f}, "
            f"p_value={self.p_value:.4g}, weights={weights})"
        )


def _at_risk(entry: Array, exit_: Array, weight: Array, times: Array) -> Array:
    """Weighted number at risk at each of `times`: entered before t and not yet exited."""
    e_order = np.argsort(entry, kind="stable")
    e_cumw = np.concatenate(([0.0], np.cumsum(weight[e_order])))
    entered_before = e_cumw[np.searchsorted(entry[e_order], times, side="left")]

    x_order = np.argsort(exit_, kind="stable")
    x_cumw = np.concatenate(([0.0], np.cumsum(weight[x_order])))
    exited_before = x_cumw[np.searchsorted(exit_[x_order], times, side="left")]
    return entered_before - exited_before


def _logrank_uv(
    entry: Array,
    exit_: Array,
    event: Array,
    weight: Array,
    labels: Array,
    groups: list[Any],
    spec: _Weighting,
) -> tuple[Array, Array, Array]:
    """Observed, expected, and the group variance-covariance for one (sub)sample.

    Uses the weights of `spec` from the pooled risk sets and the hypergeometric variance.
    Returns `(observed, expected, var)` over `groups`. A group with no members contributes
    zeros.
    """
    n_groups = len(groups)
    times = np.unique(exit_[event])
    if times.size == 0:
        z = np.zeros(n_groups)
        return z, z, np.zeros((n_groups, n_groups))

    n_risk_g = np.empty((n_groups, times.size))
    n_event_g = np.zeros((n_groups, times.size))
    for j, label in enumerate(groups):
        mask = labels == label
        n_risk_g[j] = _at_risk(entry[mask], exit_[mask], weight[mask], times)
        ev = mask & event
        idx = np.searchsorted(times, exit_[ev])
        np.add.at(n_event_g[j], idx, weight[ev])

    n_risk = n_risk_g.sum(axis=0)
    n_event = n_event_g.sum(axis=0)
    w = _event_weights(spec, times, n_risk, n_event)

    with np.errstate(divide="ignore", invalid="ignore"):
        expected_rate = np.where(n_risk > 0, n_event / n_risk, 0.0)
    observed = (w * n_event_g).sum(axis=1)
    expected = (w * n_risk_g * expected_rate).sum(axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        common = np.where(
            n_risk > 1,
            w**2 * n_event * (n_risk - n_event) / (n_risk**2 * (n_risk - 1.0)),
            0.0,
        )
    var = np.zeros((n_groups, n_groups))
    for j in range(n_groups):
        for k in range(n_groups):
            if j == k:
                var[j, k] = np.sum(common * n_risk_g[j] * (n_risk - n_risk_g[j]))
            else:
                var[j, k] = -np.sum(common * n_risk_g[j] * n_risk_g[k])
    return observed, expected, var


def _logrank_statistic(
    entry: Array,
    exit_: Array,
    event: Array,
    weight: Array,
    labels: Array,
    groups: list[Any],
    strata: Array | None,
    spec: _Weighting,
    strata_combine: str = "sum",
) -> tuple[float, int, Array, Array]:
    r"""Compute the (optionally stratified) log-rank statistic over `groups`.

    A stratified test sums the observed, expected, and variance contributions across strata
    before forming $\chi^2 = U' V^{-1} U$ on a dropped-one basis (matching R `survdiff` with a
    `strata()` term). With `strata_combine="z"` (two groups only), each stratum's
    standardized statistic $Z_s$ is combined as $\sum_s \sqrt{V_s} Z_s / \sqrt{\sum_s V_s}$,
    where $V_s$ is the stratum's unweighted log-rank variance, and the statistic is its square.
    """
    n_groups = len(groups)
    observed = np.zeros(n_groups)
    expected = np.zeros(n_groups)
    var = np.zeros((n_groups, n_groups))
    if strata is None:
        observed, expected, var = _logrank_uv(entry, exit_, event, weight, labels, groups, spec)
        u = observed - expected
        statistic = float(u[:-1] @ np.linalg.solve(var[:-1, :-1], u[:-1]))
        return statistic, n_groups - 1, observed, expected

    z_num = 0.0
    z_den = 0.0
    for s in np.unique(strata):
        m = strata == s
        o, e, v = _logrank_uv(entry[m], exit_[m], event[m], weight[m], labels[m], groups, spec)
        observed += o
        expected += e
        var += v
        if strata_combine == "z" and v[0, 0] > 0:
            _, _, v_lr = _logrank_uv(
                entry[m], exit_[m], event[m], weight[m], labels[m], groups, _Weighting()
            )
            z_num += float(np.sqrt(v_lr[0, 0]) * (o[0] - e[0]) / np.sqrt(v[0, 0]))
            z_den += float(v_lr[0, 0])

    if strata_combine == "z":
        if z_den <= 0:
            raise ValueError("No stratum has information about the difference between the groups.")
        return z_num**2 / z_den, 1, observed, expected
    u = observed - expected
    statistic = float(u[:-1] @ np.linalg.solve(var[:-1, :-1], u[:-1]))
    return statistic, n_groups - 1, observed, expected


def logrank_test(
    surv: Surv | Outcome | str,
    group: Any = None,
    *,
    data: Any = None,
    weights: Any = None,
    rho: float = 0.0,
    gamma: float = 0.0,
    weighting: str = "fleming_harrington",
    s_star: float | None = None,
    t_star: float | None = None,
    strata: Any = None,
    strata_combine: str = "sum",
) -> TestResult:
    r"""Compare survival across groups using the weighted log-rank test.

    Tests whether survival curves differ significantly across two or more groups using a
    chi-square test based on weighted event counts. The test is flexible: with default weights
    (Fleming-Harrington rho=0, gamma=0), it gives equal weight to all event times (standard
    log-rank). With rho=1, gamma=0 (the G-rho Peto-Peto test), it emphasizes early events where
    more subjects are at risk. Other rho/gamma combinations allow custom emphasis on different
    phases of follow-up. The `weighting` argument selects other classical weights: Gehan-Breslow,
    Tarone-Ware, Peto-Peto, modified Peto-Peto, and the modestly weighted test for delayed
    effects.

    The test compares observed vs. expected event counts under the null hypothesis of equal
    survival. A large chi-square statistic indicates the groups differ; p-values are
    interpreted as the probability of seeing such a statistic or larger if survival is truly
    equal.

    **Stratification**: Optionally stratify by a nuisance variable (e.g., site, gender) to
    compute the test within each stratum, then combine results. This controls for confounding
    while testing group differences.

    Parameters
    ----------
    surv
        A `Surv` response object representing censored survival times. Supports right-censored
        data (standard time-to-event) or counting-process format (interval-based data with
        entry/exit times). Constructed with `gw.Surv()`, for example
        `gw.Surv(time=..., event=...)` or `gw.Surv(time=..., time2=..., event=...)`.
        An `Outcome` or a formula string such as `'Surv(time, status == 2) ~ sex'` is also accepted,
        with its columns read from `data`. The right-hand side names the `group` column(s) and
        `strata(x)` terms set `strata`.
    group
        Group labels, one per observation. Can be a Narwhals series (Polars/Pandas), 1-D
        array, or Python sequence. Labels can be strings, integers, or other hashable types.
        Must have the same length as `surv`{.gd-no-link}.
    rho, gamma
        Fleming-Harrington weight exponents applied to the pooled Kaplan-Meier survival
        $S(t-)$ at each event time. The weight is $S(t-)^\rho \, (1-S(t-))^\gamma$.

        - `rho=0, gamma=0` (default): Standard log-rank test. Equal weight across all times.
        - `rho=1, gamma=0`: G-rho Peto-Peto (Wilcoxon) test. Emphasizes early events.
        - `rho=0, gamma=1`: Emphasizes late differences, where survival has fallen.
        - Other (rho, gamma): Flexible emphasis. Higher values emphasize the chosen phase.

        They apply only to `weighting="fleming_harrington"`.
    weighting
        The weight function. With $n$ the number at risk and $d$ the number of events at an
        event time $t$, pooled over the groups:

        - `"fleming_harrington"` (default): $S(t-)^\rho \, (1-S(t-))^\gamma$, set by `rho`
          and `gamma`.
        - `"gehan_breslow"`: $n$, the Gehan-Breslow generalized Wilcoxon test. Emphasizes
          early events, and depends on the censoring pattern.
        - `"tarone_ware"`: $\sqrt{n}$. Between the log-rank and Gehan-Breslow weights.
        - `"peto_peto"`: $\tilde S(t) = \prod_{t_j \le t} (1 - d_j / (n_j + 1))$, the
          Peto-Peto-Prentice test. Close to `rho=1`, but $\tilde S$ includes the events at
          $t$ and adds one to each risk set.
        - `"modified_peto_peto"`: $\tilde S(t) \, n / (n + 1)$, the Andersen modification.
        - `"modestly_weighted"`: $1 / \max(S(t-), s^*)$, the modestly weighted log-rank test
          of Magirr and Burman (2019). The weights grow as survival falls until it reaches
          $s^*$, then stay constant, which gives power against a delayed effect without
          rewarding an early harm. Set $s^*$ with `s_star`, or with `t_star` as $S(t^*-)$.
    s_star, t_star
        The survival level `s_star` or the time `t_star` at which the modestly weighted
        weights stop growing. Give exactly one of them with `weighting="modestly_weighted"`.
        With `t_star`, the weights are 1 if there is no event before `t_star`.
    strata
        Optional stratifying factor, one per observation. Same length as `surv`{.gd-no-link}. When
        provided, the test is computed separately within each stratum, then combined
        (stratified test). Use to control for confounding or variable that affects baseline
        hazard but not group differences. Example: stratify by site to account for
        site-specific differences in survival while testing an overall group effect. The
        weights come from each stratum's own pooled risk sets.
    strata_combine
        How a stratified test combines the strata. `"sum"` (default) adds the observed,
        expected, and variance contributions of the strata, as `survival::survdiff` does.
        `"z"` combines the strata's standardized statistics $Z_s$ as
        $\sum_s \sqrt{V_s} Z_s / \sqrt{\sum_s V_s}$, where $V_s$ is the stratum's unweighted
        log-rank variance (Magirr and Jiménez, 2022), and needs exactly two groups. Without
        strata the two are the same.
    data
        A data frame (pandas, Polars, PyArrow, DuckDB, a lazy frame, ...) holding the columns named
        by the response, `group`, and `strata`. When `surv`{.gd-no-link} is an `Outcome` or a
        formula, rows with a missing value in any column used are dropped first, along with the
        matching rows of any arrays passed alongside.
    weights
        Case weights, one per row (a column name in `data`, or an array). Must be finite
        and strictly positive. Default is `None` (all weights `1`).

    Returns
    -------
    TestResult
        A result object with attributes:

        - `statistic`: Chi-square test statistic.
        - `df`: Degrees of freedom (number of groups minus one).
        - `p_value`: Upper-tail chi-square p-value. Small values indicate survival curves differ.
        - `method`: Description of the test (e.g., "Log-rank test", "Stratified log-rank test",
          "G-rho test (rho=1, gamma=0)", "Tarone-Ware test").
        - `observed`: Dictionary mapping group labels to observed weighted event counts.
        - `expected`: Dictionary mapping group labels to expected event counts under null.

    Details
    -------
    The log-rank test uses the hypergeometric variance for the chi-square statistic, matching
    R's `survival::survdiff`. The pooled risk sets from all groups combined give the weights,
    ensuring the test is consistently weighted regardless of group sample sizes.

    Counting-process data (with entry times) are fully supported, allowing stratification and
    left-truncation (delayed entry).

    References
    ----------
    Gehan E.A. (1965). A generalized Wilcoxon test for comparing arbitrarily singly-censored
    samples. *Biometrika*, 52(1/2), 203-223.

    Tarone R.E. and Ware J. (1977). On distribution-free tests for equality of survival
    distributions. *Biometrika*, 64(1), 156-160.

    Peto R. and Peto J. (1972). Asymptotically efficient rank invariant test procedures.
    *Journal of the Royal Statistical Society, Series A*, 135(2), 185-207.

    Andersen P.K., Borgan Ø., Gill R. and Keiding N. (1982). Linear nonparametric tests for
    comparison of counting processes, with applications to censored survival data.
    *International Statistical Review*, 50(3), 219-258.

    Magirr D. and Burman C.-F. (2019). Modestly weighted logrank tests. *Statistics in
    Medicine*, 38(20), 3782-3790.

    Magirr D. and Jiménez J.L. (2022). Stratified modestly-weighted log-rank tests in settings
    with an anticipated delayed separation of survival curves. *Biometrical Journal*, 65(3).

    Examples
    --------
    Test whether survival differs between the two sexes in the bundled `lung` dataset:

    ```{python}
    import greenwood as gw

    # Load the data
    lung = gw.load_dataset("lung", backend="polars")

    # Test whether survival differs between the two sex groups
    result = gw.logrank_test("Surv(time, status) ~ sex", data=lung)
    result
    ```

    Extract individual components from the result:

    ```{python}
    result.statistic  # Chi-square statistic
    ```

    ```{python}
    result.p_value  # P-value for significance
    ```

    ```{python}
    result.observed  # Observed event counts per group
    ```

    Use the Peto-Peto (Wilcoxon) weighted test to emphasize differences in early survival:

    ```{python}
    # Use Peto-Peto weighting to emphasize early event times
    gw.logrank_test("Surv(time, status) ~ sex", rho=1, gamma=0, data=lung)
    ```

    The Gehan-Breslow and Tarone-Ware weights depend on the number at risk:

    ```{python}
    gw.logrank_test("Surv(time, status) ~ sex", weighting="tarone_ware", data=lung)
    ```

    The modestly weighted test guards against a delayed effect. Its weights stop growing once
    the pooled survival falls to `s_star`:

    ```{python}
    gw.logrank_test(
        "Surv(time, status) ~ sex", weighting="modestly_weighted", s_star=0.5, data=lung
    )
    ```

    Run a stratified test to control for institution. A `strata()` term on the right-hand side
    sets `strata`:

    ```{python}
    # Compare the sexes within each institution
    gw.logrank_test("Surv(time, status) ~ sex + strata(inst)", data=lung)
    ```

    Combine the strata on the Z scale instead, as the stratified modestly weighted test does:

    ```{python}
    gw.logrank_test(
        "Surv(time, status) ~ sex + strata(ph.ecog)",
        weighting="modestly_weighted",
        s_star=0.5,
        strata_combine="z",
        data=lung,
    )
    ```
    """
    spec = _weighting(weighting, rho, gamma, s_star, t_star)
    if strata_combine not in ("sum", "z"):
        raise ValueError(f"Unknown strata_combine {strata_combine!r}; use 'sum' or 'z'.")
    bound = bind_fit_inputs(
        surv,
        data=data,
        labels={"weights": weights, "group": group, "strata": strata},
        rhs_to="group",
        required=("group",),
        estimator="logrank_test()",
    )
    surv = bound.surv
    group = bound.labels["group"]
    strata = bound.labels["strata"]

    from ._ingest import to_1d_array as _to_1d_array
    from ._surv import CensoringType

    if surv.type not in (CensoringType.RIGHT, CensoringType.COUNTING):
        raise NotImplementedError(
            f"logrank_test supports right-censored and counting-process responses, "
            f"not {surv.type.value!r}."
        )

    labels_all = _to_1d_array(group, dtype=object)
    if labels_all.shape[0] != surv.n:
        raise ValueError("`group` must have the same length as the response.")
    strata_arr = None
    if strata is not None:
        strata_arr = _to_1d_array(strata, dtype=object)
        if strata_arr.shape[0] != surv.n:
            raise ValueError("`strata` must have the same length as the response.")

    entry = surv.entry
    exit_ = surv.stop
    event = surv.event
    weight = bound.labels["weights"] if bound.labels["weights"] is not None else np.ones(surv.n)

    groups = group_levels(bound, "group")
    if len(groups) < 2:
        raise ValueError("logrank_test needs at least two groups.")
    if np.count_nonzero(event) == 0:
        raise ValueError("No events in the data; the test is undefined.")
    combine_z = strata_combine == "z" and strata_arr is not None
    if combine_z and len(groups) != 2:
        raise ValueError("strata_combine='z' needs exactly two groups.")

    statistic, df, observed, expected = _logrank_statistic(
        entry,
        exit_,
        event,
        weight,
        labels_all,
        groups,
        strata_arr,
        spec,
        strata_combine="z" if combine_z else "sum",
    )
    p_value = float(chi2.sf(statistic, df))

    method = spec.label()
    if strata is not None:
        method = _stratified(method)
    if combine_z:
        method = f"{method}, strata combined on the Z scale"

    return TestResult(
        statistic=statistic,
        df=df,
        p_value=p_value,
        method=method,
        observed=dict(zip(groups, observed.tolist(), strict=True)),
        expected=dict(zip(groups, expected.tolist(), strict=True)),
    )


def _maxcombo_z_and_corr(
    entry: Array,
    exit_: Array,
    event: Array,
    weight: Array,
    labels: Array,
    groups: list[Any],
    strata: Array | None,
    weights: list[tuple[float, float]],
) -> tuple[Array, Array]:
    """Compute Z-statistics and their correlation matrix for multiple FH weight functions.

    For 2-group tests, the Z-statistic is the standardized (O - E) / sqrt(V) for the first
    group under each weight. The correlation comes from the shared per-time-point variance
    structure weighted by different FH weight functions.
    """
    n_weights = len(weights)
    z_vec = np.zeros(n_weights)
    sigma = np.zeros((n_weights, n_weights))

    def _accumulate_block(
        ent: Array,
        ex: Array,
        ev: Array,
        wt: Array,
        lab: Array,
    ) -> None:
        n_groups = len(groups)
        times = np.unique(ex[ev])
        if times.size == 0:
            return

        n_risk_g = np.empty((n_groups, times.size))
        n_event_g = np.zeros((n_groups, times.size))
        for j, label in enumerate(groups):
            mask = lab == label
            n_risk_g[j] = _at_risk(ent[mask], ex[mask], wt[mask], times)
            ev_mask = mask & ev
            idx = np.searchsorted(times, ex[ev_mask])
            np.add.at(n_event_g[j], idx, wt[ev_mask])

        n_risk = n_risk_g.sum(axis=0)
        n_event = n_event_g.sum(axis=0)

        with np.errstate(divide="ignore", invalid="ignore"):
            surv_pool = np.cumprod(np.where(n_risk > 0, 1.0 - n_event / n_risk, 1.0))
        surv_left = np.concatenate(([1.0], surv_pool[:-1]))

        fh_w = np.empty((n_weights, times.size))
        for wi, (rho, gamma) in enumerate(weights):
            fh_w[wi] = surv_left**rho * (1.0 - surv_left) ** gamma

        with np.errstate(divide="ignore", invalid="ignore"):
            expected_rate = np.where(n_risk > 0, n_event / n_risk, 0.0)
            base_var = np.where(
                n_risk > 1,
                n_event * (n_risk - n_event) / (n_risk**2 * (n_risk - 1.0)),
                0.0,
            )
        group_var_factor = n_risk_g[0] * (n_risk - n_risk_g[0])

        for wi in range(n_weights):
            u_wi = float(np.sum(fh_w[wi] * (n_event_g[0] - n_risk_g[0] * expected_rate)))
            z_vec[wi] += u_wi
            for wj in range(wi, n_weights):
                cov_wij = float(np.sum(fh_w[wi] * fh_w[wj] * base_var * group_var_factor))
                sigma[wi, wj] += cov_wij
                if wj != wi:
                    sigma[wj, wi] += cov_wij

    if strata is None:
        _accumulate_block(entry, exit_, event, weight, labels)
    else:
        for s in np.unique(strata):
            m = strata == s
            _accumulate_block(entry[m], exit_[m], event[m], weight[m], labels[m])

    with np.errstate(divide="ignore", invalid="ignore"):
        sd = np.sqrt(np.diag(sigma))
        z_vec = np.where(sd > 0, z_vec / sd, 0.0)
        outer_sd = np.outer(sd, sd)
        corr = np.where(outer_sd > 0, sigma / outer_sd, np.eye(n_weights))

    np.fill_diagonal(corr, 1.0)

    return z_vec, corr


def _pmvnorm_max_abs(c: float, corr: Array, n_samples: int = 2**18) -> float:
    """P(max|Z_i| <= c) under MVN(0, corr) via Sobol quasi-Monte Carlo."""
    from scipy.stats import norm as norm_dist
    from scipy.stats import qmc

    k = corr.shape[0]
    if k == 1:
        return float(2.0 * norm_dist.cdf(c) - 1.0)

    corr_pd = corr.copy()
    corr_pd += np.eye(k) * max(0.0, 1e-10 - float(np.linalg.eigvalsh(corr_pd)[0]))
    L = np.linalg.cholesky(corr_pd)
    sampler = qmc.Sobol(d=k, scramble=True, seed=np.random.default_rng(0))  # pyright: ignore[reportCallIssue]
    u = sampler.random(n_samples)
    z = norm_dist.ppf(u) @ L.T
    return float(np.all(np.abs(z) <= c, axis=1).mean())


def maxcombo_test(
    surv: Surv | Outcome | str,
    group: Any = None,
    *,
    data: Any = None,
    case_weights: Any = None,
    weights: list[tuple[float, float]] | None = None,
    strata: Any = None,
) -> MaxComboResult:
    r"""MaxCombo test: maximum of multiple weighted log-rank Z-statistics.

    The MaxCombo test evaluates survival differences using several Fleming-Harrington
    weight functions simultaneously and takes the largest absolute Z-statistic as the
    test statistic. This makes it robust to unknown treatment-effect timing. When the
    effect is immediate, the standard log-rank (rho=0, gamma=0) dominates. When the
    effect is delayed, the late-emphasis weight (rho=0, gamma=1) dominates. The MaxCombo
    adapts automatically.

    **When to use**: When the proportional hazards assumption may not hold and you do not
    know in advance whether the treatment effect will be early, late, or sustained. This
    is common in immunotherapy and oncology trials where delayed effects are expected but
    not guaranteed.

    Parameters
    ----------
    surv
        A `Surv` response object (right-censored or counting-process).
        An `Outcome` or a formula string such as `'Surv(time, status == 2) ~ sex'` is also accepted,
        with its columns read from `data`. The right-hand side names the `group` column(s) and
        `strata(x)` terms set `strata`.
    group
        Group labels, one per observation. Must have exactly two unique levels.
    weights
        List of (rho, gamma) tuples defining the Fleming-Harrington weight functions.
        Defaults to the standard four-weight combo:
        `[(0, 0), (1, 0), (0, 1), (1, 1)]`, covering unweighted, early-emphasis,
        late-emphasis, and middle-emphasis tests.
    strata
        Optional stratifying factor. When provided, each weighted test is stratified
        (computed within each stratum, then combined).
    data
        A data frame (pandas, Polars, PyArrow, DuckDB, a lazy frame, ...) holding the columns named
        by the response, `group`, and `strata`. When `surv`{.gd-no-link} is an `Outcome` or a
        formula, rows with a missing value in any column used are dropped first, along with the
        matching rows of any arrays passed alongside.
    case_weights
        Case weights, one per row (a column name in `data`, or an array). Must be finite
        and strictly positive. Default is `None` (all weights `1`).

    Returns
    -------
    MaxComboResult
        A result object with attributes:

        - `statistic`: The maximum absolute Z-statistic across all weight functions.
        - `p_value`: P-value from the multivariate normal distribution.
        - `z_statistics`: Dictionary mapping each (rho, gamma) tuple to its Z-statistic.
        - `correlation`: Correlation matrix between the Z-statistics under H0.
        - `method`: Description of the test.

    Details
    -------
    The MaxCombo test is based on the joint distribution of the standardized weighted
    log-rank statistics under H0. Under the null hypothesis of equal survival, the
    Z-statistics are asymptotically multivariate normal with mean zero and a correlation
    matrix determined by the shared risk-set structure. The p-value is computed as

    $$
    p = P\bigl(\max_j |Z_j| \ge T_{\mathrm{obs}}\bigr)
      = 1 - P\bigl(\text{all } |Z_j| < T_{\mathrm{obs}}\bigr),
    $$

    where the probability is evaluated under the multivariate normal using Sobol
    quasi-Monte Carlo integration.

    References
    ----------
    Lee S.H. (2007). On the versatility of the combination of the weighted log-rank
    statistics. *Computational Statistics & Data Analysis*, 51(12), 6557-6564.

    Examples
    --------
    Test whether survival differs between the two sexes in the `lung` dataset using
    the default four-weight MaxCombo:

    ```{python}
    import greenwood as gw

    lung = gw.load_dataset("lung", backend="polars")

    result = gw.maxcombo_test("Surv(time, status) ~ sex", data=lung)
    result
    ```

    Examine which weight function produced the largest signal:

    ```{python}
    result.z_statistics
    ```

    Use a custom weight set focusing on standard and delayed effects:

    ```{python}
    gw.maxcombo_test("Surv(time, status) ~ sex", weights=[(0, 0), (0, 1)], data=lung)
    ```
    """
    bound = bind_fit_inputs(
        surv,
        data=data,
        labels={"weights": case_weights, "group": group, "strata": strata},
        rhs_to="group",
        required=("group",),
        estimator="maxcombo_test()",
    )
    surv = bound.surv
    group = bound.labels["group"]
    strata = bound.labels["strata"]

    from ._ingest import to_1d_array as _to_1d_array
    from ._surv import CensoringType

    if surv.type not in (CensoringType.RIGHT, CensoringType.COUNTING):
        raise NotImplementedError(
            f"maxcombo_test supports right-censored and counting-process responses, "
            f"not {surv.type.value!r}."
        )

    labels_all = _to_1d_array(group, dtype=object)
    if labels_all.shape[0] != surv.n:
        raise ValueError("`group` must have the same length as the response.")

    strata_arr = None
    if strata is not None:
        strata_arr = _to_1d_array(strata, dtype=object)
        if strata_arr.shape[0] != surv.n:
            raise ValueError("`strata` must have the same length as the response.")

    entry = surv.entry
    exit_ = surv.stop
    event = surv.event
    obs_weight = bound.labels["weights"] if bound.labels["weights"] is not None else np.ones(surv.n)

    groups = group_levels(bound, "group")
    if len(groups) != 2:
        raise ValueError("maxcombo_test requires exactly two groups.")
    if np.count_nonzero(event) == 0:
        raise ValueError("No events in the data; the test is undefined.")

    if weights is None:
        weights = [(0, 0), (1, 0), (0, 1), (1, 1)]
    if len(weights) < 1:
        raise ValueError("At least one weight function is required.")

    z_vec, corr = _maxcombo_z_and_corr(
        entry, exit_, event, obs_weight, labels_all, groups, strata_arr, weights
    )

    stat = float(np.max(np.abs(z_vec)))
    p_inside = _pmvnorm_max_abs(stat, corr)
    p_value = max(1.0 - p_inside, 0.0)

    z_dict = {w: float(z_vec[i]) for i, w in enumerate(weights)}
    weight_str = ", ".join(f"({r},{g})" for r, g in weights)
    method = f"MaxCombo test [{weight_str}]"
    if strata is not None:
        method = f"Stratified {method[0].lower()}{method[1:]}"

    return MaxComboResult(
        statistic=stat,
        p_value=p_value,
        z_statistics=z_dict,
        correlation=corr,
        method=method,
    )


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


def pairwise_logrank_test(
    surv: Surv | Outcome | str,
    group: Any = None,
    *,
    data: Any = None,
    weights: Any = None,
    rho: float = 0.0,
    gamma: float = 0.0,
    weighting: str = "fleming_harrington",
    s_star: float | None = None,
    t_star: float | None = None,
    strata: Any = None,
    correction: str = "holm",
    format: str | None = None,
) -> Any:
    r"""Pairwise log-rank tests for all group pairs with multiple-comparison correction.

    Runs the log-rank test on every pair of groups, then adjusts p-values to control for
    multiple testing. This answers the question: "Which pairs of groups have significantly
    different survival?" when you have more than two groups.

    After the global log-rank test (via `logrank_test`) indicates groups differ, this
    pairwise test reveals which pairs are significantly different and by how much. P-values
    are adjusted across all pairs using a chosen correction method to control the false
    discovery rate or family-wise error rate.

    **Typical workflow**: First run `logrank_test` to test overall group differences. If
    significant, use `pairwise_logrank_test` to identify which pairs differ. The adjusted
    p-values account for testing multiple pairs from the same data.

    Parameters
    ----------
    surv
        A `Surv` response object representing censored survival times. Supports right-censored
        data or counting-process format. Constructed with `gw.Surv()`, for example
        `gw.Surv(time=..., event=...)` or `gw.Surv(time=..., time2=..., event=...)`.
        An `Outcome` or a formula string such as `'Surv(time, status == 2) ~ sex'` is also accepted,
        with its columns read from `data`. The right-hand side names the `group` column(s) and
        `strata(x)` terms set `strata`.
    group
        Group labels, one per observation. Can be a Narwhals series, 1-D array, or Python
        sequence. Must have at least 3 unique levels (to create multiple pairs). Must have
        the same length as `surv`{.gd-no-link}.
    rho, gamma
        Fleming-Harrington weight exponents for the log-rank test (same as `logrank_test`).
        Default `(0, 0)` gives standard log-rank; `(1, 0)` gives Peto-Peto (emphasizes early
        events).
    weighting, s_star, t_star
        The weight function, as in `logrank_test`: `"fleming_harrington"` (default),
        `"gehan_breslow"`, `"tarone_ware"`, `"peto_peto"`, `"modified_peto_peto"`, or
        `"modestly_weighted"` with `s_star` or `t_star`. Each pair's weights come from the
        risk sets of its two groups.
    strata
        Optional stratifying factor. When provided, each pairwise test is stratified by this
        factor (computed within each stratum, then combined). Use to control for confounding.
    correction
        Multiple-comparison adjustment method applied across all pairwise p-values:

        - `"holm"` (default): Controls family-wise error rate. Conservative; recommended for
          small numbers of pairs (fewer than ~10).
        - `"bh"`: Benjamini-Hochberg false-discovery rate. Less conservative; recommended for
          many pairs. Allows more false positives but focuses on their rate.
        - `"bonferroni"`: Bonferroni correction. Very conservative; adjusted $p = p \times m$,
          where $m$ is the number of pairs.
        - `"none"`: No adjustment. Use only if you're testing a single pre-planned pair
          (though use `logrank_test` directly in that case).
    format
        Output format: `None` (default), `"pandas"`, `"polars"`, or `"pyarrow"`. When
        `None`, a backend is auto-detected (Polars, then Pandas, then PyArrow).
    data
        A data frame (pandas, Polars, PyArrow, DuckDB, a lazy frame, ...) holding the columns named
        by the response, `group`, and `strata`. When `surv`{.gd-no-link} is an `Outcome` or a
        formula, rows with a missing value in any column used are dropped first, along with the
        matching rows of any arrays passed alongside.
    weights
        Case weights, one per row (a column name in `data`, or an array). Must be finite
        and strictly positive. Default is `None` (all weights `1`).

    Returns
    -------
    pandas.DataFrame, polars.DataFrame, or pyarrow.Table
        One row per pair of groups with columns:

        - `group1`, `group2`: The pair of group labels being compared.
        - `statistic`: Chi-square test statistic for the pair.
        - `p_value`: Raw (unadjusted) log-rank p-value for the pair.
        - `p_adjusted`: Adjusted p-value after multiple-comparison correction. Use this for
          significance testing (e.g., p_adjusted < 0.05).

    Details
    -------
    The number of pairs tested is $C(k, 2) = k(k-1)/2$, where $k$ is the number of groups. For
    $k=3$, that's 3 pairs; for $k=5$, that's 10 pairs. Larger numbers of pairs can reduce power
    per comparison (wider adjusted confidence intervals), so keep the number of groups
    reasonable when possible.

    The adjustment method affects stringency: Holm controls false discovery more strictly
    (lower type-I error, higher type-II error), while Benjamini-Hochberg is more permissive
    (higher type-I error rate overall, but controls the proportion of false discoveries).

    Examples
    --------
    Test pairwise survival differences among the four cell types in the `veteran` dataset.
    A global log-rank test first shows that cell types differ overall, but doesn't say which
    pairs differ:

    ```{python}
    import greenwood as gw

    # Load the data
    vet = gw.load_dataset("veteran", backend="polars")

    # Run a global log-rank test across all cell types
    gw.logrank_test("Surv(time, status) ~ celltype", data=vet)
    ```

    The pairwise test compares all six pairs of cell types and returns a table with the
    test statistic, raw p-value, and adjusted p-value for each pair. Pass `format=` to
    choose the backend (here, Polars); use `p_adjusted` for significance testing:

    ```{python}
    # Compare all pairs of cell types with Holm-adjusted p-values
    pairs = gw.pairwise_logrank_test("Surv(time, status) ~ celltype", data=vet, format="polars")
    pairs
    ```

    Filter to significant pairs (adjusted p-value < 0.05). Request `format="pandas"` here so
    we can use boolean-mask filtering:

    ```{python}
    # Filter to pairs with statistically significant differences
    pairs = gw.pairwise_logrank_test("Surv(time, status) ~ celltype", data=vet, format="pandas")
    pairs[pairs["p_adjusted"] < 0.05]
    ```

    Use the Peto-Peto (Wilcoxon) weighting to emphasize early survival differences:

    ```{python}
    # Use Peto-Peto weighting to emphasize early event times
    gw.pairwise_logrank_test("Surv(time, status) ~ celltype", rho=1, data=vet, format="polars")
    ```

    Use Benjamini-Hochberg adjustment (less conservative) if you're interested in which pairs
    show evidence of differences (false-discovery rate control rather than family-wise error):

    ```{python}
    # Use Benjamini-Hochberg correction for false-discovery rate control
    gw.pairwise_logrank_test(
        "Surv(time, status) ~ celltype", correction="bh", data=vet, format="polars"
    )
    ```
    """
    spec = _weighting(weighting, rho, gamma, s_star, t_star)
    bound = bind_fit_inputs(
        surv,
        data=data,
        labels={"weights": weights, "group": group, "strata": strata},
        rhs_to="group",
        required=("group",),
        estimator="pairwise_logrank_test()",
    )
    surv = bound.surv
    group = bound.labels["group"]
    strata = bound.labels["strata"]

    from ._ingest import to_1d_array as _to_1d_array
    from ._surv import CensoringType

    if surv.type not in (CensoringType.RIGHT, CensoringType.COUNTING):
        raise NotImplementedError(
            f"pairwise_logrank_test supports right-censored and counting-process responses, "
            f"not {surv.type.value!r}."
        )
    labels_all = _to_1d_array(group, dtype=object)
    if labels_all.shape[0] != surv.n:
        raise ValueError("`group` must have the same length as the response.")
    strata_arr = None
    if strata is not None:
        strata_arr = _to_1d_array(strata, dtype=object)
        if strata_arr.shape[0] != surv.n:
            raise ValueError("`strata` must have the same length as the response.")

    entry, exit_, event = surv.entry, surv.stop, surv.event
    weight = bound.labels["weights"] if bound.labels["weights"] is not None else np.ones(surv.n)
    groups = group_levels(bound, "group")
    if len(groups) < 2:
        raise ValueError("pairwise_logrank_test needs at least two groups.")

    rows: list[dict[str, Any]] = []
    raw_p: list[float] = []
    for a, b in itertools.combinations(groups, 2):
        m = (labels_all == a) | (labels_all == b)
        stat, dfree, _, _ = _logrank_statistic(
            entry[m],
            exit_[m],
            event[m],
            weight[m],
            labels_all[m],
            [a, b],
            None if strata_arr is None else strata_arr[m],
            spec,
        )
        p = float(chi2.sf(stat, dfree))
        raw_p.append(p)
        rows.append({"group1": a, "group2": b, "statistic": stat, "p_value": p})

    for row, p_adj in zip(rows, _p_adjust(raw_p, correction), strict=True):
        row["p_adjusted"] = p_adj
    columns = {key: [row[key] for row in rows] for key in rows[0]}
    return to_dataframe(columns, format=format)


def trend_test(
    surv: Surv | Outcome | str,
    group: Any = None,
    *,
    data: Any = None,
    weights: Any = None,
    scores: Array | None = None,
    rho: float = 0.0,
    gamma: float = 0.0,
    weighting: str = "fleming_harrington",
    s_star: float | None = None,
    t_star: float | None = None,
    strata: Any = None,
) -> TestResult:
    r"""Test for linear trend across ordered groups using the log-rank test family.

    A trend test is a one-degree-of-freedom test for whether survival changes linearly
    across ordered groups (e.g., disease stages I, II, III, IV or dose levels: low,
    medium, high). It's more powerful than the multi-degree-of-freedom log-rank test when
    groups are naturally ordered.

    The test assigns numeric scores to each group (default: 0, 1, 2, ... in group order)
    and tests whether a linear relationship exists between group score and survival. It can
    be combined with Fleming-Harrington weights and stratification, just like `logrank_test`.

    **When to use trend tests**: Use when groups are naturally ordered and you want a
    higher-power test for a linear trend, rather than testing all possible differences.
    For exploratory analysis without assuming order, use `logrank_test` instead.

    Parameters
    ----------
    surv
        A `Surv` response object representing censored survival times. Supports right-censored
        data or counting-process format.
        An `Outcome` or a formula string such as `'Surv(time, status == 2) ~ sex'` is also accepted,
        with its columns read from `data`. The right-hand side names the `group` column(s) and
        `strata(x)` terms set `strata`.
    group
        Group labels (typically ordered categories like 0, 1, 2, 3 for dose levels or stages).
        Can be a Narwhals series, 1-D array, or Python sequence. Must have at least 2 groups.
        Must have the same length as `surv`{.gd-no-link}.
    scores
        Numeric scores assigned to each group to define the linear trend. If `None` (default),
        the groups get the scores 0, 1, 2, ..., (k-1) in group order, where k is the number of
        groups. Numbers are in numeric order, text in code-point order, and a pandas
        `Categorical` or a Polars `Enum` keeps its declared order. Provide custom scores as a
        dictionary mapping group labels to numeric values (e.g., `{1: 0, 2: 1, 3: 2}` for stage
        labels 1,2,3) to use different scoring (e.g., unequal spacing). Scores can be any real
        numbers (including negative).
    rho
        Fleming-Harrington weight exponent applied to the pooled survival probability.
        The default of `0` gives a standard trend test with equal weight across all times.
    gamma
        Fleming-Harrington weight exponent applied to (1 - pooled survival probability).
        The default of `0`; combined with `rho=1` gives Peto-Peto (Wilcoxon) trend test
        emphasizing early events. See `logrank_test` for more details on Fleming-Harrington
        weighting.
    weighting, s_star, t_star
        The weight function, as in `logrank_test`: `"fleming_harrington"` (default),
        `"gehan_breslow"`, `"tarone_ware"`, `"peto_peto"`, `"modified_peto_peto"`, or
        `"modestly_weighted"` with `s_star` or `t_star`.
    strata
        Optional stratifying factor. When provided, the trend test is computed separately
        within each stratum, then combined (stratified trend test). Use to control for
        confounding while testing a linear trend.
    data
        A data frame (pandas, Polars, PyArrow, DuckDB, a lazy frame, ...) holding the columns named
        by the response, `group`, and `strata`. When `surv`{.gd-no-link} is an `Outcome` or a
        formula, rows with a missing value in any column used are dropped first, along with the
        matching rows of any arrays passed alongside.
    weights
        Case weights, one per row (a column name in `data`, or an array). Must be finite
        and strictly positive. Default is `None` (all weights `1`).

    Returns
    -------
    TestResult
        A result object with attributes:

        - `statistic`: chi-square test statistic (always 1 degree of freedom).
        - `df`: always `1` for trend tests.
        - `p_value`: upper-tail chi-square p-value.
        - `method`: description of the test, e.g., "Linear trend test", "Stratified linear
          trend test", "G-rho trend test (rho=1, gamma=0)".
        - `observed`: dictionary mapping each group to observed event count (unweighted).
        - `expected`: dictionary mapping each group to expected event count under null.

    Details
    -------
    The test uses a linear contrast with assigned scores:

    - $U = \sum_i \text{score}[i] \cdot (O[i] - E[i])$
    - $V = \sum_i \sum_j \text{score}[i] \cdot \text{score}[j] \cdot \text{Cov}[i, j]$
    - $\chi^2 = U^2 / V \sim \chi^2(1)$

    Here Cov is the covariance matrix of the observed-minus-expected counts. The counts of the
    groups are correlated, so the off-diagonal terms matter whenever there are more than two
    groups. Shifting or rescaling the scores leaves the statistic unchanged.

    Without tied event times, this is the score test from a Cox model with the group's score as
    a numeric covariate.

    Examples
    --------
    Test for linear trend in survival across ordered ECOG performance-status grades:

    ```{python}
    import greenwood as gw

    # Load the data (rows with a missing ECOG grade are dropped when the test runs)
    lung = gw.load_dataset("lung", backend="polars")

    # Default: ECOG grades are sorted and assigned scores 0,1,2,3
    result = gw.trend_test("Surv(time, status) ~ ph.ecog", data=lung)
    result
    ```

    Use custom scores to give different weight to each grade:

    ```{python}
    # Quadratic scores emphasize the steep decline from ECOG 2 to ECOG 3
    scores = {0: 0, 1: 1, 2: 4, 3: 9}
    gw.trend_test("Surv(time, status) ~ ph.ecog", scores=scores, data=lung)
    ```

    Use Peto-Peto weighting to emphasize early differences:

    ```{python}
    # Peto-Peto: rho=1 gives more weight to early event times
    gw.trend_test("Surv(time, status) ~ ph.ecog", rho=1, gamma=0, data=lung)
    ```

    Use `gamma=1` to emphasize late differences, where survival has fallen:

    ```{python}
    # gamma=1 gives more weight to late event times
    gw.trend_test("Surv(time, status) ~ ph.ecog", rho=0, gamma=1, data=lung)
    ```

    Use the Tarone-Ware weights, the square root of the number at risk:

    ```{python}
    gw.trend_test("Surv(time, status) ~ ph.ecog", weighting="tarone_ware", data=lung)
    ```

    Stratified by sex to control for a confounder:

    ```{python}
    # Stratify by sex to adjust for a known confounder
    gw.trend_test("Surv(time, status) ~ ph.ecog + strata(sex)", data=lung)
    ```
    """
    spec = _weighting(weighting, rho, gamma, s_star, t_star)
    bound = bind_fit_inputs(
        surv,
        data=data,
        labels={"weights": weights, "group": group, "strata": strata},
        rhs_to="group",
        required=("group",),
        estimator="trend_test()",
    )
    surv = bound.surv
    group = bound.labels["group"]
    strata = bound.labels["strata"]

    from ._ingest import to_1d_array as _to_1d_array
    from ._surv import CensoringType

    if surv.type not in (CensoringType.RIGHT, CensoringType.COUNTING):
        raise NotImplementedError(
            f"trend_test supports right-censored and counting-process responses, "
            f"not {surv.type.value!r}."
        )

    labels_all = _to_1d_array(group, dtype=object)
    if labels_all.shape[0] != surv.n:
        raise ValueError("`group` must have the same length as the response.")

    strata_arr = None
    if strata is not None:
        strata_arr = _to_1d_array(strata, dtype=object)
        if strata_arr.shape[0] != surv.n:
            raise ValueError("`strata` must have the same length as the response.")

    entry = surv.entry
    exit_ = surv.stop
    event = surv.event
    weight = bound.labels["weights"] if bound.labels["weights"] is not None else np.ones(surv.n)

    groups = group_levels(bound, "group")
    if len(groups) < 2:
        raise ValueError("trend_test needs at least two groups.")
    if np.count_nonzero(event) == 0:
        raise ValueError("No events in the data; the test is undefined.")

    # Get scores for each group
    if scores is None:
        # Default: assign 0, 1, 2, ..., k-1 to sorted groups
        group_scores = {g: float(i) for i, g in enumerate(groups)}
    else:
        # Convert scores dict to numeric (or validate if array provided)
        if isinstance(scores, dict):
            group_scores = {g: float(scores[g]) for g in groups}
        else:
            # scores provided as array/list indexed by group order
            scores_arr = np.asarray(scores, dtype=float)
            if len(scores_arr) != len(groups):
                raise ValueError(
                    f"scores length ({len(scores_arr)}) must match number of groups ({len(groups)})"
                )
            group_scores = {g: scores_arr[i] for i, g in enumerate(groups)}

    # Compute observed, expected, and variance for each group (like logrank_test)
    # Get full statistics across all groups
    observed_all, expected_all, var_all = _logrank_uv(
        entry, exit_, event, weight, labels_all, groups, spec
    )

    if strata_arr is None:
        # No stratification: use results directly
        observed_dict = dict(zip(groups, observed_all.tolist(), strict=True))
        expected_dict = dict(zip(groups, expected_all.tolist(), strict=True))
        var_matrix = var_all
    else:
        # Stratified: sum across strata
        observed_all_strat = np.zeros(len(groups))
        expected_all_strat = np.zeros(len(groups))
        var_all_strat = np.zeros((len(groups), len(groups)))

        for s in np.unique(strata_arr):
            m = strata_arr == s
            o, e, v = _logrank_uv(
                entry[m], exit_[m], event[m], weight[m], labels_all[m], groups, spec
            )
            observed_all_strat += o
            expected_all_strat += e
            var_all_strat += v

        observed_dict = dict(zip(groups, observed_all_strat.tolist(), strict=True))
        expected_dict = dict(zip(groups, expected_all_strat.tolist(), strict=True))
        var_matrix = var_all_strat

    # Compute trend statistic using contrast scores
    # U = s'(O - E) and V = s' Var s, with the full covariance matrix of O - E. The group
    # counts are correlated, so the off-diagonal terms are needed.
    s = np.array([group_scores[g] for g in groups], dtype=float)
    u = sum(group_scores[g] * (observed_dict[g] - expected_dict[g]) for g in groups)
    v = float(s @ var_matrix @ s)

    if v <= 0:  # pragma: no cover
        raise ValueError(  # pragma: no cover
            "Variance is non-positive; cannot compute trend statistic. "
            "Check for data issues (e.g., no events in some groups)."
        )

    statistic = float(u**2 / v)
    df = 1

    p_value = float(chi2.sf(statistic, df))

    method = "Linear trend test" if spec == _Weighting() else spec.label("trend test")
    if strata is not None:
        method = _stratified(method)

    return TestResult(
        statistic=statistic,
        df=df,
        p_value=p_value,
        method=method,
        observed=observed_dict,
        expected=expected_dict,
    )
