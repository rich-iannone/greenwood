"""The actuarial (Cutler-Ederer) life table.

Follow-up is grouped into fixed intervals, and survival is estimated interval by interval with
those withdrawn during an interval counted as at risk for half of it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from ._backends import to_dataframe
from ._outcome import bind_fit_inputs

if TYPE_CHECKING:
    from ._outcome import Outcome
    from ._surv import Surv

__all__ = ["life_table"]

Array = npt.NDArray[Any]


def life_table(
    surv: Surv | Outcome | str,
    *,
    breaks: Any,
    data: Any = None,
    group: Any = None,
    weights: Any = None,
    conf_level: float = 0.95,
    conf_type: str = "log",
    format: str | None = None,
) -> Any:
    r"""The actuarial life table, with survival estimated over fixed intervals.

    The actuarial (Cutler-Ederer) life table groups follow-up into intervals, such as years since
    diagnosis, and estimates the probability of surviving each one. It is the classic summary of
    survival when event times are only known to the interval, as in registry and insurance data,
    and a compact one when they are known exactly.

    Subjects withdrawn during an interval are assumed to leave, on average, halfway through it, so
    each counts as at risk for half the interval. The number at risk in interval $j$ is
    $n'_j = n_j - c_j / 2$, where $n_j$ enter the interval and $c_j$ are withdrawn in it. With
    $d_j$ events, the probability of an event in the interval is $q_j = d_j / n'_j$, and survival
    to the start of interval $j$ is $S_j = \prod_{i < j} (1 - q_i)$.

    Parameters
    ----------
    surv
        A right-censored `Surv` response. An `Outcome` or a formula string such as
        `'Surv(time, status == 2) ~ sex'` is also accepted, with its columns read from `data`. The
        right-hand side names the `group` column(s).
    breaks
        The start of each interval, in increasing order. Interval $j$ runs from `breaks[j]` up to
        (not including) `breaks[j + 1]`, and the last interval is open, so it holds all later
        follow-up. No follow-up time may come before the first break.
    data
        A data frame (pandas, Polars, PyArrow, DuckDB, a lazy frame, ...) holding the columns named
        by the response, `group`, and `weights`. When `surv`{.gd-no-link} is an `Outcome` or a
        formula, rows with a missing value in any column used are dropped first, along with the
        matching rows of any arrays passed alongside.
    group
        Optional grouping variable, one value per subject: a column name, a Series, or an array.
        Each group gets its own table, in the order of the group values.
    weights
        Optional case weights. Every count is then a sum of weights.
    conf_level
        The confidence level of the interval around survival (default 0.95).
    conf_type
        The scale of the confidence interval: `"log"` (the default), `"log-log"`, or `"plain"`, as
        for `KaplanMeier`.
    format
        The output DataFrame backend: `"pandas"`, `"polars"`, or `"pyarrow"`. `None` picks the
        first one installed.

    Returns
    -------
    DataFrame
        One row per group and interval:

        - `strata`: the group's label, `"all"` without `group`.
        - `start`, `end`: the interval. `end` is infinite for the last one.
        - `n_enter`: the number entering the interval.
        - `n_censor`: the number withdrawn (censored) in the interval.
        - `n_event`: the number of events in the interval.
        - `n_risk`: the effective number at risk, `n_enter - n_censor / 2`.
        - `prob_event`: the conditional probability of an event in the interval.
        - `estimate`, `std_error`, `conf_low`, `conf_high`: survival at the start of the
          interval, with Greenwood's standard error and the confidence interval.
        - `density`, `density_std_error`: the probability density at the interval's midpoint.
        - `hazard`, `hazard_std_error`: the hazard rate at the interval's midpoint.

        The density and the hazard are missing for the last interval, which has no width.

    Details
    -------
    Greenwood's standard error of survival is
    $S_j \sqrt{\sum_{i < j} d_i / (n'_i (n'_i - d_i))}$. With interval width $h_j$, the density is
    $f_j = S_j q_j / h_j$ and the hazard is $\lambda_j = d_j / (h_j (n'_j - d_j / 2))$, with the
    standard errors of Gehan (1969).

    An interval that no one enters has no estimate of $q_j$, so the estimates for later intervals
    are missing too.

    Cutler, S. J. and Ederer, F. (1958). Maximum utilization of the life table method in analyzing
    survival. *Journal of Chronic Diseases*, 8, 699-712.

    Gehan, E. A. (1969). Estimating survival functions from the life table. *Journal of Chronic
    Diseases*, 21, 629-644.

    Examples
    --------
    A life table of the `lung` data in intervals of 150 days:

    ```{python}
    import greenwood as gw

    lung = gw.load_dataset("lung", backend="polars")
    death = gw.Outcome.surv(time="time", event="status")

    gw.life_table(death, breaks=range(0, 901, 150), data=lung, format="polars")
    ```

    One table for each sex, from a formula:

    ```{python}
    gw.life_table(
        "Surv(time, status) ~ sex", breaks=[0, 365, 730], data=lung, format="polars"
    )
    ```
    """
    from ._nonparametric import _CONF_TYPES
    from ._strata import resolve_strata
    from ._surv import CensoringType

    if conf_type not in _CONF_TYPES:
        raise ValueError(f"conf_type must be one of {sorted(_CONF_TYPES)}, got {conf_type!r}.")
    if not 0.0 < conf_level < 1.0:
        raise ValueError(f"`conf_level` must be between 0 and 1, got {conf_level!r}.")
    cuts = np.asarray(list(breaks) if not isinstance(breaks, np.ndarray) else breaks, dtype=float)
    if cuts.ndim != 1 or cuts.shape[0] == 0 or not np.all(np.isfinite(cuts)):
        raise ValueError("`breaks` must be one or more finite numbers.")
    if np.any(np.diff(cuts) <= 0):
        raise ValueError("`breaks` must be strictly increasing.")

    bound = bind_fit_inputs(
        surv,
        data=data,
        labels={"group": group, "weights": weights},
        rhs_to="group",
        estimator="life_table()",
    )
    surv = bound.surv
    if surv.type != CensoringType.RIGHT:
        raise ValueError(f"life_table() needs right-censored data, not {surv.type.value!r}.")
    time = surv.stop
    if np.any(time < cuts[0]):
        raise ValueError("Every follow-up time must be at or after the first of `breaks`.")
    event = surv.event.astype(bool)
    w = bound.labels["weights"]
    w = np.ones(surv.n) if w is None else w
    labels, levels, _ = resolve_strata(bound, "group")
    z = float(_z_value(conf_level))

    blocks: list[dict[str, Array]] = []
    for level in levels:
        rows = labels == level
        block = _life_table_block(time[rows], event[rows], w[rows], cuts, conf_type, z)
        block["strata"] = np.full(cuts.shape[0], level, dtype=object)
        blocks.append(block)
    columns = ["strata", *_COLUMNS]
    return to_dataframe(
        {name: np.concatenate([block[name] for block in blocks]) for name in columns},
        format=format,
    )


_COLUMNS = (
    "start",
    "end",
    "n_enter",
    "n_censor",
    "n_event",
    "n_risk",
    "prob_event",
    "estimate",
    "std_error",
    "conf_low",
    "conf_high",
    "density",
    "density_std_error",
    "hazard",
    "hazard_std_error",
)


def _z_value(conf_level: float) -> float:
    from scipy.stats import norm

    return float(norm.ppf((1.0 + conf_level) / 2.0))


def _life_table_block(
    time: Array, event: Array, w: Array, breaks: Array, conf_type: str, z: float
) -> dict[str, Array]:
    """One group's life table."""
    from ._nonparametric import _km_confidence

    k = breaks.shape[0]
    end = np.append(breaks[1:], np.inf)
    interval = np.searchsorted(breaks, time, side="right") - 1
    n_event = np.bincount(interval, weights=w * event, minlength=k).astype(float)
    n_censor = np.bincount(interval, weights=w * ~event, minlength=k).astype(float)
    # Every time is at or after the first break, so those entering an interval are those leaving
    # it or a later one.
    n_enter = np.cumsum((n_event + n_censor)[::-1])[::-1]
    n_risk = n_enter - n_censor / 2.0
    width = end - breaks
    with np.errstate(divide="ignore", invalid="ignore"):
        q = n_event / n_risk
        p = 1.0 - q
        estimate = np.append(1.0, np.cumprod(p)[:-1])
        terms = np.where(n_event == 0, 0.0, n_event / (n_risk * (n_risk - n_event)))
        green = np.append(0.0, np.cumsum(terms)[:-1])
        sigma = np.sqrt(green)
        density = estimate * q / width
        density_se = estimate / width * np.sqrt(q**2 * green + q * p / n_risk)
        hazard = n_event / (width * (n_risk - n_event / 2.0))
        hazard_se = np.sqrt(
            (1.0 - (width * hazard / 2.0) ** 2) * hazard * 2.0 / (width * (1.0 + p) * n_risk)
        )
    conf_low, conf_high = _km_confidence(estimate, sigma, conf_type, z)
    for values in (density, density_se, hazard, hazard_se):
        values[-1] = np.nan
    return {
        "start": breaks.copy(),
        "end": end,
        "n_enter": n_enter,
        "n_censor": n_censor,
        "n_event": n_event,
        "n_risk": n_risk,
        "prob_event": q,
        "estimate": estimate,
        "std_error": estimate * sigma,
        "conf_low": conf_low,
        "conf_high": conf_high,
        "density": density,
        "density_std_error": density_se,
        "hazard": hazard,
        "hazard_std_error": hazard_se,
    }
