"""Prediction-performance metrics for survival models.

- `concordance_index`: Harrell's C-statistic for an arbitrary risk score, validated against R's
  `survival::concordance`.
- `concordance_index_ipcw`: Uno's IPCW-corrected concordance index, more robust under heavy
  censoring than Harrell's C.
- `brier_score` / `integrated_brier_score`: the inverse-probability-of-censoring-weighted (Graf)
  Brier score at fixed times and its time integral, validated against R's `survival:::brier`.
- `d_statistic`: Royston and Sauerbrei's D statistic of prognostic separation, with its explained
  variation R^2_D.

The concordance, AUC, and Brier scores need right-censored responses, and their competing-risks
versions need multi-state right-censored ones. They don't account for delayed entry or for left or
interval censoring, so other response types are rejected.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from ._outcome import bind_fit_inputs
from ._pairs import comparison_sums, harrell_counts, score_ranks

if TYPE_CHECKING:
    from ._outcome import Outcome
    from ._surv import Surv

__all__ = [
    "concordance_index",
    "concordance_index_ipcw",
    "concordance_index_incidence",
    "concordance_index_ci",
    "concordance_index_compare",
    "d_statistic",
    "brier_score",
    "brier_score_incidence",
    "integrated_brier_score",
    "integrated_brier_score_incidence",
    "calibration",
    "calibration_incidence",
    "accuracy_in_time",
    "time_dependent_auc",
    "integrated_auc",
    "score_cr",
]

Array = npt.NDArray[Any]


def _check_metric_response(surv: Surv, estimator: str, *, competing: bool = False) -> None:
    """Reject censoring types for which the prediction metric is not defined here."""
    from ._surv import CensoringType

    expected = CensoringType.MRIGHT if competing else CensoringType.RIGHT
    if surv.type != expected:
        kind = "multi-state right-censored" if competing else "right-censored"
        raise ValueError(f"{estimator} needs {kind} data, not {surv.type.value!r}.")


def concordance_index(
    surv: Surv | Outcome | str, risk: Any, *, data: Any = None, weights: Any = None
) -> float:
    r"""Harrell's concordance index: discrimination of risk scores against observed survival.

    Computes Harrell's C-statistic, a measure of how well a risk score discriminates between
    subjects who experience early events and those who survive longer. The concordance index
    compares all comparable pairs of subjects: those with an observed event are compared to those
    still under observation at the same time or later. Higher risk should correspond to earlier
    failure. If predictions match reality better than chance, the index exceeds 0.5.

    **Interpretation**:

    - 0.5: Random discrimination (no better than a coin flip)
    - 0.6-0.7: Moderate discrimination (clinically useful)
    - 0.7-0.8: Strong discrimination
    - 0.8+: Excellent discrimination (rare in practice)

    **Practical use**: Validates a model's ability to rank subjects by risk. After fitting a Cox
    model or other survival model, compute the concordance index of its predictions to assess
    out-of-sample discrimination. A model with high concordance index generalizes well to ranking
    future subjects by risk.

    Parameters
    ----------
    surv
        A right-censored `Surv` response (time-to-event data).
        An `Outcome` or a formula response such as `'Surv(time, status == 2)'` is also accepted,
        with its columns read from `data`.
    risk
        Risk score for each subject, one per observation. Can be a 1-D array, Pandas/Polars series,
        or Python sequence. Higher values indicate higher risk (earlier expected failure). Examples:
        Cox model linear predictor, predicted log-hazard, or predicted cumulative incidence.
    data
        A data frame (pandas, Polars, PyArrow, DuckDB, a lazy frame, ...) holding the columns named
        by the response and `risk`. When `surv`{.gd-no-link} is an `Outcome` or a formula, rows with
        a missing value in any column used are dropped first, along with the matching rows of any
        arrays passed alongside.
    weights
        Optional case weights, one per subject: an array, a series, or the name of a column of
        `data`. A pair of subjects counts as the product of their two weights, so a subject with a
        weight of 2 counts as two copies of that subject. Only the relative sizes of the weights
        matter. The default (`None`) gives every subject a weight of 1.

    Returns
    -------
    float
        Concordance index between 0 and 1. Values above 0.5 indicate the model discriminates better
        than random. Below 0.5 indicates worse-than-random discrimination (possibly an inverted risk
        scale).

    Raises
    ------
    ValueError
        If the response isn't right-censored, `risk` or `weights` has the wrong length, a weight
        isn't finite and positive, or there are no comparable pairs.

    Details
    -------
    **Pair comparison rule**:

    - A subject with an observed event at time t is compared to all subjects still under observation
      at time t or later (including censored subjects at exactly t).
    - Pairs are concordant if the subject with the event has higher risk than the subject without.
    - Pairs with tied risk scores are counted as 0.5 (half-concordant).
    - Pairs with the same event time are excluded.

    **Censoring handling**: Censored subjects are handled through the comparable pairs definition. A
    censored subject at time t can only be compared to subjects with events at times strictly
    greater than t. This avoids artificial inflation of concordance from censored subjects.

    **Relationship to other metrics**: The concordance index is related to the rank correlation
    between risk and observed survival. It's invariant to monotonic transformations of risk (e.g.,
    $\exp(\text{lp})$ vs. $\text{lp}$ both give the same concordance).

    Examples
    --------
    Fit a Cox model on the `lung` dataset and evaluate its discrimination. Higher linear predictor
    values should correspond to earlier deaths.

    ```{python}
    import greenwood as gw

    # Load data and name the response columns
    lung = gw.load_dataset("lung", backend="polars")
    death = gw.Outcome.surv(time="time", event="status")
    cox = gw.CoxPH().fit(death, covariates=["age", "sex"], data=lung)

    # Compute the concordance index from the Cox linear predictor
    lp = cox.predict(type="lp")
    c_index = gw.concordance_index(death, risk=lp, data=lung)
    c_index
    ```

    A concordance index of ~0.6 indicates moderate discrimination. Compare with baseline (naive
    model assuming all subjects are at equal risk):

    ```{python}
    import numpy as np

    # Compare model discrimination against a naive baseline
    baseline_c = gw.concordance_index(death, risk=np.zeros(lung.height), data=lung)
    print(f"Baseline: {baseline_c:.3f}")
    print(f"Cox model: {c_index:.3f}")
    print(f"Improvement: {c_index - baseline_c:.3f}")
    ```

    Evaluate on hold-out test data to assess generalization (use Cox model fit on training data,
    predict on test data):

    ```{python}
    # cox = CoxPH().fit(y_train, covariates=x_train)
    # lp_test = cox.predict(x_test, type="lp")
    # c_test = gw.concordance_index(y_test, lp_test)
    ```
    """
    bound = bind_fit_inputs(
        surv,
        data=data,
        labels={"risk": risk, "weights": weights},
        estimator="concordance_index()",
    )
    surv = bound.surv
    _check_metric_response(surv, "concordance_index()")
    risk = bound.labels["risk"]

    from ._ingest import to_1d_array as _to_1d_array
    from ._outcome import _case_weights  # pyright: ignore[reportPrivateUsage]

    scores = _to_1d_array(risk)
    if scores.shape[0] != surv.n:
        raise ValueError("`risk` must have the same length as the response.")
    w = _case_weights(bound.labels["weights"], surv)

    concordant, comparable = harrell_counts(surv.stop, surv.event.astype(bool), scores, w)
    if comparable == 0.0:
        raise ValueError("No comparable pairs found.")
    return concordant / comparable


def concordance_index_ipcw(
    surv: Surv | Outcome | str,
    risk: Any,
    *,
    data: Any = None,
    tau: float | None = None,
) -> float:
    r"""IPCW concordance index (Uno et al., 2011) for right-censored survival data.

    An inverse-probability-of-censoring-weighted concordance index that corrects for censoring bias.
    Unlike Harrell's C, the IPCW concordance is a consistent estimator of the true concordance
    probability even under informative censoring patterns. It is more robust when censoring is heavy
    or differs across risk groups.

    **When to use this instead of** `concordance_index` (Harrell's C):

    - when censoring exceeds 30-40% of subjects.
    - when censoring patterns differ across risk groups (informative censoring).
    - when comparing models across datasets with different censoring rates.

    **Interpretation**: Same scale as Harrell's C (0.5 = random, 1.0 = perfect discrimination).
    Values are comparable to Harrell's C under light censoring and diverge when censoring is heavy.

    Parameters
    ----------
    surv
        A right-censored `Surv` response (time-to-event data). An `Outcome` or a formula response
        such as `'Surv(time, status == 2)'` is also accepted, with its columns read from `data`.
    risk
        Risk score for each subject, one per observation. Higher values indicate higher risk
        (earlier expected failure). Accepts a 1-D array, Pandas/Polars Series, or Python sequence.
    tau
        Truncation time. Only pairs with an event before `tau` contribute. This avoids instability
        from low censoring survival in the tail. Defaults to the largest observed event time.
    data
        A data frame (pandas, Polars, PyArrow, DuckDB, a lazy frame, ...) holding the columns named
        by the response and `risk`. When `surv`{.gd-no-link} is an `Outcome` or a formula, rows with
        a missing value in any column used are dropped first, along with the matching rows of any
        arrays passed alongside.

    Returns
    -------
    float
        IPCW concordance index between 0 and 1.

    Details
    -------
    **Uno estimator**: For each subject $i$ with an observed event at $T_i \le \tau$, compare
    against all subjects $j$ with $T_j > T_i$:

    $$
    \hat{C}_{\mathrm{IPCW}} =
    \frac{\displaystyle\sum_{i:\Delta_i=1,\,T_i \le \tau}
          \hat{G}(T_i^-)^{-2}
          \Bigl[\#\{j: T_j > T_i,\, \eta_j < \eta_i\}
               + \tfrac{1}{2}\#\{j: T_j > T_i,\, \eta_j = \eta_i\}\Bigr]}
         {\displaystyle\sum_{i:\Delta_i=1,\,T_i \le \tau}
          \hat{G}(T_i^-)^{-2} \cdot \#\{j: T_j > T_i\}}
    $$

    where $\hat{G}$ is the Kaplan-Meier estimate of the censoring distribution.

    **Truncation**: Restricting to events before $\tau$ avoids instability from dividing by very
    small censoring probabilities in the tail. The default $\tau$ is the largest event time. Set it
    explicitly to the maximum follow-up of interest.

    Examples
    --------
    Fit a Cox model on the `lung` dataset and compute the IPCW concordance:

    ```{python}
    import greenwood as gw

    lung = gw.load_dataset("lung", backend="polars")
    death = gw.Outcome.surv(time="time", event="status")
    cox = gw.CoxPH().fit(death, covariates=["age", "sex"], data=lung)

    lp = cox.predict(type="lp")

    # Compare Harrell's C with IPCW C
    c_harrell = gw.concordance_index(death, risk=lp, data=lung)
    c_ipcw = gw.concordance_index_ipcw(death, risk=lp, data=lung)
    print(f"Harrell C: {c_harrell:.4f}")
    print(f"IPCW C:    {c_ipcw:.4f}")
    ```

    Truncate at 1 year to focus on short-term discrimination:

    ```{python}
    c_1yr = gw.concordance_index_ipcw(death, risk=lp, tau=365.0, data=lung)
    print(f"IPCW C (1-year): {c_1yr:.4f}")
    ```
    """
    bound = bind_fit_inputs(
        surv,
        data=data,
        labels={"risk": risk},
        estimator="concordance_index_ipcw()",
    )
    surv = bound.surv
    _check_metric_response(surv, "concordance_index_ipcw()")
    risk = bound.labels["risk"]

    from ._ingest import to_1d_array as _to_1d_array

    scores = _to_1d_array(risk)
    T = surv.stop
    evt = surv.event.astype(bool)
    n = surv.n
    if scores.shape[0] != n:
        raise ValueError("`risk` must have the same length as the response.")

    if tau is None:
        event_times = T[evt]
        if event_times.shape[0] == 0:
            raise ValueError("No events in the data.")
        tau = float(event_times.max())

    g_times, g_surv = _censoring_survival(surv)

    def _g_left(t_arr: Array) -> Array:
        if g_times.shape[0] == 0:
            return np.ones(len(t_arr))
        idx = np.searchsorted(g_times, t_arr, side="left") - 1
        return np.where(idx >= 0, g_surv[idx.clip(min=0)], 1.0)

    case_mask = evt & (tau >= T)
    if not case_mask.any():
        raise ValueError(f"No events before tau={tau}.")

    no_competing = np.zeros(n, dtype=bool)
    return _uno_concordance(T, scores, np.nonzero(case_mask)[0], _g_left(T), no_competing)[0]


def _uno_concordance(
    time: Array,
    scores: Array,
    cases: Array,
    g: Array,
    competing: Array,
    *,
    influence: bool = False,
) -> tuple[float, Array]:
    """Uno's IPCW concordance, and each row's influence on it when asked for.

    Each case i is compared with every row whose time is later, with weight 1 / G(T_i-)^2, and
    with every competing event j (a row in `competing` with G(T_j-) > 0) at or before T_i, with
    weight 1 / (G(T_i-) G(T_j-)). `g` holds G(T-) for each row, and cases with G(T_i-) = 0 are
    left out. The influence of a row is the derivative of the estimate in its case weight, with
    the censoring weights held fixed. It's an empty array unless asked for.
    """
    n = time.shape[0]
    cases = cases[g[cases] > 0]
    rank, valid = score_ranks(scores)
    case_rank = rank[cases]
    case_valid = valid[cases]
    order = np.argsort(time, kind="stable")
    sorted_time = time[order]

    # Type A pairs: the rows with a later time, a prefix of the rows in decreasing time.
    later = order[::-1]
    count_a = n - np.searchsorted(sorted_time, time[cases], side="right")
    below_a, tied_a, _, total_a = comparison_sums(
        case_rank, case_valid, rank[later], valid[later], np.ones(n), count_a
    )
    # Type B pairs: the competing events at or before the case, in increasing time.
    pool_b = order[competing[order] & (g[order] > 0)]
    count_b = np.searchsorted(time[pool_b], time[cases], side="right")
    below_b, tied_b, _, total_b = comparison_sums(
        case_rank, case_valid, rank[pool_b], valid[pool_b], 1.0 / g[pool_b], count_b
    )

    weight_a = 1.0 / g[cases] ** 2
    weight_b = 1.0 / g[cases]
    numerator = float(weight_a @ (below_a + 0.5 * tied_a) + weight_b @ (below_b + 0.5 * tied_b))
    denominator = float(weight_a @ total_a + weight_b @ total_b)
    if denominator == 0.0:
        raise ValueError("No comparable pairs found.")
    c_hat = numerator / denominator
    if not influence:
        return c_hat, np.zeros(0)

    # Upweighting either member of a pair scales that pair, so both members get its contribution
    # w * (pair - c_hat) / denominator. A case sums it over its own pairs.
    phi = np.zeros(n)
    phi[cases] = (
        weight_a * (below_a + 0.5 * tied_a - c_hat * total_a)
        + weight_b * (below_b + 0.5 * tied_b - c_hat * total_b)
    ) / denominator
    # A row's type A pairs are with the cases before it, where the pair is concordant when the
    # case's score is above the row's.
    by_time = cases[np.argsort(time[cases], kind="stable")]
    count = np.searchsorted(time[by_time], time, side="left")
    _, tied, above, total = comparison_sums(
        rank, valid, rank[by_time], valid[by_time], 1.0 / g[by_time] ** 2, count
    )
    phi += (above + 0.5 * tied - c_hat * total) / denominator
    # A competing event's type B pairs are with the cases at or after it.
    after = by_time[::-1]
    count = cases.shape[0] - np.searchsorted(time[by_time], time[pool_b], side="left")
    _, tied, above, total = comparison_sums(
        rank[pool_b], valid[pool_b], rank[after], valid[after], 1.0 / g[after], count
    )
    phi[pool_b] += (above + 0.5 * tied - c_hat * total) / g[pool_b] / denominator
    return c_hat, phi


def _censoring_survival(surv: Surv) -> tuple[Array, Array]:
    from ._competing import _censoring_km

    status = np.where(surv.event, 1, 0)
    return _censoring_km(surv.stop, status)


def brier_score(
    surv: Surv | Outcome | str, survival_prob: Any, times: Any, *, data: Any = None
) -> Array:
    r"""IPCW (Graf) Brier score of predicted survival probabilities at specified times.

    Measures calibration and accuracy of predicted survival probabilities at fixed time points using
    inverse-probability-of-censoring-weighted (IPCW) averaging. The Brier score is the mean squared
    difference between predicted and observed outcomes, weighted so censored subjects contribute
    honestly without bias.

    **Interpretation**:

    - Ranges from 0 (perfect predictions) to 1 (worst possible).
    - Lower is better. A Brier score of 0.25 means, on average, predictions are off by $\pm 0.5$ in
    terms of squared deviation.
    - **Null model baseline**: A model predicting 50% survival at every time has Brier score
    $\approx 0.25$. Compare your model to this baseline to assess practical improvement.
    - Score typically increases with time (harder to predict farther into the future).

    **Practical use**: After fitting a survival model (Cox, parametric, flexible), evaluate
    calibration at important clinical horizons (e.g., 1-year, 5-year survival). Compute Brier scores
    at multiple times, then use `integrated_brier_score()` for a single summary.

    Parameters
    ----------
    surv
        A right-censored `Surv` response (time-to-event data). An `Outcome` or a formula response
        such as `'Surv(time, status == 2)'` is also accepted, with its columns read from `data`.
    survival_prob
        Predicted survival probabilities, shape `(n_subjects, n_times)`. Each entry is a predicted
        probability of surviving beyond the corresponding time. Must be between `0` and `1`.
        For example: columns from `CoxPH.predict(type="survival", times=...)` (excluding the `time`
        column), transposed so rows are times and columns are subjects.
    times
        Evaluation times where Brier scores are computed. 1-D array-like. Must have length equal to
        the second dimension of `survival_prob`.
    data
        A data frame (pandas, Polars, PyArrow, DuckDB, a lazy frame, ...) holding the columns named
        by the response and `survival_prob`. When `surv`{.gd-no-link} is an `Outcome` or a formula,
        rows with a missing value in any column used are dropped first, along with the matching rows
        of any arrays passed alongside.

    Returns
    -------
    ndarray
        Brier score at each time, shape `(len(times),)`. Lower is better.

    Details
    -------
    **Graf (IPCW) Brier score**: The unbiased Brier score under censoring is

    $$
    BS(t) = E\left[(S(t) - \hat{S}(t))^2 \cdot \text{weights}\right],
    $$

    where:

    - $S(t)$ is the true survival status at time $t$ (1 if alive, 0 if dead)
    - $\hat{S}(t)$ is the predicted survival probability
    - $\text{weights}$ are inverse-probability-of-censoring: inverse of the censoring survival
      function

    Mathematically:

    $$
    BS(t) = \frac{1}{n} \sum_{\text{dead at } t} \frac{(\hat{S}_i(t))^2}{G(t_i^-)}
            + \frac{1}{n} \sum_{\text{alive at } t} \frac{(1 - \hat{S}_i(t))^2}{G(t)}
    $$

    where $G(u)$ is the Kaplan-Meier estimate of the censoring distribution (probability of not
    being censored).

    **Advantages over MSE**: IPCW weighting makes the Brier score unbiased under censoring,
    unlike naive MSE which would be biased (censored subjects look artificially "correct").

    **Time dependence**: Brier scores typically increase with time in chronic-disease settings
    (longer prediction horizons are harder). They may decrease in acute-illness settings
    (events cluster early, predictions stabilize).

    Examples
    --------
    Fit a Cox model on the `lung` dataset and evaluate its calibration (how accurately does
    it predict survival?) at a few horizons.

    ```{python}
    import greenwood as gw
    import numpy as np

    # Load data and name the response columns
    lung = gw.load_dataset("lung", backend="polars")
    death = gw.Outcome.surv(time="time", event="status")
    cox = gw.CoxPH().fit(death, covariates=["age", "sex"], data=lung)

    # Compute Brier scores at three clinically relevant horizons
    times = [180, 365, 540]
    surv_pred = cox.predict(lung, type="survival", times=times, format="pandas")
    probs = surv_pred.iloc[:, 1:].to_numpy().T
    brier = gw.brier_score(death, survival_prob=probs, times=times, data=lung)
    brier
    ```

    Brier scores at three time points. Scores typically increase over time. Compare to a
    null model (all subjects at 50% survival) to assess improvement:

    ```{python}
    # Compare model calibration against a naive 50% baseline
    null_probs = np.full_like(probs, 0.5)
    null_brier = gw.brier_score(death, survival_prob=null_probs, times=times, data=lung)
    print(f"Null model Brier: {null_brier}")
    print(f"Cox model Brier: {brier}")
    print(f"Improvement: {null_brier - brier}")
    ```

    Summarize Brier scores across times into a single summary via time-averaged Brier score:

    ```{python}
    # Summarize calibration as a single integrated Brier score
    ibs = gw.integrated_brier_score(death, survival_prob=probs, times=times, data=lung)
    print(f"Integrated Brier Score: {ibs:.3f}")
    ```
    """
    bound = bind_fit_inputs(
        surv,
        data=data,
        labels={"survival_prob": survival_prob},
        estimator="brier_score()",
    )
    surv = bound.surv
    _check_metric_response(surv, "brier_score()")
    survival_prob = bound.labels["survival_prob"]

    query = np.atleast_1d(np.asarray(times, dtype=float))
    probs = np.asarray(survival_prob, dtype=float)
    if probs.shape != (surv.n, query.shape[0]):
        raise ValueError(
            f"survival_prob must have shape (n_obs, len(times)) = "
            f"({surv.n}, {query.shape[0]}), got {probs.shape}."
        )

    exit_ = surv.stop
    event = surv.event
    drop_times, drop_surv = _censoring_survival(surv)

    def g_left(t: Array) -> Array:  # censoring survival just before t (1 if no censoring)
        if drop_times.shape[0] == 0:
            return np.ones_like(np.atleast_1d(t), dtype=float)
        idx = np.searchsorted(drop_times, t, side="left") - 1
        return np.where(idx >= 0, drop_surv[idx.clip(min=0)], 1.0)

    g_at_exit = g_left(exit_)
    out = np.empty(query.shape[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        for j, t in enumerate(query):
            s = probs[:, j]
            dead = (exit_ <= t) & event
            alive = exit_ > t
            g_t = float(g_left(np.array([t]))[0])
            contrib = np.where(
                dead,
                s**2 / g_at_exit,
                np.where(alive, (1.0 - s) ** 2 / g_t, 0.0),
            )
            out[j] = float(contrib.mean())
    return out


def integrated_brier_score(
    surv: Surv | Outcome | str, survival_prob: Any, times: Any, *, data: Any = None
) -> float:
    r"""Integrated (time-averaged) Brier score across multiple time points.

    Summarizes Brier scores computed at multiple time horizons into a single summary metric
    via trapezoidal integration. This provides an overall calibration measure that doesn't
    emphasize any particular time point.

    **Use this to**: Reduce multiple Brier scores (one per time point) to a single number
    for model comparison. A single IBS score makes it easier to compare two models or report
    a single "calibration quality" metric.

    **Interpretation**: Same scale as Brier score (0 = perfect, 1 = worst). Values of
    0.15-0.25 are typical for reasonable survival models. Values > 0.30 suggest poor
    calibration.

    Parameters
    ----------
    surv
        A right-censored `Surv` response. An `Outcome` or a formula response such as
        `'Surv(time, status == 2)'` is also accepted, with its columns read from `data`.
    survival_prob
        Predicted survival probabilities, shape `(n_subjects, n_times)`.
    times
        Evaluation times (must be at least 2 to define an interval). The IBS is computed as the area
        under the Brier-score curve from times[0] to times[-1], normalized by the time span.
    data
        A data frame (pandas, Polars, PyArrow, DuckDB, a lazy frame, ...) holding the columns named
        by the response and `survival_prob`. When `surv`{.gd-no-link} is an `Outcome` or a formula,
        rows with a missing value in any column used are dropped first, along with the matching rows
        of any arrays passed alongside.

    Returns
    -------
    float
        Integrated Brier score (time-averaged). Lower is better.

    Details
    -------
    **Computation**: The integrated Brier score is

    $$
    IBS = \frac{1}{t_{\max} - t_{\min}} \int BS(t) \, dt
    $$

    Using trapezoidal rule to approximate the integral. This ensures the summary score
    balances contributions from all times without emphasizing early or late horizons.

    **Time scale sensitivity**: IBS weights contribution proportionally to time intervals.
    If you have many time points clustered early (e.g., 10 times in [0, 100] and 1 time at
    [1000]), early times dominate. Use evenly-spaced time points for balanced assessment.

    Examples
    --------
    Fit a Cox model and compute its integrated Brier score over a range of times:

    ```{python}
    import greenwood as gw

    # Load data and name the response columns
    lung = gw.load_dataset("lung", backend="polars")
    death = gw.Outcome.surv(time="time", event="status")
    cox = gw.CoxPH().fit(death, covariates=["age", "sex"], data=lung)

    # Compute the integrated Brier score across three time horizons
    times = [180, 365, 540]
    surv_pred = cox.predict(lung, type="survival", times=times, format="pandas")
    probs = surv_pred.iloc[:, 1:].to_numpy().T
    ibs = gw.integrated_brier_score(death, survival_prob=probs, times=times, data=lung)
    ibs
    ```

    Compare two models via their integrated Brier scores. Lower is better:

    ```{python}
    # cox2 = gw.CoxPH().fit(death, covariates=["age", "sex", "ph.ecog"], data=lung)
    # surv_pred2 = cox2.predict(...)
    # ibs2 = gw.integrated_brier_score(death, probs2, times, data=lung)
    # print(f"Model 1 IBS: {ibs:.3f}")
    # print(f"Model 2 IBS: {ibs2:.3f}")
    # print(f"Better model: {'Model 2' if ibs2 < ibs else 'Model 1'}")
    ```

    Compute integrated Brier score over a wide range of times to get an overall calibration
    assessment:

    ```{python}
    # Use a finer time grid for a more robust calibration summary
    times_wide = list(range(100, 700, 50))
    surv_pred_wide = cox.predict(
        lung, type="survival", times=times_wide, format="pandas"
    )
    probs_wide = surv_pred_wide.iloc[:, 1:].to_numpy().T
    ibs_wide = gw.integrated_brier_score(
        death, survival_prob=probs_wide, times=times_wide, data=lung
    )
    print(f"IBS over {len(times_wide)} time points: {ibs_wide:.3f}")
    ```
    """
    bound = bind_fit_inputs(
        surv,
        data=data,
        labels={"survival_prob": survival_prob},
        estimator="integrated_brier_score()",
    )
    surv = bound.surv
    _check_metric_response(surv, "integrated_brier_score()")
    survival_prob = bound.labels["survival_prob"]

    query = np.atleast_1d(np.asarray(times, dtype=float))
    if query.shape[0] < 2:
        raise ValueError("integrated_brier_score needs at least two times.")
    scores = brier_score(surv, survival_prob, query)
    area = float(np.sum(np.diff(query) * (scores[:-1] + scores[1:]) / 2.0))
    return area / float(query[-1] - query[0])


def _survival_at(km: Any, time: float) -> tuple[float, float, float]:
    """Read a Kaplan-Meier estimate and its confidence limits at a single time."""
    # Read straight off the fitted arrays, so no DataFrame library is required here.
    grid = km.time_
    idx = int(np.searchsorted(grid, time, side="right")) - 1
    if idx < 0:
        return 1.0, 1.0, 1.0
    return float(km.survival_[idx]), float(km.conf_low_[idx]), float(km.conf_high_[idx])


def calibration(
    surv: Surv | Outcome | str,
    predicted: Any,
    time: float,
    *,
    data: Any = None,
    n_bins: int = 10,
    conf_level: float = 0.95,
    format: str | None = None,
) -> Any:
    """Assess calibration of predicted survival probabilities at a fixed time.

    Subjects are grouped into `n_bins` bins by their predicted survival probability at `time=`.
    Within each bin the mean prediction is compared against the observed survival, a Kaplan-Meier
    estimate at `time` for that bin's subjects. A well-calibrated model has the observed values
    close to the predicted ones (points near the diagonal).

    Parameters
    ----------
    surv
        The `Surv` response (right-censored or counting-process). An `Outcome` or a formula response
        such as `'Surv(time, status == 2)'` is also accepted, with its columns read from `data`.
    predicted
        Predicted survival probability at `time`, one per subject (for example a column of
        `CoxPH.predict(newdata, type="survival", times=[time])`).
    time
        The horizon at which predictions are assessed.
    n_bins
        Number of prediction bins (default 10). Bins are quantile-based. Empty bins are dropped, so
        ties in `predicted` may yield fewer rows.
    conf_level
        Confidence level for the observed (Kaplan-Meier) interval.
    format
        Output format for the returned DataFrame: `None` (default), `"pandas"`, `"polars"`, or
        `"pyarrow"`. `None` (the default) will auto-detects and prefer Polars if available (falls
        back to Pandas, then Pyarrow, and raises an error if no DataFrame library is available).
    data
        A data frame (pandas, Polars, PyArrow, DuckDB, a lazy frame, ...) holding the columns named
        by the response and `predicted`. When `surv`{.gd-no-link} is an `Outcome` or a formula, rows
        with a missing value in any column used are dropped first, along with the matching rows of
        any arrays passed alongside.

    Returns
    -------
    DataFrame
        One row per bin with columns `bin`, `n`{.gd-no-link}, `predicted` (mean), `observed`,
        `observed_lower`, `observed_upper`. Format depends on the `format`{.gd-no-link} parameter.

    Details
    -------
    Bins are formed by splitting subjects into `n_bins` quantile-based groups of their
    predicted survival probability. Within each bin the Kaplan–Meier estimate at `time`
    gives the observed survival, and the mean of the predictions gives the predicted value.
    A well-calibrated model produces points that lie along the 45-degree diagonal when
    plotted as observed vs. predicted. Systematic departures from the diagonal indicate
    over- or under-prediction in that probability range.

    Examples
    --------
    Fit a Cox model on the bundled `lung` dataset and assess calibration at one year. Each
    bin's mean predicted survival is compared against the observed Kaplan–Meier survival for
    that bin's subjects:

    ```{python}
    import greenwood as gw

    # Load data and name the response columns
    lung = gw.load_dataset("lung", backend="polars")
    death = gw.Outcome.surv(time="time", event="status")
    cox = gw.CoxPH().fit(death, covariates=["age", "sex"], data=lung)

    # Assess one-year calibration across five prediction bins
    surv = cox.predict(lung, type="survival", times=[365.0], format="pandas")
    predicted = surv.iloc[0, 1:].to_numpy()
    gw.calibration(
        death, predicted=predicted, time=365.0, n_bins=5, data=lung, format="polars"
    )
    ```
    """
    bound = bind_fit_inputs(
        surv,
        data=data,
        labels={"predicted": predicted},
        estimator="calibration()",
    )
    surv = bound.surv
    predicted = bound.labels["predicted"]

    from ._backends import to_dataframe
    from ._nonparametric import KaplanMeier
    from ._resample import _subset_surv

    pred = np.asarray(predicted, dtype=float)
    if pred.shape[0] != surv.n:
        raise ValueError("`predicted` must have one value per subject.")
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2.")
    horizon = float(time)

    edges = np.quantile(pred, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    bin_idx = np.clip(np.searchsorted(edges, pred, side="right") - 1, 0, n_bins - 1)

    rows: list[dict[str, Any]] = []
    for b in range(n_bins):
        members = np.where(bin_idx == b)[0]
        if members.size == 0:
            continue
        km = KaplanMeier(conf_level=conf_level).fit(_subset_surv(surv, members))
        observed, lower, upper = _survival_at(km, horizon)
        rows.append(
            {
                "bin": len(rows) + 1,
                "n": int(members.size),
                "predicted": float(pred[members].mean()),
                "observed": observed,
                "observed_lower": lower,
                "observed_upper": upper,
            }
        )
    return to_dataframe(
        {col: [row[col] for row in rows] for col in rows[0]}
        if rows
        else {
            "bin": [],
            "n": [],
            "predicted": [],
            "observed": [],
            "observed_lower": [],
            "observed_upper": [],
        },
        format=format,
    )


def time_dependent_auc(
    surv: Surv | Outcome | str, marker: Any, times: Any, *, data: Any = None
) -> Array:
    r"""IPCW (Uno) time-dependent AUC at specified times.

    Computes the cumulative-dynamic AUC at each requested time using the inverse-probability-
    of-censoring-weighted (IPCW) estimator of Uno et al. (2011). At each time $t$, *cases*
    are subjects who experienced an event by $t$ and *controls* are subjects still at risk
    after $t$. The AUC measures how well the marker separates the two groups, correcting for
    censoring bias via IPCW weights.

    **Interpretation**:

    - 0.5: Random discrimination (marker carries no prognostic information at $t$).
    - > 0.5: Better-than-random. The marker ranks earlier-failing subjects higher.
    - 1.0: Perfect discrimination at $t$.
    - AUC tends to vary with $t$. Use `integrated_auc()` for a single summary.

    **Higher marker = higher risk** convention: the marker should be on a scale where larger
    values indicate greater hazard (e.g., a Cox linear predictor, a predicted cumulative
    incidence, or a biomarker positively associated with failure). To use a *lower-is-worse*
    marker (e.g., predicted survival probability), negate it first.

    Parameters
    ----------
    surv
        A right-censored `Surv` response. An `Outcome` or a formula response such as
        `'Surv(time, status == 2)'` is also accepted, with its columns read from `data`.
    marker
        Risk score for each subject (one value per observation). Higher values should indicate
        higher risk (earlier expected failure). Accepts a 1-D array, pandas/Polars Series, or Python
        sequence.
    times
        Evaluation times where the AUC is computed. 1-D array-like. Times before the first event or
        after the last observation yield `nan`.
    data
        A data frame (pandas, Polars, PyArrow, DuckDB, a lazy frame, ...) holding the columns named
        by the response and `marker`. When `surv`{.gd-no-link} is an `Outcome` or a formula, rows
        with a missing value in any column used are dropped first, along with the matching rows of
        any arrays passed alongside.

    Returns
    -------
    ndarray
        AUC at each requested time, shape `(len(times),)`. Values are in [0, 1] or `nan`
        when a time has no cases or no controls.

    Details
    -------
    **Uno et al. (2011) estimator**: For time $t$ let

    - cases: $\mathcal{C}(t) = \{i : T_i \le t,\; \Delta_i = 1\}$
    - controls: $\mathcal{K}(t) = \{j : T_j > t\}$
    - IPCW weight for case $i$: $w_i = \hat{G}(T_i-)^{-2}$, where $\hat{G}$ is the
      Kaplan-Meier estimate of the *censoring* survival function.

    $$
    \widehat{AUC}(t) =
    \frac{\displaystyle\sum_{i \in \mathcal{C}(t)} w_i
          \Bigl[\#\{j\in\mathcal{K}(t):\eta_j < \eta_i\}
               + \tfrac{1}{2}\#\{j\in\mathcal{K}(t):\eta_j = \eta_i\}\Bigr]}
         {|\mathcal{K}(t)| \cdot \displaystyle\sum_{i \in \mathcal{C}(t)} w_i}
    $$

    When $G(t) = 1$ (no censoring) the estimator reduces to the empirical AUC of the
    binary problem "case vs. control at $t$".

    Control scores are sorted and searched at each evaluation time. This avoids constructing
    the case-by-control matrix: the pair counting uses $O(n \log n)$ time and $O(n)$ memory
    per time point for $n$ observations.

    **Relationship to concordance**: The Harrell C-statistic is closely related to the
    time-averaged AUC across all event times. Use `integrated_auc()` to obtain a single
    time-averaged summary that is directly comparable to the C-index.

    Examples
    --------
    Fit a Cox model on the `lung` dataset and compute its time-dependent AUC using the linear
    predictor as the risk marker.

    ```{python}
    import greenwood as gw

    # Load data and name the response columns
    lung = gw.load_dataset("lung", backend="polars")
    death = gw.Outcome.surv(time="time", event="status")
    cox = gw.CoxPH().fit(death, covariates=["age", "sex"], data=lung)

    # Compute time-dependent AUC at three clinically relevant horizons
    lp = cox.predict(type="lp")
    auc = gw.time_dependent_auc(death, marker=lp, times=[180, 365, 540], data=lung)
    auc
    ```

    Compare discrimination of two models via `integrated_auc()`:

    ```{python}
    # Summarize discrimination as a single time-averaged AUC
    ibs = gw.integrated_auc(death, marker=lp, times=[180, 365, 540], data=lung)
    ibs
    ```
    """
    bound = bind_fit_inputs(
        surv,
        data=data,
        labels={"marker": marker},
        estimator="time_dependent_auc()",
    )
    surv = bound.surv
    _check_metric_response(surv, "time_dependent_auc()")
    marker = bound.labels["marker"]

    from ._ingest import to_1d_array as _to_1d_array

    scores = _to_1d_array(marker)
    query = np.atleast_1d(np.asarray(times, dtype=float))
    if scores.shape[0] != surv.n:
        raise ValueError("`marker` must have the same length as the response.")

    T = surv.stop
    evt = surv.event.astype(bool)

    # Censoring KM: G(t-) is the censoring survival just before t.
    g_times, g_surv = _censoring_survival(surv)

    def _g_left(t_arr: Array) -> Array:
        if g_times.shape[0] == 0:
            return np.ones(len(t_arr))
        idx = np.searchsorted(g_times, t_arr, side="left") - 1
        return np.where(idx >= 0, g_surv[idx.clip(min=0)], 1.0)

    out = np.empty(query.shape[0])
    for j, t in enumerate(query):
        case_mask = (t >= T) & evt
        ctrl_mask = t < T
        n_ctrl = int(ctrl_mask.sum())

        if case_mask.sum() == 0 or n_ctrl == 0:
            out[j] = np.nan
            continue

        # IPCW weights: 1 / G(T_i-)^2 for each case
        g_case = _g_left(T[case_mask])
        with np.errstate(divide="ignore", invalid="ignore"):
            w = np.where(g_case > 0, 1.0 / g_case**2, 0.0)

        eta_case = scores[case_mask]
        eta_ctrl = np.sort(scores[ctrl_mask])

        # Two binary searches count controls below and tied with each case,
        # without materializing the (n_cases, n_controls) comparison matrix.
        below = np.searchsorted(eta_ctrl, eta_case, side="left")
        at_or_below = np.searchsorted(eta_ctrl, eta_case, side="right")
        # Preserve the subtraction-based behavior for non-finite markers:
        # NaN comparisons and ties between equal infinities contribute zero.
        tied = np.where(np.isfinite(eta_case), at_or_below - below, 0)
        concordant = np.where(np.isnan(eta_case), 0.0, below + 0.5 * tied)

        num = float(np.dot(w, concordant))
        denom = float(w.sum()) * n_ctrl
        out[j] = num / denom if denom > 0.0 else np.nan

    return out


def integrated_auc(
    surv: Surv | Outcome | str, marker: Any, times: Any, *, data: Any = None
) -> float:
    r"""Time-averaged IPCW AUC across multiple time points.

    Summarises `time_dependent_auc()` into a single number via trapezoidal integration over the
    supplied time range. This provides a discrimination summary analogous to Harrell's C-statistic
    but with explicit IPCW bias-correction for censoring.

    **Interpretation**: Same scale as `time_dependent_auc()` (0.5 = random, 1.0 = perfect). Values
    of 0.6-0.7 indicate moderate and 0.7+ indicate strong discrimination.

    Parameters
    ----------
    surv
        A right-censored `Surv` response. An `Outcome` or a formula response such as
        `'Surv(time, status == 2)'` is also accepted, with its columns read from `data`.
    marker
        Risk score for each subject. Higher values indicate higher risk.
    times
        Evaluation times (at least 2). The integrated AUC is computed as the area under the
        AUC curve from `times[0]` to `times[-1]`, normalized by the time span. `nan` time
        points (no cases or controls) are dropped before integration.
    data
        A data frame (pandas, Polars, PyArrow, DuckDB, a lazy frame, ...) holding the columns named
        by the response and `marker`. When `surv`{.gd-no-link} is an `Outcome` or a formula, rows
        with a missing value in any column used are dropped first, along with the matching rows of
        any arrays passed alongside.

    Returns
    -------
    float
        Time-averaged AUC in [0, 1]. Higher is better.

    Details
    -------
    The integrated AUC is computed as the area under the time-dependent AUC curve
    (from `time_dependent_auc()`) divided by the time span, giving a single scalar
    summary of discrimination across the specified horizon. Time points that produce
    `nan` AUC values (no cases or no controls at that time) are dropped before
    integration.

    Examples
    --------
    Compute the integrated AUC of a Cox model's linear predictor across three
    clinically relevant time horizons (6, 12, and 18 months):

    ```{python}
    import greenwood as gw

    # Load data and name the response columns
    lung = gw.load_dataset("lung", backend="polars")
    death = gw.Outcome.surv(time="time", event="status")
    cox = gw.CoxPH().fit(death, covariates=["age", "sex"], data=lung)

    # Compute the time-averaged AUC across three horizons
    lp = cox.predict(type="lp")
    gw.integrated_auc(death, marker=lp, times=[180, 365, 540], data=lung)
    ```
    """
    bound = bind_fit_inputs(
        surv,
        data=data,
        labels={"marker": marker},
        estimator="integrated_auc()",
    )
    surv = bound.surv
    _check_metric_response(surv, "integrated_auc()")
    marker = bound.labels["marker"]

    query = np.atleast_1d(np.asarray(times, dtype=float))
    if query.shape[0] < 2:
        raise ValueError("integrated_auc needs at least two times.")
    auc = time_dependent_auc(surv, marker, query)
    valid = ~np.isnan(auc)
    if valid.sum() < 2:
        raise ValueError(
            "integrated_auc: fewer than two valid AUC values after dropping nan time points."
        )
    t_v = query[valid]
    a_v = auc[valid]
    area = float(np.sum(np.diff(t_v) * (a_v[:-1] + a_v[1:]) / 2.0))
    return area / float(t_v[-1] - t_v[0])


def _censoring_survival_multistate(surv: Surv) -> tuple[Array, Array]:
    """Censoring KM for a multistate Surv: any event (status > 0) counts as 'event'."""
    from ._competing import _censoring_km

    status = np.where(surv.status > 0, 1, 0)
    return _censoring_km(surv.stop, status)


def brier_score_incidence(
    surv: Surv | Outcome | str,
    incidence_prob: Any,
    times: Any,
    *,
    data: Any = None,
    cause: int,
) -> Array:
    r"""IPCW Brier score for a cause-specific cumulative incidence function at specified times.

    Extends the Graf (1999) IPCW Brier score to competing risks following Kretowska (2018). Measures
    how accurately predicted cumulative incidence probabilities for a specific cause match the
    observed cause-specific outcomes, correcting for censoring bias.

    This is suitable for use after fitting a competing-risks model (`FineGray`, `AalenJohansen`,
    `MultiState`) that produces predicted CIF curves, evaluate whether the predicted cause-specific
    probabilities are well-calibrated.

    **Interpretation**:

    - Ranges from 0 (perfect predictions) to 1 (worst possible).
    - Lower is better. Compare to a null model that predicts the marginal CIF at each time.
    - Score typically increases with time (longer horizons are harder to predict).

    Parameters
    ----------
    surv
        A multi-state right-censored `Surv` response (from `gw.Surv()` with a categorical event).
        The `status`{.gd-no-link} column encodes 0 = censored, 1 = first cause, 2 = second
        cause, etc.
        An `Outcome` or a formula response such as `'Surv(time, factor(status))'` is also accepted,
        with its columns read from `data`.
    incidence_prob
        Predicted cumulative incidence probabilities for the cause of interest, shape
        `(n_subjects, n_times)`. Each entry is a predicted probability that cause `cause` has
        occurred by the corresponding time. Values should be in [0, 1].
    times
        Evaluation times where Brier scores are computed. 1-D array-like. Must have length equal to
        the second dimension of `incidence_prob`.
    cause
        The cause of interest, as an integer event code from the `Surv` response. For example, if
        the response's states are `("relapse", "death")`, then `cause=1` evaluates predictions for
        relapse and `cause=2` evaluates predictions for death.
    data
        A data frame (pandas, Polars, PyArrow, DuckDB, a lazy frame, ...) holding the columns named
        by the response and `incidence_prob`. When `surv`{.gd-no-link} is an `Outcome` or a formula,
        rows with a missing value in any column used are dropped first, along with the matching rows
        of any arrays passed alongside.

    Returns
    -------
    ndarray
        Brier score at each time, shape `(len(times),)`. Lower is better.

    Details
    -------
    The cause-specific IPCW Brier score at time $t$ for cause $k$ is:

    $$
    BS_k(t) = \frac{1}{n} \sum_{i=1}^{n} \hat{\omega}_i(t)
    \bigl(\mathbb{1}(T_i \le t,\, \Delta_i = k) - \hat{F}_k(t \mid \mathbf{x}_i)\bigr)^2
    $$

    where $\hat{F}_k(t \mid \mathbf{x}_i)$ is the predicted CIF for cause $k$, and the IPCW
    weights are:

    $$
    \hat{\omega}_i(t) = \frac{\mathbb{1}(T_i \le t,\, \Delta_i > 0)}{\hat{G}(T_i)}
    + \frac{\mathbb{1}(T_i > t)}{\hat{G}(t)}
    $$

    Subjects censored before $t$ receive zero weight. Subjects who experienced any event (including
    competing causes) before $t$ are weighted by the inverse censoring probability at their event
    time. Subjects still at risk after $t$ are weighted by the inverse censoring probability at $t$.

    Examples
    --------
    Name the competing endpoints in the `mgus2` dataset (progression to PCM vs. death) and
    evaluate a marginal Aalen-Johansen CIF as a naive baseline model:

    ```{python}
    import greenwood as gw
    import numpy as np

    # The first of progression (PCM) or death, each with its own time and status columns
    mgus2 = gw.load_dataset("mgus2", backend="polars")
    first = gw.Outcome.first_event(
        endpoints={"pcm": ("ptime", "pstat"), "death": ("futime", "death")}
    )

    # Fit Aalen-Johansen for the marginal CIF
    aj = gw.AalenJohansen().fit(first, data=mgus2)
    cif_df = aj.to_frame(format="polars")
    pcm_cif = cif_df.filter(cif_df["cause"] == "pcm")

    # Interpolate the marginal CIF at evaluation times
    times = np.array([60, 120, 240])
    marginal = np.array(
        [float(np.interp(t, pcm_cif["time"].to_numpy(), pcm_cif["estimate"].to_numpy()))
         for t in times]
    )

    # Naive model: same marginal CIF for every subject
    probs = np.tile(marginal, (mgus2.height, 1))
    bs = gw.brier_score_incidence(
        first, incidence_prob=probs, times=times, cause=1, data=mgus2
    )
    bs
    ```
    """
    bound = bind_fit_inputs(
        surv,
        data=data,
        labels={"incidence_prob": incidence_prob},
        estimator="brier_score_incidence()",
    )
    surv = bound.surv
    _check_metric_response(surv, "brier_score_incidence()", competing=True)
    incidence_prob = bound.labels["incidence_prob"]

    query = np.atleast_1d(np.asarray(times, dtype=float))
    probs = np.asarray(incidence_prob, dtype=float)
    if probs.shape != (surv.n, query.shape[0]):
        raise ValueError(
            f"incidence_prob must have shape (n_obs, len(times)) = "
            f"({surv.n}, {query.shape[0]}), got {probs.shape}."
        )

    cause_int = int(cause)
    unique_causes = np.unique(surv.status[surv.status > 0])
    if cause_int not in unique_causes:
        raise ValueError(
            f"cause={cause_int} not found in the event codes. "
            f"Observed causes: {unique_causes.tolist()}."
        )

    exit_ = surv.stop
    status = surv.status
    any_event = status > 0

    drop_times, drop_surv = _censoring_survival_multistate(surv)

    def g_left(t: Array) -> Array:
        if drop_times.shape[0] == 0:
            return np.ones_like(np.atleast_1d(t), dtype=float)
        idx = np.searchsorted(drop_times, t, side="left") - 1
        return np.where(idx >= 0, drop_surv[idx.clip(min=0)], 1.0)

    g_at_exit = g_left(exit_)
    out = np.empty(query.shape[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        for j, t in enumerate(query):
            f_hat = probs[:, j]
            # Binary target: 1 if cause k occurred before t, 0 otherwise
            y_binary = ((status == cause_int) & (exit_ <= t)).astype(float)

            # IPCW weights
            # - Any observed event before t: weight by 1/G(T_i)
            # - Still at risk after t: weight by 1/G(t)
            # - Censored before t: weight = 0
            event_before_t = any_event & (exit_ <= t)
            at_risk_after_t = exit_ > t
            g_t = float(g_left(np.array([t]))[0])
            weights = np.where(
                event_before_t,
                np.where(g_at_exit > 0, 1.0 / g_at_exit, 0.0),
                np.where(at_risk_after_t, 1.0 / g_t if g_t > 0 else 0.0, 0.0),
            )

            squared_error = (y_binary - f_hat) ** 2
            out[j] = float((weights * squared_error).mean())
    return out


def integrated_brier_score_incidence(
    surv: Surv | Outcome | str,
    incidence_prob: Any,
    times: Any,
    *,
    data: Any = None,
    cause: int,
) -> float:
    r"""Integrated (time-averaged) Brier score for a cause-specific cumulative incidence.

    Summarizes cause-specific Brier scores computed at multiple time horizons into a single
    metric via trapezoidal integration. This provides an overall calibration measure for
    a competing-risks model's predictions for a specific cause.

    **Use this to**: Reduce multiple cause-specific Brier scores (one per time point) to a
    single number for model comparison. Especially useful when comparing Fine-Gray models
    for the same cause with different covariate sets.

    **Interpretation**: Same scale as `brier_score_incidence()` (0 = perfect, 1 = worst).

    Parameters
    ----------
    surv
        A multi-state right-censored `Surv` response (from `gw.Surv()` with a categorical event).
        An `Outcome` or a formula response such as `'Surv(time, factor(status))'` is also accepted,
        with its columns read from `data`.
    incidence_prob
        Predicted cumulative incidence probabilities for the cause of interest, shape
        `(n_subjects, n_times)`.
    times
        Evaluation times (at least 2). The integrated Brier score is computed as the area
        under the Brier-score curve from `times[0]` to `times[-1]`, normalized by the
        time span.
    cause
        The cause of interest (integer event code from the `Surv` response).
    data
        A data frame (pandas, Polars, PyArrow, DuckDB, a lazy frame, ...) holding the columns named
        by the response and `incidence_prob`. When `surv`{.gd-no-link} is an `Outcome` or a formula,
        rows with a missing value in any column used are dropped first, along with the matching rows
        of any arrays passed alongside.

    Returns
    -------
    float
        Integrated Brier score (time-averaged). Lower is better.

    Examples
    --------
    Summarize CIF calibration for progression (cause 1) into a single score using the
    `mgus2` dataset:

    ```{python}
    import greenwood as gw
    import numpy as np

    # The first of progression (PCM) or death, each with its own time and status columns
    mgus2 = gw.load_dataset("mgus2", backend="polars")
    first = gw.Outcome.first_event(
        endpoints={"pcm": ("ptime", "pstat"), "death": ("futime", "death")}
    )

    # Marginal CIF from Aalen-Johansen as a naive baseline
    aj = gw.AalenJohansen().fit(first, data=mgus2)
    cif_df = aj.to_frame(format="polars")
    pcm_cif = cif_df.filter(cif_df["cause"] == "pcm")

    # Evaluate over a fine time grid
    times = np.linspace(30, 360, 12)
    marginal = np.array(
        [float(np.interp(t, pcm_cif["time"].to_numpy(), pcm_cif["estimate"].to_numpy()))
         for t in times]
    )
    probs = np.tile(marginal, (mgus2.height, 1))
    ibs = gw.integrated_brier_score_incidence(
        first, incidence_prob=probs, times=times, cause=1, data=mgus2
    )
    ibs
    ```
    """
    bound = bind_fit_inputs(
        surv,
        data=data,
        labels={"incidence_prob": incidence_prob},
        estimator="integrated_brier_score_incidence()",
    )
    surv = bound.surv
    _check_metric_response(surv, "integrated_brier_score_incidence()", competing=True)
    incidence_prob = bound.labels["incidence_prob"]

    query = np.atleast_1d(np.asarray(times, dtype=float))
    if query.shape[0] < 2:
        raise ValueError("integrated_brier_score_incidence needs at least two times.")
    scores = brier_score_incidence(surv, incidence_prob, query, cause=cause)
    area = float(np.sum(np.diff(query) * (scores[:-1] + scores[1:]) / 2.0))
    return area / float(query[-1] - query[0])


def concordance_index_incidence(
    surv: Surv | Outcome | str,
    incidence_prob: Any,
    *,
    data: Any = None,
    cause: int,
    tau: float | None = None,
) -> float:
    r"""IPCW concordance index for cause-specific cumulative incidence.

    Measures how well predicted cumulative incidence probabilities for a specific cause discriminate
    between subjects who experience that cause and those who do not. This extends the IPCW
    concordance to competing risks by considering two types of comparable pairs: standard pairs
    (event-of-interest vs. still-at-risk) and competing-event pairs (event-of-interest vs. competing
    event).

    **Interpretation**:

    - 0.5: Random discrimination (predicted CIF carries no information about cause ordering).
    - > 0.5: Better-than-random. Subjects who experience the cause tend to have higher
      predicted CIF.
    - 1.0: Perfect discrimination.

    Parameters
    ----------
    surv
        A multi-state right-censored `Surv` response (from `gw.Surv()` with a categorical event).
        An `Outcome` or a formula response such as `'Surv(time, factor(status))'` is also accepted,
        with its columns read from `data`.
    incidence_prob
        Predicted cumulative incidence probability for the cause of interest at the evaluation time
        `tau`, one value per subject. Higher values should indicate a higher predicted probability
        of experiencing the cause. Accepts a 1-D array, Pandas/Polars Series, or Python sequence.
    cause
        The cause of interest, as an integer event code from the `Surv` response.
    tau
        Truncation time. Only subjects with events before `tau` contribute as cases. Defaults to the
        largest observed time for the cause of interest.
    data
        A data frame (pandas, Polars, PyArrow, DuckDB, a lazy frame, ...) holding the columns named
        by the response and `incidence_prob`. When `surv`{.gd-no-link} is an `Outcome` or a formula,
        rows with a missing value in any column used are dropped first, along with the matching rows
        of any arrays passed alongside.

    Returns
    -------
    float
        Concordance index between 0 and 1.

    Details
    -------
    Two types of comparable pairs contribute to the concordance:

    - **Type A** (standard survival pairs): Subject $i$ experienced cause $k$ at $T_i$, and subject
      $j$ is still at risk at $T_i$ ($T_j > T_i$). Weighted by $1 / \hat{G}(T_i)^2$.
    - **Type B** (competing-event pairs): Subject $i$ experienced cause $k$ at $T_i$, and subject
      $j$ experienced a competing event at $T_j \le T_i$. Weighted by
      $1 / (\hat{G}(T_i) \cdot \hat{G}(T_j))$.

    A pair is concordant if the subject with the cause of interest has a higher predicted CIF than
    the comparator. IPCW weights correct for censoring bias by reweighting pairs according to the
    inverse censoring probability.

    Examples
    --------
    Name the competing endpoints in the `mgus2` dataset and evaluate the concordance of a
    marginal Aalen-Johansen CIF as a naive baseline:

    ```{python}
    import greenwood as gw
    import numpy as np

    # The first of progression (PCM) or death, each with its own time and status columns
    mgus2 = gw.load_dataset("mgus2", backend="polars")
    first = gw.Outcome.first_event(
        endpoints={"pcm": ("ptime", "pstat"), "death": ("futime", "death")}
    )

    # Fit Aalen-Johansen for the marginal CIF
    aj = gw.AalenJohansen().fit(first, data=mgus2)
    cif_df = aj.to_frame(format="polars")
    pcm_cif = cif_df.filter(cif_df["cause"] == "pcm")

    # Marginal CIF at tau=240 months as a naive predictor (same value for everyone)
    tau = 240.0
    marginal_at_tau = float(
        np.interp(tau, pcm_cif["time"].to_numpy(), pcm_cif["estimate"].to_numpy())
    )
    pred = np.full(mgus2.height, marginal_at_tau)

    c = gw.concordance_index_incidence(
        first, incidence_prob=pred, cause=1, tau=tau, data=mgus2
    )
    c
    ```
    """
    bound = bind_fit_inputs(
        surv,
        data=data,
        labels={"incidence_prob": incidence_prob},
        estimator="concordance_index_incidence()",
    )
    surv = bound.surv
    _check_metric_response(surv, "concordance_index_incidence()", competing=True)
    incidence_prob = bound.labels["incidence_prob"]

    from ._ingest import to_1d_array as _to_1d_array

    scores = _to_1d_array(incidence_prob)
    T = surv.stop
    status = surv.status
    n = surv.n
    if scores.shape[0] != n:
        raise ValueError("`incidence_prob` must have the same length as the response.")

    cause_int = int(cause)
    unique_causes = np.unique(status[status > 0])
    if cause_int not in unique_causes:
        raise ValueError(
            f"cause={cause_int} not found in the event codes. "
            f"Observed causes: {unique_causes.tolist()}."
        )

    if tau is None:
        event_k_times = T[status == cause_int]
        if event_k_times.shape[0] == 0:
            raise ValueError(f"No events of cause {cause_int} in the data.")
        tau = float(event_k_times.max())

    g_times, g_surv = _censoring_survival_multistate(surv)

    def _g_left(t_arr: Array) -> Array:
        if g_times.shape[0] == 0:
            return np.ones(len(t_arr))
        idx = np.searchsorted(g_times, t_arr, side="left") - 1
        return np.where(idx >= 0, g_surv[idx.clip(min=0)], 1.0)

    case_mask = (status == cause_int) & (tau >= T)
    if not case_mask.any():
        raise ValueError(f"No events of cause {cause_int} before tau={tau}.")

    competing = (status > 0) & (status != cause_int)
    return _uno_concordance(T, scores, np.nonzero(case_mask)[0], _g_left(T), competing)[0]


def calibration_incidence(
    surv: Surv | Outcome | str,
    incidence_prob: Any,
    times: Any,
    *,
    data: Any = None,
    cause: int,
) -> Array:
    r"""Aalen-Johansen calibration error for cause-specific cumulative incidence predictions.

    At each evaluation time, compares the mean predicted CIF across all subjects against the
    marginal Aalen-Johansen CIF estimate (the observed reference). Returns the absolute calibration
    error at each time. A well-calibrated model has errors close to zero.

    This implements a marginal calibration check: for a given cause, the average predicted CIF
    should match the nonparametric Aalen-Johansen estimate at every time point.

    **Interpretation**:

    - 0.0: Perfect marginal calibration (mean predictions match the AJ reference exactly).
    - Positive values indicate miscalibration. Large errors at early times suggest the model over-
      or under-predicts the initial incidence. Large errors at late times suggest drift in the tail.

    Parameters
    ----------
    surv
        A multi-state `Surv` response (from `gw.Surv()` with a categorical event). An `Outcome` or
        a formula response such as `'Surv(time, status == 2)'` is also accepted, with its columns
        read from `data`.
    incidence_prob
        Predicted cumulative incidence probabilities for the cause of interest, shape
        `(n_subjects, n_times)`. Each entry is a predicted probability that cause `cause` has
        occurred by the corresponding time.
    times
        Evaluation times where calibration is assessed. 1-D array-like. Must have length equal to
        the second dimension of `incidence_prob`.
    cause
        The cause of interest, as an integer event code from the `Surv` response.
    data
        A data frame (pandas, Polars, PyArrow, DuckDB, a lazy frame, ...) holding the columns named
        by the response and `incidence_prob`. When `surv`{.gd-no-link} is an `Outcome` or a formula,
        rows with a missing value in any column used are dropped first, along with the matching rows
        of any arrays passed alongside.

    Returns
    -------
    ndarray
        Absolute calibration error at each time, shape `(len(times),)`. Lower is better.

    Details
    -------
    The calibration error at time $t$ for cause $k$ is:

    $$
    \mathrm{CalErr}_k(t) = \left|\bar{\hat{F}}_k(t) - \hat{F}_k^{\mathrm{AJ}}(t)\right|
    $$

    where $\bar{\hat{F}}_k(t) = \frac{1}{n}\sum_{i=1}^n \hat{F}_k(t \mid \mathbf{x}_i)$ is the mean
    predicted CIF and $\hat{F}_k^{\mathrm{AJ}}(t)$ is the marginal Aalen-Johansen CIF. The AJ
    estimator is fit internally from the supplied `surv`{.gd-no-link} response, and is read at
    each $t$ as a right-continuous step function (its value at the last event time at or before
    $t$, and 0 before the first).

    Examples
    --------
    Name the competing endpoints in the `mgus2` dataset and check calibration of a marginal
    baseline model (which should be perfectly calibrated by construction):

    ```{python}
    import greenwood as gw
    import numpy as np

    # The first of progression (PCM) or death, each with its own time and status columns
    mgus2 = gw.load_dataset("mgus2", backend="polars")
    first = gw.Outcome.first_event(
        endpoints={"pcm": ("ptime", "pstat"), "death": ("futime", "death")}
    )

    # Fit Aalen-Johansen for the marginal CIF
    aj = gw.AalenJohansen().fit(first, data=mgus2)
    cif_df = aj.to_frame(format="polars")
    pcm_cif = cif_df.filter(cif_df["cause"] == "pcm")

    # Naive model: the same marginal CIF for every subject, read as a step function
    times = np.array([60, 120, 240])
    step = np.searchsorted(pcm_cif["time"].to_numpy(), times, side="right") - 1
    marginal = pcm_cif["estimate"].to_numpy()[step]
    probs = np.tile(marginal, (mgus2.height, 1))

    # Calibration error should be near zero for the marginal model
    cal_err = gw.calibration_incidence(
        first, incidence_prob=probs, times=times, cause=1, data=mgus2
    )
    cal_err
    ```
    """
    bound = bind_fit_inputs(
        surv,
        data=data,
        labels={"incidence_prob": incidence_prob},
        estimator="calibration_incidence()",
    )
    surv = bound.surv
    incidence_prob = bound.labels["incidence_prob"]

    query = np.atleast_1d(np.asarray(times, dtype=float))
    probs = np.asarray(incidence_prob, dtype=float)
    if probs.shape != (surv.n, query.shape[0]):
        raise ValueError(
            f"incidence_prob must have shape (n_obs, len(times)) = "
            f"({surv.n}, {query.shape[0]}), got {probs.shape}."
        )

    cause_int = int(cause)
    unique_causes = np.unique(surv.status[surv.status > 0])
    if cause_int not in unique_causes:
        raise ValueError(
            f"cause={cause_int} not found in the event codes. "
            f"Observed causes: {unique_causes.tolist()}."
        )

    from ._competing import AalenJohansen

    aj = AalenJohansen().fit(surv)
    block = next(iter(aj._blocks.values()))
    cause_data = block[cause_int]
    aj_time = cause_data["time"]
    aj_estimate = cause_data["estimate"]

    # The Aalen-Johansen curve is a right-continuous step function, 0 before the first time.
    idx = np.searchsorted(aj_time, query, side="right") - 1
    aj_ref = np.where(idx >= 0, aj_estimate[np.clip(idx, 0, None)], 0.0)
    return np.abs(probs.mean(axis=0) - aj_ref)


def accuracy_in_time(
    surv: Surv | Outcome | str,
    incidence_probs: Any,
    times: Any,
    *,
    data: Any = None,
) -> Array:
    r"""Time-dependent classification accuracy for competing-risks predictions.

    At each evaluation time, predicts each subject's most likely outcome (survival or one of the
    competing events) by taking the argmax of predicted cumulative incidence functions, then
    compares against the observed outcome. Subjects censored before the evaluation time are
    excluded.

    This metric answers: "At a given time horizon, does the model correctly identify which event a
    subject will experience?" It complements the concordance index, which measures relative ranking
    rather than absolute classification.

    **Interpretation**:

    - 1.0: Every uncensored subject's most likely predicted event matches the observed event.
    - Higher is better.
    - Early times tend to have high accuracy because most subjects have survived and the model
      predicts survival. The metric becomes more informative at later times, when the model must
      discriminate between competing events.

    Parameters
    ----------
    surv
        A multi-state right-censored `Surv` response (from `Surv()` with a categorical event).
        An `Outcome` or a formula response such as `'Surv(time, factor(status))'` is also accepted,
        with its columns read from `data`.
    incidence_probs
        Predicted cumulative incidence probabilities, shape
        `(n_subjects, n_causes, n_times)`. Axis 1 indexes causes in the same order as the states in
        the `Surv` response (cause 1 first, cause 2 second, etc.), including declared states with
        no observed events in the evaluation data. The survival probability (no
        event) is computed internally as `1 - sum(CIFs)` and used as class 0 in the argmax.
    times
        Evaluation times. 1-D array-like. Must have length equal to the third dimension of
        `incidence_probs=`.
    data
        A data frame (pandas, Polars, PyArrow, DuckDB, a lazy frame, ...) holding the columns named
        by the response and `incidence_probs`. When `surv` is an `Outcome` or a formula, rows with a
        missing value in any column used are dropped first, along with the matching rows of any
        arrays passed alongside.

    Returns
    -------
    ndarray
        Classification accuracy at each time, shape `(len(times),)`. Values are in [0, 1].

    Details
    -------
    At each time horizon $\zeta$:

    1. Subjects censored before $\zeta$ (status = 0 and $T_i \le \zeta$) are excluded.
    2. The predicted class is $\hat{y}_i = \arg\max_{k \in \{0,\dots,K\}}
       \hat{F}_k(\zeta \mid \mathbf{x}_i)$, where $\hat{F}_0 = \hat{S}$ is the predicted survival
       probability.
    3. The observed class is $y_{i,\zeta} = \delta_i \cdot \mathbb{1}(T_i \le \zeta)$, which is 0
       (survived) if the subject has not yet experienced any event by $\zeta$, and $\delta_i$ if an
       event occurred.
    4. Accuracy is the proportion of uncensored subjects whose predicted class matches the observed
       class.

    Examples
    --------
    Name the competing endpoints in the `mgus2` dataset and evaluate the accuracy of a
    marginal Aalen-Johansen model:

    ```{python}
    import greenwood as gw
    import numpy as np

    # The first of progression (PCM) or death, each with its own time and status columns
    mgus2 = gw.load_dataset("mgus2", backend="polars")
    first = gw.Outcome.first_event(
        endpoints={"pcm": ("ptime", "pstat"), "death": ("futime", "death")}
    )

    # Fit Aalen-Johansen for marginal CIFs
    aj = gw.AalenJohansen().fit(first, data=mgus2)
    cif_df = aj.to_frame(format="polars")
    pcm_cif = cif_df.filter(cif_df["cause"] == "pcm")
    death_cif = cif_df.filter(cif_df["cause"] == "death")

    # Build (n_subjects, n_causes, n_times) prediction array
    times = np.array([60, 120, 240])
    pcm_vals = np.array(
        [float(np.interp(t, pcm_cif["time"].to_numpy(), pcm_cif["estimate"].to_numpy()))
         for t in times]
    )
    death_vals = np.array(
        [float(np.interp(t, death_cif["time"].to_numpy(), death_cif["estimate"].to_numpy()))
         for t in times]
    )
    probs = np.stack(
        [np.tile(pcm_vals, (mgus2.height, 1)), np.tile(death_vals, (mgus2.height, 1))], axis=1
    )

    acc = gw.accuracy_in_time(first, incidence_probs=probs, times=times, data=mgus2)
    acc
    ```
    """
    bound = bind_fit_inputs(
        surv,
        data=data,
        labels={"incidence_probs": incidence_probs},
        estimator="accuracy_in_time()",
    )
    surv = bound.surv
    _check_metric_response(surv, "accuracy_in_time()", competing=True)
    incidence_probs = bound.labels["incidence_probs"]

    query = np.atleast_1d(np.asarray(times, dtype=float))
    preds = np.asarray(incidence_probs, dtype=float)

    if preds.ndim != 3:
        raise ValueError(
            f"incidence_probs must be a 3-D array with shape "
            f"(n_subjects, n_causes, n_times), got shape {preds.shape}."
        )

    # Subsetting preserves state codes, even when some causes have no observed events.
    n_causes_expected = (
        len(surv.states)
        if surv.states is not None
        else len(np.unique(surv.status[surv.status > 0]))
    )
    if preds.shape[0] != surv.n:
        raise ValueError(
            f"incidence_probs must have {surv.n} subjects (axis 0), got {preds.shape[0]}."
        )
    if preds.shape[1] != n_causes_expected:
        raise ValueError(
            f"incidence_probs must have {n_causes_expected} causes (axis 1), got {preds.shape[1]}."
        )
    if preds.shape[2] != query.shape[0]:
        raise ValueError(
            f"incidence_probs must have {query.shape[0]} times (axis 2), got {preds.shape[2]}."
        )

    T = surv.stop
    status = surv.status

    out = np.empty(query.shape[0])
    for j, t in enumerate(query):
        # Exclude subjects censored before t
        censored_before_t = (status == 0) & (t >= T)
        mask = ~censored_before_t

        if not mask.any():
            out[j] = np.nan
            continue

        # Predicted class: argmax over [survival, cause_1, ..., cause_K]
        surv_prob = 1.0 - preds[mask, :, j].sum(axis=1, keepdims=True)
        all_probs = np.concatenate([surv_prob, preds[mask, :, j]], axis=1)
        y_pred_class = all_probs.argmax(axis=1)

        # Observed class: 0 if survived past t, else the cause code
        y_true_class = np.where(T[mask] <= t, status[mask], 0)

        out[j] = float((y_pred_class == y_true_class).mean())
    return out


# ---------------------------------------------------------------------------
# Concordance CIs and comparison
# ---------------------------------------------------------------------------


class ConcordanceResult:
    """Result of a concordance index with confidence interval.

    Attributes
    ----------
    estimate : float
        Point estimate of the concordance index.
    se : float
        Standard error (on the original scale).
    ci_low : float
        Lower confidence limit.
    ci_high : float
        Upper confidence limit.
    conf_level : float
        Confidence level used.
    n : int
        Number of subjects.
    """

    __slots__ = ("estimate", "se", "ci_low", "ci_high", "conf_level", "n")

    def __init__(
        self,
        estimate: float,
        se: float,
        ci_low: float,
        ci_high: float,
        conf_level: float,
        n: int,
    ) -> None:
        self.estimate = estimate
        self.se = se
        self.ci_low = ci_low
        self.ci_high = ci_high
        self.conf_level = conf_level
        self.n = n

    def __repr__(self) -> str:
        return (
            f"ConcordanceResult(estimate={self.estimate:.4f}, "
            f"se={self.se:.4f}, "
            f"CI=[{self.ci_low:.4f}, {self.ci_high:.4f}], "
            f"conf_level={self.conf_level})"
        )

    def to_frame(self, *, format: str | None = None) -> Any:
        """Export as a single-row DataFrame."""
        from ._backends import to_dataframe

        return to_dataframe(
            {
                "estimate": [self.estimate],
                "se": [self.se],
                "conf_low": [self.ci_low],
                "conf_high": [self.ci_high],
                "n": [self.n],
            },
            format=format,
        )


class ConcordanceCompareResult:
    """Result of comparing two concordance indices.

    Attributes
    ----------
    delta : float
        Difference in concordance (model_a - model_b).
    se : float
        Standard error of the difference.
    ci_low : float
        Lower confidence limit for the difference.
    ci_high : float
        Upper confidence limit for the difference.
    z : float
        Wald z-statistic.
    pvalue : float
        Two-sided p-value for H0: delta = 0.
    conf_level : float
        Confidence level used.
    """

    __slots__ = ("delta", "se", "ci_low", "ci_high", "z", "pvalue", "conf_level")

    def __init__(
        self,
        delta: float,
        se: float,
        ci_low: float,
        ci_high: float,
        z: float,
        pvalue: float,
        conf_level: float,
    ) -> None:
        self.delta = delta
        self.se = se
        self.ci_low = ci_low
        self.ci_high = ci_high
        self.z = z
        self.pvalue = pvalue
        self.conf_level = conf_level

    def __repr__(self) -> str:
        return (
            f"ConcordanceCompareResult(delta={self.delta:.4f}, "
            f"se={self.se:.4f}, "
            f"CI=[{self.ci_low:.4f}, {self.ci_high:.4f}], "
            f"z={self.z:.3f}, p={self.pvalue:.4f})"
        )

    def to_frame(self, *, format: str | None = None) -> Any:
        """Export as a single-row DataFrame."""
        from ._backends import to_dataframe

        return to_dataframe(
            {
                "delta": [self.delta],
                "se": [self.se],
                "conf_low": [self.ci_low],
                "conf_high": [self.ci_high],
                "z": [self.z],
                "pvalue": [self.pvalue],
            },
            format=format,
        )


def _ipcw_concordance_influence(
    surv: Any, scores: Array, *, tau: float | None = None
) -> tuple[float, Array]:
    """Compute IPCW concordance and per-subject influence function values.

    Returns `(c_hat, phi)`, where `phi[k]` is the derivative of `c_hat` in subject `k`'s case
    weight (the infinitesimal jackknife, with the censoring weights held fixed). Then
    `Var(c_hat) ≈ sum(phi**2)`.
    """
    T = surv.stop
    evt = surv.event.astype(bool)
    n = surv.n

    if tau is None:
        event_times = T[evt]
        if event_times.shape[0] == 0:
            raise ValueError("No events in the data.")
        tau = float(event_times.max())

    g_times, g_surv = _censoring_survival(surv)

    def _g_left(t_arr: Array) -> Array:
        if g_times.shape[0] == 0:
            return np.ones(len(t_arr))
        idx = np.searchsorted(g_times, t_arr, side="left") - 1
        return np.where(idx >= 0, g_surv[idx.clip(min=0)], 1.0)

    case_mask = evt & (tau >= T)
    if not case_mask.any():
        raise ValueError(f"No events before tau={tau}.")

    no_competing = np.zeros(n, dtype=bool)
    return _uno_concordance(
        T, scores, np.nonzero(case_mask)[0], _g_left(T), no_competing, influence=True
    )


def _ipcw_concordance_influence_incidence(
    surv: Any, scores: Array, *, cause: int, tau: float | None = None
) -> tuple[float, Array]:
    """IPCW concordance for cumulative incidence with per-subject influence values.

    Handles both Type A (still-at-risk) and Type B (competing-event) pairs.
    """
    T = surv.stop
    status = surv.status
    cause_int = int(cause)

    if tau is None:
        event_k_times = T[status == cause_int]
        if event_k_times.shape[0] == 0:
            raise ValueError(f"No events of cause {cause_int} in the data.")
        tau = float(event_k_times.max())

    g_times, g_surv = _censoring_survival_multistate(surv)

    def _g_left(t_arr: Array) -> Array:
        if g_times.shape[0] == 0:
            return np.ones(len(t_arr))
        idx = np.searchsorted(g_times, t_arr, side="left") - 1
        return np.where(idx >= 0, g_surv[idx.clip(min=0)], 1.0)

    case_mask = (status == cause_int) & (tau >= T)
    if not case_mask.any():
        raise ValueError(f"No events of cause {cause_int} before tau={tau}.")

    competing = (status > 0) & (status != cause_int)
    return _uno_concordance(
        T, scores, np.nonzero(case_mask)[0], _g_left(T), competing, influence=True
    )


def concordance_index_ci(
    surv: Surv | Outcome | str,
    risk: Any,
    *,
    data: Any = None,
    cause: int | None = None,
    tau: float | None = None,
    conf_level: float = 0.95,
    transform: str = "logit",
) -> ConcordanceResult:
    r"""IPCW concordance index with a confidence interval.

    Computes the Uno-style IPCW concordance and derives the standard error from the infinitesimal
    jackknife: each subject's influence is the derivative of the estimate in that subject's case
    weight, with the censoring weights held fixed. The confidence interval is constructed on the
    logit (default), log, or identity scale and back-transformed.

    Parameters
    ----------
    surv
        A `Surv` response. If `cause` is given, must be multi-state right-censored (`Surv()` with
        a categorical event). Otherwise it must be right-censored (`Surv(time=..., event=...)`).
        An `Outcome` or a formula response such as `'Surv(time, status == 2)'` is also accepted,
        with its columns read from `data`.
    risk
        Risk score or predicted cumulative incidence, one per subject.
    cause
        Integer cause code for the competing-risks concordance. `None` (default) uses the standard
        right-censored concordance.
    tau
        Truncation time. Defaults to the largest observed (cause-specific) event time.
    conf_level
        Confidence level for the interval (default 0.95).
    transform
        Scale for the CI: `"logit"` (default, recommended), `"log"`, or `"identity"`.
    data
        A data frame (pandas, Polars, PyArrow, DuckDB, a lazy frame, ...) holding the columns named
        by the response and `risk`. When `surv`{.gd-no-link} is an `Outcome` or a formula, rows with
        a missing value in any column used are dropped first, along with the matching rows of any
        arrays passed alongside.

    Returns
    -------
    ConcordanceResult
        Point estimate, standard error, and confidence limits.

    Examples
    --------
    ```{python}
    import greenwood as gw

    lung = gw.load_dataset("lung", backend="polars")
    death = gw.Outcome.surv(time="time", event="status")
    cox = gw.CoxPH().fit(death, covariates=["age", "sex"], data=lung)
    lp = cox.predict(type="lp")

    gw.concordance_index_ci(death, risk=lp, data=lung)
    ```
    """
    bound = bind_fit_inputs(
        surv,
        data=data,
        labels={"risk": risk},
        estimator="concordance_index_ci()",
    )
    surv = bound.surv
    _check_metric_response(surv, "concordance_index_ci()", competing=cause is not None)
    risk = bound.labels["risk"]

    from scipy.stats import norm as sp_norm

    from ._ingest import to_1d_array as _to_1d_array

    scores = _to_1d_array(risk)
    if scores.shape[0] != surv.n:
        raise ValueError("`risk` must have the same length as the response.")
    if transform not in ("logit", "log", "identity"):
        raise ValueError(f"transform must be 'logit', 'log', or 'identity', got {transform!r}.")

    if cause is not None:
        c_hat, phi = _ipcw_concordance_influence_incidence(surv, scores, cause=cause, tau=tau)
    else:
        c_hat, phi = _ipcw_concordance_influence(surv, scores, tau=tau)

    n = surv.n
    se = float(np.sqrt(np.sum(phi**2)))
    z_val = sp_norm.ppf((1 + conf_level) / 2)
    # A NumPy float, so the limits for an estimate of 0 or 1 are NaN rather than an error.
    c_np = np.float64(c_hat)

    if transform == "logit":
        with np.errstate(divide="ignore", invalid="ignore"):
            logit_c = np.log(c_np / (1 - c_np))
            se_logit = se / (c_np * (1 - c_np))
        ci_lo = 1.0 / (1.0 + np.exp(-(logit_c - z_val * se_logit)))
        ci_hi = 1.0 / (1.0 + np.exp(-(logit_c + z_val * se_logit)))
    elif transform == "log":
        with np.errstate(divide="ignore", invalid="ignore"):
            se_log = se / c_np
        ci_lo = c_np * np.exp(-z_val * se_log)
        ci_hi = c_np * np.exp(z_val * se_log)
    else:
        ci_lo = c_hat - z_val * se
        ci_hi = c_hat + z_val * se

    ci_lo = float(np.clip(ci_lo, 0.0, 1.0))
    ci_hi = float(np.clip(ci_hi, 0.0, 1.0))

    return ConcordanceResult(
        estimate=c_hat,
        se=se,
        ci_low=ci_lo,
        ci_high=ci_hi,
        conf_level=conf_level,
        n=n,
    )


def concordance_index_compare(
    surv: Surv | Outcome | str,
    risk_a: Any,
    risk_b: Any,
    *,
    data: Any = None,
    cause: int | None = None,
    tau: float | None = None,
    conf_level: float = 0.95,
) -> ConcordanceCompareResult:
    r"""Compare two concordance indices via the paired influence-function delta method.

    Tests whether two risk scores (from different models) have different concordance indices on the
    same data. The standard error of the difference is derived from the joint influence function,
    which properly accounts for the correlation between the two estimates (they share the same
    subjects).

    Parameters
    ----------
    surv
        A right-censored `Surv` response (single-event or multi-state if `cause` is given).
        An `Outcome` or a formula response such as `'Surv(time, status == 2)'` is also accepted,
        with its columns read from `data`.
    risk_a
        Risk scores from the first model.
    risk_b
        Risk scores from the second model.
    cause
        Integer cause code for competing-risks concordance. `None` for standard.
    tau
        Truncation time.
    conf_level
        Confidence level.
    data
        A data frame (pandas, Polars, PyArrow, DuckDB, a lazy frame, ...) holding the columns named
        by the response, `risk_a`, and `risk_b`. When `surv`{.gd-no-link} is an `Outcome` or a
        formula, rows with a missing value in any column used are dropped first, along with the
        matching rows of any arrays passed alongside.

    Returns
    -------
    ConcordanceCompareResult
        Difference, standard error, CI, z-statistic, and p-value.

    Examples
    --------
    ```{python}
    import greenwood as gw

    lung = gw.load_dataset("lung", backend="polars")
    death = gw.Outcome.surv(time="time", event="status")
    cox1 = gw.CoxPH().fit(death, covariates=["age"], data=lung)
    cox2 = gw.CoxPH().fit(death, covariates=["age", "sex"], data=lung)
    lp1 = cox1.predict(type="lp")
    lp2 = cox2.predict(type="lp")

    gw.concordance_index_compare(death, risk_a=lp1, risk_b=lp2, data=lung)
    ```
    """
    bound = bind_fit_inputs(
        surv,
        data=data,
        labels={"risk_a": risk_a, "risk_b": risk_b},
        estimator="concordance_index_compare()",
    )
    surv = bound.surv
    _check_metric_response(surv, "concordance_index_compare()", competing=cause is not None)
    risk_a = bound.labels["risk_a"]
    risk_b = bound.labels["risk_b"]

    from scipy.stats import norm as sp_norm

    from ._ingest import to_1d_array as _to_1d_array

    scores_a = _to_1d_array(risk_a)
    scores_b = _to_1d_array(risk_b)
    if scores_a.shape[0] != surv.n or scores_b.shape[0] != surv.n:
        raise ValueError("Both risk scores must have the same length as the response.")

    if cause is not None:
        c_a, phi_a = _ipcw_concordance_influence_incidence(surv, scores_a, cause=cause, tau=tau)
        c_b, phi_b = _ipcw_concordance_influence_incidence(surv, scores_b, cause=cause, tau=tau)
    else:
        c_a, phi_a = _ipcw_concordance_influence(surv, scores_a, tau=tau)
        c_b, phi_b = _ipcw_concordance_influence(surv, scores_b, tau=tau)

    delta = c_a - c_b
    phi_diff = phi_a - phi_b
    se_diff = float(np.sqrt(np.sum(phi_diff**2)))

    z_val = sp_norm.ppf((1 + conf_level) / 2)
    ci_lo = delta - z_val * se_diff
    ci_hi = delta + z_val * se_diff

    if se_diff > 0:
        z_stat = delta / se_diff
        pvalue = float(2 * sp_norm.sf(abs(z_stat)))
    else:
        z_stat = 0.0
        pvalue = 1.0

    return ConcordanceCompareResult(
        delta=float(delta),
        se=se_diff,
        ci_low=float(ci_lo),
        ci_high=float(ci_hi),
        z=float(z_stat),
        pvalue=float(pvalue),
        conf_level=conf_level,
    )


# ---------------------------------------------------------------------------
# Explained variation
# ---------------------------------------------------------------------------


def d_statistic(
    surv: Surv | Outcome | str,
    risk: Any,
    *,
    data: Any = None,
    conf_level: float = 0.95,
    format: str | None = None,
) -> Any:
    r"""Royston and Sauerbrei's D statistic and explained variation.

    D measures how well a risk score separates subjects with good and poor survival. The scores
    are replaced by their normal scores, Blom's approximation
    $\Phi^{-1}((r_i - 3/8) / (n + 1/4))$ for the rank $r_i$ (averaged over tied scores), and
    divided by $\kappa = \sqrt{8 / \pi}$. D is the coefficient of these scaled scores as the only
    covariate of a Cox model (with Efron's handling of ties). If the score is normally
    distributed, D is the log hazard ratio between the two groups split at the median score.
    Larger is better, and 0 is no separation. A negative D means higher scores go with later
    events.

    D depends on the scores only through their ranks, so it can be computed on new data from any
    model's predictions, such as a Cox model's linear predictor for a test set.

    D gives a measure of explained variation on the scale of the log hazard,

    $$
    R^2_D = \frac{D^2 / \kappa^2}{\sigma^2 + D^2 / \kappa^2},
    $$

    where $\sigma^2 = \pi^2 / 6$ is the variance of the extreme-value distribution behind a
    proportional hazards model. It's between 0 and 1.

    Parameters
    ----------
    surv
        A right-censored `Surv` response. An `Outcome` or a formula response such as
        `'Surv(time, status == 2)'` is also accepted, with its columns read from `data`.
    risk
        A risk score for each subject, such as a Cox model's linear predictor. Higher scores mean
        earlier events.
    data
        A data frame (pandas, Polars, PyArrow, DuckDB, a lazy frame, ...) holding the columns named
        by the response and `risk`. When `surv`{.gd-no-link} is an `Outcome` or a formula, rows with
        a missing value in any column used are dropped first, along with the matching rows of any
        arrays passed alongside.
    conf_level
        The confidence level for the interval around D (default 0.95).
    format
        The output DataFrame backend: `"pandas"`, `"polars"`, or `"pyarrow"`. `None` picks the
        first one installed.

    Returns
    -------
    DataFrame
        One row with `estimate` (D), `std_error`, `conf_low`, `conf_high`, `r_squared` ($R^2_D$),
        `n` (the number of subjects), and `n_event`.

    Details
    -------
    The standard error and the confidence interval come from the Cox model's information. They
    hold the normal scores fixed, as is usual for D.

    Royston, P. and Sauerbrei, W. (2004). A new measure of prognostic separation in survival data.
    *Statistics in Medicine*, 23, 723-748.

    Examples
    --------
    The separation given by a Cox model's linear predictor on the data it was fit to:

    ```{python}
    import greenwood as gw

    lung = gw.load_dataset("lung", backend="polars").drop_nulls("ph.ecog")
    death = gw.Outcome.surv(time="time", event="status")
    cox = gw.CoxPH().fit(death, covariates=["age", "sex", "ph.ecog"], data=lung)

    gw.d_statistic(death, risk=cox.predict(type="lp"), data=lung, format="polars")
    ```

    On a test set, from a model fit to the rest of the data:

    ```{python}
    train, test = lung[:150], lung[150:]
    cox = gw.CoxPH().fit(death, covariates=["age", "sex", "ph.ecog"], data=train)

    gw.d_statistic(death, risk=cox.predict(test, type="lp"), data=test, format="polars")
    ```
    """
    from scipy.stats import norm as sp_norm

    from ._backends import to_dataframe
    from ._cox import CoxPH
    from ._ingest import to_1d_array as _to_1d_array

    if not 0.0 < conf_level < 1.0:
        raise ValueError(f"`conf_level` must be between 0 and 1, got {conf_level!r}.")
    bound = bind_fit_inputs(surv, data=data, labels={"risk": risk}, estimator="d_statistic()")
    surv = bound.surv
    _check_metric_response(surv, "d_statistic()")
    scores = _to_1d_array(bound.labels["risk"]).astype(float)
    n = surv.n
    if scores.shape[0] != n:
        raise ValueError("`risk` must have the same length as the response.")
    if not np.isfinite(scores).all():
        raise ValueError("`risk` must be finite numbers, with no missing values.")
    n_event = int(surv.event.astype(bool).sum())
    if n_event == 0:
        raise ValueError("d_statistic() needs at least one event.")
    levels, tied = np.unique(scores, return_inverse=True)
    if levels.shape[0] < 2:
        raise ValueError("`risk` must take at least two values.")

    # Blom's normal scores of the ranks, averaged over tied scores and scaled by kappa.
    kappa2 = 8.0 / np.pi
    blom = np.empty(n)
    blom[np.argsort(scores, kind="stable")] = sp_norm.ppf(
        (np.arange(1, n + 1) - 0.375) / (n + 0.25)
    )
    z = (np.bincount(tied, weights=blom) / np.bincount(tied))[tied] / np.sqrt(kappa2)
    cox = CoxPH(ties="efron").fit(surv, (z - z.mean())[:, None])
    assert cox.coef_ is not None and cox.std_error_ is not None
    estimate = float(cox.coef_[0])
    std_error = float(cox.std_error_[0])
    half = float(sp_norm.ppf((1 + conf_level) / 2)) * std_error
    explained = estimate**2 / kappa2
    return to_dataframe(
        {
            "estimate": [estimate],
            "std_error": [std_error],
            "conf_low": [estimate - half],
            "conf_high": [estimate + half],
            "r_squared": [explained / (np.pi**2 / 6 + explained)],
            "n": [n],
            "n_event": [n_event],
        },
        format=format,
    )


# ---------------------------------------------------------------------------
# Bundled competing-risks scorer
# ---------------------------------------------------------------------------


def score_cr(
    surv: Surv | Outcome | str,
    incidence_prob: Any,
    *,
    data: Any = None,
    cause: int,
    times: Any,
    tau: float | None = None,
    conf_level: float = 0.95,
    format: str | None = None,
) -> Any:
    r"""Bundled competing-risks evaluation: concordance, Brier, and integrated Brier.

    Computes the main prediction-performance metrics for a cause-specific cumulative incidence model
    in one call, returning a tidy summary frame.

    Parameters
    ----------
    surv
        A multi-state right-censored `Surv` response.
        An `Outcome` or a formula response such as `'Surv(time, factor(status))'` is also accepted,
        with its columns read from `data`.
    incidence_prob
        Predicted CIF for the cause of interest, shape `(n_subjects, n_times)`.
    cause
        Integer cause code.
    times
        Evaluation times (1-D array-like), matching the columns of `incidence_prob`.
    tau
        Truncation time for the concordance index. Defaults to the last value in `times`.
    conf_level
        Confidence level for the concordance CI.
    format
        DataFrame backend for the returned table.
    data
        A data frame (pandas, Polars, PyArrow, DuckDB, a lazy frame, ...) holding the columns named
        by the response and `incidence_prob`. When `surv`{.gd-no-link} is an `Outcome` or a formula,
        rows with a missing value in any column used are dropped first, along with the matching rows
        of any arrays passed alongside.

    Returns
    -------
    DataFrame
        One row per metric with columns `metric`, `estimate`, and (for the concordance) `se`,
        `conf_low`, `conf_high`.

    Examples
    --------
    ```{python}
    import greenwood as gw
    import numpy as np

    mg = gw.load_dataset("mgus2", backend="polars")
    first = gw.Outcome.first_event(
        endpoints={"pcm": ("ptime", "pstat"), "death": ("futime", "death")}
    )

    fg = gw.FineGray(cause="pcm").fit(first, covariates=["age", "sex"], data=mg)
    eval_times = np.array([120, 240, 360])
    cif_pred = fg.predict_cumulative_incidence(
        mg, times=eval_times, format="pandas"
    ).drop(columns="time").values.T

    gw.score_cr(
        first, incidence_prob=cif_pred, cause=1, times=eval_times, data=mg, format="polars"
    )
    ```
    """
    bound = bind_fit_inputs(
        surv,
        data=data,
        labels={"incidence_prob": incidence_prob},
        estimator="score_cr()",
    )
    surv = bound.surv
    _check_metric_response(surv, "score_cr()", competing=True)
    incidence_prob = bound.labels["incidence_prob"]

    from ._backends import to_dataframe as _to_df

    times_arr = np.atleast_1d(np.asarray(times, dtype=float))
    prob = np.asarray(incidence_prob, dtype=float)
    if prob.ndim != 2 or prob.shape[1] != times_arr.shape[0]:
        raise ValueError(
            f"incidence_prob must be (n_subjects, n_times) with n_times={times_arr.shape[0]}, "
            f"got shape {prob.shape}."
        )

    if tau is None:
        tau = float(times_arr[-1])

    # CIF at tau for concordance
    tau_idx = int(np.searchsorted(times_arr, tau, side="right")) - 1
    tau_idx = max(0, min(tau_idx, times_arr.shape[0] - 1))
    cif_at_tau = prob[:, tau_idx]

    # Concordance with CI
    c_result = concordance_index_ci(surv, cif_at_tau, cause=cause, tau=tau, conf_level=conf_level)

    # Brier scores at each time
    bs = brier_score_incidence(surv, prob, times_arr, cause=cause)
    ibs = integrated_brier_score_incidence(surv, prob, times_arr, cause=cause)

    # Build result frame
    metrics: list[str] = []
    estimates: list[float] = []
    ses: list[float] = []
    conf_lows: list[float] = []
    conf_highs: list[float] = []

    metrics.append("concordance")
    estimates.append(c_result.estimate)
    ses.append(c_result.se)
    conf_lows.append(c_result.ci_low)
    conf_highs.append(c_result.ci_high)

    for j, t in enumerate(times_arr):
        metrics.append(f"brier({t:.0f})")
        estimates.append(float(bs[j]))
        ses.append(np.nan)
        conf_lows.append(np.nan)
        conf_highs.append(np.nan)

    metrics.append("integrated_brier")
    estimates.append(float(ibs))
    ses.append(np.nan)
    conf_lows.append(np.nan)
    conf_highs.append(np.nan)

    return _to_df(
        {
            "metric": metrics,
            "estimate": np.array(estimates),
            "se": np.array(ses),
            "conf_low": np.array(conf_lows),
            "conf_high": np.array(conf_highs),
        },
        format=format,
    )
