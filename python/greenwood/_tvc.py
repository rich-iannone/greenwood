"""Time-varying covariate utilities: episode splitting."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from ._backends import to_dataframe

__all__ = ["split_episodes"]

Array = npt.NDArray[Any]


def split_episodes(
    baseline: Any,
    visits: Any,
    *,
    id: str,
    time: str,
    event: str,
    visit_time: str,
    covariates: Sequence[str] | None = None,
    baseline_covariates: Sequence[str] | None = None,
    carry_forward: bool = True,
    format: str | None = None,
) -> Any:
    r"""Convert repeated-measurement data into counting-process (episode-split) format.

    Takes a subject-level baseline table and a long-format visits table, and merges them
    into the interval-per-row counting-process layout required by a counting-process response
    (`"Surv(tstart, tstop, event)"`) and `CoxPH`. Each row in the output represents a
    constant-covariate interval `(tstart, tstop]` for one subject.

    The covariate value measured at visit time `v` applies to the interval `[v, next_v)`.
    The event indicator is 1 only on the final interval for subjects who experienced the
    event; all earlier intervals carry 0. A visit at the follow-up end does not create
    a new interval: the interval ending there retains the event and the covariate
    value measured before the endpoint.

    Parameters
    ----------
    baseline
        The subject-level table. Must contain the `id`, `time`, and `event`{.gd-no-link} columns. It
        may have one row per subject, or it may be the same long table as `visits` when that table
        repeats the follow-up time and event on every row. In that case the first row of each
        subject is used, after checking that `time`, `event`{.gd-no-link}, and any
        `baseline_covariates` are constant within the subject.
    visits
        One row per (subject, visit). Must contain the `id` and `visit_time` columns.
    id
        Column name linking `baseline` and `visits`.
    time
        Column in `baseline` giving the end of follow-up (right-censored exit time).
    event
        Column in `baseline` giving the event indicator.
    visit_time
        Column in `visits` giving the measurement time for each row.
    covariates
        The columns of `visits` to carry as time-varying covariates. The default (`None`) uses
        every column other than `id`, `visit_time`, `time`, `event`{.gd-no-link}, and the
        `baseline_covariates`.
    baseline_covariates
        The columns of `baseline` to carry as time-fixed covariates. The default (`None`) uses
        every column other than `id`, `time`, and `event`{.gd-no-link} when `baseline` has one row
        per subject, and none when it repeats subjects (a long table usually holds per-visit columns
        that are not fixed in time).
    carry_forward
        If `True` (default), the last observed covariate value is carried forward to the
        end of follow-up (LOCF), producing a final interval `(last_visit, time]`. If
        `False`, follow-up is truncated at the last visit; the trailing interval is dropped
        and the subject is effectively administratively censored there.
    format
        Output format: `None` (default), `"pandas"`, `"polars"`, or `"pyarrow"`.

        - `None` (default): auto-detect, trying Polars first, then Pandas, then PyArrow.
        - `"pandas"`: return a `pandas.DataFrame`.
        - `"polars"`: return a `polars.DataFrame`.
        - `"pyarrow"`: return a `pyarrow.Table`.

    Returns
    -------
    pandas.DataFrame, polars.DataFrame, or pyarrow.Table
        Counting-process dataset with columns `(id, tstart, tstop, event,
        [time-fixed covariates], [time-varying covariates])`. Ready to pass directly to
        `CoxPH.fit()` with a formula such as `"Surv(tstart, tstop, event) ~ bili"`.

    Raises
    ------
    ValueError
        If required columns are missing, if `id`, `time`, or `visit_time` has missing values, if
        any visit time exceeds the subject's follow-up end, or if the resulting dataset is empty.
    TypeError
        If `time` or `visit_time` isn't numeric, or `event`{.gd-no-link} isn't numeric or boolean.

    Examples
    --------
    Build a minimal TVC dataset and fit a Cox model:

    ```{python}
    import pandas as pd
    import greenwood as gw

    baseline = pd.DataFrame({
        "id":    [1, 2, 3],
        "time":  [10.0, 8.0, 12.0],
        "event": [1, 0, 1],
    })
    visits = pd.DataFrame({
        "id":       [1, 1, 2, 3, 3, 3],
        "day":      [0.0, 5.0, 0.0, 0.0, 4.0, 8.0],
        "bili":     [1.2, 2.4, 0.8, 3.1, 2.9, 4.0],
    })

    long = gw.split_episodes(
        baseline=baseline, visits=visits, id="id", time="time", event="event", visit_time="day"
    )
    cox = gw.CoxPH().fit("Surv(tstart, tstop, event) ~ bili", data=long)
    ```
    """
    try:
        import narwhals as nw  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover
        raise ImportError("narwhals is required for split_episodes.") from exc

    base_nw = _eager(nw.from_native(baseline))
    vis_nw = _eager(nw.from_native(visits))

    # --- validate column presence ---
    for col in (id, time, event, *(baseline_covariates or ())):
        if col not in base_nw.columns:
            raise ValueError(f"Column {col!r} not found in baseline (columns: {base_nw.columns}).")
    for col in (id, visit_time, *(covariates or ())):
        if col not in vis_nw.columns:
            raise ValueError(f"Column {col!r} not found in visits (columns: {vis_nw.columns}).")

    # --- validate column contents (Pandas object columns can hold numbers, so let them through) ---
    for frame, col in ((base_nw, time), (vis_nw, visit_time)):
        dtype = frame[col].dtype
        if not (dtype.is_numeric() or dtype == nw.Object):
            raise TypeError(f"Column {col!r} must be numeric, got {dtype}.")
    event_dtype = base_nw[event].dtype
    if not (event_dtype.is_numeric() or event_dtype in (nw.Boolean, nw.Object)):
        raise TypeError(f"Column {event!r} must be numeric or boolean, got {event_dtype}.")
    for name, frame, cols in (
        ("baseline", base_nw, (id, time)),
        ("visits", vis_nw, (id, visit_time)),
    ):
        for col in cols:
            n_missing = _n_missing(frame[col])
            if n_missing:
                raise ValueError(
                    f"Column {col!r} in {name} has {n_missing} missing value(s). Drop those rows "
                    "or fill them in first."
                )

    base_ids_all: list[Any] = base_nw[id].to_list()
    repeated = len(set(base_ids_all)) < len(base_ids_all)
    if baseline_covariates is not None:
        static_cols = list(baseline_covariates)
    elif repeated:
        static_cols = []
    else:
        static_cols = [c for c in base_nw.columns if c not in (id, time, event)]
    # The follow-up time and event stay out of the default, so a long table can be its own
    # baseline without its event being carried onto every interval.
    tvc_cols = (
        list(covariates)
        if covariates is not None
        else [c for c in vis_nw.columns if c not in (id, visit_time, time, event, *static_cols)]
    )
    clash = sorted(set(static_cols) & set(tvc_cols))
    if clash:
        raise ValueError(
            f"Column(s) {clash} are both time-fixed (from baseline) and time-varying (from "
            "visits). Choose them with `baseline_covariates=` and `covariates=`."
        )

    # --- extract arrays (one row per subject) ---
    keep_rows = _first_row_per_subject(base_nw, id, [time, event, *static_cols])
    base_ids: list[Any] = [base_ids_all[i] for i in keep_rows]
    time_values = base_nw[time].to_list()
    base_times = np.asarray([time_values[i] for i in keep_rows], dtype=float)
    event_values = base_nw[event].to_list()
    base_events: list[Any] = [event_values[i] for i in keep_rows]
    base_static: dict[str, list[Any]] = {}
    for col in static_cols:
        values = base_nw[col].to_list()
        base_static[col] = [values[i] for i in keep_rows]

    vis_ids: list[Any] = vis_nw[id].to_list()
    vis_times = np.asarray(vis_nw[visit_time].to_list(), dtype=float)
    vis_tvc: dict[str, list[Any]] = {col: vis_nw[col].to_list() for col in tvc_cols}
    # What an interval without a visit holds. A NaN only fits a float column: Polars and PyArrow
    # reject one among strings.
    no_visit: dict[str, Any] = {
        col: float("nan") if vis_nw[col].dtype.is_float() else None for col in tvc_cols
    }

    # group visit row indices by subject id
    vis_by_id: dict[Any, list[int]] = defaultdict(list)
    for idx, subj_id in enumerate(vis_ids):
        vis_by_id[subj_id].append(idx)

    # --- build output row by row ---
    out_id: list[Any] = []
    out_tstart: list[float] = []
    out_tstop: list[float] = []
    out_event: list[Any] = []
    out_static: dict[str, list[Any]] = {col: [] for col in static_cols}
    out_tvc: dict[str, list[Any]] = {col: [] for col in tvc_cols}

    def _append(
        subj_id: Any,
        tstart: float,
        tstop: float,
        ev: Any,
        static_vals: dict[str, Any],
        tvc_vals: dict[str, Any],
    ) -> None:
        out_id.append(subj_id)
        out_tstart.append(tstart)
        out_tstop.append(tstop)
        out_event.append(ev)
        for col in static_cols:
            out_static[col].append(static_vals[col])
        for col in tvc_cols:
            out_tvc[col].append(tvc_vals[col])

    for i, subj_id in enumerate(base_ids):
        t_end = float(base_times[i])
        ev = base_events[i]
        static_vals = {col: base_static[col][i] for col in static_cols}

        row_indices = vis_by_id.get(subj_id, [])

        if not row_indices:
            # No visits: single interval (0, t_end] with missing TVC (only if carry_forward)
            if carry_forward:
                _append(subj_id, 0.0, t_end, ev, static_vals, no_visit)
            continue

        # sort visits by time
        row_indices = sorted(row_indices, key=lambda j: vis_times[j])
        v_times = [float(vis_times[j]) for j in row_indices]
        v_tvc: dict[str, list[Any]] = {
            col: [vis_tvc[col][j] for j in row_indices] for col in tvc_cols
        }

        # validate: no visit after end of follow-up
        late = [vt for vt in v_times if vt > t_end]
        if late:
            raise ValueError(
                f"Subject {subj_id!r}: visit time(s) {late} exceed follow-up end {t_end}. "
                "Check that visit times are on the same scale as the follow-up time."
            )

        n_visits = len(v_times)

        # Count intervals added so far for this subject. carry_forward=False only drops
        # the trailing interval when at least one earlier interval already exists (a
        # subject whose only measurement is at time 0 should still produce one row).
        intervals_added_for_subject = 0

        # pre-first-visit interval: (0, v_times[0]) with missing TVC
        if v_times[0] > 0.0 and carry_forward:
            _append(
                subj_id,
                0.0,
                v_times[0],
                ev if v_times[0] == t_end else 0,
                static_vals,
                no_visit,
            )
            intervals_added_for_subject += 1

        # intervals anchored at each visit
        for k in range(n_visits):
            tstart = v_times[k]
            tstop = v_times[k + 1] if k + 1 < n_visits else t_end
            tvc_here = {col: v_tvc[col][k] for col in tvc_cols}

            if tstart >= tstop:
                continue  # degenerate: duplicate visit time or visit at t_end

            is_last = k == n_visits - 1

            if is_last:
                # Drop the trailing interval when carry_forward=False, but only if there
                # is already at least one earlier interval for this subject.
                if carry_forward or intervals_added_for_subject == 0:
                    _append(subj_id, tstart, tstop, ev, static_vals, tvc_here)
            else:
                # A terminal visit has no interval of its own. Preserve the event
                # on the preceding interval when it reaches the follow-up end.
                _append(subj_id, tstart, tstop, ev if tstop == t_end else 0, static_vals, tvc_here)
                intervals_added_for_subject += 1

    if not out_id and not any(vis_by_id.get(subj_id) for subj_id in base_ids):
        raise ValueError(
            "split_episodes produced no rows. "
            "Check that the id columns in baseline and visits contain matching values."
        )

    out: dict[str, Any] = {
        id: out_id,
        "tstart": out_tstart,
        "tstop": out_tstop,
        event: out_event,
    }
    for col in static_cols:
        out[col] = out_static[col]
    for col in tvc_cols:
        out[col] = out_tvc[col]

    return to_dataframe(out, format=format)


def _eager(frame: Any) -> Any:
    """Collect a lazy Narwhals frame (Polars `LazyFrame`, DuckDB, ...), or return it as is."""
    import narwhals as nw  # pyright: ignore[reportMissingImports]

    return frame.collect() if isinstance(frame, nw.LazyFrame) else frame


def _n_missing(column: Any) -> int:
    """Count the nulls and NaNs in a Narwhals series (Polars keeps the two apart)."""
    missing = column.is_null()
    if column.dtype.is_float():
        missing = missing | column.is_nan().fill_null(False)
    return int(missing.sum())


def _first_row_per_subject(frame: Any, id: str, constant: list[str]) -> list[int]:
    """Row index of each subject's first row, checking that `constant` columns do not vary."""
    ids: list[Any] = frame[id].to_list()
    columns = {c: frame[c].to_list() for c in constant}
    first: dict[Any, int] = {}
    for i, subject in enumerate(ids):
        if subject not in first:
            first[subject] = i
            continue
        j = first[subject]
        for c, values in columns.items():
            a, b = values[i], values[j]
            same = a == b or (a != a and b != b)  # NaN equals NaN here
            if not same:
                raise ValueError(
                    f"Subject {subject!r} has more than one value of {c!r} in baseline "
                    f"({b!r} and {a!r}). A baseline with repeated subjects must hold the same "
                    "follow-up time, event, and baseline covariates on every row."
                )
    return list(first.values())
