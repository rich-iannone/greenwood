"""Person-years, observed and expected events, and the standardized mortality ratio.

`RateTable` holds population event rates by age, calendar year, and other factors such as sex.
`person_years()` splits each subject's follow-up by the age and calendar year it passes through,
tabulates the person-time and events in each cell, and, with a rate table, the events expected
had the cohort had the population's rates.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from ._backends import to_dataframe
from ._outcome import bind_fit_inputs

if TYPE_CHECKING:
    from ._outcome import Outcome
    from ._surv import Surv

__all__ = ["RateTable", "person_years"]

Array = npt.NDArray[Any]

# Rows are split in chunks, so that the pieces of one chunk hold about this many values.
_CHUNK_VALUES = 2_000_000


class RateTable:
    r"""Population event rates by age, calendar year, and other factors.

    A rate table gives the hazard of an event (usually death) in a reference population for each
    combination of its dimensions: age, calendar year, and any fixed characteristics such as sex.
    With `person_years()`, it gives the number of events a cohort would have had at the
    population's rates, the expected count of an actual-to-expected (A/E) or standardized mortality
    ratio analysis.

    Parameters
    ----------
    data
        A data frame (pandas, Polars, PyArrow, ...) or a mapping of column names to values, in long
        form: one row for each combination of the dimensions, with the rate in the `rate` column.
        Every other column is a dimension. The rows must make a complete grid, with each
        combination once.
    rate
        The column holding the rates.
    age
        The column holding the age, if the rates vary by age. Each value is the age at which its
        rate starts, and the rate holds until the next age in the table. The youngest rates also
        apply at younger ages and the oldest at all older ages.
    year
        The column holding the calendar year, if the rates vary by year. It works the same way as
        `age`.
    type
        What the rates are: `"hazard"` (the default), an event rate per unit of time, or
        `"probability"`, the probability of the event within one unit of time, as in a life
        table's $q_x$. A probability $q$ is turned into the hazard $-\log(1 - q)$.

    Details
    -------
    Age and calendar year are continuous dimensions. As follow-up goes on, a subject's age and the
    calendar year both advance, so the rate changes as each passes a value in the table. The other
    dimensions are fixed for each subject, and `person_years()` matches them by name against the
    columns of its `data`. Their values are compared as text, so the codes have to agree: a table
    coded `"female"` and `"male"` won't match data coded `"F"` and `"M"`.

    Rates are per one unit of time, the same unit as `age` and `year`. The bundled `us_mortality`
    data, for example, gives annual rates by age in years and calendar year.

    Examples
    --------
    The US population's death rates by age, sex, and calendar year:

    ```{python}
    import greenwood as gw

    us = gw.load_dataset("us_mortality", backend="polars")
    gw.RateTable(us, age="age", year="year")
    ```
    """

    def __init__(
        self,
        data: Any,
        *,
        rate: str = "rate",
        age: str | None = None,
        year: str | None = None,
        type: str = "hazard",
    ) -> None:
        from ._ingest import _fetch_columns
        from ._strata import format_value, group_order

        if type not in ("hazard", "probability"):
            raise ValueError(f"`type` must be 'hazard' or 'probability', got {type!r}.")
        columns = _fetch_columns(data, _column_names(data))
        for argument, name in (("rate", rate), ("age", age), ("year", year)):
            if name is not None and name not in columns:
                raise KeyError(f"`{argument}={name!r}` isn't a column of the rate table.")
        if age is not None and age == year:
            raise ValueError("`age` and `year` must be different columns.")

        values = np.asarray(columns[rate], dtype=float)
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError("The rates must be finite and non-negative.")
        if type == "probability":
            if np.any(values >= 1):
                raise ValueError("A probability rate must be less than 1.")
            values = -np.log1p(-values)

        self.dimensions: tuple[str, ...] = tuple(name for name in columns if name != rate)
        self.age: str | None = age
        self.year: str | None = year
        self._cuts: dict[str, Array] = {}
        self._levels: dict[str, list[str]] = {}
        codes: list[Array] = []
        for name in self.dimensions:
            column = columns[name]
            if name in (age, year):
                try:
                    numeric = np.asarray(column, dtype=float)
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"The `{name}` column of the rate table must be numeric."
                    ) from error
                if not np.all(np.isfinite(numeric)):
                    raise ValueError(f"The `{name}` column of the rate table must be finite.")
                cuts, code = np.unique(numeric, return_inverse=True)
                self._cuts[name] = cuts
            else:
                text = np.array([format_value(v) for v in column.tolist()], dtype=object)
                levels = [format_value(v) for v in group_order(np.asarray(column, dtype=object))]
                levels = list(dict.fromkeys(levels))
                index = {level: i for i, level in enumerate(levels)}
                code = np.array([index[v] for v in text.tolist()], dtype=np.intp)
                self._levels[name] = levels
            codes.append(code.astype(np.intp))
        shape = tuple(
            self._cuts[n].shape[0] if n in self._cuts else len(self._levels[n])
            for n in self.dimensions
        )
        size = math.prod(shape)
        flat = (
            np.ravel_multi_index(tuple(codes), shape) if codes else np.zeros(values.shape[0], int)
        )
        if values.shape[0] != size or np.unique(flat).shape[0] != size:
            raise ValueError(
                "The rate table must have one row for each combination of its dimensions "
                f"({', '.join(self.dimensions) or 'none'}), with no duplicates."
            )
        rates = np.empty(size)
        rates[flat] = values
        self.shape: tuple[int, ...] = shape
        self.rates: Array = rates.reshape(shape)

    def __repr__(self) -> str:
        parts: list[str] = []
        for name in self.dimensions:
            if name in self._cuts:
                cuts = self._cuts[name]
                kind = "age" if name == self.age else "year"
                parts.append(
                    f"  {name} ({kind}): {cuts.shape[0]} values from {cuts[0]:g} to {cuts[-1]:g}"
                )
            else:
                parts.append(f"  {name}: {', '.join(self._levels[name])}")
        lines = [f"RateTable: {self.rates.size} rates", *parts]
        return "\n".join(lines)

    def _cell(self, name: str, values: Array) -> Array:
        """The index along dimension `name` of each value."""
        cuts = self._cuts[name]
        return np.clip(np.searchsorted(cuts, values, side="right") - 1, 0, cuts.shape[0] - 1)

    def _codes(self, name: str, values: Array) -> Array:
        """The index along the fixed dimension `name` of each subject's value."""
        from ._strata import format_value

        index = {level: i for i, level in enumerate(self._levels[name])}
        text = [format_value(v) for v in values.tolist()]
        unknown = [v for v in dict.fromkeys(text) if v not in index]
        if unknown:
            raise ValueError(
                f"The `{name}` value {unknown[0]!r} isn't in the rate table, whose values are "
                f"{', '.join(repr(level) for level in self._levels[name])}."
            )
        return np.array([index[v] for v in text], dtype=np.intp)


def _column_names(data: Any) -> list[str]:
    if isinstance(data, Mapping):
        mapping: Mapping[Any, Any] = data  # pyright: ignore[reportUnknownVariableType]
        return [str(k) for k in mapping]
    import narwhals.stable.v1 as nw

    try:
        frame: Any = nw.from_native(data)
    except TypeError as error:
        raise TypeError(
            "The rate table's `data` must be a DataFrame or a mapping of column names to values. "
            f"Got {type(data).__name__}."
        ) from error
    return [str(c) for c in frame.collect_schema().names()]


def person_years(
    surv: Surv | Outcome | str,
    *,
    data: Any = None,
    by: Any = None,
    age: Any = None,
    year: Any = None,
    age_breaks: Any = None,
    year_breaks: Any = None,
    rates: RateTable | None = None,
    scale: float = 1.0,
    weights: Any = None,
    conf_level: float = 0.95,
    format: str | None = None,
) -> Any:
    r"""Person-years and events by age and calendar year, with expected events and the SMR.

    Each subject's follow-up is split by the age bands and calendar periods it passes through, so
    that a subject followed from age 68 to 73 adds two years to the 60-to-70 band and three to the
    70-to-80 band. The table gives the person-years and the events in each cell. With a rate
    table, it also gives the number of events expected at the population's rates, and the ratio of
    the observed to the expected count: the standardized mortality ratio (SMR), or A/E ratio.

    Parameters
    ----------
    surv
        A right-censored or counting-process `Surv` response. An `Outcome` or a formula string
        such as `'Surv(time, status) ~ sex'` is also accepted, with its columns read from `data`.
        The right-hand side names the `by` column(s).
    data
        A data frame (pandas, Polars, PyArrow, DuckDB, a lazy frame, ...) holding the columns named
        by the response, `by`, `age`, `year`, and `weights`, and a column for each of the rate
        table's fixed dimensions, such as `sex`. When `surv`{.gd-no-link} is an `Outcome` or a
        formula, rows with a missing value in any column used are dropped first.
    by
        Optional grouping variable, one value per subject: a column name, a Series, or an array.
        Each group gets its own cells, in the order of the group values.
    age
        Each subject's age at time 0 of the response, in the units of the rate table (years for
        `us_mortality`). Needed with `age_breaks` and with a rate table that varies by age.
    year
        The calendar year at time 0 of the response, such as the year of diagnosis, as a number
        (2001.5 is the middle of 2001). Needed with `year_breaks` and with a rate table that
        varies by year.
    age_breaks
        Age bands for the table, as increasing cut points: `[0, 60, 70, 120]` gives the bands from
        0 to 60, 60 to 70, and 70 to 120. Each band holds its lower bound but not its upper one.
        Follow-up at ages outside the bands is left out, with a warning. Use `-inf` and `inf` to
        keep it.
    year_breaks
        Calendar periods for the table, as for `age_breaks`.
    rates
        A `RateTable` of population rates, to compute the expected events.
    scale
        The number of units of the response's time in one unit of the rate table: 1 (the default)
        when both are in years, 12 for follow-up in months against annual rates, and 365.25 for
        days. Person-years are reported in the rate table's unit.
    weights
        Optional case weights, which multiply each subject's person-time and events, and so their
        expected events.
    conf_level
        The confidence level of the interval around the ratio (default 0.95).
    format
        The output DataFrame backend: `"pandas"`, `"polars"`, or `"pyarrow"`. `None` picks the
        first one installed.

    Returns
    -------
    DataFrame
        One row for every combination of group, age band, and calendar period, including those
        with no follow-up, with the first varying slowest:

        - `strata`: the group's label, `"all"` without `by`.
        - `age_start`, `age_end`: the age band, with `age_breaks` only.
        - `year_start`, `year_end`: the calendar period, with `year_breaks` only.
        - `n`: the number of rows of data with follow-up in the cell (unweighted).
        - `person_years`: the follow-up time in the cell.
        - `n_event`: the number of events in the cell.

        With `rates`, it also has:

        - `expected`: the number of events expected at the population's rates.
        - `ratio`: the observed to expected ratio (the SMR).
        - `conf_low`, `conf_high`: the exact Poisson confidence interval of the ratio.
        - `p_value`: the exact two-sided Poisson test of a ratio of 1. It is missing when the
          observed count isn't a whole number, as with fractional weights.

    Details
    -------
    A subject's follow-up runs from time 0, or from the start of a counting-process row, to the
    end of follow-up. Along the way, both age and calendar year increase with time, so the
    follow-up is cut each time either crosses a band boundary or a value in the rate table. The
    expected count of each piece is its length times the population rate for the subject's age,
    calendar year, and fixed characteristics, and an event counts in the cell where the subject
    spent its last moment of follow-up.

    With $O$ events observed and $E$ expected, the confidence interval of the ratio is
    $[\chi^2_{2O, \alpha / 2} / (2E), \chi^2_{2(O + 1), 1 - \alpha / 2} / (2E)]$, from the gamma
    quantiles of the Poisson distribution, and the p-value is the exact two-sided Poisson test of
    $O$ against a mean of $E$.

    Breslow, N. E. and Day, N. E. (1987). *Statistical Methods in Cancer Research, Volume II: The
    Design and Analysis of Cohort Studies*. IARC Scientific Publications No. 82.

    Examples
    --------
    The `mgus2` cohort against US mortality. Follow-up is in months and the rates are annual, so
    `scale=12`. The rate table matches on `sex`, which `us_mortality` codes `"female"` and
    `"male"`:

    ```{python}
    import polars as pl
    import greenwood as gw

    rates = gw.RateTable(gw.load_dataset("us_mortality", backend="polars"), age="age", year="year")
    mgus2 = gw.load_dataset("mgus2", backend="polars").with_columns(
        sex=pl.when(pl.col("sex") == "F").then(pl.lit("female")).otherwise(pl.lit("male"))
    )
    death = gw.Outcome.surv(time="futime", event="death")

    gw.person_years(
        death, age="age", year="dxyr", rates=rates, scale=12, data=mgus2, format="polars"
    )
    ```

    The ratio by sex and age band:

    ```{python}
    gw.person_years(
        death,
        by="sex",
        age="age",
        year="dxyr",
        age_breaks=[0, 60, 70, 80, 90, 120],
        rates=rates,
        scale=12,
        data=mgus2,
        format="polars",
    )
    ```
    """
    from ._ingest import to_1d_array
    from ._strata import resolve_strata
    from ._surv import CensoringType

    if not 0.0 < conf_level < 1.0:
        raise ValueError(f"`conf_level` must be between 0 and 1, got {conf_level!r}.")
    if not (math.isfinite(scale) and scale > 0):
        raise ValueError(f"`scale` must be a positive number, got {scale!r}.")
    if rates is not None and not isinstance(rates, RateTable):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError(f"`rates` must be a `RateTable`, not {type(rates).__name__}.")
    a_breaks = _check_breaks(age_breaks, "age_breaks")
    y_breaks = _check_breaks(year_breaks, "year_breaks")
    need_age = a_breaks is not None or (rates is not None and rates.age is not None)
    need_year = y_breaks is not None or (rates is not None and rates.year is not None)
    for name, needed, value, what in (
        ("age", need_age, age, "the age bands or the rate table's ages"),
        ("year", need_year, year, "the calendar periods or the rate table's years"),
    ):
        if needed and value is None:
            raise ValueError(f"person_years() needs `{name}=` for {what}.")
    fixed = (
        [] if rates is None else [d for d in rates.dimensions if d not in (rates.age, rates.year)]
    )
    if fixed and data is None:
        raise ValueError(
            f"The rate table matches subjects on {', '.join(f'`{d}`' for d in fixed)}, so "
            "person_years() needs `data=` with those columns."
        )

    bound = bind_fit_inputs(
        surv,
        data=data,
        labels={
            "by": by,
            "age": age if need_age else None,
            "year": year if need_year else None,
            "weights": weights,
            **{f"rate:{d}": d for d in fixed},
        },
        rhs_to="by",
        estimator="person_years()",
    )
    surv = bound.surv
    if surv.type not in (CensoringType.RIGHT, CensoringType.COUNTING):
        raise ValueError(
            "person_years() needs right-censored or counting-process data, not "
            f"{surv.type.value!r}."
        )
    n = surv.n
    u1 = np.asarray(surv.stop, dtype=float) / scale
    u0 = np.zeros(n) if surv.type == CensoringType.RIGHT else np.asarray(surv.entry) / scale
    if np.any(u1 < u0):
        raise ValueError("Follow-up times must not be negative.")
    event = np.asarray(surv.event, dtype=float)
    w = bound.labels["weights"]
    w = np.ones(n) if w is None else np.asarray(w, dtype=float)
    start_age = _per_row(bound.labels["age"], n, "age")
    start_year = _per_row(bound.labels["year"], n, "year")
    labels, levels, _ = resolve_strata(bound, "by")
    group = _codes(labels, levels)

    # The cut points that split follow-up: band boundaries and the rate table's values.
    age_cuts = _union(
        a_breaks, None if rates is None or rates.age is None else rates._cuts[rates.age]
    )
    year_cuts = _union(
        y_breaks, None if rates is None or rates.year is None else rates._cuts[rates.year]
    )
    rate_codes = (
        {}
        if rates is None
        else {
            d: rates._codes(d, to_1d_array(bound.labels[f"rate:{d}"], dtype=object)) for d in fixed
        }
    )

    n_age = 1 if a_breaks is None else a_breaks.shape[0] - 1
    n_year = 1 if y_breaks is None else y_breaks.shape[0] - 1
    n_cells = len(levels) * n_age * n_year

    def locate(rows: Array, u: Array) -> tuple[Array, Array]:
        """The output cell of each (row, time), and whether it is inside the bands."""
        cell = group[rows] * (n_age * n_year)
        inside = np.ones(rows.shape[0], dtype=bool)
        if a_breaks is not None:
            band = np.searchsorted(a_breaks, start_age[rows] + u, side="right") - 1
            inside &= (band >= 0) & (band < n_age)
            cell = cell + np.clip(band, 0, n_age - 1) * n_year
        if y_breaks is not None:
            band = np.searchsorted(y_breaks, start_year[rows] + u, side="right") - 1
            inside &= (band >= 0) & (band < n_year)
            cell = cell + np.clip(band, 0, n_year - 1)
        return cell, inside

    def hazard(rows: Array, u: Array) -> Array:
        """The population rate of each (row, time)."""
        assert rates is not None
        index: list[Array] = []
        for d in rates.dimensions:
            if d == rates.age:
                index.append(rates._cell(d, start_age[rows] + u))
            elif d == rates.year:
                index.append(rates._cell(d, start_year[rows] + u))
            else:
                index.append(rate_codes[d][rows])
        return rates.rates[tuple(index)] if index else np.full(rows.shape[0], float(rates.rates))

    time_sum = np.zeros(n_cells)
    expected = np.zeros(n_cells)
    seen: list[Array] = []
    offtable = 0.0
    last_row: list[Array] = []
    last_mid: list[Array] = []
    m = age_cuts.shape[0] + year_cuts.shape[0]
    step = max(1, _CHUNK_VALUES // (m + 2))
    for begin in range(0, n, step):
        chunk = np.arange(begin, min(begin + step, n))
        rows, mid, length = _pieces(
            u0[chunk], u1[chunk], start_age[chunk], start_year[chunk], age_cuts, year_cuts
        )
        rows = chunk[rows]
        cell, inside = locate(rows, mid)
        weighted = w[rows] * length
        time_sum += np.bincount(cell[inside], weights=weighted[inside], minlength=n_cells)
        offtable += float(weighted[~inside].sum())
        if rates is not None:
            expected += np.bincount(
                cell[inside], weights=(weighted * hazard(rows, mid))[inside], minlength=n_cells
            )
        seen.append(np.unique(rows[inside] * n_cells + cell[inside]))
        # Pieces come in time order within each row, so a row's last piece is where it ends.
        if rows.shape[0]:
            ends = np.append(rows[1:] != rows[:-1], True)
            last_row.append(rows[ends])
            last_mid.append(mid[ends])

    # An event counts in the cell of the row's last piece, or where it is, without follow-up.
    event_u = u1.copy()
    if last_row:
        event_u[np.concatenate(last_row)] = np.concatenate(last_mid)
    has_event = np.flatnonzero(event != 0)
    event_cell, event_inside = locate(has_event, event_u[has_event])
    n_event = np.bincount(
        event_cell[event_inside],
        weights=(w * event)[has_event][event_inside],
        minlength=n_cells,
    )
    pairs = np.concatenate(seen) if seen else np.zeros(0, dtype=np.intp)
    count = np.bincount(pairs % n_cells, minlength=n_cells).astype(np.int64)
    if offtable > 0:
        warnings.warn(
            f"{offtable:.6g} person-years of follow-up fall outside `age_breaks` or `year_breaks` "
            "and are left out of the table.",
            stacklevel=2,
        )

    columns: dict[str, Any] = {"strata": np.repeat(np.array(levels, dtype=object), n_age * n_year)}
    if a_breaks is not None:
        band = np.tile(np.repeat(np.arange(n_age), n_year), len(levels))
        columns["age_start"] = a_breaks[band]
        columns["age_end"] = a_breaks[band + 1]
    if y_breaks is not None:
        band = np.tile(np.arange(n_year), len(levels) * n_age)
        columns["year_start"] = y_breaks[band]
        columns["year_end"] = y_breaks[band + 1]
    columns["n"] = count
    columns["person_years"] = time_sum
    columns["n_event"] = n_event
    if rates is not None:
        columns.update(_smr(n_event, expected, conf_level))
    return to_dataframe(columns, format=format)


def _check_breaks(breaks: Any, name: str) -> Array | None:
    if breaks is None:
        return None
    cuts = np.asarray(list(breaks) if not isinstance(breaks, np.ndarray) else breaks, dtype=float)
    if cuts.ndim != 1 or cuts.shape[0] < 2 or np.any(np.isnan(cuts)):
        raise ValueError(f"`{name}` must be two or more numbers.")
    if np.any(np.diff(cuts) <= 0):
        raise ValueError(f"`{name}` must be strictly increasing.")
    return cuts


def _per_row(values: Any, n: int, name: str) -> Array:
    """A numeric value for each row, or zeros when the argument isn't needed."""
    from ._ingest import to_1d_array

    if values is None:
        return np.zeros(n)
    out = to_1d_array(values).astype(float)
    if out.shape[0] != n:
        raise ValueError(f"`{name}` must have the same length as the response.")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"`{name}` must be finite numbers, with no missing values.")
    return out


def _codes(labels: Array, levels: list[str]) -> Array:
    index = {level: i for i, level in enumerate(levels)}
    return np.array([index[v] for v in labels.tolist()], dtype=np.intp)


def _union(breaks: Array | None, cuts: Array | None) -> Array:
    """The finite cut points of the bands and the rate table, without repeats."""
    values = [v for v in (breaks, cuts) if v is not None]
    if not values:
        return np.zeros(0)
    joined = np.unique(np.concatenate(values))
    return joined[np.isfinite(joined)]


def _pieces(
    u0: Array, u1: Array, start_age: Array, start_year: Array, age_cuts: Array, year_cuts: Array
) -> tuple[Array, Array, Array]:
    """Split each row's follow-up `(u0, u1]` where its age or calendar year crosses a cut.

    Returns the row, the midpoint, and the length of each piece of positive length, in time order
    within each row.
    """
    k = u0.shape[0]
    points = [u0[:, None], u1[:, None]]
    if age_cuts.shape[0]:
        points.append(age_cuts[None, :] - start_age[:, None])
    if year_cuts.shape[0]:
        points.append(year_cuts[None, :] - start_year[:, None])
    # Cuts outside the row's follow-up land on its ends, giving pieces of no length.
    edges = np.sort(np.clip(np.concatenate(points, axis=1), u0[:, None], u1[:, None]), axis=1)
    lo, hi = edges[:, :-1], edges[:, 1:]
    keep = hi > lo
    rows = np.broadcast_to(np.arange(k)[:, None], lo.shape)[keep]
    return rows, ((lo + hi) / 2.0)[keep], (hi - lo)[keep]


def _smr(observed: Array, expected: Array, conf_level: float) -> dict[str, Array]:
    """The observed to expected ratio, its exact Poisson interval, and the exact test."""
    from scipy.stats import gamma

    alpha = (1.0 - conf_level) / 2.0
    usable = expected > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(usable, observed / expected, np.nan)
        low = np.where(observed > 0, gamma.ppf(alpha, np.maximum(observed, 1e-300)), 0.0) / expected
        high = gamma.ppf(1.0 - alpha, observed + 1.0) / expected
    p_value = np.array(
        [
            _poisson_test(float(o), float(e)) if e > 0 and float(o).is_integer() else np.nan
            for o, e in zip(observed.tolist(), expected.tolist(), strict=True)
        ]
    )
    return {
        "expected": expected,
        "ratio": ratio,
        "conf_low": np.where(usable, low, np.nan),
        "conf_high": np.where(usable, high, np.nan),
        "p_value": p_value,
    }


def _poisson_test(x: float, m: float) -> float:
    """The exact two-sided p-value of `x` events against a Poisson mean of `m`.

    The p-value sums the probabilities of every count no more likely than `x`, with a relative
    tolerance of 1e-7 for counts as likely.
    """
    from scipy.stats import poisson

    rel_err = 1.0 + 1e-7
    d = float(poisson.pmf(x, m))
    if x == m:
        return 1.0
    if x < m:
        top = math.ceil(2.0 * m - x)
        while float(poisson.pmf(top, m)) > d:
            top *= 2
        i = np.arange(math.ceil(m), top + 1)
        y = int(np.sum(poisson.pmf(i, m) <= d * rel_err))
        return float(poisson.cdf(x, m) + poisson.sf(top - y, m))
    i = np.arange(0, math.floor(m) + 1)
    y = int(np.sum(poisson.pmf(i, m) <= d * rel_err))
    return float(poisson.cdf(y - 1, m) + poisson.sf(x - 1, m))
