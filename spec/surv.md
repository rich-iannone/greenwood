# `Surv` contract

Greenwood's `Surv()` mirrors R's `survival::Surv()` exactly. R is the reference implementation:
the same arguments, the same type inference, the same status coding, the same columns, and the
same errors and warnings. Both Greenwood packages implement this contract natively (neither calls
`survival::Surv()`), and both replay the same recorded cases, so this is what keeps the two
languages in step. `as_surv()` (see [`event_time.md`](event_time.md)) builds its
result through `Surv()`.

| | |
|---|---|
| Reference | `survival::Surv()` (fixtures generated with the version in `conformance/surv/metadata.json`) |
| Fixtures | [`conformance/surv/`](conformance/surv/) |
| Generator | [`scripts/generate_surv_conformance.R`](../scripts/generate_surv_conformance.R) |
| Python harness | [`python/tests/test_surv_conformance.py`](../python/tests/test_surv_conformance.py) |
| R harness | [`r/tests/testthat/test-surv-conformance.R`](../r/tests/testthat/test-surv-conformance.R) |

Regenerate from the repo root, then review the diff in `spec/conformance/surv/`:

```bash
Rscript scripts/generate_surv_conformance.R
```

## Signature

| R | Python |
|---|---|
| `Surv(time, time2, event, type, origin = 0)` | `gw.Surv(time, time2=None, event=None, *, type=None, origin=0.0)` |

A missing R argument is `None` in Python. As in R, two arguments without `type` mean
`(time, event)`, so `Surv(t, d)` works positionally.

## Type inference

| Arguments | `type` | Result type |
|---|---|---|
| `time` only | default | `right`, every row an event |
| `time`, `event` | default | `right` |
| `time`, `time2`, `event` | default | `counting` |
| a categorical `event` | default | `mright` / `mcounting` (first level is censoring) |
| `time`, `event` | `"left"` | `left` (status `1` exact, `0` left-censored) |
| `time`, `time2`, `event` | `"interval"` | `interval` (codes `0` right, `1` exact, `2` left, `3` interval) |
| `time`, `time2` | `"interval2"` | `interval` (missing or infinite bounds are open) |
| any | `"mstate"` (deprecated, warns) | `mright` / `mcounting`, with levels sorted from the values |

## Status coding

For right, left, and counting data, status may be logical, `0`/`1`, or `1`/`2`. When the largest
non-missing value is `2`, R subtracts one, so `1`/`2` coding becomes `0`/`1`. Any other value
becomes missing with the warning "Invalid status value, converted to NA". This also means a
`0`/`1`/`2` column is not a valid status: write `status == 2` instead.

## Columns

`to_frame()` returns R's matrix columns: `time`, `status` (right, left, multi-state right),
`start`, `stop`, `status` (counting), and `time1`, `time2`, `status` (interval, where `time2` is
`1` for rows that aren't interval-censored, as in R). Status is a float with `nan` for missing
values, as R stores it as a double.

## Missing values

`Surv()` keeps missing values: missing inputs, invalid status codes, `start >= stop`, and
backwards intervals all give missing rows (the last three with R's warnings). Rows with any
missing value are dropped when a model is fitted, as R's default `na.action = na.omit` does,
together with the matching rows of the covariates, labels, and `data`. The count is reported in
`n_dropped_`.

## Not part of `Surv`

R's `Surv()` has no `data`, no event recoding, and no weights, so Greenwood's has none either.
Columns are named in a formula or an `Outcome` and resolved at `fit(..., data=)` (see
[`formula.md`](formula.md)). Recoding is a
comparison (`status == 2`). Case weights go to `fit(weights=)`.

## Python adaptations

| R | Python | Why |
|---|---|---|
| `NA` | `nan` in `Surv` columns, null in frames | |
| factor `event` | pandas `Categorical` or categorical `Series`, Polars `Enum`, Arrow dictionary | Category order plays the role of factor levels. |
| factor `event` from a character vector, `factor(x)` | Polars `Categorical` | Its levels are sorted, so the first in sorted order is censoring. A Polars `Categorical` has no declared order, so the order of the rows would otherwise pick it. |
| `as.factor()` of characters under `type = "mstate"` | levels sorted with Python's `sorted()` | R sorts with the locale's collation, which can order case differently. |
| `match.arg()` on `type`, with partial matching | exact names only, with Greenwood's own error listing them (including `"mstate"`) | Python has no partial matching of arguments. |
| `difftime` times | not accepted | Python has no single equivalent. `duration()` in an `Outcome` covers date columns. |
| R's `max()` warning on an all-missing status | not raised | It comes from R itself, not from `Surv()`'s rules. |
| `Surv` matrix subsetting | `y[i]` with integers, slices, integer arrays, boolean masks | |

## R adaptations

| survival | R Greenwood | Why |
|---|---|---|
| class `"Surv"` | class `c("greenwood_surv", "Surv")`, same matrix, columns, and attributes | survival's functions accept it, and Greenwood's methods (`print`, `format`, `[`, `is.na`, `length`) never replace survival's when both are loaded. |
| levels from `as.factor()` under `type = "mstate"` | sorted in the C locale (`method = "radix"`) | Matches the Python package's order on every platform. |
| R's `max()` warning on an all-missing status | not raised | It comes from `max()`, not from `Surv()`'s rules (as in Python). |

## Reference drift

The fixtures record the R and survival versions in `conformance/surv/metadata.json`. When they
were regenerated on survival 3.8-6 (from 3.5-3), the only change was the deprecation of `type =
"mstate"`, which both packages follow:

- `type = "mstate"` warns "type= 'mstate' is deprecated, use a factor variable as status". The
  warning comes after the check that `time` is numeric and before every other check, so it
  accompanies a later error such as different lengths.
- In R, `"mstate"` is no longer one of `match.arg()`'s choices. It must be written in full (`type =
  "ms"` is an error), and the error for an unknown type doesn't list it. Python doesn't match
  partially, and its own error for an unknown type still lists `"mstate"`, which is accepted.

## Greenwood additions

`gw.first_event(endpoints, censor_at=None, start=None)` builds a multi-state response from one
`(time, event)` pair per endpoint, with the earliest observed event winning. R's `survival` has no
direct equivalent, so this helper is Greenwood's own. The R package ships the same one as
`first_event(endpoints, censor_at = NULL, start = NULL)`, with `endpoints` a named list of
`list(time, event)` pairs. It gives the same response, and works on the left of a model formula.
