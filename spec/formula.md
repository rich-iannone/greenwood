# Formula response contract

The left-hand side of a model formula describes the response by column names and expressions, and
is evaluated against the `data=` given to `fit()`. In R this is native: `coxph(Surv(time, status ==
2) ~ age, data = lung)`. Greenwood's Python side accepts the same left-hand sides as strings, and
`Outcome` is their structured form. Both are evaluated on the frame's own backend (pandas, Polars,
PyArrow, DuckDB, lazy frames) through Narwhals, so they are the portable way to start from a data
frame. `Surv()` and `event_time()` (see [`surv.md`](surv.md) and [`event_time.md`](event_time.md))
are the layer below, which takes values.

| | |
|---|---|
| Reference | R's own evaluation of the formula in a model frame, with `survival::Surv()` (fixtures generated with the versions in `conformance/formula/metadata.json`) |
| Fixtures | [`conformance/formula/`](conformance/formula/) |
| Generator | [`scripts/generate_formula_conformance.R`](../scripts/generate_formula_conformance.R) |
| Python harness | [`python/tests/test_formula_conformance.py`](../python/tests/test_formula_conformance.py), through `Outcome.from_formula(...).bind(data)` on a mapping, pandas, Polars, a Polars lazy frame, PyArrow, and DuckDB |
| R harness | [`r/tests/testthat/test-formula-conformance.R`](../r/tests/testthat/test-formula-conformance.R) |

Each case is a `Surv(...)` left-hand side, the columns it reads (with their R types, so a factor
column is a categorical one on every backend), and the response R gave, or its error, with any
warnings. Regenerate from the repo root, then review the diff in `spec/conformance/formula/`:

```bash
Rscript scripts/generate_formula_conformance.R
```

The generator sorts text in the C locale (see the adaptations below). `event_time(...)` responses
are covered by [`event_time.md`](event_time.md)'s own cases, not here.

## Responses

| Formula | `Outcome` | Built with |
|---|---|---|
| `Surv(time, time2, event, type=, origin=)` | `Outcome.surv(time, time2=None, event=None, type=None, origin=0)` | `Surv()` |
| `event_time(time, status, time_max)` | `Outcome.event_time(time, status, time_max=None)` | `event_time()`, then `as_surv()` |
| (none) | `Outcome.first_event(endpoints, censor_at=None, start=None)` | `first_event()` (Greenwood's own) |

Arguments bind positionally or by name, as in R. `Surv(time, x)` without `event` reads `x` as the
status (R's rule), and an `Outcome` stores it that way, so `Outcome.from_formula("Surv(time, status
== 2)")` equals `Outcome.surv(time="time", event="status == 2")`.

## Expressions

Each argument is one of the following. They mean in Python what they mean in R.

| Expression | Example | Notes |
|---|---|---|
| column name | `time`, `ph.ecog`, `` `Survival time` `` | Backticks quote unusual names in a formula. As an `Outcome` argument, a string that isn't an expression is a column name. |
| comparison | `status == 2`, `status != 0` | Missing (`NA` or `NaN`) compared with anything is missing. A number compared with a string is compared as text (see below). |
| membership | `status %in% c(1, 2)`, `status in (1, 2)`, `status not in (0, 9)` | As in R, `NA %in% x` is `FALSE`. |
| `factor(x, levels, labels)` | `factor(cause, 0:2, c("censor", "pcm", "death"))` | Gives a multi-state status. The first label means censored. See below. |
| `duration(start, end, unit = "days")` | `duration(enroll, exit, unit = "years")` | Greenwood's own: elapsed time between two date columns. |

`c(...)` and integer ranges such as `0:2` are R's vector literals. Nothing else is evaluated: the
Python side parses with `ast` and rejects any other call or operator.

### Numbers as text

Where R compares a number with a string, it writes the number with `as.character()` first. A
double gets 15 significant digits and scientific notation when that is shorter, so `1e5` is
`"1e+05"`, `0.1 + 0.2` is `"0.3"`, and `0.0001` is `"1e-04"`. An integer is written in full, so
`100000L` is `"100000"`. A number written in a formula is a double and a range such as `0:2` is
integer, as in R. In Python, a float column is a double and an integer column is an integer.

### `factor()`

- Values and levels are matched as text, so `0.1 + 0.2` matches the level `0.3`, and a text column
  matches numeric levels.
- Without `levels`, the levels are the distinct values in sorted order: a categorical column's own
  level order (dropping the levels that don't occur), numbers by value, `FALSE` before `TRUE`, and
  text by code point.
- `labels` has one label per level, or a single label that is numbered (`"s"` gives `"s1"`,
  `"s2"`, ...). Any other length is an error: `invalid 'labels'; length 2 should be 1 or 3`.
- Repeated labels merge their levels. With labels, a value takes the label of the first level it
  matches, so duplicated levels are allowed. Without labels they are an error:
  `factor level [3] is duplicated`.
- Values not in `levels` are missing. Numeric labels are written as text.

## Evaluation and missing rows

At `fit()`, every column the response and the covariates use is read from `data`, rows with a
missing value in any of them are dropped once (R's `na.omit`), the expressions are evaluated, and
the response is built. Rows the response itself makes missing (invalid status codes, backwards
intervals) are dropped next. The total is reported as `n_dropped_`. `Outcome.bind(data)` builds the
response without dropping anything, as `Surv()` does.

## Not part of the response

Case weights are an argument of `fit()` (`weights=`, a column name or values), not of the response.

## Python adaptations

| R | Python | Why |
|---|---|---|
| factor column | pandas `Categorical`, Polars `Enum`, Arrow dictionary, DuckDB `ENUM` | Category order plays the role of factor levels. |
| factor of a character column, `factor(x)` | Polars `Categorical` | Its levels are sorted, as for text. A Polars `Categorical` has no declared order (its categories are the order in which its strings were first seen), so the order of the rows would otherwise pick the reference level. |
| `factor()`'s default levels for text, sorted with the locale's collation | sorted by code point | Matches R's C locale on every platform. The fixtures are generated in the C locale. |
| `as.character()` of a double beyond 15 significant digits (such as `123456789012345678`) | Python's exact digits | R's own output for these has changed between versions. |
| `!x`, `TRUE`, `FALSE`, `NA` and other R expressions | not supported | Only the expressions above are parsed. |

## R adaptations

R evaluates the formula itself, so the R package has no expression layer of its own. Its
`factor()` is base R's, which sorts default text levels with the session's collation. Under the C
locale (as in the fixtures and in testthat) that is code-point order, matching Python.
