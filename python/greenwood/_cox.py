"""Cox proportional hazards regression.

`CoxPH` fits the semiparametric proportional-hazards model by maximizing the partial
likelihood with Newton-Raphson, supporting the Efron (default) and Breslow tie corrections and
the exact partial likelihood. An offset (a term with its coefficient fixed at 1) can be added.
It reports coefficients, hazard ratios, model-based standard errors, Wald z-tests, and the
three global tests (likelihood-ratio, Wald, score), all validated to tolerance against R's
`survival::coxph`.

It also provides the baseline (Breslow/Efron) cumulative hazard, survival prediction,
martingale and Schoenfeld residuals, the Grambsch-Therneau proportional-hazards test
(`cox_zph`), and the concordance index, all validated against R.

Stratification (per-stratum baselines with shared coefficients) and the robust (Lin-Wei)
sandwich variance, with optional clustering, are supported. The risk sets use the same
entry/exit convention as the rest of Greenwood, so left truncation and counting-process
data are handled. Shared gamma and log-normal frailty by cluster are available for
right-censored data with Breslow ties.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from scipy.special import gammaln
from scipy.stats import chi2, norm

from ._backends import to_dataframe
from ._outcome import bind_fit_inputs, offset_formula, split_terms
from ._pairs import harrell_pairs, score_ranks
from ._repr import dropped_note
from ._simulate import draw_uniforms, simulation_frame
from ._strata import category_levels, group_order, resolve_strata

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ._outcome import Outcome
    from ._surv import Surv

__all__ = ["CoxPH", "SmoothHRResult", "ZPHResult", "ZPHWindowResult"]

Array = npt.NDArray[Any]


@dataclass(frozen=True)
class ZPHWindowResult:
    """Test results for a single time window within a windowed proportional-hazards test.

    When `cox_zph()` is called with `breaks=`, it partitions events into time windows and
    runs a separate proportional-hazards test in each window. Each `ZPHWindowResult`
    holds the test statistics for one window.

    Attributes
    ----------
    interval
        The half-open time interval `(lower, upper]` that this window covers.
    n_events
        Number of events (Schoenfeld residuals) in this window.
    per_term
        Dictionary mapping each covariate name to `{chisq, df, p_value}` dict.
    global_test
        Dictionary with `{chisq, df, p_value}` for the joint test across all terms.

    Examples
    --------
    Fit a Cox model on the `lung` dataset and run a windowed proportional-hazards test.
    Each element of the `windows` list is a `ZPHWindowResult`:

    ```{python}
    import greenwood as gw

    lung = gw.load_dataset("lung", backend="polars")
    cox = gw.CoxPH().fit("Surv(time, status) ~ age + sex", data=lung)

    zph = cox.cox_zph(breaks=[365])
    zph.windows[0]
    ```

    Inspect the per-term results for the first window:

    ```{python}
    zph.windows[0].per_term
    ```
    """

    interval: tuple[float, float]
    n_events: int
    per_term: dict[str, dict[str, float]]
    global_test: dict[str, float]


@dataclass(frozen=True)
class ZPHResult:
    """Proportional-hazards test results (Grambsch-Therneau).

    A key assumption of the Cox proportional hazards model is that the hazard ratio between
    any two subjects is constant over time (hence "proportional"). When this assumption is
    violated (for example, if a treatment effect diminishes over time) the Cox model may produce
    biased estimates. The Grambsch-Therneau proportional hazards test checks this assumption
    by testing whether scaled residuals are correlated with time.

    `ZPHResult` holds the test results obtained from a fitted Cox model's `cox_zph()` method.
    It provides both per-term tests (one for each covariate) and a global test (jointly across
    all terms). Each test includes a chi-squared test statistic, degrees of freedom, and
    p-value. Results can be printed, accessed via dictionary keys, or exported to pandas/polars/
    pyarrow DataFrames for further analysis or visualization.

    The test uses scaled Schoenfeld residuals, which have a known asymptotic distribution under
    the proportional hazards assumption. Large chi-squared values or small p-values (typically
    p < 0.05) suggest violation of the assumption. When the assumption is violated, stratified
    analysis or time-dependent covariate models may be more appropriate.

    Attributes
    ----------
    transform
        The transformation applied to time when computing the test (e.g., identity, log, rank).
    per_term
        Dictionary mapping each covariate name to `{chisq, df, p_value}` dict.
    global_test
        Dictionary with `{chisq, df, p_value}` for the joint test across all terms.

    Examples
    --------
    A `ZPHResult` comes from a fitted model's `cox_zph` method. Fit a Cox model to the bundled
    `lung` dataset, run the proportional-hazards test, and print the result:

    ```{python}
    import greenwood as gw

    # Load data and fit a Cox model
    lung = gw.load_dataset("lung", backend="polars")
    cox = gw.CoxPH().fit("Surv(time, status) ~ age + sex", data=lung)

    # Run the proportional-hazards test
    zph = cox.cox_zph()
    zph
    ```
    """

    transform: str
    per_term: dict[str, dict[str, float]]
    global_test: dict[str, float]
    windows: list[ZPHWindowResult] | None = None

    def __repr__(self) -> str:
        rows = ", ".join(f"{k}: p={v['p_value']:.4g}" for k, v in self.per_term.items())
        base = (
            f"ZPHResult(transform={self.transform!r}, {rows}, "
            f"GLOBAL p={self.global_test['p_value']:.4g})"
        )
        if self.windows is not None:
            base += f"\n  {len(self.windows)} time windows"
        return base

    def _table_columns(self, *, detail: str = "global") -> dict[str, Any]:
        if detail == "windows" and self.windows is not None:
            rows: list[dict[str, Any]] = []
            for w in self.windows:
                label = f"({w.interval[0]}, {w.interval[1]}]"
                for k, v in w.per_term.items():
                    rows.append({"window": label, "n_events": w.n_events, "term": k, **v})
                rows.append(
                    {"window": label, "n_events": w.n_events, "term": "GLOBAL", **w.global_test}
                )
            if not rows:  # pragma: no cover
                return {}  # pragma: no cover
            column_names = list(rows[0].keys())
            return {name: [row[name] for row in rows] for name in column_names}
        rows = [{"term": k, **v} for k, v in self.per_term.items()]
        rows.append({"term": "GLOBAL", **self.global_test})
        if not rows:  # pragma: no cover
            return {}  # pragma: no cover
        column_names = list(rows[0].keys())
        return {name: [row[name] for row in rows] for name in column_names}

    def to_frame(self, *, detail: str = "global", format: str | None = None) -> Any:
        """Return the test table as a DataFrame.

        Parameters
        ----------
        detail
            Level of detail. `"global"` (default) returns the overall test (one row per term plus
            GLOBAL). `"windows"` returns per-window results when `breaks` was used in `cox_zph()`.
            Falls back to `"global"` when no windows are available.
        format
            Output format: `None` (default), `"pandas"`, `"polars"`, or `"pyarrow"`.

        Returns
        -------
        pandas.DataFrame, polars.DataFrame, or pyarrow.Table
            A table with test statistics. With `detail="windows"`, includes `window` and
            `n_events`{.gd-no-link} columns.

        Examples
        --------
        ```{python}
        import greenwood as gw

        lung = gw.load_dataset("lung", backend="polars")
        cox = gw.CoxPH().fit("Surv(time, status) ~ age + sex", data=lung)
        zph = cox.cox_zph()
        zph.to_frame(format="polars")
        ```
        """
        return to_dataframe(self._table_columns(detail=detail), format=format)


@dataclass(frozen=True)
class SmoothHRResult:
    """Smooth non-linear hazard ratio curve for a continuous covariate.

    Contains the estimated log-hazard ratio (and hazard ratio) as a function of a
    continuous covariate, computed by refitting the Cox model with a B-spline basis
    expansion. The curve shows how the covariate's effect on the hazard varies across its
    range, relative to a reference value.

    Attributes
    ----------
    term
        Name of the covariate whose smooth effect is estimated.
    reference
        Reference value of the covariate. The log-HR is zero at this point.
    grid
        Array of covariate values at which the curve is evaluated.
    log_hr
        Log hazard ratio at each grid point (relative to ``reference``).
    hr
        Hazard ratio at each grid point (``exp(log_hr)``).
    log_hr_lower
        Lower confidence bound on the log-HR.
    log_hr_upper
        Upper confidence bound on the log-HR.
    hr_lower
        Lower confidence bound on the HR (``exp(log_hr_lower)``).
    hr_upper
        Upper confidence bound on the HR (``exp(log_hr_upper)``).
    df
        Degrees of freedom of the spline (number of basis functions).
    knots
        Interior knot positions used for the B-spline basis.
    adjustment
        Dictionary of covariate names and the values they were held at.

    Examples
    --------
    Estimate a smooth hazard ratio curve for age from a Cox model fit on the `lung`
    dataset. The curve shows how the hazard changes across the range of age, relative
    to the median:

    ```{python}
    import greenwood as gw

    lung = gw.load_dataset("lung", backend="polars")
    cox = gw.CoxPH().fit("Surv(time, status) ~ age + sex", data=lung)

    shr = cox.smooth_hr(term="age")
    shr
    ```

    Convert the curve to a DataFrame on the hazard-ratio scale:

    ```{python}
    shr.to_frame(scale="hr", format="polars")
    ```
    """

    term: str
    reference: float
    grid: Array
    log_hr: Array
    hr: Array
    log_hr_lower: Array
    log_hr_upper: Array
    hr_lower: Array
    hr_upper: Array
    df: int
    knots: Array
    adjustment: dict[str, float]

    def __repr__(self) -> str:
        return (
            f"SmoothHRResult(term={self.term!r}, reference={self.reference}, "
            f"df={self.df}, grid={len(self.grid)} points)"
        )

    def _table_columns(self, *, scale: str = "log_hr") -> dict[str, Any]:
        if scale == "hr":
            return {
                self.term: self.grid.tolist(),
                "hr": self.hr.tolist(),
                "hr_lower": self.hr_lower.tolist(),
                "hr_upper": self.hr_upper.tolist(),
            }
        return {
            self.term: self.grid.tolist(),
            "log_hr": self.log_hr.tolist(),
            "log_hr_lower": self.log_hr_lower.tolist(),
            "log_hr_upper": self.log_hr_upper.tolist(),
        }

    def to_frame(self, *, scale: str = "log_hr", format: str | None = None) -> Any:
        """Return the smooth curve as a DataFrame.

        Parameters
        ----------
        scale
            `"log_hr"` (the default) returns log hazard ratios and confidence bounds.
            `"hr"` returns hazard ratios (exponentiated).
        format
            Output format: `None` (default), `"pandas"`, `"polars"`, or `"pyarrow"`.

        Returns
        -------
        `pandas.DataFrame`, `polars.DataFrame`, or `pyarrow.Table`

        Examples
        --------
        Export the smooth hazard ratio curve on the log-HR scale (the default):

        ```{python}
        import greenwood as gw

        lung = gw.load_dataset("lung", backend="polars")
        cox = gw.CoxPH().fit("Surv(time, status) ~ age + sex", data=lung)

        shr = cox.smooth_hr(term="age")
        shr.to_frame(format="polars")
        ```

        Switch to the exponentiated hazard-ratio scale:

        ```{python}
        shr.to_frame(scale="hr", format="polars")
        ```
        """
        return to_dataframe(self._table_columns(scale=scale), format=format)


_TIES = frozenset({"efron", "breslow", "exact"})

# The residuals that come from the score of each row. The exact partial likelihood has no
# per-row decomposition of its score, so a fit with `ties="exact"` doesn't have them.
_SCORE_RESIDUALS = frozenset({"score", "schoenfeld", "scaledsch", "dfbeta", "dfbetas", "leverage"})


def _check_exact_weights(weight: Array | None) -> None:
    if weight is not None and np.any(weight != 1.0):
        raise ValueError(
            'ties="exact" doesn\'t support case weights. Use ties="efron" or ties="breslow".'
        )


def _quote_dotted(formula: str, columns: Iterable[str]) -> str:
    """Quote dotted column names such as `meal.cal` in a formula, so formulaic can evaluate them.

    Inside an expression, formulaic reads `meal.cal` as attribute access on `meal`. A quoted
    name is looked up as a column. Text already inside quotes or backticks is left alone.
    """
    names = sorted((c for c in columns if "." in c), key=len, reverse=True)
    if not names:
        return formula
    pattern = re.compile(
        r"(?<![\w.])(" + "|".join(re.escape(name) for name in names) + r")(?![\w.])"
    )
    segments = re.split(r"(`[^`]*`|'[^']*'|\"[^\"]*\")", formula)
    return "".join(
        segment if segment[:1] in ("`", "'", '"') else pattern.sub(r"`\1`", segment)
        for segment in segments
    )


def _unquote(name: str) -> str:
    """A formulaic column or term name without the backticks `_quote_dotted()` added."""
    return name.replace("`", "")


def _r_power(formula: str) -> str:
    """Write R's `^` inside a call, such as `I(age^2)` or `log(x^2)`, as Python's `**`.

    formulaic evaluates a call's arguments as Python, where `^` is a bitwise XOR. Between terms,
    as in `(a + b)^2`, it's left alone, since formulaic reads it as R's interaction power.
    """
    out: list[str] = []
    calls: list[bool] = []  # one entry per open parenthesis: whether it opens a call
    quote: str | None = None
    previous = ""
    for char in formula:
        if quote is not None:
            if char == quote:
                quote = None
        elif char in "'\"`":
            quote = char
        elif char == "(":
            calls.append(previous.isalnum() or previous in "_.`")
        elif char == ")" and calls:
            calls.pop()
        elif char == "^" and any(calls):
            out.append("**")
            previous = "*"
            continue
        out.append(char)
        if not char.isspace():
            previous = char
    return "".join(out)


def _offset_values(offset: Any, data: Any, n: int) -> tuple[Array, DesignSpec | None]:
    """Each row's offset, and the spec that rebuilds it for new rows.

    `offset` is a formula of `I()` terms (from `offset()` terms or a string given as `offset=`),
    whose columns are summed, or the values themselves, which can't be rebuilt (the spec is
    `None`).
    """
    from ._ingest import as_1d

    if isinstance(offset, str):
        if data is None:
            raise ValueError("An offset given as an expression needs `data=`.")
        frame = _to_pandas(data)
        formula = _quote_dotted(offset, [str(c) for c in frame.columns])
        x, names, spec = _formula_design_spec(formula, frame)
        # A repeated term counts once (formulaic drops the duplicate), and a categorical term
        # shows up as `I(g)[T.level]` columns.
        if not names or any(not name.endswith(")") for name in names):
            raise ValueError(f"The offset `{offset}` must be numeric.")
        return x.sum(axis=1), spec
    values = np.asarray(as_1d(offset), dtype=float)
    if values.shape[0] != n:
        raise ValueError(f"`offset` has {values.shape[0]} values, but the response has {n} rows.")
    return values, None


def _missing_mask(labels: Array) -> Array:
    """Boolean mask of missing entries (None or NaN) in an object array."""
    return np.array([v is None or (isinstance(v, float) and v != v) for v in labels], dtype=bool)


def _to_labels(values: Any, n: int, name: str) -> Array:
    """Coerce group labels (Narwhals series, array, or sequence) to a length-`n` array."""
    from ._ingest import to_1d_array as _to_1d_array

    labels = _to_1d_array(values, dtype=object)
    if labels.shape[0] != n:
        raise ValueError(f"`{name}` must have the same length as the response ({n}).")
    return labels


def _newdata_strata(strata: Any, n: int, known: Iterable[Any]) -> list[Any]:
    """The stratum of each of `n` new rows, checked against the strata seen at fit time."""
    if strata is None:
        raise ValueError(
            "strata= is required when predicting from a stratified model with newdata."
        )
    labels = _to_labels(strata, n, "strata")
    if _missing_mask(labels).any():
        raise ValueError(
            "strata= has missing labels. Give each row of `newdata` a stratum seen at fit time."
        )
    unknown = set(labels.tolist()) - set(known)
    if unknown:
        # The labels can mix types, so they're sorted by their text.
        raise ValueError(
            f"strata= contains labels not seen at fit time: {sorted(unknown, key=str)}"
        )
    return list(labels)


def _formula_design_spec(formula: str, data: Any) -> tuple[Array, list[str], DesignSpec]:
    """Build a design matrix from a Wilkinson formula (right-hand side) via formulaic.

    `formula` is the right-hand side only (no `~`), for example `"age + sex + ph.ecog"`,
    `"age + C(celltype)"`, or `"age * sex"`. The intercept column that formulaic adds is dropped,
    so the result matches the no-intercept design the models expect (an AFT adds its own intercept).
    Missing values are preserved so the caller's complete-case handling drops the same rows as the
    response. The returned `DesignSpec` keeps formulaic's model spec for `predict()`.
    """
    try:
        from formulaic import model_matrix  # pyright: ignore[reportMissingImports]
    except ImportError as error:  # pragma: no cover
        raise ImportError(
            "A formula requires the `formulaic` package. Install it with "
            "`pip install greenwood[formula]`."
        ) from error
    if data is None:
        raise ValueError("A formula string requires the `data` argument.")
    frame = _to_pandas(data)
    formula = _r_power(_quote_dotted(formula, [str(c) for c in frame.columns]))
    matrix = model_matrix(f"~ {formula}", frame, na_action="ignore")
    matrix.columns = [_unquote(str(c)) for c in matrix.columns]
    names = [c for c in matrix.columns if c != "Intercept"]
    if not names:
        raise ValueError("The formula produced no covariates.")
    used = _formula_source_columns(formula, matrix.model_spec, [str(c) for c in frame.columns])
    spec = DesignSpec(
        kind="formula", names=tuple(names), columns=tuple(used), model_spec=matrix.model_spec
    )
    x = np.asarray(matrix[names].to_numpy(), dtype=float)
    return _blank_missing_rows(x, frame, used), list(names), spec


def _formula_source_columns(formula: str, model_spec: Any, available: list[str]) -> list[str]:
    """The data columns a formula reads, including dotted R names such as `ph.ecog`."""
    from ._outcome import _formula_columns  # pyright: ignore[reportPrivateUsage]

    found = _formula_columns(formula, available)
    if found is not None:
        return found
    variables = {str(v) for v in getattr(model_spec, "required_variables", set())}
    return [c for c in available if c in variables]


def _blank_missing_rows(x: Array, frame: Any, columns: tuple[str, ...] | list[str]) -> Array:
    """Set a design row to NaN when any source column is missing in it.

    formulaic codes a missing category as all-zero dummies, which would silently treat the row as
    the reference level. Marking the row NaN lets the models' complete-case step drop it instead,
    as it does for a missing numeric value.
    """
    from ._ingest import as_1d, missing_mask

    missing = np.zeros(x.shape[0], dtype=bool)
    for name in columns:
        if name in frame.columns:
            missing |= missing_mask(as_1d(frame[name].to_numpy()))
    if missing.any():
        x = x.copy()
        x[missing] = np.nan
    return x


def _to_pandas(data: Any) -> Any:
    """Normalize any backend (pandas, Polars, PyArrow, DuckDB, lazy frames) to pandas.

    A Polars `Categorical` column becomes text, so formulaic sorts its levels as R's `factor()`
    does. Converted as it is, it would keep the order in which the session first saw its strings.
    A pandas `Categorical`, a Polars `Enum`, and an Arrow dictionary keep their declared levels.
    """
    import narwhals as nw  # pyright: ignore[reportMissingImports]  # installed + typed; pyright quirk

    frame: Any = nw.from_native(data)
    if isinstance(frame, nw.LazyFrame):
        frame = frame.collect()
    if frame.implementation.is_polars():
        undeclared = [name for name, dtype in frame.schema.items() if dtype == nw.Categorical]
        if undeclared:
            frame = frame.with_columns(nw.col(*undeclared).cast(nw.String))
    return frame.to_pandas()


@dataclass(frozen=True)
class DesignSpec:
    """How a model's covariate design was built, so `predict()` can rebuild it from new data.

    Recorded at fit time. For a data frame of covariates it keeps the source column names and the
    levels of each non-numeric column. For a formula it keeps formulaic's model spec. Either way,
    `transform()` can then build the same design from any frame that holds those columns: extra
    columns are ignored, columns are matched by name rather than position, and categorical columns
    are coded with the levels seen at fit time. Array designs pass through unchanged.
    """

    kind: str
    names: tuple[str, ...]
    columns: tuple[str, ...] = ()
    levels: tuple[tuple[Any, ...] | None, ...] = ()
    model_spec: Any = field(default=None, compare=False)

    def transform(self, newdata: Any, data: Any = None) -> Array:
        """Build the fitted design from `newdata` (a frame, an array, or a formula with `data`)."""
        if isinstance(newdata, str):
            if self.kind == "formula" and data is not None:
                newdata = data
            else:
                return self._check_width(_design_matrix(newdata, data)[0])
        if isinstance(newdata, np.ndarray):
            x = np.asarray(newdata, dtype=float)
            if x.ndim != 2:
                raise ValueError("A covariate array must be 2-D (n_obs x n_features).")
            return self._check_width(x)
        if self.kind == "array":
            return self._check_width(_design_matrix(newdata)[0])
        if self.kind == "formula":
            frame = _to_pandas(newdata)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                matrix = self.model_spec.get_model_matrix(frame, na_action="ignore")
            matrix.columns = [_unquote(str(c)) for c in matrix.columns]
            for warning in caught:
                message = str(warning.message)
                if "outside of the nominated levels" not in message:
                    warnings.warn(warning.message, warning.category, stacklevel=2)
                    continue
                # A missing value is reported as an unseen `nan` / `None` category. That row is
                # blanked below, so only a genuinely new level is a problem.
                reported = re.search(r"\{(.*)\}", message)
                tokens = {t.strip() for t in reported.group(1).split(",")} if reported else {"?"}
                new = tokens - {"nan", "None", "<NA>", "NaT", ""}
                if new:
                    raise ValueError(
                        f"`newdata` has categorical level(s) {sorted(new)} that were not present "
                        "when the model was fit."
                    )
            x = np.asarray(matrix[list(self.names)].to_numpy(), dtype=float)
            return _blank_missing_rows(x, frame, self.columns)
        return self._frame_design(newdata)

    def terms(self) -> list[tuple[str, list[int]]]:
        """Each term's label and its columns in the design, in the design's order.

        A formula's terms are formulaic's, so a factor or an interaction can span several columns.
        A data frame's terms are its columns, each non-numeric one spanning its dummy columns. An
        array's terms are its columns.
        """
        if self.kind == "formula":
            names = list(self.names)
            columns = [_unquote(str(c)) for c in self.model_spec.column_names]
            out: list[tuple[str, list[int]]] = []
            for term, indices in self.model_spec.term_indices.items():
                cols = [names.index(columns[i]) for i in indices if columns[i] in names]
                if cols:
                    out.append((_unquote(str(term)), cols))
            return out
        if self.kind == "frame":
            out = []
            start = 0
            for name, levels in zip(self.columns, self.levels, strict=True):
                width = 1 if levels is None else len(levels) - 1
                if width > 0:
                    out.append((name, list(range(start, start + width))))
                start += width
            return out
        return [(name, [j]) for j, name in enumerate(self.names)]

    def _check_width(self, x: Array) -> Array:
        if x.shape[1] != len(self.names):
            raise ValueError(
                f"`newdata` gives {x.shape[1]} covariate column(s), but the model was fit with "
                f"{len(self.names)}: {list(self.names)}."
            )
        return x

    def _frame_design(self, newdata: Any) -> Array:
        import narwhals as nw  # pyright: ignore[reportMissingImports]  # installed + typed; pyright quirk

        from ._ingest import as_1d, missing_mask, select_columns

        frame: Any = nw.from_native(newdata)
        available = [str(c) for c in frame.collect_schema().names()]
        missing = [c for c in self.columns if c not in available]
        if missing:
            raise ValueError(
                f"`newdata` is missing the column(s) {missing} that the model was fit with. It "
                f"needs every covariate column ({list(self.columns)}), and other columns are "
                "ignored."
            )
        eager = select_columns(frame, list(self.columns))
        out: list[Array] = []
        for name, levels in zip(self.columns, self.levels, strict=True):
            values = eager.get_column(name).to_numpy()
            if levels is None:
                out.append(np.asarray(values, dtype=float))
                continue
            missing = missing_mask(as_1d(values))
            seen = {v for v, m in zip(values.tolist(), missing, strict=True) if not m}
            unseen = sorted(str(v) for v in seen - set(levels))
            if unseen:
                raise ValueError(
                    f"Column {name!r} in `newdata` has level(s) {unseen} that were not present "
                    f"when the model was fit (known levels: {[str(v) for v in levels]})."
                )
            out += _dummies(values, levels, missing)
        return np.column_stack(out)


def _design_matrix(covariates: Any, data: Any = None) -> tuple[Array, list[str]]:
    """Build a numeric design matrix and term names from covariates.

    Accepts a right-hand-side formula string (with `data`), a 2-D NumPy array, or any
    Narwhals-compatible dataframe. Numeric columns pass through. Categorical and other
    non-numeric columns are treatment-coded (drop-first dummies) with names like
    `celltypesmallcell`. The levels are a categorical's declared ones that occur, in their order,
    and otherwise the sorted values.
    """
    x, names, _ = _design_matrix_spec(covariates, data)
    return x, names


def _dummies(values: Array, levels: tuple[Any, ...], missing: Array) -> list[Array]:
    """Treatment-coded (drop-first) dummy columns, NaN where the value is missing."""
    out: list[Array] = []
    for level in levels[1:]:  # the first level is the reference
        column = (values == level).astype(float)
        column[missing] = np.nan
        out.append(column)
    return out


def _design_matrix_spec(covariates: Any, data: Any = None) -> tuple[Array, list[str], DesignSpec]:
    """Like `_design_matrix()`, and also return the `DesignSpec` that `predict()` reuses."""
    from ._ingest import as_1d, missing_mask

    if isinstance(covariates, str):
        return _formula_design_spec(covariates, data)
    if isinstance(covariates, np.ndarray):
        x = np.asarray(covariates, dtype=float)
        if x.ndim != 2:
            raise ValueError("A covariate array must be 2-D (n_obs x n_features).")
        names = [f"x{i}" for i in range(x.shape[1])]
        return x, names, DesignSpec(kind="array", names=tuple(names))

    import narwhals as nw  # pyright: ignore[reportMissingImports]  # installed + typed; pyright quirk

    frame = nw.from_native(covariates, eager_only=True)
    columns: list[Array] = []
    names = []
    sources: list[str] = []
    source_levels: list[tuple[Any, ...] | None] = []
    for name in frame.columns:
        values = frame[name].to_numpy()
        declared = category_levels(frame[name].to_native())
        sources.append(name)
        if declared is None and values.dtype.kind in "iufb":
            columns.append(values.astype(float))
            names.append(name)
            source_levels.append(None)
        else:
            missing = missing_mask(as_1d(values))
            # A categorical's declared levels come first, so its first level is the reference.
            kept = [v for v, m in zip(values.tolist(), missing, strict=True) if not m]
            levels = group_order(np.array(kept, dtype=object), declared)
            source_levels.append(tuple(levels))
            columns += _dummies(values, tuple(levels), missing)
            names += [f"{name}{level}" for level in levels[1:]]
    if not columns:
        raise ValueError("No covariates found.")
    spec = DesignSpec(
        kind="frame", names=tuple(names), columns=tuple(sources), levels=tuple(source_levels)
    )
    return np.column_stack(columns), names, spec


def _cox_concordance(
    lp: Array,
    entry: Array,
    exit_: Array,
    event: Array,
    weight: Array,
    strata_groups: list[tuple[Array, Array]],
    cluster_labels: Array | None,
) -> tuple[float, float]:
    """Harrell's concordance of the linear predictor, with its infinitesimal-jackknife SE.

    A pair is comparable when one member has an event at a time the other is still at risk (a
    member censored at that time counts as at risk). Pairs with events at the same time are not
    compared. A higher linear predictor for the member with the event is concordant, and ties in
    the linear predictor count half. Pairs are weighted by the product of their case weights, and
    only pairs within a stratum are compared.
    """
    rank, _ = score_ranks(lp)
    influence = np.zeros((lp.shape[0], 3))
    counts = np.zeros(3)
    for members, _ in strata_groups:
        group_counts, group_influence = harrell_pairs(
            rank[members], entry[members], exit_[members], event[members], weight[members]
        )
        counts += group_counts
        influence[members] = group_influence
    pairs = float(counts.sum())
    if pairs == 0:
        return float("nan"), float("nan")
    somers = (counts[0] - counts[1]) / pairs
    dfbeta = weight * (
        (influence[:, 0] - influence[:, 1]) / pairs - somers / pairs * influence.sum(1)
    )
    if cluster_labels is not None:
        labels = cluster_labels.tolist()
        levels = {level: k for k, level in enumerate(dict.fromkeys(labels))}
        dfbeta = np.bincount([levels[label] for label in labels], weights=dfbeta)
    return float((somers + 1.0) / 2.0), float(np.sqrt(np.sum(dfbeta**2) / 4.0))


def _zph_test(
    residuals: list[Array],
    covariances: list[Array],
    centered_g: Array,
    term_names: list[str],
    df: int,
) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    """Grambsch-Therneau chi-square test from Schoenfeld residuals and transformed time."""
    p = len(term_names)
    u = np.zeros(p)
    a = np.zeros((p, p))
    c = np.zeros((p, p))
    b = np.zeros((p, p))
    for k in range(len(residuals)):
        gc = centered_g[k]
        v = covariances[k]
        u += gc * residuals[k]
        a += gc * gc * v
        c += gc * v
        b += v
    var = a - c @ np.linalg.solve(b, c)

    per_term: dict[str, dict[str, float]] = {}
    for j, name in enumerate(term_names):
        stat = float(u[j] ** 2 / var[j, j])
        per_term[name] = {"chisq": stat, "df": 1, "p_value": float(chi2.sf(stat, 1))}
    global_stat = float(u @ np.linalg.solve(var, u))
    global_test = {
        "chisq": global_stat,
        "df": df,
        "p_value": float(chi2.sf(global_stat, df)),
    }
    return per_term, global_test


def _cox_terms(
    beta: Array,
    x: Array,
    entry: Array,
    exit_: Array,
    event: Array,
    weight: Array,
    strata_groups: list[tuple[Array, Array]],
    ties: str,
    risk_multiplier: Array | None = None,
    event_offset: Array | None = None,
) -> tuple[float, Array, Array]:
    """Partial log-likelihood, gradient, and observed information at `beta`.

    `strata_groups=` is a list of `(member_index, event_times)` pairs; risk sets are confined to a
    stratum, and the terms are summed across strata (the coefficients are shared). An unstratified
    model is a single group.

    Risk-set aggregates (s0, s1, s2) are computed via reverse cumulative sums over subjects sorted
    by exit time, replacing the naive O(n) boolean scan at each event time with an O(1) lookup.
    Late-entry corrections subtract not-yet-at-risk contributions via a forward scan over entry
    times. Dying-subject groups are precomputed via argsort so the inner loop does no O(n) scans.
    """
    p = beta.shape[0]
    loglik = 0.0
    grad = np.zeros(p)
    info = np.zeros((p, p))

    for members, event_times in strata_groups:
        xs = x[members]
        es = entry[members]
        xx = exit_[members]
        ev = event[members]
        ws = weight[members]
        rm = None if risk_multiplier is None else risk_multiplier[members]
        eo = None if event_offset is None else event_offset[members]
        eta = xs @ beta

        has_late_entry = bool(np.any(es > 0))

        # Sort subjects by exit time (ascending). Reverse cumsums give risk-set aggregates.
        order = np.argsort(xx, kind="mergesort")
        xx_s = xx[order]
        xs_s = xs[order]
        ws_s = ws[order]

        max_eta = float(eta.max()) if len(eta) > 0 else 0.0
        raw_risk = np.exp(eta[order] - max_eta)
        if rm is not None:
            raw_risk = raw_risk * rm[order]
        wrisk = raw_risk * ws_s

        # Reverse cumsums: rcs0[j] = sum_{i>=j} wrisk[i]
        rcs0 = np.cumsum(wrisk[::-1])[::-1].copy()
        wrx = xs_s * wrisk[:, None]
        rcs1 = np.cumsum(wrx[::-1], axis=0)[::-1].copy()
        wrx2_flat = (xs_s[:, :, None] * wrx[:, None, :]).reshape(-1, p * p)
        rcs2_flat = np.cumsum(wrx2_flat[::-1], axis=0)[::-1].copy()

        entry_vals = np.empty(0)
        ecs0 = np.empty(0)
        ecs1 = np.empty((0, p))
        ecs2 = np.empty((0, p * p))
        if has_late_entry:
            es_ord = es[order]
            entry_order = np.argsort(es_ord, kind="mergesort")
            entry_vals = es_ord[entry_order]
            e_wrisk = wrisk[entry_order]
            e_wrx = wrx[entry_order]
            e_wrx2 = wrx2_flat[entry_order]
            ecs0 = np.cumsum(e_wrisk)
            ecs1 = np.cumsum(e_wrx, axis=0)
            ecs2 = np.cumsum(e_wrx2, axis=0)

        n_s = len(xx_s)
        K = len(event_times)
        exit_idx = np.searchsorted(xx_s, event_times, side="left")

        # Precompute dying-subject index groups: for each event time, the indices into
        # the stratum-local arrays (xs, ws, eta, etc.) of subjects who die at that time.
        event_mask = ev.astype(bool)
        die_times = xx[event_mask]
        die_local = np.nonzero(event_mask)[0]
        die_order = np.argsort(die_times, kind="mergesort")
        die_times_sorted = die_times[die_order]
        die_local_sorted = die_local[die_order]
        die_boundaries = np.searchsorted(die_times_sorted, event_times, side="left")
        die_boundaries_r = np.searchsorted(die_times_sorted, event_times, side="right")

        for k in range(K):
            j = exit_idx[k]
            s0 = float(rcs0[j]) if j < n_s else 0.0
            s1 = rcs1[j].copy() if j < n_s else np.zeros(p)
            s2 = rcs2_flat[j].copy().reshape(p, p) if j < n_s else np.zeros((p, p))

            if has_late_entry:
                t = event_times[k]
                cut = np.searchsorted(entry_vals, t, side="left")
                if cut < len(entry_vals):
                    tail_s0 = float(ecs0[-1]) - (float(ecs0[cut - 1]) if cut > 0 else 0.0)
                    tail_s1 = ecs1[-1] - (ecs1[cut - 1] if cut > 0 else 0.0)
                    tail_s2 = ecs2[-1] - (ecs2[cut - 1] if cut > 0 else 0.0)
                    s0 -= tail_s0
                    s1 -= tail_s1
                    s2 -= tail_s2.reshape(p, p)

            d_idx = die_local_sorted[die_boundaries[k] : die_boundaries_r[k]]
            w_d = ws[d_idx]
            deta = eta[d_idx]
            event_lp = deta if eo is None else deta + eo[d_idx]
            loglik += float((w_d * event_lp).sum())
            grad += (xs[d_idx] * w_d[:, None]).sum(axis=0)

            if ties == "breslow" or (ties == "exact" and len(d_idx) == 1):
                d_weight = float(w_d.sum())
                loglik -= d_weight * (max_eta + np.log(s0))
                z1 = s1 / s0
                grad -= d_weight * z1
                info += d_weight * (s2 / s0 - np.outer(z1, z1))
            elif ties == "exact":
                # The weights are all 1, so the risk-set sums aren't needed: the exact terms
                # are built from the rows at risk themselves.
                t = event_times[k]
                at_risk = (xx >= t) & (es < t) if has_late_entry else xx >= t
                local_risk = np.exp(eta[at_risk] - max_eta)
                if rm is not None:
                    local_risk = local_risk * rm[at_risk]
                log_b, z1, cov = _exact_tie_terms(local_risk, xs[at_risk], len(d_idx))
                loglik -= len(d_idx) * max_eta + log_b
                grad -= z1
                info += cov
            else:  # efron
                dx = xs[d_idx]
                dr = np.exp(deta - max_eta)
                if rm is not None:
                    dr = dr * rm[d_idx]
                dw = w_d
                d0 = (dr * dw).sum()
                d1 = dx.T @ (dr * dw)
                d2 = (dx * (dr * dw)[:, None]).T @ dx
                m = len(d_idx)
                # Each of the m tied deaths carries the mean of their weights, so the terms add
                # up to the total death weight, as in the Breslow branch.
                mean_w = float(dw.sum()) / m
                for tie in range(m):
                    f = tie / m
                    denom = s0 - f * d0
                    z1 = (s1 - f * d1) / denom
                    z2 = (s2 - f * d2) / denom
                    loglik -= mean_w * float(max_eta + np.log(denom))
                    grad -= mean_w * z1
                    info += mean_w * (z2 - np.outer(z1, z1))

    return loglik, grad, info


def _exact_tie_terms(risk: Array, x: Array, d: int) -> tuple[float, Array, Array]:
    """The exact partial likelihood's terms for `d` tied deaths among the rows at risk.

    The likelihood of the deaths is their risks' product over B, the sum of that product over
    every way of choosing `d` of the rows at risk. Returns log B, the gradient of log B (a mean
    of the covariates), and its Hessian. B and its first and second derivatives (D and D2) are
    built one subset size at a time by the recursion of Gail et al. (1981): the sums over the
    first m rows are B_k(m) = B_k(m - 1) + r_m B_{k-1}(m - 1), and likewise for D and D2. Each
    size's sums are rescaled by its total, so they stay in floating-point range.
    """
    n, p = x.shape
    b = np.ones(n + 1)
    db = np.zeros((n + 1, p))
    d2b = np.zeros((n + 1, p, p))
    outer = x[:, :, None] * x[:, None, :]
    log_scale = 0.0
    for _ in range(d):
        prev_b, prev_db, prev_d2b = b[:-1], db[:-1], d2b[:-1]
        step_b = risk * prev_b
        step_db = risk[:, None] * (prev_db + x * prev_b[:, None])
        step_d2b = risk[:, None, None] * (
            prev_d2b
            + x[:, :, None] * prev_db[:, None, :]
            + prev_db[:, :, None] * x[:, None, :]
            + outer * prev_b[:, None, None]
        )
        scale = float(step_b.sum())
        log_scale += np.log(scale)
        b = np.concatenate([[0.0], np.cumsum(step_b)]) / scale
        db = np.concatenate([np.zeros((1, p)), np.cumsum(step_db, axis=0)]) / scale
        d2b = np.concatenate([np.zeros((1, p, p)), np.cumsum(step_d2b, axis=0)]) / scale
    # After rescaling, B over all the rows is 1.
    mean = db[-1]
    return float(log_scale), mean, d2b[-1] - np.outer(mean, mean)


def _newton_optimize(
    terms: Any, p: int, max_iter: int, tol: float
) -> tuple[Array, float, float, Array, Array, Array]:
    beta = np.zeros(p)
    loglik_null, grad0, info0 = terms(beta)
    loglik = loglik_null
    for _ in range(max_iter):
        _, grad, info = terms(beta)
        step = np.linalg.solve(info, grad)
        # Newton with step-halving to guarantee the likelihood increases.
        halving = 0
        while True:
            candidate = beta + step
            new_loglik, _, _ = terms(candidate)
            if new_loglik >= loglik - 1e-12 or halving >= 20:
                break
            step = step / 2.0  # pragma: no cover
            halving += 1  # pragma: no cover
        converged = abs(new_loglik - loglik) <= tol * (abs(new_loglik) + tol)
        beta, loglik = candidate, new_loglik
        if converged:
            break
    _, _, info = terms(beta)
    return beta, float(loglik), float(loglik_null), grad0, info0, info


def _breslow_cumhaz(
    entry: Array,
    exit_: Array,
    event: Array,
    weight: Array,
    eta: Array,
    risk_multiplier: Array,
) -> tuple[Array, Array]:
    event_times, at = np.unique(exit_[event], return_inverse=True)
    s0 = _at_risk_sums(entry, exit_, np.exp(eta) * weight * risk_multiplier, event_times)
    dw = np.bincount(at, weights=weight[event], minlength=event_times.size)
    return event_times, np.cumsum(dw / s0)


def _at_risk_sums(entry: Array, exit_: Array, values: Array, times: Array) -> Array:
    """Sum `values` over the rows at risk (entry < t <= exit) at each of the sorted `times`.

    The rows with exit >= t, less those with entry >= t (who enter later), are the rows at risk.
    Both come from cumulative sums over rows sorted by the time, so the cost is O(n log n).
    Integer values give exact integer sums.
    """

    def from_time(key: Array) -> Array:
        order = np.argsort(key, kind="stable")
        tail = np.cumsum(values[order][::-1], axis=0)[::-1]
        tail = np.concatenate([tail, np.zeros((1, *values.shape[1:]), dtype=tail.dtype)])
        return tail[np.searchsorted(key[order], times, side="left")]

    return from_time(exit_) - from_time(entry)


def _gamma_profile_loglik(theta: float, d: Array, h: Array) -> float:
    inv = 1.0 / theta
    return float(
        np.sum(gammaln(d + inv) - gammaln(inv) + inv * np.log(inv) - (d + inv) * np.log(inv + h))
    )


def _lognormal_frailty_fit(
    x: Array,
    entry: Array,
    exit_: Array,
    event: Array,
    weight: Array,
    strata_groups: list[tuple[Array, Array]],
    cluster_index: Array,
    K: int,
    p: int,
    sigma2_init: float,
    max_outer_iter: int,
    max_inner_iter: int,
    tol: float,
) -> tuple[Array, Array, float, float, float, Array, Array, Array]:
    """Fit log-normal shared frailty via penalized partial likelihood and REML.

    The model is h(t|x,u) = h0(t) exp(x'beta + u_cluster) with u_i ~ N(0, sigma^2). Joint
    optimization over (beta, u) at fixed sigma^2, then REML update for sigma^2.
    """
    n = x.shape[0]

    # Cluster indicator matrix Z: (n, K) (one column per cluster)
    Z = np.zeros((n, K))
    for j in range(K):
        Z[cluster_index == j, j] = 1.0
    x_aug = np.hstack([x, Z])  # (n, p+K)

    theta = np.zeros(p + K)
    sigma2 = sigma2_init
    loglik = -np.inf
    info_aug = np.eye(p + K)

    for _outer in range(max_outer_iter):
        theta_prev = theta.copy()
        sigma2_prev = sigma2
        _s2 = sigma2  # captured in closure below

        def _ppl(th: Array, s2: float = _s2) -> tuple[float, Array, Array]:
            u_th = th[p:]
            ll, g, h = _cox_terms(th, x_aug, entry, exit_, event, weight, strata_groups, "breslow")
            ll -= 0.5 / s2 * float(np.dot(u_th, u_th))
            g = g.copy()
            g[p:] -= u_th / s2
            h = h.copy()
            h[p:, p:] += np.eye(K) / s2
            return ll, g, h

        # Inner warm-start Newton-Raphson
        loglik_inner_prev = -np.inf
        for _ in range(max_inner_iter):
            ll, grad, info = _ppl(theta)
            step = np.linalg.solve(info, grad)
            halving = 0
            while True:
                candidate = theta + step
                new_ll, _, _ = _ppl(candidate)
                if new_ll >= ll - 1e-12 or halving >= 20:
                    break
                step /= 2.0
                halving += 1  # pragma: no cover
            inner_converged = abs(new_ll - loglik_inner_prev) <= tol * (abs(new_ll) + tol)
            theta, loglik_inner_prev = candidate, new_ll
            if inner_converged:
                break
        loglik = loglik_inner_prev
        _, _, info_aug = _ppl(theta)

        # REML update for sigma^2: E[||u||^2] / K using Laplace posterior
        u = theta[p:]
        H_uu = info_aug[p:, p:]
        try:
            H_uu_inv = np.linalg.inv(H_uu)
            trace_term = float(np.trace(H_uu_inv))
        except np.linalg.LinAlgError:
            trace_term = float(K) * sigma2  # fallback
        sigma2 = max((float(np.dot(u, u)) + trace_term) / K, 1e-8)

        # Outer convergence
        param_change = float(np.max(np.abs(theta - theta_prev)))
        sigma2_change = abs(sigma2 - sigma2_prev)
        if param_change <= tol and sigma2_change <= tol * (abs(sigma2) + tol):
            break

    # Final evaluation at converged sigma2 for null (beta=u=0) statistics.
    # Inline rather than calling _ppl (which is loop-local) to keep the binding unambiguous.
    loglik_null, grad0_aug, info0_aug = _cox_terms(
        np.zeros(p + K), x_aug, entry, exit_, event, weight, strata_groups, "breslow"
    )
    grad0_aug = grad0_aug.copy()
    info0_aug = info0_aug.copy()
    info0_aug[p:, p:] += np.eye(K) / sigma2

    return (
        theta[:p].copy(),
        theta[p:].copy(),
        sigma2,
        loglik,
        float(loglik_null),
        info_aug,
        grad0_aug,
        info0_aug,
    )


class CoxPH:
    r"""Cox proportional hazards model.

    The Cox proportional hazards model is the most widely used regression method for survival
    data. It models the hazard (instantaneous risk of an event) as a multiplicative function
    of covariates: $h(t \mid x) = h_0(t) \exp(\beta^\top x)$. The model is semi-parametric:
    the baseline hazard $h_0(t)$ is left unspecified (estimated non-parametrically), while
    covariate effects are estimated parametrically through the log-hazard-ratio coefficients
    $\beta$.

    To use this model, call `~~greenwood.CoxPH.fit()` with a right-censored or counting-process
    `Surv` response and a design matrix of covariates (2-D array or DataFrame). The model
    automatically handles stratification (via `by=` in fit), tied event times (via configurable
    tie-handling methods), and can compute predictions, baseline hazards, and diagnostic residuals.
    Results include coefficient estimates with confidence intervals, hazard ratios, standard errors,
    and global significance tests.

    The implementation uses maximum partial likelihood to estimate coefficients. Variance
    estimates use the observed information matrix (Hessian). The model assumes proportional
    hazards: the ratio of hazards between two subjects remains constant over time. This can
    be checked using the `cox_zph()` method for formal tests or diagnostic plots.

    Parameters
    ----------
    ties
        Tie-handling method: `"efron"` (default, as in R), `"breslow"`, or `"exact"`. The exact
        partial likelihood counts every way the tied events could have been ordered. It's the
        conditional logistic likelihood of a matched case-control study, and costs more to compute
        when many events share a time. An exact fit takes no case weights, and has no score-based
        residuals (score, Schoenfeld, dfbeta, leverage) and so no robust variance. Its baseline
        hazard, survival curves, martingale residuals, and `cox_zph()` use the Breslow form.
    conf_level
        Confidence level for coefficient and hazard-ratio intervals (default 0.95).

    Returns
    -------
    Fitted estimator
        Call `~~greenwood.CoxPH.fit()` to produce a fitted estimator with cached results (`coef_`,
        `hazard_ratio_`, `std_error_`{.gd-no-link}, `z_`, `p_value_`, `conf_low_`{.gd-no-link},
        `conf_high_`{.gd-no-link}, `concordance_`, `concordance_se_`, `lr_stat_`, `df_`),
        accessible as arrays or exported to DataFrames.

    Details
    -------
    Call `~~greenwood.CoxPH.fit()` with a formula such as `"Surv(time, status) ~ age + sex"` and
    `data=`, or with a `Surv` response and a covariate design (a 2-D array or a dataframe of
    covariates). Rows with missing values are dropped (complete-case, as in R's default `na.omit`).
    Results are exposed as arrays (`coef_`, `std_error_`{.gd-no-link}, `hazard_ratio_`, …) and as
    tidy frames via `~~greenwood.CoxPH.to_frame()` (optionally `format=`) and `greenwood.tidy`.

    Examples
    --------
    Fit the model to the bundled `lung` dataset with a formula naming the response and the
    covariates `age` and `sex`. Printing the fitted object reports the coefficient table and global
    tests in the style of R's `summary.coxph`.

    ```{python}
    import greenwood as gw

    lung = gw.load_dataset("lung", backend="polars")

    # Fit a Cox model with age and sex as covariates
    cox = gw.CoxPH().fit("Surv(time, status) ~ age + sex", data=lung)
    cox
    ```

    Hazard ratios (and their confidence limits) come from `tidy` with `exponentiate=True`;
    pass `format=` to choose the backend (here, Polars):

    ```{python}
    # Extract hazard ratios as a tidy Polars DataFrame
    gw.tidy(cox, exponentiate=True, format="polars")
    ```
    """

    def __init__(self, *, ties: str = "efron", conf_level: float = 0.95) -> None:
        if ties not in _TIES:
            raise ValueError(f"ties must be one of {sorted(_TIES)}, got {ties!r}.")
        if not 0.0 < conf_level < 1.0:
            raise ValueError(f"conf_level must be in (0, 1), got {conf_level}.")
        self.ties = ties
        self.conf_level = conf_level

    def __repr__(self) -> str:
        if getattr(self, "coef_", None) is None:
            return f"CoxPH(ties={self.ties!r}, conf_level={self.conf_level}) <unfitted>"
        from scipy.stats import chi2

        from ._repr import align_table, fixed, num

        rows = [
            [num(c), num(hr), num(se), fixed(z, 3), num(p)]
            for c, hr, se, z, p in zip(
                self.coef_, self.hazard_ratio_, self.std_error_, self.z_, self.p_value_, strict=True
            )
        ]
        table = align_table(
            ["coef", "exp(coef)", "se(coef)", "z", "p"], rows, list(self.term_names_)
        )
        lr_p = float(chi2.sf(self.lr_stat_, self.df_))
        lines = [
            f"CoxPH (Cox proportional hazards model, ties={self.ties!r})",
            "",
            table,
            "",
            f"n = {self.n_}, events = {self.n_event_}{dropped_note(self)}",
            f"Likelihood ratio test = {num(self.lr_stat_)} on {self.df_} df, p = {num(lr_p)}",
        ]
        if self._has_offset:
            lines.append(f"Offset: {self._offset_label}")
        if self.robust:
            lines.append("Standard errors: robust (sandwich)")
        if self.frailty_ is not None:
            param_name = "sigma2" if self.frailty_ == "lognormal" else "theta"
            lines.append(
                f"Shared frailty: {self.frailty_} ({param_name} = {num(self.frailty_theta_)})"
            )
            lines.append(
                f"Frailty variance test ({param_name} = 0): "
                f"LR = {num(self.frailty_lrt_stat_)}, p = {num(self.frailty_lrt_p_value_)}"
            )
        return "\n".join(lines)

    def fit(
        self,
        surv: Surv | Outcome | str,
        covariates: Any = None,
        *,
        data: Any = None,
        weights: Any = None,
        strata: Any = None,
        offset: Any = None,
        robust: bool | None = None,
        cluster: Any = None,
        frailty: str | None = None,
        frailty_cluster: Any = None,
        frailty_theta: float = 0.5,
        frailty_max_iter: int = 30,
        max_iter: int = 30,
        tol: float = 1e-9,
    ) -> CoxPH:
        """Fit the model to a `Surv` response and a covariate design.

        `covariates` is a dataframe or 2-D array, or a right-hand-side formula string (for
        example `"age + sex + C(ph.ecog)"`) evaluated against `data`. `strata` gives
        per-stratum baseline hazards with shared coefficients. `robust=True` (or providing
        `cluster` ids) reports the Lin-Wei sandwich variance, which is also the default when the
        case weights aren't whole numbers. The `cluster` option sums the score residuals within
        groups before forming the sandwich.

        Parameters
        ----------
        surv
            A `Surv` object representing the response (censoring type must be
            right-censored or counting-process).
            An `Outcome` or a formula string such as `'Surv(time, status == 2) ~ age + sex'` is also
            accepted, with its columns read from `data`. The right-hand side sets `covariates`.
        covariates
            Covariate design, either a 2-D array, dataframe, or formula string.
            A list of column names in `data` also works.
        data
            A data frame (pandas, Polars, PyArrow, DuckDB, a lazy frame, ...) holding the columns
            named by the response, `strata`, `cluster`, `frailty_cluster`, and `covariates`. When
            `surv`{.gd-no-link} is an `Outcome` or a formula, rows with a missing value in any
            column used are dropped before fitting. Covariate formula strings and lists of column
            names are also resolved here.
        weights
            Case weights, one per row (a column name in `data`, or an array). Must be finite
            and strictly positive. Default is `None` (all weights `1`).
        strata
            Optional stratification variable, giving each stratum its own baseline
            hazard while sharing coefficients. Can be a 1-D array or series.
        offset
            A known term added to each row's linear predictor, with its coefficient fixed at 1,
            such as the log of each row's exposure. Give a column name or an expression evaluated
            in `data` (for example `"log(exposure)"`), or the values, one per row. A formula can
            hold it as an `offset()` term instead, as in R:
            `'Surv(time, status) ~ age + offset(log(exposure))'`. Predictions for new rows
            evaluate the column or expression in `newdata`, so a model whose offset was given as
            values predicts only for the rows it was fit to. An offset can't be combined with a
            shared frailty. The default, `None`, is no offset.
        robust
            If `True`, report Lin-Wei sandwich variance (robust standard errors). If `False`, report
            the model-based variance. The default, `None`, uses the robust variance when a case
            weight isn't a whole number (as with sampling or inverse-probability weights) and the
            model-based variance otherwise. Frailty fits always use the model-based variance.
        cluster
            Optional cluster labels for grouped robust variance estimation.
            Sums score residuals within groups before forming the sandwich.
        frailty
            Optional shared frailty distribution. Supports `"gamma"` (multiplicative
            gamma random effect, closed-form EM) and `"lognormal"` (additive normal
            random effect on the log-hazard, fitted via penalized partial likelihood
            with Laplace approximation, analogous to `coxme` in R). Both require
            `frailty_cluster=` and `ties="breslow"`.
        frailty_cluster
            Cluster labels for shared frailty random effects (one frailty per cluster).
        frailty_theta
            Initial value for the frailty variance parameter (must be > `0`). For gamma, this is the
            variance of the multiplicative frailty. For log-normal, this is the initial sigma^2
            (variance of the log-hazard random effect).
        frailty_max_iter
            Maximum number of outer iterations for shared frailty fitting (EM steps for gamma, REML
            loops for log-normal).
        max_iter
            Maximum number of iterations for the Newton-Raphson solver. The default is `30`.
        tol
            Convergence tolerance for the optimization. The default is `1e-9`.

        Returns
        -------
        CoxPH
            Returns self with fitted attributes including `coef_`, `std_error_`{.gd-no-link},
            `hazard_ratio_`, `z_`, `p_value_`, and other model diagnostics.

        Examples
        --------
        Passing `strata=` gives each stratum its own baseline hazard while sharing the coefficients.
        Here we fit `age` and `ph.ecog` stratified by sex:

        ```{python}
        import greenwood as gw

        lung = gw.load_dataset("lung", backend="polars")

        # Fit a stratified Cox model and export the coefficients
        cox = gw.CoxPH().fit("Surv(time, status) ~ age + ph.ecog", data=lung, strata="sex")
        cox.to_frame(format="polars")
        ```

        The formula's right-hand side can also hold the stratification term, as in R:
        `"Surv(time, status) ~ age + ph.ecog + strata(sex)"`. `robust=True` reports the Lin-Wei
        sandwich variance.
        """
        if isinstance(offset, str):
            offset = offset_formula([offset])
        bound = bind_fit_inputs(
            surv,
            data=data,
            designs={"covariates": covariates, "offset": offset},
            labels={
                "weights": weights,
                "strata": strata,
                "cluster": cluster,
                "frailty_cluster": frailty_cluster,
            },
            rhs_to="covariates",
            required=("covariates",),
            estimator="CoxPH",
        )
        surv = bound.surv
        covariates = bound.designs["covariates"]
        strata = bound.labels["strata"]
        cluster = bound.labels["cluster"]
        frailty_cluster = bound.labels["frailty_cluster"]
        if "frailty" in bound.options:
            if frailty is not None and frailty != bound.options["frailty"]:
                raise ValueError(
                    f"The formula asks for a {bound.options['frailty']!r} frailty, but "
                    f"`frailty={frailty!r}` was also given. Use one."
                )
            frailty = bound.options["frailty"]
        data = bound.data
        self._n_input = bound.n_input
        self.n_dropped_ = bound.n_dropped

        from ._surv import CensoringType

        if surv.type not in (CensoringType.RIGHT, CensoringType.COUNTING):
            raise NotImplementedError(
                f"CoxPH supports right-censored and counting-process responses, "
                f"not {surv.type.value!r}."
            )
        if frailty not in (None, "gamma", "lognormal"):
            raise ValueError("frailty must be None, 'gamma', or 'lognormal'.")
        if frailty is None and frailty_cluster is not None:
            raise ValueError("frailty_cluster requires frailty='gamma' or frailty='lognormal'.")
        if frailty is not None and frailty_cluster is None:
            raise ValueError(f"frailty='{frailty}' requires frailty_cluster labels.")
        if frailty is not None and frailty_theta <= 0:
            raise ValueError("frailty_theta must be > 0.")
        if frailty_max_iter < 1:
            raise ValueError("frailty_max_iter must be >= 1.")
        if frailty in ("gamma", "lognormal"):
            if surv.type != CensoringType.RIGHT:
                raise NotImplementedError(
                    f"Shared {frailty} frailty currently supports right-censored data."
                )
            if self.ties != "breslow":
                raise NotImplementedError(
                    f"Shared {frailty} frailty currently requires ties='breslow'."
                )
            if strata is not None:
                raise NotImplementedError(
                    f"Shared {frailty} frailty with strata is not yet supported."
                )
            if robust or cluster is not None:
                raise NotImplementedError(
                    f"Shared {frailty} frailty does not currently combine with "
                    "robust/cluster variance."
                )
        has_offset = bound.designs["offset"] is not None
        if has_offset and frailty is not None:
            raise NotImplementedError("An offset can't be combined with a shared frailty.")
        if self.ties == "exact":
            _check_exact_weights(bound.labels["weights"])
            if robust or cluster is not None:
                raise ValueError(
                    'ties="exact" doesn\'t support a robust or cluster variance, which needs '
                    "the score residuals."
                )

        x, names, self._design_spec = _design_matrix_spec(covariates, data)
        if x.shape[0] != surv.n:
            raise ValueError("Covariates and response must have the same number of rows.")
        offset_values, self._offset_spec = (
            _offset_values(bound.designs["offset"], data, surv.n)
            if has_offset
            else (np.zeros(surv.n), None)
        )
        if np.isinf(offset_values).any():
            raise ValueError("`offset` must be finite.")

        entry = surv.entry
        exit_ = surv.stop
        event = surv.event
        weight = bound.labels["weights"] if bound.labels["weights"] is not None else np.ones(surv.n)

        strata_labels = None if strata is None else _to_labels(strata, surv.n, "strata")
        # `name=value` labels for the baseline table (spec/results.md). The raw values in
        # `strata_labels` stay the keys that `predict(strata=)` matches against.
        strata_display, strata_order, _ = resolve_strata(bound, "strata")
        cluster_labels = None if cluster is None else _to_labels(cluster, surv.n, "cluster")
        frailty_labels = (
            None
            if frailty_cluster is None
            else _to_labels(frailty_cluster, surv.n, "frailty_cluster")
        )

        # Complete-case analysis: drop rows with missing covariates, stratum,
        # cluster, or frailty id.
        keep = ~np.isnan(x).any(axis=1) & ~np.isnan(offset_values)
        if strata_labels is not None:
            keep &= ~_missing_mask(strata_labels)
        if cluster_labels is not None:
            keep &= ~_missing_mask(cluster_labels)
        if frailty_labels is not None:
            keep &= ~_missing_mask(frailty_labels)
        x, entry, exit_, event, weight, offset_values = (
            x[keep],
            entry[keep],
            exit_[keep],
            event[keep],
            weight[keep],
            offset_values[keep],
        )

        strata_display = strata_display[keep]
        if strata_labels is not None:
            strata_labels = strata_labels[keep]
        if cluster_labels is not None:
            cluster_labels = cluster_labels[keep]
        if frailty_labels is not None:
            frailty_labels = frailty_labels[keep]
        if robust is None:
            # Weights that aren't whole numbers don't count copies of a row, so the model-based
            # variance would understate the uncertainty.
            robust = frailty is None and bool(np.any(weight != np.floor(weight)))
        if not event.any():
            raise ValueError("No events remain after dropping missing rows.")

        # Warn when covariates are on wildly different scales. Poorly-scaled inputs can slow or
        # prevent Newton-Raphson convergence and inflate coefficient standard errors. We check the
        # ratio of the largest to smallest non-constant column standard deviation; a ratio above 100
        # is a strong signal that at least one column needs rescaling.
        if x.shape[1] > 0:
            col_stds = x.std(axis=0)
            varying = col_stds[col_stds > 0]
            if varying.size >= 2:
                scale_ratio = float(varying.max() / varying.min())
                if scale_ratio > 100:
                    warnings.warn(
                        f"Covariates appear to be on very different scales "
                        f"(max/min standard deviation ratio: {scale_ratio:.0f}). "
                        "Consider standardizing covariates before fitting (e.g. subtract the "
                        "mean and divide by the standard deviation) to improve numerical "
                        "stability and convergence.",
                        UserWarning,
                        stacklevel=2,
                    )

        # Group members by stratum (a single group when unstratified).
        # Check for counting-process data with subjects not starting at time 0
        # (a common data preparation error when converting from calendar time)
        if surv.type == CensoringType.COUNTING and entry.min() < 0:
            warnings.warn(
                "Some subjects have negative start times in counting-process data. "
                "Start times must be non-negative.",
                UserWarning,
                stacklevel=2,
            )

        if strata_labels is None:
            strata_groups = [(np.arange(x.shape[0]), np.unique(exit_[event]))]
        else:
            # One group per stratum, in curve order (spec/results.md). Strata emptied by the
            # complete-case step are skipped.
            strata_groups = []
            for level in strata_order:
                members = np.nonzero(strata_display == level)[0]
                if members.size == 0:
                    continue
                ev_times = np.unique(exit_[members][event[members]])
                strata_groups.append((members, ev_times))
        p = x.shape[1]

        # The offset enters the risk scores as a multiplier, and the events' linear predictors.
        risk_multiplier = np.exp(offset_values)
        event_offset = offset_values if has_offset else None
        self.frailty_ = None
        self.frailty_theta_ = None
        self.frailty_effect_ = None
        self.frailty_levels_ = None
        self.frailty_lrt_stat_ = None
        self.frailty_lrt_p_value_ = None

        if frailty == "gamma":
            assert frailty_labels is not None
            levels = list(dict.fromkeys(frailty_labels.tolist()))
            cluster_index = np.empty(x.shape[0], dtype=int)
            for j, level in enumerate(levels):
                cluster_index[frailty_labels == level] = j
            d_cluster = np.bincount(
                cluster_index, weights=weight * event.astype(float), minlength=len(levels)
            )
            h_cluster = np.zeros(len(levels))
            theta = float(frailty_theta)
            beta = np.zeros(p)
            loglik_null = np.nan
            grad0 = np.zeros(p)
            info0 = np.eye(p)
            loglik = np.nan
            info = np.eye(p)
            for _ in range(frailty_max_iter):
                risk_multiplier = (
                    np.ones(x.shape[0])
                    if self.frailty_effect_ is None
                    else self.frailty_effect_[cluster_index]
                )

                current_risk_multiplier = risk_multiplier

                def terms_gamma(
                    beta_in: Array, rm: Array = current_risk_multiplier
                ) -> tuple[float, Array, Array]:
                    return _cox_terms(
                        beta_in,
                        x,
                        entry,
                        exit_,
                        event,
                        weight,
                        strata_groups,
                        self.ties,
                        risk_multiplier=rm,
                    )

                beta_prev = beta.copy()
                theta_prev = theta
                beta, loglik, loglik_null, grad0, info0, info = _newton_optimize(
                    terms_gamma, p, max_iter, tol
                )

                eta = x @ beta
                ev_times, cumhaz = _breslow_cumhaz(
                    entry, exit_, event, weight, eta, risk_multiplier
                )
                idx = np.searchsorted(ev_times, exit_, side="right") - 1
                h0_exit = np.where(idx >= 0, cumhaz[idx.clip(min=0)], 0.0)
                h_cluster = np.bincount(
                    cluster_index,
                    weights=h0_exit * np.exp(eta) * weight,
                    minlength=len(levels),
                )
                z_cluster = (d_cluster + (1.0 / theta)) / (h_cluster + (1.0 / theta))
                self.frailty_effect_ = z_cluster
                risk_multiplier = z_cluster[cluster_index]

                theta_grid = np.exp(np.linspace(np.log(1e-8), np.log(1e3), 80))
                profile_vals = np.array(
                    [_gamma_profile_loglik(float(th), d_cluster, h_cluster) for th in theta_grid]
                )
                theta = float(theta_grid[int(np.argmax(profile_vals))])

                if np.max(np.abs(beta - beta_prev)) <= tol and abs(theta - theta_prev) <= tol * (
                    abs(theta) + tol
                ):
                    break

            self.frailty_ = "gamma"
            self.frailty_theta_ = theta
            self.frailty_levels_ = np.asarray(levels, dtype=object)
            profile_hat = _gamma_profile_loglik(theta, d_cluster, h_cluster)
            profile_null = _gamma_profile_loglik(1e-5, d_cluster, h_cluster)
            self.frailty_lrt_stat_ = max(0.0, 2.0 * (profile_hat - profile_null))

            # theta = 0 is on the boundary; the one-sided test uses the 50:50 chi-square mixture.
            self.frailty_lrt_p_value_ = 0.5 * float(chi2.sf(self.frailty_lrt_stat_, 1))
        elif frailty == "lognormal":
            assert frailty_labels is not None
            levels = list(dict.fromkeys(frailty_labels.tolist()))
            K_frailty = len(levels)
            cluster_index = np.empty(x.shape[0], dtype=int)
            for j, level in enumerate(levels):
                cluster_index[frailty_labels == level] = j

            beta, u_frailty, sigma2, loglik, loglik_null, info_aug, grad0_aug, info0_aug = (
                _lognormal_frailty_fit(
                    x,
                    entry,
                    exit_,
                    event,
                    weight,
                    strata_groups,
                    cluster_index,
                    K_frailty,
                    p,
                    sigma2_init=float(frailty_theta),
                    max_outer_iter=frailty_max_iter,
                    max_inner_iter=max_iter,
                    tol=tol,
                )
            )

            H_bb = info_aug[:p, :p]
            H_bu = info_aug[:p, p:]
            H_uu = info_aug[p:, p:]

            # Schur complement gives the marginal precision of beta (u integrated out)
            info = H_bb - H_bu @ np.linalg.solve(H_uu, H_bu.T)
            grad0 = grad0_aug[:p]
            info0 = info0_aug[:p, :p]
            risk_multiplier = np.exp(u_frailty[cluster_index])

            # Laplace approximation to marginal log-likelihood at fitted sigma^2
            _, logdet_H_uu = np.linalg.slogdet(H_uu)
            ell_laplace = loglik - 0.5 * K_frailty * np.log(sigma2) - 0.5 * logdet_H_uu

            # Regular Cox log-likelihood for the frailty LRT null (sigma^2 = 0)
            def _terms_plain(b: Array) -> tuple[float, Array, Array]:
                return _cox_terms(b, x, entry, exit_, event, weight, strata_groups, self.ties)

            _, loglik_cox, _, _, _, _ = _newton_optimize(_terms_plain, p, max_iter, tol)

            self.frailty_ = "lognormal"
            self.frailty_theta_ = sigma2
            self.frailty_effect_ = u_frailty
            self.frailty_levels_ = np.asarray(levels, dtype=object)

            # sigma^2 = 0 is on the boundary; one-sided test uses the 50:50 chi-square mixture.
            self.frailty_lrt_stat_ = max(0.0, 2.0 * (ell_laplace - loglik_cox))
            self.frailty_lrt_p_value_ = 0.5 * float(chi2.sf(self.frailty_lrt_stat_, 1))
        else:

            def terms(beta_in: Array) -> tuple[float, Array, Array]:
                return _cox_terms(
                    beta_in,
                    x,
                    entry,
                    exit_,
                    event,
                    weight,
                    strata_groups,
                    self.ties,
                    risk_multiplier=risk_multiplier if has_offset else None,
                    event_offset=event_offset,
                )

            beta, loglik, loglik_null, grad0, info0, info = _newton_optimize(
                terms, p, max_iter, tol
            )

        naive_var = np.linalg.inv(info)

        # Retain the fitted design for diagnostics, baseline hazard, and prediction.
        self._x = x
        self._entry = entry
        self._exit = exit_
        self._event = event
        self._weight = weight
        self._risk_multiplier = risk_multiplier
        self._offset = offset_values
        self._has_offset = has_offset
        self._offset_label = (
            None
            if not has_offset
            else "given as values"
            if self._offset_spec is None
            else " + ".join(t[2:-1] for t in split_terms(bound.designs["offset"]))
        )
        self._strata_groups = strata_groups
        self._strata_labels = strata_labels
        self._strata_display = strata_display
        # The columns the strata were read from, so `adjusted_survival()` can find new rows' strata.
        self._strata_columns = bound.label_columns.get("strata")
        self._cluster_labels = cluster_labels
        self._xbar = (weight[:, None] * x).sum(axis=0) / weight.sum()

        self.term_names_ = names
        self.coef_ = beta
        self.naive_vcov_ = naive_var
        self.naive_std_error_ = np.sqrt(np.diag(naive_var))
        self.robust = robust or cluster is not None

        if self.robust:
            scores = self._score_residuals(beta) * weight[:, None]
            if cluster_labels is not None:
                levels = list(dict.fromkeys(cluster_labels.tolist()))
                scores = np.array([scores[cluster_labels == lev].sum(axis=0) for lev in levels])
            meat = scores.T @ scores
            self.vcov_ = naive_var @ meat @ naive_var
        else:
            self.vcov_ = naive_var

        self.std_error_ = np.sqrt(np.diag(self.vcov_))
        self.hazard_ratio_ = np.exp(beta)
        self.z_ = beta / self.std_error_
        self.p_value_ = 2.0 * norm.sf(np.abs(self.z_))
        self.loglik_ = float(loglik)
        self.loglik_null_ = float(loglik_null)
        self.n_ = int(keep.sum())
        self.n_dropped_ = max(getattr(self, "_n_input", self.n_) - self.n_, 0)
        self.n_event_ = int(event.sum())

        z = float(norm.ppf(1.0 - (1.0 - self.conf_level) / 2.0))
        half = z * self.std_error_
        self.conf_low_ = beta - half
        self.conf_high_ = beta + half

        # Global tests (all chi-square on p degrees of freedom).
        self.df_ = p
        self.lr_stat_ = 2.0 * (loglik - loglik_null)
        self.wald_stat_ = float(beta @ np.linalg.solve(self.vcov_, beta))
        self.score_stat_ = float(grad0 @ np.linalg.solve(info0, grad0))
        self.concordance_, self.concordance_se_ = _cox_concordance(
            x @ beta + offset_values, entry, exit_, event, weight, strata_groups, cluster_labels
        )
        return self

    # -- baseline hazard & prediction ----------------------------------------

    def _group_label(self, members: Array) -> Any:
        return None if self._strata_labels is None else self._strata_labels[members[0]]

    def _baseline(self) -> list[tuple[Any, Array, Array]]:
        """Uncentered baseline cumulative hazard per stratum.

        Returns `(label, times, cumhaz)` per stratum group, reported at all unique exit
        times (matching R's `basehaz`). The hazard increments only at event times.
        """
        risk_score = np.exp(self._x @ self.coef_) * self._weight * self._risk_multiplier
        out: list[tuple[Any, Array, Array]] = []
        for members, _ in self._strata_groups:
            exit_s = self._exit[members]
            entry_s = self._entry[members]
            event_s = self._event[members]
            rs = risk_score[members]
            ws = self._weight[members]
            times = np.unique(exit_s)

            has_late_entry = bool(np.any(entry_s > 0))

            # Reverse cumsum of risk scores sorted by exit time for O(1) s0 lookup
            order = np.argsort(exit_s, kind="mergesort")
            rs_sorted = rs[order]
            exit_sorted = exit_s[order]
            rcs0 = np.cumsum(rs_sorted[::-1])[::-1].copy()

            entry_vals = np.empty(0)
            ecs0 = np.empty(0)
            if has_late_entry:
                entry_order = np.argsort(entry_s[order], kind="mergesort")
                entry_vals = entry_s[order][entry_order]
                entry_rs = rs_sorted[entry_order]
                ecs0 = np.cumsum(entry_rs)

            # Precompute dying-subject groups
            ev_mask = event_s.astype(bool)
            die_exits = exit_s[ev_mask]
            die_local = np.nonzero(ev_mask)[0]
            die_order = np.argsort(die_exits, kind="mergesort")
            die_exits_sorted = die_exits[die_order]
            die_local_sorted = die_local[die_order]

            exit_idx = np.searchsorted(exit_sorted, times, side="left")
            die_left = np.searchsorted(die_exits_sorted, times, side="left")
            die_right = np.searchsorted(die_exits_sorted, times, side="right")

            increments = np.zeros(times.shape[0])
            n_s = len(exit_sorted)
            for i in range(len(times)):
                d_idx = die_local_sorted[die_left[i] : die_right[i]]
                if len(d_idx) == 0:
                    continue

                j = exit_idx[i]
                s0 = float(rcs0[j]) if j < n_s else 0.0
                if has_late_entry:
                    cut = np.searchsorted(entry_vals, times[i], side="left")
                    if cut < len(entry_vals):
                        s0 -= float(ecs0[-1]) - (float(ecs0[cut - 1]) if cut > 0 else 0.0)

                dw = float(ws[d_idx].sum())
                if self.ties != "efron":  # Breslow, which exact ties use too
                    increments[i] = dw / s0
                else:  # efron
                    d0 = float(rs[d_idx].sum())
                    m = len(d_idx)
                    increments[i] = sum((dw / m) / (s0 - (tie / m) * d0) for tie in range(m))
            out.append((self._group_label(members), times, np.cumsum(increments)))
        return out

    def _baseline_cumhaz_se(self, times: Array, *, stratum_members: Array | None = None) -> Array:
        r"""Standard error of baseline cumulative hazard at given times.

        Computes SE at the baseline (x = 0) using the variance of `_cumhaz_se`: baseline variance
        within `stratum_members` (or all rows if unstratified) plus the delta-method term for
        coefficient uncertainty.

        Parameters
        ----------
        times
            Time points at which to compute baseline hazard SE. Should match event times.
        stratum_members
            Optional training-row indices for one stratum.

        Returns
        -------
        ndarray
            Standard errors, shape (len(times),).
        """
        x_baseline = np.zeros((1, self._x.shape[1]))
        return self._cumhaz_se(x_baseline, times, stratum_members=stratum_members).ravel()

    def baseline_hazard(
        self,
        *,
        ci: bool = False,
        conf_type: str = "log-log",
        format: str | None = None,
    ) -> Any:
        r"""Return the baseline cumulative hazard and survival as a frame, optionally with CIs.

        The baseline hazard is the hazard of a reference subject whose covariates are all 0. It is
        useful for understanding the underlying time-to-event distribution estimated by the model,
        and can be combined with individual covariate values to compute predicted survival
        probabilities for specific subjects. This is the uncentered baseline of R's
        `basehaz(fit, centered = FALSE)`, not the default of `basehaz()`, which centers it at the
        covariate means. When 0 is far from the data (an age of 0, say), the baseline can look
        quite unlike the curve of any subject in it.

        In Cox proportional hazards models, the hazard for an individual is modeled as:
        $h(t \mid x) = h_0(t) \exp(x^\top \beta)$, where $h_0(t)$ is the baseline hazard. This
        method returns the estimated cumulative baseline hazard $H_0(t)$ at each observed event
        time, evaluated using the Breslow estimator (non-parametric).

        Parameters
        ----------
        ci
            If `True`, include confidence interval columns for cumulative hazard and survival. The
            default is `False`.
        conf_type
            Confidence interval transform (used only if `ci=True`):

            - `"log-log"` (default): Log-log transform. Recommended because bounds respect
              the constraint that survival $S(t) \in (0, 1)$ and cumulative hazard $H(t) > 0$.
            - `"plain"`: Wald bounds without transform. Simple but may produce invalid bounds
              (negative cumulative hazard or survival > 1).

        format
            Output format: `None` (default), `"pandas"`, `"polars"`, or `"pyarrow"`.

            - `None` (default): Auto-detects and tries Polars first, falls back to Pandas, then
            PyArrow. Raises an error if no DataFrame library is installed.
            - `"pandas"`: returns `pandas.DataFrame`.
            - `"polars"`: returns `polars.DataFrame`.
            - `"pyarrow"`: returns `pyarrow.Table`.

        Returns
        -------
        pandas.DataFrame, polars.DataFrame, or pyarrow.Table
            A DataFrame with one row per event time containing:

            - `strata`: The curve label, `"all"` for an unstratified model, or `name=value` pairs
            such as `"sex=1"` for a stratified one. Each stratum has its own baseline hazard.
            - `time`: Event times at which the baseline hazard is evaluated.
            - `cumhaz`: Cumulative baseline hazard $H_0(t)$ at each time.
            - `survival`{.gd-no-link}: Baseline survival probability $S_0(t) = \exp(-H_0(t))$.
            - `cumhaz_lower`, `cumhaz_upper` (if `ci=True`): Confidence bounds for cumulative
            hazard.
            - `survival_lower`, `survival_upper` (if `ci=True`): Confidence bounds for survival.

        Details
        -------
        The baseline hazard is evaluated only at the event times in the training data. The
        cumulative hazard is non-decreasing by construction. For stratified models, each stratum
        has its own baseline hazard while coefficients are shared across strata, allowing different
        baseline risks for different groups.

        The baseline survival $S_0(t)$ is computed from the cumulative hazard using the relationship
        $S_0(t) = \exp(-H_0(t))$.

        When `ci=True`, confidence intervals are computed using the log-log transform (the default),
        which ensures bounds remain valid (cumulative hazard > 0, survival ∈ (0,1)).

        Examples
        --------
        The baseline cumulative hazard (and the implied baseline survival) is reported at every
        event time. Pass `format=` to choose the backend (here, Polars):

        ```{python}
        import greenwood as gw

        # Load data and fit a Cox model
        lung = gw.load_dataset("lung", backend="polars")
        cox = gw.CoxPH().fit("Surv(time, status) ~ age + sex", data=lung)

        # Export the baseline cumulative hazard as a Polars DataFrame
        cox.baseline_hazard(format="polars")
        ```

        Add confidence intervals with `ci=True`:

        ```{python}
        # Include confidence intervals for the baseline hazard
        cox.baseline_hazard(ci=True, format="polars")
        ```

        The returned DataFrame shows the estimated hazard and survival trajectory for the reference
        subject (all covariates at 0). For stratified models, a separate baseline is provided for
        each stratum:

        ```{python}
        # Fit a stratified model and get per-stratum baselines
        cox_stratified = gw.CoxPH().fit(
            "Surv(time, status) ~ age + ph.ecog + strata(sex)", data=lung
        )
        cox_stratified.baseline_hazard(ci=True, format="polars")
        ```

        The baseline hazard can be combined with individual predictions to compute personalized
        survival curves (see `predict(type="survival")`).
        """
        # Collect all data into lists
        times_list = []
        cumhaz_list = []
        survival_list = []
        cumhaz_se_list = []
        strata_list: list[str] = []

        for (members, _), (_, times, cumhaz) in zip(
            self._strata_groups, self._baseline(), strict=True
        ):
            times_list.extend(times)
            cumhaz_list.extend(cumhaz)
            survival_list.extend(np.exp(-cumhaz))
            if ci:
                cumhaz_se = self._baseline_cumhaz_se(times, stratum_members=members)
                cumhaz_se_list.extend(cumhaz_se)
            strata_list.extend([str(self._strata_display[members[0]])] * len(times))

        # Build data dict
        data: dict[str, Any] = {
            "strata": strata_list,
            "time": times_list,
            "cumhaz": cumhaz_list,
            "survival": survival_list,
        }

        # Add confidence intervals if requested
        if ci:
            cumhaz_arr = np.asarray(cumhaz_list)
            survival_arr = np.asarray(survival_list)
            se_cumhaz = np.asarray(cumhaz_se_list)
            z = float(norm.ppf(1.0 - (1.0 - self.conf_level) / 2.0))

            if conf_type == "log-log":
                # Log-log transform: Y = log(-log(S)) = log(H)
                # SE(Y) = SE(H) / H via the delta method (dlog(H)/dH = 1/H)
                log_s = -cumhaz_arr

                with np.errstate(divide="ignore", invalid="ignore"):
                    se_logl = np.where(cumhaz_arr > 1e-10, se_cumhaz / cumhaz_arr, np.inf)

                # Use log-log only where SE < 2 (stable region)
                logl_usable = np.isfinite(se_logl) & (se_logl < 2.0)

                # Compute log-log CIs where stable
                with np.errstate(divide="ignore", invalid="ignore"):
                    logl = np.log(-log_s)
                    logl_lower = logl - z * se_logl
                    logl_upper = logl + z * se_logl

                # Back-transform with overflow protection
                max_exp_arg = 700.0
                logl_lower_clipped = np.clip(logl_lower, -max_exp_arg, max_exp_arg)
                logl_upper_clipped = np.clip(logl_upper, -max_exp_arg, max_exp_arg)

                with np.errstate(over="ignore", invalid="ignore"):
                    exp_logl_lower = np.exp(logl_lower_clipped)
                    exp_logl_upper = np.exp(logl_upper_clipped)

                    cumhaz_lower_logl = exp_logl_lower
                    cumhaz_upper_logl = exp_logl_upper
                    survival_lower_logl = np.exp(-exp_logl_upper)
                    survival_upper_logl = np.exp(-exp_logl_lower)

                # Plain Wald CIs as fallback for unstable regions
                cumhaz_lower_plain = np.maximum(cumhaz_arr - z * se_cumhaz, 0.0)
                cumhaz_upper_plain = cumhaz_arr + z * se_cumhaz
                se_survival_plain = np.clip(survival_arr * se_cumhaz, 0, survival_arr)
                survival_lower_plain = np.maximum(survival_arr - z * se_survival_plain, 0.0)
                survival_upper_plain = np.minimum(survival_arr + z * se_survival_plain, 1.0)

                # Blend: log-log where stable, plain elsewhere
                cumhaz_lower = np.where(logl_usable, cumhaz_lower_logl, cumhaz_lower_plain)
                cumhaz_upper = np.where(logl_usable, cumhaz_upper_logl, cumhaz_upper_plain)
                survival_lower = np.where(logl_usable, survival_lower_logl, survival_lower_plain)
                survival_upper = np.where(logl_usable, survival_upper_logl, survival_upper_plain)

                # Clamp bounds to reasonable ranges and enforce monotonicity
                # Cumulative hazard can validly be 0, so only clamp to 0 (non-negative)
                cumhaz_lower = np.maximum(cumhaz_lower, 0.0)
                cumhaz_upper = np.maximum(cumhaz_upper, cumhaz_arr)

                # Enforce monotonicity: bounds must not decrease within a stratum
                for i in range(1, len(cumhaz_lower)):
                    if strata_list[i] == strata_list[i - 1]:
                        cumhaz_lower[i] = np.maximum(cumhaz_lower[i], cumhaz_lower[i - 1])
                        cumhaz_upper[i] = np.maximum(cumhaz_upper[i], cumhaz_upper[i - 1])

                survival_lower = np.maximum(survival_lower, 1e-15)
                survival_upper = np.minimum(survival_upper, 1.0 - 1e-15)
            else:  # conf_type == "plain"
                cumhaz_lower = cumhaz_arr - z * se_cumhaz
                cumhaz_upper = cumhaz_arr + z * se_cumhaz
                se_survival = survival_arr * se_cumhaz  # delta method: dS/dH = -S
                survival_lower = survival_arr - z * se_survival
                survival_upper = survival_arr + z * se_survival

            data["cumhaz_lower"] = cumhaz_lower.tolist()
            data["cumhaz_upper"] = cumhaz_upper.tolist()
            data["survival_lower"] = survival_lower.tolist()
            data["survival_upper"] = survival_upper.tolist()

        return to_dataframe(data, format=format)

    def _new_offset(self, newdata: Any, n: int) -> Array:
        """The offset of each of `n` rows: the fitted rows' when `newdata` is `None`.

        The offset of new rows is evaluated in `newdata`, so it has to be a data frame holding the
        offset's columns. A row missing one has a missing offset, and so a missing prediction.
        """
        if not self._has_offset:
            return np.zeros(n)
        if newdata is None:
            return self._offset
        if self._offset_spec is None:
            raise ValueError(
                "The model's offset was given as values, so it can't be found for new rows. "
                "Give `offset=` a column name or an expression in `data` instead."
            )
        if isinstance(newdata, (np.ndarray, str)):
            raise ValueError(
                "The model has an offset, so `newdata` must be a data frame holding its columns."
            )
        values = self._offset_spec.transform(newdata).sum(axis=1)
        if values.shape[0] != n:
            raise ValueError("The offset and the covariates of `newdata` have different lengths.")
        return values

    def _linear_predictor(self, x: Array, offset: Array) -> Array:
        """Centered linear predictor `(x - xbar) . beta`, plus any offset (R's `type='lp'`)."""
        return (x - self._xbar) @ self.coef_ + offset

    def _linear_predictor_frame(self, x: Array, lp: Array, *, type: str, format: str | None) -> Any:
        """The linear predictor or risk score of each row, with its standard error and limits.

        The standard error of the centered linear predictor is the square root of
        `(x - xbar)' V (x - xbar)`, with `V` the robust variance on a robust or cluster fit. The
        risk score's standard error is that one times `sqrt(risk)`, as R's `predict.coxph()` has
        it, and its limits are those of the linear predictor exponentiated.
        """
        centered = x - self._xbar
        se = np.sqrt(np.einsum("ij,jk,ik->i", centered, self.vcov_, centered))
        z = float(norm.ppf(1.0 - (1.0 - self.conf_level) / 2.0))
        estimate, low, high = lp, lp - z * se, lp + z * se
        if type == "risk":
            estimate = np.exp(lp)
            se = np.sqrt(estimate) * se
            low, high = np.exp(low), np.exp(high)
        return to_dataframe(
            {
                "subject": np.arange(1, x.shape[0] + 1),
                "estimate": estimate,
                "std_error": se,
                "conf_low": low,
                "conf_high": high,
            },
            format=format,
        )

    def predict(
        self,
        newdata: Any = None,
        *,
        type: str = "lp",
        times: Any = None,
        strata: Any = None,
        conditional_after: Any = None,
        ci: bool = False,
        trajectory: Any = None,
        format: str | None = None,
    ) -> Any:
        r"""Predict from the fitted model.

        `type`{.gd-no-link} is one of `"lp"` (centered linear predictor), `"risk"` (`exp(lp)`), or
        `"survival"`. For `"survival"`, returns a frame of survival probabilities at `times`
        (defaulting to the union of all event times), one column per row of `newdata`.

        For stratified models, each subject must be assigned to a stratum. When `newdata` is
        provided, pass `strata=` with one label per row matching a stratum seen at fit time.
        When `newdata` is `None`, stratum assignments are taken from the fitted data.

        `conditional_after` (a scalar or one value per subject) predicts survival conditional
        on having already survived to that time: the returned value at time $t$ is
        $P(T > t \mid T > c) = S(t) / S(c)$, and is 1 for $t \le c$.

        With `ci=True` and `type="survival"`, the frame also carries `_lower` and `_upper` columns
        per subject: a pointwise confidence band from the cumulative-hazard standard error
        (the log transform used by R's `survfit`), at the model's `conf_level`{.gd-no-link}, with
        the upper limit capped at 1. The standard error accounts for the uncertainty in both the
        baseline hazard and the coefficients, taking the robust variance of the coefficients on a
        robust or cluster fit. With
        `ci=True` and `type="lp"` or `"risk"`, the result is a frame with one row per subject
        holding the estimate, its standard error, and its confidence limits. The standard error of
        the linear predictor is $\sqrt{(x - \bar{x})^\top V (x - \bar{x})}$, where $V$ is the
        variance of the coefficients (the robust one on a robust or cluster fit). The standard
        error of the risk score is that of the linear predictor times $\sqrt{\text{risk}}$, the
        scaling R uses, and its limits are the exponentiated limits of the linear predictor.

        `trajectory` predicts survival for a single subject whose covariates change over time.
        It is a DataFrame (any backend) with columns `tstart`, `tstop`, and one column per
        covariate in the fitted model. Each row defines a constant-covariate interval; the
        covariate values in interval $k$ apply to $(t_k^{\text{start}}, t_k^{\text{stop}}]$.
        The survival at time $t$ is accumulated as

        $$S(t) = \exp\!\Bigl(-\sum_k r_k \cdot \bigl[H_0(\min(t,\, t_k^{\text{stop}})) -
        H_0(t_k^{\text{start}})\bigr]\Bigr)$$

        where $r_k = \exp(\hat{\beta}^\top x_k)$ and the sum runs over all intervals where
        $t_k^{\text{start}} < t$. For times beyond the last interval the last covariate value
        is carried forward (the baseline hazard keeps accumulating). Mutually exclusive with
        `newdata`; requires `type="survival"`.

        Parameters
        ----------
        newdata
            Covariate design for prediction. If None, predictions are made on the fitted data. Can
            be a 2-D array or dataframe. Mutually exclusive with `trajectory`.
            A data frame may also hold other columns. The covariates are picked out by name and
            coded as they were at fit time, so the frame the model was fit on can be passed as is.
        type
            Type of prediction: `"lp"` (centered linear predictor, default), `"risk"` (exp of linear
            predictor), or `"survival"` (survival probability).
        times
            Time points at which to compute survival probabilities (for `type="survival"`). Defaults
            to the union of all event times from the fitted model.
        strata
            Stratum labels for new subjects (required when `newdata=` is provided and the model was
            fitted with `strata=`). Must have one label per row of `newdata=`, matching a stratum
            label seen at fit time. For `trajectory=`, a single stratum label for the subject.
            Ignored for non-stratified models.
        conditional_after
            Optional scalar or per-subject time for conditional survival prediction. Computes
            $P(T > t \mid T > c)$ where $c$ is the conditional_after time.
        ci
            If `True`, include standard errors or confidence limits. For `type="survival"`, this
            adds `_lower` and `_upper` columns, and works with `conditional_after=` and
            `trajectory=`. For `type="lp"` or `"risk"`, it returns a frame in place of the array.
            The default is `False`.
        trajectory
            DataFrame with columns `tstart`, `tstop`, and covariates, describing one subject's
            time-varying covariate path. See the description above. Mutually exclusive with
            `newdata`; requires `type="survival"`.
        format
            Output format, for `type="survival"` and for `ci=True`: `None` (default), `"pandas"`,
            `"polars"`, or `"pyarrow"`.

            - `None` (default): Auto-detects and tries Polars first, falls back to Pandas,
              then Pyarrow. Raises an error if no DataFrame library is installed.
            - `"pandas"`: returns pandas.DataFrame.
            - `"polars"`: returns polars.DataFrame.
            - `"pyarrow"`: returns pyarrow.Table.

        Returns
        -------
        ndarray or DataFrame
            For `type="lp"` or `"risk"`, returns a 1-D array with one prediction per row. With
            `ci=True`, it returns a DataFrame instead, with one row per subject and the columns
            `subject` (numbered from 1), `estimate`, `std_error`, `conf_low`, and `conf_high`. For
            `type="survival"`, returns a DataFrame with rows for each time point and columns for
            each subject (named `subject_1`, `subject_2`, etc.), optionally with `_lower` and
            `_upper` columns for confidence intervals. With `trajectory`, returns a DataFrame
            with a single `subject_1` column.

        Examples
        --------
        The default `type="lp"` returns the centered linear predictor as a NumPy array, one value
        per fitted subject:

        ```{python}
        import greenwood as gw

        # Load data and fit a Cox model
        lung = gw.load_dataset("lung", backend="polars")
        cox = gw.CoxPH().fit("Surv(time, status) ~ age + sex", data=lung)

        # Predict the centered linear predictor for the first five subjects
        cox.predict(type="lp")[:5]
        ```

        Passing `ci=True` gives a frame with each subject's standard error and confidence limits.
        With `type="risk"`, these are on the hazard-ratio scale, relative to a subject at the
        covariate means:

        ```{python}
        # Risk scores with standard errors for three subjects
        cox.predict(lung[:3], type="risk", ci=True, format="polars")
        ```

        With `type="survival"` and `newdata`, the result is a frame of survival
        probabilities at the requested `times`, one column per new subject. Pass `format=`
        to choose the backend (here, Polars):

        ```{python}
        # Predict survival probabilities for three subjects at 180 and 365 days
        cox.predict(
            lung[:3], type="survival", times=[180, 365], format="polars"
        )
        ```

        Passing `ci=True` adds pointwise confidence bands, and `conditional_after=` gives survival
        conditional on having already survived to a landmark time.

        With `trajectory`, survival is computed along a covariate path for a single subject:

        ```{python}
        import pandas as pd

        pbcseq = gw.load_dataset("pbcseq", backend="pandas")
        long = gw.split_episodes(
            baseline=pbcseq, visits=pbcseq, id="id", time="futime", event="status",
            visit_time="day", covariates=["bili", "albumin", "protime"], format="pandas",
        )

        # A status of 2 marks a death, and rows with missing labs are dropped at fit time
        cox = gw.CoxPH().fit(
            "Surv(tstart, tstop, status == 2) ~ bili + albumin + protime", data=long
        )

        # Subject 1's covariate path (two visits)
        tvc_path = pd.DataFrame({
            "tstart":  [0.0, 192.0],
            "tstop":   [192.0, 400.0],
            "bili":    [14.5, 21.3],
            "albumin": [2.60, 2.94],
            "protime": [12.2, 11.2],
        })
        cox.predict(trajectory=tvc_path, times=[100, 200, 300, 400], format="pandas")
        ```
        """
        if trajectory is not None:
            if newdata is not None:
                raise ValueError("trajectory and newdata are mutually exclusive.")
            if type not in ("lp", "survival"):
                raise ValueError(f"trajectory only supports type='survival', got {type!r}.")
            if conditional_after is not None:
                raise ValueError("conditional_after is not supported with trajectory.")
            return self._predict_trajectory(
                trajectory, times=times, strata=strata, ci=ci, format=format
            )

        x = self._x if newdata is None else self._design_spec.transform(newdata)
        offset = self._new_offset(newdata, x.shape[0])

        if type in ("lp", "risk"):
            lp = self._linear_predictor(x, offset)
            if ci:
                return self._linear_predictor_frame(x, lp, type=type, format=format)
            return lp if type == "lp" else np.exp(lp)
        if type == "survival":
            baseline_list = self._baseline()
            # Build per-stratum lookup: label -> (event_times, cumulative_hazard)
            stratum_baseline: dict[Any, tuple[Array, Array]] = {
                label: (bt, bh) for label, bt, bh in baseline_list
            }
            # Build per-stratum training-member index for SE computation
            stratum_members_map: dict[Any, Array] = {
                self._group_label(members): members for members, _ in self._strata_groups
            }

            # Determine query times: explicit or union of all stratum event times
            if times is None:
                all_times: list[float] = []
                for bt, _ in stratum_baseline.values():
                    all_times.extend(bt.tolist())
                query = np.unique(np.array(all_times, dtype=float))
            else:
                query = np.atleast_1d(np.asarray(times, dtype=float))

            # Assign each subject to a stratum
            if self._strata_labels is None:
                # Non-stratified: all subjects share the single baseline
                subject_strata: list[Any] = [None] * x.shape[0]
            elif newdata is None:
                subject_strata = list(self._strata_labels)
            else:
                subject_strata = _newdata_strata(strata, x.shape[0], stratum_baseline)

            n_subj = x.shape[0]
            risk = np.exp(x @ self.coef_ + offset)  # uncentered: S(t|x) = exp(-H0_s(t) * risk)
            surv = np.zeros((len(query), n_subj))

            # Validate and pre-process conditional_after before the subject loop
            c_arr: Array | None = None
            if conditional_after is not None:
                c_arr = np.atleast_1d(np.asarray(conditional_after, dtype=float))
                if c_arr.shape[0] != 1 and c_arr.shape[0] != n_subj:
                    raise ValueError("conditional_after must be a scalar or one value per subject.")

            # Compute survival per subject using their stratum's baseline
            for i, s_label in enumerate(subject_strata):
                bt, bh = stratum_baseline[s_label]
                idx = np.searchsorted(bt, query, side="right") - 1
                h0_i = np.where(idx >= 0, bh[idx.clip(min=0)], 0.0)
                if c_arr is None:
                    surv[:, i] = np.exp(-h0_i * risk[i])
                else:
                    c_i = float(c_arr[0] if c_arr.shape[0] == 1 else c_arr[i])
                    idx_c = np.searchsorted(bt, c_i, side="left") - 1
                    h0_c = float(bh[idx_c]) if idx_c >= 0 else 0.0
                    delta = np.clip(h0_i - h0_c, 0.0, None)
                    surv[:, i] = np.exp(-delta * risk[i])

            columns: dict[str, Any] = {"time": query}
            if ci:
                z = float(norm.ppf(1.0 - (1.0 - self.conf_level) / 2.0))
                se_h = np.zeros((len(query), n_subj))
                by_stratum: dict[Any, list[int]] = {}
                for i, s_label in enumerate(subject_strata):
                    by_stratum.setdefault(s_label, []).append(i)

                if c_arr is not None:
                    for s_label, subj_idx in by_stratum.items():
                        members_s = stratum_members_map[s_label]
                        for _j_idx, i in enumerate(subj_idx):
                            c_i = float(c_arr[0] if c_arr.shape[0] == 1 else c_arr[i])
                            se_s = self._cumhaz_se(
                                x[i : i + 1],
                                query,
                                stratum_members=members_s,
                                start_time=c_i,
                                offset=offset[i : i + 1],
                            )
                            se_h[:, i] = se_s[:, 0]
                else:
                    for s_label, subj_idx in by_stratum.items():
                        members_s = stratum_members_map[s_label]
                        se_s = self._cumhaz_se(
                            x[subj_idx], query, stratum_members=members_s, offset=offset[subj_idx]
                        )
                        for j_idx, i in enumerate(subj_idx):
                            se_h[:, i] = se_s[:, j_idx]

                lower = surv * np.exp(-z * se_h)
                upper = np.minimum(surv * np.exp(z * se_h), 1.0)
                for i in range(n_subj):
                    columns[f"subject_{i + 1}"] = surv[:, i]
                    columns[f"subject_{i + 1}_lower"] = lower[:, i]
                    columns[f"subject_{i + 1}_upper"] = upper[:, i]
            else:
                for i in range(n_subj):
                    columns[f"subject_{i + 1}"] = surv[:, i]
            return to_dataframe(columns, format=format)
        raise ValueError(f"Unknown predict type {type!r}; use 'lp', 'risk', or 'survival'.")

    def predict_quantile(
        self,
        newdata: Any = None,
        *,
        p: Any = 0.5,
        strata: Any = None,
        ci: bool = False,
        format: str | None = None,
    ) -> Any:
        r"""Predict survival-time quantiles for each subject.

        The quantile at failure probability $p$ is the earliest time $t$ at which the predicted
        survival curve drops to or below $1 - p$:
        $\hat{t}_p = \inf\{t : \hat{S}(t \mid x) \le 1 - p\}$.

        When `ci=True`, confidence intervals for each quantile are obtained by inverting the
        pointwise confidence bands of the survival curve (the log-transform method used by R's
        `survfit`). The lower bound of the quantile is the time at which the lower survival band
        first crosses $1 - p$, and the upper bound is the time at which the upper survival band
        first crosses $1 - p$.

        If the survival curve for a subject never reaches $1 - p$, the quantile (or the
        corresponding CI bound) is `NaN`.

        Parameters
        ----------
        newdata
            Covariate design for prediction. If `None`, predictions are made on the fitted data. Can
            be a 2-D array or DataFrame.
            A data frame may also hold other columns. The covariates are picked out by name and
            coded as they were at fit time, so the frame the model was fit on can be passed as is.
        p
            Failure probability or probabilities at which to compute quantiles. Can be a scalar
            (e.g., `0.5` for median) or array-like (e.g., `[0.25, 0.5, 0.75]` for quartiles). Must
            be in (0, 1). Default is `0.5`.
        strata
            Stratum labels for new subjects (required when `newdata` is provided and the model was
            fitted with `strata=`). One label per row of `newdata`, matching a stratum label seen at
            fit time.
        ci
            If `True`, include confidence intervals in the result. Default is `False`.
        format
            Output format: `None` (auto-detect), `"pandas"`, `"polars"`, or `"pyarrow"`.

        Returns
        -------
        DataFrame
            A DataFrame with a `p` column listing the failure probabilities, and columns
            `subject_1`, `subject_2`, etc. containing the corresponding quantile for each subject.
            With `ci=True`, additional `subject_N_lower` and `subject_N_upper` columns are included.

        Examples
        --------
        ```{python}
        import greenwood as gw

        lung = gw.load_dataset("lung", backend="polars")
        cox = gw.CoxPH().fit("Surv(time, status) ~ age + sex", data=lung)

        # Predicted survival-time quartiles for three subjects
        cox.predict_quantile(lung[:3], p=[0.25, 0.5, 0.75], format="polars")
        ```

        With confidence intervals:

        ```{python}
        cox.predict_quantile(
            lung[:3], p=0.5, ci=True, format="polars"
        )
        ```
        """
        p_arr = np.atleast_1d(np.asarray(p, dtype=float))
        if np.any(p_arr <= 0.0) or np.any(p_arr >= 1.0):
            raise ValueError("p must be in (0, 1).")

        x = self._x if newdata is None else self._design_spec.transform(newdata)

        baseline_list = self._baseline()
        stratum_baseline: dict[Any, tuple[Array, Array]] = {
            label: (bt, bh) for label, bt, bh in baseline_list
        }
        stratum_members_map: dict[Any, Array] = {
            self._group_label(members): members for members, _ in self._strata_groups
        }

        if self._strata_labels is None:
            subject_strata: list[Any] = [None] * x.shape[0]
        elif newdata is None:
            subject_strata = list(self._strata_labels)
        else:
            subject_strata = _newdata_strata(strata, x.shape[0], stratum_baseline)

        n_subj = x.shape[0]
        n_p = len(p_arr)
        offset = self._new_offset(newdata, n_subj)
        risk = np.exp(x @ self.coef_ + offset)
        quantiles = np.full((n_p, n_subj), np.nan)

        for i, s_label in enumerate(subject_strata):
            bt, bh = stratum_baseline[s_label]
            surv_at_events = np.exp(-bh * risk[i])
            for k, pk in enumerate(p_arr):
                threshold = 1.0 - pk
                idx = np.searchsorted(-surv_at_events, -threshold)
                if idx < len(bt):
                    quantiles[k, i] = bt[idx]

        columns: dict[str, Any] = {"p": p_arr}

        if ci:
            z = float(norm.ppf(1.0 - (1.0 - self.conf_level) / 2.0))
            lower = np.full((n_p, n_subj), np.nan)
            upper = np.full((n_p, n_subj), np.nan)

            by_stratum: dict[Any, list[int]] = {}
            for i, s_label in enumerate(subject_strata):
                by_stratum.setdefault(s_label, []).append(i)

            for s_label, subj_idx in by_stratum.items():
                bt, bh = stratum_baseline[s_label]
                members_s = stratum_members_map[s_label]
                se_h = self._cumhaz_se(
                    x[subj_idx], bt, stratum_members=members_s, offset=offset[subj_idx]
                )

                for j, i in enumerate(subj_idx):
                    surv_at_events = np.exp(-bh * risk[i])
                    se_h_j = se_h[:, j]

                    surv_upper = np.minimum(surv_at_events * np.exp(z * se_h_j), 1.0)
                    surv_lower = surv_at_events * np.exp(-z * se_h_j)

                    for k, pk in enumerate(p_arr):
                        threshold = 1.0 - pk
                        idx_lo = np.searchsorted(-surv_lower, -threshold)
                        if idx_lo < len(bt):
                            lower[k, i] = bt[idx_lo]
                        idx_hi = np.searchsorted(-surv_upper, -threshold)
                        if idx_hi < len(bt):
                            upper[k, i] = bt[idx_hi]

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
        strata: Any = None,
        ci: bool = False,
        format: str | None = None,
    ) -> Any:
        r"""Predict the median survival time for each subject.

        Convenience wrapper around `predict_quantile(p=0.5)`. See
        `~~greenwood.CoxPH.predict_quantile()` for full documentation.

        Parameters
        ----------
        newdata
            Covariate design for prediction. If `None`, predictions are made on the fitted data. Can
            be a 2-D array or DataFrame.
            A data frame may also hold other columns. The covariates are picked out by name and
            coded as they were at fit time, so the frame the model was fit on can be passed as is.
        strata
            Stratum labels for new subjects (required when `newdata` is provided and the model was
            fitted with `strata=`). One label per row of `newdata`.
        ci
            If `True`, include confidence intervals. Default is `False`.
        format
            Output format: `None` (auto-detect), `"pandas"`, `"polars"`, or `"pyarrow"`.

        Returns
        -------
        DataFrame
            A single-row DataFrame with columns `subject_1`, `subject_2`, etc. containing the median
            survival time for each subject. With `ci=True`, additional `subject_N_lower` and
            `subject_N_upper` columns are included.

        Examples
        --------
        ```{python}
        import greenwood as gw

        lung = gw.load_dataset("lung", backend="polars")
        cox = gw.CoxPH().fit("Surv(time, status) ~ age + sex", data=lung)

        cox.predict_median(lung[:3], format="polars")
        ```

        With confidence intervals:

        ```{python}
        cox.predict_median(lung[:3], ci=True, format="polars")
        ```
        """
        return self.predict_quantile(newdata, p=0.5, strata=strata, ci=ci, format=format)

    def predict_expectation(
        self,
        newdata: Any = None,
        *,
        tau: float,
        strata: Any = None,
        ci: bool = False,
        format: str | None = None,
    ) -> Any:
        r"""Predict the expected (restricted mean) survival time for each subject.

        The restricted mean survival time (RMST) up to horizon $\tau$ is the area under the
        predicted survival curve:
        $\mathrm{RMST}_i(\tau) = \int_0^{\tau} \hat{S}(t \mid x_i)\, dt$. For the Cox model the
        survival curve is a step function, so the integral is a sum of rectangles.

        When `ci=True`, confidence intervals are obtained by integrating the upper and lower
        pointwise survival bands (the log-transform method used by R's `survfit`). The upper
        survival band yields the upper RMST bound and vice versa.

        Parameters
        ----------
        newdata
            Covariate design for prediction. If `None`, predictions are made on the fitted data. Can
            be a 2-D array or DataFrame.
            A data frame may also hold other columns. The covariates are picked out by name and
            coded as they were at fit time, so the frame the model was fit on can be passed as is.
        tau
            The restriction time (time horizon). Must be positive.
        strata
            Stratum labels for new subjects (required when `newdata` is provided and the model was
            fitted with `strata=`). One label per row of `newdata`, matching a stratum label seen at
            fit time.
        ci
            If `True`, include confidence intervals in the result. Default is `False`.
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
        cox = gw.CoxPH().fit("Surv(time, status) ~ age + sex", data=lung)

        # Expected survival time up to one year for three subjects
        cox.predict_expectation(lung[:3], tau=365, format="polars")
        ```

        With confidence intervals:

        ```{python}
        cox.predict_expectation(lung[:3], tau=365, ci=True, format="polars")
        ```
        """
        tau_val = float(tau)
        if tau_val <= 0.0:
            raise ValueError(f"tau must be positive, got {tau_val}.")

        tau_arr = np.atleast_1d(np.asarray(tau_val, dtype=float))

        x = self._x if newdata is None else self._design_spec.transform(newdata)

        baseline_list = self._baseline()
        stratum_baseline: dict[Any, tuple[Array, Array]] = {
            label: (bt, bh) for label, bt, bh in baseline_list
        }
        stratum_members_map: dict[Any, Array] = {
            self._group_label(members): members for members, _ in self._strata_groups
        }

        if self._strata_labels is None:
            subject_strata: list[Any] = [None] * x.shape[0]
        elif newdata is None:
            subject_strata = list(self._strata_labels)
        else:
            subject_strata = _newdata_strata(strata, x.shape[0], stratum_baseline)

        n_subj = x.shape[0]
        offset = self._new_offset(newdata, n_subj)
        risk = np.exp(x @ self.coef_ + offset)
        rmst = np.full(n_subj, np.nan)

        for i, s_label in enumerate(subject_strata):
            bt, bh = stratum_baseline[s_label]
            surv_at_events = np.exp(-bh * risk[i])

            starts = np.concatenate([[0.0], bt])
            heights = np.concatenate([[1.0], surv_at_events])
            next_starts = np.concatenate([bt, [tau_val]])
            widths = np.clip(
                np.minimum(next_starts, tau_val) - np.minimum(starts, tau_val), 0.0, None
            )
            rmst[i] = float(np.sum(heights * widths))

        columns: dict[str, Any] = {"tau": tau_arr}

        if ci:
            z = float(norm.ppf(1.0 - (1.0 - self.conf_level) / 2.0))
            lower = np.full(n_subj, np.nan)
            upper = np.full(n_subj, np.nan)

            by_stratum: dict[Any, list[int]] = {}
            for i, s_label in enumerate(subject_strata):
                by_stratum.setdefault(s_label, []).append(i)

            for s_label, subj_idx in by_stratum.items():
                bt, bh = stratum_baseline[s_label]
                members_s = stratum_members_map[s_label]
                se_h = self._cumhaz_se(
                    x[subj_idx], bt, stratum_members=members_s, offset=offset[subj_idx]
                )

                starts = np.concatenate([[0.0], bt])
                next_starts = np.concatenate([bt, [tau_val]])
                widths = np.clip(
                    np.minimum(next_starts, tau_val) - np.minimum(starts, tau_val), 0.0, None
                )

                for j, i in enumerate(subj_idx):
                    surv_at_events = np.exp(-bh * risk[i])
                    se_h_j = se_h[:, j]

                    surv_lower = surv_at_events * np.exp(-z * se_h_j)
                    surv_upper = np.minimum(surv_at_events * np.exp(z * se_h_j), 1.0)

                    heights_lo = np.concatenate([[1.0], surv_lower])
                    heights_hi = np.concatenate([[1.0], surv_upper])

                    lower[i] = float(np.sum(heights_lo * widths))
                    upper[i] = float(np.sum(heights_hi * widths))

            for i in range(n_subj):
                columns[f"subject_{i + 1}"] = np.array([rmst[i]])
                columns[f"subject_{i + 1}_lower"] = np.array([lower[i]])
                columns[f"subject_{i + 1}_upper"] = np.array([upper[i]])
        else:
            for i in range(n_subj):
                columns[f"subject_{i + 1}"] = np.array([rmst[i]])

        return to_dataframe(columns, format=format)

    def _simulation_subjects(self, newdata: Any, strata: Any) -> tuple[Array, list[Any]]:
        """The relative risk and stratum of each subject to simulate."""
        x = self._x if newdata is None else self._design_spec.transform(newdata)
        if self._strata_labels is None:
            labels: list[Any] = [None] * x.shape[0]
        elif newdata is None:
            labels = list(self._strata_labels)
        else:
            known = [self._group_label(members) for members, _ in self._strata_groups]
            labels = _newdata_strata(strata, x.shape[0], known)
        offset = self._new_offset(newdata, x.shape[0])
        return np.exp(x @ self.coef_ + offset), labels

    def _inverse_times(self, risk: Array, labels: list[Any], p: Array) -> tuple[Array, Array]:
        """Survival times and statuses at failure probabilities `p` (one row per replicate).

        The time is the first one at which the subject's survival curve drops to `1 - p` or
        below. A curve that stays above it ends censored at the last time in its stratum.
        """
        baseline = {label: (bt, bh) for label, bt, bh in self._baseline()}
        time = np.empty(p.shape)
        status = np.ones(p.shape)
        for i, label in enumerate(labels):
            bt, bh = baseline[label]
            surv = np.exp(-bh * risk[i])
            at = np.searchsorted(-surv, -(1.0 - p[:, i]))
            beyond = at >= bt.shape[0]
            time[:, i] = bt[np.minimum(at, bt.shape[0] - 1)]
            status[beyond, i] = 0.0
        return time, status

    def simulate(
        self,
        newdata: Any = None,
        *,
        strata: Any = None,
        n_sim: int = 1,
        censor_time: Any = None,
        seed: int | None = None,
        format: str | None = None,
    ) -> Any:
        r"""Simulate survival times from the fitted model.

        Each subject's time is drawn from its predicted survival curve
        $\hat{S}(t \mid x) = \exp\{-\hat{H}_0(t) \exp(x^\top \hat{\beta})\}$ by the inverse
        transform. A draw $u$ from the uniform distribution on $(0, 1)$ gives the first time at
        which the curve drops to $1 - u$ or below, the quantile at failure probability $u$ (see
        `predict_quantile()`). The curve is a step function, so the times are the distinct times
        of the fitted data in the subject's stratum.

        The baseline hazard isn't estimated past the last time in a stratum. A draw that the
        curve never reaches, which happens when the curve ends above 0, is censored at that last
        time (status 0). The draws use the estimates as if they were the true values, so the
        times vary through the draws alone.

        Parameters
        ----------
        newdata
            Covariate values of the subjects to simulate, one per row. A 2-D array or DataFrame,
            or `None` (the default). If `None`, the rows the model was fit on are used, with their
            strata, so each replicate has the size and covariates of the training data.
        strata
            Stratum labels for the subjects in `newdata` (required when it's given and the model
            was fitted with strata). One label per row, matching a stratum seen at fit time.
        n_sim
            The number of replicates. Default is `1`.
        censor_time
            A censoring time, as one number for every subject or one per subject. A simulated
            time beyond it is cut back to it and censored (status 0). Default is `None`, which
            censors only the draws beyond the end of the curve.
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
        Draw three survival times for each of two patients:

        ```{python}
        import greenwood as gw

        lung = gw.load_dataset("lung", backend="polars")
        cox = gw.CoxPH().fit("Surv(time, status) ~ age + sex", data=lung)

        cox.simulate(lung[:2], n_sim=3, seed=1, format="polars")
        ```
        """
        risk, labels = self._simulation_subjects(newdata, strata)
        p = draw_uniforms(n_sim, risk.shape[0], seed)
        time, status = self._inverse_times(risk, labels, p)
        return simulation_frame(time, status, censor_time=censor_time, format=format)

    def adjusted_survival(
        self,
        variable: str,
        *,
        data: Any,
        values: Any = None,
        times: Any = None,
        format: str | None = None,
    ) -> Any:
        r"""Covariate-adjusted survival curves: the average curve with one variable set to a value.

        For each value $a$ of `variable`, every row of `data` is given that value, keeping its
        other covariates, and the model's survival curves for the rows are averaged:

        $$\bar{S}_a(t) = \frac{1}{n} \sum_{i=1}^{n} \hat{S}(t \mid a, x_i).$$

        This is direct standardization (the g-formula). The curves compare the values of `variable`
        in one population, the rows of `data`, so they differ only through `variable`. A curve
        for a subject at the covariate means, by contrast, describes no one in particular, and a
        Kaplan-Meier curve per group also reflects how the groups differ in their other
        covariates.

        Parameters
        ----------
        variable
            The column to set. It must be a covariate of the model or one of its strata columns.
        data
            The rows to average over (any data frame backend). It needs every column the model
            reads, and each row's stratum is read from it too. This is usually the data the model
            was fit to.
        values
            The values of `variable` to set, one curve each. The default is every value in
            `data`, in group order.
        times
            The times at which to report the curves. The default is the model's event times.
        format
            Output format: `None` (default), `"pandas"`, `"polars"`, or `"pyarrow"`.

        Returns
        -------
        `pandas.DataFrame`, `polars.DataFrame`, or `pyarrow.Table`
            One row per value and time, with the columns:

            - `strata`: the curve's label, such as `"sex=1"`.
            - `time`: the time.
            - `estimate`: the adjusted survival probability.
            - `std_error`: its standard error.
            - `conf_low`, `conf_high`: the confidence limits at the model's
              `conf_level`{.gd-no-link}.

        Details
        -------
        A row of `data` is skipped when it's missing a covariate other than `variable`, so every
        curve averages over the same rows. Each row counts once, whatever its case weight in the
        fit.

        The standard error comes from the influence function of the whole estimate. It covers the
        uncertainty in the coefficients and the baseline hazard (with the fit's tie handling), and
        in the average over the rows of `data`. Each row's influence is the derivative of the
        estimate with respect to its case weight, scaled by the weight, and a clustered fit sums
        it within clusters, as the robust variance of the coefficients does. When `data` holds the
        rows the model was fit to (after the rows the fit couldn't use are dropped), each row's
        influence on the fit and on the average are added together. Otherwise `data` is treated
        as a sample independent of the fit's.

        The confidence limits are taken on the log scale, as for the model's predicted curves,
        and the upper limit is capped at 1.

        A model with a shared frailty or with `ties="exact"` isn't supported. A model's offset
        enters each row's curve, so it must be readable from `data`. With strata, the strata must
        come from columns (a `strata()` term in the formula, or `strata=` naming a column), so
        that they can be read from `data`.

        Examples
        --------
        Adjust the survival curves for sex for age and ECOG performance status:

        ```{python}
        import greenwood as gw

        lung = gw.load_dataset("lung", backend="polars").drop_nulls("ph.ecog")
        cox = gw.CoxPH().fit("Surv(time, status) ~ sex + age + ph.ecog", data=lung)
        cox.adjusted_survival(variable="sex", data=lung, times=[180, 365, 730], format="polars")
        ```

        The variable can also be a stratum, with each stratum's own baseline hazard:

        ```{python}
        cox = gw.CoxPH().fit("Surv(time, status) ~ age + ph.ecog + strata(sex)", data=lung)
        cox.adjusted_survival(variable="sex", data=lung, times=[180, 365, 730], format="polars")
        ```
        """
        from ._adjusted import adjusted_survival

        return adjusted_survival(
            self, variable, data=data, values=values, times=times, format=format
        )

    def _predict_trajectory(
        self,
        trajectory: Any,
        *,
        times: Any = None,
        strata: Any = None,
        ci: bool = False,
        format: str | None = None,
    ) -> Any:
        """Compute survival at `times` for a single subject with time-varying covariates.

        `trajectory` is a DataFrame with columns `tstart`, `tstop`, and one column per covariate.
        Each row defines a constant-covariate interval. The last interval is extended to infinity
        for extrapolation (LOCF). See `predict()` for the formula.
        """
        import narwhals as nw  # pyright: ignore[reportMissingImports]

        traj_nw = nw.from_native(trajectory, eager_only=True)

        missing = [c for c in ("tstart", "tstop") if c not in traj_nw.columns]
        if missing:
            raise ValueError(
                f"trajectory is missing required column(s): {missing}. "
                "trajectory must have 'tstart', 'tstop', and the model's covariate columns."
            )

        cov_cols = [c for c in traj_nw.columns if c not in ("tstart", "tstop")]
        if not cov_cols:
            raise ValueError("trajectory has no covariate columns (only tstart and tstop).")

        traj_frame = nw.to_native(traj_nw.select(cov_cols))
        x_traj = self._design_spec.transform(traj_frame)
        offset_traj = self._new_offset(traj_frame, x_traj.shape[0])
        tstart = np.asarray(traj_nw["tstart"].to_list(), dtype=float)
        tstop = np.asarray(traj_nw["tstop"].to_list(), dtype=float)

        if np.any(tstart >= tstop):
            raise ValueError("trajectory: every tstart must be strictly less than tstop.")
        if np.any(tstart < 0):
            raise ValueError("trajectory: tstart values must be non-negative.")

        # Determine stratum and get baseline (bt, bh)
        baseline_list = self._baseline()
        if self._strata_labels is None:
            s_label: Any = None
        else:
            if strata is None:
                raise ValueError(
                    "strata= is required when predicting from a stratified model with trajectory."
                )
            s_label = strata
        bt: Array
        bh: Array
        found = [(bt_, bh_) for lbl, bt_, bh_ in baseline_list if lbl == s_label]
        if not found:
            known = sorted((lbl for lbl, _, _ in baseline_list), key=str)
            raise ValueError(
                f"strata={s_label!r} was not seen at fit time (known strata: {known})."
            )
        bt, bh = found[0]

        def _h0_at(t: Array) -> Array:
            idx = np.searchsorted(bt, t, side="right") - 1
            return np.where(idx >= 0, bh[idx.clip(min=0)], 0.0)

        # Determine query times
        query = np.unique(bt) if times is None else np.atleast_1d(np.asarray(times, dtype=float))

        # Warn when query times exceed the trajectory range (extrapolation is active)
        last_tstop = float(tstop[-1])
        extrap = query[query > last_tstop]
        if extrap.size > 0:
            warnings.warn(
                f"trajectory ends at {last_tstop}; {extrap.size} query time(s) exceed this "
                "and are extrapolated using the last interval's covariate values.",
                UserWarning,
                stacklevel=3,
            )

        # Risk per interval: r_k = exp(beta' x_k + o_k)
        risk_k = np.exp(x_traj @ self.coef_ + offset_traj)  # (n_intervals,)

        # H_0 evaluated at tstart and tstop of each interval
        h0_tstart = _h0_at(tstart)  # (n_intervals,)
        h0_tstop = _h0_at(tstop)  # (n_intervals,)
        h0_query = _h0_at(query)  # (n_query,)

        # For each (query_j, interval_k):
        #   if query_j <= tstart_k          : contribution = 0
        #   if tstart_k < query_j < tstop_k : contribution = r_k * (H0(query_j) - H0(tstart_k))
        #   if query_j >= tstop_k           : contribution = r_k * (H0(tstop_k) - H0(tstart_k))
        # For query_j > last tstop (extrapolation): last interval acts as if tstop = +inf,
        # so the "query >= tstop" branch never fires for the last interval when query > tstop[-1].
        # We handle this by treating the last interval's tstop as max(tstop[-1], query_j).

        q = query[:, np.newaxis]  # (n_query, 1)
        ts = tstart[np.newaxis, :]  # (1, n_intervals)
        te = tstop[np.newaxis, :]  # (1, n_intervals)
        h0_ts = h0_tstart[np.newaxis, :]  # (1, n_intervals)
        h0_te = h0_tstop[np.newaxis, :]  # (1, n_intervals)
        h0_q = h0_query[:, np.newaxis]  # (n_query, 1)

        # For the last interval only, treat tstop as max(tstop[-1], query_j) so that
        # extrapolation uses h0(query_j) rather than the capped h0(tstop[-1]).
        is_last = np.zeros(len(tstart), dtype=bool)
        is_last[-1] = True
        is_last_row = is_last[np.newaxis, :]  # (1, n_intervals)

        # H_0 at the upper bound of each interval for each query time
        h0_upper = np.where(
            is_last_row & (q > te),  # extrapolation: last interval, query > tstop
            h0_q,
            np.where(q >= te, h0_te, h0_q),  # full interval or partial
        )

        contrib = risk_k[np.newaxis, :] * np.maximum(0.0, h0_upper - h0_ts)
        contrib = np.where(q > ts, contrib, 0.0)  # zero out intervals not yet started

        H = contrib.sum(axis=1)  # (n_query,)
        surv = np.exp(-H)

        columns: dict[str, Any] = {"time": query}
        if ci:
            z = float(norm.ppf(1.0 - (1.0 - self.conf_level) / 2.0))
            stratum_members_map: dict[Any, Array] = {
                self._group_label(members): members for members, _ in self._strata_groups
            }
            members_s = stratum_members_map[s_label]
            se_h = self._trajectory_cumhaz_se(
                x_traj,
                tstart,
                tstop,
                query,
                stratum_members=members_s,
                is_last=is_last,
                offset=offset_traj,
            )
            lower = surv * np.exp(-z * se_h)
            upper = np.minimum(surv * np.exp(z * se_h), 1.0)
            columns["subject_1"] = surv
            columns["subject_1_lower"] = lower
            columns["subject_1_upper"] = upper
        else:
            columns["subject_1"] = surv
        return to_dataframe(columns, format=format)

    def _cumhaz_var_components(
        self, *, stratum_members: Array | None = None
    ) -> tuple[Array, Array, Array, Array]:
        """Pre-compute the per-event-time cumulative variance components.

        Returns (et, cum_part1, cum_dl0, cum_xbar_dl0) where et are the unique event times. These
        arrays are reused by `_cumhaz_se` and `_trajectory_cumhaz_se`.

        For Efron ties, the m deaths at a time are spread over m steps, the j-th with risk-set sum
        s0 - (j / m) d0, where d0 is the deaths' share. The hazard increment, its variance, and the
        covariate-mean term are the averages over the steps, scaled by the weighted death count.
        """
        xr, entry, exit_, event, w = self._x, self._entry, self._exit, self._event, self._weight
        if stratum_members is not None:
            xr = xr[stratum_members]
            entry = entry[stratum_members]
            exit_ = exit_[stratum_members]
            event = event[stratum_members]
            w = w[stratum_members]
            rm = self._risk_multiplier[stratum_members]
        else:
            rm = self._risk_multiplier
        ev = event.astype(bool)
        rs = np.exp(xr @ self.coef_) * w * rm
        et, at = np.unique(exit_[ev], return_inverse=True)
        n_times = len(et)
        rx = xr * rs[:, None]
        s0 = _at_risk_sums(entry, exit_, rs, et)
        s1 = _at_risk_sums(entry, exit_, rx, et)

        def by_time(index: Array, values: Array) -> Array:
            """Sum `values` (one entry or row per death) within each event time."""
            if values.ndim == 1:
                return np.bincount(index, weights=values, minlength=n_times)
            out = np.zeros((n_times, values.shape[1]))
            for j in range(values.shape[1]):
                out[:, j] = np.bincount(index, weights=values[:, j], minlength=n_times)
            return out

        d = by_time(at, w[ev])
        if self.ties == "efron":
            m = np.bincount(at, minlength=n_times)
            d0 = by_time(at, rs[ev])
            d1 = by_time(at, rx[ev])
            # Step j of the m tied deaths at a time takes the fraction j / m of their risk out.
            k = np.sort(at, kind="stable")
            frac = (np.arange(len(k)) - np.searchsorted(k, k, side="left")) / m[k]
            denom = s0[k] - frac * d0[k]
            scale = d / m
            dl0 = scale * by_time(k, 1.0 / denom)
            part1 = scale * by_time(k, 1.0 / denom**2)
            steps = (s1[k] - frac[:, None] * d1[k]) / denom[:, None] ** 2
            xbar_dl0 = scale[:, None] * by_time(k, steps)
        else:
            dl0 = d / s0
            part1 = d / s0**2
            xbar_dl0 = s1 / s0[:, None] * dl0[:, None]
        return et, np.cumsum(part1), np.cumsum(dl0), np.cumsum(xbar_dl0, axis=0)

    def _cumhaz_se(
        self,
        x_new: Array,
        query: Array,
        *,
        stratum_members: Array | None = None,
        start_time: float | None = None,
        offset: Array | None = None,
    ) -> Array:
        """Standard error of the cumulative hazard `H(t | x)` at `query` times, per subject.

        Uses the two-part variance (baseline variability plus the delta-method term for coefficient
        uncertainty), in the Breslow or Efron form to match the fit's ties. The coefficient term
        uses `vcov_`, so robust and cluster fits carry their sandwich variance through. This
        matches R `survfit.coxph`'s `std.chaz`. `offset=` is the subjects' offsets, if any.

        `stratum_members=` restricts baseline-variance summation to the specified training indices
        (i.e., one stratum), while coefficient uncertainty still uses the full model vcov.

        `start_time=` computes SE for the conditional cumulative hazard H(t) - H(start_time),
        matching R's `survfit(..., start.time=)`.
        """
        et, cum_part1, cum_dl0, cum_xbar_dl0 = self._cumhaz_var_components(
            stratum_members=stratum_members
        )

        r0 = np.exp(x_new @ self.coef_ + (0.0 if offset is None else offset))  # (n_subj,)
        vcov = self.vcov_
        se = np.zeros((query.shape[0], x_new.shape[0]))
        qi = np.searchsorted(et, query, side="right") - 1

        c_part1 = 0.0
        c_dl0 = 0.0
        c_xbar_dl0 = np.zeros(x_new.shape[1])
        if start_time is not None:
            ci = int(np.searchsorted(et, start_time, side="left") - 1)
            if ci >= 0:
                c_part1 = cum_part1[ci]
                c_dl0 = cum_dl0[ci]
                c_xbar_dl0 = cum_xbar_dl0[ci]

        # Query times before the first event time, or with no events since `start_time`, keep 0.
        rows = np.nonzero(qi >= 0)[0]
        k = qi[rows]
        bp1 = cum_part1[k] - c_part1
        rows, k, bp1 = rows[bp1 > 0.0], k[bp1 > 0.0], bp1[bp1 > 0.0]
        dl0 = cum_dl0[k] - c_dl0
        xbar_dl0 = cum_xbar_dl0[k] - c_xbar_dl0
        # One subject at a time across all query times, which keeps memory to (times, p).
        for i in range(x_new.shape[0]):
            qmat = r0[i] * (x_new[i][None, :] * dl0[:, None] - xbar_dl0)
            var_h = r0[i] ** 2 * bp1 + np.einsum("tp,pq,tq->t", qmat, vcov, qmat)
            se[rows, i] = np.sqrt(np.clip(var_h, 0.0, None))
        return se

    def _trajectory_cumhaz_se(
        self,
        x_traj: Array,
        tstart: Array,
        tstop: Array,
        query: Array,
        *,
        stratum_members: Array | None = None,
        is_last: Array | None = None,
        offset: Array | None = None,
    ) -> Array:
        """Standard error of the trajectory cumulative hazard at `query` times.

        The trajectory cumulative hazard is a sum of per-interval contributions
        H_traj(t) = sum_k r_k * (H0(u_k) - H0(l_k)) where each interval k has its own covariate
        vector x_k and risk score r_k = exp(x_k @ beta). The variance uses the same two-part form
        as `_cumhaz_se`, summed across active intervals. `offset=` is the intervals' offsets.
        """
        et, cum_part1, cum_dl0, cum_xbar_dl0 = self._cumhaz_var_components(
            stratum_members=stratum_members
        )

        risk_k = np.exp(x_traj @ self.coef_ + (0.0 if offset is None else offset))
        vcov = self.vcov_
        p = x_traj.shape[1]
        se = np.zeros(query.shape[0])

        if is_last is None:
            is_last_arr = np.zeros(len(tstart), dtype=bool)
            is_last_arr[-1] = True
        else:
            is_last_arr = is_last

        for j, t in enumerate(query):
            baseline_var = 0.0
            qmat_total = np.zeros(p)

            for k in range(len(tstart)):
                if t <= tstart[k]:
                    continue

                l_k = tstart[k]
                u_k = t if is_last_arr[k] and t > tstop[k] else min(t, tstop[k])

                li = int(np.searchsorted(et, l_k, side="right") - 1)
                ui = int(np.searchsorted(et, u_k, side="right") - 1)

                if ui < 0:
                    continue

                bp1_l = cum_part1[li] if li >= 0 else 0.0
                bp1_u = cum_part1[ui]
                baseline_var += risk_k[k] ** 2 * (bp1_u - bp1_l)

                dl0_l = cum_dl0[li] if li >= 0 else 0.0
                dl0_u = cum_dl0[ui]
                xdl0_l = cum_xbar_dl0[li] if li >= 0 else np.zeros(p)
                xdl0_u = cum_xbar_dl0[ui]

                qmat_total += risk_k[k] * (x_traj[k] * (dl0_u - dl0_l) - (xdl0_u - xdl0_l))

            var_h = baseline_var + qmat_total @ vcov @ qmat_total
            se[j] = float(np.sqrt(max(var_h, 0.0)))
        return se

    @staticmethod
    def _baseline_cumhaz_at(
        base_times: Array, base_cumhaz: Array, conditional_after: Any, x: Array
    ) -> Array:
        """Baseline cumulative hazard at `conditional_after`, broadcast to one value per subject."""
        c = np.asarray(conditional_after, dtype=float)
        if c.ndim == 0:
            c = np.full(x.shape[0], float(c))
        if c.shape[0] != x.shape[0]:
            raise ValueError("conditional_after must be a scalar or one value per subject.")
        idx_c = np.searchsorted(base_times, c, side="right") - 1
        return np.where(idx_c >= 0, base_cumhaz[idx_c.clip(min=0)], 0.0)

    # -- residuals & diagnostics ---------------------------------------------

    _RESIDUAL_TYPES = frozenset(
        {
            "martingale",
            "deviance",
            "score",
            "schoenfeld",
            "scaledsch",
            "dfbeta",
            "dfbetas",
            "leverage",
        }
    )

    def residuals(self, type: str = "martingale", *, format: str | None = None) -> Any:
        r"""Return diagnostic residuals from the fitted Cox model.

        Parameters
        ----------
        type
            Type of residuals to return:

            - `"martingale"` (default): One per observation, range $(-\infty, 1]$. Positive values
            indicate underestimated risk.
            - `"deviance"`: Normalized martingale residuals, more symmetrically distributed. Useful
            for detecting outliers.
            - `"score"`: Efficient score residuals, one row per observation and one column per
            covariate. Used to construct the robust (sandwich) variance estimator.
            - `"schoenfeld"`: One row per event, one column per covariate. Useful for checking the
            proportional-hazards assumption.
            - `"scaledsch"`: Scaled Schoenfeld residuals (Grambsch-Therneau), one row per event.
            Under the PH assumption, the expected value at each event time equals the true
            coefficient.
            - `"dfbeta"`: Approximate change in each coefficient if observation $i$ were deleted.
            One row per observation, one column per covariate.
            - `"dfbetas"`: Standardized dfbeta (dfbeta divided by the coefficient SE). Comparable
            across covariates on different scales.
            - `"leverage"`: Hat-matrix diagonal. Measures each observation's influence on the
            fitted values. Values near 0 have little leverage; values close to 1 dominate the fit.
            One value per observation.

        format
            Output format for multi-column residual types: `None` (auto-detect), `"pandas"`,
            `"polars"`, or `"pyarrow"`. Returns a numpy array for `"martingale"`, `"deviance"`,
            and `"leverage"`.

        Returns
        -------
        ndarray or DataFrame
            For `"martingale"`, `"deviance"`, and `"leverage"`: a 1-D array (one value per
            observation). For all other types: a DataFrame with one column per covariate.

        Examples
        --------
        ```{python}
        import greenwood as gw

        lung = gw.load_dataset("lung", backend="polars")
        cox = gw.CoxPH().fit("Surv(time, status) ~ age + sex", data=lung)

        cox.residuals(type="martingale")[:5]
        ```

        ```{python}
        cox.residuals(type="dfbeta", format="polars")
        ```
        """
        if self.ties == "exact" and type in _SCORE_RESIDUALS:
            raise ValueError(f'{type} residuals are not available with ties="exact".')
        if type == "martingale":
            return self._martingale_residuals()
        if type == "deviance":
            mart = self._martingale_residuals()
            event = self._event.astype(float)
            with np.errstate(divide="ignore", invalid="ignore"):
                log_term = np.where(event > mart, np.log(event - mart), 0.0)
            return np.sign(mart) * np.sqrt(-2.0 * (mart + event * log_term))
        if type == "schoenfeld":
            residuals, _, _ = self._event_contributions()
            arr = np.array(residuals)
            data = {name: arr[:, j] for j, name in enumerate(self.term_names_)}
            return to_dataframe(data, format=format)
        if type == "scaledsch":
            residuals, _, _ = self._event_contributions()
            arr = np.array(residuals)
            scaled = arr @ self.naive_vcov_ * len(residuals) + self.coef_[None, :]
            data = {name: scaled[:, j] for j, name in enumerate(self.term_names_)}
            return to_dataframe(data, format=format)
        if type == "score":
            scores = self._score_residuals(self.coef_)
            data = {name: scores[:, j] for j, name in enumerate(self.term_names_)}
            return to_dataframe(data, format=format)
        if type == "dfbeta":
            dfb = self._dfbeta()
            data = {name: dfb[:, j] for j, name in enumerate(self.term_names_)}
            return to_dataframe(data, format=format)
        if type == "dfbetas":
            dfbs = self._dfbeta() / self.naive_std_error_[None, :]
            data = {name: dfbs[:, j] for j, name in enumerate(self.term_names_)}
            return to_dataframe(data, format=format)
        if type == "leverage":
            scores = self._score_residuals(self.coef_)
            dfb = scores @ self.naive_vcov_
            return np.sum(dfb * scores, axis=1)
        valid = "', '".join(sorted(self._RESIDUAL_TYPES))
        raise ValueError(f"Unknown residual type {type!r}; use one of '{valid}'.")

    def influence_diagnostics(self, *, format: str | None = None) -> Any:
        """Return a DataFrame of per-observation influence diagnostics.

        Combines leverage, martingale residuals, deviance residuals, dfbeta, dfbetas, and an
        approximate likelihood-displacement statistic into a single table for identifying
        influential observations.

        The likelihood displacement for observation $i$ is
        $\\text{ld}_i = \\Delta\\hat{\\beta}_i^\\top \\, V^{-1} \\, \\Delta\\hat{\\beta}_i$
        where $\\Delta\\hat{\\beta}_i$ is the dfbeta vector and $V$ is the naive variance-covariance
        matrix.

        Parameters
        ----------
        format
            Output format: `None` (auto-detect), `"pandas"`, `"polars"`, or `"pyarrow"`.

        Returns
        -------
        DataFrame
            One row per observation with columns: `leverage`, `martingale`, `deviance`,
            `dfbeta_<term>`, `dfbetas_<term>`, and `ld` (likelihood displacement).

        Examples
        --------
        Compute influence diagnostics for a Cox model fit on the `lung` dataset. High
        values of `ld` (likelihood displacement) flag observations whose removal would
        most change the fitted coefficients:

        ```{python}
        import greenwood as gw

        lung = gw.load_dataset("lung", backend="polars")
        cox = gw.CoxPH().fit("Surv(time, status) ~ age + sex", data=lung)

        diag = cox.influence_diagnostics(format="polars")
        diag
        ```

        Sort by likelihood displacement to find the most influential subjects:

        ```{python}
        diag.sort("ld", descending=True).head(5)
        ```
        """
        scores = self._score_residuals(self.coef_)
        dfb = self._dfbeta()
        dfbs = dfb / self.naive_std_error_[None, :]
        leverage = np.sum((scores @ self.naive_vcov_) * scores, axis=1)
        mart = self._martingale_residuals()
        event = self._event.astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_term = np.where(event > mart, np.log(event - mart), 0.0)
        dev = np.sign(mart) * np.sqrt(-2.0 * (mart + event * log_term))

        info_inv = np.linalg.solve(self.naive_vcov_, np.eye(self.naive_vcov_.shape[0]))
        ld = np.sum(dfb @ info_inv * dfb, axis=1)

        data: dict[str, Any] = {
            "leverage": leverage,
            "martingale": mart,
            "deviance": dev,
        }
        for j, name in enumerate(self.term_names_):
            data[f"dfbeta_{name}"] = dfb[:, j]
        for j, name in enumerate(self.term_names_):
            data[f"dfbetas_{name}"] = dfbs[:, j]
        data["ld"] = ld
        return to_dataframe(data, format=format)

    def _martingale_residuals(self) -> Array:
        """Martingale residuals: each row's events minus its expected events over (entry, exit]."""
        risk, a, _, _ = self._row_sums(self.coef_)
        return self._event.astype(float) - risk * a

    def _event_contributions(self) -> tuple[list[Array], list[float], list[Array]]:
        """Per-event Schoenfeld residual, event time, and risk-set covariance share.

        Iterates strata then event times. Risk sets are confined to the stratum. For tied Efron
        events, the risk mean is averaged and the covariance split across the ties.

        Uses reverse cumulative sums for risk-set aggregates (s0, s1, s2) so each event time is
        O(p^2) instead of O(n).
        """
        p = self.coef_.shape[0]
        risk_score = np.exp(self._x @ self.coef_) * self._weight * self._risk_multiplier
        residuals: list[Array] = []
        times: list[float] = []
        covariances: list[Array] = []
        for members, event_times in self._strata_groups:
            xs = self._x[members]
            es = self._entry[members]
            xx = self._exit[members]
            ev = self._event[members]
            rs = risk_score[members]

            has_late_entry = bool(np.any(es > 0))

            order = np.argsort(xx, kind="mergesort")
            xx_sorted = xx[order]
            rs_sorted = rs[order]
            xs_sorted = xs[order]

            rcs0 = np.cumsum(rs_sorted[::-1])[::-1].copy()
            wrx = xs_sorted * rs_sorted[:, None]
            rcs1 = np.cumsum(wrx[::-1], axis=0)[::-1].copy()
            wrx2_flat = (xs_sorted[:, :, None] * wrx[:, None, :]).reshape(-1, p * p)
            rcs2_flat = np.cumsum(wrx2_flat[::-1], axis=0)[::-1].copy()

            entry_vals = np.empty(0)
            ecs0 = np.empty(0)
            ecs1 = np.empty((0, p))
            ecs2 = np.empty((0, p * p))
            if has_late_entry:
                es_sorted = es[order]
                entry_order = np.argsort(es_sorted, kind="mergesort")
                entry_vals = es_sorted[entry_order]
                e_rs = rs_sorted[entry_order]
                e_wrx = wrx[entry_order]
                e_wrx2 = wrx2_flat[entry_order]
                ecs0 = np.cumsum(e_rs)
                ecs1 = np.cumsum(e_wrx, axis=0)
                ecs2 = np.cumsum(e_wrx2, axis=0)

            n_s = len(xx_sorted)
            exit_idx = np.searchsorted(xx_sorted, event_times, side="left")

            ev_mask = ev.astype(bool)
            die_exits = xx[ev_mask]
            die_local = np.nonzero(ev_mask)[0]
            die_order = np.argsort(die_exits, kind="mergesort")
            die_local_sorted = die_local[die_order]
            die_exits_sorted = die_exits[die_order]
            die_left = np.searchsorted(die_exits_sorted, event_times, side="left")
            die_right = np.searchsorted(die_exits_sorted, event_times, side="right")

            for k, t in enumerate(event_times):
                j = exit_idx[k]
                s0 = float(rcs0[j]) if j < n_s else 0.0
                s1 = rcs1[j].copy() if j < n_s else np.zeros(p)
                s2 = rcs2_flat[j].copy().reshape(p, p) if j < n_s else np.zeros((p, p))

                if has_late_entry:
                    cut = np.searchsorted(entry_vals, t, side="left")
                    if cut < len(entry_vals):
                        s0 -= float(ecs0[-1]) - (float(ecs0[cut - 1]) if cut > 0 else 0.0)
                        s1 -= ecs1[-1] - (ecs1[cut - 1] if cut > 0 else 0.0)
                        s2 -= (ecs2[-1] - (ecs2[cut - 1] if cut > 0 else 0.0)).reshape(p, p)

                d_idx = die_local_sorted[die_left[k] : die_right[k]]

                if self.ties != "efron":  # Breslow, which exact ties use too
                    xbar = s1 / s0
                    cov = s2 / s0 - np.outer(xbar, xbar)
                else:  # efron
                    dr = rs[d_idx]
                    dx = xs[d_idx]
                    d0 = dr.sum()
                    d1 = (dx * dr[:, None]).sum(axis=0)
                    d2 = (dx * dr[:, None]).T @ dx
                    m = len(d_idx)
                    means = [(s1 - (tie / m) * d1) / (s0 - (tie / m) * d0) for tie in range(m)]
                    xbar = np.mean(means, axis=0)
                    cov = np.zeros_like(s2)
                    for tie in range(m):
                        f = tie / m
                        z1 = (s1 - f * d1) / (s0 - f * d0)
                        cov += (s2 - f * d2) / (s0 - f * d0) - np.outer(z1, z1)
                    cov = cov / m
                for xi in xs[d_idx]:
                    residuals.append(xi - xbar)
                    times.append(float(t))
                    covariances.append(cov)
        return residuals, times, covariances

    def cox_zph(
        self,
        *,
        transform: str = "identity",
        breaks: list[float] | tuple[float, ...] | None = None,
    ) -> ZPHResult:
        """Test the proportional-hazards assumption (Grambsch-Therneau).

        The Cox model assumes that the hazard ratio between any two subjects is constant over time
        (proportional hazards). If this assumption is violated (for example, if a treatment effect
        diminishes over time) the Cox estimates may be biased. This test checks for violations by
        regressing scaled Schoenfeld residuals on time.

        Large test statistics or small p-values (typically p < 0.05) suggest the
        proportional-hazards assumption is violated for that covariate. When violated, consider
        stratified analysis (separate baseline hazards per stratum), time-dependent covariates, or
        time-varying coefficients.

        Parameters
        ----------
        transform
            Transformation to apply to time when computing the test. Options are:

            - `"identity"` (default): Use time as-is. Regression on raw time.
            - `"log"`: Use log(time). Regression on log-transformed time.
            - `"km"`: Use `1 - KM(t-)`, where KM is the marginal Kaplan-Meier estimate (ignoring
            covariates) evaluated just before each event time. This maps the time axis onto the
            probability scale.
            - `"rank"`: Use the rank of each event time (with average ranks for ties). Equivalent to
            a rank-based correlation test.
        breaks
            Time points at which to split the follow-up into windows. When provided, the test is run
            within each resulting time interval in addition to the overall test, revealing where in
            time the proportional-hazards assumption breaks down. For example, `breaks=[180, 365]`
            produces three windows: `(0, 180]`, `(180, 365]`, and `(365, inf]`. Windows with fewer
            than 2 events are skipped.

        Returns
        -------
        ZPHResult
            An object containing per-term test results (`per_term` dict) and a global test
            (`global_test` dict) across all covariates. Each includes chi-squared statistic, degrees
            of freedom, and p-value. When `breaks` is provided, the result also contains `windows`,
            a list of `ZPHWindowResult` objects with per-window test statistics. Access results via
            `.to_frame()` or `.to_frame(detail="windows")`.

        Details
        -------
        The test uses scaled Schoenfeld residuals, which under the null hypothesis (proportional
        hazards) have a known asymptotic distribution. The test statistic is approximately
        chi-squared with 1 df for each term, and chi-squared with degrees of freedom equal to the
        number of terms for the global test.

        Schoenfeld residuals are weighted by the variance-covariance matrix of the risk set at each
        event time. The regression accounts for the constraint that Schoenfeld residuals sum to
        zero.

        Examples
        --------
        The test returns a `ZPHResult` summarizing per-term and global p-values:

        ```{python}
        import greenwood as gw

        lung = gw.load_dataset("lung", backend="polars")
        cox = gw.CoxPH().fit("Surv(time, status) ~ age + sex", data=lung)

        zph = cox.cox_zph()
        zph
        ```

        The full statistics are available as a tidy frame, one row per term plus a `GLOBAL` row.
        Pass `format=` to choose the backend (here, Polars):

        ```{python}
        zph.to_frame(format="polars")
        ```

        Split the follow-up at day 180 and day 365 to test proportional hazards within each time
        window. This reveals whether PH violations are concentrated early or late:

        ```{python}
        zph_w = cox.cox_zph(breaks=[180, 365])
        zph_w.to_frame(detail="windows", format="polars")
        ```
        """
        _valid_transforms = ("identity", "log", "km", "rank")
        if transform not in _valid_transforms:
            raise ValueError(f"transform must be one of {_valid_transforms!r}, got {transform!r}.")

        residuals, times, covariances = self._event_contributions()
        t = np.array(times)
        if transform == "identity":
            g = t
        elif transform == "log":
            g = np.log(t)
        elif transform == "km":
            km_times = np.sort(np.unique(self._exit[self._event]))
            # Vectorized KM: compute n_at_risk and n_event at each km_time using
            # reverse cumsums (exit) and forward cumsums (entry) instead of per-time scans.
            exit_sorted = np.sort(self._exit)
            w_sorted_exit = self._weight[np.argsort(self._exit)]
            rcs_w = np.cumsum(w_sorted_exit[::-1])[::-1].copy()
            exit_idx_km = np.searchsorted(exit_sorted, km_times, side="left")
            n_at_risk_arr = np.array(
                [float(rcs_w[j]) if j < len(rcs_w) else 0.0 for j in exit_idx_km]
            )
            if bool(np.any(self._entry > 0)):
                entry_sorted_vals = np.sort(self._entry)
                w_entry_sorted = self._weight[np.argsort(self._entry)]
                ecs_w = np.cumsum(w_entry_sorted)
                entry_cuts = np.searchsorted(entry_sorted_vals, km_times, side="left")
                for i, cut in enumerate(entry_cuts):
                    if cut < len(entry_sorted_vals):
                        n_at_risk_arr[i] -= float(ecs_w[-1]) - (
                            float(ecs_w[cut - 1]) if cut > 0 else 0.0
                        )

            ev_exit = self._exit[self._event]
            ev_weight = self._weight[self._event]
            ev_order = np.argsort(ev_exit)
            ev_exit_sorted = ev_exit[ev_order]
            ev_w_sorted = ev_weight[ev_order]
            ev_left = np.searchsorted(ev_exit_sorted, km_times, side="left")
            ev_right = np.searchsorted(ev_exit_sorted, km_times, side="right")
            n_event_arr = np.array(
                [float(ev_w_sorted[ev_left[i] : ev_right[i]].sum()) for i in range(len(km_times))]
            )

            surv = np.cumprod(np.where(n_at_risk_arr > 0, 1.0 - n_event_arr / n_at_risk_arr, 1.0))
            g = np.empty_like(t)
            idx_arr = np.searchsorted(km_times, t, side="left") - 1
            g = 1.0 - np.where(idx_arr >= 0, surv[idx_arr.clip(min=0)], 1.0)
        else:  # rank
            from scipy.stats import rankdata

            all_ranks = rankdata(self._exit, method="average")
            rank_map: dict[float, float] = {}
            for ti, ri in zip(self._exit, all_ranks, strict=True):
                rank_map[float(ti)] = float(ri)
            g = np.array([rank_map[float(ti)] for ti in t])

        centered = g - g.mean()
        per_term, global_test = _zph_test(
            residuals, covariances, centered, self.term_names_, self.df_
        )

        windows: list[ZPHWindowResult] | None = None
        if breaks is not None:
            edges = sorted(set(breaks))
            boundaries = [float("-inf"), *edges, float("inf")]
            windows = []
            for i in range(len(boundaries) - 1):
                lo, hi = boundaries[i], boundaries[i + 1]
                mask = (t > lo) & (t <= hi)
                n_events = int(mask.sum())
                if n_events < 2:
                    continue
                w_residuals = [residuals[k] for k in range(len(t)) if mask[k]]
                w_covariances = [covariances[k] for k in range(len(t)) if mask[k]]
                w_g = g[mask]
                w_centered = w_g - w_g.mean()
                w_per_term, w_global = _zph_test(
                    w_residuals, w_covariances, w_centered, self.term_names_, self.df_
                )
                lo_display = 0.0 if np.isneginf(lo) else lo
                hi_display = float("inf") if np.isposinf(hi) else hi
                windows.append(
                    ZPHWindowResult(
                        interval=(lo_display, hi_display),
                        n_events=n_events,
                        per_term=w_per_term,
                        global_test=w_global,
                    )
                )

        return ZPHResult(
            transform=transform,
            per_term=per_term,
            global_test=global_test,
            windows=windows,
        )

    def smooth_hr(
        self,
        term: str,
        *,
        df: int = 4,
        n_grid: int = 200,
        reference: float | None = None,
    ) -> SmoothHRResult:
        """Smooth non-linear hazard ratio curve for a continuous covariate.

        Refits the Cox model replacing the linear term for `term=` with a B-spline basis expansion,
        then computes the log-hazard ratio (and confidence band) across the covariate's range
        relative to a reference value. The result reveals non-linear covariate effects that a single
        coefficient cannot capture. The refit keeps the model's other covariates, strata, weights,
        delayed entry, ties method, and variance type (model-based, robust, or clustered). Models
        with a shared frailty aren't supported.

        Parameters
        ----------
        term
            Name of the covariate to expand. Must be one of the fitted model's `term_names_`.
        df
            Degrees of freedom for the spline (number of basis functions). Defaults to 4, which
            gives a cubic spline with one interior knot. Higher values allow more flexible curves
            but risk overfitting.
        n_grid
            Number of equally spaced points at which to evaluate the curve (the default is `200`).
        reference
            Reference value for the covariate. The log-HR is zero at this point. Defaults to the
            weighted mean of the covariate in the training data.

        Returns
        -------
        SmoothHRResult
            Contains the evaluation grid, log-HR, HR, and pointwise confidence bands. Use
            `~~greenwood.CoxPH.to_frame()` for a tidy DataFrame or pass the result to
            `plot_smooth_hr()`.

        Examples
        --------
        ```{python}
        import greenwood as gw

        lung = gw.load_dataset("lung", backend="polars")
        cox = gw.CoxPH().fit("Surv(time, status) ~ age + sex", data=lung)

        shr = cox.smooth_hr(term="age")
        shr.to_frame(format="polars")
        ```
        """
        from scipy.interpolate import BSpline

        if term not in self.term_names_:
            raise ValueError(
                f"term {term!r} not found in model. Available terms: {self.term_names_!r}"
            )
        if self.frailty_ is not None:
            raise ValueError("smooth_hr() doesn't support a model with a shared frailty.")

        term_idx = self.term_names_.index(term)
        x_term = self._x[:, term_idx]

        if reference is None:
            reference = float((self._weight * x_term).sum() / self._weight.sum())

        x_min, x_max = float(x_term.min()), float(x_term.max())
        grid = np.linspace(x_min, x_max, n_grid)

        n_interior = df - 4 + 1
        if n_interior < 0:
            raise ValueError(f"df must be >= 3, got {df}")
        quantiles = np.linspace(0, 1, n_interior + 2)[1:-1]
        interior_knots = np.quantile(x_term, quantiles) if len(quantiles) > 0 else np.array([])

        degree = 3
        knots_full = np.concatenate(
            [
                np.repeat(x_min, degree + 1),
                interior_knots,
                np.repeat(x_max, degree + 1),
            ]
        )

        # The full basis sums to one at every value, so it's collinear with the baseline hazard.
        # Dropping its first column leaves the same model with a nonsingular information matrix.
        # The curve and its limits are the same whichever column is dropped.
        basis_train = np.array(BSpline.design_matrix(x_term, knots_full, degree).toarray())[:, 1:]
        basis_grid = np.array(
            BSpline.design_matrix(np.clip(grid, x_min, x_max), knots_full, degree).toarray()
        )[:, 1:]
        basis_ref = np.array(
            BSpline.design_matrix(
                np.array([np.clip(reference, x_min, x_max)]), knots_full, degree
            ).toarray()
        )[:, 1:]

        other_idx = [i for i in range(len(self.term_names_)) if i != term_idx]
        other_x = self._x[:, other_idx]
        x_spline = np.column_stack([basis_train, other_x])
        spline_names = [f"_spline_{j}" for j in range(basis_train.shape[1])] + [
            self.term_names_[i] for i in other_idx
        ]

        from ._surv import Surv

        has_late_entry = bool(np.any(np.isfinite(self._entry) & (self._entry > 0)))
        w: Array | None = None
        if not np.allclose(self._weight, 1.0):
            w = self._weight
        if has_late_entry:
            surv = Surv(time=self._entry, time2=self._exit, event=self._event)
        else:
            surv = Surv(time=self._exit, event=self._event)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            refit = CoxPH(ties=self.ties, conf_level=self.conf_level).fit(
                surv,
                x_spline,
                robust=self.robust,
                weights=w,
                strata=self._strata_labels,
                cluster=self._cluster_labels,
                offset=self._offset if self._has_offset else None,
            )
        refit.term_names_ = spline_names

        n_basis = basis_train.shape[1]
        beta_spline = refit.coef_[:n_basis]
        vcov_spline = refit.vcov_[:n_basis, :n_basis]

        log_hr_grid = (basis_grid - basis_ref) @ beta_spline
        diff = basis_grid - basis_ref
        var_grid = np.sum(diff @ vcov_spline * diff, axis=1)
        se_grid = np.sqrt(np.maximum(var_grid, 0.0))

        z = float(norm.ppf(1.0 - (1.0 - self.conf_level) / 2.0))
        log_hr_lower = log_hr_grid - z * se_grid
        log_hr_upper = log_hr_grid + z * se_grid

        other_means = (self._weight[:, None] * self._x[:, other_idx]).sum(
            axis=0
        ) / self._weight.sum()
        adjustment = {self.term_names_[i]: float(other_means[j]) for j, i in enumerate(other_idx)}

        return SmoothHRResult(
            term=term,
            reference=reference,
            grid=grid,
            log_hr=log_hr_grid,
            hr=np.exp(log_hr_grid),
            log_hr_lower=log_hr_lower,
            log_hr_upper=log_hr_upper,
            hr_lower=np.exp(log_hr_lower),
            hr_upper=np.exp(log_hr_upper),
            df=df,
            knots=interior_knots,
            adjustment=adjustment,
        )

    def _row_sums(self, beta: Array) -> tuple[Array, Array, Array, Array]:
        """Each row's compensator sums and event-time covariate mean, at `beta`.

        Returns `(risk, a, b, x_mean)`. `risk` is the row's relative risk (with any frailty
        multiplier), scaled within its stratum. `a` sums the hazard increments `dLambda(t)` over
        the event times in the row's (entry, exit] window, and `b` sums `xbar(t) dLambda(t)`, both
        on the same scale as `risk`. So `risk * a` is the row's expected number of events. A row
        with an event uses Efron's reduced risk sets at its own event time: of its m tied deaths,
        the j-th term counts the row's share as `1 - j/m`. `x_mean` is the risk-set mean at a
        row's event time (the average of the m Efron means), or zero for a censored row.

        Uses reverse cumulative sums for the risk-set aggregates and cumulative sums over the
        event times, so each row reads its window in O(1).
        """
        n, p = self._x.shape
        risk = np.zeros(n)
        a = np.zeros(n)
        b = np.zeros((n, p))
        x_mean = np.zeros((n, p))
        efron = self.ties == "efron"
        for members, event_times in self._strata_groups:
            xs = self._x[members]
            es = self._entry[members]
            xx = self._exit[members]
            ev = self._event[members]
            ws = self._weight[members]
            eta = xs @ beta
            ri = np.exp(eta - (float(eta.max()) if len(eta) > 0 else 0.0))
            ri = ri * self._risk_multiplier[members]
            rw = ri * ws

            has_late_entry = bool(np.any(es > 0))

            etimes = np.sort(event_times)
            K = len(etimes)

            order = np.argsort(xx, kind="mergesort")
            xx_sorted = xx[order]
            rw_sorted = rw[order]
            xs_sorted = xs[order]

            rcs0 = np.cumsum(rw_sorted[::-1])[::-1].copy()
            rcs1 = np.cumsum((xs_sorted * rw_sorted[:, None])[::-1], axis=0)[::-1].copy()
            n_s = len(xx_sorted)
            exit_idx = np.searchsorted(xx_sorted, etimes, side="left")

            entry_vals = np.empty(0)
            ecs0 = np.empty(0)
            ecs1 = np.empty((0, p))
            if has_late_entry:
                es_sorted = es[order]
                entry_order = np.argsort(es_sorted, kind="mergesort")
                entry_vals = es_sorted[entry_order]
                e_rw = rw_sorted[entry_order]
                e_rwx = (xs_sorted * rw_sorted[:, None])[entry_order]
                ecs0 = np.cumsum(e_rw)
                ecs1 = np.cumsum(e_rwx, axis=0)

            ev_mask = ev.astype(bool)
            die_exits = xx[ev_mask]
            die_local = np.nonzero(ev_mask)[0]
            die_order = np.argsort(die_exits, kind="mergesort")
            die_exits_sorted = die_exits[die_order]
            die_local_sorted = die_local[die_order]
            die_left = np.searchsorted(die_exits_sorted, etimes, side="left")
            die_right = np.searchsorted(die_exits_sorted, etimes, side="right")

            # Per event time: the hazard increment and its covariate-weighted version, the same
            # pair for the rows that die there (Efron's reduced shares), and the event-time mean.
            d_lambda = np.zeros(K)
            d_x_lambda = np.zeros((K, p))
            d_lambda_dead = np.zeros(K)
            d_x_lambda_dead = np.zeros((K, p))
            mean_at = np.zeros((K, p))

            for k in range(K):
                j = exit_idx[k]
                s0 = float(rcs0[j]) if j < n_s else 0.0
                s1 = rcs1[j].copy() if j < n_s else np.zeros(p)

                if has_late_entry:
                    cut = np.searchsorted(entry_vals, etimes[k], side="left")
                    if cut < len(entry_vals):
                        s0 -= float(ecs0[-1]) - (float(ecs0[cut - 1]) if cut > 0 else 0.0)
                        s1 -= ecs1[-1] - (ecs1[cut - 1] if cut > 0 else 0.0)

                d_idx = die_local_sorted[die_left[k] : die_right[k]]
                m = len(d_idx) if efron else 1
                mean_w = float(ws[d_idx].sum()) / m
                d0 = float(rw[d_idx].sum())
                d1 = (xs[d_idx] * rw[d_idx][:, None]).sum(axis=0)
                for tie in range(m):
                    f = tie / m
                    denom = s0 - f * d0
                    z1 = (s1 - f * d1) / denom
                    d_lambda[k] += mean_w / denom
                    d_x_lambda[k] += mean_w * z1 / denom
                    d_lambda_dead[k] += (1.0 - f) * mean_w / denom
                    d_x_lambda_dead[k] += (1.0 - f) * mean_w * z1 / denom
                    mean_at[k] += z1 / m

            cs_dl = np.concatenate([[0.0], np.cumsum(d_lambda)])
            cs_xdl = np.vstack([np.zeros((1, p)), np.cumsum(d_x_lambda, axis=0)])

            # Event times in (entry, exit]: indices first_k .. last_k (exclusive end).
            first_k = np.searchsorted(etimes, es, side="right")
            last_k = np.searchsorted(etimes, xx, side="right")
            last_k = np.maximum(last_k, first_k)
            a_s = cs_dl[last_k] - cs_dl[first_k]
            b_s = cs_xdl[last_k] - cs_xdl[first_k]
            xm_s = np.zeros((len(members), p))

            dead = np.nonzero(ev_mask)[0]
            if len(dead) > 0:
                ek = np.searchsorted(etimes, xx[dead])
                a_s[dead] += d_lambda_dead[ek] - d_lambda[ek]
                b_s[dead] += d_x_lambda_dead[ek] - d_x_lambda[ek]
                xm_s[dead] = mean_at[ek]

            risk[members] = ri
            a[members] = a_s
            b[members] = b_s
            x_mean[members] = xm_s
        return risk, a, b, x_mean

    def _score_residuals(self, beta: Array) -> Array:
        """Score residuals, one row per observation, without the case weights.

        Row i's residual is `event_i (x_i - x_mean_i) - risk_i (x_i a_i - b_i)`, from
        `_row_sums()`, so tied deaths use Efron's terms in an Efron fit. The case weights enter
        the robust variance and the dfbeta residuals (`_dfbeta()`), as in R.
        """
        if self.ties == "exact":
            raise ValueError(
                "Score residuals and the influence diagnostics built on them are not available "
                'with ties="exact".'
            )
        risk, a, b, x_mean = self._row_sums(beta)
        event = self._event.astype(float)[:, None]
        return event * (self._x - x_mean) - risk[:, None] * (self._x * a[:, None] - b)

    def _dfbeta(self) -> Array:
        """Approximate change in the coefficients from dropping each row (weighted scores)."""
        scores = self._score_residuals(self.coef_) * self._weight[:, None]
        return scores @ self.naive_vcov_

    def concordance(self) -> float:
        """Harrell's concordance index (C-statistic) of the fitted risk scores.

        The concordance index measures how well the model's predicted risk scores order subjects by
        their survival times. It ranges from 0 to 1, where 0.5 indicates predictions are no better
        than random (coin flip), and 1.0 indicates perfect discrimination (the model always assigns
        higher risk to subjects who die first).

        Pairs of subjects are compared: a subject who experiences an event at time t is considered
        to have "failed before" another subject still under observation at t (including one censored
        exactly at t). If the model assigns higher risk to the subject who failed first, the pair is
        concordant. Ties in predicted risk are treated as half-concordant.

        For stratified models, only within-stratum pairs are compared. With counting-process data, a
        row is compared with an event only if its interval is at risk at the event's time, so a row
        that starts at or after the event isn't. With case weights, each pair counts with the
        product of its two weights.

        The value is computed when the model is fit and is also stored as `concordance_`. Its
        infinitesimal-jackknife standard error is `concordance_se_`, summed within clusters when
        the fit has a `cluster`.

        Returns
        -------
        float
            The concordance index, a value between 0 and 1. Typical interpretation:

            - 0.5: Random predictions.
            - 0.6-0.7: Acceptable discrimination.
            - 0.7-0.8: Excellent discrimination.
            - 0.8+: Outstanding discrimination.

        Details
        -------
        The concordance index is equivalent to the Area Under the Receiver Operating Characteristic
        curve (AUC) for binary classification problems. It is computed as the fraction of concordant
        pairs out of all comparable pairs.

        Comparable pairs are those where:

        - One subject has an event (event=True) and exits at time t.
        - The other subject exits at time > t, OR exits at time = t with event=False (censored).

        Tied event times within the same outcome (both events or both censored at the same time) are
        excluded from comparison.

        Examples
        --------
        Harrell's C is returned as a single number between `0` and `1`. A value of `0.5` means the
        model is not better than random guessing. A value of `1.0` means perfect discrimination:

        ```{python}
        import greenwood as gw

        lung = gw.load_dataset("lung", backend="polars")
        cox = gw.CoxPH().fit("Surv(time, status) ~ age + sex", data=lung)
        cox.concordance()
        ```

        The standard error is kept with the fit:

        ```{python}
        cox.concordance_se_
        ```
        """
        return self.concordance_

    def frailty_test(self) -> dict[str, float]:
        r"""Likelihood-ratio test for shared-frailty variance equal to zero.

        Tests whether the frailty (random-effect) variance is significantly different from zero. A
        significant result indicates that there is unexplained heterogeneity across clusters (e.g.,
        centres, families) beyond what the fixed-effect covariates capture.

        For gamma frailty the LRT uses the profile marginal likelihood (integrating out the random
        effects analytically). For log-normal frailty it uses the Laplace approximation to the
        marginal likelihood compared against the regular Cox partial likelihood.

        The model must have been fitted with `frailty="gamma"` or `frailty="lognormal"` for this
        test to be available.

        Returns
        -------
        dict
            A dictionary with keys `"theta"` (estimated frailty variance), `"lr_statistic"`
            (likelihood-ratio test statistic), `"df"` (degrees of freedom, always `1`), and
            `"p_value"`.

        Raises
        ------
        ValueError
            If the model was not fitted with a frailty term.

        Examples
        --------
        Fit a Cox model with a gamma frailty term grouped by institution, then test whether the
        frailty variance is significant:

        ```{python}
        import greenwood as gw

        lung = gw.load_dataset("lung", backend="polars")

        # Fit a Cox model with shared gamma frailty by institution
        cox = gw.CoxPH(ties="breslow").fit(
            "Surv(time, status) ~ age + sex + frailty(inst)", data=lung
        )

        # Test whether the frailty variance is significant
        cox.frailty_test()
        ```
        """
        if self.frailty_ is None or self.frailty_theta_ is None:
            raise ValueError(
                "No frailty model is fitted; fit with frailty='gamma' or frailty='lognormal'."
            )
        if self.frailty_lrt_stat_ is None or self.frailty_lrt_p_value_ is None:
            raise ValueError("Frailty variance test is unavailable for this fitted model.")
        return {
            "theta": float(self.frailty_theta_),
            "lr_statistic": float(self.frailty_lrt_stat_),
            "df": 1.0,
            "p_value": float(self.frailty_lrt_p_value_),
        }

    # -- interop --------------------------------------------------------------

    def _coefficient_columns(self, *, exponentiate: bool = False) -> dict[str, Any]:
        if exponentiate:
            estimate = self.hazard_ratio_
            conf_low = np.exp(self.conf_low_)
            conf_high = np.exp(self.conf_high_)
        else:
            estimate = self.coef_
            conf_low = self.conf_low_
            conf_high = self.conf_high_
        return {
            "term": self.term_names_,
            "estimate": estimate,
            "std_error": self.std_error_,
            "statistic": self.z_,
            "p_value": self.p_value_,
            "conf_low": conf_low,
            "conf_high": conf_high,
        }

    def to_frame(self, *, format: str | None = None, exponentiate: bool = False) -> Any:
        """Return a tidy coefficient table as a DataFrame (one row per term).

        The table contains coefficient estimates, standard errors, test statistics, p-values, and
        confidence limits. If `exponentiate=True`, returns hazard ratios instead of log-hazards.

        Parameters
        ----------
        format
            Output format: `None` (default), `"pandas"`, `"polars"`, or `"pyarrow"`. When `None`, a
            backend is auto-detected (Polars, then Pandas, then PyArrow).
        exponentiate
            If `True`, return hazard ratios (exp of coefficients). Default is False.

        Returns
        -------
        pandas.DataFrame, polars.DataFrame, or pyarrow.Table
            One row per term with columns: `term`, `estimate`, `std_error`, `statistic`, `p_value`,
            `conf_low`, `conf_high`.

        Raises
        ------
        ImportError
            If the requested (or, when auto-detecting, any) DataFrame library is not installed.

        Examples
        --------
        Fit a Cox model and export the coefficient table as a Polars frame:

        ```{python}
        import greenwood as gw

        # Load data and fit a Cox model
        lung = gw.load_dataset("lung", backend="polars")
        cox = gw.CoxPH().fit("Surv(time, status) ~ age + sex", data=lung)

        # Export the coefficient table as a Polars DataFrame
        cox.to_frame(format="polars")
        ```

        With `exponentiate=True`, estimates become hazard ratios:

        ```{python}
        # Export hazard ratios instead of log-hazard coefficients
        cox.to_frame(format="polars", exponentiate=True)
        ```
        """
        return to_dataframe(self._coefficient_columns(exponentiate=exponentiate), format=format)


def _tidy_cox(
    model: CoxPH, *, exponentiate: bool = False, format: str | None = None, **_: Any
) -> Any:
    """broom-style `tidy`: one row per term. `exponentiate` gives hazard ratios."""
    return model.to_frame(format=format, exponentiate=exponentiate)


def _glance_cox(model: CoxPH, *, format: str | None = None, **_: Any) -> Any:
    """broom-style `glance`: one-row model summary."""
    return to_dataframe(
        {
            "n": [model.n_],
            "nevent": [model.n_event_],
            "loglik": [model.loglik_],
            "aic": [-2.0 * model.loglik_ + 2.0 * model.df_],
            "lr_statistic": [model.lr_stat_],
            "df": [model.df_],
            "lr_p_value": [float(chi2.sf(model.lr_stat_, model.df_))],
            "frailty_theta": [model.frailty_theta_],
            "frailty_lrt_statistic": [model.frailty_lrt_stat_],
            "frailty_lrt_p_value": [model.frailty_lrt_p_value_],
        },
        format=format,
    )


def _register_adapters() -> None:
    from .summaries import register_glance, register_tidier

    register_tidier("greenwood._cox.CoxPH", _tidy_cox)
    register_glance("greenwood._cox.CoxPH", _glance_cox)


_register_adapters()
