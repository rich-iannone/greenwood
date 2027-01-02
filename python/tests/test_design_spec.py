"""Tests for `DesignSpec`: `predict()` rebuilds the fitted design from any frame by column name."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import greenwood as gw
from greenwood import Outcome

DEATH = Outcome.surv(time="time", event="status == 2")


@pytest.fixture(scope="module")
def lung() -> Any:
    return gw.load_dataset("lung", backend="pandas")


@pytest.fixture(scope="module")
def veteran() -> Any:
    return gw.load_dataset("veteran", backend="pandas")


def _lp(model: Any, newdata: Any) -> Any:
    return np.asarray(model.predict(newdata, type="lp"), dtype=float)


def test_predict_from_full_frame_matches_sliced_frame(lung: Any) -> None:
    cox = gw.CoxPH().fit(DEATH, covariates=["age", "sex"], data=lung)
    np.testing.assert_allclose(_lp(cox, lung), _lp(cox, lung[["age", "sex"]]))


def test_columns_are_matched_by_name_not_position(lung: Any) -> None:
    cox = gw.CoxPH().fit(DEATH, covariates=["age", "sex"], data=lung)
    np.testing.assert_allclose(_lp(cox, lung[["sex", "age"]]), _lp(cox, lung[["age", "sex"]]))


def test_categorical_coding_uses_fitted_levels(veteran: Any) -> None:
    vet = Outcome.surv(time="time", event="status")
    cox = gw.CoxPH().fit(vet, covariates=["age", "celltype"], data=veteran)
    full = _lp(cox, veteran)
    # Two rows with a single cell type still get all three dummy columns
    rows = veteran.index[veteran["celltype"] == "large"][:2]
    np.testing.assert_allclose(_lp(cox, veteran.loc[rows]), full[rows])


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_categorical_reference_is_the_first_declared_level(backend: str) -> None:
    data = gw.load_dataset("veteran", backend=backend)
    vet = Outcome.surv(time="time", event="status")
    cox = gw.CoxPH().fit(vet, covariates=["age", "celltype"], data=data)
    assert cox.term_names_ == ["age", "celltypesmallcell", "celltypeadeno", "celltypelarge"]
    formula = gw.CoxPH().fit("Surv(time, status) ~ age + celltype", data=data)
    np.testing.assert_allclose(cox.coef_, formula.coef_, rtol=1e-10)
    np.testing.assert_allclose(_lp(cox, data), _lp(formula, data), rtol=1e-10)


def test_categorical_levels_skip_unused_and_text_is_sorted(veteran: Any) -> None:
    vet = Outcome.surv(time="time", event="status")
    text = veteran.assign(celltype=veteran["celltype"].astype(object))
    cox = gw.CoxPH().fit(vet, covariates=["celltype"], data=text)
    assert cox.term_names_ == ["celltypelarge", "celltypesmallcell", "celltypesquamous"]

    pd = pytest.importorskip("pandas")
    levels = ["other", "squamous", "smallcell", "adeno", "large"]
    padded = veteran.assign(celltype=pd.Categorical(veteran["celltype"], categories=levels))
    cox = gw.CoxPH().fit(vet, covariates=["celltype"], data=padded)
    assert cox.term_names_ == ["celltypesmallcell", "celltypeadeno", "celltypelarge"]

    # A categorical of numbers is still coded by its levels, not taken as a number.
    trt = veteran.assign(trt=pd.Categorical(veteran["trt"], categories=[2, 1]))
    cox = gw.CoxPH().fit(vet, covariates=["trt"], data=trt)
    assert cox.term_names_ == ["trt1"]
    plain = gw.CoxPH().fit(vet, covariates=["trt"], data=veteran)
    np.testing.assert_allclose(cox.coef_, -plain.coef_, rtol=1e-8)


@pytest.mark.parametrize("descending", [False, True])
def test_polars_categorical_levels_are_sorted_whatever_the_row_order(descending: bool) -> None:
    pl = pytest.importorskip("polars")
    lung = gw.load_dataset("lung", backend="polars").drop_nulls(["ph.ecog"])
    labels = {0: "gw_zero", 1: "gw_one"}
    group = pl.col("ph.ecog").replace_strict(labels, default="gw_more", return_dtype=pl.String)
    data = lung.sort("ph.ecog", descending=descending).with_columns(grp=group)
    text = gw.CoxPH().fit("Surv(time, status) ~ grp", data=data)
    categorical = data.with_columns(pl.col("grp").cast(pl.Categorical))
    formula = gw.CoxPH().fit("Surv(time, status) ~ grp", data=categorical)
    columns = gw.CoxPH().fit(DEATH, covariates=["grp"], data=categorical)
    # The reference is "gw_more", the first in sorted order, as for the text column.
    assert columns.term_names_ == ["grpgw_one", "grpgw_zero"]
    for model in (formula, columns):
        np.testing.assert_allclose(model.coef_, text.coef_, rtol=1e-10)


def test_power_inside_a_call_is_a_power(lung: Any) -> None:
    assert lung["age"].dtype.kind == "i"
    caret = gw.CoxPH().fit("Surv(time, status) ~ age + I(age^2)", data=lung)
    stars = gw.CoxPH().fit("Surv(time, status) ~ age + I(age**2)", data=lung)
    np.testing.assert_allclose(caret.coef_, stars.coef_, rtol=1e-10)
    np.testing.assert_allclose(caret.coef_, [-0.0313480768674, 0.0004087539767], rtol=1e-8)
    np.testing.assert_allclose(_lp(caret, lung.head()), _lp(stars, lung.head()), rtol=1e-10)
    # Between terms, `^` is still the interaction power.
    power = gw.CoxPH().fit("Surv(time, status) ~ (age + sex)^2", data=lung)
    product = gw.CoxPH().fit("Surv(time, status) ~ age * sex", data=lung)
    np.testing.assert_allclose(power.coef_, product.coef_, rtol=1e-10)


@pytest.mark.parametrize(
    ("rhs", "expected", "terms"),
    [
        ("log(meal.cal)", [-0.08975189889669], ["log(meal.cal)"]),
        ("I(ph.ecog^2)", [0.215130582796], ["I(ph.ecog ** 2)"]),
        ("C(ph.ecog)", [0.3688400897693, 0.9163870381837, 2.207980255901], None),
        ("poly(age, 2)", [2.50652296458, 0.6174260458144], None),
        ("scale(age)", [0.1698567330591], ["scale(age)"]),
        ("bs(age, df=3)", [2.587272124665, -0.3740661273705, 2.494622350824], None),
    ],
)
def test_dotted_names_and_transforms_inside_calls(
    lung: Any, rhs: str, expected: list[float], terms: list[str] | None
) -> None:
    # The references are R's fits: factor(ph.ecog) for C(), and splines::bs() for bs().
    fit = gw.CoxPH().fit(f"Surv(time, status) ~ {rhs}", data=lung)
    np.testing.assert_allclose(fit.coef_, expected, rtol=1e-7)
    if terms is not None:
        assert list(gw.tidy(fit, format="pandas")["term"]) == terms
    # predict() reuses the fitted transform, so one row gives what it gives among all of them.
    rows = lung.dropna(subset=["meal.cal", "ph.ecog"])
    np.testing.assert_allclose(_lp(fit, rows.iloc[[4]]), _lp(fit, rows)[[4]], rtol=1e-10)


def test_backticks_are_dropped_from_term_names(lung: Any) -> None:
    quoted = gw.CoxPH().fit("Surv(time, status) ~ log(`meal.cal`) + `ph.ecog`", data=lung)
    bare = gw.CoxPH().fit("Surv(time, status) ~ log(meal.cal) + ph.ecog", data=lung)
    np.testing.assert_allclose(quoted.coef_, bare.coef_, rtol=1e-12)
    assert list(gw.tidy(quoted, format="pandas")["term"]) == ["log(meal.cal)", "ph.ecog"]
    assert [term for term, _ in quoted._design_spec.terms()] == ["log(meal.cal)", "ph.ecog"]


def test_formula_columns_include_those_inside_transforms() -> None:
    from greenwood._cox import _quote_dotted
    from greenwood._outcome import _formula_columns

    available = ["age", "df", "log", "ph.ecog", "sex"]
    assert _formula_columns("poly(age, 2) + sex", available) == ["sex", "age"]
    # A called function and a keyword argument aren't columns, and quoted text isn't read.
    assert _formula_columns("bs(age, df=3) + log(ph.ecog)", available) == ["ph.ecog", "age"]
    assert _quote_dotted("C(ph.ecog, levels=['ph.ecog']) + `ph.ecog`", available) == (
        "C(`ph.ecog`, levels=['ph.ecog']) + `ph.ecog`"
    )


def test_formula_fit_predicts_from_full_frame(veteran: Any) -> None:
    cox = gw.CoxPH().fit("Surv(time, status) ~ age + C(celltype)", data=veteran)
    full = _lp(cox, veteran)
    np.testing.assert_allclose(_lp(cox, veteran.iloc[[3]]), full[[3]])


def test_missing_column_error(lung: Any) -> None:
    cox = gw.CoxPH().fit(DEATH, covariates=["age", "sex"], data=lung)
    with pytest.raises(ValueError, match="missing the column"):
        cox.predict(lung[["age"]])


def test_unseen_level_error(veteran: Any) -> None:
    cox = gw.CoxPH().fit(
        Outcome.surv(time="time", event="status"), covariates=["celltype"], data=veteran
    )
    new = veteran.head(1).assign(celltype="unknown")
    with pytest.raises(ValueError, match="not present when the model was fit"):
        cox.predict(new)


def test_array_designs_still_work(lung: Any) -> None:
    frame = lung.dropna(subset=["age", "sex"])
    y = gw.Surv(time=frame["time"], event=frame["status"] == 2)
    x = frame[["age", "sex"]].to_numpy()
    cox = gw.CoxPH().fit(y, covariates=x)
    np.testing.assert_allclose(_lp(cox, x[:3]), _lp(cox, x)[:3])
    with pytest.raises(ValueError, match="covariate column"):
        cox.predict(x[:, :1])


@pytest.mark.parametrize("backend", ["polars", "pyarrow", "duckdb"])
def test_predict_newdata_on_any_backend(lung: Any, backend: str) -> None:
    import polars as pl
    import pyarrow as pa

    cox = gw.CoxPH().fit(DEATH, covariates=["age", "sex"], data=lung)
    table = pa.Table.from_pandas(lung, preserve_index=False)
    if backend == "polars":
        newdata: Any = pl.from_pandas(lung)
    elif backend == "pyarrow":
        newdata = table
    else:
        import duckdb

        newdata = duckdb.from_arrow(table)
    np.testing.assert_allclose(_lp(cox, newdata), _lp(cox, lung))


@pytest.mark.parametrize(
    "make",
    [
        lambda: gw.AFT(dist="weibull"),
        lambda: gw.RoystonParmar(df=2),
        lambda: gw.PiecewiseExponential(breaks=[200.0, 400.0]),
        lambda: gw.BuckleyJames(),
    ],
    ids=["AFT", "RoystonParmar", "PiecewiseExponential", "BuckleyJames"],
)
def test_other_models_predict_from_full_frame(lung: Any, make: Any) -> None:
    model = make().fit(DEATH, covariates=["age", "sex"], data=lung)
    full = model.predict(lung.head(4), times=[180.0, 365.0], format="pandas")
    sliced = model.predict(lung[["age", "sex"]].head(4), times=[180.0, 365.0], format="pandas")
    np.testing.assert_allclose(full.to_numpy(dtype=float), sliced.to_numpy(dtype=float))


def test_fine_gray_predicts_from_full_frame() -> None:
    mg = gw.load_dataset("mgus2", backend="pandas")
    cr = Outcome.first_event(endpoints={"pcm": ("ptime", "pstat"), "death": ("futime", "death")})
    fg = gw.FineGray(cause="pcm").fit(cr, covariates=["age", "sex"], data=mg)
    a = fg.predict_cumulative_incidence(mg.head(3), times=[120, 240], format="pandas")
    b = fg.predict_cumulative_incidence(
        mg[["age", "sex"]].head(3), times=[120, 240], format="pandas"
    )
    np.testing.assert_allclose(a.to_numpy(dtype=float), b.to_numpy(dtype=float))


# -- missing categorical values -------------------------------------------------


@pytest.fixture(scope="module")
def veteran_na(veteran: Any) -> Any:
    frame = veteran.copy()
    frame["celltype"] = frame["celltype"].astype(object)
    frame.loc[[0, 5, 9], "celltype"] = None
    return frame


VET = Outcome.surv(time="time", event="status")


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_missing_category_drops_the_row(veteran_na: Any, backend: str) -> None:
    import polars as pl

    data = veteran_na if backend == "pandas" else pl.from_pandas(veteran_na)
    ref_frame = veteran_na.dropna(subset=["celltype"])
    y_ref = gw.Surv(time=ref_frame["time"], event=ref_frame["status"])
    ref = gw.CoxPH().fit(y_ref, covariates=["age", "celltype"], data=ref_frame)
    # A plain Surv over the full frame: the model's own complete-case step drops the rows
    y = gw.Surv(time=data["time"], event=data["status"])
    cox = gw.CoxPH().fit(y, covariates=["age", "celltype"], data=data)
    np.testing.assert_allclose(cox.coef_, ref.coef_, rtol=1e-10)
    assert cox.n_dropped_ == 3
    assert "3 observations deleted due to missingness" in repr(cox)


def test_missing_category_in_formula_drops_the_row(veteran_na: Any) -> None:
    ref_frame = veteran_na.dropna(subset=["celltype"])
    ref = gw.CoxPH().fit("Surv(time, status) ~ age + C(celltype)", data=ref_frame)
    y = gw.Surv(time=veteran_na["time"], event=veteran_na["status"])
    cox = gw.CoxPH().fit(y, covariates="age + C(celltype)", data=veteran_na)
    np.testing.assert_allclose(cox.coef_, ref.coef_, rtol=1e-10)
    assert cox.n_dropped_ == 3


def test_missing_category_gives_nan_prediction(veteran: Any, veteran_na: Any) -> None:
    cox = gw.CoxPH().fit(VET, covariates=["age", "celltype"], data=veteran)
    lp = _lp(cox, veteran_na)
    assert np.isnan(lp[[0, 5, 9]]).all()
    np.testing.assert_allclose(np.delete(lp, [0, 5, 9]), np.delete(_lp(cox, veteran), [0, 5, 9]))
    formula = gw.CoxPH().fit("Surv(time, status) ~ age + C(celltype)", data=veteran)
    assert np.isnan(_lp(formula, veteran_na)[[0, 5, 9]]).all()


def test_formula_predict_rejects_unseen_level(veteran: Any) -> None:
    cox = gw.CoxPH().fit("Surv(time, status) ~ age + C(celltype)", data=veteran)
    new = veteran.head(1).assign(celltype="unknown")
    with pytest.raises(ValueError, match="not present when the model"):
        cox.predict(new)
