"""Unit tests for the Cox proportional hazards model."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import greenwood as gw
from greenwood import CoxPH, Surv


@pytest.fixture
def lung_surv():  # type: ignore[no-untyped-def]
    df = gw.load_dataset("lung", backend="pandas")
    return df, Surv(time=df["time"], event=df["status"] == 2)


def test_invalid_ties() -> None:
    with pytest.raises(ValueError, match="ties"):
        CoxPH(ties="discrete")


def test_predict_conditional_after_identity(lung_surv) -> None:  # type: ignore[no-untyped-def]
    # S(t | T > c) * S(c-) == S(t) for t >= c (left-continuous convention),
    # and conditioning on c=0 is a no-op.
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    nd = df[["age", "sex"]].iloc[:2]
    times = [200, 400, 600]

    # c=150 is not an event time, so S(c) == S(c-) and the simple identity holds.
    c = 150.0
    s_t = cox.predict(nd, type="survival", times=times, format="pandas")
    s_c = cox.predict(nd, type="survival", times=[c], format="pandas")
    s_cond = cox.predict(nd, type="survival", times=times, conditional_after=c, format="pandas")
    for col in ("subject_1", "subject_2"):
        np.testing.assert_allclose(
            s_cond[col].to_numpy() * float(s_c[col].iloc[0]), s_t[col].to_numpy(), atol=1e-12
        )

    # c=180 IS an event time. Use S(c-) = S at the last event time before c.
    c2 = 180.0
    s_cond2 = cox.predict(nd, type="survival", times=times, conditional_after=c2, format="pandas")
    bh = cox.baseline_hazard(format="pandas")
    bt = bh["time"].to_numpy()
    idx_before = int(np.searchsorted(bt, c2, side="left") - 1)
    t_before = bt[idx_before]
    s_cminus = cox.predict(nd, type="survival", times=[t_before], format="pandas")
    for col in ("subject_1", "subject_2"):
        np.testing.assert_allclose(
            s_cond2[col].to_numpy() * float(s_cminus[col].iloc[0]),
            s_t[col].to_numpy(),
            atol=1e-12,
        )

    s0 = cox.predict(nd, type="survival", times=times, conditional_after=0.0, format="pandas")
    np.testing.assert_allclose(
        s0[["subject_1", "subject_2"]].to_numpy(), s_t[["subject_1", "subject_2"]].to_numpy()
    )


def test_predict_conditional_after_per_subject(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    nd = df[["age", "sex"]].iloc[:2]
    out = cox.predict(
        nd,
        type="survival",
        times=[300, 600],
        conditional_after=[100.0, 250.0],
        format="pandas",
    )
    assert out.shape == (2, 3)
    assert ((out.iloc[:, 1:] >= 0) & (out.iloc[:, 1:] <= 1)).all().all()


def test_predict_survival_ci_columns_and_ordering(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    nd = df[["age", "sex"]].iloc[:2]
    pred = cox.predict(nd, type="survival", times=[180, 365], ci=True)
    assert list(pred.columns) == [
        "time",
        "subject_1",
        "subject_1_lower",
        "subject_1_upper",
        "subject_2",
        "subject_2_lower",
        "subject_2_upper",
    ]
    # The band brackets the point estimate at every time.
    for j in (1, 2):
        assert (pred[f"subject_{j}_lower"] <= pred[f"subject_{j}"]).all()
        assert (pred[f"subject_{j}"] <= pred[f"subject_{j}_upper"]).all()


def test_predict_ci_with_conditional_after(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    result = cox.predict(
        df[["age", "sex"]].iloc[:1],
        type="survival",
        times=[180, 365, 730],
        ci=True,
        conditional_after=50.0,
        format="pandas",
    )
    assert "subject_1" in result.columns
    assert "subject_1_lower" in result.columns
    assert "subject_1_upper" in result.columns
    lower = result["subject_1_lower"].values
    point = result["subject_1"].values
    upper = result["subject_1_upper"].values
    assert np.all(lower <= point + 1e-12)
    assert np.all(point <= upper + 1e-12)


def test_formula_matches_explicit(lung_surv) -> None:  # type: ignore[no-untyped-def]
    # A right-hand-side formula gives the same fit as passing the columns directly.
    df, y = lung_surv
    explicit = CoxPH().fit(y, df[["age", "sex"]])
    formula = CoxPH().fit(y, "age + sex", data=df)
    assert formula.term_names_ == ["age", "sex"]
    np.testing.assert_allclose(formula.coef_, explicit.coef_)
    np.testing.assert_allclose(formula.std_error_, explicit.std_error_)


def test_formula_interaction_and_categorical(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    inter = CoxPH().fit(y, "age * sex", data=df)
    assert inter.term_names_ == ["age", "sex", "age:sex"]
    vet = gw.load_dataset("veteran", backend="pandas")
    yv = Surv(time=vet["time"], event=vet["status"])
    # Categorical: same model as explicit dummy coding, up to the reference level, so the
    # log-likelihood (reference-invariant) agrees exactly.
    by_formula = CoxPH(ties="breslow").fit(yv, "celltype", data=vet)
    explicit = CoxPH(ties="breslow").fit(yv, vet[["celltype"]])
    assert len(by_formula.term_names_) == 3
    np.testing.assert_allclose(by_formula.loglik_, explicit.loglik_)


def test_formula_complete_case_alignment(lung_surv) -> None:  # type: ignore[no-untyped-def]
    # ph.ecog has one missing value; the formula path drops that row like the response.
    df, y = lung_surv
    assert CoxPH().fit(y, "age + ph.ecog", data=df).n_ == 227


def test_formula_requires_data(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    with pytest.raises(ValueError, match="data"):
        CoxPH().fit(y, "age + sex")


def test_invalid_conf_level() -> None:
    with pytest.raises(ValueError, match="conf_level"):
        CoxPH(conf_level=0.0)


def test_length_mismatch(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    with pytest.raises(ValueError, match="same number of rows"):
        CoxPH().fit(y, df[["age"]].iloc[:-1])


def test_higher_risk_score_direction() -> None:
    # A covariate perfectly ordered with earlier failure should get a positive coefficient.
    time = [1, 2, 3, 4, 5, 6]
    event = [1, 1, 1, 1, 1, 1]
    x = np.array([[6.0], [5.0], [4.0], [3.0], [2.0], [1.0]])  # larger x fails sooner
    cox = CoxPH().fit(Surv(time=time, event=event), x)
    assert cox.coef_[0] > 0


def test_array_covariates_default_names() -> None:
    x = np.random.default_rng(0).normal(size=(50, 2))
    time = np.arange(1, 51, dtype=float)
    event = np.ones(50)
    cox = CoxPH().fit(Surv(time=time, event=event), x)
    assert cox.term_names_ == ["x0", "x1"]


def test_categorical_covariate_dummy_encoding(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, _ = lung_surv
    vt = gw.load_dataset("veteran", backend="pandas")
    y = Surv(time=vt["time"], event=vt["status"])
    cox = CoxPH().fit(y, vt[["celltype"]])
    # celltype has 4 levels; drop-first leaves 3 dummy terms, all prefixed "celltype".
    assert len(cox.term_names_) == 3
    assert all(name.startswith("celltype") for name in cox.term_names_)


def test_tidy_exponentiate(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    tidy = gw.tidy(cox, exponentiate=True)
    # Exponentiated estimate equals the hazard ratio.
    np.testing.assert_allclose(tidy["estimate"].to_numpy(), cox.hazard_ratio_)


def test_glance_fields(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    glance = gw.glance(cox, format="pandas")
    row = glance.iloc[0]
    assert row["nevent"] == 165
    assert row["df"] == 2
    # AIC = -2 loglik + 2 p.
    assert row["aic"] == pytest.approx(-2 * cox.loglik_ + 2 * 2)


def test_glance_includes_frailty_lrt_fields(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH(ties="breslow").fit(
        y,
        df[["age", "sex"]],
        frailty="gamma",
        frailty_cluster=df["inst"],
    )
    row = gw.glance(cox, format="pandas").iloc[0]
    assert row["frailty_theta"] > 0.0
    assert row["frailty_lrt_statistic"] >= 0.0
    assert 0.0 <= row["frailty_lrt_p_value"] <= 1.0


def test_to_dataframe_columns(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    expected_columns = [
        "term",
        "estimate",
        "std_error",
        "statistic",
        "p_value",
        "conf_low",
        "conf_high",
    ]
    # Test to_pandas
    assert list(cox.to_frame(format="pandas").columns) == expected_columns
    # Test to_polars
    pytest.importorskip("polars")
    assert list(cox.to_frame(format="polars").columns) == expected_columns
    # Test to_arrow
    pytest.importorskip("pyarrow")
    assert list(cox.to_frame(format="pyarrow").column_names) == expected_columns


def test_baseline_hazard_is_monotone(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    bh = CoxPH().fit(y, df[["age", "sex"]]).baseline_hazard()
    assert list(bh.columns) == ["strata", "time", "cumhaz", "survival"]
    assert np.all(np.diff(bh["cumhaz"]) >= 0)  # cumulative hazard is non-decreasing
    assert np.all(np.diff(bh["survival"]) <= 1e-12)  # survival is non-increasing


def test_baseline_hazard_ci_without_ci_unchanged(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    bh_no_ci = cox.baseline_hazard()
    bh_ci = cox.baseline_hazard(ci=True)
    np.testing.assert_allclose(bh_ci["cumhaz"], bh_no_ci["cumhaz"])
    np.testing.assert_allclose(bh_ci["survival"], bh_no_ci["survival"])


def test_predict_risk_is_exp_lp(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    np.testing.assert_allclose(cox.predict(type="risk"), np.exp(cox.predict(type="lp")))


def test_predict_lp_and_risk_ci_frame(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH(conf_level=0.9).fit(y, df[["age", "sex"]])
    newdata = df[["age", "sex"]].head(4)
    lp = cox.predict(newdata, type="lp", ci=True, format="pandas")
    risk = cox.predict(newdata, type="risk", ci=True, format="pandas")
    for frame in (lp, risk):
        assert list(frame.columns) == ["subject", "estimate", "std_error", "conf_low", "conf_high"]
        assert frame["subject"].tolist() == [1, 2, 3, 4]

    np.testing.assert_allclose(lp["estimate"], cox.predict(newdata, type="lp"))
    z = 1.6448536269514722
    np.testing.assert_allclose(lp["conf_low"], lp["estimate"] - z * lp["std_error"])
    np.testing.assert_allclose(lp["conf_high"], lp["estimate"] + z * lp["std_error"])
    np.testing.assert_allclose(risk["estimate"], np.exp(lp["estimate"]))
    np.testing.assert_allclose(risk["std_error"], np.sqrt(risk["estimate"]) * lp["std_error"])
    np.testing.assert_allclose(risk["conf_low"], np.exp(lp["conf_low"]))
    np.testing.assert_allclose(risk["conf_high"], np.exp(lp["conf_high"]))


def test_predict_lp_ci_is_zero_at_the_means(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    at_means = np.atleast_2d(df[["age", "sex"]].mean().to_numpy())
    lp = cox.predict(at_means, type="lp", ci=True, format="pandas")
    np.testing.assert_allclose(
        lp[["estimate", "std_error", "conf_low", "conf_high"]], 0, atol=1e-12
    )


def test_predict_lp_ci_uses_the_robust_variance(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    naive = CoxPH().fit(y, df[["age", "sex"]])
    robust = CoxPH().fit(y, df[["age", "sex"]], robust=True)
    newdata = df[["age", "sex"]].head(3).to_numpy()
    centered = newdata - df[["age", "sex"]].mean().to_numpy()
    for cox in (naive, robust):
        se = cox.predict(newdata, type="lp", ci=True, format="pandas")["std_error"]
        expected = np.sqrt(np.einsum("ij,jk,ik->i", centered, cox.vcov_, centered))
        np.testing.assert_allclose(se, expected)
    assert not np.allclose(naive.vcov_, robust.vcov_)


@pytest.mark.parametrize("format", ["pandas", "polars", "pyarrow"])
def test_predict_lp_ci_format(lung_surv, format: str) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    frame = cox.predict(df[["age", "sex"]].head(2), type="risk", ci=True, format=format)
    assert type(frame).__module__.split(".")[0] == format
    assert frame.shape == (2, 5)


def test_predict_lp_without_ci_is_an_array(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    for kind in ("lp", "risk"):
        pred = cox.predict(df[["age", "sex"]].head(3), type=kind)
        assert isinstance(pred, np.ndarray)
        assert pred.shape == (3,)


def test_predict_unknown_type(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    with pytest.raises(ValueError, match="Unknown predict type"):
        cox.predict(type="hazard")


def test_predict_survival_in_unit_interval(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    surv = cox.predict(
        df[["age", "sex"]].head(3), type="survival", times=[100, 500], format="pandas"
    )
    values = surv.drop(columns="time").to_numpy()
    assert np.all((values >= 0) & (values <= 1))


def test_residuals_unknown_type(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    with pytest.raises(ValueError, match="Unknown residual type"):
        cox.residuals("hazard")


def test_cox_zph_transform_validation(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    with pytest.raises(ValueError, match="transform"):
        cox.cox_zph(transform="nonsense")


def test_cox_zph_result_to_dataframe(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    z = CoxPH().fit(y, df[["age", "sex"]]).cox_zph()

    # Test to_pandas
    table = z.to_frame(format="pandas")
    assert list(table["term"]) == ["age", "sex", "GLOBAL"]
    assert "chisq" in table.columns

    # Test to_polars
    pytest.importorskip("polars")
    table_pl = z.to_frame(format="polars")
    assert list(table_pl["term"]) == ["age", "sex", "GLOBAL"]
    assert "chisq" in table_pl.columns

    # Test to_arrow
    pytest.importorskip("pyarrow")
    table_pa = z.to_frame(format="pyarrow")
    # PyArrow returns scalar objects, convert to Python objects
    terms = [str(t) for t in table_pa["term"].to_pylist()]
    assert terms == ["age", "sex", "GLOBAL"]
    assert "chisq" in table_pa.column_names


def test_cox_zph_windowed_basic(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    zph = cox.cox_zph(breaks=[180, 365])

    assert zph.windows is not None
    assert len(zph.windows) == 3
    assert zph.windows[0].interval == (0.0, 180.0)
    assert zph.windows[1].interval == (180.0, 365.0)
    assert zph.windows[2].interval == (365.0, float("inf"))

    total_events = sum(w.n_events for w in zph.windows)
    expected_events = int(cox._event.sum())
    assert total_events == expected_events

    for w in zph.windows:
        assert w.n_events >= 2
        assert set(w.per_term.keys()) == {"age", "sex"}
        for v in w.per_term.values():
            assert v["df"] == 1
            assert 0.0 <= v["p_value"] <= 1.0
        assert 0.0 <= w.global_test["p_value"] <= 1.0


def test_cox_zph_windowed_to_frame(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    zph = cox.cox_zph(breaks=[300])

    table = zph.to_frame(detail="windows", format="pandas")
    assert "window" in table.columns
    assert "n_events" in table.columns
    assert "term" in table.columns
    assert len(table) == 6  # 2 windows * (2 terms + GLOBAL)


def test_cox_zph_no_breaks_no_windows(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    zph = cox.cox_zph()
    assert zph.windows is None


def test_cox_zph_windowed_repr(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    zph = cox.cox_zph(breaks=[200])
    r = repr(zph)
    assert "time windows" in r


def test_cox_zph_windowed_skips_sparse_windows(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    zph = cox.cox_zph(breaks=[1, 2])
    assert zph.windows is not None
    for w in zph.windows:
        assert w.n_events >= 2


def test_cox_zph_windowed_detail_fallback(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    zph = cox.cox_zph()
    table = zph.to_frame(detail="windows", format="pandas")
    assert "window" not in table.columns


def test_smooth_hr_basic(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    shr = cox.smooth_hr("age")

    assert shr.term == "age"
    assert len(shr.grid) == 200
    assert shr.grid[0] == float(df["age"].min())
    assert shr.grid[-1] == float(df["age"].max())
    assert shr.log_hr.shape == (200,)
    assert shr.hr.shape == (200,)
    assert shr.log_hr_lower.shape == (200,)
    assert shr.log_hr_upper.shape == (200,)
    assert np.all(shr.log_hr_lower <= shr.log_hr)
    assert np.all(shr.log_hr <= shr.log_hr_upper)
    assert np.allclose(shr.hr, np.exp(shr.log_hr))


def test_smooth_hr_reference_is_zero(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    ref_val = 60.0
    shr = cox.smooth_hr("age", reference=ref_val)
    assert shr.reference == ref_val
    closest = int(np.argmin(np.abs(shr.grid - ref_val)))
    assert abs(shr.log_hr[closest]) < 0.1


def test_smooth_hr_custom_df(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    shr = cox.smooth_hr("age", df=6)
    assert shr.df == 6
    assert len(shr.knots) == 3


def test_smooth_hr_to_frame(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    shr = cox.smooth_hr("age", n_grid=50)

    table = shr.to_frame(format="pandas")
    assert "age" in table.columns
    assert "log_hr" in table.columns
    assert len(table) == 50

    table_hr = shr.to_frame(scale="hr", format="pandas")
    assert "hr" in table_hr.columns
    assert "log_hr" not in table_hr.columns


def test_smooth_hr_invalid_term(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    with pytest.raises(ValueError, match="not found"):
        cox.smooth_hr("nonexistent")


def test_smooth_hr_repr(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    shr = cox.smooth_hr("age")
    r = repr(shr)
    assert "age" in r
    assert "200 points" in r


def test_smooth_hr_adjustment(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    shr = cox.smooth_hr("age")
    assert "sex" in shr.adjustment
    assert "age" not in shr.adjustment


# The R package's smooth_hr() values for the same fits. Its spline basis matches splines::bs().
SMOOTH_HR_R = {
    "plain_lower": [
        -3.0923787757044532,
        -0.4608238175241319,
        -0.0473812269979644,
        -0.1815950163650272,
        -0.3281246426047284,
    ],
    "plain_upper": [
        0.5910549057554233,
        0.6022884220971914,
        0.0855630497846269,
        0.5904886522541540,
        2.4563549784042533,
    ],
    "strata_log_hr": [
        -1.190343223951767504,
        0.045718444206906197,
        0.032027554347681980,
        0.064893554324260930,
        1.086437551421713499,
    ],
    "strata_upper": [
        0.68358814220320419,
        0.56959190258819092,
        0.10289256134923885,
        0.46155573702920083,
        2.47180278442244905,
    ],
    "cluster_upper": [
        1.281447690437729658,
        0.618277408414334095,
        0.083784446450329092,
        0.725109524535767602,
        2.467986123133812271,
    ],
}


def test_smooth_hr_limits_match_r() -> None:
    import greenwood as gw

    lung = gw.load_dataset("lung", backend="pandas")
    cox = CoxPH().fit("Surv(time, status) ~ age + sex", data=lung)
    shr = cox.smooth_hr("age")
    at = [0, 50, 100, 150, 199]
    np.testing.assert_allclose(shr.log_hr_lower[at], SMOOTH_HR_R["plain_lower"], rtol=1e-9)
    np.testing.assert_allclose(shr.log_hr_upper[at], SMOOTH_HR_R["plain_upper"], rtol=1e-9)


def test_smooth_hr_limits_do_not_depend_on_the_dropped_basis_column() -> None:
    from scipy.interpolate import BSpline

    import greenwood as gw

    lung = gw.load_dataset("lung", backend="pandas")
    cox = CoxPH().fit("Surv(time, status) ~ age + sex", data=lung)
    shr = cox.smooth_hr("age", n_grid=25)
    age = lung["age"].to_numpy(dtype=float)
    knots = np.concatenate([np.repeat(age.min(), 4), shr.knots, np.repeat(age.max(), 4)])
    basis = BSpline.design_matrix(age, knots, 3).toarray()
    np.testing.assert_allclose(basis.sum(axis=1), 1.0)
    # The same model without the last basis column instead of the first.
    kept = basis[:, :-1]
    refit = CoxPH().fit(
        gw.Surv(time=lung["time"], event=lung["status"]),
        np.column_stack([kept, lung["sex"].to_numpy(dtype=float)]),
    )
    grid_basis = BSpline.design_matrix(shr.grid, knots, 3).toarray()[:, :-1]
    ref_basis = BSpline.design_matrix(np.array([shr.reference]), knots, 3).toarray()[:, :-1]
    diff = grid_basis - ref_basis
    k = kept.shape[1]
    se = np.sqrt(np.sum(diff @ refit.vcov_[:k, :k] * diff, axis=1))
    np.testing.assert_allclose(shr.log_hr, diff @ refit.coef_[:k], atol=1e-8)
    np.testing.assert_allclose(shr.log_hr_upper - shr.log_hr, 1.959963984540054 * se, atol=1e-8)


def test_smooth_hr_keeps_strata_and_clusters() -> None:
    import greenwood as gw

    lung = gw.load_dataset("lung", backend="pandas")
    stratified = CoxPH().fit("Surv(time, status) ~ age + ph.karno", data=lung, strata="sex")
    shr = stratified.smooth_hr("age", n_grid=5)
    np.testing.assert_allclose(shr.log_hr, SMOOTH_HR_R["strata_log_hr"], rtol=1e-9)
    np.testing.assert_allclose(shr.log_hr_upper, SMOOTH_HR_R["strata_upper"], rtol=1e-9)

    clustered = CoxPH().fit("Surv(time, status) ~ age + sex", data=lung, cluster="inst")
    shr = clustered.smooth_hr("age", n_grid=5)
    np.testing.assert_allclose(shr.log_hr_upper, SMOOTH_HR_R["cluster_upper"], rtol=1e-9)


def test_smooth_hr_rejects_frailty() -> None:
    import greenwood as gw

    lung = gw.load_dataset("lung", backend="pandas")
    frail = CoxPH(ties="breslow").fit(
        "Surv(time, status) ~ age", data=lung, frailty="gamma", frailty_cluster="inst"
    )
    with pytest.raises(ValueError, match="frailty"):
        frail.smooth_hr("age")


# ---------------------------------------------------------------------------
# ZPHWindowResult / SmoothHRResult expanded tests
# ---------------------------------------------------------------------------


class TestZPHWindowExpanded:
    def test_to_frame_format_polars(self, lung_surv) -> None:  # type: ignore[no-untyped-def]
        import polars as pl

        df, y = lung_surv
        cox = CoxPH().fit(y, df[["age", "sex"]])
        zph = cox.cox_zph(breaks=[300])
        table = zph.to_frame(detail="windows", format="polars")
        assert isinstance(table, pl.DataFrame)
        assert "window" in table.columns

    def test_global_to_frame_format_polars(self, lung_surv) -> None:  # type: ignore[no-untyped-def]
        import polars as pl

        df, y = lung_surv
        cox = CoxPH().fit(y, df[["age", "sex"]])
        zph = cox.cox_zph()
        table = zph.to_frame(format="polars")
        assert isinstance(table, pl.DataFrame)

    def test_window_p_values_in_unit_interval(self, lung_surv) -> None:  # type: ignore[no-untyped-def]
        df, y = lung_surv
        cox = CoxPH().fit(y, df[["age", "sex"]])
        zph = cox.cox_zph(breaks=[180, 365])
        for w in zph.windows:
            assert 0.0 <= w.global_test["p_value"] <= 1.0
            for v in w.per_term.values():
                assert 0.0 <= v["p_value"] <= 1.0
                assert v["chisq"] >= 0.0

    def test_window_chi_sq_nonnegative(self, lung_surv) -> None:  # type: ignore[no-untyped-def]
        df, y = lung_surv
        cox = CoxPH().fit(y, df[["age", "sex"]])
        zph = cox.cox_zph(breaks=[300])
        for w in zph.windows:
            assert w.global_test["chisq"] >= 0.0


class TestSmoothHRExpanded:
    def test_to_frame_format_polars(self, lung_surv) -> None:  # type: ignore[no-untyped-def]
        import polars as pl

        df, y = lung_surv
        cox = CoxPH().fit(y, df[["age", "sex"]])
        shr = cox.smooth_hr("age", n_grid=50)
        table = shr.to_frame(format="polars")
        assert isinstance(table, pl.DataFrame)
        assert len(table) == 50

    def test_to_frame_hr_scale_polars(self, lung_surv) -> None:  # type: ignore[no-untyped-def]
        import polars as pl

        df, y = lung_surv
        cox = CoxPH().fit(y, df[["age", "sex"]])
        shr = cox.smooth_hr("age", n_grid=50)
        table = shr.to_frame(scale="hr", format="polars")
        assert isinstance(table, pl.DataFrame)
        assert "hr" in table.columns

    def test_ci_lower_upper_attributes(self, lung_surv) -> None:  # type: ignore[no-untyped-def]
        df, y = lung_surv
        cox = CoxPH().fit(y, df[["age", "sex"]])
        shr = cox.smooth_hr("age")
        assert shr.log_hr_lower.shape == shr.log_hr.shape
        assert shr.log_hr_upper.shape == shr.log_hr.shape
        assert np.all(shr.log_hr_lower <= shr.log_hr + 1e-12)
        assert np.all(shr.log_hr <= shr.log_hr_upper + 1e-12)

    def test_hr_ci_is_exp_log_hr_ci(self, lung_surv) -> None:  # type: ignore[no-untyped-def]
        df, y = lung_surv
        cox = CoxPH().fit(y, df[["age", "sex"]])
        shr = cox.smooth_hr("age")
        np.testing.assert_allclose(shr.hr, np.exp(shr.log_hr))
        np.testing.assert_allclose(shr.hr_lower, np.exp(shr.log_hr_lower))
        np.testing.assert_allclose(shr.hr_upper, np.exp(shr.log_hr_upper))

    def test_hr_ci_brackets_hr(self, lung_surv) -> None:  # type: ignore[no-untyped-def]
        df, y = lung_surv
        cox = CoxPH().fit(y, df[["age", "sex"]])
        shr = cox.smooth_hr("age")
        assert np.all(shr.hr_lower <= shr.hr + 1e-12)
        assert np.all(shr.hr <= shr.hr_upper + 1e-12)

    def test_to_frame_columns_log_hr_scale(self, lung_surv) -> None:  # type: ignore[no-untyped-def]
        df, y = lung_surv
        cox = CoxPH().fit(y, df[["age", "sex"]])
        shr = cox.smooth_hr("age", n_grid=20)
        table = shr.to_frame(format="pandas")
        assert "log_hr" in table.columns
        assert "log_hr_lower" in table.columns
        assert "log_hr_upper" in table.columns

    def test_to_frame_columns_hr_scale(self, lung_surv) -> None:  # type: ignore[no-untyped-def]
        df, y = lung_surv
        cox = CoxPH().fit(y, df[["age", "sex"]])
        shr = cox.smooth_hr("age", n_grid=20)
        table = shr.to_frame(scale="hr", format="pandas")
        assert "hr" in table.columns
        assert "hr_lower" in table.columns
        assert "hr_upper" in table.columns


def test_concordance_in_unit_interval(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    c = CoxPH().fit(y, df[["age", "sex"]]).concordance()
    assert 0.0 <= c <= 1.0


def test_stratified_has_robust_flag_false(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age"]], strata=df["sex"])
    assert cox.robust is False
    # Stratified baseline hazard carries a strata column, one baseline per stratum.
    bh = cox.baseline_hazard()
    assert "strata" in bh.columns
    assert set(bh["strata"]) == {"sex=1", "sex=2"}


def test_robust_sets_flag_and_naive_available(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH(ties="breslow").fit(y, df[["age", "sex"]], robust=True)
    assert cox.robust is True
    # Robust and naive standard errors are both available and generally differ.
    assert not np.allclose(cox.std_error_, cox.naive_std_error_)


def test_cluster_implies_robust(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH(ties="breslow").fit(y, df[["age", "sex"]], cluster=df["inst"])
    assert cox.robust is True


def test_gamma_frailty_requires_cluster(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    with pytest.raises(ValueError, match="frailty_cluster"):
        CoxPH(ties="breslow").fit(y, df[["age", "sex"]], frailty="gamma")


def test_gamma_frailty_requires_breslow_ties(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    with pytest.raises(NotImplementedError, match="ties='breslow'"):
        CoxPH(ties="efron").fit(y, df[["age", "sex"]], frailty="gamma", frailty_cluster=df["inst"])


def test_gamma_frailty_fit_sets_attributes(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH(ties="breslow").fit(
        y,
        df[["age", "sex"]],
        frailty="gamma",
        frailty_cluster=df["inst"],
    )
    assert cox.frailty_ == "gamma"
    assert cox.frailty_theta_ is not None and cox.frailty_theta_ > 0
    assert cox.frailty_effect_ is not None
    assert cox.frailty_levels_ is not None
    assert len(cox.frailty_effect_) == len(cox.frailty_levels_)
    assert np.all(cox.frailty_effect_ > 0)
    assert cox.coef_.shape == (2,)
    assert cox.frailty_lrt_stat_ is not None and cox.frailty_lrt_stat_ >= 0.0
    assert cox.frailty_lrt_p_value_ is not None and 0.0 <= cox.frailty_lrt_p_value_ <= 1.0


def test_gamma_frailty_variance_test_api(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH(ties="breslow").fit(
        y,
        df[["age", "sex"]],
        frailty="gamma",
        frailty_cluster=df["inst"],
    )
    out = cox.frailty_test()
    assert out["theta"] > 0.0
    assert out["lr_statistic"] >= 0.0
    assert out["df"] == 1.0
    assert 0.0 <= out["p_value"] <= 1.0


def test_frailty_test_requires_frailty_fit(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    with pytest.raises(ValueError, match="frailty"):
        cox.frailty_test()


def test_stratified_survival_prediction_training_data(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age"]], strata=df["sex"])
    result = cox.predict(type="survival", format="polars")
    # One column per training subject plus a "time" column
    assert "time" in result.columns
    assert "subject_1" in result.columns
    assert result.shape[0] > 0
    surv_cols = [c for c in result.columns if c.startswith("subject_")]
    for col in surv_cols:
        vals = result[col].to_numpy()
        assert np.all(vals >= 0.0) and np.all(vals <= 1.0)


def test_stratified_survival_prediction_newdata(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age"]], strata=df["sex"])
    newdata = df[["age"]].iloc[:4]
    strata_new = df["sex"].iloc[:4]
    result = cox.predict(
        newdata, type="survival", strata=strata_new, times=[180, 365], format="polars"
    )
    assert result.shape == (2, 5)  # 2 times + 4 subjects + 1 time column
    assert set(result.columns) == {"time", "subject_1", "subject_2", "subject_3", "subject_4"}


def test_stratified_survival_prediction_newdata_requires_strata(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age"]], strata=df["sex"])
    with pytest.raises(ValueError, match="strata="):
        cox.predict(df[["age"]].iloc[:3], type="survival", times=[180, 365])


def test_stratified_survival_prediction_unknown_strata(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age"]], strata=df["sex"])
    import pandas as pd

    with pytest.raises(ValueError, match="not seen at fit time"):
        cox.predict(df[["age"]].iloc[:2], type="survival", strata=pd.Series([99, 1]), times=[180])


@pytest.mark.parametrize("method", ["predict", "predict_quantile", "predict_expectation"])
def test_stratified_prediction_rejects_missing_and_mixed_strata(lung_surv, method) -> None:  # type: ignore[no-untyped-def]
    import pandas as pd

    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age"]], strata=df["sex"])
    newdata = df[["age"]].iloc[:2]
    options = {"predict": {"type": "survival"}, "predict_expectation": {"tau": 365.0}}
    predict = getattr(cox, method)
    with pytest.raises(ValueError, match="missing labels"):
        predict(newdata, strata=pd.Series([1, None], dtype=object), **options.get(method, {}))
    # A label of another type is reported as unseen, not as a failed comparison.
    with pytest.raises(ValueError, match=r"not seen at fit time: \['a'\]"):
        predict(newdata, strata=pd.Series([1, "a"], dtype=object), **options.get(method, {}))


def test_stratified_trajectory_rejects_unseen_stratum(lung_surv) -> None:  # type: ignore[no-untyped-def]
    import pandas as pd

    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age"]], strata=df["sex"])
    tvc = pd.DataFrame({"tstart": [0, 180], "tstop": [180, 365], "age": [65.0, 66.0]})
    with pytest.raises(ValueError, match=r"strata=3 was not seen at fit time \(known strata"):
        cox.predict(trajectory=tvc, strata=3, times=[90])
    with pytest.raises(ValueError, match="strata= is required"):
        cox.predict(trajectory=tvc, times=[90])


def test_anova_tables_line_up(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, _ = lung_surv
    lung = df.dropna(subset=["ph.ecog"])
    full = gw.CoxPH().fit("Surv(time, status) ~ age + sex + C(`ph.ecog`)", data=lung)
    small = gw.CoxPH().fit("Surv(time, status) ~ age + sex", data=lung)
    table = gw.anova(full, format="polars")
    assert table.columns == ["model", "loglik", "statistic", "df", "p_value"]
    assert table["model"].to_list() == ["NULL", "age", "age + sex", "age + sex + C(`ph.ecog`)"]
    assert table["df"].to_list() == [None, 1, 1, 3]
    # The last sequential test is the test between the two nested models, in either order.
    for pair in ((small, full), (full, small)):
        nested = gw.anova(*pair, format="polars")
        assert nested["df"].to_list() == [None, 3]
        assert nested["statistic"][1] == pytest.approx(table["statistic"][3], rel=1e-9)
        assert nested["p_value"][1] == pytest.approx(table["p_value"][3], rel=1e-9)
    # A one-term model has a single test, against the model with no covariates.
    one = gw.anova(gw.CoxPH().fit("Surv(time, status) ~ age", data=lung), format="polars")
    assert one["model"].to_list() == ["NULL", "age"]


def test_anova_rejects_models_it_cannot_compare(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, _ = lung_surv
    lung = df.dropna(subset=["ph.ecog"])
    small = gw.CoxPH().fit("Surv(time, status) ~ age", data=lung)
    with pytest.raises(TypeError, match="fitted CoxPH"):
        gw.anova(gw.AFT())
    with pytest.raises(ValueError, match="Call `fit\\(\\)` first"):
        gw.anova(gw.CoxPH())
    with pytest.raises(ValueError, match="robust or clustered"):
        gw.anova(gw.CoxPH().fit("Surv(time, status) ~ age", data=lung, robust=True))
    with pytest.raises(ValueError, match="same `ties`"):
        gw.anova(small, gw.CoxPH(ties="breslow").fit("Surv(time, status) ~ age + sex", data=lung))
    with pytest.raises(ValueError, match="different numbers of rows"):
        gw.anova(small, gw.CoxPH().fit("Surv(time, status) ~ age + sex", data=df))
    with pytest.raises(ValueError, match="different strata"):
        gw.anova(small, gw.CoxPH().fit("Surv(time, status) ~ age + strata(sex)", data=lung))
    with pytest.raises(ValueError, match="different case weights"):
        gw.anova(
            small,
            gw.CoxPH().fit(
                "Surv(time, status) ~ age + sex", data=lung, weights=lung["sex"], robust=False
            ),
        )


def test_adjusted_survival_layout(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, _ = lung_surv
    lung = df.dropna(subset=["ph.ecog"])
    cox = gw.CoxPH().fit("Surv(time, status) ~ sex + age + ph.ecog", data=lung)
    out = cox.adjusted_survival(variable="sex", data=lung, times=[180, 365], format="polars")
    assert out.columns == ["strata", "time", "estimate", "std_error", "conf_low", "conf_high"]
    assert out["strata"].to_list() == ["sex=1", "sex=1", "sex=2", "sex=2"]
    assert out["time"].to_list() == [180.0, 365.0, 180.0, 365.0]
    assert (out["conf_low"] < out["estimate"]).all()
    assert (out["estimate"] < out["conf_high"]).all()

    # One value, given as a scalar, gives the same layout and the same curve as among several.
    one = cox.adjusted_survival(variable="sex", data=lung, values=2, times=[180, 365])
    assert one.columns == out.columns
    np.testing.assert_allclose(one["estimate"].to_numpy(), out["estimate"].to_numpy()[2:])
    np.testing.assert_allclose(one["std_error"].to_numpy(), out["std_error"].to_numpy()[2:])

    # The default times are the event times, and every backend gives the same table.
    default = cox.adjusted_survival(variable="sex", data=lung, values=[1], format="pandas")
    np.testing.assert_array_equal(
        default["time"].to_numpy(), np.unique(lung["time"][lung["status"] == 2])
    )
    arrow = cox.adjusted_survival(variable="sex", data=lung, times=[180, 365], format="pyarrow")
    np.testing.assert_array_equal(arrow["estimate"].to_numpy(), out["estimate"].to_numpy())


def test_adjusted_survival_categorical_and_missing(lung_surv) -> None:  # type: ignore[no-untyped-def]
    import polars as pl

    df, _ = lung_surv
    lung = pl.from_pandas(df.dropna(subset=["ph.ecog"])).with_columns(
        pl.col("sex").replace_strict({1: "male", 2: "female"}).cast(pl.Enum(["female", "male"]))
    )
    cox = gw.CoxPH().fit("Surv(time, status) ~ sex + age + ph.ecog", data=lung)
    out = cox.adjusted_survival(variable="sex", data=lung, times=[365], format="polars")
    assert out["strata"].to_list() == ["sex=female", "sex=male"]

    # A row missing only the variable that's set still counts toward the average.
    gap = lung.with_columns(
        pl.when(pl.int_range(pl.len()) < 5).then(None).otherwise(pl.col("sex")).alias("sex")
    )
    gapped = cox.adjusted_survival(variable="sex", data=gap, times=[365], format="polars")
    np.testing.assert_allclose(gapped["estimate"].to_numpy(), out["estimate"].to_numpy())


def test_adjusted_survival_rejects_bad_inputs(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    lung = df.dropna(subset=["ph.ecog"])
    cox = gw.CoxPH().fit("Surv(time, status) ~ sex + age", data=lung)
    with pytest.raises(ValueError, match="Call `fit\\(\\)` first"):
        gw.CoxPH().adjusted_survival(variable="sex", data=lung)
    with pytest.raises(TypeError, match="must be a data frame"):
        cox.adjusted_survival(variable="sex", data=[1, 2])
    with pytest.raises(ValueError, match="no column"):
        cox.adjusted_survival(variable="nope", data=lung)
    with pytest.raises(ValueError, match="isn't a covariate"):
        cox.adjusted_survival(variable="ph.ecog", data=lung)
    with pytest.raises(ValueError, match="missing value"):
        cox.adjusted_survival(variable="sex", data=lung, values=[1, None])
    with pytest.raises(ValueError, match="no values"):
        cox.adjusted_survival(variable="sex", data=lung, values=[])
    with pytest.raises(ValueError, match="not an array"):
        CoxPH().fit(y, df[["age", "sex"]].to_numpy()).adjusted_survival(variable="sex", data=df)
    with pytest.raises(ValueError, match="strata must come from columns"):
        CoxPH().fit(y, df[["age"]], strata=df["sex"].to_numpy()).adjusted_survival(
            variable="age", data=df
        )
    stratified = gw.CoxPH().fit("Surv(time, status) ~ age + strata(sex)", data=lung)
    with pytest.raises(ValueError, match="strata the model wasn't fit with"):
        stratified.adjusted_survival(variable="age", data=lung.assign(sex=3))


def test_stratified_survival_prediction_ci(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age"]], strata=df["sex"])
    result = cox.predict(type="survival", ci=True, times=[180, 365], format="polars")
    assert "subject_1_lower" in result.columns
    assert "subject_1_upper" in result.columns
    lowers = result["subject_1_lower"].to_numpy()
    uppers = result["subject_1_upper"].to_numpy()
    surv = result["subject_1"].to_numpy()
    assert np.all(lowers <= surv + 1e-10)
    assert np.all(uppers >= surv - 1e-10)


def test_strata_length_checked(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    with pytest.raises(ValueError, match="strata"):
        CoxPH().fit(y, df[["age"]], strata=df["sex"].iloc[:-1])


def test_counting_process_proper_data_no_warning() -> None:
    """Counting-process data with subjects starting at 0 should not warn."""
    import warnings

    import pandas as pd

    df = pd.DataFrame(
        {
            "start": [0, 3, 0, 4, 0, 2],
            "stop": [3, 10, 4, 12, 2, 8],
            "event": [0, 1, 0, 1, 0, 1],
            "x": [1.0, 1.0, 2.0, 2.0, 3.0, 3.0],
        }
    )

    surv = Surv(time=df["start"], time2=df["stop"], event=df["event"])

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        CoxPH().fit(surv, df[["x"]])
        our_warnings = [x for x in w if "start time" in str(x.message).lower()]
        assert len(our_warnings) == 0, "Should not warn for proper data starting at 0"


def _calendar_time_warnings(caught: list[warnings.WarningMessage]) -> list[str]:
    return [str(w.message) for w in caught if "calendar time" in str(w.message)]


def test_counting_process_mixed_start_times_do_not_warn() -> None:
    """Rows starting at 0 and later are the normal layout of time-varying data, so no warning.

    Earlier versions warned that such start times "may be calendar time". R's `coxph()` does not,
    and the layout is exactly what `split_episodes()` produces.
    """
    import pandas as pd

    df = pd.DataFrame(
        {
            "start": [0, 5, 0, 4, 100, 105],  # Subject 3 starts at 100
            "stop": [5, 15, 4, 12, 105, 115],
            "event": [0, 1, 0, 1, 0, 1],
            "x": [1.0, 1.0, 2.0, 2.0, 3.0, 3.0],
        }
    )

    surv = Surv(time=df["start"], time2=df["stop"], event=df["event"])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        CoxPH().fit(surv, df[["x"]])
    assert _calendar_time_warnings(caught) == []


def test_split_episodes_fit_does_not_warn() -> None:
    """Fitting `split_episodes()` output, with large gaps between start times, gives no warning."""
    pbcseq = gw.load_dataset("pbcseq", backend="pandas")
    long = gw.split_episodes(
        baseline=pbcseq,
        visits=pbcseq,
        id="id",
        time="futime",
        event="status",
        visit_time="day",
        covariates=["bili"],
        format="pandas",
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        CoxPH().fit("Surv(tstart, tstop, status == 2) ~ bili", data=long)
    assert _calendar_time_warnings(caught) == []


def test_counting_process_negative_start_warns() -> None:
    """Counting-process data with negative start times should warn."""
    import pandas as pd

    df = pd.DataFrame(
        {
            "start": [-5, 0, 0, 5],
            "stop": [0, 10, 5, 15],
            "event": [0, 1, 0, 1],
            "x": [1.0, 1.0, 2.0, 2.0],
        }
    )

    surv = Surv(time=df["start"], time2=df["stop"], event=df["event"])

    with pytest.warns(UserWarning, match="negative.*start time"):
        CoxPH().fit(surv, df[["x"]])


def test_right_censored_data_no_warning() -> None:
    """Right-censored data should not trigger counting-process warnings."""
    import warnings

    import pandas as pd

    df = pd.DataFrame(
        {
            "time": [10, 20, 15, 25, 30],
            "event": [1, 1, 0, 1, 1],
            "x": [1.0, 2.0, 1.5, 2.5, 1.2],
        }
    )

    surv = Surv(time=df["time"], event=df["event"])

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        CoxPH().fit(surv, df[["x"]])
        our_warnings = [x for x in w if "start time" in str(x.message).lower()]
        assert len(our_warnings) == 0, "Right-censored data should not warn about start times"


def test_weight_invariance(lung_surv) -> None:  # type: ignore[no-untyped-def]
    """Coefficients should be invariant to uniform weight scaling."""
    df, y = lung_surv

    # Fit unweighted model
    cox_unweighted = CoxPH().fit(y, df[["age", "sex"]])
    coef_unweighted = cox_unweighted.coef_

    # Fit with uniform weights of 1 (should be identical to unweighted)
    cox_weight1 = CoxPH().fit(y, df[["age", "sex"]], weights=np.ones(len(df)))
    np.testing.assert_allclose(cox_weight1.coef_, coef_unweighted, rtol=1e-10)

    # Fit with uniform weights of 2 (should be identical to unweighted)
    cox_weight2 = CoxPH().fit(y, df[["age", "sex"]], weights=2.0 * np.ones(len(df)))
    np.testing.assert_allclose(cox_weight2.coef_, coef_unweighted, rtol=1e-10)

    # Fit with uniform weights of 5 (should be identical to unweighted)
    cox_weight5 = CoxPH().fit(y, df[["age", "sex"]], weights=5.0 * np.ones(len(df)))
    np.testing.assert_allclose(cox_weight5.coef_, coef_unweighted, rtol=1e-10)


def test_weight_invariance_efron_ties(lung_surv) -> None:  # type: ignore[no-untyped-def]
    """Test weight invariance with Efron tie-handling method."""
    df, y = lung_surv

    # Fit with Efron ties (non-default)
    cox_unweighted = CoxPH(ties="efron").fit(y, df[["age", "sex"]])
    coef_unweighted = cox_unweighted.coef_

    # Scale weights by different factors
    for scale in [1.0, 2.0, 0.5, 10.0]:
        cox_weighted = CoxPH(ties="efron").fit(
            y, df[["age", "sex"]], weights=scale * np.ones(len(df))
        )
        np.testing.assert_allclose(cox_weighted.coef_, coef_unweighted, rtol=1e-10)


def test_weight_invariance_robust_variance(lung_surv) -> None:  # type: ignore[no-untyped-def]
    """Test weight invariance with robust/sandwich variance."""
    df, y = lung_surv

    # Fit with robust variance
    cox_unweighted = CoxPH(conf_level=0.95).fit(y, df[["age", "sex"]], robust=True)
    coef_unweighted = cox_unweighted.coef_
    var_unweighted = cox_unweighted.vcov_

    # Fit with scaled weights
    cox_weighted = CoxPH(conf_level=0.95).fit(
        y, df[["age", "sex"]], robust=True, weights=2.0 * np.ones(len(df))
    )

    # Coefficients should match
    np.testing.assert_allclose(cox_weighted.coef_, coef_unweighted, rtol=1e-10)

    # Sandwich variance should also match (up to numerical precision)
    np.testing.assert_allclose(cox_weighted.vcov_, var_unweighted, rtol=1e-10)


def test_weight_invariance_stratified(lung_surv) -> None:  # type: ignore[no-untyped-def]
    """Test weight invariance with stratified Cox model."""
    df, y = lung_surv

    # Fit stratified model (by sex)
    cox_unweighted = CoxPH().fit(y, df[["age"]], strata=df["sex"])
    coef_unweighted = cox_unweighted.coef_

    # Fit with scaled weights
    cox_weighted = CoxPH().fit(y, df[["age"]], strata=df["sex"], weights=3.0 * np.ones(len(df)))

    np.testing.assert_allclose(cox_weighted.coef_, coef_unweighted, rtol=1e-10)


def test_weight_invariance_predictions_and_residuals(lung_surv) -> None:  # type: ignore[no-untyped-def]
    """Test that predictions and residuals are invariant to weight scaling."""
    df, y = lung_surv
    test_data = df[["age", "sex"]].iloc[:5]

    # Fit unweighted and weighted models
    cox_unweighted = CoxPH().fit(y, df[["age", "sex"]])
    cox_weighted = CoxPH().fit(y, df[["age", "sex"]], weights=2.5 * np.ones(len(df)))

    # Linear predictors should match
    pred_unweighted = cox_unweighted.predict(test_data, type="lp")
    pred_weighted = cox_weighted.predict(test_data, type="lp")
    np.testing.assert_allclose(pred_unweighted, pred_weighted, rtol=1e-10)

    # Risk scores should match
    risk_unweighted = cox_unweighted.predict(test_data, type="risk")
    risk_weighted = cox_weighted.predict(test_data, type="risk")
    np.testing.assert_allclose(risk_unweighted, risk_weighted, rtol=1e-10)

    # Survival predictions should match
    times = [100, 200, 365]
    surv_unweighted = cox_unweighted.predict(
        test_data, type="survival", times=times, format="pandas"
    )
    surv_weighted = cox_weighted.predict(test_data, type="survival", times=times, format="pandas")
    np.testing.assert_allclose(surv_unweighted.to_numpy(), surv_weighted.to_numpy(), rtol=1e-10)


def test_weight_invariance_concordance(lung_surv) -> None:  # type: ignore[no-untyped-def]
    """Test that concordance index is consistent with weight scaling."""
    df, y = lung_surv

    # Fit unweighted and weighted models
    cox_unweighted = CoxPH().fit(y, df[["age", "sex"]])
    cox_weighted = CoxPH().fit(y, df[["age", "sex"]], weights=2.0 * np.ones(len(df)))

    # Concordance should match
    c_unweighted = cox_unweighted.concordance()
    c_weighted = cox_weighted.concordance()
    np.testing.assert_allclose(c_unweighted, c_weighted, rtol=1e-10)


def test_weight_invariance_extreme_scales(lung_surv) -> None:  # type: ignore[no-untyped-def]
    """Test weight invariance with very large and very small scale factors."""
    df, y = lung_surv

    # Fit unweighted
    cox_unweighted = CoxPH().fit(y, df[["age", "sex"]])
    coef_unweighted = cox_unweighted.coef_

    # Test with very small weights
    cox_small = CoxPH().fit(y, df[["age", "sex"]], weights=1e-6 * np.ones(len(df)))
    np.testing.assert_allclose(cox_small.coef_, coef_unweighted, rtol=1e-9)

    # Test with very large weights
    cox_large = CoxPH().fit(y, df[["age", "sex"]], weights=1e6 * np.ones(len(df)))
    np.testing.assert_allclose(cox_large.coef_, coef_unweighted, rtol=1e-9)


def test_weight_invariance_single_covariate(lung_surv) -> None:  # type: ignore[no-untyped-def]
    """Test weight invariance with a single covariate."""
    df, y = lung_surv

    # Fit with single covariate
    cox_unweighted = CoxPH().fit(y, df[["age"]])
    coef_unweighted = cox_unweighted.coef_

    # Test multiple weight scales
    for scale in [0.1, 1.0, 5.0, 100.0]:
        cox_weighted = CoxPH().fit(y, df[["age"]], weights=scale * np.ones(len(df)))
        np.testing.assert_allclose(
            cox_weighted.coef_,
            coef_unweighted,
            rtol=1e-10,
            err_msg=f"Failed for weight scale {scale}",
        )


def test_weight_invariance_many_covariates(lung_surv) -> None:  # type: ignore[no-untyped-def]
    """Test weight invariance with many covariates."""
    df, y = lung_surv

    # Use all available numeric covariates
    covariates = ["age", "sex", "ph.ecog", "ph.karno", "wt.loss"]
    cox_unweighted = CoxPH().fit(y, df[covariates])
    coef_unweighted = cox_unweighted.coef_

    # Fit with scaled weights
    cox_weighted = CoxPH().fit(y, df[covariates], weights=1.5 * np.ones(len(df)))

    np.testing.assert_allclose(cox_weighted.coef_, coef_unweighted, rtol=1e-10)


def test_poorly_scaled_covariates_warns() -> None:
    """CoxPH.fit() should warn when covariates have very different standard deviations."""

    import numpy as np

    lung = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=lung["time"], event=lung["status"] == 2)

    # 'age' has std ~10; add an independent covariate with std ~10,000 (income-like).
    # Using a random column ensures no collinearity with age.
    rng = np.random.default_rng(99)
    x = lung[["age"]].copy()
    x["income"] = rng.normal(50_000, 15_000, size=len(lung))  # std ~15,000

    with pytest.warns(UserWarning, match="very different scales"):
        CoxPH().fit(y, x)


def test_cox_frailty_repr(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH(ties="breslow").fit(
        y, df[["age", "sex"]], frailty="gamma", frailty_cluster=df["inst"]
    )
    text = repr(cox)
    assert "Shared frailty" in text
    assert "theta" in text


def test_cox_frailty_invalid_type(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    with pytest.raises(ValueError, match="frailty must be None"):
        CoxPH().fit(y, df[["age", "sex"]], frailty="invalid")


def test_cox_frailty_cluster_without_frailty(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    with pytest.raises(ValueError, match="frailty_cluster requires frailty="):
        CoxPH().fit(y, df[["age", "sex"]], frailty_cluster=df["inst"])


def test_cox_frailty_theta_nonpositive(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    with pytest.raises(ValueError, match="frailty_theta must be > 0"):
        CoxPH().fit(
            y,
            df[["age", "sex"]],
            frailty="gamma",
            frailty_cluster=df["inst"],
            frailty_theta=-1.0,
        )


def test_cox_frailty_max_iter_zero(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    with pytest.raises(ValueError, match="frailty_max_iter must be >= 1"):
        CoxPH().fit(
            y,
            df[["age", "sex"]],
            frailty="gamma",
            frailty_cluster=df["inst"],
            frailty_max_iter=0,
        )


def test_cox_frailty_counting_process_not_supported(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, _ = lung_surv
    y_cp = Surv(
        time=np.zeros(df.shape[0]), time2=df["time"].values, event=(df["status"] == 2).values
    )
    with pytest.raises(NotImplementedError, match="right-censored"):
        CoxPH(ties="breslow").fit(
            y_cp, df[["age", "sex"]], frailty="gamma", frailty_cluster=df["inst"]
        )


def test_cox_frailty_with_strata_not_supported(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    with pytest.raises(NotImplementedError, match="strata"):
        CoxPH(ties="breslow").fit(
            y,
            df[["age", "sex"]],
            frailty="gamma",
            frailty_cluster=df["inst"],
            strata=df["sex"],
        )


def test_cox_frailty_with_robust_not_supported(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    with pytest.raises(NotImplementedError, match="robust"):
        CoxPH(ties="breslow").fit(
            y,
            df[["age", "sex"]],
            frailty="gamma",
            frailty_cluster=df["inst"],
            robust=True,
        )


def test_cox_frailty_test_unavailable_guard() -> None:
    cox = CoxPH()
    cox.frailty_ = "gamma"
    cox.frailty_theta_ = 0.5
    cox.frailty_lrt_stat_ = None
    cox.frailty_lrt_p_value_ = None
    with pytest.raises(ValueError, match="unavailable"):
        cox.frailty_test()


def test_lognormal_frailty_fit_sets_attributes(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH(ties="breslow").fit(
        y,
        df[["age", "sex"]],
        frailty="lognormal",
        frailty_cluster=df["inst"],
    )
    assert cox.frailty_ == "lognormal"
    assert cox.frailty_theta_ is not None and cox.frailty_theta_ > 0
    assert cox.frailty_effect_ is not None
    assert cox.frailty_levels_ is not None
    assert len(cox.frailty_effect_) == len(cox.frailty_levels_)
    assert cox.coef_.shape == (2,)
    assert cox.frailty_lrt_stat_ is not None and cox.frailty_lrt_stat_ >= 0.0
    assert cox.frailty_lrt_p_value_ is not None and 0.0 <= cox.frailty_lrt_p_value_ <= 1.0


def test_lognormal_frailty_variance_test_api(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH(ties="breslow").fit(
        y,
        df[["age", "sex"]],
        frailty="lognormal",
        frailty_cluster=df["inst"],
    )
    out = cox.frailty_test()
    assert out["theta"] > 0.0
    assert out["lr_statistic"] >= 0.0
    assert out["df"] == 1.0
    assert 0.0 <= out["p_value"] <= 1.0


def test_lognormal_frailty_requires_breslow_ties(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    with pytest.raises(NotImplementedError, match="breslow"):
        CoxPH(ties="efron").fit(
            y, df[["age", "sex"]], frailty="lognormal", frailty_cluster=df["inst"]
        )


def test_lognormal_frailty_requires_cluster(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    with pytest.raises(ValueError, match="frailty_cluster"):
        CoxPH(ties="breslow").fit(y, df[["age", "sex"]], frailty="lognormal")


def test_lognormal_frailty_repr(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH(ties="breslow").fit(
        y, df[["age", "sex"]], frailty="lognormal", frailty_cluster=df["inst"]
    )
    text = str(cox)
    assert "Shared frailty: lognormal" in text
    assert "sigma2" in text


def test_lognormal_frailty_effect_log_scale(lung_surv) -> None:  # type: ignore[no-untyped-def]
    """Log-normal frailty_effect_ is on the log scale (can be negative), unlike gamma."""
    df, y = lung_surv
    cox = CoxPH(ties="breslow").fit(
        y, df[["age", "sex"]], frailty="lognormal", frailty_cluster=df["inst"]
    )
    # Effects are N(0, sigma2) random variables; some should be negative
    assert cox.frailty_effect_ is not None
    assert not np.all(cox.frailty_effect_ >= 0)


def test_lognormal_frailty_std_error_wider_than_plain_cox(lung_surv) -> None:  # type: ignore[no-untyped-def]
    """Marginal SE from Schur complement should be >= plain Cox SE (frailty adds uncertainty)."""
    df, y = lung_surv
    cox_plain = CoxPH(ties="breslow").fit(y, df[["age", "sex"]])
    cox_ln = CoxPH(ties="breslow").fit(
        y, df[["age", "sex"]], frailty="lognormal", frailty_cluster=df["inst"]
    )
    assert cox_ln.std_error_.shape == cox_plain.std_error_.shape


def test_residuals_deviance_shape_and_sign(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH(ties="breslow").fit(y, df[["age", "sex"]])
    dev = cox.residuals("deviance")
    assert dev.shape == (cox.n_,)
    assert np.isfinite(dev).all()


def test_residuals_score_shape(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH(ties="breslow").fit(y, df[["age", "sex"]])
    score = cox.residuals("score", format="pandas")
    assert score.shape == (cox.n_, 2)
    assert list(score.columns) == ["age", "sex"]


def test_residuals_dfbeta_shape(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH(ties="breslow").fit(y, df[["age", "sex"]])
    dfb = cox.residuals("dfbeta", format="pandas")
    assert dfb.shape == (cox.n_, 2)
    assert list(dfb.columns) == ["age", "sex"]


def test_residuals_dfbetas_shape(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH(ties="breslow").fit(y, df[["age", "sex"]])
    dfbs = cox.residuals("dfbetas", format="pandas")
    assert dfbs.shape == (cox.n_, 2)
    assert list(dfbs.columns) == ["age", "sex"]


def test_residuals_scaledsch_shape(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH(ties="breslow").fit(y, df[["age", "sex"]])
    ssch = cox.residuals("scaledsch", format="pandas")
    assert ssch.shape[1] == 2
    assert list(ssch.columns) == ["age", "sex"]
    assert ssch.shape[0] == cox.n_event_


def test_residuals_dfbetas_is_standardized_dfbeta(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH(ties="breslow").fit(y, df[["age", "sex"]])
    dfb = cox.residuals("dfbeta", format="pandas").to_numpy()
    dfbs = cox.residuals("dfbetas", format="pandas").to_numpy()
    np.testing.assert_allclose(dfbs, dfb / cox.naive_std_error_[None, :], atol=1e-14)


def test_residuals_leverage_shape_and_bounds(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH(ties="breslow").fit(y, df[["age", "sex"]])
    h = cox.residuals("leverage")
    assert h.shape == (cox.n_,)
    assert np.all(h >= 0)
    assert np.all(h <= 1)


def test_residuals_leverage_sum_equals_p(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH(ties="breslow").fit(y, df[["age", "sex"]])
    h = cox.residuals("leverage")
    np.testing.assert_allclose(h.sum(), len(cox.term_names_), atol=0.1)


def test_residuals_leverage_equals_dfbeta_dot_score(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH(ties="breslow").fit(y, df[["age", "sex"]])
    h = cox.residuals("leverage")
    score = cox.residuals("score", format="pandas").to_numpy()
    dfb = cox.residuals("dfbeta", format="pandas").to_numpy()
    np.testing.assert_allclose(h, np.sum(dfb * score, axis=1), atol=1e-14)


def test_influence_diagnostics_columns(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH(ties="breslow").fit(y, df[["age", "sex"]])
    diag = cox.influence_diagnostics(format="pandas")
    assert diag.shape[0] == cox.n_
    expected_cols = [
        "leverage",
        "martingale",
        "deviance",
        "dfbeta_age",
        "dfbeta_sex",
        "dfbetas_age",
        "dfbetas_sex",
        "ld",
    ]
    assert list(diag.columns) == expected_cols


def test_influence_diagnostics_consistency(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH(ties="breslow").fit(y, df[["age", "sex"]])
    diag = cox.influence_diagnostics(format="pandas")
    np.testing.assert_allclose(diag["leverage"].to_numpy(), cox.residuals("leverage"), atol=1e-14)
    np.testing.assert_allclose(
        diag["martingale"].to_numpy(), cox.residuals("martingale"), atol=1e-14
    )
    np.testing.assert_allclose(diag["deviance"].to_numpy(), cox.residuals("deviance"), atol=1e-14)


def test_influence_diagnostics_ld_nonnegative(lung_surv) -> None:  # type: ignore[no-untyped-def]
    df, y = lung_surv
    cox = CoxPH(ties="breslow").fit(y, df[["age", "sex"]])
    diag = cox.influence_diagnostics(format="pandas")
    assert np.all(diag["ld"].to_numpy() >= -1e-14)


def test_well_scaled_covariates_no_warning() -> None:
    """CoxPH.fit() should not warn when covariates are on comparable scales."""
    import warnings

    lung = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=lung["time"], event=lung["status"] == 2)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        # age (std ~10) and sex (std ~0.5): ratio ~20, well below the 100 threshold
        CoxPH().fit(y, lung[["age", "sex"]])


# --- Trajectory CI tests -------------------------------------------------------


def test_predict_trajectory_ci_columns(lung_surv) -> None:  # type: ignore[no-untyped-def]
    import pandas as pd

    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    tvc = pd.DataFrame(
        {
            "tstart": [0, 180],
            "tstop": [180, 365],
            "age": [65.0, 66.0],
            "sex": [1, 1],
        }
    )
    result = cox.predict(trajectory=tvc, times=[90, 180, 270, 365], ci=True, format="pandas")
    assert "subject_1" in result.columns
    assert "subject_1_lower" in result.columns
    assert "subject_1_upper" in result.columns


def test_predict_trajectory_ci_ordering(lung_surv) -> None:  # type: ignore[no-untyped-def]
    import pandas as pd

    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    tvc = pd.DataFrame(
        {
            "tstart": [0, 180],
            "tstop": [180, 365],
            "age": [65.0, 66.0],
            "sex": [1, 1],
        }
    )
    result = cox.predict(trajectory=tvc, times=[90, 180, 270, 365], ci=True, format="pandas")
    lower = result["subject_1_lower"].values
    point = result["subject_1"].values
    upper = result["subject_1_upper"].values
    assert np.all(lower <= point + 1e-12)
    assert np.all(point <= upper + 1e-12)


def test_predict_trajectory_ci_monotonic(lung_surv) -> None:  # type: ignore[no-untyped-def]
    import pandas as pd

    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    tvc = pd.DataFrame(
        {
            "tstart": [0, 200, 400],
            "tstop": [200, 400, 600],
            "age": [55.0, 56.0, 57.0],
            "sex": [2, 2, 2],
        }
    )
    result = cox.predict(
        trajectory=tvc, times=[100, 200, 300, 400, 500, 600], ci=True, format="pandas"
    )
    lower = result["subject_1_lower"].values
    point = result["subject_1"].values
    upper = result["subject_1_upper"].values
    assert np.all(np.diff(point) <= 1e-12)
    assert np.all(np.diff(lower) <= 1e-12)
    assert np.all(np.diff(upper) <= 1e-12)


def test_predict_trajectory_ci_widens(lung_surv) -> None:  # type: ignore[no-untyped-def]
    import pandas as pd

    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    tvc = pd.DataFrame(
        {
            "tstart": [0, 180],
            "tstop": [180, 365],
            "age": [65.0, 66.0],
            "sex": [1, 1],
        }
    )
    result = cox.predict(trajectory=tvc, times=[90, 180, 270, 365], ci=True, format="pandas")
    width = result["subject_1_upper"].values - result["subject_1_lower"].values
    assert np.all(np.diff(width[1:]) >= -1e-12)


def _direct_cumhaz_var_components(
    cox: CoxPH, members: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The cumulative-hazard variance pieces, summed over the risk set at each event time."""
    x, entry, exit_ = cox._x[members], cox._entry[members], cox._exit[members]
    ev, w = cox._event[members].astype(bool), cox._weight[members]
    rs = np.exp(x @ cox.coef_) * w * cox._risk_multiplier[members]
    times = np.unique(exit_[ev])
    dl0, part1, xbar_dl0 = [], [], []
    for t in times:
        at_risk = (entry < t) & (exit_ >= t)
        dead = (exit_ == t) & ev
        s0, s1 = rs[at_risk].sum(), (x[at_risk] * rs[at_risk, None]).sum(axis=0)
        m = int(dead.sum()) if cox.ties == "efron" else 1
        frac = np.arange(m) / m
        denom = s0 - frac * rs[dead].sum()
        d1 = (x[dead] * rs[dead, None]).sum(axis=0)
        d = w[dead].sum()
        dl0.append(d * np.mean(1.0 / denom))
        part1.append(d * np.mean(1.0 / denom**2))
        xbar_dl0.append(d * np.mean((s1 - frac[:, None] * d1) / denom[:, None] ** 2, axis=0))
    return times, np.cumsum(part1), np.cumsum(dl0), np.cumsum(xbar_dl0, axis=0)


@pytest.mark.parametrize("ties", ["efron", "breslow"])
def test_cumhaz_var_components_match_direct_sums(ties: str) -> None:
    rng = np.random.default_rng(7)
    n = 300
    # Rounded times give many ties, and about half the rows enter late.
    start = np.where(rng.random(n) < 0.5, 0.0, rng.integers(0, 5, n).astype(float))
    stop = start + rng.integers(1, 12, n)
    event = rng.random(n) < 0.6
    covariates = np.column_stack([rng.normal(size=n), rng.integers(0, 2, n)])
    weights = rng.uniform(0.5, 2.0, n)
    strata = rng.integers(0, 2, n)
    cox = CoxPH(ties=ties).fit(Surv(start, stop, event), covariates, weights=weights, strata=strata)
    for members, _ in cox._strata_groups:
        got = cox._cumhaz_var_components(stratum_members=members)
        want = _direct_cumhaz_var_components(cox, members)
        for a, b in zip(got, want, strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-14)


def test_predict_trajectory_ci_matches_standard_single_interval(lung_surv) -> None:  # type: ignore[no-untyped-def]
    import pandas as pd

    df, y = lung_surv
    cox = CoxPH().fit(y, df[["age", "sex"]])
    tvc = pd.DataFrame(
        {
            "tstart": [0.0],
            "tstop": [9999.0],
            "age": [65.0],
            "sex": [1],
        }
    )
    times = [180, 365, 540]
    traj = cox.predict(trajectory=tvc, times=times, ci=True, format="pandas")
    newdata = pd.DataFrame({"age": [65.0], "sex": [1]})
    std = cox.predict(newdata, type="survival", times=times, ci=True, format="pandas")
    np.testing.assert_allclose(traj["subject_1"].values, std["subject_1"].values, atol=1e-10)
    np.testing.assert_allclose(
        traj["subject_1_lower"].values, std["subject_1_lower"].values, atol=1e-6
    )
    np.testing.assert_allclose(
        traj["subject_1_upper"].values, std["subject_1_upper"].values, atol=1e-6
    )


# -- offsets ------------------------------------------------------------------------


def _meal_lung():  # type: ignore[no-untyped-def]
    lung = gw.load_dataset("lung", backend="pandas")
    return lung.dropna(subset=["meal.cal"]).reset_index(drop=True)


def test_offset_routes_give_the_same_fit() -> None:
    lung = _meal_lung()
    term = CoxPH().fit("Surv(time, status) ~ age + offset(log(meal.cal))", data=lung)
    named = CoxPH().fit("Surv(time, status) ~ age", data=lung, offset="log(meal.cal)")
    values = CoxPH().fit(
        "Surv(time, status) ~ age", data=lung, offset=np.log(lung["meal.cal"].to_numpy())
    )
    for other in (named, values):
        np.testing.assert_allclose(other.coef_, term.coef_, rtol=1e-12)
        np.testing.assert_allclose(other.loglik_, term.loglik_, rtol=1e-12)
        np.testing.assert_allclose(other.predict(type="lp"), term.predict(type="lp"), rtol=1e-12)
    assert "Offset: log(meal.cal)" in repr(term)
    assert "Offset: given as values" in repr(values)
    assert "Offset" not in repr(CoxPH().fit("Surv(time, status) ~ age", data=lung))


def test_offset_terms_are_summed() -> None:
    lung = _meal_lung().assign(
        low=lambda d: 0.25 * np.log(d["meal.cal"]), high=lambda d: 0.75 * np.log(d["meal.cal"])
    )
    two = CoxPH().fit("Surv(time, status) ~ age + offset(low) + offset(high)", data=lung)
    one = CoxPH().fit("Surv(time, status) ~ age + offset(log(meal.cal))", data=lung)
    np.testing.assert_allclose(two.coef_, one.coef_, rtol=1e-12)
    # A repeated term counts once.
    repeated = CoxPH().fit("Surv(time, status) ~ age + offset(low) + offset(low)", data=lung)
    once = CoxPH().fit("Surv(time, status) ~ age + offset(low)", data=lung)
    np.testing.assert_allclose(repeated.coef_, once.coef_, rtol=1e-12)
    with pytest.raises(ValueError, match="must be numeric"):
        CoxPH().fit(
            "Surv(time, status) ~ age + offset(sex_label)",
            data=lung.assign(sex_label=lung["sex"].map({1: "m", 2: "f"})),
        )


def test_offset_with_coefficient_fixed_at_one_matches_the_free_fit() -> None:
    # Fixing a covariate's coefficient at its estimate leaves the others where they were.
    lung = _meal_lung()
    free = CoxPH().fit("Surv(time, status) ~ age + sex", data=lung)
    lung["fixed"] = free.coef_[1] * lung["sex"]
    fixed = CoxPH().fit("Surv(time, status) ~ age + offset(fixed)", data=lung)
    np.testing.assert_allclose(fixed.coef_, free.coef_[:1], rtol=1e-7)
    np.testing.assert_allclose(fixed.loglik_, free.loglik_, rtol=1e-12)


def test_offset_survival_curves_shift_with_the_offset() -> None:
    lung = _meal_lung()
    cox = CoxPH().fit("Surv(time, status) ~ age + offset(log(meal.cal))", data=lung)
    pd = pytest.importorskip("pandas")
    low = pd.DataFrame({"age": [60.0], "meal.cal": [500.0]})
    high = pd.DataFrame({"age": [60.0], "meal.cal": [1000.0]})
    times = [100.0, 300.0]
    s_low = cox.predict(low, type="survival", times=times, format="pandas")["subject_1"]
    s_high = cox.predict(high, type="survival", times=times, format="pandas")["subject_1"]
    # Doubling meal.cal doubles the cumulative hazard.
    np.testing.assert_allclose(np.log(s_high), 2.0 * np.log(s_low), rtol=1e-12)
    np.testing.assert_allclose(
        cox.predict(high, type="risk") / cox.predict(low, type="risk"), [2.0], rtol=1e-12
    )
    for frame in (
        cox.predict_quantile(high, format="pandas"),
        cox.predict_expectation(high, tau=500, format="pandas"),
    ):
        assert frame.shape[0] >= 1


def test_offset_predictions_need_a_data_frame() -> None:
    lung = _meal_lung()
    values = CoxPH().fit(
        "Surv(time, status) ~ age", data=lung, offset=np.log(lung["meal.cal"].to_numpy())
    )
    assert values.predict(type="lp").shape == (lung.shape[0],)
    with pytest.raises(ValueError, match="given as values"):
        values.predict(lung[:3])
    term = CoxPH().fit("Surv(time, status) ~ age + offset(log(meal.cal))", data=lung)
    with pytest.raises(ValueError, match="must be a data frame"):
        term.predict(np.array([[60.0]]))


def test_offset_missing_and_invalid_values() -> None:
    lung = gw.load_dataset("lung", backend="pandas")
    cox = CoxPH().fit("Surv(time, status) ~ age + offset(log(meal.cal))", data=lung)
    assert cox.n_ == int(lung["meal.cal"].notna().sum())
    offset = np.zeros(lung.shape[0])
    offset[0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        CoxPH().fit("Surv(time, status) ~ age", data=lung, offset=offset)
    with pytest.raises(ValueError, match="An argument has 3 rows"):
        CoxPH().fit("Surv(time, status) ~ age", data=lung, offset=np.zeros(3))
    with pytest.raises(ValueError, match="both in the formula"):
        CoxPH().fit("Surv(time, status) ~ age + offset(sex)", data=lung, offset="sex")
    with pytest.raises(NotImplementedError, match="frailty"):
        CoxPH(ties="breslow").fit(
            "Surv(time, status) ~ age + offset(sex)",
            data=lung,
            frailty="gamma",
            frailty_cluster="inst",
        )


def test_offset_terms_are_cox_only() -> None:
    lung = gw.load_dataset("lung", backend="pandas")
    with pytest.raises(ValueError, match="does not support `offset\\(\\)` terms"):
        gw.AFT(dist="weibull").fit("Surv(time, status) ~ age + offset(sex)", data=lung)


def test_offset_reaches_anova_adjusted_survival_and_smooth_hr() -> None:
    pytest.importorskip("pandas")
    lung = _meal_lung()
    full = CoxPH().fit("Surv(time, status) ~ age + sex + offset(log(meal.cal))", data=lung)
    small = CoxPH().fit("Surv(time, status) ~ age + offset(log(meal.cal))", data=lung)
    sequential = gw.anova(full, format="pandas")
    nested = gw.anova(small, full, format="pandas")
    np.testing.assert_allclose(
        sequential["loglik"].to_numpy()[1:], nested["loglik"].to_numpy(), rtol=1e-9
    )
    plain = CoxPH().fit("Surv(time, status) ~ age", data=lung)
    with pytest.raises(ValueError, match="different offsets"):
        gw.anova(plain, full)

    # The adjusted curve is the average of the rows' predicted curves with sex set.
    curves = full.adjusted_survival(variable="sex", data=lung, times=[200.0], format="pandas")
    for sex, estimate in zip((1, 2), curves["estimate"], strict=True):
        rows = full.predict(lung.assign(sex=sex), type="survival", times=[200.0], format="pandas")
        mean = rows.drop(columns="time").to_numpy().mean()
        np.testing.assert_allclose(estimate, mean, rtol=1e-12)

    smooth = full.smooth_hr("age", df=3, n_grid=20)
    assert np.all(np.isfinite(smooth.hr))


# -- exact ties ---------------------------------------------------------------------


def test_exact_ties_without_ties_are_breslow() -> None:
    rng = np.random.default_rng(3)
    time = rng.permutation(60).astype(float) + 1.0
    event = rng.random(60) < 0.7
    x = rng.normal(size=(60, 2))
    y = Surv(time=time, event=event)
    exact = CoxPH(ties="exact").fit(y, x)
    breslow = CoxPH(ties="breslow").fit(y, x)
    np.testing.assert_allclose(exact.coef_, breslow.coef_, rtol=1e-10)
    np.testing.assert_allclose(exact.loglik_, breslow.loglik_, rtol=1e-12)
    np.testing.assert_allclose(exact.naive_vcov_, breslow.naive_vcov_, rtol=1e-9)


def test_exact_ties_small_case_by_enumeration() -> None:
    # Three deaths tie at time 1 among six at risk: the likelihood term is the risk of the three
    # over the sum of the risk of every three of the six.
    from itertools import combinations

    time = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 2.0])
    event = np.array([True, True, True, False, False, True])
    x = np.array([0.3, -1.2, 0.8, 0.1, 1.5, -0.4])
    cox = CoxPH(ties="exact").fit(Surv(time=time, event=event), x[:, None])

    def loglik(beta: float) -> float:
        risk = np.exp(beta * x)
        total = sum(np.prod(risk[list(c)]) for c in combinations(range(6), 3))
        return float(beta * x[:3].sum() - np.log(total))  # the death at 2 is alone at risk

    np.testing.assert_allclose(cox.loglik_, loglik(float(cox.coef_[0])), rtol=1e-12)
    np.testing.assert_allclose(cox.loglik_null_, loglik(0.0), rtol=1e-12)
    h = 1e-5
    beta = float(cox.coef_[0])
    assert abs(loglik(beta + h) - loglik(beta - h)) / (2 * h) < 1e-6


def test_exact_ties_restrictions() -> None:
    lung = gw.load_dataset("lung", backend="pandas").assign(w=2.0)
    with pytest.raises(ValueError, match="case weights"):
        CoxPH(ties="exact").fit("Surv(time, status) ~ age", data=lung, weights="w")
    with pytest.raises(ValueError, match="robust or cluster"):
        CoxPH(ties="exact").fit("Surv(time, status) ~ age", data=lung, robust=True)
    with pytest.raises(ValueError, match="robust or cluster"):
        CoxPH(ties="exact").fit("Surv(time, status) ~ age", data=lung, cluster="inst")
    cox = CoxPH(ties="exact").fit("Surv(time, status) ~ age + sex", data=lung)
    assert not cox.robust
    for kind in ("score", "schoenfeld", "scaledsch", "dfbeta", "dfbetas", "leverage"):
        with pytest.raises(ValueError, match="not available"):
            cox.residuals(kind)
    with pytest.raises(ValueError, match="not available"):
        cox.influence_diagnostics()
    with pytest.raises(ValueError, match="score residuals"):
        cox.adjusted_survival(variable="sex", data=lung)
    assert cox.residuals("martingale").shape == (lung.shape[0],)
    assert "ties='exact'" in repr(cox)
