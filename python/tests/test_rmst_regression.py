"""Regression for the restricted mean survival time, by IPCW and by pseudo-values."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest

import greenwood as gw

from ._r_parity import assert_allclose_to_r, load_fixture

FORMULAS = {"camis": "trt + sex_male + age", "veteran": "trt + karno + age"}
IPCW_KEYS = {
    "rmst_identity": ("identity", "rmst"),
    "rmst_log": ("log", "rmst"),
    "rmtl_log": ("log", "rmtl"),
}
PSEUDO_KEYS = {
    "rmst_identity": ("identity", "rmst"),
    "rmst_log": ("log", "rmst"),
    "rmtl_identity": ("identity", "rmtl"),
    "rmtl_log": ("log", "rmtl"),
}


def _data(case: str) -> pl.DataFrame:
    return pl.DataFrame(load_fixture("rmst_regression")[f"{case}_data"], strict=False)


def _camis() -> pl.DataFrame:
    return _data("camis")


def _check(fit: gw.RMSTRegression, want: dict[str, Any], label: str) -> None:
    assert fit.term_names_ == want["terms"]
    assert_allclose_to_r(fit.coef_, want["coef"], what=f"{label} coef")
    assert_allclose_to_r(fit.std_error_, want["std_error"], what=f"{label} se")
    assert_allclose_to_r(fit.z_, want["statistic"], what=f"{label} z")
    assert_allclose_to_r(fit.p_value_, want["p_value"], what=f"{label} p")
    assert_allclose_to_r(fit.conf_low_, want["conf_low"], what=f"{label} conf_low")
    assert_allclose_to_r(fit.conf_high_, want["conf_high"], what=f"{label} conf_high")
    vcov = np.asarray(want["vcov"], dtype=float).ravel()
    assert_allclose_to_r(fit.vcov_.ravel(), vcov.tolist(), what=f"{label} vcov")


@pytest.mark.rparity
@pytest.mark.parametrize("case", ["camis", "veteran"])
@pytest.mark.parametrize("key", list(IPCW_KEYS))
@pytest.mark.parametrize("mode", ["by_arm", "pooled"])
def test_ipcw_matches_r(case: str, key: str, mode: str) -> None:
    want = load_fixture("rmst_regression")[case]
    link, estimand = IPCW_KEYS[key]
    fit = gw.RMSTRegression(tau=want["tau"], link=link, estimand=estimand).fit(
        f"Surv(time, event) ~ {FORMULAS[case]}",
        data=_data(case),
        censoring_strata="trt" if mode == "by_arm" else None,
    )
    expected = want["ipcw"][key][mode]
    _check(fit, expected, f"{case} {key} {mode}")
    assert fit.weights_ is not None
    assert_allclose_to_r(fit.weights_, expected["weights"], what=f"{case} {key} weights")
    assert fit.pseudo_values_ is None


@pytest.mark.rparity
@pytest.mark.parametrize("case", ["camis", "veteran"])
@pytest.mark.parametrize("key", list(PSEUDO_KEYS))
def test_pseudo_matches_r(case: str, key: str) -> None:
    want = load_fixture("rmst_regression")[case]
    link, estimand = PSEUDO_KEYS[key]
    fit = gw.RMSTRegression(tau=want["tau"], method="pseudo", link=link, estimand=estimand).fit(
        f"Surv(time, event) ~ {FORMULAS[case]}", data=_data(case)
    )
    _check(fit, want["pseudo"][key], f"{case} pseudo {key}")
    assert fit.pseudo_values_ is not None
    assert_allclose_to_r(fit.pseudo_values_, want["pseudo"]["pseudo_values"], what="pseudo")
    # The pseudo-values average to the Kaplan-Meier RMST.
    assert np.mean(fit.pseudo_values_) == pytest.approx(want["pseudo"]["rmst"], rel=1e-12)
    assert fit.weights_ is None


def test_published_camis_values() -> None:
    # The CAMIS project's IPCW results for lung, with the censoring curves estimated by arm.
    data = _camis()
    formula = "Surv(time, event) ~ trt + sex_male + age"
    published = {
        ("identity", "rmst"): [380.8065, -9.8835, -54.2552, -1.3874],
        ("log", "rmst"): [6.0191, -0.0367, -0.2085, -0.0054],
        ("log", "rmtl"): [3.0771, 0.1222, 0.6396, 0.0151],
    }
    for (link, estimand), coef in published.items():
        fit = gw.RMSTRegression(tau=350, link=link, estimand=estimand).fit(
            formula, data=data, censoring_strata="trt"
        )
        np.testing.assert_allclose(fit.coef_, coef, atol=5e-5)
    fit = gw.RMSTRegression(tau=350).fit(formula, data=data, censoring_strata="trt")
    np.testing.assert_allclose(fit.std_error_, [48.9428, 14.8654, 15.5813, 0.7904], atol=5e-5)

    # And the pseudo-value ones.
    pseudo = gw.RMSTRegression(tau=350, method="pseudo").fit(formula, data=data)
    np.testing.assert_allclose(pseudo.coef_, [374.8824, -18.4175, -48.1725, -1.2208], atol=5e-5)
    np.testing.assert_allclose(pseudo.std_error_, [47.2944, 14.2202, 14.1970, 0.7665], atol=5e-5)
    log = gw.RMSTRegression(tau=350, method="pseudo", link="log").fit(formula, data=data)
    np.testing.assert_allclose(log.coef_, [5.96235, -0.07002, -0.18220, -0.00419], atol=5e-6)


def test_surv_and_formula_inputs_agree() -> None:
    data = _camis()
    by_formula = gw.RMSTRegression(tau=350).fit(
        "Surv(time, event) ~ trt + age", data=data, censoring_strata="trt"
    )
    surv = gw.Surv(time=data["time"].to_numpy(), event=data["event"].to_numpy())
    by_surv = gw.RMSTRegression(tau=350).fit(
        surv, data.select("trt", "age").to_numpy(), censoring_strata=data["trt"].to_numpy()
    )
    by_names = gw.RMSTRegression(tau=350).fit(
        surv, ["trt", "age"], data=data.to_pandas(), censoring_strata="trt"
    )
    np.testing.assert_allclose(by_surv.coef_, by_formula.coef_, rtol=1e-12)
    np.testing.assert_allclose(by_surv.vcov_, by_formula.vcov_, rtol=1e-12)
    np.testing.assert_allclose(by_names.coef_, by_formula.coef_, rtol=1e-12)


def test_intercept_only_gives_the_kaplan_meier_rmst() -> None:
    data = _camis()
    surv = gw.Surv(time=data["time"].to_numpy(), event=data["event"].to_numpy())
    rmst = gw.KaplanMeier().fit(surv).rmst(350.0, format="polars")["estimate"][0]
    ipcw = gw.RMSTRegression(tau=350).fit(surv)
    pseudo = gw.RMSTRegression(tau=350, method="pseudo").fit(surv)
    assert ipcw.term_names_ == ["(Intercept)"]
    # The pseudo-values average to the Kaplan-Meier RMST. The IPCW weights take the censoring
    # curve at each row's own time, censorings tied with it included, so with such ties the IPCW
    # mean is only close to it.
    assert pseudo.coef_[0] == pytest.approx(rmst, rel=1e-10)
    assert ipcw.coef_[0] == pytest.approx(rmst, rel=1e-3)


def test_without_censoring_the_fit_is_least_squares() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(size=60)
    time = rng.exponential(scale=np.exp(1.0 + 0.4 * x)) + 0.01
    surv = gw.Surv(time=time, event=np.ones(60, dtype=bool))
    tau = float(np.quantile(time, 0.8))
    design = np.column_stack([np.ones(60), x])
    ls = np.linalg.lstsq(design, np.minimum(time, tau), rcond=None)[0]
    for method in ("ipcw", "pseudo"):
        fit = gw.RMSTRegression(tau=tau, method=method).fit(surv, x[:, None])
        np.testing.assert_allclose(fit.coef_, ls, rtol=1e-10)
    fit = gw.RMSTRegression(tau=tau, method="pseudo").fit(surv, x[:, None])
    np.testing.assert_allclose(fit.pseudo_values_, np.minimum(time, tau), rtol=1e-10)


def test_rmtl_identity_mirrors_rmst() -> None:
    data = _camis()
    formula = "Surv(time, event) ~ trt + sex_male + age"
    for method in ("ipcw", "pseudo"):
        rmst = gw.RMSTRegression(tau=350, method=method).fit(formula, data=data)
        rmtl = gw.RMSTRegression(tau=350, method=method, estimand="rmtl").fit(formula, data=data)
        np.testing.assert_allclose(rmtl.coef_[1:], -rmst.coef_[1:], rtol=1e-10)
        np.testing.assert_allclose(rmtl.coef_[0], 350 - rmst.coef_[0], rtol=1e-10)
        np.testing.assert_allclose(rmtl.std_error_, rmst.std_error_, rtol=1e-10)


def test_predict() -> None:
    data = _camis()
    fit = gw.RMSTRegression(tau=350, link="log").fit(
        "Surv(time, event) ~ trt + age", data=data, censoring_strata="trt"
    )
    new = pl.DataFrame({"trt": [0, 1], "age": [60.0, 60.0]})
    lp = fit.predict(new, type="lp")
    np.testing.assert_allclose(
        lp, fit.coef_[0] + fit.coef_[1] * np.array([0, 1]) + fit.coef_[2] * 60
    )
    np.testing.assert_allclose(fit.predict(new), np.exp(lp))
    assert fit.predict().shape == (data.height,)
    identity = gw.RMSTRegression(tau=350).fit("Surv(time, event) ~ trt + age", data=data)
    np.testing.assert_allclose(identity.predict(new), identity.predict(new, type="lp"))
    with pytest.raises(ValueError, match="type"):
        fit.predict(new, type="survival")


def test_to_frame_tidy_and_glance() -> None:
    data = _camis()
    fit = gw.RMSTRegression(tau=350, link="log").fit(
        "Surv(time, event) ~ trt + age", data=data, censoring_strata="trt"
    )
    table = fit.to_frame(format="pandas")
    assert isinstance(table, pd.DataFrame)
    assert list(table.columns) == [
        "term",
        "estimate",
        "std_error",
        "statistic",
        "p_value",
        "conf_low",
        "conf_high",
    ]
    ratios = fit.to_frame(format="polars", exponentiate=True)
    np.testing.assert_allclose(ratios["estimate"].to_numpy(), np.exp(fit.coef_))
    np.testing.assert_allclose(ratios["conf_low"].to_numpy(), np.exp(fit.conf_low_))
    np.testing.assert_allclose(ratios["std_error"].to_numpy(), fit.std_error_)
    tidied = gw.tidy(fit, format="polars", exponentiate=True)
    np.testing.assert_allclose(tidied["estimate"].to_numpy(), np.exp(fit.coef_))
    glance = gw.glance(fit, format="polars")
    assert glance.columns == ["method", "link", "estimand", "tau", "n", "n_event"]
    assert glance.row(0) == ("ipcw", "log", "rmst", 350.0, 228, 165)
    identity = gw.RMSTRegression(tau=350).fit("Surv(time, event) ~ trt", data=data)
    with pytest.raises(ValueError, match="log-link"):
        identity.to_frame(exponentiate=True)


def test_repr() -> None:
    data = _camis()
    assert "<unfitted>" in repr(gw.RMSTRegression(tau=350))
    fit = gw.RMSTRegression(tau=350).fit(
        "Surv(time, event) ~ trt + age", data=data, censoring_strata="trt"
    )
    text = repr(fit)
    assert "RMST at tau = 350" in text
    assert "IPCW, identity link" in text
    assert "n = 228, events = 165" in text
    assert "each of 2 strata" in text
    pooled = gw.RMSTRegression(tau=350, method="pseudo", estimand="rmtl").fit(
        "Surv(time, event) ~ trt", data=data
    )
    assert "RMTL at tau = 350, pseudo-values" in repr(pooled)
    assert "Censoring weights" not in repr(pooled)


def test_missing_rows_are_dropped() -> None:
    data = _camis().with_columns(
        pl.when(pl.int_range(pl.len()).is_in([2, 40]))
        .then(None)
        .otherwise(pl.col("age"))
        .alias("age")
    )
    fit = gw.RMSTRegression(tau=350).fit("Surv(time, event) ~ trt + age", data=data)
    assert fit.n_ == 226
    assert fit.n_dropped_ == 2
    complete = gw.RMSTRegression(tau=350).fit(
        "Surv(time, event) ~ trt + age", data=data.drop_nulls()
    )
    np.testing.assert_allclose(fit.coef_, complete.coef_, rtol=1e-12)
    assert "2 observations deleted" in repr(fit)


def test_arguments_are_checked() -> None:
    data = _camis()
    formula = "Surv(time, event) ~ trt"
    with pytest.raises(ValueError, match="tau"):
        gw.RMSTRegression(tau=0)
    with pytest.raises(ValueError, match="method"):
        gw.RMSTRegression(tau=350, method="aipw")
    with pytest.raises(ValueError, match="link"):
        gw.RMSTRegression(tau=350, link="logit")
    with pytest.raises(ValueError, match="estimand"):
        gw.RMSTRegression(tau=350, estimand="rmrl")
    with pytest.raises(ValueError, match="conf_level"):
        gw.RMSTRegression(tau=350, conf_level=1.5)
    with pytest.raises(ValueError, match="no later than the largest time"):
        gw.RMSTRegression(tau=5000).fit(formula, data=data)
    with pytest.raises(ValueError, match="every censoring stratum"):
        gw.RMSTRegression(tau=1000).fit(formula, data=data, censoring_strata="trt")
    with pytest.raises(ValueError, match="only used with method='ipcw'"):
        gw.RMSTRegression(tau=350, method="pseudo").fit(formula, data=data, censoring_strata="trt")
    with pytest.raises(RuntimeError, match="fit"):
        gw.RMSTRegression(tau=350).predict()
    interval = gw.Surv(time=[1.0, 2.0], time2=[2.0, 3.0], type="interval2")
    with pytest.raises(NotImplementedError, match="right-censored"):
        gw.RMSTRegression(tau=2.0).fit(interval)
