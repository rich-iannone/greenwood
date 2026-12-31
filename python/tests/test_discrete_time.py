"""Tests for `DiscreteTime`, the discrete-time survival model.

The `rparity` test replays `fixtures/r/discrete_time_lung.json`: the lung times grouped into
quarters, expanded to person-period rows, and fit with a binomial `glm()` with one intercept per
quarter (logit and weighted cloglog links, and delayed entry).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest

import greenwood as gw

from ._r_parity import assert_allclose_to_r, load_fixture


def _quarters(fixture: dict[str, Any]) -> pd.DataFrame:
    """The lung data grouped into quarters, as the fixture generator builds it."""
    lung = gw.load_dataset("lung", backend="pandas")
    last = fixture["last_quarter"]
    q = np.ceil(lung["time"] / fixture["quarter_days"])
    lung["quarter"] = np.minimum(q, last)
    lung["dead"] = ((lung["status"] == 2) & (q <= last)).astype(int)
    lung["w"] = 1 + np.arange(1, len(lung) + 1) % 3
    lung["entry"] = np.minimum(np.where(lung["age"] > 65, 1, 0), lung["quarter"] - 1)
    return lung


@pytest.fixture(scope="module")
def lung_quarters() -> pd.DataFrame:
    return _quarters(load_fixture("discrete_time_lung"))


def _stack(frame: pd.DataFrame, n_subjects: int, suffix: str = "") -> Any:
    """Subject-major values from a wide prediction frame (subject 1's periods, then 2's)."""
    return np.concatenate([frame[f"subject_{i + 1}{suffix}"] for i in range(n_subjects)])


@pytest.mark.rparity
def test_discrete_time_matches_r_glm() -> None:
    fixture = load_fixture("discrete_time_lung")
    lung = _quarters(fixture)
    newdata = pd.DataFrame(fixture["newdata"])
    for case in fixture["cases"]:
        name = case["name"]
        rhs = " + ".join(case["covariates"])
        response = "Surv(entry, quarter, dead)" if case["delayed"] else "Surv(quarter, dead)"
        model = gw.DiscreteTime(link=case["link"]).fit(
            f"{response} ~ {rhs}",
            data=lung,
            weights="w" if case["weighted"] else None,
            tol=1e-12,
            max_iter=200,
        )
        assert model.n_ == case["n"]
        assert model.n_rows_ == case["n_rows"]
        assert_allclose_to_r(model.coef_, case["coef"], what=f"{name} coef")
        assert_allclose_to_r(model.std_error_, case["std_error"], what=f"{name} std_error")
        baseline = model.baseline_hazard(format="pandas")
        assert_allclose_to_r(baseline["intercept"], case["intercept"], what=f"{name} intercept")
        assert_allclose_to_r(
            baseline["std_error"], case["intercept_se"], what=f"{name} intercept_se"
        )
        assert_allclose_to_r(model.loglik_, case["loglik"], what=f"{name} loglik")
        assert_allclose_to_r(model.loglik_null_, case["loglik_null"], what=f"{name} loglik_null")
        n_new = newdata.shape[0]
        for type_ in ("hazard", "survival"):
            pred = model.predict(newdata[case["covariates"]], type=type_, ci=True, format="pandas")
            expected = case[type_]
            what = f"{name} {type_}"
            assert_allclose_to_r(_stack(pred, n_new), expected["estimate"], what=what)
            assert_allclose_to_r(
                _stack(pred, n_new, "_lower"), expected["conf_low"], what=f"{what} lower"
            )
            assert_allclose_to_r(
                _stack(pred, n_new, "_upper"), expected["conf_high"], what=f"{what} upper"
            )


@pytest.mark.parametrize("link", ["logit", "cloglog"])
def test_periods_only_model_is_kaplan_meier(link: str, lung_quarters: pd.DataFrame) -> None:
    model = gw.DiscreteTime(link=link).fit("Surv(quarter, dead) ~ 1", data=lung_quarters)
    km = gw.KaplanMeier().fit("Surv(quarter, dead)", data=lung_quarters).to_frame(format="pandas")
    survival = model.predict(lung_quarters[:1], format="pandas")
    np.testing.assert_allclose(survival["subject_1"], km["estimate"], rtol=1e-8)
    assert model.coef_.size == 0
    assert np.isnan(model.lr_p_value_)


@pytest.mark.parametrize("link", ["logit", "cloglog"])
def test_periods_only_hazard_is_weighted_events_over_risk(
    link: str, lung_quarters: pd.DataFrame
) -> None:
    lung = lung_quarters
    model = gw.DiscreteTime(link=link).fit("Surv(entry, quarter, dead) ~ 1", data=lung, weights="w")
    entry, stop = lung["entry"].to_numpy(), lung["quarter"].to_numpy()
    dead, w = lung["dead"].to_numpy(), lung["w"].to_numpy()
    expected = [
        np.sum(w * ((stop == j) & (dead == 1))) / np.sum(w * ((entry < j) & (stop >= j)))
        for j in range(1, 9)
    ]
    hazard = model.baseline_hazard(format="pandas")["hazard"]
    np.testing.assert_allclose(hazard, expected, rtol=1e-8)


def test_cloglog_recovers_the_hazard_ratio_of_grouped_proportional_hazards() -> None:
    rng = np.random.default_rng(7)
    n = 6000
    x = rng.binomial(1, 0.5, n).astype(float)
    # Weibull proportional hazards in continuous time, seen only in whole periods.
    t = (-np.log(rng.uniform(size=n)) / (0.05 * np.exp(0.7 * x))) ** (1 / 1.5)
    period = np.minimum(np.ceil(t), 10)
    event = (np.ceil(t) <= 10).astype(int)
    cloglog = gw.DiscreteTime(link="cloglog").fit(
        gw.Surv(time=period, event=event), covariates=x[:, None]
    )
    assert abs(cloglog.coef_[0] - 0.7) < 3 * cloglog.std_error_[0]
    logit = gw.DiscreteTime().fit(gw.Surv(time=period, event=event), covariates=x[:, None])
    assert logit.loglik_ < cloglog.loglik_


def test_predict_layout(lung_quarters: pd.DataFrame) -> None:
    model = gw.DiscreteTime().fit("Surv(quarter, dead) ~ age + sex", data=lung_quarters)
    newdata = pl.DataFrame({"age": [55, 70], "sex": [1, 2], "other": ["a", "b"]})
    pred = model.predict(newdata, times=[2, 4], ci=True, format="polars")
    assert isinstance(pred, pl.DataFrame)
    assert pred.columns == [
        "period",
        "subject_1",
        "subject_1_lower",
        "subject_1_upper",
        "subject_2",
        "subject_2_lower",
        "subject_2_upper",
    ]
    assert pred["period"].to_list() == [2, 4]
    hazard = model.predict(newdata, type="hazard", format="pandas")
    assert list(hazard.columns) == ["period", "subject_1", "subject_2"]
    assert hazard.shape[0] == 8
    survival = model.predict(newdata, format="pandas")
    np.testing.assert_allclose(
        survival["subject_1"], np.cumprod(1 - hazard["subject_1"]), rtol=1e-12
    )
    lp = model.predict(newdata, type="lp")
    np.testing.assert_allclose(lp, np.array([[55, 1], [70, 2]]) @ model.coef_)
    assert model.predict(type="lp").shape == (model.n_,)


def test_baseline_hazard_and_summaries(lung_quarters: pd.DataFrame) -> None:
    model = gw.DiscreteTime(link="cloglog").fit(
        "Surv(quarter, dead) ~ age + sex + ph.ecog", data=lung_quarters
    )
    assert model.n_ == 227
    assert model.n_dropped_ == 1
    assert model.df_ == 11
    baseline = model.baseline_hazard(format="polars")
    assert baseline.columns == [
        "period",
        "intercept",
        "std_error",
        "hazard",
        "conf_low",
        "conf_high",
    ]
    assert baseline["period"].to_list() == list(range(1, 9))
    tidy = gw.tidy(model, format="pandas")
    assert tidy["term"].tolist() == ["age", "sex", "ph.ecog"]
    pd.testing.assert_frame_equal(tidy, model.to_frame(format="pandas"))
    glance = gw.glance(model, format="pandas")
    assert list(glance.columns) == [
        "link",
        "n_periods",
        "n",
        "nevent",
        "loglik",
        "aic",
        "bic",
        "df",
        "lr_statistic",
    ]
    assert glance["n_periods"].iloc[0] == 8
    assert glance["aic"].iloc[0] == pytest.approx(-2 * model.loglik_ + 22)
    assert glance["bic"].iloc[0] == pytest.approx(-2 * model.loglik_ + np.log(227) * 11)


def test_repr(lung_quarters: pd.DataFrame) -> None:
    assert repr(gw.DiscreteTime()) == "DiscreteTime(link='logit', conf_level=0.95) <unfitted>"
    logit = gw.DiscreteTime().fit("Surv(quarter, dead) ~ age + ph.ecog", data=lung_quarters)
    text = repr(logit)
    assert text.startswith("DiscreteTime (logit link, 8 periods)")
    assert "odds_ratio" in text
    assert "1 observation deleted due to missingness" in text
    assert "Likelihood ratio test" in text
    cloglog = gw.DiscreteTime(link="cloglog").fit("Surv(quarter, dead) ~ age", data=lung_quarters)
    assert "hazard_ratio" in repr(cloglog)
    null = gw.DiscreteTime().fit("Surv(quarter, dead) ~ 1", data=lung_quarters)
    assert "Likelihood ratio test" not in repr(null)


def test_periods_without_events_warn() -> None:
    surv = gw.Surv(time=[1, 2, 2, 3, 3, 3], event=[1, 0, 0, 1, 1, 0])
    with pytest.warns(UserWarning, match="Period 2 has no events"):
        model = gw.DiscreteTime().fit(surv)
    assert model.baseline_hazard(format="pandas")["hazard"].iloc[1] < 1e-6


def test_periods_where_everyone_fails_warn() -> None:
    surv = gw.Surv(time=[1, 1, 2, 2, 3], event=[1, 0, 1, 0, 1])
    with pytest.warns(UserWarning, match="Everyone at risk in period 3"):
        gw.DiscreteTime().fit(surv)


@pytest.mark.parametrize(
    ("time", "match"),
    [
        ([1.5, 2, 3], "whole periods of 1 or more"),
        ([0, 2, 3], "whole periods of 1 or more"),
    ],
)
def test_times_must_be_whole_periods(time: list[float], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        gw.DiscreteTime().fit(gw.Surv(time=time, event=[1, 1, 1]))


def test_entry_must_be_below_exit() -> None:
    surv = gw.Surv(time=[0.5, 1, 1], time2=[2, 3, 2], event=[1, 1, 0])
    with pytest.raises(ValueError, match="entry times"):
        gw.DiscreteTime().fit(surv)


def test_no_one_at_risk_is_an_error() -> None:
    surv = gw.Surv(time=[2, 2, 3], time2=[3, 4, 4], event=[1, 1, 0])
    with pytest.raises(ValueError, match="No one is at risk in period 1"):
        gw.DiscreteTime().fit(surv)


def test_interval_censored_data_are_rejected() -> None:
    surv = gw.Surv(time=[1, 2], time2=[2, 3], type="interval2")
    with pytest.raises(NotImplementedError, match="right-censored or counting-process"):
        gw.DiscreteTime().fit(surv)


def test_bad_weights_are_rejected() -> None:
    surv = gw.Surv(time=[1, 2, 3], event=[1, 1, 0])
    with pytest.raises(ValueError, match="must be finite and strictly positive"):
        gw.DiscreteTime().fit(surv, weights=np.array([1.0, 0.0, 1.0]))


def test_needs_an_event() -> None:
    with pytest.raises(ValueError, match="at least one event"):
        gw.DiscreteTime().fit(gw.Surv(time=[1, 2, 3], event=[0, 0, 0]))


def test_constructor_and_predict_arguments_are_checked(lung_quarters: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="link must be"):
        gw.DiscreteTime(link="probit")
    with pytest.raises(ValueError, match="conf_level"):
        gw.DiscreteTime(conf_level=1.0)
    with pytest.raises(RuntimeError, match="not fitted"):
        gw.DiscreteTime().predict()
    model = gw.DiscreteTime().fit("Surv(quarter, dead) ~ age", data=lung_quarters)
    with pytest.raises(ValueError, match="type must be"):
        model.predict(type="density")
    with pytest.raises(ValueError, match="times must be whole periods from 1 to 8"):
        model.predict(times=[9])
    with pytest.raises(ValueError, match="times must be whole periods"):
        model.predict(times=[1.5])
