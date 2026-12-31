"""Tests for `simulate()` on fitted models.

The `rparity` test replays `fixtures/r/simulate_inverse.json`, which fixes the uniform draws and
records the times they give: survreg()'s quantiles for the AFT models and the first crossing of
survfit()'s curves for the Cox models.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import polars as pl
import pytest

import greenwood as gw

from ._r_parity import assert_allclose_to_r, load_fixture

NEWDATA = pd.DataFrame({"age": [50.0, 62.0, 75.0], "sex": [1.0, 2.0, 1.0]})


@pytest.fixture(scope="module")
def lung() -> pd.DataFrame:
    return gw.load_dataset("lung", backend="pandas")


@pytest.fixture(scope="module")
def aft(lung: pd.DataFrame) -> gw.AFT:
    return gw.AFT(dist="weibull").fit("Surv(time, status) ~ age + sex", data=lung)


def _tol(dist: str) -> dict[str, float]:
    # The log-normal likelihood is flat enough at its maximum that survreg() and AFT stop at
    # estimates about 1e-9 apart, which moves the quantiles by about 1e-8.
    return {"rtol": 1e-7, "atol": 0.0} if dist == "lognormal" else {}


def _flat(rows: list[list[float]]) -> npt.NDArray[np.float64]:
    return np.asarray(rows, dtype=float).ravel()


@pytest.mark.rparity
def test_inverse_transform_matches_r(lung: pd.DataFrame) -> None:
    fixture = load_fixture("simulate_inverse")
    p = np.asarray(fixture["p"], dtype=float)
    for case in fixture["aft"]:
        fit = gw.AFT(dist=case["dist"]).fit("Surv(time, status) ~ age + sex", data=lung)
        time = fit._inverse_times(fit._design(NEWDATA), p)
        assert_allclose_to_r(
            time.ravel(), _flat(case["time"]), what=f"aft {case['dist']}", **_tol(case["dist"])
        )
    death = gw.Outcome.surv(time="time", event="status")
    for case in fixture["parametric"]:
        one = gw.Parametric(dist=case["dist"]).fit(death, data=lung)
        assert_allclose_to_r(
            one.quantile(p).ravel(),
            _flat(case["time"]),
            what=f"parametric {case['dist']}",
            **_tol(case["dist"]),
        )
    formulas = {
        "plain": "Surv(time, status) ~ age + sex",
        "strata": "Surv(time, status) ~ age + strata(sex)",
    }
    for case in fixture["cox"]:
        cox = gw.CoxPH().fit(formulas[case["name"]], data=lung)
        strata = NEWDATA["sex"].astype(int) if case["name"] == "strata" else None
        risk, labels = cox._simulation_subjects(NEWDATA, strata)
        time, status = cox._inverse_times(risk, labels, p)
        assert_allclose_to_r(time.ravel(), _flat(case["time"]), what=f"cox {case['name']} time")
        np.testing.assert_array_equal(status, np.asarray(case["status"], dtype=float))


def _quantiles(model: Any, row: pd.DataFrame, p: npt.NDArray[np.float64]) -> npt.NDArray[Any]:
    frame = model.predict_quantile(row, p=p, format="pandas")
    return frame["subject_1"].to_numpy()


def test_draws_are_quantiles_at_their_failure_probabilities(lung: pd.DataFrame) -> None:
    p = np.array([[0.1, 0.5, 0.9], [0.02, 0.98, 0.4]])
    formula = "Surv(time, status) ~ age + sex"
    for rp in (
        gw.RoystonParmar(df=3).fit(formula, data=lung),
        gw.RoystonParmar(df=2, scale="odds").fit(formula, data=lung),
    ):
        x = rp._design_spec.transform(NEWDATA)
        time = rp._inverse_times(x, p)
        for i in range(3):
            row = NEWDATA.iloc[[i]]
            np.testing.assert_allclose(time[:, i], _quantiles(rp, row, p[:, i]), rtol=1e-8)
            curve = rp.predict(row, type="survival", times=time[:, i], format="pandas")
            np.testing.assert_allclose(curve.iloc[:, 1], 1.0 - p[:, i], rtol=1e-8)

    # Far in the tails, the spline is extrapolated linearly in log time.
    rp = gw.RoystonParmar(df=3).fit(formula, data=lung)
    far = np.array([[1e-12], [1 - 1e-12]])
    tails = rp._inverse_times(rp._design_spec.transform(NEWDATA.iloc[[0]]), far)
    curve = rp.predict(NEWDATA.iloc[[0]], type="survival", times=tails[:, 0], format="pandas")
    np.testing.assert_allclose(curve.iloc[:, 1], 1.0 - far[:, 0], rtol=1e-8)

    gengamma = gw.AFT(dist="gengamma").fit(formula, data=lung)
    time = gengamma._inverse_times(gengamma._design(NEWDATA), p)
    for i in range(3):
        want = _quantiles(gengamma, NEWDATA.iloc[[i]], p[:, i])
        np.testing.assert_allclose(time[:, i], want, rtol=1e-10)

    cox = gw.CoxPH().fit(formula, data=lung)
    risk, labels = cox._simulation_subjects(NEWDATA, None)
    time, status = cox._inverse_times(risk, labels, p)
    for i in range(3):
        want = _quantiles(cox, NEWDATA.iloc[[i]], p[:, i])
        found = status[:, i] == 1
        np.testing.assert_array_equal(time[found, i], want[found])
        assert np.isnan(want[~found]).all()


def test_layout_and_censoring(aft: gw.AFT) -> None:
    limit = np.array([100.0, 200.0, 300.0])
    out = aft.simulate(NEWDATA, n_sim=4, censor_time=limit, seed=1, format="pandas")
    assert list(out.columns) == ["sim", "subject", "time", "status"]
    np.testing.assert_array_equal(out["sim"], np.repeat(np.arange(1, 5), 3))
    np.testing.assert_array_equal(out["subject"], np.tile(np.arange(1, 4), 4))
    assert out["status"].dtype == np.int64
    bound = np.tile(limit, 4)
    assert (out["time"] <= bound).all()
    np.testing.assert_array_equal(out["status"] == 0, out["time"] == bound)

    # Polars output has the same columns and types.
    frame = aft.simulate(NEWDATA, censor_time=150, seed=1, format="polars")
    assert isinstance(frame, pl.DataFrame)
    assert frame.schema == {
        "sim": pl.Int64,
        "subject": pl.Int64,
        "time": pl.Float64,
        "status": pl.Int64,
    }


def test_without_newdata_a_replicate_has_a_row_per_fitted_subject(
    lung: pd.DataFrame, aft: gw.AFT
) -> None:
    assert len(aft.simulate(seed=2, format="pandas")) == aft.n_
    cox = gw.CoxPH().fit("Surv(time, status) ~ age", data=lung)
    assert len(cox.simulate(n_sim=2, seed=2, format="pandas")) == 2 * 228
    rp = gw.RoystonParmar().fit("Surv(time, status) ~ age", data=lung)
    assert len(rp.simulate(seed=2, format="pandas")) == 228
    death = gw.Outcome.surv(time="time", event="status")
    one = gw.Parametric().fit(death, data=lung)
    assert len(one.simulate(seed=2, format="pandas")) == 228
    assert len(one.simulate(n=5, n_sim=3, seed=2, format="pandas")) == 15


def test_seed_repeats_the_draws(aft: gw.AFT) -> None:
    first = aft.simulate(NEWDATA, n_sim=3, seed=5, format="pandas")
    again = aft.simulate(NEWDATA, n_sim=3, seed=5, format="pandas")
    pd.testing.assert_frame_equal(first, again)
    other = aft.simulate(NEWDATA, n_sim=3, seed=6, format="pandas")
    assert not np.allclose(first["time"], other["time"])

    # The draws are the generator's uniforms, one row per replicate.
    u = np.random.default_rng(5).random((3, 3))
    want = aft._inverse_times(aft._design(NEWDATA), u)
    np.testing.assert_allclose(first["time"], want.ravel())


def test_simulated_data_recover_the_model(lung: pd.DataFrame, aft: gw.AFT) -> None:
    big = pd.concat([lung[["age", "sex"]]] * 20, ignore_index=True)
    sim = aft.simulate(big, censor_time=1000, seed=3, format="pandas")
    study = big.assign(time=sim["time"].to_numpy(), status=sim["status"].to_numpy())
    refit = gw.AFT(dist="weibull").fit("Surv(time, status) ~ age + sex", data=study)
    np.testing.assert_allclose(refit.coef_, aft.coef_, rtol=0.05)
    np.testing.assert_allclose(refit.scale_, aft.scale_, rtol=0.05)

    # A Cox model's draws follow its own survival curve.
    cox = gw.CoxPH().fit("Surv(time, status) ~ age + sex", data=lung)
    one = pd.DataFrame({"age": [60.0], "sex": [1.0]})
    draws = cox.simulate(one, n_sim=4000, seed=4, format="pandas")
    at = np.array([200.0, 400.0])
    curve = cox.predict(one, type="survival", times=at, format="pandas").iloc[:, 1].to_numpy()
    empirical = np.array([(draws["time"] > t).mean() for t in at])
    np.testing.assert_allclose(empirical, curve, atol=0.03)


def test_cox_curve_ending_above_the_draw_censors_at_its_last_time(lung: pd.DataFrame) -> None:
    cox = gw.CoxPH().fit("Surv(time, status) ~ age + strata(sex)", data=lung)
    out = cox.simulate(
        NEWDATA, strata=NEWDATA["sex"].astype(int), n_sim=200, seed=6, format="pandas"
    )
    censored = out[out["status"] == 0]
    assert len(censored) > 0
    sex = NEWDATA["sex"].to_numpy()[censored["subject"].to_numpy() - 1]
    np.testing.assert_array_equal(censored["time"], np.where(sex == 1, 1022.0, 965.0))
    with pytest.raises(ValueError, match="strata= is required"):
        cox.simulate(NEWDATA, seed=1)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"n_sim": 0}, "`n_sim`"),
        ({"n_sim": 1.5}, "`n_sim`"),
        ({"n_sim": True}, "`n_sim`"),
        ({"censor_time": [1.0, 2.0]}, "`censor_time`"),
        ({"censor_time": -1.0}, "`censor_time`"),
        ({"censor_time": float("nan")}, "`censor_time`"),
    ],
)
def test_bad_arguments_are_rejected(aft: gw.AFT, options: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        aft.simulate(NEWDATA, **options)


def test_bad_parametric_size(lung: pd.DataFrame) -> None:
    death = gw.Outcome.surv(time="time", event="status")
    one = gw.Parametric().fit(death, data=lung)
    with pytest.raises(ValueError, match="`n`"):
        one.simulate(n=0)
