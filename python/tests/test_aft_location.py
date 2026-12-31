"""Tests for the AFT location-scale distributions, which model the time itself rather than its
log: dist="extreme", "logistic", and "gaussian".

The R-parity tests replay `fixtures/r/aft_location.json`, written by
`scripts/generate_aft_location_fixture.R`. Its weighted case has the weights 1, 2, and 3, so it's
replayed here by repeating each row that many times.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy.integrate import trapezoid
from scipy.stats import norm

import greenwood as gw
from greenwood import AFT, Surv
from greenwood._parametric import _location_rmst, _location_tail
from tests._r_parity import _to_float_array, assert_allclose_to_r, load_fixture

_LOCATION = ["extreme", "logistic", "gaussian"]
_TWINS = {"extreme": "weibull", "logistic": "loglogistic", "gaussian": "lognormal"}


@pytest.fixture(scope="module")
def fixture() -> dict[str, Any]:
    return load_fixture("aft_location")


def _case(fixture: dict[str, Any], case: str) -> tuple[Surv, Any]:
    """The response and covariates of one of the fixture's cases."""
    data = fixture["data"]
    x = np.column_stack([np.asarray(data["age"], float), np.asarray(data["sex"], float)])
    time = np.asarray(data["time"], float)
    dead = np.asarray(data["status"], float) == 2
    if case == "right":
        return Surv(time, event=dead), x
    if case == "shifted":
        rows = np.repeat(np.arange(time.shape[0]), np.asarray(data["weights"], int))
        return Surv(time[rows] - 200.0, event=dead[rows]), x[rows]
    lower = _to_float_array(data["interval_lower"])
    upper = _to_float_array(data["interval_upper"])
    return Surv(lower, time2=upper, type="interval2"), x


def _fits(fixture: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    return [(f"{fit['case']}-{fit['dist']}", fit) for fit in fixture["fits"]]


_IDS = [f"{case}-{dist}" for case in ("right", "shifted", "interval") for dist in _LOCATION]


def _expected(fixture: dict[str, Any], name: str) -> dict[str, Any]:
    return dict(_fits(fixture))[name]


# -- R parity -------------------------------------------------------------------------------------


@pytest.mark.rparity
@pytest.mark.parametrize("name", _IDS)
def test_fit_matches_r(fixture: dict[str, Any], name: str) -> None:
    want = _expected(fixture, name)
    surv, x = _case(fixture, want["case"])
    fit = AFT(dist=want["dist"]).fit(surv, x)
    rtol = 1e-7
    assert_allclose_to_r(fit.coef_, want["coef"], rtol=rtol, what=f"{name} coef")
    assert_allclose_to_r(fit.std_error_, want["coef_se"], rtol=rtol, what=f"{name} se")
    assert_allclose_to_r(fit.scale_, want["scale"], rtol=rtol, what=f"{name} scale")
    assert_allclose_to_r(fit.log_scale_se_, want["log_scale_se"], rtol=rtol, what=f"{name} lse")
    vcov = np.asarray(want["vcov"], float)
    np.testing.assert_allclose(fit.vcov_, vcov, rtol=rtol, atol=1e-9 * np.abs(vcov).max())
    assert_allclose_to_r(fit.loglik_, want["loglik"], what=f"{name} loglik")
    null = AFT(dist=want["dist"]).fit(surv, np.empty((surv.n, 0)))
    assert_allclose_to_r(null.loglik_, want["null_loglik"], what=f"{name} null loglik")
    if want["case"] != "shifted":
        assert fit.n_ == want["n"]


@pytest.mark.rparity
@pytest.mark.parametrize("name", _IDS)
def test_predictions_match_r(fixture: dict[str, Any], name: str) -> None:
    want = _expected(fixture, name)
    surv, x = _case(fixture, want["case"])
    fit = AFT(dist=want["dist"]).fit(surv, x)
    newdata = np.column_stack([fixture["pred_newdata"]["age"], fixture["pred_newdata"]["sex"]])
    z = float(norm.ppf(0.975))
    rtol = 1e-7

    quantile = fit.predict_quantile(newdata, p=fixture["pred_p"], ci=True, format="pandas")
    q_want = np.asarray(want["pred_quantile"], float)
    se_want = np.asarray(want["pred_quantile_se"], float)
    for i in range(3):
        estimate = quantile[f"subject_{i + 1}"].to_numpy()
        np.testing.assert_allclose(estimate, q_want[i], rtol=rtol)
        # The limits are plain Wald ones on the time scale itself.
        half = (quantile[f"subject_{i + 1}_upper"].to_numpy() - estimate) / z
        np.testing.assert_allclose(half, se_want[i], rtol=1e-6)

    survival = fit.predict(
        newdata,
        type="survival",
        times=fixture["pred_times"],
        ci=True,
        conf_type="plain",
        format="pandas",
    )
    s_want = np.asarray(want["pred_survival"], float)
    s_se_want = np.asarray(want["pred_survival_se"], float)
    for i in range(3):
        estimate = survival[f"subject_{i + 1}"].to_numpy()
        np.testing.assert_allclose(estimate, s_want[i], rtol=rtol, atol=1e-12)
        half = (survival[f"subject_{i + 1}_upper"].to_numpy() - estimate) / z
        np.testing.assert_allclose(half, s_se_want[i], rtol=1e-5, atol=1e-10)

    np.testing.assert_allclose(fit.predict(newdata, type="mean"), want["mean"], rtol=rtol)
    tau = float(fixture["tau"])
    rmst = fit.predict(newdata, type="rmst", tau=tau)
    np.testing.assert_allclose(rmst, want["rmst"], rtol=1e-8)
    frame = fit.predict_expectation(newdata, tau=tau, ci=True, format="pandas")
    for i in range(3):
        upper = float(frame[f"subject_{i + 1}_upper"].iloc[0])
        se = np.log(upper / rmst[i]) * rmst[i] / z
        np.testing.assert_allclose(se, want["rmst_se"][i], rtol=1e-5)


@pytest.mark.rparity
@pytest.mark.parametrize("name", [i for i in _IDS if not i.startswith("shifted")])
def test_residuals_match_r(fixture: dict[str, Any], name: str) -> None:
    want = _expected(fixture, name)
    surv, x = _case(fixture, want["case"])
    fit = AFT(dist=want["dist"]).fit(surv, x)
    assert_allclose_to_r(
        fit.residuals(type="response"),
        want["response_corrected"],
        rtol=1e-7,
        atol=1e-6,
        what=f"{name} response",
    )
    assert_allclose_to_r(
        fit.residuals(type="deviance"),
        want["deviance_corrected"],
        rtol=1e-7,
        atol=1e-7,
        what=f"{name} deviance",
    )
    dfbeta = fit.residuals(type="dfbeta", format="pandas").to_numpy()
    np.testing.assert_allclose(
        dfbeta, np.asarray(want["dfbeta_corrected"], float)[:, :3], rtol=1e-6, atol=1e-8
    )


# -- the time scale -------------------------------------------------------------------------------


@pytest.mark.parametrize("dist", _LOCATION)
def test_a_shift_in_time_moves_only_the_intercept(dist: str) -> None:
    lung = gw.load_dataset("lung", backend="pandas")
    time = lung["time"].to_numpy(dtype=float)
    dead = (lung["status"] == 2).to_numpy()
    x = lung[["age"]].to_numpy(dtype=float)
    base = AFT(dist=dist).fit(Surv(time, event=dead), x)
    shifted = AFT(dist=dist).fit(Surv(time - 500.0, event=dead), x)
    np.testing.assert_allclose(shifted.coef_[0], base.coef_[0] - 500.0, rtol=1e-8)
    np.testing.assert_allclose(shifted.coef_[1:], base.coef_[1:], rtol=1e-7, atol=1e-10)
    np.testing.assert_allclose(shifted.scale_, base.scale_, rtol=1e-8)
    np.testing.assert_allclose(shifted.loglik_, base.loglik_, rtol=1e-10)
    np.testing.assert_allclose(
        shifted.predict(x[:3], type="mean"), base.predict(x[:3], type="mean") - 500.0, rtol=1e-8
    )


@pytest.mark.parametrize("dist", _LOCATION)
def test_the_log_of_the_time_gives_the_log_time_model(dist: str) -> None:
    lung = gw.load_dataset("lung", backend="pandas")
    time = lung["time"].to_numpy(dtype=float)
    dead = (lung["status"] == 2).to_numpy()
    x = lung[["age", "sex"]].to_numpy(dtype=float)
    twin = AFT(dist=_TWINS[dist]).fit(Surv(time, event=dead), x)
    location = AFT(dist=dist).fit(Surv(np.log(time), event=dead), x)
    np.testing.assert_allclose(location.coef_, twin.coef_, rtol=1e-8)
    np.testing.assert_allclose(location.scale_, twin.scale_, rtol=1e-8)
    # The two log-likelihoods differ by the Jacobian of the log at the event times.
    np.testing.assert_allclose(location.loglik_, twin.loglik_ + np.log(time[dead]).sum())
    np.testing.assert_allclose(
        location.residuals(type="martingale"), twin.residuals(type="martingale"), atol=1e-8
    )


@pytest.mark.parametrize("dist", _LOCATION)
def test_split_rows_condition_on_their_start(dist: str) -> None:
    """Splitting each row at a time it passed leaves the likelihood as it was, once every row
    conditions on its start."""
    rng = np.random.default_rng(3)
    n = 120
    x = rng.normal(size=(n, 1))
    time = 2.0 * x[:, 0] + rng.normal(size=n)
    event = rng.random(n) < 0.7
    start = np.full(n, -1e3)
    whole = AFT(dist=dist).fit(Surv(start, time2=time, event=event), x)
    cut = time - 0.5
    starts = np.concatenate([start, cut])
    stops = np.concatenate([cut, time])
    events = np.concatenate([np.zeros(n, bool), event])
    split = AFT(dist=dist).fit(Surv(starts, time2=stops, event=events), np.vstack([x, x]))
    np.testing.assert_allclose(split.coef_, whole.coef_, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(split.loglik_, whole.loglik_, rtol=1e-10)
    # A start far below the data conditions on almost nothing.
    plain = AFT(dist=dist).fit(Surv(time, event=event), x)
    np.testing.assert_allclose(whole.coef_, plain.coef_, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("dist", _LOCATION)
def test_conditional_means(dist: str) -> None:
    lung = gw.load_dataset("lung", backend="pandas")
    fit = AFT(dist=dist).fit("Surv(time, status) ~ age", data=lung)
    newdata = lung.iloc[:2]
    after = 200.0
    remaining = fit.predict(newdata, type="mean_remaining", conditional_after=after)
    mean = fit.predict(newdata, type="mean", conditional_after=after)
    np.testing.assert_allclose(mean, after + remaining)
    # E[T - c | T > c] is the area under S(t) / S(c) past c.
    grid = np.linspace(after, after + 40.0 * fit.scale_, 40001)
    curves = fit.predict(
        newdata, type="survival", times=grid, conditional_after=after, format="pandas"
    )
    for i in range(2):
        area = trapezoid(curves[f"subject_{i + 1}"].to_numpy(), grid)
        np.testing.assert_allclose(remaining[i], area, rtol=1e-6)
    # Conditioning far below the data leaves the plain mean.
    np.testing.assert_allclose(
        fit.predict(newdata, type="mean", conditional_after=-1e5),
        fit.predict(newdata, type="mean"),
        rtol=1e-8,
    )


@pytest.mark.parametrize("error", ["weibull", "loglogistic", "lognormal"])
def test_location_tail_is_the_area_under_the_error_survival(error: str) -> None:
    from scipy.integrate import quad

    from greenwood._parametric import _log_density_survival

    def survival(w: float) -> float:
        return float(np.exp(_log_density_survival(error, np.array([w]))[1][0]))

    for a in (-40.0, -3.0, 0.0, 1.5):
        with np.errstate(over="ignore"):
            area = quad(survival, a, np.inf, limit=200)[0]
        np.testing.assert_allclose(_location_tail(error, np.array([a]))[0], area, rtol=1e-8)
    rmst = _location_rmst(error, np.array([1.0]), 2.0, 5.0)[0]
    area = 2.0 * quad(survival, -0.5, 2.0)[0]
    np.testing.assert_allclose(rmst, area, rtol=1e-9)


def test_simulation_and_quantiles_share_the_scale() -> None:
    lung = gw.load_dataset("lung", backend="pandas")
    lung["days"] = lung["time"] - 300.0
    fit = AFT(dist="gaussian").fit("Surv(days, status) ~ age", data=lung)
    median = fit.predict_median(lung.iloc[:1], format="pandas")["subject_1"].iloc[0]
    np.testing.assert_allclose(median, fit.predict(lung.iloc[:1], type="lp")[0])
    sim = fit.simulate(lung.iloc[:1], n_sim=4000, seed=1, format="pandas")
    assert (sim["time"] < 0).any()
    np.testing.assert_allclose(np.median(sim["time"]), median, atol=0.1 * fit.scale_)


# -- validation and output ------------------------------------------------------------------------


@pytest.mark.parametrize("dist", _LOCATION)
def test_threshold_is_rejected(dist: str) -> None:
    with pytest.raises(ValueError, match="threshold=True is not supported"):
        AFT(dist=dist, threshold=True)


def test_negative_and_zero_times_are_kept() -> None:
    lung = gw.load_dataset("lung", backend="pandas")
    time = lung["time"].to_numpy(dtype=float) - 300.0
    time[0] = 0.0
    dead = (lung["status"] == 2).to_numpy()
    fit = AFT(dist="logistic").fit(Surv(time, event=dead), lung[["age"]].to_numpy(dtype=float))
    assert fit.n_ == len(time)
    # The log-time models still drop the times that aren't positive.
    twin = AFT(dist="loglogistic").fit(Surv(time, event=dead), lung[["age"]].to_numpy(dtype=float))
    assert twin.n_ == int((time > 0).sum())


def test_an_interval_below_zero_stays_an_interval() -> None:
    lower = np.array([-5.0, -2.0, 0.0, 1.0, 3.0, -1.0, 2.0, 4.0])
    upper = np.array([-1.0, 1.0, 2.0, 4.0, 5.0, 0.5, 6.0, np.nan])
    fit = AFT(dist="gaussian").fit(Surv(lower, time2=upper, type="interval2"), np.empty((8, 0)))
    assert np.all(fit._response.code[:7] == 3)
    assert fit._response.code[7] == 0


def test_repr_tidy_and_glance() -> None:
    lung = gw.load_dataset("lung", backend="pandas")
    fit = AFT(dist="extreme").fit("Surv(time, status) ~ age + sex", data=lung)
    assert "dist='extreme'" in repr(fit)
    tidy = gw.tidy(fit, format="pandas")
    assert list(tidy["term"]) == ["(Intercept)", "age", "sex"]
    np.testing.assert_allclose(tidy["estimate"], fit.coef_)
    glance = gw.glance(fit, format="pandas")
    assert glance["dist"].iloc[0] == "extreme"
    np.testing.assert_allclose(glance["aic"].iloc[0], -2.0 * fit.loglik_ + 8.0)
    assert "dist='extreme'" in repr(AFT(dist="extreme"))
