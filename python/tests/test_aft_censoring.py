"""Unit tests for AFT and Parametric fits to left- and interval-censored responses."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize_scalar

import greenwood as gw
from greenwood import AFT, Parametric, Surv
from greenwood._parametric import _aft_terms, _censored_times, _Response, _row_pieces

_DISTS = ["weibull", "exponential", "lognormal", "loglogistic", "gengamma"]


@pytest.fixture(scope="module")
def lung() -> pd.DataFrame:
    return gw.load_dataset("lung", backend="pandas")


def _interval_response(df: pd.DataFrame) -> tuple[Any, Any, Any]:
    """Visits every 90 days, as in `scripts/generate_aft_censoring_fixtures.R`.

    A death lies between the visits on either side of it, except that every fourth row keeps its
    exact time and a death before the first visit is left-censored there. Censored rows stay
    right-censored.
    """
    time = df["time"].to_numpy(dtype=float)
    dead = (df["status"] == 2).to_numpy()
    lo = np.floor((time - 1.0) / 90.0) * 90.0
    hi = lo + 90.0
    row = np.arange(1, len(time) + 1)
    code = np.where(~dead, 0, np.where(row % 4 == 0, 1, np.where(lo == 0, 2, 3)))
    time1 = np.where(code == 3, lo, np.where(code == 2, hi, time))
    time2 = np.where(code == 3, hi, np.nan)
    return time1, time2, code


@pytest.fixture(scope="module")
def interval_surv(lung: pd.DataFrame) -> Surv:
    time1, time2, code = _interval_response(lung)
    return Surv(time1, time2=time2, event=code, type="interval")


@pytest.fixture(scope="module")
def left_surv(lung: pd.DataFrame) -> Surv:
    time = lung["time"].to_numpy(dtype=float)
    return Surv(np.maximum(time, 150.0), event=(time > 150).astype(int), type="left")


# -- the likelihood pieces --------------------------------------------------------------------


@pytest.mark.parametrize("q", [0.7, -0.5])
@pytest.mark.parametrize("dist", _DISTS)
def test_row_pieces_derivatives_match_differences(dist: str, q: float) -> None:
    z1 = np.repeat(np.array([-2.5, -0.8, 0.0, 0.6, 1.4]), 4)
    z2 = z1 + 0.9
    code = np.tile(np.array([0.0, 1.0, 2.0, 3.0]), 5)
    Q = q if dist == "gengamma" else 0.0
    h = 1e-5
    g, g1, g2, g11, g12, g22 = _row_pieces(dist, z1, z2, code, Q=Q)
    assert np.all(np.isfinite(g))

    def at(d1: float, d2: float) -> tuple[Any, ...]:
        return _row_pieces(dist, z1 + d1, z2 + d2, code, Q=Q)

    tol = {"rtol": 1e-6, "atol": 1e-7}
    np.testing.assert_allclose(g1, (at(h, 0)[0] - at(-h, 0)[0]) / (2 * h), **tol)
    np.testing.assert_allclose(g2, (at(0, h)[0] - at(0, -h)[0]) / (2 * h), **tol)
    np.testing.assert_allclose(g11, (at(h, 0)[1] - at(-h, 0)[1]) / (2 * h), **tol)
    np.testing.assert_allclose(g12, (at(0, h)[1] - at(0, -h)[1]) / (2 * h), **tol)
    np.testing.assert_allclose(g22, (at(0, h)[2] - at(0, -h)[2]) / (2 * h), **tol)
    # Only interval-censored rows depend on the upper bound.
    assert np.all(g2[code != 3] == 0.0)


@pytest.mark.parametrize("dist", _DISTS)
def test_aft_terms_derivatives_match_differences(
    lung: pd.DataFrame, interval_surv: Surv, dist: str
) -> None:
    time, time2, code = _censored_times(interval_surv, estimator="AFT")
    response = _Response(np.log(time), np.log(time2), code)
    x = np.column_stack([np.ones(len(lung)), lung["age"] / 10.0, lung["sex"]])
    theta = np.array([6.0, -0.1, 0.3] + ([] if dist == "exponential" else [-0.3]))
    Q = 0.6 if dist == "gengamma" else 0.0
    _, gradient, hessian = _aft_terms(theta, x, response, dist, Q=Q)
    h = 1e-6
    eye = np.eye(len(theta))
    num_gradient = np.array(
        [
            (
                _aft_terms(theta + h * e, x, response, dist, Q=Q)[0]
                - _aft_terms(theta - h * e, x, response, dist, Q=Q)[0]
            )
            / (2 * h)
            for e in eye
        ]
    )
    num_hessian = np.array(
        [
            (
                _aft_terms(theta + h * e, x, response, dist, Q=Q)[1]
                - _aft_terms(theta - h * e, x, response, dist, Q=Q)[1]
            )
            / (2 * h)
            for e in eye
        ]
    )
    np.testing.assert_allclose(gradient, num_gradient, rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(hessian, num_hessian, rtol=1e-6, atol=1e-4)


# -- reading the response ----------------------------------------------------------------------


def test_censored_times_codes() -> None:
    y = Surv(
        [1.0, 2.0, 3.0, np.nan, 4.0, 0.0, np.nan],
        time2=[2.0, np.inf, np.nan, 3.0, 4.0, 5.0, np.nan],
        type="interval2",
    )
    time, time2, code = _censored_times(y, estimator="AFT")
    # interval, right (twice), left, exact, an interval from 0 (left), and missing
    np.testing.assert_array_equal(code[:6], [3.0, 0.0, 0.0, 2.0, 1.0, 2.0])
    assert np.isnan(code[6])
    np.testing.assert_array_equal(time[:6], [1.0, 2.0, 3.0, 3.0, 4.0, 5.0])
    np.testing.assert_array_equal(time2[:6], [2.0, 2.0, 3.0, 3.0, 4.0, 5.0])


def test_multistate_not_supported() -> None:
    pl = pytest.importorskip("polars")
    states = ["censor", "a", "b"]
    y = Surv(time=[1, 2, 3], event=pl.Series(states, dtype=pl.Enum(states)))
    with pytest.raises(NotImplementedError, match="counting-process responses, not 'mright'"):
        _censored_times(y, estimator="AFT")


# -- fits that say the same thing in different ways --------------------------------------------


def _assert_same_fit(a: AFT, b: AFT) -> None:
    np.testing.assert_allclose(a.coef_, b.coef_, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(a.vcov_, b.vcov_, rtol=1e-8, atol=1e-12)
    assert a.scale_ == pytest.approx(b.scale_, rel=1e-10)
    assert a.loglik_ == pytest.approx(b.loglik_, rel=1e-12)
    assert a.n_ == b.n_
    assert a.n_event_ == b.n_event_


@pytest.mark.parametrize("dist", ["weibull", "lognormal"])
def test_open_intervals_match_right_and_left_censoring(lung: pd.DataFrame, dist: str) -> None:
    time = lung["time"].to_numpy(dtype=float)
    dead = (lung["status"] == 2).to_numpy()
    covariates = lung[["age", "sex"]]

    right = Surv(time, event=dead.astype(int))
    as_interval2 = Surv(time, time2=np.where(dead, time, np.inf), type="interval2")
    _assert_same_fit(AFT(dist).fit(right, covariates), AFT(dist).fit(as_interval2, covariates))

    left = Surv(time, event=dead.astype(int), type="left")
    # A missing lower bound and a lower bound of 0 both leave the interval open below.
    for lower in (np.nan, 0.0):
        open_below = Surv(np.where(dead, time, lower), time2=time, type="interval2")
        _assert_same_fit(AFT(dist).fit(left, covariates), AFT(dist).fit(open_below, covariates))


def test_zero_width_interval_is_exact(lung: pd.DataFrame, interval_surv: Surv) -> None:
    time1, time2, code = _interval_response(lung)
    exact = code == 1
    # The same exact rows, written as intervals whose bounds are equal.
    as_points = Surv(
        time1,
        time2=np.where(exact, time1, time2),
        event=np.where(exact, 3, code),
        type="interval",
    )
    covariates = lung[["age", "sex"]]
    _assert_same_fit(
        AFT("weibull").fit(interval_surv, covariates), AFT("weibull").fit(as_points, covariates)
    )


def test_formula_keeps_open_bounds(lung: pd.DataFrame, interval_surv: Surv) -> None:
    time1, time2, code = _interval_response(lung)
    frame = lung[["age", "sex"]].assign(time1=time1, time2=time2, code=code)
    from_formula = AFT("weibull").fit(
        "Surv(time1, time2, code, type='interval') ~ age + sex", data=frame
    )
    _assert_same_fit(from_formula, AFT("weibull").fit(interval_surv, lung[["age", "sex"]]))
    assert from_formula.n_dropped_ == 0

    upper = np.where(code == 0, np.nan, np.where(code == 3, time2, time1))
    lower = np.where(code == 2, np.nan, time1)
    frame2 = lung[["age", "sex"]].assign(lower=lower, upper=upper)
    from_interval2 = AFT("weibull").fit(
        "Surv(lower, upper, type='interval2') ~ age + sex", data=frame2
    )
    _assert_same_fit(from_interval2, from_formula)


def test_n_event_counts_every_uncensored_row(interval_surv: Surv, left_surv: Surv) -> None:
    lung = gw.load_dataset("lung", backend="pandas")
    for y in (interval_surv, left_surv):
        code = _censored_times(y, estimator="AFT")[2]
        model = AFT("weibull").fit(y, lung[["age", "sex"]])
        assert model.n_event_ == int(np.sum(code != 0))
        assert Parametric("weibull").fit(y).n_event_ == model.n_event_
    assert AFT("weibull").fit(left_surv, lung[["age"]]).n_event_ == len(lung)


# -- residuals -----------------------------------------------------------------------------------


@pytest.mark.parametrize("dist", _DISTS)
def test_cox_snell_and_martingale_need_right_censoring(
    lung: pd.DataFrame, interval_surv: Surv, dist: str
) -> None:
    model = AFT(dist).fit(interval_surv, lung[["age", "sex"]])
    for kind in ("cox_snell", "martingale"):
        with pytest.raises(ValueError, match="right-censored response"):
            model.residuals(kind)


@pytest.mark.parametrize("dist", _DISTS)
def test_saturated_fit_is_the_best_location(
    lung: pd.DataFrame, interval_surv: Surv, dist: str
) -> None:
    """Each interval row's saturated log-likelihood is its largest over its own location."""
    model = AFT(dist).fit(interval_surv, lung[["age", "sex"]])
    best, center = model._saturated()
    response = model._response
    rows = np.flatnonzero(response.code == 3)[:12]
    sigma = model.scale_
    interval = np.array([3.0])
    for i in rows:
        y = np.array([response.log_t[i], response.log_t2[i]])

        def row(eta: float, _y: Any = y) -> float:
            z = (_y - eta) / sigma
            return -float(_row_pieces(dist, z[:1], z[1:], interval, Q=model._q)[0][0])

        found = minimize_scalar(
            row,
            bounds=(y[0] - 5 * sigma, y[1] + 5 * sigma),
            method="bounded",
            options={"xatol": 1e-10},
        )
        assert best[i] == pytest.approx(-found.fun, abs=1e-9)
        assert center[i] == pytest.approx(found.x, abs=1e-5)


@pytest.mark.parametrize("dist", _DISTS)
@pytest.mark.parametrize("kind", ["interval", "left"])
def test_score_residuals_sum_to_zero_at_the_mle(
    lung: pd.DataFrame, interval_surv: Surv, left_surv: Surv, dist: str, kind: str
) -> None:
    y = interval_surv if kind == "interval" else left_surv
    model = AFT(dist).fit(y, lung[["age", "sex"]])
    score = model._score_residuals()
    assert score.shape == (model.n_, model.vcov_.shape[0])
    np.testing.assert_allclose(score.sum(axis=0), 0.0, atol=1e-5)
    dfbeta = model.residuals("dfbeta", format="pandas").to_numpy()
    np.testing.assert_allclose(dfbeta, (score @ model.vcov_)[:, : len(model.coef_)])


def test_deviance_is_signed_by_the_better_location(lung: pd.DataFrame, interval_surv: Surv) -> None:
    model = AFT("weibull").fit(interval_surv, lung[["age", "sex"]])
    deviance = model.residuals("deviance")
    response = model.residuals("response")
    assert np.all(np.isfinite(deviance))
    # An exact or interval-censored row's residual is positive when its saturated time is above
    # its fitted one. A right-censored row's is always positive, and a left-censored row's negative.
    code = model._response.code
    checked = (np.abs(deviance) > 1e-6) & ((code == 1) | (code == 3))
    assert np.all(np.sign(deviance[checked]) == np.sign(response[checked]))
    assert np.all(deviance[code == 0] >= 0.0)
    assert np.all(deviance[code == 2] <= 0.0)


# -- threshold, MPS, and Parametric --------------------------------------------------------------


@pytest.mark.parametrize("method", ["mle", "mps"])
def test_threshold_fit_with_intervals(lung: pd.DataFrame, interval_surv: Surv, method: str) -> None:
    with pytest.warns(UserWarning) if method == "mle" else _no_warning():
        model = AFT("weibull", threshold=True, method=method)
    model.fit(interval_surv, lung[["age", "sex"]])
    time = _censored_times(interval_surv, estimator="AFT")[0]
    assert 0.0 <= model.threshold_ < float(np.nanmin(time))
    assert np.isfinite(model.loglik_)
    dfbeta = model.residuals("dfbeta", format="pandas")
    assert dfbeta.shape == (model.n_, 3)
    assert np.all(np.isfinite(dfbeta.to_numpy()))


def _no_warning() -> Any:
    import contextlib

    return contextlib.nullcontext()


@pytest.mark.parametrize("dist", ["weibull", "exponential", "lognormal", "loglogistic"])
def test_parametric_matches_intercept_only_aft(interval_surv: Surv, dist: str) -> None:
    fit = Parametric(dist).fit(interval_surv)
    aft = AFT(dist).fit(interval_surv, np.zeros((interval_surv.n, 0)))
    assert fit._mu == pytest.approx(aft.coef_[0], rel=1e-10)
    assert fit.loglik_ == pytest.approx(aft.loglik_, rel=1e-12)
    np.testing.assert_allclose(fit._vcov_raw, aft.vcov_, rtol=1e-8)


def test_parametric_compare_distributions_with_intervals(interval_surv: Surv) -> None:
    table = gw.compare_distributions(interval_surv, format="pandas")
    assert set(table["dist"]) == {"weibull", "exponential", "lognormal", "loglogistic"}
    for dist, aic in zip(table["dist"], table["aic"], strict=True):
        assert aic == pytest.approx(Parametric(dist).fit(interval_surv).aic_)
