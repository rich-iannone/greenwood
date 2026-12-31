"""Unit tests for AFT and Parametric fits to counting-process responses with delayed entry."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import greenwood as gw
from greenwood import AFT, Parametric, Surv
from greenwood._parametric import _aft_loglik, _aft_terms, _log_entry, _Response

_DISTS = ["weibull", "exponential", "lognormal", "loglogistic", "gengamma"]


@pytest.fixture(scope="module")
def late() -> pd.DataFrame:
    """The lung data with an entry time for four rows in five, as in the R fixture."""
    df = gw.load_dataset("lung", backend="pandas")
    row = np.arange(1, len(df) + 1)
    df = df.assign(
        entry=np.floor(df["time"].to_numpy(dtype=float) * (row % 5) / 10.0),
        event=(df["status"] == 2).astype(int),
    )
    return df


@pytest.fixture(scope="module")
def split(late: pd.DataFrame) -> pd.DataFrame:
    """Each subject's follow-up split into (0, s] and (s, t] rows at half its time."""
    cut = np.floor(late["time"].to_numpy(dtype=float) / 2.0)
    first = late.assign(start=0.0, stop=cut, status2=0, id=np.arange(len(late)))
    second = late.assign(
        start=cut, stop=late["time"], status2=late["event"], id=np.arange(len(late))
    )
    rows = pd.concat([first[first["stop"] > 0], second])
    return rows.sort_values(["id", "start"]).reset_index(drop=True)


def _fit(
    dist: str, formula: str, data: pd.DataFrame, *, method: str = "mle", threshold: bool = False
) -> AFT:
    return AFT(dist=dist, method=method, threshold=threshold).fit(formula, data=data)


# -- the likelihood ------------------------------------------------------------------------------


@pytest.mark.parametrize("dist", _DISTS)
def test_entry_terms_derivatives_match_differences(late: pd.DataFrame, dist: str) -> None:
    time = late["time"].to_numpy(dtype=float)
    x = np.column_stack([np.ones(len(late)), late["age"], late["sex"]]).astype(float)
    response = _Response(
        np.log(time),
        np.log(time),
        late["event"].to_numpy(dtype=float),
        _log_entry(late["entry"].to_numpy(dtype=float)),
    )
    assert response.truncated.sum() > 100
    theta = np.array([6.0, -0.01, 0.4] + ([] if dist == "exponential" else [-0.1]))
    q = 0.7 if dist == "gengamma" else 0.0
    _, gradient, hessian = _aft_terms(theta, x, response, dist, Q=q)
    h = 1e-6
    eye = np.eye(len(theta))
    num_gradient = np.array(
        [
            (
                _aft_terms(theta + h * e, x, response, dist, Q=q)[0]
                - _aft_terms(theta - h * e, x, response, dist, Q=q)[0]
            )
            / (2.0 * h)
            for e in eye
        ]
    )
    num_hessian = np.array(
        [
            (
                _aft_terms(theta + h * e, x, response, dist, Q=q)[1]
                - _aft_terms(theta - h * e, x, response, dist, Q=q)[1]
            )
            / (2.0 * h)
            for e in eye
        ]
    )
    np.testing.assert_allclose(gradient, num_gradient, rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(hessian, num_hessian, rtol=1e-6, atol=1e-4)


@pytest.mark.parametrize("dist", _DISTS)
def test_split_follow_up_gives_the_same_fit(
    late: pd.DataFrame, split: pd.DataFrame, dist: str
) -> None:
    one = _fit(dist, "Surv(time, event) ~ age + sex", late)
    two = _fit(dist, "Surv(start, stop, status2) ~ age + sex", split)
    np.testing.assert_allclose(two.coef_, one.coef_, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(two.std_error_, one.std_error_, rtol=1e-6)
    assert two.loglik_ == pytest.approx(one.loglik_, rel=1e-12)
    assert two.n_event_ == one.n_event_
    if dist != "gengamma":
        # A subject's martingale residual is the sum over its rows.
        by_subject = pd.Series(two.residuals("martingale")).groupby(split["id"]).sum()
        np.testing.assert_allclose(by_subject.to_numpy(), one.residuals("martingale"), atol=1e-9)


def test_entry_at_zero_is_the_plain_fit(late: pd.DataFrame) -> None:
    zero = late.assign(start=0.0)
    for dist in ("weibull", "lognormal"):
        plain = _fit(dist, "Surv(time, event) ~ age + sex", late)
        counting = _fit(dist, "Surv(start, time, event) ~ age + sex", zero)
        np.testing.assert_array_equal(counting.coef_, plain.coef_)
        assert counting.loglik_ == plain.loglik_


def test_late_entry_changes_the_fit(late: pd.DataFrame) -> None:
    plain = _fit("weibull", "Surv(time, event) ~ age + sex", late)
    counting = _fit("weibull", "Surv(entry, time, event) ~ age + sex", late)
    assert counting.loglik_ > plain.loglik_
    assert not np.allclose(counting.coef_, plain.coef_)


def test_parametric_matches_intercept_only_aft(late: pd.DataFrame) -> None:
    for dist in ("weibull", "exponential", "lognormal", "loglogistic"):
        param = Parametric(dist=dist).fit("Surv(entry, time, event)", data=late)
        aft = AFT(dist=dist).fit(
            Surv(late["entry"], time2=late["time"], event=late["event"]),
            np.zeros((len(late), 0)),
        )
        assert param.loglik_ == pytest.approx(aft.loglik_, rel=1e-12)
        assert param._mu == pytest.approx(aft.coef_[0], rel=1e-10)  # pyright: ignore[reportPrivateUsage]


# -- residuals and the other methods -------------------------------------------------------------


@pytest.mark.parametrize("dist", _DISTS)
def test_score_residuals_sum_to_zero_at_the_mle(late: pd.DataFrame, dist: str) -> None:
    fit = _fit(dist, "Surv(entry, time, event) ~ age + sex", late)
    scores = fit._score_residuals()  # pyright: ignore[reportPrivateUsage]
    tol = 1e-5 if dist == "gengamma" else 1e-8
    np.testing.assert_allclose(scores.sum(axis=0), 0.0, atol=tol)


def test_threshold_score_matches_the_likelihood(late: pd.DataFrame) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = _fit("lognormal", "Surv(entry, time, event) ~ age + sex", late, threshold=True)
    time = late["time"].to_numpy(dtype=float)
    entry = late["entry"].to_numpy(dtype=float)
    event = late["event"].to_numpy(dtype=float)
    x = fit._x  # pyright: ignore[reportPrivateUsage]
    gamma = 2.5
    fit.threshold_ = gamma
    fit._response = _Response(  # pyright: ignore[reportPrivateUsage]
        np.log(time - gamma), np.log(time - gamma), event, _log_entry(entry, gamma)
    )

    def loglik(g: float) -> float:
        response = _Response(np.log(time - g), np.log(time - g), event, _log_entry(entry, g))
        return _aft_loglik(fit.coef_, fit.scale_, x, response, "lognormal")

    h = 1e-6
    numeric = (loglik(gamma + h) - loglik(gamma - h)) / (2.0 * h)
    score = fit._score_residuals()[:, -1].sum()  # pyright: ignore[reportPrivateUsage]
    assert score == pytest.approx(numeric, rel=1e-6)


def test_cox_snell_is_the_hazard_since_entry(late: pd.DataFrame) -> None:
    fit = _fit("weibull", "Surv(entry, time, event) ~ age + sex", late)
    eta = np.column_stack([np.ones(len(late)), late["age"], late["sex"]]) @ fit.coef_
    shape = 1.0 / fit.scale_
    scale = np.exp(eta)
    entry = late["entry"].to_numpy(dtype=float)
    time = late["time"].to_numpy(dtype=float)
    expected = (time / scale) ** shape - (entry / scale) ** shape
    np.testing.assert_allclose(fit.residuals("cox_snell"), expected, rtol=1e-10)
    np.testing.assert_allclose(
        fit.residuals("martingale"), late["event"].to_numpy() - expected, rtol=1e-10, atol=1e-12
    )


def test_deviance_residuals_need_no_delayed_entry(late: pd.DataFrame) -> None:
    fit = _fit("weibull", "Surv(entry, time, event) ~ age + sex", late)
    with pytest.raises(ValueError, match="delayed entry"):
        fit.residuals("deviance")
    assert fit.residuals("response").shape == (len(late),)
    zero = _fit("weibull", "Surv(start, time, event) ~ age + sex", late.assign(start=0.0))
    assert np.all(np.isfinite(zero.residuals("deviance")))


def test_mps_rejects_delayed_entry(late: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="method='mps' doesn't support delayed entry"):
        _fit("weibull", "Surv(entry, time, event) ~ age + sex", late, method="mps")


def test_test_distributions_keeps_the_entry_times(late: pd.DataFrame) -> None:
    gg = _fit("gengamma", "Surv(entry, time, event) ~ age + sex", late)
    table = gg.test_distributions(format="pandas")
    for dist in ("weibull", "lognormal", "exponential"):
        sub = _fit(dist, "Surv(entry, time, event) ~ age + sex", late)
        row = table[table["dist"] == dist]
        assert float(row["loglik"].iloc[0]) == pytest.approx(sub.loglik_, rel=1e-10)
