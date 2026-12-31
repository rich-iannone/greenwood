"""R-parity validation of AFT and Parametric fits to counting-process responses with delayed entry.

survreg doesn't take a counting-process response, so the fixture maximizes the likelihood
conditioned on each row's entry time directly: survreg's densities for the Weibull, exponential,
log-normal, and log-logistic, and flexsurv's for the generalized gamma. Newton-Raphson on numDeriv's
derivatives takes it to the maximum, so the estimates agree to about 1e-7, the standard errors to
about 1e-6, and the log-likelihoods to full precision. See
`scripts/generate_aft_delayed_entry_fixture.R`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

import greenwood as gw

from ._r_parity import assert_allclose_to_r, load_fixture

pytestmark = pytest.mark.rparity

_DISTS = ["weibull", "exponential", "lognormal", "loglogistic", "gengamma"]

_ESTIMATE = {"rtol": 1e-7, "atol": 0.0}
_SE = {"rtol": 1e-6, "atol": 0.0}


@pytest.fixture(scope="module")
def fixture() -> dict[str, Any]:
    return load_fixture("aft_delayed_entry")


@pytest.fixture(scope="module")
def data(fixture: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(
        {k: np.asarray(fixture[k], dtype=float) for k in ("age", "sex", "entry", "time", "event")}
    )


@pytest.mark.parametrize("dist", _DISTS)
def test_delayed_entry_aft_matches_r(
    fixture: dict[str, Any], data: pd.DataFrame, dist: str
) -> None:
    expected = fixture[dist]
    model = gw.AFT(dist=dist).fit("Surv(entry, time, event) ~ age + sex", data=data)

    assert model.term_names_ == expected["terms"]
    assert model.n_ == expected["n"]
    assert model.n_event_ == expected["n_event"]
    assert_allclose_to_r(model.coef_, expected["coef"], **_ESTIMATE, what=f"{dist} coef")
    assert_allclose_to_r(model.std_error_, expected["coef_se"], **_SE, what=f"{dist} se")
    assert_allclose_to_r(model.scale_, expected["scale"], **_ESTIMATE, what=f"{dist} scale")
    assert_allclose_to_r(
        model.vcov_.ravel(),
        np.array(expected["vcov"]).ravel(),
        rtol=1e-6,
        atol=1e-10,
        what=f"{dist} vcov",
    )
    assert_allclose_to_r(model.loglik_, expected["loglik"], what=f"{dist} loglik")
    if dist != "exponential":
        assert_allclose_to_r(
            model.log_scale_se_, expected["log_scale_se"], **_SE, what=f"{dist} log-scale se"
        )
    if dist == "gengamma":
        assert_allclose_to_r(model.Q_, expected["Q"], **_ESTIMATE, what="gengamma Q")
        assert_allclose_to_r(model.Q_se_, expected["Q_se"], **_SE, what="gengamma Q se")


@pytest.mark.parametrize("dist", _DISTS)
def test_delayed_entry_residuals_match_r(
    fixture: dict[str, Any], data: pd.DataFrame, dist: str
) -> None:
    expected = fixture[dist]
    model = gw.AFT(dist=dist).fit("Surv(entry, time, event) ~ age + sex", data=data)

    for kind in ("cox_snell", "martingale"):
        assert_allclose_to_r(
            model.residuals(kind), expected[kind], rtol=0.0, atol=1e-7, what=f"{dist} {kind}"
        )
    n_coef = len(model.coef_)
    for kind in ("score", "dfbeta"):
        ours = model.residuals(kind, format="pandas").to_numpy()
        theirs = np.array(expected[kind])[:, :n_coef]
        for j, term in enumerate(model.term_names_):
            assert_allclose_to_r(
                ours[:, j],
                theirs[:, j],
                rtol=0.0,
                atol=1e-6 * float(np.max(np.abs(theirs[:, j]))),
                what=f"{dist} {kind} {term}",
            )


@pytest.mark.parametrize("dist", _DISTS[:-1])
def test_delayed_entry_parametric_matches_r(
    fixture: dict[str, Any], data: pd.DataFrame, dist: str
) -> None:
    expected = fixture[dist]["intercept_only"]
    fit = gw.Parametric(dist=dist).fit("Surv(entry, time, event)", data=data)

    assert_allclose_to_r(fit._mu, expected["coef"], **_ESTIMATE, what=f"{dist} mu")
    assert_allclose_to_r(
        np.sqrt(fit._vcov_raw[0, 0]), expected["coef_se"], **_SE, what=f"{dist} mu se"
    )
    assert_allclose_to_r(fit.loglik_, expected["loglik"], what=f"{dist} loglik")
    if dist != "exponential":
        assert_allclose_to_r(fit._sigma, expected["scale"], **_ESTIMATE, what=f"{dist} scale")
        assert_allclose_to_r(
            np.sqrt(fit._vcov_raw[1, 1]), expected["log_scale_se"], **_SE, what=f"{dist} log se"
        )
    # The intercept-only fit is the null model of the AFT fit.
    assert_allclose_to_r(fit.loglik_, fixture[dist]["null_loglik"], what=f"{dist} null loglik")


def test_delayed_entry_nested_distributions_match_r(
    fixture: dict[str, Any], data: pd.DataFrame
) -> None:
    model = gw.AFT(dist="gengamma").fit("Surv(entry, time, event) ~ age + sex", data=data)
    nested = model.test_distributions(format="pandas")
    dists = [str(d) for d in nested["dist"]]
    assert set(dists) <= set(_DISTS)
    assert_allclose_to_r(
        nested["loglik"].to_numpy(),
        [fixture[d]["loglik"] for d in dists],
        what="nested loglik",
    )
