"""R-parity validation of AFT and Parametric fits to left- and interval-censored responses.

The fixtures come from `scripts/generate_aft_censoring_fixtures.R`. Both responses are built from
`lung`: an interval-censored one with visits every 90 days, and a left-censored one that hides every
time up to 150 days. The Weibull, exponential, log-normal, and log-logistic fits are checked against
`survreg`, and the generalized gamma against flexsurv's likelihood.

`survreg` gets two things wrong on interval-censored rows. Its saturated log-likelihood (and so its
deviance residual) and its response residual are off under the extreme-value error, and its score
for the log scale has the wrong sign, which carries into `dfbeta` and `dfbetas`. Those residuals
are checked against the fixture's corrected values, which equal survreg's on every other row.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

import greenwood as gw

from ._r_parity import assert_allclose_to_r, load_fixture
from .test_r_parity import _assert_survival_and_rmst_match

pytestmark = pytest.mark.rparity

_SURVREG_DISTS = ["weibull", "exponential", "lognormal", "loglogistic"]
_KINDS = ["interval", "left"]


def _values(v: list[Any]) -> np.ndarray[Any, Any]:
    """A fixture's column as floats, with R's missing values (`"NA"` in the JSON) as NaN."""
    return np.array([np.nan if x is None or x == "NA" else x for x in v], dtype=float)


@pytest.fixture(scope="module")
def censored_data() -> tuple[pd.DataFrame, dict[str, gw.Surv]]:
    data = load_fixture("aft_censored_data")
    covariates = pd.DataFrame({"age": _values(data["age"]), "sex": _values(data["sex"])})
    responses = {
        "interval": gw.Surv(
            _values(data["interval_time1"]),
            time2=_values(data["interval_time2"]),
            event=_values(data["interval_code"]),
            type="interval",
        ),
        "left": gw.Surv(
            _values(data["left_time"]), event=_values(data["left_status"]), type="left"
        ),
    }
    return covariates, responses


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("dist", _SURVREG_DISTS)
def test_censored_aft_matches_survreg(
    censored_data: tuple[pd.DataFrame, dict[str, gw.Surv]], dist: str, kind: str
) -> None:
    covariates, responses = censored_data
    fixture = load_fixture(f"aft_censored_{dist}")[kind]
    model = gw.AFT(dist).fit(responses[kind], covariates)
    label = f"{dist} {kind}"

    assert model.term_names_ == fixture["terms"]
    assert model.n_ == fixture["n"]
    assert_allclose_to_r(model.coef_, fixture["coef"], what=f"{label} coef")
    assert_allclose_to_r(model.std_error_, fixture["coef_se"], what=f"{label} se")
    assert_allclose_to_r(model.scale_, fixture["scale"], what=f"{label} scale")
    assert_allclose_to_r(
        model.vcov_.ravel(), np.array(fixture["vcov"]).ravel(), what=f"{label} vcov"
    )
    assert_allclose_to_r(model.loglik_, fixture["loglik"], what=f"{label} loglik")
    if dist != "exponential":
        assert_allclose_to_r(
            model.log_scale_se_, fixture["log_scale_se"], what=f"{label} log-scale se"
        )

    newdata = pd.DataFrame(fixture["pred_newdata"])
    q_r = np.array(fixture["pred_quantile"])
    se_r = np.array(fixture["pred_quantile_se"])
    n_subj = q_r.shape[0]
    z = 1.959963984540054
    q = model.predict_quantile(newdata, p=fixture["pred_p"], ci=True, format="pandas")
    ours_q = np.array([q[f"subject_{i + 1}"] for i in range(n_subj)])
    assert_allclose_to_r(ours_q.ravel(), q_r.ravel(), what=f"{label} quantiles")
    for bound, sign in (("lower", -1.0), ("upper", 1.0)):
        ours_ci = np.array([q[f"subject_{i + 1}_{bound}"] for i in range(n_subj)])
        assert_allclose_to_r(
            ours_ci.ravel(),
            (q_r * np.exp(sign * z * se_r / q_r)).ravel(),
            what=f"{label} quantile {bound} limits",
        )

    # The fixture's survival and restricted-mean gradients are numerical (numDeriv).
    _assert_survival_and_rmst_match(model, fixture, label=label)


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("dist", _SURVREG_DISTS)
def test_censored_aft_residuals_match_survreg(
    censored_data: tuple[pd.DataFrame, dict[str, gw.Surv]], dist: str, kind: str
) -> None:
    covariates, responses = censored_data
    fixture = load_fixture(f"aft_censored_{dist}")[kind]
    model = gw.AFT(dist).fit(responses[kind], covariates)
    label = f"{dist} {kind}"
    n_coef = len(model.coef_)

    assert_allclose_to_r(
        model.residuals("deviance"), fixture["deviance_corrected"], what=f"{label} deviance"
    )
    # The response residual is on the time scale, where the values run to the hundreds.
    assert_allclose_to_r(
        model.residuals("response"),
        fixture["response_corrected"],
        rtol=1e-9,
        atol=1e-8,
        what=f"{label} response",
    )
    for kind_name in ("dfbeta", "dfbetas"):
        ours = model.residuals(kind_name, format="pandas").to_numpy()
        expected = np.array(fixture[f"{kind_name}_corrected"])[:, :n_coef]
        assert_allclose_to_r(ours.ravel(), expected.ravel(), what=f"{label} {kind_name}")

    # On a left-censored response, survreg's own residuals are already right.
    if kind == "left":
        assert_allclose_to_r(
            model.residuals("deviance"), fixture["deviance"], what=f"{label} survreg deviance"
        )
        dfbeta = model.residuals("dfbeta", format="pandas").to_numpy()
        assert_allclose_to_r(
            dfbeta.ravel(),
            np.array(fixture["dfbeta"])[:, :n_coef].ravel(),
            what=f"{label} survreg dfbeta",
        )


@pytest.mark.parametrize("kind", _KINDS)
def test_censored_aft_gengamma_matches_r(
    censored_data: tuple[pd.DataFrame, dict[str, gw.Surv]], kind: str
) -> None:
    """The generalized gamma against flexsurv's likelihood, maximized with numDeriv.

    The fixture's derivatives are numerical, so the estimates agree to about 1e-7 and the standard
    errors and residuals to about 1e-6.
    """
    covariates, responses = censored_data
    fixture = load_fixture("aft_censored_gengamma")[kind]
    model = gw.AFT("gengamma").fit(responses[kind], covariates)
    label = f"gengamma {kind}"
    tol = {"rtol": 1e-7, "atol": 0.0}

    assert model.term_names_ == fixture["terms"]
    assert_allclose_to_r(model.coef_, fixture["coef"], **tol, what=f"{label} coef")
    assert_allclose_to_r(model.std_error_, fixture["coef_se"], rtol=1e-6, what=f"{label} se")
    assert_allclose_to_r(model.scale_, fixture["scale"], **tol, what=f"{label} scale")
    assert_allclose_to_r(model.Q_, fixture["Q"], rtol=1e-6, atol=0.0, what=f"{label} Q")
    assert_allclose_to_r(model.Q_se_, fixture["Q_se"], rtol=1e-6, what=f"{label} Q se")
    assert_allclose_to_r(
        model.log_scale_se_, fixture["log_scale_se"], rtol=1e-6, what=f"{label} log-scale se"
    )
    assert_allclose_to_r(
        model.vcov_.ravel(),
        np.array(fixture["vcov"]).ravel(),
        rtol=1e-5,
        atol=1e-9,
        what=f"{label} vcov",
    )
    assert_allclose_to_r(model.loglik_, fixture["loglik"], what=f"{label} loglik")

    newdata = pd.DataFrame(fixture["pred_newdata"])
    n_subj = len(newdata)
    s = model.predict(newdata, type="survival", times=fixture["pred_times"], format="pandas")
    ours_s = np.array([s[f"subject_{i + 1}"] for i in range(n_subj)])
    assert_allclose_to_r(
        ours_s.ravel(), np.array(fixture["pred_survival"]).ravel(), **tol, what=f"{label} survival"
    )

    assert_allclose_to_r(
        model.residuals("deviance"),
        fixture["deviance"],
        rtol=0.0,
        atol=1e-6,
        what=f"{label} deviance",
    )
    n_coef = len(model.coef_)
    for kind_name in ("score", "dfbeta"):
        ours = model.residuals(kind_name, format="pandas").to_numpy()
        expected = np.array(fixture[kind_name])[:, :n_coef]
        for j, term in enumerate(model.term_names_):
            assert_allclose_to_r(
                ours[:, j],
                expected[:, j],
                rtol=0.0,
                atol=1e-6 * float(np.max(np.abs(expected[:, j]))),
                what=f"{label} {kind_name} {term}",
            )

    nested = model.test_distributions(format="pandas")
    expected_rows = fixture["nested"]
    assert list(nested["dist"]) == [row["dist"] for row in expected_rows]
    assert list(nested["df"]) == [row["df"] for row in expected_rows]
    for column in ("loglik", "aic"):
        assert_allclose_to_r(
            nested[column].to_numpy(),
            [row[column] for row in expected_rows],
            what=f"{label} nested {column}",
        )
    for column in ("lr_statistic", "p_value"):
        assert_allclose_to_r(
            nested[column].to_numpy(),
            [row[column] for row in expected_rows],
            rtol=1e-6,
            atol=0.0,
            what=f"{label} nested {column}",
        )


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("dist", _SURVREG_DISTS)
def test_censored_parametric_matches_survreg(
    censored_data: tuple[pd.DataFrame, dict[str, gw.Surv]], dist: str, kind: str
) -> None:
    _, responses = censored_data
    fixture = load_fixture(f"parametric_censored_{dist}")[kind]
    fit = gw.Parametric(dist).fit(responses[kind])
    label = f"{dist} {kind}"

    assert fit.n_ == fixture["n"]
    assert_allclose_to_r(fit._mu, fixture["mu"], what=f"{label} mu")
    assert_allclose_to_r(np.sqrt(fit._vcov_raw[0, 0]), fixture["mu_se"], what=f"{label} mu se")
    assert_allclose_to_r(
        fit._vcov_raw.ravel(), np.array(fixture["vcov"]).ravel(), what=f"{label} vcov"
    )
    assert_allclose_to_r(fit.loglik_, fixture["loglik"], what=f"{label} loglik")
    if dist != "exponential":
        assert_allclose_to_r(fit._sigma, fixture["scale"], what=f"{label} scale")
        assert_allclose_to_r(
            np.sqrt(fit._vcov_raw[1, 1]), fixture["log_scale_se"], what=f"{label} log-scale se"
        )
