"""Cox models of recurrent events on the bladder cancer data, with a robust variance by patient."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
import pytest

import greenwood as gw

from ._r_parity import assert_allclose_to_r, load_fixture

COVARIATES = "rx + number + size"


def _models() -> dict[str, tuple[str, pl.DataFrame]]:
    counting = gw.load_dataset("bladder2", backend="polars").with_columns(
        gtime=pl.col("stop") - pl.col("start")
    )
    marginal = gw.load_dataset("bladder", backend="polars")
    return {
        "ag": (f"Surv(start, stop, event) ~ {COVARIATES}", counting),
        "pwp_tt": (f"Surv(start, stop, event) ~ {COVARIATES} + strata(enum)", counting),
        "pwp_gt": (f"Surv(gtime, event) ~ {COVARIATES} + strata(enum)", counting),
        "wlw": (f"Surv(stop, event) ~ {COVARIATES} + strata(enum)", marginal),
    }


@pytest.mark.rparity
@pytest.mark.parametrize("key", ["ag", "pwp_tt", "pwp_gt", "wlw"])
def test_recurrent_event_models_match_r(key: str) -> None:
    want: dict[str, Any] = load_fixture("cox_recurrent_bladder")[key]
    formula, data = _models()[key]
    fit = gw.CoxPH().fit(formula, data=data, cluster="id")
    assert fit.term_names_ == want["terms"]
    assert fit.n_ == want["n"]
    assert fit.n_event_ == want["n_event"]
    assert_allclose_to_r(fit.coef_, want["coef"], what=f"{key} coef")
    assert_allclose_to_r(fit.std_error_, want["robust_se"], what=f"{key} robust se")
    assert_allclose_to_r(fit.naive_std_error_, want["naive_se"], what=f"{key} naive se")
    vcov = np.asarray(want["vcov"], dtype=float).ravel()
    assert_allclose_to_r(fit.vcov_.ravel(), vcov.tolist(), what=f"{key} vcov")
    assert_allclose_to_r([fit.loglik_null_, fit.loglik_], want["loglik"], what=f"{key} loglik")


def test_cluster_term_matches_cluster_argument() -> None:
    formula, data = _models()["ag"]
    by_argument = gw.CoxPH().fit(formula, data=data, cluster="id")
    by_term = gw.CoxPH().fit(f"{formula} + cluster(id)", data=data)
    np.testing.assert_allclose(by_term.coef_, by_argument.coef_, rtol=1e-12)
    np.testing.assert_allclose(by_term.vcov_, by_argument.vcov_, rtol=1e-12)
