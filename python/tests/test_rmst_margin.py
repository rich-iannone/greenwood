"""Tests for the non-inferiority and equivalence tests of `rmst_test()`.

The `rparity` test replays `fixtures/r/rmst_margin_lung.json`, built from survfit()'s restricted
means.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import greenwood as gw

from ._r_parity import assert_allclose_to_r, load_fixture


def _lung(first: int = 1) -> pd.DataFrame:
    lung = gw.load_dataset("lung", backend="pandas")
    order = [first, 3 - first]
    return lung.assign(sex=pd.Categorical(lung["sex"].astype(int), categories=order))


@pytest.mark.rparity
@pytest.mark.parametrize(
    "case", load_fixture("rmst_margin_lung")["cases"], ids=lambda case: case["name"]
)
def test_margin_tests_match_r(case: dict[str, Any]) -> None:
    formula = "Surv(time, status) ~ sex"
    if case["strata"] is not None:
        formula += f" + strata({case['strata']})"
    result = gw.rmst_test(
        formula,
        tau=365,
        estimand=case["estimand"],
        hypothesis=case["hypothesis"],
        margin=case["margin"],
        data=_lung(first=case["first"]),
    )
    name = case["name"]
    assert result.group1 == case["first"]
    assert_allclose_to_r(result.estimate, case["estimate"], what=f"{name} estimate")
    assert_allclose_to_r(result.statistic, case["statistic"], what=f"{name} statistic")
    assert_allclose_to_r(result.p_value, case["p_value"], what=f"{name} p_value")
    if case["hypothesis"] == "equivalence":
        # TOST: the p-value is the larger of the two one-sided p-values.
        assert result.p_value == pytest.approx(max(case["p_lower"], case["p_upper"]))


def test_equivalence_matches_the_interval_rule() -> None:
    # Equivalence at level alpha holds exactly when the 1 - 2 alpha interval lies within the
    # margin. On lung, the 90% interval of the difference is about [-80.6, -31.4].
    lung = _lung()
    interval = gw.rmst_test("Surv(time, status) ~ sex", tau=365, conf_level=0.90, data=lung)
    for margin in (70.0, 80.0, 81.0, 100.0):
        result = gw.rmst_test(
            "Surv(time, status) ~ sex",
            tau=365,
            hypothesis="equivalence",
            margin=margin,
            data=lung,
        )
        inside = -margin < interval.lower_ci and interval.upper_ci < margin
        assert (result.p_value < 0.05) == inside


def test_margin_statistics_follow_their_definitions() -> None:
    lung = _lung()
    base = gw.rmst_test("Surv(time, status) ~ sex", tau=365, data=lung)
    ni = gw.rmst_test(
        "Surv(time, status) ~ sex", tau=365, hypothesis="noninferiority", margin=60, data=lung
    )
    assert ni.estimate == base.estimate
    assert ni.lower_ci == base.lower_ci
    assert ni.statistic == pytest.approx((base.estimate + 60) / base.se)
    assert ni.p_value == pytest.approx(norm.sf(ni.statistic))
    assert ni.hypothesis == "noninferiority" and ni.margin == 60
    assert ni.method == "RMST difference (tau=365), non-inferiority margin 60"

    # On the ratio scale, the bounds are the margin and its inverse.
    ratio = gw.rmst_test(
        "Surv(time, status) ~ sex",
        tau=365,
        estimand="ratio",
        hypothesis="equivalence",
        margin=0.7,
        data=lung,
    )
    se_log = np.sqrt((ratio.se1 / ratio.rmst1) ** 2 + (ratio.se2 / ratio.rmst2) ** 2)
    log_r = np.log(ratio.estimate)
    want = min(log_r - np.log(0.7), np.log(1 / 0.7) - log_r) / se_log
    assert ratio.statistic == pytest.approx(want)
    assert "equivalence margin 0.7" in repr(ratio)

    # A larger margin can only make non-inferiority easier to show.
    wider = gw.rmst_test(
        "Surv(time, status) ~ sex", tau=365, hypothesis="noninferiority", margin=90, data=lung
    )
    assert wider.p_value < ni.p_value


def test_pairwise_margin_tests() -> None:
    lung = gw.load_dataset("lung", backend="pandas").dropna(subset=["ph.ecog"])
    lung = lung[lung["ph.ecog"] < 3]
    frame = gw.pairwise_rmst_test(
        "Surv(time, status) ~ ph.ecog",
        tau=365,
        hypothesis="noninferiority",
        margin=30,
        correction="none",
        format="pandas",
        data=lung,
    )
    assert len(frame) == 3
    for row in frame.itertuples():
        pair = lung[lung["ph.ecog"].isin([row.group1, row.group2])]
        one = gw.rmst_test(
            "Surv(time, status) ~ ph.ecog",
            tau=365,
            hypothesis="noninferiority",
            margin=30,
            data=pair,
        )
        assert row.p_value == pytest.approx(one.p_value)
        assert row.p_adjusted == row.p_value


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"hypothesis": "superiority", "margin": 10}, "`hypothesis`"),
        ({"hypothesis": "noninferiority"}, "needs a finite `margin`"),
        ({"hypothesis": "equivalence", "margin": float("nan")}, "needs a finite `margin`"),
        ({"margin": 10}, "applies only"),
        ({"hypothesis": "noninferiority", "margin": -5}, "positive"),
        ({"hypothesis": "noninferiority", "margin": 1.2, "estimand": "ratio"}, "between 0 and 1"),
    ],
)
def test_bad_margins_are_rejected(options: dict[str, Any], message: str) -> None:
    lung = _lung()
    with pytest.raises(ValueError, match=message):
        gw.rmst_test("Surv(time, status) ~ sex", tau=365, data=lung, **options)
    with pytest.raises(ValueError, match=message):
        gw.pairwise_rmst_test("Surv(time, status) ~ sex", tau=365, data=lung, **options)
