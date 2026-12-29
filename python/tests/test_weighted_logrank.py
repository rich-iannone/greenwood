"""Weighted log-rank tests: Gehan-Breslow, Tarone-Ware, Peto-Peto, and modestly weighted."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

import greenwood as gw
from greenwood import Surv, logrank_test, pairwise_logrank_test, trend_test

from ._r_parity import assert_allclose_to_r, load_fixture

TYPES = ["gehan_breslow", "tarone_ware", "peto_peto", "modified_peto_peto"]


def _lung() -> tuple[pd.DataFrame, Surv]:
    df = gw.load_dataset("lung", backend="pandas")
    df = df[df["ph.ecog"].notna()].reset_index(drop=True)
    df["ecog"] = np.minimum(df["ph.ecog"], 2)
    return df, Surv(time=df["time"], event=df["status"] == 2)


def _check(result: gw.TestResult, fixture: dict[str, Any], label: str) -> None:
    assert result.df == fixture["df"]
    assert_allclose_to_r(result.statistic, fixture["chisq"], what=f"{label} chisq")
    assert_allclose_to_r(result.p_value, fixture["p"], what=f"{label} p")
    for g, obs, exp in zip(fixture["groups"], fixture["obs"], fixture["exp"], strict=True):
        assert_allclose_to_r(result.observed[str(g)], obs, what=f"{label} observed[{g}]")
        assert_allclose_to_r(result.expected[str(g)], exp, what=f"{label} expected[{g}]")


# -- R parity ------------------------------------------------------------------------------------


@pytest.mark.rparity
@pytest.mark.parametrize("weighting", TYPES)
def test_weighted_logrank_lung_matches_r(weighting: str) -> None:
    df, y = _lung()
    fixture = load_fixture("weighted_logrank")
    group = df["sex"].astype(int).astype(str)
    result = logrank_test(y, group=group, weighting=weighting)
    _check(result, fixture["lung_sex"][weighting], weighting)
    stratified = logrank_test(y, group=group, weighting=weighting, strata=df["ecog"])
    _check(stratified, fixture["lung_sex_strata_ecog"][weighting], f"stratified {weighting}")


@pytest.mark.rparity
@pytest.mark.parametrize("weighting", TYPES)
def test_weighted_logrank_veteran_matches_r(weighting: str) -> None:
    df = gw.load_dataset("veteran", backend="pandas")
    y = Surv(time=df["time"], event=df["status"])
    fixture = load_fixture("weighted_logrank")["veteran_celltype"][weighting]
    _check(logrank_test(y, group=df["celltype"], weighting=weighting), fixture, weighting)


@pytest.mark.rparity
@pytest.mark.parametrize(
    ("case", "options"), [("s_star", {"s_star": 0.5}), ("t_star", {"t_star": 365})]
)
def test_modestly_weighted_matches_nphrct(case: str, options: dict[str, float]) -> None:
    df, y = _lung()
    fixture = load_fixture("weighted_logrank")
    group = df["sex"].astype(int).astype(str)
    key = f"modestly_weighted_{case}"

    result = logrank_test(y, group=group, weighting="modestly_weighted", **options)
    _check(result, fixture["lung_sex"][key], key)
    assert_allclose_to_r(result.statistic, fixture["lung_sex"][key]["nphrct_chisq"], what=key)

    summed = logrank_test(
        y, group=group, weighting="modestly_weighted", strata=df["ecog"], **options
    )
    _check(summed, fixture["lung_sex_strata_ecog"][key], f"summed {key}")

    combined = logrank_test(
        y,
        group=group,
        weighting="modestly_weighted",
        strata=df["ecog"],
        strata_combine="z",
        **options,
    )
    want = fixture["lung_sex_strata_ecog"][key]
    assert combined.df == 1
    assert_allclose_to_r(combined.statistic, want["z_combined_chisq"], what=f"z-combined {key}")
    assert combined.method.endswith(", strata combined on the Z scale")


@pytest.mark.rparity
def test_weighted_logrank_veteran_modestly_weighted_matches_r() -> None:
    df = gw.load_dataset("veteran", backend="pandas")
    y = Surv(time=df["time"], event=df["status"])
    fixture = load_fixture("weighted_logrank")["veteran_celltype"]["modestly_weighted_s_star"]
    result = logrank_test(y, group=df["celltype"], weighting="modestly_weighted", s_star=0.5)
    _check(result, fixture, "veteran modestly weighted")


@pytest.mark.rparity
def test_weighted_trend_matches_r() -> None:
    df, y = _lung()
    fixture = load_fixture("weighted_logrank")["trend_lung_ecog"]
    cases: dict[str, dict[str, Any]] = {
        "tarone_ware": {"weighting": "tarone_ware"},
        "peto_peto": {"weighting": "peto_peto"},
        "modestly_weighted_s_star": {"weighting": "modestly_weighted", "s_star": 0.5},
    }
    for name, options in cases.items():
        result = trend_test(y, group=df["ph.ecog"], **options)
        want = fixture[name]
        assert_allclose_to_r(list(result.expected.values()), want["expected"], what=f"{name} E")
        assert_allclose_to_r(result.statistic, want["statistic"], what=f"{name} chisq")
        assert_allclose_to_r(result.p_value, want["p"], what=f"{name} p")


@pytest.mark.rparity
@pytest.mark.parametrize("weighting", ["gehan_breslow", "modified_peto_peto"])
def test_weighted_pairwise_matches_r(weighting: str) -> None:
    df = gw.load_dataset("veteran", backend="pandas")
    y = Surv(time=df["time"], event=df["status"])
    fixture = load_fixture("weighted_logrank")["pairwise_veteran"][weighting]
    pw = pairwise_logrank_test(
        y, df["celltype"], weighting=weighting, correction="none", format="pandas"
    )
    statistic = {
        frozenset(pair): s
        for *pair, s in zip(pw["group1"], pw["group2"], pw["statistic"], strict=True)
    }
    for g1, g2, want in zip(
        fixture["group1"], fixture["group2"], fixture["statistic"], strict=True
    ):
        assert_allclose_to_r(statistic[frozenset((g1, g2))], want, what=f"{g1} vs {g2}")


# -- Behavior ------------------------------------------------------------------------------------


def test_method_strings() -> None:
    df, y = _lung()
    sex = df["sex"]
    assert logrank_test(y, group=sex, weighting="gehan_breslow").method == "Gehan-Breslow test"
    assert logrank_test(y, group=sex, weighting="tarone_ware").method == "Tarone-Ware test"
    assert logrank_test(y, group=sex, weighting="peto_peto").method == "Peto-Peto test"
    assert (
        logrank_test(y, group=sex, weighting="modified_peto_peto").method
        == "Modified Peto-Peto test"
    )
    assert (
        logrank_test(y, group=sex, weighting="modestly_weighted", s_star=0.5).method
        == "Modestly weighted log-rank test (s_star=0.5)"
    )
    assert (
        logrank_test(y, group=sex, weighting="modestly_weighted", t_star=365).method
        == "Modestly weighted log-rank test (t_star=365)"
    )
    assert (
        logrank_test(y, group=sex, weighting="modified_peto_peto", strata=df["ecog"]).method
        == "Stratified modified Peto-Peto test"
    )
    assert (
        logrank_test(y, group=sex, rho=1, strata=df["ecog"]).method
        == "Stratified G-rho test (rho=1, gamma=0)"
    )
    assert (
        trend_test(y, group=df["ph.ecog"], weighting="tarone_ware").method
        == "Tarone-Ware trend test"
    )
    assert trend_test(y, group=df["ph.ecog"]).method == "Linear trend test"


def test_peto_peto_weights_use_survival_including_the_event() -> None:
    # With one event at each time, prod (1 - 1 / (n + 1)) telescopes to n / (N + 1), where n is
    # the number at risk at the event and N the sample size.
    time = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    event = np.ones(6, dtype=bool)
    group = np.array(["a", "b", "a", "b", "a", "b"])
    y = Surv(time=time, event=event)
    result = logrank_test(y, group=group, weighting="peto_peto")
    n = np.arange(6, 0, -1)
    w = (n / 7.0).astype(float)
    in_a = group == "a"
    assert result.observed["a"] == pytest.approx(w[in_a].sum())
    n_a = np.array([3, 2, 2, 1, 1, 0])
    assert result.expected["a"] == pytest.approx(float((w * n_a / n).sum()))


def test_modestly_weighted_with_s_star_one_is_logrank() -> None:
    df, y = _lung()
    mw = logrank_test(y, group=df["sex"], weighting="modestly_weighted", s_star=1.0)
    lr = logrank_test(y, group=df["sex"])
    assert mw.statistic == pytest.approx(lr.statistic, rel=1e-12)


def test_modestly_weighted_t_star_before_any_event_is_logrank() -> None:
    df, y = _lung()
    mw = logrank_test(y, group=df["sex"], weighting="modestly_weighted", t_star=0.5)
    lr = logrank_test(y, group=df["sex"])
    assert mw.statistic == pytest.approx(lr.statistic, rel=1e-12)


def test_z_combine_without_strata_is_the_sum() -> None:
    df, y = _lung()
    z = logrank_test(y, group=df["sex"], weighting="tarone_ware", strata_combine="z")
    total = logrank_test(y, group=df["sex"], weighting="tarone_ware")
    assert z.statistic == total.statistic
    assert z.method == total.method


def test_z_combine_with_one_stratum_is_the_unstratified_test() -> None:
    df, y = _lung()
    one = np.zeros(len(df))
    z = logrank_test(y, group=df["sex"], weighting="peto_peto", strata=one, strata_combine="z")
    plain = logrank_test(y, group=df["sex"], weighting="peto_peto")
    assert z.statistic == pytest.approx(plain.statistic, rel=1e-12)


def test_z_combine_needs_two_groups() -> None:
    df, y = _lung()
    with pytest.raises(ValueError, match="two groups"):
        logrank_test(y, group=df["ph.ecog"], strata=df["sex"], strata_combine="z")


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"weighting": "wilcoxon"}, "weighting"),
        ({"weighting": "tarone_ware", "rho": 1}, "rho"),
        ({"s_star": 0.5}, "s_star"),
        ({"weighting": "modestly_weighted"}, "exactly one"),
        ({"weighting": "modestly_weighted", "s_star": 0.5, "t_star": 100}, "exactly one"),
        ({"weighting": "modestly_weighted", "s_star": 0.0}, "s_star"),
        ({"weighting": "modestly_weighted", "s_star": 1.5}, "s_star"),
        ({"weighting": "modestly_weighted", "t_star": float("inf")}, "t_star"),
        ({"strata_combine": "mean"}, "strata_combine"),
    ],
)
def test_invalid_weighting_options(options: dict[str, Any], match: str) -> None:
    df, y = _lung()
    with pytest.raises(ValueError, match=match):
        logrank_test(y, group=df["sex"], **options)


def test_pairwise_and_trend_validate_weighting() -> None:
    df, y = _lung()
    with pytest.raises(ValueError, match="exactly one"):
        pairwise_logrank_test(y, df["ph.ecog"], weighting="modestly_weighted")
    with pytest.raises(ValueError, match="rho"):
        trend_test(y, group=df["ph.ecog"], weighting="gehan_breslow", gamma=1)
