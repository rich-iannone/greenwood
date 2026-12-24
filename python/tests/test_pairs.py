"""The concordance pair sums, checked against comparing every pair directly."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import greenwood as gw
from greenwood import Surv
from greenwood._metrics import (
    _censoring_survival_multistate,
    _ipcw_concordance_influence_incidence,
)
from greenwood._pairs import prefix_rank_sums


def _direct_pairs(time: np.ndarray, event: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Harrell's concordant and comparable pairs, comparing each event with each row in turn."""
    concordant = comparable = 0.0
    for i in np.nonzero(event)[0]:
        later = (time > time[i]) | ((time == time[i]) & ~event)
        comparable += later.sum()
        concordant += np.sum(scores[i] > scores[later]) + 0.5 * np.sum(scores[i] == scores[later])
    return concordant, comparable


def _direct_uno(
    time: np.ndarray, scores: np.ndarray, cases: np.ndarray, g: np.ndarray, competing: np.ndarray
) -> tuple[float, np.ndarray]:
    """Uno's concordance and the influences, comparing each case with each row in turn."""
    pairs = []
    for i in cases[g[cases] > 0]:
        for j in range(time.shape[0]):
            if time[j] > time[i]:
                weight = 1.0 / g[i] ** 2
            elif competing[j] and time[j] <= time[i] and g[j] > 0:
                weight = 1.0 / (g[i] * g[j])
            else:
                continue
            pairs.append((i, j, weight, (scores[i] > scores[j]) + 0.5 * (scores[i] == scores[j])))
    denominator = sum(w for _, _, w, _ in pairs)
    estimate = sum(w * c for _, _, w, c in pairs) / denominator
    phi = np.zeros(time.shape[0])
    for i, j, w, c in pairs:
        phi[i] += w * (c - estimate) / denominator
        phi[j] += w * (c - estimate) / denominator
    return estimate, phi


def test_prefix_rank_sums_match_direct_sums() -> None:
    rng = np.random.default_rng(3)
    for _ in range(100):
        n = int(rng.integers(1, 70))
        rank = rng.integers(0, 9, n)
        weight = rng.random((n, 2))
        count = rng.integers(0, n + 1, 25)
        below = rng.integers(0, 14, 25)
        expected = np.array(
            [weight[:c][rank[:c] < b].sum(axis=0) for c, b in zip(count, below, strict=True)]
        )

        np.testing.assert_allclose(prefix_rank_sums(rank, weight, count, below), expected)


def test_prefix_rank_sums_with_an_empty_pool() -> None:
    out = prefix_rank_sums(np.zeros(0, int), np.zeros(0), np.zeros(3, int), np.ones(3, int))

    np.testing.assert_array_equal(out, np.zeros((3, 1)))


@pytest.mark.parametrize("seed", range(6))
def test_harrell_matches_direct_pairs(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = 150
    time = rng.integers(1, 20, n).astype(float)
    event = rng.random(n) < 0.6
    scores = rng.integers(0, 6, n).astype(float)
    if seed % 2:
        scores[rng.random(n) < 0.1] = np.nan

    concordant, comparable = _direct_pairs(time, event, scores)

    # Integer counts, so the two agree exactly.
    assert gw.concordance_index(Surv(time=time, event=event), risk=scores) == (
        concordant / comparable
    )


def test_cox_concordance_compares_pairs_within_strata() -> None:
    lung = gw.load_dataset("lung", backend="pandas").dropna(subset=["ph.ecog"])
    fit = gw.CoxPH().fit("Surv(time, status) ~ age + ph.ecog", data=lung, strata="sex")
    risk = np.asarray(fit.predict(type="lp"))
    time = lung["time"].to_numpy(float)
    event = (lung["status"] == 2).to_numpy()
    sex = lung["sex"].to_numpy()
    by_stratum = [_direct_pairs(time[sex == s], event[sex == s], risk[sex == s]) for s in (1, 2)]
    concordant = sum(c for c, _ in by_stratum)
    comparable = sum(p for _, p in by_stratum)

    assert fit.concordance() == pytest.approx(concordant / comparable, rel=1e-12)


@pytest.mark.parametrize("seed", range(4))
def test_uno_concordance_and_influence_match_direct_pairs(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = 90
    time = rng.integers(1, 15, n).astype(float)
    status = rng.integers(0, 3, n)
    scores = rng.integers(0, 5, n).astype(float) if seed % 2 else rng.normal(size=n)
    response = Surv(
        time=time, event=pd.Categorical.from_codes(status, categories=["censor", "a", "b"])
    )
    tau = float(np.quantile(time, 0.8))
    c_hat, phi = _ipcw_concordance_influence_incidence(response, scores, cause=1, tau=tau)
    g_times, g_surv = _censoring_survival_multistate(response)
    at = np.searchsorted(g_times, time, side="left") - 1
    g = np.where(at >= 0, g_surv[at.clip(min=0)], 1.0)
    cases = np.nonzero((status == 1) & (time <= tau))[0]
    expected, expected_phi = _direct_uno(time, scores, cases, g, (status > 0) & (status != 1))

    assert c_hat == pytest.approx(expected, rel=1e-12)
    np.testing.assert_allclose(phi, expected_phi, rtol=1e-10, atol=1e-14)
