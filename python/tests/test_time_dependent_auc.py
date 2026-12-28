"""Tests for time_dependent_auc and integrated_auc."""

from __future__ import annotations

import numpy as np
import pytest

import greenwood as gw
from greenwood import Surv

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def lung():
    return gw.load_dataset("lung", backend="pandas")


@pytest.fixture(scope="module")
def lung_surv(lung):
    return Surv(time=lung["time"], event=(lung["status"] == 2))


# ---------------------------------------------------------------------------
# Perfect and reversed discrimination
# ---------------------------------------------------------------------------


def test_auc_perfect_marker_no_censoring() -> None:
    # Higher marker fails sooner → perfect discrimination at any time > max event time.
    # With no censoring, AUC should equal 1.0 when marker perfectly orders event times.
    time = [1.0, 2.0, 3.0, 4.0, 5.0]
    event = [1, 1, 1, 1, 1]
    marker = [5.0, 4.0, 3.0, 2.0, 1.0]  # perfectly inversely correlated with time
    y = Surv(time=time, event=event)
    auc = gw.time_dependent_auc(y, marker, times=[3.0])
    # At t=3: cases are times 1,2,3 (markers 5,4,3); controls are times 4,5 (markers 2,1).
    # All cases have higher marker than all controls → AUC = 1.0.
    assert auc[0] == pytest.approx(1.0)


def test_auc_reversed_marker_no_censoring() -> None:
    # Marker increases with time → worst discrimination (marker inverted relative to risk).
    time = [1.0, 2.0, 3.0, 4.0, 5.0]
    event = [1, 1, 1, 1, 1]
    marker = [1.0, 2.0, 3.0, 4.0, 5.0]  # perfectly positively correlated with time
    y = Surv(time=time, event=event)
    auc = gw.time_dependent_auc(y, marker, times=[3.0])
    # All cases have lower marker than all controls → AUC = 0.0.
    assert auc[0] == pytest.approx(0.0)


def test_auc_equal_marker_gives_half() -> None:
    # Uniform marker → AUC = 0.5 at every time.
    time = [1.0, 2.0, 3.0, 4.0, 5.0]
    event = [1, 1, 1, 1, 1]
    marker = [0.5, 0.5, 0.5, 0.5, 0.5]
    y = Surv(time=time, event=event)
    auc = gw.time_dependent_auc(y, marker, times=[2.0, 4.0])
    np.testing.assert_allclose(auc, [0.5, 0.5])


# ---------------------------------------------------------------------------
# NaN edge cases
# ---------------------------------------------------------------------------


def test_auc_nan_when_no_cases() -> None:
    # t=0.5 is before all events → no cases → nan.
    time = [1.0, 2.0, 3.0]
    event = [1, 1, 1]
    y = Surv(time=time, event=event)
    auc = gw.time_dependent_auc(y, [1.0, 2.0, 3.0], times=[0.5])
    assert np.isnan(auc[0])


def test_auc_nan_when_no_controls() -> None:
    # t beyond all observation times → no controls → nan.
    time = [1.0, 2.0, 3.0]
    event = [1, 1, 1]
    y = Surv(time=time, event=event)
    auc = gw.time_dependent_auc(y, [3.0, 2.0, 1.0], times=[100.0])
    assert np.isnan(auc[0])


# ---------------------------------------------------------------------------
# In-range on real data
# ---------------------------------------------------------------------------


def test_auc_in_unit_range(lung, lung_surv) -> None:
    cox = gw.CoxPH().fit(lung_surv, lung[["age", "sex"]])
    lp = cox.predict(type="lp")
    auc = gw.time_dependent_auc(lung_surv, lp, times=[180.0, 365.0, 540.0])
    assert auc.shape == (3,)
    assert np.all((auc >= 0.0) & (auc <= 1.0))


def test_auc_better_than_random_on_real_data(lung, lung_surv) -> None:
    # A fitted Cox model should discriminate better than random at standard horizons.
    cox = gw.CoxPH().fit(lung_surv, lung[["age", "sex"]])
    lp = cox.predict(type="lp")
    auc = gw.time_dependent_auc(lung_surv, lp, times=[365.0])
    assert auc[0] > 0.5


def test_auc_multiple_times_shape(lung, lung_surv) -> None:
    cox = gw.CoxPH().fit(lung_surv, lung[["age", "sex"]])
    lp = cox.predict(type="lp")
    times = [100.0, 200.0, 300.0, 400.0, 500.0]
    auc = gw.time_dependent_auc(lung_surv, lp, times=times)
    assert auc.shape == (5,)


# ---------------------------------------------------------------------------
# IPCW weights matter when censoring is present
# ---------------------------------------------------------------------------


def test_auc_with_censoring_is_finite(lung, lung_surv) -> None:
    # lung has censored subjects; result should still be a valid probability.
    n_censored = int((~lung_surv.event.astype(bool)).sum())
    assert n_censored > 0, "Need censored subjects for this test"
    cox = gw.CoxPH().fit(lung_surv, lung[["age", "sex"]])
    lp = cox.predict(type="lp")
    auc = gw.time_dependent_auc(lung_surv, lp, times=[365.0])
    assert np.isfinite(auc[0])
    assert 0.0 <= auc[0] <= 1.0


# ---------------------------------------------------------------------------
# integrated_auc
# ---------------------------------------------------------------------------


def test_integrated_auc_in_range(lung, lung_surv) -> None:
    cox = gw.CoxPH().fit(lung_surv, lung[["age", "sex"]])
    lp = cox.predict(type="lp")
    iauc = gw.integrated_auc(lung_surv, lp, times=[180.0, 365.0, 540.0])
    assert 0.0 <= iauc <= 1.0


def test_integrated_auc_between_pointwise(lung, lung_surv) -> None:
    cox = gw.CoxPH().fit(lung_surv, lung[["age", "sex"]])
    lp = cox.predict(type="lp")
    times = [180.0, 365.0, 540.0]
    auc_pts = gw.time_dependent_auc(lung_surv, lp, times=times)
    iauc = gw.integrated_auc(lung_surv, lp, times=times)
    assert auc_pts.min() <= iauc <= auc_pts.max()


def test_integrated_auc_needs_two_times(lung_surv) -> None:
    with pytest.raises(ValueError, match="at least two times"):
        gw.integrated_auc(lung_surv, np.zeros(lung_surv.n), times=[365.0])


def test_integrated_auc_better_than_random(lung, lung_surv) -> None:
    cox = gw.CoxPH().fit(lung_surv, lung[["age", "sex"]])
    lp = cox.predict(type="lp")
    iauc = gw.integrated_auc(lung_surv, lp, times=[180.0, 365.0, 540.0])
    assert iauc > 0.5


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def test_auc_length_mismatch(lung_surv) -> None:
    with pytest.raises(ValueError, match="same length"):
        gw.time_dependent_auc(lung_surv, np.zeros(5), times=[365.0])


def test_auc_accepts_polars_series() -> None:
    lung = gw.load_dataset("lung", backend="polars")
    y = Surv(time=lung["time"], event=(lung["status"] == 2))
    cox = gw.CoxPH().fit(y, lung[["age", "sex"]])
    lp = cox.predict(type="lp")
    # Should not raise; Polars series accepted via _to_1d_array.
    auc = gw.time_dependent_auc(y, lp, times=[365.0])
    assert auc.shape == (1,)


# ---------------------------------------------------------------------------
# Consistency: time_dependent_auc at a single very late time ≈ concordance
# ---------------------------------------------------------------------------


def test_integrated_auc_exceeds_random_for_strong_marker() -> None:
    # A perfectly ranked marker on uncensored data should yield integrated AUC close to 1.
    rng = np.random.default_rng(23)
    n = 200
    x = rng.normal(size=n)
    time = np.abs(rng.normal(loc=3.0 - 0.8 * x, size=n)) + 0.1
    event = np.ones(n, dtype=int)
    y = Surv(time=time, event=event)
    marker = x  # positively correlated with hazard (shorter time)

    times = np.linspace(float(np.percentile(time, 10)), float(np.percentile(time, 90)), 10)
    iauc = gw.integrated_auc(y, marker, times=times)
    # Strong marker should give clearly better-than-random AUC.
    assert iauc > 0.65


def test_integrated_auc_few_valid_values_input(lung_surv, lung) -> None:  # type: ignore[no-untyped-def]
    from greenwood import CoxPH

    cox = CoxPH().fit(lung_surv, lung[["age", "sex"]])
    lp = cox.predict(type="lp")
    with pytest.raises(ValueError, match="at least two times"):
        gw.integrated_auc(lung_surv, lp, times=[180])


def test_integrated_auc_few_valid_values_after_nan() -> None:
    y = Surv(time=[1, 2, 3, 4, 5], event=[1, 1, 1, 0, 0])
    marker = np.array([0.5, 0.3, 0.8, 0.2, 0.6])
    with pytest.raises(ValueError, match="fewer than two valid AUC"):
        gw.integrated_auc(y, marker, times=[1000, 2000, 3000])


def _pairwise_auc_reference(
    time: np.ndarray, event: np.ndarray, marker: np.ndarray, times: np.ndarray
) -> np.ndarray:
    """Direct IPCW calculation, intentionally quadratic for small reference cases."""
    g_left = np.ones(time.size)
    for t in np.unique(time[~event]):
        censored = (time == t) & ~event
        d = int(censored.sum())
        n_risk = int((time > t).sum()) + d
        g_left[time > t] *= 1.0 - d / n_risk

    auc = np.full(times.size, np.nan)
    for j, t in enumerate(times):
        cases = (time <= t) & event
        controls = time > t
        if not cases.any() or not controls.any():
            continue
        w = 1.0 / g_left[cases] ** 2
        # The previous kernel's subtraction also leaves non-finite ties uncounted.
        with np.errstate(invalid="ignore"):
            diff = marker[cases, None] - marker[None, controls]
        pairs = (diff > 0) + 0.5 * (diff == 0)
        auc[j] = np.dot(w, pairs.sum(axis=1)) / (w.sum() * controls.sum())
    return auc


@pytest.mark.parametrize("seed", [0, 7, 42])
@pytest.mark.parametrize("censoring", [False, True])
def test_auc_matches_pairwise_reference(seed: int, censoring: bool) -> None:
    rng = np.random.default_rng(seed)
    time = rng.integers(1, 21, size=120).astype(float)
    event = rng.random(time.size) > 0.4 if censoring else np.ones(time.size, dtype=bool)
    marker = rng.integers(-3, 4, size=time.size).astype(float)
    # Tied exit times, tied scores, unsorted and repeated evaluation times,
    # and horizons with no cases or controls.
    times = np.array([10.0, 0.0, 15.0, 3.0, 10.0, 21.0])
    y = Surv(time=time, event=event)
    expected = _pairwise_auc_reference(time, event, marker, times)
    np.testing.assert_allclose(
        gw.time_dependent_auc(y, marker, times), expected, rtol=1e-12, atol=1e-12
    )
    sorted_times = np.arange(2.0, 20.0)
    expected_auc = _pairwise_auc_reference(time, event, marker, sorted_times)
    area = np.sum(np.diff(sorted_times) * (expected_auc[:-1] + expected_auc[1:]) / 2)
    assert gw.integrated_auc(y, marker, sorted_times) == pytest.approx(
        area / (sorted_times[-1] - sorted_times[0]), abs=1e-12
    )


def test_auc_nonfinite_markers_match_pairwise_reference() -> None:
    time = np.arange(1.0, 11.0)
    event = np.array([True, False, True, True, True, True, True, False, True, True])
    marker = np.array([np.nan, 0.0, -np.inf, np.inf, 2.0, np.inf, np.nan, -np.inf, 2.0, 0.0])
    times = np.array([1.0, 4.0, 5.0, 8.0])
    y = Surv(time=time, event=event)
    expected = _pairwise_auc_reference(time, event, marker, times)
    np.testing.assert_allclose(gw.time_dependent_auc(y, marker, times), expected)


def test_auc_large_cohort_equal_markers() -> None:
    # Each horizon has many distinct censoring times and a large case-control
    # product. Equal scores must still give exactly chance-level discrimination.
    n = 50_000
    time = np.arange(1.0, n + 1)
    event = (time % 3) != 0
    y = Surv(time=time, event=event)
    times = [n / 4, n / 2, 3 * n / 4]
    np.testing.assert_allclose(gw.time_dependent_auc(y, np.ones(n), times), 0.5)
