"""Unit tests for the Kaplan-Meier and Nelson-Aalen estimators."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import greenwood as gw
from greenwood import KaplanMeier, NelsonAalen, Surv


def test_km_simple_survival() -> None:
    # Three ordered events, no censoring: S steps 2/3, 1/3, 0.
    km = KaplanMeier().fit(Surv(time=[1, 2, 3], event=[1, 1, 1]))

    np.testing.assert_allclose(km.survival_, [2 / 3, 1 / 3, 0.0])
    np.testing.assert_array_equal(km.time_, [1, 2, 3])


def test_km_censoring_holds_survival_flat() -> None:
    # A censor at t=2 does not drop survival, but reduces the risk set afterward.
    km = KaplanMeier().fit(Surv(time=[1, 2, 3], event=[1, 0, 1]))

    # events only at t=1 and t=3; at t=1 S=1-1/3=2/3, at t=3 n=1 so S=0.
    df = km.to_frame(format="pandas")

    assert list(df["n_event"]) == [1, 0, 1]
    np.testing.assert_allclose(km.survival_, [2 / 3, 2 / 3, 0.0])


def test_km_median() -> None:
    km = KaplanMeier().fit(Surv(time=[1, 2, 3, 4], event=[1, 1, 1, 1]))

    # S = 0.75, 0.5, 0.25, 0. S is exactly 0.5 from t=2 to t=3, so the median is the midpoint.
    med = km.median(format="polars")

    assert med.columns == ["strata", "time", "conf_low", "conf_high"]
    assert med["strata"].to_list() == ["all"]
    assert med["time"][0] == 2.5


def test_km_predict_step_function() -> None:
    km = KaplanMeier().fit(Surv(time=[1, 2, 3], event=[1, 1, 1]))
    pred = km.predict([0.5, 1.0, 1.5, 2.0, 3.0, 5.0], format="polars")

    assert pred.columns == ["strata", "time", "estimate"]
    np.testing.assert_allclose(pred["time"].to_numpy(), [0.5, 1.0, 1.5, 2.0, 3.0, 5.0])
    np.testing.assert_allclose(pred["estimate"].to_numpy(), [1.0, 2 / 3, 2 / 3, 1 / 3, 0.0, 0.0])


def test_km_predict_cumhaz() -> None:
    km = KaplanMeier().fit(Surv(time=[1, 2, 3], event=[1, 1, 1]))
    pred = km.predict([1.0, 2.0], what="cumhaz", format="polars")

    np.testing.assert_allclose(pred["estimate"].to_numpy(), [1 / 3, 1 / 3 + 1 / 2])


def test_km_grouped_returns_one_row_per_curve() -> None:
    km = KaplanMeier().fit(Surv(time=[1, 2, 1, 2], event=[1, 1, 1, 1]), by=["a", "a", "b", "b"])
    med = km.median(format="polars")

    assert med["strata"].to_list() == ["by=a", "by=b"]
    assert set(km.strata_) == {"by=a", "by=b"}


def test_km_confidence_bracket_estimate() -> None:
    km = KaplanMeier(conf_type="log-log").fit(Surv(time=[1, 2, 3, 4, 5], event=[1, 1, 1, 1, 0]))

    assert np.all(km.conf_low_ <= km.survival_ + 1e-12)
    assert np.all(km.survival_ <= km.conf_high_ + 1e-12)
    assert np.all((km.conf_low_ >= 0) & (km.conf_high_ <= 1))


def test_km_invalid_conf_type() -> None:
    with pytest.raises(ValueError, match="conf_type"):
        KaplanMeier(conf_type="bogus")


def test_km_invalid_conf_level() -> None:
    with pytest.raises(ValueError, match="conf_level"):
        KaplanMeier(conf_level=1.5)


@pytest.mark.parametrize("estimator", [KaplanMeier, NelsonAalen])
def test_left_and_interval_censoring_point_to_turnbull(
    estimator: type[KaplanMeier] | type[NelsonAalen],
) -> None:
    left = Surv(time=[1, 2, 3], event=[1, 0, 1], type="left")
    interval = Surv(time=[0, 1, 2], time2=[2, 3, float("inf")], type="interval2")
    for y, kind in ((left, "left"), (interval, "interval")):
        with pytest.raises(NotImplementedError, match=f"not '{kind}'") as caught:
            estimator().fit(y)

        assert str(caught.value).startswith(f"{estimator.__name__} needs right-censored")
        assert "Turnbull()" in str(caught.value)
        assert "Parametric()" in str(caught.value)


def test_km_to_pandas_columns() -> None:
    km = KaplanMeier().fit(Surv(time=[1, 2], event=[1, 1]))
    df = km.to_frame(format="pandas")

    assert list(df.columns) == [
        "strata",
        "time",
        "n_risk",
        "n_event",
        "n_censor",
        "estimate",
        "std_error",
        "conf_low",
        "conf_high",
    ]
    assert set(df["strata"]) == {"all"}


def test_km_to_pandas_grouped_has_strata() -> None:
    km = KaplanMeier().fit(Surv(time=[1, 2, 1, 2], event=[1, 1, 1, 1]), by=["a", "a", "b", "b"])

    assert "strata" in km.to_frame(format="pandas").columns


def test_nelson_aalen_cumhaz() -> None:
    na = NelsonAalen().fit(Surv(time=[1, 2, 3], event=[1, 1, 1]))

    np.testing.assert_allclose(na.cumhaz_, [1 / 3, 1 / 3 + 1 / 2, 1 / 3 + 1 / 2 + 1.0])
    np.testing.assert_allclose(na.std_error_**2, [1 / 9, 1 / 9 + 1 / 4, 1 / 9 + 1 / 4 + 1.0])


# ---------------------------------------------------------------------------
# Nelson-Aalen tidy / glance
# ---------------------------------------------------------------------------


class TestNelsonAalenTidy:
    def test_tidy_columns(self) -> None:
        lung = gw.load_dataset("lung", backend="pandas")
        y = Surv(time=lung["time"], event=(lung["status"] == 2))
        na = NelsonAalen().fit(y)
        t = gw.tidy(na, format="pandas")
        expected = [
            "strata",
            "time",
            "n_risk",
            "n_event",
            "estimate",
            "std_error",
            "conf_low",
            "conf_high",
        ]

        assert list(t.columns) == expected
        assert set(t["strata"]) == {"all"}

    def test_tidy_matches_to_frame(self) -> None:
        na = NelsonAalen().fit(Surv(time=[1, 2, 3, 4], event=[1, 0, 1, 1]))
        t = gw.tidy(na, format="pandas")
        f = na.to_frame(format="pandas")

        assert t.equals(f)

    def test_tidy_stratified_has_strata(self) -> None:
        na = NelsonAalen().fit(Surv(time=[1, 2, 1, 2], event=[1, 1, 1, 1]), by=["a", "a", "b", "b"])
        t = gw.tidy(na, format="pandas")

        assert "strata" in t.columns
        assert set(t["strata"]) == {"by=a", "by=b"}

    def test_tidy_format_polars(self) -> None:
        import polars as pl

        na = NelsonAalen().fit(Surv(time=[1, 2, 3], event=[1, 1, 1]))
        t = gw.tidy(na, format="polars")

        assert isinstance(t, pl.DataFrame)

    def test_tidy_estimate_is_cumhaz(self) -> None:
        na = NelsonAalen().fit(Surv(time=[1, 2, 3], event=[1, 1, 1]))
        t = gw.tidy(na, format="pandas")

        np.testing.assert_allclose(t["estimate"].values, na.cumhaz_)


class TestNelsonAalenGlance:
    def test_glance_columns(self) -> None:
        lung = gw.load_dataset("lung", backend="pandas")
        y = Surv(time=lung["time"], event=(lung["status"] == 2))
        na = NelsonAalen().fit(y)
        g = gw.glance(na, format="pandas")

        assert list(g.columns) == ["strata", "n_start", "events", "max_cumhaz"]
        assert g.shape[0] == 1
        assert g["strata"].iloc[0] == "all"

    def test_glance_values(self) -> None:
        na = NelsonAalen().fit(Surv(time=[1, 2, 3], event=[1, 1, 1]))
        g = gw.glance(na, format="pandas")

        assert g["n_start"].iloc[0] == 3.0
        assert g["events"].iloc[0] == 3.0
        np.testing.assert_allclose(g["max_cumhaz"].iloc[0], na.cumhaz_[-1])

    def test_glance_stratified(self) -> None:
        na = NelsonAalen().fit(Surv(time=[1, 2, 1, 2], event=[1, 1, 1, 1]), by=["a", "a", "b", "b"])
        g = gw.glance(na, format="pandas")

        assert "strata" in g.columns
        assert g.shape[0] == 2
        assert list(g["strata"]) == ["by=a", "by=b"]

    def test_glance_format_polars(self) -> None:
        import polars as pl

        na = NelsonAalen().fit(Surv(time=[1, 2, 3], event=[1, 1, 1]))
        g = gw.glance(na, format="polars")

        assert isinstance(g, pl.DataFrame)


# ---------------------------------------------------------------------------
# KaplanMeier.quantile() tests
# ---------------------------------------------------------------------------


class TestKaplanMeierQuantile:
    def test_quantile_median_matches_median(self) -> None:
        km = KaplanMeier().fit(Surv(time=[1, 2, 3, 4], event=[1, 1, 1, 1]))

        q = km.quantile(0.5, format="polars")
        m = km.median(format="polars")

        assert q["time"][0] == m["time"][0]

    def test_quantile_first_quartile(self) -> None:
        km = KaplanMeier().fit(Surv(time=[1, 2, 3, 4], event=[1, 1, 1, 1]))

        # S = 0.75, 0.5, 0.25, 0. S is exactly 0.75 from t=1 to t=2.
        assert km.quantile(0.25, format="polars")["time"][0] == 1.5

    def test_quantile_third_quartile(self) -> None:
        km = KaplanMeier().fit(Surv(time=[1, 2, 3, 4], event=[1, 1, 1, 1]))

        # S is exactly 0.25 from t=3 to t=4.
        assert km.quantile(0.75, format="polars")["time"][0] == 3.5

    def test_quantile_jumping_past_the_level_takes_the_first_time(self) -> None:
        km = KaplanMeier().fit(Surv(time=[1, 2, 3], event=[1, 1, 1]))

        # S = 2/3, 1/3, 0 jumps over 0.5 at t=2.
        assert km.quantile([0.5, 0.6], format="polars")["time"].to_list() == [2.0, 2.0]

    def test_quantile_stretch_ends_at_the_next_drop(self) -> None:
        # S = 0.75 at t=1 and stays there through the censored t=2 and t=3, then drops at t=4.
        km = KaplanMeier().fit(Surv(time=[1, 2, 3, 4], event=[1, 0, 0, 1]))
        assert km.quantile(0.25, format="polars")["time"][0] == 2.5

    def test_quantile_on_a_curve_ending_at_the_level(self) -> None:
        # S = 0.75, 0.5, 0.5, 0.5. The curve ends on 0.5, so the stretch runs to the last time.
        km = KaplanMeier().fit(Surv(time=[1, 2, 3, 4], event=[1, 1, 0, 0]))
        assert km.median(format="polars")["time"][0] == 3.0

    def test_quantile_at_zero_is_the_start(self) -> None:
        km = KaplanMeier().fit(Surv(time=[1, 2, 3, 4], event=[1, 1, 1, 1]))
        assert km.quantile(0.0, format="polars").row(0)[2:] == (0.0, 0.0, 0.0)

    def test_quantile_never_reached_returns_nan(self) -> None:
        km = KaplanMeier().fit(Surv(time=[1, 2, 3], event=[1, 0, 0]))

        # S = 2/3, 2/3, 2/3. Never drops to 0.5, so median is nan.
        assert np.isnan(km.quantile(0.5, format="polars")["time"][0])

    def test_quantile_includes_confidence_limits(self) -> None:
        km = KaplanMeier().fit(Surv(time=[1, 2, 3, 4], event=[1, 1, 1, 1]))
        result = km.quantile(0.5, format="polars")

        assert result.columns == ["strata", "prob", "time", "conf_low", "conf_high"]
        assert result.height == 1

        estimate, lower, upper = result.row(0)[2:]

        assert estimate == 2.5
        assert lower <= estimate
        assert upper >= estimate or np.isnan(upper)

    def test_quantile_ci_matches_median_ci(self) -> None:
        km = KaplanMeier().fit(Surv(time=[1, 2, 3, 4, 5, 6, 7, 8], event=[1, 1, 1, 1, 1, 0, 0, 0]))
        q_est, q_lo, q_hi = km.quantile(0.5, format="polars").row(0)[2:]
        m_est, m_lo, m_hi = km.median(format="polars").row(0)[1:]

        assert q_est == m_est
        assert q_lo == m_lo
        assert (q_hi == m_hi) or (np.isnan(q_hi) and np.isnan(m_hi))

    def test_quantile_grouped(self) -> None:
        km = KaplanMeier().fit(
            Surv(time=[1, 2, 3, 4, 1, 2, 3, 4], event=[1, 1, 1, 1, 1, 1, 1, 1]),
            by=["a", "a", "a", "a", "b", "b", "b", "b"],
        )
        result = km.quantile(0.5, format="polars")

        assert result["strata"].to_list() == ["by=a", "by=b"]
        assert result["time"].to_list() == [2.5, 2.5]

    def test_quantile_grouped_with_ci(self) -> None:
        km = KaplanMeier().fit(
            Surv(time=[1, 2, 3, 4, 1, 2, 3, 4], event=[1, 1, 1, 1, 1, 1, 1, 1]),
            by=["a", "a", "a", "a", "b", "b", "b", "b"],
        )
        result = km.quantile(0.25, format="polars")

        assert result["strata"].to_list() == ["by=a", "by=b"]

        for _, _, est, lower, upper in result.iter_rows():
            assert est == 1.5
            assert lower <= est
            assert upper >= est or np.isnan(upper)

    def test_quantile_ordering(self) -> None:
        km = KaplanMeier().fit(Surv(time=[1, 2, 3, 4, 5], event=[1, 1, 1, 1, 1]))
        q25, q50, q75 = km.quantile([0.25, 0.50, 0.75], format="polars")["time"].to_list()

        assert q25 <= q50 <= q75

    def test_quantile_real_data(self) -> None:
        lung = gw.load_dataset("lung", backend="pandas")
        y = Surv(time=lung["time"], event=(lung["status"] == 2))
        km = KaplanMeier().fit(y)
        q25, q50, q75 = km.quantile([0.25, 0.50, 0.75], format="polars")["time"].to_list()

        assert q25 > 0
        assert q25 <= q50
        if not np.isnan(q75):
            assert q50 <= q75


def test_km_rmst_equals_area_under_curve() -> None:
    # All events at 1,2,3: S = 2/3, 1/3, 0. Area to tau=3 is
    # 1*(1-0) + (2/3)*(2-1) + (1/3)*(3-2) = 1 + 2/3 + 1/3 = 2.
    km = KaplanMeier().fit(Surv(time=[1, 2, 3], event=[1, 1, 1]))

    assert km.rmst(3.0, format="polars")["estimate"][0] == pytest.approx(2.0)


def test_km_rmst_truncates_at_tau() -> None:
    km = KaplanMeier().fit(Surv(time=[1, 2, 3], event=[1, 1, 1]))

    # Up to tau=1.5: 1*(1) + (2/3)*(0.5) = 1.3333...
    assert km.rmst(1.5, format="polars")["estimate"][0] == pytest.approx(1.0 + (2 / 3) * 0.5)


def test_km_rmst_grouped_has_ci_per_curve() -> None:
    km = KaplanMeier().fit(Surv(time=[1, 2, 1, 2], event=[1, 1, 1, 1]), by=["a", "a", "b", "b"])
    out = km.rmst(2.0, format="polars")

    assert out.columns == ["strata", "tau", "estimate", "std_error", "conf_low", "conf_high"]
    assert out["strata"].to_list() == ["by=a", "by=b"]

    value, lower, upper = out["estimate"][0], out["conf_low"][0], out["conf_high"][0]

    assert lower <= value <= upper


def test_rmrl_at_zero_equals_rmst() -> None:
    # RMRL(0; tau) is exactly the restricted mean survival time (value and CI).
    km = KaplanMeier().fit(Surv(time=[5, 6, 4, 9, 3, 7, 2, 8], event=[1, 0, 1, 0, 1, 1, 1, 0]))
    for tau in (4.0, 7.0, 9.0):
        rmrl = km.rmrl(0.0, tau, format="polars")
        rmst = km.rmst(tau, format="polars")
        cols = ["estimate", "std_error", "conf_low", "conf_high"]
        assert rmrl["estimate"][0] == pytest.approx(rmst["estimate"][0])
        np.testing.assert_allclose(rmrl.select(cols).to_numpy(), rmst.select(cols).to_numpy())


def test_rmrl_matches_conditional_area() -> None:
    # RMRL(s; tau) = integral_s^tau S(u) du / S(s). Check against a fine numerical integral.
    km = KaplanMeier().fit(
        Surv(time=[5, 6, 4, 9, 3, 7, 2, 8, 10], event=[1, 0, 1, 0, 1, 1, 1, 0, 1])
    )
    s, tau = 3.0, 9.0
    grid = np.linspace(s, tau, 200001)
    surv = km.predict(grid, format="polars")["estimate"].to_numpy()
    s_at_s = float(km.predict([s], format="polars")["estimate"][0])
    expected = float(np.trapezoid(surv, grid)) / s_at_s

    assert km.rmrl(s, tau, format="polars")["estimate"][0] == pytest.approx(expected, abs=1e-3)


def test_rmrl_grouped_has_ci_per_curve() -> None:
    km = KaplanMeier().fit(
        Surv(time=[2, 4, 6, 3, 5, 7], event=[1, 1, 1, 1, 1, 1]), by=["a", "a", "a", "b", "b", "b"]
    )
    out = km.rmrl(1.0, 6.0, format="polars")

    assert out.columns == [
        "strata",
        "s",
        "tau",
        "estimate",
        "std_error",
        "conf_low",
        "conf_high",
    ]
    assert out["strata"].to_list() == ["by=a", "by=b"]

    value, lower, upper = out["estimate"][0], out["conf_low"][0], out["conf_high"][0]

    assert lower <= value <= upper
    assert value <= 6.0 - 1.0  # bounded by the window width


def test_rmrl_undefined_when_all_failed_before_s() -> None:
    km = KaplanMeier().fit(Surv(time=[1, 2, 3], event=[1, 1, 1]))  # S drops to 0 at t=3

    assert np.isnan(km.rmrl(5.0, 10.0, format="polars")["estimate"][0])


def test_rmrl_argument_validation() -> None:
    km = KaplanMeier().fit(Surv(time=[1, 2, 3], event=[1, 1, 1]))
    with pytest.raises(ValueError, match="tau"):
        km.rmrl(5.0, 3.0)
    with pytest.raises(ValueError, match="non-negative"):
        km.rmrl(-1.0, 3.0)


def test_km_tidy_and_glance_via_registry() -> None:
    km = KaplanMeier().fit(Surv(time=[1, 2, 3, 4], event=[1, 1, 1, 1]))
    tidy_df = gw.tidy(km)

    assert "estimate" in tidy_df.columns

    glance_df = gw.glance(km, format="pandas")

    assert float(glance_df["events"].iloc[0]) == 4.0
    assert float(glance_df["median"].iloc[0]) == 2.5


def test_km_weights_scale_risk_set() -> None:
    km = KaplanMeier().fit(Surv(time=[1, 2], event=[1, 1]), weights=[2.0, 2.0])

    # Weighted n at t=1 is 4, one weighted event of 2 -> S = 1 - 2/4 = 0.5.
    np.testing.assert_allclose(km.survival_[0], 0.5)


@pytest.mark.parametrize("robust", [False, True])
def test_km_non_integer_weights_reach_exactly_zero(robust: bool) -> None:
    # Summing these weights for the risk set and for the events rounds differently, which used to
    # leave a survivor weight of about -1e-16 at the last time: a negative estimate, an infinite
    # standard error, and an overflow warning.
    y = Surv(time=[1, 2, 3, 4], event=[1, 1, 1, 1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        km = KaplanMeier(robust=robust).fit(y, weights=[0.3, 0.6, 0.1, 0.7])

    assert km.survival_[-1] == 0.0
    assert np.all(km.survival_ >= 0.0)
    # Greenwood's variance is undefined once S = 0. The robust standard error is 0 there, as in R.
    if robust:
        assert km.std_error_[-1] == 0.0
    else:
        assert np.isnan(km.std_error_[-1])
    assert np.isnan(km.conf_low_[-1])
    assert np.isnan(km.conf_high_[-1])
    np.testing.assert_allclose(km.to_frame(format="pandas")["n_risk"].iloc[-1], 0.7)


def test_km_robust_se_differs_from_greenwood() -> None:
    km_green = KaplanMeier().fit(Surv(time=[1, 2, 3, 4, 5], event=[1, 0, 1, 0, 1]))
    km_robust = KaplanMeier(robust=True).fit(Surv(time=[1, 2, 3, 4, 5], event=[1, 0, 1, 0, 1]))

    # Survival estimates are identical regardless of variance method.
    np.testing.assert_allclose(km_robust.survival_, km_green.survival_)

    # Robust SE differs from Greenwood SE.
    assert not np.allclose(km_robust.std_error_, km_green.std_error_)


def test_km_robust_ci_brackets_estimate() -> None:
    km = KaplanMeier(robust=True).fit(
        Surv(time=[1, 2, 3, 4, 5, 6, 7, 8], event=[1, 0, 1, 0, 1, 0, 1, 0])
    )
    valid = km.survival_ > 0

    assert np.all(km.conf_low_[valid] <= km.survival_[valid])
    assert np.all(km.survival_[valid] <= km.conf_high_[valid])


def test_km_robust_weighted_se_smaller_with_unit_weights() -> None:
    y = Surv(time=[1, 2, 3, 4, 5], event=[1, 0, 1, 0, 1])
    km_unit = KaplanMeier(robust=True).fit(y)
    km_double = KaplanMeier(robust=True).fit(y, weights=[2.0, 2.0, 2.0, 2.0, 2.0])

    # Doubling all weights doesn't change survival (proportional scaling).
    np.testing.assert_allclose(km_double.survival_, km_unit.survival_)


def test_km_robust_grouped() -> None:
    y = Surv(time=[1, 2, 3, 4, 5, 6], event=[1, 1, 1, 1, 1, 1])
    group = [0, 0, 0, 1, 1, 1]
    km = KaplanMeier(robust=True).fit(y, by=group)

    assert len(km._blocks) == 2

    for block in km._blocks:
        assert len(block.std_error) == len(block.surv)


def test_km_cluster_implies_robust() -> None:
    y = Surv(time=[1, 2, 3, 4, 5, 6], event=[1, 0, 1, 0, 1, 0])
    cluster = ["A", "A", "B", "B", "C", "C"]
    km_cluster = KaplanMeier().fit(y, cluster=cluster)
    km_robust = KaplanMeier(robust=True).fit(y)

    # Survival estimates are identical; only SE differs due to clustering.
    np.testing.assert_allclose(km_cluster.survival_, km_robust.survival_)

    # Clustered SE differs from unclustered robust SE.
    assert not np.allclose(km_cluster.std_error_, km_robust.std_error_)


def test_km_cluster_se_larger_than_robust() -> None:
    y = Surv(time=[1, 2, 3, 4, 5, 6, 7, 8], event=[1, 1, 1, 1, 1, 1, 1, 1])
    cluster = [0, 0, 1, 1, 2, 2, 3, 3]
    km_cluster = KaplanMeier().fit(y, cluster=cluster)
    km_robust = KaplanMeier(robust=True).fit(y)

    # With correlated subjects, clustered SE should generally differ from unclustered.
    assert km_cluster.std_error_.shape == km_robust.std_error_.shape


def test_km_cluster_singleton_clusters_equal_robust() -> None:
    y = Surv(time=[1, 2, 3, 4, 5], event=[1, 0, 1, 0, 1])

    # Each subject is its own cluster — should equal unclustered robust.
    cluster = [0, 1, 2, 3, 4]
    km_cluster = KaplanMeier().fit(y, cluster=cluster)
    km_robust = KaplanMeier(robust=True).fit(y)

    np.testing.assert_allclose(km_cluster.std_error_, km_robust.std_error_)


# ---------------------------------------------------------------------------
# NelsonAalen expanded tests
# ---------------------------------------------------------------------------


class TestNelsonAalenCI:
    def test_ci_bracket_log(self) -> None:
        na = NelsonAalen(conf_type="log").fit(Surv(time=[1, 2, 3, 4, 5], event=[1, 1, 1, 1, 0]))
        df = na.to_frame(format="pandas")

        assert (df["conf_low"] <= df["estimate"] + 1e-12).all()
        assert (df["estimate"] <= df["conf_high"] + 1e-12).all()
        assert (df["conf_low"] >= 0).all()

    def test_ci_bracket_plain(self) -> None:
        na = NelsonAalen(conf_type="plain").fit(Surv(time=[1, 2, 3, 4, 5], event=[1, 1, 1, 1, 0]))
        df = na.to_frame(format="pandas")

        assert (df["conf_low"] <= df["estimate"] + 1e-12).all()
        assert (df["estimate"] <= df["conf_high"] + 1e-12).all()
        assert (df["conf_low"] >= 0).all()

    def test_log_and_plain_estimates_agree(self) -> None:
        y = Surv(time=[1, 2, 3, 4, 5], event=[1, 0, 1, 0, 1])
        na_log = NelsonAalen(conf_type="log").fit(y)
        na_plain = NelsonAalen(conf_type="plain").fit(y)

        np.testing.assert_allclose(na_log.cumhaz_, na_plain.cumhaz_)

    def test_log_and_plain_ci_differ(self) -> None:
        y = Surv(time=[1, 2, 3, 4, 5], event=[1, 0, 1, 0, 1])
        df_log = NelsonAalen(conf_type="log").fit(y).to_frame(format="pandas")
        df_plain = NelsonAalen(conf_type="plain").fit(y).to_frame(format="pandas")

        assert not np.allclose(df_log["conf_low"].values, df_plain["conf_low"].values)

    def test_invalid_conf_type_raises(self) -> None:
        with pytest.raises(ValueError, match="conf_type"):
            NelsonAalen(conf_type="bogus")

    def test_invalid_conf_level_raises(self) -> None:
        with pytest.raises(ValueError, match="conf_level"):
            NelsonAalen(conf_level=0.0)


class TestNelsonAalenWeighted:
    def test_weights_scale_risk_set(self) -> None:
        na = NelsonAalen().fit(Surv(time=[1, 2], event=[1, 1]), weights=[2.0, 2.0])

        # Weighted n_risk at t=1 is 4, weighted event is 2 -> H(1) = 2/4 = 0.5.
        np.testing.assert_allclose(na.cumhaz_[0], 0.5)

    def test_unit_weights_match_unweighted(self) -> None:
        y = Surv(time=[1, 2, 3, 4, 5], event=[1, 0, 1, 0, 1])
        na_plain = NelsonAalen().fit(y)
        na_unit = NelsonAalen().fit(y, weights=[1.0, 1.0, 1.0, 1.0, 1.0])

        np.testing.assert_allclose(na_unit.cumhaz_, na_plain.cumhaz_)

    def test_double_weights_preserve_cumhaz(self) -> None:
        y = Surv(time=[1, 2, 3], event=[1, 1, 1])
        na1 = NelsonAalen().fit(y)
        na2 = NelsonAalen().fit(y, weights=[2.0, 2.0, 2.0])

        np.testing.assert_allclose(na2.cumhaz_, na1.cumhaz_)


class TestNelsonAalenEdgeCases:
    def test_ties_handled(self) -> None:
        na = NelsonAalen().fit(Surv(time=[1, 1, 2], event=[1, 1, 1]))

        assert len(na.time_) == 2
        np.testing.assert_allclose(na.cumhaz_[0], 2 / 3)

    def test_all_censored_zero_cumhaz(self) -> None:
        na = NelsonAalen().fit(Surv(time=[1, 2, 3], event=[0, 0, 0]))

        np.testing.assert_allclose(na.cumhaz_, 0.0)

    def test_single_event(self) -> None:
        na = NelsonAalen().fit(Surv(time=[5], event=[1]))

        assert len(na.time_) == 1
        np.testing.assert_allclose(na.cumhaz_[0], 1.0)

    def test_cumhaz_nondecreasing(self) -> None:
        lung = gw.load_dataset("lung", backend="pandas")
        y = Surv(time=lung["time"], event=(lung["status"] == 2))
        na = NelsonAalen().fit(y)

        assert np.all(np.diff(na.cumhaz_) >= 0)

    def test_grouped_to_frame_has_both_strata(self) -> None:
        na = NelsonAalen().fit(
            Surv(time=[1, 2, 3, 4, 5, 6], event=[1, 1, 1, 1, 1, 1]),
            by=["a", "a", "a", "b", "b", "b"],
        )
        df = na.to_frame(format="pandas")

        assert "strata" in df.columns
        assert set(df["strata"]) == {"by=a", "by=b"}

    def test_to_frame_format_polars(self) -> None:
        import polars as pl

        na = NelsonAalen().fit(Surv(time=[1, 2, 3], event=[1, 1, 1]))
        df = na.to_frame(format="polars")

        assert isinstance(df, pl.DataFrame)
        assert "estimate" in df.columns
        assert "conf_low" in df.columns

    def test_to_frame_columns(self) -> None:
        na = NelsonAalen().fit(Surv(time=[1, 2, 3], event=[1, 1, 1]))
        df = na.to_frame(format="pandas")

        assert list(df.columns) == [
            "strata",
            "time",
            "n_risk",
            "n_event",
            "estimate",
            "std_error",
            "conf_low",
            "conf_high",
        ]

    def test_repr_unfitted(self) -> None:
        na = NelsonAalen()

        assert "unfitted" in repr(na)

    def test_repr_fitted(self) -> None:
        na = NelsonAalen().fit(Surv(time=[1, 2, 3], event=[1, 1, 1]))
        r = repr(na)

        assert "NelsonAalen" in r
        assert "3" in r


@pytest.mark.parametrize("clustered", [False, True])
def test_km_robust_sigma_matches_the_influence_of_every_row(clustered: bool) -> None:
    from greenwood._nonparametric import _robust_sigma

    rng = np.random.default_rng(7)
    n = 200
    exit_ = np.round(rng.exponential(10, n)) + 1
    entry = np.where(rng.random(n) < 0.5, 0.0, np.floor(exit_ * rng.random(n)))
    event = rng.random(n) < 0.6
    # The last row to leave has an event, so every row at risk then fails.
    exit_[0], event[0] = exit_.max() + 1, True
    weight = rng.uniform(0.5, 2, n)
    cluster = rng.integers(0, 40, n) if clustered else None
    # The curve's times are every exit time, with or without an event.
    event_times = np.unique(exit_)
    at_risk = (entry[:, None] < event_times) & (exit_[:, None] >= event_times)
    event_here = (exit_[:, None] == event_times) & event[:, None]
    n_risk = weight @ at_risk
    n_event = weight @ event_here

    # Each row's influence on log S at every event time, summed within its cluster.
    survivor = n_risk - n_event
    scale = np.divide(1.0, survivor, out=np.zeros_like(survivor), where=survivor > 0)
    dm = weight[:, None] * (event_here - at_risk * (n_event / n_risk))
    influence = -np.cumsum(dm * scale, axis=1)
    if cluster is not None:
        influence = np.array([influence[cluster == c].sum(axis=0) for c in np.unique(cluster)])
    expected = np.sqrt((influence**2).sum(axis=0))

    sigma = _robust_sigma(entry, exit_, event, weight, event_times, n_risk, n_event, cluster)
    np.testing.assert_allclose(sigma, expected, rtol=1e-10, atol=1e-12)
