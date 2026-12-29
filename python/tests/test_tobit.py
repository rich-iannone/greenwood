"""Tobit regression for a response censored at a lower limit, an upper limit, or both."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest

import greenwood as gw

from ._r_parity import assert_allclose_to_r, load_fixture


def _camis() -> pl.DataFrame:
    return pl.DataFrame(load_fixture("tobit")["camis_data"], strict=False)


def _sim() -> pl.DataFrame:
    return pl.DataFrame(load_fixture("tobit")["sim_data"], strict=False)


def _newdata() -> pl.DataFrame:
    return pl.DataFrame(load_fixture("tobit")["newdata"], strict=False)


def _check(fit: gw.Tobit, want: dict[str, Any], label: str) -> None:
    assert_allclose_to_r(fit.coef_, want["coef"], what=f"{label} coef")
    assert_allclose_to_r(fit.std_error_, want["std_error"], what=f"{label} se")
    assert_allclose_to_r(fit.z_, want["statistic"], what=f"{label} z")
    assert_allclose_to_r(fit.p_value_, want["p_value"], what=f"{label} p")
    assert_allclose_to_r(fit.conf_low_, want["conf_low"], what=f"{label} conf_low")
    assert_allclose_to_r(fit.conf_high_, want["conf_high"], what=f"{label} conf_high")
    assert_allclose_to_r(fit.scale_, want["scale"], what=f"{label} scale")
    assert_allclose_to_r(fit.log_scale_se_, want["log_scale_se"], what=f"{label} se(log scale)")
    # The variance is symmetric, so its row order doesn't matter.
    vcov = np.asarray(want["vcov"], dtype=float).ravel()
    assert_allclose_to_r(fit.vcov_.ravel(), vcov.tolist(), what=f"{label} vcov")
    assert_allclose_to_r(fit.loglik_, want["loglik"], what=f"{label} loglik")
    assert_allclose_to_r(fit.predict(), want["lp"], what=f"{label} lp")
    assert_allclose_to_r(fit.predict(type="mean"), want["fitted_mean"], what=f"{label} mean")
    assert fit.n_ == want["n"]
    assert fit.n_left_ == want["n_left"]
    assert fit.n_right_ == want["n_right"]
    assert fit.n_uncensored_ == want["n_uncensored"]


# -- R parity ------------------------------------------------------------------------------------


@pytest.mark.rparity
def test_camis_example_matches_r() -> None:
    fixture = load_fixture("tobit")
    fit = gw.Tobit(left=8.0).fit("Y ~ ARM", data=_camis())
    _check(fit, fixture["camis"], "camis")
    arms = pl.DataFrame({"ARM": ["A", "B"]})
    assert_allclose_to_r(fit.predict(arms), fixture["camis"]["predict_lp"], what="lp")
    assert_allclose_to_r(
        fit.predict(arms, type="mean"), fixture["camis"]["predict_mean"], what="mean"
    )
    # The published CAMIS results.
    assert fit.coef_[1] == pytest.approx(1.8225, abs=5e-5)
    assert fit.std_error_[1] == pytest.approx(0.8061, abs=5e-5)
    assert np.log(fit.scale_) == pytest.approx(0.5491, abs=5e-5)


@pytest.mark.rparity
def test_camis_intercept_only_matches_r() -> None:
    fit = gw.Tobit(left=8.0).fit("Y ~ 1", data=_camis())
    _check(fit, load_fixture("tobit")["camis_null"], "camis null")
    assert fit.term_names_ == ["(Intercept)"]
    same = gw.Tobit(left=8.0).fit("Y", data=_camis())
    np.testing.assert_array_equal(same.coef_, fit.coef_)


@pytest.mark.rparity
@pytest.mark.parametrize("dist", ["gaussian", "logistic"])
def test_two_limits_match_r(dist: str) -> None:
    want = load_fixture("tobit")["sim_both"][dist]
    fit = gw.Tobit(left=8.0, right=13.0, dist=dist).fit("y_both ~ arm + x", data=_sim())
    _check(fit, want, dist)
    assert_allclose_to_r(fit.predict(_newdata()), want["predict_lp"], what=f"{dist} new lp")
    assert_allclose_to_r(
        fit.predict(_newdata(), type="mean"), want["predict_mean"], what=f"{dist} new mean"
    )


@pytest.mark.rparity
def test_weights_match_r() -> None:
    fit = gw.Tobit(left=8.0, right=13.0).fit("y_both ~ arm + x", data=_sim(), weights="w")
    _check(fit, load_fixture("tobit")["sim_weights"], "weights")


@pytest.mark.rparity
def test_upper_limit_only_matches_r() -> None:
    want = load_fixture("tobit")["sim_right"]
    fit = gw.Tobit(left=-np.inf, right=12.0).fit("y_right ~ arm + x", data=_sim())
    _check(fit, want, "right")
    assert_allclose_to_r(fit.predict(_newdata(), type="mean"), want["predict_mean"], what="mean")


@pytest.mark.rparity
def test_gaussian_fits_match_censreg() -> None:
    fixture = load_fixture("tobit")
    fits = {
        "camis": gw.Tobit(left=8.0).fit("Y ~ ARM", data=_camis()),
        "camis_null": gw.Tobit(left=8.0).fit("Y ~ 1", data=_camis()),
        "sim_right": gw.Tobit(left=-np.inf, right=12.0).fit("y_right ~ arm + x", data=_sim()),
    }
    wants = {name: fixture[name]["censreg"] for name in fits}
    fits["sim_both"] = gw.Tobit(left=8.0, right=13.0).fit("y_both ~ arm + x", data=_sim())
    wants["sim_both"] = fixture["sim_both"]["gaussian"]["censreg"]
    for name, fit in fits.items():
        # censReg stops a little short of the maximum, so it agrees to about 1e-8.
        want = wants[name]
        estimates = np.append(fit.coef_, np.log(fit.scale_))
        np.testing.assert_allclose(estimates, want["coef"], rtol=1e-7, atol=1e-7)
        np.testing.assert_allclose(
            np.append(fit.std_error_, fit.log_scale_se_), want["std_error"], rtol=1e-6
        )
        assert fit.loglik_ == pytest.approx(want["loglik"], abs=1e-9)


# -- Behavior ------------------------------------------------------------------------------------


def test_response_forms_agree() -> None:
    df = _sim()
    by_formula = gw.Tobit(left=8.0, right=13.0).fit("y_both ~ x", data=df)
    by_name = gw.Tobit(left=8.0, right=13.0).fit("y_both", covariates="x", data=df)
    by_list = gw.Tobit(left=8.0, right=13.0).fit("y_both", covariates=["x"], data=df)
    by_array = gw.Tobit(left=8.0, right=13.0).fit(
        df["y_both"].to_numpy(), covariates=df["x"].to_numpy()[:, None]
    )
    by_pandas = gw.Tobit(left=8.0, right=13.0).fit("y_both ~ x", data=df.to_pandas())
    for other in (by_name, by_list, by_array, by_pandas):
        np.testing.assert_allclose(other.coef_, by_formula.coef_, rtol=1e-12)
        assert other.loglik_ == pytest.approx(by_formula.loglik_, rel=1e-12)
    assert by_list.term_names_ == ["(Intercept)", "x"]
    assert by_array.term_names_ == ["(Intercept)", "x0"]


def test_integer_weights_equal_repeated_rows() -> None:
    df = _sim().head(40)
    w = np.tile([1, 2, 3, 1], 10)
    weighted = gw.Tobit(left=8.0, right=13.0).fit("y_both ~ x", data=df, weights=w)
    repeated = gw.Tobit(left=8.0, right=13.0).fit(
        "y_both ~ x", data=df[np.repeat(np.arange(40), w).tolist()]
    )
    np.testing.assert_allclose(weighted.coef_, repeated.coef_, rtol=1e-10)
    np.testing.assert_allclose(weighted.std_error_, repeated.std_error_, rtol=1e-10)
    assert weighted.loglik_ == pytest.approx(repeated.loglik_, rel=1e-12)


def test_no_censoring_is_least_squares() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(size=50)
    y = 2.0 + 0.5 * x + rng.normal(size=50)
    fit = gw.Tobit(left=-np.inf).fit(y, covariates=x[:, None])
    design = np.column_stack([np.ones(50), x])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    np.testing.assert_allclose(fit.coef_, beta, rtol=1e-10)
    # The maximum likelihood scale divides by n.
    resid = y - design @ beta
    assert fit.scale_ == pytest.approx(np.sqrt(np.mean(resid**2)), rel=1e-10)
    assert fit.n_left_ == 0
    assert fit.n_right_ == 0
    np.testing.assert_allclose(fit.predict(type="mean"), fit.predict(), rtol=1e-12)


def test_values_beyond_the_limits_are_censored_at_them() -> None:
    df = _camis().with_columns(
        pl.when(pl.col("Y") <= 8.0).then(5.0).otherwise(pl.col("Y")).alias("Y")
    )
    assert df["Y"].min() == 5.0
    moved = gw.Tobit(left=8.0).fit("Y ~ ARM", data=df)
    fit = gw.Tobit(left=8.0).fit("Y ~ ARM", data=_camis())
    np.testing.assert_allclose(moved.coef_, fit.coef_, rtol=1e-12)


def test_missing_rows_are_dropped() -> None:
    df = _camis().to_pandas()
    df.loc[[2, 15], "Y"] = np.nan
    fit = gw.Tobit(left=8.0).fit("Y ~ ARM", data=df)
    assert fit.n_ == 18
    assert fit.n_dropped_ == 2
    assert "2 observations deleted" in repr(fit)
    complete = gw.Tobit(left=8.0).fit("Y ~ ARM", data=df.dropna())
    np.testing.assert_allclose(fit.coef_, complete.coef_, rtol=1e-12)


def test_to_frame_tidy_and_glance() -> None:
    fit = gw.Tobit(left=8.0).fit("Y ~ ARM", data=_camis())
    table = fit.to_frame(format="pandas")
    assert isinstance(table, pd.DataFrame)
    assert list(table.columns) == [
        "term",
        "estimate",
        "std_error",
        "statistic",
        "p_value",
        "conf_low",
        "conf_high",
    ]
    assert list(table["term"]) == fit.term_names_
    assert isinstance(gw.tidy(fit, format="polars"), pl.DataFrame)
    glance = gw.glance(fit, format="pandas")
    assert glance["n_left"].item() == 5
    assert glance["aic"].item() == pytest.approx(-2.0 * fit.loglik_ + 6.0)
    assert glance["bic"].item() == pytest.approx(-2.0 * fit.loglik_ + 3.0 * np.log(20))


def test_conf_level() -> None:
    fit = gw.Tobit(left=8.0, conf_level=0.9).fit("Y ~ ARM", data=_camis())
    half = fit.conf_high_ - fit.coef_
    np.testing.assert_allclose(half, 1.6448536269514722 * fit.std_error_, rtol=1e-12)


def test_logistic_mean_handles_far_tails() -> None:
    fit = gw.Tobit(left=8.0, right=13.0, dist="logistic").fit("y_both ~ arm + x", data=_sim())
    far = pl.DataFrame({"arm": ["A", "A"], "x": [-60.0, 60.0]})
    np.testing.assert_allclose(fit.predict(far, type="mean"), [8.0, 13.0], rtol=1e-12)


def test_repr() -> None:
    assert "<unfitted>" in repr(gw.Tobit())
    text = repr(gw.Tobit(left=8.0).fit("Y ~ ARM", data=_camis()))
    assert "Tobit (censored regression" in text
    assert "5 left-censored, 15 uncensored, 0 right-censored" in text


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"dist": "weibull"}, "dist"),
        ({"left": 5.0, "right": 5.0}, "below"),
        ({"left": np.nan}, "below"),
        ({"conf_level": 1.0}, "conf_level"),
    ],
)
def test_invalid_options(options: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        gw.Tobit(**options)


def test_invalid_inputs() -> None:
    df = _camis()
    with pytest.raises(ValueError, match="not both"):
        gw.Tobit(left=8.0).fit("Y ~ ARM", covariates="ARM", data=df)
    with pytest.raises(ValueError, match="no response"):
        gw.Tobit(left=8.0).fit("~ ARM", data=df)
    with pytest.raises(ValueError, match="numeric"):
        gw.Tobit(left=8.0).fit("ARM", data=df)
    with pytest.raises(ValueError, match="data"):
        gw.Tobit(left=8.0).fit("Y")
    with pytest.raises(ValueError, match="non-negative"):
        gw.Tobit(left=8.0).fit("Y ~ ARM", data=df, weights=-np.ones(20))
    with pytest.raises(ValueError, match="one value per row"):
        gw.Tobit(left=8.0).fit("Y ~ ARM", data=df, weights=np.ones(3))
    with pytest.raises(ValueError, match="between the limits"):
        gw.Tobit(left=20.0).fit("Y ~ ARM", data=df)
    with pytest.raises(ValueError, match="type"):
        gw.Tobit(left=8.0).fit("Y ~ ARM", data=df).predict(type="median")
    with pytest.raises(RuntimeError, match="fit"):
        gw.Tobit().predict()
