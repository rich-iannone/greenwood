"""Tests for `RateTable` and `person_years()`. The R-parity checks are in test_r_parity.py."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import greenwood as gw
from greenwood import Surv


def _two_rates() -> gw.RateTable:
    # A rate of 0.01 per year before age 70 and 0.1 from 70 on.
    return gw.RateTable({"age": [0, 70], "rate": [0.01, 0.1]}, age="age")


def test_follow_up_is_split_where_the_rate_changes() -> None:
    # Followed from 68.5 to 71.5: 1.5 years at each rate.
    out = gw.person_years(Surv([3.0], [1]), age=[68.5], rates=_two_rates(), format="pandas")
    assert list(out.columns) == [
        "strata",
        "n",
        "person_years",
        "n_event",
        "expected",
        "ratio",
        "conf_low",
        "conf_high",
        "p_value",
    ]
    assert out["strata"].tolist() == ["all"]
    np.testing.assert_allclose(out["person_years"], [3.0])
    np.testing.assert_allclose(out["expected"], [1.5 * 0.01 + 1.5 * 0.1])
    np.testing.assert_allclose(out["ratio"], [1 / (1.5 * 0.11)])


def test_scale_converts_follow_up_to_the_rate_unit() -> None:
    years = gw.person_years(Surv([3.0], [0]), age=[68.5], rates=_two_rates(), format="pandas")
    months = gw.person_years(
        Surv([36.0], [0]), age=[68.5], rates=_two_rates(), scale=12, format="pandas"
    )
    np.testing.assert_allclose(months["person_years"], years["person_years"])
    np.testing.assert_allclose(months["expected"], years["expected"])


def test_age_and_year_both_advance() -> None:
    rates = gw.RateTable(
        {
            "age": [0, 0, 50, 50],
            "year": [2000, 2010, 2000, 2010],
            "rate": [1.0, 2.0, 10.0, 20.0],
        },
        age="age",
        year="year",
    )
    # From age 48 in 2007 to age 52 in 2011: ages below 50 until 2009, then 50 and up, with the
    # year passing 2010 at 2010.
    out = gw.person_years(Surv([4.0], [0]), age=[48.0], year=[2007.0], rates=rates, format="pandas")
    np.testing.assert_allclose(out["expected"], [2 * 1.0 + 1 * 10.0 + 1 * 20.0])


def test_probability_rates_are_turned_into_hazards() -> None:
    us = gw.load_dataset("us_mortality", backend="pandas")
    hazard = gw.RateTable(us, age="age", year="year")
    q = us.assign(rate=-np.expm1(-us["rate"]))
    probability = gw.RateTable(q, age="age", year="year", type="probability")
    np.testing.assert_allclose(probability.rates, hazard.rates, rtol=1e-12)


def test_bands_and_cells() -> None:
    y = Surv([2.0, 4.0, 1.0], [1, 0, 1])
    out = gw.person_years(
        y, by=["a", "a", "b"], age=[58.0, 65.0, 61.0], age_breaks=[50, 60, 70], format="pandas"
    )
    assert out["strata"].tolist() == ["by=a", "by=a", "by=b", "by=b"]
    assert out["age_start"].tolist() == [50.0, 60.0, 50.0, 60.0]
    np.testing.assert_allclose(out["person_years"], [2.0, 4.0, 0.0, 1.0])
    np.testing.assert_allclose(out["n_event"], [1.0, 0.0, 0.0, 1.0])
    assert out["n"].tolist() == [1, 1, 0, 1]
    # An empty cell is still a row, with no ratio.
    with_rates = gw.person_years(
        y,
        by=["a", "a", "b"],
        age=[58.0, 65.0, 61.0],
        age_breaks=[50, 60, 70],
        rates=_two_rates(),
        format="pandas",
    )
    assert np.isnan(with_rates[["ratio", "conf_low", "conf_high", "p_value"]].iloc[2]).all()


def test_an_event_at_a_boundary_counts_where_the_time_was_spent() -> None:
    # Followed from 69 to exactly 70.
    out = gw.person_years(Surv([1.0], [1]), age=[69.0], age_breaks=[60, 70, 80], format="pandas")
    np.testing.assert_allclose(out["n_event"], [1.0, 0.0])
    np.testing.assert_allclose(out["person_years"], [1.0, 0.0])


def test_an_event_without_follow_up_counts_where_it_happens() -> None:
    out = gw.person_years(Surv([0.0], [1]), age=[65.0], age_breaks=[60, 70, 80], format="pandas")
    np.testing.assert_allclose(out["n_event"], [1.0, 0.0])
    assert out["n"].tolist() == [0, 0]


def test_time_outside_the_bands_is_left_out_with_a_warning() -> None:
    y = Surv([10.0], [0])
    with pytest.warns(UserWarning, match="5 person-years"):
        out = gw.person_years(y, age=[55.0], age_breaks=[60, 70], format="pandas")
    np.testing.assert_allclose(out["person_years"], [5.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = gw.person_years(y, age=[55.0], age_breaks=[-np.inf, 60, np.inf], format="pandas")
    np.testing.assert_allclose(out["person_years"], [5.0, 5.0])


def test_weights_scale_time_events_and_expected() -> None:
    y = Surv([3.0, 2.0], [1, 0])
    plain = gw.person_years(y, age=[68.5, 60.0], rates=_two_rates(), format="pandas")
    doubled = gw.person_years(
        y, age=[68.5, 60.0], rates=_two_rates(), weights=[2.0, 2.0], format="pandas"
    )
    for column in ("person_years", "n_event", "expected"):
        np.testing.assert_allclose(doubled[column], 2 * plain[column])
    assert doubled["n"].tolist() == plain["n"].tolist()


def test_counting_rows_start_at_their_entry_time() -> None:
    # Age is at time 0, so the row (1, 3] runs from 69.5 to 71.5.
    out = gw.person_years(
        Surv([1.0], [3.0], [0]), age=[68.5], age_breaks=[60, 70, 80], format="pandas"
    )
    np.testing.assert_allclose(out["person_years"], [0.5, 1.5])


def test_a_constant_rate_and_fixed_dimensions() -> None:
    constant = gw.RateTable({"rate": [0.2]})
    out = gw.person_years(Surv([1.0, 4.0], [1, 1]), rates=constant, format="pandas")
    np.testing.assert_allclose(out["expected"], [1.0])
    np.testing.assert_allclose(out["ratio"], [2.0])

    by_sex = gw.RateTable({"sex": ["F", "M"], "rate": [0.1, 0.3]})
    data = pd.DataFrame({"time": [2.0, 2.0], "status": [0, 1], "sex": ["M", "F"]})
    out = gw.person_years("Surv(time, status)", rates=by_sex, data=data, format="pandas")
    np.testing.assert_allclose(out["expected"], [0.8])


def test_the_exact_poisson_test() -> None:
    from scipy.stats import poisson

    from greenwood._person_years import _poisson_test

    assert _poisson_test(5.0, 5.0) == 1.0
    # Symmetric enough to check by hand: every count as or less likely than 0, against a mean of 1.
    p = _poisson_test(0.0, 1.0)
    pmf = poisson.pmf(np.arange(60), 1.0)
    np.testing.assert_allclose(p, pmf[pmf <= pmf[0] * (1 + 1e-7)].sum())


def test_formats() -> None:
    y = Surv([3.0, 2.0], [1, 0])
    polars = gw.person_years(y, age=[68.5, 60.0], rates=_two_rates(), format="polars")
    arrow = gw.person_years(y, age=[68.5, 60.0], rates=_two_rates(), format="pyarrow")
    assert polars.columns == arrow.column_names
    assert polars["n"].dtype.is_integer()


def test_rate_table_repr_and_shape() -> None:
    us = gw.RateTable(gw.load_dataset("us_mortality", backend="polars"), age="age", year="year")
    assert us.dimensions == ("year", "sex", "age")
    assert us.shape == (81, 2, 110)
    text = repr(us)
    assert "17820 rates" in text
    assert "sex: female, male" in text


def test_rate_table_checks() -> None:
    with pytest.raises(ValueError, match="one row for each combination"):
        gw.RateTable(
            {"age": [0, 0, 50], "sex": ["F", "M", "F"], "rate": [1.0, 1.0, 1.0]}, age="age"
        )
    with pytest.raises(ValueError, match="one row for each combination"):
        gw.RateTable({"age": [0, 0], "rate": [1.0, 2.0]}, age="age")
    with pytest.raises(ValueError, match="less than 1"):
        gw.RateTable({"age": [0], "rate": [1.0]}, age="age", type="probability")
    with pytest.raises(ValueError, match="non-negative"):
        gw.RateTable({"age": [0], "rate": [-1.0]}, age="age")
    with pytest.raises(ValueError, match="type"):
        gw.RateTable({"rate": [1.0]}, type="odds")
    with pytest.raises(KeyError, match="age="):
        gw.RateTable({"rate": [1.0]}, age="age")
    with pytest.raises(ValueError, match="numeric"):
        gw.RateTable({"age": ["a"], "rate": [1.0]}, age="age")


def test_person_years_checks() -> None:
    y = Surv([1.0, 2.0], [1, 0])
    with pytest.raises(ValueError, match="needs `age=`"):
        gw.person_years(y, age_breaks=[0, 10])
    with pytest.raises(ValueError, match="needs `age=`"):
        gw.person_years(y, rates=_two_rates())
    with pytest.raises(ValueError, match="needs `year=`"):
        gw.person_years(y, year_breaks=[2000, 2010])
    with pytest.raises(ValueError, match="strictly increasing"):
        gw.person_years(y, age=[1, 2], age_breaks=[10, 0])
    with pytest.raises(ValueError, match="scale"):
        gw.person_years(y, scale=0)
    with pytest.raises(TypeError, match="RateTable"):
        gw.person_years(y, rates={"rate": [1.0]})  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="needs `data=`"):
        gw.person_years(y, rates=gw.RateTable({"sex": ["F", "M"], "rate": [0.1, 0.3]}))
    with pytest.raises(ValueError, match="isn't in the rate table"):
        gw.person_years(
            "Surv(time, status)",
            rates=gw.RateTable({"sex": ["female", "male"], "rate": [0.1, 0.3]}),
            data=pd.DataFrame({"time": [1.0], "status": [1], "sex": ["F"]}),
        )
    with pytest.raises(ValueError, match="right-censored or counting"):
        gw.person_years(Surv([1.0, 2.0], time2=[2.0, np.inf], type="interval2"))
