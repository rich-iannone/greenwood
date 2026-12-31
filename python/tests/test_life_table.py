"""Tests for `life_table()`. The R-parity checks are in test_r_parity.py."""

from __future__ import annotations

import numpy as np
import pytest

import greenwood as gw
from greenwood import Surv

COLUMNS = [
    "strata",
    "start",
    "end",
    "n_enter",
    "n_censor",
    "n_event",
    "n_risk",
    "prob_event",
    "estimate",
    "std_error",
    "conf_low",
    "conf_high",
    "density",
    "density_std_error",
    "hazard",
    "hazard_std_error",
]


def _lung() -> Surv:
    lung = gw.load_dataset("lung", backend="pandas")
    return Surv(lung["time"].to_numpy(), lung["status"].to_numpy() == 2)


def test_layout_is_the_same_in_every_format() -> None:
    y = _lung()
    pandas = gw.life_table(y, breaks=[0, 200, 400], format="pandas")
    assert list(pandas.columns) == COLUMNS
    assert pandas["strata"].tolist() == ["all"] * 3
    assert pandas["end"].tolist() == [200.0, 400.0, np.inf]
    polars = gw.life_table(y, breaks=[0, 200, 400], format="polars")
    arrow = gw.life_table(y, breaks=[0, 200, 400], format="pyarrow")
    assert polars.columns == COLUMNS
    assert arrow.column_names == COLUMNS
    np.testing.assert_array_equal(polars["estimate"].to_numpy(), pandas["estimate"].to_numpy())


def test_counts_add_up_and_the_last_interval_has_no_rates() -> None:
    y = _lung()
    out = gw.life_table(y, breaks=range(0, 1001, 100), format="pandas")
    assert out["n_enter"].iloc[0] == y.n
    assert out["n_event"].sum() == y.event.sum()
    assert out["n_event"].sum() + out["n_censor"].sum() == y.n
    np.testing.assert_allclose(out["n_risk"], out["n_enter"] - out["n_censor"] / 2)
    np.testing.assert_allclose(
        out["n_enter"].iloc[1:].to_numpy(),
        (out["n_enter"] - out["n_event"] - out["n_censor"]).iloc[:-1].to_numpy(),
    )
    last = out.iloc[-1]
    assert np.isnan([last["density"], last["hazard"], last["hazard_std_error"]]).all()
    assert out["estimate"].iloc[0] == 1.0
    assert out["std_error"].iloc[0] == 0.0


def test_without_censoring_it_is_the_empirical_survival() -> None:
    # With no withdrawals, survival to the start of each interval is the share still event-free.
    time = np.array([1.0, 2.5, 2.5, 4.0, 6.0, 7.5, 9.0, 12.0])
    out = gw.life_table(Surv(time, np.ones(8)), breaks=[0, 2, 5, 8], format="pandas")
    np.testing.assert_allclose(out["estimate"], [1.0, 7 / 8, 4 / 8, 2 / 8])
    np.testing.assert_allclose(out["prob_event"], [1 / 8, 3 / 7, 2 / 4, 2 / 2])


def test_whole_number_weights_match_repeated_rows() -> None:
    time = np.array([3.0, 5.0, 8.0, 11.0, 14.0, 20.0])
    event = np.array([1, 0, 1, 1, 0, 1])
    counts = np.array([2, 1, 3, 1, 2, 1])
    weighted = gw.life_table(Surv(time, event), breaks=[0, 6, 12], weights=counts, format="pandas")
    repeated = gw.life_table(
        Surv(np.repeat(time, counts), np.repeat(event, counts)), breaks=[0, 6, 12], format="pandas"
    )
    for column in COLUMNS[1:]:
        np.testing.assert_allclose(weighted[column], repeated[column], equal_nan=True)


def test_groups_come_in_order() -> None:
    lung = gw.load_dataset("lung", backend="polars")
    out = gw.life_table("Surv(time, status) ~ sex", breaks=[0, 365], data=lung, format="pandas")
    assert out["strata"].tolist() == ["sex=1", "sex=1", "sex=2", "sex=2"]
    by_arg = gw.life_table(
        gw.Outcome.surv(time="time", event="status"),
        breaks=[0, 365],
        group="sex",
        data=lung,
        format="pandas",
    )
    np.testing.assert_allclose(by_arg["estimate"], out["estimate"])


def test_conf_type_and_conf_level() -> None:
    y = _lung()
    log = gw.life_table(y, breaks=[0, 300, 600], format="pandas")
    plain = gw.life_table(y, breaks=[0, 300, 600], conf_type="plain", format="pandas")
    np.testing.assert_allclose(
        plain["conf_high"].iloc[1:] - plain["estimate"].iloc[1:],
        1.959963984540054 * plain["std_error"].iloc[1:],
    )
    wide = gw.life_table(y, breaks=[0, 300, 600], conf_level=0.99, format="pandas")
    assert (wide["conf_low"].iloc[1:] < log["conf_low"].iloc[1:]).all()


def test_an_empty_interval_has_no_estimate() -> None:
    out = gw.life_table(Surv([1.0, 2.0, 3.0], [1, 0, 1]), breaks=[0, 2, 5], format="pandas")
    assert out["n_enter"].iloc[2] == 0
    assert np.isnan(out["prob_event"].iloc[2])


def test_bad_inputs() -> None:
    y = Surv([1.0, 2.0, 3.0], [1, 0, 1])
    with pytest.raises(ValueError, match="strictly increasing"):
        gw.life_table(y, breaks=[0, 2, 2])
    with pytest.raises(ValueError, match="finite"):
        gw.life_table(y, breaks=[0, np.inf])
    with pytest.raises(ValueError, match="one or more"):
        gw.life_table(y, breaks=[])
    with pytest.raises(ValueError, match="first of `breaks`"):
        gw.life_table(y, breaks=[1.5, 3])
    with pytest.raises(ValueError, match="conf_type"):
        gw.life_table(y, breaks=[0, 2], conf_type="logit")
    with pytest.raises(ValueError, match="conf_level"):
        gw.life_table(y, breaks=[0, 2], conf_level=1.0)
    with pytest.raises(ValueError, match="right-censored"):
        gw.life_table(Surv([0.0, 1.0], [1.0, 2.0], [1, 1]), breaks=[0, 2])
