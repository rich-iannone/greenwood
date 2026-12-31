"""Tests for `KernelHazard`, the kernel-smoothed hazard.

The `rparity` tests replay `fixtures/r/kernel_hazard_muhaz.json` (muhaz on data without ties, for
every kernel and boundary correction) and `fixtures/r/kernel_hazard_lung.json` (ties, weights,
groups, and delayed entry).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

import greenwood as gw
from greenwood._kernel_hazard import _kernel  # pyright: ignore[reportPrivateUsage]

from ._r_parity import assert_allclose_to_r, load_fixture

KERNELS = ["rectangular", "epanechnikov", "biweight", "triweight"]


@pytest.mark.rparity
def test_kernel_hazard_matches_muhaz_without_ties() -> None:
    fixture = load_fixture("kernel_hazard_muhaz")
    y = gw.Surv(time=fixture["time"], event=fixture["status"])
    for case in fixture["cases"]:
        kh = gw.KernelHazard(
            bandwidth=fixture["bandwidth"],
            kernel=case["kernel"],
            boundary=case["boundary"],
            min_time=fixture["min_time"],
            max_time=fixture["max_time"],
        ).fit(y)
        frame = kh.to_frame(format="pandas")
        what = f"{case['kernel']} {case['boundary']}"
        assert_allclose_to_r(frame["time"].to_numpy(), fixture["grid"], what=f"{what} grid")
        assert_allclose_to_r(frame["estimate"].to_numpy(), case["estimate"], what=what)


def _lung_fixture_frame(fixture: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "time": fixture["time"],
            "status": fixture["status"],
            "sex": fixture["sex"],
            "w": fixture["weight"],
            "entry": fixture["entry"],
        }
    )


@pytest.mark.rparity
@pytest.mark.parametrize(
    ("name", "options", "formula", "weights"),
    [
        ("tied_epanechnikov_left", {"bandwidth": 60}, "Surv(time, status)", None),
        (
            "tied_biweight_both",
            {"bandwidth": 90, "kernel": "biweight", "boundary": "both", "max_time": 700},
            "Surv(time, status)",
            None,
        ),
        (
            "tied_rectangular_none",
            {"bandwidth": 45, "kernel": "rectangular", "boundary": "none"},
            "Surv(time, status)",
            None,
        ),
        ("tied_default_bandwidth", {}, "Surv(time, status)", None),
        ("weighted", {"bandwidth": 75}, "Surv(time, status)", "w"),
        (
            "by_sex",
            {"bandwidth": 80, "kernel": "triweight", "boundary": "both"},
            "Surv(time, status) ~ sex",
            None,
        ),
        ("delayed_entry", {"bandwidth": 70}, "Surv(entry, time, status)", None),
    ],
)
def test_kernel_hazard_matches_r_on_lung(
    name: str, options: dict[str, Any], formula: str, weights: str | None
) -> None:
    fixture = load_fixture("kernel_hazard_lung")
    data = _lung_fixture_frame(fixture)
    kh = gw.KernelHazard(**options).fit(formula, data=data, weights=weights)
    frame = kh.to_frame(format="pandas")
    for label, want in fixture["curves"][name].items():
        got = frame[frame["strata"] == label]
        what = f"{name} {label}"
        assert_allclose_to_r(got["time"].to_numpy(), want["grid"], what=f"{what} grid")
        assert_allclose_to_r(got["estimate"].to_numpy(), want["estimate"], what=what)
        assert_allclose_to_r(got["std_error"].to_numpy(), want["std_error"], what=f"{what} se")
    bandwidths = [want["bandwidth"] for want in fixture["curves"][name].values()]
    np.testing.assert_allclose(kh.bandwidth_, bandwidths, rtol=1e-12)


@pytest.mark.parametrize("kernel", KERNELS)
def test_kernels_integrate_to_one_with_no_first_moment(kernel: str) -> None:
    x = np.linspace(-1.0, 1.0, 20001)
    dx = x[1] - x[0]
    for q in (1.0, 0.0, 0.3, 0.8):
        k = _kernel(kernel, np.full_like(x, q), x)
        assert abs(k.sum() * dx - 1.0) < 1e-3
        assert abs((x * k).sum() * dx) < 1e-3


def _unit_rate_rows(n: int = 10000) -> pd.DataFrame:
    # Back-to-back rows of width 0.002, each ending in an event, put one subject at risk at each
    # event time. Every Nelson-Aalen increment is 1, so the hazard is 500 throughout. Each row
    # starts exactly where the one before it stops.
    entry = np.arange(n) / 500.0
    stop = np.arange(1, n + 1) / 500.0
    return pd.DataFrame({"entry": entry, "time": stop, "status": np.ones(n)})


@pytest.mark.parametrize("kernel", KERNELS)
def test_constant_hazard_is_recovered_at_both_edges(kernel: str) -> None:
    rows = _unit_rate_rows()
    kh = gw.KernelHazard(bandwidth=1.0, kernel=kernel, boundary="both")
    kh.fit("Surv(entry, time, status)", data=rows)
    got = kh.predict([0.0, 0.5, 10.0, 19.5, 20.0], format="pandas")["estimate"].to_numpy()
    np.testing.assert_allclose(got, 500.0, rtol=1e-2)


def test_without_the_correction_the_start_is_halved() -> None:
    rows = _unit_rate_rows()
    kh = gw.KernelHazard(bandwidth=1.0, boundary="none").fit("Surv(entry, time, status)", data=rows)
    got = kh.predict([0.0], format="pandas")["estimate"].to_numpy()
    np.testing.assert_allclose(got, 250.0, rtol=1e-2)


def test_frame_layout_window_and_limits() -> None:
    lung = gw.load_dataset("lung", backend="pandas")
    kh = gw.KernelHazard(bandwidth=60).fit("Surv(time, status)", data=lung)
    frame = kh.to_frame(n_grid=11, format="pandas")
    assert list(frame.columns) == [
        "strata",
        "time",
        "estimate",
        "std_error",
        "conf_low",
        "conf_high",
    ]
    assert frame["strata"].tolist() == ["all"] * 11
    assert frame["time"].iloc[0] == 0.0
    assert frame["time"].iloc[-1] == lung.loc[lung["status"] == 2, "time"].max()
    assert (frame["estimate"] >= 0).all()
    z = 1.959963984540054
    est, se = frame["estimate"].to_numpy(), frame["std_error"].to_numpy()
    np.testing.assert_allclose(frame["conf_low"], est * np.exp(-z * se / est))
    np.testing.assert_allclose(frame["conf_high"], est * np.exp(z * se / est))

    # predict() and to_frame() agree on the grid, and the estimate is NaN outside the window.
    on_grid = kh.predict(frame["time"].to_numpy(), format="pandas")
    np.testing.assert_allclose(on_grid["estimate"], frame["estimate"], rtol=1e-12)
    outside = kh.predict([-1.0, 1e6], format="pandas")
    assert outside[["estimate", "std_error", "conf_low", "conf_high"]].isna().all().all()


def test_curves_by_group_take_their_own_default_bandwidth() -> None:
    lung = gw.load_dataset("lung", backend="pandas")
    kh = gw.KernelHazard().fit("Surv(time, status) ~ sex", data=lung)
    assert kh.bandwidth_.shape == (2,)
    assert kh.bandwidth_[0] != kh.bandwidth_[1]
    frame = kh.to_frame(n_grid=3, format="pandas")
    assert frame["strata"].tolist() == ["sex=1"] * 3 + ["sex=2"] * 3
    one = gw.KernelHazard(bandwidth=kh.bandwidth_[1]).fit(
        "Surv(time, status)", data=lung[lung["sex"] == 2]
    )
    np.testing.assert_allclose(
        one.to_frame(n_grid=3, format="pandas")["estimate"],
        frame["estimate"].to_numpy()[3:],
        rtol=1e-12,
    )
    text = repr(kh)
    assert "bandwidth" in text and "sex=2" in text
    assert "<unfitted>" in repr(gw.KernelHazard())


def test_integer_weights_repeat_rows() -> None:
    lung = gw.load_dataset("lung", backend="pandas")
    w = 1 + np.arange(len(lung)) % 3
    weighted = gw.KernelHazard(bandwidth=50).fit("Surv(time, status)", data=lung, weights=w)
    repeated = gw.KernelHazard(bandwidth=50).fit(
        "Surv(time, status)", data=lung.loc[lung.index.repeat(w)]
    )
    np.testing.assert_allclose(
        weighted.to_frame(format="pandas")["estimate"],
        repeated.to_frame(format="pandas")["estimate"],
        rtol=1e-12,
    )


def test_tidy_and_glance() -> None:
    lung = gw.load_dataset("lung", backend="pandas")
    kh = gw.KernelHazard(bandwidth=60).fit("Surv(time, status) ~ sex", data=lung)
    assert len(gw.tidy(kh, format="pandas")) == 202
    glance = gw.glance(kh, format="pandas")
    assert glance["strata"].tolist() == ["sex=1", "sex=2"]
    assert glance["bandwidth"].tolist() == [60.0, 60.0]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"bandwidth": 0}, "positive"),
        ({"bandwidth": float("nan")}, "positive"),
        ({"kernel": "gaussian"}, "`kernel`"),
        ({"boundary": "right"}, "`boundary`"),
        ({"max_time": float("inf")}, "finite"),
        ({"conf_level": 1.0}, "conf_level"),
    ],
)
def test_bad_options_are_rejected(options: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        gw.KernelHazard(**options)


def test_bad_fits_and_reads_are_rejected() -> None:
    lung = gw.load_dataset("lung", backend="pandas")
    with pytest.raises(ValueError, match="less than"):
        gw.KernelHazard(min_time=500, max_time=100).fit("Surv(time, status)", data=lung)
    with pytest.raises(ValueError, match="has none"):
        gw.KernelHazard().fit(gw.Surv(time=[1.0, 2.0, 3.0], event=[0, 0, 0]))
    kh = gw.KernelHazard().fit("Surv(time, status)", data=lung)
    with pytest.raises(ValueError, match="one or more numbers"):
        kh.predict([])
    with pytest.raises(ValueError, match="one or more numbers"):
        kh.predict([1.0, float("nan")])
    with pytest.raises(ValueError, match="no less than 2"):
        kh.to_frame(n_grid=1)
    with pytest.raises(NotImplementedError, match="right-censored or counting-process"):
        gw.KernelHazard().fit(gw.Surv(time=[1.0, 2.0], time2=[2.0, 3.0], type="interval2"))
