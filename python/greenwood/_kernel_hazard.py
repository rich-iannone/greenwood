"""Kernel-smoothed hazard: the Nelson-Aalen increments smoothed with a kernel.

The boundary kernels are those of Mueller and Wang (1994), Table 1. The estimate is built on the
risk-set kernel in `_core`, so it inherits its delayed-entry and case-weight handling. The R twin
is `kernel_hazard()` in `r/R/kernel-hazard.R`, and both replay `fixtures/r/kernel_hazard_*.json`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from scipy.stats import norm

from ._backends import to_dataframe
from ._core import tabulate_groups
from ._nonparametric import _check_risk_set_response  # pyright: ignore[reportPrivateUsage]
from ._outcome import bind_fit_inputs
from ._strata import resolve_strata

if TYPE_CHECKING:
    from ._outcome import Outcome
    from ._surv import Surv

__all__ = ["KernelHazard"]

Array = npt.NDArray[Any]

_KERNELS = ("epanechnikov", "rectangular", "biweight", "triweight")
_BOUNDARIES = ("left", "both", "none")


@dataclass
class _Curve:
    label: str
    time: Array
    increment: Array
    variance: Array
    min_time: float
    max_time: float
    bandwidth: float
    n: float
    n_events: float


def _kernel(kernel: str, q: Array, x: Array) -> Array:
    """The kernel K(q, x) of Mueller and Wang (1994), Table 1, for each row's q.

    With q = 1 it is the plain kernel on (-1, 1), and with q < 1 the boundary kernel on (-1, q].
    """
    plain = q == 1.0
    inside = np.where(plain, np.abs(x) < 1.0, (x > -1.0) & (x <= q))
    with np.errstate(invalid="ignore", over="ignore"):
        if kernel == "rectangular":
            interior = np.full_like(x, 0.5)
            edge = 2.0 / (1.0 + q) ** 3 * (2.0 * (1.0 - q + q * q) + 3.0 * (1.0 - q) * x)
        elif kernel == "epanechnikov":
            interior = 0.75 * (1.0 - x * x)
            edge = (
                12.0
                * (x + 1.0)
                / (1.0 + q) ** 4
                * ((3.0 * q * q - 2.0 * q + 1.0) / 2.0 + x * (1.0 - 2.0 * q))
            )
        elif kernel == "biweight":
            interior = 15.0 / 16.0 * (1.0 - x * x) ** 2
            edge = (
                60.0
                * (x + 1.0) ** 2
                * (q - x)
                / (1.0 + q) ** 6
                * (2.0 * q * q - 2.0 * q + 1.0 + x * (2.0 - 3.0 * q))
            )
        else:  # triweight
            interior = 35.0 / 32.0 * (1.0 - x * x) ** 3
            edge = (
                280.0
                * (1.0 + x) ** 3
                * (q - x) ** 2
                / (1.0 + q) ** 8
                * ((5.0 * q * q - 6.0 * q + 3.0) / 2.0 + x * (3.0 - 4.0 * q))
            )
    return np.where(inside, np.where(plain, interior, edge), 0.0)


def _estimate(
    curve: _Curve, times: Array, kernel: str, boundary: str, z: float
) -> dict[str, Array]:
    """The estimate, standard error, and limits of one curve at `times` (NaN outside the window)."""
    b = curve.bandwidth
    low, high = curve.min_time, curve.max_time
    # Each time's boundary parameter q (1 for the plain kernel) and the side it corrects.
    q = np.ones(times.shape[0])
    flip = np.zeros(times.shape[0], dtype=bool)
    if boundary != "none":
        interior = (low + b <= times) & (times <= high - b)
        left = ~interior & (times < low + b)
        q = np.where(left, (times - low) / b, q)
        if boundary == "both":
            right = ~interior & ~left
            q = np.where(right, (high - times) / b, q)
            flip = right
    u = (times[:, None] - curve.time[None, :]) / b
    u = np.where(flip[:, None], -u, u)
    k = _kernel(kernel, q[:, None], u)
    estimate = np.maximum(k @ curve.increment / b, 0.0)
    std_error = np.sqrt((k * k) @ curve.variance) / b
    outside = (times < low) | (times > high)
    estimate = np.where(outside, np.nan, estimate)
    std_error = np.where(outside, np.nan, std_error)
    with np.errstate(divide="ignore", invalid="ignore"):
        factor = np.where(estimate > 0, np.exp(z * std_error / estimate), 1.0)
    return {
        "time": times,
        "estimate": estimate,
        "std_error": std_error,
        "conf_low": estimate / factor,
        "conf_high": estimate * factor,
    }


class KernelHazard:
    r"""Kernel-smoothed estimate of the hazard function.

    The Nelson-Aalen estimator gives the cumulative hazard as a step function, which jumps at each
    event time. Its slope, the hazard itself, is what you usually want to look at: whether the risk
    rises, falls, or peaks over follow-up. `KernelHazard` estimates it by spreading each
    Nelson-Aalen jump over a window of times around it, giving a smooth curve:

    $$
    \hat h(t) = \frac{1}{b} \sum_j K\left(\frac{t - t_j}{b}\right) \frac{d_j}{n_j}
    $$

    The sum is over the event times $t_j$, $d_j / n_j$ is the Nelson-Aalen increment there, $K$ is
    the kernel, and $b$ is the bandwidth, the half-width of the window. A larger bandwidth gives a
    smoother curve with more bias, a smaller one a rougher curve with more variance.

    Parameters
    ----------
    bandwidth
        The half-width of the smoothing window, in the units of the time scale. The default
        (`None`) uses the rule of thumb $(t_{max} - t_{min}) / (8 d^{1/5})$, with $d$ the number of
        events, separately for each curve. It is only a starting point, so try a few values and
        compare the curves.
    kernel
        The kernel: `"epanechnikov"` (the default), `"rectangular"`, `"biweight"`, or
        `"triweight"`.
    boundary
        Where to correct for the edge of the data: `"left"` (the default) at `min_time`, `"both"`
        at `min_time` and `max_time`, or `"none"`.
    min_time, max_time
        The window of times for the estimate. By default it runs from the earliest start time (0
        for right-censored data) to the last event time, separately for each curve.
    conf_level
        Confidence level for the pointwise intervals (default 0.95).

    Returns
    -------
    Fitted estimator
        Call `~~greenwood.KernelHazard.fit()` to estimate the curves. Then read them on a grid with
        `~~greenwood.KernelHazard.to_frame()`, or at given times with
        `~~greenwood.KernelHazard.predict()`.

    Details
    -------
    Within one bandwidth of the start of follow-up, the window reaches back to times where no event
    can happen, so the plain kernel underestimates the hazard there (by about half at the start
    itself). With `boundary="left"`, the boundary kernels of Mueller and Wang (1994) correct for
    this. `boundary="both"` also corrects at `max_time`, which suits a hazard that is only of
    interest up to that time. Boundary kernels can dip below zero, so a negative estimate is set
    to 0.

    The variance is estimated by

    $$
    \widehat{\mathrm{Var}}\, \hat h(t) = \frac{1}{b^2} \sum_j K^2\left(\frac{t - t_j}{b}\right)
    \frac{d_j}{n_j^2}
    $$

    and the confidence limits are built on the log scale. Outside the window, the estimate is
    NaN.

    Examples
    --------
    Smooth the hazard of death on the bundled `lung` dataset, with a bandwidth of 60 days:

    ```{python}
    import greenwood as gw

    # Load data and name the response columns
    lung = gw.load_dataset("lung", backend="polars")
    death = gw.Outcome.surv(time="time", event="status")

    # Fit the smoothed hazard
    kh = gw.KernelHazard(bandwidth=60).fit(death, data=lung)
    kh
    ```

    Read the hazard at given times:

    ```{python}
    kh.predict([100, 300, 500])
    ```
    """

    def __init__(
        self,
        *,
        bandwidth: float | None = None,
        kernel: str = "epanechnikov",
        boundary: str = "left",
        min_time: float | None = None,
        max_time: float | None = None,
        conf_level: float = 0.95,
    ) -> None:
        if bandwidth is not None and not (np.isfinite(bandwidth) and bandwidth > 0):
            raise ValueError(f"`bandwidth` must be a positive number, got {bandwidth!r}.")
        if kernel not in _KERNELS:
            raise ValueError(f"`kernel` must be one of {_KERNELS}, got {kernel!r}.")
        if boundary not in _BOUNDARIES:
            raise ValueError(f"`boundary` must be one of {_BOUNDARIES}, got {boundary!r}.")
        for name, value in (("min_time", min_time), ("max_time", max_time)):
            if value is not None and not np.isfinite(value):
                raise ValueError(f"`{name}` must be a finite number, got {value!r}.")
        if not 0.0 < conf_level < 1.0:
            raise ValueError(f"`conf_level` must be in (0, 1), got {conf_level}.")
        self.bandwidth = bandwidth
        self.kernel = kernel
        self.boundary = boundary
        self.min_time = min_time
        self.max_time = max_time
        self.conf_level = conf_level

    def __repr__(self) -> str:
        if getattr(self, "_curves", None) is None:
            return f"KernelHazard(kernel={self.kernel!r}, boundary={self.boundary!r}) <unfitted>"
        from ._repr import align_table, dropped_footer, num, whole

        headers = ["n", "events", "min_time", "max_time", "bandwidth"]
        labels: list[str] = []
        rows: list[list[str]] = []
        for c in self._curves:
            labels.append(c.label)
            rows.append(
                [whole(c.n), whole(c.n_events), num(c.min_time), num(c.max_time), num(c.bandwidth)]
            )
        return (
            "KernelHazard (kernel-smoothed hazard estimate)\n\n"
            + align_table(headers, rows, labels)
            + f"\n\nKernel: {self.kernel}, boundary correction: {self.boundary}"
            + dropped_footer(self)
        )

    def fit(
        self, surv: Surv | Outcome | str, *, data: Any = None, by: Any = None, weights: Any = None
    ) -> KernelHazard:
        r"""Estimate the smoothed hazard from survival data.

        Tabulates the Nelson-Aalen increments $d_j / n_j$ of each curve, then fixes its window and
        bandwidth. The smoothing itself happens when the curve is read, with
        `~~greenwood.KernelHazard.to_frame()` or `~~greenwood.KernelHazard.predict()`.

        Parameters
        ----------
        surv
            A `Surv` response, right-censored or counting-process. With counting-process data, a
            subject is at risk only after its start time. An `Outcome` or a formula string such as
            `'Surv(time, status) ~ sex'` is also accepted, with its columns read from `data`. The
            right-hand side names the `by` column(s).
        by
            Optional grouping variable. Produces one curve per unique value of `by`, in the same
            order as the curves of `~~greenwood.KaplanMeier.fit()`. Default (`None`): one curve.
        weights
            Optional case weights, one per row. Default (`None`): unit weights.
        data
            A data frame holding the columns named by the response, `by`, and `weights`. When
            `surv`{.gd-no-link} is an `Outcome` or a formula, rows with a missing value in any
            column used are dropped before fitting.

        Returns
        -------
        KernelHazard
            The fitted estimator itself, for method chaining.

        Raises
        ------
        ValueError
            A curve has no events, or its `min_time` isn't less than its `max_time`.

        Examples
        --------
        Smooth the hazard of death separately for each sex on the bundled `lung` dataset, letting
        each curve take the default bandwidth:

        ```{python}
        import greenwood as gw

        lung = gw.load_dataset("lung", backend="polars")
        kh = gw.KernelHazard().fit("Surv(time, status) ~ sex", data=lung)
        kh
        ```
        """
        bound = bind_fit_inputs(
            surv,
            data=data,
            labels={"by": by, "weights": weights},
            rhs_to="by",
            estimator="KernelHazard",
        )
        surv = bound.surv
        _check_risk_set_response(surv, "KernelHazard")
        strata, levels, self._grouped = resolve_strata(bound, "by")
        weights = bound.labels["weights"]
        self._n_input = bound.n_input
        self.n_dropped_ = bound.n_dropped

        from ._ingest import to_1d_array

        weight = to_1d_array(weights) if weights is not None else np.ones(surv.n)
        et = tabulate_groups(surv, strata, weights, levels=levels)
        assert et.strata is not None
        entry = surv.entry.astype(float)
        event = surv.event.astype(bool) & (weight > 0)
        curves: list[_Curve] = []
        for label in dict.fromkeys(et.strata.tolist()):
            rows = strata == label
            if not event[rows].any():
                raise ValueError(f"KernelHazard needs events, and curve {label!r} has none.")
            mask = et.strata == label
            n_risk = et.n_risk[mask].astype(float)
            n_event = et.n_event[mask].astype(float)
            keep = n_event > 0
            time = et.time[mask].astype(float)[keep]
            n_risk_e, n_event_e = n_risk[keep], n_event[keep]
            entered = entry[rows][np.isfinite(entry[rows])]
            if self.min_time is not None:
                low = float(self.min_time)
            else:
                low = float(entered.min()) if entered.size else 0.0
            high = float(self.max_time) if self.max_time is not None else float(time.max())
            if not low < high:
                raise ValueError(
                    f"`min_time` must be less than `max_time` (curve {label!r} has {low:g} and "
                    f"{high:g})."
                )
            if self.bandwidth is not None:
                bandwidth = float(self.bandwidth)
            else:
                bandwidth = (high - low) / (8.0 * float(event[rows].sum()) ** 0.2)
            curves.append(
                _Curve(
                    label=str(label),
                    time=time,
                    increment=n_event_e / n_risk_e,
                    variance=n_event_e / n_risk_e**2,
                    min_time=low,
                    max_time=high,
                    bandwidth=bandwidth,
                    n=float(n_risk[0]),
                    n_events=float(n_event.sum()),
                )
            )
        self._curves = curves
        self._z = float(norm.ppf(1.0 - (1.0 - self.conf_level) / 2.0))
        return self

    @property
    def bandwidth_(self) -> Array:
        """The bandwidth of each curve, in curve order."""
        return np.array([c.bandwidth for c in self._curves])

    def _frame(self, grids: list[Array], format: str | None) -> Any:
        cols: dict[str, list[Array]] = {
            k: [] for k in ("strata", "time", "estimate", "std_error", "conf_low", "conf_high")
        }
        for curve, times in zip(self._curves, grids, strict=True):
            values = _estimate(curve, times, self.kernel, self.boundary, self._z)
            cols["strata"].append(np.full(times.shape[0], curve.label, dtype=object))
            for key, value in values.items():
                cols[key].append(value)
        return to_dataframe({k: np.concatenate(v) for k, v in cols.items()}, format=format)

    def to_frame(self, *, n_grid: int = 101, format: str | None = None) -> Any:
        """Return the smoothed hazard on an evenly spaced grid of times.

        Each curve is read at `n_grid` times from its `min_time` to its `max_time`.

        Parameters
        ----------
        n_grid
            The number of times in each curve's grid (default 101, at least 2).
        format
            Output format: `None` (default), `"pandas"`, `"polars"`, or `"pyarrow"`. When `None`, a
            backend is auto-detected (Polars, then Pandas, then PyArrow).

        Returns
        -------
        pandas.DataFrame, polars.DataFrame, or pyarrow.Table
            A tidy table with columns `strata`, `time`, `estimate`, `std_error`, `conf_low`, and
            `conf_high`. The layout is the same for one curve (`strata` is `"all"`) as for several.

        Examples
        --------
        Read the smoothed hazard of death on the bundled `lung` dataset at 11 times:

        ```{python}
        import greenwood as gw

        lung = gw.load_dataset("lung", backend="polars")
        death = gw.Outcome.surv(time="time", event="status")
        kh = gw.KernelHazard(bandwidth=60).fit(death, data=lung)

        kh.to_frame(n_grid=11, format="polars")
        ```
        """
        if isinstance(n_grid, bool) or not isinstance(n_grid, int | np.integer) or n_grid < 2:
            raise ValueError(f"`n_grid` must be a whole number no less than 2, got {n_grid!r}.")
        grids = [np.linspace(c.min_time, c.max_time, int(n_grid)) for c in self._curves]
        return self._frame(grids, format)

    def predict(self, times: Any, *, format: str | None = None) -> Any:
        """Read the smoothed hazard of each curve at the given times.

        Outside a curve's window (from its `min_time` to its `max_time`), the estimate is NaN.

        Parameters
        ----------
        times
            One or more times.
        format
            Output format: `None` (default), `"pandas"`, `"polars"`, or `"pyarrow"`.

        Returns
        -------
        pandas.DataFrame, polars.DataFrame, or pyarrow.Table
            One row per curve and time, with columns `strata`, `time`, `estimate`, `std_error`,
            `conf_low`, and `conf_high`.

        Raises
        ------
        ValueError
            `times` is empty or has a missing value.

        Examples
        --------
        Compare the hazard of death for each sex on the bundled `lung` dataset at one and two
        years:

        ```{python}
        import greenwood as gw

        lung = gw.load_dataset("lung", backend="polars")
        kh = gw.KernelHazard(bandwidth=90).fit("Surv(time, status) ~ sex", data=lung)

        kh.predict([365, 730])
        ```
        """
        query = np.atleast_1d(np.asarray(times, dtype=float))
        if query.ndim != 1 or query.size == 0 or np.isnan(query).any():
            raise ValueError("`times` must be one or more numbers.")
        return self._frame([query] * len(self._curves), format)


def _tidy_kernel_hazard(kh: KernelHazard, *, format: str | None = None, **_: Any) -> Any:
    """broom-style `tidy`: the smoothed hazard on the default grid."""
    return kh.to_frame(format=format)


def _glance_kernel_hazard(kh: KernelHazard, *, format: str | None = None, **_: Any) -> Any:
    """broom-style `glance`: one row per curve with its counts, window, and bandwidth."""
    curves = kh._curves  # pyright: ignore[reportPrivateUsage]
    cols: dict[str, list[Any]] = {
        "strata": [c.label for c in curves],
        "n": [c.n for c in curves],
        "events": [c.n_events for c in curves],
        "min_time": [c.min_time for c in curves],
        "max_time": [c.max_time for c in curves],
        "bandwidth": [c.bandwidth for c in curves],
    }
    return to_dataframe(cols, format=format)


def _register_adapters() -> None:
    from .summaries import register_glance, register_tidier

    register_tidier("greenwood._kernel_hazard.KernelHazard", _tidy_kernel_hazard)
    register_glance("greenwood._kernel_hazard.KernelHazard", _glance_kernel_hazard)


_register_adapters()
