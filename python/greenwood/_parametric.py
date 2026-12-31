r"""Parametric accelerated failure time (AFT) models.

`AFT` fits the log-linear (accelerated failure time) model $\log(T) = X\beta + \sigma W$, where the
error $W$ follows a standard distribution chosen by `dist`:

- `"weibull"` and `"exponential"` (exponential fixes $\sigma = 1$): minimum extreme value,
- `"lognormal"`: standard normal,
- `"loglogistic"`: standard logistic,
- `"gengamma"`: Prentice's generalized gamma, with a shape `Q` that nests the Weibull (`Q = 1`) and
  the log-normal (`Q = 0`).

The location-scale distributions `"extreme"`, `"logistic"`, and `"gaussian"` use the minimum
extreme-value, logistic, and normal errors on the time itself, $T = X\beta + \sigma W$, so the
times can be 0 or negative.

Coefficients are on the log-time scale (with an intercept), matching R's `survreg`. The model is fit
by maximum likelihood to right-, left-, or interval-censored data, and to counting-process data
with delayed entry. The coefficients, scale, standard errors, and log-likelihood are validated to
tolerance against `survreg`, the generalized gamma and delayed entry against flexsurv's likelihood.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize
from scipy.special import betainc as _sp_betainc
from scipy.special import exp1 as _sp_exp1
from scipy.special import gamma as _sp_gamma
from scipy.special import gammainc as _sp_gammainc
from scipy.special import gammaincc as _sp_gammaincc
from scipy.special import gammaln as _sp_gammaln
from scipy.stats import logistic, norm

from ._backends import to_dataframe
from ._cox import _design_matrix_spec
from ._outcome import bind_fit_inputs
from ._repr import dropped_note
from ._simulate import draw_uniforms, simulation_frame

if TYPE_CHECKING:
    from ._outcome import Outcome
    from ._surv import Surv

__all__ = ["AFT"]

Array = npt.NDArray[Any]
# A log-likelihood with its gradient and Hessian, as a function of the parameters.
_Terms = Callable[[Array], tuple[float, Array, Array]]

# The location-scale distributions model the time itself, T = X beta + sigma W, and each shares
# its error W with a log-time distribution.
_LOCATION_ERRORS = {"extreme": "weibull", "logistic": "loglogistic", "gaussian": "lognormal"}
_DISTS = frozenset(
    {"weibull", "exponential", "lognormal", "loglogistic", "gengamma", *_LOCATION_ERRORS}
)


def _log_density_survival(dist: str, z: Array, *, Q: float = 0.0) -> tuple[Array, Array]:
    """Standardized log-density and log-survival of the error term at `z`."""
    if dist in ("weibull", "exponential"):  # minimum extreme value
        return z - np.exp(z), -np.exp(z)
    if dist == "lognormal":
        return norm.logpdf(z), norm.logsf(z)
    if dist == "gengamma":
        return _gengamma_log_density_survival(z, Q)
    # loglogistic
    return logistic.logpdf(z), logistic.logsf(z)


def _cdf(dist: str, z: Array, *, Q: float = 0.0) -> Array:
    """Standardized CDF of the error term at `z`, derived from the log-survival.

    Used by the maximum-product-of-spacings objective, which needs $F(z) = 1 - S(z)$ rather
    than $S(z)$ itself. `-expm1(log_s)` is numerically stable for `log_s` close to 0 (i.e. `S`
    close to 1, where a naive `1 - exp(log_s)` would lose precision to cancellation).
    """
    _, log_s = _log_density_survival(dist, z, Q=Q)
    return -np.expm1(log_s)


def _gengamma_log_density(z: Array, Q: float) -> Array:
    r"""Log-density of the generalized gamma error at standardized `z`.

    In Prentice's parameterization, with $k = Q^{-2}$ and $u = k e^{Qz}$, the log-density is
    $\log|Q| + k \log k - \log\Gamma(k) + kQz - u$. It is computed as a constant minus
    $(e^{Qz} - 1 - Qz) / Q^2$, with both parts kept accurate as $Q$ nears 0. $Q = 0$ is the
    standard normal limit.
    """
    if Q == 0.0:
        return norm.logpdf(z)
    k = Q ** (-2.0)
    if k > 1e4:
        # Stirling's series for k log k - k - log Gamma(k) + log|Q|.
        constant = -0.5 * np.log(2.0 * np.pi) - 1.0 / (12.0 * k) + 1.0 / (360.0 * k**3)
    else:
        constant = np.log(abs(Q)) + k * np.log(k) - k - float(_sp_gammaln(k))
    a = Q * z
    with np.errstate(over="ignore"):
        excess = np.where(
            np.abs(a) < 1e-3,
            z**2 * (0.5 + a / 6.0 + a**2 / 24.0 + a**3 / 120.0),
            (np.expm1(a) - a) / Q**2,
        )
    return constant - excess


def _gengamma_log_survival(z: Array, Q: float) -> Array:
    """Log-survival of the generalized gamma error at standardized `z`.

    The survival is the upper regularized incomplete gamma function at $(k, u)$ for $Q > 0$ and
    the lower one for $Q < 0$.
    """
    if Q == 0.0:
        return norm.logsf(z)
    k = Q ** (-2.0)
    with np.errstate(over="ignore"):
        u = np.exp(Q * z + np.log(k))
    tail = _sp_gammaincc(k, u) if Q > 0 else _sp_gammainc(k, u)
    with np.errstate(divide="ignore"):
        return np.log(np.clip(tail, 1e-300, None))


def _gengamma_log_cdf(z: Array, Q: float) -> Array:
    """Log-CDF of the generalized gamma error at standardized `z`, from the lower tail."""
    if Q == 0.0:
        return norm.logcdf(z)
    k = Q ** (-2.0)
    with np.errstate(over="ignore"):
        u = np.exp(Q * z + np.log(k))
    tail = _sp_gammainc(k, u) if Q > 0 else _sp_gammaincc(k, u)
    with np.errstate(divide="ignore"):
        return np.log(np.clip(tail, 1e-300, None))


def _gengamma_slope(z: Array, Q: float) -> Array:
    r"""Derivative of the generalized gamma log-density in `z`, $-(e^{Qz} - 1) / Q$."""
    if Q == 0.0:
        return -np.asarray(z, dtype=float)
    with np.errstate(over="ignore"):
        return -np.expm1(Q * z) / Q


def _gengamma_log_density_survival(z: Array, Q: float) -> tuple[Array, Array]:
    """Log-density and log-survival for the generalized gamma error at standardized `z`."""
    return _gengamma_log_density(z, Q), _gengamma_log_survival(z, Q)


def _gengamma_log_moment(k: float, shift: float) -> float:
    r"""$\log\Gamma(k + c) - \log\Gamma(k) - c \log k$ for $c = \sigma/Q$.

    This is the log of $E[e^{\sigma W}]$. For a large `k`, the difference of Stirling's series
    avoids the cancellation of the direct form.
    """
    if min(k, k + shift) < 1e5:
        return float(_sp_gammaln(k + shift) - _sp_gammaln(k) - shift * np.log(k))

    def correction(v: float) -> float:
        return 1.0 / (12.0 * v) - 1.0 / (360.0 * v**3)

    return float(
        (k + shift - 0.5) * np.log1p(shift / k) - shift + correction(k + shift) - correction(k)
    )


class _Response:
    """A censored response on the model's time scale, as the AFT likelihood uses it.

    The scale is the log of the time for the log-time distributions, and the time itself for the
    location-scale ones (`log_scale=False`). `code` follows R's interval coding: 0 for
    right-censored, 1 for exact, 2 for left-censored, and 3 for interval-censored. `y` is the
    observed time, the censoring time, or the interval's lower bound on that scale, except for a
    left-censored row, where it's the upper bound. `y2` is an interval's upper bound, and equals
    `y` on the other rows. `y0` is the time a row entered follow-up (its left truncation time), and
    is `-inf` on the rows followed from the start.
    """

    __slots__ = ("code", "log_scale", "y", "y0", "y2")

    def __init__(
        self,
        y: Array,
        y2: Array,
        code: Array,
        y0: Array | None = None,
        *,
        log_scale: bool = True,
    ) -> None:
        self.y = y
        self.y2 = y2
        self.code = code
        self.y0 = np.full_like(y, -np.inf) if y0 is None else y0
        self.log_scale = log_scale

    def jacobian(self, log_sigma: float) -> Array:
        """Each exact row's log Jacobian, from the density of `y` to that of the time.

        It's `-log(sigma) - y` on the log-time scale and `-log(sigma)` on the time scale, and 0 on
        the censored rows.
        """
        term = log_sigma + self.y if self.log_scale else np.full_like(self.y, log_sigma)
        return np.where(self.exact, -term, 0.0)

    @property
    def exact(self) -> Array:
        return self.code == 1

    @property
    def truncated(self) -> Array:
        """Which rows entered follow-up late."""
        return np.isfinite(self.y0)

    @property
    def is_right(self) -> bool:
        """Whether every row is exact or right-censored."""
        return bool(np.all(self.code <= 1))


def _censored_times(
    surv: Surv, *, estimator: str, positive: bool = True
) -> tuple[Array, Array, Array]:
    """Each row's time, the upper bound of its interval, and its censoring code.

    The codes are R's interval codes (see `_Response`), and `time2` equals `time` on the rows that
    aren't interval-censored. For a positive time (`positive=True`), an interval with a lower bound
    of 0 or less says only that the event came before its upper bound, so it becomes left-censored
    at that bound. An interval whose two bounds are equal is an exact time. A counting-process row
    is right-censored or exact at its stop time, and its start time is read separately (see
    `_entry_times`).
    """
    from ._surv import CensoringType

    status = surv.status
    if surv.type in (CensoringType.RIGHT, CensoringType.COUNTING):
        time = surv.stop
        code = np.where(status == 1, 1.0, np.where(status == 0, 0.0, np.nan))
        return time, time, code
    if surv.type is CensoringType.LEFT:
        time = surv.stop
        code = np.where(status == 1, 1.0, np.where(status == 0, 2.0, np.nan))
        return time, time, code
    if surv.type is CensoringType.INTERVAL:
        lower = surv.lower
        assert lower is not None
        upper = surv.stop
        code = status.copy()
        with np.errstate(invalid="ignore"):
            open_below = (code == 3) & (lower <= 0) & positive
            point = (code == 3) & (lower == upper)
        time = np.where(open_below, upper, lower)
        code = np.where(open_below, 2.0, np.where(point, 1.0, code))
        time2 = np.where(code == 3, upper, time)
        return time, time2, code
    raise NotImplementedError(
        f"{estimator} supports right-, left-, interval-censored, and counting-process "
        f"responses, not {surv.type.value!r}."
    )


def _entry_times(surv: Surv) -> Array:
    """Each row's entry time: the start of a counting-process row, and 0 on the other types."""
    start = surv.start
    return np.zeros(surv.n) if start is None else np.asarray(start, dtype=float)


def _log_entry(entry: Array, gamma: float = 0.0) -> Array:
    """The log of each row's time in follow-up before it entered, past the threshold `gamma`.

    A row that entered at or before `gamma` was followed from the start, so it gets `-inf`.
    """
    late = entry > gamma
    return np.where(late, np.log(np.where(late, entry - gamma, 1.0)), -np.inf)


def _entry_pieces(
    dist: str, y0: Array, eta: Array, sigma: float, *, Q: float = 0.0
) -> tuple[Array, Array, Array, Array]:
    r"""Each row's left-truncation term, $-\log S(z_0)$, with its first two derivatives in $z_0$.

    Returns `(G, G1, G2, z0)`. Conditioning on survival to the entry time divides a row's
    likelihood by $S(z_0)$, with no Jacobian. The derivatives are the hazard $h$ on the `z` scale
    and $h (h + f'/f)$. All four are 0 on the rows followed from the start.
    """
    n = y0.shape[0]
    G, G1, G2, z0 = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    rows = np.isfinite(y0)
    if rows.any():
        z = (y0[rows] - eta[rows]) / sigma
        log_f, log_s, _, slope, _ = _error_parts(dist, z, Q=Q)
        with np.errstate(over="ignore", invalid="ignore"):
            h = np.exp(log_f - log_s)
            G2[rows] = h * (h + slope)
        G[rows] = -log_s
        G1[rows] = h
        z0[rows] = z
    return G, G1, G2, z0


def _error_parts(
    dist: str, z: Array, *, Q: float = 0.0
) -> tuple[Array, Array, Array, Array, Array]:
    """The error's log-density, log-survival, and log-CDF at `z`, with the first two derivatives
    of its log-density (the slope and the curvature)."""
    if dist in ("weibull", "exponential"):
        with np.errstate(over="ignore"):
            e = np.exp(z)
        log_s = -e
        with np.errstate(divide="ignore"):
            log_cdf = np.log(-np.expm1(log_s))
        return z - e, log_s, log_cdf, 1.0 - e, -e
    if dist == "lognormal":
        return norm.logpdf(z), norm.logsf(z), norm.logcdf(z), -z, -np.ones_like(z)
    if dist == "gengamma":
        with np.errstate(over="ignore"):
            curve = -np.exp(Q * z)
        return (
            _gengamma_log_density(z, Q),
            _gengamma_log_survival(z, Q),
            _gengamma_log_cdf(z, Q),
            _gengamma_slope(z, Q),
            curve,
        )
    f = logistic.cdf(z)
    return (
        logistic.logpdf(z),
        logistic.logsf(z),
        logistic.logcdf(z),
        1.0 - 2.0 * f,
        -2.0 * f * (1.0 - f),
    )


def _log_between(log_s1: Array, log_s2: Array, log_c1: Array, log_c2: Array, z1: Array) -> Array:
    """The log of $S(z_1) - S(z_2)$, from the upper tail above 0 and the lower tail below it.

    `log_s` and `log_c` are the log-survival and the log-CDF at each bound.
    """
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        upper = log_s1 + np.log(-np.expm1(log_s2 - log_s1))
        lower = log_c2 + np.log(-np.expm1(log_c1 - log_c2))
    return np.where(z1 > 0, upper, lower)


def _row_pieces(
    dist: str, z1: Array, z2: Array, code: Array, *, Q: float = 0.0
) -> tuple[Array, Array, Array, Array, Array, Array]:
    r"""Each row's log-likelihood term on the `z` scale, with its derivatives in `z1` and `z2`.

    Returns `(g, g1, g2, g11, g12, g22)`. An exact row contributes the error's log-density at
    `z1`, a right-censored row its log-survival, a left-censored row its log-CDF, and an
    interval-censored row $\log(S(z_1) - S(z_2))$. Only interval rows depend on `z2`, so `g2`,
    `g12`, and `g22` are 0 on the other rows.
    """
    log_f1, log_s1, log_c1, slope1, curve1 = _error_parts(dist, z1, Q=Q)
    exact = code == 1
    right = code == 0
    interval = code == 3
    g = np.where(exact, log_f1, np.where(right, log_s1, log_c1))
    with np.errstate(over="ignore", invalid="ignore"):
        h = np.exp(log_f1 - log_s1)
        r = np.exp(log_f1 - log_c1)
    g1 = np.where(exact, slope1, np.where(right, -h, r))
    with np.errstate(over="ignore", invalid="ignore"):
        g11 = np.where(exact, curve1, np.where(right, -h * (h + slope1), r * (slope1 - r)))
    g2 = np.zeros_like(z1)
    g12 = np.zeros_like(z1)
    g22 = np.zeros_like(z1)
    if interval.any():
        zi1 = z1[interval]
        zi2 = z2[interval]
        log_f2, log_s2, log_c2, slope2, _ = _error_parts(dist, zi2, Q=Q)
        log_gap = _log_between(log_s1[interval], log_s2, log_c1[interval], log_c2, zi1)
        with np.errstate(over="ignore", invalid="ignore"):
            u1 = np.exp(log_f1[interval] - log_gap)
            u2 = np.exp(log_f2 - log_gap)
            g11[interval] = -u1 * slope1[interval] - u1**2
            g12[interval] = u1 * u2
            g22[interval] = u2 * slope2 - u2**2
        g[interval] = log_gap
        g1[interval] = -u1
        g2[interval] = u2
    return g, g1, g2, g11, g12, g22


def _aft_terms(
    theta: Array, x: Array, response: _Response, dist: str, *, Q: float = 0.0
) -> tuple[float, Array, Array]:
    """Log-likelihood of the AFT model with its gradient and Hessian in `theta`.

    `theta` is `(beta, log sigma)`, or `beta` alone for the exponential. The density is on the
    time scale, so exact rows carry the Jacobian `-log(sigma) - log(t)` (just `-log(sigma)` for a
    response on the time scale itself). A row that entered late adds its left-truncation term (see
    `_entry_pieces`).
    """
    p = x.shape[1]
    fixed_scale = dist == "exponential"
    s = 0.0 if fixed_scale else float(theta[p])
    sigma = np.exp(s)
    eta = x @ theta[:p]
    z1 = (response.y - eta) / sigma
    z2 = (response.y2 - eta) / sigma
    exact = response.exact
    g, g1, g2, g11, g12, g22 = _row_pieces(dist, z1, z2, response.code, Q=Q)
    G, G1, G2, z0 = _entry_pieces(dist, response.y0, eta, sigma, Q=Q)
    loglik = float(np.sum(g) + np.sum(G) + np.sum(response.jacobian(s)))
    if not np.isfinite(loglik):
        return -np.inf, np.zeros(0), np.zeros((0, 0))
    a: Array = g1 + g2 + G1
    c = g11 + 2.0 * g12 + g22 + G2
    gradient = x.T @ (-a / sigma)
    hessian = (x * (c / sigma**2)[:, None]).T @ x
    if not fixed_scale:
        b = g1 * z1 + g2 * z2 + G1 * z0
        d = (g11 + g12) * z1 + (g12 + g22) * z2 + G2 * z0
        e = g11 * z1**2 + 2.0 * g12 * z1 * z2 + g22 * z2**2 + G2 * z0**2
        h_bs = x.T @ ((d + a) / sigma)
        h_ss = float(np.sum(e + b))
        gradient = np.append(gradient, -np.sum(b) - np.sum(exact))
        hessian = np.block([[hessian, h_bs[:, None]], [h_bs[None, :], np.array([[h_ss]])]])
    return loglik, gradient, hessian


def _aft_loglik(
    beta: Array, sigma: float, x: Array, response: _Response, dist: str, *, Q: float = 0.0
) -> float:
    """The AFT log-likelihood alone, for the quasi-Newton searches."""
    eta = x @ beta
    z1 = (response.y - eta) / sigma
    z2 = (response.y2 - eta) / sigma
    g = _row_pieces(dist, z1, z2, response.code, Q=Q)[0]
    G = _entry_pieces(dist, response.y0, eta, sigma, Q=Q)[0]
    return float(np.sum(g) + np.sum(G) + np.sum(response.jacobian(float(np.log(sigma)))))


def _gengamma_terms(theta: Array, x: Array, response: _Response) -> tuple[float, Array, Array]:
    """Generalized gamma log-likelihood with its gradient and Hessian in `(beta, log sigma, Q)`.

    The derivatives in `(beta, log sigma)` are exact at each `Q`, and those in `Q` are five-point
    differences of them.
    """
    Q = float(theta[-1])
    rest = theta[:-1]
    mid = _aft_terms(rest, x, response, "gengamma", Q=Q)
    h = 1e-3
    sides = [_aft_terms(rest, x, response, "gengamma", Q=Q + d * h) for d in (-2, -1, 1, 2)]
    values = [side[0] for side in sides]
    if not np.isfinite(mid[0]) or not np.all(np.isfinite(values)):
        return -np.inf, np.zeros(0), np.zeros((0, 0))

    def stencil(v: list[Any]) -> Any:
        return (v[0] - 8.0 * v[1] + 8.0 * v[2] - v[3]) / (12.0 * h)

    d_q = stencil(values)
    d_qq = (-values[0] + 16.0 * values[1] - 30.0 * mid[0] + 16.0 * values[2] - values[3]) / (
        12.0 * h**2
    )
    d_q_other = stencil([side[1] for side in sides])
    gradient = np.append(mid[1], d_q)
    hessian = np.block([[mid[2], d_q_other[:, None]], [d_q_other[None, :], np.array([[d_qq]])]])
    return mid[0], gradient, hessian


def _newton_step(info: Array, gradient: Array) -> Array:
    """Solve `info @ step = gradient`, adding a ridge until `info` is positive definite."""
    ridge = 0.0
    scale = max(float(np.max(np.abs(np.diag(info)))), 1.0)
    eye = np.eye(info.shape[0])
    for _ in range(30):
        try:
            factor = np.linalg.cholesky(info + ridge * eye)
        except np.linalg.LinAlgError:
            ridge = 1e-8 * scale if ridge == 0.0 else ridge * 10.0
            continue
        return np.linalg.solve(factor.T, np.linalg.solve(factor, gradient))
    return gradient / scale


def _newton_maximize(
    theta: Array, terms: _Terms, *, max_iter: int = 50, tol: float = 1e-10
) -> tuple[Array, float, Array, bool]:
    """Newton-Raphson from `theta`, halving the step whenever it lowers the log-likelihood.

    `terms(theta)` gives the log-likelihood with its gradient and Hessian. Returns the estimates,
    the log-likelihood, the observed information, and whether the iterations converged.
    """
    current = terms(theta)
    if not np.isfinite(current[0]):
        raise ValueError("The log-likelihood isn't finite at the starting values.")
    converged = False
    for _ in range(max_iter):
        step = _newton_step(-current[2], current[1])
        candidate = terms(theta + step)
        halvings = 0
        while (
            not (np.isfinite(candidate[0]) and candidate[0] >= current[0] - 1e-12) and halvings < 30
        ):
            step = step / 2.0
            halvings += 1
            candidate = terms(theta + step)
        if not (np.isfinite(candidate[0]) and candidate[0] >= current[0] - 1e-12):
            # No step along the Newton direction keeps the log-likelihood finite and no lower,
            # which happens when it's unbounded (a scale heading to 0, say).
            break
        change = candidate[0] - current[0]
        theta = theta + step
        current = candidate
        if abs(change) <= tol * (abs(current[0]) + tol):
            converged = True
            break
    if converged:
        # The log-likelihood settles before the estimates do, so one more step brings them to
        # their limit (Newton-Raphson converges quadratically there).
        step = _newton_step(-current[2], current[1])
        candidate = terms(theta + step)
        if np.isfinite(candidate[0]) and candidate[0] >= current[0] - 1e-12:
            theta = theta + step
            current = candidate
    return theta, float(current[0]), -current[2], converged


def _aft_newton(
    x: Array, response: _Response, dist: str, *, Q: float = 0.0
) -> tuple[Array, float, Array, bool]:
    """Fit the AFT model by Newton-Raphson, starting from least squares on all the rows.

    Least squares takes each interval at the midpoint of its log bounds.
    """
    interval = response.code == 3
    center = np.where(interval, (response.y + response.y2) / 2.0, response.y)
    beta, *_ = np.linalg.lstsq(x, center, rcond=None)
    theta = np.asarray(beta, dtype=float)
    if dist != "exponential":
        spread = float(np.sqrt(np.mean((center - x @ theta) ** 2)))
        theta = np.append(theta, np.log(max(spread, 1e-3)))
    return _newton_maximize(theta, lambda th: _aft_terms(th, x, response, dist, Q=Q))


def _gengamma_newton(x: Array, response: _Response) -> tuple[Array, float, Array, bool]:
    """Fit the generalized gamma, with `theta = (beta, log sigma, Q)`.

    The start is the best of the fits over a grid of fixed values of `Q`, and Newton-Raphson then
    moves all the parameters together.
    """
    best: tuple[float, Array, float] | None = None
    for q in np.arange(-6, 7) * 0.5:
        try:
            theta_q, loglik_q, _, _ = _aft_newton(x, response, "gengamma", Q=float(q))
        except (ValueError, np.linalg.LinAlgError):
            continue
        if np.isfinite(loglik_q) and (best is None or loglik_q > best[0]):
            best = (loglik_q, theta_q, float(q))
    if best is None:
        raise ValueError("The generalized gamma likelihood isn't finite for any starting Q.")
    start = np.append(best[1], best[2])
    return _newton_maximize(start, lambda th: _gengamma_terms(th, x, response))


def _error_quantile(dist: str, p: Array, *, Q: float = 0.0) -> Array:
    r"""Standardized quantile of the error term `W` at probabilities `p`.

    `p` is the cumulative probability of failure, so the returned `w` satisfies $F_W(w) = p$. The
    corresponding time quantile is $\exp(\mu + \sigma w)$.
    """
    if dist in ("weibull", "exponential"):  # minimum extreme value
        return np.log(-np.log1p(-p))
    if dist == "lognormal":
        return norm.ppf(p)
    if dist == "gengamma":
        return _gengamma_quantile(p, Q)
    return logistic.ppf(p)  # loglogistic


def _gengamma_quantile(p: Array, Q: float) -> Array:
    """Quantile of the standardized generalized gamma error distribution."""
    from scipy.special import gammainccinv, gammaincinv

    if Q == 0.0:
        return norm.ppf(p)

    k = Q ** (-2.0)
    # F(w) = p is the lower tail of u = k exp(Q w) for Q > 0 and the upper tail for Q < 0.
    u = gammaincinv(k, p) if Q > 0 else gammainccinv(k, p)
    return np.log(u / k) / Q


def _mean_survival_aft(dist: str, mu: Array, sigma: float, *, Q: float = 0.0) -> Array:
    r"""Closed-form $E[T]$ for each subject under the AFT distribution.

    Returns `np.inf` for log-logistic when `sigma >= 1` (mean is undefined).
    """
    if dist in ("weibull", "exponential"):
        return np.exp(mu) * _sp_gamma(1.0 + sigma)
    if dist == "lognormal":
        return np.exp(mu + 0.5 * sigma**2)
    if dist == "gengamma":
        return _gengamma_mean(mu, sigma, Q)
    # loglogistic
    if sigma < 1.0:
        return np.exp(mu) * np.pi * sigma / np.sin(np.pi * sigma)
    return np.full_like(mu, np.inf)


def _gengamma_mean(mu: Array, sigma: float, Q: float) -> Array:
    r"""$E[T]$ for the generalized gamma distribution.

    With $c = \sigma / Q$, $E[T] = e^\mu \Gamma(k + c) / (k^c \Gamma(k))$ when $k + c > 0$. The
    mean is infinite otherwise.
    """
    if Q == 0.0:
        return np.exp(mu + 0.5 * sigma**2)
    k = Q ** (-2.0)
    shift = sigma / Q
    if k + shift <= 0:
        return np.full_like(mu, np.inf)
    return np.exp(mu + _gengamma_log_moment(k, shift))


def _gengamma_partial_moment(mu: Array, sigma: float, Q: float, t0: Array, *, upper: bool) -> Array:
    r"""$E[T \, 1\{T > t_0\}]$ (`upper=True`) or $E[T \, 1\{T \le t_0\}]$ for the generalized gamma.

    With $c = \sigma / Q$, $T = e^\mu (U/k)^c$ for $U \sim \text{Gamma}(k)$, and
    $E[U^c 1\{U \in A\}] = \Gamma(k + c) / \Gamma(k) \cdot P_{k+c}(A)$, so each part is the mean
    times a regularized incomplete gamma function of shape $k + c$. Needs $k + c > 0$.
    """
    k = Q ** (-2.0)
    shift = sigma / Q
    with np.errstate(divide="ignore"):
        z0 = (np.log(t0) - mu) / sigma
    with np.errstate(over="ignore"):
        u0 = np.exp(Q * z0 + np.log(k))
    # T > t0 is U > u0 for Q > 0 and U < u0 for Q < 0.
    share = _sp_gammaincc(k + shift, u0) if upper == (Q > 0) else _sp_gammainc(k + shift, u0)
    return np.exp(mu + _gengamma_log_moment(k, shift)) * share


def _tail_partial_moment(dist: str, mu: Array, sigma: float, t0: Array, *, Q: float = 0.0) -> Array:
    r"""Compute $\int_{t_0}^\infty S(t)\,dt$ for each subject.

    This is the *tail partial moment* starting at `t0`. When `t0 = 0` it equals `E[T]`, and
    therefore `_mean_survival_aft` is a special case.

    The key identities derived from this quantity are:

    - $E[T - t_0 \mid T > t_0] = \text{tail}(t_0) / S(t_0)$
    - $E[T \mid T > t_0] = t_0 + \text{tail}(t_0) / S(t_0)$
    - $E[\min(T, \tau)] = E[T] - \text{tail}(\tau)$  (when $E[T] < \infty$)

    Closed-form formulas by distribution:

    - **Weibull / Exponential**:
      $e^\mu \Gamma(1+\sigma) \cdot \bar{\Gamma}(\sigma,\, u_0)$ where
      $u_0 = (t_0 / e^\mu)^{1/\sigma}$ and $\bar{\Gamma}$ is the regularized upper incomplete gamma
      function.
    - **Log-normal**:
      $e^{\mu+\sigma^2/2} \Phi(\sigma - z_0) - t_0 \Phi(-z_0)$ where
      $z_0 = (\log t_0 - \mu)/\sigma$.
    - **Log-logistic** ($\sigma < 1$):
      $E[T] \cdot I_{S(t_0)}(1-\sigma,\, \sigma)$ where $I_x$ is the regularized incomplete Beta
      function and $S(t_0) = \operatorname{logistic.sf}(z_0)$.
    - **Log-logistic** ($\sigma \ge 1$): numerical integration via `scipy.integrate.quad`.
    - **Generalized gamma** ($k + \sigma/Q > 0$): $E[T \, 1\{T > t_0\}] - t_0 S(t_0)$, the first
      part a regularized incomplete gamma function of shape $k + \sigma/Q$ (see
      `_gengamma_partial_moment`). The tail is infinite otherwise.
    """
    t0 = np.broadcast_to(np.asarray(t0, dtype=float), mu.shape).copy()

    if dist in ("weibull", "exponential"):
        lam = np.exp(mu)
        u0 = (t0 / lam) ** (1.0 / sigma)
        return lam * _sp_gamma(1.0 + sigma) * _sp_gammaincc(sigma, u0)

    if dist == "lognormal":
        # Avoid log(0) = -inf warnings; handle t0 = 0 as a special case
        with np.errstate(divide="ignore", invalid="ignore"):
            log_t0 = np.log(np.where(t0 > 0.0, t0, 1.0))
        log_t0 = np.where(t0 > 0.0, log_t0, -np.inf)
        z0 = (log_t0 - mu) / sigma
        term1 = np.exp(mu + 0.5 * sigma**2) * norm.cdf(sigma - z0)
        term2 = np.where(t0 > 0.0, t0 * norm.sf(z0), 0.0)
        return term1 - term2

    if dist == "gengamma":
        if Q == 0.0:
            return _tail_partial_moment("lognormal", mu, sigma, t0)
        if Q ** (-2.0) + sigma / Q <= 0:
            return np.full_like(mu, np.inf)
        with np.errstate(divide="ignore"):
            z0 = (np.log(t0) - mu) / sigma
        s0 = np.exp(_gengamma_log_survival(z0, Q))
        moment = _gengamma_partial_moment(mu, sigma, Q, t0, upper=True)
        return moment - np.where(t0 > 0.0, t0 * s0, 0.0)

    # loglogistic
    with np.errstate(divide="ignore", invalid="ignore"):
        log_t0 = np.log(np.where(t0 > 0.0, t0, 1.0))
    log_t0 = np.where(t0 > 0.0, log_t0, -np.inf)
    z0 = (log_t0 - mu) / sigma
    s0 = logistic.sf(z0)  # S(t0) per subject
    if sigma < 1.0:
        e_t = np.exp(mu) * np.pi * sigma / np.sin(np.pi * sigma)
        return e_t * _sp_betainc(1.0 - sigma, sigma, s0)
    # sigma >= 1: no closed-form; per-subject numerical integration
    from scipy.integrate import quad

    out = np.empty_like(mu)
    for i in range(mu.shape[0]):
        mu_i = float(mu[i])
        t0_i = float(t0[i])

        def _sf(t: float, _mu: float = mu_i) -> float:
            z = (np.log(t) - _mu) / sigma
            return float(logistic.sf(z))

        out[i], _ = quad(_sf, t0_i, np.inf, limit=200)
    return out


def _rmst_value(
    dist: str, mu: Array, sigma: float, tau: float, *, threshold: float = 0.0, Q: float = 0.0
) -> Array:
    r"""$E[\min(T, \tau)]$ per subject, under an optional threshold shift.

    With a threshold $\gamma$, $T = \gamma + T'$ where $T'$ follows the 2-parameter error
    distribution. If $\tau \le \gamma$, $T > \gamma \ge \tau$ almost surely, so
    $E[\min(T, \tau)] = \tau$ trivially. Otherwise $E[\min(T, \tau)] = \gamma +
    E[\min(T', \tau - \gamma)] = \gamma + E[T'] - \text{tail}'(\tau - \gamma)$, reusing the
    2-parameter closed forms on the shifted horizon.
    """
    if tau <= threshold:
        return np.full_like(mu, tau)
    tau_shifted = tau - threshold
    gengamma_finite = dist == "gengamma" and Q != 0.0 and Q ** (-2.0) + sigma / Q > 0
    if gengamma_finite:
        # E[min(T, tau)] = E[T 1{T <= tau}] + tau S(tau), which avoids subtracting the tail from
        # the mean.
        tau_arr = np.full_like(mu, tau_shifted)
        s_tau = np.exp(_gengamma_log_survival((np.log(tau_shifted) - mu) / sigma, Q))
        lower = _gengamma_partial_moment(mu, sigma, Q, tau_arr, upper=False)
        return threshold + lower + tau_shifted * s_tau
    if (dist == "loglogistic" and sigma >= 1.0) or (dist == "gengamma" and Q != 0.0):
        # E[T'] = inf; integrate S' from 0 to tau_shifted directly.
        from scipy.integrate import quad

        out = np.empty_like(mu)
        for i in range(mu.shape[0]):
            mu_i = float(mu[i])

            def _sf(t: float, _mu: float = mu_i) -> float:
                z = np.atleast_1d((np.log(t) - _mu) / sigma)
                _, log_s = _log_density_survival(dist, z, Q=Q)
                return float(np.exp(log_s[0]))

            val, _ = quad(_sf, 0.0, tau_shifted, limit=200)
            out[i] = val
        return threshold + out
    tau_arr = np.full_like(mu, tau_shifted)
    return (
        threshold
        + _mean_survival_aft(dist, mu, sigma, Q=Q)
        - _tail_partial_moment(dist, mu, sigma, tau_arr, Q=Q)
    )


def _location_tail(error: str, a: Array) -> Array:
    r"""$\int_a^\infty S_W(w)\,dw$ for the standard error `W` of a location-scale distribution.

    `error` names the log-time distribution with the same error. The integral is $E_1(e^a)$ (the
    exponential integral) for the minimum extreme value, $\phi(a) - a \bar\Phi(a)$ for the normal,
    and $\log(1 + e^{-a})$ for the logistic. Far below 0, $E_1(e^a)$ is $-\gamma - a + e^a$ to
    double precision.
    """
    if error == "weibull":
        with np.errstate(under="ignore"):
            e = np.exp(np.maximum(a, -30.0))
        return np.where(a < -30.0, -np.euler_gamma - a + np.exp(a), _sp_exp1(e))
    if error == "lognormal":
        return norm.pdf(a) - a * norm.sf(a)
    return np.logaddexp(0.0, -a)


def _location_mean(error: str) -> float:
    """The mean of the standard error `W`: minus Euler's constant for the minimum extreme value,
    and 0 for the normal and the logistic."""
    return -float(np.euler_gamma) if error == "weibull" else 0.0


def _location_rmst(error: str, mu: Array, sigma: float, tau: float) -> Array:
    r"""The area under the survival curve from 0 to `tau` for `T = mu + sigma W`.

    That's $\sigma (\text{tail}(z_0) - \text{tail}(z_\tau))$, with $z_t = (t - \mu) / \sigma$ and
    the tail integral of `_location_tail`.
    """
    return sigma * (_location_tail(error, -mu / sigma) - _location_tail(error, (tau - mu) / sigma))


def _num_hessian(fn: Any, x: Array, rel_step: float = 1e-5) -> Array:
    """Central-difference Hessian of a scalar function at `x`."""
    n = x.shape[0]
    h = rel_step * (np.abs(x) + rel_step)
    hess = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            xi = np.zeros(n)
            xj = np.zeros(n)
            xi[i] = h[i]
            xj[j] = h[j]
            f_pp = fn(x + xi + xj)
            f_pm = fn(x + xi - xj)
            f_mp = fn(x - xi + xj)
            f_mm = fn(x - xi - xj)
            value = (f_pp - f_pm - f_mp + f_mm) / (4.0 * h[i] * h[j])
            hess[i, j] = value
            hess[j, i] = value
    return hess


class AFT:
    r"""Parametric accelerated failure time model.

    While the Cox proportional hazards model leaves the baseline hazard unspecified, AFT models
    assume a fully parametric distribution for survival times and model how covariates accelerate or
    decelerate the "clock" of failure. Specifically,
    $\log(T) = \mu + \beta^\top x + \sigma\varepsilon$, where $T$ is survival time, $\beta$ are
    log-time-scale coefficients, $\sigma$ is a scale parameter, and $\varepsilon$ follows a
    specified error distribution (e.g., extreme-value, logistic, normal). This means a unit increase
    in covariate $x$ multiplies survival time by $\exp(\beta)$.

    AFT models are useful when you want explicit, interpretable survival time predictions or when
    the parametric assumptions are reasonable. Unlike Cox models, they require choosing a
    distributional family (Weibull, exponential, lognormal, loglogistic, or generalized gamma).
    Call `fit()` with a right-, left-, or interval-censored `Surv` response (or a counting-process
    one, for delayed entry) and a design matrix. The model automatically adds an intercept and
    estimates coefficients (on the log-time scale), the scale parameter, and standard errors via
    maximum likelihood.

    The likelihood is maximized by Newton-Raphson with exact derivatives in the coefficients and
    the log scale. Coefficients on the log-time scale can be exponentiated to obtain
    time-acceleration ratios: $\exp(\beta)$ is the multiplicative effect on median or mean survival.
    The model also supports prediction of survival probabilities and quantiles at future times given
    covariate values.

    Parameters
    ----------
    dist
        Error distribution: `"weibull"` (default), `"exponential"`, `"lognormal"`, `"loglogistic"`,
        or `"gengamma"` (generalized gamma). The generalized gamma encompasses Weibull and
        log-normal as special cases, making it useful for distribution selection via likelihood
        ratio tests (see `test_distributions()`). Its shape $Q$ is estimated along with the
        coefficients and the scale, and its estimate and standard error are in `Q_` and `Q_se_`.
    conf_level
        Confidence level for coefficient intervals (the default is `0.95`).
    method
        Estimation method: `"mle"` (default, ordinary maximum likelihood) or `"mps"` (maximum
        product of spacings). MPS replaces each exact observation's density contribution with
        the gap between consecutive order statistics on the CDF scale, which stays bounded where
        MLE's density can diverge; see `threshold` for when this matters. With covariates, the
        order of the standardized times changes with the coefficients, so the MPS objective has
        many local optima. The search starts from the MLE and stops at a nearby one, so treat
        these estimates as approximate. MPS doesn't support delayed entry.
    threshold
        If `True`, fit a three-parameter model with a location/threshold parameter $\gamma$: $T =
        \gamma + T'$, where $T'$ follows the ordinary 2-parameter `dist`. Not supported for
        `dist="gengamma"`. `method="mle"` with `threshold=True` can drive $\gamma$ toward the
        smallest observed time, where the likelihood is unbounded for some distributions;
        `method="mps"` is recommended in that case (a warning is raised otherwise).

    Returns
    -------
    Fitted estimator
        Call `fit()` to produce a fitted estimator with cached results (`coef_`, `scale_`,
        `threshold_`, `std_error_`{.gd-no-link}, `z_`, `p_value_`, `conf_low_`{.gd-no-link},
        `conf_high_`{.gd-no-link}, `loglik_`, `aic_`, `bic_`), accessible as arrays or exported to
        DataFrames.

    Details
    -------
    Call `fit(surv, covariates)` with a right-, left-, interval-censored, or counting-process
    `Surv` response and a covariate design (a 2-D array or a dataframe). An intercept is added
    automatically, and rows with missing covariates are dropped. Results are exposed as arrays
    (`coef_`, `scale_`, `std_error_`{.gd-no-link}, `z_`, `p_value_`) and as tidy frames via
    `to_frame()` (optionally `format=`) and `greenwood.tidy`.

    The location-scale distributions (`"extreme"`, `"logistic"`, and `"gaussian"`) are the
    Weibull, log-logistic, and log-normal models with the log taken out: the same error, on the
    time itself. A coefficient is then a difference in time, not the log of a time ratio.
    Predictions follow the same scale. A quantile is $\beta^\top x + \sigma w_p$, the mean is
    $\beta^\top x + \sigma E[\varepsilon]$, and the restricted mean is the area under the
    survival curve from 0 to `tau`. A counting-process response conditions each row on surviving
    past its start, 0 included, since the time can be negative.

    Examples
    --------
    Fit a Weibull AFT model to the bundled `lung` dataset with `age` and `sex` as covariates.
    Printing the fitted object reports the coefficients (on the log-time scale), the scale, and the
    log-likelihood.

    ```{python}
    import greenwood as gw

    lung = gw.load_dataset("lung", backend="polars")

    # Fit a Weibull AFT model with age and sex as covariates
    aft = gw.AFT(dist="weibull").fit("Surv(time, status) ~ age + sex", data=lung)
    aft
    ```
    """

    def __init__(
        self,
        dist: str = "weibull",
        *,
        conf_level: float = 0.95,
        method: str = "mle",
        threshold: bool = False,
    ) -> None:
        if dist not in _DISTS:
            raise ValueError(f"dist must be one of {sorted(_DISTS)}, got {dist!r}.")
        if not 0.0 < conf_level < 1.0:
            raise ValueError(f"conf_level must be in (0, 1), got {conf_level}.")
        if method not in ("mle", "mps"):
            raise ValueError(f"method must be 'mle' or 'mps', got {method!r}.")
        if threshold and dist == "gengamma":
            raise ValueError("threshold=True is not supported for dist='gengamma'.")
        if threshold and dist in _LOCATION_ERRORS:
            raise ValueError(
                f"threshold=True is not supported for dist={dist!r}, whose location already "
                "shifts the time."
            )
        if threshold and method == "mle":
            warnings.warn(
                "threshold=True with method='mle' can drive the threshold toward the smallest "
                "observed time, where the likelihood is unbounded for some distributions. "
                "method='mps' is recommended instead.",
                stacklevel=2,
            )
        self.dist = dist
        self.conf_level = conf_level
        self.method = method
        self.threshold = threshold

    def __repr__(self) -> str:
        if getattr(self, "coef_", None) is None:
            return (
                f"AFT(dist={self.dist!r}, conf_level={self.conf_level}, "
                f"method={self.method!r}, threshold={self.threshold}) <unfitted>"
            )
        from ._repr import align_table, fixed, num

        rows = [
            [num(c), num(se), fixed(z, 3), num(p)]
            for c, se, z, p in zip(self.coef_, self.std_error_, self.z_, self.p_value_, strict=True)
        ]
        table = align_table(["coef", "se(coef)", "z", "p"], rows, list(self.term_names_))
        header = f"AFT (accelerated failure time model, dist={self.dist!r}"
        if self.method != "mle":
            header += f", method={self.method!r}"
        header += ")"
        lines = [
            header,
            "",
            table,
            "",
            f"Scale = {num(self.scale_)}",
        ]
        if self.Q_ is not None:
            lines.append(f"Q = {num(self.Q_)}")
        if self.threshold:
            lines.append(f"Threshold = {num(self.threshold_)}")
        lines.extend(
            [
                f"n = {self.n_}, events = {self.n_event_}{dropped_note(self)}",
                f"Log-likelihood = {num(self.loglik_)}",
            ]
        )
        return "\n".join(lines)

    def fit(self, surv: Surv | Outcome | str, covariates: Any = None, *, data: Any = None) -> AFT:
        r"""Fit the accelerated failure time model to survival data.

        Fits a parametric accelerated failure time (AFT) model to a right-, left-, or
        interval-censored response and covariates. The AFT models the log-survival time as a
        linear regression on covariates plus a random error from a specified parametric
        distribution (Weibull, exponential, log-normal, log-logistic, or generalized gamma). An
        intercept is added automatically. The location-scale distributions (`"extreme"`,
        `"logistic"`, and `"gaussian"`) model the time itself instead, so their times can be 0
        or negative and a coefficient adds to the time.

        The AFT is a parametric alternative to Cox regression, providing a fully specified survival
        distribution at the cost of stronger distributional assumptions. Unlike Cox, AFT supports
        median survival predictions and is naturally interpreted on the log-time scale: a
        coefficient of 0.1 means the covariate multiplies survival time by $\exp(0.1)$. Results are
        stored in the fitted object as coefficient arrays and can be exported to DataFrames.

        Parameters
        ----------
        surv
            A `Surv` response. A right-censored one is built with `gw.Surv(time=..., event=...)`,
            a left-censored one with `type="left"`, and an interval-censored one with
            `type="interval"` or `type="interval2"`. A counting-process (start, stop] response,
            `gw.Surv(time=start, time2=stop, event=...)`, gives each row's entry time (see
            Details). An `Outcome` or a formula string such as
            `'Surv(time, status == 2) ~ age + sex'` is also accepted, with its columns read from
            `data`. The right-hand side sets `covariates`.
        covariates
            A dataframe (pandas or polars), a 2-D array, or a formula string (e.g., `"age + sex"`)
            evaluated against the `data` argument.
            A list of column names in `data` also works.
        data
            A data frame (pandas, Polars, PyArrow, DuckDB, a lazy frame, ...) holding the columns
            named by the response and `covariates`. When `surv`{.gd-no-link} is an `Outcome` or a
            formula, rows with a missing value in any column used are dropped before fitting. A
            missing interval bound is the exception, since it leaves that side of the interval
            open. Covariate formula strings and lists of column names are also resolved here.

        Returns
        -------
        AFT
            The fitted estimator object itself (for method chaining) with cached coefficient arrays
            (`coef_`, `std_error_`{.gd-no-link}, `z_`, `p_value_`), scale parameter (`scale_`),
            threshold (`threshold_`, `0.0` unless `threshold=True`), and log-likelihood (`loglik_`).

        Details
        -------
        The AFT model parameterizes log-survival time as $\log(T) = X\beta + \sigma\varepsilon$,
        where $X$ is the design matrix, $\beta$ are coefficients, $\sigma$ is a scale parameter, and
        $\varepsilon$ is an error term from the chosen distribution. The survival function is then
        $S(t \mid X) = P(T > t \mid X) = G((\log(t) - X\beta) / \sigma)$, where $G$ is the survival
        function of the error distribution.

        Estimation uses maximum likelihood by default (`method="mle"`), maximized by Newton-Raphson.
        A three-parameter fit uses a bounded quasi-Newton search instead, since the threshold has to
        stay below the smallest observed time.
        Exponential and Weibull models are nested special cases; log-normal and log-logistic offer
        different tail behaviors. With `threshold=True`, $T = \gamma + T'$ for a location parameter
        $\gamma \ge 0$ and 2-parameter `dist` $T'$; `method="mps"` (maximum product of spacings)
        replaces each exact observation's density with the gap between consecutive order
        statistics on the CDF scale, which stays bounded where the ordinary likelihood can diverge
        as $\gamma$ approaches the smallest observed time.

        Each row adds the log-likelihood of what's known about it. An exact time adds its log
        density, a right-censored one its log survival, a left-censored one its log CDF, and an
        interval the log of the probability between its bounds. An interval whose lower bound is 0
        (or missing) is left-censored at its upper bound, one with no upper bound is right-censored,
        and one whose bounds are equal is an exact time. Under `method="mps"`, only exact rows enter
        the spacings, and every censored row keeps its log-likelihood term.

        A counting-process response gives each row an entry time, for subjects who come under
        observation some time after the origin (left truncation, or delayed entry). A row that
        entered at time $t_0 > 0$ is conditioned on surviving to $t_0$, so its likelihood is divided
        by $S(t_0 \mid x)$. A subject split into several (start, stop] rows gets the same fit as one
        row over the whole span, so time-varying covariates can change between the rows. Each row
        is still conditioned on its own start, which treats it as left-truncated there. With
        `threshold=True`, an entry time at or below the threshold adds no term. `method="mps"`
        isn't supported with delayed entry, and neither are deviance residuals.

        For a location-scale distribution, an interval's lower bound can be 0 or negative, so
        only a missing one makes it left-censored. Every row of a counting-process response is
        conditioned on surviving past its start, 0 included.

        Examples
        --------
        Fit a log-normal AFT model on the bundled `lung` dataset with `age` and `sex` as covariates:

        ```{python}
        import greenwood as gw

        lung = gw.load_dataset("lung", backend="polars")

        # Fit a log-normal AFT model
        aft = gw.AFT(dist="lognormal").fit("Surv(time, status) ~ age + sex", data=lung)
        aft
        ```

        The response and covariates can also be given separately, with an `Outcome` naming the
        response columns and a right-hand-side formula for the covariates:

        ```{python}
        death = gw.Outcome.surv(time="time", event="status")
        aft_weibull = gw.AFT(dist="weibull").fit(death, covariates="age + sex", data=lung)
        aft_weibull
        ```

        When deaths are only known to fall between clinic visits, give each one the visits on
        either side of it. Here visits come every 90 days. A death before the first visit has a
        lower bound of 0, so it's left-censored at 90 days. A censored patient has no upper bound,
        so a missing `upper` keeps that row right-censored:

        ```{python}
        import polars as pl

        visit = ((pl.col("time") - 1) // 90) * 90
        died = pl.col("status") == 2
        visits = lung.with_columns(
            lower=pl.when(died).then(visit).otherwise(pl.col("time")),
            upper=pl.when(died).then(visit + 90),
        )

        gw.AFT(dist="weibull").fit("Surv(lower, upper, type='interval2') ~ age + sex", data=visits)
        ```

        Patients who join a study some time after diagnosis are only seen if they're still alive
        then. Suppose each one joined a tenth of the way into their follow-up. The entry time is
        the start of a counting-process response, and each row's likelihood is conditioned on
        surviving to it:

        ```{python}
        late = lung.with_columns(entry=pl.col("time") // 10)

        gw.AFT(dist="weibull").fit("Surv(entry, time, status) ~ age + sex", data=late)
        ```
        """
        bound = bind_fit_inputs(
            surv,
            data=data,
            designs={"covariates": covariates},
            rhs_to="covariates",
            required=("covariates",),
            estimator="AFT",
        )
        surv = bound.surv
        covariates = bound.designs["covariates"]
        data = bound.data
        self._n_input = bound.n_input
        self.n_dropped_ = bound.n_dropped

        design, cov_names, self._design_spec = _design_matrix_spec(covariates, data)
        if design.shape[0] != surv.n:
            raise ValueError("Covariates and response must have the same number of rows.")

        log_scale = self._log_scale
        error = self._error
        time, time2, code = _censored_times(surv, estimator="AFT", positive=log_scale)
        entry = _entry_times(surv)
        if not log_scale and surv.start is None:
            # On the time scale itself, every start of a counting-process row is an entry time
            # (0 included), so the other responses have none.
            entry = np.full(surv.n, -np.inf)
        with np.errstate(invalid="ignore"):
            usable = (time > 0) if log_scale else np.isfinite(time)
            keep = (~np.isnan(design).any(axis=1)) & ~np.isnan(code) & ~np.isnan(entry) & usable
        design, time, time2, code = design[keep], time[keep], time2[keep], code[keep]
        entry = entry[keep]
        delayed = (entry > 0) if log_scale else np.isfinite(entry)
        if self.method == "mps" and np.any(delayed):
            raise ValueError(
                "method='mps' doesn't support delayed entry, since the spacings don't condition "
                "on each row's entry time. Use method='mle'."
            )

        x = np.column_stack([np.ones(design.shape[0]), design])
        names = ["(Intercept)", *cov_names]
        n_coef = x.shape[1]
        has_scale = self.dist != "exponential"
        has_Q = self.dist == "gengamma"
        has_threshold = self.threshold
        # The smallest time is an interval's lower bound or a left-censored row's upper bound.
        t_min = float(time.min())
        # Keep the threshold strictly below every observed time (censored or exact): the
        # likelihood/spacings need log(time - threshold) to be defined for all of them.
        gamma_bound = t_min - 1e-6 * max(t_min, 1.0)

        def _response_at(gamma: float) -> _Response:
            if not log_scale:
                return _Response(time, time2, code, entry, log_scale=False)
            return _Response(
                np.log(np.clip(time - gamma, 1e-300, None)),
                np.log(np.clip(time2 - gamma, 1e-300, None)),
                code,
                _log_entry(entry, gamma),
            )

        def _unpack(params: Array) -> tuple[Array, float, float, float]:
            beta = params[:n_coef]
            sigma = float(np.exp(params[n_coef])) if has_scale else 1.0
            q_val = float(params[n_coef + 1]) if has_Q else 0.0
            gamma = float(params[-1]) if has_threshold else 0.0
            return beta, sigma, q_val, gamma

        exact = code == 1
        # A right-censored response keeps the plain density-and-survival form, whose values the
        # threshold search was tuned on.
        right_only = bool(np.all((code == 0) | exact))
        event = exact.astype(float)

        def neg_loglik(params: Array) -> float:
            beta, sigma, q_val, gamma = _unpack(params)
            response = _response_at(gamma)
            if not right_only:
                return -_aft_loglik(beta, sigma, x, response, error, Q=q_val)
            eta = x @ beta
            z = (response.y - eta) / sigma
            log_f, log_s = _log_density_survival(error, z, Q=q_val)
            log_sigma = float(params[n_coef]) if has_scale else 0.0
            ll = event * log_f + (1.0 - event) * log_s + response.jacobian(log_sigma)
            entered = _entry_pieces(error, response.y0, eta, sigma, Q=q_val)[0]
            return -float(ll.sum() + entered.sum())

        def neg_mps(params: Array) -> float:
            r"""Negative maximum-product-of-spacings objective (Cheng & Amin 1983).

            Exact observations contribute consecutive gaps between sorted CDF values (bounded,
            unlike a raw density, so a threshold parameter cannot drive this to $-\infty$).
            Censored observations keep their ordinary log-likelihood terms (Cheng & Stephens
            1989): $\log S$ when right-censored, $\log F$ when left-censored, and the log of the
            probability between the bounds when interval-censored. Every subject's error is
            standardized to the same distribution regardless of covariates, so sorting by $z$
            generalizes the univariate spacing construction to the regression setting.
            """
            beta, sigma, q_val, gamma = _unpack(params)
            response = _response_at(gamma)
            eta = x @ beta
            z = (response.y - eta) / sigma
            obj = 0.0
            if (~exact).any():
                if right_only:
                    g = _log_density_survival(error, z[~exact], Q=q_val)[1]
                else:
                    z2 = (response.y2 - eta) / sigma
                    g = _row_pieces(error, z[~exact], z2[~exact], code[~exact], Q=q_val)[0]
                obj += float(g.sum())
            if exact.any():
                z_exact = np.sort(z[exact])
                cdf = _cdf(error, z_exact, Q=q_val)
                u = np.concatenate(([0.0], cdf, [1.0]))
                spacing = np.clip(np.diff(u), 1e-300, None)
                obj += float(np.log(spacing).sum())
            return -obj

        objective = neg_mps if self.method == "mps" else neg_loglik

        n_extra = (1 if has_scale else 0) + (1 if has_Q else 0)
        x0 = np.zeros(n_coef + n_extra)
        if has_threshold:
            x0[0] = float(np.log(time).mean())
        mle_info: Array | None = None
        if not has_threshold:
            # Newton-Raphson on the exact derivatives. The generalized gamma starts from the best
            # of a grid of fixed-Q fits, since its likelihood is often flat in Q. Under
            # method="mps", the MLE is the starting point: MPS and MLE are asymptotically
            # equivalent, and the MPS objective's sort-induced kinks make a naive start harder.
            if has_Q:
                x0, _, mle_info, converged = _gengamma_newton(x, _response_at(0.0))
            else:
                x0, _, mle_info, converged = _aft_newton(x, _response_at(0.0), error)
            if not converged:
                warnings.warn(f"The {self.dist} AFT fit didn't converge.", stacklevel=2)
        elif self.method == "mps":
            # A threshold fit under method="mps" starts from a quasi-Newton MLE.
            res_mle_warm = minimize(
                neg_loglik, x0, method="BFGS", options={"gtol": 1e-8, "maxiter": 1000}
            )
            x0 = res_mle_warm.x

        if has_threshold:
            # The threshold parameter is bounded (0 <= gamma < t_min), which BFGS cannot express,
            # and its objective can be poorly behaved near the boundary (that's the whole reason
            # method="mps" exists), so a bounded optimizer with a few restarts is used instead of
            # plain BFGS.
            bounds = [(None, None)] * (n_coef + n_extra) + [(0.0, gamma_bound)]

            def _fit_bounded(obj_fn: Any, x0_base: Array) -> Any:
                best_fit = None
                for frac in (0.0, 0.3, 0.6, 0.9):
                    gamma0 = frac * gamma_bound
                    x0_t = x0_base.copy()
                    x0_t[0] = float(np.log(np.clip(time - gamma0, 1e-6, None)).mean())
                    x0_t = np.concatenate([x0_t, [gamma0]])
                    # (The search can step where the objective is infinite, and its finite
                    # differences there are undefined.)
                    with np.errstate(invalid="ignore"):
                        res_t = minimize(
                            obj_fn,
                            x0_t,
                            method="L-BFGS-B",
                            bounds=bounds,
                            options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-10},
                        )
                    if best_fit is None or res_t.fun < best_fit.fun:
                        best_fit = res_t
                return best_fit

            # Joint (covariates, threshold) estimation can have more than one near-tied local
            # optimum, and picking whichever has the lowest raw objective across a generic grid
            # can land on a degenerate one (coefficients collapsed toward 0, threshold absorbing
            # their explanatory power). The MLE fit's own multi-start grid is trusted as the
            # sensible region; method="mps" only refines *from* it rather than re-searching the
            # grid under its own objective, so it inherits MLE's answer everywhere except where
            # MPS is specifically meant to correct it (the threshold hugging the boundary).
            mle_threshold_fit = _fit_bounded(neg_loglik, x0)
            if self.method == "mle":
                result = mle_threshold_fit
            else:
                result = minimize(
                    objective,
                    mle_threshold_fit.x,
                    method="L-BFGS-B",
                    bounds=bounds,
                    options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-10},
                )
            params = result.x
        elif self.method == "mle":
            params = x0
        else:
            params = minimize(
                objective, x0, method="BFGS", options={"gtol": 1e-8, "maxiter": 1000}
            ).x
        if mle_info is not None and self.method == "mle":
            vcov = np.linalg.inv((mle_info + mle_info.T) / 2.0)
        else:
            vcov = np.linalg.inv(_num_hessian(objective, params))

        self._x = x
        self.term_names_ = names
        self.coef_ = params[:n_coef]
        self.vcov_ = vcov
        diag = np.diag(vcov)
        self.std_error_ = np.sqrt(np.clip(diag[:n_coef], 0.0, None))
        self.scale_ = float(np.exp(params[n_coef])) if has_scale else 1.0
        if has_scale:
            scale_var = diag[n_coef]
            self.log_scale_se_ = float(np.sqrt(max(scale_var, 0.0)))
        else:
            self.log_scale_se_ = None
        if has_Q:
            self.Q_ = float(params[n_coef + 1])
            q_var = diag[n_coef + 1]
            self.Q_se_ = float(np.sqrt(max(q_var, 0.0)))
        else:
            self.Q_: float | None = None  # type: ignore[no-redef]
            self.Q_se_: float | None = None  # type: ignore[no-redef]
        self.threshold_ = float(params[-1]) if has_threshold else 0.0
        # loglik_ is always the ordinary AFT log-likelihood at the final estimates, even when
        # method="mps" optimized a different objective, so AIC/BIC stay comparable across methods.
        self.loglik_ = -neg_loglik(params)
        self.n_ = int(keep.sum())
        self.n_dropped_ = max(getattr(self, "_n_input", self.n_) - self.n_, 0)
        # Every row that isn't right-censored holds an event, at a known time or within bounds.
        self.n_event_ = int(np.sum(code != 0))
        self._response = _response_at(self.threshold_)

        z = float(norm.ppf(1.0 - (1.0 - self.conf_level) / 2.0))
        self.z_ = self.coef_ / self.std_error_
        self.p_value_ = 2.0 * norm.sf(np.abs(self.z_))
        self.conf_low_ = self.coef_ - z * self.std_error_
        self.conf_high_ = self.coef_ + z * self.std_error_
        return self

    @property
    def _error(self) -> str:
        """The log-time distribution whose error `W` the model uses (`dist` itself, except for a
        location-scale distribution)."""
        return _LOCATION_ERRORS.get(self.dist, self.dist)

    @property
    def _log_scale(self) -> bool:
        """Whether the model is for the log of the time, rather than the time itself."""
        return self.dist not in _LOCATION_ERRORS

    @property
    def _q(self) -> float:
        """Return Q for gengamma, 0.0 otherwise."""
        return self.Q_ if self.Q_ is not None else 0.0

    def _design(self, newdata: Any) -> Array:
        """Build the intercept-prepended design matrix for `newdata` (or the training data)."""
        if newdata is None:
            return self._x
        design = self._design_spec.transform(newdata)
        return np.column_stack([np.ones(design.shape[0]), design])

    def _survival_pdf(self, z: Array) -> Array:
        """PDF of the standardized error distribution at z-values.

        Parameters
        ----------
        z
            Standardized values where z = (log(t) - mu) / sigma. Can be any shape.

        Returns
        -------
        Array
            PDF values, same shape as input.
        """
        if self._error in ("weibull", "exponential"):  # minimum extreme value
            return np.exp(z - np.exp(z))
        if self._error == "lognormal":
            return norm.pdf(z)
        if self._error == "gengamma":
            log_f, _ = _gengamma_log_density_survival(z, self._q)
            return np.exp(log_f)
        # loglogistic
        return logistic.pdf(z)

    def _theta(self) -> Array:
        """The fitted parameters in the order of `vcov_`: beta, log sigma, Q, and the threshold."""
        parts = [self.coef_]
        if self.dist != "exponential":
            parts.append(np.array([np.log(self.scale_)]))
        if self.Q_ is not None:
            parts.append(np.array([self.Q_]))
        if self.threshold:
            parts.append(np.array([self.threshold_]))
        return np.concatenate(parts)

    def _unpack_theta(self, theta: Array) -> tuple[Array, float, float, float]:
        """Split a parameter vector into the coefficients, sigma, Q, and the threshold."""
        n_coef = self.coef_.shape[0]
        sigma = 1.0 if self.dist == "exponential" else float(np.exp(theta[n_coef]))
        q = float(theta[n_coef + 1]) if self.Q_ is not None else 0.0
        gamma = float(theta[-1]) if self.threshold else 0.0
        return theta[:n_coef], sigma, q, gamma

    def _survival_se(self, x: Array, times: Array) -> Array:
        r"""Standard error of the survival predictions, by the delta method.

        With $z = (\log(t - \gamma) - \mu) / \sigma$ and $S(t) = S_0(z)$, the standard error is
        $f_0(z) \, \text{SE}(z)$, where $f_0$ is the error's density. $\text{SE}(z)$ uses the full
        parameter variance. The gradient of $z$ is $-x / \sigma$ in the coefficients, $-z$ in
        $\log \sigma$, and $-1 / ((t - \gamma) \sigma)$ in the threshold. For the generalized
        gamma, a change in $Q$ is carried onto $z$ as the change in $z$ that moves survival as
        much at the estimated $Q$, $(\partial \log S_0 / \partial Q) / (\partial \log S_0 /
        \partial z)$.

        Parameters
        ----------
        x
            Design matrix (n_subjects, n_features), with the intercept.
        times
            Query times (n_times,).

        Returns
        -------
        Array
            Standard errors of survival predictions, shape (n_times, n_subjects).
        """
        z, se_z, live = self._z_se(x, times)
        return np.where(live[:, None], self._survival_pdf(z) * se_z, 0.0)

    def _z_se(self, x: Array, times: Array) -> tuple[Array, Array, Array]:
        """The standardized `z` at each time and subject, its standard error, and which times
        are past the threshold (where `z` is defined)."""
        n_coef = x.shape[1]
        sigma = self.scale_
        mu = x @ self.coef_
        if self._log_scale:
            shifted = times - self.threshold_
            live = shifted > 0.0
            safe = np.where(live, shifted, 1.0)
            y = np.log(safe)
        else:
            live = np.ones(times.shape, dtype=bool)
            safe = times
            y = times
        z = (y[:, None] - mu[None, :]) / sigma  # (n_times, n_subjects)

        grad = np.zeros((*z.shape, self.vcov_.shape[0]))
        grad[:, :, :n_coef] = -x[None, :, :] / sigma
        if self.dist != "exponential":
            grad[:, :, n_coef] = -z
        if self.Q_ is not None:
            h = 1e-3
            sides = [_gengamma_log_survival(z, self.Q_ + d * h) for d in (-2, -1, 1, 2)]
            d_log_s = (sides[0] - 8.0 * sides[1] + 8.0 * sides[2] - sides[3]) / (12.0 * h)
            log_f, log_s = _gengamma_log_density_survival(z, self.Q_)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                dz_dq = d_log_s / -np.exp(log_f - log_s)
            grad[:, :, n_coef + 1] = np.where(np.isfinite(dz_dq), dz_dq, 0.0)
        if self.threshold:
            grad[:, :, -1] = (-1.0 / (safe * sigma))[:, None]
        grad[~live] = 0.0
        var = np.einsum("tsi,ij,tsj->ts", grad, self.vcov_, grad)
        return z, np.sqrt(np.clip(var, 0.0, None)), live

    def _rmst_se(self, x: Array, tau: float) -> Array:
        """Standard error of the restricted mean at `tau` for each subject, by the delta method
        with a central-difference gradient in all the parameters."""
        theta = self._theta()

        def rmst_at(par: Array) -> Array:
            beta, sigma, q, gamma = self._unpack_theta(par)
            if not self._log_scale:
                return _location_rmst(self._error, x @ beta, sigma, tau)
            return _rmst_value(self.dist, x @ beta, sigma, tau, threshold=gamma, Q=q)

        grad = np.zeros((x.shape[0], theta.shape[0]))
        for j in range(theta.shape[0]):
            h = 1e-5 * max(abs(float(theta[j])), 1.0)
            up = theta.copy()
            down = theta.copy()
            up[j] += h
            down[j] -= h
            grad[:, j] = (rmst_at(up) - rmst_at(down)) / (2.0 * h)
        var = np.einsum("si,ij,sj->s", grad, self.vcov_, grad)
        return np.sqrt(np.clip(var, 0.0, None))

    def _quantile_se(self, x: Array, p: Array) -> Array:
        r"""Standard error of the time quantiles $\gamma + \exp(\mu + \sigma w_p)$.

        The delta method uses the full parameter variance. The quantile's gradient is $q x$ in
        the coefficients, $q \sigma w_p$ in $\log \sigma$, $q \sigma \partial w_p / \partial Q$ in
        the generalized gamma's $Q$, and 1 in the threshold, where $q = \exp(\mu + \sigma w_p)$.
        On the time scale itself, the quantile is $\mu + \sigma w_p$, with gradient $x$ in the
        coefficients and $\sigma w_p$ in $\log \sigma$.

        Returns
        -------
        Array
            Standard errors, shape (n_subjects, n_p).
        """
        n_coef = x.shape[1]
        n_params = self.vcov_.shape[0]
        sigma = self.scale_
        w = _error_quantile(self._error, p, Q=self._q)
        if not self._log_scale:
            grad = np.zeros((x.shape[0], p.shape[0], n_params))
            grad[:, :, :n_coef] = x[:, None, :]
            grad[:, :, n_coef] = sigma * w[None, :]
            var = np.einsum("spi,ij,spj->sp", grad, self.vcov_, grad)
            return np.sqrt(np.clip(var, 0.0, None))
        q = np.exp((x @ self.coef_)[:, None] + sigma * w[None, :])  # (n_subjects, n_p)

        grad = np.zeros((*q.shape, n_params))
        grad[:, :, :n_coef] = q[:, :, None] * x[:, None, :]
        if self.dist != "exponential":
            grad[:, :, n_coef] = q * sigma * w[None, :]
        if self.Q_ is not None:
            h = 1e-6 * max(1.0, abs(self.Q_))
            dw = (
                _error_quantile(self.dist, p, Q=self.Q_ + h)
                - _error_quantile(self.dist, p, Q=self.Q_ - h)
            ) / (2.0 * h)
            grad[:, :, n_coef + 1] = q * sigma * dw[None, :]
        if self.threshold:
            grad[:, :, -1] = 1.0
        var = np.einsum("spi,ij,spj->sp", grad, self.vcov_, grad)
        return np.sqrt(np.clip(var, 0.0, None))

    # -- residuals & diagnostics ---------------------------------------------

    _RESIDUAL_TYPES = frozenset(
        {
            "response",
            "cox_snell",
            "martingale",
            "deviance",
            "score",
            "dfbeta",
            "dfbetas",
        }
    )

    def residuals(self, type: str = "martingale", *, format: str | None = None) -> Any:
        r"""Return diagnostic residuals from the fitted AFT model.

        Parameters
        ----------
        type
            Type of residuals to return:

            - `"response"`: Raw residuals on the time scale, $\tilde t_i - \exp(x_i^\top\hat\beta)$.
            Here $\tilde t_i$ is the observed time, or for a censored row the time whose location
            fits that row best (see Details). One per observation. For a location-scale
            distribution, it's $\tilde t_i - x_i^\top\hat\beta$.
            - `"cox_snell"`: $-\log \hat S(t_i \mid x_i)$, the estimated cumulative hazard at the
            observed time. Under a correct model, these follow $\text{Exp}(1)$ for uncensored
            observations. Needs a right-censored or counting-process response. A row that entered
            late at $t_{0i}$ gets the cumulative hazard between the two times,
            $\log \hat S(t_{0i} \mid x_i) - \log \hat S(t_i \mid x_i)$.
            - `"martingale"` (default): $\delta_i - r^{CS}_i$ where $\delta$ is the event indicator
            and $r^{CS}$ is the Cox-Snell residual. Range $(-\infty, 1]$. Needs a right-censored
            or counting-process response.
            - `"deviance"`: Signed likelihood-ratio residuals,
            $\pm\sqrt{2(\ell^{sat}_i - \hat\ell_i)}$. Positive for right-censored observations and
            negative for left-censored ones. An exact or interval-censored row is positive when its
            best-fitting time lies above the fitted one. More symmetrically distributed than
            martingale residuals. Not available with delayed entry.
            - `"score"`: Efficient score residuals (derivative of each observation's log-likelihood
            contribution w.r.t. the coefficients). One row per observation, one column per term.
            - `"dfbeta"`: Approximate change in each coefficient if observation $i$ were deleted.
            One row per observation, one column per term.
            - `"dfbetas"`: Standardized dfbeta (dfbeta divided by the coefficient SE). Comparable
            across covariates on different scales.

        format
            Output format for multi-column residual types: `None` (auto-detect), `"pandas"`,
            `"polars"`, or `"pyarrow"`. Returns a numpy array for `"response"`, `"cox_snell"`,
            `"martingale"`, and `"deviance"`.

        Returns
        -------
        ndarray or DataFrame
            For `"response"`, `"cox_snell"`, `"martingale"`, and `"deviance"`: a 1-D array (one
            value per observation). For all other types: a DataFrame with one column per term.

        Raises
        ------
        ValueError
            If `type` is `"cox_snell"` or `"martingale"` and the response has left- or
            interval-censored rows. Both residuals compare an event indicator with the cumulative
            hazard at a single observed time, which those rows don't have. Also if `type` is
            `"deviance"` and some row entered late.

        Details
        -------
        The deviance and response residuals compare each row's fitted log-likelihood with its
        saturated one, the largest it can reach when the row gets its own location. An exact row
        reaches it at its observed log time, and a right- or left-censored row by letting its
        location run off to infinity (so it contributes 0). An interval-censored row reaches it at
        the location that puts the most probability between its bounds. For the log-normal and
        log-logistic errors that's the interval's midpoint on the log scale. The extreme-value
        error (Weibull and exponential) has its own center in closed form, and the generalized
        gamma's is found numerically.

        The score, `dfbeta`, and `dfbetas` residuals come from each row's score in every parameter,
        including the log scale (and `Q` for the generalized gamma). `dfbeta` is the score matrix
        times the full covariance matrix, keeping the coefficient columns.

        Examples
        --------
        ```{python}
        import greenwood as gw

        lung = gw.load_dataset("lung", backend="polars")
        aft = gw.AFT(dist="weibull").fit("Surv(time, status) ~ age + sex", data=lung)

        aft.residuals(type="martingale")[:5]
        ```

        ```{python}
        aft.residuals(type="dfbeta", format="polars")
        ```
        """
        if type == "response":
            eta = self._x @ self.coef_
            center = self._saturated()[1]
            if not self._log_scale:
                return center - eta
            return np.exp(center) - np.exp(eta)
        if type == "cox_snell":
            return self._cox_snell_residuals()
        if type == "martingale":
            return self._response.exact.astype(float) - self._cox_snell_residuals()
        if type == "deviance":
            if self._response.truncated.any():
                raise ValueError(
                    "Deviance residuals aren't available with delayed entry, since a row's "
                    "saturated fit depends on its entry time."
                )
            g, g1, g2 = self._pieces()[:3]
            best = self._saturated()[0]
            # Signed by the change in location that would raise the row's log-likelihood. The
            # errors are all log-concave, so this is the sign of the Newton step toward the
            # saturated fit.
            return -np.sign(g1 + g2) * np.sqrt(np.clip(2.0 * (best - g), 0.0, None))
        n = len(self.coef_)
        if type == "score":
            scores = self._score_residuals()[:, :n]
            data = {name: scores[:, j] for j, name in enumerate(self.term_names_)}
            return to_dataframe(data, format=format)
        if type in ("dfbeta", "dfbetas"):
            dfb = (self._score_residuals() @ self.vcov_)[:, :n]
            if type == "dfbetas":
                dfb = dfb / self.std_error_[None, :]
            data = {name: dfb[:, j] for j, name in enumerate(self.term_names_)}
            return to_dataframe(data, format=format)
        valid = "', '".join(sorted(self._RESIDUAL_TYPES))
        raise ValueError(f"Unknown residual type {type!r}; use one of '{valid}'.")

    def _pieces(self, *, Q: float | None = None) -> tuple[Array, Array, Array, Array, Array]:
        """Each row's `g`, `g1`, and `g2` at the estimates (see `_row_pieces`), with `z1` and
        `z2`. `Q` overrides the fitted shape."""
        eta = self._x @ self.coef_
        z1 = (self._response.y - eta) / self.scale_
        z2 = (self._response.y2 - eta) / self.scale_
        q = self._q if Q is None else Q
        g, g1, g2 = _row_pieces(self._error, z1, z2, self._response.code, Q=q)[:3]
        return g, g1, g2, z1, z2

    def _entry(self, *, Q: float | None = None) -> tuple[Array, Array, Array]:
        """Each row's left-truncation term `G` at the estimates, with `G1` and `z0` (see
        `_entry_pieces`). `Q` overrides the fitted shape."""
        eta = self._x @ self.coef_
        q = self._q if Q is None else Q
        G, G1, _, z0 = _entry_pieces(self._error, self._response.y0, eta, self.scale_, Q=q)
        return G, G1, z0

    def _saturated(self) -> tuple[Array, Array]:
        r"""Each row's saturated log-likelihood on the `z` scale, and the log-time (or the time,
        for a location-scale distribution) where it's reached (the center of the response
        residual).

        The saturated fit gives each row its own location. A right- or left-censored row can then
        reach probability 1, and an exact row puts its time at the error's mode, $z = 0$. An
        interval-censored row puts the most probability it can between its bounds. With
        $w = (y_2 - y_1) / \sigma$, that's $\tanh(w/4)$ for the logistic, $2\Phi(w/2) - 1$ for
        the normal (both centered on the midpoint), and $e^{-c}(1 - e^{-w})$ for the extreme value
        with $c = w / (e^w - 1)$, at the location $y_1 - \sigma \log c$. The generalized gamma's
        is found numerically.
        """
        from scipy.optimize import minimize_scalar
        from scipy.special import erf

        response = self._response
        code = response.code
        sigma = self.scale_
        q = self._q
        error = self._error
        log_f_0 = float(_error_parts(error, np.zeros(1), Q=q)[0][0])
        best = np.where(code == 1, log_f_0, 0.0)
        center = response.y.copy()
        rows = np.flatnonzero(code == 3)
        if rows.size == 0:
            return best, center
        y1 = response.y[rows]
        y2 = response.y2[rows]
        w = (y2 - y1) / sigma
        if error == "loglogistic":
            best[rows] = np.log(np.tanh(w / 4.0))
            center[rows] = (y1 + y2) / 2.0
        elif error == "lognormal":
            best[rows] = np.log(erf(w / (2.0 * np.sqrt(2.0))))
            center[rows] = (y1 + y2) / 2.0
        elif error in ("weibull", "exponential"):
            c = w / np.expm1(w)
            best[rows] = -c + np.log(-np.expm1(-w))
            center[rows] = y1 - sigma * np.log(c)
        else:
            interval = np.array([3.0])
            for k, i in enumerate(rows):
                bounds = np.array([y1[k], y2[k]])

                def row(eta: float, _b: Array = bounds) -> float:
                    z = (_b - eta) / sigma
                    return -float(_row_pieces("gengamma", z[:1], z[1:], interval, Q=q)[0][0])

                found: Any = minimize_scalar(
                    row,
                    bounds=(y1[k] - 5.0 * sigma, y2[k] + 5.0 * sigma),
                    method="bounded",
                    options={"xatol": 1e-12},
                )
                best[i] = -float(found.fun)
                center[i] = float(found.x)
        return best, center

    def _require_right(self, residual: str) -> None:
        if not self._response.is_right:
            raise ValueError(
                f"{residual} residuals need a right-censored response, since they use the "
                "cumulative hazard at each row's observed or censoring time."
            )

    def _cox_snell_residuals(self) -> Array:
        """Cox-Snell residuals: the estimated cumulative hazard at the observed time, less the
        cumulative hazard at entry for a row that entered late."""
        self._require_right("Cox-Snell and martingale")
        z = (self._response.y - self._x @ self.coef_) / self.scale_
        _, log_s = _log_density_survival(self._error, z, Q=self._q)
        return -log_s - self._entry()[0]

    def _score_residuals(self) -> Array:
        """Each row's score: its log-likelihood's derivatives in every parameter.

        The columns follow `vcov_`: the coefficients, then the log scale, `Q`, and the threshold
        when the model has them.
        """
        response = self._response
        sigma = self.scale_
        exact = response.exact.astype(float)
        _, g1, g2, z1, z2 = self._pieces()
        _, G1, z0 = self._entry()
        a: Array = g1 + g2 + G1
        b: Array = g1 * z1 + g2 * z2 + G1 * z0
        columns = [self._x * (-a / sigma)[:, None]]
        if self.dist != "exponential":
            columns.append((-b - exact)[:, None])
        if self.Q_ is not None:
            h = 1e-3
            sides = [
                self._pieces(Q=self.Q_ + d * h)[0] + self._entry(Q=self.Q_ + d * h)[0]
                for d in (-2, -1, 1, 2)
            ]
            d_q = (sides[0] - 8.0 * sides[1] + 8.0 * sides[2] - sides[3]) / (12.0 * h)
            columns.append(d_q[:, None])
        if self.threshold:
            # d log(t - gamma) / d gamma is -1 / (t - gamma), at each bound and at entry.
            d_y1 = -np.exp(-response.y)
            d_y2 = -np.exp(-response.y2)
            d_y0 = np.where(response.truncated, -np.exp(-response.y0), 0.0)
            columns.append(
                ((g1 / sigma - exact) * d_y1 + (g2 / sigma) * d_y2 + (G1 / sigma) * d_y0)[:, None]
            )
        return np.hstack(columns)

    def predict(
        self,
        newdata: Any = None,
        *,
        type: str = "survival",
        times: Any = None,
        p: Any = 0.5,
        tau: Any = None,
        conditional_after: Any = None,
        ci: bool = False,
        conf_type: str = "log-log",
        format: str | None = None,
    ) -> Any:
        r"""Predict survival times, quantiles, or survival probabilities from the AFT model.

        Generates predictions from a fitted accelerated failure time model. The AFT is a fully
        parametric survival model, so predictions require specifying both the predictor values (via
        `newdata=`) and the type of prediction desired. Pass `newdata=None` to predict for the
        training data (fitted subjects).

        Six prediction types are available:

        1. **Linear predictor** (`type="lp"`): the log-time location $X\beta$, showing how
        covariates shift the log-survival time distribution.

        2. **Quantile** (`type="quantile"`): predicted survival-time quantiles at specified failure
        probabilities (e.g., median survival when $p=0.5$). Useful for clinical summaries like
        "50% of subjects with these covariates survive to time X."

        3. **Survival** (`type="survival"`): survival probabilities $S(t \mid x)$ at specified
        times, returned as a DataFrame for easy visualization. Optionally condition on already
        having survived to a landmark time (`conditional_after=`) for landmark-based predictions.
        With `ci=True`, confidence intervals are included.

        4. **Mean** (`type="mean"`): the expected survival time $E[T]$ (unconditional) or the
        conditional mean $E[T \mid T > t_0]$ when `conditional_after=` is provided. Computed via
        closed-form formulas for all distributions. Returns an array of shape (n_subjects,).

        5. **Mean remaining** (`type="mean_remaining"`): expected remaining lifetime
        $E[T - t_0 \mid T > t_0]$ for subjects known to have survived past `t_0`. Requires
        `conditional_after=`. Returns an array of shape (n_subjects,).

        6. **RMST** (`type="rmst"`): restricted mean survival time $E[\min(T, \tau)]$ up to the
        restriction time `tau`. Requires the `tau` argument. Returns an array of shape
        (n_subjects,).

        Parameters
        ----------
        newdata
            Covariate values for prediction. A DataFrame (Pandas or Polars), 2-D array, or `None`
            (the default). If `None`, uses the training data (design matrix used at fit time). Must
            have the same columns/features as the training data.
            A data frame may also hold other columns. The covariates are picked out by name and
            coded as they were at fit time, so the frame the model was fit on can be passed as is.
        type
            Prediction type (default `"survival"`):

            - `"lp"`: Linear predictor $X\beta$ (log-time location). Returns an array.
            - `"quantile"`: Survival-time quantiles at failure probabilities `p`. Returns a frame
            with `p` column and one column per subject.
            - `"survival"`: Survival probabilities $S(t \mid x)$ at times in `times`. Returns a
            frame with `time` column and one column per subject (one per query time, one per subject
            in newdata).

        times
            Query times for `type="survival"` (ignored for other types). An array-like of floats.
            If `None` (the default), uses an automatic grid based on the fitted distribution (50
            equally spaced times on the log scale, rounded).
        p
            Failure probabilities for `type="quantile"` (ignored for other types). Can be a scalar
            (e.g., `0.5` for median) or array-like. Default is `0.5` (median). Must be in (0, 1).
        tau
            Restriction time for `type="rmst"`. Scalar float giving the upper limit of integration.
            Required when `type="rmst"`, ignored otherwise.
        conditional_after
            For `type="survival"`, optionally compute conditional survival
            $P(T > t \mid T > c) = S(t) / S(c)$. Also used with `type="mean"` and
            `type="mean_remaining"` to condition on surviving past a landmark time $t_0$. Scalar
            (same conditioning time for all subjects) or array-like (one per subject). The default
            is `None` (unconditional).
        ci
            If `True` (survival only), include confidence intervals (`_lower` and `_upper` columns
            per subject). Default is `False`. Not supported with `conditional_after`. The standard
            error of $S(t)$ comes from the delta method with the full parameter variance (the
            coefficients, the log scale, and $Q$ and the threshold when fitted).
        conf_type
            Confidence interval transform (used only if `ci=True` and `type="survival"`):

            - `"log-log"` (default): Log-log transform. Bounds respect the constraint that survival
            $S(t) \in (0, 1)$. Recommended.
            - `"plain"`: Wald bounds without transform. Simple but may produce invalid bounds
            (survival < 0 or > 1).

        format
            Output format for the returned frame (`type="quantile"` or `"survival"`): `None`
            (the default), `"pandas"`, `"polars"`, or `"pyarrow"`. When `None`, a backend is
            auto-detected (Polars, then Pandas, then PyArrow). Ignored for `type="lp"`, `"mean"`,
            `"mean_remaining"`, and `"rmst"` (which always return arrays).

        Returns
        -------
        ndarray or DataFrame
            If `type="lp"`: an array of shape (n_subjects,) containing log-time locations.
            If `type="quantile"`: a DataFrame with columns `p` (failure probabilities) and
            `subject_1`, `subject_2`, etc. containing survival times at each p.
            If `type="survival"`: a DataFrame with columns `time` (query times) and
            `subject_1`, `subject_2`, etc. containing survival probabilities at each time,
            optionally with `_lower` and `_upper` columns for confidence intervals.
            If `type="mean"`: an array of shape (n_subjects,) with $E[T]$ or
            $E[T \mid T > t_0]$.
            If `type="mean_remaining"`: an array of shape (n_subjects,) with
            $E[T - t_0 \mid T > t_0]$.
            If `type="rmst"`: an array of shape (n_subjects,) with $E[\min(T, \tau)]$.

        Details
        -------
        The AFT model assumes $\log(T) = X\beta + \sigma\varepsilon$, where $\varepsilon$
        follows a parametric error distribution (Weibull, lognormal, etc.). Predictions are made
        by evaluating the CDF/survival function of this distribution at covariate-adjusted
        locations. All predictions respect the fitted distribution and scale parameter. If the
        model was fit with `threshold=True`, every time-scale prediction (quantiles, survival
        times, means) is shifted by `threshold_`, and query times at or below `threshold_` report
        $S(t) = 1$ exactly (the event cannot yet have occurred).

        Predictions assume the model is well-specified. For flexible models, consider
        parametric bootstrap to quantify uncertainty.

        Examples
        --------
        Fit a Weibull AFT model on the bundled `lung` dataset, then predict the linear predictor
        (log-time location) for the first two subjects:

        ```{python}
        import greenwood as gw

        # Load data and fit a Weibull AFT model
        lung = gw.load_dataset("lung", backend="polars")
        aft = gw.AFT(dist="weibull").fit("Surv(time, status) ~ age + sex", data=lung)

        # Predict the linear predictor for the first two subjects
        aft.predict(lung[:2], type="lp")
        ```

        Predicted survival-time quantiles for the first two subjects at the lower quartile, median,
        and upper quartile (a table, so pass `format=`):

        ```{python}
        # Predict survival-time quartiles for the first two subjects
        aft.predict(lung[:2], type="quantile", p=[0.25, 0.5, 0.75],
                    format="polars")
        ```

        Read survival probabilities off the fitted curves at chosen times. Here are the estimates at
        180 and 365 days for those same two subjects:

        ```{python}
        # Predict survival probabilities at 180 and 365 days
        aft.predict(lung[:2], type="survival", times=[180, 365],
                    format="polars")
        ```

        Predict conditional survival given already having survived to 100 days:

        ```{python}
        # Predict conditional survival given survival to 100 days
        aft.predict(lung[:2], type="survival", times=[180, 365],
                    conditional_after=100, format="polars")
        ```

        Add confidence intervals with `ci=True`:

        ```{python}
        # Include confidence intervals for the survival predictions
        aft.predict(lung[:2], type="survival", times=[180, 365],
                    ci=True, format="polars")
        ```

        Unconditional mean survival time per subject:

        ```{python}
        # Predict unconditional mean survival time
        aft.predict(lung[:2], type="mean")
        ```

        Expected remaining lifetime given the subject has already survived 100 days:

        ```{python}
        # Predict expected remaining lifetime given survival past 100 days
        aft.predict(lung[:2], type="mean_remaining",
                    conditional_after=100)
        ```

        Restricted mean survival time up to 365 days:

        ```{python}
        # Predict restricted mean survival time up to 365 days
        aft.predict(lung[:2], type="rmst", tau=365)
        ```
        """
        x = self._design(newdata)
        mu = x @ self.coef_
        sigma = self.scale_
        gamma = self.threshold_

        def _log_shifted(t: Array) -> Array:
            """log(t - gamma), with S(t) := 1 (encoded as z = -inf) for t <= gamma."""
            resolvable = t > gamma
            shifted = np.where(resolvable, t - gamma, 1.0)
            return np.where(resolvable, np.log(shifted), -np.inf)

        log_scale = self._log_scale
        error = self._error

        def to_y(t: Array) -> Array:
            """A time on the model's scale: the log time, or the time itself."""
            return _log_shifted(t) if log_scale else t

        if type == "lp":
            return mu
        if type == "quantile":
            p_arr = np.atleast_1d(np.asarray(p, dtype=float))
            location = mu[:, None] + sigma * _error_quantile(error, p_arr, Q=self._q)[None, :]
            # (n_subjects, n_p)
            quantiles = gamma + np.exp(location) if log_scale else location
            cols: dict[str, Any] = {"p": p_arr}
            cols.update({f"subject_{i + 1}": quantiles[i] for i in range(quantiles.shape[0])})
            return to_dataframe(cols, format=format)
        if type == "survival":
            if times is None:
                w = _error_quantile(error, np.linspace(0.01, 0.99, 50), Q=self._q)
                grid = mu.mean() + sigma * w
                query = np.unique(np.round(gamma + np.exp(grid) if log_scale else grid, 6))
            else:
                query = np.atleast_1d(np.asarray(times, dtype=float))
            z = (to_y(query)[:, None] - mu[None, :]) / sigma  # (n_times, n_subjects)
            _, log_s = _log_density_survival(error, z, Q=self._q)
            if conditional_after is None:
                surv = np.exp(log_s)
            else:
                if ci:
                    raise NotImplementedError(
                        "Confidence intervals are not supported with conditional_after."
                    )
                c = np.asarray(conditional_after, dtype=float)
                if c.ndim == 0:
                    c = np.full(mu.shape[0], float(c))
                if c.shape[0] != mu.shape[0]:
                    raise ValueError("conditional_after must be a scalar or one value per subject.")
                with np.errstate(divide="ignore"):
                    zc = (to_y(c) - mu) / sigma
                _, log_s_c = _log_density_survival(error, zc, Q=self._q)
                if log_scale:
                    log_s_c = np.where(c > gamma, log_s_c, 0.0)  # S(c) = 1 for c <= gamma
                surv = np.exp(np.minimum(log_s - log_s_c[None, :], 0.0))  # ratio capped at 1
            cols = {"time": query}
            if ci:
                se_s = self._survival_se(x, query)  # (n_times, n_subjects)
                z_val = float(norm.ppf(1.0 - (1.0 - self.conf_level) / 2.0))

                if conf_type == "log-log":
                    # Log-log transform: Y = log(-log(S))
                    # SE(Y) = SE(S) / |S * log(S)|
                    with np.errstate(divide="ignore", invalid="ignore"):
                        log_surv = np.log(surv)
                        se_logl = se_s / np.abs(surv * log_surv)  # (n_times, n_subjects)
                        se_logl = np.where(np.isfinite(se_logl), se_logl, 0.0)  # handle 0 or 1
                        logl = np.log(-log_surv)
                        logl = np.where(np.isfinite(logl), logl, 0.0)
                        logl_lower = logl - z_val * se_logl
                        logl_upper = logl + z_val * se_logl
                        # note: upper on log scale -> lower survival
                        surv_lower = np.exp(-np.exp(logl_upper))
                        surv_upper = np.exp(-np.exp(logl_lower))
                else:  # conf_type == "plain"
                    surv_lower = surv - z_val * se_s
                    surv_upper = surv + z_val * se_s

                for i in range(surv.shape[1]):
                    cols[f"subject_{i + 1}"] = surv[:, i]
                    cols[f"subject_{i + 1}_lower"] = surv_lower[:, i]
                    cols[f"subject_{i + 1}_upper"] = surv_upper[:, i]
            else:
                cols.update({f"subject_{i + 1}": surv[:, i] for i in range(surv.shape[1])})
            return to_dataframe(cols, format=format)
        if type in ("mean", "mean_remaining") and not log_scale:
            if conditional_after is None:
                if type == "mean_remaining":
                    raise ValueError("type='mean_remaining' requires conditional_after.")
                return mu + sigma * _location_mean(error)
            c = np.asarray(conditional_after, dtype=float)
            if c.ndim == 0:
                c = np.full(mu.shape[0], float(c))
            if c.shape[0] != mu.shape[0]:
                raise ValueError("conditional_after must be a scalar or one value per subject.")
            # E[T - c | T > c] is the tail area of the survival curve past c, over S(c).
            zc = (c - mu) / sigma
            _, log_s_c = _log_density_survival(error, zc)
            remaining = sigma * _location_tail(error, zc) / np.exp(log_s_c)
            return c + remaining if type == "mean" else remaining
        if type == "mean":
            if conditional_after is None:
                return gamma + _mean_survival_aft(self.dist, mu, sigma, Q=self._q)
            c = np.asarray(conditional_after, dtype=float)
            if c.ndim == 0:
                c = np.full(mu.shape[0], float(c))
            if c.shape[0] != mu.shape[0]:
                raise ValueError("conditional_after must be a scalar or one value per subject.")
            c_eff = np.clip(c - gamma, 0.0, None)
            with np.errstate(divide="ignore"):
                zc = (np.log(np.where(c_eff > 0.0, c_eff, 1.0)) - mu) / sigma
            _, log_s_c = _log_density_survival(self.dist, zc, Q=self._q)
            s_c = np.where(c_eff > 0.0, np.exp(log_s_c), 1.0)
            tail = _tail_partial_moment(self.dist, mu, sigma, c_eff, Q=self._q)
            return c + tail / s_c
        if type == "mean_remaining":
            if conditional_after is None:
                raise ValueError("type='mean_remaining' requires conditional_after.")
            c = np.asarray(conditional_after, dtype=float)
            if c.ndim == 0:
                c = np.full(mu.shape[0], float(c))
            if c.shape[0] != mu.shape[0]:
                raise ValueError("conditional_after must be a scalar or one value per subject.")
            c_eff = np.clip(c - gamma, 0.0, None)
            with np.errstate(divide="ignore"):
                zc = (np.log(np.where(c_eff > 0.0, c_eff, 1.0)) - mu) / sigma
            _, log_s_c = _log_density_survival(self.dist, zc, Q=self._q)
            s_c = np.where(c_eff > 0.0, np.exp(log_s_c), 1.0)
            tail = _tail_partial_moment(self.dist, mu, sigma, c_eff, Q=self._q)
            return tail / s_c
        if type == "rmst":
            if tau is None:
                raise ValueError("type='rmst' requires tau.")
            tau_val = float(tau)
            if tau_val <= 0.0:
                raise ValueError(f"tau must be positive, got {tau_val}.")
            if not log_scale:
                return _location_rmst(error, mu, sigma, tau_val)
            return _rmst_value(self.dist, mu, sigma, tau_val, threshold=gamma, Q=self._q)
        raise ValueError(
            f"Unknown predict type {type!r}; use "
            "'lp', 'quantile', 'survival', 'mean', 'mean_remaining', or 'rmst'."
        )

    def predict_quantile(
        self,
        newdata: Any = None,
        *,
        p: Any = 0.5,
        ci: bool = False,
        format: str | None = None,
    ) -> Any:
        r"""Predict survival-time quantiles for each subject.

        The quantile at failure probability $p$ is
        $\hat{t}_p = \exp(\hat{\mu} + \hat{\sigma} w_p)$, where $w_p$ is the $p$-th quantile of the
        standardized error distribution and $\hat{\mu} = x^\top \hat{\beta}$ is the fitted linear
        predictor. This is a closed-form computation.

        When `ci=True`, the standard error of $\hat{t}_p$ comes from the delta method with the full
        parameter variance, so the uncertainty in the scale (and in $Q$ and the threshold, when
        fitted) counts as well as the coefficients'. The limits are
        $\hat{t}_p \exp(\pm z_{\alpha/2} \, \text{SE}(\hat{t}_p) / \hat{t}_p)$, which keeps them
        positive. For a location-scale distribution, the quantile is $\hat{\mu} + \hat{\sigma} w_p$
        and the limits are $\hat{t}_p \pm z_{\alpha/2} \, \text{SE}(\hat{t}_p)$, since the time can
        be 0 or negative.

        Parameters
        ----------
        newdata
            Covariate values for prediction. A DataFrame (Pandas or Polars), 2-D array, or `None`
            (the default). If `None`, uses the training data.
            A data frame may also hold other columns. The covariates are picked out by name and
            coded as they were at fit time, so the frame the model was fit on can be passed as is.
        p
            Failure probability or probabilities at which to compute quantiles. Can be a scalar
            (e.g., `0.5` for median) or array-like (e.g., `[0.25, 0.5, 0.75]` for quartiles). Must
            be in (0, 1). Default is `0.5`.
        ci
            If `True`, include confidence intervals. Default is `False`.
        format
            Output format: `None` (auto-detect), `"pandas"`, `"polars"`, or `"pyarrow"`.

        Returns
        -------
        DataFrame
            A DataFrame with a `p` column listing the failure probabilities, and columns
            `subject_1`, `subject_2`, etc. containing the corresponding quantile for each subject.
            With `ci=True`, additional `subject_N_lower` and `subject_N_upper` columns are included.

        Examples
        --------
        ```{python}
        import greenwood as gw

        lung = gw.load_dataset("lung", backend="polars")
        aft = gw.AFT(dist="weibull").fit("Surv(time, status) ~ age + sex", data=lung)

        # Predicted survival-time quartiles for three subjects
        aft.predict_quantile(lung[:3], p=[0.25, 0.5, 0.75], format="polars")
        ```

        With confidence intervals at the median:

        ```{python}
        aft.predict_quantile(lung[:3], p=0.5, ci=True, format="polars")
        ```
        """
        p_arr = np.atleast_1d(np.asarray(p, dtype=float))
        if np.any(p_arr <= 0.0) or np.any(p_arr >= 1.0):
            raise ValueError("p must be in (0, 1).")

        x = self._design(newdata)
        mu = x @ self.coef_
        sigma = self.scale_
        gamma = self.threshold_

        w = _error_quantile(self._error, p_arr, Q=self._q)
        location = mu[:, None] + sigma * w[None, :]  # (n_subjects, n_p)
        quantiles = gamma + np.exp(location) if self._log_scale else location

        columns: dict[str, Any] = {"p": p_arr}

        if ci:
            z_val = float(norm.ppf(1.0 - (1.0 - self.conf_level) / 2.0))
            se_q = self._quantile_se(x, p_arr)  # (n_subjects, n_p)
            if self._log_scale:
                se_log = se_q / quantiles
                lower = quantiles * np.exp(-z_val * se_log)
                upper = quantiles * np.exp(z_val * se_log)
            else:
                # A quantile on the time scale itself can be 0 or negative, so its limits are
                # plain Wald ones.
                lower = quantiles - z_val * se_q
                upper = quantiles + z_val * se_q

            for i in range(quantiles.shape[0]):
                columns[f"subject_{i + 1}"] = quantiles[i]
                columns[f"subject_{i + 1}_lower"] = lower[i]
                columns[f"subject_{i + 1}_upper"] = upper[i]
        else:
            for i in range(quantiles.shape[0]):
                columns[f"subject_{i + 1}"] = quantiles[i]

        return to_dataframe(columns, format=format)

    def predict_median(
        self,
        newdata: Any = None,
        *,
        ci: bool = False,
        format: str | None = None,
    ) -> Any:
        r"""Predict the median survival time for each subject.

        Convenience wrapper around `predict_quantile(p=0.5)`. See `predict_quantile` for
        full documentation.

        Parameters
        ----------
        newdata
            Covariate values for prediction. A DataFrame (Pandas or Polars), 2-D array,
            or `None` (the default). If `None`, uses the training data.
            A data frame may also hold other columns. The covariates are picked out by name and
            coded as they were at fit time, so the frame the model was fit on can be passed as is.
        ci
            If `True`, include confidence intervals. Default is `False`.
        format
            Output format: `None` (auto-detect), `"pandas"`, `"polars"`, or `"pyarrow"`.

        Returns
        -------
        DataFrame
            A single-row DataFrame with columns `p`, `subject_1`, `subject_2`, etc.
            containing the median survival time for each subject. With `ci=True`,
            additional `subject_N_lower` and `subject_N_upper` columns are included.

        Examples
        --------
        ```{python}
        import greenwood as gw

        lung = gw.load_dataset("lung", backend="polars")
        aft = gw.AFT(dist="weibull").fit("Surv(time, status) ~ age + sex", data=lung)

        aft.predict_median(lung[:3], format="polars")
        ```

        With confidence intervals:

        ```{python}
        aft.predict_median(lung[:3], ci=True, format="polars")
        ```
        """
        return self.predict_quantile(newdata, p=0.5, ci=ci, format=format)

    def predict_expectation(
        self,
        newdata: Any = None,
        *,
        tau: float,
        ci: bool = False,
        format: str | None = None,
    ) -> Any:
        r"""Predict the expected (restricted mean) survival time for each subject.

        The restricted mean survival time (RMST) up to horizon $\tau$ is
        $\mathrm{RMST}_i(\tau) = \int_0^{\tau} S(t \mid x_i)\, dt$. For the AFT model with Weibull
        or log-normal errors, this is computed in closed form using the mean minus tail partial
        moment, and for the generalized gamma through incomplete gamma functions. Numerical
        integration is used where the mean is infinite (the log-logistic with $\sigma \ge 1$, and
        the generalized gamma with $k + \sigma/Q \le 0$).

        When `ci=True`, the standard error of the RMST comes from the delta method with the full
        parameter variance, so the uncertainty in the scale (and in $Q$ and the threshold, when
        fitted) counts as well as the coefficients'. The limits are
        $\mathrm{RMST} \exp(\pm z_{\alpha/2} \, \text{SE} / \mathrm{RMST})$, which keeps them
        positive.

        Parameters
        ----------
        newdata
            Covariate values for prediction. A DataFrame (Pandas or Polars), 2-D array, or `None`
            (the default). If `None`, uses the training data.
            A data frame may also hold other columns. The covariates are picked out by name and
            coded as they were at fit time, so the frame the model was fit on can be passed as is.
        tau
            The restriction time (time horizon). Must be positive.
        ci
            If `True`, include confidence intervals. Default is `False`.
        format
            Output format: `None` (auto-detect), `"pandas"`, `"polars"`, or `"pyarrow"`.

        Returns
        -------
        DataFrame
            A DataFrame with a `tau` column and columns `subject_1`, `subject_2`, etc. containing
            the RMST for each subject. With `ci=True`, additional `subject_N_lower` and
            `subject_N_upper` columns are included.

        Examples
        --------
        ```{python}
        import greenwood as gw

        lung = gw.load_dataset("lung", backend="polars")
        aft = gw.AFT(dist="weibull").fit("Surv(time, status) ~ age + sex", data=lung)

        # Expected survival time up to one year for three subjects
        aft.predict_expectation(lung[:3], tau=365, format="polars")
        ```

        With confidence intervals:

        ```{python}
        aft.predict_expectation(lung[:3], tau=365, ci=True, format="polars")
        ```
        """
        tau_val = float(tau)
        if tau_val <= 0.0:
            raise ValueError(f"tau must be positive, got {tau_val}.")

        rmst_vals = self.predict(newdata, type="rmst", tau=tau_val)

        tau_arr = np.atleast_1d(np.asarray(tau_val, dtype=float))
        columns: dict[str, Any] = {"tau": tau_arr}

        if ci:
            z_val = float(norm.ppf(1.0 - (1.0 - self.conf_level) / 2.0))
            se_log = self._rmst_se(self._design(newdata), tau_val) / rmst_vals
            for i in range(rmst_vals.shape[0]):
                columns[f"subject_{i + 1}"] = np.array([rmst_vals[i]])
                columns[f"subject_{i + 1}_lower"] = np.array(
                    [rmst_vals[i] * np.exp(-z_val * se_log[i])]
                )
                columns[f"subject_{i + 1}_upper"] = np.array(
                    [rmst_vals[i] * np.exp(z_val * se_log[i])]
                )
        else:
            for i in range(rmst_vals.shape[0]):
                columns[f"subject_{i + 1}"] = np.array([rmst_vals[i]])

        return to_dataframe(columns, format=format)

    def _inverse_times(self, x: Array, p: Array) -> Array:
        """Survival times at failure probabilities `p` (one row per replicate) for design `x`."""
        mu = x @ self.coef_
        w = _error_quantile(self._error, p, Q=self._q)
        location = mu[None, :] + self.scale_ * w
        return self.threshold_ + np.exp(location) if self._log_scale else location

    def simulate(
        self,
        newdata: Any = None,
        *,
        n_sim: int = 1,
        censor_time: Any = None,
        seed: int | None = None,
        format: str | None = None,
    ) -> Any:
        r"""Simulate survival times from the fitted model.

        Each subject's time is drawn from its fitted distribution by the inverse transform. A
        draw $u$ from the uniform distribution on $(0, 1)$ gives the time $\hat{t}_u$, the
        quantile of the subject's distribution at failure probability $u$. That's
        $\hat{t}_u = \hat{\gamma} + \exp(x^\top \hat{\beta} + \hat{\sigma} w_u)$, with $w_u$ the
        $u$-th quantile of the standardized error distribution and $\hat{\gamma}$ the threshold
        (0 unless one was fitted), or $x^\top \hat{\beta} + \hat{\sigma} w_u$ for a location-scale
        distribution. The draws use the estimates as if they were the true values, so the times
        vary through the draws alone.

        Parameters
        ----------
        newdata
            Covariate values of the subjects to simulate, one per row. A DataFrame (Pandas or
            Polars), 2-D array, or `None` (the default). If `None`, the rows the model was fit on
            are used, so each replicate has the size and covariates of the training data.
        n_sim
            The number of replicates. Default is `1`.
        censor_time
            A censoring time, as one number for every subject or one per subject. A simulated
            time beyond it is cut back to it and censored (status 0). Default is `None`, which
            leaves every time observed.
        seed
            Seed for the random number generator, so that the draws can be repeated.
        format
            Output format: `None` (auto-detect), `"pandas"`, `"polars"`, or `"pyarrow"`.

        Returns
        -------
        DataFrame
            One row per subject in each replicate, ordered by replicate: `sim` (the replicate,
            from 1), `subject` (the row of `newdata`, from 1), `time`, and `status` (1 for an
            event and 0 for a censored time).

        Examples
        --------
        Draw two survival times for each of three patients:

        ```{python}
        import greenwood as gw

        lung = gw.load_dataset("lung", backend="polars")
        aft = gw.AFT(dist="weibull").fit("Surv(time, status) ~ age + sex", data=lung)

        aft.simulate(lung[:3], n_sim=2, seed=1, format="polars")
        ```

        A whole new study with the same patients, followed for at most two years, can be fit
        again to see how well the model recovers its own coefficients:

        ```{python}
        sim = aft.simulate(censor_time=730, seed=2, format="polars")
        study = lung.select("age", "sex").with_columns(sim.select("time", "status"))

        gw.AFT(dist="weibull").fit("Surv(time, status) ~ age + sex", data=study)
        ```
        """
        x = self._design(newdata)
        p = draw_uniforms(n_sim, x.shape[0], seed)
        time = self._inverse_times(x, p)
        return simulation_frame(time, np.ones(time.shape), censor_time=censor_time, format=format)

    def test_distributions(self, *, format: str | None = None) -> Any:
        r"""Compare the generalized gamma fit against the distributions nested in it.

        Fits the Weibull ($Q = 1$), the log-normal ($Q = 0$), and the exponential ($Q = 1$ with
        $\sigma = 1$) with the same covariates, and tests each against the generalized gamma by a
        likelihood ratio test. The test has 1 degree of freedom for the Weibull and the log-normal,
        and 2 for the exponential. A small p-value says the extra flexibility of the generalized
        gamma is warranted, and a large one that the simpler distribution is adequate. The
        log-logistic isn't nested in the generalized gamma, so it isn't tested.

        Only available when `dist="gengamma"`.

        Parameters
        ----------
        format
            Output format: `None`, `"pandas"`, `"polars"`, or `"pyarrow"`.

        Returns
        -------
        pandas.DataFrame, polars.DataFrame, or pyarrow.Table
            One row per sub-model with columns for the distribution name, log-likelihood, AIC,
            likelihood ratio statistic, degrees of freedom, and p-value.

        Examples
        --------
        ```{python}
        import greenwood as gw

        lung = gw.load_dataset("lung", backend="polars")
        gg = gw.AFT(dist="gengamma").fit("Surv(time, status) ~ age + sex", data=lung)
        gg.test_distributions(format="polars")
        ```
        """
        if self.dist != "gengamma":
            raise ValueError("test_distributions() is only available for dist='gengamma'.")

        from scipy.stats import chi2

        n_coef = self._x.shape[1]
        # The Weibull is Q = 1 and the log-normal Q = 0, each one constraint. The exponential is
        # also sigma = 1, a second constraint.
        sub_dists = {"weibull": 1, "lognormal": 1, "exponential": 2}
        logliks: list[float] = []
        aics: list[float] = []
        lr_stats: list[float] = []
        p_values: list[float] = []
        for dist, df in sub_dists.items():
            _, loglik, _, _ = _aft_newton(self._x, self._response, dist)
            n_params = n_coef + (0 if dist == "exponential" else 1)
            lr = max(2.0 * (self.loglik_ - loglik), 0.0)
            logliks.append(loglik)
            aics.append(-2.0 * loglik + 2.0 * n_params)
            lr_stats.append(lr)
            p_values.append(float(chi2.sf(lr, df)))

        return to_dataframe(
            {
                "dist": list(sub_dists),
                "loglik": logliks,
                "aic": aics,
                "lr_statistic": lr_stats,
                "df": list(sub_dists.values()),
                "p_value": p_values,
            },
            format=format,
        )

    def _coefficient_columns(self) -> dict[str, Any]:
        return {
            "term": self.term_names_,
            "estimate": self.coef_,
            "std_error": self.std_error_,
            "statistic": self.z_,
            "p_value": self.p_value_,
            "conf_low": self.conf_low_,
            "conf_high": self.conf_high_,
        }

    def to_frame(self, *, format: str | None = None) -> Any:
        """Return the coefficient table as a DataFrame.

        Exports one row per term, including the intercept, with coefficient estimates, standard
        errors, Wald statistics, p-values, and confidence limits.

        Parameters
        ----------
        format
            Output format: `None` (default), `"pandas"`, `"polars"`, or `"pyarrow"`. When `None`, a
            backend is auto-detected (Polars, then Pandas, then PyArrow).

        Returns
        -------
        pandas.DataFrame, polars.DataFrame, or pyarrow.Table
            A tidy table with columns `term`, `estimate`, `std_error`, `statistic`, `p_value`,
            `conf_low`, and `conf_high`.

        Raises
        ------
        ImportError
            If the requested (or, when auto-detecting, any) DataFrame library is not installed.

        Examples
        --------
        Fit a Weibull AFT model on the bundled `lung` dataset, then export its coefficient table as
        a Polars frame:

        ```{python}
        import greenwood as gw

        # Load data and fit a Weibull AFT model
        lung = gw.load_dataset("lung", backend="polars")
        aft = gw.AFT(dist="weibull").fit("Surv(time, status) ~ age + sex", data=lung)

        # Export the coefficient table as a Polars DataFrame
        aft.to_frame(format="polars")
        ```

        Request a different backend with `format=`:

        ```{python}
        # Export as a Pandas DataFrame instead
        aft.to_frame(format="pandas")
        ```
        """
        return to_dataframe(self._coefficient_columns(), format=format)


def _tidy_aft(model: AFT, *, format: str | None = None, **_: Any) -> Any:
    return model.to_frame(format=format)


def _glance_aft(model: AFT, *, format: str | None = None, **_: Any) -> Any:
    n_params = len(model.term_names_) + (0 if model.dist == "exponential" else 1)
    if model.dist == "gengamma":
        n_params += 1
    if model.threshold:
        n_params += 1
    cols: dict[str, Any] = {
        "dist": [model.dist],
        "method": [model.method],
        "n": [model.n_],
        "nevent": [model.n_event_],
        "scale": [model.scale_],
    }
    if model.Q_ is not None:
        cols["Q"] = [model.Q_]
    if model.threshold:
        cols["threshold"] = [model.threshold_]
    cols["loglik"] = [model.loglik_]
    cols["aic"] = [-2.0 * model.loglik_ + 2.0 * n_params]
    return to_dataframe(cols, format=format)


def _register_adapters() -> None:
    from .summaries import register_glance, register_tidier

    register_tidier("greenwood._parametric.AFT", _tidy_aft)
    register_glance("greenwood._parametric.AFT", _glance_aft)


_register_adapters()
