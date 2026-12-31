"""Covariate-adjusted survival curves from a Cox model, for `CoxPH.adjusted_survival()`.

Each curve averages the model's survival curves over the rows of a data set, with one variable set
to the same value in every row (direct standardization, or the g-formula). The standard error comes
from the influence function of the whole estimate, so it accounts for the coefficients, the baseline
hazard, and the averaging. Each row's influence is the derivative of the estimate with respect to
the row's case weight, scaled by that weight (the infinitesimal jackknife), as for the robust
variance of the coefficients.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from scipy.stats import norm

from ._backends import to_dataframe

if TYPE_CHECKING:
    from ._cox import CoxPH

Array = npt.NDArray[Any]


def adjusted_survival(
    model: CoxPH,
    variable: str,
    *,
    data: Any,
    values: Any = None,
    times: Any = None,
    format: str | None = None,
) -> Any:
    """The adjusted survival curves of `model`. See `CoxPH.adjusted_survival()`."""
    import narwhals as nw  # pyright: ignore[reportMissingImports]  # installed + typed; pyright quirk

    from ._cox import _missing_mask, _to_labels
    from ._ingest import as_1d, missing_mask
    from ._outcome import group_keys
    from ._strata import category_levels, format_value, group_order

    if getattr(model, "coef_", None) is None:
        raise ValueError("adjusted_survival() needs a fitted model. Call `fit()` first.")
    if model.frailty_ is not None:
        raise ValueError("adjusted_survival() doesn't support models with a shared frailty.")
    if model.ties == "exact":
        raise ValueError(
            'adjusted_survival() needs the score residuals, which a ties="exact" fit doesn\'t have.'
        )
    spec = model._design_spec
    if spec.kind == "array":
        raise ValueError(
            "adjusted_survival() sets a named variable in `data`, so it needs a model fit with a "
            "formula or a data frame of covariates, not an array."
        )
    strata_columns: tuple[str, ...] | None = getattr(model, "_strata_columns", None)
    if model._strata_labels is not None and strata_columns is None:
        raise ValueError(
            "adjusted_survival() reads each row's stratum from `data`, so the model's strata must "
            "come from columns: a `strata()` term in the formula, or `strata=` naming a column."
        )

    try:
        frame: Any = nw.from_native(data)
    except TypeError as error:
        raise TypeError(f"`data` must be a data frame, got {type(data).__name__}.") from error
    if isinstance(frame, nw.LazyFrame):
        frame = frame.collect()
    if variable not in frame.columns:
        raise ValueError(f"`data` has no column {variable!r}.")
    if variable not in (*spec.columns, *(strata_columns or ())):
        raise ValueError(
            f"{variable!r} isn't a covariate or a stratum of the model, so setting it would leave "
            "every curve the same."
        )

    observed = frame.get_column(variable)
    if values is None:
        raw = as_1d(observed.to_numpy())
        levels = group_order(
            raw[~missing_mask(raw)].astype(object), category_levels(observed.to_native())
        )
    elif isinstance(values, (str, bytes)) or np.ndim(values) == 0:
        levels = [values]
    else:
        levels = list(values)
    if not levels:
        raise ValueError(f"`data` has no values of {variable!r} to set.")
    if _missing_mask(np.array(levels, dtype=object)).any():
        raise ValueError("`values` can't hold a missing value.")
    categorical = observed.dtype in (nw.Categorical, nw.Enum)

    # The design, offset, and stratum of every row of `data`, under each value of `variable`.
    n_data = int(frame.shape[0])
    designs: list[Array] = []
    offsets: list[Array] = []
    strata: list[Array | None] = []
    for value in levels:
        constant = nw.lit(value.item() if isinstance(value, np.generic) else value)
        if categorical:
            constant = constant.cast(observed.dtype)
        cf = frame.with_columns(constant.alias(variable))
        designs.append(spec.transform(cf.to_native()))
        offsets.append(model._new_offset(cf.to_native(), n_data))
        strata.append(
            None
            if strata_columns is None
            else _to_labels(group_keys(cf, strata_columns), n_data, "strata")
        )
    keep = np.ones(n_data, dtype=bool)
    for x, offset, keys in zip(designs, offsets, strata, strict=True):
        keep &= ~np.isnan(x).any(axis=1) & ~np.isnan(offset)
        if keys is not None:
            keep &= ~_missing_mask(keys)
    if not keep.any():
        raise ValueError("No row of `data` has every covariate the model needs.")

    groups = _strata_pieces(model)
    index = {label: g for g, (label, *_) in enumerate(groups)}
    stratum_of: list[Array] = []
    for keys in strata:
        if keys is None:
            stratum_of.append(np.zeros(int(keep.sum()), dtype=int))
            continue
        unknown = set(keys[keep].tolist()) - set(index)
        if unknown:
            raise ValueError(
                f"Rows of `data` fall in strata the model wasn't fit with: "
                f"{sorted(unknown, key=str)}."
            )
        stratum_of.append(np.array([index[k] for k in keys[keep].tolist()], dtype=int))

    if times is None:
        query = np.unique(np.concatenate([g[1] for g in groups]))
    else:
        query = np.atleast_1d(np.asarray(times, dtype=float))
        if query.ndim != 1 or not np.isfinite(query).all():
            raise ValueError("`times` must be finite numbers.")

    fit_stratum, direct, cumhaz, coef_slope = _fit_influence(model, groups, query)
    dfbeta = model._dfbeta()
    match = _fit_rows(
        model,
        spec.transform(frame.to_native()),
        model._new_offset(frame.to_native(), n_data),
        frame,
        strata_columns,
        keep,
    )
    clusters = _cluster_index(model)

    z = float(norm.ppf(1.0 - (1.0 - model.conf_level) / 2.0))
    columns: dict[str, list[Any]] = {
        "strata": [],
        "time": [],
        "estimate": [],
        "std_error": [],
        "conf_low": [],
        "conf_high": [],
    }
    for value, x, offset, rows_stratum in zip(levels, designs, offsets, stratum_of, strict=True):
        x = x[keep]
        n_rows = x.shape[0]
        risk = np.exp(x @ model.coef_ + offset[keep])
        hazard: Array = cumhaz[rows_stratum] * risk[:, None]
        surv = np.exp(-hazard)
        estimate = surv.mean(axis=0)

        # The derivative of the mean curve with respect to each stratum's cumulative hazard, and
        # with respect to the coefficients (directly and through the cumulative hazards).
        weight = surv * risk[:, None] / n_rows
        by_stratum = np.zeros((len(groups), query.shape[0]))
        np.add.at(by_stratum, rows_stratum, weight)
        slope = (surv * hazard).T @ x / n_rows + np.einsum("gt,gtp->tp", by_stratum, coef_slope)
        fit_part = -by_stratum[fit_stratum] * direct - dfbeta @ slope.T
        mean_part = (surv - estimate) / n_rows

        if match is not None:
            fit_part = fit_part + mean_part[match]
            rest = np.ones(n_rows, dtype=bool)
            rest[match] = False
            mean_part = mean_part[rest]
        if clusters is not None:
            summed = np.zeros((int(clusters.max()) + 1, query.shape[0]))
            np.add.at(summed, clusters, fit_part)
            fit_part = summed
        se = np.sqrt((fit_part**2).sum(axis=0) + (mean_part**2).sum(axis=0))

        with np.errstate(divide="ignore", invalid="ignore"):
            spread = np.exp(z * se / estimate)
        positive = estimate > 0
        columns["strata"] += [f"{variable}={format_value(value)}"] * query.shape[0]
        columns["time"] += query.tolist()
        columns["estimate"] += estimate.tolist()
        columns["std_error"] += se.tolist()
        columns["conf_low"] += np.where(positive, estimate / spread, np.nan).tolist()
        columns["conf_high"] += np.where(
            positive, np.minimum(estimate * spread, 1.0), np.nan
        ).tolist()
    return to_dataframe(columns, format=format)


def _strata_pieces(model: CoxPH) -> list[tuple[Any, Array, Array, Array, Array, Array, Array]]:
    """The baseline hazard of each stratum, and the terms its weight derivatives need.

    Returns `(label, times, d_lambda, at_risk, dead, dead_risk, x_d_lambda)` per stratum, at its
    event times. `d_lambda` is the baseline hazard increment. A row's case weight `w` with relative
    risk `r` changes the increment by `-w r at_risk` while it's at risk, and a row dying at the time
    adds `w (dead + r dead_risk)`. `x_d_lambda` is the increment's derivative with respect to the
    coefficients, negated. For Efron ties the m tied deaths are spread over m steps, the j-th with
    the fraction j / m of their risk taken out of the risk set, as in the baseline hazard.
    """
    from ._cox import _at_risk_sums

    out: list[tuple[Any, Array, Array, Array, Array, Array, Array]] = []
    for members, _ in model._strata_groups:
        x = model._x[members]
        entry = model._entry[members]
        exit_ = model._exit[members]
        event = model._event[members].astype(bool)
        w = model._weight[members]
        rs = np.exp(x @ model.coef_ + model._offset[members]) * w
        rx = x * rs[:, None]
        times, at = np.unique(exit_[event], return_inverse=True)
        n_times = times.shape[0]
        s0 = _at_risk_sums(entry, exit_, rs, times)
        s1 = _at_risk_sums(entry, exit_, rx, times)

        def by_time(index: Array, values: Array, n_times: int = n_times) -> Array:
            """Sum `values` (one entry or row per step) within each event time."""
            if values.ndim == 1:
                return np.bincount(index, weights=values, minlength=n_times)
            out = np.zeros((n_times, values.shape[1]))
            np.add.at(out, index, values)
            return out

        d = by_time(at, w[event])
        if model.ties == "efron":
            m = np.bincount(at, minlength=n_times)
            d0 = by_time(at, rs[event])
            d1 = by_time(at, rx[event])
            k = np.sort(at, kind="stable")
            frac = (np.arange(len(k)) - np.searchsorted(k, k, side="left")) / m[k]
            denom = s0[k] - frac * d0[k]
            scale = d / m
            d_lambda = scale * by_time(k, 1.0 / denom)
            at_risk = scale * by_time(k, 1.0 / denom**2)
            dead = by_time(k, 1.0 / denom) / m
            dead_risk = scale * by_time(k, frac / denom**2)
            steps = (s1[k] - frac[:, None] * d1[k]) / denom[:, None] ** 2
            x_d_lambda = scale[:, None] * by_time(k, steps)
        else:
            d_lambda = d / s0
            at_risk = d / s0**2
            dead = 1.0 / s0
            dead_risk = np.zeros(n_times)
            x_d_lambda = s1 * (d / s0**2)[:, None]
        out.append(
            (model._group_label(members), times, d_lambda, at_risk, dead, dead_risk, x_d_lambda)
        )
    return out


def _fit_influence(
    model: CoxPH,
    groups: list[tuple[Any, Array, Array, Array, Array, Array, Array]],
    query: Array,
) -> tuple[Array, Array, Array, Array]:
    """The cumulative hazards at `query` and each fitted row's influence on its stratum's.

    Returns `(stratum, direct, cumhaz, coef_slope)`. `stratum` is each fitted row's stratum, and
    `direct` (rows by times) is its case weight times the derivative of its stratum's cumulative
    hazard with respect to that weight, holding the coefficients fixed. `cumhaz` (strata by times)
    is the cumulative baseline hazard, and `coef_slope` (strata by times by coefficients) is its
    derivative with respect to the coefficients.
    """
    n, p = model._x.shape
    stratum = np.zeros(n, dtype=int)
    direct = np.zeros((n, query.shape[0]))
    cumhaz = np.zeros((len(groups), query.shape[0]))
    coef_slope = np.zeros((len(groups), query.shape[0], p))
    for g, ((members, _), (_, times, d_lambda, at_risk, dead, dead_risk, x_d_lambda)) in enumerate(
        zip(model._strata_groups, groups, strict=True)
    ):
        upto = np.searchsorted(times, query, side="right")
        cumhaz[g] = np.concatenate([[0.0], np.cumsum(d_lambda)])[upto]
        coef_slope[g] = -np.vstack([np.zeros((1, p)), np.cumsum(x_d_lambda, axis=0)])[upto]

        entry = model._entry[members]
        exit_ = model._exit[members]
        risk = np.exp(model._x[members] @ model.coef_ + model._offset[members])
        # The event times in each row's (entry, min(exit, t)] window.
        first = np.searchsorted(times, entry, side="right")
        last = np.searchsorted(times, np.minimum(exit_[:, None], query[None, :]), side="right")
        last = np.maximum(last, first[:, None])
        cum_at_risk = np.concatenate([[0.0], np.cumsum(at_risk)])
        effect = -risk[:, None] * (cum_at_risk[last] - cum_at_risk[first][:, None])
        died = np.nonzero(model._event[members])[0]
        if died.size:
            own = np.searchsorted(times, exit_[died])
            effect[died] += np.where(
                exit_[died][:, None] <= query[None, :],
                (dead[own] + risk[died] * dead_risk[own])[:, None],
                0.0,
            )
        stratum[members] = g
        direct[members] = effect * model._weight[members][:, None]
    return stratum, direct, cumhaz, coef_slope


def _fit_rows(
    model: CoxPH,
    observed: Array,
    observed_offset: Array,
    frame: Any,
    strata_columns: tuple[str, ...] | None,
    keep: Array,
) -> Array | None:
    """Where the fitted rows sit among the kept rows of `data`, or `None` if they aren't there.

    The rows of `data` are the fitted rows when, dropping the ones the fit couldn't use (a missing
    covariate, offset, or stratum), what's left has the fit's design, offsets, and strata row for
    row. Those rows'
    influence on the fit and on the average are then added before squaring.
    """
    from ._cox import _missing_mask, _to_labels
    from ._outcome import group_keys

    usable = ~np.isnan(observed).any(axis=1) & ~np.isnan(observed_offset)
    keys = None
    if strata_columns is not None:
        keys = _to_labels(group_keys(frame, strata_columns), observed.shape[0], "strata")
        usable &= ~_missing_mask(keys)
    usable &= keep
    if (
        int(usable.sum()) != model._x.shape[0]
        or not np.array_equal(observed[usable], model._x)
        or not np.array_equal(observed_offset[usable], model._offset)
    ):
        return None
    if (
        keys is not None
        and model._strata_labels is not None
        and keys[usable].tolist() != model._strata_labels.tolist()
    ):
        return None
    return np.nonzero(usable[keep])[0]


def _cluster_index(model: CoxPH) -> Array | None:
    """Each fitted row's cluster as an index, or `None` without clusters."""
    labels = model._cluster_labels
    if labels is None:
        return None
    index: dict[Any, int] = {}
    return np.array([index.setdefault(v, len(index)) for v in labels.tolist()], dtype=int)
