"""Likelihood ratio tests for Cox models: `anova()`.

With one fitted model, `anova()` adds its terms one at a time, refitting each smaller model to the
same rows, and tests each addition. With several, it tests each model against the one before it.
Either way each row of the table is a model, and its test compares it with the row above.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.stats import chi2

from ._backends import to_dataframe

if TYPE_CHECKING:
    from ._cox import CoxPH

__all__ = ["anova"]


def anova(model: Any, *models: Any, format: str | None = None) -> Any:
    r"""Likelihood ratio tests for one Cox model's terms, or between nested Cox models.

    With one model, the terms are added in the order of the formula (or of the covariate columns),
    and each row tests the term it adds. With several models, each row after the first tests that
    model against the one before it, so list them from smallest to largest (or the reverse).

    Parameters
    ----------
    model
        A fitted `CoxPH` (or `CauseSpecificCox`) model.
    *models
        More fitted models to compare with `model`. They must be fit to the same rows, with the
        same response, case weights, offset, strata, and `ties`, and each must nest in the next.
    format
        Output format: `None` (default), `"pandas"`, `"polars"`, or `"pyarrow"`.

    Returns
    -------
    `pandas.DataFrame`, `polars.DataFrame`, or `pyarrow.Table`
        One row per model, with the columns:

        - `model`: the model's terms joined by `" + "`, or `"NULL"` for the model with none.
        - `loglik`: the log partial likelihood.
        - `statistic`: the likelihood ratio statistic against the row above (missing in the first
          row).
        - `df`: the number of coefficients the row adds or drops (missing in the first row).
        - `p_value`: the chi-square p-value of `statistic` on `df` degrees of freedom (missing in
          the first row).

    Details
    -------
    The likelihood ratio statistic for two nested models is $2(\ell_1 - \ell_0)$, twice the
    difference of their log partial likelihoods. When the smaller model holds, it's chi-square
    with as many degrees of freedom as the larger model has extra coefficients. A factor or an
    interaction is one term, so its coefficients are tested together.

    For one model, the first row is the model with no covariates and each later row adds the
    next term. The smaller models are refit to the same rows, with the same case weights, strata,
    and tie handling, so the tests are sequential: each term is tested after the ones before it,
    and reordering the terms changes the tests (but not the last row's log likelihood).

    For several models the test needs them to be fit to the same data, so a row dropped from one
    fit for a missing covariate must be dropped from all of them. Drop those rows first, then fit
    every model to the same data.

    The likelihood ratio test assumes independent observations, so a model with a robust or
    clustered variance is rejected, as is one with a shared frailty.

    Examples
    --------
    Test each term of a Cox model as it's added, in the formula's order:

    ```{python}
    import greenwood as gw

    lung = gw.load_dataset("lung", backend="polars").drop_nulls("ph.ecog")
    cox = gw.CoxPH().fit("Surv(time, status) ~ age + sex + ph.ecog", data=lung)
    gw.anova(cox, format="polars")
    ```

    Compare two nested models. The second adds `ph.ecog` to the first, so the test is the same as
    the last row above:

    ```{python}
    small = gw.CoxPH().fit("Surv(time, status) ~ age + sex", data=lung)
    gw.anova(small, cox, format="polars")
    ```
    """
    fits = [_cox_fit(m) for m in (model, *models)]
    for fit in fits:
        if fit.robust:
            raise ValueError(
                "anova() needs model-based variances, but a model has a robust or clustered "
                "variance. The likelihood ratio test assumes independent observations. Fit with "
                "`robust=False` and no `cluster` if the rows are independent."
            )
        if fit.frailty_ is not None:
            raise ValueError("anova() doesn't support models with a shared frailty.")

    if len(fits) == 1:
        labels, logliks, dfs = _sequential(fits[0])
        statistic = [2.0 * (b - a) for a, b in zip(logliks, logliks[1:], strict=False)]
        added = [b - a for a, b in zip(dfs, dfs[1:], strict=False)]
    else:
        _check_same_data(fits)
        labels = [_label([name for name, _ in fit._design_spec.terms()]) for fit in fits]
        logliks = [fit.loglik_ for fit in fits]
        dfs = [len(fit.coef_) for fit in fits]
        statistic = [abs(2.0 * (b - a)) for a, b in zip(logliks, logliks[1:], strict=False)]
        added = [abs(b - a) for a, b in zip(dfs, dfs[1:], strict=False)]

    p_value = [
        float(chi2.sf(s, d)) if d > 0 else float("nan")
        for s, d in zip(statistic, added, strict=True)
    ]
    return to_dataframe(
        {
            "model": labels,
            "loglik": logliks,
            "statistic": [float("nan"), *statistic],
            "df": [None, *added],
            "p_value": [float("nan"), *p_value],
        },
        format=format,
    )


def _cox_fit(model: Any) -> CoxPH:
    """The fitted `CoxPH` behind `model`, which can also be a `CauseSpecificCox`."""
    from ._competing import CauseSpecificCox
    from ._cox import CoxPH

    if isinstance(model, CauseSpecificCox):
        model = getattr(model, "cox_", None)
    if not isinstance(model, CoxPH):
        raise TypeError(f"anova() needs fitted CoxPH models, got {type(model).__name__}.")
    if getattr(model, "coef_", None) is None:
        raise ValueError("anova() needs fitted models. Call `fit()` first.")
    return model


def _label(terms: list[str]) -> str:
    return " + ".join(terms) if terms else "NULL"


def _sequential(fit: CoxPH) -> tuple[list[str], list[float], list[int]]:
    """The models adding one term at a time: their labels, log likelihoods, and sizes."""
    from ._cox import _cox_terms, _newton_optimize

    terms = fit._design_spec.terms()
    labels = [_label([])]
    logliks = [fit.loglik_null_]
    dfs = [0]
    columns: list[int] = []
    for k, (_, cols) in enumerate(terms, start=1):
        columns += cols
        labels.append(_label([name for name, _ in terms[:k]]))
        dfs.append(len(columns))
        if k == len(terms):
            logliks.append(fit.loglik_)
            continue
        x = fit._x[:, columns]

        def partial(beta: Any, x: Any = x) -> tuple[float, Any, Any]:
            return _cox_terms(
                beta,
                x,
                fit._entry,
                fit._exit,
                fit._event,
                fit._weight,
                fit._strata_groups,
                fit.ties,
                risk_multiplier=np.exp(fit._offset) if fit._has_offset else None,
                event_offset=fit._offset if fit._has_offset else None,
            )

        logliks.append(_newton_optimize(partial, len(columns), 30, 1e-9)[1])
    return labels, logliks, dfs


def _check_same_data(fits: list[CoxPH]) -> None:
    """Raise unless every model was fit to the same rows, response, weights, offset, strata, and
    ties."""
    first = fits[0]
    for fit in fits[1:]:
        if fit.ties != first.ties:
            raise ValueError(
                f"Every model needs the same `ties`, but they have {first.ties!r} and {fit.ties!r}."
            )
        if fit.n_ != first.n_:
            raise ValueError(
                f"The models were fit to different numbers of rows ({first.n_} and {fit.n_}). A "
                "row with a missing covariate is dropped from a fit, so drop those rows from the "
                "data first and fit every model to the same rows."
            )
        same_response = all(
            np.array_equal(a, b, equal_nan=True)
            for a, b in (
                (first._entry, fit._entry),
                (first._exit, fit._exit),
                (first._event, fit._event),
            )
        )
        if not same_response:
            raise ValueError("The models were fit to different responses or rows.")
        if not np.array_equal(first._weight, fit._weight):
            raise ValueError("The models were fit with different case weights.")
        if not np.array_equal(first._offset, fit._offset):
            raise ValueError("The models were fit with different offsets.")
        strata = (first._strata_labels, fit._strata_labels)
        if (strata[0] is None) != (strata[1] is None) or (
            strata[0] is not None
            and strata[1] is not None
            and strata[0].tolist() != strata[1].tolist()
        ):
            raise ValueError("The models were fit with different strata.")
