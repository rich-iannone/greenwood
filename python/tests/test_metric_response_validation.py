"""Reject response types that prediction metrics do not account for."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

import greenwood as gw
from greenwood import Surv


def _response(kind: str) -> Surv:
    time = [2.0, 9.0, 10.0]
    event = [1, 1, 0]
    categories = pd.Categorical(["a", "b", "censor"], categories=["censor", "a", "b"])
    if kind == "right":
        return Surv(time=time, event=event)
    if kind == "mright":
        return Surv(time=time, event=categories)
    if kind == "counting":
        return Surv(time=[0.0, 5.0, 6.0], time2=time, event=event)
    if kind == "mcounting":
        return Surv(time=[0.0, 5.0, 6.0], time2=time, event=categories)
    if kind == "left":
        return Surv(time=time, event=event, type="left")
    if kind == "interval":
        return Surv(time=[1.0, 8.0, 10.0], time2=[2.0, 9.0, np.inf], type="interval2")
    raise AssertionError(f"Unknown test response kind: {kind}")


def _call_metric(name: str, surv: Surv, *, competing: bool = False) -> Any:
    scores = np.array([0.9, 0.3, 0.1])
    times = [3.0, 4.0]
    probs = np.tile(scores[:, None], (1, 2))
    if name == "concordance_index_compare":
        return gw.concordance_index_compare(
            surv, scores, scores[::-1], cause=1 if competing else None
        )
    if name == "concordance_index_ci":
        return gw.concordance_index_ci(surv, scores, cause=1 if competing else None)
    if name == "accuracy_in_time":
        return gw.accuracy_in_time(surv, np.zeros((3, 2, 2)), times)
    if name == "score_cr":
        return gw.score_cr(surv, probs, times=times, cause=1, format="pandas")
    fn = getattr(gw, name)
    if name == "concordance_index_incidence":
        return fn(surv, scores, cause=1)
    if name in ("brier_score_incidence", "integrated_brier_score_incidence"):
        return fn(surv, probs, times, cause=1)
    if name in ("brier_score", "integrated_brier_score"):
        return fn(surv, probs, times)
    if name in ("time_dependent_auc", "integrated_auc"):
        return fn(surv, scores, times)
    return fn(surv, scores)


@pytest.mark.parametrize(
    "name",
    [
        "concordance_index",
        "concordance_index_ipcw",
        "concordance_index_ci",
        "concordance_index_compare",
        "time_dependent_auc",
        "integrated_auc",
        "brier_score",
        "integrated_brier_score",
    ],
)
@pytest.mark.parametrize("kind", ["counting", "left", "interval", "mright", "mcounting"])
def test_survival_metric_rejects_non_right_response(name: str, kind: str) -> None:
    message = rf"{name}\(\) needs right-censored data.*'{kind}'"
    with pytest.raises(ValueError, match=message):
        _call_metric(name, _response(kind))


@pytest.mark.parametrize(
    "name",
    [
        "concordance_index_incidence",
        "concordance_index_ci",
        "concordance_index_compare",
        "brier_score_incidence",
        "integrated_brier_score_incidence",
        "accuracy_in_time",
        "score_cr",
    ],
)
@pytest.mark.parametrize("kind", ["right", "counting", "left", "interval", "mcounting"])
def test_incidence_metric_rejects_non_mright_response(name: str, kind: str) -> None:
    with pytest.raises(
        ValueError, match=rf"{name}\(\) needs multi-state right-censored data, not '{kind}'"
    ):
        _call_metric(name, _response(kind), competing=True)


@pytest.mark.parametrize(
    ("time", "event"),
    [
        ([1.0, 2.0], [0, 0]),
        ([2.0, 2.0], [1, 1]),
        ([1.0, 2.0], [0, 1]),
        ([1.0], [1]),
    ],
)
def test_harrell_concordance_no_comparable_pairs(time: list[float], event: list[int]) -> None:
    y = Surv(time=time, event=event)
    with pytest.raises(ValueError, match="No comparable pairs"):
        gw.concordance_index(y, np.arange(y.n))


def test_harrell_concordance_event_tied_with_censor_is_comparable() -> None:
    y = Surv(time=[2.0, 2.0], event=[1, 0])
    assert gw.concordance_index(y, [2.0, 1.0]) == 1.0


def test_response_type_checked_after_formula_binding() -> None:
    data = pd.DataFrame(
        {"start": [0.0, 5.0], "stop": [2.0, 9.0], "event": [1, 1], "risk": [2.0, 1.0]}
    )
    with pytest.raises(ValueError, match="needs right-censored data.*'counting'"):
        gw.concordance_index("Surv(start, stop, event)", risk="risk", data=data)



@pytest.mark.parametrize("entry", [[0.0, 0.0, 0.0], [0.0, 1.0, 1.5]])
def test_harrell_counting_before_first_event_matches_right(entry: list[float]) -> None:
    time = [2.0, 9.0, 10.0]
    event = [1, 1, 0]
    risk = [0.9, 0.3, 0.1]
    y = Surv(time=entry, time2=time, event=event)
    right = Surv(time=time, event=event)
    assert gw.concordance_index(y, risk) == gw.concordance_index(right, risk)


def test_harrell_entry_at_event_is_not_at_risk() -> None:
    y = Surv(time=[0.0, 2.0], time2=[2.0, 9.0], event=[1, 1])
    with pytest.raises(ValueError, match="entries precede the first event"):
        gw.concordance_index(y, [2.0, 1.0])


def test_counting_cross_validate_shared_entry_still_works() -> None:
    y = Surv(time=[0] * 6, time2=[2, 4, 6, 3, 5, 7], event=[1, 1, 1, 1, 0, 1])
    x = np.arange(6.0).reshape(-1, 1)
    result = gw.cross_validate(gw.CoxPH(), y, x, k=2, seed=23)
    assert len(result["scores"]) == 2
