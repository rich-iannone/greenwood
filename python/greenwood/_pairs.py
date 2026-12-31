"""Sums over the comparable pairs behind the concordance statistics.

A concordance compares each case with a pool of subjects, such as everyone with a later time. With
the pool sorted by time, each case's comparison set is the first rows of the pool, and what's
needed is the pool's weight in that prefix with a score below, tied with, or above the case's.
`prefix_rank_sums()` gives these for all the cases at once in O(n log^2 n), where comparing each
case with the whole pool costs O(cases x n).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = ["comparison_sums", "harrell_counts", "harrell_pairs", "prefix_rank_sums", "score_ranks"]

Array = npt.NDArray[Any]


def prefix_rank_sums(rank: Array, weight: Array, count: Array, below: Array) -> Array:
    """Sum `weight` over the first `count[q]` rows with a `rank` below `below[q]`, for each q.

    The first `count` rows split into aligned blocks, one of 2^k rows for each bit k set in
    `count`. At each k, the rows are sorted by rank within their blocks, with running sums of the
    weights, so each block's share is two binary searches.

    Parameters
    ----------
    rank
        Non-negative integer ranks, one per row, in the pool's order.
    weight
        The weights, a vector or a matrix with a row per row of the pool.
    count
        How many of the leading rows each query covers.
    below
        Each query's rank bound, a non-negative integer.

    Returns
    -------
    Array
        A matrix with a row per query and a column per column of `weight`.
    """
    n = rank.shape[0]
    w = weight.reshape(n, 1 if weight.ndim == 1 else weight.shape[1])
    out = np.zeros((count.shape[0], w.shape[1]))
    if n == 0:
        return out
    count = count.astype(np.int64)
    # Each block's keys run from its start to just below the next block's, past every rank and
    # every bound.
    span = max(int(rank.max()) + 1, int(below.max(initial=0)))
    blocks = np.arange(n, dtype=np.int64)
    level = 0
    while (1 << level) <= n:
        has = ((count >> level) & 1).astype(bool)
        if has.any():
            key = (blocks >> level) * span + rank
            order = np.argsort(key, kind="stable")
            sorted_key = key[order]
            run = np.concatenate([np.zeros((1, w.shape[1])), np.cumsum(w[order], axis=0)])
            start = ((count[has] >> level) - 1) * span
            lo = np.searchsorted(sorted_key, start, side="left")
            hi = np.searchsorted(sorted_key, start + below[has], side="left")
            out[has] += run[hi] - run[lo]
        level += 1
    return out


def score_ranks(scores: Array) -> tuple[Array, Array]:
    """Integer ranks of the scores (tied scores share a rank), and which scores aren't NaN."""
    return np.unique(scores, return_inverse=True)[1].astype(np.int64), ~np.isnan(scores)


def comparison_sums(
    case_rank: Array,
    case_valid: Array,
    pool_rank: Array,
    pool_valid: Array,
    pool_weight: Array,
    count: Array,
) -> tuple[Array, Array, Array, Array]:
    """The pool's weight below, tied with, and above each case's score, and in total.

    Each case is compared with the first `count` rows of the pool. A pair with a NaN score is in
    the total but in none of the three comparisons.
    """
    scored = pool_weight * pool_valid
    weights = np.column_stack([scored, pool_weight])
    sums = prefix_rank_sums(
        pool_rank,
        scored,
        np.concatenate([count, count]),
        np.concatenate([case_rank, case_rank + 1]),
    )[:, 0]
    m = case_rank.shape[0]
    running = np.concatenate([np.zeros((1, 2)), np.cumsum(weights, axis=0)])[count]
    below = np.where(case_valid, sums[:m], 0.0)
    tied = np.where(case_valid, sums[m:] - sums[:m], 0.0)
    above = np.where(case_valid, running[:, 0] - sums[m:], 0.0)
    return below, tied, above, running[:, 1]


def harrell_counts(
    time: Array, event: Array, scores: Array, weight: Array | None = None
) -> tuple[float, float]:
    """Harrell's concordant and comparable pairs.

    Each event is compared with every subject whose time is later, or the same without an event.
    The pair is concordant when the event's score is higher, and a tie counts half. With `weight`,
    a pair counts `w_i w_j`.
    """
    n = time.shape[0]
    w = np.ones(n) if weight is None else weight
    rank, valid = score_ranks(scores)
    # Later in time, and at a tied time a row without an event after the events.
    key = 2 * np.unique(time, return_inverse=True)[1].astype(np.int64) + ~event
    pool = np.argsort(-key, kind="stable")
    cases = np.nonzero(event)[0]
    count = n - np.searchsorted(np.sort(key), key[cases], side="right")
    below, tied, _, total = comparison_sums(
        rank[cases], valid[cases], rank[pool], valid[pool], w[pool], count
    )
    case_w = w[cases]
    return float(case_w @ (below + 0.5 * tied)), float(case_w @ total)


def harrell_pairs(
    rank: Array, start: Array, stop: Array, event: Array, weight: Array
) -> tuple[Array, Array]:
    """Harrell's weighted pairs within one group of rows, and each row's share of them.

    Each event is compared with every row still at risk at its time: a later time, or the same
    time without an event, and with counting-process data a start before that time. `rank` ranks
    the scores (see `score_ranks()`), and a row's `start` is `-inf` without counting-process data.

    Returns
    -------
    tuple[Array, Array]
        The weight of the pairs (`w_i w_j`) in which the event's score is higher, lower, and tied,
        and a matrix with a row per row and the same three columns, holding each row's pairs
        weighted by the other member's weight alone.
    """
    n = rank.shape[0]
    valid = np.ones(n, dtype=bool)
    event = event.astype(bool)
    dead = np.nonzero(event)[0]
    counting = bool(np.isfinite(start).any())
    # Later in time, and at a tied time a row without an event after the events.
    key = 2 * np.unique(stop, return_inverse=True)[1].astype(np.int64) + ~event
    pool = np.argsort(-key, kind="stable")
    count = n - np.searchsorted(np.sort(key), key[dead], side="right")
    later = np.array(
        comparison_sums(rank[dead], valid[dead], rank[pool], valid[pool], weight[pool], count)[:3]
    )
    if counting:
        # Less the rows that start at or after the event's time, which come in later.
        entry = np.argsort(-start, kind="stable")
        count = n - np.searchsorted(np.sort(start), stop[dead], side="left")
        later -= np.array(
            comparison_sums(
                rank[dead], valid[dead], rank[entry], valid[entry], weight[entry], count
            )[:3]
        )
    below, tied, above = later
    counts = np.array([weight[dead] @ below, weight[dead] @ above, weight[dead] @ tied])
    influence = np.zeros((n, 3))
    influence[dead] = np.column_stack([below, above, tied])
    # Each row's pairs as the row still at risk, with the events before it. There the event's score
    # is higher when it's above the row's.
    by_time = dead[np.argsort(key[dead], kind="stable")]
    count = np.searchsorted(key[by_time], key, side="left")
    earlier = np.array(
        comparison_sums(rank, valid, rank[by_time], valid[by_time], weight[by_time], count)[:3]
    )
    if counting:
        # Less the events at or before the row's start.
        count = np.searchsorted(stop[by_time], start, side="right")
        earlier -= np.array(
            comparison_sums(rank, valid, rank[by_time], valid[by_time], weight[by_time], count)[:3]
        )
    below, tied, above = earlier
    return counts, influence + np.column_stack([above, below, tied])
