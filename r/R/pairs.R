# Sums over the comparable pairs behind the concordance statistics. A concordance compares each case
# with a pool of subjects, such as everyone with a later time. With the pool sorted by time, each
# case's comparison set is the first rows of the pool, and what's needed is the pool's weight in
# that prefix with a score below, tied with, or above the case's. prefix_rank_sums() gives these
# for all the cases at once in O(n log^2 n), where comparing each case with the whole pool costs
# O(cases x n).

# For each query q, the column sums of `weight` (a vector or a matrix) over the first `count[q]`
# rows with a `rank` below `below[q]`. The ranks and bounds are non-negative integers. The first
# `count` rows split into aligned blocks, one of 2^k rows for each bit k set in `count`. At each k,
# the rows are sorted by rank within their blocks, with running sums of the weights, so each
# block's share is two binary searches.
prefix_rank_sums <- function(rank, weight, count, below) {
  weight <- as.matrix(weight)
  n <- nrow(weight)
  out <- matrix(0, length(count), ncol(weight))
  if (n == 0L) {
    return(out)
  }
  # Each block's keys run from its start to just below the next block's, past every rank and bound.
  span <- max(rank + 1, below)
  block <- seq_len(n) - 1
  size <- 1
  while (size <= n) {
    has <- (count %/% size) %% 2 == 1
    if (any(has)) {
      key <- (block %/% size) * span + rank
      o <- order(key)
      run <- rbind(0, matrix(apply(weight[o, , drop = FALSE], 2L, cumsum), n))
      start <- (count[has] %/% size - 1) * span
      lo <- findInterval(start, key[o], left.open = TRUE)
      hi <- findInterval(start + below[has], key[o], left.open = TRUE)
      out[has, ] <- out[has, , drop = FALSE] + run[hi + 1L, , drop = FALSE] -
        run[lo + 1L, , drop = FALSE]
    }
    size <- size * 2
  }
  out
}

# Integer ranks of the scores from 0, with tied scores sharing a rank.
score_ranks <- function(score) {
  match(score, sort(unique(score))) - 1L
}

# The pool's weight below, tied with, and above each case's score, and in total, where each case is
# compared with the first `count` rows of the pool.
comparison_sums <- function(case_rank, pool_rank, pool_weight, count) {
  m <- length(case_rank)
  sums <- prefix_rank_sums(
    pool_rank, pool_weight, c(count, count), c(case_rank, case_rank + 1L)
  )[, 1L]
  below <- sums[seq_len(m)]
  at_or_below <- sums[m + seq_len(m)]
  total <- c(0, cumsum(pool_weight))[count + 1L]
  list(below = below, tied = at_or_below - below, above = total - at_or_below, total = total)
}

# Harrell's pairs within one group of rows. Each event is compared with every row still at risk at
# its time: a later time, or the same time without an event, and with counting-process data a start
# before that time. `rank` ranks the scores. `counts` is the weight of the pairs (w_i w_j) in which
# the event's score is higher, lower, and tied. With `influence`, `influence` has a row per row and
# the same three columns, holding each row's pairs weighted by the other member's weight alone.
harrell_pairs <- function(rank, start, stop, event, w, influence = FALSE) {
  n <- length(rank)
  dead <- which(event == 1)
  counting <- any(is.finite(start))
  # Later in time, and at a tied time a row without an event after the events.
  key <- 2 * match(stop, sort(unique(stop))) + (event != 1)
  pool <- order(key, decreasing = TRUE)
  later <- comparison_sums(rank[dead], rank[pool], w[pool], n - findInterval(key[dead], sort(key)))
  if (counting) {
    # Less the rows that start at or after the event's time, which come in later.
    entry <- order(start, decreasing = TRUE)
    entering <- comparison_sums(
      rank[dead], rank[entry], w[entry],
      n - findInterval(stop[dead], sort(start), left.open = TRUE)
    )
    later <- Map(`-`, later, entering)
  }
  counts <- c(sum(w[dead] * later$below), sum(w[dead] * later$above), sum(w[dead] * later$tied))
  if (!influence) {
    return(list(counts = counts))
  }
  out <- matrix(0, n, 3L)
  out[dead, ] <- cbind(later$below, later$above, later$tied)
  # Each row's pairs as the row still at risk, with the events before it. There the event's score
  # is higher when it's above the row's.
  by_time <- dead[order(key[dead])]
  earlier <- comparison_sums(
    rank, rank[by_time], w[by_time], findInterval(key, key[by_time], left.open = TRUE)
  )
  if (counting) {
    # Less the events at or before the row's start.
    entered <- comparison_sums(rank, rank[by_time], w[by_time], findInterval(start, stop[by_time]))
    earlier <- Map(`-`, earlier, entered)
  }
  list(counts = counts, influence = out + cbind(earlier$above, earlier$below, earlier$tied))
}
