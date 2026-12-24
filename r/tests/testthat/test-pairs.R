# Checks the concordance pair sums against comparing every pair directly.

test_that("the prefix rank sums match direct sums", {
  set.seed(3)
  for (trial in 1:100) {
    n <- sample(1:70, 1)
    rank <- sample(0:8, n, TRUE)
    weight <- matrix(runif(2 * n), n)
    count <- sample(0:n, 25, TRUE)
    below <- sample(0:13, 25, TRUE)
    expected <- t(vapply(seq_along(count), function(q) {
      rows <- seq_len(count[q])
      colSums(weight[rows[rank[rows] < below[q]], , drop = FALSE])
    }, numeric(2)))
    expect_equal(prefix_rank_sums(rank, weight, count, below), expected)
  }
  expect_equal(prefix_rank_sums(integer(), numeric(), c(0, 0), c(1, 1)), matrix(0, 2, 1))
})

# Harrell's pairs and each row's influence, comparing each event with each row in turn.
direct_harrell <- function(lp, start, stop, event, w) {
  counts <- numeric(3L)
  influence <- matrix(0, length(lp), 3L)
  for (i in which(event == 1)) {
    for (j in seq_along(lp)) {
      if (!(stop[j] > stop[i] || (stop[j] == stop[i] && event[j] == 0)) || start[j] >= stop[i]) {
        next
      }
      k <- if (lp[i] > lp[j]) 1L else if (lp[i] < lp[j]) 2L else 3L
      counts[k] <- counts[k] + w[i] * w[j]
      influence[i, k] <- influence[i, k] + w[j]
      influence[j, k] <- influence[j, k] + w[i]
    }
  }
  list(counts = counts, influence = influence)
}

test_that("Harrell's pairs match direct pairs", {
  set.seed(5)
  for (trial in 1:6) {
    n <- 80
    stop <- as.numeric(sample(1:15, n, TRUE))
    start <- if (trial %% 2) rep(-Inf, n) else pmax(0, stop - sample(1:6, n, TRUE))
    event <- rbinom(n, 1, 0.6)
    lp <- as.numeric(sample(0:5, n, TRUE))
    w <- if (trial > 3) round(runif(n, 0.5, 2), 1) else rep(1, n)
    expected <- direct_harrell(lp, start, stop, event, w)
    fit <- harrell_pairs(score_ranks(lp), start, stop, event, w, influence = TRUE)
    expect_equal(fit$counts, expected$counts)
    expect_equal(fit$influence, expected$influence)
  }
})

test_that("Uno's concordance and influences match direct pairs", {
  set.seed(7)
  for (trial in 1:4) {
    n <- 90
    time <- as.numeric(sample(1:15, n, TRUE))
    status <- sample(0:2, n, TRUE)
    score <- if (trial %% 2) as.numeric(sample(0:4, n, TRUE)) else rnorm(n)
    response <- Surv(time, factor(status, 0:2, c("censor", "a", "b")))
    input <- concordance_input(response, 1, unname(quantile(time, 0.8)), "test")
    fit <- weighted_concordance(input, score, influence = TRUE)

    g <- censoring_before(time, input$censored)(time)
    pairs <- NULL
    for (i in input$cases[g[input$cases] > 0]) {
      for (j in seq_len(n)) {
        w <- if (time[j] > time[i]) {
          1 / g[i]^2
        } else if (input$competing[j] && time[j] <= time[i] && g[j] > 0) {
          1 / (g[i] * g[j])
        } else {
          next
        }
        pairs <- rbind(pairs, c(i, j, w, (score[i] > score[j]) + 0.5 * (score[i] == score[j])))
      }
    }
    estimate <- sum(pairs[, 3] * pairs[, 4]) / sum(pairs[, 3])
    d <- pairs[, 3] * (pairs[, 4] - estimate) / sum(pairs[, 3])
    phi <- tabulate_sum(pairs[, 1], d, n) + tabulate_sum(pairs[, 2], d, n)
    expect_equal(fit$estimate, estimate, tolerance = 1e-12)
    expect_equal(fit$phi, phi, tolerance = 1e-10)
  }
})
