# life_table(): the life_table fixture, for lung overall, by sex, with weights, with an empty last
# interval, and with log-log limits.

TOL <- 1e-9

LIFE_TABLE_COLUMNS <- c(
  "start", "end", "n_enter", "n_censor", "n_event", "n_risk", "prob_event", "estimate",
  "std_error", "conf_low", "conf_high", "density", "density_std_error", "hazard",
  "hazard_std_error"
)

expect_life_table <- function(out, expected, what) {
  for (column in LIFE_TABLE_COLUMNS) {
    expect_equal(
      out[[column]], r_numbers(expected[[column]]),
      tolerance = TOL, info = paste(what, column)
    )
  }
}

test_that("life_table() matches the fixture", {
  skip_if_no_shared_cases()
  expected <- read_fixture("life_table")
  l <- lung
  l$w <- r_numbers(expected$weights)
  expect_life_table(
    life_table(Surv(time, status) ~ 1, data = l, breaks = seq(0, 900, 150)),
    expected$lung, "lung"
  )
  expect_life_table(
    life_table(Surv(time, status) ~ 1, data = l, breaks = seq(0, 1000, 250), weights = w),
    expected$weighted, "weighted"
  )
  expect_life_table(
    life_table(Surv(time, status) ~ 1, data = l, breaks = c(0, 300, 600, 900, 1200)),
    expected$tail, "tail"
  )
  expect_life_table(
    life_table(
      Surv(time, status) ~ 1, data = l, breaks = seq(0, 900, 150), conf_type = "log-log"
    ),
    expected$log_log, "log_log"
  )
  by_sex <- life_table(Surv(time, status) ~ sex, data = l, breaks = seq(0, 900, 150))
  expect_identical(unique(by_sex$strata), c("sex=1", "sex=2"))
  for (label in names(expected$sex)) {
    expect_life_table(by_sex[by_sex$strata == label, ], expected$sex[[label]], label)
  }
})

test_that("life_table() gives the same layout for one table as for several", {
  one <- life_table(Surv(time, status) ~ 1, data = lung, breaks = c(0, 200, 400))
  expect_named(one, c("strata", LIFE_TABLE_COLUMNS))
  expect_identical(one$strata, rep("all", 3L))
  expect_identical(one$end, c(200, 400, Inf))
  two <- life_table(Surv(time, status) ~ sex, data = lung, breaks = c(0, 200, 400))
  expect_named(two, c("strata", "sex", LIFE_TABLE_COLUMNS))
  expect_identical(two$sex, rep(c(1, 2), each = 3L))
})

test_that("life_table() counts add up and the last interval has no rates", {
  out <- life_table(Surv(time, status) ~ 1, data = lung, breaks = seq(0, 1000, 100))
  expect_identical(out$n_enter[1L], 228)
  expect_identical(sum(out$n_event), 165)
  expect_identical(sum(out$n_event + out$n_censor), 228)
  expect_equal(out$n_risk, out$n_enter - out$n_censor / 2)
  k <- nrow(out)
  expect_equal(out$n_enter[-1L], (out$n_enter - out$n_event - out$n_censor)[-k])
  expect_true(all(is.na(out[k, c("density", "density_std_error", "hazard", "hazard_std_error")])))
  expect_identical(out$estimate[1L], 1)
  expect_identical(out$std_error[1L], 0)
})

test_that("without censoring, life_table() gives the empirical survival", {
  d <- data.frame(time = c(1, 2.5, 2.5, 4, 6, 7.5, 9, 12), status = 1)
  out <- life_table(Surv(time, status) ~ 1, data = d, breaks = c(0, 2, 5, 8))
  expect_equal(out$estimate, c(1, 7 / 8, 4 / 8, 2 / 8))
  expect_equal(out$prob_event, c(1 / 8, 3 / 7, 2 / 4, 2 / 2))
})

test_that("whole-number weights match repeated rows", {
  d <- data.frame(
    time = c(3, 5, 8, 11, 14, 20), status = c(1, 0, 1, 1, 0, 1), count = c(2, 1, 3, 1, 2, 1)
  )
  weighted <- life_table(Surv(time, status) ~ 1, data = d, breaks = c(0, 6, 12), weights = count)
  repeated <- life_table(
    Surv(time, status) ~ 1, data = d[rep(seq_len(nrow(d)), d$count), ], breaks = c(0, 6, 12)
  )
  expect_equal(weighted, repeated)
})

test_that("an interval no one enters has no estimate", {
  d <- data.frame(time = c(1, 2, 3), status = c(1, 0, 1))
  out <- life_table(Surv(time, status) ~ 1, data = d, breaks = c(0, 2, 5))
  expect_identical(out$n_enter[3L], 0)
  expect_true(is.na(out$prob_event[3L]))
})

test_that("life_table() checks its inputs", {
  d <- data.frame(time = c(1, 2, 3), status = c(1, 0, 1))
  expect_error(life_table(Surv(time, status) ~ 1, data = d, breaks = c(0, 2, 2)), "increasing")
  expect_error(life_table(Surv(time, status) ~ 1, data = d, breaks = c(0, Inf)), "finite")
  expect_error(life_table(Surv(time, status) ~ 1, data = d, breaks = numeric()), "one or more")
  expect_error(life_table(Surv(time, status) ~ 1, data = d), "one or more")
  expect_error(
    life_table(Surv(time, status) ~ 1, data = d, breaks = c(1.5, 3)), "first of `breaks`"
  )
  expect_error(life_table(Surv(time, status) ~ 1, data = d, breaks = 0, conf_level = 1))
  expect_error(life_table(Surv(time, status) ~ 1, data = d, breaks = 0, conf_type = "logit"))
  expect_error(
    life_table(Surv(c(0, 1), c(1, 2), c(1, 1)) ~ 1, breaks = c(0, 2))
  )
})
