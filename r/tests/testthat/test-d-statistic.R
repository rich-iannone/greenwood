# d_statistic(): the d_statistic fixture. `veteran` scores by Karnofsky score, with many ties, and
# `pbc_test` scores rows the model wasn't fit to.

TOL <- 1e-9

test_that("d_statistic() matches the fixture", {
  skip_if_no_shared_cases()
  expected <- read_fixture("d_statistic")
  for (case in c("lung", "veteran", "pbc_test")) {
    e <- expected[[case]]
    out <- d_statistic(Surv(r_numbers(e$time), r_numbers(e$status)), risk = r_numbers(e$risk))
    for (column in c("estimate", "std_error", "conf_low", "conf_high", "r_squared")) {
      expect_equal(out[[column]], e[[column]], tolerance = TOL, info = paste(case, column))
    }
    expect_identical(out$n, length(e$time))
    expect_identical(out$n_event, as.integer(e$n_event))
  }
})

test_that("d_statistic() gives one row and depends on the scores' ranks only", {
  l <- lung[!is.na(lung$ph.ecog), ]
  y <- Surv(l$time, l$status == 2)
  risk <- l$age + 0.01 * l$ph.ecog
  out <- d_statistic(y, risk = risk)
  expect_s3_class(out, "data.frame")
  expect_named(out, c("estimate", "std_error", "conf_low", "conf_high", "r_squared", "n", "n_event"))
  expect_equal(nrow(out), 1L)
  expect_true(out$conf_low < out$estimate && out$estimate < out$conf_high)
  expect_true(out$r_squared > 0 && out$r_squared < 1)

  expect_equal(d_statistic(y, risk = exp(risk / 10))$estimate, out$estimate, tolerance = 1e-10)
  flipped <- d_statistic(y, risk = -risk)
  expect_equal(flipped$estimate, -out$estimate, tolerance = 1e-8)
  expect_equal(flipped$std_error, out$std_error, tolerance = 1e-8)
  expect_equal(flipped$r_squared, out$r_squared, tolerance = 1e-8)

  wide <- d_statistic(y, risk = risk, conf_level = 0.99)
  expect_gt(wide$conf_high - wide$conf_low, out$conf_high - out$conf_low)
})

test_that("d_statistic() checks its inputs", {
  y <- Surv(c(1, 2, 3, 4), c(1, 0, 1, 1))
  expect_error(d_statistic(y, risk = c(1, 2)))
  expect_error(d_statistic(y, risk = c(1, NA, 2, 3)))
  expect_error(d_statistic(y, risk = rep(1, 4)), "two values")
  expect_error(d_statistic(Surv(c(1, 2, 3), c(0, 0, 0)), risk = c(1, 2, 3)), "at least one event")
  expect_error(d_statistic(y, risk = 1:4, conf_level = 1))
  expect_error(d_statistic(Surv(c(1, 2, 3), c(2, 3, 4), type = "interval2"), risk = 1:3))
})
