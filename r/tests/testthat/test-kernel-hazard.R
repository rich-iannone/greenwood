# Replays fixtures/r/kernel_hazard_muhaz and fixtures/r/kernel_hazard_lung, and checks the kernels
# and the window against their definitions.

TOL <- 1e-9

test_that("the smoothed hazard matches the fixture on data without ties", {
  skip_if_no_shared_cases()
  fixture <- read_fixture("kernel_hazard_muhaz")
  data <- data.frame(time = r_numbers(fixture$time), status = r_numbers(fixture$status))
  for (case in fixture$cases) {
    fit <- kernel_hazard(Surv(time, status) ~ 1,
      data = data, bandwidth = fixture$bandwidth, kernel = case$kernel,
      boundary = case$boundary, min_time = fixture$min_time, max_time = fixture$max_time
    )
    out <- as.data.frame(fit)
    label <- paste(case$kernel, case$boundary)
    expect_equal(out$time, r_numbers(fixture$grid), tolerance = TOL, label = label)
    expect_equal(out$estimate, r_numbers(case$estimate), tolerance = TOL, label = label)
  }
})

test_that("ties, weights, groups, and delayed entry match the fixture", {
  skip_if_no_shared_cases()
  fixture <- read_fixture("kernel_hazard_lung")
  lung <- data.frame(
    time = r_numbers(fixture$time), status = r_numbers(fixture$status),
    sex = r_numbers(fixture$sex), w = r_numbers(fixture$weight), entry = r_numbers(fixture$entry)
  )
  check <- function(fit, name) {
    out <- as.data.frame(fit)
    for (label in names(fixture$curves[[name]])) {
      want <- fixture$curves[[name]][[label]]
      got <- out[out$strata == label, ]
      expect_equal(got$time, r_numbers(want$grid), tolerance = TOL, label = paste(name, label))
      expect_equal(got$estimate, r_numbers(want$estimate), tolerance = TOL, label = paste(name, label))
      expect_equal(got$std_error, r_numbers(want$std_error), tolerance = TOL,
        label = paste(name, label, "std_error")
      )
    }
  }
  check(kernel_hazard(Surv(time, status) ~ 1, data = lung, bandwidth = 60), "tied_epanechnikov_left")
  check(
    kernel_hazard(Surv(time, status) ~ 1,
      data = lung, bandwidth = 90, kernel = "biweight", boundary = "both", max_time = 700
    ),
    "tied_biweight_both"
  )
  check(
    kernel_hazard(Surv(time, status) ~ 1,
      data = lung, bandwidth = 45, kernel = "rectangular", boundary = "none"
    ),
    "tied_rectangular_none"
  )
  check(kernel_hazard(Surv(time, status) ~ 1, data = lung), "tied_default_bandwidth")
  check(kernel_hazard(Surv(time, status) ~ 1, data = lung, weights = w, bandwidth = 75), "weighted")
  check(
    kernel_hazard(Surv(time, status) ~ sex,
      data = lung, bandwidth = 80, kernel = "triweight", boundary = "both"
    ),
    "by_sex"
  )
  check(kernel_hazard(Surv(entry, time, status) ~ 1, data = lung, bandwidth = 70), "delayed_entry")
})

test_that("each kernel integrates to 1, and each boundary kernel keeps its first moment at 0", {
  x <- seq(-1, 1, length.out = 20001)
  dx <- diff(x)[1]
  for (kernel in c("rectangular", "epanechnikov", "biweight", "triweight")) {
    expect_equal(sum(kh_kernel(kernel, 1, x)) * dx, 1, tolerance = 1e-3, label = kernel)
    for (q in c(0, 0.3, 0.8)) {
      k <- kh_kernel(kernel, q, x)
      expect_equal(sum(k) * dx, 1, tolerance = 1e-3, label = paste(kernel, q))
      expect_equal(sum(x * k) * dx, 0, tolerance = 1e-3, label = paste(kernel, q, "moment"))
    }
  }
})

test_that("a constant hazard is recovered in the interior and at the boundary", {
  # Back-to-back rows of width 0.002, each ending in an event, put one subject at risk at each
  # event time. Every Nelson-Aalen increment is 1, so the hazard is 500 throughout.
  n <- 10000
  rows <- data.frame(entry = (seq_len(n) - 1) / 500, time = seq_len(n) / 500, status = 1)
  for (kernel in c("rectangular", "epanechnikov", "biweight", "triweight")) {
    fit <- kernel_hazard(Surv(entry, time, status) ~ 1,
      data = rows, bandwidth = 1, kernel = kernel, boundary = "both"
    )
    at <- predict(fit, times = c(0, 0.5, 10, 19.5, 20))
    expect_true(all(abs(at$estimate / 500 - 1) < 1e-2), label = kernel)
  }
  # Without the correction, the estimate at the start is about half the hazard.
  plain <- kernel_hazard(Surv(entry, time, status) ~ 1, data = rows, bandwidth = 1, boundary = "none")
  expect_equal(predict(plain, times = 0)$estimate, 250, tolerance = 1e-2)
})

test_that("the window and the limits behave", {
  fit <- kernel_hazard(Surv(time, status) ~ 1, data = small_cox, bandwidth = 150)
  out <- as.data.frame(fit, n_grid = 11)
  expect_named(out, c("strata", "time", "estimate", "std_error", "conf_low", "conf_high"))
  expect_identical(nrow(out), 11L)
  expect_identical(out$strata, rep("all", 11))
  expect_identical(out$time[1], 0)
  expect_identical(out$time[11], max(small_cox$time[small_cox$status == 2]))
  z <- qnorm(0.975)
  inside <- out$estimate > 0
  expect_equal(out$conf_low[inside], out$estimate[inside] * exp(-z * out$std_error[inside] /
    out$estimate[inside]))
  expect_true(all(out$estimate >= 0))

  # Outside the window the estimate is NA.
  at <- predict(fit, times = c(-1, 100, 1e6))
  expect_true(is.na(at$estimate[1]) && is.na(at$estimate[3]) && is.na(at$conf_high[3]))
  expect_false(is.na(at$estimate[2]))
  # predict() and as.data.frame() agree on the grid.
  expect_equal(predict(fit, times = out$time)$estimate, out$estimate)

  # Groups keep the strata layout, and the default bandwidth follows each group.
  by_sex <- kernel_hazard(Surv(time, status) ~ sex, data = small_cox)
  frame <- as.data.frame(by_sex, n_grid = 3)
  expect_named(frame, c("strata", "sex", "time", "estimate", "std_error", "conf_low", "conf_high"))
  expect_identical(unique(frame$strata), c("sex=1", "sex=2"))
  bandwidths <- vapply(by_sex$curves, function(curve) curve$bandwidth, numeric(1))
  expect_identical(length(unique(bandwidths)), 2L)
  expect_output(print(by_sex), "bandwidth")
  expect_identical(nrow(tidy(by_sex)), 202L)
  glanced <- glance(by_sex)
  expect_named(glanced, c("strata", "sex", "n", "events", "min_time", "max_time", "bandwidth"))
  expect_identical(glanced$bandwidth, bandwidths)
})

test_that("bad input is rejected", {
  expect_error(
    kernel_hazard(Surv(time, status) ~ 1, data = small_cox, bandwidth = 0),
    "positive"
  )
  expect_error(
    kernel_hazard(Surv(time, status) ~ 1, data = small_cox, kernel = "gaussian"),
    "should be one of"
  )
  expect_error(
    kernel_hazard(Surv(time, status) ~ 1, data = small_cox, min_time = 500, max_time = 100),
    "less than"
  )
  expect_error(
    kernel_hazard(Surv(time, rep(0, 30)) ~ 1, data = small_cox),
    "has none"
  )
  fit <- kernel_hazard(Surv(time, status) ~ 1, data = small_cox)
  expect_error(predict(fit, times = numeric()), "one or more numbers")
  expect_error(as.data.frame(fit, n_grid = 1), "no less than 2")
  expect_error(
    kernel_hazard(Surv(time, time2, type = "interval2") ~ 1,
      data = data.frame(time = 1:3, time2 = 2:4)
    ),
    "counting-process"
  )
})
