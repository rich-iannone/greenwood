# AFT fits with the location-scale distributions, which model the time itself rather than its log:
# dist = "extreme", "logistic", and "gaussian". Replays fixtures/r/aft_location.json from
# scripts/generate_aft_location_fixture.R. The fixture's deviance and response residuals and its
# dfbeta are checked against the `*_corrected` values.

TOL <- 1e-9
LOCATION_DISTS <- c("extreme", "logistic", "gaussian")
TWINS <- c(extreme = "weibull", logistic = "loglogistic", gaussian = "lognormal")

location_data <- function(fixture) {
  d <- fixture$data
  data.frame(
    age = r_numbers(d$age),
    sex = r_numbers(d$sex),
    time = r_numbers(d$time),
    status = r_numbers(d$status),
    w = r_numbers(d$weights),
    lower = r_numbers(d$interval_lower),
    upper = r_numbers(d$interval_upper)
  )
}

location_aft <- function(case, dist, data) {
  switch(case,
    right = aft(Surv(time, status) ~ age + sex, data = data, dist = dist, tol = 1e-13),
    shifted = aft(
      Surv(time - 200, status) ~ age + sex, data = data, weights = w, dist = dist, tol = 1e-13
    ),
    interval = aft(
      Surv(lower, upper, type = "interval2") ~ age + sex, data = data, dist = dist, tol = 1e-13
    )
  )
}

test_that("the fits match the fixture", {
  skip_if_no_shared_cases()
  fixture <- read_fixture("aft_location")
  data <- location_data(fixture)
  new_subjects <- data.frame(
    age = r_numbers(fixture$pred_newdata$age), sex = r_numbers(fixture$pred_newdata$sex)
  )
  p <- r_numbers(fixture$pred_p)
  times <- r_numbers(fixture$pred_times)
  for (expected in fixture$fits) {
    fit <- location_aft(expected$case, expected$dist, data)
    label <- paste(expected$case, expected$dist)
    table <- as.data.frame(fit)
    expect_identical(table$term, r_strings(expected$terms), label = label)
    expect_identical(fit$n, as.integer(expected$n), label = label)
    expect_equal(table$estimate, r_numbers(expected$coef), tolerance = TOL, label = label)
    expect_equal(table$std_error, r_numbers(expected$coef_se), tolerance = 1e-8, label = label)
    expect_equal(fit$scale, expected$scale, tolerance = TOL, label = label)
    expect_equal(sqrt(vcov(fit)["log(scale)", "log(scale)"]), expected$log_scale_se,
      tolerance = 1e-8, label = label
    )
    expect_equal(unname(vcov(fit)), fixture_matrix(expected$vcov), tolerance = 1e-8,
      label = label
    )
    expect_equal(fit$loglik, c(expected$null_loglik, expected$loglik), tolerance = TOL,
      label = label
    )

    q <- predict(fit, newdata = new_subjects, type = "quantile", p = p)
    expect_equal(q$estimate, c(t(fixture_matrix(expected$pred_quantile))), tolerance = TOL,
      label = label
    )
    expect_equal(q$std_error, c(t(fixture_matrix(expected$pred_quantile_se))),
      tolerance = 1e-8, label = label
    )
    # A quantile on the time scale itself has plain Wald limits.
    expect_equal(q$conf_high - q$estimate, z_value(0.95) * q$std_error, tolerance = 1e-12)

    s <- predict(fit, newdata = new_subjects, type = "survival", times = times)
    expect_equal(s$estimate, c(t(fixture_matrix(expected$pred_survival))), tolerance = TOL,
      label = label
    )
    expect_equal(s$std_error, c(t(fixture_matrix(expected$pred_survival_se))),
      tolerance = 1e-6, label = label
    )

    m <- predict(fit, newdata = new_subjects, type = "mean")
    expect_equal(m$estimate, r_numbers(expected$mean), tolerance = TOL, label = label)
    expect_equal(m$std_error, r_numbers(expected$mean_se), tolerance = 1e-6, label = label)
    expect_equal(m$conf_low, m$estimate - z_value(0.95) * m$std_error, tolerance = 1e-12)

    e <- predict(fit, newdata = new_subjects, type = "expectation", tau = fixture$tau)
    expect_equal(e$estimate, r_numbers(expected$rmst), tolerance = 1e-8, label = label)
    expect_equal(e$std_error, r_numbers(expected$rmst_se), tolerance = 1e-5, label = label)

    expect_equal(unname(residuals(fit, type = "response")),
      r_numbers(expected$response_corrected),
      tolerance = 1e-8, label = label
    )
    expect_equal(unname(residuals(fit, type = "deviance")),
      r_numbers(expected$deviance_corrected),
      tolerance = 1e-7, label = label
    )
    expect_equal(unname(residuals(fit, type = "dfbeta")), fixture_matrix(expected$dfbeta_corrected),
      tolerance = 1e-6, label = label
    )
  }
})

test_that("a shift in the time moves only the intercept", {
  for (dist in LOCATION_DISTS) {
    base <- aft(Surv(time, status) ~ age, data = lung, dist = dist)
    shifted <- aft(Surv(time - 500, status) ~ age, data = lung, dist = dist)
    expect_equal(coef(shifted)[[1L]], coef(base)[[1L]] - 500, tolerance = 1e-8)
    expect_equal(coef(shifted)[[2L]], coef(base)[[2L]], tolerance = 1e-7)
    expect_equal(shifted$scale, base$scale, tolerance = 1e-8)
    expect_equal(shifted$loglik, base$loglik, tolerance = 1e-10)
  }
})

test_that("the log of the time gives the log-time model", {
  for (dist in LOCATION_DISTS) {
    twin <- aft(Surv(time, status) ~ age + sex, data = lung, dist = TWINS[[dist]])
    location <- aft(Surv(log(time), status) ~ age + sex, data = lung, dist = dist)
    expect_equal(coef(location), coef(twin), tolerance = 1e-8)
    expect_equal(location$scale, twin$scale, tolerance = 1e-8)
    # The two log-likelihoods differ by the Jacobian of the log at the event times.
    expect_equal(location$loglik[2L], twin$loglik[2L] + sum(log(lung$time[lung$status == 2])))
    expect_equal(residuals(location), residuals(twin), tolerance = 1e-8)
  }
})

test_that("split rows condition on their start", {
  set.seed(3)
  n <- 120
  x <- stats::rnorm(n)
  time <- 2 * x + stats::rnorm(n)
  event <- as.numeric(stats::runif(n) < 0.7)
  whole <- data.frame(start = -1e3, stop = time, event = event, x = x)
  cut <- time - 0.5
  split <- data.frame(
    start = c(rep(-1e3, n), cut), stop = c(cut, time), event = c(rep(0, n), event), x = c(x, x)
  )
  for (dist in LOCATION_DISTS) {
    a <- aft(Surv(start, stop, event) ~ x, data = whole, dist = dist)
    b <- aft(Surv(start, stop, event) ~ x, data = split, dist = dist)
    expect_equal(coef(b), coef(a), tolerance = 1e-7)
    expect_equal(b$loglik[2L], a$loglik[2L], tolerance = 1e-10)
    # A start far below the data conditions on almost nothing.
    plain <- aft(Surv(stop, event) ~ x, data = whole, dist = dist)
    expect_equal(coef(a), coef(plain), tolerance = 1e-6)
  }
})

test_that("zero and negative times and interval bounds are kept", {
  d <- lung
  d$days <- d$time - 300
  d$days[1L] <- 0
  fit <- aft(Surv(days, status) ~ age, data = d, dist = "logistic")
  expect_identical(fit$n, nrow(d))
  expect_error(aft(Surv(days, status) ~ age, data = d, dist = "loglogistic"), "positive times")
  intervals <- data.frame(
    lower = c(-5, -2, 0, 1, 3, -1, 2, 4),
    upper = c(-1, 1, 2, 4, 5, 0.5, 6, NA)
  )
  fit <- aft(Surv(lower, upper, type = "interval2") ~ 1, data = intervals, dist = "gaussian")
  expect_identical(fit$code, c(rep(3, 7), 0))
})

test_that("the methods know the time scale", {
  fit <- aft(Surv(time, status) ~ age + sex, data = lung, dist = "extreme")
  out <- capture.output(print(fit))
  expect_match(out[2L], "^Extreme value distribution")
  expect_false(any(grepl("time_ratio", out)))
  expect_error(as.data.frame(fit, exponentiate = TRUE), "differences in time")
  expect_identical(glance(fit)$dist, "extreme")
  expect_identical(tidy(fit)$term, c("(Intercept)", "age", "sex"))
  expect_match(capture.output(print(aft(Surv(time, status) ~ 1, data = lung, dist = "gaussian")))[2L],
    "^Gaussian distribution"
  )
  median <- predict(fit, newdata = lung[1L, ], type = "quantile")
  w_half <- log(-log(0.5))
  expect_equal(median$estimate, predict(fit, newdata = lung[1L, ]) + fit$scale * w_half)
})

test_that("bad input is rejected", {
  for (dist in LOCATION_DISTS) {
    expect_error(
      aft(Surv(time, status) ~ age, data = lung, dist = dist, threshold = TRUE),
      "whose location already shifts the time"
    )
  }
})
