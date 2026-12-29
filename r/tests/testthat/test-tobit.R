# Replays fixtures/r/tobit.json: Gaussian and logistic Tobit fits with a lower limit, an upper
# limit, or both, and the censored means of their predictions.

TOL <- 1e-9

tobit_data <- function(expected) {
  list(
    camis = data.frame(
      ARM = r_strings(expected$camis_data$ARM),
      Y = r_numbers(expected$camis_data$Y)
    ),
    sim = data.frame(
      arm = r_strings(expected$sim_data$arm),
      x = r_numbers(expected$sim_data$x),
      y_both = r_numbers(expected$sim_data$y_both),
      y_right = r_numbers(expected$sim_data$y_right),
      w = r_numbers(expected$sim_data$w)
    ),
    newdata = data.frame(arm = r_strings(expected$newdata$arm), x = r_numbers(expected$newdata$x))
  )
}

expect_tobit_match <- function(fit, want) {
  table <- as.data.frame(fit)
  expect_equal(unname(coef(fit)), r_numbers(want$coef), tolerance = TOL)
  expect_equal(table$std_error, r_numbers(want$std_error), tolerance = TOL)
  expect_equal(table$statistic, r_numbers(want$statistic), tolerance = TOL)
  expect_equal(table$p_value, r_numbers(want$p_value), tolerance = TOL)
  expect_equal(table$conf_low, r_numbers(want$conf_low), tolerance = TOL)
  expect_equal(table$conf_high, r_numbers(want$conf_high), tolerance = TOL)
  expect_equal(fit$scale, want$scale, tolerance = TOL)
  expect_equal(sqrt(vcov(fit)["log(scale)", "log(scale)"]), want$log_scale_se, tolerance = TOL)
  expect_equal(unname(vcov(fit)), matrix(r_numbers(unlist(want$vcov)), nrow(vcov(fit))),
    tolerance = TOL
  )
  expect_equal(as.numeric(logLik(fit)), want$loglik, tolerance = TOL)
  expect_equal(predict(fit), r_numbers(want$lp), tolerance = TOL)
  expect_equal(predict(fit, type = "mean"), r_numbers(want$fitted_mean), tolerance = TOL)
  expect_identical(nobs(fit), as.integer(want$n))
  expect_identical(fit$n_left, as.integer(want$n_left))
  expect_identical(fit$n_right, as.integer(want$n_right))
  expect_identical(fit$n_uncensored, as.integer(want$n_uncensored))
}

test_that("the CAMIS example matches the fixture", {
  skip_if_no_shared_cases()
  expected <- read_fixture("tobit")
  d <- tobit_data(expected)
  fit <- tobit(Y ~ ARM, data = d$camis, left = 8)
  expect_tobit_match(fit, expected$camis)
  arms <- data.frame(ARM = c("A", "B"))
  expect_equal(predict(fit, newdata = arms), r_numbers(expected$camis$predict_lp), tolerance = TOL)
  expect_equal(
    predict(fit, newdata = arms, type = "mean"), r_numbers(expected$camis$predict_mean),
    tolerance = TOL
  )
  # The published CAMIS results.
  expect_lt(abs(coef(fit)[[2]] - 1.8225), 5e-5)
  expect_lt(abs(as.data.frame(fit)$std_error[2] - 0.8061), 5e-5)
  expect_lt(abs(log(fit$scale) - 0.5491), 5e-5)

  null_fit <- tobit(Y ~ 1, data = d$camis, left = 8)
  expect_tobit_match(null_fit, expected$camis_null)
  expect_null(null_fit$lr_test)
  expect_equal(fit$loglik[1L], null_fit$loglik[2L], tolerance = 1e-10)
})

test_that("two limits, weights, and an upper limit alone match the fixture", {
  skip_if_no_shared_cases()
  expected <- read_fixture("tobit")
  d <- tobit_data(expected)
  for (dist in c("gaussian", "logistic")) {
    want <- expected$sim_both[[dist]]
    fit <- tobit(y_both ~ arm + x, data = d$sim, left = 8, right = 13, dist = dist)
    expect_tobit_match(fit, want)
    expect_equal(predict(fit, newdata = d$newdata), r_numbers(want$predict_lp), tolerance = TOL)
    expect_equal(
      predict(fit, newdata = d$newdata, type = "mean"), r_numbers(want$predict_mean),
      tolerance = TOL
    )
  }
  weighted <- tobit(y_both ~ arm + x, data = d$sim, weights = w, left = 8, right = 13)
  expect_tobit_match(weighted, expected$sim_weights)

  right <- tobit(y_right ~ arm + x, data = d$sim, left = -Inf, right = 12)
  expect_tobit_match(right, expected$sim_right)
  expect_equal(
    predict(right, newdata = d$newdata, type = "mean"), r_numbers(expected$sim_right$predict_mean),
    tolerance = TOL
  )
})

test_that("the Gaussian fits agree with censReg", {
  skip_if_no_shared_cases()
  expected <- read_fixture("tobit")
  d <- tobit_data(expected)
  fits <- list(
    camis = list(tobit(Y ~ ARM, data = d$camis, left = 8), expected$camis$censreg),
    camis_null = list(tobit(Y ~ 1, data = d$camis, left = 8), expected$camis_null$censreg),
    sim_both = list(
      tobit(y_both ~ arm + x, data = d$sim, left = 8, right = 13),
      expected$sim_both$gaussian$censreg
    ),
    sim_right = list(
      tobit(y_right ~ arm + x, data = d$sim, left = -Inf, right = 12),
      expected$sim_right$censreg
    )
  )
  for (pair in fits) {
    fit <- pair[[1L]]
    want <- pair[[2L]]
    # censReg stops a little short of the maximum, so it agrees to about 1e-8.
    expect_equal(c(unname(coef(fit)), log(fit$scale)), r_numbers(want$coef), tolerance = 1e-7)
    expect_equal(unname(sqrt(diag(vcov(fit)))), r_numbers(want$std_error), tolerance = 1e-6)
    expect_equal(as.numeric(logLik(fit)), want$loglik, tolerance = 1e-9)
  }
})

lab <- data.frame(
  arm = rep(c("A", "B"), each = 10),
  value = c(
    8.0, 8.0, 8.0, 8.0, 8.9, 9.5, 9.9, 10.3, 11.0, 11.2,
    8.0, 9.2, 9.9, 10.0, 10.6, 10.6, 11.3, 11.8, 12.9, 13.0
  ),
  x = c(0.3, -1.2, 0.8, 0.1, -0.5, 1.4, -0.9, 0.6, -0.2, 1.1, 0.4, -0.7, 0.9, -1.5, 0.2, 1.3, -0.4,
    0.7, -1.1, 0.5)
)

test_that("integer weights equal repeated rows", {
  w <- rep(c(1, 2, 3, 1), 5)
  weighted <- tobit(value ~ arm + x, data = lab, weights = w, left = 8)
  repeated <- tobit(value ~ arm + x, data = lab[rep(seq_len(20), w), ], left = 8)
  expect_equal(coef(weighted), coef(repeated), tolerance = 1e-10)
  expect_equal(vcov(weighted), vcov(repeated), tolerance = 1e-10)
  expect_equal(logLik(weighted)[1], logLik(repeated)[1], tolerance = 1e-12)
})

test_that("without censoring the fit is least squares", {
  ls <- stats::lm(value ~ arm + x, data = lab)
  fit <- tobit(value ~ arm + x, data = lab, left = -Inf)
  expect_equal(coef(fit), coef(ls), tolerance = 1e-10)
  expect_equal(fit$scale, sqrt(mean(residuals(ls)^2)), tolerance = 1e-10)
  expect_equal(predict(fit, type = "mean"), predict(fit), tolerance = 1e-12)
})

test_that("values beyond the limits are censored at them", {
  moved <- lab
  moved$value[moved$value <= 8] <- 5
  expect_equal(
    coef(tobit(value ~ arm, data = moved, left = 8)),
    coef(tobit(value ~ arm, data = lab, left = 8))
  )
})

test_that("missing rows are dropped", {
  holes <- lab
  holes$value[c(3, 16)] <- NA
  fit <- tobit(value ~ arm, data = holes, left = 8)
  expect_identical(fit$n, 18L)
  expect_identical(fit$n_dropped, 2L)
  expect_equal(coef(fit), coef(tobit(value ~ arm, data = holes[-c(3, 16), ], left = 8)))
  expect_output(print(fit), "2 rows were dropped")
})

test_that("the logistic mean is right far into the tails", {
  fit <- tobit(value ~ x, data = lab, left = 8, right = 12.5, dist = "logistic")
  far <- data.frame(x = c(-500, 500))
  expect_equal(predict(fit, newdata = far, type = "mean"), c(8, 12.5))
})

test_that("tidy, glance, print, and the likelihood methods", {
  fit <- tobit(value ~ arm + x, data = lab, left = 8)
  expect_identical(tidy(fit), as.data.frame(fit))
  expect_named(
    as.data.frame(fit),
    c("term", "estimate", "std_error", "statistic", "p_value", "conf_low", "conf_high")
  )
  g <- glance(fit)
  expect_named(g, c(
    "dist", "left", "right", "n", "n_left", "n_uncensored", "n_right", "scale", "loglik", "aic",
    "bic"
  ))
  expect_equal(g$aic, AIC(fit))
  expect_equal(g$bic, BIC(fit))
  expect_identical(attr(logLik(fit), "df"), 4L)
  expect_identical(fit$lr_test$df, 2L)
  narrow <- as.data.frame(fit, conf_level = 0.9)
  expect_equal(narrow$conf_high - narrow$estimate, stats::qnorm(0.95) * narrow$std_error)
  expect_output(print(fit), "5 left-censored, 15 uncensored, 0 right-censored")
  expect_output(print(fit), "Likelihood ratio test")
})

test_that("the arguments are checked", {
  expect_error(tobit(value ~ arm, data = lab, left = 8, dist = "weibull"))
  expect_error(tobit(value ~ arm, data = lab, left = 5, right = 5), "below `right`")
  expect_error(tobit(value ~ arm, data = lab, left = NA), "`left`")
  expect_error(tobit(arm ~ x, data = lab), "numeric response")
  expect_error(tobit(Surv(value, rep(1, 20)) ~ x, data = lab), "numeric response")
  expect_error(tobit(value ~ arm, data = lab, weights = rep(-1, 20)), "non-negative")
  expect_error(tobit(value ~ arm, data = lab, left = 20), "between the limits")
  expect_error(predict(tobit(value ~ arm, data = lab, left = 8), type = "median"))
})
