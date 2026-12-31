# AFT and parametric fits to left- and interval-censored responses. Replays the fixtures in
# fixtures/r/ (aft_censored_*, parametric_censored_*) from scripts/generate_aft_censoring_fixtures.R,
# and checks the likelihood pieces, the ways of writing the same response, and the residuals.
#
# Both responses are built from lung. The interval-censored one has visits every 90 days, and the
# left-censored one hides every time up to 150 days. The fixtures' extreme-value deviance and
# response residuals, and their dfbeta and dfbetas, are checked against the `*_corrected` values,
# which use the exact saturated fit of an interval-censored row and the right sign of its score in
# the log scale.

TOL <- 1e-9
SURVREG_DISTS <- c("weibull", "exponential", "lognormal", "loglogistic")
KINDS <- c("interval", "left")

censored_data <- function() {
  d <- read_fixture("aft_censored_data")
  data.frame(
    age = r_numbers(d$age),
    sex = r_numbers(d$sex),
    time1 = r_numbers(d$interval_time1),
    time2 = r_numbers(d$interval_time2),
    code = r_numbers(d$interval_code),
    left_time = r_numbers(d$left_time),
    left_status = r_numbers(d$left_status)
  )
}

censored_aft <- function(kind, dist, data = censored_data(), ...) {
  if (kind == "interval") {
    aft(Surv(time1, time2, code, type = "interval") ~ age + sex, data = data, dist = dist, ...)
  } else {
    aft(Surv(left_time, left_status, type = "left") ~ age + sex, data = data, dist = dist, ...)
  }
}

expect_same_fit <- function(a, b) {
  expect_equal(coef(a), coef(b), tolerance = 1e-10)
  expect_equal(vcov(a), vcov(b), tolerance = 1e-8)
  expect_equal(a$scale, b$scale, tolerance = 1e-10)
  expect_equal(a$loglik, b$loglik, tolerance = 1e-12)
  expect_identical(a$n, b$n)
  expect_identical(a$n_event, b$n_event)
}

# -- the fixtures ----------------------------------------------------------------------------------

test_that("the fits match the fixtures", {
  skip_if_no_shared_cases()
  data <- censored_data()
  new_subjects <- data.frame(age = c(50, 70, 60), sex = c(1, 2, 1))
  for (dist in SURVREG_DISTS) {
    for (kind in KINDS) {
      expected <- read_fixture(paste0("aft_censored_", dist))[[kind]]
      fit <- censored_aft(kind, dist, data)
      label <- paste(dist, kind)
      table <- as.data.frame(fit)
      expect_identical(table$term, r_strings(expected$terms), label = label)
      expect_identical(fit$n, as.integer(expected$n), label = label)
      expect_equal(table$estimate, r_numbers(expected$coef), tolerance = TOL, label = label)
      expect_equal(table$std_error, r_numbers(expected$coef_se), tolerance = TOL, label = label)
      expect_equal(fit$scale, expected$scale, tolerance = TOL, label = label)
      expect_equal(unname(vcov(fit)), fixture_matrix(expected$vcov), tolerance = TOL,
        label = label
      )
      expect_equal(fit$loglik, c(expected$null_loglik, expected$loglik), tolerance = TOL,
        label = label
      )
      if (dist != "exponential") {
        expect_equal(sqrt(vcov(fit)["log(scale)", "log(scale)"]), expected$log_scale_se,
          tolerance = TOL, label = label
        )
      }

      p <- r_numbers(expected$pred_p)
      q <- predict(fit, newdata = new_subjects, type = "quantile", p = p)
      expect_equal(q$estimate, c(t(fixture_matrix(expected$pred_quantile))), tolerance = TOL,
        label = label
      )
      expect_equal(q$std_error, c(t(fixture_matrix(expected$pred_quantile_se))),
        tolerance = 1e-8, label = label
      )

      # The fixture's survival and restricted-mean gradients are numerical (numDeriv).
      times <- r_numbers(expected$pred_times)
      s <- predict(fit, newdata = new_subjects, type = "survival", times = times)
      expect_equal(s$estimate, c(t(fixture_matrix(expected$pred_survival))), tolerance = TOL,
        label = label
      )
      expect_equal(s$std_error, c(t(fixture_matrix(expected$pred_survival_se))),
        tolerance = 1e-7, label = label
      )
      e <- predict(fit, newdata = new_subjects, type = "expectation", tau = expected$tau)
      expect_equal(e$estimate, r_numbers(expected$rmst), tolerance = TOL, label = label)
      expect_equal(e$std_error, r_numbers(expected$rmst_se), tolerance = 1e-6, label = label)
    }
  }
})

test_that("the residuals match the fixtures", {
  skip_if_no_shared_cases()
  data <- censored_data()
  for (dist in SURVREG_DISTS) {
    for (kind in KINDS) {
      expected <- read_fixture(paste0("aft_censored_", dist))[[kind]]
      fit <- censored_aft(kind, dist, data)
      label <- paste(dist, kind)
      expect_equal(residuals(fit, type = "deviance"), r_numbers(expected$deviance_corrected),
        tolerance = TOL, label = label
      )
      expect_equal(residuals(fit, type = "response"), r_numbers(expected$response_corrected),
        tolerance = TOL, label = label
      )
      dfbeta <- residuals(fit, type = "dfbeta")
      expect_identical(colnames(dfbeta), rownames(vcov(fit)), label = label)
      expect_equal(unname(dfbeta), fixture_matrix(expected$dfbeta_corrected), tolerance = TOL,
        label = label
      )
      expect_equal(
        unname(residuals(fit, type = "dfbetas")), fixture_matrix(expected$dfbetas_corrected),
        tolerance = TOL, label = label
      )
      # On a left-censored response, the reference's own residuals are already right.
      if (kind == "left") {
        expect_equal(residuals(fit, type = "deviance"), r_numbers(expected$deviance),
          tolerance = TOL, label = label
        )
        expect_equal(unname(dfbeta), fixture_matrix(expected$dfbeta), tolerance = TOL,
          label = label
        )
      }
    }
  }
})

test_that("the generalized gamma matches the fixture", {
  skip_if_no_shared_cases()
  data <- censored_data()
  new_subjects <- data.frame(age = c(50, 70, 60), sex = c(1, 2, 1))
  for (kind in KINDS) {
    expected <- read_fixture("aft_censored_gengamma")[[kind]]
    fit <- censored_aft(kind, "gengamma", data)
    # The reference maximum is pinned down to about 1e-8, and its derivatives are numerical.
    tol <- 1e-7
    table <- as.data.frame(fit)
    expect_identical(table$term, r_strings(expected$terms), label = kind)
    expect_equal(table$estimate, r_numbers(expected$coef), tolerance = tol, label = kind)
    expect_equal(table$std_error, r_numbers(expected$coef_se), tolerance = 1e-6, label = kind)
    expect_equal(fit$scale, expected$scale, tolerance = tol, label = kind)
    expect_equal(fit$Q, expected$Q, tolerance = 1e-6, label = kind)
    expect_equal(sqrt(vcov(fit)["Q", "Q"]), expected$Q_se, tolerance = 1e-6, label = kind)
    expect_equal(unname(vcov(fit)), fixture_matrix(expected$vcov), tolerance = 1e-5, label = kind)
    expect_equal(fit$loglik[2], expected$loglik, tolerance = TOL, label = kind)

    times <- r_numbers(expected$pred_times)
    s <- predict(fit, newdata = new_subjects, type = "survival", times = times)
    expect_equal(s$estimate, c(t(fixture_matrix(expected$pred_survival))), tolerance = tol,
      label = kind
    )

    expect_equal(residuals(fit, type = "deviance"), r_numbers(expected$deviance),
      tolerance = 1e-6, label = kind
    )
    expect_equal(unname(residuals(fit, type = "score")), fixture_matrix(expected$score),
      tolerance = 1e-6, label = kind
    )
    expect_equal(unname(residuals(fit, type = "dfbeta")), fixture_matrix(expected$dfbeta),
      tolerance = 1e-5, label = kind
    )

    nested <- test_distributions(fit)
    rows <- expected$nested
    expect_identical(nested$dist, vapply(rows, function(r) r$dist, character(1)), label = kind)
    expect_identical(nested$df, vapply(rows, function(r) as.integer(r$df), integer(1)),
      label = kind
    )
    expect_equal(nested$loglik, vapply(rows, function(r) r$loglik, numeric(1)),
      tolerance = TOL, label = kind
    )
    expect_equal(nested$aic, vapply(rows, function(r) r$aic, numeric(1)),
      tolerance = TOL, label = kind
    )
    expect_equal(nested$lr_statistic, vapply(rows, function(r) r$lr_statistic, numeric(1)),
      tolerance = 1e-6, label = kind
    )
  }
})

test_that("parametric() matches the fixtures", {
  skip_if_no_shared_cases()
  data <- censored_data()
  for (dist in SURVREG_DISTS) {
    for (kind in KINDS) {
      expected <- read_fixture(paste0("parametric_censored_", dist))[[kind]]
      fit <- if (kind == "interval") {
        parametric(Surv(time1, time2, code, type = "interval") ~ 1, data = data, dist = dist)
      } else {
        parametric(Surv(left_time, left_status, type = "left") ~ 1, data = data, dist = dist)
      }
      one <- fit$fits[[1L]]
      label <- paste(dist, kind)
      expect_identical(fit$n, as.integer(expected$n), label = label)
      expect_equal(unname(one$coefficients), expected$mu, tolerance = TOL, label = label)
      expect_equal(sqrt(one$var[1, 1]), expected$mu_se, tolerance = TOL, label = label)
      # The reference stops a little short of the maximum, which the variance shows most.
      expect_equal(unname(one$var), fixture_matrix(expected$vcov), tolerance = 1e-8,
        label = label
      )
      expect_equal(as.numeric(logLik(fit)), expected$loglik, tolerance = TOL, label = label)
      if (dist != "exponential") {
        expect_equal(one$scale, expected$scale, tolerance = TOL, label = label)
        expect_equal(sqrt(one$var[2, 2]), expected$log_scale_se, tolerance = TOL, label = label)
      }
    }
  }
})

# -- the likelihood pieces -------------------------------------------------------------------------

test_that("the derivatives of each row's log-likelihood match differences", {
  z1 <- rep(c(-2.5, -0.8, 0, 0.6, 1.4), each = 4)
  z2 <- z1 + 0.9
  code <- rep(c(0, 1, 2, 3), times = 5)
  h <- 1e-5
  families <- list(
    weibull = aft_family("weibull"),
    lognormal = aft_family("lognormal"),
    loglogistic = aft_family("loglogistic"),
    gengamma_pos = gengamma_family(0.7),
    gengamma_neg = gengamma_family(-0.5)
  )
  for (name in names(families)) {
    family <- families[[name]]
    pieces <- aft_pieces(family, z1, z2, code)
    expect_true(all(is.finite(pieces$g)), label = name)
    at <- function(d1, d2) aft_pieces(family, z1 + d1, z2 + d2, code)
    diff <- function(part, d1, d2) (at(d1, d2)[[part]] - at(-d1, -d2)[[part]]) / (2 * h)
    expect_equal(pieces$g1, diff("g", h, 0), tolerance = 1e-6, label = name)
    expect_equal(pieces$g2, diff("g", 0, h), tolerance = 1e-6, label = name)
    expect_equal(pieces$g11, diff("g1", h, 0), tolerance = 1e-6, label = name)
    expect_equal(pieces$g12, diff("g1", 0, h), tolerance = 1e-6, label = name)
    expect_equal(pieces$g22, diff("g2", 0, h), tolerance = 1e-6, label = name)
    # Only interval-censored rows depend on the upper bound.
    expect_true(all(pieces$g2[code != 3] == 0), label = name)
  }
})

test_that("the gradient and Hessian of the log-likelihood match differences", {
  skip_if_no_shared_cases()
  data <- censored_data()
  parts <- aft_response(Surv(data$time1, data$time2, data$code, type = "interval"), "test")
  x <- cbind(1, data$age / 10, data$sex)
  w <- rep(1, nrow(x))
  h <- 1e-6
  for (dist in c("weibull", "exponential", "lognormal", "loglogistic")) {
    fixed_scale <- dist == "exponential"
    family <- aft_family(dist)
    theta <- c(6, -0.1, 0.3, if (!fixed_scale) -0.3)
    terms <- function(theta, gamma = 0, gamma_gradient = FALSE) {
      aft_terms(
        theta, x, parts$time, parts$time2, parts$code, w, family, fixed_scale, gamma,
        gamma_gradient
      )
    }
    at <- terms(theta)
    steps <- diag(h, length(theta))
    gradient <- apply(steps, 1L, function(e) (terms(theta + e)$loglik - terms(theta - e)$loglik))
    hessian <- apply(steps, 1L, function(e) (terms(theta + e)$gradient - terms(theta - e)$gradient))
    expect_equal(at$gradient, gradient / (2 * h), tolerance = 1e-6, label = dist)
    expect_equal(at$hessian, hessian / (2 * h), tolerance = 1e-6, ignore_attr = TRUE,
      label = dist
    )
    # The derivative in the threshold, at both bounds of each interval. A wider step keeps the
    # rounding in the log-likelihood out of the difference.
    g <- terms(theta, 5, TRUE)$gradient
    by_gamma <- (terms(theta, 5 + 1e-4)$loglik - terms(theta, 5 - 1e-4)$loglik) / 2e-4
    expect_equal(g[length(g)], by_gamma, tolerance = 1e-6, label = dist)
  }
})

# -- reading the response --------------------------------------------------------------------------

test_that("each row gets its bounds and code", {
  y <- Surv(c(1, 2, 3, NA, 4, 0), c(2, Inf, NA, 3, 4, 5), type = "interval2")
  parts <- aft_response(y, "aft()")
  # interval, right (twice), left, exact, and an interval from 0 (left)
  expect_identical(parts$code, c(3, 0, 0, 2, 1, 2))
  expect_identical(parts$time, c(1, 2, 3, 3, 4, 5))
  expect_identical(parts$time2, c(2, 2, 3, 3, 4, 5))
})

test_that("multi-state responses are rejected", {
  states <- c("censor", "a", "b")
  data <- data.frame(time = c(1, 2, 3), state = factor(states, levels = states), x = c(1, 2, 3))
  expect_error(
    aft(Surv(time, state) ~ x, data = data),
    "needs right-, left-, interval-censored, or counting-process data, not \"mright\""
  )
})

# -- fits that say the same thing in different ways ------------------------------------------------

test_that("open intervals match right and left censoring", {
  lung <- survival::lung
  dead <- lung$status == 2
  lung$upper <- ifelse(dead, lung$time, Inf)
  lung$event <- as.integer(dead)
  for (dist in c("weibull", "lognormal")) {
    right <- aft(Surv(time, status) ~ age + sex, data = lung, dist = dist)
    as_interval2 <- aft(Surv(time, upper, type = "interval2") ~ age + sex, data = lung, dist = dist)
    expect_same_fit(right, as_interval2)

    left <- aft(Surv(time, event, type = "left") ~ age + sex, data = lung, dist = dist)
    # A missing lower bound and a lower bound of 0 both leave the interval open below.
    for (bound in c(NA, 0)) {
      lung$lower <- ifelse(dead, lung$time, bound)
      open_below <- aft(Surv(lower, time, type = "interval2") ~ age + sex, data = lung, dist = dist)
      expect_same_fit(left, open_below)
    }
  }
})

test_that("an interval of zero width is an exact time", {
  skip_if_no_shared_cases()
  data <- censored_data()
  exact <- data$code == 1
  data$point_time2 <- ifelse(exact, data$time1, data$time2)
  data$point_code <- ifelse(exact, 3, data$code)
  as_points <- aft(
    Surv(time1, point_time2, point_code, type = "interval") ~ age + sex, data = data
  )
  expect_same_fit(censored_aft("interval", "weibull", data), as_points)
})

test_that("interval2 bounds give the same fit as the interval codes", {
  skip_if_no_shared_cases()
  data <- censored_data()
  data$upper <- ifelse(data$code == 0, NA, ifelse(data$code == 3, data$time2, data$time1))
  data$lower <- ifelse(data$code == 2, NA, data$time1)
  fit <- aft(Surv(lower, upper, type = "interval2") ~ age + sex, data = data)
  expect_same_fit(censored_aft("interval", "weibull", data), fit)
  expect_identical(fit$n_dropped, 0L)
  expect_identical(fit$n_event, sum(data$code != 0))
})

test_that("parametric() is the intercept-only aft()", {
  skip_if_no_shared_cases()
  data <- censored_data()
  for (dist in SURVREG_DISTS) {
    fit <- parametric(Surv(time1, time2, code, type = "interval") ~ 1, data = data, dist = dist)
    one <- aft(Surv(time1, time2, code, type = "interval") ~ 1, data = data, dist = dist)
    expect_equal(unname(fit$fits[[1L]]$coefficients), unname(coef(one)), tolerance = 1e-10)
    expect_equal(as.numeric(logLik(fit)), one$loglik[2], tolerance = 1e-12)
    expect_identical(fit$n_event, one$n_event)
  }
  table <- compare_distributions(
    Surv(time1, time2, code, type = "interval") ~ 1, data = data
  )
  expect_setequal(table$dist, SURVREG_DISTS)
})

# -- residuals -------------------------------------------------------------------------------------

test_that("Cox-Snell and martingale residuals need right censoring", {
  skip_if_no_shared_cases()
  data <- censored_data()
  for (kind in KINDS) {
    fit <- censored_aft(kind, "weibull", data)
    for (type in c("cox_snell", "martingale")) {
      expect_error(residuals(fit, type = type), "need right-censored data")
    }
  }
})

test_that("an interval's saturated fit is its best location", {
  skip_if_no_shared_cases()
  data <- censored_data()
  for (dist in c("weibull", "exponential", "lognormal", "loglogistic", "gengamma")) {
    fit <- censored_aft("interval", dist, data)
    family <- aft_fit_family(fit)
    y1 <- log(fit$time)
    y2 <- log(fit$time2)
    saturated <- aft_saturated(fit, y1, y2, family)
    sigma <- fit$scale
    for (i in utils::head(which(fit$code == 3), 12L)) {
      found <- stats::optimize(
        function(eta) aft_log_between(family, (y1[i] - eta) / sigma, (y2[i] - eta) / sigma),
        c(y1[i] - 5 * sigma, y2[i] + 5 * sigma),
        maximum = TRUE,
        tol = 1e-10
      )
      expect_equal(saturated$best[i], found$objective, tolerance = 1e-9, label = dist)
      expect_equal(saturated$center[i], found$maximum, tolerance = 1e-5, label = dist)
    }
  }
})

test_that("the score residuals sum to zero at the estimates", {
  skip_if_no_shared_cases()
  data <- censored_data()
  for (dist in c("weibull", "exponential", "lognormal", "loglogistic", "gengamma")) {
    for (kind in KINDS) {
      fit <- censored_aft(kind, dist, data)
      score <- residuals(fit, type = "score")
      expect_identical(dim(score), c(fit$n, nrow(vcov(fit))))
      expect_equal(unname(colSums(score)), rep(0, ncol(score)), tolerance = 1e-5)
      expect_equal(residuals(fit, type = "dfbeta"), score %*% vcov(fit))
    }
  }
})

test_that("the deviance residual is signed by the better location", {
  skip_if_no_shared_cases()
  fit <- censored_aft("interval", "weibull")
  deviance <- residuals(fit, type = "deviance")
  response <- residuals(fit, type = "response")
  expect_true(all(is.finite(deviance)))
  # An exact or interval-censored row's residual is positive when its saturated time is above its
  # fitted one. A right-censored row's is always positive, and a left-censored row's negative.
  checked <- abs(deviance) > 1e-6 & fit$code %in% c(1, 3)
  expect_identical(sign(deviance[checked]), sign(response[checked]))
  expect_true(all(deviance[fit$code == 0] >= 0))
  expect_true(all(deviance[fit$code == 2] <= 0))
})

test_that("a threshold can be fit to intervals", {
  skip_if_no_shared_cases()
  data <- censored_data()
  fit <- suppressWarnings(censored_aft("interval", "weibull", data, threshold = TRUE))
  expect_true(fit$threshold >= 0 && fit$threshold < min(fit$time))
  expect_true(is.finite(fit$loglik[2]))
  dfbeta <- residuals(fit, type = "dfbeta")
  expect_identical(dim(dfbeta), c(fit$n, 5L))
  expect_true(all(is.finite(dfbeta)))
})
