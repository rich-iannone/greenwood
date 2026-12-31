# AFT and parametric fits to counting-process responses, where rows enter follow-up late (left
# truncation). Replays the fixture in fixtures/r/aft_delayed_entry.json from
# scripts/generate_aft_delayed_entry_fixture.R, and checks the ways of writing the same follow-up
# and the residuals.
#
# The response is built from lung: four rows in five enter at floor(time * (row %% 5) / 10). The
# fixture's estimates come from Newton-Raphson on numerical derivatives, so they agree to about
# 1e-7 and the standard errors to about 1e-6. The log-likelihoods agree to full precision.

TOL <- 1e-9
DISTS <- c("weibull", "exponential", "lognormal", "loglogistic", "gengamma")

late_data <- function() {
  d <- read_fixture("aft_delayed_entry")
  data.frame(
    age = r_numbers(d$age),
    sex = r_numbers(d$sex),
    entry = r_numbers(d$entry),
    time = r_numbers(d$time),
    event = r_numbers(d$event),
    w = r_numbers(d$weights)
  )
}

# Each subject's follow-up split into (0, s] and (s, t] rows at half its time.
split_data <- function(data) {
  cut <- floor(data$time / 2)
  id <- seq_len(nrow(data))
  first <- data.frame(id = id, start = 0, stop = cut, status = 0, age = data$age, sex = data$sex)
  second <- data.frame(
    id = id, start = cut, stop = data$time, status = data$event, age = data$age, sex = data$sex
  )
  rows <- rbind(first[first$stop > 0, ], second)
  rows[order(rows$id, rows$start), ]
}

late_aft <- function(dist, data = late_data(), ...) {
  aft(Surv(entry, time, event) ~ age + sex, data = data, dist = dist, ...)
}

expect_fit_matches <- function(fit, expected, label) {
  table <- as.data.frame(fit)
  expect_identical(table$term, r_strings(expected$terms), label = label)
  expect_identical(fit$n, as.integer(expected$n), label = label)
  expect_identical(fit$n_event, expected$n_event, label = label)
  expect_equal(table$estimate, r_numbers(expected$coef), tolerance = 1e-7, label = label)
  expect_equal(table$std_error, r_numbers(expected$coef_se), tolerance = 1e-6, label = label)
  expect_equal(fit$scale, expected$scale, tolerance = 1e-7, label = label)
  expect_equal(unname(vcov(fit)), fixture_matrix(expected$vcov), tolerance = 1e-6, label = label)
  expect_equal(fit$loglik[2], expected$loglik, tolerance = TOL, label = label)
  if (fit$dist != "exponential") {
    expect_equal(sqrt(vcov(fit)["log(scale)", "log(scale)"]), expected$log_scale_se,
      tolerance = 1e-6, label = label
    )
  }
}

# -- the fixture -----------------------------------------------------------------------------------

test_that("the fits match the fixture", {
  skip_if_no_shared_cases()
  fixture <- read_fixture("aft_delayed_entry")
  data <- late_data()
  for (dist in DISTS) {
    expected <- fixture[[dist]]
    fit <- late_aft(dist, data)
    expect_fit_matches(fit, expected, dist)
    if (dist == "gengamma") {
      expect_equal(fit$Q, expected$Q, tolerance = 1e-7)
      expect_equal(sqrt(vcov(fit)["Q", "Q"]), expected$Q_se, tolerance = 1e-6)
    } else {
      expect_equal(fit$loglik[1], expected$null_loglik, tolerance = TOL, label = dist)
    }
  }
})

test_that("a weighted fit matches the fixture", {
  skip_if_no_shared_cases()
  expected <- read_fixture("aft_delayed_entry")$weighted_weibull
  fit <- aft(Surv(entry, time, event) ~ age + sex, data = late_data(), weights = w)
  expect_fit_matches(fit, expected, "weighted")
  score <- residuals(fit, type = "score")
  expect_equal(unname(score), fixture_matrix(expected$score), tolerance = 1e-6)
})

test_that("the residuals match the fixture", {
  skip_if_no_shared_cases()
  fixture <- read_fixture("aft_delayed_entry")
  data <- late_data()
  for (dist in DISTS) {
    expected <- fixture[[dist]]
    fit <- late_aft(dist, data)
    for (type in c("cox_snell", "martingale")) {
      expect_equal(residuals(fit, type = type), r_numbers(expected[[type]]), tolerance = 1e-7,
        label = paste(dist, type)
      )
    }
    for (type in c("score", "dfbeta")) {
      expect_equal(unname(residuals(fit, type = type)), fixture_matrix(expected[[type]]),
        tolerance = 1e-6, label = paste(dist, type)
      )
    }
  }
})

test_that("parametric() matches the fixture", {
  skip_if_no_shared_cases()
  fixture <- read_fixture("aft_delayed_entry")
  data <- late_data()
  for (dist in DISTS[DISTS != "gengamma"]) {
    expected <- fixture[[dist]]$intercept_only
    fit <- parametric(Surv(entry, time, event) ~ 1, data = data, dist = dist)
    one <- fit$fits[[1L]]
    expect_equal(unname(one$coefficients), expected$coef, tolerance = 1e-7, label = dist)
    expect_equal(sqrt(one$var[1, 1]), expected$coef_se, tolerance = 1e-6, label = dist)
    expect_equal(as.numeric(logLik(fit)), expected$loglik, tolerance = TOL, label = dist)
    if (dist != "exponential") {
      expect_equal(one$scale, expected$scale, tolerance = 1e-7, label = dist)
      expect_equal(sqrt(one$var[2, 2]), expected$log_scale_se, tolerance = 1e-6, label = dist)
    }
  }
})

test_that("test_distributions() refits with the entry times", {
  skip_if_no_shared_cases()
  fixture <- read_fixture("aft_delayed_entry")
  table <- test_distributions(late_aft("gengamma"))
  for (i in seq_len(nrow(table))) {
    expect_equal(table$loglik[i], fixture[[table$dist[i]]]$loglik, tolerance = TOL,
      label = table$dist[i]
    )
  }
})

# -- the ways of writing the same follow-up --------------------------------------------------------

test_that("a split follow-up gives the same fit", {
  skip_if_no_shared_cases()
  data <- late_data()
  data$entry <- 0
  rows <- split_data(data)
  for (dist in DISTS) {
    one <- aft(Surv(time, event) ~ age + sex, data = data, dist = dist)
    two <- aft(Surv(start, stop, status) ~ age + sex, data = rows, dist = dist)
    expect_equal(coef(two), coef(one), tolerance = 1e-8, label = dist)
    expect_equal(vcov(two), vcov(one), tolerance = 1e-6, label = dist)
    expect_equal(two$loglik, one$loglik, tolerance = 1e-12, label = dist)
    expect_identical(two$n_event, one$n_event)
    if (dist != "gengamma") {
      # A subject's martingale residual is the sum over its rows.
      by_subject <- as.vector(tapply(residuals(two, type = "martingale"), rows$id, sum))
      expect_equal(by_subject, residuals(one, type = "martingale"), tolerance = 1e-8, label = dist)
    }
  }
})

test_that("an entry time of 0 gives the plain fit", {
  skip_if_no_shared_cases()
  data <- late_data()
  data$start <- 0
  for (dist in c("weibull", "lognormal")) {
    plain <- aft(Surv(time, event) ~ age + sex, data = data, dist = dist)
    counting <- aft(Surv(start, time, event) ~ age + sex, data = data, dist = dist)
    expect_identical(coef(counting), coef(plain))
    expect_identical(counting$loglik, plain$loglik)
  }
})

test_that("late entry raises the likelihood and moves the estimates", {
  skip_if_no_shared_cases()
  data <- late_data()
  plain <- aft(Surv(time, event) ~ age + sex, data = data)
  counting <- late_aft("weibull", data)
  expect_gt(counting$loglik[2], plain$loglik[2])
  expect_false(isTRUE(all.equal(coef(counting), coef(plain))))
})

# -- residuals -------------------------------------------------------------------------------------

test_that("the score residuals sum to zero at the maximum", {
  skip_if_no_shared_cases()
  data <- late_data()
  for (dist in DISTS) {
    score <- residuals(late_aft(dist, data), type = "score")
    expect_lt(max(abs(colSums(score))), 1e-5, label = dist)
  }
})

test_that("the Cox-Snell residual is the cumulative hazard since entry", {
  skip_if_no_shared_cases()
  data <- late_data()
  fit <- late_aft("weibull", data)
  scale <- exp(drop(cbind(1, data$age, data$sex) %*% coef(fit)))
  shape <- 1 / fit$scale
  expected <- (data$time / scale)^shape - (data$entry / scale)^shape
  expect_equal(residuals(fit, type = "cox_snell"), expected, tolerance = 1e-10)
  expect_equal(residuals(fit, type = "martingale"), data$event - expected, tolerance = 1e-10)
})

test_that("deviance residuals aren't available with delayed entry", {
  skip_if_no_shared_cases()
  data <- late_data()
  fit <- late_aft("weibull", data)
  expect_error(residuals(fit, type = "deviance"), "delayed entry")
  expect_length(residuals(fit, type = "response"), nrow(data))
  data$start <- 0
  zero <- aft(Surv(start, time, event) ~ age + sex, data = data)
  expect_true(all(is.finite(residuals(zero, type = "deviance"))))
})
