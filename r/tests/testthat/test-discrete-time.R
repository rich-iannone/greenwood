# Replays fixtures/r/discrete_time_lung.json, which holds binomial glm() fits on the person-period
# lung data (the times grouped into quarters), and checks discrete_time() against the
# Kaplan-Meier estimate and the crude hazards of a model with no covariates.

TOL <- 1e-9

quarters <- function(quarter_days = 91.3125, last = 8) {
  d <- lung
  quarter <- ceiling(d$time / quarter_days)
  d$quarter <- pmin(quarter, last)
  d$dead <- as.numeric(d$status == 2 & quarter <= last)
  d$w <- 1 + seq_len(nrow(d)) %% 3
  d$entry <- pmin(ifelse(d$age > 65, 1, 0), d$quarter - 1)
  d
}

test_that("the fits match glm() on the person-period data", {
  skip_if_no_shared_cases()
  fixture <- read_fixture("discrete_time_lung")
  d <- quarters(fixture$quarter_days, fixture$last_quarter)
  newdata <- do.call(rbind, lapply(fixture$newdata, as.data.frame))
  for (case in fixture$cases) {
    covariates <- unlist(case$covariates)
    response <- if (case$delayed) "Surv(entry, quarter, dead)" else "Surv(quarter, dead)"
    formula <- stats::as.formula(paste(response, "~", paste(covariates, collapse = " + ")))
    fit <- if (case$weighted) {
      discrete_time(formula, data = d, weights = w, link = case$link, tol = 1e-12, max_iter = 200)
    } else {
      discrete_time(formula, data = d, link = case$link, tol = 1e-12, max_iter = 200)
    }
    label <- case$name
    expect_identical(fit$n, as.integer(case$n), label = label)
    expect_identical(fit$n_rows, as.integer(case$n_rows), label = label)
    expect_equal(unname(coef(fit)), r_numbers(case$coef), tolerance = TOL, label = label)
    expect_equal(unname(sqrt(diag(vcov(fit)))), r_numbers(case$std_error),
      tolerance = TOL, label = label
    )
    baseline <- baseline_hazard(fit)
    expect_equal(baseline$intercept, r_numbers(case$intercept), tolerance = TOL, label = label)
    expect_equal(baseline$std_error, r_numbers(case$intercept_se), tolerance = TOL, label = label)
    expect_equal(fit$loglik, case$loglik, tolerance = TOL, label = label)
    expect_equal(fit$loglik_null, case$loglik_null, tolerance = TOL, label = label)
    for (type in c("hazard", "survival")) {
      pred <- predict(fit, newdata = newdata[covariates], type = type)
      expected <- case[[type]]
      for (column in c("estimate", "std_error", "conf_low", "conf_high")) {
        expect_equal(pred[[column]], r_numbers(expected[[column]]),
          tolerance = TOL, label = paste(label, type, column)
        )
      }
    }
  }
})

test_that("a model with no covariates is the Kaplan-Meier estimate", {
  d <- quarters()
  for (link in c("logit", "cloglog")) {
    fit <- discrete_time(Surv(quarter, dead) ~ 1, data = d, link = link)
    km <- kaplan_meier(Surv(quarter, dead) ~ 1, data = d)
    survival <- predict(fit, newdata = d[1, ])
    expect_equal(survival$estimate, as.data.frame(km)$estimate, tolerance = 1e-8)
    expect_length(coef(fit), 0L)
    expect_true(is.na(fit$lr_test$p_value))
  }
})

test_that("a model with no covariates has the weighted crude hazards", {
  d <- quarters()
  expected <- vapply(1:8, function(j) {
    sum(d$w * (d$quarter == j & d$dead == 1)) / sum(d$w * (d$entry < j & d$quarter >= j))
  }, numeric(1))
  for (link in c("logit", "cloglog")) {
    fit <- discrete_time(Surv(entry, quarter, dead) ~ 1, data = d, weights = w, link = link)
    expect_equal(baseline_hazard(fit)$hazard, expected, tolerance = 1e-8)
  }
})

test_that("the complementary log-log link recovers a grouped hazard ratio", {
  set.seed(7)
  n <- 6000
  x <- stats::rbinom(n, 1, 0.5)
  # Weibull proportional hazards in continuous time, seen only in whole periods.
  t <- (-log(stats::runif(n)) / (0.05 * exp(0.7 * x)))^(1 / 1.5)
  d <- data.frame(period = pmin(ceiling(t), 10), event = as.numeric(ceiling(t) <= 10), x = x)
  cloglog <- discrete_time(Surv(period, event) ~ x, data = d, link = "cloglog")
  expect_lt(abs(coef(cloglog)[[1L]] - 0.7), 3 * sqrt(vcov(cloglog)[1L, 1L]))
  logit <- discrete_time(Surv(period, event) ~ x, data = d)
  expect_lt(logit$loglik, cloglog$loglik)
})

test_that("predictions have the long layout", {
  d <- quarters()
  fit <- discrete_time(Surv(quarter, dead) ~ age + sex, data = d)
  newdata <- data.frame(age = c(55, 70), sex = c(1, 2), other = c("a", "b"))
  pred <- predict(fit, newdata = newdata, times = c(2, 4))
  expect_named(pred, c("subject", "period", "estimate", "std_error", "conf_low", "conf_high"))
  expect_identical(pred$subject, c(1L, 1L, 2L, 2L))
  expect_identical(pred$period, c(2L, 4L, 2L, 4L))
  hazard <- predict(fit, newdata = newdata, type = "hazard")
  expect_identical(nrow(hazard), 16L)
  survival <- predict(fit, newdata = newdata)
  first <- hazard$subject == 1L
  expect_equal(survival$estimate[first], cumprod(1 - hazard$estimate[first]), tolerance = 1e-12)
  lp <- predict(fit, newdata = newdata, type = "lp")
  expect_equal(unname(lp), drop(cbind(c(55, 70), c(1, 2)) %*% coef(fit)))
  expect_length(predict(fit, type = "lp"), fit$n)
})

test_that("the baseline hazard, tidiers, and information criteria", {
  d <- quarters()
  fit <- discrete_time(Surv(quarter, dead) ~ age + sex + ph.ecog, data = d, link = "cloglog")
  expect_identical(c(fit$n, fit$n_dropped), c(227L, 1L))
  expect_named(
    baseline_hazard(fit),
    c("period", "intercept", "std_error", "hazard", "conf_low", "conf_high")
  )
  expect_identical(baseline_hazard(fit)$period, 1:8)
  expect_identical(tidy(fit), as.data.frame(fit))
  expect_identical(tidy(fit)$term, c("age", "sex", "ph.ecog"))
  glanced <- glance(fit)
  expect_named(glanced, c(
    "link", "n_periods", "n", "nevent", "loglik", "aic", "bic", "df", "lr_statistic"
  ))
  expect_identical(glanced$link, "cloglog")
  expect_equal(glanced$aic, -2 * fit$loglik + 22)
  expect_equal(glanced$bic, -2 * fit$loglik + log(227) * 11)
  expect_equal(AIC(fit), glanced$aic)
  expect_identical(nobs(fit), 227L)
})

test_that("printing names the link's ratio", {
  d <- quarters()
  logit <- discrete_time(Surv(quarter, dead) ~ age + ph.ecog, data = d)
  out <- capture.output(print(logit))
  expect_match(out[1L], "^<discrete_time> Surv\\(quarter, dead\\) ~ age \\+ ph.ecog")
  expect_true(any(grepl("odds_ratio", out)))
  expect_true(any(grepl("Likelihood ratio test", out)))
  expect_true(any(grepl("1 row was dropped", out)))
  cloglog <- discrete_time(Surv(quarter, dead) ~ age, data = d, link = "cloglog")
  expect_true(any(grepl("hazard_ratio", capture.output(print(cloglog)))))
  null <- discrete_time(Surv(quarter, dead) ~ 1, data = d)
  expect_false(any(grepl("Likelihood ratio test", capture.output(print(null)))))
})

test_that("degenerate periods warn", {
  d <- data.frame(time = c(1, 2, 2, 3, 3, 3), status = c(1, 0, 0, 1, 1, 0))
  expect_warning(
    fit <- discrete_time(Surv(time, status) ~ 1, data = d),
    "Period 2 has no events"
  )
  expect_lt(baseline_hazard(fit)$hazard[2L], 1e-6)
  d <- data.frame(time = c(1, 1, 2, 2, 3), status = c(1, 0, 1, 0, 1))
  expect_warning(
    discrete_time(Surv(time, status) ~ 1, data = d),
    "Everyone at risk in period 3"
  )
})

test_that("bad input is rejected", {
  expect_error(
    discrete_time(Surv(time, status) ~ 1, data = data.frame(time = c(1.5, 2, 3), status = 1)),
    "whole periods of 1 or more"
  )
  expect_error(
    discrete_time(Surv(time, status) ~ 1, data = data.frame(time = c(0, 2, 3), status = 1)),
    "whole periods of 1 or more"
  )
  delayed <- data.frame(start = c(0.5, 1, 1), stop = c(2, 3, 2), status = c(1, 1, 0))
  expect_error(discrete_time(Surv(start, stop, status) ~ 1, data = delayed), "entry times")
  late <- data.frame(start = c(2, 2, 3), stop = c(3, 4, 4), status = c(1, 1, 0))
  expect_error(
    discrete_time(Surv(start, stop, status) ~ 1, data = late),
    "No one is at risk in period 1"
  )
  expect_error(
    discrete_time(Surv(time, status) ~ 1, data = data.frame(time = 1:3, status = 0)),
    "at least one event"
  )
  interval <- data.frame(lo = c(1, 2), hi = c(2, 3))
  expect_error(
    discrete_time(Surv(lo, hi, type = "interval2") ~ 1, data = interval),
    "right-censored or counting-process"
  )
  d <- quarters()
  expect_error(discrete_time(Surv(quarter, dead) ~ age, data = d, link = "probit"))
  expect_error(discrete_time(Surv(quarter, dead) ~ age, data = d, conf_level = 1), "conf_level")
  expect_error(
    discrete_time(Surv(quarter, dead) ~ age + strata(sex), data = d),
    "strata"
  )
  fit <- discrete_time(Surv(quarter, dead) ~ age, data = d)
  expect_error(predict(fit, times = 9), "whole periods from 1 to 8")
  expect_error(predict(fit, times = 1.5), "whole periods from 1 to 8")
  expect_error(predict(fit, newdata = list(age = 1)), "must be a data frame")
})
