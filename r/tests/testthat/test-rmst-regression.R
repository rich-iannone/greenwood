# Replays fixtures/r/rmst_regression.json: RMST regressions by IPCW, with the censoring curves by
# arm or pooled, and by pseudo-values, with identity and log links.

TOL <- 1e-9

rmst_data <- function(expected, case) {
  d <- expected[[paste0(case, "_data")]]
  out <- data.frame(
    time = r_numbers(d$time),
    event = r_numbers(d$event),
    trt = r_numbers(d$trt),
    age = r_numbers(d$age)
  )
  if (case == "camis") {
    out$sex_male <- r_numbers(d$sex_male)
  } else {
    out$karno <- r_numbers(d$karno)
  }
  out
}

rmst_formulas <- list(
  camis = Surv(time, event) ~ trt + sex_male + age,
  veteran = Surv(time, event) ~ trt + karno + age
)

expect_rmst_match <- function(fit, want) {
  table <- as.data.frame(fit)
  expect_identical(table$term, r_strings(want$terms))
  expect_equal(unname(coef(fit)), r_numbers(want$coef), tolerance = TOL)
  expect_equal(table$std_error, r_numbers(want$std_error), tolerance = TOL)
  expect_equal(table$statistic, r_numbers(want$statistic), tolerance = TOL)
  expect_equal(table$p_value, r_numbers(want$p_value), tolerance = TOL)
  expect_equal(table$conf_low, r_numbers(want$conf_low), tolerance = TOL)
  expect_equal(table$conf_high, r_numbers(want$conf_high), tolerance = TOL)
  expect_equal(unname(vcov(fit)), matrix(r_numbers(unlist(want$vcov)), nrow(vcov(fit))),
    tolerance = TOL
  )
}

test_that("the IPCW fits match the fixture", {
  skip_if_no_shared_cases()
  expected <- read_fixture("rmst_regression")
  keys <- list(
    rmst_identity = c("identity", "rmst"),
    rmst_log = c("log", "rmst"),
    rmtl_log = c("log", "rmtl")
  )
  for (case in c("camis", "veteran")) {
    d <- rmst_data(expected, case)
    tau <- expected[[case]]$tau
    for (key in names(keys)) {
      link <- keys[[key]][1L]
      estimand <- keys[[key]][2L]
      by_arm <- rmst_regression(rmst_formulas[[case]],
        data = d, tau = tau, link = link, estimand = estimand, censoring_strata = trt
      )
      want <- expected[[case]]$ipcw[[key]]$by_arm
      expect_rmst_match(by_arm, want)
      expect_equal(by_arm$weights, r_numbers(want$weights), tolerance = TOL)
      expect_identical(by_arm$n_censoring_strata, 2L)

      pooled <- rmst_regression(rmst_formulas[[case]],
        data = d, tau = tau, link = link, estimand = estimand
      )
      want <- expected[[case]]$ipcw[[key]]$pooled
      expect_rmst_match(pooled, want)
      expect_equal(pooled$weights, r_numbers(want$weights), tolerance = TOL)
      expect_null(pooled$pseudo_values)
    }
  }
})

test_that("the pseudo-value fits match the fixture", {
  skip_if_no_shared_cases()
  expected <- read_fixture("rmst_regression")
  for (case in c("camis", "veteran")) {
    d <- rmst_data(expected, case)
    want <- expected[[case]]$pseudo
    for (key in c("rmst_identity", "rmst_log", "rmtl_identity", "rmtl_log")) {
      pieces <- strsplit(key, "_", fixed = TRUE)[[1L]]
      fit <- rmst_regression(rmst_formulas[[case]],
        data = d, tau = expected[[case]]$tau, method = "pseudo", link = pieces[2L],
        estimand = pieces[1L]
      )
      expect_rmst_match(fit, want[[key]])
      expect_equal(fit$pseudo_values, r_numbers(want$pseudo_values), tolerance = TOL)
      expect_equal(mean(fit$pseudo_values), want$rmst, tolerance = 1e-12)
      expect_null(fit$weights)
    }
  }
})

test_that("the published CAMIS values are reproduced", {
  skip_if_no_shared_cases()
  d <- rmst_data(read_fixture("rmst_regression"), "camis")
  f <- rmst_formulas$camis
  published <- list(
    list("identity", "rmst", c(380.8065, -9.8835, -54.2552, -1.3874)),
    list("log", "rmst", c(6.0191, -0.0367, -0.2085, -0.0054)),
    list("log", "rmtl", c(3.0771, 0.1222, 0.6396, 0.0151))
  )
  for (case in published) {
    fit <- rmst_regression(f,
      data = d, tau = 350, link = case[[1L]], estimand = case[[2L]], censoring_strata = trt
    )
    expect_lt(max(abs(unname(coef(fit)) - case[[3L]])), 5e-5)
  }
  fit <- rmst_regression(f, data = d, tau = 350, censoring_strata = trt)
  expect_lt(max(abs(as.data.frame(fit)$std_error - c(48.9428, 14.8654, 15.5813, 0.7904))), 5e-5)

  pseudo <- rmst_regression(f, data = d, tau = 350, method = "pseudo")
  expect_lt(max(abs(unname(coef(pseudo)) - c(374.8824, -18.4175, -48.1725, -1.2208))), 5e-5)
  expect_lt(
    max(abs(as.data.frame(pseudo)$std_error - c(47.2944, 14.2202, 14.1970, 0.7665))), 5e-5
  )
  log_pseudo <- rmst_regression(f, data = d, tau = 350, method = "pseudo", link = "log")
  expect_lt(max(abs(unname(coef(log_pseudo)) - c(5.96235, -0.07002, -0.18220, -0.00419))), 5e-6)
})

set.seed(11)
toy <- data.frame(
  time = round(stats::rexp(80, rate = 0.01), 1) + 1,
  status = stats::rbinom(80, 1, 0.75),
  arm = rep(c("A", "B"), 40),
  age = round(stats::runif(80, 40, 80))
)
toy_tau <- 150

test_that("the pseudo-values average to the Kaplan-Meier RMST", {
  fit <- rmst_regression(Surv(time, status) ~ 1, data = toy, tau = toy_tau, method = "pseudo")
  km <- rmst(kaplan_meier(Surv(time, status) ~ 1, data = toy), tau = toy_tau)
  expect_equal(unname(coef(fit)), km$estimate, tolerance = 1e-10)
  expect_identical(names(coef(fit)), "(Intercept)")
})

test_that("without censoring the fit is least squares", {
  complete <- toy
  complete$status <- 1
  ls <- stats::lm(pmin(time, toy_tau) ~ arm + age, data = complete)
  for (method in c("ipcw", "pseudo")) {
    fit <- rmst_regression(Surv(time, status) ~ arm + age,
      data = complete, tau = toy_tau, method = method
    )
    expect_equal(unname(coef(fit)), unname(coef(ls)), tolerance = 1e-10)
  }
  fit <- rmst_regression(Surv(time, status) ~ arm, data = complete, tau = toy_tau,
    method = "pseudo"
  )
  expect_equal(fit$pseudo_values, pmin(complete$time, toy_tau), tolerance = 1e-10)
})

test_that("the RMTL with the identity link mirrors the RMST", {
  for (method in c("ipcw", "pseudo")) {
    rmst_fit <- rmst_regression(Surv(time, status) ~ arm + age,
      data = toy, tau = toy_tau, method = method
    )
    rmtl_fit <- rmst_regression(Surv(time, status) ~ arm + age,
      data = toy, tau = toy_tau, method = method, estimand = "rmtl"
    )
    expect_equal(coef(rmtl_fit)[-1L], -coef(rmst_fit)[-1L], tolerance = 1e-10)
    expect_equal(coef(rmtl_fit)[[1L]], toy_tau - coef(rmst_fit)[[1L]], tolerance = 1e-12)
    expect_equal(vcov(rmtl_fit), vcov(rmst_fit), tolerance = 1e-10)
  }
})

test_that("predict, tidy, glance, and print", {
  fit <- rmst_regression(Surv(time, status) ~ arm + age,
    data = toy, tau = toy_tau, link = "log", censoring_strata = arm
  )
  new <- data.frame(arm = c("A", "B"), age = c(60, 60))
  lp <- predict(fit, newdata = new, type = "lp")
  expect_equal(lp, unname(coef(fit)[[1L]] + coef(fit)[[2L]] * c(0, 1) + coef(fit)[[3L]] * 60))
  expect_equal(predict(fit, newdata = new), exp(lp))
  expect_length(predict(fit), nrow(toy))
  identity <- rmst_regression(Surv(time, status) ~ arm, data = toy, tau = toy_tau)
  expect_equal(predict(identity, newdata = new), predict(identity, newdata = new, type = "lp"))

  expect_identical(tidy(fit), as.data.frame(fit))
  ratios <- tidy(fit, exponentiate = TRUE)
  expect_equal(ratios$estimate, unname(exp(coef(fit))))
  expect_equal(ratios$std_error, as.data.frame(fit)$std_error)
  expect_error(as.data.frame(identity, exponentiate = TRUE), "log-link")
  narrow <- as.data.frame(identity, conf_level = 0.9)
  expect_equal(narrow$conf_high - narrow$estimate, stats::qnorm(0.95) * narrow$std_error)

  g <- glance(fit)
  expect_named(g, c("method", "link", "estimand", "tau", "n", "n_event"))
  expect_identical(g$n, 80L)
  expect_identical(g$n_event, as.integer(sum(toy$status)))
  expect_identical(nobs(fit), 80L)

  expect_output(print(fit), "RMST at tau = 150, IPCW, log link")
  expect_output(print(fit), "each of 2 strata")
  pseudo <- rmst_regression(Surv(time, status) ~ arm,
    data = toy, tau = toy_tau, method = "pseudo", estimand = "rmtl"
  )
  expect_output(print(pseudo), "RMTL at tau = 150, pseudo-values, identity link")
})

test_that("missing rows are dropped", {
  holes <- toy
  holes$age[c(3, 40)] <- NA
  fit <- rmst_regression(Surv(time, status) ~ arm + age, data = holes, tau = toy_tau)
  expect_identical(fit$n, 78L)
  expect_identical(fit$n_dropped, 2L)
  expect_equal(
    coef(fit),
    coef(rmst_regression(Surv(time, status) ~ arm + age, data = holes[-c(3, 40), ], tau = toy_tau))
  )
  expect_output(print(fit), "2 rows were dropped")
})

test_that("the arguments are checked", {
  f <- Surv(time, status) ~ arm
  expect_error(rmst_regression(f, data = toy), "needs `tau`")
  expect_error(rmst_regression(f, data = toy, tau = 0), "`tau`")
  expect_error(rmst_regression(f, data = toy, tau = 1e5), "no later than the largest time")
  expect_error(
    rmst_regression(f, data = toy, tau = toy_tau, method = "pseudo", censoring_strata = arm),
    "only used with"
  )
  expect_error(rmst_regression(f, data = toy, tau = toy_tau, link = "logit"))
  expect_error(rmst_regression(f, data = toy, tau = toy_tau, conf_level = 2))
  expect_error(
    rmst_regression(Surv(time, time + 1, status) ~ arm, data = toy, tau = toy_tau),
    "right-censored"
  )
  expect_error(predict(rmst_regression(f, data = toy, tau = toy_tau), type = "survival"))
})
