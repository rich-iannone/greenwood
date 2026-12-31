# Replays the fixture of Cox fits with an offset and with exact ties (fixtures/r/cox_offset_exact),
# and checks how the two behave around predictions, residuals, and the other methods.

TOL <- 1e-9

expect_cox_fit <- function(fit, expected) {
  expect_equal(unname(coef(fit)), r_numbers(expected$coef), tolerance = TOL)
  expect_equal(unname(sqrt(diag(vcov(fit)))), r_numbers(expected$se), tolerance = TOL)
  expect_equal(fit$loglik, c(expected$loglik_null, expected$loglik), tolerance = TOL)
  expect_equal(fit$score_test$statistic, expected$score, tolerance = TOL)
  expect_equal(fit$wald_test$statistic, expected$wald, tolerance = TOL)
}

expect_cox_curves <- function(fit, newdata, expected) {
  times <- r_numbers(expected$times)
  curves <- predict(fit, newdata = newdata, type = "survival", times = times)
  for (i in seq_along(expected$surv)) {
    rows <- curves[curves$subject == i, ]
    expect_equal(rows$estimate, r_numbers(expected$surv[[i]]), tolerance = TOL)
    expect_equal(rows$std_error, r_numbers(expected$std_err[[i]]), tolerance = TOL)
  }
}

weekly_lung <- function() {
  weeks <- lung
  weeks$week <- ceiling(weeks$time / 7)
  weeks
}

test_that("an offset fit matches the fixture", {
  skip_if_no_shared_cases()
  fixture <- read_fixture("cox_offset_exact")
  expected <- fixture$offset
  fit <- cox_ph(Surv(time, status) ~ age + offset(log(meal.cal)), data = lung)
  expect_cox_fit(fit, expected)
  expect_equal(unname(fit$means), expected$means, tolerance = TOL)
  expect_equal(unname(predict(fit)), r_numbers(expected$lp), tolerance = TOL)
  expect_equal(unname(residuals(fit)), r_numbers(expected$martingale), tolerance = TOL)
  expect_equal(fit$concordance, expected$concordance, tolerance = TOL)
  expect_equal(fit$concordance_se, expected$concordance_se, tolerance = TOL)
  # The third row has no meal.cal, so no offset and no prediction.
  expect_equal(
    predict(fit, newdata = lung[1:5, ]), r_numbers(expected$newdata_lp), tolerance = TOL
  )
  expect_equal(
    predict(fit, newdata = lung[1:5, ], type = "risk"), r_numbers(expected$newdata_risk),
    tolerance = TOL
  )
  expect_cox_curves(fit, data.frame(age = c(60, 70), meal.cal = c(1000, 500)), expected$curves)

  # The offset given as an argument is the same model.
  same <- cox_ph(Surv(time, status) ~ age, data = lung, offset = log(meal.cal))
  expect_cox_fit(same, expected)
  expect_equal(
    predict(same, newdata = lung[1:5, ]), r_numbers(expected$newdata_lp), tolerance = TOL
  )

  stratified <- cox_ph(
    Surv(time, status) ~ age + sex + offset(log(meal.cal)) + strata(inst),
    data = lung, ties = "breslow"
  )
  expect_cox_fit(stratified, fixture$offset_strata)
})

test_that("exact ties match the fixture", {
  skip_if_no_shared_cases()
  fixture <- read_fixture("cox_offset_exact")
  expected <- fixture$exact
  fit <- cox_ph(Surv(time, status) ~ age + sex, data = lung, ties = "exact")
  expect_cox_fit(fit, expected)
  base <- baseline_hazard(fit)
  expect_equal(base$time, r_numbers(expected$basehaz_time))
  expect_equal(base$estimate, r_numbers(expected$basehaz_cumhaz), tolerance = TOL)
  expect_equal(unname(residuals(fit)), r_numbers(expected$martingale), tolerance = TOL)
  expect_equal(
    unname(residuals(fit, type = "deviance")), r_numbers(expected$deviance), tolerance = TOL
  )
  expect_equal(fit$concordance, expected$concordance, tolerance = TOL)
  expect_equal(fit$concordance_se, expected$concordance_se, tolerance = TOL)
  for (transform in c("km", "identity")) {
    zph <- cox_zph(fit, transform = transform)
    expect_equal(
      zph$table$statistic, r_numbers(expected[[paste0("zph_", transform)]]$chisq),
      tolerance = TOL
    )
  }
  expect_cox_curves(fit, data.frame(age = c(50, 70), sex = c(1, 2)), expected$curves)

  # Follow-up in weeks has up to 8 events at a time.
  weeks <- weekly_lung()
  by_week <- cox_ph(Surv(week, status) ~ age + sex, data = weeks, ties = "exact")
  expect_cox_fit(by_week, fixture$exact_weeks)
  expect_cox_curves(by_week, data.frame(age = 60, sex = 1), fixture$exact_weeks$curves)
  expect_cox_fit(
    cox_ph(Surv(week, status) ~ age + sex + strata(ph.ecog), data = weeks, ties = "exact"),
    fixture$exact_weeks_strata
  )

  # The days split at day 200 into (start, stop] rows.
  later <- lung[lung$time > 200, ]
  split <- rbind(
    transform(
      lung,
      tstart = 0, tstop = pmin(time, 200), event = ifelse(time > 200, 1, status)
    ),
    transform(later, tstart = 200, tstop = time, event = status)
  )
  counting <- cox_ph(Surv(tstart, tstop, event) ~ age + sex, data = split, ties = "exact")
  expect_cox_fit(counting, fixture$exact_counting)
})

test_that("the offset routes give the same fit, and repeated terms count once", {
  data <- lung[!is.na(lung$meal.cal), ]
  data$low <- 0.25 * log(data$meal.cal)
  data$high <- 0.75 * log(data$meal.cal)
  one <- cox_ph(Surv(time, status) ~ age + offset(log(meal.cal)), data = data)
  two <- cox_ph(Surv(time, status) ~ age + offset(low) + offset(high), data = data)
  expect_equal(coef(two), coef(one), tolerance = 1e-12)
  repeated <- cox_ph(Surv(time, status) ~ age + offset(low) + offset(low), data = data)
  once <- cox_ph(Surv(time, status) ~ age + offset(low), data = data)
  expect_equal(coef(repeated), coef(once), tolerance = 1e-12)
  expect_output(print(two), "Offset: low \\+ high")
  expect_output(print(one), "Offset: log\\(meal.cal\\)")
})

test_that("an offset with its coefficient fixed at the estimate leaves the others in place", {
  free <- cox_ph(Surv(time, status) ~ age + sex, data = lung)
  data <- lung
  data$fixed <- coef(free)[["sex"]] * data$sex
  fixed <- cox_ph(Surv(time, status) ~ age + offset(fixed), data = data)
  expect_equal(unname(coef(fixed)), unname(coef(free)[1L]), tolerance = 1e-7)
  expect_equal(fixed$loglik[2L], free$loglik[2L], tolerance = 1e-12)
})

test_that("the survival curves shift with the offset", {
  fit <- cox_ph(Surv(time, status) ~ age + offset(log(meal.cal)), data = lung)
  low <- predict(fit, newdata = data.frame(age = 60, meal.cal = 500), type = "survival",
    times = c(100, 300))
  high <- predict(fit, newdata = data.frame(age = 60, meal.cal = 1000), type = "survival",
    times = c(100, 300))
  # Doubling meal.cal doubles the cumulative hazard.
  expect_equal(log(high$estimate), 2 * log(low$estimate), tolerance = 1e-12)
  path <- data.frame(tstart = c(0, 200), tstop = c(200, 400), age = 60, meal.cal = c(500, 1000))
  trajectory <- predict(fit, trajectory = path, times = c(100, 300))
  expect_equal(trajectory$estimate[1L], low$estimate[1L], tolerance = 1e-12)
})

test_that("offsets are checked", {
  expect_error(
    cox_ph(Surv(time, status) ~ age + offset(sex), data = lung, offset = sex),
    "not both"
  )
  data <- lung
  data$bad <- 0
  data$bad[1L] <- Inf
  expect_error(cox_ph(Surv(time, status) ~ age + offset(bad), data = data), "finite")
  expect_error(
    cox_ph(Surv(time, status) ~ age + offset(sex) + frailty(inst), data = lung, ties = "breslow"),
    "frailty"
  )
  values <- cox_ph(Surv(time, status) ~ age, data = lung, offset = rep(0.1, nrow(lung)))
  expect_equal(unname(predict(values)), unname(predict(cox_ph(Surv(time, status) ~ age,
    data = lung))) + 0.1, tolerance = 1e-12)
  expect_error(predict(values, newdata = lung[1:3, ]), "given as values")
  fit <- cox_ph(Surv(time, status) ~ age + offset(log(meal.cal)), data = lung)
  expect_identical(fit$n, sum(!is.na(lung$meal.cal)))
})

test_that("an offset reaches anova(), adjusted_survival(), and smooth_hr()", {
  data <- lung[!is.na(lung$meal.cal), ]
  full <- cox_ph(Surv(time, status) ~ age + sex + offset(log(meal.cal)), data = data)
  small_fit <- cox_ph(Surv(time, status) ~ age + offset(log(meal.cal)), data = data)
  sequential <- anova(full)
  nested <- anova(small_fit, full)
  expect_equal(sequential$loglik[-1L], nested$loglik, tolerance = 1e-9)
  plain <- cox_ph(Surv(time, status) ~ age + sex, data = data)
  expect_error(anova(plain, full), "different offsets")

  # The adjusted curve is the average of the rows' predicted curves with sex set.
  curves <- adjusted_survival(full, variable = "sex", data = data, times = 200)
  for (value in 1:2) {
    set <- data
    set$sex <- value
    rows <- predict(full, newdata = set, type = "survival", times = 200)
    expect_equal(curves$estimate[value], mean(rows$estimate), tolerance = 1e-12)
  }
  smooth <- smooth_hr(full, term = "age", df = 3)
  expect_true(all(is.finite(smooth$hr)))
})

test_that("exact ties without ties are Breslow's", {
  data <- small_cox
  data$time <- data$time + seq_len(nrow(data)) / 100
  exact <- cox_ph(Surv(time, status) ~ age + sex, data = data, ties = "exact")
  breslow <- cox_ph(Surv(time, status) ~ age + sex, data = data, ties = "breslow")
  expect_equal(coef(exact), coef(breslow), tolerance = 1e-12)
  expect_equal(exact$loglik, breslow$loglik, tolerance = 1e-12)
  expect_output(print(exact), "Exact ties")
})

test_that("a small exact likelihood matches the enumeration of the risk sets", {
  data <- data.frame(
    time = c(1, 2, 2, 2, 3, 4, 5),
    status = c(1, 1, 1, 1, 0, 1, 1),
    x = c(0.5, -1, 0.3, 1.2, 0.1, -0.4, 0.8)
  )
  beta <- 0.7
  r <- exp(beta * data$x)
  # The three events at time 2 among the six rows at risk then.
  sets <- utils::combn(2:7, 3)
  tied <- sum(log(r[2:4])) - log(sum(apply(sets, 2L, function(rows) prod(r[rows]))))
  loglik <- log(r[1] / sum(r)) + tied + log(r[6] / sum(r[6:7])) + log(r[7] / r[7])
  fit <- cox_ph(Surv(time, status) ~ x, data = data, ties = "exact", tol = 1e-12)
  setup <- fit$setup
  terms <- cox_terms(beta, setup)
  expect_equal(terms$loglik, loglik, tolerance = 1e-12)
  # The score is the derivative of the log likelihood.
  h <- 1e-6
  numeric_score <- (cox_terms(beta + h, setup)$loglik - cox_terms(beta - h, setup)$loglik) / (2 * h)
  expect_equal(unname(terms$score), unname(numeric_score), tolerance = 1e-7)
  numeric_info <- -(cox_terms(beta + h, setup)$score - cox_terms(beta - h, setup)$score) / (2 * h)
  expect_equal(drop(terms$info), unname(numeric_info), tolerance = 1e-6)
})

test_that("exact ties are restricted to what the exact likelihood supports", {
  data <- weekly_lung()
  data$w <- 2
  expect_error(
    cox_ph(Surv(week, status) ~ age, data = data, weights = w, ties = "exact"),
    "case weights"
  )
  expect_error(
    cox_ph(Surv(week, status) ~ age, data = data, robust = TRUE, ties = "exact"),
    "robust"
  )
  expect_error(
    cox_ph(Surv(week, status) ~ age + cluster(inst), data = data, ties = "exact"),
    "robust or cluster"
  )
  fit <- cox_ph(Surv(week, status) ~ age + sex, data = data, ties = "exact")
  for (type in c("score", "schoenfeld", "scaledsch", "dfbeta", "dfbetas", "leverage")) {
    expect_error(residuals(fit, type = type), "aren't available")
  }
  expect_error(adjusted_survival(fit, variable = "sex", data = data), "score residuals")
  expect_error(
    cox_ph(Surv(week, status) ~ age + frailty(inst), data = data, ties = "exact"),
    "breslow"
  )
})
