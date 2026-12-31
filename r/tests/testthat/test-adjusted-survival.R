# adjusted_survival() for Cox models: the curves and standard errors of the cox_adjusted_survival
# fixture. The untied case's reference is an independent implementation of the same influence
# function, so it's held to TOL. The others are numerical derivatives of the estimate with respect
# to each row's case weight, accurate to about 1e-9 relative, so their standard errors get SE_TOL.

TOL <- 1e-9
SE_TOL <- 1e-8

adjusted_lung <- function() {
  lung[stats::complete.cases(lung[c("time", "status", "age", "sex", "ph.ecog")]), ]
}

fixture_matrix <- function(rows) {
  do.call(rbind, lapply(rows, r_numbers))
}

test_that("adjusted_survival() matches the fixture", {
  skip_if_no_shared_cases()
  expected <- read_fixture("cox_adjusted_survival")
  l <- adjusted_lung()
  l$w <- r_numbers(expected$weights)
  u <- l
  u$time <- r_numbers(expected$untied$time)
  main <- Surv(time, status) ~ sex + age + ph.ecog
  stratified <- Surv(time, status) ~ age + ph.ecog + strata(sex)
  times <- c(180, 365, 730)
  curves <- list(
    untied = adjusted_survival(cox_ph(main, data = u), variable = "sex", data = u, times = times),
    efron = adjusted_survival(cox_ph(main, data = l), variable = "sex", data = l, times = times),
    breslow = adjusted_survival(
      cox_ph(main, data = l, ties = "breslow"),
      variable = "sex", data = l, times = times
    ),
    weighted = adjusted_survival(
      cox_ph(main, data = l, weights = w),
      variable = "sex", data = l, times = times
    ),
    strata = adjusted_survival(
      cox_ph(stratified, data = l),
      variable = "ph.ecog", data = l, values = c(0, 1, 2), times = times
    ),
    strata_variable = adjusted_survival(
      cox_ph(stratified, data = l),
      variable = "sex", data = l, times = times
    ),
    external = adjusted_survival(
      cox_ph(main, data = l),
      variable = "sex", data = l[l$age >= 70, ], times = times
    ),
    counting = adjusted_survival(
      cox_ph(Surv(start, stop, event) ~ rx + size + number, data = bladder2, cluster = id),
      variable = "rx", data = bladder2, times = c(10, 20, 30)
    )
  )
  for (case in names(curves)) {
    curve <- curves[[case]]
    want <- expected[[case]]
    n_times <- length(want$times)
    expect_equal(curve$time, rep(r_numbers(want$times), length(want$values)))
    expect_equal(
      matrix(curve$estimate, nrow = n_times),
      fixture_matrix(want$estimate),
      tolerance = TOL
    )
    expect_equal(
      matrix(curve$std_error, nrow = n_times),
      fixture_matrix(want$std_error),
      tolerance = if (case == "untied") TOL else SE_TOL
    )
  }
})

test_that("adjusted_survival() returns one row per value and time", {
  l <- adjusted_lung()
  fit <- cox_ph(Surv(time, status) ~ sex + age + ph.ecog, data = l)
  out <- adjusted_survival(fit, variable = "sex", data = l, times = c(180, 365))
  expect_s3_class(out, "data.frame")
  expect_equal(
    names(out),
    c("strata", "sex", "time", "estimate", "std_error", "conf_low", "conf_high")
  )
  expect_equal(out$strata, rep(c("sex=1", "sex=2"), each = 2L))
  expect_equal(out$sex, rep(c(1, 2), each = 2L))
  expect_true(all(out$conf_low < out$estimate & out$estimate < out$conf_high))

  # One value gives the same layout, and its curve is the same as among several.
  one <- adjusted_survival(fit, variable = "sex", data = l, values = 2, times = c(180, 365))
  expect_equal(names(one), names(out))
  expect_equal(one$estimate, out$estimate[3:4], tolerance = 1e-12)
  expect_equal(one$std_error, out$std_error[3:4], tolerance = 1e-12)

  # The default times are the event times.
  all_times <- adjusted_survival(fit, variable = "sex", data = l, values = 1)
  expect_equal(all_times$time, sort(unique(l$time[l$status == 2])))
})

test_that("adjusted_survival() keeps a factor's levels and the rows missing the variable", {
  l <- adjusted_lung()
  l$sex <- factor(l$sex, levels = c(2, 1), labels = c("female", "male"))
  fit <- cox_ph(Surv(time, status) ~ sex + age + ph.ecog, data = l)
  out <- adjusted_survival(fit, variable = "sex", data = l, times = 365)
  expect_equal(levels(out$sex), c("female", "male"))
  expect_equal(as.character(out$sex), c("female", "male"))
  expect_equal(out$strata, c("sex=female", "sex=male"))

  # A row missing only the variable that's set still counts toward the average.
  gap <- l
  gap$sex[1:5] <- NA
  external <- adjusted_survival(fit, variable = "sex", data = gap, times = 365)
  expect_equal(external$estimate, out$estimate, tolerance = 1e-12)
  expect_error(
    adjusted_survival(fit, variable = "sex", data = l, values = "other"),
    "must be levels"
  )
})

test_that("adjusted_survival() checks its inputs", {
  l <- adjusted_lung()
  fit <- cox_ph(Surv(time, status) ~ sex + age, data = l)
  expect_error(adjusted_survival(fit, variable = c("sex", "age"), data = l), "single column")
  expect_error(adjusted_survival(fit, variable = "sex", data = as.list(l)), "data frame")
  expect_error(adjusted_survival(fit, variable = "nope", data = l), "no column")
  expect_error(adjusted_survival(fit, variable = "ph.ecog", data = l), "isn't a covariate")
  expect_error(adjusted_survival(fit, variable = "sex", data = l, values = NA), "missing value")
  expect_error(
    adjusted_survival(fit, variable = "sex", data = l, values = numeric(0)),
    "no values"
  )
  frail <- cox_ph(Surv(time, status) ~ sex + age + frailty(inst), data = lung, ties = "breslow")
  expect_error(adjusted_survival(frail, variable = "sex", data = lung), "frailty")
})
