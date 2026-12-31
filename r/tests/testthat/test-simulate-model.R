# Replays fixtures/r/simulate_inverse.json, which fixes the uniform draws and records the times
# they give, and checks simulate() on fitted models against the models' own predictions.

TOL <- 1e-9

newdata <- data.frame(age = c(50, 62, 75), sex = c(1, 2, 1))

test_that("the inverse transform matches the fixture", {
  skip_if_no_shared_cases()
  fixture <- read_fixture("simulate_inverse")
  p <- fixture_matrix(fixture$p)
  # The log-normal likelihood is flat enough at its maximum that survreg() and aft() stop at
  # estimates about 1e-9 apart, which moves the quantiles by about 1e-8.
  tol <- function(dist) if (dist == "lognormal") 1e-7 else TOL
  for (case in fixture$aft) {
    fit <- aft(Surv(time, status) ~ age + sex, data = lung, dist = case$dist)
    time <- aft_inverse_times(fit, aft_new_design(fit, newdata), p)
    expect_equal(time, fixture_matrix(case$time), tolerance = tol(case$dist), label = case$dist)
  }
  for (case in fixture$parametric) {
    fit <- parametric(Surv(time, status) ~ 1, data = lung, dist = case$dist)
    x <- matrix(1, ncol(p), 1L, dimnames = list(NULL, "(Intercept)"))
    time <- aft_inverse_times(fit$fits[[1L]], x, p)
    expect_equal(time, fixture_matrix(case$time), tolerance = tol(case$dist), label = case$dist)
  }
  formulas <- list(
    plain = Surv(time, status) ~ age + sex,
    strata = Surv(time, status) ~ age + strata(sex)
  )
  for (case in fixture$cox) {
    fit <- cox_ph(formulas[[case$name]], data = lung)
    x <- sweep(cox_new_design(fit, newdata), 2L, fit$means)
    drawn <- cox_inverse_times(fit, x, numeric(3), cox_new_strata(fit, newdata), p)
    expect_equal(drawn$time, fixture_matrix(case$time), label = case$name)
    expect_equal(drawn$status, fixture_matrix(case$status), label = case$name)
  }
})

test_that("a draw is the quantile at its failure probability", {
  p <- rbind(c(0.1, 0.5, 0.9), c(0.02, 0.98, 0.4))
  rp <- royston_parmar(Surv(time, status) ~ age + sex, data = lung, df = 3)
  odds <- royston_parmar(Surv(time, status) ~ age + sex, data = lung, df = 2, scale = "odds")
  for (fit in list(rp, odds)) {
    time <- rp_inverse_times(fit, rp_new_design(fit, newdata), p)
    for (i in seq_len(ncol(p))) {
      want <- predict(fit, newdata = newdata[i, ], type = "quantile", p = p[, i])$estimate
      expect_equal(time[, i], want, tolerance = 1e-8)
      curve <- predict(fit, newdata = newdata[i, ], type = "survival", times = time[, i])
      expect_equal(curve$estimate, 1 - p[, i], tolerance = 1e-8)
    }
  }
  # Far in the tails, the spline is extrapolated linearly in log time.
  far <- c(1e-12, 1 - 1e-12)
  tails <- rp_inverse_times(rp, rp_new_design(rp, newdata[1, ]), matrix(far))
  curve <- predict(rp, newdata = newdata[1, ], type = "survival", times = tails[, 1])
  expect_equal(curve$estimate[1], 1 - far[1], tolerance = 1e-8)
  expect_equal(curve$estimate[2], 1 - far[2], tolerance = 1e-8)

  gengamma <- aft(Surv(time, status) ~ age + sex, data = lung, dist = "gengamma")
  time <- aft_inverse_times(gengamma, aft_new_design(gengamma, newdata), p)
  for (i in seq_len(ncol(p))) {
    want <- predict(gengamma, newdata = newdata[i, ], type = "quantile", p = p[, i])$estimate
    expect_equal(time[, i], want, tolerance = 1e-10)
  }

  cox <- cox_ph(Surv(time, status) ~ age + sex, data = lung)
  x <- sweep(cox_new_design(cox, newdata), 2L, cox$means)
  drawn <- cox_inverse_times(cox, x, numeric(3), rep(1L, 3), p)
  for (i in seq_len(ncol(p))) {
    want <- predict(cox, newdata = newdata[i, ], type = "quantile", p = p[, i])$estimate
    found <- drawn$status[, i] == 1L
    expect_equal(drawn$time[found, i], want[found])
    expect_true(all(is.na(want[!found])))
  }
})

test_that("simulate() lays out replicates and censors", {
  fit <- aft(Surv(time, status) ~ age + sex, data = lung)
  out <- simulate(fit, nsim = 4, seed = 1, newdata = newdata, censor_time = c(100, 200, 300))
  expect_named(out, c("sim", "subject", "time", "status"))
  expect_equal(out$sim, rep(1:4, each = 3))
  expect_equal(out$subject, rep(1:3, times = 4))
  expect_type(out$status, "integer")
  expect_true(all(out$time <= rep(c(100, 200, 300), 4)))
  expect_equal(out$status == 0L, out$time == rep(c(100, 200, 300), 4))
  expect_equal(attr(out, "seed"), 1, ignore_attr = TRUE)

  # Without newdata, a replicate has a row per fitted subject.
  expect_equal(nrow(simulate(fit, seed = 2)), nobs(fit))
  expect_equal(nrow(simulate(cox_ph(Surv(time, status) ~ age, data = lung), seed = 2)), 228)
  expect_equal(
    nrow(simulate(royston_parmar(Surv(time, status) ~ age, data = lung), seed = 2)), 228
  )
})

test_that("a seed repeats the draws and leaves the generator as it was", {
  fit <- aft(Surv(time, status) ~ age + sex, data = lung)
  set.seed(10)
  before <- .Random.seed
  first <- simulate(fit, nsim = 2, seed = 5, newdata = newdata)
  expect_identical(.Random.seed, before)
  expect_identical(simulate(fit, nsim = 2, seed = 5, newdata = newdata), first)

  # Without a seed, the draws come from the generator's current state.
  set.seed(7)
  u <- stats::runif(6)
  set.seed(7)
  out <- simulate(fit, nsim = 2, newdata = newdata)
  p <- matrix(u, 2, 3, byrow = TRUE)
  expect_equal(out$time, as.vector(t(aft_inverse_times(fit, aft_new_design(fit, newdata), p))))
  expect_true(is.integer(attr(out, "seed")))
})

test_that("simulated data recover the model", {
  fit <- aft(Surv(time, status) ~ age + sex, data = lung)
  big <- lung[rep(seq_len(nrow(lung)), 20), c("age", "sex")]
  sim <- simulate(fit, seed = 3, newdata = big, censor_time = 1000)
  refit <- aft(Surv(time, status) ~ age + sex, data = cbind(big, sim[c("time", "status")]))
  expect_equal(coef(refit), coef(fit), tolerance = 0.05)
  expect_equal(refit$scale, fit$scale, tolerance = 0.05)

  # A Cox model's draws follow its own survival curve.
  cox <- cox_ph(Surv(time, status) ~ age + sex, data = lung)
  one <- data.frame(age = 60, sex = 1)
  draws <- simulate(cox, nsim = 4000, seed = 4, newdata = one)
  at <- c(200, 400)
  curve <- predict(cox, newdata = one, type = "survival", times = at)$estimate
  empirical <- vapply(at, function(t) mean(draws$time > t), numeric(1))
  expect_equal(empirical, curve, tolerance = 0.05)
})

test_that("parametric() fits simulate per group", {
  fit <- parametric(Surv(time, status) ~ sex, data = lung)
  out <- simulate(fit, nsim = 2, seed = 1)
  expect_named(out, c("strata", "sex", "sim", "subject", "time", "status"))
  expect_equal(as.vector(table(out$sex)), 2 * c(138, 90))
  three <- simulate(fit, seed = 1, n = 3, censor_time = 200)
  expect_equal(nrow(three), 6)
  expect_true(all(three$time <= 200))
  expect_equal(attr(three, "seed"), 1, ignore_attr = TRUE)

  one <- parametric(Surv(time, status) ~ 1, data = lung, dist = "lognormal")
  expect_equal(unique(simulate(one, seed = 1, n = 4)$strata), "all")
})

test_that("a Cox curve that ends above the draw censors at its last time", {
  fit <- cox_ph(Surv(time, status) ~ age + strata(sex), data = lung)
  out <- simulate(fit, nsim = 200, seed = 6, newdata = newdata)
  censored <- out[out$status == 0L, ]
  expect_gt(nrow(censored), 0)
  expect_equal(censored$time, ifelse(newdata$sex[censored$subject] == 1, 1022, 965))
})

test_that("bad arguments are rejected", {
  fit <- aft(Surv(time, status) ~ age + sex, data = lung)
  expect_error(simulate(fit, nsim = 0), "`nsim`")
  expect_error(simulate(fit, nsim = 1.5), "`nsim`")
  expect_error(simulate(fit, newdata = newdata, censor_time = c(1, 2)), "`censor_time`")
  expect_error(simulate(fit, newdata = newdata, censor_time = -1), "`censor_time`")
  expect_error(simulate(fit, newdata = newdata, censor_time = NA_real_), "`censor_time`")
  expect_error(simulate(parametric(Surv(time, status) ~ 1, data = lung), n = 0), "`n`")
  expect_error(simulate(cox_ph(Surv(time, status) ~ age, data = lung), newdata = 1), "data frame")
})
