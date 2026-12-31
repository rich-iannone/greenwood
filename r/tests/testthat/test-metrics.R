# Replays the metric fixtures in fixtures/r/ (td_auc_lung, concordance_ipcw_lung, concordance_ci_ij,
# calibration_incidence_mgus2, brier_lung, and the concordance of cox_diag_efron) and checks the
# other metrics against values from the Python package and against their special cases.

TOL <- 1e-9

lung_death <- function() {
  lung <- survival::lung
  list(data = lung, death = Surv(lung$time, lung$status))
}

test_that("the time-dependent AUC and Uno's C match the fixtures", {
  skip_if_no_shared_cases()
  skip_if_not_installed("survival")
  lung <- lung_death()
  auc <- read_fixture("td_auc_lung")
  marker <- r_numbers(auc$marker)
  times <- r_numbers(auc$times)
  expect_equal(time_dependent_auc(lung$death, marker = marker, times = times), r_numbers(auc$auc),
    tolerance = TOL
  )
  expected <- read_fixture("concordance_ipcw_lung")
  expect_equal(concordance_index_ipcw(lung$death, risk = marker), expected$c_ipcw_default,
    tolerance = TOL
  )
  expect_equal(concordance_index_ipcw(lung$death, risk = marker, tau = 365),
    expected$c_ipcw_tau365,
    tolerance = TOL
  )
})

test_that("the Brier score and Harrell's C of a Cox model match the fixtures", {
  skip_if_no_shared_cases()
  skip_if_not_installed("survival")
  lung <- lung_death()
  expected <- read_fixture("brier_lung")
  times <- r_numbers(expected$times)
  fit <- cox_ph(Surv(time, status) ~ age + sex, data = lung$data)
  p <- predict(fit, newdata = lung$data, type = "survival", times = times)
  probs <- matrix(p$estimate, ncol = length(times), byrow = TRUE)
  expect_equal(brier_score(lung$death, survival_prob = probs, times = times),
    r_numbers(expected$brier),
    tolerance = TOL
  )

  efron <- read_fixture("cox_diag_efron")
  expect_equal(concordance_index(lung$death, risk = predict(fit)), efron$concordance,
    tolerance = TOL
  )
  expect_equal(concordance_index(lung$death, risk = predict(fit)), fit$concordance, tolerance = TOL)

  # Values from the Python package on the same data.
  expect_equal(integrated_brier_score(lung$death, survival_prob = probs, times = times),
    0.21262046811957802,
    tolerance = TOL
  )
  expect_equal(integrated_auc(lung$death, marker = predict(fit), times = times),
    0.6084157733720682,
    tolerance = TOL
  )
  cal <- calibration(lung$death, predicted = probs[, 2], time = 365, n_bins = 5)
  expect_identical(names(cal), c(
    "bin", "n", "predicted", "observed", "observed_lower", "observed_upper"
  ))
  expect_identical(cal$n, c(45L, 44L, 45L, 45L, 49L))
  expect_equal(cal$observed, c(0.226515, 0.363082, 0.408116, 0.540004, 0.514285), tolerance = 1e-5)
  expect_equal(cal$observed_upper, c(0.408414, 0.554357, 0.585537, 0.737310, 0.702909),
    tolerance = 1e-5
  )
})

test_that("the competing-risks metrics match the Python package", {
  skip_if_not_installed("survival")
  mg <- mgus2_competing()
  outcome <- Surv(mg$etime, mg$event_f)
  times <- c(60, 120, 240)
  inc <- outer(mg$age / 200, times / 240)
  expect_equal(brier_score_incidence(outcome, incidence_prob = inc, times = times, cause = 1),
    c(0.035845191604019076, 0.07306379048271719, 0.15809499940920163),
    tolerance = TOL
  )
  expect_equal(
    integrated_brier_score_incidence(outcome, incidence_prob = inc, times = times, cause = "pcm"),
    0.09520442697842899,
    tolerance = TOL
  )
  expect_equal(concordance_index_incidence(outcome, incidence_prob = mg$age / 100, cause = 2),
    0.6522759106455989,
    tolerance = TOL
  )
  expect_equal(
    concordance_index_incidence(outcome, incidence_prob = mg$age / 100, cause = 1, tau = 200),
    0.4176230765028965,
    tolerance = TOL
  )
  probs <- array(c(inc * 0.3, inc), dim = c(nrow(mg), length(times), 2L))
  probs <- aperm(probs, c(1L, 3L, 2L))
  expect_equal(accuracy_in_time(outcome, incidence_probs = probs, times = times),
    c(0.6388478581979321, 0.3507896924355777, 0.14313919052319843),
    tolerance = TOL
  )
  expect_equal(calibration_incidence(outcome, incidence_prob = inc, times = times, cause = 1),
    c(0.053925550031431325, 0.11233635799844777, 0.2523033360876522),
    tolerance = TOL
  )
})

test_that("concordance behaves at the extremes", {
  death <- Surv(c(1, 2, 3, 4, 5), c(1, 1, 0, 1, 1))
  expect_identical(concordance_index(death, risk = 5:1), 1)
  expect_identical(concordance_index(death, risk = 1:5), 0)
  expect_identical(concordance_index(death, risk = rep(0, 5)), 0.5)

  # A censored subject tied with an event is still at risk, and tied event times aren't compared.
  tied <- Surv(c(2, 2, 2, 3), c(1, 1, 0, 1))
  # The pairs are (1, 3), (1, 4), (2, 3), and (2, 4), and the last has tied risks.
  expect_equal(concordance_index(tied, risk = c(2, 0, 1, 0)), 2.5 / 4)

  # Without censoring, Uno's C is Harrell's C.
  exact <- Surv(small$time, rep(1, 10))
  risk <- small$ecog + small$sex / 3
  expect_equal(concordance_index_ipcw(exact, risk = risk), concordance_index(exact, risk = risk))
})

test_that("weighted concordance matches the fixture", {
  skip_if_no_shared_cases()
  fixture <- read_fixture("concordance_weights_lung")
  death <- Surv(r_numbers(fixture$time), r_numbers(fixture$status))
  for (score in names(fixture$concordance)) {
    risk <- r_numbers(fixture$scores[[score]])
    expected <- fixture$concordance[[score]]
    expect_equal(concordance_index(death, risk = risk), expected$unweighted, tolerance = TOL,
      label = score
    )
    for (kind in c("integer", "fractional", "with_zeros")) {
      w <- r_numbers(fixture$weights[[kind]])
      expect_equal(concordance_index(death, risk = risk, weights = w), expected[[kind]],
        tolerance = TOL, label = paste(score, kind)
      )
    }
  }
})

test_that("concordance weights count each subject as copies", {
  set.seed(3)
  n <- 40
  time <- sample(1:15, n, replace = TRUE)
  status <- sample(0:1, n, replace = TRUE)
  risk <- sample(0:4, n, replace = TRUE)
  w <- sample(1:3, n, replace = TRUE)
  rows <- rep(seq_len(n), w)
  weighted <- concordance_index(Surv(time, status), risk = risk, weights = w)
  expect_equal(weighted, concordance_index(Surv(time[rows], status[rows]), risk = risk[rows]))
  expect_equal(concordance_index(Surv(time, status), risk = risk, weights = w / 10), weighted)
  # A subject with a weight of 0 is left out.
  w[1:5] <- 0
  expect_equal(
    concordance_index(Surv(time, status), risk = risk, weights = w),
    concordance_index(Surv(time[-(1:5)], status[-(1:5)]), risk = risk[-(1:5)], weights = w[-(1:5)])
  )

  death <- Surv(c(1, 2, 3), c(1, 1, 1))
  expect_error(concordance_index(death, risk = 3:1, weights = c(1, 2)), "must be 3 numbers")
  expect_error(concordance_index(death, risk = 3:1, weights = c(1, NA, 1)), "must be 3 numbers")
  expect_error(concordance_index(death, risk = 3:1, weights = c(1, -1, 1)), "non-negative")
})

test_that("the Brier score and AUC reduce to their uncensored forms", {
  exact <- Surv(c(1, 2, 3, 4, 5, 6), rep(1, 6))
  probs <- cbind(c(0.1, 0.4, 0.5, 0.7, 0.8, 0.9), c(0.05, 0.2, 0.3, 0.5, 0.6, 0.85))
  times <- c(2.5, 4.5)
  status <- cbind(as.numeric(1:6 > 2.5), as.numeric(1:6 > 4.5))
  expect_equal(brier_score(exact, survival_prob = probs, times = times), colMeans((status - probs)^2))
  constant <- matrix(0.5, 6, 3)
  expect_equal(integrated_brier_score(exact, survival_prob = constant, times = c(1, 2, 4)), 0.25)
  expect_equal(brier_score(exact, survival_prob = probs[, 1], times = 2.5),
    brier_score(exact, survival_prob = probs, times = times)[1]
  )

  marker <- c(6, 4, 5, 2, 3, 1)
  # At 2.5 the cases are 1 and 2, the controls 3 to 6, and 7 of the 8 pairs are concordant.
  auc <- time_dependent_auc(exact, marker = marker, times = c(0.5, 2.5, 4.5, 6))
  expect_true(is.na(auc[1]))
  expect_equal(auc[2], 7 / 8)
  expect_true(is.na(auc[4]))
  expect_equal(auc[3], 7 / 8)
  # The NA at 0.5 is dropped, and the AUC at 3.5 is 1.
  expect_equal(integrated_auc(exact, marker = marker, times = c(0.5, 2.5, 3.5, 4.5)), 15 / 16)
})

test_that("calibration bins the predictions", {
  death <- Surv(small_cox$time, small_cox$status)
  predicted <- seq(0.2, 0.8, length.out = 30)
  cal <- calibration(death, predicted = predicted, time = 300, n_bins = 3)
  expect_identical(cal$bin, 1:3)
  expect_identical(sum(cal$n), 30L)
  expect_equal(cal$predicted, c(mean(predicted[1:10]), mean(predicted[11:20]), mean(predicted[21:30])))
  first <- small_cox[1:10, ]
  km <- predict(kaplan_meier(Surv(time, status) ~ 1, data = first), times = 300)
  expect_equal(cal$observed[1], km$estimate)

  # Tied predictions leave empty bins out.
  expect_lt(nrow(calibration(death, predicted = rep(0.5, 30), time = 300, n_bins = 4)), 4L)
  # Before the first time, the observed survival is 1.
  expect_identical(calibration(death, predicted = predicted, time = 1, n_bins = 2)$observed, c(1, 1))
})

test_that("with one cause, the incidence metrics are the survival ones", {
  data <- transform(small_cox, event = factor(status - 1, 0:1, c("censor", "death")))
  outcome <- Surv(data$time, data$event)
  death <- Surv(small_cox$time, small_cox$status)
  surv <- matrix(seq(0.9, 0.3, length.out = 60), 30, 2)
  times <- c(200, 400)
  expect_equal(
    brier_score_incidence(outcome, incidence_prob = 1 - surv, times = times, cause = "death"),
    brier_score(death, survival_prob = surv, times = times)
  )
  expect_equal(
    concordance_index_incidence(outcome, incidence_prob = small_cox$age, cause = 1, tau = 500),
    concordance_index_ipcw(death, risk = small_cox$age, tau = 500)
  )
  km <- predict(kaplan_meier(Surv(time, status) ~ 1, data = small_cox), times = times)
  expect_equal(
    calibration_incidence(outcome, incidence_prob = 1 - surv, times = times, cause = 1),
    abs(colMeans(1 - surv) - (1 - km$estimate))
  )
})

test_that("calibration_incidence() reads the reference curve as steps", {
  skip_if_no_shared_cases()
  skip_if_not_installed("survival")
  mg <- mgus2_competing()
  expected <- read_fixture("calibration_incidence_mgus2")
  times <- r_numbers(expected$times)
  # With every prediction 0, the error is the reference itself.
  zeros <- matrix(0, nrow(mg), length(times))
  outcome <- Surv(mg$etime, mg$event_f)
  expect_equal(calibration_incidence(outcome, incidence_prob = zeros, times = times, cause = 1),
    r_numbers(expected$cif_pcm),
    tolerance = TOL
  )
})

test_that("concordance standard errors match the jackknife fixture", {
  skip_if_no_shared_cases()
  skip_if_not_installed("survival")
  # The fixture's standard errors come from central differences, so they agree to about 1e-8.
  expected <- read_fixture("concordance_ci_ij")
  lung <- lung_death()
  marker <- r_numbers(read_fixture("td_auc_lung")$marker)
  for (case in list(list("lung_default", NULL), list("lung_tau365", 365))) {
    result <- concordance_index_ci(lung$death, risk = marker, tau = case[[2]])
    want <- expected[[case[[1]]]]
    expect_equal(result$estimate, want$estimate, tolerance = TOL)
    expect_equal(result$std_error, want$se, tolerance = 1e-7)
  }
  compared <- concordance_index_compare(lung$death, risk_a = marker, risk_b = lung$data$age)
  expect_equal(compared$difference, expected$compare_lung_lp_age$difference, tolerance = TOL)
  expect_equal(compared$std_error, expected$compare_lung_lp_age$se, tolerance = 1e-7)

  mg <- mgus2_competing()
  outcome <- Surv(mg$etime, mg$event_f)
  result <- concordance_index_ci(outcome, risk = mg$age, cause = "pcm")
  expect_equal(result$estimate, expected$mgus2_pcm_age$estimate, tolerance = TOL)
  expect_equal(result$std_error, expected$mgus2_pcm_age$se, tolerance = 1e-7)
  compared <- concordance_index_compare(outcome,
    risk_a = mg$age, risk_b = as.numeric(mg$sex == "M"), cause = 1
  )
  expect_equal(compared$difference, expected$compare_mgus2_age_sex$difference, tolerance = TOL)
  expect_equal(compared$std_error, expected$compare_mgus2_age_sex$se, tolerance = 1e-7)
})

test_that("concordance limits and comparisons match the Python package", {
  skip_if_no_shared_cases()
  skip_if_not_installed("survival")
  lung <- lung_death()
  marker <- r_numbers(read_fixture("td_auc_lung")$marker)
  limits <- list(
    logit = c(0.5568745673375953, 0.6337310377540408),
    log = c(0.5586070965392513, 0.6356627809359079),
    identity = c(0.5573896627793993, 0.6343917608661847)
  )
  for (transform in names(limits)) {
    result <- concordance_index_ci(lung$death,
      risk = marker, conf_level = 0.9, transform = transform
    )
    expect_named(result, c("estimate", "std_error", "conf_low", "conf_high", "n"))
    expect_equal(c(result$conf_low, result$conf_high), limits[[transform]], tolerance = TOL)
    expect_identical(result$n, 228L)
  }
  compared <- concordance_index_compare(lung$death, risk_a = marker, risk_b = lung$data$age)
  expect_named(compared, c("difference", "std_error", "conf_low", "conf_high", "statistic", "p_value"))
  expect_equal(compared$conf_low, 0.007359706574149492, tolerance = TOL)
  expect_equal(compared$conf_high, 0.08610127594527242, tolerance = TOL)
  expect_equal(compared$statistic, 2.3263463144153764, tolerance = TOL)
  expect_equal(compared$p_value, 0.020000083134870134, tolerance = TOL)
})

test_that("concordance with a confidence interval agrees with the point estimates", {
  death <- Surv(small_cox$time, small_cox$status)
  result <- concordance_index_ci(death, risk = small_cox$age, tau = 500)
  expect_equal(result$estimate, concordance_index_ipcw(death, risk = small_cox$age, tau = 500))
  expect_true(result$conf_low < result$estimate && result$estimate < result$conf_high)

  outcome <- Surv(small_cr$time, small_cr$event)
  result <- concordance_index_ci(outcome, risk = small_cr$age, cause = "death")
  expect_equal(result$estimate,
    concordance_index_incidence(outcome, incidence_prob = small_cr$age, cause = "death")
  )

  # A score compared with itself differs by nothing, and swapping the scores flips the sign.
  same <- concordance_index_compare(death, risk_a = small_cox$age, risk_b = small_cox$age)
  expect_identical(c(same$difference, same$std_error, same$statistic, same$p_value), c(0, 0, 0, 1))
  ab <- concordance_index_compare(death, risk_a = small_cox$age, risk_b = small_cox$time)
  ba <- concordance_index_compare(death, risk_a = small_cox$time, risk_b = small_cox$age)
  expect_equal(ab$difference, -ba$difference)
  expect_equal(ab$std_error, ba$std_error)

  # Perfect ranking without censoring: the logit limits collapse, and the plain ones stay in [0, 1].
  exact <- Surv(1:6, rep(1, 6))
  perfect <- concordance_index_ci(exact, risk = 6:1, transform = "identity")
  expect_identical(perfect$estimate, 1)
  expect_lte(perfect$conf_high, 1)
})

test_that("score_cr() bundles the competing-risks measures", {
  skip_if_not_installed("survival")
  mg <- mgus2_competing()
  outcome <- Surv(mg$etime, mg$event_f)
  times <- c(60, 120, 240)
  inc <- outer(mg$age / 200, times / 240)
  result <- score_cr(outcome, incidence_prob = inc, cause = 1, times = times, tau = 150)
  expect_named(result, c("metric", "estimate", "std_error", "conf_low", "conf_high"))
  expect_identical(result$metric, c(
    "concordance", "brier(60)", "brier(120)", "brier(240)", "integrated_brier"
  ))
  # Values from the Python package. The concordance uses the predictions at 120, the last time
  # at or before tau.
  expect_equal(result$estimate, c(
    0.4695283044576888, 0.035845191604019076, 0.07306379048271719, 0.15809499940920163,
    0.09520442697842899
  ), tolerance = TOL)
  expect_equal(result$std_error[1], 0.02586715851616006, tolerance = TOL)
  expect_equal(c(result$conf_low[1], result$conf_high[1]),
    c(0.4193143160087993, 0.5203669203459961),
    tolerance = TOL
  )
  expect_true(all(is.na(result$std_error[-1])))

  # By default tau is the last time.
  default <- score_cr(outcome, incidence_prob = inc, cause = "pcm", times = times)
  expect_equal(default[1, -1], concordance_index_ci(outcome, risk = inc[, 3], cause = 1, tau = 240)[1:4],
    ignore_attr = TRUE
  )
  expect_error(score_cr(outcome, incidence_prob = inc[, 1], cause = 1, times = 60), "at least 2")
  expect_error(score_cr(outcome, incidence_prob = inc, cause = 1, times = rev(times)), "increasing")
})

test_that("accuracy in time compares the most likely outcome", {
  outcome <- Surv(small_cr$time[1:6], small_cr$event[1:6])
  # Subjects: pcm at 30, death at 45, censored at 60, death at 72, pcm at 80, death at 95.
  probs <- array(0, dim = c(6, 2, 2))
  probs[, , 1] <- cbind(c(0.6, 0, 0, 0, 0, 0), c(0, 0.6, 0, 0, 0, 0))
  probs[, , 2] <- cbind(c(0.8, 0.1, 0.1, 0.1, 0.1, 0.1), c(0.1, 0.8, 0.1, 0.1, 0.1, 0.8))
  acc <- accuracy_in_time(outcome, incidence_probs = probs, times = c(50, 100))
  # At 50, everyone is right. At 100, the censored subject is out and subjects 4 and 5 are wrong.
  expect_equal(acc, c(1, 3 / 5))
})

test_that("bad input is rejected", {
  death <- Surv(small$time, small$status)
  expect_error(concordance_index(small$time, risk = small$ecog), "`Surv()` object", fixed = TRUE)
  expect_error(concordance_index(death, risk = 1:3), "one per subject")
  expect_error(concordance_index(death, risk = c(NA, 2:10)), "missing")
  expect_error(concordance_index(Surv(small$time, rep(0, 10)), risk = 1:10), "comparable pairs")
  expect_error(concordance_index_ipcw(Surv(small$time, rep(0, 10)), risk = 1:10), "no events")
  expect_error(concordance_index_ipcw(death, risk = 1:10, tau = 10), "`tau`")
  expect_error(
    concordance_index(Surv(c(1, 2), c(3, 4), c(1, 0)), risk = 1:2),
    "right-censored data"
  )
  expect_error(brier_score(death, survival_prob = matrix(0.5, 10, 3), times = 1:2), "10 by 2")
  expect_error(integrated_brier_score(death, survival_prob = matrix(0.5, 10, 1), times = 100),
    "at least 2"
  )
  expect_error(integrated_auc(death, marker = 1:10, times = c(1, 2)), "fewer than two")
  expect_error(calibration(death, predicted = 1:10 / 10, time = 100, n_bins = 1), "`n_bins`")
  outcome <- Surv(small_cr$time, small_cr$event)
  expect_error(brier_score_incidence(death, incidence_prob = matrix(0, 10, 1), times = 1, cause = 1),
    "competing-risks data"
  )
  expect_error(
    brier_score_incidence(outcome, incidence_prob = matrix(0, 18, 1), times = 1, cause = "relapse"),
    "`cause`"
  )
  expect_error(accuracy_in_time(outcome, incidence_probs = matrix(0, 18, 2), times = 1:2),
    "dimensions 18"
  )
  no_pcm <- Surv(small_cr$time, factor(ifelse(small_cr$status == 1, 0, small_cr$status), 0:2,
    c("censor", "pcm", "death")
  ))
  expect_error(concordance_index_incidence(no_pcm, incidence_prob = small_cr$age, cause = "pcm"),
    "no events of cause"
  )
})
