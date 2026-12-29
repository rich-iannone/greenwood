# Replays fixtures/r/weighted_logrank.json: the Gehan-Breslow, Tarone-Ware, and Peto-Peto tests
# from their definitions, and the modestly weighted test from nphRCT.

TOL <- 1e-9
TYPES <- c("gehan_breslow", "tarone_ware", "peto_peto", "modified_peto_peto")

weighted_lung <- function() {
  lung <- survival::lung[!is.na(survival::lung$ph.ecog), ]
  lung$ecog <- pmin(lung$ph.ecog, 2)
  lung
}

# The group values are in the second column of `groups`, and the fixture's are sorted.
expect_weighted_match <- function(result, expected) {
  rows <- match(r_strings(expected$groups), as.character(result$groups[[2L]]))
  expect_equal(result$df, expected$df)
  expect_equal(result$statistic, expected$chisq, tolerance = TOL)
  expect_equal(result$p_value, expected$p, tolerance = 1e-8)
  expect_equal(result$groups$observed[rows], r_numbers(expected$obs), tolerance = TOL)
  expect_equal(result$groups$expected[rows], r_numbers(expected$exp), tolerance = TOL)
}

test_that("the weighted tests on lung and veteran match the fixture", {
  skip_if_no_shared_cases()
  skip_if_not_installed("survival")
  expected <- read_fixture("weighted_logrank")
  lung <- weighted_lung()
  for (type in TYPES) {
    expect_weighted_match(
      logrank_test(Surv(time, status) ~ sex, data = lung, weighting = type),
      expected$lung_sex[[type]]
    )
    expect_weighted_match(
      logrank_test(Surv(time, status) ~ sex + strata(ecog), data = lung, weighting = type),
      expected$lung_sex_strata_ecog[[type]]
    )
    expect_weighted_match(
      logrank_test(Surv(time, status) ~ celltype, data = survival::veteran, weighting = type),
      expected$veteran_celltype[[type]]
    )
  }
  expect_weighted_match(
    logrank_test(
      Surv(time, status) ~ celltype,
      data = survival::veteran, weighting = "modestly_weighted", s_star = 0.5
    ),
    expected$veteran_celltype$modestly_weighted_s_star
  )
})

test_that("the modestly weighted test matches the fixture", {
  skip_if_no_shared_cases()
  skip_if_not_installed("survival")
  expected <- read_fixture("weighted_logrank")
  lung <- weighted_lung()
  stars <- list(s_star = list(s_star = 0.5), t_star = list(t_star = 365))
  for (case in names(stars)) {
    key <- paste0("modestly_weighted_", case)
    mw <- function(formula, ...) {
      do.call(logrank_test, c(
        list(formula, data = lung, weighting = "modestly_weighted"), stars[[case]], list(...)
      ))
    }
    plain <- mw(Surv(time, status) ~ sex)
    expect_weighted_match(plain, expected$lung_sex[[key]])
    expect_equal(plain$statistic, expected$lung_sex[[key]]$nphrct_chisq, tolerance = TOL)

    summed <- mw(Surv(time, status) ~ sex + strata(ecog))
    expect_weighted_match(summed, expected$lung_sex_strata_ecog[[key]])

    combined <- mw(Surv(time, status) ~ sex + strata(ecog), strata_combine = "z")
    expect_equal(combined$df, 1L)
    expect_equal(
      combined$statistic, expected$lung_sex_strata_ecog[[key]]$z_combined_chisq,
      tolerance = TOL
    )
    expect_match(combined$method, ", strata combined on the Z scale$")
  }
})

test_that("the weighted trend and pairwise tests match the fixture", {
  skip_if_no_shared_cases()
  skip_if_not_installed("survival")
  expected <- read_fixture("weighted_logrank")
  lung <- weighted_lung()
  cases <- list(
    tarone_ware = list(weighting = "tarone_ware"),
    peto_peto = list(weighting = "peto_peto"),
    modestly_weighted_s_star = list(weighting = "modestly_weighted", s_star = 0.5)
  )
  for (case in names(cases)) {
    fit <- do.call(trend_test, c(list(Surv(time, status) ~ ph.ecog, data = lung), cases[[case]]))
    want <- expected$trend_lung_ecog[[case]]
    expect_equal(fit$groups$expected, r_numbers(want$expected), tolerance = TOL)
    expect_equal(fit$statistic, want$statistic, tolerance = TOL)
    expect_equal(fit$p_value, want$p, tolerance = 1e-8)
  }

  for (type in c("gehan_breslow", "modified_peto_peto")) {
    pairs <- pairwise_logrank_test(
      Surv(time, status) ~ celltype,
      data = survival::veteran, weighting = type, correction = "none"
    )
    want <- expected$pairwise_veteran[[type]]
    key <- function(a, b) paste(pmin(a, b), pmax(a, b))
    rows <- match(key(r_strings(want$group1), r_strings(want$group2)), key(pairs$group1, pairs$group2))
    expect_equal(pairs$statistic[rows], r_numbers(want$statistic), tolerance = TOL)
  }
})

small_lung <- data.frame(
  time = c(306, 455, 1010, 210, 883, 1022, 310, 361, 218, 166, 170, 654, 728, 71, 567, 144),
  status = c(2, 2, 1, 2, 2, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2),
  sex = rep(c(1, 2), each = 8),
  ecog = rep(c(0, 1), 8)
)

test_that("the method describes the weights", {
  f <- function(...) logrank_test(Surv(time, status) ~ sex, data = small_lung, ...)$method
  expect_identical(f(weighting = "gehan_breslow"), "Gehan-Breslow test")
  expect_identical(f(weighting = "tarone_ware"), "Tarone-Ware test")
  expect_identical(f(weighting = "peto_peto"), "Peto-Peto test")
  expect_identical(f(weighting = "modified_peto_peto"), "Modified Peto-Peto test")
  expect_identical(
    f(weighting = "modestly_weighted", s_star = 0.5),
    "Modestly weighted log-rank test (s_star = 0.5)"
  )
  expect_identical(
    f(weighting = "modestly_weighted", t_star = 365),
    "Modestly weighted log-rank test (t_star = 365)"
  )
  expect_identical(
    logrank_test(
      Surv(time, status) ~ sex + strata(ecog),
      data = small_lung, weighting = "modified_peto_peto"
    )$method,
    "Stratified modified Peto-Peto test"
  )
  expect_identical(
    trend_test(Surv(time, status) ~ ecog, data = small_lung, weighting = "tarone_ware")$method,
    "Tarone-Ware test for trend"
  )
})

test_that("limiting cases of the modestly weighted test are the log-rank test", {
  logrank <- logrank_test(Surv(time, status) ~ sex, data = small_lung)$statistic
  f <- function(...) {
    logrank_test(
      Surv(time, status) ~ sex,
      data = small_lung, weighting = "modestly_weighted", ...
    )$statistic
  }
  expect_equal(f(s_star = 1), logrank)
  expect_equal(f(t_star = 1), logrank)
})

test_that("combining on the Z scale reduces to the plain test with one stratum", {
  plain <- logrank_test(Surv(time, status) ~ sex, data = small_lung, weighting = "peto_peto")
  no_strata <- logrank_test(
    Surv(time, status) ~ sex,
    data = small_lung, weighting = "peto_peto", strata_combine = "z"
  )
  small_lung$one <- 1
  one <- logrank_test(
    Surv(time, status) ~ sex + strata(one),
    data = small_lung, weighting = "peto_peto", strata_combine = "z"
  )
  expect_identical(no_strata$statistic, plain$statistic)
  expect_identical(no_strata$method, plain$method)
  expect_equal(one$statistic, plain$statistic)
})

test_that("the weights are checked", {
  f <- function(...) logrank_test(Surv(time, status) ~ sex, data = small_lung, ...)
  expect_error(f(weighting = "wilcoxon"))
  expect_error(f(weighting = "tarone_ware", rho = 1), "`rho` and `gamma` apply only")
  expect_error(f(s_star = 0.5), "apply only to `weighting = \"modestly_weighted\"`")
  expect_error(f(weighting = "modestly_weighted"), "exactly one")
  expect_error(f(weighting = "modestly_weighted", s_star = 0.5, t_star = 100), "exactly one")
  expect_error(f(weighting = "modestly_weighted", s_star = 0), "above 0 and at most 1")
  expect_error(f(weighting = "modestly_weighted", s_star = 1.5), "above 0 and at most 1")
  expect_error(f(weighting = "modestly_weighted", t_star = Inf))
  expect_error(f(strata_combine = "mean"))
  expect_error(
    logrank_test(Surv(time, status) ~ ecog + strata(sex), data = transform(small_lung,
      ecog = rep(0:3, 4)
    ), strata_combine = "z"),
    "exactly two groups"
  )
  expect_error(
    trend_test(Surv(time, status) ~ ecog, data = small_lung, weighting = "gehan_breslow", gamma = 1),
    "`rho` and `gamma` apply only"
  )
})
