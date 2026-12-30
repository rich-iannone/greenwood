# anova() for Cox models: the likelihood ratio tables of the cox_anova fixture, for one model's
# terms added in turn (with ties, strata, start times, and case weights) and for nested models.

TOL <- 1e-9

anova_lung <- function() {
  lung <- survival::lung
  lung[stats::complete.cases(lung[c("time", "status", "age", "sex", "ph.ecog")]), ]
}

test_that("anova() tables match the fixture", {
  skip_if_no_shared_cases()
  skip_if_not_installed("survival")
  expected <- read_fixture("cox_anova")
  lung <- anova_lung()
  lung$w <- r_numbers(expected$weights)
  full <- Surv(time, status) ~ age + sex + factor(ph.ecog)
  tables <- list(
    efron = anova(cox_ph(full, data = lung)),
    breslow = anova(cox_ph(full, data = lung, ties = "breslow")),
    strata = anova(cox_ph(Surv(time, status) ~ age + ph.ecog + strata(sex), data = lung)),
    counting = anova(cox_ph(Surv(start, stop, event) ~ rx + size + number,
      data = survival::bladder2
    )),
    weighted = anova(cox_ph(full, data = lung, weights = w, robust = FALSE)),
    nested = anova(
      cox_ph(Surv(time, status) ~ age, data = lung),
      cox_ph(Surv(time, status) ~ age + sex, data = lung),
      cox_ph(full, data = lung)
    )
  )
  for (case in names(tables)) {
    table <- tables[[case]]
    want <- expected[[case]]
    expect_equal(names(table), c("model", "loglik", "statistic", "df", "p_value"))
    expect_equal(table$loglik, r_numbers(want$loglik), tolerance = TOL)
    for (column in c("statistic", "df", "p_value")) {
      expect_true(is.na(table[[column]][1L]))
      expect_equal(table[[column]][-1L], r_numbers(want[[column]])[-1L], tolerance = TOL)
    }
  }
  expect_equal(
    tables$efron$model,
    c("NULL", "age", "age + sex", "age + sex + factor(ph.ecog)")
  )
  expect_type(tables$efron$df, "integer")
})

test_that("anova() compares nested models in either order", {
  skip_if_not_installed("survival")
  lung <- anova_lung()
  small <- cox_ph(Surv(time, status) ~ age + sex, data = lung)
  full <- cox_ph(Surv(time, status) ~ age + sex + factor(ph.ecog), data = lung)
  sequential <- anova(full)
  for (nested in list(anova(small, full), anova(full, small))) {
    expect_equal(nested$df, c(NA, 3L))
    expect_equal(nested$statistic[2L], sequential$statistic[4L], tolerance = 1e-9)
  }
  expect_equal(anova(cox_ph(Surv(time, status) ~ age, data = lung))$model, c("NULL", "age"))
})

test_that("anova() rejects models it can't compare", {
  skip_if_not_installed("survival")
  lung <- anova_lung()
  small <- cox_ph(Surv(time, status) ~ age, data = lung)
  expect_error(
    anova(cox_ph(Surv(time, status) ~ age, data = lung, robust = TRUE)),
    "robust or clustered"
  )
  expect_error(
    anova(small, cox_ph(Surv(time, status) ~ age + sex, data = lung, ties = "breslow")),
    "same `ties`"
  )
  expect_error(
    anova(small, cox_ph(Surv(time, status) ~ age + sex, data = survival::lung)),
    "different numbers of rows"
  )
  expect_error(
    anova(small, cox_ph(Surv(time, status) ~ age + strata(sex), data = lung)),
    "different strata"
  )
  expect_error(
    anova(small, cox_ph(Surv(time, status) ~ age + sex, data = lung, weights = sex)),
    "different case weights"
  )
  expect_error(anova(small, 1), "needs `cox_ph\\(\\)` fits")
})
