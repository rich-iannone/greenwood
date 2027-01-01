# Interaction terms on the right-hand side. A model with `age * sex` should give the fit with the
# product as a column of its own. The curve estimators and tests take grouping columns only.

interaction_data <- function() {
  d <- lung[complete.cases(lung[c("age", "sex", "ph.ecog")]), ]
  d$age_sex <- d$age * d$sex
  d$sex_f <- factor(d$sex)
  d$ecog_f <- factor(d$ph.ecog)
  d$quarter <- pmin(ceiling(d$time / 91), 8)
  d
}

test_that("Cox fits with interactions match reference values", {
  d <- interaction_data()
  fit <- cox_ph(Surv(time, status) ~ age * sex_f + ecog_f, data = d)
  expect_identical(
    names(coef(fit)), c("age", "sex_f2", "ecog_f1", "ecog_f2", "ecog_f3", "age:sex_f2")
  )
  expect_equal(
    unname(coef(fit)),
    c(
      0.0194307443715, 1.0503626638655, 0.4110361427800, 0.9614955833719, 1.9210642293683,
      -0.0253418539441
    ),
    tolerance = 1e-9
  )
  stratified <- cox_ph(Surv(time, status) ~ ecog_f:age + strata(sex_f), data = d)
  expect_identical(
    names(coef(stratified)), c("ecog_f0:age", "ecog_f1:age", "ecog_f2:age", "ecog_f3:age")
  )
})

test_that("an interaction gives the fit with the product as its own column", {
  d <- interaction_data()
  times <- c(100, 300)
  models <- list(
    cox_ph = list(fit = function(f) cox_ph(f, data = d), predict = list()),
    aft = list(fit = function(f) aft(f, data = d), predict = list()),
    cox_net = list(fit = function(f) cox_net(f, data = d, penalizer = 0.05), predict = list()),
    piecewise_exponential = list(
      fit = function(f) piecewise_exponential(f, data = d, breaks = c(200, 400)),
      predict = list(times = times)
    ),
    royston_parmar = list(
      fit = function(f) royston_parmar(f, data = d), predict = list(times = times)
    ),
    aalen_additive = list(fit = function(f) aalen_additive(f, data = d), predict = list())
  )
  for (name in names(models)) {
    model <- models[[name]]
    a <- model$fit(Surv(time, status) ~ age * sex)
    b <- model$fit(Surv(time, status) ~ age + sex + age_sex)
    expect_equal(unname(unlist(coef(a))), unname(unlist(coef(b))), tolerance = 1e-8, label = name)
    pa <- do.call(predict, c(list(a, newdata = d[1:3, ]), model$predict))
    pb <- do.call(predict, c(list(b, newdata = d[1:3, ]), model$predict))
    if (is.data.frame(pa)) {
      expect_equal(pa$estimate, pb$estimate, tolerance = 1e-8, label = name)
    } else {
      expect_equal(unname(pa), unname(pb), tolerance = 1e-8, label = name)
    }
  }

  a <- discrete_time(Surv(quarter, status) ~ age * sex, data = d)
  b <- discrete_time(Surv(quarter, status) ~ age + sex + age_sex, data = d)
  expect_equal(unname(coef(a)), unname(coef(b)), tolerance = 1e-8)

  d$cause <- factor(
    ifelse(d$status == 2, ifelse(d$ph.ecog > 0, "a", "b"), "censor"),
    levels = c("censor", "a", "b")
  )
  a <- fine_gray(Surv(time, cause) ~ age * sex, data = d, cause = "a")
  b <- fine_gray(Surv(time, cause) ~ age + sex + age_sex, data = d, cause = "a")
  expect_equal(unname(coef(a)), unname(coef(b)), tolerance = 1e-8)

  tree <- survival_tree(Surv(time, status) ~ age * sex, data = d)
  expect_s3_class(tree, "survival_tree")
})

test_that("the curve estimators and tests take grouping columns only", {
  d <- interaction_data()
  message <- "`sex:ph.ecog` is not a column name"
  expect_error(kaplan_meier(Surv(time, status) ~ sex:ph.ecog, data = d), message, fixed = TRUE)
  expect_error(logrank_test(Surv(time, status) ~ sex:ph.ecog, data = d), message, fixed = TRUE)
  expect_error(nelson_aalen(Surv(time, status) ~ sex * ph.ecog, data = d), "`sex:ph.ecog`",
    fixed = TRUE
  )
  expect_s3_class(kaplan_meier(Surv(time, status) ~ sex + ph.ecog, data = d), "kaplan_meier")
})
