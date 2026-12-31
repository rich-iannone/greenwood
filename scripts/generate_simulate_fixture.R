#!/usr/bin/env Rscript
# Generate the R-parity fixture for simulate() on fitted models.
#
# A simulated time is the quantile of the subject's fitted distribution at a uniform draw, so the
# fixture fixes the draws and records the quantiles. For the AFT models, they come from
# predict(type = "quantile") on survreg() fits. For the intercept-only fits, the draws are spread
# over the replicates of one distribution. For the Cox models, each is the first time at which
# the subject's survfit() curve drops to 1 - p or below, or the last time of its stratum
# (censored) when the curve ends above it.
#
# Run from the repo root:
#   Rscript scripts/generate_simulate_fixture.R

suppressPackageStartupMessages({
  library(survival)
  if (!requireNamespace("jsonlite", quietly = TRUE)) {
    stop("jsonlite is required: install.packages('jsonlite')")
  }
})

out_dir <- file.path("fixtures", "r")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

newdata <- data.frame(age = c(50, 62, 75), sex = c(1, 2, 1))

# The failure probabilities, one row per replicate and one column per subject.
p <- rbind(c(0.05, 0.5, 0.93), c(0.3, 0.75, 0.6), c(0.995, 0.97, 0.15))

aft_case <- function(dist) {
  fit <- survreg(Surv(time, status) ~ age + sex, data = lung, dist = dist)
  time <- vapply(seq_len(nrow(newdata)), function(i) {
    as.vector(predict(fit, newdata = newdata[i, ], type = "quantile", p = p[, i]))
  }, numeric(nrow(p)))
  list(dist = dist, time = time)
}

parametric_case <- function(dist) {
  fit <- survreg(Surv(time, status) ~ 1, data = lung, dist = dist)
  time <- matrix(
    predict(fit, newdata = data.frame(row = 1), type = "quantile", p = as.vector(p)), nrow(p)
  )
  list(dist = dist, time = time)
}

# With `by_sex`, the model is stratified by sex, and each stratum's curve ends at its own last time.
cox_case <- function(name, formula, by_sex = FALSE) {
  fit <- coxph(formula, data = lung)
  curves <- survfit(fit, newdata = newdata)
  last <- tapply(lung$time, if (by_sex) lung$sex else rep(1, nrow(lung)), max)
  time <- status <- p
  for (i in seq_len(nrow(newdata))) {
    curve <- curves[i]
    end <- if (by_sex) last[[as.character(newdata$sex[i])]] else last[[1L]]
    for (r in seq_len(nrow(p))) {
      hit <- which(curve$surv <= 1 - p[r, i])
      time[r, i] <- if (length(hit) == 0L) end else curve$time[hit[1L]]
      status[r, i] <- as.integer(length(hit) > 0L)
    }
  }
  list(name = name, time = time, status = status)
}

fixture <- list(
  newdata = newdata,
  p = p,
  aft = lapply(c("weibull", "exponential", "lognormal", "loglogistic"), aft_case),
  parametric = lapply(c("weibull", "lognormal"), parametric_case),
  cox = list(
    cox_case("plain", Surv(time, status) ~ age + sex),
    cox_case("strata", Surv(time, status) ~ age + strata(sex), by_sex = TRUE)
  )
)

path <- file.path(out_dir, "simulate_inverse.json")
jsonlite::write_json(
  fixture, path,
  auto_unbox = TRUE, digits = NA, pretty = TRUE, matrix = "rowmajor"
)
cat(sprintf("wrote %s\n", path))
