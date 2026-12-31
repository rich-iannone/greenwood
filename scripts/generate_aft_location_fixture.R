#!/usr/bin/env Rscript
# Generate the R-parity fixture for AFT fits with the location-scale distributions on the time
# itself: dist = "extreme", "logistic", and "gaussian", T = x'beta + sigma W with no log.
#
# The fits come from survreg with a tight tolerance. The cases are built from lung:
#   * right: Surv(time, status) ~ age + sex.
#   * shifted: the times less 200 days (so many are negative), with case weights 1, 2, 3, 1, ...
#   * interval: visits every 90 days, on the scale of the time less 100 days. A death lies between
#     the visits on either side of it, so the first interval's lower bound is -100. Every fourth
#     death keeps its exact time, every third one in the first interval is left-censored at its
#     visit, and censored rows stay right-censored.
#
# Survival at pred_times, the mean, and the restricted mean to tau (the area under the survival
# curve from 0) have standard errors by the delta method, with numDeriv's gradient in
# (coefficients, log scale) and survreg's variance.
#
# survreg's saturated log-likelihood for an interval-censored row under the extreme-value error is
# off, and so is its center for the response residual when the scale isn't 1. survreg's score for
# the log scale also has the wrong sign on interval-censored rows, which carries into its dfbeta.
# The `*_corrected` values fix these as in scripts/generate_aft_censoring_fixtures.R, and equal
# survreg's on every other row.
#
# Run from the repo root:
#   Rscript scripts/generate_aft_location_fixture.R

suppressPackageStartupMessages({
  library(survival)
  if (!requireNamespace("jsonlite", quietly = TRUE)) {
    stop("jsonlite is required: install.packages('jsonlite')")
  }
  if (!requireNamespace("numDeriv", quietly = TRUE)) {
    stop("numDeriv is required: install.packages('numDeriv')")
  }
})

out_dir <- file.path("fixtures", "r")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

write_json_fixture <- function(obj, name) {
  path <- file.path(out_dir, paste0(name, ".json"))
  jsonlite::write_json(obj, path, auto_unbox = TRUE, digits = NA, pretty = TRUE)
  cat(sprintf("wrote %s\n", path))
}

control <- survreg.control(rel.tolerance = 1e-13, maxiter = 200)
n <- nrow(lung)
weights <- 1 + seq_len(n) %% 3

# -- the responses ---------------------------------------------------------------------------------

visit <- 90
dead <- lung$status == 2
lo <- floor((lung$time - 1) / visit) * visit
code <- ifelse(!dead, 0, ifelse(seq_len(n) %% 4 == 0, 1, 3))
code[code == 3 & lo == 0 & seq_len(n) %% 3 == 0] <- 2
offset <- 100
lower <- ifelse(code == 3, lo, ifelse(code == 2, NA, lung$time)) - offset
upper <- ifelse(code == 3, lo + visit, ifelse(code == 0, NA, lung$time)) - offset
upper[code == 2] <- lo[code == 2] + visit - offset

cases <- list(
  right = list(
    response = Surv(lung$time, lung$status),
    y1 = lung$time, y2 = lung$time, code = lung$status - 1, weights = NULL
  ),
  shifted = list(
    response = Surv(lung$time - 200, lung$status),
    y1 = lung$time - 200, y2 = lung$time - 200, code = lung$status - 1, weights = weights
  ),
  interval = list(
    response = Surv(lower, upper, type = "interval2"),
    y1 = ifelse(code == 2, upper, lower), y2 = ifelse(code == 3, upper, NA), code = code,
    weights = NULL
  )
)

pred_newdata <- data.frame(age = c(50, 70, 60), sex = c(1, 2, 1))
pred_p <- c(0.1, 0.25, 0.5, 0.75, 0.9)
pred_times <- c(100, 365, 730)
tau <- 365
# E[W], the mean of the standard error: the minimum extreme value has mean -0.5772 (digamma(1)).
error_mean <- c(extreme = digamma(1), logistic = 0, gaussian = 0)

# -- the fits --------------------------------------------------------------------------------------

location_fit <- function(case, dist) {
  y <- case$response
  m <- if (is.null(case$weights)) {
    survreg(y ~ age + sex, data = lung, dist = dist, control = control, x = TRUE)
  } else {
    w <- case$weights
    survreg(y ~ age + sex, data = lung, weights = w, dist = dist, control = control, x = TRUE)
  }
  ncoef <- length(m$coef)
  se <- sqrt(diag(m$var))
  x <- cbind(1, pred_newdata$age, pred_newdata$sex)
  theta <- c(m$coef, log(m$scale))
  unpack <- function(par) {
    list(eta = drop(x %*% par[seq_len(ncoef)]), scale = exp(par[ncoef + 1]))
  }
  survival_of <- function(par, t) {
    u <- unpack(par)
    outer(u$eta, t, function(e, tt) {
      1 - psurvreg(tt, mean = e, scale = u$scale, distribution = dist)
    })
  }
  survival_at <- function(par) c(survival_of(par, pred_times))
  mean_at <- function(par) {
    u <- unpack(par)
    u$eta + u$scale * error_mean[[dist]]
  }
  rmst_at <- function(par) {
    vapply(seq_len(nrow(x)), function(i) {
      integrate(function(t) survival_of(par, t)[i, ], 0, tau, rel.tol = 1e-12)$value
    }, numeric(1))
  }
  delta_se <- function(value) {
    g <- numDeriv::jacobian(value, theta)
    sqrt(pmax(rowSums((g %*% m$var) * g), 0))
  }

  pred_q <- as.matrix(predict(m, pred_newdata, type = "quantile", p = pred_p))
  pred_q_se <- as.matrix(
    predict(m, pred_newdata, type = "quantile", p = pred_p, se.fit = TRUE)$se.fit
  )
  dimnames(pred_q) <- dimnames(pred_q_se) <- NULL

  # survreg's residuals, with the exact saturated fit of an interval-censored row under the
  # extreme-value error and the right sign of its scale score.
  deviance <- unname(residuals(m, "deviance"))
  response <- unname(residuals(m, "response"))
  deriv <- residuals(m, "matrix")
  g <- unname(deriv[, "g"])
  best <- deviance^2 / 2 + g
  center <- response + m$linear.predictors
  rows <- case$code == 3
  if (dist == "extreme" && any(rows)) {
    width <- (case$y2[rows] - case$y1[rows]) / m$scale
    temp <- width / expm1(width)
    best[rows] <- -temp + log(-expm1(-width))
    center[rows] <- case$y1[rows] - m$scale * log(temp)
  }
  ds <- ifelse(rows, -deriv[, "ds"], deriv[, "ds"])
  w <- if (is.null(case$weights)) rep(1, n) else case$weights
  score <- cbind(deriv[, "dg"] * m$x, ds) * w
  dfbeta <- unname(score %*% m$var)

  shape <- c(nrow(x), length(pred_times))
  list(
    dist = dist,
    terms = names(m$coef),
    coef = unname(m$coef),
    coef_se = unname(se[seq_len(ncoef)]),
    scale = unname(m$scale),
    log_scale_se = unname(se[ncoef + 1]),
    vcov = unname(m$var),
    loglik = m$loglik[2],
    null_loglik = m$loglik[1],
    n = length(m$linear.predictors),
    pred_quantile = pred_q,
    pred_quantile_se = pred_q_se,
    pred_survival = matrix(survival_at(theta), shape[1], shape[2]),
    pred_survival_se = matrix(delta_se(survival_at), shape[1], shape[2]),
    mean = mean_at(theta),
    mean_se = delta_se(mean_at),
    rmst = rmst_at(theta),
    rmst_se = delta_se(rmst_at),
    response = response,
    deviance = deviance,
    deviance_corrected = sign(deviance) * sqrt(pmax(2 * (best - g), 0)),
    response_corrected = unname(center - m$linear.predictors),
    dfbeta_corrected = dfbeta
  )
}

fits <- list()
for (kind in names(cases)) {
  for (dist in c("extreme", "logistic", "gaussian")) {
    fits[[length(fits) + 1L]] <- c(list(case = kind), location_fit(cases[[kind]], dist))
  }
}

write_json_fixture(
  list(
    data = list(
      age = lung$age,
      sex = lung$sex,
      time = lung$time,
      status = lung$status,
      weights = weights,
      interval_lower = lower,
      interval_upper = upper
    ),
    pred_newdata = as.list(pred_newdata),
    pred_p = pred_p,
    pred_times = pred_times,
    tau = tau,
    fits = fits
  ),
  "aft_location"
)
