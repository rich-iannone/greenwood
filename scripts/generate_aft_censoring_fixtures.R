#!/usr/bin/env Rscript
# Generate the R-parity fixtures for AFT and parametric fits to left- and interval-censored
# responses.
#
# Both responses are built from lung. The interval-censored one has visits every 90 days: a death
# is known only to lie between the visits on either side of it, except that every fourth row keeps
# its exact time, and a death before the first visit is left-censored at that visit. Censored rows
# stay right-censored. The left-censored one hides every time up to 150 days: those rows are
# left-censored at 150, and the rest are exact.
#
# The Weibull, exponential, log-normal, and log-logistic fits come from survreg, with a tight
# tolerance. The generalized gamma comes from flexsurv's dgengamma() and pgengamma(), maximized by
# Newton-Raphson with numDeriv's derivatives, as in scripts/generate_gengamma_fixture.R.
#
# survreg's saturated log-likelihood for an interval-censored row under the extreme-value error
# (the Weibull and the exponential) is off, and so is its center for the response residual when
# the scale isn't 1. The `deviance_corrected` and `response_corrected` values use the exact ones,
# -temp + log(1 - exp(-w)) and y1 - sigma * log(temp), with w = (y2 - y1) / sigma and
# temp = w / (exp(w) - 1). survreg's score for the log scale also has the wrong sign on
# interval-censored rows, which carries into its dfbeta and dfbetas, so `dfbeta_corrected` and
# `dfbetas_corrected` flip it back. The corrected values equal survreg's on every other row and
# distribution.
#
# Run from the repo root:
#   Rscript scripts/generate_aft_censoring_fixtures.R

suppressPackageStartupMessages({
  library(survival)
  library(flexsurv)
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

# -- the responses ---------------------------------------------------------------------------------

n <- nrow(lung)
visit <- 90
dead <- lung$status == 2
lo <- floor((lung$time - 1) / visit) * visit
hi <- lo + visit
interval_code <- ifelse(!dead, 0, ifelse(seq_len(n) %% 4 == 0, 1, ifelse(lo == 0, 2, 3)))
interval_time1 <- ifelse(
  interval_code == 3, lo, ifelse(interval_code == 2, hi, lung$time)
)
interval_time2 <- ifelse(interval_code == 3, hi, NA)

left_time <- pmax(lung$time, 150)
left_status <- as.integer(lung$time > 150)

responses <- list(
  interval = Surv(interval_time1, interval_time2, interval_code, type = "interval"),
  left = Surv(left_time, left_status, type = "left")
)
# Each row's log bounds and code (0 right, 1 exact, 2 left, 3 interval), for the residuals.
bounds <- list(
  interval = list(y1 = log(interval_time1), y2 = log(interval_time2), code = interval_code),
  left = list(y1 = log(left_time), y2 = rep(NA, n), code = ifelse(left_status == 1, 1, 2))
)

write_json_fixture(
  list(
    age = lung$age,
    sex = lung$sex,
    interval_time1 = interval_time1,
    interval_time2 = interval_time2,
    interval_code = interval_code,
    left_time = left_time,
    left_status = left_status
  ),
  "aft_censored_data"
)

# -- survreg fits ----------------------------------------------------------------------------------

control <- survreg.control(rel.tolerance = 1e-13, maxiter = 200)
pred_newdata <- data.frame(age = c(50, 70, 60), sex = c(1, 2, 1))
pred_p <- c(0.1, 0.25, 0.5, 0.75, 0.9)
pred_times <- c(100, 365, 730)
tau <- 365

# Survival at pred_times and the restricted mean to tau, with standard errors by the delta method:
# numDeriv's gradient in (coefficients, log scale) and survreg's variance. Matrices have a row per
# subject.
survival_parts <- function(m, dist) {
  x <- cbind(1, pred_newdata$age, pred_newdata$sex)
  ncoef <- length(m$coef)
  theta <- c(m$coef, if (dist != "exponential") log(m$scale))
  survival_of <- function(par, t) {
    eta <- drop(x %*% par[seq_len(ncoef)])
    scale <- if (dist == "exponential") 1 else exp(par[ncoef + 1])
    outer(eta, t, function(e, tt) 1 - psurvreg(tt, mean = e, scale = scale, distribution = dist))
  }
  survival_at <- function(par) c(survival_of(par, pred_times))
  rmst_at <- function(par) {
    vapply(seq_len(nrow(x)), function(i) {
      integrate(function(t) survival_of(par, t)[i, ], 0, tau, rel.tol = 1e-12)$value
    }, numeric(1))
  }
  delta_se <- function(value) {
    g <- numDeriv::jacobian(value, theta)
    sqrt(pmax(rowSums((g %*% m$var) * g), 0))
  }
  shape <- c(nrow(x), length(pred_times))
  list(
    pred_times = pred_times,
    pred_survival = matrix(survival_at(theta), shape[1], shape[2]),
    pred_survival_se = matrix(delta_se(survival_at), shape[1], shape[2]),
    tau = tau,
    rmst = rmst_at(theta),
    rmst_se = delta_se(rmst_at)
  )
}

# survreg's deviance, response, and dfbeta residuals, with the exact saturated fit of an
# interval-censored row under the extreme-value error and the right sign of its scale score.
corrected_residuals <- function(m, kind, dist) {
  b <- bounds[[kind]]
  deviance <- unname(residuals(m, "deviance"))
  response <- unname(residuals(m, "response"))
  g <- unname(residuals(m, "matrix")[, "g"])
  best <- deviance^2 / 2 + g
  center <- log(response + exp(m$linear.predictors))
  if (dist %in% c("weibull", "exponential")) {
    rows <- b$code == 3
    w <- (b$y2[rows] - b$y1[rows]) / m$scale
    temp <- w / expm1(w)
    best[rows] <- -temp + log(-expm1(-w))
    center[rows] <- b$y1[rows] - m$scale * log(temp)
  }
  # survreg's score for the log scale has the wrong sign on interval-censored rows: it's
  # (z2 f(z2) - z1 f(z1)) / (S(z1) - S(z2)), the negative of the derivative.
  deriv <- residuals(m, "matrix")
  score <- deriv[, "dg"] * m$x
  if (dist != "exponential") {
    ds <- ifelse(b$code == 3, -deriv[, "ds"], deriv[, "ds"])
    score <- cbind(score, ds)
  }
  dfbeta <- unname(score %*% m$var)
  list(
    deviance_corrected = sign(deviance) * sqrt(pmax(2 * (best - g), 0)),
    response_corrected = exp(center) - exp(m$linear.predictors),
    dfbeta_corrected = dfbeta,
    dfbetas_corrected = dfbeta * rep(1 / sqrt(diag(m$var)), each = nrow(dfbeta))
  )
}

censored_fit <- function(kind, dist) {
  y <- responses[[kind]]
  m <- survreg(y ~ age + sex, data = lung, dist = dist, control = control, x = TRUE, y = TRUE)
  se <- sqrt(diag(m$var))
  ncoef <- length(m$coef)
  pred_q <- as.matrix(predict(m, pred_newdata, type = "quantile", p = pred_p))
  dimnames(pred_q) <- NULL
  pred_q_se <- as.matrix(
    predict(m, pred_newdata, type = "quantile", p = pred_p, se.fit = TRUE)$se.fit
  )
  dimnames(pred_q_se) <- NULL
  dfbeta <- residuals(m, "dfbeta")
  dfbetas <- residuals(m, "dfbetas")
  dimnames(dfbeta) <- dimnames(dfbetas) <- NULL
  c(
    list(
      dist = dist,
      terms = names(m$coef),
      coef = unname(m$coef),
      coef_se = unname(se[seq_len(ncoef)]),
      scale = unname(m$scale),
      log_scale_se = if (dist == "exponential") NA else unname(se[ncoef + 1]),
      vcov = unname(m$var),
      loglik = m$loglik[2],
      null_loglik = m$loglik[1],
      n = length(m$linear.predictors),
      pred_newdata = as.list(pred_newdata),
      pred_p = pred_p,
      pred_quantile = pred_q,
      pred_quantile_se = pred_q_se,
      response = unname(residuals(m, "response")),
      deviance = unname(residuals(m, "deviance")),
      dfbeta = dfbeta,
      dfbetas = dfbetas
    ),
    corrected_residuals(m, kind, dist),
    survival_parts(m, dist)
  )
}

# Intercept-only fits, for parametric().
censored_null_fit <- function(kind, dist) {
  y <- responses[[kind]]
  m <- survreg(y ~ 1, dist = dist, control = control)
  se <- sqrt(diag(m$var))
  list(
    mu = unname(m$coef[1]),
    mu_se = unname(se[1]),
    scale = unname(m$scale),
    log_scale_se = if (dist == "exponential") NA else unname(se[2]),
    vcov = unname(m$var),
    loglik = m$loglik[2],
    n = n
  )
}

for (d in c("weibull", "exponential", "lognormal", "loglogistic")) {
  write_json_fixture(
    list(interval = censored_fit("interval", d), left = censored_fit("left", d)),
    paste0("aft_censored_", d)
  )
  write_json_fixture(
    list(interval = censored_null_fit("interval", d), left = censored_null_fit("left", d)),
    paste0("parametric_censored_", d)
  )
}

# -- the generalized gamma -------------------------------------------------------------------------

x <- cbind("(Intercept)" = 1, age = lung$age, sex = lung$sex)
p <- ncol(x)

# The log of the probability between two times, from whichever tail is smaller there.
gengamma_between <- function(t1, t2, mu, sigma, Q) {
  upper <- log(t1) > mu
  p <- pgengamma(t1, mu, sigma, Q, lower.tail = !upper) -
    pgengamma(t2, mu, sigma, Q, lower.tail = !upper)
  log(pmax(if (upper) p else -p, 0))
}

# Each row's log-likelihood on the time scale, with its location `mu`.
gengamma_rows <- function(mu, sigma, Q, b) {
  t1 <- exp(b$y1)
  t2 <- exp(b$y2)
  vapply(seq_len(n), function(i) {
    switch(as.character(b$code[i]),
      "0" = pgengamma(t1[i], mu[i], sigma, Q, lower.tail = FALSE, log.p = TRUE),
      "1" = dgengamma(t1[i], mu[i], sigma, Q, log = TRUE),
      "2" = pgengamma(t1[i], mu[i], sigma, Q, log.p = TRUE),
      "3" = gengamma_between(t1[i], t2[i], mu[i], sigma, Q)
    )
  }, numeric(1))
}

gengamma_fit <- function(kind) {
  b <- bounds[[kind]]
  y <- responses[[kind]]
  row_loglik <- function(par) {
    gengamma_rows(drop(x %*% par[seq_len(p)]), exp(par[p + 1L]), par[p + 2L], b)
  }
  loglik <- function(par) sum(row_loglik(par))
  # Start from the better of the Weibull (Q = 1) and the log-normal (Q near 0), then take a
  # quasi-Newton search and Newton-Raphson steps on numDeriv's derivatives.
  starts <- Map(function(d, q) {
    m <- survreg(y ~ age + sex, data = lung, dist = d, control = control)
    c(unname(m$coef), log(m$scale), q)
  }, c("weibull", "lognormal"), c(1, 0.05))
  start <- starts[[which.max(vapply(starts, loglik, numeric(1)))]]
  theta <- stats::optim(
    start, loglik,
    method = "BFGS", control = list(fnscale = -1, maxit = 1000, reltol = 1e-14)
  )$par
  for (i in 1:40) {
    step <- solve(numDeriv::hessian(loglik, theta), numDeriv::grad(loglik, theta))
    theta <- theta - step
    if (max(abs(step)) < 1e-10) break
  }
  info <- -numDeriv::hessian(loglik, theta)
  v <- solve((info + t(info)) / 2)
  sigma <- exp(theta[p + 1L])
  Q <- theta[p + 2L]
  mu <- drop(x %*% theta[seq_len(p)])

  # The saturated fit of each row: the largest log-likelihood over its location. It's 0 for
  # right- and left-censored rows, at z = 0 for exact ones, and found numerically for intervals.
  g <- row_loglik(theta)
  best <- vapply(seq_len(n), function(i) {
    if (b$code[i] %in% c(0, 2)) {
      return(0)
    }
    if (b$code[i] == 1) {
      return(dgengamma(exp(b$y1[i]), b$y1[i], sigma, Q, log = TRUE))
    }
    row <- function(m) gengamma_between(exp(b$y1[i]), exp(b$y2[i]), m, sigma, Q)
    stats::optimize(
      row, c(b$y1[i] - 5 * sigma, b$y2[i] + 5 * sigma),
      maximum = TRUE, tol = 1e-12
    )$objective
  }, numeric(1))
  # The sign is that of the change in location that would raise the row's log-likelihood.
  d_mu <- vapply(seq_len(n), function(i) {
    numDeriv::grad(function(m) {
      mu_i <- mu
      mu_i[i] <- m
      gengamma_rows(mu_i, sigma, Q, b)[i]
    }, mu[i])
  }, numeric(1))
  score <- numDeriv::jacobian(row_loglik, theta)

  nested <- lapply(c("weibull", "lognormal", "exponential"), function(d) {
    m <- survreg(y ~ age + sex, data = lung, dist = d, control = control)
    df <- if (d == "exponential") 2L else 1L
    lr <- 2 * (loglik(theta) - m$loglik[2])
    list(
      dist = d,
      loglik = m$loglik[2],
      aic = -2 * m$loglik[2] + 2 * (length(m$coefficients) + (d != "exponential")),
      lr_statistic = lr,
      df = df,
      p_value = pchisq(lr, df, lower.tail = FALSE)
    )
  })

  newdata <- cbind(1, pred_newdata$age, pred_newdata$sex)
  pred_mu <- drop(newdata %*% theta[seq_len(p)])
  list(
    dist = "gengamma",
    reference = sprintf("flexsurv %s, maximized with numDeriv", packageVersion("flexsurv")),
    terms = colnames(x),
    coef = theta[seq_len(p)],
    coef_se = sqrt(diag(v))[seq_len(p)],
    scale = sigma,
    log_scale_se = sqrt(v[p + 1L, p + 1L]),
    Q = Q,
    Q_se = sqrt(v[p + 2L, p + 2L]),
    vcov = unname(v),
    loglik = loglik(theta),
    n = n,
    pred_newdata = as.list(pred_newdata),
    pred_times = pred_times,
    pred_survival = t(vapply(pred_mu, function(m) {
      pgengamma(pred_times, m, sigma, Q, lower.tail = FALSE)
    }, numeric(length(pred_times)))),
    deviance = sign(d_mu) * sqrt(pmax(2 * (best - g), 0)),
    score = unname(score),
    dfbeta = unname(score %*% v),
    nested = nested
  )
}

write_json_fixture(
  list(interval = gengamma_fit("interval"), left = gengamma_fit("left")),
  "aft_censored_gengamma"
)
