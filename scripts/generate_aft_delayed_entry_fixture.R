#!/usr/bin/env Rscript
# Generate the R-parity fixture for AFT and parametric fits with delayed entry (left truncation).
#
# The response is built from lung: four rows in five enter follow-up late, at
# floor(time * (row %% 5) / 10), and every row's likelihood is conditioned on surviving to its
# entry time. survreg doesn't take a counting-process response, so each fit maximizes the
# conditional likelihood directly: survreg's dsurvreg() and psurvreg() for the Weibull,
# exponential, log-normal, and log-logistic, and flexsurv's dgengamma() and pgengamma() for the
# generalized gamma, each divided by the survival at the entry time. Newton-Raphson on numDeriv's
# derivatives takes the estimates to full precision. flexsurvreg() fits the same likelihood, and
# its estimates start each fit. Its log-likelihood is checked against the fit's, loosely, since
# its optimizer stops a little short of the maximum (by about 0.01 for the generalized gamma).
#
# A weighted Weibull fit (for the R package, whose aft() takes case weights) and the intercept-only
# fits (for parametric()) come from the same likelihood.
#
# Run from the repo root:
#   Rscript scripts/generate_aft_delayed_entry_fixture.R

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

# -- the response ----------------------------------------------------------------------------------

n <- nrow(lung)
time <- lung$time
event <- as.numeric(lung$status == 2)
entry <- floor(time * (seq_len(n) %% 5) / 10)
weights <- 1 + (seq_len(n) %% 3) / 2
late <- entry > 0

# -- the likelihood --------------------------------------------------------------------------------

# Each row's log density (for an event) or log survival (censored) at its time, and its log
# survival at entry, for locations `mu` on the log-time scale.
row_parts <- function(dist, mu, sigma, Q) {
  if (dist == "gengamma") {
    log_f <- dgengamma(time, mu, sigma, Q, log = TRUE)
    log_s <- pgengamma(time, mu, sigma, Q, lower.tail = FALSE, log.p = TRUE)
    log_s0 <- numeric(n)
    log_s0[late] <- pgengamma(entry[late], mu[late], sigma, Q, lower.tail = FALSE, log.p = TRUE)
  } else {
    log_f <- log(dsurvreg(time, mu, sigma, dist))
    log_s <- log(1 - psurvreg(time, mu, sigma, dist))
    log_s0 <- numeric(n)
    log_s0[late] <- log(1 - psurvreg(entry[late], mu[late], sigma, dist))
  }
  list(log_f = log_f, log_s = log_s, log_s0 = log_s0)
}

# theta is (coefficients, log scale, Q), without the log scale for the exponential and without Q
# for every distribution but the generalized gamma.
unpack <- function(theta, dist, p) {
  list(
    beta = theta[seq_len(p)],
    sigma = if (dist == "exponential") 1 else exp(theta[p + 1L]),
    Q = if (dist == "gengamma") theta[p + 2L] else NA
  )
}

row_loglik_fn <- function(dist, x) {
  p <- ncol(x)
  function(theta) {
    par <- unpack(theta, dist, p)
    parts <- row_parts(dist, drop(x %*% par$beta), par$sigma, par$Q)
    ifelse(event == 1, parts$log_f, parts$log_s) - parts$log_s0
  }
}

newton <- function(loglik, theta) {
  for (i in 1:60) {
    step <- solve(numDeriv::hessian(loglik, theta), numDeriv::grad(loglik, theta))
    theta <- theta - step
    if (max(abs(step)) < 1e-11) break
  }
  theta
}

flexsurv_dist <- c(
  weibull = "weibull", exponential = "exp", lognormal = "lnorm", loglogistic = "llogis",
  gengamma = "gengamma"
)

# flexsurvreg's estimates on the (coefficients, log scale, Q) scale, the start for Newton-Raphson.
flexsurv_start <- function(dist, covariates) {
  formula <- if (covariates) {
    Surv(entry, time, event) ~ age + sex
  } else {
    Surv(entry, time, event) ~ 1
  }
  data <- data.frame(entry = entry, time = time, event = event, age = lung$age, sex = lung$sex)
  m <- flexsurvreg(formula, data = data, dist = flexsurv_dist[[dist]])
  b <- setNames(m$res[, "est"], rownames(m$res))
  beta <- if (covariates) unname(b[c("age", "sex")]) else numeric(0)
  # flexsurv puts the covariates on the log scale (or log mean) for every distribution but the
  # exponential, where they're on the log rate and so are the negated AFT coefficients.
  theta <- switch(dist,
    weibull = c(log(b[["scale"]]), beta, -log(b[["shape"]])),
    exponential = c(-log(b[["rate"]]), -beta),
    lognormal = c(b[["meanlog"]], beta, log(b[["sdlog"]])),
    loglogistic = c(log(b[["scale"]]), beta, -log(b[["shape"]])),
    gengamma = c(b[["mu"]], beta, log(b[["sigma"]]), b[["Q"]])
  )
  list(theta = unname(theta), loglik = m$loglik)
}

delayed_fit <- function(dist, covariates = TRUE, w = rep(1, n)) {
  x <- cbind("(Intercept)" = rep(1, n))
  if (covariates) {
    x <- cbind(x, age = lung$age, sex = lung$sex)
  }
  p <- ncol(x)
  row_loglik <- row_loglik_fn(dist, x)
  loglik <- function(theta) sum(w * row_loglik(theta))
  start <- flexsurv_start(dist, covariates)
  theta <- newton(loglik, start$theta)
  gap <- loglik(theta) - start$loglik
  if (all(w == 1) && (gap < -1e-8 || gap > 0.05)) {
    stop(sprintf("The %s fit's log-likelihood is far from flexsurvreg's.", dist))
  }
  info <- -numDeriv::hessian(loglik, theta)
  v <- solve((info + t(info)) / 2)
  par <- unpack(theta, dist, p)
  parts <- row_parts(dist, drop(x %*% par$beta), par$sigma, par$Q)
  cox_snell <- parts$log_s0 - parts$log_s
  score <- unname(w * numDeriv::jacobian(row_loglik, theta))
  list(
    dist = dist,
    terms = colnames(x),
    coef = par$beta,
    coef_se = sqrt(diag(v))[seq_len(p)],
    scale = par$sigma,
    log_scale_se = if (dist == "exponential") NA else sqrt(v[p + 1L, p + 1L]),
    Q = par$Q,
    Q_se = if (dist == "gengamma") sqrt(v[p + 2L, p + 2L]) else NA,
    vcov = unname(v),
    loglik = loglik(theta),
    flexsurv_loglik = start$loglik,
    n = n,
    n_event = sum(event),
    cox_snell = cox_snell,
    martingale = event - cox_snell,
    score = score,
    dfbeta = unname(score %*% v)
  )
}

dists <- c("weibull", "exponential", "lognormal", "loglogistic", "gengamma")
fits <- lapply(dists, function(d) {
  fit <- delayed_fit(d)
  if (d != "gengamma") {
    null <- delayed_fit(d, covariates = FALSE)
    fit$null_loglik <- null$loglik
    fit$intercept_only <- null[c("coef", "coef_se", "scale", "log_scale_se", "vcov", "loglik")]
  }
  fit
})
names(fits) <- dists

write_json_fixture(
  c(
    list(
      reference = sprintf(
        "survival %s and flexsurv %s, maximized with numDeriv",
        packageVersion("survival"), packageVersion("flexsurv")
      ),
      age = lung$age,
      sex = lung$sex,
      time = time,
      event = event,
      entry = entry,
      weights = weights
    ),
    fits,
    list(weighted_weibull = delayed_fit("weibull", w = weights))
  ),
  "aft_delayed_entry"
)
