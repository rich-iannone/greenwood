#!/usr/bin/env Rscript
# Generate the R-parity fixture for Tobit regression: a linear model for a response censored below
# a lower limit, above an upper limit, or both.
#
# The fits come from survreg with the Gaussian and logistic distributions on the response itself
# (no log), with a tight tolerance. The Gaussian fits are checked against censReg, which maximizes
# the same likelihood with maxLik. The censored means of the predictions are integrals of the
# censored distribution, computed here with integrate().
#
# The cases are:
#   * camis: the 20-row example of the CAMIS project's Tobit page, left-censored at 8. The
#     published results are an ARMB estimate of 1.8225 (std. error 0.8061), and log(sigma) 0.5491.
#   * camis_null: the same data with only an intercept.
#   * sim_both: 120 simulated rows with a two-level arm and a continuous x, censored below 8 and
#     above 13, fit with the Gaussian and the logistic errors.
#   * sim_weights: the same rows with case weights 1, 2, 3, 1, 2, 3, ...
#   * sim_right: the latent responses censored above 12 only.
#
# Run from the repo root:
#   Rscript scripts/generate_tobit_fixtures.R

suppressPackageStartupMessages({
  library(survival)
  if (!requireNamespace("jsonlite", quietly = TRUE)) {
    stop("jsonlite is required: install.packages('jsonlite')")
  }
  if (!requireNamespace("censReg", quietly = TRUE)) {
    stop("censReg is required: install.packages('censReg')")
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

# The response as survreg's interval2 form: (NA, left] below, [right, NA) above, exact otherwise.
tobit_surv <- function(y, left, right) {
  lower <- ifelse(y <= left, NA, ifelse(y >= right, right, y))
  upper <- ifelse(y <= left, left, ifelse(y >= right, NA, y))
  Surv(lower, upper, type = "interval2")
}

# The mean of the observed (censored) response at linear predictor mu.
censored_mean <- function(mu, sigma, left, right, dist) {
  pdist <- if (dist == "gaussian") pnorm else plogis
  ddist <- if (dist == "gaussian") dnorm else dlogis
  vapply(mu, function(m) {
    below <- if (is.finite(left)) left * pdist((left - m) / sigma) else 0
    above <- if (is.finite(right)) right * (1 - pdist((right - m) / sigma)) else 0
    inside <- integrate(
      function(y) y * ddist((y - m) / sigma) / sigma,
      lower = left, upper = right, rel.tol = 1e-13, subdivisions = 1000L
    )$value
    below + above + inside
  }, numeric(1))
}

summarize_fit <- function(m, y, left, right, dist, newdata = NULL) {
  p <- length(m$coefficients)
  se <- sqrt(diag(m$var))[seq_len(p)]
  z <- m$coefficients / se
  q <- qnorm(0.975)
  out <- list(
    terms = names(m$coefficients),
    coef = unname(m$coefficients),
    std_error = unname(se),
    statistic = unname(z),
    p_value = unname(2 * pnorm(-abs(z))),
    conf_low = unname(m$coefficients - q * se),
    conf_high = unname(m$coefficients + q * se),
    scale = m$scale,
    log_scale = log(m$scale),
    log_scale_se = sqrt(m$var[p + 1L, p + 1L]),
    vcov = unname(m$var),
    loglik = m$loglik[2L],
    n = length(y),
    n_left = sum(y <= left),
    n_right = sum(y >= right),
    n_uncensored = sum(y > left & y < right),
    lp = unname(m$linear.predictors)
  )
  if (!is.null(newdata)) {
    lp <- unname(predict(m, newdata = newdata, type = "lp"))
    out$predict_lp <- lp
    out$predict_mean <- censored_mean(lp, m$scale, left, right, dist)
  }
  out$fitted_mean <- censored_mean(out$lp, m$scale, left, right, dist)
  out
}

# censReg's estimates of the same Gaussian fit, with log(sigma) last.
censreg_fit <- function(formula, data, left, right) {
  r <- censReg::censReg(formula, left = left, right = right, data = data)
  list(
    coef = unname(coef(r)),
    std_error = unname(sqrt(diag(vcov(r)))),
    loglik = as.numeric(logLik(r))
  )
}

# -- camis -----------------------------------------------------------------------------------------

camis <- data.frame(
  ARM = rep(c("A", "B"), each = 10),
  Y = c(
    8.0, 8.0, 8.0, 8.0, 8.9, 9.5, 9.9, 10.3, 11.0, 11.2,
    8.0, 9.2, 9.9, 10.0, 10.6, 10.6, 11.3, 11.8, 12.9, 13.0
  )
)
camis$y_surv <- tobit_surv(camis$Y, 8, Inf)

camis_fit <- survreg(y_surv ~ ARM, data = camis, dist = "gaussian", control = control)
camis_case <- summarize_fit(
  camis_fit, camis$Y, 8, Inf, "gaussian",
  newdata = data.frame(ARM = c("A", "B"))
)
camis_case$censreg <- censreg_fit(Y ~ ARM, camis, 8, Inf)

camis_null_fit <- survreg(y_surv ~ 1, data = camis, dist = "gaussian", control = control)
camis_null <- summarize_fit(camis_null_fit, camis$Y, 8, Inf, "gaussian")
camis_null$censreg <- censreg_fit(Y ~ 1, camis, 8, Inf)

# -- simulated -------------------------------------------------------------------------------------

set.seed(11)
n <- 120
arm <- rep(c("A", "B"), length.out = n)
x <- round(rnorm(n), 3)
latent <- round(9 + 1.5 * (arm == "B") + 0.8 * x + rnorm(n, sd = 2), 2)
y_both <- pmin(pmax(latent, 8), 13)
y_right <- pmin(latent, 12)
w <- rep(c(1, 2, 3), length.out = n)
sim <- data.frame(arm = arm, x = x, y_both = y_both, y_right = y_right, w = w)
sim$s_both <- tobit_surv(y_both, 8, 13)
sim$s_right <- tobit_surv(y_right, -Inf, 12)
newdata <- data.frame(arm = c("A", "B", "A"), x = c(-1, 0, 1.5))

sim_both <- list()
for (dist in c("gaussian", "logistic")) {
  m <- survreg(s_both ~ arm + x, data = sim, dist = dist, control = control)
  sim_both[[dist]] <- summarize_fit(m, y_both, 8, 13, dist, newdata = newdata)
}
sim_both$gaussian$censreg <- censreg_fit(y_both ~ arm + x, sim, 8, 13)

m <- survreg(s_both ~ arm + x, data = sim, weights = w, dist = "gaussian", control = control)
sim_weights <- summarize_fit(m, y_both, 8, 13, "gaussian")
sim_weights$n_weighted <- sum(w)

m <- survreg(s_right ~ arm + x, data = sim, dist = "gaussian", control = control)
sim_right <- summarize_fit(m, y_right, -Inf, 12, "gaussian", newdata = newdata)
sim_right$censreg <- censreg_fit(y_right ~ arm + x, sim, -Inf, 12)

write_json_fixture(
  list(
    camis_data = list(ARM = camis$ARM, Y = camis$Y),
    camis = camis_case,
    camis_null = camis_null,
    sim_data = list(arm = arm, x = x, y_both = y_both, y_right = y_right, w = w),
    newdata = list(arm = newdata$arm, x = newdata$x),
    sim_both = sim_both,
    sim_weights = sim_weights,
    sim_right = sim_right
  ),
  "tobit"
)
