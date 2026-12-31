#!/usr/bin/env Rscript
# Generate the R-parity fixture for the discrete-time survival model.
#
# The lung times are grouped into quarters of a year (91.3125 days), with follow-up ending after
# the eighth: a time past it is censored at 8. Each subject is expanded to one row per quarter at
# risk, with an event indicator that is 1 only in the quarter of a death, and glm() fits the
# binomial model with one intercept per quarter and the covariates. A subject censored in a
# quarter is counted as surviving it. With delayed entry, a subject entering after quarter `e` is
# at risk from quarter e + 1.
#
# The variance is the inverse expected information at the estimates. The hazard predictions have
# limits on the link scale. Survival is the running product of 1 - hazard, its standard error
# comes from the delta method, and its limits are built on the scale of log(-log(survival)).
#
# Run from the repo root:
#   Rscript scripts/generate_discrete_time_fixture.R

suppressPackageStartupMessages({
  library(survival)
  if (!requireNamespace("jsonlite", quietly = TRUE)) {
    stop("jsonlite is required: install.packages('jsonlite')")
  }
})

out_dir <- file.path("fixtures", "r")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

z <- qnorm(0.975)
last <- 8

d <- lung
d$quarter <- pmin(ceiling(d$time / 91.3125), last)
d$dead <- as.numeric(d$status == 2 & ceiling(d$time / 91.3125) <= last)
d$w <- 1 + seq_len(nrow(d)) %% 3
d$entry <- ifelse(d$age > 65, 1, 0)
d$entry <- pmin(d$entry, d$quarter - 1)

newdata <- data.frame(age = c(50, 70), sex = c(1, 2), ph.ecog = c(0, 2))

expand <- function(d, entry, covariates) {
  rows <- lapply(seq_len(nrow(d)), function(i) {
    period <- seq.int(entry[i] + 1, d$quarter[i])
    out <- data.frame(
      period = period,
      y = as.numeric(period == d$quarter[i] & d$dead[i] == 1),
      w = d$w[i]
    )
    out[covariates] <- d[i, covariates]
    out
  })
  long <- do.call(rbind, rows)
  long$period <- factor(long$period, levels = seq_len(last))
  long
}

case <- function(name, link, covariates, weighted = FALSE, delayed = FALSE) {
  data <- d[stats::complete.cases(d[covariates]), ]
  entry <- if (delayed) data$entry else rep(0, nrow(data))
  if (!weighted) {
    data$w <- 1
  }
  long <- expand(data, entry, covariates)
  rhs <- paste(c("0", "period", covariates), collapse = " + ")
  control <- glm.control(epsilon = 1e-14, maxit = 100)
  family <- binomial(link = link)
  # glm() stops on the change in deviance, so refit from its estimates to settle them.
  fit <- glm(as.formula(paste("y ~", rhs)), family = family, data = long, weights = w,
    control = control)
  for (i in 1:3) {
    fit <- glm(formula(fit), family = family, data = long, weights = w, start = coef(fit),
      control = control)
  }
  # The inverse expected information at the estimates, where vcov() uses the weights of the
  # last iteration.
  x_fit <- model.matrix(fit)
  eta_fit <- drop(x_fit %*% coef(fit))
  info_w <- long$w * family$mu.eta(eta_fit)^2 / family$variance(family$linkinv(eta_fit))
  v <- solve(crossprod(x_fit * info_w, x_fit))
  null <- glm(y ~ 0 + period, family = family, data = long, weights = w, control = control)
  loglik <- function(f) {
    mu <- fitted(f)
    sum(long$w * (long$y * log(mu) + (1 - long$y) * log1p(-mu)))
  }
  beta <- coef(fit)
  se <- sqrt(diag(v))
  k <- seq_len(last)

  # The hazards and survival of the newdata subjects in every quarter.
  grid <- newdata[rep(seq_len(nrow(newdata)), each = last), covariates, drop = FALSE]
  grid$period <- factor(rep(k, nrow(newdata)), levels = k)
  x <- model.matrix(delete.response(terms(fit)), grid)
  eta <- drop(x %*% coef(fit))
  eta_se <- sqrt(rowSums((x %*% v) * x))
  hazard <- family$linkinv(eta)
  # d log(1 - hazard) / d eta, for each row.
  slope <- if (link == "logit") -hazard else -exp(eta)
  subject <- rep(seq_len(nrow(newdata)), each = last)
  survival <- surv_se <- numeric(length(eta))
  for (i in seq_len(nrow(newdata))) {
    rows <- which(subject == i)
    log_s <- cumsum(log1p(-hazard[rows]))
    gradient <- apply(x[rows, , drop = FALSE] * slope[rows], 2L, cumsum)
    se_log_s <- sqrt(rowSums((gradient %*% v) * gradient))
    survival[rows] <- exp(log_s)
    surv_se[rows] <- se_log_s
  }
  cumhaz <- -log(survival)
  se_log_h <- surv_se / cumhaz

  list(
    name = name,
    link = link,
    covariates = covariates,
    weighted = weighted,
    delayed = delayed,
    n = nrow(data),
    n_rows = nrow(long),
    coef = unname(beta[covariates]),
    std_error = unname(se[covariates]),
    intercept = unname(beta[paste0("period", k)]),
    intercept_se = unname(se[paste0("period", k)]),
    loglik = loglik(fit),
    loglik_null = loglik(null),
    hazard = list(
      estimate = hazard,
      std_error = family$mu.eta(eta) * eta_se,
      conf_low = family$linkinv(eta - z * eta_se),
      conf_high = family$linkinv(eta + z * eta_se)
    ),
    survival = list(
      estimate = survival,
      std_error = survival * surv_se,
      conf_low = exp(-exp(log(cumhaz) + z * se_log_h)),
      conf_high = exp(-exp(log(cumhaz) - z * se_log_h))
    )
  )
}

fixture <- list(
  quarter_days = 91.3125,
  last_quarter = last,
  conf_level = 0.95,
  newdata = newdata,
  cases = list(
    case("logit", "logit", c("age", "sex", "ph.ecog")),
    case("cloglog_weighted", "cloglog", c("age", "sex", "ph.ecog"), weighted = TRUE),
    case("logit_delayed", "logit", c("age", "sex"), delayed = TRUE)
  )
)

path <- file.path(out_dir, "discrete_time_lung.json")
jsonlite::write_json(fixture, path, auto_unbox = TRUE, digits = NA, pretty = TRUE)
cat(sprintf("wrote %s\n", path))
