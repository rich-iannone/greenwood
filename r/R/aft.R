# Accelerated failure time models: aft() and its methods, and the location-scale engine that
# parametric() shares. The numeric fixtures in fixtures/r/ (aft_*, predict_*) are replayed by
# tests/testthat/test-aft.R.

#' Accelerated failure time regression
#'
#' `aft()` fits a parametric accelerated failure time (AFT) model by maximum likelihood. The log of
#' the event time is modeled as \eqn{\log T = x^\top \beta + \sigma \varepsilon}, where the error
#' \eqn{\varepsilon} has a fixed distribution and \eqn{\sigma} is the scale. A coefficient
#' \eqn{\beta_j} multiplies every quantile of the survival time by \eqn{\exp(\beta_j)} for a
#' one-unit increase in its covariate, so \eqn{\exp(\beta_j)} is a time ratio.
#'
#' The distributions are the Weibull (an extreme-value error), the exponential (the Weibull with
#' \eqn{\sigma = 1}), the log-normal (a normal error), the log-logistic (a logistic error), and the
#' generalized gamma. The estimates come from Newton-Raphson iterations on
#' \eqn{(\beta, \log \sigma)}, halving the step whenever it lowers the likelihood, and the variance
#' is the inverse of the observed information on that scale. The log-likelihood is on the time
#' scale, so it's comparable across distributions and with other parametric models.
#'
#' The location-scale distributions model the time itself rather than its log:
#' \eqn{T = x^\top \beta + \sigma \varepsilon}, with an extreme-value (`"extreme"`), logistic
#' (`"logistic"`), or normal (`"gaussian"`) error. They're the Weibull, log-logistic, and
#' log-normal models with the log taken out, so the times can be 0 or negative, as with a
#' difference from a reference date. A coefficient is then a difference in time rather than the
#' log of a time ratio. An interval's lower bound can be 0 or negative too, so only a missing one
#' makes the row left-censored, and every row of a counting-process response is conditioned on
#' surviving past its start, whatever its value.
#'
#' The generalized gamma (Prentice's parameterization) has a third parameter, the shape \eqn{Q}.
#' With \eqn{k = Q^{-2}}, its error has the density
#' \eqn{|Q| k^k \exp(k (Q \varepsilon - e^{Q \varepsilon})) / \Gamma(k)}. It's the Weibull at
#' \eqn{Q = 1}, the exponential at \eqn{Q = 1} and \eqn{\sigma = 1}, and the log-normal in the
#' limit \eqn{Q \to 0}, so [test_distributions()] can test those simpler distributions against it.
#' Newton-Raphson starts from the best of the fits with \eqn{Q} fixed on a grid from -3 to 3 and
#' then moves \eqn{(\beta, \log \sigma, Q)} together. The derivatives in \eqn{Q} are numerical,
#' and those in the other parameters are exact.
#'
#' With `threshold = TRUE` the model has a third parameter, a threshold \eqn{\gamma \ge 0} below
#' which no events happen: \eqn{T = \gamma + T'}, where \eqn{T'} follows the AFT model. The
#' threshold is estimated by maximizing the profile likelihood over \eqn{0 \le \gamma < t_{(1)}},
#' the smallest observed time, and its variance comes from the observed information of all the
#' parameters. For some distributions the likelihood grows without bound as \eqn{\gamma} nears
#' \eqn{t_{(1)}}, and a warning says so when the estimate lands there.
#'
#' The response can be right-, left-, or interval-censored. An exact time contributes the density
#' to the likelihood, a right-censored one the survival, a left-censored one the probability of an
#' event before it, and an interval \eqn{(t_1, t_2]} the probability \eqn{S(t_1) - S(t_2)} between
#' its bounds. An interval with a lower bound of 0 or less is left-censored at its upper bound, and
#' one whose bounds are equal is an exact time. With `type = "interval2"`, a missing upper bound
#' makes the row right-censored and a missing lower bound makes it left-censored. With a threshold,
#' \eqn{t_{(1)}} is the smallest lower bound (or upper bound, for a left-censored row).
#'
#' A counting-process response, `Surv(start, stop, event)`, has delayed entry (left truncation): a
#' row comes under observation at its `start` time, so only subjects who survived that long could
#' be seen. Its likelihood is that of a right-censored row at `stop`, divided by the survival
#' \eqn{S(\mathrm{start})}. A subject followed over several rows, as with covariates that change
#' over time, gets the same fit as one row from its first start to its last stop. With a
#' threshold, a start time at or before \eqn{\gamma} is the same as no delay.
#'
#' @param formula A formula with a right-, left-, or interval-censored or counting-process [Surv()]
#'   response on the left and the covariates on the right, such as `Surv(time, status) ~ age + sex`,
#'   `Surv(lower, upper, type = "interval2") ~ age + sex`, or
#'   `Surv(entry, time, status) ~ age + sex`. Factors are coded with treatment contrasts, and an
#'   intercept is always included.
#' @param data A data frame holding the variables in `formula`.
#' @param weights Optional case weights, a column of `data` or a numeric vector.
#' @param subset An optional expression selecting the rows of `data` to use.
#' @param na.action What to do with rows that have missing values. The default drops them.
#' @param dist The error distribution: `"weibull"` (the default), `"exponential"`, `"lognormal"`,
#'   `"loglogistic"`, or `"gengamma"` (the generalized gamma) for the log of the time, or
#'   `"extreme"`, `"logistic"`, or `"gaussian"` for the time itself.
#' @param threshold Estimate a threshold (a third, location parameter). Not available for the
#'   generalized gamma or the location-scale distributions. The default is `FALSE`.
#' @param conf_level The confidence level, between 0 and 1. The default is `0.95`.
#' @param max_iter The largest number of Newton-Raphson iterations. The default is `50`.
#' @param tol The convergence tolerance: iterations stop once the log-likelihood changes by less
#'   than `tol` times its size. The default is `1e-10`.
#'
#' @return An `aft` object. Use [as.data.frame()] for the coefficient table, [coef()] and [vcov()]
#'   for the estimates and their variance, [predict()] for linear predictors, quantiles, survival
#'   curves, and means, and [residuals()] for diagnostics. [logLik()], [AIC()], [BIC()], and
#'   [nobs()] work as usual.
#'
#'   The object also holds `scale` (\eqn{\sigma}), `Q` (the generalized gamma's shape, `NULL` for
#'   the other distributions), `threshold` (\eqn{\gamma}, 0 without `threshold = TRUE`), `loglik`
#'   (the log-likelihood of the intercept-only model and of the fit), the likelihood ratio test
#'   `lr_test` (with `statistic`, `df`, and `p_value`), `n`, `n_event`, `iterations`, and
#'   `converged`. `vcov()` covers \eqn{\beta}, \eqn{\log \sigma} (except for the exponential),
#'   \eqn{Q} (for the generalized gamma), and \eqn{\gamma} (with `threshold = TRUE`).
#'
#' @examples
#' lung <- data.frame(
#'   time = c(306, 455, 1010, 210, 883, 1022, 310, 361, 218, 166, 170, 654, 728, 71, 567),
#'   status = c(2, 2, 1, 2, 2, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2),
#'   age = c(74, 68, 56, 57, 60, 74, 68, 71, 53, 61, 57, 68, 68, 60, 57),
#'   sex = c(1, 1, 1, 1, 1, 1, 2, 2, 1, 1, 1, 2, 2, 1, 1)
#' )
#'
#' fit <- aft(Surv(time, status) ~ age + sex, data = lung)
#' fit
#'
#' # Time ratios with confidence limits
#' as.data.frame(fit, exponentiate = TRUE)
#'
#' # A log-normal model, and the median survival time of two new subjects
#' fit_lognormal <- aft(Surv(time, status) ~ age + sex, data = lung, dist = "lognormal")
#' predict(fit_lognormal, newdata = data.frame(age = c(55, 70), sex = c(1, 2)), type = "quantile")
#'
#' # The generalized gamma, and tests of the distributions it nests
#' fit_gengamma <- aft(Surv(time, status) ~ age + sex, data = lung, dist = "gengamma")
#' test_distributions(fit_gengamma)
#'
#' # Deaths seen only at visits every 90 days, so each is known to lie between two visits
#' visit <- ifelse(lung$status == 2, floor((lung$time - 1) / 90) * 90, lung$time)
#' lung$lower <- visit
#' lung$upper <- ifelse(lung$status == 2, visit + 90, NA)
#' aft(Surv(lower, upper, type = "interval2") ~ age + sex, data = lung)
#'
#' # Subjects who came under observation some days after diagnosis
#' lung$entry <- c(0, 30, 120, 0, 60, 200, 0, 90, 0, 45, 0, 100, 300, 0, 150)
#' aft(Surv(entry, time, status) ~ age + sex, data = lung)
#'
#' # Days from a target date of one year, which are negative before it
#' lung$days <- lung$time - 365
#' aft(Surv(days, status) ~ age + sex, data = lung, dist = "gaussian")
#' @export
aft <- function(formula,
                data,
                weights,
                subset,
                na.action = stats::na.omit,
                dist = c(
                  "weibull", "exponential", "lognormal", "loglogistic", "gengamma", "extreme",
                  "logistic", "gaussian"
                ),
                threshold = FALSE,
                conf_level = 0.95,
                max_iter = 50,
                tol = 1e-10) {
  dist <- match.arg(dist)
  check_flag(threshold, "threshold")
  if (threshold && dist == "gengamma") {
    stop("`threshold = TRUE` isn't available for `dist = \"gengamma\"`.", call. = FALSE)
  }
  if (threshold && dist %in% names(AFT_LOCATION_ERRORS)) {
    stop(
      sprintf(
        "`threshold = TRUE` isn't available for `dist = \"%s\"`, %s",
        dist, "whose location already shifts the time."
      ),
      call. = FALSE
    )
  }
  check_conf_level(conf_level)
  check_number(max_iter, "max_iter", min = 1)
  check_number(tol, "tol", min = 0)
  frame <- gw_model_frame(
    match.call(expand.dots = FALSE), parent.frame(), formula, if (missing(data)) NULL else data
  )
  if (length(frame$strata) > 0L || !is.null(frame$cluster)) {
    stop("`aft()` doesn't support `strata()` or `cluster()` terms.", call. = FALSE)
  }
  if (!is.null(split_formula(formula, if (missing(data)) NULL else data)$offset)) {
    stop("`aft()` doesn't support `offset()` terms.", call. = FALSE)
  }
  design <- aft_design_matrix(frame)
  object <- aft_engine(
    design$x, frame$response, frame$weights, dist, threshold, max_iter, tol, "aft()"
  )
  object <- c(
    object,
    list(
      conf_level = conf_level,
      terms = design$terms,
      xlevels = design$xlevels,
      contrasts = design$contrasts,
      has_weights = frame$has_weights,
      n_dropped = frame$n_dropped,
      formula = formula,
      call = match.call()
    )
  )
  class(object) <- "aft"
  object
}

# The design matrix (with the intercept column) and what's needed to rebuild it for new data.
aft_design_matrix <- function(frame) {
  tt <- attr(frame$mf, "terms")
  mm <- stats::model.matrix(tt, frame$mf)
  if (ncol(mm) > 1L && qr(mm)$rank < ncol(mm)) {
    stop(
      "The covariates are collinear (or one is constant), so the model can't be fit.",
      call. = FALSE
    )
  }
  contrasts <- attr(mm, "contrasts")
  x <- unclass(mm)
  attr(x, "assign") <- NULL
  attr(x, "contrasts") <- NULL
  storage.mode(x) <- "double"
  rownames(x) <- NULL
  list(
    x = x,
    terms = stats::delete.response(tt),
    xlevels = stats::.getXlevels(tt, frame$mf),
    contrasts = contrasts
  )
}

# The design matrix of `newdata`, with the columns and coding of the fit.
aft_new_design <- function(object, newdata) {
  if (!is.data.frame(newdata)) {
    stop("`newdata` must be a data frame.", call. = FALSE)
  }
  mf <- stats::model.frame(
    object$terms, newdata, na.action = stats::na.pass, xlev = object$xlevels
  )
  x <- stats::model.matrix(object$terms, mf, contrasts.arg = object$contrasts)
  x <- x[, names(object$coefficients), drop = FALSE]
  rownames(x) <- NULL
  x
}

# -- the error distributions -----------------------------------------------------------------------

# The standard error distribution of each family on the log-time scale. `event` and `censor` give
# the log density and the log survival at z with their first two derivatives in z, and `log_surv`
# and `log_cdf` the log survival and the log CDF alone. The generalized gamma's shape `Q` is fixed
# here, so its family is rebuilt for each value of Q.
aft_family <- function(dist, Q = 0) {
  if (dist == "gengamma") {
    return(gengamma_family(Q))
  }
  if (dist %in% names(AFT_LOCATION_ERRORS)) {
    family <- aft_family(AFT_LOCATION_ERRORS[[dist]])
    family$log_time <- FALSE
    # E[W], in place of the log-time families' E[exp(sigma W)].
    family$mean <- NULL
    family$error_mean <- if (dist == "extreme") digamma(1) else 0
    return(family)
  }
  switch(dist,
    weibull = ,
    exponential = list(
      event = function(z) {
        e <- exp(z)
        list(g = z - e, d1 = 1 - e, d2 = -e)
      },
      censor = function(z) {
        e <- exp(z)
        list(g = -e, d1 = -e, d2 = -e)
      },
      log_surv = function(z) -exp(z),
      log_cdf = function(z) log(-expm1(-exp(z))),
      survival = function(z) exp(-exp(z)),
      density = function(z) exp(z - exp(z)),
      quantile = function(p) log(-log1p(-p)),
      mean = function(sigma) gamma(1 + sigma)
    ),
    lognormal = list(
      event = function(z) list(g = stats::dnorm(z, log = TRUE), d1 = -z, d2 = rep(-1, length(z))),
      censor = function(z) {
        log_s <- stats::pnorm(z, lower.tail = FALSE, log.p = TRUE)
        h <- exp(stats::dnorm(z, log = TRUE) - log_s)
        list(g = log_s, d1 = -h, d2 = -h * (h - z))
      },
      log_surv = function(z) stats::pnorm(z, lower.tail = FALSE, log.p = TRUE),
      log_cdf = function(z) stats::pnorm(z, log.p = TRUE),
      survival = function(z) stats::pnorm(z, lower.tail = FALSE),
      density = stats::dnorm,
      quantile = stats::qnorm,
      mean = function(sigma) exp(sigma^2 / 2)
    ),
    loglogistic = list(
      event = function(z) {
        f <- stats::plogis(z)
        list(g = stats::dlogis(z, log = TRUE), d1 = 1 - 2 * f, d2 = -2 * f * (1 - f))
      },
      censor = function(z) {
        f <- stats::plogis(z)
        list(g = stats::plogis(z, lower.tail = FALSE, log.p = TRUE), d1 = -f, d2 = -f * (1 - f))
      },
      log_surv = function(z) stats::plogis(z, lower.tail = FALSE, log.p = TRUE),
      log_cdf = function(z) stats::plogis(z, log.p = TRUE),
      survival = function(z) stats::plogis(z, lower.tail = FALSE),
      density = stats::dlogis,
      quantile = stats::qlogis,
      mean = function(sigma) if (sigma < 1) pi * sigma / sin(pi * sigma) else Inf
    )
  )
}

# The location-scale distributions model the time itself, T = x'beta + sigma W, with the error W of
# a log-time family: the minimum extreme value, the logistic, and the normal.
AFT_LOCATION_ERRORS <- c(extreme = "weibull", logistic = "loglogistic", gaussian = "lognormal")

# The log-time distribution whose error a model uses (`dist` itself, except for a location-scale
# distribution).
aft_error <- function(dist) {
  if (dist %in% names(AFT_LOCATION_ERRORS)) AFT_LOCATION_ERRORS[[dist]] else dist
}

# Whether a family models the log of the time, rather than the time itself.
aft_log_time <- function(family) {
  !isFALSE(family$log_time)
}

# The family of a fitted model, at its estimated Q for the generalized gamma.
aft_fit_family <- function(object) {
  aft_family(object$dist, if (is.null(object$Q)) 0 else object$Q)
}

# The generalized gamma error at shape Q (Prentice's parameterization). With k = 1 / Q^2 and
# u = k exp(Q z), the log density is log|Q| + k log k - log Gamma(k) + k Q z - u, and the survival
# is the upper regularized incomplete gamma function at (k, u) for Q > 0 and the lower one for
# Q < 0, and the CDF is the other tail. Q = 0 is the normal limit. The density is written as a
# constant minus (exp(Qz) - 1 - Qz) / Q^2, with both parts computed so they stay accurate as Q
# nears 0.
gengamma_family <- function(Q) {
  if (Q == 0) {
    return(aft_family("lognormal"))
  }
  k <- 1 / Q^2
  log_k <- -2 * log(abs(Q))
  constant <- if (k > 1e4) {
    -0.5 * log(2 * pi) - 1 / (12 * k) + 1 / (360 * k^3)
  } else {
    log(abs(Q)) + k * log_k - k - lgamma(k)
  }
  log_f <- function(z) {
    a <- Q * z
    excess <- ifelse(
      abs(a) < 1e-3,
      z^2 * (0.5 + a / 6 + a^2 / 24 + a^3 / 120),
      (expm1(a) - a) / Q^2
    )
    constant - excess
  }
  log_s <- function(z) stats::pgamma(exp(Q * z + log_k), k, lower.tail = Q < 0, log.p = TRUE)
  log_c <- function(z) stats::pgamma(exp(Q * z + log_k), k, lower.tail = Q > 0, log.p = TRUE)
  slope <- function(z) -expm1(Q * z) / Q
  list(
    event = function(z) list(g = log_f(z), d1 = slope(z), d2 = -exp(Q * z)),
    censor = function(z) {
      g <- log_s(z)
      h <- exp(log_f(z) - g)
      list(g = g, d1 = -h, d2 = -h * (h + slope(z)))
    },
    log_surv = log_s,
    log_cdf = log_c,
    survival = function(z) exp(log_s(z)),
    density = function(z) exp(log_f(z)),
    quantile = function(p) log(stats::qgamma(p, k, lower.tail = Q > 0) / k) / Q,
    mean = function(sigma) {
      shift <- sigma / Q
      if (k + shift <= 0) Inf else exp(gengamma_log_moment(k, shift))
    }
  )
}

# log Gamma(k + c) - log Gamma(k) - c log k, the log of E[exp(sigma W)] with c = sigma / Q. For a
# large k, the difference of Stirling's series avoids the cancellation of the direct form.
gengamma_log_moment <- function(k, shift) {
  if (min(k, k + shift) < 1e5) {
    return(lgamma(k + shift) - lgamma(k) - shift * log(k))
  }
  correction <- function(x) 1 / (12 * x) - 1 / (360 * x^3)
  (k + shift - 0.5) * log1p(shift / k) - shift + correction(k + shift) - correction(k)
}

# The derivative in Q of `value(Q)` by a five-point central difference.
gengamma_dq <- function(value, Q, h = 1e-3) {
  (value(Q - 2 * h) - 8 * value(Q - h) + 8 * value(Q + h) - value(Q + 2 * h)) / (12 * h)
}

dist_label <- function(dist) {
  switch(dist,
    weibull = "Weibull",
    exponential = "Exponential",
    lognormal = "Log-normal",
    loglogistic = "Log-logistic",
    gengamma = "Generalized gamma",
    extreme = "Extreme value",
    logistic = "Logistic",
    gaussian = "Gaussian"
  )
}

# -- fitting ---------------------------------------------------------------------------------------

# Fit a location-scale model for log(time) to the design `x`, and package what aft() and
# parametric() share. `response` is a right-, left-, or interval-censored Surv() response, or a
# counting-process one whose start times are the entry times.
aft_engine <- function(x, response, w, dist, threshold, max_iter, tol, fn) {
  family <- aft_family(dist)
  log_time <- aft_log_time(family)
  parts <- aft_response(response, fn, positive = log_time)
  time <- parts$time
  time2 <- parts$time2
  code <- parts$code
  entry <- parts$entry
  if (log_time && any(time <= 0)) {
    stop(sprintf("`%s` needs positive times.", fn), call. = FALSE)
  }
  if (sum((code != 0) * w) == 0) {
    stop(sprintf("`%s` needs at least one event.", fn), call. = FALSE)
  }
  fixed_scale <- dist == "exponential"
  gengamma <- dist == "gengamma"

  fit_at <- function(gamma, x) {
    if (gengamma) {
      return(gengamma_newton(x, time, time2, code, w, max_iter, tol, entry))
    }
    aft_newton(
      x, time - gamma, time2 - gamma, code, w, family, fixed_scale, max_iter, tol, entry - gamma
    )
  }
  gamma <- 0
  if (threshold) {
    # The smallest time is an interval's lower bound or a left-censored row's upper bound.
    t_min <- min(time)
    bound <- t_min - 1e-6 * max(t_min, 1)
    profile <- function(g) fit_at(g, x)$loglik
    # A coarse grid first, so the search starts in the right basin.
    grid <- seq(0, bound, length.out = 11L)
    values <- vapply(grid, function(g) tryCatch(profile(g), error = function(e) -Inf), numeric(1))
    best <- which.max(values)
    lower <- grid[max(best - 1L, 1L)]
    upper <- grid[min(best + 1L, length(grid))]
    gamma <- stats::optimize(profile, c(lower, upper), maximum = TRUE, tol = 1e-10 * t_min)$maximum
    if (bound - gamma < 1e-4 * t_min) {
      warning(
        paste(
          "The threshold estimate is at the smallest observed time, where the likelihood can grow",
          "without bound. The estimate may not be meaningful."
        ),
        call. = FALSE
      )
    }
  }
  fit <- fit_at(gamma, x)
  if (!fit$converged) {
    warning(sprintf("`%s` didn't converge in %d iterations.", fn, as.integer(max_iter)),
      call. = FALSE
    )
  }
  null_fit <- if (ncol(x) > 1L) fit_at(gamma, x[, 1L, drop = FALSE]) else fit

  p <- ncol(x)
  names_theta <- c(colnames(x), if (!fixed_scale) "log(scale)", if (gengamma) "Q")
  info <- fit$info
  if (threshold) {
    theta <- c(fit$theta, gamma)
    names_theta <- c(names_theta, "threshold")
    gradient <- function(par) {
      k <- length(par)
      -aft_terms(
        par[-k], x, time, time2, code, w, family, fixed_scale, par[k], TRUE, entry
      )$gradient
    }
    info <- stats::optimHess(theta, function(par) {
      k <- length(par)
      -aft_terms(par[-k], x, time, time2, code, w, family, fixed_scale, par[k], FALSE, entry)$loglik
    }, gradient)
    info <- (info + t(info)) / 2
  }
  var <- tryCatch(solve(info), error = function(e) NULL)
  if (is.null(var)) {
    stop("The information matrix is singular, so the model can't be fit.", call. = FALSE)
  }
  dimnames(var) <- list(names_theta, names_theta)
  beta <- fit$theta[seq_len(p)]
  names(beta) <- colnames(x)
  df <- p - 1L
  list(
    coefficients = beta,
    scale = if (fixed_scale) 1 else unname(exp(fit$theta[p + 1L])),
    Q = if (gengamma) unname(fit$theta[p + 2L]),
    threshold = gamma,
    var = var,
    loglik = c(null_fit$loglik, fit$loglik),
    lr_test = if (df > 0L) cox_chisq(2 * (fit$loglik - null_fit$loglik), df) else NULL,
    linear_predictors = linear_predictor(x, beta),
    n = length(time),
    n_event = sum(code != 0),
    iterations = fit$iterations,
    converged = fit$converged,
    dist = dist,
    has_threshold = threshold,
    x = x,
    time = time,
    time2 = time2,
    code = code,
    entry = entry,
    weights = w
  )
}

# Each row's time, the upper bound of its interval, and its code: 0 right-censored, 1 exact, 2
# left-censored (the event came before `time`), and 3 interval-censored. `time2` equals `time` on
# the rows that aren't interval-censored. An interval with a lower bound of 0 or less says only
# that the event came before its upper bound, so it's left-censored there, and an interval whose
# two bounds are equal is an exact time. `entry` is the time each row came under observation: the
# start of a counting-process row, and 0 on the other types. For a time that can be 0 or negative
# (`positive = FALSE`), an interval's lower bound is kept as it is, and the rows that aren't
# counting-process ones have no entry time (-Inf).
aft_response <- function(response, fn, positive = TRUE) {
  type <- attr(response, "type")
  y <- unclass(response)
  entry <- rep(if (positive) 0 else -Inf, nrow(y))
  if (type == "counting") {
    time <- y[, "stop"]
    code <- y[, "status"]
    upper <- time
    entry <- y[, "start"]
  } else if (type == "right") {
    time <- y[, "time"]
    code <- y[, "status"]
    upper <- time
  } else if (type == "left") {
    time <- y[, "time"]
    code <- ifelse(y[, "status"] == 1, 1, 2)
    upper <- time
  } else if (type == "interval") {
    lower <- y[, "time1"]
    upper <- y[, "time2"]
    code <- y[, "status"]
    open_below <- code == 3 & lower <= 0 & positive
    point <- code == 3 & lower == upper
    time <- ifelse(open_below, upper, lower)
    code <- ifelse(open_below, 2, ifelse(point, 1, code))
  } else {
    stop(
      sprintf(
        "`%s` needs right-, left-, interval-censored, or counting-process data, not \"%s\".",
        fn, type
      ),
      call. = FALSE
    )
  }
  list(
    time = unname(time),
    time2 = unname(ifelse(code == 3, upper, time)),
    code = unname(code),
    entry = unname(entry)
  )
}

# The log-likelihood of a location-scale model for log(time - gamma), with its gradient and
# Hessian in theta = (beta, log sigma) (beta only when the scale is fixed at 1). The density is
# on the time scale, so exact rows carry the Jacobian -log(sigma) - log(time - gamma). A family
# for the time itself (see aft_log_time()) has no log or threshold, and the Jacobian -log(sigma). `time2` is
# the upper bound of an interval-censored row (see aft_response()). With `gamma_gradient`, the
# gradient also has the derivative in gamma as its last element. A row whose `entry` time is past
# gamma adds its left-truncation term (see aft_entry_pieces()).
aft_terms <- function(theta, x, time, time2, code, w, family, fixed_scale, gamma = 0,
                      gamma_gradient = FALSE, entry = NULL) {
  p <- ncol(x)
  s <- if (fixed_scale) 0 else theta[p + 1L]
  sigma <- exp(s)
  log_time <- aft_log_time(family)
  shifted <- time - gamma
  if (log_time && any(shifted <= 0)) {
    return(list(loglik = -Inf))
  }
  shifted2 <- time2 - gamma
  y <- if (log_time) log(shifted) else time
  eta <- drop(x %*% theta[seq_len(p)])
  z <- (y - eta) / sigma
  z2 <- ((if (log_time) log(shifted2) else time2) - eta) / sigma
  is_event <- code == 1
  pieces <- aft_pieces(family, z, z2, code)
  late <- aft_entry_pieces(family, entry, gamma, eta, sigma)
  loglik <- sum(w * (pieces$g + late$g - is_event * (s + if (log_time) y else 0)))
  if (!is.finite(loglik)) {
    return(list(loglik = -Inf))
  }
  # A shift in the location moves both bounds of a row together, and its entry time.
  a <- pieces$g1 + pieces$g2 + late$g1
  gradient <- drop(crossprod(x, w * -a / sigma))
  hessian <- crossprod(
    x, x * (w * (pieces$g11 + 2 * pieces$g12 + pieces$g22 + late$g11) / sigma^2)
  )
  if (!fixed_scale) {
    b <- pieces$g1 * z + pieces$g2 * z2 + late$g1 * late$z
    d <- (pieces$g11 + pieces$g12) * z + (pieces$g12 + pieces$g22) * z2 + late$g11 * late$z
    e <- pieces$g11 * z^2 + 2 * pieces$g12 * z * z2 + pieces$g22 * z2^2 + late$g11 * late$z^2
    h_bs <- drop(crossprod(x, w * (d + a) / sigma))
    h_ss <- sum(w * (e + b))
    gradient <- c(gradient, sum(w * (-b - is_event)))
    hessian <- rbind(cbind(hessian, h_bs), c(h_bs, h_ss))
  }
  if (gamma_gradient) {
    d_y <- pieces$g1 / sigma - is_event
    d_y2 <- pieces$g2 / sigma
    d_y0 <- late$g1 / sigma * late$d_gamma
    gradient <- c(gradient, sum(w * (d_y * (-1 / shifted) + d_y2 * (-1 / shifted2) + d_y0)))
  }
  list(loglik = loglik, gradient = gradient, hessian = hessian, z = z, pieces = pieces)
}

# Each row's left-truncation term, -log S(z0) at its entry time past the threshold gamma, with its
# first two derivatives in z0. Conditioning on survival to the entry time divides the row's
# likelihood by S(z0), with no Jacobian. `d_gamma` is the derivative of log(entry - gamma) in gamma.
# All of these are 0 on the rows followed from the start (an entry time at or before gamma). For a
# family on the time itself, every finite entry time counts, 0 or negative included.
aft_entry_pieces <- function(family, entry, gamma, eta, sigma) {
  n <- length(eta)
  g <- g1 <- g11 <- z <- d_gamma <- numeric(n)
  log_time <- aft_log_time(family)
  late <- if (is.null(entry)) {
    logical(n)
  } else if (log_time) {
    entry - gamma > 0
  } else {
    is.finite(entry)
  }
  if (any(late)) {
    shifted <- entry[late] - gamma
    z[late] <- ((if (log_time) log(shifted) else entry[late]) - eta[late]) / sigma
    pieces <- family$censor(z[late])
    g[late] <- -pieces$g
    g1[late] <- -pieces$d1
    g11[late] <- -pieces$d2
    d_gamma[late] <- -1 / shifted
  }
  list(g = g, g1 = g1, g11 = g11, z = z, d_gamma = d_gamma, late = late)
}

# Each row's log-likelihood term on the z scale, with its derivatives in z1 and z2. An exact row
# contributes the error's log density at z1, a right-censored row its log survival, a
# left-censored row its log CDF, and an interval-censored row log(S(z1) - S(z2)). Only interval
# rows depend on z2, so g2, g12, and g22 are 0 on the other rows.
aft_pieces <- function(family, z1, z2, code) {
  n <- length(z1)
  g <- g1 <- g2 <- g11 <- g12 <- g22 <- numeric(n)
  exact <- code == 1
  right <- code == 0
  left <- code == 2
  interval <- code == 3
  if (any(exact)) {
    e <- family$event(z1[exact])
    g[exact] <- e$g
    g1[exact] <- e$d1
    g11[exact] <- e$d2
  }
  if (any(right)) {
    c <- family$censor(z1[right])
    g[right] <- c$g
    g1[right] <- c$d1
    g11[right] <- c$d2
  }
  if (any(left)) {
    e <- family$event(z1[left])
    log_c <- family$log_cdf(z1[left])
    r <- exp(e$g - log_c)
    g[left] <- log_c
    g1[left] <- r
    g11[left] <- r * (e$d1 - r)
  }
  if (any(interval)) {
    za <- z1[interval]
    zb <- z2[interval]
    ea <- family$event(za)
    eb <- family$event(zb)
    log_gap <- aft_log_between(family, za, zb)
    u1 <- exp(ea$g - log_gap)
    u2 <- exp(eb$g - log_gap)
    g[interval] <- log_gap
    g1[interval] <- -u1
    g2[interval] <- u2
    g11[interval] <- -u1 * ea$d1 - u1^2
    g12[interval] <- u1 * u2
    g22[interval] <- u2 * eb$d1 - u2^2
  }
  list(g = g, g1 = g1, g2 = g2, g11 = g11, g12 = g12, g22 = g22)
}

# The log of S(z1) - S(z2) for z1 < z2, from the upper tail above 0 and the lower tail below it,
# so the difference keeps its precision far out in either tail.
aft_log_between <- function(family, z1, z2) {
  out <- numeric(length(z1))
  upper <- z1 > 0
  if (any(upper)) {
    s1 <- family$log_surv(z1[upper])
    s2 <- family$log_surv(z2[upper])
    out[upper] <- s1 + log(-expm1(s2 - s1))
  }
  if (any(!upper)) {
    c1 <- family$log_cdf(z1[!upper])
    c2 <- family$log_cdf(z2[!upper])
    out[!upper] <- c2 + log(-expm1(c1 - c2))
  }
  out
}

# Newton-Raphson for the location-scale model of log(time) (or of the time itself, for a family on
# that scale), with the times already shifted by any threshold. Starts from least squares on all
# the rows, taking each interval at the midpoint of its bounds on the model's scale, and halves the
# step whenever it lowers the log-likelihood. When the observed information isn't positive
# definite, a ridge is added until it is.
aft_newton <- function(x, time, time2, code, w, family, fixed_scale, max_iter, tol,
                       entry = NULL) {
  log_time <- aft_log_time(family)
  y <- if (log_time) log(time) else time
  y2 <- if (log_time) log(time2) else time2
  center <- ifelse(code == 3, (y + y2) / 2, y)
  start <- stats::lm.wfit(x, center, w)
  theta <- start$coefficients
  theta[is.na(theta)] <- 0
  if (!fixed_scale) {
    spread <- sqrt(sum(w * start$residuals^2) / sum(w))
    theta <- c(theta, log(max(spread, 1e-3)))
  }
  newton_maximize(
    theta,
    function(theta) {
      aft_terms(theta, x, time, time2, code, w, family, fixed_scale, entry = entry)
    },
    max_iter,
    tol
  )
}

# The generalized gamma, with theta = (beta, log sigma, Q). The start is the best of the fits over
# a grid of fixed values of Q, and Newton-Raphson then moves all the parameters together.
gengamma_newton <- function(x, time, time2, code, w, max_iter, tol, entry = NULL) {
  grid <- seq(-3, 3, by = 0.5)
  fits <- lapply(grid, function(Q) {
    tryCatch(
      aft_newton(x, time, time2, code, w, gengamma_family(Q), FALSE, max_iter, tol, entry),
      error = function(e) NULL
    )
  })
  values <- vapply(fits, function(fit) {
    if (is.null(fit) || !is.finite(fit$loglik)) -Inf else fit$loglik
  }, numeric(1))
  best <- which.max(values)
  newton_maximize(
    c(fits[[best]]$theta, grid[best]),
    function(theta) gengamma_terms(theta, x, time, time2, code, w, entry),
    max_iter,
    tol
  )
}

# The log-likelihood of the generalized gamma with its gradient and Hessian in (beta, log sigma, Q).
# Those in (beta, log sigma) are exact at each Q, and the derivatives in Q are differences of them.
gengamma_terms <- function(theta, x, time, time2, code, w, entry = NULL) {
  k <- length(theta)
  Q <- theta[k]
  at <- function(q) {
    aft_terms(theta[-k], x, time, time2, code, w, gengamma_family(q), FALSE, entry = entry)
  }
  mid <- at(Q)
  h <- 1e-3
  sides <- lapply(Q + c(-2, -1, 1, 2) * h, at)
  loglik <- vapply(sides, function(s) s$loglik, numeric(1))
  if (!is.finite(mid$loglik) || !all(is.finite(loglik))) {
    return(list(loglik = -Inf))
  }
  stencil <- function(v) (v[[1L]] - 8 * v[[2L]] + 8 * v[[3L]] - v[[4L]]) / (12 * h)
  d_q <- stencil(loglik)
  d_qq <- (-loglik[1L] + 16 * loglik[2L] - 30 * mid$loglik + 16 * loglik[3L] - loglik[4L]) /
    (12 * h^2)
  d_q_other <- stencil(lapply(sides, function(s) s$gradient))
  list(
    loglik = mid$loglik,
    gradient = c(mid$gradient, d_q),
    hessian = rbind(cbind(mid$hessian, d_q_other), c(d_q_other, d_qq)),
    z = mid$z,
    pieces = mid$pieces
  )
}

# Newton-Raphson from `theta`, where `terms(theta)` gives the log-likelihood with its gradient and
# Hessian. Halves the step whenever it lowers the log-likelihood.
newton_maximize <- function(theta, terms, max_iter, tol) {
  current <- terms(theta)
  converged <- FALSE
  iterations <- 0L
  for (iter in seq_len(max_iter)) {
    iterations <- iter
    info <- -current$hessian
    step <- aft_step(info, current$gradient)
    candidate <- terms(theta + step)
    halvings <- 0L
    while (!(is.finite(candidate$loglik) && candidate$loglik >= current$loglik - 1e-12) &&
      halvings < 30L) {
      step <- step / 2
      halvings <- halvings + 1L
      candidate <- terms(theta + step)
    }
    if (!(is.finite(candidate$loglik) && candidate$loglik >= current$loglik - 1e-12)) {
      # No step along the Newton direction keeps the log-likelihood finite and no lower, which
      # happens when it's unbounded (a scale heading to 0, say).
      break
    }
    change <- candidate$loglik - current$loglik
    theta <- theta + step
    current <- candidate
    if (abs(change) <= tol * (abs(current$loglik) + tol)) {
      converged <- TRUE
      break
    }
  }
  list(
    theta = theta,
    loglik = current$loglik,
    info = -current$hessian,
    iterations = iterations,
    converged = converged
  )
}

aft_step <- function(info, gradient) {
  ridge <- 0
  scale <- max(abs(diag(info)), 1)
  for (attempt in 1:30) {
    factor <- tryCatch(chol(info + diag(ridge, nrow(info))), error = function(e) NULL)
    if (!is.null(factor)) {
      return(backsolve(factor, forwardsolve(t(factor), gradient)))
    }
    ridge <- if (ridge == 0) 1e-8 * scale else ridge * 10
  }
  gradient / scale
}

# -- methods ---------------------------------------------------------------------------------------

#' @export
coef.aft <- function(object, ...) {
  object$coefficients
}

#' @export
vcov.aft <- function(object, ...) {
  object$var
}

#' @export
nobs.aft <- function(object, ...) {
  object$n
}

#' @export
logLik.aft <- function(object, ...) {
  structure(
    object$loglik[2L],
    df = nrow(object$var),
    nobs = object$n,
    class = "logLik"
  )
}

#' Coefficient table of an accelerated failure time model
#'
#' `as.data.frame()` gives one row per coefficient, including the intercept: the estimate (on the
#' log-time scale, or a time ratio with `exponentiate = TRUE`), its standard error, the Wald
#' statistic, the two-sided p-value, and the confidence limits. For a location-scale distribution
#' (`"extreme"`, `"logistic"`, or `"gaussian"`), the estimate is a difference in time, and
#' `exponentiate = TRUE` gives an error.
#'
#' @param x An [aft()] fit.
#' @param row.names,optional Unused, for compatibility with the generic.
#' @param exponentiate Give time ratios instead of coefficients on the log-time scale. The standard
#'   error, the statistic, and the p-value are those of the coefficient either way. The default is
#'   `FALSE`.
#' @param conf_level The confidence level. The default is the level the model was fit with.
#' @param ... Unused.
#'
#' @return A data frame with the columns `term`, `estimate`, `std_error`, `statistic`, `p_value`,
#'   `conf_low`, and `conf_high`.
#'
#' @examples
#' lung <- data.frame(
#'   time = c(306, 455, 1010, 210, 883, 1022, 310, 361, 218, 166, 170, 654, 728, 71, 567),
#'   status = c(2, 2, 1, 2, 2, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2),
#'   age = c(74, 68, 56, 57, 60, 74, 68, 71, 53, 61, 57, 68, 68, 60, 57),
#'   sex = c(1, 1, 1, 1, 1, 1, 2, 2, 1, 1, 1, 2, 2, 1, 1)
#' )
#' fit <- aft(Surv(time, status) ~ age + sex, data = lung)
#' as.data.frame(fit)
#' as.data.frame(fit, exponentiate = TRUE)
#' @name aft_table
#' @export
as.data.frame.aft <- function(x,
                              row.names = NULL,
                              optional = FALSE,
                              ...,
                              exponentiate = FALSE,
                              conf_level = x$conf_level) {
  check_flag(exponentiate, "exponentiate")
  check_conf_level(conf_level)
  if (exponentiate && x$dist %in% names(AFT_LOCATION_ERRORS)) {
    stop(
      sprintf(
        "`exponentiate = TRUE` gives time ratios, which `dist = \"%s\"` doesn't have. %s",
        x$dist, "Its coefficients are differences in time."
      ),
      call. = FALSE
    )
  }
  p <- length(x$coefficients)
  estimate <- x$coefficients
  std_error <- sqrt(diag(x$var))[seq_len(p)]
  statistic <- estimate / std_error
  z <- z_value(conf_level)
  low <- estimate - z * std_error
  high <- estimate + z * std_error
  if (exponentiate) {
    estimate <- exp(estimate)
    low <- exp(low)
    high <- exp(high)
  }
  data.frame(
    term = names(x$coefficients),
    estimate = unname(estimate),
    std_error = unname(std_error),
    statistic = unname(statistic),
    p_value = unname(2 * stats::pnorm(-abs(statistic))),
    conf_low = unname(low),
    conf_high = unname(high),
    stringsAsFactors = FALSE
  )
}

#' @export
print.aft <- function(x, digits = getOption("digits"), ...) {
  cat("<aft> ", deparse_formula(x$formula), "\n", sep = "")
  cat(sprintf(
    "%s distribution. n = %d, events = %s\n\n",
    dist_label(x$dist), x$n, format(x$n_event)
  ))
  table <- as.data.frame(x)
  coefs <- data.frame(
    estimate = table$estimate,
    time_ratio = exp(table$estimate),
    std_error = table$std_error,
    statistic = table$statistic,
    p_value = table$p_value
  )
  if (x$dist %in% names(AFT_LOCATION_ERRORS)) {
    # A coefficient is a difference in time, with no time ratio.
    coefs$time_ratio <- NULL
  }
  rownames(coefs) <- table$term
  print(coefs, digits = max(3L, digits - 3L))
  short <- max(3L, digits - 4L)
  cat("\n")
  if (x$dist != "exponential") {
    cat(sprintf(
      "Scale: %s (std. error of log(scale) %s)\n",
      format(x$scale, digits = short),
      format(sqrt(x$var["log(scale)", "log(scale)"]), digits = short)
    ))
  }
  if (x$dist == "gengamma") {
    cat(sprintf(
      "Q: %s (std. error %s)\n",
      format(x$Q, digits = short),
      format(sqrt(x$var["Q", "Q"]), digits = short)
    ))
  }
  if (x$has_threshold) {
    cat(sprintf(
      "Threshold: %s (std. error %s)\n",
      format(x$threshold, digits = short),
      format(sqrt(x$var["threshold", "threshold"]), digits = short)
    ))
  }
  cat(sprintf("Log-likelihood: %s\n", format(x$loglik[2L], digits = max(short, 6L))))
  if (!is.null(x$lr_test)) {
    cat(sprintf(
      "Likelihood ratio test: %s on %d df, p = %s\n",
      format(x$lr_test$statistic, digits = short),
      as.integer(x$lr_test$df),
      format_p(x$lr_test$p_value)
    ))
  }
  cat_dropped(x$n_dropped)
  invisible(x)
}

# -- predictions -----------------------------------------------------------------------------------

#' Predictions from an accelerated failure time model
#'
#' `predict()` gives, for each row of `newdata` (or of the data the model was fit to), the linear
#' predictor, quantiles of the survival time, the survival or cumulative hazard curve, the mean
#' survival time, or the restricted mean survival time.
#'
#' The linear predictor is \eqn{\eta = x^\top \beta}, the location of \eqn{\log T}. With the
#' standard error distribution's survival function \eqn{S_0} and quantile function \eqn{w_p},
#' survival is \eqn{S(t) = S_0((\log(t - \gamma) - \eta) / \sigma)} and the \eqn{p} quantile is
#' \eqn{\gamma + \exp(\eta + \sigma w_p)}, with \eqn{\gamma = 0} unless the model has a threshold.
#' The mean is \eqn{\gamma + \int_0^\infty S(t) dt}, and the restricted mean is the same integral
#' up to `tau`.
#'
#' For a location-scale distribution, \eqn{\eta} is the location of \eqn{T} itself. Survival is
#' \eqn{S_0((t - \eta) / \sigma)}, the \eqn{p} quantile is \eqn{\eta + \sigma w_p}, and the mean
#' is \eqn{\eta + \sigma E[\varepsilon]}. The restricted mean is still the area under the survival
#' curve from 0 to `tau`. Quantiles and means can be 0 or negative there, so their confidence
#' limits are plain Wald ones.
#'
#' Standard errors use the delta method with the full variance of the parameters (the
#' coefficients, the log scale, the generalized gamma's \eqn{Q}, and the threshold). Confidence
#' limits for quantiles, means, and restricted means are built on the log scale. Limits for survival
#' and the cumulative hazard are built on the scale of \eqn{z = (\log(t - \gamma) - \eta) / \sigma},
#' which for the Weibull is the log of the cumulative hazard, so they stay within 0 and 1. For the
#' generalized gamma, a change in \eqn{Q} is carried onto that scale as the change in \eqn{z} that
#' moves survival as much at the estimated \eqn{Q}.
#'
#' @param object An [aft()] fit.
#' @param newdata A data frame with the covariates of the subjects to predict for. The default is
#'   the data the model was fit to.
#' @param type What to predict: `"lp"` (the default), `"quantile"`, `"survival"`, `"cumhaz"`,
#'   `"mean"`, or `"expectation"` (the restricted mean).
#' @param p For `"quantile"`, the proportions of subjects who have had the event, between 0 and 1.
#'   The default, `0.5`, gives the median.
#' @param times For `"survival"` and `"cumhaz"`, the times to read the curves at.
#' @param tau For `"expectation"`, the end of the window for the restricted mean.
#' @param conf_level The confidence level. The default is the level the model was fit with.
#' @param ... Unused.
#'
#' @return For `"lp"`, a numeric vector with one value per row of `newdata`. Otherwise a data
#'   frame with one row per subject (and per proportion or time): `subject` (the row of
#'   `newdata`), then `p` for `"quantile"`, `time` for `"survival"` and `"cumhaz"`, or `tau` for
#'   `"expectation"`, then `estimate`, `std_error`, `conf_low`, and `conf_high`.
#'
#' @examples
#' lung <- data.frame(
#'   time = c(306, 455, 1010, 210, 883, 1022, 310, 361, 218, 166, 170, 654, 728, 71, 567),
#'   status = c(2, 2, 1, 2, 2, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2),
#'   age = c(74, 68, 56, 57, 60, 74, 68, 71, 53, 61, 57, 68, 68, 60, 57),
#'   sex = c(1, 1, 1, 1, 1, 1, 2, 2, 1, 1, 1, 2, 2, 1, 1)
#' )
#' fit <- aft(Surv(time, status) ~ age + sex, data = lung)
#' newdata <- data.frame(age = c(55, 70), sex = c(1, 2))
#'
#' predict(fit, newdata = newdata, type = "quantile", p = c(0.25, 0.5, 0.75))
#' predict(fit, newdata = newdata, type = "survival", times = c(200, 400))
#' predict(fit, newdata = newdata, type = "expectation", tau = 730)
#' @name aft_predict
#' @export
predict.aft <- function(object,
                        newdata,
                        type = c("lp", "quantile", "survival", "cumhaz", "mean", "expectation"),
                        p = 0.5,
                        times,
                        tau,
                        conf_level = object$conf_level,
                        ...) {
  type <- match.arg(type)
  check_conf_level(conf_level)
  x <- if (missing(newdata)) object$x else aft_new_design(object, newdata)
  if (type == "lp") {
    return(linear_predictor(x, object$coefficients))
  }
  z <- z_value(conf_level)
  if (type == "quantile") {
    if (!is.numeric(p) || anyNA(p) || any(p <= 0 | p >= 1)) {
      stop("`p` must be numbers between 0 and 1 (exclusive).", call. = FALSE)
    }
    out <- aft_quantiles(object, x, p, z)
  } else if (type %in% c("survival", "cumhaz")) {
    if (missing(times)) {
      stop(sprintf("`type = \"%s\"` needs `times`.", type), call. = FALSE)
    }
    times <- check_times(times)
    out <- aft_curves(object, x, times, type, z)
  } else {
    if (type == "expectation") {
      if (missing(tau)) {
        stop("`type = \"expectation\"` needs `tau`.", call. = FALSE)
      }
      check_number(tau, "tau", min = 0)
    } else {
      tau <- Inf
    }
    out <- aft_means(object, x, tau, z)
    if (type == "mean") {
      out$tau <- NULL
    }
  }
  rownames(out) <- NULL
  out
}

# The full parameter vector, in the order of vcov(): beta, log(scale), Q, threshold.
aft_theta <- function(object) {
  c(
    object$coefficients,
    if (object$dist != "exponential") log(object$scale),
    object$Q,
    if (object$has_threshold) object$threshold
  )
}

aft_unpack <- function(object, theta) {
  p <- length(object$coefficients)
  list(
    beta = theta[seq_len(p)],
    sigma = if (object$dist == "exponential") 1 else exp(theta[p + 1L]),
    Q = if (object$dist == "gengamma") theta[p + 2L] else 0,
    gamma = if (object$has_threshold) theta[length(theta)] else 0
  )
}

# Quantiles: log(q - gamma) = eta + sigma * w_p, with the delta method on that scale. A threshold
# adds its own (time-scale) term to the variance of q. For a family on the time itself,
# q = eta + sigma * w_p, which can be 0 or negative, so its limits are plain Wald ones.
aft_quantiles <- function(object, x, p, z) {
  family <- aft_fit_family(object)
  log_time <- aft_log_time(family)
  v <- object$var
  k <- nrow(v)
  n_coef <- length(object$coefficients)
  w_p <- family$quantile(p)
  if (object$dist == "gengamma") {
    dw_dq <- gengamma_dq(function(q) gengamma_family(q)$quantile(p), object$Q)
  }
  rows <- lapply(seq_len(nrow(x)), function(i) {
    eta <- sum(x[i, ] * object$coefficients)
    log_q <- eta + object$scale * w_p
    if (!log_time) {
      grad <- cbind(outer(rep(1, length(p)), x[i, ]), object$scale * w_p)
      std_error <- sqrt(pmax(rowSums((grad %*% v) * grad), 0))
      return(data.frame(
        subject = i,
        p = p,
        estimate = log_q,
        std_error = std_error,
        conf_low = log_q - z * std_error,
        conf_high = log_q + z * std_error
      ))
    }
    q <- exp(log_q)
    # Gradient of q itself in the parameters.
    grad <- matrix(0, length(p), k)
    grad[, seq_len(n_coef)] <- q %o% x[i, ]
    if (object$dist != "exponential") {
      grad[, n_coef + 1L] <- q * object$scale * w_p
    }
    if (object$dist == "gengamma") {
      grad[, n_coef + 2L] <- q * object$scale * dw_dq
    }
    if (object$has_threshold) {
      grad[, k] <- 1
    }
    estimate <- object$threshold + q
    std_error <- sqrt(pmax(rowSums((grad %*% v) * grad), 0))
    se_log <- std_error / estimate
    data.frame(
      subject = i,
      p = p,
      estimate = estimate,
      std_error = std_error,
      conf_low = estimate * exp(-z * se_log),
      conf_high = estimate * exp(z * se_log)
    )
  })
  do.call(rbind, rows)
}

# Survival and cumulative hazard curves, with limits built on the scale of z. For the generalized
# gamma, that's the z at which the error distribution with the estimated Q has the same survival,
# so the uncertainty in Q moves it too.
aft_curves <- function(object, x, times, type, z_alpha) {
  family <- aft_fit_family(object)
  log_time <- aft_log_time(family)
  v <- object$var
  k <- nrow(v)
  n_coef <- length(object$coefficients)
  sigma <- object$scale
  rows <- lapply(seq_len(nrow(x)), function(i) {
    eta <- sum(x[i, ] * object$coefficients)
    shifted <- times - object$threshold
    live <- if (log_time) shifted > 0 else rep(TRUE, length(times))
    zs <- if (log_time) {
      ifelse(live, (log(pmax(shifted, .Machine$double.xmin)) - eta) / sigma, -Inf)
    } else {
      (times - eta) / sigma
    }
    grad <- matrix(0, length(times), k)
    grad[, seq_len(n_coef)] <- -outer(rep(1 / sigma, length(times)), x[i, ])
    if (object$dist != "exponential") {
      grad[, n_coef + 1L] <- -zs
    }
    if (object$dist == "gengamma") {
      # dz/dQ = -(d log S / dQ) / h(z), with h the hazard of the error distribution.
      zl <- zs[live]
      d_log_s <- gengamma_dq(function(q) gengamma_family(q)$censor(zl)$g, object$Q)
      dz_dq <- d_log_s / family$censor(zl)$d1
      dz_dq[!is.finite(dz_dq)] <- 0
      grad[live, n_coef + 2L] <- dz_dq
    }
    if (object$has_threshold) {
      grad[, k] <- -1 / (pmax(shifted, .Machine$double.xmin) * sigma)
    }
    grad[!live, ] <- 0
    se_z <- sqrt(pmax(rowSums((grad %*% v) * grad), 0))
    survival <- family$survival(zs)
    low <- family$survival(zs + z_alpha * se_z)
    high <- family$survival(zs - z_alpha * se_z)
    std_error <- ifelse(live, family$density(zs) * se_z, 0)
    if (type == "cumhaz") {
      estimate <- -log(survival)
      out_low <- -log(high)
      out_high <- -log(low)
      std_error <- std_error / survival
    } else {
      estimate <- survival
      out_low <- low
      out_high <- high
    }
    data.frame(
      subject = i,
      time = times,
      estimate = estimate,
      std_error = std_error,
      conf_low = out_low,
      conf_high = out_high
    )
  })
  do.call(rbind, rows)
}

# Means restricted to tau (tau = Inf gives the mean), with the delta method through a numerical
# gradient in the parameters. For a family on the time itself, the mean is eta + sigma E[W] and
# its limits are plain Wald ones, since it can be 0 or negative. The restricted mean is still the
# area under the survival curve from 0 to tau.
aft_means <- function(object, x, tau, z) {
  theta <- aft_theta(object)
  v <- object$var
  log_time <- aft_log_time(aft_fit_family(object))
  mean_at <- function(theta, xi) {
    par <- aft_unpack(object, theta)
    family <- aft_family(object$dist, par$Q)
    eta <- sum(xi * par$beta)
    if (!log_time) {
      if (!is.finite(tau)) {
        return(eta + par$sigma * family$error_mean)
      }
      s_at <- function(t) family$survival((t - eta) / par$sigma)
      return(stats::integrate(
        s_at, 0, tau, rel.tol = 1e-12, abs.tol = 0, subdivisions = 1000L
      )$value)
    }
    if (!is.finite(tau)) {
      return(par$gamma + exp(eta) * family$mean(par$sigma))
    }
    if (tau <= par$gamma) {
      return(tau)
    }
    s_at <- function(t) family$survival((log(t) - eta) / par$sigma)
    area <- stats::integrate(
      s_at, 0, tau - par$gamma, rel.tol = 1e-12, abs.tol = 0, subdivisions = 1000L
    )$value
    par$gamma + area
  }
  rows <- lapply(seq_len(nrow(x)), function(i) {
    xi <- x[i, ]
    estimate <- mean_at(theta, xi)
    grad <- vapply(seq_along(theta), function(j) {
      h <- 1e-5 * max(abs(theta[j]), 1)
      up <- theta
      down <- theta
      up[j] <- up[j] + h
      down[j] <- down[j] - h
      (mean_at(up, xi) - mean_at(down, xi)) / (2 * h)
    }, numeric(1))
    std_error <- sqrt(max(drop(grad %*% v %*% grad), 0))
    se_log <- std_error / estimate
    plain <- !log_time && !is.finite(tau)
    data.frame(
      subject = i,
      tau = tau,
      estimate = estimate,
      std_error = std_error,
      conf_low = if (plain) estimate - z * std_error else estimate * exp(-z * se_log),
      conf_high = if (plain) estimate + z * std_error else estimate * exp(z * se_log)
    )
  })
  do.call(rbind, rows)
}

# -- residuals -------------------------------------------------------------------------------------

#' Residuals of an accelerated failure time model
#'
#' `residuals()` gives one of several kinds of residuals for each row the model was fit to.
#'
#' - `"response"`: the observed time minus the time predicted by the location,
#'   \eqn{t - \gamma - \exp(\eta)}, or \eqn{t - \eta} for a location-scale distribution. For an
#'   interval-censored row, the observed time is the one whose location fits the row best (see
#'   Details).
#' - `"cox_snell"`: \eqn{-\log S(t)}, the fitted cumulative hazard at the observed time. With
#'   delayed entry it's \eqn{\log S(\mathrm{start}) - \log S(t)}, the cumulative hazard since the
#'   row came under observation. Needs a right-censored or counting-process response.
#' - `"martingale"`: the event indicator minus the Cox-Snell residual. Needs a right-censored or
#'   counting-process response.
#' - `"deviance"`: the signed square root of twice the gap between the row's log-likelihood and
#'   its largest possible value. It's positive for a right-censored row and negative for a
#'   left-censored one, and an exact or interval-censored row is positive when its best-fitting
#'   time lies above the fitted one. Not available with delayed entry, since a row's largest
#'   possible log-likelihood depends on its entry time.
#' - `"score"`: each row's contribution to the gradient of the log-likelihood in the parameters,
#'   one column per parameter (the coefficients, the log scale, the generalized gamma's \eqn{Q},
#'   and the threshold).
#' - `"dfbeta"`: the approximate change in each parameter when the row is left out, the score
#'   residuals times the variance of the parameters.
#' - `"dfbetas"`: dfbeta divided by the standard errors of the parameters.
#'
#' With case weights, the score, dfbeta, and dfbetas residuals include the weights.
#'
#' The Cox-Snell and martingale residuals compare an event indicator with the cumulative hazard at
#' a single observed time, which left- and interval-censored rows don't have, so they give an error
#' for those responses.
#'
#' The deviance and response residuals compare each row's log-likelihood with its saturated one,
#' the largest it can reach when the row gets its own location. An exact row reaches it at its
#' observed log time, and a right- or left-censored row by letting its location run off to
#' infinity (so it contributes 0). An interval-censored row reaches it at the location that puts
#' the most probability between its bounds. For the log-normal and log-logistic that's the
#' interval's midpoint on the log scale. The extreme-value error (the Weibull and the exponential)
#' has its own center in closed form, and the generalized gamma's is found numerically.
#'
#' @param object An [aft()] fit.
#' @param type The kind of residual. The default is `"martingale"`.
#' @param ... Unused.
#'
#' @return A numeric vector with one value per row, or for `"score"`, `"dfbeta"`, and `"dfbetas"` a
#'   matrix with one row per row of the data and one column per parameter.
#'
#' @examples
#' lung <- data.frame(
#'   time = c(306, 455, 1010, 210, 883, 1022, 310, 361, 218, 166, 170, 654, 728, 71, 567),
#'   status = c(2, 2, 1, 2, 2, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2),
#'   age = c(74, 68, 56, 57, 60, 74, 68, 71, 53, 61, 57, 68, 68, 60, 57),
#'   sex = c(1, 1, 1, 1, 1, 1, 2, 2, 1, 1, 1, 2, 2, 1, 1)
#' )
#' fit <- aft(Surv(time, status) ~ age + sex, data = lung)
#' residuals(fit, type = "deviance")
#' head(residuals(fit, type = "dfbeta"))
#' @name aft_residuals
#' @export
residuals.aft <- function(object,
                          type = c(
                            "martingale", "response", "cox_snell", "deviance", "score", "dfbeta",
                            "dfbetas"
                          ),
                          ...) {
  type <- match.arg(type)
  family <- aft_fit_family(object)
  eta <- object$linear_predictors
  sigma <- object$scale
  code <- object$code
  log_time <- aft_log_time(family)
  shifted <- object$time - object$threshold
  shifted2 <- object$time2 - object$threshold
  y1 <- if (log_time) log(shifted) else object$time
  y2 <- if (log_time) log(shifted2) else object$time2
  if (type == "response") {
    if (!log_time) {
      return(aft_saturated(object, y1, y2, family)$center - eta)
    }
    if (!any(code == 3)) {
      return(shifted - exp(eta))
    }
    center <- aft_saturated(object, y1, y2, family)$center
    return(ifelse(code == 3, exp(center), shifted) - exp(eta))
  }
  z <- (y1 - eta) / sigma
  z2 <- (y2 - eta) / sigma
  is_event <- code == 1
  if (type %in% c("cox_snell", "martingale")) {
    if (any(code > 1)) {
      stop(
        paste(
          "Cox-Snell and martingale residuals need right-censored data, since they use the",
          "cumulative hazard at each row's observed or censoring time."
        ),
        call. = FALSE
      )
    }
    late <- aft_entry_pieces(family, object$entry, object$threshold, eta, sigma)
    cox_snell <- -log(family$survival(z)) - late$g
    if (type == "cox_snell") {
      return(cox_snell)
    }
    return(is_event - cox_snell)
  }
  pieces <- aft_pieces(family, z, z2, code)
  late <- aft_entry_pieces(family, object$entry, object$threshold, eta, sigma)
  if (type == "deviance") {
    if (any(late$late)) {
      stop(
        paste(
          "Deviance residuals aren't available with delayed entry, since a row's saturated fit",
          "depends on its entry time."
        ),
        call. = FALSE
      )
    }
    best <- aft_saturated(object, y1, y2, family)$best
    # Signed by the change in location that would raise the row's log-likelihood. The errors are
    # all log-concave, so this is the sign of the Newton step toward the saturated fit.
    return(-sign(pieces$g1 + pieces$g2) * sqrt(pmax(2 * (best - pieces$g), 0)))
  }

  w <- object$weights
  score <- object$x * (w * -(pieces$g1 + pieces$g2 + late$g1) / sigma)
  if (object$dist != "exponential") {
    b <- pieces$g1 * z + pieces$g2 * z2 + late$g1 * late$z
    score <- cbind(score, w * (-b - is_event))
  }
  if (object$dist == "gengamma") {
    d_q <- gengamma_dq(function(q) {
      family_q <- gengamma_family(q)
      aft_pieces(family_q, z, z2, code)$g +
        aft_entry_pieces(family_q, object$entry, object$threshold, eta, sigma)$g
    }, object$Q)
    score <- cbind(score, w * d_q)
  }
  if (object$has_threshold) {
    # d log(t - gamma) / d gamma is -1 / (t - gamma), at each bound and at entry.
    d_y <- (pieces$g1 / sigma - is_event) * (-1 / shifted)
    d_y2 <- (pieces$g2 / sigma) * (-1 / shifted2)
    d_y0 <- late$g1 / sigma * late$d_gamma
    score <- cbind(score, w * (d_y + d_y2 + d_y0))
  }
  colnames(score) <- rownames(object$var)
  if (type == "score") {
    return(score)
  }
  dfbeta <- score %*% object$var
  if (type == "dfbeta") {
    return(dfbeta)
  }
  sweep(dfbeta, 2L, sqrt(diag(object$var)), "/")
}

# Each row's saturated log-likelihood on the z scale, the largest it can reach when the row gets
# its own location, and the log time (or the time, for a location-scale distribution) where it's
# reached. An exact row puts its time at the error's
# mode, z = 0, and a right- or left-censored row reaches probability 1 as its location runs off to
# infinity. An interval-censored row puts the most probability it can between its bounds. With
# w = (y2 - y1) / sigma, that's tanh(w / 4) for the logistic and 2 Phi(w / 2) - 1 for the normal
# (both centered on the midpoint), and exp(-c) (1 - exp(-w)) for the extreme value with
# c = w / (exp(w) - 1), at the location y1 - sigma log(c). The generalized gamma's is found
# numerically.
aft_saturated <- function(object, y1, y2, family) {
  code <- object$code
  sigma <- object$scale
  error <- aft_error(object$dist)
  best <- ifelse(code == 1, family$event(0)$g, 0)
  center <- y1
  rows <- which(code == 3)
  if (length(rows) == 0L) {
    return(list(best = best, center = center))
  }
  a <- y1[rows]
  b <- y2[rows]
  w <- (b - a) / sigma
  if (error == "loglogistic") {
    best[rows] <- log(tanh(w / 4))
    center[rows] <- (a + b) / 2
  } else if (error == "lognormal") {
    best[rows] <- stats::pchisq(w^2 / 4, 1, log.p = TRUE)
    center[rows] <- (a + b) / 2
  } else if (error %in% c("weibull", "exponential")) {
    c <- w / expm1(w)
    best[rows] <- -c + log(-expm1(-w))
    center[rows] <- a - sigma * log(c)
  } else {
    for (k in seq_along(rows)) {
      found <- stats::optimize(
        function(eta) aft_log_between(family, (a[k] - eta) / sigma, (b[k] - eta) / sigma),
        c(a[k] - 5 * sigma, b[k] + 5 * sigma),
        maximum = TRUE,
        tol = 1e-12
      )
      best[rows[k]] <- found$objective
      center[rows[k]] <- found$maximum
    }
  }
  list(best = best, center = center)
}

# -- nested distributions --------------------------------------------------------------------------

#' Test the distributions nested in a generalized gamma model
#'
#' `test_distributions()` refits a generalized gamma [aft()] model with each distribution it
#' nests, using the same covariates and weights, and tests each against it with a likelihood ratio
#' test. The Weibull is the generalized gamma with \eqn{Q = 1}, and the log-normal its limit as
#' \eqn{Q \to 0}, so each has one parameter fewer. The exponential also fixes \eqn{\sigma = 1}, so
#' it has two fewer. A small p-value says the simpler distribution fits worse than the generalized
#' gamma. The log-logistic isn't nested in the generalized gamma, so it isn't tested here (compare
#' it by AIC instead).
#'
#' @param fit An [aft()] fit with `dist = "gengamma"`.
#'
#' @return A data frame with one row per nested distribution (`"weibull"`, `"lognormal"`, and
#'   `"exponential"`): `dist`, `loglik` and `aic` of its fit, and the likelihood ratio test against
#'   the generalized gamma, `lr_statistic`, `df`, and `p_value`.
#'
#' @examples
#' lung <- data.frame(
#'   time = c(306, 455, 1010, 210, 883, 1022, 310, 361, 218, 166, 170, 654, 728, 71, 567),
#'   status = c(2, 2, 1, 2, 2, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2),
#'   age = c(74, 68, 56, 57, 60, 74, 68, 71, 53, 61, 57, 68, 68, 60, 57)
#' )
#' fit <- aft(Surv(time, status) ~ age, data = lung, dist = "gengamma")
#' test_distributions(fit)
#' @export
test_distributions <- function(fit) {
  if (!inherits(fit, "aft") || fit$dist != "gengamma") {
    stop("`fit` must be an `aft()` fit with `dist = \"gengamma\"`.", call. = FALSE)
  }
  dists <- c("weibull", "lognormal", "exponential")
  rows <- lapply(dists, function(dist) {
    fixed_scale <- dist == "exponential"
    sub <- aft_newton(
      fit$x, fit$time, fit$time2, fit$code, fit$weights, aft_family(dist), fixed_scale, 50, 1e-10,
      fit$entry
    )
    n_params <- ncol(fit$x) + !fixed_scale
    df <- if (fixed_scale) 2L else 1L
    statistic <- max(2 * (fit$loglik[2L] - sub$loglik), 0)
    data.frame(
      dist = dist,
      loglik = sub$loglik,
      aic = -2 * sub$loglik + 2 * n_params,
      lr_statistic = statistic,
      df = df,
      p_value = stats::pchisq(statistic, df, lower.tail = FALSE),
      stringsAsFactors = FALSE
    )
  })
  do.call(rbind, rows)
}
