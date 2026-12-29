# Regression for the restricted mean survival time: rmst_regression() and its methods. The numeric
# fixture fixtures/r/rmst_regression.json is replayed by tests/testthat/test-rmst-regression.R.

#' Regression for the restricted mean survival time
#'
#' `rmst_regression()` models the restricted mean survival time (RMST) up to a horizon `tau`, the
#' mean of \eqn{\min(T, \tau)}, given covariates:
#' \eqn{g(E[\min(T, \tau) \mid x]) = x^\top \beta}. With the identity link a coefficient is a
#' difference in RMST, in the units of time. With the log link an exponentiated coefficient is a
#' ratio of RMSTs. The model doesn't assume proportional hazards, so it suits curves that cross.
#' With `estimand = "rmtl"` it models the restricted mean time lost (RMTL), `tau` minus the RMST.
#'
#' Each row's restricted time is \eqn{y_i = \min(T_i, \tau)}. It's known for a row with an event
#' before `tau` and for one still followed at `tau`, and those rows have \eqn{\delta_i = 1}. It's
#' unknown for a row censored before `tau`.
#'
#' With `method = "ipcw"`, the rows with \eqn{\delta_i = 1} are weighted by
#' \eqn{1 / \hat G(y_i)}, where \eqn{\hat G} is the Kaplan-Meier estimate of the censoring
#' distribution, and the rest get no weight. The coefficients solve
#' \eqn{\sum_i w_i x_i (y_i - \mu_i) = 0}, which is weighted least squares for the identity link.
#' The standard errors come from a sandwich that includes the uncertainty in \eqn{\hat G}.
#' `censoring_strata` estimates \eqn{\hat G} within each stratum, which is needed when censoring
#' differs between the groups, as it often does between the arms of a trial.
#'
#' With `method = "pseudo"`, each row's restricted time is replaced by its pseudo-value
#' \eqn{\hat\mu + n \, \partial \hat\mu / \partial w_i}, from the influence of the row on the
#' Kaplan-Meier RMST \eqn{\hat\mu}. The pseudo-values are regressed with a generalized estimating
#' equation under independence, Gaussian with the chosen link, and the standard errors are the
#' robust (sandwich) ones.
#'
#' @param formula A formula with a right-censored [Surv()] response on the left and the
#'   covariates on the right, such as `Surv(time, status) ~ arm + age`. Factors are coded with
#'   treatment contrasts. The model always has an intercept.
#' @param data A data frame holding the variables in `formula` and `censoring_strata`.
#' @param subset An optional expression selecting the rows of `data` to use.
#' @param na.action What to do with rows that have missing values. The default drops them.
#' @param tau The horizon, a positive time no later than the largest time in the data.
#' @param method `"ipcw"` (the default) for inverse probability of censoring weighting, or
#'   `"pseudo"` for pseudo-values with a generalized estimating equation.
#' @param link `"identity"` (the default) or `"log"`.
#' @param estimand `"rmst"` (the default) for the restricted mean survival time, or `"rmtl"` for
#'   the restricted mean time lost.
#' @param censoring_strata For `method = "ipcw"`, the groups within which the censoring
#'   distribution is estimated, a column of `data` or a vector. The default uses one curve for
#'   every row.
#' @param conf_level The confidence level, between 0 and 1. The default is `0.95`.
#'
#' @return An `rmst_regression` object. Use [as.data.frame()] for the coefficient table, [coef()]
#'   and [vcov()] for the estimates and their variance, and [predict()] for the predicted RMST (or
#'   RMTL). The object also holds `n`, `n_event`, and `n_censoring_strata`, with `weights` (the
#'   IPCW weights) or `pseudo_values`, whichever the method used.
#'
#' @examples
#' lung <- data.frame(
#'   time = c(306, 455, 1010, 210, 883, 1022, 310, 361, 218, 166, 170, 654, 728, 71, 567, 144,
#'     613, 707, 61, 88),
#'   status = c(2, 2, 1, 2, 2, 1, 2, 2, 2, 2, 2, 2, 1, 2, 2, 1, 2, 2, 2, 2),
#'   age = c(74, 68, 56, 57, 60, 74, 68, 71, 53, 61, 57, 68, 68, 60, 57, 67, 70, 63, 56, 57),
#'   sex = c(1, 1, 1, 1, 1, 1, 2, 2, 1, 1, 1, 2, 2, 1, 1, 1, 1, 1, 1, 1)
#' )
#'
#' # The difference in RMST up to 500 days between the sexes
#' fit <- rmst_regression(Surv(time, status) ~ sex, data = lung, tau = 500)
#' fit
#'
#' # Ratios of RMST, from pseudo-values
#' ratios <- rmst_regression(
#'   Surv(time, status) ~ sex,
#'   data = lung, tau = 500, method = "pseudo", link = "log"
#' )
#' as.data.frame(ratios, exponentiate = TRUE)
#' @export
rmst_regression <- function(formula,
                            data,
                            subset,
                            na.action = stats::na.omit,
                            tau,
                            method = c("ipcw", "pseudo"),
                            link = c("identity", "log"),
                            estimand = c("rmst", "rmtl"),
                            censoring_strata,
                            conf_level = 0.95) {
  method <- match.arg(method)
  link <- match.arg(link)
  estimand <- match.arg(estimand)
  if (missing(tau)) {
    stop("`rmst_regression()` needs `tau`.", call. = FALSE)
  }
  check_number(tau, "tau", min = 0)
  if (!(tau > 0)) {
    stop("`tau` must be a single number above 0.", call. = FALSE)
  }
  check_conf_level(conf_level)
  frame <- gw_model_frame(
    match.call(expand.dots = FALSE), parent.frame(), formula, if (missing(data)) NULL else data
  )
  if (length(frame$strata) > 0L || !is.null(frame$cluster)) {
    stop("`rmst_regression()` doesn't support `strata()` or `cluster()` terms.", call. = FALSE)
  }
  strata <- frame$censoring_strata
  if (!is.null(strata) && method == "pseudo") {
    stop("`censoring_strata` is only used with `method = \"ipcw\"`.", call. = FALSE)
  }
  parts <- surv_parts(frame$response, "rmst_regression()", types = "right")
  time <- unname(parts$stop)
  event <- unname(parts$event) == 1
  if (any(time < 0)) {
    stop("`rmst_regression()` needs non-negative times.", call. = FALSE)
  }
  group <- if (is.null(strata)) rep(1L, length(time)) else as.integer(factor(strata))
  for (g in unique(group)) {
    if (tau > max(time[group == g])) {
      stop(
        sprintf(
          "`tau` (%s) must be no later than the largest time%s.",
          format(tau), if (is.null(strata)) "" else " in every censoring stratum"
        ),
        call. = FALSE
      )
    }
  }
  design <- covariate_design(frame)
  x <- cbind("(Intercept)" = 1, design$x)
  restricted <- pmin(time, tau)
  known <- event | time >= tau

  weights <- NULL
  pseudo_values <- NULL
  if (method == "ipcw") {
    weights <- rmst_censoring_weights(restricted, known, group)
    response <- if (estimand == "rmst") restricted else tau - restricted
    if (link == "identity") {
      beta <- drop(solve(crossprod(x, x * weights), crossprod(x, weights * response)))
      fitted <- drop(x %*% beta)
      bread <- crossprod(x)
    } else {
      beta <- rmst_log_fit(x, response, weights, gauss_newton = FALSE)
      fitted <- exp(drop(x %*% beta))
      bread <- crossprod(x, x * fitted)
    }
    score <- x * (weights * (response - fitted))
    meat <- rmst_ipcw_meat(score, restricted, known, group)
  } else {
    pseudo_values <- rmst_km_pseudo(time, event, tau)
    response <- if (estimand == "rmst") pseudo_values else tau - pseudo_values
    if (link == "identity") {
      beta <- drop(solve(crossprod(x), crossprod(x, response)))
      fitted <- drop(x %*% beta)
      bread <- crossprod(x)
      score <- x * (response - fitted)
    } else {
      beta <- rmst_log_fit(x, response, rep(1, length(response)), gauss_newton = TRUE)
      fitted <- exp(drop(x %*% beta))
      bread <- crossprod(x, x * fitted^2)
      score <- x * (fitted * (response - fitted))
    }
    meat <- crossprod(score)
  }
  inverse <- solve(bread)
  var <- inverse %*% meat %*% inverse
  var <- (var + t(var)) / 2
  dimnames(var) <- list(colnames(x), colnames(x))
  names(beta) <- colnames(x)

  structure(
    list(
      coefficients = beta,
      var = var,
      weights = weights,
      pseudo_values = pseudo_values,
      tau = tau,
      method = method,
      link = link,
      estimand = estimand,
      conf_level = conf_level,
      n = length(time),
      n_event = sum(event),
      n_censoring_strata = length(unique(group)),
      x = x,
      terms = design$terms,
      xlevels = design$xlevels,
      contrasts = design$contrasts,
      n_dropped = frame$n_dropped,
      formula = formula,
      call = match.call()
    ),
    class = "rmst_regression"
  )
}

# The cumulative sums down each column of a matrix, kept a matrix when it has one row.
rmst_column_cumsum <- function(m) {
  matrix(apply(m, 2L, cumsum), nrow = nrow(m))
}

# The IPCW weights, delta_i / G(y_i), with G the Kaplan-Meier curve of the censoring times in the
# row's group. `time` is restricted to tau, and a row that reaches tau counts as an event. G is
# taken at the row's own time, so it includes the censorings tied with it.
rmst_censoring_weights <- function(time, known, group) {
  weights <- numeric(length(time))
  for (g in unique(group)) {
    rows <- which(group == g)
    t <- time[rows]
    grid <- sort(unique(t))
    at_risk <- rev(cumsum(rev(tabulate(match(t, grid), length(grid)))))
    n_censored <- tabulate(match(t[!known[rows]], grid), length(grid))
    curve <- cumprod(1 - n_censored / at_risk)
    weights[rows] <- ifelse(known[rows], 1 / curve[match(t, grid)], 0)
  }
  weights
}

# The middle of the IPCW sandwich, with the influence of the estimated censoring curves. Within a
# group, row i's influence is s_i + (1 - delta_i) S_i / R_i - sum over y_j <= y_i of
# (1 - delta_j) S_j / R_j^2, where s_i is its score, S_i the sum of the scores of the rows with
# y_j >= y_i, and R_i the number of them.
rmst_ipcw_meat <- function(score, time, known, group) {
  p <- ncol(score)
  meat <- matrix(0, p, p)
  for (g in unique(group)) {
    rows <- which(group == g)
    rows <- rows[order(time[rows])]
    t <- time[rows]
    s <- score[rows, , drop = FALSE]
    m <- length(t)
    first <- match(t, t)
    last <- m + 1L - match(t, rev(t))
    tail <- rmst_column_cumsum(s[rev(seq_len(m)), , drop = FALSE])[rev(seq_len(m)), , drop = FALSE]
    at_risk <- m - first + 1
    second <- tail[first, , drop = FALSE] * (!known[rows]) / at_risk
    third <- rmst_column_cumsum(second / at_risk)[last, , drop = FALSE]
    kappa <- s + second - third
    meat <- meat + crossprod(kappa)
  }
  meat
}

# Solve a log-link estimating equation by Newton steps with step halving, from the mean. With
# `gauss_newton = FALSE` it's the quasi-Poisson equation sum_i w_i x_i (y_i - mu_i) = 0 (the IPCW
# one), and with `gauss_newton = TRUE` the Gaussian one with a log link,
# sum_i mu_i x_i (y_i - mu_i) = 0 (the pseudo-value one).
rmst_log_fit <- function(x, y, w, gauss_newton, max_iter = 200L) {
  mean_y <- sum(w * y) / sum(w)
  if (!(mean_y > 0)) {
    stop("A log link needs a positive mean response.", call. = FALSE)
  }
  beta <- c(log(mean_y), numeric(ncol(x) - 1L))
  objective <- function(b) {
    eta <- drop(x %*% b)
    if (gauss_newton) -sum(w * (y - exp(eta))^2) else sum(w * (y * eta - exp(eta)))
  }
  current <- objective(beta)
  for (it in seq_len(max_iter)) {
    mu <- exp(drop(x %*% beta))
    if (gauss_newton) {
      gradient <- crossprod(x, w * mu * (y - mu))
      info <- crossprod(x, x * (w * mu^2))
    } else {
      gradient <- crossprod(x, w * (y - mu))
      info <- crossprod(x, x * (w * mu))
    }
    step <- drop(solve(info, gradient))
    size <- 1
    repeat {
      trial <- beta + size * step
      value <- objective(trial)
      if (is.finite(value) && value >= current - 1e-12 * abs(current)) {
        break
      }
      size <- size / 2
      if (size < 1e-10) {
        return(beta)
      }
    }
    beta <- trial
    current <- value
    if (max(abs(size * step)) < 1e-12 * max(1, max(abs(beta)))) {
      return(beta)
    }
  }
  warning("The log-link fit of `rmst_regression()` didn't converge.", call. = FALSE)
  beta
}

# Each row's infinitesimal-jackknife pseudo-value of the Kaplan-Meier RMST up to tau. Row i's
# influence on the RMST is sum over t_j <= y_i of a_j W_j, less delta_i b_j W_j at its own event
# time when that's no later than tau, over the distinct event times t_j <= tau, with
# a_j = d_j / (n_j (n_j - d_j)), b_j = 1 / (n_j - d_j), and W_j the area under the curve from t_j
# to tau. The pseudo-value is the RMST plus n times the influence.
rmst_km_pseudo <- function(time, event, tau) {
  n <- length(time)
  counted <- event & time <= tau
  grid <- sort(unique(time[counted]))
  at_risk <- n - findInterval(grid, sort(time), left.open = TRUE)
  deaths <- tabulate(match(time[counted], grid), length(grid))
  surv <- cumprod(1 - deaths / at_risk)
  pieces <- surv * diff(c(grid, tau))
  rmst <- (if (length(grid) > 0L) grid[1L] else tau) + sum(pieces)
  after <- rev(cumsum(rev(pieces)))
  survivors <- at_risk - deaths
  a <- ifelse(survivors > 0, deaths / (at_risk * pmax(survivors, 1)), 0)
  b <- ifelse(survivors > 0, 1 / pmax(survivors, 1), 0)
  risk_part <- c(0, cumsum(a * after))[findInterval(time, grid) + 1L]
  own <- numeric(n)
  j <- match(time[counted], grid)
  own[counted] <- b[j] * after[j]
  rmst + n * (risk_part - own)
}

# -- methods ---------------------------------------------------------------------------------------

#' @export
coef.rmst_regression <- function(object, ...) {
  object$coefficients
}

#' @export
vcov.rmst_regression <- function(object, ...) {
  object$var
}

#' @export
nobs.rmst_regression <- function(object, ...) {
  object$n
}

#' Coefficient table of an RMST regression
#'
#' `as.data.frame()` gives one row per coefficient, including the intercept: the estimate (a
#' difference in the restricted mean for the identity link, or on the log scale for the log link),
#' its standard error, the Wald statistic, the two-sided p-value, and the confidence limits.
#'
#' @param x An [rmst_regression()] fit.
#' @param row.names,optional Unused, for compatibility with the generic.
#' @param exponentiate For a log-link model, give the estimates and the confidence limits as
#'   ratios. The standard error, the statistic, and the p-value are those of the coefficient
#'   either way. The default is `FALSE`.
#' @param conf_level The confidence level. The default is the level the model was fit with.
#' @param ... Unused.
#'
#' @return A data frame with the columns `term`, `estimate`, `std_error`, `statistic`, `p_value`,
#'   `conf_low`, and `conf_high`.
#'
#' @examples
#' lung <- data.frame(
#'   time = c(306, 455, 1010, 210, 883, 1022, 310, 361, 218, 166, 170, 654, 728, 71, 567, 144,
#'     613, 707, 61, 88),
#'   status = c(2, 2, 1, 2, 2, 1, 2, 2, 2, 2, 2, 2, 1, 2, 2, 1, 2, 2, 2, 2),
#'   sex = c(1, 1, 1, 1, 1, 1, 2, 2, 1, 1, 1, 2, 2, 1, 1, 1, 1, 1, 1, 1)
#' )
#' fit <- rmst_regression(Surv(time, status) ~ sex, data = lung, tau = 500, link = "log")
#' as.data.frame(fit)
#' as.data.frame(fit, exponentiate = TRUE)
#' @name rmst_regression_table
#' @export
as.data.frame.rmst_regression <- function(x,
                                          row.names = NULL,
                                          optional = FALSE,
                                          ...,
                                          exponentiate = FALSE,
                                          conf_level = x$conf_level) {
  check_flag(exponentiate, "exponentiate")
  if (exponentiate && x$link != "log") {
    stop("`exponentiate = TRUE` needs a log-link model.", call. = FALSE)
  }
  check_conf_level(conf_level)
  estimate <- x$coefficients
  std_error <- sqrt(diag(x$var))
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
print.rmst_regression <- function(x, digits = getOption("digits"), ...) {
  cat("<rmst_regression> ", deparse_formula(x$formula), "\n", sep = "")
  cat(sprintf(
    "%s at tau = %s, %s, %s link.\n",
    toupper(x$estimand), format(x$tau), if (x$method == "ipcw") "IPCW" else "pseudo-values",
    x$link
  ))
  cat(sprintf("n = %d, events = %d\n\n", x$n, as.integer(x$n_event)))
  table <- as.data.frame(x)
  coefs <- table[c("estimate", "std_error", "statistic", "p_value")]
  rownames(coefs) <- table$term
  print(coefs, digits = max(3L, digits - 3L))
  if (x$method == "ipcw") {
    cat("\n")
    cat(if (x$n_censoring_strata == 1L) {
      "Censoring weights from one Kaplan-Meier curve.\n"
    } else {
      sprintf(
        "Censoring weights from a Kaplan-Meier curve in each of %d strata.\n", x$n_censoring_strata
      )
    })
  }
  cat_dropped(x$n_dropped)
  invisible(x)
}

#' Predictions from an RMST regression
#'
#' `predict()` gives, for each row of `newdata` (or of the data the model was fit to), the
#' restricted mean up to `tau` (the RMST, or the RMTL for a model with `estimand = "rmtl"`) or
#' the linear predictor \eqn{x^\top \beta}. The two are the same for the identity link. For the
#' log link the restricted mean is \eqn{\exp(x^\top \beta)}.
#'
#' @param object An [rmst_regression()] fit.
#' @param newdata A data frame with the covariates of the rows to predict for. The default is the
#'   data the model was fit to.
#' @param type What to predict: `"response"` (the default) or `"lp"`.
#' @param ... Unused.
#'
#' @return A numeric vector with one value per row of `newdata`.
#'
#' @examples
#' lung <- data.frame(
#'   time = c(306, 455, 1010, 210, 883, 1022, 310, 361, 218, 166, 170, 654, 728, 71, 567, 144,
#'     613, 707, 61, 88),
#'   status = c(2, 2, 1, 2, 2, 1, 2, 2, 2, 2, 2, 2, 1, 2, 2, 1, 2, 2, 2, 2),
#'   sex = c(1, 1, 1, 1, 1, 1, 2, 2, 1, 1, 1, 2, 2, 1, 1, 1, 1, 1, 1, 1)
#' )
#' fit <- rmst_regression(Surv(time, status) ~ sex, data = lung, tau = 500, link = "log")
#' predict(fit, newdata = data.frame(sex = c(1, 2)))
#' @name rmst_regression_predict
#' @export
predict.rmst_regression <- function(object, newdata, type = c("response", "lp"), ...) {
  type <- match.arg(type)
  if (missing(newdata)) {
    x <- object$x
  } else {
    if (!is.data.frame(newdata)) {
      stop("`newdata` must be a data frame.", call. = FALSE)
    }
    beta <- object$coefficients[-1L]
    x <- cbind(1, cox_new_design(
      list(
        terms = object$terms, xlevels = object$xlevels, contrasts = object$contrasts,
        coefficients = beta
      ),
      newdata
    ))
  }
  eta <- unname(drop(x %*% object$coefficients))
  if (type == "lp" || object$link == "identity") eta else exp(eta)
}
