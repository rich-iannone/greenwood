# Tobit regression: tobit() and its methods. The likelihood is the location-scale one of aft(), on
# the response itself rather than its log. The numeric fixture fixtures/r/tobit.json is replayed by
# tests/testthat/test-tobit.R.

#' Tobit regression for a censored continuous response
#'
#' `tobit()` fits a linear regression to a response that's only seen within limits, such as a lab
#' value below an assay's limit of detection, which is recorded at the limit. The model says the
#' response comes from a latent \eqn{y^* = x^\top \beta + \sigma \varepsilon}, where the error
#' \eqn{\varepsilon} is standard normal (or logistic), and that only
#' \eqn{y = \min(\max(y^*, a), b)} is observed, for a lower limit \eqn{a} and an upper limit
#' \eqn{b}.
#'
#' A coefficient is the change in the latent response for a one-unit increase in its covariate.
#' That's the effect on the response without the limits, not on the observed values, which the
#' limits pull in. `predict(type = "mean")` gives the mean of the observed response.
#'
#' A value at or below `left` adds \eqn{\log F((a - x^\top \beta) / \sigma)} to the
#' log-likelihood, a value at or above `right` adds \eqn{\log(1 - F((b - x^\top \beta) / \sigma))},
#' and any other value adds the log density \eqn{\log f((y - x^\top \beta) / \sigma) - \log \sigma},
#' where \eqn{F} and \eqn{f} are the error's distribution and density functions. The estimates come
#' from Newton-Raphson iterations on \eqn{(\beta, \log \sigma)}, starting from least squares and
#' halving the step whenever it lowers the likelihood. The variance is the inverse of the observed
#' information on that scale.
#'
#' @param formula A formula with the numeric response on the left and the covariates on the right,
#'   such as `value ~ arm + age`. Factors are coded with treatment contrasts, and an intercept is
#'   always included.
#' @param data A data frame holding the variables in `formula`.
#' @param weights Optional case weights, a column of `data` or a numeric vector.
#' @param subset An optional expression selecting the rows of `data` to use.
#' @param na.action What to do with rows that have missing values. The default drops them.
#' @param left The lower limit. A value at or below it is censored there. The default is `0`. Use
#'   `-Inf` for no lower limit.
#' @param right The upper limit. A value at or above it is censored there. The default is `Inf`,
#'   no upper limit.
#' @param dist The error distribution: `"gaussian"` (the default) or `"logistic"`.
#' @param conf_level The confidence level, between 0 and 1. The default is `0.95`.
#' @param max_iter The largest number of Newton-Raphson iterations. The default is `50`.
#' @param tol The convergence tolerance: iterations stop once the log-likelihood changes by less
#'   than `tol` times its size. The default is `1e-10`.
#'
#' @return A `tobit` object. Use [as.data.frame()] for the coefficient table, [coef()] and
#'   [vcov()] for the estimates and their variance, and [predict()] for the linear predictor or the
#'   mean of the observed response. [logLik()], [AIC()], [BIC()], and [nobs()] work as usual.
#'
#'   The object also holds `scale` (\eqn{\sigma}), `loglik` (the log-likelihood of the
#'   intercept-only model and of the fit), the likelihood ratio test `lr_test` (with `statistic`,
#'   `df`, and `p_value`), `n`, `n_left`, `n_uncensored`, `n_right`, `iterations`, and
#'   `converged`. `vcov()` covers \eqn{\beta} and \eqn{\log \sigma}.
#'
#' @examples
#' lab <- data.frame(
#'   arm = rep(c("A", "B"), each = 10),
#'   value = c(
#'     8.0, 8.0, 8.0, 8.0, 8.9, 9.5, 9.9, 10.3, 11.0, 11.2,
#'     8.0, 9.2, 9.9, 10.0, 10.6, 10.6, 11.3, 11.8, 12.9, 13.0
#'   )
#' )
#'
#' # Values at the limit of detection, 8, are only known to lie at or below it
#' fit <- tobit(value ~ arm, data = lab, left = 8)
#' fit
#' as.data.frame(fit)
#'
#' # The latent and the observed means in each arm
#' arms <- data.frame(arm = c("A", "B"))
#' predict(fit, newdata = arms)
#' predict(fit, newdata = arms, type = "mean")
#' @export
tobit <- function(formula,
                  data,
                  weights,
                  subset,
                  na.action = stats::na.omit,
                  left = 0,
                  right = Inf,
                  dist = c("gaussian", "logistic"),
                  conf_level = 0.95,
                  max_iter = 50,
                  tol = 1e-10) {
  dist <- match.arg(dist)
  check_number(left, "left", finite = FALSE)
  check_number(right, "right", finite = FALSE)
  if (!(left < right)) {
    stop("`left` must be below `right`.", call. = FALSE)
  }
  check_conf_level(conf_level)
  check_number(max_iter, "max_iter", min = 1)
  check_number(tol, "tol", min = 0)

  mf <- match.call(expand.dots = FALSE)
  mf <- mf[c(1L, match(c("formula", "data", "weights", "subset", "na.action"), names(mf), 0L))]
  mf$drop.unused.levels <- TRUE
  mf[[1L]] <- quote(stats::model.frame)
  mf <- eval(mf, parent.frame())
  y <- stats::model.response(mf)
  if (is.null(y) || !is.numeric(y) || !is.null(dim(y)) || inherits(y, "Surv")) {
    stop("The left-hand side of `formula` must be a numeric response.", call. = FALSE)
  }
  y <- as.numeric(y)
  w <- stats::model.weights(mf)
  has_weights <- !is.null(w)
  if (has_weights && (!is.numeric(w) || any(!is.finite(w)) || any(w < 0))) {
    stop("`weights` must be non-negative numbers.", call. = FALSE)
  }
  w <- if (has_weights) as.numeric(w) else rep(1, length(y))

  design <- aft_design_matrix(list(mf = mf))
  x <- design$x
  code <- ifelse(y <= left, 2, ifelse(y >= right, 0, 1))
  y_fit <- ifelse(code == 2, left, ifelse(code == 0, right, y))
  if (!any(code == 1 & w > 0)) {
    stop("`tobit()` needs at least one value between the limits.", call. = FALSE)
  }
  family <- aft_family(if (dist == "gaussian") "lognormal" else "loglogistic")

  fit_x <- function(x) {
    start <- stats::lm.wfit(x, y_fit, w)
    theta <- start$coefficients
    theta[is.na(theta)] <- 0
    spread <- sqrt(sum(w * start$residuals^2) / sum(w))
    newton_maximize(
      c(theta, log(max(spread, 1e-3))),
      function(theta) tobit_terms(theta, x, y_fit, code, w, family),
      max_iter,
      tol
    )
  }
  fit <- fit_x(x)
  if (!fit$converged) {
    warning(sprintf("`tobit()` didn't converge in %d iterations.", as.integer(max_iter)),
      call. = FALSE
    )
  }
  null_fit <- if (ncol(x) > 1L) fit_x(x[, 1L, drop = FALSE]) else fit

  p <- ncol(x)
  var <- tryCatch(solve((fit$info + t(fit$info)) / 2), error = function(e) NULL)
  if (is.null(var)) {
    stop("The information matrix is singular, so the model can't be fit.", call. = FALSE)
  }
  names_theta <- c(colnames(x), "log(scale)")
  dimnames(var) <- list(names_theta, names_theta)
  beta <- fit$theta[seq_len(p)]
  names(beta) <- colnames(x)
  df <- p - 1L
  structure(
    list(
      coefficients = beta,
      scale = unname(exp(fit$theta[p + 1L])),
      var = var,
      loglik = c(null_fit$loglik, fit$loglik),
      lr_test = if (df > 0L) cox_chisq(2 * (fit$loglik - null_fit$loglik), df) else NULL,
      linear_predictors = unname(linear_predictor(x, beta)),
      n = length(y),
      n_left = sum(code == 2),
      n_uncensored = sum(code == 1),
      n_right = sum(code == 0),
      iterations = fit$iterations,
      converged = fit$converged,
      dist = dist,
      left = left,
      right = right,
      conf_level = conf_level,
      x = x,
      y = y,
      weights = w,
      terms = design$terms,
      xlevels = design$xlevels,
      contrasts = design$contrasts,
      has_weights = has_weights,
      n_dropped = length(attr(mf, "na.action")),
      formula = formula,
      call = match.call()
    ),
    class = "tobit"
  )
}

# The log-likelihood of the Tobit model with its gradient and Hessian in theta = (beta, log sigma).
# `y` holds each row's value or the limit it's censored at, and `code` is 1 for an exact row, 2 for
# one censored at the lower limit, and 0 for one censored at the upper limit. The density is on the
# scale of the response, so exact rows carry the Jacobian -log(sigma).
tobit_terms <- function(theta, x, y, code, w, family) {
  p <- ncol(x)
  s <- theta[p + 1L]
  sigma <- exp(s)
  z <- (y - drop(x %*% theta[seq_len(p)])) / sigma
  is_event <- code == 1
  pieces <- aft_pieces(family, z, z, code)
  loglik <- sum(w * (pieces$g - is_event * s))
  if (!is.finite(loglik)) {
    return(list(loglik = -Inf))
  }
  b <- pieces$g1 * z
  gradient <- c(drop(crossprod(x, w * -pieces$g1 / sigma)), sum(w * (-b - is_event)))
  h_bb <- crossprod(x, x * (w * pieces$g11 / sigma^2))
  h_bs <- drop(crossprod(x, w * (pieces$g11 * z + pieces$g1) / sigma))
  h_ss <- sum(w * (pieces$g11 * z^2 + b))
  list(loglik = loglik, gradient = gradient, hessian = rbind(cbind(h_bb, h_bs), c(h_bs, h_ss)))
}

# The mean of the observed response, E[min(max(y*, a), b)], at locations `mu`. With
# alpha = (a - mu) / sigma and beta = (b - mu) / sigma, it's
# a F(alpha) + b (1 - F(beta)) + mu (F(beta) - F(alpha)) + sigma (H(beta) - H(alpha)), where
# H(z) = -phi(z) for the normal and z F(z) - log(1 + exp(z)) for the logistic, both 0 at the
# infinities.
tobit_mean <- function(dist, mu, sigma, left, right) {
  alpha <- (left - mu) / sigma
  beta <- (right - mu) / sigma
  cdf <- if (dist == "gaussian") stats::pnorm else stats::plogis
  partial <- function(z) {
    if (dist == "gaussian") {
      return(-stats::dnorm(z))
    }
    out <- ifelse(
      z > 0,
      -z * stats::plogis(-z) - log1p(exp(-z)),
      z * stats::plogis(z) - log1p(exp(z))
    )
    ifelse(is.infinite(z), 0, out)
  }
  below <- if (is.finite(left)) left * cdf(alpha) else 0
  above <- if (is.finite(right)) right * (1 - cdf(beta)) else 0
  below + above + mu * (cdf(beta) - cdf(alpha)) + sigma * (partial(beta) - partial(alpha))
}

# -- methods ---------------------------------------------------------------------------------------

#' @export
coef.tobit <- function(object, ...) {
  object$coefficients
}

#' @export
vcov.tobit <- function(object, ...) {
  object$var
}

#' @export
nobs.tobit <- function(object, ...) {
  object$n
}

#' @export
logLik.tobit <- function(object, ...) {
  structure(
    object$loglik[2L],
    df = nrow(object$var),
    nobs = object$n,
    class = "logLik"
  )
}

#' Coefficient table of a Tobit model
#'
#' `as.data.frame()` gives one row per coefficient, including the intercept: the estimate (the
#' change in the latent response), its standard error, the Wald statistic, the two-sided p-value,
#' and the confidence limits.
#'
#' @param x A [tobit()] fit.
#' @param row.names,optional Unused, for compatibility with the generic.
#' @param conf_level The confidence level. The default is the level the model was fit with.
#' @param ... Unused.
#'
#' @return A data frame with the columns `term`, `estimate`, `std_error`, `statistic`, `p_value`,
#'   `conf_low`, and `conf_high`.
#'
#' @examples
#' lab <- data.frame(
#'   arm = rep(c("A", "B"), each = 10),
#'   value = c(
#'     8.0, 8.0, 8.0, 8.0, 8.9, 9.5, 9.9, 10.3, 11.0, 11.2,
#'     8.0, 9.2, 9.9, 10.0, 10.6, 10.6, 11.3, 11.8, 12.9, 13.0
#'   )
#' )
#' fit <- tobit(value ~ arm, data = lab, left = 8)
#' as.data.frame(fit)
#' as.data.frame(fit, conf_level = 0.9)
#' @name tobit_table
#' @export
as.data.frame.tobit <- function(x,
                                row.names = NULL,
                                optional = FALSE,
                                ...,
                                conf_level = x$conf_level) {
  check_conf_level(conf_level)
  p <- length(x$coefficients)
  estimate <- x$coefficients
  std_error <- sqrt(diag(x$var))[seq_len(p)]
  statistic <- estimate / std_error
  z <- z_value(conf_level)
  data.frame(
    term = names(estimate),
    estimate = unname(estimate),
    std_error = unname(std_error),
    statistic = unname(statistic),
    p_value = unname(2 * stats::pnorm(-abs(statistic))),
    conf_low = unname(estimate - z * std_error),
    conf_high = unname(estimate + z * std_error),
    stringsAsFactors = FALSE
  )
}

#' @export
print.tobit <- function(x, digits = getOption("digits"), ...) {
  cat("<tobit> ", deparse_formula(x$formula), "\n", sep = "")
  cat(sprintf(
    "%s errors, left = %s, right = %s.\n",
    if (x$dist == "gaussian") "Gaussian" else "Logistic", format(x$left), format(x$right)
  ))
  cat(sprintf(
    "n = %d (%d left-censored, %d uncensored, %d right-censored)\n\n",
    x$n, x$n_left, x$n_uncensored, x$n_right
  ))
  table <- as.data.frame(x)
  coefs <- table[c("estimate", "std_error", "statistic", "p_value")]
  rownames(coefs) <- table$term
  print(coefs, digits = max(3L, digits - 3L))
  short <- max(3L, digits - 4L)
  cat("\n")
  cat(sprintf(
    "Scale: %s (std. error of log(scale) %s)\n",
    format(x$scale, digits = short),
    format(sqrt(x$var["log(scale)", "log(scale)"]), digits = short)
  ))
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

#' Predictions from a Tobit model
#'
#' `predict()` gives, for each row of `newdata` (or of the data the model was fit to), the linear
#' predictor or the mean of the observed response.
#'
#' The linear predictor \eqn{\mu = x^\top \beta} is the mean of the latent response. The observed
#' response is held within the limits \eqn{a} and \eqn{b}, so its mean is
#' \eqn{a F(\alpha) + b (1 - F(\beta)) + \mu (F(\beta) - F(\alpha)) +
#' \sigma \int_\alpha^\beta u f(u) du}, with \eqn{\alpha = (a - \mu) / \sigma} and
#' \eqn{\beta = (b - \mu) / \sigma}.
#'
#' @param object A [tobit()] fit.
#' @param newdata A data frame with the covariates of the rows to predict for. The default is the
#'   data the model was fit to.
#' @param type What to predict: `"lp"` (the default) or `"mean"`.
#' @param ... Unused.
#'
#' @return A numeric vector with one value per row of `newdata`.
#'
#' @examples
#' lab <- data.frame(
#'   arm = rep(c("A", "B"), each = 10),
#'   value = c(
#'     8.0, 8.0, 8.0, 8.0, 8.9, 9.5, 9.9, 10.3, 11.0, 11.2,
#'     8.0, 9.2, 9.9, 10.0, 10.6, 10.6, 11.3, 11.8, 12.9, 13.0
#'   )
#' )
#' fit <- tobit(value ~ arm, data = lab, left = 8)
#' predict(fit, newdata = data.frame(arm = c("A", "B")), type = "mean")
#' @name tobit_predict
#' @export
predict.tobit <- function(object, newdata, type = c("lp", "mean"), ...) {
  type <- match.arg(type)
  x <- if (missing(newdata)) object$x else aft_new_design(object, newdata)
  mu <- unname(linear_predictor(x, object$coefficients))
  if (type == "lp") {
    return(mu)
  }
  tobit_mean(object$dist, mu, object$scale, object$left, object$right)
}
