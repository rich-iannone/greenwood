# The discrete-time survival model: discrete_time() and its methods. The R fixture
# fixtures/r/discrete_time_lung.json holds binomial glm() fits on the person-period lung data,
# which tests/testthat/test-discrete-time.R replays.

#' Discrete-time survival model
#'
#' `discrete_time()` models survival measured in whole periods, such as months of a
#' subscription, years of school, or waves of a panel survey, where many subjects can fail in the
#' same period. The hazard in period \eqn{j}, the probability of failing in it given survival to
#' its start, is
#' \deqn{h_j(x) = g^{-1}(\alpha_j + x^\top \beta),}
#' with one intercept \eqn{\alpha_j} per period, so the baseline hazard is left free. Survival to
#' the end of period \eqn{j} is \eqn{S_j(x) = \prod_{k \le j} \{1 - h_k(x)\}}.
#'
#' The response's times are whole periods of 1 or more: the period of the event, or the last
#' period a censored subject was seen in. A subject censored in a period is counted as surviving
#' it. A counting-process response `Surv(start, stop, event)` gives delayed entry, and a subject
#' entering after period `start` is at risk from period `start + 1`.
#'
#' Each subject is expanded to one row per period at risk, with an event indicator that is 1 only
#' in the period of the event. The likelihood of the model is then a binomial one over these rows,
#' and it's maximized by Fisher scoring. The standard errors come from the inverse of the expected
#' information. A period with no events (or in which everyone at risk fails) has a hazard of 0 (or
#' 1), which the fit can only approach, and a warning says so. Grouping the periods more coarsely
#' avoids this. With no covariates (`~ 1`), the model has only the period intercepts, and its
#' survival is the Kaplan-Meier estimate on the periods.
#'
#' @param formula A formula with a right-censored or counting-process [Surv()] response on the
#'   left and the covariates on the right, such as `Surv(period, event) ~ age + sex`. Factors are
#'   coded with treatment contrasts.
#' @param data A data frame holding the variables in `formula`.
#' @param weights Optional case weights, a column of `data` or a numeric vector.
#' @param subset An optional expression selecting the rows of `data` to use.
#' @param na.action What to do with rows that have missing values. The default drops them.
#' @param link The link \eqn{g}. `"logit"` (the default) gives proportional odds of failing in each
#'   period, so \eqn{\exp(\beta)} is an odds ratio. `"cloglog"` (complementary log-log) gives the
#'   grouped proportional hazards model: if the times were continuous with proportional hazards
#'   and are only seen in periods, this is the model they follow, and \eqn{\exp(\beta)} is a
#'   hazard ratio.
#' @param conf_level The confidence level, between 0 and 1. The default is `0.95`.
#' @param max_iter The largest number of Fisher scoring iterations. The default is `50`.
#' @param tol The convergence tolerance on the largest change in a parameter. The default is
#'   `1e-9`.
#'
#' @return A `discrete_time` object. Use [coef()] or [as.data.frame()] for the covariates'
#'   coefficients (log odds ratios or log hazard ratios), [baseline_hazard()] for the hazard in
#'   each period, and [predict()] for hazard and survival curves. [logLik()], [AIC()], [BIC()],
#'   [vcov()], and [nobs()] work as usual. The object also holds `periods`, `link`, `lr_test`
#'   (the likelihood ratio test of all the covariates), `n`, `n_event`, and `n_rows` (the number
#'   of person-period rows).
#'
#' @examples
#' # Group the survival times into quarters of a year, with follow-up ending after two years
#' quarter <- ceiling(lung$time / 91.3125)
#' lung$quarter <- pmin(quarter, 8)
#' lung$dead <- as.numeric(lung$status == 2 & quarter <= 8)
#'
#' fit <- discrete_time(Surv(quarter, dead) ~ age + sex, data = lung)
#' fit
#' baseline_hazard(fit)
#'
#' # Grouped proportional hazards
#' discrete_time(Surv(quarter, dead) ~ age + sex, data = lung, link = "cloglog")
#' @export
discrete_time <- function(formula,
                          data,
                          weights,
                          subset,
                          na.action = stats::na.omit,
                          link = c("logit", "cloglog"),
                          conf_level = 0.95,
                          max_iter = 50,
                          tol = 1e-9) {
  link <- match.arg(link)
  check_conf_level(conf_level)
  check_number(max_iter, "max_iter", min = 1)
  check_number(tol, "tol", min = 0)
  if (tol <= 0) {
    stop("`tol` must be a single number above 0.", call. = FALSE)
  }
  frame <- gw_model_frame(
    match.call(expand.dots = FALSE), parent.frame(), formula, if (missing(data)) NULL else data
  )
  if (length(frame$strata) > 0L || !is.null(frame$cluster)) {
    stop("`discrete_time()` doesn't support `strata()` or `cluster()` terms.", call. = FALSE)
  }
  if (!is.null(split_formula(formula, if (missing(data)) NULL else data)$offset)) {
    stop("`discrete_time()` doesn't support `offset()` terms.", call. = FALSE)
  }
  parts <- surv_parts(frame$response, "discrete_time()")
  stop_time <- as.numeric(parts$stop)
  entry <- ifelse(is.finite(parts$start), parts$start, 0)
  event <- parts$event == 1
  if (any(stop_time < 1 | stop_time != round(stop_time))) {
    stop(
      paste(
        "`discrete_time()` needs times that are whole periods of 1 or more, such as the month",
        "of each event. Group continuous times into periods first."
      ),
      call. = FALSE
    )
  }
  if (any(entry != round(entry) | entry < 0 | entry >= stop_time)) {
    stop(
      paste(
        "`discrete_time()` needs entry times that are whole periods of 0 or more, below the",
        "exit times."
      ),
      call. = FALSE
    )
  }
  w <- frame$weights
  if (!any(event & w > 0)) {
    stop("`discrete_time()` needs at least one event.", call. = FALSE)
  }
  design <- covariate_design(frame)
  x <- design$x

  long <- dt_person_periods(entry, stop_time, event)
  k <- as.integer(max(stop_time))
  w_long <- w[long$subject]
  at_risk <- tabulate_sum(long$period, w_long, k)
  events <- tabulate_sum(long$period, w_long * long$y, k)
  regular <- dt_check_periods(at_risk, events)

  dummies <- matrix(0, length(long$period), k)
  dummies[cbind(seq_along(long$period), long$period)] <- 1
  x_long <- cbind(dummies, x[long$subject, , drop = FALSE])
  # Start each period at its crude hazard, and the coefficients at 0.
  start_alpha <- dt_link(link, pmin(pmax(events / at_risk, 1e-4), 1 - 1e-4))
  fit <- dt_binomial(link, x_long, long$y, w_long, c(start_alpha, numeric(ncol(x))), max_iter,
    tol, variance = TRUE
  )
  if (!fit$converged && regular) {
    warning(
      sprintf("`discrete_time()` didn't converge in %d iterations.", as.integer(max_iter)),
      call. = FALSE
    )
  }
  null <- dt_binomial(link, dummies, long$y, w_long, start_alpha, max_iter, tol)

  p <- ncol(x)
  covariate <- k + seq_len(p)
  names(fit$beta) <- colnames(fit$var) <- rownames(fit$var) <- c(
    paste0("period", seq_len(k)), colnames(x)
  )
  lr_statistic <- 2 * (fit$loglik - null$loglik)

  structure(
    list(
      coefficients = fit$beta[covariate],
      var = fit$var[covariate, covariate, drop = FALSE],
      intercept = fit$beta[seq_len(k)],
      full_var = fit$var,
      periods = seq_len(k),
      link = link,
      loglik = fit$loglik,
      loglik_null = null$loglik,
      lr_test = list(
        statistic = lr_statistic,
        df = p,
        p_value = if (p > 0L) stats::pchisq(lr_statistic, p, lower.tail = FALSE) else NA_real_
      ),
      iterations = fit$iterations,
      converged = fit$converged,
      conf_level = conf_level,
      n = length(stop_time),
      n_event = sum(event),
      n_rows = length(long$period),
      x = x,
      terms = design$terms,
      xlevels = design$xlevels,
      contrasts = design$contrasts,
      has_weights = frame$has_weights,
      n_dropped = frame$n_dropped,
      formula = formula,
      call = match.call()
    ),
    class = "discrete_time"
  )
}

# The linear predictor at the hazard `h`, and the hazard at the linear predictor `eta`.
dt_link <- function(link, h) {
  if (link == "logit") stats::qlogis(h) else log(-log1p(-h))
}

dt_hazard <- function(link, eta) {
  if (link == "logit") stats::plogis(eta) else -expm1(-exp(eta))
}

# log(h) and log(1 - h), computed without cancellation in the tails.
dt_log_hazard_survival <- function(link, eta) {
  if (link == "logit") {
    return(list(
      log_h = stats::plogis(eta, log.p = TRUE),
      log_s = stats::plogis(-eta, log.p = TRUE)
    ))
  }
  rate <- exp(eta)
  list(log_h = log(-expm1(-rate)), log_s = -rate)
}

# The derivatives of the hazard and of log(1 - h) in `eta`.
dt_hazard_slope <- function(link, eta) {
  if (link == "logit") stats::dlogis(eta) else exp(eta - exp(eta))
}

dt_survival_slope <- function(link, eta) {
  if (link == "logit") -stats::plogis(eta) else -exp(eta)
}

# Each subject's rows in the person-period data. A subject entering after period `entry` and
# leaving in period `stop` is at risk in periods entry + 1 to stop. Its row for period `stop`
# holds the event, and a subject censored in a period is counted as surviving it.
dt_person_periods <- function(entry, stop, event) {
  counts <- as.integer(stop - entry)
  subject <- rep(seq_along(stop), counts)
  period <- as.integer(entry[subject]) + sequence(counts)
  list(
    subject = subject,
    period = period,
    y = as.numeric(period == stop[subject] & event[subject])
  )
}

# Every period needs someone at risk, and a period with no events (or in which everyone fails)
# has a hazard of 0 (or 1), which the fit can only approach. Gives whether every period is
# neither.
dt_check_periods <- function(at_risk, events) {
  if (any(at_risk <= 0)) {
    stop(
      sprintf(
        "No one is at risk in period %d, so its hazard can't be estimated.",
        which(at_risk <= 0)[1L]
      ),
      call. = FALSE
    )
  }
  for (j in seq_along(at_risk)) {
    if (events[j] <= 0) {
      warning(
        sprintf("Period %d has no events, so its hazard is estimated as about 0.", j),
        call. = FALSE
      )
    } else if (events[j] >= at_risk[j]) {
      warning(
        sprintf(
          "Everyone at risk in period %d has the event, so its hazard is estimated as about 1.", j
        ),
        call. = FALSE
      )
    }
  }
  all(events > 0 & events < at_risk)
}

# The binomial fit by Fisher scoring, halving a step that lowers the likelihood. As in a binomial
# GLM, the hazard and its slope are kept off 0 and 1, so a period whose hazard runs off to 0 or 1
# still has finite information.
dt_binomial <- function(link, design, y, w, start, max_iter, tol, variance = FALSE) {
  eps <- .Machine$double.eps
  loglik <- function(beta) {
    parts <- dt_log_hazard_survival(link, drop(design %*% beta))
    sum(w * (y * parts$log_h + (1 - y) * parts$log_s))
  }
  information <- function(beta) {
    eta <- drop(design %*% beta)
    h <- pmin(pmax(dt_hazard(link, eta), eps), 1 - eps)
    slope <- pmax(dt_hazard_slope(link, eta), eps)
    scale <- w * slope / (h * (1 - h))
    list(
      score = drop(crossprod(design, scale * (y - h))),
      info = crossprod(design * (scale * slope), design)
    )
  }
  beta <- start
  current <- loglik(beta)
  converged <- FALSE
  iterations <- 0L
  for (it in seq_len(max_iter)) {
    iterations <- it
    parts <- information(beta)
    step <- tryCatch(drop(solve(parts$info, parts$score, tol = 0)), error = function(e) NULL)
    if (is.null(step)) {
      break
    }
    for (half in seq_len(30L)) {
      if (loglik(beta + step) >= current - 1e-12 * abs(current)) {
        break
      }
      step <- step / 2
    }
    beta <- beta + step
    current <- loglik(beta)
    if (max(abs(step)) < tol) {
      converged <- TRUE
      break
    }
  }
  list(
    beta = beta,
    loglik = current,
    var = if (variance) solve(information(beta)$info, tol = 0) else NULL,
    converged = converged,
    iterations = iterations
  )
}

#' @export
coef.discrete_time <- function(object, ...) {
  object$coefficients
}

#' @export
vcov.discrete_time <- function(object, ...) {
  object$var
}

#' @export
nobs.discrete_time <- function(object, ...) {
  object$n
}

#' @export
logLik.discrete_time <- function(object, ...) {
  structure(
    object$loglik,
    df = nrow(object$full_var),
    nobs = object$n,
    class = "logLik"
  )
}

#' @describeIn baseline_hazard For a [discrete_time()] fit, the hazard of a subject with every
#'   covariate at 0, one row per period: `period`, `intercept` (\eqn{\alpha_j}), `std_error` (of
#'   the intercept), `hazard` (\eqn{g^{-1}(\alpha_j)}), and `conf_low` and `conf_high` (limits for
#'   the hazard, built on the link scale).
#'
#' @export
baseline_hazard.discrete_time <- function(object, conf_level = object$conf_level, ...) {
  check_conf_level(conf_level)
  k <- length(object$periods)
  intercept <- unname(object$intercept)
  std_error <- unname(sqrt(diag(object$full_var))[seq_len(k)])
  z <- z_value(conf_level)
  data.frame(
    period = object$periods,
    intercept = intercept,
    std_error = std_error,
    hazard = dt_hazard(object$link, intercept),
    conf_low = dt_hazard(object$link, intercept - z * std_error),
    conf_high = dt_hazard(object$link, intercept + z * std_error)
  )
}

#' Predictions and coefficients of a discrete-time survival model
#'
#' `predict()` gives, for each row of `newdata` (or of the data the model was fit to), the hazard
#' or survival in each period, or the linear predictor \eqn{x^\top \beta}. The hazard's limits are
#' built on the link scale, and its standard error comes from the delta method. Survival is the
#' running product of \eqn{1 - h_j(x)}. Its standard error comes from the delta method with the
#' variance of all the parameters, and its limits are built on the scale of
#' \eqn{\log(-\log S)}, so they stay within 0 and 1.
#'
#' `as.data.frame()` gives the covariates' coefficients (log odds ratios for the logit link, log
#' hazard ratios for the complementary log-log link), with Wald tests and limits.
#'
#' @param object,x A [discrete_time()] fit.
#' @param newdata A data frame with the covariates of the subjects to predict for. The default is
#'   the data the model was fit to.
#' @param type What to predict: `"survival"` (the default), `"hazard"`, or `"lp"`.
#' @param times For `"survival"` and `"hazard"`, the periods to read the curves at, whole numbers
#'   from 1 to the last period. The default is every period.
#' @param conf_level The confidence level. The default is the level the model was fit with.
#' @param row.names,optional Unused. They're part of the [as.data.frame()] generic.
#' @param ... Unused.
#'
#' @return For `"lp"`, a numeric vector with one value per row of `newdata`. For `"survival"` and
#'   `"hazard"`, a data frame with one row per subject and period: `subject` (the row of
#'   `newdata`), `period`, `estimate`, `std_error`, `conf_low`, and `conf_high`.
#'   `as.data.frame()` gives a data frame with the columns `term`, `estimate`, `std_error`,
#'   `statistic`, `p_value`, `conf_low`, and `conf_high`.
#'
#' @examples
#' quarter <- ceiling(lung$time / 91.3125)
#' lung$quarter <- pmin(quarter, 8)
#' lung$dead <- as.numeric(lung$status == 2 & quarter <= 8)
#' fit <- discrete_time(Surv(quarter, dead) ~ age + sex, data = lung)
#' as.data.frame(fit)
#' newdata <- data.frame(age = c(55, 70), sex = c(1, 2))
#' predict(fit, newdata = newdata, type = "survival", times = c(2, 4, 8))
#' predict(fit, newdata = newdata, type = "hazard", times = 1:3)
#' @name discrete_time_predict
#' @export
predict.discrete_time <- function(object,
                                  newdata,
                                  type = c("survival", "hazard", "lp"),
                                  times,
                                  conf_level = object$conf_level,
                                  ...) {
  type <- match.arg(type)
  check_conf_level(conf_level)
  if (missing(newdata)) {
    x <- object$x
  } else {
    if (!is.data.frame(newdata)) {
      stop("`newdata` must be a data frame.", call. = FALSE)
    }
    x <- cox_new_design(
      list(
        terms = object$terms, xlevels = object$xlevels, contrasts = object$contrasts,
        coefficients = stats::setNames(numeric(ncol(object$x)), colnames(object$x))
      ),
      newdata
    )
  }
  lp <- linear_predictor(x, object$coefficients)
  if (type == "lp") {
    return(lp)
  }
  k <- length(object$periods)
  if (missing(times)) {
    times <- object$periods
  } else {
    times <- check_times(times)
    if (any(times != round(times) | times < 1 | times > k)) {
      stop(sprintf("`times` must be whole periods from 1 to %d.", k), call. = FALSE)
    }
  }
  link <- object$link
  z <- z_value(conf_level)
  rows <- lapply(seq_along(lp), function(i) {
    eta <- unname(object$intercept) + lp[[i]]
    # The gradient of each period's linear predictor in the period intercepts and then the
    # coefficients.
    gradient <- cbind(diag(k), matrix(x[i, ], k, ncol(x), byrow = TRUE))
    if (type == "hazard") {
      se <- sqrt(pmax(rowSums((gradient %*% object$full_var) * gradient), 0))
      out <- data.frame(
        estimate = dt_hazard(link, eta),
        std_error = dt_hazard_slope(link, eta) * se,
        conf_low = dt_hazard(link, eta - z * se),
        conf_high = dt_hazard(link, eta + z * se)
      )
    } else {
      log_s <- cumsum(dt_log_hazard_survival(link, eta)$log_s)
      grad_log_s <- apply(gradient * dt_survival_slope(link, eta), 2L, cumsum)
      grad_log_s <- matrix(grad_log_s, nrow = k)
      se_log_s <- sqrt(pmax(rowSums((grad_log_s %*% object$full_var) * grad_log_s), 0))
      cumhaz <- -log_s
      se_log_h <- se_log_s / cumhaz
      out <- data.frame(
        estimate = exp(log_s),
        std_error = exp(log_s) * se_log_s,
        conf_low = exp(-exp(log(cumhaz) + z * se_log_h)),
        conf_high = exp(-exp(log(cumhaz) - z * se_log_h))
      )
    }
    cbind(data.frame(subject = i, period = as.integer(times)), out[times, , drop = FALSE])
  })
  out <- do.call(rbind, rows)
  rownames(out) <- NULL
  out
}

#' @rdname discrete_time_predict
#' @export
as.data.frame.discrete_time <- function(x,
                                        row.names = NULL,
                                        optional = FALSE,
                                        ...,
                                        conf_level = x$conf_level) {
  check_conf_level(conf_level)
  z <- z_value(conf_level)
  estimate <- x$coefficients
  std_error <- sqrt(diag(x$var))
  statistic <- estimate / std_error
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
print.discrete_time <- function(x, digits = getOption("digits"), ...) {
  cat("<discrete_time> ", deparse_formula(x$formula), "\n", sep = "")
  k <- length(x$periods)
  cat(sprintf(
    "%d %s, %s link. n = %d, events = %s\n\n",
    k, if (k == 1L) "period" else "periods", x$link, x$n, format(x$n_event)
  ))
  short <- max(3L, digits - 4L)
  if (length(x$coefficients) > 0L) {
    table <- as.data.frame(x)
    coefs <- data.frame(
      estimate = table$estimate,
      ratio = exp(table$estimate),
      std_error = table$std_error,
      statistic = table$statistic,
      p_value = table$p_value
    )
    names(coefs)[2L] <- if (x$link == "logit") "odds_ratio" else "hazard_ratio"
    rownames(coefs) <- table$term
    print(coefs, digits = max(3L, digits - 3L))
    cat("\n")
  }
  hazard <- baseline_hazard(x)
  baseline <- data.frame(
    hazard = hazard$hazard, conf_low = hazard$conf_low, conf_high = hazard$conf_high
  )
  rownames(baseline) <- paste("period", x$periods)
  cat("Baseline hazard:\n")
  print(baseline, digits = max(3L, digits - 3L))
  cat(sprintf(
    "\nLog-likelihood: %s, AIC: %s\n",
    format(x$loglik, digits = max(short, 6L)),
    format(stats::AIC(x), digits = max(short, 6L))
  ))
  if (x$lr_test$df > 0) {
    cat(sprintf(
      "Likelihood ratio test: %s on %d df, p = %s\n",
      format(x$lr_test$statistic, digits = short), as.integer(x$lr_test$df),
      format_p(x$lr_test$p_value)
    ))
  }
  cat_dropped(x$n_dropped)
  invisible(x)
}
