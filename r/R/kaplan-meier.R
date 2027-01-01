# Kaplan-Meier estimation. The contract is spec/kaplan_meier.md, and the numeric fixtures in
# fixtures/r/ (km_*, lung_km_*, counting_truncation) are replayed by
# tests/testthat/test-kaplan-meier.R.

#' Kaplan-Meier estimate of survival
#'
#' `kaplan_meier()` estimates the survival function from censored event times with the
#' product-limit method. It gives one curve for the whole sample, or one curve per group when the
#' right-hand side of the formula names grouping variables.
#'
#' The estimate at time \eqn{t} is the product of \eqn{(1 - d_i / n_i)} over the event times
#' \eqn{t_i \le t}, where \eqn{n_i} is the number at risk and \eqn{d_i} the number of events.
#' Standard errors use Greenwood's formula by default. With `robust = TRUE` or a `cluster`, they use
#' the infinitesimal jackknife (a sandwich estimator) instead, which stays valid for non-integer
#' weights and, with `cluster`, for observations that are correlated within clusters. It is also
#' the default when a case weight isn't a whole number. Confidence intervals are built on the log
#' scale by default, or on the log-log or plain (identity) scale.
#'
#' Right-censored data and counting-process data are supported. With counting-process data,
#' `Surv(start, stop, event)`, a subject is at risk only after its start time, which handles
#' delayed entry (left truncation).
#'
#' @param formula A formula with a [Surv()] response on the left and either `1` (one curve) or
#'   one or more grouping variables on the right, such as `Surv(time, status) ~ sex`.
#' @param data A data frame holding the variables in `formula`.
#' @param weights Optional case weights, a column of `data` or a numeric vector.
#' @param subset An optional expression selecting the rows of `data` to use.
#' @param na.action What to do with rows that have missing values. The default drops them.
#' @param conf_type The scale for confidence intervals: `"log"` (the default), `"log-log"`, or
#'   `"plain"`.
#' @param conf_level The confidence level, between 0 and 1. The default is `0.95`.
#' @param robust Use the robust (infinitesimal jackknife) variance instead of Greenwood's formula.
#'   The default, `NULL`, uses it when `cluster` is given or a case weight isn't a whole number (as
#'   with sampling or inverse-probability weights), and Greenwood's formula otherwise.
#' @param cluster Optional cluster identifiers, a column of `data` or a vector, for observations
#'   that are correlated within clusters (such as repeated events per subject or patients within a
#'   center). Implies `robust = TRUE`.
#'
#' @return A `kaplan_meier` object. Use [as.data.frame()] for the estimate at every time, and
#'   [median()] or [quantile()] for survival times. Printing it shows the number of subjects,
#'   the number of events, and the median survival time with its confidence interval for each
#'   group.
#'
#'   Every table from a fit has the same layout whether it holds one curve or several. The first
#'   column, `strata`, labels the curve: `"all"` for a single curve, or `name=value` pairs such as
#'   `"sex=1"` or `"sex=1, ph.ecog=0"`. The grouping variables follow as their own columns, so
#'   results can be filtered on them directly.
#'
#'   The curves come in the order of the grouping variables, not the order of the rows: a factor's
#'   levels, and otherwise sorted values, with numbers in numeric order and text in code-point
#'   order (`"B"` before `"a"`) in every locale. With several grouping variables the first varies
#'   slowest. Every estimator and test that works by group uses the same order.
#'
#' @examples
#' lung <- data.frame(
#'   time = c(306, 455, 1010, 210, 883, 1022, 310, 361, 218, 166),
#'   status = c(2, 2, 1, 2, 2, 1, 2, 2, 2, 2),
#'   sex = c(1, 1, 1, 1, 1, 2, 2, 2, 2, 2)
#' )
#'
#' fit <- kaplan_meier(Surv(time, status) ~ 1, data = lung)
#' fit
#'
#' # The estimate at every time
#' as.data.frame(fit)
#'
#' # One curve per group
#' kaplan_meier(Surv(time, status) ~ sex, data = lung)
#' @export
kaplan_meier <- function(formula,
                         data,
                         weights,
                         subset,
                         na.action = stats::na.omit,
                         conf_type = c("log", "log-log", "plain"),
                         conf_level = 0.95,
                         robust = NULL,
                         cluster) {
  conf_type <- match.arg(conf_type)
  check_conf_level(conf_level)
  if (!is.null(robust)) check_flag(robust, "robust")

  frame <- gw_model_frame(
    match.call(expand.dots = FALSE), parent.frame(), formula, if (missing(data)) NULL else data,
    groups = TRUE
  )
  parts <- surv_parts(frame$response, "kaplan_meier()", bounds_hint = CURVE_BOUNDS_HINT)
  w <- frame$weights
  clusters <- frame$cluster
  if (is.null(robust)) {
    # Weights that aren't whole numbers don't count copies of a row, so Greenwood's formula would
    # understate the uncertainty.
    robust <- any(w != floor(w))
  }
  robust <- robust || !is.null(clusters)

  groups <- group_keys(frame$vars, nrow(frame$mf))
  z <- z_value(conf_level)
  curves <- lapply(seq_len(nrow(groups$keys)), function(g) {
    rows <- groups$index == g
    km_curve(
      parts$start[rows], parts$stop[rows], parts$event[rows], w[rows], conf_type, z,
      robust = robust,
      cluster = if (is.null(clusters)) NULL else clusters[rows]
    )
  })

  structure(
    list(
      curves = curves,
      groups = groups$keys,
      conf_type = conf_type,
      conf_level = conf_level,
      robust = robust,
      n_dropped = frame$n_dropped,
      formula = formula,
      call = match.call()
    ),
    class = "kaplan_meier"
  )
}

# The key columns (strata and grouping variables) of group `g`, repeated `n` times.
km_keys <- function(x, g, n) {
  repeat_keys(x$groups, g, n)
}

# The estimate for one group. A subject is at risk at time t when start < t <= stop, which for
# right-censored data (start = -Inf) is stop >= t.
km_curve <- function(start, stop, event, w, conf_type, z, robust = FALSE, cluster = NULL) {
  counts <- count_events(start, stop, event, w)
  time <- counts$time
  n_risk <- counts$n_risk
  n_event <- counts$n_event
  n_censor <- counts$n_censor

  estimate <- cumprod(ifelse(n_risk > 0, 1 - n_event / n_risk, 1))

  if (robust) {
    sigma <- km_robust_sigma(start, stop, event, w, time, n_risk, n_event, cluster)
  } else {
    # Greenwood's variance of log S. A time where everyone at risk has the event drives S to zero,
    # and its variance is undefined.
    denom <- n_risk * (n_risk - n_event)
    sigma <- sqrt(cumsum(ifelse(denom > 0, n_event / denom, Inf)))
  }
  std_error <- estimate * sigma
  std_error[is.nan(std_error)] <- NA_real_

  limits <- km_limits(estimate, sigma, conf_type, z)
  data.frame(
    time = time,
    n_risk = n_risk,
    n_event = n_event,
    n_censor = n_censor,
    estimate = estimate,
    std_error = std_error,
    conf_low = limits$low,
    conf_high = limits$high
  )
}

# Infinitesimal-jackknife standard error of log S at each time. Subject i's influence on log S(t)
# is U_i(t) = -sum over t_j <= t of dM_i(t_j) / (n_j - d_j), where the martingale increment is
# dM_i(t_j) = w_i * (1[event of i at t_j] - 1[i at risk at t_j] * d_j / n_j). The variance is the
# sum of squared influences, after summing influences within each cluster when there are clusters.
#
# With C_k the running sum of h_j / (n_j - d_j) (h_j = d_j / n_j) and b_i its value just before
# subject i enters, U_i is 0 before entry, w_i * (C_k - b_i) while at risk before its exit time,
# and a constant a_i from its exit time on. So every cluster's influence has the form A + C_k * B,
# with A and B changing only when a member enters or exits. The sums of A^2, A * B, and B^2 over
# clusters are therefore step functions, accumulated with difference arrays in O(n log n) time and
# O(n) memory instead of building an n-by-K matrix.
km_robust_sigma <- function(start, stop, event, w, time, n_risk, n_event, cluster) {
  n_times <- length(time)
  hazard <- ifelse(n_risk > 0, n_event / n_risk, 0)
  survivors <- n_risk - n_event
  scale <- ifelse(survivors > 0, 1 / survivors, 0)
  cumulative <- cumsum(hazard * scale)

  # First time index after entry, and the index of the exit time (always one of the times).
  k_enter <- findInterval(start, time) + 1L
  k_exit <- match(stop, time)
  before_entry <- c(0, cumulative)[k_enter]
  after_exit <- -w * ((event == 1) * scale[k_exit] - (cumulative[k_exit] - before_entry))

  # Each subject changes its cluster's (A, B) at entry by (-w * b, w) and at exit to (a, 0).
  if (is.null(cluster)) {
    cluster <- seq_along(start)
  }
  id <- match(cluster, unique(cluster))
  changes <- data.frame(
    id = c(id, id),
    k = c(k_enter, k_exit),
    d_a = c(-w * before_entry, after_exit + w * before_entry),
    d_b = c(w, -w)
  )
  changes <- changes[changes$k <= n_times, , drop = FALSE]
  changes <- changes[order(changes$id, changes$k), , drop = FALSE]

  a <- stats::ave(changes$d_a, changes$id, FUN = cumsum)
  b <- stats::ave(changes$d_b, changes$id, FUN = cumsum)
  last <- c(changes$id[-1L] != changes$id[-nrow(changes)], TRUE)
  until <- ifelse(last, n_times + 1L, c(changes$k[-1L], n_times + 1L))

  step_sum <- function(value) {
    diffs <- tabulate_sum(changes$k, value, n_times + 1L) - tabulate_sum(until, value, n_times + 1L)
    cumsum(diffs)[seq_len(n_times)]
  }
  variance <- step_sum(a^2) + 2 * cumulative * step_sum(a * b) + cumulative^2 * step_sum(b^2)
  sqrt(pmax(variance, 0))
}

km_limits <- function(estimate, sigma, conf_type, z) {
  suppressWarnings({
    if (conf_type == "plain") {
      se <- estimate * sigma
      low <- estimate - z * se
      high <- estimate + z * se
    } else if (conf_type == "log") {
      low <- estimate * exp(-z * sigma)
      high <- estimate * exp(z * sigma)
    } else {
      log_s <- log(estimate)
      se_log_log <- sigma / abs(log_s)
      low <- exp(-exp(log(-log_s) + z * se_log_log))
      high <- exp(-exp(log(-log_s) - z * se_log_log))
    }
  })
  # Before the first event the interval is [1, 1]. Once the estimate reaches zero the interval
  # is undefined.
  at_one <- estimate >= 1
  at_zero <- estimate <= 0
  low[at_one] <- 1
  high[at_one] <- 1
  low <- pmin(pmax(low, 0), 1)
  high <- pmin(pmax(high, 0), 1)
  low[at_zero] <- NA_real_
  high[at_zero] <- NA_real_
  list(low = low, high = high)
}

# The first time a decreasing curve drops to `level` or below, or NA if it never does.
km_crossing <- function(time, curve, level) {
  hit <- which(curve <= level)
  if (length(hit) == 0) NA_real_ else time[hit[1L]]
}

# How close a curve must be to `1 - p` to count as sitting on it.
QUANTILE_TOL <- sqrt(.Machine$double.eps)

# The `p` quantile of a decreasing survival curve read at `time`: the first time it drops to
# `1 - p` or below. When the curve sits on `1 - p` (to within QUANTILE_TOL) over a stretch, the
# quantile is the midpoint of the stretch, which runs to the last time when the curve ends there.
# `p = 0` gives time 0, where every curve starts. NA values (a confidence limit where the estimate
# is 0) are skipped.
km_quantile <- function(time, curve, p) {
  x <- c(0, time)
  y <- c(0, 1 - curve)
  if (max(y, na.rm = TRUE) < p) {
    return(NA_real_)
  }
  last_time <- x[length(x)]
  # Keep the first time at each level of the curve, so a stretch ends where the curve next moves.
  keep <- !duplicated(y)
  x <- x[keep]
  y <- y[keep]
  start <- first_reaching(y + QUANTILE_TOL, p)
  end <- first_reaching(y - QUANTILE_TOL, p)
  out <- (x[start] + x[end]) / 2
  if (p == 0) {
    out <- 0
  }
  n <- length(y)
  if (!is.na(y[n]) && abs(p - y[n]) < QUANTILE_TOL) {
    out <- (x[start] + last_time) / 2
  }
  out
}

# The position of the smallest of `values` at or above `level`, skipping NA, or NA when `level` is
# outside the range of `values`.
first_reaching <- function(values, level) {
  finite <- which(!is.na(values))
  ord <- finite[order(values[finite])]
  ranked <- values[ord]
  if (level < ranked[1L] || level > ranked[length(ranked)]) {
    return(NA_integer_)
  }
  ord[which(ranked >= level)[1L]]
}

#' @export
as.data.frame.kaplan_meier <- function(x, ...) {
  tables <- lapply(seq_along(x$curves), function(g) {
    curve <- x$curves[[g]]
    cbind(km_keys(x, g, nrow(curve)), curve)
  })
  out <- do.call(rbind, tables)
  rownames(out) <- NULL
  out
}

#' Survival time quantiles from a Kaplan-Meier fit
#'
#' `quantile()` gives the time by which a given proportion of subjects have had the event, with
#' confidence limits read from the confidence band. `median()` is the 0.5 quantile. A quantile is
#' `NA` when the curve (or the band) never drops far enough.
#'
#' The `p` quantile is the first time the curve drops to `1 - p` or below, except when the curve
#' sits exactly on `1 - p` for a while. Then any time in that flat stretch would do, so the
#' quantile is its midpoint: halfway between the time the curve reaches `1 - p` and the time it
#' next drops. If the curve ends on `1 - p`, the stretch runs to the last observed time. For
#' example, with four deaths at times 1, 2, 3, and 4, the curve is 0.5 from time 2 to time 3, so
#' the median is 2.5. `p = 0` gives time 0.
#'
#' @param x A [kaplan_meier()] fit.
#' @param probs Proportions of subjects who have had the event, between 0 and 1.
#' @param na.rm Unused. Present for compatibility with the generic.
#' @param ... Unused.
#'
#' @return A data frame with one row per group and probability: `strata`, the grouping variables,
#'   `prob`, `time`, `conf_low`, and `conf_high`. `median()` omits `prob`. The layout is the same
#'   for one curve as for several.
#'
#' @examples
#' lung <- data.frame(
#'   time = c(306, 455, 1010, 210, 883, 1022, 310, 361, 218, 166),
#'   status = c(2, 2, 1, 2, 2, 1, 2, 2, 2, 2)
#' )
#' fit <- kaplan_meier(Surv(time, status) ~ 1, data = lung)
#' median(fit)
#' quantile(fit, probs = c(0.25, 0.5, 0.75))
#' @name kaplan_meier_quantile
#' @export
quantile.kaplan_meier <- function(x, probs = 0.5, ...) {
  if (!is.numeric(probs) || any(is.na(probs)) || any(probs < 0 | probs > 1)) {
    stop("`probs` must be numbers between 0 and 1.", call. = FALSE)
  }
  rows <- lapply(seq_along(x$curves), function(g) {
    curve <- x$curves[[g]]
    at <- function(band) vapply(probs, function(p) km_quantile(curve$time, band, p), numeric(1))
    out <- data.frame(
      prob = probs,
      time = at(curve$estimate),
      conf_low = at(curve$conf_low),
      conf_high = at(curve$conf_high)
    )
    cbind(km_keys(x, g, length(probs)), out)
  })
  out <- do.call(rbind, rows)
  rownames(out) <- NULL
  out
}

#' @rdname kaplan_meier_quantile
#' @export
median.kaplan_meier <- function(x, na.rm = FALSE, ...) {
  out <- stats::quantile(x, probs = 0.5)
  out$prob <- NULL
  out
}

#' @export
print.kaplan_meier <- function(x, digits = getOption("digits"), ...) {
  cat("<kaplan_meier> ", paste(deparse(x$formula), collapse = " "), "\n\n", sep = "")
  med <- stats::median(x)
  level <- format(x$conf_level)
  table <- data.frame(
    n = vapply(x$curves, function(curve) curve$n_risk[1L], numeric(1)),
    events = vapply(x$curves, function(curve) sum(curve$n_event), numeric(1)),
    median = med$time,
    conf_low = med$conf_low,
    conf_high = med$conf_high
  )
  names(table)[4:5] <- paste0(level, c(" LCL", " UCL"))
  rownames(table) <- x$groups$strata
  print(table, digits = digits)
  cat_dropped(x$n_dropped)
  invisible(x)
}

#' Kaplan-Meier estimates at given times
#'
#' `predict()` reads the survival curve (or the cumulative hazard) of each group at the given
#' times. `summary()` gives the fuller table at those times that sits under a survival plot: the
#' number at risk, the events and censorings since the previous time, and the estimate with its
#' standard error and confidence limits.
#'
#' The curves are right-continuous step functions, so the value at time \eqn{t} is the last step
#' at a time \eqn{\le t}. Before the first step the survival is 1 and the cumulative hazard 0. The
#' cumulative hazard is the Nelson-Aalen estimate, \eqn{\sum_{t_i \le t} d_i / n_i}.
#'
#' @param object A [kaplan_meier()] fit.
#' @param times One or more times.
#' @param what `"survival"` (the default) for the survival probability, or `"cumhaz"` for the
#'   cumulative hazard.
#' @param ... Unused.
#'
#' @return `predict()` gives a data frame with one row per group and time: `strata`, the grouping
#'   variables, `time`, and `estimate`. `summary()` gives `strata`, the grouping variables, `time`,
#'   `n_risk`, `n_event`, `n_censor`, `estimate`, `std_error`, `conf_low`, and `conf_high`. Times
#'   are sorted in `summary()`, and the events and censorings are those after the previous time
#'   (from the start for the first time) up to and including this one. The number at risk is 0
#'   after the last observed time.
#'
#' @examples
#' lung <- data.frame(
#'   time = c(306, 455, 1010, 210, 883, 1022, 310, 361, 218, 166),
#'   status = c(2, 2, 1, 2, 2, 1, 2, 2, 2, 2),
#'   sex = c(1, 1, 1, 1, 1, 2, 2, 2, 2, 2)
#' )
#' fit <- kaplan_meier(Surv(time, status) ~ sex, data = lung)
#' predict(fit, times = c(200, 400))
#' summary(fit, times = c(0, 250, 500))
#' @name kaplan_meier_predict
#' @export
predict.kaplan_meier <- function(object, times, what = c("survival", "cumhaz"), ...) {
  what <- match.arg(what)
  times <- check_times(times)
  tables <- lapply(object$curves, function(curve) {
    value <- if (what == "survival") {
      step_at(curve$time, curve$estimate, times, 1)
    } else {
      step_at(curve$time, km_cumhaz(curve), times, 0)
    }
    data.frame(time = times, estimate = value)
  })
  bind_groups(object$groups, tables)
}

#' @rdname kaplan_meier_predict
#' @export
summary.kaplan_meier <- function(object, times, ...) {
  times <- sort(check_times(times))
  tables <- lapply(object$curves, function(curve) km_summary_at(curve, times))
  bind_groups(object$groups, tables)
}

km_cumhaz <- function(curve) {
  cumsum(ifelse(curve$n_risk > 0, curve$n_event / curve$n_risk, 0))
}

# The curve at sorted `times`, with the counts in the intervals between them.
km_summary_at <- function(curve, times) {
  # The number at risk at t is the number at risk at the first observed time at or after t.
  after <- findInterval(times, curve$time, left.open = TRUE) + 1L
  n_risk <- ifelse(after <= nrow(curve), curve$n_risk[pmin(after, nrow(curve))], 0)
  upto <- findInterval(times, curve$time)
  counts <- function(x) diff(c(0, c(0, cumsum(x))[upto + 1L]))
  data.frame(
    time = times,
    n_risk = n_risk,
    n_event = counts(curve$n_event),
    n_censor = counts(curve$n_censor),
    estimate = step_at(curve$time, curve$estimate, times, 1),
    std_error = step_at(curve$time, curve$std_error, times, 0),
    conf_low = step_at(curve$time, curve$conf_low, times, 1),
    conf_high = step_at(curve$time, curve$conf_high, times, 1)
  )
}

#' Restricted mean survival time
#'
#' `rmst()` gives the restricted mean survival time up to `tau`: the area under the survival curve
#' on \eqn{[0, \tau]}, which is the expected survival time over that window. Unlike the median, it
#' uses all the follow-up in the window and is defined even when the curve never reaches 0.5.
#' `rmrl()` gives the restricted mean residual life at a landmark `s`: the expected additional
#' survival time in \eqn{(s, \tau]} for subjects who survive to `s`,
#' \eqn{\int_s^\tau S(u)\,du / S(s)}. `rmrl(fit, 0, tau)` equals `rmst(fit, tau)`.
#'
#' The standard error is the usual restricted-mean estimator,
#' \eqn{\sqrt{\sum A_i^2 d_i / (n_i (n_i - d_i))}} over the event times \eqn{t_i \le \tau}, where
#' \eqn{A_i} is the area under the curve from \eqn{t_i} to \eqn{\tau}. For `rmrl()` the sum runs
#' over \eqn{(s, \tau]} and is divided by \eqn{S(s)}. Confidence limits are the estimate plus or
#' minus \eqn{z} standard errors, with the lower limit floored at 0.
#'
#' @param object A fit with a survival curve, such as a [kaplan_meier()] fit.
#' @param tau The end of the window.
#' @param s The landmark time, at least 0 and less than `tau`.
#' @param ... Passed to methods.
#'
#' @return A data frame with one row per group: `strata`, the grouping variables, `tau` (and `s`
#'   for `rmrl()`), `estimate`, `std_error`, `conf_low`, and `conf_high`. The estimate of `rmrl()`
#'   is `NA` for a group in which everyone has had the event by `s`.
#'
#' @examples
#' lung <- data.frame(
#'   time = c(306, 455, 1010, 210, 883, 1022, 310, 361, 218, 166),
#'   status = c(2, 2, 1, 2, 2, 1, 2, 2, 2, 2),
#'   sex = c(1, 1, 1, 1, 1, 2, 2, 2, 2, 2)
#' )
#' fit <- kaplan_meier(Surv(time, status) ~ sex, data = lung)
#' rmst(fit, tau = 365)
#' rmrl(fit, s = 200, tau = 730)
#' @export
rmst <- function(object, tau, ...) {
  UseMethod("rmst")
}

#' @rdname rmst
#' @export
rmrl <- function(object, s, tau, ...) {
  UseMethod("rmrl")
}

#' @rdname rmst
#' @export
rmst.kaplan_meier <- function(object, tau, ...) {
  check_number(tau, "tau")
  z <- z_value(object$conf_level)
  tables <- lapply(object$curves, function(curve) {
    value <- km_rmst(curve, tau)
    data.frame(
      tau = tau,
      estimate = value[["estimate"]],
      std_error = value[["std_error"]],
      conf_low = max(0, value[["estimate"]] - z * value[["std_error"]]),
      conf_high = value[["estimate"]] + z * value[["std_error"]]
    )
  })
  bind_groups(object$groups, tables)
}

#' @rdname rmst
#' @export
rmrl.kaplan_meier <- function(object, s, tau, ...) {
  check_number(s, "s", min = 0)
  check_number(tau, "tau")
  if (tau <= s) {
    stop("`tau` must be greater than `s`.", call. = FALSE)
  }
  z <- z_value(object$conf_level)
  tables <- lapply(object$curves, function(curve) {
    value <- km_rmst(curve, tau, s)
    data.frame(
      s = s,
      tau = tau,
      estimate = value[["estimate"]],
      std_error = value[["std_error"]],
      conf_low = max(0, value[["estimate"]] - z * value[["std_error"]]),
      conf_high = value[["estimate"]] + z * value[["std_error"]]
    )
  })
  bind_groups(object$groups, tables)
}

# The area under one curve over [s, tau] divided by S(s), and its standard error. The curve is 1
# on [0, t_1) and S(t_i) on [t_i, t_{i+1}), and the last piece runs to tau.
km_rmst <- function(curve, tau, s = 0) {
  t <- curve$time
  n <- curve$n_risk
  d <- curve$n_event
  starts <- c(0, t)
  heights <- c(1, curve$estimate)
  ends <- c(t, tau)

  s_at <- step_at(t, curve$estimate, s, 1)
  if (s_at <= 0) {
    return(c(estimate = NA_real_, std_error = NA_real_))
  }
  window <- pmax(pmin(ends, tau) - pmax(pmin(starts, tau), s), 0)
  estimate <- sum(heights * window) / s_at

  # A_i, the area from each time to tau under the whole curve.
  area <- heights * pmax(pmin(ends, tau) - pmin(starts, tau), 0)
  area_from <- rev(cumsum(rev(area)))[-1L]
  use <- t > s & t <= tau & n - d > 0
  if (s == 0) {
    use <- t <= tau & n - d > 0
  }
  variance <- sum((area_from^2 * d / (n * (n - d)))[use])
  c(estimate = estimate, std_error = sqrt(variance) / s_at)
}
