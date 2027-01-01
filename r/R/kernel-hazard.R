# Kernel smoothing of the Nelson-Aalen increments, with the boundary kernels of Mueller and Wang
# (1994). Replayed against fixtures/r/kernel_hazard_*.json by tests/testthat/test-kernel-hazard.R.

#' Kernel-smoothed hazard
#'
#' `kernel_hazard()` estimates the hazard function itself, a smooth curve, by spreading each jump of
#' the Nelson-Aalen cumulative hazard over a window of times around it. It gives one curve for the
#' whole sample, or one curve per group when the right-hand side of the formula names grouping
#' variables.
#'
#' The estimate at time \eqn{t} is
#' \deqn{\hat h(t) = \frac{1}{b} \sum_j K\left(\frac{t - t_j}{b}\right) \frac{d_j}{n_j},}
#' where the sum is over the event times \eqn{t_j}, \eqn{d_j / n_j} is the Nelson-Aalen increment
#' there, \eqn{K} is the kernel, and \eqn{b} is the bandwidth. Its variance is estimated by
#' \eqn{b^{-2} \sum_j K^2((t - t_j) / b) d_j / n_j^2}, and the confidence limits are built on the
#' log scale.
#'
#' Within one bandwidth of the start of follow-up, the window reaches back to times where no event
#' can happen, so the plain kernel underestimates the hazard. With `boundary = "left"` (the
#' default), the boundary kernels of Mueller and Wang (1994) correct for this. `boundary = "both"`
#' also corrects at `max_time`, which suits a hazard that is only of interest up to that time.
#' Boundary kernels can dip below zero, so a negative estimate is set to 0.
#'
#' The bandwidth sets how smooth the curve is. The default,
#' \eqn{(t_{max} - t_{min}) / (8 d^{1/5})} with \eqn{d} the number of events, is a rough starting
#' point. Try a few values and compare the curves.
#'
#' Right-censored data and counting-process data are supported. With counting-process data,
#' `Surv(start, stop, event)`, a subject is at risk only after its start time.
#'
#' @inheritParams kaplan_meier
#' @param bandwidth The half-width of the smoothing window, in the units of the time scale. The
#'   default `NULL` uses the rule of thumb above, separately for each group.
#' @param kernel The kernel: `"epanechnikov"` (the default), `"rectangular"`, `"biweight"`, or
#'   `"triweight"`.
#' @param boundary Where to correct for the edge of the data: `"left"` (the default) at
#'   `min_time`, `"both"` at `min_time` and `max_time`, or `"none"`.
#' @param min_time,max_time The window of times for the estimate. By default it runs from the
#'   earliest start time (0 for right-censored data) to the last event time, separately for each
#'   group.
#'
#' @return A `kernel_hazard` object. Use [as.data.frame()] for the estimate on an evenly spaced
#'   grid of times, and [predict()] for the estimate at given times. Printing it shows the number
#'   of subjects, the number of events, the window, and the bandwidth of each group.
#'
#'   The table from [as.data.frame()] has the columns `strata`, the grouping variables, `time`,
#'   `estimate`, `std_error`, `conf_low`, and `conf_high`. The layout is the same for one curve
#'   (`strata` is `"all"`) as for several. Its `n_grid` argument (101 by default) sets the number
#'   of times.
#'
#' @references Mueller, H.-G. and Wang, J.-L. (1994). Hazard rate estimation under random
#'   censoring with varying kernels and bandwidths. *Biometrics*, 50, 61-76.
#'
#' @examples
#' lung <- data.frame(
#'   time = c(306, 455, 1010, 210, 883, 1022, 310, 361, 218, 166, 170, 654, 728, 71, 567),
#'   status = c(2, 2, 1, 2, 2, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2)
#' )
#'
#' fit <- kernel_hazard(Surv(time, status) ~ 1, data = lung, bandwidth = 200)
#' fit
#' head(as.data.frame(fit, n_grid = 11))
#'
#' # The hazard at given times
#' predict(fit, times = c(100, 300, 500))
#' @export
kernel_hazard <- function(formula,
                          data,
                          weights,
                          subset,
                          na.action = stats::na.omit,
                          bandwidth = NULL,
                          kernel = c("epanechnikov", "rectangular", "biweight", "triweight"),
                          boundary = c("left", "both", "none"),
                          min_time = NULL,
                          max_time = NULL,
                          conf_level = 0.95) {
  kernel <- match.arg(kernel)
  boundary <- match.arg(boundary)
  check_conf_level(conf_level)
  if (!is.null(bandwidth)) {
    check_number(bandwidth, "bandwidth")
    if (bandwidth <= 0) {
      stop("`bandwidth` must be a positive number.", call. = FALSE)
    }
  }
  if (!is.null(min_time)) check_number(min_time, "min_time")
  if (!is.null(max_time)) check_number(max_time, "max_time")

  frame <- gw_model_frame(
    match.call(expand.dots = FALSE), parent.frame(), formula, if (missing(data)) NULL else data,
    groups = TRUE
  )
  parts <- surv_parts(frame$response, "kernel_hazard()", bounds_hint = CURVE_BOUNDS_HINT)
  w <- frame$weights

  groups <- group_keys(frame$vars, nrow(frame$mf))
  curves <- lapply(seq_len(nrow(groups$keys)), function(g) {
    rows <- groups$index == g
    kh_curve(parts$start[rows], parts$stop[rows], parts$event[rows], w[rows],
      bandwidth = bandwidth, min_time = min_time, max_time = max_time,
      label = groups$keys$strata[g]
    )
  })

  structure(
    list(
      curves = curves,
      groups = groups$keys,
      kernel = kernel,
      boundary = boundary,
      conf_level = conf_level,
      n_dropped = frame$n_dropped,
      formula = formula,
      call = match.call()
    ),
    class = "kernel_hazard"
  )
}

# One group's Nelson-Aalen increments, window, and bandwidth.
kh_curve <- function(start, stop, event, w, bandwidth, min_time, max_time, label) {
  if (!any(event == 1 & w > 0)) {
    stop(sprintf("`kernel_hazard()` needs events, and group \"%s\" has none.", label), call. = FALSE)
  }
  counts <- count_events(start, stop, event, w)
  keep <- counts$n_event > 0
  time <- counts$time[keep]
  n_risk <- counts$n_risk[keep]
  n_event <- counts$n_event[keep]
  entered <- start[is.finite(start)]
  low <- if (!is.null(min_time)) min_time else if (length(entered)) min(entered) else 0
  high <- if (is.null(max_time)) max(time) else max_time
  if (!(low < high)) {
    stop(sprintf(
      "`min_time` must be less than `max_time` (group \"%s\" has %s and %s).",
      label, format(low), format(high)
    ), call. = FALSE)
  }
  if (is.null(bandwidth)) {
    bandwidth <- (high - low) / (8 * sum(event == 1 & w > 0)^0.2)
  }
  list(
    time = time,
    increment = n_event / n_risk,
    variance = n_event / n_risk^2,
    min_time = low,
    max_time = high,
    bandwidth = bandwidth,
    n = counts$n_risk[1L],
    n_events = sum(n_event)
  )
}

# The kernel K(q, x) of Mueller and Wang (1994), Table 1. With q = 1 it is the plain kernel on
# (-1, 1), and with q < 1 the boundary kernel on (-1, q].
kh_kernel <- function(kernel, q, x) {
  if (q == 1) {
    inside <- abs(x) < 1
    value <- switch(kernel,
      rectangular = rep(0.5, length(x)),
      epanechnikov = 0.75 * (1 - x^2),
      biweight = 15 / 16 * (1 - x^2)^2,
      triweight = 35 / 32 * (1 - x^2)^3
    )
  } else {
    inside <- x > -1 & x <= q
    value <- switch(kernel,
      rectangular = 2 / (1 + q)^3 * (2 * (1 - q + q^2) + 3 * (1 - q) * x),
      epanechnikov = 12 * (x + 1) / (1 + q)^4 * ((3 * q^2 - 2 * q + 1) / 2 + x * (1 - 2 * q)),
      biweight = 60 * (x + 1)^2 * (q - x) / (1 + q)^6 * (2 * q^2 - 2 * q + 1 + x * (2 - 3 * q)),
      triweight = 280 * (1 + x)^3 * (q - x)^2 / (1 + q)^8 *
        ((5 * q^2 - 6 * q + 3) / 2 + x * (3 - 4 * q))
    )
  }
  ifelse(inside, value, 0)
}

# The estimate, standard error, and limits of one curve at `times`. Outside the window they are NA.
kh_estimate <- function(curve, times, kernel, boundary, z) {
  b <- curve$bandwidth
  low <- curve$min_time
  high <- curve$max_time
  values <- vapply(times, function(t) {
    if (t < low || t > high) {
      return(c(NA_real_, NA_real_))
    }
    u <- (t - curve$time) / b
    k <- if (boundary == "none" || (low + b <= t && t <= high - b)) {
      kh_kernel(kernel, 1, u)
    } else if (t < low + b) {
      kh_kernel(kernel, (t - low) / b, u)
    } else if (boundary == "left") {
      kh_kernel(kernel, 1, u)
    } else {
      kh_kernel(kernel, (high - t) / b, -u)
    }
    c(sum(k * curve$increment) / b, sqrt(sum(k^2 * curve$variance)) / b)
  }, numeric(2))
  estimate <- pmax(values[1L, ], 0)
  std_error <- values[2L, ]
  factor <- ifelse(!is.na(estimate) & estimate > 0, exp(z * std_error / estimate), 1)
  data.frame(
    time = times,
    estimate = estimate,
    std_error = std_error,
    conf_low = estimate / factor,
    conf_high = estimate * factor
  )
}

#' @param x A [kernel_hazard()] fit.
#' @param n_grid The number of evenly spaced times, from `min_time` to `max_time`.
#' @rdname kernel_hazard_predict
#' @export
as.data.frame.kernel_hazard <- function(x, ..., n_grid = 101) {
  check_number(n_grid, "n_grid", min = 2)
  z <- z_value(x$conf_level)
  tables <- lapply(x$curves, function(curve) {
    times <- seq(curve$min_time, curve$max_time, length.out = n_grid)
    kh_estimate(curve, times, x$kernel, x$boundary, z)
  })
  bind_groups(x$groups, tables)
}

#' Kernel-smoothed hazard at given times
#'
#' `predict()` reads the smoothed hazard of each group at the given times, with its standard error
#' and confidence limits. `as.data.frame()` reads it on an evenly spaced grid across each group's
#' window. Outside the window (from `min_time` to `max_time`) the estimate is `NA`.
#'
#' @param object A [kernel_hazard()] fit.
#' @param times One or more times.
#' @param ... Unused.
#'
#' @return A data frame with one row per group and time: `strata`, the grouping variables, `time`,
#'   `estimate`, `std_error`, `conf_low`, and `conf_high`.
#'
#' @examples
#' lung <- data.frame(
#'   time = c(306, 455, 1010, 210, 883, 1022, 310, 361, 218, 166, 170, 654, 728, 71, 567),
#'   status = c(2, 2, 1, 2, 2, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2)
#' )
#' fit <- kernel_hazard(Surv(time, status) ~ 1, data = lung, bandwidth = 200)
#' predict(fit, times = c(100, 300, 500))
#' as.data.frame(fit, n_grid = 5)
#' @name kernel_hazard_predict
#' @export
predict.kernel_hazard <- function(object, times, ...) {
  times <- check_times(times)
  z <- z_value(object$conf_level)
  tables <- lapply(object$curves, function(curve) {
    kh_estimate(curve, times, object$kernel, object$boundary, z)
  })
  bind_groups(object$groups, tables)
}

#' @export
print.kernel_hazard <- function(x, digits = getOption("digits"), ...) {
  cat("<kernel_hazard> ", deparse_formula(x$formula), "\n\n", sep = "")
  pick <- function(field) vapply(x$curves, function(curve) curve[[field]], numeric(1))
  table <- data.frame(
    n = pick("n"),
    events = pick("n_events"),
    min_time = pick("min_time"),
    max_time = pick("max_time"),
    bandwidth = pick("bandwidth")
  )
  rownames(table) <- x$groups$strata
  print(table, digits = digits)
  cat(sprintf("\nKernel: %s, boundary correction: %s\n", x$kernel, x$boundary))
  cat_dropped(x$n_dropped)
  invisible(x)
}
