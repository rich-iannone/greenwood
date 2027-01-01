# The actuarial (Cutler-Ederer) life table: survival estimated over fixed intervals, with those
# withdrawn during an interval counted as at risk for half of it.

#' The actuarial life table
#'
#' `life_table()` groups follow-up into fixed intervals, such as years since diagnosis, and
#' estimates the probability of surviving each one. It's the classic summary of survival when
#' event times are only known to the interval, as in registry and insurance data, and a compact one
#' when they're known exactly.
#'
#' Subjects withdrawn during an interval are assumed to leave, on average, halfway through it, so
#' each counts as at risk for half the interval. The number at risk in interval \eqn{j} is
#' \eqn{n'_j = n_j - c_j / 2}, where \eqn{n_j} enter the interval and \eqn{c_j} are withdrawn in
#' it. With \eqn{d_j} events, the probability of an event in the interval is
#' \eqn{q_j = d_j / n'_j}, and survival to the start of interval \eqn{j} is
#' \eqn{S_j = \prod_{i < j} (1 - q_i)}.
#'
#' Greenwood's standard error of survival is
#' \eqn{S_j \sqrt{\sum_{i < j} d_i / (n'_i (n'_i - d_i))}}. With interval width \eqn{h_j}, the
#' density is \eqn{f_j = S_j q_j / h_j} and the hazard is
#' \eqn{\lambda_j = d_j / (h_j (n'_j - d_j / 2))}, with the standard errors of Gehan (1969). An
#' interval that no one enters has no estimate of \eqn{q_j}, so the estimates for later intervals
#' are missing too.
#'
#' @inheritParams kaplan_meier
#' @param formula A formula with a right-censored [Surv()] response on the left and either `1`
#'   (one table) or one or more grouping variables on the right, such as `Surv(time, status) ~ sex`.
#' @param breaks The start of each interval, in increasing order. Interval \eqn{j} runs from
#'   `breaks[j]` up to (not including) `breaks[j + 1]`, and the last interval is open, so it holds
#'   all later follow-up. No follow-up time may come before the first break.
#'
#' @return A data frame with one row per group and interval: `strata`, the grouping variables,
#'   `start` and `end` (infinite for the last interval), `n_enter` (the number entering the
#'   interval), `n_censor` (the number withdrawn in it), `n_event`, `n_risk` (the effective number
#'   at risk, `n_enter - n_censor / 2`), `prob_event` (the conditional probability of an event in
#'   the interval), `estimate`, `std_error`, `conf_low`, and `conf_high` (survival at the start of
#'   the interval), `density` and `density_std_error`, and `hazard` and `hazard_std_error` (at the
#'   interval's midpoint, and missing for the last interval). The layout is the same for one table
#'   (`strata` is `"all"`) as for several.
#'
#' @references Cutler SJ and Ederer F (1958). Maximum utilization of the life table method in
#'   analyzing survival. *Journal of Chronic Diseases*, 8, 699-712.
#'
#'   Gehan EA (1969). Estimating survival functions from the life table. *Journal of Chronic
#'   Diseases*, 21, 629-644.
#'
#' @examples
#' life_table(Surv(time, status) ~ 1, data = lung, breaks = seq(0, 900, 150))
#' life_table(Surv(time, status) ~ sex, data = lung, breaks = c(0, 365, 730))
#' @export
life_table <- function(formula,
                       data,
                       breaks,
                       weights,
                       subset,
                       na.action = stats::na.omit,
                       conf_type = c("log", "log-log", "plain"),
                       conf_level = 0.95) {
  conf_type <- match.arg(conf_type)
  check_conf_level(conf_level)
  if (missing(breaks) || !is.numeric(breaks) || length(breaks) == 0L ||
    any(!is.finite(breaks))) {
    stop("`breaks` must be one or more finite numbers.", call. = FALSE)
  }
  if (any(diff(breaks) <= 0)) {
    stop("`breaks` must be strictly increasing.", call. = FALSE)
  }
  breaks <- as.numeric(breaks)

  frame <- gw_model_frame(
    match.call(expand.dots = FALSE), parent.frame(), formula, if (missing(data)) NULL else data,
    groups = TRUE
  )
  parts <- surv_parts(frame$response, "life_table()", types = "right")
  if (any(parts$stop < breaks[1L])) {
    stop("Every follow-up time must be at or after the first of `breaks`.", call. = FALSE)
  }
  w <- frame$weights
  z <- z_value(conf_level)
  groups <- group_keys(frame$vars, nrow(frame$mf))
  tables <- lapply(seq_len(nrow(groups$keys)), function(g) {
    rows <- groups$index == g
    life_table_block(parts$stop[rows], parts$event[rows], w[rows], breaks, conf_type, z)
  })
  bind_groups(groups$keys, tables)
}

# One group's life table.
life_table_block <- function(time, event, w, breaks, conf_type, z) {
  k <- length(breaks)
  end <- c(breaks[-1L], Inf)
  interval <- findInterval(time, breaks)
  n_event <- tabulate_sum(interval, w * (event == 1), k)
  n_censor <- tabulate_sum(interval, w * (event == 0), k)
  # Every time is at or after the first break, so those entering an interval are those leaving it
  # or a later one.
  n_enter <- rev(cumsum(rev(n_event + n_censor)))
  n_risk <- n_enter - n_censor / 2
  width <- end - breaks
  q <- n_event / n_risk
  p <- 1 - q
  estimate <- c(1, cumprod(p)[-k])
  terms <- ifelse(n_event == 0, 0, n_event / (n_risk * (n_risk - n_event)))
  green <- c(0, cumsum(terms)[-k])
  sigma <- sqrt(green)
  limits <- km_limits(estimate, sigma, conf_type, z)
  density <- estimate * q / width
  density_se <- estimate / width * sqrt(q^2 * green + q * p / n_risk)
  hazard <- n_event / (width * (n_risk - n_event / 2))
  hazard_se <- suppressWarnings(
    sqrt((1 - (width * hazard / 2)^2) * hazard * 2 / (width * (1 + p) * n_risk))
  )
  density[k] <- density_se[k] <- hazard[k] <- hazard_se[k] <- NA_real_
  data.frame(
    start = breaks, end = end, n_enter = n_enter, n_censor = n_censor, n_event = n_event,
    n_risk = n_risk, prob_event = q, estimate = estimate, std_error = estimate * sigma,
    conf_low = limits$low, conf_high = limits$high, density = density,
    density_std_error = density_se, hazard = hazard, hazard_std_error = hazard_se
  )
}
