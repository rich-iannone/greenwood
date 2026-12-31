#' Covariate-adjusted survival curves
#'
#' `adjusted_survival()` gives a model's survival curves with one variable set to each of its
#' values, averaged over the rows of a data set.
#'
#' For each value \eqn{a} of `variable`, every row of `data` is given that value, keeping its other
#' covariates, and the model's survival curves for the rows are averaged:
#' \deqn{\bar{S}_a(t) = \frac{1}{n} \sum_{i=1}^{n} \hat{S}(t \mid a, x_i).}
#' This is direct standardization (the g-formula). The curves compare the values of `variable` in
#' one population, the rows of `data`, so they differ only through `variable`. A curve for a
#' subject at the covariate means, by contrast, describes no one in particular, and a Kaplan-Meier
#' curve per group also reflects how the groups differ in their other covariates.
#'
#' A row of `data` is skipped when it's missing a covariate other than `variable`, so every curve
#' averages over the same rows. Each row counts once, whatever its case weight in the fit.
#'
#' The standard error comes from the influence function of the whole estimate. It covers the
#' uncertainty in the coefficients and the baseline hazard (with the fit's tie handling), and in the
#' average over the rows of `data`. Each row's influence is the derivative of the estimate with
#' respect to its case weight, scaled by the weight, and a clustered fit sums it within clusters, as
#' the robust variance of the coefficients does. When `data` holds the rows the model was fit to
#' (after the rows the fit couldn't use are dropped), each row's influence on the fit and on the
#' average are added together. Otherwise `data` is treated as a sample independent of the fit's.
#'
#' The confidence limits are taken on the log scale, as for the model's predicted curves, and the
#' upper limit is capped at 1. A model with a shared frailty isn't supported, and neither is a
#' [cox_ph()] fit with `ties = "exact"`, which has no score residuals for the influence function.
#'
#' @param object A fitted model.
#' @param ... Passed on to methods.
#'
#' @return A data frame with one row per value and time, and the columns `strata` (the curve's
#'   label, such as `"sex=1"`), `variable` itself (with the values set), `time`, `estimate`,
#'   `std_error`, `conf_low`, and `conf_high`. The limits are at the model's confidence level.
#'
#' @export
adjusted_survival <- function(object, ...) {
  UseMethod("adjusted_survival")
}

#' @describeIn adjusted_survival For a [cox_ph()] fit. Each row's stratum is read from `data`, and
#'   `variable` can be one of the stratifying variables, so each value has its own baseline hazard.
#'
#' @param variable The name of the column to set. It must be a covariate of the model or one of
#'   its stratifying variables.
#' @param data A data frame of the rows to average over. It needs every variable the model reads,
#'   and is usually the data the model was fit to.
#' @param values The values of `variable` to set, one curve each. The default is every value in
#'   `data`: a factor's levels in their order, and otherwise the sorted values.
#' @param times The times at which to report the curves. The default is the model's event times.
#'
#' @examples
#' lung <- data.frame(
#'   time = c(306, 455, 1010, 210, 883, 1022, 310, 361, 218, 166, 170, 654, 728, 71, 567),
#'   status = c(2, 2, 1, 2, 2, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2),
#'   age = c(74, 68, 56, 57, 60, 74, 68, 71, 53, 61, 57, 68, 68, 60, 57),
#'   sex = c(1, 1, 1, 1, 1, 1, 2, 2, 1, 1, 1, 2, 2, 1, 1)
#' )
#' fit <- cox_ph(Surv(time, status) ~ age + sex, data = lung)
#' adjusted_survival(fit, variable = "sex", data = lung, times = c(200, 400))
#' @export
adjusted_survival.cox_ph <- function(object, variable, data, values = NULL, times = NULL, ...) {
  if (!is.null(object$frailty)) {
    stop("`adjusted_survival()` doesn't support models with a shared frailty.", call. = FALSE)
  }
  if (identical(object$ties, "exact")) {
    stop(
      "`adjusted_survival()` needs the score residuals, which a `ties = \"exact\"` fit doesn't have.",
      call. = FALSE
    )
  }
  if (!is.character(variable) || length(variable) != 1L || is.na(variable)) {
    stop("`variable` must be a single column name.", call. = FALSE)
  }
  if (!is.data.frame(data)) {
    stop("`data` must be a data frame.", call. = FALSE)
  }
  if (!variable %in% names(data)) {
    stop(sprintf("`data` has no column `%s`.", variable), call. = FALSE)
  }
  strata_vars <- unlist(lapply(object$strata_names, function(name) all.vars(str2lang(name))))
  if (!variable %in% c(all.vars(object$terms), strata_vars)) {
    stop(
      sprintf(
        "`%s` isn't a covariate or a stratifying variable of the model, so setting it would leave every curve the same.",
        variable
      ),
      call. = FALSE
    )
  }
  observed <- data[[variable]]
  if (is.null(values)) {
    present <- observed[!is.na(observed)]
    values <- if (is.factor(observed)) {
      levels(observed)[levels(observed) %in% as.character(present)]
    } else {
      sort(unique(present), method = "radix")
    }
  }
  if (length(values) == 0L) {
    stop(sprintf("`data` has no values of `%s` to set.", variable), call. = FALSE)
  }
  if (anyNA(values)) {
    stop("`values` can't hold a missing value.", call. = FALSE)
  }
  if (is.factor(observed) && !all(as.character(values) %in% levels(observed))) {
    stop(sprintf("`values` must be levels of `%s`.", variable), call. = FALSE)
  }
  setup <- object$setup
  times <- if (is.null(times)) {
    sort(unique(unlist(lapply(setup$layers, `[[`, "times"))))
  } else {
    check_times(times)
  }

  # The design and the stratum of every row of `data`, under each value of `variable`.
  env <- environment(object$formula)
  strata_missing <- function(frame) {
    missing <- logical(nrow(frame))
    for (name in object$strata_names) {
      missing <- missing | is.na(eval(str2lang(name), frame, env))
    }
    missing
  }
  frames <- lapply(seq_along(values), function(k) {
    cf <- data
    cf[[variable]] <- rep(values[k], nrow(cf))
    if (is.factor(observed) && !is.factor(values)) {
      cf[[variable]] <- factor(cf[[variable]], levels = levels(observed))
    }
    cf
  })
  designs <- lapply(frames, function(cf) cox_new_design(object, cf))
  offsets <- lapply(frames, function(cf) cox_new_offset(object, cf))
  keep <- rep(TRUE, nrow(data))
  for (k in seq_along(frames)) {
    keep <- keep & stats::complete.cases(designs[[k]]) & !is.na(offsets[[k]]) &
      !strata_missing(frames[[k]])
  }
  if (!any(keep)) {
    stop("No row of `data` has every variable the model needs.", call. = FALSE)
  }

  pieces <- adjusted_pieces(object, times)
  detail <- pieces$detail
  naive_var <- if (is.null(object$naive_var)) object$var else object$naive_var
  dfbeta <- (cox_score_residuals(object, detail) * setup$w) %*% naive_var
  match_rows <- adjusted_fit_rows(object, data, keep, strata_missing)
  clusters <- if (is.null(object$cluster)) NULL else match(object$cluster, unique(object$cluster))

  z <- z_value(object$conf_level)
  n_strata <- length(setup$layers)
  tables <- lapply(seq_along(values), function(k) {
    x <- sweep(designs[[k]][keep, , drop = FALSE], 2L, object$means)
    stratum <- cox_new_strata(object, frames[[k]][keep, , drop = FALSE])
    n <- nrow(x)
    risk <- exp(linear_predictor(x, object$coefficients) + offsets[[k]][keep])
    hazard <- pieces$cumhaz[stratum, , drop = FALSE] * risk
    surv <- exp(-hazard)
    estimate <- colMeans(surv)

    # The derivative of the mean curve with respect to each stratum's cumulative hazard, and with
    # respect to the coefficients (directly and through the cumulative hazards).
    by_stratum <- matrix(0, n_strata, length(times))
    sums <- rowsum(surv * risk / n, stratum, reorder = TRUE)
    by_stratum[as.integer(rownames(sums)), ] <- sums
    slope <- crossprod(surv * hazard, x) / n
    for (g in seq_len(n_strata)) {
      slope <- slope + by_stratum[g, ] * pieces$coef_slope[[g]]
    }
    fit_part <- -by_stratum[object$stratum, , drop = FALSE] * pieces$direct -
      dfbeta %*% t(slope)
    mean_part <- sweep(surv, 2L, estimate) / n
    if (!is.null(match_rows)) {
      fit_part <- fit_part + mean_part[match_rows, , drop = FALSE]
      mean_part <- mean_part[-match_rows, , drop = FALSE]
    }
    if (!is.null(clusters)) {
      fit_part <- rowsum(fit_part, clusters, reorder = FALSE)
    }
    se <- sqrt(colSums(fit_part^2) + colSums(mean_part^2))

    spread <- exp(z * se / estimate)
    positive <- estimate > 0
    out <- data.frame(
      strata = strata_labels(stats::setNames(list(values[k]), variable)),
      value = rep(values[k], length(times)),
      time = times,
      estimate = estimate,
      std_error = se,
      conf_low = ifelse(positive, estimate / spread, NA_real_),
      conf_high = ifelse(positive, pmin(estimate * spread, 1), NA_real_),
      stringsAsFactors = FALSE
    )
    names(out)[2L] <- variable
    out
  })
  out <- do.call(rbind, tables)
  if (is.factor(observed)) {
    out[[variable]] <- factor(as.character(out[[variable]]), levels = levels(observed))
  }
  rownames(out) <- NULL
  out
}

# The cumulative baseline hazard of each stratum at `times`, its derivative with respect to the
# coefficients, and each fitted row's case weight times the derivative of its stratum's cumulative
# hazard with respect to that weight, holding the coefficients fixed. A row with relative risk r
# changes each hazard increment by -w r (the sum of the mean event weight over the squared
# risk-set sums) while it's at risk, and a row dying at the time adds w times the sum of the
# reciprocal risk-set sums over the m tied deaths, divided by m, plus w r times the sum over the
# Efron steps of their fraction j / m times the mean event weight over the squared risk-set sum.
# All are on the scale of the centered covariates, which leaves the adjusted curves unchanged.
adjusted_pieces <- function(object, times) {
  setup <- object$setup
  detail <- cox_detail(object)
  n <- nrow(setup$x)
  p <- ncol(setup$x)
  risk <- exp(object$linear_predictors)
  n_strata <- length(setup$layers)
  cumhaz <- matrix(0, n_strata, length(times))
  coef_slope <- vector("list", n_strata)
  direct <- matrix(0, n, length(times))
  for (s in seq_len(n_strata)) {
    layer <- setup$layers[[s]]
    piece <- detail[[s]]
    coef_slope[[s]] <- matrix(0, length(times), p)
    if (is.null(piece)) {
      next
    }
    upto <- findInterval(times, piece$times) + 1L
    cumhaz[s, ] <- c(0, cumsum(piece$hazard))[upto]
    for (k in seq_len(p)) {
      coef_slope[[s]][, k] <- -c(0, cumsum(piece$x_hazard[, k]))[upto]
    }

    rows <- layer$rows
    first <- findInterval(setup$start[rows], piece$times)
    last <- vapply(times, function(t) findInterval(pmin(setup$stop[rows], t), piece$times),
      numeric(length(rows)))
    last <- matrix(pmax(last, first), nrow = length(rows))
    cum_at_risk <- c(0, cumsum(piece$hazard2))
    effect <- -risk[rows] * (matrix(cum_at_risk[last + 1L], nrow = length(rows)) -
      cum_at_risk[first + 1L])
    dead <- layer$dead
    if (length(dead) > 0L) {
      own <- (piece$hazard / piece$n_event)[layer$at] + risk[dead] * piece$tied_hazard2[layer$at]
      local <- match(dead, rows)
      effect[local, ] <- effect[local, , drop = FALSE] +
        outer(setup$stop[dead], times, "<=") * own
    }
    direct[rows, ] <- effect * setup$w[rows]
  }
  list(detail = detail, cumhaz = cumhaz, coef_slope = coef_slope, direct = direct)
}

# Where the fitted rows sit among the kept rows of `data`, or NULL if they aren't there: dropping
# the rows the fit couldn't use (a missing covariate or stratum), what's left must have the fit's
# design and strata row for row.
adjusted_fit_rows <- function(object, data, keep, strata_missing) {
  observed <- cox_new_design(object, data)
  observed_offset <- cox_new_offset(object, data)
  usable <- keep & stats::complete.cases(observed) & !is.na(observed_offset) &
    !strata_missing(data)
  if (sum(usable) != nrow(object$setup$x)) {
    return(NULL)
  }
  x <- sweep(observed[usable, , drop = FALSE], 2L, object$means)
  if (!all(x == object$setup$x) ||
    (!is.null(object$offset) && !all(observed_offset[usable] == object$offset))) {
    return(NULL)
  }
  if (!is.null(object$strata_names) &&
    !identical(cox_new_strata(object, data[usable, , drop = FALSE]), object$stratum)) {
    return(NULL)
  }
  which(usable[keep])
}
