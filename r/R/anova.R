# Likelihood ratio tests for Cox models: anova(). The cox_anova fixture in fixtures/r/ is replayed
# by tests/testthat/test-anova.R.

#' Likelihood ratio tests for Cox models
#'
#' `anova()` tests one Cox model's terms, or compares nested Cox models, with likelihood ratio
#' tests. With one model, the terms are added in the order of the formula, and each row tests the
#' term it adds. With several models, each row after the first tests that model against the one
#' before it, so list them from smallest to largest (or the reverse).
#'
#' The likelihood ratio statistic for two nested models is \eqn{2(\ell_1 - \ell_0)}, twice the
#' difference of their log partial likelihoods. When the smaller model holds, it's chi-square with
#' as many degrees of freedom as the larger model has extra coefficients. A factor or an
#' interaction is one term, so its coefficients are tested together.
#'
#' For one model, the first row is the model with no covariates and each later row adds the next
#' term. The smaller models are refit to the same rows, with the same case weights, strata, and
#' tie handling, so the tests are sequential: each term is tested after the ones before it, and
#' reordering the terms changes the tests (but not the last row's log likelihood).
#'
#' For several models the test needs them to be fit to the same data, so a row dropped from one
#' fit for a missing covariate must be dropped from all of them. Drop those rows first, then fit
#' every model to the same data.
#'
#' The likelihood ratio test assumes independent observations, so a model with a robust or
#' clustered variance is rejected, as is one with a shared frailty.
#'
#' @param object A [cox_ph()] (or [cause_specific_cox()]) fit.
#' @param ... More fits to compare with `object`. They must be fit to the same rows, with the same
#'   response, case weights, strata, and `ties`, and each must nest in the next.
#'
#' @return A data frame with one row per model, and the columns:
#'
#'   - `model`: the model's terms joined by `" + "`, or `"NULL"` for the model with none.
#'   - `loglik`: the log partial likelihood.
#'   - `statistic`: the likelihood ratio statistic against the row above (`NA` in the first row).
#'   - `df`: the number of coefficients the row adds or drops (`NA` in the first row).
#'   - `p_value`: the chi-square p-value of `statistic` on `df` degrees of freedom (`NA` in the
#'     first row).
#'
#' @examples
#' lung <- data.frame(
#'   time = c(306, 455, 1010, 210, 883, 1022, 310, 361, 218, 166, 170, 654, 728, 71, 567),
#'   status = c(2, 2, 1, 2, 2, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2),
#'   age = c(74, 68, 56, 57, 60, 74, 68, 71, 53, 61, 57, 68, 68, 60, 57),
#'   sex = c(1, 1, 1, 1, 1, 1, 2, 2, 1, 1, 1, 2, 2, 1, 1)
#' )
#'
#' # Each term tested as it's added
#' fit <- cox_ph(Surv(time, status) ~ age + sex, data = lung)
#' anova(fit)
#'
#' # The same test for sex, between two nested models
#' small <- cox_ph(Surv(time, status) ~ age, data = lung)
#' anova(small, fit)
#' @name cox_ph_anova
#' @export
anova.cox_ph <- function(object, ...) {
  fits <- c(list(object), list(...))
  for (fit in fits) {
    if (!inherits(fit, "cox_ph")) {
      stop("`anova()` needs `cox_ph()` fits.", call. = FALSE)
    }
    if (isTRUE(fit$robust)) {
      stop(
        "`anova()` needs model-based variances, but a model has a robust or clustered variance. ",
        "The likelihood ratio test assumes independent observations. Fit with ",
        "`robust = FALSE` and no `cluster` if the rows are independent.",
        call. = FALSE
      )
    }
    if (!is.null(fit$frailty)) {
      stop("`anova()` doesn't support models with a shared frailty.", call. = FALSE)
    }
  }

  if (length(fits) == 1L) {
    table <- anova_sequential(object)
    statistic <- 2 * diff(table$loglik)
    added <- diff(table$size)
  } else {
    anova_check_same_data(fits)
    table <- list(
      model = vapply(fits, function(f) anova_label(attr(f$terms, "term.labels")), character(1)),
      loglik = vapply(fits, function(f) f$loglik[2L], numeric(1)),
      size = vapply(fits, function(f) length(f$coefficients), integer(1))
    )
    statistic <- abs(2 * diff(table$loglik))
    added <- abs(diff(table$size))
  }
  p_value <- ifelse(added > 0L, stats::pchisq(statistic, added, lower.tail = FALSE), NA_real_)
  data.frame(
    model = table$model,
    loglik = table$loglik,
    statistic = c(NA_real_, statistic),
    df = c(NA_integer_, added),
    p_value = c(NA_real_, p_value),
    stringsAsFactors = FALSE
  )
}

anova_label <- function(terms) {
  if (length(terms) == 0L) "NULL" else paste(terms, collapse = " + ")
}

# The models adding one term at a time: their labels, log likelihoods, and sizes. Each smaller
# model is refit to the rows, weights, strata, and ties of `object`.
anova_sequential <- function(object) {
  terms <- attr(object$terms, "term.labels")
  setup <- object$setup
  k <- length(terms)
  loglik <- numeric(k + 1L)
  size <- integer(k + 1L)
  loglik[1L] <- object$loglik[1L]
  loglik[k + 1L] <- object$loglik[2L]
  size[k + 1L] <- length(object$coefficients)
  for (j in seq_len(k - 1L)) {
    columns <- which(object$assign <= j)
    smaller <- cox_setup(
      setup$x[, columns, drop = FALSE], setup$start, setup$stop, setup$event, setup$w,
      object$stratum, setup$efron, setup$offset,
      exact = setup$exact, event_offset = setup$event_offset
    )
    loglik[j + 1L] <- cox_newton(smaller, 30, 1e-9)$loglik
    size[j + 1L] <- length(columns)
  }
  list(
    model = vapply(seq(0L, k), function(j) anova_label(terms[seq_len(j)]), character(1)),
    loglik = loglik,
    size = size
  )
}

# Stop unless every model was fit to the same rows, response, weights, strata, and ties.
anova_check_same_data <- function(fits) {
  first <- fits[[1L]]
  for (fit in fits[-1L]) {
    if (!identical(fit$ties, first$ties)) {
      stop(
        sprintf(
          "Every model needs the same `ties`, but they have \"%s\" and \"%s\".",
          first$ties, fit$ties
        ),
        call. = FALSE
      )
    }
    if (fit$n != first$n) {
      stop(
        sprintf("The models were fit to different numbers of rows (%d and %d). ", first$n, fit$n),
        "A row with a missing covariate is dropped from a fit, so drop those rows from the data ",
        "first and fit every model to the same rows.",
        call. = FALSE
      )
    }
    same_response <- isTRUE(all.equal(fit$setup$start, first$setup$start, tolerance = 0)) &&
      isTRUE(all.equal(fit$setup$stop, first$setup$stop, tolerance = 0)) &&
      isTRUE(all.equal(fit$setup$event, first$setup$event, tolerance = 0))
    if (!same_response) {
      stop("The models were fit to different responses or rows.", call. = FALSE)
    }
    if (!isTRUE(all.equal(fit$weights, first$weights, tolerance = 0))) {
      stop("The models were fit with different case weights.", call. = FALSE)
    }
    if (!isTRUE(all.equal(fit$setup$event_offset, first$setup$event_offset, tolerance = 0))) {
      stop("The models were fit with different offsets.", call. = FALSE)
    }
    if (!identical(fit$strata_names, first$strata_names) ||
      !identical(as.integer(fit$stratum), as.integer(first$stratum))) {
      stop("The models were fit with different strata.", call. = FALSE)
    }
  }
}
