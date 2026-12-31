# Synthetic competing-risks data, and survival times simulated from a fitted model. Tested by
# tests/testthat/test-simulate.R, which checks the layout and recovers the simulation's parameters
# with the package's own estimators, and by tests/testthat/test-simulate-model.R, which replays
# fixtures/r/simulate_inverse.json.

#' Simulate competing-risks data
#'
#' `simulate_competing_risks()` draws competing-risks data from latent Weibull event times. Each
#' subject gets an independent event time for every cause, from that cause's Weibull distribution,
#' and the shortest one is the event observed. An independent exponential censoring time censors
#' the subject when it comes first.
#'
#' With `n_covariates` above 0, the covariates are standard normal and act on each cause's hazard
#' through proportional hazards: for cause \eqn{k} with shape \eqn{a_k} and scale \eqn{b_k}, a
#' subject with covariates \eqn{x} has the scale \eqn{b_k \exp(-x^\top \beta_k / a_k)}, which
#' multiplies the cause's hazard by \eqn{\exp(x^\top \beta_k)}.
#'
#' The draws come from R's random number generator, so call [set.seed()] first for data that can
#' be repeated.
#'
#' @param n The number of subjects. The default is `500`.
#' @param n_causes The number of competing causes. The default is `2`.
#' @param shapes The Weibull shape of each cause, one per cause. A shape of 1 gives a constant
#'   hazard, above 1 an increasing one, and below 1 a decreasing one. The default cycles through
#'   1, 1.5, and 0.8.
#' @param scales The Weibull scale of each cause, one per cause. The default is 10 for every cause.
#' @param censoring_scale How much censoring there is. The censoring times are exponential with a
#'   mean of `censoring_scale` times the mean event time (the mean over subjects of the shortest
#'   latent time), so larger values censor less. `NULL` or `0` gives no censoring. The default,
#'   `1.5`, censors about 40% of the subjects with the default shapes and scales.
#' @param n_covariates The number of covariates. The default is `0`.
#' @param coef The effects of the covariates, a matrix with one row per covariate and one column
#'   per cause, on the log-hazard scale. By default the effects are drawn uniformly from -0.5 to
#'   0.5.
#' @param states The names of the causes, one per cause. The default is `"cause1"`, `"cause2"`,
#'   and so on.
#'
#' @return A data frame with one row per subject: `time`, `event` (a factor whose first level,
#'   `"censor"`, marks censoring and whose other levels are the `states`), and the covariates `x1`,
#'   `x2`, and so on. `Surv(time, event)` is the competing-risks response. The data frame has
#'   three attributes for checking estimates against the truth: `latent_times`, a matrix of each
#'   subject's event time for every cause (one column per cause), `censoring_time` (`Inf` without
#'   censoring), and `coef`, the effects used (`NULL` without covariates).
#'
#' @examples
#' set.seed(42)
#' sim <- simulate_competing_risks(n = 300)
#' head(sim)
#' aalen_johansen(Surv(time, event) ~ 1, data = sim)
#'
#' # Covariates for a Fine-Gray model
#' sim <- simulate_competing_risks(n = 500, n_covariates = 2, states = c("relapse", "death"))
#' fine_gray(Surv(time, event) ~ x1 + x2, data = sim, cause = "relapse")
#' @export
simulate_competing_risks <- function(n = 500,
                                     n_causes = 2,
                                     shapes = NULL,
                                     scales = NULL,
                                     censoring_scale = 1.5,
                                     n_covariates = 0,
                                     coef = NULL,
                                     states = NULL) {
  check_count(n, "n", min = 1)
  check_count(n_causes, "n_causes", min = 1)
  check_count(n_covariates, "n_covariates", min = 0)
  if (is.null(shapes)) {
    shapes <- rep_len(c(1, 1.5, 0.8), n_causes)
  }
  if (is.null(scales)) {
    scales <- rep(10, n_causes)
  }
  check_per_cause(shapes, "shapes", n_causes)
  check_per_cause(scales, "scales", n_causes)
  if (is.null(states)) {
    states <- paste0("cause", seq_len(n_causes))
  }
  if (!is.character(states) || length(states) != n_causes || anyNA(states)) {
    stop(sprintf("`states` must be %d names, one per cause.", n_causes), call. = FALSE)
  }
  if (anyDuplicated(c("censor", states))) {
    stop("`states` must be distinct names other than \"censor\".", call. = FALSE)
  }
  if (!is.null(censoring_scale)) {
    check_number(censoring_scale, "censoring_scale", min = 0)
  }

  x <- NULL
  if (n_covariates > 0) {
    x <- matrix(stats::rnorm(n * n_covariates), n, n_covariates)
    colnames(x) <- paste0("x", seq_len(n_covariates))
    if (is.null(coef)) {
      coef <- matrix(stats::runif(n_covariates * n_causes, -0.5, 0.5), n_covariates, n_causes)
    } else if (!is.numeric(coef) || anyNA(coef) ||
      !identical(dim(as.matrix(coef)), as.integer(c(n_covariates, n_causes)))) {
      stop(
        sprintf(
          "`coef` must be a %d by %d matrix, one row per covariate and one column per cause.",
          n_covariates, n_causes
        ),
        call. = FALSE
      )
    }
    coef <- matrix(as.numeric(coef), n_covariates, n_causes, dimnames = list(colnames(x), states))
  } else {
    coef <- NULL
  }

  latent <- vapply(seq_len(n_causes), function(k) {
    scale <- rep(scales[k], n)
    if (!is.null(x)) {
      scale <- scale * exp(-linear_predictor(x, coef[, k]) / shapes[k])
    }
    stats::rweibull(n, shape = shapes[k], scale = scale)
  }, numeric(n))
  latent <- matrix(latent, n, n_causes, dimnames = list(NULL, states))
  cause <- max.col(-latent, ties.method = "first")
  event_time <- latent[cbind(seq_len(n), cause)]

  if (!is.null(censoring_scale) && censoring_scale > 0) {
    censoring_time <- stats::rexp(n, rate = 1 / (censoring_scale * mean(event_time)))
    censored <- censoring_time < event_time
  } else {
    censoring_time <- rep(Inf, n)
    censored <- rep(FALSE, n)
  }

  out <- data.frame(
    time = ifelse(censored, censoring_time, event_time),
    event = factor(ifelse(censored, 0L, cause), levels = 0:n_causes, labels = c("censor", states))
  )
  if (!is.null(x)) {
    out <- cbind(out, as.data.frame(x))
  }
  attr(out, "latent_times") <- latent
  attr(out, "censoring_time") <- censoring_time
  attr(out, "coef") <- coef
  out
}

check_count <- function(x, name, min) {
  if (!is.numeric(x) || length(x) != 1L || is.na(x) || x != round(x) || x < min) {
    stop(sprintf("`%s` must be a whole number no less than %d.", name, min), call. = FALSE)
  }
  invisible(x)
}

check_per_cause <- function(x, name, n_causes) {
  if (!is.numeric(x) || length(x) != n_causes || anyNA(x) || any(!is.finite(x)) || any(x <= 0)) {
    stop(sprintf("`%s` must be %d positive numbers, one per cause.", name, n_causes), call. = FALSE)
  }
  invisible(x)
}

#' Simulate survival times from a fitted model
#'
#' `simulate()` draws new survival times from a fitted [aft()], [parametric()],
#' [royston_parmar()], or [cox_ph()] model. Each subject's time comes from its fitted distribution
#' by the inverse transform: a draw \eqn{u} from the uniform distribution on (0, 1) gives the
#' quantile of the subject's distribution at the failure probability \eqn{u}, the time at which its
#' survival curve falls to \eqn{1 - u}. The draws use the estimates as if they were the true
#' values, so the times vary through the draws alone.
#'
#' A [cox_ph()] survival curve is a step function, so its times are the distinct times of the
#' fitted data in the subject's stratum. The baseline hazard isn't estimated past the last time in
#' a stratum, so a draw that the curve never reaches (when it ends above 0) is censored at that
#' last time. A [royston_parmar()] spline is linear in log time beyond its boundary knots, so a
#' draw in either tail extrapolates the curve.
#'
#' @param object A fitted [aft()], [parametric()], [royston_parmar()], or [cox_ph()] model.
#' @param nsim The number of replicates. The default is `1`.
#' @param seed A seed for the random number generator, as for [stats::simulate()]. With a seed, the
#'   draws can be repeated, and the generator's state is put back afterwards. The default, `NULL`,
#'   draws from the generator's current state.
#' @param newdata A data frame of the subjects to simulate, one per row. If missing, the rows the
#'   model was fit on are used (with their strata), so each replicate has the size and covariates
#'   of the training data.
#' @param n For a [parametric()] fit, the number of times in each replicate of each group. The
#'   default, `NULL`, uses the number of observations in each group.
#' @param censor_time A censoring time, as one number for every subject or one per subject in a
#'   replicate. A simulated time beyond it is cut back to it and censored (status 0). The default,
#'   `NULL`, leaves every time observed, apart from the draws beyond the end of a [cox_ph()] curve.
#' @param ... Not used.
#'
#' @return A data frame with one row per subject in each replicate, ordered by replicate: `sim`
#'   (the replicate, from 1), `subject` (the row of `newdata`, from 1), `time`, and `status` (1 for
#'   an event and 0 for a censored time). For a [parametric()] fit, each group's rows start with
#'   `strata` and the grouping variables, and `subject` counts within the group. As for
#'   [stats::simulate()], the `"seed"` attribute holds the seed, or the generator's state before
#'   the draws.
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
#' simulate(fit, nsim = 3, seed = 1, newdata = newdata)
#'
#' # A new study with the same patients, followed for at most two years, fit again
#' sim <- simulate(fit, seed = 2, censor_time = 730)
#' study <- cbind(lung[c("age", "sex")], sim[c("time", "status")])
#' aft(Surv(time, status) ~ age + sex, data = study)
#'
#' # Draws from a Cox model come from its step survival curves
#' cox <- cox_ph(Surv(time, status) ~ age + sex, data = lung)
#' simulate(cox, nsim = 2, seed = 1, newdata = newdata)
#'
#' # Five times from a fitted Weibull distribution, censored at one year
#' weibull <- parametric(Surv(time, status) ~ 1, data = lung)
#' simulate(weibull, seed = 1, n = 5, censor_time = 365)
#' @name simulate_model
NULL

#' @rdname simulate_model
#' @export
simulate.aft <- function(object, nsim = 1, seed = NULL, newdata, censor_time = NULL, ...) {
  x <- if (missing(newdata)) object$x else aft_new_design(object, newdata)
  p <- sim_uniforms(nsim, nrow(x), seed)
  sim_frame(aft_inverse_times(object, x, p[[1L]]), NULL, censor_time, attr(p, "seed"))
}

#' @rdname simulate_model
#' @export
simulate.parametric <- function(object, nsim = 1, seed = NULL, n = NULL, censor_time = NULL,
                                ...) {
  sizes <- vapply(object$fits, function(fit) as.integer(fit$n), integer(1))
  if (!is.null(n)) {
    check_count(n, "n", min = 1)
    sizes[] <- as.integer(n)
  }
  p <- sim_uniforms(nsim, sizes, seed)
  design <- matrix(1, 1L, 1L, dimnames = list(NULL, "(Intercept)"))
  tables <- lapply(seq_along(object$fits), function(g) {
    x <- design[rep(1L, sizes[g]), , drop = FALSE]
    sim_frame(aft_inverse_times(object$fits[[g]], x, p[[g]]), NULL, censor_time, NULL)
  })
  out <- bind_groups(object$groups, tables)
  attr(out, "seed") <- attr(p, "seed")
  out
}

#' @rdname simulate_model
#' @export
simulate.royston_parmar <- function(object, nsim = 1, seed = NULL, newdata, censor_time = NULL,
                                    ...) {
  x <- if (missing(newdata)) object$x else rp_new_design(object, newdata)
  p <- sim_uniforms(nsim, nrow(x), seed)
  sim_frame(rp_inverse_times(object, x, p[[1L]]), NULL, censor_time, attr(p, "seed"))
}

#' @rdname simulate_model
#' @export
simulate.cox_ph <- function(object, nsim = 1, seed = NULL, newdata, censor_time = NULL, ...) {
  if (missing(newdata)) {
    x <- object$setup$x
    offset <- if (is.null(object$offset)) numeric(nrow(x)) else object$offset
    stratum <- object$stratum
  } else {
    if (!is.data.frame(newdata)) {
      stop("`newdata` must be a data frame.", call. = FALSE)
    }
    x <- sweep(cox_new_design(object, newdata), 2L, object$means)
    offset <- cox_new_offset(object, newdata)
    stratum <- cox_new_strata(object, newdata)
  }
  p <- sim_uniforms(nsim, nrow(x), seed)
  drawn <- cox_inverse_times(object, x, offset, stratum, p[[1L]])
  sim_frame(drawn$time, drawn$status, censor_time, attr(p, "seed"))
}

# The failure probabilities of `nsim` replicates of each group's subjects, one matrix per group
# with one row per replicate. The seed is handled as stats::simulate() handles it: a seed is set
# for the draws and the generator's state put back afterwards, and the "seed" attribute records
# the seed or the state the draws started from.
sim_uniforms <- function(nsim, sizes, seed) {
  check_count(nsim, "nsim", min = 1)
  if (!exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) {
    stats::runif(1)
  }
  if (is.null(seed)) {
    state <- get(".Random.seed", envir = .GlobalEnv)
  } else {
    old <- get(".Random.seed", envir = .GlobalEnv)
    on.exit(assign(".Random.seed", old, envir = .GlobalEnv))
    set.seed(seed)
    state <- structure(seed, kind = as.list(RNGkind()))
  }
  draws <- stats::runif(nsim * sum(sizes))
  ends <- cumsum(nsim * sizes)
  out <- lapply(seq_along(sizes), function(g) {
    count <- nsim * sizes[g]
    matrix(draws[seq_len(count) + ends[g] - count], nsim, sizes[g], byrow = TRUE)
  })
  attr(out, "seed") <- state
  out
}

# Simulated times laid out long, one row per subject in each replicate, after censoring. `time`
# and `status` have one row per replicate, and a NULL `status` marks every time as an event.
sim_frame <- function(time, status, censor_time, seed) {
  nsim <- nrow(time)
  n <- ncol(time)
  if (is.null(status)) {
    status <- matrix(1L, nsim, n)
  }
  if (!is.null(censor_time)) {
    if (!is.numeric(censor_time) || !length(censor_time) %in% c(1L, n) || anyNA(censor_time) ||
      any(censor_time <= 0)) {
      stop(
        sprintf("`censor_time` must be one positive number or one per subject (%d).", n),
        call. = FALSE
      )
    }
    limit <- matrix(rep_len(censor_time, n), nsim, n, byrow = TRUE)
    censored <- time > limit
    time[censored] <- limit[censored]
    status[censored] <- 0L
  }
  out <- data.frame(
    sim = rep(seq_len(nsim), each = n),
    subject = rep(seq_len(n), times = nsim),
    time = as.vector(t(time)),
    status = as.integer(t(status))
  )
  attr(out, "seed") <- seed
  out
}

# Survival times at failure probabilities `p` (one row per replicate, one column per row of `x`):
# the threshold plus exp(eta + scale * w_p).
aft_inverse_times <- function(object, x, p) {
  eta <- linear_predictor(x, object$coefficients)
  w <- matrix(aft_fit_family(object)$quantile(as.vector(p)), nrow(p))
  object$threshold + exp(sweep(object$scale * w, 2L, eta, "+"))
}

# Survival times at failure probabilities `p`, where the spline reaches the link's target. The
# spline increases in log time and is linear beyond the boundary knots, so the bracket is widened
# until it holds every root, and the roots are found together by bisection.
rp_inverse_times <- function(object, x, p) {
  k <- object$df + 1L
  gamma <- object$coefficients[seq_len(k)]
  lp <- linear_predictor(x, object$coefficients[-seq_len(k)])
  target <- sweep(matrix(rp_link(object$scale)$target(as.vector(p)), nrow(p)), 2L, lp)
  knots <- object$knots
  above <- function(u) {
    matrix(drop(rp_basis(as.vector(u), knots)$b %*% gamma), nrow(u)) > target
  }
  width <- knots[length(knots)] - knots[1L] + 10
  lo <- matrix(knots[1L] - 5, nrow(p), ncol(p))
  hi <- matrix(knots[length(knots)] + 5, nrow(p), ncol(p))
  bracketed <- FALSE
  for (step in seq_len(60L)) {
    low_high <- above(lo)
    high_low <- !above(hi)
    if (!any(low_high) && !any(high_low)) {
      bracketed <- TRUE
      break
    }
    lo[low_high] <- lo[low_high] - width
    hi[high_low] <- hi[high_low] + width
    width <- 2 * width
  }
  if (!bracketed) {
    stop("The fitted spline doesn't reach every draw, so it can't be inverted.", call. = FALSE)
  }
  for (step in seq_len(200L)) {
    mid <- (lo + hi) / 2
    up <- above(mid)
    hi[up] <- mid[up]
    lo[!up] <- mid[!up]
    if (all(hi - lo <= 1e-13 * pmax(abs(mid), 1))) {
      break
    }
  }
  exp((lo + hi) / 2)
}

# Survival times and statuses at failure probabilities `p`: the first time each subject's curve
# drops to 1 - p or below. A curve that stays above it ends censored at the last time in its
# stratum.
cox_inverse_times <- function(object, x, offset, stratum, p) {
  detail <- cox_detail(object)
  time <- p
  status <- matrix(1L, nrow(p), ncol(p))
  for (i in seq_len(ncol(p))) {
    s <- stratum[i]
    times <- if (is.null(detail[[s]])) numeric(0) else detail[[s]]$times
    curve <- cox_curve(object, detail, s, x[i, ], times, offset = offset[i])
    survival <- exp(-curve$cumhaz)
    at <- findInterval(-(1 - p[, i]), -survival, left.open = TRUE) + 1L
    beyond <- at > length(times)
    time[, i] <- c(times, max(object$setup$stop[object$stratum == s]))[pmin(at, length(times) + 1L)]
    status[beyond, i] <- 0L
  }
  list(time = time, status = status)
}
