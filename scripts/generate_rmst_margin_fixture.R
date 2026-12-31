#!/usr/bin/env Rscript
# Generate the R-parity fixture for the non-inferiority and equivalence tests of rmst_test().
#
# Each group's RMST and its standard error come from survfit()'s restricted mean. The test is
# then built on the test scale (the log scale for the ratio) against the margin's bounds:
# non-inferiority tests theta <= lower, and equivalence keeps the smaller of the two one-sided
# statistics (Schuirmann's TOST).
#
# Run from the repo root:
#   Rscript scripts/generate_rmst_margin_fixture.R

suppressPackageStartupMessages({
  library(survival)
  if (!requireNamespace("jsonlite", quietly = TRUE)) {
    stop("jsonlite is required: install.packages('jsonlite')")
  }
})

out_dir <- file.path("fixtures", "r")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

tau <- 365

rmst_of <- function(d) {
  tab <- summary(survfit(Surv(time, status) ~ 1, data = d), rmean = tau)$table
  c(unname(tab["rmean"]), unname(tab["se(rmean)"]))
}

# The pooled RMSTs and standard errors of two groups over the strata of `strata_var`.
pooled <- function(d, first, second, strata_var) {
  per <- do.call(rbind, lapply(sort(unique(d[[strata_var]])), function(s) {
    ds <- d[d[[strata_var]] == s, ]
    if (!all(c(first, second) %in% ds$sex)) {
      return(NULL)
    }
    c(rmst_of(ds[ds$sex == first, ]), rmst_of(ds[ds$sex == second, ]))
  }))
  w <- 1 / (per[, 2]^2 + per[, 4]^2)
  total <- sum(w)
  c(
    sum(w * per[, 1]) / total, sqrt(sum(w^2 * per[, 2]^2)) / total,
    sum(w * per[, 3]) / total, sqrt(sum(w^2 * per[, 4]^2)) / total
  )
}

margin_case <- function(name, estimand, hypothesis, margin, first = 1, second = 2,
                        strata_var = NULL) {
  d <- lung
  if (is.null(strata_var)) {
    v <- c(rmst_of(d[d$sex == first, ]), rmst_of(d[d$sex == second, ]))
  } else {
    d <- d[!is.na(d[[strata_var]]), ]
    v <- pooled(d, first, second, strata_var)
  }
  r1 <- v[1]
  s1 <- v[2]
  r2 <- v[3]
  s2 <- v[4]
  if (estimand == "ratio") {
    estimate <- r1 / r2
    theta <- log(estimate)
    se <- sqrt((s1 / r1)^2 + (s2 / r2)^2)
    lower <- log(margin)
  } else {
    scale <- if (estimand == "percentage_difference") 100 / r2 else 1
    estimate <- (r1 - r2) * scale
    theta <- estimate
    se <- sqrt(s1^2 + s2^2) * scale
    lower <- -margin
  }
  z_lower <- (theta - lower) / se
  z_upper <- (-lower - theta) / se
  statistic <- if (hypothesis == "equivalence") min(z_lower, z_upper) else z_lower
  list(
    name = name, estimand = estimand, hypothesis = hypothesis, margin = margin,
    first = first, strata = if (is.null(strata_var)) NULL else strata_var,
    estimate = estimate, statistic = statistic,
    p_value = pnorm(statistic, lower.tail = FALSE),
    p_lower = pnorm(z_lower, lower.tail = FALSE),
    p_upper = pnorm(z_upper, lower.tail = FALSE)
  )
}

cases <- list(
  margin_case("difference_noninferiority", "difference", "noninferiority", 60),
  margin_case("difference_equivalence", "difference", "equivalence", 60),
  margin_case("difference_equivalence_wide", "difference", "equivalence", 120),
  margin_case("ratio_noninferiority", "ratio", "noninferiority", 0.75),
  margin_case("ratio_equivalence", "ratio", "equivalence", 0.7),
  margin_case("percentage_noninferiority", "percentage_difference", "noninferiority", 25),
  margin_case("reversed_noninferiority", "difference", "noninferiority", 20, first = 2, second = 1),
  margin_case("stratified_noninferiority", "difference", "noninferiority", 60,
    strata_var = "ph.ecog"
  )
)

path <- file.path(out_dir, "rmst_margin_lung.json")
jsonlite::write_json(
  list(tau = tau, cases = cases), path,
  auto_unbox = TRUE, digits = NA, pretty = TRUE, null = "null"
)
cat(sprintf("wrote %s\n", path))
