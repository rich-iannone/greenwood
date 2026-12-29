#!/usr/bin/env Rscript
# Generate the R-parity fixture for the weighted log-rank tests: Gehan-Breslow, Tarone-Ware,
# Peto-Peto, modified Peto-Peto, and the modestly weighted test of Magirr and Burman.
#
# The Gehan-Breslow, Tarone-Ware, and Peto-Peto weights are computed here from their definitions,
# with the conventions of SAS PROC LIFETEST: at an event time with n at risk and d events in the
# pooled sample, the weights are n, sqrt(n), S~(t) = prod_{t_j <= t} (1 - d_j / (n_j + 1)), and
# S~(t) n / (n + 1). The variance is the hypergeometric one. The modestly weighted statistics come
# from nphRCT's wlrt(), which also gives the Z-scale combination of strata. Its weights are
# 1 / max(S(t-), s*) with the pooled Kaplan-Meier estimate S, and with t* the floor is S(t*-).
# The observed and expected counts of the modestly weighted test are computed here from the same
# weights.
#
# The cases are lung by sex (two groups, with and without strata), veteran by celltype (four
# groups), the trend across lung's ph.ecog grades, and veteran's celltypes pairwise. lung drops
# its one row without ph.ecog throughout. The strata are ecog = pmin(ph.ecog, 2), since wlrt()
# needs at least five subjects in each stratum and one subject has ph.ecog 3.
#
# Run from the repo root:
#   Rscript scripts/generate_weighted_logrank_fixtures.R

suppressPackageStartupMessages({
  library(survival)
  if (!requireNamespace("jsonlite", quietly = TRUE)) {
    stop("jsonlite is required: install.packages('jsonlite')")
  }
  if (!requireNamespace("nphRCT", quietly = TRUE)) {
    stop("nphRCT is required: install.packages('nphRCT')")
  }
})

out_dir <- file.path("fixtures", "r")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

write_json_fixture <- function(obj, name) {
  path <- file.path(out_dir, paste0(name, ".json"))
  jsonlite::write_json(obj, path, auto_unbox = TRUE, digits = NA, pretty = TRUE)
  cat(sprintf("wrote %s\n", path))
}

# The weights at the pooled event times of one stratum.
event_weights <- function(type, et, n, d, s_star = NULL, t_star = NULL) {
  tilde <- cumprod(1 - d / (n + 1))
  km <- cumprod(1 - d / n)
  km_left <- c(1, km[-length(km)])
  switch(type,
    gehan_breslow = n,
    tarone_ware = sqrt(n),
    peto_peto = tilde,
    modified_peto_peto = tilde * n / (n + 1),
    modestly_weighted = {
      floor <- if (!is.null(s_star)) {
        s_star
      } else if (any(et < t_star)) {
        km[max(which(et < t_star))]
      } else {
        1
      }
      1 / pmax(km_left, floor)
    }
  )
}

# Observed and expected weighted counts and the variance matrix of their differences, summed over
# strata.
weighted_sums <- function(time, status, group, stratum, type, ...) {
  levels <- sort(unique(group))
  k <- length(levels)
  obs <- numeric(k)
  exp <- numeric(k)
  var <- matrix(0, k, k)
  for (s in unique(stratum)) {
    rows <- stratum == s
    ts <- time[rows]
    ds <- status[rows]
    gs <- group[rows]
    et <- sort(unique(ts[ds == 1]))
    if (length(et) == 0L) {
      next
    }
    n_g <- sapply(levels, function(g) sapply(et, function(t) sum(ts[gs == g] >= t)))
    d_g <- sapply(levels, function(g) sapply(et, function(t) sum(ts[gs == g] == t & ds[gs == g] == 1)))
    n_g <- matrix(n_g, nrow = length(et))
    d_g <- matrix(d_g, nrow = length(et))
    n <- rowSums(n_g)
    d <- rowSums(d_g)
    w <- event_weights(type, et, n, d, ...)
    obs <- obs + colSums(w * d_g)
    exp <- exp + colSums(w * n_g * d / n)
    base <- ifelse(n > 1, w^2 * d * (n - d) / (n^2 * (n - 1)), 0)
    for (i in seq_len(k)) {
      for (j in seq_len(k)) {
        var[i, j] <- var[i, j] + sum(base * n_g[, i] * ((i == j) * n - n_g[, j]))
      }
    }
  }
  list(levels = levels, obs = obs, exp = exp, var = var)
}

chisq_test <- function(sums) {
  u <- (sums$obs - sums$exp)[-1L]
  v <- sums$var[-1L, -1L, drop = FALSE]
  statistic <- sum(u * solve(v, u))
  df <- length(u)
  list(
    groups = as.character(sums$levels),
    obs = sums$obs,
    exp = sums$exp,
    chisq = statistic,
    df = df,
    p = pchisq(statistic, df, lower.tail = FALSE)
  )
}

TYPES <- c("gehan_breslow", "tarone_ware", "peto_peto", "modified_peto_peto")

# -- lung by sex -----------------------------------------------------------------------------------

lung2 <- lung[!is.na(lung$ph.ecog), ]
lung2$event <- as.integer(lung2$status == 2)
lung2$ecog <- pmin(lung2$ph.ecog, 2)

lung_case <- function(stratum) {
  out <- lapply(TYPES, function(type) {
    chisq_test(weighted_sums(lung2$time, lung2$event, lung2$sex, stratum, type))
  })
  names(out) <- TYPES
  out
}

modestly_weighted <- function(data, formula, stratum, ...) {
  fit <- nphRCT::wlrt(formula, data = data, method = "mw", ...)
  sums <- weighted_sums(data$time, data$event, data$sex, stratum, "modestly_weighted", ...)
  c(chisq_test(sums), list(z = fit$z, nphrct_chisq = fit$z^2))
}

unstratified <- lung_case(rep(1L, nrow(lung2)))
unstratified$modestly_weighted_s_star <- modestly_weighted(
  lung2, Surv(time, event) ~ sex, rep(1L, nrow(lung2)),
  s_star = 0.5
)
unstratified$modestly_weighted_t_star <- modestly_weighted(
  lung2, Surv(time, event) ~ sex, rep(1L, nrow(lung2)),
  t_star = 365
)

stratified <- lung_case(lung2$ecog)
# nphRCT combines strata on the Z scale, so the summed counts come from the definition and the
# statistic from wlrt().
z_combined <- function(...) {
  fit <- nphRCT::wlrt(Surv(time, event) ~ sex + strata(ecog), data = lung2, method = "mw", ...)
  c(
    chisq_test(weighted_sums(lung2$time, lung2$event, lung2$sex, lung2$ecog, "modestly_weighted", ...)),
    list(z_combined = fit$combined$z, z_combined_chisq = fit$combined$z^2)
  )
}
stratified$modestly_weighted_s_star <- z_combined(s_star = 0.5)
stratified$modestly_weighted_t_star <- z_combined(t_star = 365)

# -- veteran by celltype ---------------------------------------------------------------------------

veteran_case <- lapply(TYPES, function(type) {
  chisq_test(weighted_sums(
    veteran$time, veteran$status, as.character(veteran$celltype), rep(1L, nrow(veteran)), type
  ))
})
names(veteran_case) <- TYPES
veteran_case$modestly_weighted_s_star <- chisq_test(weighted_sums(
  veteran$time, veteran$status, as.character(veteran$celltype), rep(1L, nrow(veteran)),
  "modestly_weighted",
  s_star = 0.5
))

# -- the trend across lung's ph.ecog ---------------------------------------------------------------

trend_case <- function(type, ...) {
  sums <- weighted_sums(lung2$time, lung2$event, lung2$ph.ecog, rep(1L, nrow(lung2)), type, ...)
  scores <- seq_along(sums$levels) - 1
  u <- sum(scores * (sums$obs - sums$exp))
  v <- drop(crossprod(scores, sums$var %*% scores))
  list(expected = sums$exp, statistic = u^2 / v, p = pchisq(u^2 / v, 1, lower.tail = FALSE))
}
trend <- list(
  tarone_ware = trend_case("tarone_ware"),
  peto_peto = trend_case("peto_peto"),
  modestly_weighted_s_star = trend_case("modestly_weighted", s_star = 0.5)
)

# -- veteran's celltypes pairwise ------------------------------------------------------------------

cells <- sort(unique(as.character(veteran$celltype)))
pairs <- combn(cells, 2)
pairwise <- lapply(c("gehan_breslow", "modified_peto_peto"), function(type) {
  stat <- apply(pairs, 2, function(pair) {
    keep <- as.character(veteran$celltype) %in% pair
    chisq_test(weighted_sums(
      veteran$time[keep], veteran$status[keep], as.character(veteran$celltype)[keep],
      rep(1L, sum(keep)), type
    ))$chisq
  })
  list(group1 = pairs[1, ], group2 = pairs[2, ], statistic = stat)
})
names(pairwise) <- c("gehan_breslow", "modified_peto_peto")

write_json_fixture(
  list(
    lung_sex = unstratified,
    lung_sex_strata_ecog = stratified,
    veteran_celltype = veteran_case,
    trend_lung_ecog = trend,
    pairwise_veteran = pairwise
  ),
  "weighted_logrank"
)
