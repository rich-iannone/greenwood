#!/usr/bin/env Rscript
# Regenerate the R-parity numeric fixtures for Greenwood.
#
# Correctness against R's `survival` is the credibility currency for Greenwood, so the
# risk-set/event-table kernel is validated against `survfit`'s tabulation. Run from the
# repo root:  Rscript scripts/regenerate_r_fixtures.R
#
# Writes JSON into fixtures/r/. The Python harness (python/tests/_r_parity.py) loads these
# and asserts to tolerance. Besides survival, the script needs jsonlite and numDeriv, and
# riskRegression for the adjusted survival curves.

suppressPackageStartupMessages({
  library(survival)
  if (!requireNamespace("jsonlite", quietly = TRUE)) {
    stop("jsonlite is required: install.packages('jsonlite')")
  }
  if (!requireNamespace("numDeriv", quietly = TRUE)) {
    stop("numDeriv is required: install.packages('numDeriv')")
  }
})

out_dir <- file.path("fixtures", "r")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

write_json_fixture <- function(obj, name) {
  path <- file.path(out_dir, paste0(name, ".json"))
  jsonlite::write_json(obj, path, auto_unbox = TRUE, digits = 12, pretty = TRUE)
  cat(sprintf("wrote %s\n", path))
}

# One survfit object -> a list of {time, n_risk, n_event, n_censor}, split by strata.
tabulate_survfit <- function(sf) {
  block <- function(t, r, e, c) {
    list(time = t, n_risk = r, n_event = e, n_censor = c)
  }
  if (is.null(sf$strata)) {
    return(list(overall = block(sf$time, sf$n.risk, sf$n.event, sf$n.censor)))
  }
  out <- list()
  ends <- cumsum(sf$strata)
  starts <- c(1L, head(ends, -1L) + 1L)
  nms <- names(sf$strata)
  for (i in seq_along(sf$strata)) {
    ix <- starts[i]:ends[i]
    # Strata names look like "sex=1"; key by the level value after "=".
    key <- sub("^[^=]*=", "", nms[i])
    out[[key]] <- block(sf$time[ix], sf$n.risk[ix], sf$n.event[ix], sf$n.censor[ix])
  }
  out
}

data(cancer, package = "survival") # lung: status 1 = censored, 2 = dead

write_json_fixture(
  tabulate_survfit(survfit(Surv(time, status) ~ 1, data = lung)),
  "lung_km_overall"
)
write_json_fixture(
  tabulate_survfit(survfit(Surv(time, status) ~ sex, data = lung)),
  "lung_km_by_sex"
)

# veteran comes with data(cancer) above.
write_json_fixture(
  tabulate_survfit(survfit(Surv(time, status) ~ 1, data = veteran)),
  "veteran_km_overall"
)

# -- Turnbull NPMLE reduces to Kaplan-Meier when there is no genuine interval ambiguity ---
#
# survival::survfit dispatches Surv(time1, time2, type = "interval2") responses to its own
# internal Turnbull EM (survival:::survfitTurnbull). With only exact events and right-censoring
# (time2 = NA for censored, time2 = time1 for events), this must reduce exactly to ordinary KM,
# which is the one regime where Greenwood's Turnbull and R's independent implementation are
# both computing the same, uniquely-identified NPMLE and so must agree to numerical precision.
veteran_time2 <- ifelse(veteran$status == 1, veteran$time, NA)
sf_turnbull <- survfit(Surv(veteran$time, veteran_time2, type = "interval2") ~ 1)
write_json_fixture(
  list(time = sf_turnbull$time, surv = sf_turnbull$surv),
  "turnbull_veteran_km_equivalence"
)

# Left truncation / counting-process case, to validate the entry-aware risk set.
trunc <- data.frame(
  start = c(0, 2, 1, 3, 0, 4, 1, 2),
  stop  = c(5, 6, 4, 8, 7, 9, 6, 5),
  event = c(1, 0, 1, 1, 0, 1, 1, 0)
)
write_json_fixture(
  c(
    tabulate_survfit(survfit(Surv(start, stop, event) ~ 1, data = trunc)),
    list(data = as.list(trunc))
  ),
  "counting_truncation"
)

# -- Kaplan-Meier survival + Greenwood CIs, and Nelson-Aalen cumulative hazard ------

# Compute the KM/NA reference for one subset (a data.frame with `time`, `status`).
# `surv`/`se` are conf.type-independent; lower/upper are exported per conf.type.
km_one <- function(d) {
  fp <- survfit(Surv(time, status) ~ 1, data = d, conf.type = "plain")
  fl <- survfit(Surv(time, status) ~ 1, data = d, conf.type = "log")
  fll <- survfit(Surv(time, status) ~ 1, data = d, conf.type = "log-log")
  # survfit stores std.err on the log scale: se(log S) = se(S) / S, so se(S) = std.err * S.
  se_surv <- fl$std.err * fl$surv
  varh <- cumsum(fl$n.event / fl$n.risk^2) # Aalen variance of the Nelson-Aalen cumhaz
  q <- quantile(fl, probs = 0.5, conf.int = TRUE)
  list(
    time = fl$time, surv = fl$surv, se = se_surv,
    lower_plain = fp$lower, upper_plain = fp$upper,
    lower_log = fl$lower, upper_log = fl$upper,
    lower_loglog = fll$lower, upper_loglog = fll$upper,
    cumhaz = fl$cumhaz, cumhaz_var = varh,
    median = unname(q$quantile), median_lower = unname(q$lower),
    median_upper = unname(q$upper)
  )
}

write_json_fixture(list(overall = km_one(lung)), "km_lung_overall")

lung_by_sex <- list()
for (s in sort(unique(lung$sex))) {
  lung_by_sex[[as.character(s)]] <- km_one(lung[lung$sex == s, ])
}
write_json_fixture(lung_by_sex, "km_lung_by_sex")

write_json_fixture(list(overall = km_one(veteran)), "km_veteran_overall")

# Quantiles of small curves with heavy ties, which often sit exactly on 1 - p. quantile.survfit()
# then gives the midpoint of the flat stretch (running to the last time when the curve ends on
# 1 - p), and p = 0 gives the start time. The fixed cases cover each rule, and the random ones
# cycle through the three conf.types.
km_quantile_ties_fixture <- function() {
  probs <- c(0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.75, 0.8, 0.9, 1)
  one <- function(time, status, weights = rep(1, length(time)), conf_type = "log") {
    fit <- survfit(Surv(time, status) ~ 1, weights = weights, conf.type = conf_type)
    q <- quantile(fit, probs = probs, conf.int = TRUE)
    list(
      time = time, status = status, weights = weights, conf_type = conf_type,
      quantile = unname(q$quantile), lower = unname(q$lower), upper = unname(q$upper)
    )
  }
  fixed <- list(
    four_deaths = one(1:4, rep(1, 4)),
    ends_on_half = one(1:4, c(1, 1, 0, 0)),
    weighted = one(1:5, rep(1, 5), weights = c(1, 1, 2, 2, 2)),
    censored_inside = one(c(1, 2, 2, 3, 4, 5), c(1, 1, 0, 0, 1, 1))
  )
  set.seed(31)
  conf_types <- c("log", "plain", "log-log")
  random <- lapply(seq_len(30), function(i) {
    n <- sample(4:14, 1)
    one(sample(1:8, n, replace = TRUE), rbinom(n, 1, 0.7), conf_type = conf_types[(i - 1) %% 3 + 1])
  })
  list(probs = probs, cases = c(fixed, stats::setNames(random, paste0("random_", seq_along(random)))))
}
write_json_fixture(km_quantile_ties_fixture(), "km_quantile_ties")

# -- Kaplan-Meier with robust (sandwich / IJ) variance -----------------------------

km_robust_one <- function(d, wt = NULL) {
  if (is.null(wt)) {
    fp <- survfit(Surv(time, status) ~ 1, data = d, robust = TRUE, conf.type = "plain")
    fl <- survfit(Surv(time, status) ~ 1, data = d, robust = TRUE, conf.type = "log")
    fll <- survfit(Surv(time, status) ~ 1, data = d, robust = TRUE, conf.type = "log-log")
  } else {
    fp <- survfit(Surv(time, status) ~ 1, data = d, weights = wt, robust = TRUE, conf.type = "plain")
    fl <- survfit(Surv(time, status) ~ 1, data = d, weights = wt, robust = TRUE, conf.type = "log")
    fll <- survfit(Surv(time, status) ~ 1, data = d, weights = wt, robust = TRUE, conf.type = "log-log")
  }
  # robust survfit uses logse=FALSE: std.err is SE(S), not SE(log S)
  se_surv <- fl$std.err
  list(
    time = fl$time, surv = fl$surv, se = se_surv,
    lower_plain = fp$lower, upper_plain = fp$upper,
    lower_log = fl$lower, upper_log = fl$upper,
    lower_loglog = fll$lower, upper_loglog = fll$upper
  )
}

# Unweighted robust (IJ variance matches Greenwood for unit weights)
write_json_fixture(
  list(overall = km_robust_one(lung)),
  "km_robust_lung_overall"
)

# Weighted robust: use inverse-probability-style weights (sex-based, for illustration)
set.seed(23)
lung_wt <- runif(nrow(lung), 0.5, 2.0)
write_json_fixture(
  list(overall = km_robust_one(lung, wt = lung_wt), weights = lung_wt),
  "km_robust_lung_weighted"
)

# Stratified robust
km_robust_by_sex <- list()
for (s in sort(unique(lung$sex))) {
  km_robust_by_sex[[as.character(s)]] <- km_robust_one(lung[lung$sex == s, ])
}
write_json_fixture(km_robust_by_sex, "km_robust_lung_by_sex")

# -- Kaplan-Meier with clustered robust variance -------------------------------------

km_cluster_one <- function(d, cluster_var) {
  fp <- survfit(Surv(time, status) ~ 1, data = d, cluster = cluster_var, conf.type = "plain")
  fl <- survfit(Surv(time, status) ~ 1, data = d, cluster = cluster_var, conf.type = "log")
  fll <- survfit(Surv(time, status) ~ 1, data = d, cluster = cluster_var, conf.type = "log-log")
  se_surv <- fl$std.err
  list(
    time = fl$time, surv = fl$surv, se = se_surv,
    lower_plain = fp$lower, upper_plain = fp$upper,
    lower_log = fl$lower, upper_log = fl$upper,
    lower_loglog = fll$lower, upper_loglog = fll$upper
  )
}

# Cluster by institution (drop 1 row with NA inst)
lung_noinst_na <- lung[!is.na(lung$inst), ]
write_json_fixture(
  list(overall = km_cluster_one(lung_noinst_na, lung_noinst_na$inst)),
  "km_cluster_lung_inst"
)

# -- Restricted mean survival time (RMST) up to tau ---------------------------------

rmst_one <- function(d, tau) {
  tab <- summary(survfit(Surv(time, status) ~ 1, data = d), rmean = tau)$table
  list(tau = tau, rmst = unname(tab["rmean"]), se = unname(tab["se(rmean)"]))
}

write_json_fixture(
  list(lung = rmst_one(lung, 365), veteran = rmst_one(veteran, 180)),
  "rmst"
)

# -- Two-group RMST comparison (lung, sex groups at tau=365) ------------------------

rmst_twogroup_lung <- function() {
  sf1 <- summary(survfit(Surv(time, status) ~ 1, data = lung[lung$sex == 1, ]), rmean = 365)$table
  sf2 <- summary(survfit(Surv(time, status) ~ 1, data = lung[lung$sex == 2, ]), rmean = 365)$table
  rmst1 <- unname(sf1["rmean"])
  se1 <- unname(sf1["se(rmean)"])
  rmst2 <- unname(sf2["rmean"])
  se2 <- unname(sf2["se(rmean)"])

  # Stratified by ph.ecog: inverse-variance pooling of per-stratum differences.
  l_clean <- lung[!is.na(lung$ph.ecog), ]
  strata_levels <- sort(unique(l_clean$ph.ecog))
  d_vals <- numeric(0)
  var_vals <- numeric(0)
  for (s in strata_levels) {
    ls <- l_clean[l_clean$ph.ecog == s, ]
    if (length(unique(ls$sex)) < 2) next
    s1 <- summary(survfit(Surv(time, status) ~ 1, data = ls[ls$sex == 1, ]), rmean = 365)$table
    s2 <- summary(survfit(Surv(time, status) ~ 1, data = ls[ls$sex == 2, ]), rmean = 365)$table
    d_vals <- c(d_vals, s1["rmean"] - s2["rmean"])
    var_vals <- c(var_vals, s1["se(rmean)"]^2 + s2["se(rmean)"]^2)
  }
  w <- 1 / var_vals
  W <- sum(w)

  list(
    tau = 365, group1 = 1, group2 = 2,
    rmst1 = rmst1, se1 = se1, rmst2 = rmst2, se2 = se2,
    difference = rmst1 - rmst2,
    se_difference = sqrt(se1^2 + se2^2),
    stratified = list(
      strata_var  = "ph.ecog",
      difference  = sum(w * d_vals) / W,
      se          = sqrt(1 / W),
      statistic   = (sum(w * d_vals) / W) / sqrt(1 / W),
      p_value     = 2 * (1 - pnorm(abs((sum(w * d_vals) / W) / sqrt(1 / W))))
    )
  )
}

write_json_fixture(rmst_twogroup_lung(), "rmst_twogroup_lung")

# -- Log-rank and G-rho (Fleming-Harrington) tests via survdiff ---------------------

sd_fixture <- function(sd) {
  labels <- sub("^[^=]*=", "", names(sd$n))
  df <- length(sd$n) - 1
  list(
    groups = labels,
    n = as.numeric(sd$n),
    obs = as.numeric(sd$obs),
    exp = as.numeric(sd$exp),
    chisq = as.numeric(sd$chisq),
    df = df,
    p = pchisq(as.numeric(sd$chisq), df, lower.tail = FALSE)
  )
}

write_json_fixture(
  sd_fixture(survdiff(Surv(time, status) ~ sex, data = lung, rho = 0)),
  "logrank_lung_sex"
)
write_json_fixture(
  sd_fixture(survdiff(Surv(time, status) ~ sex, data = lung, rho = 1)),
  "grho_lung_sex_rho1"
)
write_json_fixture(
  sd_fixture(survdiff(Surv(time, status) ~ celltype, data = veteran, rho = 0)),
  "logrank_veteran_celltype"
)

# Stratified log-rank: compare sex within levels of ph.ecog (survdiff with strata()).
logrank_stratified_fixture <- function() {
  l <- lung[!is.na(lung$ph.ecog), ]
  sd <- survdiff(Surv(time, status) ~ sex + strata(ph.ecog), data = l)
  df <- length(sd$n) - 1
  list(
    chisq = as.numeric(sd$chisq), df = df,
    p = pchisq(as.numeric(sd$chisq), df, lower.tail = FALSE)
  )
}
write_json_fixture(logrank_stratified_fixture(), "logrank_stratified_lung_sex_ecog")

# Pairwise log-rank across the four veteran cell types, Holm-adjusted (as pairwise_survdiff).
pairwise_logrank_fixture <- function() {
  v <- veteran
  g <- as.character(v$celltype)
  levels_sorted <- sort(unique(g))
  pairs <- combn(levels_sorted, 2)
  raw <- numeric(ncol(pairs))
  for (k in seq_len(ncol(pairs))) {
    mask <- g %in% pairs[, k]
    sdi <- survdiff(Surv(time, status) ~ celltype, data = v[mask, ])
    raw[k] <- pchisq(as.numeric(sdi$chisq), 1, lower.tail = FALSE)
  }
  list(
    group1 = pairs[1, ], group2 = pairs[2, ], p_value = raw,
    holm = p.adjust(raw, "holm"), bh = p.adjust(raw, "BH"),
    bonferroni = p.adjust(raw, "bonferroni")
  )
}
write_json_fixture(pairwise_logrank_fixture(), "pairwise_logrank_veteran")

# Log-rank test for trend across the ECOG grades of lung: U = s'(O - E), V = s' V s, with the
# full survdiff variance matrix V. Default scores (0, 1, 2, 3), quadratic scores, Peto-Peto
# weights (rho = 1), and stratified by sex. Without tied times this is coxph()'s score test for
# the score as a numeric covariate.
trend_fixture <- function() {
  l <- lung[!is.na(lung$ph.ecog), ]
  trend <- function(sd, scores) {
    # With strata(), survdiff gives the observed and expected counts per stratum.
    o <- if (is.matrix(sd$obs)) rowSums(sd$obs) else sd$obs
    e <- if (is.matrix(sd$exp)) rowSums(sd$exp) else sd$exp
    u <- sum(scores * (o - e))
    v <- drop(crossprod(scores, sd$var %*% scores))
    stat <- u^2 / v
    list(
      scores = scores, observed = as.numeric(o), expected = as.numeric(e),
      u = u, v = v, statistic = stat, p = pchisq(stat, 1, lower.tail = FALSE)
    )
  }
  linear <- c(0, 1, 2, 3)
  list(
    groups = sub("^[^=]*=", "", names(survdiff(Surv(time, status) ~ ph.ecog, data = l)$n)),
    linear = trend(survdiff(Surv(time, status) ~ ph.ecog, data = l), linear),
    quadratic = trend(survdiff(Surv(time, status) ~ ph.ecog, data = l), linear^2),
    peto = trend(survdiff(Surv(time, status) ~ ph.ecog, data = l, rho = 1), linear),
    stratified = trend(survdiff(Surv(time, status) ~ ph.ecog + strata(sex), data = l), linear)
  )
}
write_json_fixture(trend_fixture(), "trend_lung_ecog")

# -- MaxCombo test: Z-statistics and correlation under multiple FH weights ----------
#
# Computes the Z-statistics and correlation matrix for the MaxCombo test using the
# same Fleming-Harrington weighted log-rank formula as Greenwood's _tests.py.

maxcombo_fixture <- function() {
  lung2 <- lung[complete.cases(lung[, c("time", "status", "sex")]), ]
  time_ <- lung2$time
  status <- as.integer(lung2$status == 2)
  grp <- lung2$sex

  event_times <- sort(unique(time_[status == 1]))
  nt <- length(event_times)

  n_risk_1 <- n_risk_2 <- n_event_1 <- n_event_2 <- numeric(nt)
  for (i in seq_along(event_times)) {
    t <- event_times[i]
    n_risk_1[i] <- sum(time_[grp == 1] >= t)
    n_risk_2[i] <- sum(time_[grp == 2] >= t)
    n_event_1[i] <- sum(time_[grp == 1] == t & status[grp == 1] == 1)
    n_event_2[i] <- sum(time_[grp == 2] == t & status[grp == 2] == 1)
  }
  n_risk <- n_risk_1 + n_risk_2
  n_event <- n_event_1 + n_event_2

  surv_pool <- cumprod(ifelse(n_risk > 0, 1 - n_event / n_risk, 1))
  surv_left <- c(1, surv_pool[-nt])

  wt_list <- list(c(0, 0), c(1, 0), c(0, 1), c(1, 1))
  nw <- length(wt_list)
  fh_w <- matrix(0, nrow = nw, ncol = nt)
  for (wi in seq_len(nw)) {
    fh_w[wi, ] <- surv_left^wt_list[[wi]][1] * (1 - surv_left)^wt_list[[wi]][2]
  }

  expected_rate <- ifelse(n_risk > 0, n_event / n_risk, 0)
  base_var <- ifelse(n_risk > 1,
    n_event * (n_risk - n_event) / (n_risk^2 * (n_risk - 1)), 0
  )
  gvf <- n_risk_1 * (n_risk - n_risk_1)

  u_vec <- numeric(nw)
  sigma <- matrix(0, nrow = nw, ncol = nw)
  for (wi in seq_len(nw)) {
    u_vec[wi] <- sum(fh_w[wi, ] * (n_event_1 - n_risk_1 * expected_rate))
    for (wj in wi:nw) {
      cv <- sum(fh_w[wi, ] * fh_w[wj, ] * base_var * gvf)
      sigma[wi, wj] <- cv
      sigma[wj, wi] <- cv
    }
  }
  sd_vec <- sqrt(diag(sigma))
  z_vec <- u_vec / sd_vec
  corr <- sigma / outer(sd_vec, sd_vec)

  list(
    z_statistics = list(
      "0_0" = z_vec[1], "1_0" = z_vec[2],
      "0_1" = z_vec[3], "1_1" = z_vec[4]
    ),
    correlation = corr,
    statistic = max(abs(z_vec))
  )
}
write_json_fixture(maxcombo_fixture(), "maxcombo_lung_sex")

# -- Numbers at risk at fixed times (for risk tables) -------------------------------

risk_table_fixture <- function(fit, times) {
  s <- summary(fit, times = times, extend = TRUE)
  out <- list(times = times)
  strata <- if (is.null(s$strata)) rep("overall", length(s$time)) else as.character(s$strata)
  by_stratum <- list()
  for (lev in unique(strata)) {
    key <- sub("^[^=]*=", "", lev)
    by_stratum[[key]] <- as.numeric(s$n.risk[strata == lev])
  }
  c(out, list(n_risk = by_stratum))
}

write_json_fixture(
  risk_table_fixture(
    survfit(Surv(time, status) ~ sex, data = lung), c(0, 250, 500, 750, 1000)
  ),
  "risk_table_lung_sex"
)

# -- Cox proportional hazards via coxph ---------------------------------------------

coxph_fixture <- function(formula, data, ties) {
  cm <- coxph(formula, data = data, ties = ties)
  s <- summary(cm)
  co <- s$coefficients
  ci <- s$conf.int
  list(
    terms = rownames(co),
    coef = unname(co[, "coef"]),
    se = unname(co[, "se(coef)"]),
    z = unname(co[, "z"]),
    p = unname(co[, "Pr(>|z|)"]),
    exp_coef = unname(co[, "exp(coef)"]),
    conf_low = unname(ci[, "lower .95"]),
    conf_high = unname(ci[, "upper .95"]),
    loglik_null = cm$loglik[1],
    loglik = cm$loglik[2],
    n = cm$n,
    nevent = cm$nevent,
    lr = list(stat = unname(s$logtest["test"]), df = unname(s$logtest["df"]), p = unname(s$logtest["pvalue"])),
    wald = list(stat = unname(s$waldtest["test"]), df = unname(s$waldtest["df"]), p = unname(s$waldtest["pvalue"])),
    score = list(stat = unname(s$sctest["test"]), df = unname(s$sctest["df"]), p = unname(s$sctest["pvalue"]))
  )
}

write_json_fixture(coxph_fixture(Surv(time, status) ~ age + sex, lung, "efron"), "cox_lung_age_sex_efron")
write_json_fixture(coxph_fixture(Surv(time, status) ~ age + sex, lung, "breslow"), "cox_lung_age_sex_breslow")
write_json_fixture(coxph_fixture(Surv(time, status) ~ age + sex + ph.ecog, lung, "efron"), "cox_lung_three_efron")

# -- Cox diagnostics, baseline hazard, and prediction -------------------------------

cox_diag_fixture <- function(ties) {
  cm <- coxph(Surv(time, status) ~ age + sex, data = lung, ties = ties)
  bh <- basehaz(cm, centered = FALSE)
  sch <- residuals(cm, "schoenfeld")
  zph_table <- function(tr) {
    z <- cox.zph(cm, transform = tr, global = TRUE)
    list(
      age = list(chisq = z$table["age", "chisq"], df = z$table["age", "df"], p = z$table["age", "p"]),
      sex = list(chisq = z$table["sex", "chisq"], df = z$table["sex", "df"], p = z$table["sex", "p"]),
      global = list(chisq = z$table["GLOBAL", "chisq"], df = z$table["GLOBAL", "df"], p = z$table["GLOBAL", "p"])
    )
  }
  newdata <- data.frame(age = c(50, 70), sex = c(1, 2))
  times <- c(100, 300, 500)
  sf <- summary(survfit(cm, newdata = newdata), times = times)
  conc <- summary(cm)$concordance

  list(
    ties = ties,
    basehaz_time = bh$time,
    basehaz_cumhaz = bh$hazard,
    martingale = unname(residuals(cm, "martingale")),
    schoenfeld = list(age = unname(sch[, 1]), sex = unname(sch[, 2])),
    lp = unname(predict(cm, type = "lp")),
    concordance = unname(conc["C"]),
    concordance_se = unname(conc["se(C)"]),
    zph_identity = zph_table("identity"),
    zph_log = zph_table("log"),
    zph_km = zph_table("km"),
    zph_rank = zph_table("rank"),
    surv_times = times,
    surv_newdata_age = newdata$age,
    surv_newdata_sex = newdata$sex,
    surv = list(subj1 = sf$surv[, 1], subj2 = sf$surv[, 2])
  )
}

write_json_fixture(cox_diag_fixture("breslow"), "cox_diag_breslow")
write_json_fixture(cox_diag_fixture("efron"), "cox_diag_efron")

# An offset() term and the exact partial likelihood. The offset model is fit to the 181 lung rows
# with meal.cal, and predicts for the first five rows of lung (the third has no meal.cal) and two
# new subjects. The exact fits use lung's days, its follow-up in weeks (up to 8 deaths a week),
# weeks within ph.ecog strata, and the days split at day 200 into (start, stop] rows. survfit()'s
# std.err is the survival's, the curve times the cumulative hazard's.
# The counting-process exact fit comes back without its class, so the pieces are read directly.
cox_offset_exact_fixture <- function() {
  fit_summary <- function(cm) {
    list(
      coef = unname(cm$coefficients),
      se = unname(sqrt(diag(cm$var))),
      loglik_null = cm$loglik[1],
      loglik = cm$loglik[2],
      score = unname(cm$score),
      wald = unname(cm$wald.test)
    )
  }
  curves <- function(cm, newdata, times) {
    sf <- summary(survfit(cm, newdata = newdata), times = times)
    list(
      times = times,
      surv = lapply(seq_len(nrow(newdata)), function(i) unname(as.matrix(sf$surv)[, i])),
      std_err = lapply(seq_len(nrow(newdata)), function(i) unname(as.matrix(sf$std.err)[, i]))
    )
  }
  zph <- function(cm, transform) {
    z <- cox.zph(cm, transform = transform, global = TRUE)
    list(chisq = unname(z$table[, "chisq"]), p = unname(z$table[, "p"]))
  }

  offset_fit <- coxph(Surv(time, status) ~ age + offset(log(meal.cal)), data = lung)
  new_subjects <- data.frame(age = c(60, 70), meal.cal = c(1000, 500))
  conc <- summary(offset_fit)$concordance
  offset_part <- c(
    fit_summary(offset_fit),
    list(
      means = unname(offset_fit$means),
      lp = unname(predict(offset_fit, type = "lp")),
      martingale = unname(residuals(offset_fit, "martingale")),
      concordance = unname(conc["C"]),
      concordance_se = unname(conc["se(C)"]),
      newdata_lp = unname(predict(offset_fit, newdata = lung[1:5, ], type = "lp")),
      newdata_risk = unname(predict(offset_fit, newdata = lung[1:5, ], type = "risk")),
      curves = curves(offset_fit, new_subjects, c(100, 300, 500))
    )
  )
  strata_fit <- coxph(
    Surv(time, status) ~ age + sex + offset(log(meal.cal)) + strata(inst), data = lung,
    ties = "breslow"
  )

  weeks <- lung
  weeks$week <- ceiling(weeks$time / 7)
  exact_fit <- coxph(Surv(time, status) ~ age + sex, data = lung, ties = "exact")
  bh <- basehaz(exact_fit, centered = FALSE)
  conc <- summary(exact_fit)$concordance
  exact <- c(
    fit_summary(exact_fit),
    list(
      basehaz_time = bh$time,
      basehaz_cumhaz = bh$hazard,
      martingale = unname(residuals(exact_fit, "martingale")),
      deviance = unname(residuals(exact_fit, "deviance")),
      concordance = unname(conc["C"]),
      concordance_se = unname(conc["se(C)"]),
      zph_km = zph(exact_fit, "km"),
      zph_identity = zph(exact_fit, "identity"),
      curves = curves(exact_fit, data.frame(age = c(50, 70), sex = c(1, 2)), c(100, 300, 500))
    )
  )
  week_fit <- coxph(Surv(week, status) ~ age + sex, data = weeks, ties = "exact")
  week_strata_fit <- coxph(
    Surv(week, status) ~ age + sex + strata(ph.ecog), data = weeks, ties = "exact"
  )
  split <- survSplit(Surv(time, status) ~ ., data = lung, cut = 200, episode = "episode")
  counting_fit <- coxph(Surv(tstart, time, status) ~ age + sex, data = split, ties = "exact")

  list(
    offset = offset_part,
    offset_strata = fit_summary(strata_fit),
    exact = exact,
    exact_weeks = c(
      fit_summary(week_fit),
      list(curves = curves(week_fit, data.frame(age = 60, sex = 1), c(20, 40, 60)))
    ),
    exact_weeks_strata = fit_summary(week_strata_fit),
    exact_counting = fit_summary(counting_fit)
  )
}

write_json_fixture(cox_offset_exact_fixture(), "cox_offset_exact")

# The proportional-hazards test within windows of follow-up (cox_zph(breaks=)). cox.zph() has no
# windows, so this applies its score test to coxph.detail()'s contributions at the event times in
# each window, with time centred over the window's deaths. Over all of follow-up it's cox.zph()'s
# identity-transform test.
cox_zph_windowed_fixture <- function(breaks) {
  cm <- coxph(Surv(time, status) ~ age + sex, data = lung)
  detail <- coxph.detail(cm)
  g <- detail$time
  test <- function(keep) {
    gc <- g[keep] - stats::weighted.mean(g[keep], detail$nevent[keep])
    u <- colSums(gc * detail$score[keep, , drop = FALSE])
    v <- detail$imat[, , keep, drop = FALSE]
    a <- apply(sweep(v, 3, gc^2, `*`), 1:2, sum)
    c <- apply(sweep(v, 3, gc, `*`), 1:2, sum)
    b <- apply(v, 1:2, sum)
    var <- a - c %*% solve(b, c)
    chisq <- u^2 / diag(var)
    global <- drop(u %*% solve(var, u))
    list(
      per_term = stats::setNames(lapply(seq_along(u), function(j) {
        list(chisq = chisq[[j]], df = 1L, p_value = pchisq(chisq[[j]], 1, lower.tail = FALSE))
      }), names(u)),
      global_test = list(
        chisq = global, df = length(u), p_value = pchisq(global, length(u), lower.tail = FALSE)
      )
    )
  }
  edges <- c(-Inf, sort(unique(breaks)), Inf)
  windows <- list()
  for (i in seq_len(length(edges) - 1)) {
    keep <- g > edges[i] & g <= edges[i + 1]
    n_events <- sum(detail$nevent[keep])
    if (n_events < 2) next
    windows[[length(windows) + 1]] <- c(
      list(interval = list(max(edges[i], 0), edges[i + 1]), n_events = n_events),
      test(keep)
    )
  }
  list(transform = "identity", breaks = breaks, windows = windows)
}
write_json_fixture(cox_zph_windowed_fixture(c(180, 365)), "cox_zph_windowed")

# Predicted survival curves with confidence bands (survfit.coxph, conf.type="log").
cox_survci_fixture <- function() {
  cm <- coxph(Surv(time, status) ~ age + sex, data = lung, ties = "breslow")
  nd <- data.frame(age = c(50, 70), sex = c(1, 2))
  sf <- survfit(cm, newdata = nd)
  times <- c(180, 365, 540)
  i <- findInterval(times, sf$time)
  list(
    newdata_age = nd$age,
    newdata_sex = nd$sex,
    times = times,
    surv = list(subj1 = sf$surv[i, 1], subj2 = sf$surv[i, 2]),
    lower = list(subj1 = sf$lower[i, 1], subj2 = sf$lower[i, 2]),
    upper = list(subj1 = sf$upper[i, 1], subj2 = sf$upper[i, 2]),
    se_chaz = list(subj1 = sf$std.chaz[i, 1], subj2 = sf$std.chaz[i, 2])
  )
}
write_json_fixture(cox_survci_fixture(), "cox_survci_breslow")

# Baseline hazard CIs from survfit.coxph at covariates 0 (the uncentered baseline, as
# CoxPH.baseline_hazard() reports it), with log-log and plain survival limits.
cox_basehaz_ci_fixture <- function() {
  cm <- coxph(Surv(time, status) ~ age + sex, data = lung, ties = "breslow")
  at_zero <- data.frame(age = 0, sex = 0)
  sf <- survfit(cm, newdata = at_zero, conf.type = "log-log")
  sf_plain <- survfit(cm, newdata = at_zero, conf.type = "plain")
  times <- c(100, 200, 365, 500, 800)
  i <- findInterval(times, sf$time)
  list(
    times = times,
    cumhaz = sf$cumhaz[i],
    survival = sf$surv[i],
    se_cumhaz = sf$std.chaz[i],
    lower_loglog = sf$lower[i],
    upper_loglog = sf$upper[i],
    conf_type = sf$conf.type,
    lower_plain = sf_plain$lower[i],
    upper_plain = sf_plain$upper[i]
  )
}
write_json_fixture(cox_basehaz_ci_fixture(), "cox_basehaz_ci")

# Standard errors of the linear predictor and the risk score (predict.coxph with se.fit = TRUE),
# centered at the means of the fitted data. The cluster fit uses its robust variance, and the
# stratified fit is centered at the overall means (reference = "sample"), as CoxPH.predict() is.
cox_predict_se_fixture <- function() {
  nd <- data.frame(age = c(50, 70, 60), sex = c(1, 2, 1))
  lung_inst <- lung[!is.na(lung$inst), ]
  fits <- list(
    efron = coxph(Surv(time, status) ~ age + sex, data = lung),
    breslow = coxph(Surv(time, status) ~ age + sex, data = lung, ties = "breslow"),
    cluster = coxph(Surv(time, status) ~ age + sex + cluster(inst), data = lung_inst),
    strata = coxph(Surv(time, status) ~ age + strata(sex), data = lung)
  )
  one <- function(cm) {
    lp <- predict(cm, newdata = nd, type = "lp", se.fit = TRUE, reference = "sample")
    risk <- predict(cm, newdata = nd, type = "risk", se.fit = TRUE, reference = "sample")
    list(
      lp = unname(lp$fit),
      lp_se = unname(lp$se.fit),
      risk = unname(risk$fit),
      risk_se = unname(risk$se.fit)
    )
  }
  c(list(newdata_age = nd$age, newdata_sex = nd$sex), lapply(fits, one))
}
write_json_fixture(cox_predict_se_fixture(), "cox_predict_se")

# Standard errors of the cumulative hazard (survfit.coxph std.chaz) and the log limits of
# survival, for subjects that include the all-zero baseline. They come in the Breslow or Efron
# form to match the fit's ties, and carry the robust variance on cluster and robust fits. The
# `ties` fit puts lung's times into 30-day months, giving many tied deaths, and adds integer case
# weights (stored here) so the Efron steps are weighted.
cox_cumhaz_se_fixture <- function() {
  nd <- data.frame(age = c(0, 50, 70), sex = c(0, 1, 2))
  times <- c(100, 200, 365, 500, 700)
  lung_inst <- lung[!is.na(lung$inst), ]
  set.seed(1931)
  months <- lung
  months$time <- ceiling(months$time / 30)
  months$w <- sample(1:3, nrow(months), replace = TRUE)
  fits <- list(
    breslow = coxph(Surv(time, status) ~ age + sex, data = lung, ties = "breslow"),
    efron = coxph(Surv(time, status) ~ age + sex, data = lung),
    cluster_breslow = coxph(
      Surv(time, status) ~ age + sex + cluster(inst),
      data = lung_inst, ties = "breslow"
    ),
    cluster_efron = coxph(Surv(time, status) ~ age + sex + cluster(inst), data = lung_inst),
    robust_efron = coxph(Surv(time, status) ~ age + sex, data = lung, robust = TRUE),
    strata_efron = coxph(Surv(time, status) ~ age + strata(sex), data = lung),
    ties_efron = coxph(Surv(time, status) ~ age + sex, data = months, weights = w)
  )
  one <- function(name) {
    cm <- fits[[name]]
    at <- if (name == "ties_efron") c(3, 6, 12, 18, 24) else times
    # The stratified fit takes each subject's stratum from `sex`, so the baseline row moves to
    # sex = 1.
    newdata <- if (name == "strata_efron") transform(nd, sex = c(1, 1, 2)) else nd
    sf <- survfit(cm, newdata = newdata, conf.type = "log")
    pick <- function(field, j) {
      curve <- sf[j]
      i <- findInterval(at, curve$time)
      unname(as.numeric(curve[[field]])[i])
    }
    by_subject <- function(field) {
      stats::setNames(lapply(seq_len(nrow(newdata)), function(j) pick(field, j)), paste0("subj", 1:3))
    }
    list(
      times = at,
      newdata_sex = newdata$sex,
      surv = by_subject("surv"),
      lower = by_subject("lower"),
      upper = by_subject("upper"),
      std_chaz = by_subject("std.chaz")
    )
  }
  c(
    list(newdata_age = nd$age, ties_weights = months$w),
    stats::setNames(lapply(names(fits), one), names(fits))
  )
}
write_json_fixture(cox_cumhaz_se_fixture(), "cox_cumhaz_se")

# Time-varying-covariate Cox on counting-process (start, stop] data (the heart transplant
# study). `transplant` changes within a subject across intervals. The data are stored in the
# fixture so the Python test reconstructs the exact same design.
cox_timevarying_fixture <- function() {
  h <- heart
  cm <- coxph(Surv(start, stop, event) ~ age + surgery + transplant, data = h, ties = "breslow")
  list(
    start = h$start, stop = h$stop, event = h$event,
    age = h$age, surgery = h$surgery, transplant = as.integer(as.character(h$transplant)),
    terms = names(coef(cm)),
    coef = unname(coef(cm)),
    se = unname(sqrt(diag(cm$var))),
    loglik = cm$loglik[2],
    n = cm$n,
    nevent = cm$nevent
  )
}
write_json_fixture(cox_timevarying_fixture(), "cox_timevarying")

# Case weights, strata, and counting-process data, for both ties methods, with the residuals
# (martingale, score, dfbeta) and the robust variance. Efron's correction for tied deaths enters
# all of these. `weights` has one value per row of lung, and the lung fits use the rows with
# time, status, age, sex, and ph.ecog all present. The heart data are stored in the fixture.
cox_weighted_fixture <- function() {
  set.seed(29)
  weights <- runif(nrow(lung), 0.5, 2.0)
  l <- lung
  l$w <- weights
  l <- l[complete.cases(l[c("time", "status", "age", "sex", "ph.ecog")]), ]
  h <- heart
  one <- function(f) {
    list(
      coef = unname(coef(f)),
      se = unname(sqrt(diag(f$var))),
      naive_se = unname(sqrt(diag(if (is.null(f$naive.var)) f$var else f$naive.var))),
      loglik = f$loglik,
      score_test = unname(f$score),
      martingale = unname(residuals(f, "martingale")),
      score = unname(residuals(f, "score")),
      dfbeta = unname(residuals(f, "dfbeta")),
      concordance = unname(f$concordance["concordance"]),
      concordance_se = unname(f$concordance["std"])
    )
  }
  out <- list(
    weights = weights,
    heart = list(
      id = h$id, start = h$start, stop = h$stop, event = h$event, age = h$age,
      surgery = h$surgery, transplant = as.integer(as.character(h$transplant))
    )
  )
  for (ties in c("efron", "breslow")) {
    out[[ties]] <- list(
      plain = one(coxph(Surv(time, status) ~ age + sex, data = l, ties = ties)),
      weighted = one(coxph(
        Surv(time, status) ~ age + sex,
        data = l, weights = w, ties = ties, robust = TRUE
      )),
      strata = one(coxph(
        Surv(time, status) ~ age + ph.ecog + strata(sex),
        data = l, weights = w, ties = ties, robust = TRUE
      )),
      counting = one(coxph(
        Surv(start, stop, event) ~ age + surgery + transplant,
        data = h, ties = ties, cluster = id
      ))
    )
  }
  out
}
write_json_fixture(cox_weighted_fixture(), "cox_weighted_residuals")

# Likelihood ratio tables from anova(): one model's terms added in turn, and a list of nested
# models. The lung fits use the rows with time, status, age, sex, and ph.ecog all present.
# anova() on one model refits its smaller models without the case weights, so the weighted case
# is built from the nested weighted fits. `weights` has one value per row of those complete cases.
cox_anova_fixture <- function() {
  l <- lung[complete.cases(lung[c("time", "status", "age", "sex", "ph.ecog")]), ]
  set.seed(31)
  l$w <- runif(nrow(l), 0.5, 2.0)
  table <- function(a) {
    list(loglik = a$loglik, statistic = a$Chisq, df = a$Df, p_value = a[["Pr(>|Chi|)"]])
  }
  weighted <- list(
    coxph(Surv(time, status) ~ age, data = l, weights = w, robust = FALSE),
    coxph(Surv(time, status) ~ age + sex, data = l, weights = w, robust = FALSE),
    coxph(Surv(time, status) ~ age + sex + factor(ph.ecog), data = l, weights = w, robust = FALSE)
  )
  loglik <- c(weighted[[1]]$loglik[1], sapply(weighted, function(f) f$loglik[2]))
  added <- c(NA, 1, 1, 3)
  statistic <- c(NA, 2 * diff(loglik))
  weighted_table <- list(
    loglik = loglik, statistic = statistic, df = added,
    p_value = pchisq(statistic, added, lower.tail = FALSE)
  )
  list(
    weights = l$w,
    efron = table(anova(coxph(Surv(time, status) ~ age + sex + factor(ph.ecog), data = l))),
    breslow = table(anova(coxph(
      Surv(time, status) ~ age + sex + factor(ph.ecog),
      data = l, ties = "breslow"
    ))),
    strata = table(anova(coxph(Surv(time, status) ~ age + ph.ecog + strata(sex), data = l))),
    counting = table(anova(coxph(Surv(start, stop, event) ~ rx + size + number, data = bladder2))),
    weighted = weighted_table,
    nested = table(anova(
      coxph(Surv(time, status) ~ age, data = l),
      coxph(Surv(time, status) ~ age + sex, data = l),
      coxph(Surv(time, status) ~ age + sex + factor(ph.ecog), data = l)
    ))
  )
}
write_json_fixture(cox_anova_fixture(), "cox_anova")

# Covariate-adjusted (direct standardized) survival curves from a Cox model: for each value of
# one variable, the mean over a data set's rows of the fitted curves with that variable set to the
# value. `untied` checks the estimates and standard errors against riskRegression's ate() (which
# reports 1 - survival) on lung with its tied times broken, where ate()'s influence function is
# exact. The other cases check the standard error against the infinitesimal jackknife taken by
# numerical differentiation: every row's case weight in the fit and in the average is scaled by
# 1 + eps, the curves are refit, and the derivatives are summed within clusters. With `external`
# the average runs over a separate data set, so the two sets of derivatives are independent.
adjusted_survival_fixture <- function() {
  if (!requireNamespace("riskRegression", quietly = TRUE)) {
    stop("riskRegression is required: install.packages('riskRegression')")
  }
  tight <- coxph.control(eps = 1e-14, iter.max = 100, toler.chol = 1e-15)
  l <- lung[complete.cases(lung[c("time", "status", "age", "sex", "ph.ecog")]), ]
  l$status <- l$status - 1
  set.seed(31)
  l$w <- runif(nrow(l), 0.5, 2.0)

  # The adjusted curves of a fit to `data` with case weights `w`, averaged over `newdata` with
  # weights `v`: one value per (value, time), values varying slowest.
  curves <- function(formula, data, w, newdata, v, variable, values, times, ties) {
    data$.w <- w
    fit <- coxph(
      formula, data = data, weights = .w, ties = ties, control = tight, model = TRUE, x = TRUE
    )
    bh <- basehaz(fit, centered = FALSE)
    if (is.null(bh$strata)) bh$strata <- "all"
    strata_var <- if (identical(bh$strata[1], "all")) NULL else sub("=.*", "", bh$strata[1])
    # Each stratum's cumulative hazard at `times`, one row per stratum.
    cumhaz <- t(vapply(split(bh, as.character(bh$strata)), function(rows) {
      c(0, rows$hazard)[findInterval(times, rows$time) + 1]
    }, numeric(length(times))))
    unlist(lapply(values, function(value) {
      cf <- newdata
      cf[[variable]] <- value
      lp <- predict(fit, newdata = cf, type = "lp", reference = "zero")
      key <- if (is.null(strata_var)) {
        rep("all", nrow(cf))
      } else {
        paste0(strata_var, "=", cf[[strata_var]])
      }
      colSums(v * exp(-cumhaz[key, , drop = FALSE] * exp(lp))) / sum(v)
    }))
  }

  reference <- function(formula, data, variable, values, times, ties = "efron", w = NULL,
                        cluster = NULL, newdata = NULL) {
    n <- nrow(data)
    w <- if (is.null(w)) rep(1, n) else w
    external <- !is.null(newdata)
    newdata <- if (external) newdata else data
    m <- nrow(newdata)
    f <- function(eps) {
      fit_eps <- eps[seq_len(n)]
      avg_eps <- if (external) eps[n + seq_len(m)] else fit_eps
      curves(formula, data, w * (1 + fit_eps), newdata, 1 + avg_eps, variable, values, times, ties)
    }
    est <- f(rep(0, if (external) n + m else n))
    jac <- numDeriv::jacobian(f, rep(0, if (external) n + m else n))
    fit_part <- jac[, seq_len(n), drop = FALSE]
    if (!is.null(cluster)) fit_part <- t(rowsum(t(fit_part), cluster))
    var <- rowSums(fit_part^2)
    if (external) var <- var + rowSums(jac[, n + seq_len(m), drop = FALSE]^2)
    list(
      values = values, times = times,
      estimate = matrix(est, nrow = length(times)),
      std_error = matrix(sqrt(var), nrow = length(times))
    )
  }

  times <- c(180, 365, 730)
  # ate() on untied times: lung's times jittered by less than a day.
  u <- l
  set.seed(1)
  u$time <- u$time + runif(nrow(u), 0, 0.01)
  u$sex <- factor(u$sex)
  fit <- coxph(Surv(time, status) ~ sex + age + ph.ecog, data = u, x = TRUE, y = TRUE)
  a <- riskRegression::ate(fit, treatment = "sex", data = u, times = times, se = TRUE,
                           verbose = FALSE)$meanRisk
  untied <- list(
    time = u$time, values = c(1, 2), times = times,
    estimate = matrix(1 - a$estimate, nrow = length(times)),
    std_error = matrix(a$se, nrow = length(times))
  )

  main <- Surv(time, status) ~ sex + age + ph.ecog
  stratified <- Surv(time, status) ~ age + ph.ecog + strata(sex)
  old <- l[l$age >= 70, ]
  list(
    weights = l$w,
    untied = untied,
    efron = reference(main, l, "sex", c(1, 2), times),
    breslow = reference(main, l, "sex", c(1, 2), times, ties = "breslow"),
    weighted = reference(main, l, "sex", c(1, 2), times, w = l$w),
    strata = reference(stratified, l, "ph.ecog", c(0, 1, 2), times),
    strata_variable = reference(stratified, l, "sex", c(1, 2), times),
    external = reference(main, l, "sex", c(1, 2), times, newdata = old),
    counting = reference(
      Surv(start, stop, event) ~ rx + size + number, bladder2, "rx", c(1, 2), c(10, 20, 30),
      cluster = bladder2$id
    )
  )
}
write_json_fixture(adjusted_survival_fixture(), "cox_adjusted_survival")

# Royston and Sauerbrei's D statistic and R^2_D, from the definition: the risk scores' Blom
# rankits (averaged over tied scores), scaled by sqrt(8 / pi), as the one covariate of a Cox
# model. D is its coefficient. Each case stores the response and the scores it was given, the
# scores rounded to the 12 digits the JSON keeps, so that ties are the same on both sides.
d_statistic_fixture <- function() {
  tight <- coxph.control(eps = 1e-14, iter.max = 100, toler.chol = 1e-15)
  one <- function(time, status, risk) {
    risk <- signif(risk, 12)
    n <- length(risk)
    z <- numeric(n)
    z[order(risk)] <- qnorm((seq_len(n) - 3 / 8) / (n + 1 / 4))
    z <- ave(z, risk) / sqrt(8 / pi)
    fit <- coxph(Surv(time, status) ~ z, control = tight)
    d <- unname(coef(fit))
    se <- sqrt(fit$var[1, 1])
    list(
      time = time, status = status, risk = risk,
      estimate = d, std_error = se,
      conf_low = d - qnorm(0.975) * se, conf_high = d + qnorm(0.975) * se,
      r_squared = (d^2 / (8 / pi)) / (pi^2 / 6 + d^2 / (8 / pi)),
      n_event = sum(status)
    )
  }
  l <- lung[complete.cases(lung[c("time", "status", "age", "sex", "ph.ecog")]), ]
  l$status <- l$status - 1
  lung_lp <- predict(coxph(Surv(time, status) ~ age + sex + ph.ecog, data = l), type = "lp")
  # A test set: a model fit to the first 200 complete rows of pbc, scored on the rest.
  p <- pbc[complete.cases(pbc[c("time", "status", "age", "bili", "albumin", "edema")]), ]
  p$death <- as.integer(p$status == 2)
  train <- p[seq_len(200), ]
  test <- p[-seq_len(200), ]
  pbc_fit <- coxph(Surv(time, death) ~ age + log(bili) + log(albumin) + edema, data = train)
  list(
    lung = one(l$time, l$status, unname(lung_lp)),
    # Karnofsky scores take few values, so most scores are tied.
    veteran = one(veteran$time, veteran$status, -veteran$karno),
    pbc_test = one(
      test$time, test$death, unname(predict(pbc_fit, newdata = test, type = "lp"))
    )
  )
}
write_json_fixture(d_statistic_fixture(), "d_statistic")

# The actuarial (Cutler-Ederer) life table, built from its definition: interval j is
# [breaks[j], breaks[j + 1]) and the last is open. Those withdrawn in an interval count as at risk
# for half of it. The formulas are those of KMsurv::lifetab, with the standard errors of the
# density and the hazard written so that an interval without events gives 0 rather than 0 * Inf.
life_table_reference <- function(time, status, breaks, w = rep(1, length(time)),
                                 conf_type = "log", conf_level = 0.95) {
  k <- length(breaks)
  end <- c(breaks[-1], Inf)
  j <- findInterval(time, breaks)
  per <- function(keep) vapply(seq_len(k), function(i) sum(w[keep & j == i]), 0)
  n_event <- per(status == 1)
  n_censor <- per(status == 0)
  n_enter <- vapply(breaks, function(b) sum(w[time >= b]), 0)
  n_risk <- n_enter - n_censor / 2
  q <- n_event / n_risk
  p <- 1 - q
  estimate <- c(1, cumprod(p)[-k])
  denom <- n_risk * (n_risk - n_event)
  green <- c(0, cumsum(ifelse(n_event == 0, 0, n_event / denom))[-k])
  sigma <- sqrt(green)
  z <- qnorm(1 - (1 - conf_level) / 2)
  if (conf_type == "log") {
    low <- estimate * exp(-z * sigma)
    high <- estimate * exp(z * sigma)
  } else {
    log_s <- log(estimate)
    low <- exp(-exp(log(-log_s) + z * sigma / abs(log_s)))
    high <- exp(-exp(log(-log_s) - z * sigma / abs(log_s)))
  }
  at_one <- !is.na(estimate) & estimate >= 1
  low[at_one] <- 1
  high[at_one] <- 1
  low <- pmin(pmax(low, 0), 1)
  high <- pmin(pmax(high, 0), 1)
  h <- end - breaks
  density <- estimate * q / h
  density_se <- estimate / h * sqrt(q^2 * green + q * p / n_risk)
  hazard <- n_event / (h * (n_risk - n_event / 2))
  hazard_se <- sqrt((1 - (h * hazard / 2)^2) * hazard * 2 / (h * (1 + p) * n_risk))
  density[k] <- density_se[k] <- hazard[k] <- hazard_se[k] <- NA
  list(
    start = breaks, end = end, n_enter = n_enter, n_censor = n_censor, n_event = n_event,
    n_risk = n_risk, prob_event = q, estimate = estimate, std_error = estimate * sigma,
    conf_low = low, conf_high = high, density = density, density_std_error = density_se,
    hazard = hazard, hazard_std_error = hazard_se
  )
}

life_table_fixture <- function() {
  l <- lung
  death <- l$status - 1
  w <- 0.5 + (seq_len(nrow(l)) %% 4) / 4
  by_sex <- lapply(split(seq_len(nrow(l)), l$sex), function(rows) {
    life_table_reference(l$time[rows], death[rows], seq(0, 900, 150))
  })
  list(
    lung = life_table_reference(l$time, death, seq(0, 900, 150)),
    sex = list(`sex=1` = by_sex[["1"]], `sex=2` = by_sex[["2"]]),
    weights = w,
    weighted = life_table_reference(l$time, death, seq(0, 1000, 250), w = w),
    # The last interval starts after every follow-up time, so it's empty.
    tail = life_table_reference(l$time, death, c(0, 300, 600, 900, 1200)),
    log_log = life_table_reference(l$time, death, seq(0, 900, 150), conf_type = "log-log")
  )
}
write_json_fixture(life_table_fixture(), "life_table")

# Person-years, observed and expected deaths, and the standardized mortality ratio for mgus2 against
# the US population, from pyears(). The rate table is survexp.us (the bundled us_mortality data)
# with its calendar year made an ordinary continuous dimension, so that age and calendar year both
# advance with follow-up and the rates are constant within each one-year cell. pyears() works in
# days: ages and calendar years are passed as days, follow-up in months is converted to days, and
# `scale = 365.25` reports years. The ratio's confidence interval and p-value are poisson.test()'s,
# and its gamma-quantile interval for the weighted case, whose observed counts aren't whole numbers.
person_years_fixture <- function() {
  us <- survexp.us
  rt <- array(unclass(us), dim = dim(us), dimnames = dimnames(us))
  attributes(rt) <- list(
    dim = dim(us), dimnames = dimnames(us), dimid = c("age", "sex", "year"), type = c(2, 1, 2),
    cutpoints = list((0:109) * 365.25, NULL, (1940:2020 - 1960) * 365.25), class = "ratetable"
  )
  m <- mgus2
  m$sex2 <- ifelse(m$sex == "F", "female", "male")
  m$days <- m$futime * 365.25 / 12
  m$age_days <- m$age * 365.25
  m$year_days <- (m$dxyr - 1960) * 365.25
  m$w <- 0.5 + (seq_len(nrow(m)) %% 3) / 2
  age_breaks <- c(0, 60, 70, 80, 90, 120)
  year_breaks <- c(1960, 1980, 1990, 2000, 2030)
  rmap <- quote(list(age = age_days, sex = sex2, year = year_days))
  # The cells of a pyears() table, with the formula's first term varying slowest.
  long <- function(p, rates = TRUE, whole = TRUE) {
    flat <- function(x) as.vector(aperm(as.array(x), rev(seq_along(dim(as.array(x))))))
    out <- list(person_years = flat(p$pyears), n = flat(p$n), n_event = flat(p$event))
    if (rates) {
      o <- out$n_event
      e <- flat(p$expected)
      out$expected <- e
      out$ratio <- o / e
      if (whole) {
        tests <- lapply(seq_along(o), function(i) stats::poisson.test(o[i], e[i]))
        out$conf_low <- vapply(tests, function(t) t$conf.int[1], 0)
        out$conf_high <- vapply(tests, function(t) t$conf.int[2], 0)
        out$p_value <- vapply(tests, function(t) t$p.value, 0)
      } else {
        out$conf_low <- ifelse(o > 0, qgamma(0.025, o), 0) / e
        out$conf_high <- qgamma(0.975, o + 1) / e
      }
      # A cell without follow-up expects no events, and has no ratio or interval.
      out$conf_low[e == 0] <- NA
      out$conf_high[e == 0] <- NA
    }
    out$offtable <- p$offtable
    out
  }
  overall <- eval(bquote(pyears(
    Surv(days, death) ~ 1, data = m, rmap = .(rmap), ratetable = rt, scale = 365.25
  )))
  sex_age <- eval(bquote(pyears(
    Surv(days, death) ~ sex + tcut(age_days, age_breaks * 365.25),
    data = m, rmap = .(rmap), ratetable = rt, scale = 365.25
  )))
  weighted <- eval(bquote(pyears(
    Surv(days, death) ~ tcut(age_days, age_breaks * 365.25) +
      tcut(year_days, (year_breaks - 1960) * 365.25),
    data = m, weights = w, rmap = .(rmap), ratetable = rt, scale = 365.25
  )))
  # The same follow-up split at 5 years into (start, stop] rows.
  split <- survSplit(Surv(days, death) ~ ., data = m, cut = 5 * 365.25, start = "start")
  counting <- eval(bquote(pyears(
    Surv(start, days, death) ~ sex + tcut(age_days, age_breaks * 365.25),
    data = split, rmap = .(rmap), ratetable = rt, scale = 365.25
  )))
  # Without a rate table, and with bands that leave some follow-up off the table.
  no_rates <- pyears(
    Surv(days, death) ~ sex + tcut(age_days, c(60, 70, 80) * 365.25), data = m, scale = 365.25
  )
  list(
    age_breaks = age_breaks,
    year_breaks = year_breaks,
    weights = m$w,
    overall = long(overall),
    sex_age = long(sex_age),
    weighted = long(weighted, whole = FALSE),
    counting = long(counting),
    no_rates = long(no_rates, rates = FALSE)
  )
}
write_json_fixture(person_years_fixture(), "person_years")

# The variance chosen when `robust` is left at its default: the robust one when a case weight isn't
# a whole number, and the model-based one (Greenwood's formula for survfit()) otherwise. Each fit
# is made with fractional weights (`weights`) and with whole-number weights (`counts`), both with
# one value per row of lung. The Cox fits carry their variance through to the curve limits.
robust_default_fixture <- function() {
  set.seed(1)
  weights <- runif(nrow(lung), 0.5, 2.0)
  counts <- sample(1:3, nrow(lung), replace = TRUE)
  l <- lung
  l$w <- weights
  l$k <- counts
  nd <- data.frame(age = c(50, 70), sex = c(1, 2))
  times <- c(100, 200, 365, 500)
  cox_one <- function(f) {
    s <- summary(survfit(f, newdata = nd), times = times)
    list(
      robust = !is.null(f$naive.var),
      coef = unname(coef(f)),
      se = unname(sqrt(diag(f$var))),
      lower = unname(s$lower),
      upper = unname(s$upper)
    )
  }
  km_one <- function(f) {
    strata <- if (is.null(f$strata)) rep("all", length(f$time)) else rep(names(f$strata), f$strata)
    list(
      strata = strata, time = f$time, surv = f$surv, lower = f$lower, upper = f$upper
    )
  }
  out <- list(weights = weights, counts = counts, times = times, newdata_age = nd$age,
              newdata_sex = nd$sex)
  for (ties in c("efron", "breslow")) {
    out[[ties]] <- list(
      fractional = cox_one(coxph(Surv(time, status) ~ age + sex, data = l, weights = w, ties = ties)),
      whole = cox_one(coxph(Surv(time, status) ~ age + sex, data = l, weights = k, ties = ties))
    )
  }
  out$km <- list(
    fractional = km_one(survfit(Surv(time, status) ~ 1, data = l, weights = w)),
    whole = km_one(survfit(Surv(time, status) ~ 1, data = l, weights = k)),
    fractional_sex = km_one(survfit(Surv(time, status) ~ sex, data = l, weights = w))
  )
  out
}
write_json_fixture(robust_default_fixture(), "robust_default_weights")

# -- Time-varying covariates on pbcseq (tmerge) --------------------------------------

data(pbc, package = "survival") # pbc and pbcseq
tvc_first <- pbcseq[!duplicated(pbcseq$id), c("id", "futime", "status")]
tvc_base <- tmerge(tvc_first, tvc_first, id = id, death = event(futime, status == 2))
tvc_long <- tmerge(
  tvc_base, pbcseq,
  id = id,
  bili = tdc(day, bili), albumin = tdc(day, albumin), protime = tdc(day, protime)
)
tvc_long <- tvc_long[complete.cases(tvc_long[, c("bili", "albumin", "protime")]), ]
tvc_fit <- coxph(Surv(tstart, tstop, death) ~ bili + albumin + protime, data = tvc_long)
write_json_fixture(
  list(
    description = paste(
      "TVC Cox model on pbcseq: split_episodes + CoxPH vs R tmerge/coxph.",
      "Event created with tmerge event() so only the final interval per subject is an event",
      "(matching split_episodes semantics). Covariates: bili, albumin, protime.",
      "Complete cases only (no NA rows)."
    ),
    coef = unname(coef(tvc_fit)),
    names = names(coef(tvc_fit)),
    loglik_null = tvc_fit$loglik[1],
    loglik = tvc_fit$loglik[2],
    n = tvc_fit$n,
    nevent = tvc_fit$nevent
  ),
  "tvc_pbcseq"
)

# Subject 1's survival along its own covariate path: its first visit's values up to its second
# visit at day 192, then the second visit's. The curve is S1(t) up to 192 and
# S1(192) * S2(t) / S2(192) after, where S1 and S2 are the fitted curves for the two visits' values.
tvc_visit_1 <- data.frame(bili = 14.5, albumin = 2.60, protime = 12.2)
tvc_visit_2 <- data.frame(bili = 21.3, albumin = 2.94, protime = 11.2)
tvc_switch <- 192
tvc_query <- c(50, 100, 192, 300, 400, 600)
tvc_curve_at <- function(x, t) {
  summary(survfit(tvc_fit, newdata = x), times = t, extend = TRUE)$surv
}
tvc_after <- tvc_curve_at(tvc_visit_1, tvc_switch) * tvc_curve_at(tvc_visit_2, tvc_query) /
  tvc_curve_at(tvc_visit_2, tvc_switch)
write_json_fixture(
  list(
    description = paste(
      "Trajectory survival for subject 1 of pbcseq. Model: TVC Cox with bili+albumin+protime",
      "(same fit as tvc_pbcseq). Trajectory: interval (0,192] with",
      "bili=14.5/albumin=2.60/protime=12.2, then (192,400] with bili=21.3/albumin=2.94/protime=11.2.",
      "Computed in R as S1(t) for t<=192, S1(192)*S2(t)/S2(192) for t>192 where S1/S2 are survfit",
      "curves for fixed x1/x2."
    ),
    query = tvc_query,
    surv = ifelse(tvc_query <= tvc_switch, tvc_curve_at(tvc_visit_1, tvc_query), tvc_after)
  ),
  "tvc_trajectory_subj1"
)

# -- Stratified Cox and robust (sandwich) variance ----------------------------------

cm_strata <- coxph(Surv(time, status) ~ age + ph.ecog + strata(sex), data = lung)
ss <- summary(cm_strata)
write_json_fixture(
  list(
    terms = rownames(ss$coefficients),
    coef = unname(ss$coefficients[, "coef"]),
    se = unname(sqrt(diag(cm_strata$var))),
    loglik_null = cm_strata$loglik[1],
    loglik = cm_strata$loglik[2],
    n = cm_strata$n,
    nevent = cm_strata$nevent,
    lr = unname(ss$logtest["test"]),
    wald = unname(ss$waldtest["test"]),
    score = unname(ss$sctest["test"])
  ),
  "cox_strata"
)

cm_robust <- coxph(Surv(time, status) ~ age + sex, data = lung, robust = TRUE, ties = "breslow")
sr <- summary(cm_robust)$coefficients
write_json_fixture(
  list(
    terms = rownames(sr),
    coef = unname(sr[, "coef"]),
    naive_se = unname(sr[, "se(coef)"]),
    robust_se = unname(sr[, "robust se"]),
    z = unname(sr[, "z"]),
    p = unname(sr[, "Pr(>|z|)"])
  ),
  "cox_robust"
)

cm_cluster <- coxph(Surv(time, status) ~ age + sex + cluster(inst), data = lung, ties = "breslow")
write_json_fixture(
  list(
    terms = names(cm_cluster$coef),
    coef = unname(cm_cluster$coef),
    robust_se = unname(sqrt(diag(cm_cluster$var))),
    n = cm_cluster$n
  ),
  "cox_cluster"
)

# -- Parametric AFT models via survreg ----------------------------------------------

aft_pred_newdata <- data.frame(age = c(50, 70, 60), sex = c(1, 2, 1))
aft_pred_p <- c(0.1, 0.25, 0.5, 0.75, 0.9)
aft_pred_times <- c(100, 365, 730)
aft_pred_tau <- 365

# Survival at aft_pred_times and the restricted mean to aft_pred_tau for the same subjects, with
# standard errors by the delta method: numDeriv's gradient in (coefficients, log scale) and
# survreg's variance. Matrices have a row per subject.
aft_survival_parts <- function(m, dist) {
  x <- cbind(1, aft_pred_newdata$age, aft_pred_newdata$sex)
  ncoef <- length(m$coef)
  theta <- c(m$coef, if (dist != "exponential") log(m$scale))
  survival_of <- function(par, t) {
    eta <- drop(x %*% par[seq_len(ncoef)])
    scale <- if (dist == "exponential") 1 else exp(par[ncoef + 1])
    outer(eta, t, function(e, tt) 1 - psurvreg(tt, mean = e, scale = scale, distribution = dist))
  }
  survival_at <- function(par) c(survival_of(par, aft_pred_times))
  rmst_at <- function(par) {
    vapply(seq_len(nrow(x)), function(i) {
      integrate(function(t) survival_of(par, t)[i, ], 0, aft_pred_tau, rel.tol = 1e-12)$value
    }, numeric(1))
  }
  delta_se <- function(value) {
    g <- numDeriv::jacobian(value, theta)
    sqrt(pmax(rowSums((g %*% m$var) * g), 0))
  }
  shape <- c(nrow(x), length(aft_pred_times))
  list(
    pred_times = aft_pred_times,
    pred_survival = matrix(survival_at(theta), shape[1], shape[2]),
    pred_survival_se = matrix(delta_se(survival_at), shape[1], shape[2]),
    tau = aft_pred_tau,
    rmst = rmst_at(theta),
    rmst_se = delta_se(rmst_at)
  )
}

aft_fixture <- function(dist) {
  m <- survreg(Surv(time, status) ~ age + sex, data = lung, dist = dist)
  se <- sqrt(diag(m$var))
  ncoef <- length(m$coef)
  # Predicted survival-time quantiles: rows = subjects, cols = probabilities.
  pred_q <- as.matrix(predict(m, aft_pred_newdata, type = "quantile", p = aft_pred_p))
  dimnames(pred_q) <- NULL
  # Their standard errors on the time scale, from the full variance (coefficients and log scale).
  pred_q_se <- as.matrix(
    predict(m, aft_pred_newdata, type = "quantile", p = aft_pred_p, se.fit = TRUE)$se.fit
  )
  dimnames(pred_q_se) <- NULL
  c(list(
    dist = dist,
    terms = names(m$coef),
    coef = unname(m$coef),
    coef_se = unname(se[seq_len(ncoef)]),
    scale = unname(m$scale),
    log_scale_se = if (dist == "exponential") NA else unname(se[ncoef + 1]),
    loglik = m$loglik[2],
    n = length(m$linear.predictors),
    pred_p = aft_pred_p,
    pred_newdata = list(age = aft_pred_newdata$age, sex = aft_pred_newdata$sex),
    pred_quantile = pred_q,
    pred_quantile_se = pred_q_se
  ), aft_survival_parts(m, dist))
}

for (d in c("weibull", "exponential", "lognormal", "loglogistic")) {
  write_json_fixture(aft_fixture(d), paste0("aft_", d))
}

# -- Predicted quantiles, medians, and restricted means (Cox and AFT) ---------------
#
# Three subjects from age + sex fits on lung. Cox values come from survfit on the Breslow fit
# (log limits for the quantiles, rmean for the restricted means). AFT quantile limits are
# q * exp(+/- z * se(q) / q), with se(q) from survreg's delta method over the coefficients and
# the log scale. AFT restricted means integrate the fitted survival curve.
predict_newdata <- data.frame(age = c(50, 70, 60), sex = c(1, 2, 1))
predict_p <- c(0.25, 0.5, 0.75)
predict_tau <- c(365, 730)

predict_cox <- coxph(Surv(time, status) ~ age + sex, data = lung, ties = "breslow")
predict_cox_sf <- survfit(predict_cox, newdata = predict_newdata)
predict_cox_q <- quantile(predict_cox_sf, probs = predict_p)

aft_quantile_limits <- function(m, p) {
  z <- qnorm(0.975)
  pq <- predict(m, predict_newdata, type = "quantile", p = p, se.fit = TRUE)
  q <- matrix(pq$fit, nrow = nrow(predict_newdata))
  se <- matrix(pq$se.fit, nrow = nrow(predict_newdata))
  # Rows are the probabilities, columns the subjects.
  list(
    quantiles = t(q),
    lower = t(q * exp(-z * se / q)),
    upper = t(q * exp(z * se / q))
  )
}

predict_aft <- lapply(
  c(weibull = "weibull", lognormal = "lognormal", loglogistic = "loglogistic"),
  function(d) survreg(Surv(time, status) ~ age + sex, data = lung, dist = d)
)

aft_rmst <- function(m, tau) {
  lp <- predict(m, predict_newdata, type = "lp")
  vapply(lp, function(eta) {
    surv <- function(t) {
      1 - psurvreg(t, mean = eta, scale = m$scale, distribution = m$dist)
    }
    integrate(surv, 0, tau, rel.tol = 1e-12)$value
  }, numeric(1))
}

predict_median_out <- list(
  newdata = as.list(predict_newdata),
  cox_breslow = list(
    median = c(predict_cox_q$quantile[, 2]),
    lower = c(predict_cox_q$lower[, 2]),
    upper = c(predict_cox_q$upper[, 2])
  )
)
for (d in names(predict_aft)) {
  lim <- aft_quantile_limits(predict_aft[[d]], 0.5)
  predict_median_out[[paste0("aft_", d)]] <- list(
    median = c(lim$quantiles), lower = c(lim$lower), upper = c(lim$upper)
  )
}
write_json_fixture(predict_median_out, "predict_median")

weibull_q <- aft_quantile_limits(predict_aft$weibull, predict_p)
write_json_fixture(
  list(
    newdata = as.list(predict_newdata),
    p = predict_p,
    cox_breslow = list(quantiles = unname(t(predict_cox_q$quantile))),
    aft_weibull = weibull_q
  ),
  "predict_quantile"
)

predict_cox_rmst <- lapply(predict_tau, function(tau) {
  summary(predict_cox_sf, rmean = tau)$table
})
write_json_fixture(
  list(
    newdata = as.list(predict_newdata),
    tau = predict_tau,
    cox_breslow = list(
      rmst_365 = unname(predict_cox_rmst[[1]][, "rmean"]),
      rmst_365_se = unname(predict_cox_rmst[[1]][, "se(rmean)"]),
      rmst_730 = unname(predict_cox_rmst[[2]][, "rmean"]),
      rmst_730_se = unname(predict_cox_rmst[[2]][, "se(rmean)"])
    ),
    aft_weibull = list(
      rmst_365 = aft_rmst(predict_aft$weibull, 365),
      rmst_730 = aft_rmst(predict_aft$weibull, 730)
    )
  ),
  "predict_expectation"
)

# -- AFT residual diagnostics via survreg -----------------------------------------

aft_residuals_fixture <- function(dist) {
  m <- survreg(Surv(time, status) ~ age + sex, data = lung, dist = dist)
  resp <- residuals(m, "response")
  dev <- residuals(m, "deviance")
  dfb <- residuals(m, "dfbeta")
  dfbs <- residuals(m, "dfbetas")
  list(
    response = unname(resp),
    deviance = unname(dev),
    dfbeta_intercept = unname(dfb[, 1]),
    dfbeta_age = unname(dfb[, 2]),
    dfbeta_sex = unname(dfb[, 3]),
    dfbetas_intercept = unname(dfbs[, 1]),
    dfbetas_age = unname(dfbs[, 2]),
    dfbetas_sex = unname(dfbs[, 3])
  )
}
for (d in c("weibull", "exponential", "lognormal", "loglogistic")) {
  write_json_fixture(aft_residuals_fixture(d), paste0("aft_residuals_", d))
}

# -- Univariate parametric distributions (intercept-only survreg) -------------------

parametric_pred_p <- c(0.1, 0.25, 0.5, 0.75, 0.9)
parametric_pred_times <- c(100, 200, 365, 500, 730)

parametric_fixture <- function(dist) {
  m <- survreg(Surv(time, status) ~ 1, data = lung, dist = dist)
  se <- sqrt(diag(m$var))
  ncoef <- length(m$coef)
  pred_q <- as.numeric(predict(m, data.frame(row.names = 1),
    type = "quantile",
    p = parametric_pred_p
  ))
  # Parametric S(t) at specified times.
  lp <- m$coefficients[1]
  sigma <- m$scale
  z <- (log(parametric_pred_times) - lp) / sigma
  if (dist %in% c("weibull", "exponential")) {
    surv <- exp(-exp(z))
  } else if (dist == "lognormal") {
    surv <- pnorm(-z)
  } else {
    surv <- 1 / (1 + exp(z))
  }
  list(
    dist = dist,
    mu = unname(m$coef[1]),
    mu_se = unname(se[1]),
    scale = unname(m$scale),
    log_scale_se = if (dist == "exponential") NA else unname(se[ncoef + 1]),
    loglik = m$loglik[2],
    n = m$df.residual + ncoef + (if (dist == "exponential") 0 else 1),
    nevent = sum(lung$status == 2),
    pred_p = parametric_pred_p,
    pred_quantile = pred_q,
    pred_times = parametric_pred_times,
    pred_survival = as.numeric(surv)
  )
}

for (d in c("weibull", "exponential", "lognormal", "loglogistic")) {
  write_json_fixture(parametric_fixture(d), paste0("parametric_", d))
}

# Weibull anchor for the Royston-Parmar model: with df=1 (no internal knots) the flexible
# parametric model is a Weibull, so it must reproduce survreg's log-likelihood and predicted
# survival. Store S(t|x) = 1 - pweibull(t, shape=1/scale, scale=exp(lp)).
rp_weibull_anchor <- function() {
  sr <- survreg(Surv(time, status) ~ age + sex, data = lung, dist = "weibull")
  nd <- data.frame(age = c(50, 70), sex = c(1, 2))
  lp <- predict(sr, nd, type = "lp")
  shape <- 1 / sr$scale
  times <- c(180, 365, 540)
  surv <- sapply(seq_len(nrow(nd)), function(i) 1 - pweibull(times, shape, scale = exp(lp[i])))
  list(
    loglik = sr$loglik[2],
    newdata_age = nd$age, newdata_sex = nd$sex, times = times,
    surv = list(subj1 = surv[, 1], subj2 = surv[, 2])
  )
}
write_json_fixture(rp_weibull_anchor(), "rp_weibull_anchor")

# Log-logistic anchor for the proportional-odds Royston-Parmar model: with df=1 (no internal
# knots) the odds-scale flexible model is a log-logistic AFT model, exactly as df=1 on the
# hazard scale is a Weibull model above. Store S(t|x) = 1 - plogis((log(t) - lp) / scale).
rp_loglogistic_anchor <- function() {
  sr <- survreg(Surv(time, status) ~ age + sex, data = lung, dist = "loglogistic")
  nd <- data.frame(age = c(50, 70), sex = c(1, 2))
  lp <- predict(sr, nd, type = "lp")
  sigma <- sr$scale
  times <- c(180, 365, 540)
  surv <- sapply(seq_len(nrow(nd)), function(i) 1 - plogis((log(times) - lp[i]) / sigma))
  list(
    loglik = sr$loglik[2],
    newdata_age = nd$age, newdata_sex = nd$sex, times = times,
    surv = list(subj1 = surv[, 1], subj2 = surv[, 2])
  )
}
write_json_fixture(rp_loglogistic_anchor(), "rp_loglogistic_anchor")

# -- Competing risks: Aalen-Johansen CIF and Fine-Gray -------------------------------

# mgus2 comes with data(cancer) above.
mg <- mgus2
mg$etime <- ifelse(mg$pstat == 1, mg$ptime, mg$futime)
mg$event <- ifelse(mg$pstat == 1, 1L, 2L * mg$death) # 0 = censor, 1 = pcm, 2 = death
mg$event_f <- factor(mg$event, 0:2, c("censor", "pcm", "death"))

sf <- survfit(Surv(etime, event_f) ~ 1, data = mg)
# pstate columns: (s0), pcm, death; std.err aligned.
# Export CIs for all three conf.type values so Python can validate each transform.
cif_ci_by_type <- function(ct) {
  s <- survfit(Surv(etime, event_f) ~ 1, data = mg, conf.type = ct)
  key <- gsub("-", "", ct) # "log-log" -> "loglog"
  stats::setNames(
    list(s$lower[, 2], s$upper[, 2], s$lower[, 3], s$upper[, 3]),
    paste0(c("lower_pcm_", "upper_pcm_", "lower_death_", "upper_death_"), key)
  )
}
cif_fixture <- c(
  list(
    time      = sf$time,
    n_risk    = sf$n.risk[, 1],
    cif_pcm   = sf$pstate[, 2],
    cif_death = sf$pstate[, 3],
    se_pcm    = sf$std.err[, 2],
    se_death  = sf$std.err[, 3]
  ),
  cif_ci_by_type("plain"),
  cif_ci_by_type("log"),
  cif_ci_by_type("log-log")
)
write_json_fixture(cif_fixture, "cif_mgus2")

# A cause that takes everyone, so its CIF runs from 0 to 1, and one that never occurs. The standard
# error is 0 at both ends, where the limits are the estimate on every scale (survival 3.8-4 on).
edge_time <- c(1, 2, 3, 4)
edge_levels <- c("censor", "a", "b")
edge_event <- factor(c("censor", "a", "a", "a"), levels = edge_levels)
edge_fit <- survfit(Surv(edge_time, edge_event) ~ 1)
cif_edge_ci <- function(ct) {
  s <- survfit(Surv(edge_time, edge_event) ~ 1, conf.type = ct)
  key <- gsub("-", "", ct)
  stats::setNames(
    list(s$lower[, 2], s$upper[, 2], s$lower[, 3], s$upper[, 3]),
    paste0(c("lower_a_", "upper_a_", "lower_b_", "upper_b_"), key)
  )
}
write_json_fixture(
  c(
    list(
      time = edge_time,
      event = as.character(edge_event),
      levels = edge_levels,
      cif_a = edge_fit$pstate[, 2],
      cif_b = edge_fit$pstate[, 3],
      se_a = edge_fit$std.err[, 2],
      se_b = edge_fit$std.err[, 3]
    ),
    cif_edge_ci("plain"),
    cif_edge_ci("log"),
    cif_edge_ci("log-log")
  ),
  "cif_edges"
)

# The pcm curve read at times on and between the event times, as calibration_incidence()'s
# reference. summary() reads the curve as a right-continuous step function.
calibration_times <- c(0.5, 12, 30.5, 60, 100.5, 250.5, 400)
write_json_fixture(
  list(
    times = calibration_times,
    cif_pcm = summary(sf, times = calibration_times, extend = TRUE)$pstate[, 2]
  ),
  "calibration_incidence_mgus2"
)

fg <- finegray(Surv(etime, event_f) ~ age + sex + id, data = mg, etype = "pcm")
fgmod <- coxph(
  Surv(fgstart, fgstop, fgstatus) ~ age + sex + cluster(id),
  weights = fgwt, data = fg, ties = "breslow"
)
sfg <- summary(fgmod)$coefficients
# Predicted cumulative incidence of pcm, 1 - S(t | x) from the weighted Cox fit, for two
# subjects at a few times.
fg_newdata <- data.frame(age = c(60, 75), sex = c("F", "M"))
fg_times <- c(30, 60, 120, 240, 400)
fg_curves <- summary(survfit(fgmod, newdata = fg_newdata), times = fg_times)
write_json_fixture(
  list(
    terms = rownames(sfg),
    coef = unname(sfg[, "coef"]),
    naive_se = unname(sfg[, "se(coef)"]),
    robust_se = unname(sfg[, "robust se"]),
    newdata_age = fg_newdata$age,
    newdata_sex = fg_newdata$sex,
    times = fg_times,
    cif = list(subj1 = 1 - fg_curves$surv[, 1], subj2 = 1 - fg_curves$surv[, 2])
  ),
  "finegray_mgus2_pcm"
)

# Multi-state (illness-death) occupancy probabilities: mgus -> pcm -> death.
ms_rows <- list()
k <- 1
for (i in seq_len(nrow(mg))) {
  pt <- mg$ptime[i]
  ft <- mg$futime[i]
  prog <- mg$pstat[i] == 1
  died <- mg$death[i] == 1
  if (prog && pt < ft) {
    ms_rows[[k]] <- data.frame(id = mg$id[i], t0 = 0, t1 = pt, from = "mgus", ev = "pcm")
    k <- k + 1
    ms_rows[[k]] <- data.frame(
      id = mg$id[i], t0 = pt, t1 = ft, from = "pcm", ev = if (died) "death" else "censor"
    )
    k <- k + 1
  } else {
    ev <- if (died) "death" else if (prog) "pcm" else "censor"
    ms_rows[[k]] <- data.frame(id = mg$id[i], t0 = 0, t1 = ft, from = "mgus", ev = ev)
    k <- k + 1
  }
}
msd <- do.call(rbind, ms_rows)
msd <- msd[msd$t1 > msd$t0, ]
msd$ev <- factor(msd$ev, levels = c("censor", "pcm", "death"))
msd$from <- factor(msd$from, levels = c("mgus", "pcm", "death"))
msf <- survfit(Surv(t0, t1, ev) ~ 1, data = msd, id = id, istate = from)
write_json_fixture(
  list(
    time = msf$time, states = msf$states,
    mgus = msf$pstate[, 1], pcm = msf$pstate[, 2], death = msf$pstate[, 3]
  ),
  "multistate_mgus2"
)

# -- Gray's test via the cmprsk package -------------------------------------------
# Gray's test compares cumulative incidence functions across groups.
# R: cmprsk::cuminc() provides Gray's test as a byproduct of CIF estimation.

if (requireNamespace("cmprsk", quietly = TRUE)) {
  # Test CIF of pcm across sex groups
  ci <- cmprsk::cuminc(mg$etime, mg$event, group = mg$sex)
  # ci$Tests is a matrix: rows = causes, columns = stat, pv, df
  grays_pcm <- list(
    statistic = ci$Tests["1", "stat"],
    p_value   = ci$Tests["1", "pv"],
    df        = ci$Tests["1", "df"]
  )
  grays_death <- list(
    statistic = ci$Tests["2", "stat"],
    p_value   = ci$Tests["2", "pv"],
    df        = ci$Tests["2", "df"]
  )
  write_json_fixture(
    list(pcm = grays_pcm, death = grays_death),
    "grays_test_mgus2_sex"
  )

  # Three-group test: age groups
  mg$age_group <- ifelse(mg$age < 60, "young", ifelse(mg$age < 70, "mid", "old"))
  ci3 <- cmprsk::cuminc(mg$etime, mg$event, group = mg$age_group)
  grays_pcm_3 <- list(
    statistic = ci3$Tests["1", "stat"],
    p_value   = ci3$Tests["1", "pv"],
    df        = ci3$Tests["1", "df"]
  )
  write_json_fixture(
    list(pcm = grays_pcm_3),
    "grays_test_mgus2_age"
  )
  cat("Gray's test fixtures written (cmprsk available)\n")
} else {
  cat("cmprsk not installed; skipping Gray's test fixtures\n")
}

# -- Prediction performance: IPCW Brier score (survival:::brier) --------------------

brier_fit <- coxph(Surv(time, status) ~ age + sex, data = lung, x = TRUE)
brier_times <- c(180, 365, 540)
brier_out <- survival:::brier(brier_fit, times = brier_times)
# survival 3.8 returns the model's scores as a vector. Earlier versions return a matrix with the
# null model's scores beside them, in a "Model" column.
brier_model <- brier_out$brier
if (is.matrix(brier_model)) brier_model <- brier_model[, "Model"]
write_json_fixture(
  list(times = brier_times, brier = unname(brier_model)),
  "brier_lung"
)

# -- Time-dependent AUC: Uno et al. (2011) IPCW cumulative-dynamic AUC ----------
#
# Direct R implementation of the same formula used in greenwood._metrics.time_dependent_auc.
# No third-party package is required; survival:: provides the censoring KM.
# Reference: Uno H. et al. (2011) Stat Med 30(10):1105-1117.

uno_td_auc <- function(T, delta, marker, times) {
  # KM of the censoring distribution using the same "nudged" Fine-Gray convention
  # as Python's greenwood._competing._censoring_km:
  #   At each censoring time c, events tied at c are excluded from the risk set
  #   (treated as having left just before c).  This matches the Python implementation.
  delta_int <- as.integer(delta)
  censor_times <- sort(unique(T[delta_int == 0L]))
  g_surv_val <- 1.0
  g_times_vec <- numeric(0)
  g_surv_vec <- numeric(0)
  for (c in censor_times) {
    n_risk <- sum(T > c) + sum(delta_int == 0L & T == c)
    d <- sum(delta_int == 0L & T == c)
    g_surv_val <- g_surv_val * (1.0 - d / n_risk)
    g_times_vec <- c(g_times_vec, c)
    g_surv_vec <- c(g_surv_vec, g_surv_val)
  }

  # G(t-): censoring survival just before t (left-continuous).
  g_left <- function(t_vec) {
    sapply(t_vec, function(t) {
      idx <- which(g_times_vec < t) # strictly less than t
      if (length(idx) == 0L) 1.0 else g_surv_vec[max(idx)]
    })
  }

  sapply(times, function(t) {
    cases <- which(T <= t & delta_int == 1L)
    ctrls <- which(T > t)
    if (length(cases) == 0L || length(ctrls) == 0L) {
      return(NA_real_)
    }

    g_case <- g_left(T[cases])
    w <- ifelse(g_case > 0, 1.0 / g_case^2, 0.0)

    eta_c <- marker[cases]
    eta_k <- marker[ctrls]

    conc_per_case <- vapply(seq_along(cases), function(i) {
      d <- eta_c[i] - eta_k
      sum(d > 0) + 0.5 * sum(d == 0)
    }, numeric(1))

    num <- sum(w * conc_per_case)
    denom <- sum(w) * length(ctrls)
    if (denom == 0) NA_real_ else num / denom
  })
}

# Use the Cox LP (age + sex, Efron) on the lung dataset as the risk marker —
# the same model validated elsewhere in the test suite.
auc_cm <- coxph(Surv(time, status) ~ age + sex, data = lung, ties = "efron")
auc_lp <- unname(predict(auc_cm, type = "lp"))
auc_times <- c(180, 365, 540)
auc_vals <- uno_td_auc(
  T      = lung$time,
  delta  = as.integer(lung$status == 2),
  marker = auc_lp,
  times  = auc_times
)

write_json_fixture(
  list(times = auc_times, auc = auc_vals, marker = auc_lp),
  "td_auc_lung"
)

# -- IPCW concordance index: Uno et al. (2011) ------------------------------------
#
# Uses the same censoring KM convention as Python's _censoring_km (nudged Fine-Gray).
# Marker is the same Cox LP (age + sex, Efron) on lung as the td_auc fixture above.

uno_ipcw_concordance <- function(T, delta, marker, tau) {
  censor_times <- sort(unique(T[delta == 0L]))
  g_surv_val <- 1.0
  g_times_vec <- numeric(0)
  g_surv_vec <- numeric(0)
  for (c_t in censor_times) {
    n_risk <- sum(T > c_t) + sum(delta == 0L & T == c_t)
    d <- sum(delta == 0L & T == c_t)
    g_surv_val <- g_surv_val * (1.0 - d / n_risk)
    g_times_vec <- c(g_times_vec, c_t)
    g_surv_vec <- c(g_surv_vec, g_surv_val)
  }

  g_left <- function(t_vec) {
    sapply(t_vec, function(t) {
      idx <- which(g_times_vec < t)
      if (length(idx) == 0L) 1.0 else g_surv_vec[max(idx)]
    })
  }

  case_mask <- (delta == 1L) & (T <= tau)
  T_case <- T[case_mask]
  eta_case <- marker[case_mask]
  g_case <- g_left(T_case)
  w <- ifelse(g_case > 0, 1.0 / g_case^2, 0.0)

  numerator <- 0.0
  denominator <- 0.0
  for (i in seq_along(T_case)) {
    later <- T > T_case[i]
    n_later <- sum(later)
    if (n_later == 0) next
    conc <- sum(eta_case[i] > marker[later]) + 0.5 * sum(eta_case[i] == marker[later])
    numerator <- numerator + w[i] * conc
    denominator <- denominator + w[i] * n_later
  }
  numerator / denominator
}

ipcw_delta <- as.integer(lung$status == 2)
ipcw_tau_default <- max(lung$time[ipcw_delta == 1L])

write_json_fixture(
  list(
    c_ipcw_default = uno_ipcw_concordance(lung$time, ipcw_delta, auc_lp, ipcw_tau_default),
    c_ipcw_tau365 = uno_ipcw_concordance(lung$time, ipcw_delta, auc_lp, 365.0),
    tau_default = ipcw_tau_default
  ),
  "concordance_ipcw_lung"
)

# -- IPCW concordance standard errors: the infinitesimal jackknife -------------------
#
# Each subject gets a case weight v_k, so a comparable pair (i, j) weighs v_i * v_j times its
# censoring weight, and C(v) is the weighted share of concordant pairs. The standard error is
# sqrt(sum_k (dC / dv_k)^2) at v = 1, with the censoring curve held fixed. The derivatives come
# from central differences, independently of any closed form. With `cause`, the comparable pairs
# also include case i against a subject j with a competing event by T_i, weighted by
# 1 / (G(T_i-) G(T_j-)). G is the censoring curve from any event, as in uno_ipcw_concordance().
ipcw_concordance_weighted <- function(T, status, marker, tau, cause = NULL) {
  any_event <- as.integer(status > 0)
  censor_times <- sort(unique(T[any_event == 0L]))
  g_val <- 1.0
  g_surv_vec <- numeric(length(censor_times))
  for (k in seq_along(censor_times)) {
    c_t <- censor_times[k]
    n_risk <- sum(T > c_t) + sum(any_event == 0L & T == c_t)
    g_val <- g_val * (1.0 - sum(any_event == 0L & T == c_t) / n_risk)
    g_surv_vec[k] <- g_val
  }
  g_left <- function(t_vec) {
    vapply(t_vec, function(t) {
      idx <- which(censor_times < t)
      if (length(idx) == 0L) 1.0 else g_surv_vec[max(idx)]
    }, numeric(1))
  }
  g_all <- g_left(T)
  target <- if (is.null(cause)) 1L else cause
  cases <- which(status == target & T <= tau & g_all > 0)
  competing <- if (is.null(cause)) integer(0) else which(status > 0 & status != cause)
  function(v) {
    num <- 0
    den <- 0
    for (i in cases) {
      score <- function(j) (marker[i] > marker[j]) + 0.5 * (marker[i] == marker[j])
      later <- which(T > T[i])
      w_a <- v[i] * v[later] / g_all[i]^2
      num <- num + sum(w_a * score(later))
      den <- den + sum(w_a)
      b <- competing[T[competing] <= T[i] & g_all[competing] > 0]
      w_b <- v[i] * v[b] / (g_all[i] * g_all[b])
      num <- num + sum(w_b * score(b))
      den <- den + sum(w_b)
    }
    num / den
  }
}

ipcw_concordance_ij <- function(T, status, marker, tau, cause = NULL, h = 1e-6) {
  c_of <- ipcw_concordance_weighted(T, status, marker, tau, cause)
  n <- length(T)
  ones <- rep(1, n)
  infl <- vapply(seq_len(n), function(k) {
    up <- ones
    down <- ones
    up[k] <- 1 + h
    down[k] <- 1 - h
    (c_of(up) - c_of(down)) / (2 * h)
  }, numeric(1))
  list(estimate = c_of(ones), se = sqrt(sum(infl^2)))
}

# The difference of two markers' concordances and its infinitesimal-jackknife standard error, from
# the central differences of the difference.
ipcw_concordance_compare_ij <- function(T, status, marker_a, marker_b, tau, cause = NULL,
                                        h = 1e-6) {
  c_a <- ipcw_concordance_weighted(T, status, marker_a, tau, cause)
  c_b <- ipcw_concordance_weighted(T, status, marker_b, tau, cause)
  d_of <- function(v) c_a(v) - c_b(v)
  n <- length(T)
  ones <- rep(1, n)
  infl <- vapply(seq_len(n), function(k) {
    up <- ones
    down <- ones
    up[k] <- 1 + h
    down[k] <- 1 - h
    (d_of(up) - d_of(down)) / (2 * h)
  }, numeric(1))
  list(difference = d_of(ones), se = sqrt(sum(infl^2)))
}

conc_ci_lung_default <- ipcw_concordance_ij(lung$time, ipcw_delta, auc_lp, ipcw_tau_default)
conc_ci_lung_365 <- ipcw_concordance_ij(lung$time, ipcw_delta, auc_lp, 365)
conc_ci_mgus2 <- ipcw_concordance_ij(mg$etime, mg$event, mg$age, max(mg$etime[mg$event == 1]),
  cause = 1L
)
# The age + sex linear predictor against age alone.
conc_compare_lung <- ipcw_concordance_compare_ij(lung$time, ipcw_delta, auc_lp, lung$age,
  ipcw_tau_default
)
conc_compare_mgus2 <- ipcw_concordance_compare_ij(mg$etime, mg$event, mg$age,
  as.integer(mg$sex == "M"),
  max(mg$etime[mg$event == 1]),
  cause = 1L
)
write_json_fixture(
  list(
    lung_default = conc_ci_lung_default,
    lung_tau365 = conc_ci_lung_365,
    mgus2_pcm_age = conc_ci_mgus2,
    compare_lung_lp_age = conc_compare_lung,
    compare_mgus2_age_sex = conc_compare_mgus2
  ),
  "concordance_ci_ij"
)

# -- Cox residual diagnostics (Breslow ties) --------------------------------------

cox_residuals_breslow_fixture <- function() {
  cm <- coxph(Surv(time, status) ~ age + sex, data = lung, ties = "breslow")
  mart <- residuals(cm, "martingale")
  dev <- residuals(cm, "deviance")
  score <- residuals(cm, "score")
  dfb <- residuals(cm, "dfbeta")
  dfbs <- residuals(cm, "dfbetas")
  sch <- residuals(cm, "schoenfeld")

  # Scaled Schoenfeld: D * var(beta) %*% schoenfeld + beta (Grambsch-Therneau 1994)
  ndead <- nrow(sch)
  ssch <- sch %*% cm$var * ndead + rep(cm$coefficients, each = ndead)

  # Event times for scaled Schoenfeld (one per event, in order)
  event_mask <- lung$status == 2
  event_times <- sort(lung$time[event_mask])

  # Leverage (hat-matrix diagonal): h_i = L_i' V L_i where L is the score residual
  V <- cm$var
  leverage <- rowSums((score %*% V) * score)

  list(
    martingale = unname(mart),
    deviance = unname(dev),
    score_age = unname(score[, 1]),
    score_sex = unname(score[, 2]),
    dfbeta_age = unname(dfb[, 1]),
    dfbeta_sex = unname(dfb[, 2]),
    dfbetas_age = unname(dfbs[, 1]),
    dfbetas_sex = unname(dfbs[, 2]),
    leverage = unname(leverage),
    scaledsch_age = unname(ssch[, 1]),
    scaledsch_sex = unname(ssch[, 2]),
    scaledsch_times = unname(event_times)
  )
}
write_json_fixture(cox_residuals_breslow_fixture(), "cox_residuals_breslow")

# Conditional-after survival CIs via survfit(start.time=).
cox_conditional_ci_fixture <- function() {
  cm <- coxph(Surv(time, status) ~ age + sex, data = lung, ties = "breslow")
  nd <- data.frame(age = c(50, 70), sex = c(1, 2))
  start_time <- 180
  sf <- survfit(cm, newdata = nd, start.time = start_time)
  times <- c(270, 365, 540, 730)
  i <- findInterval(times, sf$time)
  list(
    newdata_age = nd$age,
    newdata_sex = nd$sex,
    start_time = start_time,
    times = times,
    surv = list(subj1 = sf$surv[i, 1], subj2 = sf$surv[i, 2]),
    lower = list(subj1 = sf$lower[i, 1], subj2 = sf$lower[i, 2]),
    upper = list(subj1 = sf$upper[i, 1], subj2 = sf$upper[i, 2]),
    se_chaz = list(subj1 = sf$std.chaz[i, 1], subj2 = sf$std.chaz[i, 2])
  )
}
write_json_fixture(cox_conditional_ci_fixture(), "cox_conditional_ci")

# -- Three-parameter (threshold) Weibull via fitdistrplus --------------------------
#
# Validates AFT(dist="weibull", threshold=True)'s location/threshold reparameterization and
# likelihood against an independently-implemented three-parameter Weibull MLE fit
# (fitdistrplus::fitdist with custom dweibull3/pweibull3 density/CDF). fitdistrplus in this
# environment does not expose a maximum-product-of-spacings method (no "mps" method and no
# "MPS" gof option in mgedist), so method="mps" is validated only by internal consistency
# properties in the Python test suite, not against this fixture.
if (requireNamespace("fitdistrplus", quietly = TRUE)) {
  dweibull3 <- function(x, shape, scale, thres) dweibull(x - thres, shape, scale)
  pweibull3 <- function(q, shape, scale, thres) pweibull(q - thres, shape, scale)

  set.seed(7)
  gamma_true <- 5
  shape_true <- 1.8
  scale_true <- 10
  weibull3_data <- gamma_true + rweibull(200, shape = shape_true, scale = scale_true)

  fit_mle <- fitdistrplus::fitdist(
    weibull3_data, "weibull3",
    method = "mle",
    start = list(shape = 1, scale = median(weibull3_data), thres = min(weibull3_data) * 0.5),
    lower = c(1e-6, 1e-6, 0), upper = c(Inf, Inf, min(weibull3_data) * 0.999)
  )
  write_json_fixture(
    list(
      data = weibull3_data,
      shape = unname(fit_mle$estimate["shape"]),
      scale = unname(fit_mle$estimate["scale"]),
      thres = unname(fit_mle$estimate["thres"]),
      loglik = fit_mle$loglik
    ),
    "aft_threshold_weibull3"
  )
  cat("Threshold-Weibull fixture written (fitdistrplus available)\n")
} else {
  cat("fitdistrplus not installed; skipping threshold-Weibull fixture\n")
}

# The versions the fixtures were generated with, for reviewing drift when they're regenerated. The
# packages are the ones the generate_*_fixture*.R scripts use too, so run them all together.
fixture_packages <- c("survival", "cmprsk", "fitdistrplus", "flexsurv", "numDeriv", "smcure")
fixture_versions <- lapply(fixture_packages, function(pkg) {
  if (requireNamespace(pkg, quietly = TRUE)) as.character(utils::packageVersion(pkg)) else NULL
})
names(fixture_versions) <- fixture_packages
write_json_fixture(
  list(
    r_version = R.version.string,
    packages = fixture_versions[!vapply(fixture_versions, is.null, logical(1))],
    generated_by = "scripts/regenerate_r_fixtures.R and scripts/generate_*_fixture*.R"
  ),
  "metadata"
)

cat("done\n")
