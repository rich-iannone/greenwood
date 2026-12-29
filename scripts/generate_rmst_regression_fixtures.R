#!/usr/bin/env Rscript
# Generate the R-parity fixture for restricted mean survival time (RMST) regression, which models
# the mean of min(T, tau) given covariates, with an identity or a log link.
#
# Two methods are covered:
#   * Inverse probability of censoring weighting (IPCW), from survRM2's rmst2() with covariates
#     (Tian, Zhao, and Wei, 2014). The censoring distribution is the Kaplan-Meier curve of the
#     censoring times within each arm, and the standard errors are the sandwich ones with the
#     influence of the estimated censoring curve. rmst2() reports the difference of RMST (identity
#     link), the ratio of RMST (log link), and the ratio of restricted mean time lost (RMTL, log
#     link). The CAMIS project reports that SAS PROC RMSTREG with method=ipcw(strata=arm) gives the
#     same values.
#   * Pseudo-values, from survival's pseudo() (infinitesimal jackknife pseudo-values of the
#     Kaplan-Meier RMST), regressed with geepack's geeglm() under an independence working
#     correlation, which gives the robust (sandwich) standard errors.
#
# rmst2() only handles two arms. The IPCW fits with one censoring curve for everyone use the same
# estimator with a single group. They're computed here by survRM2's own steps (copied from
# survRM2:::rmst2reg into ipcw_fit() below), which are checked to reproduce rmst2() when the groups
# are the two arms. The one change is a tighter tolerance for the log-link glm() fits, which stop
# at glm()'s default tolerance in rmst2(), about 1e-7 short of the solution on the veteran data.
#
# The cases are:
#   * camis: lung, with the CAMIS project's treatment (the first 158 rows are "Active", the last
#     70 "Placebo"), adjusted for sex (male = 1) and age, at tau = 350. The published IPCW
#     difference model is an intercept of 380.8065, an arm effect of -9.8835, sex -54.2552, and age
#     -1.3874.
#   * veteran: trt (1 for standard, 2 for test), karno, and age, at tau = 400. It has tied times.
#
# Run from the repo root:
#   Rscript scripts/generate_rmst_regression_fixtures.R

suppressPackageStartupMessages({
  library(survival)
  for (pkg in c("jsonlite", "survRM2", "geepack")) {
    if (!requireNamespace(pkg, quietly = TRUE)) {
      stop(sprintf("%s is required: install.packages('%s')", pkg, pkg))
    }
  }
})

out_dir <- file.path("fixtures", "r")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

write_json_fixture <- function(obj, name) {
  path <- file.path(out_dir, paste0(name, ".json"))
  jsonlite::write_json(obj, path, auto_unbox = TRUE, digits = NA, pretty = TRUE)
  cat(sprintf("wrote %s\n", path))
}

# The coefficient table as a list, from estimates and standard errors.
coef_table <- function(terms, coef, se) {
  z <- coef / se
  q <- qnorm(0.975)
  list(
    terms = terms,
    coef = unname(coef),
    std_error = unname(se),
    statistic = unname(z),
    p_value = unname(2 * pnorm(-abs(z))),
    conf_low = unname(coef - q * se),
    conf_high = unname(coef + q * se)
  )
}

# survRM2's IPCW regression with censoring groups `group` (any number of them). The steps are
# those of survRM2:::rmst2reg (version 1.0-5), which takes the groups to be its two arms.
ipcw_fit <- function(y, delta, x, group, tau, type) {
  x <- cbind(1, x)
  p <- ncol(x)
  y0 <- pmin(y, tau)
  d0 <- delta
  d0[y0 == tau] <- 1
  pieces <- lapply(split(seq_along(y0), group), function(rows) {
    id <- rows[order(y0[rows])]
    fitc <- survRM2:::func_surv(y0[id], 1 - d0[id])
    list(id = id, weights = d0[id] / rep(fitc$surv, table(y0[id])))
  })
  ids <- unlist(lapply(pieces, `[[`, "id"), use.names = FALSE)
  weights <- unlist(lapply(pieces, `[[`, "weights"), use.names = FALSE)
  response <- if (type == "lossratio") tau - y0[ids] else y0[ids]
  xs <- x[ids, , drop = FALSE]
  beta <- if (type == "difference") {
    lm(response ~ xs - 1, weights = weights)$coef
  } else {
    glm(response ~ xs - 1, family = "quasipoisson", weights = weights,
      control = glm.control(epsilon = 1e-14, maxit = 100)
    )$coef
  }
  gamma <- matrix(0, p, p)
  for (piece in pieces) {
    yy <- y0[piece$id]
    dd <- d0[piece$id]
    xx <- x[piece$id, , drop = FALSE]
    resp <- if (type == "lossratio") tau - yy else yy
    fitted <- as.vector(xx %*% beta)
    if (type != "difference") fitted <- exp(fitted)
    score <- xx * piece$weights * (resp - fitted)
    m <- length(yy)
    tab_y <- table(yy)
    pos <- rep((m + 1) - as.vector(rev(cumsum(rev(tab_y)))), tab_y)
    loc <- m + 1 - pos
    forward <- rep(as.vector(cumsum(tab_y)), tab_y)
    tab <- apply(score, 2, function(s) rev(cumsum(rev(s)))[pos])
    tab <- matrix(tab, ncol = p)
    kappa2 <- tab * (1 - dd) / loc
    kappa3 <- matrix(apply(kappa2 / loc, 2, cumsum), ncol = p)[forward, , drop = FALSE]
    kappa <- score + kappa2 - kappa3
    gamma <- gamma + crossprod(kappa)
  }
  a <- if (type == "difference") crossprod(x) else crossprod(x * exp(as.vector(x %*% beta)), x)
  var <- solve(a) %*% gamma %*% solve(a)
  list(coef = unname(beta), var = unname(var), weights = weights[order(ids)])
}

ipcw_cases <- function(y, delta, x, arm, tau, terms) {
  types <- c(difference = "rmst_identity", ratio = "rmst_log", lossratio = "rmtl_log")
  out <- list()
  for (type in names(types)) {
    r <- survRM2:::rmst2reg(y, delta, x, arm, tau, type = type)
    mine <- ipcw_fit(y, delta, x, arm, tau, type)
    stopifnot(
      isTRUE(all.equal(unname(r[, "coef"]), mine$coef, tolerance = 1e-6)),
      isTRUE(all.equal(unname(r[, "se(coef)"]), sqrt(diag(mine$var)), tolerance = 1e-6))
    )
    case <- coef_table(terms, mine$coef, sqrt(diag(mine$var)))
    case$vcov <- mine$var
    case$weights <- mine$weights
    pooled <- ipcw_fit(y, delta, x, rep(1, length(y)), tau, type)
    single <- coef_table(terms, pooled$coef, sqrt(diag(pooled$var)))
    single$vcov <- pooled$var
    single$weights <- pooled$weights
    out[[types[[type]]]] <- list(by_arm = case, pooled = single)
  }
  out
}

pseudo_cases <- function(data, formula, tau, terms) {
  data$id <- seq_len(nrow(data))
  # pseudo() rebuilds the model frame from the call, so the data goes into the call itself.
  km <- eval(bquote(survfit(Surv(time, event) ~ 1, data = .(data), id = id)))
  data$pseudo <- pseudo(km, times = tau, type = "rmst")
  data$loss <- tau - data$pseudo
  rhs <- deparse(formula[[2L]])
  fit_gee <- function(response, link) {
    f <- as.formula(paste(response, "~", rhs))
    # A pseudo-value can fall outside [0, tau], so the fits start from the mean. The default
    # tolerance stops the log-link fits early, so it's tightened.
    data$start <- mean(data[[response]])
    g <- geepack::geeglm(f, id = id, data = data, corstr = "independence",
      family = gaussian(link = link), mustart = start,
      control = geepack::geese.control(epsilon = 1e-14, maxit = 200)
    )
    case <- coef_table(terms, coef(g), sqrt(diag(g$geese$vbeta)))
    case$vcov <- unname(g$geese$vbeta)
    case
  }
  list(
    pseudo_values = unname(data$pseudo),
    rmst = unname(summary(km, rmean = tau)$table[["rmean"]]),
    rmst_identity = fit_gee("pseudo", "identity"),
    rmst_log = fit_gee("pseudo", "log"),
    rmtl_identity = fit_gee("loss", "identity"),
    rmtl_log = fit_gee("loss", "log")
  )
}

# -- camis -----------------------------------------------------------------------------------------

camis <- data.frame(
  time = lung$time,
  event = as.integer(lung$status == 2),
  trt = rep(c(1L, 0L), c(158L, 70L)),
  sex_male = as.integer(lung$sex == 1),
  age = lung$age
)
camis_x <- as.matrix(camis[c("trt", "sex_male", "age")])
camis_terms <- c("(Intercept)", "trt", "sex_male", "age")
camis_ipcw <- ipcw_cases(camis$time, camis$event, camis_x, camis$trt, 350, camis_terms)
stopifnot(
  abs(camis_ipcw$rmst_identity$by_arm$coef[1] - 380.8065) < 5e-5,
  abs(camis_ipcw$rmst_identity$by_arm$coef[2] - -9.8835) < 5e-5,
  abs(camis_ipcw$rmst_identity$by_arm$coef[3] - -54.2552) < 5e-5,
  abs(camis_ipcw$rmst_identity$by_arm$coef[4] - -1.3874) < 5e-5
)
camis_pseudo <- pseudo_cases(camis, ~ trt + sex_male + age, 350, camis_terms)

# -- veteran ---------------------------------------------------------------------------------------

vet <- data.frame(
  time = veteran$time,
  event = veteran$status,
  trt = as.integer(veteran$trt == 2),
  karno = veteran$karno,
  age = veteran$age
)
vet_x <- as.matrix(vet[c("trt", "karno", "age")])
vet_terms <- c("(Intercept)", "trt", "karno", "age")
vet_ipcw <- ipcw_cases(vet$time, vet$event, vet_x, vet$trt, 400, vet_terms)
vet_pseudo <- pseudo_cases(vet, ~ trt + karno + age, 400, vet_terms)

write_json_fixture(
  list(
    camis_data = as.list(camis),
    camis = list(tau = 350, ipcw = camis_ipcw, pseudo = camis_pseudo),
    veteran_data = as.list(vet),
    veteran = list(tau = 400, ipcw = vet_ipcw, pseudo = vet_pseudo)
  ),
  "rmst_regression"
)
