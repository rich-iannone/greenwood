#!/usr/bin/env Rscript
# Generate the R-parity fixture for Cox models of recurrent events, fit to the bladder cancer data
# with survival's coxph() and a robust variance clustered on the patient. The four models are:
#   * ag: Andersen-Gill, Surv(start, stop, event) on bladder2, with one baseline hazard.
#   * pwp_tt: Prentice-Williams-Peterson total time, the same with strata(enum), so the k-th
#     recurrence has its own baseline hazard and only those with k - 1 recurrences are at risk.
#   * pwp_gt: Prentice-Williams-Peterson gap time, Surv(stop - start, event) on bladder2 with
#     strata(enum), so the clock restarts at each recurrence.
#   * wlw: Wei-Lin-Weissfeld marginal model, Surv(stop, event) on bladder (four rows per patient,
#     one for each of the first four recurrences) with strata(enum).
#
# The datasets are the bundled ones of python/greenwood/data/ and r/data/ (see
# scripts/export_datasets.R), checked here to hold the same values as survival's copies.
#
# Run from the repo root:
#   Rscript scripts/generate_recurrent_events_fixtures.R

suppressPackageStartupMessages(library(survival))
if (!requireNamespace("jsonlite", quietly = TRUE)) {
  stop("jsonlite is required: install.packages('jsonlite')")
}

out_dir <- file.path("fixtures", "r")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

write_json_fixture <- function(obj, name) {
  path <- file.path(out_dir, paste0(name, ".json"))
  jsonlite::write_json(obj, path, auto_unbox = TRUE, digits = NA, pretty = TRUE)
  cat(sprintf("wrote %s\n", path))
}

bundled <- function(name) {
  path <- file.path("python", "greenwood", "data", paste0(name, ".csv.gz"))
  utils::read.csv(gzfile(path))
}

data(cancer, package = "survival")
for (name in c("bladder", "bladder2")) {
  ours <- bundled(name)
  theirs <- get(name)
  stopifnot(
    identical(names(ours), names(theirs)),
    isTRUE(all.equal(lapply(ours, as.numeric), lapply(theirs, as.numeric), check.attributes = FALSE))
  )
}

gap <- bladder2
gap$gtime <- gap$stop - gap$start

case <- function(fit) {
  list(
    terms = names(coef(fit)),
    coef = unname(coef(fit)),
    robust_se = unname(sqrt(diag(fit$var))),
    naive_se = unname(sqrt(diag(fit$naive.var))),
    vcov = unname(fit$var),
    loglik = unname(fit$loglik),
    n = fit$n,
    n_event = fit$nevent
  )
}

write_json_fixture(
  list(
    ag = case(coxph(Surv(start, stop, event) ~ rx + number + size, data = bladder2, cluster = id)),
    pwp_tt = case(coxph(
      Surv(start, stop, event) ~ rx + number + size + strata(enum),
      data = bladder2, cluster = id
    )),
    pwp_gt = case(coxph(
      Surv(gtime, event) ~ rx + number + size + strata(enum),
      data = gap, cluster = id
    )),
    wlw = case(coxph(
      Surv(stop, event) ~ rx + number + size + strata(enum),
      data = bladder, cluster = id
    ))
  ),
  "cox_recurrent_bladder"
)
