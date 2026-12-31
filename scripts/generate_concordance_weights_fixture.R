#!/usr/bin/env Rscript
# Generate the R-parity fixture for Harrell's concordance with case weights.
#
# The scores are a Cox linear predictor on lung (age and sex) and sex alone, which ties most pairs.
# Each is scored under integer weights, non-integer weights, and weights with some zeros (for the
# R package, whose weights may be 0). survival's concordance() counts a pair as the product of its
# two weights. With reverse = TRUE a higher score means an earlier event, as in
# concordance_index().
#
# Run from the repo root:
#   Rscript scripts/generate_concordance_weights_fixture.R

suppressPackageStartupMessages({
  library(survival)
  if (!requireNamespace("jsonlite", quietly = TRUE)) {
    stop("jsonlite is required: install.packages('jsonlite')")
  }
})

out_dir <- file.path("fixtures", "r")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

write_json_fixture <- function(obj, name) {
  path <- file.path(out_dir, paste0(name, ".json"))
  jsonlite::write_json(obj, path, auto_unbox = TRUE, digits = NA, pretty = TRUE)
  cat(sprintf("wrote %s\n", path))
}

n <- nrow(lung)
row <- seq_len(n)
time <- lung$time
status <- as.numeric(lung$status == 2)
lp <- unname(predict(coxph(Surv(time, status) ~ age + sex, data = lung)))
scores <- list(lp = lp, sex = as.numeric(lung$sex))
weights <- list(
  integer = 1 + row %% 3,
  fractional = 0.25 + (row %% 7) / 4,
  with_zeros = ifelse(row %% 5 == 0, 0, 1 + (row %% 4) / 2)
)

concordance_of <- function(score, w) {
  fit <- concordance(Surv(time, status) ~ score, weights = w, reverse = TRUE)
  unname(fit$concordance)
}

cases <- list()
for (s in names(scores)) {
  cases[[s]] <- list(unweighted = concordance_of(scores[[s]], rep(1, n)))
  for (w in names(weights)) {
    cases[[s]][[w]] <- concordance_of(scores[[s]], weights[[w]])
  }
}

write_json_fixture(
  list(
    time = time,
    status = status,
    scores = scores,
    weights = weights,
    concordance = cases
  ),
  "concordance_weights_lung"
)
