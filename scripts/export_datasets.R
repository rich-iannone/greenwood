#!/usr/bin/env Rscript
# Export the bundled datasets for the Python package.
#
# These back the R-parity harness and the docs examples. Run from the repo root:
#   Rscript scripts/export_datasets.R
#
# Outputs gzipped CSVs into python/greenwood/data/, with levels.json recording the levels of each
# factor column so load_dataset() can give them back as categoricals. Provenance: survival for
# lung, veteran, ovarian, pbc, pbcseq, colon, mgus2, bladder, and bladder2, smcure for e1684, and
# survival's survexp.us (the US life tables) for us_mortality.

suppressPackageStartupMessages(library(survival))
if (!requireNamespace("smcure", quietly = TRUE)) {
  stop("smcure is required for e1684: install.packages('smcure')")
}
if (!requireNamespace("jsonlite", quietly = TRUE)) {
  stop("jsonlite is required: install.packages('jsonlite')")
}

out_dir <- Sys.getenv("GREENWOOD_DATA_DIR", file.path("python", "greenwood", "data"))
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

levels_of <- list()

# `exact = TRUE` writes doubles with 17 significant digits, so they read back exactly.
write_gz <- function(df, name, exact = FALSE) {
  path <- file.path(out_dir, paste0(name, ".csv.gz"))
  con <- gzfile(path, "wt")
  quote <- TRUE
  if (exact) {
    doubles <- vapply(df, is.double, logical(1))
    df[doubles] <- lapply(df[doubles], function(x) ifelse(is.na(x), NA, sprintf("%.17g", x)))
    quote <- which(!doubles)
  }
  utils::write.csv(df, con, row.names = FALSE, na = "", quote = quote)
  close(con)
  factors <- names(df)[vapply(df, is.factor, logical(1))]
  if (length(factors) > 0L) {
    levels_of[[name]] <<- stats::setNames(lapply(factors, function(f) levels(df[[f]])), factors)
  }
  cat(sprintf("wrote %-28s %d x %d\n", path, nrow(df), ncol(df)))
}

# Provides lung, veteran, ovarian, pbc, pbcseq, colon, mgus2, bladder, and bladder2.
data(cancer, package = "survival")
write_gz(lung, "lung")
write_gz(veteran, "veteran")
write_gz(ovarian, "ovarian")
write_gz(pbc, "pbc")
write_gz(pbcseq, "pbcseq")
write_gz(colon, "colon")
write_gz(mgus2, "mgus2")
write_gz(bladder, "bladder")
write_gz(bladder2, "bladder2")

# Without the one row that is missing AGE and SEX.
data(e1684, package = "smcure", envir = environment())
write_gz(e1684[stats::complete.cases(e1684), ], "e1684")

# The US population's death rates per person-year by single year of age (0 to 109), sex, and
# calendar year (1940 to 2020): survexp.us's daily hazards times 365.25.
us <- survival::survexp.us
us_mortality <- expand.grid(
  age = 0:109, sex = c("female", "male"), year = 1940:2020, stringsAsFactors = FALSE
)
us_mortality$rate <- 365.25 * us[cbind(
  us_mortality$age + 1L, match(us_mortality$sex, dimnames(us)[[2]]), us_mortality$year - 1939L
)]
write_gz(us_mortality[c("year", "sex", "age", "rate")], "us_mortality", exact = TRUE)

levels_path <- file.path(out_dir, "levels.json")
writeLines(jsonlite::toJSON(levels_of, pretty = TRUE, auto_unbox = FALSE), levels_path)
cat(sprintf("wrote %s\n", levels_path))

cat("done\n")
