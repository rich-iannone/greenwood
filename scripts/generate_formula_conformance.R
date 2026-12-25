#!/usr/bin/env Rscript
# Generate the formula response conformance fixtures from R.
#
# A formula's left-hand side, such as `Surv(time, status == 2)`, is evaluated against the data
# frame given to a fit. In R that's the language itself. Greenwood's Python side parses the same
# text and evaluates it on the frame's own backend (`Outcome.from_formula(...).bind(data)`). Each
# case records a left-hand side, the columns it's evaluated against, and what R's model frame gave
# for the response (the `Surv` matrix columns, type, and states) or the error it raised, along with
# any warnings. The Python suite (python/tests/test_formula_conformance.py) and the R package
# (r/tests/testthat/test-formula-conformance.R) both replay every case. See spec/formula.md.
#
# Run from the repo root:
#
#   Rscript scripts/generate_formula_conformance.R
#
# Writes JSON into spec/conformance/formula/. Encoding conventions match
# scripts/generate_surv_conformance.R: numeric missing values are "NA" and "NaN", infinities are
# "Inf" and "-Inf", character and logical missing values are null, and every column is wrapped as
# {"r_type": ..., "values": ...}.

suppressPackageStartupMessages({
  for (pkg in c("jsonlite", "survival")) {
    if (!requireNamespace(pkg, quietly = TRUE)) {
      stop(sprintf("%s is required: install.packages('%s')", pkg, pkg))
    }
  }
})

# `factor()` sorts text levels in the collation order of the locale. The C locale sorts by code
# point, as the Python package does.
invisible(Sys.setlocale("LC_COLLATE", "C"))

out_dir <- file.path("spec", "conformance", "formula")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

u <- jsonlite::unbox

enc_chr <- function(x) {
  lapply(as.character(x), function(v) if (is.na(v)) NULL else u(v))
}

enc_lgl <- function(x) {
  lapply(x, function(v) if (is.na(v)) NULL else u(v))
}

enc_input <- function(x) {
  if (is.factor(x)) {
    return(list(r_type = u("factor"), values = enc_chr(x), levels = enc_chr(levels(x))))
  }
  values <- switch(
    typeof(x),
    double = x,
    integer = x,
    logical = enc_lgl(x),
    character = enc_chr(x),
    stop(sprintf("Unsupported input type: %s", typeof(x)))
  )
  list(r_type = u(typeof(x)), values = values)
}

describe_surv <- function(s) {
  m <- unclass(s)
  columns <- lapply(seq_len(ncol(m)), function(j) unname(m[, j]))
  names(columns) <- colnames(m)
  states <- attr(s, "states")
  list(
    ok = u(TRUE),
    type = u(attr(s, "type")),
    states = if (is.null(states)) NULL else enc_chr(states),
    columns = columns
  )
}

# The response of `formula ~ 1` in a model frame of `data`, keeping the rows with missing values
# (as `Outcome.bind()` does).
evaluate_response <- function(formula, data) {
  env <- new.env()
  env$Surv <- survival::Surv
  frame <- stats::model.frame(
    stats::as.formula(paste(formula, "~ 1"), env = env),
    data = data,
    na.action = stats::na.pass
  )
  stats::model.response(frame)
}

# The columns of the data are the named arguments in `...`. The dotted names of the other
# arguments keep a column such as `d` from partially matching one of them.
case <- function(.id, .description, .formula, ...) {
  columns <- list(...)
  data <- as.data.frame(columns, check.names = FALSE, stringsAsFactors = FALSE)
  warnings <- character()
  result <- withCallingHandlers(
    tryCatch(
      describe_surv(evaluate_response(.formula, data)),
      error = function(e) list(ok = u(FALSE), message = u(conditionMessage(e)))
    ),
    warning = function(w) {
      warnings <<- c(warnings, conditionMessage(w))
      invokeRestart("muffleWarning")
    }
  )
  result$warnings <- warnings
  list(
    id = u(.id),
    description = u(.description),
    formula = u(.formula),
    data = lapply(columns, enc_input),
    result = result
  )
}

time <- c(5, 6, 7, 8)

cases <- list(
  # -- comparisons ---------------------------------------------------------------------------
  case(
    "eq_missing",
    "A comparison with a missing value is missing.",
    "Surv(time, status == 2)",
    time = time, status = c(1, 2, NA, 2)
  ),
  case(
    "eq_nan",
    "NaN compared with anything is missing too.",
    "Surv(time, status == 2)",
    time = time, status = c(1, 2, NaN, 2)
  ),
  case(
    "ne_missing",
    "`!=` keeps the missing values.",
    "Surv(time, status != 0)",
    time = time, status = c(0, 1, NA, 2)
  ),
  case(
    "eq_text_column",
    "A text column compared with a string.",
    "Surv(time, outcome == \"dead\")",
    time = time, outcome = c("dead", "alive", NA, "dead")
  ),
  case(
    "eq_factor_column",
    "A factor compares by its labels.",
    "Surv(time, cause != \"censor\")",
    time = time,
    cause = factor(c("pcm", "censor", "death", NA), levels = c("censor", "pcm", "death"))
  ),
  case(
    "eq_number_column_string_literal",
    "A number compared with a string is compared as text.",
    "Surv(time, status == \"2\")",
    time = time, status = c(1, 2, 2, NA)
  ),
  case(
    "eq_text_column_number_literal",
    "A string compared with a number is compared as text, so \"1.0\" and \"01\" aren't 1.",
    "Surv(time, code == 1)",
    time = time, code = c("1", "2", "1.0", "01")
  ),
  case(
    "eq_number_as_text_scientific",
    "As text, 100000 is \"1e+05\", R's shorter form.",
    "Surv(time, size == \"1e+05\")",
    time = time, size = c(1e5, 123456, 2, NA)
  ),
  case(
    "eq_number_as_text_fixed",
    "So 100000 doesn't equal \"100000\", but 123456 equals \"123456\".",
    "Surv(time, size %in% c(\"100000\", \"123456\"))",
    time = time, size = c(1e5, 123456, 2, NA)
  ),
  case(
    "eq_number_as_text_digits",
    "As text, a number has 15 significant digits, so 0.1 + 0.2 is \"0.3\".",
    "Surv(time, x == \"0.3\")",
    time = time, x = c(0.1 + 0.2, 0.3, 1 / 3, 0.03)
  ),
  case(
    "eq_number_as_text_small",
    "As text, 0.0001 is \"1e-04\" and 0.001 is \"0.001\".",
    "Surv(time, x %in% c(\"1e-04\", \"0.001\"))",
    time = time, x = c(0.0001, 0.001, 0.01, 1e-10)
  ),
  case(
    "eq_integer_as_text",
    "An integer as text is never in scientific form.",
    "Surv(time, size == \"100000\")",
    time = time, size = c(100000L, 2L, NA, 100000L)
  ),

  # -- membership ----------------------------------------------------------------------------
  case(
    "in_missing",
    "A missing value is not %in% a set without NA, so it's FALSE, not NA.",
    "Surv(time, status %in% c(1, 2))",
    time = time, status = c(0, 1, 2, NA)
  ),
  case(
    "in_range",
    "An integer range is a set.",
    "Surv(time, status %in% 1:2)",
    time = time, status = c(0, 1, 2, 3)
  ),
  case(
    "in_negative_range",
    "A range can start below zero.",
    "Surv(time, status %in% -1:0)",
    time = time, status = c(-1, 0, 1, 2)
  ),
  case(
    "in_text",
    "A text column in a set of strings.",
    "Surv(time, cause %in% c(\"pcm\", \"death\"))",
    time = time, cause = c("pcm", "censor", NA, "death")
  ),
  case(
    "in_text_column_numbers",
    "A text column in a set of numbers is matched as text.",
    "Surv(time, code %in% c(1, 2))",
    time = time, code = c("1", "2", "3", NA)
  ),

  # -- factor() -------------------------------------------------------------------------------
  case(
    "factor_levels_labels",
    "Codes with labels give a multi-state status. The first label means censored.",
    "Surv(time, factor(code, 0:2, c(\"censor\", \"pcm\", \"death\")))",
    time = c(5, 6, 7, 8, 9), code = c(0, 1, 2, 1, NA)
  ),
  case(
    "factor_named_arguments",
    "The levels and labels can be named.",
    "Surv(time, factor(code, labels = c(\"censor\", \"pcm\", \"death\"), levels = c(0, 1, 2)))",
    time = time, code = c(0, 1, 2, 1)
  ),
  case(
    "factor_merged_labels",
    "Repeated labels merge their levels.",
    "Surv(time, factor(code, 0:3, c(\"censor\", \"pcm\", \"death\", \"censor\")))",
    time = time, code = c(0, 1, 2, 3)
  ),
  case(
    "factor_outside_levels",
    "A value that isn't one of the levels is missing.",
    "Surv(time, factor(code, 0:1, c(\"censor\", \"pcm\")))",
    time = time, code = c(0, 1, 2, 1)
  ),
  case(
    "factor_duplicated_levels",
    "Duplicated levels without labels are an error.",
    "Surv(time, factor(code, c(0, 1, 1)))",
    time = time, code = c(0, 1, 1, 0)
  ),
  case(
    "factor_duplicated_levels_labels",
    "With labels, a value takes the label of the first level it matches.",
    "Surv(time, factor(code, c(0, 1, 1), c(\"a\", \"b\", \"c\")))",
    time = time, code = c(0, 1, 1, 0)
  ),
  case(
    "factor_duplicated_levels_single_label",
    "With a single label, the numbered labels are distinct.",
    "Surv(time, factor(code, c(0, 1, 1), \"s\"))",
    time = time, code = c(0, 1, 1, 0)
  ),
  case(
    "factor_levels_as_text",
    "Values and levels are matched as text, so 0.1 + 0.2 matches the level 0.3.",
    "Surv(time, factor(x, c(0, 0.3), c(\"censor\", \"event\")))",
    time = time, x = c(0, 0.1 + 0.2, 0.3, 1 / 3)
  ),
  case(
    "factor_label_count",
    "Too few labels is an error.",
    "Surv(time, factor(code, 0:2, c(\"censor\", \"pcm\")))",
    time = time, code = c(0, 1, 2, 1)
  ),
  case(
    "factor_single_label",
    "A single label is numbered for each level.",
    "Surv(time, factor(code, 0:2, \"s\"))",
    time = time, code = c(0, 1, 2, 1)
  ),
  case(
    "factor_numeric_labels",
    "Numeric labels are used as text.",
    "Surv(time, factor(code, 0:2, c(10, 20, 1e5)))",
    time = time, code = c(0, 1, 2, 1)
  ),
  case(
    "factor_levels_only",
    "Levels without labels are labelled by their values, in the order given.",
    "Surv(time, factor(code, c(0, 2, 1)))",
    time = time, code = c(0, 1, 2, 1)
  ),
  case(
    "factor_default_numbers",
    "Without levels, the levels are the sorted distinct values.",
    "Surv(time, factor(code))",
    time = c(5, 6, 7, 8, 9), code = c(2, 0, 10, 0, NA)
  ),
  case(
    "factor_default_numbers_as_text",
    "A number's label is its text form.",
    "Surv(time, factor(size))",
    time = time, size = c(0, 1e5, 0.5, 1e5)
  ),
  case(
    "factor_default_text",
    "Text levels sort by code point (in the C locale).",
    "Surv(time, factor(outcome))",
    time = time, outcome = c("b", "A", "a", "A")
  ),
  case(
    "factor_default_logical",
    "A logical column's levels are FALSE and TRUE.",
    "Surv(time, factor(dead))",
    time = time, dead = c(TRUE, FALSE, NA, TRUE)
  ),
  case(
    "factor_default_factor_column",
    "A factor keeps its own level order.",
    "Surv(time, factor(cause))",
    time = time,
    cause = factor(c("pcm", "censor", "death", "pcm"), levels = c("censor", "pcm", "death"))
  ),
  case(
    "factor_default_drops_unused",
    "A factor's unused levels are dropped.",
    "Surv(time, factor(cause))",
    time = time,
    cause = factor(c("pcm", "censor", "pcm", "censor"), levels = c("censor", "death", "pcm"))
  ),
  case(
    "factor_text_levels",
    "Text levels in the order given.",
    "Surv(time, factor(outcome, c(\"alive\", \"pcm\", \"dead\")))",
    time = time, outcome = c("dead", "alive", "pcm", NA)
  ),
  case(
    "factor_text_column_numeric_levels",
    "Numeric levels match a text column as text.",
    "Surv(time, factor(code, 0:2, c(\"censor\", \"pcm\", \"death\")))",
    time = time, code = c("0", "1", "2", "3")
  ),
  case(
    "factor_descending_range",
    "A descending range gives the levels in that order.",
    "Surv(time, factor(code, 2:0, c(\"none\", \"one\", \"two\")))",
    time = time, code = c(0, 1, 2, 2)
  ),

  # -- binding the arguments ------------------------------------------------------------------
  case(
    "positional_status",
    "A second argument without `event` is the status, with 1/2 coding.",
    "Surv(time, status)",
    time = time, status = c(1, 2, 2, 1)
  ),
  case(
    "named_event",
    "Named time and event.",
    "Surv(time = t, event = d)",
    t = time, d = c(1, 0, 1, 0)
  ),
  case(
    "named_time2_status",
    "A named time2 without `event` is the status too.",
    "Surv(time, time2 = d)",
    time = time, d = c(1, 0, 1, 0)
  ),
  case(
    "positional_counting",
    "Three positional arguments are a counting process.",
    "Surv(start, stop, event)",
    start = c(0, 2, 1, 0), stop = time, event = c(1, 0, 1, 0)
  ),
  case(
    "counting_named_expression",
    "A counting process with a named status expression.",
    "Surv(start, stop, event = status == 2)",
    start = c(0, 2, 1, 0), stop = time, status = c(1, 2, 2, NA)
  ),
  case(
    "logical_column",
    "A logical column is the status as it is.",
    "Surv(time, dead)",
    time = time, dead = c(TRUE, FALSE, NA, TRUE)
  ),
  case(
    "factor_column",
    "A factor column gives a multi-state status.",
    "Surv(time, cause)",
    time = time,
    cause = factor(c("pcm", "censor", "death", NA), levels = c("censor", "pcm", "death"))
  ),
  case(
    "quoted_names",
    "Backticks quote names with spaces.",
    "Surv(`follow up`, `the status` == 2)",
    `follow up` = time, `the status` = c(1, 2, 2, 1)
  ),
  case(
    "dotted_names",
    "Names with dots.",
    "Surv(fu.time, ph.status %in% c(1, 2))",
    fu.time = time, ph.status = c(0, 1, 2, 0)
  ),
  case(
    "status_invalid_code",
    "An invalid status code becomes missing with a warning.",
    "Surv(time, code)",
    time = time, code = c(1, 3, 0, 1)
  ),
  case(
    "status_text",
    "A text status without a comparison is an error.",
    "Surv(time, outcome)",
    time = time, outcome = c("dead", "alive", "dead", "alive")
  ),

  # -- type= and origin= ---------------------------------------------------------------------
  case(
    "type_left",
    "type = \"left\".",
    "Surv(time, status, type = \"left\")",
    time = time, status = c(1, 0, 1, 0)
  ),
  case(
    "type_interval",
    "type = \"interval\" with codes.",
    "Surv(lo, hi, code, type = \"interval\")",
    lo = c(5, 6, 4, 2), hi = c(NA, NA, NA, 4), code = c(0, 1, 2, 3)
  ),
  case(
    "type_interval2",
    "type = \"interval2\" with open bounds.",
    "Surv(lo, hi, type = \"interval2\")",
    lo = c(1, 2, NA, 3), hi = c(1, NA, 4, 5)
  ),
  case(
    "type_mstate_text",
    "type = \"mstate\" with a text status.",
    "Surv(time, outcome, type = \"mstate\")",
    time = c(5, 6, 7), outcome = c("death", "alive", "pcm")
  ),
  case(
    "origin",
    "origin is subtracted from the times.",
    "Surv(time, status == 2, origin = 2)",
    time = time, status = c(1, 2, 2, 1)
  ),
  case(
    "origin_counting",
    "origin applies to start and stop.",
    "Surv(start, stop, status, origin = 1)",
    start = c(1, 2, 1, 1), stop = time, status = c(1, 0, 1, 0)
  )
)

metadata <- list(
  survival_version = u(as.character(utils::packageVersion("survival"))),
  r_version = u(R.version.string),
  generated_by = u("scripts/generate_formula_conformance.R")
)
jsonlite::write_json(metadata, file.path(out_dir, "metadata.json"), auto_unbox = FALSE, pretty = TRUE)
cat(sprintf("wrote %s\n", file.path(out_dir, "metadata.json")))

path <- file.path(out_dir, "formula.json")
jsonlite::write_json(cases, path, auto_unbox = FALSE, digits = I(17), pretty = TRUE, null = "null", na = "string")
cat(sprintf("wrote %s (%d cases)\n", path, length(cases)))
