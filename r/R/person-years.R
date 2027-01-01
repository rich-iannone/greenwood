# Person-years, observed and expected events, and the standardized mortality ratio. A rate table
# holds population event rates by age, calendar year, and fixed characteristics such as sex, and
# person_years() splits each subject's follow-up by the age and calendar year it passes through.

# Rows are split in chunks, so that the pieces of one chunk hold about this many values.
person_years_chunk_values <- 2e6

#' Population event rates by age, calendar year, and other factors
#'
#' A rate table gives the hazard of an event (usually death) in a reference population for each
#' combination of its dimensions: age, calendar year, and any fixed characteristics such as sex.
#' With [person_years()], it gives the number of events a cohort would have had at the
#' population's rates, the expected count of an actual-to-expected (A/E) or standardized mortality
#' ratio analysis.
#'
#' Age and calendar year are continuous dimensions. As follow-up goes on, a subject's age and the
#' calendar year both advance, so the rate changes as each passes a value in the table. Each value
#' is where its rate starts, and the rate holds until the next value in the table. The lowest
#' rates also apply below the table and the highest above it.
#'
#' The other dimensions are fixed for each subject, and [person_years()] matches them by name
#' against the columns of its `data`. Their values are compared as text, so the codes have to agree:
#' a table coded `"female"` and `"male"` won't match data coded `"F"` and `"M"`.
#'
#' Rates are per one unit of time, the same unit as `age` and `year`. The bundled [us_mortality]
#' data, for example, gives annual rates by age in years and calendar year.
#'
#' @param data A data frame in long form: one row for each combination of the dimensions, with the
#'   rate in the `rate` column. Every other column is a dimension. The rows must make a complete
#'   grid, with each combination once.
#' @param rate The name of the column holding the rates.
#' @param age The name of the column holding the age, if the rates vary by age.
#' @param year The name of the column holding the calendar year, if the rates vary by year.
#' @param type What the rates are: `"hazard"` (the default), an event rate per unit of time, or
#'   `"probability"`, the probability of the event within one unit of time, as in a life table's
#'   \eqn{q_x}. A probability \eqn{q} is turned into the hazard \eqn{-\log(1 - q)}.
#'
#' @return A `rate_table` object: a list with `rates` (an array of hazards with one dimension per
#'   column, in the order of the columns), `dimensions`, `age`, `year`, `cuts` (the sorted values
#'   of the age and year dimensions), and `levels` (the values of the fixed dimensions).
#'
#' @examples
#' rate_table(us_mortality, age = "age", year = "year")
#' @export
rate_table <- function(data,
                       rate = "rate",
                       age = NULL,
                       year = NULL,
                       type = c("hazard", "probability")) {
  type <- match.arg(type)
  if (!is.data.frame(data)) {
    stop("`data` must be a data frame.", call. = FALSE)
  }
  for (argument in c("rate", "age", "year")) {
    name <- get(argument)
    if (!is.null(name) && !(is.character(name) && length(name) == 1L && name %in% names(data))) {
      stop(sprintf("`%s` must name a column of the rate table.", argument), call. = FALSE)
    }
  }
  if (!is.null(age) && identical(age, year)) {
    stop("`age` and `year` must be different columns.", call. = FALSE)
  }

  values <- data[[rate]]
  if (!is.numeric(values) || any(!is.finite(values)) || any(values < 0)) {
    stop("The rates must be finite and non-negative.", call. = FALSE)
  }
  values <- as.numeric(values)
  if (type == "probability") {
    if (any(values >= 1)) {
      stop("A probability rate must be less than 1.", call. = FALSE)
    }
    values <- -log1p(-values)
  }

  dimensions <- setdiff(names(data), rate)
  cuts <- list()
  levels <- list()
  codes <- list()
  for (name in dimensions) {
    x <- data[[name]]
    if (name %in% c(age, year)) {
      if (!is.numeric(x)) {
        stop(sprintf("The `%s` column of the rate table must be numeric.", name), call. = FALSE)
      }
      if (any(!is.finite(x))) {
        stop(sprintf("The `%s` column of the rate table must be finite.", name), call. = FALSE)
      }
      cuts[[name]] <- sort(unique(as.numeric(x)))
      codes[[name]] <- match(as.numeric(x), cuts[[name]])
    } else {
      found <- as.character(levels(droplevels(group_factor(x))))
      levels[[name]] <- found
      codes[[name]] <- match(as.character(x), found)
    }
  }
  shape <- vapply(dimensions, function(name) {
    if (name %in% names(cuts)) length(cuts[[name]]) else length(levels[[name]])
  }, integer(1))
  size <- prod(shape)
  flat <- rep(1, length(values))
  stride <- 1
  for (name in dimensions) {
    flat <- flat + (codes[[name]] - 1) * stride
    stride <- stride * shape[[name]]
  }
  if (length(values) != size || anyDuplicated(flat) > 0L) {
    stop(
      sprintf(
        paste(
          "The rate table must have one row for each combination of its dimensions (%s), with no",
          "duplicates."
        ),
        if (length(dimensions) == 0L) "none" else paste(dimensions, collapse = ", ")
      ),
      call. = FALSE
    )
  }
  rates <- numeric(size)
  rates[flat] <- values
  if (length(dimensions) > 0L) {
    names_by <- lapply(dimensions, function(name) {
      if (name %in% names(cuts)) format(cuts[[name]], trim = TRUE) else levels[[name]]
    })
    rates <- array(rates, dim = unname(shape), dimnames = stats::setNames(names_by, dimensions))
  }
  structure(
    list(
      rates = rates, dimensions = dimensions, age = age, year = year, cuts = cuts,
      levels = levels
    ),
    class = "rate_table"
  )
}

#' @export
print.rate_table <- function(x, ...) {
  cat("<rate_table> ", length(x$rates), " rates\n", sep = "")
  for (name in x$dimensions) {
    if (name %in% names(x$cuts)) {
      cuts <- x$cuts[[name]]
      kind <- if (identical(name, x$age)) "age" else "year"
      cat(sprintf(
        "  %s (%s): %d values from %s to %s\n",
        name, kind, length(cuts), format(cuts[1L]), format(cuts[length(cuts)])
      ))
    } else {
      cat(sprintf("  %s: %s\n", name, paste(x$levels[[name]], collapse = ", ")))
    }
  }
  invisible(x)
}

#' Person-years and events by age and calendar year, with expected events and the SMR
#'
#' `person_years()` splits each subject's follow-up by the age bands and calendar periods it passes
#' through, so that a subject followed from age 68 to 73 adds two years to the 60-to-70 band and
#' three to the 70-to-80 band. The table gives the person-years and the events in each cell. With
#' a [rate_table()], it also gives the number of events expected at the population's rates, and
#' the ratio of the observed to the expected count: the standardized mortality ratio (SMR), or A/E
#' ratio.
#'
#' A subject's follow-up runs from time 0, or from the start of a counting-process row, to the end
#' of follow-up. Along the way, both age and calendar year increase with time, so the follow-up is
#' cut each time either crosses a band boundary or a value in the rate table. The expected count of
#' each piece is its length times the population rate for the subject's age, calendar year, and
#' fixed characteristics, and an event counts in the cell where the subject spent its last moment
#' of follow-up.
#'
#' With \eqn{O} events observed and \eqn{E} expected, the confidence interval of the ratio is
#' \eqn{[\chi^2_{2O, \alpha / 2} / (2E), \chi^2_{2(O + 1), 1 - \alpha / 2} / (2E)]}, from the
#' gamma quantiles of the Poisson distribution, and the p-value is the exact two-sided Poisson test
#' of \eqn{O} against a mean of \eqn{E} ([stats::poisson.test()]).
#'
#' @inheritParams kaplan_meier
#' @param formula A formula with a right-censored or counting-process [Surv()] response on the
#'   left and either `1` (one table) or one or more grouping variables on the right, such as
#'   `Surv(time, status) ~ sex`. Each group gets its own cells, in group order.
#' @param data A data frame holding the variables in `formula`, `age`, `year`, and `weights`, and a
#'   column for each of the rate table's fixed dimensions, such as `sex`.
#' @param age Each subject's age at time 0 of the response, in the units of the rate table (years
#'   for [us_mortality]), evaluated in `data`. Needed with `age_breaks` and with a rate table that
#'   varies by age.
#' @param year The calendar year at time 0 of the response, such as the year of diagnosis, as a
#'   number (2001.5 is the middle of 2001), evaluated in `data`. Needed with `year_breaks` and with
#'   a rate table that varies by year.
#' @param rates A [rate_table()] of population rates, to compute the expected events.
#' @param age_breaks Age bands for the table, as increasing cut points: `c(0, 60, 70, 120)` gives
#'   the bands from 0 to 60, 60 to 70, and 70 to 120. Each band holds its lower bound but not its
#'   upper one. Follow-up at ages outside the bands is left out, with a warning. Use `-Inf` and
#'   `Inf` to keep it.
#' @param year_breaks Calendar periods for the table, as for `age_breaks`.
#' @param scale The number of units of the response's time in one unit of the rate table: 1 (the
#'   default) when both are in years, 12 for follow-up in months against annual rates, and 365.25
#'   for days. Person-years are reported in the rate table's unit.
#' @param weights Optional case weights, which multiply each subject's person-time and events, and
#'   so their expected events.
#' @param conf_level The confidence level of the interval around the ratio (default 0.95).
#'
#' @return A data frame with one row for every combination of group, age band, and calendar period,
#'   including those with no follow-up, with the first varying slowest: `strata` (`"all"` for one
#'   table), the grouping variables, `age_start` and `age_end` (with `age_breaks` only),
#'   `year_start` and `year_end` (with `year_breaks` only), `n` (the number of rows of data with
#'   follow-up in the cell, unweighted), `person_years`, and `n_event`. With `rates`, it also has
#'   `expected`, `ratio` (the SMR), `conf_low` and `conf_high` (its exact Poisson interval), and
#'   `p_value` (the exact two-sided Poisson test of a ratio of 1, missing when the observed count
#'   isn't a whole number, as with fractional weights). A cell with no expected events has no
#'   ratio, interval, or p-value.
#'
#' @references Breslow NE and Day NE (1987). *Statistical Methods in Cancer Research, Volume II:
#'   The Design and Analysis of Cohort Studies*. IARC Scientific Publications No. 82.
#'
#' @examples
#' # mgus2 against US mortality. Follow-up is in months and the rates are annual, so `scale = 12`.
#' # The rate table matches on `sex`, which us_mortality codes "female" and "male".
#' rates <- rate_table(us_mortality, age = "age", year = "year")
#' cohort <- mgus2
#' cohort$sex <- ifelse(cohort$sex == "F", "female", "male")
#' person_years(
#'   Surv(futime, death) ~ 1, data = cohort, age = age, year = dxyr, rates = rates, scale = 12
#' )
#'
#' # The ratio by sex and age band.
#' person_years(
#'   Surv(futime, death) ~ sex, data = cohort, age = age, year = dxyr, rates = rates,
#'   age_breaks = c(0, 60, 70, 80, 90, 120), scale = 12
#' )
#' @export
person_years <- function(formula,
                         data,
                         age,
                         year,
                         rates = NULL,
                         age_breaks = NULL,
                         year_breaks = NULL,
                         scale = 1,
                         weights,
                         subset,
                         na.action = stats::na.omit,
                         conf_level = 0.95) {
  check_conf_level(conf_level)
  if (!is.numeric(scale) || length(scale) != 1L || !is.finite(scale) || scale <= 0) {
    stop("`scale` must be a positive number.", call. = FALSE)
  }
  if (!is.null(rates) && !inherits(rates, "rate_table")) {
    stop("`rates` must be a `rate_table()`.", call. = FALSE)
  }
  age_breaks <- check_person_years_breaks(age_breaks, "age_breaks")
  year_breaks <- check_person_years_breaks(year_breaks, "year_breaks")
  need_age <- !is.null(age_breaks) || (!is.null(rates) && !is.null(rates$age))
  need_year <- !is.null(year_breaks) || (!is.null(rates) && !is.null(rates$year))
  if (need_age && missing(age)) {
    stop("person_years() needs `age` for the age bands or the rate table's ages.", call. = FALSE)
  }
  if (need_year && missing(year)) {
    stop(
      "person_years() needs `year` for the calendar periods or the rate table's years.",
      call. = FALSE
    )
  }
  fixed <- if (is.null(rates)) character() else setdiff(rates$dimensions, c(rates$age, rates$year))
  if (length(fixed) > 0L) {
    absent <- if (missing(data)) fixed else setdiff(fixed, names(data))
    if (length(absent) > 0L) {
      stop(
        sprintf(
          "The rate table matches subjects on %s, so `data` needs those columns.",
          paste0("`", fixed, "`", collapse = ", ")
        ),
        call. = FALSE
      )
    }
  }

  frame <- gw_model_frame(
    match.call(expand.dots = FALSE), parent.frame(), formula, if (missing(data)) NULL else data,
    extra = fixed, groups = TRUE
  )
  parts <- surv_parts(frame$response, "person_years()", types = c("right", "counting"))
  n <- nrow(frame$mf)
  u1 <- as.numeric(parts$stop) / scale
  u0 <- if (parts$type == "right") numeric(n) else as.numeric(parts$start) / scale
  if (any(u1 < u0)) {
    stop("Follow-up times must not be negative.", call. = FALSE)
  }
  event <- as.numeric(parts$event)
  w <- frame$weights
  start_age <- person_years_start(if (need_age) frame$age, n, "age")
  start_year <- person_years_start(if (need_year) frame$year, n, "year")
  groups <- group_keys(frame$vars, n)
  group <- groups$index
  n_group <- nrow(groups$keys)

  # The cut points that split follow-up: band boundaries and the rate table's values.
  finite_union <- function(...) {
    out <- sort(unique(c(...)))
    out[is.finite(out)]
  }
  age_cuts <- finite_union(
    age_breaks, if (!is.null(rates) && !is.null(rates$age)) rates$cuts[[rates$age]]
  )
  year_cuts <- finite_union(
    year_breaks, if (!is.null(rates) && !is.null(rates$year)) rates$cuts[[rates$year]]
  )
  rate_codes <- lapply(stats::setNames(fixed, fixed), function(d) {
    rate_table_codes(rates, d, frame$extra[[d]])
  })

  n_age <- if (is.null(age_breaks)) 1L else length(age_breaks) - 1L
  n_year <- if (is.null(year_breaks)) 1L else length(year_breaks) - 1L
  n_cells <- n_group * n_age * n_year

  # The output cell of each (row, time), and whether it is inside the bands.
  locate <- function(rows, u) {
    cell <- (group[rows] - 1L) * (n_age * n_year)
    inside <- rep(TRUE, length(rows))
    if (!is.null(age_breaks)) {
      band <- findInterval(start_age[rows] + u, age_breaks)
      inside <- inside & band >= 1L & band <= n_age
      cell <- cell + (pmin(pmax(band, 1L), n_age) - 1L) * n_year
    }
    if (!is.null(year_breaks)) {
      band <- findInterval(start_year[rows] + u, year_breaks)
      inside <- inside & band >= 1L & band <= n_year
      cell <- cell + pmin(pmax(band, 1L), n_year) - 1L
    }
    list(cell = cell + 1L, inside = inside)
  }

  # The population rate of each (row, time).
  hazard <- function(rows, u) {
    if (length(rows) == 0L) {
      return(numeric())
    }
    if (length(rates$dimensions) == 0L) {
      return(rep(rates$rates[[1L]], length(rows)))
    }
    index <- vapply(rates$dimensions, function(d) {
      if (identical(d, rates$age)) {
        pmax(findInterval(start_age[rows] + u, rates$cuts[[d]]), 1L)
      } else if (identical(d, rates$year)) {
        pmax(findInterval(start_year[rows] + u, rates$cuts[[d]]), 1L)
      } else {
        rate_codes[[d]][rows]
      }
    }, integer(length(rows)))
    rates$rates[matrix(index, nrow = length(rows))]
  }

  time_sum <- numeric(n_cells)
  expected <- numeric(n_cells)
  seen <- list()
  offtable <- 0
  last_row <- list()
  last_mid <- list()
  step <- max(1L, floor(person_years_chunk_values / (length(age_cuts) + length(year_cuts) + 2)))
  for (begin in if (n > 0L) seq(1L, n, by = step) else integer()) {
    chunk <- begin:min(begin + step - 1L, n)
    pieces <- person_years_pieces(
      u0[chunk], u1[chunk], start_age[chunk], start_year[chunk], age_cuts, year_cuts
    )
    rows <- chunk[pieces$row]
    at <- locate(rows, pieces$mid)
    weighted <- w[rows] * pieces$length
    inside <- at$inside
    time_sum <- time_sum + tabulate_sum(at$cell[inside], weighted[inside], n_cells)
    offtable <- offtable + sum(weighted[!inside])
    if (!is.null(rates)) {
      expected <- expected + tabulate_sum(
        at$cell[inside], (weighted * hazard(rows, pieces$mid))[inside], n_cells
      )
    }
    seen[[length(seen) + 1L]] <- unique((rows[inside] - 1) * n_cells + (at$cell[inside] - 1))
    # Pieces come in time order within each row, so a row's last piece is where it ends.
    if (length(rows) > 0L) {
      ends <- c(rows[-1L] != rows[-length(rows)], TRUE)
      last_row[[length(last_row) + 1L]] <- rows[ends]
      last_mid[[length(last_mid) + 1L]] <- pieces$mid[ends]
    }
  }

  # An event counts in the cell of the row's last piece, or where it is, without follow-up.
  event_u <- u1
  event_u[unlist(last_row)] <- unlist(last_mid)
  has_event <- which(event != 0)
  at <- locate(has_event, event_u[has_event])
  n_event <- tabulate_sum(
    at$cell[at$inside], (w * event)[has_event][at$inside], n_cells
  )
  pairs <- unlist(seen)
  count <- tabulate(pairs %% n_cells + 1, nbins = n_cells)
  if (offtable > 0) {
    warning(
      sprintf(
        paste(
          "%s person-years of follow-up fall outside `age_breaks` or `year_breaks` and are left",
          "out of the table."
        ),
        format(signif(offtable, 6))
      ),
      call. = FALSE
    )
  }

  cells_per_group <- n_age * n_year
  out <- repeat_keys(groups$keys, rep(seq_len(n_group), each = cells_per_group), 1L)
  if (!is.null(age_breaks)) {
    band <- rep(rep(seq_len(n_age), each = n_year), n_group)
    out$age_start <- age_breaks[band]
    out$age_end <- age_breaks[band + 1L]
  }
  if (!is.null(year_breaks)) {
    band <- rep(seq_len(n_year), n_group * n_age)
    out$year_start <- year_breaks[band]
    out$year_end <- year_breaks[band + 1L]
  }
  out$n <- count
  out$person_years <- time_sum
  out$n_event <- n_event
  if (!is.null(rates)) {
    out <- cbind(out, person_years_smr(n_event, expected, conf_level))
  }
  out
}

check_person_years_breaks <- function(breaks, name) {
  if (is.null(breaks)) {
    return(NULL)
  }
  if (!is.numeric(breaks) || length(breaks) < 2L || anyNA(breaks)) {
    stop(sprintf("`%s` must be two or more numbers.", name), call. = FALSE)
  }
  if (any(diff(breaks) <= 0)) {
    stop(sprintf("`%s` must be strictly increasing.", name), call. = FALSE)
  }
  as.numeric(breaks)
}

# A numeric value for each row, or zeros when the argument isn't needed.
person_years_start <- function(values, n, name) {
  if (is.null(values)) {
    return(numeric(n))
  }
  if (!is.numeric(values) || any(!is.finite(values))) {
    stop(sprintf("`%s` must be finite numbers.", name), call. = FALSE)
  }
  as.numeric(values)
}

# The index along the fixed dimension `name` of each subject's value.
rate_table_codes <- function(rates, name, values) {
  found <- rates$levels[[name]]
  text <- as.character(values)
  code <- match(text, found)
  if (anyNA(code)) {
    stop(
      sprintf(
        "The `%s` value \"%s\" isn't in the rate table, whose values are %s.",
        name, text[is.na(code)][1L], paste0("\"", found, "\"", collapse = ", ")
      ),
      call. = FALSE
    )
  }
  code
}

# Split each row's follow-up (u0, u1] where its age or calendar year crosses a cut. Gives the row,
# the midpoint, and the length of each piece of positive length, in time order within each row.
person_years_pieces <- function(u0, u1, start_age, start_year, age_cuts, year_cuts) {
  points <- cbind(u0, u1, outer(-start_age, age_cuts, "+"), outer(-start_year, year_cuts, "+"))
  # Cuts outside the row's follow-up land on its ends, giving pieces of no length.
  points <- pmin(pmax(points, u0), u1)
  row <- as.vector(row(points))
  o <- order(row, points)
  value <- points[o]
  row <- row[o]
  k <- length(value)
  lo <- value[-k]
  hi <- value[-1L]
  keep <- row[-1L] == row[-k] & hi > lo
  list(row = row[-1L][keep], mid = ((lo + hi) / 2)[keep], length = (hi - lo)[keep])
}

# The observed to expected ratio, its exact Poisson interval, and the exact test.
person_years_smr <- function(observed, expected, conf_level) {
  alpha <- (1 - conf_level) / 2
  usable <- expected > 0
  low <- ifelse(observed > 0, stats::qgamma(alpha, pmax(observed, 1e-300)), 0) / expected
  high <- stats::qgamma(1 - alpha, observed + 1) / expected
  p_value <- vapply(seq_along(observed), function(i) {
    o <- observed[[i]]
    if (expected[[i]] > 0 && o == round(o)) {
      stats::poisson.test(o, expected[[i]])$p.value
    } else {
      NA_real_
    }
  }, numeric(1))
  data.frame(
    expected = expected,
    ratio = ifelse(usable, observed / expected, NA_real_),
    conf_low = ifelse(usable, low, NA_real_),
    conf_high = ifelse(usable, high, NA_real_),
    p_value = p_value
  )
}
