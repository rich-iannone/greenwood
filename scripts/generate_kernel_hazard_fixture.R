#!/usr/bin/env Rscript
# Generate the R-parity fixtures for the kernel-smoothed hazard.
#
# muhaz's muhaz() with one global bandwidth smooths the increments 1 / (n - i + 1) of the sorted
# times, which are the Nelson-Aalen increments d / n when no two times are tied. So the first
# fixture is muhaz() itself on simulated data without ties, for each kernel and boundary
# correction, on its grid of 101 times.
#
# On tied, weighted, grouped, or delayed-entry data the increments are survfit()'s
# n.event / n.risk, smoothed with the same kernels (Mueller and Wang 1994, Table 1, as in muhaz's
# Fortran), with the variance sum K^2 d / n^2 / b^2. That is the second fixture, on lung.
#
# Run from the repo root:
#   Rscript scripts/generate_kernel_hazard_fixture.R

suppressPackageStartupMessages({
  library(survival)
  library(muhaz)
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

# -- muhaz on data without ties -----------------------------------------------------------------

set.seed(20261231)
n <- 150
event_time <- round(rexp(n, 1 / 300), 4)
censor_time <- round(runif(n, 0, 900), 4)
time <- pmin(event_time, censor_time)
status <- as.numeric(event_time <= censor_time)
stopifnot(!anyDuplicated(time))

bandwidth <- 80
max_time <- 600
kernels <- c("rectangular", "epanechnikov", "biweight", "triweight")
muhaz_kernels <- c("rectangle", "epanechnikov", "biquadratic", "triquadratic")
cases <- list()
for (k in seq_along(kernels)) {
  for (boundary in c("none", "left", "both")) {
    fit <- muhaz(time, status,
      bw.grid = bandwidth, bw.method = "global", b.cor = boundary,
      kern = muhaz_kernels[k], min.time = 0, max.time = max_time
    )
    cases[[length(cases) + 1L]] <- list(
      kernel = kernels[k], boundary = boundary, estimate = fit$haz.est
    )
  }
}
write_json_fixture(
  list(
    time = time, status = status, bandwidth = bandwidth, min_time = 0, max_time = max_time,
    grid = seq(0, max_time, length.out = 101), cases = cases
  ),
  "kernel_hazard_muhaz"
)

# -- lung: ties, weights, groups, delayed entry -------------------------------------------------

kernel_value <- function(kernel, q, x) {
  if (q == 1) {
    inside <- abs(x) < 1
    value <- switch(kernel,
      rectangular = rep(0.5, length(x)),
      epanechnikov = 0.75 * (1 - x^2),
      biweight = 15 / 16 * (1 - x^2)^2,
      triweight = 35 / 32 * (1 - x^2)^3
    )
  } else {
    inside <- x > -1 & x <= q
    value <- switch(kernel,
      rectangular = 2 / (1 + q)^3 * (2 * (1 - q + q^2) + 3 * (1 - q) * x),
      epanechnikov = 12 * (x + 1) / (1 + q)^4 * (0.5 * (3 * q^2 - 2 * q + 1) + x * (1 - 2 * q)),
      biweight = 60 * (x + 1)^2 * (q - x) / (1 + q)^6 * (2 * q^2 - 2 * q + 1 + x * (2 - 3 * q)),
      triweight = 280 * (1 + x)^3 * (q - x)^2 / (1 + q)^8 *
        (0.5 * (5 * q^2 - 6 * q + 3) + x * (3 - 4 * q))
    )
  }
  ifelse(inside, value, 0)
}

smooth <- function(sf, grid, b, low, high, kernel, boundary) {
  d <- sf$n.event > 0
  t_j <- sf$time[d]
  inc <- sf$n.event[d] / sf$n.risk[d]
  var <- sf$n.event[d] / sf$n.risk[d]^2
  out <- t(vapply(grid, function(t) {
    u <- (t - t_j) / b
    k <- if (boundary == "none" || (low + b <= t && t <= high - b)) {
      kernel_value(kernel, 1, u)
    } else if (t < low + b) {
      kernel_value(kernel, (t - low) / b, u)
    } else if (boundary == "left") {
      kernel_value(kernel, 1, u)
    } else {
      kernel_value(kernel, (high - t) / b, -u)
    }
    c(sum(k * inc) / b, sqrt(sum(k^2 * var)) / b)
  }, numeric(2)))
  list(estimate = pmax(out[, 1], 0), std_error = out[, 2])
}

lung_rows <- lung
lung_rows$status <- as.numeric(lung_rows$status == 2)
lung_rows$w <- 0.5 + (seq_len(nrow(lung_rows)) %% 4) / 2
# Delayed entry: each subject enters at a fifth of its follow-up, rounded down.
lung_rows$entry <- floor(lung_rows$time / 5)

curves <- list()
add_curve <- function(name, sf, b, low, high, kernel, boundary, label = "all") {
  grid <- seq(low, high, length.out = 101)
  est <- smooth(sf, grid, b, low, high, kernel, boundary)
  curves[[name]][[label]] <<- list(
    bandwidth = b, min_time = low, max_time = high, grid = grid,
    estimate = est$estimate, std_error = est$std_error
  )
}

sf <- survfit(Surv(time, status) ~ 1, data = lung_rows)
last_event <- max(sf$time[sf$n.event > 0])
add_curve("tied_epanechnikov_left", sf, 60, 0, last_event, "epanechnikov", "left")
add_curve("tied_biweight_both", sf, 90, 0, 700, "biweight", "both")
add_curve("tied_rectangular_none", sf, 45, 0, last_event, "rectangular", "none")
# The default bandwidth: (max_time - min_time) / (8 d^(1/5)).
d <- sum(lung_rows$status)
add_curve("tied_default_bandwidth", sf, last_event / (8 * d^0.2), 0, last_event, "epanechnikov",
  "left")

sf_w <- survfit(Surv(time, status) ~ 1, data = lung_rows, weights = w)
add_curve("weighted", sf_w, 75, 0, last_event, "epanechnikov", "left")

for (s in 1:2) {
  rows <- lung_rows[lung_rows$sex == s, ]
  sf_s <- survfit(Surv(time, status) ~ 1, data = rows)
  add_curve("by_sex", sf_s, 80, 0, max(rows$time[rows$status == 1]), "triweight", "both",
    label = paste0("sex=", s)
  )
}

sf_entry <- survfit(Surv(entry, time, status) ~ 1, data = lung_rows)
add_curve("delayed_entry", sf_entry, 70, min(lung_rows$entry), last_event, "epanechnikov",
  "left")

write_json_fixture(
  list(
    time = lung_rows$time, status = lung_rows$status, sex = lung_rows$sex,
    weight = lung_rows$w, entry = lung_rows$entry, curves = curves
  ),
  "kernel_hazard_lung"
)
