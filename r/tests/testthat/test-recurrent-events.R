# Replays fixtures/r/cox_recurrent_bladder.json: the Andersen-Gill, PWP total-time, PWP gap-time,
# and WLW models of recurrent events, fit to the bundled bladder data with a robust variance by
# patient.

TOL <- 1e-9

recurrent_fits <- function() {
  gap <- bladder2
  gap$gtime <- gap$stop - gap$start
  list(
    ag = cox_ph(Surv(start, stop, event) ~ rx + number + size, data = bladder2, cluster = id),
    pwp_tt = cox_ph(Surv(start, stop, event) ~ rx + number + size + strata(enum),
      data = bladder2, cluster = id
    ),
    pwp_gt = cox_ph(Surv(gtime, event) ~ rx + number + size + strata(enum),
      data = gap, cluster = id
    ),
    wlw = cox_ph(Surv(stop, event) ~ rx + number + size + strata(enum),
      data = bladder, cluster = id
    )
  )
}

test_that("the recurrent-event models match the fixture", {
  skip_if_no_shared_cases()
  expected <- read_fixture("cox_recurrent_bladder")
  fits <- recurrent_fits()
  for (key in names(fits)) {
    fit <- fits[[key]]
    want <- expected[[key]]
    expect_identical(names(coef(fit)), r_strings(want$terms), label = key)
    expect_identical(fit$n, as.integer(want$n), label = key)
    expect_identical(as.integer(fit$n_event), as.integer(want$n_event), label = key)
    expect_true(fit$robust)
    expect_equal(unname(coef(fit)), r_numbers(want$coef), tolerance = TOL, label = key)
    expect_equal(unname(sqrt(diag(vcov(fit)))), r_numbers(want$robust_se),
      tolerance = TOL, label = key
    )
    expect_equal(unname(sqrt(diag(fit$naive_var))), r_numbers(want$naive_se),
      tolerance = TOL, label = key
    )
    # jsonlite writes a matrix as a list of rows.
    expect_equal(unname(vcov(fit)), do.call(rbind, lapply(want$vcov, r_numbers)),
      tolerance = TOL, label = key
    )
    expect_equal(fit$loglik, r_numbers(want$loglik), tolerance = TOL, label = key)
  }
})
