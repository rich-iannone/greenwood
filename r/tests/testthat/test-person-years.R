# rate_table() and person_years(): the person_years fixture, for mgus2 against us_mortality
# overall, by sex and age band, with weights by age band and calendar period, split into
# counting-process rows, and without a rate table.

TOL <- 1e-9

PERSON_YEARS_COLUMNS <- c(
  "n", "person_years", "n_event", "expected", "ratio", "conf_low", "conf_high", "p_value"
)

# us_mortality codes sex "female" and "male", and the rates are annual while follow-up is in
# months. The calendar year is the year of diagnosis.
mgus2_cohort <- function() {
  cohort <- mgus2
  cohort$sex <- ifelse(cohort$sex == "F", "female", "male")
  cohort
}

us_rates <- function() rate_table(us_mortality, age = "age", year = "year")

two_rates <- function() {
  # A rate of 0.01 per year before age 70 and 0.1 from 70 on.
  rate_table(data.frame(age = c(0, 70), rate = c(0.01, 0.1)), age = "age")
}

expect_person_years <- function(out, expected, what) {
  for (column in PERSON_YEARS_COLUMNS) {
    if (!is.null(expected[[column]])) {
      expect_equal(
        as.numeric(out[[column]]), r_numbers(expected[[column]]),
        tolerance = TOL, info = paste(what, column)
      )
    }
  }
}

test_that("person_years() matches the fixture", {
  skip_if_no_shared_cases()
  expected <- read_fixture("person_years")
  cohort <- mgus2_cohort()
  cohort$w <- r_numbers(expected$weights)
  rates <- us_rates()
  age_breaks <- r_numbers(expected$age_breaks)
  year_breaks <- r_numbers(expected$year_breaks)

  expect_person_years(
    person_years(
      Surv(futime, death) ~ 1, data = cohort, age = age, year = dxyr, rates = rates, scale = 12
    ),
    expected$overall, "overall"
  )
  expect_person_years(
    person_years(
      Surv(futime, death) ~ sex, data = cohort, age = age, year = dxyr, rates = rates,
      age_breaks = age_breaks, scale = 12
    ),
    expected$sex_age, "sex_age"
  )
  weighted <- person_years(
    Surv(futime, death) ~ 1, data = cohort, age = age, year = dxyr, rates = rates,
    age_breaks = age_breaks, year_breaks = year_breaks, scale = 12, weights = w
  )
  expect_person_years(weighted, expected$weighted, "weighted")
  # The exact test needs a whole number of events, which fractional weights rarely give.
  whole <- weighted$n_event == round(weighted$n_event) & weighted$expected > 0
  expect_identical(is.na(weighted$p_value), !whole)

  # The same follow-up split at 5 years into (start, stop] rows.
  first <- cohort
  first$start <- 0
  first$stop <- pmin(cohort$futime, 60)
  first$event <- ifelse(cohort$futime > 60, 0, cohort$death)
  later <- cohort[cohort$futime > 60, ]
  later$start <- 60
  later$stop <- later$futime
  later$event <- later$death
  split <- rbind(first, later)
  split <- split[order(split$id, split$start), ]
  expect_person_years(
    person_years(
      Surv(start, stop, event) ~ sex, data = split, age = age, year = dxyr, rates = rates,
      age_breaks = age_breaks, scale = 12
    ),
    expected$counting, "counting"
  )
})

test_that("person_years() without a rate table matches the fixture", {
  skip_if_no_shared_cases()
  expected <- read_fixture("person_years")$no_rates
  message <- paste(format(signif(r_numbers(expected$offtable), 6)), "person-years")
  expect_warning(
    out <- person_years(
      Surv(futime, death) ~ sex, data = mgus2_cohort(), age = age, age_breaks = c(60, 70, 80),
      scale = 12
    ),
    message,
    fixed = TRUE
  )
  expect_named(
    out, c("strata", "sex", "age_start", "age_end", "n", "person_years", "n_event")
  )
  expect_type(out$n, "integer")
  expect_person_years(out, expected, "no_rates")
})

test_that("follow-up is split where the rate changes", {
  # Followed from 68.5 to 71.5: 1.5 years at each rate.
  d <- data.frame(time = 3, status = 1, age = 68.5)
  out <- person_years(Surv(time, status) ~ 1, data = d, age = age, rates = two_rates())
  expect_named(out, c("strata", PERSON_YEARS_COLUMNS))
  expect_identical(out$strata, "all")
  expect_equal(out$person_years, 3)
  expect_equal(out$expected, 1.5 * 0.01 + 1.5 * 0.1)
  expect_equal(out$ratio, 1 / (1.5 * 0.11))
})

test_that("`scale` converts follow-up to the rate table's unit", {
  years <- person_years(
    Surv(time, status) ~ 1, data = data.frame(time = 3, status = 0, age = 68.5), age = age,
    rates = two_rates()
  )
  months <- person_years(
    Surv(time, status) ~ 1, data = data.frame(time = 36, status = 0, age = 68.5), age = age,
    rates = two_rates(), scale = 12
  )
  expect_equal(months$person_years, years$person_years)
  expect_equal(months$expected, years$expected)
})

test_that("age and calendar year both advance", {
  rates <- rate_table(
    data.frame(age = c(0, 0, 50, 50), year = c(2000, 2010, 2000, 2010), rate = c(1, 2, 10, 20)),
    age = "age", year = "year"
  )
  # From age 48 in 2007 to age 52 in 2011: ages below 50 until 2009, then 50 and up, with the
  # year passing 2010 at 2010.
  d <- data.frame(time = 4, status = 0, age = 48, year = 2007)
  out <- person_years(Surv(time, status) ~ 1, data = d, age = age, year = year, rates = rates)
  expect_equal(out$expected, 2 * 1 + 1 * 10 + 1 * 20)
})

test_that("probability rates are turned into hazards", {
  q <- us_mortality
  q$rate <- -expm1(-q$rate)
  probability <- rate_table(q, age = "age", year = "year", type = "probability")
  expect_equal(probability$rates, us_rates()$rates, tolerance = 1e-12)
})

test_that("cells cover every group and band, in order", {
  d <- data.frame(time = c(2, 4, 1), status = c(1, 0, 1), by = c("a", "a", "b"), age = c(58, 65, 61))
  out <- person_years(Surv(time, status) ~ by, data = d, age = age, age_breaks = c(50, 60, 70))
  expect_identical(out$strata, c("by=a", "by=a", "by=b", "by=b"))
  expect_identical(out$age_start, c(50, 60, 50, 60))
  expect_equal(out$person_years, c(2, 4, 0, 1))
  expect_equal(out$n_event, c(1, 0, 0, 1))
  expect_identical(out$n, c(1L, 1L, 0L, 1L))
  # An empty cell is still a row, with no ratio.
  with_rates <- person_years(
    Surv(time, status) ~ by, data = d, age = age, age_breaks = c(50, 60, 70), rates = two_rates()
  )
  expect_true(all(is.na(unlist(with_rates[3L, c("ratio", "conf_low", "conf_high", "p_value")]))))
})

test_that("an event counts where the time was spent", {
  # Followed from 69 to exactly 70.
  at_boundary <- person_years(
    Surv(time, status) ~ 1, data = data.frame(time = 1, status = 1, age = 69), age = age,
    age_breaks = c(60, 70, 80)
  )
  expect_equal(at_boundary$n_event, c(1, 0))
  expect_equal(at_boundary$person_years, c(1, 0))
  # Without follow-up, it counts where it happens.
  instant <- person_years(
    Surv(time, status) ~ 1, data = data.frame(time = 0, status = 1, age = 65), age = age,
    age_breaks = c(60, 70, 80)
  )
  expect_equal(instant$n_event, c(1, 0))
  expect_identical(instant$n, c(0L, 0L))
})

test_that("follow-up outside the bands is left out with a warning", {
  d <- data.frame(time = 10, status = 0, age = 55)
  expect_warning(
    out <- person_years(Surv(time, status) ~ 1, data = d, age = age, age_breaks = c(60, 70)),
    "5 person-years"
  )
  expect_equal(out$person_years, 5)
  expect_no_warning(
    out <- person_years(
      Surv(time, status) ~ 1, data = d, age = age, age_breaks = c(-Inf, 60, Inf)
    )
  )
  expect_equal(out$person_years, c(5, 5))
})

test_that("weights scale time, events, and expected events", {
  d <- data.frame(time = c(3, 2), status = c(1, 0), age = c(68.5, 60), w = 2)
  plain <- person_years(Surv(time, status) ~ 1, data = d, age = age, rates = two_rates())
  doubled <- person_years(
    Surv(time, status) ~ 1, data = d, age = age, rates = two_rates(), weights = w
  )
  for (column in c("person_years", "n_event", "expected")) {
    expect_equal(doubled[[column]], 2 * plain[[column]], info = column)
  }
  expect_identical(doubled$n, plain$n)
})

test_that("counting-process rows start at their entry time", {
  # Age is at time 0, so the row (1, 3] runs from 69.5 to 71.5.
  d <- data.frame(start = 1, stop = 3, status = 0, age = 68.5)
  out <- person_years(Surv(start, stop, status) ~ 1, data = d, age = age, age_breaks = c(60, 70, 80))
  expect_equal(out$person_years, c(0.5, 1.5))
})

test_that("a constant rate and fixed dimensions", {
  d <- data.frame(time = c(1, 4), status = c(1, 1))
  out <- person_years(Surv(time, status) ~ 1, data = d, rates = rate_table(data.frame(rate = 0.2)))
  expect_equal(out$expected, 1)
  expect_equal(out$ratio, 2)

  by_sex <- rate_table(data.frame(sex = c("F", "M"), rate = c(0.1, 0.3)))
  d <- data.frame(time = c(2, 2), status = c(0, 1), sex = c("M", "F"))
  expect_equal(person_years(Surv(time, status) ~ 1, data = d, rates = by_sex)$expected, 0.8)
  # A factor matches on its labels.
  d$sex <- factor(d$sex)
  expect_equal(person_years(Surv(time, status) ~ 1, data = d, rates = by_sex)$expected, 0.8)
})

test_that("the ratio's interval and test are the exact Poisson ones", {
  d <- data.frame(time = c(1, 4, 6), status = c(1, 1, 0))
  out <- person_years(Surv(time, status) ~ 1, data = d, rates = rate_table(data.frame(rate = 0.4)))
  test <- stats::poisson.test(2, 4.4)
  expect_equal(c(out$conf_low, out$conf_high), test$conf.int[1:2])
  expect_equal(out$p_value, test$p.value)
  wide <- person_years(
    Surv(time, status) ~ 1, data = d, rates = rate_table(data.frame(rate = 0.4)), conf_level = 0.99
  )
  expect_lt(wide$conf_low, out$conf_low)
})

test_that("a rate table prints its dimensions", {
  rates <- us_rates()
  expect_s3_class(rates, "rate_table")
  expect_identical(rates$dimensions, c("year", "sex", "age"))
  expect_identical(dim(rates$rates), c(81L, 2L, 110L))
  expect_output(print(rates), "17820 rates")
  expect_output(print(rates), "sex: female, male")
  expect_output(print(rates), "age \\(age\\): 110 values from 0 to 109")
})

test_that("rate_table() checks its inputs", {
  grid <- "one row for each combination"
  expect_error(
    rate_table(data.frame(age = c(0, 0, 50), sex = c("F", "M", "F"), rate = 1), age = "age"),
    grid
  )
  expect_error(rate_table(data.frame(age = c(0, 0), rate = c(1, 2)), age = "age"), grid)
  expect_error(
    rate_table(data.frame(age = 0, rate = 1), age = "age", type = "probability"), "less than 1"
  )
  expect_error(rate_table(data.frame(age = 0, rate = -1), age = "age"), "non-negative")
  expect_error(rate_table(data.frame(rate = 1), type = "odds"))
  expect_error(rate_table(data.frame(rate = 1), age = "age"), "`age`")
  expect_error(rate_table(data.frame(age = "a", rate = 1), age = "age"), "numeric")
  expect_error(rate_table(list(rate = 1)), "data frame")
})

test_that("person_years() checks its inputs", {
  d <- data.frame(time = c(1, 2), status = c(1, 0), age = c(1, 2), sex = "F")
  y <- Surv(time, status) ~ 1
  expect_error(person_years(y, data = d, age_breaks = c(0, 10)), "needs `age`")
  expect_error(person_years(y, data = d, rates = two_rates()), "needs `age`")
  expect_error(person_years(y, data = d, year_breaks = c(2000, 2010)), "needs `year`")
  expect_error(
    person_years(y, data = d, age = age, age_breaks = c(10, 0)), "strictly increasing"
  )
  expect_error(person_years(y, data = d, scale = 0), "scale")
  expect_error(person_years(y, data = d, rates = data.frame(rate = 1)), "rate_table")
  by_sex <- rate_table(data.frame(sex = c("female", "male"), rate = c(0.1, 0.3)))
  expect_error(person_years(y, data = d[c("time", "status")], rates = by_sex), "needs those")
  expect_error(person_years(y, data = d, rates = by_sex), "isn't in the rate table")
  expect_error(
    person_years(Surv(c(1, 2), c(2, Inf), type = "interval2") ~ 1), "person_years"
  )
})
