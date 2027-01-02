# R and Python APIs

Python estimators are classes with `fit()` and trailing-underscore attributes. R estimators are
functions that take a formula and return S3 objects, read with the usual generics (`coef()`,
`vcov()`, `predict()`, `residuals()`, `as.data.frame()`, `quantile()`, `median()`). Shared
functions (`Surv()`, the tests, and the metrics) keep their names. This file records the mapping
and the places where the R package differs from the Python one on purpose.

## Mapping

| Python | R | Contract or fixtures |
|---|---|---|
| `KaplanMeier` | `kaplan_meier()` | [`kaplan_meier.md`](kaplan_meier.md) |
| `NelsonAalen` | `nelson_aalen()` | the cumulative hazards in `km_*` |
| `KernelHazard` | `kernel_hazard()` | `kernel_hazard_muhaz`, `kernel_hazard_lung` |
| `Turnbull` | `turnbull()` | `turnbull_veteran_km_equivalence` |
| `life_table()` | same name | `life_table` |
| `person_years()`, `RateTable` | `person_years()`, `rate_table()` | `person_years` |
| `event_table()` | `event_table()` | |
| `logrank_test()`, `pairwise_logrank_test()`, `trend_test()`, `maxcombo_test()` | same names | `logrank_*`, `grho_lung_sex_rho1`, `maxcombo_lung_sex`, `pairwise_logrank_veteran`, `trend_lung_ecog`, `weighted_logrank` |
| `rmst_test()`, `rmst_diff()`, `pairwise_rmst_test()` | same names | `rmst_twogroup_lung`, `rmst_margin_lung` |
| `km.rmst(tau)`, `km.rmrl(s, tau)` | `rmst(fit, tau)`, `rmrl(fit, s, tau)` | `rmst` |
| `CoxPH` | `cox_ph()` | `cox_*` (including `cox_weighted_residuals`), `predict_*`, `robust_default_weights` |
| `CoxPH.baseline_hazard()` | `baseline_hazard(fit)` | `cox_basehaz_ci`, `cox_diag_*` |
| `CoxPH.cox_zph()` | `cox_zph(fit)` | `cox_zph_windowed` |
| `anova()` | `anova(fit, ...)`, a method for the `anova()` generic | `cox_anova` |
| `CoxPH.adjusted_survival()` | `adjusted_survival(fit, ...)` | `cox_adjusted_survival` |
| `CoxPH(ties="exact")`, `CoxPH.fit(offset=)` and `offset()` terms | `cox_ph(ties = "exact")`, `offset()` terms or `offset =` | `cox_offset_exact`. The baseline hazard of an offset fit is at an offset of 0 in both packages, where `basehaz(centered = FALSE)` is at the mean offset |
| `CoxPH.fit(frailty=, frailty_cluster=)`, `CoxPH.frailty_test()` | `cox_ph()` with a `frailty()` term or the same arguments, `frailty_test(fit)` | checked against the Python values (lung by `inst`, and simulated clusters) |
| `RoystonParmar` | `royston_parmar()` | `rp_weibull_anchor`, `rp_loglogistic_anchor`, and the Python values for larger `df` |
| `AalenAdditive`, `AalenAdditive.cumulative_coefficients()` | `aalen_additive()`, `cumulative_coefficients(fit)` | `aalen_lung_age_sex`, `aalen_veteran`, and `aareg()` for weighted and counting-process fits |
| `CensoringDistribution` | `censoring_distribution()`, with `predict()`, `weights()`, and `as.data.frame()` | `ipcridge_lung`, and `survfit()` for weighted curves |
| `BuckleyJames` | `buckley_james()` | checked against the Python values, and against `lm()` without censoring |
| `PiecewiseExponential`, `PiecewiseExponential.baseline_hazard()` | `piecewise_exponential()`, `baseline_hazard(fit)` | `glm()` on the split data, the exponential `aft()`, and the Python values |
| `DiscreteTime`, `DiscreteTime.baseline_hazard()` | `discrete_time()`, `baseline_hazard(fit)` | `discrete_time_lung` (binomial `glm()` on the person-period data) |
| `MixtureCure` | `mixture_cure()` | `cure_ph_e1684`, `glm()` and `coxph()` for the EM steps, and the Python values |
| `IPCRidge` | `ipc_ridge()` | `ipcridge_lung`, and `lm()` for the unpenalized and unstandardized fits |
| `AFT` | `aft()` | `aft_*` (the generalized gamma in `aft_gengamma`), `aft_residuals_*`, `predict_*`, `aft_censored_*` for left- and interval-censored responses, `aft_delayed_entry` for counting-process responses (delayed entry, with a weighted fit for R), and `aft_location` for the location-scale distributions `"extreme"`, `"logistic"`, and `"gaussian"` (its weighted fit is replayed in Python by repeating each row by its weight) |
| `AFT.test_distributions()` | `test_distributions(fit)` | the nested fits in `aft_gengamma` and `aft_censored_gengamma`, and the fits in `aft_delayed_entry` |
| `Tobit` | `tobit()` | `tobit` (survreg on the interval-censored response, and censReg for the Gaussian fits), with the observed means checked by numerical integration |
| `RMSTRegression` | `rmst_regression()` | `rmst_regression` (survRM2's `rmst2()` for the IPCW fits with the censoring curves by arm, its steps with one curve for the pooled fits, and survival's `pseudo()` with geepack's `geeglm()` for the pseudo-value fits), and the published CAMIS values |
| `Parametric`, `compare_distributions()` | `parametric()`, `compare_distributions()` | `parametric_*`, `parametric_censored_*` for left- and interval-censored responses, and the intercept-only fits in `aft_delayed_entry` |
| `AalenJohansen`, `grays_test()` | `aalen_johansen()`, `grays_test()` | `cif_mgus2`, `cif_edges` (limits where the estimate is 0 or 1), `grays_test_*` |
| `FineGray` | `fine_gray()` | `finegray_mgus2_pcm` |
| `CauseSpecificCox` | `cause_specific_cox()` | `cox_ph()` and `coxph()` on the recoded response, and the Python values |
| `MultiState` | `multi_state()` | `multistate_mgus2` |
| `CoxNet` | `cox_net()` | checked against the Python values (lasso fits to about `1e-9`, ridge and elastic-net fits to about `1e-5`, with the same stopping rule), the optimality (KKT) conditions, and `cox_ph()` without a penalty |
| `cv_coxnet()`, `CoxNetCVResult` | `cv_coxnet()`, a `cv_coxnet` object | each fold's score rebuilt from the recorded folds, and the Python penalizer path |
| `PenalizedFineGray` | `penalized_fine_gray()` | checked against the Python values (to about `1e-5`), the optimality (KKT) conditions, and `fine_gray()` without a penalty |
| `SurvivalTree` | `survival_tree()` | checked against the Python values, `survdiff()`'s log-rank statistic at every split, and `kaplan_meier()` and `nelson_aalen()` in every leaf |
| `RandomSurvivalForest`, `ExtraSurvivalTrees`, `variable_importance()` | `random_survival_forest()`, `extra_survival_trees()`, `variable_importance()` | the bagging, ensemble curves, out-of-bag concordance, and permutation importance rebuilt by hand |
| `GradientBoostingSurvivalAnalysis` | `gradient_boosting_survival_analysis()` | checked against the Python values, `coxph()`'s martingale residuals and Breslow baseline, and a brute-force search for each split |
| `SurvivalBoost` | `survival_boost()` | the sampled horizons, class targets, censoring weights, and trees (with their Newton-step leaves) of each round rebuilt by hand |
| `CompetingRiskForest` | `competing_risk_forest()` | checked against the Python values, the composite log-rank statistic computed from its definition for the best split, and `aalen_johansen()` in every leaf. The bagging, ensemble curves, out-of-bag concordance, and permutation importance rebuilt by hand |
| `split_episodes()` | same name | the time-varying `cox_ph()` fit of pbcseq in `tvc_pbcseq`, and the interval rules checked on small cases |
| `first_event()` | same name | the mgus2 response built by hand, and `fine_gray()` on it in `finegray_mgus2_pcm` |
| `CoxPH.predict(trajectory=)` | `predict(fit, trajectory = )` | `tvc_trajectory_subj1`, `survfit()` with `id` for the estimates, and the delta method with a numerical derivative for the standard errors |
| `concordance_index()`, `concordance_index_ipcw()` | same names | `cox_diag_efron`, `concordance_weights_lung`, `concordance_ipcw_lung` |
| `brier_score()`, `integrated_brier_score()` | same names | `brier_lung` |
| `time_dependent_auc()`, `integrated_auc()`, `calibration()` | same names | `td_auc_lung` |
| `*_incidence()` metrics, `accuracy_in_time()` | same names | `calibration_incidence_mgus2`, otherwise checked against the Python values |
| `concordance_index_ci()`, `concordance_index_compare()` | same names | `concordance_ci_ij` |
| `d_statistic()` | same name | `d_statistic` |
| `score_cr()` | same name | checked against the Python values |
| `logrank_n_events()`, `logrank_power()`, `logrank_sample_size()` | same names | checked against the Python values |
| `simulate_competing_risks()` | same name | the latent times checked against the data, and the parameters recovered by `cox_ph()` and `aft()` |
| `AFT.simulate()`, `Parametric.simulate()`, `RoystonParmar.simulate()`, `CoxPH.simulate()` | `simulate()` methods for `aft`, `parametric`, `royston_parmar`, and `cox_ph` fits | `simulate_inverse` (survreg's quantiles at fixed draws, and the first crossing of survfit's curves), each model's own quantiles and curves, and the coefficients recovered by refitting |
| `cross_validate()` | same name | each fold's score rebuilt from the recorded folds |
| `bootstrap()`, `BootstrapResult` | `bootstrap()`, a `greenwood_bootstrap` object | estimates checked against the Python values, standard errors to within the Monte Carlo error |
| `event_time()`, `new_event_time()`, `extract_time()`, `extract_status()`, `as_surv()` | same names | [`event_time.md`](event_time.md) and its conformance cases |
| `duration()` | `duration(start, end, unit)` | the elapsed times checked by hand in each unit |
| `load_dataset()` | lazy data: `bladder`, `bladder2`, `colon`, `e1684`, `lung`, `mgus2`, `ovarian`, `pbc`, `pbcseq`, `us_mortality`, `veteran` | the same values as the Python copies in `python/greenwood/data/`, and the factor levels in its `levels.json` |
| `tidy()`, `glance()`, `augment()` | methods for the generics package's `tidy()`, `glance()`, and `augment()`, re-exported | each model's own tables and fields, and the `glance()` values on lung against the Python values |
| `CoxPH.influence_diagnostics()`, `CoxPH.smooth_hr()` | `influence_diagnostics(fit)`, `smooth_hr(fit, term)` | checked against the Python values (the `smooth_hr()` curves and limits to about `1e-14`, with strata and clusters) |
| `greenwood.viz`: `plot_survival()`, `plot_cif()`, `plot_predicted_survival()`, `plot_forest()`, `plot_influence()`, `plot_schoenfeld()`, `plot_smooth_hr()`, `plot_weibull()`, `risk_table()`, `get_risk_table_frame()`, `theme_survival()`, `theme_forest()` | same names, drawn with ggplot2 | each plot's layers and the data it draws, and the numbers at risk against the risk sets |

## Not yet in R

The `Outcome` layer, which R's formulas cover (see the adaptations below).

## Adaptations

| Python | R | Why |
|---|---|---|
| `fit(surv, data=)` with a formula string or `Outcome` | `fn(formula, data, weights, subset, na.action)` | R's model-frame conventions. Rows dropped by `na.action` are counted in `fit$n_dropped`. |
| a formula's right-hand side is evaluated by formulaic: `C(x)` for a factor, and its stateful transforms `poly()`, `scale()`, `center()`, and `bs()`, whose fitted state `predict()` reuses. `^` inside a call such as `I(age^2)` is a power, and dotted names such as `ph.ecog` work anywhere. Term names are formulaic's, such as `C(ph.ecog)[T.1.0]` and `I(age ** 2)` | R's own model frame, with `factor(x)`, `poly()`, `scale()`, and `splines::bs()`, and names such as `factor(ph.ecog)1` and `I(age^2)` | Each language's own formula evaluator. The fits agree. |
| `se`, `lower_ci`, `upper_ci` in the RMST comparisons | `std_error`, `conf_low`, `conf_high` | One set of names across every R table. |
| `RateTable(data, age=, year=)`, a class | `rate_table(data, age = , year = )`, a function returning a `rate_table` object | R constructors are functions. The arguments and the rates array agree. |
| `person_years(age="age", year="dxyr")` with column names, and `by=` | `person_years(age = age, year = dxyr)` evaluated in `data`, and the formula's right-hand side | R's model-frame conventions, as for `weights`. |
| `maxcombo_test(weights=[(rho, gamma), ...])` | `maxcombo_test(rho = c(...), gamma = c(...))` | `weights` means case weights in R. |
| test `method` strings such as `"G-rho test (rho=1, gamma=0)"`, `"Modestly weighted log-rank test (s_star=0.5)"`, and `"Tarone-Ware trend test"` (`"Linear trend test"` by default) | `"G-rho test (rho = 1, gamma = 0)"`, `"Modestly weighted log-rank test (s_star = 0.5)"`, and `"Tarone-Ware test for trend"` (`"Log-rank test for trend"` by default) | R's spacing around `=`. The statistics agree. |
| MaxCombo p-value from Sobol points | from a deterministic lattice rule | Same value to about `1e-5`, reproducible without a seed or mvtnorm. |
| Cox and AFT predictions with one `subject_i` column per subject (and `subject_i_lower`, `subject_i_upper`) | long data frames: `subject`, `strata`, then `time` (or `p`, `tau`), `estimate`, and the limits. Expected event counts have no `std_error`, as in Python | Same layout for one subject or many, as in [`results.md`](results.md). |
| `CoxPH.cox_zph(transform="identity")` by default | `cox_zph(fit, transform = "km")` by default | The Kaplan-Meier transform is the usual default in R and is less sensitive to outlying times. |
| `frailty_effect_`, `frailty_levels_`, `frailty_theta_`, `frailty_lrt_stat_`, `frailty_lrt_p_value_` | `fit$frailty`: `distribution`, `cluster`, `theta`, `effects` (named by cluster), `test` (`statistic`, `df`, `p_value`), `iterations`, `converged` | One list for the frailty, with the test laid out as the other `cox_ph()` tests. |
| `frailty_test()` gives a dict (`theta`, `lr_statistic`, `df`, `p_value`) | a one-row data frame: `distribution`, `theta`, `statistic`, `df`, `p_value` | One set of names across every R table. |
| `CoxPH.fit(offset=)` with a column name, an expression string such as `"log(dose)"`, or values | `cox_ph(offset = log(dose))` evaluated in `data`, as for `weights`, or `offset()` terms | R's model-frame conventions. In both, an offset given as values can't be found for `newdata`, and giving the offset both ways is an error. |
| `strata=` argument when predicting from a stratified Cox model | strata read from the `strata()` variables in `newdata` | The formula already names them. |
| `baseline_hazard()` columns `strata`, `time`, `cumhaz`, `survival` | `strata`, `time`, `n_risk`, `n_event`, `estimate` (the cumulative hazard), `std_error`, `conf_low`, `conf_high` | The same columns as `nelson_aalen()`. |
| `predict(type="lp")` | a plain numeric vector for `cox_ph()`, `aft()`, and `fine_gray()`. Other types give data frames | As `predict.lm()` and the base generics do. |
| `CoxPH.predict(type="lp" or "risk", ci=True)`: one row per subject with `subject`, `estimate`, `std_error`, `conf_low`, `conf_high` | no counterpart. `predict(fit, type = "lp")` and `type = "risk"` give only the plain vector | Not yet ported. The standard errors are checked against `fixtures/r/cox_predict_se.json`. |
| AFT `score`, `dfbeta`, and `dfbetas` residuals leave out the case weights | include them | Matches `cox_ph()`, where the weights enter the score. |
| AFT `score`, `dfbeta`, and `dfbetas` residuals have a column per coefficient | a column per parameter, adding `log(scale)`, `Q` for the generalized gamma, and the threshold | One column for each row of `vcov()`. The coefficient columns agree. |
| AFT `print()` and `as.data.frame(exponentiate = TRUE)` have no counterpart | `print()` shows a `time_ratio` column, and `exponentiate = TRUE` gives time ratios. Neither applies to the location-scale distributions, whose coefficients are differences in time: the column is left out and `exponentiate = TRUE` is an error | A time ratio needs a model for the log of the time. |
| AFT survival limits apply `conf_type` (`"log-log"` or `"plain"`) to the survival probability | limits on the scale of the standardized log time `z`, mapped through the error distribution's survival function | The limits stay in [0, 1] for every distribution. For the Weibull and the exponential, `log(-log S) = z`, so they match Python's `"log-log"`. The standard errors agree. |
| `Parametric` limits on the natural scale | positive parameters (shape, scale, rate, sigma) get limits on the log scale | The limits stay positive. |
| `FineGray.predict_cumulative_incidence()` wide | `predict(fit, newdata, type = "cif", times)` long: `subject`, `time`, `estimate` | Same as the Cox predictions. |
| `FineGray.naive_vcov_` | `fit$naive_var`, with `vcov()` giving the robust variance | R names. |
| `MultiState.to_frame()` wide, one column per state | `as.data.frame()` long: `strata`, the grouping variables, `state`, `time`, `estimate` | Same layout for any number of states and groups. |
| `MultiState.fit(start, stop, state, event)` needs every row's starting state | `istate` is optional, and without it every row starts in the state `"(s0)"` | Competing-risks data then need no extra column. |
| metrics take a `Surv`, an `Outcome`, or a formula string with `data=` | metrics take a `Surv()` object, such as `Surv(lung$time, lung$status)` | The predictions are vectors or matrices, not columns of `data`, so a formula adds nothing. |
| `nan` for unidentified Turnbull values | `NA` | |
| `concordance_index_ci()` gives a `ConcordanceResult` (`estimate`, `se`, `ci_low`, `ci_high`, `conf_level`, `n`) | a one-row data frame: `estimate`, `std_error`, `conf_low`, `conf_high`, `n` | One set of names across every R table. |
| `concordance_index_compare()` gives a `ConcordanceCompareResult` (`delta`, `se`, `ci_low`, `ci_high`, `z`, `pvalue`) | a one-row data frame: `difference`, `std_error`, `conf_low`, `conf_high`, `statistic`, `p_value` | As `rmst_diff()`. |
| `score_cr()` labels `brier(t)` with `t` rounded to a whole number, and has an `se` column | `t` as `format()` gives it, and a `std_error` column | Fractional times keep distinct labels. |
| `bootstrap(seed=)` | no `seed` argument. Call `set.seed()` first | R's convention for random numbers. The resamples differ from Python's, so only the estimates agree exactly. |
| `bootstrap(by=)` | groups from the formula's right-hand side. The result records the two `groups` | Both take the first group minus the second, in the group order of [`results.md`](results.md#group-order). |
| `BootstrapResult.se`, `to_frame()` | `std_error`, `as.data.frame()` | One set of names across every R table. |
| `cross_validate(CoxPH(), surv, covariates, seed=)` with an unfitted estimator | `cross_validate(cox_ph, formula, data, ...)` with the model function, its other arguments in `...`, and `set.seed()` for the folds | R passes functions, not estimator objects. `cox_ph()`, `cox_net()`, `aft()`, `royston_parmar()`, the survival trees and forests, and `gradient_boosting_survival_analysis()` are supported. |
| `cross_validate(metric=)` gives a flat dict and `metrics=` a nested one, with `std` | one `metrics` argument and one layout: `results` (`metric`, `mean`, `sd`) and long per-fold `scores` (`fold`, `metric`, `score`), plus the `folds` | One result layout whatever the number of metrics. |
| `simulate_competing_risks(seed=)` gives a `SimulatedCompetingRisks` (`surv`, `covariates`, `latent_times`, `censoring_time`) | a data frame (`time`, `event` as a factor with first level `"censor"`, and `x1`, `x2`, ...) with `latent_times`, `censoring_time`, and `coef` attributes. Call `set.seed()` first | The data frame goes straight into a formula, such as `fine_gray(Surv(time, event) ~ x1, data = sim, cause = "cause1")`. |
| `RoystonParmar.predict()`, `predict_quantile()`, `predict_median()`, `predict_expectation()`, with `newdata=None` for a subject whose covariates are all 0 | `predict(fit, newdata, type = "survival", "hazard", "cumhaz", "quantile", "expectation", or "lp")`, long, always with `std_error` and limits. Without `newdata`, the rows the model was fit to | The same layout and default as the other R models. |
| `RoystonParmar` fit by BFGS with a numerical Hessian | Newton-Raphson with the analytic Hessian | The likelihood is concave, so Newton's steps reach its maximum. Estimates agree to about `1e-5`. |
| `RoystonParmar` restricted-mean limits are the estimate plus or minus `z` standard errors | limits on the log scale | As `aft()`. The standard errors agree. |
| `RoystonParmar` drops rows with a time of 0, and takes no weights | an error for times of 0, and `weights` | As `aft()`. |
| `AalenAdditive(test=)` takes `"aalen"`, `"variance"`, or `"nrisk"`, with `"variance"` giving the same values as `"aalen"` | `test = "aalen"` or `"nrisk"` | An option that changes nothing is left out. |
| `AalenAdditive.to_frame()` columns `term`, `slope`, `coef`, `se`, `z`, `p` | `as.data.frame()`: `term`, `slope`, `estimate`, `std_error`, `statistic`, `p_value`, `conf_low`, `conf_high` | One set of names across every R table. |
| `AalenAdditive.cumulative_coefficients()` wide, one row per event (tied events have a row each) | long: `term`, `time`, `n_risk`, `n_event`, `estimate`, `std_error`, `conf_low`, `conf_high`, one row per distinct time | The same layout as the other curves. The standard errors are the root summed squared increments. |
| `AalenAdditive.predict()` wide, without standard errors | long: `subject`, `time`, `estimate`, `std_error`, `conf_low`, `conf_high` | As the other models. The variance of the cumulative hazard sums the outer products of the increments. |
| `AalenAdditive.n_event_times_used_` counts the events used | `fit$n_times` counts the distinct event times used | As `aareg()`. |
| `AalenAdditive` takes no weights | `weights`, with `nmin` compared with the weight at risk | As `aareg()`. |
| `CensoringDistribution.survival(times)`, `.survival_left(times)`, `.weights(tau=)` | `predict(object, times, left = FALSE)` and `weights(object, tau = Inf)` | R's generics. |
| `CensoringDistribution.to_frame()` lists only the censoring times | `as.data.frame()`, the same | |
| `IPCRidge` takes no weights | `weights` multiply the IPC weights and weight the censoring curve and the standard deviations, so whole-number weights act as copies | As the other R models. |
| `IPCRidge.predict()` | `predict(fit, newdata, type = c("lp", "response"))`, a numeric vector | As `predict.lm()`. |
| `BuckleyJames(n_boot=, seed=)` | `buckley_james(n_boot = )`, with `set.seed()` for the resamples | R's random number generator. Resamples with no events or collinear covariates are left out. |
| `BuckleyJames` drops rows with a time of 0, and takes no weights | an error for times of 0, and `weights` | As `aft()`. |
| `BuckleyJames.predict(type="survival")` wide, with `times` required | long: `subject`, `time`, `estimate`, with `times` required | As the other models. |
| `PiecewiseExponential` drops rows with a time of 0 | an error for times of 0 | As `aft()`. |
| `PiecewiseExponential.predict(type="survival" or "cumhaz")` wide, without standard errors | long: `subject`, `time`, `estimate`, `std_error`, `conf_low`, `conf_high`, with limits built on the log cumulative hazard | As the other models. |
| `PiecewiseExponential.baseline_hazard()` columns `start`, `stop`, `hazard`, `log_hazard` | the same, then `std_error` (of the log hazard), `conf_low`, `conf_high` | |
| `PiecewiseExponential.lr_stat_` | `fit$lr_test` (`statistic`, `df`, `p_value`) | Laid out as the `cox_ph()` tests. |
| `PiecewiseExponential` with breaks leaving an interval without follow-up fails in the linear algebra | an error naming the interval, and a warning for an interval with no events | |
| `DiscreteTime.predict(type="survival" or "hazard", ci=True)` wide, with `subject_i_lower` and `subject_i_upper` and no standard errors | long: `subject`, `period`, `estimate`, `std_error`, `conf_low`, `conf_high`, always with the limits | As the other models. |
| `DiscreteTime.lr_stat_`, `lr_p_value_` | `fit$lr_test` (`statistic`, `df`, `p_value`) | Laid out as the `cox_ph()` tests. |
| `MixtureCure().fit(surv, latency, cure=[...], nboot=100)`, with the resamples seeded by 42 | `mixture_cure(formula, cure = ~ ..., n_boot = 100)`, the latency covariates on the right of `formula`, and `set.seed()` for the resamples | R's formula and random number conventions. `n_boot = NULL` skips the bootstrap. |
| `MixtureCure(emmax=, eps=)` | `max_iter`, `tol` | The names of the other R models. A fit that runs out of iterations warns and records `converged = FALSE`. |
| `MixtureCure.predict_cure_prob()`, `predict_survival()` wide | `predict(fit, newdata, type = "uncured")` (a vector), `type = "survival"` (long: `subject`, `time`, `estimate`), and `type = "lp"` | As the other models. |
| `MixtureCure.to_frame()` columns `submodel`, `term`, `coef`, `se`, `z`, `p` | `as.data.frame()`: `submodel`, `term`, `estimate`, `std_error`, `statistic`, `p_value`, `conf_low`, `conf_high`. `coef()` names them `cure.` and `latency.` | One set of names across every R table. |
| `MixtureCure` takes no weights | `weights`, in both models and the baseline survival, so whole-number weights act as copies | As the other R models. |
| `CauseSpecificCox(cause=...)`, with `cause` required | `cause_specific_cox(formula, data, cause = 1, ...)`, the arguments in `...` going to `cox_ph()` | The first cause is the usual one to model. |
| `CauseSpecificCox` wraps a `CoxPH` in `cox_`, and delegates attributes to it | the result is also a `cox_ph` object, so every `cox_ph()` method works on it, with `cause` and `states` added | S3 inheritance. `cross_validate()` rejects it, as it does the Python one. |
| `CauseSpecificCox.__repr__` header | `print()` starts `<cause_specific_cox>` and names the cause modeled | As the other R models. |
| `CoxNet` objective divides the log partial likelihood by `n`, and centers and scales the covariates without the weights | divides by the total weight, with weighted means and standard deviations, so whole-number weights act as copies | As the other R models. Without weights the fits are the same. |
| `CoxNet.predict(type="survival")` wide, defaulting to the event times | long: `subject`, `time`, `estimate`, defaulting to every distinct time (`fit$times`) | As the other models. |
| `CoxNet.to_frame()`, `effective_df()`, `aic()`, `bic()` | `as.data.frame()` (`term`, `estimate`, `hazard_ratio`), `fit$effective_df`, and `logLik()`, `AIC()`, `BIC()` with the effective degrees of freedom and `nobs()` the number of events | R's generics. |
| `CoxNet` has no strata, clusters, or offsets | `strata()`, `cluster()`, and `offset()` terms are errors | They aren't taken as covariates by mistake. |
| `cv_coxnet(seed=)`, with the fold fits ignoring the weights | `set.seed()` for the folds, and the weights passed to every fold fit | R's convention for random numbers, and the weights mean the same in every fit. |
| `CoxNetCVResult.penalizers_`, `mean_scores_`, `std_scores_`, `n_nonzero_`, `to_frame()` | `cv$path` (`penalizer`, `mean_score`, `std_score`, `n_nonzero`), `as.data.frame()`, and the per-fold `cv$scores` (`penalizer`, `fold`, `score`, `n_nonzero`) with the `folds` | As `cross_validate()`. |
| `PenalizedFineGray(cause=...)`, with `cause` required | `penalized_fine_gray(formula, data, cause = 1, ...)` | As `fine_gray()`. |
| `PenalizedFineGray.predict()` and `predict_cumulative_incidence()` (wide) | `predict(fit, newdata, type = c("lp", "risk", "cif"), times)`, the cumulative incidence long (`subject`, `time`, `estimate`) | As `fine_gray()`. |
| `PenalizedFineGray` keeps no likelihood | `fit$loglik` (the log pseudo partial likelihood) | As `cox_net()`. |
| `PenalizedFineGray.to_frame()` | `as.data.frame()`: `term`, `estimate`, `hazard_ratio` | R's generics. |
| `random_state=` on the trees, forests, and boosting models, and `variable_importance(random_state=)` | no `random_state`. Call `set.seed()` first | R's convention for random numbers. The fits that draw none (a `"best"` tree trying every feature, and the Cox gradient boosting without `subsample` or `max_features`) agree with Python's. |
| `engine="numpy"` or `"numba"` for the split search | no `engine` argument | One implementation in base R. |
| A tree trying every feature still visits them in a random order | it visits them in column order and draws no random numbers | A tree is then the same whatever the state of the generator. Ties (split scores within a relative 1e-9 in both, as with equivalent columns such as `ph.ecog` and `ph.karno` in lung) go to the first column, where Python's go to the first in its order, so their importance can be shared out differently. The predictions agree. |
| `SurvivalTree`, forest, and `GradientBoostingSurvivalAnalysis` `predict(type="survival")` and `"cumulative_hazard"`, wide | `predict(fit, newdata, type = c("risk", "survival", "cumhaz"), times)`, the curves long (`subject`, `time`, `estimate`), defaulting to the event times | As the other R models. The Cox gradient boosting also has `type = "lp"`. |
| Covariates that are NaN go right at every split | rows with a missing covariate get `NA` predictions | No prediction is made up for them. |
| `RandomSurvivalForest.oob_score_`, `variable_importance()` | `fit$oob_score` (`NA` unless `oob_score = TRUE`), and `variable_importance(fit, n_repeats = 5)`, a data frame (`term`, `importance`) sorted by importance | R's names. The Cox gradient boosting's `variable_importance()` is its normalized reduction in squared error, as in Python. |
| `survival_tree()` and the forests have no table of their splits | `as.data.frame()` of a tree: `node`, `depth`, `term`, `threshold`, `left`, `right`, `n`, `n_event` | So a tree can be read. |
| `SurvivalBoost.predict_cumulative_incidence()` (a 3-D array or wide frame), `predict_survival_function()`, and `predict_proba(time_horizon=)`, with `newdata` required | `predict(fit, newdata, type = c("cif", "survival"), times)`, long (`subject`, `cause`, `time`, `estimate` for the causes, ordered by subject, cause, then time), defaulting to the rows the model was fit to and the time grid | As the other R competing-risks models. |
| `CompetingRiskForest.predict(cause=)` (wide, with `cause` required when there are several) and `predict_risk(cause=)`, with `newdata` required | `predict(fit, newdata, type = c("cif", "risk"), cause = 1, times)`, the curves long (`subject`, `time`, `estimate`), defaulting to the first cause, the rows the forest was grown on, and the event times | As `fine_gray()` and the other R forests. |
| `CompetingRiskForest.oob_score_` and `variable_importance()` for the first cause | `fit$oob_score` for the first cause (`NA` unless `oob_score = TRUE`), and `variable_importance(fit, cause = 1, n_repeats = 5)` | Any cause's importance can be had. |
| `split_episodes(..., format=)` | no `format`, and a data frame back | R has one data frame type. |
| `split_episodes()` rejects a categorical `event` | a factor `event`, its first level meaning censored | Python's censored intervals carry 0, which a categorical column can't hold. |
| `first_event(endpoints={name: (time, event)})` | `first_event(list(name = list(time, event)))` | R has no tuples, and a named list keeps the endpoint order. A row with a missing endpoint time gives a missing response, so `na.action` drops it. |
| `Outcome.first_event()` for a formula | `first_event()` on the left of the formula, its columns found in `data` | R formulas evaluate the response in `data`. |
| `CoxPH.predict(trajectory=, strata=, ci=)` gives `time` and survival columns, with `type="survival"` only | `predict(fit, trajectory = , type = c("survival", "cumhaz"), times)`, long (`subject` 1, `strata`, `time`, `estimate`, `std_error`, `conf_low`, `conf_high`), the upper survival limit capped at 1 | As the other Cox predictions. The strata come from `trajectory` and can change between intervals, and overlapping intervals are an error. |
| `Outcome` objects (`Outcome.right()`, `.interval()`, `.counting()`, `.competing()`) and formula strings | R formulas with `Surv()`, `event_time()`, `first_event()`, or `duration()` on the left | R's formulas already name the response and evaluate it in `data`. |
| `duration("enroll", "exit", unit=)` names two columns, computed when the data is read | `duration(enroll, exit, unit = )` computes the elapsed times from the vectors, in a formula or on its own | R evaluates the call in `data`, so it needs no deferred spec. |
| `load_dataset("lung", backend=)` | lazy data, such as `lung` once the package is attached | R's convention for package data. Factor columns are factors, with the levels of the Python package's categoricals. |
| `tidy()`, `glance()`, `augment()` from a registry in `greenwood.summaries` | S3 methods for the generics package's generics, so they work alongside broom | R's dispatch. |
| AFT `glance()` has a `method` column | no `method` column | The distribution is in `dist`. |
| AFT `glance()` has a `Q` column only for the generalized gamma, and a `threshold` column only for a three-parameter fit | always `Q` (`NA` for the other distributions) and `threshold` (0 without one) | The same columns for every distribution. |
| `Tobit(left=, right=, dist=).fit(response, covariates, data=, weights=)` | `tobit(formula, data, weights, left = , right = , dist = )` | R's formula interface, as `aft()`. The coefficients, `vcov()`, and predictions agree. |
| `Tobit.loglik_`, `aic_`, `bic_` | `fit$loglik` (the intercept-only model and the fit), `fit$lr_test`, and `logLik()`, `AIC()`, `BIC()` | As `aft()`. `glance()` has the same columns. |
| `RMSTRegression(tau=, method=, link=, estimand=).fit(surv, covariates, data=, censoring_strata=)` | `rmst_regression(formula, data, tau = , method = , link = , estimand = , censoring_strata = )` | R's formula interface. `censoring_strata` is evaluated in `data`, as `weights` is elsewhere. |
| `RMSTRegression.weights_`, `pseudo_values_` (`None` for the other method) | `fit$weights`, `fit$pseudo_values` (`NULL` for the other method) | R's list elements. |
| `AalenAdditive` `glance()` counts the events used | `n_times`, the distinct event times used | As `fit$n_times`. |
| curve `glance()` (Kaplan-Meier, Nelson-Aalen, Aalen-Johansen) has a `strata` column | `strata`, then the grouping variables | As the curves' own tables. |
| no `tidy()` or `glance()` for a single survival tree, or `tidy()` for the tests | `tidy()` and `glance()` for `survival_tree()`, and `tidy()` for the log-rank, MaxCombo, and RMST tests | Every R result can be tidied. |
| `CoxPH.smooth_hr()` table columns `log_hr`, `log_hr_lower`, `log_hr_upper` (or `hr_*`) | `as.data.frame(curve, scale = "log_hr" or "hr")`: the covariate, `log_hr` (or `hr`), `conf_low`, `conf_high`. The object keeps the `log_hr_lower`, `hr_lower`, ... fields | One set of names across every R table. |
| `plot_survival()` and `plot_predicted_survival()` in Altair or plotnine, `plot_cif()`, `plot_weibull()` in Altair | ggplot2 for every plot | R's usual plotting system. The plots can be extended with `+`. |
| `risk_table()` gives a great_tables table | a ggplot of the numbers at risk, which `plot_survival(risk_table = TRUE)` and `plot_cif(risk_table = TRUE)` stack under the curves with patchwork | patchwork is suggested, not imported. |
| `get_risk_table_frame(km)` for a Kaplan-Meier fit | `get_risk_table_frame(fit)` for `kaplan_meier()` or `aalen_johansen()` fits | Every cause shares one risk set. |
| `plot_predicted_survival(type="cumulative_hazard")` | `type = "cumhaz"` | As `predict()`. |
| `plot_forest()` takes a fitted model or a table | any model with a `tidy()` method, or a data frame with `term`, `estimate`, and `conf_low` and `conf_high` (or `ci_lower` and `ci_upper`) | The tidiers give the estimates. |
| `simulate(newdata, n_sim=, censor_time=, seed=)`, with `seed` an integer for NumPy's `default_rng()` | `simulate(fit, nsim = , seed = , newdata, censor_time = )`, with `seed` as in `stats::simulate()`: the generator's state is restored afterwards and kept in the `"seed"` attribute | R's `simulate()` generic. The two generators differ, so the same seed gives different draws in each package. Given the same draws, the times agree. |
| `CoxPH.simulate(strata=)` | strata read from the `strata()` variables in `newdata` | As the Cox predictions. |
| `Parametric.simulate(n=)` gives `sim`, `subject`, `time`, `status` | `simulate(fit, n = )` draws `n` subjects for each group, with `strata` and the grouping variables first and `subject` counted within each group | `parametric()` fits one distribution per group. |
| `RoystonParmar.simulate(newdata=None)` uses the rows the model was fit to, though its `predict(newdata=None)` is for a subject whose covariates are all 0 | the rows the model was fit to, as its `predict()` | A simulated study should look like the one that was fit. |
