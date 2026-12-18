<p align="center">
  <a href="https://rich-iannone.github.io/greenwood/">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/greenwood/main/assets/readme/hero.dark.svg">
    <img src="https://raw.githubusercontent.com/rich-iannone/greenwood/main/assets/readme/hero.light.svg" width="100%" alt="The Greenwood wordmark drawing itself in over a cascade of survival curves stepping down over time. Below it: 'Survival analysis for Python and R, with one API in both', then 24 estimators, 7 hypothesis tests, 15 accuracy metrics and 8 kinds of plot, then pip install greenwood, or pak::pak(&quot;rich-iannone/greenwood/r&quot;) in R.">
  </picture>
  </a>
</p>

<p align="center">
<a href="https://pypi.org/project/greenwood/"><img src="https://img.shields.io/pypi/v/greenwood?logo=python&logoColor=white&color=orange" alt="PyPI"></a>
<a href="https://pypi.org/project/greenwood/"><img src="https://img.shields.io/pypi/pyversions/greenwood.svg" alt="Python versions"></a>
<a href="https://pypistats.org/packages/greenwood"><img src="https://img.shields.io/pypi/dm/greenwood" alt="Downloads"></a>
<a href="https://choosealicense.com/licenses/mit/"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License"></a>
<a href="https://github.com/rich-iannone/greenwood/actions/workflows/ci.yml"><img src="https://github.com/rich-iannone/greenwood/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
<a href="https://github.com/rich-iannone/greenwood/actions/workflows/r-check.yml"><img src="https://github.com/rich-iannone/greenwood/actions/workflows/r-check.yml/badge.svg?branch=main" alt="R-CMD-check"></a>
</p>

<p align="center">
<a href="https://www.repostatus.org/#active"><img src="https://www.repostatus.org/badges/latest/active.svg" alt="Repo Status"></a>
<a href="https://rich-iannone.github.io/greenwood/"><img src="https://img.shields.io/badge/docs-project_website-blue.svg" alt="Documentation"></a>
<a href="https://github.com/rich-iannone/greenwood/graphs/contributors"><img src="https://img.shields.io/github/contributors/rich-iannone/greenwood" alt="Contributors"></a>
<a href="https://www.contributor-covenant.org/version/3/0/"><img src="https://img.shields.io/badge/Contributor%20Covenant-v3.0%20adopted-ff69b4.svg" alt="Contributor Covenant"></a>
</p>

<p align="center">
  <a href="https://rich-iannone.github.io/greenwood/"><strong>Documentation</strong></a> ·
  <a href="https://rich-iannone.github.io/greenwood/user-guide/get-started.html">User Guide</a> ·
  <a href="https://rich-iannone.github.io/greenwood/reference/">Python Reference</a> ·
  <a href="https://rich-iannone.github.io/greenwood/r/reference/">R Reference</a> ·
  <a href="https://rich-iannone.github.io/greenwood/user-guide/glossary.html">Glossary</a>
</p>

**Greenwood** is survival analysis for **Python and R, with one API in both**. Survival analysis
asks how long it takes for something to happen: a patient's relapse, a customer's cancellation, a
machine's failure. The hard part is that the story is often unfinished. Some patients are still well
when the study ends, and some customers haven't left yet. Greenwood is built to make the most of
that incomplete information, from a first look at survival curves through regression models and
machine learning to checking how well the predictions hold up.

The two packages share one design. The same ideas have the same names, the same options and the
same results, down to the column names of the tables. Each still feels at home in its language:
Python uses classes and methods, and R uses functions, formulas and the generics you already know.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/greenwood/main/assets/readme/curves.dark.svg">
    <img src="https://raw.githubusercontent.com/rich-iannone/greenwood/main/assets/readme/curves.light.svg" width="100%" alt="Kaplan-Meier curves for men and women in the lung dataset (228 patients with advanced lung cancer), drawn in with their 95% bands, censoring marks and a table of the numbers at risk. Beside them, three cards: median survival from km.median() is 270 days for men (95% CI 212 to 310) and 426 days for women (95% CI 348 to 550); the log-rank test gives a chi-squared of 10.33 on 1 df (p = 0.0013); and a Cox model of age and sex gives a hazard ratio for women of 0.599 (95% CI 0.431 to 0.831, p = 0.0022).">
  </picture>
</p>

## Installation

Python:

```bash
pip install greenwood
```

Greenwood needs Python 3.10 or later, and its core depends only on NumPy, SciPy and Narwhals. The
extras add formulas, plotting and the DataFrame libraries you want to use:

```bash
pip install "greenwood[pl,formula,altair]"   # Polars, formulas, and Altair charts
pip install "greenwood[all]"                 # everything, including pandas, PyArrow and plotnine
pip install "greenwood[fast]"                # a Numba kernel for faster survival forests
```

R (4.1.0 or later), from GitHub:

```r
# install.packages("pak")
pak::pak("rich-iannone/greenwood/r")
```

## Quick Start

The bundled `lung` dataset follows 228 patients with advanced lung cancer. Do men and women
survive equally long?

```python
import greenwood as gw

lung = gw.load_dataset("lung")

km = gw.KaplanMeier().fit("Surv(time, status) ~ sex", data=lung)
km.median()
```

```
┌────────┬───────┬──────────┬───────────┐
│ strata ┆ time  ┆ conf_low ┆ conf_high │
╞════════╪═══════╪══════════╪═══════════╡
│ sex=1  ┆ 270.0 ┆ 212.0    ┆ 310.0     │
│ sex=2  ┆ 426.0 ┆ 348.0    ┆ 550.0     │
└────────┴───────┴──────────┴───────────┘
```

Half the men have died by day 270, and half the women by day 426. A log-rank test says whether a
gap that large could be chance:

```python
gw.logrank_test("Surv(time, status) ~ sex", data=lung)
```

```
TestResult(method='Log-rank test', statistic=10.3267, df=1, p_value=0.001311)
```

It couldn't (p = 0.0013). Women may simply be younger, though, so a Cox model adjusts for age:

```python
cox = gw.CoxPH().fit("Surv(time, status) ~ age + sex", data=lung)
print(cox)
```

```
CoxPH (Cox proportional hazards model, ties='efron')

        coef  exp(coef)  se(coef)       z         p
age  0.01705      1.017  0.009223   1.848   0.06459
sex  -0.5132     0.5986    0.1675  -3.065  0.002178

n = 228, events = 165
Likelihood ratio test = 14.12 on 2 df, p = 0.0008574
```

At any moment, a woman's risk of death is 0.599 times a man's of the same age. From here,
`gw.plot_survival(km)` draws the curves, `gw.tidy(cox, exponentiate=True)` gives the hazard ratios
as a table, and `cox.cox_zph()` checks that the hazards really are proportional.

[Get started with Greenwood →](https://rich-iannone.github.io/greenwood/user-guide/get-started.html)

## One Analysis, Two Languages

The same analysis in R reads almost line for line like the Python, and it gives the same answers.
Every number above, and all 847 numbers this analysis produces, agree between the two packages to
within 1.6 × 10⁻¹².

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/greenwood/main/assets/readme/twins.dark.svg">
    <img src="https://raw.githubusercontent.com/rich-iannone/greenwood/main/assets/readme/twins.light.svg" width="100%" alt="The same survival analysis of the lung dataset in Python and in R, side by side and line for line: Kaplan-Meier curves, a log-rank test and a Cox model. Each step lights up on both sides, with the same result from each: medians of 270 and 426 days, a chi-squared of 10.3267, and a hazard ratio of 0.598566. Across all 847 numbers the analysis gives, the largest gap between the two packages is 1.6e-12.">
  </picture>
</p>

The names follow each language's habits: `gw.KaplanMeier().fit()` in Python is `kaplan_meier()` in
R, `gw.CoxPH()` is `cox_ph()`, and `km.median()` is `median(km)`. Results come back as S3 objects in
R, so `print()`, `predict()`, `tidy()` and `glance()` work as they would for any model. That makes it easy to share an analysis with a colleague who works in the other language, to
move a project from one to the other, or to check one against the other.

## Every Part of a Survival Analysis

Greenwood has 24 estimators, from the nonparametric curves to penalized regression and survival
forests. Each one below is a real fit to one of the bundled datasets.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/greenwood/main/assets/readme/gallery.dark.svg">
    <img src="https://raw.githubusercontent.com/rich-iannone/greenwood/main/assets/readme/gallery.light.svg" width="100%" alt="A grid of twelve real fits, each with its name in Python and in R: Kaplan-Meier curves (KaplanMeier()), a Nelson-Aalen cumulative hazard (NelsonAalen()), interval censoring (Turnbull()), a restricted mean survival difference (rmst_diff()), hazard ratios in a forest plot (plot_forest(cox)), a proportional-hazards check (cox.cox_zph()), a Weibull AFT model (AFT(&quot;weibull&quot;)), flexible hazards (RoystonParmar()), competing risks (AalenJohansen()), a cure model (MixtureCure()), elastic-net Cox paths (CoxNet()), and a survival forest (RandomSurvivalForest()).">
  </picture>
</p>

| To | Python | R |
| --- | --- | --- |
| Describe survival | `KaplanMeier`, `NelsonAalen`, `Turnbull` (interval-censored), `rmst_diff()` | `kaplan_meier()`, `nelson_aalen()`, `turnbull()`, `rmst_diff()` |
| Compare groups | `logrank_test()` (with Fleming-Harrington weights), `pairwise_logrank_test()`, `trend_test()`, `maxcombo_test()`, `rmst_test()` | the same names |
| Fit a Cox model | `CoxPH`, with `strata()`, `frailty()`, `cluster()` and time-varying covariates | `cox_ph()` |
| Check a Cox model | `cox.cox_zph()`, `cox.residuals()`, `cox.influence_diagnostics()`, `plot_schoenfeld()` | `cox_zph()`, `residuals()`, `influence_diagnostics()`, `plot_schoenfeld()` |
| Fit parametric models | `AFT` (Weibull, log-normal, log-logistic and more), `PiecewiseExponential`, `RoystonParmar`, `BuckleyJames`, `MixtureCure` | `aft()`, `piecewise_exponential()`, `royston_parmar()`, `buckley_james()`, `mixture_cure()` |
| Handle competing risks | `AalenJohansen`, `FineGray`, `CauseSpecificCox`, `MultiState`, `grays_test()` | `aalen_johansen()`, `fine_gray()`, `cause_specific_cox()`, `multi_state()` |
| Use machine learning | `CoxNet` and `cv_coxnet()`, `SurvivalTree`, `RandomSurvivalForest`, `ExtraSurvivalTrees`, `GradientBoostingSurvivalAnalysis` | `cox_net()`, `random_survival_forest()`, and so on |
| Plan a study | `logrank_sample_size()`, `logrank_power()`, `logrank_n_events()` | the same names |

[Kaplan-Meier →](https://rich-iannone.github.io/greenwood/user-guide/kaplan-meier.html) ·
[Comparing groups →](https://rich-iannone.github.io/greenwood/user-guide/comparing-groups.html) ·
[Cox regression →](https://rich-iannone.github.io/greenwood/user-guide/cox-regression.html) ·
[Parametric models →](https://rich-iannone.github.io/greenwood/user-guide/parametric-models.html) ·
[Competing risks →](https://rich-iannone.github.io/greenwood/user-guide/competing-risks.html) ·
[Machine learning →](https://rich-iannone.github.io/greenwood/user-guide/machine-learning.html)

## Which Model Predicts Best?

A model that fits well isn't always one that predicts well. Greenwood's 15 accuracy metrics score
any model's predicted survival curves on patients it hasn't seen, so a Cox model, a survival forest
and gradient boosting can be compared on equal terms.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/greenwood/main/assets/readme/evaluate.dark.svg">
    <img src="https://raw.githubusercontent.com/rich-iannone/greenwood/main/assets/readme/evaluate.light.svg" width="100%" alt="Four models of the pbc dataset fitted on 207 patients and scored on 103 held out. The Brier score of each over ten years draws in, one model at a time, and a leaderboard ranks them by integrated Brier score (lower is better) and concordance: Random forest, IBS 0.1169, C-index 0.807; Cox, IBS 0.1184, C-index 0.810; Boosting, IBS 0.1260, C-index 0.806; and Kaplan-Meier, the no-covariate baseline, IBS 0.1872, C-index 0.500.">
  </picture>
</p>

```python
import numpy as np
import greenwood as gw

terms = ["age", "bili", "albumin", "protime", "edema", "ast", "copper"]
pbc = gw.load_dataset("pbc").drop_nulls(subset=terms)
held_out = np.zeros(pbc.height, dtype=bool)
held_out[np.random.default_rng(2).choice(pbc.height, pbc.height // 3, replace=False)] = True
train, test = pbc.filter(~held_out), pbc.filter(held_out)

outcome = "Surv(time, status == 2)"
formula = f"{outcome} ~ " + " + ".join(terms)
times = np.linspace(200, 3600, 35)

models = {
    "Cox": gw.CoxPH(),
    "Random forest": gw.RandomSurvivalForest(n_estimators=300, min_samples_leaf=6, random_state=3),
    "Boosting": gw.GradientBoostingSurvivalAnalysis(
        n_estimators=150, learning_rate=0.05, max_depth=2, random_state=3
    ),
}
for name, model in models.items():
    pred = model.fit(formula, data=train).predict(test, type="survival", times=times)
    surv = pred.drop("time").to_numpy().T  # one row per patient, one column per time
    ibs = gw.integrated_brier_score(outcome, survival_prob=surv, times=times, data=test)
    c = gw.concordance_index(outcome, risk=1 - surv[:, 16], data=test)
    print(f"{name:<14} IBS {ibs:.4f}   C-index {c:.3f}")
```

```
Cox            IBS 0.1184   C-index 0.810
Random forest  IBS 0.1169   C-index 0.807
Boosting       IBS 0.1260   C-index 0.806
```

The forest predicts survival a little better over the ten years, while the Cox model ranks patients
by risk a little better, and is far easier to explain. Beyond these two, there's an IPCW
concordance and a test comparing two models' concordance, time-dependent AUC, calibration, and
versions of each for competing risks. `cross_validate()` runs k-fold cross-validation for the
regression models.

[Prediction performance →](https://rich-iannone.github.io/greenwood/user-guide/prediction-performance.html)

## Results as Data

Every model converts to the tables you'd expect from R's broom: `tidy()` for one row per
coefficient, `glance()` for one row per model, and `augment()` for one row per observation.

```python
gw.tidy(cox, exponentiate=True)
```

```
┌──────┬──────────┬───────────┬───────────┬──────────┬──────────┬───────────┐
│ term ┆ estimate ┆ std_error ┆ statistic ┆ p_value  ┆ conf_low ┆ conf_high │
╞══════╪══════════╪═══════════╪═══════════╪══════════╪══════════╪═══════════╡
│ age  ┆ 1.017191 ┆ 0.009223  ┆ 1.848078  ┆ 0.064591 ┆ 0.998969 ┆ 1.035747  │
│ sex  ┆ 0.598566 ┆ 0.167458  ┆ -3.06476  ┆ 0.002178 ┆ 0.431094 ┆ 0.831099  │
└──────┴──────────┴───────────┴───────────┴──────────┴──────────┴───────────┘
```

In Python, Greenwood reads pandas, Polars, PyArrow and DuckDB data through
[Narwhals](https://narwhals-dev.github.io/narwhals/), and pandas is never required. Every method
that returns a table takes `format=` (`"pandas"`, `"polars"` or `"pyarrow"`) to choose the library
it comes back in. In R, the same tables are ordinary data frames.

## Plots

In Python, the plots are [Altair](https://altair-viz.github.io/) charts, and all but
`plot_weibull()` can be [plotnine](https://plotnine.org/) ones with `backend="plotnine"`. In R,
they're ggplot2 objects:

| Plot | Shows |
| --- | --- |
| `plot_survival()` | Survival curves with confidence bands, censoring marks and an optional risk table |
| `plot_cif()` | Cumulative incidence curves for competing risks |
| `plot_forest()` | Hazard ratios (or other contrasts) as a forest plot |
| `plot_predicted_survival()` | Predicted curves for new patients |
| `plot_smooth_hr()` | A smooth hazard ratio across a continuous covariate |
| `plot_schoenfeld()` | Schoenfeld residuals, for checking proportional hazards |
| `plot_influence()` | Each observation's influence on the coefficients |
| `plot_weibull()` | Kaplan-Meier estimates on axes that straighten a Weibull fit |

`risk_table()` makes a [Great Tables](https://posit-dev.github.io/great-tables/) table of the
numbers at risk, ready for a report.

[Visualizing survival →](https://rich-iannone.github.io/greenwood/user-guide/visualization.html)

## Features

| Feature | Details |
| --- | --- |
| **Two languages, one API** | A Python package and an R package with the same names, options and results |
| **Survival data** | Right, left and interval censoring, counting-process (start, stop] data, and multi-state outcomes, all through `Surv()` |
| **Nonparametric** | Kaplan-Meier, Nelson-Aalen, Turnbull, and restricted mean survival time |
| **Hypothesis tests** | Log-rank and weighted log-rank, pairwise, trend, MaxCombo, RMST, and Gray's test |
| **Cox regression** | Strata, frailty, clusters, time-varying covariates, residuals and proportional-hazards checks |
| **Parametric and flexible** | AFT models, piecewise exponential, Royston-Parmar splines, Buckley-James and mixture cure models |
| **Competing risks** | Aalen-Johansen, Fine-Gray (also penalized), cause-specific Cox and multi-state models |
| **Machine learning** | Elastic-net Cox, survival trees, random survival forests, extra trees and gradient boosting |
| **Evaluation** | Concordance, Brier scores, time-dependent AUC, calibration, bootstrap and cross-validation |
| **Study planning** | Sample size, power and the number of events a log-rank test needs |
| **Tidy results** | `tidy()`, `glance()` and `augment()` for every model |
| **Plots** | 8 kinds, as Altair or plotnine charts in Python and ggplot2 in R |
| **Datasets** | `lung`, `veteran`, `pbc`, `mgus2`, `colon` and more, from `load_dataset()` |
| **Light dependencies** | NumPy, SciPy and Narwhals in Python, and ggplot2 and generics in R |

## Why Greenwood?

Python has two other well-known survival libraries. Here's how they compare:

| | **Greenwood** | **[lifelines](https://lifelines.readthedocs.io/)** | **[scikit-survival](https://scikit-survival.readthedocs.io/)** |
| --- | --- | --- | --- |
| An R package with the same API | ✓ | ✗ | ✗ |
| Formulas | ✓ | ✓ | ✗ |
| Kaplan-Meier and Nelson-Aalen | ✓ | ✓ | ✓ |
| Cox with strata | ✓ | ✓ | ✗ |
| Cox with frailty | ✓ | ✗ | ✗ |
| Time-varying covariates | ✓ | ✓ | ✗ |
| Interval censoring | ✓ | ✓ | ✗ |
| Parametric and spline models | ✓ | ✓ | ✗ |
| Competing risks | Aalen-Johansen, Fine-Gray, cause-specific Cox, multi-state | Aalen-Johansen | Cumulative incidence |
| Forests and boosting | ✓ | ✗ | ✓ |
| Prediction metrics | Concordance, Brier, AUC, calibration | Concordance | Concordance, Brier, AUC |
| Tidy result tables | ✓ | ✗ | ✗ |
| Data frames | pandas, Polars, PyArrow, DuckDB | pandas | NumPy, pandas |
| Plots | Altair, plotnine | matplotlib | ✗ |

lifelines is a friendly library for classical survival models, and scikit-survival brings survival
models into scikit-learn's world of pipelines and grid searches. Greenwood covers both of those
worlds, from the Kaplan-Meier curve to the survival forest, and it does so in two languages at once.

## Built to Be Trusted

Both packages are checked against R's **survival** package, the long-standing reference for this
field, and both replay the same set of shared conformance cases. Estimates, standard errors and test
statistics agree to many decimal places (a tolerance of 10⁻⁹ by default), and they're checked on
every change.

## Learn More

- [Documentation](https://rich-iannone.github.io/greenwood/): a user guide that starts from the
  basics, with the [Python](https://rich-iannone.github.io/greenwood/reference/) and
  [R](https://rich-iannone.github.io/greenwood/r/reference/) references
- [Glossary](https://rich-iannone.github.io/greenwood/user-guide/glossary.html): the terms of
  survival analysis, in plain language
- [Changelog](https://rich-iannone.github.io/greenwood/changelog.html): the notes of each release

## Contributing

Contributions are welcome. The two packages live side by side in this repository, in
[`python/`](python/) and [`r/`](r/). From the repository root, `make install` sets up both and
`make test` runs both test suites. See [`CONTRIBUTING.md`](.github/CONTRIBUTING.md) for the rest.

## License

Greenwood is released under the [MIT license](LICENSE). © Richard Iannone.
