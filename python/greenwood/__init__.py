"""Greenwood: modern survival analysis for Python."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from . import data, summaries, viz
from ._aalen import AalenAdditive
from ._anova import anova
from ._boosting import GradientBoostingSurvivalAnalysis
from ._bootstrap import BootstrapResult, bootstrap
from ._buckley_james import BuckleyJames
from ._competing import (
    AalenJohansen,
    CauseSpecificCox,
    FineGray,
    MultiState,
    PenalizedFineGray,
    grays_test,
)
from ._core import EventTable, event_table
from ._cox import CoxPH, SmoothHRResult, ZPHResult, ZPHWindowResult
from ._cr_forest import CompetingRiskForest
from ._cure import MixtureCure
from ._discrete_time import DiscreteTime
from ._event_time import (
    EventTime,
    as_surv,
    event_time,
    extract_status,
    extract_time,
    new_event_time,
)
from ._flexible import RoystonParmar
from ._forest import ExtraSurvivalTrees, RandomSurvivalForest, SurvivalTree
from ._ingest import Duration, duration
from ._ipcw import CensoringDistribution, IPCRidge
from ._kernel_hazard import KernelHazard
from ._life_table import life_table
from ._metrics import (
    ConcordanceCompareResult,
    ConcordanceResult,
    accuracy_in_time,
    brier_score,
    brier_score_incidence,
    calibration,
    calibration_incidence,
    concordance_index,
    concordance_index_ci,
    concordance_index_compare,
    concordance_index_incidence,
    concordance_index_ipcw,
    d_statistic,
    integrated_auc,
    integrated_brier_score,
    integrated_brier_score_incidence,
    score_cr,
    time_dependent_auc,
)
from ._nonparametric import KaplanMeier, NelsonAalen
from ._outcome import Outcome
from ._parametric import AFT
from ._pem import PiecewiseExponential
from ._penalized import CoxNet, CoxNetCVResult, cv_coxnet
from ._person_years import RateTable, person_years
from ._power import logrank_n_events, logrank_power, logrank_sample_size
from ._resample import cross_validate
from ._rmst import RMSTResult, pairwise_rmst_test, rmst_diff, rmst_test
from ._rmst_regression import RMSTRegression
from ._simulate import SimulatedCompetingRisks, simulate_competing_risks
from ._surv import CensoringType, Surv, first_event
from ._survival_boost import SurvivalBoost
from ._tests import (
    MaxComboResult,
    TestResult,
    logrank_test,
    maxcombo_test,
    pairwise_logrank_test,
    trend_test,
)
from ._tobit import Tobit
from ._turnbull import Turnbull
from ._tvc import split_episodes
from ._univariate import Parametric, compare_distributions
from .data import available_datasets, load_dataset
from .summaries import augment, glance, tidy
from .viz import (
    get_risk_table_frame,
    plot_cif,
    plot_forest,
    plot_influence,
    plot_predicted_survival,
    plot_schoenfeld,
    plot_smooth_hr,
    plot_survival,
    plot_weibull,
    risk_table,
    theme_forest,
    theme_survival,
)

try:
    __version__ = version("greenwood")
except PackageNotFoundError:  # pragma: no cover - source tree without metadata
    __version__ = "0.0.0.dev0"

__all__ = [
    "__version__",
    "Surv",
    "event_time",
    "new_event_time",
    "EventTime",
    "extract_time",
    "extract_status",
    "as_surv",
    "first_event",
    "Outcome",
    "duration",
    "Duration",
    "CensoringType",
    "EventTable",
    "event_table",
    "KaplanMeier",
    "NelsonAalen",
    "KernelHazard",
    "Turnbull",
    "life_table",
    "RateTable",
    "person_years",
    "Parametric",
    "CoxPH",
    "anova",
    "CoxNet",
    "CoxNetCVResult",
    "cv_coxnet",
    "RoystonParmar",
    "SurvivalTree",
    "RandomSurvivalForest",
    "ExtraSurvivalTrees",
    "AalenAdditive",
    "GradientBoostingSurvivalAnalysis",
    "MixtureCure",
    "CensoringDistribution",
    "IPCRidge",
    "ZPHResult",
    "ZPHWindowResult",
    "SmoothHRResult",
    "AFT",
    "Tobit",
    "RMSTRegression",
    "BuckleyJames",
    "PiecewiseExponential",
    "DiscreteTime",
    "AalenJohansen",
    "CauseSpecificCox",
    "CompetingRiskForest",
    "FineGray",
    "MultiState",
    "PenalizedFineGray",
    "grays_test",
    "accuracy_in_time",
    "calibration",
    "calibration_incidence",
    "compare_distributions",
    "ConcordanceResult",
    "ConcordanceCompareResult",
    "concordance_index",
    "concordance_index_ci",
    "concordance_index_compare",
    "concordance_index_ipcw",
    "concordance_index_incidence",
    "d_statistic",
    "score_cr",
    "cross_validate",
    "logrank_n_events",
    "logrank_power",
    "logrank_sample_size",
    "bootstrap",
    "BootstrapResult",
    "brier_score",
    "brier_score_incidence",
    "integrated_auc",
    "integrated_brier_score",
    "integrated_brier_score_incidence",
    "time_dependent_auc",
    "logrank_test",
    "maxcombo_test",
    "pairwise_logrank_test",
    "trend_test",
    "MaxComboResult",
    "TestResult",
    "rmst_test",
    "rmst_diff",
    "pairwise_rmst_test",
    "RMSTResult",
    "plot_survival",
    "plot_predicted_survival",
    "risk_table",
    "get_risk_table_frame",
    "plot_forest",
    "plot_influence",
    "plot_schoenfeld",
    "plot_smooth_hr",
    "theme_forest",
    "theme_survival",
    "plot_cif",
    "plot_weibull",
    "load_dataset",
    "available_datasets",
    "simulate_competing_risks",
    "SimulatedCompetingRisks",
    "SurvivalBoost",
    "split_episodes",
    "tidy",
    "glance",
    "augment",
    "data",
    "summaries",
    "viz",
]
