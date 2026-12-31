"""R-parity validation of the risk-set / event-table kernel against `survfit`.

This proves the kernel matches R's `survival::survfit` tabulation (time, n.risk, n.event,
n.censor) on real datasets, including a left-truncation case. The Kaplan-Meier estimator
builds directly on this kernel.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import greenwood as gw
from greenwood import Surv, event_table

from ._r_parity import assert_allclose_to_r, load_fixture

pytestmark = pytest.mark.rparity


def _check_block(et: gw.EventTable, expected: dict[str, list[float]], label: str) -> None:
    assert_allclose_to_r(et.time, expected["time"], what=f"{label} time")
    assert_allclose_to_r(et.n_risk, expected["n_risk"], what=f"{label} n_risk")
    assert_allclose_to_r(et.n_event, expected["n_event"], what=f"{label} n_event")
    assert_allclose_to_r(et.n_censor, expected["n_censor"], what=f"{label} n_censor")


def test_lung_km_overall_matches_r() -> None:
    df = gw.load_dataset("lung", backend="pandas")
    # survival::lung codes status 1 = censored, 2 = dead.
    y = Surv(time=df["time"], event=df["status"] == 2)
    et = event_table(y)
    _check_block(et, load_fixture("lung_km_overall")["overall"], "lung overall")


def test_lung_km_by_sex_matches_r() -> None:
    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    et = event_table(y, group=df["sex"])
    fixture = load_fixture("lung_km_by_sex")

    assert et.strata is not None
    for level, block in fixture.items():
        mask = et.strata == f"sex={level}"
        sub = gw.EventTable(
            time=et.time[mask],
            n_risk=et.n_risk[mask],
            n_event=et.n_event[mask],
            n_censor=et.n_censor[mask],
        )
        _check_block(sub, block, f"lung sex={level}")


def test_veteran_km_overall_matches_r() -> None:
    df = gw.load_dataset("veteran", backend="pandas")
    y = Surv(time=df["time"], event=df["status"])
    et = event_table(y)
    _check_block(et, load_fixture("veteran_km_overall")["overall"], "veteran overall")


def test_counting_left_truncation_matches_r() -> None:
    fixture = load_fixture("counting_truncation")
    data = fixture["data"]
    y = Surv(time=data["start"], time2=data["stop"], event=data["event"])
    et = event_table(y)
    _check_block(et, fixture["overall"], "counting truncation")


# -- Kaplan-Meier / Nelson-Aalen against survfit --------------------------------

_CONF = [("plain", "plain"), ("log", "log"), ("log-log", "loglog")]


def _check_km(km: gw.KaplanMeier, expected: dict[str, Any], label: str) -> None:
    assert_allclose_to_r(km.survival_, expected["surv"], what=f"{label} surv")
    assert_allclose_to_r(km.std_error_, expected["se"], what=f"{label} se(S)")
    assert_allclose_to_r(km.cumhaz_, expected["cumhaz"], what=f"{label} cumhaz")


def test_km_lung_overall_matches_r() -> None:
    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    expected = load_fixture("km_lung_overall")["overall"]

    for conf_type, key in _CONF:
        km = gw.KaplanMeier(conf_type=conf_type).fit(y)
        _check_km(km, expected, f"lung/{conf_type}")
        assert_allclose_to_r(km.conf_low_, expected[f"lower_{key}"], what=f"lung {conf_type} lower")
        assert_allclose_to_r(
            km.conf_high_, expected[f"upper_{key}"], what=f"lung {conf_type} upper"
        )


def test_km_median_matches_r() -> None:
    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    expected = load_fixture("km_lung_overall")["overall"]
    med = gw.KaplanMeier(conf_type="log").fit(y).median(format="polars")
    assert med["strata"].to_list() == ["all"]
    assert med["time"][0] == expected["median"]
    assert med["conf_low"][0] == expected["median_lower"]
    assert med["conf_high"][0] == expected["median_upper"]


def test_km_quantiles_on_tied_curves_match_r() -> None:
    # Small tied curves often sit exactly on 1 - p, where R takes the midpoint of the flat stretch.
    fixture = load_fixture("km_quantile_ties")
    for name, case in fixture["cases"].items():
        y = Surv(time=np.asarray(case["time"], dtype=float), event=np.asarray(case["status"]))
        km = gw.KaplanMeier(conf_type=case["conf_type"]).fit(
            y, weights=np.asarray(case["weights"], dtype=float)
        )
        q = km.quantile(p=fixture["probs"], format="pandas")
        assert_allclose_to_r(q["time"].to_numpy(), case["quantile"], what=f"{name} quantile")
        assert_allclose_to_r(q["conf_low"].to_numpy(), case["lower"], what=f"{name} lower")
        assert_allclose_to_r(q["conf_high"].to_numpy(), case["upper"], what=f"{name} upper")


def test_km_by_sex_matches_r() -> None:
    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    fixture = load_fixture("km_lung_by_sex")
    km = gw.KaplanMeier(conf_type="log-log").fit(y, by=df["sex"])
    for block in km._blocks:
        assert block.label.startswith("sex=")
        expected = fixture[block.label.removeprefix("sex=")]
        assert_allclose_to_r(block.surv, expected["surv"], what=f"{block.label} surv")
        assert_allclose_to_r(block.conf_low, expected["lower_loglog"], what="lower")
        assert_allclose_to_r(block.conf_high, expected["upper_loglog"], what="upper")


def test_km_veteran_overall_matches_r() -> None:
    df = gw.load_dataset("veteran", backend="pandas")
    y = Surv(time=df["time"], event=df["status"])
    km = gw.KaplanMeier(conf_type="log").fit(y)
    _check_km(km, load_fixture("km_veteran_overall")["overall"], "veteran")


def test_km_robust_lung_overall_matches_r() -> None:
    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    expected = load_fixture("km_robust_lung_overall")["overall"]

    for conf_type, key in _CONF:
        km = gw.KaplanMeier(conf_type=conf_type, robust=True).fit(y)
        assert_allclose_to_r(km.survival_, expected["surv"], what=f"robust lung/{conf_type} surv")
        assert_allclose_to_r(km.std_error_, expected["se"], what=f"robust lung/{conf_type} se(S)")
        assert_allclose_to_r(
            km.conf_low_, expected[f"lower_{key}"], what=f"robust lung {conf_type} lower"
        )
        assert_allclose_to_r(
            km.conf_high_, expected[f"upper_{key}"], what=f"robust lung {conf_type} upper"
        )


def test_km_robust_weighted_matches_r() -> None:
    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    fixture = load_fixture("km_robust_lung_weighted")
    weights = np.array(fixture["weights"])
    expected = fixture["overall"]

    km = gw.KaplanMeier(robust=True).fit(y, weights=weights)
    assert_allclose_to_r(km.survival_, expected["surv"], what="robust weighted surv")
    assert_allclose_to_r(km.std_error_, expected["se"], what="robust weighted se(S)")
    assert_allclose_to_r(km.conf_low_, expected["lower_log"], what="robust weighted lower")
    assert_allclose_to_r(km.conf_high_, expected["upper_log"], what="robust weighted upper")


def test_km_robust_by_sex_matches_r() -> None:
    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    fixture = load_fixture("km_robust_lung_by_sex")
    km = gw.KaplanMeier(robust=True).fit(y, by=df["sex"])
    for block in km._blocks:
        assert block.label.startswith("sex=")
        expected = fixture[block.label.removeprefix("sex=")]
        assert_allclose_to_r(block.surv, expected["surv"], what=f"robust {block.label} surv")
        assert_allclose_to_r(block.std_error, expected["se"], what=f"robust {block.label} se(S)")
        assert_allclose_to_r(
            block.conf_low, expected["lower_log"], what=f"robust {block.label} lower"
        )
        assert_allclose_to_r(
            block.conf_high, expected["upper_log"], what=f"robust {block.label} upper"
        )


def test_km_cluster_lung_inst_matches_r() -> None:
    df = gw.load_dataset("lung", backend="pandas")
    keep = ~df["inst"].isna()
    y = Surv(time=df.loc[keep, "time"], event=df.loc[keep, "status"] == 2)
    cluster_ids = df.loc[keep, "inst"].values
    expected = load_fixture("km_cluster_lung_inst")["overall"]

    for conf_type, key in _CONF:
        km = gw.KaplanMeier(conf_type=conf_type).fit(y, cluster=cluster_ids)
        assert_allclose_to_r(km.survival_, expected["surv"], what=f"cluster lung/{conf_type} surv")
        assert_allclose_to_r(km.std_error_, expected["se"], what=f"cluster lung/{conf_type} se(S)")
        assert_allclose_to_r(
            km.conf_low_, expected[f"lower_{key}"], what=f"cluster lung {conf_type} lower"
        )
        assert_allclose_to_r(
            km.conf_high_, expected[f"upper_{key}"], what=f"cluster lung {conf_type} upper"
        )


def test_nelson_aalen_matches_r() -> None:
    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    expected = load_fixture("km_lung_overall")["overall"]
    na = gw.NelsonAalen().fit(y)
    assert_allclose_to_r(na.cumhaz_, expected["cumhaz"], what="NA cumhaz")
    assert_allclose_to_r(na.std_error_**2, expected["cumhaz_var"], what="NA cumhaz var")


def test_rmst_matches_r() -> None:
    fixture = load_fixture("rmst")
    for name, event_is_2 in [("lung", True), ("veteran", False)]:
        df = gw.load_dataset(name, backend="pandas")
        event = (df["status"] == 2) if event_is_2 else df["status"]
        y = Surv(time=df["time"], event=event)
        expected = fixture[name]
        res = gw.KaplanMeier().fit(y).rmst(expected["tau"], format="polars")
        value, lower = float(res["estimate"][0]), float(res["conf_low"][0])
        assert_allclose_to_r(value, expected["rmst"], what=f"{name} rmst")
        # Recover the se from the symmetric normal interval and compare.
        z = 1.959963984540054
        assert_allclose_to_r((value - lower) / z, expected["se"], what=f"{name} rmst se")


def test_rmst_twogroup_matches_r() -> None:
    """Two-group rmst_test must match per-group survfit RMST values from R."""
    fix = load_fixture("rmst_twogroup_lung")
    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    result = gw.rmst_test(y, tau=fix["tau"], group=df["sex"].astype(int))

    assert_allclose_to_r(result.rmst1, fix["rmst1"], what="rmst twogroup lung rmst1")
    assert_allclose_to_r(result.rmst2, fix["rmst2"], what="rmst twogroup lung rmst2")
    assert_allclose_to_r(result.se1, fix["se1"], what="rmst twogroup lung se1")
    assert_allclose_to_r(result.se2, fix["se2"], what="rmst twogroup lung se2")
    assert_allclose_to_r(result.estimate, fix["difference"], what="rmst twogroup lung difference")
    assert_allclose_to_r(result.se, fix["se_difference"], what="rmst twogroup lung se_difference")


def test_rmst_twogroup_stratified_matches_r() -> None:
    """Stratified rmst_test must match inverse-variance pooled values from R."""
    fix = load_fixture("rmst_twogroup_lung")["stratified"]
    df = gw.load_dataset("lung", backend="pandas")
    df_clean = df[df["ph.ecog"].notna()].copy()
    y = Surv(time=df_clean["time"], event=df_clean["status"] == 2)
    result = gw.rmst_test(
        y,
        tau=365,
        group=df_clean["sex"].astype(int),
        strata=df_clean["ph.ecog"].astype(int),
    )

    assert result.stratified is True
    assert_allclose_to_r(
        result.estimate, fix["difference"], atol=1e-6, what="stratified rmst difference"
    )
    assert_allclose_to_r(result.se, fix["se"], atol=1e-6, what="stratified rmst se")
    assert_allclose_to_r(
        result.statistic, fix["statistic"], atol=1e-6, what="stratified rmst z-statistic"
    )
    assert_allclose_to_r(result.p_value, fix["p_value"], atol=1e-6, what="stratified rmst p-value")


# -- Log-rank / G-rho against survdiff ------------------------------------------


def _check_logrank(result: gw.TestResult, fixture: dict[str, Any], label: str) -> None:
    assert result.df == fixture["df"]
    assert_allclose_to_r(result.statistic, fixture["chisq"], what=f"{label} chisq")
    assert_allclose_to_r(result.p_value, fixture["p"], what=f"{label} p")
    for g, obs, exp in zip(fixture["groups"], fixture["obs"], fixture["exp"], strict=True):
        assert_allclose_to_r(result.observed[str(g)], obs, what=f"{label} observed[{g}]")
        assert_allclose_to_r(result.expected[str(g)], exp, what=f"{label} expected[{g}]")


def test_logrank_lung_sex_matches_r() -> None:
    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    result = gw.logrank_test(y, group=df["sex"].astype(str))
    _check_logrank(result, load_fixture("logrank_lung_sex"), "log-rank lung/sex")


def test_grho_lung_sex_rho1_matches_r() -> None:
    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    result = gw.logrank_test(y, group=df["sex"].astype(str), rho=1)
    _check_logrank(result, load_fixture("grho_lung_sex_rho1"), "G-rho lung/sex")


def test_logrank_veteran_celltype_matches_r() -> None:
    df = gw.load_dataset("veteran", backend="pandas")
    y = Surv(time=df["time"], event=df["status"])
    result = gw.logrank_test(y, group=df["celltype"])
    _check_logrank(result, load_fixture("logrank_veteran_celltype"), "log-rank veteran/celltype")


def test_stratified_logrank_matches_r() -> None:
    df = gw.load_dataset("lung", backend="pandas")
    df = df[df["ph.ecog"].notna()]
    y = Surv(time=df["time"], event=df["status"] == 2)
    result = gw.logrank_test(y, group=df["sex"], strata=df["ph.ecog"])
    fixture = load_fixture("logrank_stratified_lung_sex_ecog")
    assert_allclose_to_r(result.statistic, fixture["chisq"], what="stratified logrank chisq")
    assert_allclose_to_r(result.p_value, fixture["p"], what="stratified logrank p")
    assert result.df == fixture["df"]


def test_trend_lung_ecog_matches_r() -> None:
    df = gw.load_dataset("lung", backend="pandas")
    df = df[df["ph.ecog"].notna()]
    y = Surv(time=df["time"], event=df["status"] == 2)
    fixture = load_fixture("trend_lung_ecog")
    cases: dict[str, dict[str, Any]] = {
        "linear": {},
        "quadratic": {"scores": [0, 1, 4, 9]},
        "peto": {"rho": 1},
        "stratified": {"strata": df["sex"]},
    }
    for name, options in cases.items():
        result = gw.trend_test(y, group=df["ph.ecog"], **options)
        expected = fixture[name]
        assert_allclose_to_r(
            list(result.expected.values()), expected["expected"], what=f"trend {name} E"
        )
        assert_allclose_to_r(result.statistic, expected["statistic"], what=f"trend {name} chisq")
        assert_allclose_to_r(result.p_value, expected["p"], what=f"trend {name} p")
    # Shifting the scores changes nothing.
    shifted = gw.trend_test(y, group=df["ph.ecog"], scores=[5, 6, 7, 8])
    assert_allclose_to_r(shifted.statistic, fixture["linear"]["statistic"], what="shifted scores")


def test_pairwise_logrank_matches_r() -> None:
    df = gw.load_dataset("veteran", backend="pandas")
    y = Surv(time=df["time"], event=df["status"])
    fixture = load_fixture("pairwise_logrank_veteran")
    for correction, key in [("holm", "holm"), ("bh", "bh"), ("bonferroni", "bonferroni")]:
        pw = gw.pairwise_logrank_test(y, df["celltype"], correction=correction, format="pandas")
        # The pairs come in level order. The fixture's are in sorted order, so match them up.
        pairs = zip(pw["group1"], pw["group2"], strict=True)
        row_of = {frozenset(pair): i for i, pair in enumerate(pairs)}
        rows = [
            row_of[frozenset(pair)]
            for pair in zip(fixture["group1"], fixture["group2"], strict=True)
        ]
        assert_allclose_to_r(
            pw["p_value"].to_numpy()[rows], fixture["p_value"], what="pairwise raw p"
        )
        assert_allclose_to_r(
            pw["p_adjusted"].to_numpy()[rows], fixture[key], what=f"pairwise {correction} p"
        )


@pytest.mark.rparity
def test_maxcombo_matches_r() -> None:
    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    fixture = load_fixture("maxcombo_lung_sex")
    result = gw.maxcombo_test(y, group=df["sex"])

    weights_keys = [(0, 0), (1, 0), (0, 1), (1, 1)]
    fixture_z = [fixture["z_statistics"][f"{r}_{g}"] for r, g in weights_keys]
    result_z = [result.z_statistics[w] for w in weights_keys]
    assert_allclose_to_r(result_z, fixture_z, what="maxcombo Z")
    assert_allclose_to_r(
        result.correlation.ravel(),
        np.array(fixture["correlation"]).ravel(),
        what="maxcombo correlation",
    )
    assert_allclose_to_r(result.statistic, fixture["statistic"], what="maxcombo statistic")


def _check_cox(cox: gw.CoxPH, fixture: dict[str, Any], label: str) -> None:
    assert cox.term_names_ == fixture["terms"]
    assert cox.n_ == fixture["n"]
    assert cox.n_event_ == fixture["nevent"]
    assert_allclose_to_r(cox.coef_, fixture["coef"], what=f"{label} coef")
    assert_allclose_to_r(cox.std_error_, fixture["se"], what=f"{label} se")
    assert_allclose_to_r(cox.z_, fixture["z"], rtol=1e-6, atol=1e-6, what=f"{label} z")
    assert_allclose_to_r(cox.p_value_, fixture["p"], rtol=1e-6, atol=1e-8, what=f"{label} p")
    assert_allclose_to_r(cox.hazard_ratio_, fixture["exp_coef"], what=f"{label} HR")
    assert_allclose_to_r(cox.loglik_null_, fixture["loglik_null"], atol=1e-6, what=f"{label} ll0")
    assert_allclose_to_r(cox.loglik_, fixture["loglik"], atol=1e-6, what=f"{label} ll")
    # HR confidence limits (exponentiated scale).
    tidy_exp = cox.to_frame(format="pandas", exponentiate=True)
    assert_allclose_to_r(tidy_exp["conf_low"].to_numpy(), fixture["conf_low"], what=f"{label} lo")
    assert_allclose_to_r(tidy_exp["conf_high"].to_numpy(), fixture["conf_high"], what=f"{label} hi")
    # Global tests: LR and score are exact; R stores the Wald test rounded to 2 decimals.
    assert_allclose_to_r(cox.lr_stat_, fixture["lr"]["stat"], atol=1e-4, what=f"{label} LR")
    assert_allclose_to_r(
        cox.score_stat_, fixture["score"]["stat"], atol=1e-4, what=f"{label} score"
    )
    assert_allclose_to_r(cox.wald_stat_, fixture["wald"]["stat"], atol=1e-2, what=f"{label} Wald")


def test_cox_lung_age_sex_efron_matches_r() -> None:
    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    cox = gw.CoxPH(ties="efron").fit(y, df[["age", "sex"]])
    _check_cox(cox, load_fixture("cox_lung_age_sex_efron"), "cox efron")


def test_cox_lung_age_sex_breslow_matches_r() -> None:
    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    cox = gw.CoxPH(ties="breslow").fit(y, df[["age", "sex"]])
    _check_cox(cox, load_fixture("cox_lung_age_sex_breslow"), "cox breslow")


def test_cox_lung_three_covariates_matches_r() -> None:
    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    cox = gw.CoxPH(ties="efron").fit(y, df[["age", "sex", "ph.ecog"]])
    _check_cox(cox, load_fixture("cox_lung_three_efron"), "cox three")


@pytest.mark.parametrize("ties", ["breslow", "efron"])
def test_cox_baseline_and_prediction_match_r(ties: str) -> None:
    import pandas as pd

    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    fixture = load_fixture(f"cox_diag_{ties}")
    cox = gw.CoxPH(ties=ties).fit(y, df[["age", "sex"]])

    assert_allclose_to_r(
        cox.baseline_hazard()["cumhaz"].to_numpy(), fixture["basehaz_cumhaz"], what="basehaz"
    )
    assert_allclose_to_r(cox.predict(type="lp"), fixture["lp"], what="lp")

    newdata = pd.DataFrame({"age": fixture["surv_newdata_age"], "sex": fixture["surv_newdata_sex"]})
    surv = cox.predict(newdata, type="survival", times=fixture["surv_times"])
    assert_allclose_to_r(surv["subject_1"].to_numpy(), fixture["surv"]["subj1"], what="surv 1")
    assert_allclose_to_r(surv["subject_2"].to_numpy(), fixture["surv"]["subj2"], what="surv 2")


@pytest.mark.parametrize("ties", ["breslow", "efron"])
def test_cox_schoenfeld_matches_r(ties: str) -> None:
    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    fixture = load_fixture(f"cox_diag_{ties}")
    sch = gw.CoxPH(ties=ties).fit(y, df[["age", "sex"]]).residuals("schoenfeld")
    # Row order within tied event times is arbitrary; compare as sorted columns.
    for col in ("age", "sex"):
        assert_allclose_to_r(
            np.sort(sch[col].to_numpy()),
            np.sort(fixture["schoenfeld"][col]),
            what=f"schoenfeld {col}",
        )


def test_cox_martingale_matches_r_breslow() -> None:
    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    fixture = load_fixture("cox_diag_breslow")
    resid = gw.CoxPH(ties="breslow").fit(y, df[["age", "sex"]]).residuals("martingale")
    assert_allclose_to_r(resid, fixture["martingale"], what="martingale")


@pytest.mark.parametrize("ties", ["breslow", "efron"])
@pytest.mark.parametrize("transform", ["identity", "log", "km", "rank"])
def test_cox_zph_matches_r(ties: str, transform: str) -> None:
    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    fixture = load_fixture(f"cox_diag_{ties}")[f"zph_{transform}"]
    z = gw.CoxPH(ties=ties).fit(y, df[["age", "sex"]]).cox_zph(transform=transform)
    for term in ("age", "sex"):
        assert_allclose_to_r(z.per_term[term]["chisq"], fixture[term]["chisq"], what=f"zph {term}")
        assert_allclose_to_r(z.per_term[term]["p_value"], fixture[term]["p"], what=f"zph {term} p")
    assert_allclose_to_r(z.global_test["chisq"], fixture["global"]["chisq"], what="zph global")


def test_cox_zph_windowed_matches_r() -> None:
    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    fixture = load_fixture("cox_zph_windowed")
    z = gw.CoxPH().fit(y, df[["age", "sex"]]).cox_zph(breaks=[180, 365])
    assert z.windows is not None
    assert len(z.windows) == len(fixture["windows"])
    for w, fw in zip(z.windows, fixture["windows"], strict=True):
        assert w.n_events == fw["n_events"]
        for term in ("age", "sex"):
            assert_allclose_to_r(
                w.per_term[term]["chisq"],
                fw["per_term"][term]["chisq"],
                what=f"zph window {fw['interval']} {term}",
            )
            assert_allclose_to_r(
                w.per_term[term]["p_value"],
                fw["per_term"][term]["p_value"],
                what=f"zph window {fw['interval']} {term} p",
            )
        assert_allclose_to_r(
            w.global_test["chisq"],
            fw["global_test"]["chisq"],
            what=f"zph window {fw['interval']} global",
        )


@pytest.mark.parametrize("ties", ["breslow", "efron"])
def test_cox_concordance_matches_r(ties: str) -> None:
    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    fixture = load_fixture(f"cox_diag_{ties}")
    cox = gw.CoxPH(ties=ties).fit(y, df[["age", "sex"]])
    assert_allclose_to_r(cox.concordance(), fixture["concordance"], what="concordance")
    assert_allclose_to_r(cox.concordance_se_, fixture["concordance_se"], what="concordance se")


def test_cox_stratified_matches_r() -> None:
    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    fixture = load_fixture("cox_strata")
    cox = gw.CoxPH().fit(y, df[["age", "ph.ecog"]], strata=df["sex"])
    assert cox.term_names_ == fixture["terms"]
    assert cox.n_ == fixture["n"]
    assert cox.n_event_ == fixture["nevent"]
    assert_allclose_to_r(cox.coef_, fixture["coef"], what="strata coef")
    assert_allclose_to_r(cox.std_error_, fixture["se"], what="strata se")
    assert_allclose_to_r(cox.loglik_, fixture["loglik"], atol=1e-6, what="strata loglik")
    assert_allclose_to_r(cox.lr_stat_, fixture["lr"], atol=1e-4, what="strata LR")
    assert_allclose_to_r(cox.score_stat_, fixture["score"], atol=1e-4, what="strata score")


def test_cox_robust_variance_matches_r() -> None:
    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    fixture = load_fixture("cox_robust")
    cox = gw.CoxPH(ties="breslow").fit(y, df[["age", "sex"]], robust=True)
    assert_allclose_to_r(cox.coef_, fixture["coef"], what="robust coef")
    assert_allclose_to_r(cox.naive_std_error_, fixture["naive_se"], what="naive se")
    assert_allclose_to_r(cox.std_error_, fixture["robust_se"], what="robust se")


def test_cox_cluster_robust_variance_matches_r() -> None:
    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    fixture = load_fixture("cox_cluster")
    cox = gw.CoxPH(ties="breslow").fit(y, df[["age", "sex"]], cluster=df["inst"])
    assert cox.n_ == fixture["n"]
    assert_allclose_to_r(cox.coef_, fixture["coef"], what="cluster coef")
    assert_allclose_to_r(cox.std_error_, fixture["robust_se"], what="cluster robust se")


def test_cox_time_varying_matches_r() -> None:
    # Counting-process (start, stop] Cox with a time-varying covariate, vs R coxph on `heart`.
    import pandas as pd

    fixture = load_fixture("cox_timevarying")
    y = Surv(time=fixture["start"], time2=fixture["stop"], event=fixture["event"])
    x = pd.DataFrame(
        {"age": fixture["age"], "surgery": fixture["surgery"], "transplant": fixture["transplant"]}
    )
    cox = gw.CoxPH(ties="breslow").fit(y, x)
    assert cox.n_ == fixture["n"] and cox.n_event_ == fixture["nevent"]
    assert_allclose_to_r(cox.coef_, fixture["coef"], what="time-varying coef")
    assert_allclose_to_r(cox.std_error_, fixture["se"], what="time-varying se")
    assert_allclose_to_r(cox.loglik_, fixture["loglik"], what="time-varying loglik")


@pytest.mark.parametrize("ties", ["efron", "breslow"])
def test_cox_weights_and_residuals_match_r(ties: str) -> None:
    # Case weights, strata, and counting-process data with the robust variance and the
    # martingale, score, and dfbeta residuals. Efron's tie correction enters every one of them.
    import pandas as pd

    fixture = load_fixture("cox_weighted_residuals")
    lung = gw.load_dataset("lung", backend="pandas")
    lung["w"] = fixture["weights"]
    lung = lung.dropna(subset=["time", "status", "age", "sex", "ph.ecog"])
    heart = pd.DataFrame(fixture["heart"])
    fits = {
        "plain": gw.CoxPH(ties=ties).fit("Surv(time, status) ~ age + sex", data=lung),
        "weighted": gw.CoxPH(ties=ties).fit(
            "Surv(time, status) ~ age + sex", data=lung, weights="w", robust=True
        ),
        "strata": gw.CoxPH(ties=ties).fit(
            "Surv(time, status) ~ age + ph.ecog + strata(sex)", data=lung, weights="w", robust=True
        ),
        "counting": gw.CoxPH(ties=ties).fit(
            "Surv(start, stop, event) ~ age + surgery + transplant", data=heart, cluster="id"
        ),
    }
    for name, cox in fits.items():
        expected = fixture[ties][name]
        what = f"{ties} {name}"
        assert_allclose_to_r(cox.coef_, expected["coef"], what=f"{what} coef")
        assert_allclose_to_r(cox.std_error_, expected["se"], what=f"{what} se")
        assert_allclose_to_r(cox.naive_std_error_, expected["naive_se"], what=f"{what} naive se")
        assert_allclose_to_r(
            [cox.loglik_null_, cox.loglik_], expected["loglik"], what=f"{what} loglik"
        )
        assert_allclose_to_r(cox.score_stat_, expected["score_test"], what=f"{what} score test")
        assert_allclose_to_r(
            np.asarray(cox.residuals("martingale")), expected["martingale"], what=f"{what} mart"
        )
        for kind in ("score", "dfbeta"):
            values = cox.residuals(kind, format="pandas").to_numpy()
            # jsonlite writes a matrix as a list of rows.
            rows = np.array(expected[kind], dtype=float)
            assert_allclose_to_r(values.ravel(), rows.ravel(), what=f"{what} {kind}")
        # The weights, strata, start times, and clusters all enter the concordance and its SE.
        assert_allclose_to_r(cox.concordance(), expected["concordance"], what=f"{what} C")
        assert_allclose_to_r(cox.concordance_se_, expected["concordance_se"], what=f"{what} C se")


def test_cox_anova_matches_r() -> None:
    # One model's terms added in turn (with ties, strata, start times, and case weights) and a
    # list of nested models. The first row of each table has no test, which R writes as "NA".
    fixture = load_fixture("cox_anova")
    lung = gw.load_dataset("lung", backend="pandas")
    lung = lung.dropna(subset=["time", "status", "age", "sex", "ph.ecog"])
    lung["w"] = fixture["weights"]
    bladder2 = gw.load_dataset("bladder2", backend="pandas")
    full = "Surv(time, status) ~ age + sex + C(`ph.ecog`)"
    tables = {
        "efron": gw.anova(gw.CoxPH().fit(full, data=lung), format="pandas"),
        "breslow": gw.anova(gw.CoxPH(ties="breslow").fit(full, data=lung), format="pandas"),
        "strata": gw.anova(
            gw.CoxPH().fit("Surv(time, status) ~ age + ph.ecog + strata(sex)", data=lung),
            format="pandas",
        ),
        "counting": gw.anova(
            gw.CoxPH().fit("Surv(start, stop, event) ~ rx + size + number", data=bladder2),
            format="pandas",
        ),
        "weighted": gw.anova(
            gw.CoxPH().fit(full, data=lung, weights="w", robust=False), format="pandas"
        ),
        "nested": gw.anova(
            gw.CoxPH().fit("Surv(time, status) ~ age", data=lung),
            gw.CoxPH().fit("Surv(time, status) ~ age + sex", data=lung),
            gw.CoxPH().fit(full, data=lung),
            format="pandas",
        ),
    }
    for name, table in tables.items():
        expected = fixture[name]
        assert_allclose_to_r(table["loglik"].to_numpy(), expected["loglik"], what=f"{name} loglik")
        for column in ("statistic", "df", "p_value"):
            assert np.isnan(float(table[column].iloc[0]))
            assert_allclose_to_r(
                table[column].to_numpy(dtype=float)[1:],
                expected[column][1:],
                what=f"{name} {column}",
            )


def _check_cox_fit(cox: gw.CoxPH, expected: dict[str, Any], label: str) -> None:
    assert_allclose_to_r(cox.coef_, expected["coef"], what=f"{label} coef")
    assert_allclose_to_r(cox.std_error_, expected["se"], what=f"{label} se")
    assert_allclose_to_r(cox.loglik_null_, expected["loglik_null"], what=f"{label} ll0")
    assert_allclose_to_r(cox.loglik_, expected["loglik"], what=f"{label} ll")
    assert_allclose_to_r(cox.score_stat_, expected["score"], what=f"{label} score")
    assert_allclose_to_r(cox.wald_stat_, expected["wald"], what=f"{label} Wald")


def _check_cox_curves(cox: gw.CoxPH, newdata: Any, expected: dict[str, Any], label: str) -> None:
    curves = cox.predict(
        newdata, type="survival", times=expected["times"], ci=True, format="pandas"
    )
    z = float(norm.ppf(0.975))
    for i, (surv, std_err) in enumerate(zip(expected["surv"], expected["std_err"], strict=True)):
        estimate = curves[f"subject_{i + 1}"].to_numpy()
        assert_allclose_to_r(estimate, surv, what=f"{label} surv {i + 1}")
        # The lower limit is S exp(-z se(H)), and R's std.err is S se(H).
        se_chaz = np.log(estimate / curves[f"subject_{i + 1}_lower"].to_numpy()) / z
        assert_allclose_to_r(estimate * se_chaz, std_err, what=f"{label} std.err {i + 1}")


def test_cox_offset_matches_r() -> None:
    fixture = load_fixture("cox_offset_exact")
    expected = fixture["offset"]
    lung = gw.load_dataset("lung", backend="pandas")
    cox = gw.CoxPH().fit("Surv(time, status) ~ age + offset(log(meal.cal))", data=lung)
    _check_cox_fit(cox, expected, "offset")
    assert_allclose_to_r(cox._xbar, expected["means"], what="means")
    assert_allclose_to_r(cox.predict(type="lp"), expected["lp"], what="lp")
    assert_allclose_to_r(cox.residuals("martingale"), expected["martingale"], what="martingale")
    assert_allclose_to_r(cox.concordance_, expected["concordance"], what="concordance")
    assert_allclose_to_r(cox.concordance_se_, expected["concordance_se"], what="concordance se")
    # The third row has no meal.cal, so no offset and no prediction.
    assert_allclose_to_r(cox.predict(lung[:5], type="lp"), expected["newdata_lp"], what="new lp")
    assert_allclose_to_r(
        cox.predict(lung[:5], type="risk"), expected["newdata_risk"], what="new risk"
    )
    newdata = pd.DataFrame({"age": [60.0, 70.0], "meal.cal": [1000.0, 500.0]})
    _check_cox_curves(cox, newdata, expected["curves"], "offset")

    # The offset given as `offset=` is the same model.
    same = gw.CoxPH().fit("Surv(time, status) ~ age", data=lung, offset="log(meal.cal)")
    _check_cox_fit(same, expected, "offset=")

    stratified = gw.CoxPH(ties="breslow").fit(
        "Surv(time, status) ~ age + sex + offset(log(meal.cal)) + strata(inst)", data=lung
    )
    _check_cox_fit(stratified, fixture["offset_strata"], "offset strata")


def test_cox_exact_ties_match_r() -> None:
    fixture = load_fixture("cox_offset_exact")
    expected = fixture["exact"]
    lung = gw.load_dataset("lung", backend="pandas")
    cox = gw.CoxPH(ties="exact").fit("Surv(time, status) ~ age + sex", data=lung)
    _check_cox_fit(cox, expected, "exact")
    assert_allclose_to_r(
        cox.baseline_hazard(format="pandas")["cumhaz"].to_numpy(),
        expected["basehaz_cumhaz"],
        what="basehaz",
    )
    assert_allclose_to_r(cox.residuals("martingale"), expected["martingale"], what="martingale")
    assert_allclose_to_r(cox.residuals("deviance"), expected["deviance"], what="deviance")
    assert_allclose_to_r(cox.concordance_, expected["concordance"], what="concordance")
    assert_allclose_to_r(cox.concordance_se_, expected["concordance_se"], what="concordance se")
    for transform in ("km", "identity"):
        zph = cox.cox_zph(transform=transform)
        chisq = [zph.per_term["age"]["chisq"], zph.per_term["sex"]["chisq"]]
        chisq.append(zph.global_test["chisq"])
        assert_allclose_to_r(chisq, expected[f"zph_{transform}"]["chisq"], what=f"zph {transform}")
    newdata = pd.DataFrame({"age": [50.0, 70.0], "sex": [1.0, 2.0]})
    _check_cox_curves(cox, newdata, expected["curves"], "exact")

    # Follow-up in weeks has up to 8 deaths at a time.
    weeks = lung.assign(week=np.ceil(lung["time"] / 7))
    by_week = gw.CoxPH(ties="exact").fit("Surv(week, status) ~ age + sex", data=weeks)
    _check_cox_fit(by_week, fixture["exact_weeks"], "weeks")
    _check_cox_curves(
        by_week,
        pd.DataFrame({"age": [60.0], "sex": [1.0]}),
        fixture["exact_weeks"]["curves"],
        "weeks",
    )
    _check_cox_fit(
        gw.CoxPH(ties="exact").fit(
            "Surv(week, status) ~ age + sex + strata(`ph.ecog`)", data=weeks
        ),
        fixture["exact_weeks_strata"],
        "weeks strata",
    )

    # The days split at day 200 into (start, stop] rows.
    later = lung[lung["time"] > 200]
    split = pd.concat(
        [
            lung.assign(
                tstart=0.0,
                tstop=np.minimum(lung["time"], 200.0),
                event=np.where(lung["time"] > 200, 1, lung["status"]),
            ),
            later.assign(tstart=200.0, tstop=later["time"], event=later["status"]),
        ]
    )
    counting = gw.CoxPH(ties="exact").fit("Surv(tstart, tstop, event) ~ age + sex", data=split)
    _check_cox_fit(counting, fixture["exact_counting"], "counting")


def test_cox_adjusted_survival_matches_r() -> None:
    # The untied case's reference is an independent implementation of the same influence function
    # (riskRegression's ate()), so it's held to the default tolerance. The others are numerical
    # derivatives of the estimate with respect to each row's case weight, accurate to about 1e-9
    # relative, so their standard errors get a relative tolerance of 1e-8.
    fixture = load_fixture("cox_adjusted_survival")
    lung = gw.load_dataset("lung", backend="pandas")
    lung = lung.dropna(subset=["time", "status", "age", "sex", "ph.ecog"]).reset_index(drop=True)
    lung["w"] = fixture["weights"]
    untied = lung.copy()
    untied["time"] = fixture["untied"]["time"]
    bladder2 = gw.load_dataset("bladder2", backend="pandas")
    main = "Surv(time, status) ~ sex + age + ph.ecog"
    stratified = "Surv(time, status) ~ age + ph.ecog + strata(sex)"
    times = [180, 365, 730]
    curves = {
        "untied": gw.CoxPH()
        .fit(main, data=untied)
        .adjusted_survival(variable="sex", data=untied, times=times, format="pandas"),
        "efron": gw.CoxPH()
        .fit(main, data=lung)
        .adjusted_survival(variable="sex", data=lung, times=times, format="pandas"),
        "breslow": gw.CoxPH(ties="breslow")
        .fit(main, data=lung)
        .adjusted_survival(variable="sex", data=lung, times=times, format="pandas"),
        "weighted": gw.CoxPH()
        .fit(main, data=lung, weights="w")
        .adjusted_survival(variable="sex", data=lung, times=times, format="pandas"),
        "strata": gw.CoxPH()
        .fit(stratified, data=lung)
        .adjusted_survival(
            variable="ph.ecog", data=lung, values=[0, 1, 2], times=times, format="pandas"
        ),
        "strata_variable": gw.CoxPH()
        .fit(stratified, data=lung)
        .adjusted_survival(variable="sex", data=lung, times=times, format="pandas"),
        "external": gw.CoxPH()
        .fit(main, data=lung)
        .adjusted_survival(
            variable="sex", data=lung[lung["age"] >= 70], times=times, format="pandas"
        ),
        "counting": gw.CoxPH()
        .fit("Surv(start, stop, event) ~ rx + size + number", data=bladder2, cluster="id")
        .adjusted_survival(variable="rx", data=bladder2, times=[10, 20, 30], format="pandas"),
    }
    for name, curve in curves.items():
        expected = fixture[name]
        n_times = len(expected["times"])
        # jsonlite writes each (time, value) matrix as a list of rows, and the curves come one
        # value after another.
        estimate = curve["estimate"].to_numpy().reshape(-1, n_times).T
        std_error = curve["std_error"].to_numpy().reshape(-1, n_times).T
        assert_allclose_to_r(
            estimate.ravel(),
            np.array(expected["estimate"], dtype=float).ravel(),
            what=f"{name} estimate",
        )
        assert_allclose_to_r(
            std_error.ravel(),
            np.array(expected["std_error"], dtype=float).ravel(),
            rtol=1e-9 if name == "untied" else 1e-8,
            atol=0.0,
            what=f"{name} std_error",
        )


@pytest.mark.parametrize("case", ["lung", "veteran", "pbc_test"])
def test_d_statistic_matches_r(case: str) -> None:
    # `veteran` scores by Karnofsky score, with many ties. `pbc_test` scores rows that the model
    # wasn't fit to.
    expected = load_fixture("d_statistic")[case]
    surv = Surv(
        time=np.array(expected["time"], dtype=float),
        event=np.array(expected["status"], dtype=int),
    )
    out = gw.d_statistic(surv, risk=np.array(expected["risk"], dtype=float), format="pandas")
    for column in ("estimate", "std_error", "conf_low", "conf_high", "r_squared"):
        assert_allclose_to_r(out[column].to_numpy(), [expected[column]], what=f"{case} {column}")
    assert out["n"].iloc[0] == len(expected["time"])
    assert out["n_event"].iloc[0] == expected["n_event"]


_LIFE_TABLE_COLUMNS = (
    "start",
    "end",
    "n_enter",
    "n_censor",
    "n_event",
    "n_risk",
    "prob_event",
    "estimate",
    "std_error",
    "conf_low",
    "conf_high",
    "density",
    "density_std_error",
    "hazard",
    "hazard_std_error",
)


@pytest.mark.parametrize(
    ("case", "breaks", "options"),
    [
        ("lung", range(0, 901, 150), {}),
        ("weighted", range(0, 1001, 250), {"weights": "w"}),
        # The last interval starts after every follow-up time, so it's empty.
        ("tail", [0, 300, 600, 900, 1200], {}),
        ("log_log", range(0, 901, 150), {"conf_type": "log-log"}),
    ],
)
def test_life_table_matches_r(case: str, breaks: Any, options: dict[str, Any]) -> None:
    fixture = load_fixture("life_table")
    lung = gw.load_dataset("lung", backend="pandas")
    lung["w"] = fixture["weights"]
    out = gw.life_table("Surv(time, status)", breaks=breaks, data=lung, format="pandas", **options)
    assert (out["strata"] == "all").all()
    for column in _LIFE_TABLE_COLUMNS:
        assert_allclose_to_r(out[column].to_numpy(), fixture[case][column], what=f"{case} {column}")


def test_life_table_by_sex_matches_r() -> None:
    fixture = load_fixture("life_table")["sex"]
    lung = gw.load_dataset("lung", backend="pandas")
    out = gw.life_table(
        "Surv(time, status) ~ sex", breaks=range(0, 901, 150), data=lung, format="pandas"
    )
    assert list(dict.fromkeys(out["strata"])) == ["sex=1", "sex=2"]
    for label, expected in fixture.items():
        block = out[out["strata"] == label]
        for column in _LIFE_TABLE_COLUMNS:
            assert_allclose_to_r(
                block[column].to_numpy(), expected[column], what=f"{label} {column}"
            )


def _mgus2_against_us() -> tuple[pd.DataFrame, gw.RateTable]:
    # us_mortality codes sex "female" and "male", and the rates are annual while follow-up is in
    # months. The fixture's calendar year is the year of diagnosis.
    mgus2 = gw.load_dataset("mgus2", backend="pandas")
    mgus2["sex"] = np.where(mgus2["sex"] == "F", "female", "male")
    rates = gw.RateTable(gw.load_dataset("us_mortality", backend="pandas"), age="age", year="year")
    return mgus2, rates


_PERSON_YEARS_COLUMNS = (
    "person_years",
    "n",
    "n_event",
    "expected",
    "ratio",
    "conf_low",
    "conf_high",
    "p_value",
)


@pytest.mark.parametrize(
    ("case", "options"),
    [
        ("overall", {}),
        ("sex_age", {"by": "sex", "age_breaks": "age"}),
        ("weighted", {"weights": "w", "age_breaks": "age", "year_breaks": "year"}),
        ("counting", {"by": "sex", "age_breaks": "age"}),
    ],
)
def test_person_years_matches_r(case: str, options: dict[str, Any]) -> None:
    fixture = load_fixture("person_years")
    mgus2, rates = _mgus2_against_us()
    mgus2["w"] = fixture["weights"]
    arguments = dict(options)
    for key in ("age_breaks", "year_breaks"):
        if key in arguments:
            arguments[key] = fixture[f"{arguments[key]}_breaks"]
    response = "Surv(futime, death)"
    if case == "counting":
        # The same follow-up split at 5 years into (start, stop] rows.
        first = mgus2.assign(
            start=0.0, stop=np.minimum(mgus2["futime"], 60.0), event=mgus2["death"]
        )
        first.loc[mgus2["futime"] > 60, "event"] = 0
        later = mgus2[mgus2["futime"] > 60].assign(start=60.0, stop=lambda d: d["futime"])
        later["event"] = later["death"]
        mgus2 = pd.concat([first, later]).sort_values(["id", "start"], kind="stable")
        response = "Surv(start, stop, event)"
    out = gw.person_years(
        response,
        age="age",
        year="dxyr",
        rates=rates,
        scale=12,
        data=mgus2,
        format="pandas",
        **arguments,
    )
    expected = fixture[case]
    for column in _PERSON_YEARS_COLUMNS:
        if column in expected:
            assert_allclose_to_r(out[column].to_numpy(), expected[column], what=f"{case} {column}")
    if case == "weighted":
        # The exact test needs a whole number of events, which fractional weights rarely give.
        whole = (out["n_event"] % 1 == 0) & (out["expected"] > 0)
        assert out["p_value"].isna().to_numpy().tolist() == (~whole).to_numpy().tolist()


def test_person_years_without_rates_matches_r() -> None:
    # Bands that leave some follow-up off the table, which is reported in a warning.
    expected = load_fixture("person_years")["no_rates"]
    mgus2, _ = _mgus2_against_us()
    with pytest.warns(UserWarning, match=f"{expected['offtable']:.6g} person-years"):
        out = gw.person_years(
            "Surv(futime, death) ~ sex",
            age="age",
            age_breaks=[60, 70, 80],
            scale=12,
            data=mgus2,
            format="pandas",
        )
    assert list(out.columns) == [
        "strata",
        "age_start",
        "age_end",
        "n",
        "person_years",
        "n_event",
    ]
    for column in ("person_years", "n", "n_event"):
        assert_allclose_to_r(out[column].to_numpy(), expected[column], what=f"no_rates {column}")


@pytest.mark.parametrize("ties", ["efron", "breslow"])
@pytest.mark.parametrize("kind", ["fractional", "whole"])
def test_cox_default_variance_follows_weights_as_in_r(ties: str, kind: str) -> None:
    # With `robust` left at its default, fractional weights give the robust variance and
    # whole-number weights the model-based one. The curve limits follow the variance.
    import pandas as pd

    fixture = load_fixture("robust_default_weights")
    lung = gw.load_dataset("lung", backend="pandas")
    lung["w"] = fixture["weights" if kind == "fractional" else "counts"]
    expected = fixture[ties][kind]
    cox = gw.CoxPH(ties=ties).fit("Surv(time, status) ~ age + sex", data=lung, weights="w")
    assert cox.robust is expected["robust"]
    assert_allclose_to_r(cox.coef_, expected["coef"], what=f"{ties} {kind} coef")
    assert_allclose_to_r(cox.std_error_, expected["se"], what=f"{ties} {kind} se")
    newdata = pd.DataFrame({"age": fixture["newdata_age"], "sex": fixture["newdata_sex"]})
    pred = cox.predict(newdata, type="survival", times=fixture["times"], ci=True)
    # jsonlite writes the (time, subject) matrices as lists of rows.
    lower = np.array(expected["lower"], dtype=float)
    upper = np.array(expected["upper"], dtype=float)
    for j in range(len(newdata)):
        col = f"subject_{j + 1}"
        assert_allclose_to_r(pred[f"{col}_lower"].to_numpy(), lower[:, j], what=f"{col} lower")
        assert_allclose_to_r(pred[f"{col}_upper"].to_numpy(), upper[:, j], what=f"{col} upper")


@pytest.mark.parametrize("kind", ["fractional", "whole", "fractional_sex"])
def test_km_default_variance_follows_weights_as_in_r(kind: str) -> None:
    fixture = load_fixture("robust_default_weights")
    lung = gw.load_dataset("lung", backend="pandas")
    lung["w"] = fixture["counts" if kind == "whole" else "weights"]
    surv = "Surv(time, status) ~ sex" if kind == "fractional_sex" else "Surv(time, status) ~ 1"
    km = gw.KaplanMeier().fit(surv, data=lung, weights="w")
    expected = fixture["km"][kind]
    assert list(km.strata_) == expected["strata"]
    assert_allclose_to_r(km.time_, expected["time"], what=f"km {kind} time")
    assert_allclose_to_r(km.survival_, expected["surv"], what=f"km {kind} surv")
    assert_allclose_to_r(km.conf_low_, expected["lower"], what=f"km {kind} lower")
    assert_allclose_to_r(km.conf_high_, expected["upper"], what=f"km {kind} upper")


def test_cox_survival_ci_matches_r() -> None:
    import pandas as pd

    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    fixture = load_fixture("cox_survci_breslow")
    cox = gw.CoxPH(ties="breslow").fit(y, df[["age", "sex"]])
    newdata = pd.DataFrame({"age": fixture["newdata_age"], "sex": fixture["newdata_sex"]})
    pred = cox.predict(newdata, type="survival", times=fixture["times"], ci=True)
    for j, subj in enumerate(("subj1", "subj2"), start=1):
        assert_allclose_to_r(
            pred[f"subject_{j}"].to_numpy(), fixture["surv"][subj], what=f"{subj} surv"
        )
        assert_allclose_to_r(
            pred[f"subject_{j}_lower"].to_numpy(), fixture["lower"][subj], what=f"{subj} lower"
        )
        assert_allclose_to_r(
            pred[f"subject_{j}_upper"].to_numpy(), fixture["upper"][subj], what=f"{subj} upper"
        )


def test_cox_predict_lp_and_risk_se_match_r() -> None:
    fixture = load_fixture("cox_predict_se")
    lung = gw.load_dataset("lung", backend="pandas")
    lung_inst = lung.dropna(subset=["inst"])
    formula = "Surv(time, status) ~ age + sex"
    fits = {
        "efron": gw.CoxPH().fit(formula, data=lung),
        "breslow": gw.CoxPH(ties="breslow").fit(formula, data=lung),
        "cluster": gw.CoxPH().fit(formula, data=lung_inst, cluster="inst"),
        "strata": gw.CoxPH().fit("Surv(time, status) ~ age + strata(sex)", data=lung),
    }
    newdata = pd.DataFrame({"age": fixture["newdata_age"], "sex": fixture["newdata_sex"]})
    for name, cox in fits.items():
        expected = fixture[name]
        columns = newdata[["age"]] if name == "strata" else newdata
        lp = cox.predict(columns, type="lp", ci=True, format="pandas")
        risk = cox.predict(columns, type="risk", ci=True, format="pandas")
        assert_allclose_to_r(lp["estimate"].to_numpy(), expected["lp"], what=f"{name} lp")
        assert_allclose_to_r(lp["std_error"].to_numpy(), expected["lp_se"], what=f"{name} lp se")
        assert_allclose_to_r(risk["estimate"].to_numpy(), expected["risk"], what=f"{name} risk")
        assert_allclose_to_r(
            risk["std_error"].to_numpy(), expected["risk_se"], what=f"{name} risk se"
        )


def _cumhaz_se_fits() -> dict[str, gw.CoxPH]:
    fixture = load_fixture("cox_cumhaz_se")
    lung = gw.load_dataset("lung", backend="pandas")
    lung_inst = lung.dropna(subset=["inst"])
    months = lung.assign(time=np.ceil(lung["time"] / 30), w=fixture["ties_weights"])
    formula = "Surv(time, status) ~ age + sex"
    return {
        "breslow": gw.CoxPH(ties="breslow").fit(formula, data=lung),
        "efron": gw.CoxPH().fit(formula, data=lung),
        "cluster_breslow": gw.CoxPH(ties="breslow").fit(formula, data=lung_inst, cluster="inst"),
        "cluster_efron": gw.CoxPH().fit(formula, data=lung_inst, cluster="inst"),
        "robust_efron": gw.CoxPH().fit(formula, data=lung, robust=True),
        "strata_efron": gw.CoxPH().fit("Surv(time, status) ~ age + strata(sex)", data=lung),
        "ties_efron": gw.CoxPH().fit(formula, data=months, weights="w"),
    }


@pytest.mark.parametrize(
    "name",
    [
        "breslow",
        "efron",
        "cluster_breslow",
        "cluster_efron",
        "robust_efron",
        "strata_efron",
        "ties_efron",
    ],
)
def test_cox_cumhaz_se_matches_r(name: str) -> None:
    from scipy.stats import norm

    fixture = load_fixture("cox_cumhaz_se")
    expected = fixture[name]
    cox = _cumhaz_se_fits()[name]
    newdata = pd.DataFrame({"age": fixture["newdata_age"], "sex": expected["newdata_sex"]})
    if name == "strata_efron":
        pred = cox.predict(
            newdata[["age"]],
            type="survival",
            times=expected["times"],
            strata=expected["newdata_sex"],
            ci=True,
            format="pandas",
        )
    else:
        pred = cox.predict(
            newdata, type="survival", times=expected["times"], ci=True, format="pandas"
        )
    z = float(norm.ppf(0.975))
    for j in (1, 2, 3):
        subj = f"subj{j}"
        surv = pred[f"subject_{j}"].to_numpy()
        lower = pred[f"subject_{j}_lower"].to_numpy()
        assert_allclose_to_r(surv, expected["surv"][subj], what=f"{name} {subj} surv")
        assert_allclose_to_r(lower, expected["lower"][subj], what=f"{name} {subj} lower")
        assert_allclose_to_r(
            pred[f"subject_{j}_upper"].to_numpy(),
            expected["upper"][subj],
            what=f"{name} {subj} upper",
        )
        # The log limits are S exp(-+z se), so the lower one gives back the cumhaz SE.
        assert_allclose_to_r(
            -np.log(lower / surv) / z, expected["std_chaz"][subj], what=f"{name} {subj} se"
        )


@pytest.mark.parametrize("name", ["cluster_efron", "ties_efron"])
def test_cox_trajectory_cumhaz_se_matches_r(name: str) -> None:
    # Subject 2 (age 50, sex 1) split over two intervals has the same curve as the fixed subject.
    fixture = load_fixture("cox_cumhaz_se")
    expected = fixture[name]
    cox = _cumhaz_se_fits()[name]
    times = expected["times"]
    split = (times[1] + times[2]) / 2
    trajectory = pd.DataFrame(
        {"tstart": [0.0, split], "tstop": [split, 9999.0], "age": [50.0, 50.0], "sex": [1, 1]}
    )
    pred = cox.predict(trajectory=trajectory, times=times, ci=True, format="pandas")
    for column, field in (
        ("subject_1", "surv"),
        ("subject_1_lower", "lower"),
        ("subject_1_upper", "upper"),
    ):
        assert_allclose_to_r(
            pred[column].to_numpy(), expected[field]["subj2"], what=f"{name} trajectory {field}"
        )


def test_cox_baseline_hazard_ci_matches_r() -> None:
    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    fixture = load_fixture("cox_basehaz_ci")
    cox = gw.CoxPH(ties="breslow").fit(y, df[["age", "sex"]])
    bh = cox.baseline_hazard(ci=True, conf_type="log-log", format="pandas")
    times = np.asarray(fixture["times"])
    idx = np.searchsorted(bh["time"].to_numpy(), times, side="right") - 1
    assert_allclose_to_r(bh["cumhaz"].to_numpy()[idx], fixture["cumhaz"], what="basehaz cumhaz")
    assert_allclose_to_r(
        bh["survival"].to_numpy()[idx], fixture["survival"], what="basehaz survival"
    )
    assert_allclose_to_r(
        bh["survival_lower"].to_numpy()[idx],
        fixture["lower_loglog"],
        what="basehaz survival lower (log-log)",
    )
    assert_allclose_to_r(
        bh["survival_upper"].to_numpy()[idx],
        fixture["upper_loglog"],
        what="basehaz survival upper (log-log)",
    )


def test_cox_residuals_breslow_match_r() -> None:
    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    fixture = load_fixture("cox_residuals_breslow")
    cox = gw.CoxPH(ties="breslow").fit(y, df[["age", "sex"]])

    dev = cox.residuals("deviance")
    assert_allclose_to_r(dev, fixture["deviance"], what="deviance residuals")

    score = cox.residuals("score", format="pandas")
    assert_allclose_to_r(score["age"].to_numpy(), fixture["score_age"], what="score age")
    assert_allclose_to_r(score["sex"].to_numpy(), fixture["score_sex"], what="score sex")

    dfb = cox.residuals("dfbeta", format="pandas")
    assert_allclose_to_r(dfb["age"].to_numpy(), fixture["dfbeta_age"], what="dfbeta age")
    assert_allclose_to_r(dfb["sex"].to_numpy(), fixture["dfbeta_sex"], what="dfbeta sex")

    dfbs = cox.residuals("dfbetas", format="pandas")
    assert_allclose_to_r(dfbs["age"].to_numpy(), fixture["dfbetas_age"], what="dfbetas age")
    assert_allclose_to_r(dfbs["sex"].to_numpy(), fixture["dfbetas_sex"], what="dfbetas sex")

    ssch = cox.residuals("scaledsch", format="pandas")
    assert_allclose_to_r(
        ssch["age"].to_numpy(), fixture["scaledsch_age"], what="scaled schoenfeld age"
    )
    assert_allclose_to_r(
        ssch["sex"].to_numpy(), fixture["scaledsch_sex"], what="scaled schoenfeld sex"
    )

    lev = cox.residuals("leverage")
    assert_allclose_to_r(lev, fixture["leverage"], what="leverage")


@pytest.mark.parametrize("dist", ["weibull", "exponential", "lognormal", "loglogistic"])
def test_aft_matches_r_survreg(dist: str) -> None:
    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    fixture = load_fixture(f"aft_{dist}")
    model = gw.AFT(dist).fit(y, df[["age", "sex"]])
    assert model.term_names_ == fixture["terms"]
    # Newton-Raphson and survreg reach the same maximum, so the fits agree to about 1e-10.
    assert_allclose_to_r(model.coef_, fixture["coef"], what=f"{dist} coef")
    assert_allclose_to_r(model.std_error_, fixture["coef_se"], what=f"{dist} se")
    assert_allclose_to_r(model.scale_, fixture["scale"], what=f"{dist} scale")
    assert_allclose_to_r(model.loglik_, fixture["loglik"], what=f"{dist} loglik")
    if dist != "exponential":
        assert_allclose_to_r(
            model.log_scale_se_, fixture["log_scale_se"], what=f"{dist} log-scale se"
        )

    # Predicted survival-time quantiles match survreg's predict(type="quantile").
    newdata = pd.DataFrame(fixture["pred_newdata"])
    pred = model.predict(newdata, type="quantile", p=fixture["pred_p"])
    ours = pred[[c for c in pred.columns if c != "p"]].to_numpy().T  # subjects x p
    assert_allclose_to_r(
        ours.ravel(), np.array(fixture["pred_quantile"]).ravel(), what=f"{dist} quantiles"
    )

    # The limits come from the delta method with the full variance, scale included:
    # q * exp(+/- z * se(q) / q), with se(q) from survreg's predict(se.fit = TRUE).
    q_r = np.array(fixture["pred_quantile"])
    se_r = np.array(fixture["pred_quantile_se"])
    z = 1.959963984540054
    with_ci = model.predict_quantile(newdata, p=fixture["pred_p"], ci=True, format="pandas")
    n_subj = q_r.shape[0]
    for bound, sign in (("lower", -1.0), ("upper", 1.0)):
        ours_ci = np.array([with_ci[f"subject_{i + 1}_{bound}"] for i in range(n_subj)])
        assert_allclose_to_r(
            ours_ci.ravel(),
            (q_r * np.exp(sign * z * se_r / q_r)).ravel(),
            what=f"{dist} quantile {bound} limits",
        )

    # Survival and restricted-mean standard errors also use the full variance. The fixture's
    # gradients are numerical (numDeriv), so they agree to about 1e-8.
    _assert_survival_and_rmst_match(model, fixture, label=dist)


def _assert_survival_and_rmst_match(
    model: Any, fixture: dict[str, Any], *, label: str, rtol: float = 1e-8
) -> None:
    """Survival at `pred_times` and the restricted mean to `tau`, with their standard errors.

    The plain survival limits are `S +/- z se(S)`, and the restricted-mean limits
    `rmst * exp(+/- z se / rmst)`, so both carry the fixture's standard errors. `rtol` is for the
    estimates, and the limits get ten times as much.
    """
    newdata = pd.DataFrame(fixture["pred_newdata"])
    n_subj = len(newdata)
    z = 1.959963984540054
    s_r = np.array(fixture["pred_survival"])
    s_se_r = np.array(fixture["pred_survival_se"])
    s = model.predict(
        newdata,
        type="survival",
        times=fixture["pred_times"],
        ci=True,
        conf_type="plain",
        format="pandas",
    )
    ours_s = np.array([s[f"subject_{i + 1}"] for i in range(n_subj)])
    assert_allclose_to_r(ours_s.ravel(), s_r.ravel(), rtol=rtol, what=f"{label} survival")
    ours_low = np.array([s[f"subject_{i + 1}_lower"] for i in range(n_subj)])
    assert_allclose_to_r(
        ours_low.ravel(),
        (s_r - z * s_se_r).ravel(),
        rtol=10 * rtol,
        what=f"{label} survival limits",
    )

    rmst_r = np.array(fixture["rmst"])
    rmst_se_r = np.array(fixture["rmst_se"])
    e = model.predict_expectation(newdata, tau=fixture["tau"], ci=True, format="pandas")
    assert_allclose_to_r(
        [e[f"subject_{i + 1}"][0] for i in range(n_subj)], rmst_r, rtol=rtol, what=f"{label} rmst"
    )
    for bound, sign in (("lower", -1.0), ("upper", 1.0)):
        assert_allclose_to_r(
            [e[f"subject_{i + 1}_{bound}"][0] for i in range(n_subj)],
            rmst_r * np.exp(sign * z * rmst_se_r / rmst_r),
            rtol=10 * rtol,
            what=f"{label} rmst {bound} limits",
        )


def test_aft_gengamma_matches_r() -> None:
    """The generalized gamma against flexsurv's likelihood, maximized to about 1e-8.

    The fixture comes from `scripts/generate_gengamma_fixture.R`. Its derivatives are numerical,
    so the variance and the standard errors agree to about 1e-7.
    """
    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    fixture = load_fixture("aft_gengamma")
    model = gw.AFT("gengamma").fit(y, df[["age", "sex"]])
    tol = {"rtol": 1e-7, "atol": 0.0}
    assert model.term_names_ == fixture["terms"]
    assert_allclose_to_r(model.coef_, fixture["coef"], **tol, what="gengamma coef")
    assert_allclose_to_r(model.std_error_, fixture["coef_se"], rtol=1e-6, what="gengamma se")
    assert_allclose_to_r(model.scale_, fixture["scale"], **tol, what="gengamma scale")
    assert_allclose_to_r(model.Q_, fixture["Q"], **tol, what="gengamma Q")
    assert_allclose_to_r(model.Q_se_, fixture["Q_se"], rtol=1e-6, what="gengamma Q se")
    assert_allclose_to_r(
        model.log_scale_se_, fixture["log_scale_se"], rtol=1e-6, what="gengamma log-scale se"
    )
    assert_allclose_to_r(
        model.vcov_.ravel(),
        np.array(fixture["vcov"]).ravel(),
        rtol=1e-5,
        atol=1e-9,
        what="gengamma vcov",
    )
    assert_allclose_to_r(model.loglik_, fixture["loglik"], what="gengamma loglik")

    newdata = pd.DataFrame(fixture["pred_newdata"])
    n_subj = len(newdata)
    q = model.predict_quantile(newdata, p=fixture["pred_p"], ci=True, format="pandas")
    ours_q = np.array([q[f"subject_{i + 1}"] for i in range(n_subj)])
    assert_allclose_to_r(
        ours_q.ravel(), np.array(fixture["pred_quantile"]).ravel(), **tol, what="gengamma quantiles"
    )
    q_r = np.array(fixture["pred_quantile"])
    se_r = np.array(fixture["pred_quantile_se"])
    z = 1.959963984540054
    for bound, sign in (("lower", -1.0), ("upper", 1.0)):
        ours_ci = np.array([q[f"subject_{i + 1}_{bound}"] for i in range(n_subj)])
        assert_allclose_to_r(
            ours_ci.ravel(),
            (q_r * np.exp(sign * z * se_r / q_r)).ravel(),
            rtol=1e-7,
            atol=0.0,
            what=f"gengamma quantile {bound} limits",
        )

    s = model.predict(newdata, type="survival", times=fixture["pred_times"], format="pandas")
    ours_s = np.array([s[f"subject_{i + 1}"] for i in range(n_subj)])
    assert_allclose_to_r(
        ours_s.ravel(), np.array(fixture["pred_survival"]).ravel(), **tol, what="gengamma survival"
    )
    assert_allclose_to_r(
        model.predict(newdata, type="mean"), fixture["mean"], **tol, what="gengamma mean"
    )
    assert_allclose_to_r(
        model.predict(newdata, type="rmst", tau=fixture["tau"]),
        fixture["rmst"],
        **tol,
        what="gengamma rmst",
    )
    _assert_survival_and_rmst_match(model, fixture, label="gengamma", rtol=1e-7)
    assert_allclose_to_r(
        model.residuals("cox_snell"), fixture["cox_snell"], **tol, what="gengamma cox-snell"
    )
    # The fixture's score has a column per parameter, and the residuals one per coefficient. Each
    # column agrees to about 1e-8 of its largest value.
    score = model.residuals("score", format="pandas").to_numpy()
    expected_score = np.array(fixture["score"])[:, :3]
    for j, term in enumerate(model.term_names_):
        assert_allclose_to_r(
            score[:, j],
            expected_score[:, j],
            rtol=0.0,
            atol=1e-7 * float(np.max(np.abs(expected_score[:, j]))),
            what=f"gengamma score {term}",
        )

    nested = model.test_distributions(format="pandas")
    expected = fixture["nested"]
    assert list(nested["dist"]) == [row["dist"] for row in expected]
    assert list(nested["df"]) == [row["df"] for row in expected]
    for column in ("loglik", "aic"):
        assert_allclose_to_r(
            nested[column].to_numpy(),
            [row[column] for row in expected],
            what=f"gengamma nested {column}",
        )
    for column in ("lr_statistic", "p_value"):
        assert_allclose_to_r(
            nested[column].to_numpy(),
            [row[column] for row in expected],
            rtol=1e-6,
            atol=0.0,
            what=f"gengamma nested {column}",
        )


@pytest.mark.parametrize("dist", ["weibull", "exponential", "lognormal", "loglogistic"])
def test_aft_residuals_match_r(dist: str) -> None:
    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    fixture = load_fixture(f"aft_residuals_{dist}")
    model = gw.AFT(dist).fit(y, df[["age", "sex"]])

    # The fixture's fits stop at survreg's default tolerance, which limits the agreement. The
    # response residual is on the time scale, where the values run to the hundreds.
    resp = model.residuals("response")
    assert_allclose_to_r(resp, fixture["response"], rtol=0.0, atol=1e-6, what=f"{dist} response")

    dev = model.residuals("deviance")
    assert_allclose_to_r(dev, fixture["deviance"], rtol=0.0, atol=1e-9, what=f"{dist} deviance")

    # dfbeta uses the score of every parameter, the log scale included, as survreg's does.
    dfb = model.residuals("dfbeta", format="pandas")
    dfbs = model.residuals("dfbetas", format="pandas")
    for term, key in (("(Intercept)", "intercept"), ("age", "age"), ("sex", "sex")):
        expected = np.array(fixture[f"dfbeta_{key}"])
        assert_allclose_to_r(
            dfb[term].to_numpy(),
            expected,
            rtol=0.0,
            atol=1e-9 * float(np.max(np.abs(expected))),
            what=f"{dist} dfbeta {term}",
        )
        assert_allclose_to_r(
            dfbs[term].to_numpy(),
            fixture[f"dfbetas_{key}"],
            rtol=0.0,
            atol=1e-9,
            what=f"{dist} dfbetas {term}",
        )


def test_aalen_johansen_cif_matches_r() -> None:
    df = gw.load_dataset("mgus2", backend="pandas")
    etime = np.where(df["pstat"] == 1, df["ptime"], df["futime"])
    event = np.where(df["pstat"] == 1, 1, 2 * df["death"])  # 0 censor, 1 pcm, 2 death
    y = Surv(
        time=etime,
        event=pd.Categorical.from_codes(event, categories=["censor", "pcm", "death"]),
    )
    fixture = load_fixture("cif_mgus2")

    table = gw.AalenJohansen().fit(y).to_frame(format="pandas")
    pcm = table[table["cause"] == "pcm"].sort_values("time")
    death = table[table["cause"] == "death"].sort_values("time")

    assert_allclose_to_r(pcm["n_risk"].to_numpy(), fixture["n_risk"], what="n_risk")
    assert_allclose_to_r(pcm["estimate"].to_numpy(), fixture["cif_pcm"], what="CIF pcm")
    assert_allclose_to_r(death["estimate"].to_numpy(), fixture["cif_death"], what="CIF death")
    assert_allclose_to_r(pcm["std_error"].to_numpy(), fixture["se_pcm"], atol=1e-8, what="se pcm")
    assert_allclose_to_r(
        death["std_error"].to_numpy(), fixture["se_death"], atol=1e-8, what="se death"
    )


_CIF_CONF = [("plain", "plain"), ("log", "log"), ("log-log", "loglog")]


def test_aalen_johansen_cif_ci_matches_r() -> None:
    df = gw.load_dataset("mgus2", backend="pandas")
    etime = np.where(df["pstat"] == 1, df["ptime"], df["futime"])
    event = np.where(df["pstat"] == 1, 1, 2 * df["death"])
    y = Surv(
        time=etime,
        event=pd.Categorical.from_codes(event, categories=["censor", "pcm", "death"]),
    )
    fixture = load_fixture("cif_mgus2")

    for conf_type, key in _CIF_CONF:
        table = gw.AalenJohansen(conf_type=conf_type).fit(y).to_frame(format="pandas")
        pcm = table[table["cause"] == "pcm"].sort_values("time")
        death = table[table["cause"] == "death"].sort_values("time")
        assert_allclose_to_r(
            pcm["conf_low"].to_numpy(),
            fixture[f"lower_pcm_{key}"],
            atol=1e-8,
            what=f"pcm lower {conf_type}",
        )
        assert_allclose_to_r(
            pcm["conf_high"].to_numpy(),
            fixture[f"upper_pcm_{key}"],
            atol=1e-8,
            what=f"pcm upper {conf_type}",
        )
        assert_allclose_to_r(
            death["conf_low"].to_numpy(),
            fixture[f"lower_death_{key}"],
            atol=1e-8,
            what=f"death lower {conf_type}",
        )
        assert_allclose_to_r(
            death["conf_high"].to_numpy(),
            fixture[f"upper_death_{key}"],
            atol=1e-8,
            what=f"death upper {conf_type}",
        )


def test_aalen_johansen_cif_ci_at_zero_and_one_matches_r() -> None:
    # One cause takes everyone (its CIF runs from 0 to 1) and the other never occurs. The standard
    # error is 0 at both ends, so the limits are the estimate on every scale.
    fixture = load_fixture("cif_edges")
    y = Surv(
        time=fixture["time"],
        event=pd.Categorical(fixture["event"], categories=fixture["levels"]),
    )
    for conf_type, key in _CIF_CONF:
        table = gw.AalenJohansen(conf_type=conf_type).fit(y).to_frame(format="pandas")
        for cause in ("a", "b"):
            rows = table[table["cause"] == cause].sort_values("time")
            assert_allclose_to_r(
                rows["estimate"].to_numpy(), fixture[f"cif_{cause}"], what=f"CIF {cause}"
            )
            assert_allclose_to_r(
                rows["std_error"].to_numpy(), fixture[f"se_{cause}"], what=f"se {cause}"
            )
            assert_allclose_to_r(
                rows["conf_low"].to_numpy(),
                fixture[f"lower_{cause}_{key}"],
                what=f"{cause} lower {conf_type}",
            )
            assert_allclose_to_r(
                rows["conf_high"].to_numpy(),
                fixture[f"upper_{cause}_{key}"],
                what=f"{cause} upper {conf_type}",
            )


def test_calibration_incidence_reads_aj_steps() -> None:
    df = gw.load_dataset("mgus2", backend="pandas")
    etime = np.where(df["pstat"] == 1, df["ptime"], df["futime"])
    cause = np.where(df["pstat"] == 1, 1, 2 * df["death"])
    y = Surv(
        time=etime,
        event=pd.Categorical.from_codes(cause, categories=["censor", "pcm", "death"]),
    )
    fixture = load_fixture("calibration_incidence_mgus2")
    times = np.array(fixture["times"])
    # With every prediction 0, the error is the Aalen-Johansen reference itself, read as a
    # right-continuous step function between the event times.
    zeros = np.zeros((y.n, times.shape[0]))
    err = gw.calibration_incidence(y, zeros, times, cause=1)
    assert_allclose_to_r(err, fixture["cif_pcm"], what="calibration_incidence reference")


def test_finegray_matches_r() -> None:
    df = gw.load_dataset("mgus2", backend="pandas")
    etime = np.where(df["pstat"] == 1, df["ptime"], df["futime"])
    cause = np.where(df["pstat"] == 1, 1, 2 * df["death"])
    y = Surv(
        time=etime,
        event=pd.Categorical.from_codes(cause, categories=["censor", "pcm", "death"]),
    )
    fixture = load_fixture("finegray_mgus2_pcm")
    fg = gw.FineGray("pcm").fit(y, df[["age", "sex"]])
    assert fg.term_names_ == fixture["terms"]
    assert_allclose_to_r(fg.coef_, fixture["coef"], what="fine-gray coef")
    assert_allclose_to_r(fg.naive_std_error_, fixture["naive_se"], what="fine-gray naive se")
    assert_allclose_to_r(fg.std_error_, fixture["robust_se"], what="fine-gray robust se")

    # The predicted CIF is 1 - S(t | x) from the same weighted Cox fit.
    newdata = pd.DataFrame({"age": fixture["newdata_age"], "sex": fixture["newdata_sex"]})
    cif = fg.predict_cumulative_incidence(newdata, times=fixture["times"], format="pandas")
    assert_allclose_to_r(cif["subject_1"], fixture["cif"]["subj1"], what="fine-gray cif 1")
    assert_allclose_to_r(cif["subject_2"], fixture["cif"]["subj2"], what="fine-gray cif 2")


def _mgus2_illness_death():  # type: ignore[no-untyped-def]
    """Build the mgus -> pcm -> death counting-process intervals from mgus2."""
    df = gw.load_dataset("mgus2", backend="pandas")
    t0: list[float] = []
    t1: list[float] = []
    frm: list[str] = []
    evt: list[Any] = []
    for i in range(len(df)):
        pt, ft = df["ptime"][i], df["futime"][i]
        prog, died = df["pstat"][i] == 1, df["death"][i] == 1
        if prog and pt < ft:
            t0 += [0, pt]
            t1 += [pt, ft]
            frm += ["mgus", "pcm"]
            evt += ["pcm", "death" if died else None]
        else:
            t0 += [0]
            t1 += [ft]
            frm += ["mgus"]
            evt += ["death" if died else ("pcm" if prog else None)]
    keep = [b > a for a, b in zip(t0, t1, strict=True)]
    sel = lambda xs: [x for x, k in zip(xs, keep, strict=True) if k]  # noqa: E731
    return sel(t0), sel(t1), sel(frm), sel(evt)


def test_grays_test_matches_r() -> None:
    df = gw.load_dataset("mgus2", backend="pandas")
    etime = np.where(df["pstat"] == 1, df["ptime"], df["futime"])
    cause = np.where(df["pstat"] == 1, 1, 2 * df["death"])
    y = Surv(
        time=etime,
        event=pd.Categorical.from_codes(cause, categories=["censor", "pcm", "death"]),
    )
    fixture = load_fixture("grays_test_mgus2_sex")

    tol = dict(rtol=1e-6, atol=1e-6)
    result_pcm = gw.grays_test(y, group=df["sex"], cause="pcm")
    assert_allclose_to_r(
        result_pcm.statistic, fixture["pcm"]["statistic"], what="gray pcm stat", **tol
    )
    assert_allclose_to_r(result_pcm.p_value, fixture["pcm"]["p_value"], what="gray pcm p", **tol)
    assert result_pcm.df == int(fixture["pcm"]["df"])

    result_death = gw.grays_test(y, group=df["sex"], cause="death")
    assert_allclose_to_r(
        result_death.statistic, fixture["death"]["statistic"], what="gray death stat", **tol
    )
    assert_allclose_to_r(
        result_death.p_value, fixture["death"]["p_value"], what="gray death p", **tol
    )
    assert result_death.df == int(fixture["death"]["df"])


def test_grays_test_three_groups_matches_r() -> None:
    df = gw.load_dataset("mgus2", backend="pandas")
    etime = np.where(df["pstat"] == 1, df["ptime"], df["futime"])
    cause = np.where(df["pstat"] == 1, 1, 2 * df["death"])
    y = Surv(
        time=etime,
        event=pd.Categorical.from_codes(cause, categories=["censor", "pcm", "death"]),
    )
    fixture = load_fixture("grays_test_mgus2_age")

    age_group = np.where(df["age"] < 60, "young", np.where(df["age"] < 70, "mid", "old"))
    tol = dict(rtol=1e-6, atol=1e-6)
    result = gw.grays_test(y, group=age_group, cause="pcm")
    assert_allclose_to_r(result.statistic, fixture["pcm"]["statistic"], what="gray age stat", **tol)
    assert_allclose_to_r(result.p_value, fixture["pcm"]["p_value"], what="gray age p", **tol)
    assert result.df == int(fixture["pcm"]["df"])


def test_multistate_occupancy_matches_r() -> None:
    t0, t1, frm, evt = _mgus2_illness_death()
    fixture = load_fixture("multistate_mgus2")
    ms = gw.MultiState().fit(t0, t1, frm, evt, states=("mgus", "pcm", "death"))
    table = ms.to_frame(format="pandas")
    assert_allclose_to_r(table["time"].to_numpy(), fixture["time"], what="ms time")
    for state in ("mgus", "pcm", "death"):
        assert_allclose_to_r(table[state].to_numpy(), fixture[state], what=f"occupancy {state}")


def test_brier_score_matches_r() -> None:
    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    fixture = load_fixture("brier_lung")
    times = np.asarray(fixture["times"], dtype=float)
    cox = gw.CoxPH().fit(y, df[["age", "sex"]])
    pred = cox.predict(df[["age", "sex"]], type="survival", times=times)
    probs = pred[[f"subject_{i + 1}" for i in range(len(df))]].to_numpy().T
    assert_allclose_to_r(gw.brier_score(y, probs, times), fixture["brier"], what="brier")


def test_time_dependent_auc_matches_r() -> None:
    # Validates the Uno IPCW formula against an independent R implementation
    # (uno_td_auc() in scripts/regenerate_r_fixtures.R, no third-party packages).
    # The marker values from R's coxph are stored in the fixture so that the test
    # isolates the AUC formula from Cox LP estimation precision.
    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    fixture = load_fixture("td_auc_lung")
    times = np.asarray(fixture["times"], dtype=float)
    marker = np.asarray(fixture["marker"], dtype=float)
    auc = gw.time_dependent_auc(y, marker, times=times)
    assert_allclose_to_r(auc, fixture["auc"], atol=1e-9, what="td_auc")


def test_concordance_index_matches_r() -> None:
    # concordance_index() of the Cox linear predictor equals the model's concordance.
    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    fixture = load_fixture("cox_diag_efron")
    cox = gw.CoxPH(ties="efron").fit(y, df[["age", "sex"]])
    c = gw.concordance_index(y, cox.predict(type="lp"))
    assert_allclose_to_r(c, fixture["concordance"], what="concordance_index")


@pytest.mark.rparity
def test_concordance_index_weights_match_r() -> None:
    fixture = load_fixture("concordance_weights_lung")
    y = Surv(time=fixture["time"], event=fixture["status"])
    for score, expected in fixture["concordance"].items():
        risk = np.asarray(fixture["scores"][score], dtype=float)
        c = gw.concordance_index(y, risk)
        assert_allclose_to_r(c, expected["unweighted"], what=f"concordance {score}")
        # Python's weights must be positive, so the fixture's weights with zeros are R's alone.
        for kind in ("integer", "fractional"):
            w = np.asarray(fixture["weights"][kind], dtype=float)
            c = gw.concordance_index(y, risk, weights=w)
            assert_allclose_to_r(c, expected[kind], what=f"concordance {score} {kind}")


@pytest.mark.rparity
def test_concordance_index_ipcw_matches_r() -> None:
    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    fixture = load_fixture("concordance_ipcw_lung")
    marker = np.asarray(load_fixture("td_auc_lung")["marker"], dtype=float)
    c_default = gw.concordance_index_ipcw(y, marker)
    assert_allclose_to_r(c_default, fixture["c_ipcw_default"], what="ipcw_c_default")
    c_tau365 = gw.concordance_index_ipcw(y, marker, tau=365.0)
    assert_allclose_to_r(c_tau365, fixture["c_ipcw_tau365"], what="ipcw_c_tau365")


@pytest.mark.rparity
def test_concordance_index_ci_se_matches_r_jackknife() -> None:
    fixture = load_fixture("concordance_ci_ij")
    # The R standard errors are infinitesimal-jackknife values from central differences, so they
    # agree to about 1e-9.
    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    marker = np.asarray(load_fixture("td_auc_lung")["marker"], dtype=float)
    for key, tau in (("lung_default", None), ("lung_tau365", 365.0)):
        res = gw.concordance_index_ci(y, marker, tau=tau)
        assert_allclose_to_r(res.estimate, fixture[key]["estimate"], what=f"{key} C")
        assert_allclose_to_r(res.se, fixture[key]["se"], rtol=1e-7, what=f"{key} se")

    mg = gw.load_dataset("mgus2", backend="pandas")
    etime = np.where(mg["pstat"] == 1, mg["ptime"], mg["futime"])
    cause = np.where(mg["pstat"] == 1, 1, 2 * mg["death"])
    y_cr = Surv(
        time=etime,
        event=pd.Categorical.from_codes(cause, categories=["censor", "pcm", "death"]),
    )
    res = gw.concordance_index_ci(y_cr, mg["age"].to_numpy(dtype=float), cause=1)
    expected = fixture["mgus2_pcm_age"]
    assert_allclose_to_r(res.estimate, expected["estimate"], what="mgus2 pcm C")
    assert_allclose_to_r(res.se, expected["se"], rtol=1e-7, what="mgus2 pcm se")

    cmp = gw.concordance_index_compare(y, marker, df["age"].to_numpy(dtype=float))
    expected = fixture["compare_lung_lp_age"]
    assert_allclose_to_r(cmp.delta, expected["difference"], what="lung lp - age")
    assert_allclose_to_r(cmp.se, expected["se"], rtol=1e-7, what="lung lp - age se")
    male = (mg["sex"] == "M").to_numpy(dtype=float)
    cmp = gw.concordance_index_compare(y_cr, mg["age"].to_numpy(dtype=float), male, cause=1)
    expected = fixture["compare_mgus2_age_sex"]
    assert_allclose_to_r(cmp.delta, expected["difference"], what="mgus2 age - sex")
    assert_allclose_to_r(cmp.se, expected["se"], rtol=1e-7, what="mgus2 age - sex se")


def test_risk_table_numbers_match_r() -> None:
    # get_risk_table_frame() needs only numpy/pandas (no plotnine), so it runs here.
    fixture = load_fixture("risk_table_lung_sex")
    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    km = gw.KaplanMeier().fit(y, by=df["sex"])
    rtd = gw.get_risk_table_frame(km, times=fixture["times"], format="pandas")
    for label, expected in fixture["n_risk"].items():
        sub = rtd[rtd["strata"] == f"sex={label}"].sort_values("time")
        assert_allclose_to_r(sub["n_risk"].to_numpy(), expected, what=f"n_risk sex={label}")


def test_cox_conditional_after_ci_matches_r() -> None:
    import pandas as pd

    df = gw.load_dataset("lung", backend="pandas")
    y = Surv(time=df["time"], event=df["status"] == 2)
    fixture = load_fixture("cox_conditional_ci")
    cox = gw.CoxPH(ties="breslow").fit(y, df[["age", "sex"]])
    newdata = pd.DataFrame({"age": fixture["newdata_age"], "sex": fixture["newdata_sex"]})
    pred = cox.predict(
        newdata,
        type="survival",
        times=fixture["times"],
        conditional_after=fixture["start_time"],
        ci=True,
        format="pandas",
    )
    for j, subj in enumerate(("subj1", "subj2"), start=1):
        assert_allclose_to_r(
            pred[f"subject_{j}"].to_numpy(),
            fixture["surv"][subj],
            what=f"conditional {subj} surv",
        )
        assert_allclose_to_r(
            pred[f"subject_{j}_lower"].to_numpy(),
            fixture["lower"][subj],
            what=f"conditional {subj} lower",
        )
        assert_allclose_to_r(
            pred[f"subject_{j}_upper"].to_numpy(),
            fixture["upper"][subj],
            what=f"conditional {subj} upper",
        )
