#!/usr/bin/env python3
"""ICME-R12G final report and contract generators (public-safe aggregates only)."""
from __future__ import annotations

import csv
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12g_common as rc  # noqa: E402


def _load(name):
    p = HERE / name
    return rc.load(p) if p.is_file() else None


def _csv(name):
    p = HERE / name
    return list(csv.DictReader(open(p, newline="", encoding="utf-8"))) if p.is_file() else []


def fmt(x, nd=4):
    try:
        return f"{float(x):.{nd}f}"
    except Exception:
        return "n/a"


def make_contract():
    dec = _load("R12G_SCIENTIFIC_DECISION.json")
    t2a = _load("R12G_T2A_SUMMARY.json")
    t2b = _load("R12G_T2B_SUMMARY.json")
    t2c = _load("R12G_T2C_SUMMARY.json")
    t3 = _load("R12G_T3_SUMMARY.json")
    ref = _load("R12G_REFERENCE_TESTS.json")
    fixtures = _load("R12G_DETERMINISTIC_FIXTURES.json")
    if not dec:
        return
    primary = dec["classifications"]["primary_prospective_diagnostic"]
    contract = {
        "schema": "icme-r12g-diagnostic-contract-v1",
        "contract_version": "R12G-DIAGNOSTIC-CONTRACT-V1",
        "created_utc": rc.now_utc(), "starting_head": rc.STARTING_HEAD,
        "stage": "ICME-R12G",
        "primary_prospective_diagnostic": primary,
        "final_decision": dec["final_decision"],
        "classifications": dec["classifications"],
        "reference_implementation": "r12g_reference_diagnostic.py",
        "reference_tests_status": None if ref is None else ref["status"],
        "deterministic_fixtures": "R12G_DETERMINISTIC_FIXTURES.json",
        "supported_interface": {
            "inputs": ["synthetic or caller-supplied numeric feature arrays per representation/evaluation participant",
                       "target arrays training/evaluation (no identifiers required)",
                       "allocation manifest with participant subsets, offsets, segment length, participant-grouped inner folds",
                       "common-reference V (fixed or training-derived) and readout arms"],
            "readouts": ["A_tuned_ridge (full inner participant-grouped 3-fold CV over 13-point extended grid)",
                         "fixed_df_0.01", "fixed_norm_100"],
            "components": ["energy_nmse", "alignment_nmse", "nmse"],
            "fixed_denominator_diagnostics": ["oracle_cov (benchmark)", "ar1_cov_train", "emp_taper_cov_train", "iid_proxy", "strict train-only CV"],
            "full_pipeline_surrogates": ["parametric_cov_surrogate", "phase_randomized_surrogate"],
            "random_denominator_rule": "Recompute V per surrogate/test draw from that draw's training target pool; fixed-V analytical moments are not exact for random denominators.",
            "adaptive_rule": "Every surrogate draw must refit Arm A inner CV penalty selection; plug-in selected-penalty fixed-operator moments are outcome-dependent and not qualified.",
            "reporting_requirements": ["observed interaction", "surrogate null mean/variance/central interval",
                                       "two-sided add-one p-value", "conditional coverage", "matched conditional variance ratio",
                                       "design-cluster uncertainty (bootstrap over independent designs)"],
        },
        "qualified_diagnostics": {m: (t2b["labels"][m]["full_qualification"] if t2b else None) for m in ("parametric", "phase")},
        "task2a_labels": None if t2a is None else {
            "oracle_fixed_arm_valid": t2a["oracle_fixed_arm_valid"],
            "training_covariance_labels": t2a["training_covariance_labels"],
            "strict_cv_labels": t2a["strict_cv_labels"]},
        "task2b_labels": None if t2b is None else t2b["labels"],
        "task2c_labels": None if t2c is None else t2c["labels"],
        "task3_labels": None if t3 is None else t3["labels"],
        "unsupported_methods_and_prohibited_claims": dec["classifications"]["unsupported_methods_and_prohibited_claims"],
        "change_control": "Any future modification requires a new contract version and independent verification; R12G synthetic criteria remain the qualification basis; no ds007216 outcome tuning.",
    }
    rc.write_json(HERE / "R12G_DIAGNOSTIC_CONTRACT_V1.json", contract)
    L = []
    A = L.append
    A("# ICME-R12G Versioned Diagnostic Contract — `R12G-DIAGNOSTIC-CONTRACT-V1`")
    A("")
    A("**Status:** final R12G contract derived from predeclared synthetic criteria only. **Primary prospective diagnostic:** "
      f"`{primary}`. **Final decision:** `{dec['final_decision']}`.")
    A("")
    A("## 1. Scope and validity boundaries")
    A("")
    A("This contract qualifies covariance-aware null diagnostics for future prospective use (e.g. R13 only if separately authorized). "
      "It does **not** authorize R13 execution, manuscript drafting, mitigation search, participant data acquisition, R11G/dataset access, or any causal/neural-alignment claim. "
      "All qualification decisions use synthetic simulations and existing public R12/R12F receipts only; no ds007216 outcome was used to tune parameters or thresholds.")
    A("")
    A("## 2. Readout semantics")
    A("")
    A("- Training-only StandardScaler (ddof=0; zero-variance scale=1), centered-design SVD, unpenalized intercept, Ridge with `alpha_actual = alpha_normalized * n_fit`.")
    A("- Arms: `A_tuned_ridge` (13-point extended grid, 3-fold participant-grouped inner CV on fit-fold target variance `var_in`, full refit inside each surrogate draw), `fixed_df_0.01` (feature-only bisection to effective df `0.01*n`), `fixed_norm_100` (fixed normalized penalty 100).")
    A("- Metrics: participant-macro common-reference NMSE and exact decomposition `NMSE = ZeroNMSE + energy_nmse + alignment_nmse`; contrasts cancel ZeroNMSE.")
    A("- Allocation manifests share participant subsets, temporal offsets and inner folds across representations/arms within a design; overlaps are embedded in a common full target/union coordinate basis.")
    A("")
    A("## 3. Estimand separation")
    A("")
    A("| Estimand | Definition | Diagnostic use |")
    A("|---|---|---|")
    A("| Fixed-design training-target uncertainty | Var over target draws conditional on feature design X and fixed/feature-only operator | Fixed-arm Gaussian quadratic/bilinear moments under fixed denominator |")
    A("| Between-design conditional-mean variance | Var_X(E[I|X]) | Must not be omitted from pooled variance comparisons; reported separately |")
    A("| Training-derived random-denominator estimand | Ratio of quadratic forms with V recomputed from each target draw's training pool | Requires full-pipeline surrogate refits; fixed-V formulas are not exact |")
    A("| Strict train-only inner-CV energy | Inner participant-held-out prediction-energy interaction using training features/targets only | Targets inner-CV energy, not outer evaluation-participant NMSE |")
    A("| Unlabeled-evaluation-geometry conditional interval | Fixed-arm conditional interval using observed evaluation features without evaluation outcomes | Conditional tool, not target-free deployment diagnostic |")
    A("| Adaptive Ridge selection-aware null | Distribution of interactions with inner-CV penalty reselected on every surrogate draw | Required for Arm A; plug-in selected-penalty fixed-operator moments are unqualified |")
    A("")
    A("## 4. Qualified classifications")
    A("")
    for k, v in dec["classifications"].items():
        if isinstance(v, dict):
            A(f"- **{k}:** methods not qualified = " + "; ".join(v.get("methods_not_qualified", [])))
        else:
            A(f"- **{k}:** `{v}`")
    A("")
    A("## 5. Reference implementation and deterministic fixtures")
    A("")
    A(f"- Reference implementation: `r12g_reference_diagnostic.py` (version `R12G-DIAGNOSTIC-CONTRACT-V1`); deterministic reference tests status: "
      f"`{None if ref is None else ref['status']}` ({None if ref is None else ref['n_checks']} checks, {None if ref is None else ref['n_failures']} failures).")
    A("- Deterministic synthetic fixtures for the dataset branch without modifying any dataset/R11G worktree: `R12G_DETERMINISTIC_FIXTURES.json` (R12F-compatible 9-train/13-eval geometry and B360-small 6-train/5-eval geometry; seeds + expected scalar values only, no raw arrays).")
    A("- Interface summary in `R12G_DIAGNOSTIC_CONTRACT_V1.json`. Fixed-V analytical diagnostics support fixed-denominator conditional analysis; full-pipeline parametric/phase surrogates support adaptive Ridge and random-denominator refits. Every surrogate draw recomputes V per the selected denominator rule and refits all readouts including inner CV.")
    A("")
    A("## 6. Prohibited claims and unsupported methods")
    A("")
    for x in dec["classifications"]["unsupported_methods_and_prohibited_claims"].get("prohibited_claims", []):
        A(f"- {x}")
    A("- Methods not qualified in R12G: " + "; ".join(dec["classifications"]["unsupported_methods_and_prohibited_claims"].get("methods_not_qualified", [])))
    A("")
    A("## 7. Change control")
    A("")
    A("Any change to readouts, arm definitions, denominator rules, surrogate algorithms, thresholds or criteria requires a new contract version and independent re-verification. Predeclared R12G thresholds govern qualification; post-outcome retuning is prohibited. **STOP after ICME-R12G.**")
    (HERE / "R12G_DIAGNOSTIC_CONTRACT_V1.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def make_report():
    dec = _load("R12G_SCIENTIFIC_DECISION.json")
    t1 = _load("R12G_TASK1_AUDIT.json")
    t2a = _load("R12G_T2A_SUMMARY.json")
    t2b = _load("R12G_T2B_SUMMARY.json")
    t2c = _load("R12G_T2C_SUMMARY.json")
    t3 = _load("R12G_T3_SUMMARY.json")
    led = _load("R12G_RESOURCE_LEDGER.json")
    ver = _load("R12G_INDEPENDENT_VERIFICATION_RECEIPT.json")
    if not dec:
        return
    L = []; A = L.append
    A("# ICME-R12G Final Report — Final Statistical Calibration and Covariance-Aware Diagnostic Qualification")
    A("")
    A("**Stage:** ICME-R12G. **Starting verified HEAD:** `9f5045be1da3481dc4f3bee420976c4720f21239` on `codex/t0-transfer` (PR #3). ")
    A("**Execution status:** complete; **STOP after ICME-R12G**. No R13 execution, manuscript, new mitigation search, participant data, R11G access/worktree, new checkpoints or dataset-branch modification.")
    A("")
    A("**Preservation:** all prior R12/R12F classifications and frozen artifacts are preserved: failed NEC control (`NOT_SUPPORTED`), failed i.i.d. retrospective proxy (`RETRO_DIAGNOSTIC_NOT_SUPPORTED`), `SURROGATE_NULL_MISCALIBRATED`, `SHARED_MANIFEST_SENSITIVE`, and exploratory retrospective Arm A-only exceedance. The original R12F surrogate decision is preserved and clarified, not rewritten.")
    A("")
    A("## 1. Task 1 — Independent statistical audit")
    A("")
    A("`R12G_TASK1_STATISTICAL_AUDIT.md` and `R12G_TASK1_AUDIT.json` audit R12F surrogates against 19 primary literature sources (conditional inference, parametric bootstrap, surrogate time series, quadratic forms, clustered observations) and reconstruct the variance-ratio criterion from the public R12F calibration CSV/JSON alone.")
    A("")
    if t1:
        A("| Component | E_X[Var(I|X)] | Var_X[E(I|X)] | Var(I_test) | between share | frozen ratio | pooled-mixture ratio | conditional/residual ratio | coverage / rejection |")
        A("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for c, lbl in (("energy_nmse", "energy"), ("alignment_nmse", "alignment"), ("nmse", "total NMSE")):
            d = t1["components"][c]
            A(f"| {lbl} | {d['E_X_Var_I_given_X_mean_surr_var']:.3e} | {d['Var_X_E_I_given_X_strata_mean_surr_mean']:.3e} | "
              f"{d['Var_I_test_pooled_ddof1']:.3e} | {fmt(d['fraction_between_design_cond_mean_var'],3)} | "
              f"{fmt(d['frozen_variance_ratio_mean_surr_var_over_var_test'],4)} | {fmt(d['sensitivity_pooled_mixture_over_test_var'],4)} | "
              f"{fmt(d['sensitivity_conditional_over_residual_test_var'],4)} | {fmt(d['coverage_95'],3)} / {fmt(d['rejection_005'],3)} |")
        A("")
    A("**Audit finding:** the frozen variance ratio compared `E_X[Var(I|X)]` (mean conditional surrogate variance) with pooled `Var(I_test)`, which includes large `Var_X[E(I|X)]` (91.1% of surrogate-mixture variance for energy, 75.5% for total, 0.5% for alignment). This is an estimand mismatch. However, residual test variance around design-specific surrogate means also exceeds mean conditional variance (conditional/residual ratio 0.670 energy, 0.830 total, 0.896 alignment), showing genuine residual surrogate variance under-dispersion as well. The R12F failure therefore reflects **both** criterion mismatch and residual under-dispersion; `SURROGATE_NULL_MISCALIBRATED` is preserved.")
    A("")
    A("The audit also documents exact distinction of fixed-V versus estimated/random common-reference denominators (ratio of quadratic forms; fixed-V formulas not exact under random V), train-only covariance terminology (primary AR1/tapered variants still use unlabeled evaluation feature geometry; strict CV variants target inner-CV energy and use no evaluation features/targets, but are not target-free), adaptive CV selection dependence, paired-manifest sharing, and behavioral limits of common-shape covariance estimators under non-AR dependence, participant heterogeneity, nonzero participant means and distribution shift.")
    A("")
    A("## 2. Task 2 — Fresh matched-estimand validation")
    A("")
    A("Pre-freeze protocol/config: `R12G_PROTOCOL.md`, `R12G_FROZEN_CONFIG.json`, `R12G_PROTOCOL_FREEZE_MANIFEST.json` (freeze commit `e8d3629`); deterministic derivation checks PASS 39/39 and Task 3 structural checks PASS 48/48. Prospective precision/runtime projection (`R12G_PRECISION_RUNTIME_PROJECTION.json`) selected D=150 nested designs ×H=4 =600 primary test draws with S=99 surrogate draws and projected ~10.2 core-hours total, within the 120 core-h cap.")
    A("")
    A("### 2.1 Task 2-A — fixed-arm analytical/trained-covariance calibration (600 design draws/DGP)")
    A("")
    if t2a:
        A(f"- Oracle fixed-arm fixed-V Gaussian moments: **{t2a['oracle_fixed_arm_valid']}** (`{'ORACLE_FIXED_ARM_VALID' if t2a['oracle_fixed_arm_valid'] else 'ORACLE_FIXED_ARM_NOT_VALID'}`), closure `{t2a['max_closure']:.2e}` across all 5 target DGPs and both fixed arms.")
        A("- Training covariance estimation labels: " + "; ".join(f"`{m}` = `{v['label']}`" for m, v in t2a["training_covariance_labels"].items()))
        A("- Strict train-only CV labels: " + "; ".join(f"`{m}` = `{v['label']}`" for m, v in t2a["strict_cv_labels"].items()))
        A(f"- Unlabeled-evaluation-geometry conditional validity: `{t2a['unlabeled_eval_geometry_conditional_valid']}`; fixed-V analytical intervals are not claimed valid for random training-derived denominators.")
        A("")
        A("Representative fixed-arm calibration (energy interaction, `fixed_df_0.01`, 600 reps):")
        A("")
        A("| DGP | oracle coverage / var ratio | AR1-train coverage / var ratio / bias | taper-train coverage / var ratio / bias | iid coverage / var ratio / bias |")
        A("|---|---:|---:|---:|---:|")
        rr = _csv("R12G_T2A_FIXED_ARM_METRICS.csv")
        for d in rc.T2_SCENARIOS:
            def cell(m):
                r = next((x for x in rr if x["dgp"] == d and x["arm"] == "fixed_df_0.01"
                          and x["component"] == "energy" and x["method"] == m), None)
                if not r:
                    return "n/a"
                return f"{fmt(r['coverage_95'],3)} / {fmt(r['median_var_ratio_vs_oracle'],3)} / {fmt(r['normalized_abs_bias'],3)}"
            o = next((x for x in rr if x["dgp"] == d and x["arm"] == "fixed_df_0.01"
                      and x["component"] == "energy" and x["method"] == "oracle_cov"), None)
            A(f"| {d} | {fmt(o['coverage_95'],3) if o else 'n/a'} / {fmt(o['median_var_ratio_vs_oracle'],3) if o else 'n/a'} | "
              + cell("ar1_cov_train") + " | " + cell("emp_taper_cov_train") + " | " + cell("iid_proxy") + " |")
        A("")
    A("### 2.2 Task 2-B — nested full-pipeline surrogate validation (150 designs × H=4 × S=99)")
    A("")
    if t2b:
        A("| Method | Label | Adaptive Arm A valid | Random V valid | Fixed V all pass | Failed cells (count) |")
        A("|---|---|---|---|---|---|")
        for m in ("parametric", "phase"):
            v = t2b["labels"][m]
            A(f"| {m} | `{v['label']}` | {v['adaptive_surrogate_valid']} | {v['random_denominator_valid']} | {v['fixed_v_mode_all_pass']} | {len(v['failure_cells'])} |")
        A("")
        A("Component/arm/DGP-level metrics and design-cluster bootstrap CIs are in `R12G_T2B_SURROGATE_METRICS.csv`; criteria require coverage [0.90,0.985], rejection@.05 [0.015,0.085], rejection@.10 [0.05,0.16], scaled mean bias ≤0.10, matched variance ratio [0.80,1.25] across all arms/components/DGPs and both V modes.")
        A("")
        ph = t2b["labels"].get("phase", {}); pa = t2b["labels"].get("parametric", {})
        A(f"Fixed arms only (`fixed_df_0.01`/`fixed_norm_100`) pass every frozen criterion across all DGPs and both V modes for phase surrogate: "
          f"**{ph.get('fixed_arms_only_all_pass')}**; for parametric surrogate: **{pa.get('fixed_arms_only_all_pass')}**. "
          f"Adaptive Arm A passes all frozen criteria: phase **{ph.get('adaptive_arm_all_pass')}**, parametric **{pa.get('adaptive_arm_all_pass')}**. "
          f"Failure-cell counts: phase {len(ph.get('failure_cells', []))} (all adaptive Arm A variance-ratio cells: slight under/over-dispersion depending DGP), parametric {len(pa.get('failure_cells', []))} (including fixed-arm failures under participant heterogeneity/distribution shift). "
          "Under the frozen full-qualification rule requiring all arms, all components, all DGPs and both fixed/random V modes, neither full-pipeline surrogate qualifies.")
        A("")
    A("### 2.3 Task 2-C — known-signal controls (60 designs × H=3 × S=79; SNR 0.25/1.0)")
    A("")
    if t2c:
        for m in ("parametric", "phase"):
            v = t2c["labels"][m]
            A(f"- **{m}:** `{v['label']}`; no-benefit control pass={v['no_benefit_control_pass']}, moderate-SNR power pass={v['moderate_snr_power_pass']}, direction accuracy pass={v['direction_accuracy_pass']}; moderate direction accuracies {', '.join(fmt(x,3) for x in v['direction_accuracies_moderate'])}; low-SNR descriptive power {', '.join(f'{k}={fmt(x,3)}' for k, x in v['low_snr_descriptive_power'].items())}.")
        A("")
        A("Both signal directions are genuine feature-aligned signals with opposite true conditional oracle shifts per design; the no-benefit control is zero signal. Moderate SNR=1.0 power fell short of the frozen ≥0.80 gate for at least one required arm/direction (parametric fixed_df0.01 positive-direction power ~0.72; phase lower), despite high direction accuracy, low no-benefit false positives and high adaptive-A low-SNR descriptive power; no post-outcome threshold adjustment was applied. Per-condition power/direction metrics are in `R12G_T2C_KNOWN_METRICS.csv`.")
        A("")
    A("## 3. Task 3 — Synthetic transferability to prospective designs")
    A("")
    A(f"Structural deterministic checks: **{t3['structural_checks_status']}** ({t3['structural_checks']['n_checks']} checks, {t3['structural_checks']['n_failures']} failures) verifying exact allocation sharing, 10 LOO nine-participant universes, offsets/folds, full-grid overlap embedding, block covariance construction/traces, participant-average weighting, inner-CV feasibility (3/6/9 participants), common-reference V, and direct dense readout parity across all four configs. Simulation D=80×H=2×S=49 for B270/B360-small/B180; metrics in `R12G_T3_METRICS.csv`.")
    A("")
    if t3:
        A("| Method | Config | Primary label | Name |")
        A("|---|---|---|---|")
        for m in ("parametric", "phase"):
            for cn in [c["name"] for c in rc.T3_CONFIGS]:
                A(f"| {m} | {cn} | `{t3['labels'][f'{m}|{cn}']['label']}` | {cn} |")
            agg = t3["labels"][f"{m}|aggregate"]
            A(f"| {m} | aggregate | `{agg['small_cohort_label']}` | B180 sensitivity reliable = {agg['b180_sensitivity_reliable']} |")
        A("")
        A("Small-cohort detail: B270 adaptive Arm A fails matched variance-ratio (0.48–0.64, under-dispersed) for both methods while fixed arms pass; B360-small fails energy coverage/variance for fixed arms and Arm A alignment/bias; B270-B180 primary passes but its cross contrast fails fixed-arm energy; B360-B180 adaptive Arm A over-disperses (variance ratio ~1.87–1.92). Thus neither surrogate is small-cohort reliable for B270/B360 primary under the frozen criteria; B180 sensitivity is not uniformly reliable.")
        A("")
    A("## 4. Task 4 — Final recommendation, contract and reference implementation")
    A("")
    A(f"**Final decision:** `{dec['final_decision']}`")
    A("")
    A("| Required classification | Result |")
    A("|---|---|")
    for k, v in dec["classifications"].items():
        if isinstance(v, dict):
            val = "methods not qualified: " + "; ".join(v.get("methods_not_qualified", []))
        else:
            val = f"`{v}`"
        A(f"| {k} | {val} |")
    A("")
    A("Versioned contract: `R12G_DIAGNOSTIC_CONTRACT_V1.md/.json` (`R12G-DIAGNOSTIC-CONTRACT-V1`). Reference implementation: `r12g_reference_diagnostic.py`; deterministic synthetic fixtures `R12G_DETERMINISTIC_FIXTURES.json` and parity tests `R12G_REFERENCE_TESTS.json` "
      f"({_load('R12G_REFERENCE_TESTS.json')['status'] if _load('R12G_REFERENCE_TESTS.json') else 'n/a'}). No dataset/R11G worktree was accessed or modified.")
    A("")
    A("### Unsupported methods and prohibited claims")
    for x in dec["classifications"]["unsupported_methods_and_prohibited_claims"].get("prohibited_claims", []):
        A(f"- {x}")
    A("")
    A("## 5. Verification, resources and STOP")
    A("")
    if led:
        A(f"- Conservative CPU: **{led['cpu_core_hours_conservative']:.3f} core-hours** (cap ≤120); max workers 8; GPU 0; incremental private storage **{led['private_storage_gb']:.3f} GB** (cap ≤12 GB); new participant data/checkpoints/R11G access/dataset-branch access 0.")
        A(f"- Resource caps pass: **{led['all_caps_pass']}**.")
    if ver:
        A(f"- Independent verification: **{ver['status']}** ({ver['n_checks']} checks, {ver['n_failures']} failures); receipt `R12G_INDEPENDENT_VERIFICATION_RECEIPT.json`.")
    else:
        A("- Independent verification receipt `R12G_INDEPENDENT_VERIFICATION_RECEIPT.json` is generated after this report.")
    A("- **STOP after ICME-R12G.** No R13 execution, manuscript drafting, new mitigation search, further data access or methodological search.")
    (HERE / "FINAL_R12G_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> int:
    make_contract()
    make_report()
    print("R12G contract/report written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
