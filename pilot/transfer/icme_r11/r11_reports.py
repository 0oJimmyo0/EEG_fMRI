#!/usr/bin/env python3
"""Generate FINAL_R11_REPORT.md from verified public R11 summaries/decision/receipt."""
from __future__ import annotations

import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
RHO = (0.005, 0.01, 0.02, 0.05, 0.10)
EVAL_OFF = (0, 10, 20, 30, 40, 50, 60)
TRAIN_OFF = (0, 15, 30, 45, 60)


def load(n):
    return json.loads((HERE / n).read_text())


def f(x, nd=4):
    if x is None:
        return "nan"
    return f"{float(x):.{nd}f}"


def ci(s, nd=4):
    c = s["ci95_t"]
    return f"[{c[0]:.{nd}f}, {c[1]:.{nd}f}]"


def main():
    t1 = load("R11_TASK1_AUDIT.json")
    swd = load("R11_SWEEP_ANALYSIS_SUMMARY.json")
    sw = swd["summary"]
    ctrl = load("R11_CONTROLS_ANALYSIS_SUMMARY.json")
    dec = load("R11_SCIENTIFIC_DECISION.json")
    ver = load("R11_INDEPENDENT_VERIFICATION_RECEIPT.json")
    res = load("R11_RESOURCE_LEDGER.json")
    lines = []
    A = lines.append
    A("# ICME-R11 Final Report — Allocation Validity and Readout Mechanism Audit")
    A("")
    A("**Stage:** ICME-R11 (retrospective exploratory audit). **Starting HEAD:** `2dc07b088c270f14a543bfa918c0cc53ed22fe08`. "
      "**Pre-diagnostic freeze commit:** `42ea1460a30ffb351b6bb4f637d91935c0e8a56f`.")
    A("**Dataset/scope:** frozen ds007216 v1.2.0 B360 caches/allocations and frozen R10 predictions (read-only); public NeuroBOLT B360 aggregates only; "
      "no new data/downloads/architectures/checkpoints/GPU/fMRI access; no ACM MM access.")
    A(f"**Independent verification:** `{ver['status']}` ({ver['n_passed']}/{ver['n_checks']} checks, {ver['n_failed']} failures).")
    A("")
    A("## 1. Frozen scientific classifications")
    A("")
    A("| Criterion | R11 classification |")
    A("|---|---|")
    for k, v in dec["classifications"].items():
        A(f"| {k} | **`{v}`** |")
    A("")
    A("## 2. Task 1 — semantic correction and cross-dataset reversal audit")
    A("")
    A("Corrected NMSE gain semantics (`NMSE` lower is better): `G_r = NMSE_r(N3) − NMSE_r(N9)`, so **G > 0 means N9 improves**; "
      "`I_r(ref) = G_r − G_ref`, so **I > 0 means representation r has greater N9/diversity gain than ref**; "
      "`J_G = G_pretrained − mean_seed G_random`, so **J_G > 0 means pretrained has greater N9/diversity gain than matched random**. "
      "R10 frozen artifacts remain byte-unchanged; the additive interpretation correction is in `R11_R10_INTERPRETATION_CORRECTION.md`.")
    A("")
    hist = t1["historical_NeuroBOLT_F1_vs_C1"]
    r10 = t1["R10_ds007216_F1_vs_C1"]
    A("| Dataset/readout | Arm A F1−C1 | Arm H F1−C1 | Arm C F1−C1 |")
    A("|---|---|---|---|")
    hv = [hist[a].get("I", hist[a].get("mean")) for a in ("A", "H", "C")]
    A(f"| Historical NeuroBOLT (public aggregate) | {f(hv[0], 6)} | {f(hv[1], 6)} | {f(hv[2], 6)} |")
    A(f"| R10 ds007216 | {f(r10['A']['mean'], 6)} | {f(r10['H']['mean'], 6)} | {f(r10['C']['mean'], 6)} |")
    A("")
    pair = t1["paired_A_minus_C"]["I_A_minus_I_C_F1_vs_C1"]
    A(f"Paired participant-level Arm A minus C F1-vs-C1 interaction difference (n=13): mean **{f(pair['mean'], 6)}**, "
      f"95% t CI **{ci(pair, 6)}**, p=`{pair['p_two_sided_t']:.6g}`, exact sign-flip p=`{pair['signflip_two_sided_p']:.6g}`, "
      f"positive **{pair['positive_count']}/13**.")
    A("Cross-dataset comparison is descriptive only: B360/N3–N9/common-reference/readout/draw contracts match, but cohorts, training design, "
      "ES residualization and target scale differ; no formal between-dataset test and no new NeuroBOLT access.")
    A("")
    A("## 3. Task 2 — fixed effective-df readout sweep")
    A("")
    A("All 5 rho values × 14 representations × 360 B360 allocations were run. Reported contrasts below are participant-level means (n=13); "
      "negative I_F1vsC1 means F1 has smaller N9/diversity gain than C1 under that readout.")
    A("")
    A("| rho | C1 G | F1 G | F1−C1 I (common-ref) [95% CI] | p (t) | F1−C1 I energy | F1−C1 I alignment | J F1 vs R1 | J F2 vs R2 |")
    A("|---|---|---|---|---|---|---|---|---|")
    for rho in RHO:
        rk = f"{rho:g}"
        b = sw["by_rho"][rk]
        i = b["G"]["F1"]["I_vs_C1"]
        A(f"| {rk} | {f(b['G']['C1']['common_reference_nmse']['mean'], 5)} | {f(b['G']['F1']['common_reference_nmse']['mean'], 5)} | "
          f"{f(i['common_reference_nmse']['mean'], 5)} {ci(i['common_reference_nmse'], 5)} | {i['common_reference_nmse']['p_two_sided_t']:.3g} | "
          f"{f(i['energy_nmse']['mean'], 5)} | {f(i['alignment_nmse']['mean'], 5)} | "
          f"{f(b['J']['F1']['common_reference_nmse']['mean'], 5)} | {f(b['J']['F2']['common_reference_nmse']['mean'], 5)} |")
    A("")
    A("Absolute NMSE (common reference), Arm A adaptive vs fixed rho=.01 (95% t CI):")
    A("")
    A("| Readout | C1 N3 | C1 N9 | F1 N3 | F1 N9 |")
    A("|---|---|---|---|---|")
    comps = ctrl["null_predictors_real_targets"]["comparisons"]
    for ro in ("ArmA_R10", "fixed_rho0.01"):
        vals = []
        for k in ("C1_N3", "C1_N9", "F1_N3", "F1_N9"):
            s = comps[ro][k]["condition"]
            vals.append(f"{f(s['mean'], 5)} {ci(s, 5)}")
        A(f"| {ro} | " + " | ".join(vals) + " |")
    A("")
    A(f"Null predictors (participant mean common-reference NMSE): zero `{f(sum(ctrl['null_predictors_real_targets']['zero_participant_NMSE'])/13, 5)}`, "
      f"training-mean `{f(sum(ctrl['null_predictors_real_targets']['train_mean_participant_NMSE'])/13, 5)}`.")
    dg = sw["diagnostics"]["0.01"]
    A(f"Fixed-df diagnostics at rho=.01: achieved df fraction ~{f(dg['C1']['achieved_df_fraction']['mean'], 5)} (C1), "
      f"target df fraction 0.01000; all target-df bisections converged; exact G/I decomposition closure max residual "
      f"`{sw['checks']['max_component_closure']:.3g}`.")
    A("")
    A("![Readout sweep](R11_FIG_readout_sweep.png)")
    A("")
    A("![Absolute NMSE](R11_FIG_absolute_nmse.png)")
    A("")
    A("## 4. Task 3 — decomposition and temporal/synthetic controls")
    A("")
    scan_max = max(float(v) for v in ctrl["decomposition_closure"]["scan_shard_closures"].values())
    A("Exact error decomposition `MSE(y,p) − MSE(y,0) = E[p²] − 2E[yp]` gives `delta_NMSE = energy_NMSE + alignment_NMSE`; "
      f"closure maxima: scan `{scan_max:.3g}`, controls `{ctrl['decomposition_closure']['controls_max_abs']:.3g}`, "
      f"sweep `{ctrl['decomposition_closure']['sweep_max_abs']:.3g}`.")
    A("")
    pn = dec["evidence"]["temporal_specificity"]["synthetic_null_primary"]
    A(f"Observed primary Arm A F1−C1 interaction: **{f(pn['observed_primary_ArmA_mean'] if 'observed_primary_ArmA_mean' in pn else ctrl['participant_specific_offsets']['observed_primary']['mean'], 6)}**. "
      f"Synthetic-null 10-draw means: mean {f(pn['null_mean'], 6)}, SD {f(pn['null_sd'], 6)}, 2.5–97.5 percentile [{f(pn['null_q025'], 6)}, {f(pn['null_q975'], 6)}]; "
      f"outside 95% interval = `{pn['outside_95_interval']}`; add-one empirical p=`{pn['empirical_add_one_p']:.4f}` "
      f"(resolution floor {pn['add_one_resolution_floor']:.4f}); raw tail frequency p=`{pn['raw_tail_frequency_p']:.4f}`.")
    A("")
    A("| Control | Condition/statistic | Primary F1−C1 mean [95% CI] |")
    A("|---|---|---|")
    for k in EVAL_OFF:
        s = ctrl["eval_shift"]["summary"][str(k)]["A"]["F1"]["I_vs_C1"]["common_reference_nmse"]
        A(f"| Eval-only shift Arm A | K={k} | {f(s['mean'], 5)} {ci(s, 5)} |")
    for k in TRAIN_OFF:
        s = ctrl["train_eval_refit"]["summary"][str(k)]["A"]["F1"]["I_vs_C1"]["common_reference_nmse"]
        A(f"| Train+eval refit Arm A | K={k} | {f(s['mean'], 5)} {ci(s, 5)} |")
    for k, v in ctrl["participant_specific_offsets"]["primary_null"].items():
        if k == "draw_primary_means":
            A(f"| Participant-specific offsets | 5 draw means | {', '.join(f(x,5) for x in v)} |")
    A("")
    A(f"Control attenuation/no-reproduction: `{dec['evidence']['temporal_specificity']['operationalization']}`")
    A("")
    A("Synthetic-null surrogate preservation (10 draws × 23 participants): "
      f"max mean abs change `{ctrl['synthetic_null']['surrogate_preservation']['max_mean_abs_change']:.3g}`, "
      f"max covariance relative Frobenius `{ctrl['synthetic_null']['surrogate_preservation']['max_covariance_relative_frobenius']:.3g}`, "
      f"max circular autocorr abs change `{ctrl['synthetic_null']['surrogate_preservation']['max_circular_autocorr_abs_change']:.3g}`, "
      f"disclosed max linear-edge autocorr change `{ctrl['synthetic_null']['surrogate_preservation']['max_linear_sample_autocorr_abs_change']:.3g}`.")
    A("")
    A("Known-signal positive controls (frozen engine uses signal RMS = 2× noise RMS; see `R11_TECHNICAL_NOTES.md`):")
    A("")
    for fam in ("C1_planted", "F1_planted"):
        chk = ctrl["known_signal"]["checks"][fam]
        A(f"- {fam}: target readout `{chk['target_representation']}`; mean NMSE<1 in {chk['n_target_cells_mean_nmse_lt_1']}/{chk['n_target_cells']} target cells; "
          f"mean r>0 in {chk['n_target_cells_mean_pearson_r_positive']}/{chk['n_target_cells']} target cells; "
          f"all reporting cells: NMSE<1 {chk['n_cells_mean_nmse_lt_1']}/{chk['n_cells_all_reporting_reps']}, r>0 {chk['n_cells_mean_pearson_r_positive']}/{chk['n_cells_all_reporting_reps']}.")
    A("")
    A("Readout-difference decomposition (F1 vs C1, Arm A and fixed rho=.01):")
    A("")
    A("| Definition | common-ref mean [CI] | energy mean [CI] | alignment mean [CI] |")
    A("|---|---|---|---|")
    rd = ctrl["readout_difference_A_minus_C"]["F1"]
    for key, lab in (("I_A", "Arm A I"), ("I_C_rho0.01", "fixed rho=.01 I"), ("A_minus_C", "Arm A minus C")):
        s = rd[key]
        en = rd["decomp_energy_nmse"][key if key != "I_C_rho0.01" else "I_C"]
        al = rd["decomp_alignment_nmse"][key if key != "I_C_rho0.01" else "I_C"]
        A(f"| {lab} | {f(s['mean'], 5)} {ci(s, 5)} | {f(en['mean'], 5)} {ci(en, 5)} | {f(al['mean'], 5)} {ci(al, 5)} |")
    A("")
    A("![Temporal controls](R11_FIG_temporal_controls.png)")
    A("")
    A("![Decomposition](R11_FIG_decomposition.png)")
    A("")
    A("## 5. Task 4 — independent verification and resources")
    A("")
    A(f"Independent verifier status **{ver['status']}** ({ver['n_passed']}/{ver['n_checks']} checks); "
      f"readout replay {ver['readout_replay']['n_cases']} cases max metric diff `{ver['readout_replay']['max_metric_abs_diff']:.3g}`, "
      f"max prediction diff `{ver['readout_replay']['max_prediction_abs_diff']:.3g}`; "
      f"control replay {ver['control_replay']['n_cases']} cases max metric diff `{ver['control_replay']['max_metric_abs_diff']:.3g}`. "
      "Frozen R11 hashes and R10 frozen files unchanged; public-safety/path/ID scan passed.")
    A("")
    A(f"Resources: private R11 storage `{res['private_storage_gb']:.3f} GB` (<15 GB); conservative CPU core-hours `{res['cpu_core_hours_conservative']:.3f}` (<100); "
      f"max recorded single-process RSS `{res['max_recorded_rss_gb']:.2f} GB` (<48); max workers `{res['max_concurrent_cpu_workers']}` (≤8); GPU hours `{res['gpu_hours']}`; new payload 0 B; no downloads.")
    A("")
    A("## 6. Scientific decision, caveats and stop")
    A("")
    ev = dec["evidence"]
    A(f"- Readout dependence: paired A−C = {f(ev['readout_dependent_reversal']['paired_A_minus_C_F1_vs_C1']['mean'], 6)} "
      f"(95% CI {ci(ev['readout_dependent_reversal']['paired_A_minus_C_F1_vs_C1'], 6)}); rho sweep preserves the negative fixed-df Arm C contrast "
      f"(all rho means negative; rho=.01 matches R10 Arm C max abs `{ev['readout_dependent_reversal']['R11_rho0.01_matches_R10_ArmC_max_abs']:.3g}`).")
    A("- Absolute predictive validity: all eight Arm A/fixed-rho=.01 × C1/F1 × N3/N9 cells have point NMSE<1 (~0.975–0.980), "
      "but every 95% CI upper bound exceeds 1 and paired differences versus both zero and training-mean null predictors are positive "
      "(models worse than null; several CIs exclude zero in the unfavorable direction). Full cells are in `R11_SCIENTIFIC_DECISION.json`.")
    A(f"- Temporal specificity: synthetic-null outside-95={pn['outside_95_interval']}, literal add-one p={pn['empirical_add_one_p']:.4f} "
      f"(10-draw floor {pn['add_one_resolution_floor']:.4f}), raw tail p={pn['raw_tail_frequency_p']:.4f}; however eval-only cyclic shifts "
      "preserve/strengthen the same positive significant Arm A F1−C1 association at every offset K=10..60 (means 0.00419–0.00545; all CIs exclude 0), "
      "train+eval refit shifts are mixed, and participant-specific offset draws are near zero. The predeclared temporal-specificity criterion is "
      "therefore `ESTIMATION_VARIANCE_OR_NONSPECIFIC`; the observed association is not cleanly temporal-input specific.")
    A("- Readout-difference decomposition: Arm A interaction is energy-dominated (+0.00463, CI excludes 0) with near-zero alignment "
      "(−0.00015, CI includes 0); Arm A−C difference energy component is +0.01034 (CI [0.00733,0.01335]) and alignment component is −0.00193 "
      "(CI includes 0). Literal alignment/estimation classification is `ESTIMATION_VARIANCE_DOMINATED_OR_INCONCLUSIVE`.")
    f1d = ev["pretraining_attribution_corrected"]["primary_ArmA_common_reference_nmse"]
    A(f"- Pretraining attribution (corrected J_G semantics, primary Arm A): F1 vs R1 J_G = {f(f1d['F1_vs_R1']['inference']['mean'], 6)} "
      f"(95% CI {ci(f1d['F1_vs_R1']['inference'], 6)}, Holm p={f1d['F1_vs_R1']['holm_p_two_sided_family2']:.4g}, label `{f1d['F1_vs_R1']['label']}`); "
      f"F2 vs R2 J_G = {f(f1d['F2_vs_R2']['inference']['mean'], 6)} (95% CI {ci(f1d['F2_vs_R2']['inference'], 6)}, "
      f"Holm p={f1d['F2_vs_R2']['holm_p_two_sided_family2']:.4g}, label `{f1d['F2_vs_R2']['label']}`); overall `{dec['classifications']['pretraining_attribution_corrected']}`.")
    A("- Protocol/config caveats: known-signal control executed frozen engine/config 2× signal RMS scaling (protocol prose said equal RMS); "
      "Task 1 used standalone default-dtype bootstrap (main analyses int16); both are disclosed in `R11_TECHNICAL_NOTES.md` and do not change labels.")
    A("- Disclosed limitations: retrospective/exploratory conditional on frozen R10 caches/allocations; 10-draw synthetic-null add-one resolution floor; "
      "protocol-config known-signal scaling wording discrepancy (2× executed); no new data/participant access; no R12/manuscript drafting.")
    A("")
    A("**Final ICME-R11 viability label:** `" + dec["classifications"]["ICME_viability"] + "`.")
    A("")
    A("**STOP after ICME-R11.** No R12, manuscript drafting or outcome-driven optimization is authorized by this stage.")
    (HERE / "FINAL_R11_REPORT.md").write_text("\n".join(lines) + "\n")
    print("wrote FINAL_R11_REPORT.md", len(lines), "lines")


if __name__ == "__main__":
    main()
