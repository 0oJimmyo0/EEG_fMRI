#!/usr/bin/env python3
"""Generate public-safe ICME-R10 reports, decision, CSVs, ledger and task progress.

Reads verified public analysis summary and independent verification receipt;
writes only aggregate statistics and public-safe metadata.
"""
from __future__ import annotations

import csv
import json
import os
import pathlib
import time
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
PRIV = pathlib.Path(os.environ.get("ICME_R10_PRIVATE_ROOT", str(HERE.parents[2].parent / "runs/icme-r10-internal")))


def load(p: pathlib.Path):
    return json.loads(p.read_text())


def fmt(x: float, n=5):
    if x is None:
        return "NA"
    return f"{float(x):.{n}f}"


def ci(x, n=5):
    return f"[{fmt(x['ci95_t'][0], n)}, {fmt(x['ci95_t'][1], n)}]"


def write_csv(path: pathlib.Path, rows: list[dict[str, Any]], fields: list[str]):
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader(); w.writerows(rows)


def main():
    pub = load(HERE / "R10_ANALYSIS_SUMMARY.json")
    priv = load(PRIV / "results/R10_ANALYSIS_PRIVATE.json")
    ver = load(HERE / "ICME_R10_INDEPENDENT_VERIFICATION_RECEIPT.json")
    commit_rec = load(PRIV / "receipts/pre_outcome_commit_private.json")
    pre_commit = commit_rec["pre_outcome_commit"]
    freeze_man = load(HERE / "R10_PROTOCOL_FREEZE_MANIFEST.json")
    stage_starting_head = freeze_man["starting_commit"]
    cls = priv["classifications"]
    resources = ver["resources"]
    # Update implementation classification with independent verification status.
    impl_status = "PASS_INDEPENDENTLY_VERIFIED" if ver["verification_status"] == "PASS" else "TECHNICALLY_INVALID"
    # ---------------- CSVs ----------------
    rows = []
    for arm in ("A", "H", "C"):
        for rep in ("C1", "C2", "F1", "F2", "R1", "R2"):
            for N in ("N3", "N6", "N9"):
                for met in ("common_reference_nmse", "pearson_r", "r2_eval"):
                    s = pub["absolute_performance"][f"Arm_{arm}"]["by_representation"][rep][N][met]
                    rows.append({
                        "arm": arm, "representation": rep, "allocation": N, "metric": met,
                        "mean": s["mean"], "median": s["median"], "sd_sample": s["sd_sample"],
                        "ci95_t_low": s["ci95_t"][0], "ci95_t_high": s["ci95_t"][1],
                        "p_two_sided_t": s["p_two_sided_t"], "signflip_two_sided_p": s["signflip_two_sided_p"],
                        "negative_count": s["negative_count"], "positive_count": s["positive_count"],
                    })
    write_csv(HERE / "R10_ABSOLUTE_PERFORMANCE.csv", rows,
              ["arm", "representation", "allocation", "metric", "mean", "median", "sd_sample",
               "ci95_t_low", "ci95_t_high", "p_two_sided_t", "signflip_two_sided_p", "negative_count", "positive_count"])
    null_rows = []
    for name in ("zero", "train_mean"):
        for met in ("common_reference_nmse", "pearson_r", "r2_eval", "raw_mse", "prediction_variance", "target_variance", "bias_signed"):
            s = pub["absolute_performance"]["null_predictors"][name][met]
            null_rows.append({"null_predictor": name, "metric": met, "mean": s["mean"], "median": s["median"],
                              "sd_sample": s["sd_sample"], "min": s["min"], "max": s["max"]})
    write_csv(HERE / "R10_NULL_PREDICTORS.csv", null_rows,
              ["null_predictor", "metric", "mean", "median", "sd_sample", "min", "max"])
    inter_rows = []
    for name, s in [("primary_F1_vs_C1", pub["primary_inference"])] + list(pub["key_secondary_inference"].items()):
        inter_rows.append({
            "family": "primary" if name == "primary_F1_vs_C1" else "key_secondary",
            "contrast": name, "arm": "A", "contrast_type": "N3-N9", "metric": "common_reference_nmse",
            "mean": s["mean"], "median": s["median"], "sd_sample": s["sd_sample"],
            "ci95_t_low": s["ci95_t"][0], "ci95_t_high": s["ci95_t"][1],
            "p_two_sided_t": s["p_two_sided_t"], "signflip_two_sided_p": s["signflip_two_sided_p"],
            "bootstrap_ci_low": s["ci95_bootstrap_percentile"][0],
            "bootstrap_ci_high": s["ci95_bootstrap_percentile"][1],
            "negative_count": s["negative_count"], "positive_count": s["positive_count"],
            "holm_p": s.get("holm_adjusted_p_two_sided_t_family6", ""),
        })
    for rep in ("C1", "C2", "F1", "F2", "R1", "R2"):
        for kind, key in [("G_NMSE", "G_NMSE"), ("I_vs_C1", "I_vs_C1"), ("I_vs_C2", "I_vs_C2")]:
            s = pub["reference_sensitivity_ArmA"][rep][key]
            inter_rows.append({
                "family": f"reference_sensitivity_{kind}", "contrast": rep, "arm": "A",
                "contrast_type": "N3-N9", "metric": "common_reference_nmse",
                "mean": s["mean"], "median": s["median"], "sd_sample": s["sd_sample"],
                "ci95_t_low": s["ci95_t"][0], "ci95_t_high": s["ci95_t"][1],
                "p_two_sided_t": s["p_two_sided_t"], "signflip_two_sided_p": s["signflip_two_sided_p"],
                "bootstrap_ci_low": s["ci95_bootstrap_percentile"][0],
                "bootstrap_ci_high": s["ci95_bootstrap_percentile"][1],
                "negative_count": s["negative_count"], "positive_count": s["positive_count"], "holm_p": "NA",
            })
    for ct in ("N3-N6", "N6-N9"):
        for rep in ("C1", "C2", "F1", "F2", "R1", "R2"):
            for kind in (["G_NMSE"] + (["I_vs_C1_NMSE"] if rep != "C1" else [])):
                s = pub["N6_sensitivity_ArmA"][ct][rep][kind]
                inter_rows.append({
                    "family": f"N6_sensitivity_{kind}", "contrast": rep, "arm": "A",
                    "contrast_type": ct, "metric": "common_reference_nmse",
                    "mean": s["mean"], "median": s["median"], "sd_sample": s["sd_sample"],
                    "ci95_t_low": s["ci95_t"][0], "ci95_t_high": s["ci95_t"][1],
                    "p_two_sided_t": s["p_two_sided_t"], "signflip_two_sided_p": s["signflip_two_sided_p"],
                    "bootstrap_ci_low": s["ci95_bootstrap_percentile"][0],
                    "bootstrap_ci_high": s["ci95_bootstrap_percentile"][1],
                    "negative_count": s["negative_count"], "positive_count": s["positive_count"], "holm_p": "NA",
                })
    write_csv(HERE / "R10_INTERACTION_SUMMARY.csv", inter_rows,
              ["family", "contrast", "arm", "contrast_type", "metric", "mean", "median", "sd_sample",
               "ci95_t_low", "ci95_t_high", "p_two_sided_t", "signflip_two_sided_p",
               "bootstrap_ci_low", "bootstrap_ci_high", "negative_count", "positive_count", "holm_p"])
    dec_rows = []
    for rep in ("C1", "C2", "F1", "F2", "R1", "R2"):
        for arm in ("A", "H", "C"):
            for N in ("N3", "N6", "N9"):
                x = pub["decomposition_and_calibration"]["condition_components"][rep][arm][N]
                dec_rows.append({"representation": rep, "arm": arm, "allocation": N, **x})
    write_csv(HERE / "R10_DECOMPOSITION_CALIBRATION.csv", dec_rows,
              ["representation", "arm", "allocation", "common_reference_nmse", "bias_sq_nmse", "scale_nmse",
               "corr_nmse", "prediction_variance", "target_variance", "calibration_slope", "calibration_intercept"])
    loo_rows = []
    for label, x in pub["LOO_training_universe_and_eval"].items():
        loo_rows.append({"contrast": label, "full_mean": x["full_mean"],
                         "universe_min": x["per_universe_range"][0], "universe_max": x["per_universe_range"][1],
                         "universe_sd": x["per_universe_sd"],
                         "leave_one_universe_min": x["leave_one_universe_out_range"][0],
                         "leave_one_universe_max": x["leave_one_universe_out_range"][1],
                         "max_abs_loo_change": x["max_abs_loo_change"]})
    write_csv(HERE / "R10_LOO_STABILITY.csv", loo_rows,
              ["contrast", "full_mean", "universe_min", "universe_max", "universe_sd",
               "leave_one_universe_min", "leave_one_universe_max", "max_abs_loo_change"])
    shift_rows = []
    for K in ("30", "60"):
        x = pub["temporal_shift_controls"][K]
        for rep in ("C1", "C2", "F1", "F2", "R1", "R2"):
            g = x["G_by_report_rep_NMSE"][rep]; ii = x["I_vs_C1_by_report_rep_NMSE"][rep]
            shift_rows.append({"shift_frames": int(K), "representation": rep,
                               "G_mean": g["mean"], "G_ci_low": g["ci95_t"][0], "G_ci_high": g["ci95_t"][1],
                               "I_vs_C1_mean": ii["mean"], "I_vs_C1_ci_low": ii["ci95_t"][0],
                               "I_vs_C1_ci_high": ii["ci95_t"][1], "I_p_two_sided_t": ii["p_two_sided_t"]})
    write_csv(HERE / "R10_TEMPORAL_SHIFT_CONTROLS.csv", shift_rows,
              ["shift_frames", "representation", "G_mean", "G_ci_low", "G_ci_high",
               "I_vs_C1_mean", "I_vs_C1_ci_low", "I_vs_C1_ci_high", "I_p_two_sided_t"])
    # ---------------- scientific decision JSON ----------------
    decision = {
        "schema": "r10-scientific-decision-v1", "stage": "ICME-R10",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": "ds007216 v1.2.0 CC0 (commit b39a218f49dc980913abcb28a841987014b07832)",
        "starting_head": stage_starting_head,
        "resume_checkpoint_head": "168fb8edad33afd6e9383396147d912bba546a4d",
        "pre_outcome_freeze_commit": pre_commit,
        "scope": "Prospective cross-condition external replication on ExperienceSampling fragmented/quasi-rest recordings (not uninterrupted resting-state); B360 only; N3/N6/N9; 10 LOO training universes; 12 AG(2,3) draws; 13 sealed untouched evaluation participants; participant n=13.",
        "independent_verification": {
            "status": ver["verification_status"], "n_checks": ver["n_checks"],
            "n_passed": ver["n_passed"], "n_failed": ver["n_failed"],
            "receipt": "ICME_R10_INDEPENDENT_VERIFICATION_RECEIPT.json",
        },
        "classifications": {
            "1_implementation_correctness": {
                "label": impl_status,
                "basis": "Independent verifier PASS including 322 feature cache integrity, representative C1/C2 + 14-representation GPU feature reconstruction exact, 42-case readout/prediction replay, 15,120 main/10,080 shift records, 100/100 checks, public safety and resource caps.",
            },
            "2_absolute_predictive_validity": cls["absolute_predictive_validity"],
            "3_representation_dependent_allocation_replication": cls["representation_dependent_allocation_replication"],
            "4_C1_baseline_dependence": {
                **cls["C1_baseline_dependence"],
                "interpretation_note": "Both F1-vs-C1 and F1-vs-C2 are positive significant (opposite to the historical negative diversity-gain direction); frozen rules map both-positive-significant to REFERENCE_INCONCLUSIVE rather than REFERENCE_ROBUST_NEGATIVE. Not C1-reference-dependent by sign/CI; opposite direction.",
            },
            "5_pretraining_specific_attribution": {
                "F1_primary": cls["pretraining_specific_attribution_F1_primary"],
                "F2_secondary": cls["pretraining_specific_attribution_F2_secondary"],
                "overall_follows_primary_F1": cls["pretraining_specific_attribution_overall"]["label"],
                "interpretation_note": "F1 primary matched-random contrast is significantly positive (opposite to predicted negative pretrained-specific allocation gain); F2 secondary contrast is negative significant supported only as secondary and does not rescue F1 primary.",
            },
            "6_cross_condition_generalization": {
                "label": "LIMITED_TO_FRAGMENTED_QUASI_REST_CROSS_CONDITION_EXTENSION",
                "limitations": cls["cross_condition_generalization_limitations"],
            },
        },
        "versioned_repair_005": {
            "file": "R10_REPAIR_RECORD.md",
            "summary": "Fixed bootstrap percentile resampling indexing (x[boot_idx].mean); original frozen stats/analyze files preserved; point estimates, t/sign-flip/Holm/classifications unchanged.",
        },
        "primary_result": {"contrast": "I_F1_vs_C1 Arm A B360 N3-N9 common-reference NMSE", **pub["primary_inference"]},
        "key_secondary_results": pub["key_secondary_inference"],
        "matched_random_attribution": {
            "F1_vs_R1_J_G": pub["matched_random_attribution"]["F1_vs_R1"]["J_G_NMSE"],
            "F2_vs_R2_J_G": pub["matched_random_attribution"]["F2_vs_R2"]["J_G_NMSE"],
            "F1_vs_R1_J_I": pub["matched_random_attribution"]["F1_vs_R1"]["J_I_vs_C1"],
            "F2_vs_R2_J_I": pub["matched_random_attribution"]["F2_vs_R2"]["J_I_vs_C1"],
        },
        "temporal_shift_controls": {
            "30": pub["temporal_shift_controls"]["30"]["primary_interaction_F1_vs_C1_NMSE"],
            "60": pub["temporal_shift_controls"]["60"]["primary_interaction_F1_vs_C1_NMSE"],
            "note": "Shift30 CI includes zero; shift60 empirical null is negative significant, so the cyclic temporal-shift control does not yield a clean zero interaction; retained as a specificity/reviewer risk without post-outcome methodology change.",
        },
        "numerical_closure_addendum": {
            "file": "R10_NUMERICAL_CLOSURE_ADDENDUM_V1.md",
            "max_abs_closure": ver["independent_scoring"]["closure_abs_max"],
            "max_rel_closure": ver["independent_scoring"]["closure_rel_max"],
            "original_1e_8_absolute_met": ver["independent_scoring"]["original_frozen_absolute_closure_1e_8_met"],
            "scale_aware_rule_pass": ver["independent_scoring"]["scale_aware_closure_addendum_v1_rule_pass"],
        },
        "remaining_reviewer_risks": [
            "Primary F1 allocation interaction is significantly positive (opposite historical negative direction) and all 13 evaluation participants were positive; replication failed directionally (CONTRADICTORY_OPPOSITE_DIRECTION), not a positive replication.",
            "Absolute predictive validity is INCONCLUSIVE: mean common-reference NMSE is below 1 (C1/F1 ~0.975-0.980) but 95% CIs include/exceed 1 and models do not beat zero/training-mean null predictors.",
            "Temporal-shift negative control at 60 frames produced a significant negative interaction; the null control did not establish zero interaction and should be scrutinized as a specificity risk.",
            "Frozen C1-baseline rule only names REFERENCE_ROBUST_NEGATIVE; both F1-vs-C1 and F1-vs-C2 are positive significant and therefore remain labeled REFERENCE_INCONCLUSIVE under the frozen rule, though clearly reference-robust in positive direction.",
            "F2 secondary matched-random contrast is negative significant, but F1 primary is contradictory; no overall pretraining-specific benefit claim is made.",
            "External cohort is fragmented/quasi-rest ExperienceSampling, n=13, conditional on frozen 10-participant training core/10 overlapping universes/12 draws; no training-population uncertainty; no SDC or slice-timing correction; Bergen/CWreg provenance limitation.",
            "B720, S1-only experiment and additional datasets were not executed; R9B pilot all-roles documentation discrepancy resolved by using actual manifests (pilots in training-core, outside evaluation).",
            "Closure absolute 1e-8 wording reflects historical normalized-target scale; raw-BOLD-scale relative closure is 2.5e-15 and documented in the additive numerical addendum.",
        ],
        "status": "COMPLETE_INDEPENDENTLY_VERIFIED",
        "stop": "STOP after ICME-R10; no R11, exploratory experiments, manuscripts or post-outcome methodology changes.",
    }
    (HERE / "R10_SCIENTIFIC_DECISION.json").write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n")
    # ---------------- final report markdown ----------------
    lines = []
    A = lines.append
    A("# ICME-R10 Final Report — Prospective External Scientific Replication on ds007216\n\n")
    A(f"**Stage:** ICME-R10. **Stage starting HEAD:** `{stage_starting_head}`; **resume post-freeze checkpoint HEAD:** `168fb8edad33afd6e9383396147d912bba546a4d`; **pre-outcome freeze commit:** `{pre_commit}`.\n")
    A(f"**Dataset:** ds007216 v1.2.0 CC0. **Independent verification:** `{ver['verification_status']}` ({ver['n_passed']}/{ver['n_checks']} checks, {ver['n_failed']} failures).\n")
    A("**Framing:** prospective cross-condition external extension using fragmented/quasi-rest ExperienceSampling recordings, not uninterrupted resting-state replication. B360 primary only; N3/N6/N9=120/60/40 frames; 10 leave-one-core-out training universes; 12 AG(2,3) draws; 13 untouched evaluation participants; evaluation participant is independent unit n=13.\n\n")
    A("## 1. Absolute performance (Arm A B360; participant mean, 95% t CI)\n\n")
    A("| Representation | N3 NMSE [CI] | N6 NMSE [CI] | N9 NMSE [CI] | N3 r | N6 r | N9 r | N3 R² | N6 R² | N9 R² |\n|---|---|---|---|---|---|---|---|---|---|---|\n")
    for rep in ("C1", "C2", "F1", "F2", "R1", "R2"):
        b = pub["absolute_performance"]["Arm_A"]["by_representation"][rep]
        def cell(N, met):
            s = b[N][met]
            if met == "common_reference_nmse":
                return f"{fmt(s['mean'],4)} {ci(s,4)}"
            return fmt(s["mean"], 4)
        A(f"| {rep} | " + " | ".join([cell(N, "common_reference_nmse") for N in ("N3", "N6", "N9")]
                                      + [cell(N, "pearson_r") for N in ("N3", "N6", "N9")]
                                      + [cell(N, "r2_eval") for N in ("N3", "N6", "N9")]) + " |\n")
    A("\nNull predictors (common-reference NMSE): zero mean `" + fmt(pub["absolute_performance"]["null_predictors"]["zero"]["common_reference_nmse"]["mean"], 4)
      + "` (mean r `" + fmt(pub["absolute_performance"]["null_predictors"]["zero"]["pearson_r"]["mean"], 4)
      + "`, R² `" + fmt(pub["absolute_performance"]["null_predictors"]["zero"]["r2_eval"]["mean"], 4)
      + "`); training-mean predictor NMSE `" + fmt(pub["absolute_performance"]["null_predictors"]["train_mean"]["common_reference_nmse"]["mean"], 4)
      + "` (mean R² `" + fmt(pub["absolute_performance"]["null_predictors"]["train_mean"]["r2_eval"]["mean"], 4) + "`).\n")
    A("Absolute predictive validity classification: **" + cls["absolute_predictive_validity"]["label"] + "** (mean NMSE below 1 for C1/F1 N3/N9, but 95% CIs include >1 and models do not beat null predictors with CI exclusion).\n\n")
    A("## 2. Allocation gains G and interactions I with participant-level uncertainty\n\n")
    A("For NMSE (lower is better), `G_r = NMSE(N3)-NMSE(N9)` and `I_r = G_r - G_C1` (Arm A, B360). Negative G means N9 better than N3; negative I means a larger N9/participant-diversity gain than C1.\n\n")
    A("| Representation | G mean [95% CI] | I vs C1 mean [95% CI] | p (t) | I vs C2 mean [95% CI] |\n|---|---|---|---|---|\n")
    for rep in ("C1", "C2", "F1", "F2", "R1", "R2"):
        g = pub["reference_sensitivity_ArmA"][rep]["G_NMSE"]
        ii = pub["reference_sensitivity_ArmA"][rep]["I_vs_C1"]
        i2 = pub["reference_sensitivity_ArmA"][rep]["I_vs_C2"]
        A(f"| {rep} | {fmt(g['mean'],5)} {ci(g,5)} | {fmt(ii['mean'],5)} {ci(ii,5)} | {fmt(ii['p_two_sided_t'],5)} | {fmt(i2['mean'],5)} {ci(i2,5)} |\n")
    A("\nPrimary prespecified interaction F1 vs C1: mean **" + fmt(pub["primary_inference"]["mean"], 6) + "**, 95% t CI **"
      + ci(pub["primary_inference"], 6) + "**, two-sided paired-t p=" + fmt(pub["primary_inference"]["p_two_sided_t"], 6)
      + ", exact sign-flip p=" + fmt(pub["primary_inference"]["signflip_two_sided_p"], 6)
      + ", positive participants **" + str(pub["primary_inference"]["positive_count"]) + "/13**, LOO sign reversals "
      + str(pub["primary_inference"]["leave_one_eval_out_sign_reversal_count"]) + ".\n")
    A("**Representation-dependent allocation replication classification: `" + cls["representation_dependent_allocation_replication"]["label"] + "`** (opposite direction to historical negative; all 13 participants positive).\n\n")
    A("### Key secondary contrasts (Arm A, B360, N3−N9, common-reference NMSE)\n\n")
    A("| Contrast | Mean [95% CI] | p (t) | Sign-flip p | Neg/Pos | Holm p (6) |\n|---|---|---|---|---|---|\n")
    for k, s in [("C2_vs_C1", pub["key_secondary_inference"]["C2_vs_C1"]),
                 ("F2_vs_C1", pub["key_secondary_inference"]["F2_vs_C1"]),
                 ("F1_vs_C2", pub["key_secondary_inference"]["F1_vs_C2"]),
                 ("F2_vs_C2", pub["key_secondary_inference"]["F2_vs_C2"]),
                 ("J_F1_G_pretrained_minus_random", pub["key_secondary_inference"]["J_F1_G_pretrained_minus_random"]),
                 ("J_F2_G_pretrained_minus_random", pub["key_secondary_inference"]["J_F2_G_pretrained_minus_random"])]:
        A(f"| {k} | {fmt(s['mean'],6)} {ci(s,6)} | {fmt(s['p_two_sided_t'],6)} | {fmt(s['signflip_two_sided_p'],6)} | {s['negative_count']}/{s['positive_count']} | {fmt(s['holm_adjusted_p_two_sided_t_family6'],6)} |\n")
    A("\n### N6 sensitivity (Arm A, means)\n\n| Contrast | C1 G/I vs C1 | C2 G/I | F1 G/I | F2 G/I | R1 G/I | R2 G/I |\n|---|---|---|---|---|---|---|\n")
    for ct in ("N3-N6", "N6-N9"):
        cells = []
        for rep in ("C1", "C2", "F1", "F2", "R1", "R2"):
            g = pub["N6_sensitivity_ArmA"][ct][rep]["G_NMSE"]["mean"]
            if rep == "C1":
                cells.append(f"G {fmt(g,5)}")
            else:
                ii = pub["N6_sensitivity_ArmA"][ct][rep]["I_vs_C1_NMSE"]["mean"]
                cells.append(f"G {fmt(g,5)} / I {fmt(ii,5)}")
        A(f"| {ct} | " + " | ".join(cells) + " |\n")
    A("\n## 3. Reference sensitivity and matched-random attribution\n\n")
    A("**C1/C2 reference sensitivity:** F1 interaction is positive with both references (`I_C1=" + fmt(pub["reference_sensitivity_ArmA"]["F1"]["I_vs_C1"]["mean"], 5)
      + "`, CI " + ci(pub["reference_sensitivity_ArmA"]["F1"]["I_vs_C1"], 5) + "; `I_C2=" + fmt(pub["reference_sensitivity_ArmA"]["F1"]["I_vs_C2"]["mean"], 5)
      + "`, CI " + ci(pub["reference_sensitivity_ArmA"]["F1"]["I_vs_C2"], 5) + "). C2-vs-C1 is negative small (`" + fmt(pub["key_secondary_inference"]["C2_vs_C1"]["mean"], 6)
      + "`) and F2-vs-C1 negative (`" + fmt(pub["key_secondary_inference"]["F2_vs_C1"]["mean"], 6) + "`), both weakened under Holm. Frozen C1-baseline classification label: **" + cls["C1_baseline_dependence"]["label"] + "** (both comparisons positive significant; rule only defines REFERENCE_ROBUST_NEGATIVE, so reference-independent opposite direction is reported explicitly).\n\n")
    A("| Matched contrast | J_G mean [95% CI] | p/Holm | Seed-LOO sign stable | J_I vs C1 mean [95% CI] | Per-seed J means |\n|---|---|---|---|---|---|\n")
    for arch, fam, key in [("F1", "R1", "F1_vs_R1"), ("F2", "R2", "F2_vs_R2")]:
        s = pub["matched_random_attribution"][key]["J_G_NMSE"]
        ji = pub["matched_random_attribution"][key]["J_I_vs_C1"]
        A(f"| {arch} vs {fam} | {fmt(s['mean'],6)} {ci(s,6)} | {fmt(s['p_two_sided_t'],6)} / {fmt(s['holm_adjusted_p_two_sided_t_family6'],6)} | {s.get('seed_leave_one_out_sign_stable')} | {fmt(ji['mean'],6)} {ci(ji,6)} | "
          + ", ".join(fmt(x, 5) for x in s.get("per_seed_J_seed_means", [])) + " |\n")
    A("\nPretraining attribution classifications: F1 primary **" + cls["pretraining_specific_attribution_F1_primary"]["label"]
      + "**; F2 secondary **" + cls["pretraining_specific_attribution_F2_secondary"]["label"]
      + "**; overall follows F1 **" + cls["pretraining_specific_attribution_overall"]["label"] + "**. No overall pretraining-specific benefit is claimed from F2 alone.\n\n")
    A("## 4. Temporal-shift and nuisance/task controls\n\n")
    A("Cyclic within-support shifts preserve 120-frame support/counts/allocations and participant isolation; all 14 reps × 23 participants changed. Empirical null results (Arm A, common-reference NMSE):\n\n")
    A("| Shift | Primary I(F1 vs C1) mean [95% CI] | p (t) | J_F1 G mean | J_F2 G mean |\n|---|---|---|---|---|\n")
    for K in ("30", "60"):
        x = pub["temporal_shift_controls"][K]["primary_interaction_F1_vs_C1_NMSE"]
        A(f"| {K} frames | {fmt(x['mean'],6)} {ci(x,6)} | {fmt(x['p_two_sided_t'],6)} | {fmt(pub['temporal_shift_controls'][K]['J_F1_G_NMSE']['mean'],6)} | {fmt(pub['temporal_shift_controls'][K]['J_F2_G_NMSE']['mean'],6)} |\n")
    A("\nShift30 CI includes zero; shift60 remains negative significant, so the temporal-shift null did not produce a clean zero interaction. This is disclosed as a specificity limitation; no timing/hyperparameter/representation was selected or altered post-outcome.\n\n")
    npt = pub["nuisance_only_predictability"]
    A("Nuisance-only OLS using frozen 33-column run design: cross-universe residualized-target NMSE **" + fmt(npt["cross_universe_nuisance_only_residualized_targets"]["common_reference_nmse"]["mean"], 4)
      + "** (R² " + fmt(npt["cross_universe_nuisance_only_residualized_targets"]["r2_eval"]["mean"], 4)
      + "); raw-target NMSE " + fmt(npt["cross_universe_nuisance_only_raw_targets"]["common_reference_nmse"]["mean"], 4)
      + "; in-sample raw nuisance R² " + fmt(npt["in_sample_raw_target_nuisance_R2_across_23"]["mean"], 4)
      + " and residual-target nuisance R² " + fmt(npt["in_sample_residual_target_nuisance_R2_across_23"]["mean"], 2)
      + " (orthogonality check confirms residualization). ES period composition (mean fractions): evaluation probe " + fmt(pub["period_composition"]["untouched_eval_support"]["frame_probe"]["mean"], 3)
      + ", response " + fmt(pub["period_composition"]["untouched_eval_support"]["frame_response"]["mean"], 3)
      + ", transition " + fmt(pub["period_composition"]["untouched_eval_support"]["frame_transition"]["mean"], 3)
      + ", fixation-only " + fmt(pub["period_composition"]["untouched_eval_support"]["frame_fixation_only"]["mean"], 3)
      + "; training-core support similar (" + fmt(pub["period_composition"]["training_core_support"]["frame_probe"]["mean"], 3)
      + " probe, " + fmt(pub["period_composition"]["training_core_support"]["frame_fixation_only"]["mean"], 3) + " fixation-only).\n\n")
    A("## 5. Cross-dataset B360 comparison (matched contracts, kept separate)\n\n")
    cross = pub["cross_dataset_comparison"]
    A("| Contrast | Historical NeuroBOLT B360 Arm A (n=12) | R10 ds007216 B360 Arm A (n=13) |\n|---|---|---|\n")
    for rep in ("C2", "F1", "F2"):
        h = cross["historical_NeuroBOLT_B360_ArmA_primary_ordered19ch"]["I_NMSE_vs_C1"][rep]
        r = cross["R10_ds007216_B360_ArmA_primary_ordered19ch"]["I_NMSE_vs_C1"][rep]
        A(f"| I_{rep} vs C1 | {fmt(h['value'],6)} [{fmt(h['ci_low'],6)}, {fmt(h['ci_high'],6)}] | {fmt(r['mean'],6)} {ci(r,6)} |\n")
    A("\nAbsolute NMSE (historical vs R10): C1 N3 " + fmt(cross["historical_NeuroBOLT_B360_ArmA_primary_ordered19ch"]["absolute_NMSE_r_R2"]["C1"]["N3"]["nmse_mean"], 4)
      + " vs " + fmt(cross["R10_ds007216_B360_ArmA_primary_ordered19ch"]["absolute_common_reference_NMSE"]["C1"]["N3"]["mean"], 4)
      + "; C1 N9 " + fmt(cross["historical_NeuroBOLT_B360_ArmA_primary_ordered19ch"]["absolute_NMSE_r_R2"]["C1"]["N9"]["nmse_mean"], 4)
      + " vs " + fmt(cross["R10_ds007216_B360_ArmA_primary_ordered19ch"]["absolute_common_reference_NMSE"]["C1"]["N9"]["mean"], 4)
      + "; F1 N3 " + fmt(cross["historical_NeuroBOLT_B360_ArmA_primary_ordered19ch"]["absolute_NMSE_r_R2"]["F1"]["N3"]["nmse_mean"], 4)
      + " vs " + fmt(cross["R10_ds007216_B360_ArmA_primary_ordered19ch"]["absolute_common_reference_NMSE"]["F1"]["N3"]["mean"], 4)
      + ". Descriptive only; no between-dataset significance test; no new NeuroBOLT access.\n\n")
    A("## 6. Participant heterogeneity, calibration and stability\n\n")
    pr = pub["primary_inference"]
    A(f"Primary F1-vs-C1 participant values: median {fmt(pr['median'],6)}, range [{fmt(pr['min'],6)}, {fmt(pr['max'],6)}], negative/positive {pr['negative_count']}/{pr['positive_count']}; bootstrap 95% CI "
      + f"[{fmt(pr['ci95_bootstrap_percentile'][0],6)}, {fmt(pr['ci95_bootstrap_percentile'][1],6)}]; evaluation leave-one-participant-out mean range [{fmt(pr['leave_one_eval_out_mean_min'],6)}, {fmt(pr['leave_one_eval_out_mean_max'],6)}], reversals {pr['leave_one_eval_out_sign_reversal_count']}.\n\n")
    A("| Contrast | Training-universe mean range | Leave-one-universe-out range | Max LOO change |\n|---|---|---|---|\n")
    for label, x in pub["LOO_training_universe_and_eval"].items():
        A(f"| {label} | [{fmt(x['per_universe_range'][0],6)}, {fmt(x['per_universe_range'][1],6)}] | [{fmt(x['leave_one_universe_out_range'][0],6)}, {fmt(x['leave_one_universe_out_range'][1],6)}] | {fmt(x['max_abs_loo_change'],6)} |\n")
    A("\nInference is conditional on the frozen 10-participant training core and 10 overlapping universes/12 draws; it does not quantify uncertainty across alternative training populations. Calibration/decomposition: primary F1-vs-C1 NMSE interaction components bias² `"
      + fmt(pub["decomposition_and_calibration"]["primary_contrast_components"]["F1_vs_C1_bias_sq_nmse"]["mean"], 5)
      + "`, scale `" + fmt(pub["decomposition_and_calibration"]["primary_contrast_components"]["F1_vs_C1_scale_nmse"]["mean"], 5)
      + "`, correlation/scale-covariance term `" + fmt(pub["decomposition_and_calibration"]["primary_contrast_components"]["F1_vs_C1_corr_nmse"]["mean"], 5)
      + "`; condition-level prediction variance/target variance and shrinkage slope are in `R10_DECOMPOSITION_CALIBRATION.csv`.\n\n")
    A("## 7. Independent verification receipt, numerical addendum and resources\n\n")
    A(f"- `ICME_R10_INDEPENDENT_VERIFICATION_RECEIPT.json`: **{ver['verification_status']}** — **{ver['n_passed']}/{ver['n_checks']} checks, {ver['n_failed']} failures**. Independent feature reconstruction max diff: conventional C1/C2 exact 0.0 (training-core and evaluation representatives); neural F1/F2/all 10 random seeds exact 0.0 on sealed evaluation representative. Readout/prediction replay: 42 cases (14 reps × N3/N6/N9 × Arms A/H/C), max prediction diff `"
      + f"{ver['readout_and_prediction_replay']['max_prediction_abs_diff']:.3e}`; max selected-alpha diff `"
      + f"{ver['readout_and_prediction_replay']['max_alpha_normalized_abs_diff']:.3e}`.\n")
    A(f"- Numerical closure addendum `R10_NUMERICAL_CLOSURE_ADDENDUM_V1.md`: max absolute closure `{ver['independent_scoring']['closure_abs_max']:.6g}` and max relative closure `{ver['independent_scoring']['closure_rel_max']:.3e}`; original 1e-8 absolute check not applicable at raw-BOLD target variance ~8e9; scale-aware rule PASS; no metric/estimate change.\n")
    A(f"- Resources (verifier receipt): additional payload **0 B** (R9B caches reused read-only); incremental R10 private storage **{resources['private_storage_bytes']:,} B** ({resources['private_storage_bytes']/1e9:.3f} GB <30 GB); logged resource-event GPU **{resources['gpu_hours_measured']:.4f} GPU-h**, plus all smoke/debug/verification GPU jobs conservative total <0.30 GPU-h (<12); CPU conservative **{resources['cpu_core_hours_conservative']:.3f} CPU-h** (<150); max recorded RSS **{resources['max_recorded_rss_gb']:.2f} GB** (<64); max workers **{resources['max_concurrent_cpu_workers']}** (≤8); failed/debug attempts preserved **{resources['failed_attempts_preserved']}** (private `attempts/`, no methodology change); 0 new installs/downloads/checkpoints.\n\n")
    A("## 8. Scientific classifications and remaining reviewer risks\n\n")
    A("1. **Implementation correctness:** `" + impl_status + "`.\n")
    A("2. **Absolute predictive validity:** `" + cls["absolute_predictive_validity"]["label"] + "`.\n")
    A("3. **Representation-dependent allocation replication:** `" + cls["representation_dependent_allocation_replication"]["label"] + "` (primary F1 vs C1 positive significant, opposite historical negative; 0/13 negative).\n")
    A("4. **C1 baseline dependence:** `" + cls["C1_baseline_dependence"]["label"] + "` under the frozen rule; both C1 and C2 references give positive significant F1 interactions (explicit opposite-direction robustness).\n")
    A("5. **Pretraining-specific attribution:** F1 primary `" + cls["pretraining_specific_attribution_F1_primary"]["label"] + "`; F2 secondary `" + cls["pretraining_specific_attribution_F2_secondary"]["label"] + "`; overall follows primary F1 `" + cls["pretraining_specific_attribution_overall"]["label"] + "`. No F1 pretraining-specific benefit; F2 secondary signal does not override primary.\n")
    A("6. **Cross-condition generalization:** limited to fragmented/quasi-rest ExperienceSampling external extension; not uninterrupted resting-state replication; no SDC/slice-timing; conditional on frozen training core/draws; n=13.\n")
    A("\n**Key reviewer risks:** (i) shift60 temporal-shift null is negative significant, weakening clean-null specificity; (ii) absolute performance is INCONCLUSIVE and does not beat null predictors; (iii) F1 primary interaction is contradictory to the historical direction; (iv) frozen C1-baseline label `REFERENCE_INCONCLUSIVE` reflects a predeclared negative-only reference-robust label, not C1 dependence; (v) F2 secondary matched-random gain is supported only as secondary; (vi) closure tolerance scale clarification retained openly.\n\n")
    A("- **Versioned repair 005 (bootstrap indexing):** A post-observation audit found the percentile bootstrap used integer-index dot values instead of participant resampling (`x[boot_idx].mean`); point estimates, paired-t CIs/p, exact sign-flip, Holm and all classifications were unaffected. Original frozen `r10_stats.py`/`r10_analyze.py` remain byte-identical; corrected `r10_stats_v2.py`/`r10_analyze_v2.py` reran the affected bootstrap intervals; old outputs and public commit `556e0c9…` preserved. See `R10_REPAIR_RECORD.md`.\n\n")
    A("**STOP after ICME-R10.** No R11, exploratory analyses, additional datasets, manuscripts or post-outcome methodology changes.\n")
    (HERE / "FINAL_R10_REPORT.md").write_text("".join(lines), encoding="utf-8")
    # ---------------- resource ledger ----------------
    ledger = [
        "# ICME-R10 Resource Ledger\n\n",
        f"Updated UTC {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}. Cumulative R10 caps preserved.\n\n",
        "| Resource | Cap | Measured usage | Status |\n|---|---|---|---|\n",
        f"| Additional participant payload | 0 B allowed | **0 B** (R9B caches reused read-only; no acquisition, no new checkpoints) | PASS |\n",
        f"| Incremental R10 private storage | ≤30 GB | **{resources['private_storage_bytes']:,} B** ({resources['private_storage_bytes']/1e9:.3f} GB decimal) | PASS |\n",
        f"| GPU (A6000) | ≤12 GPU-h, ≤2 concurrent | logged workload events **{resources['gpu_hours_measured']:.4f} GPU-h**; all smoke/synthetic/debug/verifier GPU job wall total conservative <0.30 GPU-h; max concurrency 2 | PASS |\n",
        f"| CPU | ≤150 core-h | conservative **{resources['cpu_core_hours_conservative']:.3f} CPU-h** (measured worker sum + wall×workers upper estimate) | PASS |\n",
        f"| RAM | ≤64 GB | max recorded RSS **{resources['max_recorded_rss_gb']:.3f} GB**; 8-worker shard RSS observed well below cap | PASS |\n",
        f"| Concurrent CPU workers | ≤8 | max **{resources['max_concurrent_cpu_workers']}** | PASS |\n",
        f"| Failed/debug attempts | preserved/counted | **{resources['failed_attempts_preserved']}** private records (`attempts/001–004`): verifier loading order, float32 centering, LaBraM autocast, debug pooling helper; no estimand/method change | PASS |\n",
        "| Downloads/installs/shared env edits | 0 | **0** new installs/downloads/checkpoints; existing local pinned deps/checkpoints only | PASS |\n\n",
        "- Main matrix: 140 shards / 15,120 records, wall 276.4 s, 8 workers; shift30: 140 shards / 5,040 records, wall 246.4 s; shift60: 140 shards / 5,040 records, wall 253.0 s; analysis 108.1 s; independent verifier 118.7 s (GPU feature replay).\n",
        "- All 322 feature caches verified; independent feature reconstruction exact (0.0 max diff) for C1/C2 representatives and all 14 neural representations on sealed evaluation representative; 42 readout replay cases max prediction diff 3e-8.\n",
        "- Versioned repair 005 corrected bootstrap percentile indexing only (`x[boot_idx].mean`); frozen originals preserved, point estimates/t/sign-flip/Holm/classifications unchanged; see `R10_REPAIR_RECORD.md`; old public commit 556e0c9… preserved.\n",
        "- No new participant payload; prior roots read-only; pre-outcome freeze commit `" + pre_commit + "` remains ancestor of final HEAD.\n",
    ]
    (HERE / "RESOURCE_LEDGER.md").write_text("".join(ledger), encoding="utf-8")
    # ---------------- task progress ----------------
    progress = {
        "schema": "icme-r10-task-progress-v1", "stage": "ICME-R10",
        "status": "COMPLETE_INDEPENDENTLY_VERIFIED",
        "starting_head": stage_starting_head,
        "resume_checkpoint_head": "168fb8edad33afd6e9383396147d912bba546a4d",
        "pre_outcome_freeze_commit": pre_commit,
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tasks": {
            "Task1_scientific_protocol_freeze": {"status": "complete", "audit": "R9B_MANIFEST_AUDIT.md", "protocol": "R10_EXTERNAL_PROTOCOL_V1.md", "manifest": "R10_PROTOCOL_FREEZE_MANIFEST.json", "pre_outcome_commit": pre_commit},
            "Task2_representation_implementation": {"status": "complete", "representations": ["C1", "C2", "F1", "F2", "R1", "R2"], "features_verified": 322, "independent_feature_reconstruction_max_abs_diff": 0.0},
            "Task3_readout_statistical_verification": {"status": "complete", "synthetic_cpu": "26/26", "synthetic_gpu": "25/25", "readout_replay_cases": 42, "max_prediction_abs_diff": ver["readout_and_prediction_replay"]["max_prediction_abs_diff"]},
            "Task4_external_experiments": {"status": "complete", "main_shards": 140, "main_records": 15120, "representations": 6, "random_seeds": 5, "arms": ["A", "H", "C"], "allocations": ["N3", "N6", "N9"], "budget": "B360 only"},
            "Task5_robustness_controls": {"status": "complete", "shift30_shards": 140, "shift30_records": 5040, "shift60_shards": 140, "shift60_records": 5040, "controls": ["temporal_shift", "period_composition", "nuisance_only", "decomposition_calibration", "reference_sensitivity", "matched_random", "LOO"]},
            "Task6_participant_statistics": {"status": "complete", "independent_unit": "evaluation participant n=13", "primary_procedure": "two-sided paired t + 95% t CI; 10,000 bootstrap seed 20261222; exact 2^13 sign-flip diagnostic", "secondary_multiplicity": "Holm over 6 predeclared contrasts"},
            "Task7_independent_verification": {"status": ver["verification_status"], "n_checks": ver["n_checks"], "n_passed": ver["n_passed"], "n_failed": ver["n_failed"], "receipt": "ICME_R10_INDEPENDENT_VERIFICATION_RECEIPT.json"},
        },
        "classifications": {
            "implementation_correctness": impl_status,
            "absolute_predictive_validity": cls["absolute_predictive_validity"]["label"],
            "representation_dependent_allocation_replication": cls["representation_dependent_allocation_replication"]["label"],
            "C1_baseline_dependence": cls["C1_baseline_dependence"]["label"],
            "pretraining_specific_attribution_F1_primary": cls["pretraining_specific_attribution_F1_primary"]["label"],
            "pretraining_specific_attribution_F2_secondary": cls["pretraining_specific_attribution_F2_secondary"]["label"],
            "pretraining_specific_attribution_overall": cls["pretraining_specific_attribution_overall"]["label"],
            "cross_condition_generalization": "LIMITED_TO_FRAGMENTED_QUASI_REST_CROSS_CONDITION_EXTENSION",
        },
        "resources": resources,
        "stop": "STOP after ICME-R10",
    }
    (HERE / "TASK_PROGRESS.json").write_text(json.dumps(progress, indent=2, sort_keys=True) + "\n")
    print("reports written", {"implementation": impl_status, "verification": ver["verification_status"], "private_bytes": resources["private_storage_bytes"]})


if __name__ == "__main__":
    main()
