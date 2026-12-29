#!/usr/bin/env python3
"""ICME-R20A read-only public-safe audit verification.

Reads only committed/public-safe CSV, JSON, Markdown and TeX files.
Zero fitting, zero predictions, zero private-cache access, zero downloads.
"""
from __future__ import annotations

import csv
import hashlib
import json
import pathlib
import re
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PT = WT / "pilot/transfer"
PAPER = WT / "paper/icme2027"

checks: list[dict] = []


def chk(cond: bool, name: str, detail: str = "") -> None:
    checks.append({"name": name, "status": "PASS" if bool(cond) else "FAIL", "detail": str(detail)})


def read_json(rel: str):
    return json.loads((WT / rel).read_text(encoding="utf-8"))


def read_csv(rel: str):
    with open(WT / rel, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def sha256(rel: str) -> str:
    h = hashlib.sha256()
    with open(WT / rel, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    main_tex = (PAPER / "main.tex").read_text(encoding="utf-8")
    supp_tex = (PAPER / "supplement.tex").read_text(encoding="utf-8")

    # --- 0. Manuscript state / audit findings present (no edits in R20A) ---
    chk("\\title{When Linear Probes Disagree: Auditing Data Allocation in EEG-to-fMRI Translation}" in main_tex,
        "title_exact")
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main_tex, re.S)
    abstract = m.group(1).strip() if m else ""
    chk(len(abstract.replace("\\%", "%").split()) == 146, "abstract_146_words",
        str(len(abstract.replace("\\%", "%").split())))
    for tok in ("360 paired observations", "91.3\\%", "none of nine", "predictive usefulness",
                "Circular shifts", "three participants", "abstention"):
        chk(tok in abstract, f"abstract_contains_{re.sub(r'[^A-Za-z0-9]', '_', tok)}")
    chk("no model beats a zero baseline" in main_tex and "1/90$ historical cells beats zero" in main_tex,
        "audit_finding_baseline_contradiction_present")
    chk("12 LOO" in main_tex and "12 leave-one-out folds" in main_tex and "12 LOO" in supp_tex,
        "audit_finding_cohort_loo_misstatement_present")
    chk("9-participant universe-level ROI ranking" in main_tex and
        "all $9$ training-core participants" in supp_tex,
        "audit_finding_topk_supervision_disclosure_present")

    # --- 1. Design sensitivity ---
    p1 = read_json("pilot/transfer/p1/P1_RESULTS.json")["matrix_summary"]
    chk(p1["outer_folds"] == 4, "p1_outer_folds_4", p1["outer_folds"])
    chk(p1["held_out_participants"] == 12, "p1_held_out_participants_12", p1["held_out_participants"])
    chk(p1["held_out_scans"] == 15, "p1_held_out_scans_15", p1["held_out_scans"])
    p6man = read_json("pilot/transfer/p6/p6b0/P6B0_ALLOCATION_MANIFEST.json")["design"]
    chk(p6man["outer_folds"] == 4 and p6man["outer_fit_participants"] == 9 and p6man["outer_held_participants"] == 3,
        "p6b0_four_folds_9_3", p6man.get("outer_folds"))
    chk(p6man["budgets"] == [1440, 720, 360], "p6b0_budgets_1440_720_360", p6man.get("budgets"))
    chk(p6man["allocations_expected"] == 432, "p6b0_allocations_432", p6man.get("allocations_expected"))
    p6b1cfg = read_json("pilot/transfer/p6/p6b1/P6B1_FULL_CONFIG.json")
    chk("12 discovery participants/15 training-role scans" in p6b1cfg["full_matrix_scope"]["cohort"],
        "p6b1_12_discovery_15_scans_cohort")
    chk(p6b1cfg["full_matrix_scope"]["n_participants"] == [3, 6, 9], "p6b1_N_3_6_9")

    r16cs_sum = read_json("pilot/transfer/icme_r16cs/R16CS_SUMMARY.json")
    chk(r16cs_sum["master_seeds"] == [42, 1024, 3407], "r16cs_master_seeds")
    chk(r16cs_sum["cv_only_invariance_checks"]["max_abs_diff_C_rho0.01"] == 0.0,
        "r16cs_cv_invariance_C_df_all_labels")
    chk(r16cs_sum["cv_only_invariance_checks"]["max_abs_diff_fixed_norm100"] == 0.0,
        "r16cs_cv_invariance_fixed100_all_labels")
    r16cs = read_csv("pilot/transfer/icme_r16cs/R16CS_PER_SEED_METRICS.csv")
    r16cr = read_csv("pilot/transfer/icme_r16cr/R16CR_PER_SEED_METRICS.csv")
    cs_cv = [r for r in r16cs if r["rep"] == "F1" and r["arm"] == "A" and r["mode"] == "cv_only"]
    cs_and = [r for r in r16cs if r["rep"] == "F1" and r["arm"] == "A" and r["mode"] in ("alloc_only", "joint")]
    cr_nested = [r for r in r16cr if r["rep"] == "F1" and r["arm"] == "A"]
    nested = cs_cv + cr_nested
    independent_window = cs_and
    chk(len(nested) == 9 and sum(r["preferred_label"] == "N9" for r in nested) == 0,
        "design_nested_0_of_9_N9", [r["preferred_label"] for r in nested])
    chk(len(independent_window) == 6 and sum(r["preferred_label"] == "N9" for r in independent_window) == 0,
        "design_independent_window_0_of_6_N9", [r["preferred_label"] for r in independent_window])
    chk(len(set((r["mode"], r["seed"]) for r in cs_and)) == 6, "design_independent_six_distinct_runs")
    chk(sum(r["preferred_label"] == "N9" for r in nested + independent_window) == 0,
        "design_total_0_of_15_N9")

    # Cost estimate from recorded F1 cv_only wall seconds
    rm = r16cs_sum["run_metadata"]
    f1_walls = [x["wall_s"] for x in rm if x["rep"] == "F1" and x["mode"] == "cv_only" and x["seed"] in (42, 1024, 3407)]
    chk(len(f1_walls) == 3, "f1_cv_only_wall_records_3", f1_walls)
    mean_wall = statistics.mean(f1_walls)
    hi_wall = max(f1_walls)
    low_core_20 = 20 * min(f1_walls) / 3600.0
    high_core_30 = 30 * hi_wall / 3600.0
    chk(0.50 <= low_core_20 <= 0.65 and 0.80 <= high_core_30 <= 0.95,
        "seed_cost_estimate_20_to_30_core_h_bounds", f"{low_core_20:.3f}-{high_core_30:.3f}")

    # R16CR design comparison exact values
    dc = {r["design"]: r for r in read_csv("pilot/transfer/icme_r16cr/R16CR_DESIGN_COMPARISON.csv")}
    chk(abs(float(dc["original_R9B_20261222"]["F1_A_minus_C_mean"]) - 0.004331958153752941) < 1e-12,
        "r16cr_historical_F1_A_minus_C")
    chk(abs(float(dc["original_R9B_20261222"]["D_mean"]) - 0.008402688312834092) < 1e-12,
        "r16cr_historical_D")
    chk(abs(float(dc["alloc_only_historical_R16CR"]["D_mean"]) - 0.00016821974130751754) < 1e-12,
        "r16cr_alloc_hist_D")
    chk(abs(float(dc["joint_historical_R16CR"]["D_mean"]) - 0.0015371952135907346) < 1e-12,
        "r16cr_joint_hist_D")

    # --- 2. Mechanism / temporal / delta-D ---
    dec = read_csv("pilot/transfer/icme_r15b/R15B_OFFSET_DECOMPOSITION.csv")
    row = next(r for r in dec if r["rep"] == "F1" and r["arm_a"] == "A" and r["arm_b"] == "C_rho0.01")
    vals = {k: float(row[k]) for k in ("Gdiff_nmse", "Gdiff_mean_energy", "Gdiff_temp_energy",
                                       "Gdiff_mean_align", "Gdiff_temp_align")}
    chk(abs(vals["Gdiff_nmse"] - 0.0043319581537534495) < 1e-12, "four_term_total")
    chk(abs(vals["Gdiff_mean_energy"] - 0.0013786151006653078) < 1e-12, "four_term_mean_energy")
    chk(abs(vals["Gdiff_temp_energy"] - 0.0037606415570830285) < 1e-12, "four_term_temp_energy")
    chk(abs(vals["Gdiff_mean_align"] + 0.00004359327996500338) < 1e-12, "four_term_mean_align")
    chk(abs(vals["Gdiff_temp_align"] + 0.000763705224030064) < 1e-12, "four_term_temp_align")
    closure = vals["Gdiff_mean_energy"] + vals["Gdiff_temp_energy"] + vals["Gdiff_mean_align"] + vals["Gdiff_temp_align"]
    chk(abs(closure - vals["Gdiff_nmse"]) < 1e-12, "four_term_closure", abs(closure - vals["Gdiff_nmse"]))

    r16cr_sum = read_json("pilot/transfer/icme_r16cr/R16CR_SUMMARY.json")
    anchors = r16cr_sum["historical_r16c_anchors"]
    chk(abs(anchors["orig_k0"]["D_F1_C1_AC"] - 0.008402688312834092) < 1e-12, "temporal_orig_D")
    chk(abs(anchors["full_circ"]["D_F1_C1_AC"] - 0.009971244317256676) < 1e-12, "temporal_full_circ_D")
    chk(abs(anchors["restricted_9_111"]["D_F1_C1_AC"] - 0.010048742811503943) < 1e-12, "temporal_restricted_D")
    tn = read_csv("pilot/transfer/icme_r16cr/R16CR_TEMPORAL_NULL_TABLE.csv")
    orig_r = [float(r["F1_A_r_N3"]) for r in tn if r["shift_mode"] == "orig_k0"]
    full_r = [float(r["F1_A_r_N3"]) for r in tn if r["shift_mode"] == "full_circ"]
    rest_r = [float(r["F1_A_r_N3"]) for r in tn if r["shift_mode"] == "restricted_9_111"]
    chk(min(orig_r) > 0.018 and max(orig_r) < 0.019, "temporal_orig_r_positive", (min(orig_r), max(orig_r)))
    chk(max(abs(x) for x in full_r) < 1e-17, "temporal_full_circ_r_zero", max(abs(x) for x in full_r))
    chk(min(rest_r) > 0.0 and max(rest_r) < 0.002, "temporal_restricted_r_near_zero", (min(rest_r), max(rest_r)))

    rb = read_json("pilot/transfer/icme_r19b0/R19B1_GATE1_REPLAY.json")
    per = rb["per_run"]
    chk(len(per) == 6, "replay_six_runs")
    chk(sum(int(r["nmse_gt_D0"]) for r in per) == 607, "replay_607_total")
    chk(sum(int(r["F1_A_eq_N9"]) for r in per) == 0, "replay_0_F1_A_N9")
    chk(sum(int(r["win_persist_A"]) for r in per) == 583 and
        sum(int(r["win_persist_C"]) for r in per) == 464 and
        sum(int(r["win_persist_1SE"]) for r in per) == 618, "replay_winner_persistence_totals")
    chk(sum(103 for _ in per) == 618, "replay_dependent_618_is_6x103")

    r16d = read_json("pilot/transfer/icme_r16d/R16D_INDEPENDENT_VERIFICATION_RECEIPT.json")
    pooled = r16d["pooled_delta_D_3seed_participant_avg"]["joint_historical"]
    chk(abs(pooled["delta_D"]["mean"] - 0.0014023672010418512) < 1e-12, "deltaD_joint_mean")
    chk(abs(pooled["delta_F1"]["mean"] - 0.00015397653447047512) < 1e-12, "deltaF1_joint_mean")
    chk(abs(pooled["delta_C1"]["mean"] + 0.0012483906665713756) < 1e-12, "deltaC1_joint_mean")
    chk(all(pooled[k]["ci_low"] < 0.0 < pooled[k]["ci_high"] for k in ("delta_D", "delta_F1", "delta_C1")),
        "delta_all_three_CIs_include_zero")
    chk(abs(pooled["descriptive_signed_C1_share"] - 0.890202) < 1e-5, "delta_C1_share_89pct")
    cov = r16d["coverage"]
    chk(cov["exhaustive_F1_C1_alpha_checked"] == 21600 and cov["exhaustive_F1_C1_alpha_mismatches"] == 0,
        "r16d_exhaustive_penalty_21600")
    chk(cov["participant_nmse_cells_checked"] == 4680 and cov["max_participant_nmse_abs_diff"] == 0.0,
        "r16d_participant_nmse_4680")
    chk(cov["delta_D_identity_max_abs_err"] == 0.0, "r16d_deltaD_identity_exact")
    cc = r16d["claim_correction_counts"]
    chk(cc["D_increases_of_6"] == 6 and
        cc["F1_DeltaG_signed_increases_of_6"] == 4 and
        cc["F1_DeltaG_abs_increases_of_6"] == 4 and
        cc["C1_DeltaG_decreases_of_6"] == 6 and
        cc["orig_expected_loss_prefs_persist_of_6"] == 6,
        "r16d_temporal_counts_6_4_4_6_6")

    r12b = read_json("pilot/transfer/icme_r12/R12B_DERIVATION_VERIFICATION.json")
    r12fb = read_json("pilot/transfer/icme_r12f/R12F_B_DERIVATION_VERIFICATION.json")
    chk(r12b.get("status") == "PASS" and r12b.get("n_checks") == 35 and r12b.get("n_failures") == 0,
        "r12b_derivation_verification_pass", str(r12b.get("status")))
    chk(r12fb.get("status") == "PASS" and r12fb.get("n_checks") == 30 and r12fb.get("n_failures") == 0,
        "r12fb_derivation_verification_pass", str(r12fb.get("status")))
    r12g_dec = read_json("pilot/transfer/icme_r12g/R12G_SCIENTIFIC_DECISION.json")["classifications"]
    chk(r12g_dec["known_signal_discrimination"] == "KNOWN_SIGNAL_DISCRIMINATION_NOT_VALID",
        "r12g_known_signal_not_valid")
    chk(r12g_dec["primary_prospective_diagnostic"] == "NO_QUALIFIED_PRIMARY_PROSPECTIVE_DIAGNOSTIC",
        "r12g_no_qualified_primary")
    r12f_dec = read_json("pilot/transfer/icme_r12f/R12F_SCIENTIFIC_DECISION.json")["classifications"]
    chk(r12f_dec["known_signal_discrimination"] == "KNOWN_SIGNAL_DISCRIMINATION_SUPPORTED",
        "r12f_known_signal_supported")
    chk(r12f_dec["surrogate_null_calibration"] == "SURROGATE_NULL_MISCALIBRATED",
        "r12f_surrogate_null_miscalibrated")

    # --- 3. Real-data usefulness / baselines / positive controls / NeuroBOLT ---
    r15b = read_csv("pilot/transfer/icme_r15b/R15B_ABSOLUTE_AND_USEFULNESS.csv")
    chk(len(r15b) == 270, "r15b_absolute_rows_270", len(r15b))
    for i, mode in enumerate(("orig", "offset", "pc")):
        sub = [r for r in r15b if r["mode"] == mode]
        chk(len(sub) == 90, f"r15b_{mode}_90_rows")
        chk(sum(int(float(r["useful_beats_both_nulls_pos_r_r2"])) for r in sub) == 0,
            f"r15b_{mode}_0_complete_useful")
        expected_pt = (1, 8, 71)[i]
        chk(sum(float(r["nmse_mean"]) < float(r["zero_nmse"]) for r in sub) == expected_pt,
            f"r15b_{mode}_beats_zero_point_{expected_pt}")
        chk(max(float(r["r2_eval_mean"]) for r in sub) < 0.0, f"r15b_{mode}_all_R2_negative")

    inv = read_csv("pilot/transfer/icme_r15b_v/R15BV_REPAIRED_COMPLETE_INVENTORY.csv")
    chk(len(inv) == 245, "r15bv_inventory_245", len(inv))
    chk(sum(1 for r in inv if r["record_class"] == "R15B_5readout_alloc_specific_trainmean") == 90,
        "r15bv_5readout_90")
    chk(sum(1 for r in inv if r["record_class"] == "historical_R11_sweep") == 90,
        "r15bv_r11_sweep_90")
    five = [r for r in inv if r["record_class"] == "R15B_5readout_alloc_specific_trainmean"]
    beats = [r for r in five if float(r["model_nmse"]) < float(r["zero_nmse"])]
    chk(len(beats) == 1 and beats[0]["representation"] == "R2" and
        beats[0]["arm"] == "fixed_norm100" and beats[0]["allocation"] == "N6",
        "r15bv_1_of_90_beats_zero_R2_fixed100_N6")
    f1tab = {r["readout"]: r for r in read_csv("pilot/transfer/icme_r15b_v/R15BV_F1_READOUT_TABLE.csv")}
    chk(abs(float(f1tab["A"]["nmse_N9"]) - 0.9782879559579345) < 1e-12 and
        abs(float(f1tab["A"]["nmse_N6"]) - 0.9791877779717664) < 1e-12, "f1_readout_N9_N6")
    chk(float(f1tab["CV_1SE"]["frac_1e5_N3"]) == 1.0 and
        abs(float(f1tab["CV_1SE"]["G_model"]) + 0.0017184601671299366) < 1e-12 and
        abs(float(f1tab["CV_1SE"]["G_alloc_tm"]) + 0.001719455104978071) < 1e-12 and
        abs(float(f1tab["CV_1SE"]["G_excess_p_t"]) - 0.48054938065227487) < 1e-12,
        "f1_cv1se_saturation_intercept_p")
    # 'G_excess_p_t' was checked above; tolerate exact key from CSV
    # (the field name in the file is G_excess_p_t)
    # no-op if already passed

    r15a_inv = read_csv("pilot/transfer/icme_r15a/REAL_DATA_USEFULNESS_INVENTORY.csv")
    chk(len(r15a_inv) == 17, "r15a_inventory_17")
    for ds in ("ds003768", "ds002725"):
        rows = [r for r in r15a_inv if r["dataset"] == ds]
        chk(len(rows) >= 2 and all("FAIL_NEG_DEPLOYABLE_R2" in r["usefulness_status"] for r in rows),
            f"r15a_{ds}_fail_neg_deployable_r2")

    # Top-k and per-ROI real
    topk = read_csv("pilot/transfer/icme_r18x/R18X_TOPK_ROI_USEFULNESS.csv")
    chk(len(topk) == 256, "topk_rows_256")
    chk(sum(int(float(r["complete_useful_of_3"])) for r in topk) == 0, "topk_0_of_768_complete_useful")
    chk(max(float(r["r2_N3"]) for r in topk) < -0.0017, "topk_max_R2_negative")
    leak = read_json("pilot/transfer/icme_r18x/R18X_TOPK_LEAKAGE_AUDIT.json")
    chk(leak.get("leakage_violations", leak.get("n_leakage_violations")) == 0, "topk_0_leakage_violations",
        str(leak.get("status")))
    r18xv_audit = read_json("pilot/transfer/icme_r18xv/R18XV_REAL_DATA_AUDIT.json")
    chk(r18xv_audit["topk_roi_existing_csv"]["beats_zero_total"] == "183/768", "topk_183_768_point")
    chk(r18xv_audit["topk_roi_existing_csv"]["complete_useful_total"] == "0/768", "topk_0_768_useful")
    chk(r18xv_audit["per_roi_ds007216"]["beats_zero_total"] == "0/48" and
        r18xv_audit["per_roi_ds007216"]["complete_useful_total"] == "0/48",
        "per_roi_real_0_of_48")
    chk(r18xv_audit["per_roi_ds007216"]["f1_A_ROI_prefs_4_designs"] == ["N3"] * 4, "per_roi_real_F1_A_N3_4_of_4")
    chk(r18xv_audit["per_roi_ds007216"]["d_roi_rises_under_shift"] == "4/4", "per_roi_real_D_ROI_rises_4_of_4")
    ms = r18xv_audit["metric_sensitivity_120_rows"]
    chk((ms["disagree_nmse_vs_r"], ms["disagree_nmse_vs_r2"], ms["disagree_r_vs_r2"], ms["n9_prefs_all_metrics"]) == (41, 41, 82, 0),
        "metric_sensitivity_41_41_82_0")
    chk(abs(r18xv_audit["pearson_r_restricted_shift"]["collapse_pct"] - 98.93696005942992) < 1e-9,
        "pearson_shift_collapse_98_94")

    # NeuroBOLT discovery / P6B1 / E4 / P6D
    p6b1 = read_json("pilot/transfer/p6/p6b1/P6B1_SCIENTIFIC_RESULTS.json")
    cs = p6b1["condition_summaries"]
    k1440 = next(k for k in cs if k.startswith("primary|F1_ordered|A|") and k.endswith("|B1440|N3"))
    k1440n9 = next(k for k in cs if k.startswith("primary|F1_ordered|A|") and k.endswith("|B1440|N9"))
    chk(abs(cs[k1440]["condition_nmse_mean"] - 0.970138) < 1e-5 and
        abs(cs[k1440n9]["condition_nmse_mean"] - 0.957658) < 1e-5, "p6b1_F1_B1440_NMSE")
    chk(abs(cs[k1440]["pearson_r_mean"] - 0.254401) < 1e-5 and
        abs(cs[k1440]["r2_eval_mean"] - 0.029987) < 1e-5, "p6b1_F1_B1440_N3_positive_R2_r")
    e4 = read_csv("pilot/transfer/icme_internal/TEMPORAL_BLOCK_RESULTS.csv")
    row_e4 = next(r for r in e4 if r["row_type"] == "condition" and r["condition_or_gain"] == "A" and
                  r["representation"] == "F1" and r["variant"] == "F1_ordered" and
                  r["arm"] == "A" and r["budget"] == "720" and r["metric"] == "r2_eval")
    chk(abs(float(row_e4["mean"]) - 0.02261948940305569) < 1e-10 and
        float(row_e4["bootstrap_ci_low"]) > 0.0, "e4_B720_F1_R2_CI_positive")
    p6c_text = (WT / "pilot/transfer/p6/p6c/P6C_SCIENTIFIC_DECISION.md").read_text(encoding="utf-8")
    chk("0.0198818" in p6c_text and "0.0332508" in p6c_text, "p6c_random_F1_R2_comparable")
    p6d_geom = read_json("pilot/transfer/p6/p6d/P6DA_GEOMETRY_RESULTS.json")
    slopes = []
    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k == "calibration_slope_pred_on_target_mean" and isinstance(v, dict) and "mean" in v:
                    slopes.append(v["mean"])
                walk(v)
        elif isinstance(x, list):
            for y in x:
                walk(y)
    walk(p6d_geom)
    chk(len(slopes) > 0 and max(slopes) < 0.07 and min(slopes) >= 0.0, "p6d_calibration_slopes_small",
        (min(slopes), max(slopes)))

    r9b = (WT / "pilot/transfer/icme_r9b/FINAL_R9B_REPORT.md").read_text(encoding="utf-8")
    chk("17 eligible, 9 eval" in r9b or "17 eligible,9 eval" in r9b, "r9b_b720_unqualified_17_9")
    p5 = read_json("pilot/transfer/p5/P5B1_RESULTS.json")
    chk(p5["classification"]["classification"] == "INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED",
        "p5b1_locked_test_classification")
    chk(p5["classification"]["descriptives"]["n"] == 5, "p5b1_locked_test_n_5")

    # Positive controls R11
    ks = read_csv("pilot/transfer/icme_r11/R11_KNOWN_SIGNAL_CONTROLS.csv")
    chk(len(ks) == 648, "r11_known_signal_rows_648")
    for fam, target in (("C1_planted", "C1"), ("F1_planted", "F1")):
        sub = [r for r in ks if r["family"] == fam and r["representation"] == target]
        nm = [float(r["mean"]) for r in sub if r["metric"] == "common_reference_nmse"]
        rr = [float(r["mean"]) for r in sub if r["metric"] == "pearson_r"]
        exp_nm = 14 if fam == "C1_planted" else 18
        chk(len(nm) == 18 and sum(v < 1 for v in nm) == exp_nm, f"r11_{fam}_target_NMSE_lt1_{exp_nm}_of_18")
        chk(len(rr) == 18 and sum(v > 0 for v in rr) == 18, f"r11_{fam}_target_r_pos_18_of_18")
    for fam, exp_nm in (("C1_planted", 47), ("F1_planted", 68)):
        sub = [r for r in ks if r["family"] == fam]
        nm = [float(r["mean"]) for r in sub if r["metric"] == "common_reference_nmse"]
        rr = [float(r["mean"]) for r in sub if r["metric"] == "pearson_r"]
        chk(len(nm) == 108 and sum(v < 1 for v in nm) == exp_nm, f"r11_{fam}_all_NMSE_lt1_{exp_nm}_of_108")
        chk(len(rr) == 108 and sum(v > 0 for v in rr) == 108, f"r11_{fam}_all_r_pos_108_of_108")

    r10_cal = read_csv("pilot/transfer/icme_r10/R10_DECOMPOSITION_CALIBRATION.csv")
    sl = [float(r["calibration_slope"]) for r in r10_cal]
    chk(len(sl) == 54 and 0.0002 < min(sl) < 0.0003 and 0.004 < max(sl) < 0.005,
        "r10_calibration_slopes_small", (min(sl), max(sl)))

    # --- 4. Synthetic robustness ---
    orig = read_csv("pilot/transfer/icme_r12i_v/R12I_V_ORIGINAL_6_STRINGENT_REVERSALS.csv")
    chk(len(orig) == 6 and len(set((r["teacher"], r["snr_stratum"]) for r in orig)) == 3,
        "synthetic_original_6_pairs_3_settings")
    chk(sum(r["teacher"] == "F1_planted" for r in orig) == 5, "synthetic_5_of_6_F1_planted")
    chk(sum(r["mechanism_class"] == "feature_offset_dependent" for r in orig) == 2 and
        sum(r["mechanism_class"] == "temporal_persistence" for r in orig) == 4,
        "synthetic_2_offset_dep_4_temporal_persist")
    chk(all(float(r["ga_orig"]) * float(r["gb_orig"]) < 0 for r in orig), "synthetic_original_strict_opposite_signs")
    chk(all(r["pa_orig"] != r["pb_orig"] for r in orig), "synthetic_original_distinct_prefs")
    summary_syn = read_json("pilot/transfer/icme_r12i_v/R12I_V_SUMMARY.json")
    syn_counts = summary_syn["stringent_usefulness_counts"]
    chk(summary_syn["replay_120_cells"]["n_rows"] == 120 and
        summary_syn["replay_120_cells"]["mismatches_vs_r12i"] == 0, "r12iv_summary_120_rows")
    chk((syn_counts["orig"]["pairs"], syn_counts["orig"]["reversals"], syn_counts["orig"]["disagreements"]) == (9, 6, 6),
        "r12iv_orig_9_6_6")
    chk((syn_counts["offset"]["pairs"], syn_counts["offset"]["reversals"], syn_counts["offset"]["disagreements"]) == (20, 11, 11),
        "r12iv_offset_20_11_11")
    chk((syn_counts["pc"]["pairs"], syn_counts["pc"]["reversals"], syn_counts["pc"]["disagreements"]) == (27, 16, 17),
        "r12iv_pc_27_16_17")

    matched = read_csv("pilot/transfer/icme_r18xv/R18XV_SYNTHETIC_METRIC_MATCHED.csv")
    chk(len(matched) == 18, "matched_metric_rows_18")
    useful = [r for r in matched if int(r["u_str_orig_test500"])]
    orig6 = [r for r in matched if int(r["in_r12iv_6_reversals"])]
    chk(len(useful) == 8, "matched_metric_8_useful")
    chk(sum(int(r["strict_rev_nmse"]) for r in matched) == 11, "matched_nmse_11_strict_total")
    chk(sum(int(r["strict_rev_r"]) for r in matched) == 6, "matched_pearson_6_of_18_strict")
    chk(sum(int(r["strict_rev_r"]) for r in useful) == 3 and
        sum(int(r["exp_rev_boot_r"]) for r in useful) == 4,
        "matched_pearson_useful_3_strict_4_boot_of_8")
    chk(sum(int(r["strict_rev_r"]) for r in orig6) == 2 and
        sum(int(r["exp_rev_boot_r"]) for r in orig6) == 3,
        "matched_pearson_orig6_2_strict_3_boot")

    proi = read_csv("pilot/transfer/icme_r18xv/R18XV_PER_ROI_SYNTHETIC_MATCHED_F1.csv")
    chk(len(proi) == 81, "per_roi_synthetic_rows_81")
    for mode, exp in (("orig", (15, 9, 7, 7)), ("offset", (15, 10, 8, 8)), ("pc", (15, 15, 12, 12))):
        sub = [r for r in proi if r["mode"] == mode and ("ROI" in r["arm_a"] or "ROI" in r["arm_b"])]
        n, use, strict_use, boot_use = exp
        chk(len(sub) == n and sum(int(r["stringent_useful"]) for r in sub) == use and
            sum(1 for r in sub if int(r["stringent_useful"]) and int(r["strict_rev"])) == strict_use and
            sum(1 for r in sub if int(r["stringent_useful"]) and int(r["exp_rev_boot"])) == boot_use,
            f"per_roi_synthetic_{mode}_{n}_{use}_{strict_use}_{boot_use}")
    max_reg = max(float(r["max_regret_pct"]) for r in proi
                  if r["mode"] == "orig" and int(r["stringent_useful"]) and int(r["strict_rev"]) and
                  ("ROI" in r["arm_a"] or "ROI" in r["arm_b"]))
    chk(abs(max_reg - 4.521855197648814) < 1e-8, "per_roi_synthetic_orig_max_regret_4p52")

    # Synthetic C1 per-ROI omission stated in supplement
    chk("omitted" in supp_tex and "1/12" in supp_tex, "supplement_discloses_C1_per_roi_omission_1_12")

    # --- Write receipt ---
    passed = sum(c["status"] == "PASS" for c in checks)
    failed = [c for c in checks if c["status"] != "PASS"]
    receipt = {
        "schema": "icme-r20a-read-only-verification-v1",
        "status": "PASS" if not failed else "FAIL",
        "n_checks": len(checks),
        "n_pass": passed,
        "n_fail": len(failed),
        "checks": checks,
        "artifact_hashes_sha256": {
            "paper/icme2027/main.tex": sha256("paper/icme2027/main.tex"),
            "paper/icme2027/supplement.tex": sha256("paper/icme2027/supplement.tex"),
            "pilot/transfer/icme_r16cs/R16CS_PER_SEED_METRICS.csv": sha256("pilot/transfer/icme_r16cs/R16CS_PER_SEED_METRICS.csv"),
            "pilot/transfer/icme_r16cr/R16CR_PER_SEED_METRICS.csv": sha256("pilot/transfer/icme_r16cr/R16CR_PER_SEED_METRICS.csv"),
            "pilot/transfer/icme_r16d/R16D_INDEPENDENT_VERIFICATION_RECEIPT.json": sha256("pilot/transfer/icme_r16d/R16D_INDEPENDENT_VERIFICATION_RECEIPT.json"),
            "pilot/transfer/icme_r19b0/R19B1_GATE1_REPLAY.json": sha256("pilot/transfer/icme_r19b0/R19B1_GATE1_REPLAY.json"),
            "pilot/transfer/icme_r18xv/R18XV_REAL_DATA_AUDIT.json": sha256("pilot/transfer/icme_r18xv/R18XV_REAL_DATA_AUDIT.json"),
        },
        "scope": {
            "new_fitting": False,
            "downloads": 0,
            "gpu_hours": 0.0,
            "private_cache_access": False,
            "manuscript_edits_by_r20a": False,
            "read_only_public_files_only": True,
        },
    }
    (HERE / "R20A_VERIFICATION_RECEIPT.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"RESULT: {passed}/{len(checks)} PASS, {len(failed)} FAIL")
    for c in failed:
        print(f"  FAIL: {c['name']} ({c['detail']})")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
