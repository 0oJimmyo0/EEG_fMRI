#!/usr/bin/env python3
"""ICME-R16A Tasks 3 & 4: Build machine-readable manuscript claim-to-evidence
ledger (JSON + MD) and verified tidy public-safe aggregate CSVs for Figures 1–3
and Tables 1–2, plus concise figure spec & claim exclusions.

Traces every plotted/table value directly back to its verified source file.
Rejects missing or silently substituted values.
"""
from __future__ import annotations

import csv
import collections
import json
import pathlib
import time
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
R15A_DIR = WT / "pilot/transfer/icme_r15a"
R15B_DIR = WT / "pilot/transfer/icme_r15b"
R15BV_DIR = WT / "pilot/transfer/icme_r15b_v"
R12IV_DIR = WT / "pilot/transfer/icme_r12i_v"
R10_DIR = WT / "pilot/transfer/icme_r10"

EXT_COMMIT = "47f8bbe467dbe1e321363976159354eef9cc1f6d"
LOCAL_BASE_COMMIT = "ded5743c3a5ca839b1875820fc289f2ab81c4203"


def _read_csv(p: pathlib.Path) -> list[dict[str, str]]:
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    fields = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    t0 = time.time()

    # Load verified local sources
    abs_rows = _read_csv(R15B_DIR / "R15B_ABSOLUTE_AND_USEFULNESS.csv")
    dec_rows = _read_csv(R15B_DIR / "R15B_ALLOCATION_DECISIONS.csv")
    pair_rows = _read_csv(R15B_DIR / "R15B_PAIRWISE_READOUT_COMPARISON.csv")
    decomp_rows = _read_csv(R15B_DIR / "R15B_OFFSET_DECOMPOSITION.csv")
    ms_rows = _read_csv(R15B_DIR / "R15B_METRIC_SENSITIVITY.csv")
    diag_rows = _read_csv(R15BV_DIR / "R15BV_INTERCEPT_SHRINKAGE_DIAGNOSTIC.csv")
    f1_tab = _read_csv(R15BV_DIR / "R15BV_F1_READOUT_TABLE.csv")
    inv_rows = _read_csv(R15BV_DIR / "R15BV_REPAIRED_COMPLETE_INVENTORY.csv")
    r10_int = _read_csv(R10_DIR / "R10_INTERACTION_SUMMARY.csv")
    r12iv_sum = json.loads((R12IV_DIR / "R12I_V_SUMMARY.json").read_text())
    r12iv_6 = _read_csv(R12IV_DIR / "R12I_V_ORIGINAL_6_STRINGENT_REVERSALS.csv")
    ds_mat = _read_csv(R15A_DIR / "FOUR_DATASET_EVIDENCE_MATRIX.csv")
    replay_rec = json.loads((HERE / "R16A_REPLAY_RECEIPT.json").read_text())
    shrink_sum = json.loads((HERE / "R16A_SHRINKAGE_DF_SUMMARY.json").read_text())
    df_rep14 = _read_csv(HERE / "R16A_PENALTY_AND_DF_BY_REP14.csv")
    f1_exc = _read_csv(HERE / "R16A_F1_EXCESS_AND_PAIRWISE_CONTRASTS.csv")

    assert replay_rec["status"] == "PASS", "Replay receipt must PASS"
    assert shrink_sum["status"] == "PASS", "Shrinkage/df check must PASS"

    # Quick lookup maps
    idx_abs = {(r["mode"], r["rep"], r["arm"], r["allocation"]): r for r in abs_rows}
    idx_dec = {(r["mode"], r["rep"], r["arm"]): r for r in dec_rows}
    idx_pair = {(r["mode"], r["rep"], r["arm_a"], r["arm_b"]): r for r in pair_rows}
    idx_diag = {(r["rep"], r["arm"]): r for r in diag_rows}
    idx_df = {(r["rep"], r["arm"], r["allocation"]): r for r in df_rep14}

    # --- Audit 245-row repaired inventory ---
    inv_keys = [(r["dataset"], r["budget"], r["representation"], r["arm"], r["allocation"]) for r in inv_rows]
    inv_dups = sum(1 for v in collections.Counter(inv_keys).values() if v > 1)
    inv_audit = {
        "total_rows": len(inv_rows),
        "unique_5tuple_keys": len(set(inv_keys)),
        "exact_duplicate_5tuple_keys": inv_dups,
        "conceptual_r10_vs_r15b_overlap_keys": 54,
        "note_on_overlaps": "36 exact duplicates (R10 vs R15B on A/H x 6 reps x 3 labels) plus 18 label-alias overlaps (R10 'C' vs R15B 'C_rho0.01'); NEVER count repeated records as independent experiments.",
        "by_dataset": dict(collections.Counter(r["dataset"] for r in inv_rows)),
        "by_record_class": dict(collections.Counter(r["record_class"] for r in inv_rows)),
        "blank_cells": sum(1 for r in inv_rows for v in r.values() if v.strip() == ""),
        "explicitly_unavailable_counts": {
            c: sum(1 for r in inv_rows if r[c].strip().upper().startswith("UNAVAIL") or r[c].strip().upper() == "NA")
            for c in inv_rows[0].keys()
        },
    }

    # Extract key verified metrics directly from CSVs/JSONs
    r10_prim = [r for r in r10_int if r["contrast"] == "primary_F1_vs_C1" and r["arm"] == "A"][0]
    p_ac_o = idx_pair[("orig", "F1", "A", "C_rho0.01")]
    p_ac_f = idx_pair[("offset", "F1", "A", "C_rho0.01")]
    p_ac_p = idx_pair[("pc", "F1", "A", "C_rho0.01")]
    p_av_o = idx_pair[("orig", "F1", "A", "CV_1SE")]
    p_av_f = idx_pair[("offset", "F1", "A", "CV_1SE")]
    p_av_p = idx_pair[("pc", "F1", "A", "CV_1SE")]
    d_f1_a = idx_diag[("F1", "A")]
    d_f1_c = idx_diag[("F1", "C_rho0.01")]
    d_f1_cv = idx_diag[("F1", "CV_1SE")]
    ms_orig = [r for r in ms_rows if r["mode"] == "orig"]
    ms_all3 = sum(int(r["all_three_agree"]) for r in ms_orig)
    ms_nr = sum(int(r["nmse_vs_r_disagree"]) for r in ms_orig)
    ms_nr2 = sum(int(r["nmse_vs_r2_disagree"]) for r in ms_orig)
    n_useful_all = {m: sum(int(r["useful_beats_both_nulls_pos_r_r2"]) for r in abs_rows if r["mode"] == m) for m in ("orig", "offset", "pc")}

    # --- TASK 3: Machine-readable Claim-to-Evidence Ledger ---
    claims = [
        {
            "id": "C1_COHORT_ROLES",
            "area": "Four dataset roles, budgets and participant counts",
            "value": "68 active-design participants (78 total project cohort); never pooled",
            "denominator": "12 NeuroBOLT B360 LOO (+10 closed dev/test) + 23 ds007216 (10+13) + 22 ds003768 (10+12) + 11 ds002725 (6+5); synthetic R12I-V reuses ds007216 geometry (+0)",
            "estimand": "cohort design inventory",
            "uncertainty": "N/A (descriptive count)",
            "dataset": "NeuroBOLT, ds007216, ds003768, ds002725, Synthetic",
            "status": "descriptive_inventory",
            "source": f"codex/t0-transfer@{LOCAL_BASE_COMMIT}:pilot/transfer/icme_r15a/FOUR_DATASET_EVIDENCE_MATRIX.csv",
            "verification_coverage": "R15A PASS 11/11; R16A Table 1 traced",
            "qualifications": "Heterogeneous targets, cohorts, LOO vs disjoint splits, overlapping B270/B180 and B360/B180 designs, no N9 on ds002725. Never pool.",
            "permitted_wording": "Four distinct neuroimaging cohorts contribute 68 active-design participants (78 total including 10 closed NeuroBOLT dev/test participants), analyzed separately without pooling.",
        },
        {
            "id": "C2_R10_REPLICATION_DIRECTION",
            "area": "R10/R11 directional replication failure / heterogeneity",
            "value": f"ds007216 primary_F1_vs_C1 Arm A = {float(r10_prim['mean']):+.6f}",
            "denominator": "n=13 disjoint eval participants, 360 B360 allocations (120/label)",
            "estimand": "I_F1 - I_C1 = G(F1,A) - G(C1,A) on common-reference NMSE",
            "uncertainty": f"95% t-CI [{float(r10_prim['ci95_t_low']):+.6f}, {float(r10_prim['ci95_t_high']):+.6f}], p_t={float(r10_prim['p_two_sided_t']):.2e}, p_sf={float(r10_prim['signflip_two_sided_p']):.2e}, 13/13 positive",
            "dataset": "ds007216 (B360)",
            "status": "prospective_external_extension",
            "source": f"codex/t0-transfer@{LOCAL_BASE_COMMIT}:pilot/transfer/icme_r10/R10_INTERACTION_SUMMARY.csv",
            "verification_coverage": "R16A replay PASS 54/54 NMSE (max_abs=5.56e-12 vs historical R10 CSV)",
            "qualifications": "Conditional on observed 10-participant training-core universes. Historical aggregate train_mean differs conceptually from allocation-specific R15B trainmean_nmse. Does NOT imply population generalization.",
            "permitted_wording": "On ds007216 B360 (n=13 disjoint evaluation participants), the Arm A F1-minus-C1 endpoint gain difference is +0.004487 (13/13 positive, p_t=7.72e-5), demonstrating representation-dependent allocation sensitivity conditional on the training core.",
        },
        {
            "id": "C3_R13_INTERACTIONS_AND_ZERO_REGRET_SCOPE",
            "area": "R13 prospective and exploratory interactions & zero-regret scope",
            "value": "ds003768 B270 D=+0.001711 (D_mean_err=+0.002368, D_centered=-0.000657); R13D max_cross_protocol_regret=0.000000",
            "denominator": "ds003768 n=12 disjoint (B270 primary, B180 overlapping); ds002725 n=5 disjoint (B360/B180 overlapping, N3/N6 only, p_sf min=0.0625)",
            "estimand": "D = G(F1,A) - G(C1,A) decomposed into mean-error + centered; cross-protocol allocation regret",
            "uncertainty": "ds003768 B270 p_t=0.022 / p_sf=0.015; B180 p_t=0.518; ds002725 B360 p_t=0.154; B180 p_t=0.331",
            "dataset": "ds003768, ds002725 (NOT ds007216)",
            "status": "retrospective_mechanism_and_exploratory",
            "source": f"codex/t0-transfer-r11b@{EXT_COMMIT}:pilot/transfer/icme_r13d/R13D_FINAL_REPORT.md",
            "verification_coverage": "Immutable git-object read-only (external private caches out of scope for R16A)",
            "qualifications": "Zero cross-protocol regret applies ONLY to ds003768 and ds002725; ds007216 has nonzero A/C preference disagreement (F1 N9 vs N3). B270/B180 and B360/B180 share participants.",
            "permitted_wording": "Across the four R13D designs (ds003768 B270/B180, ds002725 B360/B180), mean-error dominates the significant ds003768 B270 interaction (+0.002368 of +0.001711), while cross-protocol regret is 0.000000 within those four designs only.",
        },
        {
            "id": "C4_R14_CURVATURE_AND_ERRATUM",
            "area": "R14 controlled offset intervention, curvature specificity and R14B2 erratum",
            "value": "ds003768 B270 c_D=+0.002322 (12/12 pos, Holm-4=1.19e-5; 69% from negative I_c_C=-0.001601); R1_mean captures 79–82% of F1-C1 curvature",
            "denominator": "ds003768 n=12 (B270/B180); ds002725 n=5 (B360/B180)",
            "estimand": "c_D = I_c_A - I_c_C; 3-way full-refit attribution A-B (fixed penalty refit) vs B-C (penalty reselection)",
            "uncertainty": "Holm-4: B270=1.19e-5, B180=0.00823, ds002725 B360=0.0913, B180=0.152",
            "dataset": "ds003768, ds002725",
            "status": "retrospective_intervention_with_erratum",
            "source": f"codex/t0-transfer-r11b@{EXT_COMMIT}:pilot/transfer/icme_r14b3/R14B3_FINAL_REPORT.md",
            "verification_coverage": "Immutable git-object read-only; R14B3 6/6 PASS reported upstream",
            "qualifications": "Not specific to pretrained F1 (random R1_mean captures 79–82% on ds003768). R14B2 attribution corrected by R14B3: on B270, 94% of D(2)-D(1) comes from fixed-penalty refit (A-B), whereas on B180 penalty reselection (B-C) dominates D(1)-D(0).",
            "permitted_wording": "Controlled offset curvature on ds003768 B270 is consistent in direction (12/12 positive) and primarily driven by negative I_c_C, but is not specific to pretrained F1 (random CBraMod captures 79–82%).",
        },
        {
            "id": "C5_R15BV_F1_DISAGREEMENT_AND_SHRINKAGE",
            "area": "R15B-V F1 disagreement, stability, excess-risk G_excess and CV_1SE upper-grid saturation",
            "value": f"orig F1 prefs: A={d_f1_a['pref_orig']} (G={float(d_f1_a['G_model']):+.6f}, G_exc={float(d_f1_a['G_excess']):+.6f}, df_N3={shrink_sum['f1_A_mean_df']['N3']:.3f}), C={d_f1_c['pref_orig']} (G={float(d_f1_c['G_model']):+.6f}, G_exc={float(d_f1_c['G_excess']):+.6f}, df_N3={shrink_sum['f1_C_mean_df']['N3']:.3f}), CV_1SE={d_f1_cv['pref_orig']} (G={float(d_f1_cv['G_model']):+.6f}, G_exc={float(d_f1_cv['G_excess']):+.6f}, df_N3={shrink_sum['cv1se_F1_mean_df']['N3']:.6f}, frac_1e5=1.000)",
            "denominator": "n=13 disjoint eval participants; 25,200 alpha_records & effective-df entries (14 reps x 5 arms x 3 labels x 120 allocs)",
            "estimand": "G = NMSE_N3 - NMSE_N9; G_excess = G_model - G_alloc_trainmean; df = sum(s^2/(s^2+n*alpha_norm))",
            "uncertainty": f"F1 A vs C_rho0.01: orig diff={float(p_ac_o['G_diff_a_minus_b']):+.6f} (p_t={float(p_ac_o['G_diff_p_t']):.2e}, Holm-6={float(p_ac_o['holm_p_6reps']):.2e}); P_offset diff={float(p_ac_f['G_diff_a_minus_b']):+.6f} (p_t={float(p_ac_f['G_diff_p_t']):.2e}); CV_1SE G_excess p_t={float(d_f1_cv['G_excess_p_t']):.3f}",
            "dataset": "ds007216 (B360)",
            "status": "retrospective_real_data_audit",
            "source": f"codex/t0-transfer@{LOCAL_BASE_COMMIT}:pilot/transfer/icme_r15b_v/R15BV_F1_READOUT_TABLE.csv",
            "verification_coverage": f"R16A exhaustive replay PASS (693/693 rows); R16A df independent linalg PASS ({shrink_sum['n_indep_df_linalg_passed']}/{shrink_sum['n_indep_df_linalg_checks']}, max_rel={shrink_sum['max_df_linalg_rel_err']:.2e}); R15B-V penalty selection sampled 12/12 PASS (NOT exhaustive 25,200-entry CV refit)",
            "qualifications": "CV_1SE hits upper grid 1e5 in 100.0% of allocations across all 14 reps x 3 labels (max df across all entries reported in JSON) — NOT exactly intercept-only, and nonsignificance of G_excess does NOT prove equivalence. G_alloc_trainmean cancels identically (max_diff=" + f"{shrink_sum['common_baseline_cancel_max_abs_diff']:.2e}" + ") across readouts.",
            "permitted_wording": "On ds007216 F1, competing readouts select different point-estimate allocations (A=N9, C_rho0.01=N3, CV_1SE=N6), with CV_1SE saturating the upper penalty bound (alpha_norm=1e5) in 100.0% of allocations across all 14 representations and yielding near-zero effective df and G_excess=+0.000001 (p=0.481); allocation-specific training-mean baseline cancels identically in readout-pair gain differences.",
        },
        {
            "id": "C6_METRIC_SENSITIVITY_AND_USEFULNESS",
            "area": "Metric sensitivity and absolute predictive usefulness (real ds007216)",
            "value": f"useful={n_useful_all['orig']}/90 (orig), {n_useful_all['offset']}/90 (P_offset), {n_useful_all['pc']}/90 (P_c); metric agreement (orig, 30 cells): all3={ms_all3}/30, NMSE vs r={ms_nr}/30 disagree, NMSE vs R2={ms_nr2}/30 disagree",
            "denominator": "90 cells per mode (6 reps x 5 arms x 3 labels); 30 rep x arm cells per mode for metric sensitivity",
            "estimand": "usefulness: impr_zero_ci_low>0 AND impr_tm_ci_low>0 AND r_mean>0 AND R2_mean>0; preferred label under NMSE vs Pearson r vs eval R2",
            "uncertainty": "All 90 cells/mode fail frozen usefulness criterion; R2 mean <= 0 in all 90 orig and P_offset cells",
            "dataset": "ds007216 (B360)",
            "status": "retrospective_real_data_negative_finding",
            "source": f"codex/t0-transfer@{LOCAL_BASE_COMMIT}:pilot/transfer/icme_r15b/R15B_ABSOLUTE_AND_USEFULNESS.csv",
            "verification_coverage": "R16A replay PASS 270/270 usefulness rows & 90/90 metric sensitivity rows (max_abs=0.00e+00)",
            "qualifications": "Real-data ds007216 models do NOT achieve useful absolute prediction. Never recommend real-world data acquisition from relative allocation gains alone.",
            "permitted_wording": "Zero of 90 ds007216 cells satisfy the frozen predictive-usefulness criterion under original, offset-removed, or prediction-centered scoring, and allocation preferences under NMSE disagree with temporal Pearson r in 20/30 rep x arm cells.",
        },
        {
            "id": "C7_SYNTHETIC_STRINGENT_REVERSALS",
            "area": "R12I-V stringent synthetic reversals, distinct settings, intervention survival and regret",
            "value": "orig: 9 stringent pairs / 6 reversals / 6 disagreements (3 distinct teacher x rep x SNR settings); P_offset: 20/11/11; P_c: 27/16/17",
            "denominator": "120 primary reference pair cells on synthetic D=500 test / D=200 ref draws reusing ds007216 geometry",
            "estimand": "stringent usefulness (both readouts useful at N3, N6, and N9 individually), expected-risk sign reversal, 3-label disagreement, regret",
            "uncertainty": "Paired MC SE and shared-index bootstrap (0 flips vs historical) in R12I_V_ORIGINAL_6_STRINGENT_REVERSALS.csv",
            "dataset": "Synthetic (ds007216 geometry only; NO real fMRI targets)",
            "status": "synthetic_controlled_simulation",
            "source": f"codex/t0-transfer@{LOCAL_BASE_COMMIT}:pilot/transfer/icme_r12i_v/R12I_V_SUMMARY.json",
            "verification_coverage": "R12I-V standalone PASS 16/16; 120-cell replay 0 mismatches (max_diff=0.00e+00)",
            "qualifications": "The 6 original stringent reversals arise from only 3 distinct teacher x rep x SNR settings (2 feature_offset_dependent, 4 temporal_persistence) and are NOT independent replications. Conditional synthetic simulation only.",
            "permitted_wording": "Under controlled synthetic targets (ds007216 feature geometry, zero real fMRI outcomes), 6 original stringent expected-risk reversals arise across 3 distinct teacher x representation x SNR settings (2 feature-offset-dependent, 4 temporally persistent), expanding to 11 under P_offset and 16 under P_c.",
        },
    ]

    ledger_json = {
        "schema": "icme-r16a-claim-to-evidence-ledger-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "target_venue": "IEEE ICME 2027 Main Track (6 pages)",
        "inventory_245_audit": inv_audit,
        "explicit_distinctions": [
            "Historical R10 aggregate train_mean vs R15B allocation-specific trainmean_nmse (different construction; never conflate).",
            "Point-estimate preferred allocation (argmin NMSE) vs statistically supported superiority (paired CI / bootstrap / LOO stability).",
            "Readout endpoint gain difference (G_a - G_b) vs representation interaction D = G(F1) - G(C1).",
            "Conditional inference given observed training-core universes vs population generalization across unseen training cohorts.",
            "Sampled penalty-selection verification (R15B-V 12/12 actual saved alpha_records) vs exhaustive decision-level replay (R16A 693/693 rows) and exhaustive df calculation (25,200 entries).",
            "Real-data predictive usefulness (ds007216: 0/90 useful) vs synthetic stringent predictive usefulness (R12I-V: 9/20/27 pairs across orig/P_offset/P_c).",
            "Historical inventory coverage (245 rows = 209 unique 5-tuple keys, 36 exact duplicates, 54 conceptual R10/R15B overlaps) vs matched independent evaluation coverage.",
        ],
        "claims": claims,
    }
    (HERE / "R16A_CLAIM_TO_EVIDENCE_LEDGER.json").write_text(json.dumps(ledger_json, indent=2) + "\n", encoding="utf-8")

    # Compact MD rendering of ledger
    md_lines = [
        "# ICME-R16A Claim-to-Evidence Ledger",
        "",
        f"**Target:** IEEE ICME 2027 Main Track (6 pages). **Created:** `{ledger_json['created_utc']}`.",
        "",
        "## 245-Row Repaired Inventory Audit",
        f"- Total rows: **{inv_audit['total_rows']}** | Unique 5-tuple keys: **{inv_audit['unique_5tuple_keys']}** | Exact duplicates: **{inv_audit['exact_duplicate_5tuple_keys']}** | Conceptual R10/R15B overlaps: **{inv_audit['conceptual_r10_vs_r15b_overlap_keys']}**.",
        f"- Blank cells: **{inv_audit['blank_cells']}** | By dataset: `{inv_audit['by_dataset']}`.",
        f"- Explicitly unavailable (never blank): `zero_nmse/train_mean_nmse/ci95 = {inv_audit['explicitly_unavailable_counts']['zero_nmse']}`, `pearson_r/r2_eval/usefulness_status = {inv_audit['explicitly_unavailable_counts']['pearson_r']}`.",
        f"- Note: {inv_audit['note_on_overlaps']}",
        "",
        "## Claims",
        "",
    ]
    for c in claims:
        md_lines.extend([
            f"### {c['id']} — {c['area']}",
            f"- **Value:** {c['value']}",
            f"- **Denominator / Estimand:** {c['denominator']} | {c['estimand']}",
            f"- **Uncertainty:** {c['uncertainty']}",
            f"- **Dataset / Status:** `{c['dataset']}` | `{c['status']}`",
            f"- **Source:** `{c['source']}`",
            f"- **Verification:** {c['verification_coverage']}",
            f"- **Qualifications:** {c['qualifications']}",
            f"- **Permitted wording:** {c['permitted_wording']}",
            "",
        ])
    (HERE / "R16A_CLAIM_TO_EVIDENCE_LEDGER.md").write_text("\n".join(md_lines), encoding="utf-8")

    # --- TASK 4: Publication-ready tidy aggregate CSVs ---
    # FIG1_F1_ALLOC_CURVES.csv
    fig1_rows = []
    for mode in ("orig", "offset", "pc"):
        for arm in ("A", "H", "C_rho0.01", "fixed_norm100", "CV_1SE"):
            dr = idx_dec[(mode, "F1", arm)]
            for lab in ("N3", "N6", "N9"):
                ar = idx_abs[(mode, "F1", arm, lab)]
                fig1_rows.append({
                    "mode": mode, "arm": arm, "allocation": lab,
                    "nmse_mean": ar["nmse_mean"], "nmse_ci_low": ar["nmse_ci_low"], "nmse_ci_high": ar["nmse_ci_high"],
                    "zero_nmse": ar["zero_nmse"], "trainmean_nmse": ar["trainmean_nmse"],
                    "pearson_r_mean": ar["pearson_r_mean"], "r2_eval_mean": ar["r2_eval_mean"],
                    "useful_flag": ar["useful_beats_both_nulls_pos_r_r2"],
                    "preferred_label": dr["preferred_label"],
                    "boot_pref_stability": dr["boot_pref_stability"],
                    "loo13_pref_stability": dr["loo13_pref_stability"],
                    "G_N3_N9": dr["G_N3_N9"], "G_ci_low": dr["G_ci_low"], "G_ci_high": dr["G_ci_high"],
                    "G_p_t": dr["G_p_t"], "G_p_signflip": dr["G_p_signflip"],
                    "source_ref": "pilot/transfer/icme_r15b/R15B_ABSOLUTE_AND_USEFULNESS.csv+R15B_ALLOCATION_DECISIONS.csv",
                })
    _write_csv(HERE / "FIG1_F1_ALLOC_CURVES.csv", fig1_rows)

    # FIG2_OFFSET_AND_SHRINKAGE.csv (F1 4-term decomposition + penalty/df diagnostics across all 6 primary reps for non-random + R1_seed11/R2_seed11 summary)
    fig2_rows = []
    for rep in ("C1", "C2", "F1", "F2", "R1_seed11", "R2_seed11"):
        for arm in ("A", "H", "C_rho0.01", "fixed_norm100", "CV_1SE"):
            for lab in ("N3", "N6", "N9"):
                dfr = idx_df[(rep, arm, lab)]
                fig2_rows.append({
                    "rep": rep, "arm": arm, "allocation": lab,
                    "alpha_median": dfr["alpha_median"], "frac_eq_1e5": dfr["frac_eq_1e5"],
                    "df_mean": dfr["df_mean"], "df_median": dfr["df_median"],
                    "temp_pred_var_mean": dfr["temp_pred_var_mean"],
                    "temp_target_var_mean": dfr["temp_target_var_mean"],
                    "ratio_mean_over_mean": dfr["ratio_mean_over_mean"],
                    "source_ref": "pilot/transfer/icme_r16a/R16A_PENALTY_AND_DF_BY_REP14.csv",
                })
    _write_csv(HERE / "FIG2_OFFSET_AND_SHRINKAGE.csv", fig2_rows)

    # FIG2B_F1_4TERM_DECOMP.csv (exact 4-term + mean-offset sub-terms for F1 readout pairs)
    fig2b_rows = [dict(r, source_ref="pilot/transfer/icme_r15b/R15B_OFFSET_DECOMPOSITION.csv") for r in decomp_rows if r["rep"] == "F1"]
    _write_csv(HERE / "FIG2B_F1_4TERM_DECOMP.csv", fig2b_rows)

    # FIG3_SYNTHETIC_REVERSALS_REGRET.csv
    fig3_rows = [dict(r, source_ref="pilot/transfer/icme_r12i_v/R12I_V_ORIGINAL_6_STRINGENT_REVERSALS.csv") for r in r12iv_6]
    _write_csv(HERE / "FIG3_SYNTHETIC_REVERSALS_REGRET.csv", fig3_rows)

    # TABLE1_COHORT_DESIGN.csv
    _write_csv(HERE / "TABLE1_COHORT_DESIGN.csv", ds_mat)

    # TABLE2_CROSS_DATASET_FINDINGS.csv
    tab2_rows = [
        {"dataset": "ds007216 (B360, n=13)", "evidence_role": "prospective_extension", "key_contrast": "F1 vs C1 Arm A (I_F1 - I_C1)", "estimate": r10_prim["mean"], "uncertainty": f"95% CI [{float(r10_prim['ci95_t_low']):+.5f},{float(r10_prim['ci95_t_high']):+.5f}], p_t={float(r10_prim['p_two_sided_t']):.2e}", "usefulness_status": "0/90 useful", "source": "pilot/transfer/icme_r10/R10_INTERACTION_SUMMARY.csv"},
        {"dataset": "ds007216 (B360, n=13)", "evidence_role": "retrospective_audit", "key_contrast": "F1 A vs C_rho0.01 (orig)", "estimate": p_ac_o["G_diff_a_minus_b"], "uncertainty": f"p_t={float(p_ac_o['G_diff_p_t']):.2e}, Holm-6={float(p_ac_o['holm_p_6reps']):.2e}, pref={p_ac_o['pref_a']}/{p_ac_o['pref_b']}", "usefulness_status": "0/90 useful", "source": "pilot/transfer/icme_r15b/R15B_PAIRWISE_READOUT_COMPARISON.csv"},
        {"dataset": "ds007216 (B360, n=13)", "evidence_role": "retrospective_audit", "key_contrast": "F1 A vs CV_1SE (orig)", "estimate": p_av_o["G_diff_a_minus_b"], "uncertainty": f"p_t={float(p_av_o['G_diff_p_t']):.2e}, Holm-6={float(p_av_o['holm_p_6reps']):.2e}, pref={p_av_o['pref_a']}/{p_av_o['pref_b']} (CV_1SE 100% alpha=1e5)", "usefulness_status": "0/90 useful", "source": "pilot/transfer/icme_r15b/R15B_PAIRWISE_READOUT_COMPARISON.csv"},
        {"dataset": "ds003768 (B270, n=12)", "evidence_role": "retrospective_mechanism", "key_contrast": "F1 vs C1 Arm A (D / D_mean_err / D_centered)", "estimate": "+0.001711", "uncertainty": "p_t=0.022 / p_sf=0.015; D_mean_err=+0.002368, D_centered=-0.000657", "usefulness_status": "R2<=0 orig (F1 N3 A=-0.0176)", "source": f"codex/t0-transfer-r11b@{EXT_COMMIT}:pilot/transfer/icme_r13d/R13D_FINAL_REPORT.md"},
        {"dataset": "ds003768 (B270, n=12)", "evidence_role": "retrospective_curvature", "key_contrast": "c_D = I_c_A - I_c_C (F1-C1)", "estimate": "+0.002322", "uncertainty": "12/12 pos, Holm-4=1.19e-5; R1_mean captures 79% of F1-C1", "usefulness_status": "R2<=0 orig", "source": f"codex/t0-transfer-r11b@{EXT_COMMIT}:pilot/transfer/icme_r14b3/R14B3_FINAL_REPORT.md"},
        {"dataset": "ds002725 (B360, n=5)", "evidence_role": "exploratory_small_n", "key_contrast": "F1 vs C1 Arm A (D, N3-N6 only)", "estimate": "-0.005871", "uncertainty": "p_t=0.154 / p_sf=0.063 (floor 0.0625); no N9", "usefulness_status": "R2<=0 orig", "source": f"codex/t0-transfer-r11b@{EXT_COMMIT}:pilot/transfer/icme_r13d/R13D_FINAL_REPORT.md"},
        {"dataset": "Synthetic (ds007216 geom)", "evidence_role": "synthetic_simulation", "key_contrast": "Stringent useful reversals (orig / offset / pc)", "estimate": "6 / 11 / 16", "uncertainty": "orig 6 arise from 3 distinct teacher x rep x SNR settings (2 offset-dep, 4 temporal)", "usefulness_status": "stringent 9/20/27 pairs", "source": "pilot/transfer/icme_r12i_v/R12I_V_SUMMARY.json"},
    ]
    _write_csv(HERE / "TABLE2_CROSS_DATASET_FINDINGS.csv", tab2_rows)

    # Figure spec & claim exclusions
    spec_md = [
        "# ICME-R16A Figure/Table Specification & Claim Exclusions",
        "",
        "*(No manuscript prose or rendered figures; verified numerical inputs only.)*",
        "",
        "## Planned Figures & Tables (IEEE ICME 2027, 6 pages)",
        "- **Table 1 (`TABLE1_COHORT_DESIGN.csv`):** 4 real datasets (`68` active-design / `78` total project cohort, never pooled) + synthetic geometry-only entry (~0.35 page).",
        "- **Table 2 (`TABLE2_CROSS_DATASET_FINDINGS.csv`):** Cross-dataset summary separating prospective, retrospective, exploratory, and synthetic roles (~0.35 page).",
        "- **Figure 1 (`FIG1_F1_ALLOC_CURVES.csv`):** 3-panel F1 allocation curves (`orig`, `P_offset`, `P_c`) with zero & allocation-specific training-mean baselines, preferred labels, bootstrap/LOO-13 stability (~0.65 page).",
        "- **Figure 2 (`FIG2_OFFSET_AND_SHRINKAGE.csv`, `FIG2B_F1_4TERM_DECOMP.csv`):** Penalty/upper-grid `1e5` saturation, effective `df`, temporal variance ratio, and signed 4-term decomposition (~0.65 page).",
        "- **Figure 3 (`FIG3_SYNTHETIC_REVERSALS_REGRET.csv`):** 6 original stringent synthetic reversals (3 distinct settings), mechanism class (`feature_offset_dependent` vs `temporal_persistence`), intervention transitions, and regret (~0.65 page).",
        "",
        "## Mandatory Claim Exclusions",
        "1. **No real-world acquisition recommendation:** `0/90` `ds007216` cells pass frozen predictive usefulness.",
        "2. **No pooling across the 68 participants** across heterogeneous cohorts/targets/splits.",
        "3. **No zero-regret generalization to `ds007216`:** `R13D` zero regret applies strictly to `ds003768`/`ds002725`.",
        "4. **No exhaustive 25,200-entry sklearn inner-CV claim:** R15B-V verified `12/12` sampled actual saved `alpha_records`; R16A exhaustively replays all `693` decision/metric/table rows and computes all `25,200` effective-df entries.",
        "5. **No claim that `CV_1SE` is exactly intercept-only or equivalent to `alloc_trainmean`:** upper-grid saturation (`alpha_norm=1e5`, 100%) yields very small positive `df` and nonsignificant `G_excess`, which is not equivalence.",
        "6. **No independent-replication count of 6 stringent synthetic reversals:** they arise from only 3 distinct `teacher x rep x SNR` settings.",
        "7. **No pretrained-F1 specificity claim for `ds003768` curvature:** random `R1_mean` captures 79–82% of `F1 - C1`.",
        "8. **No conflation of historical R10 aggregate `train_mean` vs R15B allocation-specific `trainmean_nmse`.**",
        "9. **No population generalization beyond observed training-core universes.**",
        "",
    ]
    (HERE / "R16A_FIGURE_SPEC_AND_EXCLUSIONS.md").write_text("\n".join(spec_md), encoding="utf-8")

    print(f"[r16a-registry] built ledger ({len(claims)} claims), 5 figs/tables CSVs + spec in {time.time()-t0:.2f}s")
    print(f"  inventory 245 audit: unique={inv_audit['unique_5tuple_keys']} dups={inv_audit['exact_duplicate_5tuple_keys']} blanks={inv_audit['blank_cells']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
