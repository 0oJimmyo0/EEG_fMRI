#!/usr/bin/env python3
"""ICME-R16B Tasks 0, 1 & 5: Freeze publication contract, correct source labels
(additive erratum to R16A TABLE2/TABLE1), extract verified D(gamma) curve for
ds003768 B270 from immutable git object, and emit booktabs-compatible LaTeX
tables + corrected source CSVs.

Preserves ALL R16A and earlier artifacts byte-identically.
"""
from __future__ import annotations

import csv
import hashlib
import json
import pathlib
import subprocess
import time
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
R16A = WT / "pilot/transfer/icme_r16a"
R15B = WT / "pilot/transfer/icme_r15b"
R15BV = WT / "pilot/transfer/icme_r15b_v"
R12IV = WT / "pilot/transfer/icme_r12i_v"
R10 = WT / "pilot/transfer/icme_r10"
EXT_REF = "47f8bbe467dbe1e321363976159354eef9cc1f6d"
LOCAL_R16A = "6e4f2f9910a4063c2dc3766b111adcb6c79ba087"


def _sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _git_show_json(path: str) -> dict[str, Any]:
    raw = subprocess.check_output(["git", "show", f"{EXT_REF}:{path}"], cwd=str(WT), text=True)
    return json.loads(raw)


def _read_csv(p: pathlib.Path) -> list[dict[str, str]]:
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    t0 = time.time()

    # 1. Extract exact D(gamma) curve for ds003768_B270 fixed_eval_only from immutable R14B JSON
    r14b = _git_show_json("pilot/transfer/icme_r14b/results/r14b_feature_shift_summary.json")
    fx = r14b["datasets"]["ds003768_B270"]["fixed_eval_only"]
    d_gamma_rows = []
    for g in r14b["gammas"]:
        gk = str(float(g))
        ent = fx["trajectory"][gk]
        d = ent["D"]
        d_gamma_rows.append({
            "dataset": "ds003768",
            "budget": "B270",
            "mode": "fixed_eval_only",
            "gamma": float(g),
            "D_mean": float(d["mean"]),
            "D_ci95_low": float(d["ci95_low"]),
            "D_ci95_high": float(d["ci95_high"]),
            "D_t_p": float(d["t_p"]),
            "D_sf_p": float(d["sf_p"]),
            "D_mean_e": float(ent["D_mean_e"]),
            "D_mean_a": float(ent["D_mean_a"]),
            "D_var_e": float(ent["D_var_e"]),
            "D_cov_a": float(ent["D_cov_a"]),
            "F1_N3_A_nmse": float(ent["F1_N3_A_nmse"]),
            "F1_N3_A_r": float(ent["F1_N3_A_r"]),
            "F1_N3_A_r2": float(ent["F1_N3_A_r2"]),
            "source_ref": f"codex/t0-transfer-r11b@{EXT_REF}:pilot/transfer/icme_r14b/results/r14b_feature_shift_summary.json",
        })
    _write_csv(HERE / "R16B_DS003768_B270_D_GAMMA.csv", d_gamma_rows)

    # 2. Extract exact R13B/R13D/R14B3 values for corrected Table 2
    r13d_mc = _git_show_json("pilot/transfer/icme_r13d/results/r13d_tasks1_2_mean_and_centering.json")
    r10_int = _read_csv(R10 / "R10_INTERACTION_SUMMARY.csv")
    r10_prim = [r for r in r10_int if r["contrast"] == "primary_F1_vs_C1" and r["arm"] == "A"][0]
    r15b_pair = _read_csv(R15B / "R15B_PAIRWISE_READOUT_COMPARISON.csv")
    p_ac_o = [r for r in r15b_pair if r["mode"] == "orig" and r["rep"] == "F1" and r["arm_a"] == "A" and r["arm_b"] == "C_rho0.01"][0]
    p_av_o = [r for r in r15b_pair if r["mode"] == "orig" and r["rep"] == "F1" and r["arm_a"] == "A" and r["arm_b"] == "CV_1SE"][0]
    r15b_dec = _read_csv(R15B / "R15B_ALLOCATION_DECISIONS.csv")
    d_f1_a = [r for r in r15b_dec if r["mode"] == "orig" and r["rep"] == "F1" and r["arm"] == "A"][0]
    d_f1_c = [r for r in r15b_dec if r["mode"] == "orig" and r["rep"] == "F1" and r["arm"] == "C_rho0.01"][0]
    r12iv_sum = json.loads((R12IV / "R12I_V_SUMMARY.json").read_text())

    # 3. Task 1: Corrected TABLE1_COHORT_DESIGN_CORRECTED.csv
    tab1_rows = [
        {
            "dataset": "NeuroBOLT (VU rest)",
            "evidence_role": "Historical discovery (LOO)",
            "train_eval_n": "12 LOO (+10 closed dev/test = 22 total)",
            "budget_alloc": "B360; N3/N6/N9",
            "readouts_hist": "A, H, C (rho=0.01)",
            "readouts_r15b": "N/A (not in R15B)",
            "exposure_status": "dev5 closed; locked test5 EXPOSED/closed",
            "target_notes": "DiFuMo-64, TR 2.1s, 16s windows; do not pool",
        },
        {
            "dataset": "ds007216 (ES v1.2.0)",
            "evidence_role": "Prospective ext. (R10) + retro audit (R11/R15B/B-V)",
            "train_eval_n": "10 train core / 13 disjoint eval (23 total)",
            "budget_alloc": "B360; N3/N6/N9",
            "readouts_hist": "A, H, C (R10) + rho sweep (R11)",
            "readouts_r15b": "A, H, C_rho0.01, fixed_norm100, CV_1SE",
            "exposure_status": "eval13 exposed (R10+); conditional on core10",
            "target_notes": "Quasi-rest, 33-col nuisance resid.; 0/90 useful",
        },
        {
            "dataset": "ds003768 (rest run2)",
            "evidence_role": "Prospective primary B270 (R13B) + retro mech. (R13D/R14)",
            "train_eval_n": "10 train core / 12 disjoint eval (22 total)",
            "budget_alloc": "B270 primary; B180 overlapping; N3/N6/N9",
            "readouts_hist": "A, H, C (rho=0.01), R100",
            "readouts_r15b": "N/A (ext. branch only)",
            "exposure_status": "B270/B180 share eval12 (not independent)",
            "target_notes": "Rest run2, SSP2 EEG arm; R2<=0 orig",
        },
        {
            "dataset": "ds002725 (music)",
            "evidence_role": "Exploratory small-n (R13B/R13D/R14)",
            "train_eval_n": "6 train core / 5 disjoint eval (11 total)",
            "budget_alloc": "B360; B180 overlapping; N3/N6 only (no N9)",
            "readouts_hist": "A, H, C (rho=0.01), R100",
            "readouts_r15b": "N/A (ext. branch only)",
            "exposure_status": "B360/B180 share eval5; p_sf min=0.0625",
            "target_notes": "Classical music, pseudo-rand trials; no N9",
        },
        {
            "dataset": "Synthetic (R12H/I/I-V)",
            "evidence_role": "Controlled synthetic simulation (no real fMRI)",
            "train_eval_n": "0 new participants (reuses ds007216 geom.)",
            "budget_alloc": "B360 manifests; N3/N6/N9; D=500 test/200 ref",
            "readouts_hist": "A, H, C_rho0.01, fixed_norm100, CV_1SE",
            "readouts_r15b": "N/A (synthetic)",
            "exposure_status": "Synthetic AR(1) RMS-1 targets only",
            "target_notes": "Global shared norm; 3 distinct stringent settings",
        },
    ]
    _write_csv(HERE / "TABLE1_COHORT_DESIGN_CORRECTED.csv", tab1_rows)

    # 4. Task 1: Corrected TABLE2_CROSS_DATASET_FINDINGS_CORRECTED.csv
    # Exact R13B primary & secondary + R11 NeuroBOLT/ds007216 + R15B/B-V + R12I-V
    tab2_rows = [
        {
            "dataset_budget": "NeuroBOLT B360",
            "status_role": "Historical discovery (LOO, n=12)",
            "estimand": "I_A(F1-C1) / I_C(F1-C1)",
            "estimate": "-0.011639 / -0.003929",
            "uncertainty": "Public aggregate only (R11 comparison)",
            "direction_note": "Negative (opposite to R10 Arm A)",
            "source_ref": "pilot/transfer/icme_r11/FINAL_R11_REPORT.md",
        },
        {
            "dataset_budget": "ds007216 B360",
            "status_role": "Prospective ext. (R10, n=13)",
            "estimand": "I_A(F1-C1) = G_A(F1) - G_A(C1)",
            "estimate": f"{float(r10_prim['mean']):+.6f}",
            "uncertainty": f"95% CI [{float(r10_prim['ci95_t_low']):+.6f}, {float(r10_prim['ci95_t_high']):+.6f}], p_t={float(r10_prim['p_two_sided_t']):.2e}",
            "direction_note": "13/13 pos; failed dir. repl. vs NeuroBOLT",
            "source_ref": "pilot/transfer/icme_r10/R10_INTERACTION_SUMMARY.csv",
        },
        {
            "dataset_budget": "ds007216 B360",
            "status_role": "Retro audit (R11, n=13)",
            "estimand": "D = I_A(F1-C1) - I_C(F1-C1)",
            "estimate": "+0.008403",
            "uncertainty": "95% CI [+0.005530, +0.011275], p_t=3.54e-5, p_sf=2.44e-4",
            "direction_note": "13/13 pos; I_C=-0.003916 (rho=0.01)",
            "source_ref": "pilot/transfer/icme_r11/FINAL_R11_REPORT.md",
        },
        {
            "dataset_budget": "ds007216 B360",
            "status_role": "Retro audit (R15B/B-V, n=13)",
            "estimand": "F1 G_A - G_C (orig) / G_A - G_CV1SE",
            "estimate": f"{float(p_ac_o['G_diff_a_minus_b']):+.6f} / {float(p_av_o['G_diff_a_minus_b']):+.6f}",
            "uncertainty": f"Holm-6={float(p_ac_o['holm_p_6reps']):.2e} / {float(p_av_o['holm_p_6reps']):.2e}",
            "direction_note": f"Prefs A={d_f1_a['preferred_label']}, C={d_f1_c['preferred_label']}, CV1SE=N6 (100% 1e5); 0/90 useful",
            "source_ref": "pilot/transfer/icme_r15b/R15B_PAIRWISE_READOUT_COMPARISON.csv",
        },
        {
            "dataset_budget": "ds003768 B270",
            "status_role": "Prospective primary (R13B, n=12)",
            "estimand": "D = [G_A(F1)-G_A(C1)] - [G_C(F1)-G_C(C1)]",
            "estimate": "+0.001711",
            "uncertainty": "95% CI [+0.000298, +0.003124], p_t=0.0220, p_sf=0.0146",
            "direction_note": "9/12 pos, LOO 12/12; shifted ctrls also +D; R2<=0",
            "source_ref": f"codex/t0-transfer-r11b@{EXT_REF}:pilot/transfer/icme_r13b/R13B_FINAL_REPORT.md",
        },
        {
            "dataset_budget": "ds003768 B270",
            "status_role": "Retro mechanism (R13D/R14B3, n=12)",
            "estimand": "D_mean_err / D_centered / c_D",
            "estimate": "+0.002368 / -0.000657 / +0.002322",
            "uncertainty": "c_D Holm-4=1.19e-5 (12/12 pos); R1_mean 79% of F1-C1",
            "direction_note": "Not F1-specific; 69% c_D from neg I_c_C",
            "source_ref": f"codex/t0-transfer-r11b@{EXT_REF}:pilot/transfer/icme_r14b3/R14B3_FINAL_REPORT.md",
        },
        {
            "dataset_budget": "ds003768 B180",
            "status_role": "Secondary overlapping (R13B, n=12)",
            "estimand": "D = [G_A(F1)-G_A(C1)] - [G_C(F1)-G_C(C1)]",
            "estimate": "-0.000607",
            "uncertainty": "95% CI [-0.002606, +0.001392], p_t=0.5178, p_sf=0.6084",
            "direction_note": "Null/reversed; shares eval12 with B270",
            "source_ref": f"codex/t0-transfer-r11b@{EXT_REF}:pilot/transfer/icme_r13b/R13B_FINAL_REPORT.md",
        },
        {
            "dataset_budget": "ds002725 B360",
            "status_role": "Exploratory small-n (R13B, n=5, N3-N6)",
            "estimand": "D = [G_A(F1)-G_A(C1)] - [G_C(F1)-G_C(C1)]",
            "estimate": "-0.005871",
            "uncertainty": "p_t=0.1542, exact sign-flip p=0.0625 (floor)",
            "direction_note": "5/5 neg; no N9; exploratory only",
            "source_ref": f"codex/t0-transfer-r11b@{EXT_REF}:pilot/transfer/icme_r13b/R13B_FINAL_REPORT.md",
        },
        {
            "dataset_budget": "ds002725 B180",
            "status_role": "Exploratory small-n (R13B, n=5, N3-N6)",
            "estimand": "D = [G_A(F1)-G_A(C1)] - [G_C(F1)-G_C(C1)]",
            "estimate": "+0.005404",
            "uncertainty": "p_t=0.3314, exact sign-flip p=0.3125",
            "direction_note": "4/5 pos; shares eval5 with B360; no N9",
            "source_ref": f"codex/t0-transfer-r11b@{EXT_REF}:pilot/transfer/icme_r13b/R13B_FINAL_REPORT.md",
        },
        {
            "dataset_budget": "Synthetic B360",
            "status_role": "Controlled simulation (R12I-V)",
            "estimand": "Stringent pairs / reversals (orig / off / pc)",
            "estimate": "9/6 ; 20/11 ; 27/16",
            "uncertainty": "orig 6 from 3 distinct teacher x rep x SNR settings",
            "direction_note": "2 offset-dep, 4 temporal; zero real fMRI",
            "source_ref": "pilot/transfer/icme_r12i_v/R12I_V_SUMMARY.json",
        },
    ]
    _write_csv(HERE / "TABLE2_CROSS_DATASET_FINDINGS_CORRECTED.csv", tab2_rows)

    # 5. Booktabs-compatible LaTeX tables
    def _tex_esc(s: str) -> str:
        return (s.replace("\\", "\\textbackslash{}")
                 .replace("_", "\\_")
                 .replace("%", "\\%")
                 .replace("&", "\\&")
                 .replace("#", "\\#"))

    t1_tex = [
        "% ICME-R16B Table 1 (booktabs-compatible; IEEE ICME 2027)",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Cohort structure, train/evaluation design, budgets, readout coverage, and evidence roles. Cohorts are analyzed strictly separately and never pooled (68 active-design participants; 78 total including 10 closed NeuroBOLT dev/test participants).}",
        "\\label{tab:cohorts}",
        "\\footnotesize",
        "\\begin{tabular}{@{}p{2.3cm}p{2.9cm}p{2.7cm}p{2.4cm}p{2.9cm}p{3.0cm}@{}}",
        "\\toprule",
        "Dataset & Evidence Role & Train / Eval $n$ & Budget / Labels & Readouts (Hist. / R15B) & Exposure / Notes \\\\",
        "\\midrule",
    ]
    for r in tab1_rows:
        t1_tex.append(
            f"{_tex_esc(r['dataset'])} & {_tex_esc(r['evidence_role'])} & {_tex_esc(r['train_eval_n'])} & "
            f"{_tex_esc(r['budget_alloc'])} & {_tex_esc(r['readouts_hist'])} / {_tex_esc(r['readouts_r15b'])} & "
            f"{_tex_esc(r['exposure_status'])} \\\\"
        )
    t1_tex.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    (HERE / "TABLE1_COHORT_DESIGN.tex").write_text("\n".join(t1_tex), encoding="utf-8")

    t2_tex = [
        "% ICME-R16B Table 2 (booktabs-compatible; IEEE ICME 2027)",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Cross-dataset supervision-allocation findings distinguishing prospective primary tests, retrospective audits, overlapping secondary budgets, exploratory small-$n$ cohorts, and synthetic controls. $G = \\mathrm{NMSE}(N_3) - \\mathrm{NMSE}(N_9)$ (positive favors $N_9$); $I_r = G_r(F_1) - G_r(C_1)$; $D = [G_A(F_1) - G_A(C_1)] - [G_C(F_1) - G_C(C_1)]$.}",
        "\\label{tab:findings}",
        "\\footnotesize",
        "\\begin{tabular}{@{}p{2.1cm}p{2.8cm}p{3.0cm}p{2.3cm}p{3.2cm}p{2.8cm}@{}}",
        "\\toprule",
        "Dataset / Budget & Role / Status & Estimand & Estimate & Uncertainty & Direction / Caveat \\\\",
        "\\midrule",
    ]
    for r in tab2_rows:
        t2_tex.append(
            f"{_tex_esc(r['dataset_budget'])} & {_tex_esc(r['status_role'])} & {_tex_esc(r['estimand'])} & "
            f"{_tex_esc(r['estimate'])} & {_tex_esc(r['uncertainty'])} & {_tex_esc(r['direction_note'])} \\\\"
        )
    t2_tex.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    (HERE / "TABLE2_CROSS_DATASET_FINDINGS.tex").write_text("\n".join(t2_tex), encoding="utf-8")

    # Compact combined alternative for tight 6-page layout
    tcomb_tex = [
        "% ICME-R16B Compact Combined Table Alternative (single-column/compact 2-col)",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Compact summary of headline real-data and synthetic allocation contrasts (see Tables~\\ref{tab:cohorts}--\\ref{tab:findings} for full protocol details). $D = [G_A(F_1)-G_A(C_1)]-[G_C(F_1)-G_C(C_1)]$.}",
        "\\label{tab:compact_summary}",
        "\\scriptsize",
        "\\begin{tabular}{@{}llrrl@{}}",
        "\\toprule",
        "Dataset ($n$) & Contrast (Role) & Est. & $p$ / $p_{\\text{sf}}$ & Caveat \\\\",
        "\\midrule",
        "NeuroBOLT (12) & $I_A$ (hist. LOO) & $-0.0116$ & agg. & opp. to R10 \\\\",
        "ds007216 (13) & $I_A$ (R10 prosp.) & $+0.0045$ & $7.7\\text{e-}5$ & 0/90 useful \\\\",
        "ds007216 (13) & $D$ (R11 retro) & $+0.0084$ & $3.5\\text{e-}5$ & $I_C=-0.0039$ \\\\",
        "ds003768 B270 (12) & $D$ (R13B prosp.) & $+0.0017$ & $0.022 / 0.015$ & ctrls also $+D$ \\\\",
        "ds003768 B180 (12) & $D$ (sec. overlap) & $-0.0006$ & $0.518 / 0.608$ & null/rev. \\\\",
        "ds002725 B360 (5) & $D$ (expl. N3--N6) & $-0.0059$ & $0.154 / 0.0625$ & floor $p_{\\text{sf}}$ \\\\",
        "ds002725 B180 (5) & $D$ (expl. N3--N6) & $+0.0054$ & $0.331 / 0.313$ & overlap \\\\",
        "Synth. B360 & Str. rev. (o/off/pc) & 6/11/16 & --- & 3 settings \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ]
    (HERE / "TABLE_COMBINED_COMPACT.tex").write_text("\n".join(tcomb_tex), encoding="utf-8")

    # 6. Additive Erratum to R16A source labels
    erratum = [
        "# ICME-R16B Additive Erratum — Source-Label & Provenance Corrections to R16A",
        "",
        "*All R16A and earlier artifacts are preserved byte-identically. These corrections apply additively in `pilot/transfer/icme_r16b/`.*",
        "",
        "1. **External `D` estimand label (R16A `TABLE2_CROSS_DATASET_FINDINGS.csv`):** R16A labeled the `ds003768 B270` (`+0.001711`) and `ds002725 B360` (`-0.005871`) rows as `F1 vs C1 Arm A`. **Corrected:** these values are the readout-by-representation interaction **`D = [G_A(F1) - G_A(C1)] - [G_C(F1) - G_C(C1)]`**, not `I_A(F1 - C1)` alone.",
        "2. **Prospective primary status (`ds003768 B270`):** Preserved as **prospective primary** from `ICME-R13B` (`R13B_FINAL_REPORT.md`, pre-outcome freeze `3bf8b2347f6fe49b82335025016abe02d307c1ad`), distinct from retrospective `R13D`/`R14B`/`R14B3` mechanistic analyses and overlapping secondary `B180`.",
        "3. **Secondary budgets & negative findings restored:** `TABLE2_CROSS_DATASET_FINDINGS_CORRECTED.csv` restores `NeuroBOLT B360` (`I_A = -0.011639`, directional replication failure vs `ds007216`), `ds007216` `R11` `D = +0.008403`, `ds003768 B180` (`D = -0.000607, p_t = 0.5178`), and `ds002725 B180` (`D = +0.005404, p_t = 0.3314`).",
        "4. **Exact `ds002725 B360` sign-flip *p*-value:** Preserved exactly as **`p = 0.0625`** (`2^-4`, exact small-$n$ floor for $n=5$; not rounded to `0.063`).",
        "5. **Protocol completeness (`TABLE1_COHORT_DESIGN_CORRECTED.csv`):** Explicitly separates historical vs `R15B` readout coverage, exposure status, overlapping budgets, and `ds002725` missing `N9`.",
        "6. **R14B `D(gamma)` source provenance:** Extracted all 6 exact points (`gamma in {0.0, 0.25, 0.5, 1.0, 1.5, 2.0}`) verbatim from immutable `47f8bbe:pilot/transfer/icme_r14b/results/r14b_feature_shift_summary.json` into `R16B_DS003768_B270_D_GAMMA.csv`.",
        "",
    ]
    (HERE / "R16B_SOURCE_LABEL_ERRATUM.md").write_text("\n".join(erratum), encoding="utf-8")

    # 7. Task 0: Frozen Publication Contract
    contract = {
        "schema": "icme-r16b-publication-contract-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "target_venue": "IEEE ICME 2027 Main Track (6 pages)",
        "base_commit_local": LOCAL_R16A,
        "external_readonly_ref": f"codex/t0-transfer-r11b@{EXT_REF}",
        "estimand_definitions": {
            "G": "NMSE(N3) - NMSE(N9); positive favors N9 (more participants), negative favors N3 (more time/participant)",
            "I_r": "G_r(F1) - G_r(C1) within a single readout r",
            "D": "[G_A(F1) - G_A(C1)] - [G_C(F1) - G_C(C1)] (readout x representation interaction)",
            "pairwise_G_diff": "G_a(rep) - G_b(rep) within a single representation",
            "excess_nmse": "NMSE(model) - NMSE(allocated_training_mean)",
            "synthetic_rel_regret_pct": "100 * (NMSE(selected) - min(NMSE)) / min(NMSE)",
        },
        "figures": {
            "FIG1": {"width_in": 7.16, "height_in": 2.9, "layout": "2-panel double-column (IEEE ICME)", "dataset": "ds007216 B360 F1 orig"},
            "FIG2": {"width_in": 7.16, "height_in": 2.8, "layout": "3-panel double-column (IEEE ICME)", "datasets": "Panels A-B: ds007216 B360 F1; Panel C: ds003768 B270 R14B fixed_eval_only"},
            "FIG3": {"width_in": 7.16, "height_in": 3.0, "layout": "2-panel double-column (IEEE ICME)", "dataset": "Synthetic R12I-V (ds007216 geom. only)"},
        },
        "visual_conventions": {
            "palette": "Okabe-Ito colorblind-safe",
            "markers": "Distinct shapes for grayscale readability (o, s, ^, D, v)",
            "min_font_pt": 7.5,
            "target_font_pt": 8.0,
            "pdf_fonttype": 42,
            "dpi_png": 300,
        },
        "tolerances": {"source_to_csv_abs_tol": 1e-12, "decomp_closure_abs_tol": 1e-12, "regret_pct_abs_tol": 1e-10},
        "source_sha256": {
            "R16A_FIG1": _sha256(R16A / "FIG1_F1_ALLOC_CURVES.csv"),
            "R16A_FIG2": _sha256(R16A / "FIG2_OFFSET_AND_SHRINKAGE.csv"),
            "R16A_FIG2B": _sha256(R16A / "FIG2B_F1_4TERM_DECOMP.csv"),
            "R16A_FIG3": _sha256(R16A / "FIG3_SYNTHETIC_REVERSALS_REGRET.csv"),
            "R16A_F1_EXCESS": _sha256(R16A / "R16A_F1_EXCESS_AND_PAIRWISE_CONTRASTS.csv"),
            "R12IV_SUMMARY": _sha256(R12IV / "R12I_V_SUMMARY.json"),
        },
    }
    (HERE / "R16B_PUBLICATION_CONTRACT.json").write_text(json.dumps(contract, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[r16b-prep] done in {time.time()-t0:.2f}s | D_gamma={len(d_gamma_rows)} rows | T1={len(tab1_rows)} | T2={len(tab2_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
