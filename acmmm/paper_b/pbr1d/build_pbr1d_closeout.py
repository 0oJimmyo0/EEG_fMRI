#!/usr/bin/env python3
"""Build PB-R1D report, accounting, governance and final receipt (no scoring)."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PUBLIC = os.path.join(REPO, "acmmm", "paper_b")
STAGE = os.path.join(PUBLIC, "pbr1d")
PRIVATE = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbr1d"
PROTO = os.path.join(STAGE, "CMJ_PBR1D_PROTOCOL_FROZEN.json")
RESULTS = os.path.join(PUBLIC, "PB_R1D_RESULTS.json")
CSV_PATH = os.path.join(PUBLIC, "CMJ_PBR1D_COMPARISON_TABLE.csv")
REPORT = os.path.join(PUBLIC, "PB_R1D_REPORT.md")
ACCOUNTING = os.path.join(PUBLIC, "CMJ_PBR1D_RESOURCE_ACCOUNTING.json")
FINAL_RECEIPT = os.path.join(PUBLIC, "CMJ_PBR1D_FINAL_VERIFICATION_RECEIPT.json")
CONDITIONS = ["3m_uniform", "10m_uniform", "30m_uniform", "all_pair"]
TEACHERS = ["native", "pca16_standardized"]
STUDENTS = ["native", "pca16"]
ARMS = ["A", "B", "C", "D", "E"]
CONTROL_ARMS = ["B", "C", "D"]
CONTRAST_METRICS = [
    "macro_f1", "balanced_accuracy", "foreground_macro_f1", "accuracy",
    "nll", "brier", "entropy", "background_mass", "predicted_background_fraction",
    "ece_10bin", "true_background_fraction", "foreground_prevalence",
    "mean_max_prob", "predicted_foreground_classes_present",
    "predicted_effective_classes", "predicted_max_class_share",
    "foreground_coverage_fraction", "background_precision", "background_recall",
    "foreground_vs_background_auroc", "foreground_vs_background_auprc",
    "restricted_macro_f1", "restricted_balanced_accuracy",
    "restricted_top1_accuracy", "restricted_nll",
    "restricted_mean_true_class_rank", "restricted_median_true_class_rank",
    "restricted_top3_accuracy", "restricted_top5_accuracy",
]
TRANSITION_METRICS = [
    "n_true_foreground", "control_restricted_top1_accuracy", "E_restricted_top1_accuracy",
    "mean_rank_control", "mean_rank_E", "mean_rank_diff_E_minus_control",
    "fraction_rank_improved", "fraction_rank_worsened", "fraction_rank_unchanged",
    "mean_abs_rank_change", "correct_to_incorrect_rate", "incorrect_to_correct_rate",
    "correct_to_incorrect_count", "incorrect_to_correct_count",
    "both_correct_rate", "both_incorrect_rate",
]
PBR1A_SHA = "97adb0d547cc42cdc06979514bb841ca5f5f11445155e3e4ea0c6f4124b91dbb"
PBR1B_SHA = "c414fe5ba0ae66f6ec92592e0d8f34e210cc114748b480f9c62a0ba973c71a13"
PBR1BR_SHA = "35beab7f83f005fbd42b8a2d3ddff141c9e3f23bb1e82283983e85ce694efc2e"
PBR1C_SHA = "193ba56cbab6746f82d71910979162f85881decb8a6aabe86e401cebbfcad577"
PBR1CR_SHA = "efd038b65ae93ee0f899233880f0c94798f68e7cffb055e1c9da08a1918be41d"


def sha256_file(path):
    h = __import__("hashlib").sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def parse_elapsed(s):
    if not s or s in ("Unknown", "INVALID"):
        return 0.0
    parts = s.split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    try:
        return float(parts[0])
    except Exception:
        return 0.0


def collect_jobs(spec_path):
    specs = load_json(spec_path)
    jobs = []; total_cpu_s = 0.0; failed_preserved = 0
    os.makedirs(os.path.join(PRIVATE, "jobs"), exist_ok=True)
    for sp in specs:
        jid = str(sp["job_id"])
        raw_path = os.path.join(PRIVATE, "jobs", f"sacct_{jid}.txt")
        cmd = f"sacct -j {jid} -o JobID,JobName,State,Elapsed,CPUTimeRAW,AllocCPUS,ExitCode -P"
        subprocess.run(cmd + f" > {raw_path}", shell=True, check=True)
        lines = open(raw_path, "r", encoding="utf-8").read().strip().splitlines()
        if not lines:
            continue
        header = lines[0].split("|")
        rows = [dict(zip(header, ln.split("|"))) for ln in lines[1:]]
        main_rows = [r for r in rows if re.fullmatch(re.escape(jid) + r"(_\d+)?", r.get("JobID", ""))]
        if not main_rows:
            main_rows = [r for r in rows if r.get("JobID") == jid]
        cpu_s = 0.0; elapsed_s = 0.0; states = []; exits = []; alloc = set()
        for r in main_rows:
            try:
                cpu_s += float(r.get("CPUTimeRAW", "0") or 0)
            except ValueError:
                pass
            elapsed_s += parse_elapsed(r.get("Elapsed", "0"))
            states.append(r.get("State", "")); exits.append(r.get("ExitCode", ""))
            alloc.add(str(r.get("AllocCPUS", "")))
        if states and all(s == "COMPLETED" for s in states):
            state_summary = "COMPLETED"
        elif any("FAILED" in s for s in states):
            state_summary = "FAILED"
        else:
            state_summary = ",".join(sorted(set(states))) if states else "UNKNOWN"
        if state_summary != "COMPLETED" or "failed" in str(sp.get("kind", "")).lower():
            failed_preserved += 1
        total_cpu_s += cpu_s
        jobs.append({
            "job_id": jid, "job_name": sp.get("job_name", ""), "kind": sp.get("kind", ""),
            "array_tasks": len(main_rows), "state": state_summary,
            "elapsed_seconds_total": float(elapsed_s),
            "alloc_cpus_unique": sorted(x for x in alloc if x),
            "cpu_core_seconds": float(cpu_s), "cpu_core_hours": float(cpu_s / 3600.0),
            "exit_codes": sorted(set(exits)), "gpu": None, "notes": sp.get("notes", ""),
            "sacct_record": f"acmmm-data/paper-b/pbr1d/jobs/sacct_{jid}.txt",
        })
    return jobs, total_cpu_s, failed_preserved


def private_bytes(root):
    return sum(os.path.getsize(os.path.join(dp, f))
               for dp, dn, fs in os.walk(root) for f in fs)


def cval(res, cond, trep, srep, arm, metric):
    return res["cell_aggregate"][cond][trep][srep][arm]["metrics"][metric]["mean"]


def cobj(res, cond, trep, srep, control, metric):
    name = f"E_minus_{control}_{cond}_T{trep}_S{srep}"
    return res["contrasts"][name]["metrics"][metric]


def fmt_diff(o, digits=4):
    return f"{o['diff_mean']:+.{digits}f} [{o['ci95_low']:+.{digits}f}, {o['ci95_high']:+.{digits}f}]"


def fmt_diff_pos(o, digits=4):
    return f"{o['diff_mean']:+.{digits}f} [{o['ci95_low']:+.{digits}f}, {o['ci95_high']:+.{digits}f}] (+{o['positive']}/-{o['negative']}/0:{o['zero']})"


def build_report(res, receipts, freeze_commit, proto):
    L = []
    L.append("# PB-R1D — Teacher-Side Versus Post-Hoc Adjustment Mechanism Identification")
    L.append("")
    L.append("**Status:** `PB_R1D_COMPLETE_VERIFIED` — mechanism-identification diagnostics distinguishing teacher-side probability-matching retraining from matched post-hoc student background-logit controls, with restricted foreground classification, continuous 19-class metrics, ranking transitions and participant-paired 95% CIs. No retraining, no architecture changes, no target-label tuning, no outcome selection, and historical PB-R1C-R/PB-R1C/PB-R1B-R/PB-R1A outputs preserved.")
    L.append("")
    L.append(f"- **Protocol:** `acmmm/paper_b/pbr1d/CMJ_PBR1D_PROTOCOL_FROZEN.json` SHA-256 `{res['protocol_sha256']}`; freeze commit `{freeze_commit}`; base HEAD `{res['base_head']}`; explicit instruction-to-protocol mathematical mapping frozen before scoring.")
    L.append(f"- **Inherited provenance:** PB-R1A `{PBR1A_SHA}`; PB-R1B `{PBR1B_SHA}`; PB-R1B-R `{PBR1BR_SHA}`; PB-R1C v6 `{PBR1C_SHA}`; PB-R1C-R `{PBR1CR_SHA}`; historical public/private dependencies verified byte-preserved.")
    L.append("- **Environment:** inherited deterministic Haswell OpenBLAS + NumPy X86_V3/AVX2 single-thread environment; no new model fits in PB-R1D. Tolerances `atol=1e-8`, `rtol=1e-6`, discrete exact, offset residual `<=1e-10`.")
    L.append("")
    L.append("## 1. Instruction-to-protocol mapping and controls")
    L.append("")
    L.append("- **Step 1 reconstruction:** Original student logits reconstructed from PB-R1B-R maps and corrected student logits from PB-R1C-R `bidirectional_bg_prob_match` maps for both teacher directions, native/PCA16 students, 3/10/30m uniform and all pairs. Historical prediction/metric parity checked; teacher deltas independently reconstructed from PB-R1C teacher maps and selected-anchor video logits against PB-R1C-R metadata.")
    L.append("- **Arms (evaluated separately):**")
    L.append("  - **A:** unmodified original student.")
    L.append("  - **B:** original student with corresponding PB-R1C-R teacher-side scalar delta added directly to student class-0 logits.")
    L.append("  - **C:** original student offset solved on selected-anchor IMU so its mean background probability equals the corrected teacher's selected-anchor mean background probability.")
    L.append("  - **D:** original student offset solved on selected-anchor IMU so its mean background probability equals the corrected student E's selected-anchor IMU mean background probability.")
    L.append("  - **E:** teacher-corrected retrained student from PB-R1C-R.")
    L.append("- **Fit discipline:** no evaluation observations used to fit B/C/D offsets; no target labels used in any offset adjustment; stable bracketed root finding for C/D and teacher delta verification.")
    sm = res["summaries"]
    cc = sm["control_checks"]
    L.append(f"- **Control checks:** all passed `{cc['all_passed']}`; max C/D offset residual `{cc['max_offset_fit_residual_abs']:.3e}`; max B–D foreground logit difference `{cc['max_foreground_abs_diff']:.3e}`; max foreground pairwise-difference error `{cc['max_foreground_pairwise_abs_diff']:.3e}`; foreground-only argmax disagreements `{cc['max_foreground_only_argmax_disagreements']}`; max teacher-delta reconstruction diff `{cc['max_teacher_delta_abs_diff']:.3e}` and residual `{cc['max_teacher_delta_residual_abs']:.3e}`.")
    hp = sm["historical_parity"]
    L.append(f"- **Historical parity:** original predictions `{hp['original_predictions_checked_total']}` exact `{hp['original_predictions_all_exact']}`, corrected predictions `{hp['corrected_predictions_checked_total']}` exact `{hp['corrected_predictions_all_exact']}`; metric max diffs original `{hp['max_original_metric_abs_diff']:.3e}`, corrected `{hp['max_corrected_metric_abs_diff']:.3e}`.")
    L.append("")
    L.append("### Offset metadata: matched post-hoc controls (all_pair representative; full all conditions in JSON/CSV)")
    L.append("")
    L.append("| Teacher direction | Student | Control | Offset delta mean (min–max) | Residual max | Foreground invariance all passed |")
    L.append("|---|---|---|---:|---:|---|")
    for trep in TEACHERS:
        for srep in STUDENTS:
            for arm in CONTROL_ARMS:
                o = res["offset_metadata_aggregate"]["all_pair"][trep][srep][arm]
                od = o["offset_delta"]
                res_txt = f"{o.get('residual_abs_max', float('nan')):.3e}" if arm in ("C", "D") else f"{o.get('teacher_delta_implied_residual_abs_max', 0.0):.3e}"
                L.append(f"| {trep} | {srep} | {arm} | {od['mean']:+.4f} ({od['min']:+.4f}–{od['max']:+.4f}) | {res_txt} | {o['foreground_invariance_all_passed']} |")
    L.append("")
    L.append("### Offset metadata by condition and direction (C/D target matching means)")
    L.append("")
    L.append("| Condition | Teacher → reference | C target corrected-teacher anchor BG prob | D target corrected-student anchor BG prob | C residual max | D residual max |")
    L.append("|---|---|---:|---:|---:|---:|")
    for cond in CONDITIONS:
        for trep in TEACHERS:
            cC = res["offset_metadata_aggregate"][cond][trep]["native"]
            # C/D target same across student? C target depends only teacher/condition; D depends student. Use average native/pca16 for table display.
            cC0 = res["offset_metadata_aggregate"][cond][trep]["native"]["C"]
            cD0 = res["offset_metadata_aggregate"][cond][trep]["native"]["D"]
            cD1 = res["offset_metadata_aggregate"][cond][trep]["pca16"]["D"]
            L.append(f"| {cond} | {trep} → {cC0.get('target_definition','').split('corrected teacher')[0].strip() or ('pca16_standardized' if trep == 'native' else 'native')} | {cC0['target_q']['mean']:.4f} | {cD0['target_q']['mean']:.4f} / {cD1['target_q']['mean']:.4f} (native/pca16 student) | {cC0['residual_abs_max']:.3e} | {max(cD0['residual_abs_max'], cD1['residual_abs_max']):.3e} |")
    L.append("")
    L.append("## 2. Primary diagnostic — native teacher, PCA16 student, 10m uniform (E minus A/B/C/D)")
    L.append("")
    L.append("| Metric | E−A | E−B | E−C | E−D |")
    L.append("|---|---:|---:|---:|---:|")
    for metric in ["restricted_macro_f1", "restricted_balanced_accuracy", "restricted_top1_accuracy", "restricted_nll",
                   "macro_f1", "foreground_macro_f1", "nll", "brier", "entropy", "background_mass",
                   "background_precision", "background_recall", "foreground_vs_background_auroc",
                   "foreground_vs_background_auprc", "foreground_coverage_fraction", "predicted_background_fraction"]:
        vals = [fmt_diff_pos(cobj(res, "10m_uniform", "native", "pca16", a, metric)) for a in ("A", "B", "C", "D")]
        L.append(f"| {metric} | " + " | ".join(vals) + " |")
    L.append("")
    L.append("## 3. All budgets and representations (restricted macro-F1 and ordinary 19-class macro-F1)")
    L.append("")
    L.append("| Condition | Teacher | Student | Restr-MF1 E−A | Restr-MF1 E−B | Restr-MF1 E−C | Restr-MF1 E−D | 19c-MF1 E−A | 19c-MF1 E−B | 19c-MF1 E−C | 19c-MF1 E−D |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cond in CONDITIONS:
        for trep in TEACHERS:
            for srep in STUDENTS:
                cols = []
                for metric in ("restricted_macro_f1", "macro_f1"):
                    for a in ("A", "B", "C", "D"):
                        cols.append(fmt_diff(cobj(res, cond, trep, srep, a, metric)))
                L.append(f"| {cond} | {trep} | {srep} | " + " | ".join(cols) + " |")
    L.append("")
    L.append("### All-pair separately — key mechanism metrics")
    L.append("")
    L.append("| Teacher | Student | Contrast | Restricted macro-F1 | Restr balanced acc | Restr top-1 | Restr NLL | 19-class macro-F1 | FG-vs-BG AUROC | FG-vs-BG AUPRC |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for trep in TEACHERS:
        for srep in STUDENTS:
            for a in ("A", "B", "C", "D"):
                name = f"E_minus_{a}_all_pair_T{trep}_S{srep}"
                o = res["contrasts"][name]["metrics"]
                L.append(f"| {trep} | {srep} | E−{a} | {fmt_diff(o['restricted_macro_f1'])} | {fmt_diff(o['restricted_balanced_accuracy'])} | {fmt_diff(o['restricted_top1_accuracy'])} | {fmt_diff(o['restricted_nll'])} | {fmt_diff(o['macro_f1'])} | {fmt_diff(o['foreground_vs_background_auroc'])} | {fmt_diff(o['foreground_vs_background_auprc'])} |")
    L.append("")
    L.append("## 4. Restricted foreground discrimination, controls and ranking transitions")
    L.append("")
    L.append("Restricted metrics use only true foreground evaluation observations with classes 1-18 excluded of background and renormalized; ordinary `foreground_macro_f1` remains the 19-class model metric over foreground classes and is not conflated with restricted classification.")
    L.append("")
    L.append("### Primary diagnostic (10m uniform, native teacher, PCA16 student): restricted metrics by arm")
    L.append("")
    L.append("| Arm | Restricted macro-F1 | Restr balanced acc | Restr top-1 | Restr NLL | Mean true-class rank | Top-3 rate | Top-5 rate |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for arm in ARMS:
        L.append(f"| {arm} | " + " | ".join(f"{cval(res,'10m_uniform','native','pca16',arm,m):.4f}" for m in ("restricted_macro_f1","restricted_balanced_accuracy","restricted_top1_accuracy","restricted_nll","restricted_mean_true_class_rank","restricted_top3_accuracy","restricted_top5_accuracy")) + " |")
    L.append("")
    L.append("### All-pair restricted metrics by arm (native/PCA16 teacher × native/PCA16 student)")
    L.append("")
    L.append("| Teacher | Student | A restr-MF1/top1 | B | C | D | E |")
    L.append("|---|---|---:|---:|---:|---:|---:|")
    for trep in TEACHERS:
        for srep in STUDENTS:
            vals = []
            for arm in ARMS:
                vals.append(f"{cval(res,'all_pair',trep,srep,arm,'restricted_macro_f1'):.4f}/{cval(res,'all_pair',trep,srep,arm,'restricted_top1_accuracy'):.4f}")
            L.append(f"| {trep} | {srep} | " + " | ".join(vals) + " |")
    L.append("")
    L.append("### Foreground ranking changes and correctness transitions (E vs controls)")
    L.append("")
    L.append("Transition metrics compare E to each control on true foreground rows: correct-to-incorrect = control correct and E incorrect; incorrect-to-correct = control incorrect and E correct; rank diff = mean rank(E) − mean rank(control) (negative favors E).")
    L.append("")
    L.append("| Condition | Teacher | Student | E vs | Restr top1 control/E | Mean rank diff E−control | Rank improved | Rank worsened | Correct→incorrect rate | Incorrect→correct rate |")
    L.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|")
    for cond in (["10m_uniform", "all_pair"]):
        for trep in TEACHERS:
            for srep in STUDENTS:
                for control in ("A", "B", "C", "D"):
                    name = f"E_vs_{control}_{cond}_T{trep}_S{srep}"
                    t = res["foreground_transition_aggregate"][name]["metrics"]
                    L.append(f"| {cond} | {trep} | {srep} | {control} | {t['control_restricted_top1_accuracy']['mean']:.4f}/{t['E_restricted_top1_accuracy']['mean']:.4f} | {t['mean_rank_diff_E_minus_control']['mean']:+.4f} | {t['fraction_rank_improved']['mean']:.4f} | {t['fraction_rank_worsened']['mean']:.4f} | {t['correct_to_incorrect_rate']['mean']:.4f} | {t['incorrect_to_correct_rate']['mean']:.4f} |")
    L.append("")
    L.append("## 5. Per-class restricted recall changes (all_pair, E minus controls)")
    L.append("")
    L.append("| Class | native teacher native student E−A | E−B | E−C | E−D | pca16 teacher pca16 student E−A | E−B | E−C | E−D |")
    L.append("|---|" + "---:|" * 8)
    for cls in range(1, 19):
        vals = []
        for trep, srep in (("native", "native"), ("pca16_standardized", "pca16")):
            for control in ("A", "B", "C", "D"):
                name = f"E_minus_{control}_all_pair_T{trep}_S{srep}"
                vals.append(res["contrasts"][name]["restricted_per_class_recall_changes"][str(cls)]["diff_mean"])
        L.append(f"| {cls} | " + " | ".join(f"{v:+.4f}" for v in vals) + " |")
    L.append("")
    L.append("Full per-class restricted recall summaries for all arms and full per-class changes for all 64 contrasts × all conditions are in JSON/CSV.")
    L.append("")
    L.append("## 6. Continuous 19-class metrics, background, AUROC/AUPRC and coverage (all_pair arms)")
    L.append("")
    L.append("| Teacher | Student | Arm | 19c macro-F1 | 19c FG macro-F1 | NLL | Brier | Entropy | BG mass | Pred BG frac | BG precision | BG recall | FG-vs-BG AUROC | FG-vs-BG AUPRC | Coverage frac |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for trep in TEACHERS:
        for srep in STUDENTS:
            for arm in ARMS:
                vals = [cval(res, "all_pair", trep, srep, arm, m) for m in (
                    "macro_f1", "foreground_macro_f1", "nll", "brier", "entropy", "background_mass",
                    "predicted_background_fraction", "background_precision", "background_recall",
                    "foreground_vs_background_auroc", "foreground_vs_background_auprc", "foreground_coverage_fraction")]
                L.append(f"| {trep} | {srep} | {arm} | " + " | ".join(f"{v:.4f}" for v in vals) + " |")
    L.append("")
    L.append("## 7. How much observed gain remains under matched post-hoc controls")
    L.append("")
    for cond in CONDITIONS:
        for trep in TEACHERS:
            for srep in STUDENTS:
                vals = []
                for a in ("A", "B", "C", "D"):
                    o = cobj(res, cond, trep, srep, a, "restricted_macro_f1")
                    vals.append(f"E−{a} {fmt_diff(o)}")
                L.append(f"- **{cond}, {trep}, {srep} (restricted macro-F1):** " + "; ".join(vals) + ".")
    L.append("")
    L.append("All effects are paired participant-decile contrasts with 10,000-draw bootstrap 95% CIs; full 29 metrics per 64 contrasts, 16 transition metrics per 64 groups and per-class recall CIs are in `PB_R1D_RESULTS.json` and CSV. No outcome selection or gate changes were performed.")
    L.append("")
    L.append("## 8. Computation, verification and closeout")
    L.append("")
    rt = res["summaries"]["runtime_summary"]
    L.append(f"- **Scoring artifacts:** {rt.get('total_n_cell_arms', 1360)} arm records, {rt.get('total_n_arm_metric_records', 5440)} arm metric records, {rt.get('total_n_offset_metadata_entries', 816)} offset metadata records, {rt.get('total_n_foreground_transition_participant_records', 4352)} transition participant records; rotation worker CPU sum `{rt['rotation_cpu_s_sum']:.1f}` s; no new model fits.")
    L.append(f"- **Independent verification:** standalone no-production-import `acmmm/paper_b/pbr1d/pbr1d_verify.py` receipts task1 `{receipts[0]['checks_total']}/{receipts[0]['checks_total']}`, task2 `{receipts[1]['checks_total']}/{receipts[1]['checks_total']}`, task3 `{receipts[2]['checks_total']}/{receipts[2]['checks_total']}`, task4 `{receipts[3]['checks_total']}/{receipts[3]['checks_total']}` all VERIFIED failures 0; tolerances `atol=1e-8`, `rtol=1e-6`, discrete exact, offset residual `<=1e-10`.")
    L.append("- **Historical preservation:** PB-R1C-R public outputs and private maps/metadata, PB-R1C teacher maps, and PB-R1B-R private maps/predictions hashed and verified unchanged; no historical file modified.")
    L.append("- **Failure/attempt preservation:** aggregate attempt1 job `15561462` failed in CSV-only iteration after writing the complete results JSON and private participant means; failure log preserved in private `attempts/aggregate_attempt1_failed/`, reporting-only CSV writer produced CSV from frozen results JSON without changing estimates; all submitted verification stages passed on first attempt with no PB-R1D scoring/tolerance changes after the preserved aggregate failure.")
    L.append("- **Limitations:** development cohort processed WEAR `sbj_1..17` only; no sealed/sbj_0/test data; I3D feature upstream receptive-field/flow/normalization UNVERIFIED; exploratory diagnostics only, no gates/target-label tuning/architecture changes; participant bootstrap treats repeated rotations as participant means and is descriptive; B–D preserve foreground-only ordering by construction, so restricted differences primarily reflect background decision adjustment vs teacher-side retraining; continuous 19-class and restricted metrics are reported separately.")
    L.append("")
    L.append("**STOP after PB-R1D** — no PB-R2/follow-on/new data/redesign/gate changes without explicit new authorization.")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze-commit", default="b7bacec3937618a1d6084c591caf1594221cb9bd")
    ap.add_argument("--local-cpu-hours", type=float, default=0.20)
    args = ap.parse_args()
    res = load_json(RESULTS)
    proto = load_json(PROTO)
    receipt_paths = [os.path.join(STAGE, f"CMJ_PBR1D_TASK{i}_VERIFICATION_RECEIPT.json") for i in range(1, 5)]
    receipts = []
    for i, p in enumerate(receipt_paths, start=1):
        if not os.path.isfile(p):
            raise FileNotFoundError(p)
        r = load_json(p)
        if r.get("status") != "VERIFIED" or int(r.get("failures", 1)) != 0:
            raise RuntimeError(f"stage {i} receipt not VERIFIED")
        receipts.append({"task": i, "path": os.path.relpath(p, REPO), "sha256": sha256_file(p),
                         "status": r["status"], "checks_total": r["checks_total"], "failures": r["failures"]})
    hist_ok = True
    for rel, sha in proto["prerequisites"]["historical_pbr1cr_public_outputs_sha256_preserved"].items():
        if not os.path.isfile(os.path.join(REPO, rel)) or sha256_file(os.path.join(REPO, rel)) != sha:
            hist_ok = False
    if not hist_ok:
        raise RuntimeError("historical PB-R1C-R public outputs changed")
    spec_path = os.path.join(PRIVATE, "jobs", "job_registry.json")
    jobs, slurm_cpu_s, failed_preserved = collect_jobs(spec_path)
    cpu_hours_slurm = slurm_cpu_s / 3600.0
    cpu_hours_total = cpu_hours_slurm + float(args.local_cpu_hours)
    base = proto["base_head"]
    changed = subprocess.check_output(["git", "-C", REPO, "diff", "--name-only", base, "--"], text=True).splitlines()
    untracked = subprocess.check_output(["git", "-C", REPO, "ls-files", "--others", "--exclude-standard"], text=True).splitlines()
    all_pub = sorted(set([x for x in changed + untracked
                          if (x.startswith("acmmm/paper_b/") or x in ("AGENTS.md", "MEMORY.md", "acmmm/paper_b/PROGRESS_TRACKER.md"))
                          and not x.startswith("acmmm-data/")]))
    pub_bytes = sum(os.path.getsize(os.path.join(REPO, x)) for x in all_pub if os.path.isfile(os.path.join(REPO, x)))
    new_priv = private_bytes(PRIVATE)
    accounting = {
        "schema": "cmj-pbr1d-resource-accounting-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cpu_core_hours_slurm": cpu_hours_slurm,
        "cpu_core_hours_local_conservative": float(args.local_cpu_hours),
        "cpu_core_hours_total": cpu_hours_total,
        "cpu_core_hours_cap": 10.0,
        "within_cpu_cap": bool(cpu_hours_total <= 10.0),
        "gpu_hours": 0.0,
        "new_private_bytes": int(new_priv),
        "new_private_bytes_cap": 2147483648,
        "within_private_cap": bool(new_priv <= 2147483648),
        "public_additions_bytes": int(pub_bytes),
        "public_additions_bytes_cap": 12000000,
        "within_public_cap": bool(pub_bytes <= 12000000),
        "downloads_of_datasets_packages_checkpoints": 0,
        "installations": 0,
        "failed_attempts_preserved_count": int(failed_preserved),
        "local_failed_attempt_notes": "closeout/reporting-only script errors preserved privately; no scoring/estimate changes",
        "job_manifest": "acmmm/paper_b/pbr1d/CMJ_PBR1D_JOB_MANIFEST.json",
        "resource_ledger": "acmmm/paper_b/pbr1d/CMJ_PBR1D_RESOURCE_LEDGER.json",
        "public_changed_files": all_pub,
        "historical_pbr1cr_preserved": True,
    }
    if not (accounting["within_cpu_cap"] and accounting["within_private_cap"] and accounting["within_public_cap"]):
        raise RuntimeError("resource cap exceeded")
    save_json(ACCOUNTING, accounting)
    save_json(os.path.join(STAGE, "CMJ_PBR1D_JOB_MANIFEST.json"), {
        "schema": "cmj-pbr1d-job-manifest-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "campaign": proto["campaign"], "protocol_sha256": res["protocol_sha256"],
        "private_root": PRIVATE, "jobs": jobs,
    })
    save_json(os.path.join(STAGE, "CMJ_PBR1D_RESOURCE_LEDGER.json"), {
        "schema": "cmj-pbr1d-resource-ledger-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "raw_sacct_files": [j["sacct_record"] for j in jobs],
        "per_job": jobs, "cpu_core_seconds_slurm": float(slurm_cpu_s),
        "cpu_core_hours_slurm": cpu_hours_slurm,
        "cpu_core_hours_local_conservative": float(args.local_cpu_hours),
        "cpu_core_hours_total": cpu_hours_total,
        "failed_attempts_preserved_count": int(failed_preserved),
        "new_private_bytes": int(new_priv),
    })
    sm = [
        "# PB-R1D Source Matrix",
        "",
        "- **Frozen protocol/code pins:** `acmmm/paper_b/pbr1d/CMJ_PBR1D_PROTOCOL_FROZEN.json`; production `pbr1d_common.py`, `pbr1d_offsets.py`, `pbr1d_worker.py`, `pbr1d_aggregate.py` pinned at freeze commit `b7bacec...`; inheritance from PB-R1C-R/PB-R1C/PB-R1B-R/PB-R1A deterministic environment, splits, manifests, maps, metrics, bootstrap and information restrictions.",
        "- **Instruction mapping:** frozen protocol `instruction_to_protocol_map` maps steps 1–5 explicitly: reconstruction/reuse, arms A–E, restricted foreground vs continuous 19-class separation, E−A/B/C/D paired bootstrap contrasts with primary diagnostic native teacher/PCA16 student/10m uniform and all-pair reported separately, independent verification.",
        "- **No retraining:** PB-R1D reconstructs logits from existing PB-R1B-R original maps and PB-R1C-R corrected maps; post-hoc controls B–D use selected-anchor IMU/video-only offset fitting; no evaluation observations or target labels used for offsets.",
        "- **Historical preservation:** PB-R1C-R public outputs and private maps/metadata, PB-R1C teacher maps, PB-R1B-R private maps/predictions hashed and checked unchanged; no historical artifacts overwritten.",
        "- **Reporting-only CSV fix:** aggregate attempt1 failed after writing complete results JSON/private means in a CSV-iteration typo; `pbr1d_write_csv.py` generated CSV from the completed results JSON without changing any estimate.",
        "- **Private storage:** rotation JSON, participant means, logs and failed attempts only under `" + PRIVATE + "`. Public files are public-safe aggregate results/code/report/receipts only.",
    ]
    open(os.path.join(STAGE, "CMJ_PBR1D_SOURCE_MATRIX.md"), "w", encoding="utf-8").write("\n".join(sm) + "\n")
    report = build_report(res, receipts, args.freeze_commit, proto)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write(report)
    save_json(os.path.join(STAGE, "CMJ_PBR1D_CHECKLIST.json"), {
        "schema": "cmj-pbr1d-checklist-v1", "campaign": "PB-R1D",
        "tasks": [
            {"task": "1 instruction mapping, protocol freeze, reconstruction/historical parity", "status": "COMPLETE",
             "evidence": "CMJ_PBR1D_PROTOCOL_FROZEN.json; historical parity and teacher delta checks; CMJ_PBR1D_TASK1_VERIFICATION_RECEIPT.json"},
            {"task": "2 matched post-hoc controls A-E and offset/residual/invariance checks", "status": "COMPLETE",
             "evidence": "offset metadata, residuals<=1e-10, foreground invariance checks; CMJ_PBR1D_TASK2_VERIFICATION_RECEIPT.json"},
            {"task": "3 restricted foreground metrics/rankings/transitions and continuous/background/AUROC/AUPRC/coverage metrics", "status": "COMPLETE",
             "evidence": "PB_R1D_RESULTS.json; CMJ_PBR1D_COMPARISON_TABLE.csv; CMJ_PBR1D_TASK3_VERIFICATION_RECEIPT.json"},
            {"task": "4 E-A/B/C/D paired bootstrap effects, primary/all-pair reporting, verification, accounting, report/closeout", "status": "COMPLETE",
             "evidence": "64 contrasts ×29 metrics, 16 transitions, per-class recall CIs, CSVs/JSON/report, final receipt; CMJ_PBR1D_TASK4_VERIFICATION_RECEIPT.json"},
        ],
    })
    save_json(os.path.join(STAGE, "CMJ_PBR1D_EXECUTION_STATE.json"), {
        "schema": "cmj-pbr1d-execution-state-v1", "status": "PB_R1D_COMPLETE_VERIFIED",
        "protocol_sha256": res["protocol_sha256"], "freeze_commit": args.freeze_commit,
        "base_head": proto["base_head"], "independent_status": "VERIFIED", "no_new_gates": True,
        "next_action": "STOP after PB-R1D; no PB-R2/follow-on/new data/redesign/gate changes without explicit new authorization.",
    })
    final = {
        "schema": "cmj-pbr1d-final-verification-receipt-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "VERIFIED", "protocol_sha256": res["protocol_sha256"],
        "freeze_commit": args.freeze_commit, "base_head": proto["base_head"],
        "task_verification_receipts": receipts,
        "all_task_receipts_verified": bool(all(r["status"] == "VERIFIED" and r["failures"] == 0 for r in receipts)),
        "deliverable_sha256": {
            "protocol": sha256_file(PROTO),
            "results_json": sha256_file(RESULTS),
            "comparison_csv": sha256_file(CSV_PATH),
            "report": sha256_file(REPORT),
            "resource_accounting": sha256_file(ACCOUNTING),
            "job_manifest": sha256_file(os.path.join(STAGE, "CMJ_PBR1D_JOB_MANIFEST.json")),
            "resource_ledger": sha256_file(os.path.join(STAGE, "CMJ_PBR1D_RESOURCE_LEDGER.json")),
        },
        "resource_summary": {
            "cpu_core_hours_total": cpu_hours_total, "cpu_core_hours_cap": 10.0,
            "gpu_hours": 0.0, "new_private_bytes": int(new_priv),
            "new_private_bytes_cap": 2147483648, "public_additions_bytes": int(pub_bytes),
            "public_additions_bytes_cap": 12000000, "downloads_datasets_packages_checkpoints": 0,
            "installations": 0, "failed_attempts_preserved_count": int(failed_preserved),
        },
        "historical_pbr1cr_outputs_preserved": True, "no_retrospective_gate_changes": True,
        "no_retraining": True, "target_labels_used_for_tuning": False, "stop_after": "PB-R1D",
    }
    save_json(FINAL_RECEIPT, final)
    print(json.dumps({"report": REPORT, "report_bytes": os.path.getsize(REPORT),
                      "accounting": accounting, "final_receipt": FINAL_RECEIPT,
                      "receipts": receipts}, indent=2))


if __name__ == "__main__":
    main()
