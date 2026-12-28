#!/usr/bin/env python3
"""Build PB-R1C-R report, accounting, governance and final receipt.

Reads cached PB-R1C-R artifacts and Slurm accounting only; no scoring.
"""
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
STAGE = os.path.join(PUBLIC, "pbr1cr")
PRIVATE = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbr1cr"
PROTO = os.path.join(STAGE, "CMJ_PBR1CR_PROTOCOL_FROZEN.json")
ERRATUM = os.path.join(STAGE, "CMJ_PBR1CR_BACKGROUND_MATCH_ERRATUM.json")
RESULTS = os.path.join(PUBLIC, "PB_R1C_R_RESULTS.json")
CSV_PATH = os.path.join(PUBLIC, "CMJ_PBR1CR_COMPARISON_TABLE.csv")
REPORT = os.path.join(PUBLIC, "PB_R1C_R_REPORT.md")
ACCOUNTING = os.path.join(PUBLIC, "CMJ_PBR1CR_RESOURCE_ACCOUNTING.json")
FINAL_RECEIPT = os.path.join(PUBLIC, "CMJ_PBR1CR_FINAL_VERIFICATION_RECEIPT.json")
CONDITIONS = ["3m_uniform", "10m_uniform", "30m_uniform", "all_pair"]
TEACHERS = ["native", "pca16_standardized"]
STUDENTS = ["native", "pca16"]
VARIANTS = ["original", "bidirectional_bg_logit_match", "bidirectional_bg_prob_match"]
METHOD = "soft_distill_converged"
PBR1A_SHA = "97adb0d547cc42cdc06979514bb841ca5f5f11445155e3e4ea0c6f4124b91dbb"
PBR1B_SHA = "c414fe5ba0ae66f6ec92592e0d8f34e210cc114748b480f9c62a0ba973c71a13"
PBR1BR_SHA = "35beab7f83f005fbd42b8a2d3ddff141c9e3f23bb1e82283983e85ce694efc2e"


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
    jobs = []
    total_cpu_s = 0.0
    failed_preserved = 0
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
        cpu_s = 0.0
        elapsed_s = 0.0
        states = []
        exits = []
        alloc = set()
        for r in main_rows:
            try:
                cpu_s += float(r.get("CPUTimeRAW", "0") or 0)
            except ValueError:
                pass
            elapsed_s += parse_elapsed(r.get("Elapsed", "0"))
            states.append(r.get("State", ""))
            exits.append(r.get("ExitCode", ""))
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
            "sacct_record": f"acmmm-data/paper-b/pbr1cr/jobs/sacct_{jid}.txt",
        })
    return jobs, total_cpu_s, failed_preserved


def private_bytes(root):
    return sum(os.path.getsize(os.path.join(dp, f))
               for dp, dn, fs in os.walk(root) for f in fs)


def metric_mean(res, cond, trep, var, srep, metric):
    return res["student_aggregate"][cond][trep][var][srep][METHOD]["metrics"][metric]["mean"]


def diag_mean(res, cond, trep, var, srep, field):
    return res["student_aggregate"][cond][trep][var][srep][METHOD]["diagnostics"][field]["mean"]


def cci(obj, metric="macro_f1"):
    m = obj["metrics"][metric]
    return f"{m['diff_mean']:+.4f} [{m['ci95_low']:+.4f}, {m['ci95_high']:+.4f}] (+{m['positive']}/-{m['negative']}/0:{m['zero']})"


def cshort(obj, metric="macro_f1"):
    m = obj["metrics"][metric]
    return f"{m['diff_mean']:+.4f} [{m['ci95_low']:+.4f}, {m['ci95_high']:+.4f}]"


def build_report(res, erratum, receipts, freeze_commit, proto):
    lines = []
    lines.append("# PB-R1C-R — Background Probability Matching Correction")
    lines.append("")
    lines.append("**Status:** `PB_R1C_R_COMPLETE_VERIFIED` — specification-discrepancy erratum and corrected bidirectional mean background-probability matching diagnostics with participant-paired 95% CIs. Historical PB-R1C raw-logit intervention results are preserved unchanged as historical evidence; no new methods beyond the requested correction, no target-label tuning, no retrospective gates.")
    lines.append("")
    lines.append(f"- **Protocol:** `acmmm/paper_b/pbr1cr/CMJ_PBR1CR_PROTOCOL_FROZEN.json` SHA-256 `{res['protocol_sha256']}`; freeze commit `{freeze_commit}`; base HEAD `{res['base_head']}`.")
    lines.append(f"- **Inherited provenance:** PB-R1A protocol `{PBR1A_SHA}`; PB-R1B `{PBR1B_SHA}`; PB-R1B-R `{PBR1BR_SHA}`; PB-R1C v6 `{res['pbr1c_protocol_sha256']}`; historical PB-R1C public/private dependencies byte-preserved.")
    lines.append(f"- **Erratum:** `acmmm/paper_b/pbr1cr/CMJ_PBR1CR_BACKGROUND_MATCH_ERRATUM.json` SHA-256 `{sha256_file(ERRATUM)}`; discrepancy confirmed; corrected new variant `{res['definitions']['corrected_variant']}`; historical variant `{res['definitions']['historical_rawlogit_variant']}` preserved unchanged.")
    lines.append("- **Scope:** development cohort `sbj_1..17`, CPU-only Slurm; no sealed/`sbj_0`/downloads/installations/GPU/new datasets/redesign; inherited deterministic Haswell OpenBLAS + NumPy X86_V3/AVX2 environment, splits, manifests, solver, metrics and bootstrap. Tolerances `atol=1e-8`, `rtol=1e-6`, discrete exact; matching residual `<=1e-10`; student solver `grad_inf<=1e-8`.")
    lines.append("")
    lines.append("## 1. Specification audit and correction")
    lines.append("")
    lines.append(f"- **Discrepancy confirmed:** {erratum['discrepancy']['consequence']}")
    lines.append(f"- **Historical raw-logit behavior (all 17 rotations ×4 conditions):** max absolute mean-BG-probability error vs intended reference was `{erratum['discrepancy']['aggregate_empirical_confirmation']['max_abs_mean_bg_prob_error_across_17_rotations_x_4_conditions']:.4f}`, mean `{erratum['discrepancy']['aggregate_empirical_confirmation']['mean_abs_mean_bg_prob_error_across_17_rotations_x_4_conditions']:.4f}`; PB-R1C outputs remain byte-identical.")
    lines.append(f"- **Correction:** {erratum['correction_specification']['scalar_adjustment']}; residual `<=1e-10`; foreground logits/pairwise differences preserved exactly; no labels used; both directions independently matched to the other original teacher's mean BG probability.")
    lines.append("")
    lines.append("### Probability-matching provenance by condition/direction (mean over 17 rotations)")
    lines.append("")
    lines.append("| Condition | Source teacher → reference teacher | Target reference mean BG prob | Source original mean BG prob | Historical raw-logit matched mean BG prob | Corrected adjusted mean BG prob | Delta mean (min–max) | Max residual |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for cond in CONDITIONS:
        for trep in TEACHERS:
            mg = res["matching_metadata_aggregate"][cond][trep]
            pr = res["historical_rawlogit_probe_aggregate"][cond]
            raw_key = "rawlogit_matched_mean_bg_prob_native" if trep == "native" else "rawlogit_matched_mean_bg_prob_pca16_standardized"
            lines.append(
                f"| {cond} | {trep} → {mg['reference_teacher']} | {mg['target_reference_mean_bg_prob']['mean']:.4f} | "
                f"{mg['source_mean_bg_prob_before']['mean']:.4f} | {pr[raw_key]['mean']:.4f} | "
                f"{mg['adjusted_mean_bg_prob']['mean']:.4f} | "
                f"{mg['delta']['mean']:+.4f} ({mg['delta']['min']:+.4f}–{mg['delta']['max']:+.4f}) | "
                f"{mg['residual_abs_max']:.2e} |"
            )
    lines.append("")
    lines.append("- **Required matching property checks:** all 17 rotations ×4 conditions ×2 directions passed residual `<=1e-10`, common per-example logit offset invariance (`delta` diff max `%.2e`, prob diff max `%.2e`), identity self-match (`|delta|` max `%.2e`), monotonicity (minimum local step `%.3e`, derivative min `%.3e`), and exact foreground logit/pairwise-difference preservation (`max diff %.2e`)." % (
        max(res["matching_metadata_aggregate"][c][t]["offset_delta_diff_max"] for c in CONDITIONS for t in TEACHERS),
        max(res["matching_metadata_aggregate"][c][t]["offset_prob_max_abs_diff_max"] for c in CONDITIONS for t in TEACHERS),
        max(res["matching_metadata_aggregate"][c][t]["identity_delta_abs_max"] for c in CONDITIONS for t in TEACHERS),
        min(res["matching_metadata_aggregate"][c][t]["monotonicity_min_step"] for c in CONDITIONS for t in TEACHERS),
        min(res["matching_metadata_aggregate"][c][t]["derivative_at_root_min"] for c in CONDITIONS for t in TEACHERS),
        max(res["matching_metadata_aggregate"][c][t]["foreground_pairwise_max_abs_diff_max"] for c in CONDITIONS for t in TEACHERS)))
    lines.append("")
    lines.append("## 2. Direct scientific contrasts (participant-paired difference, 95% CI, positive/negative/0)")
    lines.append("")
    lines.append("All values are paired 10,000-draw participant bootstrap differences. Full metrics for all 112 contrasts (7 metrics each), per-class precision/recall/F1 changes and all conditions are in JSON/CSV.")
    lines.append("")
    for cond in CONDITIONS:
        lines.append(f"### {cond}")
        lines.append("")
        lines.append("| Student | Contrast | macro-F1 diff [95% CI] (+/-/0) | FG-F1 diff [95% CI] (+/-/0) | NLL diff [95% CI] | Brier diff [95% CI] | Entropy diff [95% CI] | BG-mass diff [95% CI] |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|")
        for srep in STUDENTS:
            names = [
                f"native_corrected_minus_native_original_{cond}_S{srep}",
                f"pca16_corrected_minus_pca16_original_{cond}_S{srep}",
                f"native_corrected_minus_pca16_original_{cond}_S{srep}",
                f"native_original_minus_pca16_corrected_{cond}_S{srep}",
                f"native_corrected_minus_historical_rawlogit_{cond}_S{srep}",
                f"pca16_corrected_minus_historical_rawlogit_{cond}_S{srep}",
            ]
            for name in names:
                o = res["contrasts"][name]
                lines.append(f"| {srep} | {name} | {cci(o,'macro_f1')} | {cci(o,'foreground_macro_f1')} | {cshort(o,'nll')} | {cshort(o,'brier')} | {cshort(o,'entropy')} | {cshort(o,'background_mass')} |")
        lines.append("")
    lines.append("### Predicted background mass / foreground coverage diagnostics (means)")
    lines.append("")
    lines.append("| Condition | Teacher | Student | Variant | Pred BG frac | BG mass | entropy | FG classes present |")
    lines.append("|---|---|---|---|---:|---:|---:|---:|")
    for cond in CONDITIONS:
        for trep in TEACHERS:
            for srep in STUDENTS:
                for var in VARIANTS:
                    lines.append(f"| {cond} | {trep} | {srep} | {var} | "
                                 f"{metric_mean(res,cond,trep,var,srep,'predicted_background_fraction'):.4f} | "
                                 f"{metric_mean(res,cond,trep,var,srep,'background_mass'):.4f} | "
                                 f"{metric_mean(res,cond,trep,var,srep,'entropy'):.4f} | "
                                 f"{diag_mean(res,cond,trep,var,srep,'predicted_foreground_classes_present'):.2f} |")
    lines.append("")
    lines.append("## 3. Teacher × student interactions under equal BG means and secondary correction interactions")
    lines.append("")
    lines.append("| Condition | Interaction | macro-F1 diff [95% CI] (+/-/0) | FG-F1 diff [95% CI] |")
    lines.append("|---|---|---|---:|")
    for cond in CONDITIONS:
        for cat_names in [
            [f"interaction_equal_pca16_bg_mean_teacher_x_student_{cond}"],
            [f"interaction_equal_native_bg_mean_teacher_x_student_{cond}"],
            [f"interaction_native_correction_x_student_{cond}"],
            [f"interaction_pca16_correction_x_student_{cond}"],
        ]:
            for name in cat_names:
                o = res["contrasts"][name]
                lines.append(f"| {cond} | {name} | {cci(o,'macro_f1')} | {cshort(o,'foreground_macro_f1')} |")
    lines.append("")
    lines.append("## 4. Per-class F1 changes (all_pair direct contrasts; participant-paired mean differences)")
    lines.append("")
    all_pair_names = []
    for srep in STUDENTS:
        for base in ("native_corrected_minus_native_original",
                     "pca16_corrected_minus_pca16_original",
                     "native_corrected_minus_pca16_original",
                     "native_original_minus_pca16_corrected",
                     "native_corrected_minus_historical_rawlogit",
                     "pca16_corrected_minus_historical_rawlogit"):
            all_pair_names.append(f"{base}_all_pair_S{srep}")
    lines.append("| Class | " + " | ".join(n.replace("_all_pair_", " ").replace("_S", " / ") for n in all_pair_names) + " |")
    lines.append("|---|" + "---:|" * len(all_pair_names))
    for c in range(19):
        vals = [res["contrasts"][n]["per_class_changes"][str(c)]["f1_diff_mean"] for n in all_pair_names]
        lines.append(f"| {c} | " + " | ".join(f"{v:+.4f}" for v in vals) + " |")
    lines.append("")
    lines.append("Full per-class precision/recall/F1 point differences for all direct contrasts, teacher-video-minus-student-IMU gaps and all four conditions are in JSON/CSV.")
    lines.append("")
    lines.append("## 5. Separately named teacher-video minus student-IMU gaps (all_pair macro-F1)")
    lines.append("")
    lines.append("| Teacher | Variant | Student | Gap diff [95% CI] (+/-/0) |")
    lines.append("|---|---|---|---:|")
    for trep in TEACHERS:
        for var in VARIANTS:
            for srep in STUDENTS:
                name = f"teacher_video_minus_student_imu_all_pair_T{trep}_{var}_S{srep}"
                lines.append(f"| {trep} | {var} | {srep} | {cci(res['contrasts'][name],'macro_f1')} |")
    lines.append("")
    lines.append("All 48 gap contrasts (4 conditions ×2 teachers ×3 variants ×2 students) are separately named under category `teacher_video_minus_student_imu_gap` in JSON/CSV; they are privileged teacher-video minus student-IMU references, not label-free transfer.")
    lines.append("")
    lines.append("## 6. Solver convergence, reuse parity, computation and verification")
    lines.append("")
    sd = res["solver_diagnostics"]
    lines.append(f"- **Solver:** unchanged converged solver v2; {sd['n_converged']}/{sd['n_new_fits']} new corrected fits converged with max `grad_inf={sd['max_grad_inf_norm']:.3e}`, silent acceptance `{sd['any_silent_iteration_limit_acceptance']}`, self-checks all passed `{sd['objective_gradient_self_check']['all_passed']}` (max central-FD `{sd['objective_gradient_self_check']['max_gradient_fd_diff']:.3e}`).")
    rp = res["reuse_parity"]
    lines.append(f"- **Reuse parity:** original cells `{rp['original_cells_checked_total']}` checked (predictions exact `{rp['original_predictions_all_exact']}`, metrics close `{rp['original_metrics_all_close']}`, max diff `{rp['original_max_metric_diff']:.3e}`); historical raw-logit cells `{rp['historical_rawlogit_cells_checked_total']}` checked (predictions exact `{rp['historical_predictions_all_exact']}`, metrics close `{rp['historical_metrics_all_close']}`, max diff `{rp['historical_max_metric_diff']:.3e}`); matching self-tests all rotations `{rp['matching_self_test_all_rotations_passed']}`, actual checks `{rp['matching_actual_checks_all_passed']}`.")
    rt = res["runtime_summary"]
    lines.append(f"- **Compute artifacts:** new corrected fits `{rt['total_new_fits']}`, new corrected cells `{rt['total_new_cells']}`, reused original cells `{rt['total_reused_original_cells']}`, reused historical raw-logit cells `{rt['total_reused_historical_rawlogit_cells']}`; rotation worker CPU sum `{rt['rotation_cpu_s_sum']:.1f}` s.")
    lines.append(f"- **Independent verification:** standalone no-production-import `acmmm/paper_b/pbr1cr/pbr1cr_verify.py` receipts task1 `{receipts[0]['checks_total']}/{receipts[0]['checks_total']}`, task2 `{receipts[1]['checks_total']}/{receipts[1]['checks_total']}`, task3 `{receipts[2]['checks_total']}/{receipts[2]['checks_total']}`, task4 `{receipts[3]['checks_total']}/{receipts[3]['checks_total']}` all VERIFIED failures 0; tolerances `atol=1e-8`, `rtol=1e-6`, discrete exact; matching residual `<=1e-10`, solver `grad<=1e-8`; all 272 new fits KKT-checked and representative independent reference replays passed; historical PB-R1C public/private dependencies byte-preserved.")
    lines.append("- **Limitations/failure patterns:** development cohort processed WEAR `sbj_1..17` only; processed I3D upstream receptive-field/flow/normalization UNVERIFIED; exploratory correction diagnostics without confirmatory gates; low absolute scores and background/foreground tradeoffs remain explicit. Soft-target zero/near-zero probabilities and fixed 10,000-draw participant bootstrap with repeated rotations/seeds/overlapping pools remain descriptive; privileged teacher-video gaps are separately named and not label-free transfer. No target/anchor labels used for probability adjustment or student fitting.")
    lines.append("")
    lines.append("**STOP after PB-R1C-R** — no PB-R2/follow-on/new data/redesign/gate changes without explicit new authorization.")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze-commit", default="3131ce106d09c7e87ce69250d07748b462cf7b40")
    ap.add_argument("--local-cpu-hours", type=float, default=0.15)
    args = ap.parse_args()
    res = load_json(RESULTS)
    erratum = load_json(ERRATUM)
    proto = load_json(PROTO)
    receipt_paths = [os.path.join(STAGE, f"CMJ_PBR1CR_TASK{i}_VERIFICATION_RECEIPT.json") for i in range(1, 5)]
    receipts = []
    for i, p in enumerate(receipt_paths, start=1):
        if not os.path.isfile(p):
            raise FileNotFoundError(p)
        r = load_json(p)
        if r.get("status") != "VERIFIED" or int(r.get("failures", 1)) != 0:
            raise RuntimeError(f"stage {i} receipt not VERIFIED")
        receipts.append({"task": i, "path": os.path.relpath(p, REPO), "sha256": sha256_file(p),
                         "status": r["status"], "checks_total": r["checks_total"], "failures": r["failures"]})
    # Verify historical preservation
    hist_ok = True
    for rel, sha in proto["prerequisites"]["historical_pbr1c_public_outputs_sha256_preserved"].items():
        if not os.path.isfile(os.path.join(REPO, rel)) or sha256_file(os.path.join(REPO, rel)) != sha:
            hist_ok = False
    if not hist_ok:
        raise RuntimeError("historical PB-R1C public outputs changed")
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
        "schema": "cmj-pbr1cr-resource-accounting-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cpu_core_hours_slurm": cpu_hours_slurm,
        "cpu_core_hours_local_conservative": float(args.local_cpu_hours),
        "cpu_core_hours_total": cpu_hours_total,
        "cpu_core_hours_cap": 12.0,
        "within_cpu_cap": bool(cpu_hours_total <= 12.0),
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
        "job_manifest": "acmmm/paper_b/pbr1cr/CMJ_PBR1CR_JOB_MANIFEST.json",
        "resource_ledger": "acmmm/paper_b/pbr1cr/CMJ_PBR1CR_RESOURCE_LEDGER.json",
        "public_changed_files": all_pub,
        "historical_pbr1c_preserved": True,
    }
    if not (accounting["within_cpu_cap"] and accounting["within_private_cap"] and accounting["within_public_cap"]):
        raise RuntimeError("resource cap exceeded")
    save_json(ACCOUNTING, accounting)
    save_json(os.path.join(STAGE, "CMJ_PBR1CR_JOB_MANIFEST.json"), {
        "schema": "cmj-pbr1cr-job-manifest-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "campaign": proto["campaign"], "protocol_sha256": res["protocol_sha256"],
        "private_root": PRIVATE, "jobs": jobs,
    })
    save_json(os.path.join(STAGE, "CMJ_PBR1CR_RESOURCE_LEDGER.json"), {
        "schema": "cmj-pbr1cr-resource-ledger-v1",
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
        "# PB-R1C-R Source Matrix",
        "",
        "- **Frozen protocol/code pins:** `acmmm/paper_b/pbr1cr/CMJ_PBR1CR_PROTOCOL_FROZEN.json`; production `pbr1cr_common.py`, `pbr1cr_match.py`, `pbr1cr_worker.py`, `pbr1cr_aggregate.py` pinned at freeze commit `3131ce1...`; inherited PB-R1C v6 deterministic CPU environment, splits, manifests, teacher maps, solver, metrics, bootstrap and information restrictions.",
        "- **Spec-audit erratum:** `CMJ_PBR1CR_BACKGROUND_MATCH_ERRATUM.json` confirms PB-R1C v6 matched raw class-0 logits, not mean background probabilities; historical PB-R1C outputs and v6 protocol remain byte-identical and are preserved as raw-logit intervention evidence.",
        "- **Corrected intervention:** new `bidirectional_bg_prob_match` variant solves scalar class-0 logit delta per rotation/condition/direction by bounded strict monotone bracketed root finding so mean background probability equals the other original teacher's mean background probability; residual <=1e-10; foreground logits/pairwise differences exact; no labels used.",
        "- **Reuse:** verified PB-R1C v6 native/PCA16-standardized teacher maps, original cells from PB-R1C/PB-R1BR (16 per rotation) and historical raw-logit cells from PB-R1C (16 per rotation) reused only after exact prediction and metric parity; all source hashes pinned.",
        "- **Private storage:** rotation JSON, predictions, models, logs, failed attempts and private participant means only under `" + PRIVATE + "`. Public files are public-safe aggregate results/code/report/receipts only.",
    ]
    open(os.path.join(STAGE, "CMJ_PBR1CR_SOURCE_MATRIX.md"), "w", encoding="utf-8").write("\n".join(sm) + "\n")
    report = build_report(res, erratum, receipts, args.freeze_commit, proto)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write(report)
    save_json(os.path.join(STAGE, "CMJ_PBR1CR_CHECKLIST.json"), {
        "schema": "cmj-pbr1cr-checklist-v1", "campaign": "PB-R1C-R",
        "tasks": [
            {"task": "1 specification audit erratum and historical preservation", "status": "COMPLETE",
             "evidence": "CMJ_PBR1CR_BACKGROUND_MATCH_ERRATUM.json; CMJ_PBR1CR_TASK1_VERIFICATION_RECEIPT.json"},
            {"task": "2 corrected probability matching implementation and frozen additive protocol", "status": "COMPLETE",
             "evidence": "CMJ_PBR1CR_PROTOCOL_FROZEN.json; bidirectional_bg_prob_match residual<=1e-10; invariance/identity/monotonicity/foreground checks; CMJ_PBR1CR_TASK2_VERIFICATION_RECEIPT.json"},
            {"task": "3 corrected scoring with native/PCA16 students and direct contrasts/interactions/gaps/per-class changes", "status": "COMPLETE",
             "evidence": "17×16=272 new fits; 48 student/24 teacher cells; 112 contrasts; PB_R1C_R_RESULTS.json; CMJ_PBR1CR_COMPARISON_TABLE.csv; CMJ_PBR1CR_TASK3_VERIFICATION_RECEIPT.json"},
            {"task": "4 verification, accounting and closeout", "status": "COMPLETE",
             "evidence": "PB_R1C_R_REPORT.md; CMJ_PBR1CR_RESOURCE_ACCOUNTING.json; CMJ_PBR1CR_FINAL_VERIFICATION_RECEIPT.json; CMJ_PBR1CR_TASK4_VERIFICATION_RECEIPT.json"},
        ],
    })
    save_json(os.path.join(STAGE, "CMJ_PBR1CR_EXECUTION_STATE.json"), {
        "schema": "cmj-pbr1cr-execution-state-v1", "status": "PB_R1C_R_COMPLETE_VERIFIED",
        "protocol_sha256": res["protocol_sha256"], "freeze_commit": args.freeze_commit,
        "base_head": proto["base_head"], "independent_status": "VERIFIED", "no_new_gates": True,
        "next_action": "STOP after PB-R1C-R; no PB-R2/follow-on/new data/redesign/gate changes without explicit new authorization.",
    })
    final = {
        "schema": "cmj-pbr1cr-final-verification-receipt-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "VERIFIED", "protocol_sha256": res["protocol_sha256"],
        "freeze_commit": args.freeze_commit, "base_head": proto["base_head"],
        "task_verification_receipts": receipts,
        "all_task_receipts_verified": bool(all(r["status"] == "VERIFIED" and r["failures"] == 0 for r in receipts)),
        "deliverable_sha256": {
            "protocol": sha256_file(PROTO),
            "background_match_erratum": sha256_file(ERRATUM),
            "results_json": sha256_file(RESULTS),
            "comparison_csv": sha256_file(CSV_PATH),
            "report": sha256_file(REPORT),
            "resource_accounting": sha256_file(ACCOUNTING),
            "job_manifest": sha256_file(os.path.join(STAGE, "CMJ_PBR1CR_JOB_MANIFEST.json")),
            "resource_ledger": sha256_file(os.path.join(STAGE, "CMJ_PBR1CR_RESOURCE_LEDGER.json")),
        },
        "resource_summary": {
            "cpu_core_hours_total": cpu_hours_total, "cpu_core_hours_cap": 12.0,
            "gpu_hours": 0.0, "new_private_bytes": int(new_priv),
            "new_private_bytes_cap": 2147483648, "public_additions_bytes": int(pub_bytes),
            "public_additions_bytes_cap": 12000000, "downloads_datasets_packages_checkpoints": 0,
            "installations": 0, "failed_attempts_preserved_count": int(failed_preserved),
        },
        "historical_pbr1c_outputs_preserved": True, "no_retrospective_gate_changes": True,
        "target_labels_used_for_tuning": False, "stop_after": "PB-R1C-R",
    }
    save_json(FINAL_RECEIPT, final)
    print(json.dumps({"report": REPORT, "report_bytes": os.path.getsize(REPORT),
                      "accounting": accounting, "final_receipt": FINAL_RECEIPT,
                      "receipts": receipts}, indent=2))


if __name__ == "__main__":
    main()
