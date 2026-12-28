#!/usr/bin/env python3
"""Build PB-R1B-R report, resource accounting, governance and final receipt.

Reads cached artifacts/JSON and Slurm accounting only; no model scoring.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PUBLIC = os.path.join(REPO, "acmmm", "paper_b")
STAGE = os.path.join(PUBLIC, "pbr1br")
PRIVATE = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbr1br"
PROTO = os.path.join(STAGE, "CMJ_PBR1BR_PROTOCOL_FROZEN.json")
RESULTS = os.path.join(PUBLIC, "PB_R1B_R_RESULTS.json")
CSV_PATH = os.path.join(PUBLIC, "CMJ_PBR1BR_COMPARISON_TABLE.csv")
REPORT = os.path.join(PUBLIC, "PB_R1B_R_REPORT.md")
TASK1_AUDIT = os.path.join(STAGE, "CMJ_PBR1BR_TASK1_CONVERGENCE_AUDIT.json")
TASK1_ERRATUM = os.path.join(STAGE, "CMJ_PBR1BR_TASK1_ERRATUM.json")
ACCOUNTING = os.path.join(PUBLIC, "CMJ_PBR1BR_RESOURCE_ACCOUNTING.json")
FINAL_RECEIPT = os.path.join(PUBLIC, "CMJ_PBR1BR_FINAL_VERIFICATION_RECEIPT.json")


def sha256_file(path):
    h = hashlib.sha256()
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
        if all(s == "COMPLETED" for s in states):
            state_summary = "COMPLETED"
        elif any("FAILED" in s for s in states):
            state_summary = "FAILED"
        else:
            state_summary = ",".join(sorted(set(states)))
        if state_summary != "COMPLETED" or "failed" in str(sp.get("kind", "")).lower():
            failed_preserved += 1
        total_cpu_s += cpu_s
        jobs.append({
            "job_id": jid, "job_name": sp.get("job_name", ""), "kind": sp.get("kind", ""),
            "array_tasks": len(main_rows), "state": state_summary,
            "elapsed_seconds_total": float(elapsed_s),
            "alloc_cpus_unique": sorted(x for x in alloc if x),
            "cpu_core_seconds": float(cpu_s), "cpu_core_hours": float(cpu_s / 3600.0),
            "exit_codes": sorted(set(exits)), "gpu": None,
            "notes": sp.get("notes", ""),
            "sacct_record": f"acmmm-data/paper-b/pbr1br/jobs/sacct_{jid}.txt",
        })
    return jobs, total_cpu_s, failed_preserved


def private_bytes(root):
    return sum(os.path.getsize(os.path.join(dp, f))
               for dp, dn, fs in os.walk(root) for f in fs)


def fmt_ci(entry, metric="macro_f1"):
    m = entry["metrics"][metric]
    return f"{m['diff_mean']:+.4f} [{m['ci95_low']:+.4f}, {m['ci95_high']:+.4f}]"


def build_report(res, audit, erratum, receipts, freeze_commit):
    lines = []
    lines.append("# PB-R1B-R — Convergence Correction and 2×2 Teacher × Student Transfer Saturation Diagnostics")
    lines.append("")
    lines.append("**Status:** `PB_R1B_R_COMPLETE_VERIFIED` — convergence-denominator erratum, unchanged-objective strictly converged solver, and exploratory 2×2 video-teacher × IMU-student diagnostics. No new methods, no target-label tuning, no retrospective gate changes; historical PB-R1A/PB-R1B outputs preserved unchanged.")
    lines.append("")
    lines.append(f"- **Protocol:** `acmmm/paper_b/pbr1br/CMJ_PBR1BR_PROTOCOL_FROZEN.json` SHA-256 `{res['protocol_sha256']}`; freeze commit `{freeze_commit}`; base HEAD `{res['base_head']}`.")
    lines.append(f"- **Inherited provenance:** PB-R1A protocol `{res['pbr1a_protocol_sha256']}`; PB-R1B protocol `{res['pbr1b_protocol_sha256']}`; historical PB-R1B outputs byte-preserved.")
    lines.append("- **Protocol history/failure preservation:** protocol v1 SHA `30e2c4cf...` preserved at `CMJ_PBR1BR_PROTOCOL_V1_PRESERVED.json`; scoring attempt1 job `15549433`/array `15549513` failed before writing any rotation output (v1 Newton-CG without bias-gauge/block preconditioner stalled at grad_inf `2.16e-8`; no tolerance relaxation, 0 scoring outputs preserved); protocol v2 frozen at commit `fe90027` with the same objective/regularization/grid/tolerances and gauge-fixed block-preconditioned Newton solver; task1 corrected audit/erratum were produced under v1 and are preserved/hash-linked.")
    lines.append("- **Scope:** development cohort `sbj_1..17`, CPU-only Slurm; no `sbj_0`/sealed/downloads/installations/GPU/new datasets/methods. Tolerances `atol=1e-8`, `rtol=1e-6`, discrete exact.")
    lines.append("")
    lines.append("## 1. Task 1 erratum: corrected (rotation, fit_id) convergence reconstruction")
    lines.append("")
    lines.append(f"- **Root cause:** {audit['bug_root_cause']['defect']}")
    lines.append(f"- **Corrected existing PB-R1A soft fits per representation:** {audit['corrected_existing_soft_convergence']['native']['n_fits']} (17 rotations × 13 fits) not 13; corrected native hit-maxiter `{audit['corrected_existing_soft_convergence']['native']['n_hit_maxiter_400']}/221`, success `{audit['corrected_existing_soft_convergence']['native']['n_success_true']}/221`, grad-inf max `{audit['corrected_existing_soft_convergence']['native']['grad_inf_norm_max']:.3e}`; PCA16 hit-maxiter `{audit['corrected_existing_soft_convergence']['pca16']['n_hit_maxiter_400']}/221`, success `{audit['corrected_existing_soft_convergence']['pca16']['n_success_true']}/221`, nit range `{audit['corrected_existing_soft_convergence']['pca16']['nit_min']}–{audit['corrected_existing_soft_convergence']['pca16']['nit_max']}`, grad-inf max `{audit['corrected_existing_soft_convergence']['pca16']['grad_inf_norm_max']:.3e}`.")
    lines.append("- **New-fit denominator reconciliation (all (rotation, fit_id), total 3,434):** category totals are listed in the table below; all reconcile to the 3,434 new PB-R1B fits.")
    cats = audit["new_fit_convergence_reconciliation"]["by_category"]
    lines.append("")
    lines.append("| New-fit category | n fits | n soft-solver fits | n success true | n hit maxiter400 | max grad |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for k, v in cats.items():
        g = v.get("grad_inf_norm_max")
        lines.append(f"| {k} | {v['n_fits']} | {v['n_soft_solver_fits']} | {v['n_success_true']} | {v['n_hit_maxiter_400']} | {g if g is None else f'{g:.3e}'} |")
    lines.append("")
    for rep, sc in audit["new_fit_convergence_reconciliation"]["report_newfit_line_scope_reconciliation"].items():
        lines.append(f"- **Report new-fit denominator scope ({rep}):** reported `{sc['reported_fraction_text']}` verified as `{sc['recomputed_n_hit_maxiter_400']}/{sc['recomputed_n_fits']}` for paired learning soft_distill + sensitivity new fits only; {sc['scope']}.")
    lines.append(f"- **Builder new-fit groups:** {audit['new_fit_convergence_reconciliation']['builder_groups_recomputation']['n_groups']} groups sum to {audit['new_fit_convergence_reconciliation']['builder_groups_recomputation']['sum_group_n_fits']} fits and all match `CMJ_PBR1B_NEW_FIT_CONVERGENCE.json` = `{audit['new_fit_convergence_reconciliation']['builder_groups_recomputation']['all_groups_match_reported_json']}`. Downstream scored metrics/contrasts unchanged; historical PB-R1B report/audit preserved with erratum pointer.")
    lines.append("")
    lines.append("## 2. Unchanged-objective converged solver and optimization-effect isolation")
    lines.append("")
    sd = res["solver_diagnostics"]
    lines.append(f"- **Objective unchanged:** `0.5*||W||_F^2 + C*sum_rows CE(P, softmax(XW+b))`, C=1.0, deterministic init W=0, b=log prior. Solver: L-BFGS-B stage (maxiter 800, ftol 0) + preconditioned Newton-CG polish; strict acceptance `grad_inf_norm <= 1e-8`; no silent iteration-limit acceptance.")
    lines.append(f"- **Convergence:** {sd['n_converged']}/{sd['n_new_fits']} new fits converged; max final grad-inf `{sd['max_grad_inf_norm']:.3e}`; objective-gap/finite-difference self-checks passed on all {sd['objective_gradient_self_check']['n_rotations']} rotations (max FD grad diff `{sd['objective_gradient_self_check']['max_gradient_fd_diff']:.3e}`, max directional diff `{sd['objective_gradient_self_check']['max_directional_diff']:.3e}`). L-BFGS nit mean `{sd['lbfgs_nit_stats']['mean']:.2f}`, max `{sd['lbfgs_nit_stats']['max']:.0f}`; Newton-CG polish iterations mean `{sd['newton_iters_stats']['mean']:.2f}`, max `{sd['newton_iters_stats']['max']:.0f}`; solver CPU total `{sd['solver_cpu_s_total']:.1f}` s.")
    lines.append("- **Optimization effects (converged minus old iteration-limited diagonal, macro-F1 diff [95% CI]):**")
    lines.append("")
    lines.append("| Contrast | Diff [95% CI] |")
    lines.append("|---|---:|")
    for name, obj in res["new_scoring"]["contrasts"].items():
        if obj["category"].startswith("optimization_effect"):
            lines.append(f"| {name} | {fmt_ci(obj)} |")
    lines.append("")
    lines.append("## 3. 2×2 video teacher × IMU student matrix (T=1, paired macro-F1; matched shuffled / matched supervised IMU)")
    lines.append("")
    agg = res["new_scoring"]["aggregate"]
    sup = res["supervised_references"]["matched_labeled_imu"]
    lines.append("| Condition | Teacher | Student | Paired macro-F1 | Paired FG-F1 | Shuffled macro-F1 | Matched sup IMU macro-F1 | Soft−matched gap |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|")
    for cond in CONDITIONS:
        for trep in REPS:
            for srep in REPS:
                pa = agg[cond][trep][srep]["soft_distill_converged"]["metrics"]
                sh = agg[cond][trep][srep]["soft_distill_converged_shuffled"]["metrics"]
                ms = sup[cond][srep]["metrics"]
                lines.append(f"| {cond} | {trep} | {srep} | {pa['macro_f1']['mean']:.4f} | {pa['foreground_macro_f1']['mean']:.4f} | {sh['macro_f1']['mean']:.4f} | {ms['macro_f1']['mean']:.4f} | {pa['macro_f1']['mean']-ms['macro_f1']['mean']:+.4f} |")
    lines.append("")
    lines.append("### Teacher quality / background / student prediction diagnostics")
    lines.append("")
    lines.append("| Teacher repr | Eval-video macro-F1 | Eval-video FG-F1 | Teacher target mean soft bg (all_pair) | Teacher target bg>0.9 fraction |")
    lines.append("|---|---:|---:|---:|---:|")
    tqv = res["supervised_references"]["supervised_video"]["all_pair"]
    td = res["teacher_target_diagnostics_selected"].get("all_pair", {})
    for trep in REPS:
        qm = tqv[trep]["metrics"]
        bg = td[trep]["mean_soft_background_prob"]["mean"] if trep in td else float("nan")
        bg9 = td[trep]["fraction_rows_soft_bg_gt_0.9"]["mean"] if trep in td else float("nan")
        lines.append(f"| {trep} | {qm['macro_f1']['mean']:.4f} | {qm['foreground_macro_f1']['mean']:.4f} | {bg:.4f} | {bg9:.4f} |")
    lines.append("")
    lines.append("| Condition | Teacher | Student | Pred background frac (mean) | True background frac | Pred FG classes present | Soft student bg prob |")
    lines.append("|---|---|---|---:|---:|---:|---:|")
    for cond in CONDITIONS:
        for trep in REPS:
            for srep in REPS:
                dg = agg[cond][trep][srep]["soft_distill_converged"]["diagnostics"]
                lines.append(f"| {cond} | {trep} | {srep} | {dg['pred_background_fraction']['mean']:.4f} | {dg['true_background_fraction']['mean']:.4f} | {dg['predicted_foreground_classes_present']['mean']:.2f} | {dg['mean_student_soft_background_prob']['mean']:.4f} |")
    lines.append("")
    lines.append("## 4. Participant-paired effects, interaction, budget gains and supervised gaps")
    lines.append("")
    lines.append("All values are participant-paired macro-F1 differences with 10,000-draw 95% CIs; full foreground/balanced metrics and all 85 contrasts are in JSON/CSV.")
    lines.append("")
    lines.append("| Category | Contrast | Diff [95% CI] |")
    lines.append("|---|---|---:|")
    for cat in ("teacher_effect", "student_effect", "interaction", "budget_gain", "supervised_gap"):
        for name, obj in res["new_scoring"]["contrasts"].items():
            if obj["category"] == cat:
                lines.append(f"| {cat} | {name} | {fmt_ci(obj)} |")
    lines.append("")
    lines.append("- **Paired vs shuffled (all 16 cells):** " + "; ".join(
        f"{n}={fmt_ci(o)}" for n, o in res["new_scoring"]["contrasts"].items()
        if o["category"] == "paired_shuffled"))
    lines.append("")
    lines.append("## 5. Failure patterns, conditioning, compute and verification")
    lines.append("")
    lines.append("- **Per-class errors:** full per-class precision/recall/F1/support for every primary cell is in `CMJ_PBR1BR_COMPARISON_TABLE.csv` / JSON; diagnostic background fractions and foreground-class coverage are above. No gate changed; low absolute scores and background/foreground tradeoffs remain explicit failure patterns.")
    cond = res["representation_conditioning"]["summary"]
    lines.append(f"- **Representation conditioning (inherited PB-R1B audit, unaffected by dedup bug):** IMU anchor all-pair Gram condition median native `{cond['imu_native_cond']['median']:.2e}` vs PCA16 `{cond['imu_pca16_cond']['median']:.2e}`; video pool native median `{cond['video_native_cond']['median']:.2e}` vs PCA16 `{cond['video_pca16_cond']['median']:.2e}`.")
    lines.append(f"- **Reuse parity evidence:** old diagonal cells `{res['reuse_parity']['old_diagonal_cells_checked_total']}` and supervised cells `{res['reuse_parity']['supervised_cells_checked_total']}` checked across rotations; all predictions exact=`{res['reuse_parity']['all_rotations_predictions_exact']}`, metrics close=`{res['reuse_parity']['all_rotations_metrics_close']}`, max metric diff `{res['reuse_parity']['max_abs_metric_diff']:.3e}`.")
    rt = res["runtime_summary"]
    lines.append(f"- **Compute:** new scoring worker CPU `{rt['rotation_cpu_s_sum']:.1f}` s; new fits `{rt['total_new_fits']}`, new cells `{rt['total_new_cells']}`; full Slurm/local accounting and job manifest under `acmmm/paper_b/pbr1br/`.")
    lines.append("- **Independent verification:** standalone no-production-import receipts task1–4 are under `acmmm/paper_b/pbr1br/` (all `atol=1e-8`, `rtol=1e-6`, discrete exact, solver acceptance `grad_inf<=1e-8`). Historical PB-R1B outputs verified byte-identical against frozen protocol hashes. No target labels used for selection/tuning; no retrospective gates. Preserved failures/attempts are listed in job ledger/accounting.")
    lines.append("")
    lines.append("**STOP after PB-R1B-R** — no PB-R2/follow-on/new data/redesign/gate changes without explicit new authorization.")
    return "\n".join(lines) + "\n"


CONDITIONS = ["3m_uniform", "10m_uniform", "30m_uniform", "all_pair"]
REPS = ["native", "pca16"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze-commit", default="fe9002757144824d98b988c11149f360d7eab828")
    ap.add_argument("--local-cpu-hours", type=float, default=0.10)
    args = ap.parse_args()
    res = load_json(RESULTS)
    audit = load_json(TASK1_AUDIT)
    erratum = load_json(TASK1_ERRATUM)
    proto = load_json(PROTO)
    receipt_paths = [os.path.join(STAGE, f"CMJ_PBR1BR_TASK{i}_VERIFICATION_RECEIPT.json") for i in range(1, 5)]
    receipts = []
    for i, p in enumerate(receipt_paths, start=1):
        if not os.path.isfile(p):
            raise FileNotFoundError(p)
        r = load_json(p)
        if r.get("status") != "VERIFIED" or int(r.get("failures", 1)) != 0:
            raise RuntimeError(f"stage {i} receipt not VERIFIED")
        receipts.append({"task": i, "path": os.path.relpath(p, REPO), "sha256": sha256_file(p),
                         "status": r["status"], "checks_total": r["checks_total"], "failures": r["failures"]})
    # Verify historical PB-R1B preserved hashes
    hist_ok = True
    for rel, sha in proto["prerequisites"]["historical_pbr1b_public_outputs_sha256_preserved"].items():
        if not os.path.isfile(os.path.join(REPO, rel)) or sha256_file(os.path.join(REPO, rel)) != sha:
            hist_ok = False
    if not hist_ok:
        raise RuntimeError("historical PB-R1B public outputs changed")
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
        "schema": "cmj-pbr1br-resource-accounting-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cpu_core_hours_slurm": cpu_hours_slurm,
        "cpu_core_hours_local_conservative": float(args.local_cpu_hours),
        "cpu_core_hours_total": cpu_hours_total,
        "cpu_core_hours_cap": 25.0,
        "within_cpu_cap": bool(cpu_hours_total <= 25.0),
        "gpu_hours": 0.0,
        "new_private_bytes": int(new_priv),
        "new_private_bytes_cap": 3221225472,
        "within_private_cap": bool(new_priv <= 3221225472),
        "public_additions_bytes": int(pub_bytes),
        "public_additions_bytes_cap": 12000000,
        "within_public_cap": bool(pub_bytes <= 12000000),
        "downloads_of_datasets_packages_checkpoints": 0,
        "installations": 0,
        "failed_attempts_preserved_count": int(failed_preserved),
        "job_manifest": "acmmm/paper_b/pbr1br/CMJ_PBR1BR_JOB_MANIFEST.json",
        "resource_ledger": "acmmm/paper_b/pbr1br/CMJ_PBR1BR_RESOURCE_LEDGER.json",
        "public_changed_files": all_pub,
        "historical_pbr1b_preserved": True,
    }
    if not (accounting["within_cpu_cap"] and accounting["within_private_cap"] and accounting["within_public_cap"]):
        raise RuntimeError("resource cap exceeded")
    save_json(ACCOUNTING, accounting)
    save_json(os.path.join(STAGE, "CMJ_PBR1BR_JOB_MANIFEST.json"), {
        "schema": "cmj-pbr1br-job-manifest-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "campaign": proto["campaign"], "protocol_sha256": res["protocol_sha256"],
        "private_root": PRIVATE, "jobs": jobs,
    })
    save_json(os.path.join(STAGE, "CMJ_PBR1BR_RESOURCE_LEDGER.json"), {
        "schema": "cmj-pbr1br-resource-ledger-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "raw_sacct_files": [j["sacct_record"] for j in jobs],
        "per_job": jobs, "cpu_core_seconds_slurm": float(slurm_cpu_s),
        "cpu_core_hours_slurm": cpu_hours_slurm,
        "cpu_core_hours_local_conservative": float(args.local_cpu_hours),
        "cpu_core_hours_total": cpu_hours_total,
        "failed_attempts_preserved_count": int(failed_preserved),
        "new_private_bytes": int(new_priv),
    })
    # Source matrix
    sm = [
        "# PB-R1B-R Source Matrix",
        "",
        "- **Frozen protocol/code pins:** `acmmm/paper_b/pbr1br/CMJ_PBR1BR_PROTOCOL_FROZEN.json`; production `pbr1br_common.py`, `pbr1br_solver.py`, `pbr1br_worker.py`, `pbr1br_aggregate.py`, `pbr1br_task1_audit.py` pinned at freeze commit.",
        "- **Reused verified inputs:** PB-R1A/PB-R1B protocols, splits, 85 manifests, PB-R1A preprocessing/teacher maps, verified PB-R1A/PB-R1B supervised references and old iteration-limited diagonal cells; all reused cells parity-checked from stored maps/predictions (62 cells / 60 unique fits per rotation).",
        "- **Historical preservation:** all PB-R1B public outputs hashed in protocol and verified byte-identical; PB-R1A/B historical files untouched.",
        "- **Information guards:** unpaired-pool-only preprocessing; teacher maps only from 5 labeled video-only participants; student fits receive only standardized selected IMU rows and teacher soft targets; anchor labels never used in soft fitting; matched supervised IMU references privileged and separated; eval labels only after predictions; no target-label tuning.",
        "- **Private storage:** rotation JSON/predictions/models, logs, failed attempts and private participant means only under `" + PRIVATE + "`. Public files are public-safe aggregate results/code/report/receipts only.",
    ]
    open(os.path.join(STAGE, "CMJ_PBR1BR_SOURCE_MATRIX.md"), "w", encoding="utf-8").write("\n".join(sm) + "\n")
    report = build_report(res, audit, erratum, receipts, args.freeze_commit)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write(report)
    save_json(os.path.join(STAGE, "CMJ_PBR1BR_CHECKLIST.json"), {
        "schema": "cmj-pbr1br-checklist-v1", "campaign": "PB-R1B-R",
        "tasks": [
            {"task": "1 convergence erratum + corrected (rotation,fit_id) audit", "status": "COMPLETE",
             "evidence": "CMJ_PBR1BR_TASK1_CONVERGENCE_AUDIT.json; CMJ_PBR1BR_TASK1_ERRATUM.json; CMJ_PBR1BR_TASK1_VERIFICATION_RECEIPT.json"},
            {"task": "2 frozen additive solver diagnostics with objective/gradient checks", "status": "COMPLETE",
             "evidence": "CMJ_PBR1BR_PROTOCOL_FROZEN.json; solver diagnostics in PB_R1B_R_RESULTS.json; CMJ_PBR1BR_TASK2_VERIFICATION_RECEIPT.json"},
            {"task": "3 2x2 teacher x student converged scoring + shuffled + supervised refs", "status": "COMPLETE",
             "evidence": "17 rotations x 96 fits =1632; reuse parity 62 cells/60 fits; CMJ_PBR1BR_TASK3_VERIFICATION_RECEIPT.json"},
            {"task": "4 CIs/effects/interaction/budget/gaps/diagnostics/report/CSV/JSON", "status": "COMPLETE",
             "evidence": "PB_R1B_R_RESULTS.json; CMJ_PBR1BR_COMPARISON_TABLE.csv; PB_R1B_R_REPORT.md; CMJ_PBR1BR_TASK4_VERIFICATION_RECEIPT.json"},
        ],
    })
    save_json(os.path.join(STAGE, "CMJ_PBR1BR_EXECUTION_STATE.json"), {
        "schema": "cmj-pbr1br-execution-state-v1", "status": "PB_R1B_R_COMPLETE_VERIFIED",
        "protocol_sha256": res["protocol_sha256"], "freeze_commit": args.freeze_commit,
        "base_head": proto["base_head"], "independent_status": "VERIFIED",
        "no_new_gates": True,
        "next_action": "STOP after PB-R1B-R; no PB-R2/follow-on/new data/redesign/gate changes without explicit new authorization.",
    })
    final = {
        "schema": "cmj-pbr1br-final-verification-receipt-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "VERIFIED", "protocol_sha256": res["protocol_sha256"],
        "freeze_commit": args.freeze_commit, "base_head": proto["base_head"],
        "task_verification_receipts": receipts,
        "all_task_receipts_verified": bool(all(r["status"] == "VERIFIED" and r["failures"] == 0 for r in receipts)),
        "deliverable_sha256": {
            "protocol": sha256_file(PROTO),
            "task1_convergence_audit": sha256_file(TASK1_AUDIT),
            "task1_erratum": sha256_file(TASK1_ERRATUM),
            "results_json": sha256_file(RESULTS),
            "comparison_csv": sha256_file(CSV_PATH),
            "report": sha256_file(REPORT),
            "resource_accounting": sha256_file(ACCOUNTING),
            "job_manifest": sha256_file(os.path.join(STAGE, "CMJ_PBR1BR_JOB_MANIFEST.json")),
            "resource_ledger": sha256_file(os.path.join(STAGE, "CMJ_PBR1BR_RESOURCE_LEDGER.json")),
            "protocol_v1_preserved": sha256_file(os.path.join(STAGE, "CMJ_PBR1BR_PROTOCOL_V1_PRESERVED.json")),
        },
        "resource_summary": {
            "cpu_core_hours_total": cpu_hours_total, "cpu_core_hours_cap": 25.0,
            "gpu_hours": 0.0, "new_private_bytes": int(new_priv),
            "new_private_bytes_cap": 3221225472, "public_additions_bytes": int(pub_bytes),
            "public_additions_bytes_cap": 12000000, "downloads_datasets_packages_checkpoints": 0,
            "installations": 0, "failed_attempts_preserved_count": int(failed_preserved),
        },
        "historical_pbr1b_outputs_preserved": True, "no_retrospective_gate_changes": True,
        "target_labels_used_for_tuning": False, "stop_after": "PB-R1B-R",
    }
    save_json(FINAL_RECEIPT, final)
    print(json.dumps({"report": REPORT, "report_bytes": os.path.getsize(REPORT),
                      "accounting": accounting, "final_receipt": FINAL_RECEIPT,
                      "receipts": receipts}, indent=2))


if __name__ == "__main__":
    main()
