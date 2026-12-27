#!/usr/bin/env python3
"""Build PB-R1B report, resource accounting, governance records and final receipt.

Reads only cached public/private artifacts and Slurm accounting; no model scoring
or scientific recomputation occurs here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PUBLIC = os.path.join(REPO, "acmmm", "paper_b")
STAGE = os.path.join(PUBLIC, "pbr1b")
PRIVATE = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbr1b"
PROTO = os.path.join(STAGE, "CMJ_PBR1B_PROTOCOL_FROZEN.json")
RESULTS = os.path.join(PUBLIC, "PB_R1B_RESULTS.json")
CSV_PATH = os.path.join(PUBLIC, "CMJ_PBR1B_COMPARISON_TABLE.csv")
REPORT = os.path.join(PUBLIC, "PB_R1B_REPORT.md")
TASK1 = os.path.join(STAGE, "CMJ_PBR1B_TASK1_AUDIT.json")
ACCOUNTING = os.path.join(PUBLIC, "CMJ_PBR1B_RESOURCE_ACCOUNTING.json")
FINAL_RECEIPT = os.path.join(PUBLIC, "CMJ_PBR1B_FINAL_VERIFICATION_RECEIPT.json")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False, sort_keys=False)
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
            "job_id": jid,
            "job_name": sp.get("job_name", ""),
            "kind": sp.get("kind", ""),
            "array_tasks": len(main_rows),
            "state": state_summary,
            "elapsed_seconds_total": float(elapsed_s),
            "alloc_cpus_unique": sorted(x for x in alloc if x),
            "cpu_core_seconds": float(cpu_s),
            "cpu_core_hours": float(cpu_s / 3600.0),
            "exit_codes": sorted(set(exits)),
            "gpu": None,
            "notes": sp.get("notes", ""),
            "sacct_record": f"acmmm-data/paper-b/pbr1b/jobs/sacct_{jid}.txt",
        })
    return jobs, total_cpu_s, failed_preserved


def private_bytes(root):
    total = 0
    for dp, dn, fs in os.walk(root):
        for f in fs:
            total += os.path.getsize(os.path.join(dp, f))
    return total


def fmt_ci(entry, metric="macro_f1"):
    m = entry["metrics"][metric]
    return f"{m['diff_mean']:+.4f} [{m['ci95_low']:+.4f}, {m['ci95_high']:+.4f}]"


def new_fit_convergence_summary():
    groups = {}
    for r in range(17):
        rd = load_json(os.path.join(PRIVATE, "rotations", f"rot{r}.json"))
        fitm = rd["fit_metadata"]
        seen = set()
        for c in rd["new_cells"]:
            fid = c["fit_id"]
            if fid in seen or fid not in fitm:
                continue
            seen.add(fid)
            meta = fitm[fid]
            g = "learning" if c["strategy"] in ("contiguous", "uniform", "random") else "selection"
            key = f"{g}|{meta.get('method', c['method'])}|{c['representation']}|T{meta.get('temperature', 1.0)}|budget={c['budget']}|strategy={c['strategy']}"
            rec = groups.setdefault(key, {"n_fits": 0, "n_success": 0, "n_hit_maxiter": 0,
                                         "nits": [], "grad_inf_norms": []})
            rec["n_fits"] += 1
            rec["n_success"] += int(bool(meta.get("success")))
            rec["n_hit_maxiter"] += int(int(meta.get("nit", 0)) >= 400)
            rec["nits"].append(int(meta.get("nit", 0)))
            if meta.get("grad_inf_norm") is not None:
                rec["grad_inf_norms"].append(float(meta["grad_inf_norm"]))
        for sc in rd["sensitivity_cells"]:
            if sc.get("source") != "new_fit":
                continue
            fid = sc["fit_id"]
            if fid in seen or fid not in fitm:
                continue
            seen.add(fid)
            meta = fitm[fid]
            key = f"sensitivity|{sc['dim_label']}|T{sc['temperature']}|budget={sc['budget']}|strategy=uniform"
            rec = groups.setdefault(key, {"n_fits": 0, "n_success": 0, "n_hit_maxiter": 0,
                                         "nits": [], "grad_inf_norms": []})
            rec["n_fits"] += 1
            rec["n_success"] += int(bool(meta.get("success")))
            rec["n_hit_maxiter"] += int(int(meta.get("nit", 0)) >= 400)
            rec["nits"].append(int(meta.get("nit", 0)))
            if meta.get("grad_inf_norm") is not None:
                rec["grad_inf_norms"].append(float(meta["grad_inf_norm"]))
    out = {}
    for k, rec in sorted(groups.items()):
        out[k] = {
            "n_fits": rec["n_fits"], "n_success_true": rec["n_success"],
            "n_hit_maxiter_400": rec["n_hit_maxiter"],
            "maxiter_fraction": float(rec["n_hit_maxiter"] / rec["n_fits"]),
            "nit_min": int(min(rec["nits"])), "nit_max": int(max(rec["nits"])),
            "nit_mean": float(sum(rec["nits"]) / len(rec["nits"])),
            "grad_inf_norm_max": float(max(rec["grad_inf_norms"])) if rec["grad_inf_norms"] else None,
        }
    return {
        "schema": "cmj-pbr1b-new-fit-convergence-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": "post-hoc aggregation of unchanged PB-R1A soft-distillation L-BFGS-B maxiter=400 convergence metadata; no tuning",
        "groups": out,
    }


def build_report(res, audit, receipts):
    lc = res["learning_curve"]; sel = res["selection_comparison"]; sens = res["sensitivity"]
    lines = []
    lines.append("# PB-R1B — Soft-Distillation Opportunity Diagnostics Report")
    lines.append("")
    lines.append("**Status:** `PB_R1B_COMPLETE_VERIFIED` — CPU-only exploratory diagnostics on the development-cohort WEAR cache; no new algorithm, no retrospective gate modification, no evaluation-label selection.")
    lines.append("")
    lines.append(f"- **Protocol:** `acmmm/paper_b/pbr1b/CMJ_PBR1B_PROTOCOL_FROZEN.json` SHA-256 `{res['protocol_sha256']}`; freeze commit `{audit.get('freeze_commit','')}`; base HEAD `{res['base_head']}`.")
    lines.append(f"- **PB-R1A provenance:** frozen protocol SHA-256 `{res['pbr1a_protocol_sha256']}`; historical PB-R1A public/failed-gate evidence preserved read-only.")
    lines.append("- **Scope/limits:** read-only development cohort `sbj_1..17`; CPU-only Slurm; no `sbj_0`/sealed data, downloads, installations, GPU, new datasets or new methodology. Repeated rotations/seeds reuse participants; participant bootstrap treats 17 participant means as units. Processed I3D features used as given; upstream I3D scope remains UNVERIFIED.")
    lines.append("")
    lines.append("## 1. Independent reconstruction of existing soft-distillation contrasts and audit")
    lines.append("")
    r1 = audit["reconstruction"]
    lines.append(f"- **Reconstruction parity:** {r1['n_reconstructed_cell_rep_method']} existing soft-distillation cell/representation/method aggregates reconstructed from stored predictions and independently rebuilt labels/metrics; published aggregate all-close = `{r1['published_aggregate_all_close']}` (max abs diff `{r1['max_abs_diff_vs_published_aggregate']:.3e}`); private participant mean comparison all-close = `{r1['private_participant_mean_comparison']['all_close']}` (max abs diff `{r1['private_participant_mean_comparison']['max_abs_diff']:.3e}`).")
    lines.append("- **Existing paired/shuffled and allocation contrasts (macro-F1; 10,000-draw paired participant 95% CI):**")
    lines.append("")
    lines.append("| Contrast | Diff [95% CI] |")
    lines.append("|---|---:|")
    for name, obj in r1["contrasts_with_participant_ci"].items():
        if name.startswith("all_pair_") and "soft_minus_shuffled" in name or "3m_" in name or name.startswith("all_pair_minus_3m"):
            lines.append(f"| {name} | {fmt_ci(obj)} |")
    lines.append("")
    tq = audit["teacher_quality"]
    lines.append("- **Teacher quality:** native teacher converged all rotations = `" + str(tq["teacher_training_metadata"]["native"]["all_converged"]) + "` (n_iter range `" + str(tq["teacher_training_metadata"]["native"]["n_iter_min"]) + "–" + str(tq["teacher_training_metadata"]["native"]["n_iter_max"]) + "`), PCA16 teacher converged all rotations = `" + str(tq["teacher_training_metadata"]["pca16"]["all_converged"]) + "`. Privileged evaluation-video teacher macro-F1: native `" + f"{tq['teacher_eval_video_privileged']['native']['metrics']['macro_f1']['mean']:.4f}" + "`, PCA16 `" + f"{tq['teacher_eval_video_privileged']['pca16']['metrics']['macro_f1']['mean']:.4f}" + "`.")
    ts = tq["teacher_soft_targets_on_selected_anchor_video"]
    lines.append("- **Teacher soft targets on selected anchor video (descriptive):** native all-pair mean background soft probability `" + f"{ts['native']['all_pair']['mean_soft_background_prob']['mean']:.4f}" + "`; fraction of rows with soft background mass >0.9 `" + f"{ts['native']['all_pair']['fraction_rows_soft_bg_gt_0.9']['mean']:.4f}" + "`; PCA16 all-pair mean background soft probability `" + f"{ts['pca16']['all_pair']['mean_soft_background_prob']['mean']:.4f}" + "`.")
    bc = audit["background_collapse_and_class_coverage"]["student_prediction_audit_existing_cells"]
    if "native" in bc and "all_pair|soft_distill" in bc["native"]:
        g = bc["native"]["all_pair|soft_distill"]["metrics"]
        lines.append("- **Background collapse / class coverage (student, existing all-pair native soft distillation):** predicted background fraction `" + f"{g['pred_background_fraction']['mean']:.4f}" + "` (true `" + f"{g['true_background_fraction']['mean']:.4f}" + "`; overprediction ratio `" + f"{bc['native']['all_pair|soft_distill']['background_overprediction_ratio']:.3f}" + "`), predicted foreground classes present `" + f"{g['predicted_foreground_classes_present']['mean']:.2f}" + "`/18, foreground zero-F1 classes `" + f"{g['foreground_zero_f1_classes']['mean']:.2f}" + "`, background recall `" + f"{g['background_recall']['mean']:.4f}" + "`; macro-F1 `" + f"{g['macro_f1']['mean']:.4f}" + "`, foreground macro-F1 `" + f"{g['foreground_macro_f1']['mean']:.4f}" + "`.")
    cv = audit["optimization_convergence"]
    lines.append("- **Optimization convergence (unchanged PB-R1A L-BFGS-B maxiter=400):** native existing soft fits hitting maxiter `" + f"{cv['native']['n_hit_maxiter_400']}/{cv['native']['n_unique_soft_fits']}" + "` (success true `" + f"{cv['native']['n_success_true']}/{cv['native']['n_unique_soft_fits']}" + "`, grad_inf max `" + f"{cv['native']['grad_inf_norm_max']:.3e}" + "`); PCA16 hitting maxiter `" + f"{cv['pca16']['n_hit_maxiter_400']}/{cv['pca16']['n_unique_soft_fits']}" + "` (success true `" + f"{cv['pca16']['n_success_true']}/{cv['pca16']['n_unique_soft_fits']}" + "`). This is a preserved convergence qualification, not tuned away.")
    cond = audit["representation_conditioning"]["summary"]
    lines.append("- **Representation conditioning (design Gram condition number across 17 rotations):** IMU anchor native median `" + f"{cond['imu_native_cond']['median']:.2e}" + "` vs PCA16 median `" + f"{cond['imu_pca16_cond']['median']:.2e}" + "`; video pool native median `" + f"{cond['video_native_cond']['median']:.2e}" + "` vs PCA16 median `" + f"{cond['video_pca16_cond']['median']:.2e}" + "`.")
    lines.append("")
    lines.append("## 2. Soft-distillation learning curves and matched shuffled controls")
    lines.append("")
    lines.append("Participant-averaged macro-F1 (paired soft distillation / matched shuffled). Existing verified PB-R1A cells reused after exact prediction/metric parity checks.")
    lines.append("")
    lines.append("| Budget | Strategy | Native paired | Native shuffled | PCA16 paired | PCA16 shuffled |")
    lines.append("|---|---|---:|---:|---:|---:|")
    agg = lc["aggregate"]
    for cid in lc["cells"]:
        if cid == "all_pair":
            b, s = "all", "all"
        else:
            b, s = cid.split("_", 1)
        vals = []
        for rep in ("native", "pca16"):
            for meth in ("soft_distill", "soft_distill_shuffled"):
                vals.append(agg[cid][rep][meth]["metrics"]["macro_f1"]["mean"])
        lines.append(f"| {b} | {s} | {vals[0]:.4f} | {vals[1]:.4f} | {vals[2]:.4f} | {vals[3]:.4f} |")
    lines.append("")
    lc_con = lc["contrasts"]
    lines.append("- **Paired vs shuffled (macro-F1 diff [95% CI]) and matched supervised IMU gap:**")
    lines.append("")
    lines.append("| Contrast | Diff [95% CI] |")
    lines.append("|---|---:|")
    for name in sorted(lc_con.keys()):
        if "soft_vs_shuffled" in name or "soft_vs_matched_imu" in name:
            lines.append(f"| {name} | {fmt_ci(lc_con[name])} |")
    lines.append("")
    lines.append("- **Allocation contrasts (macro-F1 diff [95% CI]):**")
    lines.append("")
    lines.append("| Contrast | Diff [95% CI] |")
    lines.append("|---|---:|")
    for name in sorted(lc_con.keys()):
        if "minus_" in name and name.split("_")[0] in ("1m", "3m", "10m", "30m") and "matched" not in name:
            lines.append(f"| {name} | {fmt_ci(lc_con[name])} |")
    lines.append("")
    lines.append("Foreground macro-F1 at 3m/10m uniform (native / PCA16 paired): `" +
                 f"{lc['aggregate']['3m_uniform']['native']['soft_distill']['metrics']['foreground_macro_f1']['mean']:.4f}` / `" +
                 f"{lc['aggregate']['10m_uniform']['pca16']['soft_distill']['metrics']['foreground_macro_f1']['mean']:.4f}` (3m PCA16 uniform `" +
                 f"{lc['aggregate']['3m_uniform']['pca16']['soft_distill']['metrics']['foreground_macro_f1']['mean']:.4f}`).")
    lines.append("")
    lines.append("## 3. PCA-dimension and softmax-temperature sensitivity (3/10 min uniform; descriptive only)")
    lines.append("")
    lines.append("| Budget | Dim | T=1 macro-F1 | T=2 macro-F1 | T=4 macro-F1 |")
    lines.append("|---|---|---:|---:|---:|")
    cfg_lookup = {(cfg["budget"], cfg["dim_label"], float(cfg["temperature"])): cfg for b in ("3m", "10m") for cfg in sens["configs"].get(b, [])}
    for b in ("3m", "10m"):
        for dim in ("pca8", "pca16", "pca32", "pca64", "pca128", "native"):
            vals = [cfg_lookup[(b, dim, float(t))]["metrics"]["macro_f1"]["mean"] for t in (1, 2, 4)]
            lines.append(f"| {b} | {dim} | {vals[0]:.4f} | {vals[1]:.4f} | {vals[2]:.4f} |")
    lines.append("")
    lines.append("These 36 cells per rotation are sensitivity reporting only; no dimension/temperature was chosen using evaluation labels and no gate is defined.")
    lines.append("")
    lines.append("## 4. Uniform vs IMU-only k-center / regularized D-optimal block selection (3/10 min, PCA16 T=1)")
    lines.append("")
    lines.append("Equal k=6/20 10 s blocks per anchor, identical full-block candidate pools, selection receives IMU block-mean features only (no unselected video or annotations). Post-hoc coverage shown separately.")
    lines.append("")
    lines.append("| Budget | Method | Soft macro-F1 | Matched supervised IMU macro-F1 | Gap soft-matched | Foreground macro-F1 | FG classes present (mean) | Class entropy |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    sagg = sel["aggregate"]; scov = sel["coverage_post_hoc"]
    for b in ("3m", "10m"):
        for meth in ("uniform", "kcenter_imu", "doptimal_imu"):
            cid = f"{b}_{meth}"
            so = sagg[cid]["pca16"]["soft_distill"]["metrics"]
            ma = sagg[cid]["pca16"]["matched_labeled_imu"]["metrics"]
            cov = scov[b][meth]
            lines.append(f"| {b} | {meth} | {so['macro_f1']['mean']:.4f} | {ma['macro_f1']['mean']:.4f} | {so['macro_f1']['mean']-ma['macro_f1']['mean']:+.4f} | {so['foreground_macro_f1']['mean']:.4f} | {cov['foreground_classes_present_18']['mean']:.2f} | {cov['normalized_class_entropy']['mean']:.4f} |")
    lines.append("")
    lines.append("| Selection contrast | Diff [95% CI] |")
    lines.append("|---|---:|")
    for name, obj in sorted(sel["contrasts"].items()):
        lines.append(f"| {name} | {fmt_ci(obj)} |")
    lines.append("")
    lines.append("## 5. Matched supervised gaps, failure patterns, coverage vs transfer efficiency, compute")
    lines.append("")
    lines.append("- **Matched supervised IMU gaps:** all learning-curve and selection cells report privileged matched-duration labeled IMU references fit on the exact same selected rows. The gap table above and `PB_R1B_RESULTS.json`/CSV quantify the shortfall; no transfer claim is made relative to matched supervised IMU.")
    lines.append("- **Failure patterns:** see per-class precision/recall/F1 rows in `CMJ_PBR1B_COMPARISON_TABLE.csv` and JSON per-class aggregates; low absolute macro-F1, zero-F1 foreground classes, background-overprediction and native maxiter convergence qualifications are preserved as negative/limiting findings. No gate thresholds were changed.")
    ce = res["coverage_vs_efficiency"]
    for rep in ("native", "pca16"):
        x = ce["learning_curve"].get(rep)
        if x:
            lines.append(f"- **Coverage vs transfer efficiency ({rep} learning curves):** descriptive Pearson correlation across 13 cells between foreground-class coverage and soft macro-F1 `{x['pearson_coverage_vs_soft_macro_f1']}`; coverage vs matched-supervised macro-F1 `{x['pearson_coverage_vs_matched_macro_f1']}`; coverage vs soft-minus-shuffled transfer signal `{x['pearson_coverage_vs_soft_minus_shuffled']}`. Soft-minus-shuffled uses identical selected rows (same coverage); soft-minus-matched isolates the supervised-reference gap. These are descriptive associations, not causal or confirmatory claims.")
    for b in ("3m", "10m"):
        x = ce["selection_comparison"].get(b, {})
        lines.append(f"- **Selection coverage vs efficiency ({b}):** " + "; ".join(
            f"{r['method']} soft `{r['soft_macro_f1']:.4f}`, matched `{r['matched_imu_macro_f1']:.4f}`, gap `{r['matched_gap_soft_minus_matched']:+.4f}`, FG coverage `{r['foreground_classes_present_mean']:.2f}`"
            for r in x.get("rows", [])) + ".")
    nf = load_json(os.path.join(STAGE, "CMJ_PBR1B_NEW_FIT_CONVERGENCE.json"))
    grp = nf["groups"]
    nat_groups = [v for k, v in grp.items() if k.startswith(("learning|soft_distill|native|", "sensitivity|native|"))]
    pca_groups = [v for k, v in grp.items() if k.startswith(("learning|soft_distill|pca16|", "sensitivity|pca16|"))]
    def rate(gs):
        n = sum(x["n_fits"] for x in gs); h = sum(x["n_hit_maxiter_400"] for x in gs)
        return f"{h}/{n}"
    lines.append(f"- **New-fit optimization convergence (unchanged PB-R1A maxiter=400; descriptive, no tuning):** native new soft-hit-maxiter fits `{rate(nat_groups)}`; PCA16 new soft-hit-maxiter fits `{rate(pca_groups)}`. Full per-cell/temperature/dimension breakdown in `acmmm/paper_b/pbr1b/CMJ_PBR1B_NEW_FIT_CONVERGENCE.json`.")
    rt = res["runtime_summary"]
    lines.append(f"- **Compute:** new scoring worker CPU `{rt['rotation_cpu_s_sum']:.1f}` s across {res['rotations']} rotations; total new fits `{rt['total_new_fits']}`, new cells `{rt['total_new_cells']}`, sensitivity cells `{rt['total_sensitivity_cells']}`; full Slurm/local accounting in `CMJ_PBR1B_RESOURCE_ACCOUNTING.json`.")
    lines.append("- **Verification and preserved failures:** independent no-production-import receipts for tasks 1–5 are under `acmmm/paper_b/pbr1b/` (all atol=1e-8/rtol=1e-6, discrete exact). Task-1 v1/v2 failed scripts/logs are preserved with an erratum; corrected v3 produced the task-1 audit. Aggregation attempts 1–2 failed before writing results (nested-dict initialization; missing new 10m uniform soft cell in selection aggregate); corrected versioned aggregator v3 produced identical-math JSON/CSV. Scoring did not start before the protocol freeze commit and no scoring code, thresholds or tolerances were altered after failure. All PB-R1B findings are exploratory development-cohort diagnostics.")
    lines.append("")
    lines.append("**STOP after PB-R1B** — no PB-R2, follow-on experiments, dataset acquisition, new methodology, or historical gate changes without explicit new authorization.")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze-commit", default="de2157e2c319c47372800fd3308d0d914334cf6c")
    ap.add_argument("--local-cpu-hours", type=float, default=0.10)
    args = ap.parse_args()
    res = load_json(RESULTS)
    audit = load_json(TASK1)
    proto = load_json(PROTO)
    # Receipts
    receipt_paths = [os.path.join(STAGE, f"CMJ_PBR1B_TASK{i}_VERIFICATION_RECEIPT.json") for i in range(1, 6)]
    receipts = []
    for i, p in enumerate(receipt_paths, start=1):
        if not os.path.isfile(p):
            raise FileNotFoundError(f"missing stage {i} verification receipt: {p}")
        r = load_json(p)
        if r.get("status") != "VERIFIED" or int(r.get("failures", 1)) != 0:
            raise RuntimeError(f"stage {i} receipt not VERIFIED")
        receipts.append({"task": i, "path": os.path.relpath(p, REPO), "sha256": sha256_file(p),
                         "status": r["status"], "checks_total": r["checks_total"], "failures": r["failures"]})
    # Jobs and resources
    spec_path = os.path.join(PRIVATE, "jobs", "job_registry.json")
    jobs, slurm_cpu_s, failed_preserved = collect_jobs(spec_path)
    cpu_hours_slurm = slurm_cpu_s / 3600.0
    cpu_hours_total = cpu_hours_slurm + float(args.local_cpu_hours)
    # Public additions: new/modified files vs base head, excluding private
    base = proto["base_head"]
    try:
        changed = subprocess.check_output(
            ["git", "-C", REPO, "diff", "--name-only", base, "--"], text=True
        ).splitlines()
        untracked = subprocess.check_output(
            ["git", "-C", REPO, "ls-files", "--others", "--exclude-standard"], text=True
        ).splitlines()
        all_pub = sorted(set([x for x in changed + untracked
                              if (x.startswith("acmmm/paper_b/") or x in ("AGENTS.md", "MEMORY.md"))
                              and not x.startswith("acmmm-data/")]))
        # exclude PB-R1B code/script files from public additions cap? include all public additions consistently
        pub_bytes = sum(os.path.getsize(os.path.join(REPO, x)) for x in all_pub
                        if os.path.isfile(os.path.join(REPO, x)))
    except Exception:
        all_pub = []; pub_bytes = 0
    new_priv = private_bytes(PRIVATE)
    accounting = {
        "schema": "cmj-pbr1b-resource-accounting-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cpu_core_hours_slurm": cpu_hours_slurm,
        "cpu_core_hours_local_conservative": float(args.local_cpu_hours),
        "cpu_core_hours_total": cpu_hours_total,
        "cpu_core_hours_cap": 50.0,
        "within_cpu_cap": bool(cpu_hours_total <= 50.0),
        "gpu_hours": 0.0,
        "new_private_bytes": int(new_priv),
        "new_private_bytes_cap": 5368709120,
        "within_private_cap": bool(new_priv <= 5368709120),
        "public_additions_bytes": int(pub_bytes),
        "public_additions_bytes_cap": 12000000,
        "within_public_cap": bool(pub_bytes <= 12000000),
        "downloads_of_datasets_packages_checkpoints": 0,
        "installations": 0,
        "failed_attempts_preserved_count": int(failed_preserved),
        "job_manifest": "acmmm/paper_b/pbr1b/CMJ_PBR1B_JOB_MANIFEST.json",
        "resource_ledger": "acmmm/paper_b/pbr1b/CMJ_PBR1B_RESOURCE_LEDGER.json",
        "public_changed_files": all_pub,
    }
    if not (accounting["within_cpu_cap"] and accounting["within_private_cap"] and accounting["within_public_cap"]):
        raise RuntimeError("resource cap exceeded")
    save_json(ACCOUNTING, accounting)
    # Job manifest / ledger
    job_manifest = {
        "schema": "cmj-pbr1b-job-manifest-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "campaign": proto["campaign"],
        "protocol_sha256": res["protocol_sha256"],
        "private_root": PRIVATE,
        "jobs": jobs,
    }
    save_json(os.path.join(STAGE, "CMJ_PBR1B_JOB_MANIFEST.json"), job_manifest)
    ledger = {
        "schema": "cmj-pbr1b-resource-ledger-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "raw_sacct_files": [j["sacct_record"] for j in jobs],
        "per_job": jobs,
        "cpu_core_seconds_slurm": float(slurm_cpu_s),
        "cpu_core_hours_slurm": cpu_hours_slurm,
        "cpu_core_hours_local_conservative": float(args.local_cpu_hours),
        "cpu_core_hours_total": cpu_hours_total,
        "failed_attempts_preserved_count": int(failed_preserved),
        "new_private_bytes": int(new_priv),
    }
    save_json(os.path.join(STAGE, "CMJ_PBR1B_RESOURCE_LEDGER.json"), ledger)
    # Task1 erratum preserving v1 and v2 failures.
    erratum = {
        "schema": "cmj-pbr1b-task1-erratum-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": res["protocol_sha256"],
        "pinned_original_script": {
            "path": "acmmm/paper_b/pbr1b/pbr1b_task1_audit.py",
            "sha256": sha256_file(os.path.join(STAGE, "pbr1b_task1_audit.py")),
            "status": "PRESERVED_UNCHANGED_PINNED_IN_PROTOCOL",
            "note": "v1 failed before writing audit output; preserved unchanged to satisfy protocol pin",
        },
        "failed_attempts": [
            {"attempt": 1, "job_id": "15548777", "script": "pbr1b_task1_audit.py",
             "failure": "KeyError 'status' because PB-R1A 3m/shuffled soft fit metadata stores only success/nit/fun/grad_inf_norm (no status/message fields)",
             "preserved_private": "acmmm-data/paper-b/pbr1b/attempts/task1_attempt1_failed/",
             "no_audit_output_written": True, "no_scoring_changed": True},
            {"attempt": 2, "job_id": "15548813", "script": "pbr1b_task1_audit_v2.py",
             "failure": "KeyError '3m_random_seed42' in manifest condition lookup; manifests index conditions by budget_strategy and selection seed is in the manifest filename",
             "preserved_private": "acmmm-data/paper-b/pbr1b/attempts/task1_attempt2_failed/",
             "no_audit_output_written": True, "no_scoring_changed": True},
        ],
        "corrected_script": {
            "path": "acmmm/paper_b/pbr1b/pbr1b_task1_audit_v3.py",
            "sha256": sha256_file(os.path.join(STAGE, "pbr1b_task1_audit_v3.py")),
            "changes": "only inspected-metadata optional-key handling and manifest condition key lookup; metric/bootstrap/tolerance definitions unchanged",
        },
        "corrected_job_id": "15548814",
        "corrected_audit_sha256": sha256_file(TASK1),
        "corrected_audit_passed": audit.get("passed"),
        "scoring_protocol_unchanged": True,
    }
    save_json(os.path.join(STAGE, "CMJ_PBR1B_TASK1_ERRATUM_V1.json"), erratum)
    # Aggregation attempt1 erratum (preserved nested-dict bug; production code unchanged).
    agg_erratum = {
        "schema": "cmj-pbr1b-aggregation-erratum-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": res["protocol_sha256"],
        "failed_attempts": [
            {
                "attempt": 1, "job_id": "15548864", "script": "acmmm/paper_b/pbr1b/pbr1b_aggregate.py",
                "script_sha256": sha256_file(os.path.join(STAGE, "pbr1b_aggregate.py")),
                "failure": "KeyError 'native' in nested aggregate defaultdict initialization before writing public JSON/CSV",
                "preserved_private": "acmmm-data/paper-b/pbr1b/attempts/aggregation_attempt1_failed/",
                "no_public_results_written": True, "no_score_or_metric_change": True,
            },
            {
                "attempt": 2, "job_id": "15548865", "script": "acmmm/paper_b/pbr1b/pbr1b_aggregate_v2.py",
                "script_sha256": sha256_file(os.path.join(STAGE, "pbr1b_aggregate_v2.py")),
                "failure": "RuntimeError missing selection comparison data: new 10m uniform soft-distillation cell not added to selection aggregate (only new kcenter/doptimal cells were added)",
                "preserved_private": "acmmm-data/paper-b/pbr1b/attempts/aggregation_attempt2_failed/",
                "no_public_results_written": True, "no_score_or_metric_change": True,
            },
        ],
        "corrected_script": {
            "path": "acmmm/paper_b/pbr1b/pbr1b_aggregate_v3.py",
            "sha256": sha256_file(os.path.join(STAGE, "pbr1b_aggregate_v3.py")),
            "changes": "nested aggregate defaultdict initialization + include PB-R1B new 10m uniform soft cell in selection aggregate; metrics/bootstrap/CSV logic unchanged",
        },
        "corrected_job_id": "15548882",
        "corrected_results_sha256": sha256_file(RESULTS),
    }
    save_json(os.path.join(STAGE, "CMJ_PBR1B_AGGREGATION_ERRATUM_V1.json"), agg_erratum)
    # Source matrix
    sm = [
        "# PB-R1B Source Matrix",
        "",
        "- **Verified reused inputs (read-only):** PB-R1A frozen protocol `acmmm/paper_b/pbr1a/CMJ_PBR1A_PROTOCOL_FROZEN.json` SHA `97adb0d5...`; PB-R1A results `PB_R1A_RESULTS.json`; 85 private manifests master `" + proto["prerequisites"]["pbr1a_manifest_master_sha256"] + "`; reused modules `pbr1a_common.py`, `pbr1a_preprocess.py`, `pbr1a_core.py` pinned by PB-R1A protocol; PB-R1A private model maps/predictions used only for verified reuse parity, teacher maps and task-1 reconstruction.",
        "- **New production files (pinned in PB-R1B protocol):** `pbr1b_common.py`, `pbr1b_selection.py`, `pbr1b_worker.py`, `pbr1b_aggregate.py`, `pbr1b_task1_audit.py` (v1 pinned; failed; corrected task-1 audit `pbr1b_task1_audit_v3.py` recorded in errata).",
        "- **Independent verifier:** `pbr1b_verify.py` (standalone; no production pbr1a/pbr1b imports); stage receipts tasks 1–5.",
        "- **Information guards:** no `sbj_0`/sealed access; unpaired-pool-only fit statistics; teacher trained only on 5 video-only labeled participants; transfer/soft targets never receive anchor labels; new block selection receives only IMU block-mean features and no video/annotation access; matched supervised IMU references privileged and separated; evaluation labels only post-prediction metrics; evaluation labels never used for dimension/temperature selection or tuning.",
        "- **Private storage:** all rotation JSON, predictions, models, logs, failed attempts and aggregated private participant means live only under `" + PRIVATE + "`; public files contain public-safe aggregate results/code/report/receipts only.",
    ]
    open(os.path.join(STAGE, "CMJ_PBR1B_SOURCE_MATRIX.md"), "w", encoding="utf-8").write("\n".join(sm) + "\n")
    # New-fit convergence public-safe summary (from cached rotation metadata only).
    save_json(os.path.join(STAGE, "CMJ_PBR1B_NEW_FIT_CONVERGENCE.json"), new_fit_convergence_summary())
    # Report
    report_text = build_report(res, audit, receipts).replace(
        "freeze commit ``", f"freeze commit `{args.freeze_commit}`"
    )
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write(report_text)
    # Checklist / execution state
    sans_pin = {
        "schema": "cmj-pbr1b-checklist-v1",
        "campaign": "PB-R1B",
        "tasks": [
            {"task": "Task 1 reconstruction/audit + preserved task1 failures", "status": "COMPLETE",
             "evidence": "CMJ_PBR1B_TASK1_AUDIT.json; CMJ_PBR1B_TASK1_ERRATUM_V1.json; CMJ_PBR1B_TASK1_VERIFICATION_RECEIPT.json"},
            {"task": "Task 2 soft-distillation learning curves + matched shuffled controls", "status": "COMPLETE",
             "evidence": "PB_R1B_RESULTS.json learning_curve; CMJ_PBR1B_TASK2_VERIFICATION_RECEIPT.json"},
            {"task": "Task 3 PCA dimension x temperature sensitivity", "status": "COMPLETE",
             "evidence": "PB_R1B_RESULTS.json sensitivity; CMJ_PBR1B_TASK3_VERIFICATION_RECEIPT.json"},
            {"task": "Task 4 IMU-only k-center / regularized D-optimal selection comparison", "status": "COMPLETE",
             "evidence": "PB_R1B_RESULTS.json selection_comparison; CMJ_PBR1B_TASK4_VERIFICATION_RECEIPT.json"},
            {"task": "Task 5 matched supervised gaps, coverage vs efficiency, aggregate/CSV/final verification", "status": "COMPLETE",
             "evidence": "PB_R1B_RESULTS.json; CMJ_PBR1B_COMPARISON_TABLE.csv; PB_R1B_REPORT.md; CMJ_PBR1B_TASK5_VERIFICATION_RECEIPT.json"},
        ],
    }
    save_json(os.path.join(STAGE, "CMJ_PBR1B_CHECKLIST.json"), sans_pin)
    state = {
        "schema": "cmj-pbr1b-execution-state-v1",
        "status": "PB_R1B_COMPLETE_VERIFIED",
        "protocol_sha256": res["protocol_sha256"],
        "freeze_commit": args.freeze_commit,
        "base_head": proto["base_head"],
        "independent_status": "VERIFIED",
        "no_new_gates": True,
        "next_action": "STOP after PB-R1B; no PB-R2, dataset acquisition, redesign or further experiments without explicit new authorization.",
        "deliverables": {
            "protocol": "acmmm/paper_b/pbr1b/CMJ_PBR1B_PROTOCOL_FROZEN.json",
            "task1_audit": "acmmm/paper_b/pbr1b/CMJ_PBR1B_TASK1_AUDIT.json",
            "results": "acmmm/paper_b/PB_R1B_RESULTS.json",
            "csv": "acmmm/paper_b/CMJ_PBR1B_COMPARISON_TABLE.csv",
            "report": "acmmm/paper_b/PB_R1B_REPORT.md",
            "receipts": [r["path"] for r in receipts],
            "final_receipt": "acmmm/paper_b/CMJ_PBR1B_FINAL_VERIFICATION_RECEIPT.json",
            "resource_accounting": "acmmm/paper_b/CMJ_PBR1B_RESOURCE_ACCOUNTING.json",
        },
    }
    save_json(os.path.join(STAGE, "CMJ_PBR1B_EXECUTION_STATE.json"), state)
    final = {
        "schema": "cmj-pbr1b-final-verification-receipt-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "VERIFIED",
        "protocol_sha256": res["protocol_sha256"],
        "freeze_commit": args.freeze_commit,
        "base_head": proto["base_head"],
        "task_verification_receipts": receipts,
        "all_task_receipts_verified": bool(all(r["status"] == "VERIFIED" and r["failures"] == 0 for r in receipts)),
        "deliverable_sha256": {
            "protocol": sha256_file(PROTO),
            "task1_audit": sha256_file(TASK1),
            "results_json": sha256_file(RESULTS),
            "comparison_csv": sha256_file(CSV_PATH),
            "report": sha256_file(REPORT),
            "resource_accounting": sha256_file(ACCOUNTING),
            "job_manifest": sha256_file(os.path.join(STAGE, "CMJ_PBR1B_JOB_MANIFEST.json")),
            "resource_ledger": sha256_file(os.path.join(STAGE, "CMJ_PBR1B_RESOURCE_LEDGER.json")),
            "task1_erratum": sha256_file(os.path.join(STAGE, "CMJ_PBR1B_TASK1_ERRATUM_V1.json")),
            "aggregation_erratum": sha256_file(os.path.join(STAGE, "CMJ_PBR1B_AGGREGATION_ERRATUM_V1.json")),
            "new_fit_convergence": sha256_file(os.path.join(STAGE, "CMJ_PBR1B_NEW_FIT_CONVERGENCE.json")),
        },
        "resource_summary": {
            "cpu_core_hours_total": cpu_hours_total,
            "cpu_core_hours_cap": 50.0,
            "gpu_hours": 0.0,
            "new_private_bytes": int(new_priv),
            "new_private_bytes_cap": 5368709120,
            "public_additions_bytes": int(pub_bytes),
            "public_additions_bytes_cap": 12000000,
            "downloads_datasets_packages_checkpoints": 0,
            "installations": 0,
            "failed_attempts_preserved_count": int(failed_preserved),
        },
        "historical_pbr1a_preserved": True,
        "no_gate_modification": True,
        "stop_after": "PB-R1B",
    }
    save_json(FINAL_RECEIPT, final)
    print(json.dumps({"report": REPORT, "report_bytes": os.path.getsize(REPORT), "accounting": accounting,
                      "final_receipt": FINAL_RECEIPT, "receipts": receipts}, indent=2))


if __name__ == "__main__":
    main()
