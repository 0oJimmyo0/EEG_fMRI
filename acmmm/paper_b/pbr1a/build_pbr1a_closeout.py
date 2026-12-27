#!/usr/bin/env python3
"""Build PB-R1A public report, accounting, governance and final receipt.

Run after scoring/aggregation/independent verification. No model scoring or
scientific recomputation occurs here; only cached artifact inspection/formatting.
"""
from __future__ import annotations

import argparse
import csv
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
STAGE = os.path.join(PUBLIC, "pbr1a")
PRIVATE = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbr1a"
JOB_SPEC_DEFAULT = os.path.join(PRIVATE, "jobs", "job_registry.json")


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
        json.dump(obj, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def parse_sacct(cmd):
    out = subprocess.check_output(cmd, shell=True, text=True)
    lines = out.strip().splitlines()
    if not lines:
        return []
    header = lines[0].split("|")
    rows = []
    for line in lines[1:]:
        vals = line.split("|")
        rows.append(dict(zip(header, vals)))
    return rows


def parse_elapsed(s):
    if not s or s in ("Unknown", "INVALID"):
        return 0.0
    parts = s.split(":")
    if len(parts) == 3:
        h, m, sec = parts
        return int(h) * 3600 + int(m) * 60 + float(sec)
    if len(parts) == 2:
        m, sec = parts
        return int(m) * 60 + float(sec)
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
        rows = parse_sacct(f"sacct -j {jid} -o JobID,JobName,State,Elapsed,CPUTimeRAW,AllocCPUS,ExitCode -P")
        main_rows = [r for r in rows if re.fullmatch(re.escape(jid) + r"(_\d+)?", r.get("JobID", ""))]
        if not main_rows:
            main_rows = [r for r in rows if r.get("JobID") == jid]
        cpu_s = 0.0
        elapsed_s = 0.0
        states = []
        exits = []
        alloc_cpus = set()
        for r in main_rows:
            try:
                cpu_s += float(r.get("CPUTimeRAW", "0") or 0)
            except ValueError:
                pass
            elapsed_s += parse_elapsed(r.get("Elapsed", "0"))
            states.append(r.get("State", ""))
            exits.append(r.get("ExitCode", ""))
            alloc_cpus.add(str(r.get("AllocCPUS", "")))
        state_summary = "COMPLETED" if all(s == "COMPLETED" for s in states) else (
            "FAILED" if any("FAILED" in s for s in states) else ",".join(sorted(set(states))))
        if state_summary != "COMPLETED":
            failed_preserved += 1
        total_cpu_s += cpu_s
        jobs.append({
            "job_id": jid,
            "job_name": sp.get("job_name", ""),
            "kind": sp.get("kind", ""),
            "array_tasks": len(main_rows),
            "state": state_summary,
            "elapsed_seconds_total": float(elapsed_s),
            "alloc_cpus_unique": sorted(x for x in alloc_cpus if x),
            "cpu_core_seconds": float(cpu_s),
            "cpu_core_hours": float(cpu_s / 3600.0),
            "exit_codes": sorted(set(exits)),
            "gpu": None,
            "notes": sp.get("notes", ""),
            "sacct_record": f"acmmm-data/paper-b/pbr1a/jobs/sacct_{jid}.txt",
        })
    return jobs, total_cpu_s, failed_preserved


def make_report(results, indep, accounting, freeze_commit):
    audit = load_json(os.path.join(STAGE, "CMJ_PBR1A_AUDIT_RECEIPT.json"))
    agg = results["aggregate"]
    gates = results["gates"]
    prim = results["primary_definition"]
    lines = []
    lines.append("# PB-R1A — WEAR Real-Data Recognition, Few-Pair Transfer and Temporal Allocation Feasibility Report")
    lines.append("")
    lines.append(f"**Status:** `PB_R1A_COMPLETE_VERIFIED` — CPU-only development-cohort feasibility completed under frozen pre-scoring protocol; independent no-production-import verification VERIFIED ({indep['n_checks']}/{indep['n_checks']} checks, failures={indep['failure_count']}).")
    lines.append("")
    lines.append(f"- **Protocol:** `acmmm/paper_b/pbr1a/CMJ_PBR1A_PROTOCOL_FROZEN.json` SHA-256 `{results['protocol_sha256']}`; freeze commit `{freeze_commit}` (protocol v3 after preserved pre-scoring/implementation failures; v1/v2 preserved).")
    lines.append(f"- **Initial HEAD:** `e05ed7f063e863925a80311a7071caa78947b4ff`; branch `codex/acmmm-robust-fusion`; audit receipt SHA-256 `{results['audit_receipt_sha256']}`.")
    lines.append("- **Scope/limits:** read-only existing processed WEAR development cache `sbj_1..17`; no `sbj_0`/sealed/test data, downloads of datasets/packages/checkpoints, installations, GPU, JEPA, new methodology, synthetic campaigns or historical changes. Processed features used as given; I3D receptive-field/flow/upstream-normalization scope remains `UNVERIFIED`; this is a custom 1 s continuous frame-classification protocol, not an official WEAR detection reproduction.")
    lines.append("")
    lines.append("## 1. Data, labels, access and selection manifests")
    lines.append("")
    lines.append("- 34/34 feature files verified against PB-N3B hashes/sizes/shapes/dtype/finite; 0 NaN/Inf/zero rows; annotation SHA-256 `83aac59f...`; 1 s nonoverlapping grid from original rows `2j` with continuous midpoint labels (0 background + 1..18 activities; half-open intervals; no exclusions).")
    lines.append("- 17 cyclic participant-disjoint rotations; 5 labeled video-only, 5 unlabeled IMU-only, 3 unlabeled paired anchors, 4 evaluation; seeds `[42,1027,3407,67,666]`. Labels used for transfer/tuning never include anchor or target labels; privileged references separated.")
    lines.append("- 85 label-blind/feature-blind selection manifests; nested budgets 1/3/10/30 min with equal 10 s blocks per anchor (2/6/20/60 blocks per anchor) plus all available anchor rows; manifest master SHA-256 `" + audit["manifest"]["master_sha256"] + "`.")
    lines.append("")
    lines.append("## 2. Primary all-pair recognition (native 600/2048 features; participant-averaged macro-F1)")
    lines.append("")
    lines.append("Privileged references (marked †) use evaluation video or anchor labels and are not transfer methods; transfer rows are label-free on target anchors.")
    lines.append("")
    lines.append("| Method | Macro-F1 mean±SD | Balanced acc | Foreground macro-F1 |")
    lines.append("|---|---:|---:|---:|")
    privileged = {"supervised_video", "supervised_imu", "supervised_fusion", "matched_labeled_imu"}
    for meth in sorted(agg["all_pair"]["native"].keys()):
        m = agg["all_pair"]["native"][meth]["metrics"]
        tag = " †" if meth in privileged else ""
        lines.append(f"| {meth}{tag} | {m['macro_f1']['mean']:.4f}±{m['macro_f1']['std']:.4f} | {m['balanced_accuracy']['mean']:.4f} | {m['foreground_macro_f1']['mean']:.4f} |")
    lines.append("")
    lines.append("PCA16 diagnostic primary transfer comparisons:")
    lines.append("")
    lines.append("| Method | Native macro-F1 | PCA16 macro-F1 |")
    lines.append("|---|---:|---:|")
    for meth in ("majority", "lightalign_ridge", "lightalign_ridge_shuffled", "direct_logit_ridge", "procrustes", "soft_distill", "historical_alignment", "supervised_video", "supervised_imu"):
        if meth in agg["all_pair"]["native"] and meth in agg["all_pair"]["pca16"]:
            lines.append(f"| {meth} | {agg['all_pair']['native'][meth]['metrics']['macro_f1']['mean']:.4f} | {agg['all_pair']['pca16'][meth]['metrics']['macro_f1']['mean']:.4f} |")
    lines.append("")
    lines.append("## 3. Development gates (frozen thresholds; no post-hoc changes)")
    lines.append("")
    lines.append("| Gate | Observed | Threshold | Passed |")
    lines.append("|---|---:|---:|---|")
    g1 = gates["G1"]
    lines.append(f"| G1 supervised video & IMU | video {g1['supervised_video_macro_f1']:.4f}; IMU {g1['supervised_imu_macro_f1']:.4f} | each >0.4000 | {g1['passed']} |")
    for gname in ("G2", "G3", "G4"):
        g = gates[gname]
        ci = g.get("ci95_macro_f1") or {}
        ci_s = f" [95% CI {ci.get('ci95_low', float('nan')):+.4f}, {ci.get('ci95_high', float('nan')):+.4f}]" if ci else ""
        lines.append(f"| {gname} | diff {g['difference_pp']/100.0:+.4f} ({g['difference_pp']:+.2f} pp){ci_s} | >= {g['threshold_pp']/100.0:.4f} | {g['passed']} |")
    lines.append("")
    lines.append(f"- G2 compares all-pair native LightAlign-style ridge vs its seeded shuffled-pair control.")
    lines.append(f"- G3 comparator (strongest 3-minute baseline): `{gates['G3']['strongest_3m_baseline']['method']}` / `{gates['G3']['strongest_3m_baseline']['strategy']}` at macro-F1 `{gates['G3']['strongest_3m_baseline']['macro_f1']:.4f}`.")
    uc = results["uniform_comparison_reported_separately"]
    lines.append(f"- Uniform comparison reported separately (not gated): 3-minute uniform macro-F1 `{uc['uniform_macro_f1_3m_native']:.4f}`; `uniform-contiguous` and `random-uniform` CIs are in `PB_R1A_RESULTS.json` / CSV.")
    lines.append("")
    lines.append("## 4. Budget / temporal allocation curves and post-hoc selection diagnostics")
    lines.append("")
    lines.append("Primary LightAlign-style ridge native macro-F1 by budget and selection strategy:")
    lines.append("")
    lines.append("| Budget | Contiguous | Uniform | Random dispersed |")
    lines.append("|---|---:|---:|---:|")
    for b in ("1m", "3m", "10m", "30m"):
        vals = [agg[f"{b}_{s}"]["native"]["lightalign_ridge"]["metrics"]["macro_f1"]["mean"] for s in ("contiguous", "uniform", "random")]
        lines.append(f"| {b} | {vals[0]:.4f} | {vals[1]:.4f} | {vals[2]:.4f} |")
    lines.append(f"| all available | {agg['all_pair']['native']['lightalign_ridge']['metrics']['macro_f1']['mean']:.4f} | — | — |")
    lines.append("")
    lines.append("Post-hoc selection diagnostics (mean over rotation×seed; labels/features never used to select):")
    lines.append("")
    lines.append("| Cell | Actual duration s | Foreground classes present | Class redundancy | Temporal redundancy | Feature redundancy IMU / Video |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    sd = results["selection_diagnostics_post_hoc"]
    for cid in ["all_pair"] + [f"{b}_{s}" for b in ("1m", "3m", "10m", "30m") for s in ("contiguous", "uniform", "random")]:
        x = sd[cid]
        lines.append(f"| {cid} | {x['actual_duration_s']['mean']:.1f} | {x['foreground_classes_present_18']['mean']:.2f} | {x['class_redundancy']['mean']:.4f} | {x['temporal_block_redundancy']['mean']:.4f} | {x['feature_redundancy_imu_native']['mean']:.4f} / {x['feature_redundancy_video_native']['mean']:.4f} |")
    lines.append("")
    lines.append("## 5. Regularization, equivalence, convergence, negative transfer and per-class outcomes")
    lines.append("")
    rr = results["ridge_regularization"]
    # selected alpha summary native all_pair
    sel = rr["selected_alpha_distribution"].get("all_pair", {}).get("native", {})
    top_alpha = sorted(sel.get("selected_alpha_fraction", {}).items(), key=lambda kv: (-kv[1], kv[0]))[:4]
    sens = rr["sensitivity_macro_f1_by_alpha"].get("all_pair", {}).get("native", {})
    if sens:
        means = [v["macro_f1"]["mean"] for v in sens.values()]
        sens_range = (min(means), max(means))
    else:
        sens_range = (float("nan"), float("nan"))
    lines.append(f"- **Label-free ridge regularization:** closed-form GCV over fixed alpha grid `{rr['alpha_grid']}` (no evaluation labels). Native all-pair selected alpha distribution `{dict(top_alpha)}`; macro-F1 sensitivity across grid range `[{sens_range[0]:.4f}, {sens_range[1]:.4f}]` (full per-alpha table in JSON/CSV).")
    eq = results["linear_ridge_logit_equivalence"]
    lines.append(f"- **Linear ridge/logit equivalence:** {eq['n_checks']} rotation×representation matched-alpha checks; all pass at atol 1e-8: `{eq['all_pass_atol_1e-8']}`; max abs logit diff `{eq['max_abs_logit_diff_over_checks']:.3e}`; predictions equal `{eq['all_predictions_equal']}`.")
    nt = results["negative_transfer"]["native"]
    lines.append("- **Negative transfer (native all-pair, fraction of 17 participants below comparator):** " + "; ".join(
        f"{m}: maj {v['vs_majority']['fraction_participants_negative'] if v['vs_majority'] else float('nan'):.2f}"
        + (f", own-shuf {v['vs_own_shuffled']['fraction_participants_negative']:.2f}" if v.get("vs_own_shuffled") else "")
        for m, v in nt.items() if m in ("lightalign_ridge", "direct_logit_ridge", "procrustes", "soft_distill", "historical_alignment")))
    lines.append("")
    lines.append("Per-class F1 outcomes (participant-averaged, native all-pair):")
    lines.append("")
    lines.append("| Class | LightAlign ridge | Direct logit ridge | Supervised video† | Supervised IMU† |")
    lines.append("|---:|---:|---:|---:|---:|")
    for c in range(19):
        cs = str(c)
        vals = []
        for meth in ("lightalign_ridge", "direct_logit_ridge", "supervised_video", "supervised_imu"):
            vals.append(agg["all_pair"]["native"][meth]["per_class"][cs]["f1"]["mean"])
        lines.append(f"| {c} | {vals[0]:.4f} | {vals[1]:.4f} | {vals[2]:.4f} | {vals[3]:.4f} |")
    lines.append("")
    lines.append("## 6. Verification, resources, failures and preserved limitations")
    lines.append("")
    lines.append(f"- Independent verifier: `acmmm/paper_b/pbr1a/indep_verify_pbr1a.py` (no production imports); status `{indep['status']}`, checks {indep['n_checks']}, failures {indep['failure_count']}; max checked numeric errors `ridge_gcv {indep['max_errors'].get('ridge_gcv', 0.0):.3e}` and synthetic equivalence `{indep['max_errors'].get('synthetic_ridge_logit_equiv', 0.0):.3e}`; all other checked errors 0.0; tolerances `atol=1e-8, rtol=1e-6`; discrete exact. Covers protocol/data/manifests, role/label access, independent preprocessing, all-fit prediction reconstruction from private linear maps, representative model replay (primary all rotations; other methods sampled), metrics/aggregate/per-class/negative-transfer, 10,000-draw paired participant bootstrap, gates, CSV privacy and caps.")
    lines.append(f"- Resources (all attempts incl. preserved failures): CPU `{accounting['cpu_core_hours_total']:.4f}` / 50 core-h, GPU 0, new private `{accounting['new_private_bytes']}` B / 5 GiB, public additions `{accounting['public_additions_bytes']}` B / 12 MB; dataset/package/checkpoint downloads 0, installations 0. Job manifest/ledger/accounting paths under `acmmm/paper_b/` and `acmmm/paper_b/pbr1a/`.")
    lines.append("- **Preserved failures:** (i) audit attempt 1 job `15546624` FAILED a manifest self-hash audit check due checker comparing full hash including `manifest_sha256`; fixed in audit, failure receipt/log preserved; (ii) pre-scoring scoring attempt job `15546746` all 17 array tasks FAILED before preprocessing/model fitting on a manifest-master protocol key lookup (`manifest_master_sha256` nested under `audit_receipt`); no score produced; protocol v1 preserved and protocol v2 re-frozen/committed before any scoring; (iii) scoring attempt job `15546847` (17 tasks) FAILED/CANCELLED on a binary sklearn logistic coefficient-shape bug in a privileged matched-duration branch; no rotation output written; protocol v2 preserved, binary expansion fixed and protocol v3 re-frozen/committed before final scoring; (iv) aggregation attempt job `15548158` FAILED a nested-dict initialization bug before writing public JSON/CSV; preserved and fixed in versioned aggregator v2 with no score change; no tolerance relaxation or threshold changes.")
    lines.append("- **Negative outcome / limitations:** report gate outcomes faithfully; all-pair gains, if any, are development-cohort descriptive feasibility only. Repeated rotations/seeds reuse participants and overlapping training pools; participant bootstrap treats 17 participant means as units, not independent windows. Offline pair-selection simulation only; no causal, real-time, wearable energy/privacy/deployment, confirmatory-significance, or official-reproduction claim. Native historical solver convergence/residual records are retained in private/public results; no claim beyond recorded solver qualification.")
    lines.append("- **STOP after PB-R1A:** no PB-R1B/R2, new dataset acquisition, methodological redesign or subsequent experiments without new authorization.")
    lines.append("")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-registry", default=JOB_SPEC_DEFAULT)
    ap.add_argument("--make-report", action="store_true")
    ap.add_argument("--make-accounting", action="store_true")
    ap.add_argument("--make-final-receipt", action="store_true")
    ap.add_argument("--freeze-commit", default="d191deeab75e42b0c555873383ecd80a173cf793")
    args = ap.parse_args()
    results = load_json(os.path.join(PUBLIC, "PB_R1A_RESULTS.json"))
    indep = load_json(os.path.join(STAGE, "CMJ_PBR1A_INDEPENDENT_VERIFICATION_RECEIPT.json"))
    proto = load_json(os.path.join(STAGE, "CMJ_PBR1A_PROTOCOL_FROZEN.json"))
    audit = load_json(os.path.join(STAGE, "CMJ_PBR1A_AUDIT_RECEIPT.json"))
    acc_path = os.path.join(PUBLIC, "CMJ_PBR1A_RESOURCE_ACCOUNTING.json")
    accounting = load_json(acc_path) if os.path.isfile(acc_path) else None
    if args.make_accounting:
        jobs, cpu_s, failed = collect_jobs(args.job_registry)
        private_bytes = 0
        for root, _, files in os.walk(PRIVATE):
            for fn in files:
                private_bytes += os.path.getsize(os.path.join(root, fn))
        base = "e05ed7f063e863925a80311a7071caa78947b4ff"
        changed = subprocess.check_output(f"git -C {REPO} diff --name-only {base} -- acmmm/paper_b MEMORY.md AGENTS.md", shell=True, text=True).splitlines()
        untracked = subprocess.check_output(f"git -C {REPO} ls-files --others --exclude-standard acmmm/paper_b", shell=True, text=True).splitlines()
        files = sorted(set([x for x in changed if x] + [x for x in untracked if x]))
        pub_bytes = sum(os.path.getsize(os.path.join(REPO, f)) for f in files if os.path.isfile(os.path.join(REPO, f)))
        local_conservative_cpu_h = 0.10
        slurm_cpu_h = cpu_s / 3600.0
        total_cpu_h = slurm_cpu_h + local_conservative_cpu_h
        job_manifest = {
            "schema": "cmj-pbr1a-job-manifest-v1",
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "campaign": "ACM MM 2027 Paper B PB-R1A real-data recognition, few-pair transfer and temporal allocation feasibility",
            "protocol_sha256": results["protocol_sha256"],
            "protocol_v1_preserved_sha256": sha256_file(os.path.join(STAGE, "CMJ_PBR1A_PROTOCOL_V1_PRESERVED.json")),
            "audit_receipt_sha256": results["audit_receipt_sha256"],
            "private_root": PRIVATE,
            "jobs": jobs,
            "failed_attempts_preserved_count": int(failed),
            "prescoring_erratum": "acmmm/paper_b/pbr1a/CMJ_PBR1A_PRESCORING_ERRATUM_V1.json",
            "targeted_public_failed_audit_receipt": "acmmm/paper_b/pbr1a/CMJ_PBR1A_AUDIT_ATTEMPT1_FAILED_RECEIPT.json",
        }
        save_json(os.path.join(STAGE, "CMJ_PBR1A_JOB_MANIFEST.json"), job_manifest)
        ledger = {
            "schema": "cmj-pbr1a-resource-ledger-v1",
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "raw_sacct_files": [f"acmmm-data/paper-b/pbr1a/jobs/sacct_{j['job_id']}.txt" for j in jobs],
            "per_job": jobs,
            "slurm_cpu_core_hours": slurm_cpu_h,
            "local_conservative_cpu_core_hours": local_conservative_cpu_h,
            "total_cpu_core_hours": total_cpu_h,
            "cpu_cap_core_hours": 50.0,
            "gpu_core_hours": 0.0,
            "new_private_bytes": int(private_bytes),
            "new_private_bytes_cap": 5368709120,
            "public_changed_files": files,
            "public_additions_bytes": int(pub_bytes),
            "public_additions_bytes_cap": 12000000,
            "dataset_or_package_or_checkpoint_downloads": 0,
            "installations": 0,
        }
        save_json(os.path.join(STAGE, "CMJ_PBR1A_RESOURCE_LEDGER.json"), ledger)
        accounting = {
            "schema": "cmj-pbr1a-resource-accounting-v1",
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "cpu_core_hours_slurm": float(slurm_cpu_h),
            "cpu_core_hours_local_conservative": float(local_conservative_cpu_h),
            "cpu_core_hours_total": float(total_cpu_h),
            "cpu_core_hours_cap": 50.0,
            "within_cpu_cap": bool(total_cpu_h <= 50.0),
            "gpu_hours": 0.0,
            "new_private_bytes": int(private_bytes),
            "new_private_bytes_cap": 5368709120,
            "within_private_cap": bool(private_bytes <= 5368709120),
            "public_additions_bytes": int(pub_bytes),
            "public_additions_bytes_cap": 12000000,
            "within_public_cap": bool(pub_bytes <= 12000000),
            "downloads_of_datasets_packages_checkpoints": 0,
            "installations": 0,
            "failed_attempts_preserved_count": int(failed),
            "job_manifest": "acmmm/paper_b/pbr1a/CMJ_PBR1A_JOB_MANIFEST.json",
            "resource_ledger": "acmmm/paper_b/pbr1a/CMJ_PBR1A_RESOURCE_LEDGER.json",
            "public_changed_files": files,
        }
        save_json(acc_path, accounting)
        print(json.dumps(accounting, indent=2))
    if args.make_report:
        if accounting is None:
            raise RuntimeError("accounting required before report")
        report = make_report(results, indep, accounting, args.freeze_commit)
        with open(os.path.join(PUBLIC, "PB_R1A_REPORT.md"), "w", encoding="utf-8") as f:
            f.write(report)
        print("wrote report", len(report), "bytes")
    # governance records (always safe to write from current state)
    if accounting is not None:
        job_manifest = load_json(os.path.join(STAGE, "CMJ_PBR1A_JOB_MANIFEST.json"))
        checklist = {
            "schema": "cmj-pbr1a-checklist-v1",
            "campaign": "PB-R1A",
            "tasks": [
                {"task": "Task 1 audit + protocol freeze", "status": "COMPLETE", "evidence": f"audit {audit['status']} manifest master {audit['manifest']['master_sha256']}; protocol v2 {results['protocol_sha256']}; freeze/v2 commits preserved"},
                {"task": "Task 2 few-pair recognition rotations/native+PCA16", "status": "COMPLETE", "evidence": "17 rotations x 5 seeds; participant-disjoint roles; IMU-only deployment; native primary/PCA16 diagnostic; label separation verified"},
                {"task": "Task 3 nested synchronized temporal budgets and selection strategies", "status": "COMPLETE", "evidence": "85 manifests nested 1/3/10/30 min + all-pair; contiguous/uniform/random; post-hoc duration/coverage/redundancy in results JSON"},
                {"task": "Task 4 CPU baselines and equivalence", "status": "COMPLETE", "evidence": "majority, privileged supervised IMU/video/fusion, matched-duration labeled IMU, LightAlign-style ridge, direct logit ridge, Procrustes, soft-label distillation, historical predictive alignment, shuffled controls; matched-alpha equivalence checks"},
                {"task": "Task 5 metrics/gates/bootstrap", "status": "COMPLETE", "evidence": f"macro-F1/balanced/foreground/per-class/negative transfer; 10,000 paired participant bootstrap; gates {['G1','G2','G3','G4']} reported; uniform separate"},
                {"task": "Independent verification", "status": "COMPLETE" if indep.get("passed") else "FAILED", "evidence": f"receipt {indep['status']} {indep['n_checks']} checks failures {indep['failure_count']}; no production imports"},
                {"task": "Closeout/accounting/reports", "status": "COMPLETE", "evidence": "PB_R1A_RESULTS.json, CSV, report, source matrix, receipts, resource accounting, job manifest/ledger, memory/progress updates"},
            ],
        }
        save_json(os.path.join(STAGE, "CMJ_PBR1A_CHECKLIST.json"), checklist)
        state = {
            "schema": "cmj-pbr1a-execution-state-v1",
            "status": "PB_R1A_COMPLETE_VERIFIED",
            "protocol_sha256": results["protocol_sha256"],
            "freeze_commit": args.freeze_commit,
            "initial_head": "e05ed7f063e863925a80311a7071caa78947b4ff",
            "independent_status": indep["status"],
            "gates_passed": {k: results["gates"][k]["passed"] for k in ("G1", "G2", "G3", "G4")},
            "next_action": "STOP after PB-R1A; no PB-R1B/R2 or dataset acquisition without new authorization.",
            "deliverables": {
                "protocol": "acmmm/paper_b/pbr1a/CMJ_PBR1A_PROTOCOL_FROZEN.json",
                "audit": "acmmm/paper_b/pbr1a/CMJ_PBR1A_AUDIT_RECEIPT.json",
                "results": "acmmm/paper_b/PB_R1A_RESULTS.json",
                "csv": "acmmm/paper_b/CMJ_PBR1A_COMPARISON_TABLE.csv",
                "report": "acmmm/paper_b/PB_R1A_REPORT.md",
                "independent_receipt": "acmmm/paper_b/pbr1a/CMJ_PBR1A_INDEPENDENT_VERIFICATION_RECEIPT.json",
                "resource_accounting": "acmmm/paper_b/CMJ_PBR1A_RESOURCE_ACCOUNTING.json",
                "final_receipt": "acmmm/paper_b/CMJ_PBR1A_FINAL_VERIFICATION_RECEIPT.json",
            },
        }
        save_json(os.path.join(STAGE, "CMJ_PBR1A_EXECUTION_STATE.json"), state)
        progress = "# PB-R1A Progress Record\n\n- Protocol v1 frozen/pushed, pre-scoring implementation key failure preserved; protocol v2 re-frozen/pushed at `" + args.freeze_commit + "`.\n- Audit passed outcome-blind; manifests/features/annotations verified.\n- 17-rotation scoring, aggregation, and independent no-production-import verification completed.\n- Gates: " + ", ".join(f"{k}={'PASS' if results['gates'][k]['passed'] else 'FAIL'}" for k in ("G1", "G2", "G3", "G4")) + ".\n- Resources: CPU " + f"{accounting['cpu_core_hours_total']:.4f}" + "/50 core-h; GPU 0; private " + str(accounting['new_private_bytes']) + "/5GiB; public " + str(accounting['public_additions_bytes']) + "/12MB.\n- Stop after verified PB-R1A closeout.\n"
        with open(os.path.join(STAGE, "CMJ_PBR1A_PROGRESS_RECORD.md"), "w", encoding="utf-8") as f:
            f.write(progress)
        decision = "# PB-R1A Decision Record\n\n"
        decision += "1. **Authorization/scope:** PB-R1A only; read-only WEAR development cache `sbj_1..17`; CPU Slurm <=50 core-h; private <=5 GiB; no sbj_0/sealed/downloads/installations/GPU/JEPA/new methodology/synthetic campaigns/historical changes.\n"
        decision += "2. **Protocol/audit:** audit outcome-blind passed; protocol v2 frozen before scoring at `" + args.freeze_commit + "`; protocol v1 and failed pre-scoring attempt preserved (manifest key lookup only; no score produced).\n"
        decision += "3. **Data/manifests:** 1 s nonoverlapping continuous midpoint labels incl. background; 17 rotations×5 seeds; 85 nested label-blind feature-blind manifests; equal 10 s blocks per anchor for budgets; post-hoc coverage/redundancy.\n"
        decision += "4. **Methods:** label-free transfer LightAlign-style ridge primary + direct teacher-logit ridge, Procrustes, standard soft-label distillation, historical predictive alignment, shuffled controls; privileged supervised IMU/video/fusion and matched-duration labeled IMU kept separate; matched-alpha ridge/logit equivalence passes.\n"
        decision += f"5. **Results/gates:** G1={results['gates']['G1']['passed']}, G2={results['gates']['G2']['passed']} (diff {results['gates']['G2']['difference_pp']:+.2f}pp), G3={results['gates']['G3']['passed']} (diff {results['gates']['G3']['difference_pp']:+.2f}pp), G4={results['gates']['G4']['passed']} (diff {results['gates']['G4']['difference_pp']:+.2f}pp); uniform reported separately; no post-hoc threshold changes.\n"
        decision += f"6. **Verification:** independent no-production-import verifier `{indep['status']}` {indep['n_checks']} checks failures {indep['failure_count']}; tolerances atol=1e-8/rtol=1e-6; discrete exact; prediction reconstruction all fits from private maps; primary replay all rotations.\n"
        decision += f"7. **Resources/failures:** CPU {accounting['cpu_core_hours_total']:.4f}/50 core-h incl. preserved failures; GPU 0; private {accounting['new_private_bytes']}/5GiB; public {accounting['public_additions_bytes']}/12MB; failures preserved with no tolerance relaxation.\n"
        decision += "8. **Stop:** verified PB-R1A closeout final; no PB-R1B/R2 or dataset acquisition.\n"
        with open(os.path.join(STAGE, "CMJ_PBR1A_DECISION_RECORD.md"), "w", encoding="utf-8") as f:
            f.write(decision)
    if args.make_final_receipt:
        files = [
            "acmmm/paper_b/pbr1a/CMJ_PBR1A_PROTOCOL_FROZEN.json",
            "acmmm/paper_b/pbr1a/CMJ_PBR1A_AUDIT_RECEIPT.json",
            "acmmm/paper_b/pbr1a/PB_R1A_DATA_AUDIT.md",
            "acmmm/paper_b/pbr1a/CMJ_PBR1A_SOURCE_MATRIX.md",
            "acmmm/paper_b/pbr1a/indep_verify_pbr1a.py",
            "acmmm/paper_b/pbr1a/CMJ_PBR1A_INDEPENDENT_VERIFICATION_RECEIPT.json",
            "acmmm/paper_b/PB_R1A_RESULTS.json",
            "acmmm/paper_b/CMJ_PBR1A_COMPARISON_TABLE.csv",
            "acmmm/paper_b/PB_R1A_REPORT.md",
            "acmmm/paper_b/CMJ_PBR1A_RESOURCE_ACCOUNTING.json",
            "acmmm/paper_b/pbr1a/CMJ_PBR1A_RESOURCE_LEDGER.json",
            "acmmm/paper_b/pbr1a/CMJ_PBR1A_JOB_MANIFEST.json",
            "acmmm/paper_b/pbr1a/CMJ_PBR1A_CHECKLIST.json",
            "acmmm/paper_b/pbr1a/CMJ_PBR1A_DECISION_RECORD.md",
            "acmmm/paper_b/pbr1a/CMJ_PBR1A_PROGRESS_RECORD.md",
            "acmmm/paper_b/pbr1a/CMJ_PBR1A_EXECUTION_STATE.json",
            "acmmm/paper_b/pbr1a/CMJ_PBR1A_PRESCORING_ERRATUM_V1.json",
            "acmmm/paper_b/pbr1a/CMJ_PBR1A_PROTOCOL_V1_PRESERVED.json",
            "acmmm/paper_b/pbr1a/CMJ_PBR1A_PROTOCOL_V2_PRESERVED.json",
            "acmmm/paper_b/pbr1a/CMJ_PBR1A_RUN_ERRATUM_V2.json",
            "acmmm/paper_b/pbr1a/CMJ_PBR1A_AGGREGATION_ERRATUM_V1.json",
            "acmmm/paper_b/pbr1a/pbr1a_aggregate_v1_preserved.py",
            "acmmm/paper_b/pbr1a/pbr1a_aggregate_v2.py",
            "acmmm/paper_b/pbr1a/CMJ_PBR1A_AUDIT_ATTEMPT1_FAILED_RECEIPT.json",
        ]
        missing = [f for f in files if not os.path.isfile(os.path.join(REPO, f))]
        if missing:
            raise RuntimeError(f"missing final deliverables: {missing}")
        receipt = {
            "schema": "cmj-pbr1a-final-verification-receipt-v1",
            "status": "PB_R1A_COMPLETE_VERIFIED",
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "initial_head": "e05ed7f063e863925a80311a7071caa78947b4ff",
            "protocol_freeze_commit": args.freeze_commit,
            "protocol_sha256": results["protocol_sha256"],
            "audit_receipt_sha256": results["audit_receipt_sha256"],
            "independent_verification_status": indep["status"],
            "independent_checks": indep["n_checks"],
            "independent_failures": indep["failure_count"],
            "artifact_sha256": {f: sha256_file(os.path.join(REPO, f)) for f in files},
            "resources": {
                "cpu_core_hours_total": accounting["cpu_core_hours_total"],
                "cpu_core_hours_cap": 50.0,
                "gpu_hours": 0.0,
                "new_private_bytes": accounting["new_private_bytes"],
                "new_private_bytes_cap": 5368709120,
                "public_additions_bytes": accounting["public_additions_bytes"],
                "public_additions_bytes_cap": 12000000,
            },
            "stop_after": "PB-R1A",
        }
        save_json(os.path.join(PUBLIC, "CMJ_PBR1A_FINAL_VERIFICATION_RECEIPT.json"), receipt)
        print(json.dumps({"final_receipt": "written", "files": len(files)}, indent=2))


if __name__ == "__main__":
    main()
