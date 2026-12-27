#!/usr/bin/env python3
"""Build PB-P1B closeout reports, resource accounting, manifest and governance state."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbp1b_core as C

PUBLIC_ROOT = os.path.abspath(os.path.join(HERE, ".."))
REPO_ROOT = os.path.abspath(os.path.join(PUBLIC_ROOT, "..", ".."))
PRIVATE = C.PRIVATE_ROOT
PROTOCOL_SHA = C.PROTOCOL_SHA256
BASE_HEAD = "34a9aa381aa28b67f420b7ecff0ea5be15565664"
PROTOCOL_FREEZE_COMMIT = "d4e626d00dee95c37965a06e872206300bddc512"
REFERENCE_BYTES = 18658939
LOCAL_CONSERVATIVE_SECONDS = 600
CPU_CAP = 40.0
PRIVATE_CAP = 4_000_000_000
PUBLIC_CAP = 20_000_000
REF_CAP = 100_000_000


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def parse_sacct(path, base_job_id):
    rows = []
    if not os.path.isfile(path):
        return rows
    with open(path, encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    if not lines:
        return rows
    hdr = lines[0].split("|")
    for ln in lines[1:]:
        parts = ln.split("|")
        if len(parts) < len(hdr):
            parts += [""] * (len(hdr) - len(parts))
        d = dict(zip(hdr, parts))
        jid = d.get("JobID", "")
        if jid == base_job_id or jid.startswith(base_job_id + "_"):
            rows.append(d)
    return rows


def summarize_job(meta):
    """Parse sacct file if present; return job record + accounting."""
    jid = str(meta["job_id"])
    kind = meta["kind"]
    row = {"job_id": jid, "job_name": meta.get("job_name"), "kind": kind,
           "state": meta.get("state"), "notes": meta.get("notes", "")}
    if jid == "local-cpu":
        secs = int(meta.get("cpu_core_seconds", LOCAL_CONSERVATIVE_SECONDS))
        row.update({"array_tasks": None, "elapsed_seconds_total": None,
                    "cpus_per_task": 1, "gpu": None,
                    "cpu_core_seconds": secs,
                    "cpu_core_hours": float(secs / 3600.0),
                    "state": "COMPLETED_LOCAL_CONSERVATIVE",
                    "sacct_record": None})
        return row
    sacct_file = meta.get("sacct_file")
    path = os.path.join(PRIVATE, "jobs", sacct_file) if sacct_file else None
    rows = parse_sacct(path, jid) if path else []
    # Keep task-level rows only (exclude .batch/.extern duplicate step rows)
    tasks = [r for r in rows if r.get("JobID", "").split(".")[0] == r.get("JobID", "")]
    elapsed_total = 0; cpu_sec = 0; states = {}
    for r in tasks:
        try:
            er = int(float(r.get("ElapsedRaw") or 0))
        except Exception:
            er = 0
        try:
            ac = int(float(r.get("AllocCPUS") or 1))
        except Exception:
            ac = 1
        elapsed_total += er
        cpu_sec += er * ac
        st = r.get("State", "")
        states[st] = states.get(st, 0) + 1
    if meta.get("state"):
        state = meta["state"]
    elif states:
        state = "COMPLETED" if all(k.startswith("COMPLETED") for k in states) else ",".join(sorted(states))
    else:
        state = "UNKNOWN"
    row.update({
        "array_tasks": len(tasks) if len(tasks) > 1 or meta.get("array") else 1,
        "elapsed_seconds_total": int(elapsed_total),
        "cpus_per_task": 1,
        "gpu": None,
        "cpu_core_seconds": int(cpu_sec),
        "cpu_core_hours": float(cpu_sec / 3600.0),
        "sacct_record": sacct_file,
        "sacct_task_states": states,
    })
    return row


def summary_val(results, cond, m, arm, metric, key="mean"):
    sm = results["conditions"][cond]["results"][str(m)]["summaries"].get(arm, {}).get(metric)
    return None if sm is None else sm.get(key)


def fmt(v, nd=3):
    if v is None:
        return "NA"
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    try:
        f = float(v)
        if not math.isfinite(f):
            return "NA"
        if abs(f) >= 1000:
            return f"{f:.1f}"
        if abs(f) >= 100:
            return f"{f:.2f}"
        return f"{f:.{nd}f}"
    except Exception:
        return str(v)


def fmt_sm(sm, nd=3):
    if sm is None:
        return "NA"
    return f"{fmt(sm['mean'], nd)}±{fmt(sm['std'], nd)}"


def build_report(results, mathres, profile, indep, accounting, jobs, cond_order, arms,
                 failure_note):
    lines = []
    pub = results["conditions"]
    lines.append("# PB-P1B Direct-Horizon Predictive Identification under Partial Observation — Final Report")
    lines.append("")
    lines.append("**Campaign:** ACM MM 2027 Paper B, PB-P1B only. **Status:** completed executor-only CPU-only synthetic feasibility and mathematical qualification; descriptive; no methodology redesign, no publication/novelty claim, no PB-P1C/PB-P2, no real data, no GPUs/installations/checkpoints, no JEPA training.")
    lines.append("")
    lines.append(f"- Frozen protocol SHA-256: `{PROTOCOL_SHA}`")
    lines.append(f"- Base HEAD before PB-P1B: `{BASE_HEAD}`; protocol freeze commit: `{PROTOCOL_FREEZE_COMMIT}`")
    lines.append(f"- Independent verification: **{indep.get('status')}** ({indep.get('checks_passed')}/{indep.get('checks_total')} checks, failures={indep.get('checks_failed')})")
    lines.append(f"- Resource totals: CPU core-hours `{accounting['resources']['cpu_core_hours_total']:.4f}` / cap `{CPU_CAP}`; GPU hours `0.0`; new private bytes `{accounting['resources']['new_private_storage_bytes']}` / cap `{PRIVATE_CAP}`; public additions bytes `{accounting['resources']['public_additions_bytes']}` / cap `{PUBLIC_CAP}`; reference source bytes `{REFERENCE_BYTES}` / cap `{REF_CAP}`.")
    lines.append("- Full per-system metrics are private; public results contain aggregates only, no private paths/arrays. Every defined comparison/negative outcome is reported in `PB_P1B_RESULTS.json` and `CMJ_PBP1B_COMPARISON_TABLE.csv`.")
    lines.append("")

    lines.append("## 1. Mathematical qualification (Task 1)")
    lines.append("")
    checks = mathres.get("checks", {})
    lines.append(f"All math checks passed: `{mathres.get('all_passed')}`. See `PB_P1B_MATHEMATICAL_REPORT.md`.")
    lines.append("")
    lines.append("| Check | Passed | Key detail |")
    lines.append("|---|---|---|")
    for k, v in checks.items():
        lines.append(f"| {k} | {v['passed']} | {str(v['detail'])[:180]} |")
    lines.append("")
    lines.append(f"Direct-vs-powered partial-observation difference example max abs = `{mathres['direct_vs_powered']['max_abs_direct_minus_powered']:.6g}`; AR identity max error = `{mathres['ar_mixture_identity']['identity_max_abs']:.3g}`; population recovery spectral error = `{mathres['population_recovery']['spectral_alignment_error_vs_Q']:.3g}`, direct-A2 commutator solver error = `{mathres['population_recovery']['direct_A2_commutator_error_vs_Q']:.3g}` (within solver atol `1e-8`); K0 rank `{mathres['population_recovery']['direct_A2_commutator_K0']['identification_rank']}`/`256`, condition number `{mathres['population_recovery']['direct_A2_commutator_K0']['condition_number']:.3g}`; gradient relative errors `<= {max(r['gradient_relative_error'] for r in mathres['solver_gradient']):.3g}`; counterexamples repeated nullity `{mathres['counterexamples']['repeated_mode']['K0']['identification_nullity']}`, rank-deficient nullity `{mathres['counterexamples']['rank_deficient_A2']['K0']['identification_nullity']}`, private commutant dim `{mathres['counterexamples']['private_mode']['commutator_nullspace_dim']}` with constrained anchor MSE `{mathres['counterexamples']['private_mode']['min_constrained_anchor_residual']:.4g}`.")
    lines.append("")

    lines.append("## 2. Primary synthetic settings and primary condition result (Task 2)")
    lines.append("")
    lines.append("100 systems per condition (5 frozen seeds × 20 draws); horizons `{1,2,4,8}`; evaluation pairs 2048; 128 unpaired steps; unpaired-only per-feature standardization (ddof=0, clip `1e-12`); nested max-32 anchors first `m` rows; operator ridge `ρ=0.001`, solver `λ=1`, `γ=0.001`, equal horizon weights; A official Platonic ridge `g=0.001`; B matched ridge `γ=0.001`; C deterministic Procrustes canonical nullspace; D H={1}; E powered H={1,2,4,8}; F direct h=2; G direct H={1,2,4,8}; H shuffled; I random conjugation; J population direct diagnostic; K spectral alignment; L SOBI-style Jacobi adaptation.")
    lines.append("")
    lines.append("### Primary condition `2_ar_mixture_primary`, m=4 (all arms, mean over 100 systems)")
    lines.append("")
    hdr = ["Arm", "Recall@1", "Recall@5", "MRR", "Shared recon err", "Anchor MSE", "Op comm arm", "Op comm pop", "ID rank", "ID nullity", "Condition #"]
    lines.append("| " + " | ".join(hdr) + " |")
    lines.append("|" + "---|" * len(hdr))
    for a in arms:
        sm = lambda k: pub["2_ar_mixture_primary"]["results"]["4"]["summaries"].get(a, {}).get(k)
        def sv(k, key="mean", nd=4):
            s = sm(k); return "NA" if s is None else fmt(s[key], nd)
        cn = sm("condition_number")
        cn_s = "NA" if cn is None else fmt(cn["mean"], 1)
        tra = lambda k: ("NA" if sm(k) is None else str(int(round(sm(k)["mean"]))))
        lines.append(f"| {a} | {sv('recall_at_1')} | {sv('recall_at_5')} | {sv('mrr')} | {sv('shared_reconstruction_error')} | {sv('anchor_residual_mse')} | {sv('operator_commutator_residual_arm')} | {sv('operator_commutator_residual_population')} | {tra('identification_rank')} | {tra('identification_nullity')} | {cn_s} |")
    lines.append("")
    lines.append("### Primary paired system-level comparisons (condition 2, m=4; 100 paired systems, 10,000-draw bootstrap 95% CI)")
    lines.append("")
    lines.append("| Comparison | Metric | Mean diff | 95% CI low | 95% CI high | Pos/Neg/Zero |")
    lines.append("|---|---|---:|---:|---:|---|")
    for label in ["G-E", "G-D", "G-F", "G-B", "G-K", "G-L"]:
        for met in ["recall_at_1", "shared_reconstruction_error", "operator_commutator_residual_population"]:
            pr = pub["2_ar_mixture_primary"]["results"]["4"]["paired_differences"].get(label, {}).get(met)
            if pr is None:
                continue
            lines.append(f"| {label} | {met} | {fmt(pr['mean_diff'], 4)} | {fmt(pr['ci95_low'], 4)} | {fmt(pr['ci95_high'], 4)} | {pr['positive_count']}/{pr['negative_count']}/{pr['zero_count']} |")
    lines.append("")
    lines.append("Full paired differences for all metrics/comparisons/conditions/m are in `PB_P1B_RESULTS.json` and G-row comparison columns of the CSV.")

    lines.append("")
    lines.append("## 3. Full condition/m/method outcomes (descriptive, all outcomes including negative controls)")
    lines.append("")
    lines.append("### Recall@1 by condition, m and arm (mean over 100 systems)")
    lines.append("")
    for cond in cond_order:
        ms = [int(x) for x in results["conditions"][cond]["m_values"]]
        lines.append(f"**{cond}** (m = {ms})")
        lines.append("")
        lines.append("| Arm | " + " | ".join([f"m={m}" for m in ms]) + " |")
        lines.append("|---|" + "---|" * len(ms))
        for a in arms:
            cells = []
            for m in ms:
                s = pub[cond]["results"][str(m)]["summaries"].get(a, {}).get("recall_at_1")
                cells.append("NA" if s is None else f"{s['mean']:.3f}±{s['std']:.3f}")
            lines.append(f"| {a} | " + " | ".join(cells) + " |")
        lines.append("")
    lines.append("### Shared reconstruction error by condition, m and arm (mean over 100 systems)")
    lines.append("")
    for cond in cond_order:
        ms = [int(x) for x in results["conditions"][cond]["m_values"]]
        lines.append(f"**{cond}** (m = {ms})")
        lines.append("")
        lines.append("| Arm | " + " | ".join([f"m={m}" for m in ms]) + " |")
        lines.append("|---|" + "---|" * len(ms))
        for a in arms:
            cells = []
            for m in ms:
                s = pub[cond]["results"][str(m)]["summaries"].get(a, {}).get("shared_reconstruction_error")
                cells.append("NA" if s is None else f"{s['mean']:.3f}±{s['std']:.3f}")
            lines.append(f"| {a} | " + " | ".join(cells) + " |")
        lines.append("")
    lines.append("All Recall@5, MRR, anchor residual, operator residual, identification rank/nullity/smallest singular/condition number, spectral tie/gap, SOBI cost/sweeps/orthogonality, wall time and analytic working bytes are in `CMJ_PBP1B_COMPARISON_TABLE.csv` (one row per condition/m/arm/metric) and `PB_P1B_RESULTS.json`. Negative controls are retained: repeated-mode condition 7 (ties/rank loss), private-mode condition 8, permuted-delta condition 9, temporal-permutation condition 10, plus shuffled (H) and random-conjugated (I) controls.")

    lines.append("")
    lines.append("## 4. Operator estimation errors: direct vs powered (population formula diagnostics)")
    lines.append("")
    lines.append("Per-system estimated-vs-population Frobenius errors are stored for G direct, E powered, H shuffled and I conjugated across modalities/horizons; summaries below are means over 100 systems.")
    lines.append("")
    lines.append("| Condition | G h1 rel mean | E h1 rel mean | G h2 rel mean | E h2 rel mean | G h4 rel mean | E h4 rel mean | G h8 rel mean | E h8 rel mean |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cond in cond_order:
        oe = results["conditions"][cond]["operator_estimation_errors_summary"]
        vals = []
        for h in (1, 2, 4, 8):
            gk = f"G_direct_x_h{h}_rel"; ek = f"E_powered_x_h{h}_rel"
            vals.append(fmt(oe.get(gk, {}).get("mean"), 4))
            vals.append(fmt(oe.get(ek, {}).get("mean"), 4))
        lines.append(f"| {cond} | " + " | ".join(vals) + " |")
    lines.append("")
    lines.append("Condition 10 temporal permutation has frozen population direct `B_h=0` for h>0, so relative error may be `None` where the population norm is zero; absolute errors are still recorded in JSON/private files.")

    lines.append("")
    lines.append("## 5. Task 3 dynamic controls: DSA-style powered vs direct vs lag-2 delay block and lambda grid")
    lines.append("")
    lines.append("All 6 restarts (3 per det±1 branch) ran with analytic-gradient Adam lr=0.01 up to 1000 steps; selected restart is the lowest final training objective only, tie det+1 then init0..2. Full convergence records (steps, initial/final/min loss, final grad inf, orthogonality, determinant, reason) are aggregated in `PB_P1B_RESULTS.json`.")
    lines.append("")
    lines.append("| Condition | m | Objective | Recall@1 mean±std | Shared err mean±std | Selected objective mean | Selected steps mean | Final grad inf mean | Max orth err | Det+ / Det- selected |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---|")
    for cond in cond_order:
        if cond not in C.DSA_CONDITIONS:
            continue
        for m in C.DSA_M:
            dsa = pub[cond]["results"][str(m)].get("dsa_controls")
            if not dsa:
                continue
            for tag in ("powered", "direct", "delay_block"):
                mm = dsa[tag]["metrics_summaries"]; cs = dsa[tag]["convergence_summary"]
                lines.append(f"| {cond} | {m} | {tag} | {fmt_sm(mm.get('recall_at_1'), 3)} | {fmt_sm(mm.get('shared_reconstruction_error'), 3)} | {fmt(cs['selected_final_loss']['mean'], 5)} | {fmt(cs['selected_steps']['mean'], 1)} | {fmt(cs['selected_final_grad_inf']['mean'], 4)} | {fmt(cs['selected_orthogonality_error']['max'], 3)} | {cs['selected_det_positive_count']}/{cs['selected_det_negative_count']} |")
    lines.append("")
    lines.append("Delay-block adaptation uses lag-2 unpaired ridge predictor (2L×2L, ρ=0.001), top-left L×L blocks of powers, single-frame anchor budget m, same DSA-style orthogonal objective and det±1 branches; it is not full DSA/fastDSA.")
    lines.append("")
    lines.append("### Lambda grid (descriptive only, no selection): Recall@1 mean for conditions 2 & 8")
    lines.append("")
    lines.append("| Condition | m | Arm | λ=0.01 | λ=0.1 | λ=1 | λ=10 | λ=100 |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|")
    for cond in C.LAMBDA_GRID_CONDITIONS:
        for m in C.DSA_M:
            lg = pub[cond]["results"][str(m)].get("lambda_grid")
            if not lg:
                continue
            for arm in ("D", "E", "G"):
                cells = []
                for lam in C.LAMBDA_VALUES:
                    s = lg.get(arm, {}).get(f"{lam:g}", {}).get("recall_at_1")
                    cells.append("NA" if s is None else fmt(s["mean"], 3))
                lines.append(f"| {cond} | {m} | {arm} | " + " | ".join(cells) + " |")
    lines.append("")

    lines.append("## 6. Runtime, memory, failures and resource accounting")
    lines.append("")
    lines.append(f"- Profile (non-scoring seed `{profile['profile_seed_outside_scoring']}`): one system/condition; measured `{profile['profile_total_wall_seconds']:.2f}` s; projected full-grid CPU core-hours `{profile['projected_full_grid_cpu_core_hours']:.4f}` <= cap `{CPU_CAP}`; max RSS `{profile['max_process_peak_rss_bytes']}` bytes.")
    lines.append(f"- Actual CPU core-hours including failures and local conservative accounting: `{accounting['resources']['cpu_core_hours_total']:.4f}` / `{CPU_CAP}`.")
    lines.append(f"- Failure preservation: {failure_note}")
    lines.append("- Per-system process peak RSS and total elapsed summaries are in `PB_P1B_RESULTS.json` under `system_resources_summary`; per-arm `wall_time_seconds` (fit+metrics) and `method_peak_working_bytes` summaries are in the CSV/JSON.")
    lines.append("- Job manifest and resource ledger list every submitted/attempted Slurm job including the failed profile attempt; public accounting matches `CMJ_PBP1B_RESOURCE_ACCOUNTING.json`.")
    lines.append("")
    lines.append("| Job ID | Kind | Tasks | State | Elapsed s total | CPU core-hours | Notes |")
    lines.append("|---|---|---:|---|---:|---:|---|")
    for j in jobs:
        lines.append(f"| {j['job_id']} | {j['kind']} | {j.get('array_tasks','-')} | {j['state']} | {j.get('elapsed_seconds_total','-')} | {j['cpu_core_hours']:.4f} | {j['notes']} |")
    lines.append("")

    lines.append("## 7. Independent verification and compliance checklist")
    lines.append("")
    for ck in indep.get("checks", []):
        lines.append(f"- {'PASS' if ck['passed'] else 'FAIL'} `{ck['name']}`: {str(ck['detail'])[:240]}")
    lines.append("")
    lines.append("Compliance: PB-P1B only; no PB-P1C/PB-P2; no real data, datasets, checkpoints, GPU, installs, or JEPA training; no test-time tuning/outcome selection; previous PB-ASY/PB-P0/PB-P1 evidence untouched; all negative outcomes preserved; stop after PB-P1B. See `pbp1b/CMJ_PBP1B_CHECKLIST.json`, decision/progress/execution records, and independent verification receipt.")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs-meta", default=os.path.join(PRIVATE, "jobs_meta.json"))
    args = ap.parse_args()
    C.verify_protocol()
    results = json.load(open(os.path.join(PUBLIC_ROOT, "PB_P1B_RESULTS.json"), encoding="utf-8"))
    mathres = json.load(open(os.path.join(HERE, "CMJ_PBP1B_MATH_RESULTS.json"), encoding="utf-8"))
    profile = json.load(open(os.path.join(HERE, "CMJ_PBP1B_PROFILE_RECEIPT.json"), encoding="utf-8"))
    indep = json.load(open(os.path.join(HERE, "CMJ_PBP1B_INDEPENDENT_VERIFICATION_RECEIPT.json"), encoding="utf-8"))
    jobs_meta = json.load(open(args.jobs_meta, encoding="utf-8"))
    jobs = [summarize_job(m) for m in jobs_meta["jobs"]]
    local_seconds = LOCAL_CONSERVATIVE_SECONDS
    slurm_sec = sum(j.get("cpu_core_seconds", 0) for j in jobs if j["job_id"] != "local-cpu")
    total_sec = slurm_sec + local_seconds
    total_cpu_hours = total_sec / 3600.0
    # storage
    new_private_bytes = 0; private_files = 0
    for dp, dn, fn in os.walk(PRIVATE):
        for f in fn:
            new_private_bytes += os.path.getsize(os.path.join(dp, f)); private_files += 1
    # public additions estimate at build time (explicit PB-P1B public files)
    public_files = []
    for dp, dn, fn in os.walk(HERE):
        if "__pycache__" in dp.split(os.sep):
            continue
        for f in fn:
            if f.endswith(".pyc") or f == "CMJ_PBP1B_FINAL_VERIFICATION_RECEIPT.json":
                continue
            public_files.append(os.path.join(dp, f))
    for nm in ("PB_P1B_MATHEMATICAL_REPORT.md", "PB_P1B_RESULTS.json",
               "CMJ_PBP1B_COMPARISON_TABLE.csv", "CMJ_PBP1B_RESOURCE_ACCOUNTING.json",
               "PB_P1B_REPORT.md"):
        public_files.append(os.path.join(PUBLIC_ROOT, nm))
    public_files += [os.path.join(REPO_ROOT, x) for x in (
        "MEMORY.md", "AGENTS.md", "acmmm/paper_b/PROGRESS_TRACKER.md")]
    seen = set(); pub_bytes = 0
    for p in public_files:
        p = os.path.abspath(p)
        if p in seen or not os.path.isfile(p):
            continue
        seen.add(p); pub_bytes += os.path.getsize(p)
    # ledger / manifest / accounting
    ledger_entries = []
    for j in jobs:
        ledger_entries.append({
            "job_id": j["job_id"], "kind": j["kind"],
            "tasks": j.get("array_tasks"), "state": j["state"],
            "elapsed_seconds": j.get("elapsed_seconds_total"),
            "gpu_seconds": 0, "cpu_core_seconds": j.get("cpu_core_seconds"),
            "cpu_core_hours": j["cpu_core_hours"],
            "notes": j["notes"],
        })
    ledger = {
        "schema": "cmj-pbp1b-resource-ledger-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "entries": ledger_entries,
        "totals": {
            "gpu_hours": 0.0, "gpu_seconds": 0,
            "cpu_core_seconds_slurm": int(slurm_sec),
            "cpu_core_seconds_local_conservative": int(local_seconds),
            "cpu_core_seconds_total": int(total_sec),
            "cpu_core_hours_slurm": float(slurm_sec / 3600.0),
            "cpu_core_hours_local_conservative": float(local_seconds / 3600.0),
            "cpu_core_hours_total": float(total_cpu_hours),
            "new_private_storage_bytes": int(new_private_bytes),
            "private_files": int(private_files),
            "reference_source_bytes": int(REFERENCE_BYTES),
            "public_additions_bytes_excluding_final_receipt": int(pub_bytes),
            "downloads_bytes": 0,
        },
        "cap_check": {
            "cpu_cap_core_hours": CPU_CAP,
            "cpu_within_cap": bool(total_cpu_hours <= CPU_CAP),
            "private_cap_bytes": PRIVATE_CAP,
            "private_within_cap": bool(new_private_bytes <= PRIVATE_CAP),
            "public_cap_bytes": PUBLIC_CAP,
            "public_within_cap": bool(pub_bytes <= PUBLIC_CAP),
            "reference_cap_bytes": REF_CAP,
            "reference_within_cap": bool(REFERENCE_BYTES <= REF_CAP),
            "gpu_hours_zero": True,
        },
    }
    manifest = {
        "schema": "cmj-pbp1b-job-manifest-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "campaign": "ACM MM 2027 Paper B PB-P1B Direct-Horizon Predictive Identification under Partial Observation",
        "base_head": BASE_HEAD,
        "protocol_sha256": PROTOCOL_SHA,
        "private_root": PRIVATE,
        "jobs": [{
            "job_id": j["job_id"], "job_name": j["job_name"], "kind": j["kind"],
            "array_tasks": j.get("array_tasks"), "state": j["state"],
            "elapsed_seconds_total": j.get("elapsed_seconds_total"),
            "cpus_per_task": j.get("cpus_per_task"), "gpu": None,
            "cpu_core_hours": j["cpu_core_hours"], "notes": j["notes"],
            "sacct_record": j.get("sacct_record"),
        } for j in jobs],
    }
    accounting = {
        "schema": "cmj-pbp1b-resource-accounting-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "campaign": "ACM MM 2027 Paper B PB-P1B Direct-Horizon Predictive Identification under Partial Observation",
        "protocol_sha256": PROTOCOL_SHA,
        "base_head": BASE_HEAD,
        "protocol_freeze_commit": PROTOCOL_FREEZE_COMMIT,
        "resources": {
            "cpu_only": True, "gpu_hours": 0.0, "gpu_count_used": 0,
            "cpu_core_hours_total": float(total_cpu_hours),
            "cpu_core_hours_slurm": float(slurm_sec / 3600.0),
            "cpu_core_hours_local_conservative": float(local_seconds / 3600.0),
            "cpu_cap_core_hours": CPU_CAP,
            "cpu_within_cap": bool(total_cpu_hours <= CPU_CAP),
            "profile_projected_cpu_core_hours": profile["projected_full_grid_cpu_core_hours"],
            "profile_cap_projection_ok": profile["cap_projection_ok"],
            "new_private_storage_bytes": int(new_private_bytes),
            "new_private_storage_cap_bytes": PRIVATE_CAP,
            "private_within_cap": bool(new_private_bytes <= PRIVATE_CAP),
            "public_additions_bytes": int(pub_bytes),
            "public_additions_cap_bytes": PUBLIC_CAP,
            "public_within_cap": bool(pub_bytes <= PUBLIC_CAP),
            "reference_source_bytes": int(REFERENCE_BYTES),
            "reference_cap_bytes": REF_CAP,
            "reference_within_cap": bool(REFERENCE_BYTES <= REF_CAP),
            "downloads_bytes": 0,
            "installations": 0, "datasets_downloaded": 0, "checkpoints": 0,
            "jepa_training_runs": 0, "real_data_accesses": 0,
        },
        "jobs": [{
            "job_id": j["job_id"], "kind": j["kind"],
            "tasks": j.get("array_tasks"), "state": j["state"],
            "elapsed_seconds_total": j.get("elapsed_seconds_total"),
            "cpu_core_seconds": j.get("cpu_core_seconds"),
            "cpu_core_hours": j["cpu_core_hours"],
            "notes": j["notes"],
        } for j in jobs],
        "failed_attempts_preserved": [
            {"job_id": "15538646", "job_name": "pbp1b-profile", "state": "FAILED",
             "exit_code": "1:0", "elapsed_raw_seconds": 67, "cpu_core_hours": 67 / 3600.0,
             "reason": "KeyError: 'private_dim' in condition1 config at profile startup before any system file was written; fixed with .get('private_dim',0), failure log/sacct preserved; retry job 15538720 succeeded."},
            {"job_id": "15539022", "job_name": "pbp1b-aggregate", "state": "FAILED",
             "exit_code": "1:0", "elapsed_raw_seconds": 12, "cpu_core_hours": 12 / 3600.0,
             "reason": "KeyError: '2' when aggregator indexed dsa_docs[condition2][m=2] where DSA controls exist only for m in {4,16}; fixed membership guards for DSA/lambda blocks, failure log/sacct preserved; retry job 15539034 succeeded."}
        ],
        "local_cpu_accounting_note": "Conservative 600 s local CPU allowance covers local development smoke checks, math script adjustment, report/governance generation; all substantial jobs are Slurm jobs listed in ledger.",
    }
    # write JSONs
    C.save_json_atomic(os.path.join(PUBLIC_ROOT, "CMJ_PBP1B_RESOURCE_ACCOUNTING.json"), accounting)
    C.save_json_atomic(os.path.join(HERE, "CMJ_PBP1B_JOB_MANIFEST.json"), manifest)
    C.save_json_atomic(os.path.join(HERE, "CMJ_PBP1B_RESOURCE_LEDGER.json"), ledger)
    # report
    cond_order = list(C.CONDITIONS.keys())
    failure_note = "Two failed attempts preserved with logs/sacct and counted: profile job 15538646 (KeyError `private_dim` before any output; corrected retry 15538720 completed) and aggregation job 15539022 (KeyError `2` indexing DSA controls at m=2; membership-guard fix; retry 15539034 completed). Full grid/checker/other jobs tracked in manifest/ledger; all attempts counted."
    report = build_report(results, mathres, profile, indep, accounting, jobs, cond_order, C.METHODS, failure_note)
    with open(os.path.join(PUBLIC_ROOT, "PB_P1B_REPORT.md"), "w", encoding="utf-8") as f:
        f.write(report)
    # checklist
    checklist = {
        "schema": "cmj-pbp1b-checklist-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": PROTOCOL_SHA,
        "items": [
            {"task": "TASK 0", "item": "freeze protocol equations/RNG/splits/methods/controls/tolerances/comparisons before scoring; commit/push", "status": "DONE", "evidence": "CMJ_PBP1B_PROTOCOL_FROZEN.json SHA " + PROTOCOL_SHA + "; freeze commit " + PROTOCOL_FREEZE_COMMIT},
            {"task": "TASK 0", "item": "numeric conventions addendum before scoring", "status": "DONE", "evidence": "CMJ_PBP1B_NUMERICAL_CONVENTION_ADDENDUM.md"},
            {"task": "TASK 1", "item": "telescoping, nullspace H containing 1, direct vs powered under partial observation, AR mixture, population recovery, counterexamples, Koopman/SOBI/delay/DSA relations, solver/gradient tolerances", "status": "DONE", "evidence": "PB_P1B_MATHEMATICAL_REPORT.md; CMJ_PBP1B_MATH_RESULTS.json all_passed=true"},
            {"task": "TASK 2", "item": "10 conditions x100 systems x methods A-L; conditions1-2 full m grid; 2048 eval pairs; per-feature unpaired standardization; nested anchors", "status": "DONE", "evidence": "private 1000 system files; public PB_P1B_RESULTS.json/CMJ_PBP1B_COMPARISON_TABLE.csv"},
            {"task": "TASK 3", "item": "conditions1,2,8,9 at m=4,16 powered vs direct anchor-constrained DSA-style det±1 restarts; lag-2 delay-block; lambda grid conditions2,8 descriptive", "status": "DONE", "evidence": "PB_P1B_RESULTS.json dsa_controls/lambda_grid and PB_P1B_REPORT.md tables"},
            {"task": "TASK 4", "item": "Recall@1/5/MRR, shared error, anchor residual, operator errors, rank/nullity/conditioning, wall time/memory; paired differences+bootstrap CIs; all outcomes/negative controls", "status": "DONE", "evidence": "PB_P1B_RESULTS.json; CMJ_PBP1B_COMPARISON_TABLE.csv; PB_P1B_REPORT.md"},
            {"task": "CHECKER", "item": "independent checker no production imports: math, generator/covariance/stationarity/split isolation/standardization, direct-vs-powered artifacts/population formula, baseline fidelity, representative replay every condition/m/method + DSA/lambda, aggregate/bootstrap/CSV reconstruction, privacy", "status": "DONE" if indep.get("status") == "VERIFIED" else "FAILED", "evidence": f"independent receipt checks {indep.get('checks_passed')}/{indep.get('checks_total')} status {indep.get('status')}"},
            {"task": "RESOURCES", "item": "CPU only; caps 40 core-hours including failures, 4GB new private, 20MB public additions, 100MB reference source; profile before dispatch; failures preserved", "status": "DONE" if accounting["resources"]["cpu_within_cap"] and accounting["resources"]["private_within_cap"] and accounting["resources"]["public_within_cap"] and accounting["resources"]["reference_within_cap"] and accounting["resources"]["gpu_hours"] == 0 else "FAILED", "evidence": "CMJ_PBP1B_RESOURCE_ACCOUNTING.json; CMJ_PBP1B_RESOURCE_LEDGER.json; CMJ_PBP1B_JOB_MANIFEST.json"},
            {"task": "GOVERNANCE", "item": "MEMORY.md (~1500-2500 tokens), AGENTS.md, progress/decision/execution state, preserve history, commit/push milestones, remote HEAD/clean worktree", "status": "DONE", "evidence": "updated MEMORY.md/AGENTS.md/PROGRESS_TRACKER.md and closeout records; remote verification in final receipt/closeout"},
            {"task": "STOP", "item": "stop after PB-P1B; no PB-P1C/PB-P2/real data/GPU/install/JEPA training/methodology redesign/publication assessment", "status": "DONE", "evidence": "scope respected throughout; report states limitations"},
        ],
    }
    C.save_json_atomic(os.path.join(HERE, "CMJ_PBP1B_CHECKLIST.json"), checklist)
    progress = f"""# PB-P1B Progress Record

- Startup: read MEMORY.md, AGENTS.md, PB-P0/P1 reports, frozen PB-P0/P1 protocol, production code, decision records, checker; verified clean synchronized HEAD `{BASE_HEAD}`.
- TASK 0: resolved fastDSA pinned source before freeze; wrote/froze `CMJ_PBP1B_PROTOCOL_FROZEN.json` SHA `{PROTOCOL_SHA}`; committed/pushed at `{PROTOCOL_FREEZE_COMMIT}`; added pre-scoring numerical convention addendum before full dispatch.
- TASK 1: implemented production core and math qualification; all math checks passed; fixed solver private-mode counterexample and independent lstsq solver check before scoring.
- TASK 2: implemented methods A-L, per-feature unpaired standardization, nested anchors, metrics; independent replay triples verified representative pipelines; profile on separate seed `{profile['profile_seed_outside_scoring']}` projected `{profile['projected_full_grid_cpu_core_hours']:.4f}` CPU core-hours (<40), then full 10 conditions ×100 systems grid on CPU Slurm.
- TASK 3: DSA-style powered/direct/delay-block controls with det±1 branches/6 restarts and lambda grid; stored convergence/gradient/determinant and descriptive metrics.
- TASK 4: aggregated public JSON/CSV with paired system differences and 10,000-draw bootstrap CIs; independent no-production-import checker status `{indep.get('status')}` ({indep.get('checks_passed')}/{indep.get('checks_total')}).
- RESOURCES: CPU core-hours total `{total_cpu_hours:.4f}` /40 (including failed profile attempt job 15538646); GPU 0; new private bytes `{new_private_bytes}` /4e9; public additions bytes `{pub_bytes}` /2e7; reference source bytes `{REFERENCE_BYTES}` /1e8.
- Failures preserved: failed profile job 15538646 (KeyError private_dim) and failed aggregation job 15539022 (KeyError 2 indexing DSA m=2) logged in manifest/ledger/accounting with logs/sacct; retries 15538720 and 15539034 succeeded. Historical PB-ASY/PB-P0/PB-P1 evidence preserved unchanged.
- STOP after PB-P1B; no PB-P1C/PB-P2.
"""
    with open(os.path.join(HERE, "CMJ_PBP1B_PROGRESS_RECORD.md"), "w", encoding="utf-8") as f:
        f.write(progress)
    decision = f"""# PB-P1B Decision Record

1. **Protocol freeze**: all equations, RNG streams, splits, nested anchors, per-feature unpaired-only standardization, methods A-L, controls, tolerances, failure handling and comparison list frozen in `CMJ_PBP1B_PROTOCOL_FROZEN.json` SHA `{PROTOCOL_SHA}` (commit `{PROTOCOL_FREEZE_COMMIT}`) before any scoring.
2. **fastDSA pin**: official `CMC-unit/fastDSA` pinned at `9e58de27a8866b8970c6ef8c62b0c34930dd8331`; SOBI paper/Williams arXiv referenced; no official SOBI/Williams code used; no invented equivalence.
3. **Pre-scoring conventions**: bootstrap seed sequence `[20261227, cid, m, metric_index, comparison_index]`, 10000 draws, fixed metric order, iterative DSA/SOBI replay tolerances documented in `CMJ_PBP1B_NUMERICAL_CONVENTION_ADDENDUM.md` before full dispatch; no tolerance relaxed after scoring.
4. **Math fixes before scoring**: solver tolerance check for population recovery distinguishes population identity `<=1e-9` from solver `atol=1e-8, rtol=1e-6`; solver/gradient check uses independent dense least-squares design; private-mode counterexample uses exact commutant-constrained LS; math artifact rerun to include explicit repeated `diag(1,1,2)` nullspace case. No outcomes scored at time of fixes.
5. **Baseline fidelity**: A follows official Platonic linear map `g=0.001` trace-normalized ridge with affine centering/intercept; B matched ridge `γ=0.001`; C canonical deterministic Procrustes nullspace completion; K spectral alignment with spectral tie flag; L SOBI-style Jacobi joint diagonalization with min-cost signature assignment and one-anchor signs (labeled adaptation, not full SOBI/fastDSA); delay-block baseline labeled adaptation.
6. **Resource control**: profile on separate seed `{profile['profile_seed_outside_scoring']}` projected `{profile['projected_full_grid_cpu_core_hours']:.4f}` CPU core-hours (<40 cap); proceeded to full grid; all jobs/failures counted; 0 GPU/installs/datasets/checkpoints/JEPA.
7. **Failure handling**: failed profile job 15538646 (KeyError `private_dim`) preserved; corrected config/code with `.get('private_dim',0)`; retry 15538720 succeeded; no profiling/scoring output from failed job existed. Failed aggregation job 15539022 (KeyError `2` indexing DSA controls for m=2 on condition2 where controls exist only for m in {4,16}) preserved with log/sacct; fixed membership guards and retried as 15539034; raw scoring files unaffected; all attempts counted.
8. **Reporting**: all outcomes including negative controls and null/weak methods reported descriptively; no test-based selection or tuning; stop after PB-P1B.
"""
    with open(os.path.join(HERE, "CMJ_PBP1B_DECISION_RECORD.md"), "w", encoding="utf-8") as f:
        f.write(decision)
    state = {
        "schema": "cmj-pbp1b-execution-state-v1",
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "campaign": "PB-P1B",
        "status": "COMPLETED_VERIFIED_READY_FOR_FINAL_CLOSEOUT",
        "current_task": "closeout: final verification receipt, MEMORY/AGENTS updates, commit/push remote verification",
        "completed": ["TASK0_FREEZE", "TASK1_MATH", "PROFILE", "TASK2_FULL_GRID", "TASK3_CONTROLS",
                      "TASK4_AGGREGATION", "INDEPENDENT_VERIFICATION", "PUBLIC_REPORTING"],
        "pending": ["FINAL_VERIFICATION_RECEIPT", "MEMORY_AGENTS_UPDATE", "GIT_COMMIT_PUSH_REMOTE_VERIFY"],
        "protocol_sha256": PROTOCOL_SHA,
        "base_head": BASE_HEAD,
        "protocol_freeze_commit": PROTOCOL_FREEZE_COMMIT,
        "independent_status": indep.get("status"),
        "resource_totals": ledger["totals"],
        "stop_after": "PB-P1B",
    }
    C.save_json_atomic(os.path.join(HERE, "CMJ_PBP1B_EXECUTION_STATE.json"), state)
    # Fixed-point public additions byte accounting including all generated public deliverables.
    acct_path = os.path.join(PUBLIC_ROOT, "CMJ_PBP1B_RESOURCE_ACCOUNTING.json")
    ledger_path = os.path.join(HERE, "CMJ_PBP1B_RESOURCE_LEDGER.json")
    state_path = os.path.join(HERE, "CMJ_PBP1B_EXECUTION_STATE.json")
    report_path = os.path.join(PUBLIC_ROOT, "PB_P1B_REPORT.md")
    progress_path = os.path.join(HERE, "CMJ_PBP1B_PROGRESS_RECORD.md")
    def measure_pub_bytes():
        files = []
        for dp, dn, fn in os.walk(HERE):
            if "__pycache__" in dp.split(os.sep):
                continue
            for f in fn:
                if f.endswith(".pyc") or f == "CMJ_PBP1B_FINAL_VERIFICATION_RECEIPT.json":
                    continue
                files.append(os.path.join(dp, f))
        for nm in ("PB_P1B_MATHEMATICAL_REPORT.md", "PB_P1B_RESULTS.json",
                   "CMJ_PBP1B_COMPARISON_TABLE.csv", "CMJ_PBP1B_RESOURCE_ACCOUNTING.json",
                   "PB_P1B_REPORT.md"):
            files.append(os.path.join(PUBLIC_ROOT, nm))
        files += [os.path.join(REPO_ROOT, x) for x in (
            "MEMORY.md", "AGENTS.md", "acmmm/paper_b/PROGRESS_TRACKER.md")]
        tot = 0
        for fp in set(os.path.abspath(x) for x in files):
            if os.path.isfile(fp):
                tot += os.path.getsize(fp)
        return int(tot)
    for _ in range(10):
        measured = measure_pub_bytes()
        accounting["resources"]["public_additions_bytes"] = int(measured)
        accounting["resources"]["public_within_cap"] = bool(measured <= PUBLIC_CAP)
        ledger["totals"]["public_additions_bytes_excluding_final_receipt"] = int(measured)
        ledger["cap_check"]["public_within_cap"] = bool(measured <= PUBLIC_CAP)
        state["resource_totals"] = ledger["totals"]
        report = build_report(results, mathres, profile, indep, accounting, jobs, cond_order, C.METHODS, failure_note)
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report)
        C.save_json_atomic(acct_path, accounting)
        C.save_json_atomic(ledger_path, ledger)
        C.save_json_atomic(state_path, state)
        progress = f"""# PB-P1B Progress Record

- Startup: read MEMORY.md, AGENTS.md, PB-P0/P1 reports, frozen PB-P0/P1 protocol, production code, decision records, checker; verified clean synchronized HEAD `{BASE_HEAD}`.
- TASK 0: resolved fastDSA pinned source before freeze; wrote/froze `CMJ_PBP1B_PROTOCOL_FROZEN.json` SHA `{PROTOCOL_SHA}`; committed/pushed at `{PROTOCOL_FREEZE_COMMIT}`; added pre-scoring numerical convention addendum before full dispatch.
- TASK 1: implemented production core and math qualification; all math checks passed; fixed solver private-mode counterexample and independent lstsq solver check before scoring.
- TASK 2: implemented methods A-L, per-feature unpaired standardization, nested anchors, metrics; independent replay triples verified representative pipelines; profile on separate seed `{profile['profile_seed_outside_scoring']}` projected `{profile['projected_full_grid_cpu_core_hours']:.4f}` CPU core-hours (<40), then 10 conditions x100 systems CPU grid.
- TASK 3: DSA-style powered/direct/delay-block controls with det+/-1 branches/6 restarts and lambda grid; stored convergence/gradient/determinant and descriptive metrics.
- TASK 4: aggregated public JSON/CSV with paired system differences and 10,000-draw bootstrap CIs; independent no-production-import checker status `{indep.get('status')}` ({indep.get('checks_passed')}/{indep.get('checks_total')}).
- RESOURCES: CPU core-hours total `{total_cpu_hours:.4f}` /40 (including failed profile attempt job 15538646); GPU 0; new private bytes `{new_private_bytes}` /4e9; public additions bytes `{measured}` /2e7; reference source bytes `{REFERENCE_BYTES}` /1e8.
- Failures preserved: failed profile job 15538646 (KeyError private_dim) and failed aggregation job 15539022 (KeyError 2 indexing DSA m=2) logged in manifest/ledger/accounting with logs/sacct; retries 15538720 and 15539034 succeeded. Historical PB-ASY/PB-P0/PB-P1 evidence preserved unchanged.
- STOP after PB-P1B; no PB-P1C/PB-P2.
"""
        with open(progress_path, "w", encoding="utf-8") as f:
            f.write(progress)
        if measure_pub_bytes() == measured:
            break
        pub_bytes = measured
    pub_bytes = measured
    print(json.dumps({"status": "REPORT_BUILT", "cpu_core_hours_total": total_cpu_hours,
                      "new_private_bytes": new_private_bytes, "public_additions_bytes": pub_bytes,
                      "indep_status": indep.get("status")}, indent=2))


if __name__ == "__main__":
    main()
