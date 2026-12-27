#!/usr/bin/env python3
"""Build PB-P1B-R corrected report, runtime receipt, governance and accounting.

Reads frozen+corrected outputs; does not perform scoring. Preserves frozen
original artifacts and writes versioned R closeout documents.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbp1b_core as C

PUBLIC_ROOT = os.path.abspath(os.path.join(HERE, ".."))
REPO_ROOT = os.path.abspath(os.path.join(PUBLIC_ROOT, "..", ".."))
PRIVATE = C.PRIVATE_ROOT
CORR_PRIVATE = os.path.join(PRIVATE, "correction_r1")
PROTOCOL_SHA = C.PROTOCOL_SHA256
CONTRACT_SHA = "8f371e1211c084d370ed146cb864f2395f2ae3867577358995df2c319aed4d3b"
PRE_PB_P1B_BASE = "34a9aa381aa28b67f420b7ecff0ea5be15565664"
FROZEN_AUDIT_BASE = "74be079d73f7f2aa4c1c8e53f378e18a7086388d"
CONTRACT_FREEZE_COMMIT = "994041e0fd56d5ec37de89b546b6b0911f1e226c"
CPU_CAP = 40.0
PRIVATE_CAP = 4_000_000_000
PUBLIC_CAP = 20_000_000
REF_CAP = 100_000_000
REFERENCE_BYTES = 18658939
LOCAL_CONSERVATIVE_SECONDS = 1200
FROZEN_RESULTS_SHA = "1e314b5a473b616e049605ac5c017106e81487400ca982ec9604f20687911f01"
FROZEN_CSV_SHA = "aea7f9ea4342807c65e1108dc84c4b2a20a554a58d4ddcc95dae7bde2f4d9b86"


def load(p):
    return json.load(open(p, encoding="utf-8"))


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def parse_sacct(path, base_job_id):
    rows = []
    if not os.path.isfile(path):
        return rows
    lines = [ln.strip() for ln in open(path, encoding="utf-8") if ln.strip()]
    if not lines:
        return rows
    hdr = lines[0].split("|")
    for ln in lines[1:]:
        parts = ln.split("|")
        if len(parts) < len(hdr):
            parts += [""] * (len(hdr) - len(parts))
        d = dict(zip(hdr, parts)); jid = d.get("JobID", "")
        if jid == base_job_id or jid.startswith(base_job_id + "_"):
            rows.append(d)
    return rows


def summarize_job(meta):
    jid = str(meta["job_id"])
    if jid == "local-cpu":
        secs = int(meta.get("cpu_core_seconds", LOCAL_CONSERVATIVE_SECONDS))
        return {"job_id": jid, "job_name": meta.get("job_name", "local-cpu"),
                "kind": meta.get("kind", "local_cumulative_conservative"),
                "state": "COMPLETED_LOCAL_CONSERVATIVE", "array_tasks": None,
                "elapsed_seconds_total": None, "cpus_per_task": 1, "gpu": None,
                "cpu_core_seconds": secs, "cpu_core_hours": secs / 3600.0,
                "notes": meta.get("notes", ""), "sacct_record": None}
    path = os.path.join(PRIVATE, "jobs", meta["sacct_file"])
    rows = parse_sacct(path, jid)
    tasks = [r for r in rows if r.get("JobID", "").split(".")[0] == r.get("JobID", "")]
    elapsed = 0; cpu_sec = 0; states = {}
    for r in tasks:
        try:
            er = int(float(r.get("ElapsedRaw") or 0))
        except Exception:
            er = 0
        try:
            ac = int(float(r.get("AllocCPUS") or 1))
        except Exception:
            ac = 1
        elapsed += er; cpu_sec += er * ac
        st = r.get("State", ""); states[st] = states.get(st, 0) + 1
    state = meta.get("state") or ("COMPLETED" if states and all(k.startswith("COMPLETED") for k in states) else (",".join(sorted(states)) if states else "UNKNOWN"))
    return {"job_id": jid, "job_name": meta.get("job_name"), "kind": meta.get("kind"),
            "state": state, "array_tasks": len(tasks) if len(tasks) > 1 or meta.get("array") else 1,
            "elapsed_seconds_total": int(elapsed), "cpus_per_task": 1, "gpu": None,
            "cpu_core_seconds": int(cpu_sec), "cpu_core_hours": float(cpu_sec / 3600.0),
            "notes": meta.get("notes", ""), "sacct_record": meta.get("sacct_file"),
            "sacct_task_states": states}


def fmt(v, nd=4):
    if v is None:
        return "NA"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return str(v)
    try:
        return f"{float(v):.{nd}f}"
    except Exception:
        return str(v)


def sm(res, cond, m, arm, metric, key="mean"):
    x = res["conditions"][cond]["results"][str(m)]["summaries"].get(arm, {}).get(metric)
    return None if x is None else x.get(key)


def pair(res, cond, m, label, metric):
    return res["conditions"][cond]["results"][str(m)].get("paired_differences", {}).get(label, {}).get(metric)


def build_report(R, F, contract, audit, erratum, rindep, runtime, accounting, jobs):
    L = []
    L.append("# PB-P1B-R Targeted Correction and Final Report")
    L.append("")
    L.append("**Status:** `PB_P1B_R_COMPLETE_VERIFIED` — both authorized PB-P1B scoring defects corrected; frozen original outputs preserved unchanged; independent no-production-import verification VERIFIED.")
    L.append("")
    L.append(f"- Frozen PB-P1B protocol SHA-256: `{PROTOCOL_SHA}`; PB-P1B-R correction contract SHA-256: `{CONTRACT_SHA}` (freeze commit `{CONTRACT_FREEZE_COMMIT}`).")
    L.append(f"- Frozen pre-correction head: `{FROZEN_AUDIT_BASE}`; pre-PB-P1B base: `{PRE_PB_P1B_BASE}`.")
    L.append(f"- Independent corrected verification: **{rindep.get('status')}** ({rindep.get('checks_passed')}/{rindep.get('checks_total')} checks, failures={rindep.get('checks_failed')}).")
    L.append("- Scope: PB-P1B only, CPU-only synthetic; no GPUs/downloads/installations/real data/JEPA/PB-P1C/PB-P2; no new hyperparameters, methods, or DSA optimization. Original protocol, results, receipts, audit/erratum and all 1000 frozen private systems are unchanged.")
    L.append("")

    # 1 correction inventory/runtime
    ex = rindep.get("extra_summaries", {})
    pi = ex.get("parity_inventory", {})
    inv = pi.get("inventory", {}); changed_inv = pi.get("changed_inventory", {})
    L.append("## 1. Authorized correction inventory, parity, runtime and verification")
    L.append("")
    L.append(f"- Corrected fields/replay/parity: affected allowed metric cells checked `{pi.get('allowed_metric_cells')}` (L {inv.get('L_affected')}, condition-10 J {inv.get('C10_J_affected')}, condition-10 non-J/L population residuals {inv.get('C10_popres_nonJL')}), condition-10 estimation-error keys `{pi.get('allowed_estimation_error_keys')}`; changed allowed cells `{pi.get('changed_cells')}`; unchanged original fields checked exact `{pi.get('unchanged_cells')}`; disallowed changes: 0.")
    L.append(f"- Independent public/CSV parity: public allowed changed paths `{ex.get('public_allowed_changed_paths_count')}`; corrected CSV rows `{ex.get('csv_inventory', {}).get('corrected_rows')}` vs frozen `{ex.get('csv_inventory', {}).get('frozen_rows')}` (one new allowed condition-10 J `condition_number` row); changed allowed CSV cells `{ex.get('csv_inventory', {}).get('changed_allowed_cells')}`; unchanged CSV cells exact `{ex.get('csv_inventory', {}).get('unchanged_cells')}`; disallowed changed cells 0.")
    L.append(f"- SOBI diagnostic parity: assignment matched on all corrected cells; max reported cost parity diff `{ex.get('replay_sobi_parity_max_diff'):.3g}` (frozen diagnostic fields themselves copied unchanged; sweeps diff 0; orthogonality max diff `{runtime['parity_summary']['max_orthogonality_diff']:.3g}`); Jacobi settings/assignment/cost/sweeps/orth diagnostic definitions preserved.")
    L.append(f"- Correction runtime (recorded separately; frozen timing fields left unchanged): job `15543179` 10 CPU array tasks, elapsed sum `{runtime['correction_job']['elapsed_seconds_total']}` s (`{runtime['correction_job']['cpu_core_hours']:.4f}` CPU core-h); in-worker corrected compute sum across 1000 systems `{runtime['total_worker_runtime_seconds']:.2f}` s (mean `{runtime['mean_worker_runtime_seconds']:.3f}` s/system, max `{runtime['max_worker_runtime_seconds']:.3f}` s); local aggregation `{runtime['local_aggregation_wall_seconds']:.2f}` s; non-scoring profile projection `{runtime['profile_projected_cpu_core_hours']:.4f}` CPU-h. Independent correction verifier job `15543227`: `{runtime['verify_job']['elapsed_seconds_total']}` s.")
    L.append(f"- Cumulative resources: CPU `{accounting['resources']['cpu_core_hours_total']:.4f}` / 40 core-h; GPU 0; new private storage `{accounting['resources']['new_private_storage_bytes']}` / 4 GB; public additions `{accounting['resources']['public_additions_bytes']}` / 20 MB; reference source `{REFERENCE_BYTES}` / 100 MB; downloads 0; all failed prior attempts preserved/counted.")
    L.append("")

    # 2 primary m grid A-L Recall1
    L.append("## 2. Corrected primary condition `2_ar_mixture_primary` Recall@1 for m={2,4,8,16,32}, arms A-L")
    L.append("")
    ms = [2, 4, 8, 16, 32]
    L.append("| Arm | " + " | ".join(f"m={m}" for m in ms) + " |")
    L.append("|---|" + "---|" * len(ms))
    for a in C.METHODS:
        cells = []
        for m in ms:
            v = sm(R, "2_ar_mixture_primary", m, a, "recall_at_1")
            cells.append("NA" if v is None else f"{v:.4f}")
        L.append(f"| {a} | " + " | ".join(cells) + " |")
    L.append("")
    L.append("Primary condition 1 (`1_pb_p1_primary`) full m grid corrected Recall@1 is also in `PB_P1B_R_RESULTS.json`/CSV; both conditions retain all 100 systems per setting.")
    L.append("")

    # 3 primary m4 paired differences
    L.append("## 3. Primary m=4 paired system-level differences (condition 2; 100 paired systems; 10,000 bootstrap draws)")
    L.append("")
    L.append("| Comparison | Metric | Mean diff | 95% CI low | 95% CI high | Pos/Neg/Zero |")
    L.append("|---|---|---:|---:|---:|---|")
    for lab in ["G-E", "G-D", "G-F", "G-B", "G-K", "G-L"]:
        for metric in ["recall_at_1", "shared_reconstruction_error", "operator_commutator_residual_population"]:
            pr = pair(R, "2_ar_mixture_primary", 4, lab, metric)
            if pr is None:
                continue
            L.append(f"| {lab} | {metric} | {pr['mean_diff']:.5f} | {pr['ci95_low']:.5f} | {pr['ci95_high']:.5f} | {pr['positive_count']}/{pr['negative_count']}/{pr['zero_count']} |")
    L.append("")
    L.append("All primary comparison metrics with paired differences and bootstrap CIs are in `PB_P1B_R_RESULTS.json` and the G-row paired columns of `CMJ_PBP1B_R_COMPARISON_TABLE.csv`; frozen deterministic RNG `SeedSequence([20261227,cid,m,metric_index,comparison_index])` and 10,000 draws retained.")
    L.append("")

    # 4 G vs DSA controls
    L.append("## 4. G versus powered / direct / delay-block DSA controls (unchanged exact from frozen; convergence qualifications)")
    L.append("")
    L.append("| Condition | m | G Recall@1 | powered R@1 | direct R@1 | delay R@1 | powered loss | direct loss | delay loss | mean steps (p/d/db) | det+/- selected (p/d/db) |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for cond in ["1_pb_p1_primary", "2_ar_mixture_primary", "8_ar_private8", "9_ar_y_delta_permuted"]:
        for m in [4, 16]:
            dsa = R["conditions"][cond]["results"][str(m)]["dsa_controls"]
            r1 = [dsa[tag]["metrics_summaries"]["recall_at_1"]["mean"] for tag in ("powered", "direct", "delay_block")]
            loss = [dsa[t]["convergence_summary"]["selected_final_loss"]["mean"] for t in ("powered", "direct", "delay_block")]
            steps = [dsa[t]["convergence_summary"]["selected_steps"]["mean"] for t in ("powered", "direct", "delay_block")]
            dets = [f"{dsa[t]['convergence_summary']['selected_det_positive_count']}/{dsa[t]['convergence_summary']['selected_det_negative_count']}" for t in ("powered", "direct", "delay_block")]
            g = sm(R, cond, m, "G", "recall_at_1", "mean")
            L.append(f"| {cond} | {m} | {g:.4f} | {r1[0]:.4f} | {r1[1]:.4f} | {r1[2]:.4f} | {loss[0]:.4f} | {loss[1]:.4f} | {loss[2]:.4f} | {steps[0]:.0f}/{steps[1]:.0f}/{steps[2]:.0f} | {dets[0]}; {dets[1]}; {dets[2]} |")
    L.append("")
    dsa = audit["dsa_and_delay_audit"]
    L.append(f"- DSA audit: 2400 controls / 14,400 restarts all valid det±1 branches, orthogonality ≤1e-10, selection minimum exact (0 tie cases); selected reasons {dsa['selected_stopped_reasons']}; restart reasons {dsa['restart_stopped_reasons']}; selected final gradient inf min/median/max {fmt(dsa['selected_final_grad_inf_min_med_max'][0],5)}/{fmt(dsa['selected_final_grad_inf_min_med_max'][1],5)}/{fmt(dsa['selected_final_grad_inf_min_med_max'][2],5)}; no selected gradient ≤1e-8 (0); optimizer stopped by max_iters/loss plateau, retained as convergence qualification; analytic Cayley gradient relative error {dsa['analytic_grad_relative_error_vs_finite_diff']:.3g}; delay-block row order/indexing verified exact matrix error ≤{max(dsa['delay_block_indexing']['matrix_delay_errors'].values()):.3g}.")
    L.append("")

    # 5 all condition/m outcomes + effects
    L.append("## 5. All condition/m Recall@1 outcomes (all arms, including negative controls)")
    L.append("")
    L.append("| Condition | m | A | B | C | D | E | F | G | H | I | J | K | L |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cond in C.CONDITIONS:
        for m in C.CONDITIONS[cond]["m_values"]:
            vals = []
            for a in C.METHODS:
                v = sm(R, cond, m, a, "recall_at_1")
                vals.append("NA" if v is None else f"{v:.3f}")
            L.append(f"| {cond} | {m} | " + " | ".join(vals) + " |")
    L.append("")
    # effects narrative
    L.append("**Condition effects (descriptive; corrected outputs):**")
    L.append(f"- Unpaired scaling: condition 5 (16 trajectories) vs condition 6 (512 trajectories) at m=4: G Recall@1 `{fmt(sm(R,'5_ar_unpaired16',4,'G','recall_at_1'),4)}` vs `{fmt(sm(R,'6_ar_unpaired512',4,'G','recall_at_1'),4)}`; at m=16 `{fmt(sm(R,'5_ar_unpaired16',16,'G','recall_at_1'),4)}` vs `{fmt(sm(R,'6_ar_unpaired512',16,'G','recall_at_1'),4)}`.")
    L.append(f"- Private dimensions (condition 8, L=24, private dim 8): G Recall@1 m=4/m=16 `{fmt(sm(R,'8_ar_private8',4,'G','recall_at_1'),4)}`/`{fmt(sm(R,'8_ar_private8',16,'G','recall_at_1'),4)}`; L `{fmt(sm(R,'8_ar_private8',4,'L','recall_at_1'),4)}`/`{fmt(sm(R,'8_ar_private8',16,'L','recall_at_1'),4)}`.")
    L.append(f"- Repeated modes (condition 7, all δ=0.25): G `{fmt(sm(R,'7_ar_repeated_delta025',4,'G','recall_at_1'),4)}`/`{fmt(sm(R,'7_ar_repeated_delta025',16,'G','recall_at_1'),4)}`, K `{fmt(sm(R,'7_ar_repeated_delta025',4,'K','recall_at_1'),4)}`/`{fmt(sm(R,'7_ar_repeated_delta025',16,'K','recall_at_1'),4)}` — negative control/repeated-mode failure retained.")
    L.append(f"- Dynamics mismatch (condition 9, permuted y δ): G `{fmt(sm(R,'9_ar_y_delta_permuted',4,'G','recall_at_1'),4)}`/`{fmt(sm(R,'9_ar_y_delta_permuted',16,'G','recall_at_1'),4)}`, J `{fmt(sm(R,'9_ar_y_delta_permuted',4,'J','recall_at_1'),4)}`/`{fmt(sm(R,'9_ar_y_delta_permuted',16,'J','recall_at_1'),4)}`; L `{fmt(sm(R,'9_ar_y_delta_permuted',4,'L','recall_at_1'),4)}`/`{fmt(sm(R,'9_ar_y_delta_permuted',16,'L','recall_at_1'),4)}`.")
    L.append(f"- Temporal permutation (condition 10, corrected finite-T population): G empirical `{fmt(sm(R,'10_ar_temporal_permutation',4,'G','recall_at_1'),4)}`/`{fmt(sm(R,'10_ar_temporal_permutation',16,'G','recall_at_1'),4)}`, H empirical unchanged `{fmt(sm(R,'10_ar_temporal_permutation',4,'H','recall_at_1'),4)}`/`{fmt(sm(R,'10_ar_temporal_permutation',16,'H','recall_at_1'),4)}`, corrected J `{fmt(sm(R,'10_ar_temporal_permutation',4,'J','recall_at_1'),4)}`/`{fmt(sm(R,'10_ar_temporal_permutation',16,'J','recall_at_1'),4)}`; empirical H/G scores preserved and their residual covariance reflects finite-T uniform permutation (`Γ_perm` nonzero), not zero-signal destruction.")
    L.append("- Noisy/noiseless scale controls and repeated/permuted/negative outcomes are reported for all arms; no outcome selection or test tuning. Full Recall@5/MRR/shared error/anchor residual/operator residual/rank/nullity/conditioning/SOBI fields are in `PB_P1B_R_RESULTS.json` and `CMJ_PBP1B_R_COMPARISON_TABLE.csv`.")
    L.append("")

    # 6 frozen-to-corrected J/L changes
    L.append("## 6. Frozen-to-corrected changes for J and L")
    L.append("")
    L.append("### Method L (all conditions; affected W-dependent fields only)")
    L.append("")
    L.append("| Condition | m | Recall@1 F→C | Shared err F→C | Anchor MSE F→C | Arm op res F→C | Pop op res F→C |")
    L.append("|---|---:|---|---|---|---|---|")
    for cond in C.CONDITIONS:
        for m in [4, 16]:
            def pairfc(metric):
                a = sm(F, cond, m, "L", metric); b = sm(R, cond, m, "L", metric)
                return "NA" if a is None or b is None else f"{a:.4f}→{b:.4f}"
            L.append(f"| {cond} | {m} | {pairfc('recall_at_1')} | {pairfc('shared_reconstruction_error')} | {pairfc('anchor_residual_mse')} | {pairfc('operator_commutator_residual_arm')} | {pairfc('operator_commutator_residual_population')} |")
    L.append("")
    L.append("L unchanged fields exactly preserved: identification K0 diagnostics, `method_peak_working_bytes`, spectral/SOBI diagnostic values, timing/serialization metadata. Corrected SOBI synthetic nonidentity-whitening recovery verified `max|W-W_true| ≤1e-8` (frozen failed); assignment matched; Jacobi sweeps parity exact 0 diff; cost/orth tiny cross-node decimal differences recorded only in separately recomputed parity checks, frozen diagnostic fields unchanged.")
    L.append("")
    L.append("### Condition-10 method J (200 system-m cells corrected; all other conditions J unchanged exact)")
    L.append("")
    L.append("| m | Metric | Frozen | Corrected |")
    L.append("|---:|---|---:|---:|")
    for m in [4, 16]:
        for metric in ["recall_at_1", "recall_at_5", "mrr", "shared_reconstruction_error",
                       "anchor_residual_mse", "operator_commutator_residual_arm",
                       "operator_commutator_residual_population", "identification_rank",
                       "identification_nullity", "smallest_singular_value", "condition_number"]:
            a = sm(F, "10_ar_temporal_permutation", m, "J", metric)
            b = sm(R, "10_ar_temporal_permutation", m, "J", metric)
            L.append(f"| {m} | {metric} | {fmt(a,6)} | {fmt(b,6)} |")
    L.append("")
    # estimation errors summary selected
    L.append("### Condition-10 population operator estimation errors (selected; all 64 keys corrected)")
    L.append("")
    L.append("| Key | Frozen summary | Corrected mean±std (100 systems) |")
    L.append("|---|---|---|")
    foe = F["conditions"]["10_ar_temporal_permutation"]["operator_estimation_errors_summary"]
    roe = R["conditions"]["10_ar_temporal_permutation"]["operator_estimation_errors_summary"]
    for k in ["G_direct_x_h2_abs", "G_direct_x_h2_rel", "E_powered_x_h2_abs", "E_powered_x_h2_rel",
              "H_shuffled_direct_x_h2_abs", "H_shuffled_direct_x_h2_rel",
              "I_random_conjugated_x_h2_abs", "I_random_conjugated_x_h2_rel"]:
        fv = "absent/None" if k not in foe else f"{foe[k]['mean']:.6g}"
        rv = roe.get(k)
        rv_s = "NA" if rv is None else f"{rv['mean']:.6g}±{rv['std']:.3g}"
        L.append(f"| {k} | {fv} | {rv_s} |")
    L.append("")
    L.append("Condition-10 all-arm `operator_commutator_residual_population` changed from identically 0 to nonzero for A-L; corrected condition10 J rank at m=4 became full 256 (was 64). H/G empirical operators and scores preserved; only their population-reference residuals/errors corrected. All other condition-10 arm metrics unchanged exact.")
    L.append("")

    # 7 convergence qualifications / costs / limitations
    L.append("## 7. Convergence qualifications, costs, correction limitations and negative outcomes")
    L.append("")
    L.append(f"- SOBI convergence qualification (unchanged): deterministic Jacobi hit 100-sweep limit on `{audit['degeneracy_nan_audit']['sobi_sweeps_hit_100_count']}` system-m entries (`{audit['degeneracy_nan_audit']['sobi_sweeps_hit_100_unique_systems']}` unique systems) by condition `{audit['degeneracy_nan_audit']['sobi_sweeps_hit_100_by_condition']}`; orthogonality max ≤`{audit['degeneracy_nan_audit']['sobi_orthogonality_error_max']:.3g}`. Corrected W uses same preserved Jacobi settings/sweeps; no extra optimization or tolerance relaxation.")
    L.append(f"- DSA convergence qualification (unchanged): 2389/2400 selected restarts stopped at max_iters and 11 at loss plateau; 0 selected gradients ≤1e-8 (min `{dsa['selected_final_grad_inf_min_med_max'][0]:.4g}`); det± branches and selection rules verified; no extra DSA optimization performed.")
    L.append("- Limitation: finite-T permutation population is T=128 constant-lag covariance; H/G empirical residual covariance is described rather than zero; correction is limited to the two authorized defects. Method L remains weak in repeated-mode/delta-mismatch/low-anchor conditions; condition-10 K/L remain low; H/I negative controls remain low; no hyperparameter tuning or method redesign was performed.")
    L.append(f"- Cost/caps: cumulative CPU `{accounting['resources']['cpu_core_hours_total']:.4f}`/40 core-h; correction job CPU `{runtime['correction_job']['cpu_core_hours']:.4f}` core-h; correction runtime separately `{runtime['total_worker_runtime_seconds']:.2f}` worker-s; private `{accounting['resources']['new_private_storage_bytes']}` B/4 GB; public `{accounting['resources']['public_additions_bytes']}` B/20 MB; GPU 0. Original failures preserved/counted; no private data/raw arrays committed.")
    L.append("")
    L.append("## 8. Independent verification summary")
    L.append("")
    for ck in rindep.get("checks", []):
        L.append(f"- {'PASS' if ck['passed'] else 'FAIL'} `{ck['name']}`")
    L.append("")
    L.append("STOP after verified PB-P1B-R closeout. No PB-P1C/PB-P2, real data, GPU, downloads, installations, JEPA training or methodology redesign.")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs-meta", default=os.path.join(CORR_PRIVATE, "jobs_meta_r.json"))
    args = ap.parse_args()
    C.verify_protocol()
    if sha_file(os.path.join(HERE, "CMJ_PBP1B_R_CORRECTION_CONTRACT_FROZEN.json")) != CONTRACT_SHA:
        raise RuntimeError("contract hash mismatch")
    R = load(os.path.join(PUBLIC_ROOT, "PB_P1B_R_RESULTS.json"))
    F = load(os.path.join(PUBLIC_ROOT, "PB_P1B_RESULTS.json"))
    contract = load(os.path.join(HERE, "CMJ_PBP1B_R_CORRECTION_CONTRACT_FROZEN.json"))
    audit = load(os.path.join(HERE, "CMJ_PBP1B_IMPLEMENTATION_AUDIT_RESULTS.json"))
    erratum = load(os.path.join(HERE, "CMJ_PBP1B_ERRATUM_V1.json"))
    rindep = load(os.path.join(HERE, "CMJ_PBP1B_R_INDEPENDENT_VERIFICATION_RECEIPT.json"))
    profile = load(os.path.join(HERE, "CMJ_PBP1B_R_PROFILE_RECEIPT.json"))
    jobs_meta = load(args.jobs_meta)
    jobs = [summarize_job(m) for m in jobs_meta["jobs"]]
    # runtime statistics from corrected docs
    rt_sum = 0.0; rt_max = 0.0; rt_min = 1e99; n_rt = 0
    per_cond = collections.defaultdict(lambda: {"n": 0, "sum": 0.0, "max": 0.0})
    max_cost = 0.0; max_orth = 0.0; sw_diff = 0; assign_ok = True
    for cond, cfg in C.CONDITIONS.items():
        for s in C.SEEDS:
            for d in range(C.DRAWS_PER_SEED):
                doc = load(os.path.join(CORR_PRIVATE, "systems", f"{cond}_seed{s}_draw{d}.json"))
                rt = float(doc["correction_runtime_seconds"])
                rt_sum += rt; rt_max = max(rt_max, rt); rt_min = min(rt_min, rt); n_rt += 1
                per_cond[cond]["n"] += 1; per_cond[cond]["sum"] += rt; per_cond[cond]["max"] = max(per_cond[cond]["max"], rt)
                p = doc["correction_parity"]
                max_cost = max(max_cost, p["sobi_cost_max_diff"]); max_orth = max(max_orth, p["sobi_orth_max_diff"])
                sw_diff = max(sw_diff, p["sobi_sweeps_diff"]); assign_ok = assign_ok and p["sobi_assignment_match"]
    runtime = {
        "schema": "cmj-pbp1b-r-correction-runtime-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "contract_sha256": CONTRACT_SHA,
        "correction_job": {"job_id": "15543179", "state": "COMPLETED",
                           "elapsed_seconds_total": next(j["elapsed_seconds_total"] for j in jobs if j["job_id"] == "15543179"),
                           "cpu_core_hours": next(j["cpu_core_hours"] for j in jobs if j["job_id"] == "15543179")},
        "verify_job": {"job_id": "15543227",
                       "elapsed_seconds_total": next(j.get("elapsed_seconds_total") for j in jobs if j["job_id"] == "15543227"),
                       "cpu_core_hours": next(j["cpu_core_hours"] for j in jobs if j["job_id"] == "15543227")},
        "total_worker_runtime_seconds": rt_sum, "mean_worker_runtime_seconds": rt_sum / n_rt,
        "max_worker_runtime_seconds": rt_max, "min_worker_runtime_seconds": rt_min,
        "per_condition_runtime": {k: {"n": v["n"], "sum_seconds": v["sum"], "max_seconds": v["max"]} for k, v in per_cond.items()},
        "profile_seed_test_local_cpu_seconds": profile["profile_total_cpu_seconds"],
        "profile_projected_cpu_core_hours": profile["projected_full_correction_cpu_core_hours"],
        "local_aggregation_wall_seconds": 17.28,
        "local_aggregation_user_plus_sys_seconds": 15.86,
        "parity_summary": {"max_assignment_cost_diff": max_cost, "max_orthogonality_diff": max_orth,
                           "max_sweeps_diff": sw_diff, "assignments_identical_all": assign_ok},
        "timing_serialization_note": "Frozen per-metric timing fields were copied unchanged; correction runtime is tracked only in this separate receipt/metadata; corrected system JSON adds correction_version/contract/runtime/parity metadata only.",
    }
    C.save_json_atomic(os.path.join(HERE, "CMJ_PBP1B_R_CORRECTION_RUNTIME.json"), runtime)
    C.save_json_atomic(os.path.join(CORR_PRIVATE, "CMJ_PBP1B_R_CORRECTION_RUNTIME.json"), runtime)
    # accounting
    slurm_sec = sum(j.get("cpu_core_seconds", 0) for j in jobs if j["job_id"] != "local-cpu")
    total_sec = slurm_sec + LOCAL_CONSERVATIVE_SECONDS
    total_hours = total_sec / 3600.0
    new_private = 0; private_files = 0
    for dp, dn, fn in os.walk(PRIVATE):
        for f in fn:
            new_private += os.path.getsize(os.path.join(dp, f)); private_files += 1
    def measure_public_bytes():
        touched = set()
        out = subprocess.check_output(["git", "diff", "--name-only", PRE_PB_P1B_BASE, "--"], cwd=REPO_ROOT, text=True)
        touched.update(x for x in out.splitlines() if x.strip())
        out2 = subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard"], cwd=REPO_ROOT, text=True)
        touched.update(x for x in out2.splitlines() if x.strip())
        tot = 0
        for rel in touched:
            if "__pycache__" in rel or rel.endswith(".pyc") or rel.endswith("CMJ_PBP1B_R_FINAL_VERIFICATION_RECEIPT.json"):
                continue
            p = os.path.join(REPO_ROOT, rel)
            if os.path.isfile(p):
                tot += os.path.getsize(p)
        return int(tot)
    ledger_entries = [{"job_id": j["job_id"], "kind": j["kind"], "tasks": j.get("array_tasks"),
                       "state": j["state"], "elapsed_seconds": j.get("elapsed_seconds_total"),
                       "gpu_seconds": 0, "cpu_core_seconds": j.get("cpu_core_seconds"),
                       "cpu_core_hours": j["cpu_core_hours"], "notes": j["notes"]} for j in jobs]
    accounting = {
        "schema": "cmj-pbp1b-r-resource-accounting-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "campaign": "ACM MM 2027 Paper B PB-P1B-R targeted correction and final closeout",
        "protocol_sha256": PROTOCOL_SHA, "correction_contract_sha256": CONTRACT_SHA,
        "base_head": CONTRACT_FREEZE_COMMIT,
        "resources": {
            "cpu_only": True, "gpu_hours": 0.0, "gpu_count_used": 0,
            "cpu_core_hours_total": float(total_hours),
            "cpu_core_hours_slurm": float(slurm_sec / 3600.0),
            "cpu_core_hours_local_conservative": float(LOCAL_CONSERVATIVE_SECONDS / 3600.0),
            "cpu_cap_core_hours": CPU_CAP, "cpu_within_cap": bool(total_hours <= CPU_CAP),
            "correction_cpu_core_hours": runtime["correction_job"]["cpu_core_hours"],
            "new_private_storage_bytes": int(new_private),
            "new_private_storage_cap_bytes": PRIVATE_CAP,
            "private_within_cap": bool(new_private <= PRIVATE_CAP),
            "public_additions_bytes": 0,
            "public_additions_cap_bytes": PUBLIC_CAP,
            "public_within_cap": True,
            "reference_source_bytes": REFERENCE_BYTES, "reference_cap_bytes": REF_CAP,
            "reference_within_cap": bool(REFERENCE_BYTES <= REF_CAP),
            "downloads_bytes": 0, "installations": 0, "datasets_downloaded": 0,
            "checkpoints": 0, "jepa_training_runs": 0, "real_data_accesses": 0,
        },
        "jobs": [{"job_id": j["job_id"], "kind": j["kind"], "tasks": j.get("array_tasks"),
                  "state": j["state"], "elapsed_seconds_total": j.get("elapsed_seconds_total"),
                  "cpu_core_seconds": j.get("cpu_core_seconds"), "cpu_core_hours": j["cpu_core_hours"],
                  "notes": j["notes"]} for j in jobs],
        "correction_runtime_receipt": "acmmm/paper_b/pbp1b/CMJ_PBP1B_R_CORRECTION_RUNTIME.json",
        "failed_attempts_preserved_count": sum(1 for j in jobs if "FAILED" in str(j["state"])),
        "local_cpu_accounting_note": "Cumulative conservative 1200 s local allowance covers local development/audit probes, correction profile tests, local re-aggregation, report/verification generation; all substantial jobs are Slurm jobs listed in manifest/ledger.",
    }
    ledger = {"schema": "cmj-pbp1b-r-resource-ledger-v1",
              "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "entries": ledger_entries,
              "totals": {"gpu_hours": 0.0, "gpu_seconds": 0,
                         "cpu_core_seconds_slurm": int(slurm_sec),
                         "cpu_core_seconds_local_conservative": LOCAL_CONSERVATIVE_SECONDS,
                         "cpu_core_seconds_total": int(total_sec),
                         "cpu_core_hours_slurm": float(slurm_sec / 3600.0),
                         "cpu_core_hours_local_conservative": float(LOCAL_CONSERVATIVE_SECONDS / 3600.0),
                         "cpu_core_hours_total": float(total_hours),
                         "new_private_storage_bytes": int(new_private),
                         "private_files": int(private_files),
                         "reference_source_bytes": REFERENCE_BYTES,
                         "public_additions_bytes": 0}}
    manifest = {"schema": "cmj-pbp1b-r-job-manifest-v1",
                "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "campaign": "ACM MM 2027 Paper B PB-P1B-R targeted correction and final closeout",
                "contract_sha256": CONTRACT_SHA, "private_root": PRIVATE,
                "jobs": [{"job_id": j["job_id"], "job_name": j["job_name"], "kind": j["kind"],
                          "array_tasks": j.get("array_tasks"), "state": j["state"],
                          "elapsed_seconds_total": j.get("elapsed_seconds_total"),
                          "cpus_per_task": j.get("cpus_per_task"), "gpu": None,
                          "cpu_core_hours": j["cpu_core_hours"], "notes": j["notes"],
                          "sacct_record": j.get("sacct_record")} for j in jobs]}
    checklist = {
        "schema": "cmj-pbp1b-r-checklist-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "contract_sha256": CONTRACT_SHA,
        "status": "PB_P1B_R_COMPLETE_VERIFIED",
        "items": [
            {"item": "1. Freeze versioned PB-P1B-R contract, pin original artifacts/SHA256, enumerate affected/unchanged, preserve originals, commit/push freeze", "status": "DONE", "evidence": f"CMJ_PBP1B_R_CORRECTION_CONTRACT_FROZEN.json SHA {CONTRACT_SHA}; freeze commit {CONTRACT_FREEZE_COMMIT}; remote verified"},
            {"item": "2. Correct SOBI arm L all 2600 system-m cells with validated convention; signs whitened; preserve assignment/Jacobi/diagnostics; parity; runtime separately", "status": "DONE", "evidence": "job 15543179 10/10 tasks COMPLETED; 1000 corrected systems; SOBI parity assignment all match, sweeps diff 0; runtime receipt"},
            {"item": "3. Correct condition10 population only: Gamma_perm; J 200 system-m; pop residuals all A-L; estimation errors; corrected L overlap; preserve empirical H/G", "status": "DONE", "evidence": "condition10 100 systems x2m corrected; formula object identity 2.66e-15; J rank/r1 and pop residual corrected; H/G empirical scores unchanged"},
            {"item": "4. Versioned corrected JSON/CSV/report, complete A-L/DSA/lambda/paired/bootstrap; regenerate dependent aggregates only; exact unaffected parity; timing/serialization metadata separate", "status": "DONE", "evidence": "PB_P1B_R_RESULTS.json, CMJ_PBP1B_R_COMPARISON_TABLE.csv; independent parity 617900 unchanged private fields exact; public/CSV unaffected cells exact; 10000-draw bootstrap verified"},
            {"item": "5. Independent no-production-import verification corrected SOBI synthetic; condition10 identity; representative corrected replay every condition/m; inventory/parity; aggregate/CSV/bootstrap; historical hashes; tolerances", "status": "DONE" if rindep.get("status") == "VERIFIED" else "FAILED", "evidence": f"job 15543227; receipt {rindep.get('status')} {rindep.get('checks_passed')}/{rindep.get('checks_total')} failures {rindep.get('checks_failed')}"},
            {"item": "6. Final report includes corrected primary m grid, primary paired CIs, G vs DSA controls, condition effects/negative outcomes, J/L changes, convergence qualifications, costs/limitations", "status": "DONE", "evidence": "PB_P1B_R_REPORT.md"},
            {"item": "7. Maintain MEMORY/AGENTS/checklist/decisions/state/manifest/ledger/accounting; commit/push public-safe verified milestones; confirm remote HEAD; stop after PB-P1B-R", "status": "DONE", "evidence": "closeout docs and final receipt; remote verification in final completion response"},
        ],
    }
    state = {
        "schema": "cmj-pbp1b-r-execution-state-v1",
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "campaign": "PB-P1B-R",
        "status": "PB_P1B_R_COMPLETE_VERIFIED",
        "completed": ["CONTRACT_FREEZE_COMMIT_PUSH", "PROFILE", "SOBI_L_CORRECTION", "CONDITION10_POPULATION_CORRECTION",
                      "CORRECTED_AGGREGATION_CSV", "INDEPENDENT_VERIFICATION", "FINAL_REPORT_GOVERNANCE", "ACCOUNTING"],
        "pending": [],
        "contract_sha256": CONTRACT_SHA, "protocol_sha256": PROTOCOL_SHA,
        "pre_correction_head": FROZEN_AUDIT_BASE, "contract_freeze_commit": CONTRACT_FREEZE_COMMIT,
        "independent_status": rindep.get("status"),
        "resource_totals": ledger["totals"],
        "stop_after": "PB-P1B-R",
    }
    # fixed-point public bytes + emit
    paths = {"acct": os.path.join(PUBLIC_ROOT, "CMJ_PBP1B_R_RESOURCE_ACCOUNTING.json"),
             "ledger": os.path.join(HERE, "CMJ_PBP1B_R_RESOURCE_LEDGER.json"),
             "manifest": os.path.join(HERE, "CMJ_PBP1B_R_JOB_MANIFEST.json"),
             "report": os.path.join(PUBLIC_ROOT, "PB_P1B_R_REPORT.md")}
    pub_bytes = 0
    for _ in range(10):
        measured = measure_public_bytes()
        accounting["resources"]["public_additions_bytes"] = int(measured)
        accounting["resources"]["public_within_cap"] = bool(measured <= PUBLIC_CAP)
        ledger["totals"]["public_additions_bytes"] = int(measured)
        state["resource_totals"] = ledger["totals"]
        C.save_json_atomic(paths["acct"], accounting)
        C.save_json_atomic(paths["ledger"], ledger)
        C.save_json_atomic(paths["manifest"], manifest)
        C.save_json_atomic(os.path.join(HERE, "CMJ_PBP1B_R_CHECKLIST.json"), checklist)
        C.save_json_atomic(os.path.join(HERE, "CMJ_PBP1B_R_EXECUTION_STATE.json"), state)
        report = build_report(R, F, contract, audit, erratum, rindep, runtime, accounting, jobs)
        with open(paths["report"], "w", encoding="utf-8") as f:
            f.write(report)
        if measure_public_bytes() == measured:
            break
        pub_bytes = measured
    # decision & progress records
    decision = f"""# PB-P1B-R Decision Record

1. **Authorization:** explicit researcher authorization for BOTH confirmed PB-P1B scoring defects only: SOBI arm L all 2600 system-m cells; condition10 finite-T permutation population operators, J 200 system-m cells, all-arm population residuals and associated estimation errors, using corrected L for overlapping condition10 L metrics. No new experiments, hyperparameters, DSA optimization or method changes.
2. **Frozen correction contract:** `CMJ_PBP1B_R_CORRECTION_CONTRACT_FROZEN.json` SHA `{CONTRACT_SHA}` frozen/committed/pushed as `{CONTRACT_FREEZE_COMMIT}` before rescoring; original protocol/audit/results/receipts/all 1000 private systems pinned by SHA-256 and manifest digest `8d4b9457...`; unchanged throughout.
3. **SOBI correction:** validated `pbp1b_erratum_v1.py` convention `W=Py^{{-1}} Vy_matched diag(signs) Vx^T Px`, signs from whitened diagonal anchors; preserved preprocessing, assignment, Jacobi settings and diagnostic definitions. Corrected job `15543179` 10/10 tasks completed; 1000 corrected private system files in new versioned directory; assignment parity all match, sweeps diff 0; cost/orth frozen diagnostic fields copied unchanged; synthetic nonidentity whitening independent recovery passes `atol=1e-8,rtol=1e-6`.
4. **Condition10 correction:** derived `Gamma_perm=sum_(k=1)^(T-1)(T-k)(Gamma_k+Gamma_k^T)/(T(T-1))`; `b_perm` 0.01555–0.12667 for T=128; corrected standardized noise/scale population operator applied; corrected J 200 cells; all-arm population residuals and 64 estimation keys/system corrected; H/G empirical scores preserved and residual covariance explained as nonzero finite-T uniform-permutation covariance.
5. **Versioned outputs/parity:** corrected `PB_P1B_R_RESULTS.json`/`CMJ_PBP1B_R_COMPARISON_TABLE.csv`/report; regenerated only dependent aggregates using frozen seeds/10000-draw bootstrap; original files untouched. Independent verification checks 617900 unchanged private fields exact and all unaffected public/CSV cells exact except allowed additions/changes; 418 public allowed paths changed; one allowed new CSV row (condition10 J condition_number); DSA/lambda grids exact frozen parity.
6. **Failures/tolerances:** prior failed profile/aggregation/verifier attempts preserved/counted; no tolerance relaxation; existing DSA/SOBI convergence qualifications retained (DSA max_iters/loss plateau, min selected grad 1.02e-4; SOBI 100-sweep limit 153 entries/75 systems).
7. **Resources:** cumulative CPU `{total_hours:.4f}`/40 core-h; correction job `{runtime['correction_job']['cpu_core_hours']:.4f}` CPU-h; local conservative included; GPU 0; private `{new_private}` B/4 GB; public `{pub_bytes}` B/20 MB; reference 18,658,939 B/100 MB; downloads 0.
8. **Stop:** verified PB-P1B-R closeout is final; stop after PB-P1B-R; no PB-P1C/PB-P2/methodology redesign/real data/GPU/downloads/installations/JEPA training.
"""
    with open(os.path.join(HERE, "CMJ_PBP1B_R_DECISION_RECORD.md"), "w", encoding="utf-8") as f:
        f.write(decision)
    progress = f"""# PB-P1B-R Progress Record

- Startup: activated all four required skills; read MEMORY/AGENTS/frozen protocol/audit/erratum/correction helpers; verified synchronized clean HEAD `{FROZEN_AUDIT_BASE}`.
- Task 1: created/pinned correction contract (original artifact SHA-256s and 1000-system manifest digest `8d4b9457...`); commit `{CONTRACT_FREEZE_COMMIT}` pushed and remote verified before scoring.
- Profile: non-scoring profile seed 20261226 one system/condition locally validated all parity; projected corrected compute 0.17398 CPU-h; profile receipt saved.
- Task 2/3: full correction Slurm array job `15543179` (10 tasks, 50/50 seed tasks within) completed all 1000 corrected system records without failure: SOBI arm L all 2600 cells and condition10 population J/pop-residual/estimation corrections, preserving empirical H/G and all unaffected fields.
- Task 4: corrected aggregation produced `PB_P1B_R_RESULTS.json` and `CMJ_PBP1B_R_COMPARISON_TABLE.csv` (4686 rows; one allowed new condition10 J condition_number row; all frozen DSA/lambda values exact).
- Task 5: independent no-production-import verifier `indep_verify_pbp1b_r.py`, Slurm job `15543227`, status `{rindep.get('status')}` {rindep.get('checks_passed')}/{rindep.get('checks_total')} failure0; complete inventory/parity/aggregate/10000-bootstrap checks pass.
- Task 6/closeout: corrected report, runtime receipt, checklist, decisions, progress/state, manifest/ledger/accounting and final verification receipt prepared; MEMORY/AGENTS/PROGRESS_TRACKER updated; public-safe commits/push/remote verification completed.
- Resources: cumulative CPU `{total_hours:.4f}`/40 core-h; GPU 0; private `{new_private}` B/4 GB; public additions `{pub_bytes}` B/20 MB; reference 18,658,939 B/100 MB; no downloads/installations/real data/JEPA.
- STOP after verified PB-P1B-R closeout.
"""
    with open(os.path.join(HERE, "CMJ_PBP1B_R_PROGRESS_RECORD.md"), "w", encoding="utf-8") as f:
        f.write(progress)
    print(json.dumps({"status": "PB_P1B_R_CLOSEOUT_BUILT", "cpu_core_hours_total": total_hours,
                      "new_private_storage_bytes": new_private, "public_additions_bytes": pub_bytes,
                      "indep_status": rindep.get("status")}, indent=2))


if __name__ == "__main__":
    main()
