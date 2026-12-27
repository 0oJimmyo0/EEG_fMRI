#!/usr/bin/env python3
"""Build PB-ASY1R consolidated public report from verified results/receipts."""
from __future__ import annotations

import json
import os
import time

ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion/acmmm/paper_b"
RES = os.path.join(ROOT, "PB_ASY1R_RESULTS.json")
OUT = os.path.join(ROOT, "PB_ASY1R_CONSOLIDATED_FINAL_REPORT.md")
VER = os.path.join(ROOT, "pbasy1r", "CMJ_PBASY1R_INDEPENDENT_VERIFICATION_RECEIPT.json")
ACC = os.path.join(ROOT, "CMJ_PBASY1R_RESOURCE_ACCOUNTING.json")
FR = os.path.join(ROOT, "CMJ_PBASY1R_FINAL_VERIFICATION_RECEIPT.json")
REGIMES = ["fixed0", "fixed1", "fixed2", "fixed4", "fixed8", "iid_uniform_0_8", "correlated_0_8"]
ARMS = ["M2", "M3", "M4", "M5", "R1", "R2", "R3", "R4", "R5", "R6"]
BENCH_ARMS = ["M4", "R3", "M5", "R2", "bounded_M5", "bounded_R2"]


def fn(x, nd=6, sign=False):
    if x is None:
        return "NA"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, int):
        return str(x)
    if not isinstance(x, (int, float)):
        return str(x)
    if abs(x) != 0 and (abs(x) < 1e-4 or abs(x) >= 1e5) and not sign:
        return f"{x:.3e}"
    return (f"{{:+.{nd}f}}" if sign else f"{{:.{nd}f}}").format(x)


def getm(metrics, key, stat="mean"):
    d = metrics.get(key)
    if not d:
        return None
    return d.get(stat)


def main():
    res = json.load(open(RES, encoding="utf-8"))
    ver = json.load(open(VER, encoding="utf-8")) if os.path.isfile(VER) else None
    acc = json.load(open(ACC, encoding="utf-8")) if os.path.isfile(ACC) else None
    fr = json.load(open(FR, encoding="utf-8")) if os.path.isfile(FR) else None
    pre = json.load(open(os.path.join(ROOT, "pbasy1r", "CMJ_PBASY1R_PRECHECK_RECEIPT.json"), encoding="utf-8"))
    hp = json.load(open(os.path.join(ROOT, "pbasy1r", "CMJ_PBASY1R_HISTORICAL_PARITY_RECEIPT.json"), encoding="utf-8"))
    prof = json.load(open(os.path.join(ROOT, "pbasy1r", "CMJ_PBASY1R_PROFILE_RECEIPT.json"), encoding="utf-8"))
    L = []
    L.append("# ACM MM 2027 Paper B — PB-ASY1R Correctability versus Predictive Capacity Consolidated Final Report")
    L.append("")
    L.append(f"**Status:** implementation/training/evaluation/benchmark and independent verification `{ver.get('status') if ver else 'PENDING'}`; descriptive only, executor only, no literature review, methodology redesign, architecture search, tuning, research decision, ASY2 or subsequent experiments.")
    L.append("")
    L.append("**Repository / branch / base HEAD:** `https://github.com/0oJimmyo0/EEG_FMRI`, branch `codex/acmmm-robust-fusion`, base HEAD `1fb117fe773365cd1df9ad3007837528ac4c85db`. Prior PB-N1–PB-L1 and PB-ASY0/ASY1 public/private evidence preserved read-only.")
    L.append("")
    L.append(f"**Frozen machine-readable protocol:** `acmmm/paper_b/pbasy1r/CMJ_PBASY1R_PROTOCOL_FROZEN.json` SHA-256 `{res['protocol_sha256']}` (frozen before new-arm outcome scoring at commit `20168d3`). Official reference pins reused unchanged: S5 `3c18fdb6b06414da35e77b94b9cd855f6a95ef17`, Mamba `e9594ce1c732d97440f0332fdc43170a2294dbfa`, MiniROAD `8307131c1304952d786116ed477c267320ad58f1`, WEAR `65cb6c4fda912dbce9b243e67d8a9bc73f4d87ba`.")
    L.append("")
    L.append("**Scope, provenance and claim limits:** WEAR development `sbj_1..17` standardized caches and original PB-N3B rotations; train only original backbone-training groups, policy-fit groups reserved untouched, evaluate only original G_k; seeds `[42,1027,3407,67,666]`; no test/`sbj_0` access; zero dataset/checkpoint downloads; no new reference source fetch. Synthetic delivery delays are distinguished from measured A6000 execution overhead. Descriptive only: no physical sensing, energy-saving, strict end-to-end causality/real-time, confirmatory-significance, competitor-equivalence or publication-success claim; shared-training dependence across rotations acknowledged. I3D internal receptive-field, optical-flow support and upstream normalization fit remain `UNVERIFIED`; nominal window-end availability used.")
    L.append("")
    L.append("## Task 1 — Matched architecture diagnosis")
    L.append("")
    L.append("All new arms reuse original splits, frozen PB-N3C preprocessing, AdamW recipe (lr 1e-3, weight decay 1e-4, foreach=False), 20 fixed epochs, chunk 128 detached-state truncated-gradient semantics, identical ASY1 IID uniform `[0,8]` training delay schedules for R1–R3 and zero-delay-only schedules for R4–R6, and identical evaluation delay traces across arms/seeds. No expensive-modality feedback enters correctable recurrence c_t/a_t/P_t; readout changes affect only logits. Historical M2–M5 were recovered read-only with parity checks; no old artifacts were copied or modified.")
    L.append("")
    L.append("### Arm parameter counts and training costs")
    L.append("")
    L.append("| Arm | Description | Parameters | Runs | Training seconds mean | min | max | total | Updates/run |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    desc = {
        "M2": "historical synchronous multimodal privileged GRU",
        "M3": "historical arrival-time GRU",
        "M4": "historical delay-conditioned GRU",
        "M5": "historical timestamp-correctable transport recurrence",
        "R1": "M5 recurrence + LN(c),LN(m) MLP GELU readout",
        "R2": "M5 recurrence + LN(c),LN(m) interaction [u;v;u*v] readout (primary candidate)",
        "R3": "M4 delay-conditioned GRU + LayerNorm(hidden) MLP GELU readout",
        "R4": "original M5 architecture trained zero-delay only",
        "R5": "R2 architecture trained zero-delay only",
        "R6": "original M4 architecture trained zero-delay only",
    }
    for arm in ARMS:
        tc = res["training_costs"][arm]
        L.append(f"| {arm} | {desc[arm]} | {res['arm_metadata'][arm]['parameter_count']} | {tc['n_runs']} | "
                 f"{fn(tc['elapsed_seconds_mean'],2)} | {fn(tc['elapsed_seconds_min'],2)} | "
                 f"{fn(tc['elapsed_seconds_max'],2)} | {fn(tc['elapsed_seconds_total'],2)} | {fn(tc.get('updates_per_run_mean', tc.get('updates_per_run')),1)} |")
    L.append("")
    L.append(f"- Historical M2–M5 parity: **{hp['status']}** — {hp['checks']['old_m2_m5_checkpoints_meta_hash_recipe']['n_checkpoints']} checkpoints hash/meta/recipe verified; "
             f"{hp['checks']['stored_logit_metric_reconstruction']['participant_arm_entries']} participant-arm metric reconstructions max abs `{hp['checks']['stored_logit_metric_reconstruction']['max_abs']:.3e}` with violations `{hp['checks']['stored_logit_metric_reconstruction']['violations_over_1e-10']}`; "
             f"{hp['checks']['old_logit_sha256_and_checkpoint_links']['n_eval_configs']} old logit configs sha/checkpoint links verified; ledger equal-availability/trace checks passed `{hp['checks']['arrival_ledgers_equal_availability_traces']['passed']}`; old M7 parity max abs `{hp['checks']['old_m7_replay_parity_entries']['max_abs']:.3e}`.")
    L.append("")
    L.append("### Primary contrasts at primary delay regime fixed4")
    L.append("")
    L.append("| Contrast | Metric | Mean diff | 95% CI | positive/negative/zero (n) | median diff |")
    L.append("|---|---|---:|---|---|---:|")
    for cname, cd in res["primary_contrasts"]["fixed4"]["primary_arms"].items():
        if cd is None:
            continue
        for mk in ("macro_f1_19", "ce", "accuracy", "transition_f1", "transition_accuracy", "transition_ce",
                   "latency_mean_ms", "throughput_updates_per_sec", "correction_cost_mean_ms", "bounded_vs_online_latency_ratio"):
            st = cd.get(mk)
            if st is None:
                continue
            pos = st.get("positive_count"); neg = st.get("negative_count"); zero = st.get("zero_count"); npair = st.get("n_pairs")
            ci = f"[{fn(st.get('ci95_low'),6)}, {fn(st.get('ci95_high'),6)}]"
            L.append(f"| {cname} | {mk} | {fn(st['mean_difference'],6,True)} | {ci} | {pos}/{neg}/{zero} ({npair}) | {fn(st['median_difference'],6,True)} |")
    L.append("")
    L.append("All unordered applicable-arm pairwise contrasts (10 arms at fixed0, 7 arms at other regimes), anonymous sorted paired deltas and participant consistency counts are in `PB_ASY1R_RESULTS.json` and the comparison CSV; requested secondary contrasts are summarized below (Macro-F1 and CE).")
    L.append("")
    L.append("| Requested contrast | Regime | Macro-F1 mean diff [95% CI] | pos/neg/zero | CE mean diff | Accuracy diff | Transition-F1 diff |")
    L.append("|---|---|---|---:|---:|---:|---:|")
    order_sec = ["R2-M5", "R2-R1", "R1-M5", "R5-R6", "R4-R6", "M5-R4", "R2-R5", "M4-R6",
                 "R2-R3_all_regimes", "R2-M4_all_regimes"]
    for k in order_sec:
        sec = res["secondary_contrasts"].get(k, {})
        for reg in REGIMES:
            cd = sec.get(reg)
            if not cd:
                continue
            mf = cd.get("macro_f1_19", {})
            ce = cd.get("ce", {})
            ac = cd.get("accuracy", {})
            tf = cd.get("transition_f1", {})
            ci = f"[{fn(mf.get('ci95_low'),6)}, {fn(mf.get('ci95_high'),6)}]"
            pnz = f"{mf.get('positive_count')}/{mf.get('negative_count')}/{mf.get('zero_count')}"
            L.append(f"| {k} | {reg} | {fn(mf.get('mean_difference'),6,True)} {ci} | {pnz} | "
                     f"{fn(ce.get('mean_difference'),6,True)} | {fn(ac.get('mean_difference'),6,True)} | {fn(tf.get('mean_difference'),6,True)} |")
    L.append("")
    L.append("### All-arm performance summaries (participant-mean 19-class Macro-F1 / CE / accuracy / transition F1)")
    L.append("")
    L.append("| Regime | Arm | Macro-F1 | CE | Accuracy | Transition F1 | Transition accuracy | Transition CE |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for reg in REGIMES:
        R = res["regime_results"][reg]
        for arm in R["applicable_arms"]:
            M = R["arms"][arm]["metrics"]
            L.append(f"| {reg} | {arm} | {fn(getm(M,'macro_f1_19'))} | {fn(getm(M,'ce'))} | {fn(getm(M,'accuracy'))} | "
                     f"{fn(getm(M,'transition_f1'))} | {fn(getm(M,'transition_accuracy'))} | {fn(getm(M,'transition_ce'))} |")
    L.append("")
    L.append("## Task 2 — Optimized bounded-suffix chronological replay baseline")
    L.append("")
    L.append("Bounded-suffix replay for M5/R2 caches the memory state immediately before the earliest affected timestamp (ring length D+1=9, D=8), pending origin c_s/P_s (max 8, deleted on arrival), causal a scalars and stored delivered b vectors. At arrivals it reads only delivered visual rows, updates b_s, replays the affected suffix at original timestamps with `m_u=a_u*m_u-1+b_u` (zero for not-yet-delivered observations), emits readout(c_t,m_t), and takes one causal step on non-arrival rows. No unavailable/future payload is read; each observation is applied once. Parity vs online correction and literal full-prefix replay is verified independently under every original regime for M5/R2. No full-prefix-only speed claims are made.")
    L.append("")
    L.append("### Benchmark summaries across 20 rotation/seed runs (A6000, batch-one, cached host features, 64 warm-up + 1024 timed updates)")
    L.append("")
    L.append("| Regime | Arm | Latency mean ms | P50 | P95 | P99 | Throughput upd/s | Peak CUDA B | Cache analytic B | Cache measured B | Replayed rows mean/max | Correction cost mean / P50 ms | Bounded/online latency ratio |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|")
    for reg in REGIMES:
        bs = res["regime_results"][reg]["benchmark_runs_summary"]
        for arm in BENCH_ARMS:
            S = bs[arm]
            def m(k, d=4):
                st = S.get(k)
                return fn(st["mean"], d) if st else "NA"
            if arm in ("bounded_M5", "bounded_R2"):
                rr = f"{m('replayed_rows_timed_mean',3)}/{m('replayed_rows_timed_max',0)}"
                ratio = m("bounded_vs_online_latency_ratio", 4)
                cc = "NA"
            else:
                rr = "NA"
                ratio = "NA"
                if arm in ("M5", "R2"):
                    cc = f"{m('correction_cost_mean_ms',4)} / {m('correction_cost_p50_ms',4)}"
                else:
                    cc = "NA"
            L.append(f"| {reg} | {arm} | {m('mean_ms')} | {m('p50_ms')} | {m('p95_ms')} | {m('p99_ms')} | "
                     f"{m('throughput_updates_per_sec',2)} | {fn(S.get('peak_cuda_allocated_bytes',{}).get('mean'),0)} | "
                     f"{fn(S.get('cache_overhead_bytes_analytic',{}).get('mean'),0)} | "
                     f"{fn(S.get('cache_overhead_bytes_measured',{}).get('mean'),0)} | {rr} | {cc} | {ratio} |")
    L.append("")
    L.append("### Bounded-replay versus online summary (per regime; base model)")
    L.append("")
    L.append("| Regime | Base | Online mean ms | Bounded mean ms | Latency ratio | Throughput ratio | Replayed rows mean/max | Max pending | Cache analytic/measured B | Online correction cost mean / P50 ms |")
    L.append("|---|---|---:|---:|---:|---:|---|---:|---|---:|")
    for reg in REGIMES:
        O = res["optimized_replay_by_regime"][reg]
        for base in ("M5", "R2"):
            o = O[base]
            L.append(f"| {reg} | {base} | {fn(o['online_mean_ms']['mean'],4)} | {fn(o['bounded_mean_ms']['mean'],4)} | "
                     f"{fn(o['latency_ratio_bounded_over_online']['mean'],4)} | {fn(o['throughput_ratio_bounded_over_online']['mean'],4)} | "
                     f"{fn(o['replayed_rows_timed_mean']['mean'],3)}/{fn(o['replayed_rows_timed_max']['mean'],0)} | "
                     f"{fn(o['max_pending_cache_entries_observed']['mean'],0)} | "
                     f"{fn(o['cache_overhead_bytes_analytic']['mean'],0)}/{fn(o['cache_overhead_bytes_measured']['mean'],0)} | "
                     f"{fn(o['online_correction_cost_mean_ms']['mean'],4)} / {fn(o['online_correction_cost_p50_ms']['mean'],4)} |")
    L.append("")
    L.append("Replayed-row distributions (counts of suffix lengths 1..9 summed over 20 runs/1024 timed updates per run), parity max errors and per-run latency samples are stored in private benchmark files and independently recomputed by the checker.")
    L.append("")
    L.append("## Task 3 — Independent verification")
    L.append("")
    if ver:
        L.append(f"- **Status:** `{ver['status']}`; checks passed **{ver['checks_passed']}/{ver['checks_total']}**; failure_count **{ver['failure_count']}**; checker imports production modules: `{ver.get('checker_imports_production')}`; elapsed `{fn(ver.get('elapsed_seconds'),1)}` s.")
        L.append(f"- **Coverage:** `{json.dumps(ver.get('coverage'), sort_keys=True)}`.")
        L.append(f"- **Max errors:** `{json.dumps(ver.get('max_errors'), sort_keys=True)}`.")
        if ver.get("failures"):
            L.append(f"- **Failures:** `{ver.get('failures')}`")
        L.append("- Check list: " + "; ".join(f"`{c['name']}`={'PASS' if c['passed'] else 'FAIL'}" for c in ver.get("checks", [])))
    else:
        L.append("- Pending.")
    fr_path = os.path.join(ROOT, "pbasy1r", "CMJ_PBASY1R_CHECKER_FAILURE_RECORD.json")
    if os.path.isfile(fr_path):
        frd = json.load(open(fr_path, encoding="utf-8"))
        L.append(f"- Preserved failed checker evidence: `{frd.get('status','FAILED')}` attempts `{len(frd.get('attempts', []))}` in `pbasy1r/CMJ_PBASY1R_CHECKER_FAILURE_RECORD.json`; no tolerance was relaxed.")
    L.append("")
    L.append(f"- Synthetic differentiable precheck: **{pre['status']}**; {pre['tests_passed']} tests; arrival R3 gradient max abs `{pre['arrival_gradient_max_abs']:.3e}`; correctable R1/R2 gradient max abs `{pre['correctable_gradient_max_abs']}`; readout gradients `{pre['readout_gradient_max_abs']}`; bounded/literal synthetic replay parity max abs `{pre['bounded_replay_parity_max_abs']:.3e}` / `{pre['literal_replay_parity_max_abs']:.3e}`; corruption invariance `{pre['corruption_invariance_max_abs']}`; chunk-truncation/readout-independence/transport/timestamp checks passed; parameter counts `{pre['parameter_counts']}`.")
    L.append(f"- Profile receipt: projected conservative GPU-hours `{prof['total_conservative_gpu_hours_estimate']:.4f}` / `5.0`, within limits `{prof['projection_within_limits']}`; hardware `{prof.get('cuda_device_name')}`; precheck/profile receipts public under `pbasy1r/`.")
    L.append("")
    L.append("## Resource accounting and deliverables")
    L.append("")
    if acc:
        def g(*keys, default="NA"):
            cur = acc
            for k in keys:
                if isinstance(cur, dict) and k in cur:
                    cur = cur[k]
                else:
                    return default
            return cur
        L.append(f"- **GPU:** total `{g('gpu_hours_a6000','total')}` A6000 h / `{g('gpu_hours_a6000','cap')}` cap; max concurrent campaign A6000 `{g('gpu_hours_a6000','max_concurrent_campaign')}` / `{g('gpu_hours_a6000','max_concurrent_cap')}`.")
        L.append(f"- **CPU:** total `{g('cpu_core_hours','total')}` core-h / `{g('cpu_core_hours','cap')}` cap; **new private storage:** `{acc.get('new_private_storage_bytes')}` B / `{acc.get('new_private_storage_cap')}` cap; **downloads:** `{acc.get('downloads_bytes')}` B; **public additions:** `{acc.get('public_additions_bytes')}` B / `{acc.get('public_additions_cap')}` cap; **reference source transient:** `{acc.get('reference_source_bytes_transient', 0)}` B.")
        L.append(f"- All attempts including failed/cancelled/retried/debug jobs are recorded in `pbasy1r/CMJ_PBASY1R_JOB_MANIFEST.json`, `pbasy1r/CMJ_PBASY1R_RESOURCE_LEDGER.json`, `CMJ_PBASY1R_RESOURCE_ACCOUNTING.json` and `pbasy1r/CMJ_PBASY1R_CHECKLIST.json`.")
    else:
        L.append("- Resource accounting pending.")
    L.append("")
    if fr:
        L.append(f"- Final verification receipt `acmmm/paper_b/CMJ_PBASY1R_FINAL_VERIFICATION_RECEIPT.json`: status `{fr.get('status')}`, all key file hashes verified `{fr.get('all_hashes_verified')}`, HEAD `{fr.get('head')}` (remote synchronized: `{fr.get('remote_head_matches')}`).")
    L.append("- Public deliverables: `PB_ASY1R_RESULTS.json`, `PB_ASY1R_CONSOLIDATED_FINAL_REPORT.md`, `CMJ_PBASY1R_COMPARISON_TABLE.csv`, `CMJ_PBASY1R_FINAL_VERIFICATION_RECEIPT.json`, `CMJ_PBASY1R_RESOURCE_ACCOUNTING.json`; stage receipts/scripts/governance under `acmmm/paper_b/pbasy1r/`.")
    L.append("- Private artifacts (checkpoints, eval logits/metrics, benchmark samples, logs, recovery/verification details) remain only under the authorized private root; public machine results/CSV contain aggregate/anonymous data with no participant IDs or private paths.")
    L.append("- **STOP after PB-ASY1R.** No ASY2, external expansion, architecture search, hyperparameter tuning, test/`sbj_0` access, literature review or methodology redesign.")
    L.append("")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("WROTE", OUT, os.path.getsize(OUT))


if __name__ == "__main__":
    main()
