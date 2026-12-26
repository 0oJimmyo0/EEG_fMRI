#!/usr/bin/env python3
"""Build consolidated PB-ASY0-PB-ASY1 final report from public results/receipts."""
from __future__ import annotations
import json, os, time

ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion/acmmm/paper_b"
RES = os.path.join(ROOT, "PB_ASY0_PB_ASY1_RESULTS.json")
VER = os.path.join(ROOT, "pbasy1", "CMJ_PBASY1_INDEPENDENT_VERIFICATION_RECEIPT.json")
OUT = os.path.join(ROOT, "PB_ASY0_PB_ASY1_CONSOLIDATED_FINAL_REPORT.md")
REGIMES = ["fixed0", "fixed1", "fixed2", "fixed4", "fixed8", "iid_uniform_0_8", "correlated_0_8"]
ARMS = list(range(1, 8))


def fn(x, nd=6, sign=False):
    if x is None:
        return "NA"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, int):
        return str(x)
    if not isinstance(x, (int, float)):
        return str(x)
    return (f"{{:+.{nd}f}}" if sign else f"{{:.{nd}f}}").format(x)


def main():
    res = json.load(open(RES, encoding="utf-8"))
    ver = json.load(open(VER, encoding="utf-8")) if os.path.isfile(VER) else None
    acc = json.load(open(os.path.join(ROOT, "CMJ_PBASY_RESOURCE_ACCOUNTING.json"), encoding="utf-8")) if os.path.isfile(os.path.join(ROOT, "CMJ_PBASY_RESOURCE_ACCOUNTING.json")) else None
    a0 = res["PB_ASY0"]; a1 = res["PB_ASY1"]
    L = []
    L.append("# ACM MM 2027 Paper B — PB-ASY0–PB-ASY1 Replay-Free Asynchronous Multimodal Perception Consolidated Final Report")
    L.append("")
    L.append("**Status:** PB-ASY0 mathematical/synthetic verification `" + str(a0.get("status")) + "`; PB-ASY1 WEAR development feasibility and independent verification `" + str(ver.get("status") if ver else "PENDING") + "`; descriptive only, no literature review, methodology redesign, research decision, architecture search or subsequent experiments.")
    L.append("")
    L.append(f"**Repository/branch/base:** `https://github.com/0oJimmyo0/EEG_FMRI`, branch `codex/acmmm-robust-fusion`, base HEAD `746c447d09f8c399f467fab255603631665c5117`.")
    L.append("")
    L.append(f"**Frozen machine-readable protocol:** `acmmm/paper_b/pbasy/CMJ_PBASY_PROTOCOL_FROZEN.json` SHA-256 `{res['protocol_sha256']}` (`FROZEN_BEFORE_SCORING`, frozen commit `0374cdf`).")
    L.append("")
    L.append("**Scope and limits:** WEAR development `sbj_1..17` standardized caches and original rotations; train on original backbone-training groups, policy-fit groups reserved untouched, evaluate only on G_k; seeds [42,1027,3407,67,666]. Synthetic delivery delays are explicitly distinguished from measured A6000 execution overhead. No physical sensing, energy-saving, strict end-to-end real-time/causality, confirmatory-significance or publication-success claim; shared-training dependence across rotations acknowledged. I3D internal receptive field, optical-flow support and upstream normalization fit remain `UNVERIFIED`; nominal window-end availability used. No test/`sbj_0` access, external data, raw video or dataset/checkpoint downloads.")
    L.append("")
    L.append("## PB-ASY0 — Mathematical and synthetic verification")
    L.append("")
    s = a0["chronological_equivalence_summary"]
    L.append(f"- Chronological state/logit equivalence every deadline for lengths 16/128/1024/8192, 3 replicates each: float64 max abs `{s['max_float64_abs_error']:.3e}` (violations `{s['float64_violations']}`), float32 max abs `{s['max_float32_abs_error']:.3e}` (violations `{s['float32_violations']}`).")
    L.append(f"- Edge cases (arrival-order invariance, simultaneous arrivals, zero delay, permanent missingness, duplicate rejection, sequence reset): passed `{a0['edge_cases']['passed']}`; gradient parity 3 short sequences max abs `{a0['gradient_parity']['max_abs']:.3e}`, violations `{a0['gradient_parity']['violations']}`; corruption invariance future inertial/pending visual/missing visual = `{a0['corruption_invariance']['future_inertial_max_abs']}` / `{a0['corruption_invariance']['future_pending_visual_max_abs']}` / `{a0['corruption_invariance']['missing_visual_max_abs']}`.")
    L.append("- Correction runtime/memory vs chronological replay (synthetic T=512 CPU single thread): " + "; ".join(f"d={x['delay']}: speedup `{x['runtime_speedup_replay_over_online']:.2f}x`, mem ratio `{x['memory_ratio_replay_over_online']:.2f}`" for x in a0["runtime_memory"]) + ".")
    v0 = a0.get("independent_verification", {})
    # load ASY0 independent receipt separately
    p0v = os.path.join(ROOT, "pbasy0", "CMJ_PBASY0_INDEPENDENT_VERIFICATION_RECEIPT.json")
    if os.path.isfile(p0v):
        iv = json.load(open(p0v, encoding="utf-8"))
        L.append(f"- Independent PB-ASY0 verifier without production recurrence imports: `{iv['status']}`, float64 max abs `{iv['independent_float64_max_abs']:.3e}` / float32 max abs `{iv['independent_float32_max_abs']:.3e}`, violations `{iv['independent_float64_violations']}`/`{iv['independent_float32_violations']}`.")
    L.append("")
    L.append("## PB-ASY1 — WEAR feasibility")
    L.append("")
    L.append("Methods: 1 inertial-only GRU; 2 synchronous multimodal privileged reference; 3 arrival-time GRU; 4 delay-conditioned GRU; 5 timestamp-correctable transport model (primary correctable); 6 same trained method-5 model without transport; 7 exact chronological replay of method 5 (verification reference). All hidden/projection dims 128; matched hidden dims; exact parameter counts recorded in private checkpoints and public results.")
    L.append("")
    L.append("### Primary metric: participant-mean 19-class Macro-F1 (all arms × all delay regimes)")
    L.append("")
    L.append("| Regime | Arm | Method | Macro-F1 | Δ vs method 5 | 95% CI | pos/17 | CE | Accuracy | Transition F1 |")
    L.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for reg in REGIMES:
        R = a1["regime_results"][reg]
        for arm in ARMS:
            S = R["arms"][str(arm)]["metrics"]
            mf = S.get("macro_f1_19")
            if mf is None:
                continue
            pdoc = R["pairwise_contrasts"].get(f"{arm}_vs_5") if arm < 5 else (R["pairwise_contrasts"].get(f"5_vs_{arm}") if arm > 5 else None)
            if arm == 5:
                diff, lo, hi, pos = 0.0, 0.0, 0.0, 0
            elif pdoc and "macro_f1_19" in pdoc:
                pr = pdoc["macro_f1_19"]
                sgn = 1.0 if arm < 5 else -1.0
                diff = sgn * pr["mean_difference"]
                lo = sgn * pr["ci95_low"] if pr.get("ci95_low") is not None else None
                hi = sgn * pr["ci95_high"] if pr.get("ci95_high") is not None else None
                pos = pr["positive_count"] if sgn > 0 else pr["negative_count"]
            else:
                diff = lo = hi = None; pos = None
            ce = S.get("ce", {}).get("mean"); accuracy = S.get("accuracy", {}).get("mean")
            tf = (S.get("transition_f1") or {}).get("mean")
            L.append(f"| {reg} | {arm} | {R['arms'][str(arm)]['method_name']} | {fn(mf['mean'])} | {fn(diff, 6, True)} | [{fn(lo, 6)}, {fn(hi, 6)}] | {pos} | {fn(ce)} | {fn(accuracy)} | {fn(tf)} |")
    L.append("")
    L.append("### Secondary metrics at primary delay fixed4 (all arms)")
    L.append("")
    L.append("| Arm | Method | Latency mean ms | P50 | P95 | P99 | Throughput upd/s | Peak CUDA bytes | Param bytes | Cached feature bytes/update | Replay speedup vs method5 |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    R4 = a1["regime_results"]["fixed4"]
    for arm in ARMS:
        S = R4["arms"][str(arm)]["metrics"]
        def g(k):
            v = S.get(k, {}).get("mean") if S.get(k) else None
            return fn(v, 4) if k.startswith("latency") else fn(v, 2) if "throughput" in k or "speedup" in k else fn(v, 0)
        L.append("| " + " | ".join([str(arm), R4["arms"][str(arm)]["method_name"],
                                     g("latency_mean_ms"), g("latency_p50_ms"), g("latency_p95_ms"), g("latency_p99_ms"),
                                     g("throughput_updates_per_sec"), g("peak_cuda_allocated_bytes"),
                                     g("parameter_bytes"), g("host_feature_bytes_per_update"),
                                     g("replay_speedup_over_method5")]) + " |")
    L.append("")
    L.append("- Benchmark methodology: matched A6000 batch-one streaming with cached-feature host I/O, synchronization, 64 warm-up + 1024 timed updates on representative evaluation participant per rotation/seed/regime; literal exact chronological replay benchmarked on 64 deadlines (rows 64–127) vs online method 5. All arms/regimes full summaries, pairwise contrasts all unordered arm pairs and anonymous sorted paired deltas are in `PB_ASY0_PB_ASY1_RESULTS.json`, `pbasy1/CMJ_PBASY1_RESULTS.json` and `CMJ_PBASY1_COMPARISON_TABLE.csv`.")
    L.append("")
    L.append("### Key descriptive observations (no research decision)")
    # compute a few highlights
    def arm_mean(reg, arm, mk):
        return (a1["regime_results"][reg]["arms"][str(arm)]["metrics"].get(mk) or {}).get("mean")
    regR = "fixed4"
    m2 = arm_mean(regR, 2, "macro_f1_19"); m5 = arm_mean(regR, 5, "macro_f1_19"); m3 = arm_mean(regR, 3, "macro_f1_19"); m4 = arm_mean(regR, 4, "macro_f1_19"); m1 = arm_mean(regR, 1, "macro_f1_19")
    L.append(f"- At fixed4: Macro-F1 method1 `{fn(m1)}`, method2 privileged `{fn(m2)}`, method3 `{fn(m3)}`, method4 `{fn(m4)}`, method5 correctable `{fn(m5)}`, method6 `{fn(arm_mean(regR,6,'macro_f1_19'))}`, method7 replay `{fn(arm_mean(regR,7,'macro_f1_19'))}`.")
    sp = R4.get("replay_speedup", {})
    L.append(f"- Method5 replay-speedup summary: `{json.dumps(sp.get('method5_replay_speedup_over_literal_replay'), sort_keys=True)}`.")
    L.append(f"- Exact all-arm/all-regime paired differences/positive counts and negative/positive findings are reported without selection; synthetic delays and measured execution overhead are distinguished. Classification/CE results are descriptive only; no confirmatory significance claim.")
    L.append("")
    L.append("## Independent verification")
    L.append("")
    if ver:
        L.append(f"- **Status:** `{ver['status']}`; checks passed **{ver['checks_passed']}/{ver['checks_total']}**; failure_count **{ver['failure_count']}**; no production recurrence/model/metric imports in checker.")
        L.append(f"- Coverage: `{ver.get('coverage')}`")
        L.append(f"- Max errors: `{json.dumps(ver.get('max_errors'), sort_keys=True)}`")
        if ver.get("failures"):
            L.append(f"- Failures: `{ver.get('failures')}`")
        pre = os.path.join(ROOT, "pbasy1", "CMJ_PBASY1_PRECHECK_RECEIPT.json")
        if os.path.isfile(pre):
            pr = json.load(open(pre, encoding="utf-8"))
            L.append(f"- Training differentiable precheck: `{pr['status']}` ({pr['tests_passed']} tests; arrival grads `{pr['arrival_gradient_max_abs']}`, correctable gradient max abs `{pr['correctable_gradient_max_abs']}`, chunk truncation checked `{pr['chunk_boundary_truncation_checked']}`).")
    else:
        L.append("- Pending.")
    L.append("")
    L.append("## Resource accounting and deliverables")
    L.append("")
    if acc:
        L.append(f"- **GPU:** `{acc['gpu_hours_a6000']['total']}` A6000 h / `{acc['gpu_hours_a6000']['cap']}`; max concurrent A6000 `{acc['gpu_hours_a6000']['max_concurrent_campaign']}` / `{acc['gpu_hours_a6000']['max_concurrent_cap']}`.")
        L.append(f"- **CPU:** `{acc['cpu_core_hours']['total']}` core-h / `{acc['cpu_core_hours']['cap']}`; **private storage:** `{acc['new_private_storage_bytes']}` B / `{acc['new_private_storage_cap']}`; **downloads:** `{acc['downloads_bytes']}` B; **public additions:** `{acc.get('public_additions_bytes_estimate')}` B / `{acc['public_additions_cap']}`; **reference source:** `{acc.get('reference_source_bytes_transient', 0)}` B / `{acc.get('reference_source_bytes_cap', 50000000)}` B.")
        L.append(f"- All attempts including failed/retried/final recorded in `acmmm/paper_b/pbasy/CMJ_PBASY_RESOURCE_LEDGER.json`, `CMJ_PBASY_JOB_MANIFEST.json`, `CMJ_PBASY_CHECKLIST.json`, `CMJ_PBASY_EXECUTION_STATE.json`, `CMJ_PBASY_PROGRESS_RECORD.md`.")
    L.append("- Official reference correspondence: `acmmm/paper_b/pbasy/CMJ_PBASY_SOURCE_CORRESPONDENCE.md` (S5 `3c18fdb6...`, Mamba `e9594ce1...`, MiniROAD `8307131c...`, WEAR `65cb6c4f...`; deliberate differences documented).")
    L.append("- Public deliverables: `PB_ASY0_PB_ASY1_RESULTS.json`, `PB_ASY0_PB_ASY1_CONSOLIDATED_FINAL_REPORT.md`, `CMJ_PBASY1_COMPARISON_TABLE.csv`, `CMJ_PBASY_FINAL_VERIFICATION_RECEIPT.json`, `CMJ_PBASY_RESOURCE_ACCOUNTING.json`; stage reports/results/receipts under `pbasy0/` and `pbasy1/`; governance under `pbasy/`.")
    L.append("- **STOP after PB-ASY1**; no ASY2, external acquisition, architecture search, hyperparameter tuning, test access, literature review, methodology redesign or subsequent experiments.")
    L.append("")
    open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("WROTE", OUT, os.path.getsize(OUT))


if __name__ == "__main__":
    main()
