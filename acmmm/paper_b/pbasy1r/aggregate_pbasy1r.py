#!/usr/bin/env python3
"""PB-ASY1R aggregation: recovered M2-M5 + new R1-R6 participant metrics,
paired bootstrap contrasts, benchmark summaries and public results/CSV.

Descriptive only; no research decisions or confirmatory claims.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PB = os.path.abspath(os.path.join(HERE, ".."))
for rel in ("pbasy", "pbasy1"):
    p = os.path.abspath(os.path.join(PB, rel))
    if p not in sys.path:
        sys.path.insert(0, p)

from pbasy_common import (  # noqa: E402
    bootstrap_ci, bootstrap_indices, pnum, rotation_splits, save_json_atomic,
)
from pbasy1r_common import (  # noqa: E402
    ARM_REGIMES, ARMS_ALL, NEW_ARMS, OLD_PRIVATE_ROOT, PRIVATE_ROOT,
    PROTOCOL_SHA256, REGIMES, SEEDS, TRAIN_DELAY, verify_protocol,
)

PUBLIC_ROOT = PB
OLD_ARM_MAP = {"M2": "2", "M3": "3", "M4": "4", "M5": "5"}
ARM_NAMES = {
    "M2": "synchronous_multimodal_gru_privileged",
    "M3": "arrival_time_gru",
    "M4": "delay_conditioned_gru",
    "M5": "timestamp_correctable",
    "R1": "R1_M5_recurrence_ln_mlp_readout",
    "R2": "R2_M5_recurrence_interaction_readout",
    "R3": "R3_M4_delay_gru_ln_mlp_readout",
    "R4": "R4_M5_original_zero_delay_trained",
    "R5": "R5_R2_architecture_zero_delay_trained",
    "R6": "R6_M4_architecture_zero_delay_trained",
}
ALL_PARTS = sorted([f"sbj_{i}" for i in range(1, 18)], key=pnum)
PERF_METRICS = ["macro_f1_19", "ce", "accuracy", "transition_f1",
                "transition_accuracy", "transition_ce", "foreground_macro_f1_18"]
BENCH_MAP = {
    "latency_mean_ms": "mean_ms",
    "latency_p50_ms": "p50_ms",
    "latency_p95_ms": "p95_ms",
    "latency_p99_ms": "p99_ms",
    "throughput_updates_per_sec": "throughput_updates_per_sec",
    "peak_cuda_allocated_bytes": "peak_cuda_allocated_bytes",
    "parameter_bytes": "parameter_bytes",
    "cache_overhead_bytes_analytic": "cache_overhead_bytes_analytic",
    "cache_overhead_bytes_measured": "cache_overhead_bytes_measured",
    "host_feature_bytes_per_update": "host_feature_bytes_per_update",
    "correction_cost_mean_ms": "correction_cost_mean_ms",
    "correction_cost_p50_ms": "correction_cost_p50_ms",
    "replayed_rows_mean": "replayed_rows_timed_mean",
    "replayed_rows_max": "replayed_rows_timed_max",
    "bounded_vs_online_latency_ratio": "bounded_vs_online_latency_ratio",
}
BENCH_ARMS = ["M4", "R3", "M5", "R2", "bounded_M5", "bounded_R2"]
BENCH_TO_MAIN = {"M4": "M4", "R3": "R3", "M5": "M5", "R2": "R2"}
MAIN_TO_BENCH = {v: k for k, v in BENCH_TO_MAIN.items()}
METRICS_ORDER = PERF_METRICS + list(BENCH_MAP.keys())
BENCH_RUN_FIELDS = [
    "mean_ms", "p50_ms", "p95_ms", "p99_ms", "throughput_updates_per_sec",
    "peak_cuda_allocated_bytes", "parameter_bytes",
    "cache_overhead_bytes_analytic", "cache_overhead_bytes_measured",
    "host_feature_bytes_per_update", "host_feature_bytes_read",
    "visual_rows_read_timed", "arrival_event_count_timed",
    "correction_cost_mean_ms", "correction_cost_p50_ms",
    "correction_cost_paired_mean_ms", "correction_cost_paired_p50_ms",
    "noarrival_mean_ms", "noarrival_p50_ms", "noarrival_p95_ms", "noarrival_p99_ms",
    "bounded_vs_online_latency_ratio", "bounded_vs_online_throughput_ratio",
    "replayed_rows_timed_total", "replayed_rows_timed_mean",
    "replayed_rows_timed_min", "replayed_rows_timed_max",
    "stream_vs_vectorized_first256_max_abs",
    "stream_vs_vectorized_first256_violations",
    "bounded_vs_online_stream_first256_max_abs",
    "bounded_vs_online_stream_first256_violations",
    "max_pending_cache_entries_observed",
]


def finite(x):
    if x is None:
        return None
    try:
        v = float(x)
    except Exception:
        return None
    return v if math.isfinite(v) else None


def summarize(vals, idx):
    arr = [finite(v) for v in vals]
    defined = [i for i, v in enumerate(arr) if v is not None]
    if not defined:
        return None
    v = np.asarray([arr[i] for i in defined], dtype=np.float64)
    out = {"n_participants": int(len(defined)), "mean": float(np.mean(v)),
           "median": float(np.median(v)), "min": float(np.min(v)), "max": float(np.max(v))}
    if len(defined) == len(vals):
        lo, hi = bootstrap_ci(v, idx)
        out["ci95_low"] = lo; out["ci95_high"] = hi
    else:
        out["ci95_low"] = None; out["ci95_high"] = None
    return out


def paired(vals_a, vals_b, idx):
    diffs = []
    for a, b in zip(vals_a, vals_b):
        if a is not None and b is not None:
            diffs.append(float(a) - float(b))
        else:
            diffs.append(None)
    n = sum(1 for x in diffs if x is not None)
    if n == 0:
        return None
    dv = np.asarray([x for x in diffs if x is not None], dtype=np.float64)
    pos = int(np.count_nonzero(dv > 0)); neg = int(np.count_nonzero(dv < 0)); zero = int(np.count_nonzero(dv == 0))
    out = {"n_pairs": int(n), "mean_difference": float(np.mean(dv)),
           "median_difference": float(np.median(dv)),
           "positive_count": pos, "negative_count": neg, "zero_count": zero,
           "positive_fraction": float(pos / n), "negative_fraction": float(neg / n),
           "zero_fraction": float(zero / n),
           "anonymous_sorted_paired_deltas": [float(x) for x in np.sort(dv)]}
    if n == len(vals_a):
        lo, hi = bootstrap_ci(dv, idx)
        out["ci95_low"] = lo; out["ci95_high"] = hi
    else:
        out["ci95_low"] = None; out["ci95_high"] = None
    return out


def sign_adjust(stats, sign):
    if stats is None:
        return None
    out = dict(stats)
    for k in ("mean_difference", "median_difference"):
        out[k] = float(sign * stats[k])
    for k in ("ci95_low", "ci95_high"):
        out[k] = (float(sign * stats[k]) if stats.get(k) is not None else None)
    if sign < 0:
        out["positive_count"], out["negative_count"] = stats["negative_count"], stats["positive_count"]
        out["positive_fraction"], out["negative_fraction"] = stats["negative_fraction"], stats["positive_fraction"]
        out["anonymous_sorted_paired_deltas"] = [float(-x) for x in reversed(stats["anonymous_sorted_paired_deltas"])]
    out["paired_key"] = stats.get("paired_key")
    return out


def run_summary(vals):
    v = [finite(x) for x in vals if x is not None]
    if not v:
        return None
    a = np.asarray(v, dtype=np.float64)
    return {"n_runs": int(a.size), "mean": float(np.mean(a)), "median": float(np.median(a)),
            "min": float(np.min(a)), "max": float(np.max(a))}


def run_paired(vals_a, vals_b):
    pairs = [(float(a), float(b)) for a, b in zip(vals_a, vals_b) if a is not None and b is not None]
    if not pairs:
        return None
    d = np.asarray([a - b for a, b in pairs], dtype=np.float64)
    return {"n_pairs": int(d.size), "mean_difference": float(np.mean(d)),
            "median_difference": float(np.median(d)),
            "positive_count": int(np.count_nonzero(d > 0)),
            "negative_count": int(np.count_nonzero(d < 0)),
            "zero_count": int(np.count_nonzero(d == 0)),
            "anonymous_sorted_paired_deltas": [float(x) for x in np.sort(d)]}


def main():
    verify_protocol()
    t0 = time.time()
    idx = bootstrap_indices(17, 10000, 42)
    # ---- Load recovered historical M2-M5 metrics
    rec_path = os.path.join(PRIVATE_ROOT, "recovery", "historical_M2_M5_metrics.json")
    if not os.path.isfile(rec_path):
        raise FileNotFoundError(rec_path)
    recovered = json.load(open(rec_path, encoding="utf-8"))
    # ---- Load new eval docs
    eval_docs = {}
    for r in range(4):
        for s in SEEDS:
            for reg in REGIMES:
                p = os.path.join(PRIVATE_ROOT, "eval", f"rotation{r}", f"seed{s}", f"regime_{reg}.json")
                if not os.path.isfile(p):
                    raise FileNotFoundError(p)
                eval_docs[(r, s, reg)] = json.load(open(p, encoding="utf-8"))
    bench_docs = {}
    for r in range(4):
        for s in SEEDS:
            p = os.path.join(PRIVATE_ROOT, "benchmark", f"rotation{r}", f"seed{s}", "benchmark.json")
            if not os.path.isfile(p):
                raise FileNotFoundError(p)
            bench_docs[(r, s)] = json.load(open(p, encoding="utf-8"))
    # ---- Arm metadata / training costs
    arm_meta = {}
    training_costs = {}
    for arm in ("M2", "M3", "M4", "M5"):
        tc = recovered["training_costs"][OLD_ARM_MAP[arm]]
        pc = int(tc["parameter_count"])
        arm_meta[arm] = {"arm": arm, "method_name": ARM_NAMES[arm], "parameter_count": pc,
                         "parameter_bytes": pc * 4, "training_delay_regime": "old_ASY1_recovered",
                         "eligible_regimes": list(ARM_REGIMES[arm])}
        training_costs[arm] = dict(tc)
    for arm in NEW_ARMS:
        elapsed = []; updates = []; pcs = []
        for r in range(4):
            for s in SEEDS:
                mp = os.path.join(PRIVATE_ROOT, "checkpoints", f"{arm}_rotation{r}_seed{s}_meta.json")
                if not os.path.isfile(mp):
                    raise FileNotFoundError(mp)
                m = json.load(open(mp, encoding="utf-8"))
                elapsed.append(float(m["elapsed_seconds"])); updates.append(int(m["updates"]))
                pcs.append(int(m["parameter_count"]))
        if len(set(pcs)) != 1:
            raise RuntimeError(f"checkpoint parameter-count inconsistency for {arm}")
        pc = pcs[0]
        arm_meta[arm] = {"arm": arm, "method_name": ARM_NAMES[arm], "parameter_count": pc,
                         "parameter_bytes": pc * 4,
                         "training_delay_regime": TRAIN_DELAY[arm],
                         "eligible_regimes": list(ARM_REGIMES[arm])}
        training_costs[arm] = {
            "parameter_count": pc, "n_runs": len(elapsed),
            "elapsed_seconds_mean": float(np.mean(elapsed)),
            "elapsed_seconds_min": float(np.min(elapsed)),
            "elapsed_seconds_max": float(np.max(elapsed)),
            "elapsed_seconds_total": float(np.sum(elapsed)),
            "updates_per_run_mean": float(np.mean(updates)),
            "updates_per_run_min": int(np.min(updates)),
            "updates_per_run_max": int(np.max(updates)),
            "updates_total": int(np.sum(updates)),
        }
    # ---- Per-regime aggregation
    by_regime = {}
    updated_primary = {}
    requested_map = {
        "R2-M4": ("R2", "M4"), "R2-R3": ("R2", "R3"), "R2-M5": ("R2", "M5"),
        "R2-R1": ("R2", "R1"), "R1-M5": ("R1", "M5"), "R5-R6": ("R5", "R6"),
        "R4-R6": ("R4", "R6"), "M5-R4": ("M5", "R4"), "R2-R5": ("R2", "R5"),
        "M4-R6": ("M4", "R6"),
    }
    requested_all = {k: {} for k in requested_map}
    for reg in REGIMES:
        arms_reg = [a for a in ARMS_ALL if reg in ARM_REGIMES[a]]
        raw = {a: {p: {m: [] for m in METRICS_ORDER} for p in ALL_PARTS} for a in ARMS_ALL}
        for r in range(4):
            rot = rotation_splits(r)
            eval_ids = sorted(rot["evaluation"], key=pnum)
            for s in SEEDS:
                for p in eval_ids:
                    # recovered M2-M5 per-participant metrics
                    rec_p = recovered["metrics"][str(r)][str(s)][reg][p]
                    for arm in ("M2", "M3", "M4", "M5"):
                        md = rec_p[OLD_ARM_MAP[arm]]
                        for mk in PERF_METRICS:
                            raw[arm][p][mk].append(finite(md.get(mk)))
                    # new eval metrics
                    doc = eval_docs[(r, s, reg)]
                    pdata = doc["per_participant"][p]
                    for arm in ("R1", "R2", "R3", "R4", "R5", "R6"):
                        if arm not in pdata:
                            continue
                        md = pdata[arm]
                        for mk in PERF_METRICS:
                            raw[arm][p][mk].append(finite(md.get(mk)))
                # benchmark metrics assigned to eval participants (old ASY1 aggregation convention)
                bdoc = bench_docs[(r, s)]
                for arm in ("M4", "R3", "M5", "R2"):
                    barm = MAIN_TO_BENCH[arm]
                    bm = bdoc["arms"][reg].get(barm)
                    if bm is None:
                        raise RuntimeError(f"missing benchmark {barm} {reg} r{r} s{s}")
                    for mk, bk in BENCH_MAP.items():
                        val = finite(bm.get(bk))
                        for p in eval_ids:
                            raw[arm][p][mk].append(val)
        pvals = {arm: {} for arm in arms_reg}
        for arm in arms_reg:
            for p in ALL_PARTS:
                pvals[arm][p] = {}
                for mk in METRICS_ORDER:
                    vs = [v for v in raw[arm][p][mk] if v is not None]
                    pvals[arm][p][mk] = float(np.mean(vs)) if vs else None
        arm_summaries = {}
        for arm in arms_reg:
            metrics_out = {}
            for mk in METRICS_ORDER:
                vals = [pvals[arm][p][mk] for p in ALL_PARTS]
                sm = summarize(vals, idx)
                if sm is not None:
                    metrics_out[mk] = sm
            arm_summaries[arm] = {"arm": arm, "method_name": ARM_NAMES[arm],
                                  "parameter_count": arm_meta[arm]["parameter_count"],
                                  "metrics": metrics_out}
        pairwise = {}
        for i, a in enumerate(arms_reg):
            for b in arms_reg[i + 1:]:
                pair = {}
                for mk in METRICS_ORDER:
                    va = [pvals[a][p][mk] for p in ALL_PARTS]
                    vb = [pvals[b][p][mk] for p in ALL_PARTS]
                    pr = paired(va, vb, idx)
                    if pr is not None:
                        pr["paired_key"] = f"{a}_vs_{b}"
                        pair[mk] = pr
                if pair:
                    pairwise[f"{a}_vs_{b}"] = pair
        # requested contrast dicts with A-B sign
        req_out = {}
        for req_name, (A, B) in requested_map.items():
            if A not in arms_reg or B not in arms_reg:
                continue
            if f"{A}_vs_{B}" in pairwise:
                stats = {mk: sign_adjust(v, 1.0) for mk, v in pairwise[f"{A}_vs_{B}"].items()}
            elif f"{B}_vs_{A}" in pairwise:
                stats = {mk: sign_adjust(v, -1.0) for mk, v in pairwise[f"{B}_vs_{A}"].items()}
            else:
                stats = {}
            if stats:
                req_out[req_name] = stats
                requested_all[req_name][reg] = stats
        # benchmark run-level aggregation across 20 rotation/seed runs
        bench_runs = {barm: {mk: [] for mk in BENCH_RUN_FIELDS} for barm in BENCH_ARMS}
        replay_dist_total = {barm: {} for barm in ("bounded_M5", "bounded_R2")}
        for r in range(4):
            for s in SEEDS:
                bdoc = bench_docs[(r, s)]
                for barm in BENCH_ARMS:
                    bm = bdoc["arms"][reg][barm]
                    for mk in BENCH_RUN_FIELDS:
                        bench_runs[barm][mk].append(finite(bm.get(mk)))
                    if barm in replay_dist_total:
                        dist = bm.get("replayed_rows_timed_distribution", {})
                        for k, cnt in dist.items():
                            replay_dist_total[barm][str(k)] = int(replay_dist_total[barm].get(str(k), 0) + int(cnt))
        bench_runs_summary = {}
        for barm in BENCH_ARMS:
            ms = {}
            for mk in BENCH_RUN_FIELDS:
                sm = run_summary(bench_runs[barm][mk])
                if sm is not None:
                    ms[mk] = sm
            if barm in replay_dist_total:
                ms["replayed_rows_timed_distribution_total"] = replay_dist_total[barm]
            bench_runs_summary[barm] = ms
        bench_paired = {}
        for barm, base in (("bounded_M5", "M5"), ("bounded_R2", "R2")):
            pr = {}
            for mk in ("mean_ms", "throughput_updates_per_sec", "peak_cuda_allocated_bytes",
                       "cache_overhead_bytes_analytic", "cache_overhead_bytes_measured",
                       "host_feature_bytes_per_update"):
                if barm == "bounded_M5":
                    va = bench_runs[barm][mk]; vb = bench_runs[base][mk]
                else:
                    va = bench_runs[barm][mk]; vb = bench_runs[base][mk]
                rp = run_paired(va, vb)
                if rp is not None:
                    pr[mk] = rp
            bench_paired[f"{barm}_vs_{base}"] = pr
        optimized_replay = {}
        for base in ("M5", "R2"):
            barm = f"bounded_{base}"
            def g(b, mk):
                return bench_runs_summary[b].get(mk, {}).get("mean")
            optimized_replay[base] = {
                "online_mean_ms": run_summary(bench_runs[base]["mean_ms"]),
                "bounded_mean_ms": run_summary(bench_runs[barm]["mean_ms"]),
                "online_p50_ms": run_summary(bench_runs[base]["p50_ms"]),
                "bounded_p50_ms": run_summary(bench_runs[barm]["p50_ms"]),
                "online_p95_ms": run_summary(bench_runs[base]["p95_ms"]),
                "bounded_p95_ms": run_summary(bench_runs[barm]["p95_ms"]),
                "online_p99_ms": run_summary(bench_runs[base]["p99_ms"]),
                "bounded_p99_ms": run_summary(bench_runs[barm]["p99_ms"]),
                "latency_ratio_bounded_over_online": run_summary(bench_runs[barm]["bounded_vs_online_latency_ratio"]),
                "throughput_ratio_bounded_over_online": run_summary(bench_runs[barm]["bounded_vs_online_throughput_ratio"]),
                "replayed_rows_timed_mean": run_summary(bench_runs[barm]["replayed_rows_timed_mean"]),
                "replayed_rows_timed_max": run_summary(bench_runs[barm]["replayed_rows_timed_max"]),
                "replayed_rows_timed_distribution_total": replay_dist_total[barm],
                "max_pending_cache_entries_observed": run_summary(bench_runs[barm]["max_pending_cache_entries_observed"]),
                "cache_overhead_bytes_analytic": run_summary(bench_runs[barm]["cache_overhead_bytes_analytic"]),
                "cache_overhead_bytes_measured": run_summary(bench_runs[barm]["cache_overhead_bytes_measured"]),
                "online_correction_cost_mean_ms": run_summary(bench_runs[base]["correction_cost_mean_ms"]),
                "online_correction_cost_p50_ms": run_summary(bench_runs[base]["correction_cost_p50_ms"]),
                "no_full_prefix_only_speed_claim": True,
            }
        by_regime[reg] = {
            "schema": "cmj-pbasy1r-regime-results-v1",
            "regime": reg,
            "applicable_arms": arms_reg,
            "arms": arm_summaries,
            "pairwise_contrasts": pairwise,
            "requested_contrasts": req_out,
            "benchmark_runs_summary": bench_runs_summary,
            "benchmark_run_pairwise": bench_paired,
            "optimized_replay": optimized_replay,
            "participants_total": 17,
            "seeds_averaged_within_participant": SEEDS,
            "aggregation_note": ("Participant metrics average the 5 seeds within participant first; paired contrasts "
                                 "all unordered arm pairs with 10,000-draw PCG64 SeedSequence([42]) participant "
                                 "bootstrap; anonymous sorted deltas only; descriptive only, no confirmatory "
                                 "significance claim. Benchmark run summaries aggregate 20 rotation/seed runs; "
                                 "bounded replay reports suffix rows and online-vs-bounded ratios only."),
        }
    primary_contrasts = {
        "fixed4": {
            "primary_arms": {
                "R2-M4": by_regime["fixed4"]["requested_contrasts"].get("R2-M4"),
                "R2-R3": by_regime["fixed4"]["requested_contrasts"].get("R2-R3"),
            }
        }
    }
    secondary_contrasts = {}
    for k in ("R2-M5", "R2-R1", "R1-M5", "R5-R6", "R4-R6",
              "M5-R4", "R2-R5", "M4-R6"):
        secondary_contrasts[k] = requested_all[k]
    secondary_contrasts["R2-R3_all_regimes"] = requested_all["R2-R3"]
    secondary_contrasts["R2-M4_all_regimes"] = requested_all["R2-M4"]
    # historical parity receipt
    hp = json.load(open(os.path.join(HERE, "CMJ_PBASY1R_HISTORICAL_PARITY_RECEIPT.json"), encoding="utf-8"))
    public = {
        "schema": "cmj-pbasy1r-results-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": PROTOCOL_SHA256,
        "base_head": "1fb117fe773365cd1df9ad3007837528ac4c85db",
        "campaign": "ACM MM 2027 Paper B PB-ASY1R Correctability versus Predictive Capacity",
        "primary_metric": "participant-mean 19-class Macro-F1",
        "primary_regime": "fixed4",
        "regimes": REGIMES,
        "arms_all": ARMS_ALL,
        "applicable_arms_by_regime": {reg: [a for a in ARMS_ALL if reg in ARM_REGIMES[a]] for reg in REGIMES},
        "arm_metadata": arm_meta,
        "training_costs": training_costs,
        "historical_parity": {
            "status": hp.get("status"),
            "receipt_path": "acmmm/paper_b/pbasy1r/CMJ_PBASY1R_HISTORICAL_PARITY_RECEIPT.json",
            "checks": hp.get("checks"),
        },
        "regime_results": by_regime,
        "primary_contrasts": primary_contrasts,
        "secondary_contrasts": secondary_contrasts,
        "optimized_replay_by_regime": {reg: by_regime[reg]["optimized_replay"] for reg in REGIMES},
        "privacy": ("Public aggregate only + anonymous sorted paired deltas; no participant IDs, "
                    "private tensors/logits/weights/checkpoints/credentials. Synthetic delivery delays "
                    "distinguished from measured execution overhead; descriptive only, no confirmatory "
                    "significance claim, no physical sensing/energy-saving claim, no subsequent experiments."),
        "provenance_notes": {
            "provisional": ["i3d_internal_receptive_field_verified=false",
                            "optical_flow_support_verified=false",
                            "upstream_normalization_fit_verified=false"],
            "nominal_window_end_availability_used": True,
            "shared_training_dependence_across_rotations_acknowledged": True,
            "no_stronger_claims": True,
        },
    }
    out_results = os.path.join(PUBLIC_ROOT, "PB_ASY1R_RESULTS.json")
    save_json_atomic(out_results, public)
    # ---- Comparison CSV (summary rows + contrast vs M4 for main arms; bounded rows vs base)
    csv_path = os.path.join(PUBLIC_ROOT, "CMJ_PBASY1R_COMPARISON_TABLE.csv")
    cols = ["regime", "arm", "arm_name", "metric", "mean", "median", "min", "max",
            "ci95_low", "ci95_high", "n_participants", "contrast_arm", "contrast_mean_difference",
            "contrast_median_difference", "contrast_ci95_low", "contrast_ci95_high",
            "contrast_positive_count", "contrast_negative_count", "contrast_zero_count",
            "contrast_n_pairs"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for reg in REGIMES:
            R = by_regime[reg]
            for arm in R["applicable_arms"]:
                S = R["arms"][arm]["metrics"]
                for mk in METRICS_ORDER:
                    if mk not in S:
                        continue
                    st = S[mk]
                    if arm == "M4":
                        pr = {"mean_difference": 0.0, "median_difference": 0.0, "ci95_low": 0.0,
                              "ci95_high": 0.0, "positive_count": 0, "negative_count": 0,
                              "zero_count": 17, "n_pairs": 17}
                    else:
                        if f"{arm}_vs_M4" in R["pairwise_contrasts"]:
                            rawpr = R["pairwise_contrasts"][f"{arm}_vs_M4"].get(mk)
                            pr = sign_adjust(rawpr, 1.0) if rawpr is not None else {}
                        elif f"M4_vs_{arm}" in R["pairwise_contrasts"]:
                            rawpr = R["pairwise_contrasts"][f"M4_vs_{arm}"].get(mk)
                            pr = sign_adjust(rawpr, -1.0) if rawpr is not None else {}
                        else:
                            pr = {}
                    w.writerow({
                        "regime": reg, "arm": arm, "arm_name": ARM_NAMES[arm], "metric": mk,
                        "mean": st.get("mean"), "median": st.get("median"),
                        "min": st.get("min"), "max": st.get("max"),
                        "ci95_low": st.get("ci95_low"), "ci95_high": st.get("ci95_high"),
                        "n_participants": st.get("n_participants"),
                        "contrast_arm": "M4",
                        "contrast_mean_difference": pr.get("mean_difference"),
                        "contrast_median_difference": pr.get("median_difference"),
                        "contrast_ci95_low": pr.get("ci95_low"),
                        "contrast_ci95_high": pr.get("ci95_high"),
                        "contrast_positive_count": pr.get("positive_count"),
                        "contrast_negative_count": pr.get("negative_count"),
                        "contrast_zero_count": pr.get("zero_count"),
                        "contrast_n_pairs": pr.get("n_pairs"),
                    })
            # bounded replay benchmark-only rows
            for barm, base in (("bounded_M5", "M5"), ("bounded_R2", "R2")):
                bs = R["benchmark_runs_summary"][barm]
                for mk in ("mean_ms", "p50_ms", "p95_ms", "p99_ms", "throughput_updates_per_sec",
                           "peak_cuda_allocated_bytes", "cache_overhead_bytes_analytic",
                           "cache_overhead_bytes_measured", "replayed_rows_timed_mean",
                           "replayed_rows_timed_max", "bounded_vs_online_latency_ratio"):
                    st = bs.get(mk)
                    if st is None:
                        continue
                    pr = {}
                    w.writerow({
                        "regime": reg, "arm": barm, "arm_name": f"bounded_suffix_replay_{base}",
                        "metric": mk, "mean": st.get("mean"), "median": st.get("median"),
                        "min": st.get("min"), "max": st.get("max"),
                        "ci95_low": None, "ci95_high": None, "n_participants": None,
                        "contrast_arm": base, "contrast_mean_difference": None,
                        "contrast_median_difference": None, "contrast_ci95_low": None,
                        "contrast_ci95_high": None, "contrast_positive_count": None,
                        "contrast_negative_count": None, "contrast_zero_count": None,
                        "contrast_n_pairs": None,
                    })
    print(json.dumps({"status": "AGGREGATED", "elapsed_seconds": float(time.time() - t0),
                      "results_bytes": int(os.path.getsize(out_results)),
                      "csv_bytes": int(os.path.getsize(csv_path))}, indent=2))


if __name__ == "__main__":
    main()
