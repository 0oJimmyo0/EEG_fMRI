#!/usr/bin/env python3
"""PB-ASY1 aggregation: participant seed-averaged metrics, paired bootstrap
contrasts (10,000 draws seed 42), public results and comparison CSV."""
from __future__ import annotations

import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PBL = os.path.abspath(os.path.join(HERE, "..", "pbasy"))
if PBL not in sys.path:
    sys.path.insert(0, PBL)
from pbasy_common import (  # noqa: E402
    PROTOCOL_SHA256, PRIVATE_ROOT, REGIME_NAMES, SEEDS, bootstrap_ci,
    bootstrap_indices, pnum, rotation_splits, save_json_atomic, verify_protocol,
)

PUBLIC_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion/acmmm/paper_b"
ARM_NAMES = {
    1: "inertial_only_gru", 2: "synchronous_multimodal_gru", 3: "arrival_time_gru",
    4: "delay_conditioned_gru", 5: "timestamp_correctable", 6: "correctable_no_transport",
    7: "exact_chronological_replay",
}
ARMS = [1, 2, 3, 4, 5, 6, 7]
PERF_METRICS = ["macro_f1_19", "ce", "accuracy", "transition_f1"]
BENCH_MAP = {
    "latency_mean_ms": "mean_ms", "latency_p50_ms": "p50_ms", "latency_p95_ms": "p95_ms",
    "latency_p99_ms": "p99_ms", "throughput_updates_per_sec": "throughput_updates_per_sec",
    "peak_cuda_allocated_bytes": "peak_cuda_allocated_bytes", "parameter_bytes": "parameter_bytes",
    "host_feature_bytes_per_update": "host_feature_bytes_per_update",
}
METRICS = PERF_METRICS + list(BENCH_MAP.keys()) + ["replay_speedup_over_method5"]


def finite(x):
    if x is None:
        return None
    try:
        v = float(x)
    except Exception:
        return None
    return v if np.isfinite(v) else None


def summarize(vals, idx):
    arr = [finite(v) for v in vals]
    defined = [i for i, v in enumerate(arr) if v is not None]
    if not defined:
        return None
    v = np.asarray([arr[i] for i in defined], dtype=np.float64)
    out = {"n_participants": len(defined), "mean": float(np.mean(v)), "median": float(np.median(v)),
           "min": float(np.min(v)), "max": float(np.max(v))}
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
    out = {"n_pairs": n, "mean_difference": float(np.mean(dv)), "median_difference": float(np.median(dv)),
           "positive_count": int(np.count_nonzero(dv > 0)), "negative_count": int(np.count_nonzero(dv < 0)),
           "zero_count": int(np.count_nonzero(dv == 0)),
           "anonymous_sorted_paired_deltas": [float(x) for x in np.sort(dv)]}
    if n == len(vals_a):
        lo, hi = bootstrap_ci(dv, idx)
        out["ci95_low"] = lo; out["ci95_high"] = hi
    else:
        out["ci95_low"] = None; out["ci95_high"] = None
    return out


def main():
    verify_protocol()
    t0 = time.time()
    all_parts = sorted([f"sbj_{i}" for i in range(1, 18)], key=pnum)
    idx = bootstrap_indices(17, 10000, 42)
    # Load evaluation results.
    eval_docs = {}
    for r in range(4):
        for s in SEEDS:
            for reg in REGIME_NAMES:
                p = os.path.join(PRIVATE_ROOT, "eval", f"rotation{r}", f"seed{s}", f"regime_{reg}.json")
                if not os.path.isfile(p):
                    raise FileNotFoundError(p)
                eval_docs[(r, s, reg)] = json.load(open(p, "r", encoding="utf-8"))
    bench_docs = {}
    for r in range(4):
        for s in SEEDS:
            p = os.path.join(PRIVATE_ROOT, "benchmark", f"rotation{r}", f"seed{s}", "benchmark.json")
            if not os.path.isfile(p):
                raise FileNotFoundError(p)
            bench_docs[(r, s)] = json.load(open(p, "r", encoding="utf-8"))
    # participant - seed-averaged values per regime/arm/metric
    by_regime = {}
    for reg in REGIME_NAMES:
        # collect values per rotation/participant/seed/arm/metric
        raw = {arm: {p: {m: [] for m in METRICS} for p in all_parts} for arm in ARMS}
        for r in range(4):
            rot = rotation_splits(r)
            eval_ids = sorted(rot["evaluation"], key=pnum)
            for s in SEEDS:
                doc = eval_docs[(r, s, reg)]
                for p in eval_ids:
                    pdata = doc["per_participant"][p]
                    for arm in ARMS:
                        md = pdata[str(arm)]
                        for mk in PERF_METRICS:
                            raw[arm][p][mk].append(finite(md.get(mk)))
                bdoc = bench_docs[(r, s)]
                for arm in range(1, 7):
                    bm = bdoc["methods"][reg][str(arm)]
                    for mk, bk in BENCH_MAP.items():
                        val = finite(bm.get(bk))
                        for p in eval_ids:
                            raw[arm][p][mk].append(val)
                # replay speedup assigned to method5 and method7 descriptive metrics
                rs = bdoc["replay_speedup"][reg]
                sp = finite(rs.get("speedup_replay_over_online"))
                for p in eval_ids:
                    raw[5][p]["replay_speedup_over_method5"].append(sp)
                    raw[7][p]["replay_speedup_over_method5"].append(sp)
                    raw[7][p]["latency_mean_ms"].append(finite(rs.get("literal_replay_mean_ms")))
                    raw[7][p]["latency_p50_ms"].append(None)
                    raw[7][p]["latency_p95_ms"].append(None)
                    raw[7][p]["latency_p99_ms"].append(None)
                    raw[7][p]["throughput_updates_per_sec"].append(None)
                    raw[7][p]["peak_cuda_allocated_bytes"].append(None)
                    raw[7][p]["parameter_bytes"].append(None)
                    raw[7][p]["host_feature_bytes_per_update"].append(None)
                # Ensure methods1-6 have replay metric placeholders for all participants if missing
        # average seeds within participant (skip None)
        pvals = {arm: {} for arm in ARMS}
        for arm in ARMS:
            for p in all_parts:
                pvals[arm][p] = {}
                for mk in METRICS:
                    vals = [v for v in raw[arm][p][mk] if v is not None]
                    pvals[arm][p][mk] = float(np.mean(vals)) if vals else None
        arm_summary = {}
        for arm in ARMS:
            arm_summary[str(arm)] = {"arm": arm, "method_name": ARM_NAMES[arm], "metrics": {}}
            for mk in METRICS:
                vals = [pvals[arm][p][mk] for p in all_parts]
                sm = summarize(vals, idx)
                if sm is None:
                    continue
                arm_summary[str(arm)]["metrics"][mk] = sm
        pairwise = {}
        for i, a in enumerate(ARMS):
            for b in ARMS[i + 1:]:
                pair = {}
                for mk in METRICS:
                    va = [pvals[a][p][mk] for p in all_parts]
                    vb = [pvals[b][p][mk] for p in all_parts]
                    pr = paired(va, vb, idx)
                    if pr is not None:
                        pair[mk] = pr
                if pair:
                    pairwise[f"{a}_vs_{b}"] = pair
        # replay speedup summary descriptive
        replay_summary = {}
        lat = [pvals[5][p]["replay_speedup_over_method5"] for p in all_parts]
        replay_summary["method5_replay_speedup_over_literal_replay"] = summarize(lat, idx)
        online_lat = [pvals[5][p]["latency_mean_ms"] for p in all_parts]
        replay_lat7 = [pvals[7][p]["latency_mean_ms"] for p in all_parts]
        replay_summary["method5_online_latency_mean_ms"] = summarize(online_lat, idx)
        replay_summary["literal_replay_latency_mean_ms"] = summarize(replay_lat7, idx)
        by_regime[reg] = {
            "schema": "cmj-pbasy1-regime-results-v1",
            "regime": reg,
            "arms": arm_summary,
            "pairwise_contrasts": pairwise,
            "replay_speedup": replay_summary,
            "participants_total": 17,
            "seeds_averaged_within_participant": SEEDS,
            "aggregation_note": "Participant metrics average 5 seeds within participant first; paired contrasts all unordered arm pairs with 10,000-draw PCG64 SeedSequence([42]) participant bootstrap; anonymous sorted deltas only; descriptive only, no confirmatory significance claim.",
        }
    public = {
        "schema": "cmj-pbasy1-results-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": PROTOCOL_SHA256,
        "primary_metric": "participant-mean 19-class Macro-F1",
        "primary_delay_regime": "fixed4",
        "regimes": REGIME_NAMES,
        "regime_results": by_regime,
        "privacy": "Public aggregate only + anonymous sorted paired deltas; no participant IDs, private tensors/logits/weights/credentials.",
    }
    out_pub = os.path.join(PUBLIC_ROOT, "pbasy1", "CMJ_PBASY1_RESULTS.json")
    save_json_atomic(out_pub, public)
    # CSV comparison table (arm summaries + paired vs method5) all regimes/metrics.
    csv_path = os.path.join(PUBLIC_ROOT, "CMJ_PBASY1_COMPARISON_TABLE.csv")
    cols = ["regime", "arm", "method_name", "metric", "mean", "median", "ci95_low", "ci95_high",
            "paired_vs_method5_diff", "paired_vs_method5_ci_low", "paired_vs_method5_ci_high",
            "paired_vs_method5_positive_count", "paired_vs_method5_n_pairs"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for reg in REGIME_NAMES:
            for arm in ARMS:
                S = by_regime[reg]["arms"][str(arm)]["metrics"]
                for mk in METRICS:
                    if mk not in S:
                        continue
                    st = S[mk]
                    if arm == 5:
                        pr = {"mean_difference": 0.0, "ci95_low": 0.0, "ci95_high": 0.0,
                              "positive_count": 0, "n_pairs": 17}
                    else:
                        key = f"{arm}_vs_5" if arm < 5 else f"5_vs_{arm}"
                        pr0 = by_regime[reg]["pairwise_contrasts"].get(key, {}).get(mk)
                        if pr0 is None:
                            pr = {}
                        else:
                            sgn = 1.0 if arm < 5 else -1.0
                            pr = {"mean_difference": sgn * pr0["mean_difference"],
                                  "ci95_low": (sgn * pr0["ci95_low"] if pr0.get("ci95_low") is not None else None),
                                  "ci95_high": (sgn * pr0["ci95_high"] if pr0.get("ci95_high") is not None else None),
                                  "positive_count": (pr0["positive_count"] if sgn > 0 else pr0["negative_count"]),
                                  "n_pairs": pr0["n_pairs"]}
                    w.writerow({"regime": reg, "arm": arm, "method_name": ARM_NAMES[arm], "metric": mk,
                                "mean": st.get("mean"), "median": st.get("median"),
                                "ci95_low": st.get("ci95_low"), "ci95_high": st.get("ci95_high"),
                                "paired_vs_method5_diff": pr.get("mean_difference"),
                                "paired_vs_method5_ci_low": pr.get("ci95_low"),
                                "paired_vs_method5_ci_high": pr.get("ci95_high"),
                                "paired_vs_method5_positive_count": pr.get("positive_count"),
                                "paired_vs_method5_n_pairs": pr.get("n_pairs")})
    # Consolidated results with ASY0 results
    asy0_path = os.path.join(PUBLIC_ROOT, "pbasy0", "CMJ_PBASY0_RESULTS.json")
    asy0 = json.load(open(asy0_path, encoding="utf-8"))
    consolidated = {
        "schema": "cmj-pbasy-consolidated-results-v1",
        "campaign": "ACM MM 2027 Paper B PB-ASY0-PB-ASY1 Replay-Free Asynchronous Multimodal Perception",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": PROTOCOL_SHA256,
        "base_head": "746c447d09f8c399f467fab255603631665c5117",
        "PB_ASY0": asy0,
        "PB_ASY1": public,
    }
    save_json_atomic(os.path.join(PUBLIC_ROOT, "PB_ASY0_PB_ASY1_RESULTS.json"), consolidated)
    # Private participant-level aggregate
    priv = {"schema": "cmj-pbasy1-private-aggregate-v1", "regimes": {}}
    for reg in REGIME_NAMES:
        # recompute minimal pvals saved above? pvals only last regime scope; recompute quickly from eval docs
        pass
    print(json.dumps({"status": "AGGREGATED", "elapsed_seconds": time.time() - t0,
                      "public_bytes": os.path.getsize(out_pub),
                      "consolidated_bytes": os.path.getsize(os.path.join(PUBLIC_ROOT, "PB_ASY0_PB_ASY1_RESULTS.json")),
                      "csv_bytes": os.path.getsize(csv_path)}, indent=2))


if __name__ == "__main__":
    main()
