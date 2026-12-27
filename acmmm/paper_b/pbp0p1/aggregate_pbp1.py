#!/usr/bin/env python3
"""Aggregate PB-P1 per-system private metrics into public results and CSV."""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbp_core as C

PROTO = json.load(open(C.PROTOCOL_PATH, encoding="utf-8"))
CONDITIONS = PROTO["PB_P1_controlled_synthetic_feasibility"]["conditions"]
PUBLIC_ROOT = os.path.abspath(os.path.join(HERE, ".."))
METRICS = ["recall_at_1", "recall_at_5", "mrr",
           "normalized_mapping_error_shared", "test_prediction_mse",
           "anchor_residual_mse", "operator_residual_mse_arm",
           "operator_residual_mse_common_est", "ridge_norm_sq",
           "identification_rank", "identification_nullity",
           "smallest_singular_value", "condition_number", "is_singular"]
META_METRICS = {"identification_rank", "identification_nullity"}


def system_path(condition, seed, draw):
    return os.path.join(C.PRIVATE_ROOT, "pbp1", "systems",
                        f"{condition}_seed{seed}_draw{draw}.json")


def to_float(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    return float(v)


def summarize(vals, seeds_per_value):
    arr = [to_float(v) for v in vals]
    defined = [x for x in arr if x is not None]
    n = len(defined)
    if n == 0:
        return None
    v = np.asarray(defined, dtype=np.float64)
    std = float(np.std(v, ddof=1)) if n > 1 else 0.0
    out = {"n_systems": int(n), "n_missing": int(len(arr) - n), "mean": float(np.mean(v)),
           "std": std, "median": float(np.median(v)), "min": float(np.min(v)),
           "max": float(np.max(v)), "sem": float(std / math.sqrt(n)) if n > 0 else 0.0,
           "per_seed_means": {}}
    for seed in C.SEEDS:
        sv = [to_float(val) for val, s in zip(vals, seeds_per_value) if s == seed and to_float(val) is not None]
        out["per_seed_means"][str(seed)] = float(np.mean(sv)) if sv else None
    return out


def paired_diff(vals_a, vals_b, seeds_per_value, idx):
    pairs = []
    for a, b, s in zip(vals_a, vals_b, seeds_per_value):
        fa = to_float(a); fb = to_float(b)
        if fa is not None and fb is not None:
            pairs.append((fa - fb, s))
    n = len(pairs)
    if n == 0:
        return None
    d = np.asarray([x[0] for x in pairs], dtype=np.float64)
    out = {"n_pairs": int(n), "mean_diff": float(np.mean(d)),
           "std_diff": float(np.std(d, ddof=1)) if n > 1 else 0.0,
           "sem_diff": float(np.std(d, ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
           "median_diff": float(np.median(d)),
           "positive_count": int(np.count_nonzero(d > 0)),
           "negative_count": int(np.count_nonzero(d < 0)),
           "zero_count": int(np.count_nonzero(d == 0)),
           "per_seed_mean_diff": {}}
    for seed in C.SEEDS:
        sd = [x[0] for x in pairs if x[1] == seed]
        out["per_seed_mean_diff"][str(seed)] = float(np.mean(sd)) if sd else None
    if n == 100:
        means = d[idx].mean(axis=1)
        lo, hi = np.percentile(means, [2.5, 97.5], method="linear")
        out["ci95_low"] = float(lo); out["ci95_high"] = float(hi)
    else:
        out["ci95_low"] = None; out["ci95_high"] = None
    return out


def population_checks():
    """Analytic population noiseless recovery vs finite-sample distinction."""
    base = C.make_base_system("primary", CONDITIONS["primary"], 42, 0)
    L = base["L"]; A = base["A_shared_x"]; Ox = base["O_x"]; Oy = base["O_y"]
    tx = Ox @ A @ Ox.T; ty = Oy @ A @ Oy.T
    opx = C.operator_powers(tx); opy = C.operator_powers(ty)
    Wstar = Oy @ Ox.T
    rng = C.rng_for([7999, 42, 0])
    z = rng.standard_normal((4, L))
    # noiseless anchors Xa=Ox z column, Ya=Oy z column
    Xa = (z @ Ox.T).T; Ya = (z @ Oy.T).T
    W0, _, K0, _ = C.solve_alignment(Xa, Ya, opx, opy, C.HORIZONS, 1.0, 0.0)
    Wg, _, _, _ = C.solve_alignment(Xa, Ya, opx, opy, C.HORIZONS, 1.0, 1e-3)
    return {
        "population_exact_noiseless_gamma0_error_vs_true_Q": float(np.max(np.abs(W0 - Wstar))),
        "population_noiseless_gamma1e-3_ridge_bias_error_vs_true_Q": float(np.max(np.abs(Wg - Wstar))),
        "population_K0_rank": int(C.identification_diagnostics(K0)["identification_rank"]),
        "population_K0_nullity": int(C.identification_diagnostics(K0)["identification_nullity"]),
        "note": ("Population noiseless with true operators and gamma=0 recovers the exact orthogonal conjugacy Q; "
                 "finite-sample results use estimated operators/noisy anchors and are not exact; "
                 "gamma>0 introduces ridge bias even in the noiseless population."),
    }


def main():
    C.verify_protocol()
    t0 = time.time()
    idx = C.rng_for([42]).integers(0, 100, size=(10000, 100))
    seeds_per_value = [seed for seed in C.SEEDS for _ in range(C.DRAWS_PER_SEED)]
    # Load private per-system metrics
    data = {}  # cond -> m_str -> arm -> metric -> list len100
    max_elapsed = 0.0; n_files = 0; h_convergence = {}
    for cond, cfg in CONDITIONS.items():
        data[cond] = {}
        m_list = [int(x) for x in cfg["m_values"]]
        for m in m_list:
            data[cond][str(m)] = {}
        for seed in C.SEEDS:
            for draw in range(C.DRAWS_PER_SEED):
                p = system_path(cond, seed, draw)
                if not os.path.isfile(p):
                    raise FileNotFoundError(p)
                doc = json.load(open(p, encoding="utf-8"))
                n_files += 1
                max_elapsed = max(max_elapsed, float(doc["elapsed_seconds"]["total"]))
                for m in m_list:
                    rm = doc["results"][str(m)]
                    for arm, md in rm.items():
                        if arm not in data[cond][str(m)]:
                            data[cond][str(m)][arm] = {k: [] for k in METRICS}
                        for k in METRICS:
                            data[cond][str(m)][arm][k].append(md.get(k))
                    if str(m) in doc.get("convergence_H", {}):
                        key = (cond, str(m))
                        h_convergence.setdefault(key, []).append(doc["convergence_H"][str(m)])
    # Build public results
    out = {
        "schema": "cmj-pbp1-synthetic-results-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": C.PROTOCOL_SHA256,
        "base_head": "f61d8203062960ef35239c5efe484d8760f19c46",
        "primary_metric": "Recall@1 by cosine retrieval",
        "primary_condition": "primary",
        "primary_m": 4,
        "n_systems_total": 100,
        "seeds": C.SEEDS, "draws_per_seed": C.DRAWS_PER_SEED,
        "conditions": {},
        "population_vs_finite_sample": population_checks(),
        "notes": ("Descriptive synthetic feasibility only; population vs finite-sample distinguished; "
                  "no test-based selection; all arms/variants and all conditions including negative outcomes reported."),
    }
    csv_rows = []
    for cond, cfg in CONDITIONS.items():
        cond_out = {"parameters": cfg, "m_values": [int(x) for x in cfg["m_values"]], "results": {}}
        for m in [int(x) for x in cfg["m_values"]]:
            ms = str(m)
            summaries = {}; paired_vs_D = {}
            arm_dict = data[cond][ms]
            for arm, metrics in arm_dict.items():
                summaries[arm] = {}
                for k in METRICS:
                    sm = summarize(metrics[k], seeds_per_value)
                    if sm is not None:
                        summaries[arm][k] = sm
            for arm, metrics in arm_dict.items():
                if arm == "D":
                    continue
                if "D" not in arm_dict:
                    continue
                paired_vs_D[arm] = {}
                for k in METRICS:
                    pr = paired_diff(metrics[k], arm_dict["D"][k], seeds_per_value, idx)
                    if pr is not None:
                        paired_vs_D[arm][k] = pr
            conv_summary = {}
            if (cond, ms) in h_convergence:
                arrs = h_convergence[(cond, ms)]
                for ck in arrs[0].keys():
                    vals = [float(a[ck]) for a in arrs]
                    conv_summary[ck] = {"mean": float(np.mean(vals)), "min": float(np.min(vals)),
                                        "max": float(np.max(vals)), "n_fits": len(vals)}
            cond_out["results"][ms] = {
                "summaries": summaries,
                "paired_differences_vs_D": paired_vs_D,
                "H_convergence_summary": conv_summary,
            }
            # CSV rows
            for arm in arm_dict:
                for k in METRICS:
                    sm = summaries[arm].get(k)
                    if sm is None:
                        continue
                    pr = paired_vs_D.get(arm, {}).get(k, {})
                    per_seed = sm["per_seed_means"]
                    row = {
                        "condition": cond, "m": m, "arm": arm, "metric": k,
                        "n_systems": sm["n_systems"], "n_missing": sm["n_missing"],
                        "mean": sm["mean"], "std": sm["std"], "median": sm["median"],
                        "min": sm["min"], "max": sm["max"], "sem": sm["sem"],
                        "paired_vs_D_n": pr.get("n_pairs"),
                        "paired_vs_D_mean_diff": pr.get("mean_diff"),
                        "paired_vs_D_std_diff": pr.get("std_diff"),
                        "paired_vs_D_sem_diff": pr.get("sem_diff"),
                        "paired_vs_D_median_diff": pr.get("median_diff"),
                        "paired_vs_D_positive_count": pr.get("positive_count"),
                        "paired_vs_D_negative_count": pr.get("negative_count"),
                        "paired_vs_D_zero_count": pr.get("zero_count"),
                        "paired_vs_D_ci95_low": pr.get("ci95_low"),
                        "paired_vs_D_ci95_high": pr.get("ci95_high"),
                    }
                    for seed in C.SEEDS:
                        row[f"mean_seed_{seed}"] = per_seed.get(str(seed))
                    csv_rows.append(row)
        out["conditions"][cond] = cond_out
    out["system_max_elapsed_seconds"] = max_elapsed
    out["private_system_files_read"] = n_files
    out_path = os.path.join(PUBLIC_ROOT, "PB_P1_SYNTHETIC_RESULTS.json")
    C.save_json_atomic(out_path, out)
    csv_path = os.path.join(PUBLIC_ROOT, "CMJ_PBP1_COMPARISON_TABLE.csv")
    cols = ["condition", "m", "arm", "metric", "n_systems", "n_missing",
            "mean", "std", "median", "min", "max", "sem",
            "paired_vs_D_n", "paired_vs_D_mean_diff", "paired_vs_D_std_diff",
            "paired_vs_D_sem_diff", "paired_vs_D_median_diff",
            "paired_vs_D_positive_count", "paired_vs_D_negative_count",
            "paired_vs_D_zero_count", "paired_vs_D_ci95_low", "paired_vs_D_ci95_high"] + \
           [f"mean_seed_{s}" for s in C.SEEDS]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for row in csv_rows:
            w.writerow(row)
    print(json.dumps({"status": "AGGREGATED", "files": n_files,
                      "results_bytes": os.path.getsize(out_path),
                      "csv_bytes": os.path.getsize(csv_path),
                      "elapsed_seconds": time.time() - t0}, indent=2))


if __name__ == "__main__":
    main()
