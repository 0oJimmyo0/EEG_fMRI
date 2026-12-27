#!/usr/bin/env python3
"""Aggregate PB-P1B-R corrected private per-system metrics into public results and CSV."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbp1b_core as C

PUBLIC_ROOT = os.path.abspath(os.path.join(HERE, ".."))
METRICS = list(C.METRIC_NAMES)
PRIMARY_PAIRS = [("G", "E"), ("G", "D"), ("G", "F"), ("G", "B"), ("G", "K"), ("G", "L")]
PAIR_LABELS = [f"{a}-{b}" for a, b in PRIMARY_PAIRS]
BOOT_SEED = 20261227
BOOT_B = 10000
CONTRACT_PATH = os.path.join(HERE, "CMJ_PBP1B_R_CORRECTION_CONTRACT_FROZEN.json")
CONTRACT_SHA256 = "8f371e1211c084d370ed146cb864f2395f2ae3867577358995df2c319aed4d3b"
FROZEN_RESULTS_SHA256 = "1e314b5a473b616e049605ac5c017106e81487400ca982ec9604f20687911f01"
FROZEN_CSV_SHA256 = "aea7f9ea4342807c65e1108dc84c4b2a20a554a58d4ddcc95dae7bde2f4d9b86"


def verify_contract():
    h = hashlib.sha256(open(CONTRACT_PATH, "rb").read()).hexdigest()
    if h != CONTRACT_SHA256:
        raise RuntimeError(f"contract hash mismatch {h}")
    return h


def system_path(condition, seed, draw):
    return os.path.join(C.PRIVATE_ROOT, "correction_r1", "systems", f"{condition}_seed{seed}_draw{draw}.json")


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
    out = {"n_systems": int(n), "n_missing": int(len(arr) - n),
           "mean": float(np.mean(v)), "std": std,
           "median": float(np.median(v)), "min": float(np.min(v)),
           "max": float(np.max(v)), "sem": float(std / math.sqrt(n)),
           "per_seed_means": {}}
    for seed in C.SEEDS:
        sv = [to_float(val) for val, s in zip(vals, seeds_per_value)
              if s == seed and to_float(val) is not None]
        out["per_seed_means"][str(seed)] = float(np.mean(sv)) if sv else None
    return out


def paired_diff(vals_a, vals_b, seeds_per_value, cid, m, metric_idx, comp_idx):
    pairs = []
    for a, b, s in zip(vals_a, vals_b, seeds_per_value):
        fa = to_float(a); fb = to_float(b)
        if fa is not None and fb is not None:
            pairs.append((fa - fb, s))
    n = len(pairs)
    if n == 0:
        return None
    d = np.asarray([x[0] for x in pairs], dtype=np.float64)
    std = float(np.std(d, ddof=1)) if n > 1 else 0.0
    out = {"n_pairs": int(n), "mean_diff": float(np.mean(d)),
           "std_diff": std,
           "sem_diff": float(std / math.sqrt(n)),
           "median_diff": float(np.median(d)),
           "positive_count": int(np.count_nonzero(d > 0)),
           "negative_count": int(np.count_nonzero(d < 0)),
           "zero_count": int(np.count_nonzero(d == 0)),
           "ci_bootstrap_draws": BOOT_B, "ci_bootstrap_seed_sequence": [BOOT_SEED, int(cid), int(m), int(metric_idx), int(comp_idx)],
           "per_seed_mean_diff": {}}
    for seed in C.SEEDS:
        sd = [x[0] for x in pairs if x[1] == seed]
        out["per_seed_mean_diff"][str(seed)] = float(np.mean(sd)) if sd else None
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(
        [BOOT_SEED, int(cid), int(m), int(metric_idx), int(comp_idx)])))
    idx = rng.integers(0, n, size=(BOOT_B, n))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5], method="linear")
    out["ci95_low"] = float(lo); out["ci95_high"] = float(hi)
    return out


def summarize_numeric_list(vals):
    defined = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not defined:
        return None
    v = np.asarray(defined, dtype=np.float64)
    std = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
    return {"n": int(len(v)), "mean": float(np.mean(v)), "std": std,
            "min": float(np.min(v)), "max": float(np.max(v)),
            "median": float(np.median(v)), "sem": float(std / math.sqrt(len(v)))}


def main():
    C.verify_protocol()
    contract_sha = verify_contract()
    t0 = time.time()
    seeds_per_value = [seed for seed in C.SEEDS for _ in range(C.DRAWS_PER_SEED)]
    data = {}
    op_err = {}
    sys_rss = {}
    sys_elapsed = {}
    dsa_docs = {}
    lambda_docs = {}
    max_elapsed = 0.0
    n_files = 0
    for cond, cfg in C.CONDITIONS.items():
        cid = int(cfg["cid"])
        m_list = [int(x) for x in cfg["m_values"]]
        data[cond] = {str(m): {} for m in m_list}
        op_err[cond] = []
        sys_rss[cond] = []
        sys_elapsed[cond] = []
        dsa_docs[cond] = {str(m): [] for m in m_list if cond in C.DSA_CONDITIONS and m in C.DSA_M}
        lambda_docs[cond] = {str(m): [] for m in m_list if cond in C.LAMBDA_GRID_CONDITIONS and m in C.DSA_M}
        for seed in C.SEEDS:
            for draw in range(C.DRAWS_PER_SEED):
                p = system_path(cond, seed, draw)
                if not os.path.isfile(p):
                    raise FileNotFoundError(p)
                doc = json.load(open(p, encoding="utf-8"))
                n_files += 1
                max_elapsed = max(max_elapsed, float(doc["elapsed_seconds"]["total"]))
                op_err[cond].append(doc["operator_estimation_errors"])
                sys_rss[cond].append(doc.get("memory", {}).get("ru_maxrss_bytes"))
                sys_elapsed[cond].append(doc["elapsed_seconds"]["total"])
                for m in m_list:
                    ms = str(m)
                    rm = doc["results"][ms]
                    for arm in C.METHODS:
                        if arm not in data[cond][ms]:
                            data[cond][ms][arm] = {k: [] for k in METRICS}
                        md = rm[arm]
                        for k in METRICS:
                            data[cond][ms][arm][k].append(md.get(k))
                    if ms in dsa_docs[cond]:
                        dsa_docs[cond][ms].append(doc["dsa_controls"][ms])
                    if ms in lambda_docs[cond]:
                        lambda_docs[cond][ms].append(doc["lambda_grid"][ms])

    out = {
        "schema": "cmj-pbp1b-r-results-v1",
        "correction_version": "PB-P1B-R-v1",
        "correction_contract_sha256": CONTRACT_SHA256,
        "frozen_reference_results_sha256": FROZEN_RESULTS_SHA256,
        "frozen_reference_csv_sha256": FROZEN_CSV_SHA256,
        "pre_correction_commit": "74be079d73f7f2aa4c1c8e53f378e18a7086388d",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": C.PROTOCOL_SHA256,
        "base_head": "994041e0fd56d5ec37de89b546b6b0911f1e226c",
        "protocol_freeze_commit": "d4e626d00dee95c37965a06e872206300bddc512",
        "p1b_audit_root_commit": "74be079d73f7f2aa4c1c8e53f378e18a7086388d",
        "primary_metric": "Recall@1 by cosine retrieval",
        "primary_condition": "2_ar_mixture_primary",
        "primary_m": 4,
        "n_systems_per_condition": 100,
        "seeds": C.SEEDS, "draws_per_seed": C.DRAWS_PER_SEED,
        "metric_order": METRICS,
        "primary_comparisons": PAIR_LABELS,
        "conditions": {},
        "notes": ("Descriptive CPU-only synthetic feasibility and mathematical qualification; "
                  "no test-based selection; all outcomes including negative controls reported; "
                  "paired system-level differences with 10000-draw bootstrap 95% CIs; "
                  "population identities vs finite-sample estimates distinguished."),
    }
    csv_rows = []
    for cond, cfg in C.CONDITIONS.items():
        cid = int(cfg["cid"])
        cond_out = {"cid": cid, "parameters": cfg, "m_values": [int(x) for x in cfg["m_values"]],
                    "results": {},
                    "operator_estimation_errors_summary": {},
                    "system_resources_summary": {
                        "process_peak_rss_bytes": summarize_numeric_list(sys_rss[cond]),
                        "system_total_elapsed_seconds": summarize_numeric_list(sys_elapsed[cond]),
                        "n_system_files": len(sys_elapsed[cond]),
                    }}
        # operator estimation error summaries
        oe_keys = sorted(op_err[cond][0].keys())
        for k in oe_keys:
            vals = [d.get(k) for d in op_err[cond]]
            s = summarize_numeric_list(vals)
            if s is not None:
                cond_out["operator_estimation_errors_summary"][k] = s
        for m in [int(x) for x in cfg["m_values"]]:
            ms = str(m)
            arm_dict = data[cond][ms]
            summaries = {}
            for arm in C.METHODS:
                summaries[arm] = {}
                for k in METRICS:
                    sm = summarize(arm_dict[arm][k], seeds_per_value)
                    if sm is not None:
                        summaries[arm][k] = sm
            paired = {}
            for comp_idx, (aa, bb) in enumerate(PRIMARY_PAIRS):
                label = f"{aa}-{bb}"
                paired[label] = {}
                if aa not in arm_dict or bb not in arm_dict:
                    continue
                for mi, k in enumerate(METRICS):
                    pr = paired_diff(arm_dict[aa][k], arm_dict[bb][k], seeds_per_value,
                                     cid, m, mi, comp_idx)
                    if pr is not None:
                        paired[label][k] = pr
            cond_out["results"][ms] = {"summaries": summaries, "paired_differences": paired}
            # DSA controls aggregate
            if cond in C.DSA_CONDITIONS and ms in dsa_docs[cond] and dsa_docs[cond][ms]:
                dd_all = dsa_docs[cond][ms]
                dsa_out = {}
                for tag in ("powered", "direct", "delay_block"):
                    dd = [x[tag] for x in dd_all]
                    msum = {}
                    for k in METRICS:
                        sm = summarize([d["metrics"].get(k) for d in dd], seeds_per_value)
                        if sm is not None:
                            msum[k] = sm
                    conv_keys = ["selected_steps", "selected_final_loss", "selected_final_grad_inf",
                                 "selected_orthogonality_error", "selected_det_value",
                                 "selected_init_idx", "total_wall_time_seconds",
                                 "det_plus_explored", "det_minus_explored"]
                    csum = {}
                    sel_key_map = {
                        "selected_steps": "steps",
                        "selected_final_loss": "final_loss",
                        "selected_final_grad_inf": "final_grad_inf",
                        "selected_orthogonality_error": "orthogonality_error",
                        "selected_det_value": "det",
                        "selected_init_idx": "init_idx",
                    }
                    for ck in conv_keys:
                        if ck in sel_key_map:
                            vals_ck = [d["convergence"]["selected"].get(sel_key_map[ck]) for d in dd]
                        else:
                            vals_ck = [d["convergence"].get(ck) for d in dd]
                        csum[ck] = summarize_numeric_list(vals_ck)
                    csum["selected_det_positive_count"] = int(sum(1 for d in dd if d["convergence"]["selected_det_positive"]))
                    csum["selected_det_negative_count"] = int(sum(1 for d in dd if not d["convergence"]["selected_det_positive"]))
                    csum["systems"] = len(dd)
                    csum["selected_stopped_reason_counts"] = {}
                    csum["restart_stopped_reason_counts"] = {}
                    for d in dd:
                        rsn = d["convergence"]["selected"]["stopped_reason"]
                        csum["selected_stopped_reason_counts"][rsn] = csum["selected_stopped_reason_counts"].get(rsn, 0) + 1
                        for r in d["convergence"]["restarts"]:
                            rr = r["stopped_reason"]
                            csum["restart_stopped_reason_counts"][rr] = csum["restart_stopped_reason_counts"].get(rr, 0) + 1
                    csum["restart_records_total"] = int(sum(len(d["convergence"]["restarts"]) for d in dd))
                    csum["restarts_per_system_expected"] = 6
                    dsa_out[tag] = {"metrics_summaries": msum, "convergence_summary": csum}
                cond_out["results"][ms]["dsa_controls"] = dsa_out
            # lambda grid aggregate
            if cond in C.LAMBDA_GRID_CONDITIONS and ms in lambda_docs[cond] and lambda_docs[cond][ms]:
                ld = lambda_docs[cond][ms]
                lam_out = {}
                for arm in ("D", "E", "G"):
                    lam_out[arm] = {}
                    for lam in C.LAMBDA_VALUES:
                        lk = f"{lam:g}"
                        smm = {}
                        for k in METRICS:
                            sm = summarize([d[arm][lk].get(k) for d in ld], seeds_per_value)
                            if sm is not None:
                                smm[k] = sm
                        lam_out[arm][lk] = smm
                cond_out["results"][ms]["lambda_grid"] = lam_out
            # CSV summary rows + comparison columns on G row
            for arm in C.METHODS:
                for mi, k in enumerate(METRICS):
                    sm = summaries[arm].get(k)
                    if sm is None:
                        continue
                    row = {
                        "condition": cond, "m": m, "arm": arm, "metric": k,
                        "n_systems": sm["n_systems"], "n_missing": sm["n_missing"],
                        "mean": sm["mean"], "std": sm["std"], "median": sm["median"],
                        "min": sm["min"], "max": sm["max"], "sem": sm["sem"],
                    }
                    for seed in C.SEEDS:
                        row[f"mean_seed_{seed}"] = sm["per_seed_means"].get(str(seed))
                    for label in PAIR_LABELS:
                        pr = paired.get(label, {}).get(k, {}) if arm == "G" else {}
                        pref = label.replace("-", "_")
                        for pk in ("n_pairs", "mean_diff", "std_diff", "sem_diff", "median_diff",
                                   "positive_count", "negative_count", "zero_count", "ci95_low", "ci95_high"):
                            row[f"{pref}_{pk}"] = pr.get(pk)
                    csv_rows.append(row)
        out["conditions"][cond] = cond_out
    out["system_max_elapsed_seconds"] = max_elapsed
    out["private_system_files_read"] = n_files
    out_path = os.path.join(PUBLIC_ROOT, "PB_P1B_R_RESULTS.json")
    C.save_json_atomic(out_path, out)
    csv_path = os.path.join(PUBLIC_ROOT, "CMJ_PBP1B_R_COMPARISON_TABLE.csv")
    cols = ["condition", "m", "arm", "metric", "n_systems", "n_missing",
            "mean", "std", "median", "min", "max", "sem"] + \
           [f"mean_seed_{s}" for s in C.SEEDS]
    for label in PAIR_LABELS:
        pref = label.replace("-", "_")
        for pk in ("n_pairs", "mean_diff", "std_diff", "sem_diff", "median_diff",
                   "positive_count", "negative_count", "zero_count", "ci95_low", "ci95_high"):
            cols.append(f"{pref}_{pk}")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in csv_rows:
            w.writerow(row)
    print(json.dumps({"status": "AGGREGATED", "files": n_files,
                      "csv_rows": len(csv_rows),
                      "results_bytes": os.path.getsize(out_path),
                      "csv_bytes": os.path.getsize(csv_path),
                      "elapsed_seconds": time.time() - t0}, indent=2))


if __name__ == "__main__":
    main()
