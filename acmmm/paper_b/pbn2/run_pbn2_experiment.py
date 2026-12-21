#!/usr/bin/env python3
"""PB-N2 production runner: frozen synthetic experiment -> JSON/CSV results."""
from __future__ import annotations

import csv
import datetime
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from pbn2_experiment import ARMS, METRIC_KEYS, run_experiment
from pbn2_generator import P_VALUES, SEEDS


def sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def flatten_rows(result: dict):
    rows = []
    for p in P_VALUES:
        ps = str(p)
        for seed in SEEDS:
            ss = str(seed)
            for arm in ARMS:
                m = result["per_seed"][ps][ss]["arms"][arm]
                rows.append({
                    "aggregation": "per_seed", "p": ps, "seed": ss, "arm": arm,
                    **{k: m[k] for k in METRIC_KEYS},
                    "test_exchange_count": m["test_exchange_count"],
                    "coefficient_intercept": (m["coefficients"][0] if m["coefficients"] is not None else None),
                    "coefficient_slope": (m["coefficients"][1] if m["coefficients"] is not None and len(m["coefficients"]) > 1 else None),
                    "test_decision_sha256": m["test_decision_sha256"],
                })
        for arm in ARMS:
            m = result["aggregate_by_p"][ps][arm]
            rows.append({
                "aggregation": "aggregate_by_p", "p": ps, "seed": "mean5", "arm": arm,
                **{k: m[k] for k in METRIC_KEYS},
                "test_exchange_count": m["mean_test_exchange_count"],
                "coefficient_intercept": None, "coefficient_slope": None, "test_decision_sha256": None,
            })
    for arm in ARMS:
        m = result["aggregate_overall"][arm]
        rows.append({
            "aggregation": "aggregate_overall", "p": "all", "seed": "mean30", "arm": arm,
            **{k: m[k] for k in METRIC_KEYS},
            "test_exchange_count": m["mean_test_exchange_count"],
            "coefficient_intercept": None, "coefficient_slope": None, "test_decision_sha256": None,
        })
    return rows


def write_csv(path: Path, rows):
    fieldnames = ["aggregation", "p", "seed", "arm", *METRIC_KEYS, "test_exchange_count",
                  "coefficient_intercept", "coefficient_slope", "test_decision_sha256"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            out = {}
            for k in fieldnames:
                v = row.get(k)
                if isinstance(v, float):
                    out[k] = format(v, ".17g")
                elif isinstance(v, (int, np.integer)):
                    out[k] = int(v)
                else:
                    out[k] = v
            w.writerow(out)


def main():
    cpu0 = time.process_time(); wall0 = time.perf_counter()
    spec_path = _HERE / "CMJ_PBN2_SPEC_FROZEN.json"
    spec = json.loads(spec_path.read_text())
    if spec.get("schema") != "cmj-pbn2-spec-v1" or spec.get("status") != "FROZEN_BEFORE_SCORING":
        raise RuntimeError("PB-N2 spec not frozen before scoring")
    # Verify frozen PB-N1 artifacts unchanged.
    pbn1_root = _HERE.parent / "pbn1"
    pb_n1_bad = {}
    for rel, exp in spec["pb_n1_reuse"]["modules_sha256"].items():
        p = pbn1_root / rel
        if not p.is_file() or sha_file(p) != exp:
            pb_n1_bad[rel] = sha_file(p) if p.is_file() else None
    if not pbn1_root.joinpath("CMJ_PBN1_SPEC_FROZEN.json").is_file() or sha_file(pbn1_root / "CMJ_PBN1_SPEC_FROZEN.json") != spec["pb_n1_reuse"]["spec_sha256"]:
        pb_n1_bad["CMJ_PBN1_SPEC_FROZEN.json"] = "hash_mismatch_or_missing"
    if pb_n1_bad:
        raise RuntimeError(f"frozen PB-N1 artifacts changed: {pb_n1_bad}")
    result = run_experiment()
    rows = flatten_rows(result)
    json_path = _HERE / "CMJ_PBN2_RESULTS.json"
    csv_path = _HERE / "CMJ_PBN2_RESULTS_TABLE.csv"
    resource_use = {
        "device": "cpu", "gpu_hours": 0.0, "dataset_checkpoint_acquisition_bytes": 0,
        "cpu_seconds_process_time": time.process_time() - cpu0,
        "cpu_core_hours": (time.process_time() - cpu0) / 3600.0,
        "wall_seconds": time.perf_counter() - wall0,
        "peak_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
    }
    code_files = ["CMJ_PBN2_SPEC_FROZEN.json", "pbn2_observation.py", "pbn2_generator.py",
                  "pbn2_experiment.py", "run_pbn2_experiment.py"]
    payload = {
        "schema": "cmj-pbn2-results-v1",
        "stage": "PB-N2 — Controlled Temporal Acquisition Value Learnability",
        "status": "EXPERIMENT_COMPLETE_PENDING_INDEPENDENT_REPLAY",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "spec_sha256": sha_file(spec_path),
        "code_hashes": {f: sha_file(_HERE / f) for f in code_files},
        "pb_n1_frozen_artifacts_unchanged": True,
        "p_values": P_VALUES,
        "seeds": SEEDS,
        "n_train": 4096,
        "n_test": 16384,
        "analytic_constants": {"C_ANALYTIC": float(result["analytical_population"]["0.5"]["C"]),
                               "delta_formula": "0.7*Z - 0.5*log(cosh(0.4))",
                               "conditional_formula": "0.7*(2*p-1)*Q - 0.5*log(cosh(0.4))"},
        "labels_used_in_policy_inputs": False,
        "labels_used_only_offline": True,
        **result,
        "resource_use": resource_use,
        "row_counts": {"per_seed": len(P_VALUES) * len(SEEDS) * len(ARMS),
                       "aggregate_by_p": len(P_VALUES) * len(ARMS),
                       "aggregate_overall": len(ARMS), "csv_rows_total": len(rows)},
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n")
    write_csv(csv_path, rows)
    print(json.dumps({"status": payload["status"], "json_sha256": sha_file(json_path),
                      "csv_sha256": sha_file(csv_path), "rows": len(rows),
                      "cpu_core_hours": resource_use["cpu_core_hours"],
                      "peak_rss_kb": resource_use["peak_rss_kb"]}, indent=2))


if __name__ == "__main__":
    main()
