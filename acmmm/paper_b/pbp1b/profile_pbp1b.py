#!/usr/bin/env python3
"""PB-P1B CPU profile on a separate non-scoring seed (one system per condition)."""
from __future__ import annotations

import json
import os
import resource
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbp1b_core as C
import pbp1b_run as R

PROFILE_SEED = 20261226
PROFILE_DRAW = 0


def main():
    C.verify_protocol()
    out_dir = os.path.join(C.PRIVATE_ROOT, "profile", "systems")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    t_all = time.perf_counter()
    for cond in C.CONDITIONS:
        t0 = time.perf_counter()
        r = R.run_system(cond, PROFILE_SEED, PROFILE_DRAW, out_dir, overwrite=True, verbose=True)
        wall = time.perf_counter() - t0
        doc = json.load(open(r["path"], encoding="utf-8"))
        rows.append({
            "condition": cond,
            "profile_seed": PROFILE_SEED, "profile_draw": PROFILE_DRAW,
            "elapsed_seconds_measured": float(wall),
            "elapsed_seconds_reported_total": float(doc["elapsed_seconds"]["total"]),
            "generate_seconds": float(doc["elapsed_seconds"]["generate"]),
            "preprocess_seconds": float(doc["elapsed_seconds"]["preprocess"]),
            "methods_seconds_by_m": {k.replace("methods_", ""): float(v) for k, v in doc["elapsed_seconds"].items() if k.startswith("methods_")},
            "dsa_seconds_by_m": {k.replace("dsa_", ""): float(v) for k, v in doc["elapsed_seconds"].items() if k.startswith("dsa_")},
            "lambda_seconds_by_m": {k.replace("lambda_", ""): float(v) for k, v in doc["elapsed_seconds"].items() if k.startswith("lambda_")},
            "process_peak_rss_bytes": int(doc["memory"]["ru_maxrss_bytes"]),
            "output_bytes": int(os.path.getsize(r["path"])),
            "projected_100_systems_cpu_core_hours": float(wall * 100.0 / 3600.0),
        })
        print(f"PBP1B_PROFILE condition={cond} wall={wall:.2f}s peak_rss={doc['memory']['ru_maxrss_bytes']}", flush=True)
    projected = float(sum(x["elapsed_seconds_measured"] for x in rows) * 100.0 / 3600.0)
    receipt = {
        "schema": "cmj-pbp1b-profile-receipt-v1",
        "protocol_sha256": C.PROTOCOL_SHA256,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "profile_seed_outside_scoring": PROFILE_SEED,
        "note": "One separate-seed system per condition on a single CPU core; full-grid projection scales each condition profile by 100 systems/condition.",
        "rows": rows,
        "profile_total_wall_seconds": float(time.perf_counter() - t_all),
        "profile_cpu_core_hours": float((time.perf_counter() - t_all) / 3600.0),
        "projected_full_grid_cpu_core_hours": projected,
        "cpu_cap_core_hours": 40.0,
        "cap_projection_ok": bool(projected <= 40.0),
        "max_process_peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
    }
    out_private = os.path.join(C.PRIVATE_ROOT, "profile", "CMJ_PBP1B_PROFILE_RECEIPT.json")
    C.save_json_atomic(out_private, receipt)
    out_public = os.path.join(HERE, "CMJ_PBP1B_PROFILE_RECEIPT.json")
    C.save_json_atomic(out_public, receipt)
    print(json.dumps({"projected_full_grid_cpu_core_hours": projected,
                      "cap_projection_ok": receipt["cap_projection_ok"],
                      "profile_total_wall_seconds": receipt["profile_total_wall_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
