#!/usr/bin/env python3
"""Aggregate PB-N3C private eval metrics into public-safe results/receipt."""
from __future__ import annotations

import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from pbn3c_data import PBN3C_PRIV  # noqa: E402
from pbn3b_data import CAMPAIGN_SPEC, sha256_file  # noqa: E402


def main():
    seeds = [2027, 2028, 2029]
    rows = []
    private_files = []
    for k in range(4):
        for s in seeds:
            path = os.path.join(PBN3C_PRIV, "metrics", f"eval_rotation{k}_seed{s}.json")
            d = json.load(open(path, encoding="utf-8"))
            private_files.append({"path": path, "sha256": sha256_file(path), "checkpoint_sha256": d["checkpoint_sha256"]})
            for schedule in ("inertial_only", "full_visual"):
                a = d["aggregate"][schedule]
                rows.append({
                    "rotation": k, "evaluation_group": "G" + str(k), "seed": s, "schedule": schedule,
                    "n_eval_participants": a["n_eval_participants"],
                    "participant_mean_macro_f1_19": a["participant_mean_macro_f1_19"],
                    "participant_mean_foreground_macro_f1_18": a["participant_mean_foreground_macro_f1_18"],
                    "participant_mean_ce": a["participant_mean_ce"],
                    "participant_mean_accuracy": a["participant_mean_accuracy"],
                    "participant_mean_visual_reads_per_1000_rows": a["participant_mean_visual_reads_per_1000_rows"],
                })
    summary = []
    for k in range(4):
        for schedule in ("inertial_only", "full_visual"):
            rr = [r for r in rows if r["rotation"] == k and r["schedule"] == schedule]
            out = {"rotation": k, "evaluation_group": "G" + str(k), "schedule": schedule, "seeds": seeds, "n_seeds": len(rr)}
            for metric in ("participant_mean_macro_f1_19", "participant_mean_foreground_macro_f1_18", "participant_mean_ce", "participant_mean_accuracy", "participant_mean_visual_reads_per_1000_rows"):
                vals = np.asarray([r[metric] for r in rr], dtype=np.float64)
                out[metric + "_mean_over_seeds"] = float(vals.mean())
                out[metric + "_std_over_seeds"] = float(vals.std(ddof=0))
                out[metric + "_per_seed"] = [float(x) for x in vals]
            summary.append(out)
    results = {
        "schema": "cmj-pbn3c-results-v1", "stage": "PB-N3C — Temporal backbone",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "campaign_spec_sha256": sha256_file(CAMPAIGN_SPEC),
        "public_privacy": "No per-participant identifiable records, embeddings, logits or weights in public results; only aggregate metrics and private artifact hashes.",
        "seeds": seeds, "rotations": [0, 1, 2, 3], "schedules": ["inertial_only", "full_visual"],
        "per_rotation_schedule_seed_average": summary,
        "per_seed_rows": rows,
        "private_eval_files": private_files,
        "tolerances": {"numpy_atol": 1e-10, "numpy_rtol": 1e-10, "torch_atol": 1e-5, "torch_rtol": 1e-5},
        "status": "COMPLETE",
    }
    with open(os.path.join(HERE, "CMJ_PBN3C_RESULTS.json"), "w") as f:
        json.dump(results, f, indent=2); f.write("\n")
    with open(os.path.join(HERE, "CMJ_PBN3C_RESULTS_TABLE.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print("wrote PB-N3C results", len(rows), "rows")


if __name__ == "__main__":
    main()
