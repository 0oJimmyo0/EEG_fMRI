#!/usr/bin/env python3
"""Aggregate PB-N3D baselines and freeze reference policy params before PB-N4."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
PBN3D_PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxGlore/eeg-fmri/.work/acmmm-robust-fusion/../.."  # unused placeholder


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    priv = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn3d"
    ref_entries = {}
    rows = []
    agg_rows = []
    private_files = []
    for k in range(4):
        for s in (2027, 2028, 2029):
            p = os.path.join(priv, "metrics", f"baselines_rotation{k}_seed{s}.json")
            d = json.load(open(p, encoding="utf-8"))
            private_files.append({"path": p, "sha256": sha(p), "checkpoint_sha256": d["checkpoint_sha256"]})
            for K in (2, 3, 5, 10):
                b = d["budgets"][str(K)]
                rp = b["reference_params"]
                key = f"rotation{k}_seed{s}_K{K}"
                ref_entries[key] = {
                    "rotation": k, "seed": s, "K": K,
                    "policy_fit_group": rp["policy_fit_group"],
                    "signal_threshold_policyfit_q75": rp["signal_threshold_policyfit_q75"],
                    "entropy_threshold_policyfit_q75": rp["entropy_threshold_policyfit_q75"],
                    "fixed_offset_policyfit_ce": rp["fixed_offset_policyfit_ce"],
                    "reference_offset": rp["reference_offset"],
                    "uniform_random_offsets_10_replicates": rp["uniform_random_offsets_10_replicates"],
                }
                arms = b["arms"]
                eval_ids = d["evaluation_group"]
                arm_names = [f"fixed_periodic_offset_{r}" for r in range(K)] + ["optimized_periodic_offset"] + [f"uniform_random_offset_rep{r:02d}" for r in range(10)] + ["signal_change_heuristic", "entropy_heuristic"]
                for arm in arm_names:
                    if arm not in arms:
                        continue
                    mets = [arms[arm][p] for p in eval_ids]
                    row = {
                        "rotation": k, "seed": s, "K": K, "arm": arm,
                        "n_eval_participants": len(mets),
                        "participant_mean_macro_f1_19": float(np.mean([m["macro_f1_19"] for m in mets])),
                        "participant_mean_foreground_macro_f1_18": float(np.mean([m["foreground_macro_f1_18"] for m in mets])),
                        "participant_mean_ce": float(np.mean([m["ce"] for m in mets])),
                        "participant_mean_accuracy": float(np.mean([m["accuracy"] for m in mets])),
                        "participant_mean_visual_count": float(np.mean([m["visual_count"] for m in mets])),
                        "participant_mean_visual_reads_per_1000_rows": float(np.mean([m["visual_reads_per_1000_rows"] for m in mets])),
                        "participant_mean_visual_acquisition_rate": float(np.mean([m["visual_acquisition_rate"] for m in mets])),
                        "mean_controller_decision_steps": float(np.mean([m["controller_overhead"].get("decision_steps", 0) for m in mets])),
                        "mean_controller_candidate_forward_evals": float(np.mean([m["controller_overhead"].get("candidate_forward_evals", 0) for m in mets])),
                        "mean_controller_entropy_probes": float(np.mean([m["controller_overhead"].get("entropy_probes", 0) for m in mets])),
                        "mean_controller_rows_scanned": float(np.mean([m["controller_overhead"].get("rows_scanned", 0) for m in mets])),
                        "mean_controller_wall_seconds": float(np.mean([m["controller_overhead"].get("wall_seconds", 0.0) for m in mets])),
                    }
                    if not arm.startswith("uniform_random_offset_rep"):
                        rows.append(row)
                    agg_rows.append(row)
                # Aggregate uniform random over replicates within participant first, then participant mean.
                rep_arms = [f"uniform_random_offset_rep{r:02d}" for r in range(10)]
                per_p = []
                for p in eval_ids:
                    ms = [arms[arm][p] for arm in rep_arms]
                    per_p.append({
                        "macro_f1_19": float(np.mean([m["macro_f1_19"] for m in ms])),
                        "foreground_macro_f1_18": float(np.mean([m["foreground_macro_f1_18"] for m in ms])),
                        "ce": float(np.mean([m["ce"] for m in ms])),
                        "accuracy": float(np.mean([m["accuracy"] for m in ms])),
                        "visual_count": float(np.mean([m["visual_count"] for m in ms])),
                        "visual_reads_per_1000_rows": float(np.mean([m["visual_reads_per_1000_rows"] for m in ms])),
                        "visual_acquisition_rate": float(np.mean([m["visual_acquisition_rate"] for m in ms])),
                        "decision_steps": float(np.mean([arms[arm][p]["controller_overhead"].get("decision_steps", 0) for arm in rep_arms])),
                    })
                rows.append({
                    "rotation": k, "seed": s, "K": K, "arm": "uniform_random_offset",
                    "n_eval_participants": len(eval_ids),
                    "participant_mean_macro_f1_19": float(np.mean([x["macro_f1_19"] for x in per_p])),
                    "participant_mean_foreground_macro_f1_18": float(np.mean([x["foreground_macro_f1_18"] for x in per_p])),
                    "participant_mean_ce": float(np.mean([x["ce"] for x in per_p])),
                    "participant_mean_accuracy": float(np.mean([x["accuracy"] for x in per_p])),
                    "participant_mean_visual_count": float(np.mean([x["visual_count"] for x in per_p])),
                    "participant_mean_visual_reads_per_1000_rows": float(np.mean([x["visual_reads_per_1000_rows"] for x in per_p])),
                    "participant_mean_visual_acquisition_rate": float(np.mean([x["visual_acquisition_rate"] for x in per_p])),
                    "mean_controller_decision_steps": float(np.mean([x["decision_steps"] for x in per_p])),
                    "mean_controller_candidate_forward_evals": 0.0,
                    "mean_controller_entropy_probes": 0.0,
                    "mean_controller_rows_scanned": 0.0,
                    "mean_controller_wall_seconds": 0.0,
                })
    ref_doc = {
        "schema": "cmj-pbn3d-reference-policy-params-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "frozen_before_pbn4": True,
        "entries": ref_entries,
    }
    priv_ref = os.path.join(priv, "reference_policy_params.json")
    with open(priv_ref, "w") as f:
        json.dump(ref_doc, f, indent=2); f.write("\n")
    pub_ref = {k: v for k, v in ref_doc.items()}
    pub_ref["reference_policy_params_private_sha256"] = sha(priv_ref)
    with open(os.path.join(HERE, "CMJ_PBN3D_REFERENCE_POLICY_PARAMS.json"), "w") as f:
        json.dump(pub_ref, f, indent=2); f.write("\n")
    # Seed-averaged arm summaries per rotation/K.
    arm_summary = []
    for k in range(4):
        for K in (2, 3, 5, 10):
            arm_names = sorted(set(r["arm"] for r in rows if r["rotation"] == k and r["K"] == K))
            for arm in arm_names:
                rr = [r for r in rows if r["rotation"] == k and r["K"] == K and r["arm"] == arm]
                item = {"rotation": k, "evaluation_group": "G" + str(k), "K": K, "arm": arm, "n_seeds": len(rr)}
                for metric in ("participant_mean_macro_f1_19", "participant_mean_foreground_macro_f1_18", "participant_mean_ce", "participant_mean_accuracy", "participant_mean_visual_count", "participant_mean_visual_reads_per_1000_rows", "participant_mean_visual_acquisition_rate"):
                    vals = np.asarray([r[metric] for r in rr], dtype=np.float64)
                    item[metric + "_mean_seed"] = float(vals.mean())
                    item[metric + "_std_seed"] = float(vals.std(ddof=0))
                item["mean_controller_decision_steps"] = float(np.mean([r["mean_controller_decision_steps"] for r in rr]))
                item["mean_controller_candidate_forward_evals"] = float(np.mean([r["mean_controller_candidate_forward_evals"] for r in rr]))
                item["mean_controller_entropy_probes"] = float(np.mean([r["mean_controller_entropy_probes"] for r in rr]))
                item["mean_controller_rows_scanned"] = float(np.mean([r["mean_controller_rows_scanned"] for r in rr]))
                arm_summary.append(item)
    results = {
        "schema": "cmj-pbn3d-results-v1", "stage": "PB-N3D — Matched-budget baselines",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seeds": [2027, 2028, 2029], "budgets_K": [2, 3, 5, 10],
        "public_privacy": "Aggregate metrics only; no identifiable per-participant records in public results; per-participant confusion matrices/recalls stored privately.",
        "reference_policy_params_sha256": sha(priv_ref),
        "per_seed_arm_rows": rows,
        "per_rotation_K_arm_seed_average": arm_summary,
        "private_eval_files": private_files,
        "status": "COMPLETE",
    }
    with open(os.path.join(HERE, "CMJ_PBN3D_RESULTS.json"), "w") as f:
        json.dump(results, f, indent=2); f.write("\n")
    with open(os.path.join(HERE, "CMJ_PBN3D_RESULTS_TABLE.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(arm_summary[0].keys()))
        w.writeheader(); w.writerows(arm_summary)
    print("wrote PB-N3D results arms", len(arm_summary), "rows", len(rows), "ref entries", len(ref_entries))


if __name__ == "__main__":
    main()
