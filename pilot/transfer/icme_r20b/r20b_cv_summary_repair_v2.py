#!/usr/bin/env python3
"""Additive v2 summary repair for R20B-A N3 invariance statistic.

Preserves R20B_CV_RESULTS.json (v1) byte-identically. V1 computed alpha/df range
across all N3 allocations (different participant sets) rather than the frozen
per-allocation seed-invariance statistic. No scoring is repeated; reads existing
private seed checkpoints only.
"""
from __future__ import annotations
import json, pathlib, hashlib, os
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(os.environ.get("ICME_R20B_PRIVATE_ROOT", str(WT.parent / "runs/icme-r20b-internal")))
seeds = list(range(5001, 5031))
aa, dd, pm = [], [], []
for s in seeds:
    with np.load(PRIV / "cv_ckpts" / f"cv_only_seed{s}_F1.npz", allow_pickle=False) as z:
        aa.append(z["alpha_A"][0]); dd.append(z["df_A"][0]); pm.append(z["pm_nmse"][0])
aa = np.stack(aa); dd = np.stack(dd); pm = np.stack(pm)
alpha_range = float(np.max(aa.max(axis=0) - aa.min(axis=0)))
df_range = float(np.max(dd.max(axis=0) - dd.min(axis=0)))
pm_range = float(np.max(pm.max(axis=0) - pm.min(axis=0)))
mean_vals = pm.mean(axis=1)
mean_range = float(mean_vals.max() - mean_vals.min())
hist_diff = float(abs(float(mean_vals.mean()) - 0.9804734458232929))
passed = bool(alpha_range <= 1e-12 and df_range <= 1e-10 and pm_range <= 1e-9 and mean_range <= 1e-9 and hist_diff <= 1e-9)
v1_path = HERE / "R20B_CV_RESULTS.json"
v1_bytes = v1_path.read_bytes()
v1 = json.loads(v1_bytes)
v2 = json.loads(v1_bytes)
v2["schema"] = "icme-r20b-cv-sensitivity-v2"
v2["repair_note"] = {
    "basis": "additive summary-statistic repair; no re-scoring; R20B_CV_RESULTS.json v1 preserved byte-identically",
    "v1_defect": "v1 computed alpha/df range across all 120 N3 allocations pooled (different participant sets), yielding meaningless global alpha range 99990 and df range 37.49",
    "v2_fix": "N3 invariance checked per matched allocation index and per participant across all 30 seeds (predeclared seed-invariance statistic)",
}
v2["new_30_seeds"]["n3_invariance"] = {
    "pass": passed,
    "n3_participant_max_range": pm_range,
    "n3_seed_mean_range": mean_range,
    "n3_alpha_per_allocation_max_seed_range": alpha_range,
    "n3_df_per_allocation_max_seed_range": df_range,
    "abs_diff_vs_historical_mean": hist_diff,
    "tolerance": "per-allocation alpha <=1e-12; per-allocation df <=1e-10; NMSE/mean <=1e-9",
}
v2["penalty_df_distribution"]["alpha_n3_invariant_range"] = alpha_range
v2["penalty_df_distribution"]["df_n3_invariant_range"] = df_range
(HERE / "R20B_CV_RESULTS_V2.json").write_text(json.dumps(v2, indent=2, sort_keys=True) + "\n", encoding="utf-8")
repair = {
    "schema": "icme-r20b-cv-n3-invariance-repair-v1",
    "created_utc": "2026-12-28",
    "v1_file": "R20B_CV_RESULTS.json",
    "v1_sha256": hashlib.sha256(v1_bytes).hexdigest(),
    "v2_file": "R20B_CV_RESULTS_V2.json",
    "v1_incorrect_fields": {
        "n3_alpha_range": v1["new_30_seeds"]["n3_invariance"].get("n3_alpha_range"),
        "n3_df_range": v1["new_30_seeds"]["n3_invariance"].get("n3_df_range"),
        "pass": v1["new_30_seeds"]["n3_invariance"].get("pass"),
    },
    "corrected_seed_invariance": v2["new_30_seeds"]["n3_invariance"],
    "no_rescoring": True,
    "all_seed_preference_and_gain_results_unchanged": True,
}
(HERE / "R20B_CV_N3_INVARIANCE_REPAIR.json").write_text(json.dumps(repair, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(repair["corrected_seed_invariance"], sort_keys=True))
