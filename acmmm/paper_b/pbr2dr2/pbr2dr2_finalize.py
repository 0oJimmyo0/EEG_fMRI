#!/usr/bin/env python3
"""PB-R2D-R2 finalize: merge 54 untouched qualified + 14 refined cells, report complete contrasts."""
from __future__ import annotations

import csv
import glob
import json
import os
import sys
import time

import numpy as np

REPO_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion"
PUBLIC_ROOT = os.path.join(REPO_ROOT, "acmmm", "paper_b")
STAGE_PUBLIC = os.path.join(PUBLIC_ROOT, "pbr2dr2")
PAPER_B_PRIVATE = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
PBR2DR_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr2dr")
PBR2DR2_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr2dr2")
PARTICIPANTS = [f"sbj_{i}" for i in range(1, 18)]
CONDITIONS = ["3m_uniform", "10m_uniform"]
TEACHERS = ["native", "pca16_standardized"]
ARMS = ["P", "P-HIST", "P-STRONG", "P-SMOOTH", "SS", "MIX", "NULL-MIX", "BARY", "BARY-MIX"]
METRICS = [
    "macro_f1", "restricted_macro_f1", "pairwise_auroc", "balanced_accuracy",
    "restricted_balanced_accuracy", "accuracy", "background_recall", "nll",
    "restricted_nll", "brier", "foreground_vs_background_auroc",
    "foreground_vs_background_auprc", "nll_unclipped", "nll_floor_diff",
]
BOOTSTRAP_DRAWS = 10000
SHARED_BOOTSTRAP_BASE = 20261248


def _load(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def _boot(diffs, idx):
    arr = np.asarray(diffs, dtype=np.float64)
    bm = np.mean(arr[idx], axis=1)
    lo, hi = np.quantile(bm, [0.025, 0.975])
    return {"mean": float(np.mean(arr)), "ci95_low": float(lo), "ci95_high": float(hi),
            "n_negative": int(np.sum(arr < 0.0)), "n_positive": int(np.sum(arr > 0.0))}


def main():
    t0 = time.perf_counter()
    refined = {}
    for pth in sorted(glob.glob(os.path.join(PBR2DR2_PRIVATE, "cells", "rot*.json"))):
        obj = _load(pth)
        refined[(obj["rotation"], obj["condition_key"], obj["teacher_representation"])] = obj

    # Load all 17 PB-R2D-R rotations, overlay refined BARY/BARY-MIX only where improved=True
    p_vals = {}
    n_qual_total = 0; n_changed = 0; n_now_qual = 0
    unresolved_rows = []
    for r in range(17):
        ro = _load(os.path.join(PBR2DR_PRIVATE, "real", f"rot{r}.json"))
        for pr in ro["projections"]:
            key3 = (r, pr["condition_key"], pr["teacher_representation"])
            if key3 in refined:
                rf = refined[key3]
                if rf["qualified"]:
                    n_qual_total += 1
                    n_now_qual += 1
                else:
                    unresolved_rows.append({
                        "rotation": r, "condition": pr["condition_key"], "teacher": pr["teacher_representation"],
                        "old_gap": rf["old_gap_dual_signed"],
                        "new_gap": rf["new_rec"]["gap_dual_signed"],
                        "rel_gap": rf["new_rec"]["rel_gap"],
                        "obj_final": rf["new_rec"]["obj_final"],
                        "R_row_sum_max_resid": rf["new_rec"]["R_row_sum_max_resid"],
                        "weighted_centroid_err_ub": rf["weighted_centroid_err_ub"],
                    })
                if rf["improved"]:
                    n_changed += 1
            else:
                if pr["qualified"]:
                    n_qual_total += 1

        for cell in ro["cells"]:
            cond = cell["condition_key"]; trep = cell["teacher_representation"]; arm = cell["arm"]
            key3 = (r, cond, trep)
            mp = cell["metrics_by_participant"]
            if key3 in refined and refined[key3]["improved"] and arm in ("BARY", "BARY-MIX"):
                mp = refined[key3]["metrics_update"][arm]["metrics_by_participant"]
            ck = (cond, trep, arm)
            p_vals.setdefault(ck, {p: {m: [] for m in METRICS} for p in PARTICIPANTS})
            for p, met in mp.items():
                for m in METRICS:
                    p_vals[ck][p][m].append(float(met[m]))

    p_means = {k: {p: {m: float(np.mean(pm[p][m])) for m in METRICS} for p in PARTICIPANTS} for k, pm in p_vals.items()}
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SHARED_BOOTSTRAP_BASE])))
    idx = rng.integers(0, 17, size=(BOOTSTRAP_DRAWS, 17), dtype=np.int64)

    # Complete BARY-MIX contrasts vs P and P-HIST (and all other baselines)
    barymix_contrasts = []
    for cond in CONDITIONS:
        for trep in TEACHERS:
            for ref in ("P", "P-HIST", "P-STRONG", "P-SMOOTH", "NULL-MIX", "MIX"):
                entry = {"condition_key": cond, "teacher_representation": trep, "arm": "BARY-MIX", "reference": ref, "metrics": {}}
                for m in METRICS:
                    diffs = np.asarray([p_means[(cond, trep, "BARY-MIX")][p][m] - p_means[(cond, trep, ref)][p][m] for p in PARTICIPANTS])
                    entry["metrics"][m] = _boot(diffs, idx)
                barymix_contrasts.append(entry)

    # Write unresolved CSV
    csv_p = os.path.join(PUBLIC_ROOT, "CMJ_PBR2DR2_UNRESOLVED_TABLE.csv")
    with open(csv_p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rotation", "condition", "teacher", "old_gap", "new_gap", "rel_gap", "obj_final", "R_row_sum_max_resid", "weighted_centroid_err_ub"])
        for u in unresolved_rows:
            w.writerow([u["rotation"], u["condition"], u["teacher"], f"{u['old_gap']:.3e}", f"{u['new_gap']:.3e}", f"{u['rel_gap']:.3e}", f"{u['obj_final']:.6f}", f"{u['R_row_sum_max_resid']:.2e}", f"{u['weighted_centroid_err_ub']:.3e}"])

    r2c_v = _load(os.path.join(STAGE_PUBLIC, "CMJ_PBR2DR2_R2C_1360_INDEP_VERIFY.json"))
    out = {
        "schema": "pbr2dr2-final-results-v1",
        "r2c_1360_verification": r2c_v,
        "projections": {
            "n_total": 68,
            "n_previously_qualified_reused": 54,
            "n_refined_attempted": len(refined),
            "n_newly_qualified": n_now_qual,
            "n_qualified_final": n_qual_total,
            "n_unresolved_final": len(unresolved_rows),
            "n_improved_and_recomputed": n_changed,
        },
        "unresolved_cells": unresolved_rows,
        "barymix_contrasts": barymix_contrasts,
        "wall_s": time.perf_counter() - t0,
    }
    out_p = os.path.join(PUBLIC_ROOT, "CMJ_PBR2DR2_FINAL_RESULTS.json")
    tmp = out_p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, allow_nan=False)
    os.replace(tmp, out_p)
    print(f"PBR2DR2_FINALIZE r2c_pass={r2c_v['passed']} qual={n_qual_total}/68 newly_qual={n_now_qual} unresolved={len(unresolved_rows)} changed={n_changed}", flush=True)


if __name__ == "__main__":
    main()
