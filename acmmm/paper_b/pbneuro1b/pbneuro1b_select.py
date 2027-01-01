#!/usr/bin/env python3
"""PB-NEURO-1B validation-only selection: strongest new causal baseline and common FCR operating targets."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import pbneuro1b_common as B  # noqa: E402
import pbneuro1a_common as A  # noqa: E402


def curve_for_probs(probs, labels, offsets, onsets, disc_any, deltas):
    pred_grid = B.hysteresis_grid_predictions(probs, offsets, disc_any, deltas)  # (D,N)
    npart = len(offsets) - 1
    curves = np.zeros((len(deltas), npart), dtype=np.float64)
    for i in range(npart):
        a, b = int(offsets[i]), int(offsets[i + 1])
        y = labels[a:b]
        on = onsets[a:b]
        for d in range(len(deltas)):
            curves[d, i] = B.fcr_fast_from_pred(y, pred_grid[d, a:b], on)
    return curves.mean(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(_HERE / "PB_NEURO1B_PROTOCOL_FROZEN.json"))
    args = ap.parse_args()
    t0 = time.time()
    B.verify_protocol_1b(Path(args.protocol))
    ids = A.split_subject_ids()
    offsets = A.load_offsets_and_counts("validation", ids["validation"])[2]
    labels = A.load_concat_labels("validation", ids["validation"]).astype(np.int64)
    onsets = A.load_onsets_concat("validation", ids["validation"])
    disc_any = np.any(A.load_discontinuity_concat("validation", ids["validation"]) > 0, axis=1).astype(bool)
    run_keys = [(ck, ps) for ck in B.CHECKPOINT_SEEDS for ps in B.PROBE_SEEDS]
    boot = A.make_bootstrap_indices(n=20, reps=50, seed=B.BOOTSTRAP_SEED)  # not used for selection scores
    # --- Strongest new causal baseline by validation primary subject-macro F1 ---
    val_scores = {}
    for arm in B.NEW_ALL_ARMS:
        run_vals = []
        for ck, ps in run_keys:
            probs = B.load_probs_for_arm(arm, ck, ps, "validation")
            pred = probs.argmax(1).astype(np.int64)
            pv = []
            for i in range(len(offsets) - 1):
                a, b = int(offsets[i]), int(offsets[i + 1])
                pv.append(A.subject_metrics_bundle(labels[a:b], pred[a:b], probs[a:b])["primary_subject_macro_f1"])
            run_vals.append(float(np.mean(pv)))
        val_scores[arm] = float(np.mean(run_vals))
    eligible = list(B.NEW_BASELINE_ARMS)
    selected_baseline = None
    best_score = -1.0
    for arm in eligible:
        if val_scores[arm] > best_score:
            best_score = val_scores[arm]
            selected_baseline = arm
    # --- Validation hysteresis operating curves for principal arms ---
    arm_names = list(B.PRINCIPAL_ARMS)
    deltas = np.asarray(B.HYSTERESIS_GRID, dtype=np.float64)
    nA = len(arm_names); nR = len(run_keys); nD = len(deltas)
    val_curves = np.zeros((nA, nR, nD), dtype=np.float64)
    for ai, arm in enumerate(arm_names):
        ta = time.time()
        for ri, (ck, ps) in enumerate(run_keys):
            probs = B.load_probs_for_arm(arm, ck, ps, "validation")
            val_curves[ai, ri] = curve_for_probs(probs, labels, offsets, onsets, disc_any, deltas)
        print(f"[select curves {arm}] elapsed={time.time()-ta:.1f}s", flush=True)
    arm_level = val_curves.mean(axis=1)  # (A,D)
    arm_min = arm_level.min(axis=1)
    arm_max = arm_level.max(axis=1)
    L = float(np.max(arm_min))
    U = float(np.min(arm_max))
    common_attainable = bool(L <= U)
    targets = []
    retained = []
    if common_attainable:
        candidates = np.linspace(L, U, 81)
        for cand in candidates:
            if all(float(np.min(np.abs(arm_level[ai] - cand))) <= B.OPERATING_TARGET_TOL for ai in range(nA)):
                retained.append(float(cand))
        if retained:
            if len(retained) <= B.OPERATING_MAX_TARGETS:
                targets = retained
            else:
                idxs = np.unique(np.round(np.linspace(0, len(retained) - 1, B.OPERATING_MAX_TARGETS)).astype(int))
                targets = [float(retained[i]) for i in idxs]
        else:
            idxs = np.unique(np.round(np.linspace(0, len(candidates) - 1, B.OPERATING_MAX_TARGETS)).astype(int))
            targets = [float(candidates[i]) for i in idxs]
    targets = np.asarray(targets, dtype=np.float64)
    nT = len(targets)
    selected_delta_idx = np.zeros((nA, nR, nT), dtype=np.int16)
    selected_delta_val = np.zeros((nA, nR, nT), dtype=np.float64)
    val_residual = np.zeros((nA, nR, nT), dtype=np.float64)
    for ai in range(nA):
        for ri in range(nR):
            for ti, tgt in enumerate(targets):
                resid = np.abs(val_curves[ai, ri] - tgt)
                di = int(np.argmin(resid))
                selected_delta_idx[ai, ri, ti] = di
                selected_delta_val[ai, ri, ti] = float(deltas[di])
                val_residual[ai, ri, ti] = float(resid[di])
    # public per-arm/target selection summary
    per_arm_target = {}
    for ai, arm in enumerate(arm_names):
        per_arm_target[arm] = []
        for ti, tgt in enumerate(targets):
            res = val_residual[ai, :, ti]
            per_arm_target[arm].append({
                "target": float(tgt),
                "mean_validation_residual": float(np.mean(res)),
                "max_validation_residual": float(np.max(res)),
                "coverage_within_tol": float(np.mean(res <= B.OPERATING_TARGET_TOL)),
                "mean_selected_delta": float(np.mean(selected_delta_val[ai, :, ti])),
            })
    public = {
        "schema": "pbneuro1b-selection-v1",
        "generated_utc": B.utcnow(),
        "protocol_sha256": B.sha256_file(Path(args.protocol)),
        "validation_only": True,
        "dev_labels_or_predictions_used": False,
        "strongest_new_causal_baseline": {
            "eligible_arms": eligible,
            "selection_metric": "mean validation primary participant-macro F1 across 15 runs x 20 validation participants",
            "tie_rule": "predeclared order GRU,TCN,Attention,Markov",
            "validation_scores": val_scores,
            "selected_arm": selected_baseline,
            "mlp_control_score_separate": val_scores.get("MLP"),
        },
        "operating_targets": {
            "principal_arms": arm_names,
            "hysteresis_grid": deltas.tolist(),
            "target_tolerance_changes_per_hour": B.OPERATING_TARGET_TOL,
            "overlap_L": L,
            "overlap_U": U,
            "overlap_nonempty": common_attainable,
            "candidate_grid_points": 81,
            "retained_common_attainable_count": len(retained),
            "targets": targets.tolist(),
            "selection_rule": "targets evenly spaced over retained common attainable validation candidates; per arm/run nearest validation FCR grid point with tie to smaller delta",
            "validation_curves_arm_delta_mean_over_runs": {arm_names[ai]: arm_level[ai].tolist() for ai in range(nA)},
            "per_arm_target_validation": per_arm_target,
        },
        "elapsed_s": float(time.time() - t0),
    }
    (B.PUBLIC_OUT / "PB_NEURO1B_SELECTION.json").write_text(json.dumps(public, indent=2))
    (B.PRIVATE_OUT / "selection").mkdir(parents=True, exist_ok=True)
    np.savez(B.PRIVATE_OUT / "selection" / "selection_private.npz",
             arm_names=np.asarray(arm_names, dtype="U16"),
             run_keys=np.asarray([f"{ck}_{ps}" for ck, ps in run_keys], dtype="U16"),
             deltas_grid=deltas, val_curves=val_curves, arm_level_curves=arm_level,
             targets=targets, selected_delta_idx=selected_delta_idx,
             selected_delta_val=selected_delta_val, val_residual=val_residual)
    (B.PRIVATE_OUT / "receipts" / "selection_receipt.json").write_text(json.dumps(public, indent=2))
    print(json.dumps({"status": "SELECTION_COMPLETE", "selected_baseline": selected_baseline,
                      "targets": targets.tolist(), "overlap": [L, U],
                      "retained": len(retained), "elapsed_s": public["elapsed_s"]}, indent=2))


if __name__ == "__main__":
    main()
