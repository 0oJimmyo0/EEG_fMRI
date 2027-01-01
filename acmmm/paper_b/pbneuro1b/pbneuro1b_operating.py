#!/usr/bin/env python3
"""PB-NEURO-1B Task 4 dev operating-point evaluation (settings frozen on validation)."""
from __future__ import annotations

import argparse
import csv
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


def clean_json(obj):
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (np.isnan(v) or np.isinf(v)) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(_HERE / "PB_NEURO1B_PROTOCOL_FROZEN.json"))
    args = ap.parse_args()
    t0 = time.time()
    B.verify_protocol_1b(Path(args.protocol))
    ids = A.split_subject_ids()
    offsets = A.load_offsets_and_counts("dev_test", ids["dev_test"])[2]
    labels = A.load_concat_labels("dev_test", ids["dev_test"]).astype(np.int64)
    onsets = A.load_onsets_concat("dev_test", ids["dev_test"])
    disc_any = np.any(A.load_discontinuity_concat("dev_test", ids["dev_test"]) > 0, axis=1).astype(bool)
    run_keys = [(ck, ps) for ck in B.CHECKPOINT_SEEDS for ps in B.PROBE_SEEDS]
    sel = np.load(B.PRIVATE_OUT / "selection" / "selection_private.npz")
    arm_names = [str(x) for x in sel["arm_names"]]
    targets = sel["targets"].astype(np.float64)
    deltas_grid = sel["deltas_grid"].astype(np.float64)
    selected_delta_idx = sel["selected_delta_idx"]
    selected_delta_val = sel["selected_delta_val"]
    val_residual = sel["val_residual"]
    boot_idx = A.make_bootstrap_indices(n=len(ids["dev_test"]), reps=B.BOOTSTRAP_REPS, seed=B.BOOTSTRAP_SEED)
    nA, nR, nT = selected_delta_idx.shape
    metric_arrays = {}
    count_arrays = {}
    decomp_totals = {}
    pair_keys = [f"{a}->{b}" for a in B.STAGE_CODES for b in B.STAGE_CODES]
    for ai, arm in enumerate(arm_names):
        ta = time.time()
        for ri, (ck, ps) in enumerate(run_keys):
            probs = B.load_probs_for_arm(arm, ck, ps, "dev_test")
            pred_grid = B.hysteresis_grid_predictions(probs, offsets, disc_any, B.HYSTERESIS_GRID)
            for ti in range(nT):
                di = int(selected_delta_idx[ai, ri, ti])
                pred = pred_grid[di]
                m, c = B.per_participant_hard_metrics(pred, probs, labels, offsets, onsets)
                key = (arm, ti)
                if key not in metric_arrays:
                    metric_arrays[key] = {mk: {} for mk in B.MAIN_METRICS}
                    count_arrays[key] = {ckm: {} for ckm in B.COUNT_KEYS}
                    decomp_totals[key] = {}
                for mk in B.MAIN_METRICS:
                    metric_arrays[key][mk][(ck, ps)] = m[mk]
                for ckm in B.COUNT_KEYS:
                    count_arrays[key][ckm][(ck, ps)] = c[ckm]
                for i in range(len(offsets) - 1):
                    a, b = int(offsets[i]), int(offsets[i + 1])
                    dec = B.transition_error_decomposition(labels[a:b], pred[a:b], onsets[a:b])
                    for pk, dv in dec.items():
                        agg = decomp_totals[key].setdefault(pk, {"total": 0, "correct": 0,
                                                                  "incorrect_persistence": 0, "other_error": 0})
                        for kk in agg:
                            agg[kk] += int(dv[kk])
        print(f"[operating {arm}] elapsed={time.time()-ta:.1f}s", flush=True)

    op_rows = []
    decomp_rows = []
    result = {
        "schema": "pbneuro1b-operating-results-v1",
        "generated_utc": B.utcnow(),
        "targets": targets.tolist(),
        "hysteresis_grid": deltas_grid.tolist(),
        "target_tolerance_changes_per_hour": B.OPERATING_TARGET_TOL,
        "selection_validation_only": True,
        "op_manual_note": "validation-selected delta per arm/run/target; dev realized FCR and residual reported without claiming exact matching",
        "arms": {},
    }
    metric_fields = ["arm", "target", "metric", "point", "ci_low", "ci_high",
                     "positive_participants", "negative_participants", "tie_participants",
                     "seed_min", "seed_max", "checkpoint_min", "checkpoint_max"]
    for ai, arm in enumerate(arm_names):
        result["arms"][arm] = {}
        for ti, tgt in enumerate(targets):
            key = (arm, ti)
            arm_sum = {}
            for mk in B.MAIN_METRICS:
                s = B.summarize_values(run_keys, metric_arrays[key][mk], boot_idx)
                arm_sum[mk] = s
                op_rows.append({
                    "arm": arm, "target": float(tgt), "metric": mk, "point": s["point"],
                    "ci_low": s["ci_low"], "ci_high": s["ci_high"],
                    "positive_participants": s["positive_participants"],
                    "negative_participants": s["negative_participants"],
                    "tie_participants": s["tie_participants"],
                    "seed_min": s["seed_min"], "seed_max": s["seed_max"],
                    "checkpoint_min": s["checkpoint_min"], "checkpoint_max": s["checkpoint_max"],
                })
            counts = {}
            for ckm in B.COUNT_KEYS:
                tot = [float(np.sum(count_arrays[key][ckm][r])) for r in run_keys]
                counts[ckm] = {"mean_per_run_total": float(np.mean(tot)),
                               "min_per_run_total": float(np.min(tot)),
                               "max_per_run_total": float(np.max(tot))}
            vr = val_residual[ai, :, ti]
            dv = selected_delta_val[ai, :, ti]
            realized_fcr = arm_sum["false_changes_per_hour"]["point"]
            # decomposition overall for stage-change pairs
            trans_correct = trans_persist = trans_other = trans_total = 0
            for pk in pair_keys:
                dvp = decomp_totals[key].get(pk, {"total": 0, "correct": 0, "incorrect_persistence": 0, "other_error": 0})
                mt = dvp["total"] / len(run_keys)
                mc = dvp["correct"] / len(run_keys)
                mp = dvp["incorrect_persistence"] / len(run_keys)
                mo = dvp["other_error"] / len(run_keys)
                rt = (lambda x: (float(x / mt) if mt > 0 else None))
                decomp_rows.append({
                    "arm": arm, "target": float(tgt), "transition_pair": pk,
                    "is_stage_change": not pk.split("->")[0] == pk.split("->")[1],
                    "mean_count_per_run": mt, "mean_correct": mc,
                    "mean_incorrect_persistence": mp, "mean_other_error": mo,
                    "rate_correct": rt(mc), "rate_incorrect_persistence": rt(mp), "rate_other_error": rt(mo),
                })
                aa, bb = pk.split("->")
                if aa != bb:
                    trans_total += dvp["total"]; trans_correct += dvp["correct"]
                    trans_persist += dvp["incorrect_persistence"]; trans_other += dvp["other_error"]
            denom = trans_total if trans_total > 0 else 1
            decomp_overall = {
                "stage_change_epoch_pairs_total_all_runs": int(trans_total),
                "correct_rate": float(trans_correct / denom),
                "incorrect_persistence_rate": float(trans_persist / denom),
                "other_error_rate": float(trans_other / denom),
                "among_errors_incorrect_persistence_fraction": float(trans_persist / (trans_persist + trans_other))
                if (trans_persist + trans_other) > 0 else None,
                "among_errors_other_fraction": float(trans_other / (trans_persist + trans_other))
                if (trans_persist + trans_other) > 0 else None,
            }
            result["arms"][arm][str(float(tgt))] = {
                "target": float(tgt),
                "selected_delta_mean": float(np.mean(dv)),
                "selected_delta_min": float(np.min(dv)),
                "selected_delta_max": float(np.max(dv)),
                "validation_mean_abs_residual": float(np.mean(np.abs(vr))),
                "validation_max_abs_residual": float(np.max(np.abs(vr))),
                "validation_coverage_within_tol": float(np.mean(np.abs(vr) <= B.OPERATING_TARGET_TOL)),
                "dev_realized_fcr": realized_fcr,
                "dev_minus_target": float(realized_fcr - tgt) if realized_fcr is not None else None,
                "dev_abs_residual": float(abs(realized_fcr - tgt)) if realized_fcr is not None else None,
                "dev_coverage_within_tol": bool(realized_fcr is not None and abs(realized_fcr - tgt) <= B.OPERATING_TARGET_TOL),
                "metrics": arm_sum,
                "counts": counts,
                "error_decomposition_overall": decomp_overall,
            }
    (B.PUBLIC_OUT / "PB_NEURO1B_OPERATING_RESULTS.json").write_text(json.dumps(clean_json(result), indent=2))
    write_csv(B.PUBLIC_OUT / "PB_NEURO1B_OPERATING_TABLE.csv", op_rows, metric_fields)
    write_csv(B.PUBLIC_OUT / "PB_NEURO1B_OPERATING_DECOMPOSITION.csv", decomp_rows,
              ["arm", "target", "transition_pair", "is_stage_change", "mean_count_per_run",
               "mean_correct", "mean_incorrect_persistence", "mean_other_error", "rate_correct",
               "rate_incorrect_persistence", "rate_other_error"])
    (B.PRIVATE_OUT / "receipts" / "operating_receipt.json").write_text(json.dumps(clean_json({
        "schema": "pbneuro1b-operating-private-receipt-v1",
        "protocol_sha256": B.sha256_file(Path(args.protocol)),
        "n_arms": len(arm_names), "n_targets": len(targets),
        "elapsed_s": float(time.time() - t0),
    }), indent=2))
    print(json.dumps({"status": "OPERATING_COMPLETE", "n_arms": len(arm_names),
                      "n_targets": len(targets), "elapsed_s": float(time.time() - t0)}, indent=2))


if __name__ == "__main__":
    main()
