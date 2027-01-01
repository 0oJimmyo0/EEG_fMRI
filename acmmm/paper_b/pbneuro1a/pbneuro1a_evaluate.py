#!/usr/bin/env python3
"""PB-NEURO-1A frozen evaluation: contrasts, transitions, sensitivity, public-safe outputs."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_CMJ0B = _HERE.parent / "cmj0b"
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
if str(_CMJ0B) not in sys.path:
    sys.path.insert(0, str(_CMJ0B))

import pbneuro1a_common as C  # noqa: E402

STAGE_CODES = C.STAGE_CODES
TRANS_METRICS = (
    "transition_epoch_accuracy",
    "stable_interior_accuracy",
    "stable_interior_state_agreement",
    "exact_transition_recall",
    "one_to_one_recall",
    "missed_transition_rate",
    "false_changes_per_hour",
    "signed_delay_mean",
    "signed_delay_median",
    "run1_epoch_recall",
    "run1_exact_preservation",
    "run2_epoch_recall",
    "run2_exact_preservation",
)
COUNT_KEYS = (
    "n_epochs", "hours", "true_transitions", "predicted_changes", "matched_events",
    "missed_events", "false_changes", "exact_correct_transitions",
    "stable_interior_count", "run1_count", "run2_count", "delay_minus1", "delay_0", "delay_plus1",
)
MAIN_METRICS = (
    "primary_subject_macro_f1", "fixed5_subject_macro_f1", "balanced_accuracy", "accuracy", "nll",
    "per_stage_f1_W", "per_stage_f1_N1", "per_stage_f1_N2", "per_stage_f1_N3", "per_stage_f1_R",
) + TRANS_METRICS
SENS_METRICS = (
    "primary_subject_macro_f1", "stable_interior_accuracy", "transition_epoch_accuracy",
    "false_changes_per_hour", "exact_transition_recall", "one_to_one_recall",
)


def per_participant_metrics(probs, labels, offsets, onsets):
    npart = len(offsets) - 1
    pred = np.asarray(probs).argmax(axis=1).astype(np.int64)
    metric_arr = {m: np.full(npart, np.nan, dtype=np.float64) for m in MAIN_METRICS}
    count_arr = {m: np.zeros(npart, dtype=np.float64) for m in COUNT_KEYS}
    for i in range(npart):
        a, b = int(offsets[i]), int(offsets[i + 1])
        y = labels[a:b].astype(np.int64)
        p = pred[a:b]
        pr = probs[a:b]
        on = onsets[a:b]
        bundle = C.subject_metrics_bundle(y, p, pr)
        metric_arr["primary_subject_macro_f1"][i] = bundle["primary_subject_macro_f1"]
        metric_arr["fixed5_subject_macro_f1"][i] = bundle["fixed5_subject_macro_f1"]
        metric_arr["balanced_accuracy"][i] = bundle["balanced_accuracy"]
        metric_arr["accuracy"][i] = bundle["accuracy"]
        metric_arr["nll"][i] = bundle["nll"]
        for c, code in enumerate(STAGE_CODES):
            metric_arr[f"per_stage_f1_{code}"][i] = (
                bundle["per_class_f1"][c] if c in bundle["eligible_classes"] else np.nan)
        tr = C.match_transitions(y, p, on)
        for k in TRANS_METRICS:
            metric_arr[k][i] = float(tr[k]) if tr[k] is not None else np.nan
        for k in COUNT_KEYS:
            count_arr[k][i] = float(tr[k])
    return metric_arr, count_arr


def hard_pred_participant_metrics(pred, probs_for_nll, labels, offsets, onsets, probs=True):
    """Per-participant metrics from given hard predictions (used by sensitivity)."""
    npart = len(offsets) - 1
    out = {m: np.full(npart, np.nan, dtype=np.float64) for m in SENS_METRICS}
    for i in range(npart):
        a, b = int(offsets[i]), int(offsets[i + 1])
        y = labels[a:b].astype(np.int64)
        p = pred[a:b].astype(np.int64)
        bundle = C.subject_metrics_bundle(y, p, probs_for_nll[a:b])
        out["primary_subject_macro_f1"][i] = bundle["primary_subject_macro_f1"]
        tr = C.match_transitions(y, p, onsets[a:b])
        for k in SENS_METRICS[1:]:
            out[k][i] = float(tr[k]) if tr[k] is not None else np.nan
    return out, pred


def bootstrap_ci(vec, boot_idx):
    vec = np.asarray(vec, dtype=np.float64)
    if np.all(np.isnan(vec)):
        return None, None
    if not np.any(np.isnan(vec)):
        draws = vec[boot_idx].mean(axis=1)
    else:
        mask = ~np.isnan(vec)
        vals = np.where(mask, vec, 0.0)
        cnt = mask.astype(np.float64)
        draws = vals[boot_idx].sum(axis=1) / np.maximum(cnt[boot_idx].sum(axis=1), 1.0)
        draws = np.where(cnt[boot_idx].sum(axis=1) > 0, draws, np.nan)
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return float(lo), float(hi)


def summarize_values(run_keys, run_arrays, boot_idx):
    """run_arrays: dict run_key -> (npart,) array. Returns summary over runs/participants."""
    mat = np.stack([run_arrays[r] for r in run_keys], axis=0)  # (15,20)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pmean = np.nanmean(mat, axis=0)
        point = float(np.nanmean(pmean)) if not np.all(np.isnan(pmean)) else None
        lo, hi = bootstrap_ci(pmean, boot_idx)
        seed_vals = {}
        for ps in C.PROBE_SEEDS:
            rows = [i for i, r in enumerate(run_keys) if r[1] == ps]
            sub = mat[rows]
            v = float(np.nanmean(sub)) if not np.all(np.isnan(sub)) else None
            seed_vals[str(ps)] = v
        ckpt_vals = {}
        for ck in C.CHECKPOINT_SEEDS:
            rows = [i for i, r in enumerate(run_keys) if r[0] == ck]
            sub = mat[rows]
            v = float(np.nanmean(sub)) if not np.all(np.isnan(sub)) else None
            ckpt_vals[str(ck)] = v
    finite_seed = [v for v in seed_vals.values() if v is not None]
    finite_ck = [v for v in ckpt_vals.values() if v is not None]
    return {
        "point": point, "ci_low": lo, "ci_high": hi,
        "seed_values": seed_vals, "checkpoint_values": ckpt_vals,
        "seed_min": float(min(finite_seed)) if finite_seed else None,
        "seed_max": float(max(finite_seed)) if finite_seed else None,
        "checkpoint_min": float(min(finite_ck)) if finite_ck else None,
        "checkpoint_max": float(max(finite_ck)) if finite_ck else None,
    }


def summarize_contrast(run_keys, arr_a, arr_b, boot_idx):
    mat = np.stack([arr_a[r] - arr_b[r] for r in run_keys], axis=0)  # (15,20)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pmean = np.nanmean(mat, axis=0)
        point = float(np.nanmean(pmean)) if not np.all(np.isnan(pmean)) else None
        lo, hi = bootstrap_ci(pmean, boot_idx)
        finite_p = pmean[~np.isnan(pmean)]
        pos = int(np.sum(finite_p > 1e-12))
        neg = int(np.sum(finite_p < -1e-12))
        tie = int(np.sum(np.abs(finite_p) <= 1e-12))
        seed_vals = {}
        for ps in C.PROBE_SEEDS:
            rows = [i for i, r in enumerate(run_keys) if r[1] == ps]
            sub = mat[rows]
            seed_vals[str(ps)] = float(np.nanmean(sub)) if not np.all(np.isnan(sub)) else None
        ckpt_vals = {}
        for ck in C.CHECKPOINT_SEEDS:
            rows = [i for i, r in enumerate(run_keys) if r[0] == ck]
            sub = mat[rows]
            ckpt_vals[str(ck)] = float(np.nanmean(sub)) if not np.all(np.isnan(sub)) else None
    finite_seed = [v for v in seed_vals.values() if v is not None]
    finite_ck = [v for v in ckpt_vals.values() if v is not None]
    return {
        "delta": point, "ci_low": lo, "ci_high": hi,
        "positive_participants": pos, "negative_participants": neg, "tie_participants": tie,
        "seed_values": seed_vals, "checkpoint_values": ckpt_vals,
        "seed_min": float(min(finite_seed)) if finite_seed else None,
        "seed_max": float(max(finite_seed)) if finite_seed else None,
        "checkpoint_min": float(min(finite_ck)) if finite_ck else None,
        "checkpoint_max": float(max(finite_ck)) if finite_ck else None,
    }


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


def fcr_from_pred(pred, labels, offsets, onsets):
    vals = []
    for i in range(len(offsets) - 1):
        a, b = int(offsets[i]), int(offsets[i + 1])
        tr = C.match_transitions(labels[a:b], pred[a:b], onsets[a:b])
        vals.append(float(tr["false_changes_per_hour"]))
    return float(np.mean(vals))


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(_HERE / "PB_NEURO1A_PROTOCOL_FROZEN.json"))
    ap.add_argument("--runs-dir", default=str(C.PRIVATE_OUT / "runs"))
    ap.add_argument("--emb-dir", default=str(C.PRIVATE_OUT / "embeddings"))
    args = ap.parse_args()
    t0 = time.time()
    proto = C.verify_protocol(Path(args.protocol))
    ids = C.split_subject_ids()
    offsets_dev = C.load_offsets_and_counts("dev_test", ids["dev_test"])[2]
    offsets_val = C.load_offsets_and_counts("validation", ids["validation"])[2]
    labels_dev = C.load_concat_labels("dev_test", ids["dev_test"]).astype(np.int64)
    labels_val = C.load_concat_labels("validation", ids["validation"]).astype(np.int64)
    onsets_dev = C.load_onsets_concat("dev_test", ids["dev_test"])
    onsets_val = C.load_onsets_concat("validation", ids["validation"])
    disc_any_dev = np.any(C.load_discontinuity_concat("dev_test", ids["dev_test"]) > 0, axis=1).astype(bool)
    disc_any_val = np.any(C.load_discontinuity_concat("validation", ids["validation"]) > 0, axis=1).astype(bool)
    run_keys = [(ck, ps) for ck in C.CHECKPOINT_SEEDS for ps in C.PROBE_SEEDS]
    boot_idx = C.make_bootstrap_indices(n=len(ids["dev_test"]), reps=C.BOOTSTRAP_REPS, seed=C.BOOTSTRAP_SEED)

    # Load selected predictions for all arms/runs.
    preds = {arm: {} for arm in C.ARMS}
    legacy_parity = {}
    for ck in C.CHECKPOINT_SEEDS:
        ck_npz = np.load(Path(args.emb_dir) / f"checkpoint_{ck}.npz")
        lv = C.softmax_np(ck_npz["logits_validation"])
        ld = C.softmax_np(ck_npz["logits_dev_test"])
        archived = np.load(C.CMJ0B_DEV_PREDS, allow_pickle=False)["probs"]
        seed_idx = C.CHECKPOINT_SEEDS.index(ck)
        arch = archived[1, seed_idx, 0, :, :]
        diff = float(np.max(np.abs(ld - arch)))
        am = int(np.sum(ld.argmax(1) != arch.argmax(1)))
        if diff > 2e-5 or am != 0:
            raise RuntimeError(f"legacy parity failed ckpt={ck} diff={diff} argmax={am}")
        legacy_parity[str(ck)] = {"matched_rows": int(ld.shape[0]), "max_abs_diff": diff,
                                  "argmax_mismatch": am, "within_2e-5": bool(diff <= 2e-5)}
        for ps in C.PROBE_SEEDS:
            preds["legacy"][(ck, ps)] = (lv, ld)
            for arm in ("E", "C", "P", "H", "F", "S", "M"):
                p = Path(args.runs_dir) / f"ckpt_{ck}" / f"probe_seed_{ps}" / arm / "predictions.npz"
                z = np.load(p)
                preds[arm][(ck, ps)] = (z["val_probs"].astype(np.float32), z["dev_probs"].astype(np.float32))

    # Main dev metrics per arm/run/participant
    run_metrics = {arm: {} for arm in C.ARMS}
    run_counts = {arm: {} for arm in C.ARMS}
    for arm in C.ARMS:
        for r in run_keys:
            ma, ca = per_participant_metrics(preds[arm][r][1], labels_dev, offsets_dev, onsets_dev)
            run_metrics[arm][r] = ma
            run_counts[arm][r] = ca

    arm_summaries = {arm: {} for arm in C.ARMS}
    for arm in C.ARMS:
        for m in MAIN_METRICS:
            arrs = {r: run_metrics[arm][r][m] for r in run_keys}
            arm_summaries[arm][m] = summarize_values(run_keys, arrs, boot_idx)
    contrasts = {}
    for A, B in C.PLANNED_CONTRASTS:
        key = f"{A}-{B}"
        contrasts[key] = {}
        for m in MAIN_METRICS:
            arr_a = {r: run_metrics[A][r][m] for r in run_keys}
            arr_b = {r: run_metrics[B][r][m] for r in run_keys}
            contrasts[key][m] = summarize_contrast(run_keys, arr_a, arr_b, boot_idx)

    # Transition counts summary (pooled across participants per run, averaged over runs)
    transition_counts = {}
    for arm in C.ARMS:
        transition_counts[arm] = {}
        for k in COUNT_KEYS:
            totals = []
            for r in run_keys:
                totals.append(float(np.sum(run_counts[arm][r][k])))
            transition_counts[arm][k] = {
                "mean_per_run_total": float(np.mean(totals)),
                "min_per_run_total": float(np.min(totals)),
                "max_per_run_total": float(np.max(totals)),
            }

    # Validation-only matched-FCR sensitivity (causal hysteresis grid)
    sensitivity = {arm: {} for arm in C.ARMS}
    sens_run_metrics = {arm: {m: {} for m in SENS_METRICS} for arm in C.ARMS}
    for arm in C.ARMS:
        for r in run_keys:
            ck, ps = r
            vp, dp = preds[arm][r]
            # target = C raw validation false changes per hour for same checkpoint/probe seed
            c_vp = preds["C"][r][0]
            c_raw_pred = C.apply_hysteresis(c_vp, offsets_val, disc_any_val, 0.0)
            target = fcr_from_pred(c_raw_pred, labels_val, offsets_val, onsets_val)
            best_delta = None
            best_diff = None
            best_val_fcr = None
            for delta in C.HYSTERESIS_GRID:
                vpred = C.apply_hysteresis(vp, offsets_val, disc_any_val, float(delta))
                vfcr = fcr_from_pred(vpred, labels_val, offsets_val, onsets_val)
                diff = abs(vfcr - target)
                if best_diff is None or diff < best_diff:
                    best_diff = diff
                    best_delta = float(delta)
                    best_val_fcr = float(vfcr)
            dpred = C.apply_hysteresis(dp, offsets_dev, disc_any_dev, best_delta)
            dm, _ = hard_pred_participant_metrics(dpred, dp, labels_dev, offsets_dev, onsets_dev)
            for m in SENS_METRICS:
                sens_run_metrics[arm][m][r] = dm[m]
            sensitivity[arm][str(r)] = {
                "target_C_validation_false_changes_per_hour": float(target),
                "selected_delta": float(best_delta),
                "selected_validation_false_changes_per_hour": float(best_val_fcr),
                "abs_validation_fcr_mismatch": float(best_diff),
            }
    sens_summary = {arm: {} for arm in C.ARMS}
    for arm in C.ARMS:
        for m in SENS_METRICS:
            sens_summary[arm][m] = summarize_values(run_keys, sens_run_metrics[arm][m], boot_idx)
        deltas = [sensitivity[arm][str(r)]["selected_delta"] for r in run_keys]
        fcr_vals = [sensitivity[arm][str(r)]["selected_validation_false_changes_per_hour"] for r in run_keys]
        mismatches = [sensitivity[arm][str(r)]["abs_validation_fcr_mismatch"] for r in run_keys]
        sens_summary[arm]["validation_selection"] = {
            "mean_selected_delta": float(np.mean(deltas)),
            "mean_selected_validation_fcr": float(np.mean(fcr_vals)),
            "mean_abs_fcr_mismatch": float(np.mean(mismatches)),
            "max_abs_fcr_mismatch": float(np.max(mismatches)),
        }
    sens_contrasts = {}
    for A, B in C.PLANNED_CONTRASTS:
        key = f"{A}-{B}"
        sens_contrasts[key] = {}
        for m in SENS_METRICS:
            aa = {r: sens_run_metrics[A][m][r] for r in run_keys}
            bb = {r: sens_run_metrics[B][m][r] for r in run_keys}
            sens_contrasts[key][m] = summarize_contrast(run_keys, aa, bb, boot_idx)

    # Read selection summary from frozen training public receipt if present
    training_public_path = C.PUBLIC_OUT / "PB_NEURO1A_TRAINING_RECEIPT.json"
    training_public = json.loads(training_public_path.read_text()) if training_public_path.is_file() else None
    protocol_sha = C.sha256_file(Path(args.protocol))
    results = {
        "schema": "pbneuro1a-results-v1",
        "generated_utc": C.utcnow(),
        "protocol_path": "acmmm/paper_b/pbneuro1a/PB_NEURO1A_PROTOCOL_FROZEN.json",
        "protocol_sha256": protocol_sha,
        "base_head": proto.get("base_head"),
        "primary_contrast": "M-S",
        "primary_metric": "primary_subject_macro_f1",
        "dev_participants": 20,
        "dev_epochs": int(labels_dev.shape[0]),
        "evaluation_rows": int(labels_dev.shape[0]),
        "checkpoint_seeds": list(C.CHECKPOINT_SEEDS),
        "probe_seeds": list(C.PROBE_SEEDS),
        "n_paired_runs": len(run_keys),
        "bootstrap": {"seed": C.BOOTSTRAP_SEED, "replicates": C.BOOTSTRAP_REPS,
                      "unit": "participant", "averaging": "within-participant seed and checkpoint mean",
                      "paired": True, "shared_indices_across_arms_contrasts_metrics": True},
        "planned_contrasts": [f"{a}-{b}" for a, b in C.PLANNED_CONTRASTS],
        "arms": arm_summaries,
        "contrasts": contrasts,
        "transition_counts": transition_counts,
        "sensitivity_matched_fcr": {
            "rule": "causal hysteresis on probabilities with validation-selected delta grid matching C raw validation false_changes_per_hour per checkpoint/probe_seed; same delta applied to dev",
            "hysteresis_grid": list(C.HYSTERESIS_GRID),
            "arms": sens_summary, "contrasts": sens_contrasts,
        },
        "legacy_source_parity": legacy_parity,
        "training_selection_summary": None if training_public is None else {
            k: training_public.get(k) for k in
            ("training_config", "param_counts", "selected_epoch_summary_by_arm", "best_val_f1_mean_by_arm", "P_rule", "selection_rule")
        },
        "metric_definitions": {
            "primary_subject_macro_f1": "legacy CMJ-0B subject-macro F1 over classes present in true labels; participant-mean",
            "fixed5_subject_macro_f1": "legacy fixed-five class F1; participant-mean",
            "nll": "mean negative log-likelihood of true label, participant-mean",
            "per_stage_f1_X": "per-participant binary F1 for stage X averaged over participants with X truly present",
            "stable_interior_accuracy": "accuracy on t in [1,n-2] with y[t-1]=y[t]=y[t+1] and contiguous onsets",
            "transition_epoch_accuracy": "accuracy on first epoch after true stage change (y[t]!=y[t-1], contiguous)",
            "exact_transition_recall": "true transitions with predicted change at exact t and correct destination / true transitions",
            "one_to_one_recall": "one-to-one matched true transitions within +/-1 epoch with correct destination / true transitions",
            "missed_transition_rate": "1 - one_to_one_recall",
            "false_changes_per_hour": "unmatched predicted changes per hour, participant-mean",
            "signed_delay_mean": "mean(predicted change epoch - true transition epoch) among one-to-one matches",
            "runK_epoch_recall": "epoch recall over true stage runs of length K (K=1,2)",
            "runK_exact_preservation": "fraction of true stage runs of length K with all epochs correct",
        },
    }
    public_results = clean_json(results)
    (C.PUBLIC_OUT / "PB_NEURO1A_RESULTS.json").write_text(json.dumps(public_results, indent=2, sort_keys=True))

    # Comparison CSV
    comp_rows = []
    for arm in C.ARMS:
        for m in MAIN_METRICS:
            s = arm_summaries[arm][m]
            comp_rows.append({
                "row_type": "arm", "arm_a": arm, "arm_b": "", "metric": m,
                "point": s["point"], "ci_low": s["ci_low"], "ci_high": s["ci_high"],
                "seed_min": s["seed_min"], "seed_max": s["seed_max"],
                "checkpoint_min": s["checkpoint_min"], "checkpoint_max": s["checkpoint_max"],
                "positive_participants": "", "negative_participants": "", "tie_participants": "",
            })
    for A, B in C.PLANNED_CONTRASTS:
        key = f"{A}-{B}"
        for m in MAIN_METRICS:
            s = contrasts[key][m]
            comp_rows.append({
                "row_type": "contrast", "arm_a": A, "arm_b": B, "metric": m,
                "point": s["delta"], "ci_low": s["ci_low"], "ci_high": s["ci_high"],
                "seed_min": s["seed_min"], "seed_max": s["seed_max"],
                "checkpoint_min": s["checkpoint_min"], "checkpoint_max": s["checkpoint_max"],
                "positive_participants": s["positive_participants"],
                "negative_participants": s["negative_participants"],
                "tie_participants": s["tie_participants"],
            })
    comp_fields = ["row_type", "arm_a", "arm_b", "metric", "point", "ci_low", "ci_high",
                   "seed_min", "seed_max", "checkpoint_min", "checkpoint_max",
                   "positive_participants", "negative_participants", "tie_participants"]
    write_csv(C.PUBLIC_OUT / "PB_NEURO1A_COMPARISON_TABLE.csv", comp_rows, comp_fields)

    # Transition table (arms/contrasts for transition metrics + arm counts)
    trans_rows = []
    for arm in C.ARMS:
        for m in TRANS_METRICS:
            s = arm_summaries[arm][m]
            trans_rows.append({"row_type": "arm", "arm_a": arm, "arm_b": "", "metric": m,
                               "point": s["point"], "ci_low": s["ci_low"], "ci_high": s["ci_high"],
                               "positive_participants": "", "negative_participants": "", "tie_participants": ""})
        for k in COUNT_KEYS:
            trans_rows.append({"row_type": "count", "arm_a": arm, "arm_b": "", "metric": k,
                               "point": transition_counts[arm][k]["mean_per_run_total"],
                               "ci_low": "", "ci_high": "",
                               "positive_participants": "", "negative_participants": "", "tie_participants": ""})
    for A, B in C.PLANNED_CONTRASTS:
        key = f"{A}-{B}"
        for m in TRANS_METRICS:
            s = contrasts[key][m]
            trans_rows.append({"row_type": "contrast", "arm_a": A, "arm_b": B, "metric": m,
                               "point": s["delta"], "ci_low": s["ci_low"], "ci_high": s["ci_high"],
                               "positive_participants": s["positive_participants"],
                               "negative_participants": s["negative_participants"],
                               "tie_participants": s["tie_participants"]})
    write_csv(C.PUBLIC_OUT / "PB_NEURO1A_TRANSITION_TABLE.csv", trans_rows,
              ["row_type", "arm_a", "arm_b", "metric", "point", "ci_low", "ci_high",
               "positive_participants", "negative_participants", "tie_participants"])

    # Private evaluation receipt (private participant-level audit detail)
    private_receipt = {
        "schema": "pbneuro1a-evaluation-private-receipt-v1",
        "protocol_sha256": protocol_sha,
        "participant_ids_dev": ids["dev_test"],
        "run_keys": [list(r) for r in run_keys],
        "legacy_source_parity": legacy_parity,
        "sensitivity_per_run": sensitivity,
        "participant_primary_f1_and_nll": {
            arm: {f"{ck}_{ps}": {
                "primary_subject_macro_f1": [None if np.isnan(v) else float(v) for v in run_metrics[arm][(ck, ps)]["primary_subject_macro_f1"]],
                "nll": [None if np.isnan(v) else float(v) for v in run_metrics[arm][(ck, ps)]["nll"]],
            } for ck, ps in run_keys} for arm in C.ARMS
        },
        "elapsed_eval_s": float(time.time() - t0),
    }
    (C.PRIVATE_OUT / "receipts").mkdir(parents=True, exist_ok=True)
    (C.PRIVATE_OUT / "receipts" / "evaluation_private_receipt.json").write_text(json.dumps(clean_json(private_receipt), indent=2))
    print(json.dumps({"status": "EVALUATION_COMPLETE", "elapsed_s": float(time.time() - t0),
                      "primary_M_minus_S": contrasts["M-S"]["primary_subject_macro_f1"]}, indent=2))


if __name__ == "__main__":
    main()
