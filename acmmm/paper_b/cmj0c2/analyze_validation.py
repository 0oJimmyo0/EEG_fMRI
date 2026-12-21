#!/usr/bin/env python3
"""CMJ-0C2 Task 3b deterministic post-prediction analysis (validation labels read only here).

Computes classification/per-class/collapse metrics, participant-level AUROC/AUPRC, localization, latent/probe
metrics, paired/bootstrap contrasts and frozen P/R/D/L/E/S gate decisions from frozen score artifacts.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_CMJ0B = _HERE.parent / "cmj0b"
for _p in (str(_CMJ0B), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cmj0c2_common as C  # noqa: E402
from extract_embeddings import verify_protocol  # noqa: E402
from cmj0b_access import DEFAULT_CACHE_ROOT, read_labels  # noqa: E402


def softmax(x):
    x = np.asarray(x, dtype=np.float64)
    m = x.max(axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=-1, keepdims=True)


def f1_binary(y_true, y_pred, cls):
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    tp = int(np.sum((y_true == cls) & (y_pred == cls)))
    fp = int(np.sum((y_true != cls) & (y_pred == cls)))
    fn = int(np.sum((y_true == cls) & (y_pred != cls)))
    den = 2 * tp + fp + fn
    return float(2.0 * tp / den) if den > 0 else 0.0


def subj_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1); y_pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    present = sorted(int(c) for c in np.unique(y_true))
    per = [f1_binary(y_true, y_pred, c) for c in range(5)]
    recalls = []
    for c in present:
        den = int(np.sum(y_true == c)); tp = int(np.sum((y_true == c) & (y_pred == c)))
        recalls.append(float(tp / den) if den else 0.0)
    return {
        "primary": float(np.mean([per[c] for c in present])) if present else 0.0,
        "fixed5": float(np.mean(per)),
        "balanced": float(np.mean(recalls)) if recalls else 0.0,
        "accuracy": float(np.mean(y_true == y_pred)),
        "n1": per[1] if 1 in present else None,
        "per_class": per,
    }


def js_divergence(p, q, eps=1e-12):
    p = np.asarray(p, float); q = np.asarray(q, float)
    p = p / max(p.sum(), eps); q = q / max(q.sum(), eps)
    m = 0.5 * (p + q)
    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / np.maximum(b[mask], eps))))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def pred_entropy(probs):
    p = np.clip(np.asarray(probs, float), 1e-12, 1.0)
    return float(np.mean(-np.sum(p * np.log2(p), axis=-1)))


def auroc_auprc(scores_pos, scores_neg):
    sp = np.asarray(scores_pos, dtype=np.float64).reshape(-1)
    sn = np.asarray(scores_neg, dtype=np.float64).reshape(-1)
    y = np.concatenate([np.ones(len(sp)), np.zeros(len(sn))])
    s = np.concatenate([sp, sn])
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]; y_sorted = y[order]
    pos = float(len(sp)); neg = float(len(sn))
    if pos == 0 or neg == 0:
        return 0.0, 0.0
    # Group exact score ties into threshold blocks (deterministic tie handling).
    boundaries = np.flatnonzero(np.diff(s_sorted) != 0) + 1
    starts = np.concatenate([[0], boundaries])
    ends = np.concatenate([boundaries, [len(s_sorted)]])
    tpr = [0.0]; fpr = [0.0]; rec = []; prec = []
    tp = 0.0; fp = 0.0
    for a, b in zip(starts, ends):
        yg = y_sorted[a:b]
        ng = b - a
        gp = float(np.sum(yg == 1))
        tp += gp; fp += float(ng) - gp
        tpr.append(tp / pos); fpr.append(fp / neg)
        rec.append(tp / pos)
        prec.append(tp / (tp + fp) if (tp + fp) > 0 else 1.0)
    tpr = np.asarray(tpr); fpr = np.asarray(fpr)
    auc = float(np.trapezoid(tpr, fpr))
    rec = np.asarray(rec); prec = np.asarray(prec)
    prev = 0.0; acc = 0.0
    for r, pv in zip(rec, prec):
        acc += float(r - prev) * float(pv)
        prev = float(r)
    return auc, float(acc)

def bootstrap_mean_ci(vals, idx):
    vals = np.asarray(vals, dtype=np.float64)
    boot = vals[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975], method="linear")
    return {"point_estimate": float(vals.mean()), "ci_95": [float(lo), float(hi)],
            "bootstrap_replicates": C.BOOTSTRAP_REPLICATES, "bootstrap_seed": C.BOOTSTRAP_SEED,
            "ci_method": "percentile_linear_two_sided", "exploratory": True, "n_participants": int(len(vals))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(_HERE / "CMJ_0C2_PROTOCOL_FROZEN.json"))
    ap.add_argument("--private-root", required=True)
    ap.add_argument("--model-freeze-receipt", default=str(_HERE / "CMJ_0C2_MODEL_FREEZE_RECEIPT.json"))
    ap.add_argument("--score-freeze-receipt", default=str(_HERE / "CMJ_0C2_SCORE_FREEZE_RECEIPT.json"))
    ap.add_argument("--cache-root", default=str(DEFAULT_CACHE_ROOT))
    ap.add_argument("--public-out", default=str(_HERE / "CMJ_0C2_VALIDATION_RESULTS.json"))
    ap.add_argument("--public-csv", default=str(_HERE / "CMJ_0C2_VALIDATION_RESULTS_TABLE.csv"))
    ap.add_argument("--private-out", default=None)
    args = ap.parse_args()
    proto_path = Path(args.protocol); proto = json.loads(proto_path.read_text())
    verify_protocol(proto, proto_path)
    priv = Path(args.private_root).resolve(); eval_dir = priv / "evaluation"
    freeze = json.loads(Path(args.model_freeze_receipt).read_text())
    score_rec = json.loads(Path(args.score_freeze_receipt).read_text())
    if freeze.get("status") != "FROZEN_BEFORE_VALIDATION_SCORING" or score_rec.get("status") != "SCORES_FROZEN_BEFORE_LABELS":
        raise RuntimeError("model/score freeze receipts not valid")
    if score_rec.get("protocol_sha256") != C.sha256_file(proto_path) or score_rec.get("model_freeze_receipt_sha256") != C.sha256_file(Path(args.model_freeze_receipt)):
        raise RuntimeError("score freeze receipt hashes mismatch")
    for fname, info in score_rec["outputs"].items():
        p = eval_dir / fname
        if not p.is_file() or C.sha256_file(p) != info["sha256"]:
            raise RuntimeError(f"frozen score output hash mismatch {fname}")
    meta = json.loads((eval_dir / "validation_score_metadata_v1.json").read_text())
    if meta.get("labels_loaded_during_scoring") is not False or meta.get("status") != "SCORES_FROZEN_BEFORE_LABELS":
        raise RuntimeError("score metadata isolation check failed")
    rm = json.loads((_HERE / "CMJ_0C2_ROLE_MANIFEST.json").read_text())
    val_ids = sorted(rm["validation"])
    offsets = np.asarray(meta["validation_offsets"], dtype=np.int64)
    lengths = [int(x) for x in meta["validation_lengths"]]
    n_sub = len(val_ids); n_val = int(offsets[-1])
    if n_val != int(proto["data"]["validation_total_epochs"]):
        raise RuntimeError("validation epoch total mismatch")
    # Read validation labels only now, after all scores/interventions are frozen.
    labels_list = []
    for i, sid in enumerate(val_ids):
        lab = read_labels(Path(args.cache_root), "validation", sid, allow_dev_test_labels=False).astype(np.int64)
        if len(lab) != int(offsets[i + 1] - offsets[i]):
            raise RuntimeError("validation label length mismatch")
        labels_list.append(lab)
    y_all = np.concatenate(labels_list)
    true_props = np.bincount(y_all, minlength=5).astype(float) / n_val
    idx = np.random.Generator(np.random.PCG64(C.BOOTSTRAP_SEED)).integers(0, n_sub, size=(C.BOOTSTRAP_REPLICATES, n_sub))
    arm_names = list(meta["arms"]); n_arms = len(arm_names)
    arm_logits_npz = np.load(eval_dir / "validation_arm_logits_v1.npz", allow_pickle=False)
    arm_logits = arm_logits_npz["logits"]
    if arm_logits.shape != (n_arms, len(C.STREAMS), len(C.SEEDS), n_val, 5):
        raise RuntimeError("arm logits shape mismatch")
    if not np.isfinite(arm_logits).all():
        raise RuntimeError("non-finite arm logits")
    # Classification metrics arrays and per-seed aggregates.
    primary = np.zeros((n_arms, len(C.STREAMS), len(C.SEEDS), n_sub), dtype=np.float64)
    fixed5 = np.zeros_like(primary); balanced = np.zeros_like(primary); accuracy = np.zeros_like(primary)
    n1 = np.full_like(primary, np.nan)
    per_seed_agg = {}
    subj_metrics_private = {}
    src_idx = arm_names.index("source_only")
    for ai, arm in enumerate(arm_names):
        per_seed_agg[arm] = {}
        subj_metrics_private[arm] = {}
        for sti, stream in enumerate(C.STREAMS):
            seed_rows = []
            subj_metrics_private[arm][stream] = {}
            for sdi, seed in enumerate(C.SEEDS):
                lg = arm_logits[ai, sti, sdi]
                probs = softmax(lg)
                pred = probs.argmax(axis=-1).astype(np.int64)
                subj_metrics_private[arm][stream][str(seed)] = {}
                for si, sid in enumerate(val_ids):
                    a, b = int(offsets[si]), int(offsets[si + 1])
                    m = subj_metrics(y_all[a:b], pred[a:b])
                    primary[ai, sti, sdi, si] = m["primary"]
                    fixed5[ai, sti, sdi, si] = m["fixed5"]
                    balanced[ai, sti, sdi, si] = m["balanced"]
                    accuracy[ai, sti, sdi, si] = m["accuracy"]
                    if m["n1"] is not None:
                        n1[ai, sti, sdi, si] = m["n1"]
                    subj_metrics_private[arm][stream][str(seed)][sid] = m
                pp = np.bincount(pred, minlength=5).astype(float) / n_val
                pc = [f1_binary(y_all, pred, c) for c in range(5)]
                n1v = n1[ai, sti, sdi][~np.isnan(n1[ai, sti, sdi])]
                src_pred = arm_logits[src_idx, sti, sdi].argmax(axis=-1)
                seed_rows.append({
                    "primary_subject_macro_f1": float(primary[ai, sti, sdi].mean()),
                    "fixed5_subject_macro_f1": float(fixed5[ai, sti, sdi].mean()),
                    "balanced_accuracy": float(balanced[ai, sti, sdi].mean()),
                    "accuracy": float(accuracy[ai, sti, sdi].mean()),
                    "n1_f1": float(n1v.mean()) if len(n1v) else None,
                    "n1_eligible_subjects": int(len(n1v)),
                    "per_class_f1_pooled": pc,
                    "predicted_class_proportions": pp.tolist(),
                    "true_class_proportions": true_props.tolist(),
                    "js_divergence_pred_vs_true": js_divergence(pp, true_props),
                    "prediction_entropy_mean": pred_entropy(probs),
                    "flip_rate_vs_source_only": float(np.mean(pred != src_pred)),
                    "n2_prediction_bias": float(pp[2] - true_props[2]),
                    "max_predicted_class_proportion": float(pp.max()),
                    "majority_class_collapse_flag": bool(pp.max() >= 0.50),
                })
            per_seed_agg[arm][stream] = seed_rows
    # Public aggregate for classification.
    def mean_seed_avg(arr):
        return float(arr.mean(axis=0).mean())
    aggregates_main = {}
    for ai, arm in enumerate(arm_names):
        aggregates_main[arm] = {}
        for sti, stream in enumerate(C.STREAMS):
            rows = per_seed_agg[arm][stream]
            keys = ["primary_subject_macro_f1", "fixed5_subject_macro_f1", "balanced_accuracy", "accuracy",
                    "js_divergence_pred_vs_true", "prediction_entropy_mean", "flip_rate_vs_source_only",
                    "n2_prediction_bias", "max_predicted_class_proportion"]
            summ = {}
            for k in keys:
                vals = [r[k] for r in rows]
                summ[k + "_mean_across_seeds"] = float(np.mean(vals))
                summ[k + "_std_across_seeds"] = float(np.std(vals))
            n1_vals = [r["n1_f1"] for r in rows if r["n1_f1"] is not None]
            summ["n1_f1_mean_across_seeds"] = float(np.mean(n1_vals)) if n1_vals else None
            summ["n1_eligible_subjects_mean"] = float(np.mean([r["n1_eligible_subjects"] for r in rows]))
            summ["per_class_f1_pooled_mean_across_seeds"] = np.mean([r["per_class_f1_pooled"] for r in rows], axis=0).tolist()
            summ["predicted_class_proportions_mean_across_seeds"] = np.mean([r["predicted_class_proportions"] for r in rows], axis=0).tolist()
            summ["true_class_proportions"] = true_props.tolist()
            summ["majority_class_collapse_flag"] = bool(max(r["max_predicted_class_proportion"] for r in rows) >= 0.50)
            aggregates_main[arm][stream] = summ
    # Paired gains vs Source-Only for all arms/streams.
    prim_part = primary.mean(axis=2)  # (arms, streams, participants) seed-avg within participant
    gains_vs_source = {}
    for ai, arm in enumerate(arm_names):
        if arm == "source_only":
            continue
        gains_vs_source[arm] = {}
        for sti, stream in enumerate(C.STREAMS):
            vals = prim_part[ai, sti] - prim_part[src_idx, sti]
            gains_vs_source[arm][stream] = bootstrap_mean_ci(vals, idx)
    # Detection primary participant-level AUROC/AUPRC, pooled secondary.
    det_npz = np.load(eval_dir / "validation_detection_ratios_v1.npz", allow_pickle=False)
    det_ratios = det_npz["ratios"]  # (policies, seeds, streams, N, 4)
    if det_ratios.shape != (len(C.DETECTOR_POLICIES), len(C.SEEDS), len(C.STREAMS), n_val, 4):
        raise RuntimeError("detection ratios shape mismatch")
    if not np.isfinite(det_ratios).all():
        raise RuntimeError("non-finite detection ratios")
    detection = {p: {"conditions": {}} for p in C.DETECTOR_POLICIES}
    loc = {p: {"conditions": {}} for p in C.DETECTOR_POLICIES}
    for pi, policy in enumerate(C.DETECTOR_POLICIES):
        # score = max_m ratio (deployable anomaly statistic)
        scores_max = det_ratios[pi].max(axis=-1)  # (seeds, streams, N)
        for ci, cond in enumerate(C.CONDITIONS):
            auroc_arr = np.zeros((len(C.SEEDS), n_sub)); auprc_arr = np.zeros_like(auroc_arr)
            pooled_auc = []; pooled_ap = []
            for sdi in range(len(C.SEEDS)):
                sc_c = scores_max[sdi, 1 + ci]; sc_0 = scores_max[sdi, 0]
                for si in range(n_sub):
                    a, b = int(offsets[si]), int(offsets[si + 1])
                    auc, ap = auroc_auprc(sc_c[a:b], sc_0[a:b])
                    auroc_arr[sdi, si] = auc; auprc_arr[sdi, si] = ap
                aucp, app = auroc_auprc(sc_c, sc_0)
                pooled_auc.append(aucp); pooled_ap.append(app)
            auroc_sa = auroc_arr.mean(axis=0); auprc_sa = auprc_arr.mean(axis=0)
            detection[policy]["conditions"][cond] = {
                "auroc_participant_level": bootstrap_mean_ci(auroc_sa, idx),
                "auprc_participant_level": bootstrap_mean_ci(auprc_sa, idx),
                "auroc_pooled_secondary_mean_across_seeds": float(np.mean(pooled_auc)),
                "auprc_pooled_secondary_mean_across_seeds": float(np.mean(pooled_ap)),
                "detection_score_definition": "max over 4 modalities of score_m / calibration_threshold_m",
            }
            # localization on corrupted stream using per-modality ratios
            true_mi = C.CONDITION_MODALITY_INDEX[cond]
            loc_arr = {k: np.zeros((len(C.SEEDS), n_sub)) for k in ("correct_localization", "missed_detection", "wrong_modality_intervention", "detected_rate")}
            for sdi in range(len(C.SEEDS)):
                rat = det_ratios[pi, sdi, 1 + ci]
                maxr = rat.max(axis=1); pred_mi = rat.argmax(axis=1)
                trigger = maxr > 1.0
                for si in range(n_sub):
                    a, b = int(offsets[si]), int(offsets[si + 1])
                    tr = trigger[a:b]; pm = pred_mi[a:b]; mr = maxr[a:b]
                    loc_arr["correct_localization"][sdi, si] = float(np.mean(tr & (pm == true_mi)))
                    loc_arr["missed_detection"][sdi, si] = float(np.mean(~tr))
                    loc_arr["wrong_modality_intervention"][sdi, si] = float(np.mean(tr & (pm != true_mi)))
                    loc_arr["detected_rate"][sdi, si] = float(np.mean(tr))
            loc[policy]["conditions"][cond] = {k: bootstrap_mean_ci(v.mean(axis=0), idx) for k, v in loc_arr.items()}
        # clean false positives per policy
        clean_fp = np.zeros((len(C.SEEDS), n_sub)); clean_fp_mod = {m: np.zeros((len(C.SEEDS), n_sub)) for m in C.MODALITIES}
        for sdi in range(len(C.SEEDS)):
            rat0 = det_ratios[pi, sdi, 0]
            maxr = rat0.max(axis=1); pred_mi = rat0.argmax(axis=1); trig = maxr > 1.0
            for si in range(n_sub):
                a, b = int(offsets[si]), int(offsets[si + 1])
                clean_fp[sdi, si] = float(np.mean(trig[a:b]))
                for mi, mod in enumerate(C.MODALITIES):
                    clean_fp_mod[mod][sdi, si] = float(np.mean(trig[a:b] & (pred_mi[a:b] == mi)))
        loc[policy]["clean_false_positive"] = bootstrap_mean_ci(clean_fp.mean(axis=0), idx)
        loc[policy]["clean_false_positive_by_modality"] = {m: bootstrap_mean_ci(v.mean(axis=0), idx) for m, v in clean_fp_mod.items()}
    # Recompute participant-level detection arrays for gate/mean and private storage.
    det_part_arrays = {}
    for pi, policy in enumerate(C.DETECTOR_POLICIES):
        det_part_arrays[policy] = {}
        scores_max = det_ratios[pi].max(axis=-1)
        for ci, cond in enumerate(C.CONDITIONS):
            auroc_arr = np.zeros((len(C.SEEDS), n_sub)); auprc_arr = np.zeros_like(auroc_arr)
            for sdi in range(len(C.SEEDS)):
                sc_c = scores_max[sdi, 1 + ci]; sc_0 = scores_max[sdi, 0]
                for si in range(n_sub):
                    a, b = int(offsets[si]), int(offsets[si + 1])
                    auc, ap = auroc_auprc(sc_c[a:b], sc_0[a:b])
                    auroc_arr[sdi, si] = auc; auprc_arr[sdi, si] = ap
            det_part_arrays[policy][cond] = {"auroc": auroc_arr, "auprc": auprc_arr}
    # Localization participant arrays for gate L.
    loc_part_arrays = {}
    for pi, policy in enumerate(C.DETECTOR_POLICIES):
        loc_part_arrays[policy] = {}
        for ci, cond in enumerate(C.CONDITIONS):
            true_mi = C.CONDITION_MODALITY_INDEX[cond]
            arr = {k: np.zeros((len(C.SEEDS), n_sub)) for k in ("correct_localization", "missed_detection", "wrong_modality_intervention", "detected_rate")}
            for sdi in range(len(C.SEEDS)):
                rat = det_ratios[pi, sdi, 1 + ci]
                maxr = rat.max(axis=1); pred_mi = rat.argmax(axis=1); trigger = maxr > 1.0
                for si in range(n_sub):
                    a, b = int(offsets[si]), int(offsets[si + 1])
                    tr = trigger[a:b]; pm = pred_mi[a:b]
                    arr["correct_localization"][sdi, si] = float(np.mean(tr & (pm == true_mi)))
                    arr["missed_detection"][sdi, si] = float(np.mean(~tr))
                    arr["wrong_modality_intervention"][sdi, si] = float(np.mean(tr & (pm != true_mi)))
                    arr["detected_rate"][sdi, si] = float(np.mean(tr))
            loc_part_arrays[policy][cond] = arr
    # Supervised known-corruption classification (secondary) and binary p(condition) detection.
    sup_npz = np.load(eval_dir / "validation_supervised_logits_v1.npz", allow_pickle=False)
    sup_logits = sup_npz["logits"]
    if sup_logits.shape != (len(C.SUPERVISED_FEATURE_SETS), len(C.SEEDS), len(C.STREAMS), n_val, 9):
        raise RuntimeError("supervised logits shape mismatch")
    supervised_summary = {}
    for fi, fname in enumerate(C.SUPERVISED_FEATURE_SETS):
        supervised_summary[fname] = {"per_seed": {}, "mean_across_seeds": {}}
        pool_acc = []; pool_macro = []; cond_auc = {c: [] for c in C.CONDITIONS}; cond_ap = {c: [] for c in C.CONDITIONS}
        for sdi, seed in enumerate(C.SEEDS):
            probs_streams = []
            for sti in range(len(C.STREAMS)):
                probs_streams.append(softmax(sup_logits[fi, sdi, sti]))
            probs_all = np.stack(probs_streams, axis=0)  # (9,N,9)
            pred_class = probs_all.argmax(axis=-1)  # (9,N)
            y_true = np.repeat(np.arange(9), n_val)
            y_pred = pred_class.reshape(-1)
            acc = float(np.mean(y_true == y_pred))
            per_class = [f1_binary(y_true, y_pred, c) for c in range(9)]
            macro = float(np.mean(per_class))
            conf = np.zeros((9, 9), dtype=np.int64)
            for t, p in zip(y_true, y_pred):
                conf[t, p] += 1
            supervised_summary[fname]["per_seed"][str(seed)] = {
                "known_corruption_9class_accuracy": acc, "known_corruption_9class_macro_f1": macro,
                "per_class_f1": per_class, "confusion_private_shape": [9, 9],
            }
            pool_acc.append(acc); pool_macro.append(macro)
            # binary p(c) detection participant-level
            for ci, cond in enumerate(C.CONDITIONS):
                sc_c = probs_all[1 + ci, :, 1 + ci]; sc_0 = probs_all[0, :, 1 + ci]
                aucs = np.zeros(n_sub); aps = np.zeros(n_sub)
                for si in range(n_sub):
                    a, b = int(offsets[si]), int(offsets[si + 1])
                    auc, ap = auroc_auprc(sc_c[a:b], sc_0[a:b])
                    aucs[si] = auc; aps[si] = ap
                cond_auc[cond].append(float(aucs.mean())); cond_ap[cond].append(float(aps.mean()))
        supervised_summary[fname]["mean_across_seeds"] = {
            "known_corruption_9class_accuracy": float(np.mean(pool_acc)),
            "known_corruption_9class_macro_f1": float(np.mean(pool_macro)),
            "binary_posterior_condition_auroc_mean_across_seeds": {c: float(np.mean(v)) for c, v in cond_auc.items()},
            "binary_posterior_condition_auprc_mean_across_seeds": {c: float(np.mean(v)) for c, v in cond_ap.items()},
            "distinction": "SECONDARY source-synthetic-supervised known-corruption classification; not deployable unsupervised anomaly detection and not used for D/L/E/S gates",
        }
    # Task-probe metrics.
    probe_npz = np.load(eval_dir / "validation_probe_logits_v1.npz", allow_pickle=False)
    probe_logits = probe_npz["logits"]
    probe_meta_scope = meta["probe_scope_stream_names_by_target"]
    probe_summary = {}
    for pti, ptype in enumerate(C.PROBE_INPUT_TYPES):
        probe_summary[ptype] = {}
        for mi, mod in enumerate(C.MODALITIES):
            probe_summary[ptype][mod] = {}
            for sc_idx, stream_name in enumerate(probe_meta_scope[mod]):
                f1s = np.zeros((len(C.SEEDS), n_sub)); accs = np.zeros_like(f1s)
                logits_mse = np.zeros_like(f1s); logits_cos = np.zeros_like(f1s)
                for sdi in range(len(C.SEEDS)):
                    ref = probe_logits[0, sdi, mi, 0]  # probe on clean target embedding
                    cur = probe_logits[pti, sdi, mi, sc_idx]
                    pred_cls = cur.argmax(axis=-1)
                    for si in range(n_sub):
                        a, b = int(offsets[si]), int(offsets[si + 1])
                        m = subj_metrics(y_all[a:b], pred_cls[a:b])
                        f1s[sdi, si] = m["primary"]; accs[sdi, si] = m["accuracy"]
                        diff = cur[a:b].astype(np.float64) - ref[a:b].astype(np.float64)
                        logits_mse[sdi, si] = float(np.mean(diff * diff))
                        dot = np.sum(cur[a:b].astype(np.float64) * ref[a:b].astype(np.float64), axis=1)
                        nc = np.linalg.norm(cur[a:b].astype(np.float64), axis=1) + 1e-12
                        nr = np.linalg.norm(ref[a:b].astype(np.float64), axis=1) + 1e-12
                        logits_cos[sdi, si] = float(np.mean(dot / (nc * nr)))
                probe_summary[ptype][mod][stream_name] = {
                    "probe_primary_macro_f1": float(f1s.mean(axis=0).mean()),
                    "probe_accuracy": float(accs.mean(axis=0).mean()),
                    "probe_logit_mse_vs_clean_target_probe": float(logits_mse.mean(axis=0).mean()),
                    "probe_logit_cosine_vs_clean_target_probe": float(logits_cos.mean(axis=0).mean()),
                }
    # Latent metrics summary and gate P.
    latent_raw = json.loads((eval_dir / "validation_latent_metrics_v1.json").read_text())
    latent_summary = {}
    latent_part = {}  # (stream,mod,pred,metric) -> array seeds x participants
    for sdi, seed in enumerate(C.SEEDS):
        for stream in C.STREAMS:
            for mod in C.MODALITIES:
                for pred_name, plist in latent_raw[str(seed)][stream][mod].items():
                    for metric in plist[0].keys():
                        arr = latent_part.setdefault((stream, mod, pred_name, metric), np.zeros((len(C.SEEDS), n_sub)))
                        arr[sdi, :] = [float(d[metric]) for d in plist]
    for (stream, mod, pred_name, metric), arr in latent_part.items():
        latent_summary.setdefault(stream, {}).setdefault(mod, {}).setdefault(pred_name, {})[metric] = float(arr.mean(axis=0).mean())
    # Gate P paired differences on clean validation target EEG for primary ridge and MLP mirror.
    gate_P = {}
    for family in ("ridge", "mlp"):
        sync_arr = latent_part[("clean", "EEG", family, "mse")]
        ctrls = {
            "source_mean_control": latent_part[("clean", "EEG", "source_mean_control", "mse")],
            f"temporal_mismatch_plus64_{family}": latent_part[("clean", "EEG", f"temporal_mismatch_plus64_{family}", "mse")],
            f"temporal_mismatch_minus64_{family}": latent_part[("clean", "EEG", f"temporal_mismatch_minus64_{family}", "mse")],
        }
        contrasts = {}
        for cname, carr in ctrls.items():
            diff = carr.mean(axis=0) - sync_arr.mean(axis=0)  # positive => synchronized lower MSE
            contrasts[cname] = bootstrap_mean_ci(diff, idx)
        passes = all(c["point_estimate"] > 0.0 and c["ci_95"][0] > 0.0 for c in contrasts.values())
        gate_P[family] = {"target": "EEG", "stream": "clean", "metric": "participant_mean_mse_lower_is_better",
                           "synchronized_mean_mse": float(sync_arr.mean()),
                           "control_contrasts_control_minus_sync": contrasts,
                           "pass": bool(passes), "rule": "sync beats source-mean and both mismatch controls; each paired 95% CI lower bound > 0"}
    # Helper for F1 point/paired values.
    def f1_point(arm, stream):
        return float(prim_part[arm_idx[arm], C.STREAM_INDEX[stream]].mean())
    arm_idx = {a: i for i, a in enumerate(arm_names)}
    # Gate R: oracle-guided reconstruction vs strongest simple control in both EEG corruption conditions.
    def recovery_contrasts(arm, control_list, conditions, baseline_label):
        out = {}
        for cond in conditions:
            arm_vals = prim_part[arm_idx[arm], C.STREAM_INDEX[cond]]
            ctrl_scores = {c: f1_point(c, cond) for c in control_list}
            strongest = sorted(control_list, key=lambda c: (-ctrl_scores[c], control_list.index(c)))[0]
            strongest_vals = prim_part[arm_idx[strongest], C.STREAM_INDEX[cond]]
            gain_vals = arm_vals - strongest_vals
            out[cond] = {
                "arm_primary_f1": float(arm_vals.mean()),
                "strongest_control": strongest,
                "strongest_control_primary_f1": float(strongest_vals.mean()),
                "control_scores": ctrl_scores,
                "gain_vs_strongest_control": bootstrap_mean_ci(gain_vals, idx),
                "gain_vs_source_only": bootstrap_mean_ci(arm_vals - prim_part[arm_idx["source_only"], C.STREAM_INDEX[cond]], idx),
            }
        return out
    oracle_simple_controls = ["source_only", "masked_fusion_oracle", "mean_imputation_oracle"]
    r_ridge = recovery_contrasts("predicted_latent_ridge_oracle", oracle_simple_controls, ["EEG_dropout", "EEG_noise"], "oracle")
    r_mlp = recovery_contrasts("predicted_latent_mlp_oracle", oracle_simple_controls, ["EEG_dropout", "EEG_noise"], "oracle")
    gate_R = {
        "ridge": {"conditions": r_ridge, "pass": bool(all(r_ridge[c]["gain_vs_strongest_control"]["point_estimate"] >= 0.03 for c in ["EEG_dropout", "EEG_noise"])),
                  "rule": "oracle-guided predicted-latent ridge F1 minus strongest oracle simple control >=0.03 in both EEG_dropout and EEG_noise"},
        "mlp": {"conditions": r_mlp, "pass": bool(all(r_mlp[c]["gain_vs_strongest_control"]["point_estimate"] >= 0.03 for c in ["EEG_dropout", "EEG_noise"])),
                "rule": "MLP mirror; not primary gate family"},
    }
    # Gate D: residual_ridge AUROC >=0.80 both EEG conditions and mean across eight.
    d_vals = {}
    for cond in C.CONDITIONS:
        arr = det_part_arrays["residual_ridge"][cond]["auroc"].mean(axis=0)  # seed-avg participant
        d_vals[cond] = bootstrap_mean_ci(arr, idx)
    mean_auroc_part = np.mean([det_part_arrays["residual_ridge"][cond]["auroc"].mean(axis=0) for cond in C.CONDITIONS], axis=0)
    d_mean = bootstrap_mean_ci(mean_auroc_part, idx)
    d_pass = bool(d_vals["EEG_dropout"]["point_estimate"] >= 0.80 and d_vals["EEG_noise"]["point_estimate"] >= 0.80 and d_mean["point_estimate"] >= 0.80)
    gate_D = {"primary_policy": "residual_ridge", "auroc_by_condition": d_vals, "mean_auroc_across_eight": d_mean,
              "pass": d_pass, "rule": "participant-level seed-averaged equal-weighted AUROC >=0.80 on EEG_dropout, EEG_noise, and mean across eight"}
    # Gate L: correct localization >=0.80 both EEG conditions including missed detections.
    l_vals = {}
    for cond in ["EEG_dropout", "EEG_noise"]:
        arr = loc_part_arrays["residual_ridge"][cond]["correct_localization"].mean(axis=0)
        l_vals[cond] = bootstrap_mean_ci(arr, idx)
    gate_L = {
        "primary_policy": "residual_ridge",
        "correct_localization_by_condition": l_vals,
        "LOCALIZATION_by_condition": {cond: loc["residual_ridge"]["conditions"][cond] for cond in C.CONDITIONS},
        "pass": bool(all(l_vals[c]["point_estimate"] >= 0.80 for c in ["EEG_dropout", "EEG_noise"])),
        "rule": "fraction of corrupted epochs with ratio>1 and argmax modality equal true corrupted modality >=0.80 on EEG_dropout and EEG_noise; missed detections denominator include all corrupted epochs",
    }
    # Gate E/S: primary arm predicted_latent_ridge_residual_ridge_guided vs matched controls including quality-guided controls.
    proposal_arm = "predicted_latent_ridge_residual_ridge_guided"
    control_arms_ES = [
        "source_only",
        "masked_fusion_residual_ridge_guided",
        "mean_imputation_residual_ridge_guided",
        "masked_fusion_quality_guided",
        "mean_imputation_quality_guided",
        "predicted_latent_ridge_quality_guided",
    ]
    es_contrasts = recovery_contrasts(proposal_arm, control_arms_ES, C.CONDITIONS, "detection")
    # clean deficit E
    arm_clean = prim_part[arm_idx[proposal_arm], 0]; src_clean = prim_part[arm_idx["source_only"], 0]
    deficit_vals = src_clean - arm_clean  # positive = clean F1 drop
    clean_deficit = bootstrap_mean_ci(deficit_vals, idx)
    e_gain_pass = bool(all(es_contrasts[c]["gain_vs_strongest_control"]["point_estimate"] >= 0.03 for c in ["EEG_dropout", "EEG_noise"]))
    e_deficit_pass = bool(clean_deficit["point_estimate"] <= 0.01)
    gate_E = {
        "primary_arm": proposal_arm, "control_arms": control_arms_ES,
        "conditions": {c: es_contrasts[c] for c in ["EEG_dropout", "EEG_noise"]},
        "clean_deficit_source_only_minus_arm": clean_deficit,
        "gain_pass": e_gain_pass, "clean_deficit_pass": e_deficit_pass,
        "pass": bool(e_gain_pass and e_deficit_pass),
        "rule": "detection-guided primary ridge recovery F1 minus strongest matched simple/quality-guided control >=0.03 on both EEG conditions AND clean deficit Source-Only minus arm <=0.01",
    }
    four_conds = ["EEG_dropout", "EEG_noise", "EOG_dropout", "EOG_noise"]
    # participant-level mean gain across four for CI
    gain_arrays = {}
    for cond in C.CONDITIONS:
        strongest = es_contrasts[cond]["strongest_control"]
        gain_arrays[cond] = prim_part[arm_idx[proposal_arm], C.STREAM_INDEX[cond]] - prim_part[arm_idx[strongest], C.STREAM_INDEX[cond]]
    mean_gain_four_part = np.mean([gain_arrays[c] for c in four_conds], axis=0)
    s_mean = bootstrap_mean_ci(mean_gain_four_part, idx)
    s_no_loss = bool(all(es_contrasts[c]["gain_vs_strongest_control"]["point_estimate"] >= -0.02 for c in C.CONDITIONS))
    gate_S = {
        "primary_arm": proposal_arm, "control_arms": control_arms_ES,
        "mean_gain_four_conditions": s_mean, "four_conditions": four_conds,
        "all_eight_condition_gains": {c: es_contrasts[c]["gain_vs_strongest_control"] for c in C.CONDITIONS},
        "no_condition_loses_more_than_0.02": s_no_loss,
        "pass": bool(s_mean["point_estimate"] >= 0.03 and s_no_loss),
        "rule": "mean recovery gain vs strongest matched simple/quality-guided control >=0.03 across EEG/EOG dropout/noise; every one of eight conditions gain >=-0.02",
    }
    # Remaining-modality supervised classifier contrasts separately.
    rem_contrasts = {}
    for arm in arm_names:
        if "remaining_modality" not in arm:
            continue
        rem_contrasts[arm] = {}
        for stream in C.STREAMS:
            vals = prim_part[arm_idx[arm], C.STREAM_INDEX[stream]] - prim_part[src_idx, C.STREAM_INDEX[stream]]
            rem_contrasts[arm][stream] = {
                "primary_f1": f1_point(arm, stream), "gain_vs_source_only": bootstrap_mean_ci(vals, idx)
            }
    # Build public/private outputs.
    public = {
        "schema": "cmj0c2-validation-results-public-v1",
        "status": "ANALYSIS_COMPLETE_VERIFICATION_PENDING",
        "protocol_sha256": C.sha256_file(proto_path),
        "model_freeze_receipt_sha256": C.sha256_file(Path(args.model_freeze_receipt)),
        "score_freeze_receipt_sha256": C.sha256_file(Path(args.score_freeze_receipt)),
        "arms": arm_names, "streams": C.STREAMS, "seeds": C.SEEDS, "modalities": C.MODALITIES,
        "counts": {"validation_participants": n_sub, "validation_epochs": n_val},
        "aggregates_main": aggregates_main,
        "paired_gains_vs_source_only": gains_vs_source,
        "detection_primary": detection,
        "localization": loc,
        "supervised_known_corruption_secondary": supervised_summary,
        "task_probe": probe_summary,
        "latent_metrics_summary": latent_summary,
        "gate_P_prediction_skill": gate_P,
        "gate_R_oracle_reconstruction": gate_R,
        "gate_D_detection": gate_D,
        "gate_L_localization": gate_L,
        "gate_E_detection_guided_recovery": gate_E,
        "gate_S_condition_span_gain": gate_S,
        "remaining_modality_classifier_contrasts": rem_contrasts,
        "collapse_diagnostics": {arm: {stream: {"max_predicted_class_proportion_mean_across_seeds": aggregates_main[arm][stream]["max_predicted_class_proportion_mean_across_seeds"],
                                                "majority_class_collapse_flag": aggregates_main[arm][stream]["majority_class_collapse_flag"]}
                                       for stream in C.STREAMS} for arm in arm_names},
        "limitations": [
            "Validation-only 20 participants/18,242 epochs; no dev_test or sealed access; no validation tuning.",
            "Participant bootstrap 10,000 replicates PCG64(2030) shared index matrix; exploratory unadjusted 95% percentile intervals.",
            "Oracle clean-latent replacement is diagnostic only, not a theoretical upper bound.",
            "Secondary supervised logistic detector is known-corruption classification using source synthetic corruption labels, not deployable unsupervised anomaly detection; gates use primary clean-calibrated residual/quality anomaly detectors and specified guidance policy.",
            "Majority-class collapse is reported as a warning and never treated as successful recovery.",
        ],
    }
    private = {
        "schema": "cmj0c2-analysis-private-v1",
        "protocol_sha256": C.sha256_file(proto_path),
        "validation_subject_ids": val_ids, "validation_offsets": offsets.tolist(),
        "primary_subject_f1_arrays_main": primary.tolist(),
        "fixed5_subject_arrays_main": fixed5.tolist(),
        "balanced_subject_arrays_main": balanced.tolist(),
        "accuracy_subject_arrays_main": accuracy.tolist(),
        "n1_subject_arrays_main": n1.tolist(),
        "subject_metrics_main": subj_metrics_private,
        "per_seed_aggregates_main": per_seed_agg,
        "detection_participant_arrays": {p: {c: {k: v.tolist() for k, v in d.items()} for c, d in det_part_arrays[p].items()} for p in C.DETECTOR_POLICIES},
        "localization_participant_arrays": {p: {c: {k: v.tolist() for k, v in d.items()} for c, d in loc_part_arrays[p].items()} for p in C.DETECTOR_POLICIES},
        "latent_participant_arrays": {f"{stream}|{mod}|{pred}|{metric}": arr.tolist() for (stream, mod, pred, metric), arr in latent_part.items()},
        "latent_metrics_raw": latent_raw,
        "gates_public": {"P": gate_P, "R": gate_R, "D": gate_D, "L": gate_L, "E": gate_E, "S": gate_S},
    }
    pub_path = Path(args.public_out); pub_path.parent.mkdir(parents=True, exist_ok=True)
    pub_path.write_text(json.dumps(public, indent=2) + "\n")
    priv_path = Path(args.private_out) if args.private_out else (eval_dir / "validation_analysis_private_v1.json")
    priv_path.parent.mkdir(parents=True, exist_ok=True)
    priv_path.write_text(json.dumps(private, indent=2) + "\n")
    # Public aggregate CSV.
    csv_path = Path(args.public_csv); csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "stream", "primary_subject_macro_f1_mean", "fixed5_mean", "balanced_accuracy_mean",
                    "accuracy_mean", "n1_f1_mean", "js_divergence_mean", "prediction_entropy_mean",
                    "flip_rate_vs_source_only_mean", "n2_prediction_bias_mean", "max_predicted_class_proportion_mean",
                    "majority_class_collapse_flag", "per_class_f1_W", "per_class_f1_N1", "per_class_f1_N2",
                    "per_class_f1_N3", "per_class_f1_R", "pred_prop_W", "pred_prop_N1", "pred_prop_N2",
                    "pred_prop_N3", "pred_prop_R"])
        for arm in arm_names:
            for stream in C.STREAMS:
                a = aggregates_main[arm][stream]
                w.writerow([arm, stream,
                            f"{a['primary_subject_macro_f1_mean_across_seeds']:.9f}",
                            f"{a['fixed5_subject_macro_f1_mean_across_seeds']:.9f}",
                            f"{a['balanced_accuracy_mean_across_seeds']:.9f}",
                            f"{a['accuracy_mean_across_seeds']:.9f}",
                            ("" if a["n1_f1_mean_across_seeds"] is None else f"{a['n1_f1_mean_across_seeds']:.9f}"),
                            f"{a['js_divergence_pred_vs_true_mean_across_seeds']:.9f}",
                            f"{a['prediction_entropy_mean_mean_across_seeds']:.9f}",
                            f"{a['flip_rate_vs_source_only_mean_across_seeds']:.9f}",
                            f"{a['n2_prediction_bias_mean_across_seeds']:.9f}",
                            f"{a['max_predicted_class_proportion_mean_across_seeds']:.9f}",
                            str(bool(a["majority_class_collapse_flag"])),
                            *[f"{x:.6f}" for x in a["per_class_f1_pooled_mean_across_seeds"]],
                            *[f"{x:.6f}" for x in a["predicted_class_proportions_mean_across_seeds"]]])
    gates_brief = {"P": gate_P["ridge"]["pass"], "P_mlp_mirror": gate_P["mlp"]["pass"],
                   "R": gate_R["ridge"]["pass"], "R_mlp_mirror": gate_R["mlp"]["pass"],
                   "D": gate_D["pass"], "L": gate_L["pass"],
                   "E": gate_E["pass"], "S": gate_S["pass"]}
    print(json.dumps({"status": "ANALYSIS_COMPLETE_VERIFICATION_PENDING", "gates": gates_brief,
                      "D_auroc": {c: d_vals[c]["point_estimate"] for c in C.CONDITIONS},
                      "D_mean": d_mean["point_estimate"],
                      "L_localization": {c: l_vals[c]["point_estimate"] for c in ["EEG_dropout", "EEG_noise"]},
                      "E_clean_deficit": clean_deficit["point_estimate"],
                      "S_mean_gain": s_mean["point_estimate"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
