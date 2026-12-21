#!/usr/bin/env python3
"""CMJ-0C3-H-E Task 3: separate label-isolated diagnostic analyzer.

Verifies the label-free action-logit freeze receipt first, then reads validation labels only here.
Computes fixed actions, corruption-oracle actions, CFFA selection, interior interpolation CFFA,
pointwise/stream-global CE and Macro-F1 oracles, retention, attribution/intervention disagreement,
bootstrap CIs, gates H1-H4 and public-safe aggregate results. Label-informed oracles are strictly
diagnostic and never deployable evidence.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import sys
import time
import gc
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_CMJ0B = _HERE.parent / "cmj0b"
for _p in (str(_CMJ0B), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cmj0c3h_common as C  # noqa: E402
from cmj0b_access import read_labels  # noqa: E402

EXISTING_ARMS_TO_REPORT = [
    "source_only",
    "masked_fusion_oracle",
    "mean_imputation_oracle",
    "predicted_latent_ridge_oracle",
    "predicted_latent_mlp_oracle",
    "clean_latent_replacement_oracle",
    "masked_fusion_quality_guided",
    "mean_imputation_quality_guided",
    "predicted_latent_ridge_residual_ridge_guided",
    "predicted_latent_ridge_residual_mlp_guided",
    "predicted_latent_ridge_quality_guided",
    "predicted_latent_mlp_quality_guided",
]


def verify_frozen(proto: dict, proto_path: Path, freeze_receipt: dict, freeze_path: Path):
    if proto.get("schema") != "cmj0c3h-protocol-frozen-v2-1" or proto.get("status") != "FROZEN_BEFORE_ACTION_LOGIT_SCORING":
        raise RuntimeError("protocol not frozen before action logit scoring")
    repo_root = _HERE.parents[2]
    bad = []
    for rel, exp in proto.get("code_hashes", {}).items():
        p = repo_root / rel
        if not p.is_file() or C.sha256_file(p) != exp:
            bad.append(rel)
    if bad:
        raise RuntimeError(f"frozen code hash mismatch: {bad}")
    if freeze_receipt.get("status") != "ACTION_LOGITS_FROZEN_BEFORE_LABELS":
        raise RuntimeError("action logits not frozen before labels")
    if freeze_receipt.get("protocol_sha256") != proto.get("action_logits_frozen_under_protocol_sha256"):
        raise RuntimeError("action freeze protocol hash mismatch")
    if freeze_receipt.get("labels_loaded_during_action_scoring") is not False or freeze_receipt.get("validation_labels_file_opened") is not False:
        raise RuntimeError("freeze receipt label-isolation flags invalid")
    if freeze_receipt.get("dev_test_or_sealed_accessed") is not False:
        raise RuntimeError("dev_test/sealed flag invalid")
    return repo_root


def round_public(obj, nd=8):
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return None
        return round(float(obj), nd)
    if isinstance(obj, (np.floating,)):
        return round_public(float(obj), nd)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): round_public(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [round_public(v, nd) for v in obj]
    return obj


def batch_bootstrap_ci(diff_matrix, counts):
    """diff_matrix shape (P, K) participant contrasts -> list of dict point/CI."""
    point = diff_matrix.mean(axis=0)
    boot = (counts @ diff_matrix) / diff_matrix.shape[0]
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0, method="linear")
    out = []
    for i in range(diff_matrix.shape[1]):
        out.append({
            "point_estimate": float(point[i]), "ci_95": [float(lo[i]), float(hi[i])],
            "bootstrap_replicates": C.BOOTSTRAP_REPLICATES, "bootstrap_seed": C.BOOTSTRAP_SEED,
            "ci_method": "percentile_linear_two_sided", "exploratory": True,
            "n_participants": int(diff_matrix.shape[0]),
        })
    return out


def contrast_dict(vals, idx):
    return C.bootstrap_mean_ci(vals, idx)


def summarize_prediction(y_parts, pred, offsets):
    prim = np.zeros(20, dtype=np.float64)
    acc = np.zeros(20, dtype=np.float64)
    bal = np.zeros(20, dtype=np.float64)
    for pi in range(20):
        a, b = int(offsets[pi]), int(offsets[pi + 1])
        m = C.participant_metrics(y_parts[pi], pred[a:b])
        prim[pi] = m["primary"]; acc[pi] = m["accuracy"]; bal[pi] = m["balanced"]
    return prim, acc, bal


def pooled_metrics(y_all, pred):
    counts = np.bincount(y_all * 5 + pred, minlength=25).reshape(5, 5)
    per = []
    for c in range(5):
        tp = int(counts[c, c]); fp = int(counts[:, c].sum()) - tp; fn = int(counts[c, :].sum()) - tp
        per.append(C.f1_binary_counts(tp, fp, fn))
    prop = np.bincount(pred, minlength=5).astype(float) / len(pred)
    return {"per_class_f1": per, "pred_props": prop}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(_HERE / "CMJ_0C3H_PROTOCOL_FROZEN_V2_1.json"))
    ap.add_argument("--action-freeze-receipt", default=str(_HERE / "CMJ_0C3H_ACTION_LOGITS_FREEZE_RECEIPT.json"))
    ap.add_argument("--cmj0c2-private-root", required=True)
    ap.add_argument("--cmj0c3h-private-root", required=True)
    ap.add_argument("--cache-root", required=True)
    ap.add_argument("--public-out", default=str(_HERE / "CMJ_0C3H_VALIDATION_RESULTS.json"))
    ap.add_argument("--public-csv", default=str(_HERE / "CMJ_0C3H_VALIDATION_RESULTS_TABLE.csv"))
    ap.add_argument("--private-out", default=None)
    args = ap.parse_args()
    cpu_start = time.process_time()
    wall_start = time.perf_counter()
    proto_path = Path(args.protocol)
    proto = json.loads(proto_path.read_text())
    freeze_path = Path(args.action_freeze_receipt)
    freeze = json.loads(freeze_path.read_text())
    verify_frozen(proto, proto_path, freeze, freeze_path)
    cmj_root = Path(args.cmj0c2_private_root).resolve()
    eval_dir = cmj_root / "evaluation"
    out_root = Path(args.cmj0c3h_private_root).resolve()
    action_path = out_root / freeze["action_logits_file"]
    if not action_path.is_file():
        raise RuntimeError("frozen action logits file missing")
    if action_path.stat().st_size != int(freeze["action_logits_bytes"]) or C.sha256_file(action_path) != freeze["action_logits_sha256"]:
        raise RuntimeError("action logits hash/bytes mismatch")
    if list(freeze["action_names"]) != C.ALL_ACTION_NAMES:
        raise RuntimeError("action names/order mismatch")
    shape = tuple(int(x) for x in freeze["action_logits_shape"])
    if shape != (len(C.ALL_ACTION_NAMES), len(C.STREAMS), len(C.SEEDS), C.N_EPOCHS, 5):
        raise RuntimeError("action logits shape mismatch")

    # Verify historical public/private anchors and frozen score outputs (label-free).
    repo_root = _HERE.parents[2]
    pub_cmj = repo_root / "acmmm" / "paper_b" / "cmj0c2"
    mf = json.loads((pub_cmj / "CMJ_0C2_MODEL_FREEZE_RECEIPT.json").read_text())
    sf = json.loads((pub_cmj / "CMJ_0C2_SCORE_FREEZE_RECEIPT.json").read_text())
    rm = json.loads((pub_cmj / "CMJ_0C2_ROLE_MANIFEST.json").read_text())
    for name, rec in sf["outputs"].items():
        p = eval_dir / name
        if not p.is_file() or C.sha256_file(p) != rec["sha256"]:
            raise RuntimeError(f"saved CMJ-0C2 score output hash mismatch {name}")
    score_meta = json.loads((eval_dir / "validation_score_metadata_v1.json").read_text())
    if score_meta.get("labels_loaded_during_scoring") is not False or score_meta.get("validation_labels_file_opened") is not False:
        raise RuntimeError("historical label isolation metadata invalid")
    if score_meta.get("status") != "SCORES_FROZEN_BEFORE_LABELS":
        raise RuntimeError("historical score status invalid")
    val_ids = sorted(rm["validation"])
    if score_meta["validation_subject_ids"] != val_ids:
        raise RuntimeError("validation subject order mismatch")
    offsets = np.asarray(score_meta["validation_offsets"], dtype=np.int64)
    lengths = [int(x) for x in score_meta["validation_lengths"]]
    if len(offsets) != 21 or len(lengths) != 20 or int(offsets[-1]) != C.N_EPOCHS:
        raise RuntimeError("validation metadata offsets invalid")
    streams = list(score_meta["streams"])
    if streams != C.STREAMS:
        raise RuntimeError("stream order mismatch")
    arms = list(score_meta["arms"])
    arm_idx = {a: i for i, a in enumerate(arms)}
    policies = list(score_meta["detector_policies"])
    if policies != ["residual_ridge", "residual_mlp", "quality"]:
        raise RuntimeError("unexpected detector policy order")
    seeds = list(score_meta["seeds"])
    if seeds != C.SEEDS:
        raise RuntimeError("seed order mismatch")

    # Load frozen action logits (label-free) and saved CMJ-0C2 logits/ratios.
    act = np.load(action_path, mmap_mode="r")
    if tuple(act.shape) != shape:
        raise RuntimeError("action logits mmap shape mismatch")
    saved_npz = np.load(eval_dir / "validation_arm_logits_v1.npz", allow_pickle=False)
    saved_all = saved_npz["logits"]
    if saved_all.shape != (len(arms), 9, 3, C.N_EPOCHS, 5):
        raise RuntimeError("saved arm logits shape mismatch")
    existing = {a: np.asarray(saved_all[arm_idx[a]]).copy() for a in EXISTING_ARMS_TO_REPORT}
    del saved_all, saved_npz
    gc.collect()
    ratios = np.load(eval_dir / "validation_detection_ratios_v1.npz", allow_pickle=False)["ratios"]
    if ratios.shape != (3, 3, 9, C.N_EPOCHS, 4) or not np.isfinite(ratios).all():
        raise RuntimeError("saved detection ratios shape/finite invalid")

    # First point at which validation labels are read: after freeze receipt and action logits hash verified.
    labels_list = []
    for i, sid in enumerate(sorted(rm["validation"])):
        lab = read_labels(Path(args.cache_root), "validation", sid, allow_dev_test_labels=False).astype(np.int64)
        if len(lab) != int(offsets[i + 1] - offsets[i]):
            raise RuntimeError("validation label length mismatch")
        labels_list.append(lab)
    y_all = np.concatenate(labels_list)
    y_parts = [y_all[int(offsets[i]):int(offsets[i + 1])] for i in range(20)]
    labels_loaded_after_freeze = True

    idx = C.make_bootstrap_idx()
    counts = np.zeros((C.BOOTSTRAP_REPLICATES, C.N_PARTICIPANTS), dtype=np.float64)
    np.add.at(counts, (np.repeat(np.arange(C.BOOTSTRAP_REPLICATES), C.N_PARTICIPANTS), idx.reshape(-1)), 1.0)
    true_props = np.bincount(y_all, minlength=5).astype(float) / len(y_all)

    # Precompute action predictions and per-participant metrics.
    n_act = len(C.ALL_ACTION_NAMES)
    pred_act = np.empty((n_act, 9, 3, C.N_EPOCHS), dtype=np.uint8)
    ce_epoch_primary = np.empty((21, 9, 3, C.N_EPOCHS), dtype=np.float32)
    prim = np.zeros((n_act, 9, 3, 20), dtype=np.float64)
    acc = np.zeros_like(prim); bal = np.zeros_like(prim); fixed5 = np.zeros_like(prim)
    ce_part = np.zeros_like(prim)
    per_class_pooled = np.zeros((n_act, 9, 3, 5), dtype=np.float64)
    pred_props = np.zeros((n_act, 9, 3, 5), dtype=np.float64)
    for ai in range(n_act):
        for sti in range(9):
            for sdi in range(3):
                lg = np.asarray(act[ai, sti, sdi], dtype=np.float32)
                if not np.isfinite(lg).all():
                    raise RuntimeError("non-finite action logits")
                pred = np.argmax(lg, axis=-1).astype(np.uint8)
                pred_act[ai, sti, sdi] = pred
                ce_ep = C.ce_epoch_nats(lg, y_all).astype(np.float32)
                if ai < 21:
                    ce_epoch_primary[ai, sti, sdi] = ce_ep
                pooled = pooled_metrics(y_all, pred)
                per_class_pooled[ai, sti, sdi] = pooled["per_class_f1"]
                pred_props[ai, sti, sdi] = pooled["pred_props"]
                for pi in range(20):
                    a, b = int(offsets[pi]), int(offsets[pi + 1])
                    m = C.participant_metrics(y_parts[pi], pred[a:b])
                    prim[ai, sti, sdi, pi] = m["primary"]
                    acc[ai, sti, sdi, pi] = m["accuracy"]
                    bal[ai, sti, sdi, pi] = m["balanced"]
                    fixed5[ai, sti, sdi, pi] = m["fixed5"]
                    ce_part[ai, sti, sdi, pi] = float(ce_ep[a:b].mean())

    # Existing saved CMJ-0C2 arm summaries.
    ext = {}
    for arm in EXISTING_ARMS_TO_REPORT:
        lg = existing[arm]
        ext[arm] = {
            "primary": np.zeros((9, 3, 20), dtype=np.float64),
            "acc": np.zeros((9, 3, 20), dtype=np.float64),
            "bal": np.zeros((9, 3, 20), dtype=np.float64),
            "ce": np.zeros((9, 3, 20), dtype=np.float64),
            "per_class_pooled": np.zeros((9, 3, 5), dtype=np.float64),
            "pred_props": np.zeros((9, 3, 5), dtype=np.float64),
        }
        for sti in range(9):
            for sdi in range(3):
                l = np.asarray(lg[sti, sdi], dtype=np.float32)
                if not np.isfinite(l).all():
                    raise RuntimeError(f"non-finite existing arm logits {arm}")
                pred = np.argmax(l, axis=-1).astype(np.uint8)
                ce_ep = C.ce_epoch_nats(l, y_all)
                pooled = pooled_metrics(y_all, pred)
                ext[arm]["per_class_pooled"][sti, sdi] = pooled["per_class_f1"]
                ext[arm]["pred_props"][sti, sdi] = pooled["pred_props"]
                for pi in range(20):
                    a, b = int(offsets[pi]), int(offsets[pi + 1])
                    m = C.participant_metrics(y_parts[pi], pred[a:b])
                    ext[arm]["primary"][sti, sdi, pi] = m["primary"]
                    ext[arm]["acc"][sti, sdi, pi] = m["accuracy"]
                    ext[arm]["bal"][sti, sdi, pi] = m["balanced"]
                    ext[arm]["ce"][sti, sdi, pi] = float(ce_ep[a:b].mean())

    del existing
    gc.collect()

    # Seed-averaged per-participant primary arrays.
    seedavg = prim.mean(axis=2)  # (A,9,20)
    seedavg_acc = acc.mean(axis=2)
    seedavg_bal = bal.mean(axis=2)
    seedavg_ce = ce_part.mean(axis=2)
    ext_seedavg = {a: ext[a]["primary"].mean(axis=1) for a in EXISTING_ARMS_TO_REPORT}
    ext_seedavg_ce = {a: ext[a]["ce"].mean(axis=1) for a in EXISTING_ARMS_TO_REPORT}
    source_seed = seedavg[0]
    quality_seed = ext_seedavg["predicted_latent_ridge_quality_guided"]
    residual_seed = ext_seedavg["predicted_latent_ridge_residual_ridge_guided"]
    corrupt_streams = list(range(1, 9))

    # Cross-fitted fixed-action selection (CFFA): select on 19 participants, score held-out participant.
    F = prim[:21]  # (21,9,3,20)
    CE = ce_part[:21]
    cffa_action = np.zeros((9, 3, 20), dtype=np.int16)
    cffa_score = np.zeros((9, 3, 20), dtype=np.float64)
    for sti in range(9):
        for sdi in range(3):
            for p in range(20):
                mask = np.ones(20, dtype=bool); mask[p] = False
                means = F[:, sti, sdi, mask].mean(axis=1)
                a = int(np.argmax(means))  # canonical first occurrence tie
                cffa_action[sti, sdi, p] = a
                cffa_score[sti, sdi, p] = F[a, sti, sdi, p]
    cffa_seedavg = cffa_score.mean(axis=1)  # (9,20)

    # Cross-fitted interior interpolation selection (12 interior partial actions).
    interior_idx = C.INTERIOR_ACTION_INDICES
    interior_action = np.zeros((9, 3, 20), dtype=np.int16)
    interior_partial = np.zeros((9, 3, 20), dtype=np.float64)
    interior_gain_max = np.zeros((9, 3, 20), dtype=np.float64)
    interior_gain_source = np.zeros((9, 3, 20), dtype=np.float64)
    interior_gain_full = np.zeros((9, 3, 20), dtype=np.float64)
    for sti in range(9):
        for sdi in range(3):
            for p in range(20):
                mask = np.ones(20, dtype=bool); mask[p] = False
                means = F[interior_idx, sti, sdi][:, mask].mean(axis=1)
                loc = int(np.argmax(means))
                a = interior_idx[loc]
                interior_action[sti, sdi, p] = a
                meta = C.parse_action(C.PRIMARY_ACTIONS[a])
                full_idx = C.ACTION_INDEX[C.action_for("full_replace", meta["target"])]
                part = F[a, sti, sdi, p]
                src = F[0, sti, sdi, p]
                full = F[full_idx, sti, sdi, p]
                interior_partial[sti, sdi, p] = part
                interior_gain_max[sti, sdi, p] = part - max(src, full)
                interior_gain_source[sti, sdi, p] = part - src
                interior_gain_full[sti, sdi, p] = part - full
    interior_gain_max_seed = interior_gain_max.mean(axis=1)
    interior_gain_source_seed = interior_gain_source.mean(axis=1)
    interior_gain_full_seed = interior_gain_full.mean(axis=1)
    interior_partial_seed = interior_partial.mean(axis=1)

    # Stream-global CE and Macro-F1 label-informed oracles (same-cohort; strictly diagnostic).
    macro_action = np.zeros((9, 3), dtype=np.int16)
    macro_score = np.zeros((9, 3, 20), dtype=np.float64)
    ce_action = np.zeros((9, 3), dtype=np.int16)
    ce_f1_score = np.zeros((9, 3, 20), dtype=np.float64)
    ce_selected_ce = np.zeros((9, 3, 20), dtype=np.float64)
    for sti in range(9):
        for sdi in range(3):
            a_m = int(np.argmax(F[:, sti, sdi, :].mean(axis=1)))
            macro_action[sti, sdi] = a_m
            macro_score[sti, sdi, :] = F[a_m, sti, sdi, :]
            a_c = int(np.argmin(CE[:, sti, sdi, :].mean(axis=1)))
            ce_action[sti, sdi] = a_c
            ce_f1_score[sti, sdi, :] = F[a_c, sti, sdi, :]
            ce_selected_ce[sti, sdi, :] = CE[a_c, sti, sdi, :]
    macro_seed = macro_score.mean(axis=1)
    ce_seed = ce_f1_score.mean(axis=1)
    ce_selected_ce_seed = ce_selected_ce.mean(axis=1)

    # Pointwise CE oracle (per-epoch argmin CE over 21 primary actions; diagnostic only).
    pw_primary = np.zeros((9, 3, 20), dtype=np.float64)
    pw_acc = np.zeros((9, 3, 20), dtype=np.float64)
    pw_ce = np.zeros((9, 3, 20), dtype=np.float64)
    pw_props = np.zeros((9, 3, 5), dtype=np.float64)
    pw_action_counts = np.zeros((9, 3, 21), dtype=np.int64)
    for sti in range(9):
        for sdi in range(3):
            ce_mat = np.asarray(ce_epoch_primary[:, sti, sdi, :], dtype=np.float64)
            a_sel = np.argmin(ce_mat, axis=0)
            pw_action_counts[sti, sdi] = np.bincount(a_sel, minlength=21)
            idx_epoch = np.arange(C.N_EPOCHS)
            min_ce = ce_mat[a_sel, idx_epoch]
            pred_sel = np.empty(C.N_EPOCHS, dtype=np.uint8)
            for a in range(21):
                m_a = a_sel == a
                if np.any(m_a):
                    pred_sel[m_a] = pred_act[a, sti, sdi, m_a]
            pw_props[sti, sdi] = np.bincount(pred_sel, minlength=5).astype(float) / C.N_EPOCHS
            for pi in range(20):
                a, b = int(offsets[pi]), int(offsets[pi + 1])
                m = C.participant_metrics(y_parts[pi], pred_sel[a:b])
                pw_primary[sti, sdi, pi] = m["primary"]
                pw_acc[sti, sdi, pi] = m["accuracy"]
                pw_ce[sti, sdi, pi] = float(min_ce[a:b].mean())
    pw_seed = pw_primary.mean(axis=1)
    pw_ce_seed = pw_ce.mean(axis=1)

    # Gate contrasts (participant-level seed-averaged; equal participants and 8 corruptions).
    source_clean_deficit_quality_vals = source_seed[0] - quality_seed[0]
    source_clean_deficit_cffa_vals = source_seed[0] - cffa_seedavg[0]
    clean_deficit_quality = contrast_dict(source_clean_deficit_quality_vals, idx)
    clean_deficit_cffa = contrast_dict(source_clean_deficit_cffa_vals, idx)
    H4_pass = bool(clean_deficit_quality["point_estimate"] <= C.CLEAN_DEFICIT_MAX and clean_deficit_cffa["point_estimate"] <= C.CLEAN_DEFICIT_MAX)

    def gate_from_participant_deltas(delta_by_stream):
        per_cond = {}
        for sti in corrupt_streams:
            cond = C.CONDITIONS[sti - 1]
            ci = contrast_dict(delta_by_stream[sti], idx)
            ci["condition"] = cond
            per_cond[cond] = ci
        agg_vals = np.mean(np.stack([delta_by_stream[sti] for sti in corrupt_streams], axis=0), axis=0)
        agg = contrast_dict(agg_vals, idx)
        passed = bool(agg["point_estimate"] >= C.GATE_THRESHOLD and agg["ci_95"][0] > 0.0)
        per_cond_pass = {c: bool(v["point_estimate"] >= C.GATE_THRESHOLD and v["ci_95"][0] > 0.0) for c, v in per_cond.items()}
        return {"aggregate_equal_weight_eight_corruptions": agg, "pass": passed, "per_condition": per_cond, "per_condition_pass": per_cond_pass}

    # H1: CFFA vs quality-guided ridge.
    h1_deltas = {sti: cffa_seedavg[sti] - quality_seed[sti] for sti in range(9)}
    H1 = gate_from_participant_deltas(h1_deltas)
    H1["rule"] = "cross-fitted fixed-action selection (CFFA, select on 19 participants, evaluate excluded participant) primary F1 gain >=0.03 over quality-guided ridge; aggregate equal-weight across 8 corruptions; participant-paired 95% CI lower >0."
    H1["cffa_vs_source_only"] = gate_from_participant_deltas({sti: cffa_seedavg[sti] - source_seed[sti] for sti in range(9)})
    H1_clean = contrast_dict(cffa_seedavg[0] - quality_seed[0], idx)
    H1["clean_descriptive_cffa_minus_quality"] = H1_clean

    # H2: cross-fitted interior interpolation gain over both endpoints.
    h2_deltas = {sti: interior_gain_max_seed[sti] for sti in range(9)}
    H2 = gate_from_participant_deltas(h2_deltas)
    H2["rule"] = "cross-fitted interior interpolation action (select on 19 participants among 12 interior alpha in {0.25,0.5,0.75} actions; evaluate excluded participant) gain over max(Source-Only, full_replace_m endpoint for selected target modality) >=0.03 primary F1; aggregate equal-weight across 8 corruptions; paired 95% CI lower >0."
    H2["gain_vs_source_only_endpoint"] = gate_from_participant_deltas({sti: interior_gain_source_seed[sti] for sti in range(9)})
    H2["gain_vs_full_replace_endpoint"] = gate_from_participant_deltas({sti: interior_gain_full_seed[sti] for sti in range(9)})
    H2["clean_descriptive_interior_gain_max"] = contrast_dict(interior_gain_max_seed[0], idx)

    # H3: stream-global Macro-F1 label oracle vs CFFA fixed-action selection (diagnostic only).
    h3_deltas = {sti: macro_seed[sti] - cffa_seedavg[sti] for sti in range(9)}
    H3 = gate_from_participant_deltas(h3_deltas)
    H3["rule"] = "stream-global Macro-F1 label oracle (one action per stream/seed maximizing full-cohort participant-equal primary F1) gain over cross-fitted fixed-action selection CFFA >=0.03; aggregate equal-weight across 8 corruptions; paired 95% CI lower >0; diagnostic only, not deployable."
    H3["oracle_vs_quality_guided_ridge"] = gate_from_participant_deltas({sti: macro_seed[sti] - quality_seed[sti] for sti in range(9)})
    H3["oracle_vs_source_only"] = gate_from_participant_deltas({sti: macro_seed[sti] - source_seed[sti] for sti in range(9)})
    H3["ce_stream_oracle_vs_cffa"] = gate_from_participant_deltas({sti: ce_seed[sti] - cffa_seedavg[sti] for sti in range(9)})
    H3["ce_stream_oracle_vs_quality"] = gate_from_participant_deltas({sti: ce_seed[sti] - quality_seed[sti] for sti in range(9)})

    # Same-cohort best-action bootstrap distinction: fixed-selected-action vs selection-recomputed.
    # Fixed-selected-action CIs for oracle score and gain vs CFFA (participant bootstrap, actions fixed).
    fixed_oracle_score = {c: contrast_dict(macro_seed[sti], idx) for sti, c in enumerate(C.STREAMS)}
    fixed_oracle_gain = {c: contrast_dict(macro_seed[sti] - cffa_seedavg[sti], idx) for sti, c in enumerate(C.STREAMS)}
    macro_agg_vals = np.mean(np.stack([macro_seed[sti] for sti in corrupt_streams], axis=0), axis=0)
    macro_gain_agg_vals = np.mean(np.stack([macro_seed[sti] - cffa_seedavg[sti] for sti in corrupt_streams], axis=0), axis=0)
    macro_score_agg_fixed = contrast_dict(macro_agg_vals, idx)
    macro_gain_agg_fixed = contrast_dict(macro_gain_agg_vals, idx)
    # Selection-recomputed bootstrap using same idx/counts, re-selecting action on each resample.
    n_boot = C.BOOTSTRAP_REPLICATES
    macro_recomp_score = np.zeros((n_boot, 9), dtype=np.float64)
    macro_recomp_gain = np.zeros((n_boot, 9), dtype=np.float64)
    ce_recomp_f1 = np.zeros((n_boot, 9), dtype=np.float64)
    ce_recomp_f1_gain = np.zeros((n_boot, 9), dtype=np.float64)
    ce_recomp_ce = np.zeros((n_boot, 9), dtype=np.float64)
    for sti in range(9):
        Fs = F[:, sti, :, :]
        CEs = CE[:, sti, :, :]
        MF = (counts @ Fs.reshape(21 * 3, 20).T) / 20.0
        MF = MF.reshape(n_boot, 21, 3)
        a_macro_b = np.argmax(MF, axis=1)
        score_m = np.max(MF, axis=1)  # (B,3)
        MC = (counts @ CEs.reshape(21 * 3, 20).T) / 20.0
        MC = MC.reshape(n_boot, 21, 3)
        a_ce_b = np.argmin(MC, axis=1)
        selected_ce = np.min(MC, axis=1)
        selected_f1_ce = np.take_along_axis(MF, a_ce_b[:, None, :], axis=1)[:, 0, :]
        cb = (counts @ cffa_score[sti].T) / 20.0  # (B,3)
        macro_recomp_score[:, sti] = score_m.mean(axis=1)
        macro_recomp_gain[:, sti] = (score_m - cb).mean(axis=1)
        ce_recomp_f1[:, sti] = selected_f1_ce.mean(axis=1)
        ce_recomp_f1_gain[:, sti] = (selected_f1_ce - cb).mean(axis=1)
        ce_recomp_ce[:, sti] = selected_ce.mean(axis=1)

    def recomp_summary(arr_per_stream, streams_sel):
        vals = arr_per_stream[:, streams_sel].mean(axis=1)
        lo, hi = np.quantile(vals, [0.025, 0.975], method="linear")
        return {"bootstrap_mean": float(vals.mean()), "ci_95": [float(lo), float(hi)],
                "bootstrap_replicates": C.BOOTSTRAP_REPLICATES, "bootstrap_seed": C.BOOTSTRAP_SEED,
                "ci_method": "percentile_linear_two_sided", "exploratory": True,
                "selection_recomputed": True, "n_participants": 20}

    same_cohort_bootstrap = {
        "definitions": {
            "fixed_selected_action": "Select the best action once per stream/seed on the full 20-participant cohort, hold that action fixed across participant bootstrap resamples, and resample paired participant metrics using shared PCG64(2030) idx matrix.",
            "selection_recomputed": "For each bootstrap resample of 20 participants, re-select the action on the resampled participant set using the same selection criterion and canonical tie order, then evaluate on the same resample; captures same-cohort selection optimism/dependence not present in fixed-selected-action CI.",
        },
        "macro_f1_oracle": {
            "aggregate_corruptions_fixed_selected_action_score": macro_score_agg_fixed,
            "aggregate_corruptions_selection_recomputed_score": recomp_summary(macro_recomp_score, corrupt_streams),
            "aggregate_corruptions_fixed_selected_action_gain_vs_cffa": macro_gain_agg_fixed,
            "aggregate_corruptions_selection_recomputed_gain_vs_cffa": recomp_summary(macro_recomp_gain, corrupt_streams),
            "clean_fixed_selected_action_score": fixed_oracle_score["clean"],
            "clean_selection_recomputed_score": recomp_summary(macro_recomp_score, [0]),
            "per_condition": {
                C.STREAMS[sti]: {
                    "fixed_selected_action_score": fixed_oracle_score[C.STREAMS[sti]],
                    "selection_recomputed_score": recomp_summary(macro_recomp_score, [sti]),
                    "fixed_selected_action_gain_vs_cffa": fixed_oracle_gain[C.STREAMS[sti]],
                    "selection_recomputed_gain_vs_cffa": recomp_summary(macro_recomp_gain, [sti]),
                } for sti in range(9)
            },
        },
        "ce_stream_oracle": {
            "aggregate_corruptions_fixed_selected_action_f1": contrast_dict(np.mean(np.stack([ce_seed[sti] for sti in corrupt_streams], axis=0), axis=0), idx),
            "aggregate_corruptions_selection_recomputed_f1": recomp_summary(ce_recomp_f1, corrupt_streams),
            "aggregate_corruptions_fixed_selected_action_f1_gain_vs_cffa": contrast_dict(np.mean(np.stack([ce_seed[sti] - cffa_seedavg[sti] for sti in corrupt_streams], axis=0), axis=0), idx),
            "aggregate_corruptions_selection_recomputed_f1_gain_vs_cffa": recomp_summary(ce_recomp_f1_gain, corrupt_streams),
            "aggregate_corruptions_fixed_selected_action_ce_nats": contrast_dict(np.mean(np.stack([ce_selected_ce_seed[sti] for sti in corrupt_streams], axis=0), axis=0), idx),
            "aggregate_corruptions_selection_recomputed_ce_nats": recomp_summary(ce_recomp_ce, corrupt_streams),
            "per_condition": {
                C.STREAMS[sti]: {
                    "fixed_selected_action_f1": contrast_dict(ce_seed[sti], idx),
                    "selection_recomputed_f1": recomp_summary(ce_recomp_f1, [sti]),
                    "fixed_selected_action_f1_gain_vs_cffa": contrast_dict(ce_seed[sti] - cffa_seedavg[sti], idx),
                    "selection_recomputed_f1_gain_vs_cffa": recomp_summary(ce_recomp_f1_gain, [sti]),
                } for sti in range(9)
            },
        },
    }

    # Pointwise CE oracle diagnostic (not deployable; not used to qualify practical method development).
    pw_gain_quality = {sti: pw_seed[sti] - quality_seed[sti] for sti in range(9)}
    pw_gain_source = {sti: pw_seed[sti] - source_seed[sti] for sti in range(9)}
    pw_vs_quality = gate_from_participant_deltas(pw_gain_quality)
    pw_vs_source = gate_from_participant_deltas(pw_gain_source)
    pointwise_qualifies = bool(pw_vs_quality["pass"])
    pointwise_summary = {
        "driver": "pointwise CE oracle (per-epoch argmin natural-log CE over 21 primary actions; strictly diagnostic, not deployable; cannot alone qualify practical method development)",
        "gain_vs_quality_guided_ridge": pw_vs_quality,
        "gain_vs_source_only": pw_vs_source,
        "pointwise_qualifies_threshold_rule": "aggregate equal-weight 8-corruption F1 gain >=0.03 with paired 95% CI lower >0",
        "pointwise_qualifies": pointwise_qualifies,
        "ce_nats_mean_corrupted_aggregate": float(np.mean([pw_ce_seed[sti].mean() for sti in corrupt_streams])),
        "selected_action_counts_total_corrupted": pw_action_counts[corrupt_streams].sum(axis=(0, 1)).astype(int).tolist(),
        "pointwise_action_order": C.PRIMARY_ACTIONS,
    }

    H3_diag_pass = bool(H3["pass"])
    headroom_classification = C.classify_headroom(H1["pass"], H2["pass"], H3_diag_pass, H4_pass, pointwise_qualifies)

    # Fixed action table (all 25 actions x 9 streams), CIs vs Source-Only and quality-guided ridge.
    acts_list = C.ALL_ACTION_NAMES
    fixed_table = {}
    csv_rows = []
    # Build participant diff matrices shape (20, 25*9) for batch bootstrap.
    keys = [(ai, sti) for ai in range(25) for sti in range(9)]
    diff_source = np.stack([seedavg[ai, sti] - source_seed[sti] for ai, sti in keys], axis=1)
    diff_quality = np.stack([seedavg[ai, sti] - quality_seed[sti] for ai, sti in keys], axis=1)
    ci_fixed = batch_bootstrap_ci(np.stack([seedavg[ai, sti] for ai, sti in keys], axis=1), counts)
    ci_diff_source = batch_bootstrap_ci(diff_source, counts)
    ci_diff_quality = batch_bootstrap_ci(diff_quality, counts)
    for ki, (ai, sti) in enumerate(keys):
        aname = acts_list[ai]; sname = C.STREAMS[sti]
        pooled = per_class_pooled[ai, sti].mean(axis=0)
        props = pred_props[ai, sti].mean(axis=0)
        collapse = bool(float(props.max()) >= 0.50)
        row = {
            "action": aname, "stream": sname,
            "primary_f1": ci_fixed[ki],
            "accuracy_mean_across_seeds": float(seedavg_acc[ai, sti].mean()),
            "balanced_accuracy_mean_across_seeds": float(seedavg_bal[ai, sti].mean()),
            "mean_ce_nats": float(seedavg_ce[ai, sti].mean()),
            "per_class_f1_pooled_mean_across_seeds": [float(x) for x in pooled],
            "predicted_class_proportions_mean_across_seeds": [float(x) for x in props],
            "true_class_proportions": [float(x) for x in true_props],
            "majority_class_collapse_flag": collapse,
            "gain_vs_source_only": ci_diff_source[ki],
            "gain_vs_quality_guided_ridge": ci_diff_quality[ki],
        }
        fixed_table.setdefault(aname, {})[sname] = row
        csv_rows.append({
            "action": aname, "stream": sname,
            "primary_f1": row["primary_f1"]["point_estimate"],
            "ci95_low": row["primary_f1"]["ci_95"][0], "ci95_high": row["primary_f1"]["ci_95"][1],
            "accuracy": row["accuracy_mean_across_seeds"],
            "balanced_accuracy": row["balanced_accuracy_mean_across_seeds"],
            "mean_ce_nats": row["mean_ce_nats"],
            "per_class_f1_0": pooled[0], "per_class_f1_1": pooled[1], "per_class_f1_2": pooled[2],
            "per_class_f1_3": pooled[3], "per_class_f1_4": pooled[4],
            "collapse_flag": int(collapse),
            "gain_vs_source_only": row["gain_vs_source_only"]["point_estimate"],
            "gain_vs_quality_ridge": row["gain_vs_quality_guided_ridge"]["point_estimate"],
        })

    # Existing arm control summaries.
    existing_summary = {}
    for arm in EXISTING_ARMS_TO_REPORT:
        arm_summary = {}
        for sti, stream in enumerate(C.STREAMS):
            sv = ext_seedavg[arm][sti]
            ci = contrast_dict(sv, idx)
            props = ext[arm]["pred_props"][sti].mean(axis=0)
            arm_summary[stream] = {
                "primary_f1": ci,
                "accuracy_mean_across_seeds": float(ext[arm]["acc"][sti].mean()),
                "balanced_accuracy_mean_across_seeds": float(ext[arm]["bal"][sti].mean()),
                "mean_ce_nats": float(ext_seedavg_ce[arm][sti].mean()),
                "per_class_f1_pooled_mean_across_seeds": [float(x) for x in ext[arm]["per_class_pooled"][sti].mean(axis=0)],
                "predicted_class_proportions_mean_across_seeds": [float(x) for x in props],
                "majority_class_collapse_flag": bool(float(props.max()) >= 0.50),
                "gain_vs_source_only": contrast_dict(sv - source_seed[sti], idx),
            }
        existing_summary[arm] = arm_summary

    # Clean action sensitivity and H4.
    clean_action_sensitivity = {}
    for ai, aname in enumerate(acts_list):
        sv = seedavg[ai, 0]
        ci = contrast_dict(sv, idx)
        deficit = contrast_dict(source_seed[0] - sv, idx)
        clean_action_sensitivity[aname] = {
            "primary_f1": ci, "source_only_minus_action": deficit,
            "accuracy_mean_across_seeds": float(seedavg_acc[ai, 0].mean()),
            "per_class_f1_pooled_mean_across_seeds": [float(x) for x in per_class_pooled[ai, 0].mean(axis=0)],
            "predicted_class_proportions_mean_across_seeds": [float(x) for x in pred_props[ai, 0].mean(axis=0)],
            "collapse_flag": bool(float(pred_props[ai, 0].mean(axis=0).max()) >= 0.50),
        }
    H4 = {
        "rule": "clean preservation constraint <=0.01 primary F1 deficit; pass iff clean deficit (Source-Only minus arm) <=0.01 for quality-guided ridge AND cross-fitted fixed-action selection; clean-action sensitivity reported for all actions without claiming a deployable policy.",
        "clean_deficit_quality_guided_ridge": clean_deficit_quality,
        "clean_deficit_cffa_selected_action": clean_deficit_cffa,
        "pass": H4_pass,
        "clean_deficit_source_only_minus_cffa_detail": clean_deficit_cffa,
        "clean_action_sensitivity": clean_action_sensitivity,
        "clean_interior_gain_max": H2["clean_descriptive_interior_gain_max"],
        "clean_stream_source_only_f1": contrast_dict(source_seed[0], idx),
        "clean_stream_quality_guided_ridge_f1": contrast_dict(quality_seed[0], idx),
        "clean_stream_quality_oracle_selected_action": [C.PRIMARY_ACTIONS[int(a)] for a in macro_action[0]],
        "clean_stream_macro_oracle_fixed_score": fixed_oracle_score["clean"],
        "clean_note": "No deployable policy is claimed; clean-action sensitivity characterizes intervention risk on clean data.",
    }

    # Partial alpha curves for true corrupted target k and for all fixed actions; interior retention task utility.
    alpha_curve_true_k = {}
    interior_retention_true_k = {}
    for sti, cond in enumerate(C.CONDITIONS, start=1):
        target = C.CONDITION_TARGET[cond]
        curve = {}
        for alpha in C.ALPHA_GRID:
            if alpha == 0.0:
                aname = "source_only"
            elif alpha == 1.0:
                aname = C.action_for("full_replace", target)
            else:
                aname = C.action_for("partial", target, alpha)
            ai = C.ACTION_INDEX[aname]
            curve[f"{alpha:.2f}"] = {"action": aname, "primary_f1": contrast_dict(seedavg[ai, sti], idx)}
        alpha_curve_true_k[cond] = curve
        # Per-participant seed-averaged max interior vs max endpoints, task-utility diagnostic only.
        interior_names = [C.action_for("partial", target, a) for a in C.ALPHA_INTERIOR]
        interior_vals = np.stack([seedavg[C.ACTION_INDEX[a], sti] for a in interior_names], axis=0)
        best_interior = np.max(interior_vals, axis=0)
        endpoints_max = np.maximum(seedavg[0, sti], seedavg[C.ACTION_INDEX[C.action_for("full_replace", target)], sti])
        gain_p = best_interior - endpoints_max
        interior_retention_true_k[cond] = contrast_dict(gain_p, idx)
        interior_retention_true_k[cond]["interpretation"] = "task-utility difference in primary F1; not evidence of private-information preservation"

    # Attribution/intervention disagreement from saved detection ratios and policy-guided action composition.
    policy_results = {}
    for pi, policy in enumerate(policies):
        pol_cond = {}
        for ci, cond in enumerate(C.CONDITIONS):
            sti = 1 + ci
            true_mi = C.MODALITIES.index(C.CONDITION_TARGET[cond])
            trig = np.zeros((3, 20)); correct = np.zeros((3, 20)); missed = np.zeros((3, 20)); wrong = np.zeros((3, 20))
            for sdi in range(3):
                rat = ratios[pi, sdi, sti]
                maxr = rat.max(axis=1); pred_m = rat.argmax(axis=1); trigger = maxr > 1.0
                for p in range(20):
                    a, b = int(offsets[p]), int(offsets[p + 1])
                    tr = trigger[a:b]; pm = pred_m[a:b]
                    trig[sdi, p] = float(np.mean(tr))
                    correct[sdi, p] = float(np.mean(tr & (pm == true_mi)))
                    missed[sdi, p] = float(np.mean(~tr))
                    wrong[sdi, p] = float(np.mean(tr & (pm != true_mi)))
            pol_cond[cond] = {
                "trigger_rate": contrast_dict(trig.mean(axis=0), idx),
                "correct_localization": contrast_dict(correct.mean(axis=0), idx),
                "missed_detection": contrast_dict(missed.mean(axis=0), idx),
                "wrong_modality_intervention": contrast_dict(wrong.mean(axis=0), idx),
                "target_disagreement_among_triggered": contrast_dict(
                    np.where(trig.mean(axis=0) > 0, wrong.mean(axis=0) / np.maximum(trig.mean(axis=0), 1e-12), 0.0), idx),
            }
        # Clean false positives.
        clean_fp = np.zeros((3, 20))
        for sdi in range(3):
            rat0 = ratios[pi, sdi, 0]
            trigger = rat0.max(axis=1) > 1.0
            for p in range(20):
                a, b = int(offsets[p]), int(offsets[p + 1])
                clean_fp[sdi, p] = float(np.mean(trigger[a:b]))
        policy_results[policy] = {
            "conditions": pol_cond,
            "clean_false_positive_rate": contrast_dict(clean_fp.mean(axis=0), idx),
        }
    # Policy-guided action performance and cost of disagreement vs corruption-oracle same family on true k.
    policy_guided = {}
    family_to_action_names = {
        "mask": {m: C.action_for("mask", m) for m in C.MODALITIES},
        "full_replace": {m: C.action_for("full_replace", m) for m in C.MODALITIES},
        "partial_a025": {m: C.action_for("partial", m, 0.25) for m in C.MODALITIES},
        "partial_a050": {m: C.action_for("partial", m, 0.50) for m in C.MODALITIES},
        "partial_a075": {m: C.action_for("partial", m, 0.75) for m in C.MODALITIES},
    }
    for pi, policy in enumerate(policies):
        policy_guided[policy] = {}
        for fam in C.POLICY_FAMILIES:
            map_by_mod = np.array([C.ACTION_INDEX[family_to_action_names[fam][m]] for m in C.MODALITIES], dtype=np.int16)
            fam_cond = {}
            for sti in range(9):
                stream = C.STREAMS[sti]
                pg_primary = np.zeros((3, 20))
                for sdi in range(3):
                    rat = ratios[pi, sdi, sti]
                    maxr = rat.max(axis=1); pred_m = rat.argmax(axis=1); trigger = maxr > 1.0
                    act_idx_epoch = np.where(trigger, map_by_mod[pred_m], 0)
                    # Gather selected predictions for this stream/seed.
                    pred_flat = pred_act[:, sti, sdi, :]
                    pred_sel = pred_flat[act_idx_epoch, np.arange(C.N_EPOCHS)]
                    for p in range(20):
                        a, b = int(offsets[p]), int(offsets[p + 1])
                        m = C.participant_metrics(y_parts[p], pred_sel[a:b])
                        pg_primary[sdi, p] = m["primary"]
                pg_seed = pg_primary.mean(axis=0)
                entry = {"primary_f1": contrast_dict(pg_seed, idx)}
                if sti > 0:
                    target = C.CONDITION_TARGET[stream]
                    a_oracle = C.ACTION_INDEX[family_to_action_names[fam][target]]
                    oracle_seed = seedavg[a_oracle, sti]
                    entry["corruption_oracle_same_family_f1"] = contrast_dict(oracle_seed, idx)
                    entry["oracle_minus_policy_guided_disagreement_cost"] = contrast_dict(oracle_seed - pg_seed, idx)
                else:
                    entry["clean_source_only_minus_policy_guided_deficit"] = contrast_dict(source_seed[0] - pg_seed, idx)
                fam_cond[stream] = entry
            policy_guided[policy][fam] = fam_cond

    # Policy-guided parity vs saved historical guided arms for quality/residual full-replace.
    policy_guided_parity = {}
    for policy, arm_name in [
        ("quality", "predicted_latent_ridge_quality_guided"),
        ("residual_ridge", "predicted_latent_ridge_residual_ridge_guided"),
        ("residual_mlp", "predicted_latent_ridge_residual_mlp_guided"),
    ]:
        max_diff = 0.0
        for sti in range(9):
            pg_seed = np.array([policy_guided[policy]["full_replace"][C.STREAMS[sti]]["primary_f1"]["point_estimate"]])
            max_diff = max(max_diff, abs(float(pg_seed[0]) - float(ext_seedavg[arm_name][sti].mean())))
        policy_guided_parity[policy] = {"arm": arm_name, "max_abs_primary_f1_difference": max_diff, "matches": max_diff < 1e-10}

    # Action-space sensitivity summaries.
    family_of_action = {}
    for a in acts_list:
        info = C.parse_action(a)
        fam = info["family"]
        if fam == "partial":
            fam = f"partial_a{int(round(info['alpha'] * 100)):03d}"
        family_of_action[a] = fam
    action_family_summary = {}
    for fam in ["source_only", "mask", "full_replace", "partial_a025", "partial_a050", "partial_a075", "mean_impute"]:
        rows = []
        for a in acts_list:
            if family_of_action[a] == fam:
                vals = [seedavg[C.ACTION_INDEX[a], sti].mean() for sti in corrupt_streams]
                rows.append({"action": a, "mean_corrupted_f1": float(np.mean(vals)),
                             "min_corrupted_f1": float(np.min(vals)), "max_corrupted_f1": float(np.max(vals))})
        action_family_summary[fam] = rows
    # Oracle action disagreement CE vs Macro-F1.
    macro_actions_by_seed = [[C.PRIMARY_ACTIONS[int(macro_action[sti, sdi])] for sdi in range(3)] for sti in range(9)]
    ce_actions_by_seed = [[C.PRIMARY_ACTIONS[int(ce_action[sti, sdi])] for sdi in range(3)] for sti in range(9)]
    ce_macro_disagree = sum(1 for sti in range(9) for sdi in range(3) if macro_action[sti, sdi] != ce_action[sti, sdi])
    # Best fixed action per corrupted condition/seed by full-cohort primary F1 (same-cohort diagnostic).
    best_fixed_by_condition = {}
    for sti in corrupt_streams:
        cond = C.STREAMS[sti]
        best_fixed_by_condition[cond] = {
            "per_seed_selected": [C.PRIMARY_ACTIONS[int(macro_action[sti, sdi])] for sdi in range(3)],
            "full_cohort_selected_actions_seed0": C.PRIMARY_ACTIONS[int(macro_action[sti, 0])],
        }
    # Cross-fitted action frequencies.
    cffa_freq = {}
    for sti in range(9):
        cnt = np.bincount(cffa_action[sti].reshape(-1), minlength=21)
        cffa_freq[C.STREAMS[sti]] = {C.PRIMARY_ACTIONS[i]: int(cnt[i]) for i in range(21) if cnt[i] > 0}
    interior_freq = {}
    for sti in range(9):
        cnt = np.bincount(interior_action[sti].reshape(-1), minlength=25)
        interior_freq[C.STREAMS[sti]] = {C.ALL_ACTION_NAMES[i]: int(cnt[i]) for i in range(25) if cnt[i] > 0}

    # Final public result object (aggregate only; no private labels/predictions/checkpoint data).
    public = {
        "schema": "cmj0c3h-validation-results-public-v1",
        "stage": "CMJ-0C3-H-E — Intervention Headroom Diagnostic Execution",
        "status": "ANALYSIS_COMPLETE_PENDING_INDEPENDENT_REPLAY",
        "protocol_sha256": C.sha256_file(proto_path),
        "action_logits_freeze_receipt_sha256": C.sha256_file(freeze_path),
        "action_logits_sha256": freeze["action_logits_sha256"],
        "labels_loaded_only_in_separate_analyzer_after_freeze": True,
        "action_logits_computed_without_labels": True,
        "deployable_controls": ["source_only", "predicted_latent_ridge_quality_guided", "predicted_latent_ridge_residual_ridge_guided"],
        "primary_unique_action_count": 21,
        "external_reference_action_count": 4,
        "primary_action_order": C.PRIMARY_ACTIONS,
        "external_reference_actions": C.MEAN_ACTIONS,
        "streams": C.STREAMS,
        "seeds": C.SEEDS,
        "modalities": C.MODALITIES,
        "bootstrap": {
            "participant_paired_percentile_bootstrap_replicates": C.BOOTSTRAP_REPLICATES,
            "seed": C.BOOTSTRAP_SEED,
            "shared_index_matrix_shape": [C.BOOTSTRAP_REPLICATES, C.N_PARTICIPANTS],
            "seed_averaging": "within participant before contrasts",
            "participant_weighting": "equal",
            "ci_method": "percentile_linear_two_sided",
            "exploratory": True,
            "multiplicity_statement": "exploratory feasibility/headroom diagnostic; no confirmatory multiplicity claims",
            "crossfit_dependence_disclosure": "Leave-one-participant-out selection uses 19 of 20 participants per fold; training folds overlap heavily (18 participants shared by any two folds) and each excluded participant's selected action depends on other participants' labels. Participant bootstrap with fixed fold-selected actions does not remove this selection dependence and may understate selection uncertainty. Selection-recomputed same-cohort bootstrap results are reported separately for stream-global oracles.",
            "same_cohort_bootstrap_distinction": "Fixed-selected-action CIs hold the full-cohort selected action fixed across participant resamples; selection-recomputed bootstrap re-selects the best action on each bootstrap resample using the same criterion and can be more optimistic/different.",
        },
        "cross_fitted_selection_procedure": {
            "cffa": "For every stream/seed/held-out participant p: choose one of 21 primary actions maximizing equal-weight mean participant primary F1 over the other 19 participants; ties use canonical action order; score excluded p with the selected action. Aggregate equally across participants and seeds; gate aggregates equal-weight across 8 corruptions; all streams (including clean) reported.",
            "interior_cffa": "Same 19-participant selection over 12 interior partial actions; evaluate selected action on excluded p; compare to max(Source-Only, full_replace_m endpoint for selected target m).",
            "no_condition_exclusions": True,
            "global_selection_procedure": "identical deterministic selection procedure applied to every stream, seed and fold; no post hoc condition exclusions",
        },
        "existing_cmj0c2_arm_controls": existing_summary,
        "fixed_action_table": fixed_table,
        "cross_fitted_fixed_action_selection": {
            "selected_action_frequencies": cffa_freq,
            "cffa_vs_quality_guided_ridge": H1,
            "cffa_vs_source_only": H1["cffa_vs_source_only"],
            "clean_cffa_f1": contrast_dict(cffa_seedavg[0], idx),
        },
        "cross_fitted_interior_interpolation": {
            "selected_action_frequencies": interior_freq,
            "gain_over_max_endpoints": H2,
            "gain_vs_source_only_endpoint": H2["gain_vs_source_only_endpoint"],
            "gain_vs_full_replace_endpoint": H2["gain_vs_full_replace_endpoint"],
            "clean_interior_gain_max_descriptive": H2["clean_descriptive_interior_gain_max"],
        },
        "stream_global_oracles_diagnostic_only": {
            "macro_f1_oracle_selected_actions_by_stream_seed": {C.STREAMS[sti]: macro_actions_by_seed[sti] for sti in range(9)},
            "ce_stream_oracle_selected_actions_by_stream_seed": {C.STREAMS[sti]: ce_actions_by_seed[sti] for sti in range(9)},
            "macro_f1_oracle_vs_cffa": H3,
            "macro_f1_oracle_vs_quality_guided_ridge": H3["oracle_vs_quality_guided_ridge"],
            "macro_f1_oracle_vs_source_only": H3["oracle_vs_source_only"],
            "ce_stream_oracle_vs_cffa": H3["ce_stream_oracle_vs_cffa"],
            "ce_stream_oracle_vs_quality_guided_ridge": H3["ce_stream_oracle_vs_quality"],
            "ce_vs_macrof1_stream_action_disagreement_count": int(ce_macro_disagree),
            "ce_vs_macrof1_stream_action_total": 27,
            "macro_f1_stream_oracle_f1_by_stream": {c: contrast_dict(macro_seed[sti], idx) for sti, c in enumerate(C.STREAMS)},
            "ce_stream_oracle_f1_by_stream": {c: contrast_dict(ce_seed[sti], idx) for sti, c in enumerate(C.STREAMS)},
            "same_cohort_bootstrap_distinction": same_cohort_bootstrap,
            "warning": "Label-informed oracles use validation labels at action selection; results are strictly diagnostic, not deployable, may overfit, and are not theoretical upper bounds.",
        },
        "pointwise_ce_oracle_diagnostic_only": pointwise_summary,
        "interpolation_curves_and_retention": {
            "alpha_grid": C.ALPHA_GRID,
            "true_corrupted_target_alpha_curves": alpha_curve_true_k,
            "true_corrupted_target_interior_retention_task_utility": interior_retention_true_k,
            "interpretation": "Interior interpolation gains are task-utility differences (primary F1); they are not proof of private-information preservation.",
        },
        "attribution_intervention_disagreement": {
            "detection_policies": policies,
            "policy_localization_and_clean_fp": policy_results,
            "policy_guided_action_performance_and_cost_vs_corruption_oracle": policy_guided,
            "policy_guided_parity_vs_historical_arms": policy_guided_parity,
            "definitions": {
                "trigger": "max modality ratio > 1.0 strict; canonical first-occurrence argmax tie",
                "target_disagreement_among_triggered": "wrong-modality rate divided by trigger rate among corrupted epochs (0 if trigger rate 0)",
                "cost_of_disagreement": "corruption-oracle same action family on true k minus policy-guided same family on predicted modality; seed-averaged participant primary F1",
            },
        },
        "action_space_sensitivity": {
            "action_family_summary": action_family_summary,
            "best_fixed_action_by_condition": best_fixed_by_condition,
            "cffa_selected_action_frequencies": cffa_freq,
            "interior_selected_action_frequencies": interior_freq,
            "pointwise_selected_action_counts_total_corrupted": pointwise_summary["selected_action_counts_total_corrupted"],
            "stream_global_macro_vs_ce_action_disagreement_count": int(ce_macro_disagree),
            "clean_action_sensitivity": clean_action_sensitivity,
            "clean_note": "No deployable policy is claimed; clean-action sensitivity characterizes intervention risk on clean data.",
        },
        "scientific_gates": {
            "H1": H1,
            "H2": H2,
            "H3": H3,
            "H4": H4,
            "pointwise_ce_oracle_qualifies_diagnostic": pointwise_qualifies,
            "headroom_classification": headroom_classification,
            "headroom_classification_rule": "If H1/H2/H3 all fail and pointwise CE oracle aggregate gain vs quality-guided ridge >=0.03 with paired 95% CI lower >0, classify ORACLE_ONLY_HEADROOM — PRACTICAL OPPORTUNITY_NOT_QUALIFIED. If none including pointwise qualifies, classify NO_QUALIFIED_HEADROOM; otherwise classify HEADROOM_SIGNAL_DETECTED — PRACTICAL_OPPORTUNITY_NOT_QUALIFIED. Pointwise label-oracle gains alone cannot qualify practical method development; no result is deployable adaptation evidence.",
            "clean_preservation_constraint": C.CLEAN_DEFICIT_MAX,
            "gate_threshold": C.GATE_THRESHOLD,
        },
        "limitations": [
            "Validation-only 20 participants/18,242 epochs; exploratory participant bootstrap CIs; no confirmatory multiplicity claims.",
            "Label-informed CE/Macro-F1 oracles and cross-fitted selection use validation labels (other participants or same cohort); none constitutes deployable adaptation evidence.",
            "Cross-fitted folds overlap heavily; fixed-selected-action bootstrap does not account for selection dependence; selection-recomputed same-cohort bootstrap results are reported separately.",
            "Interior interpolation gains are task-utility differences, not proof of private-information preservation; linear blending in raw latent space may be off-manifold.",
            "Corruption-oracle fixed actions use known synthetic corruption target k (not class labels) and are non-deployable; clean-latent replacement/clean action sensitivity is diagnostic and not a theoretical upper bound.",
            "Ridge-grid expansion is deferred to a separate substudy; no refitting occurred in CMJ-0C3-H-E.",
            "No dev_test/sealed access, online adaptation, SIGReg, CMJ-0C3-E, CMJ-0M or CMJ-1 work.",
        ],
    }

    public_rounded = round_public(public, nd=8)
    C.write_json(Path(args.public_out), public_rounded)
    csv_path = Path(args.public_csv)
    with open(csv_path, "w", newline="") as f:
        fieldnames = ["action", "stream", "primary_f1", "ci95_low", "ci95_high", "accuracy", "balanced_accuracy",
                      "mean_ce_nats", "per_class_f1_0", "per_class_f1_1", "per_class_f1_2", "per_class_f1_3",
                      "per_class_f1_4", "collapse_flag", "gain_vs_source_only", "gain_vs_quality_ridge"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in csv_rows:
            w.writerow(row)
    # Private detailed output (full precision aggregate + fold selections; no labels/logits/predictions copied).
    private_out = {
        "schema": "cmj0c3h-validation-results-private-v1",
        "status": "ANALYSIS_COMPLETE_PENDING_INDEPENDENT_REPLAY",
        "public_results_sha256_pending": None,
        "labels_loaded_only_after_action_freeze": labels_loaded_after_freeze,
        "cffa_selected_action_by_stream_seed_fold": {
            C.STREAMS[sti]: [[C.PRIMARY_ACTIONS[int(cffa_action[sti, sdi, p])] for p in range(20)] for sdi in range(3)]
            for sti in range(9)
        },
        "interior_selected_action_by_stream_seed_fold": {
            C.STREAMS[sti]: [[C.ALL_ACTION_NAMES[int(interior_action[sti, sdi, p])] for p in range(20)] for sdi in range(3)]
            for sti in range(9)
        },
        "macro_f1_oracle_actions_by_stream_seed": macro_actions_by_seed,
        "ce_oracle_actions_by_stream_seed": ce_actions_by_seed,
        "resource_use": {
            "cpu_seconds_process_time": time.process_time() - cpu_start,
            "cpu_core_hours": (time.process_time() - cpu_start) / 3600.0,
            "wall_seconds": time.perf_counter() - wall_start,
            "gpu_hours": 0.0,
        },
    }
    if args.private_out:
        C.write_json(Path(args.private_out), private_out)
    C.write_json(out_root / "headroom_analysis_metadata_private_v1.json", private_out["resource_use"])
    cpu_final = time.process_time() - cpu_start
    wall_final = time.perf_counter() - wall_start
    print(json.dumps({
        "status": public["status"],
        "headroom_classification": headroom_classification,
        "H1_pass": H1["pass"], "H2_pass": H2["pass"], "H3_pass": H3["pass"], "H4_pass": H4_pass,
        "pointwise_qualifies": pointwise_qualifies,
        "cpu_core_hours": cpu_final / 3600.0,
        "wall_seconds": wall_final,
    }, indent=2))


if __name__ == "__main__":
    main()
