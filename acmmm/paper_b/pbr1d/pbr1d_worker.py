#!/usr/bin/env python3
"""PB-R1D per-rotation reconstruction of original/corrected student logits,
matched post-hoc controls A-E, restricted foreground metrics, transitions,
and historical parity. No retraining is performed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import sys
import time

import pbr1d_common as C

import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             precision_recall_fscore_support, roc_auc_score)

import pbr1d_offsets as O
import pbr1a_common as A
import pbr1a_preprocess as PR


def metrics_close_recursive(stored, recomputed, name=""):
    ok = True
    maxd = 0.0
    if isinstance(recomputed, dict):
        if not isinstance(stored, dict) or set(stored.keys()) != set(recomputed.keys()):
            return False, float("inf")
        for k in recomputed:
            o, d = metrics_close_recursive(stored[k], recomputed[k], name + "/" + str(k))
            ok = ok and o
            maxd = max(maxd, d)
        return ok, maxd
    if isinstance(recomputed, (int, np.integer)) and not isinstance(recomputed, bool):
        try:
            return int(stored) == int(recomputed), 0.0
        except Exception:
            return False, float("inf")
    if isinstance(recomputed, bool):
        return bool(stored) == bool(recomputed), 0.0
    d = abs(float(stored) - float(recomputed))
    return bool(d <= C.TOL_ATOL + C.TOL_RTOL * abs(float(recomputed))), d


def _restricted_probs(fg_logits):
    z = np.asarray(fg_logits, dtype=np.float64)
    mx = np.max(z, axis=1, keepdims=True)
    ex = np.exp(z - mx)
    return ex / np.sum(ex, axis=1, keepdims=True)


def compute_arm_metrics(y_true, logits):
    y = np.asarray(y_true, dtype=np.int64)
    logits = np.asarray(logits, dtype=np.float64)
    Q = C.B.softmax_np(logits)
    met = C.B.probability_metrics_from_probs(y, Q)
    rec = {m: met[m] for m in C.B.CORE_METRICS}
    rec["true_background_fraction"] = float(met["true_background_fraction"])
    rec["foreground_prevalence"] = float(np.mean(y > 0))
    rec["mean_max_prob"] = float(met["mean_max_prob"])
    rec["predicted_foreground_classes_present"] = int(met["predicted_foreground_classes_present"])
    rec["predicted_effective_classes"] = float(met["predicted_effective_classes"])
    rec["predicted_max_class_share"] = float(met["predicted_max_class_share"])
    rec["foreground_coverage_fraction"] = float(met["predicted_foreground_classes_present"] / 18.0)
    rec["background_precision"] = float(met["per_class"]["0"]["precision"])
    rec["background_recall"] = float(met["per_class"]["0"]["recall"])
    y_fg_bin = (y > 0).astype(np.int64)
    score_fg = 1.0 - Q[:, 0]
    if np.unique(y_fg_bin).size < 2:
        raise RuntimeError("degenerate foreground-vs-background labels")
    rec["foreground_vs_background_auroc"] = float(roc_auc_score(y_fg_bin, score_fg))
    rec["foreground_vs_background_auprc"] = float(average_precision_score(y_fg_bin, score_fg))
    # Restricted foreground discrimination on true foreground observations only.
    mask = y > 0
    y_f = y[mask]
    fg_logits = logits[mask, 1:]
    probs_f = _restricted_probs(fg_logits)
    pred_f = np.argmax(probs_f, axis=1) + 1
    lab_fg = list(range(1, 19))
    p_c, r_c, f1_c, sup_c = precision_recall_fscore_support(
        y_f, pred_f, labels=lab_fg, average=None, zero_division=0)
    rec["restricted_macro_f1"] = float(np.mean(f1_c))
    rec["restricted_balanced_accuracy"] = float(balanced_accuracy_score(y_f, pred_f))
    rec["restricted_top1_accuracy"] = float(np.mean(pred_f == y_f))
    idx = np.arange(y_f.shape[0])
    rec["restricted_nll"] = float(-np.mean(np.log(np.maximum(probs_f[idx, y_f - 1], 1e-12))))
    rec["restricted_per_class_recall"] = [float(x) for x in r_c]
    true_logit = fg_logits[idx, y_f - 1]
    ranks = 1 + np.sum(fg_logits > true_logit[:, None], axis=1)
    rec["restricted_mean_true_class_rank"] = float(np.mean(ranks))
    rec["restricted_median_true_class_rank"] = float(np.median(ranks))
    rec["restricted_top3_accuracy"] = float(np.mean(ranks <= 3))
    rec["restricted_top5_accuracy"] = float(np.mean(ranks <= 5))
    rec["n_eval_rows"] = int(y.shape[0])
    rec["n_true_foreground"] = int(np.sum(mask))
    return rec


def compute_transition_metrics(y_true, logits_control, logits_E):
    y = np.asarray(y_true, dtype=np.int64)
    ctrl = np.asarray(logits_control, dtype=np.float64)
    e = np.asarray(logits_E, dtype=np.float64)
    mask = y > 0
    y_f = y[mask]
    n_fg = int(y_f.shape[0])
    fg_c = ctrl[mask, 1:]
    fg_e = e[mask, 1:]
    probs_c = _restricted_probs(fg_c)
    probs_e = _restricted_probs(fg_e)
    pred_c = np.argmax(probs_c, axis=1) + 1
    pred_e = np.argmax(probs_e, axis=1) + 1
    idx = np.arange(n_fg)
    tl_c = fg_c[idx, y_f - 1]
    tl_e = fg_e[idx, y_f - 1]
    rank_c = 1 + np.sum(fg_c > tl_c[:, None], axis=1)
    rank_e = 1 + np.sum(fg_e > tl_e[:, None], axis=1)
    corr_c = pred_c == y_f
    corr_e = pred_e == y_f
    c2i = corr_c & (~corr_e)
    i2c = (~corr_c) & corr_e
    both_c = corr_c & corr_e
    both_i = (~corr_c) & (~corr_e)
    return {
        "n_true_foreground": int(n_fg),
        "control_restricted_top1_accuracy": float(np.mean(corr_c)),
        "E_restricted_top1_accuracy": float(np.mean(corr_e)),
        "mean_rank_control": float(np.mean(rank_c)),
        "mean_rank_E": float(np.mean(rank_e)),
        "mean_rank_diff_E_minus_control": float(np.mean(rank_e - rank_c)),
        "fraction_rank_improved": float(np.mean(rank_e < rank_c)),
        "fraction_rank_worsened": float(np.mean(rank_e > rank_c)),
        "fraction_rank_unchanged": float(np.mean(rank_e == rank_c)),
        "mean_abs_rank_change": float(np.mean(np.abs(rank_e - rank_c))),
        "correct_to_incorrect_rate": float(np.mean(c2i)),
        "incorrect_to_correct_rate": float(np.mean(i2c)),
        "correct_to_incorrect_count": int(np.sum(c2i)),
        "incorrect_to_correct_count": int(np.sum(i2c)),
        "both_correct_rate": float(np.mean(both_c)),
        "both_incorrect_rate": float(np.mean(both_i)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotation", type=int, required=True)
    args = ap.parse_args()
    rotation = int(args.rotation)
    if rotation < 0 or rotation >= C.N_ROTATIONS:
        raise ValueError("invalid rotation")
    t_wall0 = time.perf_counter(); t_cpu0 = time.process_time()
    proto = C.verify_protocol()
    proto_sha = C.sha256_file(C.PROTOCOL_PATH)
    out_dir = os.path.join(C.PBR1D_PRIVATE, "rotations")
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, f"rot{rotation}.json")
    if os.path.isfile(out_json):
        old = C.load_json(out_json)
        if old.get("protocol_sha256") == proto_sha and old.get("rotation") == rotation:
            print(f"PBR1D_SKIP rotation={rotation}", flush=True)
            return
    self_test = O.self_test_offsets()
    if not self_test["passed"]:
        raise RuntimeError(f"PB-R1D offset self-test failed: {self_test}")
    solverfree_matching_selftest = C.PM.self_test_matching()
    if not solverfree_matching_selftest["passed"]:
        raise RuntimeError("inherited matching self-test failed")

    roles = A.rotation_roles(rotation)
    anchors = roles["paired_anchor"]
    eval_ps = roles["eval"]
    manifests = {}
    manifest_shas = {}
    for seed in C.SEEDS:
        m = C.B.load_manifest(rotation, seed)
        A.validate_manifest(m)
        if int(m["rotation"]) != rotation or int(m["seed"]) != seed:
            raise RuntimeError("manifest identity mismatch")
        manifests[seed] = m
        manifest_shas[f"rot{rotation}_seed{seed}"] = m["manifest_sha256"]
    all_shas = {}
    for rr in range(C.N_ROTATIONS):
        for seed in C.SEEDS:
            all_shas[f"rot{rr}_seed{seed}"] = manifest_shas[f"rot{rotation}_seed{seed}"] if rr == rotation else \
                C.load_json(os.path.join(C.PBR1A_PRIVATE, "manifests", f"rot{rr}_seed{seed}.json"))["manifest_sha256"]
    master = A.manifest_master_sha(all_shas)
    pbr1c_proto = C.load_json(C.PBR1C_PROTOCOL_PATH)
    if master != pbr1c_proto["prerequisites"]["pbr1a_manifest_master_sha256"]:
        raise RuntimeError("manifest master hash mismatch")
    pbr1cr_proto = C.load_json(C.PBR1CR_PROTOCOL_PATH)
    pbr1cr_rot_path = os.path.join(C.PBR1CR_PRIVATE, "rotations", f"rot{rotation}.json")
    pbr1cr_rot = C.load_json(pbr1cr_rot_path)
    if pbr1cr_rot.get("protocol_sha256") != C.PBR1CR_PROTOCOL_SHA or int(pbr1cr_rot["rotation"]) != rotation:
        raise RuntimeError("PB-R1C-R rotation metadata mismatch")
    annotations = A.load_annotations()
    labels_by_p = {p: A.midpoint_labels(p, annotations) for p in C.PARTICIPANTS}
    labels_eval = {p: labels_by_p[p] for p in eval_ps}

    # PB-R1C teacher maps (verified historical maps).
    ta_path = os.path.join(C.PBR1C_PRIVATE, "teachers", f"rot{rotation}.json")
    tm_path = os.path.join(C.PBR1C_PRIVATE, "teachers", f"rot{rotation}.npz")
    ta = C.load_json(ta_path)
    if ta.get("protocol_sha256") != C.PBR1C_PROTOCOL_SHA or int(ta["rotation"]) != rotation:
        raise RuntimeError("PB-R1C teacher metadata mismatch")
    tm = np.load(tm_path)
    teacher_maps = {}
    teacher_hashes = {}
    for rep in C.TEACHERS:
        Wt = np.asarray(tm[f"W__{rep}"], dtype=np.float64).copy()
        bt = np.asarray(tm[f"b__{rep}"], dtype=np.float64).copy()
        h = hashlib.sha256(Wt.tobytes() + bt.tobytes()).hexdigest()
        if h != ta["teachers"][rep]["map_sha256"] or h != pbr1cr_rot["pbr1c_teacher_map_hashes"][rep]:
            raise RuntimeError(f"PB-R1C teacher map hash mismatch: {rep}")
        teacher_maps[rep] = (Wt, bt)
        teacher_hashes[rep] = h
    tm.close()

    # PB1C-R corrected student maps/predictions and PB1BR original maps/predictions.
    p1cr_models_path = os.path.join(C.PBR1CR_PRIVATE, "models", f"rot{rotation}.npz")
    p1cr_preds_path = os.path.join(C.PBR1CR_PRIVATE, "predictions", f"rot{rotation}.npz")
    p1br_models_path = os.path.join(C.PBR1BR_PRIVATE, "models", f"rot{rotation}.npz")
    p1br_preds_path = os.path.join(C.PBR1BR_PRIVATE, "predictions", f"rot{rotation}.npz")
    p1cr_models = np.load(p1cr_models_path)
    p1cr_preds = np.load(p1cr_preds_path)
    p1br_models = np.load(p1br_models_path)
    p1br_preds = np.load(p1br_preds_path)

    # Unpaired-pool-only preprocessing, inherited exactly.
    imu_pool_raw = []
    for p in roles["imu_only"]:
        raw = np.load(A.feature_path(p, "inertial"), allow_pickle=False)
        imu_pool_raw.append(np.asarray(raw[::2, :], dtype=np.float64)); del raw
    pre_imu = PR.fit_modality_preprocessor(imu_pool_raw, pca_dim=16); del imu_pool_raw
    vid_pool_raw = []
    for p in roles["video_labeled"]:
        raw = np.load(A.feature_path(p, "visual"), allow_pickle=False)
        vid_pool_raw.append(np.asarray(raw[::2, :], dtype=np.float64)); del raw
    pre_vid = PR.fit_modality_preprocessor(vid_pool_raw, pca_dim=32); del vid_pool_raw
    r1a_rot = C.load_json(os.path.join(C.PBR1A_PRIVATE, "rotations", f"rot{rotation}.json"))
    pre_parity = {}
    for mod, pre in (("inertial", pre_imu), ("visual", pre_vid)):
        st = r1a_rot["preprocessing"][mod]
        sv_ok = np.allclose(pre["singular_values"][:16], st["singular_values"],
                            atol=C.TOL_ATOL, rtol=C.TOL_RTOL)
        cs_ok = np.allclose(pre["component_scale"][:16], st["component_scale"],
                            atol=C.TOL_ATOL, rtol=C.TOL_RTOL)
        int_ok = (int(pre["n_train_rows"]) == int(st["n_train_rows"]) and
                  int(pre["active_dim"]) == int(st["active_dim"]) and
                  int(pre["valid_rank"]) == int(st["valid_rank"]))
        if not (sv_ok and cs_ok and int_ok):
            raise RuntimeError(f"preprocessing parity failure {mod}")
        pre_parity[mod] = {"singular_values_ok": bool(sv_ok), "component_scale_ok": bool(cs_ok),
                           "integer_ok": bool(int_ok)}

    eval_imu = {"native": {}, "pca16": {}}
    for p in eval_ps:
        zi = C.B.load_sampled_native(pre_imu, p, "inertial", None)
        eval_imu["native"][p] = zi
        eval_imu["pca16"][p] = C.B.transform_student_pca16(pre_imu, zi)

    # Locate fit ids for original and corrected cells.
    orig_cell_by_key = {}
    hist_cell_by_key = {}
    for cell in pbr1cr_rot["reused_original_cells"]:
        if cell.get("method") == C.ORIGINAL_METHOD and cell.get("teacher_variant", "original") == "original":
            k = (cell["condition_key"], cell["teacher_representation"], cell["student_representation"])
            orig_cell_by_key[k] = cell
    for cell in pbr1cr_rot["new_cells"]:
        if cell.get("method") == C.ORIGINAL_METHOD and cell.get("teacher_variant") == C.CORRECTED_VARIANT:
            k = (cell["condition_key"], cell["teacher_representation"], cell["student_representation"])
            hist_cell_by_key[k] = cell

    cells = []
    offset_metadata = {}
    teacher_delta_checks = {}
    transitions = {}
    original_preds_checked = 0
    corrected_preds_checked = 0
    orig_preds_exact = True
    corr_preds_exact = True
    orig_metric_ok = True
    corr_metric_ok = True
    max_orig_metric_err = 0.0
    max_corr_metric_err = 0.0
    max_offset_residual = 0.0
    max_teacher_delta_diff = 0.0
    max_teacher_delta_residual = 0.0
    control_checks_all = True
    control_max_fg_diff = 0.0
    control_max_pair_diff = 0.0
    control_argmax_disagreements = 0

    for cond in C.CONDITIONS:
        rows_by_p = C.B.manifest_rows(manifests[C.SEEDS[0]], cond)
        imu_anchor = {p: C.B.load_sampled_native(pre_imu, p, "inertial", rows_by_p[p]) for p in anchors}
        vid_anchor = {p: C.B.load_sampled_native(pre_vid, p, "visual", rows_by_p[p]) for p in anchors}
        teacher_logits_anchor = {}
        for rep in C.TEACHERS:
            Z = np.concatenate([C.B.transform_teacher_rep(pre_vid, vid_anchor[p], rep) for p in anchors], axis=0)
            Wt, bt = teacher_maps[rep]
            teacher_logits_anchor[rep] = Z @ Wt.T + bt[None, :]
        q_orig_teacher = {rep: float(np.mean(C.B.softmax_np(teacher_logits_anchor[rep])[:, 0]))
                          for rep in C.TEACHERS}
        X_anchor = {
            "native": np.concatenate([imu_anchor[p] for p in anchors], axis=0),
            "pca16": np.concatenate([C.B.transform_student_pca16(pre_imu, imu_anchor[p]) for p in anchors], axis=0),
        }
        for trep in C.TEACHERS:
            meta = pbr1cr_rot["matching_metadata"].get(f"{cond}|{trep}")
            if meta is None:
                raise RuntimeError(f"missing PB-R1C-R matching metadata {cond}|{trep}")
            ref_rep = meta["reference_teacher"]
            if ref_rep != C.REF_TEACHER[trep]:
                raise RuntimeError("reference teacher mismatch")
            q_ref_recomputed = q_orig_teacher[ref_rep]
            sol_teacher = C.PM.solve_background_logit_delta(teacher_logits_anchor[trep], q_ref_recomputed)
            delta_stored = float(meta["delta"])
            delta_diff = abs(float(sol_teacher["delta"]) - delta_stored)
            z_t_adj = O.apply_background_offset(teacher_logits_anchor[trep], delta_stored)
            q_corrected_teacher_anchor = float(np.mean(C.B.softmax_np(z_t_adj)[:, 0]))
            residual_stored = abs(q_corrected_teacher_anchor - q_ref_recomputed)
            stored_adjusted_prob_abs_diff = abs(q_corrected_teacher_anchor - float(meta["adjusted_mean_bg_prob"]))
            stored_residual_diff = abs(residual_stored - float(meta["residual_abs"]))
            if (residual_stored > C.PROB_RESIDUAL_MAX or sol_teacher["residual_abs"] > C.PROB_RESIDUAL_MAX or
                    stored_adjusted_prob_abs_diff > C.PROB_RESIDUAL_MAX or
                    stored_residual_diff > C.PROB_RESIDUAL_MAX or
                    delta_diff > C.TOL_ATOL + C.TOL_RTOL * abs(delta_stored)):
                raise RuntimeError(f"teacher delta parity failed {cond}|{trep}")
            teacher_delta_checks[f"{cond}|{trep}"] = {
                "source_teacher": trep, "reference_teacher": ref_rep,
                "stored_delta": delta_stored, "recomputed_delta": float(sol_teacher["delta"]),
                "delta_abs_diff": float(delta_diff),
                "stored_target_reference_mean_bg_prob": float(meta["target_reference_mean_bg_prob"]),
                "recomputed_target_reference_mean_bg_prob": float(q_ref_recomputed),
                "stored_adjusted_mean_bg_prob": float(meta["adjusted_mean_bg_prob"]),
                "recomputed_corrected_teacher_anchor_mean_bg_prob": float(q_corrected_teacher_anchor),
                "stored_adjusted_prob_abs_diff": float(stored_adjusted_prob_abs_diff),
                "stored_residual_abs_diff": float(stored_residual_diff),
                "recomputed_teacher_delta_residual_abs": float(sol_teacher["residual_abs"]),
                "stored_teacher_delta_implied_residual_abs": float(residual_stored),
                "checks_passed": True,
            }
            max_teacher_delta_diff = max(max_teacher_delta_diff, delta_diff,
                                         abs(q_ref_recomputed - float(meta["target_reference_mean_bg_prob"])),
                                         stored_adjusted_prob_abs_diff, stored_residual_diff)
            max_teacher_delta_residual = max(max_teacher_delta_residual,
                                             float(sol_teacher["residual_abs"]), residual_stored)
            for srep in C.STUDENTS:
                oc = orig_cell_by_key.get((cond, trep, srep))
                ec = hist_cell_by_key.get((cond, trep, srep))
                if oc is None or ec is None:
                    raise RuntimeError(f"missing source cells {cond}|{trep}|{srep}")
                fidA = oc["fit_id"]; fidE = ec["fit_id"]
                WA = np.asarray(p1br_models[f"W__{fidA}"], dtype=np.float64)
                bA = np.asarray(p1br_models[f"b__{fidA}"], dtype=np.float64)
                WE = np.asarray(p1cr_models[f"W__{fidE}"], dtype=np.float64)
                bE = np.asarray(p1cr_models[f"b__{fidE}"], dtype=np.float64)
                zA = {}; zE = {}
                for p in eval_ps:
                    za = eval_imu[srep][p] @ WA.T + bA[None, :]
                    ze = eval_imu[srep][p] @ WE.T + bE[None, :]
                    zA[p] = za; zE[p] = ze
                    pred_a = np.argmax(za, axis=1).astype(np.int8)
                    pred_e = np.argmax(ze, axis=1).astype(np.int8)
                    if not np.array_equal(pred_a, p1br_preds[f"{fidA}|{p}"]):
                        orig_preds_exact = False
                    if not np.array_equal(pred_e, p1cr_preds[f"{fidE}|{p}"]):
                        corr_preds_exact = False
                    original_preds_checked += 1
                    corrected_preds_checked += 1
                    met_a = C.B.compute_prob_metrics(labels_eval[p], za)
                    met_e = C.B.compute_prob_metrics(labels_eval[p], ze)
                    ok_a, ea = metrics_close_recursive(oc["metrics_by_participant"][p], met_a, "stage1_orig")
                    ok_e, ee = metrics_close_recursive(ec["metrics_by_participant"][p], met_e, "stage1_corr")
                    max_orig_metric_err = max(max_orig_metric_err, ea)
                    max_corr_metric_err = max(max_corr_metric_err, ee)
                    if not ok_a:
                        orig_metric_ok = False
                    if not ok_e:
                        corr_metric_ok = False
                if not (orig_preds_exact and corr_preds_exact and orig_metric_ok and corr_metric_ok):
                    raise RuntimeError(f"historical parity failed {cond}|{trep}|{srep}")
                zA_anchor = X_anchor[srep] @ WA.T + bA[None, :]
                zE_anchor = X_anchor[srep] @ WE.T + bE[None, :]
                q_student_original_anchor = float(np.mean(C.B.softmax_np(zA_anchor)[:, 0]))
                q_student_corrected_anchor = float(np.mean(C.B.softmax_np(zE_anchor)[:, 0]))
                # C: original student offset matching corrected teacher's anchor mean BG probability.
                target_C = q_corrected_teacher_anchor
                sol_C = O.solve_background_offset(zA_anchor, target_C)
                # D: original student offset matching corrected student's anchor IMU mean BG probability.
                target_D = q_student_corrected_anchor
                sol_D = O.solve_background_offset(zA_anchor, target_D)
                for nm, sol in (("C", sol_C), ("D", sol_D)):
                    if sol["residual_abs"] > C.PROB_RESIDUAL_MAX:
                        raise RuntimeError(f"offset residual failed {cond}|{trep}|{srep}|{nm}")
                    max_offset_residual = max(max_offset_residual, sol["residual_abs"])
                offsets = {
                    "B": float(delta_stored),
                    "C": float(sol_C["delta"]),
                    "D": float(sol_D["delta"]),
                }
                # Offset metadata and foreground invariance checks.
                arm_logits = {p: {"A": zA[p], "E": zE[p]} for p in eval_ps}
                for arm in C.CONTROL_ARMS:
                    delta_arm = offsets[arm]
                    for p in eval_ps:
                        arm_logits[p][arm] = O.apply_background_offset(zA[p], delta_arm)
                    eval_checks = [O.foreground_invariance_check(zA[p], arm_logits[p][arm]) for p in eval_ps]
                    anchor_check = None
                    if arm in ("C", "D"):
                        z_anchor_adj = O.apply_background_offset(zA_anchor, delta_arm)
                        anchor_check = O.foreground_invariance_check(zA_anchor, z_anchor_adj)
                        if not anchor_check["passed"]:
                            control_checks_all = False
                    passed_all = bool(all(x["passed"] for x in eval_checks)) and \
                        (anchor_check is None or anchor_check["passed"])
                    if not passed_all:
                        control_checks_all = False
                    mx_fg = max(x["details"]["foreground_max_abs_diff"] for x in eval_checks)
                    mx_pair = max(x["details"]["foreground_pairwise_max_abs_diff"] for x in eval_checks)
                    mx_arg = max(x["details"]["foreground_only_argmax_disagreements"] for x in eval_checks)
                    if anchor_check is not None:
                        mx_fg = max(mx_fg, anchor_check["details"]["foreground_max_abs_diff"])
                        mx_pair = max(mx_pair, anchor_check["details"]["foreground_pairwise_max_abs_diff"])
                        mx_arg = max(mx_arg, anchor_check["details"]["foreground_only_argmax_disagreements"])
                    control_max_fg_diff = max(control_max_fg_diff, mx_fg)
                    control_max_pair_diff = max(control_max_pair_diff, mx_pair)
                    control_argmax_disagreements = max(control_argmax_disagreements, mx_arg)
                    om = {
                        "condition_key": cond, "teacher_representation": trep, "student_representation": srep,
                        "control_arm": arm, "arm_label": C.ARM_LABELS[arm], "offset_delta": float(delta_arm),
                        "fit_data": "selected_anchor_IMU_only" if arm in ("C", "D") else
                                    "reviewed_PB_R1C_R_teacher_selected_anchor_video_delta",
                        "used_evaluation_observations_for_fit": False,
                        "foreground_invariance_all_passed": bool(passed_all),
                        "foreground_max_abs_diff": float(mx_fg),
                        "foreground_pairwise_max_abs_diff": float(mx_pair),
                        "foreground_only_argmax_disagreements": int(mx_arg),
                        "eval_participants_checked": len(eval_ps),
                    }
                    if arm == "B":
                        om["teacher_delta_source"] = f"PB-R1C-R matching_metadata {cond}|{trep}"
                        om["teacher_delta_implied_residual_abs"] = float(
                            teacher_delta_checks[f"{cond}|{trep}"]["stored_teacher_delta_implied_residual_abs"])
                    if arm in ("C", "D"):
                        sol = sol_C if arm == "C" else sol_D
                        om.update({
                            "target_q": float(sol["target_q"]),
                            "source_original_student_anchor_mean_bg_prob": float(q_student_original_anchor),
                            "adjusted_original_student_anchor_mean_bg_prob": float(sol["adjusted_mean_bg_prob"]),
                            "residual_abs": float(sol["residual_abs"]),
                            "bracket_lo": float(sol["bracket_lo"]),
                            "bracket_hi": float(sol["bracket_hi"]),
                            "iterations": int(sol["iterations"]),
                            "method": sol["method"],
                            "derivative_at_root": float(sol["derivative_at_root"]),
                            "n_anchor_rows": int(sol["n_rows"]),
                        })
                        if arm == "C":
                            om["target_definition"] = "corrected teacher selected-anchor mean background probability"
                        else:
                            om["target_definition"] = "corrected student selected-anchor IMU mean background probability"
                            om["corrected_student_anchor_mean_bg_prob"] = float(q_student_corrected_anchor)
                    offset_metadata[f"{cond}|{trep}|{srep}|{arm}"] = om
                # Cells for all five arms.
                for arm in C.ARMS:
                    metrics_p = {p: compute_arm_metrics(labels_eval[p], arm_logits[p][arm]) for p in eval_ps}
                    rec = {
                        "condition_key": cond,
                        "teacher_representation": trep,
                        "student_representation": srep,
                        "arm": arm,
                        "arm_label": C.ARM_LABELS[arm],
                        "fit_id_original": fidA,
                        "fit_id_corrected": fidE,
                        "control_offset": 0.0 if arm in ("A", "E") else float(offsets[arm]),
                        "metrics_by_participant": metrics_p,
                    }
                    cells.append(rec)
                # Foreground transitions/ranking changes: E vs A/B/C/D.
                for control in ("A", "B", "C", "D"):
                    key = f"{cond}|{trep}|{srep}|E_vs_{control}"
                    transitions[key] = {
                        p: compute_transition_metrics(labels_eval[p], arm_logits[p][control], arm_logits[p]["E"])
                        for p in eval_ps
                    }
        print(f"PBR1D_COND_DONE rotation={rotation} cond={cond} wall={time.perf_counter()-t_wall0:.1f}s", flush=True)

    if len(cells) != 80:
        raise RuntimeError(f"unexpected cell count {len(cells)}")
    if len(offset_metadata) != 48:
        raise RuntimeError(f"unexpected offset metadata count {len(offset_metadata)}")
    if len(teacher_delta_checks) != 8 or len(transitions) != 64:
        raise RuntimeError("unexpected teacher delta or transition counts")
    if not (orig_preds_exact and corr_preds_exact and orig_metric_ok and corr_metric_ok and control_checks_all):
        raise RuntimeError("parity/control checks failed")
    elapsed_wall = time.perf_counter() - t_wall0
    elapsed_cpu = time.process_time() - t_cpu0
    result = {
        "schema": "pbr1d-rotation-result-v1",
        "rotation": int(rotation),
        "protocol_sha256": proto_sha,
        "numerical_environment": C.numerical_environment(),
        "roles": roles,
        "preprocessing_parity": pre_parity,
        "pbr1cr_protocol_sha256": C.PBR1CR_PROTOCOL_SHA,
        "pbr1c_teacher_map_hashes": teacher_hashes,
        "pbr1cr_rotation_file_sha256": C.sha256_file(pbr1cr_rot_path),
        "pbr1cr_models_file_sha256": C.sha256_file(p1cr_models_path),
        "pbr1cr_predictions_file_sha256": C.sha256_file(p1cr_preds_path),
        "pbr1br_models_file_sha256": C.sha256_file(p1br_models_path),
        "pbr1br_predictions_file_sha256": C.sha256_file(p1br_preds_path),
        "offset_self_test": self_test,
        "matching_self_test": solverfree_matching_selftest,
        "teacher_delta_checks": teacher_delta_checks,
        "offset_metadata": offset_metadata,
        "cells": cells,
        "foreground_transitions": transitions,
        "historical_parity": {
            "original_predictions_checked": original_preds_checked,
            "corrected_predictions_checked": corrected_preds_checked,
            "original_predictions_all_exact": bool(orig_preds_exact),
            "corrected_predictions_all_exact": bool(corr_preds_exact),
            "original_metrics_all_close": bool(orig_metric_ok),
            "corrected_metrics_all_close": bool(corr_metric_ok),
            "max_original_metric_abs_diff": float(max_orig_metric_err),
            "max_corrected_metric_abs_diff": float(max_corr_metric_err),
        },
        "control_checks": {
            "all_passed": bool(control_checks_all),
            "max_foreground_abs_diff": float(control_max_fg_diff),
            "max_foreground_pairwise_abs_diff": float(control_max_pair_diff),
            "max_foreground_only_argmax_disagreements": int(control_argmax_disagreements),
            "max_offset_fit_residual_abs": float(max_offset_residual),
            "max_teacher_delta_abs_diff": float(max_teacher_delta_diff),
            "max_teacher_delta_residual_abs": float(max_teacher_delta_residual),
        },
        "counts": {
            "n_cell_arms": len(cells),
            "n_per_cell_eval_participants": len(eval_ps),
            "n_arm_metric_records": sum(len(c["metrics_by_participant"]) for c in cells),
            "n_offset_metadata_entries": len(offset_metadata),
            "n_teacher_delta_checks": len(teacher_delta_checks),
            "n_foreground_transition_groups": len(transitions),
            "n_foreground_transition_participant_records": sum(len(v) for v in transitions.values()),
        },
        "runtime": {
            "wall_s": float(elapsed_wall), "cpu_s": float(elapsed_cpu),
            "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
        },
    }
    C.save_json_atomic(out_json, result)
    print(f"PBR1D_ROT_DONE rotation={rotation} wall={elapsed_wall:.1f}s cpu={elapsed_cpu:.1f}s "
          f"cells={len(cells)} offsets={len(offset_metadata)} transitions={len(transitions)}", flush=True)


if __name__ == "__main__":
    main()
