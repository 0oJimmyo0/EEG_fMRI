#!/usr/bin/env python3
"""PB-R1C-R per-rotation scoring worker.

Adds the corrected bidirectional mean-background-PROBABILITY matching variant
for native / PCA16-standardized teachers and native / PCA16 IMU students.
Reuses verified PB-R1C teacher maps, original cells, and historical raw-logit
intervention cells after parity checks. No target/anchor labels are used for
matching or student fitting; eval labels are used only after prediction.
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

import pbr1cr_common as C

import numpy as np

import pbr1a_common as A
import pbr1a_preprocess as PR
import pbr1br_solver_v2 as S
import pbr1cr_match as M


def target_diag(P):
    P = np.asarray(P, dtype=np.float64)
    n = P.shape[0]
    ent = -np.sum(P * np.log(np.maximum(P, C.B.PROB_CLIP)), axis=1)
    hard = np.argmax(P, axis=1)
    counts = np.bincount(hard, minlength=C.NUM_CLASSES)
    return {
        "n_rows": int(n),
        "mean_soft_background_prob": float(np.mean(P[:, 0])),
        "mean_soft_foreground_mass": float(1.0 - np.mean(P[:, 0])),
        "mean_normalized_entropy": float(np.mean(ent) / math.log(C.NUM_CLASSES)),
        "effective_classes_from_mean_entropy": float(np.exp(float(np.mean(ent)))),
        "mean_max_prob": float(np.mean(np.max(P, axis=1))),
        "fraction_rows_soft_bg_gt_0.5": float(np.mean(P[:, 0] > 0.5)),
        "fraction_rows_soft_bg_gt_0.9": float(np.mean(P[:, 0] > 0.9)),
        "hard_argmax_background_fraction": float(np.mean(hard == 0)),
        "hard_argmax_foreground_classes_present": int(np.count_nonzero(counts[1:])),
        "hard_argmax_classes_present": int(np.count_nonzero(counts)),
        "hard_argmax_max_class_fraction": float(np.max(counts) / max(n, 1)),
    }


def metrics_close_recursive(stored, recomputed, path=""):
    maxd = 0.0
    ok = True
    if isinstance(recomputed, dict):
        if not isinstance(stored, dict) or set(stored.keys()) != set(recomputed.keys()):
            return False, float("inf")
        for k in recomputed:
            o, d = metrics_close_recursive(stored[k], recomputed[k], path + "/" + str(k))
            ok = ok and o
            maxd = max(maxd, d)
        return ok, maxd
    if isinstance(recomputed, list):
        if not isinstance(stored, list) or len(stored) != len(recomputed):
            return False, float("inf")
        for i, (x, y) in enumerate(zip(stored, recomputed)):
            o, d = metrics_close_recursive(x, y, path + f"[{i}]")
            ok = ok and o
            maxd = max(maxd, d)
        return ok, maxd
    if isinstance(recomputed, bool):
        return bool(stored) == bool(recomputed), 0.0
    if isinstance(recomputed, (int, np.integer)):
        try:
            return int(stored) == int(recomputed), 0.0
        except Exception:
            return False, float("inf")
    d = abs(float(stored) - float(recomputed))
    return bool(d <= C.TOL_ATOL + C.TOL_RTOL * abs(float(recomputed))), d


def matching_actual_checks(z, target_q, sol, offset_seed=0):
    """Verify residual, identity, offset invariance, monotonicity, foreground preservation."""
    n = z.shape[0]
    idx = np.arange(n, dtype=np.float64)
    offsets = np.sin(idx * (0.31 + 0.07 * offset_seed)) * 7.5 + \
        np.cos(idx * (1.07 + 0.03 * offset_seed)) * 3.0
    sol_shift = M.solve_background_logit_delta(z + offsets[:, None], target_q)
    p_adj = C.B.softmax_np(M.adjust_background_logit(z, sol["delta"]))
    p_shift = C.B.softmax_np(M.adjust_background_logit(z + offsets[:, None], sol_shift["delta"]))
    sol_identity = M.solve_background_logit_delta(z, M.reference_mean_background_prob(z))
    z_adj = M.adjust_background_logit(z, sol["delta"])
    fg_preserved = bool(np.array_equal(z_adj[:, 1:], z[:, 1:]))
    fg_before = z[:, 1:]
    fg_after = z_adj[:, 1:]
    fg_pair_before = fg_before[:, None, :] - fg_before[:, :, None]
    fg_pair_after = fg_after[:, None, :] - fg_after[:, :, None]
    fg_pair_preserved = bool(np.array_equal(fg_pair_before, fg_pair_after))
    dgrid = np.array([sol["delta"] - 2.0, sol["delta"] - 1.0, sol["delta"],
                      sol["delta"] + 1.0, sol["delta"] + 2.0], dtype=np.float64)
    fvals = np.array([M.mean_background_prob(z, d) for d in dgrid], dtype=np.float64)
    min_step = float(np.min(np.diff(fvals)))
    checks = {
        "residual_le_1e-10": bool(sol["residual_abs"] <= C.PROB_RESIDUAL_MAX),
        "adjusted_mean_equals_target": bool(abs(sol["adjusted_mean_bg_prob"] - target_q) <= C.PROB_RESIDUAL_MAX),
        "identity_self_match_delta_zero": bool(
            abs(sol_identity["delta"]) <= 1e-12 and sol_identity["residual_abs"] <= C.PROB_RESIDUAL_MAX),
        "offset_invariance_delta_diff": bool(abs(sol["delta"] - sol_shift["delta"]) <= 1e-10),
        "offset_invariance_prob_diff": bool(float(np.max(np.abs(p_adj - p_shift))) <= 1e-10),
        "monotonicity_local_strict": bool(min_step > 0.0 and sol["derivative_at_root"] > 0.0),
        "foreground_logits_preserved": fg_preserved,
        "foreground_pairwise_differences_preserved": fg_pair_preserved,
    }
    details = {
        "target_q": float(target_q),
        "adjusted_mean_bg_prob": float(sol["adjusted_mean_bg_prob"]),
        "residual_abs": float(sol["residual_abs"]),
        "offset_delta_diff": float(abs(sol["delta"] - sol_shift["delta"])),
        "offset_prob_max_abs_diff": float(np.max(np.abs(p_adj - p_shift))),
        "identity_delta": float(sol_identity["delta"]),
        "identity_residual": float(sol_identity["residual_abs"]),
        "monotonicity_min_step": min_step,
        "derivative_at_root": float(sol["derivative_at_root"]),
        "foreground_max_abs_diff": float(np.max(np.abs(fg_after - fg_before))),
        "foreground_pairwise_max_abs_diff": float(np.max(np.abs(fg_pair_after - fg_pair_before))),
    }
    return {"passed": bool(all(checks.values())), "checks": checks, "details": details}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotation", type=int, required=True)
    args = ap.parse_args()
    rotation = int(args.rotation)
    if rotation < 0 or rotation >= C.N_ROTATIONS:
        raise ValueError("invalid rotation")
    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()
    proto = C.verify_protocol()
    proto_sha = C.sha256_file(C.PROTOCOL_PATH)
    outdirs = {k: os.path.join(C.PBR1CR_PRIVATE, k) for k in ("rotations", "predictions", "models")}
    for d in outdirs.values():
        os.makedirs(d, exist_ok=True)
    out_json = os.path.join(outdirs["rotations"], f"rot{rotation}.json")
    out_preds = os.path.join(outdirs["predictions"], f"rot{rotation}.npz")
    out_models = os.path.join(outdirs["models"], f"rot{rotation}.npz")
    if os.path.isfile(out_json) and os.path.isfile(out_preds) and os.path.isfile(out_models):
        old = C.load_json(out_json)
        if old.get("protocol_sha256") == proto_sha and old.get("rotation") == rotation:
            print(f"PBR1CR_SKIP rotation={rotation}", flush=True)
            return

    self_test = M.self_test_matching()
    if not self_test.get("passed"):
        raise RuntimeError(f"probability matching self-test failed: {self_test}")
    solver_check = S.self_check_objective_gradient()
    if not solver_check.get("passed"):
        raise RuntimeError("solver self-check failed")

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
    manifest_master = A.manifest_master_sha(all_shas)
    pbr1c_proto = C.load_json(C.PBR1C_PROTOCOL_PATH)
    if manifest_master != pbr1c_proto["prerequisites"]["pbr1a_manifest_master_sha256"]:
        raise RuntimeError("manifest master hash mismatch")

    annotations = A.load_annotations()
    labels_by_p = {p: A.midpoint_labels(p, annotations) for p in C.PARTICIPANTS}
    labels_eval = {p: labels_by_p[p] for p in eval_ps}

    # Verified PB-R1C teacher maps (protected historical artifacts).
    ta_path = os.path.join(C.PBR1C_PRIVATE, "teachers", f"rot{rotation}.json")
    tm_path = os.path.join(C.PBR1C_PRIVATE, "teachers", f"rot{rotation}.npz")
    ta = C.load_json(ta_path)
    if ta.get("protocol_sha256") != C.PBR1C_PROTOCOL_SHA or int(ta["rotation"]) != rotation:
        raise RuntimeError("PB-R1C teacher audit metadata mismatch")
    tm = np.load(tm_path)
    teacher_maps = {}
    teacher_hashes = {}
    for rep in C.TEACHER_REPS:
        Wt = np.asarray(tm[f"W__{rep}"], dtype=np.float64).copy()
        bt = np.asarray(tm[f"b__{rep}"], dtype=np.float64).copy()
        h = hashlib.sha256(Wt.tobytes() + bt.tobytes()).hexdigest()
        if h != ta["teachers"][rep]["map_sha256"]:
            raise RuntimeError(f"PB-R1C teacher map hash mismatch: {rep}")
        teacher_maps[rep] = (Wt, bt)
        teacher_hashes[rep] = h
    tm.close()
    pbr1c_rot_path = os.path.join(C.PBR1C_PRIVATE, "rotations", f"rot{rotation}.json")
    pbr1c_rot = C.load_json(pbr1c_rot_path)
    if pbr1c_rot.get("protocol_sha256") != C.PBR1C_PROTOCOL_SHA or int(pbr1c_rot["rotation"]) != rotation:
        raise RuntimeError("PB-R1C rotation dependency mismatch")

    # Unpaired-pool-only preprocessing, identical to PB-R1C.
    imu_pool_raw = []
    for p in roles["imu_only"]:
        raw = np.load(A.feature_path(p, "inertial"), allow_pickle=False)
        imu_pool_raw.append(np.asarray(raw[::2, :], dtype=np.float64))
        del raw
    pre_imu = PR.fit_modality_preprocessor(imu_pool_raw, pca_dim=16)
    del imu_pool_raw
    vid_pool_raw = []
    for p in roles["video_labeled"]:
        raw = np.load(A.feature_path(p, "visual"), allow_pickle=False)
        vid_pool_raw.append(np.asarray(raw[::2, :], dtype=np.float64))
        del raw
    pre_vid = PR.fit_modality_preprocessor(vid_pool_raw, pca_dim=32)
    del vid_pool_raw
    r1a_rot = C.load_json(os.path.join(C.PBR1A_PRIVATE, "rotations", f"rot{rotation}.json"))
    pre_parity = {}
    for mod, pre, dd in (("inertial", pre_imu, 16), ("visual", pre_vid, 16)):
        st = r1a_rot["preprocessing"][mod]
        sv_ok = np.allclose(pre["singular_values"][:dd], st["singular_values"],
                            atol=C.TOL_ATOL, rtol=C.TOL_RTOL)
        cs_ok = np.allclose(pre["component_scale"][:dd], st["component_scale"],
                            atol=C.TOL_ATOL, rtol=C.TOL_RTOL)
        int_ok = (int(pre["n_train_rows"]) == int(st["n_train_rows"]) and
                  int(pre["active_dim"]) == int(st["active_dim"]) and
                  int(pre["valid_rank"]) == int(st["valid_rank"]))
        pre_parity[mod] = {"singular_values_ok": bool(sv_ok), "component_scale_ok": bool(cs_ok),
                           "integer_ok": bool(int_ok)}
        if not (sv_ok and cs_ok and int_ok):
            raise RuntimeError(f"preprocessing parity failure {mod}")

    eval_imu = {"native": {}, "pca16": {}}
    eval_teacher_logits = {"native": {}, "pca16_standardized": {}}
    for p in eval_ps:
        zi = C.B.load_sampled_native(pre_imu, p, "inertial", None)
        eval_imu["native"][p] = zi
        eval_imu["pca16"][p] = C.B.transform_student_pca16(pre_imu, zi)
        zv = C.B.load_sampled_native(pre_vid, p, "visual", None)
        for rep in C.TEACHER_REPS:
            Z = C.B.transform_teacher_rep(pre_vid, zv, rep)
            Wt, bt = teacher_maps[rep]
            eval_teacher_logits[rep][p] = Z @ Wt.T + bt[None, :]

    # Verify and cache reused original cells from PB-R1C/PB-R1BR.
    p1br_models = np.load(os.path.join(C.PBR1BR_PRIVATE, "models", f"rot{rotation}.npz"))
    p1br_preds = np.load(os.path.join(C.PBR1BR_PRIVATE, "predictions", f"rot{rotation}.npz"))
    original_cells = []
    orig_pred_checked = 0
    orig_max_metric_err = 0.0
    orig_pred_exact = True
    orig_metric_ok = True
    orig_cache = {}
    for cell in pbr1c_rot["reused_cells"]:
        if (cell.get("method") != C.METHOD or cell.get("teacher_variant", "original") != C.ORIGINAL_VARIANT or
                cell.get("teacher_representation") not in C.TEACHER_REPS or
                cell.get("student_representation") not in C.STUDENT_REPS):
            continue
        fid = cell["fit_id"]
        srep = cell["student_representation"]
        if fid not in orig_cache:
            Wm = np.asarray(p1br_models[f"W__{fid}"], dtype=np.float64)
            bm = np.asarray(p1br_models[f"b__{fid}"], dtype=np.float64)
            mets = {}
            for p in eval_ps:
                lg = eval_imu[srep][p] @ Wm.T + bm[None, :]
                pred = np.argmax(lg, axis=1).astype(np.int8)
                if not np.array_equal(pred, p1br_preds[f"{fid}|{p}"]):
                    orig_pred_exact = False
                orig_pred_checked += 1
                mets[p] = C.B.compute_prob_metrics(labels_eval[p], lg)
            orig_cache[fid] = mets
            ok, maxd = metrics_close_recursive(cell["metrics_by_participant"], mets, "reuse_orig")
            orig_max_metric_err = max(orig_max_metric_err, maxd)
            orig_metric_ok = orig_metric_ok and ok
        nc = {
            "method": C.METHOD, "teacher_representation": cell["teacher_representation"],
            "teacher_variant": C.ORIGINAL_VARIANT,
            "student_representation": srep, "representation": srep,
            "condition_key": cell["condition_key"], "budget": cell["budget"],
            "strategy": cell["strategy"],
            "seeds": [int(x) for x in cell["seeds"]], "fit_id": fid,
            "temperature": 1.0, "selection_key": cell.get("selection_key"),
            "metrics_by_participant": orig_cache[fid],
            "new": False, "source": "pbr1cr_reused_pbr1c_original",
            "source_fit_id": fid,
        }
        original_cells.append(nc)
    p1br_models.close()
    p1br_preds.close()
    if (len(original_cells) != 16 or len(orig_cache) != 16 or
            not orig_pred_exact or not orig_metric_ok):
        raise RuntimeError(f"original cell reuse parity failed: cells={len(original_cells)} fits={len(orig_cache)}")
    original_parity = {
        "n_cells_checked": len(original_cells), "n_fits_checked": len(orig_cache),
        "n_predictions_checked": orig_pred_checked,
        "predictions_all_exact": bool(orig_pred_exact),
        "metrics_all_close": bool(orig_metric_ok),
        "max_metric_abs_diff": float(orig_max_metric_err),
    }

    # Verify and cache reused historical raw-logit intervention cells from PB-R1C.
    p1c_models = np.load(os.path.join(C.PBR1C_PRIVATE, "models", f"rot{rotation}.npz"))
    p1c_preds = np.load(os.path.join(C.PBR1C_PRIVATE, "predictions", f"rot{rotation}.npz"))
    historical_cells = []
    hist_pred_checked = 0
    hist_max_metric_err = 0.0
    hist_pred_exact = True
    hist_metric_ok = True
    hist_cache = {}
    for cell in pbr1c_rot["new_cells"]:
        if (cell.get("method") != C.METHOD or
                cell.get("teacher_variant") != C.HIST_RAWLOGIT_VARIANT or
                cell.get("teacher_representation") not in C.TEACHER_REPS or
                cell.get("student_representation") not in C.STUDENT_REPS):
            continue
        fid = cell["fit_id"]
        srep = cell["student_representation"]
        if fid not in hist_cache:
            Wm = np.asarray(p1c_models[f"W__{fid}"], dtype=np.float64)
            bm = np.asarray(p1c_models[f"b__{fid}"], dtype=np.float64)
            mets = {}
            for p in eval_ps:
                lg = eval_imu[srep][p] @ Wm.T + bm[None, :]
                pred = np.argmax(lg, axis=1).astype(np.int8)
                if not np.array_equal(pred, p1c_preds[f"{fid}|{p}"]):
                    hist_pred_exact = False
                hist_pred_checked += 1
                mets[p] = C.B.compute_prob_metrics(labels_eval[p], lg)
            hist_cache[fid] = mets
            ok, maxd = metrics_close_recursive(cell["metrics_by_participant"], mets, "reuse_hist")
            hist_max_metric_err = max(hist_max_metric_err, maxd)
            hist_metric_ok = hist_metric_ok and ok
        nc = {
            "method": C.METHOD, "teacher_representation": cell["teacher_representation"],
            "teacher_variant": C.HIST_RAWLOGIT_VARIANT,
            "student_representation": srep, "representation": srep,
            "condition_key": cell["condition_key"], "budget": cell["budget"],
            "strategy": cell["strategy"],
            "seeds": [int(x) for x in cell["seeds"]], "fit_id": fid,
            "temperature": 1.0, "selection_key": cell.get("selection_key"),
            "metrics_by_participant": hist_cache[fid],
            "new": False, "source": "pbr1cr_reused_pbr1c_rawlogit",
            "source_fit_id": fid,
        }
        historical_cells.append(nc)
    p1c_models.close()
    p1c_preds.close()
    if (len(historical_cells) != 16 or len(hist_cache) != 16 or
            not hist_pred_exact or not hist_metric_ok):
        raise RuntimeError(f"historical raw-logit reuse parity failed: cells={len(historical_cells)} fits={len(hist_cache)}")
    historical_parity = {
        "n_cells_checked": len(historical_cells), "n_fits_checked": len(hist_cache),
        "n_predictions_checked": hist_pred_checked,
        "predictions_all_exact": bool(hist_pred_exact),
        "metrics_all_close": bool(hist_metric_ok),
        "max_metric_abs_diff": float(hist_max_metric_err),
    }

    # Unified reused teacher diagnostics/eval metrics for original and raw-logit.
    teacher_target_diag = {}
    teacher_eval_metrics = {}
    for cond in C.CONDITIONS:
        for trep in C.TEACHER_REPS:
            for variant in (C.ORIGINAL_VARIANT, C.HIST_RAWLOGIT_VARIANT):
                key = f"{cond}|{trep}|{variant}"
                teacher_target_diag[key] = pbr1c_rot["teacher_target_diagnostics"][key]
                teacher_eval_metrics.setdefault(cond, {}).setdefault(trep, {})[variant] = \
                    pbr1c_rot["teacher_eval_metrics_by_condition"][cond][trep][variant]

    new_cells = []
    fit_metadata = {}
    pred_store = {}
    model_maps = {}
    matching_metadata = {}
    historical_move_probe = {}

    def register_map(fid, W, b):
        model_maps[fid] = {"W": np.asarray(W, dtype=np.float64), "b": np.asarray(b, dtype=np.float64)}

    def run_fit(fid, X, Psoft, srep, trep, info):
        fit = S.fit_soft_distillation_converged(X, Psoft, C=C.SOFT_C)
        Wf = fit["W"]
        bf = fit["b"]
        register_map(fid, Wf.T, bf)
        logits_eval = {}
        for p in eval_ps:
            lg = eval_imu[srep][p] @ Wf + bf[None, :]
            logits_eval[p] = lg
            pred_store[f"{fid}|{p}"] = np.argmax(lg, axis=1).astype(np.int8)
        mets = {p: C.B.compute_prob_metrics(labels_eval[p], logits_eval[p]) for p in eval_ps}
        meta = {
            "method": C.METHOD, "teacher_representation": trep,
            "teacher_variant": C.PROB_MATCH_VARIANT,
            "student_representation": srep, "representation": srep,
            "budget": info["budget"], "strategy": info["strategy"],
            "condition_key": info["condition_key"], "temperature": 1.0,
            "C": float(C.SOFT_C), "solver": fit["solver"], "converged": bool(fit["converged"]),
            "objective": float(fit["objective"]), "grad_inf_norm": float(fit["grad_inf_norm"]),
            "grad_l2_norm": float(fit["grad_l2_norm"]), "gtol": float(fit["gtol"]),
            "objective_def": fit["objective_def"], "regularization_C": fit["regularization_C"],
            "init": fit["init"], "bias_gauge": fit["bias_gauge"],
            "orthogonal_feature_basis": fit["orthogonal_feature_basis"],
            "lbfgs": fit["lbfgs"], "newton": fit["newton"],
            "function_calls_objective": int(fit["function_calls_objective"]),
            "solver_wall_s": float(fit["wall_s"]), "solver_cpu_s": float(fit["cpu_s"]),
            "silent_iteration_limit_acceptance": False,
            "n_rows": int(X.shape[0]), "n_features": int(X.shape[1]),
            "linear_input": "imu", "model_weight_shape": [C.NUM_CLASSES, int(X.shape[1])],
        }
        fit_metadata[fid] = meta
        cell = {
            "method": C.METHOD, "teacher_representation": trep,
            "teacher_variant": C.PROB_MATCH_VARIANT,
            "student_representation": srep, "representation": srep,
            "budget": info["budget"], "strategy": info["strategy"],
            "condition_key": info["condition_key"], "seeds": [int(x) for x in info["seeds"]],
            "selection_key": info["selection_key"], "fit_id": fid,
            "temperature": 1.0, "metrics_by_participant": mets, "new": True,
            "source": "pbr1cr_new",
        }
        new_cells.append(cell)
        return mets

    for cond in C.CONDITIONS:
        rows_by_p = C.B.manifest_rows(manifests[C.SEEDS[0]], cond)
        info = {"budget": C.B.CONDITION_BUDGET[cond], "strategy": C.B.CONDITION_STRATEGY[cond],
                "condition_key": cond, "seeds": C.SEEDS,
                "selection_key": cond if cond != "all_pair" else "all_pair"}
        imu_anchor = {p: C.B.load_sampled_native(pre_imu, p, "inertial", rows_by_p[p]) for p in anchors}
        vid_anchor = {p: C.B.load_sampled_native(pre_vid, p, "visual", rows_by_p[p]) for p in anchors}
        X_by_student = {
            "native": np.concatenate([imu_anchor[p] for p in anchors], axis=0),
            "pca16": np.concatenate([C.B.transform_student_pca16(pre_imu, imu_anchor[p]) for p in anchors], axis=0),
        }
        z_by_teacher = {}
        for trep in C.TEACHER_REPS:
            Z = np.concatenate([C.B.transform_teacher_rep(pre_vid, vid_anchor[p], trep) for p in anchors], axis=0)
            Wt, bt = teacher_maps[trep]
            z_by_teacher[trep] = Z @ Wt.T + bt[None, :]
        q_native = float(np.mean(C.B.softmax_np(z_by_teacher["native"])[:, 0]))
        q_pca = float(np.mean(C.B.softmax_np(z_by_teacher["pca16_standardized"])[:, 0]))
        raw_means = {rep: float(np.mean(z_by_teacher[rep][:, 0])) for rep in C.TEACHER_REPS}
        raw_shift = {"native": raw_means["pca16_standardized"] - raw_means["native"],
                     "pca16_standardized": raw_means["native"] - raw_means["pca16_standardized"]}
        historical_move_probe[cond] = {
            "original_mean_bg_prob_native": q_native,
            "original_mean_bg_prob_pca16_standardized": q_pca,
            "mean_bg_logit_native": raw_means["native"],
            "mean_bg_logit_pca16_standardized": raw_means["pca16_standardized"],
            "rawlogit_shift_native": raw_shift["native"],
            "rawlogit_shift_pca16_standardized": raw_shift["pca16_standardized"],
            "rawlogit_matched_mean_bg_prob_native": float(np.mean(C.B.softmax_np(
                M.adjust_background_logit(z_by_teacher["native"], raw_shift["native"]))[:, 0])),
            "rawlogit_matched_mean_bg_prob_pca16_standardized": float(np.mean(C.B.softmax_np(
                M.adjust_background_logit(z_by_teacher["pca16_standardized"], raw_shift["pca16_standardized"]))[:, 0])),
            "pb_r1c_stored_rawlogit_shift_native": float(
                pbr1c_rot["background_logit_match_shifts_selected_anchor"][cond]["native_matched_to_pca16_shift"]),
            "pb_r1c_stored_rawlogit_shift_pca16_standardized": float(
                pbr1c_rot["background_logit_match_shifts_selected_anchor"][cond]["pca16_matched_to_native_shift"]),
        }
        for d in ("native", "pca16_standardized"):
            if abs(historical_move_probe[cond][f"rawlogit_shift_{d}"] -
                   historical_move_probe[cond][f"pb_r1c_stored_rawlogit_shift_{d}"]) > 1e-10:
                raise RuntimeError(f"historical raw-logit shift mismatch {cond} {d}")

        # Both directions solved independently from source logits and reference mean prob.
        target_by_teacher = {"native": q_pca, "pca16_standardized": q_native}
        for trep in C.TEACHER_REPS:
            z = z_by_teacher[trep]
            target_q = target_by_teacher[trep]
            sol = M.solve_background_logit_delta(z, target_q)
            actual = matching_actual_checks(z, target_q, sol, offset_seed=rotation + len(cond))
            if not actual["passed"]:
                raise RuntimeError(f"matching actual check failed {cond} {trep}: {actual}")
            meta = {
                "condition_key": cond,
                "variant": C.PROB_MATCH_VARIANT,
                "source_teacher": trep,
                "reference_teacher": "pca16_standardized" if trep == "native" else "native",
                "target_reference_mean_bg_prob": float(target_q),
                "source_mean_bg_prob_before": float(sol["source_mean_bg_prob_before"]),
                "delta": float(sol["delta"]),
                "adjusted_mean_bg_prob": float(sol["adjusted_mean_bg_prob"]),
                "residual_abs": float(sol["residual_abs"]),
                "bracket_lo": float(sol["bracket_lo"]), "bracket_hi": float(sol["bracket_hi"]),
                "bracket_f_lo": float(sol["bracket_f_lo"]), "bracket_f_hi": float(sol["bracket_f_hi"]),
                "iterations": int(sol["iterations"]), "method": sol["method"],
                "derivative_at_root": float(sol["derivative_at_root"]),
                "n_rows": int(sol["n_rows"]),
                "checks": actual["checks"], "check_details": actual["details"],
                "historical_rawlogit_shift_for_source": float(raw_shift[trep]),
                "historical_rawlogit_matched_mean_bg_prob_for_source":
                    historical_move_probe[cond][f"rawlogit_matched_mean_bg_prob_{trep}"],
            }
            matching_metadata[f"{cond}|{trep}"] = meta
            z_adj = M.adjust_background_logit(z, sol["delta"])
            P_corr = C.B.softmax_np(z_adj)
            teacher_target_diag[f"{cond}|{trep}|{C.PROB_MATCH_VARIANT}"] = target_diag(P_corr)
            # Teacher eval-video variant metrics use the same selected-anchor delta.
            div = {}
            for p in eval_ps:
                lgev = eval_teacher_logits[trep][p].copy()
                lgev[:, 0] += sol["delta"]
                div[p] = C.B.compute_prob_metrics(labels_eval[p], lgev)
            teacher_eval_metrics[cond][trep][C.PROB_MATCH_VARIANT] = div
            for srep in C.STUDENT_REPS:
                fid = f"sdprob_{cond}_{trep}_t_{srep}_s"
                run_fit(fid, X_by_student[srep], P_corr, srep, trep, info)
        print(f"PBR1CR_COND_DONE rotation={rotation} cond={cond} wall={time.perf_counter()-t_wall0:.1f}s", flush=True)

    if len(new_cells) != 16 or len(fit_metadata) != 16 or len(pred_store) != 16 * 4:
        raise RuntimeError(f"unexpected new corrected counts {len(new_cells)} {len(fit_metadata)} {len(pred_store)}")
    if len(matching_metadata) != 8:
        raise RuntimeError(f"unexpected matching metadata count {len(matching_metadata)}")
    if len(teacher_target_diag) != 24 or len(teacher_eval_metrics) != 4:
        raise RuntimeError("unexpected unified teacher diagnostics counts")
    pred_tmp = out_preds + ".tmp.npz"
    np.savez_compressed(pred_tmp, **pred_store)
    os.replace(pred_tmp, out_preds)
    model_arrays = {}
    for fid, mm in model_maps.items():
        model_arrays[f"W__{fid}"] = mm["W"]
        model_arrays[f"b__{fid}"] = mm["b"]
    mod_tmp = out_models + ".tmp.npz"
    np.savez_compressed(mod_tmp, **model_arrays)
    os.replace(mod_tmp, out_models)
    elapsed_wall = time.perf_counter() - t_wall0
    elapsed_cpu = time.process_time() - t_cpu0
    peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    result = {
        "schema": "pbr1cr-rotation-result-v1",
        "rotation": int(rotation),
        "protocol_sha256": proto_sha,
        "numerical_environment": C.numerical_environment(),
        "roles": roles,
        "preprocessing_parity": pre_parity,
        "pbr1c_protocol_sha256": C.PBR1C_PROTOCOL_SHA,
        "pbr1c_teacher_audit_file_sha256": C.sha256_file(ta_path),
        "pbr1c_teacher_map_hashes": teacher_hashes,
        "pbr1c_rotation_file_sha256": C.sha256_file(pbr1c_rot_path),
        "solver_self_check": solver_check,
        "matching_self_test": self_test,
        "matching_metadata": matching_metadata,
        "historical_rawlogit_reconstruction": historical_move_probe,
        "reused_original_parity": original_parity,
        "reused_historical_rawlogit_parity": historical_parity,
        "reused_original_cells": original_cells,
        "reused_historical_rawlogit_cells": historical_cells,
        "new_cells": new_cells,
        "fit_metadata": fit_metadata,
        "teacher_target_diagnostics": teacher_target_diag,
        "teacher_eval_metrics_by_condition": teacher_eval_metrics,
        "counts": {
            "n_new_cells": len(new_cells),
            "n_new_fits": len(fit_metadata),
            "n_new_prediction_keys": len(pred_store),
            "n_new_model_maps": len(model_maps),
            "n_reused_original_cells": len(original_cells),
            "n_reused_historical_rawlogit_cells": len(historical_cells),
            "n_teacher_target_diag": len(teacher_target_diag),
            "n_teacher_eval_variant_entries": sum(
                len(v) for c in teacher_eval_metrics.values() for v in c.values()),
        },
        "runtime": {
            "wall_s": float(elapsed_wall), "cpu_s": float(elapsed_cpu),
            "peak_rss_bytes": int(peak_rss),
            "predictions_npz_bytes": int(os.path.getsize(out_preds)),
            "models_npz_bytes": int(os.path.getsize(out_models)),
        },
    }
    C.save_json_atomic(out_json, result)
    print(f"PBR1CR_ROT_DONE rotation={rotation} wall={elapsed_wall:.1f}s cpu={elapsed_cpu:.1f}s "
          f"new_fits={len(fit_metadata)} reused_orig={len(original_cells)} reused_hist={len(historical_cells)}", flush=True)


if __name__ == "__main__":
    main()
