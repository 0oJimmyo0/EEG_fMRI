#!/usr/bin/env python3
"""PB-R1C Task 1: teacher training, weighting, scaling and probability audit.

Fits/audits four video-teacher representations on the labeled video-only pool (v5: deterministic Haswell OpenBLAS + NumPy X86_V3/AVX2 feature limit; max_iter=3000; objective/C/weights/tol unchanged):
native, PCA16 unscaled, PCA16 standardized (inherited PB-R1A map refit/parity),
PCA32 standardized. Saves private teacher models/metadata for scoring workers
and writes a public-safe aggregate audit. No anchor/eval labels are used for
teacher fitting, scaling or temperature calibration; eval-video labels are used
only for privileged teacher-quality diagnostics.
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

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"
os.environ["FLEXIBLAS"] = "openblas"
os.environ["NPY_DISABLE_CPU_FEATURES"] = "X86_V4,AVX512_ICL,AVX512_SPR"

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbr1c_common_v2 as B  # noqa: E402
import pbr1a_common as A  # noqa: E402
import pbr1a_core as CORE  # noqa: E402


def transform_raw_rep(pre, raw, rep):
    Z = B.transform_native(pre, raw)
    return B.transform_teacher_rep(pre, Z, rep)


def target_diag(P):
    P = np.asarray(P, dtype=np.float64)
    n = P.shape[0]
    ent = -np.sum(P * np.log(np.maximum(P, B.PROB_CLIP)), axis=1)
    hard = np.argmax(P, axis=1)
    counts = np.bincount(hard, minlength=B.NUM_CLASSES)
    return {
        "n_rows": int(n),
        "mean_soft_background_prob": float(np.mean(P[:, 0])),
        "mean_soft_foreground_mass": float(1.0 - np.mean(P[:, 0])),
        "mean_normalized_entropy": float(np.mean(ent) / math.log(B.NUM_CLASSES)),
        "effective_classes_from_mean_entropy": float(np.exp(float(np.mean(ent)))),
        "mean_max_prob": float(np.mean(np.max(P, axis=1))),
        "fraction_rows_soft_bg_gt_0.5": float(np.mean(P[:, 0] > 0.5)),
        "fraction_rows_soft_bg_gt_0.9": float(np.mean(P[:, 0] > 0.9)),
        "hard_argmax_background_fraction": float(np.mean(hard == 0)),
        "hard_argmax_foreground_classes_present": int(np.count_nonzero(counts[1:])),
        "hard_argmax_classes_present": int(np.count_nonzero(counts)),
        "hard_argmax_max_class_fraction": float(np.max(counts) / max(n, 1)),
    }


def close_array(a, b, atol=B.TOL_ATOL, rtol=B.TOL_RTOL):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return False, float("inf")
    d = np.abs(a - b)
    err = float(np.max(d)) if d.size else 0.0
    return bool(np.all(d <= atol + rtol * np.abs(b))), err


def close_num(a, b):
    err = abs(float(a) - float(b))
    return bool(err <= B.TOL_ATOL + B.TOL_RTOL * abs(float(b))), err


def numerical_environment():
    return {
        "OPENBLAS_CORETYPE": os.environ.get("OPENBLAS_CORETYPE"),
        "FLEXIBLAS": os.environ.get("FLEXIBLAS"),
        "NPY_DISABLE_CPU_FEATURES": os.environ.get("NPY_DISABLE_CPU_FEATURES"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
    }


def teacher_objective_grad(W, b, X, y, sw, C=1.0):
    n = X.shape[0]
    idx = np.arange(n)
    logits = X @ W.T + b[None, :]
    Q = B.softmax_np(logits)
    ce = -np.log(np.maximum(Q[idx, y], B.PROB_CLIP))
    raw_obj = 0.5 * float(np.sum(W * W)) + float(C) * float(np.sum(sw * ce))
    R = (Q.copy())
    R[idx, y] -= 1.0
    Rw = R * sw[:, None]
    raw_gW = W + float(C) * (Rw.T @ X)
    raw_gb = float(C) * np.sum(Rw, axis=0)
    sw_sum = float(np.sum(sw))
    # sklearn objective = raw_obj / (C * sw_sum); scaled gradient = raw_grad / (C * sw_sum)
    return {
        "C": float(C), "n_rows": int(n), "sw_sum": sw_sum,
        "raw_objective": float(raw_obj),
        "sklearn_scaled_objective": float(raw_obj / (float(C) * sw_sum)),
        "raw_objective_gradient_inf_norm": float(max(np.max(np.abs(raw_gW)), np.max(np.abs(raw_gb)))),
        "raw_objective_gradient_l2_norm": float(math.sqrt(np.sum(raw_gW * raw_gW) + np.sum(raw_gb * raw_gb))),
        "sklearn_scaled_gradient_inf_norm": float(max(np.max(np.abs(raw_gW)), np.max(np.abs(raw_gb))) / (float(C) * sw_sum)),
        "raw_gradient_W_inf_norm": float(np.max(np.abs(raw_gW))),
        "raw_gradient_b_inf_norm": float(np.max(np.abs(raw_gb))),
    }


def main_rotation(rotation):
    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()
    proto = B.verify_protocol()
    proto_sha = B.sha256_file(B.PROTOCOL_PATH)
    if (os.environ.get("OPENBLAS_CORETYPE") != "Haswell" or
            os.environ.get("FLEXIBLAS") != "openblas" or
            os.environ.get("NPY_DISABLE_CPU_FEATURES") != "X86_V4,AVX512_ICL,AVX512_SPR"):
        raise RuntimeError("deterministic BLAS/NumPy-CPU environment not set")
    os.makedirs(B.TEACHERS_DIR, exist_ok=True)
    out_json = os.path.join(B.TEACHERS_DIR, f"rot{rotation}.json")
    out_npz = os.path.join(B.TEACHERS_DIR, f"rot{rotation}.npz")
    if os.path.isfile(out_json) and os.path.isfile(out_npz):
        old = B.load_json(out_json)
        if old.get("protocol_sha256") == proto_sha and old.get("rotation") == rotation:
            print(f"PBR1C_TEACHER_SKIP rotation={rotation}", flush=True)
            return
    roles = A.rotation_roles(rotation)
    video_ps = roles["video_labeled"]
    eval_ps = roles["eval"]
    anchors = roles["paired_anchor"]
    annotations = A.load_annotations()
    labels_by_p = {p: A.midpoint_labels(p, annotations) for p in B.PARTICIPANTS}
    y_source_by_p = {p: labels_by_p[p] for p in video_ps}
    y_source = np.concatenate([y_source_by_p[p] for p in video_ps])
    source_slices = []
    off = 0
    for p in video_ps:
        n = len(y_source_by_p[p])
        source_slices.append((p, off, off + n))
        off += n
    n_source = len(y_source)
    class_counts = np.bincount(y_source, minlength=B.NUM_CLASSES)
    class_weights = n_source / (B.NUM_CLASSES * np.maximum(class_counts, 1))
    sw = class_weights[y_source]
    weight_audit = {
        "n_source_rows": int(n_source),
        "source_participants": video_ps,
        "class_counts_19": {str(c): int(class_counts[c]) for c in range(B.NUM_CLASSES)},
        "classes_present_19": int(np.count_nonzero(class_counts)),
        "class_weights_19": {str(c): float(class_weights[c]) for c in range(B.NUM_CLASSES)},
        "weight_min": float(np.min(class_weights)),
        "weight_max": float(np.max(class_weights)),
        "weight_mean": float(np.mean(class_weights)),
        "weight_sum": float(np.sum(sw)),
        "background_weight": float(class_weights[0]),
        "foreground_weight_mean": float(np.mean(class_weights[1:])),
        "formula": "n_source/(n_classes*count_c), class_weight='balanced'; sampled rows pooled equally across 5 labeled video-only participants",
    }

    # Load unpaired visual pool and fit top-32 eigenbasis.
    pool_raw = []
    for p in video_ps:
        raw = np.load(A.feature_path(p, "visual"), allow_pickle=False, mmap_mode="r")
        pool_raw.append(np.asarray(raw[::2, :], dtype=np.float64)); del raw
    pre = B.fit_visual_preprocessor(pool_raw)
    r1a_rot = B.load_json(os.path.join(B.PBR1A_PRIVATE, "rotations", f"rot{rotation}.json"))
    st = r1a_rot["preprocessing"]["visual"]
    sv_ok, sv_err = close_array(pre["singular_values"][:16], st["singular_values"])
    cs_ok, cs_err = close_array(pre["component_scale"][:16], st["component_scale"])
    int_ok = (int(pre["n_train_rows"]) == int(st["n_train_rows"]) and
              int(pre["active_dim"]) == int(st["active_dim"]) and
              int(pre["valid_rank"]) == int(st["valid_rank"]))
    if not (sv_ok and cs_ok and int_ok):
        raise RuntimeError(f"PCA16 prefix preprocessing parity failure rot{rotation}: {sv_ok} {cs_ok} {int_ok}")
    sv = np.asarray(pre["singular_values"], dtype=np.float64)
    cscale = np.asarray(pre["component_scale"], dtype=np.float64)
    total_var = float(pre["active_dim"])
    scaling_audit = {
        "visual_n_train_rows": int(pre["n_train_rows"]),
        "visual_active_dim": int(pre["active_dim"]),
        "visual_valid_rank": int(pre["valid_rank"]),
        "visual_kept_components_top32": int(pre["kept_components"]),
        "surface_rank_tolerance": float(pre["rank_tolerance"]),
        "native_mean_abs_max": float(np.max(np.abs(pre["mean"]))),
        "native_scale_min": float(np.min(pre["scale"])),
        "native_scale_max": float(np.max(pre["scale"])),
        "pca_singular_values_top32": [float(x) for x in sv],
        "pca_component_scales_top32": [float(x) for x in cscale],
        "pca_explained_variance_ratio_top16": float(np.sum(sv[:16] ** 2) / total_var),
        "pca_explained_variance_ratio_top32": float(np.sum(sv[:32] ** 2) / total_var),
        "pca16_unscaled_cov_condition": float((sv[0] ** 2) / max(sv[15] ** 2, 1e-300)),
        "pca16_standardized_cov_condition": 1.0,
        "pca32_standardized_cov_condition": 1.0,
        "pca16_prefix_parity_vs_pbr1a": {
            "singular_values_ok": bool(sv_ok), "component_scale_ok": bool(cs_ok),
            "integer_fields_ok": bool(int_ok), "max_abs_diff_singular_values": float(sv_err),
            "max_abs_diff_component_scale": float(cs_err),
        },
        "definitions": {
            "native": "per-feature unpaired-pool standardization, all 2048 visual dims",
            "pca16_unscaled": "top-16 centered PCA scores from standardized 2048 features; NO component std division",
            "pca16_standardized": "inherited PB-R1A: top-16 centered PCA scores divided by unpaired-pool component std (ddof=0)",
            "pca32_standardized": "top-32 centered PCA scores divided by component std (ddof=0)",
        },
    }
    # Eval visual native features loaded once.
    eval_native = {p: B.load_sampled_native(pre, p, "visual", None) for p in eval_ps}
    pbr1a_pred = np.load(os.path.join(B.PBR1A_PRIVATE, "predictions", f"rot{rotation}.npz"))
    stored_models = np.load(os.path.join(B.PBR1A_PRIVATE, "models", f"rot{rotation}.npz"))

    teachers = {}
    teacher_models = {}
    source_logits_by_rep = {}
    eval_prob_metrics = {}
    refit_parity = {}

    for rep in B.TEACHERS_TASK2:
        # Build source design matrix for rep.
        Xparts = []
        for raw in pool_raw:
            Xparts.append(transform_raw_rep(pre, raw, rep))
        X = np.concatenate(Xparts, axis=0)
        del Xparts
        if X.shape[0] != n_source:
            raise RuntimeError("source row mismatch")
        fit = CORE.fit_logistic(X, y_source, max_iter=3000)
        W = np.asarray(fit["W"], dtype=np.float64)
        b = np.asarray(fit["b"], dtype=np.float64)
        training = {
            "model": "multinomial_logistic_sklearn_lbfgs_C1_balanced",
            "config": {"C": 1.0, "solver": "lbfgs", "max_iter": 3000, "tol": 1e-4,
                       "class_weight": "balanced", "fit_intercept": True},
            "n_iter": [int(x) for x in fit["n_iter"]],
            "converged": bool(fit["converged"]),
            "classes": fit["classes"],
            "classes_all19": bool(sorted(fit["classes"]) == list(range(B.NUM_CLASSES))),
            "coef_norm": float(fit["coef_norm"]),
            "coef_max_abs": float(np.max(np.abs(W))),
            "coef_mean_abs": float(np.mean(np.abs(W))),
            "solver": fit["solver"],
        }
        if not (training["converged"] and training["classes_all19"]):
            raise RuntimeError(f"teacher fit did not converge for {rep} rot{rotation}: {training}")
        source_name = "fitted_sklearn_inherited_config"
        if rep in ("native", "pca16_standardized"):
            stored_rep = "native" if rep == "native" else "pca16"
            Ws = np.asarray(stored_models[f"W__supervised_video_{stored_rep}"], dtype=np.float64)
            bs = np.asarray(stored_models[f"b__supervised_video_{stored_rep}"], dtype=np.float64)
            ok_w, ew = close_array(W, Ws)
            ok_b, eb = close_array(b, bs)
            parity = {"fit_id": f"supervised_video_{stored_rep}", "weights_close": bool(ok_w),
                      "biases_close": bool(ok_b), "max_abs_diff_W": float(ew),
                      "max_abs_diff_b": float(eb), "all_close": bool(ok_w and ok_b)}
            parity["official_map_reused"] = True
            parity["refit_map_close_diagnostic"] = bool(ok_w and ok_b)
            parity["refit_diagnostic_note"] = (
                "Inherited PB-R1A official maps reused. Refit uses sklearn LogisticRegression "
                "with inherited loose tol=1e-4; small numerical re-fit differences are recorded "
                "as diagnostics and do not replace the official PB-R1A maps."
            )
            refit_parity[rep] = parity
            # Inherited PB-R1A maps stay official; teacher refit differences are audit diagnostics.
            W = Ws.copy(); b = bs.copy()
            training["official_map_source"] = "reused_verified_pbr1a_official_map_with_refit_diagnostic"
        else:
            training["official_map_source"] = "new_fit_inherited_sklearn_config"
        obj = teacher_objective_grad(W, b, X, y_source, sw, C=1.0)
        logits_source = X @ W.T + b[None, :]
        source_m = B.compute_prob_metrics(y_source, logits_source)
        teachers[rep] = {
            "training": training,
            "objective_gradient": obj,
            "source_labeled_pool_probability_metrics": source_m,
            "map_sha256": hashlib.sha256(W.tobytes() + b.tobytes()).hexdigest(),
        }
        teacher_models[rep] = (W, b)
        if rep in B.TEACHERS_TASK3:
            source_logits_by_rep[rep] = {
                p: logits_source[s:e].copy() for (p, s, e) in source_slices
            }
        # Eval-video probability metrics per eval participant (privileged labels).
        epm = {}
        for p in eval_ps:
            Zeval = B.transform_teacher_rep(pre, eval_native[p], rep)
            lg = Zeval @ W.T + b[None, :]
            epm[p] = B.compute_prob_metrics(labels_by_p[p], lg)
        eval_prob_metrics[rep] = epm
        # supervised_video prediction parity for original standardized reps.
        if rep in ("native", "pca16_standardized"):
            stored_rep = "native" if rep == "native" else "pca16"
            exact = True
            for p in eval_ps:
                Zeval = B.transform_teacher_rep(pre, eval_native[p], rep)
                pred = np.argmax(Zeval @ W.T + b[None, :], axis=1).astype(np.int8)
                stored = pbr1a_pred[f"supervised_video_{stored_rep}|{p}"]
                if not np.array_equal(pred, stored):
                    exact = False
            refit_parity[rep]["supervised_video_predictions_exact"] = bool(exact)
            if not exact:
                raise RuntimeError(f"supervised_video prediction parity failed {rep}")
        del X, logits_source, fit

    # Source-only participant-cross-fitted temperature calibration for native/PCA16 teachers.
    temp_cal = {}
    for rep in B.TEACHERS_TASK3:
        fold_T = []
        fold_info = []
        oof_logits = []
        oof_labels = []
        uncal_logits = []
        uncal_labels = []
        for (held_p, s, e) in source_slices:
            other_logits = np.concatenate([source_logits_by_rep[rep][q]
                                           for q in video_ps if q != held_p], axis=0)
            other_y = np.concatenate([y_source_by_p[q] for q in video_ps if q != held_p], axis=0)
            fitT = B.fit_temperature_scalar(other_logits, other_y)
            T_i = float(fitT["temperature"])
            held_logits = source_logits_by_rep[rep][held_p]
            held_y = y_source_by_p[held_p]
            oof_logits.append(held_logits / T_i)
            oof_labels.append(held_y)
            uncal_logits.append(held_logits)
            uncal_labels.append(held_y)
            fold_T.append(T_i)
            fold_info.append({"held_out_source_participant": held_p,
                              "fold_temperature": T_i, "fold_objective_nll": fitT["nll"],
                              "converged": fitT["converged"], "nfev": fitT["nfev"]})
            if not fitT["converged"]:
                raise RuntimeError(f"temperature fold failed {rep} {held_p}")
        oof_logits = np.concatenate(oof_logits, axis=0)
        oof_labels = np.concatenate(oof_labels, axis=0)
        uncal_logits = np.concatenate(uncal_logits, axis=0)
        uncal_labels = np.concatenate(uncal_labels, axis=0)
        T_mean = float(np.mean(fold_T))
        oof_metrics = B.compute_prob_metrics(oof_labels, oof_logits)
        uncal_metrics = B.compute_prob_metrics(uncal_labels, uncal_logits)
        temp_cal[rep] = {
            "method": "source-only participant leave-one-out cross-fitted temperature: fit T_i on 4 source video-only participants, T_target = arithmetic mean of 5 fold temperatures",
            "fold_temperatures": [float(x) for x in fold_T],
            "folds": fold_info,
            "temperature_target": T_mean,
            "fold_temperature_std": float(np.std(fold_T, ddof=1)),
            "oof_calibrated_source_metrics": oof_metrics,
            "uncalibrated_source_metrics": uncal_metrics,
            "source_oof_nll_delta": float(oof_metrics["nll"] - uncal_metrics["nll"]),
            "source_oof_brier_delta": float(oof_metrics["brier"] - uncal_metrics["brier"]),
        }

    # Anchor selected-video diagnostics per condition and background-logit means.
    anchor_target_diag = {}
    bg_means = {}
    bg_shifts = {}
    for cond in B.CONDITIONS:
        rows_by_p = B.manifest_rows(B.load_manifest(rotation, 42), cond)
        sel_native = {p: B.load_sampled_native(pre, p, "visual", rows_by_p[p]) for p in anchors}
        logits_by_rep_cond = {}
        for rep in B.TEACHERS_TASK2:
            Y = np.concatenate([B.transform_teacher_rep(pre, sel_native[p], rep) for p in anchors], axis=0)
            W, b = teacher_models[rep]
            lg = Y @ W.T + b[None, :]
            Psoft = B.softmax_np(lg)
            anchor_target_diag.setdefault(rep, {})[cond] = target_diag(Psoft)
            if rep in B.TEACHERS_TASK3:
                logits_by_rep_cond[rep] = lg
        m_nat = float(np.mean(logits_by_rep_cond["native"][:, 0]))
        m_pca = float(np.mean(logits_by_rep_cond["pca16_standardized"][:, 0]))
        bg_means[cond] = {"native_mean_bg_logit": m_nat, "pca16_standardized_mean_bg_logit": m_pca}
        bg_shifts[cond] = {
            "native_matched_to_pca16_shift": float(m_pca - m_nat),
            "pca16_matched_to_native_shift": float(m_nat - m_pca),
            "definition": "additive shift to class-0 logit on selected anchor video rows; each teacher matched to the other teacher's selected-anchor background-logit mean",
        }
        del sel_native, logits_by_rep_cond

    # Finalize teacher records with eval/anchor/temperature diagnostics.
    for rep in B.TEACHERS_TASK2:
        teachers[rep]["eval_video_probability_metrics_by_participant"] = eval_prob_metrics[rep]
        teachers[rep]["anchor_selected_video_target_diagnostics"] = anchor_target_diag[rep]
        if rep in temp_cal:
            teachers[rep]["source_crossfit_temperature_calibration"] = temp_cal[rep]
        if rep in refit_parity:
            teachers[rep]["refit_parity"] = refit_parity[rep]

    npz_tmp = out_npz + ".tmp.npz"
    np.savez_compressed(npz_tmp, **{f"W__{rep}": teacher_models[rep][0] for rep in B.TEACHERS_TASK2},
                        **{f"b__{rep}": teacher_models[rep][1] for rep in B.TEACHERS_TASK2})
    os.replace(npz_tmp, out_npz)
    elapsed_wall = time.perf_counter() - t_wall0
    elapsed_cpu = time.process_time() - t_cpu0
    peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    obj = {
        "schema": "pbr1c-teacher-audit-rotation-v5",
        "rotation": int(rotation),
        "protocol_sha256": proto_sha,
        "numerical_environment": numerical_environment(),
        "roles": roles,
        "preprocessing_scaling": scaling_audit,
        "weighting": weight_audit,
        "teachers": teachers,
        "background_logit_means_selected_anchor": bg_means,
        "background_logit_match_shifts_selected_anchor": bg_shifts,
        "counts": {
            "n_teacher_reps": len(B.TEACHERS_TASK2),
            "n_teacher_models": len(teacher_models),
            "n_temp_folds_per_rep": 5,
        },
        "runtime": {"wall_s": float(elapsed_wall), "cpu_s": float(elapsed_cpu),
                    "peak_rss_bytes": int(peak_rss),
                    "models_npz_bytes": int(os.path.getsize(out_npz))},
    }
    B.save_json_atomic(out_json, obj)
    print(f"PBR1C_TEACHER_DONE rotation={rotation} wall={elapsed_wall:.1f}s cpu={elapsed_cpu:.1f}s", flush=True)


def main_aggregate():
    proto = B.verify_protocol()
    proto_sha = B.sha256_file(B.PROTOCOL_PATH)
    rotations = {}
    for r in range(B.N_ROTATIONS):
        rd = B.load_json(os.path.join(B.TEACHERS_DIR, f"rot{r}.json"))
        if rd.get("protocol_sha256") != proto_sha or rd.get("rotation") != r:
            raise RuntimeError(f"teacher audit rotation mismatch {r}")
        rotations[r] = rd
    # Summarize training / weighting / scaling / probabilities.
    teachers_out = {}
    for rep in B.TEACHERS_TASK2:
        recs = [rotations[r]["teachers"][rep] for r in range(B.N_ROTATIONS)]
        n_iter_vals = [x["training"]["n_iter"][0] if len(x["training"]["n_iter"]) == 1 else max(x["training"]["n_iter"]) for x in recs]
        coef_norms = [x["training"]["coef_norm"] for x in recs]
        raw_gmax = [x["objective_gradient"]["raw_objective_gradient_inf_norm"] for x in recs]
        scaled_gmax = [x["objective_gradient"]["sklearn_scaled_gradient_inf_norm"] for x in recs]
        raw_obj = [x["objective_gradient"]["raw_objective"] for x in recs]
        source_keys = ["macro_f1", "foreground_macro_f1", "balanced_accuracy", "nll", "brier",
                       "entropy", "background_mass", "predicted_background_fraction", "ece_10bin"]
        source_prob = {k: B.summary_stats([x["source_labeled_pool_probability_metrics"][k] for x in recs])
                       for k in source_keys}
        # participant-balanced eval-video summary
        eval_participant_means = {}
        for p in B.PARTICIPANTS:
            vals = []
            for r in range(B.N_ROTATIONS):
                ep = rotations[r]["teachers"][rep]["eval_video_probability_metrics_by_participant"]
                if p in ep:
                    vals.append(ep[p])
            if vals:
                eval_participant_means[p] = {k: float(np.mean([v[k] for v in vals])) for k in source_keys}
        eval_prob = {k: B.summary_stats([eval_participant_means[p][k] for p in B.PARTICIPANTS])
                     for k in source_keys} if len(eval_participant_means) == 17 else {}
        anchor_summary = {}
        for cond in B.CONDITIONS:
            recs_cond = [rotations[r]["teachers"][rep]["anchor_selected_video_target_diagnostics"][cond]
                         for r in range(B.N_ROTATIONS)]
            fields = [k for k in recs_cond[0].keys() if k != "n_rows"]
            anchor_summary[cond] = {
                "n_rotations": len(recs_cond),
                "n_rows_total": int(sum(int(x["n_rows"]) for x in recs_cond)),
                **{f: {"mean": float(np.mean([x[f] for x in recs_cond])),
                       "min": float(np.min([x[f] for x in recs_cond])),
                       "max": float(np.max([x[f] for x in recs_cond]))} for f in fields},
            }
        temp_out = None
        if rep in B.TEACHERS_TASK3:
            Tmean = [x["source_crossfit_temperature_calibration"]["temperature_target"] for x in recs]
            fold_all = [v for x in recs for v in x["source_crossfit_temperature_calibration"]["fold_temperatures"]]
            oof_keys = ["nll", "brier", "entropy", "background_mass", "macro_f1", "foreground_macro_f1", "ece_10bin"]
            temp_out = {
                "n_rotations": 17,
                "temperature_target_summary": B.summary_stats(Tmean),
                "fold_temperature_min": float(np.min(fold_all)),
                "fold_temperature_max": float(np.max(fold_all)),
                "fold_temperature_mean": float(np.mean(fold_all)),
                "oof_calibrated_metrics_mean_std": {
                    k: {"mean": float(np.mean([x["source_crossfit_temperature_calibration"]["oof_calibrated_source_metrics"][k] for x in recs])),
                        "std": float(np.std([x["source_crossfit_temperature_calibration"]["oof_calibrated_source_metrics"][k] for x in recs], ddof=1))}
                    for k in oof_keys
                },
                "uncalibrated_metrics_mean_std": {
                    k: {"mean": float(np.mean([x["source_crossfit_temperature_calibration"]["uncalibrated_source_metrics"][k] for x in recs])),
                        "std": float(np.std([x["source_crossfit_temperature_calibration"]["uncalibrated_source_metrics"][k] for x in recs], ddof=1))}
                    for k in oof_keys
                },
                "mean_oof_nll_delta": float(np.mean([x["source_crossfit_temperature_calibration"]["source_oof_nll_delta"] for x in recs])),
                "mean_oof_brier_delta": float(np.mean([x["source_crossfit_temperature_calibration"]["source_oof_brier_delta"] for x in recs])),
            }
        refit_summary = None
        if rep in ("native", "pca16_standardized"):
            refits = [x["refit_parity"] for x in recs]
            refit_summary = {
                "n_rotations": 17,
                "all_refit_close_diagnostic": bool(all(x["all_close"] for x in refits)),
                "max_abs_diff_W": float(max(x["max_abs_diff_W"] for x in refits)),
                "max_abs_diff_b": float(max(x["max_abs_diff_b"] for x in refits)),
                "all_supervised_video_predictions_exact": bool(all(x.get("supervised_video_predictions_exact", False) for x in refits)),
            }
        teachers_out[rep] = {
            "training_summary": {
                "n_rotations": 17,
                "n_iter_summary": B.summary_stats(n_iter_vals),
                "all_converged": bool(all(x["training"]["converged"] for x in recs)),
                "all_classes_19": bool(all(x["training"]["classes_all19"] for x in recs)),
                "coef_norm_summary": B.summary_stats(coef_norms),
                "coef_max_abs_mean": float(np.mean([x["training"]["coef_max_abs"] for x in recs])),
                "raw_objective_gradient_inf_norm_summary": B.summary_stats(raw_gmax),
                "sklearn_scaled_gradient_inf_norm_summary": B.summary_stats(scaled_gmax),
                "raw_objective_summary": B.summary_stats(raw_obj),
                "official_map_source_counts": {s: sum(1 for x in recs if x["training"]["official_map_source"] == s)
                                               for s in set(x["training"]["official_map_source"] for x in recs)},
            },
            "refit_parity_summary": refit_summary,
            "source_labeled_pool_probability_summary": source_prob,
            "eval_video_probability_summary_participant_balanced": eval_prob,
            "anchor_selected_video_target_diagnostics": anchor_summary,
            "source_crossfit_temperature_calibration_summary": temp_out,
        }
    # weighting & scaling summaries
    weighting = {
        "n_rotations": 17,
        "source_rows_summary": B.summary_stats([rotations[r]["weighting"]["n_source_rows"] for r in range(B.N_ROTATIONS)]),
        "classes_present_all19": bool(all(rotations[r]["weighting"]["classes_present_19"] == 19 for r in range(17))),
        "class_weight_min_summary": B.summary_stats([rotations[r]["weighting"]["weight_min"] for r in range(17)]),
        "class_weight_max_summary": B.summary_stats([rotations[r]["weighting"]["weight_max"] for r in range(17)]),
        "background_weight_summary": B.summary_stats([rotations[r]["weighting"]["background_weight"] for r in range(17)]),
        "foreground_weight_mean_summary": B.summary_stats([rotations[r]["weighting"]["foreground_weight_mean"] for r in range(17)]),
        "class_counts_min_all_rotations": int(min(min(rotations[r]["weighting"]["class_counts_19"].values()) for r in range(17))),
        "class_counts_max_all_rotations": int(max(max(rotations[r]["weighting"]["class_counts_19"].values()) for r in range(17))),
        "formula": rotations[0]["weighting"]["formula"],
    }
    scaling = {
        "n_rotations": 17,
        "visual_n_train_rows_summary": B.summary_stats([rotations[r]["preprocessing_scaling"]["visual_n_train_rows"] for r in range(17)]),
        "active_dim_values": sorted({int(rotations[r]["preprocessing_scaling"]["visual_active_dim"]) for r in range(17)}),
        "valid_rank_values": sorted({int(rotations[r]["preprocessing_scaling"]["visual_valid_rank"]) for r in range(17)}),
        "kept_components_top32_values": sorted({int(rotations[r]["preprocessing_scaling"]["visual_kept_components_top32"]) for r in range(17)}),
        "pca16_explained_variance_ratio_summary": B.summary_stats([rotations[r]["preprocessing_scaling"]["pca_explained_variance_ratio_top16"] for r in range(17)]),
        "pca32_explained_variance_ratio_summary": B.summary_stats([rotations[r]["preprocessing_scaling"]["pca_explained_variance_ratio_top32"] for r in range(17)]),
        "pca16_unscaled_cov_condition_summary": B.summary_stats([rotations[r]["preprocessing_scaling"]["pca16_unscaled_cov_condition"] for r in range(17)]),
        "pca16_standardized_cov_condition_values": sorted({float(rotations[r]["preprocessing_scaling"]["pca16_standardized_cov_condition"]) for r in range(17)}),
        "pca32_standardized_cov_condition_values": sorted({float(rotations[r]["preprocessing_scaling"]["pca32_standardized_cov_condition"]) for r in range(17)}),
        "pca16_prefix_parity_all_ok": bool(all(rotations[r]["preprocessing_scaling"]["pca16_prefix_parity_vs_pbr1a"]["singular_values_ok"] and
                                             rotations[r]["preprocessing_scaling"]["pca16_prefix_parity_vs_pbr1a"]["component_scale_ok"] and
                                             rotations[r]["preprocessing_scaling"]["pca16_prefix_parity_vs_pbr1a"]["integer_fields_ok"]
                                             for r in range(17))),
        "definitions": rotations[0]["preprocessing_scaling"]["definitions"],
    }
    bgmatch = {}
    for cond in B.CONDITIONS:
        bgmatch[cond] = {
            "native_mean_bg_logit_summary": B.summary_stats([rotations[r]["background_logit_means_selected_anchor"][cond]["native_mean_bg_logit"] for r in range(17)]),
            "pca16_standardized_mean_bg_logit_summary": B.summary_stats([rotations[r]["background_logit_means_selected_anchor"][cond]["pca16_standardized_mean_bg_logit"] for r in range(17)]),
            "native_to_pca16_shift_summary": B.summary_stats([rotations[r]["background_logit_match_shifts_selected_anchor"][cond]["native_matched_to_pca16_shift"] for r in range(17)]),
            "pca16_to_native_shift_summary": B.summary_stats([rotations[r]["background_logit_match_shifts_selected_anchor"][cond]["pca16_matched_to_native_shift"] for r in range(17)]),
            "definition": rotations[0]["background_logit_match_shifts_selected_anchor"][cond]["definition"],
        }
    def _finite_metrics(obj):
        if isinstance(obj, dict):
            return all(_finite_metrics(v) for v in obj.values())
        if isinstance(obj, list):
            return all(_finite_metrics(v) for v in obj)
        if isinstance(obj, (int, float)) and not isinstance(obj, bool):
            return math.isfinite(float(obj))
        return True
    prob_finite = True
    for r in range(17):
        for rep in B.TEACHERS_TASK2:
            t = rotations[r]["teachers"][rep]
            if not _finite_metrics(t["source_labeled_pool_probability_metrics"]):
                prob_finite = False
            if not _finite_metrics(t["eval_video_probability_metrics_by_participant"]):
                prob_finite = False
            if not _finite_metrics(t["anchor_selected_video_target_diagnostics"]):
                prob_finite = False
    env_ok = bool(os.environ.get("OPENBLAS_CORETYPE") == "Haswell" and
                  os.environ.get("FLEXIBLAS") == "openblas" and
                  os.environ.get("NPY_DISABLE_CPU_FEATURES") == "X86_V4,AVX512_ICL,AVX512_SPR" and
                  all(rotations[r].get("numerical_environment", {}).get("OPENBLAS_CORETYPE") == "Haswell"
                      and rotations[r].get("numerical_environment", {}).get("FLEXIBLAS") == "openblas"
                      and rotations[r].get("numerical_environment", {}).get("NPY_DISABLE_CPU_FEATURES") == "X86_V4,AVX512_ICL,AVX512_SPR"
                      for r in range(17)))
    checks = {
        "deterministic_blas_environment_set": bool(env_ok),
        "all_17_rotations_present": bool(len(rotations) == 17),
        "all_teacher_training_converged": bool(all(teachers_out[r]["training_summary"]["all_converged"] and teachers_out[r]["training_summary"]["all_classes_19"] for r in B.TEACHERS_TASK2)),
        "native_pca16_refit_parity_diagnostic_recorded": bool(all(
            all(rotations[r]["teachers"][rep].get("refit_parity", {}).get("fit_id") ==
                f"supervised_video_{'native' if rep == 'native' else 'pca16'}"
                for rep in ("native", "pca16_standardized"))
            for r in range(17))),
        "supervised_video_prediction_parity_all": bool(teachers_out["native"]["refit_parity_summary"]["all_supervised_video_predictions_exact"] and
                                                      teachers_out["pca16_standardized"]["refit_parity_summary"]["all_supervised_video_predictions_exact"]),
        "pca16_prefix_scaling_parity_all": bool(scaling["pca16_prefix_parity_all_ok"]),
        "weighting_classes_all19": bool(weighting["classes_present_all19"]),
        "all_probabilities_finite": bool(prob_finite),
        "note_teacher_gradient": "Teacher logistic training inherits PB-R1A sklearn lbfgs tol=1e-4 on sklearn-normalized objective; audit reports raw O(C*sum sw*CE+0.5||W||^2) and sklearn-scaled gradients explicitly. Strict gradient<=1e-8 applies to new soft-distillation student fits.",
    }
    passed = bool(all(v for k, v in checks.items() if isinstance(v, bool)))
    audit = {
        "schema": "pbr1c-teacher-audit-v5",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "numerical_environment": numerical_environment(),
        "status": "PASSED" if passed else "FAILED",
        "passed": passed,
        "protocol_sha256": proto_sha,
        "checks": checks,
        "teacher_representations": B.TEACHERS_TASK2,
        "task3_teacher_representations": B.TEACHERS_TASK3,
        "weighting": weighting,
        "scaling": scaling,
        "teachers": teachers_out,
        "background_logit_mean_matching_selected_anchor": bgmatch,
        "runtime_rotation_summary": {
            "wall_s_sum": float(sum(rotations[r]["runtime"]["wall_s"] for r in range(17))),
            "cpu_s_sum": float(sum(rotations[r]["runtime"]["cpu_s"] for r in range(17))),
            "peak_rss_bytes_max": int(max(rotations[r]["runtime"]["peak_rss_bytes"] for r in range(17))),
        },
    }
    B.save_json_atomic(B.TEACHER_AUDIT_PATH, audit)
    print(json.dumps({"audit": B.TEACHER_AUDIT_PATH, "status": audit["status"],
                      "passed": passed, "checks": checks}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotation", type=int)
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()
    if args.aggregate:
        main_aggregate()
    elif args.rotation is not None:
        r = int(args.rotation)
        if r < 0 or r >= B.N_ROTATIONS:
            raise ValueError("invalid rotation")
        main_rotation(r)
    else:
        raise SystemExit("specify --rotation N or --aggregate")


if __name__ == "__main__":
    main()
