#!/usr/bin/env python3
"""PB-R1C v5 per-rotation scoring worker (deterministic Haswell OpenBLAS + NumPy AVX2/X86_V3 feature limit; fixed 85-manifest master precheck): teacher representation grid + teacher
probability variants, with inherited converged soft-distillation solver.

Task 2 new fits: PCA16-unscaled and PCA32-standardized teachers x native/PCA16
students at uniform 3/10/30 + all pairs, paired + 5-seed matched shuffled
controls. Native/PCA16-standardized original cells/controls are reused from
verified PB-R1B-R artifacts after parity checks.
Task 3 new fits: native/PCA16-standardized teachers x native/PCA16 students,
hard pseudo-labels, source-only participant-cross-fitted temperature
calibration, and bidirectional selected-anchor background-logit mean matching.
No target-label tuning. All new fits use unchanged objective/solver v2 and
strict gradient convergence.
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
import pbr1a_preprocess as PR  # noqa: E402
import pbr1a_core as CORE  # noqa: E402
import pbr1br_solver_v2 as S  # noqa: E402


def numerical_environment():
    return {
        "OPENBLAS_CORETYPE": os.environ.get("OPENBLAS_CORETYPE"),
        "FLEXIBLAS": os.environ.get("FLEXIBLAS"),
        "NPY_DISABLE_CPU_FEATURES": os.environ.get("NPY_DISABLE_CPU_FEATURES"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
    }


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


def metrics_close_subset(stored, recomputed, atol=B.TOL_ATOL, rtol=B.TOL_RTOL):
    maxd = 0.0; ok = True
    keys = ["macro_f1", "balanced_accuracy", "foreground_macro_f1", "accuracy",
            "per_class", "n_samples"]
    for k in keys:
        if k not in stored:
            continue
        a = stored[k]; b = recomputed[k]
        if isinstance(a, dict):
            if set(a.keys()) != set(b.keys()):
                return False, float("inf")
            for c in a:
                if isinstance(a[c], dict):
                    for sub in a[c]:
                        if sub not in b[c]:
                            return False, float("inf")
                        if isinstance(a[c][sub], int) and not isinstance(a[c][sub], bool):
                            if int(a[c][sub]) != int(b[c][sub]):
                                ok = False
                        else:
                            d = abs(float(a[c][sub]) - float(b[c][sub]))
                            maxd = max(maxd, d)
                            if d > atol + rtol * abs(float(b[c][sub])):
                                ok = False
        elif isinstance(a, int) and not isinstance(a, bool):
            if int(a) != int(b):
                ok = False
        else:
            d = abs(float(a) - float(b))
            maxd = max(maxd, d)
            if d > atol + rtol * abs(float(b)):
                ok = False
    return ok, maxd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotation", type=int, required=True)
    args = ap.parse_args()
    rotation = int(args.rotation)
    if rotation < 0 or rotation >= B.N_ROTATIONS:
        raise ValueError("invalid rotation")
    t_wall0 = time.perf_counter(); t_cpu0 = time.process_time()
    proto = B.verify_protocol()
    proto_sha = B.sha256_file(B.PROTOCOL_PATH)
    if (os.environ.get("OPENBLAS_CORETYPE") != "Haswell" or
            os.environ.get("FLEXIBLAS") != "openblas" or
            os.environ.get("NPY_DISABLE_CPU_FEATURES") != "X86_V4,AVX512_ICL,AVX512_SPR"):
        raise RuntimeError("deterministic BLAS/NumPy-CPU environment not set")
    os.makedirs(os.path.join(B.PRIVATE_ROOT, "rotations"), exist_ok=True)
    os.makedirs(os.path.join(B.PRIVATE_ROOT, "predictions"), exist_ok=True)
    os.makedirs(os.path.join(B.PRIVATE_ROOT, "models"), exist_ok=True)
    out_json = os.path.join(B.PRIVATE_ROOT, "rotations", f"rot{rotation}.json")
    out_npz = os.path.join(B.PRIVATE_ROOT, "predictions", f"rot{rotation}.npz")
    out_models = os.path.join(B.PRIVATE_ROOT, "models", f"rot{rotation}.npz")
    if os.path.isfile(out_json) and os.path.isfile(out_npz) and os.path.isfile(out_models):
        old = B.load_json(out_json)
        if old.get("protocol_sha256") == proto_sha and old.get("rotation") == rotation:
            print(f"PBR1C_ROT_SKIP rotation={rotation}", flush=True)
            return
    solver_check = S.self_check_objective_gradient()
    if not solver_check.get("passed"):
        raise RuntimeError("solver v2 self-check failed")

    roles = A.rotation_roles(rotation)
    anchors = roles["paired_anchor"]; eval_ps = roles["eval"]
    manifests = {}
    manifest_shas = {}
    for seed in B.SEEDS:
        m = B.load_manifest(rotation, seed)
        A.validate_manifest(m)
        if int(m["rotation"]) != rotation or int(m["seed"]) != seed:
            raise RuntimeError("manifest identity mismatch")
        manifests[seed] = m
        manifest_shas[f"rot{rotation}_seed{seed}"] = m["manifest_sha256"]
    all_shas = {}
    for rr in range(B.N_ROTATIONS):
        for seed in B.SEEDS:
            all_shas[f"rot{rr}_seed{seed}"] = manifest_shas[f"rot{rotation}_seed{seed}"] if rr == rotation else \
                B.load_json(os.path.join(B.PBR1A_PRIVATE, "manifests", f"rot{rr}_seed{seed}.json"))["manifest_sha256"]
    manifest_master = A.manifest_master_sha(all_shas)
    if manifest_master != proto["prerequisites"]["pbr1a_manifest_master_sha256"]:
        raise RuntimeError("manifest master hash mismatch")
    annotations = A.load_annotations()
    labels_by_p = {p: A.midpoint_labels(p, annotations) for p in B.PARTICIPANTS}
    labels_eval = {p: labels_by_p[p] for p in eval_ps}

    # Teacher audit artifacts and maps.
    ta_path = os.path.join(B.TEACHERS_DIR, f"rot{rotation}.json")
    tm_path = os.path.join(B.TEACHERS_DIR, f"rot{rotation}.npz")
    ta = B.load_json(ta_path)
    if ta.get("protocol_sha256") != proto_sha or ta.get("rotation") != rotation:
        raise RuntimeError("teacher audit metadata mismatch")
    tm = np.load(tm_path)
    teacher_maps = {}
    teacher_hashes = {}
    for rep in B.TEACHERS_TASK2:
        Wt = np.asarray(tm[f"W__{rep}"], dtype=np.float64).copy()
        bt = np.asarray(tm[f"b__{rep}"], dtype=np.float64).copy()
        h = hashlib.sha256(Wt.tobytes() + bt.tobytes()).hexdigest()
        if h != ta["teachers"][rep]["map_sha256"]:
            raise RuntimeError(f"teacher map hash mismatch {rep}")
        teacher_maps[rep] = (Wt, bt)
        teacher_hashes[rep] = h
    tm.close()
    temp_target = {rep: float(ta["teachers"][rep]["source_crossfit_temperature_calibration"]["temperature_target"])
                   for rep in B.TEACHERS_TASK3}

    # Preprocessing fitted only on unpaired modality pools.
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
    r1a_rot = B.load_json(os.path.join(B.PBR1A_PRIVATE, "rotations", f"rot{rotation}.json"))
    pre_parity = {}
    for mod, pre, maxd in (("inertial", pre_imu, 16), ("visual", pre_vid, 16)):
        st = r1a_rot["preprocessing"][mod]
        sv_ok = np.allclose(pre["singular_values"][:maxd], st["singular_values"],
                            atol=B.TOL_ATOL, rtol=B.TOL_RTOL)
        cs_ok = np.allclose(pre["component_scale"][:maxd], st["component_scale"],
                            atol=B.TOL_ATOL, rtol=B.TOL_RTOL)
        int_ok = (int(pre["n_train_rows"]) == int(st["n_train_rows"]) and
                  int(pre["active_dim"]) == int(st["active_dim"]) and
                  int(pre["valid_rank"]) == int(st["valid_rank"]))
        pre_parity[mod] = {"singular_values_ok": bool(sv_ok), "component_scale_ok": bool(cs_ok),
                           "integer_ok": bool(int_ok)}
        if not (sv_ok and cs_ok and int_ok):
            raise RuntimeError(f"preprocessing parity failure {mod}")

    # Eval features: IMU student, video teacher.
    eval_imu = {"native": {}, "pca16": {}}
    eval_vid_native = {}
    for p in eval_ps:
        zi = B.load_sampled_native(pre_imu, p, "inertial", None)
        eval_imu["native"][p] = zi
        eval_imu["pca16"][p] = B.transform_student_pca16(pre_imu, zi)
        eval_vid_native[p] = B.load_sampled_native(pre_vid, p, "visual", None)
    eval_vid_rep = {
        p: {rep: B.transform_teacher_rep(pre_vid, eval_vid_native[p], rep)
            for rep in B.TEACHERS_TASK2}
        for p in eval_ps
    }
    eval_teacher_logits = {
        p: {rep: eval_vid_rep[p][rep] @ teacher_maps[rep][0].T + teacher_maps[rep][1][None, :]
            for rep in B.TEACHERS_TASK2}
        for p in eval_ps
    }
    del eval_vid_native, eval_vid_rep

    # Reused PB-R1B-R original native/PCA16-standardized cells with parity.
    p1br_rot = B.load_json(os.path.join(B.PBR1BR_PRIVATE, "rotations", f"rot{rotation}.json"))
    p1br_models = np.load(os.path.join(B.PBR1BR_PRIVATE, "models", f"rot{rotation}.npz"))
    p1br_preds = np.load(os.path.join(B.PBR1BR_PRIVATE, "predictions", f"rot{rotation}.npz"))
    reused_cells = []
    reused_fits = 0
    pred_checked = 0
    max_core_err = 0.0
    pred_exact_ok = True; metric_ok = True
    reused_fit_cache = {}
    for c in p1br_rot["new_cells"]:
        fid = c["fit_id"]
        trep = B.TEACHER_REP_ALIASES.get(c["teacher_representation"], c["teacher_representation"])
        srep = c["student_representation"]
        if fid not in reused_fit_cache:
            Wm = np.asarray(p1br_models[f"W__{fid}"], dtype=np.float64)
            bm = np.asarray(p1br_models[f"b__{fid}"], dtype=np.float64)
            mets = {}
            for p in eval_ps:
                lg = eval_imu[srep][p] @ Wm.T + bm[None, :]
                pred = np.argmax(lg, axis=1).astype(np.int8)
                stored = p1br_preds[f"{fid}|{p}"]
                pred_checked += 1
                if not np.array_equal(pred, stored):
                    pred_exact_ok = False
                mets[p] = B.compute_prob_metrics(labels_eval[p], lg)
                ok, err = metrics_close_subset(c["metrics_by_participant"][p], mets[p])
                max_core_err = max(max_core_err, err)
                if not ok:
                    metric_ok = False
            reused_fit_cache[fid] = mets
            reused_fits += 1
        nc = {
            "method": c["method"],
            "teacher_representation": trep,
            "teacher_variant": "original",
            "student_representation": srep,
            "representation": srep,
            "budget": c["budget"],
            "strategy": c["strategy"],
            "condition_key": c.get("condition_key", "all_pair" if c["budget"] == "all" else f"{c['budget']}_{c['strategy']}"),
            "seeds": [int(s) for s in c["seeds"]],
            "selection_key": c.get("selection_key"),
            "fit_id": fid,
            "temperature": 1.0,
            "metrics_by_participant": reused_fit_cache[fid],
            "new": False,
            "source": "pbr1br_reused",
            "reused_fit_id": fid,
        }
        reused_cells.append(nc)
    p1br_models.close(); p1br_preds.close()
    if len(reused_cells) != 96 or reused_fits != 96 or not (pred_exact_ok and metric_ok):
        raise RuntimeError(f"PB-R1B-R reused parity failed: cells={len(reused_cells)} fits={reused_fits} pred={pred_exact_ok} metric={metric_ok}")
    reused_parity = {
        "n_reused_cells_checked": len(reused_cells),
        "n_reused_fits_checked": reused_fits,
        "n_predictions_checked": pred_checked,
        "predictions_all_exact": bool(pred_exact_ok),
        "core_metrics_all_close": bool(metric_ok),
        "max_core_metric_diff": float(max_core_err),
    }

    new_cells = []
    fit_metadata = {}
    pred_store = {}
    model_maps = {}
    teacher_target_diag = {}
    teacher_eval_metrics = {}
    bg_means = {}
    bg_shifts = {}

    def register_map(fid, W, b):
        W = np.asarray(W, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
        model_maps[fid] = {"W": W, "b": b}

    def run_fit(fid, X, Psoft, srep, trep, variant, method, info):
        fit = S.fit_soft_distillation_converged(X, Psoft, C=B.SOFT_C)
        Wf = fit["W"]; bf = fit["b"]
        register_map(fid, Wf.T, bf)
        logits_eval = {}
        for p in eval_ps:
            lg = eval_imu[srep][p] @ Wf + bf[None, :]
            logits_eval[p] = lg
            pred_store[f"{fid}|{p}"] = np.argmax(lg, axis=1).astype(np.int8)
        mets = {p: B.compute_prob_metrics(labels_eval[p], logits_eval[p]) for p in eval_ps}
        meta = {
            "method": method, "teacher_representation": trep, "teacher_variant": variant,
            "student_representation": srep, "representation": srep,
            "budget": info["budget"], "strategy": info["strategy"],
            "condition_key": info["condition_key"], "temperature": 1.0,
            "C": float(B.SOFT_C), "solver": fit["solver"], "converged": bool(fit["converged"]),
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
            "linear_input": "imu", "model_weight_shape": [19, int(X.shape[1])],
        }
        if info.get("shuffle_seed") is not None:
            meta["shuffle_seed"] = int(info["shuffle_seed"])
            meta["RNG_key"] = [B.SHUFFLE_RNG_BASE, int(info["shuffle_seed"]), int(rotation)]
        fit_metadata[fid] = meta
        cell = {
            "method": method, "teacher_representation": trep, "teacher_variant": variant,
            "student_representation": srep, "representation": srep,
            "budget": info["budget"], "strategy": info["strategy"],
            "condition_key": info["condition_key"], "seeds": [int(x) for x in info["seeds"]],
            "selection_key": info["selection_key"], "fit_id": fid,
            "temperature": 1.0, "metrics_by_participant": mets, "new": True,
            "source": "pbr1c_new",
        }
        new_cells.append(cell)
        return mets

    def best_variant_metrics(base_logits, rep, cond, delta_shift):
        # base_logits: dict p -> logits for rep on eval video
        out = {}
        p_hard = {}
        p_cal = {}
        p_bg = {}
        for p in eval_ps:
            lg = base_logits[p]
            Qhard = np.zeros_like(lg)
            Qhard[np.arange(lg.shape[0]), np.argmax(lg, axis=1)] = 1.0
            p_hard[p] = B.probability_metrics_from_probs(labels_eval[p], Qhard)
            p_cal[p] = B.compute_prob_metrics(labels_eval[p], lg / temp_target[rep])
            lg2 = lg.copy()
            lg2[:, 0] += delta_shift
            p_bg[p] = B.compute_prob_metrics(labels_eval[p], lg2)
        return p_hard, p_cal, p_bg

    for cond in B.CONDITIONS:
        rows_by_p = B.manifest_rows(manifests[B.SEEDS[0]], cond)
        budget = B.CONDITION_BUDGET[cond]
        strategy = B.CONDITION_STRATEGY[cond]
        info_base = {"budget": budget, "strategy": strategy, "condition_key": cond,
                     "selection_key": cond if cond != "all_pair" else "all_pair"}
        imu_nat = {p: B.load_sampled_native(pre_imu, p, "inertial", rows_by_p[p]) for p in anchors}
        vid_nat = {p: B.load_sampled_native(pre_vid, p, "visual", rows_by_p[p]) for p in anchors}
        X_by_student = {
            "native": np.concatenate([imu_nat[p] for p in anchors], axis=0),
            "pca16": np.concatenate([B.transform_student_pca16(pre_imu, imu_nat[p]) for p in anchors], axis=0),
        }
        Y_by_rep = {
            rep: np.concatenate([B.transform_teacher_rep(pre_vid, vid_nat[p], rep) for p in anchors], axis=0)
            for rep in B.TEACHERS_TASK2
        }
        n_rows = int(X_by_student["native"].shape[0])
        logits_sel = {}
        P_orig = {}
        for rep in B.TEACHERS_TASK2:
            Wt, bt = teacher_maps[rep]
            lg = Y_by_rep[rep] @ Wt.T + bt[None, :]
            logits_sel[rep] = lg
            P_orig[rep] = B.softmax_np(lg)
            teacher_target_diag[f"{cond}|{rep}|original"] = target_diag(P_orig[rep])
            # original teacher eval-video metrics (all four teacher reps)
            teacher_eval_metrics.setdefault(cond, {}).setdefault(rep, {})["original"] = {
                p: B.compute_prob_metrics(labels_eval[p], eval_teacher_logits[p][rep]) for p in eval_ps
            }
        # Task 2 new teacher representations: paired + matched shuffled controls.
        for trep in ("pca16_unscaled", "pca32_standardized"):
            Psoft = P_orig[trep]
            for srep in B.STUDENT_REPS:
                X = X_by_student[srep]
                fid = f"sd2_{cond}_{trep}_t_{srep}_s"
                info = dict(info_base); info["seeds"] = B.SEEDS
                run_fit(fid, X, Psoft, srep, trep, "original", "soft_distill_converged", info)
                for seed in B.SEEDS:
                    perm = A.rng_for([B.SHUFFLE_RNG_BASE, int(seed), int(rotation)]).permutation(n_rows)
                    sfid = f"sds2_{cond}_{trep}_t_{srep}_s_s{int(seed)}"
                    sinfo = dict(info_base); sinfo["seeds"] = [int(seed)]
                    sinfo["shuffle_seed"] = int(seed)
                    run_fit(sfid, X, Psoft[perm], srep, trep, "original",
                            "soft_distill_converged_shuffled", sinfo)
        # Task 3 variants for native/PCA16-standardized teachers.
        m_nat = float(np.mean(logits_sel["native"][:, 0]))
        m_pca = float(np.mean(logits_sel["pca16_standardized"][:, 0]))
        bg_means[cond] = {"native_mean_bg_logit": m_nat,
                          "pca16_standardized_mean_bg_logit": m_pca}
        shifts = {"native": m_pca - m_nat, "pca16_standardized": m_nat - m_pca}
        bg_shifts[cond] = {
            "native_matched_to_pca16_shift": float(shifts["native"]),
            "pca16_matched_to_native_shift": float(shifts["pca16_standardized"]),
        }
        for trep in B.TEACHERS_TASK3:
            lg = logits_sel[trep]
            P0 = P_orig[trep]
            # hard pseudo-labels
            Qhard = np.zeros_like(P0)
            Qhard[np.arange(n_rows), np.argmax(lg, axis=1)] = 1.0
            # source-only participant-cross-fitted temperature calibration
            Pcal = B.softmax_np(lg / temp_target[trep])
            # bidirectional selected-anchor background-logit mean matching
            lg_bg = lg.copy()
            lg_bg[:, 0] += shifts[trep]
            Pbg = B.softmax_np(lg_bg)
            variants = {"hard_pseudo_labels": Qhard,
                        "source_crossfit_temperature": Pcal,
                        "bidirectional_bg_logit_match": Pbg}
            for variant, Pv in variants.items():
                teacher_target_diag[f"{cond}|{trep}|{variant}"] = target_diag(Pv)
                for srep in B.STUDENT_REPS:
                    X = X_by_student[srep]
                    fid = f"sd3_{cond}_{trep}_{variant}_t_{srep}_s"
                    info = dict(info_base); info["seeds"] = B.SEEDS
                    run_fit(fid, X, Pv, srep, trep, variant, "soft_distill_converged", info)
            p_hard, p_cal, p_bg = best_variant_metrics(
                {p: eval_teacher_logits[p][trep] for p in eval_ps},
                trep, cond, shifts[trep],
            )
            teacher_eval_metrics[cond][trep]["hard_pseudo_labels"] = p_hard
            teacher_eval_metrics[cond][trep]["source_crossfit_temperature"] = p_cal
            teacher_eval_metrics[cond][trep]["bidirectional_bg_logit_match"] = p_bg
        print(f"PBR1C_COND_DONE rotation={rotation} cond={cond} wall={time.perf_counter()-t_wall0:.1f}s", flush=True)

    if len(new_cells) != 144 or len(fit_metadata) != 144 or len(pred_store) != 144 * 4:
        raise RuntimeError(f"unexpected new counts {len(new_cells)} {len(fit_metadata)} {len(pred_store)}")
    if len(teacher_target_diag) != 40:
        raise RuntimeError(f"unexpected teacher diag count {len(teacher_target_diag)}")
    pred_tmp = out_npz + ".tmp.npz"
    np.savez_compressed(pred_tmp, **pred_store)
    os.replace(pred_tmp, out_npz)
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
        "schema": "pbr1c-rotation-result-v5",
        "rotation": int(rotation),
        "protocol_sha256": proto_sha,
        "numerical_environment": numerical_environment(),
        "roles": roles,
        "preprocessing_parity": pre_parity,
        "teacher_audit_file_sha256": B.sha256_file(ta_path),
        "teacher_map_hashes": teacher_hashes,
        "temperature_targets": temp_target,
        "solver_config": {
            "gtol": B.SOLVER_GTOL, "method": "pbr1br_solver_v2_gauge_fixed_block_preconditioned",
            "C": B.SOFT_C, "objective": "0.5||W||_F^2 + C*sum_rows_CE(P,softmax(XW+b))",
            "source_file": "acmmm/paper_b/pbr1br/pbr1br_solver_v2.py",
        },
        "solver_self_check": solver_check,
        "reused_pbr1br_parity": reused_parity,
        "reused_cells": reused_cells,
        "new_cells": new_cells,
        "fit_metadata": fit_metadata,
        "teacher_target_diagnostics": teacher_target_diag,
        "teacher_eval_metrics_by_condition": teacher_eval_metrics,
        "background_logit_means_selected_anchor": bg_means,
        "background_logit_match_shifts_selected_anchor": bg_shifts,
        "counts": {
            "n_new_cells": len(new_cells), "n_new_fits": len(fit_metadata),
            "n_new_prediction_keys": len(pred_store), "n_new_model_maps": len(model_maps),
            "n_reused_cells": len(reused_cells), "n_teacher_target_diag": len(teacher_target_diag),
            "n_teacher_eval_variant_entries": sum(len(v) for c in teacher_eval_metrics.values() for v in c.values()),
        },
        "runtime": {
            "wall_s": float(elapsed_wall), "cpu_s": float(elapsed_cpu),
            "peak_rss_bytes": int(peak_rss),
            "predictions_npz_bytes": int(os.path.getsize(out_npz)),
            "models_npz_bytes": int(os.path.getsize(out_models)),
        },
    }
    B.save_json_atomic(out_json, result)
    print(f"PBR1C_ROT_DONE rotation={rotation} wall={elapsed_wall:.1f}s cpu={elapsed_cpu:.1f}s "
          f"new_fits={len(fit_metadata)} reused={len(reused_cells)}", flush=True)


if __name__ == "__main__":
    main()
