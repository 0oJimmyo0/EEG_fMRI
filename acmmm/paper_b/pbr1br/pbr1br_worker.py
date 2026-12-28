#!/usr/bin/env python3
"""PB-R1B-R per-rotation converged 2x2 teacher x student scoring worker.

Grid: teacher representation (video native / PCA16) x student representation
(IMU native / PCA16), uniform 3/10/30 min + all pairs, T=1; paired plus 5-seed
matched shuffled controls. Objective/regularization unchanged from PB-R1A.
All new soft-distillation fits must pass explicit gradient convergence checks
and are never accepted at iteration limits. Reused old cells are parity-checked
from stored maps/predictions without refitting.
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

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for _p in (os.path.abspath(os.path.join(HERE, "..", "pbr1a")),
           os.path.abspath(os.path.join(HERE, "..", "pbr1b"))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pbr1a_common as A  # noqa: E402
import pbr1a_preprocess as PR  # noqa: E402
import pbr1a_core as C  # noqa: E402
import pbr1br_common as B  # noqa: E402
import pbr1br_solver as S  # noqa: E402


def load_sampled_native(pre, participant, modality, rows=None):
    path = A.feature_path(participant, modality)
    raw = np.load(path, allow_pickle=False, mmap_mode="r")
    T_s = A.sampled_T(participant)
    if rows is None:
        x = np.asarray(raw[::2, :], dtype=np.float64)
    else:
        rows = np.asarray(rows, dtype=np.int64)
        if rows.shape[0] == T_s and np.array_equal(rows, np.arange(T_s, dtype=np.int64)):
            x = np.asarray(raw[::2, :], dtype=np.float64)
        else:
            x = np.asarray(raw[2 * rows, :], dtype=np.float64)
    del raw
    if x.shape[0] != (T_s if rows is None else len(rows)):
        raise RuntimeError("sampled row count mismatch")
    return PR.transform_native(pre, x)


def native_to_pca16(pre, Z_native):
    P = np.asarray(Z_native, dtype=np.float64) @ pre["components"]
    return (P - pre["component_mean"][None, :]) / pre["component_scale"][None, :]


def metrics_extended(y_true, logits):
    y_true = np.asarray(y_true, dtype=np.int64)
    logits = np.asarray(logits, dtype=np.float64)
    pred = C.argmax_first(logits).astype(np.int64)
    met = C.compute_metrics(y_true, pred)
    counts = np.bincount(pred, minlength=B.NUM_CLASSES).astype(np.float64)
    prob = counts / max(counts.sum(), 1.0)
    nz = prob > 0
    ent = float(-np.sum(prob[nz] * np.log(prob[nz]))) if np.any(nz) else 0.0
    Q = C.softmax_np(logits)
    ent_soft = -np.sum(Q * np.log(np.maximum(Q, 1e-300)), axis=1)
    met.update({
        "pred_background_fraction": float(np.mean(pred == 0)),
        "true_background_fraction": float(np.mean(y_true == 0)),
        "pred_foreground_fraction": float(np.mean(pred != 0)),
        "predicted_classes_present": int(np.count_nonzero(counts)),
        "predicted_foreground_classes_present": int(np.count_nonzero(counts[1:])),
        "predicted_effective_classes": float(np.exp(ent)),
        "predicted_max_class_share": float(np.max(prob)),
        "predicted_entropy_normalized": float(ent / np.log(B.NUM_CLASSES)),
        "mean_student_soft_background_prob": float(np.mean(Q[:, 0])),
        "mean_student_soft_foreground_mass": float(1.0 - np.mean(Q[:, 0])),
        "mean_student_soft_entropy_normalized": float(np.mean(ent_soft) / np.log(B.NUM_CLASSES)),
        "mean_student_soft_effective_classes": float(np.exp(float(np.mean(ent_soft)))),
        "mean_student_soft_max_prob": float(np.mean(np.max(Q, axis=1))),
    })
    return met


def metrics_close(a, b, atol=B.TOL_ATOL, rtol=B.TOL_RTOL):
    maxd = 0.0
    ok = True
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            return False, float("inf")
        for k in a:
            o, d = metrics_close(a[k], b[k], atol, rtol)
            ok = ok and o
            maxd = max(maxd, d)
        return ok, maxd
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return False, float("inf")
        for x, y in zip(a, b):
            o, d = metrics_close(x, y, atol, rtol)
            ok = ok and o
            maxd = max(maxd, d)
        return ok, maxd
    if isinstance(a, (bool, str)) or isinstance(b, (bool, str)) or a is None or b is None:
        return (a == b), 0.0 if a == b else float("inf")
    if isinstance(a, (int, np.integer)) and isinstance(b, (int, np.integer)):
        d = abs(int(a) - int(b))
        return d == 0, float(d)
    d = abs(float(a) - float(b))
    return bool(d <= atol + rtol * abs(float(b))), float(d)


def teacher_target_diagnostics(P):
    P = np.asarray(P, dtype=np.float64)
    n = P.shape[0]
    ent = -np.sum(P * np.log(np.maximum(P, 1e-300)), axis=1)
    hard = np.argmax(P, axis=1)
    hard_counts = np.bincount(hard, minlength=B.NUM_CLASSES)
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
        "hard_argmax_foreground_classes_present": int(np.count_nonzero(hard_counts[1:])),
        "hard_argmax_classes_present": int(np.count_nonzero(hard_counts)),
        "hard_argmax_max_class_fraction": float(np.max(hard_counts) / n),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotation", type=int, required=True)
    ap.add_argument("--parity-only", action="store_true")
    args = ap.parse_args()
    rotation = int(args.rotation)
    if rotation < 0 or rotation >= B.N_ROTATIONS:
        raise ValueError("invalid rotation")
    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()
    proto = B.verify_base_prerequisites()
    proto_sha = B.sha256_file(B.PROTOCOL_PATH)
    os.makedirs(os.path.join(B.PRIVATE_ROOT, "rotations"), exist_ok=True)
    os.makedirs(os.path.join(B.PRIVATE_ROOT, "predictions"), exist_ok=True)
    os.makedirs(os.path.join(B.PRIVATE_ROOT, "models"), exist_ok=True)
    out_json = os.path.join(B.PRIVATE_ROOT, "rotations", f"rot{rotation}.json")
    out_npz = os.path.join(B.PRIVATE_ROOT, "predictions", f"rot{rotation}.npz")
    out_models = os.path.join(B.PRIVATE_ROOT, "models", f"rot{rotation}.npz")
    if os.path.isfile(out_json) and os.path.isfile(out_npz) and os.path.isfile(out_models):
        old = B.load_json(out_json)
        if old.get("protocol_sha256") == proto_sha and old.get("rotation") == rotation:
            print(f"PBR1BR_ROT_SKIP rotation={rotation} existing_complete", flush=True)
            return
    solver_self_check = S.self_check_objective_gradient()
    if not solver_self_check.get("passed"):
        raise RuntimeError("solver objective/gradient self-check failed")

    roles = A.rotation_roles(rotation)
    anchors = roles["paired_anchor"]
    eval_ps = roles["eval"]
    manifests = {}
    manifest_shas = {}
    for seed in B.SEEDS:
        m = B.load_json(os.path.join(B.PBR1A_PRIVATE, "manifests", f"rot{rotation}_seed{seed}.json"))
        A.validate_manifest(m)
        if m["rotation"] != rotation or m["seed"] != seed:
            raise RuntimeError("manifest identity mismatch")
        manifests[seed] = m
        manifest_shas[f"rot{rotation}_seed{seed}"] = m["manifest_sha256"]
    all_shas = {}
    for r in range(B.N_ROTATIONS):
        for seed in B.SEEDS:
            all_shas[f"rot{r}_seed{seed}"] = manifest_shas[f"rot{rotation}_seed{seed}"] if r == rotation else \
                B.load_json(os.path.join(B.PBR1A_PRIVATE, "manifests", f"rot{r}_seed{seed}.json"))["manifest_sha256"]
    master = A.manifest_master_sha(all_shas)
    if master != proto["prerequisites"]["pbr1a_manifest_master_sha256"]:
        raise RuntimeError("manifest master hash mismatch")
    annotations = A.load_annotations()
    labels_by_p = {p: A.midpoint_labels(p, annotations) for p in B.PARTICIPANTS}
    labels_eval = {p: labels_by_p[p] for p in eval_ps}

    # Unpaired-pool-only preprocessing identical to PB-R1A.
    imu_raw = []
    for p in roles["imu_only"]:
        raw = np.load(A.feature_path(p, "inertial"), allow_pickle=False)
        imu_raw.append(np.asarray(raw[::2, :], dtype=np.float64)); del raw
    pre_imu = PR.fit_modality_preprocessor(imu_raw, pca_dim=16); del imu_raw
    vid_raw = []
    for p in roles["video_labeled"]:
        raw = np.load(A.feature_path(p, "visual"), allow_pickle=False)
        vid_raw.append(np.asarray(raw[::2, :], dtype=np.float64)); del raw
    pre_vid = PR.fit_modality_preprocessor(vid_raw, pca_dim=16); del vid_raw
    r1a_rot = B.load_json(os.path.join(B.PBR1A_PRIVATE, "rotations", f"rot{rotation}.json"))
    pre_parity = {}
    for mod, pre in (("inertial", pre_imu), ("visual", pre_vid)):
        st = r1a_rot["preprocessing"][mod]
        sv_ok, sv_err = metrics_close(st["singular_values"], pre["singular_values"].tolist())
        cs_ok, cs_err = metrics_close(st["component_scale"], pre["component_scale"].tolist())
        int_ok = (int(st["n_train_rows"]) == int(pre["n_train_rows"]) and
                  int(st["active_dim"]) == int(pre["active_dim"]) and
                  int(st["valid_rank"]) == int(pre["valid_rank"]) and
                  int(st["kept_components"]) == int(pre["kept_components"]))
        pre_parity[mod] = {
            "n_train_rows": int(pre["n_train_rows"]), "active_dim": int(pre["active_dim"]),
            "valid_rank": int(pre["valid_rank"]), "kept_components": int(pre["kept_components"]),
            "singular_values_parity": bool(sv_ok), "component_scale_parity": bool(cs_ok),
            "integer_fields_parity": bool(int_ok),
            "max_abs_diff_singular_values": float(sv_err),
            "max_abs_diff_component_scale": float(cs_err),
        }
        if not (sv_ok and cs_ok and int_ok):
            raise RuntimeError(f"preprocessing parity failure {mod}")

    # Verified PB-R1A teacher maps and evaluation features.
    m1a = np.load(os.path.join(B.PBR1A_PRIVATE, "models", f"rot{rotation}.npz"))
    teachers = {}
    teacher_meta = {}
    for rep in B.REPS:
        Wt = np.asarray(m1a[f"W__supervised_video_{rep}"], dtype=np.float64).copy()
        bt = np.asarray(m1a[f"b__supervised_video_{rep}"], dtype=np.float64).copy()
        teachers[rep] = {"W": Wt, "b": bt}
        teacher_meta[rep] = dict(r1a_rot["teacher"][rep])
        teacher_meta[rep]["source"] = "reused_verified_pbr1a_teacher_map"
        teacher_meta[rep]["map_sha256"] = hashlib.sha256(Wt.tobytes() + bt.tobytes()).hexdigest()
    eval_imu_native = {}
    eval_imu = {"native": {}, "pca16": {}}
    eval_vidx_native = {}
    eval_vid = {"native": {}, "pca16": {}}
    for p in eval_ps:
        zi = load_sampled_native(pre_imu, p, "inertial", None)
        eval_imu_native[p] = zi
        eval_imu["native"][p] = zi
        eval_imu["pca16"][p] = native_to_pca16(pre_imu, zi)
        zv = load_sampled_native(pre_vid, p, "visual", None)
        eval_vidx_native[p] = zv
        eval_vid["native"][p] = zv
        eval_vid["pca16"][p] = native_to_pca16(pre_vid, zv)

    # Reused-cell parity checks (old iteration-limited diagonal + supervised refs).
    reused_specs = []
    p1b_rot = B.load_json(os.path.join(B.PBR1B_PRIVATE, "rotations", f"rot{rotation}.json"))
    for c in r1a_rot["cells"]:
        m, b, s = c["method"], c["budget"], c["strategy"]
        rep = c["representation"]
        keep = False
        if m == "soft_distill" and ((b == "all" and s == "all") or (b == "3m" and s == "uniform")):
            keep = True
        elif m == "soft_distill_shuffled" and b == "all" and s == "all":
            keep = True
        elif m in ("supervised_video", "matched_labeled_imu", "supervised_imu", "supervised_fusion") and (
                (b == "all" and s == "all") or (b in ("3m", "10m", "30m") and s == "uniform")):
            keep = True
        if keep and rep in B.REPS:
            reused_specs.append(("pbr1a", c))
    for c in p1b_rot["new_cells"]:
        m, b, s = c["method"], c["budget"], c["strategy"]
        rep = c["representation"]
        keep = ((m == "soft_distill" and b in ("10m", "30m") and s == "uniform") or
                (m == "soft_distill_shuffled" and b in ("3m", "10m", "30m") and s == "uniform"))
        if keep and rep in B.REPS:
            reused_specs.append(("pbr1b", c))
    models_cache = {
        "pbr1a": np.load(os.path.join(B.PBR1A_PRIVATE, "models", f"rot{rotation}.npz")),
        "pbr1b": np.load(os.path.join(B.PBR1B_PRIVATE, "models", f"rot{rotation}.npz")),
    }
    preds_cache = {
        "pbr1a": np.load(os.path.join(B.PBR1A_PRIVATE, "predictions", f"rot{rotation}.npz")),
        "pbr1b": np.load(os.path.join(B.PBR1B_PRIVATE, "predictions", f"rot{rotation}.npz")),
    }
    reused_fit_cache = {}
    reused_pred_ok = True
    reused_metric_ok = True
    reused_max_metric_diff = 0.0
    reused_cells_checked = 0
    reused_pred_entries = 0
    reused_metric_entries = 0
    old_diag_cells = 0
    sup_cells = 0
    old_diag_fits = set()
    sup_fits = set()
    for source, cell in reused_specs:
        fid = cell["fit_id"]
        rep = cell["representation"]
        method = cell["method"]
        is_sup = method in ("supervised_video", "matched_labeled_imu", "supervised_imu", "supervised_fusion")
        if is_sup:
            sup_cells += 1; sup_fits.add((source, fid))
        else:
            old_diag_cells += 1; old_diag_fits.add((source, fid))
        cache_key = (source, fid, rep)
        if cache_key not in reused_fit_cache:
            Wm = np.asarray(models_cache[source][f"W__{fid}"], dtype=np.float64)
            bm = np.asarray(models_cache[source][f"b__{fid}"], dtype=np.float64)
            mets = {}
            for p in eval_ps:
                if method == "supervised_video":
                    Xev = eval_vid[rep][p]
                elif method == "supervised_fusion":
                    Xev = np.concatenate([eval_imu[rep][p], eval_vid[rep][p]], axis=1)
                else:
                    Xev = eval_imu[rep][p]
                if Wm.shape[1] != Xev.shape[1]:
                    raise RuntimeError(f"reused map dimension mismatch {fid}")
                pred = C.argmax_first(Xev @ Wm.T + bm[None, :]).astype(np.int8)
                stored = preds_cache[source][f"{fid}|{p}"]
                reused_pred_entries += 1
                if not np.array_equal(pred, stored):
                    reused_pred_ok = False
                mets[p] = C.compute_metrics(labels_eval[p], stored.astype(np.int64))
            reused_fit_cache[cache_key] = mets
        reused_cells_checked += 1
        for p, met in cell["metrics_by_participant"].items():
            ok, err = metrics_close(met, reused_fit_cache[cache_key][p])
            reused_metric_entries += 1
            reused_max_metric_diff = max(reused_max_metric_diff, err)
            if not ok:
                reused_metric_ok = False
    reused_parity = {
        "n_old_diagonal_cells_checked": int(old_diag_cells),
        "n_old_diagonal_unique_fits_checked": int(len(old_diag_fits)),
        "n_supervised_cells_checked": int(sup_cells),
        "n_supervised_unique_fits_checked": int(len(sup_fits)),
        "n_total_cells_checked": int(reused_cells_checked),
        "n_total_unique_fits_checked": int(len(reused_fit_cache)),
        "n_predictions_checked": int(reused_pred_entries),
        "n_metric_entries_checked": int(reused_metric_entries),
        "predictions_all_exact": bool(reused_pred_ok),
        "metrics_all_close": bool(reused_metric_ok),
        "max_abs_metric_diff": float(reused_max_metric_diff),
    }
    if not (reused_metric_ok and reused_pred_ok):
        raise RuntimeError("reused cell parity failed")
    for source in models_cache:
        models_cache[source].close()
        preds_cache[source].close()
    if args.parity_only:
        print(json.dumps({
            "rotation": rotation, "parity_only": True,
            "preprocessing_parity": pre_parity,
            "reused_parity": reused_parity,
            "solver_self_check": solver_self_check,
        }, indent=2))
        return

    new_cells = []
    fit_metadata = {}
    pred_store = {}
    model_maps = {}
    teacher_target_diag = {}

    def register_map(fid, W, b):
        model_maps[fid] = {"W": np.asarray(W, dtype=np.float64),
                           "b": np.asarray(b, dtype=np.float64)}

    def run_fit(fid, X, Psoft, cell_info, method_label):
        fit = S.fit_soft_distillation_converged(X, Psoft)
        Wf = fit["W"]; bf = fit["b"]
        register_map(fid, Wf.T, bf)
        srep = cell_info["student_representation"]
        logits_eval = {}
        for p in eval_ps:
            lg = eval_imu[srep][p] @ Wf + bf[None, :]
            logits_eval[p] = lg
            pred = C.argmax_first(lg).astype(np.int8)
            pred_store[f"{fid}|{p}"] = pred
        mets = {p: metrics_extended(labels_eval[p], logits_eval[p]) for p in eval_ps}
        meta = {
            "method": method_label,
            "teacher_representation": cell_info["teacher_representation"],
            "student_representation": srep,
            "representation": srep,
            "budget": cell_info["budget"],
            "strategy": cell_info["strategy"],
            "condition_key": cell_info["condition_key"],
            "temperature": 1.0,
            "C": float(B.SOFT_C),
            "solver": fit["solver"],
            "converged": bool(fit["converged"]),
            "objective": float(fit["objective"]),
            "grad_inf_norm": float(fit["grad_inf_norm"]),
            "grad_l2_norm": float(fit["grad_l2_norm"]),
            "gtol": float(fit["gtol"]),
            "objective_def": fit["objective_def"],
            "regularization_C": float(fit["regularization_C"]),
            "init": fit["init"],
            "lbfgs": fit["lbfgs"],
            "newton": fit["newton"],
            "function_calls_objective": int(fit["function_calls_objective"]),
            "solver_wall_s": float(fit["wall_s"]),
            "solver_cpu_s": float(fit["cpu_s"]),
            "silent_iteration_limit_acceptance": False,
            "n_rows": int(X.shape[0]),
            "n_features": int(X.shape[1]),
            "linear_input": "imu",
            "model_weight_shape": [19, int(X.shape[1])],
        }
        if cell_info.get("shuffle_seed") is not None:
            meta["shuffle_seed"] = int(cell_info["shuffle_seed"])
            meta["RNG_key"] = [B.SHUFFLE_RNG_BASE, int(cell_info["shuffle_seed"]), int(rotation)]
        fit_metadata[fid] = meta
        return mets

    for cond_key in B.CONDITIONS:
        if cond_key == "all_pair":
            budget = "all"; strategy = "all"; sel_key = "all_pair"
        else:
            budget = B.CONDITION_TO_BUDGET[cond_key]
            strategy = "uniform"; sel_key = cond_key
        rows_by_p = B.manifest_rows(manifests[B.SEEDS[0]], cond_key)
        imu_sel_nat = {p: load_sampled_native(pre_imu, p, "inertial", rows_by_p[p]) for p in anchors}
        vid_sel_nat = {p: load_sampled_native(pre_vid, p, "visual", rows_by_p[p]) for p in anchors}
        X_by_student = {
            "native": np.concatenate([imu_sel_nat[p] for p in anchors], axis=0),
            "pca16": np.concatenate([native_to_pca16(pre_imu, imu_sel_nat[p]) for p in anchors], axis=0),
        }
        Y_by_teacher = {
            "native": np.concatenate([vid_sel_nat[p] for p in anchors], axis=0),
            "pca16": np.concatenate([native_to_pca16(pre_vid, vid_sel_nat[p]) for p in anchors], axis=0),
        }
        n_rows = int(X_by_student["native"].shape[0])
        for trep in B.REPS:
            Wt = teachers[trep]["W"]; bt = teachers[trep]["b"]
            logits_t = Y_by_teacher[trep] @ Wt.T + bt[None, :]
            Psoft = C.softmax_np(logits_t)
            teacher_target_diag[f"{cond_key}|{trep}"] = teacher_target_diagnostics(Psoft)
            for srep in B.REPS:
                X = X_by_student[srep]
                base_info = {
                    "teacher_representation": trep, "student_representation": srep,
                    "budget": budget, "strategy": strategy, "condition_key": cond_key,
                }
                fid = f"sdc_{cond_key}_{trep}_t_{srep}_s"
                info = dict(base_info)
                info.update({"seeds": [int(x) for x in B.SEEDS], "selection_key": sel_key,
                             "fit_id": fid})
                mets = run_fit(fid, X, Psoft, info, "soft_distill_converged")
                cell = dict(info)
                cell["method"] = "soft_distill_converged"
                cell["representation"] = srep
                cell["teacher_representation"] = trep
                cell["student_representation"] = srep
                cell["temperature"] = 1.0
                cell["metrics_by_participant"] = mets
                cell["new"] = True
                new_cells.append(cell)
                for seed in B.SEEDS:
                    perm = A.rng_for([B.SHUFFLE_RNG_BASE, int(seed), int(rotation)]).permutation(n_rows)
                    P_shuf = Psoft[perm]
                    sfid = f"sdcs_{cond_key}_{trep}_t_{srep}_s_s{int(seed)}"
                    sinfo = dict(base_info)
                    sinfo.update({"seeds": [int(seed)], "selection_key": sel_key,
                                  "fit_id": sfid, "shuffle_seed": int(seed)})
                    smets = run_fit(sfid, X, P_shuf, sinfo, "soft_distill_converged_shuffled")
                    scell = dict(sinfo)
                    scell["method"] = "soft_distill_converged_shuffled"
                    scell["representation"] = srep
                    scell["teacher_representation"] = trep
                    scell["student_representation"] = srep
                    scell["temperature"] = 1.0
                    scell["metrics_by_participant"] = smets
                    scell["new"] = True
                    new_cells.append(scell)
        print(f"PBR1BR_COND_DONE rotation={rotation} cond={cond_key} "
              f"wall={time.perf_counter()-t_wall0:.1f}s", flush=True)

    if len(new_cells) != 96 or len(fit_metadata) != 96 or len(pred_store) != 96 * 4:
        raise RuntimeError(f"unexpected new counts cells={len(new_cells)} fits={len(fit_metadata)} preds={len(pred_store)}")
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
        "schema": "pbr1br-rotation-result-v1",
        "rotation": int(rotation),
        "protocol_sha256": proto_sha,
        "roles": roles,
        "preprocessing_parity": pre_parity,
        "preprocessing_summary": {
            mod: {
                "n_train_rows": int(pre["n_train_rows"]),
                "active_dim": int(pre["active_dim"]),
                "valid_rank": int(pre["valid_rank"]),
                "kept_components": int(pre["kept_components"]),
                "singular_values": [float(x) for x in pre["singular_values"]],
                "component_scale": [float(x) for x in pre["component_scale"]],
                "rank_tolerance": float(pre["rank_tolerance"]),
            } for mod, pre in (("inertial", pre_imu), ("visual", pre_vid))
        },
        "teacher_meta": teacher_meta,
        "solver_self_check": solver_self_check,
        "solver_config": {
            "gtol": B.SOLVER_GTOL, "lbfgs_maxiter": B.LBFGS_MAXITER,
            "lbfgs_maxfun": B.LBFGS_MAXFUN, "newton_maxiter": B.NEWTON_MAXITER,
            "cg_maxiter": B.CG_MAXITER, "cg_rtol": B.CG_RTOL,
            "method": B.SOLVER_METHOD, "C": B.SOFT_C,
            "objective": "0.5||W||_F^2 + C*sum_rows_cross_entropy(P,softmax(XW+b))",
        },
        "reused_parity": reused_parity,
        "new_cells": new_cells,
        "fit_metadata": fit_metadata,
        "teacher_target_diagnostics": teacher_target_diag,
        "counts": {
            "n_new_cells": len(new_cells), "n_new_fits": len(fit_metadata),
            "n_new_prediction_keys": len(pred_store), "n_new_model_maps": len(model_maps),
            "n_teacher_target_diag": len(teacher_target_diag),
        },
        "runtime": {
            "wall_s": float(elapsed_wall), "cpu_s": float(elapsed_cpu),
            "peak_rss_bytes": int(peak_rss),
            "predictions_npz_bytes": int(os.path.getsize(out_npz)),
            "models_npz_bytes": int(os.path.getsize(out_models)),
        },
    }
    B.save_json_atomic(out_json, result)
    print(f"PBR1BR_ROT_DONE rotation={rotation} wall={elapsed_wall:.1f}s cpu={elapsed_cpu:.1f}s "
          f"rss={peak_rss} new_fits={len(fit_metadata)} new_cells={len(new_cells)}", flush=True)


if __name__ == "__main__":
    main()
