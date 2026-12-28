#!/usr/bin/env python3
"""PB-R2A Task 3 constant-effective-regularization refits, F reconstruction and diagnostics."""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import resource
import time

import numpy as np

import pbr2a_common as C
import pbr1a_common as A
import pbr1a_preprocess as PR
import pbr1b_worker as BW


def _softmax(Z):
    return C.E.B.softmax_np(Z)


def _metrics_close(stored, recomputed):
    # Recursive compare including list entries.
    if isinstance(recomputed, dict):
        if not isinstance(stored, dict) or set(stored.keys()) != set(recomputed.keys()):
            return False, float("inf")
        ok = True; md = 0.0
        for k in recomputed:
            o, d = _metrics_close(stored[k], recomputed[k])
            ok = ok and o; md = max(md, d)
        return ok, md
    if isinstance(recomputed, (list, tuple)):
        if not isinstance(stored, (list, tuple)) or len(stored) != len(recomputed):
            return False, float("inf")
        ok = True; md = 0.0
        for a, b in zip(stored, recomputed):
            o, d = _metrics_close(a, b); ok = ok and o; md = max(md, d)
        return ok, md
    if isinstance(recomputed, (bool, str)) or recomputed is None or isinstance(recomputed, (int, np.integer)):
        if isinstance(recomputed, bool):
            return bool(stored) == bool(recomputed), 0.0
        try:
            return int(stored) == int(recomputed), 0.0
        except Exception:
            return stored == recomputed, 0.0
    d = abs(float(stored) - float(recomputed))
    return bool(d <= C.TOL_ATOL + C.TOL_RTOL * abs(float(recomputed))), d


def _objective_grad(W, b, X, P, Ccoef):
    logits = X @ W.T + b[None, :]
    m = np.max(logits, axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.sum(np.exp(logits - m), axis=1))
    ce = lse - np.sum(P * logits, axis=1)
    loss = 0.5 * float(np.sum(W * W)) + float(Ccoef) * float(np.sum(ce))
    p = _softmax(logits)
    diff = p - P
    gW = W + float(Ccoef) * (diff.T @ X)
    gb = float(Ccoef) * np.sum(diff, axis=0)
    return float(loss), float(np.max(np.abs(gW))), float(np.max(np.abs(gb))), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotation", type=int, required=True)
    args = ap.parse_args()
    rotation = int(args.rotation)
    if rotation < 0 or rotation >= C.N_ROTATIONS:
        raise ValueError("invalid rotation")
    t0 = time.perf_counter(); c0 = time.process_time()
    proto = C.verify_protocol()
    proto_sha = C.sha256_file(C.PROTOCOL_PATH)
    out_dir = os.path.join(C.PBR2A_PRIVATE, "reg")
    os.makedirs(os.path.join(out_dir, "models"), exist_ok=True)
    out_json = os.path.join(out_dir, f"rot{rotation}.json")
    if os.path.isfile(out_json):
        old = C.load_json(out_json)
        if old.get("protocol_sha256") == proto_sha and int(old.get("rotation", -1)) == rotation:
            print(f"PBR2A_REG_SKIP rotation={rotation}", flush=True)
            return
    roles = A.rotation_roles(rotation)
    anchors = roles["paired_anchor"]; eval_ps = roles["eval"]
    manifests = {}
    for seed in C.SEEDS:
        m = C.load_json(os.path.join(C.PBR1A_PRIVATE, "manifests", f"rot{rotation}_seed{seed}.json"))
        A.validate_manifest(m)
        manifests[seed] = m
    annotations = A.load_annotations()
    labels_by_p = {p: A.midpoint_labels(p, annotations) for p in C.PARTICIPANTS}
    labels_eval = {p: labels_by_p[p] for p in eval_ps}

    p1cr_rot = C.load_json(os.path.join(C.PBR1CR_PRIVATE, "rotations", f"rot{rotation}.json"))
    p1br_rot = C.load_json(os.path.join(C.PBR1BR_PRIVATE, "rotations", f"rot{rotation}.json"))
    p1d_rot = C.load_json(os.path.join(C.PBR1D_PRIVATE, "rotations", f"rot{rotation}.json"))
    p1e_rot = C.load_json(os.path.join(C.PBR1E_PRIVATE, "rotations", f"rot{rotation}.json"))
    p1e_cells = {(c["condition_key"], c["teacher_representation"], c["student_representation"], c["arm"]): c
                 for c in p1e_rot["cells"]}
    p1cr_models = np.load(os.path.join(C.PBR1CR_PRIVATE, "models", f"rot{rotation}.npz"))
    p1br_models = np.load(os.path.join(C.PBR1BR_PRIVATE, "models", f"rot{rotation}.npz"))
    orig_cells = {}
    corr_cells = {}
    for cell in p1cr_rot["reused_original_cells"]:
        if cell.get("method") == C.ORIGINAL_METHOD and cell.get("teacher_variant", "original") == "original":
            orig_cells[(cell["condition_key"], cell["teacher_representation"], cell["student_representation"])] = cell
    for cell in p1cr_rot["new_cells"]:
        if cell.get("method") == C.ORIGINAL_METHOD and cell.get("teacher_variant") == C.CORRECTED_VARIANT:
            corr_cells[(cell["condition_key"], cell["teacher_representation"], cell["student_representation"])] = cell

    # Preprocessing identical to PB-R1E/PB-R1D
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
        ok = (np.allclose(pre["singular_values"][:16], st["singular_values"], atol=C.TOL_ATOL, rtol=C.TOL_RTOL) and
              np.allclose(pre["component_scale"][:16], st["component_scale"], atol=C.TOL_ATOL, rtol=C.TOL_RTOL) and
              int(pre["n_train_rows"]) == int(st["n_train_rows"]) and
              int(pre["active_dim"]) == int(st["active_dim"]) and
              int(pre["valid_rank"]) == int(st["valid_rank"]))
        if not ok:
            raise RuntimeError(f"preprocessing parity failed {mod}")
        pre_parity[mod] = {"singular_values_ok": True, "component_scale_ok": True, "integer_ok": True}
    eval_imu = {"native": {}, "pca16": {}}
    for p in eval_ps:
        zi = BW.load_sampled_native(pre_imu, p, "inertial", None)
        eval_imu["native"][p] = zi
        eval_imu["pca16"][p] = C.E.B.transform_student_pca16(pre_imu, zi)

    tm = np.load(os.path.join(C.PBR1C_PRIVATE, "teachers", f"rot{rotation}.npz"))
    teacher_maps = {}
    for rep in C.TEACHERS:
        Wt = np.asarray(tm[f"W__{rep}"], dtype=np.float64)
        bt = np.asarray(tm[f"b__{rep}"], dtype=np.float64)
        h = hashlib.sha256(Wt.tobytes() + bt.tobytes()).hexdigest()
        if h != p1cr_rot["pbr1c_teacher_map_hashes"][rep]:
            raise RuntimeError(f"teacher map hash mismatch {rep}")
        teacher_maps[rep] = (Wt, bt)
    tm.close()

    cells = []
    new_models = {}
    fit_records = {}
    f_metadata = {}
    max_grad_new = 0.0
    new_fit_count = 0
    reused_10m_count = 0
    max_10m_objective_parity_diff = 0.0
    max_10m_metric_parity_diff = 0.0
    all_10m_parity_ok = True
    max_f_residual = 0.0
    f_new_count = 0
    f_reused_count = 0

    for cond in C.CONDITIONS:
        rows_by_p = A.manifest_selected_rows(manifests[C.SEEDS[0]], cond)
        imu_anchor = {p: BW.load_sampled_native(pre_imu, p, "inertial", rows_by_p[p]) for p in anchors}
        vid_anchor = {p: BW.load_sampled_native(pre_vid, p, "visual", rows_by_p[p]) for p in anchors}
        X_anchor = {
            "native": np.concatenate([imu_anchor[p] for p in anchors], axis=0),
            "pca16": np.concatenate([C.E.B.transform_student_pca16(pre_imu, imu_anchor[p]) for p in anchors], axis=0),
        }
        n_rows = int(X_anchor["native"].shape[0])
        C_new = 600.0 / float(n_rows)
        theta_lambda = 1.0 / (C_new * float(n_rows))
        teacher_logits_anchor = {}
        for rep in C.TEACHERS:
            Z = np.concatenate([C.E.B.transform_teacher_rep(pre_vid, vid_anchor[p], rep) for p in anchors], axis=0)
            Wt, bt = teacher_maps[rep]
            teacher_logits_anchor[rep] = Z @ Wt.T + bt[None, :]
        q_orig_teacher = {rep: _softmax(teacher_logits_anchor[rep]) for rep in C.TEACHERS}
        q_corr_teacher = {}
        for rep in C.TEACHERS:
            delta = float(p1cr_rot["matching_metadata"][f"{cond}|{rep}"]["delta"])
            mask0 = (np.arange(C.NUM_CLASSES)[None, :] == 0).astype(np.float64)
            q_corr_teacher[rep] = _softmax(teacher_logits_anchor[rep] + delta * mask0)
        for trep in C.TEACHERS:
            for srep in C.STUDENTS:
                oc = orig_cells[(cond, trep, srep)]
                ec = corr_cells[(cond, trep, srep)]
                fidA_hist = oc["fit_id"]; fidE_hist = ec["fit_id"]
                WA_hist = np.asarray(p1br_models[f"W__{fidA_hist}"], dtype=np.float64)
                bA_hist = np.asarray(p1br_models[f"b__{fidA_hist}"], dtype=np.float64)
                WE_hist = np.asarray(p1cr_models[f"W__{fidE_hist}"], dtype=np.float64)
                bE_hist = np.asarray(p1cr_models[f"b__{fidE_hist}"], dtype=np.float64)
                if cond == "10m_uniform":
                    if n_rows != 600:
                        raise RuntimeError(f"10m n_rows expected 600 got {n_rows}")
                    # Exact objective parity/reuse for C=600/n=1
                    if abs(C_new - 1.0) > 1e-15:
                        raise RuntimeError("10m C_new != 1")
                    WA, bA = WA_hist, bA_hist
                    WE, bE = WE_hist, bE_hist
                    fit_ids = {"original": fidA_hist, "corrected": fidE_hist}
                    reuse_flag = True
                    reused_10m_count += 2
                    fmA_hist = p1br_rot["fit_metadata"][fidA_hist]
                    fmE_hist = p1cr_rot["fit_metadata"][fidE_hist]
                    for nm, W_, b_, P_, fmeta in (("original", WA, bA, q_orig_teacher[trep], fmA_hist),
                                                  ("corrected", WE, bE, q_corr_teacher[trep], fmE_hist)):
                        if abs(float(fmeta.get("C", 0.0)) - C_new) > 1e-15:
                            raise RuntimeError("historical C mismatch 10m")
                        loss, gW, gb, p_ = _objective_grad(W_, b_, X_anchor[srep], P_, C_new)
                        gmax = max(gW, gb)
                        max_10m_objective_parity_diff = max(max_10m_objective_parity_diff,
                                                            abs(loss - float(fmeta["objective"])))
                        if gmax > C.TOL_ATOL or abs(loss - float(fmeta["objective"])) > C.TOL_ATOL:
                            all_10m_parity_ok = False
                        fit_records[f"{cond}|{trep}|{srep}|{nm}"] = {
                            "condition_key": cond, "teacher_representation": trep,
                            "student_representation": srep, "variant": nm,
                            "fit_id": fit_ids[nm], "reused_historical": True,
                            "n_rows": n_rows, "n_features": int(W_.shape[1]),
                            "C": float(C_new), "lambda_effective": float(theta_lambda),
                            "objective_recomputed": float(loss),
                            "objective_stored": float(fmeta["objective"]),
                            "objective_parity_abs_diff": float(abs(loss - float(fmeta["objective"]))),
                            "grad_inf_recomputed": float(gmax),
                            "historical_grad_inf_norm": float(fmeta["grad_inf_norm"]),
                            "converged": True,
                        }
                    # F reuse from PB-R1E stored offset
                    f_meta_hist = p1e_rot["offset_metadata"][f"{cond}|{trep}|{srep}|F"]
                    dF = np.asarray(f_meta_hist["offset_vector"], dtype=np.float64)
                    if not f_meta_hist["solver"]["accepted"] or dF.shape != (C.NUM_CLASSES,) or dF[18] != 0.0:
                        raise RuntimeError("historical F metadata invalid 10m")
                    zA_anchor = X_anchor[srep] @ WA.T + bA[None, :]
                    zE_anchor = X_anchor[srep] @ WE.T + bE[None, :]
                    adj = _softmax(zA_anchor + dF[None, :])
                    resid = np.mean(adj, axis=0) - np.mean(q_corr_teacher[trep], axis=0)
                    fmax = float(np.max(np.abs(resid)))
                    if fmax > C.PROB_RESIDUAL_MAX:
                        raise RuntimeError("historical F offset residual check failed 10m")
                    max_f_residual = max(max_f_residual, fmax)
                    f_reused_count += 1
                    f_metadata[f"{cond}|{trep}|{srep}|F"] = {
                        "condition_key": cond, "teacher_representation": trep,
                        "student_representation": srep, "reused_historical": True,
                        "offset_vector": [float(x) for x in dF], "gauge_class": 18,
                        "max_abs_residual_recomputed": fmax,
                        "residual_stored": float(f_meta_hist["solver"]["max_abs_residual"]),
                        "n_anchor_rows": n_rows,
                    }
                    arm_maps = {"A": (WA, bA), "E": (WE, bE)}
                else:
                    # Refit A and E at C=600/n
                    arm_maps = {}
                    fit_ids = {}
                    for variant, P_ in (("original", q_orig_teacher[trep]),
                                        ("corrected", q_corr_teacher[trep])):
                        fit_id = f"reg600__{cond}__{trep}__{srep}__{variant}"
                        fit_ids[variant] = fit_id
                        fit = C.S2.fit_soft_distillation_converged(X_anchor[srep], P_, C=C_new)
                        if not fit.get("converged") or float(fit["grad_inf_norm"]) > C.TOL_ATOL:
                            raise RuntimeError(f"new fit failed convergence {fit_id}")
                        W_new = np.asarray(fit["W"], dtype=np.float64).T  # K x d
                        b_new = np.asarray(fit["b"], dtype=np.float64)
                        arm_maps["A" if variant == "original" else "E"] = (W_new, b_new)
                        new_models[f"W__{fit_id}"] = W_new
                        new_models[f"b__{fit_id}"] = b_new
                        new_fit_count += 1
                        max_grad_new = max(max_grad_new, float(fit["grad_inf_norm"]))
                        fit_records[f"{cond}|{trep}|{srep}|{variant}"] = {
                            "condition_key": cond, "teacher_representation": trep,
                            "student_representation": srep, "variant": variant,
                            "fit_id": fit_id, "reused_historical": False,
                            "n_rows": n_rows, "n_features": int(W_new.shape[1]),
                            "C": float(C_new), "lambda_effective": float(theta_lambda),
                            "objective": float(fit["objective"]),
                            "grad_inf_norm": float(fit["grad_inf_norm"]),
                            "converged": bool(fit["converged"]),
                            "lbfgs_nit": int(fit["lbfgs"]["nit"]),
                            "newton_iterations": int(fit["newton"]["iterations"]),
                            "wall_s": float(fit.get("wall_s", 0.0)),
                        }
                    # F for new matched A
                    WA_new, bA_new = arm_maps["A"]
                    zA_anchor = X_anchor[srep] @ WA_new.T + bA_new[None, :]
                    zE_anchor = X_anchor[srep] @ arm_maps["E"][0].T + arm_maps["E"][1][None, :]
                    solF = C.OF.solve_full_class_offsets(zA_anchor, q_corr_teacher[trep])
                    if not solF["accepted"] or solF["max_abs_residual"] > C.PROB_RESIDUAL_MAX:
                        raise RuntimeError(f"new F solve failed {cond}|{trep}|{srep}")
                    dF = np.asarray(solF["offset_vector"], dtype=np.float64)
                    max_f_residual = max(max_f_residual, float(solF["max_abs_residual"]))
                    f_new_count += 1
                    f_metadata[f"{cond}|{trep}|{srep}|F"] = {
                        "condition_key": cond, "teacher_representation": trep,
                        "student_representation": srep, "reused_historical": False,
                        "offset_vector": [float(x) for x in dF], "gauge_class": 18,
                        "max_abs_residual": float(solF["max_abs_residual"]),
                        "accepted": bool(solF["accepted"]),
                        "n_anchor_rows": n_rows,
                        "iterations": int(solF["iterations"]),
                        "solver_status": solF["status"],
                    }
                # Evaluate arm logits/metrics A/E/F
                eval_logits = {}
                for arm in C.ARMS_REG:
                    if arm == "A":
                        W_, b_ = arm_maps["A"]
                        eval_logits[arm] = {p: eval_imu[srep][p] @ W_.T + b_[None, :] for p in eval_ps}
                    elif arm == "E":
                        W_, b_ = arm_maps["E"]
                        eval_logits[arm] = {p: eval_imu[srep][p] @ W_.T + b_[None, :] for p in eval_ps}
                    else:
                        eval_logits[arm] = {p: eval_logits["A"][p] + dF[None, :] for p in eval_ps}
                    metrics_p = {p: C.DW.compute_arm_metrics(labels_eval[p], eval_logits[arm][p]) for p in eval_ps}
                    if cond == "10m_uniform":
                        # parity with PB-R1E stored metrics for each arm/participant
                        st_cell = p1e_cells.get((cond, trep, srep, arm))
                        if st_cell is None:
                            raise RuntimeError("missing PB-R1E 10m stored cell")
                        for p in eval_ps:
                            ok, md = _metrics_close(st_cell["metrics_by_participant"][p], metrics_p[p])
                            max_10m_metric_parity_diff = max(max_10m_metric_parity_diff, md)
                            if not ok:
                                all_10m_parity_ok = False
                    cells.append({
                        "condition_key": cond, "teacher_representation": trep,
                        "student_representation": srep, "arm": arm,
                        "regime": C.REGIME_CONST, "C": float(C_new),
                        "lambda_effective": float(theta_lambda),
                        "reused_historical": bool(cond == "10m_uniform"),
                        "fit_id_original": fit_ids["original"],
                        "fit_id_corrected": fit_ids["corrected"],
                        "metrics_by_participant": metrics_p,
                    })
    if not all_10m_parity_ok:
        raise RuntimeError("10m regime objective/metric parity failed")
    model_path = os.path.join(out_dir, "models", f"rot{rotation}.npz")
    np.savez_compressed(model_path, **new_models)
    result = {
        "schema": "pbr2a-reg-rotation-v1",
        "rotation": int(rotation),
        "protocol_sha256": proto_sha,
        "numerical_environment": C.numerical_environment(),
        "roles": roles,
        "preprocessing_parity": pre_parity,
        "new_models_file": f"models/rot{rotation}.npz",
        "new_models_sha256": C.sha256_file(model_path),
        "fit_records": fit_records,
        "f_offset_metadata": f_metadata,
        "cells": cells,
        "counts": {
            "n_new_fits": int(new_fit_count),
            "n_reused_10m_fits": int(reused_10m_count),
            "n_f_new": int(f_new_count),
            "n_f_reused_10m": int(f_reused_count),
            "n_cells": len(cells),
        },
        "checks": {
            "all_10m_objective_and_metric_parity": bool(all_10m_parity_ok),
            "max_10m_objective_abs_diff": float(max_10m_objective_parity_diff),
            "max_10m_metric_abs_diff": float(max_10m_metric_parity_diff),
            "max_new_fit_grad_inf_norm": float(max_grad_new),
            "max_f_residual": float(max_f_residual),
            "expected_new_fits": 24,
            "expected_reused_10m_fits": 8,
            "expected_f_new": 12,
            "expected_f_reused": 4,
        },
        "runtime": {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                    "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024},
    }
    C.save_json_atomic(out_json, result)
    print(f"PBR2A_REG_DONE rotation={rotation} new_fits={new_fit_count} reused={reused_10m_count} "
          f"f_new={f_new_count} max_grad={max_grad_new:.2e} wall={result['runtime']['wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
