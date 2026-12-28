#!/usr/bin/env python3
"""PB-R2B Task 2 — Real-data feasibility worker (per rotation).

Compares P (reused verified R2A), SS, MIX, SHRINK, RANK (rank-3 SVD of S),
and SHUFFLE (5 inherited shuffle seeds preserving teacher marginals).
Strictly uses IMU-only participants for U; never pools evaluation or
unselected anchor rows into U. Fixed lambda = 1/600; original uncorrected
teachers; PCA16 IMU student.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbr2b_common as C  # noqa: E402


def _mean_metrics(per_seed_list):
    out = {}
    for m in C.METRICS:
        vals = [x[m] for x in per_seed_list if x.get(m) is not None]
        out[m] = float(np.mean(vals)) if vals else None
    out["pairwise_valid_pairs"] = int(per_seed_list[0]["pairwise_valid_pairs"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotation", type=int, required=True)
    args = ap.parse_args()
    rotation = int(args.rotation)
    if rotation < 0 or rotation >= C.N_ROTATIONS:
        raise ValueError("invalid rotation")

    t0 = time.perf_counter()
    c0 = time.process_time()
    C.verify_protocol(check_env=True)
    proto_sha = C.sha256_file(C.PROTOCOL_PATH)

    out_dir = os.path.join(C.PBR2B_PRIVATE, "real")
    os.makedirs(os.path.join(out_dir, "models"), exist_ok=True)
    out_json = os.path.join(out_dir, f"rot{rotation}.json")
    if os.path.isfile(out_json):
        old = C.load_json(out_json)
        if old.get("protocol_sha256") == proto_sha and int(old.get("rotation", -1)) == rotation:
            print(f"PBR2B_REAL_SKIP rotation={rotation}", flush=True)
            return

    roles = C.A.rotation_roles(rotation)
    imu_only_ps = list(roles["imu_only"])
    anchors = list(roles["paired_anchor"])
    eval_ps = list(roles["eval"])
    # Strict disjointness assertion
    assert set(imu_only_ps).isdisjoint(eval_ps)
    assert set(imu_only_ps).isdisjoint(anchors)
    assert set(anchors).isdisjoint(eval_ps)

    m = C.load_json(os.path.join(C.PBR1A_PRIVATE, "manifests", f"rot{rotation}_seed42.json"))
    C.A.validate_manifest(m)

    annotations = C.A.load_annotations()
    labels_eval = {p: C.A.midpoint_labels(p, annotations) for p in eval_ps}

    # Inherited preprocessing (exact parity with PB-R1A/R1E/R2A)
    imu_pool_raw = []
    for p in imu_only_ps:
        raw = np.load(C.A.feature_path(p, "inertial"), allow_pickle=False)
        imu_pool_raw.append(np.asarray(raw[::2, :], dtype=np.float64))
        del raw
    pre_imu = C.PR.fit_modality_preprocessor(imu_pool_raw, pca_dim=16)
    del imu_pool_raw

    vid_pool_raw = []
    for p in roles["video_labeled"]:
        raw = np.load(C.A.feature_path(p, "visual"), allow_pickle=False)
        vid_pool_raw.append(np.asarray(raw[::2, :], dtype=np.float64))
        del raw
    pre_vid = C.PR.fit_modality_preprocessor(vid_pool_raw, pca_dim=32)
    del vid_pool_raw

    r1a_rot = C.load_json(os.path.join(C.PBR1A_PRIVATE, "rotations", f"rot{rotation}.json"))
    for mod, pre in (("inertial", pre_imu), ("visual", pre_vid)):
        st = r1a_rot["preprocessing"][mod]
        if not (
            np.allclose(pre["singular_values"][:16], st["singular_values"], atol=C.TOL_ATOL, rtol=C.TOL_RTOL)
            and np.allclose(pre["component_scale"][:16], st["component_scale"], atol=C.TOL_ATOL, rtol=C.TOL_RTOL)
            and int(pre["n_train_rows"]) == int(st["n_train_rows"])
        ):
            raise RuntimeError(f"preprocessing parity mismatch for {mod}")

    # Independent IMU-only pool U (strictly imu_only_ps only!)
    U_list = []
    U_counts = {}
    for p in imu_only_ps:
        zi = C.BW.load_sampled_native(pre_imu, p, "inertial", None)
        u_p = C.E.B.transform_student_pca16(pre_imu, zi)
        U_list.append(u_p)
        U_counts[p] = int(u_p.shape[0])
    U = np.concatenate(U_list, axis=0)
    mu_u = np.mean(U, axis=0)

    # Eval IMU features (pca16)
    eval_imu = {}
    for p in eval_ps:
        zi = C.BW.load_sampled_native(pre_imu, p, "inertial", None)
        eval_imu[p] = C.E.B.transform_student_pca16(pre_imu, zi)

    # Teacher maps (hash verified against PB-R1C-R)
    p1cr_rot = C.load_json(os.path.join(C.PBR1CR_PRIVATE, "rotations", f"rot{rotation}.json"))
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

    # Load verified R2A P models
    r2a_reg = C.load_json(os.path.join(C.PBR2A_PRIVATE, "reg", f"rot{rotation}.json"))
    r2a_models = np.load(os.path.join(C.PBR2A_PRIVATE, "reg", "models", f"rot{rotation}.npz"))
    p1br_models = np.load(os.path.join(C.PBR1BR_PRIVATE, "models", f"rot{rotation}.npz"))

    saved_models = {}
    cells = []
    fit_stats = []
    max_P_parity_grad = 0.0
    max_P_parity_obj = 0.0
    all_new_converged = True
    max_new_grad = 0.0

    for cond in C.CONDITIONS:
        rows_by_p = C.A.manifest_selected_rows(m, cond)
        imu_anchor = {p: C.BW.load_sampled_native(pre_imu, p, "inertial", rows_by_p[p]) for p in anchors}
        vid_anchor = {p: C.BW.load_sampled_native(pre_vid, p, "visual", rows_by_p[p]) for p in anchors}
        X = np.concatenate([C.E.B.transform_student_pca16(pre_imu, imu_anchor[p]) for p in anchors], axis=0)
        n_anchor = int(X.shape[0])

        for trep in C.TEACHERS:
            Z_vid = np.concatenate(
                [C.E.B.transform_teacher_rep(pre_vid, vid_anchor[p], trep) for p in anchors], axis=0
            )
            Wt, bt = teacher_maps[trep]
            Q = C.softmax_np(Z_vid @ Wt.T + bt[None, :])
            mx, mq, S = C.compute_moments(X, Q)
            M_P = S + np.outer(mq, mx)
            M_SS = S + np.outer(mq, mu_u)
            M_MIX = 0.5 * M_P + 0.5 * M_SS
            S_shrink = 0.5 * S
            M_SHRINK = S_shrink + np.outer(mq, mx)
            S_rank3 = C.truncated_svd_rank(S, C.RANK_TRUNC)
            M_RANK = S_rank3 + np.outer(mq, mx)

            # Reuse verified R2A P model and check moment objective/gradient parity
            frec = r2a_reg["fit_records"][f"{cond}|{trep}|pca16|original"]
            fid = frec["fit_id"]
            if cond == "10m_uniform":
                W_P = np.asarray(p1br_models[f"W__{fid}"], dtype=np.float64)
                b_P = np.asarray(p1br_models[f"b__{fid}"], dtype=np.float64)
                r2a_obj_norm = float(frec["objective_stored"]) / (float(frec["C"]) * float(n_anchor))
            else:
                W_P = np.asarray(r2a_models[f"W__{fid}"], dtype=np.float64)
                b_P = np.asarray(r2a_models[f"b__{fid}"], dtype=np.float64)
                r2a_obj_norm = float(frec["objective"]) / (float(frec["C"]) * float(n_anchor))
            obj_P, gW_P, gb_P, Ep_P = C.moment_obj_grad(W_P, b_P, X, M_P, mq, C.CONST_LAMBDA)
            gmax_P = float(max(np.max(np.abs(gW_P)), np.max(np.abs(gb_P))))
            max_P_parity_grad = max(max_P_parity_grad, gmax_P)
            max_P_parity_obj = max(max_P_parity_obj, abs(obj_P - r2a_obj_norm))
            if gmax_P > C.SOLVER_GTOL or abs(obj_P - r2a_obj_norm) > 1e-10:
                raise RuntimeError(
                    f"R2A P parity failed rot={rotation} {cond}|{trep}: "
                    f"gmax={gmax_P:.3e} obj_diff={abs(obj_P - r2a_obj_norm):.3e}"
                )
            p_metrics_by_p = {
                p: C.compute_eval_metrics(labels_eval[p], eval_imu[p] @ W_P.T + b_P[None, :]) for p in eval_ps
            }
            fit_stats.append({
                "condition_key": cond, "teacher_representation": trep, "arm": "P",
                "seed": None, "reused_r2a": True, "fit_id": fid,
                "n_anchor_rows": n_anchor, "n_u_rows": int(U.shape[0]),
                "lambda": C.CONST_LAMBDA, "min_mq": float(np.min(mq)),
                "converged": True, "objective": float(obj_P), "grad_inf_norm": gmax_P,
                "marginal_residual_inf": float(np.max(np.abs(Ep_P - mq))),
                "W_fro_norm": float(np.linalg.norm(W_P, "fro")),
                "W_spectral_norm": float(np.linalg.norm(W_P, 2)),
                "b_inf_norm": float(np.max(np.abs(b_P))),
                "newton_iterations": 0, "lbfgs_nit": 0, "newton_status": "reused_r2a_verified",
            })
            cells.append({
                "condition_key": cond, "teacher_representation": trep, "student_representation": C.STUDENT,
                "arm": "P", "metrics_by_participant": p_metrics_by_p,
            })

            # Fit SS, MIX, SHRINK, RANK
            specs = [
                ("SS", U, M_SS, None, 1.0),
                ("MIX", X, M_MIX, U, 0.5),
                ("SHRINK", X, M_SHRINK, None, 1.0),
                ("RANK", X, M_RANK, None, 1.0),
            ]
            for arm_name, Z1, M_arm, Z2, wm in specs:
                fit = C.fit_moment_gauge(Z1, M_arm, mq, lam=C.CONST_LAMBDA, Z_norm2=Z2, w_mix=wm)
                if not fit["converged"]:
                    all_new_converged = False
                max_new_grad = max(max_new_grad, fit["grad_inf_norm"])
                key_id = f"{cond}__{trep}__{arm_name}"
                saved_models[f"W__{key_id}"] = fit["W"]
                saved_models[f"b__{key_id}"] = fit["b"]
                metrics_p = {
                    p: C.compute_eval_metrics(labels_eval[p], eval_imu[p] @ fit["W"].T + fit["b"][None, :])
                    for p in eval_ps
                }
                fit_stats.append({
                    "condition_key": cond, "teacher_representation": trep, "arm": arm_name,
                    "seed": None, "reused_r2a": False, "fit_id": key_id,
                    "n_anchor_rows": n_anchor, "n_u_rows": int(U.shape[0]),
                    "lambda": C.CONST_LAMBDA, "min_mq": float(np.min(mq)),
                    "converged": fit["converged"], "objective": fit["objective"],
                    "grad_inf_norm": fit["grad_inf_norm"],
                    "marginal_residual_inf": fit["marginal_residual_inf"],
                    "W_fro_norm": fit["W_fro_norm"], "W_spectral_norm": fit["W_spectral_norm"],
                    "b_inf_norm": fit["b_inf_norm"],
                    "newton_iterations": fit["newton_iterations"],
                    "lbfgs_nit": fit["lbfgs_nit"],
                    "newton_status": fit["newton_status"],
                })
                cells.append({
                    "condition_key": cond, "teacher_representation": trep, "student_representation": C.STUDENT,
                    "arm": arm_name, "metrics_by_participant": metrics_p,
                })

            # Fit SHUFFLE across inherited 5 seeds (preserving teacher marginals mq)
            shuf_by_p = {p: [] for p in eval_ps}
            for seed in C.SEEDS:
                perm = C.A.rng_for([C.SHUFFLE_RNG_BASE, int(seed), int(rotation)]).permutation(n_anchor)
                Q_s = Q[perm]
                mx_s, mq_s, S_s = C.compute_moments(X, Q_s)
                if np.max(np.abs(mq_s - mq)) > 1e-14:
                    raise RuntimeError("SHUFFLE did not preserve teacher marginals")
                M_s = S_s + np.outer(mq_s, mx_s)
                fit = C.fit_moment_gauge(X, M_s, mq_s, lam=C.CONST_LAMBDA)
                if not fit["converged"]:
                    all_new_converged = False
                max_new_grad = max(max_new_grad, fit["grad_inf_norm"])
                key_id = f"{cond}__{trep}__SHUFFLE__s{seed}"
                saved_models[f"W__{key_id}"] = fit["W"]
                saved_models[f"b__{key_id}"] = fit["b"]
                for p in eval_ps:
                    shuf_by_p[p].append(
                        C.compute_eval_metrics(labels_eval[p], eval_imu[p] @ fit["W"].T + fit["b"][None, :])
                    )
                fit_stats.append({
                    "condition_key": cond, "teacher_representation": trep, "arm": "SHUFFLE",
                    "seed": int(seed), "reused_r2a": False, "fit_id": key_id,
                    "n_anchor_rows": n_anchor, "n_u_rows": int(U.shape[0]),
                    "lambda": C.CONST_LAMBDA, "min_mq": float(np.min(mq_s)),
                    "converged": fit["converged"], "objective": fit["objective"],
                    "grad_inf_norm": fit["grad_inf_norm"],
                    "marginal_residual_inf": fit["marginal_residual_inf"],
                    "W_fro_norm": fit["W_fro_norm"], "W_spectral_norm": fit["W_spectral_norm"],
                    "b_inf_norm": fit["b_inf_norm"],
                    "newton_iterations": fit["newton_iterations"],
                    "lbfgs_nit": fit["lbfgs_nit"],
                    "newton_status": fit["newton_status"],
                })
            shuf_mean_by_p = {p: _mean_metrics(shuf_by_p[p]) for p in eval_ps}
            cells.append({
                "condition_key": cond, "teacher_representation": trep, "student_representation": C.STUDENT,
                "arm": "SHUFFLE", "metrics_by_participant": shuf_mean_by_p,
                "per_seed_metrics_by_participant": {
                    p: [{m_k: r[m_k] for m_k in C.METRICS} for r in shuf_by_p[p]] for p in eval_ps
                },
            })

    r2a_models.close()
    p1br_models.close()

    model_path = os.path.join(out_dir, "models", f"rot{rotation}.npz")
    np.savez_compressed(model_path, **saved_models)
    result = {
        "schema": "pbr2b-real-rotation-v1",
        "rotation": rotation,
        "protocol_sha256": proto_sha,
        "numerical_environment": C.numerical_environment(),
        "roles": roles,
        "u_pool": {"participants": imu_only_ps, "row_counts": U_counts, "total_rows": int(U.shape[0])},
        "models_file": f"models/rot{rotation}.npz",
        "models_sha256": C.sha256_file(model_path),
        "checks": {
            "max_P_parity_grad": float(max_P_parity_grad),
            "max_P_parity_obj": float(max_P_parity_obj),
            "all_new_converged": bool(all_new_converged),
            "max_new_grad": float(max_new_grad),
            "n_fit_records": len(fit_stats),
            "n_cells": len(cells),
        },
        "fit_stats": fit_stats,
        "cells": cells,
        "runtime": {
            "wall_s": time.perf_counter() - t0,
            "cpu_s": time.process_time() - c0,
            "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
        },
    }
    C.save_json_atomic(out_json, result)
    print(
        f"PBR2B_REAL_DONE rotation={rotation} cells={len(cells)} all_conv={all_new_converged} "
        f"max_grad={max_new_grad:.2e} P_obj={max_P_parity_obj:.2e} wall={result['runtime']['wall_s']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
