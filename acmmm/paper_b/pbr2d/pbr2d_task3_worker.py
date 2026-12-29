#!/usr/bin/env python3
"""PB-R2D Task 3 — Real-data constructive comparison worker (per rotation).

WEAR development only; inherited 17 rotations, original uncorrected native and
pca16_standardized teachers, pca16 IMU student, uniform 3m/10m budgets,
fixed lambda = 1/600. Reuses verified P/SS/MIX models with parity checks.

New arms:
  - BARY: projected independent-support soft distillation (R_jk = pi_kj / a_j).
  - BARY-MIX: 0.5 paired CE + 0.5 BARY CE, regularizer once.
  - NULL-MIX: 0.5 paired CE + 0.5 independent CE with every independent target
              equal to mq, regularizer once.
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
import pbr2d_common as C  # noqa: E402
import pbr2b_common as B  # noqa: E402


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

    out_dir = os.path.join(C.PBR2D_PRIVATE, "real")
    os.makedirs(os.path.join(out_dir, "models"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "projections"), exist_ok=True)
    out_json = os.path.join(out_dir, f"rot{rotation}.json")
    if os.path.isfile(out_json):
        old = C.load_json(out_json)
        if old.get("protocol_sha256") == proto_sha and int(old.get("rotation", -1)) == rotation:
            print(f"PBR2D_REAL_SKIP rotation={rotation}", flush=True)
            return

    roles = C.A.rotation_roles(rotation)
    imu_only_ps = list(roles["imu_only"])
    anchors = list(roles["paired_anchor"])
    eval_ps = list(roles["eval"])
    assert set(imu_only_ps).isdisjoint(eval_ps)
    assert set(imu_only_ps).isdisjoint(anchors)
    assert set(anchors).isdisjoint(eval_ps)

    annotations = C.A.load_annotations()
    labels_eval = {p: C.A.midpoint_labels(p, annotations) for p in eval_ps}

    imu_pool_raw = [np.asarray(np.load(C.A.feature_path(p, "inertial"), allow_pickle=False)[::2, :], dtype=np.float64) for p in imu_only_ps]
    pre_imu = C.PR.fit_modality_preprocessor(imu_pool_raw, pca_dim=16)
    del imu_pool_raw
    vid_pool_raw = [np.asarray(np.load(C.A.feature_path(p, "visual"), allow_pickle=False)[::2, :], dtype=np.float64) for p in roles["video_labeled"]]
    pre_vid = C.PR.fit_modality_preprocessor(vid_pool_raw, pca_dim=32)
    del vid_pool_raw

    U = np.concatenate([C.E.B.transform_student_pca16(pre_imu, C.BW.load_sampled_native(pre_imu, p, "inertial", None)) for p in imu_only_ps], axis=0)
    N_u = U.shape[0]
    a_U = np.full(N_u, 1.0 / float(N_u), dtype=np.float64)
    mu_u = np.mean(U, axis=0)
    eval_imu = {p: C.E.B.transform_student_pca16(pre_imu, C.BW.load_sampled_native(pre_imu, p, "inertial", None)) for p in eval_ps}

    p1cr_rot = C.load_json(os.path.join(C.PBR1CR_PRIVATE, "rotations", f"rot{rotation}.json"))
    tm = np.load(os.path.join(C.PBR1C_PRIVATE, "teachers", f"rot{rotation}.npz"))
    teacher_maps = {}
    for rep in C.TEACHERS:
        Wt = np.asarray(tm[f"W__{rep}"], dtype=np.float64)
        bt = np.asarray(tm[f"b__{rep}"], dtype=np.float64)
        assert hashlib.sha256(Wt.tobytes() + bt.tobytes()).hexdigest() == p1cr_rot["pbr1c_teacher_map_hashes"][rep]
        teacher_maps[rep] = (Wt, bt)
    tm.close()

    m = C.load_json(os.path.join(C.PBR1A_PRIVATE, "manifests", f"rot{rotation}_seed42.json"))
    r2b_npz = np.load(os.path.join(C.PBR2B_PRIVATE, "real", "models", f"rot{rotation}.npz"))
    r2a_reg = C.load_json(os.path.join(C.PBR2A_PRIVATE, "reg", f"rot{rotation}.json"))
    r2a_npz = np.load(os.path.join(C.PBR2A_PRIVATE, "reg", "models", f"rot{rotation}.npz"))
    p1br_npz = np.load(os.path.join(C.PBR1BR_PRIVATE, "models", f"rot{rotation}.npz"))

    saved_models = {}
    proj_records = []
    fit_stats = []
    cells = []
    all_proj_ok = True
    all_fits_conv = True

    for cond in C.CONDITIONS:
        rows_by_p = C.A.manifest_selected_rows(m, cond)
        X = np.concatenate([C.E.B.transform_student_pca16(pre_imu, C.BW.load_sampled_native(pre_imu, p, "inertial", rows_by_p[p])) for p in anchors], axis=0)
        n_x = X.shape[0]

        for trep in C.TEACHERS:
            Z_vid = np.concatenate([C.E.B.transform_teacher_rep(pre_vid, C.BW.load_sampled_native(pre_vid, p, "visual", rows_by_p[p]), trep) for p in anchors], axis=0)
            Wt, bt = teacher_maps[trep]
            Q = B.softmax_np(Z_vid @ Wt.T + bt[None, :])
            mx, mq, S = B.compute_moments(X, Q)
            M_P = S + np.outer(mq, mx)
            M_SS = S + np.outer(mq, mu_u)
            M_MIX = 0.5 * M_P + 0.5 * M_SS

            # 1. Exact barycentric projection onto full U support
            sol = C.solve_barycentric_projection(
                U, mq, S, a=a_U,
                max_iter=C.FW_MAX_ITER,
                rel_gap_tol=C.QUAL_REL_GAP_TOL,
                abs_gap_tol=C.QUAL_ABS_GAP_TOL,
                keep_history=False,
            )
            proj_ok = bool(
                sol["converged"]
                and sol["min_pi"] >= -C.QUAL_FEAS_TOL
                and sol["row_marginal_max_resid"] <= C.QUAL_FEAS_TOL
                and sol["col_marginal_max_resid"] <= C.QUAL_FEAS_TOL
            )
            if not proj_ok:
                all_proj_ok = False
            R_rep = sol["R"]  # (N_u, K)
            _, mq_r, S_r = B.compute_moments(U, R_rep)
            M_BARY = S_r + np.outer(mq_r, mu_u)
            # Soft-target equivalence check: M_BARY == (R^T U) / N_u
            M_bary_direct = (R_rep.T @ U) / float(N_u)
            equiv_err = float(np.max(np.abs(M_BARY - M_bary_direct)))
            if equiv_err > 1e-12:
                raise RuntimeError(f"soft-target equivalence failed: {equiv_err:.3e}")

            # Save repaired soft targets (compressed float64 for exact Task 4 audit)
            proj_path = os.path.join(out_dir, "projections", f"rot{rotation}__{cond}__{trep}.npz")
            np.savez_compressed(proj_path, R=R_rep, mq=mq, S_orig=S, S_repaired=S_r)

            proj_records.append({
                "condition_key": cond, "teacher_representation": trep,
                "n_paired": int(n_x), "N_unpaired": int(N_u),
                "qualified": proj_ok,
                "soft_target_equiv_max_err": equiv_err,
                "projections_file": f"projections/rot{rotation}__{cond}__{trep}.npz",
                "projections_sha256": C.sha256_file(proj_path),
                **{k: v for k, v in sol.items() if k not in ("pi", "R", "history")},
            })

            # 2. Reuse verified P, SS, MIX models with strict parity checks
            fid_P = r2a_reg["fit_records"][f"{cond}|{trep}|pca16|original"]["fit_id"]
            src_P = p1br_npz if cond == "10m_uniform" else r2a_npz
            W_P = np.asarray(src_P[f"W__{fid_P}"], dtype=np.float64)
            b_P = np.asarray(src_P[f"b__{fid_P}"], dtype=np.float64)
            W_SS = np.asarray(r2b_npz[f"W__{cond}__{trep}__SS"], dtype=np.float64)
            b_SS = np.asarray(r2b_npz[f"b__{cond}__{trep}__SS"], dtype=np.float64)
            W_MIX = np.asarray(r2b_npz[f"W__{cond}__{trep}__MIX"], dtype=np.float64)
            b_MIX = np.asarray(r2b_npz[f"b__{cond}__{trep}__MIX"], dtype=np.float64)

            for nm, W_, b_, Z1, M_, Z2, wm in (
                ("P", W_P, b_P, X, M_P, None, 1.0),
                ("SS", W_SS, b_SS, U, M_SS, None, 1.0),
                ("MIX", W_MIX, b_MIX, X, M_MIX, U, 0.5),
            ):
                obj_, gW_, gb_, Ep_ = B.moment_obj_grad(W_, b_, Z1, M_, mq, C.CONST_LAMBDA, Z2, wm)
                gmax_ = float(max(np.max(np.abs(gW_)), np.max(np.abs(gb_))))
                if gmax_ > B.SOLVER_GTOL:
                    raise RuntimeError(f"Reused {nm} parity grad failed: {gmax_:.3e}")
                metrics_p = {p: C.eval_student_metrics(labels_eval[p], eval_imu[p] @ W_.T + b_[None, :]) for p in eval_ps}
                fit_stats.append({
                    "condition_key": cond, "teacher_representation": trep, "arm": nm, "reused": True,
                    "objective": float(obj_), "grad_inf_norm": gmax_,
                    "marginal_residual_inf": float(np.max(np.abs(Ep_ - mq))),
                    "W_fro_norm": float(np.linalg.norm(W_, "fro")),
                    "b_inf_norm": float(np.max(np.abs(b_))),
                    "converged": True,
                })
                cells.append({
                    "condition_key": cond, "teacher_representation": trep, "arm": nm,
                    "metrics_by_participant": metrics_p,
                })

            # 3. Fit new arms: BARY, BARY-MIX, NULL-MIX (regularizer once, lambda = 1/600)
            M_BARY_MIX = 0.5 * M_P + 0.5 * M_BARY
            M_NULL = np.outer(mq, mu_u)
            M_NULL_MIX = 0.5 * M_P + 0.5 * M_NULL

            for arm_name, Z1, M_arm, mq_arm, Z2, wm in (
                ("BARY", U, M_BARY, mq_r, None, 1.0),
                ("BARY-MIX", X, M_BARY_MIX, 0.5 * (mq + mq_r), U, 0.5),
                ("NULL-MIX", X, M_NULL_MIX, mq, U, 0.5),
            ):
                fit = B.fit_moment_gauge(Z1, M_arm, mq_arm, lam=C.CONST_LAMBDA, Z_norm2=Z2, w_mix=wm)
                if not fit["converged"]:
                    all_fits_conv = False
                kid = f"{cond}__{trep}__{arm_name}"
                saved_models[f"W__{kid}"] = fit["W"]
                saved_models[f"b__{kid}"] = fit["b"]
                metrics_p = {
                    p: C.eval_student_metrics(labels_eval[p], eval_imu[p] @ fit["W"].T + fit["b"][None, :])
                    for p in eval_ps
                }
                fit_stats.append({
                    "condition_key": cond, "teacher_representation": trep, "arm": arm_name, "reused": False,
                    "objective": fit["objective"], "grad_inf_norm": fit["grad_inf_norm"],
                    "marginal_residual_inf": fit["marginal_residual_inf"],
                    "W_fro_norm": fit["W_fro_norm"], "b_inf_norm": fit["b_inf_norm"],
                    "converged": fit["converged"], "newton_iterations": fit["newton_iterations"],
                })
                cells.append({
                    "condition_key": cond, "teacher_representation": trep, "arm": arm_name,
                    "metrics_by_participant": metrics_p,
                })

    r2b_npz.close()
    r2a_npz.close()
    p1br_npz.close()

    model_path = os.path.join(out_dir, "models", f"rot{rotation}.npz")
    np.savez_compressed(model_path, **saved_models)
    result = {
        "schema": "pbr2d-real-rotation-v1",
        "rotation": rotation,
        "protocol_sha256": proto_sha,
        "numerical_environment": C.numerical_environment(),
        "roles": roles,
        "u_pool": {"participants": imu_only_ps, "total_rows": int(N_u)},
        "models_file": f"models/rot{rotation}.npz",
        "models_sha256": C.sha256_file(model_path),
        "all_projections_qualified": bool(all_proj_ok),
        "all_fits_converged": bool(all_fits_conv),
        "projections": proj_records,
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
        f"PBR2D_REAL_DONE rotation={rotation} proj_ok={all_proj_ok} fits_conv={all_fits_conv} wall={result['runtime']['wall_s']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
