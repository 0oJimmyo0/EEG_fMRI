#!/usr/bin/env python3
"""PB-R2D-R2 Item 2 — Bounded targeted refinement of ONE unresolved PB-R2D-R projection.

Preserves exact unregularized quadratic objective and frozen strict tolerances.
Extends smooth-dual continuation down to tau=5e-12 with tighter L-BFGS-B
(maxiter=2500, maxcor=80, gtol=1e-14), retaining best strictly feasible primal
coupling minus strongest valid dual lower bound across ALL stages.

No tolerance relaxation, no entropy penalty, no support subsampling, no clipping.
Recomputes BARY/BARY-MIX only if objective or feasibility strictly improves.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import resource
import sys
import time

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PUBLIC_ROOT = os.path.join(REPO_ROOT, "acmmm", "paper_b")
for _p in (
    os.path.join(PUBLIC_ROOT, "pbr2dr"),
    os.path.join(PUBLIC_ROOT, "pbr2d"),
    os.path.join(PUBLIC_ROOT, "pbr2c"),
    os.path.join(PUBLIC_ROOT, "pbr2b"),
    os.path.join(PUBLIC_ROOT, "pbr2a"),
    os.path.join(PUBLIC_ROOT, "pbr1e"),
    os.path.join(PUBLIC_ROOT, "pbr1d"),
    os.path.join(PUBLIC_ROOT, "pbr1cr"),
    os.path.join(PUBLIC_ROOT, "pbr1c"),
    os.path.join(PUBLIC_ROOT, "pbr1br"),
    os.path.join(PUBLIC_ROOT, "pbr1b"),
    os.path.join(PUBLIC_ROOT, "pbr1a"),
    HERE,
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pbr2dr_common as DR  # noqa: E402
import pbr2b_common as B  # noqa: E402


def _refine_projection(U: np.ndarray, mq: np.ndarray, S_cross: np.ndarray, a: np.ndarray):
    t0 = time.perf_counter()
    N, d = U.shape
    K = mq.shape[0]
    active_idx = np.flatnonzero(mq > 0.0)
    mq_act = mq[active_idx].copy()
    mq_act = mq_act / float(np.sum(mq_act))
    K_act = active_idx.size
    mu_u = a @ U
    C_tgt = mu_u[None, :] + S_cross[active_idx, :] / mq_act[:, None]
    dim_v = K_act * d
    kk = K_act - 1
    u_scale = max(1.0, float(np.std(U)))

    def dual_smooth_neg(theta, tau):
        V = theta[:dim_v].reshape(K_act, d)
        psi = np.concatenate([theta[dim_v:], np.zeros(1, dtype=np.float64)])
        M = 2.0 * (V @ U.T) - psi[:, None]
        m = np.min(M, axis=0, keepdims=True)
        e = np.exp(-(M - m) / tau)
        s = np.sum(e, axis=0, keepdims=True)
        softmin = m[0] - tau * np.log(s[0])
        P = e / s
        val = (
            -np.sum(mq_act * np.sum(V * V, axis=1))
            - 2.0 * np.sum(mq_act * np.sum(V * C_tgt, axis=1))
            + np.dot(psi, mq_act)
            + np.dot(a, softmin)
        )
        gV = -2.0 * mq_act[:, None] * (V + C_tgt) + 2.0 * ((P * a[None, :]) @ U)
        gpsi = mq_act - (P @ a)
        return -float(val), -np.concatenate([gV.reshape(-1), gpsi[:kk]])

    def exact_dual_val(V, psi):
        M = 2.0 * (V @ U.T) - psi[:, None]
        val = (
            -np.sum(mq_act * np.sum(V * V, axis=1))
            - 2.0 * np.sum(mq_act * np.sum(V * C_tgt, axis=1))
            + np.dot(psi, mq_act)
            + np.dot(a, np.min(M, axis=0))
        )
        return float(val), M

    theta = np.zeros(dim_v + kk, dtype=np.float64)
    best_dual_lb = -float("inf")
    best_primal_obj = float("inf")
    best_pi = None
    best_R = None
    best_rec = None
    best_chk = None
    best_tau = None
    stage_count = 0

    taus = [u_scale * t for t in (1.0, 2e-1, 5e-2, 1e-2, 2e-3, 5e-4, 1e-4, 2e-5, 5e-6, 1e-6, 2e-7, 5e-8, 1e-8, 2e-9, 5e-10, 1e-10, 2e-11, 5e-12)]
    for tau in taus:
        stage_count += 1
        res = minimize(
            dual_smooth_neg,
            theta,
            args=(tau,),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 2500, "ftol": 0.0, "gtol": 1e-14, "maxcor": 80},
        )
        theta = np.asarray(res.x, dtype=np.float64)
        V_cur = theta[:dim_v].reshape(K_act, d)
        psi_cur = np.concatenate([theta[dim_v:], np.zeros(1, dtype=np.float64)])
        d_val, M_cur = exact_dual_val(V_cur, psi_cur)
        if d_val > best_dual_lb:
            best_dual_lb = d_val

        # Track best strictly feasible primal across tightening stages
        if (tau / u_scale) <= 2e-8 or tau == taus[-1]:
            mn_c = np.min(M_cur, axis=0, keepdims=True)
            logK = -(M_cur - mn_c) / tau
            pi_act, _ = DR._log_ipfp_balance(logK, mq_act, a, max_iter=40000, tol=1e-12)
            u_bar = (pi_act @ U) / mq_act[:, None]
            diff = u_bar - C_tgt
            obj = float(np.sum(mq_act * np.sum(diff * diff, axis=1)))
            pi_full = np.zeros((K, N), dtype=np.float64)
            pi_full[active_idx, :] = pi_act
            R_NK = (pi_full / a[None, :]).T
            row_r = float(np.max(np.abs(np.sum(pi_full, axis=1) - mq)))
            col_r = float(np.max(np.abs(np.sum(pi_full, axis=0) - a)))
            rr_r = float(np.max(np.abs(np.sum(R_NK, axis=1) - 1.0)))
            min_p = float(np.min(pi_full))
            feas_ok = (row_r <= DR.QUAL_FEAS_TOL and col_r <= DR.QUAL_FEAS_TOL and rr_r <= DR.QUAL_FEAS_TOL and min_p >= -DR.QUAL_FEAS_TOL)
            if feas_ok and obj < best_primal_obj:
                best_primal_obj = obj
                best_pi = pi_full
                best_R = R_NK
                best_tau = float(tau)
                best_rec = {
                    "obj_final": obj,
                    "min_pi": min_p,
                    "row_marginal_max_resid": row_r,
                    "col_marginal_max_resid": col_r,
                    "R_row_sum_max_resid": rr_r,
                }
            if best_rec is not None:
                gap_s = float(best_rec["obj_final"] - best_dual_lb)
                best_rec["gap_dual_signed"] = gap_s
                best_rec["best_dual_lb"] = float(best_dual_lb)
                best_rec["rel_gap"] = float(gap_s / max(best_rec["obj_final"], 1e-8))
                best_chk = DR.check_projection_strict(best_rec)
                if best_chk["qualified"]:
                    break

    # Final update of signed gap against strongest dual bound across ALL stages
    gap_s = float(best_rec["obj_final"] - best_dual_lb)
    best_rec["gap_dual_signed"] = gap_s
    best_rec["best_dual_lb"] = float(best_dual_lb)
    best_rec["rel_gap"] = float(gap_s / max(best_rec["obj_final"], 1e-8))
    best_chk = DR.check_projection_strict(best_rec)
    # Weighted centroid error upper bound accounting for feasibility residual:
    # ||u_bar(pi) - u_bar(pi*)||_mq <= sqrt(max(0, gap_s)) + row_resid * ||U||_inf
    u_inf = float(np.max(np.linalg.norm(U, axis=1)))
    centroid_err_ub = math.sqrt(max(0.0, gap_s)) + float(best_rec["row_marginal_max_resid"]) * u_inf
    return {
        "R": best_R,
        "rec": best_rec,
        "checks": best_chk,
        "qualified": bool(best_chk["qualified"]),
        "tau_best": best_tau,
        "stages_run": stage_count,
        "weighted_centroid_err_ub": centroid_err_ub,
        "wall_s": float(time.perf_counter() - t0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotation", type=int, required=True)
    ap.add_argument("--condition", type=str, required=True)
    ap.add_argument("--teacher", type=str, required=True)
    args = ap.parse_args()
    rotation = int(args.rotation)
    cond = args.condition
    trep = args.teacher

    out_dir = os.path.join(DR.PAPER_B_PRIVATE, "pbr2dr2", "cells")
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, f"rot{rotation}__{cond}__{trep}.json")
    out_npz = os.path.join(out_dir, f"rot{rotation}__{cond}__{trep}.npz")

    roles = DR.A.rotation_roles(rotation)
    imu_only_ps = list(roles["imu_only"])
    anchors = list(roles["paired_anchor"])
    eval_ps = list(roles["eval"])
    annotations = DR.A.load_annotations()
    labels_eval = {p: DR.A.midpoint_labels(p, annotations) for p in eval_ps}

    imu_pool = [np.asarray(np.load(DR.A.feature_path(p, "inertial"), allow_pickle=False)[::2, :], dtype=np.float64) for p in imu_only_ps]
    pre_imu = DR.PR.fit_modality_preprocessor(imu_pool, pca_dim=16)
    vid_pool = [np.asarray(np.load(DR.A.feature_path(p, "visual"), allow_pickle=False)[::2, :], dtype=np.float64) for p in roles["video_labeled"]]
    pre_vid = DR.PR.fit_modality_preprocessor(vid_pool, pca_dim=32)
    U = np.concatenate([DR.E.B.transform_student_pca16(pre_imu, DR.BW.load_sampled_native(pre_imu, p, "inertial", None)) for p in imu_only_ps], axis=0)
    N_u = U.shape[0]; a_U = np.full(N_u, 1.0 / float(N_u), dtype=np.float64); mu_u = np.mean(U, axis=0)
    eval_imu = {p: DR.E.B.transform_student_pca16(pre_imu, DR.BW.load_sampled_native(pre_imu, p, "inertial", None)) for p in eval_ps}

    tm = np.load(os.path.join(DR.PBR1C_PRIVATE, "teachers", f"rot{rotation}.npz"))
    Wt = np.asarray(tm[f"W__{trep}"], dtype=np.float64); bt = np.asarray(tm[f"b__{trep}"], dtype=np.float64); tm.close()
    m = DR.load_json(os.path.join(DR.PBR1A_PRIVATE, "manifests", f"rot{rotation}_seed42.json"))
    rows_by_p = DR.A.manifest_selected_rows(m, cond)
    X = np.concatenate([DR.E.B.transform_student_pca16(pre_imu, DR.BW.load_sampled_native(pre_imu, p, "inertial", rows_by_p[p])) for p in anchors], axis=0)
    Zv = np.concatenate([DR.E.B.transform_teacher_rep(pre_vid, DR.BW.load_sampled_native(pre_vid, p, "visual", rows_by_p[p]), trep) for p in anchors], axis=0)
    Q = B.softmax_np(Zv @ Wt.T + bt[None, :])
    mx, mq, S = B.compute_moments(X, Q)
    M_P = S + np.outer(mq, mx)

    # Compare against historical PB-R2D-R cell
    r2dr_obj = DR.load_json(os.path.join(DR.PBR2DR_PRIVATE, "real", f"rot{rotation}.json"))
    old_pr = [p for p in r2dr_obj["projections"] if p["condition_key"] == cond and p["teacher_representation"] == trep][0]
    old_gap = float(old_pr["gap_dual_signed"])

    sol = _refine_projection(U, mq, S, a_U)
    improved = bool(sol["qualified"] or sol["rec"]["gap_dual_signed"] < old_gap)

    # Recompute BARY/BARY-MIX ONLY if projection improved
    recomputed_models = {}
    metrics_update = None
    if improved:
        R_rep = sol["R"]
        _, mq_r, S_r = B.compute_moments(U, R_rep)
        M_BARY = S_r + np.outer(mq_r, mu_u)
        M_BM = 0.5 * M_P + 0.5 * M_BARY
        metrics_update = {}
        for arm_name, Z1, M_arm, mq_arm, Z2, wm in (
            ("BARY", U, M_BARY, mq_r, None, 1.0),
            ("BARY-MIX", X, M_BM, 0.5 * (mq + mq_r), U, 0.5),
        ):
            fit = B.fit_moment_gauge(Z1, M_arm, mq_arm, lam=DR.CONST_LAMBDA, Z_norm2=Z2, w_mix=wm)
            recomputed_models[f"W__{arm_name}"] = fit["W"]
            recomputed_models[f"b__{arm_name}"] = fit["b"]
            metrics_update[arm_name] = {
                "grad_inf": fit["grad_inf_norm"],
                "converged": fit["converged"],
                "metrics_by_participant": {
                    p: DR.eval_student_metrics(labels_eval[p], eval_imu[p] @ fit["W"].T + fit["b"][None, :]) for p in eval_ps
                },
            }
        np.savez_compressed(out_npz, R=R_rep, mq=mq, S_repaired=S_r, **recomputed_models)

    res = {
        "rotation": rotation, "condition_key": cond, "teacher_representation": trep,
        "old_gap_dual_signed": old_gap, "old_obj_final": float(old_pr["obj_final"]),
        "new_rec": sol["rec"], "checks": sol["checks"], "qualified": sol["qualified"],
        "improved": improved, "weighted_centroid_err_ub": sol["weighted_centroid_err_ub"],
        "stages_run": sol["stages_run"], "tau_best": sol["tau_best"],
        "metrics_update": metrics_update,
        "wall_s": sol["wall_s"],
        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
    }
    DR.save_json_atomic(out_json, res)
    print(
        f"PBR2DR2_REFINE rot={rotation} {cond} {trep} qual={sol['qualified']} "
        f"old_gap={old_gap:.2e} -> new_gap={sol['rec']['gap_dual_signed']:.2e} "
        f"R={sol['rec']['R_row_sum_max_resid']:.1e} improved={improved} wall={sol['wall_s']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
