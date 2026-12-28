#!/usr/bin/env python3
"""PB-R2C Task 3 — Adaptive borrowing feasibility (no model training).

For alpha in [0, 1], support has masses (1-alpha)/n on paired X and alpha/N on
unpaired U, with target M_alpha = S + mq * mu_alpha^T, mu_alpha = (1-alpha)mx + alpha*mu.

Computes:
  1. Synthetic primal/dual borrowing LP validation (small problem).
  2. Exact affine dual upper bounds alpha_ub(W, b) = -D_P / (D_SS - D_P) whenever
     D_SS > 0 (since D_P <= 0 by feasibility of P), across ALL 136 cells
     (17 rotations x 4 budgets x 2 teachers) using existing PB-R2B fitted models.
  3. Exact sparse primal LP pilot on predeclared rotation 0, native teacher,
     10m_uniform (preceded by a quick scaling probe on N_u = 500, 1000, 2000).
     Reports exact primal residual and dual bound if solved; documents scaling
     otherwise. No approximate feasibility substituted as exact.
"""
from __future__ import annotations

import csv
import hashlib
import os
import resource
import sys
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbr2c_common as C  # noqa: E402
import pbr2b_common as B  # noqa: E402


def _solve_borrowing_lp(X: np.ndarray, Q_witness: np.ndarray, U: np.ndarray, S: np.ndarray, mq: np.ndarray, mx: np.ndarray, mu: np.ndarray, time_limit: float = 180.0):
    """Maximize alpha in [0, 1] subject to scaled nonnegative simplex/moment constraints.

    Variables:
      s_{ik} >= 0 for i=0..n-1, k=0..K-1 (mass on paired row i, class k)
      t_{jk} >= 0 for j=0..N-1, k=0..K-1 (mass on unpaired row j, class k)
      alpha  in [0, 1]
    Constraints:
      sum_k s_{ik} + alpha/n = 1/n                       (n rows)
      sum_k t_{jk} - alpha/N = 0                         (N rows)
      sum_i s_{ik} + sum_j t_{jk} = mq_k                 (K-1 rows; last redundant)
      sum_i s_{ik} x_{il} + sum_j t_{jk} u_{jl} - alpha * mq_k * (mu_l - mx_l) = S_{kl} + mq_k * mx_l  (K*d rows)
    """
    t0 = time.perf_counter()
    n, d = X.shape
    N = U.shape[0]
    K = mq.shape[0]
    idx_alpha = (n + N) * K
    n_var = idx_alpha + 1
    n_eq = n + N + (K - 1) + K * d

    # Vectorized sparse construction (fast even for N=15,000, K=19, d=16!)
    row_blocks = []
    col_blocks = []
    val_blocks = []
    b_eq = np.zeros(n_eq, dtype=np.float64)

    # 1. Paired row sums: sum_k s_{ik} + (1/n) * alpha = 1/n
    r_i = np.repeat(np.arange(n, dtype=np.int32), K)
    c_i = np.arange(n * K, dtype=np.int32)
    row_blocks.extend([r_i, np.arange(n, dtype=np.int32)])
    col_blocks.extend([c_i, np.full(n, idx_alpha, dtype=np.int32)])
    val_blocks.extend([np.ones(n * K, dtype=np.float64), np.full(n, 1.0 / float(n), dtype=np.float64)])
    b_eq[:n] = 1.0 / float(n)

    # 2. Unpaired row sums: sum_k t_{jk} - (1/N) * alpha = 0
    off_u_eq = n
    off_u_var = n * K
    r_j = np.repeat(np.arange(off_u_eq, off_u_eq + N, dtype=np.int32), K)
    c_j = np.arange(off_u_var, off_u_var + N * K, dtype=np.int32)
    row_blocks.extend([r_j, np.arange(off_u_eq, off_u_eq + N, dtype=np.int32)])
    col_blocks.extend([c_j, np.full(N, idx_alpha, dtype=np.int32)])
    val_blocks.extend([np.ones(N * K, dtype=np.float64), np.full(N, -1.0 / float(N), dtype=np.float64)])
    # b_eq[n:n+N] already 0

    # 3. Class marginals (K-1 rows): sum_i s_{ik} + sum_j t_{jk} = mq_k
    off_m_eq = n + N
    for k in range(K - 1):
        eq_r = off_m_eq + k
        cs_x = np.arange(k, n * K, K, dtype=np.int32)
        cs_u = off_u_var + np.arange(k, N * K, K, dtype=np.int32)
        row_blocks.extend([np.full(n, eq_r, dtype=np.int32), np.full(N, eq_r, dtype=np.int32)])
        col_blocks.extend([cs_x, cs_u])
        val_blocks.extend([np.ones(n, dtype=np.float64), np.ones(N, dtype=np.float64)])
        b_eq[eq_r] = float(mq[k])

    # 4. Feature moments (K*d rows)
    off_f_eq = n + N + (K - 1)
    dmu = mu - mx
    M_p = S + np.outer(mq, mx)
    for k in range(K):
        cs_x = np.arange(k, n * K, K, dtype=np.int32)
        cs_u = off_u_var + np.arange(k, N * K, K, dtype=np.int32)
        for l in range(d):
            eq_r = off_f_eq + k * d + l
            row_blocks.extend([
                np.full(n, eq_r, dtype=np.int32),
                np.full(N, eq_r, dtype=np.int32),
                np.array([eq_r], dtype=np.int32),
            ])
            col_blocks.extend([cs_x, cs_u, np.array([idx_alpha], dtype=np.int32)])
            val_blocks.extend([X[:, l], U[:, l], np.array([-float(mq[k] * dmu[l])], dtype=np.float64)])
            b_eq[eq_r] = float(M_p[k, l])

    rows_all = np.concatenate(row_blocks)
    cols_all = np.concatenate(col_blocks)
    vals_all = np.concatenate(val_blocks)
    A_eq = csc_matrix((vals_all, (rows_all, cols_all)), shape=(n_eq, n_var))
    nnz = int(A_eq.nnz)
    build_s = time.perf_counter() - t0

    # Verify alpha=0 witness directly
    x0 = np.zeros(n_var, dtype=np.float64)
    x0[:n * K] = (Q_witness / float(n)).reshape(-1)
    alpha0_resid = float(np.max(np.abs(A_eq @ x0 - b_eq)))

    # Minimize -alpha
    c = np.zeros(n_var, dtype=np.float64)
    c[idx_alpha] = -1.0
    bounds = [(0.0, None)] * idx_alpha + [(0.0, 1.0)]
    ts = time.perf_counter()
    res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs", options={"time_limit": float(time_limit)})
    solve_s = time.perf_counter() - ts

    out = {
        "n_paired": int(n), "N_unpaired": int(N), "K": int(K), "d": int(d),
        "n_vars": int(n_var), "n_eq": int(n_eq), "nnz": nnz,
        "build_s": float(build_s), "solve_s": float(solve_s),
        "alpha0_witness_max_resid": alpha0_resid,
        "success": bool(res.success),
        "status": int(res.status),
        "message": str(res.message),
    }
    if res.x is not None:
        alpha_star = float(res.x[idx_alpha])
        primal_resid = float(np.max(np.abs(A_eq @ res.x - b_eq)))
        min_var = float(np.min(res.x))
        out.update({
            "alpha_max": alpha_star,
            "primal_max_eq_resid": primal_resid,
            "primal_min_var": min_var,
        })
        if hasattr(res, "eqlin") and res.eqlin is not None and res.eqlin.marginals is not None:
            # Dual check: A_eq^T y <= c (wait scipy signs vary; compute best feasible dual margin)
            y = np.asarray(res.eqlin.marginals, dtype=np.float64)
            out["dual_obj_raw"] = float(np.dot(b_eq, y))
    return out


def _synthetic_borrowing_test():
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261242])))
    n, N, d, K = 20, 35, 3, 5
    X = rng.normal(0.0, 1.0, size=(n, d))
    U = rng.normal(0.8, 0.5, size=(N, d))  # shifted/tighter support so SS is likely infeasible
    Q = C.softmax_np(rng.normal(0.0, 2.0, size=(n, K)))
    mx, mq, S = B.compute_moments(X, Q)
    mu = np.mean(U, axis=0)
    lp = _solve_borrowing_lp(X, Q, U, S, mq, mx, mu, time_limit=30.0)
    # Cross-check with affine dual bound from fitted SS model
    M_ss = S + np.outer(mq, mu)
    fit_ss = B.fit_moment_gauge(U, M_ss, mq, lam=C.CONST_LAMBDA)
    M_p = S + np.outer(mq, mx)
    dp = C.compute_certificate(fit_ss["W"], fit_ss["b"], X, np.full(n, 1.0 / n), M_p, mq)["D_direct"]
    dss = C.compute_certificate(fit_ss["W"], fit_ss["b"], U, np.full(N, 1.0 / N), M_ss, mq)["D_direct"]
    alpha_ub = (-dp / (dss - dp)) if dss > 0.0 else 1.0
    return {
        "lp": lp,
        "dual_D_P": float(dp),
        "dual_D_SS": float(dss),
        "alpha_ub_from_ss_fit": float(alpha_ub),
        "dual_bound_valid": bool(lp.get("success") and lp["alpha_max"] <= alpha_ub + 1e-7),
    }


def main():
    t0 = time.perf_counter()
    c0 = time.process_time()
    C.verify_protocol(check_env=True)

    # 1. Synthetic borrowing LP validation
    syn = _synthetic_borrowing_test()

    # 2. Affine dual upper bounds alpha_ub across ALL 136 cells using existing R2B models
    bound_rows = []
    rot0_pilot_data = None

    for rotation in range(C.N_ROTATIONS):
        roles = C.A.rotation_roles(rotation)
        imu_only_ps = list(roles["imu_only"])
        anchors = list(roles["paired_anchor"])

        imu_pool_raw = [np.asarray(np.load(C.A.feature_path(p, "inertial"), allow_pickle=False)[::2, :], dtype=np.float64) for p in imu_only_ps]
        pre_imu = C.PR.fit_modality_preprocessor(imu_pool_raw, pca_dim=16)
        del imu_pool_raw
        vid_pool_raw = [np.asarray(np.load(C.A.feature_path(p, "visual"), allow_pickle=False)[::2, :], dtype=np.float64) for p in roles["video_labeled"]]
        pre_vid = C.PR.fit_modality_preprocessor(vid_pool_raw, pca_dim=32)
        del vid_pool_raw

        U = np.concatenate([C.E.B.transform_student_pca16(pre_imu, C.BW.load_sampled_native(pre_imu, p, "inertial", None)) for p in imu_only_ps], axis=0)
        N_u = U.shape[0]
        mu_u = np.mean(U, axis=0)
        a_U = np.full(N_u, 1.0 / float(N_u), dtype=np.float64)

        p1cr_rot = C.load_json(os.path.join(C.PBR1CR_PRIVATE, "rotations", f"rot{rotation}.json"))
        tm = np.load(os.path.join(C.PBR1C_PRIVATE, "teachers", f"rot{rotation}.npz"))
        teacher_maps = {rep: (np.asarray(tm[f"W__{rep}"], dtype=np.float64), np.asarray(tm[f"b__{rep}"], dtype=np.float64)) for rep in C.TEACHERS}
        tm.close()

        m = C.load_json(os.path.join(C.PBR1A_PRIVATE, "manifests", f"rot{rotation}_seed42.json"))
        r2b_npz = np.load(os.path.join(C.PBR2B_PRIVATE, "real", "models", f"rot{rotation}.npz"))
        r2a_reg = C.load_json(os.path.join(C.PBR2A_PRIVATE, "reg", f"rot{rotation}.json"))
        r2a_npz = np.load(os.path.join(C.PBR2A_PRIVATE, "reg", "models", f"rot{rotation}.npz"))
        p1br_npz = np.load(os.path.join(C.PBR1BR_PRIVATE, "models", f"rot{rotation}.npz"))

        for cond in C.CONDITIONS:
            rows_by_p = C.A.manifest_selected_rows(m, cond)
            imu_anchor = {p: C.BW.load_sampled_native(pre_imu, p, "inertial", rows_by_p[p]) for p in anchors}
            vid_anchor = {p: C.BW.load_sampled_native(pre_vid, p, "visual", rows_by_p[p]) for p in anchors}
            X = np.concatenate([C.E.B.transform_student_pca16(pre_imu, imu_anchor[p]) for p in anchors], axis=0)
            n_x = X.shape[0]
            a_X = np.full(n_x, 1.0 / float(n_x), dtype=np.float64)

            for trep in C.TEACHERS:
                Z_vid = np.concatenate([C.E.B.transform_teacher_rep(pre_vid, vid_anchor[p], trep) for p in anchors], axis=0)
                Wt, bt = teacher_maps[trep]
                Q = C.softmax_np(Z_vid @ Wt.T + bt[None, :])
                mx, mq, S = B.compute_moments(X, Q)
                M_P = S + np.outer(mq, mx)
                M_SS = S + np.outer(mq, mu_u)

                if rotation == 0 and cond == "10m_uniform" and trep == "native":
                    rot0_pilot_data = (X.copy(), Q.copy(), U.copy(), S.copy(), mq.copy(), mx.copy(), mu_u.copy())

                # Evaluate affine separating bound from all existing models in this cell
                models = []
                fid_P = r2a_reg["fit_records"][f"{cond}|{trep}|pca16|original"]["fit_id"]
                src_P = p1br_npz if cond == "10m_uniform" else r2a_npz
                models.append(("P", np.asarray(src_P[f"W__{fid_P}"], dtype=np.float64), np.asarray(src_P[f"b__{fid_P}"], dtype=np.float64)))
                for arm in ("SS", "MIX", "SHRINK", "RANK"):
                    kid = f"{cond}__{trep}__{arm}"
                    models.append((arm, np.asarray(r2b_npz[f"W__{kid}"], dtype=np.float64), np.asarray(r2b_npz[f"b__{kid}"], dtype=np.float64)))

                best_ub = 1.0
                best_arm = "none_certified"
                per_arm = {}
                for arm_name, W, b in models:
                    dp = C.compute_certificate(W, b, X, a_X, M_P, mq)["D_direct"]
                    dss = C.compute_certificate(W, b, U, a_U, M_SS, mq)["D_direct"]
                    if dss > 0.0 and dp <= 0.0:
                        ub = float(-dp / (dss - dp))
                    elif dss > 0.0 and dp > 0.0:
                        ub = 0.0
                    else:
                        ub = 1.0
                    per_arm[arm_name] = {"D_P": float(dp), "D_SS": float(dss), "alpha_ub": ub}
                    if ub < best_ub:
                        best_ub = ub
                        best_arm = arm_name

                bound_rows.append({
                    "rotation": rotation,
                    "condition_key": cond,
                    "teacher_representation": trep,
                    "n_paired": int(n_x),
                    "N_unpaired": int(N_u),
                    "alpha_ub_min": float(best_ub),
                    "tightest_arm": best_arm,
                    "per_arm": per_arm,
                })

        r2b_npz.close()
        r2a_npz.close()
        p1br_npz.close()

    # Save CSV summary across 8 (condition, teacher) groups
    summary_by_ct = []
    csv_path = os.path.join(C.PUBLIC_ROOT, "CMJ_PBR2C_BORROWING_BOUNDS_TABLE.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "condition", "teacher", "n_rotations",
            "alpha_ub_mean", "alpha_ub_median", "alpha_ub_min", "alpha_ub_max",
            "n_certified_lt_1", "n_certified_lt_0_5",
        ])
        for cond in C.CONDITIONS:
            for trep in C.TEACHERS:
                sub = [r["alpha_ub_min"] for r in bound_rows if r["condition_key"] == cond and r["teacher_representation"] == trep]
                row = {
                    "condition_key": cond, "teacher_representation": trep,
                    "n_rotations": len(sub),
                    "alpha_ub_mean": float(np.mean(sub)),
                    "alpha_ub_median": float(np.median(sub)),
                    "alpha_ub_min": float(np.min(sub)),
                    "alpha_ub_max": float(np.max(sub)),
                    "n_certified_lt_1": int(sum(1 for x in sub if x < 1.0 - 1e-12)),
                    "n_certified_lt_0_5": int(sum(1 for x in sub if x < 0.5)),
                }
                summary_by_ct.append(row)
                w.writerow([
                    cond, trep, row["n_rotations"],
                    f"{row['alpha_ub_mean']:.4f}", f"{row['alpha_ub_median']:.4f}",
                    f"{row['alpha_ub_min']:.4f}", f"{row['alpha_ub_max']:.4f}",
                    row["n_certified_lt_1"], row["n_certified_lt_0_5"],
                ])

    # 3. Scaling probe + exact sparse LP pilot on predeclared rot0 native 10m_uniform
    Xp, Qp, Up, Sp, mqp, mxp, mup = rot0_pilot_data
    rng_s = np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261243])))
    scaling_probe = []
    for n_sub in (300, 600):
        idx_sub = np.sort(rng_s.choice(Up.shape[0], size=n_sub, replace=False))
        U_sub = Up[idx_sub]
        mu_sub = np.mean(U_sub, axis=0)
        res_sub = _solve_borrowing_lp(Xp, Qp, U_sub, Sp, mqp, mxp, mu_sub, time_limit=60.0)
        res_sub["note"] = "scaling_probe_only_not_full_support"
        scaling_probe.append(res_sub)

    # Full rot0 native 10m exact sparse LP pilot (time limit 600s, single CPU)
    pilot_full = _solve_borrowing_lp(Xp, Qp, Up, Sp, mqp, mxp, mup, time_limit=600.0)
    rot0_ub = [r["alpha_ub_min"] for r in bound_rows if r["rotation"] == 0 and r["condition_key"] == "10m_uniform" and r["teacher_representation"] == "native"][0]
    pilot_full["affine_dual_alpha_ub"] = float(rot0_ub)
    if pilot_full.get("success"):
        pilot_full["consistent_with_dual_ub"] = bool(pilot_full["alpha_max"] <= rot0_ub + 1e-7)

    C.save_json_atomic(os.path.join(C.PBR2C_PRIVATE, "task3_all_cell_bounds.json"), {"rows": bound_rows})
    out = {
        "schema": "pbr2c-task3-borrowing-v1",
        "exploratory": True,
        "synthetic_validation": syn,
        "summary_by_cell_group": summary_by_ct,
        "rot0_native_10m_scaling_probe": scaling_probe,
        "rot0_native_10m_exact_lp_pilot": pilot_full,
        "runtime": {
            "wall_s": time.perf_counter() - t0,
            "cpu_s": time.process_time() - c0,
            "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
        },
    }
    C.save_json_atomic(os.path.join(C.PUBLIC_ROOT, "CMJ_PBR2C_TASK3_BORROWING.json"), out)
    print(
        f"PBR2C_TASK3_DONE syn_ok={syn['dual_bound_valid']} pilot_success={pilot_full['success']} "
        f"pilot_alpha={pilot_full.get('alpha_max')} ub={rot0_ub:.4f} wall={out['runtime']['wall_s']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
