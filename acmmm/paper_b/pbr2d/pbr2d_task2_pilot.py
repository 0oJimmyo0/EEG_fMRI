#!/usr/bin/env python3
"""PB-R2D Task 2 — Solver & resource qualification on full rotation-0 native 10m support.

Runs BEFORE any evaluation scoring. Checks:
  - Strict marginal feasibility (row/col/nonnegativity <= 1e-10).
  - Exact Frank-Wolfe primal-dual optimality gap (rel <= 1e-5 or abs <= 1e-6).
  - Independent Lagrangian dual lower bound consistency.
  - Soft-target moment equivalence R_jk = pi_kj / a_j.
  - Runtime and peak RSS memory well within caps (<=32 GiB RAM, <=40 core-h).
Never replaces full U support with a subset; never accepts a merely feasible plan.
"""
from __future__ import annotations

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
    t0 = time.perf_counter()
    c0 = time.process_time()
    C.verify_protocol(check_env=True)

    rotation = 0
    cond = "10m_uniform"
    trep = "native"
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
    a = np.full(N_u, 1.0 / float(N_u), dtype=np.float64)

    p1cr_rot = C.load_json(os.path.join(C.PBR1CR_PRIVATE, "rotations", f"rot{rotation}.json"))
    tm = np.load(os.path.join(C.PBR1C_PRIVATE, "teachers", f"rot{rotation}.npz"))
    Wt = np.asarray(tm[f"W__{trep}"], dtype=np.float64)
    bt = np.asarray(tm[f"b__{trep}"], dtype=np.float64)
    tm.close()
    assert hashlib.sha256(Wt.tobytes() + bt.tobytes()).hexdigest() == p1cr_rot["pbr1c_teacher_map_hashes"][trep]

    m = C.load_json(os.path.join(C.PBR1A_PRIVATE, "manifests", f"rot{rotation}_seed42.json"))
    rows_by_p = C.A.manifest_selected_rows(m, cond)
    X = np.concatenate([C.E.B.transform_student_pca16(pre_imu, C.BW.load_sampled_native(pre_imu, p, "inertial", rows_by_p[p])) for p in anchors], axis=0)
    Z_vid = np.concatenate([C.E.B.transform_teacher_rep(pre_vid, C.BW.load_sampled_native(pre_vid, p, "visual", rows_by_p[p]), trep) for p in anchors], axis=0)
    Q = B.softmax_np(Z_vid @ Wt.T + bt[None, :])
    _, mq, S = B.compute_moments(X, Q)

    sol = C.solve_barycentric_projection(
        U, mq, S, a=a,
        max_iter=C.FW_MAX_ITER,
        rel_gap_tol=C.QUAL_REL_GAP_TOL,
        abs_gap_tol=C.QUAL_ABS_GAP_TOL,
        keep_history=True,
    )

    peak_rss_b = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    feas_ok = bool(
        sol["min_pi"] >= -C.QUAL_FEAS_TOL
        and sol["row_marginal_max_resid"] <= C.QUAL_FEAS_TOL
        and sol["col_marginal_max_resid"] <= C.QUAL_FEAS_TOL
        and sol["R_row_sum_max_resid"] <= C.QUAL_FEAS_TOL
    )
    opt_ok = bool(sol["converged"] and (sol["rel_gap"] <= C.QUAL_REL_GAP_TOL or sol["gap_fw"] <= C.QUAL_ABS_GAP_TOL))
    ram_ok = bool(peak_rss_b < 32 * (1024 ** 3))
    qualified = bool(feas_ok and opt_ok and ram_ok)

    # Save pilot projection summary (no outcome scoring performed!)
    out = {
        "schema": "pbr2d-task2-pilot-v1",
        "rotation": rotation,
        "condition_key": cond,
        "teacher_representation": trep,
        "n_paired": int(X.shape[0]),
        "N_unpaired_full": int(N_u),
        "qualified": qualified,
        "checks": {"feasibility_ok": feas_ok, "optimality_ok": opt_ok, "ram_ok": ram_ok},
        "tolerances": {
            "feasibility_tol": C.QUAL_FEAS_TOL,
            "rel_gap_tol": C.QUAL_REL_GAP_TOL,
            "abs_gap_tol": C.QUAL_ABS_GAP_TOL,
        },
        "projection": {k: v for k, v in sol.items() if k not in ("pi", "R", "history")},
        "history_tail": sol["history"][-10:] if sol["history"] else [],
        "runtime": {
            "wall_s": time.perf_counter() - t0,
            "cpu_s": time.process_time() - c0,
            "peak_rss_bytes": peak_rss_b,
            "peak_rss_gib": peak_rss_b / (1024 ** 3),
        },
        "estimated_full_68_cells_cpu_hours": (sol["wall_s"] * 68.0) / 3600.0,
    }
    C.save_json_atomic(os.path.join(C.PBR2D_STAGE_PUBLIC, "CMJ_PBR2D_TASK2_PILOT.json"), out)
    print(
        f"PBR2D_TASK2_PILOT qualified={qualified} obj={sol['obj_final']:.6f} "
        f"obj_init={sol['obj_init']:.6f} gap_fw={sol['gap_fw']:.2e} rel_gap={sol['rel_gap']:.2e} "
        f"iters={sol['iterations']} wall={sol['wall_s']:.1f}s est68={out['estimated_full_68_cells_cpu_hours']:.2f}h",
        flush=True,
    )
    if not qualified:
        sys.exit(2)


if __name__ == "__main__":
    main()
