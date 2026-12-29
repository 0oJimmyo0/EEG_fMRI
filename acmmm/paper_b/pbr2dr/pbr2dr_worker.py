#!/usr/bin/env python3
"""PB-R2D-R per-rotation worker: strict projection repair + corrected replay + competing controls.

Reuses historical PB-R2D projections ONLY when they pass ALL strict corrected
checks (R_row_sum <= 1e-10, row/col <= 1e-10, min_pi >= -1e-10, signed dual gap
valid and <= max(1e-6, 1e-5 * obj)). Repairs all remaining cells.

Compares corrected BARY-MIX against:
  - P        (lambda = 1/600, reused verified)
  - P-HIST   (lambda = 1/n, reused historical PB-R1B-R; verified 10m == P parity)
  - P-STRONG (lambda = 1/60, new fit on identical paired X, Q)
  - P-SMOOTH (== PAIRED-NULL-MIX: 0.5*Q + 0.5*mq on paired X, lambda = 1/600)
  - NULL-MIX (inherited PB-R2D)
  - MIX      (inherited PB-R2D)
  - SS       (inherited PB-R2B)
  - BARY     (corrected)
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
import pbr2dr_common as C  # noqa: E402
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

    out_dir = os.path.join(C.PBR2DR_PRIVATE, "real")
    os.makedirs(os.path.join(out_dir, "models"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "projections"), exist_ok=True)
    out_json = os.path.join(out_dir, f"rot{rotation}.json")
    if os.path.isfile(out_json):
        old = C.load_json(out_json)
        if old.get("protocol_sha256") == proto_sha and int(old.get("rotation", -1)) == rotation:
            print(f"PBR2DR_SKIP rotation={rotation}", flush=True)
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
    r2d_rot = C.load_json(os.path.join(C.PBR2D_PRIVATE, "real", f"rot{rotation}.json"))
    r2d_proj_lookup = {(p["condition_key"], p["teacher_representation"]): p for p in r2d_rot["projections"]}
    r2d_cell_lookup = {(c["condition_key"], c["teacher_representation"], c["arm"]): c for c in r2d_rot["cells"]}
    r2d_npz = np.load(os.path.join(C.PBR2D_PRIVATE, "real", "models", f"rot{rotation}.npz"))
    r2b_npz = np.load(os.path.join(C.PBR2B_PRIVATE, "real", "models", f"rot{rotation}.npz"))
    r2a_reg = C.load_json(os.path.join(C.PBR2A_PRIVATE, "reg", f"rot{rotation}.json"))
    r2a_npz = np.load(os.path.join(C.PBR2A_PRIVATE, "reg", "models", f"rot{rotation}.npz"))
    p1br_rot = C.load_json(os.path.join(C.PBR1BR_PRIVATE, "rotations", f"rot{rotation}.json"))
    p1br_npz = np.load(os.path.join(C.PBR1BR_PRIVATE, "models", f"rot{rotation}.npz"))
    p1br_orig_lookup = {
        (c["condition_key"], c["teacher_representation"]): c["fit_id"]
        for c in p1cr_rot["reused_original_cells"]
        if c.get("method") == C.E.ORIGINAL_METHOD
        and c.get("teacher_variant", "original") == "original"
        and c.get("student_representation") == C.STUDENT
    }

    saved_models = {}
    proj_records = []
    fit_stats = []
    cells = []
    replay_diffs = []
    all_proj_ok = True
    all_fits_conv = True
    max_10m_phist_diff = 0.0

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
            M_NULL = np.outer(mq, mu_u)
            M_NULL_MIX = 0.5 * M_P + 0.5 * M_NULL
            M_SMOOTH = 0.5 * S + np.outer(mq, mx)

            # 1. Reuse historical PB-R2D projection ONLY if it passes ALL strict checks
            hist_p = r2d_proj_lookup[(cond, trep)]
            hist_chk = C.check_projection_strict(hist_p)
            hist_proj_file = os.path.join(C.PBR2D_PRIVATE, "real", hist_p["projections_file"])
            out_proj_path = os.path.join(out_dir, "projections", f"rot{rotation}__{cond}__{trep}.npz")
            if hist_chk["qualified"]:
                npz_h = np.load(hist_proj_file)
                R_rep = np.asarray(npz_h["R"], dtype=np.float64)
                npz_h.close()
                _, mq_r, S_r = B.compute_moments(U, R_rep)
                # Double-check R row sum directly from loaded array
                rr_dir = float(np.max(np.abs(np.sum(R_rep, axis=1) - 1.0)))
                mq_err = float(np.max(np.abs(mq_r - mq)))
                if rr_dir <= C.QUAL_FEAS_TOL and mq_err <= C.QUAL_FEAS_TOL and float(np.min(R_rep)) >= -C.QUAL_FEAS_TOL:
                    np.savez_compressed(out_proj_path, R=R_rep, mq=mq, S_orig=S, S_repaired=S_r)
                    reused_proj = True
                    proj_meta = {
                        "reused_r2d": True,
                        "obj_init": hist_p["obj_init"],
                        "obj_final": hist_p["obj_final"],
                        "gap_dual_signed": hist_p.get("gap_dual", hist_p["gap_fw"]),
                        "gap_dual": hist_p["gap_dual"],
                        "gap_fw": hist_p["gap_fw"],
                        "best_dual_lb": hist_p["best_dual_lb"],
                        "rel_gap": hist_p["rel_gap"],
                        "min_pi": hist_p["min_pi"],
                        "row_marginal_max_resid": hist_p["row_marginal_max_resid"],
                        "col_marginal_max_resid": hist_p["col_marginal_max_resid"],
                        "R_row_sum_max_resid": rr_dir,
                        "checks": hist_chk,
                        "qualified": True,
                        "S_orig_fro": hist_p["S_orig_fro"],
                        "S_repaired_fro": hist_p["S_repaired_fro"],
                        "S_fro_retention_ratio": hist_p["S_fro_retention_ratio"],
                        "S_cosine_alignment": hist_p["S_cosine_alignment"],
                        "S_rel_err_fro": hist_p["S_rel_err_fro"],
                        "wall_s": 0.0,
                        "tau_final_used": hist_p.get("eps_tie_used"),
                    }
                else:
                    reused_proj = False
            else:
                reused_proj = False

            if not reused_proj:
                sol = C.solve_barycentric_strict(U, mq, S, a=a_U)
                R_rep = sol["R"]
                _, mq_r, S_r = B.compute_moments(U, R_rep)
                np.savez_compressed(out_proj_path, R=R_rep, mq=mq, S_orig=S, S_repaired=S_r)
                proj_meta = {"reused_r2d": False, **{k: v for k, v in sol.items() if k not in ("pi", "R")}}

            if not proj_meta["qualified"]:
                all_proj_ok = False
            M_BARY = S_r + np.outer(mq_r, mu_u)
            equiv_err = float(np.max(np.abs(M_BARY - (R_rep.T @ U) / float(N_u))))
            if equiv_err > 1e-12:
                raise RuntimeError(f"soft-target equiv failed: {equiv_err:.3e}")

            proj_records.append({
                "condition_key": cond, "teacher_representation": trep,
                "n_paired": int(n_x), "N_unpaired": int(N_u),
                "soft_target_equiv_max_err": equiv_err,
                "projections_file": f"projections/rot{rotation}__{cond}__{trep}.npz",
                "projections_sha256": C.sha256_file(out_proj_path),
                "hist_obj_final": float(hist_p["obj_final"]),
                "hist_gap_fw": float(hist_p["gap_fw"]),
                "hist_R_row_sum_max_resid": float(hist_p["R_row_sum_max_resid"]),
                **proj_meta,
            })

            # 2. Reuse P, P-HIST, SS, MIX, NULL-MIX
            fid_P = r2a_reg["fit_records"][f"{cond}|{trep}|pca16|original"]["fit_id"]
            src_P = p1br_npz if cond == "10m_uniform" else r2a_npz
            W_P = np.asarray(src_P[f"W__{fid_P}"], dtype=np.float64)
            b_P = np.asarray(src_P[f"b__{fid_P}"], dtype=np.float64)

            fid_PH = p1br_orig_lookup[(cond, trep)]
            W_PH = np.asarray(p1br_npz[f"W__{fid_PH}"], dtype=np.float64)
            b_PH = np.asarray(p1br_npz[f"b__{fid_PH}"], dtype=np.float64)
            if cond == "10m_uniform":
                d_ph = float(max(np.max(np.abs(W_PH - W_P)), np.max(np.abs(b_PH - b_P))))
                max_10m_phist_diff = max(max_10m_phist_diff, d_ph)
                if d_ph > 1e-12:
                    raise RuntimeError(f"10m P-HIST != P mismatch: {d_ph:.3e}")

            W_SS = np.asarray(r2b_npz[f"W__{cond}__{trep}__SS"], dtype=np.float64)
            b_SS = np.asarray(r2b_npz[f"b__{cond}__{trep}__SS"], dtype=np.float64)
            W_MIX = np.asarray(r2b_npz[f"W__{cond}__{trep}__MIX"], dtype=np.float64)
            b_MIX = np.asarray(r2b_npz[f"b__{cond}__{trep}__MIX"], dtype=np.float64)
            W_NM = np.asarray(r2d_npz[f"W__{cond}__{trep}__NULL-MIX"], dtype=np.float64)
            b_NM = np.asarray(r2d_npz[f"b__{cond}__{trep}__NULL-MIX"], dtype=np.float64)

            for nm, W_, b_, Z1, M_, Z2, wm, lam_ in (
                ("P", W_P, b_P, X, M_P, None, 1.0, C.CONST_LAMBDA),
                ("P-HIST", W_PH, b_PH, X, M_P, None, 1.0, 1.0 / float(n_x)),
                ("SS", W_SS, b_SS, U, M_SS, None, 1.0, C.CONST_LAMBDA),
                ("MIX", W_MIX, b_MIX, X, M_MIX, U, 0.5, C.CONST_LAMBDA),
                ("NULL-MIX", W_NM, b_NM, X, M_NULL_MIX, U, 0.5, C.CONST_LAMBDA),
            ):
                obj_, gW_, gb_, Ep_ = B.moment_obj_grad(W_, b_, Z1, M_, mq, lam_, Z2, wm)
                gmax_ = float(max(np.max(np.abs(gW_)), np.max(np.abs(gb_))))
                if gmax_ > B.SOLVER_GTOL:
                    raise RuntimeError(f"Reused {nm} parity grad failed: {gmax_:.3e}")
                metrics_p = {p: C.eval_student_metrics(labels_eval[p], eval_imu[p] @ W_.T + b_[None, :]) for p in eval_ps}
                fit_stats.append({
                    "condition_key": cond, "teacher_representation": trep, "arm": nm, "reused": True,
                    "lambda": float(lam_), "objective": float(obj_), "grad_inf_norm": gmax_,
                    "W_fro_norm": float(np.linalg.norm(W_, "fro")), "b_inf_norm": float(np.max(np.abs(b_))),
                    "converged": True,
                })
                cells.append({"condition_key": cond, "teacher_representation": trep, "arm": nm, "metrics_by_participant": metrics_p})

            # 3. Fit new competing controls: P-STRONG (lambda=1/60), P-SMOOTH (== PAIRED-NULL-MIX, lambda=1/600)
            #    and corrected BARY / BARY-MIX
            M_BARY_MIX = 0.5 * M_P + 0.5 * M_BARY
            for arm_name, Z1, M_arm, mq_arm, Z2, wm, lam_ in (
                ("P-STRONG", X, M_P, mq, None, 1.0, C.STRONG_LAMBDA),
                ("P-SMOOTH", X, M_SMOOTH, mq, None, 1.0, C.CONST_LAMBDA),
                ("BARY", U, M_BARY, mq_r, None, 1.0, C.CONST_LAMBDA),
                ("BARY-MIX", X, M_BARY_MIX, 0.5 * (mq + mq_r), U, 0.5, C.CONST_LAMBDA),
            ):
                fit = B.fit_moment_gauge(Z1, M_arm, mq_arm, lam=lam_, Z_norm2=Z2, w_mix=wm)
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
                    "lambda": float(lam_), "objective": fit["objective"], "grad_inf_norm": fit["grad_inf_norm"],
                    "W_fro_norm": fit["W_fro_norm"], "b_inf_norm": fit["b_inf_norm"],
                    "converged": fit["converged"],
                })
                cells.append({"condition_key": cond, "teacher_representation": trep, "arm": arm_name, "metrics_by_participant": metrics_p})

                # Record historical vs corrected replay delta for BARY & BARY-MIX
                if arm_name in ("BARY", "BARY-MIX"):
                    W_old = np.asarray(r2d_npz[f"W__{kid}"], dtype=np.float64)
                    b_old = np.asarray(r2d_npz[f"b__{kid}"], dtype=np.float64)
                    n_tot_ev = 0; n_disagree = 0
                    for p in eval_ps:
                        pr_new = np.argmax(eval_imu[p] @ fit["W"].T + fit["b"][None, :], axis=1)
                        pr_old = np.argmax(eval_imu[p] @ W_old.T + b_old[None, :], axis=1)
                        n_tot_ev += int(pr_new.size)
                        n_disagree += int(np.sum(pr_new != pr_old))
                    old_cell = r2d_cell_lookup[(cond, trep, arm_name)]["metrics_by_participant"]
                    replay_diffs.append({
                        "condition_key": cond, "teacher_representation": trep, "arm": arm_name,
                        "reused_projection": bool(reused_proj),
                        "W_max_abs_diff": float(np.max(np.abs(fit["W"] - W_old))),
                        "pred_disagreement_frac": float(n_disagree / max(1, n_tot_ev)),
                        "n_disagree": int(n_disagree),
                        "n_eval_rows": int(n_tot_ev),
                        "macro_f1_diff": float(np.mean([metrics_p[p]["macro_f1"] - old_cell[p]["macro_f1"] for p in eval_ps])),
                        "nll_unclipped_diff": float(np.mean([metrics_p[p]["nll_unclipped"] - old_cell[p]["nll_unclipped"] for p in eval_ps])),
                    })

    r2d_npz.close(); r2b_npz.close(); r2a_npz.close(); p1br_npz.close()

    model_path = os.path.join(out_dir, "models", f"rot{rotation}.npz")
    np.savez_compressed(model_path, **saved_models)
    result = {
        "schema": "pbr2dr-real-rotation-v1",
        "rotation": rotation,
        "protocol_sha256": proto_sha,
        "numerical_environment": C.numerical_environment(),
        "roles": roles,
        "u_pool": {"participants": imu_only_ps, "total_rows": int(N_u)},
        "models_file": f"models/rot{rotation}.npz",
        "models_sha256": C.sha256_file(model_path),
        "all_projections_qualified": bool(all_proj_ok),
        "all_fits_converged": bool(all_fits_conv),
        "max_10m_phist_diff": float(max_10m_phist_diff),
        "projections": proj_records,
        "replay_diffs": replay_diffs,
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
        f"PBR2DR_DONE rot={rotation} proj_ok={all_proj_ok} fits_conv={all_fits_conv} "
        f"reused={sum(1 for x in proj_records if x['reused_r2d'])}/4 wall={result['runtime']['wall_s']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
