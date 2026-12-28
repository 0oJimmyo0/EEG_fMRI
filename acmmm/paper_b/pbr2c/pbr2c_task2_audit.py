#!/usr/bin/env python3
"""PB-R2C Task 2 — Existing WEAR fit feasibility certificate audit (all 1,360 R2B fits).

Reconstructs exact weighted supports, targets (M, mq), and fitted (W, b) for
every PB-R2B arm/rotation/budget/teacher/seed:
  - P, SHRINK, RANK, SHUFFLE: paired support X with weights 1/n.
  - SS: IMU-only support U with weights 1/N.
  - MIX: combined [X; U] with weights [0.5/n; 0.5/N] and mixed target 0.5*(M_P + M_SS).
Computes direct D, gradient identity, log(K) & LambertW norm certificates,
residual-adjusted margins, and explicit feasibility witnesses for P, SHUFFLE,
and SHRINK. Recomputes unclipped NLL via stable logsumexp - logit, quantifies
historical 1e-12 probability-floor effects, preserves old metrics, and reports
descriptive correlations (no causal interpretation).
"""
from __future__ import annotations

import csv
import hashlib
import os
import resource
import sys
import time

import numpy as np
from scipy.stats import pearsonr, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbr2c_common as C  # noqa: E402
import pbr2b_common as B  # noqa: E402


def _check_witness(U_supp, a, r, M, mq):
    r = np.asarray(r, dtype=np.float64)
    min_r = float(np.min(r))
    row_err = float(np.max(np.abs(np.sum(r, axis=1) - 1.0)))
    mq_err = float(np.max(np.abs((a @ r) - mq)))
    M_err = float(np.max(np.abs(((r * a[:, None]).T @ U_supp) - M)))
    return {
        "min_r": min_r,
        "row_sum_max_err": row_err,
        "mq_max_err": mq_err,
        "M_max_err": M_err,
        "valid": bool(min_r >= -1e-15 and row_err < 1e-12 and mq_err < 1e-12 and M_err < 1e-12),
    }


def _safe_corr(xs, ys):
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if x.size < 3 or np.std(x) < 1e-15 or np.std(y) < 1e-15:
        return {"pearson": None, "spearman": None, "n": int(x.size)}
    pr, _ = pearsonr(x, y)
    sr, _ = spearmanr(x, y)
    return {"pearson": float(pr), "spearman": float(sr), "n": int(x.size)}


def main():
    t0 = time.perf_counter()
    c0 = time.process_time()
    C.verify_protocol(check_env=True)

    annotations = C.A.load_annotations()
    records = []
    witness_failures = []
    contradictions = []
    max_identity_err = 0.0
    max_nll_floor_abs = 0.0

    for rotation in range(C.N_ROTATIONS):
        roles = C.A.rotation_roles(rotation)
        imu_only_ps = list(roles["imu_only"])
        anchors = list(roles["paired_anchor"])
        eval_ps = list(roles["eval"])
        labels_eval = {p: C.A.midpoint_labels(p, annotations) for p in eval_ps}

        # Inherited preprocessing
        imu_pool_raw = [np.asarray(np.load(C.A.feature_path(p, "inertial"), allow_pickle=False)[::2, :], dtype=np.float64) for p in imu_only_ps]
        pre_imu = C.PR.fit_modality_preprocessor(imu_pool_raw, pca_dim=16)
        del imu_pool_raw
        vid_pool_raw = [np.asarray(np.load(C.A.feature_path(p, "visual"), allow_pickle=False)[::2, :], dtype=np.float64) for p in roles["video_labeled"]]
        pre_vid = C.PR.fit_modality_preprocessor(vid_pool_raw, pca_dim=32)
        del vid_pool_raw

        U = np.concatenate([C.E.B.transform_student_pca16(pre_imu, C.BW.load_sampled_native(pre_imu, p, "inertial", None)) for p in imu_only_ps], axis=0)
        N_u = U.shape[0]
        mu_u = np.mean(U, axis=0)
        eval_imu = {p: C.E.B.transform_student_pca16(pre_imu, C.BW.load_sampled_native(pre_imu, p, "inertial", None)) for p in eval_ps}

        # Hash-verified teacher maps
        p1cr_rot = C.load_json(os.path.join(C.PBR1CR_PRIVATE, "rotations", f"rot{rotation}.json"))
        tm = np.load(os.path.join(C.PBR1C_PRIVATE, "teachers", f"rot{rotation}.npz"))
        teacher_maps = {}
        for rep in C.TEACHERS:
            Wt = np.asarray(tm[f"W__{rep}"], dtype=np.float64)
            bt = np.asarray(tm[f"b__{rep}"], dtype=np.float64)
            h = hashlib.sha256(Wt.tobytes() + bt.tobytes()).hexdigest()
            if h != p1cr_rot["pbr1c_teacher_map_hashes"][rep]:
                raise RuntimeError(f"teacher map hash mismatch rot={rotation} {rep}")
            teacher_maps[rep] = (Wt, bt)
        tm.close()

        m = C.load_json(os.path.join(C.PBR1A_PRIVATE, "manifests", f"rot{rotation}_seed42.json"))
        r2b_rot = C.load_json(os.path.join(C.PBR2B_PRIVATE, "real", f"rot{rotation}.json"))
        r2b_npz = np.load(os.path.join(C.PBR2B_PRIVATE, "real", "models", f"rot{rotation}.npz"))
        r2a_reg = C.load_json(os.path.join(C.PBR2A_PRIVATE, "reg", f"rot{rotation}.json"))
        r2a_npz = np.load(os.path.join(C.PBR2A_PRIVATE, "reg", "models", f"rot{rotation}.npz"))
        p1br_npz = np.load(os.path.join(C.PBR1BR_PRIVATE, "models", f"rot{rotation}.npz"))

        cell_lookup = {
            (c["condition_key"], c["teacher_representation"], c["arm"]): c
            for c in r2b_rot["cells"]
        }

        for cond in C.CONDITIONS:
            rows_by_p = C.A.manifest_selected_rows(m, cond)
            imu_anchor = {p: C.BW.load_sampled_native(pre_imu, p, "inertial", rows_by_p[p]) for p in anchors}
            vid_anchor = {p: C.BW.load_sampled_native(pre_vid, p, "visual", rows_by_p[p]) for p in anchors}
            X = np.concatenate([C.E.B.transform_student_pca16(pre_imu, imu_anchor[p]) for p in anchors], axis=0)
            n_x = X.shape[0]
            a_X = np.full(n_x, 1.0 / float(n_x), dtype=np.float64)
            a_U = np.full(N_u, 1.0 / float(N_u), dtype=np.float64)
            XU = np.concatenate([X, U], axis=0)
            a_MIX = np.concatenate([0.5 * a_X, 0.5 * a_U])

            for trep in C.TEACHERS:
                Z_vid = np.concatenate([C.E.B.transform_teacher_rep(pre_vid, vid_anchor[p], trep) for p in anchors], axis=0)
                Wt, bt = teacher_maps[trep]
                Q = C.softmax_np(Z_vid @ Wt.T + bt[None, :])
                mx, mq, S = B.compute_moments(X, Q)
                M_P = S + np.outer(mq, mx)
                M_SS = S + np.outer(mq, mu_u)
                M_MIX = 0.5 * M_P + 0.5 * M_SS
                M_SHRINK = 0.5 * S + np.outer(mq, mx)
                M_RANK = B.truncated_svd_rank(S, C.RANK_TRUNC) + np.outer(mq, mx)

                # Explicit feasibility witnesses for P and SHRINK
                w_P = _check_witness(X, a_X, Q, M_P, mq)
                r_shrink = 0.5 * Q + 0.5 * mq[None, :]
                w_SHRINK = _check_witness(X, a_X, r_shrink, M_SHRINK, mq)
                if not w_P["valid"]:
                    witness_failures.append({"rot": rotation, "cond": cond, "trep": trep, "arm": "P", **w_P})
                if not w_SHRINK["valid"]:
                    witness_failures.append({"rot": rotation, "cond": cond, "trep": trep, "arm": "SHRINK", **w_SHRINK})

                # Helper to evaluate one fit
                def _audit_one(arm_name, seed, W, b, U_supp, a_w, M_t, mq_t, witness_ok, stored_met_map):
                    nonlocal max_identity_err, max_nll_floor_abs
                    cert = C.compute_certificate(W, b, U_supp, a_w, M_t, mq_t, lam=C.CONST_LAMBDA)
                    max_identity_err = max(max_identity_err, cert["identity_abs_err"])
                    if witness_ok and cert["certified_incompatible_direct"]:
                        contradictions.append({
                            "rot": rotation, "cond": cond, "trep": trep, "arm": arm_name, "seed": seed,
                            "D_direct": cert["D_direct"], "round_tol": cert["round_tol"],
                        })
                    # Eval unclipped vs clipped NLL averaged across 4 eval participants
                    nll_u_list, nll_c_list, nll_diff_list, floor_frac_list = [], [], [], []
                    brier_list, pw_list, mf1_list, rmf1_list = [], [], [], []
                    for i_p, p in enumerate(eval_ps):
                        logits_ev = eval_imu[p] @ W.T + b[None, :]
                        ns = C.unclipped_and_clipped_nll(labels_eval[p], logits_ev)
                        nll_u_list.append(ns["nll_unclipped"])
                        nll_c_list.append(ns["nll_clipped_1e12"])
                        nll_diff_list.append(ns["nll_floor_diff"])
                        floor_frac_list.append(ns["fraction_floored_1e12"])
                        max_nll_floor_abs = max(max_nll_floor_abs, abs(ns["nll_floor_diff"]))
                        sm = stored_met_map[p]
                        brier_list.append(float(sm["brier"]))
                        pw_list.append(float(sm["pairwise_auroc"]))
                        mf1_list.append(float(sm["macro_f1"]))
                        rmf1_list.append(float(sm["restricted_macro_f1"]))
                    records.append({
                        "rotation": rotation,
                        "condition_key": cond,
                        "teacher_representation": trep,
                        "arm": arm_name,
                        "seed": seed,
                        "witness_exists": bool(witness_ok),
                        **cert,
                        "nll_unclipped_mean": float(np.mean(nll_u_list)),
                        "nll_clipped_mean": float(np.mean(nll_c_list)),
                        "nll_floor_diff_mean": float(np.mean(nll_diff_list)),
                        "fraction_floored_1e12_mean": float(np.mean(floor_frac_list)),
                        "brier_mean": float(np.mean(brier_list)),
                        "pairwise_auroc_mean": float(np.mean(pw_list)),
                        "macro_f1_mean": float(np.mean(mf1_list)),
                        "restricted_macro_f1_mean": float(np.mean(rmf1_list)),
                    })

                # P (reused verified R2A model)
                fid_P = r2a_reg["fit_records"][f"{cond}|{trep}|pca16|original"]["fit_id"]
                src_P = p1br_npz if cond == "10m_uniform" else r2a_npz
                _audit_one(
                    "P", None,
                    np.asarray(src_P[f"W__{fid_P}"], dtype=np.float64),
                    np.asarray(src_P[f"b__{fid_P}"], dtype=np.float64),
                    X, a_X, M_P, mq, w_P["valid"],
                    cell_lookup[(cond, trep, "P")]["metrics_by_participant"],
                )
                # SS, MIX, SHRINK, RANK
                for arm_name, U_s, a_s, M_t, w_ok in (
                    ("SS", U, a_U, M_SS, False),
                    ("MIX", XU, a_MIX, M_MIX, False),
                    ("SHRINK", X, a_X, M_SHRINK, w_SHRINK["valid"]),
                    ("RANK", X, a_X, M_RANK, False),
                ):
                    kid = f"{cond}__{trep}__{arm_name}"
                    _audit_one(
                        arm_name, None,
                        np.asarray(r2b_npz[f"W__{kid}"], dtype=np.float64),
                        np.asarray(r2b_npz[f"b__{kid}"], dtype=np.float64),
                        U_s, a_s, M_t, mq, w_ok,
                        cell_lookup[(cond, trep, arm_name)]["metrics_by_participant"],
                    )
                # SHUFFLE (5 seeds)
                shuf_cell = cell_lookup[(cond, trep, "SHUFFLE")]
                for s_idx, seed in enumerate(C.SEEDS):
                    perm = C.A.rng_for([C.SHUFFLE_RNG_BASE, int(seed), int(rotation)]).permutation(n_x)
                    Q_s = Q[perm]
                    mx_s, mq_s, S_s = B.compute_moments(X, Q_s)
                    M_s = S_s + np.outer(mq_s, mx_s)
                    w_S = _check_witness(X, a_X, Q_s, M_s, mq_s)
                    if not w_S["valid"]:
                        witness_failures.append({"rot": rotation, "cond": cond, "trep": trep, "arm": "SHUFFLE", "seed": seed, **w_S})
                    kid = f"{cond}__{trep}__SHUFFLE__s{seed}"
                    per_seed_map = {p: shuf_cell["per_seed_metrics_by_participant"][p][s_idx] for p in eval_ps}
                    _audit_one(
                        "SHUFFLE", int(seed),
                        np.asarray(r2b_npz[f"W__{kid}"], dtype=np.float64),
                        np.asarray(r2b_npz[f"b__{kid}"], dtype=np.float64),
                        X, a_X, M_s, mq_s, w_S["valid"], per_seed_map,
                    )

        r2b_npz.close()
        r2a_npz.close()
        p1br_npz.close()

    if witness_failures or contradictions:
        raise RuntimeError(
            f"Feasibility witness failure ({len(witness_failures)}) or contradiction ({len(contradictions)}) detected!"
        )

    # Save private per-fit audit JSON
    C.save_json_atomic(os.path.join(C.PBR2C_PRIVATE, "task2_all_fits_audit.json"), {"records": records})

    # Aggregate summary by (cond, trep, arm) and overall by arm
    summary_rows = []
    csv_path = os.path.join(C.PUBLIC_ROOT, "CMJ_PBR2C_CERTIFICATES_TABLE.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "condition", "teacher", "arm", "n_fits",
            "n_cert_direct", "n_cert_lambertw", "n_cert_logk",
            "D_mean", "D_min", "D_max",
            "W_fro_mean", "W_fro_max",
            "mean_gap_mean", "identity_err_max",
            "nll_unclipped_mean", "nll_clipped_mean", "nll_floor_diff_max", "frac_floored_max",
        ])
        for cond in C.CONDITIONS:
            for trep in C.TEACHERS:
                for arm in C.ARMS:
                    sub = [r for r in records if r["condition_key"] == cond and r["teacher_representation"] == trep and r["arm"] == arm]
                    row = {
                        "condition_key": cond, "teacher_representation": trep, "arm": arm,
                        "n_fits": len(sub),
                        "n_cert_direct": int(sum(1 for r in sub if r["certified_incompatible_direct"])),
                        "n_cert_lambertw": int(sum(1 for r in sub if r["certified_incompatible_lambertw_adj"])),
                        "n_cert_logk": int(sum(1 for r in sub if r["certified_incompatible_logk_adj"])),
                        "D_mean": float(np.mean([r["D_direct"] for r in sub])),
                        "D_min": float(np.min([r["D_direct"] for r in sub])),
                        "D_max": float(np.max([r["D_direct"] for r in sub])),
                        "W_fro_mean": float(np.mean([r["W_fro"] for r in sub])),
                        "W_fro_max": float(np.max([r["W_fro"] for r in sub])),
                        "mean_gap_mean": float(np.mean([r["mean_softmax_gap"] for r in sub])),
                        "identity_err_max": float(np.max([r["identity_abs_err"] for r in sub])),
                        "nll_unclipped_mean": float(np.mean([r["nll_unclipped_mean"] for r in sub])),
                        "nll_clipped_mean": float(np.mean([r["nll_clipped_mean"] for r in sub])),
                        "nll_floor_diff_max": float(np.max([r["nll_floor_diff_mean"] for r in sub])),
                        "frac_floored_max": float(np.max([r["fraction_floored_1e12_mean"] for r in sub])),
                    }
                    summary_rows.append(row)
                    w.writerow([
                        cond, trep, arm, row["n_fits"],
                        row["n_cert_direct"], row["n_cert_lambertw"], row["n_cert_logk"],
                        f"{row['D_mean']:.6f}", f"{row['D_min']:.6f}", f"{row['D_max']:.6f}",
                        f"{row['W_fro_mean']:.4f}", f"{row['W_fro_max']:.4f}",
                        f"{row['mean_gap_mean']:.5f}", f"{row['identity_err_max']:.2e}",
                        f"{row['nll_unclipped_mean']:.5f}", f"{row['nll_clipped_mean']:.5f}",
                        f"{row['nll_floor_diff_max']:.6f}", f"{row['frac_floored_max']:.6f}",
                    ])

    # Overall counts by arm
    by_arm = {}
    for arm in C.ARMS:
        sub = [r for r in records if r["arm"] == arm]
        by_arm[arm] = {
            "n_fits": len(sub),
            "n_cert_direct": int(sum(1 for r in sub if r["certified_incompatible_direct"])),
            "n_cert_lambertw": int(sum(1 for r in sub if r["certified_incompatible_lambertw_adj"])),
            "n_cert_logk": int(sum(1 for r in sub if r["certified_incompatible_logk_adj"])),
            "D_min": float(np.min([r["D_direct"] for r in sub])),
            "D_max": float(np.max([r["D_direct"] for r in sub])),
            "W_fro_max": float(np.max([r["W_fro"] for r in sub])),
            "nll_floor_diff_max": float(np.max([r["nll_floor_diff_mean"] for r in sub])),
            "frac_floored_max": float(np.max([r["fraction_floored_1e12_mean"] for r in sub])),
        }

    # Descriptive associations (SS and MIX separately; NO causal interpretation)
    associations = {}
    for grp_name, subset in (
        ("SS_all", [r for r in records if r["arm"] == "SS"]),
        ("MIX_all", [r for r in records if r["arm"] == "MIX"]),
        ("RANK_all", [r for r in records if r["arm"] == "RANK"]),
        ("SS_MIX_combined", [r for r in records if r["arm"] in ("SS", "MIX")]),
    ):
        d_vals = [r["D_direct"] for r in subset]
        associations[grp_name] = {
            "D_vs_W_fro": _safe_corr(d_vals, [r["W_fro"] for r in subset]),
            "D_vs_nll_unclipped": _safe_corr(d_vals, [r["nll_unclipped_mean"] for r in subset]),
            "D_vs_brier": _safe_corr(d_vals, [r["brier_mean"] for r in subset]),
            "D_vs_pairwise_auroc": _safe_corr(d_vals, [r["pairwise_auroc_mean"] for r in subset]),
            "D_vs_macro_f1": _safe_corr(d_vals, [r["macro_f1_mean"] for r in subset]),
            "D_vs_restricted_macro_f1": _safe_corr(d_vals, [r["restricted_macro_f1_mean"] for r in subset]),
        }

    out = {
        "schema": "pbr2c-task2-audit-v1",
        "exploratory": True,
        "n_fits_audited": len(records),
        "witness_failures": len(witness_failures),
        "contradictions": len(contradictions),
        "max_identity_abs_err": float(max_identity_err),
        "max_nll_floor_diff_abs": float(max_nll_floor_abs),
        "counts_by_arm": by_arm,
        "summary_by_cell": summary_rows,
        "descriptive_associations": associations,
        "runtime": {
            "wall_s": time.perf_counter() - t0,
            "cpu_s": time.process_time() - c0,
            "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
        },
    }
    C.save_json_atomic(os.path.join(C.PUBLIC_ROOT, "CMJ_PBR2C_TASK2_AUDIT.json"), out)
    print(
        f"PBR2C_TASK2_DONE n={len(records)} max_id_err={max_identity_err:.2e} "
        f"max_floor_diff={max_nll_floor_abs:.6f} wall={out['runtime']['wall_s']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
