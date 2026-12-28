#!/usr/bin/env python3
"""PB-R2A Task 4 sufficient-statistic feasibility worker (per rotation)."""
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


def _moments(X, Q):
    X = np.asarray(X, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    n = X.shape[0]
    mu_x = np.mean(X, axis=0)
    mu_q = np.mean(Q, axis=0)
    S = (Q - mu_q[None, :]).T @ (X - mu_x[None, :]) / float(n)
    M = mu_q[:, None] * mu_x[None, :] + S
    M_direct = (Q.T @ X) / float(n)
    return mu_x, mu_q, S, M, M_direct


def _ordinary_obj_grad(W, b, X, Q, lam):
    logits = X @ W.T + b[None, :]
    m = np.max(logits, axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.sum(np.exp(logits - m), axis=1))
    ce = lse - np.sum(Q * logits, axis=1)
    obj = 0.5 * float(lam) * float(np.sum(W * W)) + float(np.mean(ce))
    P = _softmax(logits)
    diff = P - Q
    gW = float(lam) * W + (diff.T @ X) / float(X.shape[0])
    gb = np.mean(diff, axis=0)
    return float(obj), gW, gb, P


def _sufficient_obj_grad(W, b, X, mu_x, mu_q, M, lam):
    logits = X @ W.T + b[None, :]
    m = np.max(logits, axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.sum(np.exp(logits - m), axis=1))
    obj = (0.5 * float(lam) * float(np.sum(W * W)) + float(np.mean(lse))
           - float(np.sum(W * M)) - float(np.dot(b, mu_q)))
    P = _softmax(logits)
    gW = float(lam) * W + (P.T @ X) / float(X.shape[0]) - M
    gb = np.mean(P, axis=0) - mu_q
    return float(obj), gW, gb, P


def _spectrum(S):
    sv = np.linalg.svd(np.asarray(S, dtype=np.float64), compute_uv=False)
    sv = np.asarray(sv, dtype=np.float64)
    sv2 = sv * sv
    denom = float(np.sum(sv2 * sv2))
    energy_er = float((np.sum(sv2) ** 2) / denom) if denom > 0 else 0.0
    ssum = float(np.sum(sv))
    if ssum > 0:
        p = sv[sv > 0] / ssum
        entropy_er = float(np.exp(-np.sum(p * np.log(p))))
    else:
        entropy_er = 0.0
    return {
        "singular_values": [float(x) for x in sv],
        "fro_norm": float(np.sqrt(np.sum(sv2))),
        "energy_participation_ratio": energy_er,
        "entropy_effective_rank": entropy_er,
        "rank_positive": int(np.sum(sv > 1e-14)),
    }


def _newton_fit(X, Q_or_moments, lam, sufficient=False, max_iter=60, tol=1e-10):
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    K = C.NUM_CLASSES
    if sufficient:
        mu_x, mu_q, M = Q_or_moments
        Q_ref = None
    else:
        Q_ref = np.asarray(Q_or_moments, dtype=np.float64)
        mu_x = None; mu_q = np.mean(Q_ref, axis=0); M = None
    prior = np.maximum(mu_q, 1e-12)
    W = np.zeros((K, d), dtype=np.float64)
    b = np.concatenate([np.log(prior[:K - 1]), np.zeros(1)])
    eyeK = np.eye(K, dtype=np.float64)

    def eval_state(W_, b_):
        if sufficient:
            obj, gW, gb, P = _sufficient_obj_grad(W_, b_, X, mu_x, mu_q, M, lam)
        else:
            obj, gW, gb, P = _ordinary_obj_grad(W_, b_, X, Q_ref, lam)
        return obj, gW, gb, P

    obj, gW, gb, P = eval_state(W, b)
    nit = 0
    for it in range(max_iter):
        nit = it
        grad = np.concatenate([gW.reshape(-1), gb[:K - 1]])
        gnorm = float(np.max(np.abs(grad)))
        if gnorm <= tol:
            break
        # Hessian of mean CE wrt W (K,d) and free b (K-1)
        cov = eyeK[None, :, :] * P[:, :, None] - P[:, :, None] * P[:, None, :]
        H_WW = np.einsum("nkl,na,nb->kalb", cov, X, X, optimize=True) / float(n)
        H_WW = H_WW.reshape((K * d, K * d))
        H_WW += float(lam) * np.eye(K * d)
        H_Wb = np.einsum("nkl,na->kal", cov, X, optimize=True)[:, :, :K - 1] / float(n)
        H_Wb = H_Wb.reshape((K * d, K - 1))
        H_bb = np.mean(cov, axis=0)[:K - 1, :K - 1]
        H = np.block([[H_WW, H_Wb], [H_Wb.T, H_bb]])
        try:
            step = np.linalg.solve(H, -grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, -grad, rcond=None)[0]
        slope = float(np.dot(grad, step))
        if slope >= 0 or not np.all(np.isfinite(step)):
            step = -grad
            slope = -float(np.dot(grad, grad))
        alpha = 1.0
        accepted = False
        for _ in range(50):
            Wn = W + alpha * step[:K * d].reshape((K, d))
            bn = b.copy()
            bn[:K - 1] += alpha * step[K * d:]
            bn[K - 1] = 0.0
            obj_n, gWn, gbn, Pn = eval_state(Wn, bn)
            if np.isfinite(obj_n) and obj_n <= obj + 1e-4 * alpha * slope + 1e-14:
                W, b, obj, gW, gb, P = Wn, bn, obj_n, gWn, gbn, Pn
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break
    grad = np.concatenate([gW.reshape(-1), gb[:K - 1]])
    gnorm = float(np.max(np.abs(grad)))
    return {"W": W, "b": b, "objective": float(obj), "grad_inf_norm": gnorm,
            "iterations": int(nit), "converged": bool(gnorm <= tol)}


def _synthetic_tests():
    rng = np.random.Generator(np.random.PCG64(20261234))
    n, d, K = 73, 7, C.NUM_CLASSES
    X = rng.normal(0.0, 1.2, size=(n, d))
    Z = rng.normal(0.0, 1.5, size=(n, K))
    Q = 0.5 * _softmax(Z) + 0.5 / float(K)
    lam = 1.0 / 600.0
    mu_x, mu_q, S, M, M_direct = _moments(X, Q)
    W = rng.normal(0.0, 0.4, size=(K, d))
    b = rng.normal(0.0, 0.3, size=(K,))
    o_obj, gW_o, gb_o, P = _ordinary_obj_grad(W, b, X, Q, lam)
    s_obj, gW_s, gb_s, P2 = _sufficient_obj_grad(W, b, X, mu_x, mu_q, M, lam)
    checks = {
        "M_equals_QTX_over_n": float(np.max(np.abs(M - M_direct))),
        "objective_abs_diff": abs(o_obj - s_obj),
        "gradW_max_abs_diff": float(np.max(np.abs(gW_o - gW_s))),
        "gradb_max_abs_diff": float(np.max(np.abs(gb_o - gb_s))),
        "softmax_same": float(np.max(np.abs(P - P2))),
    }
    # optimize synthetic ordinary vs sufficient from same init
    fit_o = _newton_fit(X, Q, lam, sufficient=False)
    fit_s = _newton_fit(X, (mu_x, mu_q, M), lam, sufficient=True)
    syn_opt = {
        "ordinary_converged": fit_o["converged"], "sufficient_converged": fit_s["converged"],
        "objective_abs_diff": abs(fit_o["objective"] - fit_s["objective"]),
        "W_max_abs_diff": float(np.max(np.abs(fit_o["W"] - fit_s["W"]))),
        "b_max_abs_diff": float(np.max(np.abs(fit_o["b"] - fit_s["b"]))),
        "max_grad_ordinary": fit_o["grad_inf_norm"], "max_grad_sufficient": fit_s["grad_inf_norm"],
    }
    logits_o = X @ fit_o["W"].T + fit_o["b"][None, :]
    logits_s = X @ fit_s["W"].T + fit_s["b"][None, :]
    syn_opt["prediction_argmax_identical"] = bool(np.array_equal(np.argmax(logits_o, 1), np.argmax(logits_s, 1)))
    syn_opt["logits_max_abs_diff"] = float(np.max(np.abs(logits_o - logits_s)))
    # Target invariance: construct Q'=Q+Delta preserving row sums, mu_q, X^T Delta=0
    # Constraints on vec(Delta): row sums zero, column sums zero, X^T Delta=0.
    mvar = n * K
    rows = []
    # row sums: n rows
    for i in range(n):
        r = np.zeros(mvar)
        r[i * K:(i + 1) * K] = 1.0
        rows.append(r)
    # column sums: K
    for k in range(K):
        r = np.zeros(mvar)
        r[k::K] = 1.0
        rows.append(r)
    # X^T Delta per feature/class
    for j in range(d):
        for k in range(K):
            r = np.zeros(mvar)
            r[k::K] = X[:, j]
            rows.append(r)
    Amat = np.asarray(rows, dtype=np.float64)
    u, sv, vh = np.linalg.svd(Amat, full_matrices=True)
    rank = int(np.sum(sv > 1e-10))
    null = vh[rank:].T  # mvar x null_dim
    coef = rng.normal(size=null.shape[1])
    delta = (null @ coef).reshape((n, K))
    # row sums numerically zero; check
    delta = delta - np.mean(delta, axis=1, keepdims=True)
    delta = delta - np.mean(delta, axis=0, keepdims=True)
    maxd = float(np.max(np.abs(delta)))
    if maxd > 0:
        delta = delta / maxd * 0.002
    Q2 = Q + delta
    if np.min(Q2) < 0:
        delta *= (0.8 * np.min(Q) / max(1e-15, -np.min(delta)))
        Q2 = Q + delta
    mu_x2, mu_q2, S2, M2, M2_direct = _moments(X, Q2)
    o_obj2, _, _, _ = _ordinary_obj_grad(W, b, X, Q2, lam)
    s_obj2, gW_s2, gb_s2, _ = _sufficient_obj_grad(W, b, X, mu_x2, mu_q2, M2, lam)
    fit_o2 = _newton_fit(X, Q2, lam, sufficient=False)
    inv = {
        "delta_max_abs": float(np.max(np.abs(delta))),
        "Q2_min": float(np.min(Q2)),
        "row_sum_max_error": float(np.max(np.abs(np.sum(Q2, axis=1) - 1.0))),
        "mu_q_max_abs_diff": float(np.max(np.abs(mu_q2 - mu_q))),
        "M_max_abs_diff": float(np.max(np.abs(M2 - M))),
        "S_max_abs_diff": float(np.max(np.abs(S2 - S))),
        "sufficient_obj_abs_diff": abs(s_obj - s_obj2),
        "sufficient_gradW_max_abs_diff": float(np.max(np.abs(gW_s - gW_s2))),
        "sufficient_gradb_max_abs_diff": float(np.max(np.abs(gb_s - gb_s2))),
        "ordinary_obj_abs_diff": abs(o_obj - o_obj2),
        "fit_W_max_abs_diff": float(np.max(np.abs(fit_o["W"] - fit_o2["W"]))),
        "fit_b_max_abs_diff": float(np.max(np.abs(fit_o["b"] - fit_o2["b"]))),
        "fit_obj_abs_diff": abs(fit_o["objective"] - fit_o2["objective"]),
        "fit_grad_o2": fit_o2["grad_inf_norm"],
        "fit_converged_o2": fit_o2["converged"],
    }
    logits_o2 = X @ fit_o2["W"].T + fit_o2["b"][None, :]
    inv["fit_prediction_argmax_identical"] = bool(np.array_equal(np.argmax(logits_o, 1), np.argmax(logits_o2, 1)))
    inv["fit_logits_max_abs_diff"] = float(np.max(np.abs(logits_o - logits_o2)))
    return {"checks": checks, "optimization_parity": syn_opt, "target_invariance": inv,
            "lambda": lam, "n": n, "d": d, "K": K}


def _existing_cell_checks(rotation, pre_imu, pre_vid, teacher_logits_anchor, X_anchor_by_srep, eval_imu):
    p1cr_rot = C.load_json(os.path.join(C.PBR1CR_PRIVATE, "rotations", f"rot{rotation}.json"))
    p1br_rot = C.load_json(os.path.join(C.PBR1BR_PRIVATE, "rotations", f"rot{rotation}.json"))
    orig_cells = {}
    corr_cells = {}
    for cell in p1cr_rot["reused_original_cells"]:
        if cell.get("method") == C.ORIGINAL_METHOD and cell.get("teacher_variant", "original") == "original":
            orig_cells[(cell["condition_key"], cell["teacher_representation"], cell["student_representation"])] = cell
    for cell in p1cr_rot["new_cells"]:
        if cell.get("method") == C.ORIGINAL_METHOD and cell.get("teacher_variant") == C.CORRECTED_VARIANT:
            corr_cells[(cell["condition_key"], cell["teacher_representation"], cell["student_representation"])] = cell
    p1br_models = np.load(os.path.join(C.PBR1BR_PRIVATE, "models", f"rot{rotation}.npz"))
    p1cr_models = np.load(os.path.join(C.PBR1CR_PRIVATE, "models", f"rot{rotation}.npz"))
    p1br_preds = np.load(os.path.join(C.PBR1BR_PRIVATE, "predictions", f"rot{rotation}.npz"))
    p1cr_preds = np.load(os.path.join(C.PBR1CR_PRIVATE, "predictions", f"rot{rotation}.npz"))
    specs = [
        ("10m_uniform", "native", "pca16", "corrected", True),
        ("3m_uniform", "native", "pca16", "original", True),
        ("30m_uniform", "native", "native", "original", False),
        ("all_pair", "pca16_standardized", "pca16", "corrected", False),
    ]
    out = {}
    for cond, trep, srep, variant, fresh in specs:
        if variant == "original":
            cell = orig_cells[(cond, trep, srep)]
            fid = cell["fit_id"]
            W_hist = np.asarray(p1br_models[f"W__{fid}"], dtype=np.float64)
            b_hist = np.asarray(p1br_models[f"b__{fid}"], dtype=np.float64)
            fm = p1br_rot["fit_metadata"][fid]
            preds = p1br_preds
            # q target per cond/trep
            # passed teacher_logits_anchor keyed by (cond,rep)
        else:
            cell = corr_cells[(cond, trep, srep)]
            fid = cell["fit_id"]
            W_hist = np.asarray(p1cr_models[f"W__{fid}"], dtype=np.float64)
            b_hist = np.asarray(p1cr_models[f"b__{fid}"], dtype=np.float64)
            fm = p1cr_rot["fit_metadata"][fid]
            preds = p1cr_preds
        if variant == "original":
            P = _softmax(teacher_logits_anchor[(cond, trep)])
        else:
            delta = float(p1cr_rot["matching_metadata"][f"{cond}|{trep}"]["delta"])
            mask0 = (np.arange(C.NUM_CLASSES)[None, :] == 0).astype(np.float64)
            P = _softmax(teacher_logits_anchor[(cond, trep)] + delta * mask0)
        X = X_anchor_by_srep[(cond, srep)]
        n = X.shape[0]
        lam = 1.0 / float(n)
        mu_x, mu_q, S, M, M_direct = _moments(X, P)
        o_obj, gW_o, gb_o, _ = _ordinary_obj_grad(W_hist, b_hist, X, P, lam)
        s_obj, gW_s, gb_s, _ = _sufficient_obj_grad(W_hist, b_hist, X, mu_x, mu_q, M, lam)
        # Historical solver objective scale 0.5||W||^2 + 1*sum CE = n * normalized ordinary
        hist_obj_from_map = float(o_obj * n)
        rec = {
            "condition": cond, "teacher": trep, "student": srep, "variant": variant,
            "n_anchor_rows": int(n), "n_features": int(X.shape[1]),
            "lambda": float(lam), "M_vs_QTX_over_n_max_abs": float(np.max(np.abs(M - M_direct))),
            "ordinary_vs_sufficient_objective_abs_diff": abs(o_obj - s_obj),
            "gradW_max_abs_diff": float(np.max(np.abs(gW_o - gW_s))),
            "gradb_max_abs_diff": float(np.max(np.abs(gb_o - gb_s))),
            "historical_ordinary_obj_map": float(o_obj), "historical_sufficient_obj_map": float(s_obj),
            "historical_solver_objective": float(fm["objective"]),
            "historical_solver_objective_abs_diff": abs(hist_obj_from_map - float(fm["objective"])),
            "historical_max_grad_full_inf": float(max(np.max(np.abs(gW_o)), np.max(np.abs(gb_o)))),
            "historical_solver_grad_inf_metadata": float(fm["grad_inf_norm"]),
            "fresh_newton": bool(fresh),
        }
        # Predictions parity at historical maps on eval participants (rotation0)
        eval_ps = A.rotation_roles(rotation)["eval"]
        pred_ok = True
        for p in eval_ps:
            logits_hist = eval_imu[srep][p] @ W_hist.T + b_hist[None, :]
            if not np.array_equal(np.argmax(logits_hist, 1).astype(np.int8), preds[f"{fid}|{p}"]):
                pred_ok = False
        rec["historical_prediction_parity_all_eval"] = bool(pred_ok)
        if fresh:
            fit_o = _newton_fit(X, P, lam, sufficient=False)
            fit_s = _newton_fit(X, (mu_x, mu_q, M), lam, sufficient=True)
            logits_o = X @ fit_o["W"].T + fit_o["b"][None, :]
            logits_s = X @ fit_s["W"].T + fit_s["b"][None, :]
            rec["fresh"] = {
                "ordinary_converged": fit_o["converged"], "sufficient_converged": fit_s["converged"],
                "ordinary_objective": fit_o["objective"], "sufficient_objective": fit_s["objective"],
                "objective_abs_diff": abs(fit_o["objective"] - fit_s["objective"]),
                "ordinary_W_max_diff": float(np.max(np.abs(fit_o["W"] - fit_s["W"]))),
                "ordinary_b_max_diff": float(np.max(np.abs(fit_o["b"] - fit_s["b"]))),
                "prediction_argmax_identical": bool(np.array_equal(np.argmax(logits_o, 1), np.argmax(logits_s, 1))),
                "logits_max_abs_diff": float(np.max(np.abs(logits_o - logits_s))),
                "ordinary_grad_inf": fit_o["grad_inf_norm"], "sufficient_grad_inf": fit_s["grad_inf_norm"],
                "ordinary_vs_historical_obj_abs_diff": abs(fit_o["objective"] - o_obj),
                "ordinary_vs_historical_W_max_diff": float(np.max(np.abs(fit_o["W"] - W_hist))),
                "ordinary_vs_historical_b_max_diff": float(np.max(np.abs(fit_o["b"] - b_hist))),
            }
            eval_logits_o = eval_imu[srep][eval_ps[0]] @ fit_o["W"].T + fit_o["b"][None, :]
            eval_logits_s = eval_imu[srep][eval_ps[0]] @ fit_s["W"].T + fit_s["b"][None, :]
            rec["fresh"]["eval_prediction_argmax_identical"] = bool(
                np.array_equal(np.argmax(eval_logits_o, 1), np.argmax(eval_logits_s, 1)))
        out[f"{cond}|{trep}|{srep}|{variant}"] = rec
    p1br_models.close(); p1cr_models.close(); p1br_preds.close(); p1cr_preds.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotation", type=int, required=True)
    args = ap.parse_args()
    rotation = int(args.rotation)
    t0 = time.perf_counter(); c0 = time.process_time()
    proto = C.verify_protocol()
    proto_sha = C.sha256_file(C.PROTOCOL_PATH)
    out_dir = os.path.join(C.PBR2A_PRIVATE, "sufficient")
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, f"rot{rotation}.json")
    if os.path.isfile(out_json):
        old = C.load_json(out_json)
        if old.get("protocol_sha256") == proto_sha and int(old.get("rotation", -1)) == rotation:
            print(f"PBR2A_SUFF_SKIP rotation={rotation}", flush=True)
            return
    roles = A.rotation_roles(rotation)
    anchors = roles["paired_anchor"]; eval_ps = roles["eval"]
    m = C.load_json(os.path.join(C.PBR1A_PRIVATE, "manifests", f"rot{rotation}_seed42.json"))
    A.validate_manifest(m)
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
    tm = np.load(os.path.join(C.PBR1C_PRIVATE, "teachers", f"rot{rotation}.npz"))
    teacher_maps = {rep: (np.asarray(tm[f"W__{rep}"], dtype=np.float64),
                          np.asarray(tm[f"b__{rep}"], dtype=np.float64)) for rep in C.TEACHERS}
    tm.close()
    p1cr_rot = C.load_json(os.path.join(C.PBR1CR_PRIVATE, "rotations", f"rot{rotation}.json"))
    eval_imu = {"native": {}, "pca16": {}}
    for p in eval_ps:
        zi = BW.load_sampled_native(pre_imu, p, "inertial", None)
        eval_imu["native"][p] = zi
        eval_imu["pca16"][p] = C.E.B.transform_student_pca16(pre_imu, zi)
    rows = []
    teacher_logits_anchor = {}
    X_anchor_by_srep = {}
    for cond in C.CONDITIONS:
        rows_by_p = A.manifest_selected_rows(m, cond)
        imu_anchor = {p: BW.load_sampled_native(pre_imu, p, "inertial", rows_by_p[p]) for p in anchors}
        vid_anchor = {p: BW.load_sampled_native(pre_vid, p, "visual", rows_by_p[p]) for p in anchors}
        X_anchor_by_srep[("native", cond)] = np.concatenate([imu_anchor[p] for p in anchors], axis=0)
        X_anchor_by_srep[("pca16", cond)] = np.concatenate([C.E.B.transform_student_pca16(pre_imu, imu_anchor[p]) for p in anchors], axis=0)
        for rep in C.TEACHERS:
            Z = np.concatenate([C.E.B.transform_teacher_rep(pre_vid, vid_anchor[p], rep) for p in anchors], axis=0)
            Wt, bt = teacher_maps[rep]
            teacher_logits_anchor[(cond, rep)] = Z @ Wt.T + bt[None, :]
        for trep in C.TEACHERS:
            mask0 = (np.arange(C.NUM_CLASSES)[None, :] == 0).astype(np.float64)
            delta = float(p1cr_rot["matching_metadata"][f"{cond}|{trep}"]["delta"])
            Q_orig = _softmax(teacher_logits_anchor[(cond, trep)])
            Q_corr = _softmax(teacher_logits_anchor[(cond, trep)] + delta * mask0)
            mu_x_ref = None
            for srep in C.STUDENTS:
                X = X_anchor_by_srep[(srep, cond)]
                n, d = X.shape
                mu_x, mu_q_o, S_o, M_o, M_o2 = _moments(X, Q_orig)
                _, mu_q_c, S_c, M_c, M_c2 = _moments(X, Q_corr)
                spec_o = _spectrum(S_o); spec_c = _spectrum(S_c)
                dS = S_c - S_o
                spec_d = _spectrum(dS)
                d_mu = mu_q_c - mu_q_o
                row = {
                    "rotation": rotation, "condition_key": cond,
                    "teacher_representation": trep, "student_representation": srep,
                    "n_anchor_rows": int(n), "n_features": int(d),
                    "mu_q_abs_max": float(np.max(np.abs(d_mu))),
                    "mu_q_l1": float(np.sum(np.abs(d_mu))),
                    "mu_q_l2": float(np.sqrt(np.sum(d_mu * d_mu))),
                    "mu_q_total_variation": float(0.5 * np.sum(np.abs(d_mu))),
                    "mu_q_norm_l2": float(np.sqrt(np.sum(mu_q_o * mu_q_o))),
                    "mu_q_relative_l2": float(np.sqrt(np.sum(d_mu * d_mu)) / max(np.sqrt(np.sum(mu_q_o * mu_q_o)), 1e-15)),
                    "S_orig_fro": spec_o["fro_norm"], "S_corr_fro": spec_c["fro_norm"],
                    "S_diff_fro": spec_d["fro_norm"],
                    "S_diff_max_abs": float(np.max(np.abs(dS))),
                    "S_relative_fro_diff": float(spec_d["fro_norm"] / max(spec_o["fro_norm"], spec_c["fro_norm"], 1e-15)),
                    "S_effective_rank_orig_energy": spec_o["energy_participation_ratio"],
                    "S_effective_rank_corr_energy": spec_c["energy_participation_ratio"],
                    "S_effective_rank_diff_energy": spec_d["energy_participation_ratio"],
                    "S_effective_rank_orig_entropy": spec_o["entropy_effective_rank"],
                    "S_effective_rank_corr_entropy": spec_c["entropy_effective_rank"],
                    "S_effective_rank_diff_entropy": spec_d["entropy_effective_rank"],
                    "S_rank_orig": spec_o["rank_positive"], "S_rank_corr": spec_c["rank_positive"],
                    "S_rank_diff": spec_d["rank_positive"],
                    "S_singular_values_orig": spec_o["singular_values"],
                    "S_singular_values_corr": spec_c["singular_values"],
                    "S_singular_values_diff": spec_d["singular_values"],
                    "M_diff_fro": float(np.linalg.norm(M_c - M_o)),
                    "M_relative_fro_diff": float(np.linalg.norm(M_c - M_o) / max(np.linalg.norm(M_o), 1e-15)),
                    "M_identity_max_abs_diff_orig": float(np.max(np.abs(M_o - M_o2))),
                    "M_identity_max_abs_diff_corr": float(np.max(np.abs(M_c - M_c2))),
                }
                rows.append(row)
    synthetic = _synthetic_tests() if rotation == 0 else None
    existing = _existing_cell_checks(rotation, pre_imu, pre_vid, teacher_logits_anchor, X_anchor_by_srep, eval_imu) if rotation == 0 else None
    result = {
        "schema": "pbr2a-sufficient-rotation-v1",
        "rotation": int(rotation), "protocol_sha256": proto_sha,
        "numerical_environment": C.numerical_environment(),
        "rows": rows,
        "synthetic_tests": synthetic,
        "existing_cell_checks": existing,
        "runtime": {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                    "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024},
    }
    C.save_json_atomic(out_json, result)
    print(f"PBR2A_SUFF_DONE rotation={rotation} rows={len(rows)} wall={result['runtime']['wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
