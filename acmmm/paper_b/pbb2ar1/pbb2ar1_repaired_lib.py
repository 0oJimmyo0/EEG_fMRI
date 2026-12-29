#!/usr/bin/env python3
"""PB-B2A-R1 — Repaired event regimes, stratified permutation stats, and audited logreg.

Strictly modular & independently testable. Zero neural models, zero U02 tuning.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr


def classify_event_regime(t_trans_ms: int, cur_start_ms: int, box_start_ms: int, horizon_s: int, window_len_ms: int = 3000) -> dict:
    """Distinguish regimes A (historical oracle), B (cutoff-valid cur_op), C (full window in cur_op)."""
    t_hi = t_trans_ms - horizon_s * 1000
    t_lo = t_hi - window_len_ms
    return {
        "t_lo": t_lo,
        "t_hi": t_hi,
        "A_historical_oracle": (t_lo >= box_start_ms),
        "B_cutoff_valid": (t_lo >= box_start_ms) and (t_hi >= cur_start_ms),
        "C_full_window_cur_op": (t_lo >= cur_start_ms) and (t_hi < t_trans_ms),
        "crosses_earlier_op": (t_lo < cur_start_ms),
    }


def fit_logreg_l2_audited(X: np.ndarray, y: np.ndarray, C: float, n_classes: int = 10, maxiter: int = 500):
    """Exact L2 multinomial logistic regression returning convergence + grad_inf audit."""
    n, d = X.shape
    lam = 1.0 / (C * n)

    def obj_grad(params):
        W = params[:n_classes * d].reshape(n_classes, d)
        b = params[n_classes * d:]
        Z = X @ W.T + b[None, :]
        Z -= np.max(Z, axis=1, keepdims=True)
        E = np.exp(Z)
        P = E / np.sum(E, axis=1, keepdims=True)
        loss = -np.mean(np.log(np.clip(P[np.arange(n), y], 1e-15, 1.0))) + 0.5 * lam * np.sum(W * W)
        G = P.copy()
        G[np.arange(n), y] -= 1.0
        G /= float(n)
        gW = G.T @ X + lam * W
        gb = np.sum(G, axis=0)
        return float(loss), np.concatenate([gW.ravel(), gb])

    x0 = np.zeros(n_classes * d + n_classes, dtype=np.float64)
    res = minimize(obj_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "ftol": 1e-13, "gtol": 1e-8})
    _, g_final = obj_grad(res.x)
    grad_inf = float(np.max(np.abs(g_final)))
    W = res.x[:n_classes * d].reshape(n_classes, d)
    b = res.x[n_classes * d:]
    return W, b, {"success": bool(res.success), "nit": int(res.nit), "grad_inf": grad_inf, "message": str(res.message)}


def stratified_similarity_and_cross_modal(
    Xv: np.ndarray,
    Xi: np.ndarray,
    labels: np.ndarray,
    strata: list,
    boxes: list,
    n_perm: int = 1000,
    seed: int = 42,
    require_distinct_boxes: bool = True,
) -> dict:
    """Repaired whole-observation permutation for BOTH similarity & cross-modal agreement.

    NEVER flattens pair vectors across nodes. Permutes node indices inside each stratum
    and recomputes pair similarity vectors from scratch.
    """
    rng = np.random.default_rng(seed)
    # Row-normalize features (no labels used!)
    Xv_n = Xv / np.maximum(np.linalg.norm(Xv, axis=1, keepdims=True), 1e-12)
    Xi_n = Xi / np.maximum(np.linalg.norm(Xi, axis=1, keepdims=True), 1e-12)

    groups = defaultdict(list)
    for idx, st in enumerate(strata):
        groups[st].append(idx)

    blocks = []
    for st, idxs in groups.items():
        if len(idxs) < 2:
            continue
        ys = labels[idxs]
        if len(set(ys.tolist())) < 2:
            continue
        ii, jj = [], []
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                if (not require_distinct_boxes) or (boxes[idxs[a]] != boxes[idxs[b]]):
                    ii.append(a)
                    jj.append(b)
        if not ii:
            continue
        ii = np.asarray(ii, dtype=np.int64)
        jj = np.asarray(jj, dtype=np.int64)
        sm = (ys[ii] == ys[jj])
        if np.sum(sm) == 0 or np.sum(~sm) == 0:
            continue
        Xv_g = Xv_n[idxs]
        Xi_g = Xi_n[idxs]
        # Precompute node-pair similarity matrix for fast exact node-level permutation
        Sv_g = Xv_g @ Xv_g.T
        Si_g = Xi_g @ Xi_g.T
        blocks.append((ys, ii, jj, Sv_g, Si_g, len(idxs)))

    if not blocks:
        return {"n_strata": 0, "n_pairs": 0}

    def calc_stats(perm_labels_fn=None, perm_imu_fn=None):
        v_same_s = v_diff_s = 0.0
        i_same_s = i_diff_s = 0.0
        n_same = n_diff = 0
        ctx_vd, ctx_id = [], []
        all_sv, all_si = [], []
        for ys, ii, jj, Sv_g, Si_g, m in blocks:
            yp = perm_labels_fn(ys) if perm_labels_fn else ys
            p_idx = perm_imu_fn(m) if perm_imu_fn else np.arange(m)
            sv = Sv_g[ii, jj]
            si = Si_g[p_idx[ii], p_idx[jj]]
            sm = (yp[ii] == yp[jj])
            nsm = ~sm
            if np.any(sm) and np.any(nsm):
                vs = float(np.sum(sv[sm]))
                vd = float(np.sum(sv[nsm]))
                is_ = float(np.sum(si[sm]))
                id_ = float(np.sum(si[nsm]))
                ns = int(np.sum(sm))
                nd = int(np.sum(nsm))
                v_same_s += vs; v_diff_s += vd
                i_same_s += is_; i_diff_s += id_
                n_same += ns; n_diff += nd
                ctx_vd.append(vs / ns - vd / nd)
                ctx_id.append(is_ / ns - id_ / nd)
            all_sv.append(sv)
            all_si.append(si)
        pair_vd = (v_same_s / max(n_same, 1)) - (v_diff_s / max(n_diff, 1))
        pair_id = (i_same_s / max(n_same, 1)) - (i_diff_s / max(n_diff, 1))
        ctx_vd_m = float(np.mean(ctx_vd)) if ctx_vd else 0.0
        ctx_id_m = float(np.mean(ctx_id)) if ctx_id else 0.0
        pv = np.concatenate(all_sv)
        pi = np.concatenate(all_si)
        cm_r = float(spearmanr(pv, pi)[0])
        if not np.isfinite(cm_r):
            cm_r = 0.0
        return pair_vd, pair_id, ctx_vd_m, ctx_id_m, cm_r, n_same + n_diff, n_same, n_diff

    obs_pvd, obs_pid, obs_cvd, obs_cid, obs_cm, n_pairs, n_same, n_diff = calc_stats()

    ge_pvd = ge_pid = ge_cvd = ge_cid = ge_cm = 0
    null_pvd, null_pid, null_cvd, null_cid, null_cm = [], [], [], [], []
    for _ in range(n_perm):
        pvd, pid, cvd, cid, _, _, _, _ = calc_stats(perm_labels_fn=lambda y: rng.permutation(y))
        _, _, _, _, cm_p, _, _, _ = calc_stats(perm_imu_fn=lambda m: rng.permutation(m))
        null_pvd.append(pvd); null_pid.append(pid)
        null_cvd.append(cvd); null_cid.append(cid)
        null_cm.append(cm_p)
        if pvd >= obs_pvd: ge_pvd += 1
        if pid >= obs_pid: ge_pid += 1
        if cvd >= obs_cvd: ge_cvd += 1
        if cid >= obs_cid: ge_cid += 1
        if cm_p >= obs_cm: ge_cm += 1

    n_nodes = sum(b[5] for b in blocks)
    return {
        "n_strata": len(blocks),
        "n_nodes_effective": n_nodes,
        "n_pairs": int(n_pairs),
        "n_same_pairs": int(n_same),
        "n_diff_pairs": int(n_diff),
        "n_perm": n_perm,
        "seed": seed,
        "pair_weighted": {
            "vis_obs": round(obs_pvd, 5),
            "vis_null_mean": round(float(np.mean(null_pvd)), 5),
            "vis_obs_minus_null": round(obs_pvd - float(np.mean(null_pvd)), 5),
            "vis_p_one_sided": round((ge_pvd + 1) / (n_perm + 1), 4),
            "imu_obs": round(obs_pid, 5),
            "imu_null_mean": round(float(np.mean(null_pid)), 5),
            "imu_obs_minus_null": round(obs_pid - float(np.mean(null_pid)), 5),
            "imu_p_one_sided": round((ge_pid + 1) / (n_perm + 1), 4),
        },
        "context_balanced": {
            "vis_obs": round(obs_cvd, 5),
            "vis_null_mean": round(float(np.mean(null_cvd)), 5),
            "vis_obs_minus_null": round(obs_cvd - float(np.mean(null_cvd)), 5),
            "vis_p_one_sided": round((ge_cvd + 1) / (n_perm + 1), 4),
            "imu_obs": round(obs_cid, 5),
            "imu_null_mean": round(float(np.mean(null_cid)), 5),
            "imu_obs_minus_null": round(obs_cid - float(np.mean(null_cid)), 5),
            "imu_p_one_sided": round((ge_cid + 1) / (n_perm + 1), 4),
        },
        "cross_modal_node_perm": {
            "spearman_obs": round(obs_cm, 5),
            "spearman_null_mean": round(float(np.mean(null_cm)), 5),
            "spearman_obs_minus_null": round(obs_cm - float(np.mean(null_cm)), 5),
            "p_one_sided": round((ge_cm + 1) / (n_perm + 1), 4),
        },
    }


def decompose_ll_delta(p_base: np.ndarray, p_alt: np.ndarray, y: np.ndarray, is_can: np.ndarray, s1_counts: np.ndarray) -> dict:
    """Exact additive decomposition of mean(LL_alt - LL_base)."""
    ll_b = -np.log(np.clip(p_base[np.arange(len(y)), y], 1e-15, 1.0))
    ll_a = -np.log(np.clip(p_alt[np.arange(len(y)), y], 1e-15, 1.0))
    diff = ll_a - ll_b
    n = float(len(y))
    m_can = is_can
    m_dev = ~is_can
    m_common = (s1_counts >= 5)
    m_rare = (s1_counts >= 1) & (s1_counts <= 4)
    m_unseen = (s1_counts == 0)
    m_seen = (s1_counts >= 1)
    d_all = float(np.mean(diff))
    def part(m):
        c = float(np.sum(diff[m]) / n)
        return {"n": int(np.sum(m)), "contrib": round(c, 6), "pct_of_total": round(100.0 * c / d_all, 2) if abs(d_all) > 1e-12 else 0.0}
    return {
        "n_total": int(n),
        "d_all": round(d_all, 6),
        "by_canonical_deviation": {"canonical": part(m_can), "deviation": part(m_dev)},
        "by_s1_support": {"seen_all": part(m_seen), "seen_common_ge5": part(m_common), "seen_rare_1_to_4": part(m_rare), "unseen_0": part(m_unseen)},
        "identity_err_can_dev": float(abs((np.sum(diff[m_can]) + np.sum(diff[m_dev])) / n - d_all)),
        "identity_err_support": float(abs((np.sum(diff[m_common]) + np.sum(diff[m_rare]) + np.sum(diff[m_unseen])) / n - d_all)),
    }
