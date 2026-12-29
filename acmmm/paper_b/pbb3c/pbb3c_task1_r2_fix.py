#!/usr/bin/env python3
"""PB-B3C Task 1 — Bounded PB-B3B-R2 masked-Ridge corrections.

Fixes per-output weighted Gram matrices, weighted intercepts, and fold-local scaling.
Verifies exact parity against explicit valid-row fits (no mask array).
Compares 3s vs 6s contexts on IDENTICAL cutoff IDs and targets.
Audits pose-matched negative reuse & match-distance distribution.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np

THIS = os.path.dirname(os.path.abspath(__file__))
PBB3BR2_DIR = os.path.join(os.path.dirname(THIS), "pbb3br2")
PBB3A_DIR = os.path.join(os.path.dirname(THIS), "pbb3a")
PBB2B_DIR = os.path.join(os.path.dirname(THIS), "pbb2b")
PBB2A_DIR = os.path.join(os.path.dirname(THIS), "pbb2a")
for p in (PBB3BR2_DIR, PBB3A_DIR, PBB2B_DIR, PBB2A_DIR):
    sys.path.insert(0, p)

import pbb2a_run as H
import pbb2b_run as B
import pbb3br2_run as R2

ALPHA_GRID = [0.1, 1.0, 10.0, 100.0, 1000.0]


def _masked_ridge_exact(X_tr, y_tr, m_tr, users_tr, X_te, alphas=ALPHA_GRID):
    """Per-output weighted Gram matrix + weighted intercept + fold-local scaling."""
    uniq_u = sorted(set(users_tr))
    n_out = y_tr.shape[1]
    d = X_tr.shape[1]
    best_a = alphas[0]; best_loss = float("inf")

    for a in alphas:
        I_d = a * np.eye(d, dtype=np.float64)
        losses = []
        for wu in uniq_u:
            tr_i = np.asarray([u != wu for u in users_tr])
            va_i = ~tr_i
            if not np.any(va_i): continue
            # Fold-local scaling!
            mu_f = X_tr[tr_i].mean(0)
            sd_f = np.maximum(X_tr[tr_i].std(0), 1e-6)
            Xf_tr = ((X_tr[tr_i] - mu_f) / sd_f).astype(np.float64)
            Xf_va = ((X_tr[va_i] - mu_f) / sd_f).astype(np.float64)
            Yf_tr = y_tr[tr_i].astype(np.float64)
            Mf_tr = m_tr[tr_i].astype(np.float64)
            num = 0.0; den = 0.0
            for j in range(n_out):
                w = Mf_tr[:, j]
                ws = float(np.sum(w))
                if ws <= 0:
                    continue
                x_bar = (w[:, None] * Xf_tr).sum(axis=0) / ws
                y_bar = float(np.sum(w * Yf_tr[:, j]) / ws)
                Xc = Xf_tr - x_bar
                yc = Yf_tr[:, j] - y_bar
                G = (Xc * w[:, None]).T @ Xc + I_d
                rhs = (Xc * w[:, None]).T @ yc
                wj = np.linalg.solve(G, rhs)
                pv = (Xf_va - x_bar) @ wj + y_bar
                wv = m_tr[va_i, j].astype(np.float64)
                num += float(np.sum(((pv - y_tr[va_i, j]) ** 2) * wv))
                den += float(np.sum(wv))
            if den > 0:
                losses.append(num / den)
        ml = float(np.mean(losses))
        if ml < best_loss:
            best_loss = ml; best_a = a

    # Full fit with exact per-output weighted Gram, intercept & scaling
    mu = X_tr.mean(0); sd = np.maximum(X_tr.std(0), 1e-6)
    Xtr_n = ((X_tr - mu) / sd).astype(np.float64)
    Xte_n = ((X_te - mu) / sd).astype(np.float64)
    pred = np.zeros((len(X_te), n_out), dtype=np.float64)
    W_all = np.zeros((d, n_out), dtype=np.float64)
    b_all = np.zeros(n_out, dtype=np.float64)
    I_d = best_a * np.eye(d, dtype=np.float64)
    for j in range(n_out):
        w = m_tr[:, j].astype(np.float64)
        ws = float(np.sum(w))
        if ws <= 0:
            continue
        x_bar = (w[:, None] * Xtr_n).sum(axis=0) / ws
        y_bar = float(np.sum(w * y_tr[:, j]) / ws)
        Xc = Xtr_n - x_bar
        yc = y_tr[:, j] - y_bar
        wj = np.linalg.solve((Xc * w[:, None]).T @ Xc + I_d, (Xc * w[:, None]).T @ yc)
        W_all[:, j] = wj
        b_all[j] = y_bar - float(x_bar @ wj)
        pred[:, j] = Xte_n @ wj + b_all[j]
    return pred.astype(np.float32), best_a, best_loss, W_all, b_all


def _verify_vs_explicit_valid_rows(X_tr, y_tr, m_tr, X_te, alpha):
    """Compare weighted-Gram fit against explicit valid-row slicing (zero mask tricks)."""
    mu = X_tr.mean(0); sd = np.maximum(X_tr.std(0), 1e-6)
    Xtr_n = ((X_tr - mu) / sd).astype(np.float64)
    Xte_n = ((X_te - mu) / sd).astype(np.float64)
    I_d = alpha * np.eye(X_tr.shape[1], dtype=np.float64)
    max_diff = 0.0
    for j in range(y_tr.shape[1]):
        # Weighted Gram
        w = m_tr[:, j].astype(np.float64); ws = float(np.sum(w))
        xb = (w[:, None] * Xtr_n).sum(0) / ws; yb = float(np.sum(w * y_tr[:, j]) / ws)
        Xc = Xtr_n - xb; yc = y_tr[:, j] - yb
        wj = np.linalg.solve((Xc * w[:, None]).T @ Xc + I_d, (Xc * w[:, None]).T @ yc)
        p_w = (Xte_n - xb) @ wj + yb
        # Explicit valid-row slicing
        vi = np.where(m_tr[:, j] > 0.5)[0]
        Xv = Xtr_n[vi]; yv = y_tr[vi, j].astype(np.float64)
        xb2 = Xv.mean(0); yb2 = yv.mean()
        Xc2 = Xv - xb2; yc2 = yv - yb2
        wj2 = np.linalg.solve(Xc2.T @ Xc2 + I_d, Xc2.T @ yc2)
        p_e = (Xte_n - xb2) @ wj2 + yb2
        max_diff = max(max_diff, float(np.max(np.abs(p_w - p_e))))
    return max_diff


def main():
    t0 = time.perf_counter()
    # Extract 3s & 6s windows from authorized S1/U02 ONLY (no labels needed except op for pose-neg audit)
    c3_raw, _, _, _, _, _ = R2._extract_all(ctx_s=3.0, stride_ms=3000)
    c6_raw, _, _, _, _, _ = R2._extract_all(ctx_s=6.0, stride_ms=6000)
    S1_3 = R2._to_arrays(c3_raw["S1"]); U02_3 = R2._to_arrays(c3_raw["U02"])
    S1_6 = R2._to_arrays(c6_raw["S1"]); U02_6 = R2._to_arrays(c6_raw["U02"])

    # 1. Replay static, last3, full-context Ridge with corrected per-output weighted Gram + fold-local scaling
    replay = {}
    max_exp_diff = 0.0
    for nm, Xtr, Xte in (
        ("last_frame_ridge", S1_3["ctx"][:, -1, :34], U02_3["ctx"][:, -1, :34]),
        ("last3_ar_ridge", S1_3["ctx"][:, -3:, :34].reshape(len(S1_3["ctx"]), -1), U02_3["ctx"][:, -3:, :34].reshape(len(U02_3["ctx"]), -1)),
        ("full_context_ridge", S1_3["ctx"][:, :, :34].reshape(len(S1_3["ctx"]), -1), U02_3["ctx"][:, :, :34].reshape(len(U02_3["ctx"]), -1)),
    ):
        pr, ba, bl, _, _ = _masked_ridge_exact(Xtr, S1_3["d3"], S1_3["dm3"], S1_3["user"], Xte)
        dm = R2._disp_metrics(pr, U02_3["d3"], U02_3["dm3"])
        ed = _verify_vs_explicit_valid_rows(Xtr, S1_3["d3"], S1_3["dm3"], Xte, ba)
        max_exp_diff = max(max_exp_diff, ed)
        replay[nm] = {"lowo_alpha": ba, "lowo_val_mse": bl, "u02_disp_mse": dm["disp_mse"], "u02_disp_mae": dm["disp_mae"], "explicit_valid_row_max_diff": ed}

    # 2. Compare 3s vs 6s contexts on IDENTICAL cutoff IDs (user, session, t_hi) and targets
    map_s1_3 = {(m[0], m[1], m[3]): i for i, m in enumerate(S1_3["meta"])}
    map_u_3 = {(m[0], m[1], m[3]): i for i, m in enumerate(U02_3["meta"])}
    is1_6, is1_3 = [], []
    for i6, m in enumerate(S1_6["meta"]):
        k = (m[0], m[1], m[3])
        if k in map_s1_3: is1_6.append(i6); is1_3.append(map_s1_3[k])
    iu_6, iu_3 = [], []
    for i6, m in enumerate(U02_6["meta"]):
        k = (m[0], m[1], m[3])
        if k in map_u_3: iu_6.append(i6); iu_3.append(map_u_3[k])
    is1_6 = np.asarray(is1_6); is1_3 = np.asarray(is1_3)
    iu_6 = np.asarray(iu_6); iu_3 = np.asarray(iu_3)

    pr3_c, a3, _, _, _ = _masked_ridge_exact(
        S1_3["ctx"][is1_3, :, :34].reshape(len(is1_3), -1), S1_3["d3"][is1_3], S1_3["dm3"][is1_3],
        [S1_3["user"][i] for i in is1_3], U02_3["ctx"][iu_3, :, :34].reshape(len(iu_3), -1),
    )
    pr6_c, a6, _, _, _ = _masked_ridge_exact(
        S1_6["ctx"][is1_6, :, :34].reshape(len(is1_6), -1), S1_3["d3"][is1_3], S1_3["dm3"][is1_3],
        [S1_3["user"][i] for i in is1_3], U02_6["ctx"][iu_6, :, :34].reshape(len(iu_6), -1),
    )
    m3_c = R2._disp_metrics(pr3_c, U02_3["d3"][iu_3], U02_3["dm3"][iu_3])
    m6_c = R2._disp_metrics(pr6_c, U02_3["d3"][iu_3], U02_3["dm3"][iu_3])

    # 3. Pose-matched negative reuse & match-distance distribution (S1 3s)
    rng = np.random.default_rng(42 + 2000)
    pidx, cov = R2._build_pair_indices(S1_3["meta"], S1_3["cp"], "pose_matched_neg", rng)
    vm = pidx >= 0
    matched_targets = pidx[vm]
    cnt = Counter(matched_targets.tolist())
    dists = np.sqrt(np.sum((S1_3["cp"][vm] - S1_3["cp"][matched_targets]) ** 2, axis=1))
    reuse_counts = np.asarray(list(cnt.values()))
    pose_neg_audit = {
        "n_total": int(len(S1_3["meta"])),
        "n_matched": int(vm.sum()),
        "n_unique_targets_reused": int(len(cnt)),
        "reuse_ratio_unique_over_matched": float(len(cnt) / max(int(vm.sum()), 1)),
        "max_target_reuse": int(reuse_counts.max()),
        "q50_q90_q99_reuse": [float(np.quantile(reuse_counts, q)) for q in (0.5, 0.9, 0.99)],
        "match_l2_dist_q10_q50_q90_q99": [float(np.quantile(dists, q)) for q in (0.1, 0.5, 0.9, 0.99)],
    }

    out = {
        "schema": "pbb3c-task1-r2-corrections-v1",
        "explicit_valid_row_max_diff_overall": max_exp_diff,
        "explicit_valid_row_parity_ok": bool(max_exp_diff <= 1e-10),
        "corrected_masked_ridge_replay_3s": R2._round_keep_tiny(replay),
        "common_cutoff_3s_vs_6s": R2._round_keep_tiny({
            "n_common_s1": int(len(is1_3)),
            "n_common_u02": int(len(iu_3)),
            "ctx_3s_full_ridge": {"lowo_alpha": a3, "disp_mse": m3_c["disp_mse"], "disp_mae": m3_c["disp_mae"]},
            "ctx_6s_full_ridge": {"lowo_alpha": a6, "disp_mse": m6_c["disp_mse"], "disp_mae": m6_c["disp_mae"]},
            "delta_6s_minus_3s_mse": float(m6_c["disp_mse"] - m3_c["disp_mse"]),
        }),
        "pose_matched_neg_audit": R2._round_keep_tiny(pose_neg_audit),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    with open(os.path.join(THIS, "CMJ_PBB3C_TASK1_R2_CORRECTIONS.json"), "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"TASK1_DONE max_exp_diff={max_exp_diff:.2e} common_S1={len(is1_3)} common_U02={len(iu_3)} 3s={m3_c['disp_mse']:.5f} 6s={m6_c['disp_mse']:.5f} wall={out['wall_s']}s")


if __name__ == "__main__":
    main()
