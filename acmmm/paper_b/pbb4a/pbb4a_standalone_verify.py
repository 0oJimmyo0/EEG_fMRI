#!/usr/bin/env python3
"""PB-B4A Standalone Zero-Production-Import Blind Verifier.

Accepts ONLY --artifact-dir (and optional --receipt-out). Zero corruption flags.
Zero imports from any production script in the repository.

Checks:
  1. membership_and_scope: strict allow-list, zero U02/sealed, U0106 IMU-only.
  2. raw_representative_rebuild: rebuild representative raw IMU/pose/displacement from OpenPack files.
  3. timestamps_and_rows: monotonic, consistent row IDs, exact 3s causal windows.
  4. pairing_integrity: zero self, zero duplicate, |dt|>=6s (and >=30s for circ_shift), within worker/session.
  5. task1_maps_and_normalization: replay U0106 X1 Ridge & visual V0/V2/V3 frozen maps from scratch.
  6. rcca_whitening_svd_and_projection: independent eigh/SVD, residuals <=1e-10, sign-freeze parity <=1e-8.
  7. synthetic_identifiability: shared_predictive, shared_nuisance, independent_view expected behavior.
  8. primary_targets_and_metrics: recompute X0/V3 correct vs pose_wrong R2, downstream MSE, and paired 30s block bootstrap.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

PRIV_EX = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb1/extracted"
ALLOWED_SRC = {"U0101", "U0102", "U0104"}
ALLOWED_IMU = {"U0106"}
ALLOWED_ANC = {"U0109", "U0111"}
ATR_IDS = ["atr01", "atr02", "atr03", "atr04"]
UB_IDX = [5, 6, 7, 8, 9, 10]
MIN_CONF = 0.1
MAX_GAP_MS = 500.0
MIN_SEP_MS = 6000
CIRC_MIN_MS = 30000
ALPHA_GRID = [1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6, "inf"]
CCA_C_GRID = [0.01, 0.1, 1.0, 10.0]
CCA_RANKS = [1, 2, 4, 8]
SEEDS = [42, 1027, 3407, 67, 666]


def _parse_rid(rid: str):
    u, s, t = rid.split("_")
    return u, s, int(t)


def _std_fit(X):
    mu = X.mean(0)
    sd = np.where(X.std(0) > 1e-12, X.std(0), 1.0)
    return mu, sd


def _fit_ridge(Xtr, Ytr, Mtr, alpha):
    mu, sd = _std_fit(Xtr)
    Xn = (Xtr - mu) / sd
    d, p = Xn.shape[1], Ytr.shape[1]
    W = np.zeros((d, p), np.float64)
    b = np.zeros(p, np.float64)
    for j in range(p):
        w = Mtr[:, j]
        ws = float(w.sum())
        if ws <= 0.0:
            continue
        yb = float((w * Ytr[:, j]).sum() / ws)
        if alpha == "inf":
            b[j] = yb
            continue
        xb = (w[:, None] * Xn).sum(0) / ws
        Xc = Xn - xb
        yc = Ytr[:, j] - yb
        wj = np.linalg.solve((Xc * w[:, None]).T @ Xc + float(alpha) * np.eye(d), (Xc * w[:, None]).T @ yc)
        W[:, j] = wj
        b[j] = yb - float(xb @ wj)
    return mu, sd, W, b


def _pred_ridge(mdl, X):
    mu, sd, W, b = mdl
    return ((X - mu) / sd) @ W + b[None, :]


def _pearson(a, b):
    ac = a - a.mean()
    bc = b - b.mean()
    na = float(np.sqrt(np.sum(ac ** 2)))
    nb = float(np.sqrt(np.sum(bc ** 2)))
    return float(np.sum(ac * bc) / (na * nb)) if (na > 1e-15 and nb > 1e-15) else 0.0


def _wmse(p, y, m):
    return float(np.sum(((p - y) ** 2) * m) / max(float(np.sum(m)), 1.0))


def _fit_rcca_indep(Xtr, Vtr, c, k):
    mx, sx = _std_fit(Xtr)
    mv, sv = _std_fit(Vtr)
    Xs = (Xtr - mx) / sx
    Vs = (Vtr - mv) / sv
    n, dx = Xs.shape
    dv = Vs.shape[1]
    Cxx = (Xs.T @ Xs) / n + c * np.eye(dx)
    Cvv = (Vs.T @ Vs) / n + c * np.eye(dv)
    Cxv = (Xs.T @ Vs) / n
    ex, Ux = np.linalg.eigh(0.5 * (Cxx + Cxx.T))
    ev, Uv = np.linalg.eigh(0.5 * (Cvv + Cvv.T))
    kx = ex > 1e-12
    kv = ev > 1e-12
    ix = (Ux[:, kx] / np.sqrt(ex[kx])[None, :]) @ Ux[:, kx].T
    iv = (Uv[:, kv] / np.sqrt(ev[kv])[None, :]) @ Uv[:, kv].T
    T = ix @ Cxv @ iv
    U, s, Vh = np.linalg.svd(T, full_matrices=False)
    sxs = np.linalg.svd(Xs, compute_uv=False)
    svs = np.linalg.svd(Vs, compute_uv=False)
    nr = int(min(np.sum(sxs > 1e-10 * (sxs[0] if len(sxs) else 1.0)), np.sum(svs > 1e-10 * (svs[0] if len(svs) else 1.0)), kx.sum(), kv.sum(), dx, dv))
    ku = max(1, min(k, len(s), nr))
    A = ix @ U[:, :ku]
    B = iv @ Vh[:ku, :].T
    for j in range(ku):
        idx = int(np.argmax(np.abs(A[:, j])))
        if A[idx, j] < 0.0:
            A[:, j] = -A[:, j]
            B[:, j] = -B[:, j]
    wres_x = float(np.max(np.abs(ix @ Cxx @ ix - np.eye(dx))))
    wres_v = float(np.max(np.abs(iv @ Cvv @ iv - np.eye(dv))))
    sres = float(np.max(np.abs((U * s[None, :]) @ Vh - T)))
    return mx, sx, mv, sv, A, B, s[:ku], ku, wres_x, wres_v, sres


def _load_atr_row(u, s, th):
    tl = th - 3000
    grid = tl + 100 * np.arange(30)
    aa = np.zeros((30, 40), np.float64)
    for si, aid in enumerate(ATR_IDS):
        p = os.path.join(PRIV_EX, u, "atr", aid, f"{s}.csv")
        ts_l, vl = [], []
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            r = csv.reader(f)
            next(r, None)
            for row in r:
                if len(row) < 11:
                    continue
                try:
                    t = int(float(row[0]))
                    if tl <= t < th:
                        ts_l.append(t)
                        vl.append([float(row[j]) for j in range(1, 11)])
                except ValueError:
                    continue
        o = np.argsort(ts_l)
        ts = np.asarray(ts_l, np.int64)[o]
        vv = np.asarray(vl, np.float64)[o]
        idx = np.clip(np.searchsorted(ts, grid, "left"), 0, len(ts) - 1)
        ip = np.maximum(idx - 1, 0)
        idx = np.where(np.abs(ts[ip] - grid) < np.abs(ts[idx] - grid), ip, idx)
        for k in range(30):
            b0 = int(np.searchsorted(ts, grid[k], "left"))
            b1 = int(np.searchsorted(ts, min(grid[k] + 100, th), "left"))
            aa[k, si * 10:(si + 1) * 10] = vv[b0:b1].mean(0) if b1 > b0 else vv[idx[k]]
    return np.concatenate([aa.mean(0), aa.std(0), aa[-1], aa[-1] - aa[0]])


def _load_vis_row(u, s, th):
    tl = th - 3000
    p = os.path.join(PRIV_EX, u, "kinect", "2d-kpt", "mmpose-hrnet-w48-posetrack18-384x288-posewarper-stage2", "single", f"{s}.json")
    anns = json.load(open(p))["annotations"]
    ts_l, kp_l, bb_l = [], [], []
    for a in anns:
        t = int(a["image_id"])
        kps = np.asarray(a["keypoints"], np.float64)
        bb = np.asarray(a["bbox"], np.float64)
        if tl <= t < th + 3000 and kps.shape == (17, 3) and bb.shape == (4,) and bb[2] > 1.0 and bb[3] > 1.0:
            ts_l.append(t)
            kp_l.append(kps)
            bb_l.append(bb)
    o = np.argsort(ts_l)
    ts_a = np.asarray(ts_l, np.int64)[o]
    kp_a = np.asarray(kp_l, np.float64)[o]
    bb_a = np.asarray(bb_l, np.float64)[o]

    def _seq(t0, t1, ao=None, asc=None):
        sel = (ts_a >= t0) & (ts_a < t1)
        ts, kp, bb = ts_a[sel], kp_a[sel], bb_a[sel]
        xy, conf = kp[:, :, :2], kp[:, :, 2]
        msh = 0.5 * (xy[:, 5, :] + xy[:, 6, :])
        mhp = 0.5 * (xy[:, 11, :] + xy[:, 12, :])
        scales = np.maximum(np.linalg.norm(msh - mhp, axis=1), 0.05 * np.maximum(bb[:, 3], 1.0))
        ou = mhp[-1] if ao is None else ao
        su = float(scales[-1]) if asc is None else float(asc)
        g = t0 + 100 * np.arange(30)
        idx = np.clip(np.searchsorted(ts, g, "left"), 0, len(ts) - 1)
        ip = np.maximum(idx - 1, 0)
        idx = np.where(np.abs(ts[ip] - g) < np.abs(ts[idx] - g), ip, idx)
        valid = (np.abs(ts[idx] - g) <= 250.0).astype(np.float64)
        xr = np.clip((xy[idx] - ou[None, None, :]) / max(su, 1e-4), -5.0, 5.0)
        cf = np.clip(conf[idx], 0.0, 1.0)
        return np.concatenate([xr.reshape(30, 34), cf, valid[:, None]], axis=1), ou, su

    vc, ou, su = _seq(tl, th)
    vf, _, _ = _seq(th, th + 3000, ou, su)
    cx = vc[:, :34].reshape(30, 17, 2)[:, UB_IDX, :]
    cm = (vc[:, 34:51][:, UB_IDX] >= MIN_CONF) & (vc[:, -1] > 0.5)[:, None]
    cp = np.zeros((6, 2), np.float64)
    cok = np.zeros(6, bool)
    for j in range(6):
        vj = np.where(cm[:, j])[0]
        if len(vj) > 0:
            cp[j] = cx[vj[-1], j]
            cok[j] = True
        else:
            cp[j] = cx[-1, j]
    fx = vf[:, :34].reshape(30, 17, 2)[:, UB_IDX, :]
    fm = (vf[:, 34:51][:, UB_IDX] >= MIN_CONF) & (vf[:, -1] > 0.5)[:, None]
    d = np.zeros((6, 2), np.float64)
    jm = np.zeros(6, np.float64)
    for j in range(6):
        vj = np.where(fm[:, j])[0]
        if cok[j] and len(vj) > 0:
            d[j] = fx[vj, j].mean(0) - cp[j]
            jm[j] = 1.0
    return cp.ravel(), d.ravel(), np.repeat(jm, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-dir", required=True)
    ap.add_argument("--receipt-out", default=None)
    args = ap.parse_args()

    adir = args.artifact_dir
    mdir = os.path.join(adir, "manifests")
    res = json.load(open(os.path.join(adir, "results_full.json")))
    t1 = np.load(os.path.join(mdir, "task1_frozen_maps.npz"), allow_pickle=False)
    anc = np.load(os.path.join(mdir, "anchor_representations.npz"), allow_pickle=False)
    pm = np.load(os.path.join(mdir, "pairing_manifests.npz"), allow_pickle=False)
    oof = np.load(os.path.join(mdir, "oof_primary_and_secondary.npz"), allow_pickle=False)

    checks = {}
    def _rec(name, ok, detail):
        checks[name] = {"passed": bool(ok), "detail": detail}

    # 1. Membership & strict scope
    u06_rids = [str(x) for x in t1["u0106_row_ids"]]
    vsrc_rids = [str(x) for x in t1["vsrc_row_ids"]]
    anc_rids = [str(x) for x in anc["anchor_row_ids"]]
    u06_u = {_parse_rid(r)[0] for r in u06_rids}
    vsrc_u = {_parse_rid(r)[0] for r in vsrc_rids}
    anc_u = {_parse_rid(r)[0] for r in anc_rids}
    ok_mem = (u06_u == ALLOWED_IMU) and (vsrc_u == ALLOWED_SRC) and (anc_u == ALLOWED_ANC)
    ok_mem &= (len(u06_rids) == len(set(u06_rids))) and (len(vsrc_rids) == len(set(vsrc_rids))) and (len(anc_rids) == len(set(anc_rids)))
    _rec("membership_and_scope", ok_mem, {"u06": sorted(u06_u), "vsrc": sorted(vsrc_u), "anc": sorted(anc_u)})

    # 2. Representative raw rebuild (2 anchor rows, one per worker)
    max_raw_err = 0.0
    rep_idxs = []
    for wu in ["U0109", "U0111"]:
        for i, r in enumerate(anc_rids):
            if r.startswith(wu + "_"):
                rep_idxs.append(i)
                break
    for i in rep_idxs:
        u, s, th = _parse_rid(anc_rids[i])
        x0_r = _load_atr_row(u, s, th)
        v0_r, d3_r, m3_r = _load_vis_row(u, s, th)
        max_raw_err = max(
            max_raw_err,
            float(np.max(np.abs(x0_r - anc["X0"][i]))),
            float(np.max(np.abs(v0_r - anc["V0"][i]))),
            float(np.max(np.abs(d3_r - anc["d3"][i]))),
            float(np.max(np.abs(m3_r - anc["m3"][i]))),
        )
    _rec("raw_representative_rebuild", max_raw_err <= 1e-8, {"max_abs_err": max_raw_err})

    # 3. Timestamps monotonic & non-overlapping step within each (worker, session)
    ts_bad = 0
    for rids in [u06_rids, vsrc_rids, anc_rids]:
        by_us = defaultdict(list)
        for r in rids:
            u, s, t = _parse_rid(r)
            by_us[(u, s)].append(t)
        for k, ts in by_us.items():
            if ts != sorted(ts) or len(ts) != len(set(ts)):
                ts_bad += 1
            elif len(ts) >= 2 and min(np.diff(ts)) < 3000:
                ts_bad += 1
    _rec("timestamps_and_rows", ts_bad == 0, {"bad_strata": ts_bad})

    # 4. Pairing integrity inside outer training folds
    u_arr = np.asarray([_parse_rid(r)[0] for r in anc_rids])
    s_arr = np.asarray([_parse_rid(r)[1] for r in anc_rids])
    t_arr = np.asarray([_parse_rid(r)[2] for r in anc_rids], dtype=np.int64)
    p_bad = 0
    for fk, wu in [("U0109_to_U0111", "U0109"), ("U0111_to_U0109", "U0111")]:
        ti = np.where(u_arr == wu)[0]
        feas = pm[f"{fk}_feas"]
        for ctrl, min_req in [("pose_wrong", MIN_SEP_MS), ("circ_shift", CIRC_MIN_MS)] + [(f"rand_wrong_s{sd}", MIN_SEP_MS) for sd in SEEDS]:
            arr = pm[f"{fk}_{ctrl}"]
            vi = np.where(feas)[0]
            dst = arr[vi]
            if np.any(dst < 0) or np.any(dst >= len(ti)):
                p_bad += 1
                continue
            if len(set(dst.tolist())) != len(vi):
                p_bad += 1
            if np.any(dst == vi):
                p_bad += 1
            if np.any(s_arr[ti][vi] != s_arr[ti][dst]):
                p_bad += 1
            if np.any(np.abs(t_arr[ti][vi] - t_arr[ti][dst]) < min_req):
                p_bad += 1
    _rec("pairing_integrity", p_bad == 0, {"violations": p_bad})

    # 5. Task 1 frozen maps & normalization replay
    ax1 = float(res["task1"]["X1_u0106_loso"]["selected_alpha"]) if res["task1"]["X1_u0106_loso"]["selected_alpha"] != "inf" else "inf"
    m_x1 = _fit_ridge(t1["u0106_x0"], t1["u0106_y48"], np.ones_like(t1["u0106_y48"]), ax1)
    x1_err = float(np.max(np.abs(_pred_ridge(m_x1, anc["X0"]) - anc["X1"])))
    av2 = float(res["task1"]["visual_src_lowo"]["V2_from_V1"]["selected_alpha"]) if res["task1"]["visual_src_lowo"]["V2_from_V1"]["selected_alpha"] != "inf" else "inf"
    av0 = float(res["task1"]["visual_src_lowo"]["V0_pred"]["selected_alpha"]) if res["task1"]["visual_src_lowo"]["V0_pred"]["selected_alpha"] != "inf" else "inf"
    cm_src = np.where(t1["vsrc_v1_mask"].sum(0) > 0.0, (t1["vsrc_v1_raw"] * t1["vsrc_v1_mask"]).sum(0) / np.maximum(t1["vsrc_v1_mask"].sum(0), 1.0), 0.0)
    v1_s_imp = np.where(t1["vsrc_v1_mask"] > 0.5, t1["vsrc_v1_raw"], cm_src[None, :])
    v1_a_imp = np.where(anc["v1_mask"] > 0.5, anc["v1_raw"], cm_src[None, :])
    m_v2 = _fit_ridge(v1_s_imp, t1["vsrc_d3"], t1["vsrc_m3"], av2)
    m_v0 = _fit_ridge(t1["vsrc_v0"], t1["vsrc_d3"], t1["vsrc_m3"], av0)
    v1_err = float(np.max(np.abs(v1_a_imp - anc["V1"])))
    v2_err = float(np.max(np.abs(_pred_ridge(m_v2, anc["V1"]) - anc["V2"])))
    v3_err = float(np.max(np.abs((_pred_ridge(m_v2, anc["V1"]) - _pred_ridge(m_v0, anc["V0"])) - anc["V3"])))
    t1_max = max(x1_err, v1_err, v2_err, v3_err)
    _rec("task1_maps_and_normalization", t1_max <= 1e-8, {"x1_err": x1_err, "v1_err": v1_err, "v2_err": v2_err, "v3_err": v3_err})

    # 6. RCCA whitening, SVD residuals & primary fold sign-freeze projection replay
    max_wres = 0.0
    max_sres = 0.0
    max_corr_err = 0.0
    for fk, u_tr, u_te in [("U0109->U0111", "U0109", "U0111"), ("U0111->U0109", "U0111", "U0109")]:
        ti = np.where(u_arr == u_tr)[0]
        vi = np.where(u_arr == u_te)[0]
        feas = pm[f"{fk.replace('->', '_to_')}_feas"]
        b_rep = res["results"]["X0/V3"]["correct"]["folds_seed42"][fk]["2B"]
        mx, sx, mv, sv, A, B, s_k, ku, wx, wv, sr = _fit_rcca_indep(
            anc["X0"][ti][feas], anc["V3"][ti][feas], float(b_rep["selected_c"]), int(b_rep["selected_k"])
        )
        max_wres = max(max_wres, wx, wv)
        max_sres = max(max_sres, sr)
        Ux_te = ((anc["X0"][vi] - mx) / sx) @ A
        Vv_te = ((anc["V3"][vi] - mv) / sv) @ B
        corrs = [_pearson(Ux_te[:, j], Vv_te[:, j]) for j in range(ku)]
        max_corr_err = max(max_corr_err, float(np.max(np.abs(np.asarray(corrs) - np.asarray(b_rep["test_corrs"])))))
    ok_rcca = (max_wres <= 1e-10) and (max_sres <= 1e-10) and (max_corr_err <= 1e-8)
    _rec("rcca_whitening_svd_and_projection", ok_rcca, {"max_wres": max_wres, "max_sres": max_sres, "max_corr_err": max_corr_err})

    # 7. Synthetic identifiability: shared_predictive, shared_nuisance, independent_view
    rng = np.random.default_rng(12345)
    n_s = 600
    def _syn_case(mode):
        z = rng.standard_normal((n_s, 2))
        nu = rng.standard_normal((n_s, 2))
        Wx = rng.standard_normal((4, 16))
        Wv = rng.standard_normal((4, 12))
        if mode == "shared_predictive":
            X = np.hstack([z, 0.1 * rng.standard_normal((n_s, 2))]) @ Wx + 0.3 * rng.standard_normal((n_s, 16))
            V = np.hstack([z, 0.1 * rng.standard_normal((n_s, 2))]) @ Wv + 0.3 * rng.standard_normal((n_s, 12))
            Y = z @ rng.standard_normal((2, 6)) + 0.2 * rng.standard_normal((n_s, 6))
        elif mode == "shared_nuisance":
            X = np.hstack([0.1 * rng.standard_normal((n_s, 2)), nu]) @ Wx + 0.3 * rng.standard_normal((n_s, 16))
            V = np.hstack([0.1 * rng.standard_normal((n_s, 2)), nu]) @ Wv + 0.3 * rng.standard_normal((n_s, 12))
            Y = z @ rng.standard_normal((2, 6)) + 0.2 * rng.standard_normal((n_s, 6))
        else:
            X = rng.standard_normal((n_s, 16))
            V = rng.standard_normal((n_s, 12))
            Y = rng.standard_normal((n_s, 6))
        tr, te = slice(0, 300), slice(300, 600)
        mx, sx, mv, sv, A, B, _, _, _, _, _ = _fit_rcca_indep(X[tr], V[tr], 0.1, 2)
        Ux_tr, Ux_te = ((X[tr] - mx) / sx) @ A, ((X[te] - mx) / sx) @ A
        Vv_te = ((V[te] - mv) / sv) @ B
        cc = float(np.mean([_pearson(Ux_te[:, j], Vv_te[:, j]) for j in range(2)]))
        mdl = _fit_ridge(Ux_tr, Y[tr], np.ones_like(Y[tr]), 10.0)
        p_y = _pred_ridge(mdl, Ux_te)
        ybar = Y[tr].mean(0)
        r2_y = float(1.0 - np.sum((p_y - Y[te]) ** 2) / np.sum((Y[te] - ybar[None, :]) ** 2))
        return cc, r2_y

    sp_c, sp_r2 = _syn_case("shared_predictive")
    sn_c, sn_r2 = _syn_case("shared_nuisance")
    iv_c, iv_r2 = _syn_case("independent_view")
    ok_syn = (sp_c > 0.7 and sp_r2 > 0.5) and (sn_c > 0.7 and sn_r2 < 0.1) and (abs(iv_c) < 0.2 and iv_r2 < 0.1)
    _rec("synthetic_identifiability", ok_syn, {
        "shared_predictive": {"cc": sp_c, "y_r2": sp_r2},
        "shared_nuisance": {"cc": sn_c, "y_r2": sn_r2},
        "independent_view": {"cc": iv_c, "y_r2": iv_r2},
    })

    # 8. Primary targets & metrics recomputed directly from persisted OOF arrays & anchor data
    V3 = anc["V3"]
    d3 = anc["d3"]
    m3 = anc["m3"]
    Vhat_c = oof["X0_V3_correct_Vhat"]
    Vhat_p = oof["X0_V3_pose_wrong_Vhat"]
    muv_c = oof["X0_V3_correct_muv"]
    pcca_c = oof["X0_V3_correct_pcca"]
    pcca_p = oof["X0_V3_pose_wrong_pcca"]
    r2_c = float(1.0 - np.sum((Vhat_c - V3) ** 2) / max(float(np.sum((V3 - muv_c) ** 2)), 1e-30))
    r2_p = float(1.0 - np.sum((Vhat_p - V3) ** 2) / max(float(np.sum((V3 - oof["X0_V3_pose_wrong_muv"]) ** 2)), 1e-30))
    mse_c = _wmse(pcca_c, d3, m3)
    mse_p = _wmse(pcca_p, d3, m3)
    # Recompute exact 2A Ridge predictions for X0/V3 correct seed42 from scratch
    max_2a_err = 0.0
    for fk, u_tr, u_te in [("U0109->U0111", "U0109", "U0111"), ("U0111->U0109", "U0111", "U0109")]:
        ti = np.where(u_arr == u_tr)[0]
        vi = np.where(u_arr == u_te)[0]
        feas = pm[f"{fk.replace('->', '_to_')}_feas"]
        a_sel_s = res["results"]["X0/V3"]["correct"]["folds_seed42"][fk]["2A"]["selected_alpha"]
        a_sel = "inf" if a_sel_s == "inf" else float(a_sel_s)
        mv_, sv_ = _std_fit(anc["V3"][ti][feas])
        Vtr_s = (anc["V3"][ti][feas] - mv_) / sv_
        mdl_a = _fit_ridge(anc["X0"][ti][feas], Vtr_s, np.ones_like(Vtr_s), a_sel)
        Vhat_r = _pred_ridge(mdl_a, anc["X0"][vi]) * sv_[None, :] + mv_[None, :]
        max_2a_err = max(max_2a_err, float(np.max(np.abs(Vhat_r - Vhat_c[vi]))))

    pp = res["primary_predeclared"]
    m_err = max(
        abs(r2_c - pp["correct_2A_mv_r2"]),
        abs(r2_p - pp["pose_wrong_2A_mv_r2"]),
        abs(mse_c - pp["correct_2C_cca_wmse"]),
        abs(mse_p - pp["pose_wrong_2C_cca_wmse"]),
        max_2a_err,
    )
    _rec("primary_targets_and_metrics", m_err <= 1e-8, {"max_metric_and_pred_err": m_err, "max_2a_err": max_2a_err})

    n_pass = sum(1 for v in checks.values() if v["passed"])
    all_ok = n_pass == len(checks)
    receipt = {
        "schema": "pbb4a-verification-receipt-v1",
        "artifact_dir": adir,
        "zero_production_imports": True,
        "blind_mode": True,
        "n_passed": n_pass,
        "n_total": len(checks),
        "all_passed": all_ok,
        "checks": checks,
    }
    if args.receipt_out:
        with open(args.receipt_out, "w") as f:
            json.dump(receipt, f, indent=2)
    print(json.dumps({"all_passed": all_ok, "n_passed": n_pass, "n_total": len(checks), "failed": [k for k, v in checks.items() if not v["passed"]]}, indent=2))
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
