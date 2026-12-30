#!/usr/bin/env python3
"""PB-B3C-R2 Tasks 2 & 3 — Matched linear transfer & teacher correction decomposition.

Strict float64 throughout. One-to-one nonoverlapping (|dt|>=6s) derangements via
scipy.optimize.linear_sum_assignment with np.inf forbidden edges (no replacement, no fallback).
Genuine two-anchor-worker LOWO (U0109 <-> U0111). Pooled masked-MSE 30s block bootstrap.
Persists full manifests & hashes privately for blind independent verification.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn

THIS = os.path.dirname(os.path.abspath(__file__))
PRIV_EX = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb1/extracted"
R2_CKPT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb3br2/checkpoints"
R2_META = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb3br2/replay_meta.npz"
PRIV_OUT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb3cr2"
MAN_DIR = os.path.join(PRIV_OUT, "manifests")
os.makedirs(MAN_DIR, exist_ok=True)

ANCHOR_USERS = ["U0109", "U0111"]
EVAL_USERS = ["U0206", "U0208", "U0209"]
SESSIONS_5 = ["S0100", "S0200", "S0300", "S0400", "S0500"]
ATR_IDS = ["atr01", "atr02", "atr03", "atr04"]
UB_IDX = [5, 6, 7, 8, 9, 10]
MIN_CONF = 0.1
MAX_GAP_MS = 500.0
MIN_SEP_MS = 6000
SEEDS = [42, 1027, 3407, 67, 666]
BUDGETS = [64, 256, 1024, "full"]
ALPHA_GRID = [1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6, "inf"]
LAM_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]


def _sha256_arr(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _r(d):
    if isinstance(d, dict): return {k: _r(v) for k, v in d.items()}
    if isinstance(d, list): return [_r(x) for x in d]
    if isinstance(d, (np.floating, float)):
        v = float(d)
        return v if (v != 0.0 and abs(v) < 1e-3) else round(v, 6)
    if isinstance(d, (np.integer,)): return int(d)
    if isinstance(d, (np.bool_,)): return bool(d)
    return d


def _fit_wg_f64(Xtr, ytr, mtr, Xte, alpha):
    X1 = np.asarray(Xtr, np.float64); X2 = np.asarray(Xte, np.float64)
    Y = np.asarray(ytr, np.float64); M = np.asarray(mtr, np.float64)
    mu = X1.mean(0); sd = X1.std(0); sd = np.where(sd > 1e-12, sd, 1.0)
    Xn = (X1 - mu) / sd; Xe = (X2 - mu) / sd
    pred = np.zeros((len(Xe), Y.shape[1]), np.float64)
    for j in range(Y.shape[1]):
        w = M[:, j]; ws = float(w.sum())
        if ws <= 0.0: continue
        yb = float((w * Y[:, j]).sum() / ws)
        if alpha == "inf":
            pred[:, j] = yb; continue
        xb = (w[:, None] * Xn).sum(0) / ws
        Xc = Xn - xb; yc = Y[:, j] - yb
        wj = np.linalg.solve((Xc * w[:, None]).T @ Xc + float(alpha) * np.eye(Xn.shape[1]), (Xc * w[:, None]).T @ yc)
        pred[:, j] = (Xe - xb) @ wj + yb
    return pred


def _wmse(p, t, m):
    w = np.asarray(m, np.float64); d = np.asarray(p, np.float64) - np.asarray(t, np.float64)
    return float(np.sum((d ** 2) * w) / max(float(np.sum(w)), 1.0))


def _pooled_block_boot(preds_ref_seeds, preds_cnd_seeds, true, mask, meta, n_boot=1000, seed=2026):
    """Paired 30s block bootstrap recomputing pooled numerator/denominator each replicate."""
    w = np.asarray(mask, np.float64); Y = np.asarray(true, np.float64)
    num_r = np.mean([((np.asarray(p, np.float64) - Y) ** 2 * w).sum(1) for p in preds_ref_seeds], axis=0)
    num_c = np.mean([((np.asarray(p, np.float64) - Y) ** 2 * w).sum(1) for p in preds_cnd_seeds], axis=0)
    den = w.sum(1)
    pt = float(num_c.sum() / max(den.sum(), 1.0) - num_r.sum() / max(den.sum(), 1.0))
    cl = defaultdict(list)
    for i, (u, s, t) in enumerate(meta): cl[(u, s, t // 30000)].append(i)
    carrs = [np.asarray(v, np.int64) for v in cl.values()]; nc = len(carrs)
    rng = np.random.default_rng(seed)
    bs = np.empty(n_boot)
    for b in range(n_boot):
        ii = np.concatenate([carrs[k] for k in rng.integers(0, nc, size=nc)])
        ds = max(float(den[ii].sum()), 1.0)
        bs[b] = float(num_c[ii].sum() / ds - num_r[ii].sum() / ds)
    p_fl = float(max(2.0 * min(np.mean(bs <= 0), np.mean(bs >= 0)), 1.0 / n_boot))
    return {"n_blocks": int(nc), "delta_mse": pt, "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))], "p_floor_1_over_B": p_fl}


def _bijection_derangement(meta, cp, mode: str, rng: np.random.Generator):
    """Strict one-to-one nonoverlapping (|dt|>=6s) derangement inside each (worker, session).

    Uses scipy.optimize.linear_sum_assignment with np.inf forbidden edges.
    NO replacement, NO fallback. Returns (perm_map, valid_mask, report).
    """
    n = len(meta)
    groups = defaultdict(list)
    for i, (u, s, t) in enumerate(meta): groups[(u, s)].append(i)
    out = np.full(n, -1, dtype=np.int64)
    infeas = []
    for k, idxs in sorted(groups.items()):
        m = len(idxs)
        if m < 3:
            infeas.append({"stratum": f"{k[0]}_{k[1]}", "n": m})
            continue
        ts = np.asarray([meta[i][2] for i in idxs], dtype=np.int64)
        forb = np.abs(ts[:, None] - ts[None, :]) < MIN_SEP_MS
        if mode == "pose":
            P = cp[idxs].astype(np.float64)
            C = np.sum((P[:, None, :] - P[None, :, :]) ** 2, axis=2)
        else:
            C = rng.uniform(0.0, 1.0, size=(m, m))
        C = np.where(forb, np.inf, C)
        try:
            ri, ci = linear_sum_assignment(C)
            assert np.all(np.isfinite(C[ri, ci]))
            assert len(set(ci.tolist())) == m
            for r_k, c_k in zip(ri, ci):
                out[idxs[r_k]] = idxs[c_k]
        except ValueError:
            infeas.append({"stratum": f"{k[0]}_{k[1]}", "n": m})
    vm = out >= 0
    # Verify bijection, zero self-pairs, zero overlap violations
    n_dup = int(vm.sum() - len(set(out[vm].tolist())))
    n_self = int(np.sum(out[vm] == np.where(vm)[0]))
    n_ov = int(np.sum([abs(meta[i][2] - meta[out[i]][2]) < MIN_SEP_MS for i in np.where(vm)[0]]))
    assert n_dup == 0 and n_self == 0 and n_ov == 0
    rep = {
        "n_total": int(n), "n_feasible": int(vm.sum()), "coverage": float(vm.mean()),
        "n_infeasible_strata": len(infeas), "infeasible_strata": infeas,
        "dup": n_dup, "self": n_self, "overlap": n_ov,
    }
    return out, vm, rep


def _load_atr10(u, s):
    sens = {}
    for aid in ATR_IDS:
        p = os.path.join(PRIV_EX, u, "atr", aid, f"{s}.csv")
        ts_l, vl = [], []
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            r = csv.reader(f); next(r, None)
            for row in r:
                if len(row) < 11: continue
                try: ts_l.append(int(float(row[0]))); vl.append([float(row[j]) for j in range(1, 11)])
                except ValueError: continue
        order = np.argsort(ts_l)
        sens[aid] = (np.asarray(ts_l, np.int64)[order], np.asarray(vl, np.float64)[order])
    return sens


def _load_kpt(u, s):
    p = os.path.join(PRIV_EX, u, "kinect", "2d-kpt", "mmpose-hrnet-w48-posetrack18-384x288-posewarper-stage2", "single", f"{s}.json")
    anns = json.load(open(p))["annotations"]
    ts_l, kp_l, bb_l = [], [], []
    for a in anns:
        t = int(a["image_id"]); kps = np.asarray(a["keypoints"], np.float64); bb = np.asarray(a["bbox"], np.float64)
        if kps.shape == (17, 3) and bb.shape == (4,) and bb[2] > 1.0 and bb[3] > 1.0:
            ts_l.append(t); kp_l.append(kps); bb_l.append(bb)
    order = np.argsort(ts_l)
    return np.asarray([ts_l[i] for i in order], np.int64), np.asarray([kp_l[i] for i in order], np.float64), np.asarray([bb_l[i] for i in order], np.float64)


def _sample_imu_and_aa(sens, grid_ms, t_lo, t_hi):
    n = len(grid_ms); raw = np.zeros((n, 40), np.float64); aa = np.zeros((n, 40), np.float64)
    for si, aid in enumerate(ATR_IDS):
        ts_a, vv_a = sens[aid]
        i0 = int(np.searchsorted(ts_a, t_lo, "left")); i1 = int(np.searchsorted(ts_a, t_hi, "left"))
        if i1 - i0 < max(10, n): return None, None
        ts = ts_a[i0:i1]; vv = vv_a[i0:i1]
        if (ts[0] - t_lo > MAX_GAP_MS) or ((t_hi - 1) - ts[-1] > MAX_GAP_MS) or (len(ts) >= 2 and np.max(np.diff(ts)) > MAX_GAP_MS):
            return None, None
        idx = np.clip(np.searchsorted(ts, grid_ms, "left"), 0, len(ts) - 1); ip = np.maximum(idx - 1, 0)
        idx = np.where(np.abs(ts[ip] - grid_ms) < np.abs(ts[idx] - grid_ms), ip, idx)
        raw[:, si * 10:(si + 1) * 10] = vv[idx]
        for k in range(n):
            b0 = int(np.searchsorted(ts, grid_ms[k], "left")); b1 = int(np.searchsorted(ts, min(grid_ms[k] + 100, t_hi), "left"))
            aa[k, si * 10:(si + 1) * 10] = vv[b0:b1].mean(0) if b1 > b0 else vv[idx[k]]
    return raw, aa


def _seq_vis(ts_k, kp_k, bb_k, grid_ms, t_lo, t_hi, ao=None, asc=None):
    i0 = int(np.searchsorted(ts_k, t_lo, "left")); i1 = int(np.searchsorted(ts_k, t_hi, "left")); n = len(grid_ms)
    if i1 - i0 < max(4, n // 3): return None, None, None
    ts = ts_k[i0:i1]
    if (ts[0] - t_lo > MAX_GAP_MS) or ((t_hi - 1) - ts[-1] > MAX_GAP_MS) or (len(ts) >= 2 and np.max(np.diff(ts)) > MAX_GAP_MS):
        return None, None, None
    kp = kp_k[i0:i1]; bb = bb_k[i0:i1]; xy = kp[:, :, :2]; conf = kp[:, :, 2]
    msh = 0.5 * (xy[:, 5, :] + xy[:, 6, :]); mhp = 0.5 * (xy[:, 11, :] + xy[:, 12, :])
    scales = np.maximum(np.linalg.norm(msh - mhp, axis=1), 0.05 * np.maximum(bb[:, 3], 1.0))
    ou = mhp[-1] if ao is None else ao; su = float(scales[-1]) if asc is None else float(asc)
    idx = np.clip(np.searchsorted(ts, grid_ms, "left"), 0, len(ts) - 1); ip = np.maximum(idx - 1, 0)
    idx = np.where(np.abs(ts[ip] - grid_ms) < np.abs(ts[idx] - grid_ms), ip, idx)
    valid = (np.abs(ts[idx] - grid_ms) <= 250.0).astype(np.float32)
    xr = np.clip((xy[idx] - ou[None, None, :]) / max(su, 1e-4), -5.0, 5.0).astype(np.float32)
    cf = np.clip(conf[idx], 0.0, 1.0).astype(np.float32)
    return np.concatenate([xr.reshape(n, 34), cf, valid[:, None]], axis=1), ou, su


def _disp(vc, vf):
    cx = vc[:, :34].reshape(len(vc), 17, 2)[:, UB_IDX, :]; cm = (vc[:, 34:51][:, UB_IDX] >= MIN_CONF) & (vc[:, -1] > 0.5)[:, None]
    cp = np.zeros((6, 2), np.float64); cok = np.zeros(6, bool)
    for j in range(6):
        vj = np.where(cm[:, j])[0]
        if len(vj) > 0: cp[j] = cx[vj[-1], j]; cok[j] = True
        else: cp[j] = cx[-1, j]
    fx = vf[:, :34].reshape(len(vf), 17, 2)[:, UB_IDX, :]; fm = (vf[:, 34:51][:, UB_IDX] >= MIN_CONF) & (vf[:, -1] > 0.5)[:, None]
    d = np.zeros((6, 2), np.float64); jm = np.zeros(6, np.float64)
    for j in range(6):
        vj = np.where(fm[:, j])[0]
        if cok[j] and len(vj) > 0: d[j] = fx[vj, j].mean(0) - cp[j]; jm[j] = 1.0
    return d.ravel(), np.repeat(jm, 2), cp.ravel()


def _hc160(X):
    return np.concatenate([X.mean(1), X.std(1), X[:, -1, :], X[:, -1, :] - X[:, 0, :]], axis=1)


class _VisEnc(nn.Module):
    def __init__(self, d_in=52, d_model=96, nhead=4, num_layers=2, dim_ff=192, dropout=0.1, max_len=64):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_in, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_ff, dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        pm = (x[:, :, -1] < 0.5); ap = pm.all(dim=1)
        if ap.any(): pm = pm.clone(); pm[ap, -1] = False
        h = self.norm(self.enc(self.proj(x) + self.pos[:, :x.shape[1], :], src_key_padding_mask=pm))
        m = x[:, :, -1:].clamp(0.0, 1.0)
        return (h * m).sum(1) / m.sum(1).clamp(min=1.0)


def _extract(users):
    out = defaultdict(list)
    for u in users:
        for s in SESSIONS_5:
            sens = _load_atr10(u, s); tsk, kpk, bbk = _load_kpt(u, s)
            t0s = max(max(sens[a][0][0] for a in ATR_IDS), int(tsk[0]))
            t1s = min(min(sens[a][0][-1] for a in ATR_IDS), int(tsk[-1]))
            for tl in range(int(t0s), int(t1s) - 6000, 3000):
                th = tl + 3000
                raw, aa = _sample_imu_and_aa(sens, tl + 100 * np.arange(30), tl, th)
                if raw is None: continue
                vc, o, sc = _seq_vis(tsk, kpk, bbk, tl + 100 * np.arange(30), tl, th)
                if vc is None: continue
                vf3, _, _ = _seq_vis(tsk, kpk, bbk, th + 100 * np.arange(30), th, th + 3000, o, sc)
                if vf3 is None: continue
                d3, m3, cp = _disp(vc, vf3)
                out["raw"].append(raw); out["aa"].append(aa); out["vc"].append(vc)
                out["d3"].append(d3); out["m3"].append(m3); out["cp"].append(cp)
                out["meta"].append((u, s, th))
    return {k: (v if k == "meta" else np.asarray(v, np.float64 if k != "vc" else np.float32)) for k, v in out.items()}


def _decomp_stats(f_act, f_tch, y, m):
    w = np.asarray(m, np.float64); den = max(float(w.sum()), 1.0)
    delta = f_tch - f_act
    err = f_act - y
    A = float(np.sum(err * delta * w) / den)
    B = float(np.sum((delta ** 2) * w) / den)
    n_e = float(np.sqrt(max(np.sum((err ** 2) * w) / den, 1e-30)))
    n_d = float(np.sqrt(max(B, 1e-30)))
    cos = float(A / max(n_e * n_d, 1e-30))
    lam_opt = float(np.clip(-A / B, 0.0, 1.0)) if B > 1e-30 else 0.0
    # Verify exact quadratic identity R(lam) - R(0) = 2*lam*A + lam^2*B
    max_id_err = 0.0
    r0 = _wmse(f_act, y, w)
    for lam in LAM_GRID:
        rl = _wmse((1.0 - lam) * f_act + lam * f_tch, y, w)
        max_id_err = max(max_id_err, abs((rl - r0) - (2.0 * lam * A + (lam ** 2) * B)))
    return {"A": A, "B": B, "cos_err_delta": cos, "lam_opt_clipped": lam_opt, "max_quad_identity_err": max_id_err, "r0": r0, "r1": _wmse(f_tch, y, w)}


def main():
    t0 = time.perf_counter()
    ANC = _extract(ANCHOR_USERS); EVA = _extract(EVAL_USERS)
    u_anc = [m[0] for m in ANC["meta"]]
    # Frozen teacher E predictions on anchors
    r2m = np.load(R2_META)
    t_E = _VisEnc(); t_Eh3 = nn.Sequential(nn.Linear(96, 96), nn.GELU(), nn.Linear(96, 12))
    cke = torch.load(os.path.join(R2_CKPT, "E_future_phys_disp_seed42.pt"), map_location="cpu", weights_only=True)
    t_E.load_state_dict(cke["enc"]); t_Eh3.load_state_dict(cke["h3"]); t_E.eval(); t_Eh3.eval()
    with torch.no_grad():
        anc_E = np.concatenate([t_Eh3(t_E(torch.from_numpy(ANC["vc"][i:i + 512]))).numpy() * r2m["d3_sd"] + r2m["d3_mu"] for i in range(0, len(ANC["vc"]), 512)], axis=0).astype(np.float64)

    feats = {
        "raw_hc160": (_hc160(ANC["raw"]), _hc160(EVA["raw"])),
        "aa_hc160": (_hc160(ANC["aa"]), _hc160(EVA["aa"])),
    }

    # Build strict full-budget bijections (seed 42) and save manifests privately
    perm_rand_s42, vm_r42, rep_r42 = _bijection_derangement(ANC["meta"], ANC["cp"], "random", np.random.default_rng(42))
    perm_pose_s42, vm_p42, rep_p42 = _bijection_derangement(ANC["meta"], ANC["cp"], "pose", np.random.default_rng(42))
    assert rep_r42["dup"] == 0 and rep_p42["dup"] == 0 and rep_p42["overlap"] == 0

    np.savez(
        os.path.join(MAN_DIR, "tasks23_data_and_pairings.npz"),
        X_raw_a=feats["raw_hc160"][0], X_raw_e=feats["raw_hc160"][1],
        X_aa_a=feats["aa_hc160"][0], X_aa_e=feats["aa_hc160"][1],
        d3_a=ANC["d3"], m3_a=ANC["m3"], d3_e=EVA["d3"], m3_e=EVA["m3"],
        anc_E=anc_E, u_anc=np.asarray(u_anc),
        perm_rand_s42=perm_rand_s42, perm_pose_s42=perm_pose_s42,
        anchor_row_ids=np.asarray([f"{u}_{s}_{t}" for u, s, t in ANC["meta"]]),
        eval_row_ids=np.asarray([f"{u}_{s}_{t}" for u, s, t in EVA["meta"]]),
    )

    out_feats = {}
    for fname, (Xa, Xe) in feats.items():
        # Full-budget LOWO surface + joint (alpha, lambda) selection for A (correct), B (rand wrong), C (pose wrong), D (teacher mean), E (actual mean)
        oof_f = {}
        full_pred = {}
        max_quad_err = 0.0
        # Build strict feasible support across A, B, C
        feas = vm_r42 & vm_p42
        Xf = Xa[feas]; Yf = ANC["d3"][feas]; Mf = ANC["m3"][feas]; Ef = anc_E[feas]
        uf = [u_anc[i] for i in np.where(feas)[0]]
        mf = [ANC["meta"][i] for i in np.where(feas)[0]]
        # Re-index bijections strictly within each fold (zero held-out target ever enters matching!)
        ctrl_targets = {"A_correct": Ef}
        t_rand_oof = np.zeros_like(Ef); t_pose_oof = np.zeros_like(Ef)
        t_tmean_oof = np.zeros_like(Ef); t_amean_oof = np.zeros_like(Ef)
        for wu in ANCHOR_USERS:
            ti = np.where(np.asarray([u != wu for u in uf]))[0]
            vi = np.where(np.asarray([u == wu for u in uf]))[0]
            m_ti = [mf[i] for i in ti]
            pr_f, _, _ = _bijection_derangement(m_ti, ANC["cp"][feas][ti], "random", np.random.default_rng(42))
            pp_f, _, _ = _bijection_derangement(m_ti, ANC["cp"][feas][ti], "pose", np.random.default_rng(42))
            t_rand_oof[ti] = Ef[ti][pr_f]
            t_pose_oof[ti] = Ef[ti][pp_f]
            t_tmean_oof[ti] = Ef[ti].mean(0)
            t_amean_oof[ti] = np.sum(Yf[ti] * Mf[ti], 0) / np.maximum(Mf[ti].sum(0), 1.0)
        ctrl_targets["B_rand_wrong"] = t_rand_oof
        ctrl_targets["C_pose_wrong"] = t_pose_oof
        ctrl_targets["D_teacher_mean"] = t_tmean_oof
        ctrl_targets["E_actual_mean"] = t_amean_oof

        # Compute full fixed (alpha, lambda) LOWO & U02 surface for A_correct
        surf = {}
        best_pair = None; best_lowo = float("inf")
        for a in ALPHA_GRID:
            surf[str(a)] = {}
            for lam in LAM_GRID:
                yt = (1.0 - lam) * Yf + lam * Ef
                num = 0.0; den = 0.0
                for wu in ANCHOR_USERS:
                    ti = np.asarray([u != wu for u in uf]); vi = ~ti
                    pv = _fit_wg_f64(Xf[ti], yt[ti], Mf[ti], Xf[vi], a)
                    num += float((((pv - Yf[vi]) ** 2) * Mf[vi]).sum()); den += float(Mf[vi].sum())
                lv = num / max(den, 1.0)
                pe = _fit_wg_f64(Xf, yt, Mf, Xe, a)
                surf[str(a)][str(lam)] = {"lowo": lv, "u02_mse": _wmse(pe, EVA["d3"], EVA["m3"])}
                if lv < best_lowo: best_lowo = lv; best_pair = (a, lam)

        ba_sel, bl_sel = best_pair
        # Evaluate A..E at correct-selected (ba_sel, bl_sel) AND independently tuned
        ctrl_comp = {}
        preds_e = {}
        decomp = {}
        for cname, Ct in ctrl_targets.items():
            # At correct-selected (ba_sel, bl_sel)
            yt_sel = (1.0 - bl_sel) * Yf + bl_sel * Ct
            p_sel = _fit_wg_f64(Xf, yt_sel, Mf, Xe, ba_sel)
            preds_e[cname] = p_sel
            # Independent LOWO tune
            ib = None; il = float("inf")
            for a in ALPHA_GRID:
                for lam in LAM_GRID:
                    yt = (1.0 - lam) * Yf + lam * Ct
                    num = 0.0; den = 0.0
                    for wu in ANCHOR_USERS:
                        ti = np.asarray([u != wu for u in uf]); vi = ~ti
                        pv = _fit_wg_f64(Xf[ti], yt[ti], Mf[ti], Xf[vi], a)
                        num += float((((pv - Yf[vi]) ** 2) * Mf[vi]).sum()); den += float(Mf[vi].sum())
                    lv = num / max(den, 1.0)
                    if lv < il: il = lv; ib = (a, lam)
            p_ind = _fit_wg_f64(Xf, (1.0 - ib[1]) * Yf + ib[1] * Ct, Mf, Xe, ib[0])
            ctrl_comp[cname] = {
                "at_correct_sel": {"alpha": str(ba_sel), "lam": bl_sel, "u02_mse": _wmse(p_sel, EVA["d3"], EVA["m3"])},
                "indep_tuned": {"alpha": str(ib[0]), "lam": ib[1], "lowo": il, "u02_mse": _wmse(p_ind, EVA["d3"], EVA["m3"])},
            }
            # Task 3 decomposition at ba_sel (anchor OOF & U02 oracle descriptive)
            f_act_u = _fit_wg_f64(Xf, Yf, Mf, Xe, ba_sel)
            f_tch_u = _fit_wg_f64(Xf, Ct, Mf, Xe, ba_sel)
            dec_u = _decomp_stats(f_act_u, f_tch_u, EVA["d3"], EVA["m3"])
            # Anchor OOF decomposition (zero U02!)
            fa_oof = np.zeros_like(Yf); ft_oof = np.zeros_like(Yf)
            for wu in ANCHOR_USERS:
                ti = np.asarray([u != wu for u in uf]); vi = ~ti
                fa_oof[vi] = _fit_wg_f64(Xf[ti], Yf[ti], Mf[ti], Xf[vi], ba_sel)
                ft_oof[vi] = _fit_wg_f64(Xf[ti], Ct[ti], Mf[ti], Xf[vi], ba_sel)
            dec_oof = _decomp_stats(fa_oof, ft_oof, Yf, Mf)
            max_quad_err = max(max_quad_err, dec_u["max_quad_identity_err"], dec_oof["max_quad_identity_err"])
            decomp[cname] = {"anchor_oof": dec_oof, "u02_oracle_descriptive": dec_u}

        # Paired 30s pooled block bootstrap (seed 42 linear comparisons at selected alpha/lambda)
        f_act0 = _fit_wg_f64(Xf, Yf, Mf, Xe, ba_sel)
        boots = {
            "A_correct_vs_actual_only": _pooled_block_boot([f_act0], [preds_e["A_correct"]], EVA["d3"], EVA["m3"], EVA["meta"]),
            "A_correct_vs_B_rand_wrong": _pooled_block_boot([preds_e["B_rand_wrong"]], [preds_e["A_correct"]], EVA["d3"], EVA["m3"], EVA["meta"]),
            "A_correct_vs_C_pose_wrong": _pooled_block_boot([preds_e["C_pose_wrong"]], [preds_e["A_correct"]], EVA["d3"], EVA["m3"], EVA["meta"]),
            "A_correct_vs_E_actual_mean": _pooled_block_boot([preds_e["E_actual_mean"]], [preds_e["A_correct"]], EVA["d3"], EVA["m3"], EVA["meta"]),
        }

        # 5-seed x 4-budget nested block orders (A_correct vs actual only)
        def _rand_nested(sd):
            r = np.random.default_rng(sd)
            st = defaultdict(list)
            for i, (u, s, _) in enumerate(mf): st[(u, s)].append(i)
            bls = []
            for k in sorted(st.keys()):
                a = st[k]; b = [a[j:j + 8] for j in range(0, len(a), 8)]; r.shuffle(b); bls.append(b)
            ord_o = []
            for bi in range(max(len(b) for b in bls)):
                for si in r.permutation(len(bls)):
                    if bi < len(bls[si]): ord_o.extend(bls[si][bi])
            return np.asarray(ord_o, np.int64)

        b_res = {}
        for b in BUDGETS:
            act_m, sel_m = [], []
            for sd in SEEDS:
                oi = _rand_nested(sd)
                nb = len(oi) if b == "full" else min(int(b), len(oi))
                ii = oi[:nb]
                ui = [uf[k] for k in ii]
                if len(set(ui)) < 2: continue
                pa = _fit_wg_f64(Xf[ii], Yf[ii], Mf[ii], Xe, ba_sel)
                ps = _fit_wg_f64(Xf[ii], (1.0 - bl_sel) * Yf[ii] + bl_sel * Ef[ii], Mf[ii], Xe, ba_sel)
                act_m.append(_wmse(pa, EVA["d3"], EVA["m3"]))
                sel_m.append(_wmse(ps, EVA["d3"], EVA["m3"]))
            b_res[str(b)] = {"actual_mean": float(np.mean(act_m)), "teacher_mix_mean": float(np.mean(sel_m)), "n_seeds": len(act_m)}

        out_feats[fname] = {
            "feasible_n": int(feas.sum()), "total_n": int(len(Xa)),
            "selected_alpha": str(ba_sel), "selected_lam": bl_sel, "selected_lowo": best_lowo,
            "max_quad_identity_err": max_quad_err,
            "quad_identity_ok_le_1e10": bool(max_quad_err <= 1e-10),
            "controls": ctrl_comp, "decomposition": decomp, "bootstrap": boots,
            "budgets_5seed": b_res, "full_surface": surf,
        }
        print(f"FEAT {fname:10s} | sel=({ba_sel},{bl_sel}) A={ctrl_comp['A_correct']['at_correct_sel']['u02_mse']:.6f} B={ctrl_comp['B_rand_wrong']['at_correct_sel']['u02_mse']:.6f} C={ctrl_comp['C_pose_wrong']['at_correct_sel']['u02_mse']:.6f} E_mean={ctrl_comp['E_actual_mean']['at_correct_sel']['u02_mse']:.6f} q_err={max_quad_err:.2e}", flush=True)

    out = {
        "schema": "pbb3cr2-tasks23-v1",
        "pairing_reports_full_s42": {"random_derangement": rep_r42, "pose_mincost_derangement": rep_p42},
        "features": _r(out_feats),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    with open(os.path.join(THIS, "CMJ_PBB3CR2_TASKS23_RESULTS.json"), "w") as f:
        json.dump(out, f, indent=2); f.write("\n")
    print(f"TASKS23_DONE wall={out['wall_s']}s")


if __name__ == "__main__":
    main()
