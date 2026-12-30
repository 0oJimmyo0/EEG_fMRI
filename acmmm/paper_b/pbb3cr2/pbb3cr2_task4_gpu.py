#!/usr/bin/env python3
"""PB-B3C-R2 Task 4 — Strict fold-isolated neural probe reversal.

Full budget only, existing C/D/E architectures, correct/random_wrong/pose_wrong,
5 paired seeds [42, 1027, 3407, 67, 666].
For EACH LOWO fold (U0109-only, U0111-only): fits normalization, target stats,
one-to-one pairings, encoder, and probe EXCLUSIVELY on the training worker.
Persists fold checkpoints, membership manifests, and SHA-256 hashes privately.
Reports native C/E, full alpha curves, fixed common alphas {100,1k,10k,100k},
prediction norms, spectra, effective df tr[K(K+alpha*I)^-1], and alpha inversion.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import time
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS = os.path.dirname(os.path.abspath(__file__))
PRIV_EX = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb1/extracted"
R2_CKPT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb3br2/checkpoints"
R2_META = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb3br2/replay_meta.npz"
PRIV_OUT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb3cr2"
CKPT_DIR = os.path.join(PRIV_OUT, "checkpoints")
MAN_DIR = os.path.join(PRIV_OUT, "manifests")
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(MAN_DIR, exist_ok=True)

ANCHOR_USERS = ["U0109", "U0111"]
EVAL_USERS = ["U0206", "U0208", "U0209"]
SESSIONS_5 = ["S0100", "S0200", "S0300", "S0400", "S0500"]
ATR_IDS = ["atr01", "atr02", "atr03", "atr04"]
UB_IDX = [5, 6, 7, 8, 9, 10]
MIN_CONF = 0.1
MAX_GAP_MS = 500.0
MIN_SEP_MS = 6000
D_IMU = 41
D_VIS = 52
SEEDS = [42, 1027, 3407, 67, 666]
ALPHA_GRID = [100.0, 1000.0, 10000.0, 100000.0]


def _sha(a):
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


def _set_seed(sd):
    np.random.seed(sd); torch.manual_seed(sd)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(sd)


def _bijection_derangement(meta, cp, mode, rng):
    n = len(meta); groups = defaultdict(list)
    for i, (u, s, t) in enumerate(meta): groups[(u, s)].append(i)
    out = np.full(n, -1, np.int64)
    for k, idxs in sorted(groups.items()):
        m = len(idxs)
        ts = np.asarray([meta[i][2] for i in idxs], np.int64)
        forb = np.abs(ts[:, None] - ts[None, :]) < MIN_SEP_MS
        if mode == "pose":
            P = cp[idxs].astype(np.float64)
            C = np.sum((P[:, None, :] - P[None, :, :]) ** 2, axis=2)
        else:
            C = rng.uniform(0.0, 1.0, size=(m, m))
        ri, ci = linear_sum_assignment(np.where(forb, np.inf, C))
        for r_k, c_k in zip(ri, ci): out[idxs[r_k]] = idxs[c_k]
    assert np.all(out >= 0) and len(set(out.tolist())) == n
    assert np.all(out != np.arange(n))
    return out


def _fit_wg_and_edf_f64(Xtr, ytr, mtr, Xte, alpha):
    """Float64 weighted-Gram Ridge + mean effective df tr[K(K+alpha*I)^-1] per valid output."""
    X1 = np.asarray(Xtr, np.float64); X2 = np.asarray(Xte, np.float64)
    Y = np.asarray(ytr, np.float64); M = np.asarray(mtr, np.float64)
    mu = X1.mean(0); sd = X1.std(0); sd = np.where(sd > 1e-12, sd, 1.0)
    Xn = (X1 - mu) / sd; Xe = (X2 - mu) / sd
    pred = np.zeros((len(Xe), Y.shape[1]), np.float64)
    edfs = []
    for j in range(Y.shape[1]):
        w = M[:, j]; ws = float(w.sum())
        if ws <= 0: continue
        yb = float((w * Y[:, j]).sum() / ws)
        xb = (w[:, None] * Xn).sum(0) / ws
        Xc = Xn - xb; yc = Y[:, j] - yb
        S = (Xc * w[:, None]).T @ Xc
        # Effective df = sum_i eig_i / (eig_i + alpha) == tr[K(K + alpha*I)^-1]
        eigs = np.maximum(np.linalg.eigvalsh(S), 0.0)
        edfs.append(float(np.sum(eigs / (eigs + float(alpha)))))
        wj = np.linalg.solve(S + float(alpha) * np.eye(Xn.shape[1]), (Xc * w[:, None]).T @ yc)
        pred[:, j] = (Xe - xb) @ wj + yb
    return pred, float(np.mean(edfs))


def _invert_alpha_for_edf(Xtr, mtr, target_edf):
    """Numerically invert mean effective df to find matching Ridge alpha."""
    X1 = np.asarray(Xtr, np.float64); M = np.asarray(mtr, np.float64)
    mu = X1.mean(0); sd = X1.std(0); sd = np.where(sd > 1e-12, sd, 1.0)
    Xn = (X1 - mu) / sd
    # Use pooled spectrum for fast monotonic bisection
    eigs_list = []
    for j in range(M.shape[1]):
        w = M[:, j]; ws = float(w.sum())
        if ws <= 0: continue
        xb = (w[:, None] * Xn).sum(0) / ws
        Xc = Xn - xb
        eigs_list.append(np.maximum(np.linalg.eigvalsh((Xc * w[:, None]).T @ Xc), 0.0))
    lo, hi = -2.0, 9.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        a = 10.0 ** mid
        edf = float(np.mean([np.sum(e / (e + a)) for e in eigs_list]))
        if edf > target_edf: lo = mid
        else: hi = mid
    return float(10.0 ** (0.5 * (lo + hi)))


def _wmse(p, t, m):
    w = np.asarray(m, np.float64); d = np.asarray(p, np.float64) - np.asarray(t, np.float64)
    return float(np.sum((d ** 2) * w) / max(float(w.sum()), 1.0))


def _spec_stats(Z):
    Zc = Z - Z.mean(0, keepdims=True)
    _, s, _ = np.linalg.svd(Zc, full_matrices=False)
    p = s / max(float(s.sum()), 1e-12); pp = p[p > 1e-12]
    e = s ** 2; es = max(float(e.sum()), 1e-12)
    return float(np.exp(-np.sum(pp * np.log(pp)))), float(e[0] / es), float(e[:5].sum() / es)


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
        sens[aid] = (np.asarray(ts_l, np.int64)[order], np.asarray(vl, np.float32)[order])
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


def _sample_imu(sens, grid_ms, t_lo, t_hi):
    n = len(grid_ms); feats = np.zeros((n, 40), np.float32); valid = np.ones(n, np.float32)
    for si, aid in enumerate(ATR_IDS):
        ts_a, vv_a = sens[aid]
        i0 = int(np.searchsorted(ts_a, t_lo, "left")); i1 = int(np.searchsorted(ts_a, t_hi, "left"))
        if i1 - i0 < max(10, n): return None
        ts = ts_a[i0:i1]
        if (ts[0] - t_lo > MAX_GAP_MS) or ((t_hi - 1) - ts[-1] > MAX_GAP_MS) or (len(ts) >= 2 and np.max(np.diff(ts)) > MAX_GAP_MS): return None
        idx = np.clip(np.searchsorted(ts, grid_ms, "left"), 0, len(ts) - 1); ip = np.maximum(idx - 1, 0)
        idx = np.where(np.abs(ts[ip] - grid_ms) < np.abs(ts[idx] - grid_ms), ip, idx)
        valid *= (np.abs(ts[idx] - grid_ms) <= 200.0).astype(np.float32)
        feats[:, si * 10:(si + 1) * 10] = vv_a[i0:i1][idx]
    return np.concatenate([feats, valid[:, None]], axis=1)


def _seq_vis(ts_k, kp_k, bb_k, grid_ms, t_lo, t_hi, ao=None, asc=None):
    i0 = int(np.searchsorted(ts_k, t_lo, "left")); i1 = int(np.searchsorted(ts_k, t_hi, "left")); n = len(grid_ms)
    if i1 - i0 < max(4, n // 3): return None, None, None
    ts = ts_k[i0:i1]
    if (ts[0] - t_lo > MAX_GAP_MS) or ((t_hi - 1) - ts[-1] > MAX_GAP_MS) or (len(ts) >= 2 and np.max(np.diff(ts)) > MAX_GAP_MS): return None, None, None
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
    cp = np.zeros((6, 2), np.float32); cok = np.zeros(6, bool)
    for j in range(6):
        vj = np.where(cm[:, j])[0]
        if len(vj) > 0: cp[j] = cx[vj[-1], j]; cok[j] = True
        else: cp[j] = cx[-1, j]
    fx = vf[:, :34].reshape(len(vf), 17, 2)[:, UB_IDX, :]; fm = (vf[:, 34:51][:, UB_IDX] >= MIN_CONF) & (vf[:, -1] > 0.5)[:, None]
    d = np.zeros((6, 2), np.float32); jm = np.zeros(6, np.float32)
    for j in range(6):
        vj = np.where(fm[:, j])[0]
        if cok[j] and len(vj) > 0: d[j] = fx[vj, j].mean(0) - cp[j]; jm[j] = 1.0
    return d.ravel().astype(np.float32), np.repeat(jm, 2).astype(np.float32), cp.ravel().astype(np.float32)


class MaskedTemporalTransformer(nn.Module):
    def __init__(self, d_in, d_model=96, nhead=4, num_layers=2, dim_ff=192, dropout=0.1, max_len=64):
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


@torch.no_grad()
def _encode(enc, X, device, bs=512):
    enc.eval()
    return np.concatenate([enc(torch.from_numpy(X[i:i + bs]).to(device)).cpu().numpy() for i in range(0, len(X), bs)], axis=0)


def _train_arm(mode, Xtr, tgt, mtr, sd, epochs, device):
    _set_seed(sd)
    enc = MaskedTemporalTransformer(D_IMU).to(device)
    if mode in ("direct_disp", "vis_phys"):
        head = nn.Sequential(nn.Linear(96, 96), nn.GELU(), nn.Linear(96, tgt.shape[1])).to(device)
    else:
        head = nn.Sequential(nn.Linear(96, 192), nn.LayerNorm(192), nn.GELU(), nn.Linear(192, tgt.shape[1])).to(device)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=1e-3, weight_decay=0.01)
    Xt = torch.from_numpy(Xtr).to(device); yt = torch.from_numpy(tgt.astype(np.float32)).to(device)
    mt = torch.from_numpy(mtr.astype(np.float32)).to(device) if mtr is not None else None
    rng = np.random.default_rng(sd + 1000)
    n = len(Xtr); bs = min(64, n)
    for _ in range(epochs):
        perm = rng.permutation(n)
        for s0 in range(0, n, bs):
            bi = perm[s0:s0 + bs]; opt.zero_grad()
            pr = head(enc(Xt[bi]))
            if mode == "direct_disp":
                loss = (((pr - yt[bi]) ** 2) * mt[bi]).sum() / mt[bi].sum().clamp(min=1.0)
            else:
                loss = F.mse_loss(pr, yt[bi])
            loss.backward(); opt.step()
    enc.eval(); head.eval()
    return enc, head


def _extract(users):
    out = defaultdict(list)
    for u in users:
        for s in SESSIONS_5:
            sens = _load_atr10(u, s); tsk, kpk, bbk = _load_kpt(u, s)
            t0s = max(max(sens[a][0][0] for a in ATR_IDS), int(tsk[0]))
            t1s = min(min(sens[a][0][-1] for a in ATR_IDS), int(tsk[-1]))
            for tl in range(int(t0s), int(t1s) - 6000, 3000):
                th = tl + 3000
                xi = _sample_imu(sens, tl + 100 * np.arange(30), tl, th)
                if xi is None: continue
                vc, o, sc = _seq_vis(tsk, kpk, bbk, tl + 100 * np.arange(30), tl, th)
                if vc is None: continue
                vf3, _, _ = _seq_vis(tsk, kpk, bbk, th + 100 * np.arange(30), th, th + 3000, o, sc)
                if vf3 is None: continue
                d3, m3, cp = _disp(vc, vf3)
                out["imu"].append(xi); out["vc"].append(vc); out["d3"].append(d3); out["m3"].append(m3); out["cp"].append(cp); out["meta"].append((u, s, th))
    return {k: (v if k == "meta" else np.asarray(v, np.float32)) for k, v in out.items()}


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PBB3CR2_TASK4 START device={device} seeds={SEEDS}", flush=True)

    ANC = _extract(ANCHOR_USERS); EVA = _extract(EVAL_USERS)
    u_anc = np.asarray([m[0] for m in ANC["meta"]])
    row_ids_anc = np.asarray([f"{u}_{s}_{t}" for u, s, t in ANC["meta"]])

    # Frozen visual teachers (U0101/0102/0104 ONLY)
    r2m = np.load(R2_META)
    t_E = MaskedTemporalTransformer(D_VIS).to(device); t_Eh3 = nn.Sequential(nn.Linear(96, 96), nn.GELU(), nn.Linear(96, 12)).to(device)
    cke = torch.load(os.path.join(R2_CKPT, "E_future_phys_disp_seed42.pt"), map_location=device, weights_only=True)
    t_E.load_state_dict(cke["enc"]); t_Eh3.load_state_dict(cke["h3"]); t_E.eval(); t_Eh3.eval()
    t_G = MaskedTemporalTransformer(D_VIS).to(device)
    ckg = torch.load(os.path.join(R2_CKPT, "G_jepa_token_correct_seed42.pt"), map_location=device, weights_only=True)
    t_G.load_state_dict(ckg["enc"]); t_G.eval()
    with torch.no_grad():
        z_inst = _encode(t_G, ANC["vc"], device)
        e_phys = (t_Eh3(torch.from_numpy(_encode(t_E, ANC["vc"], device)).to(device)).cpu().numpy() * r2m["d3_sd"] + r2m["d3_mu"]).astype(np.float32)

    # STRICT FOLD ISOLATION: fit norm, target stats, pairings, encoder, and probe INSIDE each fold!
    fold_manifests = {}
    for wu in ANCHOR_USERS:
        tr_i = np.where(u_anc != wu)[0]; va_i = np.where(u_anc == wu)[0]
        mu_f = ANC["imu"][tr_i, :, :40].mean((0, 1))
        sd_f = np.maximum(ANC["imu"][tr_i, :, :40].std((0, 1)), 1e-6)
        fold_manifests[f"holdout_{wu}"] = {
            "train_workers": sorted(set(u_anc[tr_i].tolist())),
            "val_workers": sorted(set(u_anc[va_i].tolist())),
            "n_train": int(len(tr_i)), "n_val": int(len(va_i)),
            "train_rows_sha256": _sha(row_ids_anc[tr_i]),
            "val_rows_sha256": _sha(row_ids_anc[va_i]),
            "mu_imu_sha256": _sha(mu_f),
            "sd_imu_sha256": _sha(sd_f),
        }
    with open(os.path.join(MAN_DIR, "task4_fold_manifest.json"), "w") as f:
        json.dump(fold_manifests, f, indent=2); f.write("\n")

    # Full-anchor normalization (ONLY for final refit after fold-isolated LOWO selection!)
    mu_full = ANC["imu"][:, :, :40].mean((0, 1)); sd_full = np.maximum(ANC["imu"][:, :, :40].std((0, 1)), 1e-6)
    Xa_full = ANC["imu"].copy(); Xa_full[:, :, :40] = np.clip((Xa_full[:, :, :40] - mu_full) / sd_full, -10, 10)
    Xe_full = EVA["imu"].copy(); Xe_full[:, :, :40] = np.clip((Xe_full[:, :, :40] - mu_full) / sd_full, -10, 10)
    cnt_f = np.maximum(ANC["m3"].sum(0), 1.0)
    d3_mu_full = ((ANC["d3"] * ANC["m3"]).sum(0) / cnt_f).astype(np.float32)
    d3_sd_full = np.maximum(np.sqrt((((ANC["d3"] - d3_mu_full) ** 2) * ANC["m3"]).sum(0) / cnt_f), 1e-6).astype(np.float32)

    specs = [
        ("C_direct_paired_disp", "direct_disp", ANC["d3"], ANC["m3"], True),
        ("D_inst_vis_align", "inst_vis", z_inst, None, False),
        ("E_vis_phys_future_distill", "vis_phys", e_phys, None, True),
    ]
    out_arms = {}
    s42_preds = {"mu_imu": mu_full, "sd_imu": sd_full, "d3_mu": d3_mu_full, "d3_sd": d3_sd_full}

    for base_nm, mode, raw_tg, raw_m, scale_tg in specs:
        for neg in ("correct", "random_wrong", "pose_wrong"):
            aname = f"{base_nm}_{neg}"
            per_seed = []
            # 1) Strict fold-isolated LOWO curve (seed 42 for bounded compute) to select alpha honestly
            fold_curves = {str(a): [] for a in ALPHA_GRID}
            for wu in ANCHOR_USERS:
                tr_i = np.where(u_anc != wu)[0]; va_i = np.where(u_anc == wu)[0]
                mu_f = ANC["imu"][tr_i, :, :40].mean((0, 1)); sd_f = np.maximum(ANC["imu"][tr_i, :, :40].std((0, 1)), 1e-6)
                Xf_tr = ANC["imu"][tr_i].copy(); Xf_tr[:, :, :40] = np.clip((Xf_tr[:, :, :40] - mu_f) / sd_f, -10, 10)
                Xf_va = ANC["imu"][va_i].copy(); Xf_va[:, :, :40] = np.clip((Xf_va[:, :, :40] - mu_f) / sd_f, -10, 10)
                m_tr = ANC["m3"][tr_i]; m_va = ANC["m3"][va_i]
                cf = np.maximum(m_tr.sum(0), 1.0)
                ym = ((raw_tg[tr_i] * m_tr).sum(0) / cf) if scale_tg else np.zeros(raw_tg.shape[1], np.float32)
                ys = np.maximum(np.sqrt((((raw_tg[tr_i] - ym) ** 2) * m_tr).sum(0) / cf), 1e-6) if scale_tg else np.ones(raw_tg.shape[1], np.float32)
                tg_tr = ((raw_tg[tr_i] - ym) / ys).astype(np.float32)
                mt_tr = raw_m[tr_i] if raw_m is not None else None
                if neg != "correct":
                    pm_f = _bijection_derangement([ANC["meta"][i] for i in tr_i], ANC["cp"][tr_i], "pose" if neg == "pose_wrong" else "random", np.random.default_rng(42))
                    tg_tr = tg_tr[pm_f]
                    if mt_tr is not None: mt_tr = mt_tr[pm_f]
                enc_f, head_f = _train_arm(mode, Xf_tr, tg_tr, mt_tr, 42, 30, device)
                Zf_tr = _encode(enc_f, Xf_tr, device); Zf_va = _encode(enc_f, Xf_va, device)
                for a in ALPHA_GRID:
                    pv, _ = _fit_wg_and_edf_f64(Zf_tr, ANC["d3"][tr_i], m_tr, Zf_va, a)
                    fold_curves[str(a)].append(_wmse(pv, ANC["d3"][va_i], m_va))
                # Persist fold checkpoint
                torch.save({"enc": enc_f.state_dict(), "head": head_f.state_dict()}, os.path.join(CKPT_DIR, f"{aname}_fold_{wu}_seed42.pt"))

            lowo_mean_curve = {k: float(np.mean(v)) for k, v in fold_curves.items()}
            sel_alpha = float(min(lowo_mean_curve.items(), key=lambda kv: kv[1])[0])

            # 2) Full-anchor refit across ALL 5 paired seeds [42, 1027, 3407, 67, 666]
            fixed_alpha_mses = {str(a): [] for a in ALPHA_GRID}
            fixed_alpha_edfs = {str(a): [] for a in ALPHA_GRID}
            nat_mses = []; effrs = []; sp1s = []; sp5s = []; l2s = []; edf10_mses = []
            for sd in SEEDS:
                tg_u = ((raw_tg - d3_mu_full) / d3_sd_full).astype(np.float32) if scale_tg else raw_tg.astype(np.float32)
                mt_u = raw_m
                if neg != "correct":
                    pm = _bijection_derangement(ANC["meta"], ANC["cp"], "pose" if neg == "pose_wrong" else "random", np.random.default_rng(sd))
                    tg_u = tg_u[pm]
                    if mt_u is not None: mt_u = mt_u[pm]
                enc, head = _train_arm(mode, Xa_full, tg_u, mt_u, sd, 30, device)
                Ztr = _encode(enc, Xa_full, device); Zte = _encode(enc, Xe_full, device)
                efr, sp1, sp5 = _spec_stats(Zte)
                effrs.append(efr); sp1s.append(sp1); sp5s.append(sp5)
                for a in ALPHA_GRID:
                    pr, edf = _fit_wg_and_edf_f64(Ztr, ANC["d3"], ANC["m3"], Zte, a)
                    fixed_alpha_mses[str(a)].append(_wmse(pr, EVA["d3"], EVA["m3"]))
                    fixed_alpha_edfs[str(a)].append(edf)
                    if sd == 42 and a == 10000.0:
                        s42_preds[f"{aname}_probe_a10k"] = pr.astype(np.float32)
                    if a == sel_alpha:
                        l2s.append(float(np.mean(np.linalg.norm(pr, axis=1))))
                # Common feasible effective df = 10.0 via numerical alpha inversion
                if sd == 42:
                    a_edf10 = _invert_alpha_for_edf(Ztr, ANC["m3"], 10.0)
                    pr_e10, _ = _fit_wg_and_edf_f64(Ztr, ANC["d3"], ANC["m3"], Zte, a_edf10)
                    edf10_mses.append(_wmse(pr_e10, EVA["d3"], EVA["m3"]))
                if mode in ("direct_disp", "vis_phys"):
                    with torch.no_grad():
                        pn = head(torch.from_numpy(Zte).to(device)).cpu().numpy() * d3_sd_full + d3_mu_full
                    nat_mses.append(_wmse(pn, EVA["d3"], EVA["m3"]))
                    if sd == 42:
                        s42_preds[f"{aname}_nat"] = pn.astype(np.float32)
                if sd == 42:
                    torch.save({"enc": enc.state_dict(), "head": head.state_dict()}, os.path.join(CKPT_DIR, f"{aname}_full_seed42.pt"))

            out_arms[aname] = {
                "fold_isolated_lowo_curve": lowo_mean_curve,
                "fold_isolated_selected_alpha": sel_alpha,
                "native_u02_mse_5seed_mean": float(np.mean(nat_mses)) if nat_mses else None,
                "probe_u02_mse_by_alpha": {k: float(np.mean(v)) for k, v in fixed_alpha_mses.items()},
                "effective_df_by_alpha": {k: float(np.mean(v)) for k, v in fixed_alpha_edfs.items()},
                "common_edf10_u02_mse_s42": float(edf10_mses[0]),
                "pred_l2_at_sel_alpha": float(np.mean(l2s)),
                "effR": float(np.mean(effrs)), "spec_top1": float(np.mean(sp1s)), "spec_top5": float(np.mean(sp5s)),
            }
            print(f"{aname:42s} | selA={sel_alpha:7.0f} a10k={out_arms[aname]['probe_u02_mse_by_alpha']['10000.0']:.4f} edf10={edf10_mses[0]:.4f} nat={str(round(out_arms[aname]['native_u02_mse_5seed_mean'],4)) if nat_mses else '—':>6s} effR={out_arms[aname]['effR']:4.1f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    np.savez(os.path.join(MAN_DIR, "task4_s42_preds.npz"), **s42_preds)
    out = {
        "schema": "pbb3cr2-task4-v1",
        "seeds": SEEDS,
        "arms": _r(out_arms),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    with open(os.path.join(THIS, "CMJ_PBB3CR2_TASK4_RESULTS.json"), "w") as f:
        json.dump(out, f, indent=2); f.write("\n")
    print(f"TASK4_DONE wall={out['wall_s']}s")


if __name__ == "__main__":
    main()
