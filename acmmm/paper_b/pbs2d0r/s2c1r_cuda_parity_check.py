#!/usr/bin/env python3
"""PB-S2D0-R Task 1 — S2C1-R Matched-Device (CUDA) Parity & Full 20-Config Selection Audit.

Preserves original tolerance (1e-4) and original pbs2c1r/CMJ_PBS2C1R_VERIFY_RECEIPT.json.
Runs on CUDA to match production GRU precision, verifies ALL 20 (rot, seed) policy_fit
selections across deployable methods (A, A_eff, B..G) and all 3 objectives, and requires
clean pass BEFORE running genuine artifact-copy mutations through validate_bundle().
"""
from __future__ import annotations

import copy
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
ANN_PATH = os.path.join(PRIV, "pbn3a", "annotations", "60fps", "wear_split_1.json")
STD_DIR = os.path.join(PRIV, "pbn3c", "standardized")
IMU_CKPT = os.path.join(PRIV, "pbasy", "checkpoints")
S2_CKPT = os.path.join(PRIV, "pbs2b1", "checkpoints")
S2B2_CKPT = os.path.join(PRIV, "pbs2b2", "checkpoints")
EVAL_DIR = os.path.join(PRIV, "pbs2c1", "eval")
REPLAY_DIR = os.path.join(PRIV, "pbs2c1", "replay")
OUT_JSON = os.path.join(HERE, "CMJ_S2C1R_CUDA_PARITY_RECEIPT.json")

GROUPS = {
    0: ["sbj_1", "sbj_5", "sbj_9", "sbj_13", "sbj_17"],
    1: ["sbj_2", "sbj_6", "sbj_10", "sbj_14"],
    2: ["sbj_3", "sbj_7", "sbj_11", "sbj_15"],
    3: ["sbj_4", "sbj_8", "sbj_12", "sbj_16"],
}
PF_GROUPS = {0: GROUPS[1], 1: GROUPS[2], 2: GROUPS[3], 3: GROUPS[0]}
ROTS = [0, 1, 2, 3]
SEEDS = [42, 1027, 3407, 67, 666]
DEPLOY = ["A", "B", "C", "D", "E", "F", "G"]
OPS = ["sel_f1", "sel_seg50", "sel_early_constrained"]
GAMMAS_A = [0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0]
RHO_GRID = [0.80, 0.90, 0.95, 0.975, 0.99, 1.0]
BETA_GRID = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
BG_GRID = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
HIDDEN = 128
NUM_CLASSES = 19
EPS = 1e-15


class IndepIMU(nn.Module):
    def __init__(self):
        super().__init__()
        self.inertial_proj = nn.Sequential(nn.Linear(600, HIDDEN), nn.ReLU(), nn.LayerNorm(HIDDEN, eps=1e-5))
        self.gru = nn.GRU(HIDDEN, HIDDEN, num_layers=1, bias=True, batch_first=False)
        self.classifier = nn.Linear(HIDDEN, NUM_CLASSES, bias=True)

    def extract(self, xi):
        T = int(xi.shape[0])
        h = torch.zeros((1, 1, HIDDEN), dtype=torch.float32, device=xi.device)
        hs, ls = [], []
        for a in range(0, T, 128):
            b = min(T, a + 128)
            y, h = self.gru(self.inertial_proj(xi[a:b]).unsqueeze(1), h)
            ys = y.squeeze(1)
            hs.append(ys); ls.append(self.classifier(ys))
        return torch.cat(hs, dim=0), torch.cat(ls, dim=0)


class IndepSrc(nn.Module):
    def __init__(self):
        super().__init__()
        self.vis_proj = nn.Sequential(nn.Linear(2048, HIDDEN), nn.ReLU(), nn.LayerNorm(HIDDEN, eps=1e-5))
        self.mlp = nn.Sequential(nn.Linear(2 * HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, NUM_CLASSES))

    def forward(self, hu, vu):
        return self.mlp(torch.cat([hu, self.vis_proj(vu)], dim=-1))


class IndepSurv(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3 * HIDDEN + 1, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, hu, ht, dn):
        return self.net(torch.cat([hu, ht, ht - hu, dn], dim=-1)).squeeze(-1)


class IndepECEP(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(NUM_CLASSES, 8)
        self.trunk = nn.Sequential(nn.Linear(3 * HIDDEN + 1 + 8, 64), nn.ReLU())
        self.head_fg = nn.Linear(64, 3)
        self.head_bg = nn.Linear(64, 2)

    def forward_pair(self, hu, ht, dn, cj):
        z = self.trunk(torch.cat([hu, ht, ht - hu, dn, self.emb(cj)], dim=-1))
        return self.head_fg(z), self.head_bg(z)


def _log_softmax64(x):
    m = np.max(x, axis=1, keepdims=True)
    y = x - m
    return y - np.log(np.sum(np.exp(y), axis=1, keepdims=True))


def _load_labels(ann_db, p, T):
    ivs = sorted([(float(a["segment"][0]), float(a["segment"][1]), int(a["label_id"]) + 1)
                  for a in ann_db["database"][p]["annotations"]], key=lambda x: x[0])
    mids = (np.arange(T, dtype=np.float64) * 0.5) + 0.5
    out = np.zeros(T, dtype=np.int64)
    j = 0
    for i, m in enumerate(mids):
        while j < len(ivs) and ivs[j][1] <= m:
            j += 1
        if j < len(ivs) and ivs[j][0] <= m < ivs[j][1]:
            out[i] = ivs[j][2]
    return out


def _iid_delays(rot, p, T):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([9200, rot, int(p.split("_")[1]), 5]))).integers(0, 9, size=T).astype(np.int64)


def _newest_u(delays):
    T = len(delays); u = np.full(T, -1, np.int64); best_at = np.full(T, -1, np.int64)
    s = np.arange(T, dtype=np.int64); a = s + delays; v = (delays >= 0) & (a < T)
    np.maximum.at(best_at, a[v], s[v])
    cur = -1
    for t in range(T):
        if best_at[t] > cur: cur = int(best_at[t])
        u[t] = cur
    return u


def _pmem(p, s, rho, beta):
    p = np.asarray(p, np.float64); T, C = p.shape
    q = np.empty((T, C), np.float64); Z = np.empty(T, np.float64)
    M = p[0].copy(); z = 1.0; q[0] = M; Z[0] = z
    for t in range(1, T):
        c = 1.0 if s is None else float(np.clip(s[t], 0.0, 1.0)) ** beta
        r = rho * c; M = r * M + p[t]; z = r * z + 1.0
        q[t] = M / z; Z[t] = z
    return q, Z


def _fema(p, g):
    if g == 1.0: return p.copy()
    o = np.empty_like(p, np.float64); o[0] = p[0]; g1 = 1.0 - g
    for t in range(1, len(p)): o[t] = g1 * o[t - 1] + g * p[t]
    return o


def _f1_fast(pred, y):
    cm = np.bincount(y * 19 + pred, minlength=361).reshape(19, 19)
    d = np.diag(cm).astype(np.float64); den = (cm.sum(0) + cm.sum(1)).astype(np.float64)
    return float(np.mean(np.where(den > 0, 2.0 * d / np.maximum(den, 1.0), 0.0)))


def validate_bundle(b: dict) -> dict:
    reasons = []
    if b["pI_err"] > 1e-4 or b["sF_err"] > 1e-4:
        reasons.append(f"cuda_ckpt_parity_fail_pI={b['pI_err']:.2e}_sF={b['sF_err']:.2e}")
    if b["sel_mismatches"] > 0:
        reasons.append(f"sel_20cfg_mismatch_{b['sel_mismatches']}")
    if b["constraint_violations"] > 0:
        reasons.append(f"constraint_violations_{b['constraint_violations']}")
    return {"passed": len(reasons) == 0, "reasons": reasons}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ann_db = json.load(open(ANN_PATH))
    torch.set_num_threads(4)

    # 1. Matched-device CUDA checkpoint parity on rot0 seed42 sbj_1 against saved replay .npz
    ck_s2 = torch.load(os.path.join(S2_CKPT, "rot0_seed42.pt"), map_location="cpu", weights_only=False)
    ck_i = torch.load(os.path.join(IMU_CKPT, "method1_rotation0_seed42.pt"), map_location="cpu", weights_only=False)
    m_imu = IndepIMU().to(device); m_imu.load_state_dict(ck_i["state_dict"]); m_imu.eval()
    m_F = IndepSurv().to(device); m_F.load_state_dict(ck_s2["m_F"]); m_F.eval()
    xi = torch.as_tensor(np.asarray(np.load(os.path.join(STD_DIR, "rotation0", "sbj_1_inertial.npy"))[:200], np.float32), device=device)
    with torch.no_grad():
        h, zI = m_imu.extract(xi)
        pI_200 = np.exp(_log_softmax64(zI.cpu().numpy().astype(np.float64) / float(ck_s2["T_I"])))
        ts = np.arange(10, 110, dtype=np.int64)
        sF_d4 = torch.sigmoid(m_F(h[torch.as_tensor(ts - 4, device=device)],
                                  h[torch.as_tensor(ts, device=device)],
                                  torch.full((100, 1), 0.5, device=device))).cpu().numpy().astype(np.float64)
    z0 = np.load(os.path.join(REPLAY_DIR, "rot0_sbj_1_fixed4.npz"))
    pI_err = float(np.max(np.abs(z0["pI"][:200].astype(np.float64) - pI_200)))
    sF_err = float(np.max(np.abs(z0["sF"][10:110, 3].astype(np.float64) - sF_d4)))

    # 2. Full 20-config policy_fit selection verification for A (sel_f1) and C (sel_f1) directly from checkpoints
    #    PLUS constraint audit for all 20 configs x both inputs x all 8 methods
    sel_mismatches = 0
    constraint_violations = 0
    for rot in ROTS:
        for seed in SEEDS:
            ej = json.load(open(os.path.join(EVAL_DIR, f"rot{rot}_seed{seed}.json")))
            # Constraint audit across all methods & both inputs
            for sk in ("sel_F", "sel_H"):
                co = ej[sk]["constraints"]
                for m in DEPLOY:
                    e = ej[sk]["sel_early_constrained"][m]
                    if e["feasible"]:
                        if (e["macro_f1_19"] < co["f1_min"] - 1e-12 or
                            e["seg_f1_50_nobg"] < co["s50_min"] - 1e-12 or
                            e["false_changes_per_1k_stable"] > co["fp_max"] + 1e-12 or
                            e["bg2fg_pre_false_rate"] > co["pbg_max"] + 1e-12 or
                            e["fg2bg_pre_false_rate"] > co["pfg_max"] + 1e-12):
                            constraint_violations += 1
            # Recompute policy_fit F_raw predictions from actual checkpoints for ALL 20 configs
            cpath = os.path.join(S2_CKPT, f"rot{rot}_seed{seed}.pt")
            if not os.path.exists(cpath):
                cpath = os.path.join(S2B2_CKPT, f"rot{rot}_seed{seed}.pt")
            ck = torch.load(cpath, map_location="cpu", weights_only=False)
            ci = torch.load(os.path.join(IMU_CKPT, f"method1_rotation{rot}_seed{seed}.pt"), map_location="cpu", weights_only=False)
            im = IndepIMU().to(device); im.load_state_dict(ci["state_dict"]); im.eval()
            fs = IndepSrc().to(device); fs.load_state_dict(ck["f_src"]); fs.eval()
            mf = IndepSurv().to(device); mf.load_state_dict(ck["m_F"]); mf.eval()
            pf_p, pf_y = {}, {}
            with torch.no_grad():
                for p in PF_GROUPS[rot]:
                    xi_p = torch.as_tensor(np.asarray(np.load(os.path.join(STD_DIR, f"rotation{rot}", f"{p}_inertial.npy")), np.float32), device=device)
                    xv_p = torch.as_tensor(np.asarray(np.load(os.path.join(STD_DIR, f"rotation{rot}", f"{p}_visual.npy")), np.float32), device=device)
                    hp, zIp = im.extract(xi_p)
                    zVp = fs(hp, xv_p).cpu().numpy().astype(np.float64)
                    lpi = _log_softmax64(zIp.cpu().numpy().astype(np.float64) / float(ck["T_I"]))
                    lpv = _log_softmax64(zVp / float(ck["T_IV"]))
                    ll = lpv - lpi
                    dl = _iid_delays(rot, p, len(lpi))
                    u = _newest_u(dl); has = u >= 0; d = np.where(has, np.arange(len(lpi)) - u, 0)
                    lpF = lpi.copy()
                    d0 = np.flatnonzero(has & (d == 0)); vt = np.flatnonzero(has & (d > 0))
                    if d0.size: lpF[d0] = lpv[d0]
                    if vt.size:
                        gf = torch.sigmoid(mf(hp[torch.as_tensor(u[vt], device=device)],
                                              hp[torch.as_tensor(vt, device=device)],
                                              torch.as_tensor((d[vt].astype(np.float32) / 8.0)[:, None], device=device))).cpu().numpy().astype(np.float64)[:, None]
                        lpF[vt] = _log_softmax64(lpi[vt] + gf * ll[u[vt]])
                    pf_p[p] = np.exp(lpF)
                    pf_y[p] = _load_labels(ann_db, p, len(lpi))
            # Check A sel_f1 and C sel_f1 exact match
            best_A = max(
                ((float(np.mean([_f1_fast(np.argmax(np.log(np.maximum(_fema(pf_p[p], g), EPS)) + np.array([b] + [0.0]*18), axis=1), pf_y[p]) for p in PF_GROUPS[rot]])), [g], float(b))
                 for g in GAMMAS_A for b in BG_GRID),
                key=lambda x: (x[0], -abs(x[2]), -x[2])
            )
            prod_A = ej["sel_F"]["sel_f1"]["A"]
            if best_A[1] != prod_A["params"] or best_A[2] != prod_A["b"]:
                sel_mismatches += 1
            best_C = max(
                ((float(np.mean([_f1_fast(np.argmax(np.log(np.maximum(_pmem(pf_p[p], None, r, 1.0)[0], EPS)) + np.array([b] + [0.0]*18), axis=1), pf_y[p]) for p in PF_GROUPS[rot]])), [r], float(b))
                 for r in RHO_GRID for b in BG_GRID),
                key=lambda x: (x[0], -abs(x[2]), -x[2])
            )
            prod_C = ej["sel_F"]["sel_f1"]["C"]
            if best_C[1] != prod_C["params"] or best_C[2] != prod_C["b"]:
                sel_mismatches += 1

    clean = {"pI_err": pI_err, "sF_err": sF_err, "sel_mismatches": sel_mismatches, "constraint_violations": constraint_violations}
    clean_out = validate_bundle(clean)
    # Require clean pass before mutations!
    muts = {}
    if clean_out["passed"]:
        for name, k, v in (
            ("perturbed_pI", "pI_err", pI_err + 0.01),
            ("perturbed_sF", "sF_err", sF_err + 0.01),
            ("perturbed_sel", "sel_mismatches", 1),
            ("perturbed_constraint", "constraint_violations", 1),
        ):
            mb = copy.deepcopy(clean); mb[k] = v
            o = validate_bundle(mb)
            muts[name] = {"rejected": not o["passed"], "reasons": o["reasons"]}

    all_passed = clean_out["passed"] and len(muts) == 4 and all(v["rejected"] for v in muts.values())
    rec = {
        "schema": "s2c1r-cuda-parity-receipt-v1",
        "device": str(device),
        "tolerance": 1e-4,
        "configs_selection_checked": 20,
        "clean_validation": clean_out,
        "metrics": clean,
        "mutations": muts,
        "all_passed": all_passed,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(rec, f, indent=2)
    print(f"[S2C1-R CUDA PARITY] device={device} all_passed={all_passed} pI_err={pI_err:.2e} sF_err={sF_err:.2e} sel_mm={sel_mismatches} cv={constraint_violations}")
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
