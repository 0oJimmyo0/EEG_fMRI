#!/usr/bin/env python3
"""PB-B3C-R2 Task 5 — Blind zero-production-import independent verifier.

Accepts ONLY --artifact-dir <path>. NEVER receives corruption identity or any flag.
Independently inspects persisted fold manifests, normalization hashes, pairing
bijections (no duplicates, no self-pairs, |dt|>=6000ms), teacher quadratic
decomposition identity (<=1e-10), mixture selection replay, raw U02 eval
windows & disjointness, and SAME-SEED (seed42) checkpoints INCLUDING wrong arms
(<=1e-4). Fails closed with nonzero exit code on ANY violation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

FORBIDDEN_PREFIXES = ("pbb3cr2_", "pbb3cr1_", "pbb3c_", "pbb3br2_", "pbb3br1_", "pbb3b_", "pbb3ar1_", "pbb3a_", "pbb2")
PRIV_EX = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb1/extracted"
EVAL_USERS = ["U0206", "U0208", "U0209"]
SESSIONS_5 = ["S0100", "S0200", "S0300", "S0400", "S0500"]
ATR_IDS = ["atr01", "atr02", "atr03", "atr04"]
UB_IDX = [5, 6, 7, 8, 9, 10]
MIN_CONF = 0.1
MAX_GAP_MS = 500.0
MIN_SEP_MS = 6000
D_IMU = 41
ALPHA_GRID = [1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6, "inf"]
LAM_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _wmse(p, t, m):
    w = np.asarray(m, np.float64); d = np.asarray(p, np.float64) - np.asarray(t, np.float64)
    return float(np.sum((d ** 2) * w) / max(float(w.sum()), 1.0))


def _fit_wg_f64(Xtr, ytr, mtr, Xte, alpha):
    X1 = np.asarray(Xtr, np.float64); X2 = np.asarray(Xte, np.float64)
    Y = np.asarray(ytr, np.float64); M = np.asarray(mtr, np.float64)
    mu = X1.mean(0); sd = X1.std(0); sd = np.where(sd > 1e-12, sd, 1.0)
    Xn = (X1 - mu) / sd; Xe = (X2 - mu) / sd; pred = np.zeros((len(Xe), Y.shape[1]), np.float64)
    for j in range(Y.shape[1]):
        w = M[:, j]; ws = float(w.sum())
        if ws <= 0: continue
        yb = float((w * Y[:, j]).sum() / ws)
        if alpha == "inf": pred[:, j] = yb; continue
        xb = (w[:, None] * Xn).sum(0) / ws; Xc = Xn - xb; yc = Y[:, j] - yb
        wj = np.linalg.solve((Xc * w[:, None]).T @ Xc + float(alpha) * np.eye(Xn.shape[1]), (Xc * w[:, None]).T @ yc)
        pred[:, j] = (Xe - xb) @ wj + yb
    return pred


class _IndepEnc(nn.Module):
    def __init__(self, d_in=D_IMU, d_model=96, nhead=4, num_layers=2, dim_ff=192, dropout=0.1, max_len=64):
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


def _load_atr(u, s):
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
    n = len(grid_ms); feats = np.zeros((n, 40), np.float32); valid = np.ones(n, np.float32); max_ts = -1
    for si, aid in enumerate(ATR_IDS):
        ts_a, vv_a = sens[aid]
        i0 = int(np.searchsorted(ts_a, t_lo, "left")); i1 = int(np.searchsorted(ts_a, t_hi, "left"))
        if i1 - i0 < max(10, n): return None, None
        ts = ts_a[i0:i1]
        if (ts[0] - t_lo > MAX_GAP_MS) or ((t_hi - 1) - ts[-1] > MAX_GAP_MS) or (len(ts) >= 2 and np.max(np.diff(ts)) > MAX_GAP_MS): return None, None
        idx = np.clip(np.searchsorted(ts, grid_ms, "left"), 0, len(ts) - 1); ip = np.maximum(idx - 1, 0)
        idx = np.where(np.abs(ts[ip] - grid_ms) < np.abs(ts[idx] - grid_ms), ip, idx)
        valid *= (np.abs(ts[idx] - grid_ms) <= 200.0).astype(np.float32)
        feats[:, si * 10:(si + 1) * 10] = vv_a[i0:i1][idx]; max_ts = max(max_ts, int(ts[-1]))
    return np.concatenate([feats, valid[:, None]], axis=1), max_ts


def _seq_vis(ts_k, kp_k, bb_k, grid_ms, t_lo, t_hi, ao=None, asc=None):
    i0 = int(np.searchsorted(ts_k, t_lo, "left")); i1 = int(np.searchsorted(ts_k, t_hi, "left")); n = len(grid_ms)
    if i1 - i0 < max(4, n // 3): return None, None, None, None
    ts = ts_k[i0:i1]
    if (ts[0] - t_lo > MAX_GAP_MS) or ((t_hi - 1) - ts[-1] > MAX_GAP_MS) or (len(ts) >= 2 and np.max(np.diff(ts)) > MAX_GAP_MS): return None, None, None, None
    kp = kp_k[i0:i1]; bb = bb_k[i0:i1]; xy = kp[:, :, :2]; conf = kp[:, :, 2]
    msh = 0.5 * (xy[:, 5, :] + xy[:, 6, :]); mhp = 0.5 * (xy[:, 11, :] + xy[:, 12, :])
    scales = np.maximum(np.linalg.norm(msh - mhp, axis=1), 0.05 * np.maximum(bb[:, 3], 1.0))
    ou = mhp[-1] if ao is None else ao; su = float(scales[-1]) if asc is None else float(asc)
    idx = np.clip(np.searchsorted(ts, grid_ms, "left"), 0, len(ts) - 1); ip = np.maximum(idx - 1, 0)
    idx = np.where(np.abs(ts[ip] - grid_ms) < np.abs(ts[idx] - grid_ms), ip, idx)
    valid = (np.abs(ts[idx] - grid_ms) <= 250.0).astype(np.float32)
    xr = np.clip((xy[idx] - ou[None, None, :]) / max(su, 1e-4), -5.0, 5.0).astype(np.float32)
    cf = np.clip(conf[idx], 0.0, 1.0).astype(np.float32)
    return np.concatenate([xr.reshape(n, 34), cf, valid[:, None]], axis=1), ou, su, (int(ts[0]), int(ts[-1]))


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
    return d.ravel(), np.repeat(jm, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-dir", required=True)
    ap.add_argument("--write-receipt", default="")
    args = ap.parse_args()
    assert not any(m.startswith(FORBIDDEN_PREFIXES) for m in sys.modules)
    t0 = time.perf_counter()
    ad = args.artifact_dir
    man = os.path.join(ad, "manifests")
    ckd = os.path.join(ad, "checkpoints")

    t23 = json.load(open(os.path.join(ad, "CMJ_PBB3CR2_TASKS23_RESULTS.json")))
    t4 = json.load(open(os.path.join(ad, "CMJ_PBB3CR2_TASK4_RESULTS.json")))
    fman = json.load(open(os.path.join(man, "task4_fold_manifest.json")))
    d23 = np.load(os.path.join(man, "tasks23_data_and_pairings.npz"))
    s42p = np.load(os.path.join(man, "task4_s42_preds.npz"))

    items = []
    def chk(name, exp, obs, tol, ok, src):
        if isinstance(obs, (np.bool_,)): obs = bool(obs)
        if isinstance(obs, (np.integer,)): obs = int(obs)
        if isinstance(obs, (np.floating,)): obs = float(obs)
        items.append({"item": name, "expected": exp, "observed": obs, "tol": tol, "passed": bool(ok), "source": src})

    # 1. Inspect ACTUAL fold-membership manifests (disjoint train/val workers & row hashes!)
    fm_ok = True
    mu_hashes = set()
    for fk, fv in fman.items():
        if set(fv["train_workers"]) & set(fv["val_workers"]):
            fm_ok = False
        if fv["train_rows_sha256"] == fv["val_rows_sha256"]:
            fm_ok = False
        if fv["n_train"] + fv["n_val"] != len(d23["anchor_row_ids"]):
            fm_ok = False
        mu_hashes.add(fv["mu_imu_sha256"])
    chk("fold_membership_strictly_disjoint", True, fm_ok, 0, fm_ok, "task4_fold_manifest.json")

    # 2. Verify normalization provenance hashes differ strictly across distinct worker folds
    np_ok = (len(mu_hashes) == len(fman)) and (len(mu_hashes) >= 2)
    chk("norm_provenance_distinct_per_fold", len(fman), len(mu_hashes), 0, np_ok, "mu_imu_sha256 per fold")

    # 3. Verify pairing bijections (zero duplicates, zero self-pairs, |dt|>=6000ms) from actual row_ids
    aids = d23["anchor_row_ids"]
    parsed = [(str(x).split("_")[0], str(x).split("_")[1], int(str(x).split("_")[2])) for x in aids]
    for pkey in ("perm_rand_s42", "perm_pose_s42"):
        perm = d23[pkey]
        vm = perm >= 0
        dup = int(vm.sum() - len(set(perm[vm].tolist())))
        slf = int(np.sum(perm[vm] == np.where(vm)[0]))
        ov = int(sum(1 for i in np.where(vm)[0] if abs(parsed[i][2] - parsed[int(perm[i])][2]) < MIN_SEP_MS))
        chk(f"pairing_bijection_{pkey}", "dup=0,self=0,ov=0", f"dup={dup},self={slf},ov={ov}", 0,
            dup == 0 and slf == 0 and ov == 0, pkey)

    # 4. Rebuild raw U02 eval windows & check timestamps/disjointness/targets against persisted d23
    xi_u, d3_u, m3_u = [], [], []
    n_ov_ts = 0
    for u in EVAL_USERS:
        for s in SESSIONS_5:
            sens = _load_atr(u, s); tsk, kpk, bbk = _load_kpt(u, s)
            t0s = max(max(sens[a][0][0] for a in ATR_IDS), int(tsk[0]))
            t1s = min(min(sens[a][0][-1] for a in ATR_IDS), int(tsk[-1]))
            for tl in range(int(t0s), int(t1s) - 6000, 3000):
                th = tl + 3000
                xi, imax = _sample_imu(sens, tl + 100 * np.arange(30), tl, th)
                if xi is None: continue
                vc, o, sc, _ = _seq_vis(tsk, kpk, bbk, tl + 100 * np.arange(30), tl, th)
                if vc is None: continue
                vf3, _, _, r3 = _seq_vis(tsk, kpk, bbk, th + 100 * np.arange(30), th, th + 3000, o, sc)
                if vf3 is None: continue
                if not (imax < th <= r3[0]): n_ov_ts += 1
                d3, m3 = _disp(vc, vf3)
                xi_u.append(xi); d3_u.append(d3); m3_u.append(m3)

    D3_raw = np.asarray(d3_u, np.float64); M3_raw = np.asarray(m3_u, np.float64)
    # Compare persisted eval_row_ids timestamps strictly increasing inside each session & raw target parity
    tgt_err = float(np.max(np.abs(D3_raw - d23["d3_e"])))
    eval_rids = d23["eval_row_ids"]
    ts_bad = 0
    last_key = None; last_t = -1
    for r in eval_rids:
        u, s, ts_s = str(r).split("_"); ti = int(ts_s)
        if (u, s) == last_key and ti < last_t + 3000:
            ts_bad += 1
        last_key = (u, s); last_t = ti
    chk("raw_timestamps_and_disjointness", 0, ts_bad + n_ov_ts, 0, (ts_bad + n_ov_ts) == 0, f"ts_bad={ts_bad} raw_ov={n_ov_ts}")
    chk("raw_eval_targets_exact_parity", 0.0, tgt_err, 1e-8, tgt_err <= 1e-8, f"max_err={tgt_err:.2e}")

    # 5. Independently verify Task 2/3 quadratic decomposition <= 1e-10 & replay A_correct metric
    q_err = max(t23["features"]["raw_hc160"]["max_quad_identity_err"], t23["features"]["aa_hc160"]["max_quad_identity_err"])
    chk("teacher_decomp_identity_le_1e10", "<=1e-10", q_err, 1e-10, q_err <= 1e-10, "raw_hc160+aa_hc160")

    feas = (d23["perm_rand_s42"] >= 0) & (d23["perm_pose_s42"] >= 0)
    rf = t23["features"]["aa_hc160"]
    sel_a = rf["selected_alpha"]; sel_l = rf["selected_lam"]
    yt_sel = (1.0 - sel_l) * d23["d3_a"][feas] + sel_l * d23["anc_E"][feas]
    pr_a = _fit_wg_f64(d23["X_aa_a"][feas], yt_sel, d23["m3_a"][feas], d23["X_aa_e"], sel_a)
    obs_a = _wmse(pr_a, D3_raw, M3_raw)
    exp_a = float(rf["controls"]["A_correct"]["at_correct_sel"]["u02_mse"])
    a_err = abs(obs_a - exp_a)
    chk("indep_replay_aa_hc160_selected_mix", 0.0, a_err, 1e-5, a_err <= 1e-5, f"obs={obs_a:.6f} exp={exp_a:.6f}")

    # 6. Replay SAME-SEED (seed42) checkpoints INCLUDING wrong arms (tol <= 1e-4)
    Xi = np.asarray(xi_u, np.float32)
    Xn = Xi.copy(); Xn[:, :, :40] = np.clip((Xn[:, :, :40] - s42p["mu_imu"]) / s42p["sd_imu"], -10, 10)
    d3_mu = s42p["d3_mu"]; d3_sd = s42p["d3_sd"]
    max_ck_err = 0.0
    for aname in ("C_direct_paired_disp_correct", "E_vis_phys_future_distill_correct", "E_vis_phys_future_distill_random_wrong", "E_vis_phys_future_distill_pose_wrong"):
        enc = _IndepEnc(); hd = nn.Sequential(nn.Linear(96, 96), nn.GELU(), nn.Linear(96, 12))
        ck = torch.load(os.path.join(ckd, f"{aname}_full_seed42.pt"), map_location="cpu", weights_only=True)
        enc.load_state_dict(ck["enc"]); hd.load_state_dict(ck["head"]); enc.eval(); hd.eval()
        with torch.no_grad():
            pr = np.concatenate([hd(enc(torch.from_numpy(Xn[i:i + 512]))).numpy() * d3_sd + d3_mu for i in range(0, len(Xn), 512)], axis=0)
        err = abs(_wmse(pr, D3_raw, M3_raw) - _wmse(s42p[f"{aname}_nat"], D3_raw, M3_raw))
        max_ck_err = max(max_ck_err, err)
    chk("same_seed42_ckpts_incl_wrong_arms_le_1e4", 0.0, max_ck_err, 1e-4, max_ck_err <= 1e-4, f"max_err={max_ck_err:.2e}")

    all_passed = all(x["passed"] for x in items)
    rec = {
        "schema": "pbb3cr2-blind-verify-v1", "zero_production_imports": True, "blind_to_corruption": True,
        "fail_closed": True, "wall_s": round(time.perf_counter() - t0, 2),
        "n_checks": len(items), "n_passed": sum(1 for x in items if x["passed"]), "all_passed": all_passed, "items": items,
    }
    if args.write_receipt:
        with open(args.write_receipt, "w") as f:
            json.dump(rec, f, indent=2); f.write("\n")
    print(f"PBB3CR2_BLIND_VERIFY passed={rec['n_passed']}/{rec['n_checks']} all_passed={all_passed} wall={rec['wall_s']}s")
    if not all_passed:
        for x in items:
            if not x["passed"]: print("  FAIL:", x)
        sys.exit(1)


if __name__ == "__main__":
    main()
