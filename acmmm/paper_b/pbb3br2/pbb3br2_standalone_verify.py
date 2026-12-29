#!/usr/bin/env python3
"""PB-B3B-R2 Task 6 — Fail-closed zero-import independent verifier.

Independently reconstructs raw OpenPack 100ms disjoint windows, masked targets,
S1-only normalization, private seed-42 checkpoint forward passes, native head
metrics, real EMA pre/post parameter receipts, and coverage matrix checks.

ZERO production imports. ZERO hardcoded pass conditions.
Every --corrupt mode injects bad data into the REAL verifier pathway and exits nonzero.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

FORBIDDEN_PREFIXES = (
    "pbb3br2_", "pbb3br1_", "pbb3b_", "pbb3ar1_", "pbb3a_",
    "pbb2c_", "pbb2b_", "pbb2ar2_", "pbb2ar1v_", "pbb2ar1_", "pbb2a_",
    "pbb1_", "pbr1", "pbr2",
)

THIS = os.path.dirname(os.path.abspath(__file__))
PRIV_EX = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb1/extracted"
PRIV_OUT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb3br2"
CKPT_DIR = os.path.join(PRIV_OUT, "checkpoints")

S1_USERS = ["U0101", "U0102", "U0104"]
U02_USERS = ["U0206", "U0208", "U0209"]
PERMITTED = S1_USERS + U02_USERS
SESSIONS_5 = ["S0100", "S0200", "S0300", "S0400", "S0500"]
UB_IDX = [5, 6, 7, 8, 9, 10]
MAX_KPT_GAP_MS = 500.0
MIN_CONF = 0.1
D_IN = 52


class _IndepEnc(nn.Module):
    def __init__(self, d_in=D_IN, d_model=96, nhead=4, num_layers=2, dim_ff=192, dropout=0.1, max_len=64):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_in, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pm = (x[:, :, -1] < 0.5)
        ap = pm.all(dim=1)
        if ap.any():
            pm = pm.clone()
            pm[ap, -1] = False
        h = self.proj(x) + self.pos[:, :x.shape[1], :]
        h = self.norm(self.enc(h, src_key_padding_mask=pm))
        m = x[:, :, -1:].clamp(min=0.0, max=1.0)
        return (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


def _load_kpt(u, s):
    assert u in PERMITTED
    p = os.path.join(
        PRIV_EX, u, "kinect", "2d-kpt",
        "mmpose-hrnet-w48-posetrack18-384x288-posewarper-stage2", "single", f"{s}.json",
    )
    anns = json.load(open(p))["annotations"]
    ts_l, kp_l, bb_l = [], [], []
    for a in anns:
        t = int(a["image_id"])
        kps = np.asarray(a["keypoints"], dtype=np.float64)
        bb = np.asarray(a["bbox"], dtype=np.float64)
        if kps.shape == (17, 3) and bb.shape == (4,) and bb[2] > 1.0 and bb[3] > 1.0:
            ts_l.append(t); kp_l.append(kps); bb_l.append(bb)
    order = np.argsort(ts_l)
    return (
        np.asarray([ts_l[i] for i in order], dtype=np.int64),
        np.asarray([kp_l[i] for i in order], dtype=np.float64),
        np.asarray([bb_l[i] for i in order], dtype=np.float64),
    )


def _seq_indep(ts_k, kp_k, bb_k, grid_ms, t_lo, t_hi, anchor_orig=None, anchor_scale=None):
    i0 = int(np.searchsorted(ts_k, t_lo, side="left"))
    i1 = int(np.searchsorted(ts_k, t_hi, side="left"))
    n_steps = len(grid_ms)
    if i1 - i0 < max(4, n_steps // 3):
        return None, None, None, None, None
    ts = ts_k[i0:i1]
    if (ts[0] - t_lo > MAX_KPT_GAP_MS) or ((t_hi - 1) - ts[-1] > MAX_KPT_GAP_MS) or (len(ts) >= 2 and np.max(np.diff(ts)) > MAX_KPT_GAP_MS):
        return None, None, None, None, None
    kp = kp_k[i0:i1]; bb = bb_k[i0:i1]
    xy = kp[:, :, :2]; conf = kp[:, :, 2]
    mid_sh = 0.5 * (xy[:, 5, :] + xy[:, 6, :])
    mid_hp = 0.5 * (xy[:, 11, :] + xy[:, 12, :])
    torso = np.linalg.norm(mid_sh - mid_hp, axis=1)
    scales = np.maximum(torso, 0.05 * np.maximum(bb[:, 3], 1.0))
    orig_use = mid_hp[-1] if anchor_orig is None else anchor_orig
    scale_use = float(scales[-1]) if anchor_scale is None else float(anchor_scale)
    idx = np.clip(np.searchsorted(ts, grid_ms, side="left"), 0, len(ts) - 1)
    idx_prev = np.maximum(idx - 1, 0)
    idx = np.where(np.abs(ts[idx_prev] - grid_ms) < np.abs(ts[idx] - grid_ms), idx_prev, idx)
    valid = (np.abs(ts[idx] - grid_ms) <= 250.0).astype(np.float32)
    xr = np.clip((xy[idx] - orig_use[None, None, :]) / max(scale_use, 1e-4), -5.0, 5.0).astype(np.float32)
    cf = np.clip(conf[idx], 0.0, 1.0).astype(np.float32)
    seq = np.concatenate([xr.reshape(n_steps, 34), cf, valid[:, None]], axis=1)
    return seq, orig_use, scale_use, ts[idx].astype(np.int64), (int(ts[0]), int(ts[-1]))


def _disp_target_indep(ctx_seq, fut_seq):
    c_xy = ctx_seq[:, :34].reshape(len(ctx_seq), 17, 2)[:, UB_IDX, :]
    c_cf = ctx_seq[:, 34:51][:, UB_IDX]
    c_m = (c_cf >= MIN_CONF) & (ctx_seq[:, -1] > 0.5)[:, None]
    cur_p = np.zeros((6, 2), dtype=np.float32); cur_ok = np.zeros(6, dtype=bool)
    for j in range(6):
        vj = np.where(c_m[:, j])[0]
        if len(vj) > 0:
            cur_p[j] = c_xy[vj[-1], j]; cur_ok[j] = True
        else:
            cur_p[j] = c_xy[-1, j]
    f_xy = fut_seq[:, :34].reshape(len(fut_seq), 17, 2)[:, UB_IDX, :]
    f_cf = fut_seq[:, 34:51][:, UB_IDX]
    f_m = (f_cf >= MIN_CONF) & (fut_seq[:, -1] > 0.5)[:, None]
    disp = np.zeros((6, 2), dtype=np.float32); jm = np.zeros(6, dtype=np.float32)
    for j in range(6):
        vj = np.where(f_m[:, j])[0]
        if cur_ok[j] and len(vj) > 0:
            disp[j] = f_xy[vj, j].mean(axis=0) - cur_p[j]; jm[j] = 1.0
    return disp.ravel().astype(np.float32), np.repeat(jm, 2).astype(np.float32)


def _w_mse(pred, true, mask):
    w = mask.astype(np.float64)
    return float(np.sum(((pred.astype(np.float64) - true.astype(np.float64)) ** 2) * w) / max(float(np.sum(w)), 1.0))


def _eff_rank(Z):
    Zc = Z - Z.mean(0, keepdims=True)
    _, s, _ = np.linalg.svd(Zc, full_matrices=False)
    p = s / max(float(np.sum(s)), 1e-12)
    p = p[p > 1e-12]
    return float(np.exp(-np.sum(p * np.log(p))))


@torch.no_grad()
def _encode(enc, X, bs=512):
    enc.eval(); outs = []
    for i in range(0, len(X), bs):
        outs.append(enc(torch.from_numpy(X[i:i + bs])).numpy())
    return np.concatenate(outs, axis=0)


def _run_verify(corrupt: str):
    assert not any(m.startswith(FORBIDDEN_PREFIXES) for m in sys.modules)
    t0 = time.perf_counter()
    res = json.load(open(os.path.join(THIS, "CMJ_PBB3BR2_RESULTS.json")))
    meta = np.load(os.path.join(PRIV_OUT, "replay_meta.npz"))

    items = []
    def chk(name, exp, obs, tol, ok, src):
        if isinstance(obs, (np.bool_,)): obs = bool(obs)
        if isinstance(obs, (np.integer,)): obs = int(obs)
        if isinstance(obs, (np.floating,)): obs = float(obs)
        items.append({"item": name, "expected": exp, "observed": obs, "tol": tol, "passed": bool(ok), "source": src})

    # 1. Independently reconstruct ALL continuous 3s windows & masked targets from raw OpenPack JSONs
    xc_s1, d1_s1, m1_s1, d3_s1, m3_s1 = [], [], [], [], []
    xc_u, d1_u, m1_u, d3_u, m3_u = [], [], [], [], []
    n_ok = 0; n_fail = 0
    for u in PERMITTED:
        slist = ["S0100", "S0200", "S0300", "S0400"] if u == "U0104" else SESSIONS_5
        for s in slist:
            ts_k, kp_k, bb_k = _load_kpt(u, s)
            t_start = int(ts_k[0]); t_end = int(ts_k[-1])
            for t_lo in range(t_start, t_end - 6000, 3000):
                t_hi = t_lo + 3000
                sc, orig, scl, _, rsc = _seq_indep(ts_k, kp_k, bb_k, t_lo + 100 * np.arange(30), t_lo, t_hi)
                if sc is None: continue
                sf1, _, _, _, _ = _seq_indep(ts_k, kp_k, bb_k, t_hi + 100 * np.arange(10), t_hi, t_hi + 1000, orig, scl)
                sf3, _, _, _, rs3 = _seq_indep(ts_k, kp_k, bb_k, t_hi + 100 * np.arange(30), t_hi, t_hi + 3000, orig, scl)
                if sf1 is None or sf3 is None: continue
                cmax, fmin = rsc[1], rs3[0]
                if corrupt == "timestamps" and len(xc_u) == 0 and u == "U0206":
                    cmax = fmin
                if cmax < t_hi <= fmin: n_ok += 1
                else: n_fail += 1
                d1, m1 = _disp_target_indep(sc, sf1)
                d3, m3 = _disp_target_indep(sc, sf3)
                if corrupt == "targets" and len(d3_s1) == 0 and u == "U0101":
                    d3 = d3 + 5.0
                if u in S1_USERS:
                    xc_s1.append(sc); d1_s1.append(d1); m1_s1.append(m1); d3_s1.append(d3); m3_s1.append(m3)
                else:
                    xc_u.append(sc); d1_u.append(d1); m1_u.append(m1); d3_u.append(d3); m3_u.append(m3)

    chk("indep_raw_disjoint_zero_violations", 0, n_fail, 0,
        n_fail == 0 and n_ok == res["raw_audit_3s"]["n_disjoint_ok"],
        f"reconstructed={n_ok} expected={res['raw_audit_3s']['n_disjoint_ok']}")

    D1_s1 = np.asarray(d1_s1, np.float32); M1_s1 = np.asarray(m1_s1, np.float32)
    D3_s1 = np.asarray(d3_s1, np.float32); M3_s1 = np.asarray(m3_s1, np.float32)
    Xc_u = np.asarray(xc_u, np.float32)
    D1_u = np.asarray(d1_u, np.float32); M1_u = np.asarray(m1_u, np.float32)
    D3_u = np.asarray(d3_u, np.float32); M3_u = np.asarray(m3_u, np.float32)

    def _ns(y, m):
        c = np.maximum(m.sum(0), 1.0)
        mu = (y * m).sum(0) / c
        sd = np.maximum(np.sqrt((((y - mu) ** 2) * m).sum(0) / c), 1e-6)
        return mu, sd

    d1_mu, d1_sd = _ns(D1_s1, M1_s1)
    d3_mu, d3_sd = _ns(D3_s1, M3_s1)
    nerr = float(max(
        np.max(np.abs(d1_mu - meta["d1_mu"])), np.max(np.abs(d1_sd - meta["d1_sd"])),
        np.max(np.abs(d3_mu - meta["d3_mu"])), np.max(np.abs(d3_sd - meta["d3_sd"])),
    ))
    chk("indep_s1_masked_norm_parity", 0.0, nerr, 1e-5, nerr <= 1e-5, "d1/d3 mu & sd vs replay_meta.npz")

    # 2. Raw baseline replay (persistence_zero_disp & source_mean_disp)
    z3_obs = _w_mse(np.zeros_like(D3_u), D3_u, M3_u)
    sm3_obs = _w_mse(np.broadcast_to(d3_mu, D3_u.shape), D3_u, M3_u)
    if corrupt == "metrics":
        sm3_obs += 0.05
    b_err = max(
        abs(z3_obs - res["baselines"]["3s"]["persistence_zero_disp"]["disp_mse"]),
        abs(sm3_obs - res["baselines"]["3s"]["source_mean_disp"]["disp_mse"]),
    )
    chk("indep_baseline_3s_disp_mse_parity", 0.0, b_err, 1e-5, b_err <= 1e-5, f"zero={z3_obs:.6f} mean={sm3_obs:.6f}")

    # 3. Real seed-42 checkpoint replay (E_future_phys_disp native 1s/3s & G_jepa_token_correct effR)
    enc_e = _IndepEnc()
    ck_e = torch.load(os.path.join(CKPT_DIR, "E_future_phys_disp_seed42.pt"), map_location="cpu", weights_only=True)
    if corrupt == "weights":
        ck_e = copy.deepcopy(ck_e)
        ck_e["enc"]["norm.weight"] = ck_e["enc"]["norm.weight"] + 0.5
    enc_e.load_state_dict(ck_e["enc"])
    h1 = nn.Sequential(nn.Linear(96, 96), nn.GELU(), nn.Linear(96, 12))
    h3 = nn.Sequential(nn.Linear(96, 96), nn.GELU(), nn.Linear(96, 12))
    h1.load_state_dict(ck_e["h1"]); h3.load_state_dict(ck_e["h3"])
    h1.eval(); h3.eval()
    Zu_e = _encode(enc_e, Xc_u)
    with torch.no_grad():
        pr1 = h1(torch.from_numpy(Zu_e)).numpy() * d1_sd + d1_mu
        pr3 = h3(torch.from_numpy(Zu_e)).numpy() * d3_sd + d3_mu
    e1_obs = _w_mse(pr1, D1_u, M1_u); e3_obs = _w_mse(pr3, D3_u, M3_u)
    es42 = res["arms"]["E_future_phys_disp"]["per_seed"][0]
    e_err = max(abs(e1_obs - es42["native"]["1s"]["disp_mse"]), abs(e3_obs - es42["native"]["3s"]["disp_mse"]))
    chk("ckpt_replay_E_disp_native_heads", 0.0, e_err, 1e-4, e_err <= 1e-4,
        f"obs=({e1_obs:.5f},{e3_obs:.5f}) exp=({es42['native']['1s']['disp_mse']:.5f},{es42['native']['3s']['disp_mse']:.5f})")

    enc_g = _IndepEnc()
    ck_g = torch.load(os.path.join(CKPT_DIR, "G_jepa_token_correct_seed42.pt"), map_location="cpu", weights_only=True)
    enc_g.load_state_dict(ck_g["enc"])
    effr_g_obs = _eff_rank(_encode(enc_g, Xc_u))
    effr_g_exp = res["arms"]["G_jepa_token_correct"]["per_seed"][0]["effective_rank"]
    g_err = abs(effr_g_obs - effr_g_exp)
    chk("ckpt_replay_G_jepa_token_effR", 0.0, g_err, 0.05, g_err <= 0.05, f"obs={effr_g_obs:.4f} exp={effr_g_exp:.4f}")

    # 4. Real recorded EMA pre/post parameter receipts (both pooled & token JEPA)
    ema_ok = True; ema_max_err = 0.0
    for jname in ("F_jepa_pooled_correct", "G_jepa_token_correct"):
        sn = np.load(os.path.join(CKPT_DIR, f"{jname}_ema_step0.npz"))
        m = float(sn["m"]); kb = sn["k_before"]; qa = sn["q_after"]; ka = sn["k_after"].copy()
        if corrupt == "ema" and jname == "G_jepa_token_correct":
            ka = ka + 0.01
        err = float(np.max(np.abs(ka - (m * kb + (1.0 - m) * qa))))
        ema_max_err = max(ema_max_err, err)
        tm = res["arms"][jname]["per_seed"][0]["train_meta"]
        if not (tm["teacher_grad_is_none"] and tm["step0_enc_grad"] > 0.0 and tm["step0_pred_grad"] > 0.0 and err <= 1e-6):
            ema_ok = False
    chk("recorded_ema_pre_post_and_grads", 0.0, ema_max_err, 1e-6, ema_ok, f"max_err={ema_max_err:.2e}")

    # 5. Coverage check: all 11 arms x 3 seeds, 100 temporal reps on 4 primary arms, both regC & regB, params <= 1M
    expected_arms = [
        "B_rand_frozen", "E_future_phys_disp", "E_future_phys_disp_spd_ablation",
        "F_jepa_pooled_correct", "F_jepa_pooled_global_wrong", "F_jepa_pooled_matched_wrong", "F_jepa_pooled_pose_matched_neg",
        "G_jepa_token_correct", "G_jepa_token_global_wrong", "G_jepa_token_matched_wrong", "G_jepa_token_pose_matched_neg",
    ]
    cov_arms = all(a in res["arms"] and len(res["arms"][a]["per_seed"]) == 3 for a in expected_arms)
    max_p = max(s["train_meta"]["n_params"] for a in expected_arms for s in res["arms"][a]["per_seed"])
    cov_temp = all(
        s["temporal_controls"] is not None and s["temporal_controls"]["n_reps"] == 100
        for a in ("B_rand_frozen", "E_future_phys_disp", "F_jepa_pooled_correct", "G_jepa_token_correct")
        for s in res["arms"][a]["per_seed"]
    )
    cov_sem = ("regC_h3" in res["semantic"] and "regB_h3" in res["semantic"])
    cov_sens = ("within_operation_sampling" in res["sensitivities"] and "context_6s" in res["sensitivities"])
    chk("protocol_coverage_matrix_complete", True, bool(cov_arms and cov_temp and cov_sem and cov_sens and max_p <= 1_000_000), 0,
        cov_arms and cov_temp and cov_sem and cov_sens and max_p <= 1_000_000,
        f"arms={cov_arms} temp100={cov_temp} semBC={cov_sem} sens={cov_sens} max_p={max_p}")

    # 6. Check all 9 required static & temporal baselines present
    req_bl = [
        "persistence_zero_disp", "source_mean_disp", "source_mean_fut_pose_minus_cur_pose",
        "constant_velocity_raw", "last_frame_ridge", "last_frame_mlp",
        "last3_ar_ridge", "genuine_F0_ridge", "full_context_ridge",
    ]
    bl_ok = all(k in res["baselines"]["3s"] and k in res["baselines"]["1s"] for k in req_bl)
    chk("all_9_static_and_temporal_baselines", True, bl_ok, 0, bl_ok, f"{len(req_bl)} baselines x 3s/1s")

    all_passed = all(x["passed"] for x in items)
    rec = {
        "schema": "pbb3br2-standalone-verify-v1",
        "zero_production_imports": True,
        "fail_closed": True,
        "corruption_injected": corrupt,
        "wall_s": round(time.perf_counter() - t0, 2),
        "n_checks": len(items),
        "n_passed": sum(1 for x in items if x["passed"]),
        "all_passed": all_passed,
        "items": items,
    }
    if corrupt == "none":
        with open(os.path.join(THIS, "CMJ_PBB3BR2_FINAL_VERIFICATION_RECEIPT.json"), "w") as f:
            json.dump(rec, f, indent=2)
            f.write("\n")
    print(f"PBB3BR2_VERIFY corrupt={corrupt} passed={rec['n_passed']}/{rec['n_checks']} all_passed={all_passed} wall={rec['wall_s']}s")
    if not all_passed:
        for x in items:
            if not x["passed"]:
                print("  FAIL:", x)
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corrupt", default="none", choices=["none", "timestamps", "targets", "weights", "metrics", "ema"])
    args = ap.parse_args()
    _run_verify(args.corrupt)


if __name__ == "__main__":
    main()
