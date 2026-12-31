#!/usr/bin/env python3
"""PB-S2C1 Worker — Survival-Conditioned Persistent Memory.

Reuses all 20 frozen S2B1/S2B2 checkpoints (4 in pbs2b1/checkpoints, 16 in pbs2b2/checkpoints).
Verifies exact S2B2 parity before scoring.
Primary input: S2B1 F_raw. Secondary input: S2B1 H_raw.
"""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PB = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(PB, "pbs2b1"))
sys.path.insert(0, os.path.join(PB, "pbs2b2"))
import pbs2b1_run as s2  # noqa: E402
import pbs2b2_run as s2b2  # noqa: E402

PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
S2_CKPT = os.path.join(PRIV, "pbs2b1", "checkpoints")
S2B2_CKPT = os.path.join(PRIV, "pbs2b2", "checkpoints")
S2B2_EVAL = os.path.join(PRIV, "pbs2b2", "eval")
PRIV_OUT = os.path.join(PRIV, "pbs2c1")
EVAL_OUT = os.path.join(PRIV_OUT, "eval")
REPLAY_OUT = os.path.join(PRIV_OUT, "replay")
for _d in (PRIV_OUT, EVAL_OUT, REPLAY_OUT):
    os.makedirs(_d, exist_ok=True)

DEPLOY_METHODS = ["A", "B", "C", "D", "E", "F", "G"]
OPS = ["sel_f1", "sel_seg50", "sel_early_constrained"]
GAMMAS_A = [0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0]
RHO_GRID = [0.80, 0.90, 0.95, 0.975, 0.99, 1.0]
BETA_GRID = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
B_L_GRID = [4, 8]
B_LAM_GRID = [0.0, 0.1, 0.3]
B_BETA_GRID = [1, 4, 16]
BG_GRID = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
EPS = 1e-15


def build_cfgs():
    return {
        "A": [(g,) for g in GAMMAS_A],
        "B": [(L, lm, bt) for L in B_L_GRID for lm in B_LAM_GRID for bt in B_BETA_GRID],
        "C": [(rho,) for rho in RHO_GRID],
        "D": [(rho, bt) for rho in RHO_GRID for bt in BETA_GRID],
        "E": [(rho, bt) for rho in RHO_GRID for bt in BETA_GRID],
        "F": [(rho, bt) for rho in RHO_GRID for bt in BETA_GRID],
        "G": [(rho, bt) for rho in RHO_GRID for bt in BETA_GRID],
    }


CFGS = build_cfgs()


def persistent_memory(probs: np.ndarray, s_step: np.ndarray | None, rho: float, beta: float):
    """Exact float64 persistent memory recurrence.

    c_t = clip(s_step[t], 0, 1)^beta  (with s_step[t] for t>=1; c_t = 1.0 if s_step is None)
    M_t = rho * c_t * M_{t-1} + p_t
    Z_t = rho * c_t * Z_{t-1} + 1.0
    q_t = M_t / Z_t
    M_0 = p_0, Z_0 = 1.0.
    Returns (q [T, C], Z [T], ret [T] = rho*c_t, c [T]).
    """
    p = np.asarray(probs, dtype=np.float64)
    T, C = p.shape
    q = np.empty((T, C), dtype=np.float64)
    Z = np.empty(T, dtype=np.float64)
    ret = np.ones(T, dtype=np.float64)
    c_arr = np.ones(T, dtype=np.float64)
    M = p[0].copy()
    z = 1.0
    q[0] = M
    Z[0] = z
    if T > 1:
        if s_step is None:
            c_arr[1:] = 1.0
        else:
            c_arr[1:] = np.clip(s_step[1:], 0.0, 1.0) ** beta
        ret[1:] = rho * c_arr[1:]
        for t in range(1, T):
            r = ret[t]
            M = r * M + p[t]
            z = r * z + 1.0
            q[t] = M / z
            Z[t] = z
    return q, Z, ret, c_arr


def imu_continuity(pI_arr: np.ndarray) -> np.ndarray:
    T = pI_arr.shape[0]
    out = np.ones(T, dtype=np.float64)
    if T > 1:
        out[1:] = 1.0 - 0.5 * np.sum(np.abs(pI_arr[1:] - pI_arr[:-1]), axis=1)
    return np.clip(out, 0.0, 1.0)


def oracle_step_cont(y: np.ndarray) -> np.ndarray:
    T = len(y)
    out = np.ones(T, dtype=np.float64)
    if T > 1:
        out[1:] = (y[1:] == y[:-1]).astype(np.float64)
    return out


def shuffle_s_step(s_step: np.ndarray, rot: int, seed: int, p: str) -> np.ndarray:
    """Temporally shuffle sF(t,1) for t>=1 preserving marginal distribution within participant."""
    out = np.ones_like(s_step, dtype=np.float64)
    if len(s_step) > 1:
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([20270, rot, seed, s2.pnum(p)])))
        out[1:] = rng.permutation(s_step[1:])
    return out


def apply_mem(method: str, params: tuple, p_in: np.ndarray, pI_arr: np.ndarray,
              sF_full: np.ndarray, sH_1: np.ndarray, sJ_1: np.ndarray,
              sF_shuf: np.ndarray | None = None, s_oracle: np.ndarray | None = None):
    """Returns (q, Z, ret, c_arr). For A/B, Z/ret/c_arr are None."""
    if method == "A":
        return s2b2.fixed_ema(p_in, params[0]), None, None, None
    if method == "B":
        return s2b2.bounded_memory(p_in, sF_full, params[0], params[1], int(params[2])), None, None, None
    if method == "C":
        return persistent_memory(p_in, None, float(params[0]), 1.0)
    if method == "D":
        return persistent_memory(p_in, sH_1, float(params[0]), float(params[1]))
    if method == "E":
        return persistent_memory(p_in, sJ_1, float(params[0]), float(params[1]))
    if method == "F":
        return persistent_memory(p_in, imu_continuity(pI_arr), float(params[0]), float(params[1]))
    if method == "G":
        return persistent_memory(p_in, sF_full[:, 0], float(params[0]), float(params[1]))
    if method == "H":
        assert sF_shuf is not None
        return persistent_memory(p_in, sF_shuf, float(params[0]), float(params[1]))
    if method == "I":
        assert s_oracle is not None
        return persistent_memory(p_in, s_oracle, float(params[0]), 1.0)
    raise ValueError(method)


def mem_diagnostics(Z: np.ndarray, ret: np.ndarray, c_arr: np.ndarray,
                    s_step: np.ndarray | None, y: np.ndarray, meta: dict) -> dict:
    T = len(y)
    is_bnd = np.zeros(T, dtype=bool)
    if T > 1:
        is_bnd[1:] = y[1:] != y[:-1]
    st = meta["stable"]
    return {
        "mean_Z": float(np.mean(Z)),
        "median_Z": float(np.median(Z)),
        "p10_Z": float(np.percentile(Z, 10)),
        "frac_Z_lt_2_stable": float(np.mean(Z[st] < 2.0)) if st.any() else None,
        "ret_boundary": float(np.mean(ret[is_bnd])) if is_bnd.any() else None,
        "ret_stable": float(np.mean(ret[st])) if st.any() else None,
        "c_boundary": float(np.mean(c_arr[is_bnd])) if is_bnd.any() else None,
        "c_stable": float(np.mean(c_arr[st])) if st.any() else None,
        "mean_s_step": float(np.mean(s_step[1:])) if (s_step is not None and T > 1) else 1.0,
    }


def select_ops(pf_probs: dict, pf_pI: dict, pf_sF: dict, pf_sH1: dict, pf_sJ1: dict,
               pf_parts: list[str], y_map: dict, meta_map: dict):
    all_grid = {}
    z_mean_cache = {}
    for m in DEPLOY_METHODS:
        rows = []
        for params in CFGS[m]:
            m_map = {}
            z_vals = []
            for p in pf_parts:
                q, Z, _, _ = apply_mem(m, params, pf_probs[p], pf_pI[p], pf_sF[p], pf_sH1[p], pf_sJ1[p])
                m_map[p] = q
                if Z is not None:
                    z_vals.append(float(np.mean(Z)))
            if m == "G":
                z_mean_cache[tuple(params)] = float(np.mean(z_vals))
            for b in BG_GRID:
                sc = s2b2.score_pf_candidate(m_map, b, pf_parts, y_map, meta_map)
                rows.append({"params": list(params), "b": float(b), **sc})
        all_grid[m] = rows

    def k_f1(r):
        return (-r["macro_f1_19"], -r["mean_early03_acc"], r["false_changes_per_1k_stable"],
                abs(r["b"]), repr(tuple(r["params"])), r["b"])

    def k_seg(r):
        return (-r["seg_f1_50_nobg"], -r["macro_f1_19"], r["false_changes_per_1k_stable"],
                abs(r["b"]), repr(tuple(r["params"])), r["b"])

    def k_early(r):
        return (-r["mean_early03_acc"], -r["macro_f1_19"], r["false_changes_per_1k_stable"],
                abs(r["b"]), repr(tuple(r["params"])), r["b"])

    sel_f1 = {m: {"feasible": True, **min(all_grid[m], key=k_f1)} for m in DEPLOY_METHODS}
    sel_seg50 = {m: {"feasible": True, **min(all_grid[m], key=k_seg)} for m in DEPLOY_METHODS}

    # Constraint reference: Seg50-selected fixed EMA (A) on same (rot, seed) policy_fit IID
    ref_A = sel_seg50["A"]
    f1_min = ref_A["macro_f1_19"] - 0.005
    s50_min = ref_A["seg_f1_50_nobg"] - 0.01
    fp_max = 1.05 * ref_A["false_changes_per_1k_stable"]
    pbg_max = ref_A["bg2fg_pre_false_rate"] + 0.02
    pfg_max = ref_A["fg2bg_pre_false_rate"] + 0.02

    sel_early = {}
    for m in DEPLOY_METHODS:
        feas = []
        best_v = None
        for r in all_grid[m]:
            v_f1 = max(0.0, f1_min - r["macro_f1_19"])
            v_s50 = max(0.0, s50_min - r["seg_f1_50_nobg"])
            v_fp = max(0.0, r["false_changes_per_1k_stable"] - fp_max)
            v_pbg = max(0.0, r["bg2fg_pre_false_rate"] - pbg_max)
            v_pfg = max(0.0, r["fg2bg_pre_false_rate"] - pfg_max)
            if v_f1 == 0.0 and v_s50 == 0.0 and v_fp == 0.0 and v_pbg == 0.0 and v_pfg == 0.0:
                feas.append(r)
            else:
                nv = v_f1 * 100.0 + v_s50 * 50.0 + v_fp + v_pbg * 50.0 + v_pfg * 50.0
                if best_v is None or nv < best_v["score"]:
                    best_v = {"score": nv, "params": r["params"], "b": r["b"],
                              "v_f1": v_f1, "v_seg50": v_s50, "v_fp1k": v_fp,
                              "v_pre_bg2fg": v_pbg, "v_pre_fg2bg": v_pfg}
        if feas:
            sel_early[m] = {"feasible": True, "n_feasible": len(feas), "n_total": len(all_grid[m]), **min(feas, key=k_early)}
        else:
            sel_early[m] = {"feasible": False, "n_feasible": 0, "n_total": len(all_grid[m]), "params": None, "b": None, "best_violation": best_v}

    # Matched effective-memory fixed EMA control (A_eff) computed from policy_fit G mean_Z
    sel_out = {"sel_f1": sel_f1, "sel_seg50": sel_seg50, "sel_early_constrained": sel_early}
    for op in OPS:
        ge = sel_out[op]["G"]
        if not ge["feasible"]:
            sel_out[op]["A_eff"] = {"feasible": False, "params": None, "b": None, "pf_mean_Z_G": None}
            continue
        mean_z = z_mean_cache[tuple(ge["params"])]
        gamma_eff = float(np.clip(1.0 / max(mean_z, 1.0), 0.01, 1.0))
        m_map = {p: s2b2.fixed_ema(pf_probs[p], gamma_eff) for p in pf_parts}
        rows_ae = [{"params": [gamma_eff], "b": float(b), **s2b2.score_pf_candidate(m_map, b, pf_parts, y_map, meta_map)} for b in BG_GRID]
        key_fn = k_f1 if op == "sel_f1" else (k_seg if op == "sel_seg50" else k_early)
        best_ae = min(rows_ae, key=key_fn)
        sel_out[op]["A_eff"] = {"feasible": True, "pf_mean_Z_G": mean_z, **best_ae}

    constraints = {
        "ref_A_params": ref_A["params"], "ref_A_b": ref_A["b"],
        "ref_A_macro_f1_19": ref_A["macro_f1_19"],
        "ref_A_seg_f1_50_nobg": ref_A["seg_f1_50_nobg"],
        "ref_A_fp1k": ref_A["false_changes_per_1k_stable"],
        "ref_A_bg2fg_pre": ref_A["bg2fg_pre_false_rate"],
        "ref_A_fg2bg_pre": ref_A["fg2bg_pre_false_rate"],
        "f1_min": f1_min, "s50_min": s50_min, "fp_max": fp_max, "pbg_max": pbg_max, "pfg_max": pfg_max,
    }
    return {**sel_out, "constraints": constraints}


def load_ckpt(rot: int, seed: int, device: torch.device):
    for cpath in (os.path.join(S2_CKPT, f"rot{rot}_seed{seed}.pt"),
                  os.path.join(S2B2_CKPT, f"rot{rot}_seed{seed}.pt")):
        if os.path.exists(cpath):
            ck = torch.load(cpath, map_location="cpu", weights_only=False)
            f_src = s2.SourceFusionHead().to(device); f_src.load_state_dict(ck["f_src"]); f_src.eval()
            m_F = s2.SurvivalGate().to(device); m_F.load_state_dict(ck["m_F"]); m_F.eval()
            m_H = s2.ECEPNet().to(device); m_H.load_state_dict(ck["m_H"]); m_H.eval()
            m_J = s2.ECEPNet().to(device); m_J.load_state_dict(ck["m_J"]); m_J.eval()
            return f_src, m_F, m_H, m_J, float(ck["T_I"]), float(ck["T_IV"]), os.path.basename(os.path.dirname(cpath))
    raise FileNotFoundError(f"Missing S2B1/S2B2 checkpoint for rot={rot} seed={seed}")


def run_config(rot: int, seed: int, ann_db: dict, device: torch.device):
    out_json = os.path.join(EVAL_OUT, f"rot{rot}_seed{seed}.json")
    if os.path.exists(out_json):
        print(f"  SKIP existing rot={rot} seed={seed}", flush=True)
        return
    t0 = time.perf_counter()
    torch.manual_seed(seed); np.random.seed(seed)
    sp = s2.rotation_splits(rot)
    pf_parts, ev_parts = sp["policy_fit"], sp["evaluation"]
    assert "sbj_0" not in pf_parts and "sbj_0" not in ev_parts
    s2b2_prev = json.load(open(os.path.join(S2B2_EVAL, f"rot{rot}_seed{seed}.json")))

    # Load frozen IMU and S2B1/S2B2 checkpoints
    m_imu = s2.FrozenIMU().to(device)
    m_imu.load_state_dict(torch.load(os.path.join(s2.IMU_CKPT, f"method1_rotation{rot}_seed{seed}.pt"), map_location="cpu", weights_only=False)["state_dict"])
    m_imu.eval()
    f_src, m_F, m_H, m_J, T_I, T_IV, ckpt_src = load_ckpt(rot, seed, device)

    h_map, zI_map, v_map, y_map, meta_map = {}, {}, {}, {}, {}
    log_pI, pI, log_pIV, logL = {}, {}, {}, {}
    with torch.no_grad():
        for p in pf_parts + ev_parts:
            xi = torch.as_tensor(np.asarray(np.load(os.path.join(s2.STD_DIR, f"rotation{rot}", f"{p}_inertial.npy")), np.float32), device=device)
            xv = torch.as_tensor(np.asarray(np.load(os.path.join(s2.STD_DIR, f"rotation{rot}", f"{p}_visual.npy")), np.float32), device=device)
            h, zI = m_imu.extract(xi)
            h_map[p] = h.detach(); v_map[p] = xv
            zI_np = zI.detach().cpu().numpy().astype(np.float64)
            zIV_np = f_src(h, xv).cpu().numpy().astype(np.float64)
            lpi = s2.log_softmax64(zI_np / T_I)
            lpv = s2.log_softmax64(zIV_np / T_IV)
            log_pI[p] = lpi; pI[p] = np.exp(lpi); log_pIV[p] = lpv; logL[p] = lpv - lpi
            y = s2.load_labels_raw(ann_db, p, int(xi.shape[0]))
            y_map[p] = y; meta_map[p] = s2.prep_meta(y)

    def compute_FH_raw(p: str, dl: np.ndarray):
        T = len(dl); u = s2.newest_arrived_u(dl); has = u >= 0; us = np.maximum(u, 0)
        d = np.where(has, np.arange(T) - u, 0).astype(np.int64)
        lpi_t = log_pI[p]; pi_t = pI[p]
        lpv_u = np.where(has[:, None], log_pIV[p][us], lpi_t)
        ll_u = np.where(has[:, None], logL[p][us], 0.0)
        d0 = np.flatnonzero(has & (d == 0)); vt = np.flatnonzero(has & (d > 0))
        lpF = lpi_t.copy()
        if d0.size:
            lpF[d0] = lpv_u[d0]
        if vt.size:
            with torch.no_grad():
                gf = torch.sigmoid(m_F(h_map[p][torch.as_tensor(u[vt], device=device)],
                                       h_map[p][torch.as_tensor(vt, device=device)],
                                       torch.as_tensor((d[vt].astype(np.float32) / 8.0)[:, None], device=device))).cpu().numpy().astype(np.float64)[:, None]
            lpF[vt] = s2.log_softmax64(lpi_t[vt] + gf * ll_u[vt])
        lpH, _ = s2.infer_ecep_seq(m_H, h_map[p], u, lpi_t, logL[p], pi_t, device)
        return lpF, lpH, u

    # Deployable signals (computed once per participant)
    sF_map, sH1_map, sJ1_map = {}, {}, {}
    for p in pf_parts + ev_parts:
        sF_f, sH_f, sJ_f = s2b2.compute_deployable_signals(h_map[p], pI[p], m_F, m_H, m_J, device)
        sF_map[p] = sF_f
        sH1_map[p] = sH_f[:, 0].copy()
        sJ1_map[p] = sJ_f[:, 0].copy()

    # Precompute policy_fit IID probabilities
    pf_F_lp, pf_H_lp, pf_F_p, pf_H_p = {}, {}, {}, {}
    for p in pf_parts:
        dl = s2.eval_delay_trace("iid_uniform_0_8", rot, p, meta_map[p]["T"])
        lpF, lpH, _ = compute_FH_raw(p, dl)
        pf_F_lp[p] = lpF; pf_H_lp[p] = lpH
        pf_F_p[p] = np.exp(lpF); pf_H_p[p] = np.exp(lpH)

    # Selection on policy_fit IID only
    sel_F = select_ops(pf_F_p, pI, sF_map, sH1_map, sJ1_map, pf_parts, y_map, meta_map)
    sel_H = select_ops(pf_H_p, pI, sF_map, sH1_map, sJ1_map, pf_parts, y_map, meta_map)

    max_s2b2_diff = 0.0
    metrics_F, metrics_H = {}, {}
    mem_diag_F = {}
    mem_latency_s = 0.0
    sF_shuf_ev = {p: shuffle_s_step(sF_map[p][:, 0], rot, seed, p) for p in ev_parts}
    oracle_ev = {p: oracle_step_cont(y_map[p]) for p in ev_parts}

    for reg in s2.REGIMES:
        metrics_F[reg] = {}
        metrics_H[reg] = {}
        for p in ev_parts:
            dl = s2.eval_delay_trace(reg, rot, p, meta_map[p]["T"])
            lpF, lpH, u_idx = compute_FH_raw(p, dl)

            # Verify exact S2B2 raw input parity
            f1_F = s2b2._macro_f1_19_fast(np.argmax(lpF, axis=1), y_map[p])
            f1_H = s2b2._macro_f1_19_fast(np.argmax(lpH, axis=1), y_map[p])
            max_s2b2_diff = max(
                max_s2b2_diff,
                abs(f1_F - s2b2_prev["metrics_F"][reg][p]["raw_in"]["macro_f1_19"]),
                abs(f1_H - s2b2_prev["metrics_H"][reg][p]["raw_in"]["macro_f1_19"]),
            )

            for tag, lp_in, sel_obj, dst in (("F", lpF, sel_F, metrics_F[reg]), ("H", lpH, sel_H, metrics_H[reg])):
                p_in = np.exp(lp_in)
                md = {"raw_in": s2b2.score_full(p_in, 0.0, y_map[p], meta_map[p])}
                # Full fixed A raw grid (b=0) descriptive
                for g in (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0):
                    md[f"A_g{g}_b0"] = s2b2.score_full(s2b2.fixed_ema(p_in, g), 0.0, y_map[p], meta_map[p])
                # Selected operating points for A, A_eff, B, C, D, E, F, G + matched diagnostic H & I
                for op in OPS:
                    for m in DEPLOY_METHODS + ["A_eff"]:
                        e = sel_obj[op][m]
                        if not e["feasible"]:
                            md[f"{m}__{op}"] = None
                            continue
                        t_m0 = time.perf_counter()
                        if m == "A_eff":
                            q, Z, ret, c_arr = s2b2.fixed_ema(p_in, float(e["params"][0])), None, None, None
                        else:
                            q, Z, ret, c_arr = apply_mem(m, tuple(e["params"]), p_in, pI[p], sF_map[p], sH1_map[p], sJ1_map[p])
                        if reg == "fixed4" and tag == "F" and m == "G":
                            mem_latency_s += (time.perf_counter() - t_m0)
                        md[f"{m}__{op}"] = s2b2.score_full(q, float(e["b"]), y_map[p], meta_map[p])
                        # Record persistent memory diagnostics on primary F_input fixed4
                        if reg == "fixed4" and tag == "F" and Z is not None:
                            ss = sH1_map[p] if m == "D" else (sJ1_map[p] if m == "E" else (imu_continuity(pI[p]) if m == "F" else (sF_map[p][:, 0] if m == "G" else None)))
                            mem_diag_F.setdefault(op, {}).setdefault(m, {})[p] = mem_diagnostics(Z, ret, c_arr, ss, y_map[p], meta_map[p])
                    # Diagnostic H (temporally shuffled sF matched to G_selected) & I (oracle boundary reset matched to G rho/b)
                    ge = sel_obj[op]["G"]
                    if ge["feasible"]:
                        qh, Zh, reth, ch = apply_mem("H", tuple(ge["params"]), p_in, pI[p], sF_map[p], sH1_map[p], sJ1_map[p], sF_shuf=sF_shuf_ev[p])
                        md[f"H_shuf_diag__{op}"] = s2b2.score_full(qh, float(ge["b"]), y_map[p], meta_map[p])
                        qi, Zi, reti, ci = apply_mem("I", (ge["params"][0], 1.0), p_in, pI[p], sF_map[p], sH1_map[p], sJ1_map[p], s_oracle=oracle_ev[p])
                        md[f"I_oracle_diag__{op}"] = s2b2.score_full(qi, float(ge["b"]), y_map[p], meta_map[p])
                        if reg == "fixed4" and tag == "F":
                            mem_diag_F.setdefault(op, {}).setdefault("H_shuf_diag", {})[p] = mem_diagnostics(Zh, reth, ch, sF_shuf_ev[p], y_map[p], meta_map[p])
                            mem_diag_F.setdefault(op, {}).setdefault("I_oracle_diag", {})[p] = mem_diagnostics(Zi, reti, ci, oracle_ev[p], y_map[p], meta_map[p])
                # Oracle I raw reference (rho=0.95, 0.99, 1.0; b=0)
                for ro in (0.95, 0.99, 1.0):
                    qi, _, _, _ = apply_mem("I", (ro, 1.0), p_in, pI[p], sF_map[p], sH1_map[p], sJ1_map[p], s_oracle=oracle_ev[p])
                    md[f"I_oracle_rho{ro}_b0"] = s2b2.score_full(qi, 0.0, y_map[p], meta_map[p])
                dst[p] = md

            if seed == 42 and reg in ("fixed0", "fixed4", "iid_uniform_0_8"):
                np.savez_compressed(
                    os.path.join(REPLAY_OUT, f"rot{rot}_{p}_{reg}.npz"),
                    y=y_map[p], delays=dl, u_idx=u_idx,
                    pI=pI[p].astype(np.float32),
                    lp_F=lpF.astype(np.float32),
                    lp_H=lpH.astype(np.float32),
                    sF=sF_map[p].astype(np.float32),
                    sH1=sH1_map[p].astype(np.float32),
                    sJ1=sJ1_map[p].astype(np.float32),
                    sF_shuf=sF_shuf_ev[p].astype(np.float32),
                )

    if seed == 42:
        for p in pf_parts:
            np.savez_compressed(
                os.path.join(REPLAY_OUT, f"pf_rot{rot}_{p}_iid.npz"),
                y=y_map[p],
                pI=pI[p].astype(np.float32),
                lp_F=pf_F_lp[p].astype(np.float32),
                lp_H=pf_H_lp[p].astype(np.float32),
                sF=sF_map[p].astype(np.float32),
                sH1=sH1_map[p].astype(np.float32),
                sJ1=sJ1_map[p].astype(np.float32),
            )

    if max_s2b2_diff > 1e-4:
        raise RuntimeError(f"S2B2 parity FAILED rot={rot} seed={seed}: {max_s2b2_diff:.3e}")

    rec = {
        "rot": rot, "seed": seed, "ckpt_src": ckpt_src,
        "elapsed_sec": time.perf_counter() - t0,
        "mem_latency_fixed4_F_G_sec": mem_latency_s,
        "max_s2b2_macro_f1_diff": max_s2b2_diff,
        "sel_F": sel_F,
        "sel_H": sel_H,
        "mem_diag_F_fixed4": mem_diag_F,
        "metrics_F": metrics_F,
        "metrics_H": metrics_H,
    }
    tmp_j = out_json + ".tmp"
    with open(tmp_j, "w") as f:
        json.dump(rec, f)
    os.replace(tmp_j, out_json)
    print(f"  DONE rot={rot} seed={seed} ckpt={ckpt_src} elapsed={rec['elapsed_sec']:.1f}s s2b2_diff={max_s2b2_diff:.2e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    ann_db = json.load(open(s2.ANN_PATH))
    jobs = [(r, s) for r in s2.ROTS for s in s2.SEEDS]
    mine = [j for i, j in enumerate(jobs) if i % args.num_shards == args.shard]
    print(f"[PB-S2C1 shard {args.shard}/{args.num_shards}] {len(mine)} configs on {device}", flush=True)
    for r, s in mine:
        run_config(r, s, ann_db, device)


if __name__ == "__main__":
    main()
