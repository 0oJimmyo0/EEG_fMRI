#!/usr/bin/env python3
"""Vectorized exact float64 sufficient-statistics engine for ICME-R12I 0B + Offset Removal.

Exact float64 parity with r12h_engine_fast.py and repaired_v2 float64 sums,
accelerated ~20-40x by:
  1. Skipping unused inner-fold linear maps (reusing verified selected alpha_norm
     mapped to exact float64 candidate indices).
  2. Vectorizing outer linear maps, temporal-mean/variance sufficient statistics,
     and core-variance V across draws using BLAS gemm.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import hashlib
import json
import multiprocessing as mp
import pathlib
import sys
import time
from typing import Any

import numpy as np

AUDIT_DIR = pathlib.Path(__file__).resolve().parent
WT = AUDIT_DIR.parents[2]
R12H_DIR = WT / "pilot/transfer/icme_r12h"
R12H_PRIV = pathlib.Path(os.environ.get("ICME_R12H_PRIVATE_ROOT", str(WT.parent / "runs/icme-r12h-internal")))
REPAIR_TASKS = R12H_PRIV / "repaired_v2" / "tasks"
PRIV_OUT = WT.parent / "runs/icme-r12i-audit-internal"

for d in (R12H_DIR, WT / "pilot/transfer/icme_r10"):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import r12h_common as rc  # noqa: E402
import r12h_engine as eng  # noqa: E402
import r12h_generator as gen  # noqa: E402

SCHEMA = "icme-r12i-f64-suffstats-v1"
EXT_METRICS = tuple(rc.METRICS) + (
    "mean_energy",
    "temp_energy",
    "mean_align",
    "temp_align",
    "zero_mean",
    "zero_temp",
    "nmse_c",
    "improvement_zero_c",
    "improvement_trainmean_c",
    "r2_eval_c",
    "delta_nmse_c",
    "nmse_yc_pc",
)
EXT_IDX = {k: i for i, k in enumerate(EXT_METRICS)}
LOG_GRID = np.log10(np.asarray(rc.ALPHA_GRID, dtype=np.float64))

_BUNDLE = None
_SIGNALS = None
_E_TEST = None
_E_REF = None
_PRIM_CONDS = None
_SIG_KEYS = None
_SIG_MAP = None


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _precompute_outer_only(alloc, features_rep, eval_indices, signals, signal_keys, universe_core):
    nslots = len(alloc["slot_pid_idx"])
    xs = [features_rep[int(alloc["slot_pid_idx"][s]),
                       int(alloc["offsets"][s]):int(alloc["offsets"][s]) + int(alloc["lengths"][s]), :]
          for s in range(nslots)]
    X_train = np.concatenate(xs, axis=0)
    outer = eng.design_svd(X_train)
    n = int(outer["n_train"])
    eval_X = features_rep[eval_indices, :, :].reshape(rc.N_EVAL * rc.FRAMES, -1)
    Q_eval = eng.eval_Q(outer, eval_X)
    s = np.asarray(outer["singular_values"], dtype=np.float64)
    U = np.asarray(outer["U"], dtype=np.float64)
    c_map = eng.fixed_df_alpha(s, rc.FIXED_DF_RHO * n)
    c_alpha_norm = float(c_map["alpha_actual"] / n)
    grid = [float(a) for a in rc.ALPHA_GRID]
    candidates = sorted(set(grid) | {float(rc.FIXED_NORM_ALPHA), c_alpha_norm})
    cand_index = {float(a): i for i, a in enumerate(candidates)}
    L_maps = []
    for anorm in candidates:
        alpha_actual = float(anorm) * n
        f = np.zeros_like(s)
        pos = s > 0.0
        f[pos] = s[pos] / (s[pos] ** 2 + alpha_actual)
        M = (Q_eval * f[None, :]) @ U.T
        row_corr = (1.0 - M.sum(axis=1)) / float(n)
        L_maps.append(M + row_corr[:, None])
    tr_pid = alloc["train_pid_idx"]
    tr_fr = alloc["train_frame_idx"]
    core_idx = np.asarray(universe_core[int(alloc["universe"])], dtype=np.int64)
    nS = len(signal_keys)
    nCand = len(candidates)
    ne = rc.N_EVAL
    T = rc.FRAMES
    Q = rc.Q_ROIS
    S_eval = np.empty((nS, ne, T, Q), dtype=np.float64)
    S1 = np.empty((nS, ne, Q), dtype=np.float64)
    S2 = np.empty((nS, ne, Q), dtype=np.float64)
    P_S_outer = np.empty((nS, nCand, ne, T, Q), dtype=np.float64)
    PS1 = np.empty((nS, nCand, ne, Q), dtype=np.float64)
    PS2 = np.empty((nS, nCand, ne, Q), dtype=np.float64)
    SPS = np.empty((nS, nCand, ne, Q), dtype=np.float64)
    S_train_mean = np.empty((nS, Q), dtype=np.float64)
    S_core = np.empty((nS, len(core_idx) * T, Q), dtype=np.float64)
    S_core_var = np.empty((nS, Q), dtype=np.float64)
    S_core_mean = np.empty((nS, Q), dtype=np.float64)
    for si, k in enumerate(signal_keys):
        S = np.asarray(signals[k], dtype=np.float64)
        St = S[tr_pid, tr_fr, :]
        S_train_mean[si] = St.mean(axis=0)
        Sc = S[core_idx, :, :].reshape(-1, Q)
        S_core[si] = Sc
        S_core_var[si] = Sc.var(axis=0, ddof=0)
        S_core_mean[si] = Sc.mean(axis=0)
        Se = S[eval_indices, :, :]
        S_eval[si] = Se
        S1[si] = Se.mean(axis=1)
        S2[si] = (Se * Se).mean(axis=1)
        for ci, L in enumerate(L_maps):
            PS = (L @ St).reshape(ne, T, Q)
            P_S_outer[si, ci] = PS
            PS1[si, ci] = PS.mean(axis=1)
            PS2[si, ci] = (PS * PS).mean(axis=1)
            SPS[si, ci] = (Se * PS).mean(axis=1)
    return {
        "candidates": candidates,
        "grid_indices": np.asarray([cand_index[float(a)] for a in grid], dtype=np.int64),
        "c_alpha_index": int(cand_index[c_alpha_norm]),
        "fixed_norm_index": int(cand_index[float(rc.FIXED_NORM_ALPHA)]),
        "L_maps": L_maps,
        "S_eval": S_eval, "S1": S1, "S2": S2,
        "P_S_outer": P_S_outer, "PS1": PS1, "PS2": PS2, "SPS": SPS,
        "S_train_mean": S_train_mean,
        "S_core": S_core, "S_core_var": S_core_var, "S_core_mean": S_core_mean,
        "core_idx": core_idx,
        "train_pid": tr_pid, "train_frame": tr_fr,
        "eval_indices": np.asarray(eval_indices, dtype=np.int64),
    }


def _map_alpha(alpha_f32: np.ndarray, pc: dict[str, Any]) -> np.ndarray:
    nC, D, nA = alpha_f32.shape
    grid_cand = pc["grid_indices"]
    out = np.empty((nC, D, nA), dtype=np.int64)
    for arm_i in (0, 1, 4):
        lvals = np.log10(np.asarray(alpha_f32[:, :, arm_i], dtype=np.float64))
        diffs = np.abs(lvals[:, :, None] - LOG_GRID[None, None, :])
        gidx = np.argmin(diffs, axis=2)
        out[:, :, arm_i] = grid_cand[gidx]
    out[:, :, 2] = int(pc["c_alpha_index"])
    out[:, :, 3] = int(pc["fixed_norm_index"])
    return out


def _eval_grid_vectorized(pc: dict[str, Any], E_draws: np.ndarray,
                          active_conds: list[dict[str, Any]],
                          alpha_idx: np.ndarray) -> tuple[np.ndarray, float]:
    """Vectorized evaluation over all D draws at once! Returns (nC, D, 5, 23), max_closure."""
    D = E_draws.shape[0]
    nC = len(active_conds)
    nA = len(rc.ARMS)
    ne = rc.N_EVAL
    T = rc.FRAMES
    Q = rc.Q_ROIS
    nCand = len(pc["candidates"])
    nS = pc["S_eval"].shape[0]

    sig_idx = np.zeros(nC, dtype=np.int64)
    cs = np.zeros(nC, dtype=np.float64)
    ce = np.zeros(nC, dtype=np.float64)
    for i, c in enumerate(active_conds):
        cs[i] = float(c["c_s"])
        ce[i] = float(c["c_e"])
        if c["teacher"] is not None:
            sig_idx[i] = _SIG_MAP[rc.signal_key(c["teacher"], c["mapping"])]

    # V and ybar for all (nC, D, Q) in one vectorized pass
    E_core = E_draws[:, pc["core_idx"], :, :].reshape(D, -1, Q)  # (D, 1080, 64)
    E_core_mean = E_core.mean(axis=1)  # (D, 64)
    E_core_var = E_core.var(axis=1, ddof=0)  # (D, 64)
    # cross_core: (nS, D, Q)
    cross_core = np.einsum("snq,dnq->sdq", pc["S_core"], E_core) / float(E_core.shape[1]) \
        - pc["S_core_mean"][:, None, :] * E_core_mean[None, :, :]
    V = ((cs * cs)[:, None, None] * pc["S_core_var"][sig_idx][:, None, :]
         + (ce * ce)[:, None, None] * E_core_var[None, :, :]
         + (2.0 * cs * ce)[:, None, None] * cross_core[sig_idx])  # (nC, D, Q)

    E_train = E_draws[:, pc["train_pid"], pc["train_frame"], :]  # (D, 360, 64)
    E_train_mean = E_train.mean(axis=1)  # (D, 64)
    ybar = cs[:, None, None] * pc["S_train_mean"][sig_idx][:, None, :] + ce[:, None, None] * E_train_mean[None, :, :]

    # Eval residual stats for all draws: (D, ne, Q)
    E_ev = E_draws[:, pc["eval_indices"], :, :]  # (D, ne, T, Q)
    E1 = E_ev.mean(axis=2)  # (D, ne, Q)
    E2 = (E_ev * E_ev).mean(axis=2)  # (D, ne, Q)
    # SE: (nS, D, ne, Q)
    SE = np.einsum("sptq,dptq->sdpq", pc["S_eval"], E_ev) / float(T)
    # EPS: (nS, nCand, D, ne, Q) via fast chunked/einsum? Let's compute ONLY needed (si, ai) pairs?
    # Better: flatten (p,q) and use matrix multiply per (si, ai)!
    E_ev_flat = E_ev.transpose(1, 3, 0, 2).reshape(ne * Q, D, T)  # no, simpler: (D, T) per (p,q)? No, matmul over T!
    # E_train matmul: L_maps[ai] @ E_train for all D draws at once!
    # E_train_m shape: (360, D * Q)
    E_train_m = E_train.transpose(1, 0, 2).reshape(360, D * Q)

    uniq_ai = np.unique(alpha_idx)
    PE1 = np.zeros((nCand, D, ne, Q), dtype=np.float64)
    PE2 = np.zeros((nCand, D, ne, Q), dtype=np.float64)
    EPE = np.zeros((nCand, D, ne, Q), dtype=np.float64)
    PSPE = np.zeros((nS, nCand, D, ne, Q), dtype=np.float64)
    SPE = np.zeros((nS, nCand, D, ne, Q), dtype=np.float64)
    EPS = np.zeros((nS, nCand, D, ne, Q), dtype=np.float64)

    # Precompute EPS once per (si, ai) across all D draws
    present_si = sorted(set(int(sig_idx[i]) for i in range(nC) if active_conds[i]["teacher"] is not None))
    for ai in uniq_ai:
        ai_i = int(ai)
        PE_flat = pc["L_maps"][ai_i] @ E_train_m  # (ne*T, D*Q)
        PE = PE_flat.reshape(ne, T, D, Q).transpose(2, 0, 1, 3)  # (D, ne, T, Q)
        PE1[ai_i] = PE.mean(axis=2)
        PE2[ai_i] = (PE * PE).mean(axis=2)
        EPE[ai_i] = (E_ev * PE).mean(axis=2)
        for si in present_si:
            PS = pc["P_S_outer"][si, ai_i]  # (ne, T, Q)
            Se = pc["S_eval"][si]           # (ne, T, Q)
            PSPE[si, ai_i] = (PE * PS[None, :, :, :]).mean(axis=2)
            SPE[si, ai_i] = (PE * Se[None, :, :, :]).mean(axis=2)
            EPS[si, ai_i] = (E_ev * PS[None, :, :, :]).mean(axis=2)

    # Compute exact float64 metrics per (c, a) across all D draws simultaneously!
    out = np.zeros((nC, D, nA, len(EXT_METRICS)), dtype=np.float64)
    d_idx = np.arange(D)
    max_cl = 0.0
    for ci in range(nC):
        si = int(sig_idx[ci])
        c_s = cs[ci]
        c_e = ce[ci]
        c2s = c_s * c_s
        c2e = c_e * c_e
        cse = 2.0 * c_s * c_e
        cse1 = c_s * c_e
        S1_c = pc["S1"][si][None, :, :]    # (1, ne, Q)
        S2_c = pc["S2"][si][None, :, :]
        SE_c = SE[si]                      # (D, ne, Q)
        Y2 = c2s * S2_c + c2e * E2 + cse * SE_c
        Y1 = c_s * S1_c + c_e * E1
        Y1_sq = Y1 * Y1
        Y_temp2 = Y2 - Y1_sq
        V_c = V[ci][:, None, :]            # (D, 1, Q)
        yb_c = ybar[ci][:, None, :]        # (D, 1, Q)
        zero = np.mean(Y2 / V_c, axis=(1, 2))
        zero_mean = np.mean(Y1_sq / V_c, axis=(1, 2))
        zero_temp = np.mean(Y_temp2 / V_c, axis=(1, 2))
        tm = np.mean((Y2 - 2.0 * yb_c * Y1 + yb_c * yb_c) / V_c, axis=(1, 2))
        varY = np.maximum(Y_temp2, 0.0)

        for ai in range(nA):
            a_sel = alpha_idx[ci, :, ai]  # (D,)
            PS1_s = pc["PS1"][si, a_sel]          # (D, ne, Q)
            PS2_s = pc["PS2"][si, a_sel]
            SPS_s = pc["SPS"][si, a_sel]
            PE1_s = PE1[a_sel, d_idx]
            PE2_s = PE2[a_sel, d_idx]
            EPE_s = EPE[a_sel, d_idx]
            PSPE_s = PSPE[si, a_sel, d_idx]
            SPE_s = SPE[si, a_sel, d_idx]
            EPS_s = EPS[si, a_sel, d_idx]

            P2 = c2s * PS2_s + c2e * PE2_s + cse * PSPE_s
            P1 = c_s * PS1_s + c_e * PE1_s
            YP = c2s * SPS_s + c2e * EPE_s + cse1 * (SPE_s + EPS_s)

            mse_roi = Y2 + P2 - 2.0 * YP
            nmse = np.mean(mse_roi / V_c, axis=(1, 2))
            raw_mse = np.mean(mse_roi, axis=(1, 2))
            energy = np.mean(P2 / V_c, axis=(1, 2))
            align = -2.0 * np.mean(YP / V_c, axis=(1, 2))
            delta = energy + align

            P1_sq = P1 * P1
            Y1P1 = Y1 * P1
            P_temp2 = P2 - P1_sq
            YP_temp = YP - Y1P1

            mean_energy = np.mean(P1_sq / V_c, axis=(1, 2))
            temp_energy = np.mean(P_temp2 / V_c, axis=(1, 2))
            mean_align = -2.0 * np.mean(Y1P1 / V_c, axis=(1, 2))
            temp_align = -2.0 * np.mean(YP_temp / V_c, axis=(1, 2))

            mse_c_roi = Y2 + P_temp2 - 2.0 * YP_temp
            nmse_c = np.mean(mse_c_roi / V_c, axis=(1, 2))
            delta_c = temp_energy + temp_align
            nmse_yc_pc = zero_temp + temp_energy + temp_align

            varP = np.maximum(P_temp2, 0.0)
            denom = np.sqrt(varY * varP)
            r_roi = np.where((varP <= 1e-24) | (denom <= 1e-24), 0.0,
                             YP_temp / np.where(denom <= 1e-24, 1.0, denom))
            pearson = np.mean(r_roi, axis=(1, 2))
            r2_roi = np.where(varY <= 1e-24, 0.0, 1.0 - mse_roi / np.where(varY <= 1e-24, 1.0, varY))
            r2 = np.mean(r2_roi, axis=(1, 2))
            r2_c_roi = np.where(varY <= 1e-24, 0.0, 1.0 - mse_c_roi / np.where(varY <= 1e-24, 1.0, varY))
            r2_c = np.mean(r2_c_roi, axis=(1, 2))

            cl = max(
                float(np.max(np.abs(nmse - (zero + delta)))),
                float(np.max(np.abs(energy - (mean_energy + temp_energy)))),
                float(np.max(np.abs(align - (mean_align + temp_align)))),
                float(np.max(np.abs(nmse_c - (zero + delta_c)))),
                float(np.max(np.abs(nmse_yc_pc - (nmse_c - zero_mean)))),
            )
            if cl > max_cl:
                max_cl = cl

            vals = {
                "nmse": nmse, "raw_mse": raw_mse, "energy_nmse": energy, "alignment_nmse": align,
                "zero_nmse": zero, "trainmean_nmse": tm,
                "improvement_zero": zero - nmse, "improvement_trainmean": tm - nmse,
                "pearson_r": pearson, "r2_eval": r2, "delta_nmse": delta,
                "mean_energy": mean_energy, "temp_energy": temp_energy,
                "mean_align": mean_align, "temp_align": temp_align,
                "zero_mean": zero_mean, "zero_temp": zero_temp,
                "nmse_c": nmse_c, "improvement_zero_c": zero - nmse_c,
                "improvement_trainmean_c": tm - nmse_c,
                "r2_eval_c": r2_c, "delta_nmse_c": delta_c,
                "nmse_yc_pc": nmse_yc_pc,
            }
            for k, v in vals.items():
                out[ci, :, ai, EXT_IDX[k]] = v
    return out, max_cl


def _worker_alloc(args: tuple[str, int]) -> dict[str, Any]:
    rep, ai = args
    t0 = time.process_time()
    alloc = _BUNDLE["allocations"][ai]
    tpath = REPAIR_TASKS / f"task_{rep}_{ai:03d}.npz"
    with np.load(tpath, allow_pickle=True) as z:
        if str(z["rep"]) != rep or int(z["alloc_index"]) != ai or str(z["label"]) != alloc["label"]:
            raise RuntimeError(f"task provenance mismatch: {tpath}")
        ap_f32 = np.asarray(z["primary__alpha_norm"], dtype=np.float32)
        ar_f32 = np.asarray(z["reference__alpha_norm"], dtype=np.float32)
        ps_f64 = np.asarray(z["primary__sums"], dtype=np.float64)
        rs_f64 = np.asarray(z["reference__sums"], dtype=np.float64)

    pc = _precompute_outer_only(
        alloc, _BUNDLE["features"][rep], _BUNDLE["eval_indices"],
        _SIGNALS, _SIG_KEYS, _BUNDLE["universe_core"],
    )
    aidx_p = _map_alpha(ap_f32, pc)
    aidx_r = _map_alpha(ar_f32, pc)
    prim_met, cl_p = _eval_grid_vectorized(pc, _E_TEST, _PRIM_CONDS, aidx_p)
    ref_met, cl_r = _eval_grid_vectorized(pc, _E_REF, _PRIM_CONDS, aidx_r)

    p_sum_diff = float(np.max(np.abs(prim_met[:, :, :, :11].sum(axis=1) - ps_f64)))
    r_sum_diff = float(np.max(np.abs(ref_met[:, :, :, :11].sum(axis=1) - rs_f64)))
    max_sum_diff = max(p_sum_diff, r_sum_diff)
    if max_sum_diff > 1e-7:
        raise RuntimeError(f"float64 parity failure {rep}/{ai}: max_sum_diff={max_sum_diff}")

    return {
        "rep": rep, "alloc": ai, "label": str(alloc["label"]),
        "primary": prim_met, "reference": ref_met,
        "max_closure": max(cl_p, cl_r), "max_sum_diff": max_sum_diff,
        "cpu_s": float(time.process_time() - t0),
    }


def _save_grid_rep(out_dir: pathlib.Path, grid: str, rep: str, by_label: dict[str, np.ndarray],
                   counts: dict[str, int], max_cl: float, max_sum_diff: float) -> dict[str, Any]:
    npz_path = out_dir / f"per_draw_f64_{grid}_{rep}.npz"
    tmp_path = out_dir / f"per_draw_f64_{grid}_{rep}.tmp.npz"
    payload = {f"label_{lab}": by_label[lab] for lab in rc.ALLOC_LABELS}
    payload.update({
        "schema": np.asarray(SCHEMA),
        "conditions": np.asarray(rc.PRIMARY_COND_NAMES),
        "arms": np.asarray(rc.ARMS),
        "metrics": np.asarray(EXT_METRICS),
        "counts": np.asarray([counts[l] for l in rc.ALLOC_LABELS], dtype=np.int64),
        "max_closure": np.float64(max_cl),
        "max_sum_diff_vs_repaired_v2_f64": np.float64(max_sum_diff),
    })
    np.savez(tmp_path, **payload)
    os.replace(tmp_path, npz_path)
    sha = _sha256_file(npz_path)
    meta = {
        "schema": SCHEMA, "grid": grid, "rep": rep, "file": npz_path.name,
        "sha256": sha, "counts": counts, "max_closure": max_cl,
        "max_sum_diff_vs_repaired_v2_f64": max_sum_diff, "dtype": "float64",
        "bytes": int(npz_path.stat().st_size),
    }
    (out_dir / f"per_draw_f64_{grid}_{rep}.provenance.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return meta


def main() -> int:
    global _BUNDLE, _SIGNALS, _E_TEST, _E_REF, _PRIM_CONDS, _SIG_KEYS, _SIG_MAP
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--reps", nargs="+", default=["C1", "F1"])
    ap.add_argument("--max-allocs", type=int, default=360)
    ap.add_argument("--out-dir", type=str, default=str(PRIV_OUT))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo_reps = []
    for rep in args.reps:
        if not args.force and args.max_allocs == 360:
            ok_all = True
            for grid in ("primary", "reference"):
                npz_p = out_dir / f"per_draw_f64_{grid}_{rep}.npz"
                prov_p = out_dir / f"per_draw_f64_{grid}_{rep}.provenance.json"
                if not (npz_p.is_file() and prov_p.is_file()):
                    ok_all = False
                    break
                prov = json.loads(prov_p.read_text(encoding="utf-8"))
                if prov.get("schema") != SCHEMA or _sha256_file(npz_p) != prov.get("sha256"):
                    ok_all = False
                    break
            if ok_all:
                print(f"[f64-vec] {rep}: verified provenance cache hit, skipping", flush=True)
                continue
        todo_reps.append(rep)
    if not todo_reps:
        return 0

    t_load = time.time()
    _BUNDLE = gen.load_bundle(reps=tuple(rc.REPS))
    _SIGNALS = gen.build_teacher_signals(_BUNDLE["features"])
    _SIG_KEYS = [k for k in sorted(_SIGNALS.keys()) if k.endswith("|shared")]
    _SIG_MAP = {k: i for i, k in enumerate(_SIG_KEYS)}
    _PRIM_CONDS = [rc.COND_BY_NAME[n] for n in rc.PRIMARY_COND_NAMES]
    _E_TEST = gen.generate_residual_draws("correlated", rc.D_PRIMARY, "test")
    _E_REF = gen.generate_residual_draws("correlated", rc.D_REFERENCE, "reference")
    print(f"[f64-vec] preload={time.time()-t_load:.1f}s reps={todo_reps} max_allocs={args.max_allocs}", flush=True)

    ctx = mp.get_context("fork")
    receipts = []
    for rep in todo_reps:
        t_rep = time.time()
        nC = len(_PRIM_CONDS)
        nA = len(rc.ARMS)
        nM = len(EXT_METRICS)
        prim_by = {l: np.zeros((nC, rc.D_PRIMARY, nA, nM), dtype=np.float64) for l in rc.ALLOC_LABELS}
        ref_by = {l: np.zeros((nC, rc.D_REFERENCE, nA, nM), dtype=np.float64) for l in rc.ALLOC_LABELS}
        counts = {l: 0 for l in rc.ALLOC_LABELS}
        max_cl = 0.0
        max_sd = 0.0
        total_cpu = 0.0
        tasks = [(rep, ai) for ai in range(args.max_allocs)]
        done = 0
        with ctx.Pool(processes=int(args.workers)) as pool:
            for r in pool.imap_unordered(_worker_alloc, tasks, chunksize=1):
                lab = r["label"]
                prim_by[lab] += r["primary"]
                ref_by[lab] += r["reference"]
                counts[lab] += 1
                max_cl = max(max_cl, float(r["max_closure"]))
                max_sd = max(max_sd, float(r["max_sum_diff"]))
                total_cpu += float(r["cpu_s"])
                done += 1
                if done % 30 == 0 or done == len(tasks):
                    print(f"[f64-vec {rep}] {done}/{len(tasks)} wall={time.time()-t_rep:.1f}s "
                          f"cpu={total_cpu:.1f}s max_cl={max_cl:.2e} max_sum_diff={max_sd:.2e}", flush=True)
        for l in rc.ALLOC_LABELS:
            if counts[l] > 0:
                prim_by[l] /= float(counts[l])
                ref_by[l] /= float(counts[l])
        if args.max_allocs == 360:
            for l in rc.ALLOC_LABELS:
                if counts[l] != 120:
                    raise RuntimeError(f"expected 120 for {rep}/{l}, got {counts[l]}")
            receipts.append(_save_grid_rep(out_dir, "primary", rep, prim_by, counts, max_cl, max_sd))
            receipts.append(_save_grid_rep(out_dir, "reference", rep, ref_by, counts, max_cl, max_sd))
        else:
            print(f"[f64-vec smoke] {rep} counts={counts} max_cl={max_cl:.2e} max_sum_diff={max_sd:.2e} "
                  f"mean_cpu_per_alloc={total_cpu/max(done,1):.2f}s wall={time.time()-t_rep:.1f}s", flush=True)
    if receipts:
        (out_dir / "f64_suffstats_receipt.json").write_text(
            json.dumps({"schema": SCHEMA, "created_utc": rc.now_utc(), "files": receipts}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
