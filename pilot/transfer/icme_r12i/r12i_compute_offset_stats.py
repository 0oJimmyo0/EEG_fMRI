#!/usr/bin/env python3
"""ICME-R12I exact 36-metric engine for Original P, P_offset, and P_c.

Computes exact per-draw label-mean metrics (N3, N6, N9) for C1/F1, 10 primary
conditions, all 5 readout arms, primary test draws (D=500) and independent
reference draws (D=200) across all 360 B360 allocations.

Approved intercept-preserving intervention:
  P_offset = P - P1 + ybar_train
where ybar_train is the allocation-specific fitted training-target mean per ROI.

Exact algebraic identities used (zero approximation, 120x faster):
  - Eval targets (Y1, varY, Y1^2) precomputed once globally.
  - Common-reference V precomputed once per universe (10 universes).
  - Temporal mean prediction P1 = L_mean @ Y_train (L_mean shape 13x360).
  - ybar_train = mean_rows(Y_train) per allocation and draw.
  - delta_P = P1 - ybar_train (projected feature offset).
  - mean_energy = ybar_train_sq + feat_offset_sq + ybar_feat_offset_cross.
  - mean_align  = mean_align_ybar + mean_align_feat_offset.
  - NMSE(P_offset) - NMSE(P_c) = ybar_train_sq + mean_align_ybar
                               = mean_roi[(ybar_train^2 - 2*ybar_train*Y1)/V].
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

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
R12H_DIR = WT / "pilot/transfer/icme_r12h"
R12H_PRIV = pathlib.Path(os.environ.get("ICME_R12H_PRIVATE_ROOT", str(WT.parent / "runs/icme-r12h-internal")))
REPAIR_TASKS = R12H_PRIV / "repaired_v2" / "tasks"
PRIV_OUT = WT.parent / "runs/icme-r12i-internal"

for d in (R12H_DIR, WT / "pilot/transfer/icme_r10"):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import r12h_common as rc  # noqa: E402
import r12h_engine as eng  # noqa: E402
import r12h_generator as gen  # noqa: E402

SCHEMA = "icme-r12i-f64-36metrics-v1"
EXT_METRICS = tuple(rc.METRICS) + (
    # Mean vs temporal decomposition (6)
    "mean_energy",
    "temp_energy",
    "mean_align",
    "temp_align",
    "zero_mean",
    "zero_temp",
    # Mean prediction energy & mean alignment sub-decomposition (5)
    "ybar_train_sq",
    "feat_offset_sq",
    "ybar_feat_offset_cross",
    "mean_align_ybar",
    "mean_align_feat_offset",
    # Prediction centering Pc = P - P1 (5)
    "nmse_pc",
    "improvement_zero_pc",
    "improvement_trainmean_pc",
    "r2_eval_pc",
    "delta_nmse_pc",
    # Double-centered diagnostic (1)
    "nmse_yc_pc",
    # Intercept-preserving feature-offset removal P_offset = P - P1 + ybar_train (8)
    "offset_minus_pc_shift",
    "nmse_offset",
    "energy_offset",
    "align_offset",
    "delta_nmse_offset",
    "improvement_zero_offset",
    "improvement_trainmean_offset",
    "r2_eval_offset",
)
EXT_IDX = {k: i for i, k in enumerate(EXT_METRICS)}
LOG_GRID = np.log10(np.asarray(rc.ALPHA_GRID, dtype=np.float64))

_BUNDLE = None
_SIGNALS = None
_PRIM_CONDS = None
_SIG_KEYS = None
_SIG_MAP = None
_PRE = {}


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _precompute_shared(E_draws: np.ndarray, name: str) -> dict[str, Any]:
    D = E_draws.shape[0]
    ne = rc.N_EVAL
    T = rc.FRAMES
    Q = rc.Q_ROIS
    nC = len(_PRIM_CONDS)
    eval_idx = _BUNDLE["eval_indices"]

    sig_idx = np.zeros(nC, dtype=np.int64)
    cs = np.zeros(nC, dtype=np.float64)
    ce = np.zeros(nC, dtype=np.float64)
    for i, c in enumerate(_PRIM_CONDS):
        cs[i] = float(c["c_s"])
        ce[i] = float(c["c_e"])
        if c["teacher"] is not None:
            sig_idx[i] = _SIG_MAP[rc.signal_key(c["teacher"], c["mapping"])]

    E_ev = E_draws[:, eval_idx, :, :]
    E1 = E_ev.mean(axis=2)
    E2 = (E_ev * E_ev).mean(axis=2)
    S_eval = np.stack([np.asarray(_SIGNALS[k], dtype=np.float64)[eval_idx, :, :] for k in _SIG_KEYS], axis=0)
    S1 = S_eval.mean(axis=2)
    S2 = (S_eval * S_eval).mean(axis=2)
    SE = np.einsum("sptq,dptq->sdpq", S_eval, E_ev, optimize=True) / float(T)

    Y1 = np.empty((nC, D, ne, Q), dtype=np.float64)
    varY = np.empty((nC, D, ne, Q), dtype=np.float64)
    Y1_sq = np.empty((nC, D, ne, Q), dtype=np.float64)
    for ci in range(nC):
        si = int(sig_idx[ci])
        c_s, c_e = cs[ci], ce[ci]
        y1 = c_s * S1[si][None, :, :] + c_e * E1
        y2 = (c_s * c_s) * S2[si][None, :, :] + (c_e * c_e) * E2 + (2.0 * c_s * c_e) * SE[si]
        y1s = y1 * y1
        Y1[ci] = y1
        Y1_sq[ci] = y1s
        varY[ci] = np.maximum(y2 - y1s, 0.0)

    V_by_u = np.empty((len(_BUNDLE["universe_core"]), nC, D, Q), dtype=np.float64)
    for u, core_idx in enumerate(_BUNDLE["universe_core"]):
        E_core = E_draws[:, core_idx, :, :].reshape(D, -1, Q)
        Ec_mean = E_core.mean(axis=1)
        Ec_var = E_core.var(axis=1, ddof=0)
        for si, k in enumerate(_SIG_KEYS):
            Sc = np.asarray(_SIGNALS[k], dtype=np.float64)[core_idx, :, :].reshape(-1, Q)
            Sc_mean = Sc.mean(axis=0)
            Sc_var = Sc.var(axis=0, ddof=0)
            cross = np.einsum("nq,dnq->dq", Sc, E_core, optimize=True) / float(E_core.shape[1]) - Sc_mean[None, :] * Ec_mean
            for ci in range(nC):
                if int(sig_idx[ci]) == si and _PRIM_CONDS[ci]["teacher"] is not None:
                    c_s, c_e = cs[ci], ce[ci]
                    V_by_u[u, ci] = (c_s * c_s) * Sc_var[None, :] + (c_e * c_e) * Ec_var + (2.0 * c_s * c_e) * cross
        for ci in range(nC):
            if _PRIM_CONDS[ci]["teacher"] is None:
                V_by_u[u, ci] = (ce[ci] * ce[ci]) * Ec_var

    zero_mean_by_u = np.empty((len(_BUNDLE["universe_core"]), nC, D), dtype=np.float64)
    for u in range(len(_BUNDLE["universe_core"])):
        for ci in range(nC):
            zero_mean_by_u[u, ci] = np.mean(Y1_sq[ci] / V_by_u[u, ci][:, None, :], axis=(1, 2))

    return {
        "name": name, "D": D, "sig_idx": sig_idx, "cs": cs, "ce": ce,
        "Y1": Y1, "varY": varY, "V_by_u": V_by_u, "zero_mean_by_u": zero_mean_by_u,
        "E_full": E_draws,
    }


def _worker_alloc(args: tuple[str, int]) -> dict[str, Any]:
    rep, ai = args
    t0 = time.process_time()
    alloc = _BUNDLE["allocations"][ai]
    u = int(alloc["universe"])
    tpath = REPAIR_TASKS / f"task_{rep}_{ai:03d}.npz"
    with np.load(tpath, allow_pickle=True) as z:
        if str(z["rep"]) != rep or int(z["alloc_index"]) != ai or str(z["label"]) != alloc["label"]:
            raise RuntimeError(f"task provenance mismatch: {tpath}")
        ap_f32 = np.asarray(z["primary__alpha_norm"], dtype=np.float32)
        ar_f32 = np.asarray(z["reference__alpha_norm"], dtype=np.float32)
        bp = np.asarray(z["primary__per_draw"], dtype=np.float64)
        br = np.asarray(z["reference__per_draw"], dtype=np.float64)
        ps_f64 = np.asarray(z["primary__sums"], dtype=np.float64)
        rs_f64 = np.asarray(z["reference__sums"], dtype=np.float64)

    max_sd = max(
        float(np.max(np.abs(bp.sum(axis=1) - ps_f64))),
        float(np.max(np.abs(br.sum(axis=1) - rs_f64))),
    )

    feats = _BUNDLE["features"][rep]
    nslots = len(alloc["slot_pid_idx"])
    X_train = np.concatenate([
        feats[int(alloc["slot_pid_idx"][s]),
              int(alloc["offsets"][s]):int(alloc["offsets"][s]) + int(alloc["lengths"][s]), :]
        for s in range(nslots)
    ], axis=0)
    outer = eng.design_svd(X_train)
    n = int(outer["n_train"])
    eval_X_mean = feats[_BUNDLE["eval_indices"], :, :].mean(axis=1)
    Q_eval_mean = eng.eval_Q(outer, eval_X_mean)
    s = np.asarray(outer["singular_values"], dtype=np.float64)
    U = np.asarray(outer["U"], dtype=np.float64)
    c_alpha_norm = float(eng.fixed_df_alpha(s, rc.FIXED_DF_RHO * n)["alpha_actual"] / n)
    grid = [float(a) for a in rc.ALPHA_GRID]
    candidates = sorted(set(grid) | {float(rc.FIXED_NORM_ALPHA), c_alpha_norm})
    cand_index = {float(a): i for i, a in enumerate(candidates)}
    grid_cand = np.asarray([cand_index[float(a)] for a in grid], dtype=np.int64)
    c_ai = int(cand_index[c_alpha_norm])
    f_ai = int(cand_index[float(rc.FIXED_NORM_ALPHA)])

    L_mean = np.empty((len(candidates), rc.N_EVAL, n), dtype=np.float64)
    pos = s > 0.0
    for ci, anorm in enumerate(candidates):
        f = np.zeros_like(s)
        f[pos] = s[pos] / (s[pos] ** 2 + float(anorm) * n)
        M = (Q_eval_mean * f[None, :]) @ U.T
        L_mean[ci] = M + ((1.0 - M.sum(axis=1)) / float(n))[:, None]

    tr_pid = alloc["train_pid_idx"]
    tr_fr = alloc["train_frame_idx"]
    nS = len(_SIG_KEYS)
    PS1 = np.empty((nS, len(candidates), rc.N_EVAL, rc.Q_ROIS), dtype=np.float64)
    S_train_mean = np.empty((nS, rc.Q_ROIS), dtype=np.float64)
    for si, k in enumerate(_SIG_KEYS):
        St = np.asarray(_SIGNALS[k], dtype=np.float64)[tr_pid, tr_fr, :]
        S_train_mean[si] = St.mean(axis=0)
        for ci in range(len(candidates)):
            PS1[si, ci] = L_mean[ci] @ St

    def _run_one(pre, alpha_f32, base_met):
        D = pre["D"]
        nC = len(_PRIM_CONDS)
        nA = len(rc.ARMS)
        aidx = np.empty((nC, D, nA), dtype=np.int64)
        for arm_i in (0, 1, 4):
            lvals = np.log10(np.asarray(alpha_f32[:, :, arm_i], dtype=np.float64))
            gidx = np.argmin(np.abs(lvals[:, :, None] - LOG_GRID[None, None, :]), axis=2)
            aidx[:, :, arm_i] = grid_cand[gidx]
        aidx[:, :, 2] = c_ai
        aidx[:, :, 3] = f_ai

        E_tr_full = pre["E_full"][:, tr_pid, tr_fr, :]  # (D, 360, 64)
        E_train_mean = E_tr_full.mean(axis=1)           # (D, 64)
        E_tr = E_tr_full.transpose(1, 0, 2).reshape(n, D * rc.Q_ROIS)
        PE1 = np.zeros((len(candidates), D, rc.N_EVAL, rc.Q_ROIS), dtype=np.float64)
        for ai_i in np.unique(aidx):
            ai_i = int(ai_i)
            PE1[ai_i] = (L_mean[ai_i] @ E_tr).reshape(rc.N_EVAL, D, rc.Q_ROIS).transpose(1, 0, 2)

        out = np.empty((nC, D, nA, len(EXT_METRICS)), dtype=np.float64)
        out[:, :, :, :11] = base_met
        d_idx = np.arange(D)
        max_cl = 0.0
        mi_nmse = rc.METRIC_IDX["nmse"]
        mi_e = rc.METRIC_IDX["energy_nmse"]
        mi_a = rc.METRIC_IDX["alignment_nmse"]
        mi_z = rc.METRIC_IDX["zero_nmse"]
        mi_iz = rc.METRIC_IDX["improvement_zero"]
        mi_it = rc.METRIC_IDX["improvement_trainmean"]
        mi_tm = rc.METRIC_IDX["trainmean_nmse"]
        mi_r2 = rc.METRIC_IDX["r2_eval"]
        mi_dl = rc.METRIC_IDX["delta_nmse"]

        for ci in range(nC):
            si = int(pre["sig_idx"][ci])
            c_s = pre["cs"][ci]
            c_e = pre["ce"][ci]
            Y1 = pre["Y1"][ci]                       # (D, 13, 64)
            varY = pre["varY"][ci]                   # (D, 13, 64)
            V_c = pre["V_by_u"][u, ci][:, None, :]   # (D, 1, 64)
            zmean = pre["zero_mean_by_u"][u, ci]     # (D,)
            ztemp = out[ci, :, :, mi_z] - zmean[:, None]
            varY_safe = np.where(varY <= 1e-24, 1.0, varY)
            varY_ok = varY > 1e-24

            # Allocation-specific fitted training-target mean per ROI: (D, 1, 64)
            yb = (c_s * S_train_mean[si][None, :] + c_e * E_train_mean)[:, None, :]
            yb_sq = np.mean((yb * yb) / V_c, axis=(1, 2))               # broadcast over eval_p
            ma_yb = -2.0 * np.mean((Y1 * yb) / V_c, axis=(1, 2))
            offset_shift = yb_sq + ma_yb

            for ai_arm in range(nA):
                a_sel = aidx[ci, :, ai_arm]
                P1 = c_s * PS1[si, a_sel] + c_e * PE1[a_sel, d_idx]  # (D, 13, 64)
                dP = P1 - yb                                          # projected feature offset
                P1_sq = P1 * P1
                Y1P1 = Y1 * P1

                me = np.mean(P1_sq / V_c, axis=(1, 2))
                ma = -2.0 * np.mean(Y1P1 / V_c, axis=(1, 2))
                te = out[ci, :, ai_arm, mi_e] - me
                ta = out[ci, :, ai_arm, mi_a] - ma

                # Exact mean energy & mean alignment sub-decomposition
                fo_sq = np.mean((dP * dP) / V_c, axis=(1, 2))
                yb_fo = 2.0 * np.mean((yb * dP) / V_c, axis=(1, 2))
                ma_fo = -2.0 * np.mean((Y1 * dP) / V_c, axis=(1, 2))

                # Prediction centering Pc = P - P1
                nmse_pc = out[ci, :, ai_arm, mi_nmse] - me - ma
                delta_pc = out[ci, :, ai_arm, mi_dl] - me - ma
                iz_pc = out[ci, :, ai_arm, mi_iz] + me + ma
                it_pc = out[ci, :, ai_arm, mi_it] + me + ma
                nmse_yc_pc = nmse_pc - zmean
                dr2_pc = np.where(varY_ok, (P1_sq - 2.0 * Y1P1) / varY_safe, 0.0)
                r2_pc = out[ci, :, ai_arm, mi_r2] + np.mean(dr2_pc, axis=(1, 2))

                # Intercept-preserving feature-offset removal P_offset = P - P1 + ybar_train
                energy_off = te + yb_sq
                align_off = ta + ma_yb
                delta_off = energy_off + align_off
                nmse_off = nmse_pc + offset_shift
                iz_off = out[ci, :, ai_arm, mi_z] - nmse_off
                it_off = out[ci, :, ai_arm, mi_tm] - nmse_off
                # r2_eval_offset = r2_eval + mean_roi[(yb^2 - P1^2 - 2*Y1*(yb - P1))/varY]
                # note: yb - P1 = -dP
                dr2_off = np.where(varY_ok, (P1_sq - yb * yb - 2.0 * Y1 * dP) / varY_safe, 0.0)
                r2_off = out[ci, :, ai_arm, mi_r2] + np.mean(dr2_off, axis=(1, 2))

                # Closure checks (float64 identities; base_met carries legacy f32 ~1e-7 noise)
                cl = max(
                    float(np.max(np.abs(me - (yb_sq + fo_sq + yb_fo)))),
                    float(np.max(np.abs(ma - (ma_yb + ma_fo)))),
                    float(np.max(np.abs(nmse_off - (out[ci, :, ai_arm, mi_z] + delta_off)))),
                    float(np.max(np.abs(nmse_off - (nmse_pc + offset_shift)))),
                    float(np.max(np.abs(nmse_pc - (out[ci, :, ai_arm, mi_z] + delta_pc)))),
                    float(np.max(np.abs(nmse_yc_pc - (ztemp[:, ai_arm] + te + ta)))),
                )
                if cl > max_cl:
                    max_cl = cl

                out[ci, :, ai_arm, EXT_IDX["mean_energy"]] = me
                out[ci, :, ai_arm, EXT_IDX["temp_energy"]] = te
                out[ci, :, ai_arm, EXT_IDX["mean_align"]] = ma
                out[ci, :, ai_arm, EXT_IDX["temp_align"]] = ta
                out[ci, :, ai_arm, EXT_IDX["zero_mean"]] = zmean
                out[ci, :, ai_arm, EXT_IDX["zero_temp"]] = ztemp[:, ai_arm]
                out[ci, :, ai_arm, EXT_IDX["ybar_train_sq"]] = yb_sq
                out[ci, :, ai_arm, EXT_IDX["feat_offset_sq"]] = fo_sq
                out[ci, :, ai_arm, EXT_IDX["ybar_feat_offset_cross"]] = yb_fo
                out[ci, :, ai_arm, EXT_IDX["mean_align_ybar"]] = ma_yb
                out[ci, :, ai_arm, EXT_IDX["mean_align_feat_offset"]] = ma_fo
                out[ci, :, ai_arm, EXT_IDX["nmse_pc"]] = nmse_pc
                out[ci, :, ai_arm, EXT_IDX["improvement_zero_pc"]] = iz_pc
                out[ci, :, ai_arm, EXT_IDX["improvement_trainmean_pc"]] = it_pc
                out[ci, :, ai_arm, EXT_IDX["r2_eval_pc"]] = r2_pc
                out[ci, :, ai_arm, EXT_IDX["delta_nmse_pc"]] = delta_pc
                out[ci, :, ai_arm, EXT_IDX["nmse_yc_pc"]] = nmse_yc_pc
                out[ci, :, ai_arm, EXT_IDX["offset_minus_pc_shift"]] = offset_shift
                out[ci, :, ai_arm, EXT_IDX["nmse_offset"]] = nmse_off
                out[ci, :, ai_arm, EXT_IDX["energy_offset"]] = energy_off
                out[ci, :, ai_arm, EXT_IDX["align_offset"]] = align_off
                out[ci, :, ai_arm, EXT_IDX["delta_nmse_offset"]] = delta_off
                out[ci, :, ai_arm, EXT_IDX["improvement_zero_offset"]] = iz_off
                out[ci, :, ai_arm, EXT_IDX["improvement_trainmean_offset"]] = it_off
                out[ci, :, ai_arm, EXT_IDX["r2_eval_offset"]] = r2_off
        return out, max_cl

    prim_met, cl_p = _run_one(_PRE["primary"], ap_f32, bp)
    ref_met, cl_r = _run_one(_PRE["reference"], ar_f32, br)

    return {
        "rep": rep, "alloc": ai, "label": str(alloc["label"]),
        "primary": prim_met, "reference": ref_met,
        "max_closure": max(cl_p, cl_r), "max_sum_diff": max_sd,
        "cpu_s": float(time.process_time() - t0),
    }


def _save_grid_rep(out_dir: pathlib.Path, grid: str, rep: str, by_label: dict[str, np.ndarray],
                   counts: dict[str, int], max_cl: float, max_sum_diff: float) -> dict[str, Any]:
    npz_path = out_dir / f"per_draw_36_{grid}_{rep}.npz"
    tmp_path = out_dir / f"per_draw_36_{grid}_{rep}.tmp.npz"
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
        "n_metrics": len(EXT_METRICS),
    }
    (out_dir / f"per_draw_36_{grid}_{rep}.provenance.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return meta


def main() -> int:
    global _BUNDLE, _SIGNALS, _PRIM_CONDS, _SIG_KEYS, _SIG_MAP, _PRE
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
                npz_p = out_dir / f"per_draw_36_{grid}_{rep}.npz"
                prov_p = out_dir / f"per_draw_36_{grid}_{rep}.provenance.json"
                if not (npz_p.is_file() and prov_p.is_file()):
                    ok_all = False
                    break
                prov = json.loads(prov_p.read_text(encoding="utf-8"))
                if prov.get("schema") != SCHEMA or _sha256_file(npz_p) != prov.get("sha256"):
                    ok_all = False
                    break
            if ok_all:
                print(f"[r12i-36] {rep}: verified provenance cache hit, skipping", flush=True)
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
    E_test = gen.generate_residual_draws("correlated", rc.D_PRIMARY, "test")
    E_ref = gen.generate_residual_draws("correlated", rc.D_REFERENCE, "reference")
    _PRE["primary"] = _precompute_shared(E_test, "primary")
    _PRE["reference"] = _precompute_shared(E_ref, "reference")
    print(f"[r12i-36] preload+shared={time.time()-t_load:.1f}s reps={todo_reps} max_allocs={args.max_allocs}", flush=True)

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
                if done % 60 == 0 or done == len(tasks):
                    print(f"[r12i-36 {rep}] {done}/{len(tasks)} wall={time.time()-t_rep:.1f}s "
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
            print(f"[r12i-36 smoke] {rep} max_cl={max_cl:.2e} mean_cpu={total_cpu/max(done,1):.2f}s wall={time.time()-t_rep:.1f}s", flush=True)

    if receipts:
        (out_dir / "r12i_36_receipt.json").write_text(
            json.dumps({"schema": SCHEMA, "created_utc": rc.now_utc(), "files": receipts}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
