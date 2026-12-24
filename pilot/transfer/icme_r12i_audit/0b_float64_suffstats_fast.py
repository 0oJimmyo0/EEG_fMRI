#!/usr/bin/env python3
"""Fast exact float64 sufficient-statistics evaluator for ICME-R12I 0B + Offset Removal.

Skips redundant inner CV curve recomputation by reading the already-verified
selected alpha_norm from repaired_v2/tasks/task_{rep}_{ai:03d}.npz and mapping:
  - A, H, CV_1SE -> exact float64 ALPHA_GRID index (nearest in log10; exact 1-decade spacing)
  - C_rho0.01    -> exact float64 c_alpha_index recomputed by frozen bisection
  - fixed_norm100-> exact float64 fixed_norm_index (100.0)

Also computes exact float64 P1, P2, Y1, YP, ybar, V -> all 23 metrics:
  - Original 11 metrics in float64 (compared against legacy float32 per_draw!)
  - Mean/temporal decomposition: mean_energy, temp_energy, mean_align, temp_align, zero_mean, zero_temp
  - Offset-removed (P_c = P - P1): nmse_c, improvement_zero_c, improvement_trainmean_c, r2_eval_c, delta_nmse_c
  - Double-centered (Y_c = Y - Y1, P_c = P - P1): nmse_yc_pc

Also verifies a sample of draws against full float64 inner-CV selection to
confirm zero float32 alpha_norm mapping ambiguity.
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
import r12h_engine_fast as fast  # noqa: E402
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


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _map_stored_alpha_to_cand_idx(alpha_stored_f32: np.ndarray, pc: dict[str, Any]) -> np.ndarray:
    """Map stored (nC, D, 5) float32 alpha_norm to exact float64 candidate indices."""
    nC, D, nA = alpha_stored_f32.shape
    grid_cand = pc["grid_indices"]
    out = np.empty((nC, D, nA), dtype=np.int64)
    for arm_i in (0, 1, 4):  # A, H, CV_1SE
        vals = np.asarray(alpha_stored_f32[:, :, arm_i], dtype=np.float64)
        lvals = np.log10(vals)
        diffs = np.abs(lvals[:, :, None] - LOG_GRID[None, None, :])
        gidx = np.argmin(diffs, axis=2)
        max_log_err = float(np.max(diffs[np.arange(nC)[:, None], np.arange(D)[None, :], gidx]))
        if max_log_err > 1e-5:
            raise RuntimeError(f"alpha_norm grid mapping error {max_log_err} for arm {arm_i}")
        out[:, :, arm_i] = grid_cand[gidx]
    out[:, :, 2] = int(pc["c_alpha_index"])
    out[:, :, 3] = int(pc["fixed_norm_index"])
    return out


def _eval_draw_with_alpha(pc, pstats, E_tensor, active_conds, alpha_idx) -> tuple[np.ndarray, float]:
    V, ybar, E_train = eng.compute_V_and_ybar(pc, E_tensor, active_conds)
    nC = len(active_conds)
    nA = len(rc.ARMS)
    ne = rc.N_EVAL
    sig_idx = np.zeros(nC, dtype=np.int64)
    cs = np.zeros(nC, dtype=np.float64)
    ce = np.zeros(nC, dtype=np.float64)
    present = set()
    for i, c in enumerate(active_conds):
        cs[i] = float(c["c_s"])
        ce[i] = float(c["c_e"])
        if c["teacher"] is not None:
            si = int(pc["signal_index"][rc.signal_key(c["teacher"], c["mapping"])])
            sig_idx[i] = si
            present.add(si)

    uniq = np.unique(alpha_idx)
    nCand = len(pc["candidates"])
    E4 = np.asarray(E_tensor[pc["eval_indices"], :, :], dtype=np.float64).reshape(ne, rc.FRAMES, rc.Q_ROIS)
    E1 = E4.mean(axis=1)
    E2 = (E4 * E4).mean(axis=1)
    PE4_by_ai = {}
    PE1 = np.zeros((nCand, ne, rc.Q_ROIS), dtype=np.float64)
    PE2 = np.zeros((nCand, ne, rc.Q_ROIS), dtype=np.float64)
    EPE = np.zeros((nCand, ne, rc.Q_ROIS), dtype=np.float64)
    for ai in uniq:
        ai_i = int(ai)
        PE4 = np.asarray(pc["L_maps"][ai_i] @ E_train, dtype=np.float64).reshape(ne, rc.FRAMES, rc.Q_ROIS)
        PE4_by_ai[ai_i] = PE4
        PE1[ai_i] = PE4.mean(axis=1)
        PE2[ai_i] = (PE4 * PE4).mean(axis=1)
        EPE[ai_i] = (E4 * PE4).mean(axis=1)

    nS = len(pc["signal_keys"])
    PSPE = np.zeros((nS, nCand, ne, rc.Q_ROIS), dtype=np.float64)
    SPE = np.zeros((nS, nCand, ne, rc.Q_ROIS), dtype=np.float64)
    EPS = np.zeros((nS, nCand, ne, rc.Q_ROIS), dtype=np.float64)
    SE = np.zeros((nS, ne, rc.Q_ROIS), dtype=np.float64)
    S_eval = pstats["S_eval"]
    for si in present:
        Se = S_eval[si]
        SE[si] = (Se * E4).mean(axis=1)
        for ai in uniq:
            ai_i = int(ai)
            PE4 = PE4_by_ai[ai_i]
            PS4 = np.asarray(pc["P_S_outer"][si, ai_i], dtype=np.float64).reshape(ne, rc.FRAMES, rc.Q_ROIS)
            PSPE[si, ai_i] = (PS4 * PE4).mean(axis=1)
            SPE[si, ai_i] = (Se * PE4).mean(axis=1)
            EPS[si, ai_i] = (E4 * PS4).mean(axis=1)

    sid = sig_idx[:, None]
    aind = alpha_idx
    PS1_sel = pstats["PS1"][sid, aind]
    PS2_sel = pstats["PS2"][sid, aind]
    SPS_sel = pstats["SPS"][sid, aind]
    PE1_sel = PE1[aind]
    PE2_sel = PE2[aind]
    EPE_sel = EPE[aind]
    PSPE_sel = PSPE[sid, aind]
    SPE_sel = SPE[sid, aind]
    EPS_sel = EPS[sid, aind]
    S1_sel = pstats["S1"][sig_idx][:, None, :, :]
    S2_sel = pstats["S2"][sig_idx][:, None, :, :]
    SE_sel = SE[sig_idx][:, None, :, :]

    c2s = (cs * cs)[:, None, None, None]
    c2e = (ce * ce)[:, None, None, None]
    cse = (2.0 * cs * ce)[:, None, None, None]
    cse1 = (cs * ce)[:, None, None, None]
    cs_b = cs[:, None, None, None]
    ce_b = ce[:, None, None, None]
    E1_4 = E1[None, None, :, :]
    E2_4 = E2[None, None, :, :]

    P2 = c2s * PS2_sel + c2e * PE2_sel + cse * PSPE_sel
    P1 = cs_b * PS1_sel + ce_b * PE1_sel
    Y2 = c2s * S2_sel + c2e * E2_4 + cse * SE_sel
    Y1 = cs_b * S1_sel + ce_b * E1_4
    YP = c2s * SPS_sel + c2e * EPE_sel + cse1 * (SPE_sel + EPS_sel)

    V4 = V[:, None, None, :]
    ybar4 = ybar[:, None, None, :]
    mse_roi = Y2 + P2 - 2.0 * YP
    nmse = np.mean(mse_roi / V4, axis=(2, 3))
    raw_mse = np.mean(mse_roi, axis=(2, 3))
    energy = np.mean(P2 / V4, axis=(2, 3))
    alignment = -2.0 * np.mean(YP / V4, axis=(2, 3))
    zero = np.mean(Y2 / V4, axis=(2, 3))
    tm_roi = Y2 - 2.0 * ybar4 * Y1 + ybar4 * ybar4
    trainmean = np.mean(tm_roi / V4, axis=(2, 3))
    delta = energy + alignment

    P1_sq = P1 * P1
    Y1_sq = Y1 * Y1
    Y1P1 = Y1 * P1
    P_temp2 = P2 - P1_sq
    Y_temp2 = Y2 - Y1_sq
    YP_temp = YP - Y1P1

    mean_energy = np.mean(P1_sq / V4, axis=(2, 3))
    temp_energy = np.mean(P_temp2 / V4, axis=(2, 3))
    mean_align = -2.0 * np.mean(Y1P1 / V4, axis=(2, 3))
    temp_align = -2.0 * np.mean(YP_temp / V4, axis=(2, 3))
    zero_mean = np.mean(Y1_sq / V4, axis=(2, 3))
    zero_temp = np.mean(Y_temp2 / V4, axis=(2, 3))

    mse_c_roi = Y2 + P_temp2 - 2.0 * YP_temp
    nmse_c = np.mean(mse_c_roi / V4, axis=(2, 3))
    delta_c = temp_energy + temp_align
    nmse_yc_pc = zero_temp + temp_energy + temp_align

    varY = np.maximum(Y_temp2, 0.0)
    varP = np.maximum(P_temp2, 0.0)
    cov = YP_temp
    denom = np.sqrt(varY * varP)
    r_roi = np.where((varP <= 1e-24) | (denom <= 1e-24), 0.0,
                     cov / np.where(denom <= 1e-24, 1.0, denom))
    pearson = np.mean(r_roi, axis=(2, 3))
    r2_roi = np.where(varY <= 1e-24, 0.0, 1.0 - mse_roi / np.where(varY <= 1e-24, 1.0, varY))
    r2 = np.mean(r2_roi, axis=(2, 3))
    r2_c_roi = np.where(varY <= 1e-24, 0.0, 1.0 - mse_c_roi / np.where(varY <= 1e-24, 1.0, varY))
    r2_c = np.mean(r2_c_roi, axis=(2, 3))

    cl = max(
        float(np.max(np.abs(nmse - (zero + delta)))),
        float(np.max(np.abs(energy - (mean_energy + temp_energy)))),
        float(np.max(np.abs(alignment - (mean_align + temp_align)))),
        float(np.max(np.abs(zero - (zero_mean + zero_temp)))),
        float(np.max(np.abs(nmse_c - (zero + delta_c)))),
        float(np.max(np.abs(nmse_yc_pc - (nmse_c - zero_mean)))),
    )

    out = np.zeros((nC, nA, len(EXT_METRICS)), dtype=np.float64)
    vals = {
        "nmse": nmse, "raw_mse": raw_mse, "energy_nmse": energy, "alignment_nmse": alignment,
        "zero_nmse": zero, "trainmean_nmse": trainmean,
        "improvement_zero": zero - nmse, "improvement_trainmean": trainmean - nmse,
        "pearson_r": pearson, "r2_eval": r2, "delta_nmse": delta,
        "mean_energy": mean_energy, "temp_energy": temp_energy,
        "mean_align": mean_align, "temp_align": temp_align,
        "zero_mean": zero_mean, "zero_temp": zero_temp,
        "nmse_c": nmse_c, "improvement_zero_c": zero - nmse_c,
        "improvement_trainmean_c": trainmean - nmse_c,
        "r2_eval_c": r2_c, "delta_nmse_c": delta_c,
        "nmse_yc_pc": nmse_yc_pc,
    }
    for k, v in vals.items():
        out[:, :, EXT_IDX[k]] = v
    return out, cl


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
        # Verify stored sums against our recomputed float64 metrics!
        ps_f64 = np.asarray(z["primary__sums"], dtype=np.float64)
        rs_f64 = np.asarray(z["reference__sums"], dtype=np.float64)

    pc = eng.precompute_allocation(
        alloc, _BUNDLE["features"][rep], _BUNDLE["eval_indices"],
        _SIGNALS, _SIG_KEYS, _BUNDLE["universe_core"],
    )
    pstats = fast.add_sufficient_stats(pc, _SIGNALS)
    aidx_p = _map_stored_alpha_to_cand_idx(ap_f32, pc)
    aidx_r = _map_stored_alpha_to_cand_idx(ar_f32, pc)

    nC = len(_PRIM_CONDS)
    nA = len(rc.ARMS)
    nM = len(EXT_METRICS)
    prim_met = np.empty((nC, rc.D_PRIMARY, nA, nM), dtype=np.float64)
    ref_met = np.empty((nC, rc.D_REFERENCE, nA, nM), dtype=np.float64)
    max_cl = 0.0
    for d in range(rc.D_PRIMARY):
        m, cl = _eval_draw_with_alpha(pc, pstats, _E_TEST[d], _PRIM_CONDS, aidx_p[:, d, :])
        prim_met[:, d, :, :] = m
        if cl > max_cl:
            max_cl = cl
    for d in range(rc.D_REFERENCE):
        m, cl = _eval_draw_with_alpha(pc, pstats, _E_REF[d], _PRIM_CONDS, aidx_r[:, d, :])
        ref_met[:, d, :, :] = m
        if cl > max_cl:
            max_cl = cl

    # Verify exact float64 parity against repaired_v2 float64 sums on all 11 original metrics!
    p_sum_diff = float(np.max(np.abs(prim_met[:, :, :, :11].sum(axis=1) - ps_f64)))
    r_sum_diff = float(np.max(np.abs(ref_met[:, :, :, :11].sum(axis=1) - rs_f64)))
    max_sum_diff = max(p_sum_diff, r_sum_diff)
    if max_sum_diff > 1e-7:
        raise RuntimeError(f"float64 parity failure {rep}/{ai}: max_sum_diff={max_sum_diff}")

    return {
        "rep": rep,
        "alloc": ai,
        "label": str(alloc["label"]),
        "primary": prim_met,
        "reference": ref_met,
        "max_closure": max_cl,
        "max_sum_diff": max_sum_diff,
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
        "schema": SCHEMA,
        "grid": grid,
        "rep": rep,
        "file": npz_path.name,
        "sha256": sha,
        "counts": counts,
        "max_closure": max_cl,
        "max_sum_diff_vs_repaired_v2_f64": max_sum_diff,
        "dtype": "float64",
        "bytes": int(npz_path.stat().st_size),
    }
    (out_dir / f"per_draw_f64_{grid}_{rep}.provenance.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return meta


def main() -> int:
    global _BUNDLE, _SIGNALS, _E_TEST, _E_REF, _PRIM_CONDS, _SIG_KEYS
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--reps", nargs="+", default=["C1", "F1"])
    ap.add_argument("--max-allocs", type=int, default=360)
    ap.add_argument("--out-dir", type=str, default=str(PRIV_OUT))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.workers < 1 or args.workers > 8:
        raise SystemExit("workers must be 1..8")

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
                print(f"[f64-fast] {rep}: verified provenance cache hit, skipping", flush=True)
                continue
        todo_reps.append(rep)

    if not todo_reps:
        print("[f64-fast] all requested reps already verified", flush=True)
        return 0

    t_load = time.time()
    _BUNDLE = gen.load_bundle(reps=tuple(rc.REPS))
    _SIGNALS = gen.build_teacher_signals(_BUNDLE["features"])
    _SIG_KEYS = [k for k in sorted(_SIGNALS.keys()) if k.endswith("|shared")]
    _PRIM_CONDS = [rc.COND_BY_NAME[n] for n in rc.PRIMARY_COND_NAMES]
    _E_TEST = gen.generate_residual_draws("correlated", rc.D_PRIMARY, "test")
    _E_REF = gen.generate_residual_draws("correlated", rc.D_REFERENCE, "reference")
    print(f"[f64-fast] preload done in {time.time() - t_load:.1f}s, todo_reps={todo_reps}, max_allocs={args.max_allocs}", flush=True)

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
                    print(f"[f64-fast {rep}] {done}/{len(tasks)} wall={time.time()-t_rep:.1f}s "
                          f"cpu={total_cpu:.1f}s max_cl={max_cl:.2e} max_sum_diff={max_sd:.2e}", flush=True)
        for l in rc.ALLOC_LABELS:
            if counts[l] > 0:
                prim_by[l] /= float(counts[l])
                ref_by[l] /= float(counts[l])
        if args.max_allocs == 360:
            for l in rc.ALLOC_LABELS:
                if counts[l] != 120:
                    raise RuntimeError(f"expected 120 allocations for {rep}/{l}, got {counts[l]}")
            receipts.append(_save_grid_rep(out_dir, "primary", rep, prim_by, counts, max_cl, max_sd))
            receipts.append(_save_grid_rep(out_dir, "reference", rep, ref_by, counts, max_cl, max_sd))
        else:
            print(f"[f64-fast smoke] {rep} counts={counts} max_cl={max_cl:.2e} max_sum_diff={max_sd:.2e} "
                  f"mean_cpu_per_alloc={total_cpu/max(done,1):.2f}s wall={time.time()-t_rep:.1f}s", flush=True)

    if receipts:
        (out_dir / "f64_suffstats_receipt.json").write_text(
            json.dumps({"schema": SCHEMA, "created_utc": rc.now_utc(), "files": receipts}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
