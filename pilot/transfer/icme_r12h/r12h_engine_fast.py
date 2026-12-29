#!/usr/bin/env python3
"""ICME-R12H-R exact-equivalent algebraic metric evaluator (repair_v2 performance).

All readout selections and predictions are produced by the frozen R12H engine
primitives; only the aggregation of already-finite predictions/targets into the
same 11 metrics is re-expressed via per-frame sufficient statistics to avoid
recomputing condition x arm tensors elementwise. No definitions, seeds, grids,
thresholds or selections are changed. Must match frozen evaluate_draw_metrics.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

import r12h_common as rc
import r12h_engine as eng


def add_sufficient_stats(pc: Mapping[str, Any], signals: Mapping[str, np.ndarray]) -> dict[str, Any]:
    keys = pc["signal_keys"]
    nS = len(keys); nCand = len(pc["candidates"])
    ne = rc.N_EVAL
    S_eval = np.empty((nS, ne, rc.FRAMES, rc.Q_ROIS), dtype=np.float64)
    S1 = np.empty((nS, ne, rc.Q_ROIS), dtype=np.float64)
    S2 = np.empty((nS, ne, rc.Q_ROIS), dtype=np.float64)
    for si, k in enumerate(keys):
        Se = np.asarray(signals[k], dtype=np.float64)[pc["eval_indices"], :, :]
        S_eval[si] = Se
        S1[si] = Se.mean(axis=1)
        S2[si] = (Se * Se).mean(axis=1)
    PS1 = np.empty((nS, nCand, ne, rc.Q_ROIS), dtype=np.float64)
    PS2 = np.empty((nS, nCand, ne, rc.Q_ROIS), dtype=np.float64)
    SPS = np.empty((nS, nCand, ne, rc.Q_ROIS), dtype=np.float64)
    for si in range(nS):
        Se = S_eval[si]
        for ai in range(nCand):
            PS = np.asarray(pc["P_S_outer"][si, ai], dtype=np.float64).reshape(ne, rc.FRAMES, rc.Q_ROIS)
            PS1[si, ai] = PS.mean(axis=1)
            PS2[si, ai] = (PS * PS).mean(axis=1)
            SPS[si, ai] = (Se * PS).mean(axis=1)
    return {"S_eval": S_eval, "S1": S1, "S2": S2,
            "PS1": PS1, "PS2": PS2, "SPS": SPS}


def evaluate_draw_metrics_fast(pc: Mapping[str, Any], pstats: Mapping[str, Any],
                               E_tensor: np.ndarray,
                               active_conds: Sequence[Mapping[str, Any]],
                               signals: Mapping[str, np.ndarray],
                               fold_scores: np.ndarray | None = None) -> dict[str, Any]:
    if fold_scores is None:
        fold_scores = eng.compute_inner_curves(pc, E_tensor, active_conds)
    sel = eng.select_arms_from_curves(fold_scores)
    V, ybar, E_train = eng.compute_V_and_ybar(pc, E_tensor, active_conds)
    nC = len(active_conds); nA = len(rc.ARMS); ne = rc.N_EVAL
    sig_idx = np.zeros(nC, dtype=np.int64)
    cs = np.zeros(nC, dtype=np.float64); ce = np.zeros(nC, dtype=np.float64)
    present = set()
    for i, c in enumerate(active_conds):
        cs[i] = float(c["c_s"]); ce[i] = float(c["c_e"])
        if c["teacher"] is not None:
            si = int(pc["signal_index"][rc.signal_key(c["teacher"], c["mapping"])])
            sig_idx[i] = si
            present.add(si)
    grid_cand = pc["grid_indices"]
    alpha_idx = np.empty((nC, nA), dtype=np.int64)
    alpha_idx[:, 0] = grid_cand[sel["A_grid_idx"]]
    alpha_idx[:, 1] = grid_cand[sel["H_grid_idx"]]
    alpha_idx[:, 2] = pc["c_alpha_index"]
    alpha_idx[:, 3] = pc["fixed_norm_index"]
    alpha_idx[:, 4] = grid_cand[sel["CV1SE_grid_idx"]]
    uniq = np.unique(alpha_idx)
    nCand = len(pc["candidates"])
    # E evaluation sufficient statistics
    E4 = np.asarray(E_tensor[pc["eval_indices"], :, :], dtype=np.float64).reshape(ne, rc.FRAMES, rc.Q_ROIS)
    E1 = E4.mean(axis=1)
    E2 = (E4 * E4).mean(axis=1)
    # Per candidate: PE predictions and PE stats; dynamic cross stats indexed [signal, candidate]
    PE4_by_ai = {}
    PE1 = np.zeros((nCand, ne, rc.Q_ROIS), dtype=np.float64)
    PE2 = np.zeros((nCand, ne, rc.Q_ROIS), dtype=np.float64)
    EPE = np.zeros((nCand, ne, rc.Q_ROIS), dtype=np.float64)
    for ai in uniq:
        PE4 = np.asarray(pc["L_maps"][int(ai)] @ E_train, dtype=np.float64).reshape(ne, rc.FRAMES, rc.Q_ROIS)
        PE4_by_ai[int(ai)] = PE4
        PE1[int(ai)] = PE4.mean(axis=1)
        PE2[int(ai)] = (PE4 * PE4).mean(axis=1)
        EPE[int(ai)] = (E4 * PE4).mean(axis=1)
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
            ai = int(ai)
            PE4 = PE4_by_ai[ai]
            PS4 = np.asarray(pc["P_S_outer"][si, ai], dtype=np.float64).reshape(ne, rc.FRAMES, rc.Q_ROIS)
            PSPE[si, ai] = (PS4 * PE4).mean(axis=1)
            SPE[si, ai] = (Se * PE4).mean(axis=1)
            EPS[si, ai] = (E4 * PS4).mean(axis=1)
    # Gather condition x arm x participant x ROI sufficient statistics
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
    c4 = cs[:, None, None, None]
    c2s = (cs * cs)[:, None, None, None]
    c2e = (ce * ce)[:, None, None, None]
    cse = (2.0 * cs * ce)[:, None, None, None]
    cse1 = (cs * ce)[:, None, None, None]
    E1_4 = E1[None, None, :, :]
    E2_4 = E2[None, None, :, :]
    # Re-form: note c2s/c2e/cse have shape (C,1,1,1), selected stats have (C,A,P,R)
    c2s_b = c2s[:, 0, 0, 0][:, None, None, None]
    c2e_b = c2e[:, 0, 0, 0][:, None, None, None]
    cse_b = cse[:, 0, 0, 0][:, None, None, None]
    cse1_b = cse1[:, 0, 0, 0][:, None, None, None]
    c4_b = c4[:, 0, 0, 0][:, None, None, None]
    ce_b = ce[:, None, None, None]
    P2 = c2s_b * PS2_sel + c2e_b * PE2_sel + cse_b * PSPE_sel
    P1 = c4_b * PS1_sel + ce_b * PE1_sel
    Y2 = c2s_b * S2_sel + c2e_b * E2_4 + cse_b * SE_sel
    Y1 = c4_b * S1_sel + ce_b * E1_4
    YP = c2s_b * SPS_sel + c2e_b * EPE_sel + cse1_b * (SPE_sel + EPS_sel)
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
    p_closure = float(np.max(np.abs(nmse - (zero + delta))))
    varY = np.maximum(Y2 - Y1 * Y1, 0.0)
    varP = np.maximum(P2 - P1 * P1, 0.0)
    cov = YP - Y1 * P1
    denom = np.sqrt(varY * varP)
    r_roi = np.where((varP <= 1e-24) | (denom <= 1e-24), 0.0,
                     cov / np.where(denom <= 1e-24, 1.0, denom))
    pearson = np.mean(r_roi, axis=(2, 3))
    r2_roi = np.where(varY <= 1e-24, 0.0, 1.0 - mse_roi / np.where(varY <= 1e-24, 1.0, varY))
    r2 = np.mean(r2_roi, axis=(2, 3))
    metrics = np.zeros((nC, nA, len(rc.METRICS)), dtype=np.float64)
    metrics[:, :, rc.METRIC_IDX["nmse"]] = nmse
    metrics[:, :, rc.METRIC_IDX["raw_mse"]] = raw_mse
    metrics[:, :, rc.METRIC_IDX["energy_nmse"]] = energy
    metrics[:, :, rc.METRIC_IDX["alignment_nmse"]] = alignment
    metrics[:, :, rc.METRIC_IDX["zero_nmse"]] = zero
    metrics[:, :, rc.METRIC_IDX["trainmean_nmse"]] = trainmean
    metrics[:, :, rc.METRIC_IDX["improvement_zero"]] = zero - nmse
    metrics[:, :, rc.METRIC_IDX["improvement_trainmean"]] = trainmean - nmse
    metrics[:, :, rc.METRIC_IDX["pearson_r"]] = pearson
    metrics[:, :, rc.METRIC_IDX["r2_eval"]] = r2
    metrics[:, :, rc.METRIC_IDX["delta_nmse"]] = delta
    if not np.isfinite(metrics).all():
        raise RuntimeError("fast batch metrics non-finite")
    return {
        "metrics": metrics, "max_closure": p_closure,
        "alpha_idx": alpha_idx,
        "grid_idx_A": sel["A_grid_idx"], "grid_idx_H": sel["H_grid_idx"],
        "grid_idx_CV1SE": sel["CV1SE_grid_idx"], "se_best": sel["se_best"],
    }
