#!/usr/bin/env python3
"""ICME-R10 production readout and metric primitives adapted from verified P6-B1.

- Calls the frozen P6-B1 readout primitives (standardization, SVD Ridge,
  inner 3-fold alpha selection, Arm H historical-grid restriction, Arm C fixed
  effective-df bisection) without changing their mathematics.
- Uses R10-specific B360 supports (120 frames / participant) and R10 allocation
  segments from the frozen R9B manifest.
- Evaluation participant is the independent unit; no target information enters
  fitting, standardization, alpha selection or fixed-df mapping.
"""
from __future__ import annotations

import hashlib
import pathlib
import sys
from typing import Any, Sequence

import numpy as np

import r10_common as c

WT = c.WT
P6B1_DIR = WT / "pilot/transfer/p6/p6b1"
for _d in (str(WT / "pilot/transfer/p6/p6a1"), str(P6B1_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import p6b1_fitting as fit  # noqa: E402

METRIC_KEYS = (
    "common_reference_nmse", "raw_mse", "pearson_r", "r2_eval",
    "bias_signed", "bias_sq_nmse", "scale_nmse", "corr_nmse",
    "raw_bias_sq", "raw_scale", "raw_corr", "prediction_variance",
    "target_variance", "variance_ratio_pred_over_target", "calibration_slope",
    "calibration_intercept", "constant_prediction_roi_count",
)


def hash_u64(payload: str) -> int:
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big")


def load_targets(meta: dict[str, Any]) -> dict[str, np.ndarray]:
    out = {}
    for pid in sorted(meta["alias_by_pid"]):
        d = c.participant_alias_dir(meta, pid)
        arr = np.load(d / "difumo64_targets_resid_private.npy").astype(np.float64)
        sup = np.asarray(meta["supports"][pid], dtype=np.int64)
        t = arr[sup]
        if t.shape != (120, 64) or not np.isfinite(t).all():
            raise RuntimeError("target support array invalid")
        out[pid] = t
    return out


def load_features(features_root: pathlib.Path, meta: dict[str, Any], rep: str, *,
                  shift_frames: int = 0) -> dict[str, np.ndarray]:
    out = {}
    for pid in sorted(meta["alias_by_pid"]):
        alias = meta["alias_by_pid"][pid]
        p = features_root / "features" / alias / f"{rep}.npz"
        if not p.is_file():
            raise RuntimeError(f"feature cache missing for {rep}")
        with np.load(p) as z:
            arr = np.asarray(z["features"], dtype=np.float32)
        if arr.shape != (120, c.REP_DIMS[rep]) or not np.isfinite(arr).all():
            raise RuntimeError(f"feature array invalid for {rep}")
        if int(shift_frames) != 0:
            # Predeclared cyclic within-support shift: shifted[j] = original[(j-K) mod 120].
            arr = np.roll(arr, int(shift_frames), axis=0)
        out[pid] = arr
    return out


def common_reference_variance(targets_by_pid: dict[str, np.ndarray],
                              universe_pids: Sequence[str]) -> np.ndarray:
    joined = np.concatenate([np.asarray(targets_by_pid[p], dtype=np.float64) for p in universe_pids], axis=0)
    if joined.shape != (len(universe_pids) * 120, 64) or not np.isfinite(joined).all():
        raise RuntimeError("common reference target stack invalid")
    var = joined.var(axis=0, ddof=0)
    if not np.isfinite(var).all() or np.any(var <= 1e-12):
        raise RuntimeError("common reference variance invalid/near-zero")
    return var.astype(np.float64)


def inner_folds_for_universe(universe: int, allocated_pids: Sequence[str]) -> list[dict[str, Any]]:
    pids = sorted(str(p) for p in allocated_pids)
    n = len(pids)
    if n not in (3, 6, 9):
        raise RuntimeError("inner fold participant count must be 3, 6 or 9")
    payload = f"r10-inner3|20261222|{int(universe)}|" + "|".join(pids)
    rng = np.random.default_rng(hash_u64(payload))
    perm = [int(x) for x in rng.permutation(np.arange(n, dtype=np.int64))]
    chunk = n // 3
    folds = []
    for k in range(3):
        val = sorted(perm[k * chunk:(k + 1) * chunk])
        fit_slots = sorted(set(range(n)) - set(val))
        folds.append({"inner_fold": k, "fit_slots": fit_slots, "validation_slots": val})
    return folds


def build_allocation_plan(meta: dict[str, Any]) -> dict[str, Any]:
    b360 = meta["b360"]
    if int(b360["support_frames"]) != 120:
        raise RuntimeError("R10 requires B360 120-frame support")
    allocations = []
    for ud in b360["universes"]:
        u = int(ud["universe"])
        universe_pids = sorted(ud["point_to_participant"].values())
        omitted = ud["omitted_training_core"]
        if len(universe_pids) != 9 or omitted in universe_pids:
            raise RuntimeError("universe membership invalid")
        for draw in ud["draws"]:
            d = int(draw["draw"])
            for arm, N, L in [("N3", 3, 120), ("N6", 6, 60), ("N9", 9, 40)]:
                segs = draw["arms"][arm]["segments"]
                pids = sorted(segs)
                if len(pids) != N or set(pids) > set(universe_pids):
                    raise RuntimeError("allocation participant set invalid")
                if arm == "N9" and set(pids) != set(universe_pids):
                    raise RuntimeError("N9 must cover universe")
                if arm == "N6" and set(pids) != set(universe_pids) - set(draw["arms"]["N3"]["segments"]):
                    raise RuntimeError("N6 must complement N3")
                seg_meta = {}
                for pid in pids:
                    s = segs[pid]
                    off = int(s["offset_in_support"])
                    if int(s["length"]) != L or off < 0 or off + L > 120:
                        raise RuntimeError("allocation segment out of support")
                    sup = meta["supports"][pid]
                    if list(s["global_frame_indices"]) != sup[off:off + L]:
                        raise RuntimeError("allocation global frames differ from support slice")
                    seg_meta[pid] = {"offset_in_support": off, "length": L}
                allocations.append({
                    "allocation_id": f"R10-u{u}-d{d:02d}-B360-N{N}",
                    "universe": u, "draw": d, "n_participants": N,
                    "frames_per_participant": L, "budget": 360,
                    "pids": pids, "segments": seg_meta,
                })
    if len(allocations) != 10 * 12 * 3:
        raise RuntimeError("expected 360 B360 allocations across universes/draws/N")
    return {"allocations": allocations, "by_universe": {u: [a for a in allocations if a["universe"] == u] for u in range(10)}}


def _segments_from_plan(alloc: dict[str, Any], features: dict[str, np.ndarray],
                        targets: dict[str, np.ndarray]) -> tuple[dict[int, dict[str, Any]], dict[str, int]]:
    pids = sorted(alloc["pids"])
    slots = {i: pid for i, pid in enumerate(pids)}
    segments: dict[int, dict[str, Any]] = {}
    for i, pid in enumerate(pids):
        seg = alloc["segments"][pid]
        off, L = int(seg["offset_in_support"]), int(seg["length"])
        x = np.asarray(features[pid][off:off + L], dtype=np.float64)
        y = np.asarray(targets[pid][off:off + L], dtype=np.float64)
        if x.shape[0] != L or y.shape[0] != L or x.shape[1] != features[pid].shape[1] or y.shape[1] != 64:
            raise RuntimeError("segment shape invalid")
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise RuntimeError("segment nonfinite")
        segments[i] = {"alias": pid, "x": x, "y": y, "length": L,
                       "segment_start": off, "segment_end": off + L}
    if sum(s["length"] for s in segments.values()) != 360:
        raise RuntimeError("total allocated frames must be 360")
    return segments, slots


def predict_allocation(alloc: dict[str, Any], features: dict[str, np.ndarray],
                       targets: dict[str, np.ndarray], eval_pids: Sequence[str],
                       arms: Sequence[str] = ("A", "H", "C")) -> dict[str, Any]:
    pids = sorted(alloc["pids"])
    slots = {i: pid for i, pid in enumerate(pids)}
    segments, _ = _segments_from_plan(alloc, features, targets)
    folds = inner_folds_for_universe(alloc["universe"], pids)
    inner = fit.inner_selection(segments, folds, alpha_grid=c.ALPHA_GRID_EXTENDED,
                                pca_rank=None, budget=360, return_states=False)
    sel_a = float(inner["selected_alpha_normalized"])
    hres = fit.arm_h_selection_from_arm_a(inner)
    sel_h = float(hres["selected_alpha_normalized"])
    outer = fit.fit_outer(segments, alpha_normalized=sel_a)
    state = outer["state"]
    n_train = int(state["n_train"])
    arm_params: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    arm_meta: dict[str, dict[str, Any]] = {}
    if "A" in arms:
        arm_params["A"] = (state, outer["params"])
        arm_meta["A"] = {
            "selected_alpha_normalized": sel_a, "selected_alpha_A": sel_a,
            "selected_alpha_H": sel_h if "H" in arms else None,
            "alpha_actual": float(sel_a * n_train), "achieved_df": float(outer["achieved_df"]),
            "n_fit_rows": n_train, "rank": int(state["rank"]),
            "inner_fold_best_agrees_fraction": float(inner["inner_fold_best_agrees_fraction"]),
            "inner_fold_count": int(len(inner["inner_folds"])),
            "alpha_curve_extended": [float(inner["alpha_curve_by_string"][str(a)]) for a in c.ALPHA_GRID_EXTENDED],
        }
    if "H" in arms:
        params_h = fit.ridge_params(state, sel_h * n_train)
        arm_params["H"] = (state, params_h)
        arm_meta["H"] = {
            "selected_alpha_normalized": sel_h, "selected_alpha_A": sel_a,
            "selected_alpha_H": sel_h, "alpha_actual": float(sel_h * n_train),
            "achieved_df": float(fit.effective_df(state, sel_h * n_train)),
            "n_fit_rows": n_train, "rank": int(state["rank"]),
            "reuses_arm_a_inner_curves_restricted_historical11": True,
            "inner_fold_best_agrees_fraction": float(inner["inner_fold_best_agrees_fraction"]),
            "inner_fold_count": int(len(inner["inner_folds"])),
        }
    if "C" in arms:
        mapping = fit.fixed_df_mapping(state, c.FIXED_DF_RHO)
        params_c = fit.ridge_params(state, float(mapping["alpha_actual"]))
        arm_params["C"] = (state, params_c)
        arm_meta["C"] = {
            "selected_alpha_normalized": float(mapping["alpha_normalized"]),
            "selected_alpha_A": sel_a, "selected_alpha_H": sel_h,
            "alpha_actual": float(mapping["alpha_actual"]),
            "achieved_df": float(mapping["achieved_df"]),
            "target_df": float(mapping["target_df"]), "rho": float(c.FIXED_DF_RHO),
            "n_fit_rows": n_train, "rank": int(state["rank"]),
            "no_inner_selection": True,
            "inner_fold_count": int(len(inner["inner_folds"])),
        }
    preds: dict[str, np.ndarray] = {}
    for arm in arms:
        st, params = arm_params[arm]
        arrs = []
        for pid in eval_pids:
            p = fit.predict_params(st, params, np.asarray(features[pid], dtype=np.float64))
            if p.shape != (120, 64) or not np.isfinite(p).all():
                raise RuntimeError("evaluation prediction invalid")
            arrs.append(p.astype(np.float32))
        pred = np.stack(arrs, axis=0)
        if pred.shape != (len(eval_pids), 120, 64) or pred.dtype != np.float32 or not np.isfinite(pred).all():
            raise RuntimeError("evaluation prediction stack invalid")
        preds[arm] = pred
    return {"predictions": preds, "arm_meta": arm_meta, "segments": segments,
            "sorted_pids": pids, "eval_pids": list(eval_pids)}


def scan_metrics(pred: np.ndarray, target: np.ndarray, ref_var: np.ndarray) -> tuple[dict[str, float], float, float]:
    P = np.asarray(pred, dtype=np.float64)
    Y = np.asarray(target, dtype=np.float64)
    V = np.asarray(ref_var, dtype=np.float64)
    if P.shape != Y.shape or P.ndim != 2 or P.shape[0] != 120 or P.shape[1] != 64 or V.shape != (64,):
        raise RuntimeError("scan metric shape mismatch")
    if not (np.isfinite(P).all() and np.isfinite(Y).all() and np.isfinite(V).all()) or np.any(V <= 1e-12):
        raise RuntimeError("scan metric inputs invalid")
    mu_y = Y.mean(axis=0)
    mu_p = P.mean(axis=0)
    vy = Y.var(axis=0, ddof=0)
    vp = P.var(axis=0, ddof=0)
    if np.any(vy <= 1e-12):
        raise RuntimeError("near-constant target ROI fails closed")
    cov = np.mean((Y - mu_y) * (P - mu_p), axis=0)
    mse = np.mean((Y - P) ** 2, axis=0)
    bias = (mu_y - mu_p) ** 2
    sd_y = np.sqrt(vy)
    sd_p = np.sqrt(vp)
    scale = (sd_y - sd_p) ** 2
    corr = 2.0 * (sd_y * sd_p - cov)
    closure = float(np.max(np.abs(bias + scale + corr - mse)))
    rel_closure = float(np.max(np.abs(bias + scale + corr - mse) / np.maximum(mse, 1e-12)))
    constant = vp <= 1e-24
    r = np.where(constant, 0.0, cov / np.where(constant, 1.0, sd_y * sd_p))
    r2 = 1.0 - np.sum((Y - P) ** 2, axis=0) / np.sum((Y - mu_y) ** 2, axis=0)
    slope = cov / vy
    intercept = mu_p - slope * mu_y
    vals = {
        "common_reference_nmse": float(np.mean(mse / V)),
        "raw_mse": float(np.mean(mse)),
        "pearson_r": float(np.mean(r)),
        "r2_eval": float(np.mean(r2)),
        "bias_signed": float(np.mean(mu_p - mu_y)),
        "bias_sq_nmse": float(np.mean(bias / V)),
        "scale_nmse": float(np.mean(scale / V)),
        "corr_nmse": float(np.mean(corr / V)),
        "raw_bias_sq": float(np.mean(bias)),
        "raw_scale": float(np.mean(scale)),
        "raw_corr": float(np.mean(corr)),
        "prediction_variance": float(np.mean(vp)),
        "target_variance": float(np.mean(vy)),
        "variance_ratio_pred_over_target": float(np.mean(vp) / max(float(np.mean(vy)), 1e-12)),
        "calibration_slope": float(np.mean(slope)),
        "calibration_intercept": float(np.mean(intercept)),
        "constant_prediction_roi_count": int(np.sum(constant)),
    }
    return vals, closure, rel_closure
