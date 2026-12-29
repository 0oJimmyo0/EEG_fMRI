#!/usr/bin/env python3
"""ICME-R11 production engine: frozen R10 cache loading, fixed-df/adaptive fits,
metric/error decomposition, and deterministic synthetic target generators."""
from __future__ import annotations

import math
import os
import pathlib
import sys
from typing import Any, Mapping, Sequence

import numpy as np

import r11_common as rc

WT = rc.WT
R10_DIR = WT / "pilot/transfer/icme_r10"
if str(R10_DIR) not in sys.path:
    sys.path.insert(0, str(R10_DIR))
os.environ.setdefault("ICME_R10_PRIVATE_ROOT", str(rc.R10_PRIV))
os.environ.setdefault("ICME_R9B_PRIVATE_ROOT", str(rc.R9B_PRIV))
import r10_common as c10  # noqa: E402
import r10_readout_lib as rl  # noqa: E402
import p6b1_fitting as fit  # noqa: E402

METRIC_NAMES = (
    "common_reference_nmse", "raw_mse", "pearson_r", "r2_eval", "bias_signed",
    "prediction_variance", "target_variance", "calibration_slope",
    "calibration_intercept", "energy_nmse", "alignment_nmse", "delta_nmse",
    "zero_nmse", "train_common_reference_nmse", "eval_minus_train_gap",
)
MI = {k: i for i, k in enumerate(METRIC_NAMES)}


def load_meta() -> dict[str, Any]:
    return c10.load_r9b_metadata()


def load_targets(meta: Mapping[str, Any]) -> dict[str, np.ndarray]:
    return rl.load_targets(meta)


def load_features(meta: Mapping[str, Any], rep: str, shift_frames: int = 0) -> dict[str, np.ndarray]:
    return rl.load_features(rc.R10_PRIV, meta, rep, shift_frames=shift_frames)


def build_plan(meta: Mapping[str, Any]) -> dict[str, Any]:
    return rl.build_allocation_plan(meta)


def common_ref(targets: Mapping[str, np.ndarray], pids: Sequence[str]) -> np.ndarray:
    return rl.common_reference_variance(targets, pids)


def eval_targets(targets: Mapping[str, np.ndarray], eval_pids: Sequence[str]) -> np.ndarray:
    return np.stack([targets[p] for p in eval_pids], axis=0).astype(np.float64)


def zero_nmse_for_targets(Y: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Y shape (n_eval,120,64); V shape(64,)."""
    return ((Y * Y).mean(axis=1) / V[None, :]).mean(axis=1)


def eval_metrics(P: np.ndarray, Y: np.ndarray, V: np.ndarray, zero_nmse: np.ndarray) -> tuple[np.ndarray, float]:
    """Return (n_eval,15) metric matrix and max closure residual (first 13 columns fill train later)."""
    P = np.asarray(P, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    if P.shape != Y.shape or P.shape[1:] != (120, 64) or V.shape != (64,):
        raise RuntimeError("eval metric shape invalid")
    Yc = Y - Y.mean(axis=1, keepdims=True)
    Pc = P - P.mean(axis=1, keepdims=True)
    my = Y.mean(axis=1); mp = P.mean(axis=1)
    vy = Y.var(axis=1); vp = P.var(axis=1)
    cov = (Yc * Pc).mean(axis=1)
    mse = ((Y - P) ** 2).mean(axis=1)
    bias = (my - mp) ** 2
    sy = np.sqrt(vy); sp = np.sqrt(vp)
    scale = (sy - sp) ** 2
    corr = 2.0 * (sy * sp - cov)
    const = vp <= 1e-24
    r = np.where(const, 0.0, cov / np.where(const, 1.0, sy * sp))
    sst = ((Y - my[:, None, :]) ** 2).sum(axis=1)
    r2 = 1.0 - ((Y - P) ** 2).sum(axis=1) / sst
    slope = cov / vy
    intercept = mp - slope * my
    energy = ((P * P).mean(axis=1) / V[None, :]).mean(axis=1)
    alignment = (-2.0 * (Y * P).mean(axis=1) / V[None, :]).mean(axis=1)
    delta = energy + alignment
    nmse = (mse / V[None, :]).mean(axis=1)
    closure = float(np.max(np.abs(nmse - (zero_nmse + delta))))
    rel_closure = float(np.max(np.abs(nmse - (zero_nmse + delta)) / np.maximum(np.abs(nmse) + np.abs(zero_nmse) + 1.0, 1.0)))
    out = np.zeros((len(P), len(METRIC_NAMES)), dtype=np.float64)
    out[:, MI["common_reference_nmse"]] = nmse
    out[:, MI["raw_mse"]] = mse.mean(axis=1)
    out[:, MI["pearson_r"]] = r.mean(axis=1)
    out[:, MI["r2_eval"]] = r2.mean(axis=1)
    out[:, MI["bias_signed"]] = (mp - my).mean(axis=1)
    out[:, MI["prediction_variance"]] = vp.mean(axis=1)
    out[:, MI["target_variance"]] = vy.mean(axis=1)
    out[:, MI["calibration_slope"]] = slope.mean(axis=1)
    out[:, MI["calibration_intercept"]] = intercept.mean(axis=1)
    out[:, MI["energy_nmse"]] = energy
    out[:, MI["alignment_nmse"]] = alignment
    out[:, MI["delta_nmse"]] = delta
    out[:, MI["zero_nmse"]] = zero_nmse
    return out, max(closure, rel_closure)


def train_nmse(Xtrain: np.ndarray, Ytrain: np.ndarray, state: Mapping[str, Any],
               params: Mapping[str, Any], V: np.ndarray) -> float:
    Ptrain = fit.predict_params(state, params, Xtrain.astype(np.float64))
    mse = ((Ytrain.astype(np.float64) - Ptrain) ** 2).mean(axis=0)
    return float(np.mean(mse / V))


def segments_from_alloc(alloc: Mapping[str, Any], features: Mapping[str, np.ndarray],
                        targets: Mapping[str, np.ndarray]) -> tuple[dict[int, dict[str, Any]], dict[int, str]]:
    pids = sorted(alloc["pids"])
    segs = {}
    for i, pid in enumerate(pids):
        off, L = alloc["segments"][pid]["offset_in_support"], alloc["segments"][pid]["length"]
        x = np.asarray(features[pid][off:off + L], dtype=np.float64)
        y = np.asarray(targets[pid][off:off + L], dtype=np.float64)
        if x.shape[0] != L or y.shape[0] != L or not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise RuntimeError("segment shape/finiteness invalid")
        segs[i] = {"x": x, "y": y, "length": int(L), "alias": pid}
    return segs, {i: p for i, p in enumerate(pids)}


def fit_adaptive_A(alloc: Mapping[str, Any], features: Mapping[str, np.ndarray],
                   targets: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Exact R10 P6-B1 Arm A (extended-grid inner selection + outer refit)."""
    segs, slots = segments_from_alloc(alloc, features, targets)
    pids = sorted(alloc["pids"])
    folds = rl.inner_folds_for_universe(alloc["universe"], pids)
    inner = fit.inner_selection(segs, folds, alpha_grid=c10.ALPHA_GRID_EXTENDED,
                                pca_rank=None, budget=360, return_states=False)
    sel = float(inner["selected_alpha_normalized"])
    outer = fit.fit_outer(segs, alpha_normalized=sel)
    Xall = np.concatenate([segs[i]["x"] for i in range(len(pids))], axis=0)
    Yall = np.concatenate([segs[i]["y"] for i in range(len(pids))], axis=0)
    state = outer["state"]; params = outer["params"]
    diag = {
        "selected_alpha_normalized": sel,
        "alpha_actual": float(outer["alpha_actual"]),
        "target_df": None,
        "achieved_df": float(outer["achieved_df"]),
        "achieved_df_fraction": float(outer["achieved_df"] / state["n_train"]),
        "n_fit_rows": int(state["n_train"]),
        "design_rank": int(state["rank"]),
        "n_features": int(state["n_features"]),
        "min_singular_positive": float(np.min(state["singular_values"][state["singular_values"] > 0])),
        "max_singular": float(np.max(state["singular_values"])),
        "cond_ratio": float(np.max(state["singular_values"]) / max(np.min(state["singular_values"][state["singular_values"] > 0]), 1e-300)),
        "inner_fold_best_agrees_fraction": float(inner["inner_fold_best_agrees_fraction"]),
    }
    return {"state": state, "params": params, "diag": diag, "Xtrain": Xall, "Ytrain": Yall,
            "segs": segs, "folds": folds}


def fixed_params_for_state(state: Mapping[str, Any], rho: float) -> tuple[dict[str, Any], dict[str, Any]]:
    mapping = fit.fixed_df_mapping(state, float(rho))
    params = fit.ridge_params(state, float(mapping["alpha_actual"]))
    diag = {
        "selected_alpha_normalized": float(mapping["alpha_normalized"]),
        "alpha_actual": float(mapping["alpha_actual"]),
        "target_df": float(mapping["target_df"]),
        "achieved_df": float(mapping["achieved_df"]),
        "achieved_df_fraction": float(mapping["achieved_df"] / state["n_train"]),
        "n_fit_rows": int(state["n_train"]),
        "design_rank": int(state["rank"]),
        "n_features": int(state["n_features"]),
        "min_singular_positive": float(np.min(state["singular_values"][state["singular_values"] > 0])),
        "max_singular": float(np.max(state["singular_values"])),
        "cond_ratio": float(np.max(state["singular_values"]) / max(np.min(state["singular_values"][state["singular_values"] > 0]), 1e-300)),
    }
    return params, diag


def predict_eval(state: Mapping[str, Any], params: Mapping[str, Any], features: Mapping[str, np.ndarray],
                 eval_pids: Sequence[str]) -> np.ndarray:
    out = [fit.predict_params(state, params, np.asarray(features[p], dtype=np.float64)).astype(np.float32) for p in eval_pids]
    arr = np.stack(out, axis=0)
    if arr.shape != (len(eval_pids), 120, 64) or not np.isfinite(arr).all():
        raise RuntimeError("eval prediction invalid")
    return arr


def fit_fixed_multi(alloc: Mapping[str, Any], features: Mapping[str, np.ndarray],
                    targets: Mapping[str, np.ndarray], rhos: Sequence[float]):
    segs, slots = segments_from_alloc(alloc, features, targets)
    pids = sorted(alloc["pids"])
    Xall = np.concatenate([segs[i]["x"] for i in range(len(pids))], axis=0)
    Yall = np.concatenate([segs[i]["y"] for i in range(len(pids))], axis=0)
    state = fit.prepare_design_state(Xall, Yall)
    out = {}
    for rho in rhos:
        params, diag = fixed_params_for_state(state, rho)
        out[float(rho)] = {"params": params, "diag": diag}
    return {"state": state, "Xtrain": Xall, "Ytrain": Yall, "by_rho": out}


def phase_surrogate(Y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Real Fourier phase randomization with one shared phase per frequency across ROIs."""
    Y = np.asarray(Y, dtype=np.float64)
    T = Y.shape[0]
    Z = np.fft.rfft(Y, axis=0)
    nf = Z.shape[0]
    theta = np.zeros(nf, dtype=np.float64)
    if nf > 2:
        theta[1:-1] = rng.uniform(0.0, 2.0 * math.pi, size=nf - 2)
    Z2 = Z * np.exp(1j * theta)[:, None]
    out = np.fft.irfft(Z2, n=T, axis=0).astype(np.float64)
    return out


def gen_null_targets(meta: Mapping[str, Any], real_targets: Mapping[str, np.ndarray], draw: int) -> dict[str, np.ndarray]:
    out = {}
    for pid in sorted(meta["alias_by_pid"]):
        seed = rc.hash_u64(f"r11-null|{rc.SYNTH_NULL_SEED}|{draw}|{pid}") % (2**32)
        rng = np.random.default_rng(seed)
        out[pid] = phase_surrogate(real_targets[pid], rng)
    return out


def gen_known_targets(meta: Mapping[str, Any], real_targets: Mapping[str, np.ndarray],
                      features: Mapping[str, np.ndarray], family: str, seed: int) -> dict[str, np.ndarray]:
    """Planted rank-4 linear signal from 4 predeclared columns + realistic phase-noise, RMS signal=2x noise."""
    pids = sorted(meta["alias_by_pid"])
    dim = int(next(iter(features.values())).shape[1])
    rng_map = np.random.default_rng(int(seed))
    cols = rng_map.choice(dim, size=4, replace=False)
    B = rng_map.normal(size=(4, 64))
    latents = {p: np.asarray(features[p], dtype=np.float64)[:, cols] for p in pids}
    all_lat = np.concatenate([latents[p] for p in pids], axis=0)
    mu = all_lat.mean(axis=0, keepdims=True)
    signals = {p: (latents[p] - mu) @ B for p in pids}
    noises = {}
    for p in pids:
        ns = rc.hash_u64(f"r11-known-noise|{family}|{seed}|{p}") % (2**32)
        noises[p] = phase_surrogate(real_targets[p], np.random.default_rng(ns))
    sig_rms = math.sqrt(float(np.mean(np.concatenate([signals[p].reshape(-1) for p in pids]) ** 2)))
    noi_rms = math.sqrt(float(np.mean(np.concatenate([noises[p].reshape(-1) for p in pids]) ** 2)))
    scale = 2.0 * noi_rms / max(sig_rms, 1e-12)
    return {p: (scale * signals[p] + noises[p]) for p in pids}
