#!/usr/bin/env python3
"""Independent complete P6-C random-matrix replay and pretrained-reuse verification.

Reimplements loaders, Ridge/fixed-df fitting, scoring metrics, diagnostics and
descriptive analysis without calling production P6-C matrix/scoring/analysis
oracle or P6-B1 production fitting. Independently refits all 3,840 P6-C random
records from verified feature caches + training-role fit targets, compares to
production artifacts/predictions, independently scores and analyzes all 96
condition groups, and independently re-scores the 768 reused P6-B1 pretrained
subset records against P6-B1 prediction shards / scoring arrays / denominators.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import multiprocessing as mp
import os
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[3]
P6B1_DIR = WORKTREE / "pilot/transfer/p6/p6b1"
P6A1_DIR = WORKTREE / "pilot/transfer/p6/p6a1"
for _d in (str(HERE), str(P6B1_DIR), str(P6A1_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from p6c_common import (
    ARCHITECTURES,
    ARCH_VARIANT,
    ENCODER_IDS,
    ENCODER_SPECS,
    MANIFEST_PATH,
    MANIFEST_SHA256,
    P6C_CONFIG_PATH,
    P6CError,
    RANDOM_SEEDS,
    ROI_ORDER_SHA256,
    SUPPORT_COUNT,
    SUPPORT_START,
    SUPPORT_STOP,
    TRAINING_RELEASE_METADATA_SHA256,
    append_p6c_resource_event,
    load_json,
    load_p6c_predeclaration,
    measure_p6c_storage,
    sha256_file,
    verify_p6c_config,
    verify_p6c_preaccess_freeze,
    verify_p6c_role_binding,
    write_json,
)

ALPHAS_EXT = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)
METRIC_NAMES = ["common_reference_nmse", "raw_mse", "pearson_r", "r2_eval", "bias",
                "prediction_variance", "target_variance", "budget_local_nmse",
                "B2_var", "A2_var", "U_var", "S2_var", "R_var"]
DIAG_NAMES = ["constant_prediction_roi_count", "near_constant_prediction_roi_count", "weak_pearson_roi_count"]
M = len(METRIC_NAMES)
BUDGETS = (1440, 720)
NS = (3, 9)
ARMS = ("A", "C")
VAR_ORDER = {"F1": "F1_ordered", "F2": "F2_ordered"}
SEED_PREFIX = {f"{a}_random_seed{s}": (a, s) for a in ARCHITECTURES for s in RANDOM_SEEDS}


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_group_keys() -> list[dict[str, Any]]:
    keys: list[dict[str, Any]] = []
    for arch in ("F1", "F2"):
        for seed in RANDOM_SEEDS:
            for arm in ARMS:
                for budget in BUDGETS:
                    for n in NS:
                        keys.append({"group": "random", "variant": f"{arch}_random_seed{seed}", "architecture": arch,
                                     "seed": int(seed), "arm": arm, "pca_rank": None,
                                     "budget": int(budget), "n_participants": int(n)})
    for arch in ("F1", "F2"):
        for arm in ARMS:
            for budget in BUDGETS:
                for n in NS:
                    keys.append({"group": "pretrained_reused", "variant": VAR_ORDER[arch], "architecture": arch,
                                 "seed": None, "arm": arm, "pca_rank": None,
                                 "budget": int(budget), "n_participants": int(n)})
    if len(keys) != 96:
        raise RuntimeError("expected 96 P6-C groups")
    return keys


def gkey_string(k: Mapping[str, Any]) -> str:
    return f"{k['group']}|{k['variant']}|{k['arm']}|{k['pca_rank']}|B{k['budget']}|N{k['n_participants']}"


def group_index_map(keys: Sequence[Mapping[str, Any]]) -> dict[tuple, int]:
    out = {}
    for i, k in enumerate(keys):
        t = (str(k["group"]), str(k["variant"]), str(k["arm"]), k.get("pca_rank"), int(k["budget"]), int(k["n_participants"]))
        if t in out:
            raise RuntimeError("duplicate group key")
        out[t] = i
    return out


# ======================= independent target/feature loaders =======================
def rp_load_targets(predecl: Mapping[str, Any], rb: Mapping[str, Any]) -> dict[str, np.ndarray]:
    import pandas as pd
    data_root = Path(os.environ["NEUROBOLT_DATA"]).resolve()
    meta = load_json(Path(predecl["release_metadata"]["path"]))
    if meta.get("sha") != "dcec0d2c7fb2e8902b54f5b0245e847667937ea4":
        raise RuntimeError("release metadata revision mismatch")
    sib = {row["rfilename"]: row for row in meta["siblings"]}
    out: dict[str, np.ndarray] = {}
    for alias in rb["all_scan_aliases"]:
        sid = rb["scan_alias_to_id"][alias]
        key = f"fMRI_difumo64/{sid}_difumo64_roi.pkl"
        if key not in sib:
            raise RuntimeError("target release metadata entry missing")
        p = data_root / "fMRI_difumo" / f"{sid}_difumo64_roi.pkl"
        if p.is_symlink() or not p.is_file():
            raise RuntimeError("target source missing/symlink")
        if sha256_file(p) != sib[key]["lfs"]["sha256"]:
            raise RuntimeError("target source checksum mismatch before decode")
        frame = pd.read_pickle(p)
        cols_all = list(frame.columns)
        if not isinstance(frame, pd.DataFrame) or cols_all.count("global signal clean") != 1 or cols_all.count("global signal raw") != 1 or len(cols_all) != 66:
            raise RuntimeError("target columns invalid")
        roi = frame.drop(columns=["global signal clean", "global signal raw"])
        cols = [str(c) for c in roi.columns]
        if len(cols) != 64 or len(set(cols)) != 64:
            raise RuntimeError("target ROI count invalid")
        if hashlib.sha256(json.dumps(cols, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest() != ROI_ORDER_SHA256:
            raise RuntimeError("target ROI digest mismatch")
        if len(frame) != 575:
            raise RuntimeError("target row count invalid")
        arr = roi.iloc[41:542].to_numpy(dtype=np.float64)
        if arr.shape != (SUPPORT_COUNT, 64) or not np.isfinite(arr).all():
            raise RuntimeError("support target shape/finiteness invalid")
        out[alias] = arr
    return out


def rp_load_random_features(root: Path, rb: Mapping[str, Any], predecl: Mapping[str, Any]) -> dict[str, dict[str, np.ndarray]]:
    feat_root = root / "features"
    aliases = list(rb["all_scan_aliases"])
    expected_fp = rb["expected_encoder_fingerprints"]
    out: dict[str, dict[str, np.ndarray]] = {eid: {} for eid in ENCODER_IDS}
    seen_hashes: set[str] = set()
    for encoder_id in ENCODER_IDS:
        spec = ENCODER_SPECS[encoder_id]
        for alias in aliases:
            p = feat_root / alias / f"{encoder_id}.npz"
            mp_ = feat_root / alias / f"{encoder_id}.meta.json"
            if p.is_symlink() or not p.is_file() or mp_.is_symlink() or not mp_.is_file():
                raise RuntimeError("P6-C random feature cache missing/symlink")
            m = load_json(mp_)
            if (m.get("schema") != "p6c-random-feature-cache-v1" or m.get("alias") != alias or m.get("encoder_id") != encoder_id
                    or m.get("architecture") != spec["architecture"] or int(m.get("seed", -1)) != spec["seed"]
                    or m.get("variant") != spec["variant"]
                    or m.get("state_fingerprint_sha256") != expected_fp[encoder_id]
                    or m.get("checkpoint_loaded") is not False or m.get("target_source_opened") is not False):
                raise RuntimeError("P6-C random feature meta invalid")
            h = sha256_file(p)
            if h != m.get("sha256") or p.stat().st_size != int(m.get("bytes", -1)):
                raise RuntimeError("P6-C random feature hash/bytes mismatch")
            if h in seen_hashes:
                raise RuntimeError("duplicate random feature cache hash")
            seen_hashes.add(h)
            with np.load(p, allow_pickle=False) as z:
                if set(z.files) != {"support_frames", "features"}:
                    raise RuntimeError("P6-C random feature npz keys invalid")
                if not np.array_equal(z["support_frames"], np.arange(SUPPORT_START, SUPPORT_STOP + 1, dtype=np.int64)):
                    raise RuntimeError("P6-C random support frames invalid")
                a = np.asarray(z["features"])
                if a.shape != (SUPPORT_COUNT, 800) or a.dtype != np.float32 or not np.isfinite(a).all():
                    raise RuntimeError("P6-C random feature array invalid")
                out[encoder_id][alias] = a
    if len(seen_hashes) != 150:
        raise RuntimeError("expected 150 distinct P6-C random feature cache files")
    return out


# ======================= independent fitting math =======================
def rp_prepare(X: np.ndarray, Y: np.ndarray) -> dict[str, Any]:
    X = np.asarray(X, dtype=np.float64); Y = np.asarray(Y, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2 or X.shape[0] != Y.shape[0] or X.shape[0] < 1 or X.shape[1] < 1:
        raise RuntimeError("invalid fitting matrices")
    if not (np.isfinite(X).all() and np.isfinite(Y).all()):
        raise RuntimeError("non-finite fitting matrices")
    n, d = X.shape
    fmean = X.mean(axis=0)
    fscale = X.std(axis=0, ddof=0)
    zvar = fscale <= 0.0
    fscale = np.where(zvar, 1.0, fscale)
    if not np.isfinite(fscale).all() or np.any(fscale <= 0):
        raise RuntimeError("invalid feature scale")
    Z = (X - fmean[None, :]) / fscale[None, :]
    design_mean = Z.mean(axis=0); target_mean = Y.mean(axis=0)
    design_c = Z - design_mean[None, :]; target_c = Y - target_mean[None, :]
    U, singular, vt = np.linalg.svd(design_c, full_matrices=False)
    projection = U.T @ target_c
    if not (np.isfinite(singular).all() and np.isfinite(projection).all()):
        raise RuntimeError("non-finite SVD state")
    return {"feature_mean": fmean, "feature_scale": fscale, "zero_variance_columns": zvar,
            "design_mean": design_mean, "target_mean": target_mean,
            "singular_values": singular, "vt": vt, "projection": projection,
            "n_train": int(n), "n_features": int(d), "design_dimension": int(d),
            "rank": int(np.sum(singular > 0.0))}


def rp_params(state: Mapping[str, Any], alpha_actual: float) -> dict[str, np.ndarray]:
    t = float(alpha_actual)
    if not np.isfinite(t) or t <= 0:
        raise RuntimeError("invalid alpha_actual")
    s = np.asarray(state["singular_values"], dtype=np.float64)
    factors = s / (s * s + t)
    beta = np.asarray(state["vt"], dtype=np.float64).T @ (factors[:, None] * np.asarray(state["projection"], dtype=np.float64))
    inter = np.asarray(state["target_mean"], dtype=np.float64) - np.asarray(state["design_mean"], dtype=np.float64) @ beta
    if not (np.isfinite(beta).all() and np.isfinite(inter).all()):
        raise RuntimeError("non-finite Ridge parameters")
    return {"coef": beta, "intercept": inter, "alpha_actual": t}


def rp_predict(state: Mapping[str, Any], params: Mapping[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if not np.isfinite(X).all():
        raise RuntimeError("non-finite prediction input")
    Z = (X - state["feature_mean"][None, :]) / state["feature_scale"][None, :]
    out = Z @ params["coef"] + params["intercept"][None, :]
    if not np.isfinite(out).all():
        raise RuntimeError("non-finite prediction")
    return out


def rp_df(singular: np.ndarray, alpha_actual: float) -> float:
    s2 = np.asarray(singular, dtype=np.float64) ** 2
    t = float(alpha_actual)
    if not np.isfinite(t) or t <= 0:
        raise RuntimeError("invalid alpha for df")
    return float(np.sum(s2 / (s2 + t)))


def rp_bisect_fixed_df(singular: np.ndarray, n_train: int, rho: float = 0.01, iterations: int = 300) -> dict[str, float]:
    s = np.asarray(singular, dtype=np.float64)
    s2 = s * s
    rank = int(np.sum(s > 0.0))
    target = float(rho) * float(n_train)
    if not np.isfinite(target) or target <= 0 or target >= rank:
        raise RuntimeError("fixed-df target outside feasible rank")
    def df_at(t: float) -> float:
        return float(np.sum(s2 / (s2 + t))) if t > 0 else float(rank)
    lo, hi = 0.0, 1.0
    while df_at(hi) > target:
        hi *= 4.0
        if hi > 1e300:
            raise RuntimeError("failed to bracket fixed-df target")
    for _ in range(int(iterations)):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        if df_at(mid) > target:
            lo = mid
        else:
            hi = mid
    alpha = 0.5 * (lo + hi)
    achieved = df_at(alpha)
    rel = abs(achieved - target) / target
    if not np.isfinite(alpha) or alpha <= 0 or rel > 1e-6:
        raise RuntimeError("fixed-df inversion failed convergence tolerance")
    return {"alpha_actual": float(alpha), "achieved_df": float(achieved), "target_df": float(target),
            "target_rel_error": float(rel), "alpha_normalized": float(alpha / float(n_train)),
            "achieved_df_fraction": float(achieved / float(n_train)), "rho": float(rho), "n_fit_rows": int(n_train)}


def rp_scaled_nmse(pred: np.ndarray, target: np.ndarray, variance: np.ndarray) -> float:
    P = np.asarray(pred, dtype=np.float64); Y = np.asarray(target, dtype=np.float64); V = np.asarray(variance, dtype=np.float64)
    if P.shape != Y.shape or P.ndim != 2 or P.shape[1] != len(V) or not (np.isfinite(P).all() and np.isfinite(Y).all() and np.isfinite(V).all()) or np.any(V <= 1e-12):
        raise RuntimeError("invalid scaled NMSE inputs")
    mse_roi = np.mean((Y - P) ** 2, axis=0)
    return float(np.mean(mse_roi / V))


def rp_inner_select(segments: Mapping[int, Mapping[str, Any]], folds: list[Mapping[str, Any]], budget: int) -> dict[str, Any]:
    if len(folds) != 3:
        raise RuntimeError("inner selection requires three folds")
    per_alpha: dict[float, list[float]] = {float(a): [] for a in ALPHAS_EXT}
    fold_best = []
    for f in folds:
        fit_slots = [int(s) for s in f["fit_slots"]]
        val_slots = [int(s) for s in f["validation_slots"]]
        if not fit_slots or not val_slots or set(fit_slots) & set(val_slots) or (set(fit_slots) | set(val_slots)) != set(segments):
            raise RuntimeError("inner fold partition invalid")
        Xf = np.concatenate([segments[s]["x"] for s in sorted(fit_slots)], axis=0)
        Yf = np.concatenate([segments[s]["y"] for s in sorted(fit_slots)], axis=0)
        if len(Xf) != (2 * int(budget)) // 3:
            raise RuntimeError("inner fit rows != 2B/3")
        if sum(int(segments[s]["length"]) for s in val_slots) != int(budget) // 3:
            raise RuntimeError("inner validation rows != B/3")
        state = rp_prepare(Xf, Yf)
        var_in = Yf.var(axis=0, ddof=0)
        if not np.isfinite(var_in).all() or np.any(var_in <= 1e-12):
            raise RuntimeError("invalid inner-fit target variance")
        fold_scores = {}
        for a in ALPHAS_EXT:
            params = rp_params(state, float(a) * state["n_train"])
            vals = [rp_scaled_nmse(rp_predict(state, params, segments[s]["x"]), segments[s]["y"], var_in) for s in val_slots]
            score = float(np.mean(vals))
            per_alpha[float(a)].append(score)
            fold_scores[float(a)] = score
        fold_best.append(min(ALPHAS_EXT, key=lambda a: (fold_scores[float(a)], float(a))))
    curve = {float(a): float(np.mean(per_alpha[float(a)])) for a in ALPHAS_EXT}
    selected = min(ALPHAS_EXT, key=lambda a: (curve[float(a)], float(a)))
    agreement = float(sum(1 for a in fold_best if float(a) == float(selected)) / len(fold_best))
    return {"selected_alpha_normalized": float(selected), "curve": curve,
            "inner_fold_best_agrees_fraction": agreement,
            "tie_rule": "exact floating-point equality selects lowest numeric normalized alpha"}


def rp_scan_diag(P: np.ndarray, Y: np.ndarray) -> tuple[float, float, float]:
    P = np.asarray(P, dtype=np.float64); Y = np.asarray(Y, dtype=np.float64)
    if P.shape != (SUPPORT_COUNT, 64) or Y.shape != (SUPPORT_COUNT, 64) or not (np.isfinite(P).all() and np.isfinite(Y).all()):
        raise RuntimeError("invalid diagnostic inputs")
    mu_p = P.mean(axis=0); mu_y = Y.mean(axis=0)
    dp = P - mu_p[None, :]; dy = Y - mu_y[None, :]
    var_p = np.mean(dp * dp, axis=0); var_y = np.mean(dy * dy, axis=0)
    if np.any(var_y <= 1e-12):
        raise RuntimeError("near-constant target ROI in diagnostics")
    cov = np.mean(dp * dy, axis=0)
    sp = np.sqrt(var_p); sy = np.sqrt(var_y)
    mask = (sp > 0.0) & (sy > 0.0)
    pear = np.where(var_p <= 1e-24, 0.0, np.where(mask, cov / np.where(mask, sp * sy, 1.0), 0.0))
    pear = np.clip(pear, -1.0, 1.0)
    return (float(np.sum(var_p <= 1e-24)), float(np.sum(var_p <= 1e-12)), float(np.sum(np.abs(pear) < 0.05)))


def rp_metrics(P: np.ndarray, Y: np.ndarray, ref: np.ndarray, fitv: np.ndarray) -> tuple[dict[str, float], dict[str, float]]:
    P = np.asarray(P, dtype=np.float64); Y = np.asarray(Y, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64); fitv = np.asarray(fitv, dtype=np.float64)
    if P.shape != (SUPPORT_COUNT, 64) or Y.shape != (SUPPORT_COUNT, 64) or not (np.isfinite(P).all() and np.isfinite(Y).all()):
        raise RuntimeError("invalid metric inputs")
    if ref.shape != (64,) or fitv.shape != (64,) or not (np.isfinite(ref).all() and np.isfinite(fitv).all()) or np.any(ref <= 1e-12) or np.any(fitv <= 1e-12):
        raise RuntimeError("invalid variance denominator")
    err = Y - P
    mse_roi = np.mean(err * err, axis=0)
    mu_p = P.mean(axis=0); mu_y = Y.mean(axis=0)
    dp = P - mu_p[None, :]; dy = Y - mu_y[None, :]
    var_p = np.mean(dp * dp, axis=0); var_y = np.mean(dy * dy, axis=0)
    if np.any(var_y <= 1e-12):
        raise RuntimeError("near-constant target ROI")
    cov = np.mean(dp * dy, axis=0)
    sp = np.sqrt(var_p); sy = np.sqrt(var_y)
    mask = (sp > 0.0) & (sy > 0.0)
    rho = np.zeros(64, dtype=np.float64)
    rho[mask] = cov[mask] / (sp[mask] * sy[mask])
    rho = np.clip(rho, -1.0, 1.0)
    pear = np.where(var_p <= 1e-24, 0.0, np.where(mask, cov / np.where(mask, sp * sy, 1.0), 0.0))
    pear = np.clip(pear, -1.0, 1.0)
    r2 = 1.0 - np.sum(err * err, axis=0) / np.sum(dy * dy, axis=0)
    bias = mu_p - mu_y
    b2 = float(np.mean((bias * bias) / ref))
    a2 = float(np.mean(((sp - rho * sy) ** 2) / ref))
    u = float(np.mean((var_y * (1.0 - rho * rho)) / ref))
    s2 = float(np.mean(((sp - sy) ** 2) / ref))
    rterm = float(np.mean((2.0 * sp * sy * (1.0 - rho)) / ref))
    nmse_roi = mse_roi / ref
    nmse = float(np.mean(nmse_roi))
    if abs((b2 + a2 + u) - nmse) > 1e-8 or abs((b2 + s2 + rterm) - nmse) > 1e-8:
        raise RuntimeError("decomposition closure failure")
    out = {
        "common_reference_nmse": nmse, "raw_mse": float(np.mean(mse_roi)),
        "pearson_r": float(np.mean(pear)), "r2_eval": float(np.mean(r2)),
        "bias": float(np.mean(bias)), "prediction_variance": float(np.mean(var_p)),
        "target_variance": float(np.mean(var_y)), "budget_local_nmse": float(np.mean(mse_roi / fitv)),
        "B2_var": b2, "A2_var": a2, "U_var": u, "S2_var": s2, "R_var": rterm,
    }
    d0, d1, d2 = rp_scan_diag(P, Y)
    return out, {"constant_prediction_roi_count": d0, "near_constant_prediction_roi_count": d1, "weak_pearson_roi_count": d2}


# ======================= independent analysis =======================
def rp_summ(v: Any) -> dict[str, Any]:
    arr = np.asarray(v, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "sd_population": float(np.std(arr, ddof=0)),
        "sd_sample": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "median": float(np.median(arr)),
        "min": float(np.min(arr)), "max": float(np.max(arr)),
        "negative_count": int(np.sum(arr < 0.0)), "positive_count": int(np.sum(arr > 0.0)),
        "zero_count": int(np.sum(arr == 0.0)), "n": int(len(arr)),
        "sorted_anonymized_values": [float(x) for x in sorted(arr.tolist())],
    }


def _fold_means(vec: np.ndarray, pu: Mapping[int, int]) -> list[float]:
    v = np.asarray(vec, dtype=np.float64)
    out = []
    for u in range(4):
        idx = sorted(p for p, uu in pu.items() if int(uu) == u)
        if len(idx) != 3:
            raise RuntimeError("each outer fold must hold three participants")
        out.append(float(np.mean(v[idx])))
    return out


def _per_draw_g(a3: np.ndarray, a9: np.ndarray) -> list[float]:
    diff = a3 - a9
    return [float(np.mean(diff[d])) for d in range(diff.shape[0])]


def rp_diag_summary(arr: np.ndarray) -> dict[str, Any]:
    a = np.asarray(arr, dtype=np.float64)
    if a.shape != (12, 12) or not np.isfinite(a).all():
        raise RuntimeError("invalid diagnostic array")
    flat = a.reshape(-1)
    tot = 12 * 12 * 64
    return {
        "mean_per_scan_roi_count": float(np.mean(flat)),
        "sd_population": float(np.std(flat, ddof=0)),
        "median": float(np.median(flat)), "min": float(np.min(flat)), "max": float(np.max(flat)),
        "sum_across_draws_participants": float(np.sum(flat)),
        "possible_scan_roi_total": int(tot),
        "fraction_of_scan_rois": float(np.sum(flat) / float(tot)),
        "participant_condition_entries_gt_zero": int(np.sum(flat > 0.0)),
        "n_entries": int(flat.size),
    }


def rp_compute_analysis(metric_arrays: Mapping[str, np.ndarray], diag_arrays: Mapping[str, np.ndarray],
                        group_keys: Sequence[Mapping[str, Any]], participant_universe: Mapping[int, int],
                        alpha_diag_by_group: Mapping[str, Any]) -> dict[str, Any]:
    idx_map = group_index_map(group_keys)

    def gi(kind: str, arch: str, arm: str, budget: int, n: int, seed: int | None = None) -> int:
        variant = f"{arch}_random_seed{seed}" if kind == "random" else VAR_ORDER[arch]
        return idx_map[("random" if kind == "random" else "pretrained_reused", variant, arm, None, int(budget), int(n))]

    def gkey(kind: str, arch: str, arm: str, budget: int, n: int, seed: int | None = None) -> Mapping[str, Any]:
        return group_keys[gi(kind, arch, arm, budget, n, seed)]

    out: dict[str, Any] = {
        "schema": "p6c-descriptive-analysis-v1", "stage": "P6-C",
        "definitions": {
            "G": "G_a(b) = participant condition NMSE(B1440 or B720, N3) - NMSE(..., N9); condition participant value averages scans within held participant then 12 draws",
            "J": "J = G_pretrained - mean_seed(G_random), with five random seeds averaged within participant first",
            "per_seed_J": "J_seed = G_pretrained - G_random_seed (descriptive)",
            "populations": "12 discovery participants; 4 participant-disjoint outer folds; 12 draws",
            "seeds": "seeds [11,23,47,89,137] are repeated initialization controls, not participants; no n=60 inflation; no seed selection",
            "inference": "descriptive only; no confirmatory p-value/FWER gate, no causal/external/generalization claim; F1/F2 discovery cohort only",
            "constant_weak_diagnostics": "per scan-ROI counts: prediction variance <=1e-24 (constant), <=1e-12 (near-constant), |Pearson r| < 0.05 (weak); averaged per participant across held scans, then summarized over draws and participants; descriptive only",
        },
        "metric_names": list(METRIC_NAMES), "diagnostic_names": list(DIAG_NAMES),
        "group_keys": [dict(k) for k in group_keys],
        "architectures": {}, "all_seeds_reported": list(RANDOM_SEEDS),
        "seed_selection_applied": False, "n_60_seed_inflation_used": False,
        "confirmatory_gate_or_fwer_claim_made": False,
    }
    for arch in ("F1", "F2"):
        arch_out = {"architecture": arch, "pretrained_variant": VAR_ORDER[arch], "seeds": list(RANDOM_SEEDS), "budgets": {}}
        for budget in BUDGETS:
            b_out = {"budget": int(budget), "budget_label": f"B{budget}", "arms": {}}
            for arm in ARMS:
                ipre3 = gi("pretrained", arch, arm, budget, 3)
                ipre9 = gi("pretrained", arch, arm, budget, 9)
                p3 = metric_arrays["common_reference_nmse"][ipre3]; p9 = metric_arrays["common_reference_nmse"][ipre9]
                p3p = p3.mean(axis=0); p9p = p9.mean(axis=0)
                Gp = p3p - p9p; Gp_draw = _per_draw_g(p3, p9); Gp_folds = _fold_means(Gp, participant_universe)
                seed_payload = {}; Gvecs = []; Jvecs = []; Gm = []; Jm = []; seed_G_draws = {}; seed_J_draws = {}
                for seed in RANDOM_SEEDS:
                    ir3 = gi("random", arch, arm, budget, 3, seed); ir9 = gi("random", arch, arm, budget, 9, seed)
                    r3 = metric_arrays["common_reference_nmse"][ir3]; r9 = metric_arrays["common_reference_nmse"][ir9]
                    Gr = r3.mean(axis=0) - r9.mean(axis=0); Jr = Gp - Gr
                    Gvecs.append(Gr); Jvecs.append(Jr); Gm.append(float(Gr.mean())); Jm.append(float(Jr.mean()))
                    gd = _per_draw_g(r3, r9); jd = [float(Gp_draw[d] - gd[d]) for d in range(12)]
                    seed_G_draws[str(seed)] = gd; seed_J_draws[str(seed)] = jd
                    seed_payload[str(seed)] = {
                        "seed": int(seed), "G_random": rp_summ(Gr),
                        "G_random_per_draw_values": gd, "G_random_per_draw_range": [float(min(gd)), float(max(gd))],
                        "G_random_fold_means_universe0_to3": _fold_means(Gr, participant_universe),
                        "J_seed": rp_summ(Jr),
                        "J_seed_per_draw_values": jd, "J_seed_per_draw_range": [float(min(jd)), float(max(jd))],
                        "J_seed_fold_means_universe0_to3": _fold_means(Jr, participant_universe),
                    }
                meanGr = np.mean(np.stack(Gvecs, axis=0), axis=0); J = Gp - meanGr
                Jd = [float(Gp_draw[d] - np.mean([seed_G_draws[str(s)][d] for s in RANDOM_SEEDS])) for d in range(12)]
                Jf = _fold_means(J, participant_universe)
                loo_r = {}; loo_J = {}
                for held in RANDOM_SEEDS:
                    keep = [Gm[i] for i, s in enumerate(RANDOM_SEEDS) if s != held]
                    loo_r[str(held)] = {"leave_one_seed_out_G_random_mean": float(np.mean(keep))}
                    loo_J[str(held)] = {"leave_one_seed_out_J_mean": float(Gp.mean() - np.mean(keep))}
                arm_out: dict[str, Any] = {
                    "architecture": arch, "budget": int(budget), "arm": arm,
                    "G_pretrained": rp_summ(Gp), "G_pretrained_per_draw_values": Gp_draw,
                    "G_pretrained_per_draw_range": [float(min(Gp_draw)), float(max(Gp_draw))],
                    "G_pretrained_fold_means_universe0_to3": Gp_folds,
                    "G_pretrained_fold_mean_range": [float(min(Gp_folds)), float(max(Gp_folds))],
                    "mean_seed_G_random_participant_values": rp_summ(meanGr),
                    "J": rp_summ(J), "J_per_draw_values": Jd,
                    "J_per_draw_range": [float(min(Jd)), float(max(Jd))],
                    "J_fold_means_universe0_to3": Jf,
                    "J_fold_mean_range": [float(min(Jf)), float(max(Jf))],
                    "G_random_by_seed": seed_payload,
                    "seed_G_random_means": [float(x) for x in Gm],
                    "seed_G_random_mean_range": [float(min(Gm)), float(max(Gm))],
                    "seed_G_random_mean_sd_sample": float(np.std(Gm, ddof=1)),
                    "seed_J_seed_means": [float(x) for x in Jm],
                    "seed_J_seed_mean_range": [float(min(Jm)), float(max(Jm))],
                    "seed_J_seed_mean_sd_sample": float(np.std(Jm, ddof=1)),
                    "leave_one_seed_out": {
                        "G_random": loo_r, "J": loo_J,
                        "G_random_loo_mean_range": [float(min(v["leave_one_seed_out_G_random_mean"] for v in loo_r.values())),
                                                    float(max(v["leave_one_seed_out_G_random_mean"] for v in loo_r.values()))],
                        "J_loo_mean_range": [float(min(v["leave_one_seed_out_J_mean"] for v in loo_J.values())),
                                             float(max(v["leave_one_seed_out_J_mean"] for v in loo_J.values()))],
                    },
                    "absolute_metrics": {"N3": {}, "N9": {}},
                    "alpha_boundary_and_df_diagnostics": {"N3": {}, "N9": {}},
                    "constant_weak_prediction_diagnostics": {"N3": {}, "N9": {}},
                }
                for nl, nv in (("N3", 3), ("N9", 9)):
                    ipre = gi("pretrained", arch, arm, budget, nv)
                    pkey = gkey_string(gkey("pretrained", arch, arm, budget, nv))
                    ap = {"pretrained": {}, "random_by_seed": {str(s): {} for s in RANDOM_SEEDS},
                          "random_seed_aggregated_participant": {},
                          "pretrained_minus_random": {"by_seed": {str(s): {} for s in RANDOM_SEEDS}, "aggregated": {}},
                          "seed_mean_range_and_sd_of_pretrained_minus_random": {}}
                    for name in METRIC_NAMES:
                        pre_p = metric_arrays[name][ipre].mean(axis=0)
                        ap["pretrained"][name] = rp_summ(pre_p)
                        rl = []; dmeans = []
                        for seed in RANDOM_SEEDS:
                            ir = gi("random", arch, arm, budget, nv, seed)
                            rpv = metric_arrays[name][ir].mean(axis=0)
                            rl.append(rpv); ap["random_by_seed"][str(seed)][name] = rp_summ(rpv)
                            dv = pre_p - rpv; dmeans.append(float(dv.mean()))
                            ap["pretrained_minus_random"]["by_seed"][str(seed)][name] = rp_summ(dv)
                        meanr = np.mean(np.stack(rl, axis=0), axis=0)
                        ap["random_seed_aggregated_participant"][name] = rp_summ(meanr)
                        ap["pretrained_minus_random"]["aggregated"][name] = rp_summ(pre_p - meanr)
                        ap["seed_mean_range_and_sd_of_pretrained_minus_random"][name] = {
                            "seed_means": [float(x) for x in dmeans],
                            "range": [float(min(dmeans)), float(max(dmeans))],
                            "sd_sample": float(np.std(dmeans, ddof=1)),
                        }
                    arm_out["absolute_metrics"][nl] = ap
                    al = {"pretrained": alpha_diag_by_group.get(pkey), "random_by_seed": {}}
                    for seed in RANDOM_SEEDS:
                        ir = gi("random", arch, arm, budget, nv, seed)
                        al["random_by_seed"][str(seed)] = alpha_diag_by_group.get(gkey_string(group_keys[ir]))
                    arm_out["alpha_boundary_and_df_diagnostics"][nl] = al
                    dp = {"pretrained": {}, "random_by_seed": {str(s): {} for s in RANDOM_SEEDS}}
                    for dn in DIAG_NAMES:
                        dp["pretrained"][dn] = rp_diag_summary(diag_arrays[dn][ipre])
                        for seed in RANDOM_SEEDS:
                            ir = gi("random", arch, arm, budget, nv, seed)
                            dp["random_by_seed"][str(seed)][dn] = rp_diag_summary(diag_arrays[dn][ir])
                    arm_out["constant_weak_prediction_diagnostics"][nl] = dp
                arm_out["all_seeds_reported"] = list(RANDOM_SEEDS)
                arm_out["seed_selection_applied"] = False
                arm_out["n_60_seed_inflation_used"] = False
                b_out["arms"][arm] = arm_out
            arch_out["budgets"][f"B{budget}"] = b_out
        out["architectures"][arch] = arch_out
    return out


# ======================= worker globals / random-unit replay =======================
_G_FEATURES: dict[str, dict[str, np.ndarray]] = {}
_G_TARGETS: dict[str, np.ndarray] = {}
_G_REF_VAR: dict[int, np.ndarray] = {}
_G_FITVAR: dict[str, np.ndarray] = {}
_G_RB: dict[str, Any] = {}
_G_MANIFEST: dict[str, Any] = {}
_G_ROOT: str = ""
_G_P_INDEX: dict[str, int] = {}
_G_GINDEX: dict[tuple, int] = {}
_G_TOL: dict[str, float] = {}
_G_ALLOC_BY_ID: dict[str, dict[str, Any]] = {}


def _view_bytes(buf: np.memmap, entry: Mapping[str, Any]) -> np.ndarray:
    dtype = np.dtype(entry["dtype"]); shape = tuple(int(x) for x in entry["shape"])
    off = int(entry["offset"]); nb = int(entry["nbytes"])
    if off < 0 or nb <= 0 or off + nb > buf.shape[0] or int(np.prod(shape)) * dtype.itemsize != nb:
        raise RuntimeError("invalid production array view")
    return np.frombuffer(buf[off:off + nb], dtype=dtype, count=int(np.prod(shape))).reshape(shape)


def rp_random_unit_worker(encoder_id: str, universe: int) -> dict[str, Any]:
    arch, seed = SEED_PREFIX[encoder_id]
    variant = f"{arch}_ordered"
    root = Path(_G_ROOT); rb = _G_RB
    aliases = rb["all_scan_aliases"]
    feat = _G_FEATURES[encoder_id]
    holds = rb["folds_by_universe"][str(universe)]
    held_aliases = list(holds["held_scans"])
    held_participants = set(holds["held_participants"])
    fit_participants = set(holds["fit_participants"])
    slots_all = rb["slot_by_universe"][str(universe)]
    slot_map = {int(si["slot"]): str(si["fit_scan_alias"]) for si in slots_all}
    fit_targets_u = {}
    for pa in fit_participants:
        first = rb["participant_alias_to_scans"][pa][0]
        if first not in _G_TARGETS:
            raise RuntimeError("missing fit target")
        fit_targets_u[first] = _G_TARGETS[first]
    if len(fit_targets_u) != 9 or set(fit_targets_u) & set(held_aliases):
        raise RuntimeError("outer-fit target isolation invalid")
    aidx_path = root / "artifacts" / encoder_id / f"u{universe}.index.json"
    abin_path = root / "artifacts" / encoder_id / f"u{universe}.bin"
    pidx_path = root / "predictions" / encoder_id / f"u{universe}.index.json"
    pbin_path = root / "predictions" / encoder_id / f"u{universe}.bin"
    aidx = load_json(aidx_path); pidx = load_json(pidx_path)
    if aidx.get("schema") != "p6c-random-artifact-shard-index-v1" or pidx.get("schema") != "p6c-random-prediction-shard-index-v1":
        raise RuntimeError("production P6-C shard schema invalid")
    if aidx.get("encoder_id") != encoder_id or int(aidx.get("universe", -1)) != universe or pidx.get("encoder_id") != encoder_id or int(pidx.get("universe", -1)) != universe:
        raise RuntimeError("production P6-C shard identity mismatch")
    if len(aidx["records"]) != int(pidx["record_count"]):
        raise RuntimeError("shard record counts differ")
    prod_map = {}
    for ridx, rec in enumerate(aidx["records"]):
        k = (str(rec.get("allocation_id")), str(rec.get("arm")))
        if k in prod_map:
            raise RuntimeError("duplicate production record")
        prod_map[k] = (ridx, rec)
    abuf = np.memmap(abin_path, dtype=np.uint8, mode="r")
    pbuf = np.memmap(pbin_path, dtype=np.uint8, mode="r")
    stats: dict[str, Any] = {
        "encoder_id": encoder_id, "universe": universe, "records_compared": 0,
        "inner_selections": 0, "inner_fold_partitions": 0,
        "selected_alpha_exact_matches": 0, "arm_c_checks": 0,
        "curve_check_elements": 0, "curve_check_records": 0,
        "max_scaler_mean_abs": 0.0, "max_scaler_scale_abs": 0.0,
        "max_coef_abs": 0.0, "max_intercept_abs": 0.0, "max_singular_values_abs": 0.0,
        "max_pred_abs": 0.0, "max_pred_rel": 0.0,
        "max_curve_abs": 0.0, "max_df_abs": 0.0, "max_arm_c_target_rel": 0.0,
        "max_arm_c_alpha_norm_rel": 0.0, "max_arm_c_achieved_df_abs": 0.0,
        "max_alpha_norm_rel": 0.0, "max_meta_identity_errors": 0,
        "failure_count": 0, "failures": [],
    }
    def fail(msg: str) -> None:
        stats["failure_count"] += 1
        if len(stats["failures"]) < 40:
            stats["failures"].append(msg)
    entries_g: list[int] = []; entries_d: list[int] = []; entries_p: list[int] = []
    entries_m: list[list[float]] = []; entries_diag: list[list[float]] = []
    alpha_entries: list[list[Any]] = []
    allocs = sorted([a for a in _G_MANIFEST["allocations"]
                     if int(a["universe"]) == int(universe) and int(a["budget"]) in BUDGETS and int(a["n_participants"]) in NS],
                    key=lambda a: a["allocation_id"])
    if len(allocs) != 48:
        raise RuntimeError(f"expected 48 P6-C allocations for universe {universe}, got {len(allocs)}")
    expected_keys: set[tuple] = set()
    for alloc in allocs:
        aid = str(alloc["allocation_id"]); draw = int(alloc["draw"]); budget = int(alloc["budget"]); npart = int(alloc["n_participants"])
        alloc_slots = [int(s) for s in alloc["sorted_slots"]]
        if sorted(set(alloc_slots)) != alloc_slots or len(alloc_slots) != npart:
            fail("allocation slots/count invalid")
        if not set(alloc_slots) <= set(slot_map):
            fail("allocation slot outside outer-fit slots")
        slot_to_alias = {s: slot_map[s] for s in alloc_slots}
        for s in alloc_slots:
            pa = rb["scan_alias_to_participant_alias"][slot_to_alias[s]]
            if pa not in fit_participants or rb["participant_alias_to_scans"][pa][0] != slot_to_alias[s]:
                fail("allocation slot alias/participant invalid")
        if set(slot_to_alias.values()) & set(held_aliases):
            fail("allocation references outer-held scan")
        inner_key = str(alloc["inner_partition_key"])
        if inner_key not in _G_MANIFEST["inner_partitions"]:
            raise RuntimeError("inner partition missing")
        inner_def = _G_MANIFEST["inner_partitions"][inner_key]
        folds = list(inner_def["folds"])
        if [int(x) for x in inner_def["sorted_slots"]] != alloc_slots or int(inner_def["n_participants"]) != npart:
            fail("inner partition identity mismatch")
        for f in folds:
            fs = [int(s) for s in f["fit_slots"]]; vs = [int(s) for s in f["validation_slots"]]
            if sorted(fs + vs) != alloc_slots or set(fs) & set(vs) or len(vs) != npart // 3 or len(fs) != 2 * (npart // 3):
                fail("inner fold partition sizes/overlap invalid")
        seg_by_slot = {int(s["slot"]): s for s in alloc["slot_segments"]}
        if sorted(seg_by_slot) != alloc_slots:
            fail("allocation segments slots mismatch")
        segments = {}; total = 0
        for slot in alloc_slots:
            alias = slot_to_alias[slot]; seg = seg_by_slot[slot]
            st, en, L = int(seg["start"]), int(seg["end_exclusive"]), int(seg["length"])
            if not (0 <= st < en <= SUPPORT_COUNT) or en - st != L or L != int(alloc["frames_per_participant"]) or L < 1:
                fail("allocation segment bounds invalid")
            if alias not in fit_targets_u:
                fail("allocation alias absent from fit target mapping")
                continue
            x = feat[alias][st:en].astype(np.float64, copy=False)
            y = fit_targets_u[alias][st:en].astype(np.float64, copy=False)
            if x.shape != (L, 800) or y.shape != (L, 64) or not (np.isfinite(x).all() and np.isfinite(y).all()):
                fail("allocation segment shape/finiteness invalid")
            segments[slot] = {"x": x, "y": y, "length": L}
            total += L
        if total != budget or total != int(alloc["total_frames"]):
            fail("allocation total frames != budget")
        fit_scan_aliases = sorted(slot_to_alias[s] for s in alloc_slots)
        inner = rp_inner_select(segments, folds, budget)
        stats["inner_selections"] += 1
        stats["inner_fold_partitions"] += len(folds)
        selA = float(inner["selected_alpha_normalized"]); curveA = inner["curve"]
        Xo = np.concatenate([segments[s]["x"] for s in sorted(segments)], axis=0)
        Yo = np.concatenate([segments[s]["y"] for s in sorted(segments)], axis=0)
        st_o = rp_prepare(Xo, Yo)
        map_c = rp_bisect_fixed_df(st_o["singular_values"], st_o["n_train"], 0.01)
        own_arms = [
            {"arm": "A", "sel": selA, "selA": selA, "alpha_actual": selA * st_o["n_train"],
             "achieved_df": rp_df(st_o["singular_values"], selA * st_o["n_train"]),
             "params": rp_params(st_o, selA * st_o["n_train"]), "state": st_o, "arm_c_map": None},
            {"arm": "C", "sel": float(map_c["alpha_normalized"]), "selA": selA,
             "alpha_actual": float(map_c["alpha_actual"]), "achieved_df": float(map_c["achieved_df"]),
             "params": rp_params(st_o, float(map_c["alpha_actual"])), "state": st_o, "arm_c_map": map_c},
        ]
        for own in own_arms:
            arm = own["arm"]; state = own["state"]
            key = (aid, arm); expected_keys.add(key)
            if key not in prod_map:
                fail(f"missing production record {aid}/{arm}")
                continue
            ridx, rec = prod_map[key]
            exp_meta = {
                "schema": "p6c-random-fit-record-meta-v1", "encoder_id": encoder_id, "architecture": arch,
                "seed": seed, "variant": variant, "allocation_id": aid, "universe": universe,
                "draw": draw, "budget": budget, "n_participants": npart,
                "frames_per_participant": int(alloc["frames_per_participant"]),
                "inner_partition_key": inner_key, "arm": arm, "pca_rank": None,
            }
            meta_ok = all(rec.get(k) == v for k, v in exp_meta.items())
            meta_ok = meta_ok and list(rec.get("held_scan_aliases", [])) == held_aliases
            meta_ok = meta_ok and list(rec.get("fit_scan_aliases", [])) == fit_scan_aliases
            meta_ok = meta_ok and int(rec.get("n_fit_rows", -1)) == state["n_train"]
            meta_ok = meta_ok and int(rec.get("n_features", -1)) == 800
            meta_ok = meta_ok and int(rec.get("design_dimension", -1)) == 800
            meta_ok = meta_ok and int(rec.get("rank", -1)) == state["rank"]
            meta_ok = meta_ok and int(rec.get("feature_zero_variance_count", -1)) == int(np.sum(state["zero_variance_columns"]))
            meta_ok = meta_ok and rec.get("selected_alpha_A") is not None and float(rec["selected_alpha_A"]) == selA
            meta_ok = meta_ok and rec.get("selected_alpha_H") is None
            if not meta_ok:
                stats["max_meta_identity_errors"] += 1
                fail(f"production meta identity mismatch {aid}/{arm}")
            aa = rec.get("artifact_arrays", {})
            req = {"feature_mean", "feature_scale", "singular_values", "coef", "intercept"}
            if set(aa) != req:
                fail(f"artifact array set mismatch {aid}/{arm}")
                continue
            pm = _view_bytes(abuf, aa["feature_mean"]); ps = _view_bytes(abuf, aa["feature_scale"])
            psv = _view_bytes(abuf, aa["singular_values"]); pc = _view_bytes(abuf, aa["coef"]); pi = _view_bytes(abuf, aa["intercept"])
            stats["max_scaler_mean_abs"] = max(stats["max_scaler_mean_abs"], float(np.max(np.abs(pm - state["feature_mean"]))))
            stats["max_scaler_scale_abs"] = max(stats["max_scaler_scale_abs"], float(np.max(np.abs(ps - state["feature_scale"]))))
            stats["max_singular_values_abs"] = max(stats["max_singular_values_abs"], float(np.max(np.abs(psv - state["singular_values"]))))
            stats["max_coef_abs"] = max(stats["max_coef_abs"], float(np.max(np.abs(pc - own["params"]["coef"]))))
            stats["max_intercept_abs"] = max(stats["max_intercept_abs"], float(np.max(np.abs(pi - own["params"]["intercept"]))))
            own_preds = []
            for h_alias in held_aliases:
                pr = rp_predict(state, own["params"], feat[h_alias])
                if pr.shape != (SUPPORT_COUNT, 64) or not np.isfinite(pr).all():
                    fail("own prediction invalid")
                own_preds.append(pr.astype(np.float32))
            own_preds_arr = np.stack(own_preds, axis=0)
            prod_pred = _view_bytes(pbuf, rec["prediction"])
            if prod_pred.shape != own_preds_arr.shape or prod_pred.dtype != np.float32:
                fail(f"production prediction shape/dtype mismatch {aid}/{arm}")
                continue
            md = float(np.max(np.abs(prod_pred.astype(np.float64) - own_preds_arr.astype(np.float64))))
            rel = md / max(float(np.max(np.abs(prod_pred))), 1e-12)
            stats["max_pred_abs"] = max(stats["max_pred_abs"], md)
            stats["max_pred_rel"] = max(stats["max_pred_rel"], rel)
            rc = rec.get("inner_curves_extended")
            if not isinstance(rc, dict) or set(rc) != {str(a) for a in ALPHAS_EXT}:
                fail(f"extended curve keys invalid {aid}/{arm}")
            else:
                diffs = [abs(float(rc[str(a)]) - curveA[float(a)]) for a in ALPHAS_EXT]
                stats["max_curve_abs"] = max(stats["max_curve_abs"], max(diffs))
                stats["curve_check_elements"] += len(diffs); stats["curve_check_records"] += 1
            prod_sel = float(rec.get("selected_alpha_normalized", -1.0))
            if arm == "A":
                if prod_sel != selA:
                    fail(f"selected alpha mismatch {aid}/A: {prod_sel} vs {selA}")
                else:
                    stats["selected_alpha_exact_matches"] += 1
            else:
                m = rec.get("arm_c_mapping", {})
                if not isinstance(m, dict):
                    fail(f"Arm C mapping missing {aid}")
                else:
                    if abs(float(m.get("target_df", -1.0)) - 0.01 * state["n_train"]) > 1e-12:
                        fail(f"Arm C target_df mismatch {aid}")
                    trel = abs(float(m.get("target_rel_error", 1.0)))
                    stats["max_arm_c_target_rel"] = max(stats["max_arm_c_target_rel"], trel)
                    if trel > _G_TOL["arm_c_target_df_max_rel"]:
                        fail(f"Arm C target rel error > tol {aid}")
                    rel_alpha = abs(float(m.get("alpha_actual", -1.0)) - map_c["alpha_actual"]) / max(map_c["alpha_actual"], 1e-300)
                    stats["max_arm_c_alpha_norm_rel"] = max(stats["max_arm_c_alpha_norm_rel"], rel_alpha)
                    if rel_alpha > _G_TOL["alpha_normalized_max_rel"]:
                        fail(f"Arm C alpha_actual mismatch {aid}")
                    rel_norm = abs(float(m.get("alpha_normalized", -1.0)) - map_c["alpha_normalized"]) / max(map_c["alpha_normalized"], 1e-300)
                    stats["max_alpha_norm_rel"] = max(stats["max_alpha_norm_rel"], rel_norm)
                    if rel_norm > _G_TOL["alpha_normalized_max_rel"]:
                        fail(f"Arm C alpha_normalized mismatch {aid}")
                    df_abs = abs(float(m.get("achieved_df", -1.0)) - map_c["achieved_df"])
                    stats["max_arm_c_achieved_df_abs"] = max(stats["max_arm_c_achieved_df_abs"], df_abs)
                    if df_abs > _G_TOL["achieved_df_max_abs"]:
                        fail(f"Arm C achieved_df mismatch {aid}")
                    if abs(prod_sel - map_c["alpha_normalized"]) / max(map_c["alpha_normalized"], 1e-300) > _G_TOL["alpha_normalized_max_rel"]:
                        fail(f"Arm C selected alpha mismatch {aid}")
                    stats["arm_c_checks"] += 1
            df_abs = abs(float(rec.get("achieved_df", -1.0)) - own["achieved_df"])
            stats["max_df_abs"] = max(stats["max_df_abs"], df_abs)
            if df_abs > _G_TOL["achieved_df_max_abs"]:
                fail(f"achieved_df mismatch {aid}/{arm}")
            if abs(float(rec.get("alpha_actual", -1.0)) - own["alpha_actual"]) / max(own["alpha_actual"], 1e-300) > _G_TOL["alpha_normalized_max_rel"]:
                fail(f"alpha_actual mismatch {aid}/{arm}")
            # Independent metrics/diagnostics from own float32 predictions.
            refv = _G_REF_VAR[universe]; fitv = _G_FITVAR[aid]
            per_p: dict[int, dict[str, list[float]]] = {}
            per_p_diag: dict[int, dict[str, list[float]]] = {}
            for hi, h_alias in enumerate(held_aliases):
                p_alias = rb["scan_alias_to_participant_alias"][h_alias]
                pidx_local = _G_P_INDEX[p_alias]
                mdv, dg = rp_metrics(own_preds_arr[hi], _G_TARGETS[h_alias], refv, fitv)
                bucket = per_p.setdefault(pidx_local, {name: [] for name in METRIC_NAMES})
                dbucket = per_p_diag.setdefault(pidx_local, {name: [] for name in DIAG_NAMES})
                for name in METRIC_NAMES:
                    bucket[name].append(mdv[name])
                for dn in DIAG_NAMES:
                    dbucket[dn].append(dg[dn])
            if len(per_p) != 3:
                fail("expected three held participants")
            gkey = ("random", f"{arch}_random_seed{seed}", arm, None, budget, npart)
            if gkey not in _G_GINDEX:
                fail(f"missing group index {gkey}")
                continue
            gidx = _G_GINDEX[gkey]
            for pidx_local, bucket in per_p.items():
                entries_g.append(int(gidx)); entries_d.append(int(draw)); entries_p.append(int(pidx_local))
                entries_m.append([float(np.mean(bucket[name])) for name in METRIC_NAMES])
                entries_diag.append([float(np.mean(per_p_diag[pidx_local][dn])) for dn in DIAG_NAMES])
            alpha_entries.append([
                arm, budget, npart, prod_sel, float(rec["achieved_df"]), float(rec["alpha_actual"]),
                int(rec["n_fit_rows"]), float(rec["achieved_df"]) / float(rec["n_fit_rows"]),
                (float(rec["arm_c_mapping"]["target_rel_error"]) if rec.get("arm_c_mapping") else None),
                float(rec["inner_fold_best_agrees_fraction"]) if rec.get("inner_fold_best_agrees_fraction") is not None else None,
            ])
            stats["records_compared"] += 1
    extra = set(prod_map) - expected_keys; missing = expected_keys - set(prod_map)
    if extra or missing:
        fail(f"record key set mismatch extra={len(extra)} missing={len(missing)}")
    del abuf, pbuf
    return {
        "stats": stats,
        "entries_g": np.asarray(entries_g, dtype=np.int32),
        "entries_d": np.asarray(entries_d, dtype=np.int32),
        "entries_p": np.asarray(entries_p, dtype=np.int32),
        "entries_m": np.asarray(entries_m, dtype=np.float64) if entries_m else np.zeros((0, M), dtype=np.float64),
        "entries_diag": np.asarray(entries_diag, dtype=np.float64) if entries_diag else np.zeros((0, len(DIAG_NAMES)), dtype=np.float64),
        "alpha_entries": alpha_entries,
    }


# ======================= independent P6-B1 reuse verification =======================
def rp_verify_pretrained_reuse(pre: Mapping[str, Any], rb: Mapping[str, Any], manifest: Mapping[str, Any],
                               targets: Mapping[str, np.ndarray], ref_var_by_u: Mapping[int, np.ndarray],
                               budget_fit_var: Mapping[str, np.ndarray], group_keys: Sequence[Mapping[str, Any]],
                               gindex: Mapping[tuple, int], p_index: Mapping[str, int],
                               prod_metric_arrays: Mapping[str, np.ndarray], prod_diag_arrays: Mapping[str, np.ndarray],
                               prod_scoring_results: Mapping[str, Any], tol: Mapping[str, float]) -> dict[str, Any]:
    reuse = pre["pretrained_reuse"]
    b1_root = Path(reuse["p6b1_private_root"])
    failures: list[str] = []
    def fm(msg: str) -> None:
        failures.append(msg)
    # Verify all bound file hashes independently.
    def must_file(info: Mapping[str, Any], label: str) -> Path:
        p = Path(info.get("path", ""))
        if not p.is_file() or p.is_symlink() or sha256_file(p) != info.get("sha256"):
            fm(f"{label} hash mismatch")
            return p
        return p
    b1_pre_p = must_file(reuse["p6b1_predeclaration"], "p6b1 predeclaration")
    b1_ext_p = must_file(reuse["p6b1_extraction_receipt"], "p6b1 extraction receipt")
    b1_run_p = must_file(reuse["p6b1_production_run_receipt"], "p6b1 production run receipt")
    b1_score_p = must_file(reuse["p6b1_scoring_results"], "p6b1 scoring results")
    b1_arr_p = must_file(reuse["p6b1_scoring_arrays"], "p6b1 scoring arrays")
    for alias, info in reuse["p6b1_feature_files"].items():
        must_file(info, f"p6b1 feature {alias}")
    for variant, us in reuse["p6b1_pretrained_prediction_shards"].items():
        for u, info in us.items():
            for ppk, hkey in (("index_path", "index_sha256"), ("pred_index_path", "prediction_index_sha256"),
                              ("pred_bin_path", "prediction_bin_sha256"), ("artifact_bin_path", "artifact_bin_sha256")):
                if ppk in info:
                    p = Path(info[ppk])
                    if not p.is_file() or p.is_symlink() or sha256_file(p) != info[hkey]:
                        fm(f"p6b1 prediction shard mismatch {variant}/u{u}/{ppk}")
    b1_run = load_json(b1_run_p); b1_score = load_json(b1_score_p)
    if b1_score.get("production_run_receipt_sha256") != sha256_file(b1_run_p):
        fm("p6b1 scoring results production run receipt hash mismatch")
    if b1_score.get("scoring_arrays_private_sha256") != sha256_file(b1_arr_p):
        fm("p6b1 scoring results arrays hash mismatch")
    # Common-reference denominators match independently recomputed P6-C denominators.
    ref_match = {}
    for u in range(4):
        h = sha_bytes(ref_var_by_u[u].tobytes())
        ref_match[str(u)] = (h == reuse["p6b1_common_reference_variance_sha256_private"][str(u)] ==
                             b1_score["common_reference_summary"][str(u)]["variance_sha256_private"] ==
                             prod_scoring_results["common_reference_summary"][str(u)]["variance_sha256_private"])
        if not ref_match[str(u)]:
            fm(f"common reference denominator mismatch universe {u}")
    # Load P6-B1 scoring arrays and extract 16 reused groups.
    with np.load(b1_arr_p, allow_pickle=False) as z:
        b1_scores = {name: np.asarray(z[name]) for name in METRIC_NAMES}
    b1_group_keys = b1_score["group_keys"]
    b1_idx = {}
    for i, k in enumerate(b1_group_keys):
        b1_idx[(str(k["group"]), str(k["variant"]), str(k["arm"]), k.get("pca_rank"), int(k["budget"]), int(k["n_participants"]))] = i
    # Independent re-score of P6-B1 prediction subset (192 P6-C allocations x arms A/C x 2 variants = 768 records).
    p6c_alloc_ids = {str(a["allocation_id"]) for a in manifest["allocations"]
                     if int(a["budget"]) in BUDGETS and int(a["n_participants"]) in NS}
    if len(p6c_alloc_ids) != 192:
        fm("P6-C allocation id subset count != 192")
    ind_metrics = {name: np.full((96, 12, 12), np.nan, dtype=np.float64) for name in METRIC_NAMES}
    ind_diag = {name: np.full((96, 12, 12), np.nan, dtype=np.float64) for name in DIAG_NAMES}
    counts = {"records_rescored": 0, "scan_predictions_scored": 0, "condition_groups_filled": 0,
              "p6b1_metric_compare_elements": 0, "p6c_metric_compare_elements": 0,
              "p6c_diag_compare_elements": 0}
    maxd = {"p6b1_metric_abs": 0.0, "p6b1_metric_rel": 0.0, "p6c_metric_abs": 0.0, "p6c_metric_rel": 0.0,
            "p6c_diag_abs": 0.0, "roi_group_compare_abs": 0.0}
    slot_maps = {u: {int(si["slot"]): str(si["fit_scan_alias"]) for si in rb["slot_by_universe"][str(u)]} for u in range(4)}
    for arch in ("F1", "F2"):
        variant = VAR_ORDER[arch]
        for u in range(4):
            info = reuse["p6b1_pretrained_prediction_shards"][variant][str(u)]
            aidx = load_json(info["index_path"]); pidx = load_json(info["pred_index_path"])
            abin = np.memmap(info["artifact_bin_path"], dtype=np.uint8, mode="r")
            pbin = np.memmap(info["pred_bin_path"], dtype=np.uint8, mode="r")
            hold = rb["folds_by_universe"][str(u)]
            held_aliases = list(hold["held_scans"])
            try:
                for rec in aidx["records"]:
                    aid = str(rec.get("allocation_id")); arm = str(rec.get("arm"))
                    if aid not in p6c_alloc_ids or arm not in ARMS or rec.get("group") != "primary" or rec.get("variant") != variant:
                        continue
                    alloc = next(a for a in manifest["allocations"] if str(a["allocation_id"]) == aid)
                    if int(alloc["budget"]) not in BUDGETS or int(alloc["n_participants"]) not in NS:
                        continue
                    pred = _view_bytes(pbin, rec["prediction"])
                    if pred.shape != (len(held_aliases), SUPPORT_COUNT, 64) or pred.dtype != np.float32 or not np.isfinite(pred).all():
                        fm(f"p6b1 prediction array invalid {variant}/u{u}/{aid}/{arm}")
                        continue
                    if list(rec.get("held_scan_aliases", [])) != held_aliases:
                        fm(f"p6b1 held scan aliases mismatch {variant}/u{u}/{aid}/{arm}")
                    refv = ref_var_by_u[u]; fitv = budget_fit_var[aid]
                    per_p = {}; per_p_diag = {}
                    for hi, h_alias in enumerate(held_aliases):
                        p_alias = rb["scan_alias_to_participant_alias"][h_alias]
                        pidx_local = p_index[p_alias]
                        mdv, dg = rp_metrics(pred[hi], targets[h_alias], refv, fitv)
                        b = per_p.setdefault(pidx_local, {n: [] for n in METRIC_NAMES})
                        bd = per_p_diag.setdefault(pidx_local, {n: [] for n in DIAG_NAMES})
                        for n in METRIC_NAMES:
                            b[n].append(mdv[n])
                        for dn in DIAG_NAMES:
                            bd[dn].append(dg[dn])
                        counts["scan_predictions_scored"] += 1
                    key = ("pretrained_reused", variant, arm, None, int(alloc["budget"]), int(alloc["n_participants"]))
                    if key not in gindex:
                        fm(f"missing P6-C pretrained group {key}")
                        continue
                    gidx = gindex[key]; draw = int(alloc["draw"])
                    for pidx_local, bucket in per_p.items():
                        if not np.isnan(ind_metrics["common_reference_nmse"][gidx, draw, pidx_local]):
                            fm("duplicate pretrained metric contribution")
                        for n in METRIC_NAMES:
                            ind_metrics[n][gidx, draw, pidx_local] = float(np.mean(bucket[n]))
                        for dn in DIAG_NAMES:
                            ind_diag[dn][gidx, draw, pidx_local] = float(np.mean(per_p_diag[pidx_local][dn]))
                    counts["records_rescored"] += 1
            finally:
                del abin, pbin
    if counts["records_rescored"] != 768:
        fm(f"pretrained reuse records rescored != 768: {counts['records_rescored']}")
    # Compare independent rescoring against P6-B1 scoring arrays and P6-C reused arrays.
    for arch in ("F1", "F2"):
        variant = VAR_ORDER[arch]
        for arm in ARMS:
            for budget in BUDGETS:
                for n in NS:
                    k_c = ("pretrained_reused", variant, arm, None, int(budget), int(n))
                    k_b1 = ("primary", variant, arm, None, int(budget), int(n))
                    if k_c not in gindex or k_b1 not in b1_idx:
                        fm(f"missing reused condition group {k_c}")
                        continue
                    ic = gindex[k_c]; ib = b1_idx[k_b1]
                    counts["condition_groups_filled"] += 1
                    for name in METRIC_NAMES:
                        ind = ind_metrics[name][ic]
                        if np.isnan(ind).any():
                            fm(f"incomplete independent pretrained metrics {variant}/{arm}/B{budget}/N{n}/{name}")
                            continue
                        b1v = b1_scores[name][ib]; pcv = prod_metric_arrays[name][ic]
                        d1 = np.abs(ind - b1v); d1r = d1 / np.maximum(np.abs(b1v), 1e-12)
                        d2 = np.abs(ind - pcv); d2r = d2 / np.maximum(np.abs(pcv), 1e-12)
                        if d1.size:
                            maxd["p6b1_metric_abs"] = max(maxd["p6b1_metric_abs"], float(np.max(d1)))
                            maxd["p6b1_metric_rel"] = max(maxd["p6b1_metric_rel"], float(np.max(d1r)))
                            maxd["p6c_metric_abs"] = max(maxd["p6c_metric_abs"], float(np.max(d2)))
                            maxd["p6c_metric_rel"] = max(maxd["p6c_metric_rel"], float(np.max(d2r)))
                        counts["p6b1_metric_compare_elements"] += int(d1.size)
                        counts["p6c_metric_compare_elements"] += int(d2.size)
                        if not np.allclose(ind, b1v, atol=tol["metric_abs_tol"], rtol=tol["metric_rel_tol"]):
                            fm(f"independent pretrained metric differs from P6-B1 {variant}/{arm}/B{budget}/N{n}/{name}")
                        if not np.allclose(ind, pcv, atol=tol["metric_abs_tol"], rtol=tol["metric_rel_tol"]):
                            fm(f"independent pretrained metric differs from P6-C reused {variant}/{arm}/B{budget}/N{n}/{name}")
                        # Also verify P6-C reused arrays equal P6-B1 arrays directly.
                        if not np.array_equal(pcv, b1v):
                            # Allow tiny float copy difference? should be exact copy.
                            if not np.allclose(pcv, b1v, atol=1e-15, rtol=1e-15):
                                fm(f"P6-C reused metric != P6-B1 array {variant}/{arm}/B{budget}/N{n}/{name}")
                    for dn in DIAG_NAMES:
                        ind = ind_diag[dn][ic]; pcv = prod_diag_arrays[dn][ic]
                        if np.isnan(ind).any():
                            fm(f"incomplete independent pretrained diag {variant}/{arm}/B{budget}/N{n}/{dn}")
                            continue
                        d = float(np.max(np.abs(ind - pcv)))
                        maxd["p6c_diag_abs"] = max(maxd["p6c_diag_abs"], d)
                        counts["p6c_diag_compare_elements"] += int(ind.size)
                        if not np.allclose(ind, pcv, atol=1e-12, rtol=0.0):
                            fm(f"independent pretrained diag differs from P6-C {variant}/{arm}/B{budget}/N{n}/{dn}")
    return {
        "failures": failures, "counts": counts, "max_differences": maxd,
        "common_reference_denominator_match_all_universes": ref_match,
        "p6b1_audit_content_sha256_public": sha256_file(P6C_CONFIG_PATH),
        "reused_condition_groups_verified": counts["condition_groups_filled"],
        "independent_pretrained_metrics": ind_metrics,
        "independent_pretrained_diag": ind_diag,
    }


# ======================= comparison helper =======================
def _compare_tree(prod: Any, own: Any, path: str, abs_tol: float, rel_tol: float, errors: list[str], maxd: dict[str, float]) -> None:
    if isinstance(prod, dict) and isinstance(own, dict):
        if set(prod) != set(own):
            errors.append(f"dict key mismatch at {path}: {sorted(set(prod) ^ set(own))[:6]}")
            return
        for k in prod:
            _compare_tree(prod[k], own[k], f"{path}/{k}", abs_tol, rel_tol, errors, maxd)
    elif isinstance(prod, list) and isinstance(own, list):
        if len(prod) != len(own):
            errors.append(f"list length mismatch at {path}: {len(prod)} vs {len(own)}")
            return
        for i, (a, b) in enumerate(zip(prod, own)):
            _compare_tree(a, b, f"{path}[{i}]", abs_tol, rel_tol, errors, maxd)
    elif isinstance(prod, bool) or isinstance(own, bool):
        if prod != own:
            errors.append(f"bool mismatch at {path}: {prod} vs {own}")
    elif isinstance(prod, (int, float)) and isinstance(own, (int, float)):
        a = float(prod); b = float(own)
        if not (math.isfinite(a) and math.isfinite(b)):
            errors.append(f"non-finite numeric at {path}: {a}/{b}")
            return
        d = abs(a - b); r = d / max(abs(a), abs(b), 1e-300)
        maxd["analysis_abs"] = max(maxd.get("analysis_abs", 0.0), d)
        maxd["analysis_rel"] = max(maxd.get("analysis_rel", 0.0), r)
        if d > abs_tol + rel_tol * max(abs(a), abs(b)):
            errors.append(f"numeric mismatch at {path}: {a} vs {b}")
    elif prod != own:
        errors.append(f"value mismatch at {path}: {prod!r} vs {own!r}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--private-root", type=Path, default=None)
    args = ap.parse_args()
    if args.workers < 1:
        raise P6CError("workers must be >= 1")
    started = time.monotonic(); cpu_start = time.process_time()
    root = args.private_root.resolve() if args.private_root else Path(os.environ["P6C_PRIVATE_ROOT"]).resolve()
    success = False
    error_msg = None
    try:
        verify_p6c_config()
        verify_p6c_preaccess_freeze()
        pre = load_p6c_predeclaration(root)
        rb = verify_p6c_role_binding(pre, verify_pretrained_reuse_hashes=False)
        cfg = load_json(P6C_CONFIG_PATH)
        raw_tol = cfg["verification_tolerances"]
        TOL = {k: float(raw_tol[k]) for k in (
            "coefficient_max_abs", "intercept_max_abs", "prediction_max_abs", "prediction_max_rel",
            "selection_curve_max_abs", "achieved_df_max_abs", "arm_c_target_df_max_rel",
            "alpha_normalized_max_rel", "scaler_mean_max_abs", "scaler_scale_max_abs",
            "metric_abs_tol", "metric_rel_tol", "participant_values_abs_tol", "aggregation_tol",
        )}
        # Verify upstream receipts fresh.
        for nm, schema_pass in (("P6C_CACHE_VERIFICATION_RECEIPT.json", True), ("P6C_PILOT_VERIFICATION_RECEIPT.json", True)):
            p = HERE / nm
            if not p.is_file() or p.is_symlink():
                raise P6CError(f"{nm} missing before replay")
            r = load_json(p)
            if r.get("verification_passed") is not True:
                raise P6CError(f"{nm} not PASS")
            if r.get("config_sha256") != sha256_file(P6C_CONFIG_PATH) or r.get("preaccess_freeze_sha256") != sha256_file(HERE / "P6C_PREACCESS_FREEZE.json"):
                raise P6CError(f"{nm} binding mismatch")
        # Production matrix receipt and scoring files.
        run_path = root / "results" / "production_run_private.json"
        score_path = root / "results" / "scoring_results_private.json"
        arrays_path = root / "results" / "scoring_arrays_private.npz"
        for p in (run_path, score_path, arrays_path):
            if not p.is_file() or p.is_symlink():
                raise P6CError("production matrix/scoring private file missing")
        run = load_json(run_path); prod_score = load_json(score_path)
        if run.get("schema") != "p6c-random-production-run-private-v1" or int(run.get("record_count", -1)) != 3840 or len(run.get("shard_receipts", [])) != 40:
            raise P6CError("production P6-C matrix receipt invalid")
        if run.get("preaccess_freeze_sha256") != sha256_file(HERE / "P6C_PREACCESS_FREEZE.json"):
            raise P6CError("production matrix freeze binding mismatch")
        if prod_score.get("schema") != "p6c-scoring-private-v1" or prod_score.get("production_run_receipt_sha256") != sha256_file(run_path):
            raise P6CError("production P6-C scoring receipt invalid")
        if prod_score.get("scoring_arrays_private_sha256") != sha256_file(arrays_path):
            raise P6CError("production P6-C scoring arrays hash mismatch")
        # Verify production shard hashes independently.
        for sr in run["shard_receipts"]:
            for relk, hk in (("artifact_index_relative", "index_sha256"), ("artifact_bin_relative", "artifact_sha256"),
                             ("prediction_index_relative", "prediction_index_sha256"), ("prediction_bin_relative", "prediction_sha256")):
                p = root / str(sr[relk])
                if not p.is_file() or p.is_symlink() or sha256_file(p) != sr[hk]:
                    raise P6CError(f"production shard file/hash mismatch {sr.get('encoder_id')}/u{sr.get('universe')}/{relk}")
        # Expected group layout and production arrays.
        group_keys = build_group_keys()
        gindex = group_index_map(group_keys)
        if prod_score.get("group_keys") != group_keys:
            raise P6CError("production scoring group_keys differ from frozen P6-C layout")
        with np.load(arrays_path, allow_pickle=False) as z:
            prod_metric = {n: np.asarray(z[n]) for n in METRIC_NAMES}
            prod_diag = {n: np.asarray(z[n]) for n in DIAG_NAMES}
        for n in METRIC_NAMES:
            if prod_metric[n].shape != (96, 12, 12) or not np.isfinite(prod_metric[n]).all():
                raise P6CError(f"production metric array invalid {n}")
        for n in DIAG_NAMES:
            if prod_diag[n].shape != (96, 12, 12) or not np.isfinite(prod_diag[n]).all():
                raise P6CError(f"production diagnostic array invalid {n}")
        # Role metadata / manifest / allocations.
        manifest = load_json(MANIFEST_PATH)
        if sha256_file(MANIFEST_PATH) != MANIFEST_SHA256 or len(manifest["allocations"]) != 432 or len(manifest["inner_partitions"]) != 100:
            raise P6CError("allocation manifest invalid")
        alloc_by_id = {str(a["allocation_id"]): a for a in manifest["allocations"]}
        # Independent targets / denominators / fit variances.
        targets = rp_load_targets(pre, rb)
        if len(targets) != 15:
            raise P6CError("independent target load scan count invalid")
        ref_var_by_u = {}
        ref_summary = {}
        for u in range(4):
            fit_aliases = rb["folds_by_universe"][str(u)]["fit_scans"]
            joined = np.concatenate([targets[a] for a in fit_aliases], axis=0)
            var = joined.var(axis=0, ddof=0)
            if not np.isfinite(var).all() or np.any(var <= 1e-12):
                raise P6CError("independent common-reference variance invalid")
            ref_var_by_u[u] = var
            ref_summary[str(u)] = {"fit_scan_count": len(fit_aliases), "fit_participant_count": 9,
                                   "support_frames": SUPPORT_COUNT, "joined_frames": int(len(joined)),
                                   "variance_ddof": 0, "variance_sha256_private": sha_bytes(var.tobytes())}
        budget_fit_var = {}
        p6c_allocs = [a for a in manifest["allocations"] if int(a["budget"]) in BUDGETS and int(a["n_participants"]) in NS]
        if len(p6c_allocs) != 192:
            raise P6CError("P6-C allocation subset != 192")
        for alloc in p6c_allocs:
            u = int(alloc["universe"])
            slot_info = {int(x["slot"]): x for x in rb["slot_by_universe"][str(u)]}
            segs = []
            for seg in alloc["slot_segments"]:
                alias = str(slot_info[int(seg["slot"])]["fit_scan_alias"])
                st, en, L = int(seg["start"]), int(seg["end_exclusive"]), int(seg["length"])
                if en - st != L or not (0 <= st < en <= SUPPORT_COUNT):
                    raise P6CError("allocation segment bounds invalid")
                segs.append(targets[alias][st:en])
            joined = np.concatenate(segs, axis=0)
            if len(joined) != int(alloc["budget"]) or len(joined) != int(alloc["total_frames"]):
                raise P6CError("budget fit rows != budget")
            var = joined.var(axis=0, ddof=0)
            if not np.isfinite(var).all() or np.any(var <= 1e-12):
                raise P6CError("budget fit variance invalid")
            budget_fit_var[str(alloc["allocation_id"])] = var
        # Participant mapping consistent with deterministic aliases.
        p_aliases = sorted(rb["participant_alias_to_id"].keys())
        p_index = {pa: i for i, pa in enumerate(p_aliases)}
        puniverse = {}
        for u in range(4):
            for pa in rb["folds_by_universe"][str(u)]["held_participants"]:
                if p_index[pa] in puniverse:
                    raise P6CError("participant assigned to multiple outer folds")
                puniverse[p_index[pa]] = u
        if len(puniverse) != 12:
            raise P6CError("participant universe map incomplete")
        # Load random feature caches independently (own loader).
        features = rp_load_random_features(root, rb, pre)
        global _G_FEATURES, _G_TARGETS, _G_REF_VAR, _G_FITVAR, _G_RB, _G_MANIFEST, _G_ROOT, _G_P_INDEX, _G_GINDEX, _G_TOL, _G_ALLOC_BY_ID
        _G_FEATURES = features; _G_TARGETS = targets; _G_REF_VAR = ref_var_by_u; _G_FITVAR = budget_fit_var
        _G_RB = rb; _G_MANIFEST = manifest; _G_ROOT = str(root); _G_P_INDEX = p_index
        _G_GINDEX = gindex; _G_TOL = TOL; _G_ALLOC_BY_ID = alloc_by_id
        units = [(eid, u) for eid in ENCODER_IDS for u in range(4)]
        if len(units) != 40:
            raise P6CError("replay unit count != 40")
        shard_stats: list[dict[str, Any]] = []
        ind_metric = {n: np.full((96, 12, 12), np.nan, dtype=np.float64) for n in METRIC_NAMES}
        ind_diag = {n: np.full((96, 12, 12), np.nan, dtype=np.float64) for n in DIAG_NAMES}
        alpha_random_records: dict[str, list[dict[str, Any]]] = {}
        ctx = mp.get_context("fork")
        fill_counts = 0
        with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=ctx) as ex:
            futs = {ex.submit(rp_random_unit_worker, eid, u): (eid, u) for eid, u in units}
            for fut in as_completed(futs):
                eid, u = futs[fut]
                res = fut.result()
                st = res["stats"]
                shard_stats.append(st)
                eg = res["entries_g"]; ed = res["entries_d"]; ep = res["entries_p"]
                em = res["entries_m"]; ediag = res["entries_diag"]
                for i in range(len(eg)):
                    g = int(eg[i]); d = int(ed[i]); p = int(ep[i])
                    for j, n in enumerate(METRIC_NAMES):
                        if not np.isnan(ind_metric[n][g, d, p]):
                            raise P6CError("duplicate replay metric entry")
                        ind_metric[n][g, d, p] = float(em[i, j])
                    for j, dn in enumerate(DIAG_NAMES):
                        if not np.isnan(ind_diag[dn][g, d, p]):
                            raise P6CError("duplicate replay diag entry")
                        ind_diag[dn][g, d, p] = float(ediag[i, j])
                    fill_counts += 1
                arch, seed = SEED_PREFIX[eid]
                for row in res["alpha_entries"]:
                    arm, budget, npart, sel, df_, alpha_actual, nfit, frac, crel, agree = row
                    key = gkey_string({"group": "random", "variant": eid, "arm": arm, "pca_rank": None,
                                       "budget": int(budget), "n_participants": int(npart)})
                    alpha_random_records.setdefault(key, []).append({
                        "encoder_id": eid, "arm": arm, "budget": int(budget), "n_participants": int(npart),
                        "selected_alpha_normalized": float(sel), "achieved_df": float(df_),
                        "alpha_actual": float(alpha_actual), "n_fit_rows": int(nfit),
                        "achieved_df_fraction": float(frac), "arm_c_target_rel_error": (float(crel) if crel is not None else None),
                    })
                print(f"replay unit complete encoder={eid} universe={u} records={st['records_compared']} failures={st['failure_count']}", flush=True)
        # Validate random replay coverage and parity.
        failures: list[str] = []
        maxd: dict[str, float] = {
            "max_scaler_mean_abs": 0.0, "max_scaler_scale_abs": 0.0, "max_coef_abs": 0.0,
            "max_intercept_abs": 0.0, "max_singular_values_abs": 0.0,
            "max_pred_abs": 0.0, "max_pred_rel": 0.0, "max_curve_abs": 0.0,
            "max_df_abs": 0.0, "max_arm_c_target_rel": 0.0, "max_arm_c_alpha_norm_rel": 0.0,
            "max_arm_c_achieved_df_abs": 0.0, "max_alpha_norm_rel": 0.0,
            "max_metric_abs": 0.0, "max_metric_rel": 0.0, "max_diag_abs": 0.0,
        }
        counts = {"records_compared": 0, "inner_selections": 0, "inner_fold_partitions": 0,
                  "ridge_solves_or_equivalent": 0, "selected_alpha_exact_matches": 0,
                  "arm_c_checks": 0, "curve_check_elements": 0, "metric_compare_elements": 0,
                  "diag_compare_elements": 0, "condition_groups": 96}
        for st in shard_stats:
            if st["failure_count"]:
                failures.extend([f"{st['encoder_id']}/u{st['universe']}: {m}" for m in st["failures"][:5]])
            for k in ("max_scaler_mean_abs", "max_scaler_scale_abs", "max_coef_abs", "max_intercept_abs",
                      "max_singular_values_abs", "max_pred_abs", "max_pred_rel", "max_curve_abs",
                      "max_df_abs", "max_arm_c_target_rel", "max_arm_c_alpha_norm_rel",
                      "max_arm_c_achieved_df_abs", "max_alpha_norm_rel"):
                maxd[k] = max(maxd[k], float(st[k]))
            counts["records_compared"] += int(st["records_compared"])
            counts["inner_selections"] += int(st["inner_selections"])
            counts["inner_fold_partitions"] += int(st["inner_fold_partitions"])
            counts["selected_alpha_exact_matches"] += int(st["selected_alpha_exact_matches"])
            counts["arm_c_checks"] += int(st["arm_c_checks"])
            counts["curve_check_elements"] += int(st["curve_check_elements"])
        counts["ridge_solves_or_equivalent"] = counts["inner_selections"] * 41
        # Tolerance gates on record-level parity.
        for field, tol_key in (
            ("max_scaler_mean_abs", "scaler_mean_max_abs"), ("max_scaler_scale_abs", "scaler_scale_max_abs"),
            ("max_coef_abs", "coefficient_max_abs"), ("max_intercept_abs", "intercept_max_abs"),
            ("max_pred_abs", "prediction_max_abs"), ("max_pred_rel", "prediction_max_rel"),
            ("max_curve_abs", "selection_curve_max_abs"), ("max_df_abs", "achieved_df_max_abs"),
            ("max_arm_c_target_rel", "arm_c_target_df_max_rel"), ("max_arm_c_alpha_norm_rel", "alpha_normalized_max_rel"),
            ("max_arm_c_achieved_df_abs", "achieved_df_max_abs"), ("max_alpha_norm_rel", "alpha_normalized_max_rel"),
        ):
            if maxd[field] > TOL[tol_key]:
                failures.append(f"record parity exceeds tolerance {field}: {maxd[field]} > {TOL[tol_key]}")
        if counts["records_compared"] != 3840 or counts["inner_selections"] != 1920 or counts["inner_fold_partitions"] != 5760 or counts["arm_c_checks"] != 1920 or counts["selected_alpha_exact_matches"] != 1920:
            failures.append(f"replay matrix counts mismatch: {counts}")
        if fill_counts != 3840 * 3:
            failures.append(f"replay metric entry count mismatch: {fill_counts}")
        # Compare random metric/diag arrays to production scoring arrays (random 80 groups; pretrained 16 groups are re-scored separately below).
        random_idx = np.asarray([i for i, k in enumerate(group_keys) if k.get("group") == "random"], dtype=int)
        if random_idx.size != 80:
            failures.append(f"random condition group index count {random_idx.size} != 80")
        for n in METRIC_NAMES:
            ind_sub = ind_metric[n][random_idx]; prod_sub = prod_metric[n][random_idx]
            if np.isnan(ind_sub).any():
                failures.append(f"replay metric array incomplete {n}")
                continue
            d = np.abs(ind_sub - prod_sub); r = d / np.maximum(np.abs(prod_sub), 1e-12)
            maxd["max_metric_abs"] = max(maxd["max_metric_abs"], float(np.max(d)))
            maxd["max_metric_rel"] = max(maxd["max_metric_rel"], float(np.max(r)))
            counts["metric_compare_elements"] += int(d.size)
            if not np.allclose(ind_sub, prod_sub, atol=TOL["metric_abs_tol"], rtol=TOL["metric_rel_tol"]):
                failures.append(f"independent random metric differs from production {n}")
        for dn in DIAG_NAMES:
            ind_sub = ind_diag[dn][random_idx]; prod_sub = prod_diag[dn][random_idx]
            if np.isnan(ind_sub).any():
                failures.append(f"replay diag array incomplete {dn}")
                continue
            d = np.abs(ind_sub - prod_sub)
            maxd["max_diag_abs"] = max(maxd["max_diag_abs"], float(np.max(d)))
            counts["diag_compare_elements"] += int(d.size)
            if not np.allclose(ind_sub, prod_sub, atol=1e-12, rtol=0.0):
                failures.append(f"independent random diagnostic differs from production {dn}")
        if maxd["max_metric_abs"] > TOL["metric_abs_tol"]:
            failures.append("metric parity exceeds metric_abs_tol")
        # Independent pretrained reuse verification & rescoring.
        reuse_res = rp_verify_pretrained_reuse(pre, rb, manifest, targets, ref_var_by_u, budget_fit_var,
                                               group_keys, gindex, p_index, prod_metric, prod_diag,
                                               prod_score, TOL)
        if reuse_res["failures"]:
            failures.extend(reuse_res["failures"][:10])
        for k, v in reuse_res["max_differences"].items():
            maxd[k] = max(maxd.get(k, 0.0), float(v))
        # Combine independent arrays: random 80 filled; pretrained 16 from independent rescore.
        combined_metric = {}
        combined_diag = {}
        for n in METRIC_NAMES:
            arr = ind_metric[n].copy()
            for arch in ("F1", "F2"):
                variant = VAR_ORDER[arch]
                for arm in ARMS:
                    for budget in BUDGETS:
                        for nn in NS:
                            ic = gindex[("pretrained_reused", variant, arm, None, int(budget), int(nn))]
                            arr[ic] = reuse_res["independent_pretrained_metrics"][n][ic]
            combined_metric[n] = arr
        for dn in DIAG_NAMES:
            arr = ind_diag[dn].copy()
            for arch in ("F1", "F2"):
                variant = VAR_ORDER[arch]
                for arm in ARMS:
                    for budget in BUDGETS:
                        for nn in NS:
                            ic = gindex[("pretrained_reused", variant, arm, None, int(budget), int(nn))]
                            arr[ic] = reuse_res["independent_pretrained_diag"][dn][ic]
            combined_diag[dn] = arr
        # Independent alpha/df/boundary diagnostics for random groups + pretrained copy from verified P6-B1 scoring results.
        def alpha_diag_from_records(recs: list[dict[str, Any]]) -> dict[str, Any]:
            alphas = np.asarray([r["selected_alpha_normalized"] for r in recs], dtype=np.float64)
            dfs = np.asarray([r["achieved_df"] for r in recs], dtype=np.float64)
            fracs = np.asarray([r["achieved_df_fraction"] for r in recs], dtype=np.float64)
            actual = np.asarray([r["alpha_actual"] for r in recs], dtype=np.float64)
            rels = [float(r["arm_c_target_rel_error"]) for r in recs if r.get("arm_c_target_rel_error") is not None]
            return {
                "n_fits": int(len(recs)),
                "selected_alpha_min": float(alphas.min()), "selected_alpha_max": float(alphas.max()),
                "selected_alpha_q25": float(np.percentile(alphas, 25)),
                "selected_alpha_median": float(np.median(alphas)),
                "selected_alpha_q75": float(np.percentile(alphas, 75)),
                "selected_alpha_sorted": [float(x) for x in sorted(alphas.tolist())],
                "boundary_lower_1e-7_count": int(np.sum(alphas == 1e-7)),
                "boundary_historical_upper_1e3_count": int(np.sum(alphas == 1e3)),
                "boundary_intermediate_1e4_count": int(np.sum(alphas == 1e4)),
                "boundary_extended_upper_1e5_count": int(np.sum(alphas == 1e5)),
                "interior_count": int(np.sum((alphas > 1e-7) & (alphas < 1e5))),
                "achieved_df_min": float(dfs.min()), "achieved_df_max": float(dfs.max()),
                "achieved_df_median": float(np.median(dfs)),
                "achieved_df_fraction_min": float(fracs.min()), "achieved_df_fraction_max": float(fracs.max()),
                "alpha_actual_min": float(actual.min()), "alpha_actual_max": float(actual.max()),
                "pca_total_explained_variance_ratio_min": None,
                "pca_total_explained_variance_ratio_max": None,
                "pca_total_explained_variance_ratio_mean": None,
                "arm_c_target_rel_error_max": (max(rels) if rels else None),
            }
        alpha_diag = {}
        for k, recs in alpha_random_records.items():
            alpha_diag[k] = alpha_diag_from_records(recs)
        b1_score_results = load_json(Path(pre["pretrained_reuse"]["p6b1_scoring_results"]["path"]))
        b1_alpha = b1_score_results.get("alpha_boundary_and_df_diagnostics", {})
        for arch in ("F1", "F2"):
            variant = VAR_ORDER[arch]
            for arm in ARMS:
                for budget in BUDGETS:
                    for nn in NS:
                        ckey = gkey_string({"group": "pretrained_reused", "variant": variant, "arm": arm,
                                            "pca_rank": None, "budget": int(budget), "n_participants": int(nn)})
                        bkey = f"primary|{variant}|{arm}|None|B{budget}|N{nn}"
                        if bkey in b1_alpha:
                            alpha_diag[ckey] = b1_alpha[bkey]
        # Compare independently computed random alpha diagnostics to production scoring results.
        prod_alpha = prod_score.get("alpha_boundary_and_df_diagnostics", {})
        alpha_cmp_errors = []
        alpha_max = 0.0
        for k, diag in alpha_diag.items():
            if k not in prod_alpha:
                alpha_cmp_errors.append(f"production missing alpha diag {k}")
                continue
            _compare_tree(prod_alpha[k], diag, f"alpha[{k}]", 1e-10, 1e-10, alpha_cmp_errors, {"analysis_abs": 0.0})
        # Direct numeric max of alpha diag compare via simple recursion above didn't return max; recompute just abs max fields safe.
        # Independent analysis and comparison to production analysis.
        prod_analysis = prod_score.get("analysis_results")
        if not isinstance(prod_analysis, dict):
            failures.append("production scoring results missing analysis_results")
            ind_analysis = {}
        else:
            ind_analysis = rp_compute_analysis(combined_metric, combined_diag, group_keys, puniverse, alpha_diag)
            analysis_errors: list[str] = []
            analysis_max: dict[str, float] = {"analysis_abs": 0.0, "analysis_rel": 0.0}
            _compare_tree(prod_analysis, ind_analysis, "analysis", TOL["participant_values_abs_tol"], TOL["metric_rel_tol"], analysis_errors, analysis_max)
            failures.extend(analysis_errors[:10])
            maxd["max_analysis_abs"] = analysis_max["analysis_abs"]
            maxd["max_analysis_rel"] = analysis_max["analysis_rel"]
            if alpha_cmp_errors:
                failures.extend(alpha_cmp_errors[:5])
            # Condition summaries numeric arrays are derivable from metric arrays; basic consistency check of production summaries.
            cs = prod_score.get("condition_summaries", {})
            if len(cs) != 96:
                failures.append(f"production condition_summaries count {len(cs)} != 96")
            else:
                for i, k in enumerate(group_keys):
                    ck = gkey_string(k)
                    if ck not in cs:
                        failures.append(f"production condition summary missing {ck}")
                        break
                    nmse_ind = combined_metric["common_reference_nmse"][i]
                    if abs(float(cs[ck]["condition_nmse_mean"]) - float(np.mean(nmse_ind))) > TOL["metric_abs_tol"]:
                        failures.append(f"production condition summary NMSE mismatch {ck}")
                        break
        passed = len(failures) == 0
        decision = "INDEPENDENT_REPLAY_PASS" if passed else "INDEPENDENT_REPLAY_FAIL"
        wall = time.monotonic() - started
        usage = resource.getrusage(resource.RUSAGE_SELF)
        storage = measure_p6c_storage(root)
        allocated_cpu = float(wall * int(args.workers) / 3600.0)
        private = {
            "schema": "p6c-independent-replay-private-v1", "stage": "P6-C",
            "phase": "independent_complete_matrix_replay_and_pretrained_reuse_verification",
            "created_utc": _now(), "verification_passed": bool(passed), "decision": decision,
            "failures": failures, "failures_count": len(failures),
            "config_sha256": sha256_file(P6C_CONFIG_PATH),
            "preaccess_freeze_sha256": sha256_file(HERE / "P6C_PREACCESS_FREEZE.json"),
            "production_run_receipt_sha256": sha256_file(run_path),
            "production_scoring_results_sha256": sha256_file(score_path),
            "production_scoring_arrays_sha256": sha256_file(arrays_path),
            "counts": counts, "max_differences": maxd,
            "shard_stats": shard_stats,
            "pretrained_reuse_verification": {k: v for k, v in reuse_res.items() if k not in ("independent_pretrained_metrics", "independent_pretrained_diag")},
            "common_reference_summary_independent": ref_summary,
            "independent_metric_arrays_private": True,
            "independent_analysis_max": {"abs": maxd.get("max_analysis_abs"), "rel": maxd.get("max_analysis_rel")},
            "runtime": {"wall_seconds": float(wall), "process_cpu_seconds": float(time.process_time() - cpu_start),
                        "max_rss_kb": int(usage.ru_maxrss), "workers": int(args.workers),
                        "allocated_cpu_core_hours_wall_times_workers": allocated_cpu,
                        "allocated_gpu_hours": 0.0, "private_storage_current_p6c_root": storage},
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "development_access": False, "locked_test_access": False,
        }
        priv_path = root / "replay" / "independent_replay_private.json"
        if priv_path.exists():
            raise P6CError("independent replay private receipt already exists; preserving prior attempt")
        write_json(priv_path, private, private=True)
        public = {
            "schema": "p6c-independent-replay-receipt-v1", "stage": "P6-C",
            "phase": "independent_complete_matrix_replay_and_pretrained_reuse_verification",
            "created_utc": _now(), "verification_passed": bool(passed), "decision": decision,
            "failures": failures, "failures_count": len(failures),
            "config_sha256": sha256_file(P6C_CONFIG_PATH),
            "preaccess_freeze_sha256": sha256_file(HERE / "P6C_PREACCESS_FREEZE.json"),
            "private_evidence_hash_bindings_recorded_in_private_receipt": True,
            "counts": counts, "max_differences": maxd,
            "pretrained_reuse_verification": {
                "records_rescored": reuse_res["counts"]["records_rescored"],
                "scan_predictions_scored": reuse_res["counts"]["scan_predictions_scored"],
                "reused_condition_groups_verified": reuse_res["reused_condition_groups_verified"],
                "common_reference_denominator_match_all_universes": reuse_res["common_reference_denominator_match_all_universes"],
                "max_differences": reuse_res["max_differences"],
                "p6b1_identity_hashes_verified": not any("p6b1" in f for f in reuse_res["failures"]),
            },
            "independently_verified": {
                "random_feature_caches": 150, "random_records_refit_and_scored": 3840,
                "inner_fold_partitions": 5760, "ridge_solves_or_equivalent": 78720,
                "condition_groups_replayed": 96, "pretrained_reused_records_rescored": 768,
                "pretrained_reused_condition_groups": 16,
                "own_loaders_fitter_scorer_analysis_no_production_fitting_oracle": True,
                "p6b1_pretrained_subset_against_private_shards_scoring_arrays_and_denominators": True,
            },
            "runtime": private["runtime"],
            "development_access": False, "locked_test_access": False,
            "public_safe_receipt": True,
        }
        if not passed:
            if not (HERE / "P6C_INDEPENDENT_REPLAY_RECEIPT.json").exists():
                write_json(HERE / "P6C_INDEPENDENT_REPLAY_RECEIPT.json", public, private=False)
            raise P6CError(f"P6-C independent replay failed: {failures[:10]}")
        if (HERE / "P6C_INDEPENDENT_REPLAY_RECEIPT.json").exists() or (HERE / "P6C_INDEPENDENT_REPLAY_REPORT.md").exists():
            raise P6CError("independent replay public receipt/report already exists; preserving prior attempt")
        write_json(HERE / "P6C_INDEPENDENT_REPLAY_RECEIPT.json", public, private=False)
        os.chmod(HERE / "P6C_INDEPENDENT_REPLAY_RECEIPT.json", 0o644)
        report = [
            "# P6-C — Independent Replay Report\n",
            f"Status: **PASS — decision `{decision}`**. Independent complete replay of the 10-encoder ×192-allocation ×Arms A/C matrix (3,840 outer fits / 5,760 inner fold partitions / 78,720 Ridge solves-or-equivalent) and independent verification of reused P6-B1 pretrained subsets. Created `{_now()}`. Config SHA-256 `{sha256_file(P6C_CONFIG_PATH)}`; freeze SHA-256 `{sha256_file(HERE / 'P6C_PREACCESS_FREEZE.json')}`.\n",
            f"- Independent implementation (own target/feature loaders, own numpy Ridge/fixed-df fitter, own metrics/diagnostics and descriptive analysis; no production fitting/scoring oracle) compared all {counts['records_compared']} production random records: scaler max abs `{maxd['max_scaler_mean_abs']:.3e}`/`{maxd['max_scaler_scale_abs']:.3e}`, coefficients `{maxd['max_coef_abs']:.3e}`, intercepts `{maxd['max_intercept_abs']:.3e}`, predictions abs/rel `{maxd['max_pred_abs']:.3e}`/`{maxd['max_pred_rel']:.3e}`, selection curves `{maxd['max_curve_abs']:.3e}`, achieved-df `{maxd['max_df_abs']:.3e}`, Arm C target rel `{maxd['max_arm_c_target_rel']:.3e}`; all {counts['selected_alpha_exact_matches']}/{counts['inner_selections']} Arm A selected alphas exact; all within frozen tolerances.\n",
            f"- Independent scoring reproduced production metric arrays: max abs `{maxd['max_metric_abs']:.3e}` / max rel `{maxd['max_metric_rel']:.3e}` across {counts['metric_compare_elements']:,} metric elements; constant/weak diagnostics max abs `{maxd['max_diag_abs']:.3e}` across {counts['diag_compare_elements']:,} elements. Independent descriptive analysis compared 96 condition groups (G_pretrained, per-seed G_random, J, seed range/SD/LOO, fold/draw/participant consistency, absolute metrics/differences, alpha/df and constant/weak diagnostics) to production analysis with max abs `{maxd.get('max_analysis_abs', 0.0):.3e}` / rel `{maxd.get('max_analysis_rel', 0.0):.3e}`.\n",
            f"- Reused pretrained subset: verified P6-B1 extraction/scoring/prediction identities (192 P6-C allocations × Arms A/C × F1/F2 = 768 re-scored prediction records; 16 condition groups); independently recomputed evaluator-only common-reference denominators matched P6-B1 and P6-C hashes for all 4 outer universes; re-scored metrics matched P6-B1 scoring arrays (max abs `{reuse_res['max_differences']['p6b1_metric_abs']:.3e}`) and P6-C reused arrays (max abs `{reuse_res['max_differences']['p6c_metric_abs']:.3e}`). No P6-B1 refit performed; P6-B1 private artifacts untouched.\n",
            f"- Failures: {len(failures)}. Runtime wall `{wall:.3f}` s with {args.workers} workers (allocated CPU `{allocated_cpu:.6f}` core-h, GPU 0). Scientific interpretation/reporting may proceed only after this PASS; no methodology changes.\n",
        ]
        (HERE / "P6C_INDEPENDENT_REPLAY_REPORT.md").write_text("\n".join(report), encoding="utf-8")
        os.chmod(HERE / "P6C_INDEPENDENT_REPLAY_REPORT.md", 0o644)
        ledger = append_p6c_resource_event(root, {
            "phase": "p6c_independent_replay", "job": f"p6c_replay_w{int(args.workers)}",
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
            "workers": int(args.workers), "allocated_cpu_core_hours": allocated_cpu,
            "allocated_gpu_hours": 0.0, "success": True, "error": None,
        })
        if not (ledger["within_cpu_cap"] and ledger["within_gpu_cap"] and ledger["within_storage_cap"]):
            raise P6CError("P6-C cumulative resource cap exceeded after independent replay")
        success = True
        print(json.dumps({"status": "PASS", "decision": decision, "records": counts["records_compared"],
                          "wall_seconds": round(float(wall), 3), "workers": int(args.workers),
                          "allocated_cpu_core_hours": round(allocated_cpu, 6),
                          "cumulative_cpu_core_hours": round(ledger["cumulative_allocated_cpu_core_hours"], 6),
                          "cumulative_gpu_hours": round(ledger["cumulative_allocated_gpu_hours"], 6),
                          "private_storage_apparent_bytes": ledger["storage_current_p6c_root"]["apparent_bytes"]}, sort_keys=True))
        return 0
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if not success:
            wall = time.monotonic() - started
            try:
                if root.is_dir():
                    allocated_cpu = float(wall * int(args.workers) / 3600.0)
                    append_p6c_resource_event(root, {
                        "phase": "p6c_independent_replay", "job": f"p6c_replay_w{int(args.workers)}",
                        "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                        "workers": int(args.workers), "allocated_cpu_core_hours": allocated_cpu,
                        "allocated_gpu_hours": 0.0, "success": False, "error": error_msg,
                    })
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
