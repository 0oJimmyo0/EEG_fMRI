#!/usr/bin/env python3
"""Independent complete-matrix replay verifier for full P6-B1.

Implements its own NumPy target loader, cache checks, StandardScaler/PCA/SVD
Ridge fitting, fixed-df inversion, inner selection, prediction, metric,
aggregation, sign-flip/Holm diagnostic and classification logic. It does NOT
import production fitting, production matrix driver or production scoring code
as an oracle. It replays all 84 shards / 20,736 outer fits / 34,992 inner
partition folds and compares against persisted production artifacts/predictions/
scoring results using frozen tolerances; any failure stops with preserved
evidence and decision INDEPENDENT_REPLAY_FAIL_TECHNICAL_INVALID.
"""
# Versioned repair v2 of p6b1_full_replay.py: fixed shard-receipt hash-key lookup
# in replay preflight (tuple unpacking bug caught in pre-execution audit). Protocol/method unchanged.
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import multiprocessing as mp
import os
import resource
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from scipy import stats as scipy_stats

from p6b1_full_common import (
    ALL_VARIANTS,
    BRIDGE_VARIANTS,
    EXPECTED_COUNTS,
    FULL_CONFIG_PATH,
    GLOBAL_VARIANTS,
    HERE,
    MANIFEST_PATH,
    PRIMARY_VARIANTS,
    SUPPORT_COUNT,
    SUPPORT_START,
    SUPPORT_STOP,
    TASK_BY_ID,
    TASK_SPECS,
    append_full_resource_event,
    load_full_predeclaration,
    load_json,
    measure_private_storage,
    sha256_file,
    verify_full_config,
    verify_full_preaccess_freeze,
    verify_full_role_binding,
    write_json,
)

ALPHAS_EXT = [1e-07, 1e-06, 1e-05, 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0]
ALPHAS_HIST = ALPHAS_EXT[:11]
METRIC_NAMES = ["common_reference_nmse", "raw_mse", "pearson_r", "r2_eval", "bias",
                "prediction_variance", "target_variance", "budget_local_nmse",
                "B2_var", "A2_var", "U_var", "S2_var", "R_var"]
ROI_DIGEST = "4dfb892b76d3564ae72f39788dfc2d59d0952a3336ffc0089c94cd51664ea443"


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ============================ independent target/cache loaders ============================
def rp_load_targets(predecl: Mapping[str, Any], rb: Mapping[str, Any]) -> dict[str, np.ndarray]:
    import pandas as pd

    data_root = Path(os.environ["NEUROBOLT_DATA"]).resolve()
    meta = load_json(predecl["release_metadata"]["path"])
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
        if not isinstance(frame, pd.DataFrame) or list(frame.columns).count("global signal clean") != 1 or list(frame.columns).count("global signal raw") != 1 or len(frame.columns) != 66:
            raise RuntimeError("target columns invalid")
        roi = frame.drop(columns=["global signal clean", "global signal raw"])
        cols = [str(c) for c in roi.columns]
        if len(cols) != 64 or len(set(cols)) != 64:
            raise RuntimeError("target ROI count invalid")
        if hashlib.sha256(json.dumps(cols, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest() != ROI_DIGEST:
            raise RuntimeError("target ROI digest mismatch")
        if len(frame) != 575:
            raise RuntimeError("target row count invalid")
        arr = roi.iloc[41:542].to_numpy(dtype=np.float64)
        if arr.shape != (SUPPORT_COUNT, 64) or not np.isfinite(arr).all():
            raise RuntimeError("support target shape/finiteness invalid")
        out[alias] = arr
    return out


def rp_load_features(root: Path, rb: Mapping[str, Any]) -> dict[str, dict[str, np.ndarray]]:
    feat_root = root / "full" / "features"
    out: dict[str, dict[str, np.ndarray]] = {}
    for alias in rb["all_scan_aliases"]:
        d = feat_root / alias
        if not d.is_dir() or d.is_symlink():
            raise RuntimeError("feature cache directory missing/symlink")
        npz_files = sorted(d.glob("*.npz"))
        if len(npz_files) != 4:
            raise RuntimeError("feature cache partial file count invalid")
        merged: dict[str, np.ndarray] = {}
        jobs = set()
        for p in npz_files:
            if p.is_symlink():
                raise RuntimeError("feature cache symlink rejected")
            meta_p = p.with_suffix(".meta.json")
            if not meta_p.is_file() or meta_p.is_symlink():
                raise RuntimeError("feature cache metadata missing")
            m = load_json(meta_p)
            if m.get("schema") != "p6b1-full-feature-partial-v1" or m.get("alias") != alias or m.get("job") not in {"conventional", "f1f2", "m1", "m2"}:
                raise RuntimeError("feature cache metadata schema invalid")
            if m.get("job") in jobs:
                raise RuntimeError("duplicate feature cache job")
            jobs.add(m["job"])
            if m.get("bytes") != p.stat().st_size or m.get("sha256") != sha256_file(p):
                raise RuntimeError("feature cache hash mismatch")
            if m.get("target_source_opened") is not False:
                raise RuntimeError("extraction target-free flag violated")
            with np.load(p, allow_pickle=False) as z:
                if "support_frames" not in z.files or not np.array_equal(z["support_frames"], np.arange(SUPPORT_START, SUPPORT_STOP + 1, dtype=np.int64)):
                    raise RuntimeError("feature support_frames invalid")
                keys = sorted(k for k in z.files if k != "support_frames")
                if keys != sorted(m.get("variant_keys", [])):
                    raise RuntimeError("feature metadata variant_keys mismatch")
                for k in keys:
                    if k not in ALL_VARIANTS or k in merged:
                        raise RuntimeError("feature key unknown/duplicate")
                    a = np.asarray(z[k])
                    if a.shape != (SUPPORT_COUNT, ALL_VARIANTS[k][2]) or a.dtype != np.float32 or not np.isfinite(a).all():
                        raise RuntimeError(f"feature array contract invalid {alias}/{k}")
                    merged[k] = a
        if jobs != {"conventional", "f1f2", "m1", "m2"} or set(merged) != set(ALL_VARIANTS):
            raise RuntimeError("feature cache incomplete for scan alias")
        out[alias] = merged
    return out


# ============================ independent fitting math ============================
def rp_prepare(X: np.ndarray, Y: np.ndarray, pca_rank: int | None = None) -> dict[str, Any]:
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
    pca_info = None
    if pca_rank is not None:
        K = int(pca_rank); cap = min(n - 1, d)
        if K < 1 or K > cap:
            raise RuntimeError("PCA rank outside centered train cap")
        pmean = Z.mean(axis=0); Zc = Z - pmean[None, :]
        _, s_pca, vt_pca = np.linalg.svd(Zc, full_matrices=False)
        comps = vt_pca[:K].copy()
        for row in range(K):
            j = int(np.argmax(np.abs(comps[row])))
            if comps[row, j] < 0:
                comps[row] *= -1.0
        tv = float(np.sum(s_pca * s_pca))
        expl = (s_pca[:K] ** 2) / tv if tv > 0 else np.zeros(K, dtype=np.float64)
        design = Zc @ comps.T
        pca_info = {"pca_mean": pmean, "components": comps, "explained_variance_ratio": expl,
                    "total_explained_variance_ratio": float(np.sum(expl)),
                    "rank_cap": int(cap), "n_components": int(K)}
    else:
        design = Z
    design_mean = design.mean(axis=0); target_mean = Y.mean(axis=0)
    design_c = design - design_mean[None, :]; target_c = Y - target_mean[None, :]
    U, singular, vt = np.linalg.svd(design_c, full_matrices=False)
    projection = U.T @ target_c
    if not (np.isfinite(singular).all() and np.isfinite(projection).all()):
        raise RuntimeError("non-finite SVD state")
    return {
        "feature_mean": fmean, "feature_scale": fscale, "zero_variance_columns": zvar,
        "pca": pca_info, "design_mean": design_mean, "target_mean": target_mean,
        "singular_values": singular, "vt": vt, "projection": projection,
        "n_train": int(n), "n_features": int(d),
        "design_dimension": int(design.shape[1]), "rank": int(np.sum(singular > 0.0)),
    }


def rp_params(state: Mapping[str, Any], alpha_actual: float) -> dict[str, np.ndarray]:
    t = float(alpha_actual)
    if not np.isfinite(t) or t <= 0:
        raise RuntimeError("invalid alpha_actual")
    s = np.asarray(state["singular_values"], dtype=np.float64)
    factors = s / (s * s + t)
    beta = np.asarray(state["vt"], dtype=np.float64).T @ (
        factors[:, None] * np.asarray(state["projection"], dtype=np.float64)
    )
    inter = np.asarray(state["target_mean"], dtype=np.float64) - np.asarray(state["design_mean"], dtype=np.float64) @ beta
    if not (np.isfinite(beta).all() and np.isfinite(inter).all()):
        raise RuntimeError("non-finite Ridge parameters")
    return {"coef": beta, "intercept": inter, "alpha_actual": t}


def rp_predict(state: Mapping[str, Any], params: Mapping[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if not np.isfinite(X).all():
        raise RuntimeError("non-finite prediction input")
    Z = (X - state["feature_mean"][None, :]) / state["feature_scale"][None, :]
    pca = state.get("pca")
    if pca is not None:
        Z = (Z - pca["pca_mean"][None, :]) @ pca["components"].T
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
    for _ in range(iterations):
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


def rp_inner_select(segments: Mapping[int, Mapping[str, Any]], folds: list[Mapping[str, Any]], budget: int,
                    pca_rank: int | None) -> dict[str, Any]:
    if len(folds) != 3:
        raise RuntimeError("inner selection requires three folds")
    per_alpha: dict[float, list[float]] = {a: [] for a in ALPHAS_EXT}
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
        state = rp_prepare(Xf, Yf, pca_rank)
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
            "inner_fold_best_agrees_fraction": agreement, "tie_rule": "exact floating-point equality selects lowest numeric normalized alpha"}


def rp_metrics(P: np.ndarray, Y: np.ndarray, ref: np.ndarray, fitv: np.ndarray) -> tuple[dict[str, float], np.ndarray]:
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
    return out, nmse_roi


# ============================ independent aggregation ============================
def rp_summ(v: Any) -> dict[str, Any]:
    arr = np.asarray(v, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "sd_population": float(np.std(arr, ddof=0)),
        "sd_sample": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "median": float(np.median(arr)),
        "min": float(np.min(arr)), "max": float(np.max(arr)),
        "negative_count": int(np.sum(arr < 0.0)), "n": int(len(arr)),
        "sorted_anonymized_values": [float(x) for x in sorted(arr.tolist())],
    }


def rp_paired_t(values: np.ndarray) -> dict[str, Any]:
    v = np.asarray(values, dtype=np.float64); n = len(v)
    mean = float(v.mean()); sd = float(v.std(ddof=1)); se = sd / math.sqrt(n)
    crit = float(scipy_stats.t.ppf(0.975, df=n - 1))
    return {"n": int(n), "mean": mean, "sd_sample": sd, "se": se,
            "ci95": [mean - crit * se, mean + crit * se], "df": int(n - 1),
            "assumption_caveat": "normal iid participant assumption; descriptive only"}


def rp_bootstrap(values: np.ndarray) -> dict[str, Any]:
    v = np.asarray(values, dtype=np.float64); rng = np.random.default_rng(20261222)
    idx = rng.integers(0, len(v), size=(10000, len(v)))
    means = v[idx].mean(axis=1)
    return {"n_participants": int(len(v)), "n_resamples": 10000, "seed": 20261222,
            "ci95_percentile": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
            "descriptive_only": True}


def rp_build_contracts(manifest: Mapping[str, Any], rb: Mapping[str, Any]) -> tuple[list[tuple], dict[tuple, int], dict[str, int], dict[int, int]]:
    expected = set()
    for spec in TASK_SPECS:
        group = spec["group"]; variant = spec["variant"]
        for alloc in manifest["allocations"]:
            for arm in spec["arms"]:
                if group == "pca":
                    for rank in spec["pca_ranks"]:
                        expected.add((group, variant, arm, int(rank), int(alloc["budget"]), int(alloc["n_participants"])))
                else:
                    expected.add((group, variant, arm, None, int(alloc["budget"]), int(alloc["n_participants"])))
    keys = sorted(expected, key=lambda k: (k[0], k[1], k[2], -1 if k[3] is None else k[3], k[4], k[5]))
    if len(keys) != 432:
        raise RuntimeError("expected 432 condition groups")
    gindex = {k: i for i, k in enumerate(keys)}
    p_aliases = sorted(rb["participant_alias_to_id"].keys())
    pindex = {pa: i for i, pa in enumerate(p_aliases)}
    puniverse: dict[int, int] = {}
    for u in range(4):
        for pa in rb["folds_by_universe"][str(u)]["held_participants"]:
            if pindex[pa] in puniverse:
                raise RuntimeError("duplicate outer-held participant")
            puniverse[pindex[pa]] = u
    if len(puniverse) != 12:
        raise RuntimeError("participant universe map incomplete")
    return keys, gindex, pindex, puniverse


def rp_contrasts(mi: np.ndarray, roi_arrays: np.ndarray, gindex: Mapping[tuple, int], puniverse: Mapping[int, int]) -> dict[str, Any]:
    # mi shape (432 groups, 13 metrics, 12 draws, 12 participants)
    nmse = mi[:, 0, :, :]
    out: dict[str, Any] = {}
    def one(group: str, variant_ref: str, variant_target: str, arm: str, pca_rank: int | None,
            budget: int, n_first: int, n_second: int, ref_family: str, target_family: str) -> dict[str, Any]:
        ia_ref = gindex[(group, variant_ref, arm, pca_rank, int(budget), int(n_first))]
        ib_ref = gindex[(group, variant_ref, arm, pca_rank, int(budget), int(n_second))]
        ia_tar = gindex[(group, variant_target, arm, pca_rank, int(budget), int(n_first))]
        ib_tar = gindex[(group, variant_target, arm, pca_rank, int(budget), int(n_second))]
        ref_a = nmse[ia_ref].mean(axis=0); ref_b = nmse[ib_ref].mean(axis=0)
        tar_a = nmse[ia_tar].mean(axis=0); tar_b = nmse[ib_tar].mean(axis=0)
        G_ref = ref_a - ref_b; G_tar = tar_a - tar_b; I = G_tar - G_ref
        I_draw = [float(np.mean(nmse[ia_tar, d] - nmse[ib_tar, d]) - np.mean(nmse[ia_ref, d] - nmse[ib_ref, d])) for d in range(12)]
        Gt_draw = [float(np.mean(nmse[ia_tar, d] - nmse[ib_tar, d])) for d in range(12)]
        Gr_draw = [float(np.mean(nmse[ia_ref, d] - nmse[ib_ref, d])) for d in range(12)]
        folds = [float(np.mean([I[p] for p, uu in puniverse.items() if uu == u])) for u in range(4)]
        loo = [float(np.mean(np.delete(I, i))) for i in range(12)]
        roia = roi_arrays[ia_tar].mean(axis=2); roib = roi_arrays[ib_tar].mean(axis=2)
        roica = roi_arrays[ia_ref].mean(axis=2); roicb = roi_arrays[ib_ref].mean(axis=2)
        I_roi = ((roia - roib) - (roica - roicb)).mean(axis=1)
        return {
            "group": group, "variant_ref": variant_ref, "variant_target": variant_target,
            "ref_family": ref_family, "target_family": target_family,
            "arm": arm, "pca_rank": pca_rank, "budget": int(budget),
            "N_first": int(n_first), "N_second": int(n_second),
            "G_target": rp_summ(G_tar), "G_ref_C1": rp_summ(G_ref), "I": rp_summ(I),
            "I_fold_means_outer_u0_to_u3": folds,
            "I_fold_mean_range": [float(min(folds)), float(max(folds))],
            "I_per_draw_values": I_draw,
            "I_per_draw_range": [float(min(I_draw)), float(max(I_draw))],
            "I_per_draw_median": float(np.median(I_draw)),
            "I_per_draw_sd_sample": float(np.std(I_draw, ddof=1)),
            "G_target_per_draw_values": Gt_draw, "G_ref_C1_per_draw_values": Gr_draw,
            "leave_one_participant_out_means_sorted": [float(x) for x in sorted(loo)],
            "leave_one_participant_out_mean_range": [float(min(loo)), float(max(loo))],
            "paired_t_ci95": rp_paired_t(I),
            "participant_bootstrap_ci95": rp_bootstrap(I),
            "condition_NMSE_means": {
                "ref_N_first": float(nmse[ia_ref].mean()), "ref_N_second": float(nmse[ib_ref].mean()),
                "target_N_first": float(nmse[ia_tar].mean()), "target_N_second": float(nmse[ib_tar].mean()),
            },
            "I_per_roi_summary": {
                "mean": float(I_roi.mean()), "sd_population": float(I_roi.std(ddof=0)),
                "median": float(np.median(I_roi)), "min": float(I_roi.min()), "max": float(I_roi.max()),
                "negative_count": int(np.sum(I_roi < 0.0)), "n_rois": 64,
                "sorted_anonymized_values": [float(x) for x in sorted(I_roi.tolist())],
            },
        }
    for arm in ("A", "H", "C"):
        for r in ("C2", "F1", "F2", "M1", "M2"):
            r_var = next(k for k, v in PRIMARY_VARIANTS.items() if v[0] == r)
            for b in (1440, 720, 360):
                out[f"primary|{r}|{arm}|B{b}"] = one("primary", "C1_ordered", r_var, arm, None, b, 3, 9, "C1", r)
        for r in ("C2", "F1", "F2", "M1", "M2"):
            r_var = next(k for k, v in PRIMARY_VARIANTS.items() if v[0] == r)
            for b in (1440, 720, 360):
                for na, nb in ((3, 6), (6, 9)):
                    out[f"primary_Npair|{r}|{arm}|B{b}|N{na}-{nb}"] = one("primary", "C1_ordered", r_var, arm, None, b, na, nb, "C1", r)
    for rank in (64, 128):
        for r in ("C2", "F1", "F2", "M1", "M2"):
            r_var = next(k for k, v in PRIMARY_VARIANTS.items() if v[0] == r)
            for b in (1440, 720, 360):
                out[f"pca{rank}|{r}|A|B{b}"] = one("pca", "C1_ordered", r_var, "A", rank, b, 3, 9, "C1", r)
    for arm in ("A", "C"):
        for r in ("C2", "F1", "F2", "M1"):
            r_var = next(k for k, v in GLOBAL_VARIANTS.items() if v[0] == r)
            for b in (1440, 720, 360):
                out[f"global|{r}|{arm}|B{b}"] = one("global", "C1_global", r_var, arm, None, b, 3, 9, "C1", r)
        for r in ("C2", "F1", "F2"):
            r_var = next(k for k, v in BRIDGE_VARIANTS.items() if v[0] == r)
            for b in (1440, 720, 360):
                out[f"bridge26|{r}|{arm}|B{b}"] = one("bridge26", "C1_bridge26", r_var, arm, None, b, 3, 9, "C1", r)
    return out


def rp_signflip_holm(interactions: Mapping[str, list[float]]) -> dict[str, Any]:
    names = sorted(interactions)
    if len(names) != 10:
        raise RuntimeError("expected 10 primary contrasts")
    signs = np.array([[1.0 if (mask >> j) & 1 else -1.0 for j in range(12)] for mask in range(4096)], dtype=np.float64)
    raw = []
    for name in names:
        vals = np.asarray(interactions[name], dtype=np.float64)
        if vals.shape != (12,) or not np.isfinite(vals).all():
            raise RuntimeError("invalid sign-flip interaction vector")
        obs = float(vals.mean())
        flipped = signs @ vals / 12.0
        tol = 1e-12 * max(1.0, abs(obs))
        cle = int(np.sum(flipped <= obs + tol))
        cge = int(np.sum(np.abs(flipped) >= abs(obs) - tol))
        raw.append((name, obs, cle / 4096.0, cge / 4096.0, cle, cge))
    m = len(raw)
    order = sorted(range(m), key=lambda i: (raw[i][2], raw[i][0]))
    adj = [0.0] * m
    run = 0.0
    for rank_idx, idx in enumerate(order):
        run = max(run, min(1.0, (m - rank_idx) * raw[idx][2]))
        adj[idx] = run
    rows = []
    for i, (name, obs, p1, p2, cle, cge) in enumerate(raw):
        rows.append({
            "contrast_id": name, "observed_mean": obs,
            "one_sided_signflip_p_arithmetic": p1, "two_sided_signflip_p_arithmetic": p2,
            "one_sided_extreme_count_of_4096": cle, "two_sided_extreme_count_of_4096": cge,
            "holm_stepdown_value_arithmetic": adj[i],
        })
    return {
        "role": "assumption-conditional exploratory diagnostics only",
        "not_a_significance_or_fwer_gate": True,
        "used_for_supported_classification": False,
        "used_for_progression": False,
        "confirmatory_or_fwer_claim_permitted": False,
        "n_sign_assignments": 4096,
        "alpha_reported_only_for_diagnostic_ordering": 0.05,
        "rows": rows,
    }


def rp_classify(I1440: float, I720: float, parts: list[float], folds: list[float]) -> dict[str, Any]:
    neg = int(sum(1 for x in parts if x < 0.0))
    criteria = {
        "c1_I_B1440_le_minus_0.01": bool(I1440 <= -0.01),
        "c2_I_B720_lt_0": bool(I720 < 0.0),
        "c3_negative_participants_B1440_ge_9_of_12": bool(neg >= 9),
        "c4_all_four_outer_fold_mean_B1440_negative": bool(all(x < 0.0 for x in folds)),
        "c5_no_technical_invalidation": True,
    }
    supported = all(criteria.values())
    return {"label": "DISCOVERY_COHORT_SUPPORTED_EXPLORATORY" if supported else "NOT_DISCOVERY_COHORT_SUPPORTED_EXPLORATORY",
            "supported": bool(supported), "criteria": criteria, "negative_participant_count_B1440": neg,
            "I_1440": float(I1440), "I_720": float(I720)}


# ============================ worker globals / shard replay ============================
_G_FEATURES: dict[str, dict[str, np.ndarray]] = {}
_G_TARGETS: dict[str, np.ndarray] = {}
_G_REF_VAR: dict[int, np.ndarray] = {}
_G_FITVAR: dict[str, np.ndarray] = {}
_G_RB: dict[str, Any] = {}
_G_MANIFEST: dict[str, Any] = {}
_G_ROOT: str = ""
_G_P_INDEX: dict[str, int] = {}
_G_GROUP_INDEX: dict[tuple, int] = {}
_G_GROUP_KEYS: list[tuple] = []
_G_TOL: dict[str, float] = {}


def _view_bytes(buf: np.memmap, entry: Mapping[str, Any]) -> np.ndarray:
    dtype = np.dtype(entry["dtype"]); shape = tuple(int(x) for x in entry["shape"])
    off = int(entry["offset"]); nb = int(entry["nbytes"])
    if off < 0 or nb <= 0 or off + nb > buf.shape[0] or int(np.prod(shape)) * dtype.itemsize != nb:
        raise RuntimeError("invalid production array view")
    return np.frombuffer(buf[off:off + nb], dtype=dtype, count=int(np.prod(shape))).reshape(shape)


def rp_unit_worker(task_id: str, universe: int) -> dict[str, Any]:
    spec = TASK_BY_ID[task_id]; variant = spec["variant"]; group = spec["group"]
    base_family = ALL_VARIANTS[variant][0]
    root = Path(_G_ROOT); aliases = _G_RB["all_scan_aliases"]
    var_feat = {a: _G_FEATURES[a][variant] for a in aliases}
    holds = _G_RB["folds_by_universe"][str(universe)]
    held_aliases = list(holds["held_scans"])
    held_participants = set(holds["held_participants"])
    fit_participants = set(holds["fit_participants"])
    slots_all = _G_RB["slot_by_universe"][str(universe)]
    slot_map = {int(si["slot"]): str(si["fit_scan_alias"]) for si in slots_all}
    fit_targets_u: dict[str, np.ndarray] = {}
    for pa in fit_participants:
        first = _G_RB["participant_alias_to_scans"][pa][0]
        if first not in _G_TARGETS:
            raise RuntimeError("missing fit target for universe")
        fit_targets_u[first] = _G_TARGETS[first]
    if len(fit_targets_u) != 9 or set(fit_targets_u) & set(held_aliases):
        raise RuntimeError("outer-fit target isolation invalid")
    aidx_path = root / "full" / "artifacts" / task_id / f"u{universe}.index.json"
    abin_path = root / "full" / "artifacts" / task_id / f"u{universe}.bin"
    pidx_path = root / "full" / "predictions" / task_id / f"u{universe}.index.json"
    pbin_path = root / "full" / "predictions" / task_id / f"u{universe}.bin"
    aidx = load_json(aidx_path); pidx = load_json(pidx_path)
    if aidx.get("schema") != "p6b1-full-artifact-shard-index-v1" or pidx.get("schema") != "p6b1-full-prediction-shard-index-v1":
        raise RuntimeError("production shard index schema invalid")
    if aidx.get("task_id") != task_id or int(aidx.get("universe", -1)) != universe or pidx.get("task_id") != task_id or int(pidx.get("universe", -1)) != universe:
        raise RuntimeError("production shard identity mismatch")
    if len(aidx["records"]) != int(pidx["record_count"]):
        raise RuntimeError("production shard record counts differ")
    prod_map: dict[tuple, tuple[int, dict[str, Any]]] = {}
    for ridx, rec in enumerate(aidx["records"]):
        k = (str(rec.get("allocation_id")), str(rec.get("arm")), rec.get("pca_rank"))
        if k in prod_map:
            raise RuntimeError("duplicate production record key")
        prod_map[k] = (ridx, rec)
    abuf = np.memmap(abin_path, dtype=np.uint8, mode="r")
    pbuf = np.memmap(pbin_path, dtype=np.uint8, mode="r")
    stats: dict[str, Any] = {
        "task_id": task_id, "universe": universe, "records_compared": 0,
        "selected_alpha_matches": 0, "arm_c_checks": 0, "pca_checks": 0,
        "curve_check_elements": 0, "curve_check_records": 0,
        "max_scaler_mean_abs": 0.0, "max_scaler_scale_abs": 0.0,
        "max_coef_abs": 0.0, "max_intercept_abs": 0.0,
        "max_singular_values_abs": 0.0,
        "max_pred_abs": 0.0, "max_pred_rel": 0.0,
        "max_curve_abs": 0.0, "max_df_abs": 0.0, "max_arm_c_target_rel": 0.0,
        "max_arm_c_alpha_norm_rel": 0.0, "max_arm_c_achieved_df_abs": 0.0,
        "max_alpha_norm_rel": 0.0, "max_pca_explained_abs": 0.0,
        "max_pca_component_abs": 0.0, "max_pca_mean_abs": 0.0, "max_pca_pred_abs": 0.0,
        "max_meta_identity_errors": 0, "failure_count": 0, "failures": [],
    }
    def fail(msg: str) -> None:
        stats["failure_count"] += 1
        if len(stats["failures"]) < 40:
            stats["failures"].append(msg)
    entries_g: list[int] = []; entries_d: list[int] = []; entries_p: list[int] = []
    entries_m: list[list[float]] = []; entries_roi: list[list[float]] = []
    alpha_entries: list[list[Any]] = []
    allocs = sorted([a for a in _G_MANIFEST["allocations"] if int(a["universe"]) == int(universe)], key=lambda a: a["allocation_id"])
    if len(allocs) != 108:
        raise RuntimeError("expected 108 allocations per universe")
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
            pa = _G_RB["scan_alias_to_participant_alias"][slot_to_alias[s]]
            if pa not in fit_participants or _G_RB["participant_alias_to_scans"][pa][0] != slot_to_alias[s]:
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
        segments: dict[int, dict[str, Any]] = {}
        total = 0
        for slot in alloc_slots:
            alias = slot_to_alias[slot]
            seg = seg_by_slot[slot]
            st, en, L = int(seg["start"]), int(seg["end_exclusive"]), int(seg["length"])
            if not (0 <= st < en <= SUPPORT_COUNT) or en - st != L or L != int(alloc["frames_per_participant"]) or L < 1:
                fail("allocation segment bounds invalid")
            if alias not in fit_targets_u:
                fail("allocation alias absent from universe fit target mapping")
                continue
            x = var_feat[alias][st:en].astype(np.float64, copy=False)
            y = fit_targets_u[alias][st:en].astype(np.float64, copy=False)
            if x.shape != (L, ALL_VARIANTS[variant][2]) or y.shape != (L, 64) or not (np.isfinite(x).all() and np.isfinite(y).all()):
                fail("allocation segment shape/finiteness invalid")
            segments[slot] = {"x": x, "y": y, "length": L}
            total += L
        if total != budget or total != int(alloc["total_frames"]):
            fail("allocation total frames != budget")
        fit_scan_aliases = sorted(slot_to_alias[s] for s in alloc_slots)
        # Build independent own arm reconstructions for this allocation/task.
        own_arms: list[dict[str, Any]] = []
        if group == "pca":
            for K in spec["pca_ranks"]:
                inner = rp_inner_select(segments, folds, budget, int(K))
                sel = float(inner["selected_alpha_normalized"])
                Xo = np.concatenate([segments[s]["x"] for s in sorted(segments)], axis=0)
                Yo = np.concatenate([segments[s]["y"] for s in sorted(segments)], axis=0)
                st_o = rp_prepare(Xo, Yo, int(K))
                params = rp_params(st_o, sel * st_o["n_train"])
                own_arms.append({"arm": "A", "rank": int(K), "sel": sel, "selA": sel, "selH": None,
                                 "selected_alpha_norm": sel, "alpha_actual": sel * st_o["n_train"],
                                 "achieved_df": rp_df(st_o["singular_values"], sel * st_o["n_train"]),
                                 "state": st_o, "params": params, "curve_ext": inner["curve"],
                                 "curve_hist": None, "arm_c_map": None,
                                 "agreement": inner["inner_fold_best_agrees_fraction"], "tie_rule": inner["tie_rule"],
                                 "pca_rank": int(K)})
        else:
            inner = rp_inner_select(segments, folds, budget, None)
            selA = float(inner["selected_alpha_normalized"]); curveA = inner["curve"]
            hist_curve = {float(a): float(curveA[float(a)]) for a in ALPHAS_HIST}
            selH = min(ALPHAS_HIST, key=lambda a: (hist_curve[float(a)], float(a)))
            Xo = np.concatenate([segments[s]["x"] for s in sorted(segments)], axis=0)
            Yo = np.concatenate([segments[s]["y"] for s in sorted(segments)], axis=0)
            st_o = rp_prepare(Xo, Yo, None)
            for arm in spec["arms"]:
                if arm == "A":
                    own_arms.append({"arm": "A", "rank": None, "sel": selA, "selA": selA,
                                     "selH": (float(selH) if "H" in spec["arms"] else None),
                                     "selected_alpha_norm": selA, "alpha_actual": selA * st_o["n_train"],
                                     "achieved_df": rp_df(st_o["singular_values"], selA * st_o["n_train"]),
                                     "state": st_o, "params": rp_params(st_o, selA * st_o["n_train"]),
                                     "curve_ext": curveA, "curve_hist": hist_curve if "H" in spec["arms"] else None,
                                     "arm_c_map": None, "agreement": inner["inner_fold_best_agrees_fraction"],
                                     "tie_rule": inner["tie_rule"], "pca_rank": None})
                elif arm == "H":
                    own_arms.append({"arm": "H", "rank": None, "sel": float(selH), "selA": selA, "selH": float(selH),
                                     "selected_alpha_norm": float(selH), "alpha_actual": float(selH) * st_o["n_train"],
                                     "achieved_df": rp_df(st_o["singular_values"], float(selH) * st_o["n_train"]),
                                     "state": st_o, "params": rp_params(st_o, float(selH) * st_o["n_train"]),
                                     "curve_ext": curveA, "curve_hist": hist_curve,
                                     "arm_c_map": None, "agreement": inner["inner_fold_best_agrees_fraction"],
                                     "tie_rule": inner["tie_rule"], "pca_rank": None})
                elif arm == "C":
                    mp_ = rp_bisect_fixed_df(st_o["singular_values"], st_o["n_train"], 0.01)
                    own_arms.append({"arm": "C", "rank": None,
                                     "selA": selA, "selH": (float(selH) if "H" in spec["arms"] else None),
                                     "selected_alpha_norm": float(mp_["alpha_normalized"]),
                                     "alpha_actual": float(mp_["alpha_actual"]),
                                     "achieved_df": float(mp_["achieved_df"]),
                                     "state": st_o, "params": rp_params(st_o, float(mp_["alpha_actual"])),
                                     "curve_ext": curveA,
                                     "curve_hist": hist_curve if "H" in spec["arms"] else None,
                                     "arm_c_map": mp_, "agreement": inner["inner_fold_best_agrees_fraction"],
                                     "tie_rule": inner["tie_rule"], "pca_rank": None})
                else:
                    fail("unexpected arm in task spec")
        for own in own_arms:
            arm = own["arm"]; pca_rank = own["pca_rank"]; state = own["state"]
            key = (aid, arm, pca_rank)
            expected_keys.add(key)
            if key not in prod_map:
                fail(f"missing production record {aid}/{arm}/{pca_rank}")
                continue
            ridx, rec = prod_map[key]
            if (int(rec.get("universe", -1)) != universe or int(rec.get("draw", -1)) != draw
                    or int(rec.get("budget", -1)) != budget or int(rec.get("n_participants", -1)) != npart
                    or str(rec.get("inner_partition_key")) != inner_key
                    or int(rec.get("frames_per_participant", -1)) != int(alloc["frames_per_participant"])
                    or rec.get("variant") != variant or rec.get("group") != group or rec.get("base_family") != base_family
                    or rec.get("arm") != arm or rec.get("pca_rank") != pca_rank
                    or list(rec.get("held_scan_aliases", [])) != held_aliases
                    or list(rec.get("fit_scan_aliases", [])) != fit_scan_aliases
                    or int(rec.get("n_fit_rows", -1)) != state["n_train"]
                    or int(rec.get("n_features", -1)) != state["n_features"]
                    or int(rec.get("design_dimension", -1)) != state["design_dimension"]
                    or int(rec.get("rank", -1)) != state["rank"]
                    or int(rec.get("feature_zero_variance_count", -1)) != int(np.sum(state["zero_variance_columns"]))):
                stats["max_meta_identity_errors"] += 1; fail(f"production meta identity mismatch {aid}/{arm}/{pca_rank}")
            # Artifact arrays
            aa = rec.get("artifact_arrays", {})
            req = {"feature_mean", "feature_scale", "singular_values", "coef", "intercept"}
            if group == "pca":
                req |= {"pca_mean", "pca_components", "pca_explained_variance_ratio"}
            if set(aa) != req:
                fail(f"production artifact array set mismatch {aid}/{arm}/{pca_rank}")
                continue
            pm = _view_bytes(abuf, aa["feature_mean"]); ps = _view_bytes(abuf, aa["feature_scale"])
            psv = _view_bytes(abuf, aa["singular_values"]); pc = _view_bytes(abuf, aa["coef"]); pi = _view_bytes(abuf, aa["intercept"])
            stats["max_scaler_mean_abs"] = max(stats["max_scaler_mean_abs"], float(np.max(np.abs(pm - state["feature_mean"]))))
            stats["max_scaler_scale_abs"] = max(stats["max_scaler_scale_abs"], float(np.max(np.abs(ps - state["feature_scale"]))))
            stats["max_singular_values_abs"] = max(stats["max_singular_values_abs"], float(np.max(np.abs(psv - state["singular_values"]))))
            stats["max_coef_abs"] = max(stats["max_coef_abs"], float(np.max(np.abs(pc - own["params"]["coef"]))))
            stats["max_intercept_abs"] = max(stats["max_intercept_abs"], float(np.max(np.abs(pi - own["params"]["intercept"]))))
            if pca_rank is not None:
                pmean = _view_bytes(abuf, aa["pca_mean"]); pcomp = _view_bytes(abuf, aa["pca_components"]); pexp = _view_bytes(abuf, aa["pca_explained_variance_ratio"])
                stats["max_pca_mean_abs"] = max(stats["max_pca_mean_abs"], float(np.max(np.abs(pmean - state["pca"]["pca_mean"]))))
                stats["max_pca_component_abs"] = max(stats["max_pca_component_abs"], float(np.max(np.abs(pcomp - state["pca"]["components"]))))
                stats["max_pca_explained_abs"] = max(stats["max_pca_explained_abs"], float(np.max(np.abs(pexp - state["pca"]["explained_variance_ratio"]))))
                stats["pca_checks"] += 1
            # Own predictions
            own_preds = []
            for h_alias in held_aliases:
                pr = rp_predict(state, own["params"], var_feat[h_alias])
                if pr.shape != (SUPPORT_COUNT, 64) or not np.isfinite(pr).all():
                    fail("own prediction invalid")
                own_preds.append(pr.astype(np.float32))
            own_preds_arr = np.stack(own_preds, axis=0)
            prod_pred = _view_bytes(pbuf, rec["prediction"])
            if prod_pred.shape != own_preds_arr.shape or prod_pred.dtype != np.float32:
                fail(f"production prediction shape/dtype mismatch {aid}/{arm}/{pca_rank}")
                continue
            md = float(np.max(np.abs(prod_pred.astype(np.float64) - own_preds_arr.astype(np.float64))))
            rel = md / max(float(np.max(np.abs(prod_pred))), 1e-12)
            stats["max_pred_abs"] = max(stats["max_pred_abs"], md)
            stats["max_pred_rel"] = max(stats["max_pred_rel"], rel)
            if pca_rank is not None:
                stats["max_pca_pred_abs"] = max(stats["max_pca_pred_abs"], md)
            # Curves
            rec_curve_ext = rec.get("inner_curves_extended")
            if not isinstance(rec_curve_ext, dict) or set(rec_curve_ext) != {str(a) for a in ALPHAS_EXT}:
                fail("production extended curve keys invalid")
            else:
                diffs = [abs(float(rec_curve_ext[str(a)]) - own["curve_ext"][float(a)]) for a in ALPHAS_EXT]
                stats["max_curve_abs"] = max(stats["max_curve_abs"], max(diffs))
                stats["curve_check_elements"] += len(diffs)
                stats["curve_check_records"] += 1
            rec_curve_hist = rec.get("inner_curves_historical")
            if own["curve_hist"] is None:
                if rec_curve_hist is not None:
                    fail("production historical curve unexpectedly present")
            else:
                if not isinstance(rec_curve_hist, dict) or set(rec_curve_hist) != {str(a) for a in ALPHAS_HIST}:
                    fail("production historical curve keys invalid")
                else:
                    diffs = [abs(float(rec_curve_hist[str(a)]) - own["curve_hist"][float(a)]) for a in ALPHAS_HIST]
                    stats["max_curve_abs"] = max(stats["max_curve_abs"], max(diffs))
                    stats["curve_check_elements"] += len(diffs)
            # Selected alpha, Arm C fixed-df, df
            prod_sel = float(rec["selected_alpha_normalized"])
            prod_selA = rec.get("selected_alpha_A"); prod_selH = rec.get("selected_alpha_H")
            if prod_selA is None or float(prod_selA) != float(own["selA"]):
                fail(f"selected_alpha_A mismatch {aid}/{arm}/{pca_rank}")
            exp_selH = own["selH"]
            if exp_selH is None:
                if prod_selH is not None:
                    fail(f"selected_alpha_H should be null {aid}/{arm}/{pca_rank}")
            elif prod_selH is None or float(prod_selH) != float(exp_selH):
                fail(f"selected_alpha_H mismatch {aid}/{arm}/{pca_rank}")
            if arm == "C":
                m = rec.get("arm_c_mapping", {})
                own_map = own["arm_c_map"]
                if not isinstance(m, dict) or own_map is None:
                    fail(f"Arm C mapping missing {aid}")
                else:
                    if abs(float(m.get("target_df", -1.0)) - 0.01 * state["n_train"]) > 1e-12:
                        fail(f"Arm C target_df mismatch {aid}")
                    trel = float(m.get("target_rel_error", 1.0))
                    stats["max_arm_c_target_rel"] = max(stats["max_arm_c_target_rel"], abs(trel))
                    if abs(trel) > _G_TOL["arm_c_target_df_max_rel"]:
                        fail(f"Arm C target_rel_error exceeds tolerance {aid}")
                    rel_alpha = abs(float(m.get("alpha_actual", -1.0)) - own_map["alpha_actual"]) / max(own_map["alpha_actual"], 1e-300)
                    stats["max_arm_c_alpha_norm_rel"] = max(stats["max_arm_c_alpha_norm_rel"], rel_alpha)
                    if rel_alpha > _G_TOL["alpha_normalized_max_rel"]:
                        fail(f"Arm C alpha_actual mismatch {aid}")
                    rel_norm = abs(float(m.get("alpha_normalized", -1.0)) - own_map["alpha_normalized"]) / max(own_map["alpha_normalized"], 1e-300)
                    stats["max_alpha_norm_rel"] = max(stats["max_alpha_norm_rel"], rel_norm)
                    if rel_norm > _G_TOL["alpha_normalized_max_rel"]:
                        fail(f"Arm C alpha_normalized mismatch {aid}")
                    df_abs = abs(float(m.get("achieved_df", -1.0)) - own_map["achieved_df"])
                    stats["max_arm_c_achieved_df_abs"] = max(stats["max_arm_c_achieved_df_abs"], df_abs)
                    if df_abs > _G_TOL["achieved_df_max_abs"]:
                        fail(f"Arm C achieved_df mismatch {aid}")
                    if abs(prod_sel - own_map["alpha_normalized"]) / max(own_map["alpha_normalized"], 1e-300) > _G_TOL["alpha_normalized_max_rel"]:
                        fail(f"Arm C selected alpha normalized mismatch {aid}")
                    stats["arm_c_checks"] += 1
                df_check = abs(float(rec.get("achieved_df", -1.0)) - own["achieved_df"])
                stats["max_df_abs"] = max(stats["max_df_abs"], df_check)
                if df_check > _G_TOL["achieved_df_max_abs"]:
                    fail(f"Arm C record achieved_df mismatch {aid}")
                if abs(float(rec.get("alpha_actual", -1.0)) - own["alpha_actual"]) / max(own["alpha_actual"], 1e-300) > _G_TOL["alpha_normalized_max_rel"]:
                    fail(f"Arm C record alpha_actual mismatch {aid}")
            else:
                expected_sel = float(own["selected_alpha_norm"])
                if prod_sel != expected_sel:
                    fail(f"selected alpha mismatch {aid}/{arm}/{pca_rank}: {prod_sel} vs {expected_sel}")
                else:
                    stats["selected_alpha_matches"] += 1
                df_abs = abs(float(rec.get("achieved_df", -1.0)) - own["achieved_df"])
                stats["max_df_abs"] = max(stats["max_df_abs"], df_abs)
                if df_abs > _G_TOL["achieved_df_max_abs"]:
                    fail(f"achieved_df mismatch {aid}/{arm}/{pca_rank}")
                if abs(float(rec.get("alpha_actual", -1.0)) - own["alpha_actual"]) / max(own["alpha_actual"], 1e-300) > _G_TOL["alpha_normalized_max_rel"]:
                    fail(f"alpha_actual mismatch {aid}/{arm}/{pca_rank}")
            # Own metrics from own float32 predictions
            refv = _G_REF_VAR[universe]; fitv = _G_FITVAR[aid]
            per_p: dict[int, dict[str, list[float]]] = {}
            per_p_roi: dict[int, list[np.ndarray]] = {}
            for hi, h_alias in enumerate(held_aliases):
                p_alias = _G_RB["scan_alias_to_participant_alias"][h_alias]
                pi_idx = _G_P_INDEX[p_alias]
                mdv, roi_vec = rp_metrics(own_preds_arr[hi], _G_TARGETS[h_alias], refv, fitv)
                bucket = per_p.setdefault(pi_idx, {name: [] for name in METRIC_NAMES})
                per_p_roi.setdefault(pi_idx, []).append(roi_vec)
                for name in METRIC_NAMES:
                    bucket[name].append(mdv[name])
            if len(per_p) != 3:
                fail("expected three outer-held participants per record")
            gkey = (group, variant, arm, pca_rank, budget, npart)
            if gkey not in _G_GROUP_INDEX:
                fail(f"missing group index {gkey}")
                continue
            gidx = _G_GROUP_INDEX[gkey]
            for pi_idx, bucket in per_p.items():
                entries_g.append(int(gidx)); entries_d.append(int(draw)); entries_p.append(int(pi_idx))
                entries_m.append([float(np.mean(bucket[name])) for name in METRIC_NAMES])
                entries_roi.append(np.mean(np.stack(per_p_roi[pi_idx], axis=0), axis=0).tolist())
            alpha_entries.append([
                group, variant, arm, pca_rank, budget, npart,
                float(rec["selected_alpha_normalized"]), float(rec["achieved_df"]),
                float(rec["alpha_actual"]), int(rec["n_fit_rows"]),
                float(rec["achieved_df"]) / float(rec["n_fit_rows"]),
                (float(rec["arm_c_mapping"]["target_rel_error"]) if rec.get("arm_c_mapping") else None),
                rec.get("pca_total_explained_variance_ratio"),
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
        "entries_m": np.asarray(entries_m, dtype=np.float64) if entries_m else np.zeros((0, len(METRIC_NAMES)), dtype=np.float64),
        "entries_roi": np.asarray(entries_roi, dtype=np.float64) if entries_roi else np.zeros((0, 64), dtype=np.float64),
        "alpha_entries": alpha_entries,
    }


# ============================ comparison helpers ============================
def _close_metric(prod: float, own: float, tol: Mapping[str, float]) -> tuple[bool, float]:
    diff = abs(float(prod) - float(own))
    limit = tol["metric_abs_tol"] + tol["metric_rel_tol"] * max(abs(float(prod)), 1.0)
    return diff <= limit, diff


def _compare_tree(prod: Any, own: Any, path: str, tol: Mapping[str, float], errors: list[str], maxdiff: dict[str, float], kind: str = "metric") -> None:
    if isinstance(prod, dict):
        if not isinstance(own, dict) or set(prod) != set(own):
            errors.append(f"dict keys differ at {path}")
            return
        for k in sorted(prod):
            sub_kind = kind
            if k == "participant_bootstrap_ci95":
                sub_kind = "bootstrap"
            elif k == "paired_t_ci95":
                sub_kind = "paired_t"
            elif k in {"sorted_anonymized_values", "condition_nmse_participant_values_sorted_anonymized"}:
                sub_kind = "participant"
            _compare_tree(prod[k], own[k], f"{path}.{k}" if path else str(k), tol, errors, maxdiff, sub_kind)
        return
    if isinstance(prod, list):
        if not isinstance(own, list) or len(prod) != len(own):
            errors.append(f"list length differs at {path}: {len(prod) if isinstance(prod,list) else '?'} vs {len(own) if isinstance(own,list) else '?'}")
            return
        for i, (a, b) in enumerate(zip(prod, own)):
            _compare_tree(a, b, f"{path}[{i}]", tol, errors, maxdiff, kind)
        return
    if isinstance(prod, bool) or prod is None or isinstance(prod, str):
        if prod != own:
            errors.append(f"exact value differs at {path}: {prod!r} vs {own!r}")
        return
    if isinstance(prod, (int, float)) and not isinstance(prod, bool):
        if not isinstance(own, (int, float)) or isinstance(own, bool):
            errors.append(f"numeric type differs at {path}")
            return
        a = float(prod); b = float(own); diff = abs(a - b)
        if kind == "bootstrap":
            limit = tol["bootstrap_interval_abs_tol"]; key = path
        elif kind == "signflip":
            limit = tol["signflip_p_abs_tol"]; key = path
        elif kind == "participant":
            limit = tol["participant_values_abs_tol"]; key = path
        elif kind == "aggregation":
            limit = tol["aggregation_tol"]; key = path
        elif kind == "paired_t":
            limit = tol["metric_abs_tol"] + tol["metric_rel_tol"] * max(abs(a), 1.0); key = path
        else:
            limit = tol["metric_abs_tol"] + tol["metric_rel_tol"] * max(abs(a), 1.0); key = path
        maxdiff[key] = max(maxdiff.get(key, 0.0), diff)
        if diff > limit:
            errors.append(f"numeric tolerance fail at {path}: diff={diff} limit={limit}")
        return
    if prod != own:
        errors.append(f"exact value differs at {path}: {prod!r} vs {own!r}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--private-root", type=Path, default=None)
    args = ap.parse_args()
    started = time.monotonic()
    cpu_start = time.process_time()
    verify_full_config()
    verify_full_preaccess_freeze()
    cfg = load_json(FULL_CONFIG_PATH)
    raw_tol = cfg["verification_tolerances"]
    needed_tol = [
        "coefficient_max_abs", "intercept_max_abs", "prediction_max_abs", "prediction_max_rel",
        "selection_curve_max_abs", "achieved_df_max_abs", "arm_c_target_df_max_rel",
        "alpha_normalized_max_rel", "pca_explained_variance_ratio_max_abs", "pca_prediction_max_abs",
        "scaler_mean_max_abs", "scaler_scale_max_abs", "metric_abs_tol", "metric_rel_tol",
        "participant_values_abs_tol", "aggregation_tol", "signflip_p_abs_tol", "bootstrap_interval_abs_tol",
    ]
    TOL = {k: float(raw_tol[k]) for k in needed_tol}
    root = args.private_root.resolve() if args.private_root else Path(os.environ["P6B1_PRIVATE_ROOT"]).resolve()
    pre = load_full_predeclaration(root)
    rb = verify_full_role_binding(pre)
    manifest = load_json(MANIFEST_PATH)
    if sha256_file(MANIFEST_PATH) != pre["allocation_manifest_sha256"]:
        raise RuntimeError("allocation manifest binding mismatch")
    # Verify production receipts/files exist. Do not import production fitting/scoring.
    run_path = root / "full" / "results" / "production_run_private.json"
    scoring_path = root / "full" / "results" / "scoring_results_private.json"
    prod_npz_path = root / "full" / "results" / "scoring_arrays_private.npz"
    for p in (run_path, scoring_path, prod_npz_path):
        if not p.is_file() or p.is_symlink():
            raise RuntimeError("production receipt/result missing")
    prod_run = load_json(run_path)
    prod_scoring = load_json(scoring_path)
    if prod_run.get("schema") != "p6b1-full-production-run-private-v1" or int(prod_run.get("record_count", -1)) != EXPECTED_COUNTS["outer_fit_configurations"]:
        raise RuntimeError("production run receipt invalid")
    if prod_scoring.get("schema") != "p6b1-full-scoring-private-v1":
        raise RuntimeError("production scoring receipt invalid")
    if prod_scoring.get("production_run_receipt_sha256") != sha256_file(run_path):
        raise RuntimeError("scoring/run receipt binding mismatch")
    # Verify all production artifact/prediction shard hashes before replay.
    shard_receipts = prod_run["shard_receipts"]
    if len(shard_receipts) != 84:
        raise RuntimeError("expected 84 production shards")
    shard_by_key = {(r["task_id"], int(r["universe"])): r for r in shard_receipts}
    if len(shard_by_key) != 84:
        raise RuntimeError("duplicate production shard receipt key")
    for key, sr in shard_by_key.items():
        for rel_hash_key, rel_path in [
            ("index_sha256", sr["artifact_index_relative"]),
            ("prediction_index_sha256", sr["prediction_index_relative"]),
            ("artifact_sha256", sr["artifact_bin_relative"]),
            ("prediction_sha256", sr["prediction_bin_relative"]),
        ]:
            fp = root / rel_path
            if Path(rel_path).is_absolute() or ".." in Path(rel_path).parts or not fp.is_file() or fp.is_symlink():
                raise RuntimeError("unsafe/missing production shard file")
            if sha256_file(fp) != sr[rel_hash_key]:
                raise RuntimeError("production shard hash mismatch during replay preflight")
    # Independent load of features/targets (no production target/feature helper).
    features = rp_load_features(root, rb)
    targets = rp_load_targets(pre, rb)
    ref_var: dict[int, np.ndarray] = {}
    ref_hashes: dict[str, str] = {}
    for u in range(4):
        folds = rb["folds_by_universe"][str(u)]
        if len(folds["fit_scans"]) not in (11, 12):
            raise RuntimeError("outer-fit scan count invalid for common reference")
        fit_ps = {rb["scan_alias_to_participant_alias"][a] for a in folds["fit_scans"]}
        if fit_ps != set(folds["fit_participants"]) or len(fit_ps) != 9:
            raise RuntimeError("common-reference participant set invalid")
        joined = np.concatenate([targets[a] for a in folds["fit_scans"]], axis=0)
        var = joined.var(axis=0, ddof=0)
        if not np.isfinite(var).all() or np.any(var <= 1e-12):
            raise RuntimeError("common-reference variance invalid")
        ref_var[u] = var
        ref_hashes[str(u)] = hashlib.sha256(var.tobytes()).hexdigest()
    fitvar: dict[str, np.ndarray] = {}
    for alloc in manifest["allocations"]:
        u = int(alloc["universe"])
        slot_info = {int(x["slot"]): x for x in rb["slot_by_universe"][str(u)]}
        segs = []
        for seg in alloc["slot_segments"]:
            alias = str(slot_info[int(seg["slot"])]["fit_scan_alias"])
            st, en, L = int(seg["start"]), int(seg["end_exclusive"]), int(seg["length"])
            if en - st != L or not (0 <= st < en <= SUPPORT_COUNT):
                raise RuntimeError("allocation segment invalid in replay")
            segs.append(targets[alias][st:en])
        joined = np.concatenate(segs, axis=0)
        if len(joined) != int(alloc["budget"]):
            raise RuntimeError("budget-local fit row count differs from budget")
        var = joined.var(axis=0, ddof=0)
        if not np.isfinite(var).all() or np.any(var <= 1e-12):
            raise RuntimeError("budget-local variance invalid")
        fitvar[str(alloc["allocation_id"])] = var
    group_keys, gindex, pindex, puniverse = rp_build_contracts(manifest, rb)
    group_key_dicts = [{"group": k[0], "variant": k[1], "arm": k[2], "pca_rank": k[3], "budget": k[4], "n_participants": k[5]} for k in group_keys]
    global _G_FEATURES, _G_TARGETS, _G_REF_VAR, _G_FITVAR, _G_RB, _G_MANIFEST, _G_ROOT, _G_P_INDEX, _G_GROUP_INDEX, _G_GROUP_KEYS, _G_TOL
    _G_FEATURES = features; _G_TARGETS = targets; _G_REF_VAR = ref_var; _G_FITVAR = fitvar
    _G_RB = rb; _G_MANIFEST = manifest; _G_ROOT = str(root); _G_P_INDEX = pindex
    _G_GROUP_INDEX = gindex; _G_GROUP_KEYS = group_keys; _G_TOL = TOL
    units = [(t["task_id"], u) for t in TASK_SPECS for u in range(4)]
    all_stats: list[dict[str, Any]] = []
    mi = np.full((432, len(METRIC_NAMES), 12, 12), np.nan, dtype=np.float64)
    roi_arr = np.full((432, 64, 12, 12), np.nan, dtype=np.float64)
    alpha_entries_all: list[list[Any]] = []
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=ctx) as ex:
        futs = {ex.submit(rp_unit_worker, tid, u): (tid, u) for tid, u in units}
        for fut in as_completed(futs):
            tid, u = futs[fut]
            res = fut.result()
            all_stats.append(res["stats"])
            alpha_entries_all.extend(res["alpha_entries"])
            eg = res["entries_g"]; ed = res["entries_d"]; ep = res["entries_p"]
            em = res["entries_m"]; er = res["entries_roi"]
            for j in range(len(eg)):
                gidx = int(eg[j]); d = int(ed[j]); pidx = int(ep[j])
                if not np.isnan(mi[gidx, 0, d, pidx]) or not np.isnan(roi_arr[gidx, 0, d, pidx]):
                    raise RuntimeError("duplicate independent metric entry")
                mi[gidx, :, d, pidx] = em[j]
                roi_arr[gidx, :, d, pidx] = er[j]
            print(f"replay shard complete task={tid} universe={u} records={res['stats']['records_compared']} failures={res['stats']['failure_count']}", flush=True)
    if np.isnan(mi).any() or np.isnan(roi_arr).any():
        raise RuntimeError("independent metric/ROI arrays incomplete")
    # Aggregate worker maxima/failures.
    max_stats = {}
    for key in ["max_scaler_mean_abs", "max_scaler_scale_abs", "max_coef_abs", "max_intercept_abs",
                "max_singular_values_abs", "max_pred_abs", "max_pred_rel", "max_curve_abs", "max_df_abs",
                "max_arm_c_target_rel", "max_arm_c_alpha_norm_rel", "max_arm_c_achieved_df_abs",
                "max_alpha_norm_rel", "max_pca_explained_abs", "max_pca_component_abs", "max_pca_mean_abs",
                "max_pca_pred_abs", "max_meta_identity_errors"]:
        max_stats[key] = max((s[key] for s in all_stats), default=0.0)
    total_records = int(sum(int(s["records_compared"]) for s in all_stats))
    total_worker_failures = int(sum(int(s["failure_count"]) for s in all_stats))
    selected_matches = int(sum(int(s["selected_alpha_matches"]) for s in all_stats))
    arm_c_checks = int(sum(int(s["arm_c_checks"]) for s in all_stats))
    pca_checks = int(sum(int(s["pca_checks"]) for s in all_stats))
    curve_check_elements = int(sum(int(s["curve_check_elements"]) for s in all_stats))
    non_c_records = 0
    for t in TASK_SPECS:
        if t["group"] == "pca":
            non_c_records += 432 * len(t["pca_ranks"])
        else:
            non_c_records += 432 * len([a for a in t["arms"] if a != "C"])
    # Compare metric arrays to production scoring arrays.
    with np.load(prod_npz_path, allow_pickle=False) as z:
        prod_metrics = {k: np.asarray(z[k]) for k in METRIC_NAMES}
        prod_roi = np.asarray(z["common_reference_nmse_roi_by_roi"])
    metric_max_abs = 0.0; metric_max_rel = 0.0
    metric_elems = 0; metric_fail = 0
    for j, name in enumerate(METRIC_NAMES):
        prod_arr = prod_metrics[name]; own_arr = mi[:, j, :, :]
        if prod_arr.shape != own_arr.shape:
            raise RuntimeError("metric array shape mismatch")
        diff = np.abs(prod_arr - own_arr)
        metric_max_abs = max(metric_max_abs, float(np.max(diff)))
        rel = diff / np.maximum(np.abs(prod_arr), 1e-12)
        metric_max_rel = max(metric_max_rel, float(np.max(rel)))
        limit = TOL["metric_abs_tol"] + TOL["metric_rel_tol"] * np.maximum(np.abs(prod_arr), 1.0)
        metric_fail += int(np.sum(diff > limit))
        metric_elems += int(diff.size)
    roi_diff = np.abs(prod_roi - roi_arr)
    roi_max_abs = float(np.max(roi_diff)); roi_max_rel = float(np.max(roi_diff / np.maximum(np.abs(prod_roi), 1e-12)))
    roi_limit = TOL["metric_abs_tol"] + TOL["metric_rel_tol"] * np.maximum(np.abs(prod_roi), 1.0)
    roi_fail = int(np.sum(roi_diff > roi_limit))
    # Own condition summaries, contrasts, diagnostics, classifications from own metric arrays.
    own_conditions: dict[str, Any] = {}
    for i, key in enumerate(group_key_dicts):
        p_vals = mi[i, 0].mean(axis=0)
        cond = {
            "group": key["group"], "variant": key["variant"], "arm": key["arm"],
            "pca_rank": key["pca_rank"], "budget": key["budget"], "n_participants": key["n_participants"],
            "condition_nmse_mean": float(p_vals.mean()),
            "condition_nmse_participant_sd_sample": float(np.std(p_vals, ddof=1)),
            "condition_nmse_participant_values_sorted_anonymized": [float(x) for x in sorted(p_vals.tolist())],
            "condition_nmse_draw_sd_sample": float(np.std(mi[i, 0].mean(axis=1), ddof=1)),
            "per_draw_condition_mean": [float(x) for x in mi[i, 0].mean(axis=1).tolist()],
            "metric_means": {name: float(mi[i, j].mean()) for j, name in enumerate(METRIC_NAMES)},
        }
        for name in METRIC_NAMES[1:]:
            cond[f"{name}_mean"] = float(mi[i, METRIC_NAMES.index(name)].mean())
        own_conditions[f"{key['group']}|{key['variant']}|{key['arm']}|{key['pca_rank']}|B{key['budget']}|N{key['n_participants']}"] = cond
    own_contrasts = rp_contrasts(mi, roi_arr, gindex, puniverse)
    own_primary10 = {f"I_{r}({b})": own_contrasts[f"primary|{r}|A|B{b}"]["I"]["sorted_anonymized_values"]
                     for r in ("C2", "F1", "F2", "M1", "M2") for b in (1440, 720)}
    own_diag = rp_signflip_holm(own_primary10)
    own_class = {}
    for r in ("C2", "F1", "F2", "M1", "M2"):
        c1440 = own_contrasts[f"primary|{r}|A|B1440"]; c720 = own_contrasts[f"primary|{r}|A|B720"]
        cl = rp_classify(c1440["I"]["mean"], c720["I"]["mean"], c1440["I"]["sorted_anonymized_values"],
                         c1440["I_fold_means_outer_u0_to_u3"])
        own_class[r] = cl
    # Comparison errors list.
    failures: list[str] = []
    for st in all_stats:
        for f in st["failures"]:
            failures.append(f"worker {st['task_id']}/u{st['universe']}: {f}")
    max_compare_diffs: dict[str, float] = {}
    def fail_cond(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)
    fail_cond(total_records == 20736, f"record count {total_records}")
    fail_cond(total_worker_failures == 0, f"worker failures {total_worker_failures}")
    fail_cond(selected_matches == non_c_records, f"selected alpha matches {selected_matches}/{non_c_records}")
    fail_cond(arm_c_checks > 0, "no Arm C checks executed")
    fail_cond(pca_checks == 5184, f"PCA check count unexpected {pca_checks}")
    fail_cond(arm_c_checks == 6480, f"Arm C check count unexpected {arm_c_checks}")
    fail_cond(max_stats["max_scaler_mean_abs"] <= TOL["scaler_mean_max_abs"], "scaler mean tolerance")
    fail_cond(max_stats["max_scaler_scale_abs"] <= TOL["scaler_scale_max_abs"], "scaler scale tolerance")
    fail_cond(max_stats["max_coef_abs"] <= TOL["coefficient_max_abs"], "coefficient tolerance")
    fail_cond(max_stats["max_intercept_abs"] <= TOL["intercept_max_abs"], "intercept tolerance")
    fail_cond(max_stats["max_singular_values_abs"] <= TOL["coefficient_max_abs"], "singular values tolerance")
    fail_cond(max_stats["max_pred_abs"] <= TOL["prediction_max_abs"], "prediction abs tolerance")
    fail_cond(max_stats["max_pred_rel"] <= TOL["prediction_max_rel"], "prediction rel tolerance")
    fail_cond(max_stats["max_curve_abs"] <= TOL["selection_curve_max_abs"], "selection curve tolerance")
    fail_cond(max_stats["max_df_abs"] <= TOL["achieved_df_max_abs"], "achieved df tolerance")
    fail_cond(max_stats["max_arm_c_target_rel"] <= TOL["arm_c_target_df_max_rel"], "Arm C target df rel tolerance")
    fail_cond(max_stats["max_arm_c_alpha_norm_rel"] <= TOL["alpha_normalized_max_rel"], "Arm C alpha norm rel tolerance")
    fail_cond(max_stats["max_arm_c_achieved_df_abs"] <= TOL["achieved_df_max_abs"], "Arm C achieved df tolerance")
    fail_cond(max_stats["max_alpha_norm_rel"] <= TOL["alpha_normalized_max_rel"], "alpha normalized rel tolerance")
    fail_cond(max_stats["max_pca_explained_abs"] <= TOL["pca_explained_variance_ratio_max_abs"], "PCA explained variance ratio tolerance")
    fail_cond(max_stats["max_pca_component_abs"] <= TOL["coefficient_max_abs"], "PCA component tolerance")
    fail_cond(max_stats["max_pca_mean_abs"] <= TOL["scaler_mean_max_abs"], "PCA mean tolerance")
    fail_cond(max_stats["max_pca_pred_abs"] <= TOL["pca_prediction_max_abs"], "PCA prediction tolerance")
    fail_cond(max_stats["max_meta_identity_errors"] == 0, "meta identity errors")
    fail_cond(metric_fail == 0, f"metric array tolerance failures {metric_fail}/{metric_elems}")
    fail_cond(roi_fail == 0, f"ROI metric array tolerance failures {roi_fail}/{roi_diff.size}")
    # Condition summaries comparison.
    cond_errors: list[str] = []
    _compare_tree(prod_scoring["condition_summaries"], own_conditions, "conditions", TOL, cond_errors, max_compare_diffs)
    failures.extend(cond_errors[:50])
    # Contrasts comparison.
    contrast_errors: list[str] = []
    _compare_tree(prod_scoring["contrasts"], own_contrasts, "contrasts", TOL, contrast_errors, max_compare_diffs)
    failures.extend(contrast_errors[:50])
    # Sign-flip/Holm comparison (including production-count internal arithmetic).
    diag_errors: list[str] = []
    prod_rows = prod_scoring["assumption_conditional_sign_flip_holm_diagnostics_not_gates"]
    if set(prod_rows) != set(own_diag):
        diag_errors.append("diagnostic keys differ")
    else:
        for k in ["role", "not_a_significance_or_fwer_gate", "used_for_supported_classification", "used_for_progression",
                  "confirmatory_or_fwer_claim_permitted", "n_sign_assignments", "alpha_reported_only_for_diagnostic_ordering"]:
            if prod_rows.get(k) != own_diag.get(k):
                diag_errors.append(f"diagnostic metadata differs {k}")
        prod_by_name = {row["contrast_id"]: row for row in prod_rows["rows"]}
        own_by_name = {row["contrast_id"]: row for row in own_diag["rows"]}
        if set(prod_by_name) != set(own_by_name):
            diag_errors.append("diagnostic row names differ")
        else:
            for cid in sorted(own_by_name):
                p = prod_by_name[cid]; o = own_by_name[cid]
                obs_diff = abs(float(p["observed_mean"]) - float(o["observed_mean"]))
                max_compare_diffs[f"signflip.{cid}.observed"] = obs_diff
                if obs_diff > TOL["metric_abs_tol"] + TOL["metric_rel_tol"] * max(abs(float(o["observed_mean"])), 1.0):
                    diag_errors.append(f"diag observed mean mismatch {cid}")
                for field in ("one_sided_signflip_p_arithmetic", "two_sided_signflip_p_arithmetic", "holm_stepdown_value_arithmetic"):
                    d = abs(float(p[field]) - float(o[field]))
                    max_compare_diffs[f"signflip.{cid}.{field}"] = max(max_compare_diffs.get(f"signflip.{cid}.{field}", 0.0), d)
                    if d > TOL["signflip_p_abs_tol"]:
                        diag_errors.append(f"diag {field} tolerance fail {cid}: {d}")
                for field in ("one_sided_extreme_count_of_4096", "two_sided_extreme_count_of_4096"):
                    if int(p[field]) != int(o[field]):
                        diag_errors.append(f"diag count mismatch {cid}.{field}")
    failures.extend(diag_errors[:50])
    # Classification comparison.
    class_errors: list[str] = []
    prod_class = prod_scoring["amended_A1_classifications_provisional_pending_independent_replay"]
    own_class_labels = {}
    for r in ("C2", "F1", "F2", "M1", "M2"):
        own_class_labels[r] = own_class[r]["label"]
        pc = prod_class.get(r, {})
        if pc.get("label_provisional_pending_independent_replay") != own_class[r]["label"]:
            class_errors.append(f"classification label mismatch {r}")
        if pc.get("criteria") != own_class[r]["criteria"]:
            class_errors.append(f"classification criteria mismatch {r}")
        if int(pc.get("negative_participant_count_B1440", -1)) != own_class[r]["negative_participant_count_B1440"]:
            class_errors.append(f"classification negative count mismatch {r}")
        for fld_p, fld_o, tolname in [("I_B1440_mean", "I_1440", "metric"), ("I_B720_mean", "I_720", "metric")]:
            d = abs(float(pc[fld_p]) - float(own_class[r][fld_o]))
            max_compare_diffs[f"class.{r}.{fld_p}"] = max(max_compare_diffs.get(f"class.{r}.{fld_p}", 0.0), d)
            if d > TOL["metric_abs_tol"] + TOL["metric_rel_tol"] * max(abs(float(own_class[r][fld_o])), 1.0):
                class_errors.append(f"classification numeric mismatch {r}/{fld_p}")
    failures.extend(class_errors[:50])
    # Common-reference denominator verification: own variance hash equals production private hash; no fit ref argument.
    ref_errors: list[str] = []
    prod_ref = prod_scoring.get("common_reference_summary", {})
    for u in range(4):
        if prod_ref.get(str(u), {}).get("variance_sha256_private") != ref_hashes[str(u)]:
            ref_errors.append(f"common-reference denominator hash mismatch universe {u}")
        if prod_ref.get(str(u), {}).get("fit_participant_count") != 9 or prod_ref.get(str(u), {}).get("evaluator_only") is not True:
            ref_errors.append(f"common-reference summary invalid universe {u}")
    if prod_scoring.get("common_reference_fit_isolation", {}).get("used_for_fitting_or_selection") is not False:
        ref_errors.append("common-reference isolation flag invalid")
    # Alpha diagnostics comparison from verified metadata entries.
    alpha_errors: list[str] = []
    prod_alpha = prod_scoring.get("alpha_boundary_and_df_diagnostics", {})
    by_key: dict[str, list[list[Any]]] = {}
    for e in alpha_entries_all:
        k = f"{e[0]}|{e[1]}|{e[2]}|{e[3]}|B{e[4]}|N{e[5]}"
        by_key.setdefault(k, []).append(e)
    if set(prod_alpha) != set(by_key):
        alpha_errors.append("alpha diagnostics keys differ")
    else:
        for k, recs in by_key.items():
            pa = prod_alpha[k]
            alphas = np.asarray([r[6] for r in recs], dtype=np.float64)
            dfs = np.asarray([r[7] for r in recs], dtype=np.float64)
            fracs = np.asarray([r[10] for r in recs], dtype=np.float64)
            actual = np.asarray([r[8] for r in recs], dtype=np.float64)
            pexp = [float(r[12]) for r in recs if r[12] is not None]
            armc_rels = [float(r[11]) for r in recs if r[11] is not None]
            own_a = {
                "n_fits": int(len(recs)),
                "selected_alpha_min": float(alphas.min()), "selected_alpha_max": float(alphas.max()),
                "selected_alpha_q25": float(np.percentile(alphas, 25)),
                "selected_alpha_median": float(np.median(alphas)),
                "selected_alpha_q75": float(np.percentile(alphas, 75)),
                "boundary_lower_1e-7_count": int(np.sum(alphas == 1e-7)),
                "boundary_historical_upper_1e3_count": int(np.sum(alphas == 1e3)),
                "boundary_intermediate_1e4_count": int(np.sum(alphas == 1e4)),
                "boundary_extended_upper_1e5_count": int(np.sum(alphas == 1e5)),
                "interior_count": int(np.sum((alphas > 1e-7) & (alphas < 1e5))),
                "achieved_df_min": float(dfs.min()), "achieved_df_max": float(dfs.max()),
                "achieved_df_median": float(np.median(dfs)),
                "achieved_df_fraction_min": float(fracs.min()), "achieved_df_fraction_max": float(fracs.max()),
                "alpha_actual_min": float(actual.min()), "alpha_actual_max": float(actual.max()),
                "pca_total_explained_variance_ratio_min": (min(pexp) if pexp else None),
                "pca_total_explained_variance_ratio_max": (max(pexp) if pexp else None),
                "pca_total_explained_variance_ratio_mean": (float(np.mean(pexp)) if pexp else None),
                "arm_c_target_rel_error_max": (max(armc_rels) if armc_rels else None),
            }
            for fld in ["n_fits", "boundary_lower_1e-7_count", "boundary_historical_upper_1e3_count",
                        "boundary_intermediate_1e4_count", "boundary_extended_upper_1e5_count", "interior_count"]:
                if int(pa[fld]) != int(own_a[fld]):
                    alpha_errors.append(f"alpha diag count mismatch {k}/{fld}")
            for fld in ["selected_alpha_min", "selected_alpha_max", "selected_alpha_q25", "selected_alpha_median",
                        "selected_alpha_q75", "achieved_df_min", "achieved_df_max", "achieved_df_median",
                        "achieved_df_fraction_min", "achieved_df_fraction_max", "alpha_actual_min", "alpha_actual_max",
                        "pca_total_explained_variance_ratio_min", "pca_total_explained_variance_ratio_max",
                        "pca_total_explained_variance_ratio_mean", "arm_c_target_rel_error_max"]:
                pv = pa.get(fld); ov = own_a[fld]
                if (pv is None) != (ov is None):
                    alpha_errors.append(f"alpha diag null mismatch {k}/{fld}")
                elif pv is not None:
                    d = abs(float(pv) - float(ov))
                    max_compare_diffs[f"alpha.{k}.{fld}"] = max(max_compare_diffs.get(f"alpha_diag.{fld}", 0.0), d)
                    if d > TOL["metric_abs_tol"] + TOL["metric_rel_tol"] * max(abs(float(ov)), 1.0):
                        alpha_errors.append(f"alpha diag tolerance fail {k}/{fld}")
    failures.extend(alpha_errors[:50])
    # Use overrides for special tolerance fields in max_compare_diffs display.
    passed = len(failures) == 0
    decision = "INDEPENDENT_REPLAY_PASS" if passed else "INDEPENDENT_REPLAY_FAIL_TECHNICAL_INVALID"
    wall = time.monotonic() - started
    usage = resource.getrusage(resource.RUSAGE_SELF)
    storage = measure_private_storage(root)
    counts = {
        "checks": 0, "failures": len(failures),
        "records_expected": 20736, "records_compared": total_records,
        "inner_partition_folds_expected": 34992,
        "ridge_solves_or_equivalent_expected": 475632,
        "selected_alpha_matches_non_arm_c": selected_matches, "selected_alpha_non_arm_c_expected": non_c_records,
        "arm_c_checks": arm_c_checks, "pca_checks": pca_checks,
        "curve_check_elements": curve_check_elements,
        "metric_array_elements_checked": metric_elems, "roi_metric_array_elements_checked": int(roi_diff.size),
        "tolerance_failures": {"worker": total_worker_failures, "metric": metric_fail, "roi": roi_fail,
                               "conditions": len(cond_errors), "contrasts": len(contrast_errors),
                               "diagnostics": len(diag_errors), "classifications": len(class_errors),
                               "common_reference": len(ref_errors), "alpha_diagnostics": len(alpha_errors)},
    }
    checks_bool = {
        "config_freeze_role_binding_verified": True,
        "production_shard_hashes_verified": True,
        "all_20736_records_reconstructed": total_records == 20736 and total_worker_failures == 0,
        "selected_alphas_exact": selected_matches == non_c_records,
        "arm_c_fixed_df_verified": arm_c_checks > 0,
        "pca_controls_verified": pca_checks > 0,
        "scaler_coef_intercept_prediction_tolerances": all(max_stats[k] <= TOL[t] for k, t in [
            ("max_scaler_mean_abs", "scaler_mean_max_abs"), ("max_scaler_scale_abs", "scaler_scale_max_abs"),
            ("max_coef_abs", "coefficient_max_abs"), ("max_intercept_abs", "intercept_max_abs"),
            ("max_pred_abs", "prediction_max_abs"), ("max_pred_rel", "prediction_max_rel")]),
        "pca_tolerances": all(max_stats[k] <= TOL[t] for k, t in [
            ("max_pca_explained_abs", "pca_explained_variance_ratio_max_abs"),
            ("max_pca_component_abs", "coefficient_max_abs"),
            ("max_pca_mean_abs", "scaler_mean_max_abs"),
            ("max_pca_pred_abs", "pca_prediction_max_abs")]),
        "selection_curves_tolerance": max_stats["max_curve_abs"] <= TOL["selection_curve_max_abs"],
        "achieved_df_tolerance": max_stats["max_df_abs"] <= TOL["achieved_df_max_abs"],
        "arm_c_tolerances": all(max_stats[k] <= TOL[t] for k, t in [
            ("max_arm_c_target_rel", "arm_c_target_df_max_rel"),
            ("max_arm_c_alpha_norm_rel", "alpha_normalized_max_rel"),
            ("max_arm_c_achieved_df_abs", "achieved_df_max_abs")]),
        "common_reference_denominators_verified": len(ref_errors) == 0,
        "metrics_verified_within_tolerance": metric_fail == 0 and roi_fail == 0,
        "condition_aggregation_verified": len(cond_errors) == 0,
        "contrast_aggregation_verified": len(contrast_errors) == 0,
        "signflip_holm_diagnostics_verified": len(diag_errors) == 0,
        "decision_classifications_verified": len(class_errors) == 0,
        "alpha_boundary_df_diagnostics_verified": len(alpha_errors) == 0,
        "no_technical_invalidation": passed,
    }
    counts["checks"] = int(sum(1 for v in checks_bool.values() if v))
    counts["check_categories"] = checks_bool
    private_receipt = {
        "schema": "p6b1-full-independent-replay-private-v1",
        "stage": "P6-B1", "phase": "independent_complete_matrix_replay", "created_utc": _now(),
        "config_sha256": sha256_file(FULL_CONFIG_PATH),
        "production_run_receipt_sha256": sha256_file(run_path),
        "scoring_results_private_sha256": sha256_file(scoring_path),
        "verification_passed": bool(passed), "decision": decision,
        "counts": counts,
        "tolerances": TOL,
        "max_differences_artifact_prediction": max_stats,
        "max_metric_array_abs_diff": metric_max_abs, "max_metric_array_rel_diff": metric_max_rel,
        "max_roi_metric_array_abs_diff": roi_max_abs, "max_roi_metric_array_rel_diff": roi_max_rel,
        "max_aggregation_differences": max_compare_diffs,
        "failure_categories": {
            "worker": total_worker_failures, "conditions": len(cond_errors), "contrasts": len(contrast_errors),
            "diagnostics": len(diag_errors), "classifications": len(class_errors),
            "common_reference": len(ref_errors), "alpha_diagnostics": len(alpha_errors),
        },
        "failures": failures[:200],
        "independent_classifications": own_class_labels,
        "own_classification_details": own_class,
        "workers": int(args.workers),
        "runtime": {"wall_seconds": float(wall), "process_cpu_seconds": float(time.process_time() - cpu_start),
                    "max_rss_kb": int(usage.ru_maxrss), "workers": int(args.workers),
                    "allocated_cpu_core_hours_wall_times_workers": float(wall * int(args.workers) / 3600.0),
                    "private_storage_current_full_root": storage},
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "target_arrays_persisted_by_replay": False, "development_access": False, "locked_test_access": False,
    }
    private_out = root / "full" / "replay" / "independent_replay_private.json"
    if private_out.exists():
        raise RuntimeError("independent replay private receipt already exists; preserving prior attempt")
    write_json(private_out, private_receipt, private=True)
    ledger = append_full_resource_event(root, {
        "phase": "full_independent_replay", "job": f"full_replay_w{int(args.workers)}",
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
        "workers": int(args.workers), "allocated_cpu_core_hours": float(wall * int(args.workers) / 3600.0),
        "allocated_gpu_hours": 0.0, "success": bool(passed), "record_count": total_records, "decision": decision,
    })
    # Public-safe replay receipt: aggregate only, no private hashes/IDs/paths.
    pub_hashes = {}
    for p in sorted(HERE.iterdir()):
        if p.is_file() and p.name != "P6B1_INDEPENDENT_REPLAY_RECEIPT.json":
            pub_hashes[p.name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    public_receipt = {
        "schema": "p6b1-full-independent-replay-receipt-v1",
        "stage": "P6-B1", "phase": "independent_complete_matrix_replay", "created_utc": _now(),
        "verification_passed": bool(passed), "decision": decision,
        "record_count_verified": total_records,
        "matrix_counts_verified": {"outer_fit_configurations": 20736, "inner_fit_partitions": 34992,
                                   "ridge_solves_or_equivalent": 475632, "condition_groups": 432,
                                   "draws": 12, "participants": 12},
        "counts": counts,
        "tolerances": TOL,
        "max_differences_artifact_prediction": max_stats,
        "max_metric_array_abs_diff": metric_max_abs, "max_metric_array_rel_diff": metric_max_rel,
        "max_roi_metric_array_abs_diff": roi_max_abs, "max_roi_metric_array_rel_diff": roi_max_rel,
        "failure_categories": private_receipt["failure_categories"],
        "failures_count": len(failures),
        "independent_classification_labels": own_class_labels,
        "workers": int(args.workers),
        "runtime": {"wall_seconds": float(wall), "allocated_cpu_core_hours_wall_times_workers": float(wall * int(args.workers) / 3600.0),
                    "max_rss_kb": int(usage.ru_maxrss)},
        "public_artifact_hashes_excluding_this_receipt": pub_hashes,
        "private_evidence_hash_bindings_recorded_in_private_receipt": True,
        "full_scientific_claims_require_independent_replay_pass": True,
        "p6_c_p6_d_p7_authorized": False,
        "public_safe_receipt": True,
    }
    public_out = HERE / "P6B1_INDEPENDENT_REPLAY_RECEIPT.json"
    if public_out.exists():
        raise RuntimeError("public independent replay receipt already exists; preserving prior attempt")
    write_json(public_out, public_receipt, private=False)
    print(json.dumps({"status": "PASS" if passed else "FAIL", "phase": "independent_complete_matrix_replay",
                      "record_count": total_records, "failures": len(failures), "decision": decision,
                      "wall_seconds": round(float(wall), 3),
                      "cumulative_cpu_core_hours": round(ledger["cumulative_reported_cpu_core_hours"], 4)}, sort_keys=True))
    if failures:
        for f in failures[:40]:
            print("FAIL:", f)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
