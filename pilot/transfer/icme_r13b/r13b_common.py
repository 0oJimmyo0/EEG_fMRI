#!/usr/bin/env python3
"""ICME-R13B shared utilities: frozen config, read-only loaders, access log, stats.

Target-file loaders strictly verify that the pre-outcome freeze commit gate is
present (via env ICME_R13B_FREEZE_COMMIT or R13B_FREEZE_COMMIT_RECEIPT.json)
and append an immutable UTC receipt to the private first-access log BEFORE
opening any real fMRI target array.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
for _d in (
    str(WT / "pilot/transfer/p6/p6a1"),
    str(WT / "pilot/transfer/p6/p6b1"),
    str(WT / "pilot/transfer/icme_r13a"),
):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import p6b1_fitting as fit  # noqa: E402
from r13a_task4_controls import (  # noqa: E402
    R12GDiagnosticInterface,
    cyclic_temporal_shift,
    fit_all_readout_arms,
    participant_mismatch_map,
    predict_arm_or_null,
)

RUNS = WT.parent / "runs"
PRIV_R11B = pathlib.Path(os.environ.get("ICME_R11B_PRIVATE_ROOT", str(RUNS / "icme-r11b-internal")))
PRIV_R11F = pathlib.Path(os.environ.get("ICME_R11F_PRIVATE_ROOT", str(RUNS / "icme-r11f-internal")))
PRIV_R11G = pathlib.Path(os.environ.get("ICME_R11G_PRIVATE_ROOT", str(RUNS / "icme-r11g-internal")))
PRIV_R13A = pathlib.Path(os.environ.get("ICME_R13A_PRIVATE_ROOT", str(RUNS / "icme-r13a-internal")))
PRIV_R13B = pathlib.Path(os.environ.get("ICME_R13B_PRIVATE_ROOT", str(RUNS / "icme-r13b-internal")))

CFG_PATH = HERE / "R13B_FROZEN_CONFIG.json"
FREEZE_MANIFEST_PATH = HERE / "R13B_FREEZE_MANIFEST.json"
FREEZE_RECEIPT_PATH = HERE / "R13B_FREEZE_COMMIT_RECEIPT.json"
ACCESS_LOG_PATH = PRIV_R13B / "logs/outcome_access_log.jsonl"


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path: pathlib.Path | str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def load_cfg() -> dict[str, Any]:
    return json.loads(CFG_PATH.read_text(encoding="utf-8"))


def write_json(path: pathlib.Path | str, obj: Any, *, private: bool = False) -> None:
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600 if private else 0o644)
    os.replace(tmp, p)


def verify_freeze_manifest() -> dict[str, Any]:
    mf = json.loads(FREEZE_MANIFEST_PATH.read_text(encoding="utf-8"))
    for rel, expected_sha in mf["public_file_sha256"].items():
        actual = sha256_file(HERE / rel)
        if actual != expected_sha:
            raise RuntimeError(f"FREEZE_HASH_MISMATCH: {rel} actual={actual} expected={expected_sha}")
    return mf


def require_freeze_commit_receipt() -> str:
    if not FREEZE_RECEIPT_PATH.exists():
        raise RuntimeError(
            "PRE_OUTCOME_FREEZE_GATE: R13B_FREEZE_COMMIT_RECEIPT.json missing; "
            "commit and push Task 1 freeze before reading any real fMRI targets."
        )
    rec = json.loads(FREEZE_RECEIPT_PATH.read_text(encoding="utf-8"))
    commit = str(rec.get("freeze_commit", ""))
    if len(commit) != 40 or rec.get("remote_matches_local") is not True:
        raise RuntimeError(f"PRE_OUTCOME_FREEZE_GATE: invalid freeze commit receipt: {rec}")
    verify_freeze_manifest()
    return commit


def log_outcome_access(script_name: str, dataset: str, alias: str, role: str, target_path: pathlib.Path) -> None:
    freeze_commit = require_freeze_commit_receipt()
    ACCESS_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "utc": utc(),
        "script": script_name,
        "freeze_commit": freeze_commit,
        "dataset": dataset,
        "alias": alias,
        "role": role,
        "target_file": target_path.name,
    }
    with open(ACCESS_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    os.chmod(ACCESS_LOG_PATH, 0o600)


def load_roles_and_allocations() -> tuple[dict[str, Any], dict[str, Any]]:
    roles = json.loads((PRIV_R13A / "manifests/r13a_roles_private.json").read_text(encoding="utf-8"))
    alloc = json.loads((PRIV_R13A / "manifests/r13a_allocations_private.json").read_text(encoding="utf-8"))
    return roles, alloc


def target_path_for(dataset: str, alias: str, is_dev_or_pilot_a: bool) -> pathlib.Path:
    if dataset == "ds003768":
        if is_dev_or_pilot_a:
            return PRIV_R11F / "analysis_ready" / alias / "difumo64_targets_resid_private.npy"
        return PRIV_R11G / "analysis_ready/ds003768" / alias / "difumo64_targets_resid_private.npy"
    if dataset == "ds002725":
        if is_dev_or_pilot_a:
            return PRIV_R11B / "analysis_ready/ds002725_pilot_A/difumo64_targets_resid_private.npy"
        return PRIV_R11G / "analysis_ready" / alias / "difumo64_targets_resid_private.npy"
    raise ValueError(f"unknown dataset: {dataset}")


def load_targets_support(
    dataset: str,
    rdict: Mapping[str, Any],
    primary_budget: str,
    script_name: str,
) -> dict[str, np.ndarray]:
    """Load real residualized DiFuMo-64 targets sliced to primary support indices."""
    sup_key = f"support_indices_{primary_budget}"
    dev_set = set(rdict["dev_only_ids"])
    eval_set = set(rdict["untouched_eval_ids"])
    out: dict[str, np.ndarray] = {}
    for pid in sorted(rdict["train_core_ids"] + rdict["untouched_eval_ids"]):
        alias = rdict["alias_by_pid"][pid]
        is_dev = pid in dev_set
        role = "untouched_eval" if pid in eval_set else ("dev_only_train" if is_dev else "train_core")
        tp = target_path_for(dataset, alias, is_dev)
        log_outcome_access(script_name, dataset, alias, role, tp)
        arr = np.load(tp)
        idx = np.asarray(rdict[sup_key][pid], dtype=np.int64)
        sliced = np.asarray(arr[idx], dtype=np.float64)
        if sliced.ndim != 2 or sliced.shape[1] != 64 or not np.isfinite(sliced).all():
            raise RuntimeError(f"INVALID_TARGET_SUPPORT: {dataset} {alias} shape={sliced.shape}")
        out[pid] = sliced
    return out


def load_features_for_rep(dataset: str, rdict: Mapping[str, Any], rep: str, budget: str) -> dict[str, np.ndarray]:
    """Load cached R13A EEG-only features for one representation and budget."""
    is_b180 = (budget == "B180")
    out: dict[str, np.ndarray] = {}
    for pid in sorted(rdict["train_core_ids"] + rdict["untouched_eval_ids"]):
        alias = rdict["alias_by_pid"][pid]
        fp = PRIV_R13A / "features" / dataset / alias / f"{rep}.npz"
        with np.load(fp) as z:
            x = np.asarray(z["features"], dtype=np.float64)
            if is_b180:
                s0 = int(z["b180_slice_start"][0])
                sl = int(z["b180_slice_len"][0])
                if sl != 60:
                    raise RuntimeError(f"B180_SLICE_LEN_INVALID: {dataset} {alias} {rep} sl={sl}")
                x = x[s0 : s0 + sl].copy()
        if not np.isfinite(x).all():
            raise RuntimeError(f"NON_FINITE_FEATURES: {dataset} {alias} {rep} {budget}")
        out[pid] = x
    return out


def full_decomposition_metrics(pred: np.ndarray, target: np.ndarray, ref_var: np.ndarray) -> dict[str, float]:
    """Exact prediction-energy/alignment decomposition + Pearson r, R^2, calibration."""
    P = np.asarray(pred, dtype=np.float64)
    Y = np.asarray(target, dtype=np.float64)
    V = np.asarray(ref_var, dtype=np.float64)
    if P.shape != Y.shape or P.ndim != 2 or P.shape[1] != len(V):
        raise RuntimeError(f"SHAPE_MISMATCH: P={P.shape} Y={Y.shape} V={V.shape}")
    if not (np.isfinite(P).all() and np.isfinite(Y).all() and np.isfinite(V).all()) or np.any(V <= 1e-12):
        raise RuntimeError("NON_FINITE_OR_ZERO_VAR_IN_METRICS")
    mu_y = Y.mean(axis=0)
    mu_p = P.mean(axis=0)
    vy = Y.var(axis=0, ddof=0)
    vp = P.var(axis=0, ddof=0)
    if np.any(vy <= 1e-12):
        raise RuntimeError("NEAR_CONSTANT_TARGET_ROI")
    sd_y = np.sqrt(vy)
    sd_p = np.sqrt(vp)
    cov = np.mean((Y - mu_y) * (P - mu_p), axis=0)
    err = Y - P
    mse = np.mean(err * err, axis=0)
    bias = mu_p - mu_y
    bias2 = bias * bias
    scale = (sd_y - sd_p) ** 2
    corr = 2.0 * (sd_y * sd_p - cov)
    closure_abs = float(np.max(np.abs(bias2 + scale + corr - mse)))
    const = vp <= 1e-24
    r = np.where(const, 0.0, cov / np.where(const, 1.0, sd_y * sd_p))
    r2 = 1.0 - mse / vy
    # Calibration of Y on P: Y ≈ a + b * P (and P on Y slope = cov/vy)
    cal_slope_y_on_p = np.where(const, 0.0, cov / np.where(const, 1.0, vp))
    cal_intercept_y_on_p = mu_y - cal_slope_y_on_p * mu_p
    shrinkage_slope_p_on_y = cov / vy
    return {
        "nmse": float(np.mean(mse / V)),
        "raw_mse": float(np.mean(mse)),
        "bias_mean": float(np.mean(bias)),
        "bias_sq_nmse": float(np.mean(bias2 / V)),
        "scale_nmse": float(np.mean(scale / V)),
        "corr_nmse": float(np.mean(corr / V)),
        "pred_var_over_ref": float(np.mean(vp / V)),
        "target_var_over_ref": float(np.mean(vy / V)),
        "var_ratio_pred_over_target": float(np.mean(vp / vy)),
        "pearson_r": float(np.mean(r)),
        "r2_eval": float(np.mean(r2)),
        "cal_slope_y_on_p": float(np.mean(cal_slope_y_on_p)),
        "cal_intercept_y_on_p": float(np.mean(cal_intercept_y_on_p)),
        "shrinkage_slope_p_on_y": float(np.mean(shrinkage_slope_p_on_y)),
        "closure_abs": closure_abs,
    }


def exact_two_sided_signflip_p(vals: Sequence[float]) -> tuple[float, int, int]:
    v = np.asarray(vals, dtype=np.float64)
    n = len(v)
    if n > 16:
        raise ValueError("exact sign-flip enumeration capped at n<=16")
    obs = abs(float(np.mean(v)))
    tol = 1e-12 * max(1.0, obs)
    total = 1 << n
    # Vectorized chunk for speed
    signs = ((np.arange(total, dtype=np.uint32)[:, None] >> np.arange(n, dtype=np.uint32)[None, :]) & 1).astype(np.float64)
    signs = 2.0 * signs - 1.0
    means = (signs @ v) / float(n)
    extreme = int(np.sum(np.abs(means) >= obs - tol))
    return float(extreme / total), extreme, total


def summarize_participant_contrast(
    vals: Sequence[float],
    *,
    bootstrap_replicates: int = 10000,
    bootstrap_seed: int = 20261223,
    alpha: float = 0.05,
) -> dict[str, Any]:
    v = np.asarray(vals, dtype=np.float64)
    n = int(len(v))
    if n < 2 or not np.isfinite(v).all():
        raise RuntimeError(f"INVALID_CONTRAST_VECTOR: len={n}")
    mean = float(np.mean(v))
    sd = float(np.std(v, ddof=1))
    se = sd / math.sqrt(n)
    if sd <= 0.0:
        t_stat = 0.0 if abs(mean) == 0.0 else math.copysign(float("inf"), mean)
        t_p = 1.0 if abs(mean) == 0.0 else 0.0
        ci_lo = ci_hi = mean
    else:
        t_res = stats.ttest_1samp(v, 0.0, alternative="two-sided")
        t_stat = float(t_res.statistic)
        t_p = float(t_res.pvalue)
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
        ci_lo = mean - t_crit * se
        ci_hi = mean + t_crit * se
    rng = np.random.default_rng(bootstrap_seed)
    idx = rng.integers(0, n, size=(bootstrap_replicates, n))
    bmeans = v[idx].mean(axis=1)
    boot_lo, boot_hi = float(np.percentile(bmeans, 2.5)), float(np.percentile(bmeans, 97.5))
    p_sf, k_sf, tot_sf = exact_two_sided_signflip_p(v)
    neg_n = int(np.sum(v < 0.0))
    pos_n = int(np.sum(v > 0.0))
    zero_n = int(np.sum(v == 0.0))
    loo_means = np.array([float(np.mean(np.delete(v, i))) for i in range(n)], dtype=np.float64)
    mean_sign = -1 if mean < 0 else (1 if mean > 0 else 0)
    loo_same_sign = int(np.sum((loo_means < 0) if mean_sign < 0 else ((loo_means > 0) if mean_sign > 0 else (loo_means == 0))))
    return {
        "n_eval": n,
        "mean": mean,
        "median": float(np.median(v)),
        "sd": sd,
        "se": se,
        "min": float(np.min(v)),
        "max": float(np.max(v)),
        "t_stat": t_stat,
        "t_df": n - 1,
        "t_p_two_sided": t_p,
        "t_ci95_low": float(ci_lo),
        "t_ci95_high": float(ci_hi),
        "boot_ci95_low": boot_lo,
        "boot_ci95_high": boot_hi,
        "boot_replicates": int(bootstrap_replicates),
        "boot_seed": int(bootstrap_seed),
        "signflip_p_two_sided": p_sf,
        "signflip_extreme": k_sf,
        "signflip_total": tot_sf,
        "min_attainable_signflip_p": float(2.0 / tot_sf),
        "n_negative": neg_n,
        "n_positive": pos_n,
        "n_zero": zero_n,
        "loo_mean_min": float(np.min(loo_means)),
        "loo_mean_max": float(np.max(loo_means)),
        "loo_same_sign_count": loo_same_sign,
    }


def holm_adjust(p_values: Mapping[str, float]) -> dict[str, float]:
    keys = sorted(p_values.keys())
    m = len(keys)
    order = sorted(keys, key=lambda k: (float(p_values[k]), k))
    adj: dict[str, float] = {}
    running = 0.0
    for rank, k in enumerate(order):
        running = max(running, min(1.0, (m - rank) * float(p_values[k])))
        adj[k] = float(running)
    return adj


def fit_and_eval_alloc_core(
    segs: Mapping[int, Mapping[str, Any]],
    inner_folds: Sequence[Mapping[str, Any]],
    budget: int,
    eval_X_by_pid: Mapping[str, np.ndarray],
    eval_Y_by_pid: Mapping[str, np.ndarray],
    eval_pids: Sequence[str],
    ref_var: np.ndarray,
    alpha_grid_ext: Sequence[float],
    rho_c: float = 0.01,
    fixed_alpha: float = 100.0,
    arms: Sequence[str] = ("A", "H", "C", "R100", "zero", "train_mean"),
    mismatch_map: Mapping[str, str] | None = None,
) -> tuple[dict[str, dict[str, dict[str, float]]], dict[str, dict[str, float]]]:
    """Fit all requested readout arms once and score every eval participant."""
    bundle = fit_all_readout_arms(segs, inner_folds, budget, alpha_grid_ext, rho_c=rho_c, fixed_alpha=fixed_alpha)
    meta: dict[str, dict[str, float]] = {}
    for arm in arms:
        if arm in bundle["arms"]:
            info = bundle["arms"][arm]
            meta[arm] = {
                "alpha_norm": float(info["alpha_norm"]),
                "achieved_df": float(info["df"]),
            }
        else:
            meta[arm] = {"alpha_norm": float("nan"), "achieved_df": 0.0}
    out: dict[str, dict[str, dict[str, float]]] = {arm: {} for arm in arms}
    for pid in eval_pids:
        x_src_pid = mismatch_map[pid] if mismatch_map is not None else pid
        x_ev = eval_X_by_pid[x_src_pid]
        y_ev = eval_Y_by_pid[pid]
        for arm in arms:
            pred = predict_arm_or_null(bundle, arm, x_ev)
            out[arm][pid] = full_decomposition_metrics(pred, y_ev, ref_var)
    return out, meta
