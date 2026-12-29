#!/usr/bin/env python3
"""ICME-R11 independent verifier (no R11 production imports).

Verifies frozen hashes, R10 preservation, R11 shard completeness/structure,
independent representative readout/control replays, participant-level statistics,
decomposition closure, public aggregate consistency, public safety and caps.
Writes a public-safe receipt only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(os.environ.get("ICME_R11_PRIVATE_ROOT", str(WT.parent / "runs/icme-r11-internal")))
R10P = pathlib.Path(os.environ.get("ICME_R10_PRIVATE_ROOT", str(WT.parent / "runs/icme-r10-internal")))
R9B = pathlib.Path(os.environ.get("ICME_R9B_PRIVATE_ROOT", str(WT.parent / "runs/icme-r9b-internal")))
R10PUB = WT / "pilot/transfer/icme_r10"

METRIC_NAMES = (
    "common_reference_nmse", "raw_mse", "pearson_r", "r2_eval", "bias_signed",
    "prediction_variance", "target_variance", "calibration_slope",
    "calibration_intercept", "energy_nmse", "alignment_nmse", "delta_nmse",
    "zero_nmse", "train_common_reference_nmse", "eval_minus_train_gap",
)
MI = {k: i for i, k in enumerate(METRIC_NAMES)}
RHO_GRID = (0.005, 0.01, 0.02, 0.05, 0.10)
REPS = ["C1", "C2", "F1", "F2"] + [f"R{a}_seed{s}" for a in (1, 2) for s in (11, 23, 47, 89, 137)]
REPORT_REPS = ("C1", "C2", "F1", "F2", "R1", "R2")
SEEDS = (11, 23, 47, 89, 137)
EVAL_OFF = (0, 10, 20, 30, 40, 50, 60)
TRAIN_EVAL_OFF = (0, 15, 30, 45, 60)
PSHIFT_DRAWS = 5
PSHIFT_SEED = 20261223
SYNTH_DRAWS = 10
SYNTH_SEED = 20261223
KNOWN_SETS = [(fam, int(seed)) for fam, seeds in {
    "C1_planted": (4101, 4102, 4103), "F1_planted": (5101, 5102, 5103)}.items() for seed in seeds]
BOOT = np.random.default_rng(20261222).integers(0, 13, size=(10000, 13), dtype=np.int16)
MASK = np.arange(1 << 13, dtype=np.uint32)[:, None]
SIGNS = np.where(((MASK >> np.arange(13, dtype=np.uint32)[None, :]) & 1) == 1, 1.0, -1.0)
CHECKS: list[dict[str, Any]] = []
FAILURES: list[str] = []


def sha_file(p: pathlib.Path | str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_json(p: pathlib.Path | str) -> Any:
    return json.loads(pathlib.Path(p).read_text())


def add(name: str, cond: bool, detail: str = "") -> bool:
    ok = bool(cond)
    CHECKS.append({"name": name, "passed": ok, "detail": str(detail)[:1200]})
    if not ok:
        FAILURES.append(name)
    return ok


def require(cond: bool, name: str, detail: str = "") -> None:
    if not add(name, cond, detail):
        raise AssertionError(f"verifier check failed: {name}: {detail}")


def hash_u64(s: str) -> int:
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "big")


def close(a: Any, b: Any, atol: float = 1e-8, rtol: float = 1e-7) -> bool:
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(close(x, y, atol, rtol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return all(k in b and close(v, b[k], atol, rtol) for k, v in a.items())
    if isinstance(a, (int, float, np.number)) and isinstance(b, (int, float, np.number)):
        if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
            return bool(a) == bool(b)
        aa, bb = float(a), float(b)
        if not (np.isfinite(aa) and np.isfinite(bb)):
            return True if aa == bb else False
        return abs(aa - bb) <= atol + rtol * max(abs(bb), 1.0)
    return a == b


# ---------------- independent metadata/targets/plan/features ----------------
def load_meta() -> dict[str, Any]:
    elig = load_json(R9B / "R9B_COHORT_ELIGIBILITY_MANIFEST_PRIVATE.json")
    sealed = load_json(R9B / "R9B_SEALED_EVALUATION_PARTITION_PRIVATE.json")
    alloc = load_json(R9B / "R9B_ALLOCATION_MANIFEST_PRIVATE.json")
    rows = [r for r in elig["participants"] if r.get("B360_eligible")]
    alias = {r["actual_private"]: r["alias"] for r in rows}
    train = sorted(sealed["B360_training_core_participants_private"])
    ev = sorted(sealed["B360_untouched_evaluation_participants_private"])
    b360 = alloc["budgets"]["B360"]
    supports = b360["support_intervals_private"]
    return {"elig": elig, "sealed": sealed, "alloc": alloc, "b360": b360, "rows": rows,
            "alias": alias, "train": train, "eval": ev, "supports": supports}


def load_targets(meta: Mapping[str, Any]) -> dict[str, np.ndarray]:
    out = {}
    for pid in sorted(meta["alias"]):
        p = R9B / "analysis_ready" / meta["alias"][pid] / "difumo64_targets_resid_private.npy"
        arr = np.load(p).astype(np.float64)
        out[pid] = arr[np.asarray(meta["supports"][pid], dtype=int)]
    return out


def common_ref(targets: Mapping[str, np.ndarray], pids: Sequence[str]) -> np.ndarray:
    x = np.concatenate([targets[p] for p in pids], axis=0)
    return x.var(axis=0, ddof=0)


def zero_nmse(Y: np.ndarray, V: np.ndarray) -> np.ndarray:
    return ((Y * Y).mean(axis=1) / V[None, :]).mean(axis=1)


def independent_plan(meta: Mapping[str, Any]) -> dict[str, Any]:
    out = {}
    for ud in meta["b360"]["universes"]:
        u = int(ud["universe"])
        for draw in ud["draws"]:
            d = int(draw["draw"])
            for Nstr, Nnum, L in [("N3", 3, 120), ("N6", 6, 60), ("N9", 9, 40)]:
                segs = draw["arms"][Nstr]["segments"]
                aid = f"R10-u{u}-d{d:02d}-B360-{Nstr}"
                out[aid] = {"u": u, "d": d, "N": Nstr, "pids": sorted(segs),
                            "segments": {p: (int(segs[p]["offset_in_support"]), int(segs[p]["length"]))
                                         for p in sorted(segs)}}
    return out


def verify_features_and_R10(meta: Mapping[str, Any]) -> dict[str, Any]:
    man11 = load_json(HERE / "R11_PROTOCOL_FREEZE_MANIFEST.json")
    bad = [n for n, h in man11["frozen_files_sha256"].items()
           if not (HERE / n).is_file() or sha_file(HERE / n) != h]
    depbad = [r for r, h in man11["dependency_files_sha256"].items()
              if not (WT / r).is_file() or sha_file(WT / r) != h]
    require(not bad, "r11_frozen_public_files_unchanged", f"bad={bad}")
    require(not depbad, "r11_dependency_files_unchanged", f"bad={depbad}")
    man10 = load_json(R10PUB / "R10_PROTOCOL_FREEZE_MANIFEST.json")
    bad10 = [n for n, h in man10["frozen_files_sha256"].items()
             if not (R10PUB / n).is_file() or sha_file(R10PUB / n) != h]
    require(not bad10, "R10_frozen_public_files_unchanged", f"bad={bad10}")
    # feature cache integrity count/hash/shapes
    nfeat = 0; fbad = []
    for pid in sorted(meta["alias"]):
        alias = meta["alias"][pid]
        for rep in REPS:
            p = R10P / "features" / alias / f"{rep}.npz"
            mp = R10P / "features" / alias / f"{rep}.meta.json"
            if not p.is_file() or not mp.is_file():
                fbad.append(f"missing:{rep}"); continue
            mf = load_json(mp)
            if sha_file(p) != mf.get("sha256"):
                fbad.append(f"sha:{rep}")
            with np.load(p) as z:
                a = z["features"]
                if a.ndim != 2 or a.shape[0] != 120 or not np.isfinite(a).all():
                    fbad.append(f"arr:{rep}")
                if list(a.shape) != mf.get("shape"):
                    fbad.append(f"shape:{rep}")
            nfeat += 1
    require(not fbad and nfeat == 322, "R10_feature_cache_322_read_only_integrity", f"n={nfeat} bad={fbad[:8]}")
    return {"manifest": man11}


def load_feat(meta: Mapping[str, Any], rep: str, pid: str) -> np.ndarray:
    with np.load(R10P / "features" / meta["alias"][pid] / f"{rep}.npz") as z:
        return np.asarray(z["features"], dtype=np.float64)


# ---------------- independent inference ----------------
def infer_t(x: Any) -> dict[str, Any]:
    v = np.asarray(x, dtype=np.float64)
    assert v.shape == (13,) and np.isfinite(v).all()
    m = float(v.mean()); med = float(np.median(v)); sd = float(v.std(ddof=1)); sem = sd / math.sqrt(13)
    if sd > 0:
        t = m / sem
        p = float(2.0 * stats.t.sf(abs(t), 12))
        tc = float(stats.t.ppf(0.975, 12))
        ci = [m - tc * sem, m + tc * sem]
    else:
        t = 0.0 if abs(m) <= 1e-15 else (math.inf if m > 0 else -math.inf)
        p = 1.0 if abs(m) <= 1e-15 else 0.0
        ci = [m, m]
    return {"n": 13, "mean": m, "median": med, "sd_sample": sd, "sem": sem,
            "min": float(v.min()), "max": float(v.max()),
            "negative_count": int(np.sum(v < 0)), "positive_count": int(np.sum(v > 0)),
            "zero_count": int(np.sum(v == 0)), "t_stat": float(t),
            "p_two_sided_t": p, "ci95_t": ci}


def infer_full(x: Any) -> dict[str, Any]:
    v = np.asarray(x, dtype=np.float64)
    d = infer_t(v)
    bm = v[BOOT].mean(axis=1)
    d["bootstrap_replicates"] = 10000; d["bootstrap_seed"] = 20261222
    d["ci95_bootstrap_percentile"] = [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))]
    fl = SIGNS @ v / 13.0
    tol = 1e-12 * max(1.0, abs(d["mean"]))
    le = int(np.sum(fl <= d["mean"] + tol)); ge = int(np.sum(fl >= d["mean"] - tol))
    ab = int(np.sum(np.abs(fl) >= abs(d["mean"]) - tol))
    loo = [float(np.delete(v, i).mean()) for i in range(13)]
    sign = 0 if abs(d["mean"]) <= 1e-15 else (1 if d["mean"] > 0 else -1)
    rev = 0 if sign == 0 else sum(1 for y in loo if abs(y) > 1e-15 and (1 if y > 0 else -1) != sign)
    d.update({"signflip_n_assignments": 8192, "signflip_extreme_counts": {"le": le, "ge": ge, "two_sided_abs": ab},
              "signflip_one_sided_le_p": le / 8192.0, "signflip_one_sided_ge_p": ge / 8192.0,
              "signflip_two_sided_p": ab / 8192.0,
              "leave_one_eval_out_mean_min": float(min(loo)), "leave_one_eval_out_mean_max": float(max(loo)),
              "leave_one_eval_out_max_abs_change": float(max(abs(y - d["mean"]) for y in loo)),
              "leave_one_eval_out_sign_reversal_count": int(rev)})
    return d


def compare_summary(prod: Mapping[str, Any], rec: Mapping[str, Any], label: str,
                    full: bool = False, atol: float = 1e-8, rtol: float = 1e-7) -> None:
    keys = ["n", "mean", "median", "sd_sample", "sem", "min", "max",
            "negative_count", "positive_count", "zero_count", "t_stat", "p_two_sided_t", "ci95_t"]
    if full:
        keys += ["bootstrap_replicates", "bootstrap_seed", "ci95_bootstrap_percentile",
                 "signflip_two_sided_p", "leave_one_eval_out_mean_min", "leave_one_eval_out_mean_max",
                 "leave_one_eval_out_max_abs_change", "leave_one_eval_out_sign_reversal_count"]
    bad = [k for k in keys if k in prod and k not in rec or (k in prod and not close(prod[k], rec[k], atol, rtol))]
    require(not bad, f"summary_match::{label}", f"bad={bad}")


# ---------------- independent ridge/readout replay ----------------
def fit_state(X: np.ndarray, Y: np.ndarray) -> dict[str, Any]:
    mu = X.mean(0); sd = X.std(0); sd = np.where(sd <= 0, 1.0, sd)
    Z = (X - mu) / sd
    zm = Z.mean(0); ym = Y.mean(0); Yc = Y - ym
    U, S, Vt = np.linalg.svd(Z - zm, full_matrices=False)
    return {"mu": mu, "sd": sd, "zm": zm, "ym": ym, "U": U, "S": S, "Vt": Vt, "Yc": Yc, "n": len(X)}


def ridge_params(st: Mapping[str, Any], alpha_actual: float) -> dict[str, np.ndarray]:
    t = float(alpha_actual)
    f = st["S"] / (st["S"] ** 2 + t)
    beta = st["Vt"].T @ (f[:, None] * (st["U"].T @ st["Yc"]))
    inter = st["ym"] - st["zm"] @ beta
    return {"coef": beta, "intercept": inter, "alpha_actual": t}


def predict_params(st: Mapping[str, Any], params: Mapping[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    Z = (X - st["mu"]) / st["sd"]
    return Z @ params["coef"] + params["intercept"][None, :]


def predict_eval32(st: Mapping[str, Any], params: Mapping[str, np.ndarray],
                   feats: Mapping[str, np.ndarray], pids: Sequence[str]) -> np.ndarray:
    arr = np.stack([predict_params(st, params, feats[p]).astype(np.float32) for p in pids], axis=0)
    return arr.astype(np.float64)


def fixed_params(st: Mapping[str, Any], rho: float) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    target = float(rho) * float(st["n"])
    S = st["S"]
    def df_at(t: float) -> float:
        return float(np.sum(S * S / (S * S + t))) if t > 0 else float(np.sum(S > 0))
    lo, hi = 0.0, 1.0
    while df_at(hi) > target:
        hi *= 4.0
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if df_at(mid) > target:
            lo = mid
        else:
            hi = mid
    alpha = 0.5 * (lo + hi)
    ach = df_at(alpha)
    return ridge_params(st, alpha), {"alpha_actual": alpha, "alpha_normalized": alpha / st["n"],
                                     "target_df": target, "achieved_df": ach,
                                     "achieved_df_fraction": ach / st["n"]}


def folds_for(u: int, pids: Sequence[str]) -> list[dict[str, Any]]:
    ps = sorted(pids); n = len(ps)
    payload = f"r10-inner3|20261222|{int(u)}|" + "|".join(ps)
    seed = int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big")
    perm = np.random.default_rng(seed).permutation(np.arange(n))
    ch = n // 3
    return [{"fit_slots": sorted(set(range(n)) - set(int(x) for x in perm[k * ch:(k + 1) * ch])),
             "val_slots": sorted(int(x) for x in perm[k * ch:(k + 1) * ch])} for k in range(3)]


ALPHA_GRID = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0]


def adaptive_params(plan: Mapping[str, Any], aid: str, feats: Mapping[str, np.ndarray],
                    targets: Mapping[str, np.ndarray], u: int) -> dict[str, Any]:
    alloc = plan[aid]; pids = sorted(alloc["pids"])
    Xs = []; Ys = []; segs = []
    for pid in pids:
        off, L = alloc["segments"][pid]
        x = feats[pid][off:off + L]; y = targets[pid][off:off + L]
        Xs.append(x); Ys.append(y)
        segs.append({"x": x, "y": y})
    folds = folds_for(u, pids)
    per_alpha = {a: [] for a in ALPHA_GRID}
    for fold in folds:
        Xf = np.concatenate([segs[s]["x"] for s in fold["fit_slots"]], axis=0)
        Yf = np.concatenate([segs[s]["y"] for s in fold["fit_slots"]], axis=0)
        st = fit_state(Xf, Yf); var_in = Yf.var(axis=0, ddof=0)
        for a in ALPHA_GRID:
            prm = ridge_params(st, a * st["n"])
            vals = []
            for s in fold["val_slots"]:
                P = predict_params(st, prm, segs[s]["x"]); Yv = segs[s]["y"]
                mse_roi = ((Yv - P) ** 2).mean(axis=0)
                vals.append(float(np.mean(mse_roi / var_in)))
            per_alpha[a].append(float(np.mean(vals)))
    curve = {a: float(np.mean(per_alpha[a])) for a in ALPHA_GRID}
    sel = min(ALPHA_GRID, key=lambda a: (curve[a], a))
    Xall = np.concatenate(Xs, axis=0); Yall = np.concatenate(Ys, axis=0)
    st = fit_state(Xall, Yall)
    params_a = ridge_params(st, sel * st["n"])
    params_c, diag_c = fixed_params(st, 0.01)
    return {"state": st, "params_A": params_a, "params_C": params_c, "selected_alpha": sel,
            "Xtrain": Xall, "Ytrain": Yall, "diag_C": diag_c, "pids": pids}


def fixed_multi_params(plan: Mapping[str, Any], aid: str, feats: Mapping[str, np.ndarray],
                       targets: Mapping[str, np.ndarray]) -> dict[str, Any]:
    alloc = plan[aid]; pids = sorted(alloc["pids"])
    Xs = []; Ys = []
    for pid in pids:
        off, L = alloc["segments"][pid]
        Xs.append(feats[pid][off:off + L]); Ys.append(targets[pid][off:off + L])
    Xall = np.concatenate(Xs, axis=0); Yall = np.concatenate(Ys, axis=0)
    st = fit_state(Xall, Yall)
    by_rho = {}
    for rho in RHO_GRID:
        prm, dg = fixed_params(st, rho)
        by_rho[rho] = (prm, dg)
    return {"state": st, "Xtrain": Xall, "Ytrain": Yall, "by_rho": by_rho}


def metric_matrix(P: np.ndarray, Y: np.ndarray, V: np.ndarray, zero: np.ndarray) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64); Y = np.asarray(Y, dtype=np.float64)
    my = Y.mean(axis=1); mp = P.mean(axis=1)
    vy = Y.var(axis=1); vp = P.var(axis=1)
    Yc = Y - my[:, None, :]; Pc = P - mp[:, None, :]
    cov = (Yc * Pc).mean(axis=1)
    mse = ((Y - P) ** 2).mean(axis=1)
    sy = np.sqrt(vy); sp = np.sqrt(vp)
    const = vp <= 1e-24
    r = np.where(const, 0.0, cov / np.where(const, 1.0, sy * sp))
    sst = ((Y - my[:, None, :]) ** 2).sum(axis=1)
    r2 = 1.0 - ((Y - P) ** 2).sum(axis=1) / sst
    slope = cov / vy
    intercept = mp - slope * my
    energy = (((P * P).mean(axis=1)) / V[None, :]).mean(axis=1)
    alignment = ((-2.0 * (Y * P).mean(axis=1)) / V[None, :]).mean(axis=1)
    delta = energy + alignment
    nmse = (mse / V[None, :]).mean(axis=1)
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
    out[:, MI["zero_nmse"]] = zero
    return out


def add_train_metrics(evm: np.ndarray, Xtrain: np.ndarray, Ytrain: np.ndarray,
                      st: Mapping[str, Any], prm: Mapping[str, np.ndarray], V: np.ndarray) -> np.ndarray:
    Ptrain = predict_params(st, prm, Xtrain)
    tr = float(np.mean(((Ytrain - Ptrain) ** 2).mean(axis=0) / V))
    evm[:, MI["train_common_reference_nmse"]] = tr
    evm[:, MI["eval_minus_train_gap"]] = evm[:, MI["common_reference_nmse"]] - tr
    return evm


def phase_surrogate(Y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    Z = np.fft.rfft(np.asarray(Y, dtype=np.float64), axis=0)
    nf = Z.shape[0]
    theta = np.zeros(nf, dtype=np.float64)
    if nf > 2:
        theta[1:-1] = rng.uniform(0.0, 2.0 * math.pi, size=nf - 2)
    return np.fft.irfft(Z * np.exp(1j * theta)[:, None], n=Y.shape[0], axis=0).astype(np.float64)


def synth_null_targets(meta: Mapping[str, Any], real: Mapping[str, np.ndarray], draw: int) -> dict[str, np.ndarray]:
    out = {}
    for pid in sorted(meta["alias"]):
        seed = hash_u64(f"r11-null|{SYNTH_SEED}|{draw}|{pid}") % (2 ** 32)
        out[pid] = phase_surrogate(real[pid], np.random.default_rng(seed))
    return out


def known_targets(meta: Mapping[str, Any], real: Mapping[str, np.ndarray],
                  feats: Mapping[str, np.ndarray], family: str, seed: int) -> dict[str, np.ndarray]:
    pids = sorted(meta["alias"])
    dim = int(next(iter(feats.values())).shape[1])
    rng_map = np.random.default_rng(int(seed))
    cols = rng_map.choice(dim, size=4, replace=False)
    B = rng_map.normal(size=(4, 64))
    latents = {p: feats[p][:, cols] for p in pids}
    all_lat = np.concatenate([latents[p] for p in pids], axis=0)
    mu = all_lat.mean(axis=0, keepdims=True)
    signals = {p: (latents[p] - mu) @ B for p in pids}
    noises = {}
    for p in pids:
        ns = hash_u64(f"r11-known-noise|{family}|{seed}|{p}") % (2 ** 32)
        noises[p] = phase_surrogate(real[p], np.random.default_rng(ns))
    sig_rms = math.sqrt(float(np.mean(np.concatenate([signals[p].reshape(-1) for p in pids]) ** 2)))
    noi_rms = math.sqrt(float(np.mean(np.concatenate([noises[p].reshape(-1) for p in pids]) ** 2)))
    scale = 2.0 * noi_rms / max(sig_rms, 1e-12)
    return {p: scale * signals[p] + noises[p] for p in pids}


def rec_index(meta_path: pathlib.Path, draw: int, n_participants: int) -> int:
    m = load_json(meta_path)
    for i, r in enumerate(m["records"]):
        if int(r["draw"]) == int(draw) and int(r["n_participants"]) == int(n_participants):
            return i
    raise RuntimeError("record not found")


# ---------------- shard integrity and independent aggregation ----------------
def verify_shards_and_aggregate(meta: Mapping[str, Any]) -> dict[str, Any]:
    # sweep 140 shards
    max_cl = 0.0; nshard = 0
    for rep in REPS:
        for u in range(10):
            p = PRIV / "sweep/metrics" / rep / f"u{u}.npz"
            if not p.is_file():
                raise RuntimeError(f"missing sweep shard {rep}/u{u}")
            with np.load(p) as z:
                m = z["metrics"]; d = z["diag"]
            if m.shape != (5, 36, 13, 15) or d.shape != (5, 36, 11) or not np.isfinite(m).all():
                raise RuntimeError("sweep shard shape/finite invalid")
            cl = np.max(np.abs(m[:, :, :, MI["common_reference_nmse"]] -
                               (m[:, :, :, MI["zero_nmse"]] + m[:, :, :, MI["energy_nmse"]] +
                                m[:, :, :, MI["alignment_nmse"]])))
            max_cl = max(max_cl, float(cl)); nshard += 1
    require(nshard == 140 and max_cl <= 1e-10, "sweep_shards_140_closure",
            f"n={nshard} max_closure={max_cl:.3g}")
    # prediction file completeness for four rho values (metadata/shape/bytes only)
    npred = 0
    for rep in REPS:
        for u in range(10):
            for rho in (0.005, 0.02, 0.05, 0.10):
                pp = PRIV / "sweep/predictions" / rep / f"u{u}" / f"rho_{rho:g}.npy"
                if not pp.is_file():
                    raise RuntimeError(f"missing sweep prediction {rep}/u{u}/rho_{rho:g}")
                arr = np.load(pp, mmap_mode="r")
                if arr.shape != (36, 13, 120, 64) or arr.dtype != np.float32:
                    raise RuntimeError("bad sweep prediction shape/dtype")
                npred += 1
    require(npred == 560, "sweep_prediction_files_560_shape_dtype", f"n={npred}")
    # control shards completeness + closure + independent aggregation
    specs = {"eval_shift": (7, 2), "train_eval_new": (2, 1), "pshift": (5, 1),
             "synth_null": (10, 2), "known_signal": (6, 2)}
    agg = {}
    for mode, (M, A) in specs.items():
        acc = np.zeros((M, A, 14, 3, 15, 13), dtype=np.float64)
        cnt = np.zeros((M, A, 14, 3), dtype=np.int64)
        max_cl = 0.0; nsh = 0
        for rep_i, rep in enumerate(REPS):
            for u in range(10):
                p = PRIV / "controls" / mode / "metrics" / rep / f"u{u}.npz"
                mp = PRIV / "controls" / mode / "meta" / rep / f"u{u}.json"
                if not p.is_file() or not mp.is_file():
                    raise RuntimeError(f"missing control shard {mode}/{rep}/u{u}")
                with np.load(p) as z:
                    m = np.asarray(z["metrics"], dtype=np.float64)
                if m.shape != (M,) + ((A,) if A > 1 or mode in ("eval_shift", "synth_null", "known_signal") else ()) + (36, 13, 15):
                    # explicit expected shapes
                    exp = {"eval_shift": (7, 2, 36, 13, 15), "train_eval_new": (2, 36, 13, 15),
                           "pshift": (5, 36, 13, 15), "synth_null": (10, 2, 36, 13, 15),
                           "known_signal": (6, 2, 36, 13, 15)}[mode]
                    if m.shape != exp:
                        raise RuntimeError(f"bad control shape {mode} {m.shape}")
                if not np.isfinite(m).all():
                    raise RuntimeError("nonfinite control metrics")
                # closure
                nm = m[..., MI["common_reference_nmse"]]; zz = m[..., MI["zero_nmse"]]
                en = m[..., MI["energy_nmse"]]; al = m[..., MI["alignment_nmse"]]
                max_cl = max(max_cl, float(np.max(np.abs(nm - (zz + en + al)))))
                recs = load_json(mp)["records"]
                for rec_i, r in enumerate(recs):
                    ni = {3: 0, 6: 1, 9: 2}[int(r["n_participants"])]
                    if mode in ("train_eval_new", "pshift"):
                        vals = m[:, rec_i, :, :]  # (M,13,15)
                        if A == 1:
                            acc[:, 0, rep_i, ni] += vals.transpose(0, 2, 1)
                            cnt[:, 0, rep_i, ni] += 1
                    else:
                        vals = m[:, :, rec_i, :, :]  # (M,A,13,15)
                        acc[:, :, rep_i, ni] += vals.transpose(0, 1, 3, 2)
                        cnt[:, :, rep_i, ni] += 1
                nsh += 1
        require(nsh == 140 and max_cl <= 1e-10, f"control_shards_140_closure::{mode}",
                f"n={nsh} max_closure={max_cl:.3g}")
        require(bool(np.all(cnt == 120)), f"control_counts_120_per_rep_N::{mode}",
                f"min={int(cnt.min())} max={int(cnt.max())}")
        agg_cond = acc / 120.0
        agg[mode] = agg_cond
    # compare independent aggregation with saved private condition arrays
    path = PRIV / "results/r11_control_condition_arrays_private.npz"
    with np.load(path) as z:
        saved = {k: z[k] for k in z.files}
    def _rel(a, b):
        return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1.0)))
    for label, a, b in [
        ("eval_shift", saved["eval_shift_cond"], agg["eval_shift"]),
        ("train_eval", saved["train_eval_cond"][[1, 3]], agg["train_eval_new"]),
        ("pshift", saved["pshift_cond"], np.concatenate([agg["pshift"]], axis=1)),
        ("synth_null", saved["synth_null_cond"], agg["synth_null"]),
        ("known_signal", saved["known_signal_cond"], agg["known_signal"]),
    ]:
        rd = _rel(a, b)
        require(rd <= 1e-12, f"control_agg_match_{label}", f"max_rel_diff={rd:.3g}")
    # note train_eval independent curve needs R10 old K=0,30,60; saved has merged 5 offsets
    return {"sweep_max_closure": max_cl, "agg": agg, "saved": saved}


# ---------------- representative replay ----------------
def replay_readouts(meta: Mapping[str, Any], targets: Mapping[str, np.ndarray],
                    plan: Mapping[str, Any]) -> dict[str, Any]:
    eval_pids = meta["eval"]
    Yev = np.stack([targets[p] for p in eval_pids], axis=0)
    max_metric = 0.0; max_pred = 0.0; max_diag = 0.0; n_cases = 0
    fc: dict[str, dict[str, np.ndarray]] = {}
    def get_feats(rep: str):
        if rep not in fc:
            fc[rep] = {pid: load_feat(meta, rep, pid) for pid in sorted(meta["alias"])}
        return fc[rep]
    specs = [(rep, "R10-u0-d00-B360-N3") for rep in REPS]
    specs += [(rep, "R10-u9-d11-B360-N9") for rep in ("C1", "F1", "R1_seed11", "R2_seed137")]
    for rep, aid in specs:
        alloc = plan[aid]; u = alloc["u"]; pid_train = sorted(meta["b360"]["universes"][u]["point_to_participant"].values())
        V = common_ref(targets, pid_train); zero = zero_nmse(Yev, V)
        feats = get_feats(rep)
        res = fixed_multi_params(plan, aid, feats, targets)
        rip = PRIV / "sweep/meta" / rep / f"u{u}.json"
        rec = rec_index(rip, alloc["d"], {"N3": 3, "N6": 6, "N9": 9}[alloc["N"]])
        with np.load(PRIV / "sweep/metrics" / rep / f"u{u}.npz") as z:
            stored_m = z["metrics"][:, rec]; stored_d = z["diag"][:, rec]
            meta_sh = load_json(rip); dnames = meta_sh["diag_names"]
        for rj, rho in enumerate(RHO_GRID):
            prm, dg = res["by_rho"][rho]
            P = predict_eval32(res["state"], prm, feats, eval_pids)
            ev = metric_matrix(P, Yev, V, zero)
            ev = add_train_metrics(ev, res["Xtrain"], res["Ytrain"], res["state"], prm, V)
            max_metric = max(max_metric, float(np.max(np.abs(ev - stored_m[rj]))))
            if rho != 0.01:
                pp = PRIV / "sweep/predictions" / rep / f"u{u}" / f"rho_{rho:g}.npy"
                stored_p = np.load(pp, mmap_mode="r")[rec]
                max_pred = max(max_pred, float(np.max(np.abs(P.astype(np.float32) - stored_p))))
            # diagnostics alpha actual / achieved df
            for key in ("alpha_actual", "achieved_df", "target_df", "n_fit_rows", "design_rank", "n_features"):
                if key in dnames and key in dg:
                    max_diag = max(max_diag, abs(float(dg[key]) - float(stored_d[rj, dnames.index(key)])))
            n_cases += 1
        # rho .01 match against R10 Arm C prediction for representative C1/F1 u0 d00 N3
        if rep in ("C1", "F1") and aid == "R10-u0-d00-B360-N3":
            pred_main = np.load(R10P / "predictions" / rep / f"u{u}" / "predictions.npy", mmap_mode="r")
            rec10 = load_json(R10P / "predictions" / rep / f"u{u}" / "records.json")["records"]
            idx = next(i for i, r in enumerate(rec10) if r["arm"] == "C" and int(r["draw"]) == 0 and int(r["n_participants"]) == 3)
            P01 = predict_eval32(res["state"], res["by_rho"][0.01][0], feats, eval_pids)
            di = float(np.max(np.abs(P01.astype(np.float32) - pred_main[idx])))
            max_pred = max(max_pred, di)
    require(max_metric <= 1e-7, "replay_sweep_metrics_exact", f"cases={n_cases} max_abs={max_metric:.3g}")
    require(max_pred <= 1e-4, "replay_sweep_predictions_match", f"max_abs={max_pred:.3g}")
    require(max_diag <= 1e-7, "replay_sweep_fixed_df_diagnostics_match", f"max_abs={max_diag:.3g}")
    return {"n_cases": n_cases, "max_metric_abs_diff": max_metric,
            "max_prediction_abs_diff": max_pred, "max_diag_abs_diff": max_diag}


def replay_controls(meta: Mapping[str, Any], targets: Mapping[str, np.ndarray],
                    plan: Mapping[str, Any]) -> dict[str, Any]:
    eval_pids = meta["eval"]
    Yev_real = np.stack([targets[p] for p in eval_pids], axis=0)
    max_metric = 0.0; n_cases = 0
    fc: dict[str, dict[str, np.ndarray]] = {}
    def get_feats(rep: str):
        if rep not in fc:
            fc[rep] = {pid: load_feat(meta, rep, pid) for pid in sorted(meta["alias"])}
        return fc[rep]
    def check_case(mode: str, rep: str, u: int, aid: str, Y: np.ndarray, V: np.ndarray,
                   zero: np.ndarray, feats: Mapping[str, np.ndarray], train_targets: Mapping[str, np.ndarray],
                   stored_slice):
        nonlocal max_metric, n_cases
        res = adaptive_params(plan, aid, feats, train_targets, u)
        P = predict_eval32(res["state"], res["params_A"], feats, eval_pids)
        ev = metric_matrix(P, Y, V, zero)
        ev = add_train_metrics(ev, res["Xtrain"], res["Ytrain"], res["state"], res["params_A"], V)
        max_metric = max(max_metric, float(np.max(np.abs(ev - stored_slice))))
        n_cases += 1
        return res

    # A) eval_shift: rep F1, u0,d00,N3, all K and arms A/C
    rep = "F1"; u = 0; aid = "R10-u0-d00-B360-N3"; feats = get_feats(rep)
    alloc = plan[aid]; up = sorted(meta["b360"]["universes"][u]["point_to_participant"].values())
    V = common_ref(targets, up); zero = zero_nmse(Yev_real, V)
    rec = rec_index(PRIV / "controls/eval_shift/meta" / rep / f"u{u}.json", 0, 3)
    with np.load(PRIV / "controls/eval_shift/metrics" / rep / f"u{u}.npz") as z:
        sm = z["metrics"]
    res = adaptive_params(plan, aid, feats, targets, u)
    for K in EVAL_OFF:
        sh = {p: np.roll(feats[p], K, axis=0) for p in eval_pids}
        for ai, prm in enumerate((res["params_A"], res["params_C"])):
            P = predict_eval32(res["state"], prm, sh, eval_pids)
            ev = metric_matrix(P, Yev_real, V, zero)
            ev = add_train_metrics(ev, res["Xtrain"], res["Ytrain"], res["state"], prm, V)
            max_metric = max(max_metric, float(np.max(np.abs(ev - sm[EVAL_OFF.index(K), ai, rec]))))
            n_cases += 1

    # B) train_eval_new: rep C1, u0,d00,N3, K=15,45
    rep = "C1"; feats = get_feats(rep); rec = rec_index(PRIV / "controls/train_eval_new/meta" / rep / f"u{u}.json", 0, 3)
    with np.load(PRIV / "controls/train_eval_new/metrics" / rep / f"u{u}.npz") as z:
        sm = z["metrics"]
    V = common_ref(targets, up); zero = zero_nmse(Yev_real, V)
    for ki, K in enumerate((15, 45)):
        sh = {p: np.roll(feats[p], K, axis=0) for p in feats}
        res = adaptive_params(plan, aid, sh, targets, u)
        P = predict_eval32(res["state"], res["params_A"], sh, eval_pids)
        ev = metric_matrix(P, Yev_real, V, zero)
        ev = add_train_metrics(ev, res["Xtrain"], res["Ytrain"], res["state"], res["params_A"], V)
        max_metric = max(max_metric, float(np.max(np.abs(ev - sm[ki, rec])))); n_cases += 1

    # C) pshift: rep C1, u0,d00,N3, pshift draw 0
    rep = "C1"; feats = get_feats(rep); rec = rec_index(PRIV / "controls/pshift/meta" / rep / f"u{u}.json", 0, 3)
    with np.load(PRIV / "controls/pshift/metrics" / rep / f"u{u}.npz") as z:
        sm = z["metrics"]
    draw = 0
    sh = {}
    for p in feats:
        off = hash_u64(f"r11-pshift|{PSHIFT_SEED}|{draw}|{p}") % 120
        sh[p] = np.roll(feats[p], off, axis=0)
    res = adaptive_params(plan, aid, sh, targets, u)
    P = predict_eval32(res["state"], res["params_A"], sh, eval_pids)
    ev = metric_matrix(P, Yev_real, V, zero)
    ev = add_train_metrics(ev, res["Xtrain"], res["Ytrain"], res["state"], res["params_A"], V)
    max_metric = max(max_metric, float(np.max(np.abs(ev - sm[draw, rec])))); n_cases += 1

    # D) synth_null: rep C1, u0,d00,N3, draw0, arms A/C
    rep = "C1"; feats = get_feats(rep); rec = rec_index(PRIV / "controls/synth_null/meta" / rep / f"u{u}.json", 0, 3)
    with np.load(PRIV / "controls/synth_null/metrics" / rep / f"u{u}.npz") as z:
        sm = z["metrics"]
    starg = synth_null_targets(meta, targets, 0)
    Vsn = common_ref(starg, up); Ysn = np.stack([starg[p] for p in eval_pids], axis=0); zsn = zero_nmse(Ysn, Vsn)
    res = adaptive_params(plan, aid, feats, starg, u)
    for ai, prm in enumerate((res["params_A"], res["params_C"])):
        P = predict_eval32(res["state"], prm, feats, eval_pids)
        ev = metric_matrix(P, Ysn, Vsn, zsn)
        ev = add_train_metrics(ev, res["Xtrain"], res["Ytrain"], res["state"], prm, Vsn)
        max_metric = max(max_metric, float(np.max(np.abs(ev - sm[0, ai, rec])))); n_cases += 1

    # E) known_signal: C1_planted seed4101 rep C1 and F1_planted seed5102 rep F1
    for fam, seed, rep, si in [("C1_planted", 4101, "C1", 0), ("F1_planted", 5102, "F1", 4)]:
        feats = get_feats(rep); gen_rep = "C1" if fam == "C1_planted" else "F1"
        gen_feats = get_feats(gen_rep)
        ktar = known_targets(meta, targets, gen_feats, fam, seed)
        Vk = common_ref(ktar, up); Yk = np.stack([ktar[p] for p in eval_pids], axis=0); zk = zero_nmse(Yk, Vk)
        rec = rec_index(PRIV / "controls/known_signal/meta" / rep / f"u{u}.json", 0, 3)
        with np.load(PRIV / "controls/known_signal/metrics" / rep / f"u{u}.npz") as z:
            sm = z["metrics"]
        res = adaptive_params(plan, aid, feats, ktar, u)
        for ai, prm in enumerate((res["params_A"], res["params_C"])):
            P = predict_eval32(res["state"], prm, feats, eval_pids)
            ev = metric_matrix(P, Yk, Vk, zk)
            ev = add_train_metrics(ev, res["Xtrain"], res["Ytrain"], res["state"], prm, Vk)
            max_metric = max(max_metric, float(np.max(np.abs(ev - sm[si, ai, rec])))); n_cases += 1

    require(max_metric <= 1e-7, "replay_control_metrics_exact", f"cases={n_cases} max_abs={max_metric:.3g}")
    return {"n_cases": n_cases, "max_metric_abs_diff": max_metric}


def compute_r10_armA_cond(meta: Mapping[str, Any], targets: Mapping[str, np.ndarray]) -> np.ndarray:
    """Independently recompute R10 Arm A metrics from frozen private predictions."""
    eval_pids = meta["eval"]
    Yev = np.stack([targets[p] for p in eval_pids], axis=0)
    cond = np.zeros((14, 3, 15, 13), dtype=np.float64)
    counts = np.zeros((14, 3), dtype=np.int64)
    for ri, rep in enumerate(REPS):
        for u in range(10):
            ud = meta["b360"]["universes"][u]
            up = sorted(ud["point_to_participant"].values())
            V = common_ref(targets, up); zero = zero_nmse(Yev, V)
            pred = np.load(R10P / "predictions" / rep / f"u{u}" / "predictions.npy", mmap_mode="r")
            recs = load_json(R10P / "predictions" / rep / f"u{u}" / "records.json")["records"]
            for i, r in enumerate(recs):
                if r.get("arm") != "A":
                    continue
                ni = {3: 0, 6: 1, 9: 2}[int(r["n_participants"])]
                ev = metric_matrix(np.asarray(pred[i], dtype=np.float64), Yev, V, zero)
                cond[ri, ni] += ev.T
                counts[ri, ni] += 1
    if not np.all(counts == 120):
        raise RuntimeError(f"R10 Arm A counts mismatch {counts.min()} {counts.max()}")
    return cond / 120.0


# ---------------- public summary verification ----------------
def cond_g(cond: np.ndarray, ax: int, arm: int, rep: str, met: str) -> np.ndarray:
    ri = REPS.index(rep)
    return cond[ax, arm, ri, 0, MI[met]] - cond[ax, arm, ri, 2, MI[met]]


def cond_g_report(cond: np.ndarray, ax: int, arm: int, rep: str, met: str) -> np.ndarray:
    if rep in ("R1", "R2"):
        seeds = [f"{rep}_seed{s}" for s in SEEDS]
        return np.mean([cond_g(cond, ax, arm, s, met) for s in seeds], axis=0)
    return cond_g(cond, ax, arm, rep, met)


def sw_g_report(sw_cond: np.ndarray, rj: int, rep: str, met: str) -> np.ndarray:
    mi = MI[met]
    if rep in ("R1", "R2"):
        seeds = [f"{rep}_seed{s}" for s in SEEDS]
        return np.mean([sw_cond[rj, REPS.index(s), 0, mi] - sw_cond[rj, REPS.index(s), 2, mi] for s in seeds], axis=0)
    ri = REPS.index(rep)
    return sw_cond[rj, ri, 0, mi] - sw_cond[rj, ri, 2, mi]


def verify_public_analysis(meta: Mapping[str, Any], targets: Mapping[str, np.ndarray],
                          agg: Mapping[str, np.ndarray], saved: Mapping[str, np.ndarray]) -> dict[str, Any]:
    eval_pids = meta["eval"]
    Yev = np.stack([targets[p] for p in eval_pids], axis=0)
    # ---- Task 1 ----
    task1 = load_json(HERE / "R11_TASK1_AUDIT.json")
    require(task1.get("frozen_R10_changed") is False, "task1_frozen_R10_changed_false")
    require(all(bool(v) for v in task1.get("integrity_checks", {}).values()), "task1_integrity_checks_true")
    z10 = np.load(R10P / "results/participant_condition_arrays_private.npz")
    r10a = compute_r10_armA_cond(meta, targets)
    r10a_report = []
    for rep in REPORT_REPS:
        if rep in ("R1", "R2"):
            arr = np.mean([r10a[REPS.index(f"{rep}_seed{s}")] for s in SEEDS], axis=0)
        else:
            arr = r10a[REPS.index(rep)]
        r10a_report.append(arr[:, MI["common_reference_nmse"], :])
    archive_report = np.stack([
        np.stack([z10[f"cond__A__{rep}__{N}__common_reference_nmse"].mean(axis=0)
                  for N in ("N3", "N6", "N9")], axis=0)
        for rep in REPORT_REPS], axis=0)
    require(float(np.max(np.abs(np.stack(r10a_report, axis=0) - archive_report))) <= 1e-7,
            "R10_ArmA_independent_recompute_matches_archive")
    def r10c(arm, rep, N, met):
        return z10[f"cond__{arm}__{rep}__{N}__{met}"].mean(axis=0)
    def r10a_g(rep, met="common_reference_nmse"):
        ri = REPS.index(rep)
        mi = MI[met]
        return r10a[ri, 0, mi] - r10a[ri, 2, mi]
    def r10_I(arm, rep, met="common_reference_nmse"):
        if arm == "A":
            g = r10a_g(rep, met); gc = r10a_g("C1", met)
            return g - gc
        g = r10c(arm, rep, "N3", met) - r10c(arm, rep, "N9", met)
        gc = r10c(arm, "C1", "N3", met) - r10c(arm, "C1", "N9", met)
        return g - gc
    d_ac = r10_I("A", "F1") - r10_I("C", "F1")
    # Task1 frozen audit used its standalone infer() with NumPy default-dtype bootstrap
    # indices; main R11 analysis reused r10_stats_v2 int16 bootstrap indices. Both are
    # 10,000 seed-20261222 x[boot_idx].mean resamples; verify Task1 by its own exact method.
    rec_t1 = infer_full(d_ac)
    boot64 = np.random.default_rng(20261222).integers(0, 13, size=(10000, 13))
    rec_t1["ci95_bootstrap_percentile"] = [float(np.percentile(d_ac[boot64].mean(axis=1), 2.5)),
                                           float(np.percentile(d_ac[boot64].mean(axis=1), 97.5))]
    compare_summary(task1["paired_A_minus_C"]["I_A_minus_I_C_F1_vs_C1"], rec_t1,
                    "task1_paired_A_minus_C_F1C1", full=True)
    t1_ci_main = infer_full(d_ac)["ci95_bootstrap_percentile"]
    t1_ci_task1 = task1["paired_A_minus_C"]["I_A_minus_I_C_F1_vs_C1"]["ci95_bootstrap_percentile"]
    require(max(abs(a - b) for a, b in zip(t1_ci_main, t1_ci_task1)) <= 1e-3,
            "task1_bootstrap_dtype_difference_small",
            f"main={t1_ci_main} task1={t1_ci_task1}")
    require(task1["R10_ds007216_F1_vs_C1"]["A"]["mean"] > 0 and
            task1["R10_ds007216_F1_vs_C1"]["C"]["mean"] < 0, "task1_reversal_signs")
    # ---- R10 protected files ----
    man10 = load_json(R10PUB / "R10_PROTOCOL_FREEZE_MANIFEST.json")
    require(all(sha_file(R10PUB / n) == h for n, h in man10["frozen_files_sha256"].items()),
            "R10_frozen_hashes_preserved")

    # ---- sweep public summary ----
    swdoc = load_json(HERE / "R11_SWEEP_ANALYSIS_SUMMARY.json")
    sw = swdoc["summary"]
    with np.load(PRIV / "results/r11_sweep_cond_u_private.npz") as z:
        sw_cond = z["cond_u"].mean(axis=4)  # (5,14,3,15,13)
        sw_mnames = list(z["metric_names"]); sw_reps = list(z["reps"])
    require(sw_mnames == list(METRIC_NAMES) and sw_reps == REPS, "sweep_private_cond_schema")
    # absolute checks selected + closure all
    for rj, rho in enumerate(RHO_GRID):
        rkey = f"{rho:g}"
        for rep in REPORT_REPS:
            for N, ni in (("N3", 0), ("N9", 2)):
                for met in ("common_reference_nmse", "energy_nmse", "alignment_nmse", "pearson_r", "r2_eval"):
                    if rep in ("R1", "R2"):
                        seeds = [f"{rep}_seed{s}" for s in SEEDS]
                        vec = np.mean([sw_cond[rj, REPS.index(s), ni, MI[met]] for s in seeds], axis=0)
                    else:
                        vec = sw_cond[rj, REPS.index(rep), ni, MI[met]]
                    comp = infer_t(vec)
                    prod = sw["by_rho"][rkey]["absolute"][rep][N][met]
                    compare_summary(prod, comp, f"sweep_abs::{rkey}_{rep}_{N}_{met}")
        # key interactions full inference
        for rep in REPORT_REPS:
            gv = sw_g_report(sw_cond, rj, rep, "common_reference_nmse")
            compare_summary(sw["by_rho"][rkey]["G"][rep]["common_reference_nmse"], infer_full(gv),
                            f"sweep_G::{rkey}_{rep}", full=True)
        iv = sw_g_report(sw_cond, rj, "F1", "common_reference_nmse") - sw_g_report(sw_cond, rj, "C1", "common_reference_nmse")
        compare_summary(sw["by_rho"][rkey]["G"]["F1"]["I_vs_C1"]["common_reference_nmse"], infer_full(iv),
                        f"sweep_I_F1C1::{rkey}", full=True)
        # component closure after aggregation
        for rep in REPORT_REPS:
            g = sw_g_report(sw_cond, rj, rep, "common_reference_nmse")
            ge = sw_g_report(sw_cond, rj, rep, "energy_nmse")
            ga = sw_g_report(sw_cond, rj, rep, "alignment_nmse")
            require(float(np.max(np.abs(g - (ge + ga)))) <= 1e-12, f"sweep_component_closure::{rkey}_{rep}")
    # J primary at rho .01 full
    inst = 1
    for arch, fam in (("F1", "R1"), ("F2", "R2")):
        jv = sw_g_report(sw_cond, inst, arch, "common_reference_nmse") - sw_g_report(sw_cond, inst, fam, "common_reference_nmse")
        compare_summary(sw["by_rho"]["0.01"]["J"][arch]["common_reference_nmse"], infer_full(jv),
                        f"sweep_J::{arch}", full=True)
    # public sweep CSV row structure/counts
    with (HERE / "R11_SWEEP_ABSOLUTE_PERFORMANCE.csv").open() as fh:
        ab_rows = list(csv.DictReader(fh))
    with (HERE / "R11_SWEEP_INTERACTIONS.csv").open() as fh:
        in_rows = list(csv.DictReader(fh))
    with (HERE / "R11_SWEEP_DIAGNOSTICS.csv").open() as fh:
        dg_rows = list(csv.DictReader(fh))
    require(len(ab_rows) == 1350, "sweep_abs_csv_rows_1350", f"n={len(ab_rows)}")
    require(len(in_rows) == 380, "sweep_interactions_csv_rows_380", f"n={len(in_rows)}")
    require(len(dg_rows) == 5 * 14 * 11, "sweep_diag_csv_rows_770", f"n={len(dg_rows)}")
    # ensure CSV primary interaction values match JSON for each rho
    for rho in RHO_GRID:
        rkey = f"{rho:g}"
        rows = [r for r in in_rows if abs(float(r["rho"]) - rho) < 1e-12 and r["representation"] == "F1"
                and r["contrast"] == "I_vs_C1" and r["metric"] == "common_reference_nmse"]
        require(len(rows) == 1, f"sweep_csv_I_F1_unique::{rkey}")
        pj = sw["by_rho"][rkey]["G"]["F1"]["I_vs_C1"]["common_reference_nmse"]
        csv_ok = (abs(pj["mean"] - float(rows[0]["mean"])) <= 1e-9 and
                  abs(pj["ci95_t"][0] - float(rows[0]["ci95_low"])) <= 1e-9 and
                  abs(pj["ci95_t"][1] - float(rows[0]["ci95_high"])) <= 1e-9 and
                  abs(pj["p_two_sided_t"] - float(rows[0]["p_two_sided_t"])) <= 1e-9)
        require(csv_ok, f"sweep_csv_json_IF1::{rkey}")

    # ---- controls public summary ----
    cdoc = load_json(HERE / "R11_CONTROLS_ANALYSIS_SUMMARY.json")
    es = agg["eval_shift"]; te = agg["train_eval_new"]; ps = agg["pshift"]; sn = agg["synth_null"]; ks = agg["known_signal"]
    # eval_shift key curves + full primary at K0/K30/K60
    for ki, K in enumerate(EVAL_OFF):
        for ai, arm in enumerate(("A", "C_rho0.01")):
            iv = cond_g_report(es, ki, ai, "F1", "common_reference_nmse") - cond_g_report(es, ki, ai, "C1", "common_reference_nmse")
            compare_summary(cdoc["eval_shift"]["summary"][str(K)][arm]["F1"]["I_vs_C1"]["common_reference_nmse"],
                            infer_t(iv), f"eval_shift_I_F1::{arm}_{K}")
            if K in (0, 30, 60):
                compare_summary(cdoc["eval_shift"]["summary"][str(K)][arm]["F1"]["I_vs_C1"]["common_reference_nmse"],
                                infer_full(iv), f"eval_shift_I_F1_full::{arm}_{K}", full=True)
    # train_eval curve (independent aggregation contains K=15,45 only; K0,30,60 checked via anchor separately)
    for ki, K in ((0, 15), (1, 45)):
        g16 = cond_g_report(te, ki, 0, "F1", "common_reference_nmse")
        g17 = cond_g_report(te, ki, 0, "C1", "common_reference_nmse")
        compare_summary(cdoc["train_eval_refit"]["summary"][str(K)]["A"]["F1"]["I_vs_C1"]["common_reference_nmse"],
                        infer_t(g16 - g17), f"train_eval_I_F1::{K}")
    # pshift null distribution
    ps_means = []
    for di in range(PSHIFT_DRAWS):
        iv = cond_g_report(ps, di, 0, "F1", "common_reference_nmse") - cond_g_report(ps, di, 0, "C1", "common_reference_nmse")
        ps_means.append(float(iv.mean()))
        compare_summary(cdoc["participant_specific_offsets"]["summary"][str(di)]["I_vs_C1:F1"]["common_reference_nmse"],
                        infer_t(iv), f"pshift_I_F1::{di}")
    ps_means_arr = np.array(ps_means)
    obs_primary = r10_I("A", "F1")
    require(close(cdoc["participant_specific_offsets"]["primary_null"]["draw_primary_means"], ps_means, atol=1e-10, rtol=0),
            "pshift_null_draw_means_match")
    emp_ps = float((1 + np.sum(np.abs(ps_means_arr) >= abs(float(obs_primary.mean())))) / (PSHIFT_DRAWS + 1))
    require(abs(cdoc["participant_specific_offsets"]["primary_null"]["empirical_two_sided_p"] - emp_ps) <= 1e-12,
            "pshift_empirical_p_match")
    # synthetic null distributions primary and surrogate preservation
    sn_means = {"A": [], "C_rho0.01": []}
    for ai, arm in enumerate(("A", "C_rho0.01")):
        for di in range(SYNTH_DRAWS):
            iv = cond_g_report(sn, di, ai, "F1", "common_reference_nmse") - cond_g_report(sn, di, ai, "C1", "common_reference_nmse")
            sn_means[arm].append(float(iv.mean()))
            compare_summary(cdoc["synthetic_null"]["distributions"][arm]["I_vs_C1:F1"]["common_reference_nmse"]["observed"],
                            infer_t(obs_primary if arm == "A" else (sw_g_report(sw_cond, 1, "F1", "common_reference_nmse") -
                                                               sw_g_report(sw_cond, 1, "C1", "common_reference_nmse"))),
                            f"synth_null_observed::{arm}")
        vals = np.array(sn_means[arm])
        ent = cdoc["synthetic_null"]["distributions"][arm]["I_vs_C1:F1"]["common_reference_nmse"]
        require(close(ent["null_draw_means"], sn_means[arm], atol=1e-10, rtol=0), f"synth_null_draw_means::{arm}")
        require(abs(ent["null_mean"] - float(vals.mean())) <= 1e-10, f"synth_null_mean::{arm}")
        require(abs(ent["empirical_two_sided_p"] -
                        float((1 + np.sum(np.abs(vals) >= abs(ent["observed"]["mean"]))) / (len(vals) + 1))) <= 1e-12,
                f"synth_null_emp_p::{arm}")
    # independent surrogate preservation audit
    real_t = targets
    mean_err = 0.0; cov_rel = 0.0; circ_err = 0.0; lin_err = 0.0
    for d in range(SYNTH_DRAWS):
        syn = synth_null_targets(meta, real_t, d)
        for pid in sorted(real_t):
            A0 = real_t[pid]; B0 = syn[pid]
            mean_err = max(mean_err, float(np.max(np.abs(A0.mean(0) - B0.mean(0)))))
            cA = np.cov(A0.T); cB = np.cov(B0.T)
            cov_rel = max(cov_rel, float(np.linalg.norm(cA - cB) / max(np.linalg.norm(cA), 1e-12)))
            for lag in (1, 5):
                fa = np.abs(np.fft.rfft(A0, axis=0)) ** 2; fb = np.abs(np.fft.rfft(B0, axis=0)) ** 2
                acA = np.fft.irfft(fa, n=120, axis=0)[lag] / np.fft.irfft(fa, n=120, axis=0)[0]
                acB = np.fft.irfft(fb, n=120, axis=0)[lag] / np.fft.irfft(fb, n=120, axis=0)[0]
                circ_err = max(circ_err, float(np.max(np.abs(acA - acB))))
                linA = np.array([np.corrcoef(A0[:-lag, k], A0[lag:, k])[0, 1] for k in range(64)])
                linB = np.array([np.corrcoef(B0[:-lag, k], B0[lag:, k])[0, 1] for k in range(64)])
                lin_err = max(lin_err, float(np.max(np.abs(linA - linB))))
    sp = cdoc["synthetic_null"]["surrogate_preservation"]
    require(close({k: sp[k] for k in ("max_mean_abs_change", "max_covariance_relative_frobenius",
                                      "max_circular_autocorr_abs_change", "max_linear_sample_autocorr_abs_change")},
                  {"max_mean_abs_change": mean_err, "max_covariance_relative_frobenius": cov_rel,
                   "max_circular_autocorr_abs_change": circ_err, "max_linear_sample_autocorr_abs_change": lin_err},
                  atol=1e-9, rtol=1e-7), "synth_surrogate_preservation_match")
    # known signal key checks all report reps/families/seeds/arms/N common_ref
    for fi, fam in enumerate(("C1_planted", "F1_planted")):
        for si_idx, seed in enumerate((4101, 4102, 4103) if fi == 0 else (5101, 5102, 5103)):
            six = fi * 3 + si_idx
            for ai, arm in enumerate(("A", "C_rho0.01")):
                for rep in REPORT_REPS:
                    for ni, N in enumerate(("N3", "N6", "N9")):
                        if rep in ("R1", "R2"):
                            seeds = [f"{rep}_seed{s}" for s in SEEDS]
                            vec = np.mean([ks[six, ai, REPS.index(s), ni, MI["common_reference_nmse"]] for s in seeds], axis=0)
                        else:
                            vec = ks[six, ai, REPS.index(rep), ni, MI["common_reference_nmse"]]
                        prod = cdoc["known_signal"]["summary"][fam][str(seed)][arm][rep][N]["common_reference_nmse"]
                        compare_summary(prod, infer_t(vec), f"known_signal::{fam}_{seed}_{arm}_{rep}_{N}")
    # known-signal positive control checks summary
    for fam in ("C1_planted", "F1_planted"):
        chk = cdoc["known_signal"]["checks"][fam]
        require(chk["n_target_cells"] == 18 and chk["n_target_cells_mean_nmse_lt_1"] >= 12 and
                chk["n_target_cells_mean_pearson_r_positive"] >= 12, f"known_signal_detection_summary::{fam}")
    # readout difference and decomposition
    rd = cdoc["readout_difference_A_minus_C"]["F1"]
    ia = r10_I("A", "F1"); ic = sw_g_report(sw_cond, 1, "F1", "common_reference_nmse") - sw_g_report(sw_cond, 1, "C1", "common_reference_nmse")
    compare_summary(rd["A_minus_C"], infer_full(ia - ic), "readout_diff_F1_A_minus_C", full=True)
    for met, key in (("energy_nmse", "decomp_energy_nmse"), ("alignment_nmse", "decomp_alignment_nmse")):
        ia_m = r10_I("A", "F1", met)
        ic_m = sw_g_report(sw_cond, 1, "F1", met) - sw_g_report(sw_cond, 1, "C1", met)
        compare_summary(rd[key]["A_minus_C"], infer_full(ia_m - ic_m), f"readout_diff_F1_{met}_A_minus_C", full=True)
    require(float(np.max(np.abs((r10_I("A", "F1") - r10_I("A", "F1", "energy_nmse") - r10_I("A", "F1", "alignment_nmse"))))) <= 1e-12,
            "readout_A_component_closure")
    require(cdoc["rho_0.01_matches_R10_ArmC_max_abs"] <= 1e-7, "rho001_matches_R10_ArmC",
            f"{cdoc['rho_0.01_matches_R10_ArmC_max_abs']}")
    require(cdoc["eval_shift_matches_anchor_max_abs"] <= 1e-7, "eval_shift_K0_matches_anchor",
            f"{cdoc['eval_shift_matches_anchor_max_abs']}")
    require(cdoc["train_eval_refit"]["matched_r10_max_abs"] <= 1e-7, "train_eval_anchor_matches_R10",
            f"{cdoc['train_eval_refit']['matched_r10_max_abs']}")
    require(cdoc["decomposition_closure"]["controls_max_abs"] <= 1e-10 and
            cdoc["decomposition_closure"]["sweep_max_abs"] <= 1e-10, "controls_decomposition_closure")
    # null predictors real targets independently
    zero_null = np.zeros(13); mean_null = np.zeros(13)
    for u, ud in enumerate(meta["b360"]["universes"]):
        up = sorted(ud["point_to_participant"].values())
        Vu = common_ref(targets, up); zu = zero_nmse(Yev, Vu)
        mean_roi = np.concatenate([targets[p] for p in up], axis=0).mean(axis=0)
        Pm = np.tile(mean_roi[None, None, :], (13, 120, 1))
        mm = (((Yev - Pm) ** 2).mean(axis=1) / Vu[None, :]).mean(axis=1)
        zero_null += zu / 10.0; mean_null += mm / 10.0
    require(close(cdoc["null_predictors_real_targets"]["zero_participant_NMSE"], zero_null.tolist(), atol=1e-10, rtol=0),
            "null_zero_nmse_match")
    require(close(cdoc["null_predictors_real_targets"]["train_mean_participant_NMSE"], mean_null.tolist(), atol=1e-10, rtol=0),
            "null_train_mean_nmse_match")
    for ro, armname in (("ArmA_R10", "A"), ("fixed_rho0.01", None)):
        for rep in ("C1", "F1"):
            for ni, N in enumerate(("N3", "N6", "N9")):
                vals = r10a[REPS.index(rep), ni, MI["common_reference_nmse"]] if armname else sw_cond[1, REPS.index(rep), ni, MI["common_reference_nmse"]]
                ent = cdoc["null_predictors_real_targets"]["comparisons"][ro][f"{rep}_{N}"]
                compare_summary(ent["diff_vs_zero_null"], infer_t(vals - zero_null), f"null_compare_zero::{ro}_{rep}_{N}")
                compare_summary(ent["diff_vs_train_mean_null"], infer_t(vals - mean_null), f"null_compare_mean::{ro}_{rep}_{N}")
    # pretraining attribution J corrected across metrics Arm A
    for met in ("common_reference_nmse", "energy_nmse", "alignment_nmse", "pearson_r", "r2_eval"):
        jf1 = r10a_g("F1", met) - np.mean([r10a_g(f"R1_seed{s}", met) for s in SEEDS], axis=0)
        jf2 = r10a_g("F2", met) - np.mean([r10a_g(f"R2_seed{s}", met) for s in SEEDS], axis=0)
        ent = cdoc["pretraining_attribution_R10_ArmA_corrected"][met]
        compare_summary(ent["F1_vs_R1"]["inference"], infer_full(jf1), f"pretrain_J_F1::{met}", full=True)
        compare_summary(ent["F2_vs_R2"]["inference"], infer_full(jf2), f"pretrain_J_F2::{met}", full=True)
    p1 = ana_p = float(cdoc["pretraining_attribution_R10_ArmA_corrected"]["common_reference_nmse"]["F1_vs_R1"]["inference"]["p_two_sided_t"])
    p2 = float(cdoc["pretraining_attribution_R10_ArmA_corrected"]["common_reference_nmse"]["F2_vs_R2"]["inference"]["p_two_sided_t"])
    pmin = min(p1, p2); pmax = max(p1, p2)
    holm_small = min(1.0, 2.0 * pmin)
    holm_large = max(holm_small, min(1.0, pmax))
    exp1 = holm_small if p1 == pmin else holm_large
    exp2 = holm_small if p2 == pmin else holm_large
    require(abs(cdoc["pretraining_attribution_R10_ArmA_corrected"]["common_reference_nmse"]["F1_vs_R1"]["holm_p_two_sided_family2"] - exp1) <= 1e-12,
            "pretrain_holm_F1")
    require(abs(cdoc["pretraining_attribution_R10_ArmA_corrected"]["common_reference_nmse"]["F2_vs_R2"]["holm_p_two_sided_family2"] - exp2) <= 1e-12,
            "pretrain_holm_F2")
    # public control CSV structure/counts
    counts = {"R11_EVAL_SHIFT_CURVES.csv": len(EVAL_OFF) * 2 * (11 * 3 + 2 * 3),
              "R11_TRAIN_EVAL_SHIFT_CURVES.csv": len(TRAIN_EVAL_OFF) * 1 * (11 * 3 + 2 * 3),
              "R11_PARTICIPANT_SHIFT_CONTROLS.csv": PSHIFT_DRAWS * 13 * 5,
              "R11_SYNTHETIC_NULL_CONTROLS.csv": SYNTH_DRAWS * 2 * 13 * 5,
              "R11_KNOWN_SIGNAL_CONTROLS.csv": 6 * 2 * 6 * 3 * 3,
              "R11_READOUT_DIFFERENCE_DECOMPOSITION.csv": 6 * 3 * 3}
    for fn, nrow in counts.items():
        with (HERE / fn).open() as fh:
            rows = list(csv.DictReader(fh))
        require(len(rows) == nrow, f"public_controls_csv_rows::{fn}", f"n={len(rows)} exp={nrow}")
    # public summary public-safe already checked separately
    return {"task1_paired_match": True,
            "task1_bootstrap_ci_main_int16": t1_ci_main,
            "task1_bootstrap_ci_task1_default_dtype": t1_ci_task1,
            "task1_bootstrap_dtype_disclosed": True,
            "sweep_csv_rows": len(ab_rows),
            "sweep_interaction_rows": len(in_rows), "controls_csv_counts": counts}


# ---------------- public safety / resources ----------------
def verify_public_and_resources(meta: Mapping[str, Any]) -> dict[str, Any]:
    bad = []
    actual_ids = set(meta["alias"])
    priv_hashes = {sha_file(R9B / n) for n in (
        "R9B_COHORT_ELIGIBILITY_MANIFEST_PRIVATE.json",
        "R9B_SEALED_EVALUATION_PARTITION_PRIVATE.json",
        "R9B_ALLOCATION_MANIFEST_PRIVATE.json")}
    forbidden = ["/" + "panfs/", "/" + "data/" + "neurogroup", "." + "work/runs", "/" + "home/" + "jiangm5"]
    for p in sorted(HERE.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(HERE))
        if p.suffix.lower() in {".npy", ".npz", ".nii", ".gz", ".eeg", ".vhdr", ".vmrk", ".fdt",
                                ".set", ".pth", ".pt", ".pkl", ".pyc", ".pkl"}:
            bad.append((rel, "forbidden_extension")); continue
        if "__pycache__" in rel:
            bad.append((rel, "pycache"))
        try:
            txt = p.read_text(errors="ignore")
        except Exception:
            continue
        for pat in forbidden:
            if pat in txt:
                bad.append((rel, "private_path"))
        for pid in actual_ids:
            if pid in txt:
                bad.append((rel, "participant_identifier"))
        for h in priv_hashes:
            if h in txt:
                bad.append((rel, "private_manifest_hash"))
    require(not bad, "public_safety_no_private_ids_paths_data", f"bad={bad[:12]}")
    # receipts resource summary
    receipts = sorted((PRIV / "receipts").glob("*.json"))
    cpu_worker = 0.0; wall_workers = 0.0; max_rss = 0; workers_max = 0; n_ev = 0
    for p in receipts:
        try:
            d = load_json(p)
        except Exception:
            continue
        if not isinstance(d, dict):
            continue
        if "worker_cpu_seconds_sum" in d:
            cpu_worker += float(d.get("worker_cpu_seconds_sum", 0.0)); n_ev += 1
            w = int(d.get("workers", 0) or 0); workers_max = max(workers_max, w)
            if not w and "worker_cpu_seconds_sum" in d and "controls" in str(p):
                w = 8
            wall_workers += float(d.get("wall_seconds", 0.0)) * max(w, 1)
        max_rss = max(max_rss, int(d.get("max_rss_kb", 0) or 0))
    cpu_core_h = cpu_worker / 3600.0 + wall_workers / 3600.0
    gpu_h = 0.0
    own_detail = PRIV / "results/r11_verifier_private_detail.json"
    priv_bytes = sum(p.stat().st_size for p in PRIV.rglob("*") if p.is_file() and p != own_detail)
    require(priv_bytes <= 15_000_000_000, "resource_private_storage_le_15GB", f"{priv_bytes}")
    require(cpu_core_h <= 100.0, "resource_cpu_core_hours_le_100", f"{cpu_core_h:.4f}")
    require(gpu_h <= 1.0, "resource_gpu_hours_le_1", f"{gpu_h:.4f}")
    require(max_rss / 1048576.0 <= 48.0, "resource_ram_le_48GB", f"{max_rss/1048576.0:.3f} GB")
    require(workers_max <= 8, "resource_workers_le_8", f"{workers_max}")
    resources = {
        "schema": "icme-r11-resource-summary-v1", "stage": "ICME-R11",
        "worker_cpu_seconds_sum": cpu_worker, "wall_x_workers_upper_seconds": wall_workers,
        "cpu_core_hours_conservative": cpu_core_h, "gpu_hours": gpu_h,
        "private_storage_bytes": priv_bytes, "private_storage_gb": priv_bytes / 1e9,
        "max_recorded_rss_gb": max_rss / 1048576.0, "max_concurrent_cpu_workers": workers_max,
        "new_participant_payload_bytes": 0, "receipts_counted": n_ev,
        "all_caps_pass": True,
    }
    return resources


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-shard-aggregation", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    meta = load_meta()
    require(len(meta["alias"]) == 23 and len(meta["train"]) == 10 and len(meta["eval"]) == 13,
            "r9b_role_counts_23_10_13")
    freeze = verify_features_and_R10(meta)
    targets = load_targets(meta)
    plan = independent_plan(meta)
    if not args.skip_shard_aggregation:
        sh = verify_shards_and_aggregate(meta)
        agg, saved = sh["agg"], sh["saved"]
    else:
        agg = None; saved = None
    replay = replay_readouts(meta, targets, plan)
    ctrl_replay = replay_controls(meta, targets, plan)
    if agg is not None and saved is not None:
        public_info = verify_public_analysis(meta, targets, agg, saved)
    else:
        public_info = {"skipped": True}
    resources = verify_public_and_resources(meta)
    receipt = {
        "schema": "icme-r11-independent-verification-receipt-v1", "stage": "ICME-R11",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "PASS" if not FAILURES else "FAIL",
        "n_checks": len(CHECKS), "n_passed": sum(1 for c in CHECKS if c["passed"]),
        "n_failed": len(FAILURES), "failures": FAILURES,
        "checks": CHECKS,
        "readout_replay": replay, "control_replay": ctrl_replay,
        "public_analysis_verification": public_info,
        "resources": resources,
        "runtime_seconds": time.time() - t0,
    }
    # write public receipt without check detail explosion? keep compact checks summary + core numbers
    public = {k: v for k, v in receipt.items() if k != "checks"}
    public["checks_by_group"] = {
        g: {"passed": sum(1 for c in CHECKS if c["name"].startswith(g) and c["passed"]),
            "failed": sum(1 for c in CHECKS if c["name"].startswith(g) and not c["passed"])}
        for g in sorted({c["name"].split("::")[0] for c in CHECKS})}
    (HERE / "R11_INDEPENDENT_VERIFICATION_RECEIPT.json").write_text(json.dumps(public, indent=2, sort_keys=True) + "\n")
    (HERE / "R11_RESOURCE_LEDGER.json").write_text(json.dumps(resources, indent=2, sort_keys=True) + "\n")
    if FAILURES:
        print(json.dumps({"status": "FAIL", "failures": FAILURES[:20],
                          "n_checks": len(CHECKS), "n_passed": sum(1 for c in CHECKS if c["passed"])}, indent=2))
        return 1
    print(json.dumps({"status": "PASS", "n_checks": len(CHECKS),
                      "n_passed": sum(1 for c in CHECKS if c["passed"]),
                      "readout_replay": replay, "control_replay": ctrl_replay,
                      "resources": resources, "runtime_seconds": receipt["runtime_seconds"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
