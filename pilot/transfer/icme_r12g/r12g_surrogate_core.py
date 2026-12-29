#!/usr/bin/env python3
"""Shared surrogate/readout helpers for ICME-R12G Task 2 and Task 3."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

import r12g_engine as eng

COMP_COLS = (1, 2, 0)  # energy_nmse, alignment_nmse, nmse in METRIC_KEYS


def segments_y_only(manifest: Mapping[str, Any], alloc: str, Y_pool: np.ndarray):
    Yseg = {}
    if alloc == "N3":
        for slot, pid in enumerate(sorted(manifest["n3_pids"])):
            Yseg[slot] = np.asarray(Y_pool[pid, 0:120, :], dtype=np.float64)
    elif alloc == "N9":
        offs = manifest["n9_offsets"]
        for slot, pid in enumerate(range(9)):
            o = int(offs[pid])
            Yseg[slot] = np.asarray(Y_pool[pid, o:o + 40, :], dtype=np.float64)
    else:
        raise ValueError(alloc)
    return Yseg


def pair_interactions_r12f(caches, manifest, Ytr_train, Yev_eval, arms, V_fixed, V_alt,
                           feature_pair=("pl_p800", "iso_p800")) -> tuple[np.ndarray, np.ndarray]:
    """Return interactions (arms, 3 comps) for fixed and alt V on the R12F-style N3/N9 layout."""
    V_fixed = np.asarray(V_fixed, dtype=np.float64)
    V_alt = np.asarray(V_alt, dtype=np.float64)
    met_f = {}; met_r = {}
    for name in feature_pair:
        for alloc in ("N3", "N9"):
            Yseg = segments_y_only(manifest, alloc, Ytr_train)
            m, ma, cl, _ = eng.fast_eval_target(
                caches[(name, alloc)], Yseg, Yev_eval.reshape(-1, 64), V_fixed,
                arms=arms, n_eval=13, T=120, q=64, V_alt=V_alt)
            met_f[(name, alloc)] = m
            met_r[(name, alloc)] = ma
    n_arms = len(arms)
    out_f = np.zeros((n_arms, len(COMP_COLS)), dtype=np.float64)
    out_r = np.zeros_like(out_f)
    rn, fn = feature_pair
    for ai in range(n_arms):
        gf_r = met_f[(rn, "N3")][ai, :, :].mean(axis=0) - met_f[(rn, "N9")][ai, :, :].mean(axis=0)
        gf_f = met_f[(fn, "N3")][ai, :, :].mean(axis=0) - met_f[(fn, "N9")][ai, :, :].mean(axis=0)
        gr_r = met_r[(rn, "N3")][ai, :, :].mean(axis=0) - met_r[(rn, "N9")][ai, :, :].mean(axis=0)
        gr_f = met_r[(fn, "N3")][ai, :, :].mean(axis=0) - met_r[(fn, "N9")][ai, :, :].mean(axis=0)
        for ci, col in enumerate(COMP_COLS):
            out_f[ai, ci] = gf_r[col] - gf_f[col]
            out_r[ai, ci] = gr_r[col] - gr_f[col]
    return out_f, out_r


def build_caches_task2(feature_specs, manifest, design_idx: int, seed_prefix: str,
                       fixed_arms=("fixed_df_0.01", "fixed_norm_100"), p_total: int = 22):
    feats = {}; caches = {}
    for spec in feature_specs:
        name = spec["name"]
        X = __import__("r12g_dgp").generate_features_general(
            spec, __import__("r12g_common").hash_u64(f"{seed_prefix}-feat|{name}|{design_idx}"), p_total)
        feats[name] = X
        Xp = X[:9]; Xe = X[9:].reshape(-1, X.shape[2])
        for alloc in ("N3", "N9"):
            Xseg, _, folds = eng.segments_from_manifest_r12f(Xp, np.zeros((9, 120, 64)), manifest, alloc)
            caches[(name, alloc)] = eng.build_feature_cache(Xseg, folds, Xe, fixed_arms=fixed_arms)
    return feats, caches


def cholesky_psd(R: np.ndarray, jitter: float = 1e-10) -> np.ndarray:
    try:
        return np.linalg.cholesky(R + jitter * np.eye(R.shape[0]))
    except np.linalg.LinAlgError:
        ev, Q = np.linalg.eigh(R)
        ev = np.maximum(ev, 1e-10)
        R2 = Q @ np.diag(ev) @ Q.T
        d = np.sqrt(np.diag(R2))
        R2 = R2 / np.outer(d, d)
        return np.linalg.cholesky(R2 + jitter * np.eye(R.shape[0]))


def sample_parametric_pool(est: Mapping[str, Any], rng: np.random.Generator, P_total: int = 22,
                           T: int = 120, q: int = 64) -> np.ndarray:
    R = np.asarray(est["R"], dtype=np.float64)
    sigma2 = np.asarray(est["roi_variances"], dtype=np.float64)
    L = cholesky_psd(R)
    sqrt_var = np.sqrt(np.maximum(sigma2, 1e-12))
    Z = rng.standard_normal((P_total * q, T))
    Ytime = (Z @ L.T).reshape(P_total, q, T)
    return np.asarray(Ytime.transpose(0, 2, 1) * sqrt_var[None, None, :], dtype=np.float64)


def random_ref_variance(Ytr: np.ndarray) -> np.ndarray:
    return np.asarray(Ytr.reshape(-1, Ytr.shape[2]).var(axis=0, ddof=0), dtype=np.float64)
