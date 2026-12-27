#!/usr/bin/env python3
"""PB-R1A preprocessing: native per-feature standardization and PCA16 diagnostic.

The PCA16 path implements the verified PB-P2A v2 declared mathematics
(per-feature population mean/std ddof=0 over the modality's unpaired pool,
active-dim covariance, deterministic PCA signs, component standardization).
Native primary features use the same per-feature mean/scale without PCA or
dimensionality reduction. All transforms are fit only on unpaired modality
pools; anchors and evaluation participants are never used to fit statistics.
"""
from __future__ import annotations

import numpy as np


def fit_modality_preprocessor(train_arrays, pca_dim=16, std_floor=1e-12):
    """Fit native standardizer and PCA16 transform on unpaired pool arrays."""
    if not train_arrays:
        raise ValueError("no training arrays")
    D = int(train_arrays[0].shape[1])
    N = int(sum(a.shape[0] for a in train_arrays))
    s1 = np.zeros(D, dtype=np.float64)
    s2 = np.zeros(D, dtype=np.float64)
    for a in train_arrays:
        a = np.asarray(a, dtype=np.float64)
        if a.ndim != 2 or a.shape[1] != D:
            raise ValueError("shape mismatch")
        s1 += np.sum(a, axis=0)
        s2 += np.sum(a * a, axis=0)
    mean = s1 / float(N)
    var = np.maximum(s2 / float(N) - mean * mean, 0.0)
    scale = np.sqrt(var)
    active = np.flatnonzero(scale > std_floor)
    dropped_const = [int(i) for i in range(D) if int(i) not in set(int(x) for x in active)]
    scale_out = scale.copy()
    scale_out[scale <= std_floor] = 1.0
    Dact = int(len(active))
    if Dact == 0:
        return {
            "mean": mean, "scale": scale_out, "active_indices": [],
            "dropped_constant_indices": dropped_const,
            "components": np.zeros((D, pca_dim), dtype=np.float64),
            "component_mean": np.zeros(pca_dim, dtype=np.float64),
            "component_scale": np.ones(pca_dim, dtype=np.float64),
            "singular_values": np.zeros(pca_dim, dtype=np.float64),
            "n_train_rows": int(N), "explained_eigenvalues": np.zeros(pca_dim, dtype=np.float64),
            "active_dim": 0, "valid_rank": 0, "kept_components": 0, "rank_tolerance": 0.0,
        }
    G = np.zeros((Dact, Dact), dtype=np.float64)
    for a in train_arrays:
        X = (np.asarray(a, dtype=np.float64)[:, active] - mean[active]) / scale_out[active]
        G += X.T @ X
    G /= float(N)
    eigvals, eigvecs = np.linalg.eigh(0.5 * (G + G.T))
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]
    svals_all = np.sqrt(eigvals)
    smax = float(svals_all[0]) if svals_all.size else 0.0
    rank_tol = max(N, Dact) * np.finfo(np.float64).eps * smax
    valid = int(np.count_nonzero(svals_all > rank_tol)) if smax > 0 else 0
    keep = min(int(pca_dim), valid, Dact)
    comps_act = np.zeros((Dact, pca_dim), dtype=np.float64)
    svals = np.zeros(pca_dim, dtype=np.float64)
    eigs = np.zeros(pca_dim, dtype=np.float64)
    for j in range(keep):
        v = eigvecs[:, j].copy()
        absv = np.abs(v)
        idx = int(np.argmax(absv))
        if v[idx] < 0:
            v = -v
        comps_act[:, j] = v
        svals[j] = svals_all[j]
        eigs[j] = eigvals[j]
    comps = np.zeros((D, pca_dim), dtype=np.float64)
    comps[active, :] = comps_act
    proj_mean = np.zeros(pca_dim, dtype=np.float64)
    proj_sq = np.zeros(pca_dim, dtype=np.float64)
    for a in train_arrays:
        X = (np.asarray(a, dtype=np.float64) - mean) / scale_out
        P = X @ comps
        proj_mean += np.sum(P, axis=0)
        proj_sq += np.sum(P * P, axis=0)
    proj_mean /= float(N)
    proj_var = np.maximum(proj_sq / float(N) - proj_mean * proj_mean, 0.0)
    comp_scale = np.sqrt(proj_var)
    comp_scale = np.maximum(comp_scale, std_floor)
    comp_scale[keep:] = 1.0
    proj_mean[keep:] = 0.0
    return {
        "mean": mean, "scale": scale_out,
        "active_indices": [int(x) for x in active],
        "dropped_constant_indices": dropped_const,
        "components": comps, "component_mean": proj_mean,
        "component_scale": comp_scale, "singular_values": svals,
        "n_train_rows": int(N), "explained_eigenvalues": eigs,
        "active_dim": int(Dact), "valid_rank": int(valid),
        "kept_components": int(keep), "rank_tolerance": float(rank_tol),
    }


def transform_native(preproc, arr):
    """Transform sampled rows (T_s,D) to standardized native features, float64."""
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != preproc["mean"].shape[0]:
        raise ValueError("dimension mismatch")
    return (arr - preproc["mean"][None, :]) / preproc["scale"][None, :]


def transform_pca16(preproc, arr):
    """Transform sampled rows (T_s,D) to standardized PCA16 diagnostics, float64."""
    arr = np.asarray(arr, dtype=np.float64)
    comps = preproc["components"]
    if arr.ndim != 2 or arr.shape[1] != comps.shape[0]:
        raise ValueError("dimension mismatch")
    X = (arr - preproc["mean"][None, :]) / preproc["scale"][None, :]
    P = X @ comps
    return (P - preproc["component_mean"][None, :]) / preproc["component_scale"][None, :]
