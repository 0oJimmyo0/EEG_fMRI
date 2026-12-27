#!/usr/bin/env python3
"""PB-P2A deterministic per-modality standardization + PCA preprocessor (v2).

Identical to frozen v1 math except the scale sentinel mask bug is corrected:
v1 used `scale_out[scale <= std_floor] = 1.0`, which compared active indices to 0
and accidentally left feature index 0 at scale 1.0 (or 0 when dropped) instead
of applying the declared `scale <= 1e-12` sentinel rule. v2 uses the declared
mask; no methodology change. Frozen v1 file is preserved unchanged.
"""
from __future__ import annotations

import numpy as np


def fit_modality_preprocessor(train_arrays, pca_dim=16, std_floor=1e-12):
    """Fit per-feature mean/std, active-dim PCA top16, deterministic signs, component std.

    train_arrays: list of sampled (T_s, D) float64 arrays from unpaired participants only.
    Returns dict with mean, scale, active_indices, dropped_constant_indices,
    components (D_active x pca_dim), component_mean, component_scale, singular_values.
    """
    if not train_arrays:
        raise ValueError("no training arrays")
    D = train_arrays[0].shape[1]
    N = sum(a.shape[0] for a in train_arrays)
    s1 = np.zeros(D, dtype=np.float64)
    s2 = np.zeros(D, dtype=np.float64)
    for a in train_arrays:
        if a.ndim != 2 or a.shape[1] != D:
            raise ValueError("shape mismatch")
        s1 += np.sum(a, axis=0)
        s2 += np.sum(a * a, axis=0)
    mean = s1 / float(N)
    var = np.maximum(s2 / float(N) - mean * mean, 0.0)
    scale = np.sqrt(var)
    active = np.flatnonzero(scale > std_floor)
    dropped_const = [int(i) for i in range(D) if i not in set(int(x) for x in active)]
    scale_out = scale.copy()
    scale_out[scale <= std_floor] = 1.0
    Dact = len(active)
    if Dact == 0:
        # all constant: zero mapping, padded zeros
        return {"mean": mean, "scale": scale_out, "active_indices": [],
                "dropped_constant_indices": dropped_const,
                "components": np.zeros((D, pca_dim), dtype=np.float64),
                "component_mean": np.zeros(pca_dim), "component_scale": np.ones(pca_dim),
                "singular_values": np.zeros(pca_dim), "n_train_rows": int(N),
                "explained_eigenvalues": np.zeros(pca_dim), "active_dim": 0}
    # Accumulate covariance/summary on active dims without centering mistakes
    G = np.zeros((Dact, Dact), dtype=np.float64)
    for a in train_arrays:
        X = (a[:, active] - mean[active]) / scale_out[active]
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
        # deterministic PCA sign: largest absolute loading; tie smallest feature index
        absv = np.abs(v)
        idx = int(np.argmax(absv))
        if v[idx] < 0:
            v = -v
        comps_act[:, j] = v
        svals[j] = svals_all[j]
        eigs[j] = eigvals[j]
    comps = np.zeros((D, pca_dim), dtype=np.float64)
    comps[active, :] = comps_act
    # component mean/std on training projections (only for kept columns; padded components remain zero)
    proj_mean = np.zeros(pca_dim, dtype=np.float64)
    proj_sq = np.zeros(pca_dim, dtype=np.float64)
    for a in train_arrays:
        X = (a - mean) / scale_out
        P = X @ comps
        proj_mean += np.sum(P, axis=0)
        proj_sq += np.sum(P * P, axis=0)
    proj_mean /= float(N)
    proj_var = np.maximum(proj_sq / float(N) - proj_mean * proj_mean, 0.0)
    comp_scale = np.sqrt(proj_var)
    comp_scale = np.maximum(comp_scale, std_floor)
    comp_scale[keep:] = 1.0
    proj_mean[keep:] = 0.0
    return {"mean": mean, "scale": scale_out, "active_indices": [int(x) for x in active],
            "dropped_constant_indices": dropped_const,
            "components": comps, "component_mean": proj_mean,
            "component_scale": comp_scale, "singular_values": svals,
            "n_train_rows": int(N), "explained_eigenvalues": eigs,
            "active_dim": int(Dact), "valid_rank": int(valid),
            "kept_components": int(keep), "rank_tolerance": float(rank_tol)}


def transform_features(preproc, arr):
    """Transform sampled rows (T_s,D) using fitted preprocessor -> (T_s,16) float64."""
    D = arr.shape[1]
    comps = preproc["components"]
    if comps.shape[0] != D:
        raise ValueError("dimension mismatch")
    X = (np.asarray(arr, dtype=np.float64) - preproc["mean"][None, :]) / preproc["scale"][None, :]
    P = X @ comps
    out = (P - preproc["component_mean"][None, :]) / preproc["component_scale"][None, :]
    # padded zero components produce exactly zero (projection mean 0/scale 1)
    return np.asarray(out, dtype=np.float64)
