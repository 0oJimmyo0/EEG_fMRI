#!/usr/bin/env python3
"""Deterministic IMU-only block selection methods for PB-R1B.

Functions accept only per-anchor block-mean IMU feature matrices. They never
receive video features, labels, teacher outputs or evaluation data.
"""
from __future__ import annotations

import numpy as np


def block_means_from_rows(features, n_full_blocks: int, block_rows: int = 10):
    """Mean feature per contiguous full block of `block_rows` sampled rows."""
    arr = np.asarray(features, dtype=np.float64)
    n = int(n_full_blocks)
    use = n * int(block_rows)
    if arr.ndim != 2 or use > arr.shape[0]:
        raise ValueError("feature array shorter than requested full blocks")
    return arr[:use, :].reshape((n, int(block_rows), arr.shape[1])).mean(axis=1)


def kcenter_order(block_features):
    """Greedy farthest-point k-center ordering on per-block feature vectors.

    Start with the block closest (Euclidean) to the arithmetic mean of all
    candidate block features; ties choose the smallest block index. Repeatedly
    add the candidate maximizing minimum Euclidean distance to selected centers;
    ties choose the smallest block index. Returns one deterministic ordering.
    """
    X = np.asarray(block_features, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 1:
        raise ValueError("invalid block feature matrix")
    n = X.shape[0]
    center = np.mean(X, axis=0)
    d0 = np.linalg.norm(X - center[None, :], axis=1)
    first = int(np.argmin(d0))  # argmin returns first/smallest index on exact tie
    order = [first]
    if n == 1:
        return order
    selected = np.zeros(n, dtype=bool)
    selected[first] = True
    mind = np.linalg.norm(X - X[first][None, :], axis=1)
    mind[first] = -1.0
    while len(order) < n:
        # np.argmax returns the first maximum -> smallest block index on exact tie
        nxt = int(np.argmax(mind))
        order.append(nxt)
        selected[nxt] = True
        dnew = np.linalg.norm(X - X[nxt][None, :], axis=1)
        mind = np.minimum(mind, dnew)
        mind[selected] = -1.0
    return order


def doptimal_order(block_features, lam: float = 1.0):
    """Regularized D-optimal greedy block ordering with intercept augmentation.

    Each block feature z is augmented as x=[1,z]. Objective is maximize
    log det(lam*I + sum_{i in S} x_i x_i^T), lam fixed. At each step choose the
    candidate maximizing x^T A^{-1} x (exact determinant-ratio increment);
    ties choose smallest block index. Objective and A use only candidate IMU
    block features. Returns the deterministic greedy ordering.
    """
    X = np.asarray(block_features, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 1:
        raise ValueError("invalid block feature matrix")
    n, d = X.shape
    Z = np.concatenate([np.ones((n, 1), dtype=np.float64), X], axis=1)
    A = float(lam) * np.eye(d + 1, dtype=np.float64)
    order = []
    remaining = list(range(n))
    while remaining:
        # solve A a = z per candidate
        AinvZ = np.linalg.solve(A, Z[remaining].T).T
        scores = np.sum(Z[remaining] * AinvZ, axis=1)
        best_pos = int(np.argmax(scores))  # first max => smallest remaining block index
        best = int(remaining[best_pos])
        order.append(best)
        z = Z[best]
        A = A + np.outer(z, z)
        remaining.pop(best_pos)
    return order


def selection_order(block_features, method: str, lam: float = 1.0, max_blocks: int = 20):
    if method == "kcenter_imu":
        return kcenter_order(block_features)[:int(max_blocks)]
    if method == "doptimal_imu":
        return doptimal_order(block_features, lam=lam)[:int(max_blocks)]
    raise ValueError(f"unknown selection method: {method}")
