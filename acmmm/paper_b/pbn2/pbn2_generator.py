#!/usr/bin/env python3
"""PB-N2 analytically controlled synthetic generator and exact population quantities."""
from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import numpy as np

T = 2
M = 2
D = 1
H = 1
C = 2
COSTS = [1.0, 4.0]
REFERENCE_SCHEDULE = np.array([[1, 0], [1, 1]], dtype=np.int8)
ADMISSIBLE_EXCHANGE = (0, 1, 1)
P_VALUES = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
SEEDS = [2027, 2028, 2029, 2030, 2031]
N_TRAIN = 4096
N_TEST = 16384
DECAY = 0.8
C_ANALYTIC = float(0.5 * np.log(np.cosh(0.4)))
DELTA_Z_PLUS = float(0.7 - C_ANALYTIC)
DELTA_Z_MINUS = float(-0.7 - C_ANALYTIC)


def delta_analytic(Z: np.ndarray) -> np.ndarray:
    """Delta = 0.7*Z - 0.5*log(cosh(0.4))."""
    z = np.asarray(Z, dtype=np.float64)
    return 0.7 * z - C_ANALYTIC


def expected_delta_given_q(Q: np.ndarray, p: float) -> np.ndarray:
    """E[Delta|Q] = 0.7*(2p-1)*Q - 0.5*log(cosh(0.4))."""
    q = np.asarray(Q, dtype=np.float64)
    return 0.7 * (2.0 * float(p) - 1.0) * q - C_ANALYTIC


def simulate_episodes(rng: np.random.Generator, p: float, N: int) -> Tuple[np.ndarray, np.ndarray]:
    """Draw independent episodes: Z uniform {-1,+1}; Q=Z with probability p else -Z."""
    z_bits = rng.integers(0, 2, size=int(N), dtype=np.int64)
    Z = (2 * z_bits - 1).astype(np.int64)
    keep = rng.random(int(N)) < float(p)
    Q = np.where(keep, Z, -Z).astype(np.int64)
    return Z, Q


def labels_from_Z(Z: np.ndarray) -> np.ndarray:
    return ((np.asarray(Z, dtype=np.int64) + 1) // 2).astype(np.int64)


def pb_n1_fixture(Z: int, Q: int) -> Dict[str, np.ndarray | list]:
    """Complete synthetic tensors for offline PB-N1 consistency checking (never policy inputs)."""
    z, q = int(Z), int(Q)
    X = np.zeros((T, M, D), dtype=np.float64)
    X[0, 0, 0] = float(q)
    X[1, 0, 0] = 0.0
    X[0, 1, 0] = 1.0
    X[1, 1, 0] = -1.0
    W = np.zeros((M, D, H), dtype=np.float64)
    W[0, 0, 0] = 0.0
    W[1, 0, 0] = 1.0
    V = np.array([[-0.5, 0.5]], dtype=np.float64)
    y = labels_from_Z(np.array([z, z], dtype=np.int64))
    return {"X": X, "A": REFERENCE_SCHEDULE.copy(), "costs": list(COSTS), "W": W, "V": V, "labels": y}


def joint_table(p: float) -> List[Dict[str, float]]:
    """Exact joint distribution over (Z,Q) in canonical order."""
    p = float(p)
    entries = [
        (-1, -1, 0.5 * p),
        (-1, +1, 0.5 * (1.0 - p)),
        (+1, -1, 0.5 * (1.0 - p)),
        (+1, +1, 0.5 * p),
    ]
    return [{"z": z, "q": q, "prob": prob} for (z, q, prob) in entries]


def population_analysis(p: float) -> Dict[str, object]:
    """Exact enumeration of joint probabilities, conditional expectations, Bayes/oracle and gains."""
    p = float(p)
    joint = joint_table(p)
    delta_by_z = {-1: float(delta_analytic(np.array([-1], dtype=np.float64))[0]),
                  +1: float(delta_analytic(np.array([+1], dtype=np.float64))[0])}
    p_q = {-1: 0.0, +1: 0.0}
    num_q = {-1: 0.0, +1: 0.0}
    G_oracle = 0.0
    for row in joint:
        z, q, prob = row["z"], row["q"], row["prob"]
        p_q[q] += prob
        num_q[q] += prob * delta_by_z[z]
        G_oracle += prob * max(delta_by_z[z], 0.0)
    cond = {}
    for q in (-1, +1):
        if p_q[q] <= 0.0:
            raise ValueError("zero Q marginal probability")
        cond[q] = float(num_q[q] / p_q[q])
        # Cross-check conditional formula.
        formula = float(expected_delta_given_q(np.array([q], dtype=np.float64), p)[0])
        if not np.isclose(cond[q], formula, atol=1e-12, rtol=1e-12, equal_nan=False):
            raise AssertionError("conditional formula mismatch")
    G_available = sum(p_q[q] * max(cond[q], 0.0) for q in (-1, +1))
    bayes = {q: bool(cond[q] > 0.0) for q in (-1, +1)}
    oracle = {z: bool(delta_by_z[z] > 0.0) for z in (-1, +1)}
    return {
        "p": p,
        "C": C_ANALYTIC,
        "delta_by_z": {str(z): delta_by_z[z] for z in (-1, +1)},
        "joint": joint,
        "q_means": {str(q): p_q[q] for q in (-1, +1)},
        "expected_delta_given_q": {str(q): cond[q] for q in (-1, +1)},
        "G_oracle": float(G_oracle),
        "G_available": float(G_available),
        "bayes_actions_by_q": {str(q): bayes[q] for q in (-1, +1)},
        "oracle_actions_by_z": {str(z): oracle[z] for z in (-1, +1)},
        "checks": {
            "G_available_le_G_oracle": bool(G_available <= G_oracle),
            "G_available_zero_at_p05": bool(abs(G_available) <= 1e-15) if p == 0.5 else None,
            "G_available_equals_G_oracle_at_p1_within_1e-12": bool(abs(G_available - G_oracle) <= 1e-12) if p == 1.0 else None,
            "G_available_minus_G_oracle": float(G_available - G_oracle),
        },
    }
