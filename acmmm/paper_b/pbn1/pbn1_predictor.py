#!/usr/bin/env python3
"""PB-N1 deterministic frozen synthetic causal predictor and stable cross-entropy."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from pbn1_history import validate_X
from pbn1_schedule import validate_mask

DECAY = 0.8


def generate_fixture(seed: int, T: int, M: int, D: int, H: int, C: int) -> Dict[str, np.ndarray]:
    """Deterministic PCG64 fixture/weights in the frozen draw order from the spec."""
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    W = rng.standard_normal((M, D, H)) / np.sqrt(float(D))
    V = rng.standard_normal((H, C)) / np.sqrt(float(H))
    X = rng.standard_normal((T, M, D))
    labels = rng.integers(0, int(C), size=T, dtype=np.int64)
    return {
        "W": np.asarray(W, dtype=np.float64),
        "V": np.asarray(V, dtype=np.float64),
        "X": np.asarray(X, dtype=np.float64),
        "labels": np.asarray(labels, dtype=np.int64),
    }


def validate_weights(W: np.ndarray, V: np.ndarray, M: int, D: int, H: int, C: int) -> Tuple[np.ndarray, np.ndarray]:
    Wv = np.asarray(W, dtype=np.float64)
    Vv = np.asarray(V, dtype=np.float64)
    if Wv.shape != (M, D, H):
        raise ValueError("W shape must be [M,D,H]")
    if Vv.shape != (H, C):
        raise ValueError("V shape must be [H,C]")
    if not (np.isfinite(Wv).all() and np.isfinite(Vv).all()):
        raise ValueError("weights must be finite")
    return Wv, Vv


def masked_observations(X: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Observed-input masking A[t,m]*X[t,m]; masked payload values are ignored entirely."""
    Xv = validate_X(X)
    Av = validate_mask(A, t_expected=Xv.shape[0], m_expected=Xv.shape[1])
    # np.where ensures masked slots never touch payload values (including extreme finite values).
    return np.where(Av[:, :, None] != 0, Xv, 0.0).astype(np.float64, copy=False)


def predict_logits(X: np.ndarray, A: np.ndarray, W: np.ndarray, V: np.ndarray) -> Dict[str, np.ndarray]:
    """Causal predictor: h_t = 0.8*h_{t-1} + sum_m (A[t,m]*X[t,m]) @ W[m]; logits_t = h_t @ V."""
    Xv = validate_X(X)
    Av = validate_mask(A, t_expected=Xv.shape[0], m_expected=Xv.shape[1])
    T, M, D = Xv.shape
    Wv = np.asarray(W, dtype=np.float64)
    Vv = np.asarray(V, dtype=np.float64)
    if Wv.ndim != 3 or Wv.shape[0] != M or Wv.shape[1] != D:
        raise ValueError("W must have shape [M,D,H]")
    if Vv.ndim != 2 or Vv.shape[0] != Wv.shape[2]:
        raise ValueError("V must have shape [H,C]")
    if not (np.isfinite(Wv).all() and np.isfinite(Vv).all()):
        raise ValueError("weights must be finite")
    H, C = Vv.shape
    masked = masked_observations(Xv, Av)
    hidden = np.zeros((T, H), dtype=np.float64)
    logits = np.zeros((T, C), dtype=np.float64)
    h_prev = np.zeros(H, dtype=np.float64)
    for t in range(T):
        add = np.zeros(H, dtype=np.float64)
        for m in range(M):
            add = add + masked[t, m] @ Wv[m]
        h_t = DECAY * h_prev + add
        hidden[t] = h_t
        logits[t] = h_t @ Vv
        h_prev = h_t
    return {"logits": logits, "hidden": hidden, "masked_obs": masked}


def per_step_cross_entropy(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Stable natural-log softmax cross-entropy per step."""
    lg = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if lg.ndim != 2:
        raise ValueError("logits must have shape [T,C]")
    T, C = lg.shape
    if y.shape != (T,):
        raise ValueError("labels must have shape [T]")
    if not np.isfinite(lg).all():
        raise ValueError("logits must be finite")
    if np.any(y < 0) or np.any(y >= C):
        raise ValueError("labels out of range")
    m = np.max(lg, axis=1)
    lse = m + np.log(np.sum(np.exp(lg - m[:, None]), axis=1))
    return (lse - lg[np.arange(T), y]).astype(np.float64, copy=False)


def sequence_loss(logits: np.ndarray, labels: np.ndarray) -> float:
    """L(A) = mean over steps of stable cross-entropy in nats; labels enter only here."""
    return float(np.mean(per_step_cross_entropy(logits, labels), dtype=np.float64))
