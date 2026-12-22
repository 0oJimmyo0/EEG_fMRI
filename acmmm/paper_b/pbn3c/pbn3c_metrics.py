#!/usr/bin/env python3
"""PB-N3C/N3D/N4 metric functions (float64 scoring from model logits)."""
from __future__ import annotations

import numpy as np

NUM_CLASSES = 19
NULL_CLASS = 0


def log_softmax_np(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != NUM_CLASSES:
        raise ValueError("logits must be [N,19]")
    if not np.isfinite(x).all():
        raise ValueError("non-finite logits")
    m = np.max(x, axis=1, keepdims=True)
    shifted = x - m
    lse = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    return shifted - lse


def cross_entropy_mean(logits: np.ndarray, labels: np.ndarray, keep_len: int | None = None) -> float:
    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if keep_len is not None:
        x = x[: int(keep_len)]
        y = y[: int(keep_len)]
    if x.shape[0] != y.shape[0] or x.ndim != 2:
        raise ValueError("logits/labels length mismatch")
    if y.size == 0 or np.any((y < 0) | (y >= NUM_CLASSES)):
        raise ValueError("invalid labels")
    logp = log_softmax_np(x)
    return float(-np.mean(logp[np.arange(y.shape[0]), y], dtype=np.float64))


def confusion_matrix(pred: np.ndarray, labels: np.ndarray) -> np.ndarray:
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    np.add.at(cm, (np.asarray(labels, dtype=np.int64), np.asarray(pred, dtype=np.int64)), 1)
    return cm


def per_class_recall(cm: np.ndarray) -> np.ndarray:
    out = np.zeros(NUM_CLASSES, dtype=np.float64)
    for c in range(NUM_CLASSES):
        denom = int(cm[c, :].sum())
        out[c] = float(cm[c, c]) / denom if denom > 0 else 0.0
    return out


def macro_f1_from_cm(cm: np.ndarray, class_ids=np.arange(NUM_CLASSES)) -> float:
    vals = []
    for c in class_ids:
        tp = float(cm[c, c])
        fp = float(cm[:, c].sum() - cm[c, c])
        fn = float(cm[c, :].sum() - cm[c, c])
        denom = 2.0 * tp + fp + fn
        vals.append(2.0 * tp / denom if denom > 0 else 0.0)
    return float(np.mean(vals)) if vals else 0.0


def evaluate_logits(logits: np.ndarray, labels: np.ndarray, keep_len: int | None = None) -> dict:
    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if keep_len is not None:
        x = x[: int(keep_len)]
        y = y[: int(keep_len)]
    if x.ndim != 2 or x.shape[1] != NUM_CLASSES or x.shape[0] != y.shape[0] or y.size == 0:
        raise ValueError("invalid logits/labels shapes")
    if np.any((y < 0) | (y >= NUM_CLASSES)):
        raise ValueError("labels out of range")
    logp = log_softmax_np(x)
    ce = float(-np.mean(logp[np.arange(y.shape[0]), y], dtype=np.float64))
    pred = np.argmax(x, axis=1)
    cm = confusion_matrix(pred, y)
    acc = float(np.mean(pred == y))
    rec = per_class_recall(cm)
    macro19 = macro_f1_from_cm(cm)
    macro18_fg = macro_f1_from_cm(cm, class_ids=np.arange(1, NUM_CLASSES))
    return {
        "ce": ce,
        "accuracy": acc,
        "macro_f1_19": macro19,
        "foreground_macro_f1_18": macro18_fg,
        "per_class_recall_19": rec.tolist(),
        "confusion_matrix_19": cm.tolist(),
        "n_rows": int(y.shape[0]),
    }


def entropy_from_logits(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2 or x.shape[1] != NUM_CLASSES:
        raise ValueError("logits must be [N,19]")
    if not np.isfinite(x).all():
        raise ValueError("non-finite logits")
    m = np.max(x, axis=1, keepdims=True)
    shifted = x - m
    lse = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    logp = shifted - lse
    return -np.sum(np.exp(logp) * logp, axis=1)
