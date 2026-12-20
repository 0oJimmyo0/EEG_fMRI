#!/usr/bin/env python3
"""CMJ-0B protocol-frozen metrics (production implementation)."""
from __future__ import annotations

import math
from typing import Dict, Iterable, List

import numpy as np


def _f1_binary(y_true: np.ndarray, y_pred: np.ndarray, cls: int) -> float:
    tp = int(np.sum((y_true == cls) & (y_pred == cls)))
    fp = int(np.sum((y_true != cls) & (y_pred == cls)))
    fn = int(np.sum((y_true == cls) & (y_pred != cls)))
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


def subject_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(np.int64).reshape(-1)
    y_pred = np.asarray(y_pred).astype(np.int64).reshape(-1)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true/y_pred shape mismatch")
    present = sorted(int(c) for c in np.unique(y_true))
    if not present:
        raise ValueError("subject has no ground-truth classes")
    per_class = [_f1_binary(y_true, y_pred, c) for c in range(5)]
    primary = float(np.mean([per_class[c] for c in present]))
    fixed5 = float(np.mean(per_class))
    recalls = []
    for c in present:
        denom = int(np.sum(y_true == c))
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        recalls.append(tp / denom if denom > 0 else 0.0)
    balanced = float(np.mean(recalls))
    acc = float(np.mean(y_true == y_pred))
    n1_f1 = per_class[1] if 1 in present else None
    return {
        "primary_subject_macro_f1": primary,
        "fixed5_subject_macro_f1": fixed5,
        "balanced_accuracy": balanced,
        "accuracy": acc,
        "n1_f1": n1_f1,
        "eligible_classes": present,
        "per_class_f1": per_class,
    }


def aggregate_subject_metrics(per_subject: Iterable[Dict]) -> Dict[str, float]:
    rows = list(per_subject)
    if not rows:
        raise ValueError("empty subject metrics")
    n = len(rows)
    out = {}
    for key in ["primary_subject_macro_f1", "fixed5_subject_macro_f1", "balanced_accuracy", "accuracy"]:
        out[key] = float(sum(r[key] for r in rows) / n)
    n1_vals = [r["n1_f1"] for r in rows if r.get("n1_f1") is not None]
    out["n1_f1"] = float(np.mean(n1_vals)) if n1_vals else None
    out["n1_eligible_subjects"] = int(len(n1_vals))
    out["subject_count"] = int(n)
    return out


def aggregate_per_class_pooled(y_true: np.ndarray, y_pred: np.ndarray) -> List[float]:
    y_true = np.asarray(y_true).reshape(-1); y_pred = np.asarray(y_pred).reshape(-1)
    return [_f1_binary(y_true, y_pred, c) for c in range(5)]


def js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    p = np.asarray(p, dtype=np.float64); q = np.asarray(q, dtype=np.float64)
    p = p / max(p.sum(), eps); q = q / max(q.sum(), eps)
    m = 0.5 * (p + q)
    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / np.maximum(b[mask], eps))))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def prediction_entropy(probs: np.ndarray) -> float:
    p = np.asarray(probs, dtype=np.float64)
    p = np.clip(p, 1e-12, 1.0)
    ent = -np.sum(p * np.log2(p), axis=-1)
    return float(np.mean(ent))
