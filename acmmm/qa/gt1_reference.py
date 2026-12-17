"""GT-1: Independent reference for metrics, aggregation, and target construction."""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_accuracy_and_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 4) -> tuple[float, float]:
    """Independently compute classification accuracy and macro-F1 from integer predictions."""
    if len(y_true) != len(y_pred) or len(y_true) == 0:
        raise ValueError("Mismatched or empty prediction arrays")
    acc = float(np.mean(y_true == y_pred))
    f1s = []
    for c in range(n_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return acc, float(np.mean(f1s))


def summarize_paired_differences(vals: list[float], baseline: list[float]) -> dict[str, Any]:
    """Independently compute mean, SD, SE, wins, and negative-transfer count."""
    if len(vals) != len(baseline) or len(vals) < 2:
        raise ValueError("Need >= 2 paired seeds")
    diffs = np.asarray(vals, dtype=np.float64) - np.asarray(baseline, dtype=np.float64)
    mean_d = float(np.mean(diffs))
    sd_d = float(np.std(diffs, ddof=1))
    se_d = float(sd_d / np.sqrt(len(diffs)))
    return {
        "mean": mean_d,
        "sd": sd_d,
        "se": se_d,
        "wins": int(np.sum(diffs > 0.0)),
        "neg_transfer_count": int(np.sum(diffs < 0.0)),
        "n": len(diffs),
        "per_seed": [float(x) for x in diffs],
    }


def reference_event_mean_logits(
    bank_logits: np.ndarray,
    bank_event_id: np.ndarray,
    event_ptr: np.ndarray,
) -> np.ndarray:
    """Independent reference implementation for event-level mean teacher logits."""
    out = np.zeros_like(bank_logits)
    for i, ev in enumerate(event_ptr):
        rows = bank_logits[bank_event_id == ev]
        if len(rows) == 0:
            raise ValueError(f"Event {ev} not found in bank")
        out[i] = rows.mean(axis=0)
    return out
