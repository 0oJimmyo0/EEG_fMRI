"""TIL-1A: Independent evaluation metrics with group-macro, micro, and class-balanced NLL."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score

from acmmm.til.verification.metrics import EPS, per_observation_nll


def evaluate_predictions_v2(
    logits: np.ndarray,
    targets: np.ndarray,
    group_id: np.ndarray,
    n_classes: int,
    *,
    eps: float = EPS,
) -> dict[str, Any]:
    """Compute micro NLL, group-macro NLL, class-balanced NLL, bAcc, and macro-F1."""
    obs_nll = per_observation_nll(logits, targets, eps=eps)
    preds = logits.argmax(axis=1)
    uniq_g = np.unique(group_id)
    grp_nll = np.asarray([float(np.mean(obs_nll[group_id == g])) for g in uniq_g], dtype=np.float64)
    cls_nlls = [float(np.mean(obs_nll[targets == c])) for c in range(n_classes) if np.any(targets == c)]
    return {
        "nll_micro": float(np.mean(obs_nll)),
        "nll_group_macro": float(np.mean(grp_nll)),
        "nll_class_balanced": float(np.mean(cls_nlls)),
        "bacc": float(balanced_accuracy_score(targets, preds)),
        "macro_f1": float(f1_score(targets, preds, average="macro")),
        "obs_nll": obs_nll,
        "group_nll": grp_nll,
    }
