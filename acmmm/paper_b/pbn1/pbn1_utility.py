#!/usr/bin/env python3
"""PB-N1 paired exchange utility engine: recompute full recurrent trajectories per exchange."""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from pbn1_history import validate_X
from pbn1_predictor import predict_logits, sequence_loss
from pbn1_schedule import apply_exchange, enumerate_valid_exchanges, validate_costs, validate_mask


def baseline_evaluation(
    X: np.ndarray,
    A: np.ndarray,
    W: np.ndarray,
    V: np.ndarray,
    labels: np.ndarray,
) -> Dict[str, object]:
    """Compute baseline logits/states and offline sequence loss for A."""
    Xv = validate_X(X)
    Av = validate_mask(A, t_expected=Xv.shape[0], m_expected=Xv.shape[1])
    pred = predict_logits(Xv, Av, W, V)
    loss = sequence_loss(pred["logits"], labels)
    return {
        "logits": pred["logits"],
        "hidden": pred["hidden"],
        "masked_obs": pred["masked_obs"],
        "loss": loss,
    }


def evaluate_exchange(
    X: np.ndarray,
    A: np.ndarray,
    t: int,
    s: int,
    m: int,
    costs: Sequence[float],
    W: np.ndarray,
    V: np.ndarray,
    labels: np.ndarray,
) -> Dict[str, object]:
    """Evaluate one valid exchange: A'=A+e(t,m)-e(s,m), full recurrent recomputation, Delta=L(A)-L(A')."""
    Xv = validate_X(X)
    Av = validate_mask(A, t_expected=Xv.shape[0], m_expected=Xv.shape[1])
    c = validate_costs(costs, m_expected=Xv.shape[1])
    cand = apply_exchange(Av, t, s, m, c)
    base = baseline_evaluation(Xv, Av, W, V, labels)
    cand_pred = predict_logits(Xv, cand, W, V)
    cand_loss = sequence_loss(cand_pred["logits"], labels)
    return {
        "t": int(t),
        "s": int(s),
        "m": int(m),
        "delta": float(base["loss"] - cand_loss),
        "loss_original": float(base["loss"]),
        "loss_candidate": float(cand_loss),
        "candidate_mask": cand,
        "candidate_logits": cand_pred["logits"],
        "candidate_hidden": cand_pred["hidden"],
        "baseline_logits": base["logits"],
        "baseline_hidden": base["hidden"],
    }


def exhaustive_exchange_utilities(
    X: np.ndarray,
    A: np.ndarray,
    costs: Sequence[float],
    W: np.ndarray,
    V: np.ndarray,
    labels: np.ndarray,
    reference_schedule: np.ndarray | None = None,
) -> Dict[str, object]:
    """Enumerate all valid single exchanges in canonical (t,s,m) order and score each."""
    Xv = validate_X(X)
    Av = validate_mask(A, t_expected=Xv.shape[0], m_expected=Xv.shape[1])
    c = validate_costs(costs, m_expected=Xv.shape[1])
    base = baseline_evaluation(Xv, Av, W, V, labels)
    records: List[Dict[str, object]] = []
    triples = enumerate_valid_exchanges(Av, c)
    for (t, s, m) in triples:
        cand = apply_exchange(Av, t, s, m, c)
        cand_pred = predict_logits(Xv, cand, W, V)
        cand_loss = sequence_loss(cand_pred["logits"], labels)
        records.append({
            "t": int(t),
            "s": int(s),
            "m": int(m),
            "delta": float(base["loss"] - cand_loss),
            "loss_original": float(base["loss"]),
            "loss_candidate": float(cand_loss),
        })
    return {
        "baseline_logits": base["logits"],
        "baseline_hidden": base["hidden"],
        "baseline_loss": float(base["loss"]),
        "exchanges": records,
        "exchange_count": len(records),
        "reference_schedule_supplied": reference_schedule is not None,
    }
