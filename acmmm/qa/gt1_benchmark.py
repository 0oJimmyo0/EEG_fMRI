"""GT-1: Label-scarce hierarchical synthetic benchmark & explicit teacher bank."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from acmmm.qa.gt0_benchmark import (
    DEFAULT_MST_DISTILL_PATH,
    GT0Dataset,
    SplitData,
    generate_gt0_dataset,
    load_mst_distillation_loss,
)


GT1_SEEDS = tuple(range(10, 20))
GT1_CORRUPTION_RATES = (0.0, 0.50, 1.0)
PAIRING_CONDITIONS = (
    "within_event_mismatch",
    "cross_event_mismatch",
    "corrupted_event_membership",
)


def require_official_kd(mst_root: Path = DEFAULT_MST_DISTILL_PATH) -> Any:
    """Require official MST-Distill KD_methods/KD.py :: distillation_loss; no fallback."""
    return load_mst_distillation_loss(mst_root)


@dataclass
class LabelBudgetView:
    y_visible: np.ndarray  # -1 for unlabeled observations
    labeled_mask: np.ndarray
    n_labeled: int
    n_unlabeled: int


@dataclass
class TeacherBankView:
    teacher_bank_x_t: np.ndarray
    bank_event_id: np.ndarray
    inst_ptr: np.ndarray
    event_ptr: np.ndarray
    inst_corrupted_mask: np.ndarray
    event_corrupted_mask: np.ndarray


def create_label_budget(
    split: SplitData,
    *,
    events_per_class: int | None,
    seed: int,
) -> LabelBudgetView:
    """Select complete labeled events per class (or full_labeled if None) and mask unlabeled y."""
    if events_per_class is None:
        mask = np.ones(len(split.y), dtype=bool)
        return LabelBudgetView(
            y_visible=split.y.copy(),
            labeled_mask=mask,
            n_labeled=int(mask.sum()),
            n_unlabeled=0,
        )

    rng = np.random.default_rng(70000 + seed)
    mask = np.zeros(len(split.y), dtype=bool)
    unique_events = np.unique(split.event_id)
    for c in np.unique(split.y):
        cls_events = [ev for ev in unique_events if split.y[split.event_id == ev][0] == c]
        if len(cls_events) < events_per_class:
            raise ValueError(f"Class {c} has only {len(cls_events)} events, need {events_per_class}")
        chosen_evs = rng.choice(cls_events, size=events_per_class, replace=False)
        for ev in chosen_evs:
            mask[split.event_id == ev] = True

    y_visible = np.where(mask, split.y, -1).astype(np.int64)
    return LabelBudgetView(
        y_visible=y_visible,
        labeled_mask=mask,
        n_labeled=int(mask.sum()),
        n_unlabeled=int((~mask).sum()),
    )


def build_teacher_bank(
    split: SplitData,
    *,
    condition: str,
    corruption_rate: float,
    seed: int,
) -> TeacherBankView:
    """Build explicit teacher observation bank and (inst_ptr, event_ptr) metadata."""
    if condition not in PAIRING_CONDITIONS:
        raise ValueError(f"Unknown pairing condition: {condition}")
    n = len(split.x_t)
    teacher_bank_x_t = split.x_t.copy()
    bank_event_id = split.event_id.copy()
    inst_ptr = np.arange(n, dtype=np.int64)
    event_ptr = split.event_id.copy()
    inst_corrupted = np.zeros(n, dtype=bool)
    event_corrupted = np.zeros(n, dtype=bool)

    n_corrupt = int(round(corruption_rate * n))
    if n_corrupt == 0:
        return TeacherBankView(
            teacher_bank_x_t=teacher_bank_x_t,
            bank_event_id=bank_event_id,
            inst_ptr=inst_ptr,
            event_ptr=event_ptr,
            inst_corrupted_mask=inst_corrupted,
            event_corrupted_mask=event_corrupted,
        )

    rng = np.random.default_rng(80000 + seed * 1000 + PAIRING_CONDITIONS.index(condition) * 100 + int(round(corruption_rate * 100)))
    chosen = rng.choice(n, size=n_corrupt, replace=False)
    inst_corrupted[chosen] = True

    for i in chosen:
        ev_i = split.event_id[i]
        y_i = split.y[i]
        if condition == "within_event_mismatch":
            same_ev_other = np.where((bank_event_id == ev_i) & (np.arange(n) != i))[0]
            inst_ptr[i] = int(rng.choice(same_ev_other))
        elif condition == "cross_event_mismatch":
            diff_cls_ev = np.where((bank_event_id != ev_i) & (split.y != y_i))[0]
            pool = diff_cls_ev if len(diff_cls_ev) > 0 else np.where(bank_event_id != ev_i)[0]
            inst_ptr[i] = int(rng.choice(pool))
        elif condition == "corrupted_event_membership":
            diff_cls_ev = np.where((bank_event_id != ev_i) & (split.y != y_i))[0]
            pool = diff_cls_ev if len(diff_cls_ev) > 0 else np.where(bank_event_id != ev_i)[0]
            j = int(rng.choice(pool))
            inst_ptr[i] = j
            event_ptr[i] = bank_event_id[j]
            event_corrupted[i] = True

    return TeacherBankView(
        teacher_bank_x_t=teacher_bank_x_t,
        bank_event_id=bank_event_id,
        inst_ptr=inst_ptr,
        event_ptr=event_ptr,
        inst_corrupted_mask=inst_corrupted,
        event_corrupted_mask=event_corrupted,
    )
