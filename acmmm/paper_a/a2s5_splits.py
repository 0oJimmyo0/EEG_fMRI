"""Deterministic grouped splits for A2-S5 development experiments."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np


def _tie_hash(prefix: str, group: str) -> str:
    return hashlib.sha256(f"{prefix}|{group}".encode()).hexdigest()


def greedy_assign_folds(
    groups: list[str],
    class_counts: dict[str, np.ndarray],
    n_folds: int,
    *,
    prefix: str = "fold",
    seed: int = 0,
) -> dict[str, int]:
    """Assign groups to equal-target folds balancing class sample counts and group counts."""
    total = np.sum([class_counts[g] for g in groups], axis=0).astype(np.float64)
    K = total.size
    target_frac = 1.0 / float(n_folds)
    fold_counts = np.zeros((n_folds, K), dtype=np.float64)
    fold_groups = np.zeros(n_folds, dtype=np.float64)
    out: dict[str, int] = {}
    def key(g: str) -> tuple[Any, ...]:
        cc = class_counts[g]
        rare_vals = [total[k] / max(1.0, cc[k]) for k in range(K) if cc[k] > 0]
        rare = min(rare_vals) if rare_vals else 1e9
        return (float(rare), -float(np.sum(cc)), _tie_hash(f"{prefix}|{seed}", g))
    ordered = sorted(groups, key=key)
    total_groups = float(len(groups))
    for g in ordered:
        cc = class_counts[g]
        best_f = 0; best_score = None
        for f in range(n_folds):
            new_c = fold_counts.copy(); new_c[f] += cc
            new_g = fold_groups.copy(); new_g[f] += 1.0
            score = 0.0
            for k in range(K):
                if total[k] > 0:
                    score += float(np.sum(((new_c[:, k] / total[k]) - target_frac) ** 2))
            score += 0.05 * float(np.sum(((new_g / total_groups) - target_frac) ** 2))
            if best_score is None or score < best_score - 1e-15:
                best_score = score; best_f = f
        out[g] = best_f
        fold_counts[best_f] += cc; fold_groups[best_f] += 1.0
    return out


def select_budget_groups(
    groups: list[str],
    class_counts: dict[str, np.ndarray],
    pct: int,
    *,
    prefix: str = "budget",
    seed: int = 0,
) -> list[str]:
    """Select a deterministic stratified subset of training groups (exact size round(n*pct/100))."""
    n = len(groups)
    if pct == 100:
        return sorted(groups)
    target_n = int(round(n * float(pct) / 100.0))
    target_n = max(1, min(n, target_n))
    K = len(next(iter(class_counts.values())))
    total = np.sum([class_counts[g] for g in groups], axis=0).astype(np.float64)
    selected: list[str] = []
    sel_counts = np.zeros(K, dtype=np.float64)
    # Forced rare-class coverage: at least min(2, available class-group count) groups per class.
    class_groups = {k: [] for k in range(K)}
    for g in groups:
        for k in range(K):
            if class_counts[g][k] > 0:
                class_groups[k].append(g)
    for k in sorted(range(K), key=lambda kk: (len(class_groups[kk]), int(total[kk]), kk)):
        need = min(2, len(class_groups[k]))
        have = sum(1 for g in selected if class_counts[g][k] > 0)
        if have >= need:
            continue
        candidates = [g for g in class_groups[k] if g not in selected]
        candidates.sort(key=lambda g: _tie_hash(f"{prefix}|{seed}|{k}", g))
        for g in candidates[:need - have]:
            if len(selected) >= target_n:
                break
            selected.append(g); sel_counts += class_counts[g]
    remaining = [g for g in groups if g not in set(selected)]
    remaining.sort(key=lambda g: _tie_hash(f"{prefix}|{seed}", g))
    target_class = total * (target_n / float(n))
    scale = np.maximum(total, 1.0)
    while len(selected) < target_n and remaining:
        best_i = 0; best_score = None
        for i, g in enumerate(remaining):
            new_c = sel_counts + class_counts[g]
            score = float(np.sum(((new_c - target_class) / scale) ** 2))
            # small deterministic tie preference from seeded ordering
            score += 1e-12 * i
            if best_score is None or score < best_score - 1e-15:
                best_score = score; best_i = i
        g = remaining.pop(best_i)
        selected.append(g); sel_counts += class_counts[g]
    return sorted(selected)


def class_support(groups: list[str], class_counts: dict[str, np.ndarray], y_by_group: dict[str, np.ndarray],
                  K: int) -> dict[str, Any]:
    counts = np.zeros(K, dtype=int)
    n_samples = 0
    for g in groups:
        counts += y_by_group[g].astype(int); n_samples += int(y_by_group[g].size)
    return {"n_groups": len(groups), "n_samples": int(n_samples),
            "class_counts": counts.tolist(), "missing_classes": [k for k in range(K) if counts[k] == 0]}


def assign_inner_folds(
    groups: list[str],
    class_counts: dict[str, np.ndarray],
    n_folds: int,
    *,
    prefix: str = "inner",
    seed: int = 0,
) -> dict[str, int]:
    fm = greedy_assign_folds(groups, class_counts, n_folds, prefix=prefix, seed=seed)
    return fm
