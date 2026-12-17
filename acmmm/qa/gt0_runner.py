"""GT-0: Minimal transfer feasibility runner comparing supervision granularities."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from acmmm.qa.gt0_benchmark import (
    CORRUPTION_RATES,
    DEFAULT_MST_DISTILL_PATH,
    SEEDS,
    GT0Dataset,
    corrupt_instance_pairing,
    generate_gt0_dataset,
    load_mst_distillation_loss,
    mst_kd_loss,
)


METHODS = (
    "unimodal",
    "exact_pair_kd",
    "event_level_kd",
    "task_level_kd",
    "within_class_shuffled_kd",
    "label_smoothing",
    "random_teacher_kd",
    "oracle_val_granularity",
)


class MLPNet(nn.Module):
    """Matched-capacity 2-layer MLP for synthetic feature vectors."""

    def __init__(self, in_dim: int = 24, hidden_dim: int = 64, n_classes: int = 4) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)))


def _standardize(train: np.ndarray, *others: np.ndarray) -> tuple[np.ndarray, ...]:
    mean = train.mean(axis=0, keepdims=True)
    std = np.maximum(train.std(axis=0, keepdims=True), 1e-6)
    return tuple(((arr - mean) / std).astype(np.float32) for arr in (train, *others))


def _accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    return float((logits.argmax(dim=1) == y).float().mean().item())


def train_mlp_supervised(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    *,
    seed: int,
    epochs: int = 80,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    label_smoothing: float = 0.0,
) -> tuple[MLPNet, float]:
    """Train matched-capacity MLP with CE (or label smoothing) and val selection."""
    torch.manual_seed(seed)
    model = MLPNet(in_dim=x_tr.shape[1], hidden_dim=64, n_classes=4)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    xt = torch.from_numpy(x_tr)
    yt = torch.from_numpy(y_tr)
    xv = torch.from_numpy(x_va)
    yv = torch.from_numpy(y_va)

    best_val = -1.0
    best_state = copy.deepcopy(model.state_dict())
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        logits = model(xt)
        loss = F.cross_entropy(logits, yt, label_smoothing=label_smoothing)
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            va_acc = _accuracy(model(xv), yv)
        if va_acc > best_val:
            best_val = va_acc
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return model, best_val


def train_mlp_distilled(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    teacher_logits_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    *,
    alpha: float,
    seed: int,
    official_kd_fn: Any,
    epochs: int = 80,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    temperature: float = 4.0,
) -> tuple[MLPNet, float]:
    """Train student MLP using MST-Distill KD loss + CE and val selection."""
    torch.manual_seed(seed)
    model = MLPNet(in_dim=x_tr.shape[1], hidden_dim=64, n_classes=4)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    xt = torch.from_numpy(x_tr)
    yt = torch.from_numpy(y_tr)
    t_log = torch.from_numpy(teacher_logits_tr)
    xv = torch.from_numpy(x_va)
    yv = torch.from_numpy(y_va)

    best_val = -1.0
    best_state = copy.deepcopy(model.state_dict())
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        s_log = model(xt)
        loss_ce = F.cross_entropy(s_log, yt)
        loss_kd = mst_kd_loss(s_log, t_log, temperature=temperature, official_fn=official_kd_fn)
        loss = (1.0 - alpha) * loss_ce + alpha * loss_kd
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            va_acc = _accuracy(model(xv), yv)
        if va_acc > best_val:
            best_val = va_acc
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return model, best_val


def _build_teacher_targets(
    ds: GT0Dataset,
    teacher_model: MLPNet,
    t_mean: np.ndarray,
    t_std: np.ndarray,
    x_t_obs: np.ndarray,
    seed: int,
) -> dict[str, np.ndarray]:
    """Build exact-pair, event-level, task-level, and within-class-shuffled logits."""
    teacher_model.eval()
    with torch.no_grad():
        x_tr_norm = ((ds.teacher_train.x_t - t_mean) / t_std).astype(np.float32)
        t_pool_logits = teacher_model(torch.from_numpy(x_tr_norm)).numpy()

        x_obs_norm = ((x_t_obs - t_mean) / t_std).astype(np.float32)
        exact_logits = teacher_model(torch.from_numpy(x_obs_norm)).numpy()

        x_ev_clean_norm = ((ds.student_train.x_t - t_mean) / t_std).astype(np.float32)
        ev_inst_logits = teacher_model(torch.from_numpy(x_ev_clean_norm)).numpy()

    # Event-level mean teacher logits (coarse event correspondence)
    event_logits = np.zeros_like(exact_logits)
    ev_ids = ds.student_train.event_id
    for ev in np.unique(ev_ids):
        mask = ev_ids == ev
        event_logits[mask] = ev_inst_logits[mask].mean(axis=0, keepdims=True)

    # Task-level mean teacher logits from teacher_train ONLY
    task_logits = np.zeros_like(exact_logits)
    y_st = ds.student_train.y
    for c in range(ds.n_classes):
        pool_mask = ds.teacher_train.y == c
        cls_mean = t_pool_logits[pool_mask].mean(axis=0, keepdims=True)
        task_logits[y_st == c] = cls_mean

    # Within-class shuffled teacher logits from teacher_train ONLY
    rng = np.random.default_rng(50000 + seed)
    shuffled_logits = np.zeros_like(exact_logits)
    for c in range(ds.n_classes):
        pool_idx = np.where(ds.teacher_train.y == c)[0]
        st_idx = np.where(y_st == c)[0]
        picks = rng.choice(pool_idx, size=len(st_idx), replace=True)
        shuffled_logits[st_idx] = t_pool_logits[picks]

    return {
        "exact_pair_kd": exact_logits,
        "event_level_kd": event_logits,
        "task_level_kd": task_logits,
        "within_class_shuffled_kd": shuffled_logits,
    }


def run_single_cell(
    ds: GT0Dataset,
    *,
    corruption: float,
    informative_teacher: bool,
    official_kd_fn: Any,
) -> dict[str, Any]:
    """Run all 8 methods for one (seed, corruption, teacher_condition) cell."""
    seed = ds.seed
    t_mean = ds.teacher_train.x_t.mean(axis=0, keepdims=True)
    t_std = np.maximum(ds.teacher_train.x_t.std(axis=0, keepdims=True), 1e-6)
    xt_tr_norm = ((ds.teacher_train.x_t - t_mean) / t_std).astype(np.float32)
    xt_va_norm = ((ds.teacher_val.x_t - t_mean) / t_std).astype(np.float32)

    rng_t = np.random.default_rng(20000 + seed)
    y_t_tr = ds.teacher_train.y.copy()
    y_t_va = ds.teacher_val.y.copy()
    if not informative_teacher:
        rng_t.shuffle(y_t_tr)
        rng_t.shuffle(y_t_va)

    teacher_model, teacher_val_acc = train_mlp_supervised(
        xt_tr_norm, y_t_tr, xt_va_norm, y_t_va, seed=100 + seed
    )

    # Always also build an uninformative teacher for the random_teacher_kd baseline
    rng_u = np.random.default_rng(30000 + seed)
    y_u_tr = ds.teacher_train.y.copy()
    y_u_va = ds.teacher_val.y.copy()
    rng_u.shuffle(y_u_tr)
    rng_u.shuffle(y_u_va)
    rand_teacher, _ = train_mlp_supervised(
        xt_tr_norm, y_u_tr, xt_va_norm, y_u_va, seed=200 + seed
    )

    xs_tr, xs_va, xs_te = _standardize(
        ds.student_train.x_s, ds.student_val.x_s, ds.student_test.x_s
    )
    y_tr, y_va, y_te = ds.student_train.y, ds.student_val.y, ds.student_test.y
    x_te_t = torch.from_numpy(xs_te)
    y_te_t = torch.from_numpy(y_te)

    x_t_obs, corr_mask = corrupt_instance_pairing(
        ds.student_train.x_t,
        ds.student_train.event_id,
        ds.student_train.y,
        corruption,
        seed=40000 + seed * 100 + int(round(corruption * 100)),
    )
    targets = _build_teacher_targets(ds, teacher_model, t_mean, t_std, x_t_obs, seed)
    rand_targets = _build_teacher_targets(ds, rand_teacher, t_mean, t_std, x_t_obs, seed)
    targets["random_teacher_kd"] = rand_targets["exact_pair_kd"]

    results: dict[str, dict[str, float]] = {}

    # 1. Unimodal
    m_uni, va_uni = train_mlp_supervised(xs_tr, y_tr, xs_va, y_va, seed=300 + seed)
    with torch.no_grad():
        te_uni = _accuracy(m_uni(x_te_t), y_te_t)
    results["unimodal"] = {"val_acc": va_uni, "test_acc": te_uni, "chosen_param": 0.0}

    # 2-5, 7: KD methods with val-selected alpha in {0.25, 0.50, 0.75}
    for m_name in (
        "exact_pair_kd",
        "event_level_kd",
        "task_level_kd",
        "within_class_shuffled_kd",
        "random_teacher_kd",
    ):
        best_va, best_te, best_a = -1.0, 0.0, 0.25
        for alpha in (0.25, 0.50, 0.75):
            mod, va_acc = train_mlp_distilled(
                xs_tr,
                y_tr,
                targets[m_name],
                xs_va,
                y_va,
                alpha=alpha,
                seed=300 + seed,
                official_kd_fn=official_kd_fn,
            )
            if va_acc > best_va:
                best_va = va_acc
                best_a = alpha
                with torch.no_grad():
                    best_te = _accuracy(mod(x_te_t), y_te_t)
        results[m_name] = {"val_acc": best_va, "test_acc": best_te, "chosen_param": best_a}

    # 6. Label smoothing with val-selected eps in {0.1, 0.2}
    best_va, best_te, best_eps = -1.0, 0.0, 0.1
    for eps in (0.1, 0.2):
        mod, va_acc = train_mlp_supervised(
            xs_tr, y_tr, xs_va, y_va, seed=300 + seed, label_smoothing=eps
        )
        if va_acc > best_va:
            best_va = va_acc
            best_eps = eps
            with torch.no_grad():
                best_te = _accuracy(mod(x_te_t), y_te_t)
    results["label_smoothing"] = {"val_acc": best_va, "test_acc": best_te, "chosen_param": best_eps}

    # 8. Oracle supervision-granularity selection (validation-only)
    gran_candidates = ("unimodal", "exact_pair_kd", "event_level_kd", "task_level_kd")
    best_gran = max(gran_candidates, key=lambda g: results[g]["val_acc"])
    results["oracle_val_granularity"] = {
        "val_acc": results[best_gran]["val_acc"],
        "test_acc": results[best_gran]["test_acc"],
        "chosen_granularity": best_gran,
    }

    return {
        "teacher_val_acc": teacher_val_acc,
        "actual_corruption_rate": float(corr_mask.mean()),
        "methods": results,
    }


def run_gt0_experiment(
    out_path: Path = Path(
        "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/gt0-results/gt0_results.json"
    ),
    mst_root: Path = DEFAULT_MST_DISTILL_PATH,
) -> dict[str, Any]:
    """Run full 5-seed x 5-corruption x 2-teacher-condition GT-0 experiment."""
    t0 = time.perf_counter()
    official_kd_fn = load_mst_distillation_loss(mst_root) if mst_root.exists() else None
    torch.set_num_threads(1)

    raw_cells: dict[str, Any] = {}
    summary: dict[str, Any] = {}
    for cond_name, inf_flag in (("informative", True), ("uninformative", False)):
        raw_cells[cond_name] = {}
        summary[cond_name] = {}
        for corr in CORRUPTION_RATES:
            c_key = f"{corr:.2f}"
            raw_cells[cond_name][c_key] = {}
            for seed in SEEDS:
                ds = generate_gt0_dataset(seed)
                raw_cells[cond_name][c_key][str(seed)] = run_single_cell(
                    ds,
                    corruption=corr,
                    informative_teacher=inf_flag,
                    official_kd_fn=official_kd_fn,
                )

            # Aggregate across seeds
            agg: dict[str, Any] = {}
            uni_accs = [raw_cells[cond_name][c_key][str(s)]["methods"]["unimodal"]["test_acc"] for s in SEEDS]
            for m in METHODS:
                accs = [raw_cells[cond_name][c_key][str(s)]["methods"][m]["test_acc"] for s in SEEDS]
                gains = [a - u for a, u in zip(accs, uni_accs)]
                agg[m] = {
                    "acc_mean": float(np.mean(accs)),
                    "acc_sd": float(np.std(accs, ddof=1)),
                    "gain_mean": float(np.mean(gains)),
                    "gain_sd": float(np.std(gains, ddof=1)),
                    "neg_transfer_count": int(sum(g < 0.0 for g in gains)),
                    "per_seed_acc": accs,
                }
            summary[cond_name][c_key] = agg

    elapsed = float(time.perf_counter() - t0)
    payload = {
        "seeds": list(SEEDS),
        "corruption_rates": list(CORRUPTION_RATES),
        "elapsed_sec": elapsed,
        "summary": summary,
        "raw_cells": raw_cells,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"[GT-0] Complete in {elapsed:.2f}s -> {out_path}", flush=True)
    return payload


if __name__ == "__main__":
    run_gt0_experiment()
