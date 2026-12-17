"""GT-1: Label-scarce transfer runner with matched 1,860-param MLPs & official MST-Distill KD."""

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

from acmmm.qa.gt0_benchmark import DEFAULT_MST_DISTILL_PATH, GT0Dataset, generate_gt0_dataset, mst_kd_loss
from acmmm.qa.gt0_runner import MLPNet, _standardize
from acmmm.qa.gt1_benchmark import (
    GT1_CORRUPTION_RATES,
    GT1_SEEDS,
    PAIRING_CONDITIONS,
    LabelBudgetView,
    TeacherBankView,
    build_teacher_bank,
    create_label_budget,
    require_official_kd,
)
from acmmm.qa.gt1_reference import compute_accuracy_and_macro_f1, summarize_paired_differences


GT1_METHODS = (
    "labeled_only",
    "labeled_only_ls",
    "self_training",
    "exact_pair_hard",
    "exact_pair_soft",
    "event_level_hard",
    "event_level_soft",
    "shuffled_event_teacher",
    "uninformative_teacher",
)


def _predict_int(model: MLPNet, x: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(x))
        return logits.argmax(dim=1).numpy()


def train_supervised_masked(
    x_tr: np.ndarray,
    y_visible: np.ndarray,
    labeled_mask: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    *,
    seed: int,
    epochs: int = 80,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    label_smoothing: float = 0.0,
) -> tuple[MLPNet, float]:
    """Train matched 1,860-param MLP strictly on labeled_mask rows (y_visible >= 0)."""
    assert np.all(y_visible[labeled_mask] >= 0), "Labeled mask must have valid visible labels"
    torch.manual_seed(seed)
    model = MLPNet(in_dim=x_tr.shape[1], hidden_dim=64, n_classes=4)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    xt = torch.from_numpy(x_tr[labeled_mask])
    yt = torch.from_numpy(y_visible[labeled_mask])

    best_val = -1.0
    best_state = copy.deepcopy(model.state_dict())
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(xt), yt, label_smoothing=label_smoothing)
        loss.backward()
        opt.step()

        va_acc, _ = compute_accuracy_and_macro_f1(y_va, _predict_int(model, x_va))
        if va_acc > best_val:
            best_val = va_acc
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return model, best_val


def train_semisup_hard(
    x_tr: np.ndarray,
    y_visible: np.ndarray,
    labeled_mask: np.ndarray,
    pseudo_labels: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    *,
    alpha: float,
    seed: int,
    epochs: int = 80,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
) -> tuple[MLPNet, float]:
    """Train student with CE on labeled_mask + alpha * CE on unlabeled pseudo-labels."""
    assert np.all(y_visible[labeled_mask] >= 0)
    torch.manual_seed(seed)
    model = MLPNet(in_dim=x_tr.shape[1], hidden_dim=64, n_classes=4)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    x_lab = torch.from_numpy(x_tr[labeled_mask])
    y_lab = torch.from_numpy(y_visible[labeled_mask])
    unlab_mask = ~labeled_mask
    use_unlab = bool(np.any(unlab_mask))
    x_p = torch.from_numpy(x_tr[unlab_mask] if use_unlab else x_tr)
    y_p = torch.from_numpy(pseudo_labels[unlab_mask] if use_unlab else pseudo_labels)

    best_val = -1.0
    best_state = copy.deepcopy(model.state_dict())
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss_lab = F.cross_entropy(model(x_lab), y_lab)
        loss_p = F.cross_entropy(model(x_p), y_p)
        loss = (1.0 - alpha) * loss_lab + alpha * loss_p
        loss.backward()
        opt.step()

        va_acc, _ = compute_accuracy_and_macro_f1(y_va, _predict_int(model, x_va))
        if va_acc > best_val:
            best_val = va_acc
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return model, best_val


def train_semisup_soft_kd(
    x_tr: np.ndarray,
    y_visible: np.ndarray,
    labeled_mask: np.ndarray,
    teacher_logits: np.ndarray,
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
    """Train student with CE on labeled_mask + official MST-Distill logit KD across pool."""
    assert np.all(y_visible[labeled_mask] >= 0)
    torch.manual_seed(seed)
    model = MLPNet(in_dim=x_tr.shape[1], hidden_dim=64, n_classes=4)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    x_lab = torch.from_numpy(x_tr[labeled_mask])
    y_lab = torch.from_numpy(y_visible[labeled_mask])
    x_all = torch.from_numpy(x_tr)
    t_all = torch.from_numpy(teacher_logits)

    best_val = -1.0
    best_state = copy.deepcopy(model.state_dict())
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss_lab = F.cross_entropy(model(x_lab), y_lab)
        loss_kd = mst_kd_loss(model(x_all), t_all, temperature=temperature, official_fn=official_kd_fn)
        loss = (1.0 - alpha) * loss_lab + alpha * loss_kd
        loss.backward()
        opt.step()

        va_acc, _ = compute_accuracy_and_macro_f1(y_va, _predict_int(model, x_va))
        if va_acc > best_val:
            best_val = va_acc
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return model, best_val


def build_gt1_teacher_targets(
    teacher_model: MLPNet,
    t_mean: np.ndarray,
    t_std: np.ndarray,
    bank: TeacherBankView,
    seed: int,
) -> dict[str, np.ndarray]:
    """Construct exact-pair, event-level, and shuffled-event logits from the SAME bank."""
    teacher_model.eval()
    with torch.no_grad():
        x_bank_norm = ((bank.teacher_bank_x_t - t_mean) / t_std).astype(np.float32)
        bank_logits = teacher_model(torch.from_numpy(x_bank_norm)).numpy()

    exact_logits = bank_logits[bank.inst_ptr]

    unique_evs = np.unique(bank.bank_event_id)
    ev_mean_map = {int(ev): bank_logits[bank.bank_event_id == ev].mean(axis=0) for ev in unique_evs}
    event_logits = np.stack([ev_mean_map[int(ev)] for ev in bank.event_ptr], axis=0)

    rng = np.random.default_rng(90000 + seed)
    perm_evs = rng.permutation(unique_evs)
    perm_map = {int(src): int(dst) for src, dst in zip(unique_evs, perm_evs)}
    shuffled_event_logits = np.stack([ev_mean_map[perm_map[int(ev)]] for ev in bank.event_ptr], axis=0)

    return {
        "exact_pair": exact_logits.astype(np.float32),
        "event_level": event_logits.astype(np.float32),
        "shuffled_event": shuffled_event_logits.astype(np.float32),
    }


def _train_teacher(
    ds: GT0Dataset,
    *,
    informative: bool,
    seed: int,
) -> tuple[MLPNet, np.ndarray, np.ndarray, float]:
    t_mean = ds.teacher_train.x_t.mean(axis=0, keepdims=True)
    t_std = np.maximum(ds.teacher_train.x_t.std(axis=0, keepdims=True), 1e-6)
    xt_tr = ((ds.teacher_train.x_t - t_mean) / t_std).astype(np.float32)
    xt_va = ((ds.teacher_val.x_t - t_mean) / t_std).astype(np.float32)

    y_tr = ds.teacher_train.y.copy()
    y_va_fit = ds.teacher_val.y.copy()
    if not informative:
        rng = np.random.default_rng(20000 + seed)
        rng.shuffle(y_tr)
        rng.shuffle(y_va_fit)

    mask_all = np.ones(len(y_tr), dtype=bool)
    model, _ = train_supervised_masked(
        xt_tr, y_tr, mask_all, xt_va, y_va_fit, seed=100 + seed
    )
    # ALWAYS measure teacher validation accuracy against ORIGINAL unshuffled labels!
    orig_val_acc, _ = compute_accuracy_and_macro_f1(ds.teacher_val.y, _predict_int(model, xt_va))
    return model, t_mean, t_std, orig_val_acc


def run_gt1_cell(
    ds: GT0Dataset,
    *,
    budget_name: str,
    condition: str,
    corruption: float,
    informative_teacher: bool,
    official_kd_fn: Any,
) -> dict[str, Any]:
    """Run all 9 matched methods for one GT-1 cell."""
    seed = ds.seed
    events_per_class = 2 if budget_name == "label_scarce" else None
    budget: LabelBudgetView = create_label_budget(
        ds.student_train, events_per_class=events_per_class, seed=seed
    )
    bank: TeacherBankView = build_teacher_bank(
        ds.student_train, condition=condition, corruption_rate=corruption, seed=seed
    )

    teacher_model, t_mean, t_std, teacher_orig_val_acc = _train_teacher(
        ds, informative=informative_teacher, seed=seed
    )
    uninf_teacher, u_mean, u_std, uninf_orig_val_acc = _train_teacher(
        ds, informative=False, seed=seed + 500
    )

    t_targets = build_gt1_teacher_targets(teacher_model, t_mean, t_std, bank, seed)
    u_targets = build_gt1_teacher_targets(uninf_teacher, u_mean, u_std, bank, seed)

    xs_tr, xs_va, xs_te = _standardize(
        ds.student_train.x_s, ds.student_val.x_s, ds.student_test.x_s
    )
    y_va, y_te = ds.student_val.y, ds.student_test.y

    out: dict[str, dict[str, Any]] = {}

    def _eval(mod: MLPNet, va_acc: float, param: float) -> dict[str, Any]:
        acc, f1 = compute_accuracy_and_macro_f1(y_te, _predict_int(mod, xs_te))
        return {"val_acc": va_acc, "test_acc": acc, "macro_f1": f1, "chosen_param": param}

    # 1. labeled_only
    m_lab, va_lab = train_supervised_masked(
        xs_tr, budget.y_visible, budget.labeled_mask, xs_va, y_va, seed=300 + seed
    )
    out["labeled_only"] = _eval(m_lab, va_lab, 0.0)

    # 2. labeled_only_ls
    best_va, best_m, best_eps = -1.0, m_lab, 0.1
    for eps in (0.1, 0.2):
        mod, va = train_supervised_masked(
            xs_tr, budget.y_visible, budget.labeled_mask, xs_va, y_va, seed=300 + seed, label_smoothing=eps
        )
        if va > best_va:
            best_va, best_m, best_eps = va, mod, eps
    out["labeled_only_ls"] = _eval(best_m, best_va, best_eps)

    # 3. self_training (student-only pseudo-labels from labeled_only)
    st_pseudo = _predict_int(m_lab, xs_tr)
    best_va, best_m, best_a = -1.0, m_lab, 0.25
    for alpha in (0.25, 0.50, 0.75):
        mod, va = train_semisup_hard(
            xs_tr, budget.y_visible, budget.labeled_mask, st_pseudo, xs_va, y_va, alpha=alpha, seed=300 + seed
        )
        if va > best_va:
            best_va, best_m, best_a = va, mod, alpha
    out["self_training"] = _eval(best_m, best_va, best_a)

    # 4 & 6. Hard teacher pseudo-labels (exact_pair_hard, event_level_hard)
    for name, logits in (("exact_pair_hard", t_targets["exact_pair"]), ("event_level_hard", t_targets["event_level"])):
        pseudo = logits.argmax(axis=1).astype(np.int64)
        best_va, best_m, best_a = -1.0, m_lab, 0.25
        for alpha in (0.25, 0.50, 0.75):
            mod, va = train_semisup_hard(
                xs_tr, budget.y_visible, budget.labeled_mask, pseudo, xs_va, y_va, alpha=alpha, seed=300 + seed
            )
            if va > best_va:
                best_va, best_m, best_a = va, mod, alpha
        out[name] = _eval(best_m, best_va, best_a)

    # 5, 7, 8, 9. Soft MST-Distill KD methods
    for name, logits in (
        ("exact_pair_soft", t_targets["exact_pair"]),
        ("event_level_soft", t_targets["event_level"]),
        ("shuffled_event_teacher", t_targets["shuffled_event"]),
        ("uninformative_teacher", u_targets["event_level"]),
    ):
        best_va, best_m, best_a = -1.0, m_lab, 0.25
        for alpha in (0.25, 0.50, 0.75):
            mod, va = train_semisup_soft_kd(
                xs_tr,
                budget.y_visible,
                budget.labeled_mask,
                logits,
                xs_va,
                y_va,
                alpha=alpha,
                seed=300 + seed,
                official_kd_fn=official_kd_fn,
            )
            if va > best_va:
                best_va, best_m, best_a = va, mod, alpha
        out[name] = _eval(best_m, best_va, best_a)

    return {
        "n_labeled": budget.n_labeled,
        "n_unlabeled": budget.n_unlabeled,
        "teacher_orig_val_acc": teacher_orig_val_acc,
        "uninf_orig_val_acc": uninf_orig_val_acc,
        "inst_corruption_rate": float(bank.inst_corrupted_mask.mean()),
        "event_corruption_rate": float(bank.event_corrupted_mask.mean()),
        "methods": out,
    }


def evaluate_gt1_gates(raw_cells: dict[str, Any]) -> dict[str, Any]:
    """Evaluate the 4 prespecified Task E feasibility gates on primary condition."""
    prim_50 = raw_cells["label_scarce"]["informative"]["cross_event_mismatch"]["0.50"]
    prim_00 = raw_cells["label_scarce"]["informative"]["cross_event_mismatch"]["0.00"]

    ev_soft = [prim_50[str(s)]["methods"]["event_level_soft"]["test_acc"] for s in GT1_SEEDS]
    ex_soft = [prim_50[str(s)]["methods"]["exact_pair_soft"]["test_acc"] for s in GT1_SEEDS]
    shuf_ev = [prim_50[str(s)]["methods"]["shuffled_event_teacher"]["test_acc"] for s in GT1_SEEDS]

    # Strongest validation-selected nonprivileged student baseline per seed
    best_stu = []
    for s in GT1_SEEDS:
        ms = prim_50[str(s)]["methods"]
        best_m = max(("labeled_only", "labeled_only_ls", "self_training"), key=lambda m: ms[m]["val_acc"])
        best_stu.append(ms[best_m]["test_acc"])

    g1 = summarize_paired_differences(ev_soft, best_stu)
    g2 = summarize_paired_differences(ev_soft, ex_soft)
    g3 = summarize_paired_differences(ev_soft, shuf_ev)

    # Gate 4: at least one informative teacher method > strongest student baseline at p=0.00
    best_stu_00 = []
    for s in GT1_SEEDS:
        ms = prim_00[str(s)]["methods"]
        best_m = max(("labeled_only", "labeled_only_ls", "self_training"), key=lambda m: ms[m]["val_acc"])
        best_stu_00.append(ms[best_m]["test_acc"])
    clean_gains = {}
    for tm in ("exact_pair_hard", "exact_pair_soft", "event_level_hard", "event_level_soft"):
        vals = [prim_00[str(s)]["methods"][tm]["test_acc"] for s in GT1_SEEDS]
        clean_gains[tm] = summarize_paired_differences(vals, best_stu_00)["mean"]

    pass_g1 = (g1["mean"] >= 0.02) and (g1["wins"] >= 7)
    pass_g2 = g2["mean"] >= 0.01
    pass_g3 = g3["mean"] > 0.0
    pass_g4 = any(v > 0.0 for v in clean_gains.values())

    outcome = (
        "SUPPORTED FOR REAL-DATA QUALIFICATION"
        if (pass_g1 and pass_g2 and pass_g3 and pass_g4)
        else "NEGATIVE"
    )
    return {
        "pass_gate1_vs_student": pass_g1,
        "pass_gate2_vs_exact_pair": pass_g2,
        "pass_gate3_vs_shuffled": pass_g3,
        "pass_gate4_clean_positive": pass_g4,
        "gate1_diff": g1,
        "gate2_diff": g2,
        "gate3_diff": g3,
        "clean_gains": clean_gains,
        "outcome": outcome,
    }


def run_gt1_experiment(
    out_path: Path = Path(
        "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/gt1-results/gt1_results.json"
    ),
    mst_root: Path = DEFAULT_MST_DISTILL_PATH,
) -> dict[str, Any]:
    """Run full 10-seed GT-1 experiment across budgets, teacher conditions, and pairing regimes."""
    t0 = time.perf_counter()
    official_kd_fn = require_official_kd(mst_root)
    torch.set_num_threads(1)

    datasets = {seed: generate_gt0_dataset(seed) for seed in GT1_SEEDS}
    raw_cells: dict[str, Any] = {}
    summary: dict[str, Any] = {}

    # Primary: label_scarce across all 3 conditions x 3 rates x 2 teacher conditions
    # Secondary control: full_labeled on primary cross_event_mismatch (informative)
    plan = [
        ("label_scarce", "informative", PAIRING_CONDITIONS),
        ("label_scarce", "uninformative", ("cross_event_mismatch",)),
        ("full_labeled", "informative", ("cross_event_mismatch",)),
    ]
    for budget_name, t_cond, conds in plan:
        inf_flag = t_cond == "informative"
        raw_cells.setdefault(budget_name, {})[t_cond] = {}
        summary.setdefault(budget_name, {})[t_cond] = {}
        for cond in conds:
            raw_cells[budget_name][t_cond][cond] = {}
            summary[budget_name][t_cond][cond] = {}
            for corr in GT1_CORRUPTION_RATES:
                c_key = f"{corr:.2f}"
                raw_cells[budget_name][t_cond][cond][c_key] = {}
                for seed in GT1_SEEDS:
                    raw_cells[budget_name][t_cond][cond][c_key][str(seed)] = run_gt1_cell(
                        datasets[seed],
                        budget_name=budget_name,
                        condition=cond,
                        corruption=corr,
                        informative_teacher=inf_flag,
                        official_kd_fn=official_kd_fn,
                    )
                agg: dict[str, Any] = {}
                base_accs = [
                    raw_cells[budget_name][t_cond][cond][c_key][str(s)]["methods"]["labeled_only"]["test_acc"]
                    for s in GT1_SEEDS
                ]
                for m in GT1_METHODS:
                    accs = [
                        raw_cells[budget_name][t_cond][cond][c_key][str(s)]["methods"][m]["test_acc"]
                        for s in GT1_SEEDS
                    ]
                    f1s = [
                        raw_cells[budget_name][t_cond][cond][c_key][str(s)]["methods"][m]["macro_f1"]
                        for s in GT1_SEEDS
                    ]
                    pair = summarize_paired_differences(accs, base_accs)
                    agg[m] = {
                        "acc_mean": float(np.mean(accs)),
                        "acc_sd": float(np.std(accs, ddof=1)),
                        "f1_mean": float(np.mean(f1s)),
                        "f1_sd": float(np.std(f1s, ddof=1)),
                        "gain_vs_labeled_only": pair,
                    }
                summary[budget_name][t_cond][cond][c_key] = agg

    gates = evaluate_gt1_gates(raw_cells)
    elapsed = float(time.perf_counter() - t0)
    payload = {
        "seeds": list(GT1_SEEDS),
        "corruption_rates": list(GT1_CORRUPTION_RATES),
        "elapsed_sec": elapsed,
        "gates": gates,
        "summary": summary,
        "raw_cells": raw_cells,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"[GT-1] Complete in {elapsed:.2f}s | Outcome: {gates['outcome']}", flush=True)
    return payload


if __name__ == "__main__":
    run_gt1_experiment()
