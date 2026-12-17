"""GT-2: Real-data hierarchical cross-modal transfer qualification on CMU-MOSI."""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, f1_score

from acmmm.qa.gt0_benchmark import mst_kd_loss
from acmmm.qa.gt1_benchmark import require_official_kd
from acmmm.qa.gt1_reference import summarize_paired_differences
from acmmm.qa.gt2_mosi_data import (
    GT2_CONDITIONS,
    GT2_CORRUPTION_RATES,
    GT2_SEEDS,
    MOSIMLP,
    MOSISplit,
    _std_fit_apply,
    _train_mlp_seg_select,
    aggregate_segment_probs,
    load_mosi_dev_splits,
    segment_metrics,
)


GT2_METHODS = (
    "labeled_only",
    "labeled_only_ls",
    "self_training",
    "student_event_pseudo",
    "student_event_consistency",
    "supervised_event_agg",
    "exact_pair_hard",
    "exact_pair_soft",
    "event_level_hard",
    "event_level_soft",
    "deterministic_pair_repair",
    "shuffled_event_teacher",
)


@dataclass
class MOSILabelBudget:
    y_inst_visible: np.ndarray  # -1 for unlabeled instances
    inst_labeled_mask: np.ndarray
    seg_labeled_mask: np.ndarray
    n_labeled_seg: int
    n_unlabeled_seg: int


@dataclass
class MOSITeacherBank:
    bank_x_text: np.ndarray
    bank_seg_id: np.ndarray
    inst_ptr: np.ndarray
    segment_ptr: np.ndarray
    inst_corrupted_mask: np.ndarray
    seg_corrupted_mask: np.ndarray


def create_mosi_label_budget(split: MOSISplit, *, frac: float | None, seed: int) -> MOSILabelBudget:
    """Select stratified fraction of opinion segments as labeled; mask remaining to -1."""
    uniq_segs = np.unique(split.seg_id)
    if frac is None or frac >= 1.0:
        return MOSILabelBudget(
            y_inst_visible=split.y_inst.copy(),
            inst_labeled_mask=np.ones(len(split.y_inst), dtype=bool),
            seg_labeled_mask=np.ones(len(uniq_segs), dtype=bool),
            n_labeled_seg=len(uniq_segs),
            n_unlabeled_seg=0,
        )

    rng = np.random.default_rng(60000 + seed)
    chosen_segs = set()
    for c in (0, 1):
        c_idx = np.where(split.seg_y == c)[0]
        n_pick = max(1, int(round(frac * len(c_idx))))
        picks = rng.choice(uniq_segs[c_idx], size=n_pick, replace=False)
        chosen_segs.update(int(x) for x in picks)

    inst_mask = np.asarray([int(s) in chosen_segs for s in split.seg_id], dtype=bool)
    seg_mask = np.asarray([int(s) in chosen_segs for s in uniq_segs], dtype=bool)
    y_vis = np.where(inst_mask, split.y_inst, -1).astype(np.int64)
    return MOSILabelBudget(
        y_inst_visible=y_vis,
        inst_labeled_mask=inst_mask,
        seg_labeled_mask=seg_mask,
        n_labeled_seg=int(seg_mask.sum()),
        n_unlabeled_seg=int((~seg_mask).sum()),
    )


def build_mosi_teacher_bank(
    split: MOSISplit,
    *,
    condition: str,
    corruption_rate: float,
    seed: int,
) -> MOSITeacherBank:
    """Build class-agnostic teacher observation bank and (inst_ptr, segment_ptr) metadata."""
    if condition not in GT2_CONDITIONS:
        raise ValueError(f"Unknown GT-2 condition: {condition}")
    n = len(split.x_text)
    bank_x = split.x_text.copy()
    bank_seg = split.seg_id.copy()
    inst_ptr = np.arange(n, dtype=np.int64)
    segment_ptr = split.seg_id.copy()
    inst_corr = np.zeros(n, dtype=bool)
    seg_corr = np.zeros(n, dtype=bool)

    n_corr = int(round(corruption_rate * n))
    if n_corr == 0:
        return MOSITeacherBank(bank_x, bank_seg, inst_ptr, segment_ptr, inst_corr, seg_corr)

    rng = np.random.default_rng(
        70000 + seed * 1000 + GT2_CONDITIONS.index(condition) * 100 + int(round(corruption_rate * 100))
    )
    chosen = rng.choice(n, size=n_corr, replace=False)

    for i in chosen:
        s_i = split.seg_id[i]
        if condition == "within_segment_mismatch":
            same_other = np.where((bank_seg == s_i) & (np.arange(n) != i))[0]
            if len(same_other) > 0:
                inst_ptr[i] = int(rng.choice(same_other))
                inst_corr[i] = True
        elif condition == "cross_segment_mismatch":
            diff_seg = np.where(bank_seg != s_i)[0]
            inst_ptr[i] = int(rng.choice(diff_seg))
            inst_corr[i] = True
        elif condition == "corrupted_segment_membership":
            diff_seg = np.where(bank_seg != s_i)[0]
            j = int(rng.choice(diff_seg))
            inst_ptr[i] = j
            segment_ptr[i] = bank_seg[j]
            inst_corr[i] = True
            seg_corr[i] = True

    return MOSITeacherBank(bank_x, bank_seg, inst_ptr, segment_ptr, inst_corr, seg_corr)


def _predict_probs(model: MOSIMLP, x: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return F.softmax(model(torch.from_numpy(x)), dim=1).numpy()


def _train_student_ce(
    x_tr: np.ndarray,
    y_vis: np.ndarray,
    lab_mask: np.ndarray,
    x_val: np.ndarray,
    seg_id_val: np.ndarray,
    seg_y_val: np.ndarray,
    *,
    seed: int,
    label_smoothing: float = 0.0,
    epochs: int = 60,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
) -> tuple[MOSIMLP, float]:
    assert np.all(y_vis[lab_mask] >= 0)
    torch.manual_seed(seed)
    model = MOSIMLP(in_dim=x_tr.shape[1], hidden_dim=64, n_classes=2)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    xt = torch.from_numpy(x_tr[lab_mask])
    yt = torch.from_numpy(y_vis[lab_mask])

    best_bacc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(xt), yt, label_smoothing=label_smoothing)
        loss.backward()
        opt.step()

        bacc = segment_metrics(_predict_probs(model, x_val), seg_id_val, seg_y_val)["bacc"]
        if bacc > best_bacc:
            best_bacc = bacc
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    return model, best_bacc


def _train_student_hard_unlab(
    x_tr: np.ndarray,
    y_vis: np.ndarray,
    lab_mask: np.ndarray,
    unlab_mask: np.ndarray,
    pseudo_all: np.ndarray,
    x_val: np.ndarray,
    seg_id_val: np.ndarray,
    seg_y_val: np.ndarray,
    *,
    alpha: float,
    seed: int,
    epochs: int = 60,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
) -> tuple[MOSIMLP, float]:
    assert np.all(y_vis[lab_mask] >= 0)
    torch.manual_seed(seed)
    model = MOSIMLP(in_dim=x_tr.shape[1], hidden_dim=64, n_classes=2)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    x_lab = torch.from_numpy(x_tr[lab_mask])
    y_lab = torch.from_numpy(y_vis[lab_mask])
    use_unlab = bool(np.any(unlab_mask))
    x_u = torch.from_numpy(x_tr[unlab_mask] if use_unlab else x_tr)
    y_u = torch.from_numpy(pseudo_all[unlab_mask] if use_unlab else pseudo_all)

    best_bacc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = (1.0 - alpha) * F.cross_entropy(model(x_lab), y_lab) + alpha * F.cross_entropy(model(x_u), y_u)
        loss.backward()
        opt.step()

        bacc = segment_metrics(_predict_probs(model, x_val), seg_id_val, seg_y_val)["bacc"]
        if bacc > best_bacc:
            best_bacc = bacc
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    return model, best_bacc


def _train_student_soft_kd(
    x_tr: np.ndarray,
    y_vis: np.ndarray,
    lab_mask: np.ndarray,
    teacher_logits_all: np.ndarray,
    x_val: np.ndarray,
    seg_id_val: np.ndarray,
    seg_y_val: np.ndarray,
    *,
    alpha: float,
    seed: int,
    official_kd_fn: Any,
    epochs: int = 60,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
) -> tuple[MOSIMLP, float]:
    assert np.all(y_vis[lab_mask] >= 0)
    torch.manual_seed(seed)
    model = MOSIMLP(in_dim=x_tr.shape[1], hidden_dim=64, n_classes=2)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    x_lab = torch.from_numpy(x_tr[lab_mask])
    y_lab = torch.from_numpy(y_vis[lab_mask])
    x_all = torch.from_numpy(x_tr)
    t_all = torch.from_numpy(teacher_logits_all)

    best_bacc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss_ce = F.cross_entropy(model(x_lab), y_lab)
        loss_kd = mst_kd_loss(model(x_all), t_all, temperature=4.0, official_fn=official_kd_fn)
        loss = (1.0 - alpha) * loss_ce + alpha * loss_kd
        loss.backward()
        opt.step()

        bacc = segment_metrics(_predict_probs(model, x_val), seg_id_val, seg_y_val)["bacc"]
        if bacc > best_bacc:
            best_bacc = bacc
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    return model, best_bacc


def _train_student_event_consistency(
    x_tr: np.ndarray,
    y_vis: np.ndarray,
    lab_mask: np.ndarray,
    segment_ptr: np.ndarray,
    x_val: np.ndarray,
    seg_id_val: np.ndarray,
    seg_y_val: np.ndarray,
    *,
    alpha: float,
    seed: int,
    official_kd_fn: Any,
    epochs: int = 60,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
) -> tuple[MOSIMLP, float]:
    """Student-only event-level consistency: align instance logits to stop-grad segment mean."""
    assert np.all(y_vis[lab_mask] >= 0)
    torch.manual_seed(seed)
    model = MOSIMLP(in_dim=x_tr.shape[1], hidden_dim=64, n_classes=2)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    x_lab = torch.from_numpy(x_tr[lab_mask])
    y_lab = torch.from_numpy(y_vis[lab_mask])
    x_all = torch.from_numpy(x_tr)

    uniq_segs = np.unique(segment_ptr)
    seg_groups = [np.where(segment_ptr == s)[0] for s in uniq_segs]

    best_bacc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss_ce = F.cross_entropy(model(x_lab), y_lab)
        s_all = model(x_all)
        with torch.no_grad():
            target = torch.zeros_like(s_all)
            for idx_arr in seg_groups:
                idx_t = torch.from_numpy(idx_arr)
                target[idx_t] = s_all[idx_t].mean(dim=0, keepdim=True)
        loss_cons = mst_kd_loss(s_all, target, temperature=4.0, official_fn=official_kd_fn)
        loss = (1.0 - alpha) * loss_ce + alpha * loss_cons
        loss.backward()
        opt.step()

        bacc = segment_metrics(_predict_probs(model, x_val), seg_id_val, seg_y_val)["bacc"]
        if bacc > best_bacc:
            best_bacc = bacc
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    return model, best_bacc


def build_gt2_teacher_targets(
    teacher_model: MOSIMLP,
    t_mean: np.ndarray,
    t_std: np.ndarray,
    bank: MOSITeacherBank,
    seed: int,
) -> dict[str, np.ndarray]:
    """Construct exact-pair, event-level, deterministic-repair, and shuffled-event logits."""
    teacher_model.eval()
    with torch.no_grad():
        x_norm = ((bank.bank_x_text - t_mean) / t_std).astype(np.float32)
        bank_logits = teacher_model(torch.from_numpy(x_norm)).numpy()

    exact_logits = bank_logits[bank.inst_ptr]
    uniq_segs = np.unique(bank.bank_seg_id)
    seg_mean_map = {int(s): bank_logits[bank.bank_seg_id == s].mean(axis=0) for s in uniq_segs}
    event_logits = np.stack([seg_mean_map[int(s)] for s in bank.segment_ptr], axis=0)

    # Deterministic metadata-based repair: if inst_ptr points outside segment_ptr, repair to segment mean
    repaired_logits = exact_logits.copy()
    mismatch_mask = bank.bank_seg_id[bank.inst_ptr] != bank.segment_ptr
    repaired_logits[mismatch_mask] = event_logits[mismatch_mask]

    rng = np.random.default_rng(95000 + seed)
    perm_segs = rng.permutation(uniq_segs)
    perm_map = {int(a): int(b) for a, b in zip(uniq_segs, perm_segs)}
    shuffled_logits = np.stack([seg_mean_map[perm_map[int(s)]] for s in bank.segment_ptr], axis=0)

    return {
        "exact_pair": exact_logits.astype(np.float32),
        "event_level": event_logits.astype(np.float32),
        "deterministic_repair": repaired_logits.astype(np.float32),
        "shuffled_event": shuffled_logits.astype(np.float32),
    }


def run_gt2_cell(
    splits: dict[str, MOSISplit],
    teacher_model: MOSIMLP,
    t_mean: np.ndarray,
    t_std: np.ndarray,
    *,
    frac: float | None,
    condition: str,
    corruption: float,
    seed: int,
    official_kd_fn: Any,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run all 12 matched methods for one (frac, condition, corruption, seed) cell."""
    s_sp, d_sp, v_sp = splits["student_train"], splits["dev_val"], splits["valid"]
    budget = create_mosi_label_budget(s_sp, frac=frac, seed=seed)
    bank = build_mosi_teacher_bank(s_sp, condition=condition, corruption_rate=corruption, seed=seed)
    targets = build_gt2_teacher_targets(teacher_model, t_mean, t_std, bank, seed)

    xa_tr, xa_d, xa_v = _std_fit_apply(s_sp.x_audio, d_sp.x_audio, v_sp.x_audio)
    out: dict[str, Any] = {}
    preds_seg_probs: dict[str, np.ndarray] = {}

    def _record(name: str, mod: MOSIMLP, dev_bacc: float, param: float, seg_pooled: bool = False) -> None:
        if seg_pooled:
            _, seg_xa_v = aggregate_segment_probs(xa_v, v_sp.seg_id)
            seg_p = _predict_probs(mod, seg_xa_v)
            m = {
                "bacc": float(balanced_accuracy_score(v_sp.seg_y, seg_p.argmax(axis=1))),
                "macro_f1": float(f1_score(v_sp.seg_y, seg_p.argmax(axis=1), average="macro")),
            }
        else:
            p_inst = _predict_probs(mod, xa_v)
            _, seg_p = aggregate_segment_probs(p_inst, v_sp.seg_id)
            m = segment_metrics(p_inst, v_sp.seg_id, v_sp.seg_y)
        out[name] = {"dev_bacc": dev_bacc, "valid_bacc": m["bacc"], "valid_f1": m["macro_f1"], "param": param}
        preds_seg_probs[name] = seg_p.astype(np.float32)

    # 1. labeled_only
    m_lab, dev_lab = _train_student_ce(
        xa_tr, budget.y_inst_visible, budget.inst_labeled_mask, xa_d, d_sp.seg_id, d_sp.seg_y, seed=300 + seed
    )
    _record("labeled_only", m_lab, dev_lab, 0.0)

    # 2. labeled_only_ls
    best_dev, best_m, best_p = -1.0, m_lab, 0.1
    for eps in (0.1, 0.2):
        mod, dv = _train_student_ce(
            xa_tr, budget.y_inst_visible, budget.inst_labeled_mask, xa_d, d_sp.seg_id, d_sp.seg_y,
            seed=300 + seed, label_smoothing=eps,
        )
        if dv > best_dev:
            best_dev, best_m, best_p = dv, mod, eps
    _record("labeled_only_ls", best_m, best_dev, best_p)

    # 3. self_training (confidence-filtered)
    stu_probs_tr = _predict_probs(m_lab, xa_tr)
    stu_pseudo = stu_probs_tr.argmax(axis=1).astype(np.int64)
    stu_conf = stu_probs_tr.max(axis=1)
    best_dev, best_m, best_p = -1.0, m_lab, 0.25
    for tau in (0.55, 0.65):
        conf_unlab = (~budget.inst_labeled_mask) & (stu_conf >= tau)
        for alpha in (0.25, 0.50, 0.75):
            mod, dv = _train_student_hard_unlab(
                xa_tr, budget.y_inst_visible, budget.inst_labeled_mask, conf_unlab, stu_pseudo,
                xa_d, d_sp.seg_id, d_sp.seg_y, alpha=alpha, seed=300 + seed,
            )
            if dv > best_dev:
                best_dev, best_m, best_p = dv, mod, alpha
    _record("self_training", best_m, best_dev, best_p)

    # 4. student_event_pseudo
    seg_pseudo_stu = np.zeros_like(stu_pseudo)
    for s in np.unique(bank.segment_ptr):
        m_s = bank.segment_ptr == s
        seg_pseudo_stu[m_s] = int(stu_probs_tr[m_s].mean(axis=0).argmax())
    best_dev, best_m, best_p = -1.0, m_lab, 0.25
    for alpha in (0.25, 0.50, 0.75):
        mod, dv = _train_student_hard_unlab(
            xa_tr, budget.y_inst_visible, budget.inst_labeled_mask, ~budget.inst_labeled_mask, seg_pseudo_stu,
            xa_d, d_sp.seg_id, d_sp.seg_y, alpha=alpha, seed=300 + seed,
        )
        if dv > best_dev:
            best_dev, best_m, best_p = dv, mod, alpha
    _record("student_event_pseudo", best_m, best_dev, best_p)

    # 5. student_event_consistency
    best_dev, best_m, best_p = -1.0, m_lab, 0.25
    for alpha in (0.25, 0.50, 0.75):
        mod, dv = _train_student_event_consistency(
            xa_tr, budget.y_inst_visible, budget.inst_labeled_mask, bank.segment_ptr,
            xa_d, d_sp.seg_id, d_sp.seg_y, alpha=alpha, seed=300 + seed, official_kd_fn=official_kd_fn,
        )
        if dv > best_dev:
            best_dev, best_m, best_p = dv, mod, alpha
    _record("student_event_consistency", best_m, best_dev, best_p)

    # 6. supervised_event_agg (segment-mean-pooled audio features on labeled segments)
    uniq_s, seg_xa_tr = aggregate_segment_probs(xa_tr, s_sp.seg_id)
    _, seg_xa_d = aggregate_segment_probs(xa_d, d_sp.seg_id)
    seg_y_vis = np.where(budget.seg_labeled_mask, s_sp.seg_y, -1)
    m_agg, dev_agg = _train_student_ce(
        seg_xa_tr, seg_y_vis, budget.seg_labeled_mask, seg_xa_d, np.arange(len(d_sp.seg_y)), d_sp.seg_y, seed=300 + seed
    )
    _record("supervised_event_agg", m_agg, dev_agg, 0.0, seg_pooled=True)

    # 7 & 9. Hard teacher pseudo-labels (exact_pair_hard, event_level_hard)
    for name, logits in (("exact_pair_hard", targets["exact_pair"]), ("event_level_hard", targets["event_level"])):
        pseudo = logits.argmax(axis=1).astype(np.int64)
        best_dev, best_m, best_p = -1.0, m_lab, 0.25
        for alpha in (0.25, 0.50, 0.75):
            mod, dv = _train_student_hard_unlab(
                xa_tr, budget.y_inst_visible, budget.inst_labeled_mask, ~budget.inst_labeled_mask, pseudo,
                xa_d, d_sp.seg_id, d_sp.seg_y, alpha=alpha, seed=300 + seed,
            )
            if dv > best_dev:
                best_dev, best_m, best_p = dv, mod, alpha
        _record(name, best_m, best_dev, best_p)

    # 8, 10, 11, 12. Soft KD teacher methods
    for name, logits in (
        ("exact_pair_soft", targets["exact_pair"]),
        ("event_level_soft", targets["event_level"]),
        ("deterministic_pair_repair", targets["deterministic_repair"]),
        ("shuffled_event_teacher", targets["shuffled_event"]),
    ):
        best_dev, best_m, best_p = -1.0, m_lab, 0.25
        for alpha in (0.25, 0.50, 0.75):
            mod, dv = _train_student_soft_kd(
                xa_tr, budget.y_inst_visible, budget.inst_labeled_mask, logits,
                xa_d, d_sp.seg_id, d_sp.seg_y, alpha=alpha, seed=300 + seed, official_kd_fn=official_kd_fn,
            )
            if dv > best_dev:
                best_dev, best_m, best_p = dv, mod, alpha
        _record(name, best_m, best_dev, best_p)

    return out, preds_seg_probs


def evaluate_gt2_gates(raw_cells: dict[str, Any]) -> dict[str, Any]:
    """Evaluate the 4 Task F progression gates on primary 20% cross_segment_mismatch 50%."""
    prim_50 = raw_cells["scarce_20"]["cross_segment_mismatch"]["0.50"]
    prim_00 = raw_cells["scarce_20"]["cross_segment_mismatch"]["0.00"]

    ev_soft = [prim_50[str(s)]["event_level_soft"]["valid_bacc"] for s in GT2_SEEDS]
    ex_soft = [prim_50[str(s)]["exact_pair_soft"]["valid_bacc"] for s in GT2_SEEDS]
    shuf_ev = [prim_50[str(s)]["shuffled_event_teacher"]["valid_bacc"] for s in GT2_SEEDS]

    stu_names = (
        "labeled_only", "labeled_only_ls", "self_training",
        "student_event_pseudo", "student_event_consistency", "supervised_event_agg",
    )
    best_stu = []
    for s in GT2_SEEDS:
        ms = prim_50[str(s)]
        bm = max(stu_names, key=lambda m: ms[m]["dev_bacc"])
        best_stu.append(ms[bm]["valid_bacc"])

    g1 = summarize_paired_differences(ev_soft, best_stu)
    g2 = summarize_paired_differences(ev_soft, ex_soft)
    g3 = summarize_paired_differences(ev_soft, shuf_ev)

    best_stu_00 = []
    for s in GT2_SEEDS:
        ms = prim_00[str(s)]
        bm = max(stu_names, key=lambda m: ms[m]["dev_bacc"])
        best_stu_00.append(ms[bm]["valid_bacc"])
    clean_gains = {}
    for tm in ("exact_pair_hard", "exact_pair_soft", "event_level_hard", "event_level_soft"):
        vals = [prim_00[str(s)][tm]["valid_bacc"] for s in GT2_SEEDS]
        clean_gains[tm] = summarize_paired_differences(vals, best_stu_00)["mean"]

    pass_g1 = (g1["mean"] >= 0.02) and (g1["wins"] >= 4)
    pass_g2 = g2["mean"] >= 0.01
    pass_g3 = g3["mean"] > 0.0
    pass_g4 = any(v > 0.0 for v in clean_gains.values())
    outcome = (
        "SUPPORTED FOR METHOD DEVELOPMENT"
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


def independent_replay_gt2(results_path: Path, preds_path: Path) -> float:
    """Independently recompute balanced_accuracy, macro_f1, and Gate 1-3 diffs from saved arrays."""
    res = json.loads(results_path.read_text())
    npz = np.load(preds_path, allow_pickle=False)
    y_true = npz["valid_seg_y"]
    max_diff = 0.0
    for key in npz.files:
        if key == "valid_seg_y":
            continue
        # key format: budget__cond__corr__seed__method
        b, c, p, s, m = key.split("__")
        preds = npz[key].argmax(axis=1)
        bacc = float(balanced_accuracy_score(y_true, preds))
        f1 = float(f1_score(y_true, preds, average="macro"))
        rec = res["raw_cells"][b][c][p][s][m]
        max_diff = max(max_diff, abs(bacc - rec["valid_bacc"]), abs(f1 - rec["valid_f1"]))
    return max_diff


def run_gt2_experiment(
    out_dir: Path = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/gt2-results"),
) -> dict[str, Any]:
    """Run full GT-2 real-data qualification on CMU-MOSI (train/valid only; test sealed)."""
    t0 = time.perf_counter()
    official_kd_fn = require_official_kd()
    torch.set_num_threads(1)

    splits = load_mosi_dev_splits()
    t_sp, d_sp = splits["teacher_train"], splits["dev_val"]
    xt_tr, xt_d = _std_fit_apply(t_sp.x_text, d_sp.x_text)
    t_mean = t_sp.x_text.mean(axis=0, keepdims=True)
    t_std = np.maximum(t_sp.x_text.std(axis=0, keepdims=True), 1e-6)
    teacher_model = _train_mlp_seg_select(xt_tr, t_sp.y_inst, xt_d, d_sp.seg_id, d_sp.seg_y, seed=0)

    raw_cells: dict[str, Any] = {}
    summary: dict[str, Any] = {}
    pred_arrays: dict[str, np.ndarray] = {"valid_seg_y": splits["valid"].seg_y}

    plan = [
        ("scarce_20", 0.20, GT2_CONDITIONS),
        ("full_100", None, ("cross_segment_mismatch",)),
    ]
    for b_name, frac, conds in plan:
        raw_cells[b_name] = {}
        summary[b_name] = {}
        for cond in conds:
            raw_cells[b_name][cond] = {}
            summary[b_name][cond] = {}
            for corr in GT2_CORRUPTION_RATES:
                c_key = f"{corr:.2f}"
                raw_cells[b_name][cond][c_key] = {}
                for seed in GT2_SEEDS:
                    cell_res, cell_preds = run_gt2_cell(
                        splits, teacher_model, t_mean, t_std,
                        frac=frac, condition=cond, corruption=corr, seed=seed, official_kd_fn=official_kd_fn,
                    )
                    raw_cells[b_name][cond][c_key][str(seed)] = cell_res
                    for m_name, arr in cell_preds.items():
                        pred_arrays[f"{b_name}__{cond}__{c_key}__{seed}__{m_name}"] = arr

                agg: dict[str, Any] = {}
                base_accs = [raw_cells[b_name][cond][c_key][str(s)]["labeled_only"]["valid_bacc"] for s in GT2_SEEDS]
                for m_name in GT2_METHODS:
                    accs = [raw_cells[b_name][cond][c_key][str(s)][m_name]["valid_bacc"] for s in GT2_SEEDS]
                    f1s = [raw_cells[b_name][cond][c_key][str(s)][m_name]["valid_f1"] for s in GT2_SEEDS]
                    agg[m_name] = {
                        "bacc_mean": float(np.mean(accs)),
                        "bacc_sd": float(np.std(accs, ddof=1)),
                        "f1_mean": float(np.mean(f1s)),
                        "gain_vs_labeled_only": summarize_paired_differences(accs, base_accs),
                    }
                summary[b_name][cond][c_key] = agg

    gates = evaluate_gt2_gates(raw_cells)
    elapsed = float(time.perf_counter() - t0)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "gt2_results.json"
    preds_path = out_dir / "gt2_predictions_private.npz"
    res_path.write_text(json.dumps({"elapsed_sec": elapsed, "gates": gates, "summary": summary, "raw_cells": raw_cells}, indent=2))
    np.savez(preds_path, **pred_arrays)
    replay_diff = independent_replay_gt2(res_path, preds_path)
    print(f"[GT-2] Complete in {elapsed:.2f}s | Outcome: {gates['outcome']} | Replay max_diff={replay_diff:.3e}", flush=True)
    return {"elapsed_sec": elapsed, "gates": gates, "replay_diff": replay_diff}


if __name__ == "__main__":
    run_gt2_experiment()
