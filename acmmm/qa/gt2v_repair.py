"""GT-2-V: Controlled implementation repairs & extended gate replay (preserves GT-2 untouched)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, f1_score

from acmmm.qa.gt0_benchmark import mst_kd_loss
from acmmm.qa.gt1_reference import summarize_paired_differences
from acmmm.qa.gt2_mosi_data import MOSIMLP, aggregate_segment_probs, segment_metrics


FROZEN_WEIGHT_DECAY = 1e-4
FROZEN_LR = 1e-3
FROZEN_EPOCHS = 60


def _predict_probs(model: MOSIMLP, x: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return F.softmax(model(torch.from_numpy(x)), dim=1).numpy()


def train_student_ce_repaired(
    x_tr: np.ndarray,
    y_vis: np.ndarray,
    lab_mask: np.ndarray,
    x_val: np.ndarray,
    seg_id_val: np.ndarray,
    seg_y_val: np.ndarray,
    *,
    seed: int,
    label_smoothing: float = 0.0,
    epochs: int = FROZEN_EPOCHS,
    lr: float = FROZEN_LR,
    weight_decay: float = FROZEN_WEIGHT_DECAY,
) -> tuple[MOSIMLP, float]:
    """Train matched student with frozen weight_decay=1e-4 and strict label isolation."""
    if not np.all(y_vis[lab_mask] >= 0):
        raise ValueError("Labeled mask contains masked (-1) labels")
    if np.any(y_vis[~lab_mask] >= 0):
        raise ValueError("Unlabeled mask leaks visible labels")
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


def train_student_hard_repaired(
    x_tr: np.ndarray,
    y_vis: np.ndarray,
    lab_mask: np.ndarray,
    aux_mask: np.ndarray,
    pseudo_all: np.ndarray,
    x_val: np.ndarray,
    seg_id_val: np.ndarray,
    seg_y_val: np.ndarray,
    *,
    alpha: float,
    seed: int,
    epochs: int = FROZEN_EPOCHS,
    lr: float = FROZEN_LR,
    weight_decay: float = FROZEN_WEIGHT_DECAY,
) -> tuple[MOSIMLP, float, bool]:
    """Hard auxiliary supervision on aux_mask; disables auxiliary loss if aux_mask is empty."""
    if not np.all(y_vis[lab_mask] >= 0) or np.any(y_vis[~lab_mask] >= 0):
        raise ValueError("Label isolation violation")
    has_aux = bool(np.any(aux_mask))
    if not has_aux:
        mod, bacc = train_student_ce_repaired(
            x_tr, y_vis, lab_mask, x_val, seg_id_val, seg_y_val,
            seed=seed, epochs=epochs, lr=lr, weight_decay=weight_decay,
        )
        return mod, bacc, True

    torch.manual_seed(seed)
    model = MOSIMLP(in_dim=x_tr.shape[1], hidden_dim=64, n_classes=2)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    x_lab = torch.from_numpy(x_tr[lab_mask])
    y_lab = torch.from_numpy(y_vis[lab_mask])
    x_aux = torch.from_numpy(x_tr[aux_mask])
    y_aux = torch.from_numpy(pseudo_all[aux_mask])

    best_bacc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = (1.0 - alpha) * F.cross_entropy(model(x_lab), y_lab) + alpha * F.cross_entropy(model(x_aux), y_aux)
        loss.backward()
        opt.step()

        bacc = segment_metrics(_predict_probs(model, x_val), seg_id_val, seg_y_val)["bacc"]
        if bacc > best_bacc:
            best_bacc = bacc
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    return model, best_bacc, False


def train_student_soft_kd_repaired(
    x_tr: np.ndarray,
    y_vis: np.ndarray,
    lab_mask: np.ndarray,
    aux_mask: np.ndarray,
    teacher_logits_all: np.ndarray,
    x_val: np.ndarray,
    seg_id_val: np.ndarray,
    seg_y_val: np.ndarray,
    *,
    alpha: float,
    seed: int,
    official_kd_fn: Any,
    epochs: int = FROZEN_EPOCHS,
    lr: float = FROZEN_LR,
    weight_decay: float = FROZEN_WEIGHT_DECAY,
) -> tuple[MOSIMLP, float]:
    """Soft KD on matched aux_mask (unlabeled pool when label-scarce) with wd=1e-4."""
    if not np.all(y_vis[lab_mask] >= 0) or np.any(y_vis[~lab_mask] >= 0):
        raise ValueError("Label isolation violation")
    if not np.any(aux_mask):
        return train_student_ce_repaired(
            x_tr, y_vis, lab_mask, x_val, seg_id_val, seg_y_val,
            seed=seed, epochs=epochs, lr=lr, weight_decay=weight_decay,
        )

    torch.manual_seed(seed)
    model = MOSIMLP(in_dim=x_tr.shape[1], hidden_dim=64, n_classes=2)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    x_lab = torch.from_numpy(x_tr[lab_mask])
    y_lab = torch.from_numpy(y_vis[lab_mask])
    x_aux = torch.from_numpy(x_tr[aux_mask])
    t_aux = torch.from_numpy(teacher_logits_all[aux_mask])

    best_bacc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss_ce = F.cross_entropy(model(x_lab), y_lab)
        loss_kd = mst_kd_loss(model(x_aux), t_aux, temperature=4.0, official_fn=official_kd_fn)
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


def independent_replay_gt2_full(results_path: Path, preds_path: Path) -> float:
    """Extended independent replay of all metrics AND all 4 GT-2 gates from saved arrays."""
    res = json.loads(results_path.read_text())
    npz = np.load(preds_path, allow_pickle=False)
    y_true = npz["valid_seg_y"]
    max_diff = 0.0

    recomputed: dict[str, Any] = {}
    for key in npz.files:
        if key == "valid_seg_y":
            continue
        b, c, p, s, m = key.split("__")
        preds = npz[key].argmax(axis=1)
        bacc = float(balanced_accuracy_score(y_true, preds))
        f1 = float(f1_score(y_true, preds, average="macro"))
        rec = res["raw_cells"][b][c][p][s][m]
        max_diff = max(max_diff, abs(bacc - rec["valid_bacc"]), abs(f1 - rec["valid_f1"]))
        recomputed.setdefault(b, {}).setdefault(c, {}).setdefault(p, {}).setdefault(s, {})[m] = bacc

    # Replay all 4 primary gates if primary condition present
    if "scarce_20" in recomputed and "cross_segment_mismatch" in recomputed["scarce_20"]:
        prim_50 = recomputed["scarce_20"]["cross_segment_mismatch"]["0.50"]
        prim_00 = recomputed["scarce_20"]["cross_segment_mismatch"]["0.00"]
        seeds = sorted(prim_50.keys(), key=int)
        stu_names = (
            "labeled_only", "labeled_only_ls", "self_training",
            "student_event_pseudo", "student_event_consistency", "supervised_event_agg",
        )
        ev_soft = [prim_50[s]["event_level_soft"] for s in seeds]
        ex_soft = [prim_50[s]["exact_pair_soft"] for s in seeds]
        shuf_ev = [prim_50[s]["shuffled_event_teacher"] for s in seeds]
        best_stu = [
            prim_50[s][max(stu_names, key=lambda m: res["raw_cells"]["scarce_20"]["cross_segment_mismatch"]["0.50"][s][m]["dev_bacc"])]
            for s in seeds
        ]
        g1 = summarize_paired_differences(ev_soft, best_stu)
        g2 = summarize_paired_differences(ev_soft, ex_soft)
        g3 = summarize_paired_differences(ev_soft, shuf_ev)
        max_diff = max(
            max_diff,
            abs(g1["mean"] - res["gates"]["gate1_diff"]["mean"]),
            abs(g2["mean"] - res["gates"]["gate2_diff"]["mean"]),
            abs(g3["mean"] - res["gates"]["gate3_diff"]["mean"]),
        )
        assert g1["wins"] == res["gates"]["gate1_diff"]["wins"]
        assert g2["wins"] == res["gates"]["gate2_diff"]["wins"]
        assert g3["wins"] == res["gates"]["gate3_diff"]["wins"]

        best_stu_00 = [
            prim_00[s][max(stu_names, key=lambda m: res["raw_cells"]["scarce_20"]["cross_segment_mismatch"]["0.00"][s][m]["dev_bacc"])]
            for s in seeds
        ]
        for tm in ("exact_pair_hard", "exact_pair_soft", "event_level_hard", "event_level_soft"):
            vals = [prim_00[s][tm] for s in seeds]
            cg = summarize_paired_differences(vals, best_stu_00)["mean"]
            max_diff = max(max_diff, abs(cg - res["gates"]["clean_gains"][tm]))
    return max_diff
