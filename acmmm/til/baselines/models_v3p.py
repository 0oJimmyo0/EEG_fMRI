"""TIL-1P versioned readout implementation (approved families only; no MRO models).

This module is new and preserves the historical TIL-1H modules unchanged. It addresses two
identified implementation issues for TIL-1P:

1. The frozen additive-plus-residual interaction predictor extends the strongest
   source_select-selected additive predictor (add_indep, add_joint, or add_cap), rather than
   automatically extending add_cap.
2. Only approved families are instantiated/trained; unapproved MRO models are never trained.

All normalization statistics are computed from source_train only. Comparator and interaction
model selection uses source_select only; assessment roles are prediction-only.
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


UNI_POOL = ("unimodal_a", "unimodal_b")
ADD_POOL = ("add_indep", "add_joint", "add_cap")
INTERACTION_MODELS = ("int_erm", "lowrank_bilinear", "frozen_selected_add_plus_res")
APPROVED_MODELS = (
    "unimodal_a",
    "unimodal_b",
    "add_indep",
    "add_joint",
    "add_cap",
    "int_erm",
    "lowrank_bilinear",
    "frozen_selected_add_plus_res",
)
SCHEMA_VERSION = "til1p_models_v3p_v1"


class UnimodalMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, n_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class JointAdditiveFusion(nn.Module):
    """Exact additive model: g_A(A) + g_B(B) + bias."""

    def __init__(self, d_a: int, d_b: int, hidden_dim: int, n_classes: int) -> None:
        super().__init__()
        self.g_a = nn.Sequential(
            nn.Linear(d_a, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_classes, bias=False),
        )
        self.g_b = nn.Sequential(
            nn.Linear(d_b, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_classes, bias=False),
        )
        self.bias = nn.Parameter(torch.zeros(n_classes))

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.g_a(a) + self.g_b(b) + self.bias


class IndependentAdditiveFusion(nn.Module):
    """Derived additive comparator add_indep = trained unimodal_a + trained unimodal_b."""

    def __init__(self, model_a: UnimodalMLP, model_b: UnimodalMLP) -> None:
        super().__init__()
        self.a = model_a
        self.b = model_b

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.a(a) + self.b(b)


class InteractionMLP(nn.Module):
    """Joint interaction-capable MLP on [A; B]."""

    def __init__(self, d_a: int, d_b: int, hidden_dim: int, n_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_a + d_b, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([a, b], dim=1))


class LowRankBilinearMLP(nn.Module):
    """End-to-end additive-plus-low-rank-bilinear interaction predictor."""

    def __init__(
        self,
        d_a: int,
        d_b: int,
        n_classes: int,
        hidden_dim: int = 64,
        rank: int = 27,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.rank = int(rank)
        self.proj_a = nn.Linear(d_a, hidden_dim)
        self.proj_b = nn.Linear(d_b, hidden_dim)
        self.add_a = nn.Linear(hidden_dim, n_classes)
        self.add_b = nn.Linear(hidden_dim, n_classes)
        self.u_a = nn.Linear(hidden_dim, rank, bias=False)
        self.u_b = nn.Linear(hidden_dim, rank, bias=False)
        self.head = nn.Linear(rank, n_classes)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        f_a = F.relu(self.proj_a(a))
        f_b = F.relu(self.proj_b(b))
        return (
            self.add_a(f_a)
            + self.add_b(f_b)
            + self.head(self.u_a(f_a) * self.u_b(f_b))
        )


class FrozenSelectedAdditivePlusResidual(nn.Module):
    """Frozen source-selected additive predictor plus low-rank bilinear interaction residual."""

    def __init__(
        self,
        frozen_base: nn.Module,
        d_a: int,
        d_b: int,
        n_classes: int,
        rank: int = 16,
    ) -> None:
        super().__init__()
        self.frozen_base = copy.deepcopy(frozen_base)
        for p in self.frozen_base.parameters():
            p.requires_grad_(False)
        self.frozen_base.eval()
        self.u_a = nn.Sequential(nn.Linear(d_a, rank), nn.LayerNorm(rank))
        self.u_b = nn.Sequential(nn.Linear(d_b, rank), nn.LayerNorm(rank))
        self.head = nn.Linear(rank, n_classes)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            base = self.frozen_base(a, b)
        inter = self.head(self.u_a(a) * self.u_b(b))
        return base + inter


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def count_all_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def lowrank_bilinear_param_count(d_a: int, d_b: int, n_classes: int, hidden_dim: int, rank: int) -> int:
    # Formula matches LowRankBilinearMLP exactly (all Linear layers have bias except u_a/u_b).
    proj = (d_a * hidden_dim + hidden_dim) + (d_b * hidden_dim + hidden_dim)
    add_heads = 2 * (hidden_dim * n_classes + n_classes)
    bilinear = 2 * (hidden_dim * rank) + (rank * n_classes + n_classes)
    return int(proj + add_heads + bilinear)


def match_additive_hidden_dim(d_a: int, d_b: int, n_classes: int, target_params: int) -> int:
    best_h, best_diff = 4, 10**18
    for h in range(4, 513):
        n_p = count_params(JointAdditiveFusion(d_a, d_b, h, n_classes))
        diff = abs(n_p - target_params)
        if diff < best_diff:
            best_diff = diff
            best_h = h
    return int(best_h)


def match_lowrank_bilinear_config(
    d_a: int,
    d_b: int,
    n_classes: int,
    target_params: int,
    hidden_dim: int,
    capacity_tol: float = 0.05,
) -> dict[str, Any]:
    """Choose deterministic (hidden_dim, rank) minimizing parameter count difference."""
    best: tuple[float, int, int, int, int] | None = None
    for h in range(4, max(hidden_dim, 4) + 1):
        max_rank = max(1, min(h, 128))
        for r in range(1, max_rank + 1):
            p = lowrank_bilinear_param_count(d_a, d_b, n_classes, h, r)
            diff = abs(p - target_params)
            rel = diff / max(target_params, 1)
            # Prefer relative closeness, then absolute difference, then larger h/rank.
            key = (rel, diff, -h, -r, 0)
            if best is None or key < best:
                best = key
                best_cfg = (h, r, p, rel, diff)
    assert best is not None and best_cfg is not None
    h, r, p, rel, diff = best_cfg
    if rel > capacity_tol:
        raise ValueError(
            f"Low-rank bilinear capacity matching failed: params={p} target={target_params} rel={rel:.4f} > {capacity_tol}"
        )
    return {
        "hidden_dim": int(h),
        "rank": int(r),
        "param_count": int(p),
        "target_param_count": int(target_params),
        "relative_param_difference": float(rel),
        "abs_param_difference": int(diff),
    }


def _unclipped_nll(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int64)
    if not np.all(np.isfinite(x)):
        raise ValueError("Non-finite logits in _unclipped_nll")
    m = np.max(x, axis=1, keepdims=True)
    shifted = x - m
    log_z = m[:, 0] + np.log(np.sum(np.exp(shifted), axis=1))
    return log_z - x[np.arange(len(y)), y]


def group_macro_unclipped_nll(logits: np.ndarray, targets: np.ndarray, groups: np.ndarray) -> float:
    obs = _unclipped_nll(logits, targets)
    uniq = np.unique(groups)
    if len(uniq) == 0:
        raise ValueError("Empty group set")
    return float(np.mean([float(np.mean(obs[groups == g])) for g in uniq]))


def train_model_v3(
    model: nn.Module,
    forward_fn: Any,
    y_tr: np.ndarray,
    y_sel: np.ndarray,
    *,
    seed: int,
    epochs: int = 80,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    record_history: bool = True,
) -> tuple[nn.Module, dict[str, Any]]:
    """Train with Adam/full-batch CE and select checkpoint by source_select micro NLL."""
    torch.manual_seed(seed)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("Model has no trainable parameters")
    opt = torch.optim.Adam(trainable, lr=lr, weight_decay=weight_decay)
    yt = torch.from_numpy(np.asarray(y_tr, dtype=np.int64))
    ysel = np.asarray(y_sel, dtype=np.int64)
    best_nll = float("inf")
    best_epoch = -1
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history: list[dict[str, float | int]] = []
    for epoch in range(epochs):
        model.train()
        # Any frozen base submodule must remain in eval mode; current approved bases have no BN/dropout.
        for name, child in model.named_children():
            if name == "frozen_base":
                child.eval()
        opt.zero_grad()
        logits = forward_fn(model, "train")
        loss = F.cross_entropy(logits, yt)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            sel_logits = forward_fn(model, "val").detach().cpu().numpy()
        sel_nll = float(np.mean(_unclipped_nll(sel_logits, ysel)))
        if record_history:
            history.append({
                "epoch": int(epoch),
                "train_loss_before_step": float(loss.item()),
                "selection_nll_micro_after_step": float(sel_nll),
            })
        if sel_nll < best_nll:
            best_nll = sel_nll
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        best_train_logits = forward_fn(model, "train").detach().cpu().numpy()
        best_sel_logits = forward_fn(model, "val").detach().cpu().numpy()
    summary = {
        "best_epoch": int(best_epoch),
        "n_epochs": int(epochs),
        "best_selection_nll_micro": float(np.mean(_unclipped_nll(best_sel_logits, ysel))),
        "best_train_nll_micro": float(np.mean(_unclipped_nll(best_train_logits, np.asarray(y_tr, dtype=np.int64)))),
        "history": history if record_history else None,
    }
    return model, summary


def _predict(model_fn: Any, tensors: dict[str, torch.Tensor]) -> np.ndarray:
    with torch.no_grad():
        return model_fn(tensors["a"], tensors["b"]).detach().cpu().numpy().astype(np.float32)


def fit_and_predict_arrays_v3p(
    *,
    a_tr: np.ndarray,
    b_tr: np.ndarray,
    y_tr: np.ndarray,
    a_sel: np.ndarray,
    b_sel: np.ndarray,
    y_sel: np.ndarray,
    g_sel: np.ndarray,
    eval_sets: dict[str, tuple[np.ndarray, np.ndarray]],
    n_classes: int,
    hidden_dim: int = 64,
    seed: int = 0,
    epochs: int = 80,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    capacity_tol: float = 0.05,
    residual_rank: int = 16,
    record_history: bool = True,
    return_model_states: bool = True,
) -> dict[str, Any]:
    """Fit approved families on source_train, select on source_select, predict eval_sets only."""
    cfg = {
        "schema_version": SCHEMA_VERSION,
        "hidden_dim": int(hidden_dim),
        "seed": int(seed),
        "epochs": int(epochs),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "capacity_tol": float(capacity_tol),
        "residual_rank": int(residual_rank),
    }
    cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()

    # Source-train-only standardization.
    ma = a_tr.mean(0, keepdims=True)
    sa = np.maximum(a_tr.std(0, keepdims=True), 1e-6)
    mb = b_tr.mean(0, keepdims=True)
    sb = np.maximum(b_tr.std(0, keepdims=True), 1e-6)

    def norm_a(x: np.ndarray) -> np.ndarray:
        return ((x - ma) / sa).astype(np.float32)

    def norm_b(x: np.ndarray) -> np.ndarray:
        return ((x - mb) / sb).astype(np.float32)

    a_tr_t, b_tr_t = torch.from_numpy(norm_a(a_tr)), torch.from_numpy(norm_b(b_tr))
    a_sel_t, b_sel_t = torch.from_numpy(norm_a(a_sel)), torch.from_numpy(norm_b(b_sel))
    tensors: dict[str, dict[str, torch.Tensor]] = {
        "source_train": {"a": a_tr_t, "b": b_tr_t},
        "source_select": {"a": a_sel_t, "b": b_sel_t},
    }
    for name, (a_e, b_e) in eval_sets.items():
        if name in tensors:
            raise ValueError(f"Duplicate eval set name {name}")
        tensors[name] = {"a": torch.from_numpy(norm_a(a_e)), "b": torch.from_numpy(norm_b(b_e))}
    d_a, d_b = int(a_tr.shape[1]), int(b_tr.shape[1])
    y_tr_arr = np.asarray(y_tr, dtype=np.int64)
    y_sel_arr = np.asarray(y_sel, dtype=np.int64)
    g_sel_arr = np.asarray(g_sel)

    histories: dict[str, dict[str, Any]] = {}
    torch.manual_seed(seed)
    m_a = UnimodalMLP(d_a, hidden_dim, n_classes)
    m_a, sum_a = train_model_v3(
        m_a, lambda m, sp: m(a_tr_t if sp == "train" else a_sel_t),
        y_tr_arr, y_sel_arr, seed=seed, epochs=epochs, lr=lr, weight_decay=weight_decay,
        record_history=record_history,
    )
    histories["unimodal_a"] = sum_a

    torch.manual_seed(seed)
    m_b = UnimodalMLP(d_b, hidden_dim, n_classes)
    m_b, sum_b = train_model_v3(
        m_b, lambda m, sp: m(b_tr_t if sp == "train" else b_sel_t),
        y_tr_arr, y_sel_arr, seed=seed, epochs=epochs, lr=lr, weight_decay=weight_decay,
        record_history=record_history,
    )
    histories["unimodal_b"] = sum_b

    m_add_indep = IndependentAdditiveFusion(m_a, m_b)

    torch.manual_seed(seed)
    m_int = InteractionMLP(d_a, d_b, hidden_dim, n_classes)
    m_int, sum_int = train_model_v3(
        m_int,
        lambda m, sp: m(a_tr_t, b_tr_t) if sp == "train" else m(a_sel_t, b_sel_t),
        y_tr_arr, y_sel_arr, seed=seed, epochs=epochs, lr=lr, weight_decay=weight_decay,
        record_history=record_history,
    )
    histories["int_erm"] = sum_int

    torch.manual_seed(seed)
    m_add_j = JointAdditiveFusion(d_a, d_b, hidden_dim, n_classes)
    m_add_j, sum_add_j = train_model_v3(
        m_add_j,
        lambda m, sp: m(a_tr_t, b_tr_t) if sp == "train" else m(a_sel_t, b_sel_t),
        y_tr_arr, y_sel_arr, seed=seed, epochs=epochs, lr=lr, weight_decay=weight_decay,
        record_history=record_history,
    )
    histories["add_joint"] = sum_add_j

    int_params = count_params(m_int)
    cap_h = match_additive_hidden_dim(d_a, d_b, n_classes, int_params)
    m_add_c = JointAdditiveFusion(d_a, d_b, cap_h, n_classes)
    cap_params = count_params(m_add_c)
    cap_rel = abs(cap_params - int_params) / max(int_params, 1)
    if cap_rel > capacity_tol:
        raise ValueError(f"Capacity matching failed: add_cap={cap_params} vs int_erm={int_params} ({cap_rel:.4f})")
    torch.manual_seed(seed)
    m_add_c, sum_add_c = train_model_v3(
        m_add_c,
        lambda m, sp: m(a_tr_t, b_tr_t) if sp == "train" else m(a_sel_t, b_sel_t),
        y_tr_arr, y_sel_arr, seed=seed, epochs=epochs, lr=lr, weight_decay=weight_decay,
        record_history=record_history,
    )
    histories["add_cap"] = sum_add_c

    lr_cfg = match_lowrank_bilinear_config(
        d_a, d_b, n_classes, int_params, hidden_dim, capacity_tol
    )
    torch.manual_seed(seed)
    m_lowrank = LowRankBilinearMLP(
        d_a, d_b, n_classes, hidden_dim=lr_cfg["hidden_dim"], rank=lr_cfg["rank"]
    )
    m_lowrank, sum_lowrank = train_model_v3(
        m_lowrank,
        lambda m, sp: m(a_tr_t, b_tr_t) if sp == "train" else m(a_sel_t, b_sel_t),
        y_tr_arr, y_sel_arr, seed=seed, epochs=epochs, lr=lr, weight_decay=weight_decay,
        record_history=record_history,
    )
    histories["lowrank_bilinear"] = sum_lowrank

    # Source_select-only comparator selection using stable unclipped group-macro NLL.
    base_fns = {
        "unimodal_a": lambda a, b: m_a(a),
        "unimodal_b": lambda a, b: m_b(b),
        "add_indep": lambda a, b: m_add_indep(a, b),
        "add_joint": lambda a, b: m_add_j(a, b),
        "add_cap": lambda a, b: m_add_c(a, b),
        "int_erm": lambda a, b: m_int(a, b),
        "lowrank_bilinear": lambda a, b: m_lowrank(a, b),
    }
    sel_preds_base = {
        name: _predict(fn, tensors["source_select"]) for name, fn in base_fns.items()
    }
    sel_nll = {
        name: group_macro_unclipped_nll(sel_preds_base[name], y_sel_arr, g_sel_arr)
        for name in base_fns
    }
    selected_uni = min(UNI_POOL, key=lambda m: sel_nll[m])
    selected_add = min(ADD_POOL, key=lambda m: sel_nll[m])
    selected_base_modules = {
        "add_indep": m_add_indep,
        "add_joint": m_add_j,
        "add_cap": m_add_c,
    }
    selected_base = selected_base_modules[selected_add]
    selected_base_sha = _module_state_sha256(selected_base)

    torch.manual_seed(seed)
    m_res = FrozenSelectedAdditivePlusResidual(
        selected_base, d_a, d_b, n_classes, rank=residual_rank
    )
    # Capture frozen base state before/after optimization to enforce invariance.
    frozen_state_before = {k: v.detach().cpu().clone() for k, v in m_res.frozen_base.state_dict().items()}
    m_res, sum_res = train_model_v3(
        m_res,
        lambda m, sp: m(a_tr_t, b_tr_t) if sp == "train" else m(a_sel_t, b_sel_t),
        y_tr_arr, y_sel_arr, seed=seed, epochs=epochs, lr=lr, weight_decay=weight_decay,
        record_history=record_history,
    )
    histories["frozen_selected_add_plus_res"] = sum_res
    frozen_state_after = m_res.frozen_base.state_dict()
    frozen_unchanged = all(torch.equal(frozen_state_before[k], frozen_state_after[k].detach().cpu()) for k in frozen_state_before)
    if not frozen_unchanged:
        raise RuntimeError("Frozen selected additive base changed during residual training")
    if _module_state_sha256(m_res.frozen_base) != selected_base_sha:
        raise RuntimeError("Frozen residual base does not equal source-selected additive base")

    final_fns = dict(base_fns)
    final_fns["frozen_selected_add_plus_res"] = lambda a, b: m_res(a, b)
    preds: dict[str, dict[str, np.ndarray]] = {name: {} for name in APPROVED_MODELS}
    for role_name, role_tensors in tensors.items():
        for name in APPROVED_MODELS:
            preds[name][role_name] = _predict(final_fns[name], role_tensors)

    modules = {
        "unimodal_a": m_a,
        "unimodal_b": m_b,
        "add_indep": m_add_indep,
        "add_joint": m_add_j,
        "add_cap": m_add_c,
        "int_erm": m_int,
        "lowrank_bilinear": m_lowrank,
        "frozen_selected_add_plus_res": m_res,
    }
    param_counts = {name: count_params(mod) for name, mod in modules.items()}
    total_param_counts = {name: count_all_params(mod) for name, mod in modules.items()}
    capacity = {
        "int_erm": {"param_count": int(int_params)},
        "add_cap": {
            "hidden_dim": int(cap_h),
            "param_count": int(cap_params),
            "target_param_count": int(int_params),
            "relative_param_difference": float(cap_rel),
            "abs_param_difference": int(abs(cap_params - int_params)),
        },
        "lowrank_bilinear": {"base_hidden_dim": int(hidden_dim), **lr_cfg},
        "frozen_selected_add_plus_res": {
            "base_model": selected_add,
            "trainable_residual_param_count": int(count_params(m_res)),
            "total_param_count": int(count_all_params(m_res)),
            "residual_rank": int(residual_rank),
            "base_params_frozen": True,
            "frozen_base_state_sha256": selected_base_sha,
        },
    }
    out: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "config": cfg,
        "config_hash": cfg_hash,
        "param_counts": param_counts,
        "total_param_counts": total_param_counts,
        "capacity": capacity,
        "selected_uni": selected_uni,
        "selected_add": selected_add,
        "frozen_base_name": selected_add,
        "source_select_nll_by_model": {k: float(v) for k, v in sel_nll.items()},
        "preds": preds,
        "training_summaries": histories,
        "normalization_stats": {
            "mean_a": ma.astype(np.float64).copy(),
            "std_a": sa.astype(np.float64).copy(),
            "mean_b": mb.astype(np.float64).copy(),
            "std_b": sb.astype(np.float64).copy(),
        },
    }
    if return_model_states:
        out["model_states"] = {
            name: {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
            for name, mod in modules.items()
        }
        out["state_sha256"] = {
            name: _module_state_sha256(mod) for name, mod in modules.items()
        }
    return out


def fit_and_predict_til_v3p(
    bundle: Any,
    *,
    extra_eval_sets: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Bundle wrapper that extracts only source_train/source_select labels and features for fitting.

    Assessment role features may be supplied for prediction only; assessment labels are never passed
    to model fitting, normalization, or source_select comparator selection.
    """
    tr = bundle.role_indices("source_train")
    sel = bundle.role_indices("source_select")
    sa = bundle.role_indices("source_assess")
    ta = bundle.role_indices("target_assess")
    eval_sets: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "source_assess": (bundle.modality_a[sa], bundle.modality_b[sa]),
        "target_assess": (bundle.modality_a[ta], bundle.modality_b[ta]),
    }
    if extra_eval_sets:
        for name, val in extra_eval_sets.items():
            if name in eval_sets:
                raise ValueError(f"Duplicate eval set name {name}")
            eval_sets[name] = val
    return fit_and_predict_arrays_v3p(
        a_tr=bundle.modality_a[tr],
        b_tr=bundle.modality_b[tr],
        y_tr=bundle.target[tr],
        a_sel=bundle.modality_a[sel],
        b_sel=bundle.modality_b[sel],
        y_sel=bundle.target[sel],
        g_sel=bundle.group_id[sel],
        eval_sets=eval_sets,
        n_classes=bundle.n_classes,
        **kwargs,
    )


def _module_state_sha256(model: nn.Module) -> str:
    h = hashlib.sha256()
    for k in sorted(model.state_dict()):
        arr = model.state_dict()[k].detach().cpu().numpy()
        h.update(k.encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()
