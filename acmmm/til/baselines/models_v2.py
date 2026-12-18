"""TIL-1A: Hardened baseline suite with 4-role isolation, <=5% capacity tolerance, EMAP & residual."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from acmmm.til.baselines.models import (
    EMAP_REPO_PATH,
    MRO_REPO_PATH,
    InteractionMLP,
    JointAdditiveFusion,
    MROAdaptedClassifier,
    UnimodalMLP,
    _train_model,
    count_params,
    emap_project_model,
    match_additive_hidden_dim,
)
from acmmm.til.protocols.schema_v2 import TILDatasetBundleV2


class FrozenAdditivePlusResidual(nn.Module):
    """Frozen add_cap + explicit low-rank bilinear interaction residual."""

    def __init__(self, frozen_add: JointAdditiveFusion, d_a: int, d_b: int, n_classes: int, rank: int = 16) -> None:
        super().__init__()
        self.frozen_add = frozen_add
        for p in self.frozen_add.parameters():
            p.requires_grad_(False)
        self.u_a = nn.Sequential(nn.Linear(d_a, rank), nn.LayerNorm(rank))
        self.u_b = nn.Sequential(nn.Linear(d_b, rank), nn.LayerNorm(rank))
        self.head = nn.Linear(rank, n_classes)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            base = self.frozen_add(a, b)
        inter = self.head(self.u_a(a) * self.u_b(b))
        return base + inter


def select_group_stratified_subset(group_id: np.ndarray, max_n: int = 300, seed: int = 0) -> np.ndarray:
    """Deterministically select <= max_n indices stratified by group_id."""
    n = len(group_id)
    if n <= max_n:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    uniq_g = np.unique(group_id)
    per_g = max(1, max_n // len(uniq_g))
    chosen = []
    for g in uniq_g:
        idxs = np.where(group_id == g)[0]
        k = min(len(idxs), per_g)
        chosen.extend(rng.choice(idxs, size=k, replace=False).tolist())
    if len(chosen) < max_n:
        rem = np.setdiff1d(np.arange(n), np.asarray(chosen, dtype=np.int64))
        extra = rng.choice(rem, size=min(len(rem), max_n - len(chosen)), replace=False)
        chosen.extend(extra.tolist())
    return np.sort(np.asarray(chosen[:max_n], dtype=np.int64))


def fit_and_predict_arrays_v2(
    *,
    a_tr: np.ndarray,
    b_tr: np.ndarray,
    y_tr: np.ndarray,
    a_sel: np.ndarray,
    b_sel: np.ndarray,
    y_sel: np.ndarray,
    a_src_ass: np.ndarray,
    b_src_ass: np.ndarray,
    a_tgt_ass: np.ndarray,
    b_tgt_ass: np.ndarray,
    g_src_ass: np.ndarray,
    g_tgt_ass: np.ndarray,
    n_classes: int,
    hidden_dim: int = 64,
    seed: int = 0,
    epochs: int = 80,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    capacity_tol: float = 0.05,
    run_emap: bool = True,
    extra_eval: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    return_model_states: bool = False,
) -> dict[str, Any]:
    """Fit on source_train, select on source_select, predict source_assess & target_assess (NO target labels!)."""
    cfg = {
        "hidden_dim": hidden_dim,
        "seed": seed,
        "epochs": epochs,
        "lr": lr,
        "weight_decay": weight_decay,
        "capacity_tol": capacity_tol,
    }
    cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()

    # Source-train-only standardization
    ma, sa = a_tr.mean(0, keepdims=True), np.maximum(a_tr.std(0, keepdims=True), 1e-6)
    mb, sb = b_tr.mean(0, keepdims=True), np.maximum(b_tr.std(0, keepdims=True), 1e-6)
    norm_a = lambda x: ((x - ma) / sa).astype(np.float32)
    norm_b = lambda x: ((x - mb) / sb).astype(np.float32)

    at, bt = torch.from_numpy(norm_a(a_tr)), torch.from_numpy(norm_b(b_tr))
    as_, bs = torch.from_numpy(norm_a(a_sel)), torch.from_numpy(norm_b(b_sel))
    asa, bsa = torch.from_numpy(norm_a(a_src_ass)), torch.from_numpy(norm_b(b_src_ass))
    ata, bta = torch.from_numpy(norm_a(a_tgt_ass)), torch.from_numpy(norm_b(b_tgt_ass))

    d_a, d_b = a_tr.shape[1], b_tr.shape[1]
    preds: dict[str, dict[str, np.ndarray]] = {}
    param_counts: dict[str, int] = {}

    extra_tensors = (
        {ek: (torch.from_numpy(norm_a(ea)), torch.from_numpy(norm_b(eb))) for ek, (ea, eb) in extra_eval.items()}
        if extra_eval
        else {}
    )

    def _pred_all(fn_call: Any) -> dict[str, np.ndarray]:
        with torch.no_grad():
            out = {
                "source_select": fn_call(as_, bs).numpy(),
                "source_assess": fn_call(asa, bsa).numpy(),
                "target_assess": fn_call(ata, bta).numpy(),
            }
            for ek, (ea_t, eb_t) in extra_tensors.items():
                out[ek] = fn_call(ea_t, eb_t).numpy()
            return out

    # 1. Unimodal A & 2. Unimodal B
    torch.manual_seed(seed)
    m_a, _ = _train_model(
        UnimodalMLP(d_a, hidden_dim, n_classes),
        lambda m, sp: m(at if sp == "train" else as_),
        y_tr, y_sel, seed=seed, epochs=epochs, lr=lr, weight_decay=weight_decay,
    )
    torch.manual_seed(seed)
    m_b, _ = _train_model(
        UnimodalMLP(d_b, hidden_dim, n_classes),
        lambda m, sp: m(bt if sp == "train" else bs),
        y_tr, y_sel, seed=seed, epochs=epochs, lr=lr, weight_decay=weight_decay,
    )
    preds["unimodal_a"] = _pred_all(lambda a, b: m_a(a))
    preds["unimodal_b"] = _pred_all(lambda a, b: m_b(b))
    preds["add_indep"] = {k: preds["unimodal_a"][k] + preds["unimodal_b"][k] for k in preds["unimodal_a"]}
    param_counts["unimodal_a"] = count_params(m_a)
    param_counts["unimodal_b"] = count_params(m_b)
    param_counts["add_indep"] = param_counts["unimodal_a"] + param_counts["unimodal_b"]

    # 6. Interaction-capable ERM
    torch.manual_seed(seed)
    m_int, _ = _train_model(
        InteractionMLP(d_a, d_b, hidden_dim, n_classes),
        lambda m, sp: m(at, bt) if sp == "train" else m(as_, bs),
        y_tr, y_sel, seed=seed, epochs=epochs, lr=lr, weight_decay=weight_decay,
    )
    param_counts["int_erm"] = count_params(m_int)
    preds["int_erm"] = _pred_all(lambda a, b: m_int(a, b))

    # 4. Joint additive & 5. Capacity-controlled additive (strict <=5% tolerance)
    torch.manual_seed(seed)
    m_add_j, _ = _train_model(
        JointAdditiveFusion(d_a, d_b, hidden_dim, n_classes),
        lambda m, sp: m(at, bt) if sp == "train" else m(as_, bs),
        y_tr, y_sel, seed=seed, epochs=epochs, lr=lr, weight_decay=weight_decay,
    )
    cap_h = match_additive_hidden_dim(d_a, d_b, n_classes, param_counts["int_erm"])
    torch.manual_seed(seed)
    m_add_c = JointAdditiveFusion(d_a, d_b, cap_h, n_classes)
    p_cap = count_params(m_add_c)
    rel_diff = abs(p_cap - param_counts["int_erm"]) / max(param_counts["int_erm"], 1)
    if rel_diff > capacity_tol:
        raise ValueError(f"Capacity matching failed: add_cap={p_cap} vs int_erm={param_counts['int_erm']} ({rel_diff:.3f} > {capacity_tol})")
    m_add_c, _ = _train_model(
        m_add_c,
        lambda m, sp: m(at, bt) if sp == "train" else m(as_, bs),
        y_tr, y_sel, seed=seed, epochs=epochs, lr=lr, weight_decay=weight_decay,
    )
    param_counts["add_joint"] = count_params(m_add_j)
    param_counts["add_cap"] = p_cap
    preds["add_joint"] = _pred_all(lambda a, b: m_add_j(a, b))
    preds["add_cap"] = _pred_all(lambda a, b: m_add_c(a, b))

    # 7. Adapted MRO
    torch.manual_seed(seed)
    m_mro, _ = _train_model(
        MROAdaptedClassifier(d_a, d_b, hidden_dim, n_classes, mro_root=MRO_REPO_PATH),
        lambda m, sp: m(at, bt) if sp == "train" else m(as_, bs),
        y_tr, y_sel, seed=seed, epochs=epochs, lr=lr, weight_decay=weight_decay,
    )
    param_counts["mro_adapted"] = count_params(m_mro)
    preds["mro_adapted"] = _pred_all(lambda a, b: m_mro(a, b))

    # 9. Frozen additive + low-rank bilinear interaction residual
    torch.manual_seed(seed)
    m_res, _ = _train_model(
        FrozenAdditivePlusResidual(m_add_c, d_a, d_b, n_classes, rank=16),
        lambda m, sp: m(at, bt) if sp == "train" else m(as_, bs),
        y_tr, y_sel, seed=seed, epochs=epochs, lr=lr, weight_decay=weight_decay,
    )
    param_counts["frozen_add_plus_res"] = count_params(m_res)
    preds["frozen_add_plus_res"] = _pred_all(lambda a, b: m_res(a, b))

    # 8. EMAP diagnostic on <=300 group-stratified subset
    emap_out: dict[str, Any] = {}
    if run_emap:
        src_sub = select_group_stratified_subset(g_src_ass, max_n=300, seed=seed)
        tgt_sub = select_group_stratified_subset(g_tgt_ass, max_n=300, seed=seed)
        emap_out = {
            "source_sub_idx": src_sub,
            "target_sub_idx": tgt_sub,
            "source_emap_int_erm": emap_project_model(m_int, asa.numpy()[src_sub], bsa.numpy()[src_sub], EMAP_REPO_PATH),
            "target_emap_int_erm": emap_project_model(m_int, ata.numpy()[tgt_sub], bta.numpy()[tgt_sub], EMAP_REPO_PATH),
            "source_emap_add_cap": emap_project_model(m_add_c, asa.numpy()[src_sub], bsa.numpy()[src_sub], EMAP_REPO_PATH),
        }

    # Model state digest for provenance
    h_w = hashlib.sha256()
    for p in m_int.parameters():
        h_w.update(p.detach().cpu().numpy().tobytes())

    out: dict[str, Any] = {
        "config": cfg,
        "config_hash": cfg_hash,
        "int_erm_state_sha256": h_w.hexdigest(),
        "param_counts": param_counts,
        "preds": preds,
        "emap": emap_out,
    }
    if return_model_states:
        approved_modules = {
            "unimodal_a": m_a,
            "unimodal_b": m_b,
            "add_joint": m_add_j,
            "add_cap": m_add_c,
            "int_erm": m_int,
            "frozen_add_plus_res": m_res,
        }
        out["model_states"] = {
            name: {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
            for name, mod in approved_modules.items()
        }
        out["normalization_stats"] = {
            "mean_a": ma.astype(np.float64).copy(),
            "std_a": sa.astype(np.float64).copy(),
            "mean_b": mb.astype(np.float64).copy(),
            "std_b": sb.astype(np.float64).copy(),
        }
    return out


def fit_and_predict_til_v2(bundle: TILDatasetBundleV2, **kwargs: Any) -> dict[str, Any]:
    """Extract only allowed labels (source_train, source_select) and run fit_and_predict_arrays_v2."""
    tr = bundle.role_indices("source_train")
    sel = bundle.role_indices("source_select")
    sa = bundle.role_indices("source_assess")
    ta = bundle.role_indices("target_assess")
    return fit_and_predict_arrays_v2(
        a_tr=bundle.modality_a[tr],
        b_tr=bundle.modality_b[tr],
        y_tr=bundle.target[tr],
        a_sel=bundle.modality_a[sel],
        b_sel=bundle.modality_b[sel],
        y_sel=bundle.target[sel],
        a_src_ass=bundle.modality_a[sa],
        b_src_ass=bundle.modality_b[sa],
        a_tgt_ass=bundle.modality_a[ta],
        b_tgt_ass=bundle.modality_b[ta],
        g_src_ass=bundle.group_id[sa],
        g_tgt_ass=bundle.group_id[ta],
        n_classes=bundle.n_classes,
        **kwargs,
    )
