"""TIL-0C/0D: Source-first additive, interaction, MRO-adapted, and EMAP baselines."""

from __future__ import annotations

import collections
import copy
import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from acmmm.til.protocols.schema import TILDatasetBundle
from acmmm.til.verification.metrics import per_observation_nll


MRO_REPO_PATH = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til-refs/MultimodalResidualOptimization"
)
EMAP_REPO_PATH = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til-refs/EMAP_EMNLP2020"
)


def _load_module_attr(file_path: Path, mod_name: str, attr_name: str) -> Any:
    if not file_path.exists():
        raise FileNotFoundError(f"Required official reference file missing: {file_path}")
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {file_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, attr_name)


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


class MROAdaptedClassifier(nn.Module):
    """Explicitly adapted MRO wrapper reusing official routing.py :: MMRouting (BSD 3-Clause)."""

    def __init__(
        self,
        d_a: int,
        d_b: int,
        hidden_dim: int,
        n_classes: int,
        mro_root: Path = MRO_REPO_PATH,
    ) -> None:
        super().__init__()
        mm_routing_cls = _load_module_attr(mro_root / "routing.py", "mro_routing", "MMRouting")
        self.enc_a = nn.Sequential(nn.Linear(d_a, hidden_dim), nn.ReLU())
        self.enc_b = nn.Sequential(nn.Linear(d_b, hidden_dim), nn.ReLU())
        self.enc_ab = nn.Sequential(nn.Linear(d_a + d_b, hidden_dim), nn.ReLU())
        self.routing = mm_routing_cls(
            in_capsules=3,
            input_size=hidden_dim,
            out_capsules=n_classes,
            output_size=8,
            iterations=3 if n_classes > 1 else 1,
        )
        self.head = nn.Linear(8, 1)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        f_a = self.enc_a(a)
        f_b = self.enc_b(b)
        f_ab = self.enc_ab(torch.cat([a, b], dim=1))
        f_bid = torch.stack([f_a, f_b, f_ab], dim=1)  # (B, 3, H)
        p_bi = torch.ones((a.shape[0], 3), device=a.device, dtype=a.dtype)
        c_bj, _ = self.routing(f_bid=f_bid, p_bi=p_bi)  # (B, C, 8)
        return self.head(c_bj).squeeze(-1)


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def match_additive_hidden_dim(d_a: int, d_b: int, n_classes: int, target_params: int) -> int:
    """Find hidden_dim for JointAdditiveFusion closest to target_params."""
    best_h, best_diff = 16, 10**9
    for h in range(4, 512, 1):
        n_p = count_params(JointAdditiveFusion(d_a, d_b, h, n_classes))
        diff = abs(n_p - target_params)
        if diff < best_diff:
            best_diff = diff
            best_h = h
    return best_h


def emap_project_model(
    model: nn.Module,
    a_eval: np.ndarray,
    b_eval: np.ndarray,
    emap_root: Path = EMAP_REPO_PATH,
) -> np.ndarray:
    """Apply official EMAP_EMNLP2020/emap.py :: emap on held-out (a_eval, b_eval)."""
    emap_fn = _load_module_attr(emap_root / "emap.py", "official_emap", "emap")
    n = len(a_eval)
    if n > 300:
        raise ValueError(f"EMAP grid size {n} > 300 cap for TIL-0")
    model.eval()
    idx2logits: dict[int, dict[int, np.ndarray]] = collections.defaultdict(dict)
    b_t = torch.from_numpy(b_eval)
    with torch.no_grad():
        for i in range(n):
            a_rep = torch.from_numpy(np.repeat(a_eval[i : i + 1], n, axis=0))
            logits_ij = model(a_rep, b_t).numpy()
            for j in range(n):
                idx2logits[i][j] = logits_ij[j]
    return emap_fn(idx2logits).astype(np.float32)


def _train_model(
    model: nn.Module,
    forward_fn: Any,
    y_tr: np.ndarray,
    y_val: np.ndarray,
    *,
    seed: int,
    epochs: int = 80,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
) -> tuple[nn.Module, float]:
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    yt = torch.from_numpy(y_tr)
    best_nll = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(forward_fn(model, "train"), yt)
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            val_log = forward_fn(model, "val").numpy()
        val_nll = float(np.mean(per_observation_nll(val_log, y_val)))
        if val_nll < best_nll:
            best_nll = val_nll
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    return model, best_nll


def fit_and_predict_til_suite(
    bundle: TILDatasetBundle,
    *,
    hidden_dim: int = 64,
    seed: int = 0,
    epochs: int = 80,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    run_emap: bool = False,
) -> dict[str, Any]:
    """Fit all TIL-0C baselines using source_train & source_val ONLY; predict all roles."""
    tr_idx = bundle.role_indices("source_train")
    va_idx = bundle.role_indices("source_val")
    te_idx = bundle.role_indices("target_eval")
    if len(tr_idx) == 0 or len(va_idx) == 0:
        raise ValueError("Require non-empty source_train and source_val")

    # Source-only standardization
    ma, sa = bundle.modality_a[tr_idx].mean(0, keepdims=True), np.maximum(bundle.modality_a[tr_idx].std(0, keepdims=True), 1e-6)
    mb, sb = bundle.modality_b[tr_idx].mean(0, keepdims=True), np.maximum(bundle.modality_b[tr_idx].std(0, keepdims=True), 1e-6)
    a_norm = ((bundle.modality_a - ma) / sa).astype(np.float32)
    b_norm = ((bundle.modality_b - mb) / sb).astype(np.float32)

    a_tr, a_va, a_te = torch.from_numpy(a_norm[tr_idx]), torch.from_numpy(a_norm[va_idx]), torch.from_numpy(a_norm[te_idx])
    b_tr, b_va, b_te = torch.from_numpy(b_norm[tr_idx]), torch.from_numpy(b_norm[va_idx]), torch.from_numpy(b_norm[te_idx])
    y_tr, y_va = bundle.target[tr_idx], bundle.target[va_idx]
    d_a, d_b, nc = a_norm.shape[1], b_norm.shape[1], bundle.n_classes

    models: dict[str, Any] = {}
    param_counts: dict[str, int] = {}
    preds: dict[str, dict[str, np.ndarray]] = {}

    # 1. Unimodal A & 2. Unimodal B
    torch.manual_seed(seed)
    m_a, _ = _train_model(
        UnimodalMLP(d_a, hidden_dim, nc),
        lambda m, sp: m(a_tr if sp == "train" else a_va),
        y_tr, y_va, seed=seed, epochs=epochs, lr=lr, weight_decay=weight_decay,
    )
    torch.manual_seed(seed)
    m_b, _ = _train_model(
        UnimodalMLP(d_b, hidden_dim, nc),
        lambda m, sp: m(b_tr if sp == "train" else b_va),
        y_tr, y_va, seed=seed, epochs=epochs, lr=lr, weight_decay=weight_decay,
    )

    with torch.no_grad():
        preds["unimodal_a"] = {"val": m_a(a_va).numpy(), "target": m_a(a_te).numpy()}
        preds["unimodal_b"] = {"val": m_b(b_va).numpy(), "target": m_b(b_te).numpy()}
        preds["add_indep"] = {
            "val": preds["unimodal_a"]["val"] + preds["unimodal_b"]["val"],
            "target": preds["unimodal_a"]["target"] + preds["unimodal_b"]["target"],
        }
    param_counts["unimodal_a"] = count_params(m_a)
    param_counts["unimodal_b"] = count_params(m_b)
    param_counts["add_indep"] = param_counts["unimodal_a"] + param_counts["unimodal_b"]

    # 6. Interaction-capable ERM
    torch.manual_seed(seed)
    m_int = InteractionMLP(d_a, d_b, hidden_dim, nc)
    m_int, _ = _train_model(
        m_int,
        lambda m, sp: m(a_tr, b_tr) if sp == "train" else m(a_va, b_va),
        y_tr, y_va, seed=seed, epochs=epochs, lr=lr, weight_decay=weight_decay,
    )
    param_counts["int_erm"] = count_params(m_int)
    with torch.no_grad():
        preds["int_erm"] = {"val": m_int(a_va, b_va).numpy(), "target": m_int(a_te, b_te).numpy()}

    # 4. Joint additive & 5. Capacity-controlled additive
    torch.manual_seed(seed)
    m_add_j, _ = _train_model(
        JointAdditiveFusion(d_a, d_b, hidden_dim, nc),
        lambda m, sp: m(a_tr, b_tr) if sp == "train" else m(a_va, b_va),
        y_tr, y_va, seed=seed, epochs=epochs, lr=lr, weight_decay=weight_decay,
    )
    cap_h = match_additive_hidden_dim(d_a, d_b, nc, param_counts["int_erm"])
    torch.manual_seed(seed)
    m_add_c, _ = _train_model(
        JointAdditiveFusion(d_a, d_b, cap_h, nc),
        lambda m, sp: m(a_tr, b_tr) if sp == "train" else m(a_va, b_va),
        y_tr, y_va, seed=seed, epochs=epochs, lr=lr, weight_decay=weight_decay,
    )
    for nm, mod in (("add_joint", m_add_j), ("add_cap", m_add_c)):
        param_counts[nm] = count_params(mod)
        with torch.no_grad():
            preds[nm] = {"val": mod(a_va, b_va).numpy(), "target": mod(a_te, b_te).numpy()}

    # 7. Adapted MRO
    torch.manual_seed(seed)
    m_mro, _ = _train_model(
        MROAdaptedClassifier(d_a, d_b, hidden_dim, nc),
        lambda m, sp: m(a_tr, b_tr) if sp == "train" else m(a_va, b_va),
        y_tr, y_va, seed=seed, epochs=epochs, lr=lr, weight_decay=weight_decay,
    )
    param_counts["mro_adapted"] = count_params(m_mro)
    with torch.no_grad():
        preds["mro_adapted"] = {"val": m_mro(a_va, b_va).numpy(), "target": m_mro(a_te, b_te).numpy()}

    # 8. EMAP diagnostic
    if run_emap:
        preds["emap_int_erm"] = {
            "val": emap_project_model(m_int, a_norm[va_idx], b_norm[va_idx]),
            "target": emap_project_model(m_int, a_norm[te_idx], b_norm[te_idx]),
        }
        param_counts["emap_int_erm"] = param_counts["int_erm"]

    return {"preds": preds, "param_counts": param_counts}
