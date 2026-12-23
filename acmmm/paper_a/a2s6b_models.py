"""A2-S6B neural fusion architectures and official MultiBench fusion adapters."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

from acmmm.paper_a import a2s6b_official_common_fusions as off

ARCHS = ("U1", "U2", "ADD", "CONCAT", "LRTF", "MIF")


def choose_architecture_spec(dim: int, K: int, h_add: int = 30) -> dict[str, Any]:
    """Deterministic nearest-parameter capacity matching (target = ADD budget)."""
    dim = int(dim); K = int(K); h_add = int(h_add)
    per_branch = (dim + 1) * h_add + (h_add + 1) * K
    target = 2 * per_branch
    def pick(cands):
        return min(cands, key=lambda x: (abs(x[0] - target), x[0]))
    uni = pick([(h * (dim + 1 + K) + K, h) for h in range(1, 300)])
    con = pick([(h * (2 * dim + 1 + K) + K, h) for h in range(1, 300)])
    lrtf = pick([(h * (2 * r * (dim + 1) + K + 1) + r + K, r, h)
                 for r in range(1, 6) for h in range(1, 200)])
    mif = pick([(h * ((dim + 1) ** 2 + K) + K, h) for h in range(1, 200)])
    spec = {
        "d": dim, "K": K, "h_add": h_add, "target_params_ADD": int(target),
        "widths": {
            "U1": {"hidden": int(uni[1]), "params": int(uni[0])},
            "U2": {"hidden": int(uni[1]), "params": int(uni[0])},
            "ADD": {"hidden": int(h_add), "params": int(target)},
            "CONCAT": {"hidden": int(con[1]), "params": int(con[0])},
            "LRTF": {"rank": int(lrtf[1]), "output_dim": int(lrtf[2]), "params": int(lrtf[0])},
            "MIF": {"output_dim": int(mif[1]), "params": int(mif[0])},
        },
        "relative_param_deviation": {
            "U1": float((uni[0] - target) / target), "U2": float((uni[0] - target) / target),
            "ADD": 0.0, "CONCAT": float((con[0] - target) / target),
            "LRTF": float((lrtf[0] - target) / target), "MIF": float((mif[0] - target) / target),
        },
    }
    return spec


class MLP1(nn.Module):
    """One-hidden-layer GELU/ReLU MLP used for U1/U2, ADD, CONCAT and D4."""
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(input_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(hidden_dim), int(output_dim)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UnimodalMLP(nn.Module):
    def __init__(self, dim: int, hidden: int, K: int, modality: str):
        super().__init__()
        self.modality = modality
        self.mlp = MLP1(dim, hidden, K)

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        return self.mlp(z1 if self.modality == "X1" else z2)


class AdditiveMLP(nn.Module):
    """Nonlinear additive: separate modality MLPs with summed logits."""
    def __init__(self, dim: int, hidden: int, K: int):
        super().__init__()
        self.branch1 = MLP1(dim, hidden, K)
        self.branch2 = MLP1(dim, hidden, K)

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        return self.branch1(z1) + self.branch2(z2)


class ConcatMLP(nn.Module):
    def __init__(self, dim: int, hidden: int, K: int):
        super().__init__()
        self.mlp = MLP1(2 * dim, hidden, K)

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([z1, z2], dim=1))


class LRTFAdapter(nn.Module):
    """Official MultiBench LowRankTensorFusion plus linear classification head.

    The official class stores factor Parameters in a plain Python list, which PyTorch 2.x
    does not register in parameters(); we explicitly register the same Parameter objects on
    the official module instance without changing its forward computation, then add a linear
    K-logit head. Source: MultiBench fusions/common_fusions.py class LowRankTensorFusion.
    """
    def __init__(self, dim: int, output_dim: int, rank: int, K: int):
        super().__init__()
        self.fusion = off.LowRankTensorFusion([int(dim), int(dim)], int(output_dim), int(rank), flatten=True)
        # On CUDA, official LowRankTensorFusion turns all nn.Parameter attributes into plain
        # Tensors via .to(cuda:0); factors also live in an unregistered list. Re-register
        # value-identical Parameters on the same official module without altering forward math.
        for i, factor in enumerate(list(self.fusion.factors)):
            p = factor if isinstance(factor, nn.Parameter) else nn.Parameter(factor.detach().clone())
            self.fusion.factors[i] = p
            if f"factor_{i}" in self.fusion._parameters:
                self.fusion._parameters[f"factor_{i}"] = p
            else:
                self.fusion.register_parameter(f"factor_{i}", p)
        for attr in ("fusion_weights", "fusion_bias"):
            val = getattr(self.fusion, attr)
            p = val if isinstance(val, nn.Parameter) else nn.Parameter(val.detach().clone())
            if attr in self.fusion._parameters:
                self.fusion._parameters[attr] = p
            else:
                if attr in self.fusion.__dict__:
                    del self.fusion.__dict__[attr]
                self.fusion.register_parameter(attr, p)
        self.head = nn.Linear(int(output_dim), int(K))

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        return self.head(self.fusion([z1, z2]))


class MIFAdapter(nn.Module):
    """Official MultiBench MultiplicativeInteractions2Modal(matrix) plus linear head."""
    def __init__(self, dim: int, output_dim: int, K: int):
        super().__init__()
        self.fusion = off.MultiplicativeInteractions2Modal([int(dim), int(dim)], int(output_dim), "matrix")
        self.head = nn.Linear(int(output_dim), int(K))

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        return self.head(self.fusion([z1, z2]))


def set_torch_seed(seed: int) -> None:
    seed = int(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(arch: str, spec: dict[str, Any], seed: int, device: torch.device) -> nn.Module:
    arch = str(arch); d = int(spec["d"]); K = int(spec["K"]); w = spec["widths"]
    set_torch_seed(seed)
    if arch == "U1":
        model = UnimodalMLP(d, int(w["U1"]["hidden"]), K, "X1")
    elif arch == "U2":
        model = UnimodalMLP(d, int(w["U2"]["hidden"]), K, "X2")
    elif arch == "ADD":
        model = AdditiveMLP(d, int(w["ADD"]["hidden"]), K)
    elif arch == "CONCAT":
        model = ConcatMLP(d, int(w["CONCAT"]["hidden"]), K)
    elif arch == "LRTF":
        model = LRTFAdapter(d, int(w["LRTF"]["output_dim"]), int(w["LRTF"]["rank"]), K)
    elif arch == "MIF":
        model = MIFAdapter(d, int(w["MIF"]["output_dim"]), K)
    else:
        raise ValueError(f"unknown arch {arch}")
    model = model.to(device)
    exp = int(spec["widths"][arch]["params"])
    got = param_count(model)
    if got != exp:
        raise RuntimeError(f"parameter count mismatch {arch}: got {got} expected {exp}")
    return model


def param_count(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def center_logits(eta: torch.Tensor) -> torch.Tensor:
    return eta - eta.mean(dim=-1, keepdim=True)


def model_forward_centered(model: nn.Module, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    return center_logits(model(z1, z2))
