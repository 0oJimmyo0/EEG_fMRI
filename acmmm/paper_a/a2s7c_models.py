"""A2-S7C matched nonlinear modality encoders and fusion architectures.

Architectures (all use identical two-layer GELU modality encoders of width 11
for a given (d, K) tuple):
  U1, U2       unimodal encoder + linear K-logit head
  ADD          two modality encoders + separate linear heads, summed logits
  CONCAT       two encoders + nonlinear fusion MLP on concatenated encodings
  RES          ADD logits + nonlinear interaction residual MLP; residual
               final layer zero-initialized => exact zero-residual additive fallback
  LRTF         two encoders + official MultiBench LowRankTensorFusion + head
  MIF          two encoders + official MultiBench multiplicative fusion + head
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

from acmmm.paper_a import a2s6b_official_common_fusions as off

ARCHS = ("U1", "U2", "ADD", "CONCAT", "RES", "LRTF", "MIF")
INTERACTION_ARCHS = ("CONCAT", "RES", "LRTF", "MIF")
ENCODER_WIDTH = 11


def encoder_param_count(d: int, h: int) -> int:
    # Linear(d, h) + Linear(h, h)
    return int(h * d + h + h * h + h)


def readout_param_count(h: int, K: int) -> int:
    return int(h * K + K)


def _total_params(arch: str, d: int, K: int, h: int, widths: dict[str, Any]) -> int:
    enc = encoder_param_count(d, h)
    read = readout_param_count(h, K)
    if arch in ("U1", "U2"):
        return enc + read
    if arch == "ADD":
        return 2 * (enc + read)
    if arch == "CONCAT":
        hc = int(widths["CONCAT"]["hidden"])
        return 2 * enc + (2 * h * hc + hc) + (hc * K + K)
    if arch == "RES":
        hr = int(widths["RES"]["residual_hidden"])
        return 2 * (enc + read) + (2 * h * hr + hr) + (hr * K + K)
    if arch == "LRTF":
        r = int(widths["LRTF"]["rank"]); o = int(widths["LRTF"]["output_dim"])
        return 2 * enc + 2 * r * (h + 1) * o + r + o + (o * K + K)
    if arch == "MIF":
        o = int(widths["MIF"]["output_dim"])
        return 2 * enc + o * (h + 1) * (h + 1) + (o * K + K)
    raise ValueError(f"unknown arch {arch}")


def choose_architecture_spec(dim: int, K: int, h: int = ENCODER_WIDTH) -> dict[str, Any]:
    """Deterministic capacity matching around the matched-encoder ADD target.

    All architectures use the same nonlinear modality encoder width h. U1/U2
    retain one identical encoder+head. CONCAT/LRTF/MIF fusion widths/ranks are
    chosen by nearest total parameter count to ADD (ties: smaller total, then
    smaller width/rank). RES uses the largest residual hidden width keeping
    total parameters <= 110% of ADD. LRTF/MIF use official MultiBench modules.
    """
    dim = int(dim); K = int(K); h = int(h)
    enc = encoder_param_count(dim, h)
    read = readout_param_count(h, K)
    target = 2 * (enc + read)
    hc_cands = []
    for hc in range(1, 2 * h + 1):
        total = 2 * enc + (2 * h * hc + hc) + (hc * K + K)
        hc_cands.append((abs(total - target), total, hc))
    hc = min(hc_cands)[2]
    lr_cands = []
    for r in range(1, 7):
        for o in range(1, 2 * h + 1):
            total = 2 * enc + 2 * r * (h + 1) * o + r + o + (o * K + K)
            lr_cands.append((abs(total - target), total, r, o))
    _, _, r, o_lrtf = min(lr_cands)
    mif_cands = []
    for o in range(1, 2 * h + 1):
        total = 2 * enc + o * (h + 1) * (h + 1) + (o * K + K)
        mif_cands.append((abs(total - target), total, o))
    o_mif = min(mif_cands)[2]
    hr_best = 1
    for hr in range(1, 2 * h + 1):
        total = target + (2 * h * hr + hr) + (hr * K + K)
        if total <= int(np.floor(1.10 * target)):
            hr_best = hr
    widths = {
        "U1": {"hidden": h},
        "U2": {"hidden": h},
        "ADD": {"hidden": h},
        "CONCAT": {"hidden": int(hc)},
        "RES": {"hidden": h, "residual_hidden": int(hr_best)},
        "LRTF": {"rank": int(r), "output_dim": int(o_lrtf)},
        "MIF": {"output_dim": int(o_mif)},
    }
    params = {a: int(_total_params(a, dim, K, h, widths)) for a in ARCHS}
    rel = {a: float((params[a] - target) / target) for a in ARCHS}
    return {
        "d": dim, "K": K, "encoder_width": h,
        "encoder_layers": "Linear(d,h)->GELU->Linear(h,h)",
        "encoder_params": int(enc), "readout_params": int(read),
        "target_params_ADD": int(target),
        "widths": widths, "params": params,
        "relative_param_deviation": rel,
    }


class ModalityEncoder(nn.Module):
    def __init__(self, d: int, h: int):
        super().__init__()
        self.fc1 = nn.Linear(int(d), int(h))
        self.fc2 = nn.Linear(int(h), int(h))
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class UnimodalModel(nn.Module):
    def __init__(self, d: int, h: int, K: int, modality: str):
        super().__init__()
        self.modality = str(modality)
        self.encoder = ModalityEncoder(d, h)
        self.head = nn.Linear(int(h), int(K))

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(z1 if self.modality == "X1" else z2))


class AdditiveModel(nn.Module):
    def __init__(self, d: int, h: int, K: int):
        super().__init__()
        self.enc1 = ModalityEncoder(d, h)
        self.enc2 = ModalityEncoder(d, h)
        self.head1 = nn.Linear(int(h), int(K))
        self.head2 = nn.Linear(int(h), int(K))

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        return self.head1(self.enc1(z1)) + self.head2(self.enc2(z2))


class ConcatModel(nn.Module):
    def __init__(self, d: int, h: int, hc: int, K: int):
        super().__init__()
        self.enc1 = ModalityEncoder(d, h)
        self.enc2 = ModalityEncoder(d, h)
        self.fuse = nn.Sequential(
            nn.Linear(2 * int(h), int(hc)), nn.GELU(), nn.Linear(int(hc), int(K))
        )

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        return self.fuse(torch.cat([self.enc1(z1), self.enc2(z2)], dim=1))


class ResidualModel(nn.Module):
    """ADD logits plus nonlinear residual; last residual layer zero-initialized."""

    def __init__(self, d: int, h: int, hr: int, K: int):
        super().__init__()
        self.enc1 = ModalityEncoder(d, h)
        self.enc2 = ModalityEncoder(d, h)
        self.head1 = nn.Linear(int(h), int(K))
        self.head2 = nn.Linear(int(h), int(K))
        self.residual = nn.Sequential(
            nn.Linear(2 * int(h), int(hr)), nn.GELU(), nn.Linear(int(hr), int(K))
        )
        last = self.residual[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def additive_logits(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        return self.head1(self.enc1(z1)) + self.head2(self.enc2(z2))

    def residual_logits(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        return self.residual(torch.cat([self.enc1(z1), self.enc2(z2)], dim=1))

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        return self.additive_logits(z1, z2) + self.residual_logits(z1, z2)


def _adapt_lrtf(fusion: nn.Module, device: torch.device) -> None:
    """Register official LRTF factors as Parameters on target device in-place.

    Official LowRankTensorFusion stores factor Parameters in a plain Python list
    and moves them via .to('cuda:0'); plain list references do not follow later
    module.to(device) calls. Re-register value-identical Parameters directly on
    the target device without changing forward math (same adaptation verified in
    A2-S6B).
    """
    old_factors = list(fusion.factors)
    old_fw = fusion.fusion_weights.detach().to(device).clone()
    old_fb = fusion.fusion_bias.detach().to(device).clone()
    fusion._parameters = type(fusion._parameters)()
    fusion.__dict__.pop("fusion_weights", None)
    fusion.__dict__.pop("fusion_bias", None)
    new_factors = []
    for i, old in enumerate(old_factors):
        p = nn.Parameter(old.detach().to(device).clone())
        fusion.register_parameter(f"factor_{i}", p)
        new_factors.append(p)
    fusion.factors = new_factors
    fusion.register_parameter("fusion_weights", nn.Parameter(old_fw))
    fusion.register_parameter("fusion_bias", nn.Parameter(old_fb))


class DeepLRTFModel(nn.Module):
    def __init__(self, d: int, h: int, output_dim: int, rank: int, K: int,
                 device: torch.device):
        super().__init__()
        self.enc1 = ModalityEncoder(d, h)
        self.enc2 = ModalityEncoder(d, h)
        self.fusion = off.LowRankTensorFusion([int(h), int(h)], int(output_dim), int(rank), flatten=True)
        _adapt_lrtf(self.fusion, device)
        self.head = nn.Linear(int(output_dim), int(K))

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        return self.head(self.fusion([self.enc1(z1), self.enc2(z2)]))


class DeepMIFModel(nn.Module):
    def __init__(self, d: int, h: int, output_dim: int, K: int):
        super().__init__()
        self.enc1 = ModalityEncoder(d, h)
        self.enc2 = ModalityEncoder(d, h)
        self.fusion = off.MultiplicativeInteractions2Modal(
            [int(h), int(h)], int(output_dim), "matrix"
        )
        self.head = nn.Linear(int(output_dim), int(K))

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        return self.head(self.fusion([self.enc1(z1), self.enc2(z2)]))


def set_torch_seed(seed: int) -> None:
    seed = int(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(arch: str, spec: dict[str, Any], seed: int,
                device: torch.device) -> nn.Module:
    arch = str(arch); d = int(spec["d"]); K = int(spec["K"])
    h = int(spec["encoder_width"]); w = spec["widths"]
    device = torch.device(device)
    set_torch_seed(seed)
    if arch == "U1":
        model = UnimodalModel(d, h, K, "X1").to(device)
    elif arch == "U2":
        model = UnimodalModel(d, h, K, "X2").to(device)
    elif arch == "ADD":
        model = AdditiveModel(d, h, K).to(device)
    elif arch == "CONCAT":
        model = ConcatModel(d, h, int(w["CONCAT"]["hidden"]), K).to(device)
    elif arch == "RES":
        model = ResidualModel(d, h, int(w["RES"]["residual_hidden"]), K).to(device)
    elif arch == "LRTF":
        model = DeepLRTFModel(d, h, int(w["LRTF"]["output_dim"]), int(w["LRTF"]["rank"]),
                              K, device).to(device)
    elif arch == "MIF":
        model = DeepMIFModel(d, h, int(w["MIF"]["output_dim"]), K).to(device)
    else:
        raise ValueError(f"unknown arch {arch}")
    got = param_count(model)
    exp = int(spec["params"][arch])
    if got != exp:
        raise RuntimeError(f"parameter count mismatch {arch}: got {got} expected {exp}")
    return model


def param_count(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def center_logits(eta: torch.Tensor) -> torch.Tensor:
    return eta - eta.mean(dim=-1, keepdim=True)


def model_forward_centered(model: nn.Module, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    return center_logits(model(z1, z2))
