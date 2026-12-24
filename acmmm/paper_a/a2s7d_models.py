"""A2-S7D expressive fusion models and full bilinear logistic reference.

All neural architectures share identical matched modality encoders:
    ModalityEncoder(d, H): Linear(d, H) -> LayerNorm(H) -> GELU -> Linear(H, H) -> LayerNorm(H) -> GELU

Architectures (K = 2 for CoMM synergy):
  U1, U2   unimodal encoder + linear head
  ADD      two matched encoders + separate linear heads, summed logits
  CONCAT   two matched encoders + 2-layer GELU MLP [2H -> H_fuse -> H_fuse -> K]
  RES      ADD logits + nonlinear residual MLP [2H -> H_fuse -> H_fuse -> K]
           with final layer zero-initialized (exact additive fallback verified)
  LRTF     two matched encoders + official MultiBench LowRankTensorFusion + head
           (parameters properly registered on target device)
  MIF      two matched encoders + official MultiBench MultiplicativeInteractions2Modal
           ('matrix') + head

Also provides:
  FullBilinearLogistic: exact L2-regularized full bilinear logistic model on
  (z1, z2) -> logit = b + w1^T z1 + w2^T z2 + z1^T W z2 (binary K=2) fitted via
  SciPy L-BFGS-B in float64.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch
from torch import nn

from acmmm.paper_a import a2s6b_official_common_fusions as off

ARCHS = ("U1", "U2", "ADD", "CONCAT", "RES", "LRTF", "MIF")
INTERACTION_ARCHS = ("CONCAT", "RES", "LRTF", "MIF")


def expressive_spec(dim: int, K: int = 2, h: int = 64, h_fuse: int = 128,
                    lrtf_rank: int = 16, lrtf_out: int = 32, mif_out: int = 16) -> dict[str, Any]:
    """Build documented expressive architecture specification."""
    return {
        "regime": "expressive",
        "d": int(dim),
        "K": int(K),
        "encoder_width": int(h),
        "encoder_type": "Linear(d,H)->LayerNorm->GELU->Linear(H,H)->LayerNorm->GELU",
        "widths": {
            "U1": {"hidden": int(h)},
            "U2": {"hidden": int(h)},
            "ADD": {"hidden": int(h)},
            "CONCAT": {"hidden": int(h), "fuse_hidden": int(h_fuse)},
            "RES": {"hidden": int(h), "residual_hidden": int(h_fuse)},
            "LRTF": {"hidden": int(h), "rank": int(lrtf_rank), "output_dim": int(lrtf_out)},
            "MIF": {"hidden": int(h), "output_dim": int(mif_out)},
        },
        "fusion_dims": {
            "U1": int(h),
            "U2": int(h),
            "ADD": int(2 * h),
            "CONCAT": int(h_fuse),
            "RES": int(h_fuse),
            "LRTF": int(lrtf_out),
            "MIF": int(mif_out),
        },
        "effective_rank_bounds": {
            "CONCAT_hidden": int(h_fuse),
            "RES_residual_hidden": int(h_fuse),
            "LRTF_factor_rank": int(lrtf_rank),
            "LRTF_output_dim": int(lrtf_out),
            "MIF_bilinear_output_dim": int(mif_out),
            "centered_binary_logit_rank": 1,  # K-1 = 1 for binary synergy
        },
    }


class ExpressiveEncoder(nn.Module):
    def __init__(self, d: int, h: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(d), int(h)),
            nn.LayerNorm(int(h)),
            nn.GELU(),
            nn.Linear(int(h), int(h)),
            nn.LayerNorm(int(h)),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UnimodalExp(nn.Module):
    def __init__(self, d: int, h: int, K: int, modality: str):
        super().__init__()
        self.modality = str(modality)
        self.encoder = ExpressiveEncoder(d, h)
        self.head = nn.Linear(int(h), int(K))

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(z1 if self.modality == "X1" else z2))


class AdditiveExp(nn.Module):
    def __init__(self, d: int, h: int, K: int):
        super().__init__()
        self.enc1 = ExpressiveEncoder(d, h)
        self.enc2 = ExpressiveEncoder(d, h)
        self.head1 = nn.Linear(int(h), int(K))
        self.head2 = nn.Linear(int(h), int(K))

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        return self.head1(self.enc1(z1)) + self.head2(self.enc2(z2))


class ConcatExp(nn.Module):
    def __init__(self, d: int, h: int, h_fuse: int, K: int):
        super().__init__()
        self.enc1 = ExpressiveEncoder(d, h)
        self.enc2 = ExpressiveEncoder(d, h)
        self.fuse = nn.Sequential(
            nn.Linear(2 * int(h), int(h_fuse)),
            nn.GELU(),
            nn.Linear(int(h_fuse), int(h_fuse)),
            nn.GELU(),
            nn.Linear(int(h_fuse), int(K)),
        )

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        return self.fuse(torch.cat([self.enc1(z1), self.enc2(z2)], dim=1))


class ResidualExp(nn.Module):
    def __init__(self, d: int, h: int, h_res: int, K: int):
        super().__init__()
        self.enc1 = ExpressiveEncoder(d, h)
        self.enc2 = ExpressiveEncoder(d, h)
        self.head1 = nn.Linear(int(h), int(K))
        self.head2 = nn.Linear(int(h), int(K))
        self.residual = nn.Sequential(
            nn.Linear(2 * int(h), int(h_res)),
            nn.GELU(),
            nn.Linear(int(h_res), int(h_res)),
            nn.GELU(),
            nn.Linear(int(h_res), int(K)),
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def additive_logits(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        return self.head1(self.enc1(z1)) + self.head2(self.enc2(z2))

    def residual_logits(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        return self.residual(torch.cat([self.enc1(z1), self.enc2(z2)], dim=1))

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        return self.additive_logits(z1, z2) + self.residual_logits(z1, z2)


def _adapt_lrtf(fusion: nn.Module, device: torch.device) -> None:
    """Re-register official MultiBench LowRankTensorFusion plain-list factors as Parameters."""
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


class DeepLRTFExp(nn.Module):
    def __init__(self, d: int, h: int, output_dim: int, rank: int, K: int, device: torch.device):
        super().__init__()
        self.enc1 = ExpressiveEncoder(d, h)
        self.enc2 = ExpressiveEncoder(d, h)
        self.fusion = off.LowRankTensorFusion(
            [int(h), int(h)], int(output_dim), int(rank), flatten=True
        )
        _adapt_lrtf(self.fusion, device)
        self.head = nn.Linear(int(output_dim), int(K))

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        return self.head(self.fusion([self.enc1(z1), self.enc2(z2)]))


class DeepMIFExp(nn.Module):
    def __init__(self, d: int, h: int, output_dim: int, K: int):
        super().__init__()
        self.enc1 = ExpressiveEncoder(d, h)
        self.enc2 = ExpressiveEncoder(d, h)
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


def build_model(arch: str, spec: dict[str, Any], seed: int, device: torch.device) -> nn.Module:
    arch = str(arch)
    d = int(spec["d"])
    K = int(spec["K"])
    h = int(spec["encoder_width"])
    w = spec["widths"]
    device = torch.device(device)
    set_torch_seed(seed)
    if arch == "U1":
        m = UnimodalExp(d, h, K, "X1").to(device)
    elif arch == "U2":
        m = UnimodalExp(d, h, K, "X2").to(device)
    elif arch == "ADD":
        m = AdditiveExp(d, h, K).to(device)
    elif arch == "CONCAT":
        m = ConcatExp(d, h, int(w["CONCAT"]["fuse_hidden"]), K).to(device)
    elif arch == "RES":
        m = ResidualExp(d, h, int(w["RES"]["residual_hidden"]), K).to(device)
    elif arch == "LRTF":
        m = DeepLRTFExp(d, h, int(w["LRTF"]["output_dim"]), int(w["LRTF"]["rank"]), K, device).to(device)
    elif arch == "MIF":
        m = DeepMIFExp(d, h, int(w["MIF"]["output_dim"]), K).to(device)
    else:
        raise ValueError(f"unknown arch {arch}")
    return m


def param_count(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def center_logits(eta: torch.Tensor) -> torch.Tensor:
    return eta - eta.mean(dim=-1, keepdim=True)


def fit_binary_bilinear_logistic(
    Z1: np.ndarray, Z2: np.ndarray, y: np.ndarray, lam: float, *,
    include_interaction: bool = True, max_iter: int = 300,
    sample_weight: np.ndarray | None = None,
) -> dict[str, Any]:
    """L2-regularized binary bilinear logistic model via SciPy L-BFGS-B (float64).

    logit = b + w1^T z1 + w2^T z2 [+ z1^T W z2]
    Intercept b is unpenalized. Weights penalized by (lam/2) * ||theta||^2 on summed NLL.
    """
    Z1 = np.asarray(Z1, dtype=np.float64)
    Z2 = np.asarray(Z2, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, d1 = Z1.shape
    d2 = Z2.shape[1]
    sw = np.ones(n, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    lam = float(lam)
    if include_interaction:
        n_params = 1 + d1 + d2 + d1 * d2
    else:
        n_params = 1 + d1 + d2

    def unpack(theta: np.ndarray):
        b = theta[0]
        w1 = theta[1:1 + d1]
        w2 = theta[1 + d1:1 + d1 + d2]
        W = theta[1 + d1 + d2:].reshape(d1, d2) if include_interaction else None
        return b, w1, w2, W

    def obj_and_grad(theta: np.ndarray):
        b, w1, w2, W = unpack(theta)
        eta = b + Z1 @ w1 + Z2 @ w2
        if include_interaction:
            Z2W = Z2 @ W.T  # (n, d1)
            eta = eta + np.sum(Z1 * Z2W, axis=1)
        # Stable weighted BCE
        loss = float(np.sum(sw * (np.logaddexp(0.0, eta) - y * eta)))
        pen = 0.5 * lam * float(np.dot(theta[1:], theta[1:]))
        diff = sw * (expit(eta) - y)
        g = np.empty_like(theta)
        g[0] = float(np.sum(diff))
        g[1:1 + d1] = Z1.T @ diff + lam * w1
        g[1 + d1:1 + d1 + d2] = Z2.T @ diff + lam * w2
        if include_interaction:
            gW = (Z1 * diff[:, None]).T @ Z2 + lam * W
            g[1 + d1 + d2:] = gW.ravel()
        return loss + pen, g

    theta0 = np.zeros(n_params, dtype=np.float64)
    p0 = float(np.clip(np.sum(sw * y) / np.sum(sw), 1e-6, 1.0 - 1e-6))
    theta0[0] = math.log(p0 / (1.0 - p0))
    res = minimize(
        obj_and_grad, theta0, jac=True, method="L-BFGS-B",
        options={"maxiter": int(max_iter), "ftol": 1e-12, "gtol": 1e-7},
    )
    b, w1, w2, W = unpack(res.x)
    return {
        "b": float(b),
        "w1": w1,
        "w2": w2,
        "W": W,
        "include_interaction": bool(include_interaction),
        "lam": lam,
        "success": bool(res.success),
        "nit": int(res.nit),
        "max_grad": float(np.max(np.abs(res.jac))),
    }


def predict_binary_bilinear_logits(fit: dict[str, Any], Z1: np.ndarray, Z2: np.ndarray) -> np.ndarray:
    Z1 = np.asarray(Z1, dtype=np.float64)
    Z2 = np.asarray(Z2, dtype=np.float64)
    eta = float(fit["b"]) + Z1 @ fit["w1"] + Z2 @ fit["w2"]
    if fit["include_interaction"] and fit["W"] is not None:
        eta = eta + np.sum(Z1 * (Z2 @ fit["W"].T), axis=1)
    # Return centered 2-class logits [-eta/2, +eta/2]
    return np.column_stack([-0.5 * eta, 0.5 * eta])
