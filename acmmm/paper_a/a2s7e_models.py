"""A2-S7E Gate 2: Matched bilinear, factorized, gradient-control, and expressive neural models.

Mathematical distinction explicitly documented and verified:
  - BILIN_FULL_CVX / BILIN_GRAD (Frobenius penalty):
        L_cvx = sum_i BCE(eta_i, y_i) + (lam/2) * (||w1||_2^2 + ||w2||_2^2 + ||W||_F^2)
    Identical objective and penalty! Compares exact convex L-BFGS-B vs first-order Adam.
  - BILIN_SEP_CVX (separate additive vs interaction Frobenius penalty):
        L_sep = sum_i BCE(eta_i, y_i) + (lam_add/2)*(||w1||_2^2 + ||w2||_2^2) + (lam_int/2)*||W||_F^2
  - BILIN_RANK_r (r in {2,4,8,16}) and BILIN_FULL_FAC (r=32) with W = U V^T:
        L_fac = sum_i BCE(eta_i, y_i) + (lam/2) * (||w1||_2^2 + ||w2||_2^2 + ||U||_F^2 + ||V||_F^2)
    Factor-norm penalty equals nuclear norm lam * ||W||_* at global optimum
    (Srebro et al. 2005), NOT Frobenius penalty ||W||_F^2!
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
import torch
from torch import nn
from torch.nn import functional as F

from acmmm.paper_a import a2s6b_official_common_fusions as off


# ---------------------------------------------------------------------------
# Convex SciPy L-BFGS-B solvers (float64, exact gradient)
# ---------------------------------------------------------------------------

def fit_bilinear_cvx(
    Z1: np.ndarray, Z2: np.ndarray, y: np.ndarray, *,
    lam_add: float, lam_int: float | None = None,
    mode: str = "bilinear", max_iter: int = 400,
) -> dict[str, Any]:
    """Exact L2-regularized binary logistic model via SciPy L-BFGS-B.

    mode in {"u1", "u2", "add", "bilinear"}.
    """
    Z1 = np.asarray(Z1, dtype=np.float64)
    Z2 = np.asarray(Z2, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, d1 = Z1.shape
    d2 = Z2.shape[1]
    la = float(lam_add)
    li = float(lam_add if lam_int is None else lam_int)

    if mode == "u1":
        n_p = 1 + d1
    elif mode == "u2":
        n_p = 1 + d2
    elif mode == "add":
        n_p = 1 + d1 + d2
    elif mode == "bilinear":
        n_p = 1 + d1 + d2 + d1 * d2
    else:
        raise ValueError(mode)

    def obj_grad(th: np.ndarray):
        b = th[0]
        if mode == "u1":
            w1 = th[1:]
            eta = b + Z1 @ w1
            loss = float(np.sum(np.logaddexp(0.0, eta) - y * eta)) + 0.5 * la * float(np.dot(w1, w1))
            diff = expit(eta) - y
            g = np.empty_like(th)
            g[0] = float(np.sum(diff))
            g[1:] = Z1.T @ diff + la * w1
            return loss, g
        if mode == "u2":
            w2 = th[1:]
            eta = b + Z2 @ w2
            loss = float(np.sum(np.logaddexp(0.0, eta) - y * eta)) + 0.5 * la * float(np.dot(w2, w2))
            diff = expit(eta) - y
            g = np.empty_like(th)
            g[0] = float(np.sum(diff))
            g[1:] = Z2.T @ diff + la * w2
            return loss, g
        w1 = th[1:1 + d1]
        w2 = th[1 + d1:1 + d1 + d2]
        eta = b + Z1 @ w1 + Z2 @ w2
        pen = 0.5 * la * (float(np.dot(w1, w1)) + float(np.dot(w2, w2)))
        if mode == "bilinear":
            W = th[1 + d1 + d2:].reshape(d1, d2)
            eta = eta + np.sum(Z1 * (Z2 @ W.T), axis=1)
            pen += 0.5 * li * float(np.sum(W * W))
        loss = float(np.sum(np.logaddexp(0.0, eta) - y * eta)) + pen
        diff = expit(eta) - y
        g = np.empty_like(th)
        g[0] = float(np.sum(diff))
        g[1:1 + d1] = Z1.T @ diff + la * w1
        g[1 + d1:1 + d1 + d2] = Z2.T @ diff + la * w2
        if mode == "bilinear":
            g[1 + d1 + d2:] = ((Z1 * diff[:, None]).T @ Z2 + li * W).ravel()
        return loss, g

    th0 = np.zeros(n_p, dtype=np.float64)
    p0 = float(np.clip(y.mean(), 1e-6, 1.0 - 1e-6))
    th0[0] = math.log(p0 / (1.0 - p0))
    res = minimize(obj_grad, th0, jac=True, method="L-BFGS-B",
                   options={"maxiter": int(max_iter), "ftol": 1e-12, "gtol": 1e-7})
    b = float(res.x[0])
    w1 = res.x[1:1 + d1].copy() if mode in ("u1", "add", "bilinear") else np.zeros(d1)
    w2 = (res.x[1:1 + d2].copy() if mode == "u2"
          else res.x[1 + d1:1 + d1 + d2].copy() if mode in ("add", "bilinear")
          else np.zeros(d2))
    W = res.x[1 + d1 + d2:].reshape(d1, d2).copy() if mode == "bilinear" else np.zeros((d1, d2))
    sv = np.linalg.svd(W, compute_uv=False) if mode == "bilinear" else np.array([0.0])
    eff_rank = float((sv.sum() ** 2) / (np.sum(sv ** 2) + 1e-30)) if sv.sum() > 0 else 0.0
    return {
        "mode": mode, "b": b, "w1": w1, "w2": w2, "W": W,
        "lam_add": la, "lam_int": li,
        "success": bool(res.success), "nit": int(res.nit),
        "obj": float(res.fun), "max_grad": float(np.max(np.abs(res.jac))),
        "w_frob": float(np.linalg.norm(W)), "w_nuc": float(sv.sum()),
        "eff_rank_sv": eff_rank,
    }


def predict_bilinear_eta(fit: dict[str, Any], Z1: np.ndarray, Z2: np.ndarray) -> np.ndarray:
    eta = float(fit["b"]) + Z1 @ fit["w1"] + Z2 @ fit["w2"]
    W = fit.get("W")
    if W is not None and np.any(W):
        eta = eta + np.sum(Z1 * (Z2 @ W.T), axis=1)
    return np.column_stack([-0.5 * eta, 0.5 * eta])


def emap_exact_bilinear_params(fit: dict[str, Any], Z1_ev: np.ndarray, Z2_ev: np.ndarray,
                               Z1_ref: np.ndarray, Z2_ref: np.ndarray) -> np.ndarray:
    """Closed-form exact product-marginal EMAP for bilinear parameters (b, w1, w2, W)."""
    m1 = Z1_ref.mean(axis=0)
    m2 = Z2_ref.mean(axis=0)
    W = fit["W"]
    eta = (float(fit["b"]) + Z1_ev @ fit["w1"] + Z2_ev @ fit["w2"]
           + Z1_ev @ (W @ m2) + Z2_ev @ (W.T @ m1) - float(m1 @ W @ m2))
    return np.column_stack([-0.5 * eta, 0.5 * eta])


# ---------------------------------------------------------------------------
# Gradient-trained controls (float64 PyTorch): un-factorized & factorized
# ---------------------------------------------------------------------------

def fit_bilinear_grad_matched(
    Z1: np.ndarray, Z2: np.ndarray, y: np.ndarray, lam: float, *,
    V1: np.ndarray | None = None, V2: np.ndarray | None = None, vy: np.ndarray | None = None,
    init_seed: int = 42, lr: float = 3e-2, max_epochs: int = 400, patience: int = 40,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Un-factorized bilinear logistic trained with full-batch Adam on EXACT SAME objective as BILIN_FULL_CVX."""
    dev = torch.device("cpu") if device is None else device
    torch.manual_seed(int(init_seed))
    d1, d2 = Z1.shape[1], Z2.shape[1]
    tx1 = torch.as_tensor(Z1, dtype=torch.float64, device=dev)
    tx2 = torch.as_tensor(Z2, dtype=torch.float64, device=dev)
    ty = torch.as_tensor(y, dtype=torch.float64, device=dev)

    p0 = float(np.clip(y.mean(), 1e-6, 1.0 - 1e-6))
    b = nn.Parameter(torch.tensor(math.log(p0 / (1.0 - p0)), dtype=torch.float64, device=dev))
    w1 = nn.Parameter(torch.zeros(d1, dtype=torch.float64, device=dev))
    w2 = nn.Parameter(torch.zeros(d2, dtype=torch.float64, device=dev))
    W = nn.Parameter(torch.zeros((d1, d2), dtype=torch.float64, device=dev))
    opt = torch.optim.Adam([b, w1, w2, W], lr=float(lr))

    has_val = V1 is not None and V2 is not None and vy is not None
    if has_val:
        vx1 = torch.as_tensor(V1, dtype=torch.float64, device=dev)
        vx2 = torch.as_tensor(V2, dtype=torch.float64, device=dev)
        vyt = torch.as_tensor(vy, dtype=torch.float64, device=dev)

    best_v = float("inf"); best_ep = 0; best_st = None
    final_obj = None
    for ep in range(1, int(max_epochs) + 1):
        opt.zero_grad(set_to_none=True)
        eta = b + tx1 @ w1 + tx2 @ w2 + torch.sum(tx1 * (tx2 @ W.T), dim=1)
        bce = torch.sum(F.binary_cross_entropy_with_logits(eta, ty, reduction="none"))
        pen = 0.5 * float(lam) * (torch.sum(w1 * w1) + torch.sum(w2 * w2) + torch.sum(W * W))
        loss = bce + pen
        loss.backward()
        opt.step()
        final_obj = float(loss.detach().item())
        if has_val:
            with torch.no_grad():
                veta = b + vx1 @ w1 + vx2 @ w2 + torch.sum(vx1 * (vx2 @ W.T), dim=1)
                vn = float(F.binary_cross_entropy_with_logits(veta, vyt).item())
            if vn < best_v - 1e-12:
                best_v, best_ep = vn, ep
                best_st = (float(b.detach()), w1.detach().cpu().clone(), w2.detach().cpu().clone(), W.detach().cpu().clone())
            if ep - best_ep >= int(patience):
                break
    if has_val and best_st is not None:
        b_np, w1_np, w2_np, W_np = best_st[0], best_st[1].numpy(), best_st[2].numpy(), best_st[3].numpy()
    else:
        b_np = float(b.detach().cpu().item())
        w1_np = w1.detach().cpu().numpy()
        w2_np = w2.detach().cpu().numpy()
        W_np = W.detach().cpu().numpy()
    sv = np.linalg.svd(W_np, compute_uv=False)
    eff_rank = float((sv.sum() ** 2) / (np.sum(sv ** 2) + 1e-30)) if sv.sum() > 0 else 0.0
    return {
        "mode": "bilinear_grad", "b": b_np, "w1": w1_np, "w2": w2_np, "W": W_np,
        "lam": float(lam), "obj": final_obj, "best_epoch": best_ep if has_val else max_epochs,
        "best_val_nll": best_v if has_val else None,
        "w_frob": float(np.linalg.norm(W_np)), "w_nuc": float(sv.sum()), "eff_rank_sv": eff_rank,
    }


def fit_factorized_bilinear(
    Z1: np.ndarray, Z2: np.ndarray, y: np.ndarray, rank: int, lam: float, *,
    V1: np.ndarray | None = None, V2: np.ndarray | None = None, vy: np.ndarray | None = None,
    init_seed: int = 42, lr: float = 3e-2, max_epochs: int = 400, patience: int = 40,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Factorized bilinear W = U V^T with factor-norm penalty (lam/2)*(||U||_F^2 + ||V||_F^2).

    At global optimum over full rank, factor-norm penalty equals nuclear norm lam*||W||_*.
    """
    dev = torch.device("cpu") if device is None else device
    torch.manual_seed(int(init_seed))
    d1, d2 = Z1.shape[1], Z2.shape[1]
    r = int(rank)
    tx1 = torch.as_tensor(Z1, dtype=torch.float64, device=dev)
    tx2 = torch.as_tensor(Z2, dtype=torch.float64, device=dev)
    ty = torch.as_tensor(y, dtype=torch.float64, device=dev)

    p0 = float(np.clip(y.mean(), 1e-6, 1.0 - 1e-6))
    b = nn.Parameter(torch.tensor(math.log(p0 / (1.0 - p0)), dtype=torch.float64, device=dev))
    w1 = nn.Parameter(torch.zeros(d1, dtype=torch.float64, device=dev))
    w2 = nn.Parameter(torch.zeros(d2, dtype=torch.float64, device=dev))
    scale = 1.0 / math.sqrt(max(1, r) * max(d1, d2))
    U = nn.Parameter(torch.randn((d1, r), dtype=torch.float64, device=dev) * scale)
    V = nn.Parameter(torch.randn((d2, r), dtype=torch.float64, device=dev) * scale)
    opt = torch.optim.Adam([b, w1, w2, U, V], lr=float(lr))

    has_val = V1 is not None and V2 is not None and vy is not None
    if has_val:
        vx1 = torch.as_tensor(V1, dtype=torch.float64, device=dev)
        vx2 = torch.as_tensor(V2, dtype=torch.float64, device=dev)
        vyt = torch.as_tensor(vy, dtype=torch.float64, device=dev)

    best_v = float("inf"); best_ep = 0; best_st = None
    for ep in range(1, int(max_epochs) + 1):
        opt.zero_grad(set_to_none=True)
        inter = torch.sum((tx1 @ U) * (tx2 @ V), dim=1)
        eta = b + tx1 @ w1 + tx2 @ w2 + inter
        bce = torch.sum(F.binary_cross_entropy_with_logits(eta, ty, reduction="none"))
        pen = 0.5 * float(lam) * (torch.sum(w1 * w1) + torch.sum(w2 * w2) + torch.sum(U * U) + torch.sum(V * V))
        (bce + pen).backward()
        opt.step()
        if has_val:
            with torch.no_grad():
                veta = b + vx1 @ w1 + vx2 @ w2 + torch.sum((vx1 @ U) * (vx2 @ V), dim=1)
                vn = float(F.binary_cross_entropy_with_logits(veta, vyt).item())
            if vn < best_v - 1e-12:
                best_v, best_ep = vn, ep
                best_st = (float(b.detach()), w1.detach().cpu().clone(), w2.detach().cpu().clone(),
                           (U @ V.T).detach().cpu().clone())
            if ep - best_ep >= int(patience):
                break
    if has_val and best_st is not None:
        b_np, w1_np, w2_np, W_np = best_st[0], best_st[1].numpy(), best_st[2].numpy(), best_st[3].numpy()
    else:
        b_np = float(b.detach().cpu().item())
        w1_np = w1.detach().cpu().numpy()
        w2_np = w2.detach().cpu().numpy()
        W_np = (U @ V.T).detach().cpu().numpy()
    sv = np.linalg.svd(W_np, compute_uv=False)
    eff_rank = float((sv.sum() ** 2) / (np.sum(sv ** 2) + 1e-30)) if sv.sum() > 0 else 0.0
    return {
        "mode": f"factorized_r{r}", "rank": r, "b": b_np, "w1": w1_np, "w2": w2_np, "W": W_np,
        "lam": float(lam), "best_epoch": best_ep if has_val else max_epochs,
        "best_val_nll": best_v if has_val else None,
        "w_frob": float(np.linalg.norm(W_np)), "w_nuc": float(sv.sum()), "eff_rank_sv": eff_rank,
    }


# ---------------------------------------------------------------------------
# Expressive matched-encoder neural models (learned vs fixed encoder)
# ---------------------------------------------------------------------------

class Enc(nn.Module):
    def __init__(self, d: int, h: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, h), nn.LayerNorm(h), nn.GELU(),
            nn.Linear(h, h), nn.LayerNorm(h), nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _adapt_lrtf(fusion: nn.Module, device: torch.device) -> None:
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


class NeuralFusion(nn.Module):
    def __init__(self, arch: str, d: int = 32, h: int = 64, hf: int = 128,
                 lrtf_rank: int = 16, lrtf_out: int = 32, mif_out: int = 16,
                 freeze_encoders: bool = False, device: torch.device | None = None):
        super().__init__()
        self.arch = arch
        self.freeze_encoders = freeze_encoders
        self.enc1 = Enc(d, h)
        self.enc2 = Enc(d, h)
        if freeze_encoders:
            for p in self.enc1.parameters():
                p.requires_grad_(False)
            for p in self.enc2.parameters():
                p.requires_grad_(False)
        if arch == "NL_ADD":
            self.head1 = nn.Linear(h, 2)
            self.head2 = nn.Linear(h, 2)
        elif arch == "CONCAT":
            self.fuse = nn.Sequential(nn.Linear(2 * h, hf), nn.GELU(), nn.Linear(hf, hf), nn.GELU(), nn.Linear(hf, 2))
        elif arch == "RES":
            self.head1 = nn.Linear(h, 2)
            self.head2 = nn.Linear(h, 2)
            self.res = nn.Sequential(nn.Linear(2 * h, hf), nn.GELU(), nn.Linear(hf, hf), nn.GELU(), nn.Linear(hf, 2))
            nn.init.zeros_(self.res[-1].weight)
            nn.init.zeros_(self.res[-1].bias)
        elif arch == "LRTF":
            self.fusion = off.LowRankTensorFusion([h, h], lrtf_out, lrtf_rank, flatten=True)
            _adapt_lrtf(self.fusion, torch.device("cpu") if device is None else device)
            self.head = nn.Linear(lrtf_out, 2)
        elif arch == "MIF" or arch == "MIF_FIXED_ENC":
            self.fusion = off.MultiplicativeInteractions2Modal([h, h], mif_out, "matrix")
            self.head = nn.Linear(mif_out, 2)
        else:
            raise ValueError(arch)

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        h1 = self.enc1(z1)
        h2 = self.enc2(z2)
        if self.arch == "NL_ADD":
            return self.head1(h1) + self.head2(h2)
        if self.arch == "CONCAT":
            return self.fuse(torch.cat([h1, h2], dim=1))
        if self.arch == "RES":
            return self.head1(h1) + self.head2(h2) + self.res(torch.cat([h1, h2], dim=1))
        if self.arch in ("LRTF", "MIF", "MIF_FIXED_ENC"):
            return self.head(self.fusion([h1, h2]))
        raise ValueError(self.arch)


def emap_exact_torch(model: nn.Module, z1_eval: np.ndarray, z2_eval: np.ndarray,
                     z1_ref: np.ndarray, z2_ref: np.ndarray, device: torch.device,
                     max_pairs: int = 131072) -> np.ndarray:
    def uniq_w(arr: np.ndarray):
        U, inv, cnt = np.unique(np.asarray(arr, dtype=np.float32), axis=0,
                                return_inverse=True, return_counts=True)
        return U, inv.astype(np.int64), cnt.astype(np.float64) / float(cnt.sum())

    def fwd_c(a, b):
        eta = model(a, b)
        return eta - eta.mean(dim=-1, keepdim=True)

    U1e, inv1e, _ = uniq_w(z1_eval)
    U2e, inv2e, _ = uniq_w(z2_eval)
    U1r, _, w1r = uniq_w(z1_ref)
    U2r, _, w2r = uniq_w(z2_ref)
    model.eval()
    with torch.no_grad():
        z1e_t = torch.as_tensor(U1e, dtype=torch.float32, device=device)
        z2r_t = torch.as_tensor(U2r, dtype=torch.float32, device=device)
        w2r_t = torch.as_tensor(w2r, dtype=torch.float64, device=device)
        A, B = z1e_t.shape[0], z2r_t.shape[0]
        row_e = np.empty((A, 2), dtype=np.float64)
        step = max(1, max_pairs // max(1, B))
        for s in range(0, A, step):
            r = min(step, A - s)
            row_e[s:s + r] = torch.einsum(
                "rbk,b->rk",
                fwd_c(z1e_t[s:s + r].repeat_interleave(B, dim=0), z2r_t.repeat(r, 1)).reshape(r, B, 2).double(),
                w2r_t,
            ).cpu().numpy()
        z1r_t = torch.as_tensor(U1r, dtype=torch.float32, device=device)
        z2e_t = torch.as_tensor(U2e, dtype=torch.float32, device=device)
        w1r_t = torch.as_tensor(w1r, dtype=torch.float64, device=device)
        Ar, Be = z1r_t.shape[0], z2e_t.shape[0]
        col_e = np.empty((Be, 2), dtype=np.float64)
        step = max(1, max_pairs // max(1, Ar))
        for s in range(0, Be, step):
            r = min(step, Be - s)
            col_e[s:s + r] = torch.einsum(
                "rak,a->rk",
                fwd_c(z1r_t.repeat(r, 1), z2e_t[s:s + r].repeat_interleave(Ar, dim=0)).reshape(r, Ar, 2).double(),
                w1r_t,
            ).cpu().numpy()
        step = max(1, max_pairs // max(1, B))
        grand = np.zeros(2, dtype=np.float64)
        for s in range(0, Ar, step):
            r = min(step, Ar - s)
            rm = torch.einsum(
                "rbk,b->rk",
                fwd_c(z1r_t[s:s + r].repeat_interleave(B, dim=0), z2r_t.repeat(r, 1)).reshape(r, B, 2).double(),
                w2r_t,
            ).cpu().numpy()
            grand += (w1r[s:s + r, None] * rm).sum(axis=0)
    return row_e[inv1e] + col_e[inv2e] - grand[None, :]
