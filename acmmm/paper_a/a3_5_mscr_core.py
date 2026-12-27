"""A3-5 MSCR core (paper-derived adaptive implementation for controlled benchmark).

Reference semantics (verified against paper arXiv:2610.24395v2 Eq. 5-11,
Algorithm 1; official code chenxinyu991-collab/MSCR commit
bba18bae0090819062a30e8b9517f2a141ca41f5, class Bias_Infusion_MCR_FSR):

  L_task = CE(joint) + CE(unimodal_1) + CE(unimodal_2)   (weights 1/1/1)
  p_ref  = 0.5 * (p1 + p2)  [unimodal logits detached]
  s_i    = per-sample JSD(softmax(joint) || softmax(shuf_i))
  L_dom  = smoothmax_tau(s1, s2) = logsumexp([tau*s1, tau*s2]) / tau
  L_syn  = relu(margin + CE(joint, y) - CE(0.5*(u1+u2), y))
  g      = sigmoid(kappa * (min(CE(u1,y), CE(u2,y)) - gate_tau))  [detached]
  L_MSCR = mean(g * (lambda_dom * L_dom + lambda_syn * L_syn))
  total  = L_task + L_MSCR  during activation interval, else L_task.

Gradient routing (official semantics): in the MSCR branch, modality
representations and unimodal logits are detached; MSCR gradients update only
the fusion network (trunk + classification head). L_task trains all parameters.

Controlled-benchmark adaptations (frozen in A3_5_FROZEN_PROTOCOL.json):
  - Fusion network is the benchmark CONCAT fusion (LayerNorm z1,z2; 512->64->64
    GELU encoders; 128->64 GELU trunk; 64->3 cls head), with auxiliary unimodal
    linear heads q1,q2 (64->3) as in the paper's auxiliary predictors q1,q2.
  - Batch-modality permutation uses an independent torch.Generator so that
    minibatch order and initialization are identical across all arms.
  - Official released configs set fsr_use_gate=false / lambda_syn=0.05 while
    paper Table 6 uses the gated formulation with lambda_syn=0.03; this
    controlled adaptation uses paper Table 6 CREMA-D ResNet values
    (lambda_dom=0.02, lambda_syn=0.03, margin=0.05, tau_dom=10.0,
    gate_kappa=5.0, gate_tau=1.5) and freezes a multiplier grid in the protocol.
  - Activation epoch interval is adapted to the benchmark schedule
    ([1, 20] inclusive vs paper [10, 30] / released config [3, 12]) because
    this benchmark's early-stopped runs select epochs in 1..~5.
  - MCR (prior-work parent method) is excluded: our benchmark compares the
    MSCR regularizer itself against Vanilla CE controls (paper Appendix D
    "MSCR-only").
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class MSCRConfig:
    lambda_dom: float = 0.02
    lambda_syn: float = 0.03
    margin: float = 0.05
    tau_dom: float = 10.0
    use_gate: bool = True
    gate_kappa: float = 5.0
    gate_tau: float = 1.5
    num_samples: int = 6
    start_epoch: int = 1
    end_epoch: int = 20
    use_fsr: bool = True

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def js_divergence(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    """Official per-sample JSD (natural log, eps=1e-8 clamps)."""
    p = F.softmax(logits_p, dim=1)
    q = F.softmax(logits_q, dim=1)
    m = 0.5 * (p + q)
    eps = 1e-8
    p = torch.clamp(p, eps, 1.0)
    q = torch.clamp(q, eps, 1.0)
    m = torch.clamp(m, eps, 1.0)
    kl_pm = torch.sum(p * (torch.log(p) - torch.log(m)), dim=1)
    kl_qm = torch.sum(q * (torch.log(q) - torch.log(m)), dim=1)
    return 0.5 * (kl_pm + kl_qm)


def mscr_terms_from_logits(
    joint_logits: torch.Tensor,
    shufa_logits: torch.Tensor,
    shufv_logits: torch.Tensor,
    u1_logits: torch.Tensor,
    u2_logits: torch.Tensor,
    labels: torch.Tensor,
    cfg: MSCRConfig,
) -> dict[str, torch.Tensor]:
    """exact primitive matching official get_fsr_losses."""
    c_logits = u1_logits.detach()
    g_logits = u2_logits.detach()
    labels = labels.long()
    s1 = js_divergence(joint_logits, shufa_logits)
    s2 = js_divergence(joint_logits, shufv_logits)
    dom_raw = torch.logsumexp(torch.stack([cfg.tau_dom * s1, cfg.tau_dom * s2], dim=0), dim=0) / cfg.tau_dom
    ref_logits = 0.5 * (c_logits + g_logits)
    l12 = F.cross_entropy(joint_logits, labels, reduction="none")
    lref = F.cross_entropy(ref_logits, labels, reduction="none")
    if cfg.use_gate:
        lc = F.cross_entropy(c_logits, labels, reduction="none")
        lg = F.cross_entropy(g_logits, labels, reduction="none")
        gate = torch.sigmoid(cfg.gate_kappa * (torch.minimum(lc, lg) - cfg.gate_tau))
    else:
        gate = torch.ones_like(l12)
    gate = gate.detach()
    syn_raw = F.relu(cfg.margin + l12 - lref)
    return {
        "fsr_dom": (gate * dom_raw).mean(),
        "fsr_syn": (gate * syn_raw).mean(),
        "fsr_s1": s1.mean(),
        "fsr_s2": s2.mean(),
        "fsr_l12": l12.mean(),
        "fsr_lref": lref.mean(),
        "fsr_gate": gate.mean(),
    }


def mscr_terms_permuted(
    z1_det: torch.Tensor,
    z2_det: torch.Tensor,
    u1_logits: torch.Tensor,
    u2_logits: torch.Tensor,
    labels: torch.Tensor,
    fuse_fn,
    cfg: MSCRConfig,
    perm_gen: torch.Generator,
) -> dict[str, torch.Tensor]:
    """Average per-permutation MSCR terms over num_samples batch permutations.

    Equivalent to official shuffle_data concatenation of `num_samples` random
    permutations with normal features unshuffled, but without materializing the
    repeated joint copies.
    """
    n = z1_det.shape[0]
    joint_d = fuse_fn(z1_det, z2_det)
    acc: dict[str, torch.Tensor] = {}
    for _ in range(int(cfg.num_samples)):
        perm = torch.randperm(n, generator=perm_gen, device=z1_det.device)
        shufa = fuse_fn(z1_det[perm], z2_det)
        shufv = fuse_fn(z1_det, z2_det[perm])
        terms = mscr_terms_from_logits(joint_d, shufa, shufv, u1_logits, u2_logits, labels, cfg)
        for k, v in terms.items():
            acc[k] = v if k not in acc else acc[k] + v
    return {k: v / float(int(cfg.num_samples)) for k, v in acc.items()}


def is_fsr_active(epoch: int, cfg: MSCRConfig) -> bool:
    return bool(cfg.use_fsr and (cfg.start_epoch <= int(epoch) <= cfg.end_epoch))


class MSCRModel(nn.Module):
    """Matched architecture: two modality encoders, CONCAT fusion, two unimodal heads."""

    def __init__(self, d_in: int = 512, h: int = 64, n_cls: int = 3, dropout: float = 0.0):
        super().__init__()
        def enc():
            return nn.Sequential(nn.Linear(d_in, h), nn.GELU(), nn.Linear(h, h), nn.GELU())
        self.e1 = enc()
        self.e2 = enc()
        self.q1 = nn.Linear(h, n_cls)
        self.q2 = nn.Linear(h, n_cls)
        self.trunk = nn.Sequential(nn.Linear(2 * h, h), nn.GELU())
        self.cls_head = nn.Linear(h, n_cls)
        self.h = h
        if dropout > 0:
            self.drop = nn.Dropout(dropout)
        else:
            self.drop = nn.Identity()

    def encode(self, x1: torch.Tensor, x2: torch.Tensor):
        z1 = F.layer_norm(self.e1(x1), (self.h,))
        z2 = F.layer_norm(self.e2(x2), (self.h,))
        return z1, z2

    def unimodal_logits(self, z1: torch.Tensor, z2: torch.Tensor):
        return self.q1(z1), self.q2(z2)

    def fuse(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        feat = self.trunk(torch.cat([z1, z2], dim=-1))
        feat = self.drop(feat)
        return self.cls_head(feat)

    def forward_components(self, x1: torch.Tensor, x2: torch.Tensor):
        z1, z2 = self.encode(x1, x2)
        u1, u2 = self.unimodal_logits(z1, z2)
        joint = self.fuse(z1, z2)
        return joint, u1, u2, z1, z2

    def forward_logits(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """Inference: joint prediction only (no FSR, no gate)."""
        z1, z2 = self.encode(x1, x2)
        return self.fuse(z1, z2)

    def task_loss(self, joint, u1, u2, y, weights=(1.0, 1.0, 1.0)) -> torch.Tensor:
        wj, w1, w2 = weights
        return (wj * F.cross_entropy(joint, y)
                + w1 * F.cross_entropy(u1, y)
                + w2 * F.cross_entropy(u2, y))

    def training_loss(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        y: torch.Tensor,
        epoch: int,
        penalty_scale: float,
        cfg: MSCRConfig,
        perm_gen: torch.Generator,
        task_weights=(1.0, 1.0, 1.0),
        return_parts: bool = False,
    ):
        joint, u1, u2, z1, z2 = self.forward_components(x1, x2)
        task = self.task_loss(joint, u1, u2, y, task_weights)
        lam_dom = float(cfg.lambda_dom) * float(penalty_scale)
        lam_syn = float(cfg.lambda_syn) * float(penalty_scale)
        active = is_fsr_active(epoch, cfg) and (lam_dom != 0.0 or lam_syn != 0.0)
        if active:
            # FSR branch: detached representations -> gradients only to fusion params.
            z1d, z2d = z1.detach(), z2.detach()
            # Defensive detach of unimodal logits for reference/gate (official does both).
            terms = mscr_terms_permuted(z1d, z2d, u1.detach(), u2.detach(), y, self.fuse, cfg, perm_gen)
            fsr_total = lam_dom * terms["fsr_dom"] + lam_syn * terms["fsr_syn"]
            total = task + fsr_total
        else:
            zero = task.new_zeros(())
            terms = {
                "fsr_dom": zero, "fsr_syn": zero, "fsr_s1": zero, "fsr_s2": zero,
                "fsr_l12": zero, "fsr_lref": zero, "fsr_gate": zero,
            }
            fsr_total = zero
            total = task
        if return_parts:
            return total, {
                "task": task.detach(),
                "fsr_total": fsr_total.detach(),
                "fsr_active": torch.tensor(1.0 if active else 0.0),
                **{k: v.detach() for k, v in terms.items()},
            }
        return total


def build_mscr_model(d_in: int = 512, h: int = 64, n_cls: int = 3, dropout: float = 0.0) -> MSCRModel:
    return MSCRModel(d_in=d_in, h=h, n_cls=n_cls, dropout=dropout)
