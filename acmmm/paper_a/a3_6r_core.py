"""A3-6R recovery-arm loss definitions (bounded sensitivity analysis).

Reuses the verified A3-5 MSCR core (official parity) and adds:
  - MSCR_UNGATED / MSCR_RELEASED / MSCR_EXT configs
  - fusion-only detached-feature logit-L2 penalty (active epochs or all epochs)
  - active/inactive schedule helpers
No historical script or artifact is modified.
"""
from __future__ import annotations

import sys
import os
from dataclasses import asdict
from typing import Any

import torch
from torch.nn import functional as F

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(WORKTREE, "acmmm/paper_a") not in sys.path:
    sys.path.insert(0, os.path.join(WORKTREE, "acmmm/paper_a"))
from a3_5_mscr_core import MSCRConfig, MSCRModel, build_mscr_model, mscr_terms_permuted, mscr_terms_from_logits, is_fsr_active  # noqa: E402

ARM_CONFIGS: dict[str, MSCRConfig] = {
    "MSCR_UNGATED": MSCRConfig(lambda_dom=0.02, lambda_syn=0.03, margin=0.05, tau_dom=10.0,
                               use_gate=False, gate_kappa=5.0, gate_tau=1.5, num_samples=6,
                               start_epoch=1, end_epoch=20, use_fsr=True),
    "MSCR_RELEASED": MSCRConfig(lambda_dom=0.02, lambda_syn=0.05, margin=0.05, tau_dom=10.0,
                                use_gate=False, gate_kappa=5.0, gate_tau=1.2, num_samples=6,
                                start_epoch=3, end_epoch=12, use_fsr=True),
    "MSCR_EXT": MSCRConfig(lambda_dom=0.02, lambda_syn=0.03, margin=0.05, tau_dom=10.0,
                           use_gate=True, gate_kappa=5.0, gate_tau=1.5, num_samples=6,
                           start_epoch=1, end_epoch=20, use_fsr=True),
    "MSCR_FULL": MSCRConfig(lambda_dom=0.02, lambda_syn=0.03, margin=0.05, tau_dom=10.0,
                            use_gate=True, gate_kappa=5.0, gate_tau=1.5, num_samples=6,
                            start_epoch=1, end_epoch=20, use_fsr=True),
}
PENALTY_GRIDS = {
    "MSCR_UNGATED": [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0],
    "MSCR_RELEASED": [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0],
    "MSCR_EXT": [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0],
    "L2_FUSION_EP": [1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0],
    "L2_FUSION_ALL": [1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0],
}


def fusion_l2_penalty(model: MSCRModel, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    """Fusion-only L2 penalty: detached representations -> fusion trunk/head only."""
    joint_d = model.fuse(z1.detach(), z2.detach())
    return 0.5 * torch.sum(joint_d ** 2, dim=1).mean()


def intact_l2_penalty(joint: torch.Tensor) -> torch.Tensor:
    """Historical intact logit-L2 penalty on task-graph joint logits."""
    return 0.5 * torch.sum(joint ** 2, dim=1).mean()


def l2_active(arm: str, epoch: int) -> bool:
    if arm == "L2_FUSION_EP":
        return 1 <= int(epoch) <= 20
    if arm == "L2_FUSION_ALL":
        return True
    return False


def arm_loss_components(
    model: MSCRModel, x1: torch.Tensor, x2: torch.Tensor, y: torch.Tensor,
    epoch: int, arm: str, pen: float, shuffle_gen: torch.Generator | None = None,
):
    """Return (total_loss, parts dict) for a recovery/control arm."""
    joint, u1, u2, z1, z2 = model.forward_components(x1, x2)
    task = model.task_loss(joint, u1, u2, y)
    parts: dict[str, Any] = {"task": task, "fsr_total": task.new_zeros(())}
    if arm == "VANILLA":
        return task, parts
    if arm == "INTACT_L2":
        pen_t = float(pen) * intact_l2_penalty(joint)
        parts["fsr_total"] = pen_t
        return task + pen_t, parts
    if arm in ("L2_FUSION_EP", "L2_FUSION_ALL"):
        if l2_active(arm, epoch) and float(pen) != 0.0:
            pen_t = float(pen) * fusion_l2_penalty(model, z1, z2)
            parts["fsr_total"] = pen_t
            return task + pen_t, parts
        return task, parts
    if arm in ARM_CONFIGS:
        cfg = ARM_CONFIGS[arm]
        lam_dom = float(cfg.lambda_dom) * float(pen)
        lam_syn = float(cfg.lambda_syn) * float(pen)
        active = bool(cfg.use_fsr and (cfg.start_epoch <= int(epoch) <= cfg.end_epoch)
                      and (lam_dom != 0.0 or lam_syn != 0.0))
        if active:
            assert shuffle_gen is not None
            terms = mscr_terms_permuted(z1.detach(), z2.detach(), u1.detach(), u2.detach(),
                                        y, model.fuse, cfg, shuffle_gen)
            fsr = lam_dom * terms["fsr_dom"] + lam_syn * terms["fsr_syn"]
            parts.update({"fsr_total": fsr, "terms": terms})
            return task + fsr, parts
        return task, parts
    raise ValueError(f"unknown arm {arm}")
