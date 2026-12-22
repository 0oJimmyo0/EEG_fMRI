#!/usr/bin/env python3
"""PB-N3C frozen temporal backbone (PyTorch float32)."""
from __future__ import annotations

import torch
import torch.nn as nn


class TemporalBackbone(nn.Module):
    """Task-specific temporal GRU backbone; not an exact official baseline reproduction."""

    def __init__(self, inertial_dim: int = 600, visual_dim: int = 2048, proj_dim: int = 128, hidden_dim: int = 128, num_classes: int = 19):
        super().__init__()
        self.inertial_dim = int(inertial_dim)
        self.visual_dim = int(visual_dim)
        self.proj_dim = int(proj_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_classes = int(num_classes)
        self.inertial_proj = nn.Sequential(
            nn.Linear(self.inertial_dim, self.proj_dim, bias=True),
            nn.ReLU(),
            nn.LayerNorm(self.proj_dim, eps=1e-5, elementwise_affine=True),
        )
        self.visual_proj = nn.Sequential(
            nn.Linear(self.visual_dim, self.proj_dim, bias=True),
            nn.ReLU(),
            nn.LayerNorm(self.proj_dim, eps=1e-5, elementwise_affine=True),
        )
        self.gru = nn.GRU(input_size=2 * self.proj_dim + 2, hidden_size=self.hidden_dim, num_layers=1, bias=True, batch_first=False)
        self.classifier = nn.Linear(self.hidden_dim, self.num_classes, bias=True)

    def project_visual_observed(self, visual: torch.Tensor, mask_bool: torch.Tensor) -> torch.Tensor:
        """Project only mask=1 rows; return zero embedding for mask=0 rows without reading payload."""
        # visual: (L, B, Dv) or (B, Dv); mask_bool same leading shape
        if visual.shape[:-1] != mask_bool.shape:
            raise ValueError("visual/mask leading shapes must match")
        out_shape = mask_bool.shape + (self.proj_dim,)
        out = torch.zeros(out_shape, dtype=visual.dtype if visual.is_floating_point() else torch.float32, device=visual.device)
        if bool(mask_bool.any()):
            # Advanced indexing only reads observed (mask=1) rows.
            out[mask_bool] = self.visual_proj(visual[mask_bool])
        return out

    def forward(
        self,
        inertial: torch.Tensor,
        visual: torch.Tensor,
        visual_mask: torch.Tensor,
        age: torch.Tensor,
        hidden: torch.Tensor | None = None,
        return_hidden_seq: bool = False,
    ):
        """inertial (L,B,600), visual (L,B,2048), mask (L,B) {0,1}, age (L,B) in rows/cap10."""
        if inertial.ndim != 3 or visual.ndim != 3 or visual_mask.ndim != 2 or age.ndim != 2:
            raise ValueError("expected inertial/visual (L,B,D), mask/age (L,B)")
        if inertial.shape[:2] != visual.shape[:2] or inertial.shape[:2] != visual_mask.shape or inertial.shape[:2] != age.shape:
            raise ValueError("sequence/batch shapes must match")
        mask_bool = visual_mask.to(torch.bool)
        emb_i = self.inertial_proj(inertial)
        emb_v = self.project_visual_observed(visual, mask_bool)
        mask_f = mask_bool.to(inertial.dtype).unsqueeze(-1)
        age_f = (age.to(inertial.dtype) / 10.0).unsqueeze(-1)
        gru_in = torch.cat([emb_i, emb_v, mask_f, age_f], dim=-1)
        out, h_n = self.gru(gru_in, hidden)
        logits = self.classifier(out)
        if return_hidden_seq:
            return logits, h_n, out
        return logits, h_n


def state_dict_cpu(model: nn.Module) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
