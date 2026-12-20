#!/usr/bin/env python3
"""CMJ-0B conventional TTA: Source-Only, stateless BN-Adapt, Tent-PU (BN1d-compatible)."""
from __future__ import annotations

import copy
from typing import Optional

import torch
import torch.nn as nn


def model_logits(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Return logits for production CMJ0BModel tuple output or plain-logit test models."""
    if hasattr(model, "split_inputs"):
        out = model(*model.split_inputs(x))
    else:
        out = model(x)
    if isinstance(out, tuple):
        return out[0]
    return out


@torch.jit.script
def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    """Pinned Tent entropy: -(x.softmax(1) * x.log_softmax(1)).sum(1)."""
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)


def configure_source_only(model: nn.Module) -> nn.Module:
    model.eval()
    model.requires_grad_(False)
    return model


def configure_bn_adapt(model: nn.Module) -> nn.Module:
    """Stateless target-block BN-Adapt: frozen params, BN1d current-block stats only, no running carryover."""
    model.train()
    model.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.track_running_stats = False
            m.running_mean = None
            m.running_var = None
    return model


def configure_tent_bn1d(model: nn.Module) -> nn.Module:
    """BN1d compatibility mapping of pinned Tent configure_model: BN affine only, forced batch stats."""
    model.train()
    model.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.requires_grad_(True)
            m.track_running_stats = False
            m.running_mean = None
            m.running_var = None
    return model


def collect_bn1d_params(model: nn.Module):
    params = []
    names = []
    for nm, m in model.named_modules():
        if isinstance(m, nn.BatchNorm1d):
            for np_name, p in m.named_parameters():
                if np_name in ("weight", "bias"):
                    params.append(p)
                    names.append(f"{nm}.{np_name}")
    return params, names


def count_adaptable_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def load_state_compatible(model: nn.Module, source_state: dict) -> nn.Module:
    """Load source state into a model whose BN track_running_stats may already be disabled.

    BN running buffers are intentionally absent when track_running_stats=False; all parameter/affine
    keys present in the target model are loaded strictly.
    """
    target_keys = set(model.state_dict().keys())
    filtered = {k: v for k, v in source_state.items() if k in target_keys}
    model.load_state_dict(filtered, strict=True)
    return model


def configure_tent_with_optimizer(model: nn.Module, source_state: dict, lr: float, device=None) -> tuple[nn.Module, torch.optim.Optimizer]:
    """Reload source state, apply BN1d Tent configuration, and create fresh Adam optimizer."""
    load_state_compatible(model, source_state)
    if device is not None:
        model.to(device)
    configure_tent_bn1d(model)
    params, _ = collect_bn1d_params(model)
    opt = torch.optim.Adam(params, lr=float(lr), betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    return model, opt


def make_method_model(model_factory, source_state: dict, mode: str, device=None):
    """Create a fresh model, strictly load full source state (including BN running buffers), and configure method."""
    m = model_factory()
    m.load_state_dict(source_state, strict=True)
    if device is not None:
        m = m.to(device)
    if mode == "source":
        return configure_source_only(m), None
    if mode == "bn_adapt":
        return configure_bn_adapt(m), None
    if mode == "tent":
        return configure_tent_bn1d(m), None
    raise ValueError(f"unknown mode {mode}")


def reset_model_to_source(model: nn.Module, source_state: dict, mode: str) -> nn.Module:
    """Reset an unconfigured model to full source state and configure requested method.

    For a model whose BN running buffers were disabled by Tent/BN-Adapt configuration, callers must
    construct a fresh model via make_method_model to restore source BN running statistics correctly.
    """
    if any(isinstance(m, nn.BatchNorm1d) and not m.track_running_stats for m in model.modules()):
        raise RuntimeError("fresh model required to restore source BN running buffers after BN configuration disabled")
    model.load_state_dict(source_state, strict=True)
    if mode == "source":
        return configure_source_only(model)
    if mode == "bn_adapt":
        return configure_bn_adapt(model)
    if mode == "tent":
        return configure_tent_bn1d(model)
    raise ValueError(f"unknown mode {mode}")


def tent_official_bn1d_forward(model: nn.Module, optimizer: torch.optim.Optimizer, x: torch.Tensor,
                               steps: int = 1, forward_fn=model_logits) -> torch.Tensor:
    """BN1d-compatible mirror of pinned official Tent.forward/forward_and_adapt loop.

    Returns logits from the LAST step's pre-update forward (official Tent return behavior).
    """
    outputs = None
    for _ in range(int(steps)):
        outputs = forward_fn(model, x)
        loss = softmax_entropy(outputs).mean(0)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    return outputs


def tent_pu_block(model: nn.Module, optimizer: torch.optim.Optimizer, x: torch.Tensor,
                  steps: int = 1, forward_fn=model_logits) -> tuple[torch.Tensor, list[float]]:
    """Tent-PU controlled pre-update variant for one block.

    Scores detached logits from the FIRST forward of the block before any current-block update;
    then performs K entropy-minimization updates on that block, carrying affine/optimizer state.
    For K=1 the scored logits match official Tent; for K>1 they differ from official final-forward.
    """
    first_logits = forward_fn(model, x)
    score_logits = first_logits.detach()
    losses = []
    cur_logits = first_logits
    for k in range(int(steps)):
        if k > 0:
            cur_logits = forward_fn(model, x)
        loss = softmax_entropy(cur_logits).mean(0)
        losses.append(float(loss.detach().cpu()))
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    return score_logits, losses
