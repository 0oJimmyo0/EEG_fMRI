#!/usr/bin/env python3
"""CMJ-0B block-online stream evaluation engine for Source-Only, BN-Adapt and Tent-PU."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import List, Sequence

import numpy as np
import torch

import tta
from cmj0b_access import protocol
from model import CMJ0BModel

BLOCK_SIZE = 16
MODALITY_SLICE = {"EEG": (0, 4), "EOG": (4, 6), "EMG": (6, 7), "ECG": (7, 8)}
CORRUPTION_CONDITIONS = [
    "EEG_dropout", "EOG_dropout", "EMG_dropout", "ECG_dropout",
    "EEG_noise", "EOG_noise", "EMG_noise", "ECG_noise",
]
STREAMS = ["clean_shuffled", "clean_chronological"] + CORRUPTION_CONDITIONS
METHODS = ["source_only", "bn_adapt", "tent_pu"]


def sha_seed(label: str) -> int:
    return int.from_bytes(hashlib.sha256(label.encode("utf-8")).digest()[:8], "little")


def shuffle_permutation(subject_id: str, n_epochs: int) -> np.ndarray:
    seed = sha_seed(f"cmj0b_shuffle_v1|{subject_id}")
    return np.random.Generator(np.random.PCG64(seed)).permutation(np.arange(n_epochs, dtype=np.int64))


def chronological_indices(n_epochs: int) -> np.ndarray:
    return np.arange(n_epochs, dtype=np.int64)


def make_blocks(indices: np.ndarray, block_size: int = BLOCK_SIZE) -> List[np.ndarray]:
    return [indices[i:i + block_size].copy() for i in range(0, len(indices), block_size)]


def apply_corruption(clean_gpu: torch.Tensor, subject_id: str, condition: str, device) -> torch.Tensor:
    modality, op = condition.split("_", 1)
    s, e = MODALITY_SLICE[modality]
    if op == "dropout":
        out = clean_gpu.clone()
        out[:, s:e, :] = 0.0
        return out
    if op == "noise":
        n, _, l = clean_gpu.shape
        seed = sha_seed(f"cmj0b_noise_v1|{subject_id}|{modality}")
        rng = np.random.Generator(np.random.PCG64(seed))
        noise = rng.standard_normal((n, e - s, l), dtype=np.float32) * 3.0
        noise_t = torch.from_numpy(noise).to(device=device, dtype=clean_gpu.dtype)
        out = clean_gpu.clone()
        out[:, s:e, :] = torch.clamp(out[:, s:e, :] + noise_t, -20.0, 20.0)
        return out
    raise ValueError(f"unknown condition {condition}")


def _block_tensor(signals_gpu: torch.Tensor, block_indices: np.ndarray, device) -> torch.Tensor:
    idx = torch.as_tensor(block_indices, dtype=torch.long, device=device)
    return signals_gpu[idx]


def make_tent_fresh(source_state: dict, lr: float, device):
    m = CMJ0BModel()
    m.load_state_dict(source_state, strict=True)
    m = m.to(device)
    tta.configure_tent_bn1d(m)
    params, _ = tta.collect_bn1d_params(m)
    opt = torch.optim.Adam(params, lr=float(lr), betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    return m, opt


def compute_bn_affine_displacement(model, source_state: dict) -> float:
    _, names = tta.collect_bn1d_params(model)
    params = dict(model.named_parameters())
    total_sq = 0.0
    for name in names:
        diff = params[name].detach().cpu() - source_state[name].detach().cpu()
        total_sq += float((diff * diff).sum().item())
    return float(math.sqrt(total_sq))


def predict_static(signals_gpu: torch.Tensor, blocks: Sequence[np.ndarray], mode: str,
                   source_state: dict, device) -> torch.Tensor:
    """Source-Only or stateless BN-Adapt: reset from source at subject/regime boundary, no updates."""
    m, _ = tta.make_method_model(CMJ0BModel, source_state, "source" if mode == "source_only" else "bn_adapt", device)
    n = int(signals_gpu.shape[0])
    out = torch.empty((n, 5), dtype=torch.float32, device=device)
    with torch.no_grad():
        for blk in blocks:
            xb = _block_tensor(signals_gpu, blk, device)
            logits = tta.model_logits(m, xb)
            out[torch.as_tensor(blk, dtype=torch.long, device=device)] = logits.float()
    return out


def predict_tent_pu(signals_gpu: torch.Tensor, blocks: Sequence[np.ndarray], source_state: dict,
                    lr: float, steps: int, device):
    """Tent-PU: score first pre-update logits per block, K updates per block, carry state across blocks."""
    m, opt = make_tent_fresh(source_state, lr, device)
    n = int(signals_gpu.shape[0])
    out = torch.empty((n, 5), dtype=torch.float32, device=device)
    losses_all = []
    for blk in blocks:
        xb = _block_tensor(signals_gpu, blk, device)
        score_logits, losses = tta.tent_pu_block(m, opt, xb, steps=int(steps))
        out[torch.as_tensor(blk, dtype=torch.long, device=device)] = score_logits.float()
        losses_all.extend(losses)
    disp = compute_bn_affine_displacement(m, source_state)
    return out, disp, losses_all


def evaluate_subject_stream(signals_gpu: torch.Tensor, blocks: Sequence[np.ndarray], method: str,
                            source_state: dict, device, tent_lr: float | None = None,
                            tent_steps: int | None = None):
    if method == "source_only":
        logits = predict_static(signals_gpu, blocks, "source_only", source_state, device)
        return logits, 0.0, []
    if method == "bn_adapt":
        logits = predict_static(signals_gpu, blocks, "bn_adapt", source_state, device)
        return logits, 0.0, []
    if method == "tent_pu":
        if tent_lr is None or tent_steps is None:
            raise ValueError("tent config required")
        return predict_tent_pu(signals_gpu, blocks, source_state, tent_lr, tent_steps, device)
    raise ValueError(f"unknown method {method}")
