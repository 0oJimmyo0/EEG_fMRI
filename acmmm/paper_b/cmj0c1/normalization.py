#!/usr/bin/env python3
"""CMJ-0C1 normalization/entropy candidate implementations (validation-only protocol).

Candidates C0-C5 vary BN1d normalization statistics and BN-affine entropy updates:
- frozen source statistics: source BN running_mean/running_var (normalized eval semantics)
- current block statistics: per-block batch moments over BN1d axes (0,2), population variance
- source-target mixture statistics: protocol convex-combination moment formula with detached stats
- entropy updates: K=1 pre-update scoring, Adam on BN1d affine weight/bias only, fresh per subject/stream

C3 (current block + entropy updates) is the BN1d-compatible CMJ-0B Tent-PU semantics.
C2/C4/C5 are explicitly NOT official Tent: C2 freezes source BN statistics while updating affine
parameters; C4/C5 use detached mixture statistics with source-target moment interpolation.
"""
from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_CMJ0B = Path(__file__).resolve().parent.parent / "cmj0b"
if str(_CMJ0B) not in sys.path:
    sys.path.insert(0, str(_CMJ0B))
import tta as cmj0b_tta  # noqa: E402
from model import CMJ0BModel  # noqa: E402

SEEDS = [2027, 2028, 2029]
# Selected CMJ-0B per-seed Tent-PU LRs; K=1 is frozen for all entropy-update candidates.
SELECTED_LRS = {2027: 0.0001, 2028: 0.0001, 2029: 0.0003}
TENT_STEPS = 1
BLOCK_SIZE = 16
SECONDARY_BLOCK_SIZES = [4, 64]
MAIN_STREAMS = ["clean_shuffled", "clean_chronological", "EEG_dropout", "EEG_noise"]
CORRUPTION_STREAMS = ["EEG_dropout", "EEG_noise"]
MIX_ALPHAS = [0.1, 0.25, 0.5]

# Candidate IDs are explicit and ordered; C4/C5 each instantiate all three frozen alphas.
CANDIDATES: List[Dict] = [
    {"id": "C0", "family": "C0", "bn_stats": "source", "entropy_updates": False, "alpha": None},
    {"id": "C1", "family": "C1", "bn_stats": "block", "entropy_updates": False, "alpha": None},
    {"id": "C2", "family": "C2", "bn_stats": "source", "entropy_updates": True, "alpha": None},
    {"id": "C3", "family": "C3", "bn_stats": "block", "entropy_updates": True, "alpha": None},
]
for _a in MIX_ALPHAS:
    _tag = f"{_a:g}".replace(".", "p")
    CANDIDATES.append({"id": f"C4_a{_tag}", "family": "C4", "bn_stats": "mixture",
                       "entropy_updates": False, "alpha": float(_a)})
for _a in MIX_ALPHAS:
    _tag = f"{_a:g}".replace(".", "p")
    CANDIDATES.append({"id": f"C5_a{_tag}", "family": "C5", "bn_stats": "mixture",
                       "entropy_updates": True, "alpha": float(_a)})
CANDIDATE_IDS = [c["id"] for c in CANDIDATES]
CANDIDATE_BY_ID = {c["id"]: c for c in CANDIDATES}
SECONDARY_CANDIDATE_IDS = ["C0", "C1", "C3"]
SECONDARY_STREAMS = ["clean_shuffled", "clean_chronological"]

# Mapping labels aligned with CMJ-0B stream_engine module slices.
MODALITY_SLICE = {"EEG": (0, 4), "EOG": (4, 6), "EMG": (6, 7), "ECG": (7, 8)}


def sha_seed(label: str) -> int:
    return int.from_bytes(hashlib.sha256(label.encode("utf-8")).digest()[:8], "little")


def shuffle_permutation(subject_id: str, n_epochs: int) -> np.ndarray:
    """CMJ-0B shuffle seed law (phase label unchanged for paired validation comparability)."""
    seed = sha_seed(f"cmj0b_shuffle_v1|{subject_id}")
    return np.random.Generator(np.random.PCG64(seed)).permutation(np.arange(n_epochs, dtype=np.int64))


def chronological_indices(n_epochs: int) -> np.ndarray:
    return np.arange(n_epochs, dtype=np.int64)


def make_blocks(indices: np.ndarray, block_size: int = BLOCK_SIZE) -> List[np.ndarray]:
    return [indices[i:i + block_size].copy() for i in range(0, len(indices), block_size)]


def apply_corruption(clean_gpu: torch.Tensor, subject_id: str, condition: str, device) -> torch.Tensor:
    """Exact CMJ-0B corruption operator/seed law/severity (dropout=0; noise sigma=3 clipped [-20,20])."""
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


def mixture_stats(mu_source: torch.Tensor, var_source: torch.Tensor,
                  mu_block: torch.Tensor, var_block: torch.Tensor, alpha: float):
    """Protocol convex-combination BN1d mixture moments (population variances; detached).

    mu  = (1-alpha)*mu_source + alpha*mu_block
    var = (1-alpha)*var_source + alpha*var_block + alpha*(1-alpha)*(mu_source-mu_block)^2
    """
    a = float(alpha)
    mu = (1.0 - a) * mu_source + a * mu_block
    var = ((1.0 - a) * var_source + a * var_block
           + a * (1.0 - a) * (mu_source - mu_block) ** 2)
    return mu, var


class LayerwiseBNDiagnostics:
    """Passive per-layer summaries of effective BN statistics relative to source stats."""

    def __init__(self, n_layers: int):
        self.n_layers = int(n_layers)
        self.sum_std_mu_shift = None
        self.sum_var_ratio = None
        self.count = 0

    def add(self, layer_idx: int, shift_scalar: torch.Tensor, ratio_scalar: torch.Tensor):
        if self.sum_std_mu_shift is None:
            self.sum_std_mu_shift = torch.zeros(self.n_layers, dtype=torch.float32, device=shift_scalar.device)
            self.sum_var_ratio = torch.zeros(self.n_layers, dtype=torch.float32, device=ratio_scalar.device)
        self.sum_std_mu_shift[layer_idx] += shift_scalar.detach().to(torch.float32)
        self.sum_var_ratio[layer_idx] += ratio_scalar.detach().to(torch.float32)

    def end_forward(self):
        self.count += 1

    def finalize(self):
        if self.sum_std_mu_shift is None or self.count == 0:
            raise RuntimeError("diagnostics collector has no recorded forwards")
        mu = (self.sum_std_mu_shift / float(self.count)).detach().cpu().numpy().astype(np.float32)
        var = (self.sum_var_ratio / float(self.count)).detach().cpu().numpy().astype(np.float32)
        return {"std_abs_mu_shift": mu, "var_ratio": var, "count": int(self.count)}


class CMJ0C1BatchNorm1d(nn.BatchNorm1d):
    """Drop-in BatchNorm1d with candidate-controlled, source-preserving statistics."""

    def __init__(self, reference: nn.BatchNorm1d, bn_stats: str, alpha: float | None,
                 layer_idx: int, layer_name: str, collector: LayerwiseBNDiagnostics | None = None):
        super().__init__(reference.num_features, eps=reference.eps, momentum=reference.momentum,
                         affine=reference.affine, track_running_stats=True)
        self.load_state_dict(reference.state_dict(), strict=True)
        # reference may already reside on GPU after the parent model was moved; preserve device placement.
        ref_device = reference.weight.device if reference.weight is not None else reference.running_mean.device
        self.to(ref_device)
        if bn_stats not in ("source", "block", "mixture"):
            raise ValueError(f"unknown bn_stats {bn_stats}")
        self.cmj_stats_mode = bn_stats
        self.cmj_alpha = None if alpha is None else float(alpha)
        self.cmj_layer_idx = int(layer_idx)
        self.cmj_layer_name = layer_name
        self.cmj_collector = collector

    def _record(self, mu_eff: torch.Tensor, var_eff: torch.Tensor):
        col = self.cmj_collector
        if col is None:
            return
        with torch.no_grad():
            src_mu = self.running_mean.detach()
            src_var = self.running_var.detach()
            shift = ((mu_eff.detach() - src_mu).abs() / torch.sqrt(src_var + self.eps)).mean()
            ratio = ((var_eff.detach() + self.eps) / (src_var + self.eps)).mean()
            col.add(self.cmj_layer_idx, shift, ratio)

    def _block_moments(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.dim() != 3:
            raise RuntimeError(f"expected BN1d input (B,C,L), got {tuple(x.shape)}")
        xd = x.detach()
        mu_b = xd.mean(dim=(0, 2))
        var_b = xd.var(dim=(0, 2), unbiased=False)
        return mu_b, var_b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mode = self.cmj_stats_mode
        if mode == "source":
            mu_s = self.running_mean.detach()
            var_s = self.running_var.detach()
            if self.cmj_collector is not None:
                self._record(mu_s, var_s)
            return F.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias,
                                False, 0.0, self.eps)
        if mode == "block":
            if self.cmj_collector is not None:
                with torch.no_grad():
                    mu_b, var_b = self._block_moments(x)
                    self._record(mu_b, var_b)
            # Native PyTorch training BN with no running buffers (forced current-block batch stats).
            return F.batch_norm(x, None, None, self.weight, self.bias, True, 0.0, self.eps)
        # mixture
        if not (0.0 <= self.cmj_alpha <= 1.0):
            raise ValueError("mixture alpha must lie in [0,1]")
        mu_b, var_b = self._block_moments(x)
        with torch.no_grad():
            mu_s = self.running_mean.detach()
            var_s = self.running_var.detach()
            mu_mix, var_mix = mixture_stats(mu_s, var_s, mu_b, var_b, self.cmj_alpha)
            self._record(mu_mix, var_mix)
        # Exact mathematically equivalent endpoints for forward-equivalence fixtures.
        if self.cmj_alpha == 0.0:
            return F.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias,
                                False, 0.0, self.eps)
        if self.cmj_alpha == 1.0:
            return F.batch_norm(x, None, None, self.weight, self.bias, True, 0.0, self.eps)
        mu = mu_mix.detach()[None, :, None]
        var = var_mix.detach()[None, :, None]
        w = self.weight[None, :, None] if self.weight is not None else 1.0
        b = self.bias[None, :, None] if self.bias is not None else 0.0
        return (x - mu) * torch.rsqrt(var + self.eps) * w + b


def replace_bn1d_with_cmj0c1(model: nn.Module, candidate: Dict,
                             collector: LayerwiseBNDiagnostics | None = None) -> List[Dict]:
    """Replace every BatchNorm1d with candidate-controlled custom BN1d preserving state keys."""
    specs: List[Dict] = []
    original = [(name, mod) for name, mod in model.named_modules() if isinstance(mod, nn.BatchNorm1d)]
    for name, mod in original:
        prefix, _, child = name.rpartition(".")
        parent = model.get_submodule(prefix) if prefix else model
        new_mod = CMJ0C1BatchNorm1d(mod, candidate["bn_stats"], candidate.get("alpha"),
                                    layer_idx=len(specs), layer_name=name, collector=collector)
        parent._modules[child] = new_mod
        specs.append({"index": len(specs), "name": name, "num_features": int(mod.num_features)})
    if len(specs) != 40:
        raise RuntimeError(f"expected 40 BN1d layers, found {len(specs)}")
    return specs


def bn1d_layer_names(model: nn.Module) -> List[str]:
    return [name for name, mod in model.named_modules() if isinstance(mod, nn.BatchNorm1d)]


def make_candidate_model(source_state: Dict[str, torch.Tensor], candidate_id: str, lr: float,
                         device, collector: LayerwiseBNDiagnostics | None = None,
                         replace_bn: bool = True):
    """Create a fresh source-initialized model, configure candidate-owned affine params/optimizer."""
    cand = CANDIDATE_BY_ID[candidate_id]
    model = CMJ0BModel()
    model.load_state_dict(source_state, strict=True)
    model = model.to(device)
    if replace_bn:
        specs = replace_bn1d_with_cmj0c1(model, cand, collector)
    else:
        specs = [{"index": i, "name": n, "num_features": int(m.num_features)}
                 for i, (n, m) in enumerate((n, m) for n, m in model.named_modules() if isinstance(m, nn.BatchNorm1d))]
    # All non-BN-affine parameters frozen for every candidate; BN affine trainable only for update candidates.
    model.requires_grad_(False)
    bn_mods = [m for _, m in model.named_modules() if isinstance(m, CMJ0C1BatchNorm1d if replace_bn else nn.BatchNorm1d)]
    if cand["entropy_updates"]:
        for m in bn_mods:
            m.weight.requires_grad_(True)
            m.bias.requires_grad_(True)
        params = []
        for m in bn_mods:
            params.extend([m.weight, m.bias])
        opt = torch.optim.Adam(params, lr=float(lr), betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
        if cand["bn_stats"] == "source":
            model.eval()
        else:
            model.train()
    else:
        opt = None
        if cand["bn_stats"] == "source":
            model.eval()
        else:
            model.train()
    return model, opt, specs


def collect_bn_affine(model: nn.Module) -> Tuple[List[torch.nn.Parameter], List[str]]:
    params, names = [], []
    for nm, m in model.named_modules():
        if isinstance(m, nn.BatchNorm1d):
            params.extend([m.weight, m.bias])
            names.extend([f"{nm}.weight", f"{nm}.bias"])
    return params, names


def compute_bn_affine_displacement(model: nn.Module, source_state: Dict[str, torch.Tensor]) -> float:
    params, names = collect_bn_affine(model)
    named = dict(model.named_parameters())
    total = 0.0
    for name in names:
        diff = named[name].detach().cpu() - source_state[name].detach().cpu()
        total += float((diff * diff).sum().item())
    return float(math.sqrt(total))


def _forward_logits(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return cmj0b_tta.model_logits(model, x)


def predict_source_batched(signals_gpu: torch.Tensor, source_state: Dict[str, torch.Tensor], device,
                           chunk_size: int = 128) -> torch.Tensor:
    """C0 frozen-source predictions; block-structure independent, evaluated in memory-safe chunks."""
    m, _, _ = make_candidate_model(source_state, "C0", lr=0.0, device=device, collector=None)
    n = int(signals_gpu.shape[0])
    out = torch.empty((n, 5), dtype=torch.float32, device=device)
    with torch.no_grad():
        for i in range(0, n, int(chunk_size)):
            xb = signals_gpu[i:i + int(chunk_size)]
            out[i:i + xb.shape[0]] = _forward_logits(m, xb).float()
    return out


def evaluate_subject_stream(signals_gpu: torch.Tensor, blocks: Sequence[np.ndarray], candidate_id: str,
                            source_state: Dict[str, torch.Tensor], lr: float, device,
                            collector: LayerwiseBNDiagnostics | None = None):
    """Evaluate one candidate on one subject/stream blocks; returns logits, displacement, losses, collector_final."""
    cand = CANDIDATE_BY_ID[candidate_id]
    if candidate_id == "C0":
        logits = predict_source_batched(signals_gpu, source_state, device)
        return logits, 0.0, [], None
    model, opt, specs = make_candidate_model(source_state, candidate_id, lr, device, collector=collector)
    n = int(signals_gpu.shape[0])
    out = torch.empty((n, 5), dtype=torch.float32, device=device)
    losses_all = []
    if cand["entropy_updates"]:
        for blk in blocks:
            idx = torch.as_tensor(blk, dtype=torch.long, device=device)
            xb = signals_gpu[idx]
            score_logits, losses = cmj0b_tta.tent_pu_block(model, opt, xb, steps=TENT_STEPS)
            if collector is not None:
                collector.end_forward()
            out[idx] = score_logits.float()
            losses_all.extend(losses)
        disp = compute_bn_affine_displacement(model, source_state)
    else:
        with torch.no_grad():
            for blk in blocks:
                idx = torch.as_tensor(blk, dtype=torch.long, device=device)
                xb = signals_gpu[idx]
                logits = _forward_logits(model, xb)
                if collector is not None:
                    collector.end_forward()
                out[idx] = logits.float()
        disp = 0.0
    collect_final = collector.finalize() if collector is not None else None
    return out, disp, losses_all, collect_final
