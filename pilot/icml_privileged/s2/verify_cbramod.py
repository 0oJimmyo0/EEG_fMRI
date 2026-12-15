#!/usr/bin/env python3
"""CPU-only synthetic verification of the pinned upstream CBraMod path.

This uses the constructor and strict state loading documented by the pinned
CBraMod README. It does not load EEG recordings or labels.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import subprocess
import sys
from pathlib import Path

import torch
from torch import nn


EXPECTED_REVISION = "b9e961003214326972c567eff390e75b0287e32a"
EXPECTED_CHECKPOINT_SHA256 = (
    "0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178"
)
EXPECTED_CHECKPOINT_BYTES = 19_775_842


class ResidualTokenAdapter(nn.Module):
    """Small S2 feasibility instrument; not a proposed model contribution."""

    def __init__(self, width: int, bottleneck: int = 64) -> None:
        super().__init__()
        self.down = nn.Linear(width, bottleneck)
        self.activation = nn.GELU()
        self.up = nn.Linear(bottleneck, width)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return tokens + self.up(self.activation(self.down(tokens)))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_snapshot(repo: Path) -> dict[str, str]:
    relpaths = (
        "README.md",
        "models/cbramod.py",
        "models/criss_cross_transformer.py",
    )
    return {rel: sha256(repo / rel) for rel in relpaths}


def git_revision(repo: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()


def import_upstream_model(repo: Path):
    repo = repo.resolve()
    # CBraMod's README imports `models.cbramod`; force that pinned checkout to
    # the front of the import path and verify the resolved module origin.
    sys.path.insert(0, str(repo))
    module = importlib.import_module("models.cbramod")
    resolved = Path(module.__file__).resolve()
    expected = (repo / "models/cbramod.py").resolve()
    if resolved != expected:
        raise RuntimeError(f"wrong CBraMod import origin: {resolved} != {expected}")
    return module.CBraMod, expected.relative_to(repo).as_posix()


def frozen_forward(model: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """Create fixed encoder tokens that remain usable by a trainable adapter."""
    with torch.no_grad():
        return model(inputs)


def verify(repo: Path, checkpoint: Path) -> dict:
    torch.set_num_threads(min(torch.get_num_threads(), 2))
    repo = repo.resolve()
    checkpoint = checkpoint.resolve()
    revision = git_revision(repo)
    if revision != EXPECTED_REVISION:
        raise RuntimeError(f"unexpected upstream revision: {revision}")
    if checkpoint.stat().st_size != EXPECTED_CHECKPOINT_BYTES:
        raise RuntimeError("checkpoint byte count does not match the pinned artifact")
    checkpoint_hash_before = sha256(checkpoint)
    if checkpoint_hash_before != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError("checkpoint SHA-256 does not match the pinned artifact")
    sources_before = source_snapshot(repo)

    model_type, import_origin = import_upstream_model(repo)
    # This is the upstream README's production initialization path: default
    # architecture, map to the selected device, and strict load_state_dict.
    model = model_type().to(torch.device("cpu"))
    state = torch.load(checkpoint, map_location=torch.device("cpu"))
    load_result = model.load_state_dict(state, strict=True)
    if load_result.missing_keys or load_result.unexpected_keys:
        raise RuntimeError("strict checkpoint load reported missing/unexpected keys")
    model.eval()

    model_state = model.state_dict()
    if set(model_state) != set(state):
        raise RuntimeError("checkpoint/model parameter names differ after load")
    loaded_numel = 0
    for key, value in state.items():
        if model_state[key].shape != value.shape or not torch.equal(model_state[key], value):
            raise RuntimeError(f"loaded checkpoint tensor mismatch: {key}")
        loaded_numel += value.numel()

    outputs = {}
    for task, channels, patches in (("isruc", 6, 30), ("erp", 62, 1)):
        # Random synthetic values only; no local recordings or labels are read.
        torch.manual_seed(20261214 + channels + patches)
        x = torch.randn(1, channels, patches, 200, dtype=torch.float32)
        with torch.inference_mode():
            y = model(x)
        if y.shape != x.shape or not torch.isfinite(y).all():
            raise RuntimeError(f"invalid {task} native forward: {x.shape} -> {y.shape}")
        outputs[task] = {
            "input_shape": list(x.shape),
            "output_shape": list(y.shape),
            "finite": True,
        }

    # Check a zero-initialized residual adapter on a frozen encoder output.
    synthetic_eeg = torch.randn(2, 6, 30, 200)
    frozen_tokens = frozen_forward(model, synthetic_eeg)
    adapter = ResidualTokenAdapter(width=frozen_tokens.shape[-1], bottleneck=64)
    adapted = adapter(frozen_tokens)
    if not torch.equal(adapted, frozen_tokens):
        raise RuntimeError("zero-initialized residual adapter is not exact identity")
    adapter_count = sum(p.numel() for p in adapter.parameters())
    expected_adapter_count = 2 * frozen_tokens.shape[-1] * 64 + 64 + frozen_tokens.shape[-1]
    if adapter_count != expected_adapter_count:
        raise RuntimeError("residual adapter parameter count mismatch")

    # The frozen encoder emits tokens without gradients. The adapter and an
    # auxiliary projection update; the backbone remains bitwise unchanged.
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    frozen_before = {name: p.detach().clone() for name, p in model.named_parameters()}
    auxiliary_head = nn.Linear(frozen_tokens.shape[-1], 64)
    optimizer = torch.optim.SGD(
        list(adapter.parameters()) + list(auxiliary_head.parameters()), lr=0.01
    )
    prediction = auxiliary_head(adapter(frozen_tokens.detach())).mean(dim=(0, 1, 2))
    target = torch.linspace(-0.5, 0.5, 64)
    loss = nn.functional.mse_loss(prediction, target)
    if not torch.isfinite(loss):
        raise RuntimeError("synthetic auxiliary loss is nonfinite")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if adapter.up.weight.grad is None or not torch.isfinite(adapter.up.weight.grad).all():
        raise RuntimeError("gradient did not reach the zero-initialized adapter output")
    if any(p.grad is not None for p in model.parameters()):
        raise RuntimeError("frozen backbone unexpectedly received gradients")
    up_before = adapter.up.weight.detach().clone()
    optimizer.step()
    if torch.equal(up_before, adapter.up.weight):
        raise RuntimeError("adapter output projection did not update")
    if any(not torch.equal(frozen_before[n], p) for n, p in model.named_parameters()):
        raise RuntimeError("frozen backbone changed during adapter update")
    # EEG-only inference is the backbone plus adapter; the auxiliary head can
    # be discarded without changing that function or requiring any target.
    del auxiliary_head
    with torch.inference_mode():
        eeg_only_output = adapter(frozen_tokens)
    if not torch.isfinite(eeg_only_output).all():
        raise RuntimeError("EEG-only adapter inference produced nonfinite values")

    sources_after = source_snapshot(repo)
    checkpoint_hash_after = sha256(checkpoint)
    if sources_before != sources_after or checkpoint_hash_before != checkpoint_hash_after:
        raise RuntimeError("an audited input changed during synthetic verification")

    return {
        "status": "PASS",
        "device": "cpu",
        "official_revision": revision,
        "checkpoint": {
            "bytes": checkpoint.stat().st_size,
            "sha256": checkpoint_hash_after,
            "strict_state_dict_load": True,
            "loaded_tensor_keys": len(state),
            "loaded_state_tensor_elements": loaded_numel,
            "missing_keys": 0,
            "unexpected_keys": 0,
            "all_loaded_values_equal_checkpoint": True,
        },
        "import_origin": import_origin,
        "source_sha256": sources_after,
        "synthetic_native_forward": outputs,
        "adapter": {
            "bottleneck": 64,
            "trainable_parameters": adapter_count,
            "expected_trainable_parameters": expected_adapter_count,
            "initial_exact_identity": True,
            "finite_gradient_to_zero_init_output": True,
            "adapter_updated": True,
            "frozen_backbone_bitwise_unchanged": True,
            "auxiliary_head_removable": True,
            "eeg_only_inference_finite": True,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.repo, args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
