#!/usr/bin/env python3
"""Verify the official CBraMod downstream feature path on synthetic inputs.

Follows the pinned README quick start: instantiate, strict checkpoint load,
replace proj_out with nn.Identity, then eval/freeze the encoder. Official source:
https://github.com/wjq-learning/CBraMod/tree/b9e961003214326972c567eff390e75b0287e32a
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch
from torch import nn

from verify_cbramod import (
    EXPECTED_CHECKPOINT_BYTES,
    EXPECTED_CHECKPOINT_SHA256,
    EXPECTED_REVISION,
    ResidualTokenAdapter,
    import_upstream_model,
    sha256,
    source_snapshot,
)


def state_hash(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(json.dumps(list(value.shape)).encode("ascii"))
        digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def per_window_bold_prediction(
    tokens: torch.Tensor, adapter: nn.Module, head: nn.Module
) -> torch.Tensor:
    """Pool within each example; return one [64] prediction for every window."""
    if tokens.ndim != 4:
        raise ValueError(f"expected [batch, channel, patch, width] tokens, got {tokens.shape}")
    adapted = adapter(tokens)
    per_example = adapted.mean(dim=(1, 2))
    prediction = head(per_example)
    if prediction.ndim != 2 or prediction.shape[0] != tokens.shape[0] or prediction.shape[1] != 64:
        raise ValueError(f"expected one 64-D prediction per window, got {prediction.shape}")
    return prediction


def verify(repo: Path, checkpoint: Path) -> dict:
    torch.set_num_threads(min(torch.get_num_threads(), 2))
    repo, checkpoint = repo.resolve(), checkpoint.resolve()
    revision = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != EXPECTED_REVISION:
        raise RuntimeError(f"unexpected official revision: {revision}")
    if checkpoint.stat().st_size != EXPECTED_CHECKPOINT_BYTES:
        raise RuntimeError("checkpoint size mismatch")
    checkpoint_hash_before = sha256(checkpoint)
    if checkpoint_hash_before != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError("checkpoint hash mismatch")
    sources_before = source_snapshot(repo)

    model_type, import_origin = import_upstream_model(repo)
    model = model_type().to(torch.device("cpu"))
    state = torch.load(checkpoint, map_location=torch.device("cpu"), weights_only=True)
    load_result = model.load_state_dict(state, strict=True)
    if load_result.missing_keys or load_result.unexpected_keys:
        raise RuntimeError("strict checkpoint load reported missing/unexpected keys")
    loaded_state = model.state_dict()
    if set(loaded_state) != set(state):
        raise RuntimeError("loaded checkpoint keys differ from the source state dict")
    for key, value in state.items():
        if loaded_state[key].shape != value.shape or not torch.equal(loaded_state[key], value):
            raise RuntimeError(f"checkpoint tensor mismatch: {key}")
    pre_replacement_hash = state_hash(loaded_state)
    projection_keys = sorted(key for key in loaded_state if key.startswith("proj_out."))
    if not projection_keys:
        raise RuntimeError("expected the reconstruction projection parameters before replacement")
    projection_hash = state_hash({key: loaded_state[key] for key in projection_keys})

    # This matches the authors' downstream README order after strict loading.
    model.proj_out = nn.Identity()
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if type(model.proj_out) is not nn.Identity or any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("downstream model is not identity-projection/eval/frozen")
    tokens_state = model.state_dict()
    expected_keys = set(state) - set(projection_keys)
    if set(tokens_state) != expected_keys:
        raise RuntimeError("identity replacement changed unexpected checkpoint state keys")
    for key, value in tokens_state.items():
        if not torch.equal(value, state[key]):
            raise RuntimeError(f"non-projection state changed during replacement: {key}")
    post_replacement_hash = state_hash(tokens_state)

    native = {}
    for task, channels, patches in (("isruc", 6, 30), ("erp_core_p3", 30, 1)):
        torch.manual_seed(20261214 + channels + patches)
        inputs = torch.randn(2, channels, patches, 200, dtype=torch.float32)
        with torch.no_grad():
            output = model(inputs)
            direct = model.encoder(model.patch_embedding(inputs))
        if not torch.equal(output, direct):
            raise RuntimeError(f"{task}: model output does not exactly equal pre-projection encoder tokens")
        if output.shape != inputs.shape or not torch.isfinite(output).all():
            raise RuntimeError(f"{task}: invalid synthetic forward shape or values")
        native[task] = {
            "input_shape": list(inputs.shape),
            "token_shape": list(output.shape),
            "finite": True,
            "exact_equal_to_direct_patch_embedding_then_encoder": True,
        }

    torch.manual_seed(20261214)
    synthetic = torch.randn(2, 6, 30, 200, dtype=torch.float32)
    with torch.no_grad():
        frozen_tokens = model(synthetic)
    if torch.is_inference(frozen_tokens) or frozen_tokens.requires_grad:
        raise RuntimeError("frozen tokens must be no_grad tensors, not inference tensors")
    adapter = ResidualTokenAdapter(width=200, bottleneck=64)
    if not torch.equal(adapter(frozen_tokens), frozen_tokens):
        raise RuntimeError("zero-initialized adapter is not exact identity")
    trainable_count = sum(parameter.numel() for parameter in adapter.parameters())
    if trainable_count != 25_864:
        raise RuntimeError(f"unexpected adapter parameter count: {trainable_count}")

    head = nn.Linear(200, 64)
    optimizer = torch.optim.SGD(list(adapter.parameters()) + list(head.parameters()), lr=0.01)
    model_before = {name: value.detach().clone() for name, value in model.named_parameters()}
    up_before = adapter.up.weight.detach().clone()
    head_before = head.weight.detach().clone()
    predictions_by_batch = None
    for step in range(2):
        target = torch.linspace(-0.4, 0.4, 64).repeat(2, 1)
        target[1] += 0.1
        prediction = per_window_bold_prediction(frozen_tokens, adapter, head)
        if prediction.shape != (2, 64):
            raise RuntimeError("auxiliary head collapsed the batch dimension")
        if not torch.isfinite(prediction).all():
            raise RuntimeError("nonfinite synthetic per-window predictions")
        loss = nn.functional.mse_loss(prediction, target)
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite synthetic auxiliary loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all()
               for p in list(adapter.parameters()) + list(head.parameters())):
            raise RuntimeError("adapter/head gradients are missing or nonfinite")
        if any(p.grad is not None for p in model.parameters()):
            raise RuntimeError("frozen encoder unexpectedly received gradients")
        optimizer.step()
        predictions_by_batch = prediction.detach()

    with torch.no_grad():
        together = per_window_bold_prediction(frozen_tokens, adapter, head)
        alone = per_window_bold_prediction(frozen_tokens[:1], adapter, head)
        eeg_only = adapter(frozen_tokens)
    batch_independence_max_abs_difference = (together[:1] - alone).abs().max().item()
    if not torch.allclose(together[:1], alone, rtol=1e-5, atol=1e-6):
        raise RuntimeError("prediction for one example depends on another batch example")
    if torch.equal(together[0], together[1]):
        raise RuntimeError("synthetic examples unexpectedly share a batch-averaged prediction")
    if torch.equal(up_before, adapter.up.weight) or torch.equal(head_before, head.weight):
        raise RuntimeError("adapter or 64-D per-window head did not update")
    if any(not torch.equal(model_before[name], parameter)
           for name, parameter in model.named_parameters()):
        raise RuntimeError("frozen model parameters changed")
    if not torch.isfinite(eeg_only).all():
        raise RuntimeError("EEG-only inference is nonfinite")

    sources_after = source_snapshot(repo)
    checkpoint_hash_after = sha256(checkpoint)
    if sources_before != sources_after or checkpoint_hash_before != checkpoint_hash_after:
        raise RuntimeError("official source or checkpoint changed during verification")

    return {
        "status": "PASS",
        "device": "cpu",
        "official_revision": revision,
        "checkpoint": {
            "bytes": checkpoint.stat().st_size,
            "sha256": checkpoint_hash_after,
            "strict_load": True,
            "loaded_tensors": len(state),
            "loaded_elements": sum(value.numel() for value in state.values()),
            "missing_keys": len(load_result.missing_keys),
            "unexpected_keys": len(load_result.unexpected_keys),
            "all_loaded_values_equal_checkpoint": True,
        },
        "import_origin": import_origin,
        "downstream_path": {
            "order": ["construct", "strict_load", "proj_out=Identity", "eval", "freeze"],
            "projection_module": "torch.nn.Identity",
            "removed_projection_keys": projection_keys,
            "removed_projection_state_sha256": projection_hash,
            "model_state_sha256_before_projection_replacement": pre_replacement_hash,
            "model_state_sha256_after_projection_replacement": post_replacement_hash,
            "all_nonprojection_state_values_preserved": True,
            "native_forward": native,
        },
        "adapter": {
            "trainable_parameters": trainable_count,
            "expected_trainable_parameters": 25_864,
            "exact_initial_identity": True,
            "finite_gradients": True,
            "optimizer_steps": 2,
            "adapter_and_head_updated": True,
            "prediction_shape": list(predictions_by_batch.shape),
            "one_64d_prediction_per_window": True,
            "no_cross_example_averaging": True,
            "batch_independence_max_abs_difference": batch_independence_max_abs_difference,
            "batch_independence_atol": 1e-6,
            "batch_independence_rtol": 1e-5,
            "frozen_backbone_bitwise_unchanged": True,
            "auxiliary_head_removable": True,
            "eeg_only_inference_finite": True,
        },
        "source_sha256": sources_after,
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
