"""LaBraM Base official-source checkpoint loader and pooling adapter (P6-A1)."""
from __future__ import annotations

import argparse
import ast
import hashlib
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from p6a1_common import WINDOW_SAMPLES, sha256_file
from p6a1_data import DataContractError

EXPECTED_REVISION = "c431221e6cfd23dbfa9950e0180682fb322b0548"
EXPECTED_MODEL_SHA256 = "7b3514c9a661ebd417a2dd9834a9f2fab0a2e518c8212c73ebebaaa165c29d88"
EXPECTED_README_SHA256 = "e5f410f36a9f97601dfef910958ed7a605f35b4ad1cae3d1d93793e61a17ba40"
EXPECTED_CHECKPOINT_SHA256 = "7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c"
EXPECTED_CHECKPOINT_BYTES = 96612769
EXPECTED_F02_FINGERPRINT = "f4c39e984c0df024fce3d77ca148f5611a8ea4a8e19c731d3a3e43cd59af0173"


def source_channel_vocabulary(utils_path: Path) -> list[str]:
    tree = ast.parse(Path(utils_path).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "standard_1020" for target in node.targets
        ):
            value = ast.literal_eval(node.value)
            if isinstance(value, list) and len(value) == len(set(value)) and all(isinstance(x, str) for x in value):
                return value
    raise DataContractError("pinned LaBraM utils.py has no literal standard_1020 vocabulary")


def verify_source(source_root: Path) -> dict[str, Any]:
    source_root = Path(source_root).resolve()
    model_path = source_root / "modeling_finetune.py"
    utils_path = source_root / "utils.py"
    if not model_path.is_file() or not utils_path.is_file():
        raise DataContractError("official LaBraM source archive incomplete")
    model_sha = sha256_file(model_path)
    if model_sha != EXPECTED_MODEL_SHA256:
        raise DataContractError("LaBraM modeling_finetune.py SHA-256 mismatch")
    readme_sha = sha256_file(source_root / "README.md") if (source_root / "README.md").is_file() else None
    if readme_sha != EXPECTED_README_SHA256:
        raise DataContractError("LaBraM README SHA-256 mismatch")
    vocab = source_channel_vocabulary(utils_path)
    return {
        "source_revision": EXPECTED_REVISION,
        "model_source_sha256": model_sha,
        "readme_sha256": readme_sha,
        "standard_1020_vocab_size": len(vocab),
    }


def input_chans_for_channels(vocab: Sequence[str], channels: Sequence[str]) -> list[int]:
    picks: list[int] = [0]
    for name in channels:
        upper = str(name).upper()
        if upper not in vocab:
            raise DataContractError(f"channel {name!r} missing from standard_1020 vocabulary")
        picks.append(int(vocab.index(upper)) + 1)
    if len(picks) != len(channels) + 1:
        raise DataContractError("input_chans length mismatch")
    return picks


def state_fingerprint(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().contiguous().cpu().numpy().tobytes())
    return digest.hexdigest()


def f02_fingerprint(model: torch.nn.Module, state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    model_state = model.state_dict()
    for key in sorted(set(model_state) & set(state)):
        raw = model_state[key].detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
        digest.update(key.encode() + b"\0" + bytes.fromhex(hashlib.sha256(raw).hexdigest()))
    return digest.hexdigest()


def load_labram(
    source_root: Path, checkpoint_path: Path, device: torch.device
) -> tuple[torch.nn.Module, dict[str, Any], list[str]]:
    source = verify_source(source_root)
    checkpoint_path = Path(checkpoint_path).resolve()
    if not checkpoint_path.is_file() or checkpoint_path.is_symlink():
        raise DataContractError("LaBraM checkpoint missing/symlinked")
    if checkpoint_path.stat().st_size != EXPECTED_CHECKPOINT_BYTES:
        raise DataContractError("LaBraM checkpoint byte size mismatch")
    actual_sha = sha256_file(checkpoint_path)
    if actual_sha != EXPECTED_CHECKPOINT_SHA256:
        raise DataContractError("LaBraM checkpoint SHA-256 mismatch")
    root_text = str(Path(source_root).resolve())
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    from modeling_finetune import labram_base_patch200_200  # type: ignore

    model = labram_base_patch200_200(num_classes=0, use_mean_pooling=False, init_values=0.1)
    with torch.serialization.safe_globals([
        argparse.Namespace,
        (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
        np.dtype,
        np.dtypes.Float64DType,
        np.dtypes.Float32DType,
    ]):
        loaded = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = loaded.get("model", loaded.get("module", loaded))
    if any(key.startswith("student.") for key in state):
        state = {
            key.removeprefix("student."): value
            for key, value in state.items()
            if key.startswith("student.")
        }
    if not isinstance(state, dict):
        raise DataContractError("LaBraM checkpoint state mapping invalid")
    report = model.load_state_dict(state, strict=False)
    allowed_unexpected = {"mask_token", "lm_head.weight", "lm_head.bias"}
    unexpected_other = [k for k in report.unexpected_keys if k not in allowed_unexpected]
    if report.missing_keys or unexpected_other:
        raise DataContractError(
            f"LaBraM checkpoint mapping incomplete: missing={report.missing_keys} unexpected={unexpected_other}"
        )
    model_state = model.state_dict()
    missing_model = sorted(set(model_state) - set(state))
    if missing_model:
        raise DataContractError(f"LaBraM checkpoint does not cover model state: {missing_model}")
    if any(tuple(model_state[k].shape) != tuple(state[k].shape) for k in model_state):
        raise DataContractError("LaBraM checkpoint tensor shape mismatch")
    if not all(torch.equal(model_state[k], state[k]) for k in model_state):
        raise DataContractError("loaded LaBraM tensors differ from checkpoint tensors")
    model = model.to(device).eval()
    model.requires_grad_(False)
    if any(p.requires_grad for p in model.parameters()):
        raise DataContractError("LaBraM parameter requires_grad unexpectedly true")
    f02_fp = f02_fingerprint(model, state)
    loaded_numel = int(sum(model_state[k].numel() for k in model_state))
    model_numel = int(sum(v.numel() for v in model_state.values()))
    info = {
        **source,
        "checkpoint_sha256": actual_sha,
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "mapped_tensor_count": len(set(model_state) & set(state)),
        "parameter_numel": model_numel,
        "loaded_numel": loaded_numel,
        "parameter_coverage": loaded_numel / model_numel,
        "missing_key_count": len(report.missing_keys),
        "unexpected_keys": list(report.unexpected_keys),
        "unexpected_allowed_auxiliary_only": True,
        "loaded_state_sha256": state_fingerprint(model),
        "f02_state_fingerprint_sha256": f02_fp,
        "f02_fingerprint_matches_historical_audit": f02_fp == EXPECTED_F02_FINGERPRINT,
        "eval_mode": True,
        "requires_grad": False,
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_runtime": str(torch.version.cuda),
    }
    vocab = source_channel_vocabulary(Path(source_root) / "utils.py")
    return model, info, vocab


def forward_tokens(
    waves: np.ndarray,
    model: torch.nn.Module,
    vocab: Sequence[str],
    channels: Sequence[str],
    device: torch.device,
    *,
    batch_size: int = 8,
    autocast_cuda_fp16: bool = True,
) -> torch.Tensor:
    waves = np.asarray(waves)
    if waves.ndim != 3 or waves.shape[0] == 0 or waves.shape[2] != WINDOW_SAMPLES or not np.isfinite(waves).all():
        raise DataContractError("invalid LaBraM input wave batch")
    n, c, _ = waves.shape
    picks = input_chans_for_channels(vocab, channels)
    if len(picks) != c + 1:
        raise DataContractError("LaBraM channel count differs from input_chans mapping")
    use_autocast = bool(autocast_cuda_fp16 and device.type == "cuda")
    outputs = []
    for start in range(0, n, int(batch_size)):
        stop = min(n, start + int(batch_size))
        batch = np.ascontiguousarray(
            waves[start:stop].reshape(stop - start, c, 16, 200), dtype=np.float32
        )
        x = torch.from_numpy(batch).to(device) / 100.0
        with torch.inference_mode():
            if use_autocast:
                with torch.autocast("cuda"):
                    tokens = model.forward_features(x, input_chans=picks, return_patch_tokens=True)
            else:
                tokens = model.forward_features(x, input_chans=picks, return_patch_tokens=True)
        if tuple(tokens.shape) != (stop - start, c * 16, 200):
            raise DataContractError(f"unexpected LaBraM token shape {tuple(tokens.shape)}")
        outputs.append(tokens.float().cpu())
    return torch.cat(outputs, dim=0)


def pool_tokens_torch(tokens: torch.Tensor, *, c: int = 19) -> dict[str, torch.Tensor]:
    if tokens.ndim == 3:
        if tokens.shape[1] != c * 16 or tokens.shape[2] != 200:
            raise DataContractError("unexpected LaBraM flattened token shape")
        tokens = tokens.reshape(len(tokens), c, 16, 200)
    if tokens.ndim != 4 or tokens.shape[1:] != (c, 16, 200):
        raise DataContractError("unexpected LaBraM tokens for pooling")
    channel_mean = tokens.mean(dim=1)
    ordered = channel_mean.reshape(len(tokens), 4, 4, 200).mean(dim=2).reshape(len(tokens), 800)
    glob = tokens.mean(dim=(1, 2))
    return {"ordered4": ordered, "global": glob}


def encode_pooled(
    waves: np.ndarray,
    model: torch.nn.Module,
    vocab: Sequence[str],
    channels: Sequence[str],
    device: torch.device,
    *,
    batch_size: int = 8,
    autocast_cuda_fp16: bool = True,
) -> dict[str, np.ndarray]:
    waves = np.asarray(waves)
    if waves.ndim != 3 or waves.shape[0] == 0 or waves.shape[2] != WINDOW_SAMPLES or not np.isfinite(waves).all():
        raise DataContractError("invalid LaBraM input wave batch")
    n, c, _ = waves.shape
    picks = input_chans_for_channels(vocab, channels)
    if len(picks) != c + 1:
        raise DataContractError("LaBraM channel count differs from input_chans mapping")
    use_autocast = bool(autocast_cuda_fp16 and device.type == "cuda")
    ordered_parts: list[np.ndarray] = []
    global_parts: list[np.ndarray] = []
    for start in range(0, n, int(batch_size)):
        stop = min(n, start + int(batch_size))
        batch = np.ascontiguousarray(
            waves[start:stop].reshape(stop - start, c, 16, 200), dtype=np.float32
        )
        x = torch.from_numpy(batch).to(device) / 100.0
        with torch.inference_mode():
            if use_autocast:
                with torch.autocast("cuda"):
                    tokens = model.forward_features(x, input_chans=picks, return_patch_tokens=True)
            else:
                tokens = model.forward_features(x, input_chans=picks, return_patch_tokens=True)
        if tuple(tokens.shape) != (stop - start, c * 16, 200):
            raise DataContractError(f"unexpected LaBraM token shape {tuple(tokens.shape)}")
        toks = tokens.float()
        if not torch.isfinite(toks).all():
            raise DataContractError("nonfinite LaBraM tokens")
        pooled = pool_tokens_torch(toks, c=c)
        ordered_parts.append(pooled["ordered4"].detach().cpu().numpy().astype(np.float32, copy=False))
        global_parts.append(pooled["global"].detach().cpu().numpy().astype(np.float32, copy=False))
    ordered = np.concatenate(ordered_parts, axis=0)
    global_out = np.concatenate(global_parts, axis=0)
    if ordered.shape != (n, 800) or global_out.shape != (n, 200) or not (np.isfinite(ordered).all() and np.isfinite(global_out).all()):
        raise DataContractError("LaBraM pooled feature shape/finiteness invalid")
    return {"ordered4": ordered, "global": global_out}
