"""CBraMod official-source checkpoint loader and pooling adapter (P6-A1)."""
from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from p6a1_common import CHANNELS_19, CHANNELS_26, WINDOW_SAMPLES, sha256_file
from p6a1_data import DataContractError

EXPECTED_REVISION = "b9e961003214326972c567eff390e75b0287e32a"
EXPECTED_MODEL_SHA256 = "caa7c5a0e4acd488a6f625b56f7b54dc4e7190d6b68ef5b76dff2cef86874a14"
EXPECTED_CHECKPOINT_SHA256 = "0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178"
EXPECTED_CHECKPOINT_BYTES = 19775842
EXPECTED_PARAMETER_NUMEL = 4922006  # tensor elements in 211 state entries before proj_out removal; overwritten after load


def verify_source(source_root: Path) -> dict[str, Any]:
    source_root = Path(source_root).resolve()
    if not (source_root / "models" / "cbramod.py").is_file():
        raise DataContractError("official CBraMod source checkout missing")
    rev = subprocess.check_output(
        ["git", "-C", str(source_root), "rev-parse", "HEAD"], text=True, stderr=subprocess.STDOUT
    ).strip()
    if rev != EXPECTED_REVISION:
        raise DataContractError(f"CBraMod revision mismatch: {rev}")
    diff = subprocess.call(["git", "-C", str(source_root), "diff", "--quiet", "HEAD", "--", "models"])
    if diff != 0:
        raise DataContractError("official CBraMod models tree modified")
    model_sha = sha256_file(source_root / "models" / "cbramod.py")
    if model_sha != EXPECTED_MODEL_SHA256:
        raise DataContractError("official CBraMod model source hash mismatch")
    return {"source_revision": rev, "model_source_sha256": model_sha}


def state_fingerprint(model: torch.nn.Module) -> str:
    import hashlib

    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().contiguous().cpu().numpy().tobytes())
    return digest.hexdigest()


def load_cbramod(
    source_root: Path, checkpoint_path: Path, device: torch.device
) -> tuple[torch.nn.Module, dict[str, Any]]:
    source = verify_source(source_root)
    checkpoint_path = Path(checkpoint_path).resolve()
    if not checkpoint_path.is_file() or checkpoint_path.is_symlink():
        raise DataContractError("CBraMod checkpoint missing/symlinked")
    if checkpoint_path.stat().st_size != EXPECTED_CHECKPOINT_BYTES:
        raise DataContractError("CBraMod checkpoint byte size mismatch")
    actual_sha = sha256_file(checkpoint_path)
    if actual_sha != EXPECTED_CHECKPOINT_SHA256:
        raise DataContractError("CBraMod checkpoint SHA-256 mismatch")
    root_text = str(Path(source_root).resolve())
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    import models.cbramod as cbramod_module  # type: ignore

    importlib.reload(cbramod_module)
    module_file = Path(cbramod_module.__file__).resolve()
    if not module_file.is_relative_to(Path(source_root).resolve()):
        raise DataContractError("imported CBraMod module outside pinned source root")
    model = cbramod_module.CBraMod()
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise DataContractError("CBraMod checkpoint did not decode to state dict")
    report = model.load_state_dict(state, strict=True)
    if report.missing_keys or report.unexpected_keys:
        raise DataContractError(f"CBraMod strict load mismatch: {report}")
    model_state = model.state_dict()
    if set(model_state) != set(state):
        raise DataContractError("CBraMod state key coverage mismatch")
    equal = all(torch.equal(model_state[key], state[key]) for key in model_state)
    if not equal:
        raise DataContractError("loaded CBraMod tensors differ from checkpoint tensors")
    pre_removal_numel = sum(t.numel() for t in model_state.values())
    model.proj_out = torch.nn.Identity()
    if not isinstance(model.proj_out, torch.nn.Identity):
        raise DataContractError("CBraMod proj_out is not Identity")
    model = model.to(device).eval()
    model.requires_grad_(False)
    if any(p.requires_grad for p in model.parameters()):
        raise DataContractError("CBraMod parameter requires_grad unexpectedly true")
    loaded = model.state_dict()
    fingerprint = state_fingerprint(model)
    parameter_count = int(sum(p.numel() for p in model.parameters()))
    info = {
        **source,
        "checkpoint_sha256": actual_sha,
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "mapped_tensor_count": len(state),
        "missing_key_count": 0,
        "unexpected_keys": [],
        "pre_proj_out_removal_tensor_elements": int(pre_removal_numel),
        "parameter_numel_after_proj_out_identity": parameter_count,
        "loaded_state_tensor_count": len(loaded),
        "loaded_state_sha256": fingerprint,
        "projected_output_contract": "proj_out=Identity, token output (B,C,16,200)",
        "eval_mode": True,
        "requires_grad": False,
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_runtime": str(torch.version.cuda),
    }
    return model, info


def forward_tokens(
    waves: np.ndarray,
    model: torch.nn.Module,
    device: torch.device,
    *,
    batch_size: int = 16,
    autocast_cuda_fp16: bool = True,
) -> torch.Tensor:
    waves = np.asarray(waves)
    if waves.ndim != 3 or waves.shape[0] == 0 or waves.shape[2] != WINDOW_SAMPLES or not np.isfinite(waves).all():
        raise DataContractError("invalid CBraMod input wave batch")
    n, c, _ = waves.shape
    outputs = []
    use_autocast = bool(autocast_cuda_fp16 and device.type == "cuda")
    for start in range(0, n, int(batch_size)):
        stop = min(n, start + int(batch_size))
        batch = np.ascontiguousarray(
            waves[start:stop].reshape(stop - start, c, 16, 200), dtype=np.float32
        )
        x = torch.from_numpy(batch).to(device) / 100.0
        with torch.inference_mode():
            if use_autocast:
                with torch.autocast("cuda"):
                    tokens = model(x)
            else:
                tokens = model(x)
        if tuple(tokens.shape) != (stop - start, c, 16, 200):
            raise DataContractError(f"unexpected CBraMod token shape {tuple(tokens.shape)}")
        outputs.append(tokens.float().cpu())
    return torch.cat(outputs, dim=0)


def pool_tokens_torch(tokens: torch.Tensor) -> dict[str, torch.Tensor]:
    if tokens.ndim != 4 or tokens.shape[2:] != (16, 200):
        raise DataContractError("unexpected CBraMod tokens for pooling")
    channel_mean = tokens.mean(dim=1)
    ordered = channel_mean.reshape(len(tokens), 4, 4, 200).mean(dim=2).reshape(len(tokens), 800)
    glob = tokens.mean(dim=(1, 2))
    return {"ordered4": ordered, "global": glob}


def encode_pooled(
    waves: np.ndarray,
    model: torch.nn.Module,
    device: torch.device,
    *,
    batch_size: int = 16,
    autocast_cuda_fp16: bool = True,
) -> dict[str, np.ndarray]:
    waves = np.asarray(waves)
    if waves.ndim != 3 or waves.shape[0] == 0 or waves.shape[2] != WINDOW_SAMPLES or not np.isfinite(waves).all():
        raise DataContractError("invalid CBraMod input wave batch")
    n, c, _ = waves.shape
    ordered_parts: list[np.ndarray] = []
    global_parts: list[np.ndarray] = []
    use_autocast = bool(autocast_cuda_fp16 and device.type == "cuda")
    for start in range(0, n, int(batch_size)):
        stop = min(n, start + int(batch_size))
        batch = np.ascontiguousarray(
            waves[start:stop].reshape(stop - start, c, 16, 200), dtype=np.float32
        )
        x = torch.from_numpy(batch).to(device) / 100.0
        with torch.inference_mode():
            if use_autocast:
                with torch.autocast("cuda"):
                    tokens = model(x)
            else:
                tokens = model(x)
        if tuple(tokens.shape) != (stop - start, c, 16, 200):
            raise DataContractError(f"unexpected CBraMod token shape {tuple(tokens.shape)}")
        toks = tokens.float()
        if not torch.isfinite(toks).all():
            raise DataContractError("nonfinite CBraMod tokens")
        pooled = pool_tokens_torch(toks)
        ordered_parts.append(pooled["ordered4"].detach().cpu().numpy().astype(np.float32, copy=False))
        global_parts.append(pooled["global"].detach().cpu().numpy().astype(np.float32, copy=False))
    ordered = np.concatenate(ordered_parts, axis=0)
    global_out = np.concatenate(global_parts, axis=0)
    if ordered.shape != (n, 800) or global_out.shape != (n, 200) or not (np.isfinite(ordered).all() and np.isfinite(global_out).all()):
        raise DataContractError("CBraMod pooled feature shape/finiteness invalid")
    return {"ordered4": ordered, "global": global_out}
