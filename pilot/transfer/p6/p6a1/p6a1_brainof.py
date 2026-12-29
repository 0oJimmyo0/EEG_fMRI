"""Brain-OF Base official-source checkpoint loader and adapter (P6-A1)."""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from p6a1_common import WINDOW_SAMPLES, sha256_file
from p6a1_data import DataContractError

EXPECTED_REVISION = "4b6f4e11f928ea9659c66d0b77871d8c2f0e624c"
EXPECTED_CHECKPOINT_SHA256 = "2d04b79581b8285f22813ea85389af72cee4085dbd42734f684152245a5f067a"
EXPECTED_CHECKPOINT_BYTES = 204450919
EXPECTED_PARAMETER_NUMEL = 47539000
EXPECTED_VALID_TOKENS = 950


def verify_source(source_root: Path) -> dict[str, Any]:
    source_root = Path(source_root).resolve()
    required = [
        source_root / "models" / "transformer.py",
        source_root / "datasets" / "transform.py",
        source_root / "models" / "positional_encoding.py",
    ]
    if not all(path.is_file() for path in required):
        raise DataContractError("official Brain-OF source files missing")
    rev = subprocess.check_output(
        ["git", "-C", str(source_root), "rev-parse", "HEAD"], text=True, stderr=subprocess.STDOUT
    ).strip()
    if rev != EXPECTED_REVISION:
        raise DataContractError(f"Brain-OF revision mismatch: {rev}")
    dirty = subprocess.check_output(
        ["git", "-C", str(source_root), "status", "--porcelain", "--untracked-files=no", "--", "models", "datasets"],
        text=True,
    ).strip()
    if dirty:
        raise DataContractError("official Brain-OF tracked model/dataset source tree modified")
    return {
        "source_revision": rev,
        "models_transformer_sha256": sha256_file(source_root / "models" / "transformer.py"),
        "datasets_transform_sha256": sha256_file(source_root / "datasets" / "transform.py"),
        "models_positional_encoding_sha256": sha256_file(source_root / "models" / "positional_encoding.py"),
    }


def state_fingerprint(model: torch.nn.Module) -> str:
    """Fingerprint the fixed model parameters.

    Official Brain-OF MoE router ``*.router.counts`` diagnostic buffers are part
    of ``state_dict()`` but are updated during ``forward`` (including eval mode).
    The immutable weight contract is the set of named parameters (47,539,000
    elements), so the parameter-state fingerprint excludes those mutable
    diagnostic counters. Checkpoint-to-model tensor equality is still verified
    over the full state dict before the first forward.
    """
    digest = hashlib.sha256()
    for name, tensor in sorted(model.named_parameters()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().contiguous().cpu().numpy().tobytes())
    return digest.hexdigest()


def load_brainof(
    source_root: Path, checkpoint_path: Path, device: torch.device
) -> tuple[torch.nn.Module, dict[str, Any]]:
    source = verify_source(source_root)
    checkpoint_path = Path(checkpoint_path).resolve()
    if not checkpoint_path.is_file() or checkpoint_path.is_symlink():
        raise DataContractError("Brain-OF checkpoint missing/symlinked")
    if checkpoint_path.stat().st_size != EXPECTED_CHECKPOINT_BYTES:
        raise DataContractError("Brain-OF checkpoint byte size mismatch")
    actual_sha = sha256_file(checkpoint_path)
    if actual_sha != EXPECTED_CHECKPOINT_SHA256:
        raise DataContractError("Brain-OF checkpoint SHA-256 mismatch")
    root_text = str(Path(source_root).resolve())
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    from models import transformer  # type: ignore

    model = transformer.brainof_base_50M_A22M(
        num_classes=0,
        drop_path_rate=0.0,
        drop_path_type="progressive",
        max_seq_length=2048,
        qk_scale=None,
        ffn_dropout_rate=0.0,
        attn_dropout_rate=0.0,
        layer_scale_type="per_channel",
        layer_scale_init_value=1e-3,
        use_checkpoint=False,
        weight_init_style="pytorch",
        classifier_head_init_scale=0.001,
    )
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model" not in ckpt or not isinstance(ckpt["model"], dict):
        raise DataContractError("Brain-OF checkpoint structure unexpected")
    full_state = ckpt["model"]
    encoder_state = {
        key[len("encoder.") :]: value for key, value in full_state.items() if key.startswith("encoder.")
    }
    model_state = model.state_dict()
    missing = sorted(set(model_state) - set(encoder_state))
    unexpected = sorted(set(encoder_state) - set(model_state))
    mismatch = sorted(
        key for key in set(model_state) & set(encoder_state)
        if tuple(model_state[key].shape) != tuple(encoder_state[key].shape)
    )
    if missing or unexpected or mismatch:
        raise DataContractError(
            f"Brain-OF checkpoint coverage mismatch: missing={missing[:5]} unexpected={unexpected[:5]} mismatch={mismatch[:5]}"
        )
    report = model.load_state_dict(encoder_state, strict=True)
    if report.missing_keys or report.unexpected_keys:
        raise DataContractError("Brain-OF strict load failed")
    model_state_after = model.state_dict()
    if not all(torch.equal(model_state_after[k], encoder_state[k]) for k in model_state_after):
        raise DataContractError("loaded Brain-OF tensors differ from checkpoint tensors")
    model = model.to(device).eval()
    model.requires_grad_(False)
    if any(p.requires_grad for p in model.parameters()):
        raise DataContractError("Brain-OF parameter requires_grad unexpectedly true")
    if not isinstance(model.head, torch.nn.Identity):
        raise DataContractError("Brain-OF num_classes=0 head is not Identity")
    parameter_numel = int(sum(p.numel() for p in model.parameters()))
    if parameter_numel != EXPECTED_PARAMETER_NUMEL:
        raise DataContractError(f"Brain-OF parameter count mismatch: {parameter_numel}")
    info = {
        **source,
        "checkpoint_sha256": actual_sha,
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "checkpoint_total_keys": len(full_state),
        "encoder_prefixed_keys": sum(1 for k in full_state if k.startswith("encoder.")),
        "excluded_non_encoder_keys": len(full_state) - sum(1 for k in full_state if k.startswith("encoder.")),
        "mapped_tensor_count": len(encoder_state),
        "missing_key_count": 0,
        "unexpected_keys": [],
        "parameter_numel": parameter_numel,
        "loaded_numel": int(sum(v.numel() for v in model_state_after.values())),
        "parameter_coverage": 1.0,
        "loaded_state_sha256": state_fingerprint(model),
        "state_fingerprint_scope": "all named parameters (fixed weights); mutable official MoE router diagnostic count buffers excluded",
        "eval_mode": True,
        "requires_grad": False,
        "output_layer": "head=Identity; native pooled embedding after ARNESS(128 latents)+DINT+avgpool",
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_runtime": str(torch.version.cuda),
    }
    return model, info


def _data_transform(source_root: Path):
    root_text = str(Path(source_root).resolve())
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    from datasets.transform import DataTransform  # type: ignore

    return DataTransform(signal_size=(19, 3200), patch_size=64, max_seq_length=2048, normalization=True)


def transform_waves(waves: np.ndarray, source_root: Path) -> dict[str, Any]:
    waves = np.asarray(waves)
    if waves.ndim != 3 or waves.shape[1:] != (19, WINDOW_SAMPLES) or not np.isfinite(waves).all():
        raise DataContractError("invalid Brain-OF input wave batch")
    transform = _data_transform(source_root)
    signals, masks, metas = [], [], []
    for wave in waves:
        signal, mask, meta = transform(wave.astype(np.float32, copy=False))
        if signal.shape != (2048, 64) or mask.shape != (2048,) or int(mask.sum()) != EXPECTED_VALID_TOKENS:
            raise DataContractError("unexpected official DataTransform output")
        if tuple(int(x) for x in meta) != (19, 0, 0):
            raise DataContractError(f"unexpected DataTransform padding metadata {meta}")
        signals.append(signal)
        masks.append(mask)
        metas.append(meta)
    return {
        "signals": np.stack(signals).astype(np.float32),
        "masks": np.stack(masks).astype(np.float32),
        "padding_meta": [tuple(int(x) for x in m) for m in metas],
        "valid_tokens": EXPECTED_VALID_TOKENS,
    }


def encode_native(
    waves: np.ndarray,
    model: torch.nn.Module,
    source_root: Path,
    device: torch.device,
    *,
    batch_size: int = 16,
) -> np.ndarray:
    waves = np.asarray(waves)
    if waves.ndim != 3 or waves.shape[1:] != (19, WINDOW_SAMPLES) or not np.isfinite(waves).all():
        raise DataContractError("invalid Brain-OF input wave batch")
    n = len(waves)
    outputs = []
    for start in range(0, n, int(batch_size)):
        stop = min(n, start + int(batch_size))
        prep = transform_waves(waves[start:stop], source_root)
        x = torch.from_numpy(prep["signals"]).to(device)
        mask = torch.from_numpy(prep["masks"]).to(device).bool()
        with torch.inference_mode():
            out = model(x, mask)
        if tuple(out.shape) != (stop - start, 256) or not torch.isfinite(out).all():
            raise DataContractError(f"unexpected Brain-OF output shape/nonfinite: {tuple(out.shape)}")
        outputs.append(out.detach().cpu().numpy().astype(np.float32, copy=False))
    features = np.concatenate(outputs, axis=0)
    if features.shape != (n, 256) or not np.isfinite(features).all():
        raise DataContractError("Brain-OF native features shape/finiteness invalid")
    return features
