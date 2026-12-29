"""Universal Brain Model Base official-source loader and adapter (P6-A1)."""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from p6a1_common import CHANNELS_19, FS_HZ, WINDOW_SAMPLES, sha256_file
from p6a1_data import DataContractError

EXPECTED_REVISION = "8bb91c7dfe6336eb3839436aee4568d4b9bad0ed"
EXPECTED_CHECKPOINT_SHA256 = "43ff00ec3aa96ea2756def8be94512de01d24df99c53ed02903253e7ef3aad83"
EXPECTED_CHECKPOINT_BYTES = 521567528
EXPECTED_CONFIG_BYTES = 56728
EXPECTED_PARAMETER_NUMEL = 85371520
EXPECTED_HALF_TOKENS = 304
EXPECTED_HIDDEN = 768
MONTAGE_NAME = "colin27_1020"
HALF_SAMPLES = 1600


def verify_source(source_root: Path) -> dict[str, Any]:
    source_root = Path(source_root).resolve()
    required = [
        source_root / "universal_brain" / "checkpoints.py",
        source_root / "universal_brain" / "processor.py",
        source_root / "universal_brain" / "__init__.py",
    ]
    if not all(path.is_file() for path in required):
        raise DataContractError("official universal-brain source files missing")
    rev = subprocess.check_output(
        ["git", "-C", str(source_root), "rev-parse", "HEAD"], text=True, stderr=subprocess.STDOUT
    ).strip()
    if rev != EXPECTED_REVISION:
        raise DataContractError(f"UBM revision mismatch: {rev}")
    dirty = subprocess.check_output(
        ["git", "-C", str(source_root), "status", "--porcelain", "--untracked-files=no", "--", "universal_brain"],
        text=True,
    ).strip()
    if dirty:
        raise DataContractError("official universal-brain tracked source tree modified")
    return {
        "source_revision": rev,
        "checkpoints_source_sha256": sha256_file(source_root / "universal_brain" / "checkpoints.py"),
        "processor_source_sha256": sha256_file(source_root / "universal_brain" / "processor.py"),
    }


def state_fingerprint(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().contiguous().cpu().numpy().tobytes())
    return digest.hexdigest()


def verify_checkpoint_files(local_folder: Path) -> dict[str, Any]:
    local_folder = Path(local_folder).resolve()
    ckpt = local_folder / "model.safetensors"
    cfg = local_folder / "config.json"
    if not ckpt.is_file() or ckpt.is_symlink() or not cfg.is_file() or cfg.is_symlink():
        raise DataContractError("UBM local release files missing/symlinked")
    if ckpt.stat().st_size != EXPECTED_CHECKPOINT_BYTES:
        raise DataContractError("UBM checkpoint byte size mismatch")
    if cfg.stat().st_size != EXPECTED_CONFIG_BYTES:
        raise DataContractError("UBM config.json byte size mismatch")
    actual_sha = sha256_file(ckpt)
    if actual_sha != EXPECTED_CHECKPOINT_SHA256:
        raise DataContractError("UBM checkpoint SHA-256 mismatch")
    return {
        "checkpoint_sha256": actual_sha,
        "checkpoint_bytes": ckpt.stat().st_size,
        "config_sha256": sha256_file(cfg),
        "config_bytes": cfg.stat().st_size,
    }


def _is_allowed_excluded_key(key: str) -> bool:
    parts = key.split(".")
    if parts[0] in ("decoder", "decoders", "encoder_to_decoder", "mask_tokens"):
        return True
    if parts[0] == "tokenizers":
        if len(parts) > 1 and parts[1] != "eeg":
            return True
        if len(parts) > 2 and parts[2] in ("output_proj", "quantizer", "decoder_pos_embeds", "decoder_modality_embed"):
            return True
    return False


def load_ubm(source_root: Path, local_folder: Path, device: torch.device) -> tuple[Any, dict[str, Any]]:
    source = verify_source(source_root)
    files = verify_checkpoint_files(local_folder)
    root_text = str(Path(source_root).resolve())
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    import universal_brain  # type: ignore
    from safetensors.torch import load_file

    module_file = Path(universal_brain.__file__).resolve()
    if not module_file.is_relative_to(Path(source_root).resolve()):
        raise DataContractError("imported universal_brain module outside pinned source root")
    encoder = universal_brain.load_encoder(
        str(Path(local_folder).resolve()), device="eeg", revision=None, progress=False
    )
    encoder = encoder.to(device).eval()
    encoder.requires_grad_(False)
    if any(p.requires_grad for p in encoder.parameters()):
        raise DataContractError("UBM parameter requires_grad unexpectedly true")
    inner = encoder.model
    model_state = inner.state_dict()
    ckpt_state = load_file(str(Path(local_folder).resolve() / "model.safetensors"))
    missing = sorted(set(model_state) - set(ckpt_state))
    if missing:
        raise DataContractError(f"UBM wrapped model keys missing from checkpoint: {missing[:8]}")
    unexpected = sorted(set(ckpt_state) - set(model_state))
    unexpected_bad = [k for k in unexpected if not _is_allowed_excluded_key(k)]
    if unexpected_bad:
        raise DataContractError(f"UBM unexpected non-reconstruction checkpoint keys: {unexpected_bad[:8]}")
    mismatch = sorted(
        k for k in model_state
        if tuple(model_state[k].shape) != tuple(ckpt_state[k].shape)
    )
    if mismatch:
        raise DataContractError(f"UBM tensor shape mismatch: {mismatch[:8]}")
    unequal = [k for k in model_state if not torch.equal(model_state[k].detach().cpu(), ckpt_state[k].detach().cpu())]
    if unequal:
        raise DataContractError(f"UBM loaded tensors differ from checkpoint: {unequal[:8]}")
    parameter_numel = int(sum(p.numel() for p in encoder.parameters()))
    loaded_numel = int(sum(v.numel() for v in model_state.values()))
    if parameter_numel <= 0:
        raise DataContractError("UBM parameter count invalid")
    config = inner.config
    info = {
        **source,
        **files,
        "module_file_relative_to_source": True,
        "checkpoint_total_keys": len(ckpt_state),
        "wrapped_model_keys": len(model_state),
        "mapped_tensor_count": len(model_state),
        "missing_key_count": 0,
        "excluded_checkpoint_keys_count": len(unexpected),
        "excluded_checkpoint_key_prefixes": sorted({k.split(".")[0] if not k.startswith("tokenizers.") else ".".join(k.split(".")[:2]) for k in unexpected}),
        "all_excluded_keys_reconstruction_or_other_modality": True,
        "parameter_numel": parameter_numel,
        "loaded_numel": loaded_numel,
        "loaded_state_sha256": state_fingerprint(inner),
        "eval_mode": True,
        "requires_grad": False,
        "representation": "tokens",
        "expected_token_shape": [EXPECTED_HALF_TOKENS, EXPECTED_HIDDEN],
        "encoder_dim": int(getattr(config, "encoder_dim", -1)),
        "encoder_config_representation": repr(getattr(config, "encoder", None))[:500],
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_runtime": str(torch.version.cuda),
    }
    return encoder, info


def montage_positions(channels: Sequence[str] = CHANNELS_19) -> np.ndarray:
    import neuralset as ns  # type: ignore

    extractor = ns.extractors.ChannelPositions(
        n_spatial_dims=3,
        layout_or_montage_name=MONTAGE_NAME,
        coord_frame="mni",
        normalize=None,
    )
    try:
        mapping = extractor._get_montage_positions(None)  # type: ignore[arg-type]
    except TypeError:
        mapping = extractor._get_montage_positions(None, None)  # type: ignore[arg-type]
    if not isinstance(mapping, dict):
        raise DataContractError("unexpected ChannelPositions montage lookup result")
    out = []
    for name in channels:
        if name not in mapping:
            raise DataContractError(f"channel {name!r} missing from {MONTAGE_NAME} montage")
        out.append([float(x) for x in mapping[name]])
    arr = np.asarray(out, dtype=np.float64)
    if arr.shape != (len(channels), 3) or not np.isfinite(arr).all() or np.any(np.all(arr == 0, axis=1)):
        raise DataContractError("invalid UBM channel positions")
    return arr.astype(np.float32)


def make_raw_for_processor(eeg_200_microvolts: np.ndarray, sfreq: float = FS_HZ):
    import mne

    arr = np.asarray(eeg_200_microvolts)
    if arr.ndim != 2 or arr.shape[0] != 19 or not np.isfinite(arr).all():
        raise DataContractError("invalid UBM raw EEG array")
    info = mne.create_info(list(CHANNELS_19), sfreq=float(sfreq), ch_types="eeg")
    # MNE RawArray stores SI volts; converting microvolts -> volts keeps the
    # physical signal while RobustScaler/filters are linear/unit-invariant.
    raw = mne.io.RawArray((arr.astype(np.float64) * 1e-6), info, verbose="ERROR")
    raw.set_montage(MONTAGE_NAME, on_missing="raise")
    return raw


def make_processor(source_root: Path, local_folder: Path):
    root_text = str(Path(source_root).resolve())
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    import universal_brain  # type: ignore

    return universal_brain.load_processor(str(Path(local_folder).resolve()), device="eeg", revision=None)


def preprocess_halves(
    raw,
    support_ends: Sequence[int],
    processor: Any,
) -> dict[str, Any]:
    ends = np.asarray(support_ends, dtype=np.int64)
    if len(ends) == 0 or np.any(ends < 3200):
        raise DataContractError("support ends outside recording bounds")
    starts: list[float] = []
    for end in ends:
        starts.append(float(int(end) - 2 * HALF_SAMPLES) / FS_HZ)
        starts.append(float(int(end) - HALF_SAMPLES) / FS_HZ)
    raw_duration = float(raw.n_times) / float(raw.info["sfreq"])
    if any(start < 0.0 or start + float(HALF_SAMPLES) / FS_HZ > raw_duration + 1e-6 for start in starts):
        raise DataContractError("UBM half-window starts cross recording bounds")
    inputs = processor(raw, starts=starts, duration=float(HALF_SAMPLES) / FS_HZ)
    x = inputs["x"].detach().cpu().numpy().astype(np.float32, copy=False)
    pos = inputs["channel_positions"].detach().cpu().numpy().astype(np.float32, copy=False)
    if x.shape != (2 * len(ends), 19, HALF_SAMPLES) or not np.isfinite(x).all():
        raise DataContractError(f"unexpected UBM processor output shape/finiteness {x.shape}")
    if pos.shape != (2 * len(ends), 19, 3) or not np.isfinite(pos).all():
        raise DataContractError(f"unexpected UBM position output shape/finiteness {pos.shape}")
    if not np.allclose(pos, pos[:1], rtol=0, atol=1e-6):
        raise DataContractError("UBM positions vary across windows unexpectedly")
    return {"x": x, "channel_positions": pos, "starts_seconds": starts, "ends": ends}


def forward_tokens_batch(
    x: np.ndarray,
    positions: np.ndarray,
    encoder: Any,
    device: torch.device,
) -> torch.Tensor:
    x = np.asarray(x)
    positions = np.asarray(positions)
    if x.ndim != 3 or x.shape[1:] != (19, HALF_SAMPLES) or not np.isfinite(x).all():
        raise DataContractError("invalid UBM token input x")
    if positions.shape != (len(x), 19, 3) or not np.isfinite(positions).all():
        raise DataContractError("invalid UBM positions")
    x_t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(device)
    pos_t = torch.from_numpy(np.ascontiguousarray(positions, dtype=np.float32)).to(device)
    with torch.inference_mode():
        tokens = encoder(x=x_t, channel_positions=pos_t)
    if tokens.ndim != 3 or tokens.shape[1:] != (EXPECTED_HALF_TOKENS, EXPECTED_HIDDEN):
        raise DataContractError(f"unexpected UBM token shape {tuple(tokens.shape)}")
    return tokens.float()


def encode_pooled_from_halves(
    x: np.ndarray,
    positions: np.ndarray,
    encoder: Any,
    device: torch.device,
    *,
    batch_frames: int = 8,
) -> dict[str, np.ndarray]:
    x = np.asarray(x)
    positions = np.asarray(positions)
    if x.ndim != 3 or x.shape[1:] != (19, HALF_SAMPLES) or len(x) % 2 != 0 or not np.isfinite(x).all():
        raise DataContractError("invalid UBM half-window batch")
    if positions.shape != (len(x), 19, 3) or not np.isfinite(positions).all():
        raise DataContractError("invalid UBM positions")
    n_frames = len(x) // 2
    ordered_parts: list[np.ndarray] = []
    global_parts: list[np.ndarray] = []
    for start_frame in range(0, n_frames, int(batch_frames)):
        stop_frame = min(n_frames, start_frame + int(batch_frames))
        s, e = 2 * start_frame, 2 * stop_frame
        tokens = forward_tokens_batch(x[s:e], positions[s:e], encoder, device)
        if not torch.isfinite(tokens).all():
            raise DataContractError("nonfinite UBM tokens")
        v = tokens.reshape(stop_frame - start_frame, 2, EXPECTED_HALF_TOKENS, EXPECTED_HIDDEN).mean(dim=2)
        ordered = v.reshape(stop_frame - start_frame, 2 * EXPECTED_HIDDEN)
        glob = v.mean(dim=1)
        ordered_parts.append(ordered.detach().cpu().numpy().astype(np.float32, copy=False))
        global_parts.append(glob.detach().cpu().numpy().astype(np.float32, copy=False))
    ordered_np = np.concatenate(ordered_parts, axis=0)
    global_np = np.concatenate(global_parts, axis=0)
    if ordered_np.shape != (n_frames, 1536) or global_np.shape != (n_frames, 768):
        raise DataContractError("UBM pooled feature shape invalid")
    if not (np.isfinite(ordered_np).all() and np.isfinite(global_np).all()):
        raise DataContractError("UBM pooled features nonfinite")
    return {"ordered2": ordered_np, "global": global_np}
