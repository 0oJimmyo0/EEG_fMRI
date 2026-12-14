"""Fail-closed SwiFT input checks derived from pinned upstream source.

Source contract: Transconnectome/SwiFT at
https://github.com/Transconnectome/SwiFT/tree/0b07cb156d77a7de33078c8f6fe3ddffa7b5ae9c
The official preprocessing uses whole-recording nonzero-voxel z-normalization,
sets background to the minimum normalized brain value, and requires a
brain-preserving 96-cubed volume. This helper does not perform spatial
registration or interpolation; callers must supply a verified target-space
image and corresponding whole-brain mask.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PreparedWindow:
    tensor: np.ndarray  # [B=1,C=1,X=96,Y=96,Z=96,T=20], float16
    spatial_crop_start: tuple[int, int, int]
    pad_before: tuple[int, int, int]
    time_start: int


def normalize_like_swift(data: np.ndarray) -> tuple[np.ndarray, dict[str, float | int]]:
    """Apply the upstream whole-run z-normalization/background convention."""
    x = np.asarray(data)
    if x.ndim != 4 or not np.issubdtype(x.dtype, np.number):
        raise ValueError("BOLD must be a numeric [X,Y,Z,T] array")
    if not np.isfinite(x).all():
        raise ValueError("BOLD contains nonfinite values")
    brain = x != 0
    if not brain.any():
        raise ValueError("BOLD has no nonzero voxels")
    vals = x[brain].astype(np.float64, copy=False)
    mean = float(vals.mean())
    std = float(vals.std())
    if not np.isfinite(std) or std <= 0:
        raise ValueError("BOLD nonzero values have zero/invalid variance")
    z = (x.astype(np.float32, copy=False) - mean) / std
    background = ~brain
    fill = float(z[brain].min())
    z[background] = fill
    if not np.isfinite(z).all():
        raise ValueError("normalized BOLD contains nonfinite values")
    return z, {"mean": mean, "std": std, "background_fill": fill, "nonzero_count": int(brain.sum())}


def crop_pad_brain(
    data: np.ndarray,
    mask: np.ndarray,
    size: int = 96,
    background_value: float | None = None,
) -> tuple[np.ndarray, tuple[int, int, int], tuple[int, int, int]]:
    """Crop only outside-mask margins and symmetrically pad to a cubic grid.

    Refuses any mask bounding box larger than the model grid; it never crops
    brain voxels to force an input shape.
    """
    x = np.asarray(data)
    m = np.asarray(mask, dtype=bool)
    if x.ndim != 4 or m.ndim != 3 or x.shape[:3] != m.shape:
        raise ValueError("expected BOLD [X,Y,Z,T] with a matching 3-D mask")
    if not m.any():
        raise ValueError("whole-brain mask is empty")
    if not np.isfinite(x).all():
        raise ValueError("BOLD contains nonfinite values")
    if background_value is None:
        background_value = float(np.min(x[m]))
    if not np.isfinite(background_value):
        raise ValueError("background fill value is nonfinite")
    coords = np.where(m)
    lo = tuple(int(c.min()) for c in coords)
    hi = tuple(int(c.max()) + 1 for c in coords)
    extent = tuple(b - a for a, b in zip(lo, hi))
    if any(n > size for n in extent):
        raise ValueError(f"brain mask extent {extent} exceeds model grid {size}; refusing brain crop")
    slices = tuple(slice(a, b) for a, b in zip(lo, hi))
    cropped = x[slices + (slice(None),)]
    pads_total = tuple(size - n for n in extent)
    before = tuple(n // 2 for n in pads_total)
    after = tuple(n - b for n, b in zip(pads_total, before))
    out = np.pad(cropped, tuple((b, a) for b, a in zip(before, after)) + ((0, 0),), mode="constant", constant_values=background_value)
    if out.shape[:3] != (size, size, size):
        raise RuntimeError("internal crop/pad shape mismatch")
    return out, lo, before


def make_window(data: np.ndarray, mask: np.ndarray, start: int, frames: int = 20) -> PreparedWindow:
    """Build the source-shaped single-window tensor after full-run normalization."""
    if not isinstance(start, (int, np.integer)) or start < 0:
        raise ValueError("time start must be a nonnegative integer")
    if data.ndim != 4 or start + frames > data.shape[3]:
        raise ValueError("requested temporal window is outside the recording")
    if frames != 20:
        raise ValueError("this checkpoint contract is fixed to 20 temporal frames")
    if np.asarray(mask).shape != np.asarray(data).shape[:3] or not np.asarray(mask, dtype=bool).any():
        raise ValueError("whole-brain mask is empty or does not match BOLD")
    masked = np.where(np.asarray(mask, dtype=bool)[..., None], data, 0)
    normalized, stats = normalize_like_swift(masked)
    spatial, crop_start, pad_before = crop_pad_brain(normalized, mask, 96, stats["background_fill"])
    window = spatial[..., start : start + frames].astype(np.float16, copy=False)
    if window.shape != (96, 96, 96, 20) or not np.isfinite(window).all():
        raise ValueError("prepared window shape or values are invalid")
    tensor = window[None, None, ...]
    return PreparedWindow(tensor=tensor, spatial_crop_start=crop_start, pad_before=pad_before, time_start=int(start))


def prepare_windows(data: np.ndarray, mask: np.ndarray, starts: tuple[int, ...], frames: int = 20) -> tuple[list[PreparedWindow], dict[str, float | int]]:
    """Mask and normalize the complete run once, then extract fixed windows."""
    x = np.asarray(data)
    m = np.asarray(mask, dtype=bool)
    if x.ndim != 4 or m.shape != x.shape[:3] or not m.any():
        raise ValueError("BOLD and nonempty whole-brain mask geometry must match")
    if frames != 20 or not starts or len(set(starts)) != len(starts):
        raise ValueError("requires unique starts and the checkpoint's 20-frame context")
    masked = np.where(m[..., None], x, 0)
    normalized, stats = normalize_like_swift(masked)
    spatial, crop_start, pad_before = crop_pad_brain(normalized, m, 96, stats["background_fill"])
    prepared = []
    for start in starts:
        if not isinstance(start, (int, np.integer)) or start < 0 or start + frames > x.shape[3]:
            raise ValueError("requested temporal window is outside the recording")
        window = spatial[..., start : start + frames].astype(np.float16, copy=False)
        if window.shape != (96, 96, 96, 20) or not np.isfinite(window).all():
            raise ValueError("prepared window shape or values are invalid")
        prepared.append(PreparedWindow(window[None, None, ...], crop_start, pad_before, int(start)))
    return prepared, stats


def validate_checkpoint_hparams(hparams: dict) -> None:
    """Check the checkpoint-specific architecture contract, not README defaults."""
    expected = {
        "model": "swin4d_ver7",
        "img_size": [96, 96, 96, 20],
        "in_chans": 1,
        "precision": 16,
        "embed_dim": 36,
        "patch_size": [6, 6, 6, 1],
        "depths": [2, 2, 6, 2],
        "num_heads": [3, 6, 12, 24],
        "c_multiplier": 2,
        "last_layer_full_MSA": True,
        "sequence_length": 20,
    }
    for key, value in expected.items():
        actual = hparams.get(key)
        if isinstance(value, list):
            actual = list(actual) if actual is not None else None
        if actual != value:
            raise ValueError(f"checkpoint hparam {key!r} mismatch: {actual!r} != {value!r}")


def validate_representation(output: np.ndarray, expected_channels: int = 288) -> None:
    """Validate the official backbone's [B,C,X,Y,Z,T] final feature map."""
    y = np.asarray(output)
    if y.ndim != 6 or y.shape[0] != 1 or y.shape[1] != expected_channels or y.shape[-1] != 20:
        raise ValueError(f"unexpected SwiFT feature-map axes: {y.shape}")
    if not np.isfinite(y).all() or float(y.std()) <= 0:
        raise ValueError("SwiFT representation is nonfinite or degenerate")
