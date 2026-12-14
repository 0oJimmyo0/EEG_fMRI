"""Fail-closed, single-segment CBraMod input preparation.

The channel order and 200 Hz / 200-sample patch contract follow the pinned
official CBraMod TUEG pretraining source. This utility does not filter or
rereference the already processed NATVIEW product.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Sequence

import numpy as np
from scipy.signal import resample_poly


CBRAMOD_TUEG_REF_CHANNELS = (
    "FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T3", "T4", "T5", "T6", "FZ", "CZ", "PZ",
)
CBRAMOD_10_20_ALIASES = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}
EXPECTED_CHECKPOINT_SHA256 = (
    "0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178"
)


@dataclass(frozen=True)
class PreparedCBraModInput:
    patches_uv: np.ndarray  # [channels, temporal patches, samples per patch]
    source_interval_samples: tuple[int, int]
    source_sampling_rate_hz: float
    target_sampling_rate_hz: float
    channel_names: tuple[str, ...]
    source_unit: str


def verify_checkpoint_identity(path: str, expected_sha256: str = EXPECTED_CHECKPOINT_SHA256) -> str:
    """Hash the existing checkpoint and reject any variant or stale identity."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    actual = digest.hexdigest()
    if actual != expected_sha256:
        raise ValueError("CBraMod checkpoint SHA-256 does not match the approved identity")
    return actual


def _unit_scale_to_uv(unit: str) -> float:
    normalized = unit.strip().lower().replace("μ", "u").replace("µ", "u")
    if normalized in {"v", "volt", "volts"}:
        return 1_000_000.0
    if normalized in {"uv", "microvolt", "microvolts"}:
        return 1.0
    raise ValueError("unknown EEG unit; refusing implicit amplitude conversion")


def canonicalize_electrode_names(source_names: Sequence[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Map documented 10-10 aliases to CBraMod's legacy 10-20 labels.

    The 10-10 names T7/T8/P7/P8 denote the same electrode locations as the
    legacy 10-20 names T3/T4/T5/T6. No positional interpolation is performed.
    Returns both the canonical model order and source channel names in that
    order, rejecting missing or duplicated sites.
    """
    actual_names = {}
    for original in source_names:
        name = str(original).upper().replace("EEG ", "").replace("EEG", "").strip()
        for suffix in ("-REF", "-LE", " REF", " LE"):
            name = name.removesuffix(suffix)
        canonical = CBRAMOD_10_20_ALIASES.get(name, name)
        if canonical in actual_names:
            raise ValueError("duplicate electrode identity after standard-name aliasing")
        actual_names[canonical] = str(original)
    missing = [name for name in CBRAMOD_TUEG_REF_CHANNELS if name not in actual_names]
    if missing:
        raise ValueError("required CBraMod electrode identity is missing")
    canonical_order = CBRAMOD_TUEG_REF_CHANNELS
    source_order = tuple(actual_names[name] for name in canonical_order)
    return canonical_order, source_order


def prepare_contiguous_segment(
    data: np.ndarray,
    *,
    channel_names: Sequence[str],
    expected_channel_names: Sequence[str],
    source_sampling_rate_hz: float,
    source_unit: str,
    contiguous_segment_bounds: tuple[int, int],
    patch_offset_seconds: float,
    n_temporal_patches: int = 30,
    samples_per_patch: int = 200,
    edge_margin_seconds: float = 1.0,
) -> PreparedCBraModInput:
    """Create one [C, S, 200] input from a verified continuous segment.

    ``data`` is channel-major data in its declared physical unit. Bounds are
    half-open sample indices into ``data`` from a boundary-audited continuous
    segment; processing is performed only inside that segment. The segment is
    polyphase-resampled at 4/5, and an interior, integer-second context is
    selected. The caller must obtain bounds from the audited recording map.
    """
    array = np.asarray(data)
    names = tuple(str(name) for name in channel_names)
    expected = tuple(str(name) for name in expected_channel_names)
    if array.ndim != 2 or array.shape[0] != len(names):
        raise ValueError("EEG data must be channel-major [channels, samples]")
    if names != expected or names != CBRAMOD_TUEG_REF_CHANNELS:
        raise ValueError("channel identity/order does not match the pinned CBraMod layout")
    if not math.isfinite(source_sampling_rate_hz) or source_sampling_rate_hz != 250.0:
        raise ValueError("this NATVIEW contract requires exactly 250 Hz source data")
    if n_temporal_patches <= 0 or samples_per_patch != 200:
        raise ValueError("CBraMod requires positive patches of 200 samples each")
    if not math.isfinite(patch_offset_seconds) or patch_offset_seconds < 0:
        raise ValueError("patch offset must be finite and nonnegative")
    if not math.isfinite(edge_margin_seconds) or edge_margin_seconds < 0:
        raise ValueError("edge margin must be finite and nonnegative")
    start, stop = (int(contiguous_segment_bounds[0]), int(contiguous_segment_bounds[1]))
    if start < 0 or stop > array.shape[1] or stop <= start:
        raise ValueError("continuous-segment bounds are invalid")
    if not np.isfinite(array[:, start:stop]).all():
        raise ValueError("selected continuous EEG segment contains nonfinite values")

    # One exact V -> µV conversion if required; MNE get_data(units='uV')
    # callers pass source_unit='uV' and therefore receive scale 1.
    segment_uv = array[:, start:stop].astype(np.float64, copy=False) * _unit_scale_to_uv(source_unit)
    resampled_uv = resample_poly(segment_uv, up=4, down=5, axis=-1)
    target_rate = 200.0
    patch_duration = n_temporal_patches * samples_per_patch / target_rate
    if patch_offset_seconds < edge_margin_seconds:
        raise ValueError("patch starts inside the resampling edge margin")
    if (stop - start) / source_sampling_rate_hz - patch_offset_seconds < patch_duration + edge_margin_seconds:
        raise ValueError("continuous segment is too short for the context and edge margins")
    if not math.isclose(patch_offset_seconds * target_rate, round(patch_offset_seconds * target_rate), abs_tol=1e-9):
        raise ValueError("patch offset does not map to an integer target sample")
    target_start = int(round(patch_offset_seconds * target_rate))
    target_stop = target_start + n_temporal_patches * samples_per_patch
    if target_stop > resampled_uv.shape[-1] - int(math.ceil(edge_margin_seconds * target_rate)):
        raise ValueError("patch crosses the resampled segment boundary")
    patches = resampled_uv[:, target_start:target_stop].reshape(
        len(names), n_temporal_patches, samples_per_patch
    ).astype(np.float32, copy=False)
    if not np.isfinite(patches).all():
        raise ValueError("prepared CBraMod input contains nonfinite values")
    return PreparedCBraModInput(
        patches_uv=patches,
        source_interval_samples=(start, stop),
        source_sampling_rate_hz=source_sampling_rate_hz,
        target_sampling_rate_hz=target_rate,
        channel_names=names,
        source_unit=source_unit,
    )


def select_encoder(encoder_name: str, available: dict[str, object]) -> object:
    """Fail closed if inference dispatch selects anything but CBraMod."""
    if encoder_name != "CBraMod" or encoder_name not in available:
        raise ValueError("inference dispatch is not the approved CBraMod encoder")
    return available[encoder_name]
