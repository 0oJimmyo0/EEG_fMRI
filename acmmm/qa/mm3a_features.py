"""Boundary-safe MM-3A EEG intervals and frozen conventional features.

This utility implements only the pre-score contract in
``audits/MM_3A_PRE_SCORE_PROTOCOL_FREEZE.md``. It does not map modalities,
select timing cases, fit transforms, or calculate cross-modal scores.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import resample_poly, welch

from acmmm.qa.cbramod_input import CBRAMOD_TUEG_REF_CHANNELS


SOURCE_RATE_HZ = 250.0
TARGET_RATE_HZ = 200.0
CBRAMOD_CONTEXT_SECONDS = 30
CONVENTIONAL_CONTEXT_SECONDS = 42
DEFAULT_EDGE_MARGIN_SECONDS = 1.0

_BANDS_HZ = ((1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0))


def _uv_scale(unit: str) -> float:
    normalized = str(unit).strip().lower().replace("μ", "u").replace("µ", "u")
    if normalized in {"v", "volt", "volts"}:
        return 1_000_000.0
    if normalized in {"uv", "microvolt", "microvolts"}:
        return 1.0
    raise ValueError("EEG unit must be explicitly volts or microvolts")


def extract_boundary_safe_intervals(
    data: np.ndarray,
    *,
    channel_names: Sequence[str],
    anchors_by_key: Mapping[tuple[str, int], int],
    boundary_samples: Sequence[int],
    source_unit: str,
    duration_seconds: int,
    source_rate_hz: float = SOURCE_RATE_HZ,
    edge_margin_seconds: float = DEFAULT_EDGE_MARGIN_SECONDS,
) -> dict[tuple[str, int], np.ndarray]:
    """Return canonical, anti-aliased µV intervals at 200 Hz.

    ``anchors_by_key`` contains processed-signal zero-based sample indices
    obtained from retained EEGLAB events linked to their original ``urevent``
    triggers. Each complete interval and its edge margins must fit inside one
    boundary-free segment. Every segment is resampled once and reused.
    """
    signal = np.asarray(data)
    names = tuple(str(name) for name in channel_names)
    if signal.ndim != 2 or signal.shape[0] != len(names):
        raise ValueError("EEG must be channel-major [channels, samples]")
    if names != CBRAMOD_TUEG_REF_CHANNELS:
        raise ValueError("EEG channel identities/order differ from the frozen CBraMod layout")
    if not math.isfinite(source_rate_hz) or source_rate_hz != SOURCE_RATE_HZ:
        raise ValueError("MM-3A input must be sampled at 250 Hz")
    if not isinstance(duration_seconds, int) or duration_seconds <= 0:
        raise ValueError("interval duration must be a positive integer number of seconds")
    if not math.isfinite(edge_margin_seconds) or edge_margin_seconds < 0:
        raise ValueError("edge margin must be finite and nonnegative")
    if not anchors_by_key:
        raise ValueError("at least one interval anchor is required")
    if not np.isfinite(signal).all():
        raise ValueError("EEG contains nonfinite samples")

    scale = _uv_scale(source_unit)
    boundary_indices = []
    for raw in boundary_samples:
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError("boundary sample index is nonfinite")
        index = int(round(value))
        if index < 0 or index > signal.shape[1]:
            raise ValueError("boundary sample index is outside the recording")
        if 0 < index < signal.shape[1]:
            boundary_indices.append(index)
    cuts = sorted(set((0, signal.shape[1], *boundary_indices)))
    segments = tuple((left, right) for left, right in zip(cuts, cuts[1:]) if right > left)
    edge_samples = int(round(edge_margin_seconds * source_rate_hz))
    interval_samples = duration_seconds * int(source_rate_hz)
    requested: dict[tuple[str, int], tuple[int, int]] = {}
    by_segment: dict[tuple[int, int], list[tuple[str, int]]] = {}

    for key, raw_anchor in anchors_by_key.items():
        if not isinstance(key, tuple) or len(key) != 2 or not isinstance(key[1], int):
            raise ValueError("interval keys must be (scenario, integer candidate index)")
        anchor = int(raw_anchor)
        start, stop = anchor, anchor + interval_samples
        if anchor < 0 or stop > signal.shape[1]:
            raise ValueError("requested interval is outside the recording")
        matching = [
            segment for segment in segments
            if segment[0] + edge_samples <= start and stop <= segment[1] - edge_samples
        ]
        if len(matching) != 1:
            raise ValueError("interval or edge margin crosses a removed-time boundary")
        segment = matching[0]
        requested[key] = (start, stop)
        by_segment.setdefault(segment, []).append(key)

    outputs: dict[tuple[str, int], np.ndarray] = {}
    target_samples = duration_seconds * int(TARGET_RATE_HZ)
    for (seg_start, seg_stop), keys in by_segment.items():
        segment_uv = signal[:, seg_start:seg_stop].astype(np.float64, copy=False) * scale
        resampled = resample_poly(segment_uv, up=4, down=5, axis=-1)
        for key in keys:
            start, stop = requested[key]
            relative_start = start - seg_start
            # 4/5 resampling maps an integer 250-Hz sample to 0.2-sample
            # increments. Nearest target sample is deterministic; half ties
            # cannot occur with denominator five.
            target_start = (4 * relative_start + 2) // 5
            target_stop = target_start + target_samples
            interval = resampled[:, target_start:target_stop]
            if stop - start != interval_samples or interval.shape != (len(names), target_samples):
                raise RuntimeError("resampled EEG interval has invalid dimensions")
            if not np.isfinite(interval).all():
                raise ValueError("resampled EEG interval contains nonfinite samples")
            outputs[key] = interval.astype(np.float32, copy=False)
    return outputs


def cbramod_patches(interval_uv: np.ndarray) -> np.ndarray:
    """Format one 30-second 200-Hz interval as `[19,30,200]` float32."""
    values = np.asarray(interval_uv)
    expected = (len(CBRAMOD_TUEG_REF_CHANNELS), 30 * 200)
    if values.shape != expected or values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError("CBraMod interval must be finite float32 `[19,6000]` µV")
    return values.reshape(19, 30, 200)


def _integrated_band_power(psd: np.ndarray, frequencies: np.ndarray, low: float, high: float) -> np.ndarray:
    inside = (frequencies > low) & (frequencies < high)
    grid = np.concatenate(([low], frequencies[inside], [high]))
    values = np.stack([
        [
            np.interp(low, frequencies, row),
            *[float(value) for value in row[inside]],
            np.interp(high, frequencies, row),
        ]
        for row in psd
    ])
    return trapezoid(values, x=grid, axis=1)


def conventional_eeg_features(interval_uv: np.ndarray) -> dict[str, np.ndarray]:
    """Compute frozen log-band-power, log-Euclidean covariance features.

    The input is the same boundary-contained 42-second source interval for all
    arms, anti-aliased to 200 Hz and expressed in µV. Band power integrates the
    Welch density over each stated band with linearly interpolated endpoints.
    Covariance uses the frozen 0.9/0.1 trace shrinkage and matrix logarithm.
    """
    values = np.asarray(interval_uv)
    expected_samples = CONVENTIONAL_CONTEXT_SECONDS * int(TARGET_RATE_HZ)
    if values.shape != (19, expected_samples) or values.dtype != np.float32:
        raise ValueError("conventional input must be float32 `[19,8400]` µV")
    if not np.isfinite(values).all():
        raise ValueError("conventional input contains nonfinite samples")

    frequencies, psd = welch(
        values,
        fs=TARGET_RATE_HZ,
        window="hamming",
        nperseg=2 * int(TARGET_RATE_HZ),
        noverlap=int(TARGET_RATE_HZ),
        detrend="constant",
        return_onesided=True,
        scaling="density",
        axis=-1,
    )
    band_power = np.stack(
        [_integrated_band_power(psd, frequencies, low, high) for low, high in _BANDS_HZ],
        axis=1,
    )
    log_band_power = np.log(np.maximum(band_power, 1e-12)).astype(np.float32)

    centered = values.astype(np.float64) - values.mean(axis=1, keepdims=True, dtype=np.float64)
    covariance = centered @ centered.T / (values.shape[1] - 1)
    trace_mean = float(np.trace(covariance) / 19.0)
    shrunk = 0.9 * covariance + 0.1 * trace_mean * np.eye(19, dtype=np.float64)
    eigenvalues, eigenvectors = np.linalg.eigh(shrunk)
    if not np.isfinite(eigenvalues).all() or np.any(eigenvalues <= 0):
        raise ValueError("shrunken EEG covariance has a nonpositive or nonfinite eigenvalue")
    matrix_log = (eigenvectors * np.log(eigenvalues)) @ eigenvectors.T
    log_covariance = matrix_log[np.triu_indices(19)].astype(np.float32)
    if log_band_power.shape != (19, 5) or log_covariance.shape != (190,):
        raise RuntimeError("conventional feature dimensions differ from the frozen contract")
    if not np.isfinite(log_band_power).all() or not np.isfinite(log_covariance).all():
        raise ValueError("conventional EEG features contain nonfinite values")
    return {
        "log_band_power": log_band_power.reshape(-1),
        "log_covariance": log_covariance,
        "log_band_power_plus_covariance": np.concatenate((log_band_power.reshape(-1), log_covariance)),
    }


def build_candidate_eeg_features(
    data: np.ndarray,
    *,
    channel_names: Sequence[str],
    sample_by_original_trigger_ordinal: Sequence[int | None],
    boundary_samples: Sequence[int],
    candidate_indices: Sequence[int],
    source_unit: str,
    trigger_offsets: Mapping[str, int] = {"C0": 0, "C5": 5},
    second_context_offset_seconds: int = 12,
    centered_context_offset_seconds: int = 6,
) -> dict[str, object]:
    """Prepare only the frozen matched C0/C5 EEG inputs and EEG controls.

    Each BOLD candidate receives two 30-second CBraMod contexts whose union
    spans 42 seconds, plus conventional features from that same 42-second
    interval. Original scanner-trigger ordinals index the supplied sample map;
    absent triggers fail closed. No modality scores or timing choice are made.
    """
    candidates = tuple(int(value) for value in candidate_indices)
    if not candidates or len(set(candidates)) != len(candidates) or any(x < 0 for x in candidates):
        raise ValueError("candidate indices must be nonempty, unique, and nonnegative")
    if dict(trigger_offsets) != {"C0": 0, "C5": 5}:
        raise ValueError("only the frozen C0/C5 trigger offsets are supported")
    if second_context_offset_seconds != 12:
        raise ValueError("the frozen second CBraMod context starts at +12 seconds")
    if centered_context_offset_seconds != 6:
        raise ValueError("the frozen centered CBraMod context starts at +6 seconds")

    trigger_samples = tuple(sample_by_original_trigger_ordinal)
    context_anchors: dict[tuple[str, int], int] = {}
    centered_anchors: dict[tuple[str, int], int] = {}
    conventional_anchors: dict[tuple[str, int], int] = {}
    source_bounds: dict[str, dict[int, tuple[tuple[int, int], tuple[int, int], tuple[int, int]]]] = {
        "C0": {}, "C5": {}
    }
    for scenario, offset in trigger_offsets.items():
        for candidate in candidates:
            ordinal = candidate + int(offset)
            if ordinal >= len(trigger_samples) or trigger_samples[ordinal] is None:
                raise ValueError("candidate maps to an unobserved original R128 trigger")
            anchor = int(trigger_samples[ordinal])
            if anchor < 0 or anchor >= np.asarray(data).shape[1]:
                raise ValueError("mapped scanner-trigger sample is outside the EEG data")
            context_anchors[(f"{scenario}_A", candidate)] = anchor
            second_anchor = anchor + second_context_offset_seconds * int(SOURCE_RATE_HZ)
            context_anchors[(f"{scenario}_B", candidate)] = second_anchor
            centered_anchor = anchor + centered_context_offset_seconds * int(SOURCE_RATE_HZ)
            centered_anchors[(scenario, candidate)] = centered_anchor
            conventional_anchors[(scenario, candidate)] = anchor
            source_bounds[scenario][candidate] = (
                (anchor, anchor + 30 * int(SOURCE_RATE_HZ)),
                (second_anchor, second_anchor + 30 * int(SOURCE_RATE_HZ)),
                (anchor, anchor + CONVENTIONAL_CONTEXT_SECONDS * int(SOURCE_RATE_HZ)),
            )

    contexts = extract_boundary_safe_intervals(
        data,
        channel_names=channel_names,
        anchors_by_key=context_anchors,
        boundary_samples=boundary_samples,
        source_unit=source_unit,
        duration_seconds=30,
    )
    centered_contexts = extract_boundary_safe_intervals(
        data,
        channel_names=channel_names,
        anchors_by_key=centered_anchors,
        boundary_samples=boundary_samples,
        source_unit=source_unit,
        duration_seconds=30,
    )
    conventional = extract_boundary_safe_intervals(
        data,
        channel_names=channel_names,
        anchors_by_key=conventional_anchors,
        boundary_samples=boundary_samples,
        source_unit=source_unit,
        duration_seconds=CONVENTIONAL_CONTEXT_SECONDS,
    )

    by_scenario: dict[str, object] = {}
    for scenario in ("C0", "C5"):
        patches = np.stack([
            np.stack([
                cbramod_patches(contexts[(f"{scenario}_A", candidate)]),
                cbramod_patches(contexts[(f"{scenario}_B", candidate)]),
            ])
            for candidate in candidates
        ])
        centered_patches = np.stack([
            cbramod_patches(centered_contexts[(scenario, candidate)])
            for candidate in candidates
        ])
        feature_dicts = [
            conventional_eeg_features(conventional[(scenario, candidate)])
            for candidate in candidates
        ]
        conventional_features = {
            name: np.stack([features[name] for features in feature_dicts])
            for name in feature_dicts[0]
        }
        by_scenario[scenario] = {
            "cbramod_patches_uv": patches,
            "centered_cbramod_patches_uv": centered_patches,
            "conventional_features": conventional_features,
            "source_bounds_samples": [source_bounds[scenario][candidate] for candidate in candidates],
            "centered_source_bounds_samples": [
                (
                    int(sample_by_original_trigger_ordinal[candidate + int(trigger_offsets[scenario])])
                    + centered_context_offset_seconds * int(SOURCE_RATE_HZ),
                    int(sample_by_original_trigger_ordinal[candidate + int(trigger_offsets[scenario])])
                    + (centered_context_offset_seconds + 30) * int(SOURCE_RATE_HZ),
                )
                for candidate in candidates
            ],
        }
    return {"candidate_indices": candidates, "scenarios": by_scenario}
