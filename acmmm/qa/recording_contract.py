"""Fail-closed helpers for the bounded MM-2D recording contract.

These functions implement metadata checks only; they do not preprocess or align
neural signals. Boundary semantics follow EEGLAB's data-structure reference:
boundary latency is between samples and duration records removed samples
(https://eeglab.org/tutorials/ConceptsGuide/Data_Structures.html). Spatial
identity follows the NIfTI qform/sform specification:
https://nifti.nimh.nih.gov/nifti-1/documentation/nifti1fields/nifti1fields_pages/qsform.html/document_view.html.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence


@dataclass(frozen=True)
class VolumeTrigger:
    volume_index: int
    trigger_index: int
    onset_seconds: float


def map_retained_volume_triggers(
    trigger_times_seconds: Sequence[float],
    *,
    n_retained_volumes: int,
    tr_seconds: float,
    discarded_initial_volumes: int,
    triggers_are_for_retained_volumes_only: bool,
    interval_tolerance_seconds: float = 0.01,
) -> tuple[VolumeTrigger, ...]:
    """Map observed triggers to retained volumes only under explicit evidence.

    No missing triggers are synthesized. The caller must state whether the
    trigger list corresponds to the retained derivative or to the untrimmed
    acquisition. Dummy-volume count is required and never silently subtracted.
    """
    if n_retained_volumes <= 0 or discarded_initial_volumes < 0:
        raise ValueError("volume counts must be positive/nonnegative")
    trigger_start_index = 0
    if not triggers_are_for_retained_volumes_only:
        expected = n_retained_volumes + discarded_initial_volumes
        if len(trigger_times_seconds) != expected:
            raise ValueError("raw trigger count does not cover retained plus discarded volumes")
        trigger_start_index = discarded_initial_volumes
        observed = trigger_times_seconds[discarded_initial_volumes:]
    else:
        observed = trigger_times_seconds

    if len(observed) != n_retained_volumes:
        raise ValueError("trigger count does not equal retained volume count")
    if not math.isfinite(tr_seconds) or tr_seconds <= 0:
        raise ValueError("TR must be finite and positive")
    if not math.isfinite(interval_tolerance_seconds) or interval_tolerance_seconds < 0:
        raise ValueError("interval tolerance must be finite and nonnegative")
    times = tuple(float(t) for t in observed)
    if not all(math.isfinite(t) for t in times):
        raise ValueError("trigger times must be finite")
    for left, right in zip(times, times[1:]):
        if abs((right - left) - tr_seconds) > interval_tolerance_seconds:
            raise ValueError("missing, duplicated, or irregular scanner trigger")
    return tuple(VolumeTrigger(i, i + trigger_start_index, time) for i, time in enumerate(times))


def cumulative_boundary_offset_seconds(
    event_latency_samples: float,
    boundaries: Iterable[tuple[float, float]],
    *,
    sampling_rate_hz: float,
) -> float:
    """Return removed-time offset for an event in processed EEGLAB samples.

    Each boundary tuple is (EEGLAB one-based latency, removed sample count).
    A boundary contributes after its latency; NaN/unknown durations fail closed.
    """
    if not math.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0:
        raise ValueError("sampling rate must be finite and positive")
    if not math.isfinite(event_latency_samples):
        raise ValueError("event latency must be finite")
    total = 0.0
    for latency, duration_samples in boundaries:
        if not math.isfinite(latency) or not math.isfinite(duration_samples):
            raise ValueError("boundary latency and duration must be finite")
        if duration_samples < 0:
            raise ValueError("boundary duration cannot be negative")
        if latency < event_latency_samples:
            total += duration_samples
    return total / sampling_rate_hz


def reconstruct_event_time_seconds(
    event_latency_samples: float,
    boundaries: Iterable[tuple[float, float]],
    *,
    sampling_rate_hz: float,
) -> float:
    """Map a processed EEGLAB event to original recording time (zero-based)."""
    if not math.isfinite(event_latency_samples) or event_latency_samples < 1:
        raise ValueError("EEGLAB event latency must be finite and one-based")
    return (event_latency_samples - 1.0) / sampling_rate_hz + cumulative_boundary_offset_seconds(
        event_latency_samples, boundaries, sampling_rate_hz=sampling_rate_hz
    )


def boundary_gap_intervals_seconds(
    boundaries: Iterable[tuple[float, float]], *, sampling_rate_hz: float
) -> tuple[tuple[float, float], ...]:
    """Return original-time gaps as (start, end), clipping only initial <0."""
    if not math.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0:
        raise ValueError("sampling rate must be finite and positive")
    rows = sorted((float(lat), float(dur)) for lat, dur in boundaries)
    result = []
    prior = 0.0
    for latency, duration in rows:
        if not math.isfinite(latency) or not math.isfinite(duration) or duration < 0:
            raise ValueError("unknown or invalid boundary metadata")
        start = max(0.0, (latency - 1.0) / sampling_rate_hz + prior)
        end = start + duration / sampling_rate_hz
        result.append((start, end))
        prior += duration / sampling_rate_hz
    return tuple(result)


def validate_standard_sform(
    *,
    sform_code: int,
    sform: Sequence[Sequence[float]],
    expected_code: int,
    expected_affine: Sequence[Sequence[float]],
    tolerance: float = 1e-5,
) -> None:
    """Require both a declared standard-space code and matching affine."""
    if sform_code != expected_code:
        raise ValueError("NIfTI sform code does not declare the expected standard space")
    if expected_code <= 0 or tolerance < 0:
        raise ValueError("expected transform code and tolerance are invalid")
    actual_rows = tuple(tuple(float(v) for v in row) for row in sform)
    expected_rows = tuple(tuple(float(v) for v in row) for row in expected_affine)
    if len(actual_rows) != 4 or len(expected_rows) != 4 or any(len(r) != 4 for r in actual_rows + expected_rows):
        raise ValueError("affines must be 4 by 4")
    for actual_row, expected_row in zip(actual_rows, expected_rows):
        for actual, expected in zip(actual_row, expected_row):
            if not math.isfinite(actual) or abs(actual - expected) > tolerance:
                raise ValueError("NIfTI sform does not match the expected template affine")


def eeg_unit_scale_to_microvolts(unit: str) -> float:
    """Return a single explicit scale factor into microvolts."""
    normalized = unit.strip().lower().replace("μ", "u").replace("µ", "u")
    if normalized in {"v", "volt", "volts"}:
        return 1_000_000.0
    if normalized in {"uv", "microvolt", "microvolts"}:
        return 1.0
    raise ValueError("EEG physical unit is unknown; refusing implicit conversion")


def window_is_within_segment(start: int, stop: int, segments: Iterable[tuple[int, int]]) -> bool:
    """Whether [start, stop) lies wholly inside one contiguous sample segment."""
    if start < 0 or stop <= start:
        return False
    return any(seg_start <= start and stop <= seg_stop for seg_start, seg_stop in segments)


def eligible_temporal_window_starts(
    onsets_seconds: Sequence[float],
    *,
    frame_count: int,
    tr_seconds: float,
    continuous_intervals: Iterable[tuple[float, float]],
    excluded_volume_indices: Iterable[int] = (),
    interval_tolerance_seconds: float = 0.01,
) -> tuple[int, ...]:
    """Find complete fixed-length windows inside one continuous physical-time interval.

    The final frame contributes one TR-wide acquisition bin. This rejects
    windows that only fit by comparing first/last onset while omitting the last
    frame's support, and rejects any candidate spanning a removed EEG interval.
    No missing timestamps are interpolated or manufactured.
    """
    times = tuple(float(t) for t in onsets_seconds)
    if frame_count <= 0 or frame_count > len(times):
        raise ValueError("frame_count must be positive and no longer than the timeline")
    if not math.isfinite(tr_seconds) or tr_seconds <= 0:
        raise ValueError("TR must be finite and positive")
    if not math.isfinite(interval_tolerance_seconds) or interval_tolerance_seconds < 0:
        raise ValueError("interval tolerance must be finite and nonnegative")
    if not all(math.isfinite(t) for t in times):
        raise ValueError("onset times must be finite")
    for left, right in zip(times, times[1:]):
        if abs((right - left) - tr_seconds) > interval_tolerance_seconds:
            raise ValueError("invalid temporal correspondence: onset gap differs from TR")
    excluded = frozenset(int(i) for i in excluded_volume_indices)
    if any(i < 0 or i >= len(times) for i in excluded):
        raise ValueError("excluded volume index is outside the timeline")
    intervals = tuple((float(a), float(b)) for a, b in continuous_intervals)
    if any(not math.isfinite(a) or not math.isfinite(b) or b <= a for a, b in intervals):
        raise ValueError("continuous intervals must have finite increasing bounds")

    valid = []
    for start in range(len(times) - frame_count + 1):
        stop = start + frame_count
        if any(i in excluded for i in range(start, stop)):
            continue
        support_end = times[stop - 1] + tr_seconds
        if any(times[start] >= left and support_end <= right for left, right in intervals):
            valid.append(start)
    return tuple(valid)


def max_disjoint_window_starts(starts: Iterable[int], *, frame_count: int) -> tuple[int, ...]:
    """Select the earliest maximum-cardinality set of equally sized disjoint windows."""
    if frame_count <= 0:
        raise ValueError("frame_count must be positive")
    ordered = sorted(set(int(s) for s in starts))
    if any(s < 0 for s in ordered):
        raise ValueError("window starts cannot be negative")
    selected = []
    for start in ordered:
        if not selected or start >= selected[-1] + frame_count:
            selected.append(start)
    return tuple(selected)
