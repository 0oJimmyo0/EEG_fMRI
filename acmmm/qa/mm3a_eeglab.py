"""Read and audit the timing fields of continuous EEGLAB MATLAB files.

Only metadata variables are loaded; the multichannel signal matrix is skipped.
EEGLAB defines ``EEG.event.latency`` in samples, links retained events to the
original ``EEG.urevent`` table, and records deleted-data discontinuities as
``boundary`` events with a duration when known. See:
https://eeglab.org/tutorials/ConceptsGuide/Data_Structures.html

SciPy's ``loadmat(variable_names=...)`` reads only the requested variables:
https://docs.scipy.org/doc/scipy/reference/generated/scipy.io.loadmat.html
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat

from acmmm.qa.recording_contract import boundary_gap_intervals_seconds


def _get(row: Any, name: str, default: Any = None) -> Any:
    if isinstance(row, Mapping):
        return row.get(name, default)
    return getattr(row, name, default)


def _text(value: Any) -> str:
    if value is None:
        return ""
    array = np.asarray(value).squeeze()
    if array.size == 0:
        return ""
    return str(array.item() if array.ndim == 0 else array)


def _number(value: Any) -> float:
    try:
        result = float(np.asarray(value).squeeze())
    except (TypeError, ValueError):
        return math.nan
    return result


def _rows(value: Any) -> tuple[Any, ...]:
    array = np.atleast_1d(value)
    return tuple(array.reshape(-1).tolist())


def _is_r128(row: Any) -> bool:
    return "R128" in (_text(_get(row, "type")) + " " + _text(_get(row, "code"))).upper()


def analyze_eeglab_events(
    event_rows: Sequence[Any],
    urevent_rows: Sequence[Any],
    *,
    sampling_rate_hz: float,
    sample_count: int,
    tr_seconds: float = 2.1,
    trigger_tolerance_seconds: float = 0.01,
) -> dict[str, Any]:
    """Reconstruct source event times and flag internal event/boundary conflicts.

    A NaN-duration boundary at the first data sample is recorded as an
    unresolved start marker, not converted into a gap duration. Any unknown
    internal boundary duration is a hard timing blocker. Retained scanner
    events are checked against their one-based ``urevent`` pointers and the
    cumulative durations of prior known boundaries; no timing correction is
    inferred or applied when these disagree.
    """
    if not math.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0 or sample_count <= 0:
        raise ValueError("sampling rate and sample count must be positive")
    if not math.isfinite(tr_seconds) or tr_seconds <= 0:
        raise ValueError("TR must be finite and positive")

    boundaries = []
    unknown_start = 0
    unknown_internal = 0
    for row in event_rows:
        if _text(_get(row, "type")).lower() != "boundary":
            continue
        latency = _number(_get(row, "latency"))
        duration = _number(_get(row, "duration"))
        if not math.isfinite(latency) or latency < 0.5:
            raise ValueError("boundary latency is missing or invalid")
        if not math.isfinite(duration):
            if latency <= 1.0:
                unknown_start += 1
            else:
                unknown_internal += 1
            continue
        if duration < 0:
            raise ValueError("boundary duration cannot be negative")
        boundaries.append((latency, duration))
    if unknown_internal:
        raise ValueError("internal boundary duration is unknown")

    boundaries.sort(key=lambda item: item[0])
    known_gap_seconds = sum(duration for _, duration in boundaries) / sampling_rate_hz
    gaps = boundary_gap_intervals_seconds(boundaries, sampling_rate_hz=sampling_rate_hz)
    physical_end = sample_count / sampling_rate_hz + known_gap_seconds
    continuous = []
    cursor = 0.0
    for start, end in gaps:
        if end > physical_end + 1.0 / sampling_rate_hz:
            raise ValueError("boundary gap exceeds reconstructed recording duration")
        if start > cursor:
            continuous.append((cursor, min(start, physical_end)))
        cursor = max(cursor, end)
    if cursor < physical_end:
        continuous.append((cursor, physical_end))

    original_marker_rows = [
        (index + 1, row)
        for index, row in enumerate(urevent_rows)
        if _is_r128(row)
    ]
    marker_latencies = [_number(_get(row, "latency")) for _, row in original_marker_rows]
    if not marker_latencies or not all(math.isfinite(value) for value in marker_latencies):
        raise ValueError("original scanner marker latency is missing or invalid")
    marker_order = np.argsort(np.asarray(marker_latencies), kind="stable")
    original_marker_rows = [original_marker_rows[int(i)] for i in marker_order]
    marker_latencies = [marker_latencies[int(i)] for i in marker_order]
    marker_times = tuple((latency - 1.0) / sampling_rate_hz for latency in marker_latencies)
    for left, right in zip(marker_times, marker_times[1:]):
        if abs((right - left) - tr_seconds) > trigger_tolerance_seconds:
            raise ValueError("original scanner markers are irregular or missing")

    original_marker_indices = {index for index, _ in original_marker_rows}
    retained_indices = set()
    residual_samples = []
    for row in event_rows:
        if not _is_r128(row):
            continue
        pointer = _number(_get(row, "urevent"))
        latency = _number(_get(row, "latency"))
        if not math.isfinite(pointer) or pointer < 1 or pointer != round(pointer):
            raise ValueError("retained scanner event has an invalid urevent pointer")
        pointer_int = int(pointer)
        if pointer_int > len(urevent_rows) or pointer_int not in original_marker_indices:
            raise ValueError("retained scanner event does not point to an original R128 event")
        if not math.isfinite(latency):
            raise ValueError("retained scanner event latency is invalid")
        original_latency = _number(_get(urevent_rows[pointer_int - 1], "latency"))
        cumulative = sum(duration for boundary_latency, duration in boundaries
                         if boundary_latency < latency)
        residual_samples.append(original_latency - latency - cumulative)
        retained_indices.add(pointer_int)

    missing_indices = original_marker_indices - retained_indices
    missing_in_gap = 0
    for index, row in original_marker_rows:
        if index not in missing_indices:
            continue
        time = (_number(_get(row, "latency")) - 1.0) / sampling_rate_hz
        if any(start <= time <= end for start, end in gaps):
            missing_in_gap += 1

    residual = np.asarray(residual_samples, dtype=float)
    residual_unique = tuple(float(value) for value in np.unique(np.round(residual, 6)))
    return {
        "sampling_rate_hz": float(sampling_rate_hz),
        "sample_count": int(sample_count),
        "processed_duration_seconds": float(sample_count / sampling_rate_hz),
        "known_gap_count": len(boundaries),
        "known_gap_seconds": float(known_gap_seconds),
        "unknown_start_boundary_markers": int(unknown_start),
        "unknown_internal_boundary_markers": int(unknown_internal),
        "physical_duration_from_known_gaps_seconds": float(physical_end),
        "continuous_intervals_seconds": tuple(continuous),
        "original_marker_count": len(original_marker_rows),
        "retained_marker_count": len(retained_indices),
        "missing_original_marker_count": len(missing_indices),
        "missing_original_markers_in_known_gaps": int(missing_in_gap),
        "original_marker_times_seconds": marker_times,
        "retained_event_mapping_residual_samples_unique": residual_unique,
        "retained_event_mapping_consistent": bool(np.allclose(residual, 0.0, rtol=0, atol=1e-6)),
    }


def retained_r128_sample_map(
    event_rows: Sequence[Any],
    urevent_rows: Sequence[Any],
    *,
    sampling_rate_hz: float,
    sample_count: int,
    tr_seconds: float = 2.1,
    trigger_tolerance_seconds: float = 0.01,
) -> tuple[int | None, ...]:
    """Map each original R128 ordinal to its retained zero-based sample.

    ``None`` marks an original trigger absent from the processed stream. The
    caller must keep such physical gaps and may not synthesize a sample index.
    This mapping is accepted only when the complete source timeline audit has
    regular original triggers, known internal boundary durations, and zero
    retained-event/urevent residual.
    """
    audit = analyze_eeglab_events(
        event_rows,
        urevent_rows,
        sampling_rate_hz=sampling_rate_hz,
        sample_count=sample_count,
        tr_seconds=tr_seconds,
        trigger_tolerance_seconds=trigger_tolerance_seconds,
    )
    if not audit["retained_event_mapping_consistent"]:
        raise ValueError("retained R128 event/urevent mapping is not exact")

    original_markers = [
        (index + 1, row)
        for index, row in enumerate(urevent_rows)
        if _is_r128(row)
    ]
    original_markers.sort(key=lambda item: _number(_get(item[1], "latency")))
    ordinal_by_pointer = {pointer: ordinal for ordinal, (pointer, _) in enumerate(original_markers)}
    samples: list[int | None] = [None] * len(original_markers)
    for row in event_rows:
        if not _is_r128(row):
            continue
        pointer_value = _number(_get(row, "urevent"))
        latency = _number(_get(row, "latency"))
        if not math.isfinite(pointer_value) or pointer_value != round(pointer_value):
            raise ValueError("retained R128 event has an invalid original-event pointer")
        pointer = int(pointer_value)
        if pointer not in ordinal_by_pointer:
            raise ValueError("retained R128 event does not map to an original scanner marker")
        sample = int(round(latency - 1.0))
        if sample < 0 or sample >= sample_count:
            raise ValueError("retained R128 event sample lies outside the processed signal")
        ordinal = ordinal_by_pointer[pointer]
        if samples[ordinal] is not None:
            raise ValueError("original R128 marker has duplicate retained events")
        samples[ordinal] = sample
    return tuple(samples)


def read_eeglab_timing_metadata(
    set_path: str | Path,
    *,
    tr_seconds: float = 2.1,
    trigger_tolerance_seconds: float = 0.01,
) -> dict[str, Any]:
    """Load only EEGLAB timing variables, not the high-dimensional data array."""
    contents = loadmat(
        str(set_path),
        struct_as_record=False,
        squeeze_me=True,
        variable_names=("srate", "pnts", "event", "urevent"),
        verify_compressed_data_integrity=True,
    )
    required = {"srate", "pnts", "event", "urevent"}
    if not required.issubset(contents):
        raise ValueError("EEGLAB file lacks required timing fields")
    return analyze_eeglab_events(
        _rows(contents["event"]),
        _rows(contents["urevent"]),
        sampling_rate_hz=_number(contents["srate"]),
        sample_count=int(round(_number(contents["pnts"]))),
        tr_seconds=tr_seconds,
        trigger_tolerance_seconds=trigger_tolerance_seconds,
    )
