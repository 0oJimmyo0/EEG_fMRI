"""Fail-closed candidate construction for the bounded MM-3A protocol.

This module handles only timing eligibility. It does not infer missing events,
select a timing convention, score representations, or treat overlapping
windows as independent. C0/C5 are sensitivity mappings specified in the
approved MM-3A stage contract.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence


def validate_mm3a_eeg_feature_scope(scope: Mapping[str, object], *, role: str) -> None:
    """Fail closed on the fresh CPU-only EEG feature-preparation receipt."""
    if scope.get("status") != "FRESH_MM3A_EEG_FEATURE_PREPARATION_AUTHORIZED":
        raise ValueError("fresh MM-3A EEG feature-preparation scope is required")
    if scope.get("stage") != "MM-3A" or scope.get("manifest_sha256") != (
        "b9a84567b8f4f621d7018b18ce938f3a79b7c223c65aa2837df5339dc3258a68"
    ):
        raise ValueError("scope receipt is outside the exact approved MM-3A manifest")
    roles = scope.get("roles_authorized")
    if not isinstance(roles, list) or role not in roles or role not in {"DEV-0", "DEV-1"}:
        raise ValueError("role is outside the approved CPU feature-preparation scope")
    if scope.get("reserved_participants_access") != "DENIED":
        raise ValueError("reserved participant access must remain denied")
    if scope.get("transfer_bytes") != 0 or scope.get("checkpoint_bytes") != 0 or scope.get("gpu_hours") != 0:
        raise ValueError("CPU feature-preparation scope cannot transfer assets or use GPUs")
    if (int(scope.get("cpu_max_cores", 0)) > 8
            or float(scope.get("cpu_max_allocated_core_hours", 0)) > 32
            or float(scope.get("cpu_max_elapsed_job_hours", 0)) > 4
            or int(scope.get("working_storage_bytes_cap", 0)) > 5_000_000_000):
        raise ValueError("scope receipt exceeds the approved MM-3A resource ceilings")


def validate_trigger_timeline(
    times_seconds: Sequence[float], *, tr_seconds: float, tolerance_seconds: float = 0.01
) -> tuple[float, ...]:
    """Validate a complete observed trigger sequence without filling gaps."""
    times = tuple(float(value) for value in times_seconds)
    if not times or not math.isfinite(tr_seconds) or tr_seconds <= 0:
        raise ValueError("trigger timeline and positive TR are required")
    if not math.isfinite(tolerance_seconds) or tolerance_seconds < 0:
        raise ValueError("trigger tolerance must be finite and nonnegative")
    if not all(math.isfinite(value) for value in times):
        raise ValueError("trigger timeline contains nonfinite timestamps")
    for left, right in zip(times, times[1:]):
        if abs((right - left) - tr_seconds) > tolerance_seconds:
            raise ValueError("observed trigger timeline is irregular or has a missing event")
    return times


def common_mapping_start_domain(
    *,
    n_bold_volumes: int,
    n_observed_triggers: int,
    frame_count: int = 20,
    mapping_offsets: Sequence[int] = (0, 5),
) -> tuple[int, ...]:
    """Return BOLD starts available under every requested trigger offset."""
    if any(not isinstance(offset, int) for offset in mapping_offsets):
        raise ValueError("mapping offsets must be integer indices")
    offsets = tuple(mapping_offsets)
    if n_bold_volumes <= 0 or n_observed_triggers <= 0 or frame_count <= 0:
        raise ValueError("volume, trigger, and context counts must be positive")
    if not offsets or any(offset < 0 for offset in offsets):
        raise ValueError("mapping offsets must be nonempty and nonnegative")
    last_bold_start = n_bold_volumes - frame_count
    # Every volume in the full fMRI context needs its own observed trigger.
    # Checking only the first trigger would silently permit an incomplete tail.
    last_trigger_start = n_observed_triggers - frame_count - max(offsets)
    last = min(last_bold_start, last_trigger_start)
    return tuple(range(last + 1)) if last >= 0 else ()


def support_is_eligible(
    start_seconds: float,
    *,
    support_seconds: float,
    continuous_intervals: Iterable[tuple[float, float]],
    edge_margin_seconds: float = 1.0,
) -> bool:
    """Require full model support plus margins inside one measured segment."""
    start = float(start_seconds)
    duration = float(support_seconds)
    margin = float(edge_margin_seconds)
    if not all(math.isfinite(value) for value in (start, duration, margin)):
        raise ValueError("support values must be finite")
    if duration <= 0 or margin < 0:
        raise ValueError("support duration must be positive and margin nonnegative")
    end = start + duration
    intervals = tuple((float(left), float(right)) for left, right in continuous_intervals)
    if any(not math.isfinite(left) or not math.isfinite(right) or right <= left
           for left, right in intervals):
        raise ValueError("continuous intervals must have finite increasing bounds")
    return any(left + margin <= start and end <= right - margin
               for left, right in intervals)


def common_eligible_bold_starts(
    *,
    n_bold_volumes: int,
    observed_trigger_times_seconds: Sequence[float],
    tr_seconds: float,
    continuous_intervals_by_mapping: Sequence[Iterable[tuple[float, float]]],
    mapping_offsets: Sequence[int] = (0, 5),
    frame_count: int = 20,
    edge_margin_seconds: float = 1.0,
    trigger_tolerance_seconds: float = 0.01,
) -> tuple[int, ...]:
    """Construct one matched BOLD-start set eligible under all mappings.

    The same BOLD target start must have a complete fMRI context and complete
    EEG-side physical support under each requested scanner-index mapping. No
    trigger time is synthesized and no context crossing a gap is retained.
    """
    times = validate_trigger_timeline(
        observed_trigger_times_seconds,
        tr_seconds=tr_seconds,
        tolerance_seconds=trigger_tolerance_seconds,
    )
    if any(not isinstance(offset, int) for offset in mapping_offsets):
        raise ValueError("mapping offsets must be integer indices")
    offsets = tuple(mapping_offsets)
    intervals_by_mapping = tuple(tuple(x) for x in continuous_intervals_by_mapping)
    if len(intervals_by_mapping) != len(offsets):
        raise ValueError("one continuous-interval list is required per mapping")
    domain = common_mapping_start_domain(
        n_bold_volumes=n_bold_volumes,
        n_observed_triggers=len(times),
        frame_count=frame_count,
        mapping_offsets=offsets,
    )
    support = frame_count * tr_seconds
    eligible = []
    for bold_start in domain:
        valid = True
        for offset, intervals in zip(offsets, intervals_by_mapping):
            trigger_index = bold_start + offset
            if not support_is_eligible(
                times[trigger_index],
                support_seconds=support,
                continuous_intervals=intervals,
                edge_margin_seconds=edge_margin_seconds,
            ):
                valid = False
                break
        if valid:
            eligible.append(bold_start)
    return tuple(eligible)
