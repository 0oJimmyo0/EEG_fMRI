#!/usr/bin/env python3
"""PB-N3A WEAR independent feature stores and separate scoring interface.

This module performs schema/temporal metadata handling only. Processed feature
computation is offline; no physical sensor/camera acquisition is implemented.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

TOL = 1e-10


def _is_int(value: object) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _as_int(value: object, name: str) -> int:
    if not _is_int(value):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def official_window_starts(n_samples: int, window_size: int, overlap_percent: int = 50) -> np.ndarray:
    """Reproduce official WEAR `sliding_window_samples` window starts exactly.

    Official loop uses `while curr < len(data) - win_len` and overlap is a
    percentage integer. With 50 samples / 50% overlap, step is 25 samples.
    """
    n = _as_int(n_samples, "n_samples")
    win = _as_int(window_size, "window_size")
    ov = _as_int(overlap_percent, "overlap_percent")
    if n < 1 or win < 1 or not (0 <= ov < 100):
        raise ValueError("invalid window parameters")
    if ((ov / 100.0) * win) % 1 != 0:
        raise ValueError("official helper requires integer overlapping elements for frozen config")
    step = win - int((ov / 100.0) * win)
    starts: List[int] = []
    curr = 0
    limit = n - win
    while curr < limit:
        starts.append(curr)
        curr += step
    return np.asarray(starts, dtype=np.int64)


def support_from_window_starts(starts_s: np.ndarray, window_duration_s: float) -> Tuple[np.ndarray, np.ndarray]:
    starts = np.asarray(starts_s, dtype=np.float64)
    if starts.ndim != 1 or starts.size == 0 or not np.isfinite(starts).all():
        raise ValueError("starts_s must be non-empty finite 1-D")
    dur = float(window_duration_s)
    if not math.isfinite(dur) or dur <= 0:
        raise ValueError("window_duration_s must be positive finite")
    ends = starts + dur
    return starts.copy(), ends


def uniform_support(T: int, window_duration_s: float = 1.0, stride_s: float = 0.5, start_offset_s: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    t = _as_int(T, "T")
    w = float(window_duration_s)
    s = float(stride_s)
    o = float(start_offset_s)
    if t < 1 or not all(math.isfinite(x) for x in (w, s, o)) or w <= 0 or s <= 0:
        raise ValueError("invalid uniform support parameters")
    starts = o + np.arange(t, dtype=np.float64) * s
    return starts.copy(), (starts + w).copy()


@dataclass(frozen=True)
class SupportMetadata:
    support_start_s: np.ndarray
    support_end_s: np.ndarray
    earliest_availability_s: np.ndarray
    window_end_provenance_verified: bool
    unknown_or_noncausal_support: bool

    def validate(self, T: int) -> None:
        for name, arr in (
            ("support_start_s", self.support_start_s),
            ("support_end_s", self.support_end_s),
            ("earliest_availability_s", self.earliest_availability_s),
        ):
            if not isinstance(arr, np.ndarray) or arr.shape != (T,) or not np.issubdtype(arr.dtype, np.number):
                raise ValueError(f"{name} must be numeric shape ({T},)")
            if not np.isfinite(arr).all():
                raise ValueError(f"{name} must be finite")
        if np.any(self.support_end_s <= self.support_start_s):
            raise ValueError("support intervals must have positive duration")
        if np.any(self.support_start_s[1:] <= self.support_start_s[:-1]):
            raise ValueError("support starts must be strictly increasing")
        if np.any(self.earliest_availability_s < self.support_end_s - TOL):
            raise ValueError("earliest availability cannot precede support end")
        if not isinstance(self.window_end_provenance_verified, bool) or not isinstance(self.unknown_or_noncausal_support, bool):
            raise ValueError("provenance flags must be bool")
        if not self.window_end_provenance_verified and np.any(np.abs(self.earliest_availability_s - self.support_end_s) <= TOL):
            raise ValueError("window-end availability requires verified provenance; provide later explicit availability otherwise")


class ProcessedFeatureStore:
    """One participant/modality processed feature store with explicit timing metadata."""

    def __init__(
        self,
        participant_id: str,
        modality: str,
        features: np.ndarray,
        support: SupportMetadata,
        *,
        dtype_expected: Optional[str] = "float64",
        source_path: Optional[str] = None,
    ) -> None:
        if not isinstance(participant_id, str) or not participant_id:
            raise ValueError("participant_id must be a non-empty string")
        if modality not in ("inertial", "visual"):
            raise ValueError("modality must be 'inertial' or 'visual'")
        arr = np.asarray(features)
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
            raise ValueError("features must be 2-D non-empty [T,D]")
        if dtype_expected is not None and str(arr.dtype) != dtype_expected:
            raise ValueError(f"features dtype {arr.dtype} != expected {dtype_expected}")
        if not np.issubdtype(arr.dtype, np.number):
            raise ValueError("features must be numeric")
        if not np.isfinite(arr).all():
            raise ValueError("features must be finite")
        support.validate(arr.shape[0])
        self.participant_id = participant_id
        self.modality = modality
        self.features = arr.copy()
        self.features.setflags(write=False)
        self.T, self.D = (int(arr.shape[0]), int(arr.shape[1]))
        self.support_start_s = np.asarray(support.support_start_s, dtype=np.float64).copy()
        self.support_end_s = np.asarray(support.support_end_s, dtype=np.float64).copy()
        self.earliest_availability_s = np.asarray(support.earliest_availability_s, dtype=np.float64).copy()
        self.support_start_s.setflags(write=False)
        self.support_end_s.setflags(write=False)
        self.earliest_availability_s.setflags(write=False)
        self.window_end_provenance_verified = support.window_end_provenance_verified
        self.unknown_or_noncausal_support = support.unknown_or_noncausal_support
        self.source_path = source_path
        self.read_count = 0
        self.read_rows: List[int] = []

    @property
    def T_(self) -> int:
        return self.T

    @property
    def D_(self) -> int:
        return self.D

    def read_row(self, row: int) -> np.ndarray:
        """Explicit data-layer materialization (never called by policy view)."""
        r = _as_int(row, "row")
        if r < 0 or r >= self.T:
            raise ValueError("feature row out of range")
        self.read_count += 1
        self.read_rows.append(r)
        return np.array(self.features[r], dtype=np.float64, copy=True)

    def timing_signature(self) -> Dict[str, object]:
        return {
            "participant": self.participant_id,
            "modality": self.modality,
            "T": self.T,
            "D": self.D,
            "window_end_provenance_verified": self.window_end_provenance_verified,
            "unknown_or_noncausal_support": self.unknown_or_noncausal_support,
            "support_start_first": float(self.support_start_s[0]),
            "support_end_last": float(self.support_end_s[-1]),
            "earliest_availability_last": float(self.earliest_availability_s[-1]),
        }
        # Read counts intentionally excluded from timing metadata.

    @classmethod
    def from_npy(
        cls,
        path: str,
        participant_id: str,
        modality: str,
        support: SupportMetadata,
        *,
        dtype_expected: Optional[str] = "float64",
    ) -> "ProcessedFeatureStore":
        filename = os.path.basename(path)
        if filename != f"{participant_id}.npy":
            raise ValueError("feature filename does not match participant identity")
        arr = np.load(path, allow_pickle=False)
        return cls(participant_id, modality, arr, support, dtype_expected=dtype_expected, source_path=path)


@dataclass(frozen=True)
class AnnotationInterval:
    start_s: float
    end_s: float
    label: str
    label_id: int


@dataclass(frozen=True)
class ParticipantAnnotations:
    participant_id: str
    subset: str
    duration_s: float
    fps: int
    intervals: Tuple[AnnotationInterval, ...]


class WearAnnotationStore:
    """Separate annotation/scoring interface; never accepted by policy session/view."""

    BACKGROUND_LABEL = "null"
    NUM_ACTIVITY_CLASSES = 18

    def __init__(self, path: str) -> None:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, dict) or not all(k in raw for k in ("version", "database", "label_dict")):
            raise ValueError("annotation JSON missing required keys")
        self.label_dict: Dict[str, int] = {str(k): int(v) for k, v in raw["label_dict"].items()}
        if len(self.label_dict) != self.NUM_ACTIVITY_CLASSES or sorted(self.label_dict.values()) != list(range(18)):
            raise ValueError("unexpected WEAR label dictionary")
        self.participants: Dict[str, ParticipantAnnotations] = {}
        for sid, entry in raw["database"].items():
            if not isinstance(entry, dict) or not all(k in entry for k in ("subset", "duration", "fps", "annotations")):
                raise ValueError(f"malformed participant entry {sid}")
            intervals = []
            last_end = -float("inf")
            for ann in entry["annotations"]:
                start, end = ann["segment"]
                start_f, end_f = float(start), float(end)
                if not (math.isfinite(start_f) and math.isfinite(end_f)) or start_f < 0 or end_f < start_f:
                    raise ValueError(f"invalid annotation segment for {sid}")
                if start_f < last_end - TOL:
                    raise ValueError(f"annotations not chronological/non-overlapping for {sid}")
                label = str(ann["label"])
                if label not in self.label_dict:
                    raise ValueError(f"unknown label {label}")
                label_id = int(ann["label_id"])
                if label_id != self.label_dict[label]:
                    raise ValueError("label/label_id inconsistency")
                intervals.append(AnnotationInterval(start_f, end_f, label, label_id))
                last_end = end_f
            self.participants[str(sid)] = ParticipantAnnotations(
                str(sid), str(entry["subset"]), float(entry["duration"]), int(entry["fps"]), tuple(intervals)
            )

    def participant_ids(self) -> List[str]:
        return sorted(self.participants.keys(), key=lambda x: int(x.split("_")[-1]))

    def get(self, participant_id: str) -> ParticipantAnnotations:
        if participant_id not in self.participants:
            raise ValueError("unknown participant in annotation store")
        return self.participants[participant_id]

    def intervals(self, participant_id: str) -> Tuple[AnnotationInterval, ...]:
        return self.get(participant_id).intervals

    def background_intervals(self, participant_id: str) -> List[Tuple[float, float]]:
        p = self.get(participant_id)
        out: List[Tuple[float, float]] = []
        cursor = 0.0
        for iv in p.intervals:
            if iv.start_s > cursor + TOL:
                out.append((cursor, iv.start_s))
            cursor = max(cursor, iv.end_s)
        if p.duration_s > cursor + TOL:
            out.append((cursor, p.duration_s))
        return out

    def label_at(self, participant_id: str, start_s: float, end_s: float) -> str:
        """Return a unique activity label if window overlaps >=half with one class else null."""
        p = self.get(participant_id)
        a, b = float(start_s), float(end_s)
        if not (math.isfinite(a) and math.isfinite(b)) or b <= a:
            raise ValueError("invalid scoring interval")
        overlaps: Dict[str, float] = {}
        for iv in p.intervals:
            ov = max(0.0, min(b, iv.end_s) - max(a, iv.start_s))
            if ov > 0:
                overlaps[iv.label] = overlaps.get(iv.label, 0.0) + ov
        if not overlaps:
            return self.BACKGROUND_LABEL
        best_label, best_ov = max(overlaps.items(), key=lambda kv: (kv[1], kv[0]))
        return best_label if best_ov >= 0.5 * (b - a) - TOL else self.BACKGROUND_LABEL
