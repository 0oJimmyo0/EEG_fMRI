#!/usr/bin/env python3
"""PB-N3B development-only WEAR data access, labels and campaign config.

PB-N1/N2/N3A files are read-only dependencies; no PB-N3A file is modified.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PBN3A_DIR = os.path.abspath(os.path.join(HERE, "..", "pbn3a"))
if PBN3A_DIR not in sys.path:
    sys.path.insert(0, PBN3A_DIR)

PRIVATE_PARENT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
PBN3A_PRIV = os.path.join(PRIVATE_PARENT, "pbn3a")
PBN3B_PRIV = os.path.join(PRIVATE_PARENT, "pbn3b")
CAMPAIGN_SPEC = os.path.join(HERE, "CMJ_PBN3B_CAMPAIGN_SPEC_FROZEN.json")
ANNOTATION_PATH = os.path.join(PBN3A_PRIV, "annotations", "60fps", "wear_split_1.json")
DEV_PARTICIPANTS = [f"sbj_{p}" for p in range(1, 18)]
GROUPS = {
    "G0": ["sbj_1", "sbj_5", "sbj_9", "sbj_13", "sbj_17"],
    "G1": ["sbj_2", "sbj_6", "sbj_10", "sbj_14"],
    "G2": ["sbj_3", "sbj_7", "sbj_11", "sbj_15"],
    "G3": ["sbj_4", "sbj_8", "sbj_12", "sbj_16"],
}
WINDOW_S = 1.0
STRIDE_S = 0.5
NUM_CLASSES = 19
NULL_CLASS = 0

# Expected verified shapes from PB-N3B acquisition manifest/receipt.
EXPECTED_T = {
    1: 5554, 2: 7126, 3: 8340, 4: 6381, 5: 4299, 6: 5005, 7: 5704, 8: 4988, 9: 4330,
    10: 7968, 11: 4442, 12: 6538, 13: 7954, 14: 6400, 15: 5204, 16: 7018, 17: 6180,
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_campaign_spec() -> dict:
    with open(CAMPAIGN_SPEC, "r", encoding="utf-8") as f:
        spec = json.load(f)
    if spec.get("status") != "FROZEN_BEFORE_PREDICTIVE_SCORING":
        raise ValueError("campaign spec not frozen")
    return spec


def rotations() -> List[dict]:
    out = []
    for k in range(4):
        out.append({
            "rotation": k,
            "evaluation_group": f"G{k}",
            "policy_fit_group": f"G{(k + 1) % 4}",
            "backbone_train_groups": [f"G{(k + 2) % 4}", f"G{(k + 3) % 4}"],
            "evaluation": list(GROUPS[f"G{k}"]),
            "policy_fit": list(GROUPS[f"G{(k + 1) % 4}"]),
            "backbone_train": sorted(GROUPS[f"G{(k + 2) % 4}"] + GROUPS[f"G{(k + 3) % 4}"], key=lambda s: int(s.split("_")[1])),
        })
    return out


def participant_num(participant: str) -> int:
    if not isinstance(participant, str) or not participant.startswith("sbj_"):
        raise ValueError("invalid participant id")
    n = int(participant.split("_")[1])
    if n not in EXPECTED_T:
        raise ValueError("participant not authorized in development cohort 1..17")
    return n


def feature_path(participant: str, modality: str) -> str:
    n = participant_num(participant)
    if modality == "inertial":
        rel = f"processed/inertial_features/50hz/60_frames_30_stride/{participant}.npy"
        root = PBN3A_PRIV if n in (1, 2) else PBN3B_PRIV
        if n in (1, 2):
            return os.path.join(root, rel)
        return os.path.join(PBN3B_PRIV, "features", "inertial", "50hz", "60_frames_30_stride", f"{participant}.npy")
    if modality == "visual":
        rel = f"processed/i3d_features/60fps/60_frames_30_stride/{participant}.npy"
        if n in (1, 2):
            return os.path.join(PBN3A_PRIV, rel)
        return os.path.join(PBN3B_PRIV, "features", "i3d", "60fps", "60_frames_30_stride", f"{participant}.npy")
    raise ValueError("modality must be inertial or visual")


def temporal_support(T: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t = np.arange(int(T), dtype=np.float64)
    starts = STRIDE_S * t
    ends = starts + WINDOW_S
    midpoints = starts + 0.5 * WINDOW_S
    return starts, ends, ends.copy(), midpoints


def load_feature_array(participant: str, modality: str, mmap: bool = False) -> np.ndarray:
    n = participant_num(participant)
    path = feature_path(participant, modality)
    if not os.path.isfile(path):
        raise FileNotFoundError("authorized feature file missing")
    arr = np.load(path, allow_pickle=False, mmap_mode="r" if mmap else None)
    expected_shape = (EXPECTED_T[n], 600 if modality == "inertial" else 2048)
    if tuple(arr.shape) != expected_shape:
        raise ValueError(f"shape mismatch {arr.shape} != {expected_shape}")
    if arr.dtype != np.float64:
        raise ValueError("expected float64 source feature array")
    if not mmap:
        if not np.isfinite(arr).all():
            raise ValueError("non-finite features")
        arr = arr.copy()
        arr.setflags(write=False)
    return arr


class DevAnnotationStore:
    """PB-N3B annotation wrapper: half-open intervals and midpoint labels.

    Reads the PB-N3A first-split annotation JSON read-only. Only participants
    sbj_1..sbj_17 are accessible; sbj_0 is never exposed.
    """

    def __init__(self, path: str = ANNOTATION_PATH):
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if set(raw.keys()) != {"version", "database", "label_dict"}:
            raise ValueError("unexpected annotation JSON schema")
        label_dict = {str(k): int(v) for k, v in raw["label_dict"].items()}
        if len(label_dict) != 18 or sorted(label_dict.values()) != list(range(18)):
            raise ValueError("unexpected WEAR label dictionary")
        self.label_dict = label_dict
        self.class_names = ["null"] + [k for k, _ in sorted(label_dict.items(), key=lambda kv: kv[1])]
        self.duration_s: Dict[str, float] = {}
        self.intervals: Dict[str, List[Tuple[float, float, int]]] = {}
        for participant in DEV_PARTICIPANTS:
            if participant not in raw["database"]:
                raise ValueError(f"missing development participant {participant}")
            entry = raw["database"][participant]
            if entry.get("subset") != "Training":
                raise ValueError(f"{participant} is not Training subset in first split")
            dur = float(entry["duration"])
            if not np.isfinite(dur) or dur <= 0:
                raise ValueError("invalid duration")
            parsed: List[Tuple[float, float, int]] = []
            last_end = -float("inf")
            for ann in entry["annotations"]:
                seg = ann["segment"]
                if not (isinstance(seg, list) and len(seg) == 2):
                    raise ValueError("malformed segment")
                start, end = float(seg[0]), float(seg[1])
                if not (np.isfinite(start) and np.isfinite(end)) or start < 0 or end <= start:
                    raise ValueError("invalid annotation interval")
                if start < last_end:
                    raise ValueError(f"conflicting overlapping annotations for {participant}")
                label = str(ann["label"])
                if label not in label_dict:
                    raise ValueError("unknown annotation label")
                if int(ann["label_id"]) != label_dict[label]:
                    raise ValueError("label_id mismatch")
                cls = int(ann["label_id"]) + 1
                parsed.append((start, end, cls))
                last_end = end
            self.duration_s[participant] = dur
            self.intervals[participant] = parsed
        self.path = path
        self.sha256 = sha256_file(path)

    def labels_for_T(self, participant: str, T: int) -> np.ndarray:
        n = participant_num(participant)
        if int(T) != EXPECTED_T[n]:
            raise ValueError("row count does not match expected participant length")
        _, _, _, midpoints = temporal_support(T)
        labels = np.zeros(int(T), dtype=np.int64)
        intervals = self.intervals[participant]
        # Annotations are sorted/non-overlapping; verify midpoint containment.
        for idx, mid in enumerate(midpoints):
            found = None
            for start, end, cls in intervals:
                if start <= mid < end:
                    if found is not None:
                        raise ValueError("conflicting overlapping midpoint labels")
                    found = cls
            if found is not None:
                labels[idx] = found
        return labels

    def background_labels(self, participant: str, T: int) -> np.ndarray:
        return self.labels_for_T(participant, T) == NULL_CLASS


class WearDevRepository:
    """Read-only development cohort accessor; never exposes sbj_0 or test data."""

    def __init__(self):
        self.annotations = DevAnnotationStore()
        self._label_cache: Dict[str, np.ndarray] = {}

    def get_labels(self, participant: str) -> np.ndarray:
        n = participant_num(participant)
        T = EXPECTED_T[n]
        if participant not in self._label_cache:
            lab = self.annotations.labels_for_T(participant, T)
            lab.setflags(write=False)
            self._label_cache[participant] = lab
        return self._label_cache[participant]

    def get_inertial(self, participant: str, mmap: bool = False) -> np.ndarray:
        return load_feature_array(participant, "inertial", mmap=mmap)

    def get_visual(self, participant: str, mmap: bool = False) -> np.ndarray:
        return load_feature_array(participant, "visual", mmap=mmap)

    def get_participant(self, participant: str) -> dict:
        n = participant_num(participant)
        inertial = np.array(self.get_inertial(participant), dtype=np.float32, copy=True)
        visual = np.array(self.get_visual(participant), dtype=np.float32, copy=True)
        labels = np.array(self.get_labels(participant), dtype=np.int64, copy=True)
        if inertial.shape[0] != EXPECTED_T[n] or visual.shape[0] != EXPECTED_T[n] or labels.shape[0] != EXPECTED_T[n]:
            raise ValueError("participant row count mismatch")
        return {
            "participant": participant, "participant_num": n, "T": EXPECTED_T[n],
            "inertial_raw_float32": inertial, "visual_raw_float32": visual, "labels": labels,
        }
