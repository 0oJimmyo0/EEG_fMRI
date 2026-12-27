#!/usr/bin/env python3
"""PB-R1A common constants, rotations, temporal labels, and sampling manifests.

All manifest construction is label-blind and feature-blind: only participant
sampled lengths, integer block indices, and seeded RNG keys are used. No video
or IMU feature array is opened by manifest construction.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion"
PUBLIC_ROOT = os.path.join(REPO_ROOT, "acmmm", "paper_b")
STAGE_PUBLIC = os.path.join(PUBLIC_ROOT, "pbr1a")
PAPER_B_PRIVATE = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
PBN3A_PRIV = os.path.join(PAPER_B_PRIVATE, "pbn3a")
PBN3B_PRIV = os.path.join(PAPER_B_PRIVATE, "pbn3b")
PRIVATE_ROOT = os.path.join(PAPER_B_PRIVATE, "pbr1a")
ANNOTATION_PATH = os.path.join(PBN3A_PRIV, "annotations", "60fps", "wear_split_1.json")
ANNOTATION_SHA = "83aac59f8a86d863ccd4dc23867bed59c9f6d2f97cb030937bcd33537ad8f793"
PBN3B_VERIFICATION_SUMMARY = os.path.join(PUBLIC_ROOT, "pbn3b", "CMJ_PBN3B_DATA_VERIFICATION_SUMMARY.json")
PBN3A_PROVENANCE = os.path.join(PUBLIC_ROOT, "pbn3a", "CMJ_PBN3A_SOURCE_PROVENANCE_MATRIX.json")

PARTICIPANTS = [f"sbj_{i}" for i in range(1, 18)]
SEEDS = [42, 1027, 3407, 67, 666]
N_ROTATIONS = 17
ROLE_POSITIONS = {
    "imu_only": [1, 2, 3, 4, 5],
    "video_labeled": [6, 7, 8, 9, 10],
    "paired_anchor": [11, 12, 13],
    "eval": [14, 15, 16, 17],
}
ROLE_ORDER = ("imu_only", "video_labeled", "paired_anchor", "eval")
EXPECTED_T = {
    "sbj_1": 5554, "sbj_2": 7126, "sbj_3": 8340, "sbj_4": 6381, "sbj_5": 4299,
    "sbj_6": 5005, "sbj_7": 5704, "sbj_8": 4988, "sbj_9": 4330, "sbj_10": 7968,
    "sbj_11": 4442, "sbj_12": 6538, "sbj_13": 7954, "sbj_14": 6400, "sbj_15": 5204,
    "sbj_16": 7018, "sbj_17": 6180,
}
EXPECTED_D = {"inertial": 600, "visual": 2048}
ORIGINAL_STEP_S = 0.5
WINDOW_S = 1.0
SAMPLED_STEP_S = 1.0
NUM_CLASSES = 19
BACKGROUND_CLASS = 0
ACTIVITY_CLASSES = 18
LABELS_ALL = list(range(NUM_CLASSES))
LABELS_FG = list(range(1, NUM_CLASSES))
CONTAINMENT_TOL = 1e-9

BLOCK_SECONDS = 10
BLOCK_ROWS = 10
BUDGETS_SECONDS = {"1m": 60, "3m": 180, "10m": 600, "30m": 1800}
BUDGET_ORDER = ["1m", "3m", "10m", "30m"]
STRATEGIES = ["contiguous", "uniform", "random"]
REPRESENTATIONS = ["native", "pca16"]
BLOCKS_PER_ANCHOR = {b: BUDGETS_SECONDS[b] // (BLOCK_SECONDS * 3) for b in BUDGET_ORDER}
MANIFEST_RNG_BASE = 2027
SHUFFLE_RNG_BASE = 2028
BOOTSTRAP_RNG_BASE = 20261229
RIDGE_ALPHAS = np.logspace(-1.0, 5.0, 13, dtype=np.float64)
OPERATOR_RHO = 1e-3
HISTORICAL_LAMBDA = 1.0
HISTORICAL_GAMMA = 1e-3
HISTORICAL_HORIZONS = [1, 2, 4, 8]
PCG_MAXITER = 150
PCG_RTOL = 1e-8
PCG_CONVERGENCE_QUALIFY = 1e-6
TOL_ATOL = 1e-8
TOL_RTOL = 1e-6


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json_sha(obj) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return sha256_bytes(raw)


def rng_for(key):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(x) for x in key])))


def rotation_roles(rotation: int) -> Dict[str, List[str]]:
    r = int(rotation) % N_ROTATIONS
    out = {}
    for role in ROLE_ORDER:
        out[role] = [PARTICIPANTS[(p - 1 + r) % N_ROTATIONS] for p in ROLE_POSITIONS[role]]
    allp = [p for role in ROLE_ORDER for p in out[role]]
    if len(allp) != 17 or len(set(allp)) != 17 or set(allp) != set(PARTICIPANTS):
        raise RuntimeError("rotation role partition invalid")
    return out


def feature_path(participant: str, modality: str) -> str:
    if participant not in PARTICIPANTS:
        raise ValueError("unauthorized participant")
    if modality not in ("inertial", "visual"):
        raise ValueError("invalid modality")
    n = int(participant.split("_")[1])
    if n in (1, 2):
        base = os.path.join(PBN3A_PRIV, "processed")
        sub = ("inertial_features/50hz/60_frames_30_stride" if modality == "inertial"
               else "i3d_features/60fps/60_frames_30_stride")
    else:
        base = os.path.join(PBN3B_PRIV, "features")
        sub = ("inertial/50hz/60_frames_30_stride" if modality == "inertial"
               else "i3d/60fps/60_frames_30_stride")
    return os.path.join(base, sub, f"{participant}.npy")


def load_features(participant: str, modality: str, mmap: bool = False) -> np.ndarray:
    path = feature_path(participant, modality)
    arr = np.load(path, allow_pickle=False, mmap_mode="r" if mmap else None)
    exp_shape = (EXPECTED_T[participant], EXPECTED_D[modality])
    if tuple(arr.shape) != exp_shape or arr.dtype != np.float64:
        raise ValueError(f"feature schema mismatch for {participant}/{modality}")
    return arr


def sampled_T(participant: str) -> int:
    return (EXPECTED_T[participant] + 1) // 2


def sampled_row_indices(participant: str) -> np.ndarray:
    return np.arange(sampled_T(participant), dtype=np.int64) * 2


def sampled_support(row_j: int) -> Tuple[float, float, float]:
    start = float(row_j) * SAMPLED_STEP_S
    end = start + WINDOW_S
    return start, end, start + 0.5 * WINDOW_S


def load_annotations() -> Dict[str, List[Tuple[float, float, int]]]:
    with open(ANNOTATION_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if set(raw.keys()) != {"version", "database", "label_dict"}:
        raise ValueError("annotation schema")
    label_dict = {str(k): int(v) for k, v in raw["label_dict"].items()}
    if len(label_dict) != 18 or sorted(label_dict.values()) != list(range(18)):
        raise ValueError("annotation label_dict")
    out = {}
    db = raw["database"]
    for p in PARTICIPANTS:
        if p not in db:
            raise ValueError("missing development participant")
        e = db[p]
        if e.get("subset") != "Training":
            raise ValueError("participant not Training subset")
        prev_end = -float("inf")
        ints = []
        for a in e["annotations"]:
            seg = a["segment"]
            if not (isinstance(seg, list) and len(seg) == 2):
                raise ValueError("malformed segment")
            s, t = float(seg[0]), float(seg[1])
            if not (np.isfinite(s) and np.isfinite(t)) or s < 0 or t <= s:
                raise ValueError("invalid interval")
            if s < prev_end - 1e-12:
                raise ValueError("overlapping annotations")
            prev_end = t
            lab = str(a["label"])
            if lab not in label_dict:
                raise ValueError("unknown label")
            if int(a["label_id"]) != label_dict[lab]:
                raise ValueError("label_id mismatch")
            ints.append((s, t, int(label_dict[lab]) + 1))
        out[p] = ints
    return out


def midpoint_labels(participant: str, annotations=None) -> np.ndarray:
    """Continuous 1 s nonoverlapping labels: midpoint j+0.5 in [start,end), else 0.

    Uses half-open annotation intervals; no tolerance and no window exclusion.
    Background (0) covers implicit null and unannotated gaps; activities are 1..18.
    """
    if annotations is None:
        annotations = load_annotations()
    T_s = sampled_T(participant)
    labs = np.zeros(T_s, dtype=np.int64)
    ints = annotations[participant]
    for j in range(T_s):
        mid = float(j) + 0.5 * WINDOW_S
        found = None
        for s, t, c in ints:
            if s <= mid < t:
                if found is not None:
                    raise ValueError("conflicting overlapping midpoint labels")
                found = int(c)
        if found is not None:
            labs[j] = found
    return labs


def uniform_block_order(n_blocks: int) -> List[int]:
    """Nested farthest-point ordering on a one-dimensional block timeline."""
    n = int(n_blocks)
    if n <= 0:
        return []
    order: List[int] = []
    remaining = set(range(n))
    first = (n - 1) // 2
    order.append(int(first))
    remaining.remove(first)
    mind = {i: abs(i - first) for i in remaining}
    while remaining:
        nxt = min(remaining, key=lambda i: (-mind[i], i))
        order.append(int(nxt))
        remaining.remove(nxt)
        for i in list(remaining):
            d = abs(i - nxt)
            if d < mind[i]:
                mind[i] = d
    return order


def _rows_digest(anchors: List[str], rows_by_participant: Dict[str, List[int]]) -> str:
    h = hashlib.sha256()
    for slot, p in enumerate(anchors):
        arr = np.asarray(rows_by_participant[p], dtype=np.int64)
        h.update(int(slot).to_bytes(8, "little", signed=False))
        h.update(arr.tobytes())
    return h.hexdigest()


def build_seed_manifest(rotation: int, seed: int, sampled_lengths: Dict[str, int] = None) -> dict:
    """Build deterministic label-blind/feature-blind selection manifest for one rotation/seed."""
    if sampled_lengths is None:
        sampled_lengths = {p: sampled_T(p) for p in PARTICIPANTS}
    roles = rotation_roles(rotation)
    anchors = roles["paired_anchor"]
    per = {}
    for slot, p in enumerate(anchors):
        nblocks = int(sampled_lengths[p]) // BLOCK_ROWS
        if nblocks < max(BLOCKS_PER_ANCHOR.values()):
            raise RuntimeError("insufficient full 10s blocks for configured budgets")
        random_order = [int(x) for x in rng_for([MANIFEST_RNG_BASE, int(seed), int(rotation), slot]).permutation(nblocks)]
        per[p] = {
            "anchor_slot": slot,
            "sampled_T": int(sampled_lengths[p]),
            "n_full_blocks": nblocks,
            "orders": {
                "contiguous": list(range(nblocks)),
                "uniform": uniform_block_order(nblocks),
                "random": random_order,
            },
        }
    conditions = {}
    for strategy in STRATEGIES:
        k_prev = 0
        for budget in BUDGET_ORDER:
            k = int(BLOCKS_PER_ANCHOR[budget])
            if k < k_prev:
                raise RuntimeError("budget nesting order invalid")
            selected_blocks = {}
            rows_by_p = {}
            for p in anchors:
                blocks = sorted(per[p]["orders"][strategy][:k])
                if cluster_duplicate_check(blocks) is False:
                    raise RuntimeError("duplicate selected blocks")
                selected_blocks[p] = [int(b) for b in blocks]
                rr = []
                for b in blocks:
                    rr.extend(range(BLOCK_ROWS * b, BLOCK_ROWS * (b + 1)))
                rows_by_p[p] = rr
            cond_key = f"{budget}_{strategy}"
            conditions[cond_key] = {
                "budget": budget,
                "strategy": strategy,
                "blocks_per_anchor": k,
                "selected_blocks": selected_blocks,
                "selected_rows_sha256": _rows_digest(anchors, rows_by_p),
                "n_rows": int(sum(len(v) for v in rows_by_p.values())),
                "duration_s": int(sum(len(v) for v in rows_by_p.values()) * SAMPLED_STEP_S),
            }
            k_prev = k
    # all available anchor observations
    all_rows = {p: list(range(int(sampled_lengths[p]))) for p in anchors}
    all_blocks = {p: list(range(int(sampled_lengths[p]) // BLOCK_ROWS)) for p in anchors}
    conditions["all_pair"] = {
        "budget": "all",
        "strategy": "all",
        "blocks_per_anchor": None,
        "selected_blocks": all_blocks,
        "selected_rows_sha256": _rows_digest(anchors, all_rows),
        "n_rows": int(sum(len(v) for v in all_rows.values())),
        "duration_s": int(sum(len(v) for v in all_rows.values()) * SAMPLED_STEP_S),
    }
    manifest = {
        "schema": "pbr1a-selection-manifest-v1",
        "rotation": int(rotation),
        "seed": int(seed),
        "roles": roles,
        "anchor_participants": anchors,
        "category": "label_blind_feature_blind_offline_pair_selection_simulation",
        "selection_rng_base": MANIFEST_RNG_BASE,
        "block_rows": BLOCK_ROWS,
        "block_seconds": BLOCK_SECONDS,
        "budgets_seconds": BUDGETS_SECONDS,
        "blocks_per_anchor": BLOCKS_PER_ANCHOR,
        "per_anchor_orders": per,
        "conditions": conditions,
    }
    manifest["manifest_sha256"] = canonical_json_sha(manifest)
    return manifest


def cluster_duplicate_check(blocks: List[int]) -> bool:
    return len(set(int(b) for b in blocks)) == len(blocks)


def manifest_selected_rows(manifest: dict, condition: str) -> Dict[str, np.ndarray]:
    """Return selected row indices for a manifest condition, sorted ascending."""
    if condition not in manifest["conditions"]:
        raise KeyError(condition)
    cond = manifest["conditions"][condition]
    out = {}
    for p in manifest["anchor_participants"]:
        if condition == "all_pair":
            T = int(manifest["per_anchor_orders"][p]["sampled_T"])
            out[p] = np.arange(T, dtype=np.int64)
        else:
            blocks = cond["selected_blocks"][p]
            rows = []
            for b in blocks:
                rows.extend(range(BLOCK_ROWS * int(b), BLOCK_ROWS * (int(b) + 1)))
            out[p] = np.asarray(sorted(rows), dtype=np.int64)
    return out


def validate_manifest(manifest: dict) -> None:
    if manifest.get("manifest_sha256") != canonical_json_sha({k: v for k, v in manifest.items() if k != "manifest_sha256"}):
        raise ValueError("manifest sha mismatch")
    anchors = manifest["anchor_participants"]
    for strategy in STRATEGIES:
        prev = None
        for budget in BUDGET_ORDER:
            cond = manifest["conditions"][f"{budget}_{strategy}"]
            k = int(BLOCKS_PER_ANCHOR[budget])
            for p in anchors:
                blocks = cond["selected_blocks"][p]
                if len(blocks) != k or len(set(blocks)) != k:
                    raise ValueError("block count/duplication invalid")
                if any(b < 0 or b >= manifest["per_anchor_orders"][p]["n_full_blocks"] for b in blocks):
                    raise ValueError("block out of range")
                if prev is not None and not set(prev[p]).issubset(set(blocks)):
                    raise ValueError("budget nesting invalid")
            if sum(len(cond["selected_blocks"][p]) for p in anchors) * BLOCK_ROWS * BLOCK_SECONDS:
                pass
            if cond["duration_s"] != BUDGETS_SECONDS[budget]:
                raise ValueError("duration mismatch")
            prev = cond["selected_blocks"]
    allc = manifest["conditions"]["all_pair"]
    for p in anchors:
        if allc["selected_blocks"][p] != list(range(manifest["per_anchor_orders"][p]["n_full_blocks"])):
            raise ValueError("all-pair block list invalid")


def selected_condition_key(budget: str, strategy: str) -> str:
    return "all_pair" if budget == "all" else f"{budget}_{strategy}"


def manifest_master_sha(manifest_shas: Dict[str, str]) -> str:
    lines = [f"{k}:{v}" for k, v in sorted(manifest_shas.items())]
    return sha256_bytes("\n".join(lines).encode("utf-8"))


def clean_json(obj):
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    return obj


def save_json_atomic(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(clean_json(obj), f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
