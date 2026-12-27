#!/usr/bin/env python3
"""PB-P2A common constants, deterministic splits/selection and data access.

Outcome-blind definitions: rotations, 1s sampled grid, annotation eligibility,
anchor selection, evaluation candidate selection. No retrieval outcomes are
computed here.
"""
from __future__ import annotations

import hashlib
import json
import os
import math
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion"
PUBLIC_ROOT = os.path.join(REPO_ROOT, "acmmm", "paper_b")
STAGE_PUBLIC = os.path.join(PUBLIC_ROOT, "pbp2a")
PAPER_B_PRIVATE = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
PBN3A_PRIV = os.path.join(PAPER_B_PRIVATE, "pbn3a")
PBN3B_PRIV = os.path.join(PAPER_B_PRIVATE, "pbn3b")
PRIVATE_ROOT = os.path.join(PAPER_B_PRIVATE, "pbp2a")
ANNOTATION_PATH = os.path.join(PBN3A_PRIV, "annotations", "60fps", "wear_split_1.json")
ANNOTATION_SHA = "83aac59f8a86d863ccd4dc23867bed59c9f6d2f97cb030937bcd33537ad8f793"
PBN3B_VERIFICATION_SUMMARY = os.path.join(PUBLIC_ROOT, "pbn3b", "CMJ_PBN3B_DATA_VERIFICATION_SUMMARY.json")
PBN3A_VERIFICATION_SUMMARY = os.path.join(PUBLIC_ROOT, "pbn3a", "CMJ_PBN3A_DATA_VERIFICATION_SUMMARY.json")

PARTICIPANTS = [f"sbj_{i}" for i in range(1, 18)]
SEEDS = [42, 1027, 3407, 67, 666]
N_ROTATIONS = 17
ROLES = ("inertial_train", "visual_train", "anchor", "eval")
ROLE_POSITIONS = {
    "inertial_train": [1, 2, 3, 4, 5],
    "visual_train": [6, 7, 8, 9, 10],
    "anchor": [11, 12, 13],
    "eval": [14, 15, 16, 17],
}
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
ANCHOR_M_VALUES = [4, 8, 16, 32, 64, 128]
ANCHOR_MIN_SEPARATION_S = 4.0
ANCHOR_MIN_SEPARATION_STEPS = 4
HIGH_PAIR_BUDGET = 2048
EVAL_MAX_QUERIES = 256
EVAL_N_WAY = 16
EVAL_MIN_CENTER_SEPARATION_S = 2.0
EVAL_MIN_CENTER_SEPARATION_STEPS = 2
EVAL_DISTRACTOR_MAX_ATTEMPTS = 10000
PROTOCOL_IDS = {0: "same_activity", 1: "mixed_activity"}
CONTAINMENT_TOL = 1e-9


def rng_for(key):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(x) for x in key])))


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def rotation_roles(rotation: int) -> Dict[str, List[str]]:
    r = int(rotation) % N_ROTATIONS
    out = {}
    for role, positions in ROLE_POSITIONS.items():
        out[role] = [PARTICIPANTS[(p - 1 + r) % N_ROTATIONS] for p in positions]
    # invariant: disjoint and full coverage
    allp = [p for role in ROLES for p in out[role]]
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
    p = feature_path(participant, modality)
    arr = np.load(p, allow_pickle=False, mmap_mode="r" if mmap else None)
    exp_shape = (EXPECTED_T[participant], EXPECTED_D[modality])
    if tuple(arr.shape) != exp_shape or arr.dtype != np.float64:
        raise ValueError(f"feature schema mismatch for {participant}/{modality}")
    return arr


def load_annotations() -> Dict[str, List[Tuple[float, float, int]]]:
    raw = json.load(open(ANNOTATION_PATH, encoding="utf-8"))
    if set(raw.keys()) != {"version", "database", "label_dict"}:
        raise ValueError("annotation schema")
    label_dict = {str(k): int(v) for k, v in raw["label_dict"].items()}
    if len(label_dict) != 18 or sorted(label_dict.values()) != list(range(18)):
        raise ValueError("annotation label_dict")
    out = {}
    for p in PARTICIPANTS:
        if p not in raw["database"]:
            raise ValueError("missing development participant")
        e = raw["database"][p]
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
            lid = str(a["label"])
            if lid not in label_dict:
                raise ValueError("unknown label")
            if int(a["label_id"]) != label_dict[lid]:
                raise ValueError("label_id mismatch")
            if not (s - CONTAINMENT_TOL <= t):
                raise ValueError("invalid interval")
            ints.append((s, t, int(label_dict[lid]) + 1))  # class ids 1..18; null=0 implicit
        out[p] = ints
    return out


def sampled_T(participant: str) -> int:
    return (EXPECTED_T[participant] + 1) // 2


def sampled_row_indices(participant: str) -> np.ndarray:
    n = sampled_T(participant)
    return np.arange(n, dtype=np.int64) * 2


def sampled_support(row_j: int) -> Tuple[float, float, float]:
    start = float(row_j) * SAMPLED_STEP_S
    end = start + WINDOW_S
    return start, end, start + 0.5 * WINDOW_S


def strict_eligible_rows(participant: str, annotations=None) -> Dict[int, int]:
    """Return sampled row index -> activity class 1..18 if [j,j+1] fully inside one interval."""
    if annotations is None:
        annotations = load_annotations()
    ints = annotations[participant]
    out = {}
    for j in range(sampled_T(participant)):
        s, e, _ = sampled_support(j)
        matches = [c for (a, b, c) in ints if a + CONTAINMENT_TOL <= s and e <= b + CONTAINMENT_TOL]
        if len(matches) > 1:
            raise ValueError("ambiguous containment")
        if len(matches) == 1:
            out[int(j)] = int(matches[0])
    return out


def anchor_manifest(rotation: int, seed: int) -> dict:
    roles = rotation_roles(rotation)
    anchors = roles["anchor"]
    max_m = max(ANCHOR_M_VALUES)
    per_needed = [(max_m + 2 - a) // 3 for a in range(3)]  # indices k%3==a count
    streams = []
    for a, p in enumerate(anchors):
        T_s = sampled_T(p)
        perm = rng_for([8201, int(seed), int(rotation), int(a)]).permutation(T_s)
        accepted = []
        for idx in perm:
            idx = int(idx)
            if all(abs(idx - x) >= ANCHOR_MIN_SEPARATION_STEPS for x in accepted):
                accepted.append(idx)
                if len(accepted) >= per_needed[a]:
                    break
        if len(accepted) < per_needed[a]:
            raise RuntimeError("insufficient anchor capacity")
        streams.append(accepted)
    seq = []
    for k in range(max_m):
        a = k % 3
        idx = k // 3
        seq.append({"participant": anchors[a], "anchor_slot": int(a), "row": int(streams[a][idx])})
    # verify min spacing within participant and balance
    by_p = {}
    for item in seq:
        by_p.setdefault(item["participant"], []).append(item["row"])
    for p, rows in by_p.items():
        rr = sorted(rows)
        if any(rr[i + 1] - rr[i] < ANCHOR_MIN_SEPARATION_STEPS for i in range(len(rr) - 1)):
            raise RuntimeError("anchor spacing violation")
    for m in ANCHOR_M_VALUES:
        sub = seq[:m]
        counts = [sum(1 for x in sub if x["anchor_slot"] == a) for a in range(3)]
        if max(counts) - min(counts) > 1:
            raise RuntimeError("anchor balance violation")
    high_n = min(HIGH_PAIR_BUDGET, 3 * min(sampled_T(p) for p in anchors) // 1)
    # high-pair sequence uses independent permutations under 1s grid spacing (distinct rows)
    high_streams = []
    hp_counts = [(HIGH_PAIR_BUDGET + 2 - a) // 3 for a in range(3)] if HIGH_PAIR_BUDGET <= 3 * min(sampled_T(p) for p in anchors) else None
    if hp_counts is not None:
        for a, p in enumerate(anchors):
            perm = rng_for([8202, int(seed), int(rotation), int(a)]).permutation(sampled_T(p))
            if len(perm) < hp_counts[a]:
                hp_counts = None
                break
            high_streams.append([int(x) for x in perm[:hp_counts[a]]])
    high_pair = []
    if hp_counts is not None:
        for k in range(HIGH_PAIR_BUDGET):
            a = k % 3; idx = k // 3
            high_pair.append({"participant": anchors[a], "anchor_slot": int(a), "row": int(high_streams[a][idx])})
    return {"rotation": int(rotation), "seed": int(seed), "anchor_participants": anchors,
            "nested": seq, "nested_by_m": {str(m): seq[:m] for m in ANCHOR_M_VALUES},
            "high_pair_budget_available": bool(hp_counts is not None),
            "high_pair_budget": HIGH_PAIR_BUDGET if hp_counts is not None else (hp_counts or 0),
            "high_pair": high_pair}


def eval_candidate_manifest(rotation: int, seed: int, eval_slot: int, protocol_id: int,
                           annotations=None) -> dict:
    if eval_slot not in range(4) or protocol_id not in PROTOCOL_IDS:
        raise ValueError("invalid eval_slot/protocol_id")
    roles = rotation_roles(rotation)
    p = roles["eval"][eval_slot]
    elig = strict_eligible_rows(p, annotations)
    all_rows = sorted(elig.keys())
    by_class = {}
    for r in all_rows:
        by_class.setdefault(elig[r], []).append(r)
    classes = sorted(by_class.keys())
    # seeded per-class query permutations
    perms = {}
    for c in classes:
        arr = np.asarray(by_class[c], dtype=np.int64)
        perm_idx = rng_for([8211, int(seed), int(rotation), int(eval_slot), int(protocol_id), int(c)]).permutation(len(arr))
        perms[c] = [int(x) for x in arr[perm_idx]]
    ptr = {c: 0 for c in classes}
    queries = []
    skipped_infeasible = 0
    skipped_class = {}
    attempts_total = 0
    class_query_counts = {str(c): 0 for c in classes}
    max_attempts = EVAL_DISTRACTOR_MAX_ATTEMPTS
    while len(queries) < EVAL_MAX_QUERIES:
        progressed = False
        for c in classes:
            if len(queries) >= EVAL_MAX_QUERIES:
                break
            if ptr[c] >= len(perms[c]):
                continue
            progressed = True
            row = int(perms[c][ptr[c]]); ptr[c] += 1
            attempts_total += 1
            if protocol_id == 0:
                pool = [r for r in by_class[c] if r != row]
            else:
                pool = [r for r in all_rows if r != row]
            if len(pool) < EVAL_N_WAY - 1:
                skipped_infeasible += 1; skipped_class[str(c)] = skipped_class.get(str(c), 0) + 1
                continue
            pool_arr = np.asarray(pool, dtype=np.int64)
            rngd = rng_for([8212, int(seed), int(rotation), int(eval_slot), int(protocol_id), int(row)])
            selected = []
            draws = 0
            while len(selected) < EVAL_N_WAY - 1 and draws < max_attempts:
                cand = int(pool_arr[int(rngd.integers(0, len(pool_arr)))])
                draws += 1
                if abs(cand - row) < EVAL_MIN_CENTER_SEPARATION_STEPS:
                    continue
                if any(abs(cand - s) < EVAL_MIN_CENTER_SEPARATION_STEPS for s in selected):
                    continue
                selected.append(cand)
            if len(selected) < EVAL_N_WAY - 1:
                skipped_infeasible += 1; skipped_class[str(c)] = skipped_class.get(str(c), 0) + 1
                continue
            target_pos = int(rng_for([8213, int(seed), int(rotation), int(eval_slot), int(protocol_id), int(row)]).integers(0, EVAL_N_WAY))
            cand_rows = [None] * EVAL_N_WAY
            cand_rows[target_pos] = row
            it = iter(selected)
            for pos in range(EVAL_N_WAY):
                if pos == target_pos:
                    continue
                cand_rows[pos] = next(it)
            # verify constraints and target presence
            if cand_rows[target_pos] != row or len(set(cand_rows)) != EVAL_N_WAY:
                raise RuntimeError("candidate construction invariant")
            if any(abs(x - row) < EVAL_MIN_CENTER_SEPARATION_STEPS for pos, x in enumerate(cand_rows) if pos != target_pos):
                raise RuntimeError("candidate-target separation invariant")
            for i in range(EVAL_N_WAY):
                for j in range(i + 1, EVAL_N_WAY):
                    if abs(cand_rows[i] - cand_rows[j]) < EVAL_MIN_CENTER_SEPARATION_STEPS:
                        raise RuntimeError("candidate pairwise separation invariant")
            queries.append({"query_row": int(row), "target_row": int(row), "target_pos": target_pos,
                            "candidate_rows": [int(x) for x in cand_rows], "query_class": int(c)})
            class_query_counts[str(c)] += 1
        if not progressed:
            break
    # coverage/exclusion summary (outcome-blind)
    return {"rotation": int(rotation), "seed": int(seed), "eval_slot": int(eval_slot),
            "protocol_id": int(protocol_id), "protocol": PROTOCOL_IDS[protocol_id],
            "participant_internal": p, "n_queries": len(queries),
            "queries": queries,
            "coverage": {
                "eligible_rows_total": len(all_rows),
                "eligible_rows_by_class": {str(c): len(by_class[c]) for c in classes},
                "queries_by_class": class_query_counts,
                "rows_considered": attempts_total,
                "candidate_set_infeasible_count": skipped_infeasible,
                "infeasible_by_class": skipped_class,
                "target_position_counts": [sum(1 for q in queries if q["target_pos"] == pos) for pos in range(EVAL_N_WAY)],
                "mixed_activity_unique_classes_min": (min((len(set(elig[r] for r in q["candidate_rows"])) for q in queries), default=0)),
            }}


def eligible_strict_summary(annotations=None) -> dict:
    if annotations is None:
        annotations = load_annotations()
    out = {}
    for p in PARTICIPANTS:
        elig = strict_eligible_rows(p, annotations)
        n = sampled_T(p)
        out[p] = {"sampled_T": n, "eligible_strict_rows": len(elig),
                  "noneligible_rows": n - len(elig),
                  "eligible_fraction": len(elig) / n,
                  "classes_present": len(set(elig.values())),
                  "class_counts": {str(c): sum(1 for v in elig.values() if v == c) for c in sorted(set(elig.values()))}}
    return out
