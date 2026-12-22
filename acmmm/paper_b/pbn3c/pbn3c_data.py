#!/usr/bin/env python3
"""PB-N3C standardization/schedule/data helpers built on read-only PB-N3B access."""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PBN3B_DIR = os.path.abspath(os.path.join(HERE, "..", "pbn3b"))
if PBN3B_DIR not in sys.path:
    sys.path.insert(0, PBN3B_DIR)
from pbn3b_data import (  # noqa: E402
    EXPECTED_T, PBN3B_PRIV, load_campaign_spec, load_feature_array, rotations, sha256_file,
)

PBN3C_PRIV = os.path.join(PBN3B_PRIV.replace("pbn3b", "pbn3c"))
NORM_DIR = os.path.join(PBN3C_PRIV, "normalization")
STD_DIR = os.path.join(PBN3C_PRIV, "standardized")
STD_FLOOR = 1e-6


def _sha(path):
    return sha256_file(path)


def compute_mean_std(inertial_arrays, visual_arrays):
    """Coordinate-wise mean/std in float64; std floored at 1e-6; returns float32 stats."""
    if len(inertial_arrays) != len(visual_arrays) or len(inertial_arrays) == 0:
        raise ValueError("need matching non-empty inertial/visual array lists")
    dim_i = inertial_arrays[0].shape[1]
    dim_v = visual_arrays[0].shape[1]
    sums_i = np.zeros(dim_i, dtype=np.float64)
    sumsq_i = np.zeros(dim_i, dtype=np.float64)
    sums_v = np.zeros(dim_v, dtype=np.float64)
    sumsq_v = np.zeros(dim_v, dtype=np.float64)
    nrows = 0
    for ai, av in zip(inertial_arrays, visual_arrays):
        if ai.shape[0] != av.shape[0] or ai.shape[1] != dim_i or av.shape[1] != dim_v:
            raise ValueError("array shape mismatch")
        x_i = np.asarray(ai, dtype=np.float64)
        x_v = np.asarray(av, dtype=np.float64)
        nrows += x_i.shape[0]
        sums_i += x_i.sum(axis=0, dtype=np.float64)
        sumsq_i += np.square(x_i).sum(axis=0, dtype=np.float64)
        sums_v += x_v.sum(axis=0, dtype=np.float64)
        sumsq_v += np.square(x_v).sum(axis=0, dtype=np.float64)
    mean_i = sums_i / nrows
    mean_v = sums_v / nrows
    var_i = np.maximum(sumsq_i / nrows - np.square(mean_i), 0.0)
    var_v = np.maximum(sumsq_v / nrows - np.square(mean_v), 0.0)
    std_i = np.maximum(np.sqrt(var_i), STD_FLOOR)
    std_v = np.maximum(np.sqrt(var_v), STD_FLOOR)
    return {
        "mean_inertial": mean_i.astype(np.float32), "std_inertial": std_i.astype(np.float32),
        "mean_visual": mean_v.astype(np.float32), "std_visual": std_v.astype(np.float32),
        "n_rows": int(nrows),
    }


def fit_normalization_for_rotation(rotation: int, overwrite: bool = False) -> str:
    spec = load_campaign_spec()
    rot = rotations()[int(rotation)]
    ids = rot["backbone_train"]
    os.makedirs(NORM_DIR, exist_ok=True)
    out = os.path.join(NORM_DIR, f"rotation{int(rotation)}_normalization.npz")
    meta = os.path.join(NORM_DIR, f"rotation{int(rotation)}_normalization.json")
    if os.path.exists(out) and os.path.exists(meta) and not overwrite:
        return out
    in_list = []
    vis_list = []
    for p in ids:
        in_list.append(load_feature_array(p, "inertial"))
        vis_list.append(load_feature_array(p, "visual"))
    stats = compute_mean_std(in_list, vis_list)
    nrows = stats["n_rows"]
    mean_i = stats["mean_inertial"].astype(np.float64)
    mean_v = stats["mean_visual"].astype(np.float64)
    std_i = stats["std_inertial"].astype(np.float64)
    std_v = stats["std_visual"].astype(np.float64)
    np.savez(out, mean_inertial=stats["mean_inertial"], std_inertial=stats["std_inertial"],
             mean_visual=stats["mean_visual"], std_visual=stats["std_visual"])
    m = {
        "rotation": int(rotation), "backbone_train_participants": ids, "n_rows": int(nrows),
        "mean_std_accumulation": "float64", "stored_dtype": "float32", "std_floor": STD_FLOOR,
        "param_count": 2648, "npz_sha256": _sha(out),
        "mean_inertial_min": float(mean_i.min()), "mean_inertial_max": float(mean_i.max()),
        "std_inertial_min": float(std_i.min()), "std_inertial_max": float(std_i.max()),
        "mean_visual_min": float(mean_v.min()), "mean_visual_max": float(mean_v.max()),
        "std_visual_min": float(std_v.min()), "std_visual_max": float(std_v.max()),
    }
    with open(meta, "w") as f:
        json.dump(m, f, indent=2); f.write("\n")
    return out


def load_normalization(rotation: int) -> dict:
    path = os.path.join(NORM_DIR, f"rotation{int(rotation)}_normalization.npz")
    if not os.path.isfile(path):
        fit_normalization_for_rotation(rotation)
    z = np.load(path, allow_pickle=False)
    return {
        "mean_inertial": z["mean_inertial"].astype(np.float32),
        "std_inertial": z["std_inertial"].astype(np.float32),
        "mean_visual": z["mean_visual"].astype(np.float32),
        "std_visual": z["std_visual"].astype(np.float32),
        "path": path,
        "sha256": _sha(path),
    }


def standardized_dir(rotation: int) -> str:
    return os.path.join(STD_DIR, f"rotation{int(rotation)}")


def prepare_standardized_cache(rotation: int, participants=None, overwrite: bool = False) -> dict:
    from pbn3b_data import DEV_PARTICIPANTS
    norm = load_normalization(rotation)
    out_dir = standardized_dir(rotation)
    os.makedirs(out_dir, exist_ok=True)
    ids = list(participants) if participants is not None else DEV_PARTICIPANTS
    records = []
    for p in ids:
        n = int(p.split("_")[1])
        for modality, mean, std in (
            ("inertial", norm["mean_inertial"], norm["std_inertial"]),
            ("visual", norm["mean_visual"], norm["std_visual"]),
        ):
            out = os.path.join(out_dir, f"{p}_{modality}.npy")
            if not os.path.exists(out) or overwrite:
                raw = load_feature_array(p, modality)
                arr = ((raw.astype(np.float32, copy=False) - mean[None, :]) / std[None, :]).astype(np.float32, copy=False)
                if not np.isfinite(arr).all():
                    raise ValueError("standardized non-finite")
                tmp = out + ".part.npy"
                np.save(tmp, arr)
                os.replace(tmp, out)
            records.append({"participant": p, "modality": modality, "path": out, "size": os.path.getsize(out), "sha256": _sha(out)})
    meta = {"rotation": int(rotation), "normalization_sha256": norm["sha256"], "records": records}
    with open(os.path.join(out_dir, "cache_manifest.json"), "w") as f:
        json.dump(meta, f, indent=2); f.write("\n")
    return meta


def load_standardized(rotation: int, participant: str, modality: str) -> np.ndarray:
    path = os.path.join(standardized_dir(rotation), f"{participant}_{modality}.npy")
    if not os.path.isfile(path):
        prepare_standardized_cache(rotation, participants=[participant])
    arr = np.load(path, allow_pickle=False)
    n = int(participant.split("_")[1])
    dim = 600 if modality == "inertial" else 2048
    if tuple(arr.shape) != (EXPECTED_T[n], dim) or arr.dtype != np.float32 or not np.isfinite(arr).all():
        raise ValueError("invalid standardized cache array")
    return arr


def retained_len(T: int, K: int) -> int:
    T = int(T); K = int(K)
    if T < 1 or K < 1:
        raise ValueError("invalid T/K")
    return (T // K) * K


def make_periodic_mask(T: int, K: int, offset: int) -> np.ndarray:
    T = int(T); K = int(K); offset = int(offset)
    if not (0 <= offset < K):
        raise ValueError("offset must be in 0..K-1")
    mask = np.zeros(T, dtype=np.int8)
    for b in range(0, T - K + 1, K):
        mask[b + offset] = 1
    return mask


def make_inertial_only_mask(T: int) -> np.ndarray:
    return np.zeros(int(T), dtype=np.int8)


def make_full_visual_mask(T: int) -> np.ndarray:
    return np.ones(int(T), dtype=np.int8)


def make_random_offset_mask(T: int, K: int, rng: np.random.Generator) -> np.ndarray:
    T = int(T); K = int(K)
    mask = np.zeros(T, dtype=np.int8)
    for b in range(0, T - K + 1, K):
        off = int(rng.integers(0, K))
        mask[b + off] = 1
    return mask


TRAINING_REGIMES = ["inertial_only", "full_visual", "random_offset_K2", "random_offset_K3", "random_offset_K5", "random_offset_K10"]


def make_training_mask(regime: str, T: int, rng: np.random.Generator) -> np.ndarray:
    if regime == "inertial_only":
        return make_inertial_only_mask(T)
    if regime == "full_visual":
        return make_full_visual_mask(T)
    if regime.startswith("random_offset_K"):
        K = int(regime.split("K")[1])
        return make_random_offset_mask(T, K, rng)
    raise ValueError("unknown regime")


def age_inputs_from_mask(mask: np.ndarray) -> np.ndarray:
    """Vectorized backbone age input: 0 on read rows, else capped rows since read/initial 10."""
    m = np.asarray(mask)
    if m.ndim != 1 or not np.all((m == 0) | (m == 1)):
        raise ValueError("mask must be 1-D binary")
    T = m.shape[0]
    t = np.arange(T, dtype=np.int64)
    read_idx = np.where(m == 1, t, -10**9)
    last = np.maximum.accumulate(read_idx)
    age = np.where(last >= 0, np.minimum(10, t - last), 10).astype(np.int64)
    age = np.where(m == 1, 0, age)
    return age


def pre_acquisition_age_from_mask(mask: np.ndarray) -> np.ndarray:
    """Pre-acquisition age at each row: initial 10; otherwise min(prev_age_after_row+1,10)."""
    age_after = age_inputs_from_mask(mask)
    out = np.empty_like(age_after)
    out[0] = 10
    if out.size > 1:
        out[1:] = np.minimum(age_after[:-1] + 1, 10)
    return out
