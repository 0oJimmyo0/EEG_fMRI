#!/usr/bin/env python3
"""ICME-R13A shared constants, outcome-blind EEG loaders, and guards.

STRICT OUTCOME ISOLATION: No function in this module opens any fMRI target
file (difumo64_targets_*). Any attempt raises RuntimeError immediately.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import time
from typing import Any

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV_R11B = pathlib.Path(os.environ.get("ICME_R11B_PRIVATE_ROOT", str(WT.parent / "runs/icme-r11b-internal")))
PRIV_R11F = pathlib.Path(os.environ.get("ICME_R11F_PRIVATE_ROOT", str(WT.parent / "runs/icme-r11f-internal")))
PRIV_R11G = pathlib.Path(os.environ.get("ICME_R11G_PRIVATE_ROOT", str(WT.parent / "runs/icme-r11g-internal")))
PRIV = pathlib.Path(os.environ.get("ICME_R13A_PRIVATE_ROOT", str(WT.parent / "runs/icme-r13a-internal")))

CFG_PATH = HERE / "R13A_FROZEN_CONFIG.json"
CHANNELS_19 = (
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz",
    "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2",
)
HISTORY_SAMPLES = 3200
RANDOM_SEEDS = (11, 23, 47, 89, 137)
CORE_REPS = ("C1", "C2", "F1", "F2")
RANDOM_REPS = tuple(f"R{a}_seed{s}" for a in (1, 2) for s in RANDOM_SEEDS)
ALL_REPS = CORE_REPS + RANDOM_REPS
REP_DIMS = {
    "C1": 380, "C2": 1140, "F1": 800, "F2": 800,
    **{f"R1_seed{s}": 800 for s in RANDOM_SEEDS},
    **{f"R2_seed{s}": 800 for s in RANDOM_SEEDS},
}

# Reuse exact pinned R10 model assets & fingerprints (public-safe)
R10_DIR = WT / "pilot/transfer/icme_r10"


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path: pathlib.Path | str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hash_u64(payload: str) -> int:
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big")


def load_cfg() -> dict[str, Any]:
    return json.loads(CFG_PATH.read_text(encoding="utf-8"))


def write_json(path: pathlib.Path | str, obj: Any, *, private: bool = False) -> None:
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600 if private else 0o644)
    os.replace(tmp, p)


def assert_outcome_blind_path(path: pathlib.Path | str) -> pathlib.Path:
    p = pathlib.Path(path)
    low = p.name.lower()
    for banned in ("difumo64_targets", "targets_resid", "targets_raw", "bold_maskvoxels"):
        if banned in low:
            raise RuntimeError(f"OUTCOME_ISOLATION_VIOLATION: refused access to {p.name}")
    return p


def load_eeg_only_ds003768(alias: str, is_r11f_dev: bool) -> dict[str, Any]:
    """Load ONLY EEG, triggers, and valid_mask for one ds003768 run-2 SSP2 alias."""
    base = PRIV_R11F / "outputs/eeg" / alias / "ssp2" if is_r11f_dev else PRIV_R11G / "outputs/eeg_ds003768" / alias / "ssp2"
    npz_path = assert_outcome_blind_path(base / "eeg_processed_private.npz")
    with np.load(npz_path) as z:
        eeg = np.asarray(z["clean19_200_uv"], dtype=np.float32)
        triggers = np.asarray(z["triggers200"], dtype=np.int64)
        valid = np.asarray(z["valid_mask"], dtype=bool)
    if eeg.ndim != 2 or eeg.shape[0] != 19 or not np.isfinite(eeg).all():
        raise RuntimeError(f"ds003768 EEG invalid for {alias}: {eeg.shape}")
    if triggers.shape != (265,) or valid.shape != (265,) or not np.all(np.diff(triggers) == 420):
        raise RuntimeError(f"ds003768 triggers/mask invalid for {alias}")
    return {"alias": alias, "dataset": "ds003768", "eeg": eeg, "triggers200": triggers,
            "valid_mask": valid, "tr_samples": 420, "source_tag": "r11f_dev" if is_r11f_dev else "r11g_new"}


def load_eeg_only_ds002725(alias: str, is_pilot_a: bool) -> dict[str, Any]:
    """Load ONLY EEG, triggers, and valid_mask for one ds002725 ClassicalMusic alias."""
    if is_pilot_a:
        npz_path = assert_outcome_blind_path(PRIV_R11B / "outputs/eeg/ds002725_pilot_A/eeg_processed_private.npz")
        sm_path = assert_outcome_blind_path(PRIV_R11B / "analysis_ready/ds002725_pilot_A/support_masks_private.npz")
    else:
        npz_path = assert_outcome_blind_path(PRIV_R11G / "outputs/eeg" / alias / "eeg_processed_private.npz")
        sm_path = assert_outcome_blind_path(PRIV_R11G / "analysis_ready" / alias / "support_masks_private.npz")
    with np.load(npz_path) as z:
        eeg = np.asarray(z["eeg200_uv"], dtype=np.float32)
        triggers = np.asarray(z["triggers200"], dtype=np.int64)
    with np.load(sm_path) as sm:
        valid = np.asarray(sm["valid"], dtype=bool)
        sm_trig = np.asarray(sm["triggers200"], dtype=np.int64)
    if eeg.ndim != 2 or eeg.shape[0] != 19 or not np.isfinite(eeg).all():
        raise RuntimeError(f"ds002725 EEG invalid for {alias}: {eeg.shape}")
    if not np.array_equal(triggers, sm_trig) or len(valid) != len(triggers) or not np.all(np.diff(triggers) == 400):
        raise RuntimeError(f"ds002725 triggers/mask mismatch for {alias}")
    return {"alias": alias, "dataset": "ds002725", "eeg": eeg, "triggers200": triggers,
            "valid_mask": valid, "tr_samples": 400, "source_tag": "r11b_pilot_a" if is_pilot_a else "r11g_new"}


def longest_true_span(mask: np.ndarray) -> tuple[int, tuple[int, int] | None, int]:
    best = 0
    cur = 0
    best_span = None
    start = 0
    total = 0
    for k, v in enumerate(mask):
        if bool(v):
            total += 1
            if cur == 0:
                start = k
            cur += 1
            if cur > best:
                best = cur
                best_span = (start, k)
        else:
            cur = 0
    return int(best), best_span, int(total)


def centered_window_from_span(span: tuple[int, int], length: int) -> list[int]:
    a, b = int(span[0]), int(span[1])
    span_len = b - a + 1
    if span_len < length:
        raise RuntimeError(f"span length {span_len} < required {length}")
    start = a + (span_len - length) // 2
    return list(range(start, start + length))
