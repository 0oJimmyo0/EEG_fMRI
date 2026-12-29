#!/usr/bin/env python3
"""ICME-R12 shared paths, constants, hashing and safe JSON helpers."""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import time

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(os.environ.get("ICME_R12_PRIVATE_ROOT", str(WT.parent / "runs/icme-r12-internal")))
R10_PRIV = pathlib.Path(os.environ.get("ICME_R10_PRIVATE_ROOT", str(WT.parent / "runs/icme-r10-internal")))
R11_PRIV = pathlib.Path(os.environ.get("ICME_R11_PRIVATE_ROOT", str(WT.parent / "runs/icme-r11-internal")))
R9B_PRIV = pathlib.Path(os.environ.get("ICME_R9B_PRIVATE_ROOT", str(WT.parent / "runs/icme-r9b-internal")))
R10_PUB = WT / "pilot/transfer/icme_r10"
R11_PUB = WT / "pilot/transfer/icme_r11"

STAGE = "ICME-R12"
STARTING_HEAD = "3d1088a704a80b3541849a98db60aa3e4d6af1e6"

REPS = ["C1", "C2", "F1", "F2"] + [f"R{a}_seed{s}" for a in (1, 2) for s in (11, 23, 47, 89, 137)]
PRIMARY_REPS = ("C1", "C2", "F1", "F2")
REPORT_REPS = ("C1", "C2", "F1", "F2", "R1", "R2")

ALPHA_GRID_EXTENDED = (
    1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0,
    1000.0, 10000.0, 100000.0,
)
FIXED_DF_RHO = 0.01
NEC_RHO0 = 0.05
NEC_RHO0_GRID = (0.01, 0.05, 0.10, 0.25)
FIXED_NORM_ALPHA = 100.0
FIXED_NORM_GRID = (1.0, 10.0, 100.0, 1000.0)

# Synthetic validation constants (frozen in R12_FROZEN_CONFIG.json before execution).
SYNTH_NULL_REPS = 600
SYNTH_KNOWN_REPS = 200
SYNTH_Q = 64
SYNTH_TRAIN_POOL = 9
SYNTH_FRAMES = 120
SYNTH_EVAL_PARTICIPANTS = 13
SYNTH_KNOWN_SNRS = (0.1, 0.5, 2.0, 8.0)
SYNTH_SEED_BASE = 2026122301

BOOTSTRAP_SEED = 20261222
BOOTSTRAP_REPLICATES = 10000

RESOURCE_CAPS = {
    "cpu_core_hours_max": 180.0,
    "max_concurrent_cpu_workers": 8,
    "ram_gb_max": 48.0,
    "additional_private_storage_bytes_max": 20_000_000_000,
    "gpu_a6000_hours_max": 4.0,
    "no_new_participant_data_or_checkpoints": True,
    "no_third_dataset_access": True,
    "no_manuscript_drafting": True,
}


def sha_file(path: pathlib.Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load(path: pathlib.Path | str):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def write_json(path: pathlib.Path | str, obj, *, private: bool = False) -> None:
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600 if private else 0o644)
    os.replace(tmp, p)


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def hash_u64(payload: str) -> int:
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big")


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def append_resource_event(name: str, fields: dict) -> None:
    """Append a private resource event (append-only JSONL)."""
    p = PRIV / "results" / "resource_events_private.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = {"utc": now_utc(), "event": name, **fields}
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, sort_keys=True, ensure_ascii=True) + "\n")
    os.chmod(p, 0o600)
