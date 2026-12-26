#!/usr/bin/env python3
"""ICME-R11 shared constants/paths (retrospective exploratory audit on R10 caches)."""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import time

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(os.environ.get("ICME_R11_PRIVATE_ROOT", str(WT.parent / "runs/icme-r11-internal")))
R10_PRIV = pathlib.Path(os.environ.get("ICME_R10_PRIVATE_ROOT", str(WT.parent / "runs/icme-r10-internal")))
R9B_PRIV = pathlib.Path(os.environ.get("ICME_R9B_PRIVATE_ROOT", str(WT.parent / "runs/icme-r9b-internal")))
R10_PUB = WT / "pilot/transfer/icme_r10"

STAGE = "ICME-R11"
STARTING_HEAD = "2dc07b088c270f14a543bfa918c0cc53ed22fe08"
REPS = ["C1", "C2", "F1", "F2"] + [f"R{a}_seed{s}" for a in (1, 2) for s in (11, 23, 47, 89, 137)]
REPORT_REPS = ("C1", "C2", "F1", "F2", "R1", "R2")
SEEDS = (11, 23, 47, 89, 137)
RHO_GRID = (0.005, 0.01, 0.02, 0.05, 0.10)
EVAL_SHIFT_OFFSETS = (0, 10, 20, 30, 40, 50, 60)
TRAIN_EVAL_SHIFT_OFFSETS = (0, 15, 30, 45, 60)
PSHIFT_DRAWS = 5
PSHIFT_SEED = 20261223
SYNTH_NULL_DRAWS = 10
SYNTH_NULL_SEED = 20261223
KNOWN_SIGNAL_SEEDS = {"C1_planted": (4101, 4102, 4103), "F1_planted": (5101, 5102, 5103)}
BOOTSTRAP_SEED = 20261222
BOOTSTRAP_REPLICATES = 10000
RESOURCE_CAPS = {
    "cpu_core_hours_max": 100.0,
    "max_concurrent_cpu_workers": 8,
    "ram_gb_max": 48.0,
    "additional_private_storage_bytes_max": 15_000_000_000,
    "gpu_a6000_hours_max": 1.0,
    "no_new_downloads_or_datasets_or_checkpoints": True,
}


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(p):
    return json.loads(pathlib.Path(p).read_text())


def write_json(p, obj):
    pathlib.Path(p).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(p).write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def hash_u64(s: str) -> int:
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "big")


def verify_freeze(require_manifest=True):
    if not require_manifest:
        return None
    p = HERE / "R11_PROTOCOL_FREEZE_MANIFEST.json"
    if not p.is_file():
        raise RuntimeError("R11 freeze manifest missing")
    m = load(p)
    for name, h in m["frozen_files_sha256"].items():
        q = HERE / name
        if not q.is_file() or sha_file(q) != h:
            raise RuntimeError(f"frozen file mismatch: {name}")
    for rel, h in m["dependency_files_sha256"].items():
        q = WT / rel
        if not q.is_file() or sha_file(q) != h:
            raise RuntimeError(f"dependency mismatch: {rel}")
    return m
