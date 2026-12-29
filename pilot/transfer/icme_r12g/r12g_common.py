#!/usr/bin/env python3
"""ICME-R12G shared paths, frozen constants and safe helpers."""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import time

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(os.environ.get("ICME_R12G_PRIVATE_ROOT", str(WT.parent / "runs/icme-r12g-internal")))
R12F_PRIV = pathlib.Path(os.environ.get("ICME_R12F_PRIVATE_ROOT", str(WT.parent / "runs/icme-r12f-internal")))
R12_PRIV = pathlib.Path(os.environ.get("ICME_R12_PRIVATE_ROOT", str(WT.parent / "runs/icme-r12-internal")))
R12F_PUB = WT / "pilot/transfer/icme_r12f"
R12_PUB = WT / "pilot/transfer/icme_r12"

STAGE = "ICME-R12G"
STARTING_HEAD = "9f5045be1da3481dc4f3bee420976c4720f21239"

FRAMES = 120
Q_ROIS = 64
TRAIN_POOL_R12F = 9
EVAL_R12F = 13

# Task 1 and Task 2 constants (frozen before R12G simulations)
T1_COMPONENTS = ("energy_nmse", "alignment_nmse", "nmse")
T1_SEED_BOOT = 20261224
T2_SCENARIOS = ("iid", "ar1", "ma2", "participant_hetero", "distribution_shift")
T2_FEATURE_SPECS = (
    {"name": "iso_p800", "p": 800, "spectrum": "iso", "rho_feat": 0.0, "phi_x": 0.0,
     "shift": 0.0, "spike_rank": 0, "spike_strength": 0.0},
    {"name": "pl_p800", "p": 800, "spectrum": "powerlaw", "rho_feat": 0.9, "phi_x": 0.0,
     "shift": 0.0, "spike_rank": 0, "spike_strength": 0.0},
)
T2_PAIR = ("pl_p800", "iso_p800")
T2_ARMS = ("A_tuned_ridge", "fixed_df_0.01", "fixed_norm_100")
T2_FIXED_ARMS = ("fixed_df_0.01", "fixed_norm_100")
T2_D_REPS = 600
T2_D_NEST = 150
T2_H_TEST = 4
T2_S_SURR = 99
T2_KNOWN_D = 60
T2_KNOWN_H = 3
T2_KNOWN_S = 79
T2_KNOWN_SNRS = (0.25, 1.0)
T2_TAPER_K = 20
T2_AR_CLIP = 0.98
T2_BOOT_SEED = 20261224
T2_BOOT_REPS = 2000
T2_KNOWN_TYPES = ("benefit_pos", "benefit_neg", "no_benefit")

T3_CONFIGS = (
    {"name": "B270", "budget": 270, "universe_pool": 10, "universe_n": 9, "eval_n": 12,
     "allocs": {"N3": 90, "N6": 45, "N9": 30}, "primary_contrast": ("N3", "N9"),
     "cross_contrast": ("N3", "N6")},
    {"name": "B360_small", "budget": 360, "universe_pool": 6, "universe_n": 6, "eval_n": 5,
     "allocs": {"N3": 120, "N6": 60}, "primary_contrast": ("N3", "N6"),
     "cross_contrast": None},
    {"name": "B270_B180", "budget": 180, "universe_pool": 10, "universe_n": 9, "eval_n": 12,
     "allocs": {"N3": 60, "N6": 30, "N9": 20}, "primary_contrast": ("N3", "N9"),
     "cross_contrast": ("N3", "N6")},
    {"name": "B360_B180", "budget": 180, "universe_pool": 6, "universe_n": 6, "eval_n": 5,
     "allocs": {"N3": 60, "N6": 30}, "primary_contrast": ("N3", "N6"),
     "cross_contrast": None},
)
T3_D_SIM = 80
T3_H_TEST = 2
T3_S_SURR = 49
T3_FEATURE_SPECS = (
    {"name": "iso_p800", "p": 800, "spectrum": "iso", "rho_feat": 0.0, "phi_x": 0.0,
     "shift": 0.0, "spike_rank": 0, "spike_strength": 0.0},
    {"name": "pl_p800", "p": 800, "spectrum": "powerlaw", "rho_feat": 0.9, "phi_x": 0.0,
     "shift": 0.0, "spike_rank": 0, "spike_strength": 0.0},
)
T3_PAIR = ("pl_p800", "iso_p800")

R12G_CAPS = {
    "cpu_core_hours_max": 120.0,
    "max_concurrent_cpu_workers": 8,
    "ram_gb_max": 48.0,
    "gpu_a6000_hours_max": 0.0,
    "additional_private_storage_bytes_max": 12_000_000_000,
    "no_new_participant_data_or_checkpoints_or_downloads": True,
    "no_r11g_worktree_or_data_access": True,
    "no_manuscript_or_existing_outcome_optimization": True,
}


def sha_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def write_json(path, obj, *, private: bool = False) -> None:
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600 if private else 0o644)
    os.replace(tmp, p)


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def hash_u64(s: str) -> int:
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "big")


def append_resource_event(name: str, fields: dict) -> None:
    p = PRIV / "results" / "resource_events_private.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = {"utc": now_utc(), "event": name, **fields}
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, sort_keys=True, ensure_ascii=True) + "\n")
    os.chmod(p, 0o600)
