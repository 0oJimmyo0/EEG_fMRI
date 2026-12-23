#!/usr/bin/env python3
"""ICME-R12F shared paths, constants and safe helpers (preserves R12 artifacts)."""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import time

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(os.environ.get("ICME_R12F_PRIVATE_ROOT", str(WT.parent / "runs/icme-r12f-internal")))
R12_PRIV = pathlib.Path(os.environ.get("ICME_R12_PRIVATE_ROOT", str(WT.parent / "runs/icme-r12-internal")))
R11_PRIV = pathlib.Path(os.environ.get("ICME_R11_PRIVATE_ROOT", str(WT.parent / "runs/icme-r11-internal")))
R10_PRIV = pathlib.Path(os.environ.get("ICME_R10_PRIVATE_ROOT", str(WT.parent / "runs/icme-r10-internal")))
R9B_PRIV = pathlib.Path(os.environ.get("ICME_R9B_PRIVATE_ROOT", str(WT.parent / "runs/icme-r9b-internal")))
R12_PUB = WT / "pilot/transfer/icme_r12"
R10_PUB = WT / "pilot/transfer/icme_r10"
R11_PUB = WT / "pilot/transfer/icme_r11"

STAGE = "ICME-R12F"
STARTING_HEAD = "7d09139a4ccd0ca93ece903775523ddc0bb82e23"

# Frozen R12 scenario definitions (copied as exact public specs; read-only reference).
R12_SCENARIOS = (
    {"name": "iso_p800_iid", "p": 800, "spectrum": "iso", "rho_feat": 0.0, "phi_x": 0.0,
     "shift": 0.0, "group": "iid", "phi_y": 0.0, "spike_rank": 0, "spike_strength": 0.0},
    {"name": "pl_p380_iid", "p": 380, "spectrum": "powerlaw", "rho_feat": 0.9, "phi_x": 0.0,
     "shift": 0.0, "group": "iid", "phi_y": 0.0, "spike_rank": 0, "spike_strength": 0.0},
    {"name": "pl_p800_iid", "p": 800, "spectrum": "powerlaw", "rho_feat": 0.9, "phi_x": 0.0,
     "shift": 0.0, "group": "iid", "phi_y": 0.0, "spike_rank": 0, "spike_strength": 0.0},
    {"name": "pl_p1140_iid", "p": 1140, "spectrum": "powerlaw", "rho_feat": 0.9, "phi_x": 0.0,
     "shift": 0.0, "group": "iid", "phi_y": 0.0, "spike_rank": 0, "spike_strength": 0.0},
    {"name": "spike_p800_iid", "p": 800, "spectrum": "spike", "rho_feat": 0.0, "phi_x": 0.0,
     "shift": 0.0, "group": "iid", "phi_y": 0.0, "spike_rank": 8, "spike_strength": 8.0},
    {"name": "shift_p800_iid", "p": 800, "spectrum": "powerlaw", "rho_feat": 0.9, "phi_x": 0.0,
     "shift": 0.7, "group": "iid", "phi_y": 0.0, "spike_rank": 0, "spike_strength": 0.0},
    {"name": "ar_iso_p800", "p": 800, "spectrum": "iso", "rho_feat": 0.0, "phi_x": 0.7,
     "shift": 0.0, "group": "ar", "phi_y": 0.7, "spike_rank": 0, "spike_strength": 0.0},
    {"name": "ar_shift_pl_p800", "p": 800, "spectrum": "powerlaw", "rho_feat": 0.9, "phi_x": 0.7,
     "shift": 0.7, "group": "ar", "phi_y": 0.7, "spike_rank": 0, "spike_strength": 0.0},
)
SCEN_BY_NAME = {s["name"]: s for s in R12_SCENARIOS}
R12_PRIMARY_PAIRS = (
    ("pl_p800_iid", "iso_p800_iid"),
    ("pl_p800_iid", "spike_p800_iid"),
    ("shift_p800_iid", "pl_p800_iid"),
    ("pl_p380_iid", "pl_p1140_iid"),
    ("ar_shift_pl_p800", "ar_iso_p800"),
)

TRAIN_POOL = 9
EVAL_PARTICIPANTS = 13
FRAMES = 120
Q_ROIS = 64
NULL_REPS = 600
SHARED_MANIFEST_REPS = 600
SHARED_MANIFEST_ARMS = ("A_tuned_ridge", "fixed_df_0.01", "fixed_df_0.05",
                        "fixed_norm_100", "NEC_0.01", "NEC_0.05", "NEC_0.10", "NEC_0.25")

# R12F-C constants (frozen in R12F_FROZEN_CONFIG.json before execution)
PRIMARY_SCENARIOS = ("iso_p800_iid", "pl_p800_iid", "shift_p800_iid",
                     "ar_iso_p800", "ar_shift_pl_p800")
PRIMARY_PAIRS = (
    ("pl_p800_iid", "iso_p800_iid"),
    ("shift_p800_iid", "pl_p800_iid"),
    ("ar_shift_pl_p800", "ar_iso_p800"),
)
DIAG_ARMS = ("A_tuned_ridge", "fixed_df_0.01", "fixed_df_0.05", "fixed_norm_100")
FIXED_ARMS = ("fixed_df_0.01", "fixed_df_0.05", "fixed_norm_100")
DIAG_REPS = 600
SURROGATE_DESIGNS = 100
SURROGATE_DRAWS = 199
SURROGATE_TEST_DRAWS = 6
KNOWN_REPS = 200
KNOWN_SNRS = (0.5, 2.0, 8.0)
KNOWN_SURROGATE_DESIGNS = 60
KNOWN_SURROGATE_DRAWS = 99
KNOWN_SURROGATE_TEST_DRAWS = 2
TAPER_K = 20
AR_CLIP = 0.98
BOOTSTRAP_SEED = 20261222
BOOTSTRAP_REPLICATES = 10000

R12F_CAPS = {
    "cpu_core_hours_max": 120.0,
    "max_concurrent_cpu_workers": 8,
    "ram_gb_max": 48.0,
    "gpu_a6000_hours_max": 0.0,
    "additional_private_storage_bytes_max": 15_000_000_000,
    "no_new_participant_data_or_checkpoints_or_downloads": True,
    "no_new_neurobolt_access": True,
    "no_third_dataset_access": True,
    "no_r11g_worktree_or_acm_mm_access": True,
    "no_manuscript_or_mitigation_search": True,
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
