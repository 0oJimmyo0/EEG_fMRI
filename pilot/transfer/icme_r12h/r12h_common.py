#!/usr/bin/env python3
"""ICME-R12H shared paths, constants, condition schemas and frozen grids.

This additive stage uses only authorized frozen R10 ds007216 feature caches and
B360 allocation manifests as read-only feature geometry. No real fMRI targets
are loaded for simulation design or evaluation. Public artifacts must not
contain participant identifiers, private paths, raw arrays or private hashes.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import time

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(
    os.environ.get("ICME_R12H_PRIVATE_ROOT", str(WT.parent / "runs/icme-r12h-internal"))
)
R10_PRIV = pathlib.Path(
    os.environ.get("ICME_R10_PRIVATE_ROOT", str(WT.parent / "runs/icme-r10-internal"))
)
R9B_PRIV = pathlib.Path(
    os.environ.get("ICME_R9B_PRIVATE_ROOT", str(WT.parent / "runs/icme-r9b-internal"))
)
R10_PUB = WT / "pilot/transfer/icme_r10"
R12G_PUB = WT / "pilot/transfer/icme_r12g"

STAGE = "ICME-R12H"
STARTING_HEAD = "f2b946698dbbae72943090e103f6dae51f090f07"
PROTOCOL_VERSION = "R12H-PROTOCOL-V1"
CONFIG_VERSION = "R12H-FROZEN-CONFIG-V1"

REPS = ("C1", "C2", "F1", "F2")
PRIMARY_REPS = ("C1", "F1")
SENS_REPS = ("C2", "F2")
TEACHERS = ("common_balanced", "C1_planted", "F1_planted")
MAPPINGS = ("shared", "participant_varying")
RESIDUAL_TYPES = ("correlated", "iid")
SNR_LEVELS = {"null": 0.0, "weak": 0.1, "moderate": 0.5, "strong": 2.0}
SNR_STRATA = ("weak", "moderate", "strong")

TEACHER_K = 4
VARYING_ETA = 0.5
CORR_PHI = 0.6
CORR_ROI_RHO = 0.4

FRAMES = 120
Q_ROIS = 64
N_PARTICIPANTS = 23
N_TRAIN_CORE = 10
N_EVAL = 13

ALPHA_GRID = (
    1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0,
    100.0, 1000.0, 10000.0, 100000.0,
)
ALPHA_GRID_HIST = ALPHA_GRID[:11]
FIXED_DF_RHO = 0.01
FIXED_NORM_ALPHA = 100.0

ARMS = ("A", "H", "C_rho0.01", "fixed_norm100", "CV_1SE")
PRIMARY_READOUT_PAIR = ("A", "C_rho0.01")
READOUT_PAIRS = (
    ("A", "C_rho0.01"),
    ("A", "fixed_norm100"),
    ("A", "CV_1SE"),
    ("C_rho0.01", "fixed_norm100"),
    ("C_rho0.01", "CV_1SE"),
    ("fixed_norm100", "CV_1SE"),
)
ALLOC_LABELS = ("N3", "N6", "N9")
PRIMARY_ALLOCATIONS = ("N3", "N9")

D_PRIMARY = 500
D_SENSITIVITY = 100
D_REFERENCE = 200
REF_BOOT_REPS = 2000
BOOT_SEED = 20261225

# Frozen metric names for simulation aggregation
METRICS = (
    "nmse", "raw_mse", "energy_nmse", "alignment_nmse", "zero_nmse",
    "trainmean_nmse", "improvement_zero", "improvement_trainmean",
    "pearson_r", "r2_eval", "delta_nmse",
)
METRIC_IDX = {k: i for i, k in enumerate(METRICS)}

R12H_CAPS = {
    "cpu_core_hours_max": 150.0,
    "max_concurrent_cpu_workers": 8,
    "ram_gb_max": 48.0,
    "gpu_a6000_hours_max": 0.0,
    "additional_private_storage_bytes_max": 12_000_000_000,
    "downloads_bytes_max": 0,
    "new_participant_payload_bytes": 0,
}

# Frozen decision thresholds (pre-outcome) for Task 4 classification.
USEFULNESS_CI_Z = 1.959963984540054
EXPECTED_REVERSAL_BOOT_ALPHA = 0.05
FINITE_REVERSAL_RATE_MIN = 0.10
USEFUL_MIN_CELLS = 2


def hash_u64(s: str) -> int:
    return int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:8], "big")


def seed63(s: str) -> int:
    return hash_u64(s) & ((1 << 63) - 1)


def sha_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_json(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def write_json(path, obj, *, private: bool = False):
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600 if private else 0o644)
    os.replace(tmp, p)


def write_csv(path, rows, fieldnames=None):
    import csv
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for r in rows:
            for k in r:
                if k not in fieldnames:
                    fieldnames.append(k)
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def append_resource_event(name: str, fields: dict):
    p = PRIV / "results" / "resource_events_private.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = {"utc": now_utc(), "event": name, **fields}
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, sort_keys=True, ensure_ascii=True) + "\n")
    os.chmod(p, 0o600)


def signal_key(teacher: str, mapping: str) -> str:
    return f"{teacher}|{mapping}"


def build_conditions():
    """Return (all_conditions, primary_names, sensitivity_names).

    Conditions are immutable dictionaries; name uniquely identifies teacher
    (None for null), mapping, residual type, SNR stratum and coefficients.
    """
    conds = []
    # Primary: correlated residual, shared mapping, plus correlated null.
    conds.append({
        "name": "null_correlated", "teacher": None, "mapping": "shared",
        "residual": "correlated", "snr_stratum": "null", "snr": 0.0,
        "c_s": 0.0, "c_e": 1.0, "primary": True,
    })
    for teacher in TEACHERS:
        for snr_name in SNR_STRATA:
            snr = float(SNR_LEVELS[snr_name])
            cs = (snr / (1.0 + snr)) ** 0.5
            ce = (1.0 / (1.0 + snr)) ** 0.5
            conds.append({
                "name": f"{teacher}|shared|correlated|{snr_name}",
                "teacher": teacher, "mapping": "shared", "residual": "correlated",
                "snr_stratum": snr_name, "snr": snr,
                "c_s": float(cs), "c_e": float(ce), "primary": True,
            })
    conds.append({
        "name": "null_iid", "teacher": None, "mapping": "shared",
        "residual": "iid", "snr_stratum": "null", "snr": 0.0,
        "c_s": 0.0, "c_e": 1.0, "primary": False,
    })
    for residual in RESIDUAL_TYPES:
        for mapping in MAPPINGS:
            for teacher in TEACHERS:
                for snr_name in SNR_STRATA:
                    primary = (residual == "correlated" and mapping == "shared")
                    if primary:
                        continue
                    snr = float(SNR_LEVELS[snr_name])
                    cs = (snr / (1.0 + snr)) ** 0.5
                    ce = (1.0 / (1.0 + snr)) ** 0.5
                    conds.append({
                        "name": f"{teacher}|{mapping}|{residual}|{snr_name}",
                        "teacher": teacher, "mapping": mapping,
                        "residual": residual, "snr_stratum": snr_name,
                        "snr": snr, "c_s": float(cs), "c_e": float(ce),
                        "primary": False,
                    })
    primary_names = [c["name"] for c in conds if c["primary"]]
    sensitivity_names = [c["name"] for c in conds if not c["primary"]]
    return conds, primary_names, sensitivity_names


CONDITIONS, PRIMARY_COND_NAMES, SENSITIVITY_COND_NAMES = build_conditions()
COND_BY_NAME = {c["name"]: c for c in CONDITIONS}

GRIDS = {
    "primary": {
        "reps": list(PRIMARY_REPS),
        "conditions": list(PRIMARY_COND_NAMES),
        "draws": D_PRIMARY,
        "residual_namespace": "test",
    },
    "sensitivity_rep": {
        "reps": list(SENS_REPS),
        "conditions": list(PRIMARY_COND_NAMES),
        "draws": D_SENSITIVITY,
        "residual_namespace": "test",
    },
    "sensitivity_mechanism": {
        "reps": list(PRIMARY_REPS),
        "conditions": list(SENSITIVITY_COND_NAMES),
        "draws": D_SENSITIVITY,
        "residual_namespace": "test",
    },
    "reference": {
        "reps": list(PRIMARY_REPS),
        "conditions": list(PRIMARY_COND_NAMES),
        "draws": D_REFERENCE,
        "residual_namespace": "reference",
    },
}
