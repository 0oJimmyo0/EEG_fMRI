#!/usr/bin/env python3
"""PB-R1E common constants, inherited settings and historical preservation."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PUBLIC_ROOT = os.path.join(REPO_ROOT, "acmmm", "paper_b")
PBR1E_STAGE_PUBLIC = os.path.join(PUBLIC_ROOT, "pbr1e")
PBR1D_STAGE_PUBLIC = os.path.join(PUBLIC_ROOT, "pbr1d")
for _p in (PBR1D_STAGE_PUBLIC, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import pbr1d_common as D  # noqa: E402
import pbr1d_offsets as DO  # noqa: E402
# Re-export inherited modules used by PB-R1E production code.
PC = D.PC
PM = D.PM
B = D.B
A = D.A
PR = D.PR

PBR1E_PRIVATE = os.path.join(D.PC.PAPER_B_PRIVATE, "pbr1e")
PBR1D_PRIVATE = D.PBR1D_PRIVATE
PBR1CR_PRIVATE = D.PBR1CR_PRIVATE
PBR1C_PRIVATE = D.PBR1C_PRIVATE
PBR1BR_PRIVATE = D.PBR1BR_PRIVATE
PBR1A_PRIVATE = D.PBR1A_PRIVATE
PROTOCOL_PATH = os.path.join(PBR1E_STAGE_PUBLIC, "CMJ_PBR1E_PROTOCOL_FROZEN.json")
PBR1D_PROTOCOL_PATH = os.path.join(PBR1D_STAGE_PUBLIC, "CMJ_PBR1D_PROTOCOL_FROZEN.json")
PBR1D_PROTOCOL_SHA = "e8902adda11b1888457d0ffad4e1d3990427a4fc768f3b3e9d98fb29436079b3"
PBR1CR_PROTOCOL_PATH = D.PBR1CR_PROTOCOL_PATH
PBR1C_PROTOCOL_PATH = D.PBR1C_PROTOCOL_PATH
PBR1CR_PROTOCOL_SHA = D.PBR1CR_PROTOCOL_SHA
PBR1C_PROTOCOL_SHA = D.PBR1C_PROTOCOL_SHA

PARTICIPANTS = D.PARTICIPANTS
SEEDS = D.SEEDS
N_ROTATIONS = D.N_ROTATIONS
CONDITIONS = D.CONDITIONS
TEACHERS = D.TEACHERS
STUDENTS = D.STUDENTS
REF_TEACHER = D.REF_TEACHER
ARMS = ["A", "C", "E", "F"]
ARM_LABELS = {
    "A": "A_unmodified_original_student",
    "C": "C_R1D_original_plus_bg_offset_matching_corrected_teacher_anchor_mean_bg_prob",
    "E": "E_R1D_teacher_corrected_retrained_student",
    "F": "F_original_weights_frozen_full_class_offsets_matching_corrected_teacher_targets",
}
PAIR_CONTRASTS = [("E", "F"), ("F", "C"), ("F", "A")]
DIRECT_CONTRASTS = ["E_native_minus_A_pca16_original", "F_native_minus_A_pca16_original"]
ORIGINAL_METHOD = D.ORIGINAL_METHOD
CORRECTED_VARIANT = D.CORRECTED_VARIANT
TOL_ATOL = D.TOL_ATOL
TOL_RTOL = D.TOL_RTOL
PROB_RESIDUAL_MAX = 1e-10
F_SOLVER_TARGET = 1e-12
F_Q_FLOOR = 1e-15
F_MAX_ITER = 200
BOOTSTRAP_RNG_BASE = 20261231
BOOTSTRAP_DRAWS = 10000
NUM_CLASSES = 19
FOREGROUND_CLASSES = list(range(1, 19))
PRIMARY_CONDITION = "10m_uniform"
PRIMARY_TEACHER = "native"
PRIMARY_STUDENT = "pca16"
CONTINUOUS_METRICS = D.CONTINUOUS_METRICS
RESTRICTED_METRICS = D.RESTRICTED_METRICS
CELL_SCALAR_METRICS = D.CELL_SCALAR_METRICS
CONTRAST_METRICS = D.CONTRAST_METRICS
TRANSITION_METRICS = D.TRANSITION_METRICS
DETERMINISTIC_ENV = dict(D.DETERMINISTIC_ENV)


def numerical_environment():
    return {k: os.environ.get(k) for k in DETERMINISTIC_ENV}


def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json_atomic(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def _check_hash_map(prereq, key, root, label):
    for rel, sha in prereq.get(key, {}).items():
        pth = os.path.join(root, rel)
        if not os.path.isfile(pth) or sha256_file(pth) != sha:
            raise RuntimeError(f"historical {label} changed: {rel}")


def verify_protocol():
    if not os.path.isfile(PROTOCOL_PATH):
        raise FileNotFoundError("PB-R1E protocol missing")
    proto = load_json(PROTOCOL_PATH)
    if proto.get("status") != "FROZEN_BEFORE_SCORING":
        raise RuntimeError("PB-R1E protocol not frozen")
    for rel, sha in proto.get("pinned_code_sha256", {}).items():
        if sha256_file(os.path.join(REPO_ROOT, rel)) != sha:
            raise RuntimeError(f"pinned code hash mismatch: {rel}")
    if sha256_file(PBR1D_PROTOCOL_PATH) != PBR1D_PROTOCOL_SHA:
        raise RuntimeError("PB-R1D protocol hash mismatch")
    if sha256_file(PBR1CR_PROTOCOL_PATH) != PBR1CR_PROTOCOL_SHA:
        raise RuntimeError("PB-R1C-R protocol hash mismatch")
    if sha256_file(PBR1C_PROTOCOL_PATH) != PBR1C_PROTOCOL_SHA:
        raise RuntimeError("PB-R1C protocol hash mismatch")
    prereq = proto.get("prerequisites", {})
    _check_hash_map(prereq, "historical_pbr1d_public_outputs_sha256_preserved", REPO_ROOT, "PB-R1D public output")
    _check_hash_map(prereq, "historical_pbr1d_private_outputs_sha256_preserved", PBR1D_PRIVATE, "PB-R1D private output")
    _check_hash_map(prereq, "historical_pbr1cr_public_outputs_sha256_preserved", REPO_ROOT, "PB-R1C-R public output")
    _check_hash_map(prereq, "historical_pbr1cr_private_dependencies_sha256_preserved", PBR1CR_PRIVATE, "PB-R1C-R private dependency")
    _check_hash_map(prereq, "historical_pbr1c_private_dependencies_sha256_preserved", PBR1C_PRIVATE, "PB-R1C private dependency")
    _check_hash_map(prereq, "historical_pbr1br_private_dependencies_sha256_preserved", PBR1BR_PRIVATE, "PB-R1B-R private dependency")
    _check_hash_map(prereq, "historical_pbr1br_public_outputs_sha256_preserved", REPO_ROOT, "PB-R1B-R public output")
    if numerical_environment() != DETERMINISTIC_ENV:
        raise RuntimeError("deterministic BLAS/NumPy-CPU environment not set")
    return proto
