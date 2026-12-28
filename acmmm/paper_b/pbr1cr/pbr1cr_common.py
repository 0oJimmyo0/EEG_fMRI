#!/usr/bin/env python3
"""PB-R1C-R common paths, constants, deterministic env and inherited helpers.

Inherits PB-R1C v6 deterministic CPU environment, verified splits, manifests,
teacher maps, metrics, bootstrap and information restrictions.
"""
from __future__ import annotations

import os

# Must be set before NumPy / BLAS libraries load (inherited PB-R1C v6 rule).
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"
os.environ["FLEXIBLAS"] = "openblas"
os.environ["NPY_DISABLE_CPU_FEATURES"] = "X86_V4,AVX512_ICL,AVX512_SPR"

import hashlib
import json
import math
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PUBLIC_ROOT = os.path.join(REPO_ROOT, "acmmm", "paper_b")
PBR1C_STAGE_PUBLIC = os.path.join(PUBLIC_ROOT, "pbr1c")
PBR1CR_STAGE_PUBLIC = os.path.join(PUBLIC_ROOT, "pbr1cr")
PAPER_B_PRIVATE = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
PBR1A_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr1a")
PBR1B_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr1b")
PBR1BR_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr1br")
PBR1C_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr1c")
PBR1CR_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr1cr")

for _p in (PBR1C_STAGE_PUBLIC, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import pbr1c_common_v2 as B  # noqa: E402
import pbr1a_common as A  # noqa: E402
import pbr1a_preprocess as PR  # noqa: E402
import pbr1br_solver_v2 as S  # noqa: E402

PROTOCOL_PATH = os.path.join(PBR1CR_STAGE_PUBLIC, "CMJ_PBR1CR_PROTOCOL_FROZEN.json")
ERRATUM_PATH = os.path.join(PBR1CR_STAGE_PUBLIC, "CMJ_PBR1CR_BACKGROUND_MATCH_ERRATUM.json")
PBR1C_PROTOCOL_PATH = os.path.join(PBR1C_STAGE_PUBLIC, "CMJ_PBR1C_PROTOCOL_FROZEN.json")
PBR1C_PROTOCOL_SHA = "193ba56cbab6746f82d71910979162f85881decb8a6aabe86e401cebbfcad577"
PBR1C_RESULTS_PATH = os.path.join(PUBLIC_ROOT, "PB_R1C_RESULTS.json")
PBR1C_TEACHER_AUDIT_PATH = os.path.join(PBR1C_STAGE_PUBLIC, "CMJ_PBR1C_TEACHER_AUDIT.json")

PARTICIPANTS = B.PARTICIPANTS
SEEDS = B.SEEDS
N_ROTATIONS = B.N_ROTATIONS
CONDITIONS = B.CONDITIONS
STUDENT_REPS = B.STUDENT_REPS
TEACHER_REPS = ["native", "pca16_standardized"]
ORIGINAL_VARIANT = "original"
HIST_RAWLOGIT_VARIANT = "bidirectional_bg_logit_match"
PROB_MATCH_VARIANT = "bidirectional_bg_prob_match"
ALL_VARIANTS = [ORIGINAL_VARIANT, HIST_RAWLOGIT_VARIANT, PROB_MATCH_VARIANT]
METHOD = "soft_distill_converged"
SOFT_C = B.SOFT_C
SOLVER_GTOL = B.SOLVER_GTOL
TOL_ATOL = B.TOL_ATOL
TOL_RTOL = B.TOL_RTOL
PROB_RESIDUAL_MAX = 1e-10
BOOT_METRICS = B.BOOT_METRICS
CORE_METRICS = B.CORE_METRICS
DIAG_FIELDS = B.DIAG_FIELDS
BOOTSTRAP_RNG_BASE = B.BOOTSTRAP_RNG_BASE
BOOTSTRAP_DRAWS = B.BOOTSTRAP_DRAWS
NUM_CLASSES = B.NUM_CLASSES
SHUFFLE_RNG_BASE = B.SHUFFLE_RNG_BASE

DETERMINISTIC_ENV = {
    "OPENBLAS_CORETYPE": "Haswell",
    "FLEXIBLAS": "openblas",
    "NPY_DISABLE_CPU_FEATURES": "X86_V4,AVX512_ICL,AVX512_SPR",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
}


def numerical_environment():
    return {k: os.environ.get(k) for k in DETERMINISTIC_ENV}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json_atomic(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(A.clean_json(obj), f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def verify_protocol():
    if not os.path.isfile(PROTOCOL_PATH):
        raise FileNotFoundError("PB-R1C-R protocol missing")
    proto = load_json(PROTOCOL_PATH)
    if proto.get("status") != "FROZEN_BEFORE_SCORING":
        raise RuntimeError("PB-R1C-R protocol not frozen")
    for rel, sha in proto.get("pinned_code_sha256", {}).items():
        if sha256_file(os.path.join(REPO_ROOT, rel)) != sha:
            raise RuntimeError(f"pinned code hash mismatch: {rel}")
    if sha256_file(PBR1C_PROTOCOL_PATH) != PBR1C_PROTOCOL_SHA:
        raise RuntimeError("PB-R1C v6 protocol hash mismatch")
    prereq = proto.get("prerequisites", {})
    for rel, sha in prereq.get("historical_pbr1c_public_outputs_sha256_preserved", {}).items():
        if sha256_file(os.path.join(REPO_ROOT, rel)) != sha:
            raise RuntimeError(f"historical PB-R1C public output changed: {rel}")
    for rel, sha in prereq.get("historical_pbr1c_private_dependencies_sha256_preserved", {}).items():
        if sha256_file(os.path.join(PBR1C_PRIVATE, rel)) != sha:
            raise RuntimeError(f"historical PB-R1C private dependency changed: {rel}")
    for rel, sha in prereq.get("historical_pbr1br_private_dependencies_sha256_preserved", {}).items():
        if sha256_file(os.path.join(PBR1BR_PRIVATE, rel)) != sha:
            raise RuntimeError(f"historical PB-R1BR private dependency changed: {rel}")
    for rel, sha in prereq.get("historical_pbr1br_public_outputs_sha256_preserved", {}).items():
        if sha256_file(os.path.join(REPO_ROOT, rel)) != sha:
            raise RuntimeError(f"historical PB-R1BR public output changed: {rel}")
    if numerical_environment() != DETERMINISTIC_ENV:
        raise RuntimeError("deterministic BLAS/NumPy-CPU environment not set")
    return proto
