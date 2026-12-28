#!/usr/bin/env python3
"""PB-R1D common paths, constants, deterministic env and metric definitions.

Inherits verified PB-R1C-R / PB-R1C / PB-R1B-R / PB-R1A artifacts and code.
No new training is performed in PB-R1D; existing maps are reused.
"""
from __future__ import annotations

import os

# Deterministic CPU numerical environment must be set before NumPy imports.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"
os.environ["FLEXIBLAS"] = "openblas"
os.environ["NPY_DISABLE_CPU_FEATURES"] = "X86_V4,AVX512_ICL,AVX512_SPR"

import hashlib
import json
import os as _os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PUBLIC_ROOT = os.path.join(REPO_ROOT, "acmmm", "paper_b")
PBR1D_STAGE_PUBLIC = os.path.join(PUBLIC_ROOT, "pbr1d")
PBR1CR_STAGE_PUBLIC = os.path.join(PUBLIC_ROOT, "pbr1cr")
PBR1C_STAGE_PUBLIC = os.path.join(PUBLIC_ROOT, "pbr1c")
for _p in (PBR1CR_STAGE_PUBLIC, HERE, PBR1C_STAGE_PUBLIC):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import pbr1cr_common as PC  # noqa: E402
import pbr1cr_match as PM  # noqa: E402
import pbr1c_common_v2 as B  # noqa: E402
import pbr1a_common as A  # noqa: E402
import pbr1a_preprocess as PR  # noqa: E402

PBR1D_PRIVATE = os.path.join(PC.PAPER_B_PRIVATE, "pbr1d")
PBR1CR_PRIVATE = PC.PBR1CR_PRIVATE
PBR1C_PRIVATE = PC.PBR1C_PRIVATE
PBR1BR_PRIVATE = PC.PBR1BR_PRIVATE
PBR1A_PRIVATE = PC.PBR1A_PRIVATE
PROTOCOL_PATH = os.path.join(PBR1D_STAGE_PUBLIC, "CMJ_PBR1D_PROTOCOL_FROZEN.json")
PBR1CR_PROTOCOL_PATH = os.path.join(PBR1CR_STAGE_PUBLIC, "CMJ_PBR1CR_PROTOCOL_FROZEN.json")
PBR1C_PROTOCOL_PATH = os.path.join(PBR1C_STAGE_PUBLIC, "CMJ_PBR1C_PROTOCOL_FROZEN.json")
PBR1CR_PROTOCOL_SHA = "efd038b65ae93ee0f899233880f0c94798f68e7cffb055e1c9da08a1918be41d"
PBR1C_PROTOCOL_SHA = "193ba56cbab6746f82d71910979162f85881decb8a6aabe86e401cebbfcad577"

PARTICIPANTS = PC.PARTICIPANTS
SEEDS = PC.SEEDS
N_ROTATIONS = PC.N_ROTATIONS
CONDITIONS = PC.CONDITIONS
TEACHERS = ["native", "pca16_standardized"]
STUDENTS = ["native", "pca16"]
REF_TEACHER = {"native": "pca16_standardized", "pca16_standardized": "native"}
ARMS = ["A", "B", "C", "D", "E"]
ARM_LABELS = {
    "A": "A_unmodified_original_student",
    "B": "B_original_plus_teacher_scalar_delta_on_student_bg_logit",
    "C": "C_original_plus_student_offset_matching_corrected_teacher_anchor_mean_bg_prob",
    "D": "D_original_plus_student_offset_matching_corrected_student_anchor_mean_bg_prob",
    "E": "E_teacher_corrected_retrained_student",
}
CONTROL_ARMS = ["B", "C", "D"]
ORIGINAL_METHOD = "soft_distill_converged"
CORRECTED_VARIANT = "bidirectional_bg_prob_match"
TOL_ATOL = 1e-8
TOL_RTOL = 1e-6
PROB_RESIDUAL_MAX = 1e-10
BOOTSTRAP_RNG_BASE = 20261229
BOOTSTRAP_DRAWS = 10000
NUM_CLASSES = 19
FOREGROUND_CLASSES = list(range(1, 19))
PRIMARY_CONDITION = "10m_uniform"
PRIMARY_TEACHER = "native"
PRIMARY_STUDENT = "pca16"

# Metric definitions (continuous 19-class + restricted foreground + ranking)
CONTINUOUS_METRICS = [
    "macro_f1", "balanced_accuracy", "foreground_macro_f1", "accuracy",
    "nll", "brier", "entropy", "background_mass", "predicted_background_fraction",
    "ece_10bin", "true_background_fraction", "foreground_prevalence",
    "mean_max_prob", "predicted_foreground_classes_present",
    "predicted_effective_classes", "predicted_max_class_share",
    "foreground_coverage_fraction", "background_precision", "background_recall",
    "foreground_vs_background_auroc", "foreground_vs_background_auprc",
]
RESTRICTED_METRICS = [
    "restricted_macro_f1", "restricted_balanced_accuracy",
    "restricted_top1_accuracy", "restricted_nll",
    "restricted_mean_true_class_rank", "restricted_median_true_class_rank",
    "restricted_top3_accuracy", "restricted_top5_accuracy",
]
CELL_SCALAR_METRICS = CONTINUOUS_METRICS + RESTRICTED_METRICS
CONTRAST_METRICS = CELL_SCALAR_METRICS
TRANSITION_METRICS = [
    "n_true_foreground",
    "control_restricted_top1_accuracy", "E_restricted_top1_accuracy",
    "mean_rank_control", "mean_rank_E", "mean_rank_diff_E_minus_control",
    "fraction_rank_improved", "fraction_rank_worsened",
    "fraction_rank_unchanged", "mean_abs_rank_change",
    "correct_to_incorrect_rate", "incorrect_to_correct_rate",
    "correct_to_incorrect_count", "incorrect_to_correct_count",
    "both_correct_rate", "both_incorrect_rate",
]
DETERMINISTIC_ENV = dict(PC.DETERMINISTIC_ENV)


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
        raise FileNotFoundError("PB-R1D protocol missing")
    proto = load_json(PROTOCOL_PATH)
    if proto.get("status") != "FROZEN_BEFORE_SCORING":
        raise RuntimeError("PB-R1D protocol not frozen")
    for rel, sha in proto.get("pinned_code_sha256", {}).items():
        if sha256_file(os.path.join(REPO_ROOT, rel)) != sha:
            raise RuntimeError(f"pinned code hash mismatch: {rel}")
    if sha256_file(PBR1CR_PROTOCOL_PATH) != PBR1CR_PROTOCOL_SHA:
        raise RuntimeError("PB-R1C-R protocol hash mismatch")
    if sha256_file(PBR1C_PROTOCOL_PATH) != PBR1C_PROTOCOL_SHA:
        raise RuntimeError("PB-R1C protocol hash mismatch")
    prereq = proto.get("prerequisites", {})
    for rel, sha in prereq.get("historical_pbr1cr_public_outputs_sha256_preserved", {}).items():
        if sha256_file(os.path.join(REPO_ROOT, rel)) != sha:
            raise RuntimeError(f"historical PB-R1C-R public output changed: {rel}")
    for rel, sha in prereq.get("historical_pbr1cr_private_dependencies_sha256_preserved", {}).items():
        if sha256_file(os.path.join(PBR1CR_PRIVATE, rel)) != sha:
            raise RuntimeError(f"historical PB-R1C-R private dependency changed: {rel}")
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
