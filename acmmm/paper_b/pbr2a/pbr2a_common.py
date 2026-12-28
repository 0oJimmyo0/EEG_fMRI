#!/usr/bin/env python3
"""PB-R2A common constants, inherited paths, shared bootstrap and protocol checks."""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PUBLIC_ROOT = os.path.join(REPO_ROOT, "acmmm", "paper_b")
PBR2A_STAGE_PUBLIC = os.path.join(PUBLIC_ROOT, "pbr2a")
for _p in (os.path.join(PUBLIC_ROOT, "pbr1e"),
           os.path.join(PUBLIC_ROOT, "pbr1d"),
           os.path.join(PUBLIC_ROOT, "pbr1cr"),
           os.path.join(PUBLIC_ROOT, "pbr1c"),
           os.path.join(PUBLIC_ROOT, "pbr1br"),
           os.path.join(PUBLIC_ROOT, "pbr1b"),
           os.path.join(PUBLIC_ROOT, "pbr1a"),
           HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import pbr1a_common as A  # noqa: E402
import pbr1a_preprocess as PR  # noqa: E402
import pbr1d_worker as DW  # noqa: E402
import pbr1e_common as E  # noqa: E402
import pbr1e_offsets as OF  # noqa: E402
import pbr1br_solver_v2 as S2  # noqa: E402
import pbr1br_common_v2 as B2  # noqa: E402

PAPER_B_PRIVATE = A.PAPER_B_PRIVATE
PBR2A_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr2a")
PBR1A_PRIVATE = A.PRIVATE_ROOT
PBR1BR_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr1br")
PBR1C_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr1c")
PBR1CR_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr1cr")
PBR1D_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr1d")
PBR1E_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr1e")
PROTOCOL_PATH = os.path.join(PBR2A_STAGE_PUBLIC, "CMJ_PBR2A_PROTOCOL_FROZEN.json")
PBR1D_PROTOCOL_PATH = os.path.join(PUBLIC_ROOT, "pbr1d", "CMJ_PBR1D_PROTOCOL_FROZEN.json")
PBR1E_PROTOCOL_PATH = os.path.join(PUBLIC_ROOT, "pbr1e", "CMJ_PBR1E_PROTOCOL_FROZEN.json")
PBR1CR_PROTOCOL_PATH = os.path.join(PUBLIC_ROOT, "pbr1cr", "CMJ_PBR1CR_PROTOCOL_FROZEN.json")
PBR1CR_PROTOCOL_SHA = "efd038b65ae93ee0f899233880f0c94798f68e7cffb055e1c9da08a1918be41d"
PBR1D_PROTOCOL_SHA = "e8902adda11b1888457d0ffad4e1d3990427a4fc768f3b3e9d98fb29436079b3"
PBR1E_PROTOCOL_SHA = "f767f6a6d6e947b6a7c54d6c6725afc2c6a33f095c79dd72c3655624a8ebce71"
PBR1E_WORKER_PROTOCOL_SHA = "90f2213fd4fd4399109f3f28914c2a434d4b622aadaaa18a2663f4b35d97fa63"
PBR1B_SHA = "c414fe5ba0ae66f6ec92592e0d8f34e210cc114748b480f9c62a0ba973c71a13"
PBR1C_SHA = "193ba56cbab6746f82d71910979162f85881decb8a6aabe86e401cebbfcad577"
PBR1A_SHA = "97adb0d547cc42cdc06979514bb841ca5f5f11445155e3e4ea0c6f4124b91dbb"
PBR1BR_SHA = "35beab7f83f005fbd42b8a2d3ddff141c9e3f23bb1e82283983e85ce694efc2e"

PARTICIPANTS = A.PARTICIPANTS
SEEDS = A.SEEDS
N_ROTATIONS = A.N_ROTATIONS
CONDITIONS = ["3m_uniform", "10m_uniform", "30m_uniform", "all_pair"]
TEACHERS = ["native", "pca16_standardized"]
STUDENTS = ["native", "pca16"]
VARIANTS = ["original", "corrected"]
ARMS_PAIRWISE = ["A", "C", "E", "F"]
ARMS_REG = ["A", "E", "F"]
ORIGINAL_METHOD = E.ORIGINAL_METHOD
CORRECTED_VARIANT = E.CORRECTED_VARIANT
REF_TEACHER = E.REF_TEACHER
TOL_ATOL = 1e-8
TOL_RTOL = 1e-6
PROB_RESIDUAL_MAX = 1e-10
BOOTSTRAP_DRAWS = 10000
SHARED_BOOTSTRAP_BASE = 20261232
TASK3_BOOTSTRAP_BASE = 20261233
NUM_CLASSES = 19
CONST_LAMBDA = 1.0 / 600.0
HISTORICAL_LAMBDA_10M = 1.0 / 600.0
REGIME_HIST = "historical_lambda_inv_n"
REGIME_CONST = "constant_lambda_1_600"
PRIMARY_CONDITION = "10m_uniform"
PRIMARY_TEACHER = "native"
PRIMARY_STUDENT = "pca16"
PAIRWISE_METRICS = [
    "restricted_macro_f1", "macro_f1", "accuracy", "restricted_balanced_accuracy",
    "balanced_accuracy", "background_recall", "restricted_nll", "nll", "brier",
    "foreground_vs_background_auroc", "foreground_vs_background_auprc", "pairwise_auroc",
]
REG_METRICS = E.CELL_SCALAR_METRICS
TRANSITION_METRICS = E.TRANSITION_METRICS
DETERMINISTIC_ENV = dict(E.DETERMINISTIC_ENV)


def numerical_environment():
    return {k: os.environ.get(k) for k in DETERMINISTIC_ENV}


def sha256_file(path):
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


def _hash_map(prereq, key, root, label):
    for rel, sha in prereq.get(key, {}).items():
        pth = os.path.join(root, rel)
        if not os.path.isfile(pth) or sha256_file(pth) != sha:
            raise RuntimeError(f"historical {label} changed: {rel}")


def verify_protocol():
    if not os.path.isfile(PROTOCOL_PATH):
        raise FileNotFoundError("PB-R2A protocol missing")
    proto = load_json(PROTOCOL_PATH)
    if proto.get("status") != "FROZEN_BEFORE_SCORING":
        raise RuntimeError("PB-R2A protocol not frozen")
    for rel, sha in proto.get("pinned_code_sha256", {}).items():
        if sha256_file(os.path.join(REPO_ROOT, rel)) != sha:
            raise RuntimeError(f"pinned code hash mismatch: {rel}")
    if sha256_file(PBR1E_PROTOCOL_PATH) != PBR1E_PROTOCOL_SHA:
        raise RuntimeError("PB-R1E protocol hash mismatch")
    if sha256_file(PBR1D_PROTOCOL_PATH) != PBR1D_PROTOCOL_SHA:
        raise RuntimeError("PB-R1D protocol hash mismatch")
    if sha256_file(PBR1CR_PROTOCOL_PATH) != PBR1CR_PROTOCOL_SHA:
        raise RuntimeError("PB-R1C-R protocol hash mismatch")
    prereq = proto.get("prerequisites", {})
    _hash_map(prereq, "historical_pbr1e_public_outputs_sha256_preserved", REPO_ROOT, "PB-R1E public output")
    _hash_map(prereq, "historical_pbr1e_private_outputs_sha256_preserved", PBR1E_PRIVATE, "PB-R1E private output")
    _hash_map(prereq, "historical_pbr1d_public_outputs_sha256_preserved", REPO_ROOT, "PB-R1D public output")
    _hash_map(prereq, "historical_pbr1d_private_outputs_sha256_preserved", PBR1D_PRIVATE, "PB-R1D private output")
    _hash_map(prereq, "historical_pbr1cr_public_outputs_sha256_preserved", REPO_ROOT, "PB-R1C-R public output")
    _hash_map(prereq, "historical_pbr1cr_private_dependencies_sha256_preserved", PBR1CR_PRIVATE, "PB-R1C-R private dependency")
    _hash_map(prereq, "historical_pbr1c_private_dependencies_sha256_preserved", PBR1C_PRIVATE, "PB-R1C private dependency")
    _hash_map(prereq, "historical_pbr1br_private_dependencies_sha256_preserved", PBR1BR_PRIVATE, "PB-R1B-R private dependency")
    _hash_map(prereq, "historical_pbr1br_public_outputs_sha256_preserved", REPO_ROOT, "PB-R1B-R public output")
    _hash_map(prereq, "historical_pbr1a_private_dependencies_sha256_preserved", PBR1A_PRIVATE, "PB-R1A private dependency")
    if numerical_environment() != DETERMINISTIC_ENV:
        raise RuntimeError("deterministic BLAS/NumPy-CPU environment not set")
    return proto


def shared_bootstrap_indices(base=None):
    """Fixed 10,000 x 17 participant index matrix shared across all contrasts/metrics."""
    b = SHARED_BOOTSTRAP_BASE if base is None else int(base)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([b])))
    idx = rng.integers(0, len(PARTICIPANTS), size=(BOOTSTRAP_DRAWS, len(PARTICIPANTS)), dtype=np.int64)
    return idx


def tie_aware_auc(scores, positive_mask):
    """Exact tie-aware AUROC for binary labels; requires both classes present."""
    scores = np.asarray(scores, dtype=np.float64)
    pos = np.asarray(positive_mask, dtype=bool)
    n_pos = int(np.sum(pos)); n_neg = int(scores.shape[0] - n_pos)
    if n_pos <= 0 or n_neg <= 0:
        return None
    # Average ranks ascending; formula reduces to Mann-Whitney with 0.5 ties.
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(scores.shape[0], dtype=np.float64)
    i = 0
    while i < scores.shape[0]:
        j = i + 1
        while j < scores.shape[0] and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)  # 1-based ranks i+1..j average
        ranks[order[i:j]] = avg_rank
        i = j
    pos_rank_sum = float(np.sum(ranks[pos]))
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(auc)
