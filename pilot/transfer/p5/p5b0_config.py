"""Frozen P5-B0 configuration constants backed by P5B0_CONFIG.json."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

P5_DIR = Path(__file__).resolve().parent
WORKTREE = P5_DIR.parents[2]
ROOT = P5_DIR.parents[4]
CONFIG_PATH = P5_DIR / "P5B0_CONFIG.json"
EVALUATION_CONFIG_PATH = P5_DIR / "P5B0_EVALUATION_CONFIG.json"
CONFIG: dict[str, Any] = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

SCHEMA = str(CONFIG["schema"])
STAGE = str(CONFIG["stage"])
STATUS = str(CONFIG["status"])
SEED = int(CONFIG["seed"])
FOLD_SEED = int(CONFIG["fold_seed"])
DATASET_REVISION = str(CONFIG["dataset_revision"])
OFFICIAL_NEUROBOLT_REVISION = str(CONFIG["official_neurobolt_revision"])
P0_ROLE_MANIFEST_SHA256 = str(CONFIG["p0_role_manifest_sha256"])
SUPPORT_START, SUPPORT_STOP = (int(x) for x in CONFIG["support_frames_inclusive"])
SUPPORT = np.arange(SUPPORT_START, SUPPORT_STOP + 1, dtype=np.int64)
SUPPORT_FRAMES = int(CONFIG["support_frame_count"])
TR_SECONDS = float(CONFIG["tr_seconds"])
if SUPPORT.tolist() != list(range(33, 534)) or len(SUPPORT) != 501 or int(SUPPORT_FRAMES) != 501:
    raise ValueError("P5-B0 support contract mismatch")

EEG_CONTRACT = dict(CONFIG["eeg_contract"])
EEG_FS_HZ = int(EEG_CONTRACT["fs_hz"])
EEG_WINDOW_SAMPLES = int(EEG_CONTRACT["window_samples"])
EEG_TRIGGER_STEP = int(EEG_CONTRACT["trigger_step_samples"])
EEG_CHANNELS = int(EEG_CONTRACT["channels"])
FAMILIES = tuple(CONFIG["families"])
PRIMARY_FAMILIES = tuple(CONFIG["primary_families"])
FAMILY_DIMS = {str(k): int(v) for k, v in CONFIG["family_dimensions"].items()}
BUDGETS = tuple(int(x) for x in CONFIG["budgets"])
PRIMARY_BUDGET = int(CONFIG["primary_budget"])
SUPPORTING_BUDGET = int(CONFIG["supporting_budget"])
N_PARTICIPANTS = tuple(int(x) for x in CONFIG["n_participants"])
FRAMES_BY_BUDGET_N = {
    int(b): {int(n): int(v) for n, v in row.items()}
    for b, row in CONFIG["frames_per_participant"].items()
}
UNIVERSES = int(CONFIG["universes"])
DISCOVERY_PARTICIPANTS = int(CONFIG["discovery_participants"])
DISCOVERY_SCANS = int(CONFIG["discovery_scans"])
DRAWS = int(CONFIG["draws"])
PLACEMENT = str(CONFIG["placement"])
ALLOCATION_POLICY = str(CONFIG["allocation_policy"])
BIBD = dict(CONFIG["bibd"])
ARM_A = "A_selected_alpha"
ARM_CF = "C_fixed_complexity"
ARMS = tuple(CONFIG["arms"])
ALPHAS_NORMALIZED = tuple(float(x) for x in CONFIG["alpha_grid_normalized"])
FIXED_COMPLEXITY_FRACTION = float(CONFIG["fixed_complexity_fraction"])
EXPECTED_CANONICAL_ALLOCATIONS = int(CONFIG["expected_canonical_allocations"])
EXPECTED_DATASET_FAMILY = int(CONFIG["expected_dataset_family_combinations"])
EXPECTED_OUTER_FITS = int(CONFIG["expected_outer_fit_configurations"])
EXPECTED_ARM_A_CONFIGS = int(CONFIG["expected_arm_a_configurations"])
EXPECTED_ARM_CF_CONFIGS = int(CONFIG["expected_arm_c_fixed_configurations"])
EXPECTED_INNER_PARTITIONS = int(CONFIG["expected_arm_a_inner_partitions"])
TOLERANCES = dict(CONFIG["tolerances_predeclared"])
RESOURCE_LIMITS = dict(CONFIG["resource_limits"])
CPU_CORE_HOURS_MAX = float(RESOURCE_LIMITS["cpu_core_hours_max"])
PEAK_STORAGE_BYTES_MAX = int(RESOURCE_LIMITS["peak_private_storage_bytes_max"])
PRIVATE_ROOT = ROOT / str(CONFIG["private_root"])
READINESS_DIR = PRIVATE_ROOT / "readiness"
TRAINING_CODE_FILES = (
    "p5b0_config.py",
    "p5b0_guard.py",
    "p5b0_common.py",
    "p5b0_sampling.py",
    "p5b0_fitting.py",
    "p5b0_stage_a_training.py",
    "p5b0_verify.py",
    "p5b0_statistics.py",
    "p5b0_stage_b_independent_verify.py",
    "p5b0_stage_c_test_qualification.py",
    "p5b0_stage_d_prediction.py",
    "p5b0_stage_e_scoring.py",
    "test_p5b0.py",
)
FUTURE_STAGE_CODE_FILES = (
    "p5b0_guard.py",
    "p5b0_stage_c_test_qualification.py",
    "p5b0_stage_d_prediction.py",
    "p5b0_stage_e_scoring.py",
    "p5b0_statistics.py",
)
