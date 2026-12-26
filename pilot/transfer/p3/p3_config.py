"""Frozen P3 constants for the allocation/placement/readout-complexity audit.

P3 explains the P2 representation-dependent paired-supervision allocation
effect.  It does not change P1/P2 methodology or results; it uses the same
verified training-role caches, participant-grouped outer folds, support,
families, metrics, and 11-point normalized-alpha grid, adding only the
prespecified 2x2 sampling policies and the readout-complexity arms below.
"""
from __future__ import annotations

import numpy as np

SCHEMA = "p3-allocation-mechanism-v1"
P3_AUDIT_SCHEMA = "p3-audit-v1"
P3_RESULTS_SCHEMA = "p3-results-v1"
P3_READINESS_SCHEMA = "p3-readiness-receipt-v1"
P3_POSTVERIFY_SCHEMA = "p3-postverify-v1"

# New frozen P3 seed.  P1/P2 seeds are not reused for P3 sampling.
SEED = 20261219
P1_SEED = 20261217
P2_SEED = 20261218
FOLD_SEED = 42

SUPPORT = np.arange(33, 534, dtype=np.int64)  # frames 33..533 inclusive
SUPPORT_FRAMES = 501
TR_SECONDS = 2.1

# Readout arm A: existing normalized-alpha grid with matched 3-fold selection.
ALPHAS_NORMALIZED = tuple(float(x) for x in np.logspace(-7, 3, 11))
# Readout arm B: fixed normalized alpha (prespecified; no selection).
FIXED_ALPHA_NORMALIZED = 10.0
# Readout arm C: training-only effective-degrees-of-freedom targets expressed
# as fractions rho of n_fit (identical absolute targets across families for a
# shared fitting partition).  Small grid frozen before any P3 scoring.
COMPLEXITY_FRACTIONS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05)
FIXED_COMPLEXITY_FRACTION = 0.01

ARM_A = "A_selected_alpha"
ARM_B = "B_fixed_alpha_10"
ARM_C = "C_selected_complexity"
ARM_CF = "C_fixed_complexity"
ARMS = (ARM_A, ARM_B, ARM_C, ARM_CF)

FAMILIES = ("band_power", "pretrained_cbramod")
PRIMARY_FAMILIES = ("band_power", "pretrained_cbramod")
FAMILY_DIMS = {
    "band_power": 520,
    "pretrained_cbramod": 800,
}
BUDGETS = (720, 1440)
PRIMARY_BUDGET = 1440
SUPPORTING_BUDGET = 720
N_PARTICIPANTS = (3, 9)
FRAMES_BY_BUDGET_N = {
    720: {3: 240, 9: 80},
    1440: {3: 480, 9: 160},
}
MAX_WINDOW_FRAMES = 480
ANCHOR_MAX_START = SUPPORT_FRAMES - MAX_WINDOW_FRAMES  # 21 inclusive; 22 anchors
ANCHOR_WINDOW_POSITIONS = ANCHOR_MAX_START + 1

# 2x2 sampling policies.
PLACEMENTS = ("anchor", "fullsup")
ALLOCATIONS = ("random", "bibd")
P3_DRAWS = 12

# BIBD parameters for the affine plane AG(2,3) on nine participants:
# 12 blocks of size 3; each participant appears in 4 blocks; every unordered
# pair of participants co-occurs in exactly 1 block.
BIBD_BLOCKS = 12
BIBD_BLOCK_SIZE = 3
BIBD_APPEARANCES = 4
BIBD_PAIR_COOCCURRENCES = 1

PRACTICAL_SCREEN_ABS_INTERACTION = 0.01
PRACTICAL_SCREEN_MIN_PARTICIPANTS = 9
PARTICIPANT_COUNT = 12
SCAN_COUNT = 15
OUTER_FOLD_COUNT = 4
OUTER_FIT_PARTICIPANTS = 9
OUTER_HELD_PARTICIPANTS = 3

# Official NeuroBOLT preprocessing contract, identical to P1/P2.
EEG_FS_HZ = 200
EEG_WINDOW_SAMPLES = 3200
EEG_WINDOW_SECONDS = 16.0
TRIGGER_STEP_SAMPLES = 420

# Frozen before the P3 matrix.  Archives are float32; independent float64 SVD
# refits must agree below archive storage precision.
AUDIT_PREDICTION_ABS_TOL = 1e-5
AUDIT_PREDICTION_REL_TOL = 1e-5
AUDIT_METRIC_TOL = 1e-6
AUDIT_CURVE_TOL = 1e-6
AUDIT_DF_TARGET_REL_TOL = 1e-6
AUDIT_DF_ACHIEVED_REL_TOL = 1e-6
AUDIT_ALPHA_REL_TOL = 1e-9

# Label space: 4 folds * 2 budgets * 2 N * 2 placements * 2 allocations *
# 12 draws * 2 families.  Unique fit units are deduplicated by canonical
# allocated data configuration; exact count is frozen in P3_CONFIG.json.
LABELED_CONFIG_COUNT = (
    OUTER_FOLD_COUNT * len(BUDGETS) * len(N_PARTICIPANTS) * len(PLACEMENTS)
    * len(ALLOCATIONS) * P3_DRAWS * len(FAMILIES)
)
