"""Frozen P2 constants for the selection/sampling robustness audit.

P2 does not change P1 methodology.  It reuses the frozen P1 support, folds,
budgets, participant counts, alpha grid, metrics and model families, and adds
only the prespecified P2-B selection protocol and P2-C balanced sampler.
"""
from __future__ import annotations

import numpy as np

SCHEMA = "p2-allocation-robustness-v1"
P2_AUDIT_SCHEMA = "p2-audit-v1"
P2_RESULTS_SCHEMA = "p2-results-v1"
P2_READINESS_SCHEMA = "p2-readiness-receipt-v1"

# New sampling seed for P2-C.  P1 seeds are reused unchanged where P1
# allocations are reused (P2-A/P2-B and fixed-alpha sensitivity).
SEED = 20261218
P1_SEED = 20261217
FOLD_SEED = 42

SUPPORT = np.arange(33, 534, dtype=np.int64)  # frames 33..533 inclusive
SUPPORT_FRAMES = 501
TR_SECONDS = 2.1
ALPHAS_NORMALIZED = tuple(float(x) for x in np.logspace(-7, 3, 11))
FIXED_ALPHAS = (1.0, 10.0, 100.0)

FAMILIES = (
    "band_power",
    "pretrained_cbramod",
    "random_cbramod",
    "pretrained_labram",
)
PRIMARY_FAMILIES = ("band_power", "pretrained_cbramod")
SECONDARY_FAMILIES = ("random_cbramod", "pretrained_labram")
FAMILY_DIMS = {
    "band_power": 520,
    "pretrained_cbramod": 800,
    "random_cbramod": 800,
    "pretrained_labram": 800,
}
BUDGETS = (720, 1440)
N_PARTICIPANTS = (3, 6, 9)
FRAMES_BY_BUDGET_N = {
    720: {3: 240, 6: 120, 9: 80},
    1440: {3: 480, 6: 240, 9: 160},
}
MAX_WINDOW_FRAMES = 480
ANCHOR_MAX_START = SUPPORT_FRAMES - MAX_WINDOW_FRAMES  # 21 inclusive

PRIMARY_BUDGET = 1440
SUPPORTING_BUDGET = 720
PRIMARY_FAMILY = "band_power"
PRIMARY_COMPARATOR = "pretrained_cbramod"
PRACTICAL_SCREEN_ABS_INTERACTION = 0.01
PRACTICAL_SCREEN_MIN_PARTICIPANTS = 9
PARTICIPANT_COUNT = 12
SCAN_COUNT = 15
OUTER_FOLD_COUNT = 4

P1_DRAWS = 3
P2C_DRAWS = 9
P2C_N3_APPEARANCES = 3
P2C_N6_APPEARANCES = 6
P2B_INNER_FOLDS = 3

# Official NeuroBOLT preprocessing contract (get_datasets.py): 200-Hz EEG,
# tmin=-16 s, tmax=0, crop=3200 samples.  The 567 aligned triggers advance by
# 420 samples (2.1 s TR), so L contiguous target frames cover
# 16 + (L-1)*2.1 seconds of EEG waveform.
EEG_FS_HZ = 200
EEG_WINDOW_SAMPLES = 3200
EEG_WINDOW_SECONDS = 16.0
TRIGGER_STEP_SAMPLES = 420

# Frozen before the P2-A comparison.  Archives are float32; the independent
# float64 SVD refit must agree to well below the archive storage precision.
AUDIT_PREDICTION_ABS_TOL = 1e-5
AUDIT_PREDICTION_REL_TOL = 1e-5
AUDIT_METRIC_TOL = 1e-6
AUDIT_INTERACTION_TOL = 1e-6

P2B_CONFIG_COUNT = OUTER_FOLD_COUNT * P1_DRAWS * len(BUDGETS) * len(N_PARTICIPANTS) * len(FAMILIES)
P2B_FIXED_ALPHA_CONFIG_COUNT = (
    OUTER_FOLD_COUNT * P1_DRAWS * len(BUDGETS) * 2 * len(PRIMARY_FAMILIES) * len(FIXED_ALPHAS)
)
P2C_CONFIG_COUNT = OUTER_FOLD_COUNT * P2C_DRAWS * len(BUDGETS) * len(N_PARTICIPANTS) * len(FAMILIES)
