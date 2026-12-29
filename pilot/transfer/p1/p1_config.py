"""Frozen P1 paired-supervision allocation constants.

No values in this module may be changed after the P1 readiness receipt is
generated.  Any change requires a fresh protocol version and receipts.
"""
from __future__ import annotations

import numpy as np

SCHEMA = "p1-paired-allocation-v1"
SEED = 20261217
FOLD_SEED = 42
DRAWS = 3
SUPPORT = np.arange(33, 534, dtype=np.int64)  # frames 33..533 inclusive
SUPPORT_FRAMES = 501
TR_SECONDS = 2.1
ALPHAS_NORMALIZED = tuple(float(x) for x in np.logspace(-7, 3, 11))

FAMILIES = (
    "band_power",
    "pretrained_cbramod",
    "random_cbramod",
    "pretrained_labram",
)
FAMILY_DIMS = {
    "band_power": 520,
    "pretrained_cbramod": 800,
    "random_cbramod": 800,
    "pretrained_labram": 800,
}
BUDGETS = (720, 1440)
N_PARTICIPANTS = (3, 6, 9)
# Total fitted target frames = N * frames_per_participant = budget.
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
