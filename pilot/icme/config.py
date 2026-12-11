"""Frozen ICME pilot settings."""
from pathlib import Path

RUN = Path(".work/runs/icme-pilot-v1")
MODES = ("release", "common")
FACTORIAL = ("center", "filter")
RANDOM_SEEDS = (17, 29, 43)
OBJECTIVES = ("roi_r", "r2_eval")
SHIFTS = (-120, -60, 60, 120)
LAGS = (-30, 30)
HISTORICAL = {
    "release.temporal": .189520201711,
    "common.temporal": .267336246393,
    "common.regions_time": .268193655641,
    "release.band": .257665208685,
    "common.band": .257707824266,
}
REPLAY_TOLERANCE = .0002
