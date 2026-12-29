"""P4-B common paths, frozen config and P3/T1 verified helpers.

This module is shared by the P4-B0 bridge and must not be edited after the
bridge readiness receipt is frozen without a new versioned receipt.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

P4_DIR = Path(__file__).resolve().parent
TRANSFER_DIR = P4_DIR.parent
P3_DIR = TRANSFER_DIR / "p3"
for _path in (P3_DIR,):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from p3_common import (  # noqa: E402
    DATASET_REVISION,
    P0_ROLE_MANIFEST_SHA256,
    ROOT,
    WORKTREE,
    json_read,
    write_json,
    sha256_file,
    manifest_records_sha256,
    t1_modules,
    load_training_scans,
    ordered_folds,
    scans_by_id,
)
from p3_config import (  # noqa: E402
    ALPHAS_NORMALIZED,
    FAMILY_DIMS,
    SUPPORT,
    SUPPORT_FRAMES,
    TR_SECONDS,
)

P4_PRIVATE = ROOT / ".work/runs/p4-external-validation"
BRIDGE_PRIVATE = P4_PRIVATE / "bridge"
CONFIG_PATH = P4_DIR / "P4B_CONFIG.json"
BRIDGE_READINESS_SCHEMA = "p4b-bridge-readiness-receipt-v1"
BRIDGE_POSTVERIFY_SCHEMA = "p4b-bridge-postverify-v1"
BRIDGE_EXECUTION_SCHEMA = "p4b-bridge-execution-receipt-v1"
BRIDGE_RESULTS_SCHEMA = "p4b-bridge-results-v1"
BRIDGE_SEED = 20261219  # exact P3 design seed reused for BIBD/quantile/inner partitions
BRIDGE_BUDGET = 360
BRIDGE_N_PARTICIPANTS = (3, 9)
BRIDGE_FRAMES_BY_N = {3: 120, 9: 40}
BRIDGE_FAMILIES = ("band_power", "pretrained_cbramod")
BRIDGE_ARMS = ("A_selected_alpha", "C_fixed_complexity")
BRIDGE_DRAWS = 12
BRIDGE_FIXED_RHO = 0.01
BRIDGE_SUPPORT_OFFSET = (SUPPORT_FRAMES - 120) // 2  # 190
BRIDGE_SUPPORT = SUPPORT[BRIDGE_SUPPORT_OFFSET:BRIDGE_SUPPORT_OFFSET + 120]
BRIDGE_SUPPORT_FRAMES = 120
BRIDGE_EXPECTED_LABELS = 4 * 2 * 12 * 2
BRIDGE_PREDICTION_ABS_TOL = 1e-5
BRIDGE_PREDICTION_REL_TOL = 1e-5
BRIDGE_METRIC_TOL = 1e-6
BRIDGE_CURVE_TOL = 1e-6
BRIDGE_DF_TARGET_REL_TOL = 1e-6
BRIDGE_ALPHA_REL_TOL = 1e-8


def config() -> dict[str, Any]:
    return json_read(CONFIG_PATH)


def dependency_versions() -> dict[str, str]:
    import numpy
    import scipy
    import sklearn
    import mne

    versions = {
        "python": sys.version.split()[0],
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "mne": mne.__version__,
    }
    try:
        import torch

        versions["torch"] = torch.__version__
        versions["cuda_available"] = str(bool(torch.cuda.is_available()))
    except Exception:
        versions["torch"] = "unavailable"
    try:
        import importlib.metadata as metadata

        versions["nilearn"] = metadata.version("nilearn")
    except Exception:
        versions["nilearn"] = "absent"
    versions["interpreter_lexical_path"] = str(
        ROOT / ".work/env/neurobolt-replication/bin/python"
    )
    return versions


def canonical_json_sha256(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
