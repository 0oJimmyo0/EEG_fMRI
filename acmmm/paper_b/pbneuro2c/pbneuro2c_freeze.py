#!/usr/bin/env python3
"""Freeze PB-NEURO-2C protocol and code SHA-256 hashes before training/scoring."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[2]
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import pbneuro2c_common as C  # noqa: E402

CODE_FILES = (
    "acmmm/paper_b/pbneuro2c/pbneuro2c_common.py",
    "acmmm/paper_b/pbneuro2c/pbneuro2c_experts.py",
    "acmmm/paper_b/pbneuro2c/pbneuro2c_run.py",
    "acmmm/paper_b/pbneuro2c/pbneuro2c_merge.py",
    "acmmm/paper_b/pbneuro2c/pbneuro2c_verify.py",
)


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main():
    code_hashes = {rel: sha(_REPO / rel) for rel in CODE_FILES}
    proto = {
        "schema": "pbneuro2c-protocol-frozen-v1",
        "status": "FROZEN_BEFORE_TRAINING_SELECTION_SCORING",
        "frozen_utc": C.utcnow(),
        "cohort": "full nonsealed HMC 90/20/20 (117,227 epochs); 21 sealed untouched",
        "checkpoint_seeds": list(C.CHECKPOINT_SEEDS),
        "probe_seeds": list(C.PROBE_SEEDS),
        "outer_folds": 3,
        "outer_fold_seed": C.OUTER_FOLD_SEED,
        "inner_split_seed_base": C.INNER_SPLIT_SEED_BASE,
        "inner_val_count": C.INNER_VAL_COUNT,
        "expert_neural_cfg": C.EXPERT_NEURAL_CFG,
        "expert_linear_cfg": C.EXPERT_LINEAR_CFG,
        "head_level_crossfit_only_disclosure": (
            "Frozen upstream CMJ-0B encoders saw source_train participants during historical training; "
            "validation informed historical checkpoint selection. Cross-fitting is head-level only."
        ),
        "calibration": "positive scalar temperature scaling (NLL golden-section over log_T in [-3,3]); OOF fold-disjoint (other 2 outer folds); final validation only",
        "main_arms": list(C.MAIN_ARMS),
        "wavg_alpha_grid": list(C.WAVG_ALPHA_GRID),
        "loss_grid": {k: list(v) for k, v in C.LOSS_GRID.items()},
        "feature_groups": C.FEATURE_GROUPS,
        "ablation_new_configs": list(C.ABLATION_NEW_CONFIGS),
        "primary_contrast": list(C.PRIMARY_CONTRAST),
        "key_contrasts_holm4": [list(x) for x in C.KEY_CONTRASTS],
        "margin_bins": [list(x) for x in C.MARGIN_BINS],
        "gate_bins": [list(x) for x in C.GATE_BINS],
        "selectivity_thresholds": list(C.SELECTIVITY_THRESHOLDS),
        "selectivity_target_rates": list(C.SELECTIVITY_TARGET_RATES),
        "oneb_operating_targets": list(C.ONEB_OPERATING_TARGETS),
        "code_hashes": code_hashes,
    }
    pp = _HERE / "PB_NEURO2C_PROTOCOL_FROZEN.json"
    pp.write_text(json.dumps(proto, indent=2))
    ver = {
        "schema": "pbneuro2c-protocol-freeze-verification-v1",
        "verified_utc": C.utcnow(),
        "protocol_sha256": sha(pp),
        "code_hashes_verified": len(code_hashes),
        "all_matched": all(sha(_REPO / rel) == h for rel, h in code_hashes.items()),
    }
    (_HERE / "PB_NEURO2C_PROTOCOL_FREEZE_VERIFICATION.json").write_text(json.dumps(ver, indent=2))
    print(json.dumps(ver, indent=2))


if __name__ == "__main__":
    main()
