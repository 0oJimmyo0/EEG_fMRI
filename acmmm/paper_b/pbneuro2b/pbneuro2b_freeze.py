#!/usr/bin/env python3
"""Freeze PB-NEURO-2B protocol and code SHA-256 hashes before execution."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[2]
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import pbneuro2b_common as C  # noqa: E402

CODE_FILES = (
    "acmmm/paper_b/pbneuro2b/pbneuro2b_common.py",
    "acmmm/paper_b/pbneuro2b/pbneuro2b_recoverable.py",
    "acmmm/paper_b/pbneuro2b/pbneuro2b_crossfit.py",
    "acmmm/paper_b/pbneuro2b/pbneuro2b_train_eval.py",
    "acmmm/paper_b/pbneuro2b/pbneuro2b_verify.py",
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
        "schema": "pbneuro2b-protocol-frozen-v1",
        "status": "FROZEN_BEFORE_TRAINING_SELECTION_SCORING",
        "frozen_utc": C.utcnow(),
        "cohort": "full nonsealed HMC 90/20/20 (117,227 epochs); 21 sealed untouched",
        "checkpoint_seeds": list(C.CHECKPOINT_SEEDS),
        "probe_seeds": list(C.PROBE_SEEDS),
        "num_folds": C.NUM_FOLDS,
        "fold_split_seed": C.FOLD_SPLIT_SEED,
        "expert_families": list(C.EXPERT_FAMILIES),
        "current_expert": C.CURRENT_EXPERT,
        "modality_heads": list(C.MODALITY_HEADS),
        "expert_neural_cfg": C.EXPERT_NEURAL_CFG,
        "expert_linear_cfg": C.EXPERT_LINEAR_CFG,
        "head_level_crossfit_only_disclosure": (
            "Frozen upstream CMJ-0B encoders saw the 90 source_train participants during historical training; "
            "validation informed historical checkpoint selection. Cross-fitting is head-level only."
        ),
        "feature_dims": {"fused": C.FUSED_DIM, "multimodal_extra": C.MM_EXTRA_DIM, "total_padded": C.TOTAL_FEAT_DIM},
        "gate_param_count": C.GATE_PARAM_COUNT,
        "correction_arms": list(C.CORRECTION_ARMS),
        "corr_train_cfg": C.CORR_TRAIN_CFG,
        "loss_grid": {k: [list(x) for x in v] for k, v in C.LOSS_GRID.items()},
        "primary_contrast": list(C.PRIMARY_CONTRAST),
        "mechanism_contrasts": [list(x) for x in C.MECHANISM_CONTRASTS],
        "oneb_operating_targets": list(C.ONEB_OPERATING_TARGETS),
        "hysteresis_grid": list(C.HYSTERESIS_GRID),
        "operating_target_tol": C.OPERATING_TARGET_TOL,
        "bootstrap_seed": C.BOOTSTRAP_SEED,
        "bootstrap_reps": C.BOOTSTRAP_REPS,
        "code_hashes": code_hashes,
    }
    proto_path = _HERE / "PB_NEURO2B_PROTOCOL_FROZEN.json"
    proto_path.write_text(json.dumps(proto, indent=2))
    ver = {
        "schema": "pbneuro2b-protocol-freeze-verification-v1",
        "verified_utc": C.utcnow(),
        "protocol_sha256": sha(proto_path),
        "code_hashes_verified": len(code_hashes),
        "all_matched": all(sha(_REPO / rel) == h for rel, h in code_hashes.items()),
    }
    (_HERE / "PB_NEURO2B_PROTOCOL_FREEZE_VERIFICATION.json").write_text(json.dumps(ver, indent=2))
    print(json.dumps(ver, indent=2))


if __name__ == "__main__":
    main()
