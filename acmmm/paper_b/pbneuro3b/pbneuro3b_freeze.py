#!/usr/bin/env python3
"""Freeze PB-NEURO-3B protocol and code SHA-256 hashes before training/scoring."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[2]
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import pbneuro3b_common as C  # noqa: E402

CODE_FILES = (
    "acmmm/paper_b/pbneuro3b/pbneuro3b_common.py",
    "acmmm/paper_b/pbneuro3b/pbneuro3b_predictors.py",
    "acmmm/paper_b/pbneuro3b/pbneuro3b_probes.py",
    "acmmm/paper_b/pbneuro3b/pbneuro3b_merge.py",
    "acmmm/paper_b/pbneuro3b/pbneuro3b_verify.py",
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
        "schema": "pbneuro3b-protocol-frozen-v1",
        "status": "FROZEN_BEFORE_TRAINING_SELECTION_SCORING",
        "frozen_utc": C.utcnow(),
        "cohort": "full nonsealed HMC 90/20/20 (117,227 epochs); 21 sealed untouched",
        "checkpoint_seeds": list(C.CHECKPOINT_SEEDS),
        "probe_seeds": list(C.PROBE_SEEDS),
        "head_level_crossfit_only_disclosure": (
            "Frozen upstream CMJ-0B encoders saw source_train participants during historical training; "
            "validation informed historical checkpoint selection. Cross-fitting is head-level only."
        ),
        "stage1_prediction": {
            "K_list": list(C.K_LIST),
            "primary_K": C.PRIMARY_K,
            "predictors": list(C.PREDICTOR_NAMES),
            "ridge_alphas": list(C.RIDGE_ALPHAS),
            "p3_param_count": C.P3_PARAM_COUNT,
            "p4_param_count": C.P4_PARAM_COUNT,
            "train_cfg": C.PRED_TRAIN_CFG,
            "selection_rule": "validation-only mean MSE across 4 modalities at primary K=8 (never dev outcomes)",
        },
        "stage3_geometry": {
            "num_anchors": C.NUM_ANCHORS,
            "anchor_draw_seeds": list(C.ANCHOR_DRAW_SEEDS),
            "primary_anchor_seed": C.PRIMARY_ANCHOR_SEED,
            "shuffle_anchor_seed": C.SHUFFLE_ANCHOR_SEED,
            "mod_pairs": list(C.MOD_PAIR_NAMES),
        },
        "stage4_probes": {
            "arms": list(C.PROBE_ARMS),
            "padded_dim": C.PROBE_TOTAL_DIM,
            "stage_param_count": C.PROBE_STAGE_PARAMS,
            "bin_param_count": C.PROBE_BIN_PARAMS,
            "train_cfg": C.PROBE_TRAIN_CFG,
            "primary_contrast": list(C.PRIMARY_CONTRAST),
            "key_contrasts_holm3": [list(x) for x in C.KEY_CONTRASTS],
            "binary_tasks": ["transition", "recoverable_error", "override_ch", "override_ab"],
        },
        "code_hashes": code_hashes,
    }
    pp = _HERE / "PB_NEURO3B_PROTOCOL_FROZEN.json"
    pp.write_text(json.dumps(proto, indent=2))
    ver = {
        "schema": "pbneuro3b-protocol-freeze-verification-v1",
        "verified_utc": C.utcnow(),
        "protocol_sha256": sha(pp),
        "code_hashes_verified": len(code_hashes),
        "all_matched": all(sha(_REPO / rel) == h for rel, h in code_hashes.items()),
    }
    (_HERE / "PB_NEURO3B_PROTOCOL_FREEZE_VERIFICATION.json").write_text(json.dumps(ver, indent=2))
    print(json.dumps(ver, indent=2))


if __name__ == "__main__":
    main()
