#!/usr/bin/env python3
"""Freeze PB-NEURO-3A protocol and code SHA-256 hashes before training/scoring."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[2]
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import pbneuro3a_common as C  # noqa: E402

CODE_FILES = (
    "acmmm/paper_b/pbneuro3a/pbneuro3a_common.py",
    "acmmm/paper_b/pbneuro3a/pbneuro3a_2c_clarify.py",
    "acmmm/paper_b/pbneuro3a/pbneuro3a_run.py",
    "acmmm/paper_b/pbneuro3a/pbneuro3a_merge.py",
    "acmmm/paper_b/pbneuro3a/pbneuro3a_verify.py",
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
        "schema": "pbneuro3a-protocol-frozen-v1",
        "status": "FROZEN_BEFORE_TRAINING_SELECTION_SCORING",
        "frozen_utc": C.utcnow(),
        "cohort": "full nonsealed HMC 90/20/20 (117,227 epochs); 21 sealed untouched",
        "checkpoint_seeds": list(C.CHECKPOINT_SEEDS),
        "probe_seeds": list(C.PROBE_SEEDS),
        "reuse_from_2c": "final cal C/H/mod/B(WAVG)/A(MG add_dis_conf) on val/dev; fold-disjoint outer OOF cal C/H/mod; B_f and A_f refit strictly inside outer training folds (60 subjects; zero outer-held-out labels)",
        "head_level_crossfit_only_disclosure": (
            "Frozen upstream CMJ-0B encoders saw source_train participants during historical training; "
            "validation informed historical checkpoint selection. Cross-fitting is head-level only."
        ),
        "feature_dims": {"fused": C.SEL_FUSED_DIM, "multimodal_dis_conf": C.SEL_MM_DIM, "total_padded": C.SEL_TOTAL_DIM},
        "selector_param_count": C.SEL_PARAM_COUNT,
        "sel_train_cfg": C.SEL_TRAIN_CFG,
        "primary_lambda": C.PRIMARY_LAMBDA,
        "sensitivity_lambdas": list(C.SENSITIVITY_LAMBDAS),
        "score_thresholds": list(C.SCORE_THRESHOLDS),
        "conf_thresholds": list(C.CONF_THRESHOLDS),
        "arms": list(C.ARMS),
        "primary_contrast": list(C.PRIMARY_CONTRAST),
        "key_contrasts_holm4": [list(x) for x in C.KEY_CONTRASTS],
        "code_hashes": code_hashes,
    }
    pp = _HERE / "PB_NEURO3A_PROTOCOL_FROZEN.json"
    pp.write_text(json.dumps(proto, indent=2))
    ver = {
        "schema": "pbneuro3a-protocol-freeze-verification-v1",
        "verified_utc": C.utcnow(),
        "protocol_sha256": sha(pp),
        "code_hashes_verified": len(code_hashes),
        "all_matched": all(sha(_REPO / rel) == h for rel, h in code_hashes.items()),
    }
    (_HERE / "PB_NEURO3A_PROTOCOL_FREEZE_VERIFICATION.json").write_text(json.dumps(ver, indent=2))
    print(json.dumps(ver, indent=2))


if __name__ == "__main__":
    main()
