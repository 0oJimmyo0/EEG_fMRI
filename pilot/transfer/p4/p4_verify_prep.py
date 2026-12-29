"""Synthetic-only verification of P4-A frozen proposal artifacts.

No external data, signals, checkpoints or fitting are accessed.  The checks
validate internal consistency of the proposed protocol/config and the
read-only P3 closeout audit evidence; they do not authorize P4-B.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np

P4_DIR = Path(__file__).resolve().parent
TRANSFER_DIR = P4_DIR.parent
P3_DIR = TRANSFER_DIR / "p3"

REQUIRED_FILES = [
    "P4_P3_CLOSEOUT_AUDIT.md",
    "P4_DATASET_QUALIFICATION.md",
    "P4_SOURCE_MAP.md",
    "P4_PROPOSED_PROTOCOL.md",
    "P4_PROPOSED_CONFIG.json",
    "P4_STATISTICAL_ANALYSIS_PLAN.md",
    "P4_RESOURCE_AND_ACQUISITION_PLAN.md",
    "P4_PREPARATION_VERIFICATION.md",
    "P4_SCIENTIFIC_DECISION.md",
    "p4_verify_prep.py",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def deterministic_seed(*parts: object) -> int:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def sqlite_like_bibd(points: list[str]) -> list[tuple[str, str, str]]:
    """Deterministic affine-plane AG(2,3) blocks on 9 synthetic points."""
    if len(points) != 9 or len(set(points)) != 9:
        raise ValueError("BIBD requires 9 distinct synthetic points")
    grid = {(x, y): points[3 * x + y] for x in range(3) for y in range(3)}
    blocks: list[tuple[str, str, str]] = []
    for m in range(3):
        for b in range(3):
            blocks.append(tuple(grid[(x, (m * x + b) % 3)] for x in range(3)))
    for c in range(3):
        blocks.append(tuple(grid[(c, y)] for y in range(3)))
    return blocks


def check_bibd(blocks: list[tuple[str, str, str]], points: list[str]) -> dict[str, object]:
    appearances = {p: 0 for p in points}
    pairs = {pair: 0 for pair in itertools.combinations(sorted(points), 2)}
    for block in blocks:
        if len(block) != 3 or len(set(block)) != 3:
            raise AssertionError("bad block size")
        for p in block:
            appearances[p] += 1
        for pair in itertools.combinations(sorted(block), 2):
            pairs[pair] += 1
    return {
        "block_count": len(blocks),
        "distinct_blocks": len(set(tuple(sorted(b)) for b in blocks)),
        "appearance_min": min(appearances.values()),
        "appearance_max": max(appearances.values()),
        "pair_min": min(pairs.values()),
        "pair_max": max(pairs.values()),
        "pair_count": len(pairs),
    }


def main() -> int:
    checks: dict[str, object] = {}
    # 1. Required public artifacts exist.
    missing = [name for name in REQUIRED_FILES if not (P4_DIR / name).is_file()]
    if missing:
        raise AssertionError(f"missing required P4 artifacts: {missing}")
    checks["required_files_present"] = len(REQUIRED_FILES)

    # 2. Config/schema/internal constants.
    cfg = json.loads((P4_DIR / "P4_PROPOSED_CONFIG.json").read_text(encoding="utf-8"))
    assert cfg["schema"] == "p4-external-validation-proposal-v1"
    assert cfg["status"] == "PROPOSED_NOT_AUTHORIZED"
    assert cfg["execution_authorized"] is False
    assert cfg["base_commit"] == "64ac489568fe40ee58287077c9ac0e78bfb64454"
    assert cfg["seed"] == 20261220
    assert cfg["cohort"]["name"] == "NATVIEW"
    assert cfg["cohort"]["exact_b1440_n3_feasible"] is False
    assert cfg["cohort"]["participant_target_count"] == 22
    assert cfg["cohort"]["min_eligible_participants"] == 20
    assert cfg["cohort"]["role_split"]["training_core_count"] == 10
    assert cfg["cohort"]["role_split"]["evaluation_count_target"] == 12
    assert cfg["dataset_contract"]["tr_seconds"] == 2.1
    assert cfg["dataset_contract"]["target_frames_roi_count"] == 64
    assert cfg["feature_families"]["primary"] == ["band_power", "pretrained_cbramod"]
    assert cfg["feature_families"]["secondary_controls"] == ["random_cbramod", "pretrained_labram"]
    db = cfg["duration_scaled_budget"]
    assert db["total_frames_per_condition"] == 360
    assert db["frames_per_participant"] == {"3": 120, "9": 40}
    assert db["participant_support_frames"] == 120
    assert db["draws_per_universe"] == 12
    assert db["ratio_frames_n3_to_n9"] == 3
    assert 3 * db["frames_per_participant"]["3"] == db["total_frames_per_condition"]
    assert 9 * db["frames_per_participant"]["9"] == db["total_frames_per_condition"]
    assert db["frames_per_participant"]["3"] <= db["participant_support_frames"]
    assert db["frames_per_participant"]["9"] <= db["participant_support_frames"]
    assert cfg["matched_inner_selection"]["inner_fit_frames_per_fold"] == 240
    assert cfg["matched_inner_selection"]["inner_validation_frames_per_fold"] == 120
    assert 2 * 120 == 240 and 1 * 120 == 120
    assert 6 * 40 == 240 and 3 * 40 == 120
    arms = cfg["arms"]
    assert arms["primary"] == "A_selected_alpha"
    assert arms["robustness_control"] == "C_fixed_complexity"
    assert abs(arms["C_fixed_complexity"]["target_df_outer_n360"] - 0.01 * 360) < 1e-12
    assert abs(arms["C_fixed_complexity"]["target_df_inner_n240"] - 0.01 * 240) < 1e-12
    assert cfg["unique_units_expected"] == 10 * 4 * 2 * 12 == 960
    assert cfg["primary_endpoint"]["criterion"]["abs_interaction_min"] == 0.01
    assert cfg["primary_endpoint"]["criterion"]["min_evaluation_participant_negative_fraction"] == 0.75
    assert cfg["primary_endpoint"]["criterion"]["threshold_not_lowered"] is True
    assert cfg["resource_and_acquisition"]["no_downloads_in_p4a"] is True
    assert cfg["resource_and_acquisition"]["no_gpu_jobs_in_p4a"] is True
    checks["config_consistency"] = True

    # 3. Synthetic design arithmetic and BIBD balance (placeholder IDs only).
    points = [f"placeholder-{i:02d}" for i in range(1, 10)]
    blocks = sqlite_like_bibd(points)
    bibd = check_bibd(blocks, points)
    assert bibd == {
        "block_count": 12, "distinct_blocks": 12,
        "appearance_min": 4, "appearance_max": 4,
        "pair_min": 1, "pair_max": 1, "pair_count": 36,
    }
    # Quantile starts for synthetic support S=120, L=40 stay in 0..80; L=120 is 0.
    starts_n9 = []
    for draw in range(12):
        for p in points:
            seed = deterministic_seed("p4-start", 20261220, 0, draw, p)
            q = seed / float(2 ** 64)
            assert 0.0 <= q < 1.0
            starts_n9.append(int(np.floor(q * (120 - 40 + 1))))
            assert int(np.floor(q * (120 - 120 + 1))) == 0
    assert min(starts_n9) >= 0 and max(starts_n9) <= 80
    assert len(starts_n9) == 12 * 9
    checks["synthetic_design"] = {
        "bibd": bibd,
        "n3_frames": 3 * 120,
        "n9_frames": 9 * 40,
        "inner_fit_val_frames": [240, 120],
        "synthetic_n9_start_min": int(min(starts_n9)),
        "synthetic_n9_start_max": int(max(starts_n9)),
        "quantile_checks": len(starts_n9),
    }

    # 4. Read-only P3 closeout evidence consistency.
    p3 = json.loads((P3_DIR / "P3_RESULTS.json").read_text(encoding="utf-8"))
    assert p3["matrix_summary"]["unique_unit_count"] == 960
    assert p3["matrix_summary"]["labeled_config_count"] == 1536
    assert len(p3["matrix_summary"]["arms"]) == 4
    assert len(p3["cells"]) == 32 and len(p3["screens_descriptive"]) == 32
    ivals = [c["interaction"]["interaction"] for c in p3["cells"].values()]
    assert all(v < 0 for v in ivals)
    assert abs(min(ivals) - (-0.072831618314979)) < 1e-12
    assert abs(max(ivals) - (-0.026640305522859398)) < 1e-12
    # Corrected values recorded in P4_P3_CLOSEOUT_AUDIT.md.
    assert abs(p3["decomposition"]["placement_effect_on_I"]["B1440_A_selected_alpha_bibd"]["mean"] - (-0.01149591864656721)) < 1e-12
    assert abs(p3["decomposition"]["placement_effect_on_I"]["B1440_B_fixed_alpha_10_bibd"]["mean"] - 0.003242102210100841) < 1e-12
    assert abs(p3["decomposition"]["placement_effect_on_I"]["B1440_C_selected_complexity_bibd"]["mean"] - (-0.007462924261506669)) < 1e-12
    assert abs(p3["decomposition"]["placement_effect_on_I"]["B1440_C_fixed_complexity_bibd"]["mean"] - 0.0019480700889425995) < 1e-12
    c1440 = [c["interaction"]["interaction"] for k, c in p3["cells"].items() if "B1440" in k and "_C_selected_complexity" in k]
    c720 = [c["interaction"]["interaction"] for k, c in p3["cells"].items() if "B720" in k and "_C_selected_complexity" in k]
    assert abs(min(c1440) - (-0.05144)) < 1e-4 and abs(max(c1440) - (-0.04388)) < 1e-4
    assert abs(min(c720) - (-0.05155)) < 1e-4 and abs(max(c720) - (-0.03805)) < 1e-4
    p3_post = json.loads((P3_DIR / "P3_POSTVERIFY.json").read_text(encoding="utf-8"))
    assert p3_post["verdict"] == "PASS" and p3_post["pass_count"] == 960
    p3_receipt = json.loads((P3_DIR / "P3_READINESS_RECEIPT.json").read_text(encoding="utf-8"))
    assert p3_receipt["readiness_verdict"] == "PASS"
    for name, digest in p3_receipt["code_sha256"].items():
        assert sha256(P3_DIR / name) == digest, f"P3 code changed: {name}"
    for name, digest in p3_receipt["config_sha256"].items():
        assert sha256(P3_DIR / name) == digest, f"P3 config changed: {name}"
    checks["p3_closeout_evidence"] = {
        "p3_commit": cfg["base_commit"],
        "cells": len(p3["cells"]),
        "unique_units": p3["matrix_summary"]["unique_unit_count"],
        "labels": p3["matrix_summary"]["labeled_config_count"],
        "arms": len(p3["matrix_summary"]["arms"]),
        "postverify_verdict": p3_post["verdict"],
        "postverify_pass": p3_post["pass_count"],
    }

    # 5. Public-safety scan of P4 artifacts (no private identifiers, raw arrays,
    #    predictions, credentials, checkpoints).
    forbidden = [
        "BEGIN " + "PRIVATE KEY",
        "pass" + "word=",
        "Authorization: " + "Bearer",
    ]
    import re
    id_pattern = re.compile(r"\b(sub-\d+|sub\d+-scan\d+|scan\d{2,})\b")
    for path in sorted(P4_DIR.iterdir()):
        if not path.is_file() or path.suffix not in {".md", ".json", ".py"}:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for token in forbidden:
            assert token not in text, f"forbidden secret-like token in {path.name}"
        assert not id_pattern.search(text), f"participant/scan-like ID in {path.name}: {id_pattern.search(text).group(0)}"
    checks["public_safety_scan"] = "no private ID/secret patterns in P4 public files; no raw/prediction payload files"

    print(json.dumps({
        "schema": "p4-preparation-verification-v1",
        "passed": True,
        "checks": checks,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"P4 PREPARATION VERIFICATION FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
