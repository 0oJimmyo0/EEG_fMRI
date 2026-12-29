#!/usr/bin/env python
"""Independent invariant checks for D0 retrospective diagnostic outputs.

Reads only the D0 private diagnostic JSONs produced by
t1_regularization_audit.py and the tracked D0 deliverable documents.
No model fitting, no array regeneration, no development/locked-test access.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def check(cond: bool, msg: str, failures: list[str]) -> None:
    if not cond:
        failures.append(msg)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--worktree", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    failures: list[str] = []
    checks = 0

    sel = json.loads((args.outdir / "t1_selection_diagnostics.json").read_text())
    pred = json.loads((args.outdir / "t1_prediction_diagnostics.json").read_text())
    feat = json.loads((args.outdir / "t1_feature_diagnostics.json").read_text())

    # --- selection checks
    checks += 1
    check(len(sel["rows"]) == 128, "selection must contain 128 fold-family-cutoff curves", failures)
    checks += 1
    check(len(sel["curve_shape_by_family_cutoff"]) == 32,
          "selection shape summary must contain 32 family-cutoff keys", failures)
    for row in sel["rows"]:
        checks += 1
        if row["kind"] == "banded":
            check(row["selected_matches_grid_argmin_gamma"] and
                  row["selected_matches_grid_argmin_alpha"],
                  f"banded argmin mismatch {row['family']} {row['cutoff_hz']} fold {row['fold']}",
                  failures)
            check(row["total_candidates"] == 704,
                  f"banded candidate count != 704 for {row['family']}", failures)
            check(row["gamma_candidate_min_component_exact_zero_count"] == 0,
                  "gamma candidate grid unexpectedly contains exact zero", failures)
            check(not row["selected_at_lower_boundary"] and not row["selected_at_upper_boundary"],
                  f"banded alpha selected at grid boundary {row['family']} fold {row['fold']}", failures)
        else:
            check(row["selected_is_grid_best"],
                  f"ridge selected alpha not grid argmin {row['family']} fold {row['fold']}", failures)
            check(not row["selected_at_lower_boundary"] and not row["selected_at_upper_boundary"],
                  f"ridge selected alpha at boundary {row['family']} fold {row['fold']}", failures)
    # F3 covariance weight effectively zero in every fold/cutoff
    f3 = [r for r in sel["rows"] if r["family"] == "F3_band_power_covariance"]
    checks += 1
    check(len(f3) == 16, "F3 must have 16 fold-cutoff rows", failures)
    checks += 1
    check(all(np.asarray(r["selected_gamma"])[1] < 1e-6 for r in f3),
          "F3 covariance gamma must be <1e-6 in every fold/cutoff", failures)
    # Banded near-tie flatness assertion recorded (no arbitrary pass/fail threshold; record magnitude)
    banded_gaps = [r["best_to_second_relative_gap"] for r in sel["rows"] if r["kind"] == "banded"]
    checks += 1
    check(len(banded_gaps) == 48 and all(0 <= g < 0.001 for g in banded_gaps),
          "banded best-to-second relative gaps should be <0.1% (recorded flatness)", failures)

    # --- prediction checks
    checks += 1
    check(len(pred["verification"]["fold_array_sha_checks"]) == 4 and
          all(x["matches"] for x in pred["verification"]["fold_array_sha_checks"]),
          "all four fold array hashes must match sidecars", failures)
    diffs = pred["verification"]["max_abs_replay_diff_vs_published_summary"]
    checks += 1
    check(diffs["normalized_mse"] <= 1e-12 and diffs["pearson_r"] <= 1e-12,
          f"replay diff too large: {diffs}", failures)
    for cut in (0.0, 0.15, 0.1, 0.05):
        key = f"F1_vs_F5|{cut:g}|direct"
        checks += 1
        check(key in pred["paired_F1_vs_F5"], f"missing paired decomposition {key}", failures)
        if key in pred["paired_F1_vs_F5"]:
            d = pred["paired_F1_vs_F5"][key]
            checks += 1
            check(d["n_scan_pairs"] == 15, f"expected 15 scan pairs for {key}", failures)
            dec = d["exact_mse_decomposition"]
            checks += 1
            check(abs(dec["identity_residual_dmse_minus_terms"]) <= 1e-12,
                  f"MSE decomposition identity residual too large for {key}", failures)
    # Expected aggregate keys: 8 families x 18 family-cutoff-pathway combinations
    # (direct + two shifts for 4 cutoffs = 12; native_then_filter + fixed_native for 3 nonidentity cutoffs = 6)
    checks += 1
    check(len(pred["aggregate_by_family_cutoff_pathway"]) == 8 * 18,
          "prediction aggregate should contain 144 family-cutoff-pathway entries", failures)
    expected_records = 0
    for fold in range(1, 5):
        meta = json.loads((args.root / f".work/runs/t1-transfer/t1e-output/fold-{fold:02d}.json").read_text())
        expected_records += sum(
            1 for r in meta["records"]
            if r["family"] not in ("training_mean", "strongest_conventional"))
    checks += 1
    check(pred["private_record_count"] == expected_records,
          f"unexpected scored record count: {pred['private_record_count']} vs {expected_records}", failures)

    # --- feature checks
    checks += 1
    check(len(feat["blocks"]) == 8, "feature diagnostics should contain 5 base + 3 combined blocks", failures)
    checks += 1
    check(len(feat["pairwise_canonical_correlations"]) == 10,
          "expected 10 pairwise canonical correlation entries", failures)
    checks += 1
    check(len(feat["out_of_fold_predictability"]) == 5,
          "expected 5 out-of-fold predictability entries", failures)
    for k, v in feat["out_of_fold_predictability"].items():
        checks += 1
        check(math.isfinite(v["alpha1_mean_R2"]), f"nonfinite OOF R2 for {k}", failures)

    # --- deliverable checks and private-identifier hygiene
    docs = [
        "DIAGNOSIS_ROUND2_LITERATURE_REVIEW.md",
        "DIAGNOSIS_HISTORICAL_EVIDENCE_MATRIX.md",
        "DIAGNOSIS_TRAINING_RECIPE_AUDIT.md",
        "DIAGNOSIS_T1_REGULARIZATION_AUDIT.md",
        "DIAGNOSIS_RESEARCH_GAP_MATRIX.md",
        "DIAGNOSIS_PROPOSED_RESEARCH_PLAN.md",
        "DIAGNOSIS_SOURCE_MANIFEST.json",
        "DIAGNOSIS_VERIFICATION_REPORT.md",
        "TRANSFER_PROGRESS.md",
    ]
    for name in docs:
        p = args.worktree / "pilot/transfer" / name
        checks += 1
        check(p.is_file() and p.stat().st_size > 100, f"missing/empty deliverable {name}", failures)
    # Verify public docs do not contain participant identifiers or private manifests
    import re
    ident_pattern = re.compile(r"sub\d{2}(-scan\d{2})?")
    for name in docs[:6] + ["DIAGNOSIS_VERIFICATION_REPORT.md", "TRANSFER_PROGRESS.md"]:
        p = args.worktree / "pilot/transfer" / name
        if p.is_file():
            txt = p.read_text()
            checks += 1
            check(not ident_pattern.search(txt), f"participant-like identifier leaked in {name}", failures)

    print(f"D0 verification checks: {checks}")
    print(f"Failures: {len(failures)}")
    for f in failures:
        print("FAIL:", f)
    print("banded best-to-second gap max:", max(banded_gaps))
    print("selection curves:", len(sel["rows"]), "prediction replay diffs:", diffs)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
