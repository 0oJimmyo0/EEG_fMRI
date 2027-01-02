#!/usr/bin/env python3
"""Post-outcome CSV export repair for PB-NEURO-2B (reads PB_NEURO2B_RESULTS.json only).

Original frozen pbneuro2b_train_eval.py completed all training, validation selection,
dev_test evaluation, operating curves, PB_NEURO2B_RESULTS.json, COMPARISON_TABLE.csv,
and MECHANISM_TABLE.csv before failing in write_csv() for ERROR_CORRECTION_TABLE.csv
because transition rows contain additional persistence keys absent from overall/stable rows.
This script performs zero recomputation and does not modify any frozen code or results.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

PUB = Path(__file__).resolve().parent


def main():
    res = json.loads((PUB / "PB_NEURO2B_RESULTS.json").read_text())
    corr_rows = []
    op_rows = []
    for fam, fd in res["families"].items():
        for arm, ad in fd["arms"].items():
            ec = ad["error_correction"]
            for scope in ("overall", "stable", "transition"):
                row = {
                    "family": fam, "arm": arm, "scope": scope,
                    "recoverable_error_capture": ec[scope]["recoverable_error_capture"],
                    "override_precision": ec[scope]["override_precision"],
                    "override_rate": ec[scope]["override_rate"],
                }
                for k, v in ec[scope]["mean_per_run"].items():
                    row[k] = v
                if scope == "transition":
                    row["remaining_incorrect_persistence_rate"] = ec[scope]["remaining_incorrect_persistence_rate"]
                    row["h_incorrect_persistence_rate"] = ec[scope]["h_incorrect_persistence_rate"]
                    row["recoverable_persistence_capture_rate"] = ec[scope]["recoverable_persistence_capture_rate"]
                corr_rows.append(row)
        for arm, odict in fd["operating_curves"].items():
            for _, od in odict.items():
                op_rows.append({
                    "family": fam, "arm": arm, "target": od["target"],
                    "val_coverage": od["validation_coverage_within_tol"],
                    "val_mean_abs_res": od["validation_mean_abs_residual"],
                    "selected_delta_mean": od["selected_delta_mean"],
                    "dev_realized_fcr": od["dev_realized_fcr"],
                    "dev_minus_target": od["dev_minus_target"],
                    "dev_abs_res": od["dev_abs_residual"],
                    "dev_within_tol": od["dev_coverage_within_tol"],
                    "primary_f1": od["metrics"]["primary_subject_macro_f1"]["point"],
                    "exact_recall": od["metrics"]["exact_transition_recall"]["point"],
                    "pm1_recall": od["metrics"]["one_to_one_recall"]["point"],
                    "stable_acc": od["metrics"]["stable_interior_accuracy"]["point"],
                })

    # Union of fieldnames preserving insertion order
    corr_fields = list(dict.fromkeys(k for r in corr_rows for k in r.keys()))
    with open(PUB / "PB_NEURO2B_ERROR_CORRECTION_TABLE.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=corr_fields)
        w.writeheader()
        w.writerows(corr_rows)

    op_fields = list(op_rows[0].keys())
    with open(PUB / "PB_NEURO2B_OPERATING_TABLE.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=op_fields)
        w.writeheader()
        w.writerows(op_rows)

    print(json.dumps({
        "status": "EXPORT_COMPLETE",
        "error_correction_rows": len(corr_rows),
        "operating_rows": len(op_rows),
    }, indent=2))


if __name__ == "__main__":
    main()
