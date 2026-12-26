#!/usr/bin/env python3
"""ICME-R15B-V Task 1: Repaired complete 4-dataset real-data inventory.

Fixes both confirmed defects in r15b_complete_inventory.py:
  A. Uses exact key "train_mean" in R10_NULL_PREDICTORS.csv (no blank defaults).
  B. Uses exact nested path results[dataset][budget]["orig_intercept"]["F1_N3_{A,C}_abs"]
     in R13D JSON (extracting all 8 ds003768 / ds002725 cells).
Includes all new R15B cells (90 orig-mode cells). Enforces nonempty coverage
for every single one of the 4 datasets.
"""
from __future__ import annotations

import csv
import io
import json
import pathlib
import subprocess

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
R11B_COMMIT = "47f8bbe467dbe1e321363976159354eef9cc1f6d"


def _git_show(ref: str, path: str) -> str:
    return subprocess.check_output(["git", "-C", str(WT), "show", f"{ref}:{path}"], text=True)


def main() -> int:
    rows = []

    # Exact R10 null baselines (fail closed if missing!)
    r10_nulls = list(csv.DictReader(io.StringIO(_git_show("HEAD", "pilot/transfer/icme_r10/R10_NULL_PREDICTORS.csv"))))
    null_map = {(r["null_predictor"], r["metric"]): float(r["mean"]) for r in r10_nulls}
    zero_nmse_r10 = null_map[("zero", "common_reference_nmse")]
    tm_nmse_r10 = null_map[("train_mean", "common_reference_nmse")]

    # 1. All 54 R10 model cells
    r10_abs = list(csv.DictReader(io.StringIO(_git_show("HEAD", "pilot/transfer/icme_r10/R10_ABSOLUTE_PERFORMANCE.csv"))))
    r10_grp = {}
    for r in r10_abs:
        r10_grp.setdefault((r["arm"], r["representation"], r["allocation"]), {})[r["metric"]] = (
            float(r["mean"]), float(r["ci95_t_low"]), float(r["ci95_t_high"])
        )
    assert len(r10_grp) == 54
    for (arm, rep, alloc), md in sorted(r10_grp.items()):
        nm, nlo, nhi = md["common_reference_nmse"]
        pr = md["pearson_r"][0]
        r2 = md["r2_eval"][0]
        rows.append({
            "dataset": "ds007216", "budget": "B360", "representation": rep, "arm": arm,
            "allocation": alloc, "zero_nmse": zero_nmse_r10, "train_mean_nmse": tm_nmse_r10,
            "model_nmse": nm, "nmse_ci95_low": nlo, "nmse_ci95_high": nhi,
            "pearson_r": pr, "r2_eval": r2,
            "usefulness_status": "FAIL_NEG_R2_OR_WORSE_THAN_NULL" if (nm >= zero_nmse_r10 or r2 <= 0) else "CHECK_CI",
            "record_class": "historical_R10_primary",
            "source_ref": "HEAD:pilot/transfer/icme_r10/R10_ABSOLUTE_PERFORMANCE.csv",
        })

    # 2. All 90 R11 sweep cells
    r11_sw = list(csv.DictReader(io.StringIO(_git_show("HEAD", "pilot/transfer/icme_r11/R11_SWEEP_ABSOLUTE_PERFORMANCE.csv"))))
    r11_grp = {}
    for r in r11_sw:
        r11_grp.setdefault((r["rho"], r["representation"], r["allocation"]), {})[r["metric"]] = (
            float(r["mean"]), float(r["ci95_low"]), float(r["ci95_high"])
        )
    for (rho, rep, alloc), md in sorted(r11_grp.items()):
        nm, nlo, nhi = md["common_reference_nmse"]
        pr = md["pearson_r"][0]
        r2 = md["r2_eval"][0]
        rows.append({
            "dataset": "ds007216", "budget": "B360", "representation": rep, "arm": f"fixed_rho{rho}",
            "allocation": alloc, "zero_nmse": zero_nmse_r10, "train_mean_nmse": tm_nmse_r10,
            "model_nmse": nm, "nmse_ci95_low": nlo, "nmse_ci95_high": nhi,
            "pearson_r": pr, "r2_eval": r2,
            "usefulness_status": "FAIL_NEG_R2_OR_WORSE_THAN_NULL" if (nm >= zero_nmse_r10 or r2 <= 0) else "CHECK_CI",
            "record_class": "historical_R11_sweep",
            "source_ref": "HEAD:pilot/transfer/icme_r11/R11_SWEEP_ABSOLUTE_PERFORMANCE.csv",
        })

    # 3. All 90 R15B orig-mode cells (6 reps x 5 arms x 3 labels; allocation-specific train_mean)
    r15b_abs = list(csv.DictReader(io.StringIO(_git_show("HEAD", "pilot/transfer/icme_r15b/R15B_ABSOLUTE_AND_USEFULNESS.csv"))))
    n_r15b = 0
    for r in r15b_abs:
        if r["mode"] != "orig":
            continue
        n_r15b += 1
        rows.append({
            "dataset": "ds007216", "budget": "B360", "representation": r["rep"], "arm": r["arm"],
            "allocation": r["allocation"], "zero_nmse": float(r["zero_nmse"]),
            "train_mean_nmse": float(r["trainmean_nmse"]),
            "model_nmse": float(r["nmse_mean"]), "nmse_ci95_low": float(r["nmse_ci_low"]),
            "nmse_ci95_high": float(r["nmse_ci_high"]),
            "pearson_r": float(r["pearson_r_mean"]), "r2_eval": float(r["r2_eval_mean"]),
            "usefulness_status": "FAIL_USEFULNESS_RULE" if int(r["useful_beats_both_nulls_pos_r_r2"]) == 0 else "PASS",
            "record_class": "R15B_5readout_alloc_specific_trainmean",
            "source_ref": "HEAD:pilot/transfer/icme_r15b/R15B_ABSOLUTE_AND_USEFULNESS.csv",
        })
    assert n_r15b == 90

    # 4. All 8 R13D ds003768 / ds002725 cells (EXACT nested JSON path!)
    r13d = json.loads(_git_show(R11B_COMMIT, "pilot/transfer/icme_r13d/results/r13d_tasks1_2_mean_and_centering.json"))
    n_r13d = 0
    for ds in ("ds003768", "ds002725"):
        for budget in sorted(r13d["results"][ds].keys()):
            oi = r13d["results"][ds][budget]["orig_intercept"]
            for arm_key, arm_name in (("F1_N3_A_abs", "A"), ("F1_N3_C_abs", "C_rho0.01")):
                m = oi[arm_key]
                n_r13d += 1
                rows.append({
                    "dataset": ds, "budget": budget, "representation": "F1", "arm": arm_name,
                    "allocation": "N3_orig_intercept",
                    "zero_nmse": "UNAVAILABLE_IN_R13D_JSON",
                    "train_mean_nmse": "UNAVAILABLE_IN_R13D_JSON",
                    "model_nmse": float(m["nmse"]), "nmse_ci95_low": "UNAVAILABLE", "nmse_ci95_high": "UNAVAILABLE",
                    "pearson_r": float(m["pearson_r"]), "r2_eval": float(m["r2_eval"]),
                    "usefulness_status": "FAIL_NEG_DEPLOYABLE_R2" if float(m["r2_eval"]) <= 0 else "CHECK_CI",
                    "record_class": "historical_R13D_orig_intercept",
                    "source_ref": f"{R11B_COMMIT[:7]}:pilot/transfer/icme_r13d/results/r13d_tasks1_2_mean_and_centering.json",
                })
    assert n_r13d == 8

    # 5. Historical NeuroBOLT aggregates
    for rep, alloc, nm in [("C1", "N3", 1.0004), ("C1", "N9", 0.9866), ("F1", "N3", 0.9934)]:
        rows.append({
            "dataset": "NeuroBOLT", "budget": "B360", "representation": rep, "arm": "A",
            "allocation": alloc, "zero_nmse": "UNAVAILABLE", "train_mean_nmse": "UNAVAILABLE",
            "model_nmse": nm, "nmse_ci95_low": "UNAVAILABLE", "nmse_ci95_high": "UNAVAILABLE",
            "pearson_r": "UNAVAILABLE", "r2_eval": "UNAVAILABLE",
            "usefulness_status": "UNAVAILABLE_INCOMPLETE_HISTORICAL_AGGREGATE",
            "record_class": "historical_NeuroBOLT_aggregate",
            "source_ref": "HEAD:pilot/transfer/icme_r10/FINAL_R10_REPORT.md",
        })

    # Enforce nonempty coverage for ALL 4 datasets and zero blank strings
    ds_counts = {}
    for r in rows:
        ds_counts[r["dataset"]] = ds_counts.get(r["dataset"], 0) + 1
        for k, v in r.items():
            if v == "" or v is None:
                raise RuntimeError(f"blank field {k} in row {r}")
    for ds in ("NeuroBOLT", "ds007216", "ds003768", "ds002725"):
        assert ds_counts.get(ds, 0) > 0, f"empty coverage for {ds}"

    out_p = HERE / "R15BV_REPAIRED_COMPLETE_INVENTORY.csv"
    with open(out_p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"[r15bv-inv] PASS total={len(rows)} ds_counts={ds_counts} r10_tm={tm_nmse_r10:.10f} blank_fields=0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
