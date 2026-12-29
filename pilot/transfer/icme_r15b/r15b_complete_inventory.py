#!/usr/bin/env python3
"""ICME-R15B Task 0: Reconstruct complete real-data usefulness inventory from
machine-readable upstream sources (preserving R15A's original 17-row file).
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

    # 1. ALL 54 model cells from R10_ABSOLUTE_PERFORMANCE.csv (A/H/C x 6 reps x N3/N6/N9)
    r10_abs = list(csv.DictReader(io.StringIO(_git_show("HEAD", "pilot/transfer/icme_r10/R10_ABSOLUTE_PERFORMANCE.csv"))))
    r10_nulls = list(csv.DictReader(io.StringIO(_git_show("HEAD", "pilot/transfer/icme_r10/R10_NULL_PREDICTORS.csv"))))
    null_map = {(r["null_predictor"], r["metric"]): float(r["mean"]) for r in r10_nulls}
    zero_nmse_r10 = null_map.get(("zero", "common_reference_nmse"), "")
    tm_nmse_r10 = null_map.get(("trainmean", "common_reference_nmse"), null_map.get(("training_mean", "common_reference_nmse"), ""))

    grouped = {}
    for r in r10_abs:
        key = (r["arm"], r["representation"], r["allocation"])
        grouped.setdefault(key, {})[r["metric"]] = (float(r["mean"]), float(r["ci95_t_low"]), float(r["ci95_t_high"]))

    for (arm, rep, alloc), md in sorted(grouped.items()):
        nm, nlo, nhi = md["common_reference_nmse"]
        pr = md["pearson_r"][0]
        r2 = md["r2_eval"][0]
        # Fail if r2 <= 0 or nmse >= zero_nmse
        z_ok = (zero_nmse_r10 != "" and nm < float(zero_nmse_r10))
        status = "PASS_POINT" if (z_ok and pr > 0 and r2 > 0) else "FAIL_NEG_R2_OR_WORSE_THAN_NULL"
        rows.append({
            "dataset": "ds007216", "budget": "B360", "representation": rep, "arm": arm,
            "allocation": alloc, "zero_nmse": zero_nmse_r10, "trainmean_nmse": tm_nmse_r10,
            "model_nmse": nm, "nmse_ci95_low": nlo, "nmse_ci95_high": nhi,
            "pearson_r": pr, "r2_eval": r2, "usefulness_status": status,
            "source_ref": "HEAD:pilot/transfer/icme_r10/R10_ABSOLUTE_PERFORMANCE.csv",
        })

    # 2. ALL R11 sweep cells from R11_SWEEP_ABSOLUTE_PERFORMANCE.csv
    r11_sw = list(csv.DictReader(io.StringIO(_git_show("HEAD", "pilot/transfer/icme_r11/R11_SWEEP_ABSOLUTE_PERFORMANCE.csv"))))
    r11_grp = {}
    for r in r11_sw:
        key = (r.get("readout", r.get("arm", r.get("rho", ""))), r["representation"], r["allocation"])
        r11_grp.setdefault(key, {})[r["metric"]] = (r["mean"], r.get("ci95_low", ""), r.get("ci95_high", ""))
    for (arm, rep, alloc), md in sorted(r11_grp.items()):
        nm = md.get("common_reference_nmse", ("UNAVAILABLE", "", ""))
        pr = md.get("pearson_r", ("UNAVAILABLE", "", ""))[0]
        r2 = md.get("r2_eval", ("UNAVAILABLE", "", ""))[0]
        if pr == "UNAVAILABLE" or r2 == "UNAVAILABLE":
            st = "UNAVAILABLE_METRIC_OMITTED_IN_R11_SWEEP"
        else:
            st = "FAIL_NEG_R2_OR_WORSE_THAN_NULL" if (float(r2) <= 0 or float(pr) <= 0) else "CHECK_CI"
        rows.append({
            "dataset": "ds007216", "budget": "B360", "representation": rep, "arm": str(arm),
            "allocation": alloc, "zero_nmse": zero_nmse_r10, "trainmean_nmse": tm_nmse_r10,
            "model_nmse": nm[0], "nmse_ci95_low": nm[1], "nmse_ci95_high": nm[2],
            "pearson_r": pr, "r2_eval": r2, "usefulness_status": st,
            "source_ref": "HEAD:pilot/transfer/icme_r11/R11_SWEEP_ABSOLUTE_PERFORMANCE.csv",
        })

    # 3. Historical NeuroBOLT aggregates (explicitly unavailable full baseline fields)
    for rep, alloc, nm in [("C1", "N3", 1.0004), ("C1", "N9", 0.9866), ("F1", "N3", 0.9934)]:
        rows.append({
            "dataset": "NeuroBOLT", "budget": "B360", "representation": rep, "arm": "A",
            "allocation": alloc, "zero_nmse": "UNAVAILABLE", "trainmean_nmse": "UNAVAILABLE",
            "model_nmse": nm, "nmse_ci95_low": "UNAVAILABLE", "nmse_ci95_high": "UNAVAILABLE",
            "pearson_r": "UNAVAILABLE", "r2_eval": "UNAVAILABLE",
            "usefulness_status": "UNAVAILABLE_INCOMPLETE_HISTORICAL_AGGREGATE",
            "source_ref": "HEAD:pilot/transfer/icme_r10/FINAL_R10_REPORT.md",
        })

    # 4. R13D ds003768 / ds002725 machine-readable summary from r13d_tasks1_2_mean_and_centering.json
    r13d = json.loads(_git_show(R11B_COMMIT, "pilot/transfer/icme_r13d/results/r13d_tasks1_2_mean_and_centering.json"))
    t2 = r13d.get("task2_centering", r13d.get("task2", {}))
    for ds_key, ds_val in t2.items():
        if not isinstance(ds_val, dict):
            continue
        variants = ds_val.get("variants", ds_val)
        orig = variants.get("orig_intercept", {})
        abs_m = orig.get("F1_N3_A", orig.get("abs_metrics", {}))
        if isinstance(abs_m, dict) and ("r2_eval" in abs_m or "nmse" in abs_m):
            rows.append({
                "dataset": ds_key, "budget": "see_key", "representation": "F1", "arm": "A",
                "allocation": "N3_orig_intercept", "zero_nmse": "UNAVAILABLE", "trainmean_nmse": "UNAVAILABLE",
                "model_nmse": abs_m.get("nmse", "UNAVAILABLE"), "nmse_ci95_low": "", "nmse_ci95_high": "",
                "pearson_r": abs_m.get("r", abs_m.get("pearson_r", "UNAVAILABLE")),
                "r2_eval": abs_m.get("r2_eval", abs_m.get("r2", "UNAVAILABLE")),
                "usefulness_status": "FAIL_NEG_DEPLOYABLE_R2" if float(abs_m.get("r2_eval", abs_m.get("r2", -1))) <= 0 else "CHECK_CI",
                "source_ref": f"{R11B_COMMIT[:7]}:pilot/transfer/icme_r13d/results/r13d_tasks1_2_mean_and_centering.json",
            })

    out_p = HERE / "R15B_COMPLETE_REAL_DATA_INVENTORY.csv"
    fields = list(rows[0].keys())
    with open(out_p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"[r15b-inv] wrote {len(rows)} rows (R10 model cells={len(grouped)}, R11 sweep cells={len(r11_grp)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
