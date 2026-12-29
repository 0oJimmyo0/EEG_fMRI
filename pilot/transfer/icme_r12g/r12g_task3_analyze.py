#!/usr/bin/env python3
"""ICME-R12G Task 3 analysis: small/cohort transferability calibration metrics."""
from __future__ import annotations

import csv
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12g_common as rc  # noqa: E402
import r12g_t2_analyze as t2a  # noqa: E402

COMP_NAMES = ("energy", "alignment", "total")
ARMS = list(rc.T2_ARMS)
CFGS = list(rc.CFG_BY_NAME.keys()) if hasattr(rc, "CFG_BY_NAME") else [c["name"] for c in rc.T3_CONFIGS]
CFG_LIST = [c["name"] for c in rc.T3_CONFIGS]


def _write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)


def main() -> int:
    rows = []
    labels = {}
    for cfg in rc.T3_CONFIGS:
        cname = cfg["name"]
        p = rc.PRIV / "task3_sim" / f"t3_{cname}_private.npz"
        if not p.is_file():
            print("missing", p)
            return 2
        with np.load(p, allow_pickle=True) as z:
            spf = np.asarray(z["surr_param_fixed"], dtype=np.float64)
            spr = np.asarray(z["surr_param_rand"], dtype=np.float64)
            shf = np.asarray(z["surr_phase_fixed"], dtype=np.float64)
            shr = np.asarray(z["surr_phase_rand"], dtype=np.float64)
            tf = np.asarray(z["test_fixed"], dtype=np.float64)
            tr = np.asarray(z["test_rand"], dtype=np.float64)
            cnames = [str(x) for x in z["contrast_names"].tolist()]
        # shapes D, nC, S, arms, comps
        D = spf.shape[0]; nC = spf.shape[1]; S = spf.shape[2]
        arrs = {
            ("parametric", "fixed"): spf, ("parametric", "rand"): spr,
            ("phase", "fixed"): shf, ("phase", "rand"): shr,
            ("test_fixed", None): tf, ("test_rand", None): tr,
        }
        ck = []
        for method in ("parametric", "phase"):
            for vmode in ("fixed", "rand"):
                for ci, contrast in enumerate(cnames):
                    for ai, arm in enumerate(ARMS):
                        for comp_i, comp in enumerate(COMP_NAMES):
                            surr = arrs[(method, vmode)][:, ci, :, ai, comp_i]
                            test = arrs[("test_" + vmode, None)][:, ci, :, ai, comp_i]
                            m = t2a._surrogate_cell_metrics(surr, test, B=1000, seed=rc.T2_BOOT_SEED)
                            ok = bool(0.85 <= m["coverage_95"] <= 0.99
                                      and 0.005 <= m["rejection_005"] <= 0.12
                                      and m["scaled_mean_bias"] <= 0.15
                                      and 0.65 <= m["matched_variance_ratio"] <= 1.35)
                            row = {"config": cname, "method": method, "vmode": vmode,
                                   "contrast": contrast, "arm": arm, "component": comp,
                                   "pass_small_cohort_threshold": ok, **m}
                            rows.append(row)
                            ck.append((method, vmode, contrast, arm, comp, ok))
        # per-method labels: small cohort reliability on B270/B360_small primary configs
        # we evaluate per config below after collecting all rows
    csv_rows = []
    for r in rows:
        rr = {k: (str(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()}
        csv_rows.append(rr)
    _write_csv(HERE / "R12G_T3_METRICS.csv", csv_rows)
    # labels per config/method
    for method in ("parametric", "phase"):
        for cfg in rc.T3_CONFIGS:
            cname = cfg["name"]
            rr = [r for r in rows if r["method"] == method and r["config"] == cname]
            prim_rows = [r for r in rr if r["contrast"] == "primary" and r["component"] in ("energy", "total")]
            primary_ok = all(r["pass_small_cohort_threshold"] for r in prim_rows)
            cross_rows = [r for r in rr if r["contrast"] == "cross" and r["component"] in ("energy", "total")]
            cross_ok = all(r["pass_small_cohort_threshold"] for r in cross_rows) if cross_rows else None
            fail = [f"{r['vmode']}|{r['contrast']}|{r['arm']}|{r['component']}"
                    for r in rr if not r["pass_small_cohort_threshold"]]
            labels[f"{method}|{cname}"] = {
                "primary_energy_total_all_arms_both_vmodes_pass": bool(primary_ok),
                "cross_energy_total_pass": cross_ok,
                "n_fail_cells_all": len(fail), "failure_cells_sample": fail[:20],
                "label": ("SMALL_COHORT_RELIABLE" if primary_ok else "SMALL_COHORT_NOT_RELIABLE"),
            }
    struct = rc.load(HERE / "R12G_TASK3_STRUCTURAL_CHECKS.json")
    out = {
        "schema": "icme-r12g-t3-summary-v1", "stage": "ICME-R12G", "created_utc": rc.now_utc(),
        "structural_checks_status": struct["status"],
        "structural_checks": {"n_checks": struct["n_checks"], "n_failures": struct["n_failures"]},
        "designs": rc.T3_D_SIM, "h_test": rc.T3_H_TEST, "s_surrogate": rc.T3_S_SURR,
        "configs": [c["name"] for c in rc.T3_CONFIGS], "methods": ["parametric", "phase"],
        "labels": labels,
    }
    # aggregate labels for qualification
    for method in ("parametric", "phase"):
        b270 = labels[f"{method}|B270"]["primary_energy_total_all_arms_both_vmodes_pass"]
        b360 = labels[f"{method}|B360_small"]["primary_energy_total_all_arms_both_vmodes_pass"]
        b270_180 = labels[f"{method}|B270_B180"]["primary_energy_total_all_arms_both_vmodes_pass"]
        b360_180 = labels[f"{method}|B360_B180"]["primary_energy_total_all_arms_both_vmodes_pass"]
        out["labels"][f"{method}|aggregate"] = {
            "b270_and_b360_small_reliable": bool(b270 and b360 and struct["status"] == "PASS"),
            "b180_sensitivity_reliable": bool(b270_180 and b360_180),
            "small_cohort_label": ("SMALL_COHORT_APPLICABLE_B270_B360" if (b270 and b360 and struct["status"] == "PASS")
                                   else "SMALL_COHORT_LIMITED"),
        }
    rc.write_json(HERE / "R12G_T3_SUMMARY.json", out)
    print("Task3 structural", struct["status"], "labels", {k: v["label"] for k, v in labels.items() if "aggregate" not in k})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
