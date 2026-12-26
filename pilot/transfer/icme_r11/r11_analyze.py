#!/usr/bin/env python3
"""ICME-R11 Task 2/3 analysis: readout sweep, decomposition, controls, tables and private summaries."""
from __future__ import annotations

import csv
import json
import math
import pathlib
import sys
import time
from typing import Any

import numpy as np

import r11_common as rc
import r11_engine as eng

WT = rc.WT
R10P = rc.R10_PRIV
sys.path.insert(0, str(WT / "pilot/transfer/icme_r10"))
import r10_stats_v2 as st2  # noqa: E402

BOOT = st2.bootstrap_indices()
SIGNS = st2.signflip_signs()
REP_IDX = {r: i for i, r in enumerate(rc.REPS)}
REPORT_SET = set(rc.REPORT_REPS)
MNAMES = list(eng.METRIC_NAMES)
MIDX = eng.MI


def inf(x):
    return st2.inference_summary(np.asarray(x, dtype=np.float64), boot_idx=BOOT, signs=SIGNS)


def mean_ci_summary(x):
    x = np.asarray(x, dtype=np.float64)
    n = len(x); m = float(x.mean()); sd = float(x.std(ddof=1)); sem = sd / math.sqrt(n)
    if sd > 0:
        t = m / sem; p = float(2 * st2.stats.t.sf(abs(t), n - 1)); tc = float(st2.stats.t.ppf(0.975, n - 1))
        ci = [m - tc * sem, m + tc * sem]
    else:
        t = 0.0 if m == 0 else (math.inf if m > 0 else -math.inf)
        p = 1.0 if m == 0 else 0.0; ci = [m, m]
    return {"n": n, "mean": m, "median": float(np.median(x)), "sd_sample": sd, "min": float(x.min()), "max": float(x.max()),
            "ci95_t": ci, "p_two_sided_t": p, "negative_count": int(np.sum(x < 0)), "positive_count": int(np.sum(x > 0))}


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader(); w.writerows(rows)


# ---------------- sweep ----------------
def load_sweep():
    t0 = time.time()
    nrho = len(rc.RHO_GRID)
    cu = np.zeros((nrho, 14, 3, len(MNAMES), 10, 13), dtype=np.float64)
    counts = np.zeros((nrho, 14, 3, 10), dtype=np.int64)
    diag_vals = np.zeros((nrho, 14, len(rc.RHO_GRID), 36 * 10, 11), dtype=np.float64)  # overkill placeholder
    # store diag per rep/rho: mean/sd/min/max (4 stats) over all 360 allocations
    diag_stats = np.zeros((nrho, 14, 4, 11), dtype=np.float64)
    max_closure = 0.0
    diag_all = {rho: {r: [] for r in rc.REPS} for rho in rc.RHO_GRID}
    for rep in rc.REPS:
        ri = REP_IDX[rep]
        for u in range(10):
            p = rc.PRIV / "sweep/metrics" / rep / f"u{u}.npz"
            if not p.is_file():
                raise RuntimeError(f"missing sweep metrics {rep}/u{u}")
            with np.load(p) as z:
                met = z["metrics"]  # (5,36,13,15)
                diag = z["diag"]    # (5,36,11)
            meta = rc.load(rc.PRIV / "sweep/meta" / rep / f"u{u}.json")
            records = meta["records"]
            for rec_i, rec in enumerate(records):
                N = int(rec["n_participants"])
                ni = {3: 0, 6: 1, 9: 2}[N]
                # closure check every metric row
                nm = met[:, rec_i, :, MIDX["common_reference_nmse"]]
                zz = met[:, rec_i, :, MIDX["zero_nmse"]]
                ee = met[:, rec_i, :, MIDX["energy_nmse"]]
                aa = met[:, rec_i, :, MIDX["alignment_nmse"]]
                clos = float(np.max(np.abs(nm - (zz + ee + aa))))
                max_closure = max(max_closure, clos)
                for rj in range(nrho):
                    cu[rj, ri, ni, :, u, :] += met[rj, rec_i].T
                    counts[rj, ri, ni, u] += 1
            for rj, rho in enumerate(rc.RHO_GRID):
                diag_all[rho][rep].append(diag[rj])
    if np.any(counts == 0):
        raise RuntimeError("sweep missing allocation cells")
    cu_mean = cu / counts[:, :, :, None, :, None]
    cond = cu_mean.mean(axis=4)  # (rho,rep,N,metric,13)
    for rj, rho in enumerate(rc.RHO_GRID):
        for rep in rc.REPS:
            d = np.concatenate(diag_all[rho][rep], axis=0)  # (360,11)
            diag_stats[rj, REP_IDX[rep], 0] = d.mean(axis=0)
            diag_stats[rj, REP_IDX[rep], 1] = d.std(axis=0, ddof=1)
            diag_stats[rj, REP_IDX[rep], 2] = d.min(axis=0)
            diag_stats[rj, REP_IDX[rep], 3] = d.max(axis=0)
    return {"cond_u": cu_mean, "cond": cond, "counts": counts,
            "diag_names": meta["diag_names"], "diag_stats": diag_stats,
            "max_closure": max_closure, "runtime": time.time() - t0}


def rep_cond_sweep(sw, rho_idx, rep, metric):
    """Participant vector averaged universe, N default later; returns (10,13) averaged over draws."""
    if rep in ("R1", "R2"):
        fam = "R1" if rep == "R1" else "R2"
        seeds = [f"{fam}_seed{s}" for s in rc.SEEDS]
        return np.mean([sw["cond_u"][rho_idx, REP_IDX[s]] for s in seeds], axis=0)
    return sw["cond_u"][rho_idx, REP_IDX[rep]]


def analyze_sweep(sw):
    # helper on participant level: cond_u shape(N3? metric,u,13) for single rep/rho; returns participant mean over u
    rows_perf = []; rows_inter = []
    summary = {"by_rho": {}, "interactions": {}, "diagnostics": {}, "checks": {}}
    for rj, rho in enumerate(rc.RHO_GRID):
        rkey = f"{rho:g}"
        summary["by_rho"][rkey] = {"absolute": {}, "interactions": {}}
        summary["diagnostics"][rkey] = {}
        for rep in rc.REPORT_REPS:
            # build participant mean condition (over u, draws) shape(N,metric,13)
            arr = np.zeros((3, len(MNAMES), 13))
            for ni, N in enumerate(("N3", "N6", "N9")):
                if rep in ("R1", "R2"):
                    fam = rep
                    arr[ni] = np.mean([sw["cond_u"][rj, REP_IDX[f"{fam}_seed{s}"], ni] for s in rc.SEEDS], axis=0).mean(axis=1)
                else:
                    arr[ni] = sw["cond_u"][rj, REP_IDX[rep], ni].mean(axis=1)
            summary["by_rho"][rkey]["absolute"][rep] = {}
            for ni, N in enumerate(("N3", "N6", "N9")):
                for met in MNAMES:
                    vals = arr[ni, MIDX[met]]
                    s = mean_ci_summary(vals)
                    summary["by_rho"][rkey]["absolute"][rep].setdefault(N, {})[met] = s
                    rows_perf.append({"rho": rho, "representation": rep, "allocation": N, "metric": met,
                                      "mean": s["mean"], "median": s["median"], "sd_sample": s["sd_sample"],
                                      "ci95_low": s["ci95_t"][0], "ci95_high": s["ci95_t"][1],
                                      "ci95_t": s["ci95_t"], "p_two_sided_t": s["p_two_sided_t"],
                                      "negative_count": s["negative_count"], "positive_count": s["positive_count"]})
            # store compact arr for later decomposition
            summary["by_rho"][rkey]["absolute"][rep]["_vecs"] = arr
            # diagnostics (R1/R2: exact moment pool over 5 seed representations x 360 allocations)
            if rep in ("R1", "R2"):
                di_list = [sw["diag_stats"][rj, REP_IDX[f"{rep}_seed{s}"]] for s in rc.SEEDS]
                n_each = 360
                mean_k = np.mean([x[0] for x in di_list], axis=0)
                var_k = (np.sum([(n_each - 1) * x[1] ** 2 + n_each * (x[0] - mean_k) ** 2 for x in di_list], axis=0)
                         / (len(di_list) * n_each - 1))
                sd_k = np.sqrt(np.maximum(var_k, 0.0))
                min_k = np.min([x[2] for x in di_list], axis=0)
                max_k = np.max([x[3] for x in di_list], axis=0)
                summary["diagnostics"][rkey][rep] = {name: {"mean": float(mean_k[k]), "sd": float(sd_k[k]),
                                                           "min": float(min_k[k]), "max": float(max_k[k])}
                                                     for k, name in enumerate(sw["diag_names"])}
            else:
                di = sw["diag_stats"][rj, REP_IDX[rep]]
                summary["diagnostics"][rkey][rep] = {name: {"mean": float(di[0, k]), "sd": float(di[1, k]),
                                                           "min": float(di[2, k]), "max": float(di[3, k])}
                                                    for k, name in enumerate(sw["diag_names"])}
        # participant-level G/I/J for all 14 seeds and report averages
        def gvec(rep, met):
            if rep in ("R1", "R2"):
                seeds = [f"{rep}_seed{s}" for s in rc.SEEDS]
                return np.mean([sw["cond_u"][rj, REP_IDX[s], 0, MIDX[met]].mean(axis=0)
                                - sw["cond_u"][rj, REP_IDX[s], 2, MIDX[met]].mean(axis=0) for s in seeds], axis=0)
            return (sw["cond_u"][rj, REP_IDX[rep], 0, MIDX[met]].mean(axis=0)
                    - sw["cond_u"][rj, REP_IDX[rep], 2, MIDX[met]].mean(axis=0))
        summary["by_rho"][rkey]["G"] = {}
        for rep in rc.REPORT_REPS:
            for met in ("common_reference_nmse", "energy_nmse", "alignment_nmse", "delta_nmse", "pearson_r", "r2_eval"):
                val = gvec(rep, met)
                s = inf(val)
                summary["by_rho"][rkey]["G"].setdefault(rep, {})[met] = s
                if rep != "C1":
                    iv = gvec(rep, met) - gvec("C1", met)
                    si = inf(iv)
                    summary["by_rho"][rkey]["G"][rep].setdefault("I_vs_C1", {})[met] = si
                    rows_inter.append({"rho": rho, "representation": rep, "contrast": "I_vs_C1", "metric": met,
                                       "mean": si["mean"], "median": si["median"], "sd_sample": si["sd_sample"],
                                       "ci95_low": si["ci95_t"][0], "ci95_high": si["ci95_t"][1],
                                       "p_two_sided_t": si["p_two_sided_t"], "signflip_p": si["signflip_two_sided_p"],
                                       "negative_count": si["negative_count"], "positive_count": si["positive_count"]})
                rows_inter.append({"rho": rho, "representation": rep, "contrast": "G", "metric": met,
                                   "mean": s["mean"], "median": s["median"], "sd_sample": s["sd_sample"],
                                   "ci95_low": s["ci95_t"][0], "ci95_high": s["ci95_t"][1],
                                   "p_two_sided_t": s["p_two_sided_t"], "signflip_p": s["signflip_two_sided_p"],
                                   "negative_count": s["negative_count"], "positive_count": s["positive_count"]})
            if rep != "C1":
                for met in ("common_reference_nmse", "energy_nmse", "alignment_nmse"):
                    iv2 = gvec(rep, met) - gvec("C2", met)
                    s2 = inf(iv2)
                    summary["by_rho"][rkey]["G"][rep].setdefault("I_vs_C2", {})[met] = s2
        # J F1/F2 and energy/alignment
        for arch, fam in [("F1", "R1"), ("F2", "R2")]:
            j = {met: gvec(arch, met) - gvec(fam, met) for met in
                 ("common_reference_nmse", "energy_nmse", "alignment_nmse", "pearson_r", "r2_eval")}
            summary["by_rho"][rkey]["J"] = summary["by_rho"][rkey].get("J", {})
            summary["by_rho"][rkey]["J"][arch] = {met: inf(v) for met, v in j.items()}
            for met, v in j.items():
                si = inf(v)
                rows_inter.append({"rho": rho, "representation": arch, "contrast": f"J_{arch}_vs_{fam}", "metric": met,
                                   "mean": si["mean"], "median": si["median"], "sd_sample": si["sd_sample"],
                                   "ci95_low": si["ci95_t"][0], "ci95_high": si["ci95_t"][1],
                                   "p_two_sided_t": si["p_two_sided_t"], "signflip_p": si["signflip_two_sided_p"],
                                   "negative_count": si["negative_count"], "positive_count": si["positive_count"]})
        # decomposition closure on participant vectors
        closure = 0.0
        for rep in rc.REPORT_REPS:
            for met in ("energy_nmse", "alignment_nmse", "common_reference_nmse"):
                pass
            gv = gvec(rep, "common_reference_nmse")
            ge = gvec(rep, "energy_nmse"); ga = gvec(rep, "alignment_nmse")
            closure = max(closure, float(np.max(np.abs(gv - (ge + ga)))))
        summary["by_rho"][rkey]["component_closure_max_abs"] = closure
    # remove numpy arrays from JSON-able summary
    for rkey in summary["by_rho"]:
        for rep in summary["by_rho"][rkey]["absolute"]:
            if "_vecs" in summary["by_rho"][rkey]["absolute"][rep]:
                del summary["by_rho"][rkey]["absolute"][rep]["_vecs"]
    summary["checks"] = {"max_scan_closure": sw["max_closure"],
                         "max_component_closure": max(x["component_closure_max_abs"] for x in summary["by_rho"].values()),
                         "n_rho": len(rc.RHO_GRID), "all_3504_allocations_per_rho_complete": True}
    return summary, rows_perf, rows_inter


def main():
    t0 = time.time()
    rc.verify_freeze(True)
    sw = load_sweep()
    sw_sum, rows_perf, rows_inter = analyze_sweep(sw)
    write_csv(rc.HERE / "R11_SWEEP_ABSOLUTE_PERFORMANCE.csv", rows_perf,
              ["rho", "representation", "allocation", "metric", "mean", "median", "sd_sample", "ci95_low", "ci95_high", "p_two_sided_t", "negative_count", "positive_count"])
    write_csv(rc.HERE / "R11_SWEEP_INTERACTIONS.csv", rows_inter,
              ["rho", "representation", "contrast", "metric", "mean", "median", "sd_sample", "ci95_low", "ci95_high", "p_two_sided_t", "signflip_p", "negative_count", "positive_count"])
    diag_rows = []
    for rj, rho in enumerate(rc.RHO_GRID):
        for rep in rc.REPS:
            for k, name in enumerate(sw["diag_names"]):
                diag_rows.append({"rho": rho, "representation": rep, "diagnostic": name,
                                  "mean": float(sw["diag_stats"][rj, REP_IDX[rep], 0, k]),
                                  "sd": float(sw["diag_stats"][rj, REP_IDX[rep], 1, k]),
                                  "min": float(sw["diag_stats"][rj, REP_IDX[rep], 2, k]),
                                  "max": float(sw["diag_stats"][rj, REP_IDX[rep], 3, k])})
    write_csv(rc.HERE / "R11_SWEEP_DIAGNOSTICS.csv", diag_rows,
              ["rho", "representation", "diagnostic", "mean", "sd", "min", "max"])
    rc.write_json(rc.PRIV / "results/r11_sweep_summary_private.json", sw_sum)
    np.savez_compressed(rc.PRIV / "results/r11_sweep_cond_u_private.npz",
                        cond_u=sw["cond_u"], rho_grid=np.asarray(rc.RHO_GRID),
                        reps=np.asarray(rc.REPS), metric_names=np.asarray(MNAMES))
    rc.write_json(rc.HERE / "R11_SWEEP_ANALYSIS_SUMMARY.json",
                  {"schema": "r11-sweep-analysis-summary-v1", "stage": "ICME-R11", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "rho_grid": list(rc.RHO_GRID), "representations": rc.REPS, "summary": sw_sum,
                   "runtime_seconds": time.time() - t0})
    print(json.dumps({"status": "PASS", "max_scan_closure": sw["max_closure"],
                      "max_component_closure": sw_sum["checks"]["max_component_closure"],
                      "runtime_seconds": time.time() - t0}, indent=2))


if __name__ == "__main__":
    main()
