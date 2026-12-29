#!/usr/bin/env python3
"""ICME-R12I Tasks 1–3 complete analysis from verified 36-metric float64 arrays.

Strictly separates:
  - Primary test draws (D=500): usefulness (N3/N6/N9/pooled/endpoints/all_three)
    and finite-draw reversal rates.
  - Independent reference draws (D=200): expected-risk reversals, preferred
    labels, best-vs-runner-up margins, bootstrap stability, regret.
  - Test-only sensitivity grids (D=100): descriptive only, no reference claims.

Reads verified per_draw_36_{primary,reference}_{C1,F1}.npz (SHA-256 + schema
verified). Never mutates historical R12H or 0B audit outputs.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import pathlib
import sys
import time
from typing import Any

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
R12H_DIR = WT / "pilot/transfer/icme_r12h"
R12H_PRIV = pathlib.Path(os.environ.get("ICME_R12H_PRIVATE_ROOT", str(WT.parent / "runs/icme-r12h-internal")))
PRIV_R12I = WT.parent / "runs/icme-r12i-internal"

for d in (R12H_DIR,):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import r12h_common as rc  # noqa: E402

SCHEMA = "icme-r12i-f64-36metrics-v1"
Z95 = rc.USEFULNESS_CI_Z
LABELS = rc.ALLOC_LABELS
BOOT_REPS = rc.REF_BOOT_REPS
BOOT_SEED = rc.BOOT_SEED


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _seed63(s: str) -> int:
    return int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:8], "big") & ((1 << 63) - 1)


def _boot_ci(diff: np.ndarray, key: str) -> tuple[float, float, float]:
    diff = np.asarray(diff, dtype=np.float64)
    D = diff.shape[0]
    rng = np.random.default_rng(_seed63(f"r12h-boot|{BOOT_SEED}|{key}"))
    idx = rng.integers(0, D, size=(BOOT_REPS, D))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def _mean_se_ci(x: np.ndarray) -> tuple[float, float, float, float]:
    x = np.asarray(x, dtype=np.float64)
    mu = float(x.mean())
    se = float(x.std(ddof=1) / math.sqrt(float(x.shape[0]))) if x.shape[0] > 1 else 0.0
    return mu, se, mu - Z95 * se, mu + Z95 * se


def _write_csv(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _load_36_verified(grid: str, rep: str) -> dict[str, Any]:
    npz_p = PRIV_R12I / f"per_draw_36_{grid}_{rep}.npz"
    prov_p = PRIV_R12I / f"per_draw_36_{grid}_{rep}.provenance.json"
    if not (npz_p.is_file() and prov_p.is_file()):
        raise RuntimeError(f"missing verified 36-metric artifact for {grid}/{rep}")
    prov = json.loads(prov_p.read_text(encoding="utf-8"))
    if prov.get("schema") != SCHEMA or _sha256_file(npz_p) != prov.get("sha256"):
        raise RuntimeError(f"provenance mismatch for {grid}/{rep}")
    with np.load(npz_p, allow_pickle=True) as z:
        out = {
            "conditions": [str(x) for x in z["conditions"].tolist()],
            "arms": [str(x) for x in z["arms"].tolist()],
            "metrics": [str(x) for x in z["metrics"].tolist()],
            "max_closure": float(z["max_closure"]),
        }
        for lab in LABELS:
            out[lab] = np.asarray(z[f"label_{lab}"], dtype=np.float64)
    return out


def _transition(before: bool, after: bool) -> str:
    if before and after:
        return "persists"
    if before and not after:
        return "disappears"
    if not before and after:
        return "emerges"
    return "absent"


def main() -> int:
    t0 = time.time()
    data = {}
    for grid in ("primary", "reference"):
        for rep in ("C1", "F1"):
            data[(grid, rep)] = _load_36_verified(grid, rep)

    mi = {k: i for i, k in enumerate(data[("primary", "C1")]["metrics"])}
    conds = list(rc.PRIMARY_COND_NAMES)
    arms = list(rc.ARMS)

    # =========================================================================
    # TASK 1: Allocation-specific usefulness across orig, offset, and pc
    # =========================================================================
    INTERV_KEYS = {
        "orig": ("improvement_zero", "improvement_trainmean", "pearson_r", "r2_eval", "nmse"),
        "offset": ("improvement_zero_offset", "improvement_trainmean_offset", "pearson_r", "r2_eval_offset", "nmse_offset"),
        "pc": ("improvement_zero_pc", "improvement_trainmean_pc", "pearson_r", "r2_eval_pc", "nmse_pc"),
    }

    t1_rows = []
    useful_arm = {}  # (mode, rep, cond, arm, scope) -> bool
    crit_arm = {}    # (mode, rep, cond, arm) -> dict of pooled criteria

    for mode, (k_iz, k_it, k_r, k_r2, k_nm) in INTERV_KEYS.items():
        for rep in ("C1", "F1"):
            d = data[("primary", rep)]
            pooled = np.mean(np.stack([d[l] for l in LABELS], axis=0), axis=0)
            D = pooled.shape[1]
            for ci, cname in enumerate(conds):
                cinfo = rc.COND_BY_NAME[cname]
                for ai, arm in enumerate(arms):
                    def _eval_scope(arr):
                        iz_mu, iz_se, iz_lo, iz_hi = _mean_se_ci(arr[ci, :, ai, mi[k_iz]])
                        it_mu, it_se, it_lo, it_hi = _mean_se_ci(arr[ci, :, ai, mi[k_it]])
                        r_mu, _, _, _ = _mean_se_ci(arr[ci, :, ai, mi[k_r]])
                        r2_mu, _, _, _ = _mean_se_ci(arr[ci, :, ai, mi[k_r2]])
                        nm_mu, _, _, _ = _mean_se_ci(arr[ci, :, ai, mi[k_nm]])
                        c1 = iz_lo > 0.0
                        c2 = it_lo > 0.0
                        c3 = r_mu > 0.0
                        c4 = r2_mu > 0.0
                        return {
                            "useful": bool(c1 and c2 and c3 and c4),
                            "iz_mean": iz_mu, "iz_ci_low": iz_lo, "iz_pass": int(c1),
                            "it_mean": it_mu, "it_ci_low": it_lo, "it_pass": int(c2),
                            "r_mean": r_mu, "r_pass": int(c3),
                            "r2_mean": r2_mu, "r2_pass": int(c4),
                            "nmse_mean": nm_mu,
                        }

                    res_p = _eval_scope(pooled)
                    res_3 = _eval_scope(d["N3"])
                    res_6 = _eval_scope(d["N6"])
                    res_9 = _eval_scope(d["N9"])
                    u_both = bool(res_3["useful"] and res_9["useful"])
                    u_all3 = bool(res_3["useful"] and res_6["useful"] and res_9["useful"])
                    useful_arm[(mode, rep, cname, arm, "pooled")] = res_p["useful"]
                    useful_arm[(mode, rep, cname, arm, "N3")] = res_3["useful"]
                    useful_arm[(mode, rep, cname, arm, "N6")] = res_6["useful"]
                    useful_arm[(mode, rep, cname, arm, "N9")] = res_9["useful"]
                    useful_arm[(mode, rep, cname, arm, "both_endpoints")] = u_both
                    useful_arm[(mode, rep, cname, arm, "all_three")] = u_all3
                    crit_arm[(mode, rep, cname, arm)] = res_p

                    t1_rows.append({
                        "mode": mode, "rep": rep, "condition": cname,
                        "teacher": cinfo["teacher"] if cinfo["teacher"] is not None else "null",
                        "snr_stratum": cinfo["snr_stratum"], "arm": arm, "n_draws": D,
                        "useful_N3": int(res_3["useful"]),
                        "useful_N6": int(res_6["useful"]),
                        "useful_N9": int(res_9["useful"]),
                        "useful_pooled": int(res_p["useful"]),
                        "useful_both_endpoints": int(u_both),
                        "useful_all_three": int(u_all3),
                        "pooled_iz_mean": res_p["iz_mean"], "pooled_iz_ci_low": res_p["iz_ci_low"], "pooled_iz_pass": res_p["iz_pass"],
                        "pooled_it_mean": res_p["it_mean"], "pooled_it_ci_low": res_p["it_ci_low"], "pooled_it_pass": res_p["it_pass"],
                        "pooled_r_mean": res_p["r_mean"], "pooled_r_pass": res_p["r_pass"],
                        "pooled_r2_mean": res_p["r2_mean"], "pooled_r2_pass": res_p["r2_pass"],
                        "pooled_nmse_mean": res_p["nmse_mean"],
                    })

    _write_csv(HERE / "R12I_T1_USEFULNESS_BY_ALLOC.csv", t1_rows)

    # Summarize counts by mode & scope
    t1_summary = {}
    for mode in ("orig", "offset", "pc"):
        t1_summary[mode] = {}
        for scope in ("N3", "N6", "N9", "pooled", "both_endpoints", "all_three"):
            t1_summary[mode][scope] = int(sum(
                1 for rep in ("C1", "F1") for c in conds for a in arms if useful_arm[(mode, rep, c, a, scope)]
            ))
        t1_summary[mode]["pair_pooled"] = int(sum(
            1 for rep in ("C1", "F1") for c in conds for a, b in rc.READOUT_PAIRS
            if useful_arm[(mode, rep, c, a, "pooled")] and useful_arm[(mode, rep, c, b, "pooled")]
        ))
        t1_summary[mode]["pair_both_endpoints"] = int(sum(
            1 for rep in ("C1", "F1") for c in conds for a, b in rc.READOUT_PAIRS
            if useful_arm[(mode, rep, c, a, "both_endpoints")] and useful_arm[(mode, rep, c, b, "both_endpoints")]
        ))
        t1_summary[mode]["pair_all_three"] = int(sum(
            1 for rep in ("C1", "F1") for c in conds for a, b in rc.READOUT_PAIRS
            if useful_arm[(mode, rep, c, a, "all_three")] and useful_arm[(mode, rep, c, b, "all_three")]
        ))

    # Audit ALL newly useful prediction-centered (pc) pairs (should be 14!)
    newly_useful_14 = []
    for rep in ("C1", "F1"):
        for cname in conds:
            for a, b in rc.READOUT_PAIRS:
                u_orig = useful_arm[("orig", rep, cname, a, "pooled")] and useful_arm[("orig", rep, cname, b, "pooled")]
                u_pc = useful_arm[("pc", rep, cname, a, "pooled")] and useful_arm[("pc", rep, cname, b, "pooled")]
                u_off = useful_arm[("offset", rep, cname, a, "pooled")] and useful_arm[("offset", rep, cname, b, "pooled")]
                if (not u_orig) and u_pc:
                    changed = []
                    for tag, arm in (("a", a), ("b", b)):
                        co = crit_arm[("orig", rep, cname, arm)]
                        cp = crit_arm[("pc", rep, cname, arm)]
                        for k in ("iz_pass", "it_pass", "r_pass", "r2_pass"):
                            if co[k] != cp[k]:
                                changed.append(f"{tag}:{k}({co[k]}->{cp[k]})")
                    newly_useful_14.append({
                        "rep": rep, "condition": cname, "arm_a": a, "arm_b": b,
                        "useful_orig_pair": int(u_orig),
                        "useful_offset_pair": int(u_off),
                        "useful_pc_pair": int(u_pc),
                        "useful_offset_both_endpoints": int(useful_arm[("offset", rep, cname, a, "both_endpoints")] and useful_arm[("offset", rep, cname, b, "both_endpoints")]),
                        "useful_offset_all_three": int(useful_arm[("offset", rep, cname, a, "all_three")] and useful_arm[("offset", rep, cname, b, "all_three")]),
                        "criteria_changed_orig_to_pc": ";".join(changed),
                        "a_orig_r2": crit_arm[("orig", rep, cname, a)]["r2_mean"],
                        "a_pc_r2": crit_arm[("pc", rep, cname, a)]["r2_mean"],
                        "a_off_r2": crit_arm[("offset", rep, cname, a)]["r2_mean"],
                        "b_orig_r2": crit_arm[("orig", rep, cname, b)]["r2_mean"],
                        "b_pc_r2": crit_arm[("pc", rep, cname, b)]["r2_mean"],
                        "b_off_r2": crit_arm[("offset", rep, cname, b)]["r2_mean"],
                    })
    _write_csv(HERE / "R12I_T1_NEWLY_USEFUL_14_AUDIT.csv", newly_useful_14)

    # =========================================================================
    # TASK 2: Exact mechanism decomposition (G, I, D_interaction, readout diffs)
    # =========================================================================
    COMPS = (
        "nmse", "energy_nmse", "alignment_nmse",
        "mean_energy", "temp_energy", "mean_align", "temp_align",
        "ybar_train_sq", "feat_offset_sq", "ybar_feat_offset_cross",
        "mean_align_ybar", "mean_align_feat_offset",
        "nmse_offset", "nmse_pc", "offset_minus_pc_shift",
    )

    t2_rows = []
    t2_dint_rows = []
    max_G_me_cl = 0.0
    max_G_ma_cl = 0.0
    max_G_tot_cl = 0.0
    max_I_tot_cl = 0.0
    max_Dint_tot_cl = 0.0
    max_cross_rep_shift = 0.0
    max_cross_arm_shift = 0.0

    for grid in ("primary", "reference"):
        d_c1 = data[(grid, "C1")]
        d_f1 = data[(grid, "F1")]
        for ci, cname in enumerate(conds):
            cinfo = rc.COND_BY_NAME[cname]
            tch = cinfo["teacher"] if cinfo["teacher"] is not None else "null"
            for ai, arm in enumerate(arms):
                # Per-rep G = N3 - N9 decomposition
                for rep, dsr in (("C1", d_c1), ("F1", d_f1)):
                    g = {k: dsr["N3"][ci, :, ai, mi[k]] - dsr["N9"][ci, :, ai, mi[k]] for k in COMPS}
                    row = {"grid": grid, "level": "G", "rep": rep, "condition": cname, "teacher": tch,
                           "snr_stratum": cinfo["snr_stratum"], "arm": arm, "n_draws": dsr["N3"].shape[1]}
                    for k in COMPS:
                        mu, se, lo, hi = _mean_se_ci(g[k])
                        row[f"{k}_mean"] = mu
                        row[f"{k}_se"] = se
                    # Check closures
                    cl_me = abs(row["mean_energy_mean"] - (row["ybar_train_sq_mean"] + row["feat_offset_sq_mean"] + row["ybar_feat_offset_cross_mean"]))
                    cl_ma = abs(row["mean_align_mean"] - (row["mean_align_ybar_mean"] + row["mean_align_feat_offset_mean"]))
                    cl_tot = abs(row["nmse_mean"] - (row["mean_energy_mean"] + row["temp_energy_mean"] + row["mean_align_mean"] + row["temp_align_mean"]))
                    max_G_me_cl = max(max_G_me_cl, cl_me)
                    max_G_ma_cl = max(max_G_ma_cl, cl_ma)
                    max_G_tot_cl = max(max_G_tot_cl, cl_tot)
                    t2_rows.append(row)

                # Representation interaction I = G_F1 - G_C1
                iv = {
                    k: (d_f1["N3"][ci, :, ai, mi[k]] - d_f1["N9"][ci, :, ai, mi[k]])
                     - (d_c1["N3"][ci, :, ai, mi[k]] - d_c1["N9"][ci, :, ai, mi[k]])
                    for k in COMPS
                }
                irow = {"grid": grid, "level": "I_F1_minus_C1", "rep": "F1-C1", "condition": cname, "teacher": tch,
                        "snr_stratum": cinfo["snr_stratum"], "arm": arm, "n_draws": d_c1["N3"].shape[1]}
                for k in COMPS:
                    mu, se, _, _ = _mean_se_ci(iv[k])
                    irow[f"{k}_mean"] = mu
                    irow[f"{k}_se"] = se
                cl_i = abs(irow["nmse_mean"] - (irow["mean_energy_mean"] + irow["temp_energy_mean"] + irow["mean_align_mean"] + irow["temp_align_mean"]))
                max_I_tot_cl = max(max_I_tot_cl, cl_i)
                max_cross_rep_shift = max(max_cross_rep_shift, abs(irow["offset_minus_pc_shift_mean"]))
                t2_rows.append(irow)

            # Readout gain differences G_a - G_b (and cross-arm shift cancellation check!)
            for rep, dsr in (("C1", d_c1), ("F1", d_f1)):
                for a, b in rc.READOUT_PAIRS:
                    ia, ib = arms.index(a), arms.index(b)
                    dv = {
                        k: (dsr["N3"][ci, :, ia, mi[k]] - dsr["N9"][ci, :, ia, mi[k]])
                         - (dsr["N3"][ci, :, ib, mi[k]] - dsr["N9"][ci, :, ib, mi[k]])
                        for k in COMPS
                    }
                    max_cross_arm_shift = max(max_cross_arm_shift, float(np.max(np.abs(dv["offset_minus_pc_shift"]))))
                    drow = {"grid": grid, "level": f"Gdiff_{a}_minus_{b}", "rep": rep, "condition": cname, "teacher": tch,
                            "snr_stratum": cinfo["snr_stratum"], "arm": f"{a}-{b}", "n_draws": dsr["N3"].shape[1]}
                    for k in COMPS:
                        mu, se, _, _ = _mean_se_ci(dv[k])
                        drow[f"{k}_mean"] = mu
                        drow[f"{k}_se"] = se
                    t2_rows.append(drow)

            # Original D_interaction = (G_F1,A - G_C1,A) - (G_F1,C - G_C1,C)
            ia, ic = arms.index("A"), arms.index("C_rho0.01")
            dint = {
                k: ((d_f1["N3"][ci, :, ia, mi[k]] - d_f1["N9"][ci, :, ia, mi[k]])
                    - (d_c1["N3"][ci, :, ia, mi[k]] - d_c1["N9"][ci, :, ia, mi[k]]))
                 - ((d_f1["N3"][ci, :, ic, mi[k]] - d_f1["N9"][ci, :, ic, mi[k]])
                    - (d_c1["N3"][ci, :, ic, mi[k]] - d_c1["N9"][ci, :, ic, mi[k]]))
                for k in COMPS
            }
            dirow = {"grid": grid, "condition": cname, "teacher": tch, "snr_stratum": cinfo["snr_stratum"],
                     "n_draws": d_c1["N3"].shape[1]}
            for k in COMPS:
                mu, se, lo, hi = _mean_se_ci(dint[k])
                dirow[f"{k}_mean"] = mu
                dirow[f"{k}_se"] = se
                dirow[f"{k}_ci95_low"] = lo
                dirow[f"{k}_ci95_high"] = hi
            cl_di = abs(dirow["nmse_mean"] - (dirow["mean_energy_mean"] + dirow["temp_energy_mean"] + dirow["mean_align_mean"] + dirow["temp_align_mean"]))
            max_Dint_tot_cl = max(max_Dint_tot_cl, cl_di)
            t2_dint_rows.append(dirow)

    _write_csv(HERE / "R12I_T2_MECHANISM_DECOMP.csv", t2_rows)
    _write_csv(HERE / "R12I_T2_D_INTERACTION.csv", t2_dint_rows)

    t2_closure = {
        "max_G_mean_energy_sub_closure": max_G_me_cl,
        "max_G_mean_align_sub_closure": max_G_ma_cl,
        "max_G_total_closure": max_G_tot_cl,
        "max_I_total_closure": max_I_tot_cl,
        "max_D_interaction_total_closure": max_Dint_tot_cl,
        "max_cross_rep_offset_shift_diff": max_cross_rep_shift,
        "max_cross_arm_offset_shift_diff": max_cross_arm_shift,
        "note": "Exact float64 decomposition; legacy repaired_v2 per_draw base contributes ~1e-8 to 1.8e-7 closure floor.",
    }
    (HERE / "R12I_T2_CLOSURE_SUMMARY.json").write_text(json.dumps(t2_closure, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # =========================================================================
    # TASK 3: Compare orig, offset (P_offset), and pc (P_c) across 120 ref cells
    # =========================================================================
    t3_rows = []
    orig11_rows = []
    trans_summary = {
        "orig_to_offset": {"exp_rev": {}, "pref_disagree": {}, "useful_pair_pooled": {}, "useful_pair_both_ep": {}, "useful_pair_all3": {}},
        "orig_to_pc": {"exp_rev": {}, "pref_disagree": {}, "useful_pair_pooled": {}, "useful_pair_both_ep": {}, "useful_pair_all3": {}},
        "mechanism_classification_orig11": {},
    }

    def _inc(d, k):
        d[k] = d.get(k, 0) + 1

    for rep in ("C1", "F1"):
        dr = data[("reference", rep)]
        dt = data[("primary", rep)]
        D_ref = dr["N3"].shape[1]
        for ci, cname in enumerate(conds):
            cinfo = rc.COND_BY_NAME[cname]
            tch = cinfo["teacher"] if cinfo["teacher"] is not None else "null"
            for a, b in rc.READOUT_PAIRS:
                ia, ib = arms.index(a), arms.index(b)

                row: dict[str, Any] = {
                    "rep": rep, "condition": cname, "teacher": tch,
                    "snr_stratum": cinfo["snr_stratum"], "arm_a": a, "arm_b": b,
                }
                mode_info = {}
                for mode, (_, _, _, _, k_nm) in INTERV_KEYS.items():
                    ga = dr["N3"][ci, :, ia, mi[k_nm]] - dr["N9"][ci, :, ia, mi[k_nm]]
                    gb = dr["N3"][ci, :, ib, mi[k_nm]] - dr["N9"][ci, :, ib, mi[k_nm]]
                    _, lo, hi = _boot_ci(ga - gb, f"reference|{mode}|{rep}|{cname}|{a}|{b}")
                    # Use exact frozen seed string for orig!
                    if mode == "orig":
                        _, lo, hi = _boot_ci(ga - gb, f"reference|{rep}|{cname}|{a}|{b}")
                    exp_rev = bool(np.sign(ga.mean()) != np.sign(gb.mean()) and (lo > 0.0 or hi < 0.0))

                    # Test finite-draw sign reversal rate
                    gta = dt["N3"][ci, :, ia, mi[k_nm]] - dt["N9"][ci, :, ia, mi[k_nm]]
                    gtb = dt["N3"][ci, :, ib, mi[k_nm]] - dt["N9"][ci, :, ib, mi[k_nm]]
                    fin_rev = float(np.mean(np.sign(gta) != np.sign(gtb)))

                    # 3-label preferred labels, margins, bootstrap stability, regret
                    def _arm_pref(arm_idx, seed_tag):
                        xs = {l: dr[l][ci, :, arm_idx, mi[k_nm]] for l in LABELS}
                        ms = {l: float(xs[l].mean()) for l in LABELS}
                        ord_l = sorted(ms.items(), key=lambda kv: (kv[1], kv[0]))
                        best_l, best_v = ord_l[0]
                        sec_v = ord_l[1][1]
                        rng = np.random.default_rng(_seed63(f"r12i-pref|{BOOT_SEED}|{seed_tag}"))
                        idx = rng.integers(0, D_ref, size=(BOOT_REPS, D_ref))
                        bstack = np.stack([xs[l][idx].mean(axis=1) for l in LABELS], axis=1)
                        bpref = np.argmin(bstack, axis=1)
                        stab = float(np.mean(bpref == LABELS.index(best_l)))
                        return best_l, ms, float(sec_v - best_v), stab

                    pa, ma, marg_a, stab_a = _arm_pref(ia, f"{mode}|{rep}|{cname}|{a}")
                    pb, mb, marg_b, stab_b = _arm_pref(ib, f"{mode}|{rep}|{cname}|{b}")
                    pref_mis = (pa != pb)
                    mina, maxa = min(ma.values()), max(ma.values())
                    minb, maxb = min(mb.values()), max(mb.values())
                    rab = mb[pa] - minb
                    rba = ma[pb] - mina
                    rel_ab = rab / (maxb - minb) if (maxb - minb) > 0 else 0.0
                    rel_ba = rba / (maxa - mina) if (maxa - mina) > 0 else 0.0

                    u_pool = useful_arm[(mode, rep, cname, a, "pooled")] and useful_arm[(mode, rep, cname, b, "pooled")]
                    u_both = useful_arm[(mode, rep, cname, a, "both_endpoints")] and useful_arm[(mode, rep, cname, b, "both_endpoints")]
                    u_all3 = useful_arm[(mode, rep, cname, a, "all_three")] and useful_arm[(mode, rep, cname, b, "all_three")]

                    mode_info[mode] = {
                        "exp_rev": exp_rev, "pref_mis": pref_mis,
                        "u_pool": u_pool, "u_both": u_both, "u_all3": u_all3,
                    }
                    row.update({
                        f"G_a_{mode}": float(ga.mean()), f"G_b_{mode}": float(gb.mean()),
                        f"boot_ci_low_{mode}": lo, f"boot_ci_high_{mode}": hi,
                        f"exp_rev_{mode}": int(exp_rev), f"test_fin_rev_{mode}": fin_rev,
                        f"pref_a_{mode}": pa, f"pref_b_{mode}": pb, f"pref_mis_{mode}": int(pref_mis),
                        f"margin_a_{mode}": marg_a, f"margin_b_{mode}": marg_b,
                        f"stab_a_{mode}": stab_a, f"stab_b_{mode}": stab_b,
                        f"regret_ab_{mode}": rab, f"regret_ba_{mode}": rba,
                        f"rel_regret_ab_{mode}": rel_ab, f"rel_regret_ba_{mode}": rel_ba,
                        f"useful_pair_pooled_{mode}": int(u_pool),
                        f"useful_pair_both_ep_{mode}": int(u_both),
                        f"useful_pair_all3_{mode}": int(u_all3),
                    })

                orig11 = bool(mode_info["orig"]["exp_rev"] and mode_info["orig"]["u_pool"])
                row["is_original_11"] = int(orig11)
                row["exp_rev_orig_to_offset"] = _transition(mode_info["orig"]["exp_rev"], mode_info["offset"]["exp_rev"])
                row["exp_rev_orig_to_pc"] = _transition(mode_info["orig"]["exp_rev"], mode_info["pc"]["exp_rev"])
                row["pref_dis_orig_to_offset"] = _transition(mode_info["orig"]["pref_mis"], mode_info["offset"]["pref_mis"])
                row["pref_dis_orig_to_pc"] = _transition(mode_info["orig"]["pref_mis"], mode_info["pc"]["pref_mis"])
                row["use_pool_orig_to_offset"] = _transition(mode_info["orig"]["u_pool"], mode_info["offset"]["u_pool"])
                row["use_pool_orig_to_pc"] = _transition(mode_info["orig"]["u_pool"], mode_info["pc"]["u_pool"])

                _inc(trans_summary["orig_to_offset"]["exp_rev"], row["exp_rev_orig_to_offset"])
                _inc(trans_summary["orig_to_offset"]["pref_disagree"], row["pref_dis_orig_to_offset"])
                _inc(trans_summary["orig_to_offset"]["useful_pair_pooled"], row["use_pool_orig_to_offset"])
                _inc(trans_summary["orig_to_offset"]["useful_pair_both_ep"], _transition(mode_info["orig"]["u_both"], mode_info["offset"]["u_both"]))
                _inc(trans_summary["orig_to_offset"]["useful_pair_all3"], _transition(mode_info["orig"]["u_all3"], mode_info["offset"]["u_all3"]))

                _inc(trans_summary["orig_to_pc"]["exp_rev"], row["exp_rev_orig_to_pc"])
                _inc(trans_summary["orig_to_pc"]["pref_disagree"], row["pref_dis_orig_to_pc"])
                _inc(trans_summary["orig_to_pc"]["useful_pair_pooled"], row["use_pool_orig_to_pc"])
                _inc(trans_summary["orig_to_pc"]["useful_pair_both_ep"], _transition(mode_info["orig"]["u_both"], mode_info["pc"]["u_both"]))
                _inc(trans_summary["orig_to_pc"]["useful_pair_all3"], _transition(mode_info["orig"]["u_all3"], mode_info["pc"]["u_all3"]))

                # Also add Gdiff exact mean-offset sub-terms for mechanism attribution
                for k in ("mean_energy", "temp_energy", "mean_align", "temp_align",
                          "ybar_train_sq", "feat_offset_sq", "ybar_feat_offset_cross"):
                    row[f"Gdiff_{k}"] = float(
                        ((dr["N3"][ci, :, ia, mi[k]] - dr["N9"][ci, :, ia, mi[k]])
                         - (dr["N3"][ci, :, ib, mi[k]] - dr["N9"][ci, :, ib, mi[k]])).mean()
                    )

                if orig11:
                    ep_off = mode_info["offset"]["exp_rev"]
                    ep_pc = mode_info["pc"]["exp_rev"]
                    pm_off = mode_info["offset"]["pref_mis"]
                    pm_pc = mode_info["pc"]["pref_mis"]
                    if (not ep_off) and (not pm_off):
                        mcls = "feature_offset_dependent"
                    elif ep_off and ep_pc and pm_off and pm_pc:
                        mcls = "survives_offset_and_prediction_centering"
                    elif ep_off and (not ep_pc):
                        mcls = "survives_offset_only_endpoint_sensitive_to_ybar"
                    elif (not ep_off) and pm_off:
                        mcls = "ambiguous_endpoint_disappears_3label_persists"
                    else:
                        mcls = "mechanistically_ambiguous"
                    row["mechanism_class"] = mcls
                    _inc(trans_summary["mechanism_classification_orig11"], mcls)
                    orig11_rows.append(row)
                else:
                    row["mechanism_class"] = "not_original_11"

                t3_rows.append(row)

    _write_csv(HERE / "R12I_T3_ALL_120_COMPARISON.csv", t3_rows)
    _write_csv(HERE / "R12I_T3_ORIGINAL_11_RECONCILIATION.csv", orig11_rows)

    # Descriptive summary of existing repaired_v2 test-only sensitivity grids (NO independent reference claims!)
    sens_rows = []
    rev_path = R12H_DIR / "R12H_REVERSALS_PREFS.csv"
    with open(rev_path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["grid"] in ("sensitivity_rep", "sensitivity_mechanism"):
                sens_rows.append({
                    "grid": r["grid"], "rep": r["rep"], "condition": r["condition"],
                    "teacher": r["teacher"], "mapping": r["mapping"], "residual": r["residual"],
                    "snr_stratum": r["snr_stratum"], "arm_a": r["arm_a"], "arm_b": r["arm_b"],
                    "n_draws_test_only": r["n_draws"],
                    "G_a_test_mean": r["G_a_mean"], "G_b_test_mean": r["G_b_mean"],
                    "finite_sign_rev_rate_test": r["sign_reversal_rate"],
                    "pref_a_test": r["preferred_label_a"], "pref_b_test": r["preferred_label_b"],
                    "independent_reference_status": "TEST_ONLY_NO_INDEPENDENT_REFERENCE_CLAIM",
                })
    _write_csv(HERE / "R12I_T3_SENSITIVITY_DESCRIPTIVE.csv", sens_rows)

    summary = {
        "schema": "icme-r12i-tasks123-summary-v1",
        "created_utc": rc.now_utc(),
        "wall_s": float(time.time() - t0),
        "task1_usefulness_counts": t1_summary,
        "task1_newly_useful_pc_pairs_count": len(newly_useful_14),
        "task2_closure": t2_closure,
        "task3_transitions_all_120": trans_summary,
        "task3_sensitivity_descriptive_rows": len(sens_rows),
        "task3_n_reference_exp_rev": {
            "orig": int(sum(r["exp_rev_orig"] for r in t3_rows)),
            "offset": int(sum(r["exp_rev_offset"] for r in t3_rows)),
            "pc": int(sum(r["exp_rev_pc"] for r in t3_rows)),
        },
        "task3_n_reference_pref_mismatch": {
            "orig": int(sum(r["pref_mis_orig"] for r in t3_rows)),
            "offset": int(sum(r["pref_mis_offset"] for r in t3_rows)),
            "pc": int(sum(r["pref_mis_pc"] for r in t3_rows)),
        },
        "task3_n_useful_exp_rev_pooled": {
            "orig": int(sum(1 for r in t3_rows if r["exp_rev_orig"] and r["useful_pair_pooled_orig"])),
            "offset": int(sum(1 for r in t3_rows if r["exp_rev_offset"] and r["useful_pair_pooled_offset"])),
            "pc": int(sum(1 for r in t3_rows if r["exp_rev_pc"] and r["useful_pair_pooled_pc"])),
        },
        "interpretation_note": (
            "Descriptive signed component attributions only; no causal percentage claims. "
            "Sensitivity grids are test-only (D=100) with no independent reference claims. "
            "Conditional MC uncertainty given frozen feature geometry and manifests."
        ),
    }
    (HERE / "R12I_T3_SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[r12i-analyze] done in {summary['wall_s']:.1f}s")
    print("  T1 newly useful pc pairs:", len(newly_useful_14))
    print("  T3 exp_rev counts:", summary["task3_n_reference_exp_rev"])
    print("  T3 pref_mis counts:", summary["task3_n_reference_pref_mismatch"])
    print("  T3 useful exp_rev (pooled):", summary["task3_n_useful_exp_rev_pooled"])
    print("  T3 orig11 mechanism class:", trans_summary["mechanism_classification_orig11"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
