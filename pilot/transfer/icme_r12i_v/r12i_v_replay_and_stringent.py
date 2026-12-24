#!/usr/bin/env python3
"""ICME-R12I-V Tasks 2–4: Independent 120-cell replay, stringent usefulness,
practical significance, paired identical-index bootstrap sensitivity, and
mechanism / D_interaction / projected-offset curvature heterogeneity audit.

Does NOT import any production analysis or classification helpers.
Reads verified private per_draw_36_{primary,reference}_{C1,F1}.npz directly.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import pathlib
import sys
import time
from typing import Any

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
R12I_DIR = WT / "pilot/transfer/icme_r12i"
R12H_DIR = WT / "pilot/transfer/icme_r12h"
PRIV_R12I = WT.parent / "runs/icme-r12i-internal"

SCHEMA = "icme-r12i-f64-36metrics-v1"
Z95 = 1.959963984540054
LABELS = ("N3", "N6", "N9")
BOOT_REPS = 2000
BOOT_SEED = 20261225
READOUT_PAIRS = (
    ("A", "C_rho0.01"),
    ("A", "fixed_norm100"),
    ("A", "CV_1SE"),
    ("C_rho0.01", "fixed_norm100"),
    ("C_rho0.01", "CV_1SE"),
    ("fixed_norm100", "CV_1SE"),
)


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _seed63(s: str) -> int:
    return int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:8], "big") & ((1 << 63) - 1)


def _load_36(grid: str, rep: str) -> dict[str, Any]:
    npz_p = PRIV_R12I / f"per_draw_36_{grid}_{rep}.npz"
    prov_p = PRIV_R12I / f"per_draw_36_{grid}_{rep}.provenance.json"
    prov = json.loads(prov_p.read_text(encoding="utf-8"))
    if prov.get("schema") != SCHEMA or _sha256(npz_p) != prov.get("sha256"):
        raise RuntimeError(f"provenance check failed for {grid}/{rep}")
    with np.load(npz_p, allow_pickle=True) as z:
        out = {
            "conditions": [str(x) for x in z["conditions"].tolist()],
            "arms": [str(x) for x in z["arms"].tolist()],
            "metrics": [str(x) for x in z["metrics"].tolist()],
        }
        for lab in LABELS:
            out[lab] = np.asarray(z[f"label_{lab}"], dtype=np.float64)
    return out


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


def _mean_se_ci(x: np.ndarray) -> tuple[float, float, float, float]:
    mu = float(np.mean(x))
    se = float(np.std(x, ddof=1) / math.sqrt(float(x.shape[0])))
    return mu, se, mu - Z95 * se, mu + Z95 * se


def _boot_with_idx(diff: np.ndarray, idx: np.ndarray) -> tuple[float, float, float]:
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def main() -> int:
    t0 = time.time()
    cfg = json.loads((R12H_DIR / "R12H_FROZEN_CONFIG.json").read_text(encoding="utf-8"))
    cond_meta = {c["name"]: c for c in cfg["conditions"]}

    data = {}
    for grid in ("primary", "reference"):
        for rep in ("C1", "F1"):
            data[(grid, rep)] = _load_36(grid, rep)

    conds = data[("primary", "C1")]["conditions"]
    arms = data[("primary", "C1")]["arms"]
    metrics = data[("primary", "C1")]["metrics"]
    mi = {k: i for i, k in enumerate(metrics)}

    MODES = {
        "orig": ("improvement_zero", "improvement_trainmean", "pearson_r", "r2_eval", "nmse"),
        "offset": ("improvement_zero_offset", "improvement_trainmean_offset", "pearson_r", "r2_eval_offset", "nmse_offset"),
        "pc": ("improvement_zero_pc", "improvement_trainmean_pc", "pearson_r", "r2_eval_pc", "nmse_pc"),
    }

    # Independent usefulness computation (per-allocation N3/N6/N9, pooled, stringent all3)
    use = {}
    use_detail = {}
    for mode, (k_iz, k_it, k_r, k_r2, k_nm) in MODES.items():
        for rep in ("C1", "F1"):
            d = data[("primary", rep)]
            pooled = np.mean(np.stack([d[l] for l in LABELS], axis=0), axis=0)
            for ci, cname in enumerate(conds):
                for ai, arm in enumerate(arms):
                    def _chk(arr):
                        iz_mu, iz_se, iz_lo, _ = _mean_se_ci(arr[ci, :, ai, mi[k_iz]])
                        it_mu, it_se, it_lo, _ = _mean_se_ci(arr[ci, :, ai, mi[k_it]])
                        r_mu, r_se, r_lo, r_hi = _mean_se_ci(arr[ci, :, ai, mi[k_r]])
                        r2_mu, r2_se, r2_lo, r2_hi = _mean_se_ci(arr[ci, :, ai, mi[k_r2]])
                        ok = bool(iz_lo > 0.0 and it_lo > 0.0 and r_mu > 0.0 and r2_mu > 0.0)
                        return {
                            "ok": ok, "iz_mu": iz_mu, "iz_lo": iz_lo, "it_mu": it_mu, "it_lo": it_lo,
                            "r_mu": r_mu, "r_se": r_se, "r_lo": r_lo, "r_hi": r_hi,
                            "r2_mu": r2_mu, "r2_se": r2_se, "r2_lo": r2_lo, "r2_hi": r2_hi,
                            "iz_pass": int(iz_lo > 0.0), "it_pass": int(it_lo > 0.0),
                            "r_pass": int(r_mu > 0.0), "r2_pass": int(r2_mu > 0.0),
                        }
                    d3, d6, d9, dp = _chk(d["N3"]), _chk(d["N6"]), _chk(d["N9"]), _chk(pooled)
                    use[(mode, rep, cname, arm, "N3")] = d3["ok"]
                    use[(mode, rep, cname, arm, "N6")] = d6["ok"]
                    use[(mode, rep, cname, arm, "N9")] = d9["ok"]
                    use[(mode, rep, cname, arm, "pooled")] = dp["ok"]
                    use[(mode, rep, cname, arm, "stringent")] = bool(d3["ok"] and d6["ok"] and d9["ok"])
                    use_detail[(mode, rep, cname, arm)] = {"N3": d3, "N6": d6, "N9": d9, "pooled": dp}

    # Load published R12I 120-cell table for independent replay comparison
    with open(R12I_DIR / "R12I_T3_ALL_120_COMPARISON.csv", newline="", encoding="utf-8") as fh:
        pub_120 = {(r["rep"], r["condition"], r["arm_a"], r["arm_b"]): r for r in csv.DictReader(fh)}

    replay_mismatches = 0
    max_replay_num_diff = 0.0
    shared_boot_flips = []
    stringent_counts = {m: {"pairs": 0, "reversals": 0, "disagreements": 0} for m in MODES}
    orig6_rows = []
    replay_rows = []

    for rep in ("C1", "F1"):
        dr = data[("reference", rep)]
        dt = data[("primary", rep)]
        D_ref = dr["N3"].shape[1]
        for ci, cname in enumerate(conds):
            cinfo = cond_meta[cname]
            tch = cinfo["teacher"] if cinfo["teacher"] is not None else "null"
            for a, b in READOUT_PAIRS:
                ia, ib = arms.index(a), arms.index(b)
                pub = pub_120[(rep, cname, a, b)]

                # Identical paired bootstrap index array across all 3 interventions (additive sensitivity!)
                rng_shared = np.random.default_rng(_seed63(f"r12h-boot|{BOOT_SEED}|reference|{rep}|{cname}|{a}|{b}"))
                shared_idx = rng_shared.integers(0, D_ref, size=(BOOT_REPS, D_ref))

                mode_res = {}
                for mode, (_, _, _, _, k_nm) in MODES.items():
                    ga = dr["N3"][ci, :, ia, mi[k_nm]] - dr["N9"][ci, :, ia, mi[k_nm]]
                    gb = dr["N3"][ci, :, ib, mi[k_nm]] - dr["N9"][ci, :, ib, mi[k_nm]]
                    diff = ga - gb

                    # Historical seed convention
                    seed_key = f"reference|{rep}|{cname}|{a}|{b}" if mode == "orig" else f"reference|{mode}|{rep}|{cname}|{a}|{b}"
                    idx_hist = np.random.default_rng(_seed63(f"r12h-boot|{BOOT_SEED}|{seed_key}")).integers(0, D_ref, size=(BOOT_REPS, D_ref))
                    _, lo_h, hi_h = _boot_with_idx(diff, idx_hist)
                    exp_rev_h = bool(np.sign(ga.mean()) != np.sign(gb.mean()) and (lo_h > 0.0 or hi_h < 0.0))

                    # Shared identical-index bootstrap sensitivity
                    _, lo_s, hi_s = _boot_with_idx(diff, shared_idx)
                    exp_rev_s = bool(np.sign(ga.mean()) != np.sign(gb.mean()) and (lo_s > 0.0 or hi_s < 0.0))
                    if exp_rev_h != exp_rev_s:
                        shared_boot_flips.append({"rep": rep, "condition": cname, "arm_a": a, "arm_b": b, "mode": mode, "hist": exp_rev_h, "shared": exp_rev_s})

                    # Replay parity against published R12I CSV
                    max_replay_num_diff = max(
                        max_replay_num_diff,
                        abs(float(ga.mean()) - float(pub[f"G_a_{mode}"])),
                        abs(float(gb.mean()) - float(pub[f"G_b_{mode}"])),
                        abs(lo_h - float(pub[f"boot_ci_low_{mode}"])),
                        abs(hi_h - float(pub[f"boot_ci_high_{mode}"])),
                    )
                    if int(exp_rev_h) != int(pub[f"exp_rev_{mode}"]):
                        replay_mismatches += 1

                    # Preferences, margins, stability, regret (absolute, rel_to_baseline_min, rel_to_range)
                    ma = {l: float(dr[l][ci, :, ia, mi[k_nm]].mean()) for l in LABELS}
                    mb = {l: float(dr[l][ci, :, ib, mi[k_nm]].mean()) for l in LABELS}
                    ord_a = sorted(ma.items(), key=lambda kv: (kv[1], kv[0]))
                    ord_b = sorted(mb.items(), key=lambda kv: (kv[1], kv[0]))
                    pa, min_a, sec_a, max_a = ord_a[0][0], ord_a[0][1], ord_a[1][1], ord_a[2][1]
                    pb, min_b, sec_b, max_b = ord_b[0][0], ord_b[0][1], ord_b[1][1], ord_b[2][1]
                    pref_mis = (pa != pb)
                    if int(pref_mis) != int(pub[f"pref_mis_{mode}"]):
                        replay_mismatches += 1

                    rab = mb[pa] - min_b
                    rba = ma[pb] - min_a
                    rel_min_ab = rab / min_b if min_b > 0 else 0.0
                    rel_min_ba = rba / min_a if min_a > 0 else 0.0
                    rel_rng_ab = rab / (max_b - min_b) if (max_b - min_b) > 0 else 0.0
                    rel_rng_ba = rba / (max_a - min_a) if (max_a - min_a) > 0 else 0.0

                    # Preference stability
                    def _stab(arm_idx, best_l, tag):
                        idx_p = np.random.default_rng(_seed63(f"r12i-pref|{BOOT_SEED}|{tag}")).integers(0, D_ref, size=(BOOT_REPS, D_ref))
                        bst = np.stack([dr[l][ci, :, arm_idx, mi[k_nm]][idx_p].mean(axis=1) for l in LABELS], axis=1)
                        return float(np.mean(np.argmin(bst, axis=1) == LABELS.index(best_l)))
                    st_a = _stab(ia, pa, f"{mode}|{rep}|{cname}|{a}")
                    st_b = _stab(ib, pb, f"{mode}|{rep}|{cname}|{b}")

                    u_str = use[(mode, rep, cname, a, "stringent")] and use[(mode, rep, cname, b, "stringent")]
                    if u_str:
                        stringent_counts[mode]["pairs"] += 1
                        if exp_rev_h:
                            stringent_counts[mode]["reversals"] += 1
                        if pref_mis:
                            stringent_counts[mode]["disagreements"] += 1

                    # Test-draw finite reversal rate
                    gta = dt["N3"][ci, :, ia, mi[k_nm]] - dt["N9"][ci, :, ia, mi[k_nm]]
                    gtb = dt["N3"][ci, :, ib, mi[k_nm]] - dt["N9"][ci, :, ib, mi[k_nm]]
                    fin_rev = float(np.mean(np.sign(gta) != np.sign(gtb)))

                    mode_res[mode] = {
                        "ga": float(ga.mean()), "gb": float(gb.mean()),
                        "ga_se": float(ga.std(ddof=1) / math.sqrt(D_ref)),
                        "gb_se": float(gb.std(ddof=1) / math.sqrt(D_ref)),
                        "lo_h": lo_h, "hi_h": hi_h, "lo_s": lo_s, "hi_s": hi_s,
                        "exp_rev": int(exp_rev_h), "exp_rev_shared": int(exp_rev_s),
                        "pa": pa, "pb": pb, "pref_mis": int(pref_mis),
                        "margin_a": float(sec_a - min_a), "margin_b": float(sec_b - min_b),
                        "stab_a": st_a, "stab_b": st_b,
                        "rab": rab, "rba": rba,
                        "rel_min_ab": rel_min_ab, "rel_min_ba": rel_min_ba,
                        "rel_rng_ab": rel_rng_ab, "rel_rng_ba": rel_rng_ba,
                        "u_str": int(u_str), "fin_rev": fin_rev,
                    }

                replay_rows.append({
                    "rep": rep, "condition": cname, "teacher": tch, "snr_stratum": cinfo["snr_stratum"],
                    "arm_a": a, "arm_b": b,
                    **{f"{k}_{m}": v for m, d_m in mode_res.items() for k, v in d_m.items()},
                })

                # Detailed record for the 6 original stringent reversals
                if mode_res["orig"]["u_str"] == 1 and mode_res["orig"]["exp_rev"] == 1:
                    # Signed component contributions for G_a - G_b (reference draws) with paired MC SE/CI
                    comp_stats = {}
                    for ck in ("mean_energy", "temp_energy", "mean_align", "temp_align",
                               "ybar_train_sq", "feat_offset_sq", "ybar_feat_offset_cross"):
                        cv = ((dr["N3"][ci, :, ia, mi[ck]] - dr["N9"][ci, :, ia, mi[ck]])
                              - (dr["N3"][ci, :, ib, mi[ck]] - dr["N9"][ci, :, ib, mi[ck]]))
                        mu, se, lo, hi = _mean_se_ci(cv)
                        comp_stats[f"Gdiff_{ck}_mean"] = mu
                        comp_stats[f"Gdiff_{ck}_se"] = se
                        comp_stats[f"Gdiff_{ck}_ci95_low"] = lo
                        comp_stats[f"Gdiff_{ck}_ci95_high"] = hi
                    surv_off = bool(mode_res["offset"]["exp_rev"] and mode_res["offset"]["pref_mis"])
                    surv_pc = bool(mode_res["pc"]["exp_rev"] and mode_res["pc"]["pref_mis"])
                    if (not mode_res["offset"]["exp_rev"]) and (not mode_res["offset"]["pref_mis"]):
                        mcls = "feature_offset_dependent"
                    elif surv_off and surv_pc:
                        mcls = "temporal_persistence"
                    else:
                        mcls = "ambiguous"
                    orig6_rows.append({
                        "rep": rep, "condition": cname, "teacher": tch, "snr_stratum": cinfo["snr_stratum"],
                        "arm_a": a, "arm_b": b, "mechanism_class": mcls,
                        **{f"{k}_{m}": v for m, d_m in mode_res.items() for k, v in d_m.items()},
                        **comp_stats,
                    })

    _write_csv(HERE / "R12I_V_120_CELL_REPLAY.csv", replay_rows)
    _write_csv(HERE / "R12I_V_ORIGINAL_6_STRINGENT_REVERSALS.csv", orig6_rows)

    # Distinct teacher x rep x SNR settings in original 6 stringent reversals
    distinct_settings_6 = sorted({(r["teacher"], r["rep"], r["snr_stratum"]) for r in orig6_rows})

    # Explicitly inspect common_balanced strong F1: A vs C_rho0.01 and A vs fixed_norm100
    cb_inspect = []
    cb_cond = "common_balanced|shared|correlated|strong"
    for arm in ("A", "C_rho0.01", "fixed_norm100"):
        for mode in ("orig", "offset", "pc"):
            det = use_detail[(mode, "F1", cb_cond, arm)]
            for lab in ("N3", "N6", "N9", "pooled"):
                x = det[lab]
                failed = [k for k in ("iz_pass", "it_pass", "r_pass", "r2_pass") if x[k] == 0]
                cb_inspect.append({
                    "mode": mode, "rep": "F1", "condition": cb_cond, "arm": arm, "alloc": lab,
                    "useful": int(x["ok"]), "failed_criteria": ";".join(failed) if failed else "none",
                    "iz_mean": x["iz_mu"], "iz_ci_low": x["iz_lo"],
                    "it_mean": x["it_mu"], "it_ci_low": x["it_lo"],
                    "r_mean": x["r_mu"], "r_ci95_low": x["r_lo"], "r_ci95_high": x["r_hi"],
                    "r2_mean": x["r2_mu"], "r2_se": x["r2_se"], "r2_ci95_low": x["r2_lo"], "r2_ci95_high": x["r2_hi"],
                })
    _write_csv(HERE / "R12I_V_CB_STRONG_F1_AUDIT.csv", cb_inspect)

    # Task 4: D_interaction & projected-offset curvature sign heterogeneity across teachers (reference draws)
    dint_rows = []
    ia_idx, ic_idx = arms.index("A"), arms.index("C_rho0.01")
    d_c1, d_f1 = data[("reference", "C1")], data[("reference", "F1")]
    for ci, cname in enumerate(conds):
        cinfo = cond_meta[cname]
        tch = cinfo["teacher"] if cinfo["teacher"] is not None else "null"
        def _dint(key):
            return ((d_f1["N3"][ci, :, ia_idx, mi[key]] - d_f1["N9"][ci, :, ia_idx, mi[key]])
                    - (d_c1["N3"][ci, :, ia_idx, mi[key]] - d_c1["N9"][ci, :, ia_idx, mi[key]])) \
                 - ((d_f1["N3"][ci, :, ic_idx, mi[key]] - d_f1["N9"][ci, :, ic_idx, mi[key]])
                    - (d_c1["N3"][ci, :, ic_idx, mi[key]] - d_c1["N9"][ci, :, ic_idx, mi[key]]))
        dn = _dint("nmse")
        dfo = _dint("feat_offset_sq")
        dte = _dint("temp_energy")
        dta = _dint("temp_align")
        mu_n, se_n, lo_n, hi_n = _mean_se_ci(dn)
        mu_fo, se_fo, lo_fo, hi_fo = _mean_se_ci(dfo)
        mu_te, _, _, _ = _mean_se_ci(dte)
        mu_ta, _, _, _ = _mean_se_ci(dta)
        dint_rows.append({
            "condition": cname, "teacher": tch, "snr_stratum": cinfo["snr_stratum"],
            "D_int_nmse_mean": mu_n, "D_int_nmse_ci95_low": lo_n, "D_int_nmse_ci95_high": hi_n,
            "D_int_feat_offset_sq_mean": mu_fo, "D_int_feat_offset_sq_ci95_low": lo_fo, "D_int_feat_offset_sq_ci95_high": hi_fo,
            "D_int_temp_energy_mean": mu_te, "D_int_temp_align_mean": mu_ta,
            "sign_D_int": "+" if mu_n > 0 else ("-" if mu_n < 0 else "0"),
            "sign_feat_offset_sq": "+" if mu_fo > 0 else ("-" if mu_fo < 0 else "0"),
        })
    _write_csv(HERE / "R12I_V_D_INTERACTION_HETEROGENEITY.csv", dint_rows)

    expected_stringent = {
        "orig": {"pairs": 9, "reversals": 6, "disagreements": 6},
        "offset": {"pairs": 20, "reversals": 11, "disagreements": 11},
        "pc": {"pairs": 27, "reversals": 16, "disagreements": 17},
    }
    reconciled_ok = (stringent_counts == expected_stringent)

    summary = {
        "schema": "icme-r12i-v-replay-and-stringent-summary-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": float(time.time() - t0),
        "status": "PASS" if (replay_mismatches == 0 and max_replay_num_diff <= 1e-12 and reconciled_ok) else "FAIL",
        "replay_120_cells": {
            "n_rows": len(replay_rows),
            "mismatches_vs_r12i": replay_mismatches,
            "max_numeric_diff_vs_r12i": max_replay_num_diff,
        },
        "shared_identical_index_bootstrap_sensitivity": {
            "n_flips_vs_historical": len(shared_boot_flips),
            "flips": shared_boot_flips,
        },
        "stringent_usefulness_counts": stringent_counts,
        "expected_stringent_counts": expected_stringent,
        "stringent_counts_exact_match": reconciled_ok,
        "original_6_stringent_reversals": {
            "count": len(orig6_rows),
            "distinct_teacher_rep_snr_settings": [list(x) for x in distinct_settings_6],
            "n_distinct_settings": len(distinct_settings_6),
            "mechanism_classes": {
                k: sum(1 for r in orig6_rows if r["mechanism_class"] == k)
                for k in sorted({r["mechanism_class"] for r in orig6_rows})
            },
        },
        "d_interaction_sign_heterogeneity": {
            "n_positive_nmse": sum(1 for r in dint_rows if r["D_int_nmse_mean"] > 0),
            "n_negative_nmse": sum(1 for r in dint_rows if r["D_int_nmse_mean"] < 0),
            "n_positive_feat_offset_sq": sum(1 for r in dint_rows if r["D_int_feat_offset_sq_mean"] > 0),
            "n_negative_feat_offset_sq": sum(1 for r in dint_rows if r["D_int_feat_offset_sq_mean"] < 0),
        },
    }
    (HERE / "R12I_V_SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[r12i-v replay] {summary['status']} | rows={len(replay_rows)} mismatches={replay_mismatches} "
          f"max_diff={max_replay_num_diff:.2e} | shared_boot_flips={len(shared_boot_flips)}")
    print("  stringent:", stringent_counts, "exact_match:", reconciled_ok)
    print("  orig6 classes:", summary["original_6_stringent_reversals"]["mechanism_classes"],
          "distinct_settings:", len(distinct_settings_6))
    return 0 if summary["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
