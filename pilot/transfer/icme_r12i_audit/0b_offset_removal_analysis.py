#!/usr/bin/env python3
"""ICME-R12I 0B float64 parity + Offset-Removal analysis across all 120 primary reference pair cells.

Reads verified float64 per_draw_f64_{primary,reference}_{C1,F1}.npz (with
SHA-256 + schema provenance verification) and legacy repaired_v2 float32
per_draw files. Strictly separates:
  - primary test draws (D=500): usefulness classifications and finite-draw reversal rates
  - independent reference draws (D=200): expected-risk reversals, preferences, regret

Emits:
  - R12I_0BC_F64_VS_F32_PARITY.json
  - R12I_OFFSET_REMOVAL_ALL_120_CELLS.csv
  - R12I_OFFSET_REMOVAL_SUMMARY.json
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

AUDIT_DIR = pathlib.Path(__file__).resolve().parent
WT = AUDIT_DIR.parents[2]
R12H_DIR = WT / "pilot/transfer/icme_r12h"
R12H_PRIV = pathlib.Path(os.environ.get("ICME_R12H_PRIVATE_ROOT", str(WT.parent / "runs/icme-r12h-internal")))
LEGACY_PD = R12H_PRIV / "repaired_v2" / "per_draw"
F64_DIR = WT.parent / "runs/icme-r12i-audit-internal"

for d in (R12H_DIR,):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import r12h_common as rc  # noqa: E402

SCHEMA = "icme-r12i-f64-suffstats-v1"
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


def _load_f64_verified(grid: str, rep: str) -> dict[str, Any]:
    npz_p = F64_DIR / f"per_draw_f64_{grid}_{rep}.npz"
    prov_p = F64_DIR / f"per_draw_f64_{grid}_{rep}.provenance.json"
    if not (npz_p.is_file() and prov_p.is_file()):
        raise RuntimeError(f"missing verified float64 artifact for {grid}/{rep}")
    prov = json.loads(prov_p.read_text(encoding="utf-8"))
    if prov.get("schema") != SCHEMA:
        raise RuntimeError(f"schema mismatch for {grid}/{rep}")
    if _sha256_file(npz_p) != prov.get("sha256"):
        raise RuntimeError(f"sha256 mismatch for {grid}/{rep}")
    with np.load(npz_p, allow_pickle=True) as z:
        out = {
            "conditions": [str(x) for x in z["conditions"].tolist()],
            "arms": [str(x) for x in z["arms"].tolist()],
            "metrics": [str(x) for x in z["metrics"].tolist()],
            "max_closure": float(z["max_closure"]),
            "max_sum_diff_vs_repaired_v2_f64": float(z["max_sum_diff_vs_repaired_v2_f64"]),
        }
        for lab in LABELS:
            out[lab] = np.asarray(z[f"label_{lab}"], dtype=np.float64)
    return out


def _load_legacy_f32(grid: str, rep: str) -> dict[str, Any]:
    with np.load(LEGACY_PD / f"per_draw_{grid}_{rep}.npz", allow_pickle=True) as z:
        out = {
            "conditions": [str(x) for x in z["conditions"].tolist()],
            "arms": [str(x) for x in z["arms"].tolist()],
            "metrics": [str(x) for x in z["metrics"].tolist()],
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
    f64 = {}
    leg = {}
    for grid in ("primary", "reference"):
        for rep in ("C1", "F1"):
            f64[(grid, rep)] = _load_f64_verified(grid, rep)
            leg[(grid, rep)] = _load_legacy_f32(grid, rep)

    mi = {k: i for i, k in enumerate(f64[("primary", "C1")]["metrics"])}
    conds = list(rc.PRIMARY_COND_NAMES)
    arms = list(rc.ARMS)

    # 1. Float64 vs legacy Float32 parity on usefulness, preferred labels, and expected reversal flags
    max_raw_diff = 0.0
    use_f64 = {}
    use_leg = {}
    use_c_f64 = {}
    use_flips = []
    for rep in ("C1", "F1"):
        df = f64[("primary", rep)]
        dl = leg[("primary", rep)]
        for lab in LABELS:
            d = float(np.max(np.abs(df[lab][:, :, :, :11] - dl[lab][:, :, :, :11])))
            if d > max_raw_diff:
                max_raw_diff = d
        pf = np.mean(np.stack([df[l] for l in LABELS], axis=0), axis=0)
        pl = np.mean(np.stack([dl[l] for l in LABELS], axis=0), axis=0)
        D = pf.shape[1]
        for ci, cname in enumerate(conds):
            for ai, arm in enumerate(arms):
                def _is_useful(arr, k_iz, k_it, k_r, k_r2):
                    iz = arr[ci, :, ai, mi[k_iz]]
                    it = arr[ci, :, ai, mi[k_it]]
                    pr = arr[ci, :, ai, mi[k_r]]
                    r2 = arr[ci, :, ai, mi[k_r2]]
                    iz_lo = float(iz.mean() - Z95 * iz.std(ddof=1) / math.sqrt(D))
                    it_lo = float(it.mean() - Z95 * it.std(ddof=1) / math.sqrt(D))
                    return bool(iz_lo > 0.0 and it_lo > 0.0 and pr.mean() > 0.0 and r2.mean() > 0.0)

                uf = _is_useful(pf, "improvement_zero", "improvement_trainmean", "pearson_r", "r2_eval")
                ul = _is_useful(pl, "improvement_zero", "improvement_trainmean", "pearson_r", "r2_eval")
                uc = _is_useful(pf, "improvement_zero_c", "improvement_trainmean_c", "pearson_r", "r2_eval_c")
                use_f64[(rep, cname, arm)] = uf
                use_leg[(rep, cname, arm)] = ul
                use_c_f64[(rep, cname, arm)] = uc
                if uf != ul:
                    use_flips.append({"rep": rep, "condition": cname, "arm": arm, "f64": uf, "f32": ul})

    # Check preferred-label and expected-reversal flips on reference grid (f64 vs f32)
    pref_flips = []
    rev_flips = []
    for rep in ("C1", "F1"):
        df = f64[("reference", rep)]
        dl = leg[("reference", rep)]
        for lab in LABELS:
            d = float(np.max(np.abs(df[lab][:, :, :, :11] - dl[lab][:, :, :, :11])))
            if d > max_raw_diff:
                max_raw_diff = d
        for ci, cname in enumerate(conds):
            for ai, arm in enumerate(arms):
                mf = {l: float(df[l][ci, :, ai, mi["nmse"]].mean()) for l in LABELS}
                ml = {l: float(dl[l][ci, :, ai, mi["nmse"]].mean()) for l in LABELS}
                pf = min(LABELS, key=lambda l: (mf[l], l))
                pl = min(LABELS, key=lambda l: (ml[l], l))
                if pf != pl:
                    pref_flips.append({"rep": rep, "condition": cname, "arm": arm, "f64": pf, "f32": pl})
            for a, b in rc.READOUT_PAIRS:
                ia, ib = arms.index(a), arms.index(b)
                ga_f = df["N3"][ci, :, ia, mi["nmse"]] - df["N9"][ci, :, ia, mi["nmse"]]
                gb_f = df["N3"][ci, :, ib, mi["nmse"]] - df["N9"][ci, :, ib, mi["nmse"]]
                ga_l = dl["N3"][ci, :, ia, mi["nmse"]] - dl["N9"][ci, :, ia, mi["nmse"]]
                gb_l = dl["N3"][ci, :, ib, mi["nmse"]] - dl["N9"][ci, :, ib, mi["nmse"]]
                _, lof, hif = _boot_ci(ga_f - gb_f, f"reference|{rep}|{cname}|{a}|{b}")
                _, lol, hil = _boot_ci(ga_l - gb_l, f"reference|{rep}|{cname}|{a}|{b}")
                rf = bool(np.sign(ga_f.mean()) != np.sign(gb_f.mean()) and (lof > 0.0 or hif < 0.0))
                rl = bool(np.sign(ga_l.mean()) != np.sign(gb_l.mean()) and (lol > 0.0 or hil < 0.0))
                if rf != rl:
                    rev_flips.append({"rep": rep, "condition": cname, "arm_a": a, "arm_b": b, "f64": rf, "f32": rl})

    parity_out = {
        "schema": "icme-r12i-0bc-f64-vs-f32-parity-v1",
        "created_utc": rc.now_utc(),
        "max_abs_diff_f64_vs_f32_per_draw": max_raw_diff,
        "max_sum_diff_f64_vs_repaired_v2_f64": max(f64[k]["max_sum_diff_vs_repaired_v2_f64"] for k in f64),
        "max_closure_f64": max(f64[k]["max_closure"] for k in f64),
        "n_usefulness_flips_f64_vs_f32": len(use_flips),
        "n_preferred_label_flips_f64_vs_f32": len(pref_flips),
        "n_expected_reversal_flips_f64_vs_f32": len(rev_flips),
        "usefulness_flips": use_flips,
        "preferred_label_flips": pref_flips,
        "expected_reversal_flips": rev_flips,
    }
    (AUDIT_DIR / "R12I_0BC_F64_VS_F32_PARITY.json").write_text(
        json.dumps(parity_out, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # 2. Offset-removal classification across ALL 120 primary reference pair cells
    rows_120 = []
    max_ycpc_G_diff = 0.0
    max_ycpc_regret_diff = 0.0
    counts_endpoint_trans: dict[str, int] = {}
    counts_raw_sign_trans: dict[str, int] = {}
    counts_pref_trans: dict[str, int] = {}
    counts_use_trans: dict[str, int] = {}
    counts_orig11_endpoint_trans: dict[str, int] = {}
    counts_orig11_pref_trans: dict[str, int] = {}
    counts_orig11_use_trans: dict[str, int] = {}

    for rep in ("C1", "F1"):
        dr = f64[("reference", rep)]
        dt = f64[("primary", rep)]
        for ci, cname in enumerate(conds):
            cinfo = rc.COND_BY_NAME[cname]
            for a, b in rc.READOUT_PAIRS:
                ia, ib = arms.index(a), arms.index(b)

                def _G(dsr, arm_idx, key):
                    return dsr["N3"][ci, :, arm_idx, mi[key]] - dsr["N9"][ci, :, arm_idx, mi[key]]

                # Reference-draw uncentered G and centered-P G
                ga_orig = _G(dr, ia, "nmse")
                gb_orig = _G(dr, ib, "nmse")
                ga_c = _G(dr, ia, "nmse_c")
                gb_c = _G(dr, ib, "nmse_c")
                # Double-centered equivalence check for G
                ga_yc = _G(dr, ia, "nmse_yc_pc")
                gb_yc = _G(dr, ib, "nmse_yc_pc")
                max_ycpc_G_diff = max(
                    max_ycpc_G_diff,
                    float(np.max(np.abs(ga_yc - ga_c))),
                    float(np.max(np.abs(gb_yc - gb_c))),
                )

                # Component contributions to G (N3 - N9) for arm_a, arm_b, and G_a - G_b
                def _comp_means(arm_idx):
                    return {
                        "mean_energy": float(_G(dr, arm_idx, "mean_energy").mean()),
                        "temp_energy": float(_G(dr, arm_idx, "temp_energy").mean()),
                        "mean_align": float(_G(dr, arm_idx, "mean_align").mean()),
                        "temp_align": float(_G(dr, arm_idx, "temp_align").mean()),
                    }
                ca = _comp_means(ia)
                cb = _comp_means(ib)
                cdiff = {k: ca[k] - cb[k] for k in ca}
                mean_part_diff = cdiff["mean_energy"] + cdiff["mean_align"]
                temp_part_diff = cdiff["temp_energy"] + cdiff["temp_align"]
                opposing_mean_temp = int((mean_part_diff * temp_part_diff) < 0.0)
                opposing_energy_align_mean = int((cdiff["mean_energy"] * cdiff["mean_align"]) < 0.0)
                opposing_energy_align_temp = int((cdiff["temp_energy"] * cdiff["temp_align"]) < 0.0)

                # Expected-risk reversals (reference draws, frozen bootstrap rule)
                _, lo_o, hi_o = _boot_ci(ga_orig - gb_orig, f"reference|{rep}|{cname}|{a}|{b}")
                _, lo_c, hi_c = _boot_ci(ga_c - gb_c, f"reference-c|{rep}|{cname}|{a}|{b}")
                sign_rev_orig = bool(np.sign(ga_orig.mean()) != np.sign(gb_orig.mean()))
                sign_rev_c = bool(np.sign(ga_c.mean()) != np.sign(gb_c.mean()))
                exp_rev_orig = bool(sign_rev_orig and (lo_o > 0.0 or hi_o < 0.0))
                exp_rev_c = bool(sign_rev_c and (lo_c > 0.0 or hi_c < 0.0))

                # 3-label preferences and regret (reference draws)
                def _pref_and_regret(key):
                    ma = {l: float(dr[l][ci, :, ia, mi[key]].mean()) for l in LABELS}
                    mb = {l: float(dr[l][ci, :, ib, mi[key]].mean()) for l in LABELS}
                    pa = min(LABELS, key=lambda l: (ma[l], l))
                    pb = min(LABELS, key=lambda l: (mb[l], l))
                    mina, maxa = min(ma.values()), max(ma.values())
                    minb, maxb = min(mb.values()), max(mb.values())
                    rab = mb[pa] - minb
                    rba = ma[pb] - mina
                    return {
                        "pa": pa, "pb": pb, "mismatch": (pa != pb),
                        "rab": rab, "rba": rba,
                        "rab_rel_range": rab / (maxb - minb) if (maxb - minb) > 0 else 0.0,
                        "rba_rel_range": rba / (maxa - mina) if (maxa - mina) > 0 else 0.0,
                        "rab_rel_min": rab / minb if minb > 0 else 0.0,
                        "rba_rel_min": rba / mina if mina > 0 else 0.0,
                    }
                pr_o = _pref_and_regret("nmse")
                pr_c = _pref_and_regret("nmse_c")
                pr_yc = _pref_and_regret("nmse_yc_pc")
                max_ycpc_regret_diff = max(
                    max_ycpc_regret_diff,
                    abs(pr_yc["rab"] - pr_c["rab"]),
                    abs(pr_yc["rba"] - pr_c["rba"]),
                )

                # Usefulness (PRIMARY TEST DRAWS ONLY, preserved separately for orig & post-intervention)
                ua_o, ub_o = use_f64[(rep, cname, a)], use_f64[(rep, cname, b)]
                ua_c, ub_c = use_c_f64[(rep, cname, a)], use_c_f64[(rep, cname, b)]
                upair_o = bool(ua_o and ub_o)
                upair_c = bool(ua_c and ub_c)

                # Finite-draw reversal rates on primary test draws
                fin_rev_o = float(np.mean(np.sign(_G(dt, ia, "nmse")) != np.sign(_G(dt, ib, "nmse"))))
                fin_rev_c = float(np.mean(np.sign(_G(dt, ia, "nmse_c")) != np.sign(_G(dt, ib, "nmse_c"))))

                ep_trans = _transition(exp_rev_orig, exp_rev_c)
                rs_trans = _transition(sign_rev_orig, sign_rev_c)
                pf_trans = _transition(pr_o["mismatch"], pr_c["mismatch"])
                us_trans = _transition(upair_o, upair_c)

                counts_endpoint_trans[ep_trans] = counts_endpoint_trans.get(ep_trans, 0) + 1
                counts_raw_sign_trans[rs_trans] = counts_raw_sign_trans.get(rs_trans, 0) + 1
                counts_pref_trans[pf_trans] = counts_pref_trans.get(pf_trans, 0) + 1
                counts_use_trans[us_trans] = counts_use_trans.get(us_trans, 0) + 1
                orig11 = bool(upair_o and exp_rev_orig)
                if orig11:
                    counts_orig11_endpoint_trans[ep_trans] = counts_orig11_endpoint_trans.get(ep_trans, 0) + 1
                    counts_orig11_pref_trans[pf_trans] = counts_orig11_pref_trans.get(pf_trans, 0) + 1
                    counts_orig11_use_trans[us_trans] = counts_orig11_use_trans.get(us_trans, 0) + 1

                rows_120.append({
                    "rep": rep,
                    "condition": cname,
                    "teacher": cinfo["teacher"] if cinfo["teacher"] is not None else "null",
                    "snr_stratum": cinfo["snr_stratum"],
                    "arm_a": a,
                    "arm_b": b,
                    "is_original_11_useful_reversal": int(orig11),
                    # Dimension 1: Endpoint G sign & expected reversal
                    "G_a_orig": float(ga_orig.mean()),
                    "G_b_orig": float(gb_orig.mean()),
                    "G_a_centered_P": float(ga_c.mean()),
                    "G_b_centered_P": float(gb_c.mean()),
                    "G_diff_boot_ci_low_orig": lo_o,
                    "G_diff_boot_ci_high_orig": hi_o,
                    "G_diff_boot_ci_low_centered_P": lo_c,
                    "G_diff_boot_ci_high_centered_P": hi_c,
                    "raw_sign_rev_orig": int(sign_rev_orig),
                    "raw_sign_rev_centered_P": int(sign_rev_c),
                    "raw_sign_rev_transition": rs_trans,
                    "expected_rev_orig": int(exp_rev_orig),
                    "expected_rev_centered_P": int(exp_rev_c),
                    "expected_rev_transition": ep_trans,
                    "test_finite_rev_rate_orig": fin_rev_o,
                    "test_finite_rev_rate_centered_P": fin_rev_c,
                    # Dimension 2: 3-label preferred disagreement
                    "pref_a_orig": pr_o["pa"],
                    "pref_b_orig": pr_o["pb"],
                    "pref_mismatch_orig": int(pr_o["mismatch"]),
                    "pref_a_centered_P": pr_c["pa"],
                    "pref_b_centered_P": pr_c["pb"],
                    "pref_mismatch_centered_P": int(pr_c["mismatch"]),
                    "pref_disagreement_transition": pf_trans,
                    # Dimension 3: Usefulness (primary test draws only)
                    "useful_a_orig_test": int(ua_o),
                    "useful_b_orig_test": int(ub_o),
                    "useful_pair_orig_test": int(upair_o),
                    "useful_a_centered_P_test": int(ua_c),
                    "useful_b_centered_P_test": int(ub_c),
                    "useful_pair_centered_P_test": int(upair_c),
                    "useful_pair_transition": us_trans,
                    # Dimension 4: Absolute and relative regret change
                    "regret_ab_orig": pr_o["rab"],
                    "regret_ab_centered_P": pr_c["rab"],
                    "regret_ab_delta": pr_c["rab"] - pr_o["rab"],
                    "regret_ba_orig": pr_o["rba"],
                    "regret_ba_centered_P": pr_c["rba"],
                    "regret_ba_delta": pr_c["rba"] - pr_o["rba"],
                    "rel_regret_range_ab_orig": pr_o["rab_rel_range"],
                    "rel_regret_range_ab_centered_P": pr_c["rab_rel_range"],
                    "rel_regret_range_ab_delta": pr_c["rab_rel_range"] - pr_o["rab_rel_range"],
                    "rel_regret_range_ba_orig": pr_o["rba_rel_range"],
                    "rel_regret_range_ba_centered_P": pr_c["rba_rel_range"],
                    "rel_regret_range_ba_delta": pr_c["rba_rel_range"] - pr_o["rba_rel_range"],
                    "rel_regret_min_ab_orig": pr_o["rab_rel_min"],
                    "rel_regret_min_ab_centered_P": pr_c["rab_rel_min"],
                    "rel_regret_min_ba_orig": pr_o["rba_rel_min"],
                    "rel_regret_min_ba_centered_P": pr_c["rba_rel_min"],
                    # Dimension 5: Exact mean/temporal component attribution for G_a, G_b, G_a - G_b
                    "Ga_mean_energy": ca["mean_energy"],
                    "Ga_temp_energy": ca["temp_energy"],
                    "Ga_mean_align": ca["mean_align"],
                    "Ga_temp_align": ca["temp_align"],
                    "Gb_mean_energy": cb["mean_energy"],
                    "Gb_temp_energy": cb["temp_energy"],
                    "Gb_mean_align": cb["mean_align"],
                    "Gb_temp_align": cb["temp_align"],
                    "Gdiff_mean_energy": cdiff["mean_energy"],
                    "Gdiff_temp_energy": cdiff["temp_energy"],
                    "Gdiff_mean_align": cdiff["mean_align"],
                    "Gdiff_temp_align": cdiff["temp_align"],
                    "Gdiff_mean_total": mean_part_diff,
                    "Gdiff_temp_total": temp_part_diff,
                    "opposing_mean_vs_temp": opposing_mean_temp,
                    "opposing_mean_energy_vs_align": opposing_energy_align_mean,
                    "opposing_temp_energy_vs_align": opposing_energy_align_temp,
                })

    _write_csv(AUDIT_DIR / "R12I_OFFSET_REMOVAL_ALL_120_CELLS.csv", rows_120)

    # Also list any newly emerging reversals after centering
    newly_emerging_expected = [
        {k: r[k] for k in ("rep", "condition", "arm_a", "arm_b", "useful_pair_orig_test", "useful_pair_centered_P_test",
                           "G_a_orig", "G_b_orig", "G_a_centered_P", "G_b_centered_P",
                           "pref_a_centered_P", "pref_b_centered_P")}
        for r in rows_120 if r["expected_rev_transition"] == "emerges"
    ]
    newly_emerging_pref = [
        {k: r[k] for k in ("rep", "condition", "arm_a", "arm_b", "useful_pair_orig_test", "useful_pair_centered_P_test",
                           "pref_a_orig", "pref_b_orig", "pref_a_centered_P", "pref_b_centered_P")}
        for r in rows_120 if r["pref_disagreement_transition"] == "emerges"
    ]

    summary = {
        "schema": "icme-r12i-offset-removal-summary-v1",
        "created_utc": rc.now_utc(),
        "wall_s": float(time.time() - t0),
        "n_cells": len(rows_120),
        "n_original_11_useful_reversals": int(sum(r["is_original_11_useful_reversal"] for r in rows_120)),
        "double_centering_equivalence": {
            "max_G_diff_yc_pc_vs_pc": max_ycpc_G_diff,
            "max_regret_diff_yc_pc_vs_pc": max_ycpc_regret_diff,
            "note": "Centering Y in addition to P shifts NMSE by target-only -mean_t(Y1^2/V), which cancels identically in G, D, and regret.",
        },
        "all_120_transitions": {
            "expected_reversal_rule": counts_endpoint_trans,
            "raw_endpoint_sign_reversal": counts_raw_sign_trans,
            "three_label_pref_disagreement": counts_pref_trans,
            "joint_usefulness_test_draws": counts_use_trans,
        },
        "original_11_useful_reversal_transitions": {
            "expected_reversal_rule": counts_orig11_endpoint_trans,
            "three_label_pref_disagreement": counts_orig11_pref_trans,
            "joint_usefulness_test_draws": counts_orig11_use_trans,
        },
        "newly_emerging_expected_reversals_count": len(newly_emerging_expected),
        "newly_emerging_expected_reversals": newly_emerging_expected,
        "newly_emerging_pref_disagreements_count": len(newly_emerging_pref),
        "newly_emerging_pref_disagreements": newly_emerging_pref,
        "interpretation_note": (
            "Component attributions (mean_energy, temp_energy, mean_align, temp_align) are exact "
            "algebraic decompositions of descriptive risk differences G = N3 - N9 and G_a - G_b. "
            "They are NOT causal mechanism claims."
        ),
    }
    (AUDIT_DIR / "R12I_OFFSET_REMOVAL_SUMMARY.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"[offset] done in {summary['wall_s']:.1f}s | all120 expected_rev={counts_endpoint_trans} "
          f"| orig11 expected_rev={counts_orig11_endpoint_trans} | "
          f"f64_vs_f32 flips: use={len(use_flips)}, pref={len(pref_flips)}, rev={len(rev_flips)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
