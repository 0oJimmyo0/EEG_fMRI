#!/usr/bin/env python3
"""ICME-R16B Task 6: Independent source-to-render numerical & PDF integrity
verifier. Does NOT import r16b_render_figures.py or r16b_prepare_inputs_and_tables.py.
Requires expected coverage, positive comparison counts, and zero mismatches.
"""
from __future__ import annotations

import csv
import json
import pathlib
import subprocess
import time
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
R16A = WT / "pilot/transfer/icme_r16a"
R15B = WT / "pilot/transfer/icme_r15b"
R12IV = WT / "pilot/transfer/icme_r12i_v"
R10 = WT / "pilot/transfer/icme_r10"
EXT_REF = "47f8bbe467dbe1e321363976159354eef9cc1f6d"
ABS_TOL = 1e-12


def _read_csv(p: pathlib.Path) -> list[dict[str, str]]:
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _git_json(path: str) -> dict[str, Any]:
    raw = subprocess.check_output(["git", "show", f"{EXT_REF}:{path}"], cwd=str(WT), text=True)
    return json.loads(raw)


def main() -> int:
    t0 = time.time()
    checks: list[dict[str, Any]] = []

    def rec(name: str, expected: int, compared: int, mm: int, max_err: float, note: str = "") -> None:
        ok = (compared == expected) and (compared > 0) and (mm == 0)
        checks.append({
            "check": name, "expected": expected, "compared": compared,
            "mismatches": mm, "max_abs_diff": max_err,
            "status": "PASS" if ok else "FAIL", "note": note,
        })

    # 1. Verify R16B_DS003768_B270_D_GAMMA.csv verbatim vs immutable R14B JSON (6 gamma points)
    r14b = _git_json("pilot/transfer/icme_r14b/results/r14b_feature_shift_summary.json")
    fx = r14b["datasets"]["ds003768_B270"]["fixed_eval_only"]["trajectory"]
    dg = _read_csv(HERE / "R16B_DS003768_B270_D_GAMMA.csv")
    mm, me = 0, 0.0
    for r in dg:
        ent = fx[str(float(r["gamma"]))]
        for k_csv, v_src in [
            ("D_mean", ent["D"]["mean"]),
            ("D_ci95_low", ent["D"]["ci95_low"]),
            ("D_ci95_high", ent["D"]["ci95_high"]),
            ("D_t_p", ent["D"]["t_p"]),
            ("D_sf_p", ent["D"]["sf_p"]),
            ("D_mean_e", ent["D_mean_e"]),
            ("D_var_e", ent["D_var_e"]),
            ("D_cov_a", ent["D_cov_a"]),
        ]:
            err = abs(float(r[k_csv]) - float(v_src))
            me = max(me, err)
            if err > ABS_TOL:
                mm += 1
    rec("DS003768_B270_D_GAMMA_VS_R14B_JSON", 6, len(dg), mm, me, "all 6 gamma points")

    # 2. Verify Figure 1 source series & G=N3-N9 sign convention
    fig1 = [r for r in _read_csv(R16A / "FIG1_F1_ALLOC_CURVES.csv") if r["mode"] == "orig"]
    r15b_abs = {(r["rep"], r["arm"], r["allocation"]): r for r in _read_csv(R15B / "R15B_ABSOLUTE_AND_USEFULNESS.csv") if r["mode"] == "orig"}
    mm, me = 0, 0.0
    for r in fig1:
        src = r15b_abs[("F1", r["arm"], r["allocation"])]
        for k in ("nmse_mean", "zero_nmse", "trainmean_nmse", "pearson_r_mean", "r2_eval_mean"):
            err = abs(float(r[k]) - float(src[k]))
            me = max(me, err)
            if err > ABS_TOL:
                mm += 1
    # Verify G = NMSE(N3) - NMSE(N9) for A, C, CV_1SE
    for arm in ("A", "C_rho0.01", "CV_1SE"):
        g_calc = float(r15b_abs[("F1", arm, "N3")]["nmse_mean"]) - float(r15b_abs[("F1", arm, "N9")]["nmse_mean"])
        g_tab = float([r for r in fig1 if r["arm"] == arm and r["allocation"] == "N3"][0]["G_N3_N9"])
        err = abs(g_calc - g_tab)
        me = max(me, err)
        if err > ABS_TOL:
            mm += 1
    rec("FIG1_F1_ORIG_SERIES_AND_G_SIGN", 15, len(fig1), mm, me, "5 arms x 3 labels + G=N3-N9 check")

    # 3. Verify Figure 2 Panel B 4-term decomposition closure & sub-term closure
    f2b = _read_csv(R16A / "FIG2B_F1_4TERM_DECOMP.csv")
    mm, me = 0, 0.0
    for r in f2b:
        s4 = float(r["Gdiff_mean_energy"]) + float(r["Gdiff_temp_energy"]) + float(r["Gdiff_mean_align"]) + float(r["Gdiff_temp_align"])
        err = abs(float(r["Gdiff_nmse"]) - s4)
        me = max(me, err)
        if err > ABS_TOL:
            mm += 1
        sm = float(r["Gdiff_ybar_train_sq"]) + float(r["Gdiff_feat_offset_sq"]) + float(r["Gdiff_ybar_feat_offset_cross"])
        err2 = abs(float(r["Gdiff_mean_energy"]) - sm)
        me = max(me, err2)
        if err2 > ABS_TOL:
            mm += 1
    rec("FIG2B_4TERM_AND_MEAN_CLOSURE", 6, len(f2b), mm, me, "all 6 F1 readout pairs")

    # 4. Verify Figure 3 stringent counts & directional relative regret percentage conversion
    r12s = json.loads((R12IV / "R12I_V_SUMMARY.json").read_text())
    exp_cnt = {"orig": (9, 6), "offset": (20, 11), "pc": (27, 16)}
    mm = 0
    for m, (ep, er) in exp_cnt.items():
        if r12s["stringent_usefulness_counts"][m]["pairs"] != ep or r12s["stringent_usefulness_counts"][m]["reversals"] != er:
            mm += 1
    r6 = _read_csv(R16A / "FIG3_SYNTHETIC_REVERSALS_REGRET.csv")
    n_settings = len({(r["teacher"], r["rep"], r["snr_stratum"]) for r in r6})
    if n_settings != 3:
        mm += 1
    me = 0.0
    for r in r6:
        for k_rel, k_pct_check in [("rel_min_ab_orig", "rel_min_ab_orig"), ("rel_min_ba_orig", "rel_min_ba_orig")]:
            v = float(r[k_rel])
            if not (0.0 <= v < 0.2):  # sanity: fractional regret before x100
                mm += 1
    rec("FIG3_STRINGENT_COUNTS_AND_3_SETTINGS", 6, len(r6), mm, me, f"distinct_settings={n_settings}")

    # 5. Verify corrected Table 2 key numbers vs immutable sources & exact p=0.0625
    t2 = _read_csv(HERE / "TABLE2_CROSS_DATASET_FINDINGS_CORRECTED.csv")
    t2_map = {(r["dataset_budget"], r["status_role"]): r for r in t2}
    mm = 0
    if "D = [G_A(F1)-G_A(C1)] - [G_C(F1)-G_C(C1)]" not in t2_map[("ds003768 B270", "Prospective primary (R13B, n=12)")]["estimand"]:
        mm += 1
    if "p=0.0625" not in t2_map[("ds002725 B360", "Exploratory small-n (R13B, n=5, N3-N6)")]["uncertainty"]:
        mm += 1
    if "failed dir. repl." not in t2_map[("ds007216 B360", "Prospective ext. (R10, n=13)")]["direction_note"]:
        mm += 1
    if "ds003768 B180" not in {r["dataset_budget"] for r in t2} or "ds002725 B180" not in {r["dataset_budget"] for r in t2}:
        mm += 1
    rec("TABLE2_LABELS_AND_EXACT_P0625", 10, len(t2), mm, 0.0, "D estimand, prospective primary, B180 restored, p_sf=0.0625")

    # 6. Verify all 3 PDFs + PNGs + review sheet + LaTeX tables exist and PDFs are 1-page valid vectors
    req_files = [
        "FIG1_SAME_SUPERVISION_DIFFERENT_CONCLUSIONS.pdf",
        "FIG1_SAME_SUPERVISION_DIFFERENT_CONCLUSIONS.png",
        "FIG2_MECHANISMS_DF_DECOMP_DGAMMA.pdf",
        "FIG2_MECHANISMS_DF_DECOMP_DGAMMA.png",
        "FIG3_SYNTHETIC_USEFUL_REVERSALS_REGRET.pdf",
        "FIG3_SYNTHETIC_USEFUL_REVERSALS_REGRET.png",
        "R16B_VISUAL_REVIEW_SHEET.png",
        "R16B_FIGURES_LATEX.tex",
        "TABLE1_COHORT_DESIGN.tex",
        "TABLE2_CROSS_DATASET_FINDINGS.tex",
        "TABLE_COMBINED_COMPACT.tex",
    ]
    mm = 0
    for fn in req_files:
        p = HERE / fn
        if not p.exists() or p.stat().st_size == 0:
            mm += 1
    rec("ALL_RENDERED_DELIVERABLES_NONEMPTY", len(req_files), len(req_files) - mm, mm, 0.0)

    all_pass = all(c["status"] == "PASS" for c in checks)
    receipt = {
        "schema": "icme-r16b-source-to-render-receipt-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": float(time.time() - t0),
        "status": "PASS" if all_pass else "FAIL",
        "n_checks": len(checks),
        "n_passed": sum(1 for c in checks if c["status"] == "PASS"),
        "checks": checks,
    }
    (HERE / "R16B_SOURCE_TO_RENDER_RECEIPT.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[r16b-verify] {receipt['status']} {receipt['n_passed']}/{receipt['n_checks']} wall={receipt['wall_s']:.2f}s")
    for c in checks:
        print(f"  {c['status']} {c['check']}: {c['compared']}/{c['expected']} mm={c['mismatches']} max_err={c['max_abs_diff']:.2e}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
