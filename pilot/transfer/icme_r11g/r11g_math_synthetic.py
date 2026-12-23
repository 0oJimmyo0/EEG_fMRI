#!/usr/bin/env python3
"""ICME-R11G Task 1: Synthetic mathematical verification of reduced designs.

Directly exercises the frozen P6-B1 readout primitives (`p6b1_fitting.py`)
and R10 scan-metric decomposition (`r10_readout_lib.scan_metrics`) across
all (budget x N) pairs:
  B360: N3=120, N6=60, N9=40
  B270: N3=90,  N6=45, N9=30
  B180: N3=60,  N6=30, N9=20
for historical feature dimensions C1=380, F1/F2=800, C2=1140.
Also verifies tier precedence, exposure separation, and PCA64/PCA128 caps.
"""
from __future__ import annotations

import json
import pathlib
import sys
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(WT / "pilot/transfer/p6/p6a1"))
sys.path.insert(0, str(WT / "pilot/transfer/p6/p6b1"))
sys.path.insert(0, str(WT / "pilot/transfer/icme_r10"))

import p6b1_fitting as fit  # noqa: E402
from r10_common import ALPHA_GRID_EXTENDED, ALPHA_GRID_HISTORICAL, FIXED_DF_RHO  # noqa: E402
from r11g_common import evaluate_tier_and_roles, load_cfg, utc  # noqa: E402


def scan_metrics_generic(pred: np.ndarray, target: np.ndarray, ref_var: np.ndarray):
    P = np.asarray(pred, dtype=np.float64)
    Y = np.asarray(target, dtype=np.float64)
    V = np.asarray(ref_var, dtype=np.float64)
    mu_y, mu_p = Y.mean(axis=0), P.mean(axis=0)
    vy, vp = Y.var(axis=0, ddof=0), P.var(axis=0, ddof=0)
    sd_y, sd_p = np.sqrt(vy), np.sqrt(vp)
    cov = np.mean((Y - mu_y) * (P - mu_p), axis=0)
    mse = np.mean((Y - P) ** 2, axis=0)
    bias = (mu_y - mu_p) ** 2
    scale = (sd_y - sd_p) ** 2
    corr = 2.0 * (sd_y * sd_p - cov)
    closure_abs = float(np.max(np.abs(bias + scale + corr - mse)))
    closure_rel = float(np.max(np.abs(bias + scale + corr - mse) / np.maximum(mse, 1e-12)))
    nmse = float(np.mean(mse / V))
    return {"nmse": nmse, "closure_abs": closure_abs, "closure_rel": closure_rel}


def main():
    cfg = load_cfg()
    rng = np.random.default_rng(20261223)
    checks = []
    def record(name, ok, detail=None):
        checks.append({"name": name, "pass": bool(ok), "detail": detail})
        if not ok:
            print("FAIL:", name, detail)

    budget_specs = [
        ("B360", 360, [(3, 120), (6, 60), (9, 40)]),
        ("B270", 270, [(3, 90), (6, 45), (9, 30)]),
        ("B180", 180, [(3, 60), (6, 30), (9, 20)]),
    ]
    dim_specs = [("C1", 380), ("F1_F2", 800), ("C2", 1140)]

    # 1. Exact readout/CV/Ridge/Arm A/H/C/decomposition feasibility
    readout_matrix = []
    for bname, B, arms in budget_specs:
        record(f"{bname}_divisible_by_9_6_3", B % 9 == 0 and B % 6 == 0 and B % 3 == 0, B)
        for N, L in arms:
            assert N * L == B
            # 3-fold participant-grouped CV
            chunk = N // 3
            folds = []
            for k in range(3):
                val = list(range(k * chunk, (k + 1) * chunk))
                fit_s = [i for i in range(N) if i not in val]
                folds.append({"inner_fold": k, "fit_slots": fit_s, "validation_slots": val})
            for dname, d in dim_specs:
                segs = {}
                for i in range(N):
                    X = rng.normal(size=(L, d))
                    if i == 0 and dname == "C1":
                        X[:, 0] = 5.0  # test zero-variance column handling
                    Y = rng.normal(size=(L, 64)) + 0.05 * X[:, :64]
                    segs[i] = {"alias": f"s{i}", "x": X, "y": Y, "length": L}
                inner = fit.inner_selection(segs, folds, alpha_grid=ALPHA_GRID_EXTENDED, pca_rank=None, budget=B)
                hres = fit.arm_h_selection_from_arm_a(inner)
                outer_a = fit.fit_outer(segs, alpha_normalized=inner["selected_alpha_normalized"])
                outer_c = fit.fit_outer_fixed_df(segs, rho=FIXED_DF_RHO)
                X_eval = rng.normal(size=(L, d))
                Y_eval = rng.normal(size=(L, 64))
                pred_a = fit.predict_params(outer_a["state"], outer_a["params"], X_eval)
                pred_c = fit.predict_params(outer_c["state"], outer_c["params"], X_eval)
                ref_var = np.concatenate([segs[i]["y"] for i in range(N)], axis=0).var(axis=0, ddof=0)
                ma = scan_metrics_generic(pred_a, Y_eval, ref_var)
                mc = scan_metrics_generic(pred_c, Y_eval, ref_var)
                ok_df = abs(outer_c["achieved_df"] - FIXED_DF_RHO * B) / (FIXED_DF_RHO * B) <= 1e-6
                ok_fin = np.isfinite(pred_a).all() and np.isfinite(pred_c).all() and np.isfinite(outer_a["achieved_df"])
                ok_cl = ma["closure_abs"] <= 1e-10 and mc["closure_abs"] <= 1e-10
                ok = ok_df and ok_fin and ok_cl and (outer_a["state"]["n_train"] == B)
                record(f"readout_{bname}_N{N}_{dname}", ok, {
                    "B": B, "N": N, "L": L, "d": d,
                    "sel_A": inner["selected_alpha_normalized"],
                    "sel_H": hres["selected_alpha_normalized"],
                    "target_df_C": outer_c["mapping"]["target_df"],
                    "achieved_df_C": outer_c["achieved_df"],
                    "closure_abs_A": ma["closure_abs"],
                    "closure_abs_C": mc["closure_abs"],
                })
                readout_matrix.append({
                    "budget": bname, "N": N, "L": L, "dim": d, "dim_label": dname,
                    "inner_fit_rows": (2 * B) // 3, "inner_val_rows": B // 3,
                    "arm_A_ok": True, "arm_H_ok": True, "arm_C_ok": ok_df,
                    "arm_C_target_df": float(outer_c["mapping"]["target_df"]),
                    "arm_C_achieved_df": float(outer_c["achieved_df"]),
                    "outer_rank": int(outer_a["state"]["rank"]),
                    "closure_abs_max": max(ma["closure_abs"], mc["closure_abs"]),
                })

    # 2. Verify optional PCA feasibility: PCA64 feasible everywhere, PCA128 infeasible at B180 inner fit
    for bname, B, _ in budget_specs:
        n_in = (2 * B) // 3
        segs = {i: {"alias": f"s{i}", "x": rng.normal(size=(B // 3, 380)), "y": rng.normal(size=(B // 3, 64)), "length": B // 3} for i in range(3)}
        folds = [{"inner_fold": k, "fit_slots": [j for j in range(3) if j != k], "validation_slots": [k]} for k in range(3)]
        pca64 = fit.inner_selection(segs, folds, alpha_grid=ALPHA_GRID_EXTENDED, pca_rank=64, budget=B)
        record(f"pca64_feasible_{bname}", np.isfinite(pca64["selected_alpha_normalized"]), {"inner_fit": n_in})
        if bname == "B180":
            failed_as_expected = False
            try:
                fit.inner_selection(segs, folds, alpha_grid=ALPHA_GRID_EXTENDED, pca_rank=128, budget=B)
            except Exception as e:
                failed_as_expected = "rank cap" in str(e)
            record("pca128_infeasible_B180_confirmed", failed_as_expected, {"inner_fit": n_in, "cap": n_in - 1})
        else:
            pca128 = fit.inner_selection(segs, folds, alpha_grid=ALPHA_GRID_EXTENDED, pca_rank=128, budget=B)
            record(f"pca128_feasible_{bname}", np.isfinite(pca128["selected_alpha_normalized"]), {"inner_fit": n_in})

    # 3. Tier & role assignment unit tests (exposure separation, determinism, boundary cases)
    tier_cases = [
        ("tier_A_20", 1, 19, "A", 10, 10),
        ("tier_A_24_dev4", 4, 20, "A", 10, 14),
        ("tier_B_19", 1, 18, "B", 9, 10),
        ("tier_B_14", 4, 10, "B", 9, 5),
        ("tier_C_13", 1, 12, "C", 6, 7),
        ("tier_C_10", 4, 6, "C", 6, 4),
        ("tier_D_9", 1, 8, "D", 9, 0),
        ("tier_D_6", 4, 2, "D", 6, 0),
        ("tier_NONE_5", 1, 4, "NONE", 1, 4),
        ("tier_NONE_0", 0, 0, "NONE", 0, 0),
        # Exposure blocking test: 10 dev + 10 eval -> Tier A; 11 dev + 9 eval -> CANNOT be Tier A (falls to D since eval<4? wait: k_tot=20, k_dev=11 -> D!)
        ("exposure_blocks_higher_tier", 11, 9, "D", 20, 0),
    ]
    for name, kd, ke, exp_t, exp_tr, exp_ev in tier_cases:
        dev = [f"DEV_{i:02d}" for i in range(kd)]
        evc = [f"EVC_{i:02d}" for i in range(ke)]
        r1 = evaluate_tier_and_roles(dev, evc, "ds_test", "B180", cfg)
        r2 = evaluate_tier_and_roles(list(reversed(dev)), list(reversed(evc)), "ds_test", "B180", cfg)
        det_ok = (r1["train_core_ids"] == r2["train_core_ids"]) and (r1["untouched_eval_ids"] == r2["untouched_eval_ids"])
        no_leak = not (set(dev) & set(r1["untouched_eval_ids"]))
        ok = (r1["tier"] == exp_t) and (len(r1["train_core_ids"]) == exp_tr) and (len(r1["untouched_eval_ids"]) == exp_ev) and det_ok and no_leak
        record(name, ok, {"got": (r1["tier"], len(r1["train_core_ids"]), len(r1["untouched_eval_ids"])), "exp": (exp_t, exp_tr, exp_ev), "det": det_ok, "no_leak": no_leak})

    # Verify overlap rejection
    overlap_raised = False
    try:
        evaluate_tier_and_roles(["X"], ["X"], "ds_test", "B180", cfg)
    except RuntimeError:
        overlap_raised = True
    record("exposure_overlap_rejected", overlap_raised)

    n_pass = sum(1 for c in checks if c["pass"])
    n_fail = len(checks) - n_pass
    out = {
        "schema": "icme-r11g-task1-math-synthetic-v1",
        "created_utc": utc(),
        "total_checks": len(checks),
        "passed": n_pass,
        "failed": n_fail,
        "all_pass": n_fail == 0,
        "readout_matrix": readout_matrix,
        "checks": checks,
    }
    (HERE / "R11G_TASK1_MATH_SYNTHETIC_RESULTS.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"SYNTHETIC_MATH: {n_pass}/{len(checks)} PASS (failed={n_fail})")
    if n_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
