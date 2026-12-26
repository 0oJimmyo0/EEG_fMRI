#!/usr/bin/env python3
"""ICME-R12I-V Task 1: Standalone sklearn verification with explicit cross-rep
and cross-arm cancellation checks, independent feature-space gamma=0/1
interventions, and direct comparison to production R12I engine/float64 outputs.
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import sys
import time
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
R12H_DIR = WT / "pilot/transfer/icme_r12h"
R12H_PRIV = pathlib.Path(os.environ.get("ICME_R12H_PRIVATE_ROOT", str(WT.parent / "runs/icme-r12h-internal")))
REPAIR_TASKS = R12H_PRIV / "repaired_v2" / "tasks"

for d in (R12H_DIR, WT / "pilot/transfer/icme_r10"):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import r12h_common as rc  # noqa: E402
import r12h_engine as eng  # noqa: E402
import r12h_engine_fast as fast  # noqa: E402
import r12h_generator as gen  # noqa: E402


def _sk_fit_predict(X_tr: np.ndarray, Y_tr: np.ndarray, X_ev: np.ndarray, alpha_norm: float) -> tuple[np.ndarray, float]:
    # Source: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html
    # Source: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html
    sc = StandardScaler(with_mean=True, with_std=True)
    Z_tr = sc.fit_transform(X_tr)
    Z_ev = sc.transform(X_ev)
    n_tr = float(X_tr.shape[0])
    alpha_actual = float(alpha_norm) * n_tr
    reg = Ridge(alpha=alpha_actual, fit_intercept=True, solver="svd")
    reg.fit(Z_tr, Y_tr)
    P_ev = reg.predict(Z_ev)
    Zc = Z_tr - Z_tr.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(Zc, compute_uv=False)
    sv2 = sv * sv
    eff_df = float(np.sum(sv2 / (sv2 + alpha_actual)))
    return P_ev, eff_df


def _sk_fixed_df_alpha(X_tr: np.ndarray, rho: float) -> float:
    sc = StandardScaler(with_mean=True, with_std=True)
    Z_tr = sc.fit_transform(X_tr)
    Zc = Z_tr - Z_tr.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(Zc, compute_uv=False)
    s2 = sv * sv
    target_df = float(rho) * float(X_tr.shape[0])
    lo, hi = 0.0, 1.0
    while float(np.sum(s2 / (s2 + hi))) > target_df:
        hi *= 4.0
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        if float(np.sum(s2 / (s2 + mid))) > target_df:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi)) / float(X_tr.shape[0])


def main() -> int:
    t0 = time.time()
    manifest = json.loads((HERE / "r12i_v_coverage_manifest.json").read_text(encoding="utf-8"))
    planned = manifest["planned_cases"]
    tol = manifest["tolerances"]

    bundle = gen.load_bundle()
    signals = gen.build_teacher_signals(bundle["features"])
    eval_idx = bundle["eval_indices"]

    resid_cache: dict[tuple[str, str], np.ndarray] = {}

    def get_resid(rtype: str, ns: str, d: int) -> np.ndarray:
        key = (rtype, ns)
        if key not in resid_cache:
            max_d = max(c["draw"] for c in planned if rc.COND_BY_NAME[c["condition"]]["residual"] == rtype and c["namespace"] == ns)
            resid_cache[key] = gen.generate_residual_draws(rtype, max_d + 1, ns)
        return resid_cache[key][d]

    shift_by_arm_group: dict[tuple[str, int, str, int], dict[str, float]] = {}
    shift_by_rep_group: dict[tuple[int, str, int, str], dict[str, float]] = {}

    results = []
    n_exec = 0
    n_comp = 0
    n_fail = 0

    for case in planned:
        cid = case["id"]
        grid = case["grid"]
        ns = case["namespace"]
        rep = case["rep"]
        ai = int(case["alloc_index"])
        exp_lab = case["expected_label"]
        cname = case["condition"]
        d = int(case["draw"])
        arm = case["arm"]

        alloc = bundle["allocations"][ai]
        if alloc["label"] != exp_lab:
            n_fail += 1
            results.append({"id": cid, "status": "FAIL", "reason": "label mismatch"})
            continue

        cond = rc.COND_BY_NAME[cname]
        E = get_resid(cond["residual"], ns, d)
        S = None if cond["teacher"] is None else signals[rc.signal_key(cond["teacher"], cond["mapping"])]
        Y_all = gen.combined_target(S, E, cond["c_s"], cond["c_e"])

        X_tr = np.concatenate([
            bundle["features"][rep][int(alloc["slot_pid_idx"][s]),
                                    int(alloc["offsets"][s]):int(alloc["offsets"][s]) + int(alloc["lengths"][s]), :]
            for s in range(len(alloc["slot_pid_idx"]))
        ], axis=0)
        Y_tr = np.concatenate([
            Y_all[int(alloc["slot_pid_idx"][s]),
                  int(alloc["offsets"][s]):int(alloc["offsets"][s]) + int(alloc["lengths"][s]), :]
            for s in range(len(alloc["slot_pid_idx"]))
        ], axis=0)
        X_ev_3d = bundle["features"][rep][eval_idx, :, :]
        Y_ev = Y_all[eval_idx, :, :]
        X_tr_mean = X_tr.mean(axis=0, keepdims=True)
        Ybar_tr = Y_tr.mean(axis=0)

        # Independent feature-space gamma=0 and gamma=1 transformations
        X_ev_g1 = X_ev_3d.reshape(rc.N_EVAL * rc.FRAMES, -1)
        X_ev_g0 = ((X_ev_3d - X_ev_3d.mean(axis=1, keepdims=True)) + X_tr_mean[None, :, :]).reshape(rc.N_EVAL * rc.FRAMES, -1)

        core_idx = bundle["universe_core"][alloc["universe"]]
        V = Y_all[core_idx, :, :].reshape(-1, rc.Q_ROIS).var(axis=0, ddof=0)

        n_exec += 1

        # Independent sklearn alpha selection
        grid_alphas = [float(a) for a in rc.ALPHA_GRID]
        if arm in ("A", "H", "CV_1SE"):
            scores = np.zeros((3, len(grid_alphas)), dtype=np.float64)
            for fi, fold in enumerate(alloc["folds"]):
                fr = np.asarray(fold["fit_rows"], dtype=np.int64)
                vr = np.asarray(fold["validation_rows"], dtype=np.int64)
                var_in = Y_tr[fr].var(axis=0, ddof=0)
                for a_i, anorm in enumerate(grid_alphas):
                    pv, _ = _sk_fit_predict(X_tr[fr], Y_tr[fr], X_tr[vr], anorm)
                    scores[fi, a_i] = float(np.mean(np.mean((Y_tr[vr] - pv) ** 2, axis=0) / var_in))
            curve = scores.mean(axis=0)
            if arm == "A":
                sel_idx = int(np.argmin(curve))
            elif arm == "H":
                sel_idx = int(np.argmin(curve[:len(rc.ALPHA_GRID_HIST)]))
            else:
                b = int(np.argmin(curve))
                se = float(np.std(scores[:, b], ddof=1) / math.sqrt(3.0))
                sel_idx = int(np.where(curve <= curve[b] + se)[0].max())
            alpha_ref = grid_alphas[sel_idx]
        elif arm == "C_rho0.01":
            alpha_ref = _sk_fixed_df_alpha(X_tr, rc.FIXED_DF_RHO)
        else:
            alpha_ref = float(rc.FIXED_NORM_ALPHA)

        P_orig_flat, df_ref = _sk_fit_predict(X_tr, Y_tr, X_ev_g1, alpha_ref)
        P_g0_flat, _ = _sk_fit_predict(X_tr, Y_tr, X_ev_g0, alpha_ref)
        P_g1_flat, _ = _sk_fit_predict(X_tr, Y_tr, X_ev_3d.copy().reshape(-1, X_tr.shape[1]), alpha_ref)
        P_orig = P_orig_flat.reshape(rc.N_EVAL, rc.FRAMES, rc.Q_ROIS)
        P_g0 = P_g0_flat.reshape(rc.N_EVAL, rc.FRAMES, rc.Q_ROIS)
        P_g1 = P_g1_flat.reshape(rc.N_EVAL, rc.FRAMES, rc.Q_ROIS)

        # Direct formula interventions
        P1 = P_orig.mean(axis=1, keepdims=True)
        P_pc = P_orig - P1
        P_offset = P_pc + Ybar_tr[None, None, :]

        # Production R12H/R12I engine float64 comparison
        sig_keys = sorted(signals.keys()) if rep in rc.PRIMARY_REPS else [k for k in sorted(signals.keys()) if k.endswith("|shared")]
        pc_eng = eng.precompute_allocation(alloc, bundle["features"][rep], eval_idx, signals, sig_keys, bundle["universe_core"])
        ps_eng = fast.add_sufficient_stats(pc_eng, signals)
        fc_eng = eng.compute_inner_curves(pc_eng, E, [cond])
        rs_eng = fast.evaluate_draw_metrics_fast(pc_eng, ps_eng, E, [cond], signals, fold_scores=fc_eng)
        arm_idx = rc.ARMS.index(arm)
        cand_idx = int(rs_eng["alpha_idx"][0, arm_idx])
        alpha_prod = float(pc_eng["candidates"][cand_idx])
        df_prod = eng.effective_df_from_singular(pc_eng["outer"]["singular_values"], alpha_prod * float(pc_eng["outer"]["n_train"]))
        Y_tr_prod = Y_all[alloc["train_pid_idx"], alloc["train_frame_idx"], :]
        P_prod = (pc_eng["L_maps"][cand_idx] @ Y_tr_prod).reshape(rc.N_EVAL, rc.FRAMES, rc.Q_ROIS)
        nmse_prod_f64 = float(rs_eng["metrics"][0, arm_idx, rc.METRIC_IDX["nmse"]])

        # Stored repaired_v2 float32 check
        tpath = REPAIR_TASKS / f"task_{rep}_{ai:03d}.npz"
        cond_row = rc.GRIDS[grid]["conditions"].index(cname)
        with np.load(tpath, allow_pickle=True) as z:
            stored_nmse = float(z[f"{grid}__per_draw"][cond_row, d, arm_idx, rc.METRIC_IDX["nmse"]])

        # Decomposition & shift identity
        Y1 = Y_ev.mean(axis=1)
        P1_2d = P1[:, 0, :]
        dP = P1_2d - Ybar_tr[None, :]
        nmse_orig = float(np.mean(np.mean((Y_ev - P_orig) ** 2, axis=1) / V[None, :]))
        nmse_pc = float(np.mean(np.mean((Y_ev - P_pc) ** 2, axis=1) / V[None, :]))
        nmse_off = float(np.mean(np.mean((Y_ev - P_offset) ** 2, axis=1) / V[None, :]))
        shift_emp = nmse_off - nmse_pc
        shift_ana = float(np.mean((Ybar_tr[None, :] ** 2 - 2.0 * Ybar_tr[None, :] * Y1) / V[None, :]))
        shift_diff = abs(shift_emp - shift_ana)

        me = float(np.mean((P1_2d ** 2) / V[None, :]))
        yb_sq = float(np.mean((Ybar_tr[None, :] ** 2) / V[None, :]))
        fo_sq = float(np.mean((dP ** 2) / V[None, :]))
        yb_fo = float(np.mean((2.0 * Ybar_tr[None, :] * dP) / V[None, :]))
        me_cl = abs(me - (yb_sq + fo_sq + yb_fo))

        ma = float(np.mean((-2.0 * Y1 * P1_2d) / V[None, :]))
        ma_yb = float(np.mean((-2.0 * Y1 * Ybar_tr[None, :]) / V[None, :]))
        ma_fo = float(np.mean((-2.0 * Y1 * dP) / V[None, :]))
        ma_cl = abs(ma - (ma_yb + ma_fo))

        te = float(np.mean(np.mean(P_pc ** 2, axis=1) / V[None, :]))
        ta = float(np.mean(-2.0 * np.mean((Y_ev - Y1[:, None, :]) * P_pc, axis=1) / V[None, :]))
        zero_nmse = float(np.mean(np.mean(Y_ev ** 2, axis=1) / V[None, :]))
        off_cl = abs(nmse_off - (zero_nmse + te + yb_sq + ta + ma_yb))

        varY = np.mean((Y_ev - Y1[:, None, :]) ** 2, axis=1)
        r2_orig = float(np.mean(1.0 - np.mean((Y_ev - P_orig) ** 2, axis=1) / varY))
        r2_off = float(np.mean(1.0 - np.mean((Y_ev - P_offset) ** 2, axis=1) / varY))
        r2_off_form = r2_orig + float(np.mean((P1_2d ** 2 - Ybar_tr[None, :] ** 2 - 2.0 * Y1 * dP) / varY))
        r2_diff = abs(r2_off - r2_off_form)

        g0_diff = float(np.max(np.abs(P_g0 - P_offset)))
        g1_diff = float(np.max(np.abs(P_g1 - P_orig)))
        pred_prod_diff = float(np.max(np.abs(P_prod - P_orig)))
        nmse_prod_diff = abs(nmse_prod_f64 - nmse_orig)
        alpha_diff = abs(alpha_prod - alpha_ref)
        df_diff = abs(df_prod - df_ref)
        f32_diff = abs(stored_nmse - nmse_orig)

        shift_by_arm_group.setdefault((rep, ai, cname, d), {})[arm] = shift_ana
        shift_by_rep_group.setdefault((ai, cname, d, arm), {})[rep] = shift_ana

        ok = (
            g0_diff <= tol["gamma0_vs_P_offset_max_abs_diff"]
            and g1_diff <= tol["gamma1_vs_P_orig_max_abs_diff"]
            and shift_diff <= tol["shift_identity_diff"]
            and me_cl <= tol["mean_energy_closure"]
            and ma_cl <= tol["mean_align_closure"]
            and off_cl <= tol["offset_closure"]
            and r2_diff <= tol["r2_offset_formula_diff"]
            and alpha_diff <= tol["alpha_diff_prod_f64"]
            and df_diff <= tol["df_diff_prod_f64"]
            and f32_diff <= tol["f32_nmse_diff_vs_f64"]
            and pred_prod_diff <= 1e-10
            and nmse_prod_diff <= 1e-10
        )
        n_comp += 1
        if not ok:
            n_fail += 1
        results.append({
            "id": cid, "status": "PASS" if ok else "FAIL",
            "rep": rep, "alloc_index": ai, "label": alloc["label"],
            "grid": grid, "namespace": ns, "condition": cname, "draw": d, "arm": arm,
            "g0_diff": g0_diff, "g1_diff": g1_diff, "pred_prod_diff": pred_prod_diff,
            "nmse_prod_f64_diff": nmse_prod_diff, "f32_nmse_diff": f32_diff,
            "alpha_diff": alpha_diff, "df_diff": df_diff, "shift_diff": shift_diff,
            "me_cl": me_cl, "ma_cl": ma_cl, "off_cl": off_cl, "r2_diff": r2_diff,
            "offset_minus_pc_shift": shift_ana, "feat_offset_sq": fo_sq,
        })
        print(f"[r12i-v verify] {cid}: {'PASS' if ok else 'FAIL'} g0={g0_diff:.2e} pred_p={pred_prod_diff:.2e} f32={f32_diff:.2e}", flush=True)

    # Separate explicit cross-arm and cross-rep cancellation checks (MUST have nonzero counts!)
    arm_pairs = 0
    max_arm_cancel = 0.0
    for k, d_arms in shift_by_arm_group.items():
        if len(d_arms) >= 2:
            vals = list(d_arms.values())
            arm_pairs += 1
            max_arm_cancel = max(max_arm_cancel, max(vals) - min(vals))

    rep_pairs = 0
    max_rep_cancel = 0.0
    for k, d_reps in shift_by_rep_group.items():
        if "C1" in d_reps and "F1" in d_reps:
            rep_pairs += 1
            max_rep_cancel = max(max_rep_cancel, abs(d_reps["F1"] - d_reps["C1"]))

    ok_all = (
        n_comp == len(planned)
        and n_fail == 0
        and arm_pairs > 0
        and rep_pairs > 0
        and max_arm_cancel <= tol["cross_arm_shift_cancel_diff"]
        and max_rep_cancel <= tol["cross_rep_shift_cancel_diff"]
    )
    out = {
        "schema": "icme-r12i-v-standalone-verify-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": float(time.time() - t0),
        "status": "PASS" if ok_all else "FAIL",
        "counts": {"planned": len(planned), "executed": n_exec, "independently_compared": n_comp, "skipped": 0, "failed": n_fail},
        "cross_arm_shift_cancellation": {"groups_checked": arm_pairs, "max_diff": max_arm_cancel},
        "cross_rep_shift_cancellation": {"matched_C1_F1_pairs_checked": rep_pairs, "max_diff": max_rep_cancel},
        "max_g0_diff": max(r["g0_diff"] for r in results),
        "max_g1_diff": max(r["g1_diff"] for r in results),
        "max_pred_prod_diff": max(r["pred_prod_diff"] for r in results),
        "max_nmse_prod_f64_diff": max(r["nmse_prod_f64_diff"] for r in results),
        "max_f32_nmse_diff": max(r["f32_nmse_diff"] for r in results),
        "max_alpha_diff": max(r["alpha_diff"] for r in results),
        "max_df_diff": max(r["df_diff"] for r in results),
        "cases": results,
    }
    (HERE / "R12I_V_STANDALONE_VERIFICATION_RECEIPT.json").write_text(
        json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"[r12i-v verify] {out['status']} compared={n_comp}/{len(planned)} fail={n_fail} "
          f"arm_groups={arm_pairs} ({max_arm_cancel:.2e}) rep_pairs={rep_pairs} ({max_rep_cancel:.2e})")
    return 0 if ok_all else 2


if __name__ == "__main__":
    raise SystemExit(main())
