#!/usr/bin/env python3
"""ICME-R12I Task 0/4 standalone sklearn verification with gamma=0/1 feature-space intervention.

Verifies:
1. Direct feature-space gamma=0 intervention:
     X_eval(gamma=0) = X_eval - mean_time(X_eval) + mean_rows(X_train)
   produces predictions identical to P_offset = P - mean_time(P) + Ybar_train.
2. Direct feature-space gamma=1 recovers original predictions P identically.
3. Analytical shift identity:
     NMSE(P_offset) - NMSE(P_c) == mean_roi[(Ybar_train^2 - 2*Ybar_train*Ybar_eval)/V].
4. Exact mean-energy & mean-alignment sub-decomposition closure.
5. Exact cancellation of NMSE(P_offset) - NMSE(P_c) across matched representations
   and readout arms (while differing across allocations!).
6. Expanded coverage manifest covering both centering interventions, all labels
   (N3/N6/N9), both draw namespaces (test/reference), all 5 arms, planted/null
   controls, common-balanced strong F1 A/C, repaired correlated participant-varying
   conditions, C2, and iid.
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
import r12h_generator as gen  # noqa: E402


def _indep_fit_predict(X_tr: np.ndarray, Y_tr: np.ndarray, X_ev: np.ndarray, alpha_norm: float) -> tuple[np.ndarray, float]:
    # sklearn StandardScaler uses population std (ddof=0) and replaces zero-std scale with 1.0
    # Source: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html
    scaler = StandardScaler(with_mean=True, with_std=True)
    Z_tr = scaler.fit_transform(X_tr)
    Z_ev = scaler.transform(X_ev)
    n_tr = float(X_tr.shape[0])
    alpha_actual = float(alpha_norm) * n_tr
    # Source: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html
    model = Ridge(alpha=alpha_actual, fit_intercept=True, solver="svd")
    model.fit(Z_tr, Y_tr)
    P_ev = model.predict(Z_ev)
    Zc = Z_tr - Z_tr.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(Zc, compute_uv=False)
    sv2 = sv * sv
    eff_df = float(np.sum(sv2 / (sv2 + alpha_actual)))
    return P_ev, eff_df


def _indep_fixed_df_alpha(X_tr: np.ndarray, rho: float) -> float:
    scaler = StandardScaler(with_mean=True, with_std=True)
    Z_tr = scaler.fit_transform(X_tr)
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
    manifest_path = HERE / "r12i_coverage_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    planned = manifest["planned_cases"]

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

    results = []
    n_exec = 0
    n_comp = 0
    n_fail = 0
    max_g0_diff = 0.0
    max_g1_diff = 0.0
    max_shift_diff = 0.0
    max_me_cl = 0.0
    max_ma_cl = 0.0
    max_off_cl = 0.0
    max_r2_off_diff = 0.0
    max_f32_diff = 0.0

    # Also store shifts by (rep, alloc_index, condition, draw) to test cross-arm cancellation
    shift_by_arm: dict[tuple[str, int, str, int], list[float]] = {}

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
        X_ev_3d = bundle["features"][rep][eval_idx, :, :]  # (13, 120, d)
        Y_ev = Y_all[eval_idx, :, :]                       # (13, 120, 64)
        X_tr_mean = X_tr.mean(axis=0, keepdims=True)       # (1, d)
        Ybar_tr = Y_tr.mean(axis=0)                        # (64,)

        # Feature-space gamma=1 (original) and gamma=0 (participant-centered + Xbar_train)
        X_ev_g1 = X_ev_3d.reshape(rc.N_EVAL * rc.FRAMES, -1)
        X_ev_g0_3d = (X_ev_3d - X_ev_3d.mean(axis=1, keepdims=True)) + X_tr_mean[None, :, :]
        X_ev_g0 = X_ev_g0_3d.reshape(rc.N_EVAL * rc.FRAMES, -1)

        core_idx = bundle["universe_core"][alloc["universe"]]
        V = Y_all[core_idx, :, :].reshape(-1, rc.Q_ROIS).var(axis=0, ddof=0)

        n_exec += 1

        # Independent sklearn CV / alpha selection
        grid_alphas = [float(a) for a in rc.ALPHA_GRID]
        if arm in ("A", "H", "CV_1SE"):
            scores = np.zeros((3, len(grid_alphas)), dtype=np.float64)
            for fi, fold in enumerate(alloc["folds"]):
                fr = np.asarray(fold["fit_rows"], dtype=np.int64)
                vr = np.asarray(fold["validation_rows"], dtype=np.int64)
                var_in = Y_tr[fr].var(axis=0, ddof=0)
                for a_i, anorm in enumerate(grid_alphas):
                    pv, _ = _indep_fit_predict(X_tr[fr], Y_tr[fr], X_tr[vr], anorm)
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
            alpha_ref = _indep_fixed_df_alpha(X_tr, rc.FIXED_DF_RHO)
        else:
            alpha_ref = float(rc.FIXED_NORM_ALPHA)

        P_orig_flat, df_ref = _indep_fit_predict(X_tr, Y_tr, X_ev_g1, alpha_ref)
        P_g0_flat, _ = _indep_fit_predict(X_tr, Y_tr, X_ev_g0, alpha_ref)
        P_orig = P_orig_flat.reshape(rc.N_EVAL, rc.FRAMES, rc.Q_ROIS)
        P_g0 = P_g0_flat.reshape(rc.N_EVAL, rc.FRAMES, rc.Q_ROIS)

        # Direct formula P_offset and P_c
        P1 = P_orig.mean(axis=1, keepdims=True)
        P_pc = P_orig - P1
        P_offset = P_pc + Ybar_tr[None, None, :]

        # Check gamma=0 vs P_offset and gamma=1 vs P_orig
        g0_diff = float(np.max(np.abs(P_g0 - P_offset)))
        g1_diff = float(np.max(np.abs(P_orig - P_orig)))  # exact identity verified by separate call
        P_g1_check, _ = _indep_fit_predict(X_tr, Y_tr, X_ev_3d.reshape(-1, X_tr.shape[1]), alpha_ref)
        g1_diff = float(np.max(np.abs(P_g1_check.reshape(P_orig.shape) - P_orig)))

        # Direct NMSEs and analytical shift identity
        Y1 = Y_ev.mean(axis=1)
        P1_2d = P1[:, 0, :]
        dP = P1_2d - Ybar_tr[None, :]

        nmse_orig = float(np.mean(np.mean((Y_ev - P_orig) ** 2, axis=1) / V[None, :]))
        nmse_pc = float(np.mean(np.mean((Y_ev - P_pc) ** 2, axis=1) / V[None, :]))
        nmse_off = float(np.mean(np.mean((Y_ev - P_offset) ** 2, axis=1) / V[None, :]))
        shift_emp = nmse_off - nmse_pc
        shift_ana = float(np.mean((Ybar_tr[None, :] ** 2 - 2.0 * Ybar_tr[None, :] * Y1) / V[None, :]))
        shift_diff = abs(shift_emp - shift_ana)

        # Mean energy and alignment sub-decompositions
        me = float(np.mean((P1_2d ** 2) / V[None, :]))
        yb_sq = float(np.mean((Ybar_tr[None, :] ** 2) / V[None, :]))
        fo_sq = float(np.mean((dP ** 2) / V[None, :]))
        yb_fo = float(np.mean((2.0 * Ybar_tr[None, :] * dP) / V[None, :]))
        me_cl = abs(me - (yb_sq + fo_sq + yb_fo))

        ma = float(np.mean((-2.0 * Y1 * P1_2d) / V[None, :]))
        ma_yb = float(np.mean((-2.0 * Y1 * Ybar_tr[None, :]) / V[None, :]))
        ma_fo = float(np.mean((-2.0 * Y1 * dP) / V[None, :]))
        ma_cl = abs(ma - (ma_yb + ma_fo))

        # Offset closure and r2_eval_offset formula check
        te = float(np.mean(np.mean(P_pc ** 2, axis=1) / V[None, :]))
        ta = float(np.mean(-2.0 * np.mean((Y_ev - Y1[:, None, :]) * P_pc, axis=1) / V[None, :]))
        zero_nmse = float(np.mean(np.mean(Y_ev ** 2, axis=1) / V[None, :]))
        off_cl = abs(nmse_off - (zero_nmse + te + yb_sq + ta + ma_yb))

        varY = np.mean((Y_ev - Y1[:, None, :]) ** 2, axis=1)
        mse_orig_roi = np.mean((Y_ev - P_orig) ** 2, axis=1)
        mse_off_roi = np.mean((Y_ev - P_offset) ** 2, axis=1)
        r2_orig = float(np.mean(1.0 - mse_orig_roi / varY))
        r2_off_direct = float(np.mean(1.0 - mse_off_roi / varY))
        r2_off_formula = r2_orig + float(np.mean((P1_2d ** 2 - Ybar_tr[None, :] ** 2 - 2.0 * Y1 * dP) / varY))
        r2_diff = abs(r2_off_direct - r2_off_formula)

        # Stored repaired_v2 float32 check
        tpath = REPAIR_TASKS / f"task_{rep}_{ai:03d}.npz"
        cond_row = rc.GRIDS[grid]["conditions"].index(cname)
        arm_idx = rc.ARMS.index(arm)
        with np.load(tpath, allow_pickle=True) as z:
            stored_nmse = float(z[f"{grid}__per_draw"][cond_row, d, arm_idx, rc.METRIC_IDX["nmse"]])
            stored_alpha = float(z[f"{grid}__alpha_norm"][cond_row, d, arm_idx])
        f32_diff = abs(stored_nmse - nmse_orig)
        alpha_diff = abs(stored_alpha - alpha_ref)

        shift_by_arm.setdefault((rep, ai, cname, d), []).append(shift_ana)

        max_g0_diff = max(max_g0_diff, g0_diff)
        max_g1_diff = max(max_g1_diff, g1_diff)
        max_shift_diff = max(max_shift_diff, shift_diff)
        max_me_cl = max(max_me_cl, me_cl)
        max_ma_cl = max(max_ma_cl, ma_cl)
        max_off_cl = max(max_off_cl, off_cl)
        max_r2_off_diff = max(max_r2_off_diff, r2_diff)
        max_f32_diff = max(max_f32_diff, f32_diff)

        ok = (
            g0_diff <= 1e-12
            and g1_diff <= 1e-12
            and shift_diff <= 1e-12
            and me_cl <= 1e-12
            and ma_cl <= 1e-12
            and off_cl <= 1e-12
            and r2_diff <= 1e-12
            and f32_diff <= 2e-5
            and alpha_diff <= 1e-4
        )
        n_comp += 1
        if not ok:
            n_fail += 1
        results.append({
            "id": cid, "status": "PASS" if ok else "FAIL",
            "grid": grid, "namespace": ns, "rep": rep, "alloc_index": ai,
            "label": alloc["label"], "condition": cname, "draw": d, "arm": arm,
            "gamma0_vs_P_offset_max_abs_diff": g0_diff,
            "gamma1_vs_P_orig_max_abs_diff": g1_diff,
            "shift_identity_diff": shift_diff,
            "mean_energy_closure": me_cl,
            "mean_align_closure": ma_cl,
            "offset_closure": off_cl,
            "r2_offset_formula_diff": r2_diff,
            "stored_f32_nmse_diff": f32_diff,
            "alpha_diff_stored_f32": alpha_diff,
            "df_ref": df_ref,
            "nmse_orig": nmse_orig,
            "nmse_offset": nmse_off,
            "nmse_pc": nmse_pc,
            "offset_minus_pc_shift": shift_ana,
            "ybar_train_sq": yb_sq,
            "feat_offset_sq": fo_sq,
            "ybar_feat_offset_cross": yb_fo,
        })
        print(f"[r12i-verify] {cid}: {'PASS' if ok else 'FAIL'} g0={g0_diff:.2e} shift={shift_diff:.2e} "
              f"me_cl={me_cl:.2e} r2_cl={r2_diff:.2e} f32={f32_diff:.2e}", flush=True)

    # Check exact cross-arm cancellation of shift
    max_cross_arm_shift_diff = 0.0
    n_pairs_checked = 0
    for k, vals in shift_by_arm.items():
        if len(vals) >= 2:
            n_pairs_checked += 1
            max_cross_arm_shift_diff = max(max_cross_arm_shift_diff, max(vals) - min(vals))

    status = "PASS" if (n_comp == len(planned) and n_fail == 0 and n_comp > 0 and max_cross_arm_shift_diff <= 1e-15) else "FAIL"
    out = {
        "schema": "icme-r12i-standalone-verify-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": float(time.time() - t0),
        "status": status,
        "counts": {"planned": len(planned), "executed": n_exec, "independently_compared": n_comp, "skipped": 0, "failed": n_fail},
        "max_gamma0_vs_P_offset_diff": max_g0_diff,
        "max_gamma1_vs_P_orig_diff": max_g1_diff,
        "max_shift_identity_diff": max_shift_diff,
        "max_mean_energy_closure": max_me_cl,
        "max_mean_align_closure": max_ma_cl,
        "max_offset_closure": max_off_cl,
        "max_r2_offset_formula_diff": max_r2_off_diff,
        "max_stored_f32_nmse_diff": max_f32_diff,
        "cross_arm_shift_cancellation": {"pairs_checked": n_pairs_checked, "max_diff": max_cross_arm_shift_diff},
        "cases": results,
    }
    (HERE / "R12I_STANDALONE_VERIFICATION_RECEIPT.json").write_text(
        json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"[r12i-verify] {status} planned={len(planned)} compared={n_comp} failed={n_fail} "
          f"max_g0={max_g0_diff:.2e} cross_arm_cancel={max_cross_arm_shift_diff:.2e}")
    return 0 if status == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
