#!/usr/bin/env python3
"""ICME-R12I 0B.E independent sklearn replay against frozen coverage manifest.

Uses independent sklearn StandardScaler + Ridge fitting and independently
constructed scoring / offset-removal paths. Avoids shared transformation helpers
between reference and production paths.

Compares production (repaired_v2 stored task file + r12h_engine_fast) versus
independent sklearn reference on:
- predictions P
- selected alpha_normalized
- effective df
- NMSE and all 11 metrics
- mean_energy, temporal_energy, mean_alignment, temporal_alignment, zero_nmse
- offset-removed (P_c = P - P1) metrics and components
"""
from __future__ import annotations

import hashlib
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

AUDIT_DIR = pathlib.Path(__file__).resolve().parent
WT = AUDIT_DIR.parents[2]
R12H_DIR = WT / "pilot/transfer/icme_r12h"
R12H_PRIV = pathlib.Path(os.environ.get("ICME_R12H_PRIVATE_ROOT", str(WT.parent / "runs/icme-r12h-internal")))
REPAIR_ROOT = R12H_PRIV / "repaired_v2"
TASK_DIR = REPAIR_ROOT / "tasks"

for d in (R12H_DIR, WT / "pilot/transfer/icme_r10"):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import r12h_common as rc  # noqa: E402
import r12h_engine as eng  # noqa: E402
import r12h_engine_fast as fast  # noqa: E402
import r12h_generator as gen  # noqa: E402


def _seed63(s: str) -> int:
    return int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:8], "big") & ((1 << 63) - 1)


def _indep_fit_predict(X_tr: np.ndarray, Y_tr: np.ndarray, X_ev: np.ndarray, alpha_norm: float) -> tuple[np.ndarray, float]:
    """Independent sklearn StandardScaler + Ridge fit/predict and effective df."""
    scaler = StandardScaler(with_mean=True, with_std=True)
    # Match ddof=0 population std and zero-variance scale=1 (sklearn StandardScaler default does this!)
    Z_tr = scaler.fit_transform(X_tr)
    Z_ev = scaler.transform(X_ev)
    n_tr = float(X_tr.shape[0])
    alpha_actual = float(alpha_norm) * n_tr
    model = Ridge(alpha=alpha_actual, fit_intercept=True, solver="svd")
    model.fit(Z_tr, Y_tr)
    P_ev = model.predict(Z_ev)
    # Effective df independently from singular values of centered Z_tr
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


def _indep_score_and_components(P: np.ndarray, Y: np.ndarray, V: np.ndarray, ybar: np.ndarray) -> dict[str, Any]:
    """Direct independent scoring and mean/temporal + offset-removal decomposition.

    P, Y shape: (13, 120, 64), V, ybar shape: (64,).
    """
    # Uncentered metrics
    mse_roi = np.mean((Y - P) ** 2, axis=1)  # (13,64)
    nmse = float(np.mean(mse_roi / V[None, :]))
    raw_mse = float(np.mean(mse_roi))
    zero_roi = np.mean(Y * Y, axis=1)
    zero_nmse = float(np.mean(zero_roi / V[None, :]))
    energy_nmse = float(np.mean(np.mean(P * P, axis=1) / V[None, :]))
    align_nmse = float(np.mean(-2.0 * np.mean(Y * P, axis=1) / V[None, :]))

    # Direct mean vs temporal decomposition (by explicit temporal centering!)
    P_mean = P.mean(axis=1, keepdims=True)   # (13,1,64)
    P_temp = P - P_mean                      # (13,120,64)
    Y_mean = Y.mean(axis=1, keepdims=True)   # (13,1,64)
    Y_temp = Y - Y_mean                      # (13,120,64)

    mean_energy = float(np.mean((P_mean[:, 0, :] ** 2) / V[None, :]))
    temp_energy = float(np.mean(np.mean(P_temp ** 2, axis=1) / V[None, :]))
    mean_align = float(np.mean(-2.0 * (Y_mean[:, 0, :] * P_mean[:, 0, :]) / V[None, :]))
    temp_align = float(np.mean(-2.0 * np.mean(Y_temp * P_temp, axis=1) / V[None, :]))

    # Direct offset removal (P_c = P - P_mean)
    mse_c_roi = np.mean((Y - P_temp) ** 2, axis=1)
    nmse_c = float(np.mean(mse_c_roi / V[None, :]))
    energy_c = float(np.mean(np.mean(P_temp ** 2, axis=1) / V[None, :]))
    align_c = float(np.mean(-2.0 * np.mean(Y * P_temp, axis=1) / V[None, :]))

    # Train-mean baseline
    tm_roi = np.mean((Y - ybar[None, None, :]) ** 2, axis=1)
    trainmean_nmse = float(np.mean(tm_roi / V[None, :]))

    # Pearson r & R2
    varY = np.mean(Y_temp ** 2, axis=1)
    varP = np.mean(P_temp ** 2, axis=1)
    cov = np.mean(Y_temp * P_temp, axis=1)
    denom = np.sqrt(np.maximum(varY, 0.0) * np.maximum(varP, 0.0))
    r_roi = np.where((varP <= 1e-24) | (denom <= 1e-24), 0.0, cov / np.where(denom <= 1e-24, 1.0, denom))
    r2_roi = np.where(varY <= 1e-24, 0.0, 1.0 - mse_roi / np.where(varY <= 1e-24, 1.0, varY))

    return {
        "nmse": nmse,
        "raw_mse": raw_mse,
        "energy_nmse": energy_nmse,
        "alignment_nmse": align_nmse,
        "zero_nmse": zero_nmse,
        "trainmean_nmse": trainmean_nmse,
        "improvement_zero": zero_nmse - nmse,
        "improvement_trainmean": trainmean_nmse - nmse,
        "pearson_r": float(np.mean(r_roi)),
        "r2_eval": float(np.mean(r2_roi)),
        "delta_nmse": energy_nmse + align_nmse,
        "mean_energy": mean_energy,
        "temp_energy": temp_energy,
        "mean_align": mean_align,
        "temp_align": temp_align,
        "nmse_centered_P": nmse_c,
        "energy_centered_P": energy_c,
        "align_centered_P": align_c,
    }


def main() -> int:
    t0 = time.time()
    manifest_path = AUDIT_DIR / "0b_coverage_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    planned = manifest["planned_cases"]

    bundle = gen.load_bundle()
    signals = gen.build_teacher_signals(bundle["features"])
    eval_idx = bundle["eval_indices"]

    # Cache residual draws lazily by (residual_type, namespace, draw)
    resid_cache: dict[tuple[str, str], np.ndarray] = {}

    def get_resid(rtype: str, ns: str, d: int) -> np.ndarray:
        key = (rtype, ns)
        if key not in resid_cache:
            max_d = max(c["draw"] for c in planned if rc.COND_BY_NAME[c["condition"]]["residual"] == rtype and c["namespace"] == ns)
            resid_cache[key] = gen.generate_residual_draws(rtype, max_d + 1, ns)
        return resid_cache[key][d]

    results = []
    n_executed = 0
    n_compared = 0
    n_skipped = 0
    n_failed = 0
    seen_tags = set()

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
        seen_tags.update(case.get("tags", []))

        alloc = bundle["allocations"][ai]
        if alloc["label"] != exp_lab:
            n_failed += 1
            results.append({"id": cid, "status": "FAIL", "reason": f"label mismatch: got {alloc['label']}, expected {exp_lab}"})
            continue

        cond = rc.COND_BY_NAME[cname]
        E = get_resid(cond["residual"], ns, d)
        S = None if cond["teacher"] is None else signals[rc.signal_key(cond["teacher"], cond["mapping"])]
        Y_all = gen.combined_target(S, E, cond["c_s"], cond["c_e"])

        # Assemble training X, Y, eval X, Y directly
        X_list = []
        Y_list = []
        seg_starts = []
        pos = 0
        for s in range(len(alloc["slot_pid_idx"])):
            pi = int(alloc["slot_pid_idx"][s])
            off = int(alloc["offsets"][s])
            L = int(alloc["lengths"][s])
            X_list.append(bundle["features"][rep][pi, off:off + L, :])
            Y_list.append(Y_all[pi, off:off + L, :])
            seg_starts.append((pos, pos + L))
            pos += L
        X_tr = np.concatenate(X_list, axis=0)
        Y_tr = np.concatenate(Y_list, axis=0)
        X_ev = bundle["features"][rep][eval_idx, :, :].reshape(rc.N_EVAL * rc.FRAMES, -1)
        Y_ev = Y_all[eval_idx, :, :]  # (13,120,64)

        core_idx = bundle["universe_core"][alloc["universe"]]
        Y_core = Y_all[core_idx, :, :].reshape(-1, rc.Q_ROIS)
        V = Y_core.var(axis=0, ddof=0)
        ybar = Y_tr.mean(axis=0)

        n_executed += 1

        # Independent sklearn inner CV if needed
        grid_alphas = [float(a) for a in rc.ALPHA_GRID]
        if arm in ("A", "H", "CV_1SE"):
            scores = np.zeros((3, len(grid_alphas)), dtype=np.float64)
            for fi, fold in enumerate(alloc["folds"]):
                fit_rows = np.asarray(fold["fit_rows"], dtype=np.int64)
                val_rows = np.asarray(fold["validation_rows"], dtype=np.int64)
                Xf, Yf = X_tr[fit_rows], Y_tr[fit_rows]
                Xv, Yv = X_tr[val_rows], Y_tr[val_rows]
                var_in = Yf.var(axis=0, ddof=0)
                for a_i, anorm in enumerate(grid_alphas):
                    pred_v, _ = _indep_fit_predict(Xf, Yf, Xv, anorm)
                    mse_v = np.mean((Yv - pred_v) ** 2, axis=0)
                    scores[fi, a_i] = float(np.mean(mse_v / var_in))
            curve = scores.mean(axis=0)
            if arm == "A":
                sel_idx = int(np.argmin(curve))
            elif arm == "H":
                sel_idx = int(np.argmin(curve[:len(rc.ALPHA_GRID_HIST)]))
            else:
                b = int(np.argmin(curve))
                se = float(np.std(scores[:, b], ddof=1) / math.sqrt(3.0))
                elig = np.where(curve <= curve[b] + se)[0]
                sel_idx = int(elig.max())
            alpha_ref = grid_alphas[sel_idx]
        elif arm == "C_rho0.01":
            alpha_ref = _indep_fixed_df_alpha(X_tr, rc.FIXED_DF_RHO)
        elif arm == "fixed_norm100":
            alpha_ref = float(rc.FIXED_NORM_ALPHA)
        else:
            raise ValueError(arm)

        P_ref_flat, df_ref = _indep_fit_predict(X_tr, Y_tr, X_ev, alpha_ref)
        P_ref = P_ref_flat.reshape(rc.N_EVAL, rc.FRAMES, rc.Q_ROIS)
        sc_ref = _indep_score_and_components(P_ref, Y_ev, V, ybar)

        # Production path (r12h_engine + r12h_engine_fast)
        sig_keys = sorted(signals.keys()) if rep in rc.PRIMARY_REPS else [k for k in sorted(signals.keys()) if k.endswith("|shared")]
        pc = eng.precompute_allocation(alloc, bundle["features"][rep], eval_idx, signals, sig_keys, bundle["universe_core"])
        pstats = fast.add_sufficient_stats(pc, signals)
        f_prod = eng.compute_inner_curves(pc, E, [cond])
        r_prod = fast.evaluate_draw_metrics_fast(pc, pstats, E, [cond], signals, fold_scores=f_prod)
        arm_idx = rc.ARMS.index(arm)
        cand_idx = int(r_prod["alpha_idx"][0, arm_idx])
        alpha_prod = float(pc["candidates"][cand_idx])
        df_prod = eng.effective_df_from_singular(pc["outer"]["singular_values"], alpha_prod * float(pc["outer"]["n_train"]))

        # Production prediction P_prod from exact linear map
        tr_pid = alloc["train_pid_idx"]
        tr_fr = alloc["train_frame_idx"]
        Y_tr_prod = Y_all[tr_pid, tr_fr, :]
        P_prod = (pc["L_maps"][cand_idx] @ Y_tr_prod).reshape(rc.N_EVAL, rc.FRAMES, rc.Q_ROIS)

        # Stored repaired_v2 task check
        task_path = TASK_DIR / f"task_{rep}_{ai:03d}.npz"
        cond_row = rc.GRIDS[grid]["conditions"].index(cname)
        with np.load(task_path, allow_pickle=True) as z:
            stored_alpha = float(z[f"{grid}__alpha_norm"][cond_row, d, arm_idx])
            stored_met = np.asarray(z[f"{grid}__per_draw"][cond_row, d, arm_idx, :], dtype=np.float64)

        pred_max_diff = float(np.max(np.abs(P_prod - P_ref)))
        alpha_diff_prod_ref = abs(alpha_prod - alpha_ref)
        alpha_diff_stored_ref = abs(stored_alpha - alpha_ref)
        df_diff = abs(df_prod - df_ref)
        prod_met_vec = r_prod["metrics"][0, arm_idx, :]
        met_diffs_prod = {m: abs(float(prod_met_vec[i]) - sc_ref[m]) for i, m in enumerate(rc.METRICS)}
        met_diffs_stored = {m: abs(float(stored_met[i]) - sc_ref[m]) for i, m in enumerate(rc.METRICS)}
        max_met_diff_prod = max(met_diffs_prod.values())
        max_met_diff_stored = max(met_diffs_stored.values())

        # Algebraic component closures
        comp_energy_closure = abs(sc_ref["energy_nmse"] - (sc_ref["mean_energy"] + sc_ref["temp_energy"]))
        comp_align_closure = abs(sc_ref["alignment_nmse"] - (sc_ref["mean_align"] + sc_ref["temp_align"]))
        offset_closure = abs(sc_ref["nmse_centered_P"] - (sc_ref["zero_nmse"] + sc_ref["temp_energy"] + sc_ref["temp_align"]))

        ok = (
            pred_max_diff <= 1e-10
            and alpha_diff_prod_ref <= 1e-6
            and alpha_diff_stored_ref <= 1e-4
            and df_diff <= 1e-6
            and max_met_diff_prod <= 1e-10
            and max_met_diff_stored <= 2e-5
            and comp_energy_closure <= 1e-12
            and comp_align_closure <= 1e-12
            and offset_closure <= 1e-12
        )
        n_compared += 1
        if not ok:
            n_failed += 1
        results.append({
            "id": cid,
            "status": "PASS" if ok else "FAIL",
            "grid": grid,
            "namespace": ns,
            "rep": rep,
            "alloc_index": ai,
            "label": alloc["label"],
            "condition": cname,
            "draw": d,
            "arm": arm,
            "alpha_ref": alpha_ref,
            "alpha_prod": alpha_prod,
            "alpha_stored_f32": stored_alpha,
            "alpha_diff_prod_ref": alpha_diff_prod_ref,
            "alpha_diff_stored_ref": alpha_diff_stored_ref,
            "df_ref": df_ref,
            "df_prod": df_prod,
            "df_diff": df_diff,
            "pred_max_abs_diff": pred_max_diff,
            "max_metric_diff_prod_f64": max_met_diff_prod,
            "max_metric_diff_stored_f32": max_met_diff_stored,
            "nmse_ref": sc_ref["nmse"],
            "nmse_centered_P_ref": sc_ref["nmse_centered_P"],
            "mean_energy": sc_ref["mean_energy"],
            "temp_energy": sc_ref["temp_energy"],
            "mean_align": sc_ref["mean_align"],
            "temp_align": sc_ref["temp_align"],
            "comp_energy_closure": comp_energy_closure,
            "comp_align_closure": comp_align_closure,
            "offset_closure": offset_closure,
        })
        print(f"[replay] {cid}: {'PASS' if ok else 'FAIL'} pred_diff={pred_max_diff:.2e} "
              f"f64_met_diff={max_met_diff_prod:.2e} f32_met_diff={max_met_diff_stored:.2e} "
              f"df_diff={df_diff:.2e}", flush=True)

    # Ensure zero skipped and all required dimensions covered
    all_dims_ok = (
        n_executed == len(planned)
        and n_compared == len(planned)
        and n_skipped == 0
        and n_failed == 0
        and "common_balanced_strong_F1_A_C" in seen_tags
        and "repaired_correlated_participant_varying" in seen_tags
        and "null" in seen_tags
        and "planted" in seen_tags
        and all(l in seen_tags for l in ("N3", "N6", "N9"))
        and all(ns in seen_tags for ns in ("test", "reference"))
        and all(a in seen_tags for a in ("A", "H", "C_rho0.01", "fixed_norm100", "CV_1SE"))
    )

    out = {
        "schema": "icme-r12i-0be-independent-replay-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": float(time.time() - t0),
        "coverage_manifest": manifest_path.name,
        "status": "PASS" if all_dims_ok else "FAIL",
        "counts": {
            "planned": len(planned),
            "executed": n_executed,
            "independently_compared": n_compared,
            "skipped": n_skipped,
            "failed": n_failed,
        },
        "max_pred_abs_diff": max(r.get("pred_max_abs_diff", 0.0) for r in results),
        "max_df_abs_diff": max(r.get("df_diff", 0.0) for r in results),
        "max_alpha_diff_prod_f64": max(r.get("alpha_diff_prod_ref", 0.0) for r in results),
        "max_alpha_diff_stored_f32": max(r.get("alpha_diff_stored_ref", 0.0) for r in results),
        "max_metric_diff_prod_f64": max(r.get("max_metric_diff_prod_f64", 0.0) for r in results),
        "max_metric_diff_stored_f32": max(r.get("max_metric_diff_stored_f32", 0.0) for r in results),
        "cases": results,
    }
    (AUDIT_DIR / "R12I_0BE_INDEPENDENT_REPLAY.json").write_text(
        json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"[0B.E replay] {out['status']} planned={len(planned)} compared={n_compared} failed={n_failed}")
    return 0 if all_dims_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
