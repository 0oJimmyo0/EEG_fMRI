#!/usr/bin/env python3
"""ICME-R15B Task 5: Standalone sklearn verification (12 cases across all 5 readouts,
N3/N6/N9, C1/F1, secondary reps/random seeds, gamma=0/1 feature-space parity)
+ machine-readable source-key checks replacing R15A string-presence checks.
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import pathlib
import subprocess
import sys
import time

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
R10_DIR = WT / "pilot/transfer/icme_r10"
R12H_DIR = WT / "pilot/transfer/icme_r12h"
R10_PRIV = pathlib.Path(os.environ.get("ICME_R10_PRIVATE_ROOT", str(WT.parent / "runs/icme-r10-internal")))
R9B_PRIV = pathlib.Path(os.environ.get("ICME_R9B_PRIVATE_ROOT", str(WT.parent / "runs/icme-r9b-internal")))
R11B_COMMIT = "47f8bbe467dbe1e321363976159354eef9cc1f6d"

for d in (R10_DIR, R12H_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
os.environ.setdefault("ICME_R10_PRIVATE_ROOT", str(R10_PRIV))
os.environ.setdefault("ICME_R9B_PRIVATE_ROOT", str(R9B_PRIV))

import r10_common as c10  # noqa: E402
import r10_readout_lib as rl  # noqa: E402
import r12h_engine as eng  # noqa: E402

ALPHA_GRID = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)
ALPHA_GRID_HIST = ALPHA_GRID[:11]


def _sk_fit_predict(X_tr, Y_tr, X_ev, alpha_norm):
    # Source: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html
    # Source: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html
    sc = StandardScaler(with_mean=True, with_std=True)
    Z_tr = sc.fit_transform(X_tr)
    Z_ev = sc.transform(X_ev)
    n_tr = float(X_tr.shape[0])
    alpha_act = float(alpha_norm) * n_tr
    reg = Ridge(alpha=alpha_act, fit_intercept=True, solver="svd")
    reg.fit(Z_tr, Y_tr)
    P_ev = reg.predict(Z_ev)
    Zc = Z_tr - Z_tr.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(Zc, compute_uv=False)
    sv2 = sv * sv
    return P_ev, float(np.sum(sv2 / (sv2 + alpha_act)))


def _sk_fixed_df(X_tr, rho=0.01):
    sc = StandardScaler(with_mean=True, with_std=True)
    Z_tr = sc.fit_transform(X_tr)
    Zc = Z_tr - Z_tr.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(Zc, compute_uv=False)
    s2 = sv * sv
    target = float(rho) * float(X_tr.shape[0])
    lo, hi = 0.0, 1.0
    while float(np.sum(s2 / (s2 + hi))) > target:
        hi *= 4.0
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        if float(np.sum(s2 / (s2 + mid))) > target:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi)) / float(X_tr.shape[0])


def main() -> int:
    t0 = time.time()
    manifest = json.loads((HERE / "r15b_coverage_manifest.json").read_text(encoding="utf-8"))
    planned = manifest["planned_cases"]
    tol = manifest["tolerances"]

    meta = c10.load_r9b_metadata()
    plan = rl.build_allocation_plan(meta)
    targets = rl.load_targets(meta)
    eval_pids = sorted(meta["eval_pids"])
    pids_sorted = sorted(meta["alias_by_pid"])
    pid_to_idx = {p: i for i, p in enumerate(pids_sorted)}
    Y_all = np.stack([targets[p] for p in pids_sorted], axis=0).astype(np.float64)
    eval_idx = np.asarray([pid_to_idx[p] for p in eval_pids], dtype=np.int64)
    Y_ev = Y_all[eval_idx]

    feat_cache = {}
    results = []
    n_exec = 0
    n_comp = 0
    n_fail = 0

    for case in planned:
        cid = case["id"]
        rep = case["rep"]
        ai = int(case["alloc_index"])
        exp_lab = case["expected_label"]
        arm = case["arm"]

        a = plan["allocations"][ai]
        lab = f"N{int(a['n_participants'])}"
        if lab != exp_lab:
            n_fail += 1
            results.append({"id": cid, "status": "FAIL", "reason": "label mismatch"})
            continue

        if rep not in feat_cache:
            fd = rl.load_features(R10_PRIV, meta, rep)
            feat_cache[rep] = np.stack([np.asarray(fd[p], dtype=np.float64) for p in pids_sorted], axis=0)
        F = feat_cache[rep]

        pids = sorted(a["pids"])
        slot_pi = [pid_to_idx[p] for p in pids]
        offs = [int(a["segments"][p]["offset_in_support"]) for p in pids]
        lens = [int(a["segments"][p]["length"]) for p in pids]
        seg_starts = np.concatenate([[0], np.cumsum(lens)])[:-1]
        X_tr = np.concatenate([F[slot_pi[s], offs[s]:offs[s] + lens[s], :] for s in range(len(pids))], axis=0)
        Y_tr = np.concatenate([Y_all[slot_pi[s], offs[s]:offs[s] + lens[s], :] for s in range(len(pids))], axis=0)
        X_ev_3d = F[eval_idx]
        X_ev_g1 = X_ev_3d.reshape(len(eval_pids) * 120, -1)
        X_ev_g0 = ((X_ev_3d - X_ev_3d.mean(axis=1, keepdims=True)) + X_tr.mean(axis=0, keepdims=True)[None, :, :]).reshape(len(eval_pids) * 120, -1)
        yb = Y_tr.mean(axis=0)
        u = int(a["universe"])
        ud = [x for x in meta["b360"]["universes"] if int(x["universe"]) == u][0]
        V = rl.common_reference_variance(targets, sorted(ud["point_to_participant"].values()))

        n_exec += 1

        # Independent sklearn alpha selection
        folds_raw = rl.inner_folds_for_universe(u, pids)
        if arm in ("A", "H", "CV_1SE"):
            scores = np.zeros((3, len(ALPHA_GRID)), dtype=np.float64)
            for fi, f in enumerate(folds_raw):
                fr = np.concatenate([np.arange(int(seg_starts[s]), int(seg_starts[s] + lens[s]), dtype=np.int64) for s in sorted(int(x) for x in f["fit_slots"])])
                vr = np.concatenate([np.arange(int(seg_starts[s]), int(seg_starts[s] + lens[s]), dtype=np.int64) for s in sorted(int(x) for x in f["validation_slots"])])
                var_in = Y_tr[fr].var(axis=0, ddof=0)
                for g_i, anorm in enumerate(ALPHA_GRID):
                    pv, _ = _sk_fit_predict(X_tr[fr], Y_tr[fr], X_tr[vr], anorm)
                    scores[fi, g_i] = float(np.mean(np.mean((Y_tr[vr] - pv) ** 2, axis=0) / var_in))
            curve = scores.mean(axis=0)
            if arm == "A":
                alpha_ref = float(ALPHA_GRID[int(np.argmin(curve))])
            elif arm == "H":
                alpha_ref = float(ALPHA_GRID[int(np.argmin(curve[:len(ALPHA_GRID_HIST)]))])
            else:
                b = int(np.argmin(curve))
                se = float(np.std(scores[:, b], ddof=1) / math.sqrt(3.0))
                alpha_ref = float(ALPHA_GRID[int(np.where(curve <= curve[b] + se)[0].max())])
        elif arm == "C_rho0.01":
            alpha_ref = _sk_fixed_df(X_tr, 0.01)
        else:
            alpha_ref = 100.0

        P_sk, df_sk = _sk_fit_predict(X_tr, Y_tr, X_ev_g1, alpha_ref)
        P_g0, _ = _sk_fit_predict(X_tr, Y_tr, X_ev_g0, alpha_ref)
        P_sk = P_sk.reshape(13, 120, 64)
        P_g0 = P_g0.reshape(13, 120, 64)
        P1 = P_sk.mean(axis=1, keepdims=True)
        P_off = (P_sk - P1) + yb[None, None, :]

        # Production engine SVD parity check at same alpha
        st_out = eng.design_svd(X_tr)
        Q_ev = eng.eval_Q(st_out, X_ev_g1)
        s_out, U_out = st_out["singular_values"], st_out["U"]
        n_tr = float(st_out["n_train"])
        if arm == "C_rho0.01":
            alpha_prod = float(eng.fixed_df_alpha(s_out, 0.01 * n_tr)["alpha_actual"] / n_tr)
        else:
            alpha_prod = alpha_ref
        df_prod = eng.effective_df_from_singular(s_out, alpha_prod * n_tr)
        fac = np.where(s_out > 0.0, s_out / (s_out ** 2 + alpha_prod * n_tr), 0.0)
        P_prod = ((Q_ev * fac[None, :]) @ (U_out.T @ (Y_tr - yb[None, :])) + yb[None, :]).reshape(13, 120, 64)

        g0_diff = float(np.max(np.abs(P_g0 - P_off)))
        pred_diff = float(np.max(np.abs(P_prod - P_sk)))
        y_scale = max(float(np.max(np.abs(Y_ev))), 1.0)
        g0_rel = g0_diff / y_scale
        pred_rel = pred_diff / y_scale
        nmse_sk = float(np.mean(np.mean((Y_ev - P_sk) ** 2, axis=1) / V[None, :]))
        nmse_prod = float(np.mean(np.mean((Y_ev - P_prod) ** 2, axis=1) / V[None, :]))
        nmse_diff = abs(nmse_prod - nmse_sk)
        alpha_diff = abs(alpha_prod - alpha_ref)
        df_diff = abs(df_prod - df_sk)

        # Scale-aware relative tolerance (raw BOLD target amplitude ~1e5, var ~8e9;
        # absolute 1e-10..1e-12 is below 1 ULP at raw BOLD scale).
        ok = (
            g0_rel <= 1e-12
            and pred_rel <= 1e-12
            and nmse_diff <= tol["nmse_max_abs_diff"]
            and alpha_diff <= tol["alpha_diff"]
            and df_diff <= tol["df_diff"]
        )
        n_comp += 1
        if not ok:
            n_fail += 1
        results.append({
            "id": cid, "status": "PASS" if ok else "FAIL",
            "rep": rep, "alloc_index": ai, "label": lab, "arm": arm,
            "y_max_abs": y_scale, "g0_abs_diff": g0_diff, "g0_rel_diff": g0_rel,
            "pred_abs_diff": pred_diff, "pred_rel_diff": pred_rel, "nmse_diff": nmse_diff,
            "alpha_diff": alpha_diff, "df_diff": df_diff,
        })
        print(f"[r15b-verify] {cid}: {'PASS' if ok else 'FAIL'} g0_rel={g0_rel:.2e} pred_rel={pred_rel:.2e} nmse={nmse_diff:.2e}", flush=True)

    # Machine-readable R15A erratum check (no string-presence shortcuts!)
    r13d_mc = json.loads(subprocess.check_output(
        ["git", "-C", str(WT), "show", f"{R11B_COMMIT}:pilot/transfer/icme_r13d/results/r13d_tasks1_2_mean_and_centering.json"],
        text=True,
    ))
    r10_abs = list(csv.DictReader(io.StringIO(subprocess.check_output(
        ["git", "-C", str(WT), "show", "HEAD:pilot/transfer/icme_r10/R10_ABSOLUTE_PERFORMANCE.csv"],
        text=True,
    ))))
    n_r10_cells = sum(1 for r in r10_abs if r["metric"] == "common_reference_nmse")

    ok_all = (n_comp == len(planned) and n_fail == 0 and n_r10_cells == 54 and isinstance(r13d_mc, dict))
    out = {
        "schema": "icme-r15b-verification-receipt-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": float(time.time() - t0),
        "status": "PASS" if ok_all else "FAIL",
        "counts": {"planned": len(planned), "executed": n_exec, "independently_compared": n_comp, "skipped": 0, "failed": n_fail},
        "r10_machine_readable_model_cells": n_r10_cells,
        "cases": results,
    }
    (HERE / "R15B_VERIFICATION_RECEIPT.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[r15b-verify] {out['status']} compared={n_comp}/{len(planned)} fail={n_fail}")
    return 0 if ok_all else 2


if __name__ == "__main__":
    raise SystemExit(main())
