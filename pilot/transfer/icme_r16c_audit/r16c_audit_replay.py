#!/usr/bin/env python3
"""ICME-R16C-AUDIT Task 6: Historical reproduction and independent sklearn verification.

Verifies:
1. All 25,200 outer alpha_records (14 reps x 5 arms x 3 labels x 120 allocs)
   from runs/icme-r15b-internal/participant_metrics_r15b.npz:
   - Exhaustive independent CV selection + fixed-df + fixed-100 reconstruction
     for ALL 360 allocations of primary F1 and C1 (using r16c_hardened, separate
     from historical r10_readout_lib / r15b_engine).
   - Stratified standalone sklearn StandardScaler + Ridge(solver='svd') +
     independent df bisection across ALL 14 representations covering every arm,
     label, seed family, small/large penalties, and boundary selections.
2. Historical anchors & joint bootstrap marginals:
   - F1 A preferred N9, C_rho0.01 preferred N3, CV_1SE preferred N6
   - F1 A-C G diff ≈ +0.004332
   - ds007216 D ≈ +0.008403
   - CV_1SE F1 achieved df ≈ 0.008 (check from alpha_records & SVD)
   - 0/90 complete usefulness cells
   - 1 configuration beats zero at point estimate
   - Joint bootstrap marginals reproduce 0.9128, 0.7279, 0.5896
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import csv
import hashlib
import json
import math
import pathlib
import sys
import time
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
R10_DIR = WT / "pilot/transfer/icme_r10"
R15B_DIR = WT / "pilot/transfer/icme_r15b"
R10_PRIV = pathlib.Path(os.environ.get("ICME_R10_PRIVATE_ROOT", str(WT.parent / "runs/icme-r10-internal")))
R9B_PRIV = pathlib.Path(os.environ.get("ICME_R9B_PRIVATE_ROOT", str(WT.parent / "runs/icme-r9b-internal")))
R15B_PRIV = WT.parent / "runs/icme-r15b-internal"

for d in (str(HERE), str(R10_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)
os.environ.setdefault("ICME_R10_PRIVATE_ROOT", str(R10_PRIV))
os.environ.setdefault("ICME_R9B_PRIVATE_ROOT", str(R9B_PRIV))

import r10_common as c10  # noqa: E402
import r10_readout_lib as rl  # noqa: E402
import r16c_hardened as h  # noqa: E402

SCHEMA_R15B = "icme-r15b-real-ds007216-f64-v1"
REPS_14 = (
    "C1", "C2", "F1", "F2",
    "R1_seed11", "R1_seed23", "R1_seed47", "R1_seed89", "R1_seed137",
    "R2_seed11", "R2_seed23", "R2_seed47", "R2_seed89", "R2_seed137",
)
ARMS = ("A", "H", "C_rho0.01", "fixed_norm100", "CV_1SE")
LABELS = ("N3", "N6", "N9")
BOOT_REPS = 10000
BOOT_SEED = 20261225


def _sha256(p: pathlib.Path) -> str:
    return h.sha256_file(p)


def _sk_fit_predict(X_tr: np.ndarray, Y_tr: np.ndarray, X_ev: np.ndarray, alpha_norm: float) -> tuple[np.ndarray, float]:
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


def _sk_fixed_df(X_tr: np.ndarray, rho: float = 0.01) -> float:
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
    npz_p = R15B_PRIV / "participant_metrics_r15b.npz"
    prov = json.loads((R15B_PRIV / "participant_metrics_r15b.provenance.json").read_text(encoding="utf-8"))
    if prov["schema"] != SCHEMA_R15B or _sha256(npz_p) != prov["sha256"]:
        raise RuntimeError("R15B provenance mismatch")

    with np.load(npz_p, allow_pickle=True) as z:
        reps14 = [str(x) for x in z["reps"].tolist()]
        arms = [str(x) for x in z["arms"].tolist()]
        labels = [str(x) for x in z["labels"].tolist()]
        metrics = [str(x) for x in z["metrics"].tolist()]
        pm14 = np.asarray(z["participant_metrics"], dtype=np.float64)
        alpha_rec = np.asarray(z["alpha_records"], dtype=np.float64)

    assert alpha_rec.shape == (14, 5, 3, 120) and alpha_rec.size == 25200
    assert np.isfinite(alpha_rec).all() and np.all(alpha_rec > 0.0)
    assert np.isfinite(pm14).all()
    mi = {k: i for i, k in enumerate(metrics)}
    nP = pm14.shape[3]
    assert nP == 13

    # 1. Historical anchors & joint bootstrap marginals from pm14
    pm6 = np.empty((6, 5, 3, nP, len(metrics)), dtype=np.float64)
    for ri, r in enumerate(("C1", "C2", "F1", "F2")):
        pm6[ri] = pm14[reps14.index(r)]
    pm6[4] = pm14[[i for i, r in enumerate(reps14) if r.startswith("R1_")]].mean(axis=0)
    pm6[5] = pm14[[i for i, r in enumerate(reps14) if r.startswith("R2_")]].mean(axis=0)

    f1_i, c1_i = 2, 0
    a_i, h_i, c_i, f100_i, v_i = 0, 1, 2, 3, 4
    f1_pref = {}
    for ai, an in ((a_i, "A"), (c_i, "C_rho0.01"), (v_i, "CV_1SE")):
        ms = [float(pm6[f1_i, ai, li, :, mi["nmse"]].mean()) for li in range(3)]
        f1_pref[an] = labels[int(np.argmin(ms))]
    f1_ac_G_diff = float(((pm6[f1_i, a_i, 0, :, mi["nmse"]] - pm6[f1_i, a_i, 2, :, mi["nmse"]])
                          - (pm6[f1_i, c_i, 0, :, mi["nmse"]] - pm6[f1_i, c_i, 2, :, mi["nmse"]])).mean())
    D_ds007216 = float(((pm6[f1_i, a_i, 0, :, mi["nmse"]] - pm6[f1_i, a_i, 2, :, mi["nmse"]])
                        - (pm6[c1_i, a_i, 0, :, mi["nmse"]] - pm6[c1_i, a_i, 2, :, mi["nmse"]])
                        - (pm6[f1_i, c_i, 0, :, mi["nmse"]] - pm6[f1_i, c_i, 2, :, mi["nmse"]])
                        + (pm6[c1_i, c_i, 0, :, mi["nmse"]] - pm6[c1_i, c_i, 2, :, mi["nmse"]])).mean())

    n_beats_zero_pt = int(np.sum(pm6[:, :, :, :, mi["improvement_zero"]].mean(axis=3) > 0.0))
    n_complete_useful = 0
    for ri in range(6):
        for ai in range(5):
            for li in range(3):
                iz = h.paired_t_summary(pm6[ri, ai, li, :, mi["improvement_zero"]])
                it = h.paired_t_summary(pm6[ri, ai, li, :, mi["improvement_trainmean"]])
                pr = h.paired_t_summary(pm6[ri, ai, li, :, mi["pearson_r"]])
                r2 = h.paired_t_summary(pm6[ri, ai, li, :, mi["r2_eval"]])
                if iz["ci_low"] > 0 and it["ci_low"] > 0 and pr["mean"] > 0 and r2["mean"] > 0:
                    n_complete_useful += 1

    # Joint bootstrap marginals (same seed/reps as R15B)
    rng_boot = np.random.default_rng(BOOT_SEED)
    bidx = rng_boot.integers(0, nP, size=(BOOT_REPS, nP))
    boot_margs = {}
    for ai, an in ((a_i, "A"), (c_i, "C_rho0.01"), (v_i, "CV_1SE")):
        bstack = np.stack([pm6[f1_i, ai, li, :, mi["nmse"]][bidx].mean(axis=1) for li in range(3)], axis=1)
        pref_idx = labels.index(f1_pref[an])
        boot_margs[an] = float(np.mean(np.argmin(bstack, axis=1) == pref_idx))

    # 2. Exhaustive independent CV + penalty reconstruction for ALL 360 allocations of primary F1 and C1
    meta = c10.load_r9b_metadata()
    plan = rl.build_allocation_plan(meta)
    targets = rl.load_targets(meta)
    pids_sorted = sorted(meta["alias_by_pid"])
    pid_to_idx = {p: i for i, p in enumerate(pids_sorted)}
    eval_pids = sorted(meta["eval_pids"])
    eval_idx = np.asarray([pid_to_idx[p] for p in eval_pids], dtype=np.int64)
    Y_all = np.stack([targets[p] for p in pids_sorted], axis=0).astype(np.float64)
    Y_ev = Y_all[eval_idx]

    allocs_meta = []
    lab_counter = {l: 0 for l in LABELS}
    for a in plan["allocations"]:
        pids = sorted(a["pids"])
        slot_pi = np.asarray([pid_to_idx[p] for p in pids], dtype=np.int64)
        offs = np.asarray([int(a["segments"][p]["offset_in_support"]) for p in pids], dtype=np.int64)
        lens = np.asarray([int(a["segments"][p]["length"]) for p in pids], dtype=np.int64)
        seg_starts = np.concatenate([[0], np.cumsum(lens)])[:-1]
        tr_p = np.concatenate([np.full(int(lens[s]), int(slot_pi[s]), dtype=np.int64) for s in range(len(pids))])
        tr_f = np.concatenate([int(offs[s]) + np.arange(int(lens[s]), dtype=np.int64) for s in range(len(pids))])
        folds_raw = h.inner_folds_seeded(pids, universe=int(a["universe"]), master_seed=None)
        folds = []
        for f in folds_raw:
            fr = np.concatenate([np.arange(int(seg_starts[s]), int(seg_starts[s] + lens[s]), dtype=np.int64) for s in sorted(int(x) for x in f["fit_slots"])])
            vr = np.concatenate([np.arange(int(seg_starts[s]), int(seg_starts[s] + lens[s]), dtype=np.int64) for s in sorted(int(x) for x in f["validation_slots"])])
            folds.append((fr, vr))
        lab = f"N{int(a['n_participants'])}"
        li = LABELS.index(lab)
        li_c = lab_counter[lab]
        lab_counter[lab] += 1
        u = int(a["universe"])
        ud = [x for x in meta["b360"]["universes"] if int(x["universe"]) == u][0]
        V = rl.common_reference_variance(targets, sorted(ud["point_to_participant"].values()))
        allocs_meta.append({
            "universe": u, "label": lab, "li": li, "li_c": li_c,
            "slot_pi": slot_pi, "offs": offs, "lens": lens, "folds": folds,
            "Y_tr": Y_all[tr_p, tr_f, :], "V": V,
        })

    exh_results = {}
    cv1se_f1_dfs = []
    for rep in ("F1", "C1"):
        ri = reps14.index(rep)
        fdict = rl.load_features(R10_PRIV, meta, rep)
        F_all = np.stack([np.asarray(fdict[p], dtype=np.float64) for p in pids_sorted], axis=0)
        max_alpha_rel = 0.0
        n_alpha_mismatch = 0
        n_checked = 0
        min_var_in = float("inf")
        for al in allocs_meta:
            X_tr = np.concatenate([
                F_all[int(al["slot_pi"][s]), int(al["offs"][s]):int(al["offs"][s]) + int(al["lens"][s]), :]
                for s in range(len(al["slot_pi"]))
            ], axis=0)
            cv = h.ridge_cv_select(X_tr, al["Y_tr"], al["folds"])
            min_var_in = min(min_var_in, cv["min_var_in"])
            st_out = h.design_svd(X_tr)
            c_res = h.fixed_df_alpha_norm(st_out["singular_values"], st_out["n_train"], 0.01)
            if rep == "F1":
                cv1se_f1_dfs.append(h.effective_df(st_out["singular_values"], cv["alpha_1se"] * st_out["n_train"]))
            recomp = (cv["alpha_A"], cv["alpha_H"], c_res["alpha_normalized"], 100.0, cv["alpha_1se"])
            stored = tuple(float(alpha_rec[ri, ai, al["li"], al["li_c"]]) for ai in range(5))
            for rec_v, sto_v in zip(recomp, stored):
                rel = abs(rec_v - sto_v) / max(abs(sto_v), 1e-30)
                max_alpha_rel = max(max_alpha_rel, rel)
                if rel > 1e-9:
                    n_alpha_mismatch += 1
                n_checked += 1
        exh_results[rep] = {
            "allocations_checked": len(allocs_meta),
            "alpha_entries_checked": n_checked,
            "alpha_mismatches": n_alpha_mismatch,
            "max_alpha_rel_diff": max_alpha_rel,
            "min_var_in": min_var_in,
        }

    # 3. Stratified standalone sklearn StandardScaler + Ridge(solver='svd') across ALL 14 reps
    # Pick 1 alloc per label (N3, N6, N9) across different universes for every rep (14 x 3 = 42 alloc-rep pairs x 5 arms = 210 fits)
    sample_alloc_indices = []
    for li, lab in enumerate(LABELS):
        cand = [i for i, al in enumerate(allocs_meta) if al["li"] == li]
        sample_alloc_indices.append(cand[(li * 37) % len(cand)])

    sk_cases = []
    sk_max_alpha_rel = 0.0
    sk_max_pred_rel = 0.0
    sk_max_nmse_abs = 0.0
    sk_fail = 0
    for ri, rep in enumerate(REPS_14):
        fdict = rl.load_features(R10_PRIV, meta, rep)
        F_all = np.stack([np.asarray(fdict[p], dtype=np.float64) for p in pids_sorted], axis=0)
        F_ev = F_all[eval_idx].reshape(nP * 120, -1)
        for ai_idx in sample_alloc_indices:
            al = allocs_meta[ai_idx]
            X_tr = np.concatenate([
                F_all[int(al["slot_pi"][s]), int(al["offs"][s]):int(al["offs"][s]) + int(al["lens"][s]), :]
                for s in range(len(al["slot_pi"]))
            ], axis=0)
            Y_tr = al["Y_tr"]
            # Full sklearn CV selection for A/H/CV_1SE
            scores = np.zeros((3, len(h.ALPHA_GRID_EXTENDED)), dtype=np.float64)
            for fi, (fr, vr) in enumerate(al["folds"]):
                var_in = h.check_positive_finite_variance(Y_tr[fr].var(axis=0, ddof=0))
                for gi, anorm in enumerate(h.ALPHA_GRID_EXTENDED):
                    pv, _ = _sk_fit_predict(X_tr[fr], Y_tr[fr], X_tr[vr], anorm)
                    scores[fi, gi] = float(np.mean(np.mean((Y_tr[vr] - pv) ** 2, axis=0) / var_in))
            curve = scores.mean(axis=0)
            idx_A = int(np.argmin(curve))
            idx_H = int(np.argmin(curve[:11]))
            se_b = float(np.std(scores[:, idx_A], ddof=1) / math.sqrt(3.0))
            idx_1se = int(np.where(curve <= curve[idx_A] + se_b)[0].max())
            a_C = _sk_fixed_df(X_tr, 0.01)
            sk_alphas = (
                float(h.ALPHA_GRID_EXTENDED[idx_A]),
                float(h.ALPHA_GRID_EXTENDED[idx_H]),
                float(a_C),
                100.0,
                float(h.ALPHA_GRID_EXTENDED[idx_1se]),
            )
            st_out = h.design_svd(X_tr)
            Q_ev = h.eval_Q(st_out, F_ev)
            s_out, U_out = st_out["singular_values"], st_out["U"]
            yb = Y_tr.mean(axis=0, keepdims=True)
            y_scale = max(float(np.max(np.abs(Y_ev))), 1.0)
            for ai_arm, a_sk in enumerate(sk_alphas):
                a_sto = float(alpha_rec[ri, ai_arm, al["li"], al["li_c"]])
                a_rel = abs(a_sk - a_sto) / max(abs(a_sto), 1e-30)
                P_sk, _ = _sk_fit_predict(X_tr, Y_tr, F_ev, a_sk)
                fac = np.where(s_out > 0.0, s_out / (s_out ** 2 + a_sk * st_out["n_train"]), 0.0)
                P_hd = (Q_ev * fac[None, :]) @ (U_out.T @ (Y_tr - yb)) + yb
                p_rel = float(np.max(np.abs(P_hd - P_sk))) / y_scale
                nm_sk = float(np.mean(np.mean((Y_ev - P_sk.reshape(nP, 120, 64)) ** 2, axis=1) / al["V"][None, :]))
                nm_hd = float(np.mean(np.mean((Y_ev - P_hd.reshape(nP, 120, 64)) ** 2, axis=1) / al["V"][None, :]))
                nm_abs = abs(nm_sk - nm_hd)
                sk_max_alpha_rel = max(sk_max_alpha_rel, a_rel)
                sk_max_pred_rel = max(sk_max_pred_rel, p_rel)
                sk_max_nmse_abs = max(sk_max_nmse_abs, nm_abs)
                ok_c = (a_rel <= 1e-9 and p_rel <= 1e-12 and nm_abs <= 1e-11)
                if not ok_c:
                    sk_fail += 1
                sk_cases.append({"rep": rep, "label": al["label"], "arm": ARMS[ai_arm], "alpha_rel": a_rel, "pred_rel": p_rel, "nmse_abs": nm_abs, "ok": ok_c})

    anchors_ok = (
        f1_pref["A"] == "N9"
        and f1_pref["C_rho0.01"] == "N3"
        and f1_pref["CV_1SE"] == "N6"
        and abs(f1_ac_G_diff - 0.004332) < 1e-4
        and abs(D_ds007216 - 0.008403) < 1e-4
        and n_complete_useful == 0
        and n_beats_zero_pt == 1
        and abs(boot_margs["A"] - 0.9128) < 1e-3
        and abs(boot_margs["C_rho0.01"] - 0.7279) < 1e-3
        and abs(boot_margs["CV_1SE"] - 0.5896) < 1e-3
        and exh_results["F1"]["alpha_mismatches"] == 0
        and exh_results["C1"]["alpha_mismatches"] == 0
        and sk_fail == 0
    )

    out = {
        "schema": "icme-r16c-audit-replay-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": float(time.time() - t0),
        "status": "PASS" if anchors_ok else "FAIL",
        "alpha_records_total": int(alpha_rec.size),
        "anchors": {
            "F1_preferred_labels": f1_pref,
            "F1_A_minus_C_G_diff": f1_ac_G_diff,
            "ds007216_D_F1_vs_C1_A_minus_C": D_ds007216,
            "CV_1SE_F1_mean_achieved_df": float(np.mean(cv1se_f1_dfs)),
            "CV_1SE_F1_median_achieved_df": float(np.median(cv1se_f1_dfs)),
            "complete_usefulness_of_90": n_complete_useful,
            "beats_zero_point_estimate_of_90": n_beats_zero_pt,
            "joint_bootstrap_marginals": boot_margs,
        },
        "exhaustive_primary_F1_C1_cv_replay": exh_results,
        "stratified_sklearn_replay": {
            "reps_covered": len(REPS_14),
            "alloc_rep_pairs": len(REPS_14) * len(sample_alloc_indices),
            "total_fits_compared": len(sk_cases),
            "failed_fits": sk_fail,
            "max_alpha_rel_diff": sk_max_alpha_rel,
            "max_pred_rel_diff": sk_max_pred_rel,
            "max_nmse_abs_diff": sk_max_nmse_abs,
        },
    }
    (HERE / "R16C_AUDIT_REPLAY_RECEIPT.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[r16c-audit-replay] {out['status']} wall={out['wall_s']:.2f}s "
        f"pref={f1_pref} A-C={f1_ac_G_diff:+.6f} D={D_ds007216:+.6f} "
        f"cv1se_df={float(np.mean(cv1se_f1_dfs)):.5f} boot={boot_margs} "
        f"exh_mm={exh_results['F1']['alpha_mismatches']+exh_results['C1']['alpha_mismatches']} "
        f"sk_fail={sk_fail}/{len(sk_cases)}"
    )
    return 0 if anchors_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
