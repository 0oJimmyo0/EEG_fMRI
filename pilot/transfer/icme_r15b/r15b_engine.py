#!/usr/bin/env python3
"""ICME-R15B exact float64 real-data ds007216 B360 engine.

Evaluates ALL 14 cached representations (C1, C2, F1, F2, R1x5, R2x5) x 360 B360
allocations x 5 readout arms (A, H, C_rho0.01, fixed_norm100, CV_1SE) on the
previously exposed real ds007216 targets (read-only).

Computes exact float64 participant-level metrics (averaged over the 120
allocations per label for each of the 13 untouched evaluation participants) for:
  - Original P
  - Intercept-preserving P_offset = P - mean_t(P) + Ybar_allocated_train
  - Prediction centering Pc = P - mean_t(P)
and full 4-term + mean-offset sub-decomposition + Pearson r invariance check.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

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
R10_DIR = WT / "pilot/transfer/icme_r10"
R12H_DIR = WT / "pilot/transfer/icme_r12h"
R10_PRIV = pathlib.Path(os.environ.get("ICME_R10_PRIVATE_ROOT", str(WT.parent / "runs/icme-r10-internal")))
R9B_PRIV = pathlib.Path(os.environ.get("ICME_R9B_PRIVATE_ROOT", str(WT.parent / "runs/icme-r9b-internal")))
PRIV_OUT = WT.parent / "runs/icme-r15b-internal"

for d in (R10_DIR, R12H_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
os.environ.setdefault("ICME_R10_PRIVATE_ROOT", str(R10_PRIV))
os.environ.setdefault("ICME_R9B_PRIVATE_ROOT", str(R9B_PRIV))

import r10_common as c10  # noqa: E402
import r10_readout_lib as rl  # noqa: E402
import r12h_engine as eng  # noqa: E402

SCHEMA = "icme-r15b-real-ds007216-f64-v1"
REPS_14 = (
    "C1", "C2", "F1", "F2",
    "R1_seed11", "R1_seed23", "R1_seed47", "R1_seed89", "R1_seed137",
    "R2_seed11", "R2_seed23", "R2_seed47", "R2_seed89", "R2_seed137",
)
ARMS = ("A", "H", "C_rho0.01", "fixed_norm100", "CV_1SE")
LABELS = ("N3", "N6", "N9")
ALPHA_GRID = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)
ALPHA_GRID_HIST = ALPHA_GRID[:11]

METRICS = (
    "nmse", "energy_nmse", "alignment_nmse", "zero_nmse", "trainmean_nmse",
    "improvement_zero", "improvement_trainmean", "pearson_r", "r2_eval",
    "mean_energy", "temp_energy", "mean_align", "temp_align",
    "ybar_train_sq", "feat_offset_sq", "ybar_feat_offset_cross",
    "mean_align_ybar", "mean_align_feat_offset",
    "nmse_offset", "improvement_zero_offset", "improvement_trainmean_offset", "r2_eval_offset",
    "nmse_pc", "improvement_zero_pc", "improvement_trainmean_pc", "r2_eval_pc",
    "pearson_r_offset", "pearson_r_pc", "temp_pred_var", "offset_minus_pc_shift",
)
MIDX = {k: i for i, k in enumerate(METRICS)}


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    t0 = time.time()
    PRIV_OUT.mkdir(parents=True, exist_ok=True)
    out_npz = PRIV_OUT / "participant_metrics_r15b.npz"
    out_prov = PRIV_OUT / "participant_metrics_r15b.provenance.json"

    meta = c10.load_r9b_metadata()
    plan = rl.build_allocation_plan(meta)
    targets = rl.load_targets(meta)
    eval_pids = sorted(meta["eval_pids"])
    pids_sorted = sorted(meta["alias_by_pid"])
    pid_to_idx = {p: i for i, p in enumerate(pids_sorted)}
    eval_idx = np.asarray([pid_to_idx[p] for p in eval_pids], dtype=np.int64)

    Y_all = np.stack([targets[p] for p in pids_sorted], axis=0).astype(np.float64)  # (23,120,64)
    Y_ev = Y_all[eval_idx]  # (13,120,64)
    Y1 = Y_ev.mean(axis=1)  # (13,64)
    Y2 = (Y_ev * Y_ev).mean(axis=1)
    Y_temp = Y_ev - Y1[:, None, :]
    varY = np.maximum(Y2 - Y1 * Y1, 0.0)
    varY_safe = np.where(varY <= 1e-24, 1.0, varY)

    # Precompute common-reference V per universe (10 universes)
    V_by_u = {}
    for ud in meta["b360"]["universes"]:
        u = int(ud["universe"])
        core_pids = sorted(ud["point_to_participant"].values())
        V_by_u[u] = rl.common_reference_variance(targets, core_pids)

    # Precompute allocation geometry
    allocs = []
    for ai, a in enumerate(plan["allocations"]):
        pids = sorted(a["pids"])
        slot_pi = np.asarray([pid_to_idx[p] for p in pids], dtype=np.int64)
        offs = np.asarray([int(a["segments"][p]["offset_in_support"]) for p in pids], dtype=np.int64)
        lens = np.asarray([int(a["segments"][p]["length"]) for p in pids], dtype=np.int64)
        seg_starts = np.concatenate([[0], np.cumsum(lens)])[:-1]
        tr_p = np.concatenate([np.full(int(lens[s]), int(slot_pi[s]), dtype=np.int64) for s in range(len(pids))])
        tr_f = np.concatenate([int(offs[s]) + np.arange(int(lens[s]), dtype=np.int64) for s in range(len(pids))])
        folds_raw = rl.inner_folds_for_universe(int(a["universe"]), pids)
        folds = []
        for f in folds_raw:
            fr = np.concatenate([np.arange(int(seg_starts[s]), int(seg_starts[s] + lens[s]), dtype=np.int64) for s in sorted(int(x) for x in f["fit_slots"])])
            vr = np.concatenate([np.arange(int(seg_starts[s]), int(seg_starts[s] + lens[s]), dtype=np.int64) for s in sorted(int(x) for x in f["validation_slots"])])
            folds.append((fr, vr))
        Y_tr = Y_all[tr_p, tr_f, :]
        allocs.append({
            "ai": ai, "universe": int(a["universe"]),
            "label": f"N{int(a['n_participants'])}",
            "slot_pi": slot_pi, "offs": offs, "lens": lens,
            "folds": folds, "Y_tr": Y_tr, "ybar": Y_tr.mean(axis=0),
        })

    nR, nA, nL, nP, nM = len(REPS_14), len(ARMS), len(LABELS), len(eval_pids), len(METRICS)
    accum = np.zeros((nR, nA, nL, nP, nM), dtype=np.float64)
    counts = np.zeros((nR, nA, nL), dtype=np.int64)
    alpha_records = np.zeros((nR, nA, nL, 120), dtype=np.float64)
    max_closure = 0.0
    max_r_invar = 0.0
    grid_arr = np.asarray(ALPHA_GRID, dtype=np.float64)

    for ri, rep in enumerate(REPS_14):
        tr0 = time.time()
        fdict = rl.load_features(R10_PRIV, meta, rep)
        F_all = np.stack([np.asarray(fdict[p], dtype=np.float64) for p in pids_sorted], axis=0)
        F_ev = F_all[eval_idx].reshape(nP * 120, -1)
        lab_idx_counter = {l: 0 for l in LABELS}

        for al in allocs:
            u = al["universe"]
            lab = al["label"]
            li = LABELS.index(lab)
            li_c = lab_idx_counter[lab]
            lab_idx_counter[lab] += 1
            V = V_by_u[u]
            V2 = V[None, :]
            Y_tr = al["Y_tr"]
            yb = al["ybar"]
            yb2 = yb[None, :]

            X_tr = np.concatenate([
                F_all[int(al["slot_pi"][s]), int(al["offs"][s]):int(al["offs"][s]) + int(al["lens"][s]), :]
                for s in range(len(al["slot_pi"]))
            ], axis=0)
            n_tr = float(X_tr.shape[0])

            # Inner 3-fold CV curves (exact R10/R12H rule)
            scores = np.zeros((3, len(ALPHA_GRID)), dtype=np.float64)
            for fi, (fr, vr) in enumerate(al["folds"]):
                Xf, Yf = X_tr[fr], Y_tr[fr]
                Xv, Yv = X_tr[vr], Y_tr[vr]
                st_in = eng.design_svd(Xf)
                Qv = eng.eval_Q(st_in, Xv)
                s_in = st_in["singular_values"]
                U_in = st_in["U"]
                n_fit = float(st_in["n_train"])
                Yc_f = Yf - Yf.mean(axis=0, keepdims=True)
                yf_mean = Yf.mean(axis=0, keepdims=True)
                var_in = Yf.var(axis=0, ddof=0)
                Uy = U_in.T @ Yc_f  # (r, 64)
                pos = s_in > 0.0
                for g_i, anorm in enumerate(ALPHA_GRID):
                    alpha_act = float(anorm) * n_fit
                    fac = np.zeros_like(s_in)
                    fac[pos] = s_in[pos] / (s_in[pos] ** 2 + alpha_act)
                    pv = (Qv * fac[None, :]) @ Uy + yf_mean
                    scores[fi, g_i] = float(np.mean(np.mean((Yv - pv) ** 2, axis=0) / var_in))

            curve = scores.mean(axis=0)
            idx_A = int(np.argmin(curve))
            idx_H = int(np.argmin(curve[:len(ALPHA_GRID_HIST)]))
            se_best = float(np.std(scores[:, idx_A], ddof=1) / math.sqrt(3.0))
            idx_1se = int(np.where(curve <= curve[idx_A] + se_best)[0].max())

            # Outer SVD once per allocation
            st_out = eng.design_svd(X_tr)
            Q_ev = eng.eval_Q(st_out, F_ev)
            s_out = st_out["singular_values"]
            U_out = st_out["U"]
            Uy_out = U_out.T @ (Y_tr - yb2)
            c_alpha_norm = float(eng.fixed_df_alpha(s_out, 0.01 * n_tr)["alpha_actual"] / n_tr)
            sel_alphas = (
                float(ALPHA_GRID[idx_A]),
                float(ALPHA_GRID[idx_H]),
                c_alpha_norm,
                100.0,
                float(ALPHA_GRID[idx_1se]),
            )
            pos_out = s_out > 0.0

            # Precompute baseline metrics (independent of arm)
            zero_p = np.mean(Y2 / V2, axis=1)
            tm_p = np.mean((Y2 - 2.0 * yb2 * Y1 + yb2 * yb2) / V2, axis=1)
            yb_sq_p = np.full(nP, float(np.mean((yb2 * yb2) / V2)), dtype=np.float64)
            ma_yb_p = np.mean((-2.0 * Y1 * yb2) / V2, axis=1)
            shift_p = yb_sq_p + ma_yb_p

            for ai_arm, anorm in enumerate(sel_alphas):
                alpha_records[ri, ai_arm, li, li_c] = anorm
                alpha_act = anorm * n_tr
                fac = np.zeros_like(s_out)
                fac[pos_out] = s_out[pos_out] / (s_out[pos_out] ** 2 + alpha_act)
                P = ((Q_ev * fac[None, :]) @ Uy_out + yb2).reshape(nP, 120, 64)
                P1 = P.mean(axis=1)
                Pc = P - P1[:, None, :]
                Poff = Pc + yb2[None, :, :]
                dP = P1 - yb2

                mse_o = np.mean((Y_ev - P) ** 2, axis=1)
                mse_off = np.mean((Y_ev - Poff) ** 2, axis=1)
                mse_pc = np.mean((Y_ev - Pc) ** 2, axis=1)

                nmse_o = np.mean(mse_o / V2, axis=1)
                nmse_off = np.mean(mse_off / V2, axis=1)
                nmse_pc = np.mean(mse_pc / V2, axis=1)

                en_p = np.mean(np.mean(P * P, axis=1) / V2, axis=1)
                al_p = np.mean(-2.0 * np.mean(Y_ev * P, axis=1) / V2, axis=1)
                me_p = np.mean((P1 * P1) / V2, axis=1)
                te_p = np.mean(np.mean(Pc * Pc, axis=1) / V2, axis=1)
                ma_p = np.mean((-2.0 * Y1 * P1) / V2, axis=1)
                ta_p = np.mean(-2.0 * np.mean(Y_temp * Pc, axis=1) / V2, axis=1)
                fo_sq_p = np.mean((dP * dP) / V2, axis=1)
                yb_fo_p = np.mean((2.0 * yb2 * dP) / V2, axis=1)
                ma_fo_p = np.mean((-2.0 * Y1 * dP) / V2, axis=1)

                def _r_and_r2(Pred, mse_mat):
                    pr1 = Pred.mean(axis=1, keepdims=True)
                    pt = Pred - pr1
                    vp = np.mean(pt * pt, axis=1)
                    cov = np.mean(Y_temp * pt, axis=1)
                    den = np.sqrt(varY * np.maximum(vp, 0.0))
                    r = np.mean(np.where((vp <= 1e-24) | (den <= 1e-24), 0.0, cov / np.where(den <= 1e-24, 1.0, den)), axis=1)
                    r2 = np.mean(np.where(varY <= 1e-24, 0.0, 1.0 - mse_mat / varY_safe), axis=1)
                    return r, r2, np.mean(vp, axis=1)

                r_o, r2_o, vp_o = _r_and_r2(P, mse_o)
                r_off, r2_off, _ = _r_and_r2(Poff, mse_off)
                r_pc, r2_pc, _ = _r_and_r2(Pc, mse_pc)

                max_r_invar = max(max_r_invar, float(np.max(np.abs(r_off - r_o))), float(np.max(np.abs(r_pc - r_o))))
                max_closure = max(
                    max_closure,
                    float(np.max(np.abs(nmse_o - (zero_p + me_p + te_p + ma_p + ta_p)))),
                    float(np.max(np.abs(me_p - (yb_sq_p + fo_sq_p + yb_fo_p)))),
                    float(np.max(np.abs(ma_p - (ma_yb_p + ma_fo_p)))),
                    float(np.max(np.abs((nmse_off - nmse_pc) - shift_p))),
                )

                vec = np.stack([
                    nmse_o, en_p, al_p, zero_p, tm_p,
                    zero_p - nmse_o, tm_p - nmse_o, r_o, r2_o,
                    me_p, te_p, ma_p, ta_p,
                    yb_sq_p, fo_sq_p, yb_fo_p, ma_yb_p, ma_fo_p,
                    nmse_off, zero_p - nmse_off, tm_p - nmse_off, r2_off,
                    nmse_pc, zero_p - nmse_pc, tm_p - nmse_pc, r2_pc,
                    r_off, r_pc, vp_o, shift_p,
                ], axis=1)
                accum[ri, ai_arm, li] += vec
                counts[ri, ai_arm, li] += 1

        print(f"[r15b-engine] {rep} done in {time.time()-tr0:.1f}s max_cl={max_closure:.2e}", flush=True)

    for ri in range(nR):
        for ai_arm in range(nA):
            for li in range(nL):
                assert counts[ri, ai_arm, li] == 120
                accum[ri, ai_arm, li] /= 120.0

    np.savez(
        out_npz,
        schema=np.asarray(SCHEMA),
        reps=np.asarray(REPS_14),
        arms=np.asarray(ARMS),
        labels=np.asarray(LABELS),
        metrics=np.asarray(METRICS),
        participant_metrics=accum,
        alpha_records=alpha_records,
        max_closure=np.float64(max_closure),
        max_r_invar=np.float64(max_r_invar),
    )
    prov = {
        "schema": SCHEMA,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": float(time.time() - t0),
        "sha256": _sha256(out_npz),
        "max_closure": max_closure,
        "max_r_invariance_diff": max_r_invar,
        "n_eval_participants": nP,
        "n_allocations_per_label": 120,
    }
    out_prov.write_text(json.dumps(prov, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[r15b-engine] SAVED {out_npz.name} wall={prov['wall_s']:.1f}s max_cl={max_closure:.2e} max_r_inv={max_r_invar:.2e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
