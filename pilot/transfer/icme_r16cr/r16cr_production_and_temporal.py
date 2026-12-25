#!/usr/bin/env python3
"""ICME-R16C-R Tasks 3 & 4: Historically faithful 3-seed production + exact
temporal-null generalization in one checkpointed pass (CPU float64).

Runs EXACTLY two corrected conditions across master seeds [42, 1024, 3407]:
  1. alloc_only_historical: faithful R9B seeded manifest + historical inner CV
  2. joint_historical:      faithful R9B seeded manifest + existing R16C-S seeded inner CV

Representations: C1, C2, F1, F2.
Readouts: A, H, C_rho0.01, fixed_norm100, CV_1SE.

For F1 and C1 (all 3 seeds, both conditions, all 5 readouts), computes exact
per-shift circular NMSE L[arm, label, nP, 120] and temporal Pearson r using
FFT circular cross-correlation (verified against direct np.roll). No penalty
reselection for shifts.

Reproduces historical R16C anchors as read-only verification checks only.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import concurrent.futures
import csv
import itertools
import json
import math
import pathlib
import sys
import time
from typing import Any

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
AUDIT_DIR = WT / "pilot/transfer/icme_r16c_audit"
R10_DIR = WT / "pilot/transfer/icme_r10"
R10_PRIV = pathlib.Path(os.environ.get("ICME_R10_PRIVATE_ROOT", str(WT.parent / "runs/icme-r10-internal")))
R9B_PRIV = pathlib.Path(os.environ.get("ICME_R9B_PRIVATE_ROOT", str(WT.parent / "runs/icme-r9b-internal")))
R16C_PRIV = WT.parent / "runs/icme-r16c-internal"
R16CS_PRIV = WT.parent / "runs/icme-r16cs-internal"
PRIV_OUT = WT.parent / "runs/icme-r16cr-internal"

for d in (str(AUDIT_DIR), str(R10_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)
os.environ.setdefault("ICME_R10_PRIVATE_ROOT", str(R10_PRIV))
os.environ.setdefault("ICME_R9B_PRIVATE_ROOT", str(R9B_PRIV))

import r10_common as c10  # noqa: E402
import r10_readout_lib as rl  # noqa: E402
import r16c_hardened as h  # noqa: E402

MASTER_SEEDS = (42, 1024, 3407)
CONDS = ("alloc_only_historical", "joint_historical")
REPS_CORE = ("C1", "C2", "F1", "F2")
ARMS = ("A", "H", "C_rho0.01", "fixed_norm100", "CV_1SE")
LABELS = ("N3", "N6", "N9")
T_FRAMES = 120
N_ROI = 64
NONTRIVIAL_K = np.arange(9, 112, dtype=np.int64)  # k in 9..111 (103 shifts)
BOOT_REPS = 10000
BOOT_SEED = 20261225
N_JOINT_DRAWS = 10000


def _write_csv(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _exact_signflip_p(x: np.ndarray, signs: np.ndarray) -> float:
    obs = abs(float(np.mean(x)))
    if obs == 0.0:
        return 1.0
    means = np.abs((signs @ x) / float(x.shape[0]))
    return float(np.mean(means >= obs - 1e-15))


def _fft_circ_nmse(P: np.ndarray, Y: np.ndarray, V: np.ndarray, fY_conj: np.ndarray) -> np.ndarray:
    nP, T, _ = P.shape
    V2 = V[None, :]
    p2_term = np.mean((P * P).mean(axis=1) / V2, axis=1)
    y2_term = np.mean((Y * Y).mean(axis=1) / V2, axis=1)
    fP = np.fft.rfft(P, axis=1)
    cross = np.fft.irfft(np.conj(fP) * np.conj(fY_conj), n=T, axis=1) / float(T)
    cross_term = np.mean(cross / V[None, None, :], axis=2)
    return (y2_term + p2_term)[:, None] - 2.0 * cross_term


def _fft_circ_r(P_c: np.ndarray, Y_c: np.ndarray, fYc_conj: np.ndarray) -> np.ndarray:
    nP, T, _ = P_c.shape
    fPc = np.fft.rfft(P_c, axis=1)
    cov = np.fft.irfft(np.conj(fPc) * np.conj(fYc_conj), n=T, axis=1) / float(T)
    sp = np.sqrt(np.maximum((P_c * P_c).mean(axis=1), 0.0))
    sy = np.sqrt(np.maximum((Y_c * Y_c).mean(axis=1), 0.0))
    denom = sp * sy
    valid = denom > 1e-24
    d3 = np.where(valid, denom, 1.0)[:, None, :]
    r_arr = np.where(valid[:, None, :], cov / d3, 0.0)
    return r_arr.mean(axis=2)


def _worker(task: dict[str, Any]) -> dict[str, Any]:
    cond = task["cond"]
    seed = int(task["seed"])
    rep = task["rep"]
    do_shift = rep in ("F1", "C1")
    t0 = time.time()

    os.environ["ICME_R10_PRIVATE_ROOT"] = str(R10_PRIV)
    os.environ["ICME_R9B_PRIVATE_ROOT"] = str(R9B_PRIV)
    meta = c10.load_r9b_metadata()
    targets = rl.load_targets(meta)
    fdict = rl.load_features(R10_PRIV, meta, rep)
    pids_sorted = sorted(meta["alias_by_pid"])
    pid_to_idx = {p: i for i, p in enumerate(pids_sorted)}
    eval_pids = sorted(meta["eval_pids"])
    eval_idx = np.asarray([pid_to_idx[p] for p in eval_pids], dtype=np.int64)
    nP = len(eval_pids)

    Y_all = np.stack([targets[p] for p in pids_sorted], axis=0).astype(np.float64)
    Y_ev = Y_all[eval_idx]
    Y1 = Y_ev.mean(axis=1)
    Y2 = (Y_ev * Y_ev).mean(axis=1)
    Y_c = Y_ev - Y1[:, None, :]
    varY = np.maximum(Y2 - Y1 * Y1, 0.0)
    varY_safe = np.where(varY <= 1e-24, 1.0, varY)
    fY_conj = np.conj(np.fft.rfft(Y_ev, axis=1))
    fYc_conj = np.conj(np.fft.rfft(Y_c, axis=1))

    V_by_u = {
        int(ud["universe"]): rl.common_reference_variance(targets, sorted(ud["point_to_participant"].values()))
        for ud in meta["b360"]["universes"]
    }

    allocs = json.loads((PRIV_OUT / f"faithful_manifest_seed{seed}_private.json").read_text(encoding="utf-8"))
    cv_seed = None if cond == "alloc_only_historical" else seed

    pm_nmse = np.zeros((5, 3, nP), dtype=np.float64)
    pm_iz = np.zeros((5, 3, nP), dtype=np.float64)
    pm_it = np.zeros((5, 3, nP), dtype=np.float64)
    pm_r = np.zeros((5, 3, nP), dtype=np.float64)
    pm_r2 = np.zeros((5, 3, nP), dtype=np.float64)
    pm_zero = np.zeros((3, nP), dtype=np.float64)
    pm_tm = np.zeros((3, nP), dtype=np.float64)
    pm_u_nmse = np.zeros((10, 5, 3, nP), dtype=np.float64)
    alpha_rec = np.zeros((5, 3, 120), dtype=np.float64)
    df_rec = np.zeros((5, 3, 120), dtype=np.float64)
    nmse_shift = np.zeros((5, 3, nP, T_FRAMES), dtype=np.float64) if do_shift else None
    r_shift = np.zeros((5, 3, nP, T_FRAMES), dtype=np.float64) if do_shift else None
    lab_counter = {l: 0 for l in LABELS}
    u_lab_count = np.zeros((10, 3), dtype=np.int64)
    max_fft_roll_err = 0.0

    F_all = np.stack([np.asarray(fdict[p], dtype=np.float64) for p in pids_sorted], axis=0)
    F_ev = F_all[eval_idx].reshape(nP * T_FRAMES, -1)

    for al_i, a in enumerate(allocs):
        u = int(a["universe"])
        lab = f"N{int(a['n_participants'])}"
        li = LABELS.index(lab)
        li_c = lab_counter[lab]
        lab_counter[lab] += 1
        u_lab_count[u, li] += 1
        V = V_by_u[u]
        V2 = V[None, :]

        pids = sorted(a["pids"])
        slot_pi = [pid_to_idx[p] for p in pids]
        offs = [int(a["segments"][p]["offset_in_support"]) for p in pids]
        lens = [int(a["segments"][p]["length"]) for p in pids]
        seg_starts = np.concatenate([[0], np.cumsum(lens)])[:-1]
        X_tr = np.concatenate([F_all[slot_pi[s], offs[s]:offs[s] + lens[s], :] for s in range(len(pids))], axis=0)
        Y_tr = np.concatenate([Y_all[slot_pi[s], offs[s]:offs[s] + lens[s], :] for s in range(len(pids))], axis=0)
        yb = Y_tr.mean(axis=0, keepdims=True)

        folds_raw = h.inner_folds_seeded(pids, universe=u, master_seed=cv_seed)
        folds = []
        for f in folds_raw:
            fr = np.concatenate([np.arange(int(seg_starts[s]), int(seg_starts[s] + lens[s]), dtype=np.int64) for s in sorted(int(x) for x in f["fit_slots"])])
            vr = np.concatenate([np.arange(int(seg_starts[s]), int(seg_starts[s] + lens[s]), dtype=np.int64) for s in sorted(int(x) for x in f["validation_slots"])])
            folds.append((fr, vr))

        cv = h.ridge_cv_select(X_tr, Y_tr, folds)
        st_out = h.design_svd(X_tr)
        Q_ev = h.eval_Q(st_out, F_ev)
        s_out, U_out = st_out["singular_values"], st_out["U"]
        n_tr = float(st_out["n_train"])
        Uy = U_out.T @ (Y_tr - yb)
        c_res = h.fixed_df_alpha_norm(s_out, int(n_tr), 0.01)
        alphas = (cv["alpha_A"], cv["alpha_H"], c_res["alpha_normalized"], 100.0, cv["alpha_1se"])
        pos = s_out > 0.0

        zero_p = np.mean(Y2 / V2, axis=1)
        tm_p = np.mean((Y2 - 2.0 * yb * Y1 + yb * yb) / V2, axis=1)
        pm_zero[li] += zero_p / 120.0
        pm_tm[li] += tm_p / 120.0

        for ai, anorm in enumerate(alphas):
            alpha_rec[ai, li, li_c] = anorm
            df_rec[ai, li, li_c] = h.effective_df(s_out, anorm * n_tr)
            fac = np.zeros_like(s_out)
            fac[pos] = s_out[pos] / (s_out[pos] ** 2 + anorm * n_tr)
            P = ((Q_ev * fac[None, :]) @ Uy + yb).reshape(nP, T_FRAMES, N_ROI)
            mse_pr = np.mean((Y_ev - P) ** 2, axis=1)
            nm_p = np.mean(mse_pr / V2, axis=1)
            pm_nmse[ai, li] += nm_p / 120.0
            pm_iz[ai, li] += (zero_p - nm_p) / 120.0
            pm_it[ai, li] += (tm_p - nm_p) / 120.0
            pm_u_nmse[u, ai, li] += nm_p

            # Temporal Pearson r & eval R^2
            P_c = P - P.mean(axis=1, keepdims=True)
            sp = np.sqrt(np.maximum((P_c * P_c).mean(axis=1), 0.0))
            sy = np.sqrt(varY)
            denom = sp * sy
            valid_r = denom > 1e-24
            r_pr = np.where(valid_r, (P_c * Y_c).mean(axis=1) / np.where(valid_r, denom, 1.0), 0.0)
            pm_r[ai, li] += r_pr.mean(axis=1) / 120.0
            valid_y = varY > 1e-24
            r2_pr = np.where(valid_y, 1.0 - mse_pr / varY_safe, 0.0)
            pm_r2[ai, li] += r2_pr.mean(axis=1) / 120.0

            if do_shift:
                L = _fft_circ_nmse(P, Y_ev, V, fY_conj)
                nmse_shift[ai, li] += L / 120.0
                r_shift[ai, li] += _fft_circ_r(P_c, Y_c, fYc_conj) / 120.0
                if al_i == 0 and ai in (0, 2):
                    for k_chk in (0, 9, 60, 111):
                        Pr = np.roll(P, k_chk, axis=1)
                        dir_nm = np.mean(np.mean((Y_ev - Pr) ** 2, axis=1) / V2, axis=1)
                        max_fft_roll_err = max(max_fft_roll_err, float(np.max(np.abs(L[:, k_chk] - dir_nm))))

    for u in range(10):
        for li in range(3):
            pm_u_nmse[u, :, li, :] /= float(u_lab_count[u, li])

    ckpt_p = PRIV_OUT / "ckpts" / f"{cond}_s{seed}_{rep}.npz"
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)
    save_kw: dict[str, Any] = {
        "pm_nmse": pm_nmse, "pm_iz": pm_iz, "pm_it": pm_it,
        "pm_r": pm_r, "pm_r2": pm_r2, "pm_zero": pm_zero, "pm_tm": pm_tm,
        "pm_u_nmse": pm_u_nmse, "alpha_rec": alpha_rec, "df_rec": df_rec,
    }
    if do_shift:
        save_kw["nmse_shift"] = nmse_shift
        save_kw["r_shift"] = r_shift
    np.savez_compressed(ckpt_p, **save_kw)
    return {"cond": cond, "seed": seed, "rep": rep, "wall_s": float(time.time() - t0), "max_fft_roll_err": max_fft_roll_err}


def main() -> int:
    t0 = time.time()
    n_workers = int(os.environ.get("R16CR_WORKERS", "16"))
    PRIV_OUT.mkdir(parents=True, exist_ok=True)
    (PRIV_OUT / "ckpts").mkdir(parents=True, exist_ok=True)

    tasks = [{"cond": c, "seed": s, "rep": r} for c in CONDS for s in MASTER_SEEDS for r in REPS_CORE]
    to_run = [t for t in tasks if not (PRIV_OUT / "ckpts" / f"{t['cond']}_s{t['seed']}_{t['rep']}.npz").is_file() or os.environ.get("R16CR_FORCE", "0") == "1"]
    print(f"[r16cr] total={len(tasks)} to_run={len(to_run)} workers={n_workers}", flush=True)
    run_meta = []
    if to_run:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_worker, t) for t in to_run]
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                run_meta.append(res)
                print(f"[r16cr] done {res['cond']:21s} s{res['seed']:4d} {res['rep']} {res['wall_s']:.1f}s fft_err={res['max_fft_roll_err']:.2e}", flush=True)

    # Load all completed checkpoints
    data: dict[tuple[str, int, str], dict[str, np.ndarray]] = {}
    for t in tasks:
        cp = PRIV_OUT / "ckpts" / f"{t['cond']}_s{t['seed']}_{t['rep']}.npz"
        with np.load(cp) as z:
            data[(t["cond"], t["seed"], t["rep"])] = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}

    nP = 13
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=nP)), dtype=np.float64)
    a_i, c_i, v_i = 0, 2, 4

    # Historical R16C temporal anchors check
    with np.load(R16C_PRIV / "r16c_shift_nmse_cache.npz", allow_pickle=True) as z:
        r16c_reps = [str(x) for x in z["reps14"].tolist()]
        r16c_nm = np.asarray(z["nmse_shift_14"], dtype=np.float64)
    f1_h = r16c_nm[r16c_reps.index("F1")]  # (5,3,13,120)
    c1_h = r16c_nm[r16c_reps.index("C1")]
    hist_anchors = {}
    for cname, sl in (("orig_k0", f1_h[:, :, :, 0]), ("full_circ", f1_h.mean(axis=-1)), ("restricted_9_111", f1_h[:, :, :, NONTRIVIAL_K].mean(axis=-1))):
        cl = c1_h[:, :, :, 0] if cname == "orig_k0" else (c1_h.mean(axis=-1) if cname == "full_circ" else c1_h[:, :, :, NONTRIVIAL_K].mean(axis=-1))
        ac = float(((sl[a_i, 0] - sl[a_i, 2]) - (sl[c_i, 0] - sl[c_i, 2])).mean())
        dv = ac - float(((cl[a_i, 0] - cl[a_i, 2]) - (cl[c_i, 0] - cl[c_i, 2])).mean())
        hist_anchors[cname] = {"F1_A_minus_C": ac, "D_F1_C1_AC": dv}

    # Aggregate CSVs + primary summaries for corrected conditions
    per_seed_rows = []
    pooled_rows = []
    primary_summary = {}
    temporal_rows = []
    joint_shift_rows = []

    for cond in CONDS:
        ac_seeds, av_seeds, d_seeds, ac_prefs = [], [], [], []
        for s in MASTER_SEEDS:
            f1 = data[(cond, s, "F1")]["pm_nmse"]
            c1 = data[(cond, s, "C1")]["pm_nmse"]
            ac_v = (f1[a_i, 0] - f1[a_i, 2]) - (f1[c_i, 0] - f1[c_i, 2])
            av_v = (f1[a_i, 0] - f1[a_i, 2]) - (f1[v_i, 0] - f1[v_i, 2])
            d_v = ac_v - ((c1[a_i, 0] - c1[a_i, 2]) - (c1[c_i, 0] - c1[c_i, 2]))
            ac_seeds.append(ac_v)
            av_seeds.append(av_v)
            d_seeds.append(d_v)
            pA = LABELS[int(np.argmin(f1[a_i].mean(axis=1)))]
            pC = LABELS[int(np.argmin(f1[c_i].mean(axis=1)))]
            pV = LABELS[int(np.argmin(f1[v_i].mean(axis=1)))]
            ac_prefs.append(f"{pA}/{pC}/{pV}")

            # Per-seed temporal-null generalization for F1 & C1
            f1_sh = data[(cond, s, "F1")]["nmse_shift"]
            c1_sh = data[(cond, s, "C1")]["nmse_shift"]
            f1_rs = data[(cond, s, "F1")]["r_shift"]
            for tname, f1_m, c1_m, f1_r in (
                ("orig_k0", f1_sh[:, :, :, 0], c1_sh[:, :, :, 0], f1_rs[:, :, :, 0]),
                ("full_circ", f1_sh.mean(axis=-1), c1_sh.mean(axis=-1), f1_rs.mean(axis=-1)),
                ("restricted_9_111", f1_sh[:, :, :, NONTRIVIAL_K].mean(axis=-1), c1_sh[:, :, :, NONTRIVIAL_K].mean(axis=-1), f1_rs[:, :, :, NONTRIVIAL_K].mean(axis=-1)),
            ):
                gA_v = f1_m[a_i, 0] - f1_m[a_i, 2]
                gC_v = f1_m[c_i, 0] - f1_m[c_i, 2]
                ac_t = gA_v - gC_v
                d_t = ac_t - ((c1_m[a_i, 0] - c1_m[a_i, 2]) - (c1_m[c_i, 0] - c1_m[c_i, 2]))
                st_ac = h.paired_t_summary(ac_t)
                st_d = h.paired_t_summary(d_t)
                temporal_rows.append({
                    "cond": cond, "seed": s, "shift_mode": tname,
                    "F1_A_pref": LABELS[int(np.argmin(f1_m[a_i].mean(axis=1)))],
                    "F1_C_pref": LABELS[int(np.argmin(f1_m[c_i].mean(axis=1)))],
                    "F1_CV1SE_pref": LABELS[int(np.argmin(f1_m[v_i].mean(axis=1)))],
                    "G_A": float(gA_v.mean()), "G_C": float(gC_v.mean()),
                    "F1_A_minus_C": st_ac["mean"], "F1_A_minus_C_ci_lo": st_ac["ci_low"], "F1_A_minus_C_ci_hi": st_ac["ci_high"],
                    "D_F1_C1_AC": st_d["mean"], "D_ci_lo": st_d["ci_low"], "D_ci_hi": st_d["ci_high"],
                    "F1_A_r_N3": float(f1_r[a_i, 0].mean()),
                })

            # Reuse same 3 frozen R16C randomized shift schedules (10,000 draws/seed)
            rng_j = h.derive_rng(s, "r16c_nontrivial_joint_shifts")
            ks = rng_j.choice(NONTRIVIAL_K, size=(N_JOINT_DRAWS, nP), replace=True)
            p_idx = np.arange(nP)[None, :]
            f1A_d = np.stack([f1_sh[a_i, li][p_idx, ks].mean(axis=1) for li in range(3)], axis=1)
            f1C_d = np.stack([f1_sh[c_i, li][p_idx, ks].mean(axis=1) for li in range(3)], axis=1)
            f1V_d = np.stack([f1_sh[v_i, li][p_idx, ks].mean(axis=1) for li in range(3)], axis=1)
            pA_d, pC_d, pV_d = np.argmin(f1A_d, axis=1), np.argmin(f1C_d, axis=1), np.argmin(f1V_d, axis=1)
            joint_shift_rows.append({
                "cond": cond, "seed": s, "n_draws": N_JOINT_DRAWS,
                "P_A_N9": float(np.mean(pA_d == 2)), "P_C_N3": float(np.mean(pC_d == 0)),
                "P_CV1SE_N6": float(np.mean(pV_d == 1)), "P_A_NE_C": float(np.mean(pA_d != pC_d)),
                "P_A_N9_AND_C_N3": float(np.mean((pA_d == 2) & (pC_d == 0))),
            })

            for rep in REPS_CORE:
                dd = data[(cond, s, rep)]
                for ai, arm in enumerate(ARMS):
                    ms = {LABELS[li]: float(dd["pm_nmse"][ai, li].mean()) for li in range(3)}
                    pref = min(LABELS, key=lambda l: (ms[l], l))
                    sec = sorted(ms.values())[1]
                    g_st = h.paired_t_summary(dd["pm_nmse"][ai, 0] - dd["pm_nmse"][ai, 2])
                    per_seed_rows.append({
                        "cond": cond, "seed": s, "rep": rep, "arm": arm,
                        "nmse_N3": ms["N3"], "nmse_N6": ms["N6"], "nmse_N9": ms["N9"],
                        "preferred_label": pref, "margin": float(sec - ms[pref]),
                        "G_N3_N9": g_st["mean"], "G_ci_lo": g_st["ci_low"], "G_ci_hi": g_st["ci_high"], "G_p_t": g_st["p_t"],
                        "r_N3": float(dd["pm_r"][ai, 0].mean()), "r2_N3": float(dd["pm_r2"][ai, 0].mean()),
                        "impr_zero_N3": float(dd["pm_iz"][ai, 0].mean()), "impr_tm_N3": float(dd["pm_it"][ai, 0].mean()),
                        "mean_df_N3": float(dd["df_rec"][ai, 0].mean()),
                        "mean_df_N9": float(dd["df_rec"][ai, 2].mean()),
                    })

        # Pooled 3-seed participant-averaged summaries
        for rep in REPS_CORE:
            for ai, arm in enumerate(ARMS):
                g_arr = np.stack([data[(cond, s, rep)]["pm_nmse"][ai, 0] - data[(cond, s, rep)]["pm_nmse"][ai, 2] for s in MASTER_SEEDS], axis=0)
                st_avg = h.paired_t_summary(g_arr.mean(axis=0))
                prefs_s = [LABELS[int(np.argmin(data[(cond, s, rep)]["pm_nmse"][ai].mean(axis=1)))] for s in MASTER_SEEDS]
                nm_avg = np.mean([data[(cond, s, rep)]["pm_nmse"][ai].mean(axis=1) for s in MASTER_SEEDS], axis=0)
                pooled_rows.append({
                    "cond": cond, "rep": rep, "arm": arm,
                    "min_seed_avg_pref": LABELS[int(np.argmin(nm_avg))],
                    "prefs_42_1024_3407": "|".join(prefs_s),
                    "G_3seed_mean": st_avg["mean"], "G_3seed_ci_lo": st_avg["ci_low"], "G_3seed_ci_hi": st_avg["ci_high"],
                    "G_3seed_p_t": st_avg["p_t"], "G_3seed_p_signflip": _exact_signflip_p(g_arr.mean(axis=0), signs),
                    "G_between_seed_sd": float(np.std(g_arr.mean(axis=1), ddof=1)),
                })

        ac_arr = np.stack(ac_seeds, axis=0)
        av_arr = np.stack(av_seeds, axis=0)
        d_arr = np.stack(d_seeds, axis=0)
        ac_st = h.paired_t_summary(ac_arr.mean(axis=0))
        av_st = h.paired_t_summary(av_arr.mean(axis=0))
        d_st = h.paired_t_summary(d_arr.mean(axis=0))
        primary_summary[cond] = {
            "F1_A_minus_C_per_seed": {str(s): float(ac_arr[i].mean()) for i, s in enumerate(MASTER_SEEDS)},
            "F1_A_C_CV1SE_prefs_per_seed": {str(s): ac_prefs[i] for i, s in enumerate(MASTER_SEEDS)},
            "F1_A_minus_C_3seed_avg": {**ac_st, "p_signflip": _exact_signflip_p(ac_arr.mean(axis=0), signs)},
            "F1_A_minus_C_between_seed_sd": float(np.std(ac_arr.mean(axis=1), ddof=1)),
            "F1_A_minus_CV1SE_3seed_avg": {**av_st, "p_signflip": _exact_signflip_p(av_arr.mean(axis=0), signs)},
            "D_F1_C1_AC_per_seed": {str(s): float(d_arr[i].mean()) for i, s in enumerate(MASTER_SEEDS)},
            "D_F1_C1_AC_3seed_avg": {**d_st, "p_signflip": _exact_signflip_p(d_arr.mean(axis=0), signs)},
            "D_F1_C1_AC_between_seed_sd": float(np.std(d_arr.mean(axis=1), ddof=1)),
        }

    # Joint comparison table: Original vs cv_only vs R16CS indep-window vs R16CR faithful
    r16cs_sum = json.loads((WT / "pilot/transfer/icme_r16cs/R16CS_SUMMARY.json").read_text(encoding="utf-8"))
    comp_rows = [
        {"design": "original_R9B_20261222", "F1_A_minus_C_mean": hist_anchors["orig_k0"]["F1_A_minus_C"], "D_mean": hist_anchors["orig_k0"]["D_F1_C1_AC"], "prefs": "N9/N3/N6"},
        {"design": "cv_only_R16CS", "F1_A_minus_C_mean": r16cs_sum["primary_comparison_by_mode"]["cv_only"]["F1_A_vs_C_3seed_participant_avg"]["mean"], "D_mean": r16cs_sum["primary_comparison_by_mode"]["cv_only"]["D_F1_C1_AC_3seed_participant_avg"]["mean"], "prefs": str(r16cs_sum["primary_comparison_by_mode"]["cv_only"]["F1_A_vs_C_prefs_per_seed"])},
        {"design": "alloc_only_indep_window_R16CS", "F1_A_minus_C_mean": r16cs_sum["primary_comparison_by_mode"]["alloc_only"]["F1_A_vs_C_3seed_participant_avg"]["mean"], "D_mean": r16cs_sum["primary_comparison_by_mode"]["alloc_only"]["D_F1_C1_AC_3seed_participant_avg"]["mean"], "prefs": str(r16cs_sum["primary_comparison_by_mode"]["alloc_only"]["F1_A_vs_C_prefs_per_seed"])},
        {"design": "joint_indep_window_R16CS", "F1_A_minus_C_mean": r16cs_sum["primary_comparison_by_mode"]["joint"]["F1_A_vs_C_3seed_participant_avg"]["mean"], "D_mean": r16cs_sum["primary_comparison_by_mode"]["joint"]["D_F1_C1_AC_3seed_participant_avg"]["mean"], "prefs": str(r16cs_sum["primary_comparison_by_mode"]["joint"]["F1_A_vs_C_prefs_per_seed"])},
        {"design": "alloc_only_historical_R16CR", "F1_A_minus_C_mean": primary_summary["alloc_only_historical"]["F1_A_minus_C_3seed_avg"]["mean"], "D_mean": primary_summary["alloc_only_historical"]["D_F1_C1_AC_3seed_avg"]["mean"], "prefs": str(primary_summary["alloc_only_historical"]["F1_A_C_CV1SE_prefs_per_seed"])},
        {"design": "joint_historical_R16CR", "F1_A_minus_C_mean": primary_summary["joint_historical"]["F1_A_minus_C_3seed_avg"]["mean"], "D_mean": primary_summary["joint_historical"]["D_F1_C1_AC_3seed_avg"]["mean"], "prefs": str(primary_summary["joint_historical"]["F1_A_C_CV1SE_prefs_per_seed"])},
    ]

    _write_csv(HERE / "R16CR_PER_SEED_METRICS.csv", per_seed_rows)
    _write_csv(HERE / "R16CR_POOLED_3SEED_SUMMARY.csv", pooled_rows)
    _write_csv(HERE / "R16CR_TEMPORAL_NULL_TABLE.csv", temporal_rows)
    _write_csv(HERE / "R16CR_JOINT_SHIFT_SCHEDULES.csv", joint_shift_rows)
    _write_csv(HERE / "R16CR_DESIGN_COMPARISON.csv", comp_rows)

    summary = {
        "schema": "icme-r16cr-production-and-temporal-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": float(time.time() - t0),
        "historical_r16c_anchors": hist_anchors,
        "primary_summary": primary_summary,
        "design_comparison": comp_rows,
        "run_metadata": run_meta,
    }
    (HERE / "R16CR_SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[r16cr] DONE wall={summary['wall_s']:.1f}s")
    for c in comp_rows:
        print(f"  {c['design']:32s} A-C={c['F1_A_minus_C_mean']:+.6f} D={c['D_mean']:+.6f} prefs={c['prefs']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
