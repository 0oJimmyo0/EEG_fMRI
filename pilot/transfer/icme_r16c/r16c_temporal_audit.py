#!/usr/bin/env python3
"""ICME-R16C Stage 2 (Tasks 7, 8, 9): Temporal-specificity audit on original
ds007216 B360 design with saved/recomputed selected penalties (NO reselection).

Computes for ALL 14 representations x 5 readout arms x 3 labels x 13 eval
participants (averaged over 120 allocations per label):
  - Exact per-shift normalized MSE L[r, a, l, p, k] for ALL k in 0..119 via
    FFT circular cross-correlation (verified against direct np.roll to <1e-11).
  - Exact k=0 identity parity against R15B participant_metrics_r15b.npz.
  - Exact uniform full circular-shift expectation (k=0..119) verified against
    analytical formula: (mean(P)-mean(Y))^2 + Var_pop(P) + Var_pop(Y).
  - Exact restricted nontrivial circular-shift expectation (|k_circ| > 8 frames,
    i.e., k in 9..111, excluding +/-16 s EEG history window symmetrically).
  - Exact per-shift temporal Pearson r, prediction energy & mean-energy preservation.
  - Randomized joint shifts across the 13 participants using ONLY master seeds
    SEEDS = [42, 1024, 3407], 10,000 draws per seed, shared identically across
    all representations, readouts, and allocations.
  - Historical arithmetic verification (31/36 G dirs, 23/36 abs inc, 6/6 A-C).

Never writes participant identifiers, raw signals, or private paths to public
outputs.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import csv
import json
import math
import pathlib
import subprocess
import sys
import time
from typing import Any

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
AUDIT_DIR = WT / "pilot/transfer/icme_r16c_audit"
R10_DIR = WT / "pilot/transfer/icme_r10"
R15B_DIR = WT / "pilot/transfer/icme_r15b"
R10_PRIV = pathlib.Path(os.environ.get("ICME_R10_PRIVATE_ROOT", str(WT.parent / "runs/icme-r10-internal")))
R9B_PRIV = pathlib.Path(os.environ.get("ICME_R9B_PRIVATE_ROOT", str(WT.parent / "runs/icme-r9b-internal")))
R15B_PRIV = WT.parent / "runs/icme-r15b-internal"
PRIV_OUT = WT.parent / "runs/icme-r16c-internal"
EXT_REF = "47f8bbe467dbe1e321363976159354eef9cc1f6d"

for d in (str(AUDIT_DIR), str(R10_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)
os.environ.setdefault("ICME_R10_PRIVATE_ROOT", str(R10_PRIV))
os.environ.setdefault("ICME_R9B_PRIVATE_ROOT", str(R9B_PRIV))

import r10_common as c10  # noqa: E402
import r10_readout_lib as rl  # noqa: E402
import r16c_hardened as h  # noqa: E402

REPS_14 = (
    "C1", "C2", "F1", "F2",
    "R1_seed11", "R1_seed23", "R1_seed47", "R1_seed89", "R1_seed137",
    "R2_seed11", "R2_seed23", "R2_seed47", "R2_seed89", "R2_seed137",
)
REPS_6 = ("C1", "C2", "F1", "F2", "R1", "R2")
ARMS = ("A", "H", "C_rho0.01", "fixed_norm100", "CV_1SE")
LABELS = ("N3", "N6", "N9")
T_FRAMES = 120
EXCLUSION_HALF = 8  # 16 s / 2.0 s TR = 8 frames
NONTRIVIAL_K = np.arange(EXCLUSION_HALF + 1, T_FRAMES - EXCLUSION_HALF, dtype=np.int64)  # 9..111 (103 shifts)
MASTER_SEEDS = (42, 1024, 3407)
N_JOINT_DRAWS = 10000
PAIRS = (
    ("A", "C_rho0.01"),
    ("A", "CV_1SE"),
    ("A", "fixed_norm100"),
    ("C_rho0.01", "CV_1SE"),
    ("C_rho0.01", "fixed_norm100"),
    ("fixed_norm100", "CV_1SE"),
)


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


def _fft_circ_nmse(P: np.ndarray, Y: np.ndarray, V: np.ndarray, fY_conj: np.ndarray) -> np.ndarray:
    """Exact circular-shift NMSE over all k=0..T-1 for shifted P[j] = P[(j-k) mod T].

    P, Y: (nP, T, nR); V: (nR,); fY_conj: conj(rfft(Y, axis=1)).
    Returns: (nP, T) where entry [p, k] = mean_r( mean_t((Y[p,t,r] - P_shift_k[p,t,r])^2) / V[r] ).
    Note: sum_t Y[t] * P[(t-k) mod T] == irfft(rfft(Y) * conj(rfft(P)))[k].
    Let's verify sign against direct np.roll(P, k, axis=1)!
    """
    nP, T, nR = P.shape
    V2 = V[None, :]
    p2_term = np.mean((P * P).mean(axis=1) / V2, axis=1)  # (nP,)
    y2_term = np.mean((Y * Y).mean(axis=1) / V2, axis=1)  # (nP,)
    fP = np.fft.rfft(P, axis=1)
    # cross[p, k, r] = sum_t Y[p,t,r] * P[p,(t-k) mod T, r]
    cross = np.fft.irfft(np.conj(fP) * np.conj(fY_conj), n=T, axis=1) / float(T)
    # Wait: conj(fY_conj) == fY, so fY * conj(fP) has lag k: sum_t Y[t]*P[(t-k) mod T]
    cross_term = np.mean(cross / V[:, None][None, :, :].transpose(0, 2, 1), axis=2)  # (nP, T)
    return (y2_term + p2_term)[:, None] - 2.0 * cross_term


def _fft_circ_cov(P_c: np.ndarray, Y_c: np.ndarray, fYc_conj: np.ndarray) -> np.ndarray:
    """Exact circular-shift temporal Pearson r averaged over ROIs for each (p, k)."""
    nP, T, nR = P_c.shape
    fPc = np.fft.rfft(P_c, axis=1)
    cov = np.fft.irfft(np.conj(fPc) * np.conj(fYc_conj), n=T, axis=1) / float(T)
    sp = np.sqrt(np.maximum((P_c * P_c).mean(axis=1), 0.0))
    sy = np.sqrt(np.maximum((Y_c * Y_c).mean(axis=1), 0.0))
    denom = sp * sy
    valid = denom > 1e-24
    r_arr = np.zeros_like(cov)
    # Broadcast denom (nP, 1, nR)
    d3 = np.where(valid, denom, 1.0)[:, None, :]
    r_arr = np.where(valid[:, None, :], cov / d3, 0.0)
    return r_arr.mean(axis=2)  # (nP, T)


def main() -> int:
    t0 = time.time()
    PRIV_OUT.mkdir(parents=True, exist_ok=True)
    cache_p = PRIV_OUT / "r16c_shift_nmse_cache.npz"

    # Load verified R15B alpha_records & participant_metrics (no reselection!)
    r15b_npz = R15B_PRIV / "participant_metrics_r15b.npz"
    r15b_prov = json.loads((R15B_PRIV / "participant_metrics_r15b.provenance.json").read_text(encoding="utf-8"))
    if h.sha256_file(r15b_npz) != r15b_prov["sha256"]:
        raise RuntimeError("R15B provenance mismatch")
    with np.load(r15b_npz, allow_pickle=True) as z:
        reps14_z = [str(x) for x in z["reps"].tolist()]
        arms_z = [str(x) for x in z["arms"].tolist()]
        labels_z = [str(x) for x in z["labels"].tolist()]
        metrics_z = [str(x) for x in z["metrics"].tolist()]
        pm14_r15b = np.asarray(z["participant_metrics"], dtype=np.float64)
        alpha_rec = np.asarray(z["alpha_records"], dtype=np.float64)
    assert reps14_z == list(REPS_14) and arms_z == list(ARMS) and labels_z == list(LABELS)
    mi = {k: i for i, k in enumerate(metrics_z)}

    meta = c10.load_r9b_metadata()
    plan = rl.build_allocation_plan(meta)
    targets = rl.load_targets(meta)
    pids_sorted = sorted(meta["alias_by_pid"])
    pid_to_idx = {p: i for i, p in enumerate(pids_sorted)}
    eval_pids = sorted(meta["eval_pids"])
    eval_idx = np.asarray([pid_to_idx[p] for p in eval_pids], dtype=np.int64)
    nP = len(eval_pids)
    assert nP == 13

    Y_all = np.stack([targets[p] for p in pids_sorted], axis=0).astype(np.float64)
    Y_ev = Y_all[eval_idx]  # (13, 120, 64)
    Y_mean = Y_ev.mean(axis=1, keepdims=True)
    Y_c = Y_ev - Y_mean
    fY_conj = np.conj(np.fft.rfft(Y_ev, axis=1))
    fYc_conj = np.conj(np.fft.rfft(Y_c, axis=1))

    V_by_u = {}
    for ud in meta["b360"]["universes"]:
        u = int(ud["universe"])
        V_by_u[u] = rl.common_reference_variance(targets, sorted(ud["point_to_participant"].values()))

    allocs = []
    lab_counter = {l: 0 for l in LABELS}
    for a in plan["allocations"]:
        pids = sorted(a["pids"])
        slot_pi = np.asarray([pid_to_idx[p] for p in pids], dtype=np.int64)
        offs = np.asarray([int(a["segments"][p]["offset_in_support"]) for p in pids], dtype=np.int64)
        lens = np.asarray([int(a["segments"][p]["length"]) for p in pids], dtype=np.int64)
        tr_p = np.concatenate([np.full(int(lens[s]), int(slot_pi[s]), dtype=np.int64) for s in range(len(pids))])
        tr_f = np.concatenate([int(offs[s]) + np.arange(int(lens[s]), dtype=np.int64) for s in range(len(pids))])
        lab = f"N{int(a['n_participants'])}"
        li = LABELS.index(lab)
        li_c = lab_counter[lab]
        lab_counter[lab] += 1
        Y_tr = Y_all[tr_p, tr_f, :]
        allocs.append({
            "universe": int(a["universe"]), "li": li, "li_c": li_c,
            "slot_pi": slot_pi, "offs": offs, "lens": lens,
            "Y_tr": Y_tr, "yb": Y_tr.mean(axis=0, keepdims=True),
        })

    # Verify FFT sign/value against direct np.roll on a synthetic fixture FIRST
    rng_v = np.random.default_rng(42)
    P_v = rng_v.normal(size=(3, T_FRAMES, 4))
    Y_v = rng_v.normal(size=(3, T_FRAMES, 4))
    V_v = np.array([1.2, 2.3, 3.4, 0.9])
    fYv_conj = np.conj(np.fft.rfft(Y_v, axis=1))
    fft_v = _fft_circ_nmse(P_v, Y_v, V_v, fYv_conj)
    max_fft_roll_diff = 0.0
    for k in range(T_FRAMES):
        Pr = np.roll(P_v, k, axis=1)
        direct = np.mean(np.mean((Y_v - Pr) ** 2, axis=1) / V_v[None, :], axis=1)
        max_fft_roll_diff = max(max_fft_roll_diff, float(np.max(np.abs(fft_v[:, k] - direct))))
    assert max_fft_roll_diff <= 1e-12, f"FFT vs np.roll mismatch: {max_fft_roll_diff}"

    # Main computation across all 14 reps x 360 allocs x 5 arms (no reselection!)
    nmse_shift_14 = np.zeros((14, 5, 3, nP, T_FRAMES), dtype=np.float64)
    r_shift_14 = np.zeros((14, 5, 3, nP, T_FRAMES), dtype=np.float64)
    max_fft_vs_roll_real = 0.0
    max_k0_vs_r15b = 0.0
    max_analyt_vs_fft = 0.0

    for ri, rep in enumerate(REPS_14):
        tr0 = time.time()
        fdict = rl.load_features(R10_PRIV, meta, rep)
        F_all = np.stack([np.asarray(fdict[p], dtype=np.float64) for p in pids_sorted], axis=0)
        F_ev = F_all[eval_idx].reshape(nP * T_FRAMES, -1)
        for al_i, al in enumerate(allocs):
            V = V_by_u[al["universe"]]
            X_tr = np.concatenate([
                F_all[int(al["slot_pi"][s]), int(al["offs"][s]):int(al["offs"][s]) + int(al["lens"][s]), :]
                for s in range(len(al["slot_pi"]))
            ], axis=0)
            st = h.design_svd(X_tr)
            Q_ev = h.eval_Q(st, F_ev)
            s, U = st["singular_values"], st["U"]
            n_tr = float(st["n_train"])
            yb = al["yb"]
            Uy = U.T @ (al["Y_tr"] - yb)
            pos = s > 0.0
            for ai in range(5):
                anorm = float(alpha_rec[ri, ai, al["li"], al["li_c"]])
                fac = np.zeros_like(s)
                fac[pos] = s[pos] / (s[pos] ** 2 + anorm * n_tr)
                P = ((Q_ev * fac[None, :]) @ Uy + yb).reshape(nP, T_FRAMES, 64)
                L = _fft_circ_nmse(P, Y_ev, V, fY_conj)
                nmse_shift_14[ri, ai, al["li"]] += L / 120.0
                P_c = P - P.mean(axis=1, keepdims=True)
                r_shift_14[ri, ai, al["li"]] += _fft_circ_cov(P_c, Y_c, fYc_conj) / 120.0

                # Spot-check real-data FFT vs direct np.roll and vs analytical expectation on F1/C1 alloc 0
                if rep in ("F1", "C1") and al_i == 0 and ai in (0, 2):
                    for k_chk in (0, 1, 9, 30, 60, 111):
                        Pr = np.roll(P, k_chk, axis=1)
                        dir_nm = np.mean(np.mean((Y_ev - Pr) ** 2, axis=1) / V[None, :], axis=1)
                        max_fft_vs_roll_real = max(max_fft_vs_roll_real, float(np.max(np.abs(L[:, k_chk] - dir_nm))))
                    # Analytical uniform full circular shift expectation
                    mu_p = P.mean(axis=1)
                    mu_y = Y_ev.mean(axis=1)
                    var_p = P.var(axis=1, ddof=0)
                    var_y = Y_ev.var(axis=1, ddof=0)
                    analyt = np.mean(((mu_p - mu_y) ** 2 + var_p + var_y) / V[None, :], axis=1)
                    max_analyt_vs_fft = max(max_analyt_vs_fft, float(np.max(np.abs(L.mean(axis=1) - analyt))))
        print(f"[r16c] {rep:10s} done in {time.time() - tr0:.1f}s", flush=True)

    # Check k=0 identity against R15B participant_metrics_r15b.npz
    k0_diff = np.abs(nmse_shift_14[:, :, :, :, 0] - pm14_r15b[:, :, :, :, mi["nmse"]])
    max_k0_vs_r15b = float(np.max(k0_diff))

    # Save private cache for independent verification & reuse
    np.savez_compressed(
        cache_p,
        reps14=np.asarray(REPS_14), arms=np.asarray(ARMS), labels=np.asarray(LABELS),
        nmse_shift_14=nmse_shift_14, r_shift_14=r_shift_14,
        nontrivial_k=NONTRIVIAL_K,
    )

    # Average R1x5, R2x5 within participant before inference
    nm6 = np.empty((6, 5, 3, nP, T_FRAMES), dtype=np.float64)
    rr6 = np.empty((6, 5, 3, nP, T_FRAMES), dtype=np.float64)
    for ri, r in enumerate(("C1", "C2", "F1", "F2")):
        nm6[ri] = nmse_shift_14[REPS_14.index(r)]
        rr6[ri] = r_shift_14[REPS_14.index(r)]
    r1_idx = [i for i, r in enumerate(REPS_14) if r.startswith("R1_")]
    r2_idx = [i for i, r in enumerate(REPS_14) if r.startswith("R2_")]
    nm6[4] = nmse_shift_14[r1_idx].mean(axis=0)
    nm6[5] = nmse_shift_14[r2_idx].mean(axis=0)
    rr6[4] = r_shift_14[r1_idx].mean(axis=0)
    rr6[5] = r_shift_14[r2_idx].mean(axis=0)

    # Exact condition summaries: orig (k=0), full_circular (mean over 0..119), nontrivial (mean over 9..111)
    CONDS = {
        "orig_k0": nm6[:, :, :, :, 0],
        "full_circ_exp": nm6.mean(axis=-1),
        "nontrivial_exp": nm6[:, :, :, :, NONTRIVIAL_K].mean(axis=-1),
    }
    R_CONDS = {
        "orig_k0": rr6[:, :, :, :, 0],
        "full_circ_exp": rr6.mean(axis=-1),
        "nontrivial_exp": rr6[:, :, :, :, NONTRIVIAL_K].mean(axis=-1),
    }

    # Check historical arithmetic (R15B/R16A exploratory: 31/36 G dirs preserved, 23/36 abs inc, 6/6 A-C mag inc)
    g_orig = CONDS["orig_k0"][:, :, 0, :] - CONDS["orig_k0"][:, :, 2, :]  # (6, 5, 13)
    g_fc = CONDS["full_circ_exp"][:, :, 0, :] - CONDS["full_circ_exp"][:, :, 2, :]
    g_orig_m = g_orig.mean(axis=-1)  # (6, 5)
    g_fc_m = g_fc.mean(axis=-1)
    # Historical 36 pairs = 6 reps x 6 readout pairs
    hist_dir_preserved = 0
    hist_abs_increased = 0
    hist_ac_mag_increased = 0
    for ri in range(6):
        for a, b in PAIRS:
            ia, ib = ARMS.index(a), ARMS.index(b)
            do = float(g_orig_m[ri, ia] - g_orig_m[ri, ib])
            ds = float(g_fc_m[ri, ia] - g_fc_m[ri, ib])
            if np.sign(do) == np.sign(ds):
                hist_dir_preserved += 1
            if abs(ds) > abs(do):
                hist_abs_increased += 1
            if (a, b) == ("A", "C_rho0.01") and abs(ds) > abs(do):
                hist_ac_mag_increased += 1

    # Decision-level table across all conditions
    dec_rows = []
    pair_rows = []
    for cname, nm_c in CONDS.items():
        rc_c = R_CONDS[cname]
        for ri, rep in enumerate(REPS_6):
            prefs = {}
            means = {}
            for ai, arm in enumerate(ARMS):
                ms = {LABELS[li]: float(nm_c[ri, ai, li].mean()) for li in range(3)}
                best_l = min(LABELS, key=lambda l: (ms[l], l))
                sec_v = sorted(ms.values())[1]
                prefs[arm] = best_l
                means[arm] = ms
                g_st = h.paired_t_summary(nm_c[ri, ai, 0] - nm_c[ri, ai, 2])
                dec_rows.append({
                    "condition": cname, "rep": rep, "arm": arm,
                    "nmse_N3": ms["N3"], "nmse_N6": ms["N6"], "nmse_N9": ms["N9"],
                    "preferred_label": best_l, "margin_vs_runner_up": float(sec_v - ms[best_l]),
                    "G_N3_N9": g_st["mean"], "G_ci_low": g_st["ci_low"], "G_ci_high": g_st["ci_high"],
                    "G_p_t": g_st["p_t"],
                    "pearson_r_N3": float(rc_c[ri, ai, 0].mean()),
                    "pearson_r_N6": float(rc_c[ri, ai, 1].mean()),
                    "pearson_r_N9": float(rc_c[ri, ai, 2].mean()),
                })
            for a, b in PAIRS:
                ia, ib = ARMS.index(a), ARMS.index(b)
                diff_p = (nm_c[ri, ia, 0] - nm_c[ri, ia, 2]) - (nm_c[ri, ib, 0] - nm_c[ri, ib, 2])
                st_d = h.paired_t_summary(diff_p)
                pa, pb = prefs[a], prefs[b]
                rab = means[b][pa] - min(means[b].values())
                rba = means[a][pb] - min(means[a].values())
                pair_rows.append({
                    "condition": cname, "rep": rep, "arm_a": a, "arm_b": b,
                    "G_diff_mean": st_d["mean"], "G_diff_ci_low": st_d["ci_low"],
                    "G_diff_ci_high": st_d["ci_high"], "G_diff_p_t": st_d["p_t"],
                    "pref_a": pa, "pref_b": pb, "disagree": int(pa != pb),
                    "regret_a_to_b": rab, "regret_b_to_a": rba,
                })

    # Randomized joint nontrivial shifts across 13 eval participants (master seeds 42, 1024, 3407)
    f1_i, c1_i = 2, 0
    a_i, c_i, v_i = 0, 2, 4
    joint_rows = []
    for seed in MASTER_SEEDS:
        rng = h.derive_rng(seed, "r16c_nontrivial_joint_shifts")
        ks = rng.choice(NONTRIVIAL_K, size=(N_JOINT_DRAWS, nP), replace=True)
        # Gather F1 NMSE across (draws, 5, 3, nP) -> mean over nP
        p_idx = np.arange(nP)[None, :]
        f1_A_d = np.stack([nm6[f1_i, a_i, li][p_idx, ks].mean(axis=1) for li in range(3)], axis=1)
        f1_C_d = np.stack([nm6[f1_i, c_i, li][p_idx, ks].mean(axis=1) for li in range(3)], axis=1)
        f1_V_d = np.stack([nm6[f1_i, v_i, li][p_idx, ks].mean(axis=1) for li in range(3)], axis=1)
        c1_A_d = np.stack([nm6[c1_i, a_i, li][p_idx, ks].mean(axis=1) for li in range(3)], axis=1)
        c1_C_d = np.stack([nm6[c1_i, c_i, li][p_idx, ks].mean(axis=1) for li in range(3)], axis=1)
        pA = np.argmin(f1_A_d, axis=1)
        pC = np.argmin(f1_C_d, axis=1)
        pV = np.argmin(f1_V_d, axis=1)
        gdiff_ac = (f1_A_d[:, 0] - f1_A_d[:, 2]) - (f1_C_d[:, 0] - f1_C_d[:, 2])
        D_draw = ((f1_A_d[:, 0] - f1_A_d[:, 2]) - (c1_A_d[:, 0] - c1_A_d[:, 2])) - \
                 ((f1_C_d[:, 0] - f1_C_d[:, 2]) - (c1_C_d[:, 0] - c1_C_d[:, 2]))
        joint_rows.append({
            "seed": seed,
            "n_draws": N_JOINT_DRAWS,
            "P_F1_A_N9": float(np.mean(pA == 2)),
            "P_F1_C_N3": float(np.mean(pC == 0)),
            "P_F1_CV1SE_N6": float(np.mean(pV == 1)),
            "P_F1_A_N9_AND_C_N3": float(np.mean((pA == 2) & (pC == 0))),
            "P_F1_A_NE_C": float(np.mean(pA != pC)),
            "P_F1_A_N9_C_N3_CV1SE_N6": float(np.mean((pA == 2) & (pC == 0) & (pV == 1))),
            "F1_A_minus_C_G_mean": float(np.mean(gdiff_ac)),
            "F1_A_minus_C_G_sd": float(np.std(gdiff_ac, ddof=1)),
            "F1_A_minus_C_G_pos_frac": float(np.mean(gdiff_ac > 0.0)),
            "D_F1_C1_AC_mean": float(np.mean(D_draw)),
            "D_F1_C1_AC_sd": float(np.std(D_draw, ddof=1)),
            "D_F1_C1_AC_pos_frac": float(np.mean(D_draw > 0.0)),
        })

    _write_csv(HERE / "R16C_TEMPORAL_DECISIONS.csv", dec_rows)
    _write_csv(HERE / "R16C_TEMPORAL_PAIRWISE.csv", pair_rows)
    _write_csv(HERE / "R16C_JOINT_RANDOMIZED_SHIFTS.csv", joint_rows)

    # Energy & intercept preservation check: E_shift[NMSE] - orig NMSE == -temp_align exactly!
    pm6_ta = np.empty((6, 5, 3, nP), dtype=np.float64)
    for ri, r in enumerate(("C1", "C2", "F1", "F2")):
        pm6_ta[ri] = pm14_r15b[REPS_14.index(r), :, :, :, mi["temp_align"]]
    pm6_ta[4] = pm14_r15b[r1_idx, :, :, :, mi["temp_align"]].mean(axis=0)
    pm6_ta[5] = pm14_r15b[r2_idx, :, :, :, mi["temp_align"]].mean(axis=0)
    energy_pres_err = float(np.max(np.abs((CONDS["full_circ_exp"] - CONDS["orig_k0"]) - (-pm6_ta))))

    # D under orig vs full circular vs nontrivial
    D_summary = {}
    for cname, nm_c in CONDS.items():
        d_vec = ((nm_c[f1_i, a_i, 0] - nm_c[f1_i, a_i, 2]) - (nm_c[c1_i, a_i, 0] - nm_c[c1_i, a_i, 2])) - \
                ((nm_c[f1_i, c_i, 0] - nm_c[f1_i, c_i, 2]) - (nm_c[c1_i, c_i, 0] - nm_c[c1_i, c_i, 2]))
        D_summary[cname] = h.paired_t_summary(d_vec)

    ok = (max_fft_roll_diff <= 1e-12 and max_fft_vs_roll_real <= 1e-11 and max_k0_vs_r15b <= 1e-11 and max_analyt_vs_fft <= 1e-11 and energy_pres_err <= 1e-11)
    summary = {
        "schema": "icme-r16c-temporal-specificity-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": float(time.time() - t0),
        "status": "PASS" if ok else "FAIL",
        "verification": {
            "fft_vs_roll_synthetic_max_abs": max_fft_roll_diff,
            "fft_vs_roll_real_max_abs": max_fft_vs_roll_real,
            "k0_vs_r15b_nmse_max_abs": max_k0_vs_r15b,
            "analytical_vs_fft_mean_max_abs": max_analyt_vs_fft,
            "energy_preservation_minus_temp_align_max_abs": energy_pres_err,
        },
        "historical_exploratory_arithmetic_check": {
            "G_diff_direction_preserved_of_36": hist_dir_preserved,
            "G_diff_abs_increased_of_36": hist_abs_increased,
            "A_vs_C_mag_increased_of_6": hist_ac_mag_increased,
        },
        "D_F1_vs_C1_A_minus_C": D_summary,
        "joint_randomized_shifts_3seeds": joint_rows,
        "F1_primary_rows": [r for r in dec_rows if r["rep"] == "F1" and r["arm"] in ("A", "C_rho0.01", "CV_1SE")],
    }
    (HERE / "R16C_TEMPORAL_SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[r16c] {summary['status']} wall={summary['wall_s']:.1f}s k0_err={max_k0_vs_r15b:.2e} hist=({hist_dir_preserved}/36,{hist_abs_increased}/36,{hist_ac_mag_increased}/6) D_orig={D_summary['orig_k0']['mean']:+.6f} D_fc={D_summary['full_circ_exp']['mean']:+.6f} D_nt={D_summary['nontrivial_exp']['mean']:+.6f}")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
