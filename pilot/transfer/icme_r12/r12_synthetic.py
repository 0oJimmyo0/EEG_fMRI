#!/usr/bin/env python3
"""ICME-R12C synthetic mechanism validation (frozen protocol execution).

Runs controlled null and known-signal synthetic experiments via sufficient
statistics / feature-state caching. Parallelizes over scenario chunks with
at most 8 workers. No evaluation target ever enters standardization, inner
CV selection, or the train-only prediction-energy diagnostic.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import json
import math
import multiprocessing as mp
import pathlib
import resource
import sys
import time
from typing import Any

import numpy as np
from scipy.signal import lfilter

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12_common as rc  # noqa: E402
import r12_engine as eng  # noqa: E402

ARMS = (
    "A_tuned_ridge",
    "fixed_df_0.01",
    "fixed_df_0.05",
    "fixed_norm_100",
    "NEC_0.01",
    "NEC_0.05",
    "NEC_0.10",
    "NEC_0.25",
)
ARM_INDEX = {a: i for i, a in enumerate(ARMS)}
METRIC_KEYS = ("nmse", "energy_nmse", "alignment_nmse", "zero_nmse", "pearson_r", "r2_eval")
DIAG_KEYS = ("K_train", "K_exact", "effective_df", "alpha_normalized")

NULL_SCENARIOS = (
    {"name": "iso_p800_iid", "p": 800, "spectrum": "iso", "rho_feat": 0.0, "phi_x": 0.0,
     "shift": 0.0, "group": "iid", "phi_y": 0.0, "spike_rank": 0, "spike_strength": 0.0},
    {"name": "pl_p380_iid", "p": 380, "spectrum": "powerlaw", "rho_feat": 0.9, "phi_x": 0.0,
     "shift": 0.0, "group": "iid", "phi_y": 0.0, "spike_rank": 0, "spike_strength": 0.0},
    {"name": "pl_p800_iid", "p": 800, "spectrum": "powerlaw", "rho_feat": 0.9, "phi_x": 0.0,
     "shift": 0.0, "group": "iid", "phi_y": 0.0, "spike_rank": 0, "spike_strength": 0.0},
    {"name": "pl_p1140_iid", "p": 1140, "spectrum": "powerlaw", "rho_feat": 0.9, "phi_x": 0.0,
     "shift": 0.0, "group": "iid", "phi_y": 0.0, "spike_rank": 0, "spike_strength": 0.0},
    {"name": "spike_p800_iid", "p": 800, "spectrum": "spike", "rho_feat": 0.0, "phi_x": 0.0,
     "shift": 0.0, "group": "iid", "phi_y": 0.0, "spike_rank": 8, "spike_strength": 8.0},
    {"name": "shift_p800_iid", "p": 800, "spectrum": "powerlaw", "rho_feat": 0.9, "phi_x": 0.0,
     "shift": 0.7, "group": "iid", "phi_y": 0.0, "spike_rank": 0, "spike_strength": 0.0},
    {"name": "ar_iso_p800", "p": 800, "spectrum": "iso", "rho_feat": 0.0, "phi_x": 0.7,
     "shift": 0.0, "group": "ar", "phi_y": 0.7, "spike_rank": 0, "spike_strength": 0.0},
    {"name": "ar_shift_pl_p800", "p": 800, "spectrum": "powerlaw", "rho_feat": 0.9, "phi_x": 0.7,
     "shift": 0.7, "group": "ar", "phi_y": 0.7, "spike_rank": 0, "spike_strength": 0.0},
)

KNOWN_SCENARIOS = (
    {"name": "known_iso_p800", "p": 800, "spectrum": "iso", "rho_feat": 0.0, "phi_x": 0.0,
     "shift": 0.0, "phi_y": 0.0, "spike_rank": 0, "spike_strength": 0.0},
    {"name": "known_pl_p800", "p": 800, "spectrum": "powerlaw", "rho_feat": 0.9, "phi_x": 0.0,
     "shift": 0.0, "phi_y": 0.0, "spike_rank": 0, "spike_strength": 0.0},
    {"name": "known_shift_ar_pl_p800", "p": 800, "spectrum": "powerlaw", "rho_feat": 0.9, "phi_x": 0.7,
     "shift": 0.7, "phi_y": 0.7, "spike_rank": 0, "spike_strength": 0.0},
)

# Predeclared primary paired representation contrasts for null interactions.
PRIMARY_PAIRS = (
    ("pl_p800_iid", "iso_p800_iid"),
    ("pl_p800_iid", "spike_p800_iid"),
    ("shift_p800_iid", "pl_p800_iid"),
    ("pl_p380_iid", "pl_p1140_iid"),
    ("ar_shift_pl_p800", "ar_iso_p800"),
)


def _ar1(data: np.ndarray, phi: float, axis: int, burn: int = 20) -> np.ndarray:
    if phi <= 0.0:
        return data
    b = math.sqrt(max(1.0 - phi * phi, 0.0))
    return lfilter([b], [1.0, -float(phi)], data, axis=axis)


def generate_features(spec: dict[str, Any], seed: int) -> np.ndarray:
    """Generate raw features shape (22 participants, 120 frames, p).

    First 9 participants are training pool; last 13 are evaluation participants.
    Temporal AR(1) and feature-index AR(1) (powerlaw) are generated with
    independent innovations and burn-in; spiked spectra add rank-r factors.
    """
    rng = np.random.default_rng(int(seed) & ((1 << 63) - 1))
    P, T = rc.SYNTH_TRAIN_POOL + rc.SYNTH_EVAL_PARTICIPANTS, rc.SYNTH_FRAMES
    p = int(spec["p"])
    phi_x = float(spec["phi_x"])
    spec_kind = spec["spectrum"]
    rf = float(spec["rho_feat"]) if spec_kind == "powerlaw" else 0.0
    burn_t = 20 if phi_x > 0.0 else 0
    burn_f = 20 if rf > 0.0 else 0
    E = rng.standard_normal((P, T + burn_t, p + burn_f))
    if phi_x > 0.0:
        E = _ar1(E, phi_x, axis=1, burn=0)
    if rf > 0.0:
        E = lfilter([math.sqrt(max(1.0 - rf * rf, 0.0))], [1.0, -rf], E, axis=2)
    X = E[:, burn_t:, burn_f:]
    if spec_kind == "spike":
        rk = int(spec["spike_rank"])
        if rk > 0:
            Fraw = rng.standard_normal((P, T + burn_t, rk))
            if phi_x > 0.0:
                Fraw = _ar1(Fraw, phi_x, axis=1, burn=0)
            F = Fraw[:, burn_t:, :]
            A = rng.standard_normal((p, rk))
            A /= np.linalg.norm(A, axis=0, keepdims=True)
            strengths = float(spec["spike_strength"]) * (0.5 ** np.arange(rk))
            X = X + np.einsum("ptk,jk->ptj", F, A * np.sqrt(strengths)[None, :])
    elif spec_kind not in ("iso", "powerlaw"):
        raise ValueError(f"unknown spectrum {spec_kind}")
    if float(spec["shift"]) > 0.0:
        shift = rng.normal(0.0, float(spec["shift"]), size=(P, 1, p))
        X = X + shift
    return np.asarray(X, dtype=np.float64)


def generate_null_targets(group: str, rep: int, phi_y: float) -> tuple[np.ndarray, np.ndarray]:
    P = rc.SYNTH_TRAIN_POOL + rc.SYNTH_EVAL_PARTICIPANTS
    T, q = rc.SYNTH_FRAMES, rc.SYNTH_Q
    seed = rc.hash_u64(f"r12-synth-target|{group}|{rep}")
    rng = np.random.default_rng(seed & ((1 << 63) - 1))
    if phi_y <= 0.0:
        Y = rng.standard_normal((P, T, q))
    else:
        burn = 20
        raw = rng.standard_normal((P, T + burn, q))
        Y = _ar1(raw, float(phi_y), axis=1, burn=burn)[:, burn:, :]
    return np.asarray(Y[:rc.SYNTH_TRAIN_POOL], dtype=np.float64), np.asarray(Y[rc.SYNTH_TRAIN_POOL:], dtype=np.float64)


def _concat_dict(d: dict[int, np.ndarray], slots: list[int]) -> np.ndarray:
    return np.concatenate([np.asarray(d[s], dtype=np.float64) for s in sorted(slots)], axis=0)


def make_segments(X_pool: np.ndarray, Y_pool: np.ndarray, alloc: str, seed_u64: int) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], list[dict[str, Any]]]:
    """Build allocation segments for N3 (3x120 offset 0) or N9 (9x40 random offsets)."""
    rng = np.random.default_rng(int(seed_u64) & ((1 << 63) - 1))
    Xseg: dict[int, np.ndarray] = {}
    Yseg: dict[int, np.ndarray] = {}
    if alloc == "N3":
        pids = sorted(int(x) for x in rng.choice(rc.SYNTH_TRAIN_POOL, 3, replace=False))
        for slot, pid in enumerate(pids):
            Xseg[slot] = X_pool[pid, 0:120, :]
            Yseg[slot] = Y_pool[pid, 0:120, :]
        folds = eng.make_synthetic_folds(3, seed_u64 ^ 0x9E3779B97F4A7C15)
    elif alloc == "N9":
        pids = list(range(rc.SYNTH_TRAIN_POOL))
        offsets = rng.integers(0, 81, size=9)
        for slot, pid in enumerate(pids):
            off = int(offsets[slot])
            Xseg[slot] = X_pool[pid, off:off + 40, :]
            Yseg[slot] = Y_pool[pid, off:off + 40, :]
        folds = eng.make_synthetic_folds(9, seed_u64 ^ 0x9E3779B97F4A7C15)
    else:
        raise ValueError(alloc)
    return Xseg, Yseg, folds


def _concat_X(Xseg: dict[int, np.ndarray], slots: list[int]) -> np.ndarray:
    return np.concatenate([Xseg[s] for s in sorted(slots)], axis=0)


def build_feature_cache(Xseg: dict[int, np.ndarray], folds: list[dict[str, Any]], X_eval_flat: np.ndarray) -> dict[str, Any]:
    n_outer = sum(Xseg[s].shape[0] for s in Xseg)
    fold_states = []
    fold_cache = []
    for f in folds:
        fit_slots = sorted(int(s) for s in f["fit_slots"])
        val_slots = sorted(int(s) for s in f["validation_slots"])
        X_fit = _concat_X(Xseg, fit_slots)
        state = eng.prepare_state(X_fit, None)
        val_list = []
        Qs = []
        n_val = 0
        for slot in val_slots:
            xv = Xseg[slot]
            Q = eng.eval_operator(state, xv)
            val_list.append({"slot": slot, "Q": Q, "n": xv.shape[0]})
            Qs.append(Q)
            n_val += xv.shape[0]
        Q_all = np.concatenate(Qs, axis=0)
        q2_cols = np.sum(Q_all * Q_all, axis=0) / float(n_val)
        s = state["singular_values"]
        fold_states.append({
            "fit_slots": fit_slots,
            "validation_slots": val_slots,
            "state": state,
            "n_train": int(state["n_train"]),
            "val_list": val_list,
            "n_val": int(n_val),
        })
        fold_cache.append({
            "n_train": int(state["n_train"]),
            "n_val": int(n_val),
            "s2": s * s,
            "q2_cols": q2_cols,
            "positive": s > 0.0,
        })
    X_all = _concat_X(Xseg, sorted(Xseg))
    outer_state = eng.prepare_state(X_all, None)
    Q_eval = eng.eval_operator(outer_state, X_eval_flat)
    q2_eval = np.sum(Q_eval * Q_eval, axis=0)
    s_o = outer_state["singular_values"]
    s2_o = s_o * s_o
    pos_o = s_o > 0.0
    # Target-independent arm alphas except adaptive A.
    arm_alpha: dict[str, float] = {}
    df_map = eng.fixed_df_mapping(outer_state, 0.01)
    arm_alpha["fixed_df_0.01"] = float(df_map["alpha_normalized"])
    df_map05 = eng.fixed_df_mapping(outer_state, 0.05)
    arm_alpha["fixed_df_0.05"] = float(df_map05["alpha_normalized"])
    arm_alpha["fixed_norm_100"] = float(rc.FIXED_NORM_ALPHA)
    for rho0 in rc.NEC_RHO0_GRID:
        g0 = eng.nec_target_G(rho0, n_outer)
        a = eng.solve_alpha_for_energy(fold_cache, g0)
        arm_alpha[f"NEC_{rho0:.2f}"] = float(a)
    return {
        "fold_states": fold_states,
        "fold_cache": fold_cache,
        "outer_state": outer_state,
        "Q_eval": Q_eval,
        "q2_eval": q2_eval,
        "s2_outer": s2_o,
        "pos_outer": pos_o,
        "arm_alpha": arm_alpha,
        "n_outer": int(n_outer),
        "n_eval_rows": int(Q_eval.shape[0]),
    }


def _metric_arrays(P: np.ndarray, Y: np.ndarray, V: np.ndarray) -> tuple[np.ndarray, float]:
    md = eng.metrics_per_participant(P, Y, V)
    arr = np.stack([md[k] for k in METRIC_KEYS], axis=-1)
    return arr.astype(np.float64), float(md["closure_max_abs"])


def evaluate_target(cache: dict[str, Any], Yseg: dict[int, np.ndarray],
                    Y_eval_flat: np.ndarray, V: np.ndarray,
                    need_cv: bool = True) -> tuple[np.ndarray, np.ndarray, float]:
    """Evaluate all arms for one target draw on a cached allocation.

    Returns metrics (n_arms, 13, n_metrics), diagnostics (n_arms, 4), max closure.
    """
    # Inner CV selection (target-dependent, uses inner fit+validation targets only).
    grid = eng.ALPHA_GRID_EXTENDED
    if need_cv:
        per_alpha = {a: [] for a in grid}
        for fs in cache["fold_states"]:
            Y_fit = _concat_dict(Yseg, fs["fit_slots"])
            state_f = fs["state"]
            y_mean = Y_fit.mean(axis=0)
            proj = state_f["U"].T @ (Y_fit - y_mean[None, :])
            var_in = Y_fit.var(axis=0, ddof=0)
            if np.any(var_in <= 1e-12):
                raise RuntimeError("invalid inner target variance")
            s = state_f["singular_values"]
            s2 = s * s
            pos = s > 0.0
            val_data = []
            for vd in fs["val_list"]:
                val_data.append((vd["Q"], np.asarray(Yseg[vd["slot"]], dtype=np.float64)))
            n_f = fs["n_train"]
            for alpha in grid:
                alpha_actual = alpha * n_f
                fac = np.zeros_like(s)
                fac[pos] = s[pos] / (s2[pos] + alpha_actual)
                coeff = fac[:, None] * proj
                vals = []
                for Qv, yv in val_data:
                    Pv = Qv @ coeff + y_mean[None, :]
                    vals.append(eng.scaled_nmse_roi_macro(Pv, yv, var_in))
                per_alpha[alpha].append(float(np.mean(vals)))
        curve = {a: float(np.mean(per_alpha[a])) for a in grid}
        selected = float(min(grid, key=lambda a: (curve[a], a)))
    else:
        selected = float(cache["arm_alpha"].get("A_tuned_ridge", 1.0))
    arm_alpha = dict(cache["arm_alpha"])
    arm_alpha["A_tuned_ridge"] = selected

    outer_state = cache["outer_state"]
    U_o = outer_state["U"]
    s_o = outer_state["singular_values"]
    s2_o = cache["s2_outer"]
    pos_o = cache["pos_outer"]
    n_o = cache["n_outer"]
    Y_all = _concat_dict(Yseg, sorted(Yseg.keys()))
    y_mean_o = Y_all.mean(axis=0)
    proj_o = U_o.T @ (Y_all - y_mean_o[None, :])
    Q_eval = cache["Q_eval"]
    q2_eval = cache["q2_eval"]
    m_eval = cache["n_eval_rows"]
    n_eval_part = rc.SYNTH_EVAL_PARTICIPANTS
    T_eval = rc.SYNTH_FRAMES
    q = rc.SYNTH_Q
    Y_eval = Y_eval_flat.reshape(n_eval_part, T_eval, q)

    metrics = np.zeros((len(ARMS), n_eval_part, len(METRIC_KEYS)), dtype=np.float64)
    diag = np.zeros((len(ARMS), len(DIAG_KEYS)), dtype=np.float64)
    max_closure = 0.0
    for ai, arm in enumerate(ARMS):
        alpha_norm = float(arm_alpha[arm])
        alpha_actual = alpha_norm * n_o
        fac = np.zeros_like(s_o)
        fac[pos_o] = s_o[pos_o] / (s2_o[pos_o] + alpha_actual)
        P_flat = Q_eval @ (fac[:, None] * proj_o) + y_mean_o[None, :]
        P = P_flat.reshape(n_eval_part, T_eval, q)
        arr, closure = _metric_arrays(P, Y_eval, V)
        metrics[ai] = arr
        max_closure = max(max_closure, closure)
        # Diagnostics (target-free K_train/K_exact plus realized penalty/df).
        k_train = 1.0 / float(n_o) + eng.fold_geometry_energy(cache["fold_cache"], alpha_norm)
        term = np.zeros_like(s2_o)
        term[pos_o] = s2_o[pos_o] / (s2_o[pos_o] + alpha_actual) ** 2
        k_exact = 1.0 / float(n_o) + float(np.sum(q2_eval * term)) / float(m_eval)
        df = eng.effective_df_from_singular(s_o, alpha_actual)
        diag[ai] = [float(k_train), float(k_exact), float(df), float(alpha_norm)]
    if max_closure > 1e-8:
        raise RuntimeError(f"metric closure failure {max_closure}")
    return metrics, diag, max_closure


def _null_task(args):
    scen, rep_start, rep_end = args
    R = rep_end - rep_start
    n_arms = len(ARMS)
    n_part = rc.SYNTH_EVAL_PARTICIPANTS
    q = rc.SYNTH_Q
    out_metrics = np.zeros((R, 2, n_arms, n_part, len(METRIC_KEYS)), dtype=np.float64)
    out_diag = np.zeros((R, 2, n_arms, len(DIAG_KEYS)), dtype=np.float64)
    max_closure = 0.0
    t0 = time.process_time()
    for k, rep in enumerate(range(rep_start, rep_end)):
        X = generate_features(scen, rc.hash_u64(f"r12-synth-feat|{scen['name']}|{rep}"))
        X_pool = X[:rc.SYNTH_TRAIN_POOL]
        X_eval = X[rc.SYNTH_TRAIN_POOL:]
        X_eval_flat = X_eval.reshape(-1, X.shape[2])
        Y_train, Y_eval = generate_null_targets(scen["group"], rep, float(scen["phi_y"]))
        V = Y_train.reshape(-1, q).var(axis=0, ddof=0)
        if np.any(V <= 1e-12):
            raise RuntimeError("invalid common reference V")
        for ai_alloc, alloc in enumerate(("N3", "N9")):
            seed_alloc = rc.hash_u64(f"r12-synth-alloc|{scen['name']}|{rep}|{alloc}")
            Xseg, Yseg, folds = make_segments(X_pool, Y_train, alloc, seed_alloc)
            cache = build_feature_cache(Xseg, folds, X_eval_flat)
            P = Y_eval.reshape(-1, q)
            m_arr, d_arr, cl = evaluate_target(cache, Yseg, P, V)
            out_metrics[k, ai_alloc] = m_arr
            out_diag[k, ai_alloc] = d_arr
            max_closure = max(max_closure, cl)
    cpu = time.process_time() - t0
    return {"kind": "null", "scenario": scen["name"], "start": rep_start, "end": rep_end,
            "metrics": out_metrics, "diag": out_diag, "max_closure": max_closure, "cpu_s": cpu}


def _known_task(args):
    scen, rep_start, rep_end = args
    R = rep_end - rep_start
    n_arms = len(ARMS)
    n_part = rc.SYNTH_EVAL_PARTICIPANTS
    q = rc.SYNTH_Q
    n_snr = len(rc.SYNTH_KNOWN_SNRS)
    out_metrics = np.zeros((R, n_snr, 2, n_arms, n_part, len(METRIC_KEYS)), dtype=np.float64)
    out_diag = np.zeros((R, n_snr, 2, n_arms, len(DIAG_KEYS)), dtype=np.float64)
    max_closure = 0.0
    t0 = time.process_time()
    for k, rep in enumerate(range(rep_start, rep_end)):
        X = generate_features(scen, rc.hash_u64(f"r12-synth-feat|{scen['name']}|{rep}"))
        X_pool = X[:rc.SYNTH_TRAIN_POOL]
        X_eval = X[rc.SYNTH_TRAIN_POOL:]
        X_eval_flat = X_eval.reshape(-1, X.shape[2])
        P_tot, T = X.shape[0], X.shape[1]
        p = X.shape[2]
        # Signal is a rank-4 function of 4 feature columns (R11-like planted signal),
        # fixed across SNR levels for a given synthetic repetition.
        rng_sig = np.random.default_rng(rc.hash_u64(f"r12-synth-signal|{scen['name']}|{rep}") & ((1 << 63) - 1))
        cols = rng_sig.choice(p, size=4, replace=False)
        B = rng_sig.normal(size=(4, q))
        raw_signal = np.einsum("ptk,kq->ptq", X[:, :, cols], B)
        raw_signal = raw_signal - raw_signal.mean(axis=(0, 1), keepdims=True)
        var_sig = float(np.mean(raw_signal * raw_signal))
        if not np.isfinite(var_sig) or var_sig <= 1e-24:
            raise RuntimeError("degenerate synthetic signal")
        # Build per-allocation feature caches once; reused across SNR and targets.
        caches = []
        seg_meta = []
        for alloc in ("N3", "N9"):
            seed_alloc = rc.hash_u64(f"r12-synth-alloc|{scen['name']}|{rep}|{alloc}")
            # Segment X using a dummy Y placeholder of shape (9,120,q); Y indexing not used here.
            # Build segments directly using same offset logic as make_segments.
            rng_alloc = np.random.default_rng(seed_alloc & ((1 << 63) - 1))
            Xseg = {}
            if alloc == "N3":
                pids = sorted(int(x) for x in rng_alloc.choice(rc.SYNTH_TRAIN_POOL, 3, replace=False))
                for slot, pid in enumerate(pids):
                    Xseg[slot] = X_pool[pid, 0:120, :]
                folds = eng.make_synthetic_folds(3, seed_alloc ^ 0x9E3779B97F4A7C15)
                pid_map = {slot: pid for slot, pid in enumerate(pids)}
                off_map = {slot: 0 for slot in range(3)}
                len_map = {slot: 120 for slot in range(3)}
            else:
                pids = list(range(rc.SYNTH_TRAIN_POOL))
                offsets = rng_alloc.integers(0, 81, size=9)
                pid_map = {}
                off_map = {}
                len_map = {}
                for slot, pid in enumerate(pids):
                    off = int(offsets[slot])
                    Xseg[slot] = X_pool[pid, off:off + 40, :]
                    pid_map[slot] = pid
                    off_map[slot] = off
                    len_map[slot] = 40
                folds = eng.make_synthetic_folds(9, seed_alloc ^ 0x9E3779B97F4A7C15)
            cache = build_feature_cache(Xseg, folds, X_eval_flat)
            caches.append(cache)
            seg_meta.append({"pid_map": pid_map, "off_map": off_map, "len_map": len_map})
        for si, snr in enumerate(rc.SYNTH_KNOWN_SNRS):
            # Independent noise draw per SNR/repetition with scenario target phi_y.
            seed_noise = rc.hash_u64(f"r12-synth-known-noise|{scen['name']}|{rep}|{snr}")
            rng_n = np.random.default_rng(seed_noise & ((1 << 63) - 1))
            phi_y = float(scen["phi_y"])
            if phi_y <= 0.0:
                noise = rng_n.standard_normal((P_tot, T, q))
            else:
                burn = 20
                raw = rng_n.standard_normal((P_tot, T + burn, q))
                noise = _ar1(raw, phi_y, axis=1, burn=burn)[:, burn:, :]
            var_noise = float(np.mean(noise * noise))
            scale = math.sqrt(float(snr) * var_noise / var_sig)
            Yfull = scale * raw_signal + noise
            Y_train = Yfull[:rc.SYNTH_TRAIN_POOL]
            Y_eval = Yfull[rc.SYNTH_TRAIN_POOL:]
            V = Y_train.reshape(-1, q).var(axis=0, ddof=0)
            if np.any(V <= 1e-12):
                raise RuntimeError("invalid known-signal common reference V")
            for ai_alloc, alloc in enumerate(("N3", "N9")):
                meta = seg_meta[ai_alloc]
                Yseg = {}
                for slot, pid in meta["pid_map"].items():
                    off = meta["off_map"][slot]
                    L = meta["len_map"][slot]
                    Yseg[slot] = Y_train[pid, off:off + L, :]
                m_arr, d_arr, cl = evaluate_target(caches[ai_alloc], Yseg,
                                                   Y_eval.reshape(-1, q), V)
                out_metrics[k, si, ai_alloc] = m_arr
                out_diag[k, si, ai_alloc] = d_arr
                max_closure = max(max_closure, cl)
    cpu = time.process_time() - t0
    return {"kind": "known", "scenario": scen["name"], "start": rep_start, "end": rep_end,
            "metrics": out_metrics, "diag": out_diag, "max_closure": max_closure, "cpu_s": cpu}


def _run_scenario(kind: str, scen: dict[str, Any], total_reps: int, chunk: int,
                  workers: int, out_dir: pathlib.Path) -> dict[str, Any]:
    tasks = []
    for start in range(0, total_reps, chunk):
        end = min(total_reps, start + chunk)
        tasks.append((scen, start, end))
    fn = _null_task if kind == "null" else _known_task
    t0 = time.time()
    c0 = time.process_time()
    if workers > 1:
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=int(workers)) as pool:
            results = list(pool.imap_unordered(fn, tasks))
    else:
        results = [fn(t) for t in tasks]
    wall = time.time() - t0
    cpu_parent = time.process_time() - c0
    if kind == "null":
        shape_m = (total_reps, 2, len(ARMS), rc.SYNTH_EVAL_PARTICIPANTS, len(METRIC_KEYS))
        shape_d = (total_reps, 2, len(ARMS), len(DIAG_KEYS))
    else:
        shape_m = (total_reps, len(rc.SYNTH_KNOWN_SNRS), 2, len(ARMS),
                   rc.SYNTH_EVAL_PARTICIPANTS, len(METRIC_KEYS))
        shape_d = (total_reps, len(rc.SYNTH_KNOWN_SNRS), 2, len(ARMS), len(DIAG_KEYS))
    metrics = np.zeros(shape_m, dtype=np.float64)
    diag = np.zeros(shape_d, dtype=np.float64)
    max_closure = 0.0
    cpu_workers = 0.0
    for res in results:
        s, e = int(res["start"]), int(res["end"])
        metrics[s:e] = res["metrics"]
        diag[s:e] = res["diag"]
        max_closure = max(max_closure, float(res["max_closure"]))
        cpu_workers += float(res["cpu_s"])
    path = out_dir / f"{kind}_{scen['name']}_private.npz"
    np.savez_compressed(path, metrics=metrics, diag=diag,
                        arms=np.asarray(ARMS), metric_keys=np.asarray(METRIC_KEYS),
                        diag_keys=np.asarray(DIAG_KEYS),
                        scenario=json.dumps(scen, sort_keys=True),
                        n_reps=total_reps, max_closure=max_closure)
    summary = {
        "kind": kind, "scenario": scen["name"], "n_reps": int(total_reps),
        "n_arms": len(ARMS), "shape_metrics": list(shape_m), "shape_diag": list(shape_d),
        "max_closure": float(max_closure), "wall_s": float(wall),
        "cpu_worker_s": float(cpu_workers), "cpu_parent_s": float(cpu_parent),
        "wall_x_workers_upper_s": float(wall * workers),
    }
    rc.write_json(out_dir / f"{kind}_{scen['name']}_receipt.json", summary, private=True)
    return summary


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--null-reps", type=int, default=rc.SYNTH_NULL_REPS)
    ap.add_argument("--known-reps", type=int, default=rc.SYNTH_KNOWN_REPS)
    ap.add_argument("--chunk", type=int, default=25)
    ap.add_argument("--scenarios", type=str, default="all")
    ap.add_argument("--out-dir", type=str, default=str(rc.PRIV / "synthetic"))
    args = ap.parse_args()
    if args.workers > 8:
        raise SystemExit("workers cap is 8")
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = None if args.scenarios == "all" else set(args.scenarios.split(","))
    receipts = []
    t_start = time.time()
    for kind, scens, reps in (("null", NULL_SCENARIOS, args.null_reps),
                              ("known", KNOWN_SCENARIOS, args.known_reps)):
        for scen in scens:
            if selected is not None and scen["name"] not in selected:
                continue
            path = out_dir / f"{kind}_{scen['name']}_private.npz"
            if path.exists():
                # Never overwrite an executed shard silently; skip only if receipt exists.
                if not (out_dir / f"{kind}_{scen['name']}_receipt.json").exists():
                    raise RuntimeError(f"existing private output without receipt: {path}")
                print(f"[skip existing] {kind} {scen['name']}", flush=True)
                continue
            print(f"[start] {kind} {scen['name']} reps={reps} workers={args.workers}", flush=True)
            rec = _run_scenario(kind, scen, reps, args.chunk, args.workers, out_dir)
            receipts.append(rec)
            print(f"[done] {kind} {scen['name']} wall={rec['wall_s']:.1f}s "
                  f"cpu_workers={rec['cpu_worker_s']:.1f}s closure={rec['max_closure']:.2e}", flush=True)
            rc.append_resource_event(f"synthetic_{kind}_{scen['name']}", rec)
    out = {
        "schema": "icme-r12-synthetic-run-summary-v1",
        "stage": "ICME-R12C",
        "created_utc": rc.now_utc(),
        "workers": int(args.workers),
        "null_reps": int(args.null_reps),
        "known_reps": int(args.known_reps),
        "receipts": receipts,
        "total_wall_s": float(time.time() - t_start),
        "max_rss_children_gb": float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / (1024.0 * 1024.0)),
    }
    rc.write_json(rc.PRIV / "receipts" / "R12_SYNTHETIC_RUN_RECEIPT.json", out, private=True)
    print(json.dumps(out, indent=2)[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
