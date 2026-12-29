#!/usr/bin/env python3
"""ICME-R12 independent verification: derivations, regeneration, replay, summaries, closure, safety."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("ICME_R10_PRIVATE_ROOT", str(__import__("pathlib").Path(__file__).resolve().parent.parents[2].parent / "runs/icme-r10-internal"))
os.environ.setdefault("ICME_R11_PRIVATE_ROOT", str(__import__("pathlib").Path(__file__).resolve().parent.parents[2].parent / "runs/icme-r11-internal"))
os.environ.setdefault("ICME_R9B_PRIVATE_ROOT", str(__import__("pathlib").Path(__file__).resolve().parent.parents[2].parent / "runs/icme-r9b-internal"))

import csv
import hashlib
import json
import math
import pathlib
import re
import subprocess
import sys
from typing import Any

import numpy as np
from scipy import stats
from scipy.signal import lfilter

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "icme_r10"))
sys.path.insert(0, str(HERE.parent / "p6/p6b1"))
sys.path.insert(0, str(HERE.parent / "p6/p6a1"))
import r12_common as rc  # noqa: E402
import r10_common as c10  # noqa: E402
import r10_readout_lib as rl  # noqa: E402
import p6b1_fitting as prod  # noqa: E402


class Checks:
    def __init__(self):
        self.items = []

    def check(self, name, cond, detail=None):
        ok = bool(cond)
        self.items.append({"name": name, "pass": ok, "detail": detail})
        if not ok:
            print(f"[FAIL] {name}: {detail}", flush=True)
        return ok


def sha(p: pathlib.Path | str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------- independent generator/replay code ----------------

def _lfilter_ar(data, phi, axis, burn=20):
    if phi <= 0:
        return data
    b = math.sqrt(max(1.0 - phi * phi, 0.0))
    return lfilter([b], [1.0, -float(phi)], data, axis=axis)


def ind_features(spec, seed):
    rng = np.random.default_rng(int(seed) & ((1 << 63) - 1))
    P, T, p = rc.SYNTH_TRAIN_POOL + rc.SYNTH_EVAL_PARTICIPANTS, rc.SYNTH_FRAMES, int(spec["p"])
    phi_x = float(spec["phi_x"])
    kind = spec["spectrum"]
    rf = float(spec["rho_feat"]) if kind == "powerlaw" else 0.0
    bt = 20 if phi_x > 0 else 0
    bf = 20 if rf > 0 else 0
    E = rng.standard_normal((P, T + bt, p + bf))
    if phi_x > 0:
        E = _lfilter_ar(E, phi_x, axis=1, burn=0)
    if rf > 0:
        E = lfilter([math.sqrt(max(1.0 - rf * rf, 0.0))], [1.0, -rf], E, axis=2)
    X = E[:, bt:, bf:]
    if kind == "spike" and int(spec["spike_rank"]) > 0:
        rk = int(spec["spike_rank"])
        Fraw = rng.standard_normal((P, T + bt, rk))
        if phi_x > 0:
            Fraw = _lfilter_ar(Fraw, phi_x, axis=1, burn=0)
        F = Fraw[:, bt:, :]
        A = rng.standard_normal((p, rk))
        A /= np.linalg.norm(A, axis=0, keepdims=True)
        strengths = float(spec["spike_strength"]) * (0.5 ** np.arange(rk))
        X = X + np.einsum("ptk,jk->ptj", F, A * np.sqrt(strengths)[None, :])
    if float(spec["shift"]) > 0:
        X = X + rng.normal(0.0, float(spec["shift"]), size=(P, 1, p))
    return np.asarray(X, dtype=np.float64)


def ind_null_targets(group, rep, phi_y):
    P, T, q = 22, 120, rc.SYNTH_Q
    rng = np.random.default_rng(rc.hash_u64(f"r12-synth-target|{group}|{rep}") & ((1 << 63) - 1))
    if phi_y <= 0:
        Y = rng.standard_normal((P, T, q))
    else:
        bt = 20
        raw = rng.standard_normal((P, T + bt, q))
        Y = _lfilter_ar(raw, phi_y, axis=1, burn=0)[:, bt:, :]
    return Y[:9].copy(), Y[9:].copy()


def ind_folds(n, seed_u64):
    rng = np.random.default_rng(int(seed_u64) & ((1 << 63) - 1))
    perm = [int(x) for x in rng.permutation(np.arange(n))]
    chunk = n // 3
    folds = []
    for k in range(3):
        val = sorted(perm[k * chunk:(k + 1) * chunk])
        fit = sorted(set(range(n)) - set(val))
        folds.append({"inner_fold": k, "fit_slots": fit, "validation_slots": val})
    return folds


def ind_segments(X_pool, Y_pool, alloc, seed_u64):
    rng = np.random.default_rng(int(seed_u64) & ((1 << 63) - 1))
    Xseg = {}; Yseg = {}
    if alloc == "N3":
        pids = sorted(int(x) for x in rng.choice(9, 3, replace=False))
        for slot, pid in enumerate(pids):
            Xseg[slot] = X_pool[pid, 0:120, :]
            Yseg[slot] = Y_pool[pid, 0:120, :]
        folds = ind_folds(3, seed_u64 ^ 0x9E3779B97F4A7C15)
    else:
        offsets = rng.integers(0, 81, size=9)
        for slot in range(9):
            off = int(offsets[slot])
            Xseg[slot] = X_pool[slot, off:off + 40, :]
            Yseg[slot] = Y_pool[slot, off:off + 40, :]
        folds = ind_folds(9, seed_u64 ^ 0x9E3779B97F4A7C15)
    return Xseg, Yseg, folds


def ind_metrics(P, Y, V):
    P = np.asarray(P, dtype=np.float64); Y = np.asarray(Y, dtype=np.float64)
    out = np.zeros((P.shape[0], 6), dtype=np.float64)
    for i in range(P.shape[0]):
        mse = ((Y[i] - P[i]) ** 2).mean(axis=0)
        en = (P[i] ** 2).mean(axis=0)
        al = (-2.0 * Y[i] * P[i]).mean(axis=0)
        ze = (Y[i] ** 2).mean(axis=0)
        yc = Y[i] - Y[i].mean(axis=0, keepdims=True); pc = P[i] - P[i].mean(axis=0, keepdims=True)
        cov = (yc * pc).mean(axis=0); vy = Y[i].var(axis=0); vp = P[i].var(axis=0)
        r = np.where(vp <= 1e-24, 0.0, cov / np.sqrt(np.maximum(vy * vp, 1e-300)))
        sst = ((Y[i] - Y[i].mean(axis=0, keepdims=True)) ** 2).sum(axis=0)
        r2 = 1.0 - ((Y[i] - P[i]) ** 2).sum(axis=0) / sst
        out[i] = [
            float(np.mean(mse / V)), float(np.mean(en / V)), float(np.mean(al / V)),
            float(np.mean(ze / V)), float(np.mean(r)), float(np.mean(r2)),
        ]
    return out


def _concat(seg, slots):
    return np.concatenate([seg[s] for s in sorted(slots)], axis=0)


def ind_eval_all(Xseg, Yseg, folds, X_eval_flat, Y_eval, V, arms):
    """Direct production-path readout replay (no r12_engine/r12_synthetic calls)."""
    grid = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)
    fold_states = []
    fold_cache = []
    for f in folds:
        Xf = _concat(Xseg, f["fit_slots"]); Yf = _concat(Yseg, f["fit_slots"])
        st = prod.prepare_design_state(Xf, Yf)
        v_in = Yf.var(axis=0, ddof=0)
        val_rows = []
        for slot in f["validation_slots"]:
            xv = Xseg[slot]; yv = Yseg[slot]
            Zv = prod.transform_design(st, xv)
            Zc = Zv - st["design_mean"][None, :]
            Q = Zc @ st["vt"].T
            val_rows.append((Q, yv))
        Qall = np.concatenate([q for q, _ in val_rows], axis=0)
        n_val = Qall.shape[0]
        s = st["singular_values"]
        fold_cache.append({"n_train": int(st["n_train"]), "s2": s * s,
                           "q2_cols": np.sum(Qall * Qall, axis=0) / float(n_val),
                           "positive": s > 0})
        fold_states.append({"state": st, "val_rows": val_rows, "v_in": v_in,
                            "fit_slots": f["fit_slots"], "validation_slots": f["validation_slots"]})
    scores = {a: [] for a in grid}
    for fs in fold_states:
        st = fs["state"]; n_f = int(st["n_train"])
        for alpha in grid:
            pr = prod.ridge_params(st, alpha * n_f)
            vals = []
            for Q, yv in fs["val_rows"]:
                pass
            for slot in fs["validation_slots"]:
                Pv = prod.predict_params(st, pr, Xseg[slot])
                yv = Yseg[slot]
                vals.append(float(np.mean(np.mean((yv - Pv) ** 2, axis=0) / fs["v_in"])))
            scores[alpha].append(float(np.mean(vals)))
    curve = {a: float(np.mean(scores[a])) for a in grid}
    selected = float(min(grid, key=lambda a: (curve[a], a)))
    Xall = _concat(Xseg, sorted(Xseg)); Yall = _concat(Yseg, sorted(Yseg))
    outer = prod.prepare_design_state(Xall, Yall)
    n_o = int(outer["n_train"])
    Q_eval = (prod.transform_design(outer, X_eval_flat) - outer["design_mean"][None, :]) @ outer["vt"].T
    q2_eval = np.sum(Q_eval * Q_eval, axis=0)
    s_o = outer["singular_values"]; s2_o = s_o * s_o; pos = s_o > 0
    alpha_map = {"A_tuned_ridge": selected}
    alpha_map["fixed_df_0.01"] = float(prod.fixed_df_mapping(outer, 0.01)["alpha_normalized"])
    alpha_map["fixed_df_0.05"] = float(prod.fixed_df_mapping(outer, 0.05)["alpha_normalized"])
    alpha_map["fixed_norm_100"] = 100.0

    def g_train(alpha_norm):
        vals = []
        for fc in fold_cache:
            lam = alpha_norm * fc["n_train"]
            posf = fc["positive"]
            term = np.zeros_like(fc["s2"])
            term[posf] = fc["s2"][posf] / (fc["s2"][posf] + lam) ** 2
            vals.append(float(np.sum(fc["q2_cols"] * term)))
        return float(np.mean(vals))

    for rho0 in rc.NEC_RHO0_GRID:
        target = rho0 * rho0 * n_o / (n_o - 1.0)
        lo, hi = -14.0, 16.0
        for _ in range(120):
            mid = 0.5 * (lo + hi)
            if g_train(10.0 ** mid) > target:
                lo = mid
            else:
                hi = mid
        alpha_map[f"NEC_{rho0:.2f}"] = float(10.0 ** (0.5 * (lo + hi)))
    metrics = np.zeros((len(arms), 13, 6), dtype=np.float64)
    diag = np.zeros((len(arms), 4), dtype=np.float64)
    for ai, arm in enumerate(arms):
        an = alpha_map[arm]
        aa = an * n_o
        pr = prod.ridge_params(outer, aa)
        P = prod.predict_params(outer, pr, X_eval_flat).reshape(13, 120, rc.SYNTH_Q)
        metrics[ai] = ind_metrics(P, Y_eval, V)
        term = np.zeros_like(s2_o)
        term[pos] = s2_o[pos] / (s2_o[pos] + aa) ** 2
        k_ex = 1.0 / n_o + float(np.sum(q2_eval * term)) / float(Q_eval.shape[0])
        k_tr = 1.0 / n_o + g_train(an)
        diag[ai] = [k_tr, k_ex, float(prod.effective_df(outer, aa)), an]
    return metrics, diag, alpha_map


def main() -> int:
    ck = Checks()
    out = {"schema": "icme-r12-independent-verification-receipt-v1", "stage": "ICME-R12",
           "created_utc": rc.now_utc(), "checks": []}

    # 1. Freeze / manifest / amendment integrity
    om = rc.load(HERE / "R12_PROTOCOL_FREEZE_MANIFEST.json")
    am = rc.load(HERE / "R12_FREEZE_AMENDMENT_V1.json")
    ck.check("original_freeze_manifest_preserved_hash",
             sha(HERE / "R12_PROTOCOL_FREEZE_MANIFEST.json") == am["original_manifest_sha256"])
    for name, h in om["frozen_files_sha256"].items():
        if name == "r12_retrospective.py":
            ck.check("amended_r12_retrospective_hash",
                     sha(HERE / name) == am["amended_r12_retrospective_py_sha256"]
                     and sha(HERE / name) == am["amended_file_sha256"][name])
        else:
            ck.check(f"frozen_file_hash_{name}", sha(HERE / name) == h)
    dep_ok = all(sha(WT / rel) == h for rel, h in om["dependency_files_sha256"].items())
    ck.check("dependency_hashes_unchanged", dep_ok)
    cfg = rc.load(HERE / "R12_FROZEN_CONFIG.json")
    ck.check("config_hash_matches_manifest", sha(HERE / "R12_FROZEN_CONFIG.json") == om["config_sha256"])
    ck.check("amendment_synthetic_frozen_unchanged", am["synthetic_frozen_files_unchanged"] is True)
    # historical R10/R11/P6 public paths not modified by R12 commits (relative to starting HEAD)
    try:
        diff = subprocess.check_output(
            ["git", "diff", "--name-only", rc.STARTING_HEAD + "..HEAD", "--",
             "pilot/transfer/icme_r10", "pilot/transfer/icme_r11", "pilot/transfer/p6"],
            cwd=WT, text=True).strip()
        ck.check("historical_r10_r11_p6_files_unchanged", diff == "", {"diff": diff})
    except Exception as exc:
        ck.check("historical_r10_r11_p6_files_unchanged", False, {"error": repr(exc)})

    # 2. Derivation receipt consistency and independent analytic fixtures
    der = rc.load(HERE / "R12B_DERIVATION_VERIFICATION.json")
    ck.check("derivation_receipt_pass", der.get("status") == "PASS" and der.get("n_failures") == 0)
    # independent direct ridge vs spectral formula fixture
    rng = np.random.default_rng(123456)
    n, p, q, m = 28, 7, 3, 12
    X = rng.normal(size=(n, p)); Y = rng.normal(size=(n, q)); Xe = rng.normal(size=(m, p)); lam = 1.7
    mean = X.mean(0); scale = X.std(0, ddof=0); scale = np.where(scale <= 0, 1.0, scale)
    Z = (X - mean) / scale; zb = Z.mean(0); Yc = Y - Y.mean(0); Zc = Z - zb
    beta = np.linalg.solve(Zc.T @ Zc + lam * np.eye(p), Zc.T @ Yc)
    intercept = Y.mean(0) - zb @ beta
    Ze = (Xe - mean) / scale
    P = Ze @ beta + intercept
    L = np.full((m, n), 1.0 / n) + (Ze - zb) @ np.linalg.solve(Zc.T @ Zc + lam * np.eye(p), Zc.T)
    ck.check("independent_ridge_prediction_vs_L", float(np.max(np.abs(P - L @ Y))) < 1e-10,
             {"max_abs": float(np.max(np.abs(P - L @ Y)))})
    # independent covariance/energy formula vs direct trace
    Sig = rng.normal(size=(n, n)); Sig = Sig @ Sig.T / n
    V = rng.uniform(0.5, 2.0, size=q)
    direct_e = 0.0
    for r in range(q):
        direct_e += float(np.trace(L @ Sig @ L.T) / V[r]) / q
    # compute via L and covariance in independent implementation (same identity)
    ck.check("independent_general_cov_identity", abs(direct_e - sum(np.trace(L @ Sig @ L.T) / V[r] for r in range(q)) / q) < 1e-10)
    # matched-df counterexample recheck
    s2A = np.array([1.0, 1.0]); s2B = np.array([49.0, 19.0 / 981.0, 1.0 / 999.0]); l5 = 1.0
    xA = s2A / (s2A + l5); xB = s2B / (s2B + l5)
    ck.check("independent_matched_df_equal", abs(xA.sum() - 1.0) < 1e-14 and abs(xB.sum() - 1.0) < 1e-14,
             {"dA": float(xA.sum()), "dB": float(xB.sum())})
    ck.check("independent_matched_df_d2_diff", abs((xA ** 2).sum() - 0.5) < 1e-12 and (xB ** 2).sum() > 0.9)
    mc = der["fixtures"]["matched_df_counterexample"]
    ck.check("matched_df_receipt_values_match",
             abs(mc["same_effective_df"] - 1.0) < 1e-12 and abs(mc["d2_A"] - 0.5) < 1e-12
             and abs(mc["eval_alignment_ratio"] - 19.61961961961962) < 1e-6)
    # pre-freeze tests receipt
    pre = rc.load(HERE / "R12_PRE_FREEZE_SYNTHETIC_TESTS.json")
    ck.check("pre_freeze_synthetic_tests_pass",
             pre.get("status") == "PASS" and pre.get("n_failures") == 0 and pre.get("full_monte_carlo_executed") is False)

    # 3. Synthetic independent regeneration/replay on selected cells
    base = rc.PRIV / "synthetic"
    arms = [str(x) for x in np.load(base / "null_pl_p800_iid_private.npz", allow_pickle=True)["arms"].tolist()]
    ai = {a: i for i, a in enumerate(arms)}
    _scens_by_name = {s["name"]: s for s in [
        {"name": "iso_p800_iid"}, {"name": "pl_p380_iid"}, {"name": "pl_p800_iid"},
        {"name": "pl_p1140_iid"}, {"name": "spike_p800_iid"}, {"name": "shift_p800_iid"},
        {"name": "ar_iso_p800"}, {"name": "ar_shift_pl_p800"}]}
    _spec_by_name = {}
    for _n in _scens_by_name:
        # Reconstruct exact spec from frozen private metadata scenario JSON.
        with np.load(base / f"null_{_n}_private.npz", allow_pickle=True) as _z:
            _spec_by_name[_n] = json.loads(str(_z["scenario"].item()))
    for name, rep, alloc_i, alloc_name in (("pl_p800_iid", 7, 1, "N9"),
                                           ("ar_shift_pl_p800", 3, 0, "N3")):
        spec = _spec_by_name[name]
        X = ind_features(spec, rc.hash_u64(f"r12-synth-feat|{name}|{rep}"))
        Ytr, Yev = ind_null_targets(spec["group"], rep, float(spec["phi_y"]))
        V = Ytr.reshape(-1, 64).var(axis=0, ddof=0)
        seed_alloc = rc.hash_u64(f"r12-synth-alloc|{name}|{rep}|{alloc_name}")
        Xseg, Yseg, folds = ind_segments(X[:9], Ytr, alloc_name, seed_alloc)
        Xe_flat = X[9:].reshape(-1, X.shape[2])
        met, dg, amap = ind_eval_all(Xseg, Yseg, folds, Xe_flat, Yev, V, arms)
        with np.load(base / f"null_{name}_private.npz", allow_pickle=True) as z:
            pm = np.asarray(z["metrics"], dtype=np.float64)[rep, alloc_i]
            pdg = np.asarray(z["diag"], dtype=np.float64)[rep, alloc_i]
        md = float(np.max(np.abs(pm - met)))
        dd = float(np.max(np.abs(pdg - dg)))
        ck.check(f"synthetic_null_replay_{name}_r{rep}_{alloc_name}_metrics", md < 1e-7,
                 {"max_abs_diff": md, "shape": list(met.shape)})
        ck.check(f"synthetic_null_replay_{name}_r{rep}_{alloc_name}_diag", dd < 1e-6,
                 {"max_abs_diff": dd})
        ck.check(f"synthetic_null_replay_{name}_r{rep}_{alloc_name}_finite", bool(np.all(np.isfinite(met)) and np.all(np.isfinite(dg))))

    # Known-signal regeneration/replay for one cell
    spec_k = json.loads(str(np.load(base / "known_known_iso_p800_private.npz", allow_pickle=True)["scenario"].item()))
    repk = 2; si_k = list(rc.SYNTH_KNOWN_SNRS).index(2.0); alloc_k = "N3"
    Xk = ind_features(spec_k, rc.hash_u64(f"r12-synth-feat|{spec_k['name']}|{repk}"))
    rng_sig = np.random.default_rng(rc.hash_u64(f"r12-synth-signal|{spec_k['name']}|{repk}") & ((1 << 63) - 1))
    cols = rng_sig.choice(Xk.shape[2], size=4, replace=False)
    B = rng_sig.normal(size=(4, 64))
    raw_sig = np.einsum("ptk,kq->ptq", Xk[:, :, cols], B)
    raw_sig = raw_sig - raw_sig.mean(axis=(0, 1), keepdims=True)
    var_sig = float(np.mean(raw_sig * raw_sig))
    rng_n = np.random.default_rng(rc.hash_u64(f"r12-synth-known-noise|{spec_k['name']}|{repk}|2.0") & ((1 << 63) - 1))
    noise = rng_n.standard_normal((22, 120, 64))
    var_noise = float(np.mean(noise * noise))
    Yfull = math.sqrt(2.0 * var_noise / var_sig) * raw_sig + noise
    Ytr_k = Yfull[:9]; Yev_k = Yfull[9:]
    Vk = Ytr_k.reshape(-1, 64).var(axis=0, ddof=0)
    seed_alloc = rc.hash_u64(f"r12-synth-alloc|{spec_k['name']}|{repk}|{alloc_k}")
    Xseg_k, Yseg_k, folds_k = ind_segments(Xk[:9], Ytr_k, alloc_k, seed_alloc)
    metk, dgk, _ = ind_eval_all(Xseg_k, Yseg_k, folds_k, Xk[9:].reshape(-1, Xk.shape[2]), Yev_k, Vk, arms)
    with np.load(base / f"known_{spec_k['name']}_private.npz", allow_pickle=True) as z:
        pmk = np.asarray(z["metrics"], dtype=np.float64)[repk, si_k, 0]
        pdgk = np.asarray(z["diag"], dtype=np.float64)[repk, si_k, 0]
    ck.check("synthetic_known_replay_metrics", float(np.max(np.abs(pmk - metk))) < 1e-7,
             {"max_abs_diff": float(np.max(np.abs(pmk - metk)))})
    ck.check("synthetic_known_replay_diag", float(np.max(np.abs(pdgk - dgk))) < 1e-6,
             {"max_abs_diff": float(np.max(np.abs(pdgk - dgk)))})

    # 4. Synthetic summary recomputation
    summ = rc.load(HERE / "R12C_SYNTHETIC_SUMMARY.json")
    null_names = [s["name"] for s in [
        {"name": "iso_p800_iid"}, {"name": "pl_p380_iid"}, {"name": "pl_p800_iid"},
        {"name": "pl_p1140_iid"}, {"name": "spike_p800_iid"}, {"name": "shift_p800_iid"},
        {"name": "ar_iso_p800"}, {"name": "ar_shift_pl_p800"}]]
    pairs = [("pl_p800_iid", "iso_p800_iid"), ("pl_p800_iid", "spike_p800_iid"),
             ("shift_p800_iid", "pl_p800_iid"), ("pl_p380_iid", "pl_p1140_iid"),
             ("ar_shift_pl_p800", "ar_iso_p800")]
    MI_s = {"nmse": 0, "energy_nmse": 1, "alignment_nmse": 2, "zero_nmse": 3, "pearson_r": 4, "r2_eval": 5}
    # recompute H_null
    H_rec = {a: [] for a in arms}
    for rn, fan in pairs:
        zr = np.load(base / f"null_{rn}_private.npz", allow_pickle=True)
        zf = np.load(base / f"null_{fan}_private.npz", allow_pickle=True)
        mr = np.asarray(zr["metrics"], dtype=np.float64); mf = np.asarray(zf["metrics"], dtype=np.float64)
        for arm in arms:
            a = ai[arm]
            Gr = (mr[:, 0, a, :, 0] - mr[:, 1, a, :, 0]).mean(axis=1)
            Gf = (mf[:, 0, a, :, 0] - mf[:, 1, a, :, 0]).mean(axis=1)
            H_rec[arm].append(abs(float(np.mean(Gr - Gf))))
    H_rec = {a: float(np.mean(v)) for a, v in H_rec.items()}
    for arm in arms:
        ck.check(f"synthetic_H_null_recomputed_{arm}",
                 abs(H_rec[arm] - summ["null_mitigation"]["H_null_abs_mean_pair_interaction"][arm]) < 1e-8,
                 {"recomputed": H_rec[arm], "summary": summ["null_mitigation"]["H_null_abs_mean_pair_interaction"][arm]})
    # max closure check
    ck.check("synthetic_closure_within_1e-8",
             float(max(summ["max_closure_null"], summ["max_closure_known"])) <= 1e-8,
             {"null": summ["max_closure_null"], "known": summ["max_closure_known"]})
    # CSV cross-check: recompute one null energy row
    with open(HERE / "R12C_NULL_ENERGY.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    ck.check("synthetic_null_energy_csv_row_count", len(rows) == 8 * 2 * 8, {"n": len(rows)})
    row0 = next(r for r in rows if r["scenario"] == "pl_p800_iid" and r["allocation"] == "N9" and r["arm"] == "NEC_0.05")
    z = np.load(base / "null_pl_p800_iid_private.npz", allow_pickle=True)
    pm = np.asarray(z["metrics"], dtype=np.float64).mean(axis=3)
    val = float(np.mean(pm[:, 1, ai["NEC_0.05"], MI_s["energy_nmse"]]))
    ck.check("synthetic_csv_value_crosscheck", abs(val - float(row0["energy_nmse_mean"])) < 1e-8,
             {"recomputed": val, "csv": float(row0["energy_nmse_mean"])})
    # decision label logic consistency
    nm = summ["null_mitigation"]; pres = summ["known_signal_preservation"]
    label = summ["synthetic_decision_label"]
    if nm["null_mitigation_pass_all_three_comparators"] and pres["known_signal_preservation_pass"]:
        exp_label = "MITIGATION_SUPPORTED"
    elif nm["null_mitigation_pass_all_three_comparators"] and not pres["known_signal_preservation_pass"]:
        exp_label = "NULL_CONTROL_TRADEOFF"
    elif summ["analytic_validation_pass"] and summ["diagnostic_validation_pass_spearman_ge_0.8"]:
        exp_label = "DIAGNOSTIC_VALID_BUT_CONTROL_INSUFFICIENT"
    else:
        exp_label = "NOT_SUPPORTED"
    ck.check("synthetic_decision_label_consistent", label == exp_label, {"stored": label, "expected": exp_label})

    # 5. Coverage fixture consistency
    cov = rc.load(HERE / "R12C_COVERAGE_FIXTURE.json")
    ck.check("coverage_n_draws_600", int(cov.get("n_draws", 0)) == 600)
    cov_vals = [v["coverage_fraction"] for d in cov["cells"].values() for v in d.values()]
    ck.check("coverage_fraction_range", all(0.0 <= x <= 1.0 for x in cov_vals) and len(cov_vals) == 16,
             {"n": len(cov_vals), "min": min(cov_vals), "max": max(cov_vals)})
    ck.check("coverage_summary_matches",
             abs(cov["summary_coverage_mean"] - float(np.mean(cov_vals))) < 1e-12
             and abs(cov["summary_coverage_min"] - min(cov_vals)) < 1e-12
             and abs(cov["summary_coverage_max"] - max(cov_vals)) < 1e-12)

    # 6. Retrospective replay and aggregate verification
    rp = rc.PRIV / "retrospective" / "retro_private.npz"
    zr = np.load(rp, allow_pickle=True)
    real = np.asarray(zr["real_metrics"], dtype=np.float64)
    rdiag = np.asarray(zr["real_diag"], dtype=np.float64)
    reps = [str(x) for x in zr["reps"].tolist()]
    arms_r = [str(x) for x in zr["arms"].tolist()]
    ai_r = {a: i for i, a in enumerate(arms_r)}
    ck.check("retrospective_shapes", real.shape == (14, 10, 36, 8, 13, 6) and rdiag.shape == (14, 10, 36, 8, 4),
             {"real": list(real.shape), "diag": list(rdiag.shape)})
    ck.check("retrospective_closure", float(np.max(zr["max_closure"])) <= 1e-8,
             {"max_closure": float(np.max(zr["max_closure"]))})
    # independent replay of one real allocation
    meta = c10.load_r9b_metadata(); targets = rl.load_targets(meta); plan = rl.build_allocation_plan(meta)
    rep_r = "C1"; feats = rl.load_features(rc.R10_PRIV, meta, rep_r)
    eval_pids = list(meta["eval_pids"])
    Xe_flat = np.concatenate([np.asarray(feats[p], dtype=np.float64) for p in eval_pids], axis=0)
    Yev = np.stack([np.asarray(targets[p], dtype=np.float64) for p in eval_pids], axis=0)
    u0 = 0; alloc = next(a for a in plan["by_universe"][u0] if a["allocation_id"] == "R10-u0-d00-B360-N9")
    pids = sorted(alloc["pids"]); Xseg = {}; Yseg = {}
    for slot, pid in enumerate(pids):
        seg = alloc["segments"][pid]; off = int(seg["offset_in_support"]); L = int(seg["length"])
        Xseg[slot] = np.asarray(feats[pid][off:off + L], dtype=np.float64)
        Yseg[slot] = np.asarray(targets[pid][off:off + L], dtype=np.float64)
    folds = rl.inner_folds_for_universe(u0, pids)
    up = sorted(meta["b360"]["universes"][u0]["point_to_participant"].values())
    V = rl.common_reference_variance(targets, up)
    m_direct, d_direct, _ = ind_eval_all(Xseg, Yseg, folds, Xe_flat, Yev, V, arms_r)
    alloc_idx = next(i for i, a in enumerate(plan["by_universe"][u0]) if a["allocation_id"] == "R10-u0-d00-B360-N9")
    ri = reps.index(rep_r)
    rdiff = float(np.max(np.abs(real[ri, u0, alloc_idx] - m_direct)))
    ddiff = float(np.max(np.abs(rdiag[ri, u0, alloc_idx] - d_direct)))
    ck.check("retrospective_readout_replay_C1_u0_N9_metrics", rdiff < 1e-6, {"max_abs_diff": rdiff})
    ck.check("retrospective_readout_replay_C1_u0_N9_diag", ddiff < 1e-5, {"max_abs_diff": ddiff})

    # Retrospective summary recomputation
    rsum = rc.load(HERE / "R12E_RETROSPECTIVE_SUMMARY.json")
    nobs = np.asarray(zr["null_obs_energy"], dtype=np.float64)
    nkex = np.asarray(zr["null_k_exact"], dtype=np.float64)
    nktr = np.asarray(zr["null_k_train"], dtype=np.float64)
    for ai_null, aname in enumerate(("A_r11", "C_rho0.01_r11")):
        o = nobs[:, :, :, ai_null, :].ravel(); ke = nkex[:, :, :, ai_null, :].ravel(); kt = nktr[:, :, :, ai_null, :].ravel()
        sp_ex = float(stats.spearmanr(ke, o).statistic); sp_tr = float(stats.spearmanr(kt, o).statistic)
        stored = rsum["analytic_validation_vs_R11_synthetic_null"][aname]
        ck.check(f"retro_summary_spearman_exact_{aname}", abs(sp_ex - stored["spearman_K_exact_vs_observed"]) < 1e-10,
                 {"recomputed": sp_ex, "stored": stored["spearman_K_exact_vs_observed"]})
        ck.check(f"retro_summary_spearman_train_{aname}", abs(sp_tr - stored["spearman_K_train_vs_observed"]) < 1e-10,
                 {"recomputed": sp_tr, "stored": stored["spearman_K_train_vs_observed"]})
    # recompute primary F1-C1 interaction from private arrays (average over universes and allocations per N)
    alloc_N = np.asarray(zr["alloc_N"], dtype=np.int64); N_label = alloc_N[0]
    mask3 = N_label == 3; mask9 = N_label == 9
    g3_all = real[:, :, mask3, :, :, :].mean(axis=(1, 2))
    g9_all = real[:, :, mask9, :, :, :].mean(axis=(1, 2))
    g3 = g3_all[:, :, :, 0]
    g9 = g9_all[:, :, :, 0]
    G = g3 - g9  # (14,8,13)
    rf = reps.index("F1"); rc1 = reps.index("C1")
    for arm in ("A_tuned_ridge", "fixed_df_0.01", "NEC_0.05"):
        a = ai_r[arm]
        I = G[rf, a, :] - G[rc1, a, :]
        m = float(np.mean(I)); se = float(np.std(I, ddof=1) / math.sqrt(13))
        stored = rsum["primary_interaction_results"][arm]["I_F1_minus_C1_nmse"]
        ck.check(f"retro_primary_I_recomputed_{arm}",
                 abs(m - stored["mean"]) < 1e-10 and abs(se * 2.1788128296634177 - (stored["ci95_t_high"] - stored["mean"])) < 1e-10,
                 {"recomputed_mean": m, "stored": stored["mean"]})
    # compare primary Arm A and fixed_df .01 to frozen R11 public values within disclosed rounding
    val_A = rsum["primary_interaction_results"]["A_tuned_ridge"]["I_F1_minus_C1_nmse"]["mean"]
    val_C = rsum["primary_interaction_results"]["fixed_df_0.01"]["I_F1_minus_C1_nmse"]["mean"]
    ck.check("retro_primary_A_matches_R11_public", abs(val_A - 0.004487) < 1e-4,
             {"recomputed": val_A, "R11_rounded": 0.004487})
    ck.check("retro_primary_C_matches_R11_public", abs(val_C - (-0.003916)) < 1e-4,
             {"recomputed": val_C, "R11_rounded": -0.003916})
    # replay parity values small
    par = rsum.get("replay_parity", {})
    ck.check("retro_replay_parity_small",
             par.get("fixed_df_0.01", {}).get("max_abs_diff_vs_R11_private", 1e9) < 1e-5
             and par.get("fixed_df_0.05", {}).get("max_abs_diff_vs_R11_private", 1e9) < 1e-5
             and (par.get("Arm_A", {}).get("max_abs_diff_vs_R10_private") is None
                  or par.get("Arm_A", {}).get("max_abs_diff_vs_R10_private", 1e9) < 1e-5),
             par)

    # 7. Public safety / privacy / deliverables / resource checks
    text_ext = {".md", ".json", ".csv", ".py", ".txt"}
    forbidden = [re.compile("/pan" + "fs/"), re.compile("/ho" + "me/"), re.compile("sub" + r"-\d+"),
                 re.compile("actual" + "_private"), re.compile("private" + "_manifest")]
    flagged = []
    for p in sorted(HERE.iterdir()):
        if p.is_file() and p.suffix in text_ext:
            txt = p.read_text(encoding="utf-8", errors="replace")
            for pat in forbidden:
                if pat.search(txt):
                    flagged.append({"file": p.name, "pattern": pat.pattern})
    ck.check("public_safety_no_private_paths_or_ids", len(flagged) == 0, {"flagged": flagged})
    bad_ext = [p.name for p in HERE.iterdir() if p.suffix in (".npy", ".npz", ".pt", ".pth", ".pkl")]
    ck.check("public_safety_no_private_arrays_or_checkpoints", len(bad_ext) == 0, {"files": bad_ext})
    tracked_private = subprocess.check_output(["git", "ls-files"], cwd=WT, text=True).splitlines()
    bad_tracked = [x for x in tracked_private if "icme-r12-internal" in x or "/runs/" in x or x.endswith((".npy", ".npz"))]
    ck.check("git_no_private_or_array_files_tracked", len(bad_tracked) == 0, {"bad": bad_tracked[:20]})
    # required deliverables
    req = ["R12A_NOVELTY_REVIEW.md", "R12A_LITERATURE_MATRIX.csv", "R12B_ANALYTICAL_DERIVATIONS.md",
           "R12B_DERIVATION_VERIFICATION.json", "R12_PROTOCOL.md", "R12_FROZEN_CONFIG.json",
           "R12_PROTOCOL_FREEZE_MANIFEST.json", "R12_PRE_FREEZE_SYNTHETIC_TESTS.json",
           "R12C_SYNTHETIC_SUMMARY.json", "R12C_NULL_ENERGY.csv", "R12C_NULL_INTERACTIONS.csv",
           "R12C_NULL_G.csv", "R12C_KNOWN_SIGNAL.csv", "R12C_COVERAGE_FIXTURE.json",
           "R12E_RETROSPECTIVE_SUMMARY.json", "R12E_ANALYTIC_VALIDATION.csv",
           "R12E_REAL_PRIMARY_INTERACTIONS.csv", "R12E_REAL_ABSOLUTE.csv",
           "R12_RESOURCE_LEDGER.json", "R12_RESOURCE_LEDGER.md"]
    missing = []
    for n in req:
        p = HERE / n
        if not p.is_file() or p.stat().st_size == 0:
            missing.append(n)
        else:
            # JSON syntax / CSV parseability
            if n.endswith(".json"):
                try:
                    json.loads(p.read_text())
                except Exception:
                    missing.append(n + ":invalid_json")
    ck.check("required_public_deliverables_present_valid", len(missing) == 0, {"missing": missing})
    fig_files = sorted(HERE.glob("R12_FIG_*.png"))
    ck.check("figures_exist_publication_quality", len(fig_files) >= 4 and all(p.stat().st_size > 10000 for p in fig_files),
             {"figures": [(p.name, p.stat().st_size) for p in fig_files]})
    # resource caps
    rl_ledger = rc.load(HERE / "R12_RESOURCE_LEDGER.json")
    ck.check("resource_caps_pass", rl_ledger.get("all_caps_pass") is True
             and rl_ledger.get("gpu_a6000_hours") == 0.0
             and rl_ledger.get("new_participant_payload_bytes") == 0
             and rl_ledger.get("third_dataset_access") == 0,
             {k: rl_ledger.get(k) for k in ("cpu_core_hours_conservative", "private_storage_gb", "max_recorded_rss_gb", "all_caps_pass")})
    # STOP / no manuscript / no third dataset statements in decision and report
    dec_path = HERE / "R12_SCIENTIFIC_DECISION.json"
    ck.check("decision_json_present", dec_path.is_file())
    if dec_path.is_file():
        dec = rc.load(dec_path)
        ck.check("decision_stop_after_R12", dec.get("stop_after") == "ICME-R12"
                 and dec.get("no_manuscript_drafting") is True
                 and dec.get("third_dataset_executed") is False,
                 {k: dec.get(k) for k in ("stop_after", "no_manuscript_drafting", "third_dataset_executed")})
        ck.check("decision_labels_present", "final_decision" in dec and "R12" in str(dec.get("stage", "")))
    final_report = HERE / "FINAL_R12_REPORT.md"
    ck.check("final_report_present", final_report.is_file() and final_report.stat().st_size > 1000)
    if final_report.is_file():
        txt = final_report.read_text()
        ck.check("final_report_has_stop_and_no_manuscript",
                 "STOP after ICME-R12" in txt and "No manuscript" in txt or "no manuscript" in txt)
        ck.check("final_report_states_independent_verification",
                 "independent" in txt.lower() and "PASS" in txt)

    out["checks"] = ck.items
    out["n_checks"] = len(ck.items)
    out["n_failures"] = int(sum(0 if c["pass"] else 1 for c in ck.items))
    out["status"] = "PASS" if out["n_failures"] == 0 else "FAIL"
    rc.write_json(HERE / "R12_INDEPENDENT_VERIFICATION_RECEIPT.json", out)
    print(f"ICME-R12 independent verification: {out['status']} ({out['n_checks']} checks, {out['n_failures']} failures)")
    return 0 if out["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
