#!/usr/bin/env python3
"""ICME-R12C predeclared fixed-design uncertainty/coverage fixture."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import json
import math
import multiprocessing as mp
import pathlib
import sys
import time
from typing import Any

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12_common as rc  # noqa: E402
import r12_engine as eng  # noqa: E402
import r12_synthetic as syn  # noqa: E402

T975_12 = 2.1788128296634177
FIXED_ARMS = ("fixed_df_0.01", "fixed_df_0.05", "fixed_norm_100", "NEC_0.05")
COVERAGE_REPS = 600
FEATURE_SEED = 2026122399
TARGET_PHIS = {"iid": 0.0, "ar1_phi0.7": 0.7}

_CTX: dict[str, Any] = {}


def _build_context():
    if _CTX:
        return _CTX
    spec = syn.NULL_SCENARIOS[5]  # shift_p800_iid geometry (p=800, powerlaw + participant shift)
    X = syn.generate_features(spec, FEATURE_SEED)
    X_pool = X[:rc.SYNTH_TRAIN_POOL]
    X_eval = X[rc.SYNTH_TRAIN_POOL:]
    X_eval_flat = X_eval.reshape(-1, X.shape[2])
    out = {}
    for alloc in ("N3", "N9"):
        # Dummy zero targets only for segment construction; Y not used in cache.
        Y_dummy = np.zeros_like(X_pool[:, :, :1]).repeat(rc.SYNTH_Q, axis=2)
        Xseg, Yseg, folds = syn.make_segments(X_pool, Y_dummy, alloc,
                                              rc.hash_u64(f"r12-coverage-alloc|{alloc}"))
        cache = syn.build_feature_cache(Xseg, folds, X_eval_flat)
        outer = cache["outer_state"]
        n_o = cache["n_outer"]
        arm_alpha = {a: float(cache["arm_alpha"][a]) for a in FIXED_ARMS}
        # exact per-eval-participant condition means
        truth = {}
        for model, phi in TARGET_PHIS.items():
            K_part = {}
            for arm in FIXED_ARMS:
                alpha = arm_alpha[arm]
                alpha_actual = alpha * n_o
                if phi <= 0:
                    # iid rows, unit variance, V=1 fixed: K = 1/n + ||M_p||_F^2 / T
                    term = np.zeros_like(cache["s2_outer"])
                    term[cache["pos_outer"]] = cache["s2_outer"][cache["pos_outer"]] / (
                        cache["s2_outer"][cache["pos_outer"]] + alpha_actual) ** 2
                    Qp = cache["Q_eval"].reshape(rc.SYNTH_EVAL_PARTICIPANTS, rc.SYNTH_FRAMES, -1)
                    q2p = np.sum(Qp * Qp, axis=1)  # 13 x rank
                    vals = 1.0 / n_o + (q2p @ term) / float(rc.SYNTH_FRAMES)
                else:
                    vals = []
                    state = outer
                    # blocks in slot order (sorted slots); cached segments order is sorted slots 0..n-1
                    blocks = []
                    if alloc == "N3":
                        blocks = [120, 120, 120]
                    else:
                        blocks = [40] * 9
                    # cache fold state slots order corresponds sorted slot keys; training design rows in cache built sorted Xseg keys
                    for p in range(rc.SYNTH_EVAL_PARTICIPANTS):
                        Lp = eng.linear_map(state, X_eval[p], alpha_actual)
                        tr_sum = 0.0
                        st = 0
                        for B in blocks:
                            idx = np.arange(B)
                            R = phi ** np.abs(idx[:, None] - idx[None, :])
                            Lb = Lp[:, st:st + B]
                            tr_sum += float(np.sum((Lb @ R) * Lb))
                            st += B
                        vals.append(tr_sum / float(rc.SYNTH_FRAMES))
                    vals = np.asarray(vals, dtype=np.float64)
                K_part[arm] = vals
            truth[model] = {a: float(np.mean(K_part[a])) for a in FIXED_ARMS}
        out[alloc] = {
            "cache": cache, "arm_alpha": arm_alpha, "n_train": n_o,
            "blocks": [120, 120, 120] if alloc == "N3" else [40] * 9,
            "truth": truth,
        }
    _CTX.update(out)
    return _CTX


def _coverage_task(args):
    start, end = args
    ctx = _build_context()
    models = list(TARGET_PHIS.keys())
    arms = list(FIXED_ARMS)
    n_reps = end - start
    # arrays per alloc/model/arm: energy mean per draw, CI lo/hi, truth, cover
    rec = {}
    for alloc in ("N3", "N9"):
        c = ctx[alloc]
        cache = c["cache"]
        outer = cache["outer_state"]
        n_o = c["n_train"]
        U = outer["U"]
        Q = cache["Q_eval"]
        q = rc.SYNTH_Q
        for model in models:
            phi = TARGET_PHIS[model]
            arr = {arm: {"mean": np.zeros(n_reps), "lo": np.zeros(n_reps),
                         "hi": np.zeros(n_reps), "cover": np.zeros(n_reps, dtype=bool),
                         "truth": c["truth"][model][arm]} for arm in arms}
            rec[(alloc, model)] = arr
    for k in range(n_reps):
        rep = start + k
        rng_seed = rc.hash_u64(f"r12-coverage-target|{rep}")
        rng = np.random.default_rng(rng_seed & ((1 << 63) - 1))
        # Generate one independent draw per alloc/model; seeds shared across alloc/model
        # using separate derived seeds so draws are independent across model (iid vs AR).
        for ai_alloc, alloc in enumerate(("N3", "N9")):
            c = ctx[alloc]
            cache = c["cache"]
            outer = cache["outer_state"]
            n_o = c["n_train"]
            U = outer["U"]
            Q = cache["Q_eval"]
            s = outer["singular_values"]; s2 = s * s; pos = s > 0
            blocks = c["blocks"]
            for model in models:
                phi = TARGET_PHIS[model]
                rng_t = np.random.default_rng(rc.hash_u64(
                    f"r12-coverage-target|{model}|{rep}") & ((1 << 63) - 1))
                if phi <= 0.0:
                    Y = rng_t.standard_normal((n_o, q))
                else:
                    stress = np.zeros((n_o, q))
                    st = 0
                    for B in blocks:
                        raw = rng_t.standard_normal((B + 20, q))
                        bcoef = math.sqrt(max(1.0 - phi * phi, 0.0))
                        from scipy.signal import lfilter
                        x = lfilter([bcoef], [1.0, -float(phi)], raw, axis=0)[20:]
                        stress[st:st + B] = x
                        st += B
                    Y = stress
                y_mean = Y.mean(axis=0)
                proj = U.T @ (Y - y_mean[None, :])
                for arm in FIXED_ARMS:
                    alpha = c["arm_alpha"][arm]
                    fac = np.zeros_like(s)
                    fac[pos] = s[pos] / (s2[pos] + alpha * n_o)
                    P = (Q @ (fac[:, None] * proj) + y_mean[None, :]).reshape(
                        rc.SYNTH_EVAL_PARTICIPANTS, rc.SYNTH_FRAMES, q)
                    e_i = np.mean(P * P, axis=(1, 2))  # V=1 fixed; energy nmse
                    m = float(np.mean(e_i)); sd = float(np.std(e_i, ddof=1)); se = sd / math.sqrt(len(e_i))
                    lo = m - T975_12 * se; hi = m + T975_12 * se
                    arr = rec[(alloc, model)][arm]
                    truth = arr["truth"]
                    arr["mean"][k] = m; arr["lo"][k] = lo; arr["hi"][k] = hi
                    arr["cover"][k] = bool(lo <= truth <= hi)
    out = {"n_reps": int(n_reps)}
    for (alloc, model), arr in rec.items():
        out[f"{alloc}|{model}"] = {
            arm: {
                "truth_mean_per_participant_arbitrary_units": float(arr[arm]["truth"]),
                "cover": [int(x) for x in arr[arm]["cover"]],
                "mean": [float(x) for x in arr[arm]["mean"]],
            } for arm in arms
        }
    return out


def main() -> int:
    workers = 8
    tasks = []
    chunk = 25
    for st in range(0, COVERAGE_REPS, chunk):
        tasks.append((st, min(COVERAGE_REPS, st + chunk)))
    _build_context()  # fork-share context
    t0 = time.time()
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=workers) as pool:
        results = list(pool.imap_unordered(_coverage_task, tasks))
    agg: dict[str, dict[str, dict[str, Any]]] = {}
    total_n = sum(int(res["n_reps"]) for res in results)
    for res in results:
        n = int(res["n_reps"])
        for key, d in res.items():
            if key == "n_reps":
                continue
            for arm, vals in d.items():
                slot = agg.setdefault(key, {}).setdefault(arm, {
                    "truth": vals["truth_mean_per_participant_arbitrary_units"],
                    "cover": [], "mean": []})
                slot["cover"].extend(vals["cover"])
                slot["mean"].extend(vals["mean"])
    out = {
        "schema": "icme-r12c-coverage-fixture-v1",
        "stage": "ICME-R12C",
        "created_utc": rc.now_utc(),
        "n_draws": int(total_n),
        "feature_seed": FEATURE_SEED,
        "feature_scenario": syn.NULL_SCENARIOS[5]["name"],
        "target_models": TARGET_PHIS,
        "fixed_arms": list(FIXED_ARMS),
        "tcrit_df12": T975_12,
        "cells": {},
    }
    for key, d in agg.items():
        out["cells"][key] = {}
        for arm, vals in d.items():
            cov = np.asarray(vals["cover"], dtype=bool)
            mean = np.asarray(vals["mean"], dtype=np.float64)
            p_hat = float(np.mean(cov))
            out["cells"][key][arm] = {
                "truth_mean_per_participant_arbitrary_units": float(vals["truth"]),
                "n_draws": int(len(cov)),
                "coverage_fraction": p_hat,
                "coverage_mc_se": float(math.sqrt(max(p_hat * (1.0 - p_hat), 0.0) / len(cov))),
                "mean_empirical": float(np.mean(mean)),
                "mc_se_mean_empirical": float(np.std(mean, ddof=1) / math.sqrt(len(mean))),
                "bias_empirical_minus_truth": float(np.mean(mean) - vals["truth"]),
            }
    out["summary_coverage_min"] = float(min(
        v["coverage_fraction"] for d in out["cells"].values() for v in d.values()))
    out["summary_coverage_max"] = float(max(
        v["coverage_fraction"] for d in out["cells"].values() for v in d.values()))
    out["summary_coverage_mean"] = float(np.mean([
        v["coverage_fraction"] for d in out["cells"].values() for v in d.values()]))
    out["wall_s"] = float(time.time() - t0)
    rc.write_json(HERE / "R12C_COVERAGE_FIXTURE.json", out)
    rc.append_resource_event("coverage_fixture", {"wall_s": out["wall_s"], "n_draws": int(total_n)})
    print(json.dumps({k: out[k] for k in ("n_draws", "summary_coverage_min", "summary_coverage_max",
                                           "summary_coverage_mean", "wall_s")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
