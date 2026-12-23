#!/usr/bin/env python3
"""ICME-R11 Task 3 temporal-shift and synthetic-target controls.

Modes:
  eval_shift       evaluation-only cyclic curves K={0,10,...,60}, Arms A and fixed df .01
  train_eval_new   training+eval cyclic shifts with refit at new K={15,45}, Arm A
  pshift           independent participant-specific cyclic offsets, 5 draws, Arm A
  synth_null       10 Fourier phase-randomized synthetic null target draws, Arms A/C.01
  known_signal     3 C1-planted + 3 F1-planted known-signal controls, Arms A/C.01
Stores compact per-participant metric/diagnostic arrays privately; no predictions
are tuned. No R10 artifacts are modified.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pathlib
import resource
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np

import r11_common as rc
import r11_engine as eng

_META = None
_TARGETS = None
_PLAN = None
_EVAL_PIDS = None
_REAL_V = None
_REAL_ZERO = None
_FEAT = {}
_SYNTH = {}
_DIAG_NAMES = ["selected_alpha_normalized", "alpha_actual", "target_df", "achieved_df",
               "achieved_df_fraction", "n_fit_rows", "design_rank", "n_features",
               "min_singular_positive", "max_singular", "cond_ratio"]
_KNOWN_SETS = [(fam, int(seed)) for fam, seeds in rc.KNOWN_SIGNAL_SEEDS.items() for seed in seeds]


def _init_worker():
    global _META, _TARGETS, _PLAN, _EVAL_PIDS, _REAL_V, _REAL_ZERO
    _META = eng.load_meta(); _TARGETS = eng.load_targets(_META)
    _PLAN = eng.build_plan(_META); _EVAL_PIDS = list(_META["eval_pids"])
    _REAL_V = {}; _REAL_ZERO = {}
    for u, ud in enumerate(_META["b360"]["universes"]):
        up = sorted(ud["point_to_participant"].values())
        v = eng.common_ref(_TARGETS, up)
        _REAL_V[u] = v
        _REAL_ZERO[u] = eng.zero_nmse_for_targets(eng.eval_targets(_TARGETS, _EVAL_PIDS), v)


def _features(rep):
    if rep not in _FEAT:
        _FEAT[rep] = eng.load_features(_META, rep)
    return _FEAT[rep]


def _synth_targets(kind: str, key: int):
    ck = (kind, int(key))
    if ck not in _SYNTH:
        if kind == "null":
            _SYNTH[ck] = eng.gen_null_targets(_META, _TARGETS, int(key))
        elif kind == "known":
            family, seed = _KNOWN_SETS[int(key)]
            fgen = "C1" if family == "C1_planted" else "F1"
            _SYNTH[ck] = eng.gen_known_targets(_META, _TARGETS, _features(fgen), family, seed)
        else:
            raise RuntimeError("unknown synth kind")
    return _SYNTH[ck]


def _diag_vector(dd):
    return np.asarray([float(dd[k]) if dd.get(k) is not None else np.nan for k in _DIAG_NAMES], dtype=np.float64)


def _metric_with_train(P, Yev, V, zero, Xtrain, Ytrain, state, params):
    evm, closure = eng.eval_metrics(P, Yev, V, zero)
    tr = eng.train_nmse(Xtrain, Ytrain, state, params, V)
    evm[:, eng.MI["train_common_reference_nmse"]] = tr
    evm[:, eng.MI["eval_minus_train_gap"]] = evm[:, eng.MI["common_reference_nmse"]] - tr
    return evm, closure


def _finish(mode, rep, u, metrics, diag, meta_extra, wall, cpu):
    root = rc.PRIV / "controls" / mode
    mp_ = root / "metrics" / rep / f"u{u}.npz"
    mt_ = root / "meta" / rep / f"u{u}.json"
    if mp_.exists() or mt_.exists():
        raise RuntimeError(f"refusing overwrite control output {mode}/{rep}/u{u}")
    mp_.parent.mkdir(parents=True, exist_ok=True); mt_.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(mp_, metrics=metrics.astype(np.float64), diag=diag.astype(np.float64),
                        diag_names=np.asarray(_DIAG_NAMES))
    meta = {"schema": "r11-control-shard-v1", "mode": mode, "representation": rep, "universe": u,
            "metric_names": list(eng.METRIC_NAMES), "diag_names": _DIAG_NAMES,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **meta_extra}
    rc.write_json(mt_, meta)
    return {"mode": mode, "rep": rep, "universe": u, "wall_seconds": wall, "cpu_seconds": cpu,
            "max_closure": meta_extra["max_closure"]}


def run_eval_shift(task):
    t0 = time.monotonic(); cpu0 = time.process_time()
    rep, u = task["rep"], int(task["universe"])
    feats = _features(rep); targets = _TARGETS; plan = _PLAN; eval_pids = _EVAL_PIDS
    Yev = eng.eval_targets(targets, eval_pids); V = _REAL_V[u]; zero = _REAL_ZERO[u]
    offsets = list(rc.EVAL_SHIFT_OFFSETS)
    eval_shift = {K: {pid: np.roll(feats[pid], K, axis=0) for pid in eval_pids} for K in offsets}
    metrics = np.zeros((len(offsets), 2, 36, 13, len(eng.METRIC_NAMES)), dtype=np.float64)
    diag = np.zeros((2, 36, len(_DIAG_NAMES)), dtype=np.float64)
    records = []; ri = 0; max_closure = 0.0
    for alloc in plan["by_universe"][u]:
        records.append({"draw": int(alloc["draw"]), "n_participants": int(alloc["n_participants"]),
                        "budget": 360, "allocation_id": alloc["allocation_id"]})
        aa = eng.fit_adaptive_A(alloc, feats, targets)
        state = aa["state"]; Xtr = aa["Xtrain"]; Ytr = aa["Ytrain"]
        params_c, diag_c = eng.fixed_params_for_state(state, 0.01)
        for ai, (params, dd) in enumerate([(aa["params"], aa["diag"]), (params_c, diag_c)]):
            diag[ai, ri] = _diag_vector(dd)
            for ki, K in enumerate(offsets):
                P = eng.predict_eval(state, params, eval_shift[K], eval_pids)
                evm, cl = _metric_with_train(P, Yev, V, zero, Xtr, Ytr, state, params)
                metrics[ki, ai, ri] = evm; max_closure = max(max_closure, cl)
        ri += 1
    return _finish("eval_shift", rep, u, metrics, diag,
                   {"offsets": offsets, "arms": ["A", "C_rho0.01"], "records": records,
                    "max_closure": max_closure}, time.monotonic() - t0, time.process_time() - cpu0)


def run_train_eval_new(task):
    t0 = time.monotonic(); cpu0 = time.process_time()
    rep, u = task["rep"], int(task["universe"])
    feats = _features(rep); targets = _TARGETS; plan = _PLAN; eval_pids = _EVAL_PIDS
    offsets = [15, 45]
    shifted = {K: {p: np.roll(feats[p], K, axis=0) for p in feats} for K in offsets}
    Yev = eng.eval_targets(targets, eval_pids); V = _REAL_V[u]; zero = _REAL_ZERO[u]
    metrics = np.zeros((len(offsets), 36, 13, len(eng.METRIC_NAMES)), dtype=np.float64)
    diag = np.zeros((len(offsets), 36, len(_DIAG_NAMES)), dtype=np.float64)
    records = []; max_closure = 0.0
    for ki, K in enumerate(offsets):
        ri = 0
        for alloc in plan["by_universe"][u]:
            if ki == 0:
                records.append({"draw": int(alloc["draw"]), "n_participants": int(alloc["n_participants"]),
                                "budget": 360, "allocation_id": alloc["allocation_id"]})
            aa = eng.fit_adaptive_A(alloc, shifted[K], targets)
            P = eng.predict_eval(aa["state"], aa["params"], shifted[K], eval_pids)
            evm, cl = _metric_with_train(P, Yev, V, zero, aa["Xtrain"], aa["Ytrain"], aa["state"], aa["params"])
            metrics[ki, ri] = evm; diag[ki, ri] = _diag_vector(aa["diag"])
            max_closure = max(max_closure, cl); ri += 1
    return _finish("train_eval_new", rep, u, metrics, diag,
                   {"offsets_new": offsets, "arms": ["A"], "records": records,
                    "max_closure": max_closure}, time.monotonic() - t0, time.process_time() - cpu0)


def run_pshift(task):
    t0 = time.monotonic(); cpu0 = time.process_time()
    rep, u = task["rep"], int(task["universe"])
    feats = _features(rep); targets = _TARGETS; plan = _PLAN; eval_pids = _EVAL_PIDS
    Yev = eng.eval_targets(targets, eval_pids); V = _REAL_V[u]; zero = _REAL_ZERO[u]
    draws = list(range(rc.PSHIFT_DRAWS))
    metrics = np.zeros((len(draws), 36, 13, len(eng.METRIC_NAMES)), dtype=np.float64)
    diag = np.zeros((len(draws), 36, len(_DIAG_NAMES)), dtype=np.float64)
    records = []; max_closure = 0.0
    for di, draw in enumerate(draws):
        shifted = {}
        for p in feats:
            off = rc.hash_u64(f"r11-pshift|{rc.PSHIFT_SEED}|{draw}|{p}") % 120
            shifted[p] = np.roll(feats[p], off, axis=0)
        ri = 0
        for alloc in plan["by_universe"][u]:
            if di == 0:
                records.append({"draw": int(alloc["draw"]), "n_participants": int(alloc["n_participants"]),
                                "budget": 360, "allocation_id": alloc["allocation_id"]})
            aa = eng.fit_adaptive_A(alloc, shifted, targets)
            P = eng.predict_eval(aa["state"], aa["params"], shifted, eval_pids)
            evm, cl = _metric_with_train(P, Yev, V, zero, aa["Xtrain"], aa["Ytrain"], aa["state"], aa["params"])
            metrics[di, ri] = evm; diag[di, ri] = _diag_vector(aa["diag"])
            max_closure = max(max_closure, cl); ri += 1
    return _finish("pshift", rep, u, metrics, diag,
                   {"draws": draws, "seed": rc.PSHIFT_SEED, "arms": ["A"], "records": records,
                    "max_closure": max_closure}, time.monotonic() - t0, time.process_time() - cpu0)


def run_synth_null(task):
    t0 = time.monotonic(); cpu0 = time.process_time()
    rep, u = task["rep"], int(task["universe"])
    feats = _features(rep); plan = _PLAN; eval_pids = _EVAL_PIDS
    draws = list(range(rc.SYNTH_NULL_DRAWS))
    metrics = np.zeros((len(draws), 2, 36, 13, len(eng.METRIC_NAMES)), dtype=np.float64)
    diag = np.zeros((len(draws), 2, 36, len(_DIAG_NAMES)), dtype=np.float64)
    records = []; max_closure = 0.0
    ud = _META["b360"]["universes"][u]; up = sorted(ud["point_to_participant"].values())
    for di, draw in enumerate(draws):
        targets = _synth_targets("null", draw)
        V = eng.common_ref(targets, up)
        Yev = eng.eval_targets(targets, eval_pids)
        zero = eng.zero_nmse_for_targets(Yev, V)
        ri = 0
        for alloc in plan["by_universe"][u]:
            if di == 0:
                records.append({"draw": int(alloc["draw"]), "n_participants": int(alloc["n_participants"]),
                                "budget": 360, "allocation_id": alloc["allocation_id"]})
            aa = eng.fit_adaptive_A(alloc, feats, targets)
            state = aa["state"]; Xtr = aa["Xtrain"]; Ytr = aa["Ytrain"]
            params_c, diag_c = eng.fixed_params_for_state(state, 0.01)
            for ai, (params, dd) in enumerate([(aa["params"], aa["diag"]), (params_c, diag_c)]):
                P = eng.predict_eval(state, params, feats, eval_pids)
                evm, cl = _metric_with_train(P, Yev, V, zero, Xtr, Ytr, state, params)
                metrics[di, ai, ri] = evm; diag[di, ai, ri] = _diag_vector(dd)
                max_closure = max(max_closure, cl)
            ri += 1
    return _finish("synth_null", rep, u, metrics, diag,
                   {"draws": draws, "seed": rc.SYNTH_NULL_SEED, "arms": ["A", "C_rho0.01"],
                    "records": records, "max_closure": max_closure}, time.monotonic() - t0, time.process_time() - cpu0)


def run_known_signal(task):
    t0 = time.monotonic(); cpu0 = time.process_time()
    rep, u = task["rep"], int(task["universe"])
    feats = _features(rep); plan = _PLAN; eval_pids = _EVAL_PIDS
    metrics = np.zeros((len(_KNOWN_SETS), 2, 36, 13, len(eng.METRIC_NAMES)), dtype=np.float64)
    diag = np.zeros((len(_KNOWN_SETS), 2, 36, len(_DIAG_NAMES)), dtype=np.float64)
    records = []; max_closure = 0.0
    ud = _META["b360"]["universes"][u]; up = sorted(ud["point_to_participant"].values())
    for si, (family, seed) in enumerate(_KNOWN_SETS):
        targets = _synth_targets("known", si)
        V = eng.common_ref(targets, up)
        Yev = eng.eval_targets(targets, eval_pids)
        zero = eng.zero_nmse_for_targets(Yev, V)
        ri = 0
        for alloc in plan["by_universe"][u]:
            if si == 0:
                records.append({"draw": int(alloc["draw"]), "n_participants": int(alloc["n_participants"]),
                                "budget": 360, "allocation_id": alloc["allocation_id"]})
            aa = eng.fit_adaptive_A(alloc, feats, targets)
            state = aa["state"]; Xtr = aa["Xtrain"]; Ytr = aa["Ytrain"]
            params_c, diag_c = eng.fixed_params_for_state(state, 0.01)
            for ai, (params, dd) in enumerate([(aa["params"], aa["diag"]), (params_c, diag_c)]):
                P = eng.predict_eval(state, params, feats, eval_pids)
                evm, cl = _metric_with_train(P, Yev, V, zero, Xtr, Ytr, state, params)
                metrics[si, ai, ri] = evm; diag[si, ai, ri] = _diag_vector(dd)
                max_closure = max(max_closure, cl)
            ri += 1
    sets_meta = [{"index": i, "family": fam, "seed": seed} for i, (fam, seed) in enumerate(_KNOWN_SETS)]
    return _finish("known_signal", rep, u, metrics, diag,
                   {"sets": sets_meta, "arms": ["A", "C_rho0.01"], "records": records,
                    "max_closure": max_closure}, time.monotonic() - t0, time.process_time() - cpu0)


MODES = ["eval_shift", "train_eval_new", "pshift", "synth_null", "known_signal"]
RUNNER = {"eval_shift": run_eval_shift, "train_eval_new": run_train_eval_new,
          "pshift": run_pshift, "synth_null": run_synth_null, "known_signal": run_known_signal}


def run_mode(mode: str, workers: int):
    t0 = time.monotonic()
    tasks = [{"rep": r, "universe": u} for r in rc.REPS for u in range(10)]
    for t in tasks:
        p = rc.PRIV / "controls" / mode / "metrics" / t["rep"] / f"u{t['universe']}.npz"
        if p.exists():
            raise RuntimeError(f"existing control shard {mode}/{t['rep']}/u{t['universe']}")
    receipts = []
    if workers == 1:
        _init_worker()
        for t in tasks:
            receipts.append(RUNNER[mode](t))
    else:
        ctx = mp.get_context("fork")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init_worker) as ex:
            futs = [ex.submit(RUNNER[mode], t) for t in tasks]
            for fut in as_completed(futs):
                r = fut.result(); receipts.append(r)
                if len(receipts) % 10 == 0:
                    print(f"{mode} shards complete {len(receipts)}/{len(tasks)}", flush=True)
    receipts.sort(key=lambda x: (x["rep"], x["universe"]))
    receipt = {"schema": "r11-control-run-receipt-v1", "mode": mode,
               "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "n_shards": len(receipts), "workers": workers,
               "wall_seconds": time.monotonic() - t0,
               "worker_cpu_seconds_sum": sum(x["cpu_seconds"] for x in receipts),
               "max_closure": max(x["max_closure"] for x in receipts),
               "max_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
               "shards": receipts}
    rc.write_json(rc.PRIV / "receipts" / f"r11_controls_{mode}_private.json", receipt)
    print(json.dumps({"status": "PASS", "mode": mode, "n_shards": len(receipts),
                      "wall_seconds": receipt["wall_seconds"],
                      "worker_cpu_seconds_sum": receipt["worker_cpu_seconds_sum"],
                      "max_closure": receipt["max_closure"]}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["all"] + MODES, default="all")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if not (1 <= args.workers <= 8):
        raise RuntimeError("workers must 1..8")
    rc.verify_freeze(True)
    modes = MODES if args.mode == "all" else [args.mode]
    for m in modes:
        run_mode(m, args.workers)


if __name__ == "__main__":
    main()
