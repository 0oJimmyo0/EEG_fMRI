#!/usr/bin/env python3
"""ICME-R12G Task 3: synthetic-only small/cohort design transferability simulation.

Verifies full-pipeline parametric covariance and phase-randomized surrogates (and all
three arms including adaptive Ridge inner CV) on:
- B270: N3/N6/N9, 10 training-core with 9-participant universes, 12 eval participants
- B360 small: N3/N6, 6 training participants, 5 eval participants
- B180 sensitivity under both designs.
Only synthetic features/targets; no dataset/R11G access.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import multiprocessing as mp
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12g_common as rc  # noqa: E402
import r12g_engine as eng  # noqa: E402
import r12g_dgp as dgp  # noqa: E402

D_SIM = rc.T3_D_SIM
H_DRAWS = rc.T3_H_TEST
S_DRAWS = rc.T3_S_SURR
ARMS = list(rc.T2_ARMS)
FIXED_ARMS = list(rc.T2_FIXED_ARMS)
COMPS = (("energy_nmse", 1), ("alignment_nmse", 2), ("nmse", 0))
OUT_DIR = rc.PRIV / "task3_sim"
DESIGN_DIR = OUT_DIR / "designs"
CFG_BY_NAME = {c["name"]: c for c in rc.T3_CONFIGS}


def _contrasts(config):
    out = [("primary", tuple(config["primary_contrast"]))]
    if config.get("cross_contrast"):
        out.append(("cross", tuple(config["cross_contrast"])))
    return out


def _build_design(config, design_idx):
    pool = int(config["universe_pool"]); un = int(config["universe_n"])
    evn = int(config["eval_n"])
    u = design_idx % pool if un != pool else 0
    u_core = dgp.t3_universe_core_indices(config, u)
    manifest = dgp.make_t3_manifest(config, design_idx, u)
    feats = {}; caches = {}
    labels = list(config["allocs"].keys())
    for spec in rc.T3_FEATURE_SPECS:
        name = spec["name"]
        Xall = dgp.generate_features_general(spec, rc.hash_u64(f"r12g-t3-feat|{config['name']}|{name}|{design_idx}"),
                                             pool + evn, T=120)
        Xuniv = Xall[u_core]
        Xeval = Xall[pool:]
        feats[name] = Xuniv
        feats[name + "_eval"] = Xeval
        for label in labels:
            Xseg, _, folds, pids = dgp.t3_segments(Xuniv, np.zeros((un, 120, 64)), manifest, label)
            caches[(name, label)] = eng.build_feature_cache(
                Xseg, folds, Xeval.reshape(-1, Xeval.shape[2]), fixed_arms=FIXED_ARMS)
    return manifest, feats, caches, u, u_core


def _eval_interactions(config, manifest, feats, caches, Ytr_univ, Yev, V_fixed, V_alt,
                       arms=ARMS):
    evn = int(config["eval_n"])
    labels = list(config["allocs"].keys())
    met_f = {}; met_r = {}
    for spec in rc.T3_FEATURE_SPECS:
        name = spec["name"]
        # build Xseg dummy only for Y segmentation; t3_segments takes Y_core
        for label in labels:
            _, Yseg, _, _ = dgp.t3_segments(feats[name], Ytr_univ, manifest, label)
            m, ma, _, _ = eng.fast_eval_target(
                caches[(name, label)], Yseg, Yev.reshape(-1, 64), V_fixed,
                arms=arms, n_eval=evn, T=120, q=64, V_alt=V_alt)
            met_f[(name, label)] = m
            met_r[(name, label)] = ma
    contrasts = _contrasts(config)
    out_f = np.zeros((len(contrasts), len(arms), 3), dtype=np.float64)
    out_r = np.zeros_like(out_f)
    rn, fn = rc.T3_PAIR
    for ci, (_, (a, b)) in enumerate(contrasts):
        for ai in range(len(arms)):
            gf_r = met_f[(rn, a)][ai].mean(axis=0) - met_f[(rn, b)][ai].mean(axis=0)
            gf_f = met_f[(fn, a)][ai].mean(axis=0) - met_f[(fn, b)][ai].mean(axis=0)
            gr_r = met_r[(rn, a)][ai].mean(axis=0) - met_r[(rn, b)][ai].mean(axis=0)
            gr_f = met_r[(fn, a)][ai].mean(axis=0) - met_r[(fn, b)][ai].mean(axis=0)
            for k, (_, col) in enumerate(COMPS):
                out_f[ci, ai, k] = gf_r[col] - gf_f[col]
                out_r[ci, ai, k] = gr_r[col] - gr_f[col]
    return out_f, out_r


def _run_design(args):
    config_name, design_idx = args
    config = CFG_BY_NAME[config_name]
    path = DESIGN_DIR / f"{config_name}_design_{design_idx:03d}.npz"
    if path.exists():
        return {"config": config_name, "design": design_idx, "skipped": True}
    t0 = time.process_time()
    manifest, feats, caches, u, u_core = _build_design(config, design_idx)
    un = int(config["universe_n"]); evn = int(config["eval_n"])
    contrasts = _contrasts(config)
    nC = len(contrasts); nA = len(ARMS)
    Vfixed = np.ones(64, dtype=np.float64)
    surr_param_f = np.zeros((nC, S_DRAWS, nA, 3), dtype=np.float64)
    surr_param_r = np.zeros_like(surr_param_f)
    surr_phase_f = np.zeros_like(surr_param_f)
    surr_phase_r = np.zeros_like(surr_param_f)
    test_f = np.zeros((nC, H_DRAWS, nA, 3), dtype=np.float64)
    test_r = np.zeros_like(test_f)
    # independent reference target draw
    Ytr_ref, Yev_ref = dgp.sample_targets_general("ar1", rc.hash_u64(f"r12g-t3-ref|{config_name}|{design_idx}"),
                                                  un, evn, T=120, q=64, phi=0.7)
    for h in range(H_DRAWS):
        Ytr_t, Yev_t = dgp.sample_targets_general("ar1", rc.hash_u64(f"r12g-t3-test|{config_name}|{design_idx}|{h}"),
                                                  un, evn, T=120, q=64, phi=0.7)
        Vt = Ytr_t.reshape(-1, 64).var(axis=0, ddof=0)
        tf, tr = _eval_interactions(config, manifest, feats, caches, Ytr_t, Yev_t, Vfixed, Vt)
        test_f[:, h] = tf; test_r[:, h] = tr
    # parametric covariance surrogate estimated train-only from reference target
    est = eng.estimate_tapered_empirical(Ytr_ref, K=rc.T2_TAPER_K)
    rng_p = np.random.default_rng(rc.hash_u64(f"r12g-t3-param|{config_name}|{design_idx}") & ((1 << 63) - 1))
    R = np.asarray(est["R"], dtype=np.float64); s2 = np.asarray(est["roi_variances"], dtype=np.float64)
    import r12g_surrogate_core as core
    Lc = core.cholesky_psd(R)
    sqrt_var = np.sqrt(np.maximum(s2, 1e-12))
    for s in range(S_DRAWS):
        P = un + evn
        Z = rng_p.standard_normal((P * 64, 120))
        Ytime = (Z @ Lc.T).reshape(P, 64, 120)
        Yp = Ytime.transpose(0, 2, 1) * sqrt_var[None, None, :]
        Ytr_s = Yp[:un]; Yev_s = Yp[un:]
        Vp = Ytr_s.reshape(-1, 64).var(axis=0, ddof=0)
        pf, pr = _eval_interactions(config, manifest, feats, caches, Ytr_s, Yev_s, Vfixed, Vp)
        surr_param_f[:, s] = pf; surr_param_r[:, s] = pr
    # phase-randomized full-pipeline surrogate of reference full target pool
    Yref_pool = np.concatenate([Ytr_ref, Yev_ref], axis=0)
    for s in range(S_DRAWS):
        rng_ph = np.random.default_rng(rc.hash_u64(f"r12g-t3-phase|{config_name}|{design_idx}|{s}") & ((1 << 63) - 1))
        Yph = eng.phase_surrogate_multivariate(Yref_pool, rng_ph, center=False)
        Ytr_s = Yph[:un]; Yev_s = Yph[un:]
        Vp = Ytr_s.reshape(-1, 64).var(axis=0, ddof=0)
        pf, pr = _eval_interactions(config, manifest, feats, caches, Ytr_s, Yev_s, Vfixed, Vp)
        surr_phase_f[:, s] = pf; surr_phase_r[:, s] = pr
    DESIGN_DIR.mkdir(parents=True, exist_ok=True)
    tmp = DESIGN_DIR / f"{config_name}_design_{design_idx:03d}.tmp.npz"
    np.savez_compressed(tmp, surr_param_fixed=surr_param_f, surr_param_rand=surr_param_r,
                        surr_phase_fixed=surr_phase_f, surr_phase_rand=surr_phase_r,
                        test_fixed=test_f, test_rand=test_r,
                        contrast_names=np.asarray([c[0] for c in contrasts]),
                        arms=np.asarray(ARMS), config=config_name, design=design_idx,
                        universe=u)
    os.replace(tmp, path)
    return {"config": config_name, "design": design_idx, "skipped": False,
            "cpu_s": float(time.process_time() - t0)}


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--config", type=str, default="all")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=D_SIM)
    args = ap.parse_args()
    if args.workers > 8:
        raise SystemExit("workers cap is 8")
    DESIGN_DIR.mkdir(parents=True, exist_ok=True)
    configs = list(CFG_BY_NAME) if args.config == "all" else [args.config]
    tasks = []
    for cn in configs:
        for d in range(max(0, args.start), min(D_SIM, args.end)):
            tasks.append((cn, d))
    t0 = time.time()
    ctx = mp.get_context("fork")
    res = []
    with ctx.Pool(processes=int(args.workers)) as pool:
        for r in pool.imap_unordered(_run_design, tasks):
            res.append(r)
            if not r.get("skipped"):
                print(f"[t3 {r['config']} d={r['design']:03d}] cpu={r['cpu_s']:.1f}s", flush=True)
    # assemble per config if complete
    for cn in configs:
        paths = [DESIGN_DIR / f"{cn}_design_{i:03d}.npz" for i in range(D_SIM)]
        if all(p.is_file() for p in paths):
            def stack(name):
                return np.stack([np.load(p, allow_pickle=True)[name] for p in paths], axis=0)
            out = OUT_DIR / f"t3_{cn}_private.npz"
            np.savez_compressed(out,
                                surr_param_fixed=stack("surr_param_fixed"),
                                surr_param_rand=stack("surr_param_rand"),
                                surr_phase_fixed=stack("surr_phase_fixed"),
                                surr_phase_rand=stack("surr_phase_rand"),
                                test_fixed=stack("test_fixed"), test_rand=stack("test_rand"),
                                contrast_names=np.asarray([c[0] for c in _contrasts(CFG_BY_NAME[cn])]),
                                arms=np.asarray(ARMS), designs=D_SIM, h_draws=H_DRAWS, s_draws=S_DRAWS)
            rec = {"schema": "icme-r12g-t3-sim-receipt-v1", "stage": "ICME-R12G", "config": cn,
                   "created_utc": rc.now_utc(), "designs": D_SIM, "h_draws": H_DRAWS,
                   "s_draws": S_DRAWS,
                   "cpu_worker_s_this_invocation": float(sum(r.get("cpu_s", 0.0) for r in res if r.get("config") == cn)),
                   "n_designs_skipped": int(sum(1 for r in res if r.get("skipped") and r.get("config") == cn))}
            rc.write_json(OUT_DIR / f"t3_{cn}_receipt.json", rec, private=True)
            rc.append_resource_event(f"t3_sim_{cn}", rec)
            print("assembled", out, flush=True)
        else:
            print(f"t3 {cn} incomplete; rerun to resume", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
