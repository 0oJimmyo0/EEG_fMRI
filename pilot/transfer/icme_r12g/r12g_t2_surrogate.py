#!/usr/bin/env python3
"""ICME-R12G Task 2-B: nested full-pipeline surrogate null validation.

Fresh independent designs D=120; per design, 5 target DGP scenarios; H=5 true target
draws per design/DGP; S=99 surrogate draws for both parametric tapered-covariance
Gaussian surrogate and full Fourier phase-randomized surrogate; all readouts including
adaptive Ridge inner CV are refit inside every surrogate draw. Both fixed V=1 and random
training-derived common-reference V (recomputed per draw) are evaluated.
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
import r12g_surrogate_core as core  # noqa: E402

D_DESIGNS = rc.T2_D_NEST
H_DRAWS = rc.T2_H_TEST
S_DRAWS = rc.T2_S_SURR
SCENARIOS = list(rc.T2_SCENARIOS)
ARMS = list(rc.T2_ARMS)
OUT_DIR = rc.PRIV / "t2_surrogate"
DESIGN_DIR = OUT_DIR / "designs"


def _run_design(design_idx: int):
    path = DESIGN_DIR / f"design_{design_idx:03d}.npz"
    if path.exists():
        return {"design": design_idx, "skipped": True}
    t0 = time.process_time()
    manifest = eng.make_manifest_r12f(rc.hash_u64(f"r12g-nest-manifest|{design_idx}"))
    layout = eng.build_union_layout_r12f(manifest["n3_pids"], manifest["n9_offsets"])
    feats, caches = core.build_caches_task2(rc.T2_FEATURE_SPECS, manifest, design_idx, "r12g-nest",
                                            fixed_arms=rc.T2_FIXED_ARMS)
    Vfixed = np.ones(64, dtype=np.float64)
    ns = len(SCENARIOS)
    surr_param_f = np.zeros((ns, S_DRAWS, len(ARMS), 3), dtype=np.float64)
    surr_param_r = np.zeros_like(surr_param_f)
    surr_phase_f = np.zeros_like(surr_param_f)
    surr_phase_r = np.zeros_like(surr_param_f)
    test_f = np.zeros((ns, H_DRAWS, len(ARMS), 3), dtype=np.float64)
    test_r = np.zeros_like(test_f)
    max_closure = 0.0
    for si, dgp_name in enumerate(SCENARIOS):
        # fresh reference draw for surrogate estimation/phase randomization
        Ytr_ref, Yev_ref = dgp.sample_targets_t2(dgp_name, design_idx,
                                                 rc.hash_u64(f"r12g-nest-ref|{dgp_name}|{design_idx}"))
        # independent test target draws conditional on design
        for h in range(H_DRAWS):
            Ytr_t, Yev_t = dgp.sample_targets_t2(dgp_name, design_idx,
                                                 rc.hash_u64(f"r12g-nest-test|{dgp_name}|{design_idx}|{h}"))
            Vt = core.random_ref_variance(Ytr_t)
            tf, tr = core.pair_interactions_r12f(caches, manifest, Ytr_t, Yev_t, ARMS, Vfixed, Vt)
            test_f[si, h] = tf; test_r[si, h] = tr
        # parametric covariance surrogate
        est = eng.estimate_tapered_empirical(Ytr_ref, K=rc.T2_TAPER_K)
        rng_p = np.random.default_rng(rc.hash_u64(f"r12g-nest-param|{dgp_name}|{design_idx}") & ((1 << 63) - 1))
        for s in range(S_DRAWS):
            Yp = core.sample_parametric_pool(est, rng_p, P_total=22, T=120, q=64)
            Ytr_s = Yp[:9]; Yev_s = Yp[9:]
            Vp = core.random_ref_variance(Ytr_s)
            pf, pr = core.pair_interactions_r12f(caches, manifest, Ytr_s, Yev_s, ARMS, Vfixed, Vp)
            surr_param_f[si, s] = pf; surr_param_r[si, s] = pr
        # Fourier phase-randomized full-pipeline surrogate of the reference target pool
        Yref_pool = np.concatenate([Ytr_ref, Yev_ref], axis=0)
        for s in range(S_DRAWS):
            rng_ph = np.random.default_rng(rc.hash_u64(f"r12g-nest-phase|{dgp_name}|{design_idx}|{s}") & ((1 << 63) - 1))
            Yph = eng.phase_surrogate_multivariate(Yref_pool, rng_ph, center=False)
            Ytr_s = Yph[:9]; Yev_s = Yph[9:]
            Vp = core.random_ref_variance(Ytr_s)
            pf, pr = core.pair_interactions_r12f(caches, manifest, Ytr_s, Yev_s, ARMS, Vfixed, Vp)
            surr_phase_f[si, s] = pf; surr_phase_r[si, s] = pr
    DESIGN_DIR.mkdir(parents=True, exist_ok=True)
    tmp = DESIGN_DIR / f"design_{design_idx:03d}.tmp.npz"
    np.savez_compressed(tmp, surr_param_fixed=surr_param_f, surr_param_rand=surr_param_r,
                        surr_phase_fixed=surr_phase_f, surr_phase_rand=surr_phase_r,
                        test_fixed=test_f, test_rand=test_r,
                        scenarios=np.asarray(SCENARIOS), arms=np.asarray(ARMS),
                        design=design_idx, max_closure=max_closure)
    os.replace(tmp, path)
    return {"design": design_idx, "skipped": False, "cpu_s": float(time.process_time() - t0)}


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=D_DESIGNS)
    args = ap.parse_args()
    if args.workers > 8:
        raise SystemExit("workers cap is 8")
    DESIGN_DIR.mkdir(parents=True, exist_ok=True)
    tasks = list(range(args.start, min(args.end, D_DESIGNS)))
    t0 = time.time()
    ctx = mp.get_context("fork")
    res = []
    with ctx.Pool(processes=int(args.workers)) as pool:
        for r in pool.imap_unordered(_run_design, tasks):
            res.append(r)
            if not r.get("skipped"):
                print(f"[t2b design {r['design']:03d}] cpu={r['cpu_s']:.1f}s", flush=True)
    paths = [DESIGN_DIR / f"design_{i:03d}.npz" for i in range(D_DESIGNS)]
    complete = all(p.is_file() for p in paths)
    if complete:
        def stack(name):
            return np.stack([np.load(p, allow_pickle=True)[name] for p in paths], axis=0)
        spf = stack("surr_param_fixed"); spr = stack("surr_param_rand")
        shf = stack("surr_phase_fixed"); shr = stack("surr_phase_rand")
        tf = stack("test_fixed"); tr = stack("test_rand")
        out = OUT_DIR / "t2_surrogate_private.npz"
        np.savez_compressed(out, surr_param_fixed=spf, surr_param_rand=spr,
                            surr_phase_fixed=shf, surr_phase_rand=shr,
                            test_fixed=tf, test_rand=tr,
                            scenarios=np.asarray(SCENARIOS), arms=np.asarray(ARMS),
                            designs=D_DESIGNS, h_draws=H_DRAWS, s_draws=S_DRAWS)
        rec = {"schema": "icme-r12g-t2-surrogate-receipt-v1", "stage": "ICME-R12G",
               "created_utc": rc.now_utc(), "designs": D_DESIGNS, "h_draws": H_DRAWS,
               "s_draws": S_DRAWS, "scenarios": SCENARIOS, "arms": ARMS,
               "cpu_worker_s_this_invocation": float(sum(r.get("cpu_s", 0.0) for r in res)),
               "wall_s_this_invocation": float(time.time() - t0),
               "n_designs_skipped": int(sum(1 for r in res if r.get("skipped")))}
        rc.write_json(OUT_DIR / "t2_surrogate_receipt.json", rec, private=True)
        rc.append_resource_event("t2_surrogate", rec)
        print("assembled t2 surrogate", spf.shape, flush=True)
    else:
        print("t2_surrogate incomplete; rerun to resume", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
