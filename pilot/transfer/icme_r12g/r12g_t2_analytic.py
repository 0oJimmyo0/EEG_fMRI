#!/usr/bin/env python3
"""ICME-R12G Task 2-A: fresh matched-estimand fixed-arm calibration simulation.

600 independent design/target draws per target DGP (5 DGPs), arms fixed_df_0.01 and
fixed_norm_100, pair pl_p800 - iso_p800, shared manifest per design, fixed V=1.
Computes exact oracle Gaussian covariance moments and train-estimated AR(1), tapered
empirical and i.i.d. covariance plug-in diagnostics, plus strict train-only CV energy
diagnostics and observed metrics.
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

N_REPS = rc.T2_D_REPS
CHUNK = 10
OUT_DIR = rc.PRIV / "t2_analytic"
CHUNK_DIR = OUT_DIR / "chunks"
SCENARIOS = list(rc.T2_SCENARIOS)
FIXED_ARMS = list(rc.T2_FIXED_ARMS)
METHODS = ("oracle_cov", "iid_proxy", "ar1_cov_train", "emp_taper_cov_train")
STRICT_METHODS = ("oracle_cv", "iid_cv", "ar1_cv", "emp_cv")
COMPS = (("energy_nmse", 1), ("alignment_nmse", 2), ("nmse", 0))
MOM_FIELDS = ("energy_mean", "energy_var", "alignment_mean", "alignment_var", "total_mean", "total_var")
FEAT_BY_NAME = {s["name"]: s for s in rc.T2_FEATURE_SPECS}


def _union_operator_set(caches, layout, arm):
    idxs = {"N3": layout["idx_N3"], "N9": layout["idx_N9"]}
    ops = {}
    m = 1560
    for name in (rc.T2_PAIR[0], rc.T2_PAIR[1]):
        for alloc, idx in idxs.items():
            ca = caches[(name, alloc)]
            Lloc = eng.operator_L_local(ca, float(ca["arm_alpha"][arm]))
            L = eng.embed_rect(Lloc, idx, 600)
            Q = eng.embed_square((Lloc.T @ Lloc) / float(m), idx, 600)
            ops[(name, alloc)] = (L, Q)
    rn, fn = rc.T2_PAIR
    C = ops[(rn, "N3")][1] - ops[(rn, "N9")][1] - ops[(fn, "N3")][1] + ops[(fn, "N9")][1]
    L = ops[(rn, "N3")][0] - ops[(rn, "N9")][0] - ops[(fn, "N3")][0] + ops[(fn, "N9")][0]
    return C, L


def _cv_contrast(caches, layout, arm):
    idxs = {"N3": layout["idx_N3"], "N9": layout["idx_N9"]}
    qops = {}
    for name in (rc.T2_PAIR[0], rc.T2_PAIR[1]):
        for alloc, Lseg in (("N3", 120), ("N9", 40)):
            ca = caches[(name, alloc)]
            alpha = float(ca["arm_alpha"][arm])
            Qloc = eng.cv_operator_local(ca, alpha, Lseg)
            qops[(name, alloc)] = eng.embed_square(Qloc, idxs[alloc], 600)
    rn, fn = rc.T2_PAIR
    return qops[(rn, "N3")] - qops[(rn, "N9")] - qops[(fn, "N3")] + qops[(fn, "N9")]


def _interactions_from_metrics(metrics):
    # metrics shape (arms,13,6) for one scenario; return arms, n_comp arrays for G=m(N3)-m(N9)
    out = np.zeros((metrics.shape[0], len(COMPS)), dtype=np.float64)
    for ci, (_, col) in enumerate(COMPS):
        out[:, ci] = metrics[:, :, col].mean(axis=1)
    return out


def _run_chunk(args):
    cid, start, end = args
    path = CHUNK_DIR / f"chunk_{cid:03d}.npz"
    if path.exists():
        return {"chunk": cid, "skipped": True}
    nrep = end - start
    nA = len(FIXED_ARMS); nC = len(COMPS); nS = len(SCENARIOS); nM = len(METHODS); nSM = len(STRICT_METHODS)
    obs_fixed = np.zeros((nrep, nS, nA, nC), dtype=np.float64)
    obs_fixed_altV = np.zeros_like(obs_fixed)
    strict_obs = np.zeros((nrep, nS, nA), dtype=np.float64)
    moments = np.zeros((nrep, nS, nA, nM, len(MOM_FIELDS)), dtype=np.float64)
    strict_mom = np.zeros((nrep, nS, nA, nSM, 2), dtype=np.float64)  # mean, var
    max_closure = 0.0
    t0 = time.process_time()
    Vones = np.ones(eng.Q_ROIS_DEFAULT, dtype=np.float64)
    for k, rep in enumerate(range(start, end)):
        manifest = eng.make_manifest_r12f(rc.hash_u64(f"r12g-manifest|{rep}"))
        layout = eng.build_union_layout_r12f(manifest["n3_pids"], manifest["n9_offsets"])
        feats = {}
        caches = {}
        for spec in rc.T2_FEATURE_SPECS:
            name = spec["name"]
            X = dgp.generate_features_general(spec, rc.hash_u64(f"r12g-feat|{name}|{rep}"), 22)
            feats[name] = X
            Xp = X[:9]; Xe = X[9:].reshape(-1, X.shape[2])
            for alloc in ("N3", "N9"):
                Xseg, _, folds = eng.segments_from_manifest_r12f(Xp, np.zeros((9, 120, 64)), manifest, alloc)
                caches[(name, alloc)] = eng.build_feature_cache(Xseg, folds, Xe, fixed_arms=FIXED_ARMS)
        # target-independent union operators for fixed arms
        op_sets = {arm: _union_operator_set(caches, layout, arm) for arm in FIXED_ARMS}
        cv_contrasts = {arm: _cv_contrast(caches, layout, arm) for arm in FIXED_ARMS}
        for si, dgp_name in enumerate(SCENARIOS):
            Ytr, Yev = dgp.sample_targets_t2(dgp_name, rep, rc.hash_u64(f"r12g-target|{dgp_name}|{rep}"))
            Yev_flat = Yev.reshape(-1, 64)
            V_est = Ytr.reshape(-1, 64).var(axis=0, ddof=0)
            metrics_by_scen = {}
            metrics_alt_by_scen = {}
            for name in (rc.T2_PAIR[0], rc.T2_PAIR[1]):
                Xp = feats[name][:9]
                for alloc in ("N3", "N9"):
                    _, Yseg, _ = eng.segments_from_manifest_r12f(Xp, Ytr, manifest, alloc)
                    m_arr, m_alt, cl, _ = eng.fast_eval_target(
                        caches[(name, alloc)], Yseg, Yev_flat, Vones, arms=FIXED_ARMS,
                        n_eval=13, T=120, q=64, V_alt=V_est)
                    max_closure = max(max_closure, cl)
                    metrics_by_scen.setdefault(name, {})[alloc] = m_arr
                    metrics_alt_by_scen.setdefault(name, {})[alloc] = m_alt
            rn, fn = rc.T2_PAIR
            for ai, arm in enumerate(FIXED_ARMS):
                # metric arrays indexed arms only once (fast_eval called with arms fixed list)
                g_r = _interactions_from_metrics(metrics_by_scen[rn]["N3"])[ai] - _interactions_from_metrics(metrics_by_scen[rn]["N9"])[ai]
                g_f = _interactions_from_metrics(metrics_by_scen[fn]["N3"])[ai] - _interactions_from_metrics(metrics_by_scen[fn]["N9"])[ai]
                obs_fixed[k, si, ai] = g_r - g_f
                g_ra = _interactions_from_metrics(metrics_alt_by_scen[rn]["N3"])[ai] - _interactions_from_metrics(metrics_alt_by_scen[rn]["N9"])[ai]
                g_fa = _interactions_from_metrics(metrics_alt_by_scen[fn]["N3"])[ai] - _interactions_from_metrics(metrics_alt_by_scen[fn]["N9"])[ai]
                obs_fixed_altV[k, si, ai] = g_ra - g_fa
            # target covariance truth and estimators
            tb, eb, muy, mue = dgp.target_blocks_t2(dgp_name, rep, layout)
            ar = eng.estimate_ar1_pooled(Ytr)
            emp = eng.estimate_tapered_empirical(Ytr, K=rc.T2_TAPER_K)
            R_ar = eng.ar1_cov_time(ar["rho"])
            R_emp = emp["R"]
            R_iid = np.eye(120)
            s2_ar = np.asarray(ar["roi_variances"], dtype=np.float64)
            s2_emp = np.asarray(emp["roi_variances"], dtype=np.float64)
            def common_blocks(R):
                train = eng.build_union_blocks_r12f(layout, {p: R for p in range(9)})
                evb = eng.build_eval_blocks_r12f([R for _ in range(13)], T=120)
                return train, evb
            tb_ar, eb_ar = common_blocks(R_ar)
            tb_emp, eb_emp = common_blocks(R_emp)
            tb_iid, eb_iid = common_blocks(R_iid)
            meth_data = {
                "oracle_cov": (tb, eb, 1.0, 1.0, muy, mue),
                "iid_proxy": (tb_iid, eb_iid, 1.0, 1.0, None, None),
                "ar1_cov_train": (tb_ar, eb_ar, float(np.mean(s2_ar)), float(np.mean(s2_ar ** 2)), None, None),
                "emp_taper_cov_train": (tb_emp, eb_emp, float(np.mean(s2_emp)), float(np.mean(s2_emp ** 2)), None, None),
            }
            # union target for strict CV observed energy
            Yuni = np.zeros((600, 64), dtype=np.float64)
            for pid, b in layout["blocks"].items():
                st, en, times = int(b["start"]), int(b["end"]), np.asarray(b["times"])
                Yuni[st:en] = Ytr[pid, times, :]
            for ai, arm in enumerate(FIXED_ARMS):
                C, L = op_sets[arm]
                for mi, meth in enumerate(METHODS):
                    train_b, eval_b, f1, f2, my, me = meth_data[meth]
                    mm = eng.general_moments(C, L, train_b, eval_b, m=1560, q=64,
                                             factor_mean=f1, factor_sq=f2, mu_y=my, mu_e=me)
                    moments[k, si, ai, mi] = [mm[fn_] for fn_ in MOM_FIELDS]
                C_cv = cv_contrasts[arm]
                CY = C_cv @ Yuni
                strict_obs[k, si, ai] = float(np.sum(Yuni * CY) / 64.0)
                strict_specs = {
                    "oracle_cv": (tb, 1.0, 1.0),
                    "iid_cv": (tb_iid, 1.0, 1.0),
                    "ar1_cv": (tb_ar, float(np.mean(s2_ar)), float(np.mean(s2_ar ** 2))),
                    "emp_cv": (tb_emp, float(np.mean(s2_emp)), float(np.mean(s2_emp ** 2))),
                }
                for smi, smeth in enumerate(STRICT_METHODS):
                    train_b, f1, f2 = strict_specs[smeth]
                    em = eng.energy_moments_blocks(C_cv, train_b, q=64, factor_mean=f1, factor_sq=f2)
                    strict_mom[k, si, ai, smi] = [em["mean"], em["var"]]
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    tmp = CHUNK_DIR / f"chunk_{cid:03d}.tmp.npz"
    np.savez_compressed(tmp, obs_fixed=obs_fixed, obs_fixed_altV=obs_fixed_altV,
                        strict_obs=strict_obs, moments=moments, strict_mom=strict_mom,
                        start=start, end=end, chunk=cid, max_closure=max_closure)
    os.replace(tmp, path)
    return {"chunk": cid, "skipped": False, "start": start, "end": end,
            "cpu_s": float(time.process_time() - t0), "max_closure": float(max_closure)}


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=CHUNK)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=N_REPS)
    args = ap.parse_args()
    if args.workers > 8:
        raise SystemExit("workers cap is 8")
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    tasks = []
    cid = 0
    for st in range(0, N_REPS, args.chunk):
        en = min(N_REPS, st + args.chunk)
        if en > args.start and st < args.end:
            tasks.append((cid, st, en))
        cid += 1
    t0 = time.time()
    ctx = mp.get_context("fork")
    res = []
    with ctx.Pool(processes=int(args.workers)) as pool:
        for r in pool.imap_unordered(_run_chunk, tasks):
            res.append(r)
            if not r.get("skipped"):
                print(f"[t2a chunk {r['chunk']:03d}] {r['start']}-{r['end']-1} cpu={r['cpu_s']:.1f}s "
                      f"closure={r['max_closure']:.1e}", flush=True)
    all_paths = [CHUNK_DIR / f"chunk_{i:03d}.npz" for i in range(cid)]
    if all(p.is_file() for p in all_paths):
        def cat(name):
            parts = []
            for p in all_paths:
                with np.load(p, allow_pickle=True) as z:
                    parts.append(np.asarray(z[name], dtype=np.float64))
            return np.concatenate(parts, axis=0)
        obs_fixed = cat("obs_fixed"); obs_alt = cat("obs_fixed_altV")
        strict_obs = cat("strict_obs"); moments = cat("moments"); strict_mom = cat("strict_mom")
        out = OUT_DIR / "t2_analytic_private.npz"
        np.savez_compressed(out, obs_fixed=obs_fixed, obs_fixed_altV=obs_alt,
                            strict_obs=strict_obs, moments=moments, strict_mom=strict_mom,
                            scenarios=np.asarray(SCENARIOS), arms=np.asarray(FIXED_ARMS),
                            methods=np.asarray(METHODS), strict_methods=np.asarray(STRICT_METHODS),
                            components=np.asarray([c for c, _ in COMPS]),
                            mom_fields=np.asarray(MOM_FIELDS), n_reps=N_REPS,
                            max_closure=float(max(r.get("max_closure", 0.0) for r in res if not r.get("skipped"))) if res else 0.0)
        rec = {"schema": "icme-r12g-t2-analytic-receipt-v1", "stage": "ICME-R12G",
               "created_utc": rc.now_utc(), "n_reps": N_REPS, "chunks": cid,
               "scenarios": SCENARIOS, "arms": FIXED_ARMS, "methods": list(METHODS),
               "strict_methods": list(STRICT_METHODS),
               "cpu_worker_s_this_invocation": float(sum(r.get("cpu_s", 0.0) for r in res)),
               "wall_s_this_invocation": float(time.time() - t0),
               "max_closure": float(max(r.get("max_closure", 0.0) for r in res)) if res else 0.0,
               "n_chunks_skipped": int(sum(1 for r in res if r.get("skipped")))}
        rc.write_json(OUT_DIR / "t2_analytic_receipt.json", rec, private=True)
        rc.append_resource_event("t2_analytic", rec)
        print("assembled", out)
    else:
        print("t2_analytic incomplete; rerun to resume", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
