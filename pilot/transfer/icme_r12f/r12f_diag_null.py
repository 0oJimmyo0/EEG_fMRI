#!/usr/bin/env python3
"""R12F-C primary null observed/analytic diagnostic experiment (checkpointed chunks)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import math
import multiprocessing as mp
import pathlib
import sys
import time

import numpy as np
from scipy.signal import lfilter

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "icme_r12"))
import r12f_common as rc  # noqa: E402
import r12f_analytical as an  # noqa: E402
import r12f_diag_engine as de  # noqa: E402
import r12_common as r12c  # noqa: E402
import r12_synthetic as syn  # noqa: E402

N_REPS = rc.DIAG_REPS
CHUNK = 10
CHUNK_DIR = rc.PRIV / "diag_null" / "chunks"
SCEN_NAMES = list(rc.PRIMARY_SCENARIOS)
SCEN_IDX = {s: i for i, s in enumerate(SCEN_NAMES)}
PAIRS = list(rc.PRIMARY_PAIRS)
ARM_NAMES = list(rc.DIAG_ARMS)
ARM_IDX = {a: i for i, a in enumerate(ARM_NAMES)}
FIXED_NAMES = list(rc.FIXED_ARMS)
FIXED_IDX = {a: i for i, a in enumerate(FIXED_NAMES)}
METHODS = ("oracle_cov", "iid_proxy", "ar1_cov_train", "emp_taper_cov_train")
STRICT_METHODS = ("oracle_cv", "iid_cv", "ar1_cv", "emp_cv")
MOM_FIELDS = ("energy_mean", "energy_var", "alignment_mean", "alignment_var",
              "total_mean", "total_var")
STRICT_FIELDS = ("observed_cv_energy", "pred_mean", "pred_var")


def gen_targets_seeded(group: str, seed_u64: int) -> tuple[np.ndarray, np.ndarray]:
    P, T, q = rc.TRAIN_POOL + rc.EVAL_PARTICIPANTS, rc.FRAMES, rc.Q_ROIS
    rng = np.random.default_rng(int(seed_u64) & ((1 << 63) - 1))
    if group == "iid":
        Y = rng.standard_normal((P, T, q))
    else:
        burn = 20
        raw = rng.standard_normal((P, T + burn, q))
        b = math.sqrt(1.0 - 0.7 ** 2)
        Y = lfilter([b], [1.0, -0.7], raw, axis=1)[:, burn:, :]
    return np.asarray(Y[:rc.TRAIN_POOL], dtype=np.float64), np.asarray(Y[rc.TRAIN_POOL:], dtype=np.float64)


def build_union_target(Y_pool: np.ndarray, layout: dict) -> np.ndarray:
    out = np.zeros((int(layout["N"]), Y_pool.shape[2]), dtype=np.float64)
    for pid, b in layout["blocks"].items():
        st, en, times = int(b["start"]), int(b["end"]), np.asarray(b["times"])
        out[st:en] = Y_pool[pid, times, :]
    return out


def build_models_for_pair(caches, alphas, scenario_r, scenario_ref, arm, layout, m_eval,
                          scen_idx_map=None):
    """Return C_energy (600x600), L_align (m x 600)."""
    if scen_idx_map is None:
        scen_idx_map = SCEN_IDX
    idx_map = {"N3": layout["idx_N3"], "N9": layout["idx_N9"]}
    ops = {}
    for name, scen in (("r", scenario_r), ("ref", scenario_ref)):
        for ai_alloc, alloc in enumerate(("N3", "N9")):
            key = (scen, alloc)
            alpha = float(alphas[scen_idx_map[scen], ai_alloc, ARM_IDX[arm]])
            cache = caches[key]
            Lloc = de.operator_L_local(cache, alpha)
            Qloc = (Lloc.T @ Lloc) / float(m_eval)
            Lfull = an.embed_rect(Lloc, idx_map[alloc], 600)
            Qfull = an.embed_square(Qloc, idx_map[alloc], 600)
            ops[(name, alloc)] = (Lfull, Qfull)
    C = ops[("r", "N3")][1] - ops[("r", "N9")][1] - ops[("ref", "N3")][1] + ops[("ref", "N9")][1]
    L = ops[("r", "N3")][0] - ops[("r", "N9")][0] - ops[("ref", "N3")][0] + ops[("ref", "N9")][0]
    return C, L


def _run_chunk(args):
    cid, start, end = args
    path = CHUNK_DIR / f"chunk_{cid:03d}.npz"
    if path.exists():
        return {"chunk": cid, "skipped": True, "start": start, "end": end}
    nrep = end - start
    n_sc = len(SCEN_NAMES); n_arms = len(ARM_NAMES); n_pairs = len(PAIRS)
    n_fixed = len(FIXED_NAMES); n_meth = len(METHODS); n_smeth = len(STRICT_METHODS)
    obs = np.zeros((nrep, n_sc, 2, n_arms, rc.EVAL_PARTICIPANTS, 6), dtype=np.float64)
    obs_alt = np.zeros_like(obs)
    obs_alphas = np.zeros((nrep, n_sc, 2, n_arms), dtype=np.float64)
    diag = np.zeros((nrep, n_pairs, n_arms, n_meth, len(MOM_FIELDS)), dtype=np.float64)
    strict = np.zeros((nrep, n_pairs, n_fixed, n_smeth, len(STRICT_FIELDS)), dtype=np.float64)
    max_closure = 0.0
    t0 = time.process_time()
    Vones = np.ones(rc.Q_ROIS, dtype=np.float64)
    m_eval = rc.FRAMES * rc.EVAL_PARTICIPANTS
    for k, rep in enumerate(range(start, end)):
        # targets and covariance estimates per target group
        tg = {}
        cov_est = {}
        Y_union = {}
        V_est = {}
        for group in ("iid", "ar"):
            Ytr, Yev = gen_targets_seeded(group, rc.hash_u64(f"r12f-target|{group}|{rep}"))
            V = Ytr.reshape(-1, rc.Q_ROIS).var(axis=0, ddof=0)
            tg[group] = (Ytr, Yev, V.reshape(-1))
            V_est[group] = V
            ar = an.estimate_ar1_pooled(Ytr)
            emp = an.estimate_tapered_empirical(Ytr, K=rc.TAPER_K)
            cov_est[group] = {
                "ar_rho": ar["rho"], "ar_sigma2": ar["roi_variances"],
                "emp_R": emp["R"], "emp_sigma2": emp["roi_variances"],
            }
        manifest = an.make_manifest_from_seed(rc.hash_u64(f"r12f-manifest|{rep}"))
        layout = an.build_union_layout(manifest["n3_pids"], manifest["n9_offsets"])
        for group in ("iid", "ar"):
            Y_union[group] = build_union_target(tg[group][0], layout)
        # features/caches + observed metrics
        caches = {}
        feats = {}
        for spec in rc.R12_SCENARIOS:
            if spec["name"] not in SCEN_IDX:
                continue
            name = spec["name"]; si = SCEN_IDX[name]
            X = syn.generate_features(spec, rc.hash_u64(f"r12f-feat|{name}|{rep}"))
            feats[name] = X
            X_pool = X[:rc.TRAIN_POOL]
            X_eval_flat = X[rc.TRAIN_POOL:].reshape(-1, X.shape[2])
            Ytr, Yev, _ = tg[spec["group"]]
            Yev_flat = Yev.reshape(-1, rc.Q_ROIS)
            for ai_alloc, alloc in enumerate(("N3", "N9")):
                Xseg, Yseg, folds = an.segments_from_manifest(X_pool, Ytr, manifest, alloc)
                cache = syn.build_feature_cache(Xseg, folds, X_eval_flat)
                caches[(name, alloc)] = cache
                m_arr, m_alt, cl, alphas = de.fast_eval_target(
                    cache, Yseg, Yev_flat, Vones, arms=ARM_NAMES, V_alt=V_est[spec["group"]])
                obs[k, si, ai_alloc] = m_arr
                obs_alt[k, si, ai_alloc] = m_alt
                max_closure = max(max_closure, cl)
                for ai_arm, arm in enumerate(ARM_NAMES):
                    obs_alphas[k, si, ai_alloc, ai_arm] = alphas[arm]
        # precompute strict CV union operators for fixed arms
        cv_Q = {}
        for name in SCEN_NAMES:
            si = SCEN_IDX[name]
            for ai_alloc, alloc in enumerate(("N3", "N9")):
                cache = caches[(name, alloc)]
                slot_len = 120 if alloc == "N3" else 40
                idx = layout["idx_N3"] if alloc == "N3" else layout["idx_N9"]
                for arm in FIXED_NAMES:
                    ai_arm = ARM_IDX[arm]
                    alpha = float(obs_alphas[k, si, ai_alloc, ai_arm])
                    Qloc = de.cv_operator_local(cache, alpha, slot_len)
                    cv_Q[(name, alloc, arm)] = an.embed_square(Qloc, idx, 600)
        # metadata for R shapes per group
        ar1_time = {}
        for group in ("iid", "ar"):
            phi = 0.0 if group == "iid" else 0.7
            Rtrue = np.eye(rc.FRAMES) if phi == 0.0 else an.ar1_cov_time(phi)
            ar1_time[group] = {
                "true_R": Rtrue,
                "iid_R": np.eye(rc.FRAMES),
                "ar_R": an.ar1_cov_time(cov_est[group]["ar_rho"]),
                "emp_R": cov_est[group]["emp_R"],
                "ar_factor_mean": float(np.mean(cov_est[group]["ar_sigma2"])),
                "ar_factor_sq": float(np.mean(cov_est[group]["ar_sigma2"] ** 2)),
                "emp_factor_mean": float(np.mean(cov_est[group]["emp_sigma2"])),
                "emp_factor_sq": float(np.mean(cov_est[group]["emp_sigma2"] ** 2)),
            }
        # analytic diagnostics for all pairs/arms/methods
        for pi, (rname, refname) in enumerate(PAIRS):
            group = rc.SCEN_BY_NAME[rname]["group"]
            meta = ar1_time[group]
            for arm in ARM_NAMES:
                C, L = build_models_for_pair(caches, obs_alphas[k], rname, refname, arm, layout, m_eval)
                meth_specs = {
                    "oracle_cov": (meta["true_R"], meta["true_R"], 1.0, 1.0),
                    "iid_proxy": (meta["iid_R"], meta["iid_R"], 1.0, 1.0),
                    "ar1_cov_train": (meta["ar_R"], meta["ar_R"], meta["ar_factor_mean"], meta["ar_factor_sq"]),
                    "emp_taper_cov_train": (meta["emp_R"], meta["emp_R"], meta["emp_factor_mean"], meta["emp_factor_sq"]),
                }
                for mi, meth in enumerate(METHODS):
                    Ry, Re, f1, f2 = meth_specs[meth]
                    moms = de.null_moments_common(C, L, layout, Ry, Re, f1, f2, include_alignment=True)
                    for fi, fn in enumerate(MOM_FIELDS):
                        diag[k, pi, ARM_IDX[arm], mi, fi] = moms[fn]
            # strict train-only CV energy diagnostics for fixed arms
            Yuni = Y_union[group]
            for arm in FIXED_NAMES:
                C_cv = (cv_Q[(rname, "N3", arm)] - cv_Q[(rname, "N9", arm)]
                        - cv_Q[(refname, "N3", arm)] + cv_Q[(refname, "N9", arm)])
                CY = C_cv @ Yuni
                observed = float(np.sum(Yuni * CY) / float(rc.Q_ROIS))
                meth_specs = {
                    "oracle_cv": (meta["true_R"], 1.0, 1.0),
                    "iid_cv": (meta["iid_R"], 1.0, 1.0),
                    "ar1_cv": (meta["ar_R"], meta["ar_factor_mean"], meta["ar_factor_sq"]),
                    "emp_cv": (meta["emp_R"], meta["emp_factor_mean"], meta["emp_factor_sq"]),
                }
                for mi, meth in enumerate(STRICT_METHODS):
                    Rtime, f1, f2 = meth_specs[meth]
                    moms = de.null_moments_common(C_cv, None, layout, Rtime, None, f1, f2,
                                                  include_alignment=False)
                    strict[k, pi, FIXED_IDX[arm], mi, :] = [observed, moms["energy_mean"], moms["energy_var"]]
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    tmp = CHUNK_DIR / f"chunk_{cid:03d}.tmp.npz"
    np.savez_compressed(tmp, obs=obs, obs_alt=obs_alt, obs_alphas=obs_alphas,
                        diag=diag, strict=strict, start=start, end=end, chunk=cid,
                        scenarios=np.asarray(SCEN_NAMES), pairs=np.asarray([f"{a}|{b}" for a, b in PAIRS]),
                        arms=np.asarray(ARM_NAMES), fixed_arms=np.asarray(FIXED_NAMES),
                        methods=np.asarray(METHODS), strict_methods=np.asarray(STRICT_METHODS),
                        mom_fields=np.asarray(MOM_FIELDS), strict_fields=np.asarray(STRICT_FIELDS),
                        max_closure=max_closure)
    os.replace(tmp, path)
    return {"chunk": cid, "skipped": False, "start": start, "end": end,
            "cpu_s": float(time.process_time() - t0), "max_closure": float(max_closure)}


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=CHUNK)
    args = ap.parse_args()
    if args.workers > 8:
        raise SystemExit("workers cap is 8")
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    tasks = []
    cid = 0
    for st in range(0, N_REPS, args.chunk):
        en = min(N_REPS, st + args.chunk)
        tasks.append((cid, st, en)); cid += 1
    t0 = time.time()
    ctx = mp.get_context("fork")
    res = []
    with ctx.Pool(processes=int(args.workers)) as pool:
        for r in pool.imap_unordered(_run_chunk, tasks):
            res.append(r)
            if not r.get("skipped"):
                print(f"[chunk {r['chunk']:03d}] {r['start']}-{r['end']-1} cpu={r.get('cpu_s',0):.1f}s "
                      f"closure={r.get('max_closure',0):.1e}", flush=True)
    paths = [CHUNK_DIR / f"chunk_{i:03d}.npz" for i in range(cid)]
    if not all(p.is_file() for p in paths):
        print("incomplete chunks; rerun to resume", flush=True)
        return 2
    # assemble
    def cat(name):
        parts = []
        for p in paths:
            with np.load(p, allow_pickle=True) as z:
                parts.append(np.asarray(z[name], dtype=np.float64))
        return np.concatenate(parts, axis=0)
    obs = cat("obs"); obs_alt = cat("obs_alt"); obs_alphas = cat("obs_alphas")
    diag = cat("diag"); strict = cat("strict")
    out = rc.PRIV / "diag_null" / "diag_null_private.npz"
    np.savez_compressed(out, obs=obs, obs_alt=obs_alt, obs_alphas=obs_alphas,
                        diag=diag, strict=strict,
                        scenarios=np.asarray(SCEN_NAMES), pairs=np.asarray([f"{a}|{b}" for a, b in PAIRS]),
                        arms=np.asarray(ARM_NAMES), fixed_arms=np.asarray(FIXED_NAMES),
                        methods=np.asarray(METHODS), strict_methods=np.asarray(STRICT_METHODS),
                        mom_fields=np.asarray(MOM_FIELDS), strict_fields=np.asarray(STRICT_FIELDS),
                        max_closure=float(max(r.get("max_closure", 0.0) for r in res)))
    receipt = {
        "schema": "icme-r12f-diag-null-receipt-v1", "stage": "ICME-R12F-C",
        "created_utc": rc.now_utc(), "n_reps": N_REPS, "chunks": cid,
        "scenarios": SCEN_NAMES, "pairs": [list(p) for p in PAIRS],
        "arms": ARM_NAMES, "fixed_arms": FIXED_NAMES, "methods": list(METHODS),
        "strict_methods": list(STRICT_METHODS),
        "cpu_worker_s_this_invocation": float(sum(r.get("cpu_s", 0.0) for r in res)),
        "wall_s_this_invocation": float(time.time() - t0),
        "max_closure": float(max(r.get("max_closure", 0.0) for r in res)),
        "n_chunks_skipped": int(sum(1 for r in res if r.get("skipped"))),
    }
    rc.write_json(out.parent / "diag_null_receipt.json", receipt, private=True)
    rc.append_resource_event("diag_null", receipt)
    print(f"assembled {out}; max_closure={receipt['max_closure']:.2e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
