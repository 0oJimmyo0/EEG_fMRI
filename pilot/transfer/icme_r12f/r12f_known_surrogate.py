#!/usr/bin/env python3
"""R12F-C known-signal full-pipeline surrogate null (nested designs)."""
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

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "icme_r12"))
import r12f_common as rc  # noqa: E402
import r12f_analytical as an  # noqa: E402
import r12f_diag_engine as de  # noqa: E402
import r12_synthetic as syn  # noqa: E402
from r12f_diag_null import gen_targets_seeded, ARM_NAMES, ARM_IDX
from r12f_known import KNOWN_GROUPS, KNOWN_SNRS, COMP, MI, make_known_target

D_DESIGNS = rc.KNOWN_SURROGATE_DESIGNS
S_DRAWS = rc.KNOWN_SURROGATE_DRAWS
H_DRAWS = rc.KNOWN_SURROGATE_TEST_DRAWS
OUT_DIR = rc.PRIV / "known_surrogate" / "designs"


def _segments_for_group(scen_name, alloc, manifest, Ytr):
    grp = rc.SCEN_BY_NAME[scen_name]["group"]
    n3 = sorted(manifest["n3_pids"])
    if alloc == "N3":
        return {slot: Ytr[pid, 0:120, :] for slot, pid in enumerate(n3)}
    offs = manifest["n9_offsets"]
    return {slot: Ytr[pid, int(offs[pid]):int(offs[pid]) + 40, :] for slot, pid in enumerate(range(9))}


def _eval_group(caches, manifest, scen_names, rname, refname, Ytr, Yev):
    Vones = np.ones(rc.Q_ROIS, dtype=np.float64)
    met = {}
    for name in scen_names:
        arr = np.zeros((2, len(ARM_NAMES), rc.EVAL_PARTICIPANTS, 6), dtype=np.float64)
        for ai_alloc, alloc in enumerate(("N3", "N9")):
            Yseg = _segments_for_group(name, alloc, manifest, Ytr)
            m_arr, _, _, _ = de.fast_eval_target(caches[(name, alloc)], Yseg,
                                                 Yev.reshape(-1, rc.Q_ROIS), Vones, arms=ARM_NAMES)
            arr[ai_alloc] = m_arr
        met[name] = arr
    gr = met[rname][0].mean(axis=1) - met[rname][1].mean(axis=1)
    gf = met[refname][0].mean(axis=1) - met[refname][1].mean(axis=1)
    out = np.zeros((len(ARM_NAMES), len(COMP)), dtype=np.float64)
    for ci, k in enumerate(COMP):
        out[:, ci] = gr[:, MI[k]] - gf[:, MI[k]]
    return out


def _known_design_task(args):
    group_name, design_idx = args
    path = OUT_DIR / f"{group_name}_design_{design_idx:03d}.npz"
    if path.exists():
        return {"group": group_name, "design": design_idx, "skipped": True}
    t0 = time.process_time()
    spec = KNOWN_GROUPS[group_name]
    scen_names = list(spec["scenarios"])
    rname = spec["aligned"]
    refname = [s for s in scen_names if s != rname][0]
    manifest = an.make_manifest_from_seed(rc.hash_u64(f"r12f-known-manifest|{design_idx}"))
    layout = an.build_union_layout(manifest["n3_pids"], manifest["n9_offsets"])
    feats = {}
    caches = {}
    for name in scen_names:
        sp = rc.SCEN_BY_NAME[name]
        X = syn.generate_features(sp, rc.hash_u64(f"r12f-known-feat|{name}|{design_idx}"))
        feats[name] = X
        X_pool = X[:rc.TRAIN_POOL]
        Xe = X[rc.TRAIN_POOL:].reshape(-1, X.shape[2])
        for alloc in ("N3", "N9"):
            Xseg, _, folds = an.segments_from_manifest(
                X_pool, np.zeros((rc.TRAIN_POOL, rc.FRAMES, rc.Q_ROIS)), manifest, alloc)
            caches[(name, alloc)] = syn.build_feature_cache(Xseg, folds, Xe)
    X_aligned = feats[rname]
    p = X_aligned.shape[2]
    rng_sig = np.random.default_rng(rc.hash_u64(f"r12f-known-surr-signal|{group_name}|{design_idx}") & ((1 << 63) - 1))
    cols = rng_sig.choice(p, size=4, replace=False)
    B = rng_sig.normal(size=(4, rc.Q_ROIS))
    surr_I = np.zeros((len(KNOWN_SNRS), S_DRAWS, len(ARM_NAMES), len(COMP)), dtype=np.float64)
    test_I = np.zeros((len(KNOWN_SNRS), H_DRAWS, len(ARM_NAMES), len(COMP)), dtype=np.float64)
    for si, snr in enumerate(KNOWN_SNRS):
        # reference known-signal target for train-only covariance estimate
        Ytr_ref, Yev_ref, _, _ = make_known_target(
            group_name, design_idx, float(snr),
            f"r12f-known-surr-refnoise|{group_name}|{design_idx}|{snr}",
            X_aligned, cols, B)
        est = an.estimate_tapered_empirical(Ytr_ref, K=rc.TAPER_K)
        R = np.asarray(est["R"], dtype=np.float64); sigma2 = np.asarray(est["roi_variances"], dtype=np.float64)
        try:
            L = np.linalg.cholesky(R + 1e-10 * np.eye(rc.FRAMES))
        except np.linalg.LinAlgError:
            ev, Q = np.linalg.eigh(R); R = Q @ np.diag(np.maximum(ev, 0.0)) @ Q.T
            d = np.sqrt(np.maximum(np.diag(R), 1e-12)); R = R / np.outer(d, d)
            L = np.linalg.cholesky(R + 1e-10 * np.eye(rc.FRAMES))
        sqrt_var = np.sqrt(np.maximum(sigma2, 1e-12))
        rng = np.random.default_rng(rc.hash_u64(f"r12f-known-surr-source|{group_name}|{design_idx}|{snr}") & ((1 << 63) - 1))
        for s in range(S_DRAWS):
            Z = rng.standard_normal((rc.TRAIN_POOL + rc.EVAL_PARTICIPANTS, rc.Q_ROIS, rc.FRAMES))
            Ytime = Z @ L.T
            Y = Ytime.transpose(0, 2, 1) * sqrt_var[None, None, :]
            Ytr = Y[:rc.TRAIN_POOL]; Yev = Y[rc.TRAIN_POOL:]
            surr_I[si, s] = _eval_group(caches, manifest, scen_names, rname, refname, Ytr, Yev)
        for h in range(H_DRAWS):
            Ytr_t, Yev_t, _, _ = make_known_target(
                group_name, design_idx, float(snr),
                f"r12f-known-surr-test|{group_name}|{design_idx}|{snr}|{h}",
                X_aligned, cols, B)
            test_I[si, h] = _eval_group(caches, manifest, scen_names, rname, refname, Ytr_t, Yev_t)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUT_DIR / f"{group_name}_design_{design_idx:03d}.tmp.npz"
    np.savez_compressed(tmp, surr_I=surr_I, test_I=test_I,
                        group=group_name, design=design_idx,
                        snrs=np.asarray(KNOWN_SNRS), arms=np.asarray(ARM_NAMES),
                        comps=np.asarray(COMP))
    os.replace(tmp, path)
    return {"group": group_name, "design": design_idx, "skipped": False,
            "cpu_s": float(time.process_time() - t0)}


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--group", type=str, default="all")
    args = ap.parse_args()
    if args.workers > 8:
        raise SystemExit("workers cap is 8")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    groups = list(KNOWN_GROUPS) if args.group == "all" else [args.group]
    tasks = [(g, d) for g in groups for d in range(D_DESIGNS)]
    t0 = time.time()
    ctx = mp.get_context("fork")
    res = []
    with ctx.Pool(processes=int(args.workers)) as pool:
        for r in pool.imap_unordered(_known_design_task, tasks):
            res.append(r)
            if not r.get("skipped"):
                print(f"[known-surr {r['group']} d={r['design']:03d}] cpu={r.get('cpu_s',0):.1f}s", flush=True)
    # assemble if all group designs exist
    complete = True
    for g in KNOWN_GROUPS:
        paths = [OUT_DIR / f"{g}_design_{d:03d}.npz" for d in range(D_DESIGNS)]
        if not all(p.is_file() for p in paths):
            complete = False
    if complete:
        out_dict = {}
        for g in KNOWN_GROUPS:
            paths = [OUT_DIR / f"{g}_design_{d:03d}.npz" for d in range(D_DESIGNS)]
            surr = np.stack([np.load(p, allow_pickle=True)["surr_I"] for p in paths], axis=0)
            test = np.stack([np.load(p, allow_pickle=True)["test_I"] for p in paths], axis=0)
            out_dict[f"surr_{g}"] = surr
            out_dict[f"test_{g}"] = test
        out = rc.PRIV / "known_surrogate" / "known_surrogate_private.npz"
        np.savez_compressed(out, **out_dict,
                            groups=np.asarray(list(KNOWN_GROUPS)),
                            snrs=np.asarray(KNOWN_SNRS), arms=np.asarray(ARM_NAMES),
                            comps=np.asarray(COMP),
                            designs=D_DESIGNS, s_draws=S_DRAWS, h_draws=H_DRAWS)
        rec = {"schema": "icme-r12f-known-surrogate-receipt-v1", "stage": "ICME-R12F-C",
               "created_utc": rc.now_utc(), "designs": D_DESIGNS,
               "s_draws": S_DRAWS, "h_draws": H_DRAWS, "groups": list(KNOWN_GROUPS),
               "snrs": list(KNOWN_SNRS),
               "cpu_worker_s_this_invocation": float(sum(r.get("cpu_s", 0.0) for r in res)),
               "wall_s_this_invocation": float(time.time() - t0),
               "n_designs_skipped": int(sum(1 for r in res if r.get("skipped")))}
        rc.write_json(out.parent / "known_surrogate_receipt.json", rec, private=True)
        rc.append_resource_event("known_surrogate", rec)
        print("assembled known surrogate", out)
    else:
        print("known-surrogate incomplete; rerun resume", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
