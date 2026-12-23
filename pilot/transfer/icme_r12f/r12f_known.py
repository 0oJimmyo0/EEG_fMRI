#!/usr/bin/env python3
"""R12F-C known-signal observed metrics and analytical oracle alternative/null moments."""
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
from r12f_diag_null import (gen_targets_seeded, build_models_for_pair,
                            ARM_NAMES, ARM_IDX, FIXED_NAMES)

KNOWN_GROUPS = {
    "known_iid": {"target_group": "iid", "phi_y": 0.0,
                  "scenarios": ("pl_p800_iid", "iso_p800_iid"), "aligned": "pl_p800_iid"},
    "known_ar": {"target_group": "ar", "phi_y": 0.7,
                 "scenarios": ("ar_shift_pl_p800", "ar_iso_p800"), "aligned": "ar_shift_pl_p800"},
}
KNOWN_REPS = rc.KNOWN_REPS
KNOWN_SNRS = rc.KNOWN_SNRS
COMP = ("nmse", "energy_nmse", "alignment_nmse")
MI = {k: i for i, k in enumerate(syn.METRIC_KEYS)}
FIN = np.array([MI[k] for k in COMP])


def make_known_target(group_name: str, rep: int, snr: float, seed_label: str,
                      X_aligned: np.ndarray, cols: np.ndarray, B: np.ndarray):
    spec = KNOWN_GROUPS[group_name]; grp = spec["target_group"]
    sig = np.einsum("ptk,kq->ptq", X_aligned[:, :, cols], B)
    sig = sig - sig.mean(axis=1, keepdims=True)
    var_sig = float(np.mean(sig * sig))
    if not np.isfinite(var_sig) or var_sig <= 1e-24:
        raise RuntimeError("degenerate known signal")
    noise_tr, noise_ev = gen_targets_seeded(grp, rc.hash_u64(seed_label))
    noise = np.concatenate([noise_tr, noise_ev], axis=0)
    var_noise = float(np.mean(noise * noise))
    scale = math.sqrt(float(snr) * var_noise / var_sig)
    Y = scale * sig + noise
    return (np.asarray(Y[:rc.TRAIN_POOL]), np.asarray(Y[rc.TRAIN_POOL:]),
            scale * sig, scale)


def _known_task(args):
    group_name, rep_start, rep_end, snr = args
    spec = KNOWN_GROUPS[group_name]
    nrep = rep_end - rep_start
    scen_names = list(spec["scenarios"])
    n_arms = len(ARM_NAMES)
    obs = np.zeros((nrep, len(scen_names), 2, n_arms, rc.EVAL_PARTICIPANTS, 6), dtype=np.float64)
    alphas_arr = np.zeros((nrep, len(scen_names), 2, n_arms), dtype=np.float64)
    null_oracle = np.zeros((nrep, len(FIXED_NAMES), 6), dtype=np.float64)
    alt_oracle = np.zeros((nrep, len(FIXED_NAMES), 6), dtype=np.float64)
    max_closure = 0.0
    t0 = time.process_time()
    Vones = np.ones(rc.Q_ROIS, dtype=np.float64)
    for k, rep in enumerate(range(rep_start, rep_end)):
        feats = {}
        caches = {}
        for name in scen_names:
            sp = rc.SCEN_BY_NAME[name]
            X = syn.generate_features(sp, rc.hash_u64(f"r12f-known-feat|{name}|{rep}"))
            feats[name] = X
        X_aligned = feats[spec["aligned"]]
        p = X_aligned.shape[2]
        rng_sig = np.random.default_rng(rc.hash_u64(f"r12f-known-signal|{group_name}|{rep}") & ((1 << 63) - 1))
        cols = rng_sig.choice(p, size=4, replace=False)
        B = rng_sig.normal(size=(4, rc.Q_ROIS))
        Ytr, Yev, sig, scale = make_known_target(
            group_name, rep, float(snr), f"r12f-known-noise|{group_name}|{rep}|{snr}",
            X_aligned, cols, B)
        manifest = an.make_manifest_from_seed(rc.hash_u64(f"r12f-known-manifest|{rep}"))
        layout = an.build_union_layout(manifest["n3_pids"], manifest["n9_offsets"])
        mu_y = np.zeros((600, rc.Q_ROIS), dtype=np.float64)
        for pid, b in layout["blocks"].items():
            st, en, times = int(b["start"]), int(b["end"]), np.asarray(b["times"])
            mu_y[st:en] = sig[pid, times, :]
        mu_e = sig[rc.TRAIN_POOL:].reshape(-1, rc.Q_ROIS)
        Yev_flat = Yev.reshape(-1, rc.Q_ROIS)
        for name in scen_names:
            X = feats[name]; X_pool = X[:rc.TRAIN_POOL]
            Xe = X[rc.TRAIN_POOL:].reshape(-1, X.shape[2])
            for ai_alloc, alloc in enumerate(("N3", "N9")):
                Xseg, Yseg, folds = an.segments_from_manifest(X_pool, Ytr, manifest, alloc)
                cache = syn.build_feature_cache(Xseg, folds, Xe)
                caches[(name, alloc)] = cache
                m_arr, _, cl, alphas = de.fast_eval_target(cache, Yseg, Yev_flat, Vones, arms=ARM_NAMES)
                max_closure = max(max_closure, cl)
                si = scen_names.index(name)
                obs[k, si, ai_alloc] = m_arr
                for ai_arm, arm in enumerate(ARM_NAMES):
                    alphas_arr[k, si, ai_alloc, ai_arm] = alphas[arm]
        rname = spec["aligned"]; refname = [s for s in scen_names if s != rname][0]
        Rtrue = np.eye(rc.FRAMES) if spec["phi_y"] == 0.0 else an.ar1_cov_time(spec["phi_y"])
        for arm in FIXED_NAMES:
            ai_f = FIXED_NAMES.index(arm)
            C, L = build_models_for_pair(
                caches, alphas_arr[k], rname, refname, arm, layout,
                rc.FRAMES * rc.EVAL_PARTICIPANTS,
                scen_idx_map={name: i for i, name in enumerate(scen_names)})
            nm = de.null_moments_common(C, L, layout, Rtrue, Rtrue, 1.0, 1.0, include_alignment=True)
            am = de.known_signal_moments_common(C, L, layout, Rtrue, Rtrue, mu_y, mu_e,
                                                np.ones(rc.Q_ROIS), np.ones(rc.Q_ROIS))
            for fi, fld in enumerate(("energy_mean", "energy_var", "alignment_mean",
                                      "alignment_var", "total_mean", "total_var")):
                null_oracle[k, ai_f, fi] = nm[fld]
                alt_oracle[k, ai_f, fi] = am[fld]
    out_dir = rc.PRIV / "known" / "chunks"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{group_name}_{str(snr).replace('.', 'p')}_{rep_start:03d}_{rep_end:03d}"
    path = out_dir / f"{tag}.npz"
    np.savez_compressed(path, obs=obs, alphas=alphas_arr, null_oracle=null_oracle,
                        alt_oracle=alt_oracle, start=rep_start, end=rep_end,
                        group=group_name, snr=snr, max_closure=max_closure)
    return {"group": group_name, "snr": snr, "start": rep_start, "end": rep_end,
            "cpu_s": float(time.process_time() - t0), "max_closure": float(max_closure),
            "path": str(path)}


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=10)
    args = ap.parse_args()
    if args.workers > 8:
        raise SystemExit("workers cap is 8")
    tasks = []
    for group_name in KNOWN_GROUPS:
        for snr in KNOWN_SNRS:
            for st in range(0, KNOWN_REPS, args.chunk):
                en = min(KNOWN_REPS, st + args.chunk)
                tasks.append((group_name, st, en, snr))
    t0 = time.time()
    ctx = mp.get_context("fork")
    res = []
    with ctx.Pool(processes=int(args.workers)) as pool:
        for r in pool.imap_unordered(_known_task, tasks):
            res.append(r)
            print(f"[known {r['group']} snr={r['snr']}] {r['start']}-{r['end']-1} cpu={r['cpu_s']:.1f}s", flush=True)
    rec = {"schema": "icme-r12f-known-receipt-v1", "stage": "ICME-R12F-C",
           "created_utc": rc.now_utc(), "n_tasks": len(tasks),
           "cpu_worker_s": float(sum(r["cpu_s"] for r in res)),
           "wall_s": float(time.time() - t0),
           "max_closure": float(max(r["max_closure"] for r in res)),
           "groups": list(KNOWN_GROUPS), "snrs": list(KNOWN_SNRS), "reps": KNOWN_REPS}
    rc.write_json(rc.PRIV / "known" / "known_receipt.json", rec, private=True)
    rc.append_resource_event("known_controls", rec)
    print(f"known tasks complete: {len(tasks)}, max_closure={rec['max_closure']:.2e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
