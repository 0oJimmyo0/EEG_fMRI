#!/usr/bin/env python3
"""R12F-C full-pipeline parametric surrogate null refitting (nested design tasks)."""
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
from r12f_diag_null import gen_targets_seeded, SCEN_NAMES, SCEN_IDX, PAIRS, ARM_NAMES, ARM_IDX

D_DESIGNS = rc.SURROGATE_DESIGNS
S_DRAWS = rc.SURROGATE_DRAWS
H_DRAWS = rc.SURROGATE_TEST_DRAWS
OUT_DIR = rc.PRIV / "surrogate_null" / "designs"
GROUP_SCENARIOS = {"iid": [s for s in SCEN_NAMES if rc.SCEN_BY_NAME[s]["group"] == "iid"],
                   "ar": [s for s in SCEN_NAMES if rc.SCEN_BY_NAME[s]["group"] == "ar"]}
PAIR_GROUP = [rc.SCEN_BY_NAME[a]["group"] for a, b in PAIRS]
COMP_KEYS = ("energy_nmse", "alignment_nmse", "nmse")
METRIC_INDEX = {k: i for i, k in enumerate(syn.METRIC_KEYS)}
SIG_IDX = [METRIC_INDEX[k] for k in COMP_KEYS]


def _interactions_from_metrics(metrics_by_scen: dict):
    """Compute interactions (3 pairs, 4 arms, 3 comps) participant mean per rep."""
    out = np.zeros((len(PAIRS), len(ARM_NAMES), 3), dtype=np.float64)
    for pi, (rn, fn) in enumerate(PAIRS):
        mr = metrics_by_scen[rn].mean(axis=1)  # arms,6
        mf = metrics_by_scen[fn].mean(axis=1)
        # G_rep,comp = N3 - N9 = axis0 alloc difference; metrics arrays indexed alloc 0=N3,1=N9
        gr = metrics_by_scen[rn][0, :, :, :].mean(axis=1) - metrics_by_scen[rn][1, :, :, :].mean(axis=1)
        gf = metrics_by_scen[fn][0, :, :, :].mean(axis=1) - metrics_by_scen[fn][1, :, :, :].mean(axis=1)
        for ci, m_idx in enumerate(SIG_IDX):
            out[pi, :, ci] = gr[:, m_idx] - gf[:, m_idx]
    return out


def _build_caches(design_idx: int):
    manifest = an.make_manifest_from_seed(rc.hash_u64(f"r12f-manifest|{design_idx}"))
    layout = an.build_union_layout(manifest["n3_pids"], manifest["n9_offsets"])
    caches = {}
    for name in SCEN_NAMES:
        spec = rc.SCEN_BY_NAME[name]
        X = syn.generate_features(spec, rc.hash_u64(f"r12f-feat|{name}|{design_idx}"))
        X_pool = X[:rc.TRAIN_POOL]
        Xe = X[rc.TRAIN_POOL:].reshape(-1, X.shape[2])
        for alloc in ("N3", "N9"):
            # dummy empty target segments needed only for feature cache build (targets ignored)
            Xseg, _, folds = an.segments_from_manifest(
                X_pool, np.zeros((rc.TRAIN_POOL, rc.FRAMES, rc.Q_ROIS)), manifest, alloc)
            caches[(name, alloc)] = syn.build_feature_cache(Xseg, folds, Xe)
    return manifest, layout, caches


def _segments_for(scen_name, alloc, manifest, Ypools_by_group):
    grp = rc.SCEN_BY_NAME[scen_name]["group"]
    # need Xseg only for keys; use caches keys from manifest directly
    n3 = sorted(manifest["n3_pids"])
    if alloc == "N3":
        segs = {slot: Ypools_by_group[grp][pid, 0:120, :] for slot, pid in enumerate(n3)}
    else:
        offs = manifest["n9_offsets"]
        segs = {slot: Ypools_by_group[grp][pid, int(offs[pid]):int(offs[pid]) + 40, :]
                for slot, pid in enumerate(range(9))}
    return segs


def _eval_all(caches, manifest, groups_targets):
    """groups_targets: group -> (Ytr_pool(9,120,q), Yev(13,120,q))."""
    metrics = {}
    Vones = np.ones(rc.Q_ROIS, dtype=np.float64)
    for name in SCEN_NAMES:
        grp = rc.SCEN_BY_NAME[name]["group"]
        Ytr, Yev = groups_targets[grp]
        Yev_flat = Yev.reshape(-1, rc.Q_ROIS)
        arr = np.zeros((2, len(ARM_NAMES), rc.EVAL_PARTICIPANTS, 6), dtype=np.float64)
        for ai_alloc, alloc in enumerate(("N3", "N9")):
            Yseg = _segments_for(name, alloc, manifest, {grp: Ytr})
            m_arr, _, _, _ = de.fast_eval_target(caches[(name, alloc)], Yseg, Yev_flat,
                                                 Vones, arms=ARM_NAMES)
            arr[ai_alloc] = m_arr
        metrics[name] = arr
    return metrics


def _design_task(design_idx: int):
    path = OUT_DIR / f"design_{design_idx:03d}.npz"
    if path.exists():
        return {"design": design_idx, "skipped": True}
    t0 = time.process_time()
    manifest, layout, caches = _build_caches(design_idx)
    surr_I = np.full((S_DRAWS, len(PAIRS), len(ARM_NAMES), 3), np.nan, dtype=np.float64)
    test_I = np.full((H_DRAWS, len(PAIRS), len(ARM_NAMES), 3), np.nan, dtype=np.float64)
    # For each group draw S surrogates from reference train-only tapered covariance,
    # evaluate scenarios in group, and fill pairs belonging to that group.
    for grp, phi in (("iid", 0.0), ("ar", 0.7)):
        scens = GROUP_SCENARIOS[grp]
        pair_ids = [pi for pi, g in enumerate(PAIR_GROUP) if g == grp]
        ref_seed = rc.hash_u64(f"r12f-surr-ref|{grp}|{design_idx}")
        Ytr_ref, _ = gen_targets_seeded(grp, ref_seed)
        est = an.estimate_tapered_empirical(Ytr_ref, K=rc.TAPER_K)
        R = np.asarray(est["R"], dtype=np.float64)
        sigma2 = np.asarray(est["roi_variances"], dtype=np.float64)
        # Cholesky for time dimension
        try:
            L = np.linalg.cholesky(R + 1e-10 * np.eye(rc.FRAMES))
        except np.linalg.LinAlgError:
            ev, Q = np.linalg.eigh(R)
            R = (Q @ np.diag(np.maximum(ev, 0.0)) @ Q.T)
            d = np.sqrt(np.maximum(np.diag(R), 1e-12))
            R = R / np.outer(d, d)
            L = np.linalg.cholesky(R + 1e-10 * np.eye(rc.FRAMES))
        sqrt_var = np.sqrt(np.maximum(sigma2, 1e-12))
        rng = np.random.default_rng(rc.hash_u64(f"r12f-surr-source|{grp}|{design_idx}") & ((1 << 63) - 1))
        # restrict eval to group scenarios to save compute: _eval_group
        for s in range(S_DRAWS):
            Z = rng.standard_normal((rc.TRAIN_POOL + rc.EVAL_PARTICIPANTS, rc.Q_ROIS, rc.FRAMES))
            Ytime = Z @ L.T  # P,q,T
            Y = np.einsum("pqt,pqt->ptq", Ytime, np.broadcast_to(sqrt_var[None, :, None], Ytime.shape)) if False else (
                Ytime.transpose(0, 2, 1) * sqrt_var[None, None, :])
            Ytr = np.asarray(Y[:rc.TRAIN_POOL], dtype=np.float64)
            Yev = np.asarray(Y[rc.TRAIN_POOL:], dtype=np.float64)
            metrics = {}
            Vones = np.ones(rc.Q_ROIS, dtype=np.float64)
            for name in scens:
                arr = np.zeros((2, len(ARM_NAMES), rc.EVAL_PARTICIPANTS, 6), dtype=np.float64)
                for ai_alloc, alloc in enumerate(("N3", "N9")):
                    Yseg = _segments_for(name, alloc, manifest, {grp: Ytr})
                    m_arr, _, _, _ = de.fast_eval_target(caches[(name, alloc)], Yseg,
                                                         Yev.reshape(-1, rc.Q_ROIS), Vones,
                                                         arms=ARM_NAMES)
                    arr[ai_alloc] = m_arr
                metrics[name] = arr
            for pi in pair_ids:
                rn, fn = PAIRS[pi]
                gr = metrics[rn][0].mean(axis=1) - metrics[rn][1].mean(axis=1)  # arms,6
                gf = metrics[fn][0].mean(axis=1) - metrics[fn][1].mean(axis=1)
                for ci, m_idx in enumerate(SIG_IDX):
                    surr_I[s, pi, :, ci] = gr[:, m_idx] - gf[:, m_idx]
        # H independent test draws from true DGP covariance
        for h in range(H_DRAWS):
            seed_test = rc.hash_u64(f"r12f-surr-test|{grp}|{design_idx}|{h}")
            Ytr_t, Yev_t = gen_targets_seeded(grp, seed_test)
            metrics = {}
            Vones = np.ones(rc.Q_ROIS, dtype=np.float64)
            for name in scens:
                arr = np.zeros((2, len(ARM_NAMES), rc.EVAL_PARTICIPANTS, 6), dtype=np.float64)
                for ai_alloc, alloc in enumerate(("N3", "N9")):
                    Yseg = _segments_for(name, alloc, manifest, {grp: Ytr_t})
                    m_arr, _, _, _ = de.fast_eval_target(caches[(name, alloc)], Yseg,
                                                         Yev_t.reshape(-1, rc.Q_ROIS), Vones,
                                                         arms=ARM_NAMES)
                    arr[ai_alloc] = m_arr
                metrics[name] = arr
            for pi in pair_ids:
                rn, fn = PAIRS[pi]
                gr = metrics[rn][0].mean(axis=1) - metrics[rn][1].mean(axis=1)
                gf = metrics[fn][0].mean(axis=1) - metrics[fn][1].mean(axis=1)
                for ci, m_idx in enumerate(SIG_IDX):
                    test_I[h, pi, :, ci] = gr[:, m_idx] - gf[:, m_idx]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUT_DIR / f"design_{design_idx:03d}.tmp.npz"
    np.savez_compressed(tmp, surr_I=surr_I, test_I=test_I,
                        pairs=np.asarray([f"{a}|{b}" for a, b in PAIRS]),
                        arms=np.asarray(ARM_NAMES), comps=np.asarray(COMP_KEYS),
                        design=design_idx)
    os.replace(tmp, path)
    return {"design": design_idx, "skipped": False,
            "cpu_s": float(time.process_time() - t0)}


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=D_DESIGNS)
    args = ap.parse_args()
    if args.workers > 8:
        raise SystemExit("workers cap is 8")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks = list(range(args.start, min(args.end, D_DESIGNS)))
    t0 = time.time()
    res = []
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=int(args.workers)) as pool:
        for r in pool.imap_unordered(_design_task, tasks):
            res.append(r)
            if not r.get("skipped"):
                print(f"[design {r['design']:03d}] cpu={r.get('cpu_s',0):.1f}s", flush=True)
    paths = [OUT_DIR / f"design_{i:03d}.npz" for i in range(D_DESIGNS)]
    if all(p.is_file() for p in paths):
        surr = np.stack([np.load(p, allow_pickle=True)["surr_I"] for p in paths], axis=0)
        test = np.stack([np.load(p, allow_pickle=True)["test_I"] for p in paths], axis=0)
        out = rc.PRIV / "surrogate_null" / "surrogate_null_private.npz"
        np.savez_compressed(out, surr_I=surr, test_I=test,
                            pairs=np.asarray([f"{a}|{b}" for a, b in PAIRS]),
                            arms=np.asarray(ARM_NAMES), comps=np.asarray(COMP_KEYS),
                            designs=D_DESIGNS, s_draws=S_DRAWS, h_draws=H_DRAWS)
        rec = {
            "schema": "icme-r12f-surrogate-null-receipt-v1", "stage": "ICME-R12F-C",
            "created_utc": rc.now_utc(), "designs": D_DESIGNS, "s_draws": S_DRAWS,
            "h_draws": H_DRAWS, "shape_surr": list(surr.shape), "shape_test": list(test.shape),
            "cpu_worker_s_this_invocation": float(sum(r.get("cpu_s", 0.0) for r in res)),
            "wall_s_this_invocation": float(time.time() - t0),
            "n_designs_skipped": int(sum(1 for r in res if r.get("skipped"))),
            "surrogate": "tapered empirical covariance (K=20) estimated train-only from reference target draw per design/group; Cholesky Gaussian draws preserving random time means; full pipeline refit incl Arm A inner CV",
            "test_draws": "independent true-DGP target draws per design/group/h; compared to design surrogate null distribution",
        }
        rc.write_json(out.parent / "surrogate_null_receipt.json", rec, private=True)
        rc.append_resource_event("surrogate_null", rec)
        print(f"assembled surrogate_null {surr.shape}")
    else:
        print("incomplete designs; rerun resume", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
