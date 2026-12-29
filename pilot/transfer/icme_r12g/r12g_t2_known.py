#!/usr/bin/env python3
"""ICME-R12G Task 2-C: moderate/low-SNR known-signal detection controls.

DGP ar1(phi=0.7), feature pair pl_p800 vs iso_p800, designed signal from aligned
(pl_p800) features at SNR {0.25,1.0}: benefit_pos (eval signal sign concordant with
training signal), benefit_neg (eval signal sign reversed), plus explicit no_benefit
zero-signal control. Full-pipeline parametric and phase-randomized surrogates refit
all arms including adaptive Ridge inner CV; fixed V=1 benchmark.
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

D_DESIGNS = rc.T2_KNOWN_D
H_DRAWS = rc.T2_KNOWN_H
S_DRAWS = rc.T2_KNOWN_S
ARMS = list(rc.T2_ARMS)
FIXED_ARMS = list(rc.T2_FIXED_ARMS)
OUT_DIR = rc.PRIV / "t2_known"
DESIGN_DIR = OUT_DIR / "designs"
CONDITIONS = [
    {"name": "benefit_pos_snr0p25", "type": "benefit_pos", "snr": 0.25, "eval_sign": 1.0},
    {"name": "benefit_pos_snr1p0", "type": "benefit_pos", "snr": 1.0, "eval_sign": 1.0},
    {"name": "benefit_neg_snr0p25", "type": "benefit_neg", "snr": 0.25, "eval_sign": -1.0},
    {"name": "benefit_neg_snr1p0", "type": "benefit_neg", "snr": 1.0, "eval_sign": -1.0},
    {"name": "no_benefit_zero", "type": "no_benefit", "snr": 0.0, "eval_sign": 0.0},
]
MOM_FIELDS = ("energy_mean", "energy_var", "alignment_mean", "alignment_var", "total_mean", "total_var")


def _union_pair_ops(caches, layout, arm):
    m = 1560
    idxs = {"N3": layout["idx_N3"], "N9": layout["idx_N9"]}
    ops = {}
    for name in rc.T2_PAIR:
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


def _signal_unit_for_design(feats, design_idx):
    rng = np.random.default_rng(rc.hash_u64(f"r12g-known-signal|{design_idx}") & ((1 << 63) - 1))
    X = feats["pl_p800"]
    cols = rng.choice(X.shape[2], size=4, replace=False)
    B = rng.normal(size=(4, 64))
    sig = np.einsum("ptk,kq->ptq", X[:, :, cols], B)
    sig = sig - sig.mean(axis=1, keepdims=True)
    rms = float(np.sqrt(np.mean(sig * sig)))
    if not np.isfinite(rms) or rms <= 1e-24:
        raise RuntimeError("degenerate known signal")
    return sig / rms  # unit RMS over all train+eval entries


def _design_signal_arrays(sig_unit: np.ndarray, layout, cond):
    if cond["type"] == "no_benefit":
        sig_tr = np.zeros((9, 120, 64), dtype=np.float64)
        sig_ev = np.zeros((13, 120, 64), dtype=np.float64)
        mu_y = np.zeros((600, 64), dtype=np.float64)
        mu_e = np.zeros((1560, 64), dtype=np.float64)
        return sig_tr, sig_ev, mu_y, mu_e
    scale = float(np.sqrt(cond["snr"]))
    sig_tr = scale * sig_unit[:9]
    sig_ev = float(cond["eval_sign"]) * scale * sig_unit[9:]
    mu_y = np.zeros((600, 64), dtype=np.float64)
    for pid, b in layout["blocks"].items():
        st, en = int(b["start"]), int(b["end"])
        times = np.asarray(b["times"], dtype=np.int64)
        mu_y[st:en] = sig_tr[pid, times, :]
    mu_e = np.zeros((1560, 64), dtype=np.float64)
    for j in range(13):
        mu_e[j * 120:(j + 1) * 120] = sig_ev[j]
    return sig_tr, sig_ev, mu_y, mu_e


def _run_design(design_idx: int):
    path = DESIGN_DIR / f"design_{design_idx:03d}.npz"
    if path.exists():
        return {"design": design_idx, "skipped": True}
    t0 = time.process_time()
    manifest = eng.make_manifest_r12f(rc.hash_u64(f"r12g-known-manifest|{design_idx}"))
    layout = eng.build_union_layout_r12f(manifest["n3_pids"], manifest["n9_offsets"])
    feats, caches = core.build_caches_task2(rc.T2_FEATURE_SPECS, manifest, design_idx, "r12g-known",
                                            fixed_arms=rc.T2_FIXED_ARMS)
    sig_unit = _signal_unit_for_design(feats, design_idx)
    Vfixed = np.ones(64, dtype=np.float64)
    ncond = len(CONDITIONS); nA = len(ARMS)
    surr_param = np.zeros((ncond, S_DRAWS, nA, 3), dtype=np.float64)
    surr_phase = np.zeros_like(surr_param)
    test_vals = np.zeros((ncond, H_DRAWS, nA, 3), dtype=np.float64)
    oracle_shift = np.zeros((ncond, len(FIXED_ARMS), 3), dtype=np.float64)  # total, energy, alignment mean shift vs null
    # fixed-arm target covariance truth (ar1)
    tb, eb, _, _ = dgp.target_blocks_t2("ar1", design_idx, layout)
    C_L = {arm: _union_pair_ops(caches, layout, arm) for arm in FIXED_ARMS}
    null_mom = {}
    for arm in FIXED_ARMS:
        C, L = C_L[arm]
        null_mom[arm] = eng.general_moments(C, L, tb, eb, m=1560, q=64)
    for ci, cond in enumerate(CONDITIONS):
        sig_tr, sig_ev, mu_y, mu_e = _design_signal_arrays(sig_unit, layout, cond)
        for fi, arm in enumerate(FIXED_ARMS):
            if cond["type"] == "no_benefit":
                oracle_shift[ci, fi] = 0.0
            else:
                C, L = C_L[arm]
                alt = eng.general_moments(C, L, tb, eb, m=1560, q=64, mu_y=mu_y, mu_e=mu_e)
                nm = null_mom[arm]
                oracle_shift[ci, fi] = [alt["total_mean"] - nm["total_mean"],
                                        alt["energy_mean"] - nm["energy_mean"],
                                        alt["alignment_mean"] - nm["alignment_mean"]]
        # reference target draw (signal + AR1 noise)
        Ytr_r, Yev_r = dgp.sample_targets_t2("ar1", design_idx,
                                             rc.hash_u64(f"r12g-known-ref|{cond['name']}|{design_idx}"))
        Ytr_ref = Ytr_r + sig_tr
        Yev_ref = Yev_r + sig_ev
        # independent true test draws
        for h in range(H_DRAWS):
            Ytr_t, Yev_t = dgp.sample_targets_t2("ar1", design_idx,
                                                 rc.hash_u64(f"r12g-known-test|{cond['name']}|{design_idx}|{h}"))
            Ytr_t = Ytr_t + sig_tr; Yev_t = Yev_t + sig_ev
            tf, _ = core.pair_interactions_r12f(caches, manifest, Ytr_t, Yev_t, ARMS, Vfixed, Vfixed)
            test_vals[ci, h] = tf
        # parametric covariance surrogate estimated train-only from reference target draw
        est = eng.estimate_tapered_empirical(Ytr_ref, K=rc.T2_TAPER_K)
        rng_p = np.random.default_rng(rc.hash_u64(f"r12g-known-param|{cond['name']}|{design_idx}") & ((1 << 63) - 1))
        for s in range(S_DRAWS):
            Yp = core.sample_parametric_pool(est, rng_p, P_total=22, T=120, q=64)
            pf, _ = core.pair_interactions_r12f(caches, manifest, Yp[:9], Yp[9:], ARMS, Vfixed, Vfixed)
            surr_param[ci, s] = pf
        # phase-randomized full-pipeline surrogate of reference target pool (mean preserved)
        Yref_pool = np.concatenate([Ytr_ref, Yev_ref], axis=0)
        for s in range(S_DRAWS):
            rng_ph = np.random.default_rng(rc.hash_u64(f"r12g-known-phase|{cond['name']}|{design_idx}|{s}") & ((1 << 63) - 1))
            Yph = eng.phase_surrogate_multivariate(Yref_pool, rng_ph, center=False)
            pf, _ = core.pair_interactions_r12f(caches, manifest, Yph[:9], Yph[9:], ARMS, Vfixed, Vfixed)
            surr_phase[ci, s] = pf
    DESIGN_DIR.mkdir(parents=True, exist_ok=True)
    tmp = DESIGN_DIR / f"design_{design_idx:03d}.tmp.npz"
    np.savez_compressed(tmp, surr_param=surr_param, surr_phase=surr_phase,
                        test_vals=test_vals, oracle_shift=oracle_shift,
                        conditions=np.asarray([c["name"] for c in CONDITIONS]),
                        arms=np.asarray(ARMS), fixed_arms=np.asarray(FIXED_ARMS),
                        design=design_idx)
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
                print(f"[t2c design {r['design']:03d}] cpu={r['cpu_s']:.1f}s", flush=True)
    paths = [DESIGN_DIR / f"design_{i:03d}.npz" for i in range(D_DESIGNS)]
    if all(p.is_file() for p in paths):
        def stack(name):
            return np.stack([np.load(p, allow_pickle=True)[name] for p in paths], axis=0)
        out = OUT_DIR / "t2_known_private.npz"
        np.savez_compressed(out, surr_param=stack("surr_param"), surr_phase=stack("surr_phase"),
                            test_vals=stack("test_vals"), oracle_shift=stack("oracle_shift"),
                            conditions=np.asarray([c["name"] for c in CONDITIONS]),
                            arms=np.asarray(ARMS), fixed_arms=np.asarray(FIXED_ARMS),
                            designs=D_DESIGNS, h_draws=H_DRAWS, s_draws=S_DRAWS)
        rec = {"schema": "icme-r12g-t2-known-receipt-v1", "stage": "ICME-R12G",
               "created_utc": rc.now_utc(), "designs": D_DESIGNS, "h_draws": H_DRAWS,
               "s_draws": S_DRAWS, "conditions": [c["name"] for c in CONDITIONS],
               "arms": ARMS, "fixed_arms": FIXED_ARMS,
               "cpu_worker_s_this_invocation": float(sum(r.get("cpu_s", 0.0) for r in res)),
               "wall_s_this_invocation": float(time.time() - t0),
               "n_designs_skipped": int(sum(1 for r in res if r.get("skipped")))}
        rc.write_json(OUT_DIR / "t2_known_receipt.json", rec, private=True)
        rc.append_resource_event("t2_known", rec)
        print("assembled t2 known", flush=True)
    else:
        print("t2_known incomplete; rerun to resume", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
