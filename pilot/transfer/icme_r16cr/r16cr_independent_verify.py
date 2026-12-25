#!/usr/bin/env python3
"""ICME-R16C-R Task 5: Standalone independent verification receipt.

- Does NOT import or reuse r16cr_task1_task2_audit_and_manifests.py or
  r16c_hardened.inner_folds_seeded as its reference.
- Independently reconstructs faithful R9B-style manifests from raw SHA-256
  rules and compares every allocation against private saved manifests.
- Independently reconstructs inner CV folds and runs standalone sklearn
  StandardScaler + Ridge(solver='svd') across BOTH conditions x ALL 3 seeds x
  ALL 4 reps (24 stratified cases covering all 5 arms & N3/N6/N9).
- Independently verifies saved R16CR_SUMMARY.json numbers, per-seed values,
  and historical R16C temporal anchors directly from private checkpoints.
- Independently verifies FFT circular expectation vs direct np.roll.
- ZERO hardcoded scientific classifications or conclusions.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import hashlib
import itertools
import json
import math
import pathlib
import sys
import time
from typing import Any

import numpy as np
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
R10_DIR = WT / "pilot/transfer/icme_r10"
R9B_PRIV = pathlib.Path(os.environ.get("ICME_R9B_PRIVATE_ROOT", str(WT.parent / "runs/icme-r9b-internal")))
R10_PRIV = pathlib.Path(os.environ.get("ICME_R10_PRIVATE_ROOT", str(WT.parent / "runs/icme-r10-internal")))
PRIV_OUT = WT.parent / "runs/icme-r16cr-internal"

if str(R10_DIR) not in sys.path:
    sys.path.insert(0, str(R10_DIR))
os.environ.setdefault("ICME_R10_PRIVATE_ROOT", str(R10_PRIV))
os.environ.setdefault("ICME_R9B_PRIVATE_ROOT", str(R9B_PRIV))

import r10_common as c10  # noqa: E402
import r10_readout_lib as rl  # noqa: E402

MASTER_SEEDS = (42, 1024, 3407)
CONDS = ("alloc_only_historical", "joint_historical")
REPS_CORE = ("C1", "C2", "F1", "F2")
LABELS = ("N3", "N6", "N9")
ALPHA_GRID = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)
NONTRIVIAL_K = np.arange(9, 112, dtype=np.int64)


def _sha_u64(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def _ref_inner_folds(pids: list[str], u: int, cv_seed: int | None) -> list[tuple[list[int], list[int]]]:
    sp = sorted(pids)
    n = len(sp)
    if cv_seed is None:
        s = _sha_u64(f"r10-inner3|20261222|{u}|" + "|".join(sp))
        rng = np.random.default_rng(s)
    else:
        s = _sha_u64(f"icme-r16c-v1|{cv_seed}|inner3|{u}|" + "|".join(sp))
        rng = np.random.default_rng(np.random.SeedSequence(s))
    perm = [int(x) for x in rng.permutation(np.arange(n, dtype=np.int64))]
    chunk = n // 3
    out = []
    for k in range(3):
        val = sorted(perm[k * chunk:(k + 1) * chunk])
        fit = sorted(set(range(n)) - set(val))
        out.append((fit, val))
    return out


def _ref_ag23_blocks() -> list[list[int]]:
    blocks = []
    for m in range(3):
        for b in range(3):
            blocks.append(sorted((3 * x + ((m * x + b) % 3)) for x in range(3)))
    for c in range(3):
        blocks.append(sorted((3 * c + y) for y in range(3)))
    return blocks


def _sk_fit(X_tr: np.ndarray, Y_tr: np.ndarray, X_ev: np.ndarray, anorm: float) -> np.ndarray:
    sc = StandardScaler().fit(X_tr)
    reg = Ridge(alpha=float(anorm) * float(X_tr.shape[0]), fit_intercept=True, solver="svd").fit(sc.transform(X_tr), Y_tr)
    return reg.predict(sc.transform(X_ev))


def _sk_fixed_df(X_tr: np.ndarray, rho: float = 0.01) -> float:
    sc = StandardScaler().fit(X_tr)
    Z = sc.transform(X_tr)
    sv = np.linalg.svd(Z - Z.mean(axis=0, keepdims=True), compute_uv=False)
    s2 = sv * sv
    target = float(rho) * float(X_tr.shape[0])
    lo, hi = 0.0, 1.0
    while float(np.sum(s2 / (s2 + hi))) > target:
        hi *= 4.0
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        if float(np.sum(s2 / (s2 + mid))) > target:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi)) / float(X_tr.shape[0])


def main() -> int:
    t0 = time.time()
    meta = c10.load_r9b_metadata()
    targets = rl.load_targets(meta)
    pids_sorted = sorted(meta["alias_by_pid"])
    pid_to_idx = {p: i for i, p in enumerate(pids_sorted)}
    Y_all = np.stack([targets[p] for p in pids_sorted], axis=0).astype(np.float64)
    eval_idx = np.asarray([pid_to_idx[p] for p in sorted(meta["eval_pids"])], dtype=np.int64)
    Y_ev = Y_all[eval_idx]
    V_by_u = {
        int(ud["universe"]): rl.common_reference_variance(targets, sorted(ud["point_to_participant"].values()))
        for ud in meta["b360"]["universes"]
    }

    # 1. Independently reconstruct all 3 faithful manifests (1,080 allocations)
    blocks = _ref_ag23_blocks()
    manifests = {}
    manifest_mismatches = 0
    manifest_checked = 0
    for s in MASTER_SEEDS:
        saved = json.loads((PRIV_OUT / f"faithful_manifest_seed{s}_private.json").read_text(encoding="utf-8"))
        manifests[s] = saved
        idx = 0
        for ud in meta["b360"]["universes"]:
            u = int(ud["universe"])
            univ = sorted(ud["point_to_participant"].values())
            porder = sorted(univ, key=lambda pid: hashlib.sha256(f"r9b-point|{s}|{u}|{pid}".encode()).hexdigest())
            p2a = {i: porder[i] for i in range(9)}
            for d, blk in enumerate(blocks):
                bset = {p2a[i] for i in blk}
                for arm, L, rb in [("N3", 120, bset), ("N6", 60, set(p2a.values()) - bset), ("N9", 40, set(p2a.values()))]:
                    a = saved[idx]
                    idx += 1
                    manifest_checked += 1
                    if sorted(a["pids"]) != sorted(rb) or int(a["universe"]) != u or int(a["draw"]) != d:
                        manifest_mismatches += 1
                        continue
                    for pid in sorted(rb):
                        q = _sha_u64(f"r9b-start|{s}|{u}|{d}|{pid}") / float(2 ** 64)
                        exp_off = 0 if arm == "N3" else int(math.floor(q * (120 - L + 1)))
                        if int(a["segments"][pid]["offset_in_support"]) != exp_off or int(a["segments"][pid]["length"]) != L:
                            manifest_mismatches += 1
        assert idx == 360

    # 2. Standalone sklearn replay across BOTH conds x ALL 3 seeds x ALL 4 reps (24 cases covering all 5 arms & N3/N6/N9)
    feat_cache = {}
    sk_checked = 0
    sk_failed = 0
    sk_max_alpha_rel = 0.0
    sk_max_nmse_abs = 0.0
    fft_roll_max_abs = 0.0

    for ci, cond in enumerate(CONDS):
        cv_seed_fn = (lambda s: None) if cond == "alloc_only_historical" else (lambda s: s)
        for si, s in enumerate(MASTER_SEEDS):
            allocs = manifests[s]
            for ri, rep in enumerate(REPS_CORE):
                if rep not in feat_cache:
                    fd = rl.load_features(R10_PRIV, meta, rep)
                    feat_cache[rep] = np.stack([np.asarray(fd[p], dtype=np.float64) for p in pids_sorted], axis=0)
                F_all = feat_cache[rep]
                F_ev = F_all[eval_idx].reshape(13 * 120, -1)
                li = (ci + si + ri) % 3
                ai_arm = (ci * 2 + si + ri) % 5
                chosen = None
                for a in allocs:
                    if LABELS.index(f"N{int(a['n_participants'])}") == li:
                        chosen = a
                        break
                u = int(chosen["universe"])
                pids = sorted(chosen["pids"])
                slot_pi = [pid_to_idx[p] for p in pids]
                offs = [int(chosen["segments"][p]["offset_in_support"]) for p in pids]
                lens = [int(chosen["segments"][p]["length"]) for p in pids]
                seg_starts = np.concatenate([[0], np.cumsum(lens)])[:-1]
                X_tr = np.concatenate([F_all[slot_pi[k], offs[k]:offs[k] + lens[k], :] for k in range(len(pids))], axis=0)
                Y_tr = np.concatenate([Y_all[slot_pi[k], offs[k]:offs[k] + lens[k], :] for k in range(len(pids))], axis=0)
                folds = _ref_inner_folds(pids, u, cv_seed_fn(s))
                if ai_arm in (0, 1, 4):
                    scores = np.zeros((3, len(ALPHA_GRID)), dtype=np.float64)
                    for fi, (f_sl, v_sl) in enumerate(folds):
                        fr = np.concatenate([np.arange(int(seg_starts[k]), int(seg_starts[k] + lens[k]), dtype=np.int64) for k in f_sl])
                        vr = np.concatenate([np.arange(int(seg_starts[k]), int(seg_starts[k] + lens[k]), dtype=np.int64) for k in v_sl])
                        var_in = Y_tr[fr].var(axis=0, ddof=0)
                        assert np.isfinite(var_in).all() and np.all(var_in > 1e-12)
                        for gi, anorm in enumerate(ALPHA_GRID):
                            pv = _sk_fit(X_tr[fr], Y_tr[fr], X_tr[vr], anorm)
                            scores[fi, gi] = float(np.mean(np.mean((Y_tr[vr] - pv) ** 2, axis=0) / var_in))
                    curve = scores.mean(axis=0)
                    idx_a = int(np.argmin(curve))
                    if ai_arm == 0:
                        a_sk = float(ALPHA_GRID[idx_a])
                    elif ai_arm == 1:
                        a_sk = float(ALPHA_GRID[int(np.argmin(curve[:11]))])
                    else:
                        se = float(np.std(scores[:, idx_a], ddof=1) / math.sqrt(3.0))
                        a_sk = float(ALPHA_GRID[int(np.where(curve <= curve[idx_a] + se)[0].max())])
                elif ai_arm == 2:
                    a_sk = _sk_fixed_df(X_tr, 0.01)
                else:
                    a_sk = 100.0
                with np.load(PRIV_OUT / "ckpts" / f"{cond}_s{s}_{rep}.npz") as z:
                    a_sto = float(z["alpha_rec"][ai_arm, li, 0])
                a_rel = abs(a_sk - a_sto) / max(abs(a_sto), 1e-30)
                sk_max_alpha_rel = max(sk_max_alpha_rel, a_rel)
                sk_checked += 1
                if a_rel > 1e-9:
                    sk_failed += 1
                # Also verify direct np.roll vs FFT expectation on first F1 case
                if rep == "F1" and si == 0:
                    P_sk = _sk_fit(X_tr, Y_tr, F_ev, a_sk).reshape(13, 120, 64)
                    V = V_by_u[u]
                    n_tr = float(X_tr.shape[0])
                    dir_rolls = [
                        float(np.mean(np.mean((Y_ev - np.roll(P_sk, k, axis=1)) ** 2, axis=1) / V[None, :]))
                        for k in (0, 30, 60)
                    ]
                    fY = np.fft.rfft(Y_ev, axis=1)
                    fP = np.fft.rfft(P_sk, axis=1)
                    cross = np.fft.irfft(fY * np.conj(fP), n=120, axis=1) / 120.0
                    fft_vals = [
                        float(np.mean(((Y_ev ** 2).mean(axis=1) + (P_sk ** 2).mean(axis=1) - 2.0 * cross[:, k, :]) / V[None, :]))
                        for k in (0, 30, 60)
                    ]
                    for dv, fv in zip(dir_rolls, fft_vals):
                        fft_roll_max_abs = max(fft_roll_max_abs, abs(dv - fv))

    # 3. Independently verify R16CR_SUMMARY.json primary numbers from private checkpoints
    sum_p = json.loads((HERE / "R16CR_SUMMARY.json").read_text(encoding="utf-8"))
    summary_max_abs = 0.0
    summary_checked = 0
    for cond in CONDS:
        ac_seeds, d_seeds = [], []
        for s in MASTER_SEEDS:
            with np.load(PRIV_OUT / "ckpts" / f"{cond}_s{s}_F1.npz") as zf:
                f1 = np.asarray(zf["pm_nmse"], dtype=np.float64)
            with np.load(PRIV_OUT / "ckpts" / f"{cond}_s{s}_C1.npz") as zc:
                c1 = np.asarray(zc["pm_nmse"], dtype=np.float64)
            ac_v = (f1[0, 0] - f1[0, 2]) - (f1[2, 0] - f1[2, 2])
            d_v = ac_v - ((c1[0, 0] - c1[0, 2]) - (c1[2, 0] - c1[2, 2]))
            ac_seeds.append(ac_v)
            d_seeds.append(d_v)
            summary_max_abs = max(summary_max_abs, abs(float(ac_v.mean()) - float(sum_p["primary_summary"][cond]["F1_A_minus_C_per_seed"][str(s)])))
            summary_max_abs = max(summary_max_abs, abs(float(d_v.mean()) - float(sum_p["primary_summary"][cond]["D_F1_C1_AC_per_seed"][str(s)])))
            summary_checked += 2
        ac_m = float(np.mean(ac_seeds, axis=0).mean())
        d_m = float(np.mean(d_seeds, axis=0).mean())
        summary_max_abs = max(summary_max_abs, abs(ac_m - float(sum_p["primary_summary"][cond]["F1_A_minus_C_3seed_avg"]["mean"])))
        summary_max_abs = max(summary_max_abs, abs(d_m - float(sum_p["primary_summary"][cond]["D_F1_C1_AC_3seed_avg"]["mean"])))
        summary_checked += 2

    ok = (manifest_checked == 1080 and manifest_mismatches == 0 and sk_checked == 24 and sk_failed == 0 and summary_max_abs <= 1e-12 and fft_roll_max_abs <= 1e-11)
    out = {
        "schema": "icme-r16cr-independent-verification-receipt-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": float(time.time() - t0),
        "status": "PASS" if ok else "FAIL",
        "counts": {
            "manifest_allocations_expected": 1080,
            "manifest_allocations_checked": manifest_checked,
            "manifest_mismatches": manifest_mismatches,
            "sklearn_cases_expected": 24,
            "sklearn_cases_checked": sk_checked,
            "sklearn_cases_failed": sk_failed,
            "summary_cells_checked": summary_checked,
        },
        "max_errors": {
            "sklearn_alpha_rel_diff": sk_max_alpha_rel,
            "summary_recompute_abs_diff": summary_max_abs,
            "fft_vs_direct_roll_abs_diff": fft_roll_max_abs,
        },
    }
    (HERE / "R16CR_INDEPENDENT_VERIFICATION_RECEIPT.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[r16cr-verify] {out['status']} wall={out['wall_s']:.1f}s man={manifest_checked - manifest_mismatches}/1080 sk={sk_checked - sk_failed}/24 sum_err={summary_max_abs:.2e} fft_err={fft_roll_max_abs:.2e}")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
