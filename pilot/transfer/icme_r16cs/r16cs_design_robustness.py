#!/usr/bin/env python3
"""ICME-R16C-S Stage 3 (Tasks 10–14): Three-seed experimental design robustness.

Master seeds strictly SEEDS = [42, 1024, 3407].
Representations: primary F1, C1; secondary F2, C2 (R1/R2 5-seed historical
cached metrics included separately in Task 10).
Readouts: A, H, C_rho0.01, fixed_norm100, CV_1SE.

Modes:
  - orig: Task 10 original B360 design (per-universe, LOO-universe, joint bootstrap)
  - cv_only: Task 11 original 360 allocations + seeded inner CV (42, 1024, 3407)
  - alloc_only: Task 12 3 new balanced AG(2,3) manifests (42, 1024, 3407) + orig inner CV
  - joint: Task 13 each seed pairs its own AG(2,3) manifest + its own seeded inner CV
           (NO Cartesian product, NO averaging CV curves, NO best-seed selection)

Never writes participant identifiers, raw signals, or private paths to public outputs.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import collections
import concurrent.futures
import csv
import itertools
import json
import math
import pathlib
import sys
import time
from typing import Any

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
AUDIT_DIR = WT / "pilot/transfer/icme_r16c_audit"
R10_DIR = WT / "pilot/transfer/icme_r10"
R10_PRIV = pathlib.Path(os.environ.get("ICME_R10_PRIVATE_ROOT", str(WT.parent / "runs/icme-r10-internal")))
R9B_PRIV = pathlib.Path(os.environ.get("ICME_R9B_PRIVATE_ROOT", str(WT.parent / "runs/icme-r9b-internal")))
R15B_PRIV = WT.parent / "runs/icme-r15b-internal"
PRIV_OUT = WT.parent / "runs/icme-r16cs-internal"

for d in (str(AUDIT_DIR), str(R10_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)
os.environ.setdefault("ICME_R10_PRIVATE_ROOT", str(R10_PRIV))
os.environ.setdefault("ICME_R9B_PRIVATE_ROOT", str(R9B_PRIV))

import r10_common as c10  # noqa: E402
import r10_readout_lib as rl  # noqa: E402
import r16c_hardened as h  # noqa: E402

MASTER_SEEDS = (42, 1024, 3407)
REPS_CORE = ("C1", "C2", "F1", "F2")
ARMS = ("A", "H", "C_rho0.01", "fixed_norm100", "CV_1SE")
LABELS = ("N3", "N6", "N9")
BOOT_REPS = 10000
BOOT_SEED = 20261225
T_FRAMES = 120
N_ROI = 64

# Canonical AG(2,3) affine plane of order 3: 9 points (x,y) in Z_3 x Z_3, 12 lines of 3 points.
# Every pair of points appears in EXACTLY 1 line.
_AG23_LINES: list[tuple[int, int, int]] = []
for _c in range(3):
    # Vertical lines x = c
    _AG23_LINES.append((3 * _c + 0, 3 * _c + 1, 3 * _c + 2))
for _m in range(3):
    for _b in range(3):
        # Lines y = m*x + b (mod 3)
        _AG23_LINES.append(tuple(3 * _x + ((_m * _x + _b) % 3) for _x in range(3)))
assert len(_AG23_LINES) == 12


def _write_csv(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _exact_signflip_p(x: np.ndarray, signs: np.ndarray) -> float:
    obs = abs(float(np.mean(x)))
    if obs == 0.0:
        return 1.0
    means = np.abs((signs @ x) / float(x.shape[0]))
    return float(np.mean(means >= obs - 1e-15))


def _build_ag23_manifest(meta: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """Generate a balanced 360-allocation B360 AG(2,3) manifest from master_seed."""
    allocations = []
    eval_pids = meta["eval_pids"]
    for ud in meta["b360"]["universes"]:
        u = int(ud["universe"])
        univ_pids = sorted(ud["point_to_participant"].values())
        rng = h.derive_rng(seed, "ag23_alloc_v1", u)
        perm = rng.permutation(9)
        pt_to_pid = [univ_pids[int(i)] for i in perm]
        pair_c: collections.Counter = collections.Counter()
        for d, line in enumerate(_AG23_LINES):
            n3_pids = sorted(pt_to_pid[i] for i in line)
            n6_pids = sorted(set(univ_pids) - set(n3_pids))
            n9_pids = sorted(univ_pids)
            for a, b in [(n3_pids[i], n3_pids[j]) for i in range(3) for j in range(i + 1, 3)]:
                pair_c[(a, b)] += 1
            for arm, N, L, pids in [("N3", 3, 120, n3_pids), ("N6", 6, 60, n6_pids), ("N9", 9, 40, n9_pids)]:
                h.validate_allocation_membership(
                    pids, univ_pids, N, eval_pids=eval_pids, n3_pids=n3_pids, arm_label=arm
                )
                seg_meta = {}
                for pid in pids:
                    # Uniform random valid contiguous slice inside the 120-frame support
                    max_off = T_FRAMES - L
                    off = int(rng.integers(0, max_off + 1)) if max_off > 0 else 0
                    seg_meta[pid] = {"offset_in_support": off, "length": L}
                allocations.append({
                    "allocation_id": f"R16CS-s{seed}-u{u}-d{d:02d}-B360-N{N}",
                    "universe": u, "draw": d, "n_participants": N,
                    "frames_per_participant": L, "budget": 360,
                    "pids": pids, "segments": seg_meta,
                })
        if len(pair_c) != 36 or set(pair_c.values()) != {1}:
            raise RuntimeError(f"AG(2,3) pair balance violated for seed={seed}, u={u}")
    assert len(allocations) == 360
    return allocations


def _manifest_frame_overlap(orig_allocs: list[dict[str, Any]], new_allocs: list[dict[str, Any]]) -> dict[str, float]:
    """Fraction of (universe, label, participant, frame_offset) multisets overlapping original."""
    def _to_sets(allocs):
        by_lab: dict[str, set[tuple[int, str, int]]] = {l: set() for l in LABELS}
        for a in allocs:
            u = int(a["universe"])
            lab = f"N{int(a['n_participants'])}"
            for pid, seg in a["segments"].items():
                off, ln = int(seg["offset_in_support"]), int(seg["length"])
                for f in range(off, off + ln):
                    by_lab[lab].add((u, pid, f))
        return by_lab
    o = _to_sets(orig_allocs)
    n = _to_sets(new_allocs)
    out = {}
    for l in LABELS:
        inter = len(o[l] & n[l])
        union = len(o[l] | n[l])
        out[f"jaccard_{l}"] = inter / float(union) if union else 1.0
    return out


def _eval_one_task(task: dict[str, Any]) -> dict[str, Any]:
    """Worker: run one (mode, seed, rep) across all 360 allocations x 5 readouts."""
    mode = task["mode"]
    seed = task["seed"]
    rep = task["rep"]
    t0 = time.time()

    os.environ["ICME_R10_PRIVATE_ROOT"] = str(R10_PRIV)
    os.environ["ICME_R9B_PRIVATE_ROOT"] = str(R9B_PRIV)
    meta = c10.load_r9b_metadata()
    targets = rl.load_targets(meta)
    fdict = rl.load_features(R10_PRIV, meta, rep)
    pids_sorted = sorted(meta["alias_by_pid"])
    pid_to_idx = {p: i for i, p in enumerate(pids_sorted)}
    eval_pids = sorted(meta["eval_pids"])
    eval_idx = np.asarray([pid_to_idx[p] for p in eval_pids], dtype=np.int64)
    nP = len(eval_pids)

    Y_all = np.stack([targets[p] for p in pids_sorted], axis=0).astype(np.float64)
    Y_ev = Y_all[eval_idx]
    F_all = np.stack([np.asarray(fdict[p], dtype=np.float64) for p in pids_sorted], axis=0)
    F_ev = F_all[eval_idx].reshape(nP * T_FRAMES, -1)

    V_by_u = {}
    for ud in meta["b360"]["universes"]:
        u = int(ud["universe"])
        V_by_u[u] = rl.common_reference_variance(targets, sorted(ud["point_to_participant"].values()))

    allocs = task["allocs"]
    cv_seed = task["cv_seed"]

    # Track participant NMSE averaged over 120 allocs/label, AND per-universe (10 universes)
    pm_nmse = np.zeros((5, 3, nP), dtype=np.float64)
    pm_u_nmse = np.zeros((10, 5, 3, nP), dtype=np.float64)
    alpha_rec = np.zeros((5, 3, 120), dtype=np.float64)
    df_rec = np.zeros((5, 3, 120), dtype=np.float64)
    lab_counter = {l: 0 for l in LABELS}
    u_lab_count = np.zeros((10, 3), dtype=np.int64)
    part_keys: dict[str, set[tuple[tuple[int, ...], ...]]] = {l: set() for l in LABELS}

    for a in allocs:
        u = int(a["universe"])
        lab = f"N{int(a['n_participants'])}"
        li = LABELS.index(lab)
        li_c = lab_counter[lab]
        lab_counter[lab] += 1
        u_lab_count[u, li] += 1
        V = V_by_u[u]
        V2 = V[None, :]

        pids = sorted(a["pids"])
        slot_pi = [pid_to_idx[p] for p in pids]
        offs = [int(a["segments"][p]["offset_in_support"]) for p in pids]
        lens = [int(a["segments"][p]["length"]) for p in pids]
        seg_starts = np.concatenate([[0], np.cumsum(lens)])[:-1]
        X_tr = np.concatenate([F_all[slot_pi[s], offs[s]:offs[s] + lens[s], :] for s in range(len(pids))], axis=0)
        Y_tr = np.concatenate([Y_all[slot_pi[s], offs[s]:offs[s] + lens[s], :] for s in range(len(pids))], axis=0)
        yb = Y_tr.mean(axis=0, keepdims=True)

        folds_raw = h.inner_folds_seeded(pids, universe=u, master_seed=cv_seed)
        part_keys[lab].add(h.canonical_partition_key(folds_raw))
        folds = []
        for f in folds_raw:
            fr = np.concatenate([np.arange(int(seg_starts[s]), int(seg_starts[s] + lens[s]), dtype=np.int64) for s in sorted(int(x) for x in f["fit_slots"])])
            vr = np.concatenate([np.arange(int(seg_starts[s]), int(seg_starts[s] + lens[s]), dtype=np.int64) for s in sorted(int(x) for x in f["validation_slots"])])
            folds.append((fr, vr))

        cv = h.ridge_cv_select(X_tr, Y_tr, folds)
        st_out = h.design_svd(X_tr)
        Q_ev = h.eval_Q(st_out, F_ev)
        s_out, U_out = st_out["singular_values"], st_out["U"]
        n_tr = float(st_out["n_train"])
        Uy = U_out.T @ (Y_tr - yb)
        c_res = h.fixed_df_alpha_norm(s_out, int(n_tr), 0.01)
        alphas = (cv["alpha_A"], cv["alpha_H"], c_res["alpha_normalized"], 100.0, cv["alpha_1se"])
        pos = s_out > 0.0

        for ai, anorm in enumerate(alphas):
            alpha_rec[ai, li, li_c] = anorm
            df_rec[ai, li, li_c] = h.effective_df(s_out, anorm * n_tr)
            fac = np.zeros_like(s_out)
            fac[pos] = s_out[pos] / (s_out[pos] ** 2 + anorm * n_tr)
            P = ((Q_ev * fac[None, :]) @ Uy + yb).reshape(nP, T_FRAMES, N_ROI)
            nm_p = np.mean(np.mean((Y_ev - P) ** 2, axis=1) / V2, axis=1)
            pm_nmse[ai, li] += nm_p / 120.0
            pm_u_nmse[u, ai, li] += nm_p

    # Normalize per-universe by count (12 draws per universe/label)
    for u in range(10):
        for li in range(3):
            pm_u_nmse[u, :, li, :] /= float(u_lab_count[u, li])

    # Save checkpoint immediately
    ckpt_p = PRIV_OUT / "ckpts" / f"{mode}_s{seed}_{rep}.npz"
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        ckpt_p,
        pm_nmse=pm_nmse, pm_u_nmse=pm_u_nmse,
        alpha_rec=alpha_rec, df_rec=df_rec,
    )
    return {
        "mode": mode, "seed": seed, "rep": rep, "wall_s": float(time.time() - t0),
        "n_unique_cv_partitions": {l: len(part_keys[l]) for l in LABELS},
        "ckpt": str(ckpt_p.name),
    }


def main() -> int:
    t0 = time.time()
    n_workers = int(os.environ.get("R16CS_WORKERS", "8"))
    PRIV_OUT.mkdir(parents=True, exist_ok=True)
    (PRIV_OUT / "ckpts").mkdir(parents=True, exist_ok=True)

    meta = c10.load_r9b_metadata()
    orig_plan = rl.build_allocation_plan(meta)
    orig_allocs = orig_plan["allocations"]

    # Pre-generate & privately hash the 3 balanced AG(2,3) manifests
    new_manifests: dict[int, list[dict[str, Any]]] = {}
    manifest_hashes: dict[str, str] = {}
    manifest_overlaps: dict[str, dict[str, float]] = {}
    for s in MASTER_SEEDS:
        allocs_s = _build_ag23_manifest(meta, s)
        new_manifests[s] = allocs_s
        m_json = json.dumps(allocs_s, sort_keys=True, separators=(",", ":"))
        manifest_hashes[str(s)] = h.sha256_bytes(m_json.encode("utf-8"))
        manifest_overlaps[str(s)] = _manifest_frame_overlap(orig_allocs, allocs_s)
        (PRIV_OUT / f"manifest_seed{s}_private.json").write_text(m_json + "\n", encoding="utf-8")

    # Build task list: skip any already-checkpointed exact file (resume-safe)
    tasks: list[dict[str, Any]] = []
    # orig (1 mode x 1 seed=0 x 4 reps = 4)
    for rep in REPS_CORE:
        tasks.append({"mode": "orig", "seed": 0, "rep": rep, "allocs": orig_allocs, "cv_seed": None})
    # cv_only (3 seeds x 4 reps = 12)
    for s in MASTER_SEEDS:
        for rep in REPS_CORE:
            tasks.append({"mode": "cv_only", "seed": s, "rep": rep, "allocs": orig_allocs, "cv_seed": s})
    # alloc_only (3 seeds x 4 reps = 12)
    for s in MASTER_SEEDS:
        for rep in REPS_CORE:
            tasks.append({"mode": "alloc_only", "seed": s, "rep": rep, "allocs": new_manifests[s], "cv_seed": None})
    # joint (3 seeds x 4 reps = 12)
    for s in MASTER_SEEDS:
        for rep in REPS_CORE:
            tasks.append({"mode": "joint", "seed": s, "rep": rep, "allocs": new_manifests[s], "cv_seed": s})

    to_run = []
    cached_meta = []
    for t in tasks:
        cp = PRIV_OUT / "ckpts" / f"{t['mode']}_s{t['seed']}_{t['rep']}.npz"
        if cp.is_file() and os.environ.get("R16CS_FORCE_RERUN", "0") != "1":
            cached_meta.append({"mode": t["mode"], "seed": t["seed"], "rep": t["rep"], "wall_s": 0.0, "resumed": True})
        else:
            to_run.append(t)

    print(f"[r16cs] total={len(tasks)} resumed={len(cached_meta)} to_run={len(to_run)} workers={n_workers}", flush=True)
    run_meta = []
    if to_run:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_eval_one_task, t) for t in to_run]
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                run_meta.append(res)
                print(f"[r16cs] done {res['mode']:10s} s{res['seed']:4d} {res['rep']} {res['wall_s']:.1f}s", flush=True)

    # Load all completed checkpoints
    data: dict[tuple[str, int, str], dict[str, np.ndarray]] = {}
    for t in tasks:
        cp = PRIV_OUT / "ckpts" / f"{t['mode']}_s{t['seed']}_{t['rep']}.npz"
        with np.load(cp) as z:
            data[(t["mode"], t["seed"], t["rep"])] = {
                "pm_nmse": np.asarray(z["pm_nmse"], dtype=np.float64),
                "pm_u_nmse": np.asarray(z["pm_u_nmse"], dtype=np.float64),
                "alpha_rec": np.asarray(z["alpha_rec"], dtype=np.float64),
                "df_rec": np.asarray(z["df_rec"], dtype=np.float64),
            }

    nP = 13
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=nP)), dtype=np.float64)

    # --- Task 10: Original training-design stability (per-universe, LOO, joint bootstrap) ---
    rng_boot = np.random.default_rng(BOOT_SEED)
    bidx = rng_boot.integers(0, nP, size=(BOOT_REPS, nP))
    f1_orig = data[("orig", 0, "F1")]["pm_nmse"]  # (5, 3, 13)
    c1_orig = data[("orig", 0, "C1")]["pm_nmse"]
    f1_u = data[("orig", 0, "F1")]["pm_u_nmse"]  # (10, 5, 3, 13)
    a_i, c_i, v_i = 0, 2, 4

    # Joint bootstrap across identical participant resamples
    b_p = {}
    for ai, an in ((a_i, "A"), (c_i, "C_rho0.01"), (v_i, "CV_1SE"), (1, "H"), (3, "fixed_norm100")):
        bst = np.stack([f1_orig[ai, li][bidx].mean(axis=1) for li in range(3)], axis=1)
        b_p[an] = np.argmin(bst, axis=1)
    any_disagree_5 = np.zeros(BOOT_REPS, dtype=bool)
    for k1, k2 in itertools.combinations(b_p.keys(), 2):
        any_disagree_5 |= (b_p[k1] != b_p[k2])
    joint_boot = {
        "P_A_N9": float(np.mean(b_p["A"] == 2)),
        "P_C_N3": float(np.mean(b_p["C_rho0.01"] == 0)),
        "P_CV1SE_N6": float(np.mean(b_p["CV_1SE"] == 1)),
        "P_A_N9_AND_C_N3": float(np.mean((b_p["A"] == 2) & (b_p["C_rho0.01"] == 0))),
        "P_A_NE_C": float(np.mean(b_p["A"] != b_p["C_rho0.01"])),
        "P_A_N9_C_N3_CV1SE_N6": float(np.mean((b_p["A"] == 2) & (b_p["C_rho0.01"] == 0) & (b_p["CV_1SE"] == 1))),
        "P_any_disagreement_3arms": float(np.mean((b_p["A"] != b_p["C_rho0.01"]) | (b_p["A"] != b_p["CV_1SE"]) | (b_p["C_rho0.01"] != b_p["CV_1SE"]))),
        "P_any_disagreement_5arms": float(np.mean(any_disagree_5)),
    }

    univ_rows = []
    for u in range(10):
        ms_A = {LABELS[li]: float(f1_u[u, a_i, li].mean()) for li in range(3)}
        ms_C = {LABELS[li]: float(f1_u[u, c_i, li].mean()) for li in range(3)}
        pA = min(LABELS, key=lambda l: ms_A[l])
        pC = min(LABELS, key=lambda l: ms_C[l])
        gA = float((f1_u[u, a_i, 0] - f1_u[u, a_i, 2]).mean())
        gC = float((f1_u[u, c_i, 0] - f1_u[u, c_i, 2]).mean())
        # LOO-universe
        mask = [k for k in range(10) if k != u]
        loo_A = float((f1_u[mask, a_i, 0] - f1_u[mask, a_i, 2]).mean())
        loo_C = float((f1_u[mask, c_i, 0] - f1_u[mask, c_i, 2]).mean())
        univ_rows.append({
            "universe": u, "F1_A_pref": pA, "F1_C_pref": pC,
            "F1_A_G": gA, "F1_C_G": gC, "F1_A_minus_C_G": gA - gC,
            "LOO_F1_A_minus_C_G": loo_A - loo_C,
        })
    _write_csv(HERE / "R16CS_TASK10_UNIVERSE_STABILITY.csv", univ_rows)

    # --- Tasks 11–13: Individual seeds + 3-seed mean/SD/range + primary participant-paired inference ---
    per_seed_rows = []
    pooled_rows = []
    primary_summary = {}

    for mode in ("cv_only", "alloc_only", "joint"):
        for rep in REPS_CORE:
            for ai, arm in enumerate(ARMS):
                g_seeds = []
                prefs_s = []
                for s in MASTER_SEEDS:
                    pm = data[(mode, s, rep)]["pm_nmse"][ai]  # (3, 13)
                    ms = {LABELS[li]: float(pm[li].mean()) for li in range(3)}
                    pref = min(LABELS, key=lambda l: (ms[l], l))
                    g_vec = pm[0] - pm[2]
                    g_st = h.paired_t_summary(g_vec)
                    g_seeds.append(g_vec)
                    prefs_s.append(pref)
                    per_seed_rows.append({
                        "mode": mode, "seed": s, "rep": rep, "arm": arm,
                        "nmse_N3": ms["N3"], "nmse_N6": ms["N6"], "nmse_N9": ms["N9"],
                        "preferred_label": pref, "G_N3_N9": g_st["mean"],
                        "G_ci_low": g_st["ci_low"], "G_ci_high": g_st["ci_high"], "G_p_t": g_st["p_t"],
                    })
                # Primary inference: average within each of the 13 eval participants across the 3 matched seeds first!
                g_arr = np.stack(g_seeds, axis=0)  # (3, 13)
                g_p_avg = g_arr.mean(axis=0)
                st_avg = h.paired_t_summary(g_p_avg)
                sf_avg = _exact_signflip_p(g_p_avg, signs)
                g_seed_means = g_arr.mean(axis=1)
                pooled_rows.append({
                    "mode": mode, "rep": rep, "arm": arm,
                    "G_3seed_mean": st_avg["mean"], "G_3seed_p_ci_low": st_avg["ci_low"],
                    "G_3seed_p_ci_high": st_avg["ci_high"], "G_3seed_p_t": st_avg["p_t"],
                    "G_3seed_p_signflip": sf_avg,
                    "G_between_seed_sd": float(np.std(g_seed_means, ddof=1)),
                    "G_between_seed_min": float(np.min(g_seed_means)),
                    "G_between_seed_max": float(np.max(g_seed_means)),
                    "prefs_42_1024_3407": "|".join(prefs_s),
                    "all_3_seeds_same_pref": int(len(set(prefs_s)) == 1),
                })

        # Primary comparison: F1 A vs C_rho0.01, and D(F1 vs C1, A vs C_rho0.01)
        ac_seeds = []
        d_seeds = []
        ac_prefs = []
        for s in MASTER_SEEDS:
            f1p = data[(mode, s, "F1")]["pm_nmse"]
            c1p = data[(mode, s, "C1")]["pm_nmse"]
            ac_v = (f1p[a_i, 0] - f1p[a_i, 2]) - (f1p[c_i, 0] - f1p[c_i, 2])
            d_v = ac_v - ((c1p[a_i, 0] - c1p[a_i, 2]) - (c1p[c_i, 0] - c1p[c_i, 2]))
            ac_seeds.append(ac_v)
            d_seeds.append(d_v)
            pA = LABELS[int(np.argmin(f1p[a_i].mean(axis=1)))]
            pC = LABELS[int(np.argmin(f1p[c_i].mean(axis=1)))]
            ac_prefs.append(f"{pA}/{pC}")
        ac_arr = np.stack(ac_seeds, axis=0)
        d_arr = np.stack(d_seeds, axis=0)
        ac_avg_st = h.paired_t_summary(ac_arr.mean(axis=0))
        d_avg_st = h.paired_t_summary(d_arr.mean(axis=0))
        primary_summary[mode] = {
            "F1_A_vs_C_G_diff_per_seed": {str(s): float(ac_arr[i].mean()) for i, s in enumerate(MASTER_SEEDS)},
            "F1_A_vs_C_prefs_per_seed": {str(s): ac_prefs[i] for i, s in enumerate(MASTER_SEEDS)},
            "F1_A_vs_C_3seed_participant_avg": {**ac_avg_st, "p_signflip": _exact_signflip_p(ac_arr.mean(axis=0), signs)},
            "F1_A_vs_C_between_seed_sd": float(np.std(ac_arr.mean(axis=1), ddof=1)),
            "D_F1_C1_AC_per_seed": {str(s): float(d_arr[i].mean()) for i, s in enumerate(MASTER_SEEDS)},
            "D_F1_C1_AC_3seed_participant_avg": {**d_avg_st, "p_signflip": _exact_signflip_p(d_arr.mean(axis=0), signs)},
            "D_F1_C1_AC_between_seed_sd": float(np.std(d_arr.mean(axis=1), ddof=1)),
        }

    # Check CV-invariance of C_rho0.01 and fixed_norm100 under cv_only!
    cv_invar_C = max(
        float(np.max(np.abs(data[("cv_only", s, rep)]["pm_nmse"][c_i] - data[("orig", 0, rep)]["pm_nmse"][c_i])))
        for s in MASTER_SEEDS for rep in REPS_CORE
    )
    cv_invar_F100 = max(
        float(np.max(np.abs(data[("cv_only", s, rep)]["pm_nmse"][3] - data[("orig", 0, rep)]["pm_nmse"][3])))
        for s in MASTER_SEEDS for rep in REPS_CORE
    )

    _write_csv(HERE / "R16CS_PER_SEED_METRICS.csv", per_seed_rows)
    _write_csv(HERE / "R16CS_POOLED_3SEED_SUMMARY.csv", pooled_rows)

    summary = {
        "schema": "icme-r16cs-three-seed-robustness-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": float(time.time() - t0),
        "master_seeds": list(MASTER_SEEDS),
        "new_manifest_sha256_private": manifest_hashes,
        "new_manifest_frame_jaccard_vs_orig": manifest_overlaps,
        "task10_joint_bootstrap_10000": joint_boot,
        "cv_only_invariance_checks": {
            "max_abs_diff_C_rho0.01": cv_invar_C,
            "max_abs_diff_fixed_norm100": cv_invar_F100,
        },
        "primary_comparison_by_mode": primary_summary,
        "run_metadata": run_meta,
    }
    (HERE / "R16CS_SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[r16cs] DONE wall={summary['wall_s']:.1f}s cv_invar=({cv_invar_C:.2e},{cv_invar_F100:.2e}) boot={joint_boot}")
    for m, v in primary_summary.items():
        print(f"  {m:10s}: A-C={v['F1_A_vs_C_3seed_participant_avg']['mean']:+.6f} (p={v['F1_A_vs_C_3seed_participant_avg']['p_t']:.2e}) prefs={v['F1_A_vs_C_prefs_per_seed']} D={v['D_F1_C1_AC_3seed_participant_avg']['mean']:+.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
