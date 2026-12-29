#!/usr/bin/env python3
"""ICME-R20B Task A: 30 predeclared additional F1 Adaptive CV-only seeds.

Historical ds007216 B360 allocations fixed; only inner-CV seed changes.
Uses existing authorized R10/R9B caches read-only; no extraction/downloads/GPU.
"""
from __future__ import annotations

import concurrent.futures
import csv
import itertools
import json
import math
import os
import pathlib
import sys
import time

import numpy as np
from scipy import stats as scipy_stats

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
for _p in (str(WT / "pilot/transfer/icme_r16c_audit"), str(WT / "pilot/transfer/icme_r10")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
R10_PRIV = pathlib.Path(os.environ.get("ICME_R10_PRIVATE_ROOT", str(WT.parent / "runs/icme-r10-internal")))
R9B_PRIV = pathlib.Path(os.environ.get("ICME_R9B_PRIVATE_ROOT", str(WT.parent / "runs/icme-r9b-internal")))
PRIV_OUT = pathlib.Path(os.environ.get("ICME_R20B_PRIVATE_ROOT", str(WT.parent / "runs/icme-r20b-internal")))
os.environ.setdefault("ICME_R10_PRIVATE_ROOT", str(R10_PRIV))
os.environ.setdefault("ICME_R9B_PRIVATE_ROOT", str(R9B_PRIV))

import r10_common as c10  # noqa: E402
import r10_readout_lib as rl  # noqa: E402
import r16c_hardened as h  # noqa: E402

def verify_frozen_manifest() -> dict:
    import hashlib
    path = HERE / "R20B_PROTOCOL_FREEZE_MANIFEST.json"
    if not path.is_file():
        raise RuntimeError("R20B protocol freeze manifest missing")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for rel, info in manifest["frozen_files"].items():
        fp = WT / rel
        actual = hashlib.sha256(fp.read_bytes()).hexdigest()
        if actual != info["sha256"] or fp.stat().st_size != int(info["bytes"]):
            raise RuntimeError(f"frozen file changed after protocol freeze: {rel}")
    return manifest


SEEDS = tuple(range(5001, 5031))  # predeclared 30 independent CV-only seeds
EXISTING_SEEDS = (42, 1024, 3407)
HISTORICAL_SEED = 20261222
LABELS = ("N3", "N6", "N9")
REP = "F1"
N_PART = 13
T_FRAMES = 120
N_ROI = 64
N_ALLOC_PER_LABEL = 120
N3_HIST_MEAN_FROM_R16A = 0.9804734458232929


def _paired_t(x: np.ndarray) -> dict:
    return h.paired_t_summary(np.asarray(x, dtype=np.float64))


def _signflip_p(x: np.ndarray, signs: np.ndarray) -> float:
    obs = abs(float(np.mean(x)))
    if obs == 0.0:
        return 1.0
    means = np.abs(signs @ x) / float(len(x))
    return float(np.mean(means >= obs - 1e-15))


def _eval_seed(seed: int) -> dict:
    """Worker: evaluate one new CV-only seed on fixed historical allocations."""
    t0 = time.time(); c0 = time.process_time()
    meta = c10.load_r9b_metadata()
    targets = rl.load_targets(meta)
    fdict = rl.load_features(R10_PRIV, meta, REP)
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
    orig_plan = rl.build_allocation_plan(meta)
    allocs = orig_plan["allocations"]
    if len(allocs) != 360:
        raise RuntimeError("historical B360 allocation count != 360")

    pm_nmse = np.zeros((3, nP), dtype=np.float64)
    pm_u_nmse = np.zeros((10, 3, nP), dtype=np.float64)
    alpha_rec = np.zeros((3, N_ALLOC_PER_LABEL), dtype=np.float64)
    df_rec = np.zeros((3, N_ALLOC_PER_LABEL), dtype=np.float64)
    lab_counter = {"N3": 0, "N6": 0, "N9": 0}
    u_lab_count = np.zeros((10, 3), dtype=np.int64)
    part_keys = {l: set() for l in LABELS}

    for a in allocs:
        u = int(a["universe"])
        lab = f"N{int(a['n_participants'])}"
        li = LABELS.index(lab)
        li_c = lab_counter[lab]
        lab_counter[lab] += 1
        u_lab_count[u, li] += 1
        V = V_by_u[u]; V2 = V[None, :]
        pids = sorted(a["pids"])
        slot_pi = [pid_to_idx[p] for p in pids]
        offs = [int(a["segments"][p]["offset_in_support"]) for p in pids]
        lens = [int(a["segments"][p]["length"]) for p in pids]
        seg_starts = np.concatenate([[0], np.cumsum(lens)])[:-1]
        X_tr = np.concatenate([F_all[slot_pi[s], offs[s]:offs[s] + lens[s], :] for s in range(len(pids))], axis=0)
        Y_tr = np.concatenate([Y_all[slot_pi[s], offs[s]:offs[s] + lens[s], :] for s in range(len(pids))], axis=0)
        yb = Y_tr.mean(axis=0, keepdims=True)
        folds_raw = h.inner_folds_seeded(pids, universe=u, master_seed=seed)
        part_keys[lab].add(h.canonical_partition_key(folds_raw))
        folds = []
        for f in folds_raw:
            fr = np.concatenate([np.arange(int(seg_starts[s]), int(seg_starts[s] + lens[s]), dtype=np.int64)
                                 for s in sorted(int(x) for x in f["fit_slots"])])
            vr = np.concatenate([np.arange(int(seg_starts[s]), int(seg_starts[s] + lens[s]), dtype=np.int64)
                                 for s in sorted(int(x) for x in f["validation_slots"])])
            folds.append((fr, vr))
        cv = h.ridge_cv_select(X_tr, Y_tr, folds)
        st_out = h.design_svd(X_tr)
        Q_ev = h.eval_Q(st_out, F_ev)
        s_out, U_out = st_out["singular_values"], st_out["U"]
        n_tr = float(st_out["n_train"])
        Uy = U_out.T @ (Y_tr - yb)
        anorm = float(cv["alpha_A"])
        alpha_rec[li, li_c] = anorm
        df_rec[li, li_c] = h.effective_df(s_out, anorm * n_tr)
        pos = s_out > 0.0
        fac = np.zeros_like(s_out)
        fac[pos] = s_out[pos] / (s_out[pos] ** 2 + anorm * n_tr)
        P = ((Q_ev * fac[None, :]) @ Uy + yb).reshape(nP, T_FRAMES, N_ROI)
        nm_p = np.mean(np.mean((Y_ev - P) ** 2, axis=1) / V2, axis=1)
        pm_nmse[li] += nm_p / float(N_ALLOC_PER_LABEL)
        pm_u_nmse[u, li] += nm_p

    for u in range(10):
        for li in range(3):
            pm_u_nmse[u, li, :] /= float(u_lab_count[u, li])
    ckpt_dir = PRIV_OUT / "cv_ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    ckpt_p = ckpt_dir / f"cv_only_seed{seed}_F1.npz"
    if not ckpt_p.exists():
        np.savez_compressed(ckpt_p, pm_nmse=pm_nmse, pm_u_nmse=pm_u_nmse,
                            alpha_A=alpha_rec, df_A=df_rec)
    return {
        "seed": int(seed), "wall_s": float(time.time() - t0), "cpu_s": float(time.process_time() - c0),
        "n_unique_cv_partitions": {l: len(part_keys[l]) for l in LABELS},
        "ckpt": ckpt_p.name,
    }


def _summary_stats(v: np.ndarray) -> dict:
    arr = np.asarray(v, dtype=np.float64)
    return {
        "n": int(len(arr)), "mean": float(arr.mean()),
        "sd_sample": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "median": float(np.median(arr)), "min": float(arr.min()), "max": float(arr.max()),
    }


def _write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8"); return
    keys = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader(); w.writerows(rows)


def main() -> int:
    verify_frozen_manifest()
    t0 = time.time(); main_cpu0 = time.process_time()
    PRIV_OUT.mkdir(parents=True, exist_ok=True, mode=0o700)
    n_workers = int(os.environ.get("R20B_WORKERS", "8"))
    n_workers = max(1, min(8, n_workers))
    meta = c10.load_r9b_metadata()
    orig_plan = rl.build_allocation_plan(meta)
    allocs = orig_plan["allocations"]
    if len(allocs) != 360:
        raise RuntimeError("historical allocation count invalid")
    # Verify historical allocations fixed and seed-independent structure.
    alloc_hash = h.sha256_bytes(json.dumps(allocs, sort_keys=True, separators=(",", ":")).encode())
    print(f"[R20B-A] seeds={len(SEEDS)} workers={n_workers} historical_allocs={len(allocs)}", flush=True)

    run_meta = []
    tasks = list(SEEDS)
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = {ex.submit(_eval_seed, s): s for s in tasks}
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result(); run_meta.append(res)
            print(f"[R20B-A] done seed={res['seed']} wall={res['wall_s']:.1f}s cpu={res['cpu_s']:.1f}s", flush=True)
    run_meta.sort(key=lambda r: r["seed"])

    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=N_PART)), dtype=np.float64)
    per_seed_rows = []
    penalty_rows = []
    all_pm = {}
    alpha_dist = {l: {str(a): 0 for a in c10.ALPHA_GRID_EXTENDED} for l in LABELS}
    df_all = {l: [] for l in LABELS}
    for seed in SEEDS:
        cp = PRIV_OUT / "cv_ckpts" / f"cv_only_seed{seed}_F1.npz"
        with np.load(cp, allow_pickle=False) as z:
            pm = np.asarray(z["pm_nmse"], dtype=np.float64)
            alpha = np.asarray(z["alpha_A"], dtype=np.float64)
            df = np.asarray(z["df_A"], dtype=np.float64)
        all_pm[seed] = pm
        means = pm.mean(axis=1)
        pref = min(LABELS, key=lambda l: (float(means[LABELS.index(l)]), l))
        ordered = sorted((float(means[i]), LABELS[i]) for i in range(3))
        margin = float(ordered[1][0] - ordered[0][0])
        g_p = pm[0] - pm[2]
        g36_p = pm[0] - pm[1]
        g69_p = pm[1] - pm[2]
        st = _paired_t(g_p); sf = _signflip_p(g_p, signs)
        st36 = _paired_t(g36_p); st69 = _paired_t(g69_p)
        row = {
            "seed": seed, "pref": pref,
            "nmse_N3_mean": float(means[0]), "nmse_N6_mean": float(means[1]), "nmse_N9_mean": float(means[2]),
            "preference_margin": margin,
            "G_N3_N9_mean": st["mean"], "G_N3_N9_ci_low": st["ci_low"], "G_N3_N9_ci_high": st["ci_high"],
            "G_N3_N9_p_t": st["p_t"], "G_N3_N9_p_signflip": sf,
            "G_N3_N6_mean": st36["mean"], "G_N6_N9_mean": st69["mean"],
        }
        per_seed_rows.append(row)
        for li, lab in enumerate(LABELS):
            vals = alpha[li].tolist()
            for a in c10.ALPHA_GRID_EXTENDED:
                alpha_dist[lab][str(a)] += int(np.sum(alpha[li] == float(a)))
            df_all[lab].extend(df[li].tolist())
            a_sorted = np.sort(alpha[li])
            penalty_rows.append({
                "seed": seed, "allocation": lab, "n_allocations": int(len(vals)),
                "alpha_min": float(np.min(alpha[li])), "alpha_q25": float(np.percentile(alpha[li], 25)),
                "alpha_median": float(np.median(alpha[li])), "alpha_q75": float(np.percentile(alpha[li], 75)),
                "alpha_max": float(np.max(alpha[li])),
                "alpha_count_1e-7": int(np.sum(alpha[li] == 1e-7)),
                "alpha_count_1e5": int(np.sum(alpha[li] == 1e5)),
                "alpha_mean": float(np.mean(alpha[li])),
                "df_min": float(np.min(df[li])), "df_q25": float(np.percentile(df[li], 25)),
                "df_median": float(np.median(df[li])), "df_q75": float(np.percentile(df[li], 75)),
                "df_max": float(np.max(df[li])), "df_mean": float(np.mean(df[li])),
                "df_sd_sample": float(np.std(df[li], ddof=1)),
            })

    # Aggregate across new 30 seeds
    prefs = [r["pref"] for r in per_seed_rows]
    pref_counts = {l: int(prefs.count(l)) for l in LABELS}
    g_vals = np.array([r["G_N3_N9_mean"] for r in per_seed_rows])
    margins = np.array([r["preference_margin"] for r in per_seed_rows])
    # Participant-level grand average over new seeds (within participant across seeds)
    pm_stack = np.stack([all_pm[s] for s in SEEDS], axis=0)  # (30,3,13)
    pm_grand = pm_stack.mean(axis=0)  # (3,13)
    g_grand_p = pm_grand[0] - pm_grand[2]
    grand_st = _paired_t(g_grand_p); grand_sf = _signflip_p(g_grand_p, signs)
    # N3 invariance diagnostics
    n3_participant = pm_stack[:, 0, :]  # (30,13)
    n3_mean_vals = pm_stack[:, 0, :].mean(axis=1)
    n3_pt_range = float(np.max(n3_participant.max(axis=0) - n3_participant.min(axis=0)))
    n3_mean_range = float(n3_mean_vals.max() - n3_mean_vals.min())
    alpha_n3_all = np.stack([np.load(PRIV_OUT / "cv_ckpts" / f"cv_only_seed{s}_F1.npz")["alpha_A"][0] for s in SEEDS])
    df_n3_all = np.stack([np.load(PRIV_OUT / "cv_ckpts" / f"cv_only_seed{s}_F1.npz")["df_A"][0] for s in SEEDS])
    n3_alpha_range = float(alpha_n3_all.max() - alpha_n3_all.min())
    n3_df_range = float(df_n3_all.max() - df_n3_all.min())
    hist_diff = float(abs(float(n3_mean_vals.mean()) - N3_HIST_MEAN_FROM_R16A))
    n3_pass = (n3_pt_range <= 1e-9 and n3_mean_range <= 1e-9 and n3_alpha_range <= 1e-12 and n3_df_range <= 1e-10 and hist_diff <= 1e-9)

    # Historical and existing CV-only comparison
    hist_rows = [r for r in csv.DictReader((WT / "pilot/transfer/icme_r16a/FIG1_F1_ALLOC_CURVES.csv").open()) if r["mode"] == "orig" and r["arm"] == "A"]
    hist_by_alloc = {r["allocation"]: float(r["nmse_mean"]) for r in hist_rows}
    hist_mean = [hist_by_alloc[l] for l in LABELS]
    hist_pref = min(LABELS, key=lambda l: (hist_mean[LABELS.index(l)], l))
    hist_margin = sorted(hist_mean)[1] - sorted(hist_mean)[0]
    hist_g = hist_mean[0] - hist_mean[2]
    existing_rows = [r for r in csv.DictReader((WT / "pilot/transfer/icme_r16cs/R16CS_PER_SEED_METRICS.csv").open())
                     if r["rep"] == "F1" and r["arm"] == "A" and r["mode"] == "cv_only"]
    existing_summary = []
    for r in existing_rows:
        existing_summary.append({
            "seed": int(r["seed"]), "pref": r["preferred_label"],
            "nmse_N3_mean": float(r["nmse_N3"]), "nmse_N6_mean": float(r["nmse_N6"]),
            "nmse_N9_mean": float(r["nmse_N9"]), "G_N3_N9_mean": float(r["G_N3_N9"]),
        })
    cumulative_prefs = {l: pref_counts[l] + sum(int(r["preferred_label"] == l) for r in existing_rows) for l in LABELS}

    results = {
        "schema": "icme-r20b-cv-sensitivity-v1", "stage": "ICME-R20B-A",
        "seeds": list(SEEDS), "existing_cv_only_seeds": list(EXISTING_SEEDS),
        "historical_seed": HISTORICAL_SEED,
        "historical_comparison": {
            "nmse_means": {"N3": hist_mean[0], "N6": hist_mean[1], "N9": hist_mean[2]},
            "preference": hist_pref, "preference_margin": hist_margin,
            "G_N3_N9_mean": hist_g, "source": "pilot/transfer/icme_r16a/FIG1_F1_ALLOC_CURVES.csv",
        },
        "existing_cv_only_3_seeds": {
            "pref_counts": {l: sum(int(r["preferred_label"] == l) for r in existing_rows) for l in LABELS},
            "per_seed": existing_summary,
        },
        "new_30_seeds": {
            "pref_counts": pref_counts,
            "pref_rates": {l: pref_counts[l] / float(len(SEEDS)) for l in LABELS},
            "G_N3_N9_across_seed_summary": _summary_stats(g_vals),
            "preference_margin_across_seed_summary": _summary_stats(margins),
            "nmse_mean_across_seed_summary": {l: _summary_stats(pm_stack[:, i, :].mean(axis=1)) for i, l in enumerate(LABELS)},
            "participant_grand_mean_G": {**grand_st, "p_signflip": grand_sf,
                                         "sorted_anonymized_participant_values": sorted(float(x) for x in g_grand_p)},
            "per_seed_CI_summary": {
                "n_seeds_G_ci_low_gt_0": int(sum(r["G_N3_N9_ci_low"] > 0 for r in per_seed_rows)),
                "n_seeds_G_ci_high_lt_0": int(sum(r["G_N3_N9_ci_high"] < 0 for r in per_seed_rows)),
                "n_seeds_G_ci_crosses_0": int(sum(r["G_N3_N9_ci_low"] <= 0 <= r["G_N3_N9_ci_high"] for r in per_seed_rows)),
            },
            "n3_invariance": {
                "pass": bool(n3_pass),
                "n3_participant_max_range": n3_pt_range,
                "n3_seed_mean_range": n3_mean_range,
                "n3_alpha_range": n3_alpha_range,
                "n3_df_range": n3_df_range,
                "abs_diff_vs_historical_mean": hist_diff,
                "tolerance": "nmse/df/diff<=1e-9 or 1e-10; alpha exact<=1e-12",
            },
        },
        "cumulative_cv_only_33_seeds": {"pref_counts": cumulative_prefs,
                                         "note": "existing 3 kept separate; cumulative descriptive only, not nested 0/9"},
        "penalty_df_distribution": {
            "alpha_grid": list(c10.ALPHA_GRID_EXTENDED),
            "alpha_counts_all_new_seeds": alpha_dist,
            "df_summary_all_new_seeds": {l: _summary_stats(np.array(df_all[l])) for l in LABELS},
            "alpha_n3_invariant_range": n3_alpha_range,
            "df_n3_invariant_range": n3_df_range,
        },
        "allocation_manifest_sha256_private": alloc_hash,
        "seed_ckpt_metadata": run_meta,
        "resource": {
            "workers": n_workers, "max_workers_cap": 8,
            "wall_s": float(time.time() - t0),
            "worker_cpu_s_sum": float(sum(r["cpu_s"] for r in run_meta)),
            "main_cpu_s": float(time.process_time() - main_cpu0),
            "cpu_core_hours_approx": float((sum(r["cpu_s"] for r in run_meta) + (time.process_time() - main_cpu0)) / 3600.0),
            "gpu_hours": 0.0, "downloads_bytes": 0,
        },
    }
    # Save public outputs atomically.
    tmp = HERE / "R20B_CV_RESULTS.json.tmp"
    tmp.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, HERE / "R20B_CV_RESULTS.json")
    _write_csv(HERE / "R20B_CV_PER_SEED_METRICS.csv", per_seed_rows)
    _write_csv(HERE / "R20B_CV_PENALTY_DF_PER_SEED.csv", penalty_rows)
    print(f"[R20B-A] DONE pref_counts={pref_counts} n3_pass={n3_pass} wall={results['resource']['wall_s']:.1f}s cpu_h={results['resource']['cpu_core_hours_approx']:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
