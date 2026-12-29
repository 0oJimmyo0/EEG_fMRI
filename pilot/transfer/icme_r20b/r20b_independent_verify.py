#!/usr/bin/env python3
"""ICME-R20B independent verification (public-safe outputs + raw private arrays)."""
from __future__ import annotations

import csv
import hashlib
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
for _p in (str(WT / "pilot/transfer/icme_r10"), str(WT / "pilot/transfer/icme_r16c_audit"),
           str(WT / "pilot/transfer/p6/p6b1"), str(WT / "pilot/transfer/p6/p6d")):
    if _p not in sys.path: sys.path.insert(0, _p)

checks: list[dict] = []
def chk(cond: bool, name: str, detail: str = "") -> None:
    checks.append({"name": name, "status": "PASS" if bool(cond) else "FAIL", "detail": str(detail)})

def load_json(path: pathlib.Path):
    return json.loads(path.read_text(encoding="utf-8"))

def read_csv(path: pathlib.Path):
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))

def verify_manifest():
    m = load_json(HERE / "R20B_PROTOCOL_FREEZE_MANIFEST.json")
    ok = True
    for rel, info in m["frozen_files"].items():
        fp = WT / rel; b = fp.read_bytes()
        if hashlib.sha256(b).hexdigest() != info["sha256"] or len(b) != int(info["bytes"]):
            ok = False
    chk(ok, "frozen_protocol_config_scripts_unchanged")
    cfg = load_json(HERE / "R20B_FROZEN_CONFIG.json")
    chk(list(range(5001, 5031)) == cfg["task_a"]["new_seeds"] and len(cfg["task_a"]["new_seeds"]) == 30,
        "config_30_predeclared_seeds")
    return cfg

def paired_ci(x, signs):
    arr = np.asarray(x, dtype=np.float64); n = len(arr)
    mean = float(arr.mean()); sd = float(arr.std(ddof=1)); se = sd / math.sqrt(n)
    tc = float(scipy_stats.t.ppf(0.975, df=n - 1))
    lo, hi = mean - tc * se, mean + tc * se
    p = float(2.0 * scipy_stats.t.sf(abs(mean / se), df=n - 1)) if se > 0 else (1.0 if mean == 0 else 0.0)
    obs = abs(mean)
    sf = float(np.mean(np.abs(signs @ arr) / n >= obs - 1e-15)) if obs > 0 else 1.0
    return {"mean": mean, "sd": sd, "se": se, "lo": lo, "hi": hi, "p_t": p, "p_sf": sf}

def independent_n3_seed5001_check(priv_root: pathlib.Path):
    """Independent algebra replay for first allocation per label, seed 5001."""
    import r10_common as c10, r10_readout_lib as rl
    meta = c10.load_r9b_metadata()
    targets = rl.load_targets(meta)
    fdict = rl.load_features(pathlib.Path(os.environ.get("ICME_R10_PRIVATE_ROOT", str(WT.parent / "runs/icme-r10-internal"))), meta, "F1")
    pids_sorted = sorted(meta["alias_by_pid"]); pid_to_idx = {p: i for i, p in enumerate(pids_sorted)}
    eval_pids = sorted(meta["eval_pids"]); eval_idx = np.array([pid_to_idx[p] for p in eval_pids], dtype=np.int64)
    Y_all = np.stack([targets[p] for p in pids_sorted], axis=0).astype(np.float64)
    F_all = np.stack([np.asarray(fdict[p], dtype=np.float64) for p in pids_sorted], axis=0)
    F_ev = F_all[eval_idx].reshape(len(eval_pids) * 120, -1)
    Y_ev = Y_all[eval_idx]
    allocs = rl.build_allocation_plan(meta)["allocations"]
    # first allocation per label in manifest order (same order production loop)
    first_idx = {}
    for i, a in enumerate(allocs):
        lab = f"N{int(a['n_participants'])}"
        if lab not in first_idx: first_idx[lab] = i
    V_by_u = {}
    for ud in meta["b360"]["universes"]:
        u = int(ud["universe"]); V_by_u[u] = rl.common_reference_variance(targets, sorted(ud["point_to_participant"].values()))
    grid = list(c10.ALPHA_GRID_EXTENDED)
    with np.load(priv_root / "cv_ckpts/cv_only_seed5001_F1.npz", allow_pickle=False) as z:
        alpha_stored = z["alpha_A"]; df_stored = z["df_A"]
    m = meta["b360"]["universes"][0]["universe"] if False else None
    for li, lab in enumerate(("N3", "N6", "N9")):
        a = allocs[first_idx[lab]]; u = int(a["universe"])
        pids = sorted(a["pids"]); slot_pi = [pid_to_idx[p] for p in pids]
        offs = [int(a["segments"][p]["offset_in_support"]) for p in pids]
        lens = [int(a["segments"][p]["length"]) for p in pids]
        X = np.concatenate([F_all[slot_pi[s], offs[s]:offs[s]+lens[s], :] for s in range(len(pids))], axis=0)
        Y = np.concatenate([Y_all[slot_pi[s], offs[s]:offs[s]+lens[s], :] for s in range(len(pids))], axis=0)
        # independent deterministic fold RNG (same published derivation contract)
        payload = "|".join(["icme-r16c-v1", "5001", "inner3", str(u), "|".join(pids)])
        s64 = int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big")
        rng = np.random.default_rng(np.random.SeedSequence(s64))
        perm = [int(x) for x in rng.permutation(np.arange(len(pids)))]
        chunk = len(pids) // 3
        fold_scores = np.zeros((3, len(grid)))
        seg_starts = np.concatenate([[0], np.cumsum(lens)])[:-1]
        for fi in range(3):
            val_slots = sorted(perm[fi*chunk:(fi+1)*chunk])
            fit_slots = sorted(set(range(len(pids))) - set(val_slots))
            fr = np.concatenate([np.arange(int(seg_starts[s]), int(seg_starts[s]+lens[s])) for s in fit_slots])
            vr = np.concatenate([np.arange(int(seg_starts[s]), int(seg_starts[s]+lens[s])) for s in val_slots])
            Xf, Yf = X[fr], Y[fr]; Xv, Yv = X[vr], Y[vr]
            mf = Xf.mean(axis=0); sf = Xf.std(axis=0, ddof=0); sf[sf <= 0] = 1.0
            Zf = (Xf - mf) / sf; dm = Zf.mean(axis=0); Zc = Zf - dm
            U, ss, Vt = np.linalg.svd(Zc, full_matrices=False)
            Qv = ((Xv - mf) / sf - dm) @ Vt.T
            n_f = float(len(fr)); var_in = Yf.var(axis=0, ddof=0)
            Uy = U.T @ (Yf - Yf.mean(axis=0, keepdims=True))
            pos = ss > 0
            for gi, anorm in enumerate(grid):
                lam = float(anorm) * n_f
                fac = np.zeros_like(ss); fac[pos] = ss[pos] / (ss[pos]**2 + lam)
                P = ((Qv * fac[None, :]) @ Uy + Yf.mean(axis=0, keepdims=True))
                fold_scores[fi, gi] = float(np.mean(np.mean((Yv - P)**2, axis=0) / var_in))
        idx = int(np.argmin(fold_scores.mean(axis=0))); alpha_ref = float(grid[idx])
        Z = (X - X.mean(axis=0)) / np.where(X.std(axis=0, ddof=0) > 0, X.std(axis=0, ddof=0), 1.0)
        Zc = Z - Z.mean(axis=0); ss = np.linalg.svd(Zc, compute_uv=False)
        lam = alpha_ref * float(len(X)); df_ref = float(np.sum((ss**2) / (ss**2 + lam)))
        chk(abs(alpha_ref - float(alpha_stored[li, 0])) <= 1e-12 and abs(df_ref - float(df_stored[li, 0])) <= 1e-10,
            f"independent_replay_seed5001_{lab}_alpha_df", f"alpha={alpha_ref} vs {alpha_stored[li,0]}, dfdiff={abs(df_ref-df_stored[li,0]):.2e}")
    return True

def verify_a(priv_root: pathlib.Path, cfg: dict):
    seeds = cfg["task_a"]["new_seeds"]
    ck = []
    for s in seeds:
        cp = priv_root / "cv_ckpts" / f"cv_only_seed{s}_F1.npz"
        if not cp.is_file(): chk(False, f"ckpt_seed{s}_exists"); continue
        with np.load(cp, allow_pickle=False) as z:
            pm = np.asarray(z["pm_nmse"]); aa = np.asarray(z["alpha_A"]); df = np.asarray(z["df_A"])
        chk(pm.shape == (3, 13) and aa.shape == (3, 120) and df.shape == (3, 120) and
            np.isfinite(pm).all() and np.isfinite(aa).all() and np.isfinite(df).all(), f"ckpt_seed{s}_shape_finite")
        ck.append((s, pm, aa, df))
    chk(len(ck) == 30, "ckpt_30_complete")
    per = read_csv(HERE / "R20B_CV_PER_SEED_METRICS.csv")
    pen = read_csv(HERE / "R20B_CV_PENALTY_DF_PER_SEED.csv")
    repair = load_json(HERE / "R20B_CV_N3_INVARIANCE_REPAIR.json")
    chk(hashlib.sha256((HERE / "R20B_CV_RESULTS.json").read_bytes()).hexdigest() == repair["v1_sha256"],
        "cv_v1_preserved_byte_identical_for_additive_repair")
    res = load_json(HERE / "R20B_CV_RESULTS_V2.json")
    chk([int(r["seed"]) for r in per] == seeds and len(per) == 30, "cv_per_seed_csv_30_seeds")
    chk(len(pen) == 90, "cv_penalty_df_csv_90_rows")
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=13)), dtype=np.float64)
    max_mean_diff = 0.0; max_ci_diff = 0.0; max_margin_diff = 0.0
    prefs = []
    pm_stack = np.stack([x[1] for x in ck], axis=0)
    alpha_stack = np.stack([x[2] for x in ck], axis=0)
    df_stack = np.stack([x[3] for x in ck], axis=0)
    for i, (s, pm, aa, df) in enumerate(ck):
        means = pm.mean(axis=1); pref = min(("N3", "N6", "N9"), key=lambda l: (float(means[("N3","N6","N9").index(l)]), l))
        prefs.append(pref); ordered = sorted(float(x) for x in means); margin = ordered[1]-ordered[0]
        g = pm[0] - pm[2]; st = paired_ci(g, signs)
        row = per[i]
        max_mean_diff = max(max_mean_diff, abs(float(row["nmse_N3_mean"]) - float(means[0])),
                            abs(float(row["nmse_N6_mean"]) - float(means[1])),
                            abs(float(row["nmse_N9_mean"]) - float(means[2])),
                            abs(float(row["G_N3_N9_mean"]) - st["mean"]))
        max_ci_diff = max(max_ci_diff, abs(float(row["G_N3_N9_ci_low"]) - st["lo"]),
                          abs(float(row["G_N3_N9_ci_high"]) - st["hi"]),
                          abs(float(row["G_N3_N9_p_t"]) - st["p_t"]),
                          abs(float(row["G_N3_N9_p_signflip"]) - st["p_sf"]))
        max_margin_diff = max(max_margin_diff, abs(float(row["preference_margin"]) - margin))
        chk(row["pref"] == pref, f"seed{s}_pref_recompute")
    chk(max_mean_diff <= 1e-10 and max_ci_diff <= 1e-9 and max_margin_diff <= 1e-10, "cv_per_seed_recompute_match",
        f"{max_mean_diff:.2e}/{max_ci_diff:.2e}/{max_margin_diff:.2e}")
    pref_counts = {l: prefs.count(l) for l in ("N3", "N6", "N9")}
    chk(pref_counts == res["new_30_seeds"]["pref_counts"], "cv_pref_counts_match", str(pref_counts))
    # penalty/df rows
    pen_ok = True
    for i, (s, pm, aa, df) in enumerate(ck):
        for li, lab in enumerate(("N3", "N6", "N9")):
            row = next(r for r in pen if int(r["seed"]) == s and r["allocation"] == lab)
            if abs(float(row["alpha_median"]) - float(np.median(aa[li]))) > 1e-12 or \
               abs(float(row["df_mean"]) - float(np.mean(df[li]))) > 1e-10 or \
               int(row["alpha_count_1e5"]) != int(np.sum(aa[li] == 1e5)):
                pen_ok = False
    chk(pen_ok, "cv_penalty_df_recompute_match")
    # N3 invariance per matched allocation index / participant across seeds
    n3_pt = pm_stack[:, 0, :]
    n3_pt_range = float(np.max(n3_pt.max(axis=0) - n3_pt.min(axis=0)))
    n3_alpha_range = float(np.max(alpha_stack[:, 0, :].max(axis=0) - alpha_stack[:, 0, :].min(axis=0)))
    n3_df_range = float(np.max(df_stack[:, 0, :].max(axis=0) - df_stack[:, 0, :].min(axis=0)))
    n3_mean = float(n3_pt.mean())
    chk(n3_pt_range <= 1e-9 and n3_alpha_range <= 1e-12 and n3_df_range <= 1e-10 and abs(n3_mean - 0.9804734458232929) <= 1e-9,
        "n3_invariance_independent_check", f"pt_range={n3_pt_range:.2e},alpha={n3_alpha_range:.2e},df={n3_df_range:.2e},mean_diff={abs(n3_mean-0.9804734458232929):.2e}")
    n3v2 = res["new_30_seeds"]["n3_invariance"]
    chk(n3v2["pass"] is True and n3v2["n3_alpha_per_allocation_max_seed_range"] == 0.0 and
        n3v2["n3_df_per_allocation_max_seed_range"] == 0.0 and n3v2["n3_participant_max_range"] == 0.0,
        "n3_invariance_reported_pass_v2")
    # existing/historical comparison preservation
    import r10_common as c10
    existing = [r for r in read_csv(WT / "pilot/transfer/icme_r16cs/R16CS_PER_SEED_METRICS.csv")
                if r["rep"] == "F1" and r["arm"] == "A" and r["mode"] == "cv_only"]
    hist_rows = [r for r in read_csv(WT / "pilot/transfer/icme_r16a/FIG1_F1_ALLOC_CURVES.csv") if r["mode"] == "orig" and r["arm"] == "A"]
    chk(len(existing) == 3 and res["existing_cv_only_3_seeds"]["pref_counts"] == {l: sum(int(r["preferred_label"] == l) for r in existing) for l in ("N3","N6","N9")},
        "existing_cv_only_3_kept_separate")
    chk(len(hist_rows) == 3 and abs(res["historical_comparison"]["nmse_means"]["N9"] - float(next(r["nmse_mean"] for r in hist_rows if r["allocation"] == "N9"))) < 1e-12,
        "historical_comparison_preserved")
    cpu_a = float(res["resource"]["cpu_core_hours_approx"])
    chk(cpu_a <= 4.0, "task_a_cpu_le_4_coreh", cpu_a)
    chk(res["resource"]["gpu_hours"] == 0 and res["resource"]["downloads_bytes"] == 0 and int(res["resource"]["workers"]) <= 8,
        "task_a_zero_gpu_download_workers_le_8")
    independent_n3_seed5001_check(priv_root)
    return res

def independent_baselines(priv_root: pathlib.Path):
    import p6b1_full_common as b1c, p6b1_targets as b1t
    root = pathlib.Path(os.environ.get("P6B1_PRIVATE_ROOT", str(WT.parent / "runs/p6b1-full")))
    pre = b1c.load_full_predeclaration(root); rb = b1c.verify_full_role_binding(pre)
    manifest = load_json(b1c.MANIFEST_PATH); allocs = manifest["allocations"]
    data_root = pathlib.Path(os.environ["NEUROBOLT_DATA"])
    target_role = {"target_scan_ids": rb["allowlist_scans"], "split": rb["split"], "release_metadata": rb["release_metadata"]}
    targets = {}
    for alias in rb["all_scan_aliases"]:
        rec = b1t.load_training_target_support(pre, role_binding=target_role, scan_id=rb["scan_alias_to_id"][alias], timing=None, data_root=data_root)
        targets[alias] = np.asarray(rec["support_target"], dtype=np.float64)
    ref_var = {}
    for u in range(4):
        fit_scans = rb["folds_by_universe"][str(u)]["fit_scans"]
        ref_var[u] = np.concatenate([targets[a] for a in fit_scans], axis=0).var(axis=0, ddof=0)
    p_alias = sorted(rb["participant_alias_to_id"].keys()); p_index = {pa: i for i, pa in enumerate(p_alias)}
    held_by_u = {}
    for u in range(4):
        hs = list(rb["folds_by_universe"][str(u)]["held_scans"]); hp = list(rb["folds_by_universe"][str(u)]["held_participants"])
        held_by_u[u] = {pa: [sa for sa in hs if rb["scan_alias_to_participant_alias"][sa] == pa] for pa in hp}
    base_zero = {(b, n): np.full((12, 12), np.nan) for b in (360,720,1440) for n in (3,6,9)}
    base_tm = {(b, n): np.full((12, 12), np.nan) for b in (360,720,1440) for n in (3,6,9)}
    for alloc in allocs:
        u = int(alloc["universe"]); b = int(alloc["budget"]); n = int(alloc["n_participants"]); d = int(alloc["draw"])
        slot_info = {int(x["slot"]): x for x in rb["slot_by_universe"][str(u)]}
        segs = []
        for seg in alloc["slot_segments"]:
            alias = str(slot_info[int(seg["slot"])]["fit_scan_alias"])
            st, en = int(seg["start"]), int(seg["end_exclusive"])
            segs.append(targets[alias][st:en])
        ybar = np.concatenate(segs, axis=0).mean(axis=0); V = ref_var[u]
        for pa, scans in held_by_u[u].items():
            pidx = p_index[pa]
            base_zero[(b,n)][d,pidx] = float(np.mean([np.mean(np.mean(targets[sa]**2, axis=0)/V) for sa in scans]))
            base_tm[(b,n)][d,pidx] = float(np.mean([np.mean(np.mean((targets[sa]-ybar)**2, axis=0)/V) for sa in scans]))
    return base_zero, base_tm, rb

def verify_b(priv_root: pathlib.Path, cfg: dict):
    res = load_json(HERE / "R20B_P6_RESCORE_RESULTS.json")
    conds = read_csv(HERE / "R20B_P6_USEFULNESS_CONDITIONS.csv")
    prefs = read_csv(HERE / "R20B_P6_PREFERENCES.csv")
    revs = read_csv(HERE / "R20B_P6_REVERSALS_REGRET.csv")
    chk(len(conds) == 556 and len([r for r in conds if r["duplicate_of_p6b1"] == "False"]) == 540,
        "p6_556_condition_rows_540_unique")
    chk(len(prefs) > 0 and len(revs) > 0, "p6_preferences_reversals_nonempty")
    b1 = load_json(pathlib.Path(os.environ.get("P6B1_PRIVATE_ROOT", str(WT.parent / "runs/p6b1-full"))) / "full/results/scoring_results_private.json")
    c = load_json(pathlib.Path(os.environ.get("P6C_PRIVATE_ROOT", str(WT.parent / "runs/p6c-discovery"))) / "results/scoring_results_private.json")
    d = load_json(pathlib.Path(os.environ.get("P6DA_PRIVATE_ROOT", str(WT.parent / "runs/p6d-discovery"))) / "results/task2_interventions_private.json")
    chk((len(b1["group_keys"]), len(c["group_keys"]), len(d["group_keys"])) == (432, 96, 28), "p6_stored_group_key_counts")
    pck = np.load(priv_root / "p6_rescore_arrays_private.npz", allow_pickle=False)
    # compare private arrays to stored P6 scoring arrays
    ok_par = True; max_par = 0.0
    checks_npz = [
        ("P6B1", pathlib.Path(os.environ.get("P6B1_PRIVATE_ROOT", str(WT.parent / "runs/p6b1-full"))) / "full/results/scoring_arrays_private.npz", "b1"),
        ("P6C", pathlib.Path(os.environ.get("P6C_PRIVATE_ROOT", str(WT.parent / "runs/p6c-discovery"))) / "results/scoring_arrays_private.npz", "c"),
        ("P6D", pathlib.Path(os.environ.get("P6DA_PRIVATE_ROOT", str(WT.parent / "runs/p6d-discovery"))) / "results/task2_scoring_arrays_private.npz", "d"),
    ]
    for src, pth, pre in checks_npz:
        with np.load(pth, allow_pickle=False) as z:
            for m, key in (("common_reference_nmse", "nmse"), ("pearson_r", "r"), ("r2_eval", "r2")):
                a = pck[f"{pre}_{key}"]; b = z[m]
                if a.shape != b.shape or not np.allclose(a, b, atol=1e-8, rtol=1e-8):
                    ok_par = False
                max_par = max(max_par, float(np.max(np.abs(a - b))))
    chk(ok_par, "private_arrays_match_stored_p6_scoring_arrays", f"max={max_par:.2e}")
    # independent baselines and gate recomputation
    base_zero, base_tm, rb = independent_baselines(priv_root)
    chk(len(rb["folds_by_universe"]) == 4 and all(len(v["held_participants"]) == 3 and len(v["fit_participants"]) == 9 for v in rb["folds_by_universe"].values()),
        "independent_fold_structure_4x9_fit_3_held")
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=12)), dtype=np.float64)
    bkeys = [(str(k["group"]), str(k["variant"]), str(k["arm"]), k.get("pca_rank"), int(k["budget"]), int(k["n_participants"])) for k in b1["group_keys"]]
    ckeys = [(str(k["group"]), str(k["variant"]), str(k["arm"]), k.get("pca_rank"), int(k["budget"]), int(k["n_participants"])) for k in c["group_keys"]]
    dkeys = [(str(k["group"]), str(k["variant"]), str(k["arm"]), k.get("pca_rank"), int(k["budget"]), int(k["n_participants"])) for k in d["group_keys"]]
    key_maps = {"P6B1": {}, "P6C": {}, "P6D": {}}
    for src, keys in (("P6B1", bkeys), ("P6C", ckeys), ("P6D", dkeys)):
        for i, k in enumerate(keys):
            key_maps[src][f"{k[0]}|{k[1]}|{k[2]}|{k[3] if k[3] is not None else 'None'}|B{k[4]}|N{k[5]}"] = i
    max_gate_diff = 0.0; gate_mismatch = 0; pref_diff = 0
    # recompute per-condition gate from private arrays and independent baselines
    for r in conds:
        src = r["source"]; local_idx = key_maps[src][r["condition_key"]]
        pre = {"P6B1": "b1", "P6C": "c", "P6D": "d"}[src]
        nmse = pck[f"{pre}_nmse"][local_idx]; rmat = pck[f"{pre}_r"][local_idx]; r2 = pck[f"{pre}_r2"][local_idx]
        model_p = nmse.mean(axis=0); r_p = rmat.mean(axis=0); r2_p = r2.mean(axis=0)
        b = int(r["budget"]); n = int(r["n_participants"])
        bz = base_zero[(b,n)].mean(axis=0); bt = base_tm[(b,n)].mean(axis=0)
        gz = paired_ci(bz - model_p, signs); gt = paired_ci(bt - model_p, signs)
        useful = bool(gz["lo"] > 0 and gt["lo"] > 0 and float(r_p.mean()) > 0 and float(r2_p.mean()) > 0)
        max_gate_diff = max(max_gate_diff, abs(gz["mean"] - float(r["gain_zero_mean"])),
                            abs(gt["mean"] - float(r["gain_tm_mean"])),
                            abs(gz["lo"] - float(r["gain_zero_ci95_low"])),
                            abs(gt["lo"] - float(r["gain_tm_ci95_low"])),
                            abs(float(rmat.mean()) - float(r["pearson_r_mean"])),
                            abs(float(r2.mean()) - float(r["r2_eval_mean"])))
        if useful != (r["useful"] == "True"):
            gate_mismatch += 1
        r["_useful_recomp"] = useful
        r["_gz_recomp"] = gz; r["_gt_recomp"] = gt
    chk(max_gate_diff <= 1e-9 and gate_mismatch == 0, "p6_gate_baselines_independent_recompute",
        f"maxdiff={max_gate_diff:.2e},mismatch={gate_mismatch}")
    chk(int(res["gate_overall"]["n_useful"]) == sum(1 for r in conds if r["useful"] == "True"), "p6_gate_overall_count_match")
    # recompute preferences
    traj = {}
    for r in conds:
        tk = (r["source"], r["group"], r["variant"], r["arm"], r["pca_rank"], r["budget"])
        traj.setdefault(tk, []).append(r)
    pref_ok = True
    recomputed_prefs = {}
    for pr in prefs:
        key = (pr["source"], pr["group"], pr["variant"], pr["arm"], pr["pca_rank"], pr["budget"])
        rows = traj[key]
        by_n = {int(x["n_participants"]): float(x["nmse_mean"]) for x in rows}
        ns = sorted(by_n); pref = min(ns, key=lambda n: (by_n[n], n))
        if pref != int(pr["preferred_N"]): pref_ok = False
        recomputed_prefs[key] = {"pref": pref, "by_n": by_n, "all_useful": all(x["useful"] == "True" for x in rows)}
    chk(pref_ok and len(prefs) == len(recomputed_prefs), "p6_preferences_recompute_match")
    # recompute reversals/regret
    rev_ok = True; strict_count = 0; useful_strict = 0; max_reg = 0.0
    for rv in revs:
        src = rv["source"]; group = rv["group"]; variant = rv["variant"]; pca = rv["pca_rank"]; budget = rv["budget"]
        A = recomputed_prefs[(src, group, variant, rv["arm_a"], pca, budget)]
        B = recomputed_prefs[(src, group, variant, rv["arm_b"], pca, budget)]
        G_a = A["by_n"][3] - A["by_n"][9]; G_b = B["by_n"][3] - B["by_n"][9]
        strict = bool(G_a * G_b < 0 and A["pref"] != B["pref"])
        is_useful_strict = strict and A["all_useful"] and B["all_useful"]
        reg_ab = (B["by_n"][A["pref"]] - B["by_n"][B["pref"]]) / B["by_n"][B["pref"]]
        reg_ba = (A["by_n"][B["pref"]] - A["by_n"][A["pref"]]) / A["by_n"][A["pref"]]
        if abs(G_a - float(rv["G_a"])) > 1e-10 or abs(G_b - float(rv["G_b"])) > 1e-10 or strict != (rv["strict_reversal"] == "True") or is_useful_strict != (rv["useful_strict_reversal"] == "True") or abs(reg_ab - float(rv["regret_a_to_b_rel"])) > 1e-9:
            rev_ok = False
        strict_count += int(strict); useful_strict += int(is_useful_strict); max_reg = max(max_reg, reg_ab, reg_ba)
    chk(rev_ok, "p6_reversals_regret_recompute_match")
    chk(int(res["reversals_regret"]["summary"]["n_strict_reversals"]) == strict_count and
        int(res["reversals_regret"]["summary"]["n_useful_strict_reversals"]) == useful_strict and
        abs(float(res["reversals_regret"]["summary"]["max_rel_regret_all_pairs"]) - max_reg) <= 1e-9,
        "p6_reversal_summary_match", f"strict={strict_count},useful={useful_strict}")
    chk(res["prediction_artifact_parity"]["P6B1"]["pass_atol1e-8_rtol1e-8"] is True and
        res["prediction_artifact_parity"]["P6C"]["pass_atol1e-8_rtol1e-8"] is True and
        res["prediction_artifact_parity"]["P6D"]["pass_atol1e-8_rtol1e-8"] is True,
        "p6_reported_parity_pass")
    chk(float(res["resource"]["cpu_core_hours_approx"]) <= 4.0 and res["resource"]["gpu_hours"] == 0 and res["resource"]["downloads_bytes"] == 0,
        "task_b_cpu_gpu_download_caps")
    chk(res["comparability"]["retrospective_discovery_only"] is True and res["comparability"]["external_validation"] is False,
        "p6_comparability_disclosure")
    return res

def main():
    t0 = time.time(); cpu0 = time.process_time()
    priv_root = pathlib.Path(os.environ.get("ICME_R20B_PRIVATE_ROOT", str(WT.parent / "runs/icme-r20b-internal")))
    cfg = verify_manifest()
    a = verify_a(priv_root, cfg)
    b = verify_b(priv_root, cfg)
    # public-safety scan of committed public R20B outputs/scripts/protocol
    bad = []
    import re
    pat = re.compile(r"/" + "panfs/|/" + "home/|sub\d+-scan\d+|\bpassword\b|\bsecret\b|BEGIN [A-Z ]*PRIVATE KEY")
    for p in sorted(HERE.rglob("*")):
        if not p.is_file() or p.suffix not in (".json", ".csv", ".md", ".py", ".txt"): continue
        if p.name == "R20B_INDEPENDENT_VERIFICATION_RECEIPT.json": continue
        txt = p.read_text(errors="ignore")
        if pat.search(txt):
            bad.append(p.name)
    chk(not bad, "public_safety_scan_no_private_paths_ids_secrets", str(bad))
    # Combined production resource cap (verifier CPU included in receipt below)
    prod_cpu = float(a["resource"]["cpu_core_hours_approx"]) + float(b["resource"]["cpu_core_hours_approx"])
    ver_cpu = float((time.process_time() - cpu0) / 3600.0)
    chk(prod_cpu + ver_cpu <= 4.0, "combined_r20b_cpu_le_4_coreh", f"prod={prod_cpu:.4f},ver={ver_cpu:.4f}")
    passed = sum(c["status"] == "PASS" for c in checks)
    failed = [c for c in checks if c["status"] != "PASS"]
    receipt = {
        "schema": "icme-r20b-independent-verification-v1",
        "status": "PASS" if not failed else "FAIL",
        "n_checks": len(checks), "n_pass": passed, "n_fail": len(failed),
        "checks": checks,
        "resource": {
            "production_task_a_cpu_core_hours_approx": float(a["resource"]["cpu_core_hours_approx"]),
            "production_task_b_cpu_core_hours_approx": float(b["resource"]["cpu_core_hours_approx"]),
            "verifier_cpu_core_hours_approx": ver_cpu,
            "combined_cpu_core_hours_approx": prod_cpu + ver_cpu,
            "gpu_hours": 0.0, "downloads_bytes": 0,
        },
    }
    out = HERE / "R20B_INDEPENDENT_VERIFICATION_RECEIPT.json"
    out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"RESULT: {passed}/{len(checks)} PASS, {len(failed)} FAIL")
    for c in failed: print(" FAIL:", c["name"], c["detail"])
    return 0 if not failed else 1

if __name__ == "__main__":
    raise SystemExit(main())
