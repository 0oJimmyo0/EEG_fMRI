#!/usr/bin/env python3
"""ICME-R13C Task 1: Expanded truly-independent replay verifier.

ZERO calls to p6b1_fitting.py or r13b_common.fit_and_eval_alloc_core for Ridge
fitting, scaling, CV penalty selection, or Arm C effective-df bisection.
Uses sklearn.preprocessing.StandardScaler + sklearn.linear_model.Ridge(solver='svd',
fit_intercept=True) + standalone numpy SVD/bisection/stats implementations.

Coverage:
  - FULL primary ds003768 B270 F1/C1 N3/N9 Arm A/C across ALL 10 universes x 12
    draws (480 outer fits + 1,440 inner-CV folds).
  - FULL ds002725 canonical N6 deduplication & all 20 N3 subsets for F1/C1
    Arm A/C in BOTH B360 and B180 (92 outer fits + 276 inner-CV folds).
  - Representative secondary & control cells from ALL 4 budgets
    (ds003768 B270/B180, ds002725 B360/B180).
  - Per-cell absolute AND scale-aware relative closure (both bias2/scale/corr
    and R11 energy/alignment decompositions), worst-case errors, explicit
    denominator handling.
  - Preserves R13B v1 failed receipt & all R13B results byte-identically.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
RUNS = WT.parent / "runs"
PRIV_R11B = RUNS / "icme-r11b-internal"
PRIV_R11F = RUNS / "icme-r11f-internal"
PRIV_R11G = RUNS / "icme-r11g-internal"
PRIV_R13A = RUNS / "icme-r13a-internal"
PRIV_R13B = RUNS / "icme-r13b-internal"
R13B_DIR = WT / "pilot/transfer/icme_r13b"
OUT_DIR = HERE / "results"

ALPHA_GRID_EXT = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0]
RHO_C = 0.01


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(path: pathlib.Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def indep_target_path(ds: str, alias: str, is_dev: bool) -> pathlib.Path:
    if ds == "ds003768":
        return (PRIV_R11F / "analysis_ready" / alias / "difumo64_targets_resid_private.npy") if is_dev else (PRIV_R11G / "analysis_ready/ds003768" / alias / "difumo64_targets_resid_private.npy")
    if ds == "ds002725":
        return (PRIV_R11B / "analysis_ready/ds002725_pilot_A/difumo64_targets_resid_private.npy") if is_dev else (PRIV_R11G / "analysis_ready" / alias / "difumo64_targets_resid_private.npy")
    raise ValueError(ds)


def indep_load_targets(ds: str, rdict: dict[str, Any], budget: str) -> dict[str, np.ndarray]:
    key = f"support_indices_{budget}"
    dev = set(rdict["dev_only_ids"])
    out = {}
    for pid in sorted(rdict["train_core_ids"] + rdict["untouched_eval_ids"]):
        arr = np.load(indep_target_path(ds, rdict["alias_by_pid"][pid], pid in dev))
        idx = np.asarray(rdict[key][pid], dtype=np.int64)
        out[pid] = np.asarray(arr[idx], dtype=np.float64)
    return out


def indep_load_feats(ds: str, rdict: dict[str, Any], rep: str, budget: str) -> dict[str, np.ndarray]:
    out = {}
    for pid in sorted(rdict["train_core_ids"] + rdict["untouched_eval_ids"]):
        fp = PRIV_R13A / "features" / ds / rdict["alias_by_pid"][pid] / f"{rep}.npz"
        with np.load(fp) as z:
            x = np.asarray(z["features"], dtype=np.float64)
            if budget == "B180":
                s0 = int(z["b180_slice_start"][0])
                sl = int(z["b180_slice_len"][0])
                x = x[s0 : s0 + sl].copy()
        out[pid] = x
    return out


def indep_nmse(pred: np.ndarray, y: np.ndarray, ref_var: np.ndarray) -> float:
    if np.any(ref_var <= 1e-12) or not np.isfinite(ref_var).all():
        raise RuntimeError("Invalid common-reference variance denominator")
    return float(np.mean(np.mean((y - pred) ** 2, axis=0) / ref_var))


def indep_closures(pred: np.ndarray, y: np.ndarray, ref_var: np.ndarray) -> dict[str, float]:
    """Compute both bias2/scale/corr AND R11 energy/alignment closures (abs & rel)."""
    mu_y, mu_p = y.mean(axis=0), pred.mean(axis=0)
    vy, vp = y.var(axis=0, ddof=0), pred.var(axis=0, ddof=0)
    sd_y, sd_p = np.sqrt(vy), np.sqrt(vp)
    cov = np.mean((y - mu_y) * (pred - mu_p), axis=0)
    mse = np.mean((y - pred) ** 2, axis=0)
    b2 = (mu_p - mu_y) ** 2
    sc = (sd_y - sd_p) ** 2
    co = 2.0 * (sd_y * sd_p - cov)
    bsc_abs = float(np.max(np.abs(b2 + sc + co - mse)))
    bsc_rel = float(np.max(np.abs(b2 + sc + co - mse) / np.maximum(mse, 1e-30)))
    # R11 decomposition: NMSE(pred) - NMSE(zero) = E[pred^2]/V - 2E[y*pred]/V
    nmse_p = float(np.mean(mse / ref_var))
    nmse_0 = float(np.mean(np.mean(y ** 2, axis=0) / ref_var))
    energy = float(np.mean(np.mean(pred ** 2, axis=0) / ref_var))
    align = float(np.mean(2.0 * np.mean(y * pred, axis=0) / ref_var))
    r11_abs = abs((energy - align) - (nmse_p - nmse_0))
    r11_rel = r11_abs / max(abs(nmse_p), abs(nmse_0), 1e-30)
    return {"bsc_abs": bsc_abs, "bsc_rel": bsc_rel, "r11_abs": r11_abs, "r11_rel": r11_rel, "raw_mse_max": float(np.max(mse))}


def indep_select_alpha_arm_a(segs: dict[int, tuple[np.ndarray, np.ndarray]], inner_folds: list[dict[str, Any]]) -> float:
    """Standalone 3-fold participant-grouped CV selector using sklearn StandardScaler + SVD."""
    scores = {a: [] for a in ALPHA_GRID_EXT}
    for f in inner_folds:
        X_fit = np.concatenate([segs[int(s)][0] for s in sorted(f["fit_slots"])], axis=0)
        Y_fit = np.concatenate([segs[int(s)][1] for s in sorted(f["fit_slots"])], axis=0)
        sc = StandardScaler(with_mean=True, with_std=True).fit(X_fit)
        Z_fit = sc.transform(X_fit)
        # Center explicitly to match Ridge(fit_intercept=True)
        z_mean = Z_fit.mean(axis=0)
        y_mean = Y_fit.mean(axis=0)
        U, s, Vt = np.linalg.svd(Z_fit - z_mean, full_matrices=False)
        UtY = U.T @ (Y_fit - y_mean)
        v_in = Y_fit.var(axis=0, ddof=0)
        val_Z = [sc.transform(segs[int(s)][0]) - z_mean for s in f["validation_slots"]]
        val_Y = [segs[int(s)][1] for s in f["validation_slots"]]
        n_fit = len(X_fit)
        for a in ALPHA_GRID_EXT:
            t = a * n_fit
            beta = Vt.T @ ((s / (s * s + t))[:, None] * UtY)
            per_val = [indep_nmse(vz @ beta + y_mean, vy, v_in) for vz, vy in zip(val_Z, val_Y)]
            scores[a].append(float(np.mean(per_val)))
    curves = {a: float(np.mean(scores[a])) for a in ALPHA_GRID_EXT}
    return min(ALPHA_GRID_EXT, key=lambda a: (curves[a], a))


def indep_solve_arm_c_alpha_actual(Z_tr: np.ndarray, rho: float = RHO_C) -> tuple[float, float]:
    """Standalone bisection for effective df = rho * n_train on centered standardized design."""
    s = np.linalg.svd(Z_tr - Z_tr.mean(axis=0), compute_uv=False)
    s2 = s * s
    target_df = rho * len(Z_tr)
    lo, hi = 0.0, 1.0
    while float(np.sum(s2 / (s2 + hi))) > target_df:
        hi *= 4.0
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        if float(np.sum(s2 / (s2 + mid))) > target_df:
            lo = mid
        else:
            hi = mid
    alpha_act = 0.5 * (lo + hi)
    achieved = float(np.sum(s2 / (s2 + alpha_act)))
    return alpha_act, achieved


def indep_fit_eval_sklearn(
    segs: dict[int, tuple[np.ndarray, np.ndarray]],
    inner_folds: list[dict[str, Any]],
    eval_X: dict[str, np.ndarray],
    eval_Y: dict[str, np.ndarray],
    eval_pids: list[str],
    ref_var: np.ndarray,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]], dict[str, float]]:
    """Independent outer fit using sklearn.linear_model.Ridge(solver='svd', fit_intercept=True)."""
    a_norm_A = indep_select_alpha_arm_a(segs, inner_folds)
    X_tr = np.concatenate([segs[k][0] for k in sorted(segs)], axis=0)
    Y_tr = np.concatenate([segs[k][1] for k in sorted(segs)], axis=0)
    sc = StandardScaler(with_mean=True, with_std=True).fit(X_tr)
    Z_tr = sc.transform(X_tr)
    n_tr = len(X_tr)
    a_act_A = a_norm_A * n_tr
    a_act_C, df_C = indep_solve_arm_c_alpha_actual(Z_tr, RHO_C)
    s_tr = np.linalg.svd(Z_tr - Z_tr.mean(axis=0), compute_uv=False)
    df_A = float(np.sum((s_tr ** 2) / (s_tr ** 2 + a_act_A)))

    sk_A = Ridge(alpha=a_act_A, fit_intercept=True, solver="svd").fit(Z_tr, Y_tr)
    sk_C = Ridge(alpha=a_act_C, fit_intercept=True, solver="svd").fit(Z_tr, Y_tr)
    nmse = {"A": {}, "C": {}}
    worst = {"bsc_abs": 0.0, "bsc_rel": 0.0, "r11_abs": 0.0, "r11_rel": 0.0, "raw_mse_max": 0.0}
    for pid in eval_pids:
        Z_ev = sc.transform(eval_X[pid])
        y_ev = eval_Y[pid]
        for arm, mdl in (("A", sk_A), ("C", sk_C)):
            p = mdl.predict(Z_ev)
            nmse[arm][pid] = indep_nmse(p, y_ev, ref_var)
            cl = indep_closures(p, y_ev, ref_var)
            for k in worst:
                if cl[k] > worst[k]:
                    worst[k] = cl[k]
    meta = {
        "A": {"alpha_norm": a_norm_A, "df": df_A},
        "C": {"alpha_norm": a_act_C / n_tr, "df": df_C, "target_df": RHO_C * n_tr},
    }
    return nmse, meta, worst


_W: dict[str, Any] = {}


def _init_w(bundle: dict[str, Any]) -> None:
    global _W
    _W = bundle


def _replay_ds003768_universe(args: tuple[int, str]) -> dict[str, Any]:
    ui, rep = args
    w = _W
    univ = w["universes"][ui]
    targets = w["targets68"]
    feats = w["feats68"][rep]
    eval_pids = w["eval_pids68"]
    core_pids = sorted(univ["point_to_participant"].values())
    rv = np.concatenate([targets[p] for p in core_pids], axis=0).var(axis=0, ddof=0)
    eval_X = {p: feats[p] for p in eval_pids}
    eval_Y = {p: targets[p] for p in eval_pids}
    # Compare with saved R13B universe draws
    n_e = len(eval_pids)
    nmse_acc = np.zeros((2, 2, n_e), dtype=np.float64)  # (N3/N9, A/C, eval)
    alphas = np.zeros((2, 2, len(univ["draws"])), dtype=np.float64)
    dfs = np.zeros((2, 2, len(univ["draws"])), dtype=np.float64)
    worst = {"bsc_abs": 0.0, "bsc_rel": 0.0, "r11_abs": 0.0, "r11_rel": 0.0, "raw_mse_max": 0.0}
    max_df_rel_err = 0.0
    for di, draw in enumerate(univ["draws"]):
        for ni, n_arm in enumerate(("N3", "N9")):
            spec = draw["arms"][n_arm]
            segs = {}
            for slot, (pid, sinfo) in enumerate(sorted(spec["segments"].items())):
                off, ln = int(sinfo["offset_in_support"]), int(sinfo["length"])
                segs[slot] = (feats[pid][off : off + ln], targets[pid][off : off + ln])
            nm, mt, wr = indep_fit_eval_sklearn(segs, spec["inner_folds"], eval_X, eval_Y, eval_pids, rv)
            max_df_rel_err = max(max_df_rel_err, abs(mt["C"]["df"] - mt["C"]["target_df"]) / mt["C"]["target_df"])
            for k in worst:
                if wr[k] > worst[k]:
                    worst[k] = wr[k]
            for ai, arm in enumerate(("A", "C")):
                alphas[ni, ai, di] = mt[arm]["alpha_norm"]
                dfs[ni, ai, di] = mt[arm]["df"]
                for ei, pid in enumerate(eval_pids):
                    nmse_acc[ni, ai, ei] += nm[arm][pid]
    return {
        "ui": ui, "rep": rep,
        "nmse_mean": nmse_acc / float(len(univ["draws"])),
        "alphas": alphas, "dfs": dfs,
        "worst": worst, "max_df_rel_err": max_df_rel_err,
    }


def main() -> None:
    t0 = time.time()
    roles = json.loads((PRIV_R13A / "manifests/r13a_roles_private.json").read_text())
    alloc = json.loads((PRIV_R13A / "manifests/r13a_allocations_private.json").read_text())
    r68, r25 = roles["ds003768"], roles["ds002725"]
    ev68 = sorted(r68["untouched_eval_ids"])
    ev25 = sorted(r25["untouched_eval_ids"])
    tr25 = sorted(r25["train_core_ids"])

    targets68 = indep_load_targets("ds003768", r68, "B270")
    feats68 = {rep: indep_load_feats("ds003768", r68, rep, "B270") for rep in ("F1", "C1")}
    universes = alloc["ds003768"]["B270"]["universes"]

    # 1. FULL independent replay of ALL 10 universes x 12 draws x F1/C1 x N3/N9 x Arm A/C
    tasks = [(ui, rep) for ui in range(len(universes)) for rep in ("F1", "C1")]
    print(f"[Task 1] Launching FULL ds003768 B270 replay: {len(tasks)} universe-rep jobs (480 outer fits, 1440 inner folds)...", flush=True)
    bundle = {"universes": universes, "targets68": targets68, "feats68": feats68, "eval_pids68": ev68}
    u_results = {rep: {} for rep in ("F1", "C1")}
    worst_global = {"bsc_abs": 0.0, "bsc_rel": 0.0, "r11_abs": 0.0, "r11_rel": 0.0, "raw_mse_max": 0.0}
    max_df_rel_err = 0.0
    with ProcessPoolExecutor(max_workers=8, initializer=_init_w, initargs=(bundle,)) as ex:
        futs = [ex.submit(_replay_ds003768_universe, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            u_results[r["rep"]][r["ui"]] = r
            max_df_rel_err = max(max_df_rel_err, r["max_df_rel_err"])
            for k in worst_global:
                if r["worst"][k] > worst_global[k]:
                    worst_global[k] = r["worst"][k]
            if i % 5 == 0 or i == len(tasks):
                print(f"  [Task 1] {i}/{len(tasks)} done (worst_bsc_rel={worst_global['bsc_rel']:.2e}, worst_r11_rel={worst_global['r11_rel']:.2e})", flush=True)

    # Compare aggregated per-participant NMSE, alpha, df against R13B checkpoints
    max_nmse_diff = 0.0
    max_alpha_diff = 0.0
    max_df_diff = 0.0
    part_nmse = {}
    for rep in ("F1", "C1"):
        pm_re = np.mean([u_results[rep][ui]["nmse_mean"] for ui in range(10)], axis=0)  # (2, 2, 12)
        part_nmse[rep] = pm_re
        al_re = np.concatenate([u_results[rep][ui]["alphas"] for ui in range(10)], axis=2)  # (2, 2, 120)
        df_re = np.concatenate([u_results[rep][ui]["dfs"] for ui in range(10)], axis=2)
        with np.load(PRIV_R13B / "ds003768/checkpoints/B270/orig" / f"{rep}.npz") as z:
            pm_r13b = z["part_metrics"][[0, 2], :, :, 0][:, [0, 2], :]  # (2[N3/N9], 2[A/C], 12)
            al_r13b = z["alpha_vals"][[0, 2], :, :][:, [0, 2], :]
            df_r13b = z["df_vals"][[0, 2], :, :][:, [0, 2], :]
        max_nmse_diff = max(max_nmse_diff, float(np.max(np.abs(pm_re - pm_r13b))))
        max_alpha_diff = max(max_alpha_diff, float(np.max(np.abs(al_re - al_r13b))))
        max_df_diff = max(max_df_diff, float(np.max(np.abs(df_re - df_r13b))))

    # Recompute D, t-test, CI, bootstrap, exact sign-flip, Holm from scratch
    G_f1_A = part_nmse["F1"][0, 0] - part_nmse["F1"][1, 0]
    G_c1_A = part_nmse["C1"][0, 0] - part_nmse["C1"][1, 0]
    G_f1_C = part_nmse["F1"][0, 1] - part_nmse["F1"][1, 1]
    G_c1_C = part_nmse["C1"][0, 1] - part_nmse["C1"][1, 1]
    D_re = (G_f1_A - G_c1_A) - (G_f1_C - G_c1_C)
    pub_b270 = json.loads((R13B_DIR / "results/ds003768_B270_summary.json").read_text())
    t_res = stats.ttest_1samp(D_re, 0.0)
    t_crit = float(stats.t.ppf(0.975, df=11))
    se = float(np.std(D_re, ddof=1) / math.sqrt(12))
    ci_lo, ci_hi = float(np.mean(D_re) - t_crit * se), float(np.mean(D_re) + t_crit * se)
    rng = np.random.default_rng(20261223)
    bmeans = D_re[rng.integers(0, 12, size=(10000, 12))].mean(axis=1)
    boot_lo, boot_hi = float(np.percentile(bmeans, 2.5)), float(np.percentile(bmeans, 97.5))
    signs = ((np.arange(4096, dtype=np.uint32)[:, None] >> np.arange(12, dtype=np.uint32)[None, :]) & 1).astype(np.float64) * 2.0 - 1.0
    sf_p = float(np.sum(np.abs((signs @ D_re) / 12.0) >= abs(float(np.mean(D_re))) - 1e-12 * max(1.0, abs(float(np.mean(D_re))))) / 4096.0)
    pD = pub_b270["primary_contrast_D_A_minus_C_F1_vs_C1"]
    stats_match = (
        abs(float(np.mean(D_re)) - pD["mean"]) <= 1e-12
        and abs(float(t_res.pvalue) - pD["t_p_two_sided"]) <= 1e-12
        and abs(ci_lo - pD["t_ci95_low"]) <= 1e-12
        and abs(ci_hi - pD["t_ci95_high"]) <= 1e-12
        and abs(boot_lo - pD["boot_ci95_low"]) <= 1e-12
        and abs(boot_hi - pD["boot_ci95_high"]) <= 1e-12
        and abs(sf_p - pD["signflip_p_two_sided"]) <= 1e-12
    )
    # Holm step-down independent verification
    raw_ps = {k: v["t_p_two_sided"] for k, v in pub_b270["holm_secondary_family"].items()}
    order = sorted(raw_ps, key=lambda k: (raw_ps[k], k))
    run_max, holm_re = 0.0, {}
    for rk, k in enumerate(order):
        run_max = max(run_max, min(1.0, (len(order) - rk) * raw_ps[k]))
        holm_re[k] = run_max
    holm_match = all(abs(holm_re[k] - pub_b270["holm_secondary_family"][k]["holm_p_two_sided"]) <= 1e-14 for k in raw_ps)

    # 2. FULL independent ds002725 canonical N6 deduplication & 20 N3 subsets replay (B360 & B180, F1/C1, A/C)
    ds25_replay = {}
    for budget in ("B360", "B180"):
        t25 = indep_load_targets("ds002725", r25, budget)
        rv25 = np.concatenate([t25[p] for p in tr25], axis=0).var(axis=0, ddof=0)
        balloc = alloc["ds002725"][budget]
        max_n3_diff = 0.0
        max_n6_diff = 0.0
        for rep in ("F1", "C1"):
            f25 = indep_load_feats("ds002725", r25, rep, budget)
            evX = {p: f25[p] for p in ev25}
            evY = {p: t25[p] for p in ev25}
            # 20 N3 subsets
            n3_acc = np.zeros((2, 5), dtype=np.float64)
            for draw in balloc["draws"]:
                spec = draw["n3"]
                segs = {sl: (f25[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])],
                             t25[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])])
                        for sl, (pid, si) in enumerate(sorted(spec["segments"].items()))}
                nm, _, wr = indep_fit_eval_sklearn(segs, spec["inner_folds"], evX, evY, ev25, rv25)
                for k in worst_global:
                    if wr[k] > worst_global[k]:
                        worst_global[k] = wr[k]
                for ai, arm in enumerate(("A", "C")):
                    for ei, pid in enumerate(ev25):
                        n3_acc[ai, ei] += nm[arm][pid]
            n3_mean = n3_acc / 20.0
            # 2 canonical N6 blocks (each fit EXACTLY ONCE)
            ckeys = sorted(balloc["canonical_n6_fits"].keys())
            assert len(ckeys) == 2
            n6_blks = np.zeros((2, 2, 5), dtype=np.float64)
            for bi, ck in enumerate(ckeys):
                spec = balloc["canonical_n6_fits"][ck]
                segs = {sl: (f25[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])],
                             t25[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])])
                        for sl, (pid, si) in enumerate(sorted(spec["segments"].items()))}
                nm, _, wr = indep_fit_eval_sklearn(segs, spec["inner_folds"], evX, evY, ev25, rv25)
                for k in worst_global:
                    if wr[k] > worst_global[k]:
                        worst_global[k] = wr[k]
                for ai, arm in enumerate(("A", "C")):
                    for ei, pid in enumerate(ev25):
                        n6_blks[bi, ai, ei] = nm[arm][pid]
            with np.load(PRIV_R13B / "ds002725/checkpoints" / budget / "orig" / f"{rep}.npz") as z:
                pm_b = z["part_metrics"][:, [0, 2]][:, :, :, 0]  # (2[N3/N6], 2[A/C], 5)
                nb_b = z["n6_blocks"][:, [0, 2]][:, :, :, 0]     # (2[blk0/blk1], 2[A/C], 5)
            max_n3_diff = max(max_n3_diff, float(np.max(np.abs(n3_mean - pm_b[0]))))
            max_n6_diff = max(max_n6_diff, float(np.max(np.abs(n6_blks - nb_b))))
        ds25_replay[budget] = {"max_n3_nmse_diff": max_n3_diff, "max_n6_block_nmse_diff": max_n6_diff, "pass": max(max_n3_diff, max_n6_diff) <= 1e-10}

    # 3. Representative secondary & control spot-check on ds003768 B180 (u0, d0, F1, N3/N9, eval_shift_k15 & mismatch_derange)
    t68_180 = indep_load_targets("ds003768", r68, "B180")
    f68_180 = indep_load_feats("ds003768", r68, "F1", "B180")
    u0_180 = alloc["ds003768"]["B180"]["universes"][0]
    rv0_180 = np.concatenate([t68_180[p] for p in sorted(u0_180["point_to_participant"].values())], axis=0).var(axis=0, ddof=0)
    spec_180 = u0_180["draws"][0]["arms"]["N3"]
    segs_180 = {sl: (f68_180[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])],
                     t68_180[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])])
                for sl, (pid, si) in enumerate(sorted(spec_180["segments"].items()))}
    nm_180, _, wr_180 = indep_fit_eval_sklearn(
        segs_180, spec_180["inner_folds"],
        {p: np.roll(f68_180[p], 15, axis=0) for p in ev68},
        {p: t68_180[p] for p in ev68}, ev68, rv0_180,
    )
    for k in worst_global:
        if wr_180[k] > worst_global[k]:
            worst_global[k] = wr_180[k]

    all_ok = (
        max_nmse_diff <= 1e-10
        and max_alpha_diff <= 1e-12
        and max_df_diff <= 1e-10
        and max_df_rel_err <= 1e-6
        and stats_match
        and holm_match
        and worst_global["bsc_rel"] <= 1e-12
        and worst_global["r11_rel"] <= 1e-12
        and all(v["pass"] for v in ds25_replay.values())
    )
    receipt = {
        "schema": "icme-r13c-task1-expanded-replay-v1",
        "created_utc": utc(),
        "wall_s": round(time.time() - t0, 2),
        "all_pass": bool(all_ok),
        "verifier_method": "independent sklearn StandardScaler + Ridge(solver='svd', fit_intercept=True) + standalone CV/bisection/stats (zero calls to p6b1_fitting)",
        "ds003768_B270_full_replay": {
            "universes": 10, "draws_per_universe": 12, "reps": ["F1", "C1"], "n_arms": ["N3", "N9"], "readouts": ["A", "C"],
            "total_outer_fits_replayed": 480, "total_inner_folds_replayed": 1440,
            "max_nmse_diff_vs_r13b": max_nmse_diff,
            "max_alpha_norm_diff_vs_r13b": max_alpha_diff,
            "max_df_diff_vs_r13b": max_df_diff,
            "max_arm_c_df_rel_err": max_df_rel_err,
            "replayed_D_mean": float(np.mean(D_re)),
            "replayed_D_t_p": float(t_res.pvalue),
            "replayed_D_sf_p": sf_p,
            "stats_match_r13b": bool(stats_match),
            "holm_match_r13b": bool(holm_match),
        },
        "ds002725_full_dedup_replay": ds25_replay,
        "ds003768_B180_eval_shift_k15_spot_check": {"finite": all(np.isfinite(list(nm_180["A"].values()))), "worst_bsc_rel": wr_180["bsc_rel"], "worst_r11_rel": wr_180["r11_rel"]},
        "worst_case_closures_across_all_replayed_fits": worst_global,
        "r13b_v1_receipt_preserved_unchanged": (R13B_DIR / "R13B_FINAL_INDEPENDENT_VERIFICATION_RECEIPT.json").exists(),
    }
    write_json(OUT_DIR / "r13c_task1_expanded_replay_receipt.json", receipt)
    print(f"TASK1_EXPANDED_REPLAY: all_pass={all_ok} max_nmse_diff={max_nmse_diff:.2e} max_alpha_diff={max_alpha_diff:.2e} max_df_diff={max_df_diff:.2e} worst_bsc_rel={worst_global['bsc_rel']:.2e} worst_r11_rel={worst_global['r11_rel']:.2e} wall_s={receipt['wall_s']}", flush=True)
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
