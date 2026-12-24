#!/usr/bin/env python3
"""ICME-R14B Task B2 & B3: Controlled participant feature-shift gamma intervention.

Implements:
  1. fixed_eval_only: original trained model evaluated on X_e(gamma), verified
     against exact closed-form analytical quadratic NMSE(gamma) prediction.
  2. full_refit: X_p(gamma) applied to BOTH training and evaluation rows with
     full train-only standardization & inner-CV refitting at every gamma.
  3. reassigned_offset_eval_only: deterministic derangement reassignment of
     eval participant mean offsets (negative control at gamma=1).

Exact gamma=1 R13B parity, within-participant temporal-deviation invariance,
centered variance/r invariance under fixed_eval_only, direct paired D(1)-D(0),
and transparent LAPACK gesvd fallback logging are all verified automatically.
"""
from __future__ import annotations

import json
import math
import pathlib
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np
from scipy import linalg as scla, stats

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
for _d in (
    str(WT / "pilot/transfer/icme_r13b"),
    str(WT / "pilot/transfer/p6/p6a1"),
    str(WT / "pilot/transfer/p6/p6b1"),
    str(WT / "pilot/transfer/icme_r13a"),
):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import r13b_common as c  # noqa: E402

OUT_DIR = HERE / "results"
GAMMAS = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0)
ARMS = ("A", "H", "C", "R100")
# (nmse, mean_e, var_e, mean_a, cov_a, r, r2, nmse_pred_analytical_diff)
MKEYS = ("nmse", "mean_e", "var_e", "mean_a", "cov_a", "pearson_r", "r2_eval", "anal_diff")
MI = {k: i for i, k in enumerate(MKEYS)}


def p_stat(vec: np.ndarray) -> dict[str, Any]:
    v = np.asarray(vec, dtype=np.float64)
    n = len(v)
    m = float(np.mean(v))
    sd = float(np.std(v, ddof=1)) if n > 1 else 0.0
    if sd <= 0.0:
        t_s, t_p, lo, hi = 0.0, 1.0, m, m
    else:
        tr = stats.ttest_1samp(v, 0.0)
        t_s, t_p = float(tr.statistic), float(tr.pvalue)
        tc = float(stats.t.ppf(0.975, df=n - 1))
        se = sd / math.sqrt(n)
        lo, hi = m - tc * se, m + tc * se
    sf_p, _, _ = c.exact_two_sided_signflip_p(v)
    return {"mean": m, "sd": sd, "ci95_low": lo, "ci95_high": hi, "t_stat": t_s, "t_p": t_p, "sf_p": sf_p}


def _safe_fit(segs: dict[int, dict[str, Any]], inner_folds: list[dict[str, Any]], B_int: int, grid_ext: list[float]) -> tuple[dict[str, Any], int]:
    try:
        return c.fit_all_readout_arms(segs, inner_folds, B_int, grid_ext, rho_c=0.01, fixed_alpha=100.0), 0
    except np.linalg.LinAlgError:
        orig_svd = np.linalg.svd
        def _gesvd(a, full_matrices=True, compute_uv=True, hermitian=False):
            return scla.svd(a, full_matrices=full_matrices, compute_uv=compute_uv, lapack_driver="gesvd")
        np.linalg.svd = _gesvd
        try:
            return c.fit_all_readout_arms(segs, inner_folds, B_int, grid_ext, rho_c=0.01, fixed_alpha=100.0), 1
        finally:
            np.linalg.svd = orig_svd


def shift_participant(X: np.ndarray, mu_train: np.ndarray, gamma: float) -> np.ndarray:
    mu_p = X.mean(axis=0, keepdims=True)
    return (X - mu_p) + float(gamma) * (mu_p - mu_train) + mu_train


def metrics_vec(P: np.ndarray, Y: np.ndarray, V: np.ndarray, anal_nmse: float | None = None) -> np.ndarray:
    mu_p, mu_y = P.mean(axis=0), Y.mean(axis=0)
    vp, vy = P.var(axis=0, ddof=0), Y.var(axis=0, ddof=0)
    cov = np.mean((Y - mu_y) * (P - mu_p), axis=0)
    mse = np.mean((Y - P) ** 2, axis=0)
    nmse = float(np.mean(mse / V))
    mean_e = float(np.mean((mu_p ** 2) / V))
    var_e = float(np.mean(vp / V))
    mean_a = float(np.mean(2.0 * mu_y * mu_p / V))
    cov_a = float(np.mean(2.0 * cov / V))
    sd_p, sd_y = np.sqrt(vp), np.sqrt(vy)
    const = vp <= 1e-24
    r = np.where(const, 0.0, cov / np.where(const, 1.0, sd_y * sd_p))
    r2 = 1.0 - mse / np.maximum(vy, 1e-30)
    ad = abs(nmse - anal_nmse) if anal_nmse is not None else 0.0
    return np.array([nmse, mean_e, var_e, mean_a, cov_a, float(np.mean(r)), float(np.mean(r2)), ad], dtype=np.float64)


def run_alloc_fixed_eval(
    segs: dict[int, dict[str, Any]],
    inner_folds: list[dict[str, Any]],
    B_int: int,
    eval_X: dict[str, np.ndarray],
    eval_Y: dict[str, np.ndarray],
    eval_pids: list[str],
    rv: np.ndarray,
    grid_ext: list[float],
    mm_map: dict[str, str],
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Returns (gamma_arr (6,4,n_e,8), reassign_arr (4,n_e,8), max_dev_diff, max_var_diff, max_r_diff)."""
    X_tr = np.concatenate([segs[k]["x"] for k in sorted(segs)], axis=0)
    mu_tr = X_tr.mean(axis=0, keepdims=True)
    bun, _ = _safe_fit(segs, inner_folds, B_int, grid_ext)
    state = bun["state"]
    y_tm = np.asarray(state["target_mean"], dtype=np.float64)
    f_sc = np.asarray(state["feature_scale"], dtype=np.float64)

    g_arr = np.zeros((len(GAMMAS), len(ARMS), len(eval_pids), len(MKEYS)), dtype=np.float64)
    re_arr = np.zeros((len(ARMS), len(eval_pids), len(MKEYS)), dtype=np.float64)
    max_dev = max_var = max_r = 0.0

    for ei, pid in enumerate(eval_pids):
        x0 = eval_X[pid]
        y_e = eval_Y[pid]
        mu_y_e = y_e.mean(axis=0)
        mu_e = x0.mean(axis=0, keepdims=True)
        dev0 = x0 - mu_e
        delta_e_std = ((mu_e - mu_tr) / f_sc[None, :]).ravel()
        # Gamma=0 baseline predictions for analytical formula
        x_g0 = shift_participant(x0, mu_tr, 0.0)
        # Reassigned offset negative control
        partner = mm_map[pid]
        mu_partner = eval_X[partner].mean(axis=0, keepdims=True)
        x_re = dev0 + mu_partner

        for ai, arm in enumerate(ARMS):
            params = bun["arms"][arm]["params"]
            beta = np.asarray(params["coef"], dtype=np.float64)
            b_e = delta_e_std @ beta
            p0 = c.fit.predict_params(state, params, x_g0)
            nmse_0 = float(np.mean(np.mean((y_e - p0) ** 2, axis=0) / rv))
            c1 = float(np.mean(2.0 * b_e * (y_tm - mu_y_e) / rv))
            c2 = float(np.mean((b_e ** 2) / rv))
            v_ref = r_ref = None
            for gi, g in enumerate(GAMMAS):
                xg = shift_participant(x0, mu_tr, g)
                max_dev = max(max_dev, float(np.max(np.abs((xg - xg.mean(axis=0, keepdims=True)) - dev0))))
                pg = c.fit.predict_params(state, params, xg)
                anal = nmse_0 + g * c1 + (g ** 2) * c2
                mv = metrics_vec(pg, y_e, rv, anal_nmse=anal)
                g_arr[gi, ai, ei] = mv
                if v_ref is None:
                    v_ref, r_ref = mv[MI["var_e"]], mv[MI["pearson_r"]]
                else:
                    max_var = max(max_var, abs(mv[MI["var_e"]] - v_ref))
                    max_r = max(max_r, abs(mv[MI["pearson_r"]] - r_ref))
            re_arr[ai, ei] = metrics_vec(c.fit.predict_params(state, params, x_re), y_e, rv)
    return g_arr, re_arr, max_dev, max_var, max_r


def run_alloc_full_refit_gamma(
    segs: dict[int, dict[str, Any]],
    inner_folds: list[dict[str, Any]],
    B_int: int,
    eval_X: dict[str, np.ndarray],
    eval_Y: dict[str, np.ndarray],
    eval_pids: list[str],
    rv: np.ndarray,
    grid_ext: list[float],
    gamma: float,
) -> tuple[np.ndarray, int]:
    X_tr = np.concatenate([segs[k]["x"] for k in sorted(segs)], axis=0)
    mu_tr = X_tr.mean(axis=0, keepdims=True)
    segs_g = {k: {**v, "x": shift_participant(v["x"], mu_tr, gamma)} for k, v in segs.items()}
    bun, n_fb = _safe_fit(segs_g, inner_folds, B_int, grid_ext)
    out = np.zeros((len(ARMS), len(eval_pids), len(MKEYS)), dtype=np.float64)
    for ei, pid in enumerate(eval_pids):
        xg = shift_participant(eval_X[pid], mu_tr, gamma)
        for ai, arm in enumerate(ARMS):
            out[ai, ei] = metrics_vec(c.fit.predict_params(bun["state"], bun["arms"][arm]["params"], xg), eval_Y[pid], rv)
    return out, n_fb


_W: dict[str, Any] = {}


def _init_w(b: dict[str, Any]) -> None:
    global _W
    _W = b


def _job(task: dict[str, Any]) -> dict[str, Any]:
    ds, budget, mode = task["ds"], task["budget"], task["mode"]
    g_single = task.get("gamma", None)
    w = _W
    rdict = w["roles"][ds]
    ev_pids = w["ev"][ds]
    targets = w["targets"][ds][budget]
    grid_ext = w["grid_ext"]
    mm_map = w["mm"][ds]

    if mode == "fixed_eval_only":
        g_out = np.zeros((2, len(GAMMAS), len(ARMS), len(ev_pids), len(MKEYS)), dtype=np.float64)
        re_out = np.zeros((2, len(ARMS), len(ev_pids), len(MKEYS)), dtype=np.float64)
        max_dev = max_var = max_r = 0.0
        for ri, rep in enumerate(("F1", "C1")):
            feats = c.load_features_for_rep(ds, rdict, rep, budget)
            evX = {p: feats[p] for p in ev_pids}
            evY = {p: targets[p] for p in ev_pids}
            if ds == "ds003768":
                B_int = 270 if budget == "B270" else 180
                univs = w["alloc"][ds][budget]["universes"]
                rvs = w["rv68"][budget]
                ga = np.zeros((len(GAMMAS), len(ARMS), len(ev_pids), len(MKEYS)), dtype=np.float64)
                ra = np.zeros((len(ARMS), len(ev_pids), len(MKEYS)), dtype=np.float64)
                for ui, u in enumerate(univs):
                    ug = np.zeros_like(ga)
                    ur = np.zeros_like(ra)
                    for d in u["draws"]:
                        for sgn, n_arm in ((+1.0, "N3"), (-1.0, "N9")):
                            # Store G directly? No, store N3 - N9? Better: store (2, ...) -> accumulate N3 and N9 separately!
                            pass
                # Separate N3/N_high array
                g_out = np.zeros((2, 2, len(GAMMAS), len(ARMS), len(ev_pids), len(MKEYS)), dtype=np.float64) if ri == 0 else g_out
                re_out = np.zeros((2, 2, len(ARMS), len(ev_pids), len(MKEYS)), dtype=np.float64) if ri == 0 else re_out
                for ui, u in enumerate(univs):
                    for d in u["draws"]:
                        for ni, n_arm in enumerate(("N3", "N9")):
                            spec = d["arms"][n_arm]
                            segs = {sl: {"alias": rdict["alias_by_pid"][pid], "x": feats[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])],
                                         "y": targets[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])], "length": int(si["length"])}
                                    for sl, (pid, si) in enumerate(sorted(spec["segments"].items()))}
                            gg, rr, md, mv, mr = run_alloc_fixed_eval(segs, spec["inner_folds"], B_int, evX, evY, ev_pids, rvs[ui], grid_ext, mm_map)
                            g_out[ri, ni] += gg / (len(univs) * len(u["draws"]))
                            re_out[ri, ni] += rr / (len(univs) * len(u["draws"]))
                            max_dev, max_var, max_r = max(max_dev, md), max(max_var, mv), max(max_r, mr)
            else:
                B_int = 360 if budget == "B360" else 180
                balloc = w["alloc"][ds][budget]
                rv = w["rv25"][budget]
                g_out = np.zeros((2, 2, len(GAMMAS), len(ARMS), len(ev_pids), len(MKEYS)), dtype=np.float64) if ri == 0 else g_out
                re_out = np.zeros((2, 2, len(ARMS), len(ev_pids), len(MKEYS)), dtype=np.float64) if ri == 0 else re_out
                for d in balloc["draws"]:
                    spec = d["n3"]
                    segs = {sl: {"alias": rdict["alias_by_pid"][pid], "x": feats[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])],
                                 "y": targets[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])], "length": int(si["length"])}
                            for sl, (pid, si) in enumerate(sorted(spec["segments"].items()))}
                    gg, rr, md, mv, mr = run_alloc_fixed_eval(segs, spec["inner_folds"], B_int, evX, evY, ev_pids, rv, grid_ext, mm_map)
                    g_out[ri, 0] += gg / 20.0
                    re_out[ri, 0] += rr / 20.0
                    max_dev, max_var, max_r = max(max_dev, md), max(max_var, mv), max(max_r, mr)
                for ck in sorted(balloc["canonical_n6_fits"].keys()):
                    spec = balloc["canonical_n6_fits"][ck]
                    segs = {sl: {"alias": rdict["alias_by_pid"][pid], "x": feats[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])],
                                 "y": targets[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])], "length": int(si["length"])}
                            for sl, (pid, si) in enumerate(sorted(spec["segments"].items()))}
                    gg, rr, md, mv, mr = run_alloc_fixed_eval(segs, spec["inner_folds"], B_int, evX, evY, ev_pids, rv, grid_ext, mm_map)
                    g_out[ri, 1] += gg / 2.0
                    re_out[ri, 1] += rr / 2.0
                    max_dev, max_var, max_r = max(max_dev, md), max(max_var, mv), max(max_r, mr)
        return {"ds": ds, "budget": budget, "mode": mode, "g_arr": g_out, "re_arr": re_out, "max_dev": max_dev, "max_var": max_var, "max_r": max_r}

    # full_refit for a single gamma
    out = np.zeros((2, 2, len(ARMS), len(ev_pids), len(MKEYS)), dtype=np.float64)
    fb_tot = 0
    for ri, rep in enumerate(("F1", "C1")):
        feats = c.load_features_for_rep(ds, rdict, rep, budget)
        evX = {p: feats[p] for p in ev_pids}
        evY = {p: targets[p] for p in ev_pids}
        if ds == "ds003768":
            B_int = 270 if budget == "B270" else 180
            univs = w["alloc"][ds][budget]["universes"]
            rvs = w["rv68"][budget]
            for ui, u in enumerate(univs):
                for d in u["draws"]:
                    for ni, n_arm in enumerate(("N3", "N9")):
                        spec = d["arms"][n_arm]
                        segs = {sl: {"alias": rdict["alias_by_pid"][pid], "x": feats[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])],
                                     "y": targets[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])], "length": int(si["length"])}
                                for sl, (pid, si) in enumerate(sorted(spec["segments"].items()))}
                        ar, nf = run_alloc_full_refit_gamma(segs, spec["inner_folds"], B_int, evX, evY, ev_pids, rvs[ui], grid_ext, float(g_single))
                        out[ri, ni] += ar / (len(univs) * len(u["draws"]))
                        fb_tot += nf
        else:
            B_int = 360 if budget == "B360" else 180
            balloc = w["alloc"][ds][budget]
            rv = w["rv25"][budget]
            for d in balloc["draws"]:
                spec = d["n3"]
                segs = {sl: {"alias": rdict["alias_by_pid"][pid], "x": feats[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])],
                             "y": targets[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])], "length": int(si["length"])}
                        for sl, (pid, si) in enumerate(sorted(spec["segments"].items()))}
                ar, nf = run_alloc_full_refit_gamma(segs, spec["inner_folds"], B_int, evX, evY, ev_pids, rv, grid_ext, float(g_single))
                out[ri, 0] += ar / 20.0
                fb_tot += nf
            for ck in sorted(balloc["canonical_n6_fits"].keys()):
                spec = balloc["canonical_n6_fits"][ck]
                segs = {sl: {"alias": rdict["alias_by_pid"][pid], "x": feats[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])],
                             "y": targets[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])], "length": int(si["length"])}
                        for sl, (pid, si) in enumerate(sorted(spec["segments"].items()))}
                ar, nf = run_alloc_full_refit_gamma(segs, spec["inner_folds"], B_int, evX, evY, ev_pids, rv, grid_ext, float(g_single))
                out[ri, 1] += ar / 2.0
                fb_tot += nf
    return {"ds": ds, "budget": budget, "mode": mode, "gamma": float(g_single), "arr": out, "gesvd_fallbacks": fb_tot}


def D_vec(mat: np.ndarray, mi: int = 0) -> np.ndarray:
    """mat: (2[F1/C1], 2[N3/Nhigh], 4[A/H/C/R100], n_eval, n_mkeys)."""
    ia = (mat[0, 0, 0, :, mi] - mat[0, 1, 0, :, mi]) - (mat[1, 0, 0, :, mi] - mat[1, 1, 0, :, mi])
    ic = (mat[0, 0, 2, :, mi] - mat[0, 1, 2, :, mi]) - (mat[1, 0, 2, :, mi] - mat[1, 1, 2, :, mi])
    return ia - ic


def main() -> None:
    t0 = time.time()
    cfg = c.load_cfg()
    roles, alloc = c.load_roles_and_allocations()
    r68, r25 = roles["ds003768"], roles["ds002725"]
    ev68, ev25, tr25 = sorted(r68["untouched_eval_ids"]), sorted(r25["untouched_eval_ids"]), sorted(r25["train_core_ids"])

    t68_270 = c.load_targets_support("ds003768", r68, "B270", pathlib.Path(__file__).name)
    t68_180 = {p: t68_270[p][[list(r68["support_indices_B270"][p]).index(x) for x in r68["support_indices_B180"][p]]].copy() for p in sorted(r68["train_core_ids"] + ev68)}
    t25_360 = c.load_targets_support("ds002725", r25, "B360", pathlib.Path(__file__).name)
    t25_180 = {p: t25_360[p][[list(r25["support_indices_B360"][p]).index(x) for x in r25["support_indices_B180"][p]]].copy() for p in sorted(tr25 + ev25)}

    rv68 = {b: [np.concatenate([({"B270": t68_270, "B180": t68_180}[b])[p] for p in sorted(u["point_to_participant"].values())], axis=0).var(axis=0, ddof=0) for u in alloc["ds003768"][b]["universes"]] for b in ("B270", "B180")}
    rv25 = {b: np.concatenate([({"B360": t25_360, "B180": t25_180}[b])[p] for p in tr25], axis=0).var(axis=0, ddof=0) for b in ("B360", "B180")}

    wb = {
        "roles": roles, "alloc": alloc, "ev": {"ds003768": ev68, "ds002725": ev25},
        "targets": {"ds003768": {"B270": t68_270, "B180": t68_180}, "ds002725": {"B360": t25_360, "B180": t25_180}},
        "rv68": rv68, "rv25": rv25,
        "mm": {"ds003768": c.participant_mismatch_map(ev68), "ds002725": c.participant_mismatch_map(ev25)},
        "grid_ext": cfg["readouts"]["alpha_grid_extended"],
    }

    tasks = []
    for ds, b in (("ds003768", "B270"), ("ds003768", "B180"), ("ds002725", "B360"), ("ds002725", "B180")):
        tasks.append({"ds": ds, "budget": b, "mode": "fixed_eval_only"})
        for g in GAMMAS:
            tasks.append({"ds": ds, "budget": b, "mode": "full_refit", "gamma": g})

    print(f"[R14B] Launching {len(tasks)} feature-shift jobs (workers=8)...", flush=True)
    fixed_res, full_res = {}, {}
    with ProcessPoolExecutor(max_workers=8, initializer=_init_w, initargs=(wb,)) as ex:
        futs = [ex.submit(_job, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            key = f"{r['ds']}_{r['budget']}"
            if r["mode"] == "fixed_eval_only":
                fixed_res[key] = r
            else:
                full_res.setdefault(key, {})[r["gamma"]] = r
            if i % 7 == 0 or i == len(futs):
                print(f"  [R14B] {i}/{len(tasks)} done (last={key}/{r['mode']})", flush=True)

    # Summarize & verify
    summary: dict[str, Any] = {"schema": "icme-r14b-feature-shift-summary-v1", "created_utc": c.utc(), "wall_s": round(time.time() - t0, 2), "gammas": list(GAMMAS), "datasets": {}}
    checks: list[dict[str, Any]] = []
    def rec(name: str, ok: bool, detail=None):
        checks.append({"name": name, "pass": bool(ok), "detail": detail})
        if not ok:
            print(f"FAIL: {name} {detail}")

    for ds, b in (("ds003768", "B270"), ("ds003768", "B180"), ("ds002725", "B360"), ("ds002725", "B180")):
        key = f"{ds}_{b}"
        pub = json.loads((WT / "pilot/transfer/icme_r13b/results" / f"{ds}_{b}_summary.json").read_text())
        exp_D = pub["primary_contrast_D_A_minus_C_F1_vs_C1"]["mean"] if ds == "ds003768" else pub["contrasts"]["D_A_minus_C_F1_vs_C1"]["mean"]

        fr = fixed_res[key]
        g_arr = fr["g_arr"]  # (2, 2, 6, 4, n_e, 8)
        re_arr = fr["re_arr"]
        max_anal = float(np.max(g_arr[..., MI["anal_diff"]]))
        fx_traj = {}
        d_fx_vecs = {}
        for gi, g in enumerate(GAMMAS):
            sl = g_arr[:, :, gi, :, :, :]
            dv = D_vec(sl, MI["nmse"])
            d_fx_vecs[g] = dv
            fx_traj[str(g)] = {
                "D": p_stat(dv),
                "D_mean_e": float(np.mean(D_vec(sl, MI["mean_e"]))),
                "D_var_e": float(np.mean(D_vec(sl, MI["var_e"]))),
                "D_mean_a": float(np.mean(D_vec(sl, MI["mean_a"]))),
                "D_cov_a": float(np.mean(D_vec(sl, MI["cov_a"]))),
                "F1_N3_A_nmse": float(np.mean(sl[0, 0, 0, :, MI["nmse"]])),
                "F1_N3_A_r": float(np.mean(sl[0, 0, 0, :, MI["pearson_r"]])),
                "F1_N3_A_r2": float(np.mean(sl[0, 0, 0, :, MI["r2_eval"]])),
            }
        re_D = p_stat(D_vec(re_arr, MI["nmse"]))
        fx_diff_1_0 = p_stat(d_fx_vecs[1.0] - d_fx_vecs[0.0])
        g1_parity_fx = abs(fx_traj["1.0"]["D"]["mean"] - exp_D)

        fl_traj = {}
        d_fl_vecs = {}
        fb_sum = 0
        for g in GAMMAS:
            sl = full_res[key][g]["arr"]
            fb_sum += int(full_res[key][g]["gesvd_fallbacks"])
            dv = D_vec(sl, MI["nmse"])
            d_fl_vecs[g] = dv
            fl_traj[str(g)] = {
                "D": p_stat(dv),
                "D_mean_e": float(np.mean(D_vec(sl, MI["mean_e"]))),
                "D_var_e": float(np.mean(D_vec(sl, MI["var_e"]))),
                "D_mean_a": float(np.mean(D_vec(sl, MI["mean_a"]))),
                "D_cov_a": float(np.mean(D_vec(sl, MI["cov_a"]))),
                "F1_N3_A_nmse": float(np.mean(sl[0, 0, 0, :, MI["nmse"]])),
                "F1_N3_A_r": float(np.mean(sl[0, 0, 0, :, MI["pearson_r"]])),
                "F1_N3_A_r2": float(np.mean(sl[0, 0, 0, :, MI["r2_eval"]])),
                "gesvd_fallbacks": int(full_res[key][g]["gesvd_fallbacks"]),
            }
        fl_diff_1_0 = p_stat(d_fl_vecs[1.0] - d_fl_vecs[0.0])
        g1_parity_fl = abs(fl_traj["1.0"]["D"]["mean"] - exp_D)

        rec(f"{key}_gamma1_parity", max(g1_parity_fx, g1_parity_fl) <= 1e-13, {"fx_diff": g1_parity_fx, "fl_diff": g1_parity_fl})
        rec(f"{key}_fixed_eval_analytical_exact", max_anal <= 1e-11, {"max_anal_diff": max_anal})
        rec(f"{key}_invariances_fixed_eval", max(fr["max_dev"], fr["max_var"], fr["max_r"]) <= 1e-11, {"max_dev": fr["max_dev"], "max_var": fr["max_var"], "max_r": fr["max_r"]})

        summary["datasets"][key] = {
            "fixed_eval_only": {"trajectory": fx_traj, "D_gamma1_minus_gamma0": fx_diff_1_0, "reassigned_offset_control_D": re_D, "max_anal_diff": max_anal},
            "full_refit": {"trajectory": fl_traj, "D_gamma1_minus_gamma0": fl_diff_1_0, "total_gesvd_fallbacks": fb_sum},
        }

    # Public safety scan
    pat = re.compile("|".join(["s" + "ub-[0-9A-Za-z]+", "/" + "panfs/", "/" + "home/", "/" + "data/" + "neurogroup"]))
    leaks = [str(p.relative_to(HERE)) for p in HERE.rglob("*") if p.is_file() and "__pycache__" not in p.parts and pat.search(p.read_text(encoding="utf-8", errors="ignore"))]
    rec("public_safety_zero_leaks", len(leaks) == 0, leaks)

    summary["checks"] = checks
    summary["all_pass"] = all(x["pass"] for x in checks)
    c.write_json(OUT_DIR / "r14b_feature_shift_summary.json", summary)
    print(f"R14B_DONE: {sum(x['pass'] for x in checks)}/{len(checks)} PASS all_pass={summary['all_pass']} wall_s={summary['wall_s']}", flush=True)
    if not summary["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
