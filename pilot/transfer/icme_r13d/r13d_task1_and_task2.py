#!/usr/bin/env python3
"""ICME-R13D Tasks 1 & 2: Prediction-mean attribution & controlled centering sensitivity.

Retrospective analysis only on existing frozen R13B/R13A caches.
Preserves all historical R13B/R13C artifacts byte-identically.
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
ARMS = ("A", "H", "C", "R100")
VARIANTS = ("orig_intercept", "eval_centered_scoring", "train_centered_zero_intercept", "part_centered_transductive")
MKEYS = (
    "nmse", "nmse_mz", "total_e", "mean_e", "var_e", "total_a", "mean_a", "cov_a",
    "pearson_r", "r2_eval",
    "py_train_sq", "feat_shift_sq", "py_cross", "y_eval_mean_sq", "mean_err_sq",
    "ident_abs_err", "ident_rel_err",
)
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


def fit_ridge_zero_intercept(X_tr: np.ndarray, Y_tr: np.ndarray, alpha_act: float) -> tuple[dict[str, Any], np.ndarray]:
    """Train-only StandardScaler + Ridge(fit_intercept=False) on uncentered Y."""
    f_mean, f_scale, _ = c.fit.standardize_fit(X_tr)
    Z_tr = c.fit.standardize_transform(X_tr, f_mean, f_scale)
    U, s, Vt = np.linalg.svd(Z_tr, full_matrices=False)
    beta = Vt.T @ ((s / (s * s + float(alpha_act)))[:, None] * (U.T @ Y_tr))
    return {"feature_mean": f_mean, "feature_scale": f_scale, "coef": beta}, s


def score_metrics(
    P: np.ndarray,
    Y: np.ndarray,
    V: np.ndarray,
    y_train_mean: np.ndarray,
    shift_beta: np.ndarray,
    *,
    eval_center: bool = False,
) -> np.ndarray:
    mu_p = P.mean(axis=0)
    mu_y = Y.mean(axis=0)
    # Verify exact linear prediction-mean identity: mean(P_eval) = y_train_mean + mean(Z_eval) @ beta
    rhs = y_train_mean + shift_beta
    id_abs = float(np.max(np.abs(mu_p - rhs)))
    id_rel = float(id_abs / max(float(np.max(np.abs(mu_p))), float(np.max(np.abs(rhs))), 1e-30))

    if eval_center:
        P_s = P - mu_p[None, :]
        Y_s = Y - mu_y[None, :]
        mp_s = np.zeros_like(mu_p)
        my_s = np.zeros_like(mu_y)
    else:
        P_s, Y_s, mp_s, my_s = P, Y, mu_p, mu_y

    vp = P_s.var(axis=0, ddof=0)
    vy = Y_s.var(axis=0, ddof=0)
    cov = np.mean((Y_s - my_s) * (P_s - mp_s), axis=0)
    mse = np.mean((Y_s - P_s) ** 2, axis=0)
    mse0 = np.mean(Y_s ** 2, axis=0)
    nmse = float(np.mean(mse / V))
    nmse_mz = nmse - float(np.mean(mse0 / V))
    total_e = float(np.mean(np.mean(P_s ** 2, axis=0) / V))
    mean_e = float(np.mean((mp_s ** 2) / V))
    var_e = float(np.mean(vp / V))
    total_a = float(np.mean(2.0 * np.mean(Y_s * P_s, axis=0) / V))
    mean_a = float(np.mean(2.0 * (my_s * mp_s) / V))
    cov_a = float(np.mean(2.0 * cov / V))
    sd_y, sd_p = np.sqrt(vy), np.sqrt(vp)
    const = vp <= 1e-24
    r = np.where(const, 0.0, cov / np.where(const, 1.0, sd_y * sd_p))
    r2 = 1.0 - mse / np.maximum(vy, 1e-30)

    # Prediction-mean energy decomposition (always on uncentered prediction mean)
    py_sq = float(np.mean((y_train_mean ** 2) / V))
    fs_sq = float(np.mean((shift_beta ** 2) / V))
    py_cr = float(np.mean(2.0 * y_train_mean * shift_beta / V))
    ye_sq = float(np.mean((mu_y ** 2) / V))
    me_sq = float(np.mean(((mu_p - mu_y) ** 2) / V))
    return np.array([
        nmse, nmse_mz, total_e, mean_e, var_e, total_a, mean_a, cov_a,
        float(np.mean(r)), float(np.mean(r2)),
        py_sq, fs_sq, py_cr, ye_sq, me_sq, id_abs, id_rel,
    ], dtype=np.float64)


def _safe_fit_all_readout_arms(segs_use: dict[int, dict[str, Any]], inner_folds: list[dict[str, Any]], B_int: int, grid_ext: list[float]) -> tuple[dict[str, Any], int]:
    """Run frozen fit_all_readout_arms; fall back to exact gesvd driver only on LAPACK dgesdd non-convergence."""
    try:
        return c.fit_all_readout_arms(segs_use, inner_folds, B_int, grid_ext, rho_c=0.01, fixed_alpha=100.0), 0
    except np.linalg.LinAlgError:
        # Exact identical math using scipy.linalg.svd(..., lapack_driver="gesvd")
        orig_svd = np.linalg.svd
        def _gesvd(a, full_matrices=True, compute_uv=True, hermitian=False):
            return scla.svd(a, full_matrices=full_matrices, compute_uv=compute_uv, lapack_driver="gesvd")
        np.linalg.svd = _gesvd
        try:
            return c.fit_all_readout_arms(segs_use, inner_folds, B_int, grid_ext, rho_c=0.01, fixed_alpha=100.0), 1
        finally:
            np.linalg.svd = orig_svd


def run_one_bundle(
    segs: dict[int, dict[str, Any]],
    inner_folds: list[dict[str, Any]],
    B_int: int,
    eval_X: dict[str, np.ndarray],
    eval_Y: dict[str, np.ndarray],
    eval_pids: list[str],
    rv: np.ndarray,
    grid_ext: list[float],
    *,
    variant: str,
) -> tuple[np.ndarray, int]:
    """Returns (shape (4[A/H/C/R100], n_eval, n_mkeys), gesvd_fallback_count)."""
    out = np.zeros((len(ARMS), len(eval_pids), len(MKEYS)), dtype=np.float64)
    if variant == "part_centered_transductive":
        segs_use = {k: {**v, "x": v["x"] - v["x"].mean(axis=0, keepdims=True)} for k, v in segs.items()}
        evX_use = {p: x - x.mean(axis=0, keepdims=True) for p, x in eval_X.items()}
    else:
        segs_use = segs
        evX_use = eval_X

    bun, n_fb = _safe_fit_all_readout_arms(segs_use, inner_folds, B_int, grid_ext)
    state = bun["state"]
    X_tr = np.concatenate([segs_use[k]["x"] for k in sorted(segs_use)], axis=0)
    Y_tr = np.concatenate([segs_use[k]["y"] for k in sorted(segs_use)], axis=0)
    n_tr = len(X_tr)

    if variant == "train_centered_zero_intercept":
        # Reuse the exact Arm A/H/C/R100 alphas from the matched training design, fit zero-intercept Ridge on uncentered Y
        for ai, arm in enumerate(ARMS):
            a_act = float(bun["arms"][arm]["alpha_norm"]) * n_tr
            mdl, _ = fit_ridge_zero_intercept(X_tr, Y_tr, a_act)
            beta = mdl["coef"]
            for ei, pid in enumerate(eval_pids):
                Z_ev = c.fit.standardize_transform(evX_use[pid], mdl["feature_mean"], mdl["feature_scale"])
                P = Z_ev @ beta
                sb = Z_ev.mean(axis=0) @ beta
                out[ai, ei] = score_metrics(P, eval_Y[pid], rv, np.zeros(64, dtype=np.float64), sb, eval_center=False)
    else:
        ec = (variant == "eval_centered_scoring")
        y_tm = np.asarray(state["target_mean"], dtype=np.float64)
        for ai, arm in enumerate(ARMS):
            beta = np.asarray(bun["arms"][arm]["params"]["coef"], dtype=np.float64)
            for ei, pid in enumerate(eval_pids):
                Z_ev = c.fit.standardize_transform(evX_use[pid], state["feature_mean"], state["feature_scale"])
                P = c.fit.predict_params(state, bun["arms"][arm]["params"], evX_use[pid])
                sb = Z_ev.mean(axis=0) @ beta
                out[ai, ei] = score_metrics(P, eval_Y[pid], rv, y_tm, sb, eval_center=ec)
    return out, n_fb


_W: dict[str, Any] = {}


def _init_w(b: dict[str, Any]) -> None:
    global _W
    _W = b


def _job_ds68(args: tuple[str, str]) -> dict[str, Any]:
    budget, variant = args
    w = _W
    rdict, ev_pids = w["r68"], w["ev68"]
    targets = w["t68"][budget]
    universes = w["alloc68"][budget]["universes"]
    rv_list = w["rv68"][budget]
    B_int = 270 if budget == "B270" else 180
    reps = ("F1", "C1", "C2", "F2")
    arr = np.zeros((len(reps), 2, len(ARMS), len(ev_pids), len(MKEYS)), dtype=np.float64)
    fb_total = 0
    for ri, rep in enumerate(reps):
        feats = c.load_features_for_rep("ds003768", rdict, rep, budget)
        evX = {p: feats[p] for p in ev_pids}
        evY = {p: targets[p] for p in ev_pids}
        u_acc = np.zeros((2, len(ARMS), len(ev_pids), len(MKEYS)), dtype=np.float64)
        for ui, univ in enumerate(universes):
            rv = rv_list[ui]
            d_acc = np.zeros((2, len(ARMS), len(ev_pids), len(MKEYS)), dtype=np.float64)
            for draw in univ["draws"]:
                for ni, n_arm in enumerate(("N3", "N9")):
                    spec = draw["arms"][n_arm]
                    segs = {sl: {"alias": rdict["alias_by_pid"][pid], "x": feats[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])],
                                 "y": targets[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])], "length": int(si["length"])}
                            for sl, (pid, si) in enumerate(sorted(spec["segments"].items()))}
                    res_b, n_fb = run_one_bundle(segs, spec["inner_folds"], B_int, evX, evY, ev_pids, rv, w["grid_ext"], variant=variant)
                    d_acc[ni] += res_b
                    fb_total += n_fb
            u_acc += d_acc / float(len(univ["draws"]))
        arr[ri] = u_acc / float(len(universes))
    return {"ds": "ds003768", "budget": budget, "variant": variant, "arr": arr, "gesvd_fallbacks": fb_total}


def _job_ds25(args: tuple[str, str]) -> dict[str, Any]:
    budget, variant = args
    w = _W
    rdict, ev_pids = w["r25"], w["ev25"]
    targets = w["t25"][budget]
    balloc = w["alloc25"][budget]
    rv = w["rv25"][budget]
    B_int = 360 if budget == "B360" else 180
    reps = ("F1", "C1", "C2", "F2")
    arr = np.zeros((len(reps), 2, len(ARMS), len(ev_pids), len(MKEYS)), dtype=np.float64)
    fb_total = 0
    for ri, rep in enumerate(reps):
        feats = c.load_features_for_rep("ds002725", rdict, rep, budget)
        evX = {p: feats[p] for p in ev_pids}
        evY = {p: targets[p] for p in ev_pids}
        n3_acc = np.zeros((len(ARMS), len(ev_pids), len(MKEYS)), dtype=np.float64)
        for draw in balloc["draws"]:
            spec = draw["n3"]
            segs = {sl: {"alias": rdict["alias_by_pid"][pid], "x": feats[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])],
                         "y": targets[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])], "length": int(si["length"])}
                    for sl, (pid, si) in enumerate(sorted(spec["segments"].items()))}
            res_b, n_fb = run_one_bundle(segs, spec["inner_folds"], B_int, evX, evY, ev_pids, rv, w["grid_ext"], variant=variant)
            n3_acc += res_b
            fb_total += n_fb
        arr[ri, 0] = n3_acc / 20.0
        n6_acc = np.zeros((len(ARMS), len(ev_pids), len(MKEYS)), dtype=np.float64)
        for ck in sorted(balloc["canonical_n6_fits"].keys()):
            spec = balloc["canonical_n6_fits"][ck]
            segs = {sl: {"alias": rdict["alias_by_pid"][pid], "x": feats[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])],
                         "y": targets[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])], "length": int(si["length"])}
                    for sl, (pid, si) in enumerate(sorted(spec["segments"].items()))}
            res_b, n_fb = run_one_bundle(segs, spec["inner_folds"], B_int, evX, evY, ev_pids, rv, w["grid_ext"], variant=variant)
            n6_acc += res_b
            fb_total += n_fb
        arr[ri, 1] = n6_acc / 2.0
    return {"ds": "ds002725", "budget": budget, "variant": variant, "arr": arr, "gesvd_fallbacks": fb_total}


def summarize_variant(arr: np.ndarray) -> dict[str, Any]:
    # arr: (4[F1/C1/C2/F2], 2[N3/Nhigh], 4[A/H/C/R100], n_eval, n_mkeys)
    ai_A, ai_C = 0, 2
    def D_comp(k: str) -> np.ndarray:
        ci = MI[k]
        iA = (arr[0, 0, ai_A, :, ci] - arr[0, 1, ai_A, :, ci]) - (arr[1, 0, ai_A, :, ci] - arr[1, 1, ai_A, :, ci])
        iC = (arr[0, 0, ai_C, :, ci] - arr[0, 1, ai_C, :, ci]) - (arr[1, 0, ai_C, :, ci] - arr[1, 1, ai_C, :, ci])
        return iA - iC

    d_nmse = D_comp("nmse")
    d_mean_err = D_comp("mean_e") - D_comp("mean_a")
    d_var = D_comp("var_e")
    d_cov = D_comp("cov_a")
    d_centered = d_var - d_cov
    d_py_sq = D_comp("py_train_sq")
    d_fs_sq = D_comp("feat_shift_sq")
    d_cross = D_comp("py_cross")
    d_ia = (arr[0, 0, ai_A, :, MI["nmse"]] - arr[0, 1, ai_A, :, MI["nmse"]]) - (arr[1, 0, ai_A, :, MI["nmse"]] - arr[1, 1, ai_A, :, MI["nmse"]])
    d_ic = (arr[0, 0, ai_C, :, MI["nmse"]] - arr[0, 1, ai_C, :, MI["nmse"]]) - (arr[1, 0, ai_C, :, MI["nmse"]] - arr[1, 1, ai_C, :, MI["nmse"]])

    return {
        "D": p_stat(d_nmse),
        "I_A_F1_vs_C1": p_stat(d_ia),
        "I_C_F1_vs_C1": p_stat(d_ic),
        "D_mean_error": p_stat(d_mean_err),
        "D_centered": p_stat(d_centered),
        "D_var_energy": p_stat(d_var),
        "D_cov_align": p_stat(d_cov),
        "D_closure_abs": float(np.max(np.abs((d_mean_err + d_centered) - d_nmse))),
        "D_pred_mean_energy_decomp": {
            "total_mean_e": p_stat(D_comp("mean_e")),
            "train_y_mean_sq": p_stat(d_py_sq),
            "feat_shift_beta_sq": p_stat(d_fs_sq),
            "cross_term": p_stat(d_cross),
            "closure_abs": float(np.max(np.abs((d_py_sq + d_fs_sq + d_cross) - D_comp("mean_e")))),
        },
        "max_linear_mean_ident_rel": float(np.max(arr[..., MI["ident_rel_err"]])),
        "F1_N3_A_abs": {
            "nmse": float(np.mean(arr[0, 0, ai_A, :, MI["nmse"]])),
            "pearson_r": float(np.mean(arr[0, 0, ai_A, :, MI["pearson_r"]])),
            "r2_eval": float(np.mean(arr[0, 0, ai_A, :, MI["r2_eval"]])),
        },
        "F1_N3_C_abs": {
            "nmse": float(np.mean(arr[0, 0, ai_C, :, MI["nmse"]])),
            "pearson_r": float(np.mean(arr[0, 0, ai_C, :, MI["pearson_r"]])),
            "r2_eval": float(np.mean(arr[0, 0, ai_C, :, MI["r2_eval"]])),
        },
    }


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

    wb = {"r68": r68, "r25": r25, "ev68": ev68, "ev25": ev25, "t68": {"B270": t68_270, "B180": t68_180}, "t25": {"B360": t25_360, "B180": t25_180}, "alloc68": alloc["ds003768"], "alloc25": alloc["ds002725"], "rv68": rv68, "rv25": rv25, "grid_ext": cfg["readouts"]["alpha_grid_extended"]}

    jobs68 = [(b, v) for b in ("B270", "B180") for v in VARIANTS]
    jobs25 = [(b, v) for b in ("B360", "B180") for v in VARIANTS]
    print(f"[R13D Tasks 1&2] Running {len(jobs68)} ds003768 + {len(jobs25)} ds002725 centering variants (workers=8)...", flush=True)
    res: dict[str, dict[str, dict[str, Any]]] = {"ds003768": {"B270": {}, "B180": {}}, "ds002725": {"B360": {}, "B180": {}}}
    with ProcessPoolExecutor(max_workers=8, initializer=_init_w, initargs=(wb,)) as ex:
        futs = [ex.submit(_job_ds68, j) for j in jobs68] + [ex.submit(_job_ds25, j) for j in jobs25]
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            res[r["ds"]][r["budget"]][r["variant"]] = summarize_variant(r["arr"])
            res[r["ds"]][r["budget"]][r["variant"]]["gesvd_fallbacks"] = int(r["gesvd_fallbacks"])
            sv = res[r["ds"]][r["budget"]][r["variant"]]
            print(f"  [{i}/{len(futs)}] {r['ds']} {r['budget']} {r['variant']}: D={sv['D']['mean']:+.6f} D_cent={sv['D_centered']['mean']:+.6f} D_me={sv['D_mean_error']['mean']:+.6f} id_rel={sv['max_linear_mean_ident_rel']:.2e} gesvd_fb={sv['gesvd_fallbacks']}", flush=True)

    # Verify expected Task 1 unrounded anchors on orig_intercept
    anchors = {
        ("ds003768", "B270"): -0.000657,
        ("ds003768", "B180"): -0.001463,
        ("ds002725", "B360"): -0.006034,
        ("ds002725", "B180"): +0.004080,
    }
    anchor_checks = {}
    for (ds, b), exp in anchors.items():
        got = res[ds][b]["orig_intercept"]["D_centered"]["mean"]
        anchor_checks[f"{ds}_{b}"] = {"expected": exp, "observed": got, "abs_diff": abs(got - exp), "pass": abs(got - exp) <= 1e-6}

    out = {"schema": "icme-r13d-tasks1-2-mean-and-centering-v1", "created_utc": c.utc(), "wall_s": round(time.time() - t0, 2), "anchor_checks": anchor_checks, "results": res}
    c.write_json(OUT_DIR / "r13d_tasks1_2_mean_and_centering.json", out)
    print(f"R13D_TASKS1_2_DONE wall_s={out['wall_s']} anchors_all_pass={all(v['pass'] for v in anchor_checks.values())}", flush=True)


if __name__ == "__main__":
    main()
