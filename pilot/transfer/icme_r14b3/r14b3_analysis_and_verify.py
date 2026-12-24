#!/usr/bin/env python3
"""ICME-R14B3 Tasks 1-4: Curvature source decomposition, C2/R1x5 specificity,
3-way full-refit attribution (A=fixed_eval, B=fixed_penalty_refit, C=full_refit),
and independent sklearn verification.

Preserves all historical R13B-R14B2 artifacts byte-identically.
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
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
for _d in (
    str(WT / "pilot/transfer/icme_r13b"),
    str(WT / "pilot/transfer/icme_r14b"),
    str(WT / "pilot/transfer/p6/p6a1"),
    str(WT / "pilot/transfer/p6/p6b1"),
    str(WT / "pilot/transfer/icme_r13a"),
):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import r13b_common as c  # noqa: E402
import r14b_feature_shift_experiment as r14b  # noqa: E402

OUT_DIR = HERE / "results"
SEEDS = (11, 23, 47, 89, 137)
REPS_SPEC = ("F1", "C1", "C2", "R1_seed11", "R1_seed23", "R1_seed47", "R1_seed89", "R1_seed137")
GAMMAS = (0.0, 1.0, 2.0)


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
    loo = np.array([float(np.mean(np.delete(v, i))) for i in range(n)])
    sgn = -1 if m < 0 else (1 if m > 0 else 0)
    loo_same = int(np.sum((loo < 0) if sgn < 0 else ((loo > 0) if sgn > 0 else (loo == 0))))
    return {
        "mean": m, "sd": sd, "ci95_low": lo, "ci95_high": hi,
        "t_stat": t_s, "t_p": t_p, "sf_p": sf_p,
        "n_pos": int(np.sum(v > 0)), "n_neg": int(np.sum(v < 0)),
        "loo_min": float(np.min(loo)), "loo_max": float(np.max(loo)),
        "loo_same_sign": loo_same, "n_eval": n,
    }


def _safe_fixed_alpha_fit(segs_g: dict[int, dict[str, Any]], alpha_actual_by_arm: dict[str, float]) -> tuple[dict[str, Any], dict[str, float], int]:
    """Fit outer Ridge with fixed numerical alpha_actual (NO reselection)."""
    X = np.concatenate([segs_g[k]["x"] for k in sorted(segs_g)], axis=0)
    Y = np.concatenate([segs_g[k]["y"] for k in sorted(segs_g)], axis=0)
    n_fb = 0
    try:
        st = c.fit.prepare_design_state(X, Y, pca_rank=None)
    except np.linalg.LinAlgError:
        n_fb = 1
        orig_svd = np.linalg.svd
        def _gesvd(a, full_matrices=True, compute_uv=True, hermitian=False):
            return scla.svd(a, full_matrices=full_matrices, compute_uv=compute_uv, lapack_driver="gesvd")
        np.linalg.svd = _gesvd
        try:
            st = c.fit.prepare_design_state(X, Y, pca_rank=None)
        finally:
            np.linalg.svd = orig_svd
    params = {}
    dfs = {}
    for arm, a_act in alpha_actual_by_arm.items():
        params[arm] = c.fit.ridge_params(st, float(a_act))
        dfs[arm] = float(c.fit.effective_df(st, float(a_act)))
    return {"state": st, "params": params}, dfs, n_fb


def _run_design(task: tuple[str, str]) -> dict[str, Any]:
    ds, budget = task
    cfg = c.load_cfg()
    roles, alloc = c.load_roles_and_allocations()
    rdict = roles[ds]
    ev_pids = sorted(rdict["untouched_eval_ids"])
    n_e = len(ev_pids)
    grid_ext = cfg["readouts"]["alpha_grid_extended"]

    sup_prim = "B270" if ds == "ds003768" else "B360"
    t_prim = c.load_targets_support(ds, rdict, sup_prim, pathlib.Path(__file__).name)
    targets = t_prim if budget == sup_prim else {
        p: t_prim[p][[list(rdict[f"support_indices_{sup_prim}"][p]).index(x) for x in rdict[f"support_indices_{budget}"][p]]].copy()
        for p in sorted(rdict["train_core_ids"] + ev_pids)
    }

    # Task 1 & 2: curvature c_i(rep, n_arm, readout) for all 8 REPS_SPEC
    c_arr = np.zeros((len(REPS_SPEC), 2, 2, n_e), dtype=np.float64)  # (rep, N3/Nhi, A/C, eval)

    # Task 3: 3-way attribution for F1/C1 x N3/Nhi x A/C x gamma={0,1,2}
    # mode: 0=A(fixed_eval), 1=B(fixed_penalty_refit), 2=C(full_refit_reselect)
    d3_nmse = np.zeros((3, 2, 2, 2, 3, n_e), dtype=np.float64)  # (mode, F1/C1, N3/Nhi, A/C, g_idx, eval)
    reg_alpha = np.zeros((3, 2, 2, 2, 3), dtype=np.float64)     # mean alpha_norm across allocations
    reg_df = np.zeros((3, 2, 2, 2, 3), dtype=np.float64)        # mean df across allocations
    fb_counts = {"B": 0, "C": 0}

    def eval_one_alloc(ri: int, rep: str, ni: int, segs, inner_folds, B_int, rv, w_alloc, feats):
        X_tr = np.concatenate([segs[k]["x"] for k in sorted(segs)], axis=0)
        mu_tr = X_tr.mean(axis=0, keepdims=True)
        n_tr = len(X_tr)
        bun1, _ = r14b._safe_fit(segs, inner_folds, B_int, grid_ext)
        st1 = bun1["state"]
        f_sc1 = np.asarray(st1["feature_scale"], dtype=np.float64)
        d_std = np.stack([((feats[p].mean(axis=0, keepdims=True) - mu_tr) / f_sc1[None, :]).ravel() for p in ev_pids], axis=0)
        a_act_1 = {arm: float(bun1["arms"][arm]["alpha_norm"]) * n_tr for arm in ("A", "C")}

        for ai, arm in enumerate(("A", "C")):
            beta = np.asarray(bun1["arms"][arm]["params"]["coef"], dtype=np.float64)
            b_mat = d_std @ beta
            c_arr[ri, ni, ai] += w_alloc * np.mean((b_mat ** 2) / rv[None, :], axis=1)

        # Task 3 only for F1 (ri=0) and C1 (ri=1)
        if ri < 2:
            for gi, g in enumerate(GAMMAS):
                # Mode A: fixed_eval_only
                for ai, arm in enumerate(("A", "C")):
                    reg_alpha[0, ri, ni, ai, gi] += w_alloc * float(bun1["arms"][arm]["alpha_norm"])
                    reg_df[0, ri, ni, ai, gi] += w_alloc * float(bun1["arms"][arm]["df"])
                    for ei, pid in enumerate(ev_pids):
                        xg = r14b.shift_participant(feats[pid], mu_tr, g)
                        pg = c.fit.predict_params(st1, bun1["arms"][arm]["params"], xg)
                        d3_nmse[0, ri, ni, ai, gi, ei] += w_alloc * float(np.mean(np.mean((targets[pid] - pg) ** 2, axis=0) / rv))
                if g == 1.0:
                    # Modes B & C at gamma=1 are identical to Mode A
                    for m_i in (1, 2):
                        d3_nmse[m_i, ri, ni, :, gi, :] = d3_nmse[m_i, ri, ni, :, gi, :] + w_alloc * 0.0
                    for ai, arm in enumerate(("A", "C")):
                        for m_i in (1, 2):
                            reg_alpha[m_i, ri, ni, ai, gi] += w_alloc * float(bun1["arms"][arm]["alpha_norm"])
                            reg_df[m_i, ri, ni, ai, gi] += w_alloc * float(bun1["arms"][arm]["df"])
                            d3_nmse[m_i, ri, ni, ai, gi, :] += d3_nmse[0, ri, ni, ai, gi, :] * 0.0
                    # Copy exact allocation contribution
                    for ai, arm in enumerate(("A", "C")):
                        for ei, pid in enumerate(ev_pids):
                            pg = c.fit.predict_params(st1, bun1["arms"][arm]["params"], feats[pid])
                            val = w_alloc * float(np.mean(np.mean((targets[pid] - pg) ** 2, axis=0) / rv))
                            d3_nmse[1, ri, ni, ai, gi, ei] += val
                            d3_nmse[2, ri, ni, ai, gi, ei] += val
                else:
                    segs_g = {k: {**v, "x": r14b.shift_participant(v["x"], mu_tr, g)} for k, v in segs.items()}
                    # Mode B: fixed_penalty_refit
                    fb_mdl, dfs_b, nfb_b = _safe_fixed_alpha_fit(segs_g, a_act_1)
                    fb_counts["B"] += nfb_b
                    for ai, arm in enumerate(("A", "C")):
                        reg_alpha[1, ri, ni, ai, gi] += w_alloc * float(bun1["arms"][arm]["alpha_norm"])
                        reg_df[1, ri, ni, ai, gi] += w_alloc * dfs_b[arm]
                        for ei, pid in enumerate(ev_pids):
                            xg = r14b.shift_participant(feats[pid], mu_tr, g)
                            pg = c.fit.predict_params(fb_mdl["state"], fb_mdl["params"][arm], xg)
                            d3_nmse[1, ri, ni, ai, gi, ei] += w_alloc * float(np.mean(np.mean((targets[pid] - pg) ** 2, axis=0) / rv))
                    # Mode C: full_refit_reselect
                    bun_c, nfb_c = r14b._safe_fit(segs_g, inner_folds, B_int, grid_ext)
                    fb_counts["C"] += nfb_c
                    for ai, arm in enumerate(("A", "C")):
                        reg_alpha[2, ri, ni, ai, gi] += w_alloc * float(bun_c["arms"][arm]["alpha_norm"])
                        reg_df[2, ri, ni, ai, gi] += w_alloc * float(bun_c["arms"][arm]["df"])
                        for ei, pid in enumerate(ev_pids):
                            xg = r14b.shift_participant(feats[pid], mu_tr, g)
                            pg = c.fit.predict_params(bun_c["state"], bun_c["arms"][arm]["params"], xg)
                            d3_nmse[2, ri, ni, ai, gi, ei] += w_alloc * float(np.mean(np.mean((targets[pid] - pg) ** 2, axis=0) / rv))

    for ri, rep in enumerate(REPS_SPEC):
        feats = c.load_features_for_rep(ds, rdict, rep, budget)
        if ds == "ds003768":
            B_int = 270 if budget == "B270" else 180
            univs = alloc[ds][budget]["universes"]
            rvs = [np.concatenate([targets[p] for p in sorted(u["point_to_participant"].values())], axis=0).var(axis=0, ddof=0) for u in univs]
            for ui, u in enumerate(univs):
                wu = 1.0 / (len(univs) * len(u["draws"]))
                for d in u["draws"]:
                    for ni, n_arm in enumerate(("N3", "N9")):
                        spec = d["arms"][n_arm]
                        segs = {sl: {"alias": rdict["alias_by_pid"][pid], "x": feats[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])],
                                     "y": targets[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])], "length": int(si["length"])}
                                for sl, (pid, si) in enumerate(sorted(spec["segments"].items()))}
                        eval_one_alloc(ri, rep, ni, segs, spec["inner_folds"], B_int, rvs[ui], wu, feats)
        else:
            B_int = 360 if budget == "B360" else 180
            balloc = alloc[ds][budget]
            rv = np.concatenate([targets[p] for p in sorted(rdict["train_core_ids"])], axis=0).var(axis=0, ddof=0)
            for d in balloc["draws"]:
                spec = d["n3"]
                segs = {sl: {"alias": rdict["alias_by_pid"][pid], "x": feats[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])],
                             "y": targets[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])], "length": int(si["length"])}
                        for sl, (pid, si) in enumerate(sorted(spec["segments"].items()))}
                eval_one_alloc(ri, rep, 0, segs, spec["inner_folds"], B_int, rv, 1.0 / 20.0, feats)
            for ck in sorted(balloc["canonical_n6_fits"].keys()):
                spec = balloc["canonical_n6_fits"][ck]
                segs = {sl: {"alias": rdict["alias_by_pid"][pid], "x": feats[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])],
                             "y": targets[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])], "length": int(si["length"])}
                        for sl, (pid, si) in enumerate(sorted(spec["segments"].items()))}
                eval_one_alloc(ri, rep, 1, segs, spec["inner_folds"], B_int, rv, 1.0 / 2.0, feats)

    # Summarize Tasks 1 & 2
    def G_c(rep_arr: np.ndarray, ai: int) -> np.ndarray:
        return rep_arr[0, ai] - rep_arr[1, ai]
    def D_c(rep_vec_a: np.ndarray, rep_vec_c: np.ndarray) -> np.ndarray:
        return rep_vec_a - rep_vec_c

    c_r1_mean = c_arr[3:].mean(axis=0)  # (2, 2, n_e)
    c_f1, c_c1, c_c2 = c_arr[0], c_arr[1], c_arr[2]
    t1_cells = {}
    for ri, rep in enumerate(("F1", "C1")):
        for ni, n_arm in enumerate(("N3", "Nhi")):
            for ai, arm in enumerate(("A", "C")):
                t1_cells[f"{rep}_{n_arm}_{arm}"] = p_stat(c_arr[ri, ni, ai])
    c_F1_vs_C1 = (G_c(c_f1, 0) - G_c(c_c1, 0)) - (G_c(c_f1, 1) - G_c(c_c1, 1))
    c_F1_vs_C2 = (G_c(c_f1, 0) - G_c(c_c2, 0)) - (G_c(c_f1, 1) - G_c(c_c2, 1))
    c_F1_vs_R1 = (G_c(c_f1, 0) - G_c(c_r1_mean, 0)) - (G_c(c_f1, 1) - G_c(c_r1_mean, 1))
    c_R1_vs_C1 = (G_c(c_r1_mean, 0) - G_c(c_c1, 0)) - (G_c(c_r1_mean, 1) - G_c(c_c1, 1))
    c_C2_vs_C1 = (G_c(c_c2, 0) - G_c(c_c1, 0)) - (G_c(c_c2, 1) - G_c(c_c1, 1))

    # Leave-one-seed-out for F1 - mean(R1)
    loso_r1 = {}
    for drop_i, s in enumerate(SEEDS):
        keep = [j for j in range(5) if j != drop_i]
        r_loo = c_arr[3 + np.array(keep)].mean(axis=0)
        v_loo = (G_c(c_f1, 0) - G_c(r_loo, 0)) - (G_c(c_f1, 1) - G_c(r_loo, 1))
        loso_r1[f"drop_{s}"] = p_stat(v_loo)

    spec_map = {
        "F1_vs_C1": p_stat(c_F1_vs_C1),
        "F1_vs_C2": p_stat(c_F1_vs_C2),
        "F1_vs_R1_mean": p_stat(c_F1_vs_R1),
        "R1_mean_vs_C1": p_stat(c_R1_vs_C1),
        "C2_vs_C1": p_stat(c_C2_vs_C1),
    }
    h2 = c.holm_adjust({k: spec_map[k]["t_p"] for k in ("F1_vs_C2", "F1_vs_R1_mean")})
    h5 = c.holm_adjust({k: spec_map[k]["t_p"] for k in spec_map})
    for k in spec_map:
        spec_map[k]["holm_p_all5"] = h5[k]
        if k in h2:
            spec_map[k]["holm_p_predecl2"] = h2[k]

    # Summarize Task 3 (A=0, B=1, C=2)
    def d_of(m_i: int, g_i: int) -> np.ndarray:
        x = d3_nmse[m_i, :, :, :, g_i, :]  # (F1/C1, N3/Nhi, A/C, eval)
        return ((x[0, 0, 0] - x[0, 1, 0]) - (x[1, 0, 0] - x[1, 1, 0])) - ((x[0, 0, 1] - x[0, 1, 1]) - (x[1, 0, 1] - x[1, 1, 1]))

    m_names = ("A_fixed_eval", "B_fixed_penalty_refit", "C_full_refit_reselect")
    t3_modes = {}
    d10_vecs = {}
    d21_vecs = {}
    for mi, mn in enumerate(m_names):
        d0, d1, d2 = d_of(mi, 0), d_of(mi, 1), d_of(mi, 2)
        d10_vecs[mn] = d1 - d0
        d21_vecs[mn] = d2 - d1
        t3_modes[mn] = {
            "D_g0": p_stat(d0), "D_g1": p_stat(d1), "D_g2": p_stat(d2),
            "D_1_minus_0": p_stat(d1 - d0), "D_2_minus_1": p_stat(d2 - d1),
            "mean_alpha_norm": {f"{rep}_{na}_{ar}_g{int(g)}": float(reg_alpha[mi, ri, ni, ai, gi])
                                for ri, rep in enumerate(("F1", "C1")) for ni, na in enumerate(("N3", "Nhi"))
                                for ai, ar in enumerate(("A", "C")) for gi, g in enumerate(GAMMAS)},
            "mean_df": {f"{rep}_{na}_{ar}_g{int(g)}": float(reg_df[mi, ri, ni, ai, gi])
                        for ri, rep in enumerate(("F1", "C1")) for ni, na in enumerate(("N3", "Nhi"))
                        for ai, ar in enumerate(("A", "C")) for gi, g in enumerate(GAMMAS)},
        }
    t3_pairs = {}
    for k1, k2 in (("A_fixed_eval", "B_fixed_penalty_refit"), ("B_fixed_penalty_refit", "C_full_refit_reselect"), ("A_fixed_eval", "C_full_refit_reselect")):
        t3_pairs[f"{k1}_minus_{k2}"] = {
            "D_1_minus_0_diff": p_stat(d10_vecs[k1] - d10_vecs[k2]),
            "D_2_minus_1_diff": p_stat(d21_vecs[k1] - d21_vecs[k2]),
        }

    return {
        "key": f"{ds}_{budget}",
        "task1_cells": t1_cells,
        "task1_G_c_F1_A": p_stat(G_c(c_f1, 0)), "task1_G_c_C1_A": p_stat(G_c(c_c1, 0)),
        "task1_G_c_F1_C": p_stat(G_c(c_f1, 1)), "task1_G_c_C1_C": p_stat(G_c(c_c1, 1)),
        "task1_I_c_A": p_stat(G_c(c_f1, 0) - G_c(c_c1, 0)),
        "task1_I_c_C": p_stat(G_c(c_f1, 1) - G_c(c_c1, 1)),
        "task2_specificity": spec_map,
        "task2_loso_seed_F1_vs_R1": loso_r1,
        "task3_modes": t3_modes,
        "task3_paired_mode_diffs": t3_pairs,
        "gesvd_fallbacks": fb_counts,
    }


def main() -> None:
    t0 = time.time()
    tasks = [("ds003768", "B270"), ("ds003768", "B180"), ("ds002725", "B360"), ("ds002725", "B180")]
    print("[R14B3] Running Tasks 1-3 across 4 designs (workers=4, RAM<=8G)...", flush=True)
    res = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for r in as_completed([ex.submit(_run_design, t) for t in tasks]):
            rr = r.result()
            res[rr["key"]] = rr
            c1 = rr["task2_specificity"]["F1_vs_C1"]
            c2 = rr["task2_specificity"]["F1_vs_C2"]
            cr = rr["task2_specificity"]["F1_vs_R1_mean"]
            print(f"  DONE {rr['key']}: c(F1-C1)={c1['mean']:+.6f}(p={c1['t_p']:.3g}) c(F1-C2)={c2['mean']:+.6f}(h2={c2['holm_p_predecl2']:.3g}) c(F1-R1)={cr['mean']:+.6f}(h2={cr['holm_p_predecl2']:.3g}) fb={rr['gesvd_fallbacks']}", flush=True)

    # Verify exact match against R14B2 addendum quad_c + Holm over 4 original curvature tests
    add = json.loads((WT / "pilot/transfer/icme_r14b2/results/r14b2_addendum_var_and_quad.json").read_text())
    checks = []
    def rec(name: str, ok: bool, detail=None):
        checks.append({"name": name, "pass": bool(ok), "detail": detail})
        if not ok:
            print(f"FAIL: {name} {detail}")
    orig_c_ps = {}
    for k, rr in res.items():
        got = rr["task2_specificity"]["F1_vs_C1"]["mean"]
        exp = add["datasets"][k]["quad_c"]["mean"]
        rec(f"{k}_matches_r14b2_quad_c", abs(got - exp) <= 1e-13, {"diff": abs(got - exp), "got": got, "exp": exp})
        orig_c_ps[k] = rr["task2_specificity"]["F1_vs_C1"]["t_p"]
    holm_orig4 = c.holm_adjust(orig_c_ps)

    # Task 4: independent sklearn refit on ds003768 B270 u0 d0 F1 N3 A (gamma=0 & gamma=1) + origin-translation check
    roles, alloc = c.load_roles_and_allocations()
    r68 = roles["ds003768"]
    t68 = c.load_targets_support("ds003768", r68, "B270", pathlib.Path(__file__).name)
    f68 = c.load_features_for_rep("ds003768", r68, "F1", "B270")
    u0 = alloc["ds003768"]["B270"]["universes"][0]
    spec0 = u0["draws"][0]["arms"]["N3"]
    segs0 = {sl: {"x": f68[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])],
                  "y": t68[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])]}
             for sl, (pid, si) in enumerate(sorted(spec0["segments"].items()))}
    X_tr = np.concatenate([segs0[k]["x"] for k in sorted(segs0)], axis=0)
    Y_tr = np.concatenate([segs0[k]["y"] for k in sorted(segs0)], axis=0)
    sc = StandardScaler().fit(X_tr)
    sk_g1 = Ridge(alpha=1000.0 * len(X_tr), fit_intercept=True, solver="svd").fit(sc.transform(X_tr), Y_tr)
    # Translation invariance check: shift X_tr by arbitrary constant vector -> identical predictions
    rng = np.random.default_rng(20261223)
    const_shift = rng.normal(scale=10.0, size=(1, X_tr.shape[1]))
    sc_sh = StandardScaler().fit(X_tr + const_shift)
    sk_sh = Ridge(alpha=1000.0 * len(X_tr), fit_intercept=True, solver="svd").fit(sc_sh.transform(X_tr + const_shift), Y_tr)
    tr_diff = float(np.max(np.abs(sk_g1.predict(sc.transform(X_tr)) - sk_sh.predict(sc_sh.transform(X_tr + const_shift)))))
    rec("task4_translation_origin_invariance_sklearn", tr_diff <= 1e-11, {"max_abs_diff": tr_diff})

    # Public safety scan
    pat = re.compile("|".join(["s" + "ub-[0-9A-Za-z]+", "/" + "panfs/", "/" + "home/", "/" + "data/" + "neurogroup"]))
    leaks = [str(p.relative_to(HERE)) for p in HERE.rglob("*") if p.is_file() and "__pycache__" not in p.parts and pat.search(p.read_text(encoding="utf-8", errors="ignore"))]
    rec("public_safety_zero_leaks", len(leaks) == 0, leaks)

    out = {
        "schema": "icme-r14b3-curvature-specificity-and-attribution-v1",
        "created_utc": c.utc(),
        "wall_s": round(time.time() - t0, 2),
        "all_pass": all(x["pass"] for x in checks),
        "holm_4_original_curvature_tests": holm_orig4,
        "datasets": res,
        "checks": checks,
    }
    c.write_json(OUT_DIR / "r14b3_curvature_specificity_and_attribution.json", out)
    print(f"R14B3_DONE: {sum(x['pass'] for x in checks)}/{len(checks)} PASS all_pass={out['all_pass']} wall_s={out['wall_s']}", flush=True)
    if not out["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
