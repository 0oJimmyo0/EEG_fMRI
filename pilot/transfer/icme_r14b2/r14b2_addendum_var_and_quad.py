#!/usr/bin/env python3
"""ICME-R14B2 Additive Addendum: Exact permutation variance & participant-level
quadratic coefficients D_i(gamma) = a_i + b_i*gamma + c_i*gamma^2.

Preserves all existing R14B2 outputs byte-identically.
"""
from __future__ import annotations

import itertools
import json
import math
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np
from scipy import stats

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


def exact_perm_var(M: np.ndarray) -> float:
    """Exact Var_{pi in Unif(S_N)}(mean_e M[e, pi(e)])."""
    n = M.shape[0]
    r_m = M.mean(axis=1, keepdims=True)
    c_m = M.mean(axis=0, keepdims=True)
    g_m = M.mean()
    R = M - r_m - c_m + g_m
    return float(np.sum(R * R) / (n * n * (n - 1)))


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
    feats_map = {rep: c.load_features_for_rep(ds, rdict, rep, budget) for rep in ("F1", "C1")}
    mu_y_ev = np.stack([targets[p].mean(axis=0) for p in ev_pids], axis=0)

    M_tot = np.zeros((n_e, n_e), dtype=np.float64)
    a_vec = np.zeros(n_e, dtype=np.float64)
    b_vec = np.zeros(n_e, dtype=np.float64)
    c_vec = np.zeros(n_e, dtype=np.float64)

    def acc(segs, inner_folds, B_int, rv, w_alloc, sgn_D, rep):
        nonlocal M_tot, a_vec, b_vec, c_vec
        X_tr = np.concatenate([segs[k]["x"] for k in sorted(segs)], axis=0)
        mu_tr = X_tr.mean(axis=0, keepdims=True)
        bun, _ = r14b._safe_fit(segs, inner_folds, B_int, grid_ext)
        st = bun["state"]
        y_tm = np.asarray(st["target_mean"], dtype=np.float64)
        f_sc = np.asarray(st["feature_scale"], dtype=np.float64)
        feats = feats_map[rep]
        d_std = np.stack([((feats[p].mean(axis=0, keepdims=True) - mu_tr) / f_sc[None, :]).ravel() for p in ev_pids], axis=0)
        ym_diff = y_tm[None, :] - mu_y_ev  # (n_e, 64)
        for arm_sgn, arm in ((+1.0, "A"), (-1.0, "C")):
            w = w_alloc * sgn_D * arm_sgn
            params = bun["arms"][arm]["params"]
            beta = np.asarray(params["coef"], dtype=np.float64)
            b_mat = d_std @ beta  # (n_e, 64)
            M_tot += w * (2.0 * ((ym_diff / rv[None, :]) @ b_mat.T) / 64.0)
            # Quadratic coeffs of NMSE_e(gamma) = a_e + b_e*gamma + c_e*gamma^2
            c_e = np.mean((b_mat ** 2) / rv[None, :], axis=1)
            b_e = np.mean(2.0 * b_mat * ym_diff / rv[None, :], axis=1)
            a_e = np.zeros(n_e, dtype=np.float64)
            for ei, pid in enumerate(ev_pids):
                p0 = c.fit.predict_params(st, params, r14b.shift_participant(feats[pid], mu_tr, 0.0))
                a_e[ei] = float(np.mean(np.mean((targets[pid] - p0) ** 2, axis=0) / rv))
            a_vec += w * a_e
            b_vec += w * b_e
            c_vec += w * c_e

    if ds == "ds003768":
        B_int = 270 if budget == "B270" else 180
        univs = alloc[ds][budget]["universes"]
        rvs = [np.concatenate([targets[p] for p in sorted(u["point_to_participant"].values())], axis=0).var(axis=0, ddof=0) for u in univs]
        for ui, u in enumerate(univs):
            wu = 1.0 / (len(univs) * len(u["draws"]))
            for d in u["draws"]:
                for n_sgn, n_arm in ((+1.0, "N3"), (-1.0, "N9")):
                    spec = d["arms"][n_arm]
                    for rep, r_sgn in (("F1", +1.0), ("C1", -1.0)):
                        feats = feats_map[rep]
                        segs = {sl: {"alias": rdict["alias_by_pid"][pid], "x": feats[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])],
                                     "y": targets[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])], "length": int(si["length"])}
                                for sl, (pid, si) in enumerate(sorted(spec["segments"].items()))}
                        acc(segs, spec["inner_folds"], B_int, rvs[ui], wu, n_sgn * r_sgn, rep)
    else:
        B_int = 360 if budget == "B360" else 180
        balloc = alloc[ds][budget]
        rv = np.concatenate([targets[p] for p in sorted(rdict["train_core_ids"])], axis=0).var(axis=0, ddof=0)
        for d in balloc["draws"]:
            spec = d["n3"]
            for rep, r_sgn in (("F1", +1.0), ("C1", -1.0)):
                feats = feats_map[rep]
                segs = {sl: {"alias": rdict["alias_by_pid"][pid], "x": feats[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])],
                             "y": targets[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])], "length": int(si["length"])}
                        for sl, (pid, si) in enumerate(sorted(spec["segments"].items()))}
                acc(segs, spec["inner_folds"], B_int, rv, 1.0 / 20.0, +1.0 * r_sgn, rep)
        for ck in sorted(balloc["canonical_n6_fits"].keys()):
            spec = balloc["canonical_n6_fits"][ck]
            for rep, r_sgn in (("F1", +1.0), ("C1", -1.0)):
                feats = feats_map[rep]
                segs = {sl: {"alias": rdict["alias_by_pid"][pid], "x": feats[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])],
                             "y": targets[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])], "length": int(si["length"])}
                        for sl, (pid, si) in enumerate(sorted(spec["segments"].items()))}
                acc(segs, spec["inner_folds"], B_int, rv, 1.0 / 2.0, -1.0 * r_sgn, rep)

    anal_var = exact_perm_var(M_tot)
    anal_sd = math.sqrt(anal_var)
    return {
        "key": f"{ds}_{budget}",
        "anal_perm_var": anal_var,
        "anal_perm_sd": anal_sd,
        "quad_a": p_stat(a_vec),
        "quad_b": p_stat(b_vec),
        "quad_c": p_stat(c_vec),
    }


def main() -> None:
    t0 = time.time()
    # Verify exact_perm_var on exhaustive N=4 fixture
    rng = np.random.default_rng(20261223)
    M4 = rng.normal(size=(4, 4))
    emp_v4 = float(np.var([np.mean(M4[np.arange(4), np.array(p)]) for p in itertools.permutations(range(4))], ddof=0))
    ana_v4 = exact_perm_var(M4)
    assert abs(emp_v4 - ana_v4) <= 1e-14, (emp_v4, ana_v4)

    tasks = [("ds003768", "B270"), ("ds003768", "B180"), ("ds002725", "B360"), ("ds002725", "B180")]
    res = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for r in ex.map(_run_design, tasks):
            res[r["key"]] = r
    prev = json.loads((OUT_DIR / "r14b2_offset_identity_and_audit.json").read_text())
    checks = {}
    for k, r in res.items():
        emp_sd = prev["datasets"][k]["perm_all"]["sd"]
        diff_sd = abs(r["anal_perm_sd"] - emp_sd)
        exact = prev["datasets"][k]["exact_enum"]
        # Population SD vs sample SD for exact enum
        n_p = prev["datasets"][k]["perm_all"]["n"]
        emp_pop_sd = emp_sd * math.sqrt((n_p - 1) / n_p)
        checks[k] = {"anal_sd": r["anal_perm_sd"], "emp_pop_sd": emp_pop_sd, "abs_diff": abs(r["anal_perm_sd"] - emp_pop_sd), "exact_enum": exact}
        print(f"  {k}: anal_sd={r['anal_perm_sd']:.6f} vs emp_pop_sd={emp_pop_sd:.6f} (diff={abs(r['anal_perm_sd']-emp_pop_sd):.2e}) | b={r['quad_b']['mean']:+.6f}(p={r['quad_b']['t_p']:.3g}) c={r['quad_c']['mean']:+.6f}(p={r['quad_c']['t_p']:.3g})", flush=True)

    out = {
        "schema": "icme-r14b2-addendum-var-and-quad-v1",
        "created_utc": c.utc(),
        "wall_s": round(time.time() - t0, 2),
        "synthetic_N4_var_diff": abs(emp_v4 - ana_v4),
        "variance_checks": checks,
        "datasets": res,
    }
    c.write_json(OUT_DIR / "r14b2_addendum_var_and_quad.json", out)
    print(f"R14B2_ADDENDUM_DONE wall_s={out['wall_s']}", flush=True)


if __name__ == "__main__":
    main()
