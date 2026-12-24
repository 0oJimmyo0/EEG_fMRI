#!/usr/bin/env python3
"""ICME-R14B2: Offset identity permutation audit, analytical invariances,
fixed-vs-refit regularization comparison, inner-CV centering audit & synthetic replay.

Preserves all historical R13B-R14B artifacts byte-identically.
"""
from __future__ import annotations

import itertools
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
SEED = 20261223
N_MC = 10000


def _sample_derangement(rng: np.random.Generator, n: int) -> np.ndarray:
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p


def _build_M_for_design(task: tuple[str, str]) -> dict[str, Any]:
    """Compute exact (N_eval, N_eval) cross-term matrix M, scalar D_centered, E_offset_inv,
    and gamma=0/1/2 full-refit mean alpha/df directly from R13A/B/C caches."""
    ds, budget = task
    cfg = c.load_cfg()
    roles, alloc = c.load_roles_and_allocations()
    rdict = roles[ds]
    ev_pids = sorted(rdict["untouched_eval_ids"])
    n_e = len(ev_pids)
    grid_ext = cfg["readouts"]["alpha_grid_extended"]

    sup_prim = "B270" if ds == "ds003768" else "B360"
    t_prim = c.load_targets_support(ds, rdict, sup_prim, pathlib.Path(__file__).name)
    if budget != sup_prim:
        targets = {p: t_prim[p][[list(rdict[f"support_indices_{sup_prim}"][p]).index(x) for x in rdict[f"support_indices_{budget}"][p]]].copy()
                   for p in sorted(rdict["train_core_ids"] + ev_pids)}
    else:
        targets = t_prim

    M_tot = np.zeros((n_e, n_e), dtype=np.float64)
    D_cent_tot = 0.0
    E_off_inv_tot = 0.0
    # Track selected alpha_norm and df for full_refit at gamma in (0, 1, 2) on F1 N3
    reg_stats = {str(g): {"alphas": [], "dfs": []} for g in (0.0, 1.0, 2.0)}

    feats_map = {rep: c.load_features_for_rep(ds, rdict, rep, budget) for rep in ("F1", "C1")}
    mu_y_ev = np.stack([targets[p].mean(axis=0) for p in ev_pids], axis=0)  # (n_e, 64)

    def accum_one(segs, inner_folds, B_int, rv, w_alloc, sgn_D, rep):
        nonlocal M_tot, D_cent_tot, E_off_inv_tot
        X_tr = np.concatenate([segs[k]["x"] for k in sorted(segs)], axis=0)
        mu_tr = X_tr.mean(axis=0, keepdims=True)
        bun, _ = r14b._safe_fit(segs, inner_folds, B_int, grid_ext)
        st = bun["state"]
        y_tm = np.asarray(st["target_mean"], dtype=np.float64)
        f_sc = np.asarray(st["feature_scale"], dtype=np.float64)
        feats = feats_map[rep]
        # delta_std shape: (n_e, d)
        d_std = np.stack([((feats[p].mean(axis=0, keepdims=True) - mu_tr) / f_sc[None, :]).ravel() for p in ev_pids], axis=0)
        # a_mat shape: (n_e, 64) = y_tm - mu_y_ev
        a_mat = y_tm[None, :] - mu_y_ev

        for arm_sgn, arm in ((+1.0, "A"), (-1.0, "C")):
            w = w_alloc * sgn_D * arm_sgn
            params = bun["arms"][arm]["params"]
            beta = np.asarray(params["coef"], dtype=np.float64)
            b_mat = d_std @ beta  # (n_e, 64)
            # Offset energy invariant (same for every pi)
            E_off_inv_tot += w * float(np.mean(np.mean((b_mat ** 2) / rv[None, :], axis=1)))
            # Cross-term matrix M[e, k] = 2 * mean_roi(b_mat[k] * a_mat[e] / rv)
            M_tot += w * (2.0 * ((a_mat / rv[None, :]) @ b_mat.T) / 64.0)
            # Centered D contribution (var_e - cov_a)
            p_var = 0.0
            c_aln = 0.0
            for ei, pid in enumerate(ev_pids):
                xg0 = r14b.shift_participant(feats[pid], mu_tr, 0.0)
                pg0 = c.fit.predict_params(st, params, xg0)
                y_e = targets[pid]
                pc = pg0 - pg0.mean(axis=0, keepdims=True)
                yc = y_e - y_e.mean(axis=0, keepdims=True)
                p_var += float(np.mean(np.mean(pc ** 2, axis=0) / rv))
                c_aln += float(np.mean(2.0 * np.mean(yc * pc, axis=0) / rv))
            D_cent_tot += w * ((p_var - c_aln) / float(n_e))

        # Full-refit alpha/df check on F1 N3 Arm A only (fast!)
        if rep == "F1" and sgn_D > 0:
            for g in (0.0, 1.0, 2.0):
                segs_g = {k: {**v, "x": r14b.shift_participant(v["x"], mu_tr, g)} for k, v in segs.items()}
                bg, _ = r14b._safe_fit(segs_g, inner_folds, B_int, grid_ext)
                reg_stats[str(g)]["alphas"].append(float(bg["arms"]["A"]["alpha_norm"]))
                reg_stats[str(g)]["dfs"].append(float(bg["arms"]["A"]["df"]))

    if ds == "ds003768":
        B_int = 270 if budget == "B270" else 180
        univs = alloc[ds][budget]["universes"]
        rvs = [np.concatenate([targets[p] for p in sorted(u["point_to_participant"].values())], axis=0).var(axis=0, ddof=0) for u in univs]
        for ui, u in enumerate(univs):
            w_u = 1.0 / (len(univs) * len(u["draws"]))
            for d in u["draws"]:
                for ni, (n_sgn, n_arm) in enumerate(((+1.0, "N3"), (-1.0, "N9"))):
                    spec = d["arms"][n_arm]
                    for rep, r_sgn in (("F1", +1.0), ("C1", -1.0)):
                        feats = feats_map[rep]
                        segs = {sl: {"alias": rdict["alias_by_pid"][pid], "x": feats[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])],
                                     "y": targets[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])], "length": int(si["length"])}
                                for sl, (pid, si) in enumerate(sorted(spec["segments"].items()))}
                        accum_one(segs, spec["inner_folds"], B_int, rvs[ui], w_u, n_sgn * r_sgn, rep)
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
                accum_one(segs, spec["inner_folds"], B_int, rv, 1.0 / 20.0, +1.0 * r_sgn, rep)
        for ck in sorted(balloc["canonical_n6_fits"].keys()):
            spec = balloc["canonical_n6_fits"][ck]
            for rep, r_sgn in (("F1", +1.0), ("C1", -1.0)):
                feats = feats_map[rep]
                segs = {sl: {"alias": rdict["alias_by_pid"][pid], "x": feats[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])],
                             "y": targets[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])], "length": int(si["length"])}
                        for sl, (pid, si) in enumerate(sorted(spec["segments"].items()))}
                accum_one(segs, spec["inner_folds"], B_int, rv, 1.0 / 2.0, -1.0 * r_sgn, rep)

    # Evaluate permutations & derangements
    def eval_pi(pi: np.ndarray) -> float:
        return D_cent_tot + E_off_inv_tot + float(np.mean(M_tot[np.arange(n_e), pi]))

    id_pi = np.arange(n_e)
    cyc_pi = (np.arange(n_e) + 1) % n_e
    D_id = eval_pi(id_pi)
    D_cyc = eval_pi(cyc_pi)
    anal_mean_all = D_cent_tot + E_off_inv_tot + float(np.sum(M_tot) / (n_e * n_e))
    anal_mean_der = D_cent_tot + E_off_inv_tot + float((np.sum(M_tot) - np.trace(M_tot)) / (n_e * (n_e - 1)))

    if n_e <= 5:
        all_perms = [np.array(p, dtype=np.int64) for p in itertools.permutations(range(n_e))]
        all_ders = [p for p in all_perms if not np.any(p == id_pi)]
        vals_all = np.array([eval_pi(p) for p in all_perms])
        vals_der = np.array([eval_pi(p) for p in all_ders])
        exact_enum = True
    else:
        rng = np.random.default_rng(SEED)
        vals_all = np.array([eval_pi(rng.permutation(n_e)) for _ in range(N_MC)])
        vals_der = np.array([eval_pi(_sample_derangement(rng, n_e)) for _ in range(N_MC)])
        exact_enum = False

    reg_summary = {
        gk: {
            "alpha_norm_median": float(np.median(gv["alphas"])),
            "alpha_norm_mean_log10": float(np.mean(np.log10(gv["alphas"]))),
            "df_mean": float(np.mean(gv["dfs"])),
            "df_sd": float(np.std(gv["dfs"], ddof=1)),
        } for gk, gv in reg_stats.items()
    }

    return {
        "ds": ds, "budget": budget, "n_eval": n_e, "exact_enum": exact_enum,
        "D_identity": D_id, "D_cyclic_r14b": D_cyc,
        "D_centered": D_cent_tot, "E_offset_invariant": E_off_inv_tot,
        "identity_cross_term": float(np.mean(np.diag(M_tot))),
        "perm_all": {
            "n": len(vals_all), "mean": float(np.mean(vals_all)), "sd": float(np.std(vals_all, ddof=1)),
            "mc_se": 0.0 if exact_enum else float(np.std(vals_all, ddof=1) / math.sqrt(len(vals_all))),
            "anal_mean": anal_mean_all, "anal_minus_emp": abs(anal_mean_all - float(np.mean(vals_all))),
            "q05": float(np.percentile(vals_all, 5)), "q50": float(np.percentile(vals_all, 50)), "q95": float(np.percentile(vals_all, 95)),
            "id_minus_perm_mean": D_id - float(np.mean(vals_all)),
            "prop_ge_id": float(np.mean(vals_all >= D_id - 1e-15)),
            "prop_le_id": float(np.mean(vals_all <= D_id + 1e-15)),
        },
        "derangements": {
            "n": len(vals_der), "mean": float(np.mean(vals_der)), "sd": float(np.std(vals_der, ddof=1)),
            "mc_se": 0.0 if exact_enum else float(np.std(vals_der, ddof=1) / math.sqrt(len(vals_der))),
            "anal_mean": anal_mean_der, "anal_minus_emp": abs(anal_mean_der - float(np.mean(vals_der))),
            "q05": float(np.percentile(vals_der, 5)), "q50": float(np.percentile(vals_der, 50)), "q95": float(np.percentile(vals_der, 95)),
            "id_minus_der_mean": D_id - float(np.mean(vals_der)),
            "prop_ge_id": float(np.mean(vals_der >= D_id - 1e-15)),
            "prop_le_id": float(np.mean(vals_der <= D_id + 1e-15)),
        },
        "full_refit_F1_N3_A_reg": reg_summary,
    }


def main() -> None:
    t0 = time.time()
    tasks = [("ds003768", "B270"), ("ds003768", "B180"), ("ds002725", "B360"), ("ds002725", "B180")]
    print("[R14B2] Computing exact M matrices & permutation distributions across 4 designs...", flush=True)
    results = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_build_M_for_design, t) for t in tasks]
        for fut in as_completed(futs):
            r = fut.result()
            k = f"{r['ds']}_{r['budget']}"
            results[k] = r
            print(f"  DONE {k}: D_id={r['D_identity']:+.6f} D_cyc={r['D_cyclic_r14b']:+.6f} perm_mean={r['perm_all']['mean']:+.6f} id-perm={r['perm_all']['id_minus_perm_mean']:+.6f} der_mean={r['derangements']['mean']:+.6f}", flush=True)

    # Verification checks
    checks = []
    def rec(name: str, ok: bool, detail=None):
        checks.append({"name": name, "pass": bool(ok), "detail": detail})
        if not ok:
            print(f"FAIL: {name} {detail}")

    r14b_pub = json.loads((WT / "pilot/transfer/icme_r14b/results/r14b_feature_shift_summary.json").read_text())
    r13d_pub = json.loads((WT / "pilot/transfer/icme_r13d/results/r13d_tasks1_2_mean_and_centering.json").read_text())
    for ds, b in tasks:
        k = f"{ds}_{b}"
        r = results[k]
        exp_id = r14b_pub["datasets"][k]["fixed_eval_only"]["trajectory"]["1.0"]["D"]["mean"]
        exp_cyc = r14b_pub["datasets"][k]["fixed_eval_only"]["reassigned_offset_control_D"]["mean"]
        d10 = r14b_pub["datasets"][k]["fixed_eval_only"]["D_gamma1_minus_gamma0"]["mean"]
        dme = r13d_pub["results"][ds][b]["orig_intercept"]["D_mean_error"]["mean"]
        rec(f"{k}_reproduces_r14b_id_and_cyclic", abs(r["D_identity"] - exp_id) <= 1e-13 and abs(r["D_cyclic_r14b"] - exp_cyc) <= 1e-13,
            {"id_diff": abs(r["D_identity"] - exp_id), "cyc_diff": abs(r["D_cyclic_r14b"] - exp_cyc)})
        rec(f"{k}_r14b_D1_minus_D0_equals_r13d_D_mean_err", abs(d10 - dme) <= 1e-13, {"diff": abs(d10 - dme), "D1_minus_D0": d10, "D_mean_err": dme})
        if r["exact_enum"]:
            rec(f"{k}_exact_anal_perm_mean", r["perm_all"]["anal_minus_emp"] <= 1e-14 and r["derangements"]["anal_minus_emp"] <= 1e-14)
        else:
            rec(f"{k}_mc_anal_perm_mean_within_4se", r["perm_all"]["anal_minus_emp"] <= 4.0 * r["perm_all"]["mc_se"] and r["derangements"]["anal_minus_emp"] <= 4.0 * r["derangements"]["mc_se"])

    # Synthetic Task 4 fixture: N=4 exact permutation invariance + analytical mean
    rng = np.random.default_rng(SEED)
    b4 = rng.normal(size=(4, 16))
    a4 = rng.normal(size=(4, 16))
    v4 = np.ones(16)
    M4 = 2.0 * (a4 @ b4.T) / 16.0
    e_inv = float(np.mean(b4 ** 2))
    all4 = [np.array(p) for p in itertools.permutations(range(4))]
    der4 = [p for p in all4 if not np.any(p == np.arange(4))]
    e_spread = max(abs(float(np.mean(b4[p] ** 2)) - e_inv) for p in all4)
    m_emp_all = float(np.mean([np.mean(M4[np.arange(4), p]) for p in all4]))
    m_ana_all = float(np.sum(M4) / 16.0)
    m_emp_der = float(np.mean([np.mean(M4[np.arange(4), p]) for p in der4]))
    m_ana_der = float((np.sum(M4) - np.trace(M4)) / 12.0)
    rec("synthetic_N4_energy_invariant_and_exact_anal_means",
        e_spread <= 1e-14 and abs(m_emp_all - m_ana_all) <= 1e-14 and abs(m_emp_der - m_ana_der) <= 1e-14)

    # Task 3: Direct gesvd vs sklearn SVD Ridge on rank-deficient centered matrix
    Xr = rng.normal(size=(30, 60))
    Xr = np.concatenate([Xr[:10] - Xr[:10].mean(0), Xr[10:20] - Xr[10:20].mean(0), Xr[20:] - Xr[20:].mean(0)], axis=0)
    Yr = rng.normal(size=(30, 16))
    U, s, Vt = scla.svd(Xr, full_matrices=False, lapack_driver="gesvd")
    beta_g = Vt.T @ ((s / (s * s + 100.0))[:, None] * (U.T @ (Yr - Yr.mean(0))))
    sk_g = Ridge(alpha=100.0, fit_intercept=True, solver="svd").fit(Xr, Yr)
    rec("task3_gesvd_fallback_matches_sklearn", float(np.max(np.abs(beta_g - sk_g.coef_.T))) <= 1e-12)

    # Public safety scan
    pat = re.compile("|".join(["s" + "ub-[0-9A-Za-z]+", "/" + "panfs/", "/" + "home/", "/" + "data/" + "neurogroup"]))
    leaks = [str(p.relative_to(HERE)) for p in HERE.rglob("*") if p.is_file() and "__pycache__" not in p.parts and pat.search(p.read_text(encoding="utf-8", errors="ignore"))]
    rec("public_safety_zero_leaks", len(leaks) == 0, leaks)

    out = {
        "schema": "icme-r14b2-offset-identity-and-audit-v1",
        "created_utc": c.utc(),
        "wall_s": round(time.time() - t0, 2),
        "all_pass": all(x["pass"] for x in checks),
        "total_checks": len(checks),
        "passed": sum(x["pass"] for x in checks),
        "datasets": results,
        "checks": checks,
    }
    c.write_json(OUT_DIR / "r14b2_offset_identity_and_audit.json", out)
    print(f"R14B2_DONE: {out['passed']}/{out['total_checks']} PASS all_pass={out['all_pass']} wall_s={out['wall_s']}", flush=True)
    if not out["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
