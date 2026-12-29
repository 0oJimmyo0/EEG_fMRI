#!/usr/bin/env python3
"""ICME-R12G deterministic analytical/implementation verification (pre-freeze tests only)."""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12g_common as rc  # noqa: E402
import r12g_engine as eng  # noqa: E402
import r12g_dgp as dgp  # noqa: E402


class Checks:
    def __init__(self): self.items = []
    def check(self, name, cond, detail=None):
        ok = bool(cond)
        self.items.append({"name": name, "pass": ok, "detail": detail})
        if not ok:
            print(f"[FAIL] {name}: {detail}", flush=True)
        return ok


def _mc_general_test():
    rng = np.random.default_rng(20261224)
    N = 12; m = 6; q = 5
    C = rng.normal(size=(N, N)); C = C @ C.T / N
    L = rng.normal(size=(m, N)) * 0.3
    # two training blocks of 6 rows, two eval blocks of 3 rows
    blocks = [(0, 6), (6, 12)]
    Rlist = []
    for _ in blocks:
        A = rng.normal(size=(6, 6)); R = A @ A.T / 8 + 0.5 * np.eye(6); Rlist.append(R)
    eval_blocks = [(0, 3), (3, 6)]
    Relist = []
    for _ in eval_blocks:
        A = rng.normal(size=(3, 3)); Relist.append(A @ A.T / 4 + 0.4 * np.eye(3))
    train_blocks = [(st, en, R) for (st, en), R in zip(blocks, Rlist)]
    eval_blocks_b = [(st, en, R) for (st, en), R in zip(eval_blocks, Relist)]
    mu_y = rng.normal(size=(N, q)) * 0.2
    mu_e = rng.normal(size=(m, q)) * 0.15
    moms = eng.general_moments(C, L, train_blocks, eval_blocks_b, m=m, q=q,
                               factor_mean=1.0, factor_sq=1.0, mu_y=mu_y, mu_e=mu_e)
    # direct MC draws for each ROI independently (block diagonal Gaussian)
    n_mc = 6000
    def draw_block(mu_vec, block_list, n_mc, dim):
        out = np.zeros((n_mc, dim))
        for st, en, R in block_list:
            d = en - st
            Lc = np.linalg.cholesky(R + 1e-12 * np.eye(d))
            Z = rng.standard_normal((n_mc, d)) @ Lc.T
            out[:, st:en] = Z + np.asarray(mu_vec[st:en])[None, :]
        return out
    # C symmetric assumption: symmetrize C and L? General formula uses C Sigma C and tr; C should symmetric
    Cs = 0.5 * (C + C.T)
    # Generate q ROI draws reusing covariance
    E_vals = []; A_vals = []; T_vals = []
    # vectorize over rois: draw arrays separately (loop q modest)
    for _ in range(n_mc):
        e_sum = 0.0; a_sum = 0.0
        for r in range(q):
            y = draw_block(mu_y[:, r], train_blocks, 1, N)[0]
            e = draw_block(mu_e[:, r], eval_blocks_b, 1, m)[0]
            e_sum += float(y @ Cs @ y)
            a_sum += float(e @ (L @ y))
        Ev = e_sum / q
        Av = -2.0 * a_sum / (m * q)
        E_vals.append(Ev); A_vals.append(Av); T_vals.append(Ev + Av)
    E_vals = np.array(E_vals); A_vals = np.array(A_vals); T_vals = np.array(T_vals)
    return {
        "mean_E_err": abs(E_vals.mean() - moms["energy_mean"]),
        "var_E_err": abs(E_vals.var(ddof=1) - moms["energy_var"]),
        "mean_A_err": abs(A_vals.mean() - moms["alignment_mean"]),
        "var_A_err": abs(A_vals.var(ddof=1) - moms["alignment_var"]),
        "cov_EA_err": abs(np.cov(E_vals, A_vals, ddof=1)[0, 1] - moms["energy_alignment_cov"]),
        "mean_T_err": abs(T_vals.mean() - moms["total_mean"]),
        "var_T_err": abs(T_vals.var(ddof=1) - moms["total_var"]),
        "moms": moms,
        "mc": {"E_mean": float(E_vals.mean()), "E_var": float(E_vals.var(ddof=1)),
               "A_mean": float(A_vals.mean()), "A_var": float(A_vals.var(ddof=1)),
               "cov": float(np.cov(E_vals, A_vals, ddof=1)[0, 1])},
    }


def main() -> int:
    ck = Checks()
    out = {"schema": "icme-r12g-derivation-verification-v1", "stage": "ICME-R12G", "checks": []}
    # 1 feature generator deterministic and shape-general
    spec = rc.T2_FEATURE_SPECS[1]
    X22 = dgp.generate_features_general(spec, 12345, 22)
    X22b = dgp.generate_features_general(spec, 12345, 22)
    X11 = dgp.generate_features_general(spec, 12345, 11)
    ck.check("feature_generator_deterministic", np.array_equal(X22, X22b) and X22.shape == (22, 120, 800))
    ck.check("feature_generator_prefix_general_P", X11.shape == (11, 120, 800) and np.allclose(X11, X22[:11]))
    # 2 manifest/union layout
    man = eng.make_manifest_r12f(12345)
    lay = eng.build_union_layout_r12f(man["n3_pids"], man["n9_offsets"])
    ck.check("manifest_union_layout",
             len(man["n3_pids"]) == 3 and len(set(man["n3_pids"])) == 3
             and len(man["n9_offsets"]) == 9 and lay["N"] == 600
             and lay["idx_N3"].shape == (360,) and lay["idx_N9"].shape == (360,))
    # 3 target blocks / DGP shapes/determinism
    for dgpname in rc.T2_SCENARIOS:
        ytr1, yev1 = dgp.sample_targets_t2(dgpname, 3, rc.hash_u64(f"test|{dgpname}"))
        ytr2, yev2 = dgp.sample_targets_t2(dgpname, 3, rc.hash_u64(f"test|{dgpname}"))
        ck.check(f"target_deterministic_shape_{dgpname}",
                 np.array_equal(ytr1, ytr2) and np.array_equal(yev1, yev2)
                 and ytr1.shape == (9, 120, 64) and yev1.shape == (13, 120, 64)
                 and np.isfinite(ytr1).all() and np.isfinite(yev1).all())
        tb, eb, muy, mue = dgp.target_blocks_t2(dgpname, 3, lay)
        ck.check(f"target_blocks_shape_{dgpname}",
                 len(tb) == 9 and len(eb) == 13
                 and abs(sum(en - st for st, en, _ in tb) - 600) < 1e-12
                 and abs(sum(en - st for st, en, _ in eb) - 1560) < 1e-12)
    # 4 phase surrogate properties
    rng = np.random.default_rng(9)
    Y = rng.normal(size=(4, 24, 3))
    Ps = eng.phase_surrogate_multivariate(Y, rng, center=False)
    F = np.fft.rfft(Y, axis=1); Fp = np.fft.rfft(Ps, axis=1)
    ck.check("phase_spectrum_mean_preserved",
             np.max(np.abs(np.abs(F) - np.abs(Fp))) < 1e-10
             and np.max(np.abs(Y.mean(axis=1) - Ps.mean(axis=1))) < 1e-10)
    Pc = eng.phase_surrogate_multivariate(Y, rng, center=True)
    ck.check("phase_centered_zero_mean", np.max(np.abs(Pc.mean(axis=1))) < 1e-10)
    # 5 fast evaluator parity vs direct dense ridge + closure
    # Use small synthetic design (P_train=4, P_eval=3, T=8, p=15, q=6) but our cache/manifest helpers are R12F-specific;
    # construct local segments directly and folds on 3 participants (or 4? use 3)
    P_tr = 3; P_ev = 3; T = 8; p = 15; q = 6
    rng = np.random.default_rng(77)
    Xseg = {s: rng.normal(size=(T, p)) for s in range(P_tr)}
    Xe = rng.normal(size=(P_ev * T, p))
    folds = eng.make_manifest_r12f(1)["folds_n3"]  # 3 folds one val participant each, slots 0,1,2
    cache = eng.build_feature_cache(Xseg, folds, Xe, fixed_arms=("fixed_df_0.01", "fixed_norm_100")) if False else None
    # fixed_df bisection needs target_df < rank; with n=24 rank 15, target_df .01*24=.24 okay; build cache
    cache = eng.build_feature_cache(Xseg, folds, Xe, fixed_arms=("fixed_df_0.01", "fixed_norm_100"))
    Yseg = {s: rng.normal(size=(T, q)) for s in range(P_tr)}
    Yev = rng.normal(size=(P_ev, T, q))
    V = np.ones(q)
    arms = ("A_tuned_ridge", "fixed_df_0.01", "fixed_norm_100")
    met, met_alt, cl, alphas = eng.fast_eval_target(cache, Yseg, Yev.reshape(-1, q), V,
                                                    arms=arms, n_eval=P_ev, T=T, q=q, V_alt=2.0 * V)
    ck.check("fast_eval_closure", cl < 1e-10)
    # direct dense solve for fixed arms
    Xall = np.concatenate([Xseg[s] for s in sorted(Xseg)], axis=0)
    Yall = np.concatenate([Yseg[s] for s in sorted(Yseg)], axis=0)
    fm = Xall.mean(axis=0); fs = Xall.std(axis=0, ddof=0); fs = np.where(fs > 0, fs, 1.0)
    Z = (Xall - fm) / fs; dm = Z.mean(axis=0); Zc = Z - dm
    Zev = (Xe - fm) / fs - dm
    n = Xall.shape[0]
    maxdiff = 0.0
    for ai, arm in enumerate(arms):
        if arm == "A_tuned_ridge":
            alpha_norm = alphas[arm]
        else:
            alpha_norm = cache["arm_alpha"][arm]
        lam = alpha_norm * n
        W = np.linalg.solve(Zc.T @ Zc + lam * np.eye(p), Zc.T @ (Yall - Yall.mean(axis=0)))
        P = (Yev.reshape(-1, q).mean(axis=0)[None, :] + (Zev @ W)) - (Yall.mean(axis=0)[None, :] - Yall.mean(axis=0)[None, :])
        # intercept: Ypred = Zev W + ymean; standard ridge with intercept on centered Zc,Yc; note W computed centered
        P = Zev @ W + Yall.mean(axis=0)[None, :]
        md = eng.metrics_per_participant(P.reshape(P_ev, T, q), Yev, V)
        arr = np.stack([md[k] for k in eng.METRIC_KEYS], axis=-1)
        maxdiff = max(maxdiff, float(np.max(np.abs(arr - met[ai]))))
    ck.check("fast_eval_parity_dense_solve", maxdiff < 1e-8, {"max_abs_diff": maxdiff})
    ck.check("fast_eval_altV_differs", float(np.max(np.abs(met_alt - met))) > 1e-12)
    # 6 general moments MC
    mcres = _mc_general_test()
    scale = 1.0 + max(abs(mcres["moms"]["energy_mean"]), abs(mcres["moms"]["energy_var"]),
                      abs(mcres["moms"]["alignment_var"]), abs(mcres["moms"]["total_var"]))
    ck.check("general_moments_mc",
             max(mcres["mean_E_err"], mcres["var_E_err"], mcres["mean_A_err"],
                 mcres["var_A_err"], mcres["cov_EA_err"], mcres["mean_T_err"], mcres["var_T_err"]) < 0.15 * scale,
             mcres)
    # 7 Task 3 manifest / full-grid embedding / inner CV feasibility
    for cfg in rc.T3_CONFIGS:
        u = 0
        man3 = dgp.make_t3_manifest(cfg, 0, u)
        P_u = int(cfg["universe_n"])
        # unique non-overlapping participant allocation selects are exact shared
        for label in cfg["allocs"]:
            a = man3["allocs"][label]
            ck.check(f"t3_alloc_valid_{cfg['name']}_{label}",
                     len(a["pids"]) == a["n_participants"] and len(set(a["pids"])) == len(a["pids"])
                     and len(a["folds"]) == 3
                     and sorted(sum((f["validation_slots"] for f in a["folds"]), [])) == list(range(a["n_participants"])))
        # embedding identity on a small actual feature design
        P_ev = int(cfg["eval_n"])
        X_core = dgp.generate_features_general(rc.T3_FEATURE_SPECS[0], 100, P_u + P_ev)[:P_u]
        X_eval = dgp.generate_features_general(rc.T3_FEATURE_SPECS[0], 100, P_u + P_ev)[P_u:]
        for label, L in cfg["allocs"].items():
            Xseg, Yseg, folds, pids = dgp.t3_segments(X_core, np.zeros((P_u, 120, 64)), man3, label)
            cache = eng.build_feature_cache(Xseg, folds, X_eval.reshape(-1, 800),
                                            fixed_arms=("fixed_df_0.01", "fixed_norm_100"))
            idx = dgp.t3_full_grid_index(pids, man3["allocs"][label]["offsets"], int(L), T=120)
            Lloc = eng.operator_L_local(cache, float(cache["arm_alpha"]["fixed_norm_100"]))
            Lfull, Qfull = dgp.t3_embed_allocation_operator(Lloc, idx, P_ev * 120, P_u * 120)
            ok = Lfull.shape == (P_ev * 120, P_u * 120) and Qfull.shape == (P_u * 120, P_u * 120)
            ok = ok and np.allclose(Lfull[:, idx], Lloc) and np.allclose(Qfull[np.ix_(idx, idx)], Lloc.T @ Lloc / (P_ev * 120))
            ok = ok and np.count_nonzero(Lfull) > 0
            ck.check(f"t3_embed_operator_{cfg['name']}_{label}", ok)
    out["checks"] = ck.items
    out["n_checks"] = len(ck.items)
    out["n_failures"] = int(sum(0 if c["pass"] else 1 for c in ck.items))
    out["status"] = "PASS" if out["n_failures"] == 0 else "FAIL"
    out["created_utc"] = rc.now_utc()
    rc.write_json(HERE / "R12G_DERIVATION_VERIFICATION.json", out)
    print(f"R12G derivation verification: {out['status']} ({out['n_checks']} checks, {out['n_failures']} failures)")
    return 0 if out["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
