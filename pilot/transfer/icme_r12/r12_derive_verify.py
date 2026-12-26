#!/usr/bin/env python3
"""R12B independent numerical verification of analytical prediction-energy derivations."""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12_engine as eng  # noqa: E402
import r12_common as rc  # noqa: E402


def direct_standardize(X):
    mean = X.mean(axis=0)
    scale = X.std(axis=0, ddof=0)
    scale = np.where(scale <= 0.0, 1.0, scale)
    return (X - mean) / scale


def direct_ridge_fit_predict(X, Y, X_eval, lam):
    mean = X.mean(axis=0)
    scale = X.std(axis=0, ddof=0)
    scale = np.where(scale <= 0.0, 1.0, scale)
    zbar = mean / scale  # mean of standardized training columns
    # Compute standardized training design directly and subtract its mean.
    Z = (X - mean) / scale
    zbar = Z.mean(axis=0)
    ybar = Y.mean(axis=0)
    Zc = Z - zbar
    Yc = Y - ybar
    p = Z.shape[1]
    A = Zc.T @ Zc + float(lam) * np.eye(p)
    beta = np.linalg.solve(A, Zc.T @ Yc)
    intercept = ybar - zbar @ beta
    Ze = (X_eval - mean) / scale
    P = Ze @ beta + intercept
    L = np.full((X_eval.shape[0], X.shape[0]), 1.0 / X.shape[0])
    L = L + (Ze - zbar) @ np.linalg.solve(A, Zc.T)
    return P, L, beta, intercept


def check(name, cond, detail=None, checks=None):
    ok = bool(cond)
    rec = {"name": name, "pass": ok}
    if detail is not None:
        rec["detail"] = detail
    if checks is not None:
        checks.append(rec)
    if not ok:
        raise AssertionError(f"check failed: {name} {detail}")


def main():
    checks = []
    out = {
        "schema": "icme-r12b-derivation-verification-v1",
        "stage": "ICME-R12B",
        "created_utc": rc.now_utc(),
        "fixtures": {},
    }
    rng = np.random.default_rng(2026122301)

    # Fixture 1: exact production-style readout direct vs engine, full and rank-deficient/zero-var.
    for label, n, p, q, m in [("full_rank_p_lt_n", 30, 8, 4, 15), ("rank_deficient_p_gt_n", 24, 40, 3, 11)]:
        X = rng.normal(size=(n, p))
        if label == "full_rank_p_lt_n":
            X[:, 3] = 4.25  # zero variance column
            X[:, 5] *= 7.0
        Y = rng.normal(size=(n, q)) * 2.0 + 0.3
        Xe = rng.normal(size=(m, p))
        lam = 2.7
        P_ref, L_ref, b_ref, i_ref = direct_ridge_fit_predict(X, Y, Xe, lam)
        state = eng.prepare_state(X, Y)
        params = eng.fit_params(state, lam, Y)
        P_eng = eng.predict_params(state, params, Xe)
        L_eng = eng.linear_map(state, Xe, lam)
        max_p = float(np.max(np.abs(P_ref - P_eng)))
        max_L = float(np.max(np.abs(L_ref - L_eng)))
        check(f"{label}_prediction_parity", max_p < 1e-10, {"max_abs": max_p}, checks)
        check(f"{label}_linear_map_parity", max_L < 1e-10, {"max_abs": max_L}, checks)
        # L 1 = 1 and M 1 = 0 (intercept separation)
        l1 = float(np.max(np.abs(L_eng @ np.ones(n) - np.ones(m))))
        check(f"{label}_L_times_ones_is_ones", l1 < 1e-10, {"max_abs": l1}, checks)
        # Direct energy ||L||_F^2/m formula equality
        K_direct = float(np.sum(L_ref * L_ref) / m)
        K_eng = eng.analytic_energy_iid(state, Xe, lam)["K_total_per_unit_variance"]
        check(f"{label}_iid_energy_identity", abs(K_direct - K_eng) < 1e-10,
              {"direct": K_direct, "engine": K_eng, "abs_diff": abs(K_direct - K_eng)}, checks)
        # MC null energy and null alignment (independent zero-mean rows)
        R = 12000
        Ydraw = rng.normal(size=(R, n, q))
        # compute predictions via L for speed
        Pdraw = np.einsum("ij,rjq->riq", L_ref, Ydraw)
        energy_mc = float(np.mean(Pdraw * Pdraw))
        se = float(np.std(np.mean(Pdraw * Pdraw, axis=(1, 2)), ddof=1) / math.sqrt(R))
        Yev_draw = rng.normal(size=(R, m, q))
        align_per = -2.0 * np.mean(Yev_draw * Pdraw, axis=(1, 2))
        align_mc = float(np.mean(align_per))
        align_se = float(np.std(align_per, ddof=1) / math.sqrt(R))
        check(f"{label}_iid_energy_mc", abs(energy_mc - K_direct) < max(5 * se, 0.01 * K_direct),
              {"mc": energy_mc, "analytic": K_direct, "mc_se": se, "z": (energy_mc - K_direct) / max(se, 1e-30)}, checks)
        check(f"{label}_null_alignment_zero_mc", abs(align_mc) < 5 * max(align_se, 1e-12),
              {"mc_alignment": align_mc, "mc_se": align_se}, checks)
        out["fixtures"][label] = {
            "max_prediction_abs_diff": max_p,
            "max_linear_map_abs_diff": max_L,
            "K_iid_direct": K_direct,
            "K_iid_engine": K_eng,
            "energy_mc_mean": energy_mc,
            "energy_mc_se": se,
            "null_alignment_mc": align_mc,
        }

    # Fixture 2: general per-ROI covariance, unequal V, nonzero means (q=3).
    n, p, m, q = 18, 7, 9, 3
    X = rng.normal(size=(n, p))
    Xe = rng.normal(size=(m, p))
    lam = 1.3
    state = eng.prepare_state(X)
    L = eng.linear_map(state, Xe, lam)
    covs = []
    means = []
    V = np.array([1.5, 0.7, 2.2])
    for r in range(q):
        A = rng.normal(size=(n, n))
        Sig = A @ A.T / n
        covs.append(Sig)
        means.append(float(rng.normal(0, 0.5)))
    with_means = eng.analytic_energy_general(state, Xe, lam, covs, V, means)
    no_means = eng.analytic_energy_general(state, Xe, lam, covs, V, None)
    direct = 0.0
    for r in range(q):
        direct += (m * means[r] ** 2 + np.trace(L @ covs[r] @ L.T)) / V[r]
    direct /= (m * q)
    direct_no_means = sum(np.trace(L @ covs[r] @ L.T) / V[r] for r in range(q)) / (m * q)
    check("general_cov_energy_identity", abs(with_means - direct) < 1e-10,
          {"engine": with_means, "direct": float(direct)}, checks)
    check("general_cov_mean_term", abs((with_means - no_means) - (direct - direct_no_means)) < 1e-10,
          {"engine_diff": with_means - no_means, "direct_diff": float(direct - direct_no_means)}, checks)
    # MC with multivariate normal per ROI (q=3; 6000 draws)
    R = 6000
    energy_acc = np.zeros(R)
    align_acc = np.zeros(R)
    for r in range(q):
        Lc = np.linalg.cholesky(covs[r] + 1e-12 * np.eye(n))
        eps = rng.normal(size=(R, n))
        Ytr = means[r] + eps @ Lc.T
        Pred = Ytr @ L.T
        # independent eval target same covariance & mean
        ev = means[r] + rng.normal(size=(R, m))
        energy_acc += np.mean(Pred * Pred, axis=1) / (q * V[r])
        align_acc += np.mean(-2.0 * ev * Pred, axis=1) / (q * V[r])
    em = float(np.mean(energy_acc))
    se = float(np.std(energy_acc, ddof=1) / math.sqrt(R))
    al = float(np.mean(align_acc))
    check("general_cov_energy_mc", abs(em - with_means) < max(5 * se, 0.02 * abs(with_means)),
          {"mc": em, "analytic": with_means, "mc_se": se}, checks)
    # Expected alignment under eval mean mu_r constant across rows:
    # E[A] = -2/(m q) sum_{j,r} mu_r E[P_jr]/V_r ; E[P_jr]=mu_r (since L1=1)
    expected_align = -2.0 * float(np.mean(np.asarray(means) ** 2 / V))
    check("general_alignment_mean_formula_mc", abs(al - expected_align) < max(0.05 * abs(expected_align), 0.02),
          {"mc": al, "analytic": expected_align}, checks)
    out["fixtures"]["general_cov"] = {
        "analytic_with_means": with_means,
        "direct_with_means": float(direct),
        "analytic_no_means": no_means,
        "mc_energy": em,
        "mc_energy_se": se,
        "mc_alignment": al,
        "expected_alignment": expected_align,
    }

    # Fixture 3: AR(1) block covariance exact formula vs direct trace and MC.
    blocks = [4, 5, 3]
    n3 = sum(blocks)
    p3, m3, q3 = 6, 7, 4
    X3 = rng.normal(size=(n3, p3))
    Xe3 = rng.normal(size=(m3, p3))
    state3 = eng.prepare_state(X3)
    lam3 = 0.8
    L3 = eng.linear_map(state3, Xe3, lam3)
    phi = 0.65
    Sig3 = np.zeros((n3, n3))
    st = 0
    for B in blocks:
        idx = np.arange(B)
        R = phi ** np.abs(idx[:, None] - idx[None, :])
        Sig3[st:st + B, st:st + B] = R
        st += B
    V3 = np.ones(q3)
    direct3 = float(np.trace(L3 @ Sig3 @ L3.T)) / m3
    eng3 = eng.analytic_energy_ar1_blocks(state3, Xe3, lam3, blocks, phi, 1.0, V3,
                                          include_intercept=True)
    check("ar1_block_energy_identity", abs(eng3 - direct3) < 1e-10,
          {"engine": eng3, "direct": direct3}, checks)
    # MC (AR1 innovations)
    R3 = 8000
    Lc = np.linalg.cholesky(Sig3 + 1e-12 * np.eye(n3))
    eps = rng.normal(size=(R3, n3, q3))
    Ytr = np.einsum("ij,rjq->riq", Lc, eps)  # rows correlated per block
    P = np.einsum("ij,rjq->riq", L3, Ytr)
    em3 = float(np.mean(P * P))
    se3 = float(np.std(np.mean(P * P, axis=(1, 2)), ddof=1) / math.sqrt(R3))
    check("ar1_block_energy_mc", abs(em3 - direct3) < max(5 * se3, 0.02 * direct3),
          {"mc": em3, "analytic": direct3, "mc_se": se3}, checks)
    K_iid3 = eng.analytic_energy_iid(state3, Xe3, lam3)["K_total_per_unit_variance"]
    out["fixtures"]["ar1_blocks"] = {
        "blocks": blocks, "phi": phi, "analytic": eng3, "direct": direct3,
        "iid_formula_same_state": K_iid3, "mc": em3, "mc_se": se3,
        "correlation_ratio": direct3 / K_iid3,
    }

    # Fixture 4: fixed-df bisection accuracy and effective-df matching.
    for idx, X4 in enumerate([rng.normal(size=(40, 6)), rng.normal(size=(30, 55))]):
        st4 = eng.prepare_state(X4)
        for rho in (0.01, 0.05, 0.1):
            mapp = eng.fixed_df_mapping(st4, rho)
            err = abs(mapp["achieved_df"] - rho * X4.shape[0])
            check(f"fixed_df_{idx}_{rho}", err < 1e-7,
                  {"achieved": mapp["achieved_df"], "target": rho * X4.shape[0], "abs_err": err}, checks)
    out["fixtures"]["fixed_df"] = {"checked": 6}

    # Fixture 5: exact matched-df spectral counterexample.
    # Two spectral designs with same d_eff at lambda=1 but different d2.
    lam5 = 1.0
    s2_A = np.array([1.0, 1.0])       # x=(0.5,0.5), sum=1, sum x^2=0.5
    # second spectrum: x=(0.98, 0.019, 0.001), same sum=1, different d2 and
    # unequal prediction-energy weights s^2/(s^2+lambda)^2 across directions.
    s2_B = np.array([49.0, 19.0 / 981.0, 1.0 / 999.0])
    xA = s2_A / (s2_A + lam5)
    xB = s2_B / (s2_B + lam5)
    d_eff_A = float(np.sum(xA)); d_eff_B = float(np.sum(xB))
    d2_A = float(np.sum(xA ** 2)); d2_B = float(np.sum(xB ** 2))
    check("counterexample_equal_sum", abs(d_eff_A - d_eff_B) < 1e-14,
          {"d_eff_A": d_eff_A, "d_eff_B": d_eff_B}, checks)
    check("counterexample_d2_diff", abs(d2_A - 0.5) < 1e-15 and d2_B > d2_A,
          {"d2_A": d2_A, "d2_B": d2_B, "ratio": d2_B / d2_A}, checks)
    # Random-X matched-covariance predicted centered energy = sigma^2 d2/n (per unit sigma, n=100)
    # Plus same intercept term 1/n in both: matched total energy ratio still differs.
    n_ex = 100.0
    K_A = 1.0 / n_ex + d2_A / n_ex
    K_B = 1.0 / n_ex + d2_B / n_ex
    check("counterexample_energy_diff", abs(K_B - K_A) > 1e-4,
          {"K_A": K_A, "K_B": K_B, "relative_increase": (K_B - K_A) / K_A}, checks)
    # Cross-covariance / eval-alignment counterexample: same train spectrum B,
    # eval covariance aligned to first vs third train eigen-direction.
    v_first = np.array([1.0, 0.0, 0.0]); v_third = np.array([0.0, 0.0, 1.0])
    g_first = float(np.sum(s2_B * v_first / (s2_B + lam5) ** 2))
    g_third = float(np.sum(s2_B * v_third / (s2_B + lam5) ** 2))
    check("counterexample_eval_alignment_diff", g_first > 10 * g_third,
          {"g_first": g_first, "g_third": g_third, "ratio": g_first / g_third,
           "same_train_d_eff": d_eff_B}, checks)
    out["fixtures"]["matched_df_counterexample"] = {
        "lambda": lam5,
        "spectrum_A_s2": s2_A.tolist(), "spectrum_B_s2": s2_B.tolist(),
        "same_effective_df": d_eff_A,
        "d2_A": d2_A, "d2_B": d2_B,
        "random_X_energy_per_unit_variance_A": K_A,
        "random_X_energy_per_unit_variance_B": K_B,
        "relative_energy_gap": (K_B - K_A) / K_A,
        "eval_covariance_alignment_energy_first": g_first,
        "eval_covariance_alignment_energy_third": g_third,
        "eval_alignment_ratio": g_first / g_third,
    }

    # Fixture 6: fixed normalized penalty vs fixed df.
    # Two dimensions p=60 vs p=200 with standardized isotropic features; same n.
    n6 = 50
    for label, p6 in [("p60", 60), ("p200", 200)]:
        X6 = rng.normal(size=(n6, p6))
        st6 = eng.prepare_state(X6)
        # fixed normalized alpha = 1.0 => alpha_actual=n
        alpha_fixed = 1.0 * n6
        df_fixed = eng.effective_df_from_singular(st6["singular_values"], alpha_fixed)
        map6 = eng.fixed_df_mapping(st6, 0.1)
        out["fixtures"].setdefault("fixed_norm_vs_fixed_df", {})[label] = {
            "n": n6, "p": p6,
            "fixed_norm_df": df_fixed,
            "matched_df_achieved": map6["achieved_df"],
            "fixed_norm_alpha_actual": alpha_fixed,
            "matched_df_alpha_actual": map6["alpha_actual"],
        }
    outputs = out["fixtures"]["fixed_norm_vs_fixed_df"]
    check("fixed_norm_df_varies_with_dimension",
          abs(outputs["p60"]["fixed_norm_df"] - outputs["p200"]["fixed_norm_df"]) > 1.0,
          {"df_p60": outputs["p60"]["fixed_norm_df"], "df_p200": outputs["p200"]["fixed_norm_df"]}, checks)
    check("fixed_df_matches_across_dimension",
          abs(outputs["p60"]["matched_df_achieved"] - outputs["p200"]["matched_df_achieved"]) < 1e-7,
          {"p60": outputs["p60"]["matched_df_achieved"], "p200": outputs["p200"]["matched_df_achieved"]}, checks)

    # Fixture 7: data-dependent CV selection vs fixed-alpha energy (small design, MC).
    # Use one allocation-like segment layout with 3 participants x 8 frames, q=2.
    n_part, Tseg, p7, q7, m7 = 3, 8, 12, 2, 40
    Xtr = rng.normal(size=(n_part * Tseg, p7))
    Ytr_fixed = rng.normal(size=(n_part * Tseg, q7))
    Xe7 = rng.normal(size=(m7, p7))
    segs = {}
    for i in range(n_part):
        segs[i] = {"x": Xtr[i * Tseg:(i + 1) * Tseg], "y": Ytr_fixed[i * Tseg:(i + 1) * Tseg], "length": Tseg}
    folds7 = [
        {"inner_fold": 0, "fit_slots": [1, 2], "validation_slots": [0]},
        {"inner_fold": 1, "fit_slots": [0, 2], "validation_slots": [1]},
        {"inner_fold": 2, "fit_slots": [0, 1], "validation_slots": [2]},
    ]
    grid7 = [1e-2, 0.1, 1.0, 10.0]
    # Conditional on X, MC over iid target draws from N(0,1) for all 3 participants; evaluate energy on Xe7.
    R7 = 4000
    selected_counts = {a: 0 for a in grid7}
    energy_sel = []
    energy_by_alpha = {a: [] for a in grid7}
    state_outer = eng.prepare_state(Xtr)
    Qe = eng.eval_operator(state_outer, Xe7)
    for r in range(R7):
        Yd = rng.normal(size=(n_part * Tseg, q7))
        for i in range(n_part):
            segs[i]["y"] = Yd[i * Tseg:(i + 1) * Tseg]
        inner = eng.inner_selection(segs, folds7, alpha_grid=grid7, budget=None)
        a_sel = inner["selected_alpha_normalized"]
        selected_counts[a_sel] += 1
        P_sel = eng.predict_from_Q(state_outer, Qe, a_sel * Xtr.shape[0], Yd)
        energy_sel.append(float(np.mean(P_sel * P_sel)))
        for a in grid7:
            P_a = eng.predict_from_Q(state_outer, Qe, a * Xtr.shape[0], Yd)
            energy_by_alpha[a].append(float(np.mean(P_a * P_a)))
    mean_sel = float(np.mean(energy_sel))
    fixed_means = {a: float(np.mean(energy_by_alpha[a])) for a in grid7}
    min_fixed = min(fixed_means.values())
    se_sel = float(np.std(energy_sel, ddof=1) / math.sqrt(R7))
    check("cv_selection_energy_not_min_fixed", mean_sel > min_fixed,
          {"mean_energy_selected": mean_sel, "mc_se": se_sel,
           "fixed_energy_means": fixed_means, "min_fixed": min_fixed,
           "selected_counts": selected_counts}, checks)
    # Verify selection frequency nondegenerate and data-dependent (not all one alpha).
    check("cv_selection_nondegenerate", len([v for v in selected_counts.values() if v > 0]) >= 2,
          {"selected_counts": selected_counts}, checks)
    out["fixtures"]["cv_selection"] = {
        "n_mc": R7,
        "alpha_grid": grid7,
        "selected_counts": selected_counts,
        "mean_energy_selected": mean_sel,
        "mc_se_selected": se_sel,
        "fixed_energy_means": fixed_means,
        "min_fixed_energy": min_fixed,
        "selection_energy_excess_over_best_fixed": mean_sel - min_fixed,
    }

    # Fixture 8: intercept/normalization identities.
    # Show L = 1 w^T + M, M1=0; removing intercept removes 1/n contribution in iid energy.
    X8 = rng.normal(size=(25, 6))
    state8 = eng.prepare_state(X8)
    Xe8 = rng.normal(size=(12, 6))
    lam8 = 0.9
    Q8 = eng.eval_operator(state8, Xe8)
    K_with = eng.analytic_energy_iid_from_Q(Q8, state8["singular_values"], lam8, 25, True)
    K_without = eng.analytic_energy_iid_from_Q(Q8, state8["singular_values"], lam8, 25, False)
    check("intercept_energy_term_1_over_n", abs((K_with - K_without) - 1.0 / 25.0) < 1e-12,
          {"with": K_with, "without": K_without, "diff": K_with - K_without, "expected": 1.0 / 25.0}, checks)
    out["fixtures"]["intercept"] = {
        "K_with_intercept": K_with,
        "K_without_intercept": K_without,
        "difference": K_with - K_without,
        "expected_1_over_n": 1.0 / 25.0,
    }

    # Verify engine vs production P6-B1 readout on a small deterministic fixture.
    wt = rc.WT
    for d in (wt / "pilot/transfer/p6/p6b1", wt / "pilot/transfer/p6/p6a1"):
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
    try:
        import p6b1_fitting as prod
        Xp = rng.normal(size=(36, 11))
        Xp[:, 2] = 1.5
        Yp = rng.normal(size=(36, 3))
        Xep = rng.normal(size=(10, 11))
        st_prod = prod.prepare_design_state(Xp, Yp)
        alpha_actual = 2.2
        pr_prod = prod.ridge_params(st_prod, alpha_actual)
        P_prod = prod.predict_params(st_prod, pr_prod, Xep)
        st_eng = eng.prepare_state(Xp, Yp)
        pr_eng = eng.fit_params(st_eng, alpha_actual, Yp)
        P_eng2 = eng.predict_params(st_eng, pr_eng, Xep)
        max_diff = float(np.max(np.abs(P_prod - P_eng2)))
        df_diff = abs(prod.effective_df(st_prod, alpha_actual) - eng.effective_df_from_singular(st_eng["singular_values"], alpha_actual))
        check("production_p6b1_prediction_parity", max_diff < 1e-10, {"max_abs": max_diff}, checks)
        check("production_p6b1_df_parity", df_diff < 1e-10, {"abs_diff": df_diff}, checks)
        out["fixtures"]["production_parity"] = {"max_prediction_abs_diff": max_diff, "df_abs_diff": df_diff}
    except Exception as exc:
        out["fixtures"]["production_parity"] = {"skipped": False, "error": repr(exc)}
        check("production_p6b1_import_available", False, {"error": repr(exc)}, checks)

    out["checks"] = checks
    out["n_checks"] = len(checks)
    out["n_failures"] = int(sum(0 if c["pass"] else 1 for c in checks))
    out["status"] = "PASS" if out["n_failures"] == 0 else "FAIL"
    path = HERE / "R12B_DERIVATION_VERIFICATION.json"
    rc.write_json(path, out)
    print(f"R12B derivation verification: {out['status']} ({out['n_checks']} checks, {out['n_failures']} failures)")
    return 0 if out["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
