#!/usr/bin/env python3
"""R12F-B independent numerical verification of paired Gaussian interaction moments."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import json
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12f_common as rc  # noqa: E402
import r12f_analytical as an  # noqa: E402


class Checks:
    def __init__(self):
        self.items = []

    def check(self, name, cond, detail=None):
        ok = bool(cond)
        self.items.append({"name": name, "pass": ok, "detail": detail})
        if not ok:
            raise AssertionError(f"{name}: {detail}")


def main() -> int:
    ck = Checks()
    rng = np.random.default_rng(2026122307)
    out = {"schema": "icme-r12f-b-derivation-verification-v1", "stage": "ICME-R12F-B",
           "created_utc": rc.now_utc(), "fixtures": {}}

    # Fixture 1: Gaussian quadratic forms zero-mean/nonzero-mean and cross-covariance.
    N = 12
    A = rng.normal(size=(N, N))
    C = A @ A.T / N
    B = rng.normal(size=(N, N))
    C2 = B @ B.T / N
    R = rng.normal(size=(N, N))
    Sigma = R @ R.T / N + 0.3 * np.eye(N)
    mu = rng.normal(scale=0.3, size=N)
    # Direct trace computations independent of helper
    mean_direct = float(np.trace(C @ Sigma))
    M = C @ Sigma
    var_direct = float(2.0 * np.trace(M @ M))
    mean_mu_direct = float(mu @ C @ mu + np.trace(C @ Sigma))
    var_mu_direct = float(4.0 * mu @ C @ Sigma @ C @ mu + 2.0 * np.trace(M @ M))
    cov_direct = float(2.0 * np.trace(C @ Sigma @ C2 @ Sigma) + 4.0 * mu @ C @ Sigma @ C2 @ mu)
    mean_f, var_f = an.quad_form_moments(C, Sigma, None)
    mean_m, var_m = an.quad_form_moments(C, Sigma, mu)
    cov_f = an.cross_quad_moments(C, C2, Sigma, mu)
    ck.check("quad_zero_mean_identity", abs(mean_f - mean_direct) < 1e-12 and abs(var_f - var_direct) < 1e-12,
             {"mean": mean_f, "var": var_f})
    ck.check("quad_nonzero_mean_identity",
             abs(mean_m - mean_mu_direct) < 1e-12 and abs(var_m - var_mu_direct) < 1e-12,
             {"mean": mean_m, "var": var_m})
    ck.check("cross_quad_identity", abs(cov_f - cov_direct) < 1e-12,
             {"cov": cov_f, "direct": cov_direct})
    # MC check
    Rmc = 120000
    Ls = np.linalg.cholesky(Sigma)
    eps = rng.normal(size=(Rmc, N))
    Y0 = eps @ Ls.T
    Y1 = mu[None, :] + Y0
    q0 = np.einsum("ri,ij,rj->r", Y0, C, Y0)
    q1 = np.einsum("ri,ij,rj->r", Y1, C, Y1)
    c2 = np.einsum("ri,ij,rj->r", Y1, C2, Y1)
    se0 = float(np.std(q0, ddof=1) / math.sqrt(Rmc))
    se1 = float(np.std(q1, ddof=1) / math.sqrt(Rmc))
    ck.check("quad_zero_mean_mc", abs(float(np.mean(q0)) - mean_direct) < max(4 * se0, 0.01 * abs(mean_direct)),
             {"mc": float(np.mean(q0)), "analytic": mean_direct, "mc_se": se0})
    ck.check("quad_zero_mean_var_mc", abs(float(np.var(q0, ddof=1)) - var_direct) < 0.03 * var_direct,
             {"mc_var": float(np.var(q0, ddof=1)), "analytic": var_direct})
    ck.check("quad_nonzero_mean_mc", abs(float(np.mean(q1)) - mean_mu_direct) < max(4 * se1, 0.01 * abs(mean_mu_direct)),
             {"mc": float(np.mean(q1)), "analytic": mean_mu_direct, "mc_se": se1})
    cov_mc = float(np.cov(q1, c2, ddof=1)[0, 1])
    ck.check("cross_quad_mc", abs(cov_mc - cov_direct) < 0.04 * max(abs(cov_direct), 1.0),
             {"mc": cov_mc, "analytic": cov_direct})
    out["fixtures"]["quadratic_forms"] = {
        "zero_mean_analytic": {"mean": mean_direct, "var": var_direct},
        "zero_mean_mc": {"mean": float(np.mean(q0)), "var": float(np.var(q0, ddof=1)), "mean_se": se0},
        "nonzero_mean_analytic": {"mean": mean_mu_direct, "var": var_mu_direct},
        "nonzero_mean_mc": {"mean": float(np.mean(q1)), "mean_se": se1},
        "cross_cov_analytic": cov_direct, "cross_cov_mc": cov_mc,
    }

    # Fixture 2: paired energy moment embedding over q independent ROIs (with 1/q weighting).
    layout = an.make_manifest_from_seed(424242)
    # Replace manifest with explicit layout and 600 union coordinates
    n3 = layout["n3_pids"]; offs = layout["n9_offsets"]
    lay = an.build_union_layout(n3, offs)
    QN3 = rng.normal(size=(360, 360)); QN3 = QN3 @ QN3.T / 360.0
    QN9 = rng.normal(size=(360, 360)); QN9 = QN9 @ QN9.T / 360.0
    QN3b = rng.normal(size=(360, 360)); QN3b = QN3b @ QN3b.T / 360.0
    QN9b = rng.normal(size=(360, 360)); QN9b = QN9b @ QN9b.T / 360.0
    E3 = an.embed_square(QN3, lay["idx_N3"])
    E9 = an.embed_square(QN9, lay["idx_N9"])
    E3b = an.embed_square(QN3b, lay["idx_N3"])
    E9b = an.embed_square(QN9b, lay["idx_N9"])
    C1 = E3 - E9
    C2 = E3b - E9b
    ck.check("embedding_shape_symmetry", C1.shape == (600, 600) and np.max(np.abs(C1 - C1.T)) < 1e-12)
    sub3 = E3[np.ix_(lay["idx_N3"], lay["idx_N3"])]
    sub9 = E9[np.ix_(lay["idx_N9"], lay["idx_N9"])]
    ck.check("embedding_values",
             np.max(np.abs(sub3 - QN3)) < 1e-11 and np.max(np.abs(sub9 - QN9)) < 1e-11,
             {"max_abs_3": float(np.max(np.abs(sub3 - QN3))), "max_abs_9": float(np.max(np.abs(sub9 - QN9)))})
    # AR covariance union and q=5 ROIs MC
    phi = 0.6
    R_time = an.ar1_cov_time(phi)
    Sig = an.union_covariance_from_time(lay, R_time)
    q_roi = 5
    weights = [1.0 / q_roi] * q_roi
    covs = [Sig] * q_roi
    em, ev = an.energy_moments_rois(C1, covs, weights)
    em2, ev2 = an.energy_moments_rois(C2, covs, weights)
    ce2 = an.cross_energy_rois(C1, C2, covs, weights, weights)
    # Direct block expression for variance: (2/q) tr(C Sigma C Sigma)
    ev_direct = float((2.0 / q_roi) * np.trace(C1 @ Sig @ C1 @ Sig))
    ck.check("energy_mean_direct", abs(em - float(np.trace(C1 @ Sig))) < 1e-10,
             {"engine": em, "direct": float(np.trace(C1 @ Sig))})
    ck.check("energy_var_direct_factor_q", abs(ev - ev_direct) < 1e-9 * max(1.0, abs(ev_direct)),
             {"engine": ev, "direct": ev_direct})
    ck.check("energy_cross_cov_direct",
             abs(ce2 - float((2.0 / q_roi) * np.trace(C1 @ Sig @ C2 @ Sig))) < 1e-9 * max(1.0, abs(ce2)),
             {"engine": ce2, "direct": float((2.0 / q_roi) * np.trace(C1 @ Sig @ C2 @ Sig))})
    # MC with q independent AR block vectors on union600
    Ls = np.linalg.cholesky(Sig + 1e-12 * np.eye(600))
    Rmc = 4000
    vals1 = np.zeros(Rmc); vals2 = np.zeros(Rmc)
    # For speed, exploit low-rank? 4000 * q matvec 600x600 is fine (~few seconds)
    for r in range(Rmc):
        a = 0.0; b = 0.0
        for _ in range(q_roi):
            y = Ls @ rng.normal(size=600)
            a += float(y @ (C1 @ y))
            b += float(y @ (C2 @ y))
        vals1[r] = a / q_roi; vals2[r] = b / q_roi
    se = float(np.std(vals1, ddof=1) / math.sqrt(Rmc))
    ck.check("energy_mc", abs(float(np.mean(vals1)) - em) < max(4 * se, 0.03 * abs(em)),
             {"mc": float(np.mean(vals1)), "analytic": em, "mc_se": se})
    cov_mc = float(np.cov(vals1, vals2, ddof=1)[0, 1])
    ck.check("energy_cross_mc", abs(cov_mc - ce2) < 0.08 * max(abs(ce2), 1.0),
             {"mc": cov_mc, "analytic": ce2})
    out["fixtures"]["paired_energy_union"] = {
        "n_union": 600, "q_roi": q_roi, "phi": phi,
        "mean1": em, "var1": ev, "cov12": ce2,
        "mc_mean1": float(np.mean(vals1)), "mc_var1": float(np.var(vals1, ddof=1)), "mc_cov12": cov_mc,
    }

    # Fixture 3: alignment moments + energy/alignment covariance + full NMSE.
    # Small arbitrary operator fixture to allow high-precision MC.
    Nfull = 10; m = 7; q = 3
    L = rng.normal(size=(m, Nfull)) / 3.0
    L2 = rng.normal(size=(m, Nfull)) / 3.0
    Csmall = rng.normal(size=(Nfull, Nfull)); Csmall = Csmall @ Csmall.T / Nfull
    Ry = rng.normal(size=(Nfull, Nfull)); Ry = Ry @ Ry.T / Nfull + 0.2 * np.eye(Nfull)
    Re = rng.normal(size=(m, m)); Re = Re @ Re.T / m + 0.2 * np.eye(m)
    muy = rng.normal(scale=0.2, size=Nfull)
    mue = rng.normal(scale=0.2, size=m)
    w = 1.0 / q
    alpha = -2.0 / (m * q)  # V=1
    covs_y = [Ry] * q; covs_e = [Re] * q
    weights = [w] * q; alphas = [alpha] * q
    # direct formulas per ROI
    cov_x = L @ Ry @ L.T
    am_direct = q * alpha * (mue @ (L @ muy)) * 0.0  # placeholder overwritten below
    am_direct = 0.0; av_direct = 0.0
    for _r in range(q):
        am_direct += alpha * float(mue @ (L @ muy))
        av_direct += (alpha ** 2) * float(mue @ (cov_x @ mue) + (L @ muy) @ (Re @ (L @ muy)) + np.trace(Re @ cov_x))
    am, av = an.alignment_moments_rois(L, covs_y, covs_e, alphas, [muy] * q, [mue] * q)
    ck.check("alignment_mean_direct", abs(am - am_direct) < 1e-12, {"engine": am, "direct": am_direct})
    ck.check("alignment_var_direct", abs(av - av_direct) < 1e-11, {"engine": av, "direct": av_direct})
    # zero-mean alignment cross cov
    ca_zero = an.cross_alignment_rois(L, L2, covs_y, covs_e, alphas, alphas)
    ca_direct = q * alpha * alpha * float(np.trace(L.T @ Re @ L2 @ Ry))
    ck.check("cross_alignment_zero_identity", abs(ca_zero - ca_direct) < 1e-11,
             {"engine": ca_zero, "direct": ca_direct})
    # full NMSE moments
    fm = an.full_nmse_moments_rois(Csmall, L, covs_y, covs_e, weights, alphas, [muy] * q, [mue] * q)
    ck.check("full_nmse_mean_variance_identity",
             abs(fm["total_mean"] - (fm["energy_mean"] + fm["alignment_mean"])) < 1e-12
             and abs(fm["total_var"] - (fm["energy_var"] + fm["alignment_var"] + 2 * fm["energy_alignment_cov"])) < 1e-12)
    # MC over y,e independent
    Rmc = 30000
    Lsy = np.linalg.cholesky(Ry); Lse = np.linalg.cholesky(Re)
    e_tot = np.zeros(Rmc); a_tot = np.zeros(Rmc)
    for r in range(Rmc):
        et = 0.0; at = 0.0
        for _rr in range(q):
            y = muy + Lsy @ rng.normal(size=Nfull)
            e = mue + Lse @ rng.normal(size=m)
            et += w * float(y @ (Csmall @ y))
            at += alpha * float(e @ (L @ y))
        e_tot[r] = et; a_tot[r] = at
    ck.check("alignment_mean_mc", abs(float(np.mean(a_tot)) - fm["alignment_mean"]) < max(4 * float(np.std(a_tot, ddof=1) / math.sqrt(Rmc)), 0.03),
             {"mc": float(np.mean(a_tot)), "analytic": fm["alignment_mean"]})
    ck.check("alignment_var_mc", abs(float(np.var(a_tot, ddof=1)) - fm["alignment_var"]) < 0.06 * max(fm["alignment_var"], 1.0),
             {"mc": float(np.var(a_tot, ddof=1)), "analytic": fm["alignment_var"]})
    cov_ea_mc = float(np.cov(e_tot, a_tot, ddof=1)[0, 1])
    ck.check("energy_alignment_cov_mc", abs(cov_ea_mc - fm["energy_alignment_cov"]) < 0.08 * max(abs(fm["energy_alignment_cov"]), 1.0),
             {"mc": cov_ea_mc, "analytic": fm["energy_alignment_cov"]})
    ck.check("full_total_mean_mc", abs(float(np.mean(e_tot + a_tot)) - fm["total_mean"]) < 0.05 * max(abs(fm["total_mean"]), 1.0),
             {"mc": float(np.mean(e_tot + a_tot)), "analytic": fm["total_mean"]})
    ck.check("full_total_var_mc", abs(float(np.var(e_tot + a_tot, ddof=1)) - fm["total_var"]) < 0.08 * max(fm["total_var"], 1.0),
             {"mc": float(np.var(e_tot + a_tot, ddof=1)), "analytic": fm["total_var"]})
    out["fixtures"]["alignment_full_nmse"] = {
        "analytic": fm, "mc": {
            "energy_mean": float(np.mean(e_tot)), "energy_var": float(np.var(e_tot, ddof=1)),
            "alignment_mean": float(np.mean(a_tot)), "alignment_var": float(np.var(a_tot, ddof=1)),
            "ea_cov": cov_ea_mc, "total_mean": float(np.mean(e_tot + a_tot)),
            "total_var": float(np.var(e_tot + a_tot, ddof=1)),
        },
    }

    # Fixture 4: production Ridge operator parity (direct solve vs SVD/engine prediction map; feature-only arms)
    sys.path.insert(0, str(HERE.parent / "icme_r12"))
    sys.path.insert(0, str(HERE.parent / "icme_r10"))
    sys.path.insert(0, str(HERE.parent / "p6/p6b1"))
    sys.path.insert(0, str(HERE.parent / "p6/p6a1"))
    import r12_engine as eng  # noqa: E402
    import r12_synthetic as syn  # noqa: E402
    P_pool, T, pp, qq = 22, 120, 24, 5
    X = rng.normal(size=(P_pool, T, pp))
    Y = rng.normal(size=(P_pool, T, qq))
    manifest = an.make_manifest_from_seed(98765)
    Xseg, Yseg, folds = an.segments_from_manifest(X[:9], Y[:9], manifest, "N9")
    Xe = X[9:].reshape(-1, pp)
    cache = syn.build_feature_cache(Xseg, folds, Xe)
    st = cache["outer_state"]
    n = cache["n_outer"]
    mrows = cache["n_eval_rows"]
    alpha = 37.5 * n
    fac = st["singular_values"] / (st["singular_values"] ** 2 + alpha)
    M = (cache["Q_eval"] * fac[None, :]) @ st["U"].T
    L_map = np.full((mrows, n), 1.0 / n) + M
    # direct solve map
    Xall = np.concatenate([Xseg[s] for s in sorted(Xseg)], axis=0)
    Yall = np.concatenate([Yseg[s] for s in sorted(Yseg)], axis=0)
    mu = Xall.mean(axis=0); sd = Xall.std(axis=0, ddof=0); sd = np.where(sd <= 0, 1.0, sd)
    Z = (Xall - mu) / sd; zb = Z.mean(axis=0); Zc = Z - zb
    Ze = (Xe - mu) / sd; Yc = Yall - Yall.mean(axis=0)
    W = np.linalg.solve(Zc.T @ Zc + alpha * np.eye(pp), Zc.T @ Yc)
    b = Yall.mean(0) - zb @ W
    P_direct = Ze @ W + b
    P_map = L_map @ Yall
    ck.check("production_operator_prediction_parity", float(np.max(np.abs(P_direct - P_map))) < 1e-8,
             {"max_abs": float(np.max(np.abs(P_direct - P_map)))})
    ck.check("production_operator_intercept_identity",
             float(np.max(np.abs(L_map @ np.ones(n) - 1.0))) < 1e-9,
             {"max_abs": float(np.max(np.abs(L_map @ np.ones(n) - 1.0)))})
    # Embed and compare embedded L predictions to direct
    lay2 = an.build_union_layout(manifest["n3_pids"], manifest["n9_offsets"])
    L_emb = an.embed_rect(L_map, lay2["idx_N9"])
    Y_union = np.zeros((600, qq))
    Y_union[lay2["idx_N9"]] = Yall
    ck.check("embedded_operator_prediction_parity",
             float(np.max(np.abs(L_emb @ Y_union - P_map))) < 1e-8,
             {"max_abs": float(np.max(np.abs(L_emb @ Y_union - P_map)))})

    # Fixture 5: estimated/random normalization denominator mismatch.
    # small energy ratio y^T Q y / Vhat(y), Vhat uses sample variance of y rows (same y)
    Nden = 20; qden = 1
    Ad = rng.normal(size=(Nden, Nden)); Qd = Ad @ Ad.T / Nden
    Sd = np.eye(Nden)
    mean_fixed, var_fixed = an.quad_form_moments(Qd, Sd, None)
    # Vhat(y)=mean(y^2) correlated with numerator; ratio = (y^T Q y)/(mean y^2)
    Rmc = 60000
    yd = rng.normal(size=(Rmc, Nden))
    quad = np.einsum("ri,ij,rj->r", yd, Qd, yd)
    vhat = np.mean(yd * yd, axis=1)
    ratio = quad / vhat
    ck.check("estimated_denominator_differs_from_fixedV",
             abs(float(np.var(ratio, ddof=1)) - var_fixed) > 0.2 * max(abs(var_fixed), 1e-6),
             {"mc_ratio_mean": float(np.mean(ratio)), "fixed_V_formula_mean": mean_fixed,
              "mc_ratio_var": float(np.var(ratio, ddof=1)), "fixed_V_var": var_fixed})
    # independent denominator: E[num/V]=E[num]*E[1/V] != E[num]/E[V]
    Vind = rng.chisquare(df=10, size=Rmc) / 10.0
    ratio_ind = quad / Vind
    ck.check("independent_denominator_jensen",
             abs(float(np.mean(ratio_ind)) - mean_fixed / float(np.mean(Vind))) > 0.02 * max(abs(mean_fixed), 1e-6),
             {"mc": float(np.mean(ratio_ind)), "E_num/E_V": mean_fixed / float(np.mean(Vind)),
              "E_num*E_1/V": mean_fixed * float(np.mean(1.0 / Vind))})
    out["fixtures"]["random_denominator"] = {
        "fixed_V_mean": mean_fixed, "fixed_V_var": var_fixed,
        "mc_same_y_ratio_mean": float(np.mean(ratio)), "mc_same_y_ratio_var": float(np.var(ratio, ddof=1)),
        "mc_independent_denominator_mean": float(np.mean(ratio_ind)),
        "E_num_div_E_V": mean_fixed / float(np.mean(Vind)),
        "E_num_times_E_invV": mean_fixed * float(np.mean(1.0 / Vind)),
    }

    # Fixture 6: outcome-adaptive CV plug-in penalty is not a fixed-operator distribution.
    # Small design, repeated null target draws; compare plug-in fixed alpha moment vs MC selected energy.
    npart, Tseg, psmall, qsmall = 3, 14, 10, 2
    Xs = rng.normal(size=(npart * Tseg, psmall))
    Xe_s = rng.normal(size=(20, psmall))
    segs_x = {i: Xs[i * Tseg:(i + 1) * Tseg] for i in range(npart)}
    folds_s = [{"inner_fold": 0, "fit_slots": [1, 2], "validation_slots": [0]},
               {"inner_fold": 1, "fit_slots": [0, 2], "validation_slots": [1]},
               {"inner_fold": 2, "fit_slots": [0, 1], "validation_slots": [2]}]
    grid = (1e-3, 1e-2, 0.1, 1.0, 10.0)
    Rmc = 400
    selected = []; energies = []
    for r in range(Rmc):
        Yd = rng.normal(size=(npart * Tseg, qsmall))
        segs = {i: {"x": segs_x[i], "y": Yd[i * Tseg:(i + 1) * Tseg], "length": Tseg} for i in range(npart)}
        inner = eng.inner_selection(segs, folds_s, alpha_grid=grid, budget=None)
        sel = float(inner["selected_alpha_normalized"])
        selected.append(sel)
        outer = eng.prepare_state(Xs, Yd)
        Qe = eng.eval_operator(outer, Xe_s)
        pred = eng.predict_from_Q(outer, Qe, sel * outer["n_train"], Yd)
        energies.append(float(np.mean(pred * pred)))
    # Naive fixed-alpha plug-in mean at average selected alpha vs MC average energy
    alpha_mean_sel = float(np.mean(selected))
    # fixed operator at alpha_mean_sel under iid target covariance (training rows variance 1)
    outer0 = eng.prepare_state(Xs, np.zeros((npart * Tseg, qsmall)))
    Qe0 = eng.eval_operator(outer0, Xe_s)
    # Q operator in full 3*Tseg dims for fixed alpha, per eval participant average over Xe rows and ROIs
    fac = outer0["singular_values"] / (outer0["singular_values"] ** 2 + alpha_mean_sel * outer0["n_train"])
    Lmap = np.full((Xe_s.shape[0], Xs.shape[0]), 1.0 / Xs.shape[0]) + (
        (Qe0 * fac[None, :]) @ outer0["U"].T)
    C = Lmap.T @ Lmap / Xe_s.shape[0]  # average over eval rows; qsmall ROIs each weight1/q
    mean_plugin = float(np.trace(C @ np.eye(Xs.shape[0])))
    var_plugin = float((2.0 / qsmall) * np.trace(C @ C))
    ck.check("adaptive_plugin_mean_mismatch",
             abs(mean_plugin - float(np.mean(energies))) > 0.05 * max(abs(float(np.mean(energies))), 1e-6),
             {"plugin_mean_at_avg_alpha": mean_plugin, "mc_selected_mean": float(np.mean(energies)),
              "avg_selected_alpha": alpha_mean_sel})
    ck.check("adaptive_selection_nondegenerate", len(set(selected)) >= 2)
    out["fixtures"]["adaptive_cv_plugin"] = {
        "alpha_grid": list(grid), "n_mc": Rmc,
        "selection_counts": {str(a): int(sum(1 for x in selected if x == a)) for a in grid},
        "mean_selected_alpha": alpha_mean_sel,
        "plugin_mean_at_mean_selected_alpha": mean_plugin,
        "plugin_var_at_mean_selected_alpha": var_plugin,
        "mc_selected_energy_mean": float(np.mean(energies)),
        "mc_selected_energy_var": float(np.var(energies, ddof=1)),
    }

    out["checks"] = ck.items
    out["n_checks"] = len(ck.items)
    out["n_failures"] = int(sum(0 if c["pass"] else 1 for c in ck.items))
    out["status"] = "PASS" if out["n_failures"] == 0 else "FAIL"
    rc.write_json(HERE / "R12F_B_DERIVATION_VERIFICATION.json", out)
    print(f"R12F-B derivation verification: {out['status']} ({out['n_checks']} checks, {out['n_failures']} failures)")
    return 0 if out["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
