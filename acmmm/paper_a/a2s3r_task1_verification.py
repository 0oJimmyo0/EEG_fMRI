"""A2-S3R Task 1 verification: stronger-regularization learners A/B/C.

Verifies feature coding, finite-difference gradients, objective recomputation,
solver convergence, exact C reductions (C(λ,λ)=B; C(λ,∞)=A), representative
independent SciPy parity, orthogonal rotation invariance (including separate
additive/interaction norms), warm-start vs cold-start equivalence, and exact
CV caching identities. Verification-only synthetic seeds; no prospective
scoring. Synthetic-only.
"""

from __future__ import annotations

import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import collections
import json
import math
import platform
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

import numpy
import scipy
import sklearn

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2s3_common as c3  # noqa: E402
from acmmm.paper_a import a2s3r_common as r  # noqa: E402

FD_EPS = 1e-6


def _eval_rows(P: np.ndarray, n: int, seed: int, d: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    x1, x2, y, eps1, eps2 = c3.generate_base_rows(P, n, rng)
    z1, z2 = c3.build_modalities(x1, x2, eps1, eps2, d)
    rng_e = np.random.default_rng(int(seed) + 17)
    xe1, xe2, ye, eeps1, eeps2 = c3.generate_base_rows(P, n, rng_e)
    ze1, ze2 = c3.build_modalities(xe1, xe2, eeps1, eeps2, d)
    return z1, z2, y, ze1, ze2, ye, x1


def _predict(X: np.ndarray, fit: dict[str, Any]) -> np.ndarray:
    return float(fit["intercept"]) + np.asarray(X, dtype=np.float64) @ np.asarray(fit["coef"], dtype=np.float64)


def _loss_mean(X: np.ndarray, y: np.ndarray, fit: dict[str, Any]) -> float:
    eta = _predict(X, fit)
    return float(np.mean(np.logaddexp(0.0, eta) - np.asarray(y, dtype=np.float64) * eta))


def scipy_reference_fit_c_original(XA: np.ndarray, Xint: np.ndarray, y: np.ndarray, lam_add: float, lam_int: float) -> dict[str, Any]:
    """Independent direct-original-coordinate SciPy reference for C (no scaling)."""
    XA = np.asarray(XA, dtype=np.float64); Xint = np.asarray(Xint, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    p_add = XA.shape[1]; p_int = Xint.shape[1]
    def fun(theta: np.ndarray) -> tuple[float, np.ndarray]:
        b = float(theta[0]); wa = theta[1:1 + p_add]; wi = theta[1 + p_add:]
        eta = b + XA @ wa + Xint @ wi
        nll = float(np.sum(np.logaddexp(0.0, eta) - y * eta))
        obj = float(nll + 0.5 * float(lam_add) * float(np.dot(wa, wa)) + 0.5 * float(lam_int) * float(np.dot(wi, wi)))
        q = expit(eta); r = q - y
        g = np.empty(theta.size, dtype=np.float64)
        g[0] = float(np.sum(r))
        g[1:1 + p_add] = XA.T @ r + float(lam_add) * wa
        g[1 + p_add:] = Xint.T @ r + float(lam_int) * wi
        return obj, g
    res = minimize(fun, np.zeros(1 + p_add + p_int), method="L-BFGS-B", jac=True,
                   options={"gtol": 1e-11, "ftol": 1e-15, "maxiter": 5000, "maxls": 100})
    obj, g = fun(np.asarray(res.x, dtype=np.float64))
    return {
        "success": bool(res.success), "message": str(res.message), "nit": int(getattr(res, "nit", -1)),
        "intercept": float(res.x[0]), "coef_add": np.asarray(res.x[1:1 + p_add], dtype=np.float64),
        "coef_int": np.asarray(res.x[1 + p_add:], dtype=np.float64),
        "objective": float(obj), "grad_inf": float(np.max(np.abs(g))),
    }


def run(stage: Path, public_receipt: Path) -> dict[str, Any]:
    t0 = time.time()
    r.require_scope(stage)
    historical = r.verify_preserved()
    bases = {b["name"]: b["P"] for b in r.build_base_distributions()}
    P = bases["A2S1_Q_primary"]
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {
        "synthetic_only": True,
        "verification_only_seeds": True,
        "environment": {
            "python_version": sys.version.split()[0], "numpy_version": numpy.__version__,
            "scipy_version": scipy.__version__, "sklearn_version": sklearn.__version__,
            "platform": platform.platform(),
        },
        "historical_preserved_hashes": {k: v for k, v in historical.items() if "A2S3_" in k},
    }

    # 0. Feature coding / parameter counts preserved from A2-S3.
    design_records = []
    for d in r.DIMS:
        z1, z2, y, ze1, ze2, ye, _ = _eval_rows(P, 19, r.VERIFY_SEED_BASE + 1 + d, d)
        XA, XB, Xint = r.build_designs(z1, z2, d)
        XA3 = c3.build_slope_design(z1, z2, "A")
        XB3 = c3.build_slope_design(z1, z2, "B")
        outer = (z1[:, :, None] * z2[:, None, :]).reshape(z1.shape[0], d * d)
        pc = r.parameter_counts(d)
        design_records.append({
            "d": int(d), "XA_shape": list(XA.shape), "XB_shape": list(XB.shape), "Xint_shape": list(Xint.shape),
            "XA_exact_a2s3_A": bool(np.array_equal(XA, XA3)),
            "XB_exact_a2s3_B": bool(np.array_equal(XB, XB3)),
            "Xint_row_major_outer_exact": bool(np.array_equal(Xint, outer)),
            "Xint_equals_B_tail": bool(np.array_equal(Xint, XB[:, 2 * d:])),
            "parameter_counts_exact": bool(pc["A_total_including_intercept"] == 1 + 2 * d and pc["B_total_including_intercept"] == 1 + 2 * d + d * d and pc["B_total_equals_d_plus_1_squared"]),
        })
    checks["feature_coding_and_parameter_counts_preserved"] = all(
        x["XA_exact_a2s3_A"] and x["XB_exact_a2s3_B"] and x["Xint_row_major_outer_exact"]
        and x["Xint_equals_B_tail"] and x["parameter_counts_exact"] for x in design_records
    )
    details["design_checks"] = design_records

    # 1. Finite-difference gradients for A, B, C (interior parameters).
    rng_fd = np.random.default_rng(r.VERIFY_SEED_BASE + 2)
    fd_records = []
    max_fd_grad = 0.0
    for d in r.DIMS:
        z1, z2, y, ze1, ze2, ye, _ = _eval_rows(P, 48, r.VERIFY_SEED_BASE + 100 + d, d)
        XA, XB, Xint = r.build_designs(z1, z2, d)
        # A/B shared-penalty FD
        for model in ("A", "B"):
            X = XA if model == "A" else XB
            lam = 1.0 if d != 4 else 0.1
            theta_int = float(rng_fd.normal(0.0, 0.2))
            theta_coef = rng_fd.normal(0.0, 0.05, size=X.shape[1])
            obj0, gi0, gc0 = c3.objective_gradient(X, y, theta_int, theta_coef, lam)
            g_an = np.concatenate([[gi0], gc0])
            theta_full = np.concatenate([[theta_int], theta_coef])
            g_fd = np.empty_like(theta_full)
            for j in range(theta_full.size):
                tp = theta_full.copy(); tm = theta_full.copy()
                tp[j] += FD_EPS; tm[j] -= FD_EPS
                op, _, _ = c3.objective_gradient(X, y, float(tp[0]), tp[1:], lam)
                om, _, _ = c3.objective_gradient(X, y, float(tm[0]), tm[1:], lam)
                g_fd[j] = (op - om) / (2.0 * FD_EPS)
            err = float(np.max(np.abs(g_an - g_fd)))
            max_fd_grad = max(max_fd_grad, err)
            fd_records.append({"d": int(d), "model": model, "lambda": float(lam), "max_abs_grad_error": err, "n_components": int(theta_full.size)})
        # C separate-penalty FD
        c_pairs = [(1.0, 1.0), (0.1, 10.0), (10.0, 0.1)]
        if d <= 8:
            c_pairs += [(0.01, 100.0), (100.0, 0.01)]
        elif d == 16:
            c_pairs += [(100.0, 0.01)]
        for la, li in c_pairs:
            theta_int = float(rng_fd.normal(0.0, 0.2))
            wa = rng_fd.normal(0.0, 0.05, size=XA.shape[1])
            wi = rng_fd.normal(0.0, 0.05, size=Xint.shape[1])
            obj0, gi0, ga0, gc0 = r.objective_gradient_c(XA, Xint, y, theta_int, wa, wi, la, li)
            g_an = np.concatenate([[gi0], ga0, gc0])
            theta_full = np.concatenate([[theta_int], wa, wi])
            g_fd = np.empty_like(theta_full)
            for j in range(theta_full.size):
                tp = theta_full.copy(); tm = theta_full.copy()
                tp[j] += FD_EPS; tm[j] -= FD_EPS
                op, *_ = r.objective_gradient_c(XA, Xint, y, float(tp[0]), tp[1:1 + XA.shape[1]], tp[1 + XA.shape[1]:], la, li)
                om, *_ = r.objective_gradient_c(XA, Xint, y, float(tm[0]), tm[1:1 + XA.shape[1]], tm[1 + XA.shape[1]:], la, li)
                g_fd[j] = (op - om) / (2.0 * FD_EPS)
            err = float(np.max(np.abs(g_an - g_fd)))
            max_fd_grad = max(max_fd_grad, err)
            fd_records.append({"d": int(d), "model": "C", "lambda_add": float(la), "lambda_int": float(li), "max_abs_grad_error": err, "n_components": int(theta_full.size)})
    checks["finite_difference_gradients_ok"] = bool(max_fd_grad <= r.FD_GRAD_TOL)
    details["finite_difference"] = {"max_abs_gradient_error": max_fd_grad, "tolerance": r.FD_GRAD_TOL, "records_count": len(fd_records), "records": fd_records}

    # 2. Representative convergence/objective checks across all d for A/B and full C grid.
    fit_records = []
    max_fit_grad = 0.0
    max_obj_recomp = 0.0
    n_fits_conv = 0
    fb_counter: collections.Counter = collections.Counter()
    for d in r.DIMS:
        z1, z2, y, ze1, ze2, ye, _ = _eval_rows(P, 256, r.VERIFY_SEED_BASE + 2000 + d, d)
        XA, XB, Xint = r.build_designs(z1, z2, d)
        for model in ("A", "B"):
            X = XA if model == "A" else XB
            for lam in r.LAM_GRID_EXPANDED:
                fit = r.fit_ab_stable(X, y, float(lam))
                obj, gi, gc = c3.objective_gradient(X, y, fit["intercept"], fit["coef"], float(lam))
                diff = abs(float(obj) - float(fit["objective"]))
                max_obj_recomp = max(max_obj_recomp, diff)
                max_fit_grad = max(max_fit_grad, float(fit["grad_inf"]))
                if not fit["converged"] or fit["fallback_single_class"]:
                    raise RuntimeError("Unexpected A/B verification fallback")
                n_fits_conv += 1
                fit_records.append({"d": int(d), "model": model, "lambda": float(lam), "objective": float(obj), "grad_inf": float(fit["grad_inf"]), "n_iter": int(fit["n_iter"]), "solver_used": fit.get("solver_used", "sklearn_lbfgs")})
        # All 72 C candidates on full training draw (representative convergence).
        for la, li in r.C_CANDIDATE_PAIRS:
            fbrecs: list[dict[str, Any]] = []
            fit = r.fit_c_stable(XA, XB, y, float(la), float(li), None, fbrecs, {"stage": "task1_conv", "d": d, "la": la, "li": li})
            for rec in fbrecs:
                fb_counter[str(rec["type"])] += 1
            if math.isinf(li):
                obj, gi, gc = c3.objective_gradient(XA, y, fit["intercept"], fit["coef_add"], float(la))
                diff = abs(float(obj) - float(fit["objective"]))
                grad = max(abs(gi), float(np.max(np.abs(gc))) if gc.size else 0.0)
            else:
                obj, gi, ga, gc = r.objective_gradient_c(XA, Xint, y, fit["intercept"], fit["coef_add"], fit["coef_int"], float(la), float(li))
                diff = abs(float(obj) - float(fit["objective"]))
                grad = max(abs(gi), float(np.max(np.abs(ga))) if ga.size else 0.0, float(np.max(np.abs(gc))) if gc.size else 0.0)
            max_obj_recomp = max(max_obj_recomp, diff)
            max_fit_grad = max(max_fit_grad, float(grad))
            if grad > r.GRAD_VALID_TOL:
                raise RuntimeError(f"Verification C fit gradient failure d={d} la={la} li={li} grad={grad}")
            if not fit["converged"] or fit["fallback_single_class"]:
                raise RuntimeError("Unexpected C verification fallback")
            n_fits_conv += 1
            if not math.isinf(li) and li == la:
                pass
            fit_records.append({"d": int(d), "model": "C", "lambda_add": float(la), "lambda_int": str(li) if math.isinf(li) else float(li), "objective": float(obj), "grad_inf": float(grad), "n_iter": int(fit["n_iter"]), "solver_used": fit["solver_used"]})
    # Extreme-lambda / high-n fallback-polish stress checks (verification seeds only).
    stress_records = []
    for d in (4, 32):
        for dist_idx, dn in enumerate(("A2S1_P_primary", "A2S1_Q_primary")):
            z1s, z2s, ys, ze1s, ze2s, yes, _ = _eval_rows(bases[dn], 1024, r.VERIFY_SEED_BASE + 5000 + 10 * d + dist_idx, d)
            XAs, XBs, Xints = r.build_designs(z1s, z2s, d)
            for model, Xs in (("A", XAs), ("B", XBs)):
                for lam in (10000.0, 100000.0):
                    fbrecs_s: list[dict[str, Any]] = []
                    fit_s = r.fit_ab_stable(Xs, ys, float(lam), None, fbrecs_s, {"stage": "task1_stress"})
                    obj_s, gi_s, gc_s = c3.objective_gradient(Xs, ys, fit_s["intercept"], fit_s["coef"], float(lam))
                    grad_s = max(abs(gi_s), float(np.max(np.abs(gc_s))) if gc_s.size else 0.0)
                    max_fit_grad = max(max_fit_grad, grad_s)
                    max_obj_recomp = max(max_obj_recomp, abs(float(obj_s) - float(fit_s["objective"])))
                    for rec in fbrecs_s:
                        fb_counter[str(rec["type"])] += 1
                    if grad_s > r.GRAD_VALID_TOL or not fit_s["converged"]:
                        raise RuntimeError(f"Stress A/B fallback failed d={d} model={model} lam={lam} grad={grad_s}")
                    n_fits_conv += 1
                    stress_records.append({"d": int(d), "dist": dn, "model": model, "lambda": float(lam), "grad_inf": float(grad_s), "solver_used": fit_s.get("solver_used", "sklearn_lbfgs")})
    checks["representative_fits_converged_objective_gradient_ok"] = bool(max_fit_grad <= r.GRAD_VALID_TOL and max_obj_recomp <= 1e-10)
    details["representative_fits"] = {
        "total_fits": int(n_fits_conv), "max_grad_inf": max_fit_grad, "max_objective_recompute_diff": max_obj_recomp,
        "grad_tol": r.GRAD_VALID_TOL, "solver_fallback_or_retry_types": dict(fb_counter),
        "stress_extreme_lambda_high_n_records": stress_records,
        "records_count": len(fit_records),
    }

    # 3. Exact reductions: C(λ,λ) = B and C(λ,∞) = A.
    red_B_records = []; red_A_records = []
    max_B_obj = max_B_param = max_B_risk = 0.0
    max_A_obj = max_A_param = max_A_risk = 0.0
    for d in r.DIMS:
        z1, z2, y, ze1, ze2, ye, _ = _eval_rows(P, 128, r.VERIFY_SEED_BASE + 300 + d, d)
        XA, XB, Xint = r.build_designs(z1, z2, d)
        EA, EB, Eint = r.build_designs(ze1, ze2, d)
        for lam in r.LAM_GRID_EXPANDED:
            fb = r.fit_ab_stable(XB, y, float(lam))
            fc = r.fit_c_stable(XA, XB, y, float(lam), float(lam))
            od = abs(float(fb["objective"]) - float(fc["objective"]))
            pd = float(np.max(np.abs(np.asarray(fb["coef"]) - np.asarray(fc["coef"]))))
            etad = float(np.max(np.abs(_predict(EB, fb) - _predict(EB, fc))))
            rd = abs(_loss_mean(EB, ye, fb) - _loss_mean(EB, ye, fc))
            max_B_obj = max(max_B_obj, od); max_B_param = max(max_B_param, pd); max_B_risk = max(max_B_risk, rd)
            red_B_records.append({"d": int(d), "lambda": float(lam), "objective_abs_diff": od, "param_max_abs_diff": pd, "eta_max_abs_diff": etad, "risk_abs_diff": rd})
            fa = r.fit_ab_stable(XA, y, float(lam))
            fi = r.fit_c_stable(XA, XB, y, float(lam), math.inf)
            od = abs(float(fa["objective"]) - float(fi["objective"]))
            pd = float(max(np.max(np.abs(np.asarray(fa["coef"]) - np.asarray(fi["coef_add"]))), np.max(np.abs(np.asarray(fi["coef_int"])))))
            fi_eval = {"intercept": fi["intercept"], "coef": fi["coef_add"]}
            etad = float(np.max(np.abs(_predict(EA, fa) - _predict(EA, fi_eval))))
            rd = abs(_loss_mean(EA, ye, fa) - _loss_mean(EA, ye, fi_eval))
            max_A_obj = max(max_A_obj, od); max_A_param = max(max_A_param, pd); max_A_risk = max(max_A_risk, rd)
            red_A_records.append({"d": int(d), "lambda_add": float(lam), "lambda_int": "inf", "objective_abs_diff": od, "param_max_abs_diff": pd, "eta_max_abs_diff": etad, "risk_abs_diff": rd, "interaction_coef_norm": float(np.linalg.norm(fi["coef_int"]))})
    max_B_eta = max(x["eta_max_abs_diff"] for x in red_B_records)
    C_TO_B_ETA_TOL = 1e-3
    C_TO_B_RISK_TOL = 1e-5
    WARM_RISK_TOL = 1e-5
    checks["C_equals_B_under_equal_penalties"] = bool(max_B_obj <= r.PARITY_OBJ_TOL and max_B_param <= r.PARITY_PARAM_TOL and max_B_eta <= C_TO_B_ETA_TOL and max_B_risk <= C_TO_B_RISK_TOL)
    checks["C_equals_A_under_infinite_interaction_penalty"] = bool(max_A_obj <= 1e-12 and max_A_param <= 1e-12 and max_A_risk <= 1e-12)
    details["reduction_C_to_B"] = {"max_objective_abs_diff": max_B_obj, "max_param_abs_diff": max_B_param, "max_eta_abs_diff": max_B_eta, "max_risk_abs_diff": max_B_risk, "obj_tol": r.PARITY_OBJ_TOL, "param_tol": r.PARITY_PARAM_TOL, "eta_tol": C_TO_B_ETA_TOL, "risk_tol": C_TO_B_RISK_TOL, "records_count": len(red_B_records), "records": red_B_records}
    details["reduction_C_to_A_inf"] = {"max_objective_abs_diff": max_A_obj, "max_param_abs_diff": max_A_param, "max_risk_abs_diff": max_A_risk, "tolerance": 1e-12, "records_count": len(red_A_records), "records": red_A_records}

    # 4. Representative independent SciPy parity (A/B sklearn vs SciPy; C scaled solver vs direct original SciPy).
    parity_records = []
    max_parity_obj = 0.0; max_parity_param = 0.0
    for d in r.DIMS:
        z1, z2, y, ze1, ze2, ye, _ = _eval_rows(P, 192, r.VERIFY_SEED_BASE + 400 + d, d)
        XA, XB, Xint = r.build_designs(z1, z2, d)
        lam_par = (0.01, 1.0, 100000.0, 0.0)
        for model in ("A", "B"):
            X = XA if model == "A" else XB
            for lam in (0.1, 10.0, 100000.0):
                fit = r.fit_ab_stable(X, y, float(lam))
                ref = c3.scipy_reference_fit(X, y, float(lam))
                od = abs(float(fit["objective"]) - float(ref["objective"]))
                pd = float(max(np.max(np.abs(np.asarray(fit["coef"]) - np.asarray(ref["coef"]))), abs(float(fit["intercept"]) - float(ref["intercept"]))))
                max_parity_obj = max(max_parity_obj, od); max_parity_param = max(max_parity_param, pd)
                parity_records.append({"d": int(d), "model": model, "lambda": float(lam), "obj_abs_diff": od, "param_max_abs_diff": pd, "scipy_success": bool(ref["success"]), "scipy_grad_inf": float(ref["grad_inf"]), "scipy_nit": int(ref["nit"])})
        c_pairs = [(0.1, 10.0), (1.0, 1.0), (10.0, 0.1)]
        if d <= 8:
            c_pairs += [(0.01, 100.0), (100.0, 0.01)]
        for la, li in c_pairs:
            fit = r.fit_c_stable(XA, XB, y, float(la), float(li))
            ref = scipy_reference_fit_c_original(XA, Xint, y, float(la), float(li))
            od = abs(float(fit["objective"]) - float(ref["objective"]))
            pd = float(max(np.max(np.abs(np.asarray(fit["coef_add"]) - np.asarray(ref["coef_add"]))), np.max(np.abs(np.asarray(fit["coef_int"]) - np.asarray(ref["coef_int"]))), abs(float(fit["intercept"]) - float(ref["intercept"]))))
            max_parity_obj = max(max_parity_obj, od); max_parity_param = max(max_parity_param, pd)
            parity_records.append({"d": int(d), "model": "C", "lambda_add": float(la), "lambda_int": float(li), "obj_abs_diff": od, "param_max_abs_diff": pd, "scipy_success": bool(ref["success"]), "scipy_grad_inf": float(ref["grad_inf"]), "scipy_nit": int(ref["nit"])})
    checks["scipy_reference_parity_ok"] = bool(max_parity_obj <= r.PARITY_OBJ_TOL and max_parity_param <= r.PARITY_PARAM_TOL and all(x["scipy_success"] for x in parity_records))
    details["scipy_parity"] = {"max_objective_abs_diff": max_parity_obj, "max_param_abs_diff": max_parity_param, "obj_tol": r.PARITY_OBJ_TOL, "param_tol": r.PARITY_PARAM_TOL, "records_count": len(parity_records), "records": parity_records}

    # 5. Orthogonal rotation invariance for A, B, C (separate penalty blocks) fixed + tuned.
    rot_records = []
    max_rot_eta = max_rot_norm = max_rot_risk = max_rot_addnorm = max_rot_intnorm = 0.0
    rot_lambda_mismatch = 0
    for d in (1, 4, 8, 16, 32):
        z1, z2, y, ze1, ze2, ye, _ = _eval_rows(P, 128, r.VERIFY_SEED_BASE + 500 + d, d)
        Q1 = r.orthogonal_matrix(d, r.VERIFY_SEED_BASE + 900 + d)
        Q2 = r.orthogonal_matrix(d, r.VERIFY_SEED_BASE + 1900 + d)
        z1r, z2r = r.build_rotated_modalities(z1, z2, Q1, Q2)
        ze1r, ze2r = r.build_rotated_modalities(ze1, ze2, Q1, Q2)
        XA, XB, Xint = r.build_designs(z1, z2, d)
        XAr, XBr, Xintr = r.build_designs(z1r, z2r, d)
        EA, EB, Eint = r.build_designs(ze1, ze2, d)
        EAr, EBr, Eintr = r.build_designs(ze1r, ze2r, d)
        for regime, fit_o, fit_r, Et_o, Et_r, model in (
            ("fixed_A", r.fit_ab_stable(XA, y, 10.0), r.fit_ab_stable(XAr, y, 10.0), EA, EAr, "A"),
            ("fixed_B", r.fit_ab_stable(XB, y, 10.0), r.fit_ab_stable(XBr, y, 10.0), EB, EBr, "B"),
            ("C_equal", r.fit_c_stable(XA, XB, y, 10.0, 10.0), r.fit_c_stable(XAr, XBr, y, 10.0, 10.0), EB, EBr, "C"),
            ("C_separate", r.fit_c_stable(XA, XB, y, 10.0, 100.0), r.fit_c_stable(XAr, XBr, y, 10.0, 100.0), EB, EBr, "C"),
            ("C_separate_rev", r.fit_c_stable(XA, XB, y, 100.0, 10.0), r.fit_c_stable(XAr, XBr, y, 100.0, 10.0), EB, EBr, "C"),
            ("C_inf", r.fit_c_stable(XA, XB, y, 10.0, math.inf), r.fit_c_stable(XAr, XBr, y, 10.0, math.inf), EA, EAr, "C"),
        ):
            fo_eval = {"intercept": fit_o["intercept"], "coef": fit_o["coef_add"]} if regime == "C_inf" else fit_o
            fr_eval = {"intercept": fit_r["intercept"], "coef": fit_r["coef_add"]} if regime == "C_inf" else fit_r
            etad = float(np.max(np.abs(_predict(Et_o, fo_eval) - _predict(Et_r, fr_eval))))
            rd = abs(_loss_mean(Et_o, ye, fo_eval) - _loss_mean(Et_r, ye, fr_eval))
            if model == "C":
                no = r.coefficient_norms(np.asarray(fit_o["coef"]), d, "C")
                nr = r.coefficient_norms(np.asarray(fit_r["coef"]), d, "C")
                addnorm = abs(no["additive_l2_norm"] - nr["additive_l2_norm"])
                intnorm = abs(no["interaction_l2_norm"] - nr["interaction_l2_norm"])
            else:
                no = r.coefficient_norms(np.asarray(fit_o["coef"]), d, model)
                nr = r.coefficient_norms(np.asarray(fit_r["coef"]), d, model)
                addnorm = abs(no["additive_l2_norm"] - nr["additive_l2_norm"])
                intnorm = abs(no["interaction_l2_norm"] - nr["interaction_l2_norm"])
            norm = abs(float(np.linalg.norm(fit_o["coef"])) - float(np.linalg.norm(fit_r["coef"])))
            max_rot_eta = max(max_rot_eta, etad); max_rot_norm = max(max_rot_norm, norm); max_rot_risk = max(max_rot_risk, rd)
            max_rot_addnorm = max(max_rot_addnorm, addnorm); max_rot_intnorm = max(max_rot_intnorm, intnorm)
            rot_records.append({"d": int(d), "regime": regime, "model": model, "eta_max_abs_diff": etad, "coef_norm_abs_diff": norm, "additive_norm_abs_diff": addnorm, "interaction_norm_abs_diff": intnorm, "risk_abs_diff": rd})
    # Tuned CV rotation invariance on two verification draws (A/B/C).
    tuned_rot_records = []
    for d, n in ((4, 128), (8, 128)):
        z1, z2, y, ze1, ze2, ye, _ = _eval_rows(P, n, r.VERIFY_SEED_BASE + 700 + d, d)
        Q1 = r.orthogonal_matrix(d, r.VERIFY_SEED_BASE + 2900 + d)
        Q2 = r.orthogonal_matrix(d, r.VERIFY_SEED_BASE + 3900 + d)
        z1r, z2r = r.build_rotated_modalities(z1, z2, Q1, Q2)
        ze1r, ze2r = r.build_rotated_modalities(ze1, ze2, Q1, Q2)
        XA, XB, Xint = r.build_designs(z1, z2, d); XAr, XBr, Xintr = r.build_designs(z1r, z2r, d)
        EA, EB, Eint = r.build_designs(ze1, ze2, d); EAr, EBr, Eintr = r.build_designs(ze1r, ze2r, d)
        fold = r.stratified_fold_ids(y, np.random.default_rng(r.VERIFY_SEED_BASE + 800 + d), 3)
        selA_o = r.select_lambda_cv_ab(XA, y, fold, r.LAM_GRID_EXPANDED, "A", return_fold_fits=True)
        selB_o = r.select_lambda_cv_ab(XB, y, fold, r.LAM_GRID_EXPANDED, "B", return_fold_fits=True)
        selC_o = r.select_c_cv(XA, XB, y, fold, r.LAM_GRID_EXPANDED, a_fold_fits=selA_o["fold_fits"], b_fold_fits=selB_o["fold_fits"])
        selA_r = r.select_lambda_cv_ab(XAr, y, fold, r.LAM_GRID_EXPANDED, "A", return_fold_fits=True)
        selB_r = r.select_lambda_cv_ab(XBr, y, fold, r.LAM_GRID_EXPANDED, "B", return_fold_fits=True)
        selC_r = r.select_c_cv(XAr, XBr, y, fold, r.LAM_GRID_EXPANDED, a_fold_fits=selA_r["fold_fits"], b_fold_fits=selB_r["fold_fits"])
        fa_o = r.fit_ab_stable(XA, y, selA_o["selected_lambda"]); fa_r = r.fit_ab_stable(XAr, y, selA_r["selected_lambda"])
        fb_o = r.fit_ab_stable(XB, y, selB_o["selected_lambda"]); fb_r = r.fit_ab_stable(XBr, y, selB_r["selected_lambda"])
        fc_o = r.fit_c_stable(XA, XB, y, selC_o["selected_lambda_add"], selC_o["selected_lambda_int"])
        fc_r = r.fit_c_stable(XAr, XBr, y, selC_r["selected_lambda_add"], selC_r["selected_lambda_int"])
        lam_mis = 0
        lam_mis += int(selA_o["selected_lambda"] != selA_r["selected_lambda"])
        lam_mis += int(selB_o["selected_lambda"] != selB_r["selected_lambda"])
        lam_mis += int((selC_o["selected_lambda_add"], selC_o["selected_lambda_int"]) != (selC_r["selected_lambda_add"], selC_r["selected_lambda_int"]))
        rot_lambda_mismatch += lam_mis
        c_inf = bool(math.isinf(selC_o["selected_lambda_int"]))
        fc_o_eval = {"intercept": fc_o["intercept"], "coef": fc_o["coef_add"]} if c_inf else fc_o
        fc_r_eval = {"intercept": fc_r["intercept"], "coef": fc_r["coef_add"]} if math.isinf(selC_r["selected_lambda_int"]) else fc_r
        for regime, fo_, fr_, Eo, Er, model in (
            ("tuned_A", fa_o, fa_r, EA, EAr, "A"), ("tuned_B", fb_o, fb_r, EB, EBr, "B"),
            ("tuned_C", fc_o_eval, fc_r_eval, EA if c_inf else EB, EAr if c_inf else EBr, "C"),
        ):
            etad = float(np.max(np.abs(_predict(Eo, fo_) - _predict(Er, fr_))))
            rd = abs(_loss_mean(Eo, ye, fo_) - _loss_mean(Er, ye, fr_))
            no = r.coefficient_norms(np.asarray(fo_["coef"]), d, model); nr = r.coefficient_norms(np.asarray(fr_["coef"]), d, model)
            norm = abs(float(np.linalg.norm(fo_["coef"])) - float(np.linalg.norm(fr_["coef"])))
            max_rot_eta = max(max_rot_eta, etad); max_rot_norm = max(max_rot_norm, norm); max_rot_risk = max(max_rot_risk, rd)
            max_rot_addnorm = max(max_rot_addnorm, abs(no["additive_l2_norm"] - nr["additive_l2_norm"]))
            max_rot_intnorm = max(max_rot_intnorm, abs(no["interaction_l2_norm"] - nr["interaction_l2_norm"]))
            tuned_rot_records.append({"d": int(d), "regime": regime, "lambda_mismatch": lam_mis, "eta_max_abs_diff": etad, "coef_norm_abs_diff": norm, "additive_norm_abs_diff": abs(no["additive_l2_norm"] - nr["additive_l2_norm"]), "interaction_norm_abs_diff": abs(no["interaction_l2_norm"] - nr["interaction_l2_norm"]), "risk_abs_diff": rd})
    checks["orthogonal_rotation_invariance_ok"] = bool(max_rot_eta <= 1e-4 and max_rot_norm <= 1e-4 and max_rot_risk <= 1e-6 and max_rot_addnorm <= 1e-4 and max_rot_intnorm <= 1e-4 and rot_lambda_mismatch == 0)
    details["orthogonal_invariance"] = {
        "max_eta_abs_diff": max_rot_eta, "max_coef_norm_abs_diff": max_rot_norm, "max_additive_norm_abs_diff": max_rot_addnorm,
        "max_interaction_norm_abs_diff": max_rot_intnorm, "max_risk_abs_diff": max_rot_risk,
        "tuned_lambda_pair_mismatches": int(rot_lambda_mismatch), "records_count": len(rot_records) + len(tuned_rot_records),
        "records": rot_records, "tuned_records": tuned_rot_records,
    }

    # 6. Verified warm-start vs cold-start equivalence and CV caching identities.
    warm_records = []
    max_warm_obj = max_warm_param = max_warm_risk = 0.0
    for d in (1, 8, 32):
        z1, z2, y, ze1, ze2, ye, _ = _eval_rows(P, 128, r.VERIFY_SEED_BASE + 1000 + d, d)
        XA, XB, Xint = r.build_designs(z1, z2, d)
        EA, EB, Eint = r.build_designs(ze1, ze2, d)
        pairs = [(1e5, 1e5), (1e4, 1e5), (1e3, 1e5), (1e2, 1e5), (10.0, 1e5), (1.0, 1e5), (0.1, 1e5), (1e5, 0.1), (1e5, 0.01), (0.01, 1e4), (1.0, 10.0)]
        x0 = None
        for la, li in pairs:
            if li == la:
                li = li * 0.1 if li > 0 else li
            fit_w = r.fit_c_stable(XA, XB, y, float(la), float(li), None, None, None, x0=x0, warm=(x0 is not None))
            fit_c = r.fit_c_stable(XA, XB, y, float(la), float(li), None, None, None, x0=None, warm=False)
            x0 = np.concatenate([[fit_w["intercept"]], np.asarray(fit_w["coef_add"]), np.asarray(fit_w["coef_int"])])
            od = abs(float(fit_w["objective"]) - float(fit_c["objective"]))
            pd = float(np.max(np.abs(np.asarray(fit_w["coef"]) - np.asarray(fit_c["coef"]))))
            rd = abs(_loss_mean(EB, ye, fit_w) - _loss_mean(EB, ye, fit_c))
            max_warm_obj = max(max_warm_obj, od); max_warm_param = max(max_warm_param, pd); max_warm_risk = max(max_warm_risk, rd)
            warm_records.append({"d": int(d), "lambda_add": float(la), "lambda_int": float(li), "warm_used": bool(fit_w.get("warm_start_used", False)), "warm_iterations": int(fit_w["n_iter"]), "cold_iterations": int(fit_c["n_iter"]), "objective_abs_diff": od, "param_max_abs_diff": pd, "risk_abs_diff": rd})
    # CV caching: C matrix inf column equals A CV NLL; diagonal equals B CV NLL; selected C consistent with full grid.
    cache_records = []
    for d in (4, 8):
        z1, z2, y, ze1, ze2, ye, _ = _eval_rows(P, 192, r.VERIFY_SEED_BASE + 1200 + d, d)
        XA, XB, Xint = r.build_designs(z1, z2, d)
        fold = r.stratified_fold_ids(y, np.random.default_rng(r.VERIFY_SEED_BASE + 1300 + d), 3)
        selA = r.select_lambda_cv_ab(XA, y, fold, r.LAM_GRID_EXPANDED, "A", return_fold_fits=True)
        selB = r.select_lambda_cv_ab(XB, y, fold, r.LAM_GRID_EXPANDED, "B", return_fold_fits=True)
        selC = r.select_c_cv(XA, XB, y, fold, r.LAM_GRID_EXPANDED, a_fold_fits=selA["fold_fits"], b_fold_fits=selB["fold_fits"])
        mat = np.asarray(selC["cv_nll_matrix_by_add_rows_int_cols_inf_last"])
        max_inf_diff = max(abs(mat[ia, -1] - selA["cv_nll_by_lambda_sorted"][ia]) for ia in range(len(r.LAM_GRID_EXPANDED)))
        max_diag_diff = max(abs(mat[ia, ia] - selB["cv_nll_by_lambda_sorted"][ia]) for ia in range(len(r.LAM_GRID_EXPANDED)))
        flat = int(np.argmin(mat)); best_ia, best_ii = np.unravel_index(flat, mat.shape)
        expected_la = float(sorted(r.LAM_GRID_EXPANDED)[best_ia]); expected_li = math.inf if best_ii == len(r.LAM_GRID_EXPANDED) else float(sorted(r.LAM_GRID_EXPANDED)[best_ii])
        cache_records.append({"d": int(d), "max_inf_column_minus_A_cv_nll_diff": float(max_inf_diff), "max_diag_minus_B_cv_nll_diff": float(max_diag_diff), "selected_lambda_add": float(selC["selected_lambda_add"]), "selected_lambda_int": "inf" if math.isinf(selC["selected_lambda_int"]) else float(selC["selected_lambda_int"]), "independent_argmin_matches": bool(selC["selected_lambda_add"] == expected_la and ((math.isinf(expected_li) and math.isinf(selC["selected_lambda_int"])) or expected_li == selC["selected_lambda_int"]))})
    checks["warm_start_cold_equivalence_ok"] = bool(max_warm_obj <= r.PARITY_OBJ_TOL and max_warm_param <= r.PARITY_PARAM_TOL and max_warm_risk <= WARM_RISK_TOL)
    checks["cv_caching_exact_identities_ok"] = bool(all(x["max_inf_column_minus_A_cv_nll_diff"] <= 1e-12 and x["max_diag_minus_B_cv_nll_diff"] <= 1e-12 and x["independent_argmin_matches"] for x in cache_records))
    details["warm_start_verification"] = {"max_objective_abs_diff": max_warm_obj, "max_param_abs_diff": max_warm_param, "max_risk_abs_diff": max_warm_risk, "objective_tol": r.PARITY_OBJ_TOL, "param_tol": r.PARITY_PARAM_TOL, "risk_tol": WARM_RISK_TOL, "records": warm_records}
    details["cv_caching_verification"] = {"records": cache_records}

    all_pass = bool(all(checks.values()))
    if not all_pass:
        raise RuntimeError(f"Task1 verification checks failed: {[k for k, v in checks.items() if not v]}")
    cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    wall = float(time.time() - t0)
    private = {
        "schema_version": "paper_a_a2s3r_task1_verification_private_v1",
        "status": "A2S3R_TASK1_LEARNERS_VERIFIED_BEFORE_FREEZE",
        "date": "2026-12-21",
        "all_checks_passed": True,
        "checks": checks,
        "details": details,
        "resource_summary": {"cpu_seconds_self": cpu_self, "wall_seconds": wall, "gpu_hours": 0.0, "synthetic_only": True},
        "starting_head": r.EXPECTED_START_HEAD,
        "scope_preflight_sha256": r.EXPECTED_SCOPE_SHA,
    }
    priv_path = stage / "task1_verification_v1/task1_verification_private_v1.json"
    if priv_path.exists() or public_receipt.exists():
        raise FileExistsError("Refusing to overwrite Task1 verification outputs")
    r.write_json(priv_path, private)
    public = dict(private)
    public["schema_version"] = "paper_a_a2s3r_task1_verification_receipt_v1"
    public["private_results_file_sha256"] = r.sha256_file(priv_path)
    public["verification_summary"] = {
        "checks_total": len(checks), "checks_passed": int(sum(bool(v) for v in checks.values())),
        "max_finite_difference_grad_error": max_fd_grad,
        "representative_fits_total": int(n_fits_conv),
        "representative_fits_max_grad_inf": max_fit_grad,
        "representative_fits_max_objective_recompute_diff": max_obj_recomp,
        "C_to_B_equal_penalty_max_objective_diff": max_B_obj,
        "C_to_B_equal_penalty_max_param_diff": max_B_param,
        "C_to_B_equal_penalty_max_eta_diff": max_B_eta,
        "C_to_B_equal_penalty_max_risk_diff": max_B_risk,
        "C_to_A_inf_max_objective_diff_full": max_A_obj,
        "C_to_A_inf_max_objective_diff": max_A_obj,
        "C_to_A_inf_max_param_diff": max_A_param,
        "scipy_parity_max_objective_diff": max_parity_obj,
        "scipy_parity_max_param_diff": max_parity_param,
        "rotation_max_eta_diff": max_rot_eta,
        "rotation_max_coef_norm_diff": max_rot_norm,
        "rotation_max_additive_norm_diff": max_rot_addnorm,
        "rotation_max_interaction_norm_diff": max_rot_intnorm,
        "rotation_max_risk_diff": max_rot_risk,
        "rotation_lambda_pair_mismatches": int(rot_lambda_mismatch),
        "warm_start_max_objective_diff": max_warm_obj,
        "warm_start_max_param_diff": max_warm_param,
        "warm_start_records_count": len(warm_records),
        "cv_caching_records_count": len(cache_records),
        "verification_only_seeds_no_prospective_scoring": True,
    }
    if public_receipt.exists():
        raise FileExistsError("Refusing to overwrite public Task1 verification receipt")
    r.write_json(public_receipt, public)
    r.write_versioned_log(stage / "logs_v1", "a2s3r_task1_verification_formal_run", json.dumps({
        "status": public["status"], "checks": len(checks), "all_pass": True,
        "max_fd_grad": max_fd_grad, "max_fit_grad": max_fit_grad,
        "max_rot_eta": max_rot_eta, "cpu_seconds": cpu_self, "wall_seconds": wall,
        "receipt_sha256": r.sha256_file(public_receipt),
    }, indent=2))
    return public


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=r.STAGE_ROOT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=r.PUBLIC_RECEIPT_DIR / "A2S3R_TASK1_VERIFICATION_RECEIPT.json")
    args = parser.parse_args()
    try:
        out = run(args.stage_root, args.public_receipt)
        print(json.dumps({
            "status": out["status"], "all_checks_passed": out["all_checks_passed"],
            "summary": out["verification_summary"],
            "receipt_sha256": r.sha256_file(args.public_receipt),
        }, indent=2))
    except Exception:
        log = r.write_versioned_log(args.stage_root / "logs_v1", "a2s3r_task1_verification_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": log.name}))
        raise


if __name__ == "__main__":
    main()
