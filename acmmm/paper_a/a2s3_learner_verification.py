"""A2-S3 Task 2 learner verification before substantive scoring.

Verifies gradient/objective finite differences, convergence diagnostics,
SciPy reference-solver parity, identical d=1 behavior to A2-S1, orthogonal
rotation invariance without coordinate-wise preprocessing, oracle nuisance
removal, additive negative controls and positive interaction controls using
verification-only synthetic seeds. Synthetic-only; no prospective grid scoring.
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2s3_common as c3  # noqa: E402
from acmmm.paper_a import a2s1_common as s1c  # noqa: E402
from acmmm.paper_a import a2s1_practical_simulation as s1p  # noqa: E402

FD_EPS = 1e-6


def _loss_from_fit(X: np.ndarray, y: np.ndarray, fit: dict[str, Any]) -> np.ndarray:
    eta = fit["intercept"] + np.asarray(X, dtype=np.float64) @ fit["coef"]
    return np.logaddexp(0.0, eta) - np.asarray(y, dtype=np.float64) * eta


def _loss_mean(X: np.ndarray, y: np.ndarray, fit: dict[str, Any]) -> float:
    return float(np.mean(_loss_from_fit(X, y, fit)))


def _eval_base_rows(P: np.ndarray, n: int, seed: int, d: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    x1, x2, y, eps1, eps2 = c3.generate_base_rows(P, n, rng)
    z1, z2 = c3.build_modalities(x1, x2, eps1, eps2, d)
    return x1, x2, y, z1, z2


def _fit_pipeline_on_arrays(X: np.ndarray, y: np.ndarray, fold: np.ndarray, X_eval: np.ndarray, y_eval: np.ndarray, lambda_override: float | None = None) -> dict[str, Any]:
    if lambda_override is not None:
        fit = c3.fit_logistic(X, y, lambda_override)
        return {"fit": fit, "lambda": float(lambda_override), "loss_eval": _loss_from_fit(X_eval, y_eval, fit)}
    sel = c3.select_lambda_cv(X, y, fold, c3.LAM_GRID, {})
    fit = c3.fit_logistic(X, y, sel["selected_lambda"])
    return {"fit": fit, "lambda": float(sel["selected_lambda"]), "selection": sel, "loss_eval": _loss_from_fit(X_eval, y_eval, fit)}


def run(stage: Path, public_receipt: Path) -> dict[str, Any]:
    t0 = time.time()
    c3.require_scope(stage)
    historical = c3.verify_preserved()
    cfg_path = WORKTREE / "acmmm/paper_a/A2S3_FROZEN_EXPERIMENT_CONFIG.json"
    freeze_path = c3.PUBLIC_RECEIPT_DIR / "A2S3_PROTOCOL_FREEZE_RECEIPT.json"
    math_path = c3.PUBLIC_RECEIPT_DIR / "A2S3_MATH_VERIFICATION_RECEIPT.json"
    for p in (cfg_path, freeze_path, math_path):
        if not p.is_file():
            raise FileNotFoundError(f"Required frozen/verification artifact missing: {p.name}")
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if freeze.get("status") != "A2S3_TASK2_PROTOCOL_FROZEN_BEFORE_SUBSTANTIVE_SCORING" or not freeze.get("all_validation_checks_passed"):
        raise ValueError("Protocol freeze receipt invalid")
    if freeze.get("public_config_sha256") != c3.sha256_file(cfg_path):
        raise ValueError("Frozen config hash mismatch")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if c3.canonical_sha(cfg) != freeze.get("config_canonical_sha256"):
        raise ValueError("Frozen config canonical hash mismatch")
    if cfg.get("task1_math_verification_receipt_sha256") != c3.sha256_file(math_path):
        raise ValueError("Frozen config task1 receipt hash mismatch")
    math_rcpt = json.loads(math_path.read_text(encoding="utf-8"))
    if math_rcpt.get("status") != "A2S3_TASK1_MATH_VERIFIED" or not math_rcpt.get("all_checks_passed"):
        raise ValueError("Task1 math verification not passed")
    bases = {b["name"]: b["P"] for b in c3.build_base_distributions()}
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {"config_sha256": c3.sha256_file(cfg_path), "freeze_receipt_sha256": c3.sha256_file(freeze_path)}

    # 0. Design/parameter count verification.
    design_checks = []
    rng_design = np.random.default_rng(c3.VERIFY_SEED_BASE + 1)
    for d in c3.DIMS:
        x1, x2, y, z1, z2 = _eval_base_rows(bases["A2S1_Q_primary"], 17, c3.VERIFY_SEED_BASE + 10 + d, d)
        XA = c3.build_slope_design(z1, z2, "A")
        XB = c3.build_slope_design(z1, z2, "B")
        pc = c3.parameter_counts(d)
        # Direct reconstruction of design columns.
        outer_direct = np.stack([z1[:, a] * z2[:, b] for a in range(d) for b in range(d)], axis=1)
        design_checks.append({
            "d": d, "XA_shape": list(XA.shape), "XB_shape": list(XB.shape),
            "A_columns_ok": bool(np.array_equal(XA, np.concatenate([z1, z2], axis=1))),
            "B_outer_order_ok": bool(np.array_equal(XB[:, 2 * d:], outer_direct)),
            "B_total_equals_d_plus_1_squared": bool(pc["B_total_equals_d_plus_1_squared"] and pc["B_total_including_intercept"] == XB.shape[1] + 1 and pc["A_total_including_intercept"] == XA.shape[1] + 1),
            "parameter_count_d2_over_n": [float(d * d / n) for n in c3.N_SIZES],
        })
    checks["design_and_parameter_counts_ok"] = all(r["A_columns_ok"] and r["B_outer_order_ok"] and r["B_total_equals_d_plus_1_squared"] for r in design_checks)
    details["design_checks"] = design_checks

    # 1. Finite-difference gradients on interior parameters.
    rng_fd = np.random.default_rng(c3.VERIFY_SEED_BASE + 2)
    fd_records = []
    max_fd_grad = 0.0
    for d in c3.DIMS:
        x1, x2, y, z1, z2 = _eval_base_rows(bases["A2S1_Q_primary"], 48, c3.VERIFY_SEED_BASE + 100 + d, d)
        for model in ("A", "B"):
            X = c3.build_slope_design(z1, z2, model)
            lambdas = [1.0] if d != 4 else [0.1, 1.0, 10.0, 100.0]
            for lam in lambdas:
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
                fd_records.append({"d": d, "model": model, "lam": float(lam), "max_abs_grad_error": err, "n_gradient_components": int(theta_full.size)})
    checks["finite_difference_gradients_ok"] = max_fd_grad <= 1e-4
    details["finite_difference"] = {"max_abs_gradient_error": max_fd_grad, "tolerance": 1e-4, "records_count": len(fd_records), "records": fd_records}

    # 2. Convergence/objective diagnostics across all d/n/lambda/model reps (verification data only).
    fit_records = []
    max_fit_grad = 0.0
    max_obj_recompute_diff = 0.0
    total_repr_fits = 0
    for dist_name in c3.DIST_NAMES:
        P = bases[dist_name]
        for d in c3.DIMS:
            x1, x2, y, z1, z2 = _eval_base_rows(P, 256, c3.VERIFY_SEED_BASE + 2000 + 100 * c3.DIST_NAMES.index(dist_name) + d, d)
            for model in ("A", "B"):
                X = c3.build_slope_design(z1, z2, model)
                for lam in c3.LAM_GRID:
                    stats: dict[str, Any] = {}
                    fit = c3.fit_logistic(X, y, float(lam), stats)
                    obj, gi, gc = c3.objective_gradient(X, y, fit["intercept"], fit["coef"], float(lam))
                    diff = abs(obj - fit["objective"])
                    max_obj_recompute_diff = max(max_obj_recompute_diff, diff)
                    max_fit_grad = max(max_fit_grad, float(fit["grad_inf"]))
                    if not fit["converged"] or fit["fallback_single_class"]:
                        raise RuntimeError("Unexpected verification fit fallback")
                    total_repr_fits += 1
                    fit_records.append({
                        "dist": dist_name, "d": d, "model": model, "lam": float(lam),
                        "objective": float(obj), "grad_inf": float(fit["grad_inf"]),
                        "n_iter": int(fit["n_iter"]), "fallback": False,
                    })
    checks["representative_fits_converged_objective_gradient_ok"] = max_fit_grad <= c3.GRAD_VALID_TOL and max_obj_recompute_diff <= 1e-10
    details["representative_fits"] = {"total_fits": total_repr_fits, "max_grad_inf": max_fit_grad, "max_objective_recompute_diff": max_obj_recompute_diff, "grad_tol": c3.GRAD_VALID_TOL}

    # 3. Reference solver parity (SciPy L-BFGS-B) on representative d/model/lambda draws.
    parity_records = []
    max_parity_obj = 0.0
    max_parity_param = 0.0
    for d in c3.DIMS:
        P = bases["A2S1_Q_primary"]
        x1, x2, y, z1, z2 = _eval_base_rows(P, 256, c3.VERIFY_SEED_BASE + 300 + d, d)
        for model in ("A", "B"):
            X = c3.build_slope_design(z1, z2, model)
            for lam in c3.LAM_GRID:
                fit = c3.fit_logistic(X, y, float(lam))
                ref = c3.scipy_reference_fit(X, y, float(lam))
                od = abs(float(fit["objective"]) - float(ref["objective"]))
                pd = float(max(np.max(np.abs(fit["coef"] - ref["coef"])), abs(float(fit["intercept"]) - float(ref["intercept"]))))
                max_parity_obj = max(max_parity_obj, od)
                max_parity_param = max(max_parity_param, pd)
                parity_records.append({"d": d, "model": model, "lam": float(lam), "obj_abs_diff": od, "param_max_abs_diff": pd, "scipy_success": bool(ref["success"]), "scipy_grad_inf": float(ref["grad_inf"]), "scipy_nit": int(ref["nit"])})
    checks["scipy_reference_parity_ok"] = max_parity_obj <= 1e-7 and max_parity_param <= 1e-4 and all(r["scipy_success"] for r in parity_records)
    details["scipy_parity"] = {"max_objective_abs_diff": max_parity_obj, "max_param_abs_diff": max_parity_param, "obj_tol": 1e-7, "param_tol": 1e-4, "records": parity_records}

    # 4. Identical d=1 behavior to A2-S1 CPU/Newton fitter.
    d1_records = []
    max_d1_param = 0.0
    max_d1_obj = 0.0
    max_d1_risk = 0.0
    for di, dist_name in enumerate(c3.DIST_NAMES):
        P = bases[dist_name]
        rng_d = np.random.default_rng(c3.VERIFY_SEED_BASE + 4000 + di)
        x1, x2, y, eps1, eps2 = c3.generate_base_rows(P, 128, rng_d)
        x1b = ((x1 + 1) // 2).astype(int)
        x2b = ((x2 + 1) // 2).astype(int)
        cells = x1b * 2 + x2b
        counts = np.zeros((4, 2), dtype=np.float64)
        for cell in range(4):
            counts[cell, 0] = float(np.sum((cells == cell) & (y == 0)))
            counts[cell, 1] = float(np.sum((cells == cell) & (y == 1)))
        z1 = x1[:, None]; z2 = x2[:, None]
        for model, phi_s1, inter in (("A", s1p.PHI_A, False), ("B", s1p.PHI_B, True)):
            X = c3.build_slope_design(z1, z2, model)
            # Explicit design parity on four cell prototypes.
            cells_proto = [(0, 0), (0, 1), (1, 0), (1, 1)]
            X_proto = np.stack([c3.build_slope_design(np.array([[2.0 * a - 1.0]]), np.array([[2.0 * b - 1.0]]), model)[0] for a, b in cells_proto], axis=0)
            if not np.array_equal(X_proto, phi_s1[:, 1:]):
                raise RuntimeError("d=1 design differs from A2-S1 centered design")
            for lam in c3.LAM_GRID:
                fit = c3.fit_logistic(X, y, float(lam))
                s1fit = s1p.fit_draw(counts, phi_s1, float(lam))
                theta_ours = np.concatenate([[fit["intercept"]], fit["coef"]])
                theta_s1 = np.asarray(s1fit["theta"], dtype=np.float64)
                pd = float(np.max(np.abs(theta_ours - theta_s1)))
                od = abs(float(fit["objective"]) - float(s1fit["objective"]))
                risk_ours = _loss_mean(X, y, fit)  # same finite sample; population parity below
                # exact population risk on four cells
                P_pop_risk_ours = s1c.population_nll_logistic(P, theta_ours, interaction=inter)
                P_pop_risk_s1 = s1c.population_nll_logistic(P, theta_s1, interaction=inter)
                rd = abs(float(P_pop_risk_ours - P_pop_risk_s1))
                max_d1_param = max(max_d1_param, pd)
                max_d1_obj = max(max_d1_obj, od)
                max_d1_risk = max(max_d1_risk, rd)
                d1_records.append({"dist": dist_name, "model": model, "lam": float(lam), "param_max_abs_diff": pd, "objective_abs_diff": od, "population_risk_abs_diff": rd, "s1_iterations": int(s1fit["iterations"]), "our_iterations": int(fit["n_iter"])})
    checks["d1_identical_to_a2s1_ok"] = max_d1_param <= 1e-4 and max_d1_obj <= 1e-7 and max_d1_risk <= 1e-8
    details["d1_parity"] = {"max_param_abs_diff": max_d1_param, "max_objective_abs_diff": max_d1_obj, "max_population_risk_abs_diff": max_d1_risk, "risk_tolerance": 1e-8, "records": d1_records}

    # 5. Orthogonal rotation invariance without coordinate-wise preprocessing (fixed + tuned).
    rot_records = []
    max_rot_eta = 0.0
    max_rot_norm = 0.0
    max_rot_risk = 0.0
    max_rot_orth_err = 0.0
    rot_lambda_mismatch = 0
    for cell_idx, cell in enumerate(cfg["task3_prospective_experiment"]["primary_rotation_subset"]):
        P = bases[cell["distribution"]]
        n = int(cell["n"]); d = int(cell["d"])
        Q1 = c3.orthogonal_matrix(d, int(cfg["task3_prospective_experiment"]["seeds"]["rotation_seed_base"]) + 100 * d)
        Q2 = c3.orthogonal_matrix(d, int(cfg["task3_prospective_experiment"]["seeds"]["rotation_seed_base"]) + 100 * d + 1)
        max_rot_orth_err = max(max_rot_orth_err, float(np.max(np.abs(Q1.T @ Q1 - np.eye(d)))), float(np.max(np.abs(Q2.T @ Q2 - np.eye(d)))))
        for rep in (0, 1):
            seed_off = 1_000_000 + 1000 * cell_idx + rep
            x1, x2, y, eps1, eps2 = c3.generate_base_rows(P, n, np.random.default_rng(c3.VERIFY_SEED_BASE + 5000 + seed_off))
            xe1, xe2, ye, eeps1, eeps2 = c3.generate_base_rows(P, 1024, np.random.default_rng(c3.VERIFY_SEED_BASE + 6000 + seed_off))
            z1, z2 = c3.build_modalities(x1, x2, eps1, eps2, d)
            ze1, ze2 = c3.build_modalities(xe1, xe2, eeps1, eeps2, d)
            z1r, z2r = c3.build_rotated_modalities(z1, z2, Q1, Q2)
            ze1r, ze2r = c3.build_rotated_modalities(ze1, ze2, Q1, Q2)
            fold = c3.stratified_fold_ids(y, np.random.default_rng(c3.VERIFY_SEED_BASE + 7000 + seed_off), 3)
            for model in ("A", "B"):
                X = c3.build_slope_design(z1, z2, model); Xr = c3.build_slope_design(z1r, z2r, model)
                E = c3.build_slope_design(ze1, ze2, model); Er = c3.build_slope_design(ze1r, ze2r, model)
                # Fixed lambda=1.
                f = c3.fit_logistic(X, y, 1.0); fr = c3.fit_logistic(Xr, y, 1.0)
                eta = f["intercept"] + E @ f["coef"]; etar = fr["intercept"] + Er @ fr["coef"]
                eta_diff = float(np.max(np.abs(eta - etar)))
                norm_diff = float(abs(float(np.linalg.norm(f["coef"])) - float(np.linalg.norm(fr["coef"]))))
                risk_diff = float(abs(float(np.mean(np.logaddexp(0.0, eta) - ye * eta)) - float(np.mean(np.logaddexp(0.0, etar) - ye * etar))))
                max_rot_eta = max(max_rot_eta, eta_diff); max_rot_norm = max(max_rot_norm, norm_diff); max_rot_risk = max(max_rot_risk, risk_diff)
                # Tuned 3-fold CV.
                po = _fit_pipeline_on_arrays(X, y, fold, E, ye)
                pr = _fit_pipeline_on_arrays(Xr, y, fold, Er, ye)
                if float(po["lambda"]) != float(pr["lambda"]):
                    rot_lambda_mismatch += 1
                eta_t = po["fit"]["intercept"] + E @ po["fit"]["coef"]; etar_t = pr["fit"]["intercept"] + Er @ pr["fit"]["coef"]
                eta_diff_t = float(np.max(np.abs(eta_t - etar_t)))
                norm_diff_t = float(abs(float(np.linalg.norm(po["fit"]["coef"])) - float(np.linalg.norm(pr["fit"]["coef"]))))
                risk_diff_t = float(abs(float(np.mean(po["loss_eval"])) - float(np.mean(pr["loss_eval"]))))
                max_rot_eta = max(max_rot_eta, eta_diff_t); max_rot_norm = max(max_rot_norm, norm_diff_t); max_rot_risk = max(max_rot_risk, risk_diff_t)
                rot_records.append({
                    "cell": cell, "rep": rep, "model": model,
                    "fixed_eta_max_abs_diff": eta_diff, "fixed_coef_norm_abs_diff": norm_diff, "fixed_risk_abs_diff": risk_diff,
                    "tuned_selected_lambda_orig": float(po["lambda"]), "tuned_selected_lambda_rot": float(pr["lambda"]),
                    "tuned_eta_max_abs_diff": eta_diff_t, "tuned_coef_norm_abs_diff": norm_diff_t, "tuned_risk_abs_diff": risk_diff_t,
                })
    checks["orthogonal_invariance_ok"] = max_rot_eta <= 1e-4 and max_rot_norm <= 1e-4 and max_rot_risk <= 1e-6 and max_rot_orth_err <= 1e-12 and rot_lambda_mismatch == 0
    details["orthogonal_invariance"] = {"max_eta_abs_diff": max_rot_eta, "max_coef_norm_abs_diff": max_rot_norm, "max_risk_abs_diff": max_rot_risk, "max_orthogonality_error": max_rot_orth_err, "lambda_mismatches": rot_lambda_mismatch, "records": rot_records}

    # 6. Oracle nuisance removal.
    oracle_records = []
    max_oracle_param = 0.0
    max_oracle_risk = 0.0
    for d in (16, 32):
        P = bases["A2S1_Q_primary"]
        x1, x2, y, eps1, eps2 = c3.generate_base_rows(P, 256, np.random.default_rng(c3.VERIFY_SEED_BASE + 8000 + d))
        xe1, xe2, ye, eeps1, eeps2 = c3.generate_base_rows(P, 2048, np.random.default_rng(c3.VERIFY_SEED_BASE + 8100 + d))
        z1, z2 = c3.build_modalities(x1, x2, eps1, eps2, d)
        ze1, ze2 = c3.build_modalities(xe1, xe2, eeps1, eeps2, d)
        fold = c3.stratified_fold_ids(y, np.random.default_rng(c3.VERIFY_SEED_BASE + 8200 + d), 3)
        for model in ("A", "B"):
            X = c3.build_slope_design(z1, z2, model)
            Xe = c3.build_slope_design(ze1, ze2, model)
            # True signal-only features: x1,x2,(x1*x2) in canonical order.
            if model == "A":
                Xsig = np.stack([x1, x2], axis=1); Xesig = np.stack([xe1, xe2], axis=1)
            else:
                Xsig = np.stack([x1, x2, x1 * x2], axis=1); Xesig = np.stack([xe1, xe2, xe1 * xe2], axis=1)
            Xd1 = c3.build_slope_design(x1[:, None], x2[:, None], model)
            Xed1 = c3.build_slope_design(xe1[:, None], xe2[:, None], model)
            # Confirm oracle signal design equals d=1 design exactly.
            if not (np.array_equal(Xsig, Xd1) and np.array_equal(Xesig, Xed1)):
                raise RuntimeError("Oracle signal design differs from d=1 design")
            for regime in ("fixed", "tuned"):
                if regime == "fixed":
                    ffull = c3.fit_logistic(X, y, 1.0); foracle = c3.fit_logistic(Xsig, y, 1.0); fd1 = c3.fit_logistic(Xd1, y, 1.0)
                    lfull = float(np.mean(_loss_from_fit(Xe, ye, ffull))); loracle = float(np.mean(_loss_from_fit(Xesig, ye, foracle))); ld1 = float(np.mean(_loss_from_fit(Xed1, ye, fd1)))
                else:
                    pof = _fit_pipeline_on_arrays(X, y, fold, Xe, ye)
                    poo = _fit_pipeline_on_arrays(Xsig, y, fold, Xesig, ye)
                    pod = _fit_pipeline_on_arrays(Xd1, y, fold, Xed1, ye)
                    ffull = pof["fit"]; foracle = poo["fit"]; fd1 = pod["fit"]
                    lfull = float(np.mean(pof["loss_eval"])); loracle = float(np.mean(poo["loss_eval"])); ld1 = float(np.mean(pod["loss_eval"]))
                # Parameter parity oracle vs d=1 full theta.
                p_diff = float(max(np.max(np.abs(foracle["coef"] - fd1["coef"])), abs(float(foracle["intercept"]) - float(fd1["intercept"]))))
                r_diff = float(abs(loracle - ld1))
                max_oracle_param = max(max_oracle_param, p_diff)
                max_oracle_risk = max(max_oracle_risk, r_diff)
                oracle_records.append({"d": d, "model": model, "regime": regime, "oracle_vs_d1_param_max_abs_diff": p_diff, "oracle_vs_d1_risk_abs_diff": r_diff, "full_risk": lfull, "oracle_risk": loracle, "d1_risk": ld1, "full_minus_oracle_risk": float(lfull - loracle)})
    checks["oracle_nuisance_removal_ok"] = max_oracle_param <= 1e-12 and max_oracle_risk <= 1e-12
    details["oracle_nuisance_removal"] = {"max_oracle_vs_d1_param_abs_diff": max_oracle_param, "max_oracle_vs_d1_risk_abs_diff": max_oracle_risk, "tolerance": 1e-12, "records": oracle_records}

    # 7. Additive negative controls and positive interaction controls (population + finite sample).
    control_records = {}
    pop_gap = {}
    for dist_name in c3.DIST_NAMES:
        P = bases[dist_name]
        popA = s1c.fit_population_additive(P, interaction=False)
        popB = s1c.fit_population_additive(P, interaction=True)
        pop_gap[dist_name] = float(popA["population_nll_nats"] - popB["population_nll_nats"])
    finite_records = {}
    for di, dist_name in enumerate(c3.DIST_NAMES):
        P = bases[dist_name]
        advantages = []
        for rep in range(20):
            x1, x2, y, eps1, eps2 = c3.generate_base_rows(P, 512, np.random.default_rng(c3.VERIFY_SEED_BASE + 9_000_000 + 10_000 * di + rep))
            xe1, xe2, ye, _, _ = c3.generate_base_rows(P, 4096, np.random.default_rng(c3.VERIFY_SEED_BASE + 9_500_000 + 10_000 * di + rep))
            z1 = x1[:, None]; z2 = x2[:, None]
            XA = c3.build_slope_design(z1, z2, "A"); XB = c3.build_slope_design(z1, z2, "B")
            fA = c3.fit_logistic(XA, y, 1.0); fB = c3.fit_logistic(XB, y, 1.0)
            EA = c3.build_slope_design(xe1[:, None], xe2[:, None], "A"); EB = c3.build_slope_design(xe1[:, None], xe2[:, None], "B")
            rA = float(np.mean(_loss_from_fit(EA, ye, fA))); rB = float(np.mean(_loss_from_fit(EB, ye, fB)))
            advantages.append(rA - rB)
        adv_arr = np.asarray(advantages, dtype=np.float64)
        finite_records[dist_name] = {
            "n_train": 512, "d": 1, "lambda": 1.0, "replicates": 20, "n_eval": 4096,
            "mean_fusion_advantage_A_minus_B_nats": float(np.mean(adv_arr)),
            "se_across_verification_draws": float(np.std(adv_arr, ddof=1) / math.sqrt(adv_arr.size)),
            "min": float(np.min(adv_arr)), "max": float(np.max(adv_arr)),
        }
    checks["additive_negative_controls_ok"] = all(abs(pop_gap[n]) <= 1e-10 and finite_records[n]["mean_fusion_advantage_A_minus_B_nats"] <= 0.003 for n in c3.ADDITIVE_CONTROLS)
    checks["positive_interaction_controls_ok"] = all(pop_gap[n] > 0.005 and finite_records[n]["mean_fusion_advantage_A_minus_B_nats"] > 0.005 for n in c3.INTERACTION_GENERATING)
    details["controls"] = {"population_fusion_gap_A_minus_B_nats": pop_gap, "finite_sample": finite_records, "additive_pop_abs_tol": 1e-10, "additive_finite_mean_max": 0.003, "positive_pop_min": 0.005, "positive_finite_mean_min": 0.005}

    checks["frozen_config_and_math_verified_before_scoring"] = True
    checks["historical_status_preserved"] = bool(historical)
    all_passed = all(checks.values())
    if not all_passed:
        raise RuntimeError(f"A2-S3 learner verification failed checks: {[k for k, v in checks.items() if not v]}")
    private = {
        "schema_version": "paper_a_a2s3_learner_verification_private_v1",
        "status": "A2S3_TASK2_LEARNERS_VERIFIED_BEFORE_SCORING",
        "all_checks_passed": True,
        "synthetic_only": True,
        "checks": checks,
        "details": details,
        "cpu_seconds": float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime),
        "wall_seconds": float(time.time() - t0),
        "gpu_hours": 0.0,
    }
    priv_path = stage / "learner_verification_v1/learner_verification_private_v1.json"
    priv_path.parent.mkdir(parents=True, exist_ok=True)
    if priv_path.exists():
        raise FileExistsError("Refusing to overwrite learner verification private result")
    c3.write_json(priv_path, private)
    public = {
        "schema_version": "paper_a_a2s3_learner_verification_receipt_v1",
        "status": "A2S3_TASK2_LEARNERS_VERIFIED_BEFORE_SCORING",
        "date": "2026-12-20",
        "all_checks_passed": True,
        "synthetic_only": True,
        "scope_preflight_sha256": c3.EXPECTED_SCOPE_SHA,
        "starting_head": c3.EXPECTED_START_HEAD,
        "frozen_config_sha256": c3.sha256_file(cfg_path),
        "frozen_config_canonical_sha256": freeze["config_canonical_sha256"],
        "protocol_freeze_receipt_sha256": c3.sha256_file(freeze_path),
        "task1_math_receipt_sha256": c3.sha256_file(math_path),
        "historical_status_preserved": {
            "gate_i": "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET", "gate_d_scientifically_established": False,
            "a2l_final_classification": "NOT_QUALIFIED", "a2m_classification": "PARTIALLY_READY",
            "a2h_classification": "PARTIALLY_READY", "a2s1_status": "A2_S1_COMPLETE_VERIFIED_STOP_AFTER_A2S1",
            "a2s2_status": "A2_S2_COMPLETE_VERIFIED_STOP_AFTER_A2S2", "a2s2_decision": "SCREENING_DOES_NOT_PROGRESS",
            "preserved_receipt_hashes": historical,
        },
        "verification_summary": {
            "checks_total": len(checks), "checks_passed": int(sum(bool(v) for v in checks.values())), "check_names": sorted(checks.keys()),
            "design_and_parameter_counts": details["design_checks"],
            "finite_difference_max_abs_gradient_error": details["finite_difference"]["max_abs_gradient_error"],
            "finite_difference_tolerance": 1e-4,
            "representative_fits_total": details["representative_fits"]["total_fits"],
            "representative_fits_max_grad_inf": details["representative_fits"]["max_grad_inf"],
            "representative_fits_max_objective_recompute_diff": details["representative_fits"]["max_objective_recompute_diff"],
            "representative_fits_gradient_tolerance": c3.GRAD_VALID_TOL,
            "scipy_parity_max_objective_abs_diff": details["scipy_parity"]["max_objective_abs_diff"],
            "scipy_parity_max_param_abs_diff": details["scipy_parity"]["max_param_abs_diff"],
            "scipy_parity_records_count": len(details["scipy_parity"]["records"]),
            "d1_parity_max_param_abs_diff": details["d1_parity"]["max_param_abs_diff"],
            "d1_parity_max_objective_abs_diff": details["d1_parity"]["max_objective_abs_diff"],
            "d1_parity_max_population_risk_abs_diff": details["d1_parity"]["max_population_risk_abs_diff"],
            "d1_parity_records_count": len(details["d1_parity"]["records"]),
            "orthogonal_invariance_max_eta_diff": details["orthogonal_invariance"]["max_eta_abs_diff"],
            "orthogonal_invariance_max_coef_norm_diff": details["orthogonal_invariance"]["max_coef_norm_abs_diff"],
            "orthogonal_invariance_max_risk_diff": details["orthogonal_invariance"]["max_risk_abs_diff"],
            "orthogonal_invariance_lambda_mismatches": details["orthogonal_invariance"]["lambda_mismatches"],
            "orthogonal_invariance_records_count": len(details["orthogonal_invariance"]["records"]),
            "oracle_recovery_max_param_diff": details["oracle_nuisance_removal"]["max_oracle_vs_d1_param_abs_diff"],
            "oracle_recovery_max_risk_diff": details["oracle_nuisance_removal"]["max_oracle_vs_d1_risk_abs_diff"],
            "oracle_recovery_records": details["oracle_nuisance_removal"]["records"],
            "population_fusion_gap_A_minus_B_nats": details["controls"]["population_fusion_gap_A_minus_B_nats"],
            "finite_sample_controls": details["controls"]["finite_sample"],
        },
        "checks": checks,
        "resource_summary": {"cpu_seconds_self": private["cpu_seconds"], "wall_seconds": private["wall_seconds"], "gpu_hours": 0.0, "synthetic_only": True},
        "private_results_file_sha256": c3.sha256_file(priv_path),
        "stop_boundary": "STOP after A2-S3; no A2-S4, real data, checkpoints, packages, GPU training, LSMI, confirmation, selector development or historical protocol modification.",
    }
    if public_receipt.exists():
        raise FileExistsError("Refusing to overwrite public learner verification receipt")
    c3.write_json(public_receipt, public)
    c3.write_versioned_log(stage / "logs_v1", "a2s3_learner_verification_formal_run", json.dumps({
        "status": public["status"], "checks": len(checks), "all_pass": True,
        "max_fd_grad": max_fd_grad, "max_rot_eta": max_rot_eta,
        "cpu_seconds": private["cpu_seconds"], "wall_seconds": private["wall_seconds"],
        "receipt_sha256": c3.sha256_file(public_receipt),
    }, indent=2))
    return public


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=c3.STAGE_ROOT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=c3.PUBLIC_RECEIPT_DIR / "A2S3_LEARNER_VERIFICATION_RECEIPT.json")
    args = parser.parse_args()
    try:
        out = run(args.stage_root, args.public_receipt)
        print(json.dumps({"status": out["status"], "all_checks_passed": out["all_checks_passed"], "checks": out["verification_summary"]["checks_total"], "receipt_sha256": c3.sha256_file(args.public_receipt)}, indent=2))
    except Exception:
        log = c3.write_versioned_log(args.stage_root / "logs_v1", "a2s3_learner_verification_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": log.name}))
        raise


if __name__ == "__main__":
    main()
