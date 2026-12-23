"""A2-S7B Task 2: exact-enumeration controlled population mechanism experiments."""

from __future__ import annotations

import collections
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit

from acmmm.paper_a import a2s7b_common as c
from acmmm.paper_a import a2s7b_core as core

X = core.CELL_X
Z = core.CELL_Z
XZ = core.CELL_XZ
B_BASIS = np.column_stack([np.ones(core.N_CELLS), X, Z])
FULL_BASIS = np.column_stack([np.ones(core.N_CELLS), X, Z, XZ])


def product_marginal_cells(f_cells: np.ndarray) -> np.ndarray:
    F = np.asarray(f_cells, dtype=np.float64).reshape(3, 2)
    row_mean = F.mean(axis=1, keepdims=True)
    col_mean = F.mean(axis=0, keepdims=True)
    global_mean = F.mean()
    return (row_mean + col_mean - global_mean).reshape(-1)


def affine_coeffs_from_cells(eta: np.ndarray, probs: np.ndarray) -> np.ndarray:
    sw = np.sqrt(probs)
    coef, *_ = np.linalg.lstsq(B_BASIS * sw[:, None], eta * sw, rcond=None)
    return np.asarray(coef, dtype=np.float64)


def joint_ls_coeffs(f_cells: np.ndarray, probs: np.ndarray) -> np.ndarray:
    A = B_BASIS.T @ (probs[:, None] * B_BASIS)
    rhs = B_BASIS.T @ (probs * f_cells)
    return np.linalg.solve(A, rhs)


def fit_population_soft_logistic(design: np.ndarray, probs: np.ndarray, p_y: np.ndarray) -> dict[str, Any]:
    w = np.zeros(design.shape[1], dtype=np.float64)
    for it in range(1, 101):
        eta = design @ w
        mu = expit(eta)
        loss = float(np.sum(probs * (np.logaddexp(0.0, eta) - p_y * eta)))
        grad = design.T @ (probs * (mu - p_y))
        g_inf = float(np.max(np.abs(grad)))
        if g_inf <= 1e-13:
            break
        wgt = np.maximum(probs * mu * (1.0 - mu), 1e-14)
        H = design.T @ (design * wgt[:, None])
        step = np.linalg.solve(H, -grad)
        dirderiv = float(np.dot(grad, step))
        alpha = 1.0; accepted = False
        for _ in range(60):
            w_new = w + alpha * step
            eta_new = design @ w_new
            loss_new = float(np.sum(probs * (np.logaddexp(0.0, eta_new) - p_y * eta_new)))
            if np.isfinite(loss_new) and loss_new <= loss + 1e-4 * alpha * dirderiv:
                w = w_new; loss = loss_new; accepted = True; break
            alpha *= 0.5
        if not accepted:
            break
    eta = design @ w
    grad = design.T @ (probs * (expit(eta) - p_y))
    return {"w": w, "cells": eta, "loss": float(np.sum(probs * (np.logaddexp(0.0, eta) - p_y * eta))),
            "grad_inf": float(np.max(np.abs(grad)))}


def predictor_metrics(f_cells: np.ndarray, probs: np.ndarray, gt: dict[str, Any],
                      a_star_cells: np.ndarray, true_cells: np.ndarray) -> dict[str, Any]:
    R_f = core.risk_cells(f_cells, probs, gt)
    R_A = core.risk_cells(a_star_cells, probs, gt)
    R_true = core.risk_cells(true_cells, probs, gt)
    D2_cells = product_marginal_cells(f_cells)
    d2 = affine_coeffs_from_cells(D2_cells, probs)
    d3 = joint_ls_coeffs(f_cells, probs)
    D2I_cells = B_BASIS @ np.asarray([d3[0], d2[1], d2[2]])
    D2S_cells = B_BASIS @ np.asarray([d2[0], d3[1], d3[2]])
    D3_cells = B_BASIS @ d3
    projs = {"D2": D2_cells, "D2-I": D2I_cells, "D2-S": D2S_cells, "D3": D3_cells}
    Rp = {k: core.risk_cells(v, probs, gt) for k, v in projs.items()}
    L = {k: Rp[k] - R_f for k in projs}
    U = R_A - R_f
    G = {k: L[k] - U for k in projs}
    out = {
        "R_f": R_f, "R_A_star": R_A, "R_true_conditional": R_true,
        "teacher_excess_risk": R_f - R_true,
        "teacher_logit_rmse": core.logit_rmse_cells(f_cells, true_cells, probs),
        "teacher_correctly_specified": bool(float(np.max(np.abs(f_cells - true_cells))) <= 1e-9),
        "R_D2": Rp["D2"], "R_D2I": Rp["D2-I"], "R_D2S": Rp["D2-S"], "R_D3": Rp["D3"],
        "L_D2": L["D2"], "L_D2I": L["D2-I"], "L_D2S": L["D2-S"], "L_D3": L["D3"],
        "U": U, "G_D2": G["D2"], "G_D2I": G["D2-I"], "G_D2S": G["D2-S"], "G_D3": G["D3"],
        "D3_minus_D2_risk": Rp["D3"] - Rp["D2"],
        "D2_minus_D2I_risk": Rp["D2"] - Rp["D2-I"],
        "D2_minus_D2S_risk": Rp["D2"] - Rp["D2-S"],
        "strict_reversal_D2_to_D3": bool(L["D2"] > 0.0 and L["D3"] < 0.0),
        "practical_reversal_D2_to_D3": bool(L["D2"] >= c.PRACTICAL and L["D3"] <= -c.PRACTICAL),
        "opposite_sign_any": bool(L["D2"] * L["D3"] < 0.0),
        "strict_reversal_D2_to_D2I": bool(L["D2"] > 0.0 and L["D2-I"] < 0.0),
        "strict_reversal_D2_to_D2S": bool(L["D2"] > 0.0 and L["D2-S"] < 0.0),
        "D2_coeff": d2.tolist(), "D3_coeff": d3.tolist(),
        "projections_cells": {k: v.tolist() for k, v in projs.items()},
    }
    out["utility_sign"] = "positive" if U > 1e-9 else ("negative" if U < -1e-9 else "neutral")
    out["projection_gap_sign_D2"] = "positive" if out["G_D2"] > 1e-9 else ("negative" if out["G_D2"] < -1e-9 else "neutral")
    return out


def main() -> None:
    t0 = time.time()
    cfg = c.read_json(c.config_path())
    pfreeze = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S7B_PROTOCOL_FREEZE_RECEIPT.json")
    rfreeze = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S7B_REPETITION_FREEZE_RECEIPT.json")
    if pfreeze.get("status") != "A2S7B_PROTOCOL_FROZEN_BEFORE_OUTCOME_ANALYSIS":
        raise RuntimeError("protocol not frozen")
    if rfreeze.get("status") != "A2S7B_REPETITIONS_FROZEN_BEFORE_SCORING":
        raise RuntimeError("repetitions not frozen before scoring")
    if c.sha_file(c.config_path()) != pfreeze["frozen_config_sha256"]:
        raise RuntimeError("config hash mismatch")
    pcfg = cfg["population_experiments"]
    dist_grid = cfg["distribution_family"]["grid"]
    gt_grid = pcfg["ground_truth_grid"]
    teacher_grid = pcfg["fixed_teacher_grid"]
    tol = pcfg["tolerances"]
    max_norm_err = 0.0; max_grad_A = 0.0; max_grad_B = 0.0; max_B_true = 0.0
    fixed_rows: list[dict[str, Any]] = []
    popopt_rows: list[dict[str, Any]] = []
    targeted_dist_teacher_additive_truth: list[dict[str, Any]] = []
    proposed_key_rows: list[dict[str, Any]] = []
    proposed_check = None

    for dist in dist_grid:
        a = float(dist["a"]); b = float(dist["b"])
        probs = core.dist_probs(a, b)
        if float(probs.min()) <= 0.0 or abs(float(probs.sum()) - 1.0) > tol["normalization"]:
            raise RuntimeError(f"invalid population distribution {dist['id']}")
        max_norm_err = max(max_norm_err, abs(float(probs.sum()) - 1.0))
        for gt in gt_grid:
            true_cells = core.true_logit_cells(gt)
            p_y = expit(true_cells)
            A_fit = fit_population_soft_logistic(B_BASIS, probs, p_y)
            B_fit = fit_population_soft_logistic(FULL_BASIS, probs, p_y)
            max_grad_A = max(max_grad_A, A_fit["grad_inf"])
            max_grad_B = max(max_grad_B, B_fit["grad_inf"])
            max_B_true = max(max_B_true, float(np.max(np.abs(B_fit["cells"] - true_cells))))
            A_star_cells = B_BASIS @ A_fit["w"]
            # Population-optimal bilinear predictor B*: use fitted cells and verify equals true logit.
            B_star_cells = B_fit["cells"]
            popm = predictor_metrics(B_star_cells, probs, gt, A_star_cells, true_cells)
            # For B* oracle additive utility, recompute U as R(A*)-R(B*) (already in metrics f=B*)
            popm.update({"distribution_id": dist["id"], "a": a, "b": b, "category": dist["category"],
                         "gt_id": gt["id"], "gt_type": gt["type"],
                         "A_star_coeff": A_fit["w"].tolist(), "B_star_coeff": B_fit["w"].tolist(),
                         "A_star_grad_inf": A_fit["grad_inf"], "B_star_grad_inf": B_fit["grad_inf"],
                         "B_star_minus_true_max_abs": float(np.max(np.abs(B_star_cells - true_cells)))})
            popopt_rows.append(popm)

            for teacher in teacher_grid:
                alpha = float(teacher["alpha"]); beta = float(teacher["beta"])
                f_cells = alpha * X + beta * XZ
                m = predictor_metrics(f_cells, probs, gt, A_star_cells, true_cells)
                row = {"distribution_id": dist["id"], "a": a, "b": b, "category": dist["category"],
                       "E_XZ": float(2.0 * a / 3.0), "E_X2Z": float(2.0 * b / 9.0),
                       "gt_id": gt["id"], "gt_type": gt["type"],
                       "teacher_id": teacher["id"], "alpha": alpha, "beta": beta}
                row.update(m)
                fixed_rows.append(row)
                if dist["a"] == 0.0 and abs(dist["b"] - 1.2) < 1e-12 and abs(alpha) < 1e-12 and abs(beta - 1.0) < 1e-12:
                    pass
                if abs(alpha - 0.0) < 1e-12 and abs(beta - 1.0) < 1e-12 and gt["id"] == "additive_gamma1.5":
                    targeted_dist_teacher_additive_truth.append({
                        "distribution_id": dist["id"], "a": a, "b": b, "category": dist["category"],
                        "E_XZ": float(2.0 * a / 3.0), "E_X2Z": float(2.0 * b / 9.0),
                        "L_D2": m["L_D2"], "L_D2I": m["L_D2I"], "L_D2S": m["L_D2S"], "L_D3": m["L_D3"],
                        "U": m["U"], "G_D2": m["G_D2"], "G_D3": m["G_D3"],
                        "D3_minus_D2_risk": m["D3_minus_D2_risk"],
                        "strict_reversal_D2_to_D3": m["strict_reversal_D2_to_D3"],
                        "practical_reversal_D2_to_D3": m["practical_reversal_D2_to_D3"],
                        "teacher_correctly_specified": m["teacher_correctly_specified"],
                        "teacher_excess_risk": m["teacher_excess_risk"],
                    })
                # exact proposed configuration row
                if (dist["a"] == 0.0 and abs(dist["b"] - 1.35) < 1e-12
                        and gt["id"] == "additive_gamma1.5" and abs(alpha) < 1e-12 and abs(beta - 1.0) < 1e-12):
                    proposed_check = dict(row)

    # Summary aggregations
    def _summ(sub: list[dict[str, Any]]) -> dict[str, Any]:
        return {"n_rows": len(sub),
                "strict_reversals": sum(1 for r in sub if r["strict_reversal_D2_to_D3"]),
                "practical_reversals": sum(1 for r in sub if r["practical_reversal_D2_to_D3"]),
                "opposite_sign_any": sum(1 for r in sub if r["opposite_sign_any"]),
                "strict_reversal_D2_to_D2I": sum(1 for r in sub if r["strict_reversal_D2_to_D2I"]),
                "strict_reversal_D2_to_D2S": sum(1 for r in sub if r["strict_reversal_D2_to_D2S"]),
                "mean_L_D2": float(np.mean([r["L_D2"] for r in sub])) if sub else None,
                "mean_L_D3": float(np.mean([r["L_D3"] for r in sub])) if sub else None,
                "mean_U": float(np.mean([r["U"] for r in sub])) if sub else None,
                "mean_D3_minus_D2_risk": float(np.mean([r["D3_minus_D2_risk"] for r in sub])) if sub else None,
                "mean_teacher_excess_risk": float(np.mean([r["teacher_excess_risk"] for r in sub])) if sub else None}

    summary: dict[str, Any] = {
        "fixed_by_category": {k: _summ([r for r in fixed_rows if r["category"] == k])
                              for k in sorted(set(r["category"] for r in fixed_rows))},
        "fixed_by_gt_type": {k: _summ([r for r in fixed_rows if r["gt_type"] == k])
                             for k in sorted(set(r["gt_type"] for r in fixed_rows))},
        "fixed_by_utility_sign": {k: _summ([r for r in fixed_rows if r["utility_sign"] == k])
                                  for k in sorted(set(r["utility_sign"] for r in fixed_rows))},
        "fixed_by_teacher_correctness": {str(k): _summ([r for r in fixed_rows if r["teacher_correctly_specified"] == k])
                                         for k in (True, False)},
        "fixed_by_teacher": {t["id"]: _summ([r for r in fixed_rows if r["teacher_id"] == t["id"]])
                             for t in teacher_grid},
        "fixed_by_teacher_and_utility_sign": {
            f"{t['id']}|{sgn}": _summ([r for r in fixed_rows if r["teacher_id"] == t["id"] and r["utility_sign"] == sgn])
            for t in teacher_grid for sgn in ("positive", "neutral", "negative")
        },
        "fixed_by_category_and_truth": {
            f"{cat}|{typ}": _summ([r for r in fixed_rows if r["category"] == cat and r["gt_type"] == typ])
            for cat in sorted(set(r["category"] for r in fixed_rows))
            for typ in sorted(set(r["gt_type"] for r in fixed_rows))
        },
        "population_optimal_by_category": {}, "population_optimal_by_gt_id": {},
        "population_optimal_by_gt_type": {},
    }
    for k in sorted(set(r["category"] for r in popopt_rows)):
        summary["population_optimal_by_category"][k] = _summ([r for r in popopt_rows if r["category"] == k])
    for k in sorted(set(r["gt_id"] for r in popopt_rows)):
        summary["population_optimal_by_gt_id"][k] = _summ([r for r in popopt_rows if r["gt_id"] == k])
    for k in sorted(set(r["gt_type"] for r in popopt_rows)):
        summary["population_optimal_by_gt_type"][k] = _summ([r for r in popopt_rows if r["gt_type"] == k])

    # Moment contrast correlations in fixed grid for descriptive mechanism interpretation.
    def corr(xk: str, yk: str) -> dict[str, Any]:
        x = np.asarray([r[xk] for r in fixed_rows], dtype=np.float64)
        y = np.asarray([r[yk] for r in fixed_rows], dtype=np.float64)
        return {"pearson": float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 and np.std(y) > 0 else None,
                "n": len(fixed_rows)}
    summary["fixed_correlations"] = {
        "L_D3_vs_E_XZ": corr("E_XZ", "L_D3"),
        "L_D3_vs_E_X2Z": corr("E_X2Z", "L_D3"),
        "D3_minus_D2_risk_vs_E_XZ": corr("E_XZ", "D3_minus_D2_risk"),
        "D3_minus_D2_risk_vs_E_X2Z": corr("E_X2Z", "D3_minus_D2_risk"),
    }

    checks = {
        "population_distributions_full_support_normalized": max_norm_err <= tol["normalization"],
        "population_optimal_A_gradients": max_grad_A <= tol["A_star_gradient_inf"],
        "population_optimal_B_gradients": max_grad_B <= tol["A_star_gradient_inf"],
        "B_star_equals_true_logit_in_span": max_B_true <= tol["B_star_equals_g_true_max_abs"],
        "fixed_grid_row_count": len(fixed_rows) == len(dist_grid) * len(gt_grid) * len(teacher_grid),
        "population_optimal_row_count": len(popopt_rows) == len(dist_grid) * len(gt_grid),
        "targeted_moment_grid_row_count": len(targeted_dist_teacher_additive_truth) == len(dist_grid),
    }
    checks["proposed_population_check_matches_math"] = bool(
        proposed_check is not None
        and abs(proposed_check["L_D2"] - 0.015196004885908) <= 1e-8
        and abs(proposed_check["L_D3"] + 0.063341827680512) <= 1e-8
        and abs(proposed_check["U"] + 0.130201073025864) <= 1e-8
        and proposed_check["strict_reversal_D2_to_D3"])
    # Additional identity checks on all rows.
    max_identity_err = 0.0
    for r in fixed_rows + popopt_rows:
        for P in ("D2", "D3"):
            max_identity_err = max(max_identity_err,
                                   abs((r[f"L_{P}"] - r["U"]) - r[f"G_{P}"]))
        max_identity_err = max(max_identity_err,
                               abs(r["D3_minus_D2_risk"] - (r["L_D3"] - r["L_D2"])))
    checks["population_L_U_G_and_D3_D2_identities"] = max_identity_err <= 1e-12
    all_ok = all(checks.values())
    stage = c.stage()
    exp_dir = stage / "experiments_v1"; exp_dir.mkdir(parents=True, exist_ok=True)
    fixed_priv = exp_dir / "population_fixed_teacher_rows_private_v1.json"
    pop_priv = exp_dir / "population_optimal_rows_private_v1.json"
    c.write_json(fixed_priv, {"rows": fixed_rows, "targeted_distribution_grid": targeted_dist_teacher_additive_truth})
    c.write_json(pop_priv, {"rows": popopt_rows})
    receipt = {
        "schema_version": "paper_a_a2s7b_population_results_receipt_v1",
        "status": "A2S7B_POPULATION_RESULTS_COMPUTED" if all_ok else "A2S7B_POPULATION_RESULTS_FAILED",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "protocol_config_sha256": pfreeze["frozen_config_sha256"],
        "protocol_freeze_receipt_sha256": c.sha_file(c.PUBLIC_RECEIPT_DIR / "A2S7B_PROTOCOL_FREEZE_RECEIPT.json"),
        "repetition_freeze_receipt_sha256": c.sha_file(c.PUBLIC_RECEIPT_DIR / "A2S7B_REPETITION_FREEZE_RECEIPT.json"),
        "private_full_fixed_rows_sha256": c.sha_file(fixed_priv),
        "private_population_optimal_rows_sha256": c.sha_file(pop_priv),
        "design_counts": {"distributions": len(dist_grid), "ground_truths": len(gt_grid),
                          "fixed_teachers": len(teacher_grid), "fixed_rows": len(fixed_rows),
                          "population_optimal_rows": len(popopt_rows)},
        "max_normalization_error": max_norm_err,
        "max_grad_inf_A_star": max_grad_A, "max_grad_inf_B_star": max_grad_B,
        "max_abs_B_star_minus_true_logit": max_B_true,
        "max_LUG_identity_error": max_identity_err,
        "summary": summary,
        "proposed_configuration": proposed_check,
        "targeted_distribution_grid_teacher_alpha0_beta1_additive_truth": targeted_dist_teacher_additive_truth,
        "checks_total": len(checks), "checks_passed": sum(1 for v in checks.values() if v),
        "all_checks_passed": bool(all_ok), "checks": checks,
        "timing": {"population_cpu_s": c.process_cpu_seconds(), "population_wall_s": float(time.time() - t0)},
        "stop_boundary": cfg["stop_boundary"],
    }
    out = c.PUBLIC_RECEIPT_DIR / "A2S7B_POPULATION_RESULTS_RECEIPT.json"
    c.write_json(out, receipt)
    print(json.dumps({"status": receipt["status"], "checks": receipt["checks_passed"], "total": receipt["checks_total"],
                      "fixed_rows": len(fixed_rows), "popopt_rows": len(popopt_rows),
                      "proposed_strict_reversal": proposed_check["strict_reversal_D2_to_D3"] if proposed_check else None,
                      "fixed_strict_reversals": summary["fixed_by_category"]["independent"]["strict_reversals"],
                      "receipt_sha256": c.sha_file(out)}, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
