"""A2-S3 Task 3 prospective bounded synthetic experiment (frozen protocol).

Executes 5 distributions x 3 n x 5 d x 50 paired draws with nested nuisance
coordinates, fixed lambda=1 and independently tuned 3-fold CV lambdas per
family, independent common Monte Carlo evaluation (8192 per draw), rotation
subset checks, evaluation precision, solver diagnostics, timing and frozen
progression evaluation. Synthetic-only; no real data.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import norm

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2s3_common as c3  # noqa: E402

Z95 = float(norm.ppf(0.975))


def _new_stats() -> dict[str, Any]:
    return {"n_fits": 0, "sum_iterations": 0, "max_iterations": 0, "max_grad_inf": 0.0, "single_class_fallbacks": 0}


def _merge_stats(dest: dict[str, Any], src: dict[str, Any]) -> None:
    dest["n_fits"] = int(dest.get("n_fits", 0)) + int(src.get("n_fits", 0))
    dest["sum_iterations"] = int(dest.get("sum_iterations", 0)) + int(src.get("sum_iterations", 0))
    dest["max_iterations"] = max(int(dest.get("max_iterations", 0)), int(src.get("max_iterations", 0)))
    dest["max_grad_inf"] = max(float(dest.get("max_grad_inf", 0.0)), float(src.get("max_grad_inf", 0.0)))
    dest["single_class_fallbacks"] = int(dest.get("single_class_fallbacks", 0)) + int(src.get("single_class_fallbacks", 0))


def _fit_stable(X: np.ndarray, y: np.ndarray, lam: float, stats: dict[str, Any] | None = None, fallback_records: list[dict[str, Any]] | None = None, context: dict[str, Any] | None = None) -> dict[str, Any]:
    """Frozen primary sklearn L-BFGS fit with transparent predeclared SciPy fallback.

    Fallback triggers only on sklearn ConvergenceWarning or nonfinite/gradient
    tolerance failure; same summed objective/lambda is refit with frozen SciPy
    L-BFGS-B reference and validated; all fallback occurrences recorded.
    """
    try:
        return c3.fit_logistic(X, y, float(lam), stats)
    except RuntimeError as exc:
        msg = str(exc)
        if ("ConvergenceWarning" not in msg) and ("Logistic convergence/gradient failure" not in msg):
            raise
        ref = c3.scipy_reference_fit(X, y, float(lam))
        ok = bool(
            ref.get("success") is True
            and np.isfinite(float(ref["objective"]))
            and np.isfinite(float(ref["grad_inf"]))
            and float(ref["grad_inf"]) <= c3.GRAD_VALID_TOL
            and np.all(np.isfinite(ref["coef"]))
            and np.isfinite(float(ref["intercept"]))
        )
        if not ok:
            raise RuntimeError(f"Both sklearn and frozen SciPy fallback failed: sklearn={msg}; scipy={ref}") from exc
        if stats is not None:
            c3._update_stats(stats, n_iter=int(ref["nit"]), grad_inf=float(ref["grad_inf"]), fallback=False)
        if fallback_records is not None:
            rec = {"context": context or {}, "lambda": float(lam), "scipy_success": True, "scipy_nit": int(ref["nit"]), "scipy_grad_inf": float(ref["grad_inf"]), "scipy_objective": float(ref["objective"]), "sklearn_error": msg.splitlines()[0] if msg else ""}
            fallback_records.append(rec)
        return {
            "intercept": float(ref["intercept"]), "coef": np.asarray(ref["coef"], dtype=np.float64),
            "objective": float(ref["objective"]), "grad_inf": float(ref["grad_inf"]),
            "n_iter": int(ref["nit"]), "fallback_single_class": False, "converged": True,
            "solver_used": "scipy_lbfgsb_fallback",
        }


def _select_lambda_cv_stable(X: np.ndarray, y: np.ndarray, fold: np.ndarray, lam_grid: tuple[float, ...], stats: dict[str, Any], fallback_records: list[dict[str, Any]], base_context: dict[str, Any]) -> dict[str, Any]:
    cv_nll = []
    for lam in sorted(lam_grid):
        total = 0.0
        for f in range(int(fold.max()) + 1):
            tr = fold != f; va = fold == f
            ctx = dict(base_context); ctx.update({"fold": int(f), "lambda_candidate": float(lam)})
            fit = _fit_stable(X[tr], y[tr], float(lam), stats, fallback_records, ctx)
            eta = fit["intercept"] + X[va] @ fit["coef"]
            val_loss = np.logaddexp(0.0, eta) - y[va].astype(np.float64) * eta
            total += float(np.sum(val_loss))
        cv_nll.append(float(total))
    arr = np.asarray(cv_nll, dtype=np.float64)
    best_idx = int(np.argmin(arr))
    return {
        "selected_lambda": float(sorted(lam_grid)[best_idx]),
        "best_index": best_idx,
        "cv_nll_by_lambda_sorted": cv_nll,
        "lambda_grid_sorted": list(sorted(lam_grid)),
    }


def _build_designs(z1: np.ndarray, z2: np.ndarray, d: int) -> tuple[np.ndarray, np.ndarray]:
    XB = c3.build_slope_design(z1, z2, "B")
    XA = np.ascontiguousarray(XB[:, : 2 * d])
    return XA, XB


def _loss_eta(eta: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, eta) - np.asarray(y, dtype=np.float64) * eta


def _fit_loss_arrays(X_eval: np.ndarray, y_eval: np.ndarray, fit: dict[str, Any]) -> tuple[np.ndarray, float]:
    eta = fit["intercept"] + X_eval @ fit["coef"]
    loss = _loss_eta(eta, y_eval)
    return loss, eta


def _aggregate_contrast(mean_arr: np.ndarray, var_arr: np.ndarray, z: float) -> dict[str, Any]:
    """Aggregate per-draw evaluation-sample mean/variance arrays shape (...,R).

    Implements frozen total uncertainty: across-draw variance/R decomposed into
    training and evaluation components with clipping; returns mean, SE_total,
    SE_eval, SE_train, unadjusted and Bonferroni-adjusted intervals.
    """
    m = np.asarray(mean_arr, dtype=np.float64)
    v = np.asarray(var_arr, dtype=np.float64)
    R = m.shape[-1]
    M = float(c3.N_EVAL)
    cond_mean = np.mean(m, axis=-1)
    across_var = np.var(m, axis=-1, ddof=1) / R
    eval_comp = np.mean(v, axis=-1) / (R * M)
    train_comp = np.maximum(across_var - eval_comp, 0.0)
    se_total = np.sqrt(train_comp + eval_comp)
    se_eval = np.sqrt(np.maximum(eval_comp, 0.0))
    se_train = np.sqrt(train_comp)
    return {
        "mean": cond_mean,
        "se_total": se_total,
        "se_eval": se_eval,
        "se_train": se_train,
        "ci95_unadjusted": np.stack([cond_mean - Z95 * se_total, cond_mean + Z95 * se_total], axis=-1),
        "ci95_multiplicity_adjusted": np.stack([cond_mean - z * se_total, cond_mean + z * se_total], axis=-1),
        "across_draw_var_over_R": across_var,
        "eval_var_component": eval_comp,
        "train_var_component_clipped": train_comp,
        "draws": int(R),
    }


def _scalar_aggregate_for_condition(mean_arr: np.ndarray, var_arr: np.ndarray) -> dict[str, Any]:
    m = np.asarray(mean_arr, dtype=np.float64)
    v = np.asarray(var_arr, dtype=np.float64)
    R = m.shape[-1]
    across = float(np.var(m, ddof=1) / R)
    ev = float(np.mean(v) / (R * c3.N_EVAL))
    tr = max(across - ev, 0.0)
    se = math.sqrt(tr + ev)
    mean = float(np.mean(m))
    return {
        "mean": mean,
        "se_total": se,
        "se_eval": math.sqrt(max(ev, 0.0)),
        "se_train": math.sqrt(tr),
        "ci95_unadjusted": [mean - Z95 * se, mean + Z95 * se],
        "mean_draw_eval_se": float(np.mean(np.sqrt(v / c3.N_EVAL))),
        "max_draw_eval_se": float(np.max(np.sqrt(v / c3.N_EVAL))),
        "eval_variance_component": ev,
        "train_variance_component_clipped": tr,
    }


def _eval_loss_stats(loss_A: np.ndarray, loss_B: np.ndarray) -> dict[str, float]:
    d = loss_A - loss_B
    return {
        "mean_A": float(np.mean(loss_A)), "mean_B": float(np.mean(loss_B)), "mean_diff": float(np.mean(d)),
        "var_A": float(np.var(loss_A, ddof=1)), "var_B": float(np.var(loss_B, ddof=1)), "var_diff": float(np.var(d, ddof=1)),
    }


def _qualifying_reversals(level_mean: dict[str, np.ndarray], level_ci: dict[str, np.ndarray], rev_mean: np.ndarray, rev_ci: np.ndarray, interaction_names: list[str], n_sizes: tuple[int, ...], dims: tuple[int, ...], require_magnitude: bool) -> dict[str, Any]:
    out = {}
    for dist in interaction_names:
        di = c3.DIST_NAMES.index(dist)
        pairs = []
        for ni, n in enumerate(n_sizes):
            for hi, dh in enumerate(dims[1:]):
                d_low = float(level_mean[dist][ni, 0])
                d_high = float(level_mean[dist][ni, hi + 1])
                ci_low = level_ci[dist][ni, 0]
                ci_high = level_ci[dist][ni, hi + 1]
                low_sig = (ci_low[0] > 0.0 and ci_low[1] > 0.0) or (ci_low[0] < 0.0 and ci_low[1] < 0.0)
                high_sig = (ci_high[0] > 0.0 and ci_high[1] > 0.0) or (ci_high[0] < 0.0 and ci_high[1] < 0.0)
                opposite = (d_low > 0.0 and d_high < 0.0) or (d_low < 0.0 and d_high > 0.0)
                rv = float(rev_mean[di, ni, hi])
                rci = rev_ci[di, ni, hi]
                rev_sig = (rci[0] > 0.0 and rci[1] > 0.0) or (rci[0] < 0.0 and rci[1] < 0.0)
                direction_ok = (rv > 0.0 and d_high > d_low) or (rv < 0.0 and d_high < d_low)
                mag_ok = (abs(d_low) >= 0.005 and abs(d_high) >= 0.005)
                qual = bool(opposite and low_sig and high_sig and rev_sig and direction_ok and (mag_ok if require_magnitude else True))
                if qual:
                    pairs.append({
                        "n": int(n), "d_low": int(dims[0]), "d_high": int(dh),
                        "advantage_low_nats": d_low, "ci95_adjusted_low": [float(ci_low[0]), float(ci_low[1])],
                        "advantage_high_nats": d_high, "ci95_adjusted_high": [float(ci_high[0]), float(ci_high[1])],
                        "reversal_contrast_nats": rv, "ci95_adjusted_reversal": [float(rci[0]), float(rci[1])],
                        "abs_advantages": [abs(d_low), abs(d_high)], "magnitude_ge_0_005": bool(mag_ok),
                        "requires_magnitude": bool(require_magnitude),
                    })
        out[dist] = {"qualifying_pairs_count": len(pairs), "qualifying_pairs": pairs}
    return out


def run(stage: Path, public_receipt: Path) -> dict[str, Any]:
    t_start = time.time()
    c3.require_scope(stage)
    historical = c3.verify_preserved()
    cfg_path = WORKTREE / "acmmm/paper_a/A2S3_FROZEN_EXPERIMENT_CONFIG.json"
    freeze_path = c3.PUBLIC_RECEIPT_DIR / "A2S3_PROTOCOL_FREEZE_RECEIPT.json"
    math_path = c3.PUBLIC_RECEIPT_DIR / "A2S3_MATH_VERIFICATION_RECEIPT.json"
    learner_path = c3.PUBLIC_RECEIPT_DIR / "A2S3_LEARNER_VERIFICATION_RECEIPT.json"
    pilot_path = c3.PUBLIC_RECEIPT_DIR / "A2S3_RUNTIME_PILOT_RECEIPT.json"
    for p in (cfg_path, freeze_path, math_path, learner_path, pilot_path):
        if not p.is_file():
            raise FileNotFoundError(f"Required frozen/verification artifact missing: {p.name}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    math_rcpt = json.loads(math_path.read_text(encoding="utf-8"))
    learner = json.loads(learner_path.read_text(encoding="utf-8"))
    pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
    if freeze.get("status") != "A2S3_TASK2_PROTOCOL_FROZEN_BEFORE_SUBSTANTIVE_SCORING" or not freeze.get("all_validation_checks_passed"):
        raise ValueError("Freeze receipt invalid")
    if freeze.get("public_config_sha256") != c3.sha256_file(cfg_path) or c3.canonical_sha(cfg) != freeze.get("config_canonical_sha256"):
        raise ValueError("Frozen config hash mismatch")
    if math_rcpt.get("status") != "A2S3_TASK1_MATH_VERIFIED" or not math_rcpt.get("all_checks_passed"):
        raise ValueError("Task1 math verification not passed")
    if cfg.get("task1_math_verification_receipt_sha256") != c3.sha256_file(math_path):
        raise ValueError("Task1 receipt hash mismatch with frozen config")
    if learner.get("status") != "A2S3_TASK2_LEARNERS_VERIFIED_BEFORE_SCORING" or not learner.get("all_checks_passed"):
        raise ValueError("Learner verification not passed")
    if learner.get("frozen_config_sha256") != c3.sha256_file(cfg_path):
        raise ValueError("Learner receipt config hash mismatch")
    if pilot.get("status") != "A2S3_TASK3_RUNTIME_PILOT_FEASIBLE" or not pilot.get("pilot_summary", {}).get("within_resource_caps"):
        raise ValueError("Runtime pilot not feasible")
    if pilot.get("frozen_config_sha256") != c3.sha256_file(cfg_path):
        raise ValueError("Runtime pilot config hash mismatch")
    t3cfg = cfg["task3_prospective_experiment"]
    if list(t3cfg["distributions"]) != list(c3.DIST_NAMES) or list(t3cfg["dimensions"]) != list(c3.DIMS) or list(t3cfg["n_sizes"]) != list(c3.N_SIZES):
        raise ValueError("Frozen design mismatch with implementation")
    if int(t3cfg["replicates_per_distribution_dimension_n"]) != c3.REPS or int(t3cfg["evaluation"]["n_eval_per_draw"]) != c3.N_EVAL:
        raise ValueError("Frozen reps/eval mismatch with implementation")
    if list(t3cfg["seeds"].values())[:6] != [c3.DATA_SEED_BASE, c3.EVAL_SEED_BASE, c3.FOLD_SEED_BASE, c3.ROTATION_SEED_BASE, c3.PILOT_SEED_BASE, c3.VERIFY_SEED_BASE]:
        raise ValueError("Frozen seed constants mismatch with implementation")
    z_multi = float(t3cfg["statistical_procedure"]["z_multiplicity_adjusted"])
    multiplicity_M = int(t3cfg["statistical_procedure"]["multiplicity_M"])
    bases = c3.build_base_distributions()
    bases_by_name = {b["name"]: b for b in bases}
    R = c3.REPS
    n_dist = len(c3.DIST_NAMES); n_n = len(c3.N_SIZES); n_d = len(c3.DIMS)
    shape_cond = (n_dist, n_n, n_d)

    # Frozen rotation subset map.
    rot_cells = t3cfg["primary_rotation_subset"]
    rot_map: dict[tuple[int, int, int], int] = {}
    for idx, cell in enumerate(rot_cells):
        rot_map[(c3.DIST_NAMES.index(cell["distribution"]), c3.N_SIZES.index(int(cell["n"])), c3.DIMS.index(int(cell["d"])))] = idx
    n_rot = len(rot_cells)

    # Result arrays.
    risk_A_fixed = np.zeros(shape_cond + (R,), dtype=np.float64)
    risk_B_fixed = np.zeros(shape_cond + (R,), dtype=np.float64)
    diff_fixed = np.zeros(shape_cond + (R,), dtype=np.float64)
    var_A_fixed = np.zeros(shape_cond + (R,), dtype=np.float64)
    var_B_fixed = np.zeros(shape_cond + (R,), dtype=np.float64)
    var_diff_fixed = np.zeros(shape_cond + (R,), dtype=np.float64)
    risk_A_tuned = np.zeros(shape_cond + (R,), dtype=np.float64)
    risk_B_tuned = np.zeros(shape_cond + (R,), dtype=np.float64)
    diff_tuned = np.zeros(shape_cond + (R,), dtype=np.float64)
    var_A_tuned = np.zeros(shape_cond + (R,), dtype=np.float64)
    var_B_tuned = np.zeros(shape_cond + (R,), dtype=np.float64)
    var_diff_tuned = np.zeros(shape_cond + (R,), dtype=np.float64)
    lambda_A_tuned = np.full(shape_cond + (R,), np.nan, dtype=np.float64)
    lambda_B_tuned = np.full(shape_cond + (R,), np.nan, dtype=np.float64)
    cv_nll_A = np.zeros(shape_cond + (R, len(c3.LAM_GRID)), dtype=np.float64)
    cv_nll_B = np.zeros(shape_cond + (R, len(c3.LAM_GRID)), dtype=np.float64)
    draw_hash_arr = np.full(shape_cond + (R,), "", dtype=object)
    eval_hash_arr = np.full(shape_cond + (R,), "", dtype=object)
    # Reversal paired arrays for all distributions, n, high d (4).
    rev_mean_fixed = np.zeros((n_dist, n_n, n_d - 1, R), dtype=np.float64)
    rev_var_fixed = np.zeros((n_dist, n_n, n_d - 1, R), dtype=np.float64)
    rev_mean_tuned = np.zeros((n_dist, n_n, n_d - 1, R), dtype=np.float64)
    rev_var_tuned = np.zeros((n_dist, n_n, n_d - 1, R), dtype=np.float64)

    # Diagnostics arrays / records.
    stats_fixed_arr = np.empty(shape_cond, dtype=object); stats_fixed_arr.fill(None)
    stats_tuned_cv_arr = np.empty(shape_cond, dtype=object); stats_tuned_cv_arr.fill(None)
    stats_tuned_refit_arr = np.empty(shape_cond, dtype=object); stats_tuned_refit_arr.fill(None)
    stage_fallbacks = {k: 0 for k in ("fixed_full_A", "fixed_full_B", "tuned_cv_fold_A", "tuned_cv_fold_B", "tuned_refit_A", "tuned_refit_B")}
    # Timing arrays per condition (seconds).
    phase_names = ("build_design", "fixed_fit", "tuned_cv", "tuned_refit", "evaluation")
    timing_cpu = {p: np.zeros(shape_cond, dtype=np.float64) for p in phase_names}
    timing_wall = {p: np.zeros(shape_cond, dtype=np.float64) for p in phase_names}
    shared_data_gen_cpu_s = 0.0
    shared_data_gen_wall_s = 0.0
    rot_timing_cpu_s = 0.0
    rot_timing_wall_s = 0.0
    rot_records: list[dict[str, Any]] = []
    rot_fit_count = 0
    rot_fallback_count = 0
    solver_fallback_records: list[dict[str, Any]] = []
    rot_order_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for d in c3.DIMS:
        Q1 = c3.orthogonal_matrix(d, int(c3.ROTATION_SEED_BASE) + 100 * d)
        Q2 = c3.orthogonal_matrix(d, int(c3.ROTATION_SEED_BASE) + 100 * d + 1)
        orth_err = max(float(np.max(np.abs(Q1.T @ Q1 - np.eye(d)))), float(np.max(np.abs(Q2.T @ Q2 - np.eye(d)))))
        if orth_err > 1e-12:
            raise RuntimeError("Frozen rotation matrix failed orthogonality check")
        rot_order_cache[d] = (Q1, Q2)

    # Main nested loop: base cell (dist,n,rep), then paired d.
    for di, binfo in enumerate(bases):
        dist_name = str(binfo["name"])
        P = np.asarray(binfo["P"], dtype=np.float64)
        for ni, n in enumerate(c3.N_SIZES):
            n = int(n)
            for rep in range(R):
                offset = c3.base_cell_seed_offset(di, ni, rep)
                # Shared data generation for this paired base draw (training + eval).
                tc0 = time.process_time_ns(); tw0 = time.perf_counter_ns()
                rng_data = np.random.default_rng(int(c3.DATA_SEED_BASE) + offset)
                x1, x2, y, eps1, eps2 = c3.generate_base_rows(P, n, rng_data)
                rng_eval = np.random.default_rng(int(c3.EVAL_SEED_BASE) + offset)
                xe1, xe2, ye, eeps1, eeps2 = c3.generate_base_rows(P, c3.N_EVAL, rng_eval)
                rng_fold = np.random.default_rng(int(c3.FOLD_SEED_BASE) + offset)
                fold = c3.stratified_fold_ids(y, rng_fold, 3)
                tc1 = time.process_time_ns(); tw1 = time.perf_counter_ns()
                shared_data_gen_cpu_s += (tc1 - tc0) / 1e9
                shared_data_gen_wall_s += (tw1 - tw0) / 1e9
                diff_obs_fixed_by_d: dict[int, np.ndarray] = {}
                diff_obs_tuned_by_d: dict[int, np.ndarray] = {}
                for d_idx, d in enumerate(c3.DIMS):
                    d = int(d)
                    tc0 = time.process_time_ns(); tw0 = time.perf_counter_ns()
                    z1, z2 = c3.build_modalities(x1, x2, eps1, eps2, d)
                    ze1, ze2 = c3.build_modalities(xe1, xe2, eeps1, eeps2, d)
                    XA, XB = _build_designs(z1, z2, d)
                    EA, EB = _build_designs(ze1, ze2, d)
                    draw_hash_arr[di, ni, d_idx, rep] = c3.base_draw_hash(x1, x2, y, eps1, eps2, d)
                    eval_hash_arr[di, ni, d_idx, rep] = c3.base_draw_hash(xe1, xe2, ye, eeps1, eeps2, d)
                    tc1 = time.process_time_ns(); tw1 = time.perf_counter_ns()
                    timing_cpu["build_design"][di, ni, d_idx] += (tc1 - tc0) / 1e9
                    timing_wall["build_design"][di, ni, d_idx] += (tw1 - tw0) / 1e9

                    # Fixed lambda=1 fits A and B.
                    tc0 = tc1; tw0 = tw1
                    st_fixed = _new_stats()
                    base_ctx = {"distribution": dist_name, "n": n, "d": d, "rep": rep}
                    ctxA = dict(base_ctx); ctxA.update({"stage": "fixed", "family": "A"})
                    ctxB = dict(base_ctx); ctxB.update({"stage": "fixed", "family": "B"})
                    fit_A_fixed = _fit_stable(XA, y, c3.PRIMARY_LAMBDA, st_fixed, solver_fallback_records, ctxA)
                    fit_B_fixed = _fit_stable(XB, y, c3.PRIMARY_LAMBDA, st_fixed, solver_fallback_records, ctxB)
                    if st_fixed["single_class_fallbacks"]:
                        # count by family separately impossible from aggregate; identify via fit flags
                        stage_fallbacks["fixed_full_A"] += int(bool(fit_A_fixed["fallback_single_class"]))
                        stage_fallbacks["fixed_full_B"] += int(bool(fit_B_fixed["fallback_single_class"]))
                    tc1 = time.process_time_ns(); tw1 = time.perf_counter_ns()
                    timing_cpu["fixed_fit"][di, ni, d_idx] += (tc1 - tc0) / 1e9
                    timing_wall["fixed_fit"][di, ni, d_idx] += (tw1 - tw0) / 1e9

                    # Tuned 3-fold CV lambda selection and full refit, independently per family.
                    tc0 = tc1; tw0 = tw1
                    st_tune_A = _new_stats(); st_tune_B = _new_stats()
                    ctxTA = dict(base_ctx); ctxTA.update({"stage": "tuned_cv", "family": "A"})
                    ctxTB = dict(base_ctx); ctxTB.update({"stage": "tuned_cv", "family": "B"})
                    selA = _select_lambda_cv_stable(XA, y, fold, c3.LAM_GRID, st_tune_A, solver_fallback_records, ctxTA)
                    selB = _select_lambda_cv_stable(XB, y, fold, c3.LAM_GRID, st_tune_B, solver_fallback_records, ctxTB)
                    st_tune_cv = _new_stats(); _merge_stats(st_tune_cv, st_tune_A); _merge_stats(st_tune_cv, st_tune_B)
                    tc1 = time.process_time_ns(); tw1 = time.perf_counter_ns()
                    timing_cpu["tuned_cv"][di, ni, d_idx] += (tc1 - tc0) / 1e9
                    timing_wall["tuned_cv"][di, ni, d_idx] += (tw1 - tw0) / 1e9
                    tc0 = tc1; tw0 = tw1
                    st_refit = _new_stats()
                    ctxRA = dict(base_ctx); ctxRA.update({"stage": "tuned_refit", "family": "A", "lambda_selected": float(selA["selected_lambda"])})
                    ctxRB = dict(base_ctx); ctxRB.update({"stage": "tuned_refit", "family": "B", "lambda_selected": float(selB["selected_lambda"])})
                    fit_A_tuned = _fit_stable(XA, y, selA["selected_lambda"], st_refit, solver_fallback_records, ctxRA)
                    fit_B_tuned = _fit_stable(XB, y, selB["selected_lambda"], st_refit, solver_fallback_records, ctxRB)
                    if st_refit["single_class_fallbacks"]:
                        stage_fallbacks["tuned_refit_A"] += int(bool(fit_A_tuned["fallback_single_class"]))
                        stage_fallbacks["tuned_refit_B"] += int(bool(fit_B_tuned["fallback_single_class"]))
                    tc1 = time.process_time_ns(); tw1 = time.perf_counter_ns()
                    timing_cpu["tuned_refit"][di, ni, d_idx] += (tc1 - tc0) / 1e9
                    timing_wall["tuned_refit"][di, ni, d_idx] += (tw1 - tw0) / 1e9
                    stage_fallbacks["tuned_cv_fold_A"] += int(st_tune_A.get("single_class_fallbacks", 0))
                    stage_fallbacks["tuned_cv_fold_B"] += int(st_tune_B.get("single_class_fallbacks", 0))

                    # Merge diagnostics for this condition.
                    for arr, st in ((stats_fixed_arr, st_fixed), (stats_tuned_cv_arr, st_tune_cv), (stats_tuned_refit_arr, st_refit)):
                        cur = arr[di, ni, d_idx]
                        if cur is None:
                            cur = _new_stats(); arr[di, ni, d_idx] = cur
                        _merge_stats(cur, st)
                    lambdas_A_tmp = selA["selected_lambda"]; lambdas_B_tmp = selB["selected_lambda"]
                    if lambdas_A_tmp not in c3.LAM_GRID or lambdas_B_tmp not in c3.LAM_GRID:
                        raise RuntimeError("Selected lambda outside frozen grid")
                    lambda_A_tuned[di, ni, d_idx, rep] = lambdas_A_tmp
                    lambda_B_tuned[di, ni, d_idx, rep] = lambdas_B_tmp
                    cv_nll_A[di, ni, d_idx, rep] = np.asarray(selA["cv_nll_by_lambda_sorted"], dtype=np.float64)
                    cv_nll_B[di, ni, d_idx, rep] = np.asarray(selB["cv_nll_by_lambda_sorted"], dtype=np.float64)

                    # Evaluation on common independent MC sample, paired across models/regimes/dimensions.
                    tc0 = tc1; tw0 = tw1
                    loss_A_f, eta_A_f = _fit_loss_arrays(EA, ye, fit_A_fixed)
                    loss_B_f, eta_B_f = _fit_loss_arrays(EB, ye, fit_B_fixed)
                    loss_A_t, eta_A_t = _fit_loss_arrays(EA, ye, fit_A_tuned)
                    loss_B_t, eta_B_t = _fit_loss_arrays(EB, ye, fit_B_tuned)
                    sf = _eval_loss_stats(loss_A_f, loss_B_f)
                    st = _eval_loss_stats(loss_A_t, loss_B_t)
                    risk_A_fixed[di, ni, d_idx, rep] = sf["mean_A"]
                    risk_B_fixed[di, ni, d_idx, rep] = sf["mean_B"]
                    diff_fixed[di, ni, d_idx, rep] = sf["mean_diff"]
                    var_A_fixed[di, ni, d_idx, rep] = sf["var_A"]
                    var_B_fixed[di, ni, d_idx, rep] = sf["var_B"]
                    var_diff_fixed[di, ni, d_idx, rep] = sf["var_diff"]
                    risk_A_tuned[di, ni, d_idx, rep] = st["mean_A"]
                    risk_B_tuned[di, ni, d_idx, rep] = st["mean_B"]
                    diff_tuned[di, ni, d_idx, rep] = st["mean_diff"]
                    var_A_tuned[di, ni, d_idx, rep] = st["var_A"]
                    var_B_tuned[di, ni, d_idx, rep] = st["var_B"]
                    var_diff_tuned[di, ni, d_idx, rep] = st["var_diff"]
                    diff_obs_fixed_by_d[d_idx] = loss_A_f - loss_B_f
                    diff_obs_tuned_by_d[d_idx] = loss_A_t - loss_B_t
                    tc1 = time.process_time_ns(); tw1 = time.perf_counter_ns()
                    timing_cpu["evaluation"][di, ni, d_idx] += (tc1 - tc0) / 1e9
                    timing_wall["evaluation"][di, ni, d_idx] += (tw1 - tw0) / 1e9

                    # Frozen rotation subset check.
                    if (di, ni, d_idx) in rot_map:
                        rot_idx = rot_map[(di, ni, d_idx)]
                        rc0 = time.process_time_ns(); rw0 = time.perf_counter_ns()
                        Q1, Q2 = rot_order_cache[d]
                        z1r, z2r = c3.build_rotated_modalities(z1, z2, Q1, Q2)
                        ze1r, ze2r = c3.build_rotated_modalities(ze1, ze2, Q1, Q2)
                        XAr, XBr = _build_designs(z1r, z2r, d)
                        EAr, EBr = _build_designs(ze1r, ze2r, d)
                        rctx = {"distribution": dist_name, "n": n, "d": d, "rep": rep, "rotation_subset_cell": rot_idx}
                        cA = dict(rctx); cA.update({"stage": "rotation_fixed", "family": "A"})
                        cB = dict(rctx); cB.update({"stage": "rotation_fixed", "family": "B"})
                        fr_A = _fit_stable(XAr, y, c3.PRIMARY_LAMBDA, _new_stats(), solver_fallback_records, cA)
                        fr_B = _fit_stable(XBr, y, c3.PRIMARY_LAMBDA, _new_stats(), solver_fallback_records, cB)
                        cTA = dict(rctx); cTA.update({"stage": "rotation_tuned_cv", "family": "A"})
                        cTB = dict(rctx); cTB.update({"stage": "rotation_tuned_cv", "family": "B"})
                        selAr = _select_lambda_cv_stable(XAr, y, fold, c3.LAM_GRID, _new_stats(), solver_fallback_records, cTA)
                        selBr = _select_lambda_cv_stable(XBr, y, fold, c3.LAM_GRID, _new_stats(), solver_fallback_records, cTB)
                        cRA = dict(rctx); cRA.update({"stage": "rotation_tuned_refit", "family": "A"})
                        cRB = dict(rctx); cRB.update({"stage": "rotation_tuned_refit", "family": "B"})
                        ftr_A = _fit_stable(XAr, y, selAr["selected_lambda"], _new_stats(), solver_fallback_records, cRA)
                        ftr_B = _fit_stable(XBr, y, selBr["selected_lambda"], _new_stats(), solver_fallback_records, cRB)
                        rot_fit_count += 28
                        rot_fallback_count += sum(int(bool(x.get("fallback_single_class", False))) for x in (fr_A, fr_B, ftr_A, ftr_B))
                        loss_Ar_f, eta_Ar_f = _fit_loss_arrays(EAr, ye, fr_A)
                        loss_Br_f, eta_Br_f = _fit_loss_arrays(EBr, ye, fr_B)
                        loss_Ar_t, eta_Ar_t = _fit_loss_arrays(EAr, ye, ftr_A)
                        loss_Br_t, eta_Br_t = _fit_loss_arrays(EBr, ye, ftr_B)
                        def _rot_metrics(eta_orig: np.ndarray, eta_rot: np.ndarray, lam_orig: float | None, lam_rot: float | None, norm_orig: float, norm_rot: float, loss_orig: float, loss_rot: float) -> dict[str, Any]:
                            return {
                                "eta_max_abs_diff": float(np.max(np.abs(eta_orig - eta_rot))),
                                "coef_norm_abs_diff": float(abs(norm_orig - norm_rot)),
                                "risk_abs_diff": float(abs(loss_orig - loss_rot)),
                                "lambda_orig": float(lam_orig) if lam_orig is not None else None,
                                "lambda_rot": float(lam_rot) if lam_rot is not None else None,
                                "lambda_match": bool(lam_orig == lam_rot) if lam_orig is not None else True,
                            }
                        rm = {
                            "cell_index": rot_idx, "distribution": dist_name, "n": n, "d": d, "rep": rep,
                            "fixed_A": _rot_metrics(eta_A_f, eta_Ar_f, None, None, float(np.linalg.norm(fit_A_fixed["coef"])), float(np.linalg.norm(fr_A["coef"])), float(np.mean(loss_A_f)), float(np.mean(loss_Ar_f))),
                            "fixed_B": _rot_metrics(eta_B_f, eta_Br_f, None, None, float(np.linalg.norm(fit_B_fixed["coef"])), float(np.linalg.norm(fr_B["coef"])), float(np.mean(loss_B_f)), float(np.mean(loss_Br_f))),
                            "tuned_A": _rot_metrics(eta_A_t, eta_Ar_t, float(lambdas_A_tmp), float(selAr["selected_lambda"]), float(np.linalg.norm(fit_A_tuned["coef"])), float(np.linalg.norm(ftr_A["coef"])), float(np.mean(loss_A_t)), float(np.mean(loss_Ar_t))),
                            "tuned_B": _rot_metrics(eta_B_t, eta_Br_t, float(lambdas_B_tmp), float(selBr["selected_lambda"]), float(np.linalg.norm(fit_B_tuned["coef"])), float(np.linalg.norm(ftr_B["coef"])), float(np.mean(loss_B_t)), float(np.mean(loss_Br_t))),
                        }
                        rot_records.append(rm)
                        rc1 = time.process_time_ns(); rw1 = time.perf_counter_ns()
                        rot_timing_cpu_s += (rc1 - rc0) / 1e9
                        rot_timing_wall_s += (rw1 - rw0) / 1e9
                # End d loop for this mayer? Compute reversal per-observation contrasts across paired dimensions within this draw.
                for ni_rev_d in range(1, n_d):
                    delta_f = diff_obs_fixed_by_d[ni_rev_d] - diff_obs_fixed_by_d[0]
                    delta_t = diff_obs_tuned_by_d[ni_rev_d] - diff_obs_tuned_by_d[0]
                    rev_mean_fixed[di, ni, ni_rev_d - 1, rep] = float(np.mean(delta_f))
                    rev_var_fixed[di, ni, ni_rev_d - 1, rep] = float(np.var(delta_f, ddof=1))
                    rev_mean_tuned[di, ni, ni_rev_d - 1, rep] = float(np.mean(delta_t))
                    rev_var_tuned[di, ni, ni_rev_d - 1, rep] = float(np.var(delta_t, ddof=1))

    # End main loop. Validate coverage and diagnostics.
    expected_fits_per_condition = R * 28
    diagnostics = {}
    for di in range(n_dist):
        for ni in range(n_n):
            for d_idx in range(n_d):
                sf = stats_fixed_arr[di, ni, d_idx]; scv = stats_tuned_cv_arr[di, ni, d_idx]; srf = stats_tuned_refit_arr[di, ni, d_idx]
                empty = _new_stats()
                sf = empty if sf is None else sf; scv = empty if scv is None else scv; srf = empty if srf is None else srf
                total = _new_stats()
                for st in (sf, scv, srf):
                    _merge_stats(total, st)
                if int(total["n_fits"]) != expected_fits_per_condition:
                    raise RuntimeError(f"Unexpected fit count at condition {di},{ni},{d_idx}: {total['n_fits']} != {expected_fits_per_condition}")
                if float(total["max_grad_inf"]) > c3.GRAD_VALID_TOL:
                    raise RuntimeError(f"Gradient tolerance failure at condition {di},{ni},{d_idx}: {total['max_grad_inf']}")
                if not np.all(np.isfinite([risk_A_fixed[di, ni, d_idx], risk_B_fixed[di, ni, d_idx], risk_A_tuned[di, ni, d_idx], risk_B_tuned[di, ni, d_idx]])):
                    raise RuntimeError("Nonfinite risk encountered")
    total_fallback_count = sum(int(v) for v in stage_fallbacks.values())
    diagnostics = {
        "n_fits_expected_per_condition": expected_fits_per_condition,
        "n_fits_total": int(expected_fits_per_condition * n_dist * n_n * n_d),
        "total_fits_per_draw": 28,
        "stage_fallbacks": stage_fallbacks,
        "total_single_class_fallback_count": total_fallback_count,
        "max_grad_inf_all_conditions": float(max(float(stats_fixed_arr[di, ni, d_idx]["max_grad_inf"]) for di in range(n_dist) for ni in range(n_n) for d_idx in range(n_d))),
        "max_grad_inf_tuned_cv_all_conditions": float(max(float(stats_tuned_cv_arr[di, ni, d_idx]["max_grad_inf"]) for di in range(n_dist) for ni in range(n_n) for d_idx in range(n_d))),
        "expected_total_fits": int(expected_fits_per_condition * n_dist * n_n * n_d),
        "rotation_subset_fits_total": int(rot_fit_count),
        "rotation_subset_single_class_fallback_count": int(rot_fallback_count),
        "solver_fallback_count_total": int(len(solver_fallback_records)),
        "solver_fallback_summary": {
            "total": int(len(solver_fallback_records)),
            "by_stage": dict(collections.Counter(str(r["context"].get("stage")) for r in solver_fallback_records)),
            "by_stage_family": dict(collections.Counter(f"{r['context'].get('stage')}:{r['context'].get('family')}" for r in solver_fallback_records)),
            "max_scipy_grad_inf": float(max([float(r["scipy_grad_inf"]) for r in solver_fallback_records], default=0.0)),
            "max_scipy_nit": int(max([int(r["scipy_nit"]) for r in solver_fallback_records], default=0)),
            "records": solver_fallback_records,
        },
    }
    if diagnostics["n_fits_total"] != diagnostics["expected_total_fits"] or diagnostics["total_single_class_fallback_count"] != 0:
        # Fallbacks are allowed by protocol if counted, but record; only fit-count mismatch fatal.
        if diagnostics["n_fits_total"] != diagnostics["expected_total_fits"]:
            raise RuntimeError("Total fit count mismatch")

    # Aggregate fixed/tuned by condition.
    agg_fixed = {
        "R_A": _aggregate_contrast(risk_A_fixed, var_A_fixed, z_multi),
        "R_B": _aggregate_contrast(risk_B_fixed, var_B_fixed, z_multi),
        "D_A_minus_B": _aggregate_contrast(diff_fixed, var_diff_fixed, z_multi),
    }
    agg_tuned = {
        "R_A": _aggregate_contrast(risk_A_tuned, var_A_tuned, z_multi),
        "R_B": _aggregate_contrast(risk_B_tuned, var_B_tuned, z_multi),
        "D_A_minus_B": _aggregate_contrast(diff_tuned, var_diff_tuned, z_multi),
    }
    # Reversal aggregates per distribution,n,high_d.
    rev_agg_fixed = {
        "mean": np.mean(rev_mean_fixed, axis=-1),
        "se_total": np.sqrt(np.maximum(np.var(rev_mean_fixed, axis=-1, ddof=1) / R - np.mean(rev_var_fixed, axis=-1) / (R * c3.N_EVAL), 0.0) + np.mean(rev_var_fixed, axis=-1) / (R * c3.N_EVAL)),
    }
    rev_agg_fixed["se_eval"] = np.sqrt(np.mean(rev_var_fixed, axis=-1) / (R * c3.N_EVAL))
    rev_agg_fixed["se_train"] = np.sqrt(np.maximum(np.var(rev_mean_fixed, axis=-1, ddof=1) / R - np.mean(rev_var_fixed, axis=-1) / (R * c3.N_EVAL), 0.0))
    rev_agg_fixed["ci95_unadjusted"] = np.stack([rev_agg_fixed["mean"] - Z95 * rev_agg_fixed["se_total"], rev_agg_fixed["mean"] + Z95 * rev_agg_fixed["se_total"]], axis=-1)
    rev_agg_fixed["ci95_multiplicity_adjusted"] = np.stack([rev_agg_fixed["mean"] - z_multi * rev_agg_fixed["se_total"], rev_agg_fixed["mean"] + z_multi * rev_agg_fixed["se_total"]], axis=-1)
    rev_agg_tuned = {
        "mean": np.mean(rev_mean_tuned, axis=-1),
        "se_total": np.sqrt(np.maximum(np.var(rev_mean_tuned, axis=-1, ddof=1) / R - np.mean(rev_var_tuned, axis=-1) / (R * c3.N_EVAL), 0.0) + np.mean(rev_var_tuned, axis=-1) / (R * c3.N_EVAL)),
    }
    rev_agg_tuned["se_eval"] = np.sqrt(np.mean(rev_var_tuned, axis=-1) / (R * c3.N_EVAL))
    rev_agg_tuned["se_train"] = np.sqrt(np.maximum(np.var(rev_mean_tuned, axis=-1, ddof=1) / R - np.mean(rev_var_tuned, axis=-1) / (R * c3.N_EVAL), 0.0))
    rev_agg_tuned["ci95_unadjusted"] = np.stack([rev_agg_tuned["mean"] - Z95 * rev_agg_tuned["se_total"], rev_agg_tuned["mean"] + Z95 * rev_agg_tuned["se_total"]], axis=-1)
    rev_agg_tuned["ci95_multiplicity_adjusted"] = np.stack([rev_agg_tuned["mean"] - z_multi * rev_agg_tuned["se_total"], rev_agg_tuned["mean"] + z_multi * rev_agg_tuned["se_total"]], axis=-1)

    # Build condition table entries.
    def _build_condition_table(agg: dict[str, dict[str, np.ndarray]], risk_A_arr: np.ndarray) -> list[dict[str, Any]]:
        rows = []
        for di, dist_name in enumerate(c3.DIST_NAMES):
            for ni, n in enumerate(c3.N_SIZES):
                for d_idx, d in enumerate(c3.DIMS):
                    pc = c3.parameter_counts(int(d))
                    dmean = agg["D_A_minus_B"]
                    rows.append({
                        "distribution": dist_name, "n": int(n), "d": int(d), "d2_over_n": float(d * d / n),
                        "A_parameters_total": int(pc["A_total_including_intercept"]),
                        "B_parameters_total": int(pc["B_total_including_intercept"]),
                        "A_slopes": int(pc["A_slopes"]), "B_slopes": int(pc["B_slopes"]),
                        "R_A_mean_nats": float(agg["R_A"]["mean"][di, ni, d_idx]),
                        "R_B_mean_nats": float(agg["R_B"]["mean"][di, ni, d_idx]),
                        "D_A_minus_B_mean_nats": float(dmean["mean"][di, ni, d_idx]),
                        "D_se_total": float(dmean["se_total"][di, ni, d_idx]),
                        "D_se_eval": float(dmean["se_eval"][di, ni, d_idx]),
                        "D_se_train": float(dmean["se_train"][di, ni, d_idx]),
                        "D_ci95_unadjusted": [float(x) for x in dmean["ci95_unadjusted"][di, ni, d_idx]],
                        "D_ci95_multiplicity_adjusted": [float(x) for x in dmean["ci95_multiplicity_adjusted"][di, ni, d_idx]],
                        "R_A_ci95_multiplicity_adjusted": [float(x) for x in agg["R_A"]["ci95_multiplicity_adjusted"][di, ni, d_idx]],
                        "R_B_ci95_multiplicity_adjusted": [float(x) for x in agg["R_B"]["ci95_multiplicity_adjusted"][di, ni, d_idx]],
                        "evaluation_precision_mean_draw_eval_se_D": float(dmean["se_eval"][di, ni, d_idx]),
                    })
        return rows

    conditions_primary_fixed = _build_condition_table(agg_fixed, risk_A_fixed)
    conditions_sensitivity_tuned = _build_condition_table(agg_tuned, risk_A_tuned)

    # Tuning sensitivity selection counts.
    def _lambda_counts(lams: np.ndarray) -> dict[str, Any]:
        flat = lams.reshape(-1)
        counts = {str(l): int(np.sum(flat == l)) for l in c3.LAM_GRID}
        return {"counts": counts, "fractions": {str(l): float(np.mean(flat == l)) for l in c3.LAM_GRID},
                "lower_boundary_count_lambda_0.1": int(counts[str(0.1)]), "upper_boundary_count_lambda_100": int(counts[str(100.0)]),
                "lower_boundary_fraction_lambda_0.1": float(np.mean(flat == 0.1)), "upper_boundary_fraction_lambda_100": float(np.mean(flat == 100.0))}
    lambda_selection_summary = {
        "overall_A_tuned": _lambda_counts(lambda_A_tuned), "overall_B_tuned": _lambda_counts(lambda_B_tuned),
        "by_distribution_A": {dn: _lambda_counts(lambda_A_tuned[c3.DIST_NAMES.index(dn)]) for dn in c3.DIST_NAMES},
        "by_distribution_B": {dn: _lambda_counts(lambda_B_tuned[c3.DIST_NAMES.index(dn)]) for dn in c3.DIST_NAMES},
        "by_dimension_A": {str(d): _lambda_counts(lambda_A_tuned[:, :, d_idx, :]) for d_idx, d in enumerate(c3.DIMS)},
        "by_dimension_B": {str(d): _lambda_counts(lambda_B_tuned[:, :, d_idx, :]) for d_idx, d in enumerate(c3.DIMS)},
        "by_n_A": {str(n): _lambda_counts(lambda_A_tuned[:, n_idx, :, :]) for n_idx, n in enumerate(c3.N_SIZES)},
        "by_n_B": {str(n): _lambda_counts(lambda_B_tuned[:, n_idx, :, :]) for n_idx, n in enumerate(c3.N_SIZES)},
    }

    # Reversal matrix all distributions/n/high d fixed+tuned.
    reversal_matrix = []
    interaction_names = list(c3.INTERACTION_GENERATING)
    for dist_name in c3.DIST_NAMES:
        di = c3.DIST_NAMES.index(dist_name)
        for ni, n in enumerate(c3.N_SIZES):
            for hi, dh in enumerate(c3.DIMS[1:]):
                item = {
                    "distribution": dist_name, "n": int(n), "d_low": int(c3.DIMS[0]), "d_high": int(dh),
                    "fixed": {
                        "advantage_low_D_A_minus_B_nats": float(agg_fixed["D_A_minus_B"]["mean"][di, ni, 0]),
                        "ci95_adjusted_low": [float(x) for x in agg_fixed["D_A_minus_B"]["ci95_multiplicity_adjusted"][di, ni, 0]],
                        "advantage_high_D_A_minus_B_nats": float(agg_fixed["D_A_minus_B"]["mean"][di, ni, hi + 1]),
                        "ci95_adjusted_high": [float(x) for x in agg_fixed["D_A_minus_B"]["ci95_multiplicity_adjusted"][di, ni, hi + 1]],
                        "reversal_contrast_nats": float(rev_agg_fixed["mean"][di, ni, hi]),
                        "reversal_se_total": float(rev_agg_fixed["se_total"][di, ni, hi]),
                        "reversal_ci95_adjusted": [float(x) for x in rev_agg_fixed["ci95_multiplicity_adjusted"][di, ni, hi]],
                    },
                    "tuned": {
                        "advantage_low_D_A_minus_B_nats": float(agg_tuned["D_A_minus_B"]["mean"][di, ni, 0]),
                        "ci95_adjusted_low": [float(x) for x in agg_tuned["D_A_minus_B"]["ci95_multiplicity_adjusted"][di, ni, 0]],
                        "advantage_high_D_A_minus_B_nats": float(agg_tuned["D_A_minus_B"]["mean"][di, ni, hi + 1]),
                        "ci95_adjusted_high": [float(x) for x in agg_tuned["D_A_minus_B"]["ci95_multiplicity_adjusted"][di, ni, hi + 1]],
                        "reversal_contrast_nats": float(rev_agg_tuned["mean"][di, ni, hi]),
                        "reversal_se_total": float(rev_agg_tuned["se_total"][di, ni, hi]),
                        "reversal_ci95_adjusted": [float(x) for x in rev_agg_tuned["ci95_multiplicity_adjusted"][di, ni, hi]],
                    },
                }
                reversal_matrix.append(item)

    level_fixed_mean = {dn: agg_fixed["D_A_minus_B"]["mean"][c3.DIST_NAMES.index(dn)] for dn in c3.DIST_NAMES}
    level_fixed_ci = {dn: agg_fixed["D_A_minus_B"]["ci95_multiplicity_adjusted"][c3.DIST_NAMES.index(dn)] for dn in c3.DIST_NAMES}
    level_tuned_mean = {dn: agg_tuned["D_A_minus_B"]["mean"][c3.DIST_NAMES.index(dn)] for dn in c3.DIST_NAMES}
    level_tuned_ci = {dn: agg_tuned["D_A_minus_B"]["ci95_multiplicity_adjusted"][c3.DIST_NAMES.index(dn)] for dn in c3.DIST_NAMES}
    qual_fixed = _qualifying_reversals(level_fixed_mean, level_fixed_ci, rev_agg_fixed["mean"], rev_agg_fixed["ci95_multiplicity_adjusted"], interaction_names, c3.N_SIZES, c3.DIMS, False)
    qual_fixed_mag = _qualifying_reversals(level_fixed_mean, level_fixed_ci, rev_agg_fixed["mean"], rev_agg_fixed["ci95_multiplicity_adjusted"], interaction_names, c3.N_SIZES, c3.DIMS, True)
    qual_tuned = _qualifying_reversals(level_tuned_mean, level_tuned_ci, rev_agg_tuned["mean"], rev_agg_tuned["ci95_multiplicity_adjusted"], interaction_names, c3.N_SIZES, c3.DIMS, True)
    # Tuned significant opposite (without magnitude) for transparency.
    qual_tuned_nomag = _qualifying_reversals(level_tuned_mean, level_tuned_ci, rev_agg_tuned["mean"], rev_agg_tuned["ci95_multiplicity_adjusted"], interaction_names, c3.N_SIZES, c3.DIMS, False)
    dists_fixed_sig = [dn for dn in interaction_names if qual_fixed[dn]["qualifying_pairs_count"] > 0]
    dists_fixed_mag = [dn for dn in interaction_names if qual_fixed_mag[dn]["qualifying_pairs_count"] > 0]
    dists_tuned = [dn for dn in interaction_names if qual_tuned[dn]["qualifying_pairs_count"] > 0]
    crit2 = len(dists_fixed_sig) >= 2
    crit3 = len(dists_fixed_mag) >= 2
    crit4 = len(dists_tuned) >= 2

    # Rotation subset summary.
    rot_summary_by_cell = []
    rotation_all_pass = True
    max_rot_eta = 0.0; max_rot_risk = 0.0; max_rot_norm = 0.0; rot_lambda_mismatch = 0
    for ci, cell in enumerate(rot_cells):
        recs = [r for r in rot_records if r["cell_index"] == ci]
        if len(recs) != R:
            raise RuntimeError(f"Rotation subset coverage mismatch cell {ci}: {len(recs)}")
        cell_metrics = {}
        for regime in ("fixed_A", "fixed_B", "tuned_A", "tuned_B"):
            sub = [r[regime] for r in recs]
            eta_max = max(x["eta_max_abs_diff"] for x in sub); risk_max = max(x["risk_abs_diff"] for x in sub); norm_max = max(x["coef_norm_abs_diff"] for x in sub)
            lam_mis = sum(1 for x in sub if not x["lambda_match"])
            cell_metrics[regime] = {"eta_max_abs_diff": eta_max, "risk_max_abs_diff": risk_max, "coef_norm_max_abs_diff": norm_max, "lambda_mismatch_count": int(lam_mis)}
            max_rot_eta = max(max_rot_eta, eta_max); max_rot_risk = max(max_rot_risk, risk_max); max_rot_norm = max(max_rot_norm, norm_max); rot_lambda_mismatch += int(lam_mis)
            if not (eta_max <= 1e-4 and risk_max <= 1e-6 and norm_max <= 1e-4 and lam_mis == 0):
                rotation_all_pass = False
        rot_summary_by_cell.append({"cell": cell, "draws": R, "metrics": cell_metrics})
    rotation_summary = {
        "subset_cells": rot_cells, "tolerances": {"eta_max_abs_diff": 1e-4, "risk_max_abs_diff": 1e-6, "coef_norm_max_abs_diff": 1e-4, "lambda_mismatch_count": 0},
        "max_eta_abs_diff": max_rot_eta, "max_risk_abs_diff": max_rot_risk, "max_coef_norm_abs_diff": max_rot_norm,
        "lambda_mismatch_count_total": int(rot_lambda_mismatch), "all_checks_passed": bool(rotation_all_pass), "by_cell": rot_summary_by_cell,
    }

    # Timing summary.
    timing_summary = {
        "shared_data_generation_cpu_s": float(shared_data_gen_cpu_s),
        "shared_data_generation_wall_s": float(shared_data_gen_wall_s),
        "main_grid_phases_cpu_s": {p: float(np.sum(timing_cpu[p])) for p in phase_names},
        "main_grid_phases_wall_s": {p: float(np.sum(timing_wall[p])) for p in phase_names},
        "main_grid_total_cpu_s": float(sum(np.sum(v) for v in timing_cpu.values())),
        "main_grid_total_wall_s": float(sum(np.sum(v) for v in timing_wall.values())),
        "rotation_subset_cpu_s": float(rot_timing_cpu_s),
        "rotation_subset_wall_s": float(rot_timing_wall_s),
        "by_dimension_cpu_s": {str(d): float(sum(np.sum(timing_cpu[p][:, :, d_idx]) for p in phase_names)) for d_idx, d in enumerate(c3.DIMS)},
        "by_n_cpu_s": {str(n): float(sum(np.sum(timing_cpu[p][:, n_idx, :]) for p in phase_names)) for n_idx, n in enumerate(c3.N_SIZES)},
        "by_distribution_cpu_s": {dn: float(sum(np.sum(timing_cpu[p][di, :, :]) for p in phase_names)) for di, dn in enumerate(c3.DIST_NAMES)},
        "process_self_cpu_s": float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime),
        "wall_s": float(time.time() - t_start),
        "gpu_hours": 0.0,
    }

    # Provisional progression excluding independent replay.
    provisional = {
        "criterion1_math_verified": bool(math_rcpt.get("all_checks_passed")),
        "criterion2_fixed_at_least_two_sig_opposite": bool(crit2),
        "criterion3_fixed_both_advantages_ge_0.005": bool(crit3),
        "criterion4_tuned_reversal_survives_with_magnitude": bool(crit4),
        "criterion5_prelim_rotation_pass": bool(rotation_all_pass),
        "criterion5_prelim_learner_verified": bool(learner.get("all_checks_passed")),
        "criterion5_independent_replay": "PENDING",
        "fixed_penalty_qualifying_distributions_significant": dists_fixed_sig,
        "fixed_penalty_qualifying_distributions_with_magnitude": dists_fixed_mag,
        "tuned_penalty_qualifying_distributions_with_magnitude": dists_tuned,
        "tuned_penalty_qualifying_distributions_significant_no_mag": [dn for dn in interaction_names if qual_tuned_nomag[dn]["qualifying_pairs_count"] > 0],
        "fixed_penalty_qualifying_pairs_significant": qual_fixed,
        "fixed_penalty_qualifying_pairs_with_magnitude": qual_fixed_mag,
        "tuned_penalty_qualifying_pairs_with_magnitude": qual_tuned,
        "tuned_penalty_qualifying_pairs_significant_no_mag": qual_tuned_nomag,
        "fixed_penalty_criteria_2_3_conclusion": "OPPOSITE_SIGNIFICANT_REVERSAL_ESTABLISHED" if (crit2 and crit3) else "OPPOSITE_SIGNIFICANT_REVERSAL_NOT_ESTABLISHED",
        "tuned_penalty_criterion_4_conclusion": "REVERSAL_SURVIVES_TUNED_REGULARIZATION" if crit4 else "REVERSAL_DOES_NOT_SURVIVE_TUNED_REGULARIZATION",
        "note": "Final recommendation pending independent replay; fixed-penalty and tuned-penalty conclusions kept separate.",
    }

    # Private arrays NPZ.
    stage_exp = stage / "experiment_v1"
    stage_exp.mkdir(parents=True, exist_ok=True)
    npz_path = stage_exp / "prospective_arrays_private_v1.npz"
    json_path = stage_exp / "prospective_results_private_v1.json"
    if npz_path.exists() or json_path.exists() or public_receipt.exists():
        raise FileExistsError("Refusing to overwrite existing experiment outputs")
    np.savez_compressed(
        npz_path,
        risk_A_fixed=risk_A_fixed, risk_B_fixed=risk_B_fixed, diff_fixed=diff_fixed,
        var_A_fixed=var_A_fixed, var_B_fixed=var_B_fixed, var_diff_fixed=var_diff_fixed,
        risk_A_tuned=risk_A_tuned, risk_B_tuned=risk_B_tuned, diff_tuned=diff_tuned,
        var_A_tuned=var_A_tuned, var_B_tuned=var_B_tuned, var_diff_tuned=var_diff_tuned,
        lambda_A_tuned=lambda_A_tuned, lambda_B_tuned=lambda_B_tuned,
        cv_nll_A=cv_nll_A, cv_nll_B=cv_nll_B,
        draw_hash_arr=draw_hash_arr.astype("U64"), eval_hash_arr=eval_hash_arr.astype("U64"),
        rev_mean_fixed=rev_mean_fixed, rev_var_fixed=rev_var_fixed,
        rev_mean_tuned=rev_mean_tuned, rev_var_tuned=rev_var_tuned,
    )
    npz_sha = c3.sha256_file(npz_path)

    # Compact condition/rev summaries without numpy arrays helper.
    def _clean(d: Any) -> Any:
        return c3.json_safe(d)

    fixed_summary = {
        "conditions": conditions_primary_fixed,
        "D_level_mean_nats_by_dist_n_d": _clean(agg_fixed["D_A_minus_B"]["mean"]),
        "D_level_se_total_by_dist_n_d": _clean(agg_fixed["D_A_minus_B"]["se_total"]),
        "D_level_ci95_adjusted_by_dist_n_d": _clean(agg_fixed["D_A_minus_B"]["ci95_multiplicity_adjusted"]),
        "R_A_mean_by_dist_n_d": _clean(agg_fixed["R_A"]["mean"]),
        "R_B_mean_by_dist_n_d": _clean(agg_fixed["R_B"]["mean"]),
        "D_se_eval_by_dist_n_d": _clean(agg_fixed["D_A_minus_B"]["se_eval"]),
        "D_se_train_by_dist_n_d": _clean(agg_fixed["D_A_minus_B"]["se_train"]),
    }
    tuned_summary = {
        "conditions": conditions_sensitivity_tuned,
        "D_level_mean_nats_by_dist_n_d": _clean(agg_tuned["D_A_minus_B"]["mean"]),
        "D_level_se_total_by_dist_n_d": _clean(agg_tuned["D_A_minus_B"]["se_total"]),
        "D_level_ci95_adjusted_by_dist_n_d": _clean(agg_tuned["D_A_minus_B"]["ci95_multiplicity_adjusted"]),
        "R_A_mean_by_dist_n_d": _clean(agg_tuned["R_A"]["mean"]),
        "R_B_mean_by_dist_n_d": _clean(agg_tuned["R_B"]["mean"]),
        "D_se_eval_by_dist_n_d": _clean(agg_tuned["D_A_minus_B"]["se_eval"]),
        "D_se_train_by_dist_n_d": _clean(agg_tuned["D_A_minus_B"]["se_train"]),
    }
    results = {
        "schema_version": "paper_a_a2s3_experiment_results_v1",
        "status": "A2S3_TASK3_EXPERIMENT_COMPLETED_PENDING_INDEPENDENT_REPLAY",
        "date": "2026-12-20",
        "synthetic_only": True,
        "starting_head": c3.EXPECTED_START_HEAD,
        "scope_preflight_sha256": c3.EXPECTED_SCOPE_SHA,
        "frozen_config_sha256": c3.sha256_file(cfg_path),
        "frozen_config_canonical_sha256": freeze["config_canonical_sha256"],
        "protocol_freeze_receipt_sha256": c3.sha256_file(freeze_path),
        "task1_math_receipt_sha256": c3.sha256_file(math_path),
        "learner_verification_receipt_sha256": c3.sha256_file(learner_path),
        "runtime_pilot_receipt_sha256": c3.sha256_file(pilot_path),
        "historical_status_preserved": {
            "gate_i": "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET", "gate_d_scientifically_established": False,
            "a2l_final_classification": "NOT_QUALIFIED", "a2m_classification": "PARTIALLY_READY",
            "a2h_classification": "PARTIALLY_READY", "a2s1_status": "A2_S1_COMPLETE_VERIFIED_STOP_AFTER_A2S1",
            "a2s2_status": "A2_S2_COMPLETE_VERIFIED_STOP_AFTER_A2S2", "a2s2_decision": "SCREENING_DOES_NOT_PROGRESS",
            "preserved_receipt_hashes": historical,
        },
        "design_summary": {
            "distributions": list(c3.DIST_NAMES), "n_sizes": list(c3.N_SIZES), "dimensions": list(c3.DIMS),
            "replicates_per_condition": R, "total_draws": int(R * n_dist * n_n * n_d),
            "n_eval_per_draw": int(c3.N_EVAL), "primary_lambda": float(c3.PRIMARY_LAMBDA),
            "tuned_lambda_grid": list(c3.LAM_GRID), "z_multiplicity_adjusted": z_multi,
            "one_sided_note": "Two-sided Bonferroni simultaneous 95% intervals over M=111 frozen primary comparisons per penalty regime.",
            "multiplicity_M": multiplicity_M,
            "parameter_counts_by_d": {str(d): c3.parameter_counts(int(d)) for d in c3.DIMS},
            "d2_over_n_by_d_n": {str(d): {str(n): float(d * d / n) for n in c3.N_SIZES} for d in c3.DIMS},
            "rotated_subset_cells": rot_cells,
        },
        "fixed_penalty_primary_results": fixed_summary,
        "tuned_penalty_sensitivity_results": tuned_summary,
        "reversal_matrix": reversal_matrix,
        "tuning_sensitivity": lambda_selection_summary,
        "optimization_diagnostics": diagnostics,
        "rotation_invariance_summary": rotation_summary,
        "evaluation_precision_summary": {
            "n_eval_per_draw": int(c3.N_EVAL),
            "mean_se_eval_component_fixed_D_across_conditions": float(np.mean(agg_fixed["D_A_minus_B"]["se_eval"])),
            "max_se_eval_component_fixed_D_across_conditions": float(np.max(agg_fixed["D_A_minus_B"]["se_eval"])),
            "mean_se_eval_component_tuned_D_across_conditions": float(np.mean(agg_tuned["D_A_minus_B"]["se_eval"])),
            "max_se_eval_component_tuned_D_across_conditions": float(np.max(agg_tuned["D_A_minus_B"]["se_eval"])),
            "mean_draw_eval_se_fixed_D_across_conditions": float(np.mean(np.sqrt(var_diff_fixed / c3.N_EVAL))),
            "max_draw_eval_se_fixed_D_across_conditions": float(np.max(np.sqrt(var_diff_fixed / c3.N_EVAL))),
            "note": "Evaluation precision components reported separately; SE_total combines training-draw and evaluation Monte Carlo components per frozen formula.",
        },
        "timing_summary": timing_summary,
        "progression_provisional_excluding_replay": provisional,
        "private_results_arrays_sha256": npz_sha,
        "private_results_arrays_relative_name": "experiment_v1/prospective_arrays_private_v1.npz",
        "stop_boundary": "STOP after A2-S3; no A2-S4, real data, checkpoints, packages, GPU training, LSMI, confirmation, selector development or historical protocol modification.",
    }
    c3.write_json(json_path, results)
    json_sha = c3.sha256_file(json_path)
    public = dict(results)
    public["schema_version"] = "paper_a_a2s3_experiment_results_receipt_v1"
    public["private_results_json_sha256"] = json_sha
    public["private_results_arrays_sha256"] = npz_sha
    public.pop("private_results_arrays_relative_name", None)
    # public receipt must not contain private absolute paths; none inserted.
    c3.write_json(public_receipt, public)
    c3.write_versioned_log(stage / "logs_v1", "a2s3_experiment_formal_run", json.dumps({
        "status": public["status"], "provisional": provisional,
        "rotation_all_pass": rotation_all_pass, "total_fits": diagnostics["n_fits_total"],
        "main_grid_total_cpu_s": timing_summary["main_grid_total_cpu_s"],
        "rotation_subset_cpu_s": rot_timing_cpu_s,
        "wall_s": timing_summary["wall_s"],
        "public_receipt_sha256": c3.sha256_file(public_receipt),
        "private_json_sha256": json_sha, "private_npz_sha256": npz_sha,
    }, indent=2))
    return public


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=c3.STAGE_ROOT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=c3.PUBLIC_RECEIPT_DIR / "A2S3_EXPERIMENT_RESULTS_RECEIPT.json")
    args = parser.parse_args()
    try:
        out = run(args.stage_root, args.public_receipt)
        print(json.dumps({
            "status": out["status"],
            "provisional": out["progression_provisional_excluding_replay"],
            "rotation_all_pass": out["rotation_invariance_summary"]["all_checks_passed"],
            "timing": out["timing_summary"],
            "receipt_sha256": c3.sha256_file(args.public_receipt),
        }, indent=2))
    except Exception:
        log = c3.write_versioned_log(args.stage_root / "logs_v1", "a2s3_experiment_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": log.name}))
        raise


if __name__ == "__main__":
    main()
