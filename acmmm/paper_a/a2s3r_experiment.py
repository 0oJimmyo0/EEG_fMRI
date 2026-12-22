"""A2-S3R Task 2/3 prospective bounded synthetic experiment.

5 distributions x 3 n x 5 d x 50 paired fresh draws; expanded shared
regularization controls A vs B; separate additive/interaction penalty control
A vs C (lambda_int=infinity exact additive fallback); paired original A2-S3
tuning reference on fresh draws; common independent 8192 MC evaluation;
training-only 3-fold stratified CV with identical folds across candidates;
frozen uncertainty, multiplicity, boundary/effective-df reporting and
classification rules. Synthetic-only.
"""

from __future__ import annotations

import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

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
from acmmm.paper_a import a2s3r_common as r  # noqa: E402
from acmmm.paper_a import a2s3r_pipeline as pipe  # noqa: E402

Z95 = float(norm.ppf(0.975))


def _aggregate_contrast(mean_arr: np.ndarray, var_arr: np.ndarray, z: float) -> dict[str, np.ndarray]:
    m = np.asarray(mean_arr, dtype=np.float64)
    v = np.asarray(var_arr, dtype=np.float64)
    R = m.shape[-1]
    M = float(r.N_EVAL)
    cond_mean = np.mean(m, axis=-1)
    across_var = np.var(m, axis=-1, ddof=1) / R
    eval_comp = np.mean(v, axis=-1) / (R * M)
    train_comp = np.maximum(across_var - eval_comp, 0.0)
    se_total = np.sqrt(train_comp + eval_comp)
    return {
        "mean": cond_mean,
        "se_total": se_total,
        "se_eval": np.sqrt(np.maximum(eval_comp, 0.0)),
        "se_train": np.sqrt(train_comp),
        "ci95_unadjusted": np.stack([cond_mean - Z95 * se_total, cond_mean + Z95 * se_total], axis=-1),
        "ci95_multiplicity_adjusted": np.stack([cond_mean - z * se_total, cond_mean + z * se_total], axis=-1),
        "across_draw_var_over_R": across_var,
        "eval_var_component": eval_comp,
        "train_var_component_clipped": train_comp,
        "draws": int(R),
    }


def _rev_aggregate(rev_mean: np.ndarray, rev_var: np.ndarray, z: float) -> dict[str, np.ndarray]:
    R = rev_mean.shape[-1]
    mean = np.mean(rev_mean, axis=-1)
    across = np.var(rev_mean, axis=-1, ddof=1) / R
    ev = np.mean(rev_var, axis=-1) / (R * r.N_EVAL)
    tr = np.maximum(across - ev, 0.0)
    se = np.sqrt(tr + ev)
    return {
        "mean": mean,
        "se_total": se,
        "se_eval": np.sqrt(np.maximum(ev, 0.0)),
        "se_train": np.sqrt(tr),
        "ci95_unadjusted": np.stack([mean - Z95 * se, mean + Z95 * se], axis=-1),
        "ci95_multiplicity_adjusted": np.stack([mean - z * se, mean + z * se], axis=-1),
    }


def _qualifying_reversals(
    level_mean: dict[str, np.ndarray], level_ci: dict[str, np.ndarray],
    rev_mean: np.ndarray, rev_ci: np.ndarray,
    require_magnitude: bool,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for dist in r.INTERACTION_GENERATING:
        di = r.DIST_NAMES.index(dist)
        pairs = []
        for ni, n in enumerate(r.N_SIZES):
            for hi, dh in enumerate(r.DIMS[1:]):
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
                mag_ok = (abs(d_low) >= r.PRACTICAL_THRESHOLD_NATS and abs(d_high) >= r.PRACTICAL_THRESHOLD_NATS)
                qual = bool(opposite and low_sig and high_sig and rev_sig and direction_ok and (mag_ok if require_magnitude else True))
                if qual:
                    pairs.append({
                        "n": int(n), "d_low": int(r.DIMS[0]), "d_high": int(dh),
                        "advantage_low_nats": d_low, "ci95_adjusted_low": [float(ci_low[0]), float(ci_low[1])],
                        "advantage_high_nats": d_high, "ci95_adjusted_high": [float(ci_high[0]), float(ci_high[1])],
                        "reversal_contrast_nats": rv, "ci95_adjusted_reversal": [float(rci[0]), float(rci[1])],
                        "abs_advantages": [abs(d_low), abs(d_high)], "magnitude_ge_0_005": bool(mag_ok),
                        "requires_magnitude": bool(require_magnitude),
                    })
        out[dist] = {"qualifying_pairs_count": len(pairs), "qualifying_pairs": pairs}
    return out


def _lambda_counts(arr: np.ndarray, grid: tuple[float, ...], include_inf: bool = False) -> dict[str, Any]:
    flat = np.asarray(arr, dtype=np.float64).reshape(-1)
    counts: dict[str, int] = {}
    for lam in grid:
        counts[str(lam)] = int(np.sum(flat == float(lam)))
    if include_inf:
        counts["inf"] = int(np.sum(np.isinf(flat)))
    total = int(flat.size)
    fractions = {k: float(v / total) for k, v in counts.items()}
    finite_sorted = sorted(float(x) for x in grid)
    low, high = finite_sorted[0], finite_sorted[-1]
    return {
        "counts": counts,
        "fractions": fractions,
        "total": total,
        "lower_boundary_lambda": low, "lower_boundary_count": int(counts[str(low)]),
        "lower_boundary_fraction": float(counts[str(low)] / total),
        "upper_boundary_lambda": high, "upper_boundary_count": int(counts[str(high)]),
        "upper_boundary_fraction": float(counts[str(high)] / total),
        "infinity_count": int(counts.get("inf", 0)),
        "infinity_fraction": float(counts.get("inf", 0) / total) if include_inf else None,
    }


def _condition_mean_nan_to_none(arr: np.ndarray, mask: np.ndarray | None = None) -> float | None:
    vals = np.asarray(arr, dtype=np.float64)
    if mask is not None:
        vals = vals[mask]
    if vals.size == 0:
        return None
    return float(np.mean(vals))


def run(stage: Path, public_receipt: Path) -> dict[str, Any]:
    t_start = time.time()
    r.require_scope(stage)
    historical = r.verify_preserved()
    cfg_path = WORKTREE / "acmmm/paper_a/A2S3R_FROZEN_EXPERIMENT_CONFIG.json"
    freeze_path = r.PUBLIC_RECEIPT_DIR / "A2S3R_PROTOCOL_FREEZE_RECEIPT.json"
    task1_path = r.PUBLIC_RECEIPT_DIR / "A2S3R_TASK1_VERIFICATION_RECEIPT.json"
    pilot_path = r.PUBLIC_RECEIPT_DIR / "A2S3R_RUNTIME_PILOT_RECEIPT.json"
    for p in (cfg_path, freeze_path, task1_path, pilot_path):
        if not p.is_file():
            raise FileNotFoundError(f"Required frozen/verification artifact missing: {p.name}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    task1 = json.loads(task1_path.read_text(encoding="utf-8"))
    pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
    if freeze.get("status") != "A2S3R_TASK2_PROTOCOL_FROZEN_BEFORE_SUBSTANTIVE_SCORING" or not freeze.get("all_validation_checks_passed"):
        raise ValueError("Protocol freeze receipt invalid")
    if freeze.get("public_config_sha256") != r.sha256_file(cfg_path) or r.canonical_sha(cfg) != freeze.get("config_canonical_sha256"):
        raise ValueError("Frozen config hash mismatch")
    if task1.get("status") != "A2S3R_TASK1_LEARNERS_VERIFIED_BEFORE_FREEZE" or not task1.get("all_checks_passed"):
        raise ValueError("Task 1 verification not passed")
    if cfg.get("task1_verification_receipt_sha256") != r.sha256_file(task1_path):
        raise ValueError("Task 1 receipt hash mismatch with config")
    if pilot.get("status") != "A2S3R_TASK2_RUNTIME_PILOT_FEASIBLE" or not pilot.get("pilot_summary", {}).get("within_resource_caps"):
        raise ValueError("Runtime pilot not feasible")
    if pilot.get("frozen_config_sha256") != r.sha256_file(cfg_path):
        raise ValueError("Runtime pilot config hash mismatch")
    t2cfg = cfg["task2_prospective_experiment"]
    if list(t2cfg["distributions"]) != list(r.DIST_NAMES) or list(t2cfg["dimensions"]) != list(r.DIMS) or list(t2cfg["n_sizes"]) != list(r.N_SIZES):
        raise ValueError("Frozen design mismatch")
    if int(t2cfg["replicates_per_distribution_dimension_n"]) != r.REPS or int(t2cfg["evaluation"]["n_eval_per_draw"]) != r.N_EVAL:
        raise ValueError("Frozen reps/eval mismatch")
    if list(cfg["task1_learners_and_controls"]["penalty_grids"]["expanded_lambda_grid_sorted"]) != list(r.LAM_GRID_EXPANDED):
        raise ValueError("Frozen expanded grid mismatch")
    z_multi = float(t2cfg["statistical_procedure"]["z_multiplicity_adjusted"])
    if abs(z_multi - float(norm.ppf(1.0 - 0.05 / (2.0 * r.MULTIPLICITY_M)))) > 1e-14:
        raise ValueError("Frozen multiplicity z mismatch")
    bases = r.build_base_distributions()
    R = r.REPS
    n_dist = len(r.DIST_NAMES); n_n = len(r.N_SIZES); n_d = len(r.DIMS)
    shape_cond = (n_dist, n_n, n_d)
    rot_cells = t2cfg["rotation_invariance_subset"]["cells"]
    rot_map: dict[tuple[int, int, int], int] = {}
    for idx, cell in enumerate(rot_cells):
        rot_map[(r.DIST_NAMES.index(cell["distribution"]), r.N_SIZES.index(int(cell["n"])), r.DIMS.index(int(cell["d"])))] = idx

    # Result arrays: risks, contrasts, penalties, CV NLL, hashes, norms, effective df.
    models = ("A_expanded", "B_expanded", "C_separate", "A_reference", "B_reference")
    risk_mean = {m: np.zeros(shape_cond + (R,), dtype=np.float64) for m in models}
    risk_var = {m: np.zeros(shape_cond + (R,), dtype=np.float64) for m in models}
    diff_mean = {fam: np.zeros(shape_cond + (R,), dtype=np.float64) for fam in ("primary", "secondary", "reference")}
    diff_var = {fam: np.zeros(shape_cond + (R,), dtype=np.float64) for fam in ("primary", "secondary", "reference")}
    lambda_A_exp = np.zeros(shape_cond + (R,), dtype=np.float64)
    lambda_B_exp = np.zeros(shape_cond + (R,), dtype=np.float64)
    lambda_C_add = np.zeros(shape_cond + (R,), dtype=np.float64)
    lambda_C_int = np.zeros(shape_cond + (R,), dtype=np.float64)
    lambda_A_ref = np.zeros(shape_cond + (R,), dtype=np.float64)
    lambda_B_ref = np.zeros(shape_cond + (R,), dtype=np.float64)
    cv_nll_A_exp = np.zeros(shape_cond + (R, len(r.LAM_GRID_EXPANDED)), dtype=np.float64)
    cv_nll_B_exp = np.zeros(shape_cond + (R, len(r.LAM_GRID_EXPANDED)), dtype=np.float64)
    cv_nll_A_ref = np.zeros(shape_cond + (R, len(r.LAM_GRID_REFERENCE)), dtype=np.float64)
    cv_nll_B_ref = np.zeros(shape_cond + (R, len(r.LAM_GRID_REFERENCE)), dtype=np.float64)
    cv_nll_C = np.zeros(shape_cond + (R, len(r.LAM_GRID_EXPANDED), len(r.LAM_GRID_EXPANDED) + 1), dtype=np.float64)
    norm_add = {m: np.zeros(shape_cond + (R,), dtype=np.float64) for m in models}
    norm_int = {m: np.zeros(shape_cond + (R,), dtype=np.float64) for m in models}
    eff_df_arr = {m: np.zeros(shape_cond + (R,), dtype=np.float64) for m in ("A_expanded", "B_expanded", "C_separate")}
    draw_hash_arr = np.empty(shape_cond + (R,), dtype=object)
    eval_hash_arr = np.empty(shape_cond + (R,), dtype=object)
    rev_mean = {fam: np.zeros((n_dist, n_n, n_d - 1, R), dtype=np.float64) for fam in ("primary", "secondary", "reference")}
    rev_var = {fam: np.zeros((n_dist, n_n, n_d - 1, R), dtype=np.float64) for fam in ("primary", "secondary", "reference")}

    phase_names = ("build_design", "A_B_cv_cpu_s", "C_cv_cpu_s", "refit_cpu_s", "evaluation_cpu_s", "aux_norms_effective_df_cpu_s")
    timing_cpu = {p: np.zeros(shape_cond, dtype=np.float64) for p in phase_names}
    timing_wall = {p: np.zeros(shape_cond, dtype=np.float64) for p in phase_names}
    shared_data_gen_cpu_s = 0.0
    shared_data_gen_wall_s = 0.0
    rot_timing_cpu_s = 0.0
    rot_timing_wall_s = 0.0

    # Per-condition stats and per-stage totals.
    cond_stats = np.empty(shape_cond, dtype=object)
    for di in range(n_dist):
        for ni in range(n_n):
            for d_idx in range(n_d):
                cond_stats[di, ni, d_idx] = r.new_stats(include_warm=True)
    stage_totals: dict[str, dict[str, Any]] = {}
    fallback_records: list[dict[str, Any]] = []
    rot_fallback_records: list[dict[str, Any]] = []
    rot_metrics_records: list[dict[str, Any]] = []
    rot_fit_count = 0
    rot_single_class_fallbacks = 0
    rot_max_grad = 0.0
    rot_max_iterations = 0
    rot_order_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for d in r.DIMS:
        Q1 = r.orthogonal_matrix(d, int(r.ROTATION_SEED_BASE) + 100 * d)
        Q2 = r.orthogonal_matrix(d, int(r.ROTATION_SEED_BASE) + 100 * d + 1)
        orth_err = max(float(np.max(np.abs(Q1.T @ Q1 - np.eye(d)))), float(np.max(np.abs(Q2.T @ Q2 - np.eye(d)))))
        if orth_err > 1e-12:
            raise RuntimeError("Frozen rotation matrix failed orthogonality check")
        rot_order_cache[d] = (Q1, Q2)

    main_fit_count = 0
    expected_fits_per_draw = 221
    expected_fits_per_condition = R * expected_fits_per_draw

    for di, binfo in enumerate(bases):
        dist_name = str(binfo["name"])
        P = np.asarray(binfo["P"], dtype=np.float64)
        for ni, n in enumerate(r.N_SIZES):
            n = int(n)
            for rep in range(R):
                offset = r.base_cell_seed_offset(di, ni, rep)
                tc0 = time.process_time_ns(); tw0 = time.perf_counter_ns()
                rng_data = np.random.default_rng(int(r.DATA_SEED_BASE) + offset)
                x1, x2, y, eps1, eps2 = r.generate_base_rows(P, n, rng_data)
                rng_eval = np.random.default_rng(int(r.EVAL_SEED_BASE) + offset)
                xe1, xe2, ye, eeps1, eeps2 = r.generate_base_rows(P, r.N_EVAL, rng_eval)
                rng_fold = np.random.default_rng(int(r.FOLD_SEED_BASE) + offset)
                fold = r.stratified_fold_ids(y, rng_fold, 3)
                tc1 = time.process_time_ns(); tw1 = time.perf_counter_ns()
                shared_data_gen_cpu_s += (tc1 - tc0) / 1e9
                shared_data_gen_wall_s += (tw1 - tw0) / 1e9
                diff_obs_by_fam: dict[str, list[np.ndarray]] = {fam: [] for fam in ("primary", "secondary", "reference")}
                for d_idx, d in enumerate(r.DIMS):
                    d = int(d)
                    tc0 = time.process_time_ns(); tw0 = time.perf_counter_ns()
                    z1, z2 = r.build_modalities(x1, x2, eps1, eps2, d)
                    ze1, ze2 = r.build_modalities(xe1, xe2, eeps1, eeps2, d)
                    XA, XB, Xint = r.build_designs(z1, z2, d)
                    EA, EB, Eint = r.build_designs(ze1, ze2, d)
                    draw_hash_arr[di, ni, d_idx, rep] = r.base_draw_hash(x1, x2, y, eps1, eps2, d)
                    eval_hash_arr[di, ni, d_idx, rep] = r.base_draw_hash(xe1, xe2, ye, eeps1, eeps2, d)
                    tc1 = time.process_time_ns(); tw1 = time.perf_counter_ns()
                    timing_cpu["build_design"][di, ni, d_idx] += (tc1 - tc0) / 1e9
                    timing_wall["build_design"][di, ni, d_idx] += (tw1 - tw0) / 1e9
                    ctx = {"distribution": dist_name, "n": n, "d": d, "rep": rep}
                    out = pipe.process_draw(
                        XA, XB, EA, EB, y, ye, fold, d,
                        base_context=ctx, fallback_records=fallback_records, compute_aux=True,
                    )
                    # Store selected, risks, contrasts, CV NLL, norms, effective df.
                    sel = out["selected"]
                    lambda_A_exp[di, ni, d_idx, rep] = sel["A_expanded_lambda"]
                    lambda_B_exp[di, ni, d_idx, rep] = sel["B_expanded_lambda"]
                    lambda_C_add[di, ni, d_idx, rep] = sel["C_separate_lambda_add"]
                    lambda_C_int[di, ni, d_idx, rep] = sel["C_separate_lambda_int"]
                    lambda_A_ref[di, ni, d_idx, rep] = sel["A_reference_lambda"]
                    lambda_B_ref[di, ni, d_idx, rep] = sel["B_reference_lambda"]
                    cv_nll_A_exp[di, ni, d_idx, rep] = out["cv_nll"]["A_expanded"]
                    cv_nll_B_exp[di, ni, d_idx, rep] = out["cv_nll"]["B_expanded"]
                    cv_nll_A_ref[di, ni, d_idx, rep] = out["cv_nll"]["A_reference"]
                    cv_nll_B_ref[di, ni, d_idx, rep] = out["cv_nll"]["B_reference"]
                    cv_nll_C[di, ni, d_idx, rep] = out["cv_nll"]["C_separate_matrix"]
                    for m in models:
                        risk_mean[m][di, ni, d_idx, rep] = out["risks"][m]["mean"]
                        risk_var[m][di, ni, d_idx, rep] = out["risks"][m]["var"]
                        norm_add[m][di, ni, d_idx, rep] = out["norms"][m]["additive_l2_norm"]
                        norm_int[m][di, ni, d_idx, rep] = out["norms"][m]["interaction_l2_norm"]
                    for fam, key in (
                        ("primary", "primary_A_exp_minus_B_exp"),
                        ("secondary", "secondary_A_exp_minus_C"),
                        ("reference", "reference_A_ref_minus_B_ref"),
                    ):
                        diff_mean[fam][di, ni, d_idx, rep] = out["diffs"][key]["mean"]
                        diff_var[fam][di, ni, d_idx, rep] = out["diffs"][key]["var"]
                        diff_obs_by_fam[fam].append(out["diff_obs"][key])
                    for m in ("A_expanded", "B_expanded", "C_separate"):
                        eff_df_arr[m][di, ni, d_idx, rep] = out["eff_df"][m]
                    # Stats and timing.
                    for st_name, st in out["stats"].items():
                        r.merge_stats(cond_stats[di, ni, d_idx], st)
                        if st_name not in stage_totals:
                            stage_totals[st_name] = r.new_stats(include_warm=True)
                        r.merge_stats(stage_totals[st_name], st)
                    main_fit_count += int(out["n_fits_total"])
                    for pn in phase_names[1:]:
                        timing_cpu[pn][di, ni, d_idx] += float(out["timings"].get(pn, 0.0))
                        timing_wall[pn][di, ni, d_idx] += float(out["timings"].get(pn, 0.0))  # CPU-equivalent wall fallback

                    # Rotation subset check (A/B/C tuned; reference selections checked too).
                    if (di, ni, d_idx) in rot_map:
                        rot_idx = rot_map[(di, ni, d_idx)]
                        rc0 = time.process_time_ns(); rw0 = time.perf_counter_ns()
                        Q1, Q2 = rot_order_cache[d]
                        z1r, z2r = r.build_rotated_modalities(z1, z2, Q1, Q2)
                        ze1r, ze2r = r.build_rotated_modalities(ze1, ze2, Q1, Q2)
                        XAr, XBr, Xintr = r.build_designs(z1r, z2r, d)
                        EAr, EBr, Eintr = r.build_designs(ze1r, ze2r, d)
                        rctx = dict(ctx); rctx["rotation_subset_cell"] = rot_idx
                        rot_fb_start = len(fallback_records)
                        out_rot = pipe.process_draw(
                            XAr, XBr, EAr, EBr, y, ye, fold, d,
                            base_context=rctx, fallback_records=fallback_records, compute_aux=False,
                        )
                        rot_fallback_records.extend(fallback_records[rot_fb_start:])
                        rot_fit_count += int(out_rot["n_fits_total"])
                        rot_single_class_fallbacks += int(sum(int(st.get("single_class_fallbacks", 0)) for st in out_rot["stats"].values()))
                        rot_max_grad = max(rot_max_grad, max(float(st.get("max_grad_inf", 0.0)) for st in out_rot["stats"].values()))
                        rot_max_iterations = max(rot_max_iterations, max(int(st.get("max_iterations", 0)) for st in out_rot["stats"].values()))
                        sel_o = out["selected"]; sel_r = out_rot["selected"]
                        model_map = (("A_expanded", "A"), ("B_expanded", "B"), ("C_separate", "C"), ("A_reference", "A"), ("B_reference", "B"))
                        selected_keys_by_model = {
                            "A_expanded": ("A_expanded_lambda",),
                            "B_expanded": ("B_expanded_lambda",),
                            "C_separate": ("C_separate_lambda_add", "C_separate_lambda_int"),
                            "A_reference": ("A_reference_lambda",),
                            "B_reference": ("B_reference_lambda",),
                        }
                        for mname, mletter in model_map:
                            lam_mismatch = sum(int(sel_o[key] != sel_r[key]) for key in selected_keys_by_model[mname])
                            fit_o = out["fits"][mname]; fit_r = out_rot["fits"][mname]
                            no = r.coefficient_norms(np.asarray(fit_o["coef"]), d, mletter)
                            nr = r.coefficient_norms(np.asarray(fit_r["coef"]), d, mletter)
                            eta_d = float(np.max(np.abs(np.asarray(out["eta"][mname]) - np.asarray(out_rot["eta"][mname]))))
                            risk_d = abs(float(out["risks"][mname]["mean"]) - float(out_rot["risks"][mname]["mean"]))
                            coef_norm_d = abs(float(np.linalg.norm(fit_o["coef"])) - float(np.linalg.norm(fit_r["coef"])))
                            add_norm_d = abs(no["additive_l2_norm"] - nr["additive_l2_norm"])
                            int_norm_d = abs(no["interaction_l2_norm"] - nr["interaction_l2_norm"])
                            rot_metrics_records.append({
                                "cell_index": int(rot_idx), "distribution": dist_name, "n": n, "d": d, "rep": rep,
                                "model": mname, "eta_max_abs_diff": eta_d, "risk_abs_diff": risk_d,
                                "coef_norm_abs_diff": coef_norm_d, "additive_norm_abs_diff": add_norm_d,
                                "interaction_norm_abs_diff": int_norm_d, "lambda_mismatch_count": int(lam_mismatch),
                            })
                        rc1 = time.process_time_ns(); rw1 = time.perf_counter_ns()
                        rot_timing_cpu_s += (rc1 - rc0) / 1e9
                        rot_timing_wall_s += (rw1 - rw0) / 1e9
                # Per-observation paired reversal contrasts across dimensions.
                for hi in range(1, n_d):
                    for fam in ("primary", "secondary", "reference"):
                        delta = diff_obs_by_fam[fam][hi] - diff_obs_by_fam[fam][0]
                        rev_mean[fam][di, ni, hi - 1, rep] = float(np.mean(delta))
                        rev_var[fam][di, ni, hi - 1, rep] = float(np.var(delta, ddof=1))

    # Coverage/diagnostics validation.
    diagnostics_condition_rows = []
    max_grad_all = 0.0; max_grad_cv = 0.0; total_single_class = 0
    for di in range(n_dist):
        for ni in range(n_n):
            for d_idx in range(n_d):
                st = cond_stats[di, ni, d_idx]
                if int(st["n_fits"]) != expected_fits_per_condition:
                    raise RuntimeError(f"Unexpected fit count at condition {di},{ni},{d_idx}: {st['n_fits']} != {expected_fits_per_condition}")
                if float(st["max_grad_inf"]) > r.GRAD_VALID_TOL:
                    raise RuntimeError(f"Gradient tolerance failure at condition {di},{ni},{d_idx}: {st['max_grad_inf']}")
                max_grad_all = max(max_grad_all, float(st["max_grad_inf"]))
                total_single_class += int(st.get("single_class_fallbacks", 0))
                diagnostics_condition_rows.append({
                    "distribution": r.DIST_NAMES[di], "n": int(r.N_SIZES[ni]), "d": int(r.DIMS[d_idx]),
                    "n_fits": int(st["n_fits"]), "sum_iterations": int(st["sum_iterations"]),
                    "max_iterations": int(st["max_iterations"]), "max_grad_inf": float(st["max_grad_inf"]),
                    "single_class_fallbacks": int(st.get("single_class_fallbacks", 0)),
                    "warm_start_fits": int(st.get("warm_start_fits", 0)),
                    "cold_start_fits": int(st.get("cold_start_fits", 0)),
                })
    for st_name, st in stage_totals.items():
        if st_name in ("A_cv", "B_cv", "C_cv"):
            max_grad_cv = max(max_grad_cv, float(st.get("max_grad_inf", 0.0)))
    expected_total_main_fits = expected_fits_per_condition * n_dist * n_n * n_d
    if main_fit_count != expected_total_main_fits:
        raise RuntimeError(f"Main fit count mismatch {main_fit_count} != {expected_total_main_fits}")
    if rot_fit_count != 5 * R * expected_fits_per_draw:
        raise RuntimeError(f"Rotation fit count mismatch {rot_fit_count} != {5 * R * expected_fits_per_draw}")
    if not all(np.all(np.isfinite(risk_mean[m])) and np.all(np.isfinite(diff_mean[f])) for m in models for f in ("primary", "secondary", "reference")):
        raise RuntimeError("Nonfinite risks encountered")
    fallback_type_counts = dict(collections.Counter(str(x["type"]) for x in fallback_records))
    fallback_stage_counts = dict(collections.Counter(str(x.get("context", {}).get("stage", "unknown")) for x in fallback_records))
    fallback_rot_counts = dict(collections.Counter(str(x["type"]) for x in rot_fallback_records))
    solver_fallback_summary = {
        "total_records_including_warm_retries_and_rotation": int(len(fallback_records)),
        "by_type": fallback_type_counts,
        "by_stage": fallback_stage_counts,
        "rotation_subset_records_count": int(len(rot_fallback_records)),
        "rotation_subset_by_type": fallback_rot_counts,
        "max_scipy_grad_inf_in_records": float(max([float(x.get("scipy_grad_inf", x.get("grad_inf", 0.0))) for x in fallback_records], default=0.0)),
        "full_records_private_name": "solver_fallback_records_private_v1.json",
    }
    diagnostics = {
        "n_fits_expected_per_condition": expected_fits_per_condition,
        "n_fits_total_main": int(main_fit_count),
        "expected_total_main_fits": int(expected_total_main_fits),
        "total_fits_per_draw": expected_fits_per_draw,
        "per_draw_fit_breakdown": {"A_expanded_cv": 24, "B_expanded_cv": 24, "C_offdiag_cv_cached_A_B_diag_inf": 168, "selected_refits_A_B_C_Aref_Bref": 5},
        "stage_totals": {k: {key: (int(v) if key in ("n_fits", "sum_iterations", "max_iterations", "single_class_fallbacks", "warm_start_fits", "cold_start_fits", "sum_iterations_warm", "sum_iterations_cold") else float(v) if key == "max_grad_inf" else v) for key, v in st.items()} for k, st in stage_totals.items()},
        "max_grad_inf_all_conditions": float(max_grad_all),
        "max_grad_inf_cv_stages": float(max_grad_cv),
        "total_single_class_fallback_count_main": int(total_single_class),
        "rotation_subset_fits_total": int(rot_fit_count),
        "rotation_subset_single_class_fallback_count": int(rot_single_class_fallbacks),
        "rotation_subset_max_grad_inf": float(rot_max_grad),
        "rotation_subset_max_iterations": int(rot_max_iterations),
        "solver_fallback_summary": solver_fallback_summary,
        "condition_diagnostics": diagnostics_condition_rows,
    }

    # Aggregates.
    agg_risk = {m: _aggregate_contrast(risk_mean[m], risk_var[m], z_multi) for m in models}
    agg_diff = {fam: _aggregate_contrast(diff_mean[fam], diff_var[fam], z_multi) for fam in ("primary", "secondary", "reference")}
    rev_agg = {fam: _rev_aggregate(rev_mean[fam], rev_var[fam], z_multi) for fam in ("primary", "secondary", "reference")}

    # Penalty selection summaries and boundaries.
    lambda_summary = {
        "A_expanded": _lambda_counts(lambda_A_exp, r.LAM_GRID_EXPANDED),
        "B_expanded": _lambda_counts(lambda_B_exp, r.LAM_GRID_EXPANDED),
        "C_separate_lambda_add": _lambda_counts(lambda_C_add, r.LAM_GRID_EXPANDED),
        "C_separate_lambda_int": _lambda_counts(lambda_C_int, r.LAM_GRID_EXPANDED, include_inf=True),
        "A_reference": _lambda_counts(lambda_A_ref, r.LAM_GRID_REFERENCE),
        "B_reference": _lambda_counts(lambda_B_ref, r.LAM_GRID_REFERENCE),
        "C_infinity_fallback_count": int(np.sum(np.isinf(lambda_C_int))),
        "C_infinity_fallback_fraction": float(np.mean(np.isinf(lambda_C_int))),
        "C_diagonal_equal_penalty_count": int(np.sum((~np.isinf(lambda_C_int)) & (lambda_C_int == lambda_C_add))),
        "C_diagonal_equal_penalty_fraction": float(np.mean((~np.isinf(lambda_C_int)) & (lambda_C_int == lambda_C_add))),
        "by_dimension": {
            "A_expanded": {str(d): _lambda_counts(lambda_A_exp[:, :, di, :], r.LAM_GRID_EXPANDED) for di, d in enumerate(r.DIMS)},
            "B_expanded": {str(d): _lambda_counts(lambda_B_exp[:, :, di, :], r.LAM_GRID_EXPANDED) for di, d in enumerate(r.DIMS)},
            "C_separate_lambda_add": {str(d): _lambda_counts(lambda_C_add[:, :, di, :], r.LAM_GRID_EXPANDED) for di, d in enumerate(r.DIMS)},
            "C_separate_lambda_int": {str(d): _lambda_counts(lambda_C_int[:, :, di, :], r.LAM_GRID_EXPANDED, include_inf=True) for di, d in enumerate(r.DIMS)},
            "C_infinity_fraction": {str(d): float(np.mean(np.isinf(lambda_C_int[:, :, di, :]))) for di, d in enumerate(r.DIMS)},
            "A_reference": {str(d): _lambda_counts(lambda_A_ref[:, :, di, :], r.LAM_GRID_REFERENCE) for di, d in enumerate(r.DIMS)},
            "B_reference": {str(d): _lambda_counts(lambda_B_ref[:, :, di, :], r.LAM_GRID_REFERENCE) for di, d in enumerate(r.DIMS)},
        },
        "by_n": {
            "A_expanded": {str(n): _lambda_counts(lambda_A_exp[:, ni, :, :], r.LAM_GRID_EXPANDED) for ni, n in enumerate(r.N_SIZES)},
            "B_expanded": {str(n): _lambda_counts(lambda_B_exp[:, ni, :, :], r.LAM_GRID_EXPANDED) for ni, n in enumerate(r.N_SIZES)},
            "C_separate_lambda_add": {str(n): _lambda_counts(lambda_C_add[:, ni, :, :], r.LAM_GRID_EXPANDED) for ni, n in enumerate(r.N_SIZES)},
            "C_separate_lambda_int": {str(n): _lambda_counts(lambda_C_int[:, ni, :, :], r.LAM_GRID_EXPANDED, include_inf=True) for ni, n in enumerate(r.N_SIZES)},
            "C_infinity_fraction": {str(n): float(np.mean(np.isinf(lambda_C_int[:, ni, :, :]))) for ni, n in enumerate(r.N_SIZES)},
        },
    }
    boundary_assessment = {
        "expanded_grid_min_max": [min(r.LAM_GRID_EXPANDED), max(r.LAM_GRID_EXPANDED)],
        "reference_grid_min_max": [min(r.LAM_GRID_REFERENCE), max(r.LAM_GRID_REFERENCE)],
        "A_expanded_lower_fraction": lambda_summary["A_expanded"]["lower_boundary_fraction"],
        "A_expanded_upper_fraction": lambda_summary["A_expanded"]["upper_boundary_fraction"],
        "B_expanded_lower_fraction": lambda_summary["B_expanded"]["lower_boundary_fraction"],
        "B_expanded_upper_fraction": lambda_summary["B_expanded"]["upper_boundary_fraction"],
        "C_lambda_add_lower_fraction": lambda_summary["C_separate_lambda_add"]["lower_boundary_fraction"],
        "C_lambda_add_upper_fraction": lambda_summary["C_separate_lambda_add"]["upper_boundary_fraction"],
        "C_lambda_int_lower_fraction": lambda_summary["C_separate_lambda_int"]["lower_boundary_fraction"],
        "C_lambda_int_upper_fraction": lambda_summary["C_separate_lambda_int"]["upper_boundary_fraction"],
        "C_lambda_int_infinity_fraction": lambda_summary["C_separate_lambda_int"]["infinity_fraction"],
        "A_reference_lower_fraction": lambda_summary["A_reference"]["lower_boundary_fraction"],
        "A_reference_upper_fraction": lambda_summary["A_reference"]["upper_boundary_fraction"],
        "B_reference_lower_fraction": lambda_summary["B_reference"]["lower_boundary_fraction"],
        "B_reference_upper_fraction": lambda_summary["B_reference"]["upper_boundary_fraction"],
        "note": "Boundary frequencies are reported descriptively; no threshold or classification rule depends on boundary truncation and no grid extension was performed after scoring.",
    }

    # Condition tables.
    def _lambda_dict_counts(arr: np.ndarray, grid: tuple[float, ...], include_inf: bool = False) -> dict[str, int]:
        flat = np.asarray(arr, dtype=np.float64).reshape(-1)
        out = {str(l): int(np.sum(flat == float(l))) for l in grid}
        if include_inf:
            out["inf"] = int(np.sum(np.isinf(flat)))
        return out

    primary_conditions = []
    secondary_conditions = []
    reference_conditions = []
    for di, dn in enumerate(r.DIST_NAMES):
        for ni, n in enumerate(r.N_SIZES):
            for d_idx, d in enumerate(r.DIMS):
                pc = r.parameter_counts(int(d))
                base = {"distribution": dn, "n": int(n), "d": int(d), "d2_over_n": float(d * d / n),
                        "A_parameters_total": int(pc["A_total_including_intercept"]), "B_parameters_total": int(pc["B_total_including_intercept"]),
                        "C_parameters_total_including_intercept": int(pc["B_total_including_intercept"])}
                ad = agg_diff["primary"]
                row_p = dict(base)
                row_p.update({
                    "R_A_expanded_mean_nats": float(agg_risk["A_expanded"]["mean"][di, ni, d_idx]),
                    "R_B_expanded_mean_nats": float(agg_risk["B_expanded"]["mean"][di, ni, d_idx]),
                    "D_A_minus_B_mean_nats": float(ad["mean"][di, ni, d_idx]),
                    "D_se_total": float(ad["se_total"][di, ni, d_idx]),
                    "D_se_eval": float(ad["se_eval"][di, ni, d_idx]),
                    "D_se_train": float(ad["se_train"][di, ni, d_idx]),
                    "D_ci95_unadjusted": [float(x) for x in ad["ci95_unadjusted"][di, ni, d_idx]],
                    "D_ci95_multiplicity_adjusted": [float(x) for x in ad["ci95_multiplicity_adjusted"][di, ni, d_idx]],
                    "R_A_ci95_multiplicity_adjusted": [float(x) for x in agg_risk["A_expanded"]["ci95_multiplicity_adjusted"][di, ni, d_idx]],
                    "R_B_ci95_multiplicity_adjusted": [float(x) for x in agg_risk["B_expanded"]["ci95_multiplicity_adjusted"][di, ni, d_idx]],
                    "A_additive_norm_mean": float(np.mean(norm_add["A_expanded"][di, ni, d_idx])),
                    "A_interaction_norm_mean": float(np.mean(norm_int["A_expanded"][di, ni, d_idx])),
                    "B_additive_norm_mean": float(np.mean(norm_add["B_expanded"][di, ni, d_idx])),
                    "B_interaction_norm_mean": float(np.mean(norm_int["B_expanded"][di, ni, d_idx])),
                    "A_effective_df_mean": float(np.mean(eff_df_arr["A_expanded"][di, ni, d_idx])),
                    "B_effective_df_mean": float(np.mean(eff_df_arr["B_expanded"][di, ni, d_idx])),
                    "A_expanded_lambda_counts": _lambda_dict_counts(lambda_A_exp[di, ni, d_idx], r.LAM_GRID_EXPANDED),
                    "B_expanded_lambda_counts": _lambda_dict_counts(lambda_B_exp[di, ni, d_idx], r.LAM_GRID_EXPANDED),
                })
                primary_conditions.append(row_p)
                sd = agg_diff["secondary"]
                row_s = dict(base)
                row_s.update({
                    "R_A_expanded_mean_nats": float(agg_risk["A_expanded"]["mean"][di, ni, d_idx]),
                    "R_C_separate_mean_nats": float(agg_risk["C_separate"]["mean"][di, ni, d_idx]),
                    "D_A_minus_C_mean_nats": float(sd["mean"][di, ni, d_idx]),
                    "D_se_total": float(sd["se_total"][di, ni, d_idx]),
                    "D_se_eval": float(sd["se_eval"][di, ni, d_idx]),
                    "D_se_train": float(sd["se_train"][di, ni, d_idx]),
                    "D_ci95_unadjusted": [float(x) for x in sd["ci95_unadjusted"][di, ni, d_idx]],
                    "D_ci95_multiplicity_adjusted": [float(x) for x in sd["ci95_multiplicity_adjusted"][di, ni, d_idx]],
                    "R_A_ci95_multiplicity_adjusted": [float(x) for x in agg_risk["A_expanded"]["ci95_multiplicity_adjusted"][di, ni, d_idx]],
                    "R_C_ci95_multiplicity_adjusted": [float(x) for x in agg_risk["C_separate"]["ci95_multiplicity_adjusted"][di, ni, d_idx]],
                    "C_additive_norm_mean": float(np.mean(norm_add["C_separate"][di, ni, d_idx])),
                    "C_interaction_norm_mean": float(np.mean(norm_int["C_separate"][di, ni, d_idx])),
                    "C_effective_df_mean": float(np.mean(eff_df_arr["C_separate"][di, ni, d_idx])),
                    "C_selected_lambda_add_counts": _lambda_dict_counts(lambda_C_add[di, ni, d_idx], r.LAM_GRID_EXPANDED),
                    "C_selected_lambda_int_counts": _lambda_dict_counts(lambda_C_int[di, ni, d_idx], r.LAM_GRID_EXPANDED, include_inf=True),
                    "C_infinity_fraction": float(np.mean(np.isinf(lambda_C_int[di, ni, d_idx]))),
                    "C_diagonal_fraction": float(np.mean((~np.isinf(lambda_C_int[di, ni, d_idx])) & (lambda_C_int[di, ni, d_idx] == lambda_C_add[di, ni, d_idx]))),
                    "selection_induced_excess_risk_condition_fraction": float(np.mean(diff_mean["secondary"][di, ni, d_idx] < 0.0)),
                })
                secondary_conditions.append(row_s)
                rd = agg_diff["reference"]
                row_r = dict(base)
                row_r.update({
                    "R_A_reference_mean_nats": float(agg_risk["A_reference"]["mean"][di, ni, d_idx]),
                    "R_B_reference_mean_nats": float(agg_risk["B_reference"]["mean"][di, ni, d_idx]),
                    "D_A_minus_B_mean_nats": float(rd["mean"][di, ni, d_idx]),
                    "D_se_total": float(rd["se_total"][di, ni, d_idx]),
                    "D_se_eval": float(rd["se_eval"][di, ni, d_idx]),
                    "D_se_train": float(rd["se_train"][di, ni, d_idx]),
                    "D_ci95_unadjusted": [float(x) for x in rd["ci95_unadjusted"][di, ni, d_idx]],
                    "D_ci95_multiplicity_adjusted": [float(x) for x in rd["ci95_multiplicity_adjusted"][di, ni, d_idx]],
                    "A_additive_norm_mean": float(np.mean(norm_add["A_reference"][di, ni, d_idx])),
                    "B_additive_norm_mean": float(np.mean(norm_add["B_reference"][di, ni, d_idx])),
                    "B_interaction_norm_mean": float(np.mean(norm_int["B_reference"][di, ni, d_idx])),
                    "A_reference_lambda_counts": _lambda_dict_counts(lambda_A_ref[di, ni, d_idx], r.LAM_GRID_REFERENCE),
                    "B_reference_lambda_counts": _lambda_dict_counts(lambda_B_ref[di, ni, d_idx], r.LAM_GRID_REFERENCE),
                })
                reference_conditions.append(row_r)

    # Reversal matrices / qualification / classification.
    level_mean = {"primary": {}, "secondary": {}, "reference": {}}
    level_ci = {"primary": {}, "secondary": {}, "reference": {}}
    for fam in ("primary", "secondary", "reference"):
        for dn in r.DIST_NAMES:
            di = r.DIST_NAMES.index(dn)
            level_mean[fam][dn] = agg_diff[fam]["mean"][di]
            level_ci[fam][dn] = agg_diff[fam]["ci95_multiplicity_adjusted"][di]
    qual = {}
    for fam in ("primary", "secondary", "reference"):
        qual[fam] = {
            "with_magnitude": _qualifying_reversals(level_mean[fam], level_ci[fam], rev_agg[fam]["mean"], rev_agg[fam]["ci95_multiplicity_adjusted"], True),
            "significant_no_magnitude": _qualifying_reversals(level_mean[fam], level_ci[fam], rev_agg[fam]["mean"], rev_agg[fam]["ci95_multiplicity_adjusted"], False),
        }
    dists_with = {fam: [dn for dn in r.INTERACTION_GENERATING if qual[fam]["with_magnitude"][dn]["qualifying_pairs_count"] > 0] for fam in ("primary", "secondary", "reference")}
    dists_nomag = {fam: [dn for dn in r.INTERACTION_GENERATING if qual[fam]["significant_no_magnitude"][dn]["qualifying_pairs_count"] > 0] for fam in ("primary", "secondary", "reference")}
    P = bool(len(dists_with["primary"]) >= 2)
    S = bool(len(dists_with["secondary"]) >= 2)
    Rref = bool(len(dists_with["reference"]) >= 2)
    if P and S:
        overall = "ROBUST_TO_SEPARATE_REGULARIZATION"
    elif P and not S:
        overall = "REGULARIZATION_DEPENDENT"
    elif (not P) and S:
        overall = "INCONCLUSIVE"
    elif (not P) and (not S) and Rref:
        overall = "REGULARIZATION_DEPENDENT"
    else:
        overall = "INCONCLUSIVE"
    classification = {
        "P_primary_expanded_shared_reversal_met": P,
        "S_secondary_separate_reversal_met": S,
        "R_reference_original_grid_reversal_met_on_fresh_draws": Rref,
        "primary_independent_label": "ROBUST_TO_EXPANDED_SHARED_REGULARIZATION" if P else "NOT_ROBUST_TO_EXPANDED_SHARED_REGULARIZATION",
        "secondary_independent_label": "ROBUST_TO_SEPARATE_REGULARIZATION" if S else "NOT_ROBUST_TO_SEPARATE_REGULARIZATION",
        "reference_label": "REFERENCE_REVERSAL_REPLICATED" if Rref else "REFERENCE_REVERSAL_NOT_REPLICATED",
        "overall_classification": overall,
        "qualifying_distributions_with_magnitude": dists_with,
        "qualifying_distributions_significant_no_magnitude": dists_nomag,
        "qualifying_pairs_with_magnitude": qual,
        "rule_applied": cfg["task2_prospective_experiment"]["classification_rules_fixed_before_outcomes"]["overall_classification"],
        "selection_induced_excess_risk_summary": {
            "definition": "D_A_minus_C < 0 means separately regularized C has higher risk than expanded additive A (selection-induced finite-sample excess risk because C contains A as lambda_int=infinity fallback).",
            "fraction_draws_D_A_minus_C_negative_overall": float(np.mean(diff_mean["secondary"] < 0.0)),
            "condition_count_mean_D_A_minus_C_negative": int(sum(1 for row in secondary_conditions if row["D_A_minus_C_mean_nats"] < 0.0)),
            "condition_count_mean_D_A_minus_C_positive": int(sum(1 for row in secondary_conditions if row["D_A_minus_C_mean_nats"] > 0.0)),
            "C_infinity_selection_fraction": float(lambda_summary["C_infinity_fallback_fraction"]),
            "C_infinity_selection_fraction_at_d32": float(lambda_summary["by_dimension"]["C_infinity_fraction"]["32"]),
            "C_infinity_selection_fraction_at_d1": float(lambda_summary["by_dimension"]["C_infinity_fraction"]["1"]),
            "note": "C contains A and B; disappearance via additive fallback/separate interaction shrinkage is not an implementation failure. Negative D_AC is selection-induced excess risk; positive D_AC means C improves on A.",
        },
    }

    # Reversal matrix rows.
    reversal_matrix = []
    for dn in r.DIST_NAMES:
        di = r.DIST_NAMES.index(dn)
        for ni, n in enumerate(r.N_SIZES):
            for hi, dh in enumerate(r.DIMS[1:]):
                row = {"distribution": dn, "n": int(n), "d_low": int(r.DIMS[0]), "d_high": int(dh)}
                for fam, key in (("primary", "D_AB_expanded"), ("secondary", "D_AC_separate"), ("reference", "D_AB_reference")):
                    ad = agg_diff[fam]
                    row[fam] = {
                        "advantage_low_nats": float(ad["mean"][di, ni, 0]),
                        "ci95_adjusted_low": [float(x) for x in ad["ci95_multiplicity_adjusted"][di, ni, 0]],
                        "advantage_high_nats": float(ad["mean"][di, ni, hi + 1]),
                        "ci95_adjusted_high": [float(x) for x in ad["ci95_multiplicity_adjusted"][di, ni, hi + 1]],
                        "reversal_contrast_nats": float(rev_agg[fam]["mean"][di, ni, hi]),
                        "reversal_se_total": float(rev_agg[fam]["se_total"][di, ni, hi]),
                        "reversal_ci95_adjusted": [float(x) for x in rev_agg[fam]["ci95_multiplicity_adjusted"][di, ni, hi]],
                    }
                reversal_matrix.append(row)

    # Rotation summary.
    rot_summary_by_cell = []
    rot_all_pass = True
    max_rot_eta = max_rot_risk = max_rot_norm = max_rot_add = max_rot_int = 0.0
    rot_lambda_mismatch_total = 0
    for ci, cell in enumerate(rot_cells):
        recs_cell = [x for x in rot_metrics_records if x["cell_index"] == ci]
        if len(recs_cell) != R * len(models):
            raise RuntimeError(f"Rotation coverage mismatch cell {ci}: {len(recs_cell)}")
        cell_metrics = {}
        for mname in models:
            sub = [x for x in recs_cell if x["model"] == mname]
            if len(sub) != R:
                raise RuntimeError(f"Rotation model coverage mismatch cell {ci} {mname}")
            em = max(x["eta_max_abs_diff"] for x in sub); rm = max(x["risk_abs_diff"] for x in sub)
            nm = max(x["coef_norm_abs_diff"] for x in sub); am = max(x["additive_norm_abs_diff"] for x in sub)
            im = max(x["interaction_norm_abs_diff"] for x in sub); lm = sum(int(x["lambda_mismatch_count"]) for x in sub)
            cell_metrics[mname] = {"eta_max_abs_diff": em, "risk_max_abs_diff": rm, "coef_norm_max_abs_diff": nm,
                                   "additive_norm_max_abs_diff": am, "interaction_norm_max_abs_diff": im, "lambda_mismatch_count": int(lm)}
            max_rot_eta = max(max_rot_eta, em); max_rot_risk = max(max_rot_risk, rm); max_rot_norm = max(max_rot_norm, nm)
            max_rot_add = max(max_rot_add, am); max_rot_int = max(max_rot_int, im); rot_lambda_mismatch_total += lm
            if not (em <= 1e-4 and rm <= 1e-6 and nm <= 1e-4 and am <= 1e-4 and im <= 1e-4 and lm == 0):
                rot_all_pass = False
        rot_summary_by_cell.append({"cell": cell, "draws": R, "metrics": cell_metrics})
    rotation_summary = {
        "subset_cells": rot_cells,
        "models_checked": list(models),
        "tolerances": {"eta_max_abs_diff": 1e-4, "risk_max_abs_diff": 1e-6, "coef_norm_max_abs_diff": 1e-4,
                       "additive_norm_max_abs_diff": 1e-4, "interaction_norm_max_abs_diff": 1e-4, "lambda_mismatch_count": 0},
        "max_eta_abs_diff": max_rot_eta, "max_risk_abs_diff": max_rot_risk, "max_coef_norm_abs_diff": max_rot_norm,
        "max_additive_norm_abs_diff": max_rot_add, "max_interaction_norm_abs_diff": max_rot_int,
        "lambda_mismatch_count_total": int(rot_lambda_mismatch_total),
        "all_checks_passed": bool(rot_all_pass), "by_cell": rot_summary_by_cell,
    }

    # Norms/effective-df summaries.
    aux_summary = {
        "coefficient_norms": {
            m: {
                "additive_norm_mean": float(np.mean(norm_add[m])),
                "additive_norm_median": float(np.median(norm_add[m])),
                "interaction_norm_mean": float(np.mean(norm_int[m])),
                "interaction_norm_median": float(np.median(norm_int[m])),
                "by_dimension_additive_mean": {str(d): float(np.mean(norm_add[m][:, :, di, :])) for di, d in enumerate(r.DIMS)},
                "by_dimension_interaction_mean": {str(d): float(np.mean(norm_int[m][:, :, di, :])) for di, d in enumerate(r.DIMS)},
            } for m in models
        },
        "effective_df": {
            m: {
                "mean": float(np.mean(eff_df_arr[m])),
                "median": float(np.median(eff_df_arr[m])),
                "min": float(np.min(eff_df_arr[m])),
                "max": float(np.max(eff_df_arr[m])),
                "by_dimension_mean": {str(d): float(np.mean(eff_df_arr[m][:, :, di, :])) for di, d in enumerate(r.DIMS)},
                "by_n_mean": {str(n): float(np.mean(eff_df_arr[m][:, ni, :, :])) for ni, n in enumerate(r.N_SIZES)},
            } for m in ("A_expanded", "B_expanded", "C_separate")
        },
        "note": "Effective df = trace(G (G+Lambda)^-1) with unpenalized intercept on selected full-training models; coefficient norms are L2 norms of additive [Z1,Z2] and interaction vec(Z1 outer Z2) blocks.",
    }

    # Evaluation precision summary.
    eval_precision = {
        "n_eval_per_draw": int(r.N_EVAL),
        "primary_D": {"mean_se_eval_component": float(np.mean(agg_diff["primary"]["se_eval"])),
                      "max_se_eval_component": float(np.max(agg_diff["primary"]["se_eval"])),
                      "mean_draw_eval_se": float(np.mean(np.sqrt(diff_var["primary"] / r.N_EVAL))),
                      "max_draw_eval_se": float(np.max(np.sqrt(diff_var["primary"] / r.N_EVAL)))},
        "secondary_D": {"mean_se_eval_component": float(np.mean(agg_diff["secondary"]["se_eval"])),
                        "max_se_eval_component": float(np.max(agg_diff["secondary"]["se_eval"])),
                        "mean_draw_eval_se": float(np.mean(np.sqrt(diff_var["secondary"] / r.N_EVAL))),
                        "max_draw_eval_se": float(np.max(np.sqrt(diff_var["secondary"] / r.N_EVAL)))},
        "reference_D": {"mean_se_eval_component": float(np.mean(agg_diff["reference"]["se_eval"])),
                        "max_se_eval_component": float(np.max(agg_diff["reference"]["se_eval"])),
                        "mean_draw_eval_se": float(np.mean(np.sqrt(diff_var["reference"] / r.N_EVAL))),
                        "max_draw_eval_se": float(np.max(np.sqrt(diff_var["reference"] / r.N_EVAL)))},
        "note": "SE_total combines training-draw and evaluation MC components per frozen formula; evaluation MC components reported separately.",
    }

    # Timing summary.
    process_self_cpu = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    timing_summary = {
        "shared_data_generation_cpu_s": float(shared_data_gen_cpu_s),
        "shared_data_generation_wall_s": float(shared_data_gen_wall_s),
        "main_grid_phases_cpu_s": {p: float(np.sum(timing_cpu[p])) for p in phase_names},
        "main_grid_total_cpu_s": float(sum(np.sum(timing_cpu[p]) for p in phase_names)),
        "rotation_subset_cpu_s": float(rot_timing_cpu_s),
        "rotation_subset_wall_s": float(rot_timing_wall_s),
        "by_dimension_cpu_s": {str(d): float(sum(np.sum(timing_cpu[p][:, :, di]) for p in phase_names)) for di, d in enumerate(r.DIMS)},
        "by_n_cpu_s": {str(n): float(sum(np.sum(timing_cpu[p][:, ni, :]) for p in phase_names)) for ni, n in enumerate(r.N_SIZES)},
        "by_distribution_cpu_s": {dn: float(sum(np.sum(timing_cpu[p][di, :, :]) for p in phase_names)) for di, dn in enumerate(r.DIST_NAMES)},
        "process_self_cpu_s": process_self_cpu,
        "wall_s": float(time.time() - t_start),
        "gpu_hours": 0.0,
    }

    # Save private arrays/results and public-safe receipt.
    stage_exp = stage / "experiment_v1"
    stage_exp.mkdir(parents=True, exist_ok=True)
    npz_path = stage_exp / "prospective_arrays_private_v1.npz"
    json_path = stage_exp / "prospective_results_private_v1.json"
    fb_path = stage_exp / "solver_fallback_records_private_v1.json"
    if npz_path.exists() or json_path.exists() or public_receipt.exists() or fb_path.exists():
        raise FileExistsError("Refusing to overwrite existing experiment outputs")
    save_kwargs: dict[str, Any] = {
        "lambda_A_exp": lambda_A_exp, "lambda_B_exp": lambda_B_exp,
        "lambda_C_add": lambda_C_add, "lambda_C_int": lambda_C_int,
        "lambda_A_ref": lambda_A_ref, "lambda_B_ref": lambda_B_ref,
        "cv_nll_A_exp": cv_nll_A_exp, "cv_nll_B_exp": cv_nll_B_exp,
        "cv_nll_A_ref": cv_nll_A_ref, "cv_nll_B_ref": cv_nll_B_ref,
        "cv_nll_C": cv_nll_C,
        "draw_hash_arr": draw_hash_arr.astype("U64"), "eval_hash_arr": eval_hash_arr.astype("U64"),
    }
    for m in models:
        save_kwargs[f"risk_mean_{m}"] = risk_mean[m]
        save_kwargs[f"risk_var_{m}"] = risk_var[m]
        save_kwargs[f"norm_add_{m}"] = norm_add[m]
        save_kwargs[f"norm_int_{m}"] = norm_int[m]
    for fam in ("primary", "secondary", "reference"):
        save_kwargs[f"diff_mean_{fam}"] = diff_mean[fam]
        save_kwargs[f"diff_var_{fam}"] = diff_var[fam]
        save_kwargs[f"rev_mean_{fam}"] = rev_mean[fam]
        save_kwargs[f"rev_var_{fam}"] = rev_var[fam]
    for m in ("A_expanded", "B_expanded", "C_separate"):
        save_kwargs[f"eff_df_{m}"] = eff_df_arr[m]
    np.savez_compressed(npz_path, **save_kwargs)
    npz_sha = r.sha256_file(npz_path)
    r.write_json(fb_path, {"schema_version": "paper_a_a2s3r_solver_fallback_records_private_v1", "records": fallback_records})
    fb_sha = r.sha256_file(fb_path)

    results = {
        "schema_version": "paper_a_a2s3r_experiment_results_v1",
        "status": "A2S3R_TASK2_EXPERIMENT_COMPLETED_PENDING_INDEPENDENT_REPLAY",
        "date": "2026-12-21",
        "synthetic_only": True,
        "starting_head": r.EXPECTED_START_HEAD,
        "scope_preflight_sha256": r.EXPECTED_SCOPE_SHA,
        "frozen_config_sha256": r.sha256_file(cfg_path),
        "frozen_config_canonical_sha256": freeze["config_canonical_sha256"],
        "protocol_freeze_receipt_sha256": r.sha256_file(freeze_path),
        "task1_verification_receipt_sha256": r.sha256_file(task1_path),
        "runtime_pilot_receipt_sha256": r.sha256_file(pilot_path),
        "historical_status_preserved": {
            "gate_i": "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET", "gate_d_scientifically_established": False,
            "a2l_final_classification": "NOT_QUALIFIED", "a2m_classification": "PARTIALLY_READY",
            "a2h_classification": "PARTIALLY_READY", "a2s1_status": "A2_S1_COMPLETE_VERIFIED_STOP_AFTER_A2S1",
            "a2s2_status": "A2_S2_COMPLETE_VERIFIED_STOP_AFTER_A2S2", "a2s2_decision": "SCREENING_DOES_NOT_PROGRESS",
            "a2s3_status": "A2_S3_COMPLETE_VERIFIED_STOP_AFTER_A2S3",
            "a2s3_recommendation": "INFORMATION_PRESERVING_REPRESENTATION_REVERSAL_ESTABLISHED",
            "preserved_receipt_hashes": {k: v for k, v in historical.items() if "A2S3_" in k},
        },
        "design_summary": {
            "distributions": list(r.DIST_NAMES), "n_sizes": list(r.N_SIZES), "dimensions": list(r.DIMS),
            "replicates_per_condition": R, "total_draws": int(R * n_dist * n_n * n_d), "n_eval_per_draw": int(r.N_EVAL),
            "expanded_lambda_grid": list(r.LAM_GRID_EXPANDED), "reference_lambda_grid": list(r.LAM_GRID_REFERENCE),
            "c_lambda_int_grid_including_inf": list(r.LAM_GRID_EXPANDED) + ["inf"],
            "c_candidates": len(r.C_CANDIDATE_PAIRS),
            "three_comparison_families": {
                "primary_expanded_A_vs_B": "D = R_A_expanded - R_B_expanded; positive favors bilinear B",
                "secondary_A_vs_C": "D = R_A_expanded - R_C_separate; positive favors C; C contains A via lambda_int=infinity and B via equal penalties",
                "reference_original_A2S3_A_vs_B": "D = R_A_reference - R_B_reference using original grid {0.1,1,10,100} on same fresh draws",
            },
            "multiplicity_M_per_family": r.MULTIPLICITY_M, "z_multiplicity_adjusted": z_multi,
            "parameter_counts_by_d": {str(d): r.parameter_counts(int(d)) for d in r.DIMS},
            "rotated_subset_cells": rot_cells,
            "training_only_cv_identical_folds_across_candidates": True,
            "no_evaluation_informed_tuning_or_condition_selection": True,
        },
        "primary_expanded_A_vs_B_results": {
            "conditions": primary_conditions,
            "D_level_mean_nats_by_dist_n_d": r.json_safe(agg_diff["primary"]["mean"]),
            "D_level_se_total_by_dist_n_d": r.json_safe(agg_diff["primary"]["se_total"]),
            "D_level_ci95_multiplicity_adjusted_by_dist_n_d": r.json_safe(agg_diff["primary"]["ci95_multiplicity_adjusted"]),
            "R_A_mean_by_dist_n_d": r.json_safe(agg_risk["A_expanded"]["mean"]),
            "R_B_mean_by_dist_n_d": r.json_safe(agg_risk["B_expanded"]["mean"]),
            "D_se_eval_by_dist_n_d": r.json_safe(agg_diff["primary"]["se_eval"]),
            "D_se_train_by_dist_n_d": r.json_safe(agg_diff["primary"]["se_train"]),
        },
        "secondary_A_vs_C_results": {
            "conditions": secondary_conditions,
            "D_level_mean_nats_by_dist_n_d": r.json_safe(agg_diff["secondary"]["mean"]),
            "D_level_se_total_by_dist_n_d": r.json_safe(agg_diff["secondary"]["se_total"]),
            "D_level_ci95_multiplicity_adjusted_by_dist_n_d": r.json_safe(agg_diff["secondary"]["ci95_multiplicity_adjusted"]),
            "R_A_mean_by_dist_n_d": r.json_safe(agg_risk["A_expanded"]["mean"]),
            "R_C_mean_by_dist_n_d": r.json_safe(agg_risk["C_separate"]["mean"]),
            "D_se_eval_by_dist_n_d": r.json_safe(agg_diff["secondary"]["se_eval"]),
            "D_se_train_by_dist_n_d": r.json_safe(agg_diff["secondary"]["se_train"]),
        },
        "reference_original_A2S3_A_vs_B_results": {
            "conditions": reference_conditions,
            "D_level_mean_nats_by_dist_n_d": r.json_safe(agg_diff["reference"]["mean"]),
            "D_level_se_total_by_dist_n_d": r.json_safe(agg_diff["reference"]["se_total"]),
            "D_level_ci95_multiplicity_adjusted_by_dist_n_d": r.json_safe(agg_diff["reference"]["ci95_multiplicity_adjusted"]),
            "R_A_reference_mean_by_dist_n_d": r.json_safe(agg_risk["A_reference"]["mean"]),
            "R_B_reference_mean_by_dist_n_d": r.json_safe(agg_risk["B_reference"]["mean"]),
            "D_se_eval_by_dist_n_d": r.json_safe(agg_diff["reference"]["se_eval"]),
            "D_se_train_by_dist_n_d": r.json_safe(agg_diff["reference"]["se_train"]),
        },
        "reversal_matrix": reversal_matrix,
        "tuning_and_boundary_summary": lambda_summary,
        "residual_boundary_truncation_assessment": boundary_assessment,
        "coefficient_norm_and_effective_df_summary": aux_summary,
        "optimization_diagnostics": diagnostics,
        "rotation_invariance_summary": rotation_summary,
        "evaluation_precision_summary": eval_precision,
        "timing_summary": timing_summary,
        "classification_and_decision": classification,
        "private_results_arrays_sha256": npz_sha,
        "private_solver_fallback_records_sha256": fb_sha,
        "private_results_arrays_relative_name": "experiment_v1/prospective_arrays_private_v1.npz",
        "private_solver_fallback_records_relative_name": "experiment_v1/solver_fallback_records_private_v1.json",
        "stop_boundary": "STOP after A2-S3R; no A2-S4, real data, checkpoints, packages, GPU training, LSMI, confirmation, selector development or historical protocol modification.",
    }
    r.write_json(json_path, results)
    json_sha = r.sha256_file(json_path)
    public = dict(results)
    public["schema_version"] = "paper_a_a2s3r_experiment_results_receipt_v1"
    public["private_results_json_sha256"] = json_sha
    public["private_results_arrays_sha256"] = npz_sha
    public["private_solver_fallback_records_sha256"] = fb_sha
    public.pop("private_results_arrays_relative_name", None)
    public.pop("private_solver_fallback_records_relative_name", None)
    r.write_json(public_receipt, public)
    r.write_versioned_log(stage / "logs_v1", "a2s3r_experiment_formal_run", json.dumps({
        "status": public["status"],
        "classification": overall,
        "P": P, "S": S, "R": Rref,
        "rotation_all_pass": rot_all_pass,
        "total_fits_main": diagnostics["n_fits_total_main"],
        "total_fits_rotation": rot_fit_count,
        "main_grid_total_cpu_s": timing_summary["main_grid_total_cpu_s"],
        "rotation_subset_cpu_s": timing_summary["rotation_subset_cpu_s"],
        "wall_s": timing_summary["wall_s"],
        "public_receipt_sha256": r.sha256_file(public_receipt),
        "private_json_sha256": json_sha, "private_npz_sha256": npz_sha,
        "solver_fallback_summary": solver_fallback_summary,
    }, indent=2))
    return public


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=r.STAGE_ROOT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=r.PUBLIC_RECEIPT_DIR / "A2S3R_EXPERIMENT_RESULTS_RECEIPT.json")
    args = parser.parse_args()
    try:
        out = run(args.stage_root, args.public_receipt)
        print(json.dumps({
            "status": out["status"],
            "classification": out["classification_and_decision"]["overall_classification"],
            "P": out["classification_and_decision"]["P_primary_expanded_shared_reversal_met"],
            "S": out["classification_and_decision"]["S_secondary_separate_reversal_met"],
            "R": out["classification_and_decision"]["R_reference_original_grid_reversal_met_on_fresh_draws"],
            "rotation_all_pass": out["rotation_invariance_summary"]["all_checks_passed"],
            "timing": out["timing_summary"],
            "receipt_sha256": r.sha256_file(args.public_receipt),
        }, indent=2))
    except Exception:
        log = r.write_versioned_log(args.stage_root / "logs_v1", "a2s3r_experiment_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": log.name}))
        raise


if __name__ == "__main__":
    main()
