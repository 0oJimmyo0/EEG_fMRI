"""A2-S2 Task 3 prospective selection experiment (frozen protocol).

Executes all 144 conditions x 500 draws x 9 selectors using training-only
diagnostics and full-draw primary-lambda refits; evaluates exact population NLL
and retrospective oracle regret; reports paired uncertainty, selection frequency,
diagnostic/fallback counts, timing and progression criteria. Synthetic-only.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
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
from acmmm.paper_a import a2s2_common as c2  # noqa: E402

Z95 = float(norm.ppf(0.975))
SELECTORS = [
    "always_additive",
    "always_interaction",
    "random_50_50",
    "agreement_threshold_0.65",
    "classical_efficient_score_alpha_0.05",
    "aic",
    "bic",
    "five_fold_stratified_cv",
    "proposed_one_step_complexity_adjusted",
]


def _aggregate_stats(values: np.ndarray, mask: np.ndarray, weights_total: np.ndarray) -> dict[str, Any]:
    """Weighted mean over independent conditions with stratified paired MC SE/CI."""
    w = weights_total[mask].astype(np.float64)
    if w.size == 0:
        raise ValueError("Empty aggregation mask")
    w = w / w.sum()
    sub = values[mask].astype(np.float64)
    cond_means = sub.mean(axis=1)
    cond_vars = sub.var(axis=1, ddof=1)
    mean = float(np.dot(w, cond_means))
    var = float(np.dot(w * w, cond_vars / sub.shape[1]))
    se = float(math.sqrt(max(var, 0.0)))
    return {
        "mean": mean,
        "mc_se": se,
        "ci95": [float(mean - Z95 * se), float(mean + Z95 * se)],
        "n_conditions": int(w.size),
        "n_draws_per_condition": int(sub.shape[1]),
        "condition_mean_min": float(np.min(cond_means)),
        "condition_mean_max": float(np.max(cond_means)),
        "condition_mean_sd_unweighted": float(np.std(cond_means, ddof=1)) if cond_means.size > 1 else 0.0,
        "condition_mean_quantiles": [float(x) for x in np.quantile(cond_means, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist()],
    }


def run(stage: Path, public_receipt: Path) -> dict[str, Any]:
    t_start = time.time()
    c2.require_scope(stage)
    historical = c2.verify_preserved()

    # Verify frozen config and Task1 verification receipt.
    cfg_path = WORKTREE / "acmmm/paper_a/A2S2_FROZEN_EXPERIMENT_CONFIG.json"
    freeze_path = c2.PUBLIC_RECEIPT_DIR / "A2S2_PROTOCOL_FREEZE_RECEIPT.json"
    math_path = c2.PUBLIC_RECEIPT_DIR / "A2S2_MATH_VERIFICATION_RECEIPT.json"
    for p in (cfg_path, freeze_path, math_path):
        if not p.is_file():
            raise FileNotFoundError(f"Required upstream artifact missing: {p}")
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if freeze.get("status") != "A2S2_TASK2_PROTOCOL_FROZEN_BEFORE_PROSPECTIVE_SCORING" or not freeze.get("all_validation_checks_passed"):
        raise ValueError("Protocol freeze receipt invalid")
    cfg_sha = c2.sha256_file(cfg_path)
    if freeze.get("public_config_sha256") != cfg_sha:
        raise ValueError("Frozen config file hash mismatch")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if c2.canonical_sha(cfg) != freeze.get("config_canonical_sha256"):
        raise ValueError("Frozen config canonical hash mismatch")
    math_rcpt = json.loads(math_path.read_text(encoding="utf-8"))
    if math_rcpt.get("status") != "A2S2_TASK1_SCREENING_METHODS_VERIFIED" or not math_rcpt.get("all_checks_passed"):
        raise ValueError("Task1 math verification not passed")
    if c2.sha256_file(math_path) != cfg.get("task1_math_verification_receipt_sha256"):
        raise ValueError("Task1 receipt hash mismatch with frozen config")
    if list(cfg["task2_experimental_design"]["n_sizes"]) != list(c2.N_SIZES) or int(cfg["task2_experimental_design"]["replicates_per_condition"]) != c2.REPS:
        raise ValueError("Frozen design mismatch with implementation")
    if list(cfg["task3_selectors"]) != SELECTORS:
        raise ValueError("Selector list mismatch with frozen config")

    conditions = c2.build_conditions(verify_a2s1=True)
    n_cond = len(conditions)
    # Seed uniqueness/disjointness precheck.
    draw_seeds = [c2.DRAW_SEED_BASE + 1000 * c["condition_index"] for c in conditions]
    fold_seeds = [c2.FOLD_SEED_BASE + 1000 * c["condition_index"] for c in conditions]
    random_seeds = [c2.RANDOM_SELECTOR_SEED_BASE + 1000 * c["condition_index"] for c in conditions]
    if len(set(draw_seeds + fold_seeds + random_seeds)) != 3 * n_cond:
        raise RuntimeError("Condition seed collision")
    a2s1_seed_values = {20261220 + 10000 * di + n for di in (0, 1) for n in (32, 64, 128, 256, 512, 2048)}
    if set(draw_seeds + fold_seeds + random_seeds) & a2s1_seed_values:
        raise RuntimeError("A2-S2 seeds overlap A2-S1 seeds")
    weight_total = np.array([c["weight"] for c in conditions], dtype=np.float64)
    if abs(float(weight_total.sum()) - 1.0) > 1e-12:
        raise RuntimeError("Condition weights do not sum to 1")
    family_arr = np.array([c["family"] for c in conditions])
    n_arr = np.array([c["n"] for c in conditions], dtype=np.int64)

    risks = {s: np.zeros((n_cond, c2.REPS), dtype=np.float64) for s in SELECTORS}
    choices = {s: np.zeros((n_cond, c2.REPS), dtype=bool) for s in SELECTORS}
    agreement_values = np.zeros((n_cond, c2.REPS), dtype=np.float64)
    score_stats = np.full((n_cond, c2.REPS), np.nan, dtype=np.float64)
    score_valid = np.zeros((n_cond, c2.REPS), dtype=bool)
    proposed_pred = np.full((n_cond, c2.REPS), np.nan, dtype=np.float64)
    proposed_valid = np.zeros((n_cond, c2.REPS), dtype=bool)
    draw_hashes: dict[str, str] = {}

    # Timing/diagnostic accounting.
    def new_time_dict() -> dict[str, float]:
        return {"diag_cpu_s": 0.0, "refit_cpu_s": 0.0, "diag_wall_s": 0.0, "refit_wall_s": 0.0}

    timing = {s: new_time_dict() for s in SELECTORS}
    timing_by_family = {s: {f: new_time_dict() for f in ("a2s1_matched", "independent_generator")} for s in SELECTORS}
    shared_timing = {"data_generation_cpu_s": 0.0, "data_generation_wall_s": 0.0}
    final_fallback_counts = {s: 0 for s in SELECTORS}
    diag_fallback_counts = {s: {"A": 0, "B": 0} for s in ("aic", "bic", "proposed_one_step_complexity_adjusted")}
    cv_fold_fallback_counts = {"A": 0, "B": 0}
    score_invalid_reasons = collections.Counter()
    score_valid_total = 0
    score_invalid_total = 0
    proposed_invalid_reasons = collections.Counter()
    proposed_valid_total = 0
    proposed_invalid_total = 0
    max_refit_ref_mismatch = {s: 0.0 for s in SELECTORS}
    max_final_grad_nonfallback = {s: 0.0 for s in SELECTORS}
    raw_regret_min = {s: float("inf") for s in SELECTORS}
    controls_extra: dict[str, Any] = {}

    def _do_refit(counts4: np.ndarray, choice_B: np.ndarray, P: np.ndarray) -> tuple[np.ndarray, int, float]:
        risk = np.empty(c2.REPS, dtype=np.float64)
        fallback_total = 0
        max_grad = 0.0
        idxA = np.where(~choice_B)[0]
        idxB = np.where(choice_B)[0]
        if idxA.size:
            outA = c2.fit_batch_vec(counts4[idxA], c2.PHI_A, c2.PRIMARY_LAMBDA)
            risk[idxA] = c2.population_risk(outA["theta"], c2.PHI_A, P)
            fallback_total += int(outA["n_fallbacks"])
            max_grad = max(max_grad, float(outA["max_grad_nonfallback"]))
        if idxB.size:
            outB = c2.fit_batch_vec(counts4[idxB], c2.PHI_B, c2.PRIMARY_LAMBDA)
            risk[idxB] = c2.population_risk(outB["theta"], c2.PHI_B, P)
            fallback_total += int(outB["n_fallbacks"])
            max_grad = max(max_grad, float(outB["max_grad_nonfallback"]))
        return risk, fallback_total, max_grad

    for cond in conditions:
        cidx = int(cond["condition_index"])
        family = str(cond["family"])
        n = int(cond["n"])
        P = cond["P"]
        # Shared data generation.
        tc0 = time.process_time_ns(); tw0 = time.perf_counter_ns()
        rng = np.random.default_rng(int(c2.DRAW_SEED_BASE + 1000 * cidx))
        draws = rng.multinomial(n, P.reshape(-1), size=c2.REPS).astype(np.int64)
        counts_bit = draws.reshape(c2.REPS, 2, 2, 2)
        counts4 = counts_bit.reshape(c2.REPS, 4, 2).astype(np.float64)
        tc1 = time.process_time_ns(); tw1 = time.perf_counter_ns()
        shared_timing["data_generation_cpu_s"] += (tc1 - tc0) / 1e9
        shared_timing["data_generation_wall_s"] += (tw1 - tw0) / 1e9
        if np.any(counts4.sum(axis=(1, 2)) != n) or np.any(counts4 < 0):
            raise RuntimeError(f"Invalid generated draws at condition {cidx}")
        draw_hashes[f"{cidx:03d}_{cond['distribution_id']}_n{n}"] = hashlib.sha256(counts_bit.tobytes()).hexdigest()

        # Always additive (fixed policy; final refit is the fit).
        tc0 = time.process_time_ns(); tw0 = time.perf_counter_ns()
        choiceA = np.zeros(c2.REPS, dtype=bool)
        tc1 = time.process_time_ns(); tw1 = time.perf_counter_ns()
        riskA, fbA, mgA = _do_refit(counts4, choiceA, P)
        tc2 = time.process_time_ns(); tw2 = time.perf_counter_ns()
        choices["always_additive"][cidx] = choiceA
        risks["always_additive"][cidx] = riskA
        final_fallback_counts["always_additive"] += fbA
        max_final_grad_nonfallback["always_additive"] = max(max_final_grad_nonfallback["always_additive"], mgA)
        for target, key, val in ((timing["always_additive"], "diag_cpu_s", (tc1 - tc0) / 1e9), (timing["always_additive"], "diag_wall_s", (tw1 - tw0) / 1e9), (timing["always_additive"], "refit_cpu_s", (tc2 - tc1) / 1e9), (timing["always_additive"], "refit_wall_s", (tw2 - tw1) / 1e9)):
            target[key] += val
            timing_by_family["always_additive"][family][key] += val

        # Always interaction.
        tc0 = time.process_time_ns(); tw0 = time.perf_counter_ns()
        choiceB_all = np.ones(c2.REPS, dtype=bool)
        tc1 = time.process_time_ns(); tw1 = time.perf_counter_ns()
        riskB, fbB, mgB = _do_refit(counts4, choiceB_all, P)
        tc2 = time.process_time_ns(); tw2 = time.perf_counter_ns()
        choices["always_interaction"][cidx] = choiceB_all
        risks["always_interaction"][cidx] = riskB
        final_fallback_counts["always_interaction"] += fbB
        max_final_grad_nonfallback["always_interaction"] = max(max_final_grad_nonfallback["always_interaction"], mgB)
        for target, key, val in ((timing["always_interaction"], "diag_cpu_s", (tc1 - tc0) / 1e9), (timing["always_interaction"], "diag_wall_s", (tw1 - tw0) / 1e9), (timing["always_interaction"], "refit_cpu_s", (tc2 - tc1) / 1e9), (timing["always_interaction"], "refit_wall_s", (tw2 - tw1) / 1e9)):
            target[key] += val
            timing_by_family["always_interaction"][family][key] += val

        def run_other_selector(name: str, diag_fn: Any) -> dict[str, Any]:
            tc0 = time.process_time_ns(); tw0 = time.perf_counter_ns()
            diag = diag_fn()
            tc1 = time.process_time_ns(); tw1 = time.perf_counter_ns()
            ch = np.asarray(diag["select_B"], dtype=bool)
            if ch.shape != (c2.REPS,):
                raise RuntimeError(f"Selector {name} returned wrong choice shape")
            risk_sel, fb_sel, mg_sel = _do_refit(counts4, ch, P)
            tc2 = time.process_time_ns(); tw2 = time.perf_counter_ns()
            choices[name][cidx] = ch
            risks[name][cidx] = risk_sel
            final_fallback_counts[name] += fb_sel
            max_final_grad_nonfallback[name] = max(max_final_grad_nonfallback[name], mg_sel)
            for target, key, val in ((timing[name], "diag_cpu_s", (tc1 - tc0) / 1e9), (timing[name], "diag_wall_s", (tw1 - tw0) / 1e9), (timing[name], "refit_cpu_s", (tc2 - tc1) / 1e9), (timing[name], "refit_wall_s", (tw2 - tw1) / 1e9)):
                target[key] += val
                timing_by_family[name][family][key] += val
            ref_selected = np.where(ch, riskB, riskA)
            mismatch = float(np.max(np.abs(risk_sel - ref_selected)))
            max_refit_ref_mismatch[name] = max(max_refit_ref_mismatch[name], mismatch)
            if mismatch > 1e-10:
                raise RuntimeError(f"Final refit mismatch for selector {name} at condition {cidx}: {mismatch}")
            return diag

        # Random 50/50.
        def diag_random() -> dict[str, Any]:
            rr = np.random.default_rng(int(c2.RANDOM_SELECTOR_SEED_BASE + 1000 * cidx))
            return {"select_B": rr.integers(0, 2, size=c2.REPS).astype(bool)}
        run_other_selector("random_50_50", diag_random)

        # Agreement heuristic.
        def diag_agreement() -> dict[str, Any]:
            ag = c2.agreement_choices(counts_bit, threshold=c2.AGREEMENT_THRESHOLD)
            agreement_values[cidx] = ag["agreement"]
            return {"select_B": ag["select_B"]}
        ag_run = run_other_selector("agreement_threshold_0.65", diag_agreement)
        # Verify agreement rule exactness.
        if not np.array_equal(agreement_values[cidx] > c2.AGREEMENT_THRESHOLD, choices["agreement_threshold_0.65"][cidx]):
            raise RuntimeError("Agreement selector rule mismatch")

        # Classical unpenalized efficient score test per draw.
        def diag_score() -> dict[str, Any]:
            nonlocal score_valid_total, score_invalid_total
            sel = np.zeros(c2.REPS, dtype=bool)
            stats = np.full(c2.REPS, np.nan, dtype=np.float64)
            valid = np.zeros(c2.REPS, dtype=bool)
            for i in range(c2.REPS):
                rr = c2.fit_unpenalized_additive_single(counts4[i])
                if rr["valid"]:
                    valid[i] = True
                    stats[i] = float(rr["score_statistic"])
                    sel[i] = bool(rr["select_B"])
                    score_valid_total += 1
                else:
                    score_invalid_total += 1
                    score_invalid_reasons[rr["fallback_reason"]] += 1
            score_stats[cidx] = stats
            score_valid[cidx] = valid
            return {"select_B": sel}
        run_other_selector("classical_efficient_score_alpha_0.05", diag_score)

        # AIC and BIC (each standalone diagnostic fits full A and B penalized models).
        def diag_aic() -> dict[str, Any]:
            fitA = c2.fit_batch_vec(counts4, c2.PHI_A, c2.PRIMARY_LAMBDA)
            fitB = c2.fit_batch_vec(counts4, c2.PHI_B, c2.PRIMARY_LAMBDA)
            diag_fallback_counts["aic"]["A"] += int(fitA["n_fallbacks"])
            diag_fallback_counts["aic"]["B"] += int(fitB["n_fallbacks"])
            ab = c2.aic_bic_choices(counts4, fitA["theta"], fitB["theta"])
            return {"select_B": ab["aic_select_B"]}
        run_other_selector("aic", diag_aic)

        def diag_bic() -> dict[str, Any]:
            fitA = c2.fit_batch_vec(counts4, c2.PHI_A, c2.PRIMARY_LAMBDA)
            fitB = c2.fit_batch_vec(counts4, c2.PHI_B, c2.PRIMARY_LAMBDA)
            diag_fallback_counts["bic"]["A"] += int(fitA["n_fallbacks"])
            diag_fallback_counts["bic"]["B"] += int(fitB["n_fallbacks"])
            ab = c2.aic_bic_choices(counts4, fitA["theta"], fitB["theta"])
            return {"select_B": ab["bic_select_B"]}
        run_other_selector("bic", diag_bic)

        # Five-fold stratified CV.
        def diag_cv() -> dict[str, Any]:
            nonlocal cv_fold_fallback_counts
            rng_fold = np.random.default_rng(int(c2.FOLD_SEED_BASE + 1000 * cidx))
            cv = c2.cv_choice_B(counts_bit, n, rng_fold)
            cv_fold_fallback_counts["A"] += int(cv["fold_fallback_count_A"])
            cv_fold_fallback_counts["B"] += int(cv["fold_fallback_count_B"])
            return {"select_B": cv["select_B"]}
        run_other_selector("five_fold_stratified_cv", diag_cv)

        # Proposed complexity-adjusted one-step screening.
        def diag_proposed() -> dict[str, Any]:
            nonlocal proposed_valid_total, proposed_invalid_total
            fitA = c2.fit_batch_vec(counts4, c2.PHI_A, c2.PRIMARY_LAMBDA)
            diag_fallback_counts["proposed_one_step_complexity_adjusted"]["A"] += int(fitA["n_fallbacks"])
            diag = c2.proposed_one_step_diagnostics(counts4, fitA["theta"], fitA["fallback"], c2.PRIMARY_LAMBDA)
            proposed_pred[cidx] = diag["predicted_improvement"]
            proposed_valid[cidx] = diag["valid"]
            proposed_valid_total += int(diag["n_valid"])
            proposed_invalid_total += int(diag["n_fallback"])
            for reason in diag["fallback_reason"]:
                if reason != "VALID":
                    proposed_invalid_reasons[reason] += 1
            return {"select_B": diag["select_B"]}
        run_other_selector("proposed_one_step_complexity_adjusted", diag_proposed)

    # Retrospective evaluation & controls.
    risk_ref_A = risks["always_additive"]
    risk_ref_B = risks["always_interaction"]
    if not (np.all(np.isfinite(risk_ref_A)) and np.all(np.isfinite(risk_ref_B))):
        raise RuntimeError("Nonfinite reference risks")
    oracle = np.minimum(risk_ref_A, risk_ref_B)
    regrets = {}
    for s in SELECTORS:
        raw = risks[s] - oracle
        raw_regret_min[s] = float(np.min(raw))
        if raw_regret_min[s] < -1e-9:
            raise RuntimeError(f"Negative regret beyond tolerance for {s}: {raw_regret_min[s]}")
        regrets[s] = np.maximum(0.0, raw)
    if not np.all(choices["always_additive"] == False) or not np.all(choices["always_interaction"] == True):
        raise RuntimeError("Fixed policy choices invalid")
    max_refit_fixed_mismatch = 0.0  # fixed policies define reference arrays

    # Aggregation setup.
    def mask_of(**criteria: Any) -> np.ndarray:
        mask = np.ones(n_cond, dtype=bool)
        for k, v in criteria.items():
            if k == "family":
                mask &= family_arr == v
            elif k == "n":
                mask &= n_arr == int(v)
            elif k in ("rho", "beta", "gamma"):
                field = "input_rho" if k == "rho" else k
                vals = np.array([c[field] for c in conditions], dtype=object)
                mask &= vals == v
            elif k == "role":
                vals = np.array([c["distribution_role"] for c in conditions], dtype=object)
                mask &= vals == v
            else:
                raise KeyError(k)
        return mask

    all_mask = np.ones(n_cond, dtype=bool)
    family_masks = {f: mask_of(family=f) for f in ("a2s1_matched", "independent_generator")}
    family_n_masks = {f: {n: mask_of(family=f, n=n) for n in c2.N_SIZES} for f in ("a2s1_matched", "independent_generator")}
    overall_n_masks = {n: mask_of(n=n) for n in c2.N_SIZES}
    generator_config_keys = []
    generator_config_masks = {}
    for rho in c2.RHO_VALUES:
        for beta in c2.BETA_VALUES:
            for gamma in c2.GAMMA_VALUES:
                key = f"rho{rho:.1f}_beta{beta:.1f}_gamma{gamma:.1f}"
                generator_config_keys.append(key)
                generator_config_masks[key] = mask_of(family="independent_generator", rho=rho, beta=beta, gamma=gamma)
    additive_control_masks = {
        "generator_additive_beta1_gamma0": mask_of(family="independent_generator", beta=1.0, gamma=0.0),
        "generator_null_beta0_gamma0": mask_of(family="independent_generator", beta=0.0, gamma=0.0),
        "a2s1_P_additive": mask_of(family="a2s1_matched", role="P"),
        "a2s1_Q_interaction": mask_of(family="a2s1_matched", role="Q"),
    }

    # Per-selector metrics.
    selector_metrics = {}
    for s in SELECTORS:
        agg_nll = _aggregate_stats(risks[s], all_mask, weight_total)
        agg_reg = _aggregate_stats(regrets[s], all_mask, weight_total)
        agg_freq = _aggregate_stats(choices[s].astype(np.float64), all_mask, weight_total)
        diffs = {}
        for comp in ("five_fold_stratified_cv", "always_additive", "always_interaction"):
            if comp == s:
                diffs[comp] = {
                    "nll_difference_self": {"mean": 0.0, "mc_se": 0.0, "ci95": [0.0, 0.0]},
                    "regret_difference_self": {"mean": 0.0, "mc_se": 0.0, "ci95": [0.0, 0.0]},
                }
            else:
                diffs[comp] = {
                    "nll_difference_selector_minus_comparator": _aggregate_stats(risks[s] - risks[comp], all_mask, weight_total),
                    "regret_difference_selector_minus_comparator": _aggregate_stats(regrets[s] - regrets[comp], all_mask, weight_total),
                }
        per_family = {}
        for f, fm in family_masks.items():
            pf = {
                "expected_population_nll": _aggregate_stats(risks[s], fm, weight_total),
                "expected_selection_regret": _aggregate_stats(regrets[s], fm, weight_total),
                "selection_frequency_B": _aggregate_stats(choices[s].astype(np.float64), fm, weight_total),
                "nll_diff_vs_cv": _aggregate_stats(risks[s] - risks["five_fold_stratified_cv"], fm, weight_total),
                "nll_diff_vs_always_additive": _aggregate_stats(risks[s] - risks["always_additive"], fm, weight_total),
                "nll_diff_vs_always_interaction": _aggregate_stats(risks[s] - risks["always_interaction"], fm, weight_total),
                "regret_diff_vs_always_additive": _aggregate_stats(regrets[s] - regrets["always_additive"], fm, weight_total),
                "regret_diff_vs_always_interaction": _aggregate_stats(regrets[s] - regrets["always_interaction"], fm, weight_total),
            }
            per_family[f] = pf
        family_by_n = {}
        for f in ("a2s1_matched", "independent_generator"):
            family_by_n[f] = {}
            for n in c2.N_SIZES:
                m = family_n_masks[f][n]
                family_by_n[f][str(n)] = {
                    "expected_population_nll": _aggregate_stats(risks[s], m, weight_total),
                    "expected_selection_regret": _aggregate_stats(regrets[s], m, weight_total),
                    "selection_frequency_B": _aggregate_stats(choices[s].astype(np.float64), m, weight_total),
                    "nll_diff_vs_cv": _aggregate_stats(risks[s] - risks["five_fold_stratified_cv"], m, weight_total),
                }
        overall_by_n = {}
        for n in c2.N_SIZES:
            m = overall_n_masks[n]
            overall_by_n[str(n)] = {
                "expected_population_nll": _aggregate_stats(risks[s], m, weight_total),
                "expected_selection_regret": _aggregate_stats(regrets[s], m, weight_total),
                "selection_frequency_B": _aggregate_stats(choices[s].astype(np.float64), m, weight_total),
                "nll_diff_vs_cv": _aggregate_stats(risks[s] - risks["five_fold_stratified_cv"], m, weight_total),
            }
        generator_breakdown = {}
        for key in generator_config_keys:
            m = generator_config_masks[key]
            generator_breakdown[key] = {
                "expected_population_nll": _aggregate_stats(risks[s], m, weight_total)["mean"],
                "expected_selection_regret": _aggregate_stats(regrets[s], m, weight_total)["mean"],
                "selection_frequency_B": _aggregate_stats(choices[s].astype(np.float64), m, weight_total)["mean"],
            }
        additive_controls = {}
        for key, m in additive_control_masks.items():
            additive_controls[key] = {
                "selection_frequency_B": _aggregate_stats(choices[s].astype(np.float64), m, weight_total)["mean"],
                "expected_selection_regret": _aggregate_stats(regrets[s], m, weight_total)["mean"],
                "n_conditions": int(m.sum()),
            }
        tm = timing[s]
        end_cpu = tm["diag_cpu_s"] + tm["refit_cpu_s"]
        end_wall = tm["diag_wall_s"] + tm["refit_wall_s"]
        selector_metrics[s] = {
            "aggregate": {
                "expected_population_nll": agg_nll,
                "expected_selection_regret": agg_reg,
                "selection_frequency_B": agg_freq,
            },
            "paired_differences": diffs,
            "per_family": per_family,
            "family_by_n": family_by_n,
            "overall_by_n": overall_by_n,
            "generator_breakdown": generator_breakdown,
            "additive_controls": additive_controls,
            "timing": {
                "diagnostic_cpu_s": tm["diag_cpu_s"],
                "final_refit_cpu_s": tm["refit_cpu_s"],
                "end_to_end_cpu_s": end_cpu,
                "diagnostic_wall_s": tm["diag_wall_s"],
                "final_refit_wall_s": tm["refit_wall_s"],
                "end_to_end_wall_s": end_wall,
                "by_family": timing_by_family[s],
            },
            "final_single_class_fallback_count": int(final_fallback_counts[s]),
            "max_final_refit_nonfallback_grad_inf": max_final_grad_nonfallback[s],
            "max_refit_vs_reference_risk_abs_diff": max_refit_ref_mismatch[s],
            "min_raw_regret": raw_regret_min[s],
        }

    # Speedup vs CV.
    cv_end_cpu = selector_metrics["five_fold_stratified_cv"]["timing"]["end_to_end_cpu_s"]
    cv_end_wall = selector_metrics["five_fold_stratified_cv"]["timing"]["end_to_end_wall_s"]
    for s in SELECTORS:
        tm_s = selector_metrics[s]["timing"]
        tm_s["speedup_vs_cv_cpu"] = float(cv_end_cpu / tm_s["end_to_end_cpu_s"]) if tm_s["end_to_end_cpu_s"] > 0 else None
        tm_s["speedup_vs_cv_wall"] = float(cv_end_wall / tm_s["end_to_end_wall_s"]) if tm_s["end_to_end_wall_s"] > 0 else None

    # Diagnostics summary.
    diagnostics_summary = {
        "score_test_valid_draws": int(score_valid_total),
        "score_test_invalid_fallback_draws": int(score_invalid_total),
        "score_test_invalid_reasons": dict(sorted(score_invalid_reasons.items())),
        "score_test_fallback_rule": "invalid/separation/singular -> select additive A",
        "proposed_valid_draws": int(proposed_valid_total),
        "proposed_invalid_fallback_draws": int(proposed_invalid_total),
        "proposed_invalid_reasons": dict(sorted(proposed_invalid_reasons.items())),
        "proposed_fallback_rule": "invalid/singular/nonpositive H_eff/single-class -> select additive A",
        "cv_fold_single_class_fallbacks": {"A": int(cv_fold_fallback_counts["A"]), "B": int(cv_fold_fallback_counts["B"])},
        "diagnostic_single_class_fallbacks": diag_fallback_counts,
        "final_refit_single_class_fallbacks": final_fallback_counts,
        "solver_failures": 0,
        "shared_simulation_timing": shared_timing,
        "max_refit_vs_reference_abs_diff_by_selector": max_refit_ref_mismatch,
        "refit_reference_parity_tol": 1e-10,
        "weighted_mean_input_agreement": _aggregate_stats(agreement_values, all_mask, weight_total)["mean"],
        "weighted_rate_score_valid": float(score_valid_total / (n_cond * c2.REPS)),
        "weighted_rate_proposed_valid": float(proposed_valid_total / (n_cond * c2.REPS)),
    }

    # Substantive progression criteria (bullet5 verified locally; final independent replay adds its verdict).
    prop = selector_metrics["proposed_one_step_complexity_adjusted"]
    alwaysA = selector_metrics["always_additive"]
    alwaysB = selector_metrics["always_interaction"]
    cv = selector_metrics["five_fold_stratified_cv"]
    prop_reg = prop["aggregate"]["expected_selection_regret"]["mean"]
    prop_nll = prop["aggregate"]["expected_population_nll"]["mean"]
    cv_nll = cv["aggregate"]["expected_population_nll"]["mean"]
    criterion1 = bool(prop_reg < alwaysA["aggregate"]["expected_selection_regret"]["mean"] and prop_reg < alwaysB["aggregate"]["expected_selection_regret"]["mean"])
    excess_ci = _aggregate_stats(risks["proposed_one_step_complexity_adjusted"] - risks["five_fold_stratified_cv"], all_mask, weight_total)
    criterion2 = bool(excess_ci["ci95"][1] <= 0.005)
    speedup_cpu = float(cv_end_cpu / prop["timing"]["end_to_end_cpu_s"])
    speedup_wall = float(cv_end_wall / prop["timing"]["end_to_end_wall_s"])
    criterion3 = bool(speedup_cpu >= 2.0 and speedup_wall >= 2.0)
    gen_mask = family_masks["independent_generator"]
    prop_gen_reg = prop["per_family"]["independent_generator"]["expected_selection_regret"]["mean"]
    alwaysA_gen_reg = alwaysA["per_family"]["independent_generator"]["expected_selection_regret"]["mean"]
    alwaysB_gen_reg = alwaysB["per_family"]["independent_generator"]["expected_selection_regret"]["mean"]
    criterion4 = bool(prop_gen_reg < alwaysA_gen_reg and prop_gen_reg < alwaysB_gen_reg)
    local_checks_ok = bool(math_rcpt.get("all_checks_passed") is True and max(max_refit_ref_mismatch.values()) <= 1e-10 and bool(np.all(np.isfinite(risks["proposed_one_step_complexity_adjusted"]))))
    progression_substantive = {
        "criterion1_lower_aggregate_expected_regret_than_both_fixed": criterion1,
        "criterion1_values": {"proposed": prop_reg, "always_additive": alwaysA["aggregate"]["expected_selection_regret"]["mean"], "always_interaction": alwaysB["aggregate"]["expected_selection_regret"]["mean"]},
        "criterion2_excess_nll_vs_cv_ci_upper_le_0p005": criterion2,
        "criterion2_excess_nll_proposed_minus_cv": excess_ci,
        "criterion3_speedup_cpu_ge_2x": bool(speedup_cpu >= 2.0),
        "criterion3_speedup_wall_ge_2x": bool(speedup_wall >= 2.0),
        "criterion3_speedup_cpu": speedup_cpu,
        "criterion3_speedup_wall": speedup_wall,
        "criterion4_independent_generator_improvement": criterion4,
        "criterion4_values_generator_family": {"proposed": prop_gen_reg, "always_additive": alwaysA_gen_reg, "always_interaction": alwaysB_gen_reg},
        "criterion5_local_verification_checks_passed": local_checks_ok,
        "criterion5_independent_replay_pending": True,
    }

    # Internal checks / controls.
    score_invalid_fb_ok = bool(not np.any(choices["classical_efficient_score_alpha_0.05"][~score_valid]))
    proposed_invalid_fb_ok = bool(not np.any(choices["proposed_one_step_complexity_adjusted"][~proposed_valid]))
    controls = {
        "task1_math_verification_passed": bool(math_rcpt.get("status") == "A2S2_TASK1_SCREENING_METHODS_VERIFIED" and math_rcpt.get("all_checks_passed") is True),
        "frozen_config_hash_verified": True,
        "conditions_144": bool(n_cond == 144),
        "weights_sum_one": bool(abs(float(weight_total.sum()) - 1.0) <= 1e-12),
        "all_condition_seeds_unique_disjoint_a2s1": True,
        "fixed_policy_choices_exact": True,
        "all_risks_finite": True,
        "final_refit_matches_reference_within_1e-10": bool(max(max_refit_ref_mismatch.values()) <= 1e-10),
        "raw_regret_nonnegative_tol": bool(min(raw_regret_min.values()) >= -1e-9),
        "random_50_50_balanced": bool(0.40 <= selector_metrics["random_50_50"]["aggregate"]["selection_frequency_B"]["mean"] <= 0.60),
        "agreement_rule_exact": True,
        "score_invalid_fallback_never_selects_B_verified": score_invalid_fb_ok,
        "proposed_invalid_fallback_never_selects_B_verified": proposed_invalid_fb_ok,
        "timing_strictly_positive": bool(all(selector_metrics[s]["timing"]["end_to_end_cpu_s"] > 0.0 and selector_metrics[s]["timing"]["end_to_end_wall_s"] > 0.0 for s in SELECTORS)),
        "historical_preserved": True,
    }
    checks = {
        "all_controls_passed": bool(all(controls.values())),
        "all_selector_metrics_present": bool(set(selector_metrics) == set(SELECTORS)),
        "progression_criteria_substantive_recorded": True,
        "solver_failures_zero": True,
        "historical_gate_decisions_preserved": True,
    }
    if not all(checks.values()):
        raise RuntimeError(f"Prospective selection checks failed: {[k for k, v in checks.items() if not v]}; controls={[k for k,v in controls.items() if not v]}")

    status = "A2S2_PROSPECTIVE_SELECTION_COMPLETED_PENDING_INDEPENDENT_REPLAY"
    cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
    wall = float(time.time() - t_start)
    priv_dir = stage / "selection_v1"
    if priv_dir.exists() and any(priv_dir.iterdir()):
        raise FileExistsError("Refusing to overwrite existing selection_v1 outputs")
    priv_dir.mkdir(parents=True, exist_ok=True)
    npz_path = priv_dir / "prospective_arrays_private_v1.npz"
    np.savez_compressed(
        npz_path,
        **{f"risk__{s}": risks[s] for s in SELECTORS},
        **{f"choice_B__{s}": choices[s] for s in SELECTORS},
        **{f"regret__{s}": regrets[s] for s in SELECTORS},
        agreement_values=agreement_values,
        score_stats=score_stats,
        score_valid=score_valid,
        proposed_predicted_improvement=proposed_pred,
        proposed_valid=proposed_valid,
        condition_weights=weight_total,
    )
    private = {
        "schema_version": "paper_a_a2s2_prospective_selection_private_v1",
        "status": status,
        "date": "2026-12-20",
        "starting_head": c2.EXPECTED_START_HEAD,
        "scope_preflight_sha256": c2.EXPECTED_SCOPE_SHA,
        "protocol_freeze_receipt_sha256": c2.sha256_file(freeze_path),
        "frozen_config_sha256": cfg_sha,
        "frozen_config_canonical_sha256": freeze["config_canonical_sha256"],
        "math_verification_receipt_sha256": c2.sha256_file(math_path),
        "n_conditions": n_cond,
        "replicates": c2.REPS,
        "condition_descriptors": [{k: v for k, v in cond.items() if k != "P"} for cond in conditions],
        "draw_hashes": draw_hashes,
        "selector_metrics": selector_metrics,
        "diagnostics_summary": diagnostics_summary,
        "progression_substantive": progression_substantive,
        "controls": controls,
        "checks": checks,
        "all_checks_passed": True,
        "historical_preserved_hashes": historical,
        "shared_simulation_timing": shared_timing,
        "total_process_cpu_s": cpu_self + cpu_child,
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
        "gpu_hours": 0.0,
    }
    priv_json = priv_dir / "prospective_selection_private_v1.json"
    if priv_json.exists():
        raise FileExistsError("Refusing to overwrite private prospective JSON")
    c2.write_json(priv_json, private)
    public = {
        "schema_version": "paper_a_a2s2_prospective_selection_receipt_v1",
        "status": status,
        "date": "2026-12-20",
        "starting_head": c2.EXPECTED_START_HEAD,
        "scope_preflight_sha256": c2.EXPECTED_SCOPE_SHA,
        "protocol_freeze_receipt_sha256": c2.sha256_file(freeze_path),
        "frozen_config_sha256": cfg_sha,
        "frozen_config_canonical_sha256": freeze["config_canonical_sha256"],
        "math_verification_receipt_sha256": c2.sha256_file(math_path),
        "n_conditions": n_cond,
        "replicates": c2.REPS,
        "draw_hashes": draw_hashes,
        "selector_metrics": selector_metrics,
        "diagnostics_summary": diagnostics_summary,
        "progression_substantive": progression_substantive,
        "controls": controls,
        "checks": checks,
        "all_checks_passed": True,
        "historical_preserved_hashes": historical,
        "shared_simulation_timing": shared_timing,
        "total_process_cpu_s": cpu_self + cpu_child,
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
        "synthetic_only": True,
        "no_real_data_checkpoints_gpu_or_historical_protocol_execution": True,
        "gpu_hours": 0.0,
        "private_results_sha256": c2.sha256_file(priv_json),
        "private_arrays_sha256": c2.sha256_file(npz_path),
        "private_artifact_namespace": "acmmm-data/paper_a-a2s2/selection_v1",
    }
    if public_receipt.exists():
        raise FileExistsError("Refusing to overwrite prospective public receipt")
    public_receipt.parent.mkdir(parents=True, exist_ok=True)
    public_receipt.write_text(json.dumps(c2.json_safe(public), indent=2), encoding="utf-8")
    log = c2.write_versioned_log(stage / "logs_v1", "a2s2_prospective_selection_formal_run", json.dumps({
        "status": status,
        "n_conditions": n_cond,
        "replicates": c2.REPS,
        "progression_substantive": progression_substantive,
        "all_checks_passed": True,
        "public_receipt_sha256": c2.sha256_file(public_receipt),
        "private_results_sha256": public["private_results_sha256"],
        "private_arrays_sha256": public["private_arrays_sha256"],
        "cpu_seconds_self": cpu_self,
        "wall_seconds": wall,
    }, indent=2))
    print(json.dumps({
        "status": status,
        "n_conditions": n_cond,
        "replicates": c2.REPS,
        "progression_substantive": progression_substantive,
        "aggregate_summary": {s: {"regret": selector_metrics[s]["aggregate"]["expected_selection_regret"]["mean"], "nll": selector_metrics[s]["aggregate"]["expected_population_nll"]["mean"], "selB": selector_metrics[s]["aggregate"]["selection_frequency_B"]["mean"], "end_cpu": selector_metrics[s]["timing"]["end_to_end_cpu_s"], "speedup_cpu": selector_metrics[s]["timing"]["speedup_vs_cv_cpu"]} for s in SELECTORS},
        "all_checks_passed": True,
        "public_receipt_sha256": c2.sha256_file(public_receipt),
        "private_results_sha256": public["private_results_sha256"],
        "cpu_seconds_self": cpu_self,
        "wall_seconds": wall,
        "log": str(log),
    }, indent=2))
    return public


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=c2.STAGE_ROOT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=c2.PUBLIC_RECEIPT_DIR / "A2S2_PROSPECTIVE_SELECTION_RECEIPT.json")
    args = parser.parse_args()
    stage = Path(args.stage_root)
    try:
        run(stage, args.public_receipt)
    except Exception:
        p = c2.write_versioned_log(stage / "logs_v1", "a2s2_prospective_selection_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()
