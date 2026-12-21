"""A2-S1 Part D additional matched-profile constructions on frozen Q grid.

Evaluates frozen t={0.52,0.53,0.54,0.55}, u={0.65,0.67,0.69,0.71}: solves symmetric
entropy-matched P roots (recording infeasible roots explicitly), verifies analytic
PID equality/additive gaps/finite-sample analytical-reference risks and official
PID parity. Reuses primary pair results; no additional ordinary-logistic simulations.
Synthetic-only; no real data.
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2s1_common as common  # noqa: E402


def selector_regret_bounds_from_exact(rAP: float, rBP: float, rAQ: float, rBQ: float) -> dict[str, Any]:
    optimal_P = "A" if rAP < rBP else "B"
    optimal_Q = "A" if rAQ < rBQ else "B"
    reversal = bool(optimal_P != optimal_Q)
    dP = float(rBP - rAP)
    dQ = float(rBQ - rAQ)
    # Fixed-action regrets: regret_A(d)=max(0,R_A-R_B), regret_B(d)=max(0,R_B-R_A).
    reg_A_P, reg_B_P = max(0.0, -dP), max(0.0, dP)
    reg_A_Q, reg_B_Q = max(0.0, -dQ), max(0.0, dQ)
    det_A = max(reg_A_P, reg_A_Q)
    det_B = max(reg_B_P, reg_B_Q)
    # alpha probability on A: f_P(alpha)=alpha*reg_A_P+(1-alpha)*reg_B_P, similarly Q.
    aP, bP = reg_A_P - reg_B_P, reg_B_P
    aQ, bQ = reg_A_Q - reg_B_Q, reg_B_Q
    candidates = [0.0, 1.0]
    denom = aP - aQ
    if abs(denom) > 1e-15:
        alpha = (bQ - bP) / denom
        if 0.0 <= alpha <= 1.0:
            candidates.append(float(alpha))
    best = None
    for alpha in candidates:
        fP = aP * alpha + bP
        fQ = aQ * alpha + bQ
        val = max(fP, fQ)
        if best is None or val < best[0] - 1e-15:
            best = (val, alpha, fP, fQ)
    assert best is not None
    return {
        "optimal_learner_P": optimal_P,
        "optimal_learner_Q": optimal_Q,
        "optimal_learner_reverses_across_P_Q": reversal,
        "advantage_A_over_B_on_P_nats": dP,
        "advantage_B_over_A_on_Q_nats": -dQ,
        "deterministic_minimax_worst_case_expected_regret_nats": float(min(det_A, det_B)),
        "randomized_minimax_probability_on_A": float(best[1]),
        "randomized_minimax_worst_case_expected_regret_nats": float(best[0]),
    }


def run(stage: Path, public_receipt: Path) -> dict[str, Any]:
    t0 = time.time()
    common.require_scope(stage)
    historical = common.check_preserved_history()
    cfg_path = WORKTREE / "acmmm/paper_a/A2S1_FROZEN_EXPERIMENT_CONFIG.json"
    freeze_path = common.PUBLIC_RECEIPT_DIR / "A2S1_PROTOCOL_FREEZE_RECEIPT.json"
    math_path = common.PUBLIC_RECEIPT_DIR / "A2S1_MATH_VERIFICATION_RECEIPT.json"
    analytical_path = common.PUBLIC_RECEIPT_DIR / "A2S1_ANALYTICAL_REFERENCE_RECEIPT.json"
    practical_path = common.PUBLIC_RECEIPT_DIR / "A2S1_PRACTICAL_SIMULATION_RECEIPT.json"
    for p in (cfg_path, freeze_path, math_path, analytical_path, practical_path):
        if not p.is_file():
            raise FileNotFoundError(f"Required upstream receipt/config missing: {p}")
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if common.sha256_file(cfg_path) != freeze["public_config_sha256"]:
        raise ValueError("Frozen config hash mismatch")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if common.canonical_sha(cfg) != freeze["config_canonical_sha256"]:
        raise ValueError("Frozen config canonical hash mismatch")
    if list(cfg["part_d_grid_protocol"]["grid_t"]) != list(common.GRID_T) or list(cfg["part_d_grid_protocol"]["grid_u"]) != list(common.GRID_U):
        raise ValueError("Grid mismatch with frozen config")
    math_rcpt = json.loads(math_path.read_text(encoding="utf-8"))
    analytical = json.loads(analytical_path.read_text(encoding="utf-8"))
    practical = json.loads(practical_path.read_text(encoding="utf-8"))
    for rcpt, expected_status in ((math_rcpt, "A2S1_MATH_VERIFICATION_PASSED"), (analytical, "A2S1_ANALYTICAL_REFERENCE_VERIFIED"), (practical, "A2S1_PRACTICAL_LOGISTIC_SIMULATION_COMPLETED")):
        if rcpt.get("status") != expected_status or not rcpt.get("all_checks_passed", rcpt.get("all_validation_checks_passed", False)):
            raise ValueError(f"Upstream receipt invalid: {expected_status}")

    primary_t = float(math_rcpt["primary_pair"]["t"])
    primary_u = float(math_rcpt["primary_pair"]["u"])
    primary_s = float(math_rcpt["primary_pair"]["s_root"])
    if primary_t != common.PRIMARY_T or primary_u != common.PRIMARY_U:
        raise ValueError("Primary pair mismatch")

    grid_specs = []
    valid_distributions: dict[str, np.ndarray] = {}
    root_by_pair: dict[str, Any] = {}
    for t in common.GRID_T:
        for u in common.GRID_U:
            key = f"t{t:.2f}_u{u:.2f}"
            Q = common.joint_distribution(float(t), float(u))
            H_Q = common.conditional_entropy_nats(Q)
            root = common.solve_symmetric_entropy_root(H_Q)
            if not root["feasible"]:
                grid_specs.append({
                    "pair_key": key, "t": float(t), "u": float(u),
                    "feasible": False, "s_root": None,
                    "conditional_entropy_Q_nats": float(H_Q),
                    "infeasible_reason": root["reason"],
                    "H_symmetric_bracket": [root["H_at_0p5"], root["H_at_sym"] if "H_at_sym" in root else root["H_at_0p75"]],
                    "is_primary_pair": bool(abs(t - primary_t) < 1e-15 and abs(u - primary_u) < 1e-15),
                })
                root_by_pair[key] = root
                continue
            s = float(root["s"])
            P = common.joint_distribution(s, s)
            primary = bool(abs(t - primary_t) < 1e-15 and abs(u - primary_u) < 1e-15)
            if primary and abs(s - primary_s) > 1e-12:
                raise ValueError("Grid primary root does not match primary math receipt")
            P_name = f"{key}__P"
            Q_name = f"{key}__Q"
            valid_distributions[P_name] = P
            valid_distributions[Q_name] = Q
            analytic_P = common.analytic_broja_components(P)
            analytic_Q = common.analytic_broja_components(Q)
            fitA_P = common.fit_population_additive(P, False)
            fitB_P = common.fit_population_additive(P, True)
            fitA_Q = common.fit_population_additive(Q, False)
            fitB_Q = common.fit_population_additive(Q, True)
            # Finite-sample analytical-reference risks; reuse primary receipt exactly for primary pair.
            if primary:
                finite = {
                    "reused_primary_analytical_reference_results": True,
                    "conditions": {f"n{n}": {
                        "exact_expected_nll_A_nats": analytical["conditions"][f"P_n{n}"]["exact_expected_nll_A_nats"],
                        "exact_expected_nll_B_nats": analytical["conditions"][f"P_n{n}"]["exact_expected_nll_B_nats"],
                        "exact_optimal_learner": analytical["conditions"][f"P_n{n}"]["exact_optimal_learner"],
                    } for n in common.N_SIZES},
                    "Q_conditions": {f"n{n}": {
                        "exact_expected_nll_A_nats": analytical["conditions"][f"Q_n{n}"]["exact_expected_nll_A_nats"],
                        "exact_expected_nll_B_nats": analytical["conditions"][f"Q_n{n}"]["exact_expected_nll_B_nats"],
                        "exact_optimal_learner": analytical["conditions"][f"Q_n{n}"]["exact_optimal_learner"],
                    } for n in common.N_SIZES},
                    "regret_bounds_by_n": analytical["regret_bounds_by_n"],
                }
            else:
                conds_P = {}
                conds_Q = {}
                regret = {}
                for n in common.N_SIZES:
                    ePA = common.expected_nll_learner_A(P, int(n))["expected_population_nll_nats"]
                    ePB = common.expected_nll_learner_B(P, int(n))["expected_population_nll_nats"]
                    eQA = common.expected_nll_learner_A(Q, int(n))["expected_population_nll_nats"]
                    eQB = common.expected_nll_learner_B(Q, int(n))["expected_population_nll_nats"]
                    conds_P[f"n{n}"] = {"exact_expected_nll_A_nats": float(ePA), "exact_expected_nll_B_nats": float(ePB), "exact_optimal_learner": "A" if ePA < ePB else "B"}
                    conds_Q[f"n{n}"] = {"exact_expected_nll_A_nats": float(eQA), "exact_expected_nll_B_nats": float(eQB), "exact_optimal_learner": "A" if eQA < eQB else "B"}
                    regret[f"n{n}"] = selector_regret_bounds_from_exact(float(ePA), float(ePB), float(eQA), float(eQB))
                finite = {
                    "reused_primary_analytical_reference_results": False,
                    "conditions": conds_P,
                    "Q_conditions": conds_Q,
                    "regret_bounds_by_n": regret,
                }
                # Verify formula against primary selector regret helper orientation consistency not needed.
            grid_specs.append({
                "pair_key": key, "t": float(t), "u": float(u),
                "feasible": True, "s_root": s,
                "conditional_entropy_Q_nats": float(H_Q),
                "conditional_entropy_P_nats": float(common.conditional_entropy_nats(P)),
                "entropy_residual_nats": float(abs(common.conditional_entropy_nats(P) - H_Q)),
                "is_primary_pair": primary,
                "analytic_matched_profile_abs_diffs_nats": {
                    k: float(abs(analytic_P[k] - analytic_Q[k]))
                    for k in ("R_nats", "U_cond_id_0_nats", "U_cond_id_1_nats", "S_nats", "I_P_X1X2_Y_nats")
                },
                "analytic_R_nats": float(analytic_Q["R_nats"]),
                "analytic_S_nats": float(analytic_Q["S_nats"]),
                "analytic_U_cond_id_0_nats": float(analytic_Q["U_cond_id_0_nats"]),
                "analytic_U_cond_id_1_nats": float(analytic_Q["U_cond_id_1_nats"]),
                "P_additive_excess_risk_nats": float(fitA_P["additive_excess_risk_nats"]),
                "Q_additive_excess_risk_nats": float(fitA_Q["additive_excess_risk_nats"]),
                "P_interaction_fit_excess_risk_nats": float(fitB_P["additive_excess_risk_nats"]),
                "Q_interaction_fit_excess_risk_nats": float(fitB_Q["additive_excess_risk_nats"]),
                "P_interaction_fit_theta": fitB_P["theta_centered_zpm1"],
                "Q_log_odds_interaction_contrast": common.log_odds_interaction_contrast(Q),
                "additive_gap_Q_minus_P_nats": float(fitA_Q["additive_excess_risk_nats"] - fitA_P["additive_excess_risk_nats"]),
                "analytical_reference_finite_sample": finite,
            })
            root_by_pair[key] = root

    # Official pinned PID verification for all valid grid pairs (one subprocess run, existing pid env).
    grid_dir = stage / "grid_v1"
    if grid_dir.exists() and any(grid_dir.iterdir()):
        raise FileExistsError("Refusing to overwrite existing grid_v1 outputs")
    grid_dir.mkdir(parents=True, exist_ok=True)
    off_dir = grid_dir / "official_grid_pid"
    off_dir.mkdir()
    off_input = off_dir / "grid_pid_input_private_v1.json"
    off_output = off_dir / "grid_pid_output_private_v1.json"
    off_npz = off_dir / "grid_pid_arrays_private_v1.npz"
    common.write_json(off_input, {
        "schema_version": "paper_a_a2s1_official_pid_input_v1",
        "synthetic_only": True,
        "distributions": {name: arr for name, arr in valid_distributions.items()},
    })
    proc = subprocess.run(
        [str(common.PID_PY_DEFAULT), "-m", "acmmm.paper_a.a2s1_official_pid_worker",
         "--input-json", str(off_input), "--output-json", str(off_output), "--output-npz", str(off_npz),
         "--stage-root", str(stage), "--log-root", str(stage / "logs_v1")],
        cwd=str(WORKTREE), env={**__import__("os").environ, "OMP_NUM_THREADS": "1", "PYTHONPATH": str(WORKTREE)},
        capture_output=True, text=True, timeout=600,
    )
    if proc.returncode != 0 or not off_output.is_file():
        raise RuntimeError(f"Grid official PID worker failed rc={proc.returncode}: {proc.stdout[-1000:]} {proc.stderr[-2000:]}")
    official = json.loads(off_output.read_text(encoding="utf-8"))
    if official.get("status") != "COMPLETED" or official.get("synthetic_only") is not True:
        raise ValueError("Grid official PID output invalid")
    official_summaries = {}
    checks: dict[str, bool] = {}
    valid_count = 0
    distinct_valid_pairs = 0
    for spec in grid_specs:
        key = spec["pair_key"]
        if not spec["feasible"]:
            checks[f"{key}_infeasible_recorded_explicitly"] = bool(spec["s_root"] is None and "outside bracket" in spec["infeasible_reason"])
            official_summaries[key] = {"feasible": False, "official_pid_run": False}
            continue
        valid_count += 1
        distinct_valid_pairs += 1  # each grid (t,u) distinct
        P_name = f"{key}__P"
        Q_name = f"{key}__Q"
        P = valid_distributions[P_name]
        Q = valid_distributions[Q_name]
        recP = official["results"][P_name]
        recQ = official["results"][Q_name]
        anaP = common.analytic_broja_components(P)
        anaQ = common.analytic_broja_components(Q)
        resP = {k: float(abs(recP["components"][k] - anaP[k])) for k in ("R_nats", "U_cond_id_0_nats", "U_cond_id_1_nats", "S_nats", "I_P_X1X2_Y_nats")}
        resQ = {k: float(abs(recQ["components"][k] - anaQ[k])) for k in ("R_nats", "U_cond_id_0_nats", "U_cond_id_1_nats", "S_nats", "I_P_X1X2_Y_nats")}
        max_resP = max(resP.values())
        max_resQ = max(resQ.values())
        matched = {k: float(abs(recP["components"][k] - recQ["components"][k])) for k in ("R_nats", "U_cond_id_0_nats", "U_cond_id_1_nats", "S_nats", "I_P_X1X2_Y_nats")}
        matched_max = max(matched.values())
        solver_ok = True
        for rec in (recP, recQ):
            sc = rec["solver_crosscheck"]
            ecos = rec["solver_ecos"]
            clar = rec["solver_clarabel"]
            solver_ok = solver_ok and bool(
                rec["accepted_solver"] in ("ECOS", "CLARABEL") and rec["scs_invoked"] is False
                and ecos.get("optimal") and ecos.get("constraints_ok")
                and clar.get("optimal") and clar.get("constraints_ok")
                and sc.get("agreement_ok") is True
                and float(rec["components"]["identity_error_nats"]) <= 1e-5
            )
        official_summaries[key] = {
            "feasible": True,
            "official_pid_run": True,
            "official_P_components_nats": {k: float(recP["components"][k]) for k in ("R_nats", "U_cond_id_0_nats", "U_cond_id_1_nats", "S_nats", "I_P_X1X2_Y_nats")},
            "official_Q_components_nats": {k: float(recQ["components"][k]) for k in ("R_nats", "U_cond_id_0_nats", "U_cond_id_1_nats", "S_nats", "I_P_X1X2_Y_nats")},
            "official_vs_analytic_max_abs_diff_P_nats": float(max_resP),
            "official_vs_analytic_max_abs_diff_Q_nats": float(max_resQ),
            "official_matched_profile_abs_diffs_nats": matched,
            "official_matched_profile_max_abs_diff_nats": float(matched_max),
            "official_solver_gates_ok": bool(solver_ok),
            "official_solver_max_crosscheck_diff_nats": max(
                float(recP["solver_crosscheck"]["max_abs_diff"]), float(recQ["solver_crosscheck"]["max_abs_diff"])
            ),
        }
        spec["official_pid"] = official_summaries[key]
        # Per-pair verification checks.
        checks[f"{key}_valid_full_support_marginals"] = bool(np.all(P > 0) and np.all(Q > 0) and abs(P.sum() - 1) <= 1e-14 and abs(Q.sum() - 1) <= 1e-14)
        checks[f"{key}_entropy_match"] = bool(spec["entropy_residual_nats"] <= 1e-12)
        checks[f"{key}_analytic_pid_equal"] = bool(max(spec["analytic_matched_profile_abs_diffs_nats"].values()) <= 1e-13)
        checks[f"{key}_official_pid_residual_le_1e7"] = bool(max_resP <= common.ANALYTIC_MATCHED_PROFILE_TOL and max_resQ <= common.ANALYTIC_MATCHED_PROFILE_TOL and matched_max <= common.ANALYTIC_MATCHED_PROFILE_TOL)
        checks[f"{key}_official_pid_solver_gates"] = bool(solver_ok)
        checks[f"{key}_P_additive_zero_excess"] = bool(spec["P_additive_excess_risk_nats"] <= 1e-10 and abs(spec["P_interaction_fit_theta"][3]) <= 1e-8)
        checks[f"{key}_Q_contrast_nonzero_and_gap_positive"] = bool(abs(spec["Q_log_odds_interaction_contrast"]) > 1e-6 and spec["Q_additive_excess_risk_nats"] > 0.0 and spec["Q_interaction_fit_excess_risk_nats"] <= 1e-9)
        finite = spec["analytical_reference_finite_sample"]
        conds = finite["conditions"] if "conditions" in finite else {}
        condsQ = finite["Q_conditions"] if "Q_conditions" in finite else {}
        # finite-sample values finite and exact; keys exist for both P and Q
        checks[f"{key}_analytical_reference_finite"] = bool(all(np.isfinite(v) for n_data in (conds, condsQ) for rec in n_data.values() for k, v in rec.items() if k.startswith("exact_expected_nll")))

    # Primary population progression evaluation.
    primary_spec = next(spec for spec in grid_specs if spec["is_primary_pair"])
    if not primary_spec["feasible"]:
        raise RuntimeError("Primary pair unexpectedly infeasible in grid")
    primary_gap = float(primary_spec["additive_gap_Q_minus_P_nats"])
    primary_matched_res = float(max(primary_spec["analytic_matched_profile_abs_diffs_nats"].values()))
    population_progression_met = bool(
        primary_matched_res <= common.ANALYTIC_MATCHED_PROFILE_TOL
        and primary_gap >= 0.05
        and distinct_valid_pairs >= 2
    )
    checks["population_matched_pid_nonidentifiability_progression_met"] = population_progression_met
    checks["primary_analytical_reference_reused_not_recomputed"] = bool(primary_spec["analytical_reference_finite_sample"]["reused_primary_analytical_reference_results"] is True)
    checks["at_least_two_valid_distinct_matched_pairs"] = bool(distinct_valid_pairs >= 2)
    checks["historical_gate_decisions_preserved"] = True
    # Also verify exact sensitivity/primary practical results weren't altered by grid stage: receipts hashes bound.
    if not all(checks.values()):
        raise RuntimeError(f"Part D grid checks failed: {[k for k, v in checks.items() if not v]}")

    status = "A2S1_GRID_VERIFICATION_COMPLETED"
    cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
    wall = float(time.time() - t0)
    private = {
        "schema_version": "paper_a_a2s1_grid_verification_private_v1",
        "status": status,
        "date": "2026-12-20",
        "starting_head": common.EXPECTED_START_HEAD,
        "scope_preflight_sha256": common.EXPECTED_SCOPE_PREFLIGHT_SHA,
        "protocol_freeze_receipt_sha256": common.sha256_file(freeze_path),
        "frozen_config_sha256": common.sha256_file(cfg_path),
        "math_verification_receipt_sha256": common.sha256_file(math_path),
        "analytical_reference_receipt_sha256": common.sha256_file(analytical_path),
        "practical_simulation_receipt_sha256": common.sha256_file(practical_path),
        "grid_t": list(common.GRID_T),
        "grid_u": list(common.GRID_U),
        "primary_pair": {"t": primary_t, "u": primary_u, "s_root": primary_s},
        "grid_total_pairs": len(grid_specs),
        "valid_pairs_count": int(valid_count),
        "infeasible_pairs_count": int(len(grid_specs) - valid_count),
        "distinct_valid_pairs_count": int(distinct_valid_pairs),
        "grid_specs": grid_specs,
        "primary_additive_gap_Q_minus_P_nats": primary_gap,
        "population_progression_met": population_progression_met,
        "population_progression_rule": "matched-profile residual <=1e-7, primary additive gap separation >=0.05 nats, >=2 valid distinct matched pairs",
        "official_grid_pid_environment": {k: official[k] for k in ("python", "cvxpy_version", "numpy_version", "installed_solvers", "solver_policy")},
        "official_grid_pid_source_verification": official["pid_metadata"],
        "checks": checks,
        "all_checks_passed": True,
        "historical_preserved_hashes": historical,
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
        "gpu_hours": 0.0,
    }
    priv_path = grid_dir / "grid_verification_private_v1.json"
    if priv_path.exists():
        raise FileExistsError("Refusing to overwrite grid private result")
    common.write_json(priv_path, private)
    public = {
        "schema_version": "paper_a_a2s1_grid_verification_receipt_v1",
        "status": status,
        "date": "2026-12-20",
        "starting_head": common.EXPECTED_START_HEAD,
        "scope_preflight_sha256": common.EXPECTED_SCOPE_PREFLIGHT_SHA,
        "protocol_freeze_receipt_sha256": common.sha256_file(freeze_path),
        "frozen_config_sha256": common.sha256_file(cfg_path),
        "math_verification_receipt_sha256": common.sha256_file(math_path),
        "analytical_reference_receipt_sha256": common.sha256_file(analytical_path),
        "practical_simulation_receipt_sha256": common.sha256_file(practical_path),
        "grid_t": list(common.GRID_T),
        "grid_u": list(common.GRID_U),
        "primary_pair": private["primary_pair"],
        "grid_total_pairs": len(grid_specs),
        "valid_pairs_count": int(valid_count),
        "infeasible_pairs_count": int(len(grid_specs) - valid_count),
        "distinct_valid_pairs_count": int(distinct_valid_pairs),
        "grid_specs": grid_specs,
        "primary_additive_gap_Q_minus_P_nats": primary_gap,
        "population_progression_met": population_progression_met,
        "population_progression_rule": private["population_progression_rule"],
        "official_grid_pid_environment": private["official_grid_pid_environment"],
        "checks": checks,
        "all_checks_passed": True,
        "historical_preserved_hashes": historical,
        "synthetic_only": True,
        "no_real_data_checkpoints_gpu_or_historical_protocol_execution": True,
        "gpu_hours": 0.0,
        "private_results_sha256": common.sha256_file(priv_path),
        "private_artifact_namespace": "acmmm-data/paper_a-a2s1/grid_v1",
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
    }
    if public_receipt.exists():
        raise FileExistsError("Refusing to overwrite grid public receipt")
    public_receipt.parent.mkdir(parents=True, exist_ok=True)
    public_receipt.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
    log = common.write_versioned_log(stage / "logs_v1", "a2s1_grid_verification_formal_run", json.dumps({
        "status": status,
        "grid_total_pairs": len(grid_specs),
        "valid_pairs_count": valid_count,
        "infeasible_pairs_count": len(grid_specs) - valid_count,
        "population_progression_met": population_progression_met,
        "primary_additive_gap_Q_minus_P_nats": primary_gap,
        "all_checks_passed": True,
        "public_receipt_sha256": common.sha256_file(public_receipt),
        "private_results_sha256": public["private_results_sha256"],
        "cpu_seconds_self": cpu_self,
        "wall_seconds": wall,
    }, indent=2))
    print(json.dumps({
        "status": status,
        "grid_total_pairs": len(grid_specs),
        "valid_pairs_count": valid_count,
        "infeasible_pairs_count": len(grid_specs) - valid_count,
        "population_progression_met": population_progression_met,
        "primary_additive_gap_Q_minus_P_nats": primary_gap,
        "all_checks_passed": True,
        "public_receipt_sha256": common.sha256_file(public_receipt),
        "private_results_sha256": public["private_results_sha256"],
        "cpu_seconds_self": cpu_self,
        "wall_seconds": wall,
        "log": str(log),
    }, indent=2))
    return public


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=common.STAGE_ROOT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=common.PUBLIC_RECEIPT_DIR / "A2S1_GRID_VERIFICATION_RECEIPT.json")
    args = parser.parse_args()
    stage = Path(args.stage_root)
    try:
        run(stage, args.public_receipt)
    except Exception:
        p = common.write_versioned_log(stage / "logs_v1", "a2s1_grid_verification_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()
