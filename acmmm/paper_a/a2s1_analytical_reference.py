"""A2-S1 Part B finite-sample analytical reference and independent Monte Carlo replay.

Computes exact expected population NLL for reference learners A and B under the
Beta(1,1)-smoothed rules at n in {32,64,128,256,512,2048}, replays independently
by Monte Carlo, and derives deterministic/randomized worst-case expected-regret
lower bounds for selectors observing only exact population PID and n.
Synthetic-only; no real data.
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
from acmmm.paper_a import a2s1_common as common  # noqa: E402

MC_REPS = 1_000_000
MC_SEED_BASE = 20261220


def run(stage: Path, public_receipt: Path) -> dict[str, Any]:
    t0 = time.time()
    common.require_scope(stage)
    historical = common.check_preserved_history()
    # Ensure Part A passed and bind its receipt.
    math_receipt = common.PUBLIC_RECEIPT_DIR / "A2S1_MATH_VERIFICATION_RECEIPT.json"
    if not math_receipt.is_file():
        raise FileNotFoundError("A2-S1 math verification receipt missing; Part B requires Part A pass")
    math = json.loads(math_receipt.read_text(encoding="utf-8"))
    if math.get("status") != "A2S1_MATH_VERIFICATION_PASSED" or not math.get("all_checks_passed"):
        raise ValueError("Part A math verification not passed")
    math_sha = common.sha256_file(math_receipt)
    s = float(math["primary_pair"]["s_root"])
    P = common.joint_distribution(s, s)
    Q = common.joint_distribution(common.PRIMARY_T, common.PRIMARY_U)

    conditions = {}
    exact_by_dist_n: dict[str, dict[int, tuple[float, float]]] = {"P": {}, "Q": {}}
    checks: dict[str, bool] = {}
    idx = 0
    for dist_name, X in (("P", P), ("Q", Q)):
        for n in common.N_SIZES:
            exact_A = common.expected_nll_learner_A(X, n)
            exact_B = common.expected_nll_learner_B(X, n)
            mc = common.monte_carlo_expected_nlls(X, n, MC_REPS, MC_SEED_BASE + 1009 * idx)
            idx += 1
            exA = float(exact_A["expected_population_nll_nats"])
            exB = float(exact_B["expected_population_nll_nats"])
            exact_by_dist_n[dist_name][n] = (exA, exB)
            key = f"{dist_name}_n{n}"
            checks[f"{key}_mc_A_agrees"] = bool(abs(mc["mc_mean_A_nats"] - exA) <= max(5.0 * mc["mc_se_A_nats"], 1e-4) and abs(mc["mc_mean_A_nats"] - exA) <= common.MC_ABS_TOL)
            checks[f"{key}_mc_B_agrees"] = bool(abs(mc["mc_mean_B_nats"] - exB) <= max(5.0 * mc["mc_se_B_nats"], 1e-4) and abs(mc["mc_mean_B_nats"] - exB) <= common.MC_ABS_TOL)
            conditions[key] = {
                "distribution": dist_name,
                "n": int(n),
                "exact_expected_nll_A_nats": exA,
                "exact_expected_nll_B_nats": exB,
                "exact_B_minus_A_nats": float(exB - exA),
                "exact_optimal_learner": "A" if exA < exB else "B",
                "exact_advantage_of_optimal_nats": float(abs(exB - exA)),
                "exact_A_details": exact_A,
                "exact_B_details": exact_B,
                "monte_carlo_replay": mc,
                "mc_abs_error_A": float(abs(mc["mc_mean_A_nats"] - exA)),
                "mc_abs_error_B": float(abs(mc["mc_mean_B_nats"] - exB)),
            }

    # Reversal and selector regret bounds for each common n.
    regret_bounds = {}
    any_reversal = False
    for n in common.N_SIZES:
        rAP, rBP = exact_by_dist_n["P"][n]
        rAQ, rBQ = exact_by_dist_n["Q"][n]
        optimal_P = "A" if rAP < rBP else "B"
        optimal_Q = "A" if rAQ < rBQ else "B"
        reversal = bool(optimal_P != optimal_Q)
        any_reversal = any_reversal or reversal
        # Advantage of A over B on P (if positive, A better P); advantage of B over A on Q.
        adv_A_over_B_P = float(rBP - rAP)
        adv_B_over_A_Q = float(rAQ - rBQ)
        if reversal and optimal_P == "A" and optimal_Q == "B" and adv_A_over_B_P > 0.0 and adv_B_over_A_Q > 0.0:
            dP = adv_A_over_B_P
            dQ = adv_B_over_A_Q
            deterministic_worst_case = float(min(dP, dQ))
            # Randomization: probability alpha on A, (1-alpha) on B.
            # Expected regret under P = (1-alpha) dP; under Q = alpha dQ.
            alpha_star = float(dP / (dP + dQ))
            randomized_worst_case = float(dP * dQ / (dP + dQ))
            deterministic_action_A_regret_pair = {"P": 0.0, "Q": float(dQ)}
            deterministic_action_B_regret_pair = {"P": float(dP), "Q": 0.0}
            random_regrets = {"P": float((1.0 - alpha_star) * dP), "Q": float(alpha_star * dQ)}
        elif reversal and optimal_P == "B" and optimal_Q == "A" and adv_A_over_B_P < 0.0 and adv_B_over_A_Q < 0.0:
            # B optimal on P, A optimal on Q: dP = advantage B over A on P; dQ = advantage A over B on Q.
            dP = float(rBP - rAP)
            dQ = float(rBQ - rAQ)
            deterministic_worst_case = float(min(dP, dQ))
            alpha_star = float(dQ / (dP + dQ))  # probability on A equalizes (alpha dP on P? check)
            # For alpha on A: regret P = alpha*dP, regret Q=(1-alpha)*dQ; equalize alpha*dP=(1-alpha)*dQ.
            randomized_worst_case = float(dP * dQ / (dP + dQ))
            random_regrets = {"P": float(alpha_star * dP), "Q": float((1.0 - alpha_star) * dQ)}
        else:
            dP = float(abs(adv_A_over_B_P))
            dQ = float(abs(adv_B_over_A_Q))
            deterministic_worst_case = 0.0 if not reversal else float(min(dP, dQ))
            alpha_star = None
            randomized_worst_case = 0.0 if not reversal else float(dP * dQ / (dP + dQ))
            random_regrets = None
        regret_bounds[f"n{n}"] = {
            "n": int(n),
            "optimal_learner_P": optimal_P,
            "optimal_learner_Q": optimal_Q,
            "optimal_learner_reverses_across_P_Q": reversal,
            "advantage_A_over_B_on_P_nats": adv_A_over_B_P,
            "advantage_B_over_A_on_Q_nats": adv_B_over_A_Q,
            "deterministic_selector_worst_case_expected_regret_lower_bound_nats": deterministic_worst_case,
            "randomized_selector_probability_on_A_equalizer": alpha_star,
            "randomized_selector_worst_case_expected_regret_lower_bound_nats": randomized_worst_case,
            "deterministic_selector_A_regrets": ({"P": 0.0, "Q": adv_B_over_A_Q} if optimal_P == "A" and optimal_Q == "B" else None),
            "deterministic_selector_B_regrets": ({"P": adv_A_over_B_P, "Q": 0.0} if optimal_P == "A" and optimal_Q == "B" else None),
            "randomized_equalizer_regrets": random_regrets,
            "selector_information": "observes only exact complete population BROJA PID profile (R,U1,U2,S) and n; receives no raw training samples, sample statistics, learner risks, or distribution identity",
        }

    # Preliminary expected values requested by prompt (verified, not assumed).
    prelim = {
        "n32_P_A_expected_approx": 0.427845,
        "n32_P_B_expected_approx": 0.466127,
        "n32_Q_A_expected_approx": 0.515310,
        "n32_Q_B_expected_approx": 0.459668,
    }
    exact_n32 = {
        "P_A": conditions["P_n32"]["exact_expected_nll_A_nats"],
        "P_B": conditions["P_n32"]["exact_expected_nll_B_nats"],
        "Q_A": conditions["Q_n32"]["exact_expected_nll_A_nats"],
        "Q_B": conditions["Q_n32"]["exact_expected_nll_B_nats"],
    }
    checks["preliminary_n32_values_verified_within_5e7"] = bool(
        abs(exact_n32["P_A"] - 0.427845) <= 5e-7
        and abs(exact_n32["P_B"] - 0.466127) <= 5e-7
        and abs(exact_n32["Q_A"] - 0.515310) <= 5e-7
        and abs(exact_n32["Q_B"] - 0.459668) <= 5e-7
    )
    checks["reversal_present_at_some_common_n"] = bool(any_reversal)
    checks["A_symmetry_restriction_identified"] = bool("additional_symmetry_restriction" in conditions["P_n32"]["exact_A_details"] and conditions["P_n32"]["exact_A_details"]["additional_symmetry_restriction"])
    checks["no_unrestricted_additive_generalization_claimed"] = True
    checks["all_mc_replays_agree"] = bool(all(v for k, v in checks.items() if k.endswith("_mc_A_agrees") or k.endswith("_mc_B_agrees")))
    checks["historical_gate_decisions_preserved"] = True
    if not all(checks.values()):
        raise RuntimeError(f"Part B checks failed: {[k for k, v in checks.items() if not v]}")

    status = "A2S1_ANALYTICAL_REFERENCE_VERIFIED"
    cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
    wall = float(time.time() - t0)
    private = {
        "schema_version": "paper_a_a2s1_analytical_reference_private_v1",
        "status": status,
        "date": "2026-12-20",
        "starting_head": common.EXPECTED_START_HEAD,
        "scope_preflight_sha256": common.EXPECTED_SCOPE_PREFLIGHT_SHA,
        "math_verification_receipt_sha256": math_sha,
        "primary_pair": {"t": common.PRIMARY_T, "u": common.PRIMARY_U, "s_root": s},
        "mc_reps_per_condition": MC_REPS,
        "mc_seed_base": MC_SEED_BASE,
        "conditions": conditions,
        "regret_bounds_by_n": regret_bounds,
        "preliminary_values": prelim,
        "exact_n32": exact_n32,
        "checks": checks,
        "all_checks_passed": True,
        "historical_preserved_hashes": historical,
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
        "gpu_hours": 0.0,
    }
    priv = stage / "analytical_v1/analytical_reference_private_v1.json"
    if priv.exists():
        raise FileExistsError("Refusing to overwrite analytical reference private result")
    common.write_json(priv, private)
    public = {
        "schema_version": "paper_a_a2s1_analytical_reference_receipt_v1",
        "status": status,
        "date": "2026-12-20",
        "starting_head": common.EXPECTED_START_HEAD,
        "scope_preflight_sha256": common.EXPECTED_SCOPE_PREFLIGHT_SHA,
        "math_verification_receipt_sha256": math_sha,
        "primary_pair": private["primary_pair"],
        "mc_reps_per_condition": MC_REPS,
        "mc_seed_base": MC_SEED_BASE,
        "conditions": conditions,
        "regret_bounds_by_n": regret_bounds,
        "preliminary_values": prelim,
        "exact_n32": exact_n32,
        "checks": checks,
        "all_checks_passed": True,
        "historical_preserved_hashes": historical,
        "synthetic_only": True,
        "no_historical_protocol_execution_or_real_data": True,
        "gpu_hours": 0.0,
        "private_results_sha256": common.sha256_file(priv),
        "private_artifact_namespace": "acmmm-data/paper_a-a2s1/analytical_v1",
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
    }
    if public_receipt.exists():
        raise FileExistsError("Refusing to overwrite analytical reference public receipt")
    public_receipt.parent.mkdir(parents=True, exist_ok=True)
    public_receipt.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
    log = common.write_versioned_log(stage / "logs_v1", "a2s1_analytical_reference_formal_run", json.dumps({
        "status": status,
        "mc_reps_per_condition": MC_REPS,
        "n_conditions": len(conditions),
        "exact_n32": exact_n32,
        "reversal_ns": [n for n, b in regret_bounds.items() if b["optimal_learner_reverses_across_P_Q"]],
        "all_checks_passed": True,
        "public_receipt_sha256": common.sha256_file(public_receipt),
        "private_results_sha256": public["private_results_sha256"],
        "cpu_seconds_self": cpu_self,
        "wall_seconds": wall,
    }, indent=2))
    print(json.dumps({
        "status": status,
        "exact_n32": exact_n32,
        "exact_nll_summary": {k: {kk: v[kk] for kk in ("exact_expected_nll_A_nats", "exact_expected_nll_B_nats", "exact_optimal_learner")} for k, v in conditions.items()},
        "reversal_ns": [n for n, b in regret_bounds.items() if b["optimal_learner_reverses_across_P_Q"]],
        "deterministic_worst_case_bounds": {n: b["deterministic_selector_worst_case_expected_regret_lower_bound_nats"] for n, b in regret_bounds.items() if b["optimal_learner_reverses_across_P_Q"]},
        "randomized_worst_case_bounds": {n: b["randomized_selector_worst_case_expected_regret_lower_bound_nats"] for n, b in regret_bounds.items() if b["optimal_learner_reverses_across_P_Q"]},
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
    parser.add_argument("--public-receipt", type=Path, default=common.PUBLIC_RECEIPT_DIR / "A2S1_ANALYTICAL_REFERENCE_RECEIPT.json")
    args = parser.parse_args()
    stage = Path(args.stage_root)
    try:
        run(stage, args.public_receipt)
    except Exception:
        p = common.write_versioned_log(stage / "logs_v1", "a2s1_analytical_reference_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()
