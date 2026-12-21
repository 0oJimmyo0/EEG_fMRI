#!/usr/bin/env python3
"""PB-N2 controlled temporal acquisition experiment: strict interface, analytic checks, learned policies."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

_HERE = Path(__file__).resolve().parent
_PBN1 = _HERE.parent / "pbn1"
if str(_PBN1) not in sys.path:
    sys.path.insert(0, str(_PBN1))

from pbn2_generator import (
    C_ANALYTIC, COSTS, DECAY, M, N_TEST, N_TRAIN, P_VALUES, REFERENCE_SCHEDULE, SEEDS, T,
    delta_analytic, expected_delta_given_q, labels_from_Z, pb_n1_fixture, population_analysis,
    simulate_episodes,
)
from pbn2_observation import UNAVAILABLE, build_strict_history

ARMS = [
    "never_exchange",
    "always_exchange",
    "random_p0.5",
    "timing_only_intercept_only",
    "q_based_utility_regression",
    "exact_observable_bayes",
    "label_informed_oracle_diagnostic_only",
]
REGRESSION_ARMS = {"timing_only_intercept_only", "q_based_utility_regression"}
METRIC_KEYS = [
    "realized_gain",
    "population_gain",
    "exchange_rate",
    "population_exchange_rate",
    "regret_vs_observable_bayes_population",
    "regret_vs_observable_bayes_realized",
    "oracle_gap_population",
    "oracle_gap_realized",
    "utility_prediction_mse",
]


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def stream_hash(Z: np.ndarray, Q: np.ndarray) -> str:
    z = np.asarray(Z, dtype="<i8").tobytes()
    q = np.asarray(Q, dtype="<i8").tobytes()
    return sha_bytes(z + q)


def actions_hash(action: np.ndarray) -> str:
    bits = np.packbits(np.asarray(action, dtype=np.uint8), bitorder="little").tobytes()
    return sha_bytes(bits)


def offline_extract_payloads(X: np.ndarray, A: np.ndarray, decision_time: int) -> Dict[tuple[int, int], Any]:
    """Offline simulator extraction: only observed payload values + UNAVAILABLE sentinel entries.

    Cheap m=0 observations are available through decision_time inclusive; expensive m>0
    observations are available strictly before decision_time where A[u,m]=1. All other keys
    within 0..decision_time are UNAVAILABLE sentinels; future keys are absent. Labels are never
    accepted by this function.
    """
    Xv = np.asarray(X, dtype=np.float64)
    Av = np.asarray(A)
    if Xv.ndim != 3 or Av.shape != Xv.shape[:2]:
        raise ValueError("offline extractor requires X[T,M,D] and A[T,M]")
    if not np.isfinite(Xv).all():
        raise ValueError("offline extractor requires finite complete X")
    if not np.all((Av == 0) | (Av == 1)):
        raise ValueError("A must be binary")
    ti = int(decision_time)
    if ti != decision_time or not (0 <= ti < Xv.shape[0]):
        raise ValueError("invalid decision_time")
    T_, M_, D_ = Xv.shape
    payloads: Dict[tuple[int, int], Any] = {}
    for u in range(ti + 1):
        for m in range(M_):
            if m == 0:
                payloads[(u, m)] = Xv[u, m, :].copy()
            elif u < ti and int(Av[u, m]) == 1:
                payloads[(u, m)] = Xv[u, m, :].copy()
            else:
                payloads[(u, m)] = UNAVAILABLE
    return payloads


def schedule_metadata() -> Dict[str, Any]:
    return {
        "T": T, "M": M, "D": 1,
        "costs": list(COSTS),
        "reference_schedule": REFERENCE_SCHEDULE.copy(),
    }


def strict_view_from_full_stream(X: np.ndarray, A: np.ndarray, decision_time: int) -> Dict[str, Any]:
    payloads = offline_extract_payloads(X, A, decision_time)
    return build_strict_history(decision_time, payloads, schedule_metadata())


def make_rng_streams(seed: int, p: float):
    root = np.random.SeedSequence([int(seed), int(round(float(p) * 100.0))])
    train_ss, test_ss, random_policy_ss = root.spawn(3)
    return (
        np.random.Generator(np.random.PCG64(train_ss)),
        np.random.Generator(np.random.PCG64(test_ss)),
        np.random.Generator(np.random.PCG64(random_policy_ss)),
    )


def fit_ols(Q_train: np.ndarray, delta_train: np.ndarray, include_q: bool) -> np.ndarray:
    q = np.asarray(Q_train, dtype=np.float64).reshape(-1)
    y = np.asarray(delta_train, dtype=np.float64).reshape(-1)
    if include_q:
        design = np.column_stack([np.ones(q.shape[0], dtype=np.float64), q]).astype(np.float64)
    else:
        design = np.ones((q.shape[0], 1), dtype=np.float64)
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    return np.asarray(coef, dtype=np.float64)


def _pop_policy_gain(arm: str, p: float, coef: np.ndarray | None, pop: Dict[str, Any]):
    joint = pop["joint"]
    delta_by_z = pop["delta_by_z"]
    cond = pop["expected_delta_given_q"]
    if arm == "random_p0.5":
        total_delta = sum(row["prob"] * delta_by_z[str(row["z"])] for row in joint)
        return float(0.5 * total_delta), 0.5

    def action_for(z: int, q: int) -> bool:
        if arm == "never_exchange":
            return False
        if arm == "always_exchange":
            return True
        if arm == "timing_only_intercept_only":
            assert coef is not None
            return bool(float(coef[0]) > 0.0)
        if arm == "q_based_utility_regression":
            assert coef is not None
            return bool(float(coef[0] + coef[1] * float(q)) > 0.0)
        if arm == "exact_observable_bayes":
            return bool(cond[str(q)] > 0.0)
        if arm == "label_informed_oracle_diagnostic_only":
            return bool(delta_by_z[str(z)] > 0.0)
        raise ValueError(f"unknown arm {arm}")

    gain = 0.0
    rate = 0.0
    for row in joint:
        z, q, prob = int(row["z"]), int(row["q"]), float(row["prob"])
        a = 1.0 if action_for(z, q) else 0.0
        rate += prob * a
        gain += prob * a * delta_by_z[str(z)]
    return float(gain), float(rate)


def compute_arm_metrics(
    arm: str,
    action_test: np.ndarray,
    delta_test: np.ndarray,
    pred_test: np.ndarray | None,
    p: float,
    coef: np.ndarray | None,
    pop: Dict[str, Any],
) -> Dict[str, Any]:
    action = np.asarray(action_test, dtype=bool).reshape(-1)
    delta = np.asarray(delta_test, dtype=np.float64).reshape(-1)
    if action.shape != delta.shape:
        raise ValueError("action/delta shape mismatch")
    realized_gain = float(np.mean(action.astype(np.float64) * delta))
    exchange_rate = float(np.mean(action.astype(np.float64)))
    pop_gain, pop_rate = _pop_policy_gain(arm, p, coef, pop)
    mse = None
    if arm in REGRESSION_ARMS:
        assert pred_test is not None
        pred = np.asarray(pred_test, dtype=np.float64).reshape(-1)
        if pred.shape != delta.shape:
            raise ValueError("prediction shape mismatch")
        mse = float(np.mean((pred - delta) ** 2))
    G_oracle = float(pop["G_oracle"])
    G_available = float(pop["G_available"])
    return {
        "realized_gain": realized_gain,
        "population_gain": float(pop_gain),
        "exchange_rate": exchange_rate,
        "population_exchange_rate": float(pop_rate),
        "regret_vs_observable_bayes_population": float(G_available - pop_gain),
        "regret_vs_observable_bayes_realized": float(G_available - realized_gain),
        "oracle_gap_population": float(G_oracle - pop_gain),
        "oracle_gap_realized": float(G_oracle - realized_gain),
        "utility_prediction_mse": mse,
        "coefficients": [float(x) for x in coef] if coef is not None else None,
        "test_exchange_count": int(action.sum()),
        "test_n": int(action.shape[0]),
        "test_decision_sha256": actions_hash(action),
    }


def simulate_case(p: float, seed: int) -> Dict[str, Any]:
    rng_train, rng_test, rng_random = make_rng_streams(seed, p)
    Z_train, Q_train = simulate_episodes(rng_train, p, N_TRAIN)
    Z_test, Q_test = simulate_episodes(rng_test, p, N_TEST)
    random_actions = (rng_random.random(N_TEST) < 0.5)
    delta_train = delta_analytic(Z_train)
    delta_test = delta_analytic(Z_test)
    coef_t = fit_ols(Q_train, delta_train, include_q=False)
    coef_q = fit_ols(Q_train, delta_train, include_q=True)
    pred_t = np.full(N_TEST, float(coef_t[0]), dtype=np.float64)
    pred_q = (coef_q[0] + coef_q[1] * Q_test.astype(np.float64)).astype(np.float64)
    actions = {
        "never_exchange": np.zeros(N_TEST, dtype=bool),
        "always_exchange": np.ones(N_TEST, dtype=bool),
        "random_p0.5": random_actions,
        "timing_only_intercept_only": pred_t > 0.0,
        "q_based_utility_regression": pred_q > 0.0,
        "exact_observable_bayes": expected_delta_given_q(Q_test, p) > 0.0,
        "label_informed_oracle_diagnostic_only": delta_test > 0.0,
    }
    pop = population_analysis(p)
    arm_results = {}
    for arm in ARMS:
        coef = None
        pred = None
        if arm == "timing_only_intercept_only":
            coef, pred = coef_t, pred_t
        elif arm == "q_based_utility_regression":
            coef, pred = coef_q, pred_q
        arm_results[arm] = compute_arm_metrics(arm, actions[arm], delta_test, pred, p, coef, pop)
    return {
        "p": float(p),
        "seed": int(seed),
        "streams": {
            "root_seed_sequence_entropy": [int(seed), int(round(float(p) * 100.0))],
            "train_count": N_TRAIN,
            "test_count": N_TEST,
            "train_episode_sha256": stream_hash(Z_train, Q_train),
            "test_episode_sha256": stream_hash(Z_test, Q_test),
            "train_labels_sha256": sha_bytes(labels_from_Z(Z_train).astype("<i8").tobytes()),
            "test_labels_sha256": sha_bytes(labels_from_Z(Z_test).astype("<i8").tobytes()),
            "train_Q_counts": [int(np.sum(Q_train == -1)), int(np.sum(Q_train == 1))],
            "test_Q_counts": [int(np.sum(Q_test == -1)), int(np.sum(Q_test == 1))],
            "train_Z_counts": [int(np.sum(Z_train == -1)), int(np.sum(Z_train == 1))],
            "test_Z_counts": [int(np.sum(Z_test == -1)), int(np.sum(Z_test == 1))],
            "random_policy_sha256": actions_hash(random_actions),
        },
        "arms": arm_results,
    }


def _aggregate_metric_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    n = len(rows)
    for k in METRIC_KEYS:
        vals = [r[k] for r in rows if r[k] is not None]
        out[k] = float(np.mean(np.asarray(vals, dtype=np.float64))) if vals else None
    out["mean_test_exchange_count"] = float(np.mean([r["test_exchange_count"] for r in rows]))
    return out


def pb_n1_cross_checks() -> Dict[str, Any]:
    from pbn1_utility import evaluate_exchange
    from pbn1_schedule import apply_exchange, enumerate_valid_exchanges, modality_counts, total_cost
    checks = []
    max_abs = 0.0
    for z in (-1, +1):
        for q in (-1, +1):
            f = pb_n1_fixture(z, q)
            res = evaluate_exchange(f["X"], f["A"], 0, 1, 1, f["costs"], f["W"], f["V"], f["labels"])
            analytic = float(delta_analytic(np.array([z], dtype=np.float64))[0])
            err = abs(float(res["delta"]) - analytic)
            max_abs = max(max_abs, err)
            checks.append({
                "Z": int(z), "Q": int(q),
                "delta_pb_n1": float(res["delta"]),
                "delta_formula": analytic,
                "loss_original": float(res["loss_original"]),
                "loss_candidate": float(res["loss_candidate"]),
                "abs_error": float(err),
            })
    A = REFERENCE_SCHEDULE
    trips = enumerate_valid_exchanges(A, COSTS)
    Ap = apply_exchange(A, 0, 1, 1, COSTS)
    budget = {
        "admissible_exchanges": [list(x) for x in trips],
        "reference_counts": modality_counts(A).tolist(),
        "candidate_counts": modality_counts(Ap).tolist(),
        "reference_cost": float(total_cost(A, COSTS)),
        "candidate_cost": float(total_cost(Ap, COSTS)),
        "cost_conserved": bool(abs(total_cost(A, COSTS) - total_cost(Ap, COSTS)) <= 1e-12),
        "candidate_mask": Ap.tolist(),
    }
    return {"fixture_checks": checks, "max_abs_error": float(max_abs), "budget": budget}


def run_experiment() -> Dict[str, Any]:
    population = {str(p): population_analysis(p) for p in P_VALUES}
    per_seed: Dict[str, Dict[str, Any]] = {}
    aggregate_by_p: Dict[str, Dict[str, Any]] = {}
    all_rows_by_arm: Dict[str, List[Dict[str, Any]]] = {arm: [] for arm in ARMS}
    for p in P_VALUES:
        per_seed[str(p)] = {}
        rows_for_p: Dict[str, List[Dict[str, Any]]] = {arm: [] for arm in ARMS}
        for seed in SEEDS:
            case = simulate_case(p, seed)
            per_seed[str(p)][str(seed)] = case
            for arm in ARMS:
                rows_for_p[arm].append(case["arms"][arm])
                all_rows_by_arm[arm].append(case["arms"][arm])
        aggregate_by_p[str(p)] = {arm: _aggregate_metric_rows(rows_for_p[arm]) for arm in ARMS}
    aggregate_overall = {arm: _aggregate_metric_rows(all_rows_by_arm[arm]) for arm in ARMS}
    return {
        "analytical_population": population,
        "pb_n1_cross_checks": pb_n1_cross_checks(),
        "per_seed": per_seed,
        "aggregate_by_p": aggregate_by_p,
        "aggregate_overall": aggregate_overall,
    }
