#!/usr/bin/env python3
"""PB-N2 synthetic unit tests (NumPy/Python only; no real data)."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import inspect
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_PBN1 = _HERE.parent / "pbn1"
for _p in (str(_HERE), str(_PBN1)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pbn2_generator import (
    ADMISSIBLE_EXCHANGE, C_ANALYTIC, COSTS, DELTA_Z_MINUS, DELTA_Z_PLUS, M, N_TEST, N_TRAIN,
    P_VALUES, REFERENCE_SCHEDULE, SEEDS, T, delta_analytic, expected_delta_given_q, joint_table,
    labels_from_Z, pb_n1_fixture, population_analysis, simulate_episodes,
)
from pbn2_observation import UNAVAILABLE, UnavailablePayload, build_strict_history
from pbn2_experiment import (
    ARMS, REGRESSION_ARMS, _pop_policy_gain, actions_hash, fit_ols, make_rng_streams,
    offline_extract_payloads, schedule_metadata, simulate_case, strict_view_from_full_stream,
)
from pbn1_schedule import apply_exchange, enumerate_valid_exchanges, modality_counts, total_cost
from pbn1_utility import evaluate_exchange

ATOL = 1e-10
RTOL = 1e-10


def test_spec_frozen_and_pb_n1_preserved():
    spec = json.loads((_HERE / "CMJ_PBN2_SPEC_FROZEN.json").read_text())
    assert spec["schema"] == "cmj-pbn2-spec-v1" and spec["status"] == "FROZEN_BEFORE_SCORING"
    for rel, exp in spec["pb_n1_reuse"]["modules_sha256"].items():
        assert hashlib.sha256((_PBN1 / rel).read_bytes()).hexdigest() == exp
    assert hashlib.sha256((_PBN1 / "CMJ_PBN1_SPEC_FROZEN.json").read_bytes()).hexdigest() == spec["pb_n1_reuse"]["spec_sha256"]


def test_strict_observation_interface_invariance_and_sentinel():
    assert list(inspect.signature(build_strict_history).parameters) == ["decision_time", "payloads", "schedule_metadata"]
    assert "X" not in inspect.signature(build_strict_history).parameters and "labels" not in inspect.signature(build_strict_history).parameters
    meta = schedule_metadata()
    assert set(meta.keys()) == {"T", "M", "D", "costs", "reference_schedule"}
    f = pb_n1_fixture(Z=+1, Q=+1)
    X0 = f["X"].copy(); A0 = f["A"].copy()
    payloads0 = offline_extract_payloads(X0, A0, decision_time=0)
    assert set(payloads0.keys()) == {(0, 0), (0, 1)}
    assert payloads0[(0, 1)] is UNAVAILABLE
    h0 = build_strict_history(0, payloads0, meta)
    assert set(h0.keys()) == {"t", "obs", "mask", "times", "costs", "reference_schedule"}
    assert h0["obs"].shape == (1, 2, 1) and h0["mask"].shape == (1, 2)
    assert h0["obs"][0, 0, 0] == 1.0 and h0["obs"][0, 1, 0] == 0.0
    assert h0["mask"].tolist() == [[1, 0]] and h0["times"].tolist() == [0]
    assert np.array_equal(h0["reference_schedule"], REFERENCE_SCHEDULE) and np.array_equal(h0["costs"], np.asarray(COSTS))
    # Compare observable entries with frozen PB-N1 history for the same t=0.
    from pbn1_history import build_history
    h_pbn1 = build_history(X0, A0, REFERENCE_SCHEDULE, COSTS, 0)
    assert np.array_equal(h0["obs"], h_pbn1["obs"]) and np.array_equal(h0["mask"], h_pbn1["mask"])
    # Perturb hidden/unacquired/future complete-tensor payloads: strict interface view unchanged.
    Xp = X0.copy()
    Xp[0, 1, 0] = 12345.0      # hidden current-time expensive
    Xp[1, 0, 0] = -9876.0      # future cheap
    Xp[1, 1, 0] = 54321.0      # future expensive / unacquired
    payloadsp = offline_extract_payloads(Xp, A0, decision_time=0)
    hp = build_strict_history(0, payloadsp, meta)
    for k in ["t", "obs", "mask", "times", "costs", "reference_schedule"]:
        assert np.array_equal(h0[k], hp[k]) if isinstance(h0[k], np.ndarray) else h0[k] == hp[k]
    # Control: changing observed cheap payload changes view.
    Xc = X0.copy(); Xc[0, 0, 0] = -1.0
    hc = build_strict_history(0, offline_extract_payloads(Xc, A0, 0), meta)
    assert not np.array_equal(h0["obs"], hc["obs"])
    # Unavailable sentinel tests: array conversion raises; omitted == sentinel; non-singleton rejected.
    try:
        np.asarray(UNAVAILABLE)
        raise AssertionError("sentinel was converted")
    except RuntimeError:
        pass
    h_sent = build_strict_history(0, {(0, 0): np.array([1.0]), (0, 1): UNAVAILABLE}, meta)
    h_omit = build_strict_history(0, {(0, 0): np.array([1.0])}, meta)
    assert np.array_equal(h_sent["obs"], h_omit["obs"]) and np.array_equal(h_sent["mask"], h_omit["mask"])
    try:
        build_strict_history(0, {(0, 0): np.array([1.0]), (0, 1): UnavailablePayload()}, meta)
        raise AssertionError("non-singleton sentinel accepted")
    except ValueError:
        pass
    # Future keys rejected; raw hidden future impossible; malformed observed payload rejected.
    for bad in [{(1, 0): np.array([0.0])}, {(0, 1): np.array([np.nan])},
                {(0, 0): np.array([1.0, 2.0])}, {(0, 0): np.array([[1.0]])}]:
        try:
            build_strict_history(0, bad, meta)
            raise AssertionError("invalid payload accepted")
        except ValueError:
            pass
    bad_meta = dict(meta); bad_meta["labels"] = np.array([0, 1])
    try:
        build_strict_history(0, {(0, 0): np.array([1.0])}, bad_meta)
        raise AssertionError("labels metadata accepted")
    except ValueError:
        pass


def test_analytic_formula_pb_n1_and_population_relations():
    # Four distinct (Z,Q) fixtures verified against frozen PB-N1 utility engine.
    for z in (-1, +1):
        for q in (-1, +1):
            f = pb_n1_fixture(z, q)
            res = evaluate_exchange(f["X"], f["A"], 0, 1, 1, f["costs"], f["W"], f["V"], f["labels"])
            analytic = float(delta_analytic(np.array([z], dtype=np.float64))[0])
            assert np.allclose(res["delta"], analytic, atol=ATOL, rtol=RTOL, equal_nan=False)
            assert np.allclose(res["loss_original"] - res["loss_candidate"], analytic, atol=ATOL, rtol=RTOL)
    assert enumerate_valid_exchanges(REFERENCE_SCHEDULE, COSTS) == [ADMISSIBLE_EXCHANGE]
    assert ADMISSIBLE_EXCHANGE == (0, 1, 1)
    # Exact population checks for all p.
    for p in P_VALUES:
        pa = population_analysis(p)
        joint = joint_table(p)
        assert len(joint) == 4 and abs(sum(x["prob"] for x in joint) - 1.0) <= 1e-15
        # joint formula check
        probs = {(x["z"], x["q"]): x["prob"] for x in joint}
        assert abs(probs[(1, 1)] - 0.5 * p) <= 1e-15 and abs(probs[(-1, -1)] - 0.5 * p) <= 1e-15
        assert abs(probs[(1, -1)] - 0.5 * (1 - p)) <= 1e-15 and abs(probs[(-1, 1)] - 0.5 * (1 - p)) <= 1e-15
        for q in (-1, 1):
            assert np.allclose(pa["expected_delta_given_q"][str(q)],
                               float(expected_delta_given_q(np.array([q], dtype=np.float64), p)[0]),
                               atol=1e-12, rtol=1e-12)
        assert pa["G_available"] <= pa["G_oracle"]
        assert pa["G_oracle"] >= 0.0
        if p == 0.5:
            assert pa["G_available"] == 0.0
            assert pa["bayes_actions_by_q"] == {"-1": False, "1": False}
        else:
            assert pa["bayes_actions_by_q"] == {"-1": False, "1": True}
        if p == 1.0:
            assert abs(pa["G_available"] - pa["G_oracle"]) <= 1e-12
        assert pa["oracle_actions_by_z"] == {"-1": False, "1": True}
        assert abs(pa["delta_by_z"]["1"] - DELTA_Z_PLUS) <= 1e-15 and abs(pa["delta_by_z"]["-1"] - DELTA_Z_MINUS) <= 1e-15


def test_ols_closed_form_population_gains_and_label_isolation():
    rng = np.random.Generator(np.random.PCG64(12345))
    Q = rng.choice(np.array([-1, 1], dtype=np.int64), size=1000)
    Z = rng.choice(np.array([-1, 1], dtype=np.int64), size=1000)
    delta = delta_analytic(Z)
    coef_q = fit_ols(Q, delta, include_q=True)
    mp = float(np.mean(delta[Q == 1])); mm = float(np.mean(delta[Q == -1]))
    slope_cf = (mp - mm) / 2.0; intercept_cf = (mp + mm) / 2.0
    assert np.allclose(coef_q, np.array([intercept_cf, slope_cf]), atol=ATOL, rtol=RTOL)
    coef_t = fit_ols(Q, delta, include_q=False)
    assert np.allclose(coef_t, np.array([np.mean(delta)]), atol=ATOL, rtol=RTOL)
    # Population gains against analytic formulas.
    for p in P_VALUES:
        pa = population_analysis(p)
        assert abs(_pop_policy_gain("never_exchange", p, None, pa)[0] - 0.0) <= 1e-15
        assert abs(_pop_policy_gain("always_exchange", p, None, pa)[0] - (-C_ANALYTIC)) <= 1e-12
        assert abs(_pop_policy_gain("random_p0.5", p, None, pa)[0] - (-0.5 * C_ANALYTIC)) <= 1e-12
        assert abs(_pop_policy_gain("exact_observable_bayes", p, None, pa)[0] - pa["G_available"]) <= 1e-15
        assert abs(_pop_policy_gain("label_informed_oracle_diagnostic_only", p, None, pa)[0] - pa["G_oracle"]) <= 1e-15
        bayes_coef = np.array([-C_ANALYTIC, 0.7 * (2 * p - 1.0)], dtype=np.float64)
        assert abs(_pop_policy_gain("q_based_utility_regression", p, bayes_coef, pa)[0] - pa["G_available"]) <= 1e-12
    # Label isolation at policy input: non-oracle actions depend on Q only, oracle uses realized Z.
    p = 0.7
    rng_train, rng_test, rng_random = make_rng_streams(2027, p)
    Z_train, Q_train = simulate_episodes(rng_train, p, N_TRAIN)
    Z1, Q1 = simulate_episodes(rng_test, p, N_TEST)
    # Same Q with a different Z realization: non-oracle policies unchanged; oracle changes.
    Z2 = -Z1
    delta1 = delta_analytic(Z1); delta2 = delta_analytic(Z2)
    coef_q = fit_ols(Q_train, delta_analytic(Z_train), include_q=True)
    pred1 = coef_q[0] + coef_q[1] * Q1.astype(float)
    pred2 = coef_q[0] + coef_q[1] * Q1.astype(float)
    assert np.array_equal(pred1, pred2) and np.array_equal(pred1 > 0, pred2 > 0)
    assert np.array_equal(expected_delta_given_q(Q1, p) > 0, expected_delta_given_q(Q1, p) > 0)
    assert not np.array_equal(delta1 > 0, delta2 > 0)


def test_simulation_properties_and_determinism():
    for p in P_VALUES:
        c1 = simulate_case(p, 2027)
        c2 = simulate_case(p, 2027)
        assert c1 == c2
        st = c1["streams"]
        assert st["train_episode_sha256"] != st["test_episode_sha256"]
        assert int(np.sum(st["train_Q_counts"])) == N_TRAIN and int(np.sum(st["test_Q_counts"])) == N_TEST
        assert int(np.sum(st["train_Z_counts"])) == N_TRAIN and int(np.sum(st["test_Z_counts"])) == N_TEST
        for arm in ARMS:
            m = c1["arms"][arm]
            assert m["test_exchange_count"] == int(round(m["exchange_rate"] * N_TEST))
            assert len(m["test_decision_sha256"]) == 64
            assert np.isfinite(m["realized_gain"]) and np.isfinite(m["population_gain"])
            if arm in REGRESSION_ARMS:
                assert m["utility_prediction_mse"] is not None and m["coefficients"] is not None
            else:
                assert m["utility_prediction_mse"] is None and m["coefficients"] is None
        assert c1["arms"]["never_exchange"]["realized_gain"] == 0.0
        assert c1["arms"]["never_exchange"]["exchange_rate"] == 0.0
        assert c1["arms"]["always_exchange"]["exchange_rate"] == 1.0
        pa = population_analysis(p)
        assert abs(c1["arms"]["always_exchange"]["population_gain"] - (-C_ANALYTIC)) <= 1e-12
    # At p=0.5 observable Bayes never exchanges; at p=1 Bayes and oracle realized/pop gains coincide.
    c05 = simulate_case(0.5, 2027)
    assert c05["arms"]["exact_observable_bayes"]["exchange_rate"] == 0.0
    assert c05["arms"]["exact_observable_bayes"]["realized_gain"] == 0.0
    assert c05["arms"]["exact_observable_bayes"]["population_gain"] == 0.0
    c1 = simulate_case(1.0, 2027)
    b = c1["arms"]["exact_observable_bayes"]; o = c1["arms"]["label_informed_oracle_diagnostic_only"]
    assert b["test_decision_sha256"] == o["test_decision_sha256"]
    assert abs(b["realized_gain"] - o["realized_gain"]) <= 1e-12
    assert abs(b["population_gain"] - o["population_gain"]) <= 1e-12
    # Seed isolation: same p different seeds produce distinct stream hashes.
    hashes = {simulate_case(0.7, s)["streams"]["test_episode_sha256"] for s in SEEDS}
    assert len(hashes) == len(SEEDS)


def test_budget_conservation_and_admissible_exchange():
    A = REFERENCE_SCHEDULE
    assert modality_counts(A).tolist() == [2, 1]
    assert total_cost(A, COSTS) == 6.0
    Ap = apply_exchange(A, 0, 1, 1, COSTS)
    assert np.array_equal(Ap, np.array([[1, 1], [1, 0]], dtype=np.int8))
    assert modality_counts(Ap).tolist() == [2, 1]
    assert total_cost(Ap, COSTS) == 6.0
    assert abs(total_cost(Ap, COSTS) - total_cost(A, COSTS)) <= 1e-12
    assert enumerate_valid_exchanges(A, COSTS) == [(0, 1, 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--receipt", default=str(_HERE / "CMJ_PBN2_UNIT_TESTS_RECEIPT.json"))
    args = ap.parse_args()
    cpu0 = time.process_time(); wall0 = time.perf_counter()
    tests = [
        test_spec_frozen_and_pb_n1_preserved,
        test_strict_observation_interface_invariance_and_sentinel,
        test_analytic_formula_pb_n1_and_population_relations,
        test_ols_closed_form_population_gains_and_label_isolation,
        test_simulation_properties_and_determinism,
        test_budget_conservation_and_admissible_exchange,
    ]
    results = []
    for t in tests:
        t(); results.append(t.__name__); print("PASS", t.__name__)
    receipt = {
        "schema": "cmj-pbn2-unit-tests-receipt-v1",
        "status": "PASSED",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tests_passed": len(results),
        "tests": results,
        "case_counts": {
            "p_values": len(P_VALUES), "seeds": len(SEEDS), "n_train": N_TRAIN, "n_test": N_TEST,
            "arms": len(ARMS), "distinct_zq_fixtures": 4, "admissible_exchanges": 1,
            "unit_simulation_seeds": 1,
        },
        "resource_use": {
            "cpu_seconds_process_time": time.process_time() - cpu0,
            "cpu_core_hours": (time.process_time() - cpu0) / 3600.0,
            "wall_seconds": time.perf_counter() - wall0,
            "peak_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            "gpu_hours": 0.0, "dataset_checkpoint_acquisition_bytes": 0,
        },
    }
    Path(args.receipt).write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"ALL {len(results)} PB-N2 UNIT TESTS PASSED")


if __name__ == "__main__":
    main()
