#!/usr/bin/env python3
"""PB-N1 synthetic unit tests (NumPy/Python only, no real data)."""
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
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from pbn1_history import build_history
from pbn1_predictor import generate_fixture, per_step_cross_entropy, predict_logits, sequence_loss
from pbn1_schedule import (
    apply_exchange,
    enumerate_valid_exchanges,
    is_valid_exchange,
    modality_counts,
    periodic_schedule,
    total_cost,
)
from pbn1_utility import baseline_evaluation, evaluate_exchange, exhaustive_exchange_utilities

ATOL = 1e-10
RTOL = 1e-10
COST_TOL = 1e-12
ZERO_TOL = 1e-12
PRIMARY = dict(T=48, M=3, D=8, H=16, C=4, costs=[1.0, 4.0, 10.0], strides=[1, 4, 6], phases=[0, 0, 0])
TINY = dict(T=6, M=3, D=2, H=3, C=3, costs=[1.0, 3.0, 7.0], strides=[1, 2, 3], phases=[0, 0, 0], seed=2027)
SEEDS = [2027, 2028, 2029]


def _primary(seed, **over):
    cfg = dict(PRIMARY)
    cfg.update(over)
    A = periodic_schedule(cfg["T"], cfg["M"], cfg["strides"], cfg["phases"])
    fix = generate_fixture(seed, cfg["T"], cfg["M"], cfg["D"], cfg["H"], cfg["C"])
    return cfg, A, fix


def test_spec_frozen():
    spec = json.loads((_HERE / "CMJ_PBN1_SPEC_FROZEN.json").read_text())
    assert spec["schema"] == "cmj-pbn1-spec-v1" and spec["status"] == "FROZEN_BEFORE_EXECUTION"
    assert spec["fixtures"]["primary"]["seeds"] == SEEDS
    assert spec["tolerances"]["independent_replay"].startswith("np.allclose")


def test_cost_and_count_conservation():
    for seed in SEEDS:
        cfg, A, fix = _primary(seed)
        assert A.shape == (48, 3) and np.array_equal(A[:, 0], np.ones(48, dtype=np.int8))
        counts = modality_counts(A)
        assert counts.tolist() == [48, 12, 8]
        cost = total_cost(A, cfg["costs"])
        assert abs(cost - (48 * 1 + 12 * 4 + 8 * 10)) <= COST_TOL
        trips = enumerate_valid_exchanges(A, cfg["costs"])
        assert len(trips) == 338
        for (t, s, m) in trips:
            Ap = apply_exchange(A, t, s, m, cfg["costs"])
            assert np.array_equal(np.sum(Ap, axis=0, dtype=np.int64), counts)
            assert np.array_equal(Ap[:, 0], A[:, 0])
            assert np.array_equal(Ap[:t, :], A[:t, :])
            assert abs(total_cost(Ap, cfg["costs"]) - cost) <= COST_TOL
            assert set(np.unique(Ap)).issubset({0, 1})
            diff = np.argwhere(Ap != A)
            assert diff.tolist() == [[t, m], [s, m]]
            assert int(Ap[t, m]) == 1 and int(Ap[s, m]) == 0


def test_invalid_action_rejection():
    A = np.array([[1, 0], [1, 0], [1, 0], [1, 1]], dtype=np.int8)
    costs = [1.0, 4.0]
    assert is_valid_exchange(A, 1, 3, 1, costs)
    assert np.array_equal(apply_exchange(A, 1, 3, 1, costs), np.array([[1, 0], [1, 1], [1, 0], [1, 0]], dtype=np.int8))
    invalid = [
        (0, 3, 0),  # cheap modality m=0
        (3, 1, 1),  # t>s
        (1, 1, 1),  # t==s
        (-1, 3, 1),
        (1, 4, 1),
        (1, 3, 2),
        (3, 3, 1),
        (0, 2, 1),  # A[s,m]==0
        (1, 2, 1),
        (True, 3, 1),
    ]
    for (t, s, m) in invalid:
        assert not is_valid_exchange(A, t, s, m, costs), (t, s, m)
        try:
            apply_exchange(A, t, s, m, costs)
            raise AssertionError(f"expected ValueError for {(t, s, m)}")
        except ValueError:
            pass
    # Malformed masks/costs are rejected.
    for badA in [np.array([[1, 2], [1, 0]], dtype=np.int8), np.array([1, 0]), np.array([[1.5, 0.0]])]:
        try:
            enumerate_valid_exchanges(badA, costs)
            raise AssertionError("bad mask accepted")
        except ValueError:
            pass
    for badc in [[1.0, 0.0], [1.0, -2.0], [1.0, np.nan], [1.0]]:
        try:
            apply_exchange(A, 1, 3, 1, badc)
            raise AssertionError("bad costs accepted")
        except ValueError:
            pass
    # Input mask not mutated by valid application.
    before = A.copy()
    _ = apply_exchange(A, 1, 3, 1, costs)
    assert np.array_equal(A, before)


def test_history_invariance_to_future_unobserved_payload_perturbations():
    cfg, A, fix = _primary(2027)
    t = 10
    ref = periodic_schedule(48, 3, [1, 4, 6], [0, 0, 0])
    h0 = build_history(fix["X"], A, ref, cfg["costs"], t)
    assert set(h0.keys()) == {"t", "obs", "mask", "times", "costs", "reference_schedule"}
    assert h0["obs"].shape == (t + 1, 3, 8) and h0["mask"].shape == (t + 1, 3)
    assert h0["times"].tolist() == list(range(t + 1))
    assert np.array_equal(h0["mask"][:, 0], np.ones(t + 1, dtype=np.int8))
    assert np.all(h0["mask"][t, 1:] == 0)
    # Perturb future payload (all modalities) and unacquired expensive payload <= t.
    Xp = fix["X"].copy()
    Xp[t + 1:, :, :] += 123456.789
    Xp[:t, 1:, :] = np.where(A[:t, 1:, None] == 0, Xp[:t, 1:, :] + 9999.0, Xp[:t, 1:, :])
    Xp[t, 1:, :] += 7777.0  # current-time expensive is pre-decision excluded regardless of A[t,m]
    h1 = build_history(Xp, A, ref, cfg["costs"], t)
    for k in ["obs", "mask", "times", "costs", "reference_schedule"]:
        assert np.array_equal(h0[k], h1[k]), k
    # Controls: observed cheap at t and acquired expensive before t do change history.
    Xc = fix["X"].copy(); Xc[t, 0, :] += 5.0
    hc = build_history(Xc, A, ref, cfg["costs"], t)
    assert not np.array_equal(h0["obs"], hc["obs"])
    # There is an acquired expensive observation before t for m=1 at time 4.
    assert int(A[4, 1]) == 1
    Xe = fix["X"].copy(); Xe[4, 1, :] += 5.0
    he = build_history(Xe, A, ref, cfg["costs"], t)
    assert not np.array_equal(h0["obs"], he["obs"])
    # No label argument exists on history/predictor entry points.
    assert "label" not in inspect.signature(build_history).parameters
    assert "label" not in inspect.signature(predict_logits).parameters


def test_predictor_invariance_to_masked_payload_changes():
    cfg, A, fix = _primary(2028)
    p0 = predict_logits(fix["X"], A, fix["W"], fix["V"])
    l0 = sequence_loss(p0["logits"], fix["labels"])
    Xp = fix["X"].copy()
    masked = (A == 0)
    # Perturb every masked payload slot with large finite values.
    Xp[masked, :] = 1.0e6 * np.arange(1, int(masked.sum()) * cfg["D"] + 1, dtype=np.float64).reshape(int(masked.sum()), cfg["D"])
    assert np.all(p0["masked_obs"][masked] == 0.0)
    p1 = predict_logits(Xp, A, fix["W"], fix["V"])
    l1 = sequence_loss(p1["logits"], fix["labels"])
    assert np.array_equal(p0["masked_obs"], p1["masked_obs"])
    assert np.array_equal(p0["hidden"], p1["hidden"])
    assert np.array_equal(p0["logits"], p1["logits"])
    assert l0 == l1
    # Control: perturbing an observed slot does change logits.
    Xo = fix["X"].copy()
    Xo[0, 0, :] += 1.0
    po = predict_logits(Xo, A, fix["W"], fix["V"])
    assert float(np.max(np.abs(po["logits"] - p0["logits"]))) > 0.0


def test_label_isolation():
    cfg, A, fix = _primary(2027)
    ref = periodic_schedule(48, 3, [1, 4, 6], [0, 0, 0])
    h = build_history(fix["X"], A, ref, cfg["costs"], 10)
    p = predict_logits(fix["X"], A, fix["W"], fix["V"])
    y1 = fix["labels"].copy()
    y2 = (y1 + 1) % cfg["C"]
    assert not np.array_equal(y1, y2)
    l1 = sequence_loss(p["logits"], y1)
    l2 = sequence_loss(p["logits"], y2)
    assert l1 != l2
    h2 = build_history(fix["X"], A, ref, cfg["costs"], 10)
    p2 = predict_logits(fix["X"], A, fix["W"], fix["V"])
    for k in ["obs", "mask", "times", "costs", "reference_schedule"]:
        assert np.array_equal(h[k], h2[k])
    assert np.array_equal(p["logits"], p2["logits"]) and np.array_equal(p["hidden"], p2["hidden"])
    assert "obs" in h and "labels" not in h and "logits" not in h


def test_identical_pre_exchange_logits():
    cfg, A, fix = _primary(2029)
    trips = enumerate_valid_exchanges(A, cfg["costs"])
    for (t, s, m) in trips[:12] + trips[-3:]:
        Ap = apply_exchange(A, t, s, m, cfg["costs"])
        p0 = predict_logits(fix["X"], A, fix["W"], fix["V"])
        p1 = predict_logits(fix["X"], Ap, fix["W"], fix["V"])
        assert np.array_equal(p0["logits"][:t], p1["logits"][:t])
        assert np.array_equal(p0["hidden"][:t], p1["hidden"][:t])
        if t < cfg["T"]:
            assert not np.array_equal(p0["logits"][t], p1["logits"][t])


def test_zero_information_modality_zero_exchange_utility():
    cfg, A, fix = _primary(2027)
    trips = enumerate_valid_exchanges(A, cfg["costs"])
    for zero_m in (1, 2):
        Xz = fix["X"].copy(); Xz[:, zero_m, :] = 0.0
        res = exhaustive_exchange_utilities(Xz, A, cfg["costs"], fix["W"], fix["V"], fix["labels"])
        subset = [r for r in res["exchanges"] if r["m"] == zero_m]
        assert len(subset) > 0
        max_abs = max(abs(r["delta"]) for r in subset)
        assert max_abs <= ZERO_TOL, (zero_m, max_abs)
        assert len(res["exchanges"]) == len(trips)


def test_hand_constructed_beneficial_and_harmful_exchanges():
    A = np.array([[1, 0], [1, 0], [1, 0], [1, 1]], dtype=np.int8)
    costs = [1.0, 4.0]
    X = np.zeros((4, 2, 1), dtype=np.float64)
    X[:, 1, 0] = 1.0
    W = np.zeros((2, 1, 1), dtype=np.float64)
    W[1, 0, 0] = 1.0
    V = np.array([[1.0, -1.0]], dtype=np.float64)
    y_b = np.zeros(4, dtype=np.int64)
    y_h = np.ones(4, dtype=np.int64)
    res_b = evaluate_exchange(X, A, 1, 3, 1, costs, W, V, y_b)
    res_h = evaluate_exchange(X, A, 1, 3, 1, costs, W, V, y_h)
    assert res_b["delta"] > 0.0 and res_b["loss_original"] > res_b["loss_candidate"]
    assert res_h["delta"] < 0.0 and res_h["loss_original"] < res_h["loss_candidate"]
    assert abs(res_b["delta"]) > 1e-6 and abs(res_h["delta"]) > 1e-6
    assert np.array_equal(res_b["candidate_mask"], np.array([[1, 0], [1, 1], [1, 0], [1, 0]], dtype=np.int8))
    assert abs(total_cost(res_b["candidate_mask"], costs) - total_cost(A, costs)) <= COST_TOL
    assert isinstance(is_valid_exchange(A, 1, 3, 1, costs), bool) and is_valid_exchange(A, 1, 3, 1, costs)


def test_recurrent_downstream_effects():
    cfg, A, fix = _primary(2027)
    t, s, m = 1, 4, 1
    assert is_valid_exchange(A, t, s, m, cfg["costs"])
    Ap = apply_exchange(A, t, s, m, cfg["costs"])
    p0 = predict_logits(fix["X"], A, fix["W"], fix["V"])
    p1 = predict_logits(fix["X"], Ap, fix["W"], fix["V"])
    # Downstream steps after s must differ due to recurrence (not local-only).
    assert s + 1 < cfg["T"]
    assert float(np.max(np.abs(p1["logits"][s + 1:] - p0["logits"][s + 1:]))) > 1e-9
    assert float(np.max(np.abs(p1["hidden"][s + 1:] - p0["hidden"][s + 1:]))) > 1e-9
    # Independently verify the recurrence equation for baseline and candidate.
    for p, mask in ((p0, A.astype(np.float64)), (p1, Ap.astype(np.float64))):
        hidden = np.zeros_like(p["hidden"])
        prev = np.zeros(p["hidden"].shape[1], dtype=np.float64)
        for ti in range(cfg["T"]):
            add = np.zeros_like(prev)
            for mi in range(cfg["M"]):
                add = add + (mask[ti, mi] * fix["X"][ti, mi]) @ fix["W"][mi]
            prev = 0.8 * prev + add
            hidden[ti] = prev
        assert np.allclose(hidden, p["hidden"], atol=ATOL, rtol=RTOL, equal_nan=False)
        assert np.allclose(hidden @ fix["V"], p["logits"], atol=ATOL, rtol=RTOL, equal_nan=False)


def test_exhaustive_tiny_sequence_enumeration_and_deterministic_replay():
    A = periodic_schedule(TINY["T"], TINY["M"], TINY["strides"], TINY["phases"])
    assert modality_counts(A).tolist() == [6, 3, 2]
    assert abs(total_cost(A, TINY["costs"]) - (6 * 1 + 3 * 3 + 2 * 7)) <= COST_TOL
    expected = []
    for s in range(TINY["T"]):
        for m in range(1, TINY["M"]):
            if A[s, m] == 1:
                for t in range(s):
                    if A[t, m] == 0:
                        expected.append((t, s, m))
    expected = sorted(expected, key=lambda x: (x[0], x[1], x[2]))
    assert enumerate_valid_exchanges(A, TINY["costs"]) == expected
    fix = generate_fixture(TINY["seed"], TINY["T"], TINY["M"], TINY["D"], TINY["H"], TINY["C"])
    r1 = exhaustive_exchange_utilities(fix["X"], A, TINY["costs"], fix["W"], fix["V"], fix["labels"])
    r2 = exhaustive_exchange_utilities(fix["X"], A, TINY["costs"], fix["W"], fix["V"], fix["labels"])
    assert r1["exchange_count"] == len(expected) > 0
    assert np.array_equal(r1["baseline_logits"], r2["baseline_logits"])
    assert r1["baseline_loss"] == r2["baseline_loss"]
    assert r1["exchanges"] == r2["exchanges"]
    for rec in r1["exchanges"]:
        assert np.isfinite(rec["delta"])
        assert abs(rec["delta"] - (rec["loss_original"] - rec["loss_candidate"])) <= 1e-12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--receipt", default=str(_HERE / "CMJ_PBN1_UNIT_TESTS_RECEIPT.json"))
    args = ap.parse_args()
    cpu0 = time.process_time(); wall0 = time.perf_counter()
    tests = [
        test_spec_frozen,
        test_cost_and_count_conservation,
        test_invalid_action_rejection,
        test_history_invariance_to_future_unobserved_payload_perturbations,
        test_predictor_invariance_to_masked_payload_changes,
        test_label_isolation,
        test_identical_pre_exchange_logits,
        test_zero_information_modality_zero_exchange_utility,
        test_hand_constructed_beneficial_and_harmful_exchanges,
        test_recurrent_downstream_effects,
        test_exhaustive_tiny_sequence_enumeration_and_deterministic_replay,
    ]
    results = []
    for t in tests:
        t()
        results.append(t.__name__)
        print("PASS", t.__name__)
    receipt = {
        "schema": "cmj-pbn1-unit-tests-receipt-v1",
        "status": "PASSED",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tests_passed": len(results),
        "tests": results,
        "case_counts": {
            "primary_seeds": 3,
            "primary_valid_exchanges_per_seed": 338,
            "zero_info_modality_controls": 2,
            "tiny_valid_exchanges": 5,
        },
        "tolerances": {"independent_replay_atol": ATOL, "independent_replay_rtol": RTOL, "cost_conservation_abs": COST_TOL, "zero_info_utility_abs": ZERO_TOL},
        "resource_use": {
            "cpu_seconds_process_time": time.process_time() - cpu0,
            "cpu_core_hours": (time.process_time() - cpu0) / 3600.0,
            "wall_seconds": time.perf_counter() - wall0,
            "peak_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            "gpu_hours": 0.0,
            "dataset_checkpoint_acquisition_bytes": 0,
        },
    }
    Path(args.receipt).write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"ALL {len(results)} PB-N1 UNIT TESTS PASSED")


if __name__ == "__main__":
    main()
