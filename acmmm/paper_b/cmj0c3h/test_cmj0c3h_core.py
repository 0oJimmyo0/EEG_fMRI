#!/usr/bin/env python3
"""CMJ-0C3-H-E core/fixture tests (synthetic only; no private data/labels)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import cmj0c3h_common as C  # noqa: E402


def test_action_order():
    assert len(C.PRIMARY_ACTIONS) == 21 and len(set(C.PRIMARY_ACTIONS)) == 21
    assert C.ALL_ACTION_NAMES[:21] == C.PRIMARY_ACTIONS
    assert C.ALL_ACTION_NAMES[21:] == ["mean_impute__EEG", "mean_impute__EOG", "mean_impute__EMG", "mean_impute__ECG"]
    assert C.PRIMARY_ACTIONS[0] == "source_only"
    assert C.PRIMARY_ACTIONS[1:6] == ["mask__EEG", "full_replace__EEG", "partial__EEG__a025", "partial__EEG__a050", "partial__EEG__a075"]
    assert len(C.INTERIOR_ACTION_NAMES) == 12
    assert C.action_for("partial", "EOG", 0.5) == "partial__EOG__a050"


def test_participant_metrics_reference():
    y = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    p = np.array([0, 1, 1, 1, 2, 0], dtype=np.int64)
    m = C.participant_metrics(y, p)
    # class0 tp1 fp1 fn1 -> 0.5; class1 tp2 fp1 fn0 -> 0.8; class2 tp1 fp0 fn1 -> 2/3
    assert abs(m["primary"] - (0.5 + 0.8 + 2 / 3) / 3) < 1e-12
    assert abs(m["accuracy"] - 4 / 6) < 1e-12
    assert abs(m["per_class"][0] - 0.5) < 1e-12 and abs(m["per_class"][1] - 0.8) < 1e-12
    # Constant prediction / absent classes: primary mean over present true classes only.
    y2 = np.array([1, 1, 1], dtype=np.int64); p2 = np.array([1, 1, 1], dtype=np.int64)
    m2 = C.participant_metrics(y2, p2)
    assert m2["primary"] == 1.0 and m2["per_class"][0] == 0.0 and m2["n1"] == 1.0


def test_ce_natural_log():
    lg = np.zeros((2, 5), dtype=np.float32)
    ce = C.ce_epoch_nats(lg, np.array([0, 3]))
    assert np.allclose(ce, np.log(5.0), atol=1e-12)
    lg2 = np.array([[10.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    ce2 = C.ce_epoch_nats(lg2, np.array([1]))[0]
    expected = 10.0 + np.log1p(4.0 * np.exp(-10.0))
    assert abs(ce2 - expected) < 1e-10


def test_bootstrap_shared_idx():
    idx = C.make_bootstrap_idx()
    assert idx.shape == (10000, 20) and idx.min() >= 0 and idx.max() <= 19
    vals = np.arange(20, dtype=np.float64)
    ci = C.bootstrap_mean_ci(vals, idx)
    assert abs(ci["point_estimate"] - 9.5) < 1e-12
    assert ci["ci_95"][0] < ci["point_estimate"] < ci["ci_95"][1]


def test_interior_and_global_selection_reference():
    # 5 participants, 2 streams, 1 seed, 3 actions (0 source, 1 partial a025, 2 full).
    F = np.zeros((3, 2, 1, 5), dtype=np.float64)
    F[0, :, 0, :] = 0.5
    F[1, 0, 0, :] = 0.8  # interior best on stream0
    F[2, 0, 0, :] = 0.6
    F[1, 1, 0, :] = 0.4
    F[2, 1, 0, :] = 0.7
    # Manual leave-one-participant-out selection on stream0 should pick action1; stream1 action2.
    for p in range(5):
        mask = np.ones(5, dtype=bool); mask[p] = False
        a0 = int(np.argmax(F[:, 0, 0, mask].mean(axis=1)))
        a1 = int(np.argmax(F[:, 1, 0, mask].mean(axis=1)))
        assert a0 == 1 and a1 == 2
    # Selection-recomputed bootstrap shape and selected action determinism.
    counts = np.array([[5, 0, 0, 0, 0], [1, 1, 1, 1, 1]], dtype=np.float64)
    out = C.selection_recomputed_stats(F, np.zeros((2, 1, 5)), counts, higher_better=True)
    assert out["selected_action"].shape == (2, 2, 1)
    assert out["selected_action"][0, 0, 0] == 1 and out["selected_action"][0, 1, 0] == 2
    assert abs(out["selected_score"][0, 0, 0] - 0.8) < 1e-12


def test_classification_rule():
    s = C.classify_headroom(False, False, False, True, True)
    assert s == "ORACLE_ONLY_HEADROOM — PRACTICAL OPPORTUNITY_NOT_QUALIFIED"
    assert C.classify_headroom(False, False, False, True, False) == "NO_QUALIFIED_HEADROOM"
    assert C.classify_headroom(True, False, False, True, True).startswith("HEADROOM_SIGNAL_DETECTED")


def test_action_formula_endpoints():
    # Pure algebra endpoint check for linear latent interpolation.
    rng = np.random.default_rng(1)
    obs = rng.normal(size=(4, 128)).astype(np.float32)
    pred = rng.normal(size=(4, 128)).astype(np.float32)
    for alpha, expected in ((0.0, obs), (1.0, pred)):
        got = (1.0 - alpha) * obs + alpha * pred
        assert np.allclose(got, expected, atol=0.0, rtol=0.0)
    # Mask fusion weights reference: excluding modality m gives exactly zero contribution from m.
    scores = np.array([[1.0, 2.0, 0.0, -1.0]], dtype=np.float64)
    keep = [0, 2, 3]
    w = C.softmax_np(scores[:, keep])
    assert np.allclose(w.sum(axis=1), 1.0)
    # Confirm full softmax would weight excluded modality differently.
    assert not np.allclose(C.softmax_np(scores)[:, keep], w)


def test_amended_historical_parity_criterion():
    # Amended V2 criterion: allclose(atol=1e-5, rtol=1e-6, equal_nan=False) + max_abs<=3e-5 + exact argmax.
    # At |logit|=20, tolerance = 1e-5 + 1e-6*20 = 3e-5.
    b = np.array([[20.0, -20.0, 1.0, 2.0]], dtype=np.float32)
    a_ok = np.array([[20.0 + 1.5e-5, -20.0 - 1.5e-5, 1.0, 2.0]], dtype=np.float32)
    m = C.historical_parity_metrics(a_ok, b, return_abs_diff=True)
    assert m["allclose_atol_1e-5_rtol_1e-6_equal_nan_false"] and m["max_abs"] <= C.HIST_PARITY_MAX_ABS
    assert m["argmax_mismatch"] == 0 and m["passed"] and m["normalized_tolerance_violation_count"] == 0
    g = C.new_historical_parity_group(); C.accumulate_historical_parity_group(g, m)
    gf = C.finalize_historical_parity_group(g)
    assert gf["checks"] == 1 and gf["passed"] and gf["max_abs"] > 0 and "p99" in gf["percentiles"]
    # Exceeds max_abs 3e-5 at large magnitude and relative tolerance at unit magnitude.
    a_bad1 = np.array([[20.0 + 4.0e-5, -20.0, 1.0, 2.0]], dtype=np.float32)
    assert not C.historical_parity_metrics(a_bad1, b)["passed"]
    a_bad2 = np.array([[20.0, -20.0, 1.0 + 1.5e-5, 2.0]], dtype=np.float32)
    mb = C.historical_parity_metrics(a_bad2, b)
    assert not mb["allclose_atol_1e-5_rtol_1e-6_equal_nan_false"] and not mb["passed"]
    # Exact argmax mismatch fails even if differences are tiny.
    b2 = np.array([[1.0, 1.000001, 0.0, 0.0]], dtype=np.float32)
    a2 = np.array([[1.000001, 1.0, 0.0, 0.0]], dtype=np.float32)
    m2 = C.historical_parity_metrics(a2, b2)
    assert m2["argmax_mismatch"] > 0 and not m2["passed"]
    # Shape mismatch and non-finite logits fail closed.
    try:
        C.historical_parity_metrics(np.zeros((1, 5)), np.zeros((1, 4)))
        raise AssertionError("shape mismatch not rejected")
    except ValueError:
        pass
    try:
        C.historical_parity_metrics(np.array([[np.nan, 0.0]]), np.zeros((1, 2)))
        raise AssertionError("non-finite not rejected")
    except ValueError:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--receipt", default=None)
    args = ap.parse_args()
    tests = [test_action_order, test_participant_metrics_reference, test_ce_natural_log,
             test_bootstrap_shared_idx, test_interior_and_global_selection_reference,
             test_classification_rule, test_action_formula_endpoints,
             test_amended_historical_parity_criterion]
    results = []
    for t in tests:
        t()
        results.append(t.__name__)
        print("PASS", t.__name__)
    if args.receipt:
        import datetime, json
        Path(args.receipt).write_text(json.dumps({
            "schema": "cmj0c3h-core-tests-receipt-v1",
            "status": "PASSED",
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "tests_passed": len(results), "tests": results,
        }, indent=2) + "\n")
    print(f"ALL {len(results)} CORE TESTS PASSED")


if __name__ == "__main__":
    main()
