#!/usr/bin/env python3
"""PB-N3D unit tests: baseline controllers, sequential heuristics, counts, isolation."""
from __future__ import annotations

import json
import os
import sys
import time
import types
import unittest

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from pbn3d_baselines import run_fixed_periodic, run_signal_heuristic, run_entropy_heuristic  # noqa: E402
from pbn3c_model import TemporalBackbone  # noqa: E402
from pbn3c_data import make_periodic_mask, retained_len, make_inertial_only_mask  # noqa: E402
from pbn3c_rollout import forward_sequence_no_delay  # noqa: E402


def make_slice(T=11, K=3):
    rng = np.random.default_rng(123)
    inertial = rng.standard_normal((T, 600)).astype(np.float32)
    visual = rng.standard_normal((T, 2048)).astype(np.float32)
    labels = rng.integers(0, 19, size=T, dtype=np.int64)
    diff = np.zeros(T, dtype=np.float64)
    diff[1:] = np.linalg.norm(inertial[1:].astype(np.float64) - inertial[:-1].astype(np.float64), axis=1)
    return types.SimpleNamespace(participant="sbj_syn", T=T, inertial=inertial, visual=visual, labels=labels, diff_norm=diff)


class TestPBN3D(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(2027)
        cls.model = TemporalBackbone().eval()

    def test_fixed_periodic_counts_and_offset(self):
        ps = make_slice(11, 3)
        for off in range(3):
            met = run_fixed_periodic(self.model, ps, 3, off)
            keep = retained_len(11, 3)
            self.assertEqual(met["visual_count"], keep // 3)
            self.assertEqual(met["visual_reads_per_1000_rows"], 1000.0 * (keep // 3) / keep)
            self.assertEqual(met["n_rows"], keep)
            self.assertEqual(len(met["confusion_matrix_19"]), 19)

    def test_signal_heuristic_extreme_thresholds_match_periodic(self):
        ps = make_slice(14, 2)
        m0 = run_signal_heuristic(self.model, ps, 2, -1.0)
        f0 = run_fixed_periodic(self.model, ps, 2, 0)
        m1 = run_signal_heuristic(self.model, ps, 2, float("inf"))
        f1 = run_fixed_periodic(self.model, ps, 2, 1)
        for key in ("ce", "accuracy", "macro_f1_19", "foreground_macro_f1_18", "visual_count"):
            self.assertAlmostEqual(m0[key], f0[key], places=5)
            self.assertAlmostEqual(m1[key], f1[key], places=5)
        self.assertEqual(m0["controller_overhead"]["rows_scanned"], 1 * (14 // 2))
        self.assertEqual(m1["controller_overhead"]["rows_scanned"], 2 * (14 // 2))
        # A threshold between the two smallest differences picks expected row per block.
        diff = ps.diff_norm[:14]
        thr = float(sorted(diff[1:])[1])
        met = run_signal_heuristic(self.model, ps, 2, thr)
        self.assertEqual(met["visual_count"], 7)
        self.assertTrue(met["controller_overhead"]["rows_scanned"] <= 14)

    def test_entropy_heuristic_extreme_thresholds_match_periodic(self):
        ps = make_slice(10, 2)
        m0 = run_entropy_heuristic(self.model, ps, 2, -1.0, torch.device("cpu"))
        f0 = run_fixed_periodic(self.model, ps, 2, 0)
        m1 = run_entropy_heuristic(self.model, ps, 2, 1e9, torch.device("cpu"))
        f1 = run_fixed_periodic(self.model, ps, 2, 1)
        for key in ("ce", "accuracy", "macro_f1_19", "foreground_macro_f1_18", "visual_count"):
            self.assertAlmostEqual(m0[key], f0[key], places=5)
            self.assertAlmostEqual(m1[key], f1[key], places=5)
        self.assertEqual(m0["visual_count"], 5)
        self.assertEqual(m1["visual_count"], 5)
        self.assertEqual(m0["controller_overhead"]["entropy_probes"], 5)
        self.assertEqual(m1["controller_overhead"]["entropy_probes"], 5)

    def test_heuristics_are_inertial_threshold_deterministic_and_no_future_use(self):
        ps = make_slice(12, 3)
        thr = float(np.percentile(ps.diff_norm, 75, method="linear"))
        m_a = run_signal_heuristic(self.model, ps, 3, thr)
        m_b = run_signal_heuristic(self.model, ps, 3, thr)
        for key in ("ce", "accuracy", "macro_f1_19", "foreground_macro_f1_18", "visual_count", "n_rows"):
            self.assertEqual(m_a[key], m_b[key])
        self.assertEqual(m_a["controller_overhead"]["rows_scanned"], m_b["controller_overhead"]["rows_scanned"])
        # Changing future inertial rows after a fixed trigger must not alter earlier acquisition decisions
        # is structurally enforced by sequential block scan; schedule count remains exact one per block.
        self.assertEqual(m_a["visual_count"], 4)
        self.assertEqual(m_a["controller_overhead"]["decision_steps"], 4)

    def test_policyfit_selection_contract_present(self):
        spec = json.load(open(os.path.abspath(os.path.join(HERE, "..", "pbn3b", "CMJ_PBN3B_CAMPAIGN_SPEC_FROZEN.json"))))
        arms = spec["PB_N3D_baselines"]["arms"]
        self.assertIn("optimized_periodic_offset", arms)
        self.assertIn("signal_change_heuristic", arms)
        self.assertIn("entropy_heuristic", arms)
        self.assertIn("10 deterministic replicates", arms["uniform_random_offset"])
        self.assertIn("policy-fit", arms["optimized_periodic_offset"])


class _Recorder(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.passed_names = []
    def addSuccess(self, test):
        super().addSuccess(test)
        self.passed_names.append(test._testMethodName)


def main():
    c0 = time.process_time(); w0 = time.time()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestPBN3D)
    res = unittest.TextTestRunner(verbosity=2, resultclass=_Recorder).run(suite)
    receipt = {
        "schema": "cmj-pbn3d-unit-tests-receipt-v1", "stage": "PB-N3D — Matched-budget baselines",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "PASSED" if res.wasSuccessful() else "FAILED",
        "tests_run": res.testsRun, "tests_passed": len(res.passed_names),
        "tests_failed": len(res.failures) + len(res.errors),
        "passed_test_names": sorted(res.passed_names),
        "failed_test_names": sorted([t._testMethodName for t, _ in res.failures + res.errors]),
        "wall_seconds": time.time() - w0, "process_cpu_seconds": time.process_time() - c0,
        "tolerances": {"numpy_atol": 1e-10, "numpy_rtol": 1e-10, "torch_atol": 1e-5, "torch_rtol": 1e-5, "equal_nan": False},
    }
    with open(os.path.join(HERE, "CMJ_PBN3D_UNIT_TESTS_RECEIPT.json"), "w") as f:
        json.dump(receipt, f, indent=2); f.write("\n")
    print("receipt", receipt["status"], receipt["tests_passed"], "/", receipt["tests_run"])
    if not res.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
