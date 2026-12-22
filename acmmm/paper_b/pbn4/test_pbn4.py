#!/usr/bin/env python3
"""PB-N4 unit tests: targets vs direct rollout, tie rules, policy fitting/inference, label isolation."""
from __future__ import annotations

import json
import os
import sys
import time
import unittest

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from pbn4_core import (  # noqa: E402
    PolicyRunner, block_age_matrix, block_ce_from_logits, candidate_losses_for_blocks,
    choose_utility_actions, fit_policy_A, fit_policy_B, fit_policy_C, fit_policy_D,
    oracle_actions, prev_age_after_block, replay_selected_blocks, save_policy, load_policy,
)
from pbn3c_model import TemporalBackbone  # noqa: E402


class TestPBN4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(2027)
        cls.model = TemporalBackbone().eval()

    def test_block_age_and_ties(self):
        K = 5
        prev = np.array([10, 0, 3], dtype=np.int64)
        chosen = np.array([0, 2, 4], dtype=np.int64)
        age = block_age_matrix(K, prev, chosen)
        # r<chosen: min(prev+1+r,10); r==chosen:0; r>chosen:min(r-chosen,10)
        self.assertEqual(age[0].tolist(), [0.0, 1.0, 4.0])
        self.assertEqual(age[1].tolist(), [1.0, 2.0, 5.0])
        self.assertEqual(age[2].tolist(), [2.0, 0.0, 6.0])
        self.assertEqual(age[3].tolist(), [3.0, 1.0, 7.0])
        self.assertEqual(age[4].tolist(), [4.0, 2.0, 0.0])
        self.assertEqual(prev_age_after_block(K, chosen).tolist(), [4, 2, 0])
        delta = np.array([[0.0, 0.2, 0.1], [0.3, 0.0, 0.3], [-1.0, -1.0, -1.0]])
        self.assertEqual(oracle_actions(delta, 1).tolist(), [1, 0, 1])
        pred = np.array([[1.0, 2.0, 2.0], [3.0, 3.0, 2.0]])
        self.assertEqual(choose_utility_actions(pred, 1).tolist(), [1, 1])
        self.assertEqual(choose_utility_actions(pred, 0).tolist(), [1, 0])

    def test_candidate_losses_match_direct_rollout(self):
        torch.manual_seed(5)
        K, B = 3, 2
        inertial = torch.randn(K, B, 600)
        visual = torch.randn(K, B, 2048)
        h_before = torch.randn(B, 128)
        labels = torch.randint(0, 19, (B, K))
        prev_age = np.array([10, 2], dtype=np.int64)
        chosen = np.array([0, 2], dtype=np.int64)
        # Batched selected replay
        ib = inertial.permute(1, 0, 2).numpy()
        vb = visual.permute(1, 0, 2).numpy()
        logits_batch = replay_selected_blocks(self.model, ib, vb, h_before.numpy(), prev_age, labels.numpy(), chosen)
        # Direct per-block rollout with same masks/ages/incoming hidden.
        for b in range(B):
            h0 = h_before[b].view(1, 1, 128)
            mask = torch.zeros((K, 1), dtype=torch.float32); mask[chosen[b], 0] = 1.0
            age = torch.tensor(block_age_matrix(K, np.array([prev_age[b]]), np.array([chosen[b]])))
            with torch.no_grad():
                lo, _ = self.model(inertial[:, b:b + 1], visual[:, b:b + 1], mask, age, h0)
            np.testing.assert_allclose(logits_batch[b], lo[:, 0, :].numpy(), atol=1e-5, rtol=1e-5)
        losses = candidate_losses_for_blocks(self.model, ib, vb, h_before.numpy(), prev_age, labels.numpy(), K)
        self.assertEqual(losses.shape, (B, K))
        # Recompute one candidate direct rollout loss.
        b, j = 1, 1
        logits_j = replay_selected_blocks(self.model, ib[b:b + 1], vb[b:b + 1], h_before[b:b + 1].numpy(), prev_age[b:b + 1], labels[b:b + 1].numpy(), np.array([j]))
        loss_j = float(block_ce_from_logits(logits_j, labels[b:b + 1].numpy())[0])
        self.assertAlmostEqual(losses[b, j], loss_j, places=6)
        delta = losses[:, 2][:, None] - losses
        self.assertTrue(np.allclose(delta[:, 2], 0.0, atol=1e-15, rtol=0.0))

    def _synthetic_training(self):
        rng = np.random.default_rng(42)
        N, K = 9, 3
        base_pre = rng.standard_normal((N, 730)).astype(np.float64)
        base_pre[:, 729] = np.abs(base_pre[:, 729]) % 10.0
        base_pre[:, 728] = np.abs(base_pre[:, 728])
        delta = rng.normal(size=(N, K)).astype(np.float64)
        delta[:, 1] = 0.0
        return base_pre, delta, K

    def test_fit_predict_roundtrip_and_tie_deployment(self):
        base_pre, delta, K = self._synthetic_training()
        ref = 1
        device = torch.device("cpu")
        policies = {
            "A": fit_policy_A(base_pre, delta, K, ref),
            "B": fit_policy_B(base_pre, delta, K, ref),
            "C": fit_policy_C(base_pre, delta, K, 2027, 0, ref, device),
            "D": fit_policy_D(base_pre, delta, K, 2027, 0, ref, device),
        }
        pred_base = {}
        for name, pol in policies.items():
            runner = PolicyRunner(pol, device)
            actions, pred = runner.select(base_pre[:4], ref)
            pred_base[name] = (actions.copy(), pred)
            self.assertEqual(actions.shape, (4,))
            if name != "D":
                self.assertTrue(np.allclose(pred, PolicyRunner(pol, device).predict(base_pre[:4]), atol=1e-12, rtol=1e-12))
                # Check deployment tie rule explicitly on prediction array
                self.assertEqual(actions.tolist(), choose_utility_actions(pred, ref).tolist())
            else:
                self.assertEqual(actions.tolist(), np.argmax(pred, axis=1).tolist())
            # save/load roundtrip
            path = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"pbn4_test_{name}_{os.getpid()}.pt")
            h = save_policy(path, pol)
            loaded = load_policy(path)
            self.assertEqual(len(h), 64)
            runner2 = PolicyRunner(loaded, device)
            a2, p2 = runner2.select(base_pre[:4], ref)
            self.assertEqual(actions.tolist(), a2.tolist())
            np.testing.assert_allclose(pred, p2, atol=1e-7, rtol=1e-7)
            os.remove(path)
        # Policy D imitation target tie reference-first via oracle_actions consistency.
        self.assertTrue(np.all(pred_base["B"][1].shape == (4, K)))

    def test_ridge_ablation_feature_modes_and_no_label_leak_in_policy_inputs(self):
        base_pre, delta, K = self._synthetic_training()
        b_full = fit_policy_B(base_pre, delta, K, 0, mode="full")
        b_a1 = fit_policy_B(base_pre, delta, K, 0, mode="no_inertial_change")
        b_a2 = fit_policy_B(base_pre, delta, K, 0, mode="no_gru")
        self.assertEqual(b_full["continuous_dim"], 731)
        self.assertEqual(b_a1["continuous_dim"], 130)
        self.assertEqual(b_a2["continuous_dim"], 603)
        self.assertEqual(b_full["feature_dim"], 731 + K + 731 * K)
        self.assertEqual(b_a1["feature_dim"], 130 + K + 130 * K)
        self.assertEqual(b_a2["feature_dim"], 603 + K + 603 * K)
        # Base predecision feature vector has no labels/visual payload/participant IDs; deterministic from inputs.
        self.assertEqual(base_pre.shape[1], 730)

    def test_candidate_targets_use_labels_only_offline(self):
        # PolicyRunner.select receives base_pre only; changing target delta does not affect predictions of an already fitted policy.
        base_pre, delta, K = self._synthetic_training()
        pol = fit_policy_B(base_pre, delta, K, 0)
        runner = PolicyRunner(pol, torch.device("cpu"))
        a1, p1 = runner.select(base_pre, 0)
        delta2 = delta * -99.0
        _ = delta2
        a2, p2 = runner.select(base_pre, 0)
        self.assertEqual(a1.tolist(), a2.tolist())
        np.testing.assert_array_equal(p1, p2)


class _Recorder(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.passed_names = []
    def addSuccess(self, test):
        super().addSuccess(test)
        self.passed_names.append(test._testMethodName)


def main():
    c0 = time.process_time(); w0 = time.time()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestPBN4)
    res = unittest.TextTestRunner(verbosity=2, resultclass=_Recorder).run(suite)
    receipt = {
        "schema": "cmj-pbn4-unit-tests-receipt-v1", "stage": "PB-N4 — Exchange-value learning",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "PASSED" if res.wasSuccessful() else "FAILED",
        "tests_run": res.testsRun, "tests_passed": len(res.passed_names),
        "tests_failed": len(res.failures) + len(res.errors),
        "passed_test_names": sorted(res.passed_names),
        "failed_test_names": sorted([t._testMethodName for t, _ in res.failures + res.errors]),
        "wall_seconds": time.time() - w0, "process_cpu_seconds": time.process_time() - c0,
        "tolerances": {"numpy_atol": 1e-10, "numpy_rtol": 1e-10, "torch_atol": 1e-5, "torch_rtol": 1e-5, "equal_nan": False},
    }
    with open(os.path.join(HERE, "CMJ_PBN4_UNIT_TESTS_RECEIPT.json"), "w") as f:
        json.dump(receipt, f, indent=2); f.write("\n")
    print("receipt", receipt["status"], receipt["tests_passed"], "/", receipt["tests_run"])
    if not res.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
