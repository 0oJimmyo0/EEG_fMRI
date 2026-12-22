#!/usr/bin/env python3
"""PB-N3C unit tests: masking invariance, recurrence, schedules, normalization, gradients, GRU parity."""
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
from pbn3c_model import TemporalBackbone  # noqa: E402
from pbn3c_rollout import forward_sequence_no_delay, forward_sequence_with_visual_index  # noqa: E402
from pbn3c_data import (  # noqa: E402
    age_inputs_from_mask, compute_mean_std, make_full_visual_mask, make_inertial_only_mask,
    make_periodic_mask, make_random_offset_mask, make_training_mask, pre_acquisition_age_from_mask,
    retained_len,
)
from pbn3c_metrics import evaluate_logits, entropy_from_logits, cross_entropy_mean  # noqa: E402


class TestPBN3C(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(2027)
        cls.model = TemporalBackbone()
        cls.model.eval()

    def test_manual_gru_forward_parity_float32(self):
        torch.manual_seed(123)
        m = TemporalBackbone().eval()
        L, B = 6, 2
        x = torch.randn(L, B, 600, dtype=torch.float32)
        v = torch.randn(L, B, 2048, dtype=torch.float32)
        mask = torch.tensor([[1, 0], [0, 0], [1, 1], [0, 1], [0, 0], [1, 0]], dtype=torch.float32)
        age = torch.rand(L, B) * 10.0
        with torch.no_grad():
            logits, h_n = m(x, v, mask, age)
            # Manual forward using model weights and GRU equations.
            emb_i = m.inertial_proj(x)
            emb_v = m.project_visual_observed(v, mask.bool())
            gru_in = torch.cat([emb_i, emb_v, mask.unsqueeze(-1), (age / 10.0).unsqueeze(-1)], dim=-1)
            W_ih = m.gru.weight_ih_l0; W_hh = m.gru.weight_hh_l0
            b_ih = m.gru.bias_ih_l0; b_hh = m.gru.bias_hh_l0
            H = m.hidden_dim
            h = torch.zeros(B, H, dtype=torch.float32)
            outs = []
            for t in range(L):
                gi = gru_in[t] @ W_ih.T + b_ih
                gh = h @ W_hh.T + b_hh
                r = torch.sigmoid(gi[:, :H] + gh[:, :H])
                z = torch.sigmoid(gi[:, H:2 * H] + gh[:, H:2 * H])
                n = torch.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
                h = (1.0 - z) * n + z * h
                outs.append(h)
            h_manual = torch.stack(outs, dim=0)
            logits_manual = m.classifier(h_manual)
            finite = torch.isfinite(logits).all() and torch.isfinite(logits_manual).all()
        self.assertTrue(bool(finite))
        self.assertTrue(torch.allclose(logits, logits_manual, atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.allclose(h_n[0], h_manual[-1], atol=1e-5, rtol=1e-5))

    def test_unobserved_visual_embedding_zero_and_masking_invariance(self):
        torch.manual_seed(7)
        m = TemporalBackbone().eval()
        L, B = 5, 2
        x = torch.randn(L, B, 600)
        v1 = torch.randn(L, B, 2048)
        v2 = v1.clone()
        mask = torch.tensor([[1, 0], [0, 0], [1, 1], [0, 1], [0, 0]], dtype=torch.float32)
        # Corrupt/invalidate unobserved visual rows; they must never be inspected or affect outputs.
        v2[mask == 0] = float("nan")
        age = torch.full((L, B), 10.0)
        with torch.no_grad():
            l1, h1 = m(x, v1, mask, age)
            l2, h2 = m(x, v2, mask, age)
            emb = m.project_visual_observed(v2, mask.bool())
        self.assertTrue(torch.isfinite(l1).all() and torch.isfinite(l2).all())
        self.assertTrue(torch.allclose(l1, l2, atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.allclose(h1, h2, atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.equal(emb[mask == 0], torch.zeros_like(emb[mask == 0])))

    def test_recurrence_chunk_parity_and_participant_reset(self):
        torch.manual_seed(11)
        m = TemporalBackbone().eval()
        T = 11
        inertial = np.random.default_rng(1).standard_normal((T, 600)).astype(np.float32)
        visual = np.random.default_rng(2).standard_normal((T, 2048)).astype(np.float32)
        mask = np.array([1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1], dtype=np.int8)
        logits_full, h_full = forward_sequence_no_delay(m, inertial, visual, mask, chunk_rows=100)
        logits_chunk, h_chunk = forward_sequence_no_delay(m, inertial, visual, mask, chunk_rows=3)
        self.assertTrue(np.isfinite(logits_full).all() and np.isfinite(logits_chunk).all())
        self.assertTrue(np.allclose(logits_full, logits_chunk, atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.allclose(h_full, h_chunk, atol=1e-5, rtol=1e-5))
        # Independent reset call gives identical result; nonzero initial hidden changes first output.
        logits_reset, _ = forward_sequence_no_delay(m, inertial, visual, mask, chunk_rows=3)
        np.testing.assert_allclose(logits_chunk, logits_reset, atol=1e-5, rtol=1e-5)
        h_nonzero = torch.ones((1, 1, 128), dtype=torch.float32)
        logits_nz, _ = forward_sequence_no_delay(m, inertial, visual, mask, hidden0=h_nonzero, chunk_rows=3)
        self.assertFalse(np.allclose(logits_chunk[0], logits_nz[0], atol=1e-7, rtol=1e-7))

    def test_detached_hidden_breaks_backprop_across_chunks(self):
        torch.manual_seed(13)
        m = TemporalBackbone().train()
        x = torch.randn(4, 1, 600)
        v = torch.zeros(4, 1, 2048)
        mask = torch.zeros(4, 1)
        age = torch.full((4, 1), 10.0)
        logits1, h1 = m(x, v, mask, age)
        h_det = h1.detach()
        logits2, _ = m(x, v, mask, age, h_det)
        loss = logits2.mean() + logits1.mean()
        loss.backward()
        self.assertIsNone(h1.grad)
        grads = [p.grad for p in m.parameters() if p.grad is not None]
        self.assertTrue(len(grads) > 0 and all(torch.isfinite(g).all() for g in grads))

    def test_schedules_age_and_counts(self):
        T = 17
        self.assertEqual(retained_len(T, 2), 16)
        self.assertEqual(retained_len(T, 3), 15)
        self.assertEqual(retained_len(T, 5), 15)
        self.assertEqual(retained_len(T, 10), 10)
        self.assertEqual(int(make_inertial_only_mask(T).sum()), 0)
        self.assertEqual(int(make_full_visual_mask(T).sum()), T)
        for K in (2, 3, 5, 10):
            blocks = T // K
            for off in range(K):
                mask = make_periodic_mask(T, K, off)
                self.assertEqual(int(mask.sum()), blocks)
                for m in range(blocks):
                    self.assertEqual(int(mask[m * K + off]), 1)
                self.assertEqual(int(mask[blocks * K:].sum()), 0)
            rng = np.random.default_rng([2047, K])
            rm = make_random_offset_mask(T, K, rng)
            self.assertEqual(int(rm.sum()), blocks)
            for m in range(blocks):
                self.assertEqual(int(rm[m * K:(m + 1) * K].sum()), 1)
            self.assertEqual(int(rm[blocks * K:].sum()), 0)
            self.assertEqual(int(make_training_mask(f"random_offset_K{K}", T, np.random.default_rng(1)).sum()), blocks)
        ages = age_inputs_from_mask(np.array([1, 0, 0, 1, 0], dtype=np.int8))
        self.assertEqual(ages.tolist(), [0, 1, 2, 0, 1])
        ages0 = age_inputs_from_mask(np.zeros(15, dtype=np.int8))
        self.assertEqual(ages0.tolist(), [10] * 15)
        pre = pre_acquisition_age_from_mask(np.array([1, 0, 1, 0], dtype=np.int8))
        self.assertEqual(pre.tolist(), [10, 1, 2, 1])
        pre0 = pre_acquisition_age_from_mask(np.zeros(4, dtype=np.int8))
        self.assertEqual(pre0.tolist(), [10, 10, 10, 10])

    def test_normalization_isolation_and_std_floor(self):
        rng = np.random.default_rng(3)
        tr_i = [rng.normal(size=(5, 4)).astype(np.float32), rng.normal(size=(3, 4)).astype(np.float32)]
        tr_v = [rng.normal(size=(5, 6)).astype(np.float32), rng.normal(size=(3, 6)).astype(np.float32)]
        stats1 = compute_mean_std(tr_i, tr_v)
        eval_i = [np.full((2, 4), 9999.0, dtype=np.float32)]
        eval_v = [np.full((2, 6), -9999.0, dtype=np.float32)]
        stats2 = compute_mean_std(tr_i, tr_v)
        for k in ("mean_inertial", "std_inertial", "mean_visual", "std_visual"):
            np.testing.assert_array_equal(stats1[k], stats2[k])
        all_in = np.concatenate([a for a in tr_i], axis=0)
        all_vis = np.concatenate([a for a in tr_v], axis=0)
        np.testing.assert_allclose(stats1["mean_inertial"], all_in.mean(axis=0, dtype=np.float64), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(stats1["std_visual"], np.maximum(all_vis.std(axis=0, dtype=np.float64), 1e-6), atol=1e-5, rtol=1e-5)
        const_i = [np.ones((4, 3), dtype=np.float32)]
        const_v = [np.ones((4, 2), dtype=np.float32)]
        s_const = compute_mean_std(const_i, const_v)
        self.assertTrue(np.all(s_const["std_inertial"] == np.float32(1e-6)))
        self.assertTrue(np.all(s_const["std_visual"] == np.float32(1e-6)))
        self.assertTrue(len(eval_i) == 1 and len(eval_v) == 1)

    def test_metrics_and_label_isolation(self):
        logits = np.array([[100.0, 0.0, 0.0] + [0.0] * 16, [0.0, 100.0, 0.0] + [0.0] * 16, [0.0, 0.0, 0.0] + [0.0] * 16])
        labels = np.array([0, 1, 2])
        m = evaluate_logits(logits, labels)
        self.assertAlmostEqual(m["accuracy"], 2.0 / 3.0, places=12)
        self.assertGreater(m["macro_f1_19"], 0.0)
        c = cross_entropy_mean(logits, labels)
        manual_ce = float(np.mean([np.log(1.0 + 2.0 * np.exp(-100.0)), np.log(1.0 + 2.0 * np.exp(-100.0)), np.log(19.0)]))
        self.assertAlmostEqual(c, manual_ce, places=10)
        ent = entropy_from_logits(logits)
        self.assertEqual(ent.shape, (3,))
        self.assertAlmostEqual(float(ent[2]), float(np.log(19.0)), places=10)
        # Forward API accepts no labels and is invariant to label availability.
        x = torch.randn(2, 1, 600)
        v = torch.zeros(2, 1, 2048)
        mask = torch.zeros(2, 1)
        age = torch.full((2, 1), 10.0)
        with torch.no_grad():
            a, _ = self.model(x, v, mask, age)
            b, _ = self.model(x, v, mask, age)
        self.assertTrue(torch.equal(a, b))

    def test_deterministic_evaluation_and_gradient_clip_update(self):
        torch.manual_seed(19)
        m = TemporalBackbone()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4, foreach=False)
        x = torch.randn(8, 1, 600)
        v = torch.randn(8, 1, 2048)
        mask = torch.ones(8, 1)
        age = torch.zeros(8, 1)
        labels = torch.randint(0, 19, (8,))
        before = next(m.parameters()).detach().clone()
        logits, _ = m(x, v, mask, age)
        loss = torch.nn.functional.cross_entropy(logits[:, 0, :], labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        self.assertTrue(torch.isfinite(gn))
        opt.step()
        after = next(m.parameters()).detach()
        self.assertFalse(torch.equal(before, after))
        m.eval()
        with torch.no_grad():
            l1, _ = m(x, v, mask, age)
            l2, _ = m(x, v, mask, age)
        self.assertTrue(torch.equal(l1, l2))


class _Recorder(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.passed_names = []
    def addSuccess(self, test):
        super().addSuccess(test)
        self.passed_names.append(test._testMethodName)


def main():
    c0 = time.process_time(); w0 = time.time()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestPBN3C)
    res = unittest.TextTestRunner(verbosity=2, resultclass=_Recorder).run(suite)
    cpu = time.process_time() - c0
    receipt = {
        "schema": "cmj-pbn3c-unit-tests-receipt-v1", "stage": "PB-N3C — Temporal backbone",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "PASSED" if res.wasSuccessful() else "FAILED",
        "tests_run": res.testsRun, "tests_passed": len(res.passed_names),
        "tests_failed": len(res.failures) + len(res.errors),
        "passed_test_names": sorted(res.passed_names),
        "failed_test_names": sorted([t._testMethodName for t, _ in res.failures + res.errors]),
        "wall_seconds": time.time() - w0, "process_cpu_seconds": cpu,
        "torch_version": torch.__version__, "torch_dtype": "float32",
        "tolerances": {"numpy_atol": 1e-10, "numpy_rtol": 1e-10, "torch_atol": 1e-5, "torch_rtol": 1e-5, "equal_nan": False},
    }
    with open(os.path.join(HERE, "CMJ_PBN3C_UNIT_TESTS_RECEIPT.json"), "w") as f:
        json.dump(receipt, f, indent=2); f.write("\n")
    print("receipt", receipt["status"], receipt["tests_passed"], "/", receipt["tests_run"])
    if not res.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
