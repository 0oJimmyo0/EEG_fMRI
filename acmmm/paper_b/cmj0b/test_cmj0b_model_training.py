#!/usr/bin/env python3
"""Deterministic synthetic tests for CMJ-0B model, metrics, seeding, checkpoint and split-isolation."""
from __future__ import annotations

import ast
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import metrics as M
import train_source as TS
from model import CMJ0BModel, count_parameters_independent


class TestCMJ0BModelTraining(unittest.TestCase):
    def test_parameter_count_independent_formula(self):
        c = count_parameters_independent()
        def conv(cin, cout, k, bias=False): return cin * cout * k + (cout if bias else 0)
        branches = {}
        for name, cin in [("EEG", 4), ("EOG", 2), ("EMG", 1), ("ECG", 1)]:
            p = conv(cin, 32, 15) + 64
            p += conv(32, 32, 5) + 64 + conv(32, 32, 5) + 64 + conv(32, 32, 1) + 64
            p += conv(32, 64, 5) + 128 + conv(64, 64, 5) + 128 + conv(32, 64, 1) + 128
            p += conv(64, 128, 5) + 256 + conv(128, 128, 5) + 256 + conv(64, 128, 1) + 256
            branches[name] = p
        total = sum(branches.values()) + 4 * (128 * 32 + 32 + 32) + (128 * 5 + 5)
        self.assertEqual(total, 727173)
        self.assertEqual(c["total"], total)
        self.assertEqual(c["per_branch"], branches)
        self.assertEqual(c["fusion"], 16640)
        self.assertEqual(c["classifier"], 645)

    def test_shapes_ownership_gradient_flow(self):
        torch.manual_seed(2027)
        m = CMJ0BModel()
        # module ownership checks
        self.assertEqual(m.encoders["EEG"].stem.in_channels, 4)
        self.assertEqual(m.encoders["EOG"].stem.in_channels, 2)
        self.assertEqual(m.encoders["EMG"].stem.in_channels, 1)
        self.assertEqual(m.encoders["ECG"].stem.in_channels, 1)
        for mod in m.modules():
            if isinstance(mod, torch.nn.Conv1d):
                self.assertEqual(mod.kernel_size, (15,) if mod is m.encoders["EEG"].stem else mod.kernel_size)
            if isinstance(mod, (torch.nn.Dropout, torch.nn.Dropout1d, torch.nn.Dropout2d, torch.nn.Dropout3d)):
                self.fail("stochastic dropout layer present")
        self.assertIsInstance(m.classifier, torch.nn.Linear)
        self.assertEqual((m.classifier.in_features, m.classifier.out_features, m.classifier.bias is not None), (128, 5, True))
        x = torch.randn(4, 8, 3000)
        logits, weights = m(*m.split_inputs(x))
        self.assertEqual(tuple(logits.shape), (4, 5))
        self.assertEqual(tuple(weights.shape), (4, 4))
        self.assertTrue(torch.allclose(weights.sum(dim=1), torch.ones(4), atol=1e-6))
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 2, 3]))
        loss.backward()
        grads = [p.grad for p in m.parameters() if p.grad is not None]
        self.assertGreater(len(grads), 50)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        self.assertGreater(sum(float(g.abs().sum()) for g in grads), 0.0)

    def test_seed_determinism_checkpoint_loading(self):
        TS.set_seed(2027)
        m1 = CMJ0BModel()
        TS.set_seed(2027)
        m2 = CMJ0BModel()
        for (k, a), (_, b) in zip(m1.state_dict().items(), m2.state_dict().items()):
            self.assertTrue(torch.equal(a, b), k)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            p = Path(td) / "c.pt"
            torch.save({"state_dict": m1.state_dict(), "metadata": {"seed": 2027}}, p)
            ck = torch.load(p, map_location="cpu", weights_only=False)
            m3 = CMJ0BModel()
            m3.load_state_dict(ck["state_dict"], strict=True)
            for k, v in m1.state_dict().items():
                self.assertTrue(torch.equal(v, m3.state_dict()[k]), k)

    def test_metric_conventions(self):
        yt = np.array([0, 1, 2, 3, 4]); yp = yt.copy()
        r = M.subject_metrics(yt, yp)
        self.assertAlmostEqual(r["primary_subject_macro_f1"], 1.0)
        self.assertAlmostEqual(r["fixed5_subject_macro_f1"], 1.0)
        self.assertAlmostEqual(r["balanced_accuracy"], 1.0)
        self.assertAlmostEqual(r["accuracy"], 1.0)
        self.assertAlmostEqual(r["n1_f1"], 1.0)
        yt2 = np.array([0, 0, 1]); yp2 = np.array([0, 0, 0])
        r2 = M.subject_metrics(yt2, yp2)
        self.assertAlmostEqual(r2["primary_subject_macro_f1"], (0.8 + 0.0) / 2.0)
        self.assertAlmostEqual(r2["fixed5_subject_macro_f1"], 0.8 / 5.0)
        self.assertAlmostEqual(r2["balanced_accuracy"], 0.5)
        self.assertAlmostEqual(r2["n1_f1"], 0.0)
        # absent N1 in ground truth -> n1_f1 None, eligible count excludes subject
        r3 = M.subject_metrics(np.array([0, 2]), np.array([0, 2]))
        self.assertIsNone(r3["n1_f1"])
        agg = M.aggregate_subject_metrics([r2, r3])
        self.assertEqual(agg["n1_eligible_subjects"], 1)
        self.assertAlmostEqual(agg["n1_f1"], 0.0)
        self.assertAlmostEqual(M.js_divergence(np.array([1, 0]), np.array([1, 0])), 0.0, places=9)
        self.assertAlmostEqual(M.prediction_entropy(np.array([[1.0, 0.0]])), 0.0, places=9)
        self.assertAlmostEqual(M.prediction_entropy(np.array([[0.5, 0.5]])), 1.0, places=9)

    def test_split_isolation_and_ast(self):
        with self.assertRaises(RuntimeError):
            TS.load_cache_split(Path("/nonexistent"), "dev_test")
        src = Path(__file__).resolve().with_name("train_source.py").read_text()
        tree = ast.parse(src)
        # Verify no string literal 'dev_test' / dev cache path exists in production training module.
        literals = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
        self.assertNotIn("dev_test", literals)
        self.assertFalse(any("dev_test" in s and "/" in s for s in literals))
        fns = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
        self.assertIn("validation_metrics", fns)


if __name__ == "__main__":
    unittest.main(verbosity=2)
