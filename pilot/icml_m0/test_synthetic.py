import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_synthetic as sim


class SyntheticFeasibilityTests(unittest.TestCase):
    def test_exact_diagonal_gate_risk_identity(self):
        rng = np.random.default_rng(3)
        n, d = 17, 5
        y = rng.normal(size=(n, d))
        p = rng.normal(size=(n, d))
        a = rng.uniform(size=d)
        baseline = np.sum(y * y) / n
        gated = np.sum((y - p * a) ** 2) / n
        c = np.sum(p * y, axis=0) / n
        q = np.sum(p * p, axis=0) / n
        gain_expression = np.sum(2 * a * c - a * a * q)
        self.assertAlmostEqual(baseline - gated, gain_expression, places=12)

    def test_metrics_match_hand_calculated_example(self):
        y = np.array([[1.0, 0.0], [0.0, 1.0]])
        pred = np.array([[1.0, 0.0], [0.0, 0.0]])
        group = (np.zeros_like(y), y, np.zeros_like(y))
        metrics = sim.metric_rows([group], [pred])[0]
        self.assertAlmostEqual(metrics["mse"], 0.25, places=12)
        self.assertAlmostEqual(metrics["rmse"], 0.5, places=12)
        self.assertAlmostEqual(metrics["r2"], 0.0, places=12)
        self.assertAlmostEqual(metrics["pearson"], 1.0 / np.sqrt(3.0), places=12)

    def test_same_geometry_does_not_fix_cross_group_map(self):
        # X has isotropic Gram geometry. Each group-specific orthogonal map
        # preserves linear CKA exactly, while a map learned on group 0 fails on 1.
        x = np.eye(4)
        rotation = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
        y0, y1 = x, x @ rotation
        def cka(a, b):
            cross = a.T @ b
            aa, bb = a.T @ a, b.T @ b
            return np.sum(cross * cross) / np.sqrt(np.sum(aa * aa) * np.sum(bb * bb))
        self.assertAlmostEqual(cka(x, y0), 1.0, places=12)
        self.assertAlmostEqual(cka(x, y1), 1.0, places=12)
        # Least-squares fit in group 0 is identity; its group-1 MSE is nonzero.
        fitted = np.linalg.lstsq(x, y0, rcond=None)[0]
        self.assertGreater(np.mean((x @ fitted - y1) ** 2), 0.1)

    def test_seeded_groups_are_reproducible_and_shapes_are_fixed(self):
        a = sim.generate(11, "group_rotation", 32, 3, 2, 0.35)
        b = sim.generate(11, "group_rotation", 32, 3, 2, 0.35)
        self.assertEqual(len(a[0]), 3)
        self.assertEqual(len(a[1]), 2)
        for left, right in zip(a[0], b[0]):
            for x, y in zip(left, right):
                np.testing.assert_array_equal(x, y)
            self.assertEqual(left[0].shape, (32, 8))
            self.assertEqual(left[1].shape, (32, 8))
        for left, right in zip(a[1], b[1]):
            for x, y in zip(left, right):
                np.testing.assert_array_equal(x, y)
            self.assertEqual(left[0].shape, (128, 8))
            self.assertEqual(left[1].shape, (128, 8))

    def test_prediction_methods_return_finite_outputs(self):
        cfg = {"train_groups": 5, "independent_test_groups": 2, "noise_std": 0.35,
               "ridge_alpha": 1.0, "reduced_rank": 4, "source_pca_rank": 4,
               "group_risk_lambda": 0.5,
               "shared_dimensions": {"partial_private": 2},
               "target_private_noise_scale": {"partial_private": 1.0},
               "nuisance_train_coefficient": 2.0, "nuisance_test_coefficient": -2.0,
               "test_samples_per_group": 128}
        rows = sim.run_replicate(29, "partial_private", 32, cfg)
        self.assertEqual(len(rows), 9)
        for row in rows:
            self.assertTrue(np.isfinite(row["mean_group_mse"]))
            self.assertTrue(np.isfinite(row["worst_group_mse"]))

    def test_ridge_normal_equation_matches_augmented_lstsq(self):
        rng = np.random.default_rng(19)
        groups = []
        for _ in range(4):
            x = rng.normal(size=(13, 3))
            y = x @ rng.normal(size=(3, 2)) + rng.normal(size=(13, 2)) * 0.1
            groups.append((x, y, y))
        alpha = 0.7
        xm, ym, b = sim.fit_ridge(groups, alpha)
        x = np.concatenate([g[0] for g in groups]) - xm
        y = np.concatenate([g[1] for g in groups]) - ym
        augmented_x = np.vstack([x, np.sqrt(alpha) * np.eye(x.shape[1])])
        augmented_y = np.vstack([y, np.zeros((x.shape[1], y.shape[1]))])
        b_ref = np.linalg.lstsq(augmented_x, augmented_y, rcond=None)[0]
        np.testing.assert_allclose(b, b_ref, rtol=1e-11, atol=1e-11)

    def test_pearson_is_explicitly_undefined_for_constant_predictions(self):
        rng = np.random.default_rng(5)
        y = rng.normal(size=(12, 8))
        groups = [(rng.normal(size=(12, 8)), y, np.zeros_like(y))]
        metrics = sim.metric_rows(groups, [np.zeros_like(y)])
        self.assertIsNone(metrics[0]["pearson"])

    def test_group_robust_ridge_uses_same_penalty_scale_as_pooled_ridge(self):
        groups, _ = sim.generate(11, "stable_shared", 32, 8, 2, 0.35)
        alpha, risk_lambda = 1.0, 0.5
        pooled = sim.fit_ridge(groups, alpha)
        robust = sim.robust_ridge(groups, alpha, risk_lambda)
        def objective(model):
            b = model[2]
            risks = np.array([np.mean((y - sim.predict(model, x)) ** 2)
                              for x, y, _ in groups])
            penalty = alpha * np.sum(b * b) / (
                sum(len(g[0]) for g in groups) * b.shape[1])
            return risks.mean() + risk_lambda * risks.max() + penalty
        self.assertLessEqual(objective(robust), objective(pooled) + 1e-7)

    def test_group_robust_zero_lambda_matches_independent_ridge(self):
        rng = np.random.default_rng(124)
        for q in (1, 3, 8):
            groups = []
            w = rng.normal(size=(4, q))
            for _ in range(4):
                x = rng.normal(size=(32, 4)) + 2
                y = x @ w + 3 + rng.normal(scale=.2, size=(32, q))
                groups.append((x, y, np.zeros_like(y)))
            x = np.concatenate([g[0] for g in groups])
            y = np.concatenate([g[1] for g in groups])
            xm, ym = x.mean(0), y.mean(0)
            alpha = 40.0
            ref = np.linalg.lstsq(
                np.vstack([x-xm, np.sqrt(alpha)*np.eye(x.shape[1])]),
                np.vstack([y-ym, np.zeros((x.shape[1], q))]), rcond=None)[0]
            got_xm, got_ym, got_b = sim.robust_ridge(groups, alpha, 0.0)
            np.testing.assert_allclose(got_xm, xm, atol=1e-12)
            np.testing.assert_allclose(got_ym, ym, atol=1e-12)
            np.testing.assert_allclose(got_b, ref, atol=2e-5, rtol=2e-5)
            np.testing.assert_allclose(sim.predict((got_xm, got_ym, got_b), x),
                                       (x-xm)@ref+ym, atol=8e-5, rtol=2e-5)

    def test_gate_inference_preserves_training_mean(self):
        rng = np.random.default_rng(51)
        x = rng.normal(size=(20, 4)) + 2
        y = rng.normal(size=(20, 8)) + 5
        model = sim.fit_ridge([(x, y, y)], 1.0)
        parent = sim.predict(model, x)
        mu = model[1]
        np.testing.assert_allclose(sim.apply_gate(model, x, np.zeros(8)),
                                   np.broadcast_to(mu, parent.shape), atol=1e-12)
        np.testing.assert_allclose(sim.apply_gate(model, x, np.ones(8)), parent, atol=1e-12)
        gate = np.linspace(0.0, 1.0, 8)
        np.testing.assert_allclose(sim.apply_gate(model, x, gate),
                                   mu + (parent - mu) * gate, atol=1e-12)

    def test_pooled_diagonal_shrinkage_matches_coordinatewise_reference(self):
        groups, _ = sim.generate(47, "partial_private", 32, 4, 2, 0.35)
        oof = sim.grouped_oof(groups, 1.0)
        ys, ps = [], []
        for i, (_, y, _) in enumerate(groups):
            mu = np.concatenate([g[1] for j, g in enumerate(groups) if j != i]).mean(0)
            ys.append(y - mu)
            ps.append(oof[i] - mu)
        y, p = np.concatenate(ys), np.concatenate(ps)
        ref = np.array([np.clip(np.dot(p[:, j], y[:, j]) / np.dot(p[:, j], p[:, j]), 0, 1)
                        if np.dot(p[:, j], p[:, j]) > 0 else 0 for j in range(p.shape[1])])
        diagonal = sim.fit_gate(groups, oof, False, 0.0, coordinatewise=True)
        np.testing.assert_allclose(diagonal, ref, atol=1e-12)
        scalar = sim.fit_gate(groups, oof, False, 0.0)
        self.assertLessEqual(np.sum((y-p*diagonal)**2), np.sum((y-p*scalar)**2) + 1e-10)

    def test_paired_comparison_is_reproducible_and_direction_is_explicit(self):
        raw = []
        for seed, delta in [(1, -0.2), (2, 0.1), (3, -0.1)]:
            raw.append({"scenario": "s", "train_groups": 8, "total_training_pairs": 256,
                        "samples_per_group": 32, "seed": seed,
                        "method": "gcpra_diagonal_gate", "mean_group_mse": 1.0 + delta})
            for method in ("ridge", "reduced_rank_ridge", "pooled_oof_shrinkage", "group_robust_ridge"):
                raw.append({"scenario": "s", "train_groups": 8, "total_training_pairs": 256,
                            "samples_per_group": 32, "seed": seed,
                            "method": method, "mean_group_mse": 1.0})
        rows = sim.paired_comparisons(raw)
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0]["paired_seeds"], 3)
        self.assertEqual(rows[0]["seeds_gcpra_lower_mse"], 2)
        self.assertLess(rows[0]["ci95_low_across_seeds"], rows[0]["mean_mse_difference"])
        self.assertLess(rows[0]["mean_mse_difference"], rows[0]["ci95_high_across_seeds"])

    def test_equal_budget_group_count_comparison_is_paired(self):
        raw = []
        for seed, low4, low8 in [(1, 1.0, 0.8), (2, 0.9, 0.85), (3, 1.2, 0.9)]:
            for groups, mse in [(4, low4), (8, low8)]:
                raw.append({"scenario": "s", "train_groups": groups, "total_training_pairs": 256,
                            "seed": seed, "method": "ridge", "mean_group_mse": mse})
        rows = sim.group_count_comparisons(raw)
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]["mean_mse_difference"], np.mean([-0.2, -0.05, -0.3]))
        self.assertEqual(rows[0]["seeds_8_groups_lower_mse"], 3)

    def test_equal_budget_arms_share_identical_heldout_environments(self):
        _, a_test = sim.generate(47, "partial_private", 64, 4, 4, 0.35)
        _, b_test = sim.generate(47, "partial_private", 32, 8, 4, 0.35)
        for ga, gb in zip(a_test, b_test):
            for xa, xb in zip(ga, gb):
                np.testing.assert_array_equal(xa, xb)


if __name__ == "__main__":
    unittest.main()
