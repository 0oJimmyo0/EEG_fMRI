"""Synthetic S1 complete-scan metric and nonwrapping timing-control tests."""

import unittest

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from run_s1 import GRID, _prediction_shift, _select_alpha
from verify_s1 import independent_scan_metrics
from metrics import complete_scan, aggregate
from run_baselines import RidgePath


class IdentityReadout:
    def predict(self, x, alpha):
        return np.asarray(x)


class S1EvaluationTests(unittest.TestCase):
    def test_independent_metrics_match_the_complete_project_metric_contract(self):
        rng = np.random.default_rng(814)
        target = rng.normal(size=(67, 64))
        prediction = 0.7 * target + 0.4 * rng.normal(size=(67, 64))
        train_mean = rng.normal(size=64)
        expected = complete_scan(prediction, target, train_mean)
        actual = independent_scan_metrics(prediction, target, train_mean)
        self.assertEqual(set(actual), set(expected))
        for key in expected:
            self.assertAlmostEqual(actual[key], expected[key], places=10, msg=key)

    def test_perfect_prediction_has_known_complete_scan_metrics(self):
        rng = np.random.default_rng(812)
        target = rng.normal(size=(37, 64))
        score = independent_scan_metrics(target, target.copy(), np.zeros(64))
        self.assertAlmostEqual(score["mse"], 0.0)
        self.assertAlmostEqual(score["rmse"], 0.0)
        self.assertAlmostEqual(score["roi_r"], 1.0)
        self.assertAlmostEqual(score["r2_eval"], 1.0)
        self.assertAlmostEqual(score["bias"], 0.0)

    def test_evaluation_shifts_use_fixed_common_support_without_wrap(self):
        features = np.arange(567, dtype=np.float64)[:, None]
        minus = _prediction_shift(features, IdentityReadout(), alpha=1.0, shift=-30)
        plus = _prediction_shift(features, IdentityReadout(), alpha=1.0, shift=30)
        self.assertEqual(minus.shape, (507, 1))
        self.assertEqual(plus.shape, (507, 1))
        np.testing.assert_array_equal(minus[:, 0], np.arange(507))
        np.testing.assert_array_equal(plus[:, 0], np.arange(60, 567))

    def test_invalid_shift_cannot_wrap_or_cross_scan(self):
        features = np.arange(567, dtype=np.float64)[:, None]
        with self.assertRaises(ValueError):
            _prediction_shift(features, IdentityReadout(), alpha=1.0, shift=567)

    def test_nested_alpha_selection_matches_independent_grouped_sklearn(self):
        rng = np.random.default_rng(813)
        groups = {}
        scans = []
        for person in range(9):
            person_scans = 2 if person < 2 else 1
            for scan_index in range(person_scans):
                scan = f"p{person:02d}-scan{scan_index:02d}"
                scans.append(scan)
                groups[scan] = f"p{person:02d}"
        features, targets = {}, {}
        weights = rng.normal(size=(5, 64))
        for scan in scans:
            x = rng.normal(size=(567, 5))
            y = x @ weights + 0.2 * rng.normal(size=(567, 64))
            features[scan] = x
            targets[scan] = y

        actual_alpha, actual_curve = _select_alpha(
            features, targets, scans, groups, RidgePath, complete_scan, aggregate
        )
        val_predictions = {alpha: {} for alpha in GRID}
        val_train_means = {}
        splitter = GroupKFold(n_splits=3, shuffle=False)
        group_array = np.asarray([groups[scan] for scan in scans])
        for train_idx, val_idx in splitter.split(np.arange(len(scans)), groups=group_array):
            train_scans = [scans[i] for i in train_idx]
            val_scans = [scans[i] for i in val_idx]
            x_train = np.concatenate([features[s] for s in train_scans])
            y_train = np.concatenate([targets[s] for s in train_scans])
            scaler = StandardScaler().fit(x_train)
            x_train = scaler.transform(x_train).astype(np.float64)
            train_mean = y_train.mean(0)
            for scan in val_scans:
                val_train_means[scan] = train_mean
            for alpha in GRID:
                model = Ridge(alpha=alpha * len(y_train), solver="cholesky")
                model.fit(x_train, y_train)
                for scan in val_scans:
                    val_predictions[alpha][scan] = model.predict(
                        scaler.transform(features[scan]).astype(np.float64)
                    )
        reference_scores = {}
        for alpha in GRID:
            rows = {scan: complete_scan(val_predictions[alpha][scan], targets[scan],
                                        val_train_means[scan])
                    for scan in scans}
            by_person = {}
            for scan in scans:
                by_person.setdefault(groups[scan], []).append(rows[scan]["mse"])
            reference_scores[alpha] = float(np.mean([np.mean(v) for v in by_person.values()]))
        expected_alpha = min(GRID, key=lambda alpha: (reference_scores[alpha], alpha))
        self.assertEqual(actual_alpha, expected_alpha)
        self.assertEqual(len(actual_curve), len(GRID))


if __name__ == "__main__":
    unittest.main(verbosity=2)
