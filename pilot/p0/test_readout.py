import unittest

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from run_baselines import RidgePath, fold_scores, prediction_registry


class RidgePathTests(unittest.TestCase):
    def test_spectral_path_matches_independent_sklearn_solution(self):
        rng = np.random.default_rng(18)
        x = rng.normal(size=(80, 13))
        y = x[:, :4] @ rng.normal(size=(4, 64)) + rng.normal(size=(80, 64)) * .1
        q = rng.normal(size=(9, 13))
        alpha = .01
        path = RidgePath(x, y)
        actual = path.predict(q, alpha)
        scaler = StandardScaler().fit(x)
        expected = Ridge(alpha=alpha * len(y)).fit(scaler.transform(x), y).predict(scaler.transform(q))
        np.testing.assert_allclose(actual, expected, atol=2e-10, rtol=2e-10)

    def test_prediction_shape_is_roi_dimension(self):
        rng = np.random.default_rng(19)
        x = rng.normal(size=(40, 5))
        y = rng.normal(size=(40, 64))
        path = RidgePath(x, y)
        self.assertEqual(path.predict(x[:3], .1).shape, (3, 64))

    def test_training_mean_does_not_require_features(self):
        rng = np.random.default_rng(20)
        targets = {"sub01-scan01": rng.normal(size=(8, 64)),
                   "sub02-scan01": rng.normal(size=(8, 64))}
        row, predictions = fold_scores("training_mean", {}, targets,
                                       ("sub01-scan01",), ("sub02-scan01",), 1)
        np.testing.assert_allclose(predictions["sub02-scan01"],
                                   np.broadcast_to(targets["sub01-scan01"].mean(0), (8, 64)))
        self.assertIsNone(row["selected_alpha"])

    def test_prediction_registry_contains_all_declared_models(self):
        self.assertEqual(prediction_registry(("mean", "ridge")), {"mean": {}, "ridge": {}})


if __name__ == "__main__":
    unittest.main()
