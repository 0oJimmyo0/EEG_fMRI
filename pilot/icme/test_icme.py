"""Synthetic checks for the ICME protocol."""
import unittest

import numpy as np
import torch

from c0 import retrieval, score, timeline
from evaluate import CANDIDATE_GAP
from extract import FS, HISTORY
from extract_frozen import epochs, fingerprint, independent_weights
from grouped import inner_folds, masks, select
from protocol import allowed_scans, require_config
from readouts import Ridge
from robust import TwoViewRidge
from tokens import waveforms


class ICMEChecks(unittest.TestCase):
    def test_split_and_calibration_folds(self):
        split = {"train": ["a-1", "a-2", "b-1", "c-1", "d-1"], "dev": ["e-1"], "test": ["f-1"]}
        with self.assertRaises(ValueError):
            allowed_scans(split, ("test",), release=False)
        with self.assertRaises(ValueError):
            allowed_scans(split, release=True)
        folds = list(inner_folds(split["train"]))
        self.assertEqual(len(folds), 4)
        self.assertIn(["a-1", "a-2"], [held for _, held in folds])
        for train, held in folds:
            self.assertTrue({s[0] for s in train}.isdisjoint(s[0] for s in held))

    def test_selection_needs_only_calibration(self):
        rng = np.random.default_rng(4)
        scans = ["a-1", "a-2", "b-1", "c-1", "d-1"]
        x = {s: rng.normal(size=(32, 6)) for s in scans}
        y = {s: rng.normal(size=(32, 3)) for s in scans}
        reference = select(x, y, scans, pca=3)
        x["e-1"] = np.full((22, 6), np.nan)
        y["e-1"] = np.full((22, 3), np.nan)
        self.assertEqual(select(x, y, scans, pca=3), reference)

    def test_centering_and_timing(self):
        end = FS * HISTORY
        x = np.arange(end + 1, dtype=np.float32)[None, :]
        t = np.array([end])
        np.testing.assert_array_equal(epochs(x, t, "filter"), waveforms(x, t, "release"))
        np.testing.assert_array_equal(epochs(x, t, "common"), waveforms(x, t, "upstream"))
        np.testing.assert_array_equal(epochs(x, t, "center"), epochs(x, t, "release") - end / 2)
        for lag in (-30, 30):
            a, b = masks(lag)
            ids = np.arange(89)
            np.testing.assert_array_equal(ids[a] - ids[b], np.full(59, lag))

    def test_metrics_and_ties(self):
        target = np.arange(4, dtype=float)[:, None]
        row = score(target + 2, target, np.array([0.]))
        self.assertAlmostEqual(row["roi_r"], 1.)
        self.assertAlmostEqual(row["r2_eval"], 1 - 16 / 5)
        self.assertAlmostEqual(row["r2_train"], 1 - 16 / 14)
        self.assertAlmostEqual(row["sd_ratio"], 1.)
        self.assertAlmostEqual(row["rmse"], 2.)
        self.assertAlmostEqual(row["bias"], 2.)
        tied = np.ones((96, 2))
        negatives = timeline(len(tied))
        self.assertGreaterEqual(np.abs(negatives - np.arange(len(tied))[:, None]).min(), CANDIDATE_GAP)
        result = retrieval(tied, tied, negatives)
        self.assertEqual(result["retrieval_auc"], .5)
        self.assertAlmostEqual(result["recall_at_1"], 1 / (1 + negatives.shape[1]))

    def test_consistency_zero_and_stacked_equivalence(self):
        rng = np.random.default_rng(7)
        first = rng.normal(size=(60, 8))
        second = rng.normal(size=(60, 8)) + 2
        y = rng.normal(size=(60, 4)) + 4
        alpha = .03
        ridge = Ridge(first)
        expected = ridge.prediction(ridge.project(second), ridge.response(y), alpha)
        path = TwoViewRidge(first, second, y, "consistency", 0.)
        np.testing.assert_allclose(path.predict(second, alpha), expected, atol=1e-10)
        stacked = TwoViewRidge(first, second, y, "stacked", 0.)
        average = TwoViewRidge(first, second, y, "averaged", .25)
        np.testing.assert_allclose(stacked.predict(second, alpha), average.predict(second, alpha), atol=1e-10)

    def test_fingerprint_and_random_guard(self):
        with self.assertRaises(ValueError):
            require_config({"filter": "common"}, {"filter": "release"})
        torch.manual_seed(17)
        first = torch.nn.Linear(40, 40)
        torch.manual_seed(17)
        same = torch.nn.Linear(40, 40)
        torch.manual_seed(29)
        different = torch.nn.Linear(40, 40)
        self.assertEqual(fingerprint(first), fingerprint(same))
        self.assertNotEqual(fingerprint(first), fingerprint(different))
        with self.assertRaises(ValueError):
            independent_weights(first, same)
        independent_weights(first, different)


if __name__ == "__main__":
    unittest.main(verbosity=2)
