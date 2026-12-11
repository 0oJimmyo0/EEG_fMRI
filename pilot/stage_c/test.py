"""Synthetic tests. No EEG, BOLD, or checkpoint files are opened."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from augment import augment, qc
from c0 import RidgePath, four_bins, retrieval, score, timeline
from extract import read_run
from features import channel_time_tokens
from lemon import IneligibleRecording, segments
from protocol import allowed_scans, frame_indices, require_config, windows


class ProtocolTests(unittest.TestCase):
    def test_disjoint_and_locked(self):
        split = {"train": ["a-1"], "dev": ["b-1"], "test": ["c-1"]}
        self.assertEqual(allowed_scans(split, release=False), ("a-1", "b-1"))
        with self.assertRaises(ValueError):
            allowed_scans(split)
        with self.assertRaises(ValueError):
            allowed_scans(split, ("test",))
        with patch("extract.verify_inputs") as opened:
            with self.assertRaises(ValueError):
                read_run("c-1", None, {}, [], split)
            opened.assert_not_called()
        split["test"] = ["a-2"]
        with self.assertRaises(ValueError):
            allowed_scans(split)

    def test_alignment(self):
        triggers = np.arange(12) * 420
        valid = frame_indices(triggers, 4500)
        np.testing.assert_array_equal(valid, [8, 9, 10])
        snippets = windows(np.arange(4500)[None, :], triggers[valid])
        np.testing.assert_array_equal(snippets[0, 0], np.arange(160, 3360))
        with self.assertRaises(ValueError):
            frame_indices(triggers + np.arange(12) ** 2, 4500)
        with self.assertRaises(ValueError):
            windows(np.zeros((1, 4500)), triggers[:1])

    def test_channel_time_and_pooling(self):
        channel_major = np.arange(32)[None, :, None]
        tokens = channel_time_tokens(channel_major, 2)
        np.testing.assert_array_equal(tokens[0, 1, :, 0], np.arange(16, 32))
        np.testing.assert_array_equal(four_bins(tokens.mean(1)), [[9.5, 13.5, 17.5, 21.5]])

    def test_ridge_weighting(self):
        rng = np.random.default_rng(19)
        x, y, dev = rng.normal(size=(32, 8)), rng.normal(size=(32, 3)), rng.normal(size=(7, 8))
        x[:, -1] = 1
        w = np.geomspace(.3, 3, x.shape[1])
        expected_scale = StandardScaler().fit(x)
        for alpha in (1e-7, .001, 100.):
            expected = Ridge(alpha=alpha * len(x)).fit(expected_scale.transform(x) * w, y)
            actual = RidgePath(x, w)
            np.testing.assert_allclose(actual.predict(actual.project(dev), y, alpha),
                                       expected.predict(expected_scale.transform(dev) * w), atol=1e-8)

    def test_metrics(self):
        y = np.arange(3, dtype=float)[:, None]
        m = score(y + 2, y, np.array([0.]))
        self.assertAlmostEqual(m["roi_r"], 1.)
        self.assertAlmostEqual(m["r2_eval"], -5.)
        self.assertAlmostEqual(m["r2_train"], -1.4)
        self.assertEqual(m["rmse"], 2.)
        self.assertEqual(m["sd_ratio"], 1.)
        self.assertEqual(m["bias"], 2.)

    def test_retrieval_candidates_and_ties(self):
        ids = timeline(128)
        self.assertTrue((np.abs(ids - np.arange(128)[:, None]) >= 30).all())
        self.assertTrue(all(len(np.unique(row)) == 19 for row in ids))
        tied = retrieval(np.ones((128, 2)), np.ones((128, 2)), ids)
        self.assertAlmostEqual(tied["retrieval_auc"], .5)
        self.assertAlmostEqual(tied["recall_at_1"], .05)
        distinct = retrieval(np.eye(128), np.eye(128), ids)
        self.assertEqual(distinct, {"retrieval_auc": 1., "recall_at_1": 1.})

    def test_lemon_join_ignores_removed_duration(self):
        annotations = [{"description": "4", "onset": 2., "duration": .004},
                       {"description": "boundary", "onset": 34.998, "duration": 62.}]
        raw = SimpleNamespace(info={"sfreq": 250}, n_times=17500, first_time=0, annotations=annotations)
        self.assertEqual(list(segments(raw)), [(0, 8750), (8750, 17500)])
        annotations.append({"description": "unknown", "onset": 38., "duration": 0.})
        with self.assertRaises(IneligibleRecording):
            list(segments(raw))

    def test_phase_view_preserves_bin_power(self):
        rng = np.random.default_rng(83)
        t = np.arange(3200) / 200
        signal = np.sin(2 * np.pi * 7 * t) + np.sin(2 * np.pi * 10 * t)
        x = (rng.uniform(.5, 1.5, size=(4, 3, 1)) * signal[None, None, :]
             + rng.normal(0, .1, size=(4, 3, len(t)))).astype(np.float32)
        features = np.ones((len(x), 2))
        generic, phase = (qc(x, augment(x, name, rng), features, features)
                          for name in ("generic", "phase"))
        self.assertAlmostEqual(phase["strength"], generic["strength"], places=3)
        self.assertEqual(phase["boundary_jump_ratio"], 1.)
        self.assertLess(phase["bin_logpower_error"], generic["bin_logpower_error"])

    def test_cache_configuration(self):
        require_config({"rate": 200, "rois": ["a", "b"]}, {"rois": ["a", "b"], "rate": 200})
        with self.assertRaises(ValueError):
            require_config({"rate": 200, "rois": ["a", "b"]}, {"rate": 200, "rois": ["b", "a"]})


if __name__ == "__main__":
    unittest.main(verbosity=2)
