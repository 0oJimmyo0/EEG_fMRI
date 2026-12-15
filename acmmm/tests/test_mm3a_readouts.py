import unittest

import numpy as np

from acmmm.qa.mm3a_readouts import (
    aggregate_cbramod_contexts,
    pool_cbramod_tokens,
    pool_roi_windows,
    pool_swift_tokens,
)


class MM3AReadoutTests(unittest.TestCase):
    def test_cbramod_axis_pooling_and_context_average(self):
        tokens = np.zeros((2, 19, 30, 200), dtype=np.float32)
        tokens[0, :, :, :] = 1
        tokens[1, :, :, :] = 3
        np.testing.assert_array_equal(pool_cbramod_tokens(tokens), np.stack([np.ones(200), np.full(200, 3)]))
        contexts = np.stack([tokens[:1], tokens[1:]], axis=1)
        pooled = aggregate_cbramod_contexts(contexts)
        self.assertEqual(pooled.shape, (1, 200))
        np.testing.assert_array_equal(pooled, np.full((1, 200), 2, dtype=np.float32))

    def test_cbramod_rejects_incorrect_axes_and_nonfinite(self):
        with self.assertRaisesRegex(ValueError, "axes"):
            pool_cbramod_tokens(np.zeros((1, 30, 19, 200)))
        bad = np.zeros((1, 19, 30, 200)); bad[0, 0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            pool_cbramod_tokens(bad)

    def test_swift_axis_pooling_and_contract(self):
        values = np.ones((1, 288, 2, 2, 2, 20), dtype=np.float16)
        values[:, :, 1, :, :, :] = 3
        pooled = pool_swift_tokens(values)
        self.assertEqual(pooled.shape, (1, 288))
        np.testing.assert_array_equal(pooled, np.full((1, 288), 2, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "axes"):
            pool_swift_tokens(np.zeros((1, 288, 2, 2, 2, 19)))

    def test_roi_windows_preserve_candidate_order_and_bounds(self):
        values = np.arange(450 * 50, dtype=np.float32).reshape(450, 50)
        pooled = pool_roi_windows(values, [20, 0])
        self.assertEqual(pooled.shape, (2, 450))
        np.testing.assert_array_equal(pooled[0], values[:, 20:40].mean(axis=1))
        np.testing.assert_array_equal(pooled[1], values[:, :20].mean(axis=1))
        with self.assertRaisesRegex(ValueError, "extends beyond"):
            pool_roi_windows(values, [31])


if __name__ == "__main__":
    unittest.main()
