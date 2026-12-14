import unittest

import numpy as np

from acmmm.qa.mm2g_swift import (
    crop_pad_brain,
    make_window,
    normalize_like_swift,
    prepare_windows,
    validate_checkpoint_hparams,
    validate_representation,
)


class SwiFTContractTests(unittest.TestCase):
    def test_crop_pad_preserves_brain_mask_and_shape(self):
        data = np.ones((20, 21, 22, 25), dtype=np.float32)
        mask = np.zeros((20, 21, 22), dtype=bool)
        mask[3:18, 4:19, 2:20] = True
        out, lo, pad = crop_pad_brain(data, mask)
        self.assertEqual(out.shape, (96, 96, 96, 25))
        self.assertEqual(lo, (3, 4, 2))
        self.assertEqual(len(pad), 3)
        self.assertEqual(float(out[0, 0, 0, 0]), 1.0)

    def test_refuses_to_crop_brain_to_fit(self):
        data = np.ones((97, 2, 2, 20), dtype=np.float32)
        mask = np.ones((97, 2, 2), dtype=bool)
        with self.assertRaisesRegex(ValueError, "refusing brain crop"):
            crop_pad_brain(data, mask)

    def test_normalization_matches_nonzero_global_zscore(self):
        data = np.zeros((2, 2, 2, 2), dtype=np.float32)
        data[0, 0, 0, :] = [1, 3]
        data[1, 1, 1, :] = [5, 7]
        got, meta = normalize_like_swift(data)
        expected = (data[data != 0] - 4) / np.std(data[data != 0])
        np.testing.assert_allclose(got[data != 0], expected)
        self.assertEqual(meta["nonzero_count"], 4)
        self.assertTrue(np.all(got[data == 0] == got[data != 0].min()))

    def test_rejects_invalid_time_window(self):
        data = np.ones((10, 10, 10, 20), dtype=np.float32)
        mask = np.ones((10, 10, 10), dtype=bool)
        with self.assertRaises(ValueError):
            make_window(data, mask, 1)

    def test_window_masks_nonbrain_before_global_normalization(self):
        data = np.zeros((4, 4, 4, 20), dtype=np.float32)
        mask = np.zeros((4, 4, 4), dtype=bool)
        mask[1:3, 1:3, 1:3] = True
        data[mask, :] = np.arange(20, dtype=np.float32)
        data[~mask, :] = 1e6  # must be excluded by the whole-brain mask
        result = make_window(data, mask, 0)
        self.assertEqual(result.tensor.shape, (1, 1, 96, 96, 96, 20))
        self.assertLess(float(result.tensor.max()), 3.0)

    def test_prepare_windows_uses_one_full_run_normalization(self):
        data = np.zeros((6, 6, 6, 40), dtype=np.float32)
        mask = np.zeros((6, 6, 6), dtype=bool)
        mask[1:5, 1:5, 1:5] = True
        data[mask, :] = np.arange(40, dtype=np.float32)
        windows, stats = prepare_windows(data, mask, (0, 20))
        self.assertEqual(len(windows), 2)
        self.assertEqual([w.time_start for w in windows], [0, 20])
        self.assertEqual(windows[0].tensor.shape, (1, 1, 96, 96, 96, 20))
        self.assertEqual(windows[0].spatial_crop_start, windows[1].spatial_crop_start)
        self.assertGreater(stats["std"], 0)

    def test_rejects_nonfinite_and_constant_signal(self):
        with self.assertRaises(ValueError):
            normalize_like_swift(np.full((2, 2, 2, 2), np.nan))
        with self.assertRaises(ValueError):
            normalize_like_swift(np.ones((2, 2, 2, 2)))

    def test_checkpoint_contract_fails_closed(self):
        h = dict(model="swin4d_ver7", img_size=[96, 96, 96, 20], in_chans=1,
                 precision=16, embed_dim=36, patch_size=[6, 6, 6, 1],
                 depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
                 c_multiplier=2, last_layer_full_MSA=True, sequence_length=20)
        validate_checkpoint_hparams(h)
        h["sequence_length"] = 16
        with self.assertRaisesRegex(ValueError, "sequence_length"):
            validate_checkpoint_hparams(h)

    def test_feature_axes_and_degeneracy(self):
        valid = np.arange(1 * 288 * 2 * 2 * 2 * 20, dtype=np.float32).reshape(1, 288, 2, 2, 2, 20)
        validate_representation(valid)
        with self.assertRaises(ValueError):
            validate_representation(np.ones((1, 288, 2, 2, 2, 19), dtype=np.float32))
        x = np.zeros((1, 288, 2, 2, 2, 20), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "degenerate"):
            validate_representation(x)


if __name__ == "__main__":
    unittest.main()
