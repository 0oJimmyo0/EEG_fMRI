import unittest
from pathlib import Path

import torch

from torch import nn

from pilot.icml_privileged.s2.s2d_isruc_extract import (
    compare_native_forward, extraction_status, output_manifest_path, pooled_tokens,
)


class ISRUCFeaturePoolingTests(unittest.TestCase):
    def test_full_extraction_with_first_batch_parity_is_not_profile_only(self):
        self.assertEqual(extraction_status("train-validation", 0.0), "FEATURES_COMPLETE")
        self.assertEqual(extraction_status("profile", 0.0), "PROFILE_ONLY")
        with self.assertRaisesRegex(RuntimeError, "parity check"):
            extraction_status("train-validation", None)
        with self.assertRaises(ValueError):
            extraction_status("invalid", 0.0)

    def test_output_root_and_manifest_have_unambiguous_separate_paths(self):
        root = Path("/private/run/features-v1")
        self.assertEqual(output_manifest_path(root, "profile"), root / "profile-result.private.json")
        self.assertEqual(output_manifest_path(root, "train-validation"), root / "extraction-manifest.private.json")
        with self.assertRaises(ValueError):
            output_manifest_path(root, "test")

    def test_forward_parity_uses_explicit_numerical_tolerance(self):
        class Model(nn.Module):
            def __init__(self, drift):
                super().__init__()
                self.patch_embedding = nn.Identity()
                self.encoder = nn.Identity()
                self.proj_out = nn.Identity()
                self.drift = drift

            def forward(self, x):
                return self.proj_out(self.encoder(self.patch_embedding(x))) + self.drift

        x = torch.randn(2, 3)
        self.assertLessEqual(compare_native_forward(Model(1e-7), x), 1e-6)
        with self.assertRaisesRegex(RuntimeError, "parity failed"):
            compare_native_forward(Model(0.1), x)

    def test_six_ordered_bins_pool_five_patch_tokens_and_six_channels(self):
        # A token's scalar value identifies its one-second patch bin.
        tokens = torch.zeros((2, 6, 30, 200), dtype=torch.float32)
        for patch in range(30):
            tokens[:, :, patch, :] = float(patch)
        pooled = pooled_tokens(tokens)
        self.assertEqual(tuple(pooled.shape), (2, 1200))
        expected = torch.tensor([2, 7, 12, 17, 22, 27], dtype=torch.float32)
        torch.testing.assert_close(pooled[0].view(6, 200)[:, 0], expected)
        torch.testing.assert_close(pooled[1], pooled[0])

    def test_wrong_native_shape_and_nonfinite_values_fail_closed(self):
        with self.assertRaisesRegex(RuntimeError, "native ISRUC tokens"):
            pooled_tokens(torch.zeros((1, 6, 29, 200)))
        x = torch.zeros((1, 6, 30, 200))
        x[0, 0, 0, 0] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "nonfinite"):
            pooled_tokens(x)


if __name__ == "__main__":
    unittest.main()
