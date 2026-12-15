"""Targeted regression tests for OpenNeuro ds002725 MM-4A helpers."""

from __future__ import annotations

import unittest
import numpy as np

from acmmm.qa.mm4a_ds002725 import (
    conventional_eeg_features_40s,
    extract_cbramod_both_readouts,
    parse_ds002725_ttl10_events,
    prepare_ds002725_eeg_1000hz_to_200hz,
    reconcile_bold_volumes_and_dummy_offset,
    scale_cbramod_uv,
)


class MM4ADs002725Tests(unittest.TestCase):
    def test_ttl10_excludes_relayed_code47_and_rejects_gaps(self) -> None:
        lines = ["onset\tduration\ttrial_type", "0.001\t0.001\t47", "1.801\t0.001\t47"]
        for k in range(5):
            lines.append(f"{10.0 + 2.0 * k:.3f}\t0.001\t10")
            lines.append(f"{10.5 + 2.0 * k:.3f}\t0.001\t47")
        times = parse_ds002725_ttl10_events("\n".join(lines))
        self.assertEqual(times, (10.0, 12.0, 14.0, 16.0, 18.0))

        bad_lines = ["onset\tduration\ttrial_type", "10.0\t0.001\t10", "14.0\t0.001\t10"]
        with self.assertRaises(ValueError):
            parse_ds002725_ttl10_events("\n".join(bad_lines))

    def test_reconcile_bold_volumes_zero_vs_four_dummy_transient(self) -> None:
        rms_steady = np.full(29, 18.0)
        self.assertEqual(reconcile_bold_volumes_and_dummy_offset(30, 30, rms_steady), 0)

        rms_dummy4 = np.concatenate(([42.0, 38.0, 33.0, 27.0], np.full(29, 18.0)))
        self.assertEqual(reconcile_bold_volumes_and_dummy_offset(34, 30, rms_dummy4), 4)

        with self.assertRaises(ValueError):
            reconcile_bold_volumes_and_dummy_offset(34, 30, np.full(33, 18.0))
        with self.assertRaises(ValueError):
            reconcile_bold_volumes_and_dummy_offset(32, 30, np.full(31, 18.0))

    def test_1000hz_to_200hz_resampling_and_scaling(self) -> None:
        rng = np.random.default_rng(7)
        t = np.arange(20000) / 1000.0
        # 10 Hz sine (50 uV = 5e-5 V) + 50 Hz line noise
        eeg_volts = np.tile(5e-5 * np.sin(2 * np.pi * 10.0 * t) + 1e-5 * np.sin(2 * np.pi * 50.0 * t), (19, 1))
        eeg_volts += 1e-6 * rng.standard_normal((19, 20000))
        out_uv = prepare_ds002725_eeg_1000hz_to_200hz(eeg_volts)
        self.assertEqual(out_uv.shape, (19, 4000))
        self.assertEqual(out_uv.dtype, np.float32)
        self.assertTrue(np.isfinite(out_uv).all())
        # Check uV / 100 scaling
        scaled = scale_cbramod_uv(out_uv)
        self.assertAlmostEqual(float(np.max(np.abs(scaled)) * 100.0), float(np.max(np.abs(out_uv))), places=4)

    def test_conventional_40s_features_shape_and_finiteness(self) -> None:
        rng = np.random.default_rng(11)
        x = (20.0 * rng.standard_normal((19, 40 * 200))).astype(np.float32)
        feats = conventional_eeg_features_40s(x)
        self.assertEqual(feats["log_band_power"].shape, (95,))
        self.assertEqual(feats["log_covariance"].shape, (190,))
        self.assertEqual(feats["log_band_power_plus_covariance"].shape, (285,))
        for v in feats.values():
            self.assertTrue(np.isfinite(v).all())

    def test_cbramod_encoder_vs_identity_projection_equivalence(self) -> None:
        import copy
        import torch
        import torch.nn as nn

        class DummyCB(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.patch_embedding = lambda x, mask=None: x * 2.0
                self.encoder = nn.Linear(4, 4)
                self.proj_out = nn.Linear(4, 4)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.proj_out(self.encoder(self.patch_embedding(x)))

        model = DummyCB().eval()
        id_model = copy.deepcopy(model)
        id_model.proj_out = nn.Identity()

        x = torch.randn(1, 3, 4)
        enc_feats, proj_out = extract_cbramod_both_readouts(model, x, torch_module=torch)
        self.assertTrue(torch.allclose(enc_feats, id_model(x), atol=1e-7))
        self.assertTrue(torch.allclose(proj_out, model(x), atol=1e-7))
        self.assertFalse(torch.allclose(enc_feats, proj_out))


if __name__ == "__main__":
    unittest.main()
