"""Synthetic unit/contract tests for P6-A1 adapters and pooling (no real scans)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

import p6a1_common as common
import p6a1_conventional as conv
import p6a1_data as data
import p6a1_historical_support as support
import p6a1_pooling as pooling
import p6a1_qualify_conventional as qual_conv


class ContractAndSupportTests(unittest.TestCase):
    def test_frozen_config_protocol_and_allowlist(self) -> None:
        cfg = common.verify_config_frozen()
        common.verify_protocol_frozen()
        self.assertEqual(cfg["status"], "FROZEN_BEFORE_REAL_SCAN_INFERENCE")
        allowed = common.authorized_scan_ids()
        self.assertEqual(len(allowed), 3)
        self.assertEqual(len(set(allowed)), 3)
        self.assertEqual(len({s.split("-", 1)[0] for s in allowed}), 3)
        split = common.load_json(common.ROOT / common.IMMUTABLE_SPLIT_RELATIVE)
        self.assertTrue(set(allowed) <= set(split["train"]))
        # Fail closed on a real development-role and exposed-test-role scan ID.
        for role in ("dev", "test"):
            with self.assertRaises(PermissionError):
                common.assert_authorized_scan(split[role][0])
        with self.assertRaises(PermissionError):
            common.assert_authorized_scan("not-a-scan")

    def test_channel_contracts_and_dims(self) -> None:
        self.assertEqual(len(common.CHANNELS_19), 19)
        self.assertEqual(len(set(common.CHANNELS_19)), 19)
        self.assertEqual(len(common.CHANNELS_26), 26)
        self.assertEqual(list(common.SUPPORT), list(range(33, 534)))
        self.assertEqual(len(common.SUPPORT), 501)
        self.assertEqual(common.BANDS_HZ, ((0.5, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)))

    def test_historical_support_fixtures(self) -> None:
        result = support.fixture_checks()
        self.assertTrue(all(v for k, v in result.items() if isinstance(v, bool)))
        self.assertGreater(result["full_record_filter_context_max_abs_change"], 0.0)

    def test_metadata_only_scan_listing_has_no_payload_access(self) -> None:
        metadata, files = data.load_training_metadata()
        self.assertEqual(metadata["sha"], common.DATASET_REVISION)
        self.assertTrue(any("EEG_set/" in key for key in files))
        self.assertTrue(all("lfs" in row for row in files.values()))

    def test_support_metadata_checks_accepts_historical_row_index_contract(self) -> None:
        frames = np.arange(8, 575, dtype=np.int64)
        triggers = 3360 + np.arange(567, dtype=np.int64) * 420
        rows = np.arange(33, 534, dtype=np.int64)
        loaded = {
            "frames": frames,
            "trigger_samples": triggers,
            "support_frames": rows,
            "support_frame_labels": frames[rows],
            "support_ends": triggers[rows],
            "channels_used": common.CHANNELS_19,
            "eeg_microvolts": np.zeros((19, 10), dtype=np.float32),
            "source_samples": 301875,
        }
        checks = support.support_metadata_checks(loaded)
        self.assertTrue(all(checks.values()))


class PoolingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(11)

    def test_cbramod_and_labram_pooling_independent_reference(self) -> None:
        tokens = self.rng.normal(size=(2, 19, 16, 200)).astype(np.float32)
        c = pooling.cbra_mod_poolings(tokens)
        self.assertEqual(c["ordered4"].shape, (2, 800))
        self.assertEqual(c["global"].shape, (2, 200))
        np.testing.assert_allclose(c["ordered4"], pooling.independent_ordered4_channel_tokens(tokens), atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(c["global"], pooling.independent_global_channel_tokens(tokens), atol=1e-6, rtol=1e-6)
        l4 = pooling.labram_poolings(tokens)
        lf = pooling.labram_poolings(tokens.reshape(2, 19 * 16, 200))
        np.testing.assert_allclose(l4["ordered4"], lf["ordered4"], atol=0, rtol=0)
        np.testing.assert_allclose(l4["ordered4"], pooling.independent_ordered4_channel_tokens(tokens), atol=1e-6, rtol=1e-6)

    def test_reve_patch_assignment_and_pooling(self) -> None:
        mapping = pooling.reve_bin_assignment()
        self.assertEqual(len(mapping["starts"]), 17)
        self.assertEqual(mapping["starts"][-1], 2880)
        self.assertEqual(mapping["last_patch_end"], 3080)
        self.assertEqual(mapping["uncovered_tail_samples"], 120)
        self.assertEqual(mapping["counts"], {0: 4, 1: 5, 2: 4, 3: 4})
        tokens = self.rng.normal(size=(1, 19, 17, 512)).astype(np.float32)
        p = pooling.reve_poolings(tokens)
        self.assertEqual(p["ordered4"].shape, (1, 2048))
        self.assertEqual(p["global"].shape, (1, 512))
        np.testing.assert_allclose(p["ordered4"], pooling.independent_reve_ordered4(tokens), atol=1e-5, rtol=1e-5)

    def test_ubm_pooling_independent_and_order_fixture(self) -> None:
        h0 = self.rng.normal(size=(2, 304, 768)).astype(np.float32)
        h1 = self.rng.normal(size=(2, 304, 768)).astype(np.float32)
        p = pooling.ubm_poolings(h0, h1)
        self.assertEqual(p["ordered2"].shape, (2, 1536))
        self.assertEqual(p["global"].shape, (2, 768))
        np.testing.assert_allclose(p["ordered2"], pooling.independent_ubm_ordered2(h0, h1), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(p["global"], pooling.independent_ubm_global(h0, h1), atol=1e-5, rtol=1e-5)
        swapped = pooling.ubm_poolings(h1, h0)
        np.testing.assert_allclose(swapped["ordered2"][:, :768], p["ordered2"][:, 768:], atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(swapped["ordered2"][:, 768:], p["ordered2"][:, :768], atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(swapped["global"], p["global"], atol=1e-5, rtol=1e-5)

    def test_eegpt_layout_dims_and_summary_not_temporal_bins(self) -> None:
        x = self.rng.normal(size=(1, 64, 4, 512)).astype(np.float32)
        p = pooling.eegpt_poolings(x)
        self.assertEqual(p["ordered4"].shape, (1, 4 * 4 * 512))
        self.assertEqual(p["global"].shape, (1, 4 * 512))
        # Permuting temporal bin order changes ordered output but leaves global invariant.
        y = x.reshape(1, 4, 16, 4, 512)[:, [2, 0, 3, 1]].reshape(1, 64, 4, 512)
        q = pooling.eegpt_poolings(y)
        self.assertFalse(np.allclose(p["ordered4"], q["ordered4"]))
        np.testing.assert_allclose(p["global"], q["global"], atol=1e-5, rtol=1e-5)

    def test_controlled_permutation_fixture(self) -> None:
        fixture = pooling.permutation_fixture()
        tokens = fixture["tokens"]
        ordered = pooling.cbra_mod_poolings(tokens)["ordered4"]
        glob = pooling.cbra_mod_poolings(tokens)["global"]
        for idx, value in enumerate(fixture["ordered_bins"]):
            np.testing.assert_allclose(ordered[:, idx * 200 : (idx + 1) * 200], value, atol=1e-5)
        np.testing.assert_allclose(glob, 277.75, atol=1e-4)
        order = fixture["permutation_bin_order"]
        permuted = np.concatenate([tokens[:, :, 4 * b : 4 * (b + 1), :] for b in order], axis=2)
        ordered_p = pooling.cbra_mod_poolings(permuted)["ordered4"]
        glob_p = pooling.cbra_mod_poolings(permuted)["global"]
        self.assertFalse(np.allclose(ordered, ordered_p))
        np.testing.assert_allclose(glob, glob_p, atol=1e-5)

    def test_brainof_output_shape_check(self) -> None:
        out = pooling.brainof_pooling(self.rng.normal(size=(2, 256)).astype(np.float32))
        self.assertEqual(out.shape, (2, 256))
        with self.assertRaises(data.DataContractError):
            pooling.brainof_pooling(np.zeros((2, 200), dtype=np.float32))


class ConventionalTests(unittest.TestCase):
    def test_synthetic_conventional_checks(self) -> None:
        out = qual_conv.synthetic_conventional_checks()
        self.assertEqual(out["c1_shape"], [2, 380])
        self.assertEqual(out["c1_global_shape"], [2, 95])
        self.assertEqual(out["c2_shape"], [2, 1140])
        self.assertEqual(out["c2_global_shape"], [2, 285])
        self.assertTrue(out["c1_vs_independent_reference"]["within_tolerance"])
        self.assertTrue(out["c2_logcov_vs_independent_reference"]["within_tolerance"])
        self.assertTrue(out["constant_input_fails_closed"])
        self.assertTrue(out["rank_deficient_finite"])

    def test_26_channel_historical_dims_and_pooling_shapes(self) -> None:
        rng = np.random.default_rng(7)
        w = rng.normal(scale=5.0, size=(1, 26, 3200)).astype(np.float32)
        c1 = conv.extract_c1(w, n_channels=26)
        c2 = conv.extract_c2(w, n_channels=26)
        self.assertEqual(c1.shape, (1, 520))
        self.assertEqual(c2.shape, (1, 1924))
        self.assertEqual(conv.global_c1(c1, n_channels=26).shape, (1, 130))
        self.assertEqual(conv.global_c2(c2, n_channels=26).shape, (1, 481))
        # channel order is explicit in flattened output
        perm = np.arange(25, -1, -1)
        c1_perm = conv.extract_c1(w[:, perm, :], n_channels=26)
        self.assertFalse(np.allclose(c1, c1_perm))


if __name__ == "__main__":
    unittest.main()
