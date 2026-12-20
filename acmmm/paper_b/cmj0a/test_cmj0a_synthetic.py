#!/usr/bin/env python3
"""Deterministic synthetic tests for CMJ-0A independent replay (no production QA/split imports)."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import replay_cmj0a_independent as r


class TestCMJ0ASynthetic(unittest.TestCase):
    def test_synthetic_edf_channel_unit_sampling(self):
        res = r.synthetic_edf_tests()
        self.assertTrue(res["edf_fixture_ok"])
        self.assertEqual(res["n_channels"], 8)
        self.assertEqual(res["sfreq_hz"], 256.0)
        expected0 = -800.0 + (0.0 - (-32768.0)) * (1600.0 / (32767.0 - (-32768.0)))
        self.assertAlmostEqual(res["phys0_uV"], expected0, places=9)
        self.assertAlmostEqual(res["ecg_max_uV"], 2400.0, places=6)

    def test_synthetic_annotation_alignment(self):
        res = r.synthetic_annotation_tests()
        self.assertTrue(res["annotation_fixture_ok"])
        self.assertEqual(res["n_annotations"], 5)
        self.assertEqual(res["stage_rows"], 4)
        self.assertLessEqual(res["max_onset_diff_s"], r.TOL_ONSET)

    def test_independent_partition_reproduction(self):
        stage = Path(__file__).resolve().parent
        manifest = json.loads((stage / "HMC_FROZEN_PARTITION_MANIFEST.json").read_text())
        records = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0a/refs/cmj0p/hmc_metadata/RECORDS")
        ok, detail = r.independent_partition_check(manifest, records)
        self.assertTrue(ok, detail)
        self.assertEqual(detail["authorized"], 130)
        self.assertEqual(detail["sealed"], 21)

    def test_independent_sealed_rejection_allowlist(self):
        stage = Path(__file__).resolve().parent
        manifest = json.loads((stage / "HMC_FROZEN_PARTITION_MANIFEST.json").read_text())
        auth = set(manifest["partitions"]["source_train"]["subject_ids"] + manifest["partitions"]["validation"]["subject_ids"] + manifest["partitions"]["dev_test"]["subject_ids"])
        sealed = set(manifest["partitions"]["sealed_final_test"]["subject_ids"])
        allowed = {f"recordings/{sid}{sfx}" for sid in auth for sfx in (".edf", "_sleepscoring.edf", "_sleepscoring.txt")}
        self.assertEqual(len(allowed), 390)
        self.assertFalse(auth & sealed)
        for sid in sealed:
            self.assertNotIn(f"recordings/{sid}.edf", allowed)
            self.assertNotIn(f"recordings/{sid}_sleepscoring.txt", allowed)
        for bad in ["recordings/../SN001.edf", "/recordings/SN001.edf", "recordings/SN999.edf", "manifest.json"]:
            self.assertNotIn(bad, allowed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
