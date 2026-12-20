#!/usr/bin/env python3
"""Deterministic tests for CMJ-0A sealed-partition access guard (no dataset reads)."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from sealed_guard import SealedAccessError, SealedGuard, default_manifest_path


class TestSealedGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest_path = default_manifest_path()
        cls.guard = SealedGuard(cls.manifest_path)
        cls.manifest = json.loads(cls.manifest_path.read_text())

    def test_counts_and_partitions(self):
        self.assertEqual(len(self.guard.authorized_subjects), 130)
        self.assertEqual(len(self.guard.sealed_subjects), 21)
        self.assertEqual(len(self.guard.authorized_files()), 390)
        self.assertEqual(len(self.guard.authorized_subjects | self.guard.sealed_subjects), 151)
        self.assertFalse(self.guard.authorized_subjects & self.guard.sealed_subjects)

    def test_every_authorized_subject_allowed(self):
        for sid in sorted(self.guard.authorized_subjects):
            self.assertTrue(self.guard.is_authorized_subject(sid))
            paths = self.guard.assert_subject_paths_allowed(sid)
            self.assertEqual(len(paths), 3)
            self.assertTrue(all(p.startswith("recordings/" + sid) for p in paths))

    def test_every_sealed_subject_rejected(self):
        for sid in sorted(self.guard.sealed_subjects):
            with self.assertRaises(SealedAccessError):
                self.guard.raise_if_sealed(sid)
            with self.assertRaises(SealedAccessError):
                self.guard.assert_authorized_subject(sid)
            with self.assertRaises(SealedAccessError):
                self.guard.assert_path_allowed(f"recordings/{sid}.edf")
            with self.assertRaises(SealedAccessError):
                self.guard.assert_path_allowed(f"recordings/{sid}_sleepscoring.txt")

    def test_unknown_and_case_variants_rejected(self):
        for bad in ["SN999", "sn001", "SN014", "recording/SN001.edf", ""]:
            with self.assertRaises(SealedAccessError):
                self.guard.assert_authorized_subject(bad)

    def test_path_guards(self):
        sample = sorted(self.guard.authorized_subjects)[0]
        good = f"recordings/{sample}.edf"
        self.assertEqual(self.guard.assert_path_allowed(good), good)
        for bad in [
            f"/recordings/{sample}.edf", f"recordings/../recordings/{sample}.edf",
            f"recordings/{sample}.txt", f"recordings/{sample}_other.edf",
            f"other/{sample}.edf", "recordings/", "manifest.json",
        ]:
            with self.assertRaises(SealedAccessError):
                self.guard.assert_path_allowed(bad)

    def test_tampered_manifest_rejected(self):
        tampered = copy.deepcopy(self.manifest)
        tampered["partitions"]["sealed_final_test"]["subject_ids"].append("SN001")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "tampered.json"
            p.write_text(json.dumps(tampered))
            with self.assertRaises(ValueError):
                SealedGuard(p)
        # payload hash mismatch without re-signing
        tampered2 = copy.deepcopy(self.manifest)
        tampered2["unique_participant_basis"] = "tampered"
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "tampered2.json"
            p.write_text(json.dumps(tampered2))
            with self.assertRaises(ValueError):
                SealedGuard(p)


if __name__ == "__main__":
    unittest.main(verbosity=2)
