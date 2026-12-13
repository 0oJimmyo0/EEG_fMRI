"""Exercise the actual P0 feature loader with overlapping scan memberships."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import run_baselines as baseline
from feature_registry import resolve_cbramod_feature


class FeatureIdentityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        self.root = base / "p0"
        self.context = base / "context"
        self.pre = base / "unebolt" / "cbramod-upstream"
        self.random = base / "cbramod"
        self.new = self.root / "cbramod-missing-retry1"
        for path in (self.root, self.context, self.pre, self.random / "random-calibration",
                     self.random / "random-development", self.new):
            path.mkdir(parents=True, exist_ok=True)
        self.fit, self.dev, self.missing = "sub01-scan01", "sub02-scan01", "sub03-scan01"
        self.frames = np.arange(567)
        self.triggers = 420 * self.frames
        caches, pretrained, random_fit, random_dev, new = {}, {}, {}, {}, {}
        for scan in (self.fit, self.dev, self.missing):
            ctx = self.context / f"{scan}.npz"
            np.savez(ctx, frames=self.frames, trigger_samples=self.triggers)
            source = baseline.sha(ctx)
            caches[scan] = {"context_sha256": source}
            if scan != self.missing:
                pretrained[scan] = self.write_feature(self.pre / f"{scan}.npz", 1., source)
                role = "random-calibration" if scan == self.fit else "random-development"
                record = self.write_feature(self.random / role / f"{scan}.npz", -2., source)
                (random_fit if scan == self.fit else random_dev)[scan] = record
            else:
                for model, value in (("pretrained", 3.), ("random", -4.)):
                    record = self.write_feature(self.new / f"{model}-{scan}.npz", value, source)
                    new[f"{model}:{scan}"] = {"sha256": record["sha256"],
                                               "source_context_sha256": source}
        (self.root / "manifest.json").write_text(json.dumps({"caches": caches}))
        (self.pre.parent / "cbramod-upstream.json").write_text(json.dumps({"runs": pretrained}))
        (self.random / "random-calibration.json").write_text(json.dumps({"runs": random_fit}))
        (self.random / "random-development.json").write_text(json.dumps({"runs": random_dev}))
        self.verification = {"new_records": new}
        self.pretrained, self.random_fit, self.random_dev = pretrained, random_fit, random_dev
        p = patch.multiple(baseline, ROOT=self.root, CONTEXT=self.context,
                           CB_PREV=self.pre, CB_RANDOM=self.random)
        p.start()
        self.addCleanup(p.stop)

    def write_feature(self, path, value, source):
        np.savez(path, frames=self.frames, triggers=self.triggers,
                 features=np.full((567, 800), value, dtype=np.float32))
        return {"sha256": baseline.sha(path), "source": source}

    def test_reused_calibration_and_development_use_correct_encoder(self):
        for scan in (self.fit, self.dev):
            for name, value in (("frozen_cbramod_ridge", 1.), ("random_cbramod_ridge", -2.)):
                with self.subTest(scan=scan, model=name):
                    np.testing.assert_array_equal(
                        baseline.load_feature(scan, name, self.verification),
                        np.full((567, 800), value))

    def test_missing_scan_uses_correct_new_encoder(self):
        for name, value in (("frozen_cbramod_ridge", 3.), ("random_cbramod_ridge", -4.)):
            np.testing.assert_array_equal(
                baseline.load_feature(self.missing, name, self.verification),
                np.full((567, 800), value))

    def test_duplicate_and_missing_model_specific_cache_rejected(self):
        args = (self.pre, self.random, self.new)
        with self.assertRaises(ValueError):
            resolve_cbramod_feature(self.fit, "random_cbramod_ridge", self.pretrained,
                                    self.random_fit, self.random_fit, {}, *args)
        with self.assertRaises(ValueError):
            resolve_cbramod_feature(self.fit, "random_cbramod_ridge", self.pretrained,
                                    {}, {}, {}, *args)

    def test_wrong_model_cache_hash_rejected(self):
        path = self.random / "random-calibration" / f"{self.fit}.npz"
        path.write_bytes((self.pre / f"{self.fit}.npz").read_bytes())
        with self.assertRaisesRegex(ValueError, "provenance"):
            baseline.load_feature(self.fit, "random_cbramod_ridge", self.verification)

    def test_unregistered_scan_rejected(self):
        with self.assertRaisesRegex(ValueError, "sealed manifest"):
            baseline.load_feature("sub99-scan01", "random_cbramod_ridge", self.verification)


if __name__ == "__main__":
    unittest.main()
