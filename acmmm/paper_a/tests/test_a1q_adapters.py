"""A1-Q Q3 adapter tests on synthetic stand-ins only (no real data)."""

from __future__ import annotations

import copy
import unittest
from pathlib import Path

import numpy as np

from acmmm.paper_a.benchmark_adapters import CremaDIronyAdapter, HatefulMemesAdapter
from acmmm.paper_a.q0_safeguards import Q0_SCHEMA_VERSION
from acmmm.paper_a.q3_synthetic_standins import make_crema_standin, make_hm_standin


class TestQ3Adapters(unittest.TestCase):
    def test_crema_positive_conversion_determinism_and_exclusion(self) -> None:
        m, f = make_crema_standin(seed=0)
        adapter = CremaDIronyAdapter()
        b1, meta1 = adapter.convert(m, f)
        b2, meta2 = adapter.convert(copy.deepcopy(m), copy.deepcopy(f))
        self.assertEqual(b1.dataset_id, "crema_d_irony")
        self.assertEqual(b1.n_classes, 7)
        self.assertEqual(len(b1.sample_id), 70)
        self.assertEqual(meta1["manifest_sha256"], meta2["manifest_sha256"])
        self.assertEqual(meta1["feature_sha256"], meta2["feature_sha256"])
        self.assertTrue(meta1["all_donor_role_closed"])
        self.assertTrue(meta1["contradiction_map_verified"])
        self.assertGreater(meta1["n_ironic"], 0)
        self.assertEqual(meta1["n_ironic"], meta1["n_donors"])
        self.assertEqual(meta1["coverage"]["per_role"]["development_assess"]["n_classes_present"], 7)
        self.assertEqual(meta1["coverage"]["per_role"]["confirmation_assess"]["n_classes_present"], 7)
        np.testing.assert_array_equal(b1.modality_a, b2.modality_a)
        np.testing.assert_array_equal(b1.modality_b, b2.modality_b)
        np.testing.assert_array_equal(b1.target, b2.target)
        self.assertEqual(b1.observation_provenance, b2.observation_provenance)
        # Physical development exclusion removes confirmation rows and edits there cannot leak.
        dev, dmeta = adapter.to_development_bundle(b1)
        self.assertFalse(np.any(dev.split_role == "confirmation_assess"))
        self.assertEqual(dmeta["excluded_row_count"], 14)
        self.assertTrue(dmeta["confirmation_physically_excluded"])
        self.assertEqual(len(dev.sample_id), 56)
        # Mutate confirmation record + features; development bundle identical.
        m2 = copy.deepcopy(m)
        f2 = copy.deepcopy(f)
        f2["modality_a"][-14:] += 99.0
        f2["modality_b"][-14:] -= 77.0
        bm, _ = adapter.convert(m2, f2)
        dev2, dmeta2 = adapter.to_development_bundle(bm)
        self.assertEqual(dmeta["kept_bundle_manifest_sha256"], dmeta2["kept_bundle_manifest_sha256"])
        for k in ("sample_id", "group_id", "environment_id", "modality_a", "modality_b", "target", "split_role"):
            np.testing.assert_array_equal(getattr(dev, k), getattr(dev2, k))

    def test_hm_positive_conversion_determinism_and_exclusion(self) -> None:
        m, f = make_hm_standin(seed=0)
        adapter = HatefulMemesAdapter()
        b1, meta1 = adapter.convert(m, f)
        b2, meta2 = adapter.convert(copy.deepcopy(m), copy.deepcopy(f))
        self.assertEqual(b1.dataset_id, "hateful_memes")
        self.assertEqual(b1.n_classes, 2)
        self.assertEqual(len(b1.sample_id), 20)
        self.assertEqual(meta1["manifest_sha256"], meta2["manifest_sha256"])
        self.assertEqual(meta1["image_subdir"], "img_clean")
        self.assertEqual(meta1["coverage"]["per_role"]["development_assess"]["n_classes_present"], 2)
        self.assertEqual(meta1["coverage"]["per_role"]["confirmation_assess"]["n_classes_present"], 2)
        np.testing.assert_array_equal(b1.modality_a, b2.modality_a)
        np.testing.assert_array_equal(b1.modality_b, b2.modality_b)
        dev, dmeta = adapter.to_development_bundle(b1)
        self.assertFalse(np.any(dev.split_role == "confirmation_assess"))
        self.assertEqual(dmeta["excluded_row_count"], 4)
        self.assertEqual(len(dev.sample_id), 16)
        m2 = copy.deepcopy(m)
        for rec in m2["records"]:
            if rec["role"] == "confirmation_assess":
                rec["label"] = 1 - int(rec["label"])
        f2 = copy.deepcopy(f)
        f2["modality_a"][-4:] += 123.0
        bm, _ = adapter.convert(m2, f2)
        dev2, dmeta2 = adapter.to_development_bundle(bm)
        self.assertEqual(dmeta["kept_bundle_manifest_sha256"], dmeta2["kept_bundle_manifest_sha256"])
        for k in ("sample_id", "group_id", "environment_id", "modality_a", "modality_b", "target", "split_role"):
            np.testing.assert_array_equal(getattr(dev, k), getattr(dev2, k))

    def test_crema_fail_closed_categories(self) -> None:
        m, f = make_crema_standin(seed=0)
        adapter = CremaDIronyAdapter()
        # Duplicate sample id.
        m1 = copy.deepcopy(m)
        m1["records"][1]["sample_id"] = m1["records"][0]["sample_id"]
        with self.assertRaisesRegex(ValueError, "Duplicate CREMA sample_id"):
            adapter.convert(m1, f)
        # Duplicate video clip.
        m2 = copy.deepcopy(m)
        dup_clip = m2["records"][0]["video_clip_id"]
        m2["records"][1]["video_clip_id"] = dup_clip
        m2["records"][1]["audio_source_clip_id"] = dup_clip
        m2["records"][1]["audio_speaker_id"] = m2["records"][0]["video_speaker_id"]
        with self.assertRaisesRegex(ValueError, "Duplicate CREMA video_clip_id"):
            adapter.convert(m2, f)
        # Group leakage across roles via video speaker.
        m3 = copy.deepcopy(m)
        m3["records"][0]["video_speaker_id"] = m3["records"][-1]["video_speaker_id"]
        with self.assertRaisesRegex(ValueError, "Role/group leakage"):
            adapter.convert(m3, f)
        # Audio donor clip crossing roles.
        m4 = copy.deepcopy(m)
        other_clip = m4["records"][-1]["video_clip_id"]
        ironic = next(r for r in m4["records"] if r["label"] == 6)
        ironic["audio_source_clip_id"] = other_clip
        ironic["donor_clip"] = other_clip
        with self.assertRaisesRegex(ValueError, "audio donor clip"):
            adapter.convert(m4, f)
        # Missing donor clip.
        m5 = copy.deepcopy(m)
        ironic = next(r for r in m5["records"] if r["label"] == 6)
        ironic["audio_source_clip_id"] = "nonexistent_clip"
        ironic["donor_clip"] = "nonexistent_clip"
        with self.assertRaisesRegex(ValueError, "not found in manifest"):
            adapter.convert(m5, f)
        # Self donor / contradiction violation.
        m6 = copy.deepcopy(m)
        ironic = next(r for r in m6["records"] if r["label"] == 6)
        ironic["audio_source_clip_id"] = ironic["video_clip_id"]
        ironic["donor_clip"] = ironic["video_clip_id"]
        with self.assertRaisesRegex(ValueError, "self-donor"):
            adapter.convert(m6, f)
        m7 = copy.deepcopy(m)
        ironic = next(r for r in m7["records"] if r["label"] == 6)
        # Point donor to HAP (same emotion 1) instead of contradiction emotion.
        same = next(r for r in m7["records"] if r["role"] == ironic["role"] and r["original_emotion"] == 1 and r["label"] == 1)
        ironic["audio_source_clip_id"] = same["video_clip_id"]
        ironic["donor_clip"] = same["video_clip_id"]
        with self.assertRaisesRegex(ValueError, "contradiction_map"):
            adapter.convert(m7, f)
        # Non-integer / out-of-range labels fail before conversion.
        m8 = copy.deepcopy(m)
        m8["records"][0]["label"] = 1.0
        with self.assertRaisesRegex(ValueError, "label must be integer"):
            adapter.convert(m8, f)
        m9 = copy.deepcopy(m)
        m9["records"][0]["label"] = 99
        with self.assertRaisesRegex(ValueError, "label outside"):
            adapter.convert(m9, f)
        # Row identity/order drift and nonfinite features.
        f1 = copy.deepcopy(f)
        f1["sample_id"][0], f1["sample_id"][1] = f1["sample_id"][1], f1["sample_id"][0]
        with self.assertRaisesRegex(ValueError, "row identity mismatch"):
            adapter.convert(m, f1)
        f2 = copy.deepcopy(f)
        f2["modality_a"][0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            adapter.convert(m, f2)
        f3 = copy.deepcopy(f)
        f3.pop("modality_b")
        with self.assertRaisesRegex(ValueError, "features must contain"):
            adapter.convert(m, f3)
        # Missing required class in one role fails coverage.
        m10 = copy.deepcopy(m)
        role_sars = [r for r in m10["records"] if r["role"] == "development_assess" and r["label"] == 6]
        for r in role_sars:
            r["label"] = 0
            r["original_emotion"] = 0
            r["audio_source_clip_id"] = r["video_clip_id"]
            r["donor_clip"] = r["video_clip_id"]
            r["is_ironic"] = False
            r["audio_speaker_id"] = r["video_speaker_id"]
        with self.assertRaisesRegex(ValueError, "Missing required classes in role development_assess"):
            adapter.convert(m10, f)
        # Missing provenance.
        m11 = copy.deepcopy(m)
        m11["provenance"] = {"source_version": ""}
        with self.assertRaisesRegex(ValueError, "source_version"):
            adapter.convert(m11, f)

    def test_hm_fail_closed_categories(self) -> None:
        m, f = make_hm_standin(seed=0)
        adapter = HatefulMemesAdapter()
        m1 = copy.deepcopy(m)
        m1["records"][1]["id"] = m1["records"][0]["id"]
        with self.assertRaisesRegex(ValueError, "Duplicate HM id"):
            adapter.convert(m1, f)
        m2 = copy.deepcopy(m)
        m2["records"][1]["text"] = m2["records"][0]["text"].upper() + "  "
        with self.assertRaisesRegex(ValueError, "Duplicate normalized HM text"):
            adapter.convert(m2, f)
        m3 = copy.deepcopy(m)
        m3["records"][1]["image_sha256"] = m3["records"][0]["image_sha256"]
        with self.assertRaisesRegex(ValueError, "Duplicate HM image hash"):
            adapter.convert(m3, f)
        # Every group family can trigger cross-role leakage.
        for field in ("group_id", "template_group_id", "phrase_group_id", "source_group_id"):
            mm = copy.deepcopy(m)
            mm["records"][0][field] = mm["records"][-1][field]
            with self.assertRaisesRegex(ValueError, "Role/group leakage"):
                adapter.convert(mm, f)
        # OCR-leaking original image variant rejected.
        m4 = copy.deepcopy(m)
        m4["records"][0]["image_subdir"] = "img"
        with self.assertRaisesRegex(ValueError, "img_clean"):
            adapter.convert(m4, f)
        # test_unseen is unlabeled and cannot enter target roles.
        m5 = copy.deepcopy(m)
        m5["records"][0]["split"] = "test_unseen"
        with self.assertRaisesRegex(ValueError, "test_unseen"):
            adapter.convert(m5, f)
        # Missing text / missing features / nonfinite / row drift.
        m6 = copy.deepcopy(m)
        m6["records"][0]["text"] = "   "
        with self.assertRaisesRegex(ValueError, "empty id/text"):
            adapter.convert(m6, f)
        f1 = copy.deepcopy(f)
        f1.pop("modality_a")
        with self.assertRaisesRegex(ValueError, "features must contain"):
            adapter.convert(m, f1)
        f2 = copy.deepcopy(f)
        f2["sample_id"][1] = f2["sample_id"][0]
        with self.assertRaisesRegex(ValueError, "row identity mismatch"):
            adapter.convert(m, f2)
        f3 = copy.deepcopy(f)
        f3["modality_b"][0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            adapter.convert(m, f3)
        # Missing class in one role.
        m7 = copy.deepcopy(m)
        for rec in m7["records"]:
            if rec["role"] == "confirmation_assess" and rec["label"] == 1:
                rec["label"] = 0
        with self.assertRaisesRegex(ValueError, "Missing required classes in role confirmation_assess"):
            adapter.convert(m7, f)
        # Non-integer label rejected.
        m8 = copy.deepcopy(m)
        m8["records"][0]["label"] = 1.0
        with self.assertRaisesRegex(ValueError, "label must be integer"):
            adapter.convert(m8, f)


if __name__ == "__main__":
    unittest.main()
