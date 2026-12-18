"""Tests for TIL-1B/C adapters (HUST Motor LODO and MMSA MOSI->CH-SIMS)."""

from __future__ import annotations

import unittest

import numpy as np

from acmmm.til.adapters.hust_adapter import FS_HZ, WINDOW_SAMPLES, load_hust_til_lodo
from acmmm.til.adapters.mmsa_adapter import load_mmsa_mosi_to_sims


class TestTIL1BCAdapters(unittest.TestCase):
    def test_hust_lodo_disjointness_and_shapes(self) -> None:
        b = load_hust_til_lodo("30HZ")
        self.assertEqual(b.n_classes, 6)
        self.assertEqual(b.modality_a.shape, (2538, 512))
        self.assertEqual(b.modality_b.shape, (2538, 512))
        self.assertEqual(len(b.role_indices("source_train")), 18 * 88)
        self.assertEqual(len(b.role_indices("source_select")), 18 * 21)
        self.assertEqual(len(b.role_indices("source_assess")), 18 * 24)
        self.assertEqual(len(b.role_indices("target_assess")), 6 * 24)

        # Environment disjointness
        src_envs = set(b.environment_id[b.role_indices("source_assess")].tolist())
        tgt_envs = set(b.environment_id[b.role_indices("target_assess")].tolist())
        self.assertEqual(src_envs, {"5HZ", "10HZ", "20HZ"})
        self.assertEqual(tgt_envs, {"30HZ"})

        # Chronological separation with >= 1-window exclusion margin per recording
        assert b.run_id is not None and b.original_timestamp is not None
        min_gap = 2.0 * WINDOW_SAMPLES / FS_HZ - 1e-9
        for rec in set(b.run_id[b.role_indices("source_train")].tolist()):
            t_tr = b.original_timestamp[(b.run_id == rec) & (b.split_role == "source_train")]
            t_sel = b.original_timestamp[(b.run_id == rec) & (b.split_role == "source_select")]
            t_ass = b.original_timestamp[(b.run_id == rec) & (b.split_role == "source_assess")]
            self.assertGreaterEqual(float(t_sel.min() - t_tr.max()), min_gap)
            self.assertGreaterEqual(float(t_ass.min() - t_sel.max()), min_gap)

    def test_mmsa_mosi_to_sims_disjointness_and_shapes(self) -> None:
        b = load_mmsa_mosi_to_sims()
        self.assertEqual(b.n_classes, 2)
        self.assertEqual(b.modality_a.shape, (1731, 768))
        self.assertEqual(b.modality_b.shape, (1731, 25))
        self.assertEqual(len(b.role_indices("target_assess")), 457)

        # Video disjointness across all 4 roles
        assert b.video_id is not None
        role_vids = {
            r: set(b.video_id[b.role_indices(r)].tolist())
            for r in ("source_train", "source_select", "source_assess", "target_assess")
        }
        self.assertEqual(len(role_vids["source_train"]), 32)
        self.assertEqual(len(role_vids["source_select"]), 10)
        self.assertEqual(len(role_vids["source_assess"]), 10)
        self.assertEqual(len(role_vids["target_assess"]), 59)
        keys = list(role_vids.keys())
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                self.assertEqual(len(role_vids[keys[i]] & role_vids[keys[j]]), 0)

        # Finite and non-constant features
        self.assertTrue(np.all(np.isfinite(b.modality_a)))
        self.assertTrue(np.all(np.isfinite(b.modality_b)))
        self.assertGreater(float(b.modality_a.std()), 0.0)
        self.assertGreater(float(b.modality_b.std()), 0.0)


if __name__ == "__main__":
    unittest.main()
