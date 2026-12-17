"""Task F pre-score verification tests for GT-2 CMU-MOSI qualification."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from acmmm.qa.gt2_mosi_data import (
    GT2_CONDITIONS,
    MOSI_RAW_PATH,
    MOSIMLP,
    aggregate_segment_probs,
    load_mosi_dev_splits,
    segment_metrics,
)
from acmmm.qa.gt2_runner import (
    build_gt2_teacher_targets,
    build_mosi_teacher_bank,
    create_mosi_label_budget,
)


class TestGT2Verification(unittest.TestCase):
    def test_video_disjoint_partitions_and_label_budget(self) -> None:
        if not MOSI_RAW_PATH.exists():
            self.skipTest("mosi_raw.pkl not present")
        splits = load_mosi_dev_splits()
        vids = {k: set(v.seg_video_id.tolist()) for k, v in splits.items()}
        segs = {k: set(v.seg_id.tolist()) for k, v in splits.items()}
        names = list(splits.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                self.assertEqual(len(vids[names[i]] & vids[names[j]]), 0)
                self.assertEqual(len(segs[names[i]] & segs[names[j]]), 0)

        s_sp = splits["student_train"]
        b20 = create_mosi_label_budget(s_sp, frac=0.20, seed=0)
        self.assertAlmostEqual(b20.n_labeled_seg / len(s_sp.seg_y), 0.20, places=1)
        self.assertTrue(np.all(b20.y_inst_visible[~b20.inst_labeled_mask] == -1))
        self.assertTrue(np.all(b20.y_inst_visible[b20.inst_labeled_mask] == s_sp.y_inst[b20.inst_labeled_mask]))

    def test_class_agnostic_perturbations_and_repair(self) -> None:
        if not MOSI_RAW_PATH.exists():
            self.skipTest("mosi_raw.pkl not present")
        splits = load_mosi_dev_splits()
        s_sp = splits["student_train"]
        for cond in GT2_CONDITIONS:
            bank = build_mosi_teacher_bank(s_sp, condition=cond, corruption_rate=0.50, seed=0)
            if cond in ("within_segment_mismatch", "cross_segment_mismatch"):
                self.assertTrue(np.array_equal(bank.segment_ptr, s_sp.seg_id))
                self.assertEqual(float(bank.seg_corrupted_mask.mean()), 0.0)
            else:
                self.assertAlmostEqual(float(bank.seg_corrupted_mask.mean()), 0.50, places=3)

        # Deterministic repair on cross_segment_mismatch must replace out-of-segment pointers
        bank_cross = build_mosi_teacher_bank(s_sp, condition="cross_segment_mismatch", corruption_rate=0.50, seed=0)
        t_mod = MOSIMLP(300, 64, 2)
        t_mean = np.zeros((1, 300), dtype=np.float32)
        t_std = np.ones((1, 300), dtype=np.float32)
        targets = build_gt2_teacher_targets(t_mod, t_mean, t_std, bank_cross, seed=0)
        mismatch = bank_cross.bank_seg_id[bank_cross.inst_ptr] != bank_cross.segment_ptr
        self.assertTrue(np.allclose(targets["deterministic_repair"][mismatch], targets["event_level"][mismatch]))
        self.assertTrue(np.allclose(targets["deterministic_repair"][~mismatch], targets["exact_pair"][~mismatch]))

    def test_segment_aggregation_and_capacity(self) -> None:
        self.assertEqual(sum(p.numel() for p in MOSIMLP(74, 64, 2).parameters()), 4930)
        probs = np.array([[0.8, 0.2], [0.6, 0.4], [0.2, 0.8], [0.3, 0.7]], dtype=np.float32)
        seg_id = np.array([10, 10, 20, 20])
        seg_y = np.array([0, 1])
        uniq, seg_p = aggregate_segment_probs(probs, seg_id)
        self.assertEqual(uniq.tolist(), [10, 20])
        self.assertAlmostEqual(float(seg_p[0, 0]), 0.7, places=6)
        m = segment_metrics(probs, seg_id, seg_y)
        self.assertAlmostEqual(m["bacc"], 1.0, places=6)
        self.assertAlmostEqual(m["macro_f1"], 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
