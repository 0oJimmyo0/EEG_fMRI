"""Task B verification tests for GT-2-V controlled repairs and extended gate replay."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import torch

from acmmm.qa.gt1_benchmark import require_official_kd
from acmmm.qa.gt2v_repair import (
    FROZEN_WEIGHT_DECAY,
    independent_replay_gt2_full,
    train_student_ce_repaired,
    train_student_hard_repaired,
    train_student_soft_kd_repaired,
)


class TestGT2VRepairs(unittest.TestCase):
    def test_empty_confidence_mask_disables_aux_loss(self) -> None:
        rng = np.random.default_rng(77)
        x_tr = rng.normal(size=(40, 74)).astype(np.float32)
        y_true = np.array([0, 1] * 20, dtype=np.int64)
        lab_mask = np.zeros(40, dtype=bool)
        lab_mask[:10] = True
        y_vis = np.where(lab_mask, y_true, -1)
        x_val = rng.normal(size=(20, 74)).astype(np.float32)
        seg_val = np.repeat(np.arange(10), 2)
        seg_y_val = np.array([0, 1] * 5, dtype=np.int64)

        empty_aux = np.zeros(40, dtype=bool)
        pseudo_garbage = np.ones(40, dtype=np.int64)
        m_ce, _ = train_student_ce_repaired(x_tr, y_vis, lab_mask, x_val, seg_val, seg_y_val, seed=5)
        m_hard, _, disabled = train_student_hard_repaired(
            x_tr, y_vis, lab_mask, empty_aux, pseudo_garbage, x_val, seg_val, seg_y_val, alpha=0.75, seed=5
        )
        self.assertTrue(disabled)
        for p1, p2 in zip(m_ce.parameters(), m_hard.parameters()):
            self.assertTrue(torch.allclose(p1, p2))

    def test_label_isolation_and_soft_kd_matched_mask(self) -> None:
        rng = np.random.default_rng(88)
        x_tr = rng.normal(size=(20, 74)).astype(np.float32)
        lab_mask = np.zeros(20, dtype=bool)
        lab_mask[:6] = True
        y_vis_leaky = np.ones(20, dtype=np.int64)  # leaks unlabeled labels
        x_val = rng.normal(size=(10, 74)).astype(np.float32)
        seg_val = np.arange(10)
        seg_y_val = np.array([0, 1] * 5, dtype=np.int64)

        with self.assertRaises(ValueError):
            train_student_ce_repaired(x_tr, y_vis_leaky, lab_mask, x_val, seg_val, seg_y_val, seed=0)

        y_vis = np.where(lab_mask, np.array([0, 1] * 10, dtype=np.int64), -1)
        t_log = rng.normal(size=(20, 2)).astype(np.float32)
        kd_fn = require_official_kd()
        mod, _ = train_student_soft_kd_repaired(
            x_tr, y_vis, lab_mask, ~lab_mask, t_log, x_val, seg_val, seg_y_val,
            alpha=0.5, seed=0, official_kd_fn=kd_fn, weight_decay=FROZEN_WEIGHT_DECAY,
        )
        self.assertEqual(sum(p.numel() for p in mod.parameters()), 4930)

    def test_extended_replay_covers_historical_gt2_gates(self) -> None:
        res_p = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/gt2-results/gt2_results.json")
        preds_p = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/gt2-results/gt2_predictions_private.npz")
        if not res_p.exists() or not preds_p.exists():
            self.skipTest("Historical GT-2 artifacts not present")
        max_diff = independent_replay_gt2_full(res_p, preds_p)
        self.assertLess(max_diff, 1e-12)


if __name__ == "__main__":
    unittest.main()
