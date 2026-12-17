"""Task D mandatory pre-score verification tests for GT-1 (fixture seeds 0..2 only)."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from acmmm.qa.gt0_benchmark import DEFAULT_MST_DISTILL_PATH, generate_gt0_dataset
from acmmm.qa.gt0_runner import MLPNet
from acmmm.qa.gt1_benchmark import (
    GT1_SEEDS,
    PAIRING_CONDITIONS,
    build_teacher_bank,
    create_label_budget,
    require_official_kd,
)
from acmmm.qa.gt1_reference import (
    compute_accuracy_and_macro_f1,
    reference_event_mean_logits,
    summarize_paired_differences,
)
from acmmm.qa.gt1_runner import _train_teacher, build_gt1_teacher_targets, run_gt1_cell


class TestGT1PreScoreVerification(unittest.TestCase):
    def test_fixture_seeds_disjoint_from_experimental_seeds(self) -> None:
        self.assertEqual(GT1_SEEDS, tuple(range(10, 20)))

    def test_label_budgets_and_hidden_label_isolation(self) -> None:
        ds = generate_gt0_dataset(0)
        b_scarce = create_label_budget(ds.student_train, events_per_class=2, seed=0)
        self.assertEqual(b_scarce.n_labeled, 32)
        self.assertEqual(b_scarce.n_unlabeled, 128)
        self.assertTrue(np.all(b_scarce.y_visible[~b_scarce.labeled_mask] == -1))
        self.assertTrue(np.all(b_scarce.y_visible[b_scarce.labeled_mask] == ds.student_train.y[b_scarce.labeled_mask]))
        # 2 complete events per class -> 8 events total, 2 per class
        labeled_evs = np.unique(ds.student_train.event_id[b_scarce.labeled_mask])
        self.assertEqual(len(labeled_evs), 8)

        b_full = create_label_budget(ds.student_train, events_per_class=None, seed=0)
        self.assertEqual(b_full.n_labeled, 160)
        self.assertEqual(b_full.n_unlabeled, 0)

    def test_three_pairing_conditions_and_metadata_preservation(self) -> None:
        ds = generate_gt0_dataset(1)
        st = ds.student_train
        for cond in PAIRING_CONDITIONS:
            for rate in (0.0, 0.50, 1.0):
                bank = build_teacher_bank(st, condition=cond, corruption_rate=rate, seed=1)
                self.assertAlmostEqual(float(bank.inst_corrupted_mask.mean()), rate, places=6)
                if cond in ("within_event_mismatch", "cross_event_mismatch"):
                    self.assertTrue(np.array_equal(bank.event_ptr, st.event_id))
                    self.assertEqual(float(bank.event_corrupted_mask.mean()), 0.0)
                else:
                    self.assertAlmostEqual(float(bank.event_corrupted_mask.mean()), rate, places=6)

                if cond == "within_event_mismatch" and rate > 0.0:
                    c_idx = np.where(bank.inst_corrupted_mask)[0]
                    self.assertTrue(np.all(bank.bank_event_id[bank.inst_ptr[c_idx]] == st.event_id[c_idx]))
                    self.assertTrue(np.all(bank.inst_ptr[c_idx] != c_idx))
                if cond == "cross_event_mismatch" and rate > 0.0:
                    c_idx = np.where(bank.inst_corrupted_mask)[0]
                    self.assertTrue(np.all(bank.bank_event_id[bank.inst_ptr[c_idx]] != st.event_id[c_idx]))

    def test_official_kd_required_no_fallback(self) -> None:
        with self.assertRaises(FileNotFoundError):
            require_official_kd(Path("/nonexistent/path/MST-Distill"))
        fn = require_official_kd(DEFAULT_MST_DISTILL_PATH)
        self.assertTrue(callable(fn))

    def test_independent_reference_targets_metrics_and_teachers(self) -> None:
        ds = generate_gt0_dataset(2)
        t_inf, t_mean, t_std, inf_acc = _train_teacher(ds, informative=True, seed=2)
        t_uninf, _, _, uninf_acc = _train_teacher(ds, informative=False, seed=2)
        self.assertGreater(inf_acc, 0.85)
        self.assertLess(uninf_acc, 0.42)

        bank = build_teacher_bank(ds.student_train, condition="cross_event_mismatch", corruption_rate=0.50, seed=2)
        targets = build_gt1_teacher_targets(t_inf, t_mean, t_std, bank, seed=2)
        with torch.no_grad():
            x_norm = ((bank.teacher_bank_x_t - t_mean) / t_std).astype(np.float32)
            bank_logits = t_inf(torch.from_numpy(x_norm)).numpy()
        ref_ev = reference_event_mean_logits(bank_logits, bank.bank_event_id, bank.event_ptr)
        self.assertAlmostEqual(float(np.max(np.abs(targets["event_level"] - ref_ev))), 0.0, places=6)

        y_true = np.array([0, 1, 2, 3, 0, 1, 2, 3])
        y_pred = np.array([0, 2, 2, 3, 1, 1, 2, 0])
        acc, f1 = compute_accuracy_and_macro_f1(y_true, y_pred)
        self.assertAlmostEqual(acc, float(np.mean(y_true == y_pred)), places=7)
        self.assertAlmostEqual(f1, float(f1_score(y_true, y_pred, average="macro")), places=7)

        pair = summarize_paired_differences([0.6, 0.7], [0.5, 0.65])
        self.assertAlmostEqual(pair["mean"], 0.075, places=7)
        self.assertEqual(pair["wins"], 2)

        # Smoke-check full single cell on fixture seed 2
        self.assertEqual(sum(p.numel() for p in MLPNet().parameters()), 1860)
        kd_fn = require_official_kd(DEFAULT_MST_DISTILL_PATH)
        cell = run_gt1_cell(
            ds,
            budget_name="label_scarce",
            condition="cross_event_mismatch",
            corruption=0.50,
            informative_teacher=True,
            official_kd_fn=kd_fn,
        )
        self.assertEqual(cell["n_labeled"], 32)
        self.assertEqual(cell["n_unlabeled"], 128)
        self.assertGreater(cell["teacher_orig_val_acc"], 0.85)
        self.assertLess(cell["uninf_orig_val_acc"], 0.42)


if __name__ == "__main__":
    unittest.main()
