"""Fast CPU regression tests for D1 contracts and metric definitions."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cache  # noqa: E402
import common  # noqa: E402
import d1_config  # noqa: E402
import neural  # noqa: E402


class D1ContractTests(unittest.TestCase):
    def test_support_is_frames_33_through_533(self):
        self.assertEqual(int(common.SUPPORT[0]), 33)
        self.assertEqual(int(common.SUPPORT[-1]), 533)
        self.assertEqual(len(common.SUPPORT), 501)

    def test_outer_and_inner_fold_disjointness_and_coverage(self):
        folds = d1_config.outer_folds()
        self.assertEqual(len(folds), 4)
        all_fit = set()
        all_val = set()
        for fit_ids, val_ids in folds:
            fit_people = {sid.split("-", 1)[0] for sid in fit_ids}
            val_people = {sid.split("-", 1)[0] for sid in val_ids}
            self.assertEqual(len(fit_people), 9)
            self.assertEqual(len(val_people), 3)
            self.assertFalse(fit_people & val_people)
            self.assertFalse(set(fit_ids) & set(val_ids))
            all_fit |= set(fit_ids)
            all_val |= set(val_ids)
            inner = d1_config.inner_three_folds(fit_ids)
            self.assertEqual(len(inner), 3)
            inner_val = set()
            for ifit, ival in inner:
                fp = {x.split("-", 1)[0] for x in ifit}
                vp = {x.split("-", 1)[0] for x in ival}
                self.assertEqual(len(fp), 6)
                self.assertEqual(len(vp), 3)
                self.assertFalse(fp & vp)
                self.assertEqual(set(ifit) & set(ival), set())
                self.assertEqual(set(ifit) | set(ival), set(fit_ids))
                inner_val |= set(ival)
            self.assertEqual(inner_val, set(fit_ids))
        self.assertEqual(len(all_val), 15)
        self.assertEqual(all_fit, all_val)

    def test_centered_waveforms_use_full_16s_window_and_valid_starts(self):
        eeg = np.arange(5000, dtype=np.float32).reshape(1, -1)
        ends = np.asarray([3200, 4000])
        waves = cache.centered_waveforms(eeg, ends)
        self.assertEqual(waves.shape, (2, 1, 3200))
        np.testing.assert_allclose(waves[0, 0], eeg[0, :3200] - eeg[0, :3201].mean())
        np.testing.assert_allclose(waves[1, 0], eeg[0, 800:4000] - eeg[0, 800:4001].mean())
        with self.assertRaises(ValueError):
            cache.centered_waveforms(eeg, np.asarray([5]))

    def test_lr_schedule_warmup_and_cosine_endpoints(self):
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        steps = 100
        lrs = [
            neural._set_step_lrs(optimizer, [1e-4], step, steps, 10, 1e-6)[0]
            for step in range(steps)
        ]
        self.assertAlmostEqual(lrs[0], 1e-5, places=12)
        self.assertAlmostEqual(lrs[9], 1e-4, places=12)
        self.assertGreater(lrs[-1], 1e-6)
        self.assertLess(lrs[-1], 2e-6)
        self.assertTrue(all(b <= a + 1e-12 for a, b in zip(lrs[10:], lrs[11:])))

    def test_participant_macro_nmse_matches_reference_statistic(self):
        target = np.zeros((567, 2), dtype=np.float64)
        pred = np.array([[1.0, -1.0], [2.0, -2.0], [0.5, 0.5],
                         [-1.0, 1.0], [3.0, 0.0], [0.0, 0.0]], dtype=np.float32)
        prediction = np.zeros((501, 2), dtype=np.float32)
        prediction[:6] = pred
        self.assertAlmostEqual(
            common.participant_macro_nmse(
                {"s": prediction}, ["s"], {"s": target},
                np.zeros(2), np.ones(2),
            ),
            float(np.mean(prediction.astype(np.float64) ** 2)),
            places=6,
        )

    def test_matched_head_initialization_and_frozen_masks(self):
        h1 = neural._make_head(12345)
        h2 = neural._make_head(12345)
        h3 = neural._make_head(23456)
        self.assertTrue(torch.equal(h1.weight, h2.weight))
        self.assertFalse(torch.equal(h1.weight, h3.weight))
        c1 = neural.make_model("C1", 12345)
        self.assertIsNone(c1.backbone)
        self.assertTrue(all(p.requires_grad for p in c1.parameters()))
        self.assertEqual(sum(p.numel() for p in c1.parameters()), 83200 * 64 + 64)

    def test_batch_row_gather_preserves_selected_rows(self):
        fit_rows = torch.arange(10, 20, dtype=torch.long)
        positions = torch.tensor([3, 1, 7], dtype=torch.long)
        selected = neural._batch_rows(fit_rows, positions, torch.device("cpu"))
        self.assertEqual(selected.tolist(), [13, 11, 17])

    def test_selection_paths_are_per_arm_and_cumulative(self):
        base = Path("/tmp/d1-selection-test")
        self.assertEqual(
            neural.selection_path("C1", base),
            base / "C1" / "C1-selection.json",
        )
        self.assertNotEqual(
            neural.selection_path("C3", base),
            neural.selection_path("C4", base),
        )

    def test_schedule_horizon_holds_for_truncated_outer_refit(self):
        # A tiny model keeps this contract test fast while exercising the
        # actual train_model loop, validation and schedule-horizon logic.
        tiny = neural.NativeTokenRegressor(None, torch.nn.Linear(4, 64))
        scan_id = "sub90-scan01"
        data = {
            "scan_ids": [scan_id],
            "scan_index": {scan_id: 0},
            "X": torch.randn(501, 4),
            "Y": torch.randn(501, 64),
            "waveform_input": False,
        }
        recipe = dict(d1_config.HEAD_RECIPES["HEAD-R2"])
        recipe["epochs"] = 4
        recipe["batch_size"] = 64
        recipe["warmup_epochs"] = 1
        with mock.patch.object(neural, "make_model", return_value=tiny):
            result = neural.train_model(
                "C1", data, [scan_id], [scan_id], recipe, "TEST",
                seed=12345, epochs=2,
            )
        steps_per_epoch = 8
        self.assertEqual(result["schedule_epochs"], 4)
        self.assertEqual(result["schedule_steps"], 4 * steps_per_epoch)
        self.assertEqual(result["optimizer_steps"], 2 * steps_per_epoch)
        self.assertEqual(result["steps_per_epoch"], steps_per_epoch)
        # Final epoch's LR must be the recipe-horizon schedule at the last
        # executed update, not a truncated two-epoch schedule.
        lr_expected = neural._set_step_lrs(
            result["optimizer"], [float(recipe["lr"])],
            step=2 * steps_per_epoch - 1,
            total_steps=4 * steps_per_epoch,
            warmup_steps=steps_per_epoch,
            eta_min=float(recipe["eta_min"]),
        )[0]
        self.assertAlmostEqual(
            result["curve"][-1]["lr_head"], lr_expected, places=12
        )


if __name__ == "__main__":
    unittest.main()
