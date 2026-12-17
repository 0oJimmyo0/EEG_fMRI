"""Task D independent verification tests for GT-0 synthetic benchmark & transfer."""

from __future__ import annotations

import unittest

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

from acmmm.qa.gt0_benchmark import (
    CORRUPTION_RATES,
    DEFAULT_MST_DISTILL_PATH,
    corrupt_instance_pairing,
    generate_gt0_dataset,
    load_mst_distillation_loss,
    mst_kd_loss,
)
from acmmm.qa.gt0_runner import MLPNet, run_single_cell, train_mlp_distilled, train_mlp_supervised


class TestGT0Verification(unittest.TestCase):
    def test_ground_truth_recovery_and_snr_asymmetry(self) -> None:
        ds = generate_gt0_dataset(0)
        clf_z = LogisticRegression(max_iter=500).fit(ds.student_train.z_shared, ds.student_train.y)
        acc_z = clf_z.score(ds.student_test.z_shared, ds.student_test.y)
        self.assertGreater(acc_z, 0.90)

        clf_t = LogisticRegression(max_iter=500).fit(ds.teacher_train.x_t, ds.teacher_train.y)
        acc_t = clf_t.score(ds.student_test.x_t, ds.student_test.y)
        clf_s = LogisticRegression(max_iter=500).fit(ds.student_train.x_s, ds.student_train.y)
        acc_s = clf_s.score(ds.student_test.x_s, ds.student_test.y)
        self.assertGreater(acc_t, acc_s + 0.15)

        # Nuisance must be uninformative of task class
        clf_n = LogisticRegression(max_iter=500).fit(ds.teacher_train.nuisance, ds.teacher_train.y)
        acc_n = clf_n.score(ds.student_test.nuisance, ds.student_test.y)
        self.assertLess(acc_n, 0.35)

    def test_partition_disjointness_and_exact_corruption_rates(self) -> None:
        ds = generate_gt0_dataset(1)
        splits = [ds.teacher_train, ds.teacher_val, ds.student_train, ds.student_val, ds.student_test]
        ev_sets = [set(s.event_id.tolist()) for s in splits]
        inst_sets = [set(s.instance_id.tolist()) for s in splits]
        for i in range(len(splits)):
            for j in range(i + 1, len(splits)):
                self.assertEqual(len(ev_sets[i] & ev_sets[j]), 0)
                self.assertEqual(len(inst_sets[i] & inst_sets[j]), 0)

        for rate in CORRUPTION_RATES:
            x_obs, mask = corrupt_instance_pairing(
                ds.student_train.x_t, ds.student_train.event_id, ds.student_train.y, rate, seed=42
            )
            self.assertAlmostEqual(float(mask.mean()), rate, places=6)
            if rate == 0.0:
                self.assertTrue(np.array_equal(x_obs, ds.student_train.x_t))
            if rate == 1.0:
                self.assertTrue(np.all(mask))

    def test_official_mst_distill_kd_parity(self) -> None:
        if not DEFAULT_MST_DISTILL_PATH.exists():
            self.skipTest("MST-Distill reference repo not present")
        official_fn = load_mst_distillation_loss(DEFAULT_MST_DISTILL_PATH)
        rng = torch.Generator().manual_seed(7)
        s_log = torch.randn(32, 4, generator=rng)
        t_log = torch.randn(32, 4, generator=rng)
        kd_off = mst_kd_loss(s_log, t_log, temperature=4.0, official_fn=official_fn)
        kd_ref = F.kl_div(
            F.log_softmax(s_log / 4.0, dim=1),
            F.softmax(t_log.detach() / 4.0, dim=1),
            reduction="batchmean",
        ) * 16.0
        self.assertAlmostEqual(float(torch.abs(kd_off - kd_ref).item()), 0.0, places=7)

    def test_gradients_updates_capacity_and_teacher_conditions(self) -> None:
        ds = generate_gt0_dataset(2)
        m1 = MLPNet(24, 64, 4)
        m2 = MLPNet(24, 64, 4)
        self.assertEqual(sum(p.numel() for p in m1.parameters()), 1860)
        self.assertEqual(sum(p.numel() for p in m1.parameters()), sum(p.numel() for p in m2.parameters()))

        init_w = m1.fc1.weight.detach().clone()
        x = torch.from_numpy(ds.student_train.x_s)
        y = torch.from_numpy(ds.student_train.y)
        t_log = torch.randn(len(y), 4)
        loss = 0.5 * F.cross_entropy(m1(x), y) + 0.5 * mst_kd_loss(m1(x), t_log)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(m1.fc1.weight.grad)
        self.assertGreater(float(m1.fc1.weight.grad.abs().sum().item()), 0.0)
        opt = torch.optim.Adam(m1.parameters(), lr=3e-3)
        opt.step()
        self.assertGreater(float((m1.fc1.weight - init_w).abs().max().item()), 0.0)

        # Informative vs uninformative teacher check
        official_fn = load_mst_distillation_loss(DEFAULT_MST_DISTILL_PATH) if DEFAULT_MST_DISTILL_PATH.exists() else None
        cell_inf = run_single_cell(ds, corruption=0.0, informative_teacher=True, official_kd_fn=official_fn)
        cell_uninf = run_single_cell(ds, corruption=0.0, informative_teacher=False, official_kd_fn=official_fn)
        self.assertGreater(cell_inf["teacher_val_acc"], 0.85)
        self.assertLess(cell_uninf["teacher_val_acc"], 0.35)


if __name__ == "__main__":
    unittest.main()
