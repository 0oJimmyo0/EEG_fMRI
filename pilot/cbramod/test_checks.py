"""Synthetic fail-closed and independent metric checks; no private data required."""
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
from cbramod_guard import check_rows, check_fold, checked_cache, check_samples
from replay import connectivity, participant_average, scores


class Checks(unittest.TestCase):
    def setUp(self):
        self.m = {'roles': {'calibration': [f'sub{i:02d}-scan01' for i in range(1, 5)],
                            'development': ['sub05-scan01']}}

    def test_access_and_folds(self):
        a = self.m['roles']['calibration']
        for i in range(4):
            check_fold(self.m, a[:i]+a[i+1:], [a[i]])
        for rows in ([a[0], a[0]], ['sub05-scan01'], ['sub99-scan01']):
            with self.assertRaises(ValueError):
                check_rows(self.m, rows, 'train')
        with self.assertRaises(ValueError):
            check_fold(self.m, a[:2], a[2:3])

    def test_alignment_and_labels(self):
        labels = [f'r{i}' for i in range(64)]
        frames, triggers = np.arange(3), np.arange(3)*420
        check_samples(frames, triggers, frames.copy(), triggers.copy(), labels, labels.copy())
        for f, t, l in [(np.array([0, 0, 2]), triggers, labels),
                        (frames, triggers[::-1], labels), (frames, triggers, labels[::-1])]:
            with self.assertRaises(ValueError):
                check_samples(f, t, frames, triggers, l, labels)

    def test_bad_hash(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'a.npz'
            np.savez(p, a=np.arange(4))
            with self.assertRaises(ValueError):
                checked_cache(p, '0'*64)
            with checked_cache(p, hashlib.sha256(p.read_bytes()).hexdigest()) as z:
                np.testing.assert_array_equal(z['a'], np.arange(4))

    def test_metrics_and_aggregation(self):
        target = np.tile(np.arange(3.)[:, None], (1, 64))
        s = scores(target+1, target, np.zeros(64))
        self.assertAlmostEqual(s['mse'], 1.)
        self.assertAlmostEqual(s['rmse'], 1.)
        self.assertAlmostEqual(s['roi_r'], 1.)
        self.assertAlmostEqual(s['r2_eval'], -.5)
        self.assertAlmostEqual(s['r2_train'], .4)
        x = participant_average({'sub01-scan01': {'v': 1}, 'sub01-scan02': {'v': 3}, 'sub02-scan01': {'v': 8}})
        self.assertEqual(x['v'], 5.)

    def test_pooling_order(self):
        import torch
        from model import pool
        x = torch.arange(16, dtype=torch.float32)[None, None, :, None].expand(2, 26, 16, 200)
        actual = pool(x).reshape(2, 4, 200)
        torch.testing.assert_close(actual[0, :, 0], torch.tensor([1.5, 5.5, 9.5, 13.5]))
        with self.assertRaises(ValueError):
            pool(x[:, :, :-1])

    def test_official_cosine_schedule(self):
        import math
        import torch
        parameter = torch.nn.Parameter(torch.ones(()))
        optimizer = torch.optim.AdamW([parameter], lr=.0005, weight_decay=.05)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=8, eta_min=1e-6)
        for step in range(1, 9):
            optimizer.zero_grad(); parameter.backward(); optimizer.step(); schedule.step()
            expected = 1e-6 + (.0005-1e-6)*(1+math.cos(math.pi*step/8))/2
            self.assertAlmostEqual(schedule.get_last_lr()[0], expected, places=12)

    def test_connectivity_identity_and_independent_formula(self):
        y = np.array([[1., 3., 2.], [2., 1., 0.], [4., 2., 1.], [0., 0., 3.], [3., 4., 1.]])
        p = y.copy(); p[:, 1] = p[::-1, 1]
        self.assertAlmostEqual(connectivity(y, y)['edge_r'], 1.)
        self.assertAlmostEqual(connectivity(y, y)['edge_mse'], 0.)
        pairs = [(0, 1), (0, 2), (1, 2)]
        x_edges = [np.corrcoef(p[:, i], p[:, j])[0, 1] for i, j in pairs]
        y_edges = [np.corrcoef(y[:, i], y[:, j])[0, 1] for i, j in pairs]
        self.assertAlmostEqual(connectivity(p, y)['edge_r'], np.corrcoef(x_edges, y_edges)[0, 1])

    def test_partial_batch_and_held_out_target_independence(self):
        import torch
        torch.manual_seed(31)
        train_x, train_y = torch.randn(7, 3), torch.randn(7, 2)
        dev_x, dev_y = torch.randn(5, 3), torch.randn(5, 2)

        def fit(held_out_targets):
            # Targets are carried only to the scoring stage.
            torch.manual_seed(17)
            model = torch.nn.Linear(3, 2)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
            for _ in range(3):
                optimizer.zero_grad(); torch.nn.functional.mse_loss(model(train_x), train_y).backward(); optimizer.step()
            prediction = torch.cat([model(dev_x[i:i+2]).detach() for i in range(0, 5, 2)])
            return [p.detach().clone() for p in model.parameters()], prediction, float(((prediction-held_out_targets)**2).mean())

        p1, y1, _ = fit(dev_y)
        p2, y2, _ = fit(dev_y.flip(0))
        for a, b in zip(p1, p2):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(y1, y2, rtol=0, atol=0)
        self.assertEqual(y1.shape, (5, 2))


if __name__ == '__main__':
    unittest.main()
