"""Pre-score verification tests for MM-5D-P."""

from __future__ import annotations

import unittest

import numpy as np

from acmmm.qa.mm5d_manifest import build_qual_manifest_paths
from acmmm.qa.mm5d_prospective import check_mm5d_progression_gate, evaluate_prospective_predictor
from acmmm.qa.mm5dp_dev_eval import circular_shift_joint_by_run
from acmmm.qa.mm5d_runner import match_grad_imgrad_indices, run_prospective_evaluation
from acmmm.qa.run_mm5c_eval import ROLES


class TestMM5DP(unittest.TestCase):
    def test_joint_circular_shift_preserves_y_n1_pairing(self) -> None:
        rng = np.random.default_rng(7)
        y_map = {r: np.arange(18 * 3, dtype=np.float64).reshape(18, 3) + i * 100 for i, r in enumerate(ROLES)}
        n_map = {r: y_map[r].copy() for r in ROLES}
        run_map = {r: np.concatenate([np.zeros(9, dtype=np.int64), np.ones(9, dtype=np.int64)]) for r in ROLES}
        y_sh, n_sh = circular_shift_joint_by_run(y_map, n_map, run_map, rng)
        assert n_sh is not None
        for r in ROLES:
            np.testing.assert_allclose(y_sh[r], n_sh[r], atol=0.0)
            self.assertFalse(np.array_equal(y_sh[r][:9], y_map[r][:9]))

    def test_prospective_eval_dev_only_fit_and_zero_qual_influence(self) -> None:
        rng = np.random.default_rng(21)
        dev_r = ("d1", "d2", "d3", "d4")
        qual_r = ("q1", "q2", "q3", "q4")
        u_dev = {r: rng.normal(size=(16, 4)) for r in dev_r}
        w_x = rng.normal(size=(4, 20))
        w_y = rng.normal(size=(4, 20))
        x_dev = {r: u_dev[r] @ w_x + 0.2 * rng.normal(size=(16, 20)) for r in dev_r}
        y_dev = {r: u_dev[r] @ w_y + 0.2 * rng.normal(size=(16, 20)) for r in dev_r}
        n_dev = {r: rng.normal(size=(16, 5)) for r in dev_r}

        u_q = {r: rng.normal(size=(16, 4)) for r in qual_r}
        x_q = {r: u_q[r] @ w_x + 0.2 * rng.normal(size=(16, 20)) for r in qual_r}
        y_q = {r: u_q[r] @ w_y + 0.2 * rng.normal(size=(16, 20)) for r in qual_r}
        n_q = {r: rng.normal(size=(16, 5)) for r in qual_r}

        res1 = evaluate_prospective_predictor(x_dev, y_dev, n_dev, x_q, y_q, n_q, dev_roles=dev_r, qual_roles=qual_r)
        # Mutating q2..q4 cannot change chosen_alpha or q1's score
        y_q_mut = dict(y_q, q2=rng.normal(size=(16, 20)), q3=rng.normal(size=(16, 20)))
        res2 = evaluate_prospective_predictor(x_dev, y_dev, n_dev, x_q, y_q_mut, n_q, dev_roles=dev_r, qual_roles=qual_r)
        self.assertEqual(res1["chosen_alpha"], res2["chosen_alpha"])
        self.assertAlmostEqual(res1["per_subject"][0], res2["per_subject"][0], places=12)
        self.assertGreater(res1["mrr_mean"], 0.60)

    def test_progression_gate_logic(self) -> None:
        subs = 8
        pre = {"mrr_mean": 0.30, "chance_mrr": 0.20, "per_subject": [0.30] * subs}
        rands = [{"per_subject": [0.21] * subs} for _ in range(3)]
        eeg = {"per_subject": [0.25] * subs}
        tim = {"per_subject": [0.20] * subs}
        nuis = {"per_subject": [0.15] * subs}
        inter = {"mean": 0.05}
        g = check_mm5d_progression_gate(pre, rands, eeg, tim, nuis, inter)
        self.assertEqual(g["outcome"], "PROSPECTIVE_QUALIFIED")

    def test_manifest_352_objects_and_sealing(self) -> None:
        paths = build_qual_manifest_paths()
        self.assertEqual(len(paths), 352)
        for p in paths:
            for sealed in range(18, 30):
                self.assertNotIn(f"sub-{sealed:03d}", p)

    def test_match_grad_imgrad_by_run_mod2_and_start_idx(self) -> None:
        # GRAD: (0, 2), (1, 5); IMGRAD: (0, 1), (0, 2), (1, 5) -> matches (0, 2) and (1, 5)
        yt = np.array([0, 0, 1, 1, 1])
        rid = np.array([0, 1, 2, 2, 3])
        sidx = np.array([2, 5, 1, 2, 5])
        ig, ii = match_grad_imgrad_indices(yt, rid, sidx)
        np.testing.assert_array_equal(ig, [0, 1])
        np.testing.assert_array_equal(ii, [3, 4])

    def test_end_to_end_prospective_runner_and_blocked_guard(self) -> None:
        rng = np.random.default_rng(101)
        dev_r = tuple(f"d{i}" for i in range(8))
        qual_r = tuple(f"q{i}" for i in range(8))

        def _mk(roles):
            out = {}
            for r in roles:
                n = 16
                out[r] = {
                    "y_task": np.repeat([0, 1], 8),
                    "run_id": np.repeat([0, 1, 2, 3], 4),
                    "kept_start_idx": np.tile([0, 1, 2, 3], 4),
                    "roi_clean": rng.normal(size=(n, 15)),
                    "nuis": rng.normal(size=(n, 5)),
                    "N1_tech_25D": rng.normal(size=(n, 5)),
                    "Timing_2D": rng.normal(size=(n, 2)),
                    "EEG_bp_cov": rng.normal(size=(n, 12)),
                    "CB_pre_enc": rng.normal(size=(n, 12)),
                    "CB_pre_proj": rng.normal(size=(n, 12)),
                    "CB_rand_seed20261215": rng.normal(size=(n, 12)),
                    "CB_rand_seed20261216": rng.normal(size=(n, 12)),
                    "CB_rand_seed20261217": rng.normal(size=(n, 12)),
                }
            return out

        res = run_prospective_evaluation(_mk(dev_r), _mk(qual_r), dev_roles=dev_r, qual_roles=qual_r)
        self.assertIn(res["gate"]["outcome"], ("PROSPECTIVE_QUALIFIED", "NEGATIVE"))
        blk = run_prospective_evaluation(_mk(dev_r), _mk(qual_r[:7]), dev_roles=dev_r, qual_roles=qual_r[:7])
        self.assertEqual(blk["gate"]["outcome"], "BLOCKED/INCONCLUSIVE")


if __name__ == "__main__":
    unittest.main()
