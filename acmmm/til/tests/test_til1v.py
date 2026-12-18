"""TIL-1-V Task E negative tests: verify independent replay fails closed on corruptions."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

import numpy as np

from acmmm.til.verification.til1v_replay import HIST_DIR, TIL1V_DIR, _verify_donor_bijection, verify_and_replay


class TestTIL1VReplayFailClosed(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hist_res = json.loads((HIST_DIR / "til1d_results.json").read_text(encoding="utf-8"))
        cls.hist_npz = dict(np.load(HIST_DIR / "til1d_preds_private.npz", allow_pickle=False))
        cls.v_res = json.loads((TIL1V_DIR / "til1v_results.json").read_text(encoding="utf-8"))
        cls.v_npz = dict(np.load(TIL1V_DIR / "til1v_private.npz", allow_pickle=False))

    def test_clean_replay_passes(self) -> None:
        receipt = verify_and_replay(self.hist_res, self.hist_npz, self.v_res, self.v_npz)
        self.assertEqual(receipt["status"], "VERIFIED")
        self.assertLessEqual(receipt["max_abs_diff"], 1e-6)
        self.assertEqual(receipt["unique_dataset_families"], ["HUST", "MMSA"])

    def test_corrupted_gain_fails_closed(self) -> None:
        bad_hist = copy.deepcopy(self.hist_res)
        bad_hist["configs"]["HUST_LODO_10HZ"]["seed_runs"][0]["gains"]["g_source_assess"] += 0.05
        with self.assertRaises(ValueError):
            verify_and_replay(bad_hist, self.hist_npz, self.v_res, self.v_npz)

    def test_corrupted_comparator_selection_fails_closed(self) -> None:
        bad_v = copy.deepcopy(self.v_res)
        sr = bad_v["configs"]["HUST_LODO_10HZ"]["seed_runs"][0]
        sr["selected_add"] = "add_cap" if sr["selected_add"] != "add_cap" else "add_indep"
        with self.assertRaises(ValueError):
            verify_and_replay(self.hist_res, self.hist_npz, bad_v, self.v_npz)

    def test_corrupted_split_disjointness_fails_closed(self) -> None:
        bad_npz = dict(self.v_npz)
        bad_g = bad_npz["HUST_LODO_10HZ__sel_group_id"].copy()
        bad_g[0] = bad_npz["HUST_LODO_10HZ__sa_group_id"][0]
        bad_npz["HUST_LODO_10HZ__sel_group_id"] = bad_g
        with self.assertRaises(ValueError):
            verify_and_replay(self.hist_res, self.hist_npz, self.v_res, bad_npz)

    def test_corrupted_donor_permutation_fails_closed(self) -> None:
        y = np.array([0, 0, 1, 1], dtype=np.int64)
        g = np.array(["g0", "g0", "g1", "g1"], dtype=str)
        # Duplicate donor index -> not a permutation
        with self.assertRaises(ValueError):
            _verify_donor_bijection(np.array([0, 0, 2, 3], dtype=np.int64), y, g)
        # Cross-class swap -> violates target invariance
        with self.assertRaises(ValueError):
            _verify_donor_bijection(np.array([2, 1, 0, 3], dtype=np.int64), y, g)


if __name__ == "__main__":
    unittest.main()
