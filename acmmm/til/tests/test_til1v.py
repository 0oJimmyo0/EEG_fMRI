"""TIL-1R Task A7 negative tests: verify independent replay fails closed on every corruption class."""

from __future__ import annotations

import copy
import json
import unittest

import numpy as np

from acmmm.til.verification.til1v_replay import HIST_DIR, TIL1V_DIR, _verify_donor_bijection, verify_and_replay


class TestTIL1VReplayFailClosed(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hist_res = json.loads((HIST_DIR / "til1d_results.json").read_text(encoding="utf-8"))
        cls.hist_npz = dict(np.load(HIST_DIR / "til1d_preds_private.npz", allow_pickle=False))
        cls.hist_rec = json.loads((HIST_DIR / "til1_replay_receipt.json").read_text(encoding="utf-8"))
        cls.v_res = json.loads((TIL1V_DIR / "til1v_results.json").read_text(encoding="utf-8"))
        cls.v_npz = dict(np.load(TIL1V_DIR / "til1v_private.npz", allow_pickle=False))

    def test_clean_replay_passes(self) -> None:
        receipt = verify_and_replay(self.hist_res, self.hist_npz, self.v_res, self.v_npz, hist_receipt=self.hist_rec)
        self.assertEqual(receipt["status"], "VERIFIED")
        self.assertLessEqual(receipt["max_abs_diff"], 1e-6)
        self.assertEqual(receipt["unique_dataset_families"], ["HUST", "MMSA"])

    def test_1_corrupted_new_gain_aggregate_fails_closed(self) -> None:
        bad_v = copy.deepcopy(self.v_res)
        bad_v["configs"]["HUST_LODO_10HZ"]["comparisons"]["add_selected_vs_int_erm__nll_unclipped_group_macro"]["g_source"]["mean"] += 0.05
        with self.assertRaisesRegex(ValueError, "Aggregate mean mismatch"):
            verify_and_replay(self.hist_res, self.hist_npz, bad_v, self.v_npz)

    def test_2_corrupted_historical_gate_decision_fails_closed(self) -> None:
        bad_rec = copy.deepcopy(self.hist_rec)
        bad_rec["gates"]["criterion_1_three_families"] = True
        with self.assertRaisesRegex(ValueError, "Historical criterion_1_three_families mismatch"):
            verify_and_replay(self.hist_res, self.hist_npz, self.v_res, self.v_npz, hist_receipt=bad_rec)

    def test_3_missing_or_duplicate_seed_fails_closed(self) -> None:
        bad_v = copy.deepcopy(self.v_res)
        bad_v["configs"]["HUST_LODO_10HZ"]["seed_runs"].pop()
        with self.assertRaisesRegex(ValueError, "Unexpected TIL-1-V seeds"):
            verify_and_replay(self.hist_res, self.hist_npz, bad_v, self.v_npz)

    def test_4_missing_config_fails_closed(self) -> None:
        bad_v = copy.deepcopy(self.v_res)
        del bad_v["configs"]["MMSA_MOSI_TO_SIMS"]
        with self.assertRaisesRegex(ValueError, "Unexpected TIL-1-V configs"):
            verify_and_replay(self.hist_res, self.hist_npz, bad_v, self.v_npz)

    def test_5_non_finite_logits_fails_closed(self) -> None:
        bad_npz = dict(self.hist_npz)
        arr = bad_npz["HUST_LODO_10HZ__s0__sa__int_erm"].copy()
        arr[0, 0] = np.nan
        bad_npz["HUST_LODO_10HZ__s0__sa__int_erm"] = arr
        with self.assertRaisesRegex(ValueError, "Non-finite logits"):
            verify_and_replay(self.hist_res, bad_npz, self.v_res, self.v_npz)

    def test_6_invalid_temperature_fails_closed(self) -> None:
        bad_v = copy.deepcopy(self.v_res)
        bad_v["configs"]["HUST_LODO_10HZ"]["seed_runs"][0]["temperatures"]["int_erm"] = -1.0
        with self.assertRaisesRegex(ValueError, "Non-positive temperature"):
            verify_and_replay(self.hist_res, self.hist_npz, bad_v, self.v_npz)

    def test_7_mismatched_sample_identity_or_label_fails_closed(self) -> None:
        bad_h_npz = dict(self.hist_npz)
        sids = bad_h_npz["HUST_LODO_10HZ__sa_sample_id"].copy()
        sids[1] = sids[0]
        bad_h_npz["HUST_LODO_10HZ__sa_sample_id"] = sids
        with self.assertRaisesRegex(ValueError, "Duplicate sample_id"):
            verify_and_replay(self.hist_res, bad_h_npz, self.v_res, self.v_npz)

    def test_8_invalid_donor_assignment_fails_closed(self) -> None:
        y = np.array([0, 0, 1, 1], dtype=np.int64)
        g = np.array(["g0", "g0", "g1", "g1"], dtype=str)
        with self.assertRaisesRegex(ValueError, "not a valid permutation"):
            _verify_donor_bijection(np.array([0, 0, 2, 3], dtype=np.int64), y, g)
        with self.assertRaisesRegex(ValueError, "violated target stratum"):
            _verify_donor_bijection(np.array([2, 1, 0, 3], dtype=np.int64), y, g)

    def test_9_incorrect_emap_subset_identity_fails_closed(self) -> None:
        bad_h_npz = dict(self.hist_npz)
        sub = bad_h_npz["HUST_LODO_10HZ__s0__src_sub_idx"].copy()
        sub[1] = sub[0]
        bad_h_npz["HUST_LODO_10HZ__s0__src_sub_idx"] = sub
        with self.assertRaisesRegex(ValueError, "Duplicate indices in EMAP subset"):
            verify_and_replay(self.hist_res, bad_h_npz, self.v_res, self.v_npz)


if __name__ == "__main__":
    unittest.main()
