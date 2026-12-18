"""TIL-1H H0.1 fail-closed tests for corrected synthetic independent replay."""

from __future__ import annotations

import copy
import json
import unittest

import numpy as np

from acmmm.til.verification.til1h_synthetic_replay import (
    HIST_JSON,
    OUT_DIR,
    _npz_manifest_sha256,
    verify_and_replay,
)


class TestTIL1HSyntheticReplayFailClosed(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.res = json.loads((OUT_DIR / "til1h_synthetic_results_v1.json").read_text(encoding="utf-8"))
        with np.load(OUT_DIR / "til1h_synthetic_private_v1.npz", allow_pickle=False) as z:
            cls.npz = {k: z[k] for k in z.files}
        cls.historical = json.loads(HIST_JSON.read_text(encoding="utf-8"))

    def _verify(self, res, npz):
        return verify_and_replay(res, npz, self.historical)

    def test_clean_replay_passes(self) -> None:
        receipt = self._verify(self.res, self.npz)
        self.assertEqual(receipt["status"], "VERIFIED")
        self.assertTrue(receipt["all_gates_passed"])
        self.assertLessEqual(receipt["max_abs_diff"], 1e-6)
        self.assertGreater(receipt["n_metric_value_checks"], 10000)
        self.assertGreater(receipt["n_gate_checks"], 200)
        self.assertTrue(receipt["quadrature_validation_replay"]["all_passed"])
        self.assertTrue(receipt["pure_label_shift_replay"]["all_passed"])
        self.assertEqual(receipt["historical_preservation_replay"]["max_abs_diff"], 0.0)
        self.assertTrue(receipt["npz_manifest_sha256"] == self.res["npz_manifest_sha256"])

    def test_1_corrupted_prediction_fails_closed(self) -> None:
        bad_npz = dict(self.npz)
        key = "2_additive__s0__pred__source_assess__int_erm"
        arr = bad_npz[key].copy()
        arr[0, 1] += np.float32(0.5)
        bad_npz[key] = arr
        bad_res = copy.deepcopy(self.res)
        bad_res["npz_manifest_sha256"] = _npz_manifest_sha256(bad_npz)
        with self.assertRaisesRegex(ValueError, "Metric mismatch"):
            self._verify(bad_res, bad_npz)

    def test_2_missing_seed_fails_closed(self) -> None:
        bad_res = copy.deepcopy(self.res)
        bad_res["regimes"]["2_additive"]["learned_per_seed"].pop()
        with self.assertRaisesRegex(ValueError, "Unexpected seed coverage"):
            self._verify(bad_res, self.npz)

    def test_3_incorrect_comparator_selection_fails_closed(self) -> None:
        bad_res = copy.deepcopy(self.res)
        rec = bad_res["regimes"]["2_additive"]["learned_per_seed"][0]
        actual = rec["selected_add"]
        rec["selected_add"] = "add_joint" if actual != "add_joint" else "add_cap"
        with self.assertRaisesRegex(ValueError, "Comparator selection mismatch"):
            self._verify(bad_res, self.npz)

    def test_4_invalid_temperature_fails_closed(self) -> None:
        bad_res = copy.deepcopy(self.res)
        preds = bad_res["calibration_intervention"]["2_additive"]["per_seed"][0]["predictors"]
        first_key = sorted(preds.keys())[0]
        preds[first_key]["source_only_temperature"]["temperature"] = float(np.exp(3.1))
        with self.assertRaisesRegex(ValueError, "Temperature outside frozen bounds"):
            self._verify(bad_res, self.npz)

    def test_5_corrupted_emap_subset_fails_closed(self) -> None:
        bad_res = copy.deepcopy(self.res)
        rec = bad_res["regimes"]["2_additive"]["learned_per_seed"][0]
        rec["emap_source_sub_idx"][0] = 1
        with self.assertRaisesRegex(ValueError, "EMAP subset identity mismatch"):
            self._verify(bad_res, self.npz)

    def test_6_non_finite_prediction_fails_closed(self) -> None:
        bad_npz = dict(self.npz)
        key = "3_stable_xor__s0__pred__target_assess__int_erm"
        arr = bad_npz[key].copy()
        arr[0, 0] = np.nan
        bad_npz[key] = arr
        bad_res = copy.deepcopy(self.res)
        bad_res["npz_manifest_sha256"] = _npz_manifest_sha256(bad_npz)
        with self.assertRaisesRegex(ValueError, "Non-finite prediction logits"):
            self._verify(bad_res, bad_npz)

    def test_7_altered_gate_decision_fails_closed(self) -> None:
        bad_res = copy.deepcopy(self.res)
        bad_res["regimes"]["3_stable_xor"]["learned_gates"]["I_src_ge_0.20"] = False
        with self.assertRaisesRegex(ValueError, "Gate decision mismatch"):
            self._verify(bad_res, self.npz)

    def test_8_corrupted_oracle_logits_fails_closed(self) -> None:
        bad_npz = dict(self.npz)
        key = "3_stable_xor__s0__oracle__transported_int__sa"
        arr = bad_npz[key].copy()
        arr[0, 1] += 0.1
        bad_npz[key] = arr
        bad_res = copy.deepcopy(self.res)
        bad_res["npz_manifest_sha256"] = _npz_manifest_sha256(bad_npz)
        with self.assertRaisesRegex(ValueError, "Oracle formula mismatch"):
            self._verify(bad_res, bad_npz)

    def test_9_corrupted_calibration_gate_fails_closed(self) -> None:
        bad_res = copy.deepcopy(self.res)
        gate_key = sorted(bad_res["calibration_intervention"]["2_additive"]["gates"].keys())[0]
        bad_res["calibration_intervention"]["2_additive"]["gates"][gate_key] = not bool(
            bad_res["calibration_intervention"]["2_additive"]["gates"][gate_key]
        )
        with self.assertRaisesRegex(ValueError, "Gate decision mismatch"):
            self._verify(bad_res, self.npz)

    def test_10_duplicate_sample_identity_fails_closed(self) -> None:
        bad_npz = dict(self.npz)
        key = "1_unimodal_only__s0__sa_sample_id"
        arr = bad_npz[key].copy()
        arr[1] = arr[0]
        bad_npz[key] = arr
        bad_res = copy.deepcopy(self.res)
        bad_res["npz_manifest_sha256"] = _npz_manifest_sha256(bad_npz)
        with self.assertRaisesRegex(ValueError, "Duplicate sample_id"):
            self._verify(bad_res, bad_npz)

    def test_11_artifact_manifest_checksum_fails_closed(self) -> None:
        bad_npz = dict(self.npz)
        key = "1_unimodal_only__s0__pred__source_assess__int_erm"
        arr = bad_npz[key].copy()
        arr[0, 0] += np.float32(0.25)
        bad_npz[key] = arr
        with self.assertRaisesRegex(ValueError, "NPZ artifact manifest checksum mismatch"):
            self._verify(self.res, bad_npz)


if __name__ == "__main__":
    unittest.main()
