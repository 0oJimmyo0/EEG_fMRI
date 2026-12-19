"""TIL-1P P1 fail-closed negative tests for independent synthetic replay."""

from __future__ import annotations

import ast
import copy
import json
import unittest
from pathlib import Path

import numpy as np

from acmmm.til.verification.til1p_synthetic_replay import (
    APPROVED_MODELS,
    PRIVATE_JSON,
    PRIVATE_NPZ,
    REGIMES,
    SEEDS,
    _npz_manifest_sha256,
    _sha256_file,
    verify_and_replay,
)
from acmmm.til.verification.til1p_synthetic_replay import FREEZE_PATH


class TestTIL1PSyntheticReplayFailClosed(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.res = json.loads(PRIVATE_JSON.read_text(encoding="utf-8"))
        with np.load(PRIVATE_NPZ, allow_pickle=False) as z:
            cls.npz = {k: z[k] for k in z.files}
        cls.freeze_sha = _sha256_file(FREEZE_PATH)

    def _verify(self, res, npz):
        return verify_and_replay(res, npz, freeze_sha_expected=self.freeze_sha)

    def _npz_mut(self, npz, key, transform):
        bad = copy.deepcopy(npz)
        arr = bad[key].copy()
        arr = transform(arr)
        bad[key] = arr
        return bad

    @staticmethod
    def _add_at(index, delta):
        def _fn(arr):
            arr = arr.copy()
            arr[index] += delta
            return arr
        return _fn

    @staticmethod
    def _set_at(index, value):
        def _fn(arr):
            arr = arr.copy()
            arr[index] = value
            return arr
        return _fn

    def _fixed(self, res, npz):
        res2 = copy.deepcopy(res)
        res2["npz_manifest_sha256"] = _npz_manifest_sha256(npz)
        return res2

    def test_clean_replay_passes(self) -> None:
        out = self._verify(self.res, self.npz)
        self.assertEqual(out["status"], "VERIFIED")
        self.assertEqual(out["all_gates_passed"], True)
        self.assertLessEqual(out["max_abs_diff"], out["tolerance"])
        self.assertGreater(out["n_value_checks"], 0)
        self.assertEqual(set(out["gates"].keys()), {
            "G1_structural_finite_integrity",
            "G2_additive_only_negative_control",
            "G3_preserve_equiv_full",
            "G4_unimodal_sufficient_interaction_destroying_compression",
            "G5_matched_dimensionality_random_compression",
            "G6_temporal_averaging_removes_interaction",
            "G7_stable_interaction_positive_control",
            "G8_unimodal_information_loss_control",
            "G9_readout_underfit_control",
            "G10_general_learned_oracle_agreement",
        })

    def test_1_feature_identity_mismatch_fails_closed(self) -> None:
        bad_npz = self._npz_mut(self.npz, "full_information__s0__sa__modality_a", self._add_at((0, 0), 1.0))
        bad_res = self._fixed(self.res, bad_npz)
        with self.assertRaisesRegex(ValueError, "Feature/label identity mismatch"):
            self._verify(bad_res, bad_npz)

    def test_2_missing_regime_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        del bad["regimes_results"]["full_information"]
        with self.assertRaisesRegex(ValueError, "Unexpected or missing regimes"):
            self._verify(bad, self.npz)

    def test_3_missing_seed_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        bad["regimes_results"]["full_information"]["per_seed"].pop()
        with self.assertRaisesRegex(ValueError, "Unexpected or missing seeds"):
            self._verify(bad, self.npz)

    def test_4_duplicate_seed_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        bad["regimes_results"]["full_information"]["per_seed"][1]["seed"] = 0
        with self.assertRaisesRegex(ValueError, "Unexpected or missing seeds"):
            self._verify(bad, self.npz)

    def test_5_wrong_comparator_selection_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        rec = bad["regimes_results"]["full_information"]["per_seed"][0]
        actual = rec["selected_add"]
        rec["selected_add"] = "add_joint" if actual != "add_joint" else "add_cap"
        with self.assertRaisesRegex(ValueError, "Comparator selection mismatch"):
            self._verify(bad, self.npz)

    def test_6_nonfinite_logits_fails_closed(self) -> None:
        key = "full_information__s0__pred__source_assess__int_erm"
        bad_npz = self._npz_mut(self.npz, key, self._set_at((0, 0), np.nan))
        bad_res = self._fixed(self.res, bad_npz)
        with self.assertRaisesRegex(ValueError, "Non-finite learned logits"):
            self._verify(bad_res, bad_npz)

    def test_7_nonfinite_stored_metric_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        bad["regimes_results"]["full_information"]["per_seed"][0]["metrics"]["learned"]["source_assess"]["int_erm"]["nll_unclipped_group_macro"] = float("nan")
        with self.assertRaisesRegex(ValueError, "Non-finite stored value"):
            self._verify(bad, self.npz)

    def test_8_oracle_logits_mismatch_fails_closed(self) -> None:
        key = "full_information__s0__oracle__oracle_int__source_assess"
        bad_npz = self._npz_mut(self.npz, key, lambda a: a + np.asarray([0.0, 0.25], dtype=float))
        bad_res = self._fixed(self.res, bad_npz)
        with self.assertRaisesRegex(ValueError, "Oracle logits mismatch"):
            self._verify(bad_res, bad_npz)

    def test_9_temporal_averaging_invalid_feature_fails_closed(self) -> None:
        key = "temporal_averaging_removes_interaction__s0__sa__modality_a"
        bad_npz = self._npz_mut(self.npz, key, self._add_at((0, 1), 1.0))
        bad_res = self._fixed(self.res, bad_npz)
        with self.assertRaisesRegex(ValueError, "Feature/label identity mismatch"):
            self._verify(bad_res, bad_npz)

    def test_10_group_identity_leakage_fails_closed(self) -> None:
        bad_npz = copy.deepcopy(self.npz)
        other = bad_npz["full_information__s0__ta__group_id"][0]
        arr = bad_npz["full_information__s0__sa__group_id"].copy()
        arr[0] = other
        bad_npz["full_information__s0__sa__group_id"] = arr
        bad_res = self._fixed(self.res, bad_npz)
        with self.assertRaisesRegex(ValueError, "Role identity mismatch"):
            self._verify(bad_res, bad_npz)

    def test_11_missing_prediction_key_fails_closed(self) -> None:
        bad_npz = copy.deepcopy(self.npz)
        del bad_npz["full_information__s0__pred__source_assess__int_erm"]
        bad_res = self._fixed(self.res, bad_npz)
        with self.assertRaisesRegex(ValueError, "Missing required NPZ keys"):
            self._verify(bad_res, bad_npz)

    def test_12_corrupted_artifact_manifest_hash_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        bad["npz_manifest_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "NPZ artifact manifest checksum mismatch"):
            self._verify(bad, self.npz)

    def test_13_corrupted_freeze_hash_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        bad["freeze_document_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "Freeze document SHA mismatch"):
            self._verify(bad, self.npz)

    def test_14_out_of_bound_label_fails_closed(self) -> None:
        key = "full_information__s0__sa__target"
        bad_npz = self._npz_mut(self.npz, key, self._set_at(0, 99))
        bad_res = self._fixed(self.res, bad_npz)
        with self.assertRaisesRegex(ValueError, "Feature/label identity mismatch"):
            self._verify(bad_res, bad_npz)

    def test_15_gate_decision_alteration_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        bad["gates"]["G2_additive_only_negative_control"] = not bool(bad["gates"]["G2_additive_only_negative_control"])
        with self.assertRaisesRegex(ValueError, "Gate decision mismatch"):
            self._verify(bad, self.npz)

    def test_16_no_production_imports_in_replay(self) -> None:
        src = (Path(__file__).resolve().parents[1] / "verification/til1p_synthetic_replay.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden = ("acmmm", "models_v3p", "til1p_synthetic_qual", "metrics")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        self.assertNotIn(bad, alias.name)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for bad in forbidden:
                    self.assertNotIn(bad, mod)


if __name__ == "__main__":
    unittest.main()
