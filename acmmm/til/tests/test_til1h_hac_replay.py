"""TIL-1H H5.4 fail-closed negative tests for independent HAC interaction/transport replay."""

from __future__ import annotations

import copy
import unittest
from pathlib import Path

import numpy as np

from acmmm.til.verification.til1h_hac_replay import (
    CONFIG_IDS,
    SEEDS,
    load_replay_context,
    verify_and_replay,
)


class TestTIL1HHACReplayFailClosed(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ctx = load_replay_context()
        cls.res = cls.ctx["results"]
        cls.npz = cls.ctx["npz"]
        cls.cid = CONFIG_IDS[0]

    def _verify(self, res, npz):
        return verify_and_replay(res, npz, self.ctx, verify_provenance=False)

    def test_clean_replay_passes(self) -> None:
        out = self._verify(self.res, self.npz)
        self.assertEqual(out["status"], "VERIFIED")
        self.assertLessEqual(out["max_abs_diff"], 1e-6)
        self.assertEqual(set(out["config_gate_summary"].keys()), set(CONFIG_IDS))
        for cid, g in out["config_gate_summary"].items():
            self.assertEqual(g["gate_4_status"], "UNRESOLVED_PHYSICAL_GROUP_INDEPENDENCE")
            self.assertFalse(g["qualified"])
            self.assertEqual(g["gate_1"], True)

    def test_1_corrupted_prediction_fails_closed(self) -> None:
        bad = dict(self.npz)
        key = f"{self.cid}__s0__source_assess__int_erm"
        arr = bad[key].copy()
        arr[0, :] = 0.0
        arr[0, 1] = np.float32(10.0)
        bad[key] = arr
        with self.assertRaisesRegex(ValueError, "Metric mismatch"):
            self._verify(self.res, bad)

    def test_2_missing_configuration_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        del bad["configs"][self.cid]
        with self.assertRaisesRegex(ValueError, "Unexpected or missing configurations"):
            self._verify(bad, self.npz)

    def test_3_missing_seed_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        bad["configs"][self.cid]["seed_records"].pop()
        with self.assertRaisesRegex(ValueError, "Unexpected or missing seeds"):
            self._verify(bad, self.npz)

    def test_4_duplicate_seed_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        bad["configs"][self.cid]["seed_records"][1]["seed"] = 0
        with self.assertRaisesRegex(ValueError, "Unexpected or missing seeds"):
            self._verify(bad, self.npz)

    def test_5_incorrect_comparator_selection_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        rec = bad["configs"][self.cid]["seed_records"][0]
        actual = rec["selected_add"]
        rec["selected_add"] = "add_joint" if actual != "add_joint" else "add_cap"
        with self.assertRaisesRegex(ValueError, "Comparator selection mismatch"):
            self._verify(bad, self.npz)

    def test_6_non_finite_logits_fails_closed(self) -> None:
        bad = dict(self.npz)
        key = f"{self.cid}__s0__target_assess__int_erm"
        arr = bad[key].copy()
        arr[0, 0] = np.nan
        bad[key] = arr
        with self.assertRaisesRegex(ValueError, "Non-finite prediction logits"):
            self._verify(self.res, bad)

    def test_7_non_finite_metrics_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        bad["configs"][self.cid]["seed_records"][0]["role_metrics"]["source_assess"]["int_erm"]["nll_unclipped_group_macro"] = float("nan")
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            self._verify(bad, self.npz)

    def test_8_invalid_temperature_nonpositive_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        bad["configs"][self.cid]["seed_records"][0]["temperatures"]["int_erm"]["temperature"] = -1.0
        with self.assertRaisesRegex(ValueError, "Non-positive stored temperature"):
            self._verify(bad, self.npz)

    def test_9_temperature_outside_frozen_bounds_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        bad["configs"][self.cid]["seed_records"][0]["temperatures"]["int_erm"]["temperature"] = float(np.exp(3.1))
        with self.assertRaisesRegex(ValueError, "Temperature outside frozen bounds"):
            self._verify(bad, self.npz)

    def test_10_incorrect_group_identity_fails_closed(self) -> None:
        bad = dict(self.npz)
        key = f"{self.cid}__meta__source_assess__group_id"
        arr = bad[key].copy()
        arr[0] = "WRONG_GROUP"
        bad[key] = arr
        with self.assertRaisesRegex(ValueError, "Incorrect group identity metadata mismatch"):
            self._verify(self.res, bad)

    def test_11_feature_to_label_mismatch_fails_closed(self) -> None:
        bad = dict(self.npz)
        key = f"{self.cid}__meta__target_assess__target"
        arr = bad[key].copy()
        arr[0] = (int(arr[0]) + 1) % 7
        bad[key] = arr
        with self.assertRaisesRegex(ValueError, "Feature-to-label identity mismatch"):
            self._verify(self.res, bad)

    def test_12_incorrect_emap_subset_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        rec = bad["configs"][self.cid]["seed_records"][0]
        ids = rec["emap"]["source_assess"]["subset_indices"]
        ids[0] = ids[1] if len(ids) > 1 else 0
        with self.assertRaisesRegex(ValueError, "EMAP JSON subset mismatch"):
            self._verify(bad, self.npz)

    def test_13_invalid_donor_assignment_fails_closed(self) -> None:
        bad = dict(self.npz)
        key = f"{self.cid}__s0__source_assess_cc_donor"
        arr = bad[key].copy()
        arr[0] = arr[1]
        bad[key] = arr
        with self.assertRaisesRegex(ValueError, "Invalid donor assignment not a permutation"):
            self._verify(self.res, bad)

    def test_14_corrupted_paired_aggregate_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        bad["configs"][self.cid]["group_level_paired_diffs"]["add_selected_vs_int_erm"]["source_assess"]["group_level_descriptive"]["mean"] += 0.1
        with self.assertRaisesRegex(ValueError, "Value mismatch"):
            self._verify(bad, self.npz)

    def test_15_altered_progression_decision_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        bad["configs"][self.cid]["H3_gate_status"]["gate_2_mean_source_I_src_ge_0.02"]["passed"] = True ^ bool(
            bad["configs"][self.cid]["H3_gate_status"]["gate_2_mean_source_I_src_ge_0.02"]["passed"]
        )
        with self.assertRaisesRegex(ValueError, "Gate decision mismatch"):
            self._verify(bad, self.npz)

    def test_16_incorrect_dataset_family_count_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        bad["dataset_family_count"] = 3
        with self.assertRaisesRegex(ValueError, "Incorrect dataset-family count"):
            self._verify(bad, self.npz)

    def test_17_predictions_artifact_sha_mismatch_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        bad["predictions_npz_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Predictions NPZ artifact SHA mismatch"):
            self._verify(bad, self.npz)

    def test_18_out_of_bound_target_label_fails_closed(self) -> None:
        bad = dict(self.npz)
        key = f"{self.cid}__meta__target_assess__target"
        arr = bad[key].copy()
        arr[0] = 99
        bad[key] = arr
        with self.assertRaisesRegex(ValueError, "Feature-to-label identity mismatch"):
            self._verify(self.res, bad)

    def test_19_missing_prediction_key_fails_closed(self) -> None:
        bad = dict(self.npz)
        del bad[f"{self.cid}__s0__source_assess__int_erm"]
        with self.assertRaisesRegex(ValueError, "Missing required NPZ keys"):
            self._verify(self.res, bad)

    def test_20_replay_has_no_production_metric_or_model_imports(self) -> None:
        import ast
        src = (Path(__file__).resolve().parents[1] / "verification/til1h_hac_replay.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden = ("acmmm", "models_v2", "til1v_runner", "til1h_hac_runner")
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
