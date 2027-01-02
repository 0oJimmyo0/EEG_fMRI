"""Software tests for acmmm/paper_a/a7_benchmark_cli.py using synthetic schema fixtures only.

Synthetic fixtures are used solely for software verification and are never treated
as scientific data.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a7_benchmark_cli as cli


def _make_synthetic_manifest() -> dict:
    return {
        "schema_version": "a7_benchmark_manifest_v1",
        "seeds": [1, 2],
        "families": {
            "FAMILY_A_B60P4": [
                {
                    "intervention_id": "fa_s1_d0_c1",
                    "seed": 1, "draw": "d0", "focal_comp": "comp_a",
                    "local_arm_id": "loc_1", "distant_arm_id": "dst_1",
                    "target_pair_keys": ["p1", "p2"],
                },
                {
                    "intervention_id": "fa_s1_d0_c2",
                    "seed": 1, "draw": "d0", "focal_comp": "comp_b",
                    "local_arm_id": "loc_2", "distant_arm_id": "dst_2",
                    "target_pair_keys": ["p3"],  # will be INIT_MAST -> empty INIT_FAIL cohort!
                },
                {
                    "intervention_id": "fa_s2_d0_c1",
                    "seed": 2, "draw": "d0", "focal_comp": "comp_a",
                    "local_arm_id": "loc_3", "distant_arm_id": "dst_3",
                    "target_pair_keys": ["p1"],
                },
            ]
        },
    }


def _make_synthetic_predictions(model_id: str = "synthetic_vlm_test_v0") -> dict:
    base = [
        {"seed": 1, "pair_key": "p1", "orig_full": 0, "orig_yn": 0, "swap_full": 0, "swap_yn": 0},
        {"seed": 1, "pair_key": "p2", "orig_full": 0, "orig_yn": 0, "swap_full": 0, "swap_yn": 0},
        {"seed": 1, "pair_key": "p3", "orig_full": 1, "orig_yn": 1, "swap_full": 1, "swap_yn": 1},
        {"seed": 2, "pair_key": "p1", "orig_full": 0, "orig_yn": 0, "swap_full": 0, "swap_yn": 0},
    ]
    arms = [
        {"arm_id": "loc_1", "update": 80, "pair_key": "p1", "orig_full": 1, "orig_yn": 1, "swap_full": 0, "swap_yn": 0},
        {"arm_id": "loc_1", "update": 80, "pair_key": "p2", "orig_full": 0, "orig_yn": 0, "swap_full": 0, "swap_yn": 0},
        {"arm_id": "dst_1", "update": 80, "pair_key": "p1", "orig_full": 0, "orig_yn": 0, "swap_full": 0, "swap_yn": 0},
        {"arm_id": "dst_1", "update": 80, "pair_key": "p2", "orig_full": 0, "orig_yn": 0, "swap_full": 0, "swap_yn": 0},
        {"arm_id": "loc_2", "update": 80, "pair_key": "p3", "orig_full": 1, "orig_yn": 1, "swap_full": 1, "swap_yn": 1},
        {"arm_id": "dst_2", "update": 80, "pair_key": "p3", "orig_full": 1, "orig_yn": 1, "swap_full": 1, "swap_yn": 1},
        {"arm_id": "loc_3", "update": 80, "pair_key": "p1", "orig_full": 1, "orig_yn": 1, "swap_full": 1, "swap_yn": 1},
        {"arm_id": "dst_3", "update": 80, "pair_key": "p1", "orig_full": 0, "orig_yn": 0, "swap_full": 0, "swap_yn": 0},
    ]
    replay = [
        {"seed": 1, "update": 80, "pair_key": "p1", "orig_full": 0, "orig_yn": 0, "swap_full": 0, "swap_yn": 0},
        {"seed": 1, "update": 80, "pair_key": "p2", "orig_full": 0, "orig_yn": 0, "swap_full": 0, "swap_yn": 0},
        {"seed": 1, "update": 80, "pair_key": "p3", "orig_full": 1, "orig_yn": 1, "swap_full": 1, "swap_yn": 1},
        {"seed": 2, "update": 80, "pair_key": "p1", "orig_full": 0, "orig_yn": 0, "swap_full": 0, "swap_yn": 0},
    ]
    return {
        "schema_version": "a7_predictions_import_v1",
        "model_id": model_id,
        "baseline_predictions": base,
        "arm_predictions": arms,
        "replay_predictions": replay,
    }


class TestBenchmarkCLI(unittest.TestCase):
    def _write_pair(self, tmpdir: str, manifest: dict, preds: dict) -> tuple[str, str]:
        mp = os.path.join(tmpdir, "manifest.json")
        pp = os.path.join(tmpdir, "preds.json")
        with open(mp, "w") as f:
            json.dump(manifest, f)
        with open(pp, "w") as f:
            json.dump(preds, f)
        return mp, pp

    def test_valid_scoring_and_empty_cohort_na(self):
        with tempfile.TemporaryDirectory() as td:
            mp, pp = self._write_pair(td, _make_synthetic_manifest(), _make_synthetic_predictions("modern_vlm_xyz"))
            m = cli.load_manifest(mp)
            ps = cli.PredictionStore.from_json(pp)
            res = cli.score_family(m, ps, "FAMILY_A_B60P4", 80, "INIT_FAIL", "orig_full", n_boot=200, boot_seed=123)
            self.assertEqual(res["model_id"], "modern_vlm_xyz")
            self.assertEqual(res["n_interventions"], 3)
            self.assertEqual(res["n_nonempty"], 2)
            self.assertEqual(res["n_empty_na"], 1)
            # seed 1: mean([1,0]) - mean([0,0]) = 0.5; seed 2: 1.0 - 0.0 = 1.0 -> mean = 0.75
            self.assertAlmostEqual(res["ld_mean"], 0.75, places=6)
            self.assertEqual(res["local_transitions"]["repaired"], 2)
            self.assertEqual(res["local_transitions"]["persist_fail"], 1)

    def test_missing_prediction_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            preds = _make_synthetic_predictions()
            preds["arm_predictions"] = preds["arm_predictions"][:-1]
            mp, pp = self._write_pair(td, _make_synthetic_manifest(), preds)
            m = cli.load_manifest(mp)
            ps = cli.PredictionStore.from_json(pp)
            with self.assertRaises(KeyError):
                cli.score_family(m, ps, "FAMILY_A_B60P4", 80, "INIT_FAIL", "orig_full", n_boot=100)

    def test_pooled_family_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            mp, pp = self._write_pair(td, _make_synthetic_manifest(), _make_synthetic_predictions())
            m = cli.load_manifest(mp)
            ps = cli.PredictionStore.from_json(pp)
            with self.assertRaises(ValueError):
                cli.score_family(m, ps, "POOLED_ALL", 80, "INIT_FAIL", "orig_full", n_boot=100)

    def test_identical_local_distant_arms_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            man = _make_synthetic_manifest()
            man["families"]["FAMILY_A_B60P4"][0]["distant_arm_id"] = "loc_1"
            mp, _pp = self._write_pair(td, man, _make_synthetic_predictions())
            m = cli.load_manifest(mp)
            with self.assertRaises(ValueError):
                cli.validate_manifest_data(m)

    def test_duplicate_intervention_id_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            man = _make_synthetic_manifest()
            man["families"]["FAMILY_A_B60P4"][1]["intervention_id"] = "fa_s1_d0_c1"
            mp, _pp = self._write_pair(td, man, _make_synthetic_predictions())
            m = cli.load_manifest(mp)
            with self.assertRaises(ValueError):
                cli.validate_manifest_data(m)

    def test_empty_cohort_returns_none_not_zero(self):
        with tempfile.TemporaryDirectory() as td:
            preds = _make_synthetic_predictions()
            for r in preds["baseline_predictions"]:
                r["orig_full"] = 1
            mp, pp = self._write_pair(td, _make_synthetic_manifest(), preds)
            m = cli.load_manifest(mp)
            ps = cli.PredictionStore.from_json(pp)
            res = cli.score_family(m, ps, "FAMILY_A_B60P4", 80, "INIT_FAIL", "orig_full", n_boot=100)
            self.assertIsNone(res["ld_mean"])
            self.assertEqual(res["n_empty_na"], 3)


if __name__ == "__main__":
    unittest.main()
