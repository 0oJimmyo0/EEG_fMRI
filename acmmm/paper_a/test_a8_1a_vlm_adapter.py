"""Synthetic software tests for acmmm/paper_a/a8_1a_vlm_adapter.py.

Synthetic fixtures verify adapter contracts ONLY and are NEVER substituted for
real-model evaluation outcomes.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a7_benchmark_cli as cli
import a8_1a_vlm_adapter as adp


class TestVLMAdapter(unittest.TestCase):
    def test_answer_classification_preserves_invalid_and_abstain(self):
        self.assertEqual(adp.classify_generated_answer("Yes."), "valid_yes")
        self.assertEqual(adp.classify_generated_answer("no"), "valid_no")
        self.assertEqual(adp.classify_generated_answer("Answer: yes"), "valid_yes")
        self.assertEqual(adp.classify_generated_answer("I cannot determine from the image."), "abstain")
        self.assertEqual(adp.classify_generated_answer(""), "abstain")
        self.assertEqual(adp.classify_generated_answer("red"), "invalid_other")
        self.assertEqual(adp.classify_generated_answer("maybe yes or no"), "invalid_other")

    def test_multitoken_sequence_logprob(self):
        def fake_lp(ids):
            return [-0.2, -0.3] if list(ids) == [10, 11] else [-1.0]
        res = adp.score_multitoken_sequence_logprob(fake_lp, [10, 11], [20])
        self.assertAlmostEqual(res["logprob_yes"], -0.5, places=6)
        self.assertAlmostEqual(res["logprob_no"], -1.0, places=6)
        self.assertEqual(res["yn_pred"], "valid_yes")
        self.assertEqual(res["yes_n_tokens"], 2)
        self.assertEqual(res["no_n_tokens"], 1)
        self.assertGreater(res["p_yes_norm"], 0.6)

    def test_pair_scoring_and_cohorts(self):
        sc = adp.score_pair_2x2("yes", "no", "abstain", "no", 1.2, -0.8, 0.3, -0.5)
        self.assertEqual(sc["orig_full"], 1)
        self.assertEqual(sc["swap_full"], 0)
        self.assertEqual(sc["orig_yn"], 1)
        self.assertEqual(sc["swap_yn"], 1)
        self.assertEqual(sc["n_invalid_or_abstain"], 1)
        self.assertAlmostEqual(sc["R"], sc["V"] + sc["Q"], places=12)

        cohorts = adp.assign_u0_cohorts({"p1": sc, "p2": adp.score_pair_2x2("no", "no", "no", "yes", -1, -1, -1, 1)})
        self.assertEqual(cohorts["INIT_MAST"], ["p1"])
        self.assertEqual(cohorts["INIT_FAIL"], ["p2"])
        self.assertEqual(cohorts["JOINT_FAIL"], ["p2"])

    def test_family_b_feasibility_is_model_specific(self):
        scores = {f"p{i}": {"orig_full": 0} for i in range(6)}
        scores.update({f"q{i}": {"orig_full": 1} for i in range(4)})
        p2c = {
            "p0": ("c1", "in|s"), "p1": ("c1", "in|s"), "p2": ("c1", "in|s"), "p3": ("c1", "in|s"),
            "p4": ("c2", "in|s"), "p5": ("c2", "in|s"),
            "q0": ("c3", "in|s"), "q1": ("c3", "in|s"),
        }
        fb = adp.reconstruct_family_b_feasibility(scores, p2c)
        self.assertEqual(fb["b60p4_feasible"], 0)
        self.assertEqual(fb["b62p2_feasible"], 2)  # c1 and c2 both have >=2 fails and an alt with >=2 fails
        self.assertEqual(fb["infeasible"], 1)      # c3 has 0 fails

    def test_export_interoperates_with_a7_cli(self):
        base_scores = {
            "p1": adp.score_pair_2x2("yes", "no", "yes", "no", 1, -1, 1, -1),
            "p2": adp.score_pair_2x2("no", "yes", "no", "yes", -1, 1, -1, 1),
        }
        exp = adp.export_a7_predictions_import("synthetic_qwen_test", 42, base_scores)
        with tempfile.TemporaryDirectory() as td:
            pp = os.path.join(td, "pred.json")
            with open(pp, "w") as f:
                json.dump(exp, f)
            ps = cli.PredictionStore.from_json(pp)
            self.assertEqual(ps.model_id, "synthetic_qwen_test")
            self.assertEqual(ps.get_u0(42, "p1")["orig_full"], 1.0)
            self.assertEqual(ps.get_u0(42, "p2")["orig_full"], 0.0)

    def test_missing_local_ckpt_rejected_no_download(self):
        with self.assertRaises(FileNotFoundError):
            adp.load_local_vlm_strict("/nonexistent/path/qwen2_5_vl", "qwen2_5_vl_3b")

    def test_resource_estimator_and_lora_config(self):
        est = adp.estimate_replication_resources("qwen2_5_vl_3b")
        self.assertEqual(est["estimate_source"], "analytical_unmeasured_no_local_ckpt")
        cfg = adp.build_training_config("qwen2_5_vl_3b")
        self.assertTrue(cfg["local_files_only"])
        self.assertFalse(cfg["trust_remote_code"])


if __name__ == "__main__":
    unittest.main()
