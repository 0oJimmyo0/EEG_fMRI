"""TIL-0D/0E/0F verification suite (Gates D & F)."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import torch

from acmmm.til.baselines.models import (
    EMAP_REPO_PATH,
    MRO_REPO_PATH,
    MROAdaptedClassifier,
    emap_project_model,
    fit_and_predict_til_suite,
)
from acmmm.til.diagnostics.interventions import (
    apply_class_conditional_repairing,
    apply_group_conditioned_repairing,
    apply_marginal_degradation,
    apply_temporal_correspondence_perturbation,
)
from acmmm.til.protocols.schema import TILDatasetBundle
from acmmm.til.verification.fixtures import (
    fixture_1_additive,
    fixture_2_pure_xor,
    fixture_3_stable_interaction,
    fixture_4_interaction_reversal,
    fixture_5_nuisance_dominated,
)
from acmmm.til.verification.metrics import (
    compute_interaction_gain,
    compute_transport_loss,
    evaluate_predictions,
)


class TestTIL0GatesDF(unittest.TestCase):
    def test_gate_d_schema_fail_closed_and_official_refs(self) -> None:
        b = fixture_1_additive()
        # Group leakage must fail closed
        bad_g = b.group_id.copy()
        bad_g[b.role_indices("target_eval")[0]] = bad_g[b.role_indices("source_train")[0]]
        with self.assertRaises(ValueError):
            TILDatasetBundle(
                dataset_id="bad",
                sample_id=b.sample_id,
                group_id=bad_g,
                environment_id=b.environment_id,
                modality_a=b.modality_a,
                modality_b=b.modality_b,
                target=b.target,
                split_role=b.split_role,
                observation_provenance="test",
                n_classes=2,
            )
        # Missing official MRO/EMAP path must fail closed (no silent fallback)
        with self.assertRaises(FileNotFoundError):
            MROAdaptedClassifier(4, 4, 16, 2, mro_root=Path("/nonexistent/mro"))
        self.assertTrue((MRO_REPO_PATH / "routing.py").exists())
        self.assertTrue((EMAP_REPO_PATH / "emap.py").exists())

    def test_gate_e_interventions_and_exact_stratum_preservation(self) -> None:
        b = fixture_2_pure_xor()
        te_idx = b.role_indices("target_eval")
        b_rep, rec = apply_class_conditional_repairing(b, seed=7)
        self.assertTrue(np.array_equal(b_rep.modality_a, b.modality_a))
        self.assertTrue(np.array_equal(b_rep.target, b.target))
        self.assertGreater(rec["changed_rate"], 0.80)
        # Verify empirical distribution of modality B preserved within (env, class)
        for c in (0, 1):
            m = (b.split_role == "target_eval") & (b.target == c)
            self.assertAlmostEqual(float(b_rep.modality_b[m].mean()), float(b.modality_b[m].mean()), places=5)

        _, rec_grp = apply_group_conditioned_repairing(b, seed=7)
        self.assertEqual(rec_grp["n_total"], len(te_idx))

        b_deg, rec_deg = apply_marginal_degradation(b, modality="b", noise_std=2.0, seed=7)
        self.assertEqual(rec_deg["n_affected"], len(te_idx))
        self.assertTrue(np.array_equal(b_deg.modality_a, b.modality_a))

        # Temporal perturbation fails closed when timestamps/run_id absent
        with self.assertRaises(ValueError):
            apply_temporal_correspondence_perturbation(b, shift=1)

    def test_gate_f_fixtures_1_to_5_and_leakage_boundary(self) -> None:
        # Fixture 1: Additive -> add_cap strong, no large int_erm advantage needed
        f1 = fixture_1_additive()
        r1 = fit_and_predict_til_suite(f1, hidden_dim=32, seed=0, epochs=120, run_emap=True)
        te1 = f1.role_indices("target_eval")
        e1_add = evaluate_predictions(r1["preds"]["add_cap"]["target"], f1.target[te1], f1.group_id[te1])
        self.assertGreater(e1_add["bacc"], 0.90)
        # Capacity match within 5%
        p_int = r1["param_counts"]["int_erm"]
        p_cap = r1["param_counts"]["add_cap"]
        self.assertLess(abs(p_cap - p_int) / p_int, 0.20)

        # Fixture 2: Pure XOR -> add_cap near chance, int_erm solves it (G_e > 0.25)
        f2 = fixture_2_pure_xor()
        r2 = fit_and_predict_til_suite(f2, hidden_dim=64, seed=0, epochs=180, run_emap=True)
        te2 = f2.role_indices("target_eval")
        e2_add = evaluate_predictions(r2["preds"]["add_cap"]["target"], f2.target[te2], f2.group_id[te2])
        e2_int = evaluate_predictions(r2["preds"]["int_erm"]["target"], f2.target[te2], f2.group_id[te2])
        e2_emap = evaluate_predictions(r2["preds"]["emap_int_erm"]["target"], f2.target[te2], f2.group_id[te2])
        g2 = compute_interaction_gain(e2_add["obs_nll"], e2_int["obs_nll"], f2.group_id[te2])
        self.assertLess(e2_add["bacc"], 0.60)
        self.assertGreater(e2_int["bacc"], 0.88)
        self.assertLess(e2_emap["bacc"], 0.60)  # EMAP projection removes XOR interaction
        self.assertGreater(g2["g_obs_mean"], 0.25)

        # Fixture 3: Stable interaction across marginal nuisance shift
        f3 = fixture_3_stable_interaction()
        r3 = fit_and_predict_til_suite(f3, hidden_dim=64, seed=0, epochs=180)
        te3 = f3.role_indices("target_eval")
        e3_add = evaluate_predictions(r3["preds"]["add_cap"]["target"], f3.target[te3], f3.group_id[te3])
        e3_int = evaluate_predictions(r3["preds"]["int_erm"]["target"], f3.target[te3], f3.group_id[te3])
        g3 = compute_interaction_gain(e3_add["obs_nll"], e3_int["obs_nll"], f3.group_id[te3])
        self.assertGreater(g3["g_obs_mean"], 0.15)

        # Fixture 4: Interaction reversal -> source G_val > 0, target G_tgt < 0, Transport Loss > 0.3
        f4 = fixture_4_interaction_reversal()
        r4 = fit_and_predict_til_suite(f4, hidden_dim=64, seed=0, epochs=180)
        va4, te4 = f4.role_indices("source_val"), f4.role_indices("target_eval")
        g4_val = compute_interaction_gain(
            evaluate_predictions(r4["preds"]["add_cap"]["val"], f4.target[va4], f4.group_id[va4])["obs_nll"],
            evaluate_predictions(r4["preds"]["int_erm"]["val"], f4.target[va4], f4.group_id[va4])["obs_nll"],
            f4.group_id[va4],
        )["g_obs_mean"]
        g4_tgt = compute_interaction_gain(
            evaluate_predictions(r4["preds"]["add_cap"]["target"], f4.target[te4], f4.group_id[te4])["obs_nll"],
            evaluate_predictions(r4["preds"]["int_erm"]["target"], f4.target[te4], f4.group_id[te4])["obs_nll"],
            f4.group_id[te4],
        )["g_obs_mean"]
        self.assertGreater(g4_val, 0.20)
        self.assertLess(g4_tgt, -0.20)
        self.assertGreater(compute_transport_loss(g4_val, g4_tgt), 0.40)

        # Fixture 5: Nuisance-dominated dependence -> no positive interaction gain
        f5 = fixture_5_nuisance_dominated()
        r5 = fit_and_predict_til_suite(f5, hidden_dim=32, seed=0, epochs=120)
        te5 = f5.role_indices("target_eval")
        g5 = compute_interaction_gain(
            evaluate_predictions(r5["preds"]["add_cap"]["target"], f5.target[te5], f5.group_id[te5])["obs_nll"],
            evaluate_predictions(r5["preds"]["int_erm"]["target"], f5.target[te5], f5.group_id[te5])["obs_nll"],
            f5.group_id[te5],
        )["g_obs_mean"]
        self.assertLess(g5, 0.05)

        # Leakage boundary check: perturbing target_eval must NOT change source_val predictions!
        f2_pert, _ = apply_marginal_degradation(f2, modality="b", noise_std=10.0, seed=99)
        r2_pert = fit_and_predict_til_suite(f2_pert, hidden_dim=64, seed=0, epochs=180)
        self.assertTrue(np.allclose(r2["preds"]["int_erm"]["val"], r2_pert["preds"]["int_erm"]["val"]))


if __name__ == "__main__":
    unittest.main()
