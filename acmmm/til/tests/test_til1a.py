"""TIL-1A regression tests (Gate A): 4-role isolation, capacity tolerance, EMAP, leakage."""

from __future__ import annotations

import unittest

import numpy as np

from acmmm.til.baselines.models_v2 import fit_and_predict_til_v2
from acmmm.til.protocols.schema_v2 import TILDatasetBundleV2
from acmmm.til.verification.metrics_v2 import evaluate_predictions_v2


def _make_v2_bundle(seed: int = 11) -> TILDatasetBundleV2:
    rng = np.random.default_rng(seed)
    roles = np.asarray(
        ["source_train"] * 120 + ["source_select"] * 60 + ["source_assess"] * 60 + ["target_assess"] * 60
    )
    n = len(roles)
    env = np.asarray(["src"] * 240 + ["tgt"] * 60)
    g_ids = np.asarray([f"{roles[i]}_g{i // 10}" for i in range(n)])
    a = rng.normal(size=(n, 6)).astype(np.float32)
    b = rng.normal(size=(n, 6)).astype(np.float32)
    y = ((a[:, 0] + b[:, 0]) > 0.0).astype(np.int64)
    return TILDatasetBundleV2(
        dataset_id="til1a_test",
        sample_id=np.asarray([f"s_{i}" for i in range(n)]),
        group_id=g_ids,
        environment_id=env,
        modality_a=a,
        modality_b=b,
        target=y,
        split_role=roles,
        observation_provenance="synthetic_v2",
        n_classes=2,
    )


class TestTIL1AGateA(unittest.TestCase):
    def test_schema_v2_guards(self) -> None:
        b = _make_v2_bundle()
        # Source-assess leakage
        bad_g = b.group_id.copy()
        bad_g[b.role_indices("source_assess")[0]] = bad_g[b.role_indices("source_train")[0]]
        with self.assertRaises(ValueError):
            TILDatasetBundleV2(
                dataset_id="bad", sample_id=b.sample_id, group_id=bad_g, environment_id=b.environment_id,
                modality_a=b.modality_a, modality_b=b.modality_b, target=b.target, split_role=b.split_role,
                observation_provenance="x", n_classes=2,
            )
        # Invalid class mapping
        bad_y = b.target.copy()
        bad_y[0] = 2
        with self.assertRaises(ValueError):
            TILDatasetBundleV2(
                dataset_id="bad", sample_id=b.sample_id, group_id=b.group_id, environment_id=b.environment_id,
                modality_a=b.modality_a, modality_b=b.modality_b, target=bad_y, split_role=b.split_role,
                observation_provenance="x", n_classes=2,
            )
        # Duplicate sample_id
        bad_id = b.sample_id.copy()
        bad_id[1] = bad_id[0]
        with self.assertRaises(ValueError):
            TILDatasetBundleV2(
                dataset_id="bad", sample_id=bad_id, group_id=b.group_id, environment_id=b.environment_id,
                modality_a=b.modality_a, modality_b=b.modality_b, target=b.target, split_role=b.split_role,
                observation_provenance="x", n_classes=2,
            )

    def test_capacity_tolerance_emap_additive_and_target_invariance(self) -> None:
        b = _make_v2_bundle()
        # Strict capacity tolerance failure test
        with self.assertRaises(ValueError):
            fit_and_predict_til_v2(b, hidden_dim=32, epochs=10, capacity_tol=1e-6, run_emap=False)

        # Normal run with EMAP
        out1 = fit_and_predict_til_v2(b, hidden_dim=32, epochs=25, capacity_tol=0.05, run_emap=True)
        # EMAP must preserve predictions for exact additive function add_cap
        sub = out1["emap"]["source_sub_idx"]
        add_orig = out1["preds"]["add_cap"]["source_assess"][sub]
        add_emap = out1["emap"]["source_emap_add_cap"]
        self.assertLess(float(np.max(np.abs(add_orig - add_emap))), 1e-4)

        # Mutating target_assess labels must yield 0.0 diff in weights & predictions
        b_mut = _make_v2_bundle()
        ta = b_mut.role_indices("target_assess")
        b_mut.target[ta] = 1 - b_mut.target[ta]
        out2 = fit_and_predict_til_v2(b_mut, hidden_dim=32, epochs=25, capacity_tol=0.05, run_emap=False)
        self.assertEqual(out1["int_erm_state_sha256"], out2["int_erm_state_sha256"])
        self.assertTrue(np.allclose(out1["preds"]["target_assess"] if "target_assess" in out1["preds"] else out1["preds"]["int_erm"]["target_assess"], out2["preds"]["int_erm"]["target_assess"]))

        # Verify class-balanced NLL metric
        sa = b.role_indices("source_assess")
        ev = evaluate_predictions_v2(out1["preds"]["int_erm"]["source_assess"], b.target[sa], b.group_id[sa], n_classes=2)
        self.assertIn("nll_class_balanced", ev)
        self.assertGreater(ev["nll_micro"], 0.0)


if __name__ == "__main__":
    unittest.main()
