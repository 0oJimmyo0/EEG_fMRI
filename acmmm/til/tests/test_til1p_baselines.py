"""TIL-1P P0 behavioral tests for versioned approved-only readout implementation."""

from __future__ import annotations

import ast
import copy
import unittest
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)

from acmmm.til.baselines.models_v3p import (
    APPROVED_MODELS,
    ADD_POOL,
    INTERACTION_MODELS,
    FrozenSelectedAdditivePlusResidual,
    IndependentAdditiveFusion,
    JointAdditiveFusion,
    LowRankBilinearMLP,
    UnimodalMLP,
    count_params,
    fit_and_predict_arrays_v3p,
    fit_and_predict_til_v3p,
)
from acmmm.til.protocols.schema_v2 import TILDatasetBundleV2


def _make_tiny_bundle(seed: int = 7) -> TILDatasetBundleV2:
    rng = np.random.default_rng(seed)
    n_tr, n_sel, n_sa, n_ta = 48, 24, 18, 18
    roles = np.asarray(
        ["source_train"] * n_tr + ["source_select"] * n_sel + ["source_assess"] * n_sa + ["target_assess"] * n_ta,
        dtype=str,
    )
    n = len(roles)
    a = rng.normal(size=(n, 4)).astype(np.float32)
    b = rng.normal(size=(n, 5)).astype(np.float32)
    y = rng.integers(0, 2, size=n).astype(np.int64)
    gids = np.asarray(
        [f"tr{i // 4}" for i in range(n_tr)]
        + [f"sel{i // 4}" for i in range(n_sel)]
        + [f"sa{i // 3}" for i in range(n_sa)]
        + [f"ta{i // 3}" for i in range(n_ta)],
        dtype=str,
    )
    envs = np.asarray(["src"] * (n_tr + n_sel + n_sa) + ["tgt"] * n_ta, dtype=str)
    sids = np.asarray([f"tiny::p0::{i}" for i in range(n)], dtype=str)
    return TILDatasetBundleV2(
        dataset_id="til1p_tiny",
        sample_id=sids,
        group_id=gids,
        environment_id=envs,
        modality_a=a,
        modality_b=b,
        target=y,
        split_role=roles,
        observation_provenance="TIL-1P P0 behavioral test synthetic",
        n_classes=2,
    )


class TestTIL1PVersionedModels(unittest.TestCase):
    def _fit(self, bundle: TILDatasetBundleV2, **kwargs):
        defaults = dict(hidden_dim=8, seed=0, epochs=2, lr=1e-3, weight_decay=1e-3, capacity_tol=0.05, residual_rank=4)
        defaults.update(kwargs)
        return fit_and_predict_til_v3p(bundle, **defaults)

    def test_source_only_normalization_and_training_isolation(self) -> None:
        base = _make_tiny_bundle()
        r1 = self._fit(base)

        # Independently verify normalization statistics are source_train-only.
        tr = base.role_indices("source_train")
        self.assertTrue(np.array_equal(r1["normalization_stats"]["mean_a"].reshape(-1), base.modality_a[tr].mean(0)))
        self.assertTrue(np.array_equal(r1["normalization_stats"]["mean_b"].reshape(-1), base.modality_b[tr].mean(0)))
        self.assertTrue(np.array_equal(r1["normalization_stats"]["std_a"].reshape(-1), base.modality_a[tr].std(0)))
        self.assertTrue(np.array_equal(r1["normalization_stats"]["std_b"].reshape(-1), base.modality_b[tr].std(0)))

        # Mutate both assessment roles' features and labels; everything fitted/selected must be unchanged.
        mutated = copy.deepcopy(base)
        for role in ("source_assess", "target_assess"):
            idx = mutated.role_indices(role)
            mutated.modality_a[idx] = mutated.modality_a[idx] * -3.0 + 25.0
            mutated.modality_b[idx] = mutated.modality_b[idx] * 2.0 - 13.0
            mutated.target[idx] = (mutated.target[idx] + 1) % 2
        r2 = self._fit(mutated)

        for k in ("mean_a", "std_a", "mean_b", "std_b"):
            self.assertTrue(np.array_equal(r1["normalization_stats"][k], r2["normalization_stats"][k]))
        self.assertEqual(r1["selected_uni"], r2["selected_uni"])
        self.assertEqual(r1["selected_add"], r2["selected_add"])
        self.assertEqual(r1["frozen_base_name"], r2["frozen_base_name"])
        self.assertEqual(r1["source_select_nll_by_model"], r2["source_select_nll_by_model"])
        self.assertEqual(set(r1["model_states"].keys()), set(APPROVED_MODELS))
        for model in APPROVED_MODELS:
            self.assertEqual(set(r1["model_states"][model]), set(r2["model_states"][model]))
            for k in r1["model_states"][model]:
                self.assertTrue(torch.equal(r1["model_states"][model][k], r2["model_states"][model][k]), f"{model}.{k}")
            for role in ("source_select", "source_assess", "target_assess"):
                self.assertEqual(r1["preds"][model][role].shape, r2["preds"][model][role].shape)
            self.assertTrue(np.array_equal(r1["preds"][model]["source_select"], r2["preds"][model]["source_select"]))
        # Target predictions must change when target features change (proves not accidentally ignoring assessment inputs).
        self.assertFalse(np.array_equal(r1["preds"]["int_erm"]["target_assess"], r2["preds"]["int_erm"]["target_assess"]))

    def test_residual_extends_selected_additive_and_freezes_base(self) -> None:
        rng = np.random.default_rng(11)
        a = rng.normal(size=(20, 4)).astype(np.float32)
        b = rng.normal(size=(20, 5)).astype(np.float32)
        at, bt = torch.from_numpy(a), torch.from_numpy(b)
        base_candidates = {
            "add_indep": IndependentAdditiveFusion(UnimodalMLP(4, 8, 2), UnimodalMLP(5, 8, 2)),
            "add_joint": JointAdditiveFusion(4, 5, 8, 2),
            "add_cap": JointAdditiveFusion(4, 5, 6, 2),
        }
        for name, base in base_candidates.items():
            res = FrozenSelectedAdditivePlusResidual(base, 4, 5, 2, rank=4)
            before = {k: v.detach().clone() for k, v in res.frozen_base.state_dict().items()}
            with torch.no_grad():
                base_out = base(at, bt)
                res_out = res(at, bt)
            self.assertTrue(torch.equal(base_out, res_out), name)  # zero-init residual head
            # Simulate residual training step and verify base frozen.
            opt = torch.optim.Adam([p for p in res.parameters() if p.requires_grad], lr=1e-2)
            loss = torch.nn.functional.cross_entropy(res(at, bt), torch.zeros(20, dtype=torch.long))
            opt.zero_grad(); loss.backward(); opt.step()
            for k, v in res.frozen_base.state_dict().items():
                self.assertTrue(torch.equal(v.detach(), before[k]), f"{name}.{k}")
                self.assertIsNone(v.grad) if v.is_leaf else None

        r = self._fit(_make_tiny_bundle(), epochs=2)
        self.assertEqual(r["frozen_base_name"], r["selected_add"])
        self.assertEqual(r["capacity"]["frozen_selected_add_plus_res"]["base_model"], r["selected_add"])
        self.assertTrue(r["capacity"]["frozen_selected_add_plus_res"]["base_params_frozen"])
        self.assertIn(r["selected_add"], ADD_POOL)

    def test_no_unapproved_mro_models_are_trained(self) -> None:
        r = self._fit(_make_tiny_bundle(), epochs=1)
        self.assertEqual(tuple(APPROVED_MODELS), tuple(r["model_states"].keys()))
        self.assertIsInstance(INTERACTION_MODELS, tuple)
        self.assertFalse(any("mro" in k.lower() for k in r["model_states"]))
        self.assertFalse(any("mro" in k.lower() for k in r["preds"]))
        self.assertNotIn("mro_adapted", r["param_counts"])
        src = (Path(__file__).resolve().parents[1] / "baselines/models_v3p.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        # No import/attribute/name references to MRO symbols; docstring prose is allowed.
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = getattr(node, "module", "") or ""
                for alias in node.names:
                    self.assertNotIn("MROAdaptedClassifier", alias.name)
                    self.assertNotIn("MRO_REPO_PATH", alias.name)
                    self.assertNotIn("MROAdaptedClassifier", mod)
            elif isinstance(node, ast.Attribute):
                self.assertNotIn(node.attr, {"MROAdaptedClassifier", "MRO_REPO_PATH"})

    def test_capacity_matching_and_selection_contract(self) -> None:
        r = self._fit(_make_tiny_bundle(), epochs=1)
        int_p = r["capacity"]["int_erm"]["param_count"]
        for key in ("add_cap", "lowrank_bilinear"):
            c = r["capacity"][key]
            self.assertEqual(c["target_param_count"], int_p)
            self.assertLessEqual(c["relative_param_difference"], 0.05)
            self.assertEqual(c["param_count"], r["param_counts"][key])
        self.assertEqual(r["param_counts"]["lowrank_bilinear"], count_params(LowRankBilinearMLP(4, 5, 2, hidden_dim=r["capacity"]["lowrank_bilinear"]["hidden_dim"], rank=r["capacity"]["lowrank_bilinear"]["rank"])))
        self.assertEqual(r["frozen_base_name"], r["selected_add"])
        frozen_cap = r["capacity"]["frozen_selected_add_plus_res"]
        self.assertEqual(frozen_cap["trainable_residual_param_count"], r["param_counts"]["frozen_selected_add_plus_res"])
        self.assertEqual(
            frozen_cap["total_param_count"],
            r["total_param_counts"][r["selected_add"]] + r["param_counts"]["frozen_selected_add_plus_res"],
        )

    def test_source_select_selection_ignores_target_assessment_labels(self) -> None:
        bundle = _make_tiny_bundle()
        r1 = self._fit(bundle)
        # Flip only target_assess labels; model weights/selection/source_select predictions unchanged.
        bundle2 = copy.deepcopy(bundle)
        idx = bundle2.role_indices("target_assess")
        bundle2.target[idx] = (bundle2.target[idx] + 1) % 2
        r2 = self._fit(bundle2)
        self.assertEqual(r1["selected_uni"], r2["selected_uni"])
        self.assertEqual(r1["selected_add"], r2["selected_add"])
        for model in APPROVED_MODELS:
            for k in r1["model_states"][model]:
                self.assertTrue(torch.equal(r1["model_states"][model][k], r2["model_states"][model][k]))
            for role in r1["preds"][model]:
                self.assertTrue(np.array_equal(r1["preds"][model][role], r2["preds"][model][role]))


if __name__ == "__main__":
    unittest.main()
