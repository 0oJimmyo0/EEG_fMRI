"""A1-P tests: adapter behavior, fail-closed validation, independent replay negatives."""

from __future__ import annotations

import ast
import copy
import json
import unittest
from pathlib import Path

import numpy as np

from acmmm.paper_a import adapter, independent_replay as replay
from acmmm.paper_a.adapter import (
    DiagnosticConfig,
    PaperABundle,
    compute_metrics,
    diagnose_intervention_control,
    fit_temperature_source_only,
    make_sample_size_subsets,
    run_diagnostic,
    validate_donor_diagnostic,
)
from acmmm.til.diagnostics.interventions import apply_class_conditional_repairing_with_donors

KEYS = {
    "additive_only_control__s0",
    "stable_interaction_positive_control__s0",
    "unimodal_sufficient_interaction_destroying_compression__s0",
    "full_information_standard__s0",
    "full_information_underfit__s0",
    "til1h_additive__s0",
}


def _tiny_bundle(
    *,
    dataset_id: str,
    n_per_role: int = 12,
    d_a: int = 3,
    d_b: int = 5,
    n_classes: int = 3,
    seed: int = 0,
    unique_env_per_row: bool = False,
) -> PaperABundle:
    rng = np.random.default_rng(1234 + seed)
    roles = ("source_train", "source_select", "source_assess", "development_assess", "confirmation_assess")
    sids, gids, envs, a_list, b_list, ys, role_list = [], [], [], [], [], [], []
    for role in roles:
        a = rng.normal(size=(n_per_role, d_a)).astype(np.float32)
        b = rng.normal(size=(n_per_role, d_b)).astype(np.float32)
        y = np.asarray([i % n_classes for i in range(n_per_role)], dtype=np.int64)
        sids.extend([f"{role}::{i}" for i in range(n_per_role)])
        gids.extend([f"{role}_g{i // 6}" for i in range(n_per_role)])
        if unique_env_per_row:
            envs.extend([f"{role}_env_{i}" for i in range(n_per_role)])
        else:
            envs.extend(["tgt" if role in ("development_assess", "confirmation_assess") else "src"] * n_per_role)
        a_list.append(a)
        b_list.append(b)
        ys.append(y)
        role_list.extend([role] * n_per_role)
    return PaperABundle(
        dataset_id=dataset_id,
        sample_id=np.asarray(sids),
        group_id=np.asarray(gids),
        environment_id=np.asarray(envs),
        modality_a=np.concatenate(a_list, axis=0),
        modality_b=np.concatenate(b_list, axis=0),
        target=np.concatenate(ys, axis=0),
        split_role=np.asarray(role_list),
        observation_provenance="unit-test synthetic",
        n_classes=n_classes,
    )


class TestA1PAdapterCore(unittest.TestCase):
    def test_exact_stable_nll_binary_multiclass_and_nonfinite(self) -> None:
        # Binary exact logsumexp checks including extreme logits.
        z = np.array([[0.0, 0.0], [1000.0, -1000.0], [-1000.0, 1000.0]], dtype=np.float64)
        y = np.array([0, 0, 1], dtype=np.int64)
        g = np.array(["a", "a", "b"])
        m = compute_metrics(z, y, g, 2)
        expected = np.array([np.log(2.0), 0.0, 0.0])
        self.assertAlmostEqual(m["nll_unclipped_micro"], float(np.mean(expected)), places=12)
        # Multiclass exact logsumexp.
        z3 = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [5.0, -5.0, 0.0]], dtype=np.float64)
        y3 = np.array([2, 1, 0], dtype=np.int64)
        m3 = compute_metrics(z3, y3, np.array(["g1", "g1", "g2"]), 3)
        ell = np.log(np.sum(np.exp(z3 - np.max(z3, axis=1, keepdims=True)), axis=1)) + np.max(z3, axis=1) - z3[np.arange(3), y3]
        grp = np.array([np.mean(ell[:2]), ell[2]])
        self.assertAlmostEqual(m3["nll_unclipped_group_macro"], float(np.mean(grp)), places=12)
        self.assertAlmostEqual(m3["nll_unclipped_micro"], float(np.mean(ell)), places=12)
        self.assertTrue(0.0 <= m3["bacc"] <= 1.0)
        # Nonfinite and bad labels fail closed.
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            compute_metrics(np.array([[0.0, np.nan]]), np.array([0]), np.array(["g"]), 2)
        with self.assertRaisesRegex(ValueError, "Label"):
            compute_metrics(np.array([[0.0, 0.0]]), np.array([2]), np.array(["g"]), 2)
        t = fit_temperature_source_only(z, y, 2)
        self.assertTrue(np.isfinite(t["temperature"]) and t["temperature"] > 0.0)

    def test_arbitrary_dimensions_binary_and_multiclass_adapter(self) -> None:
        for n_classes, d_a, d_b in ((2, 3, 5), (3, 7, 4)):
            bundle = _tiny_bundle(dataset_id=f"tiny_c{n_classes}", n_classes=n_classes, d_a=d_a, d_b=d_b)
            cfg = DiagnosticConfig(
                n_classes=n_classes,
                seed=0,
                hidden_dim=8,
                epochs=2,
                lr=1e-3,
                weight_decay=1e-3,
                capacity_tol=0.05,
                residual_rank=4,
                record_history=True,
                return_model_states=True,
                run_emap=True,
                run_cc=True,
                run_gc=True,
                confirmation_authorized=True,
            )
            res, arrays = run_diagnostic(bundle, cfg)
            self.assertEqual(res["n_classes"], n_classes)
            self.assertEqual(res["d_a"], d_a)
            self.assertEqual(res["d_b"], d_b)
            self.assertEqual(res["selected_uni"] in adapter.UNI_POOL, True)
            self.assertEqual(res["selected_add"] in adapter.ADD_POOL, True)
            self.assertTrue(all(res["structural_gates"].values()))
            self.assertTrue(res["confirmation_authorized"])
            self.assertIn("development_assess", res["decomposition"])
            self.assertIn("confirmation_assess", res["decomposition"])
            for role in ("development_assess", "confirmation_assess"):
                for kind in ("raw", "calibrated"):
                    d = res["decomposition"][role][kind]
                    self.assertLessEqual(abs(d["M"] - d["U"] - d["I"]), 1e-12)
            self.assertIn("source_assess__gc", res["interventions"])
            self.assertTrue(res["interventions"]["source_assess__gc"]["effective"])
            self.assertEqual(arrays["pred__source_assess__int_erm"].shape, (12, n_classes))
            self.assertEqual(arrays["emap__development_assess__projected_int_erm"].shape[1], n_classes)
            # Effective CC intervention must not alter modality-A-only predictions.
            self.assertEqual(res["interventions"]["source_assess__cc"]["unimodal_a_max_abs_logit_diff"], 0.0)

    def test_role_group_leakage_manifest_and_singleton_controls(self) -> None:
        good = _tiny_bundle(dataset_id="tiny_iso", n_classes=2, n_per_role=9, d_a=2, d_b=2)
        # Group leakage across roles must fail closed.
        bad = copy.deepcopy(good)
        dev_idx = int(bad.role_indices("development_assess")[0])
        bad.group_id[dev_idx] = bad.group_id[bad.role_indices("source_train")[0]]
        with self.assertRaisesRegex(ValueError, "Role/group leakage"):
            PaperABundle(
                dataset_id="bad_leak",
                sample_id=good.sample_id,
                group_id=bad.group_id,
                environment_id=good.environment_id,
                modality_a=good.modality_a,
                modality_b=good.modality_b,
                target=good.target,
                split_role=good.split_role,
                observation_provenance="bad",
                n_classes=2,
            )
        # Duplicate sample ID and nonfinite features fail closed.
        dup = good.sample_id.copy()
        dup[1] = dup[0]
        with self.assertRaisesRegex(ValueError, "Duplicate sample_id"):
            PaperABundle(
                dataset_id="dup", sample_id=dup, group_id=good.group_id,
                environment_id=good.environment_id, modality_a=good.modality_a,
                modality_b=good.modality_b, target=good.target, split_role=good.split_role,
                observation_provenance="bad", n_classes=2,
            )
        bad_feat = good.modality_a.copy()
        bad_feat[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            PaperABundle(
                dataset_id="nan", sample_id=good.sample_id, group_id=good.group_id,
                environment_id=good.environment_id, modality_a=bad_feat,
                modality_b=good.modality_b, target=good.target, split_role=good.split_role,
                observation_provenance="bad", n_classes=2,
            )
        # Sample-size helper keeps evaluation rows fixed.
        sub = make_sample_size_subsets(good, {"source_train": 5, "source_select": 5}, seed=0)
        self.assertEqual(len(sub.role_indices("source_train")), 5)
        self.assertEqual(len(sub.role_indices("source_select")), 5)
        for role in ("source_assess", "development_assess", "confirmation_assess"):
            self.assertEqual(len(sub.role_indices(role)), len(good.role_indices(role)))
        # Ineffective all-singleton control.
        sing = _tiny_bundle(dataset_id="singleton", n_classes=2, n_per_role=8, d_a=2, d_b=2, unique_env_per_row=True)
        diag = diagnose_intervention_control(sing, "source_assess", "cc", seed=0)
        self.assertEqual(diag["n_eligible_samples"], 0)
        self.assertEqual(diag["changed_pair_count"], 0)
        self.assertEqual(diag["changed_pair_fraction"], 0.0)
        self.assertFalse(diag["effective"])
        self.assertEqual(diag["status"], "ineffective_control")

    def test_donor_invalid_and_identity_only_fail_closed(self) -> None:
        # Single-role non-singleton bundle for direct donor validation.
        n = 12
        b = PaperABundle(
            dataset_id="donor_unit",
            sample_id=np.asarray([f"s{i}" for i in range(n)]),
            group_id=np.asarray(["g0"] * 6 + ["g1"] * 6),
            environment_id=np.asarray(["src"] * n),
            modality_a=np.arange(n * 2, dtype=np.float32).reshape(n, 2),
            modality_b=np.arange(n * 2, dtype=np.float32).reshape(n, 2) + 1.0,
            target=np.asarray([0, 1] * 6, dtype=np.int64),
            split_role=np.asarray(["source_assess"] * n),
            observation_provenance="donor unit",
            n_classes=2,
        )
        repaired, receipt, donor = apply_class_conditional_repairing_with_donors(b, seed=3000, roles=("source_assess",))
        val = validate_donor_diagnostic(b, repaired, donor, receipt, "source_assess", "cc")
        self.assertTrue(val["effective"])
        self.assertGreater(val["changed_pair_count"], 0)
        # Duplicate/invalid permutation fails closed.
        bad_donor = donor.copy()
        bad_donor[0] = bad_donor[1]
        with self.assertRaisesRegex(ValueError, "Invalid donor permutation"):
            validate_donor_diagnostic(b, repaired, bad_donor, receipt, "source_assess", "cc")
        # Identity-only donor on non-singleton strata fails closed with matching receipt.
        stats = adapter._stratum_stats(b, "source_assess", "cc")
        identity_receipt = {
            "n_total": stats["n_total"], "n_strata": stats["n_strata"],
            "n_singleton_strata": stats["n_singleton_strata"],
            "n_eligible": stats["n_eligible_samples"], "effective_strata": stats["effective_strata"],
            "n_changed": 0, "n_fixed_points": stats["n_total"], "changed_rate": 0.0,
            "donor_array_length": stats["n_total"], "intervention": "class_conditional_repairing",
        }
        with self.assertRaisesRegex(ValueError, "Identity-only donor intervention"):
            validate_donor_diagnostic(
                b, b, np.arange(n, dtype=np.int64), identity_receipt, "source_assess", "cc"
            )

    def test_source_only_assessment_isolation_and_capacity_setting(self) -> None:
        base = _tiny_bundle(dataset_id="iso_fit", n_classes=2, n_per_role=12, d_a=2, d_b=2)
        cfg = DiagnosticConfig(
            n_classes=2, seed=0, hidden_dim=16, epochs=2, lr=1e-3, weight_decay=1e-3,
            capacity_tol=0.05, residual_rank=4, record_history=True, return_model_states=True,
            run_emap=False, run_cc=False, run_gc=False, confirmation_authorized=True,
        )
        res1, arr1 = run_diagnostic(base, cfg)
        # Mutate development/confirmation features and labels; source_train/select/assess unchanged.
        mut = copy.deepcopy(base)
        for role in ("development_assess", "confirmation_assess"):
            idx = mut.role_indices(role)
            mut.modality_a[idx] = mut.modality_a[idx] + 7.0
            mut.modality_b[idx] = mut.modality_b[idx] - 5.0
            mut.target[idx] = 1 - mut.target[idx]
        res2, arr2 = run_diagnostic(mut, cfg)
        self.assertEqual(res1["selected_uni"], res2["selected_uni"])
        self.assertEqual(res1["selected_add"], res2["selected_add"])
        self.assertEqual(res1["normalization_stats_sha256"], res2["normalization_stats_sha256"])
        self.assertEqual(res1["param_counts"], res2["param_counts"])
        for role in ("source_select", "source_assess"):
            for model in adapter.APPROVED_MODELS:
                np.testing.assert_array_equal(arr1[f"pred__{role}__{model}"], arr2[f"pred__{role}__{model}"])
        self.assertTrue(np.any(arr1["pred__development_assess__int_erm"] != arr2["pred__development_assess__int_erm"]))
        # Changing model capacity config is supported without changing role support.
        cfg_small = DiagnosticConfig(
            n_classes=2, seed=0, hidden_dim=32, epochs=1, lr=1e-3, weight_decay=1e-3,
            capacity_tol=0.05, residual_rank=2, record_history=True, return_model_states=False,
            run_emap=False, run_cc=False, run_gc=False, confirmation_authorized=True,
        )
        res_small, _ = run_diagnostic(base, cfg_small)
        self.assertEqual(res_small["role_counts"], res1["role_counts"])
        self.assertNotEqual(res_small["capacity"]["int_erm"]["param_count"], res1["capacity"]["int_erm"]["param_count"])


class TestA1PIndependentReplayFailClosed(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ctx = replay.load_replay_context(replay.PRIVATE_ROOT_DEFAULT)
        cls.res = copy.deepcopy(cls.ctx["results"])
        cls.npz = {k: np.array(v, copy=True) for k, v in cls.ctx["npz"].items()}
        cls.key = next(iter(cls.ctx["results"]["records"].keys()))

    def _verify(self, res, npz):
        return replay.verify_and_replay(res, npz, self.ctx)

    def _verify_with_selection_state(self, res, npz):
        ctx = dict(self.ctx)
        ctx["states"] = dict(self.ctx["states"])
        st = dict(self.ctx["states"][self.key])
        st["selected_add"] = res["records"][self.key]["result"]["selected_add"]
        st["selected_uni"] = res["records"][self.key]["result"]["selected_uni"]
        ctx["states"][self.key] = st
        return replay.verify_and_replay(res, npz, ctx)

    def _fixed(self, res, npz):
        r = copy.deepcopy(res)
        r["npz_manifest_sha256"] = replay.npz_manifest_sha256(npz)
        return r

    def test_clean_replay_passes_and_public_receipts_exist(self) -> None:
        out = self._verify(self.res, self.npz)
        self.assertEqual(out["status"], "VERIFIED")
        self.assertTrue(out["all_gates_passed"])
        self.assertGreater(out["n_value_checks_core"], 0)
        self.assertGreater(out["n_value_checks_provenance"], 0)
        self.assertLessEqual(out["max_abs_diff_core"], out["tolerance_core"])
        self.assertLessEqual(out["max_abs_diff_provenance"], out["tolerance_provenance"])
        # Public synthetic receipt exists, controls S1-S8 pass, and contains no raw keys.
        pub = json.loads ((Path(replay.WORKTREE) / "acmmm/paper_a/receipts/A1P_SYNTHETIC_RECEIPT.json").read_text())
        self.assertTrue(pub["all_controls_S1_S8_passed"])
        self.assertNotIn("npz", json.dumps(pub).lower().split("control_evaluations")[0])
        self.assertEqual(pub["n_records"], 11)

    def test_incorrect_nll_metric_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        bad["records"][self.key]["result"]["metrics_raw"]["source_select"]["int_erm"]["nll_unclipped_group_macro"] += 0.1
        with self.assertRaisesRegex(ValueError, "Value mismatch .*metrics_raw"):
            self._verify(bad, self.npz)

    def test_role_group_leakage_fails_closed(self) -> None:
        bad_npz = {k: np.array(v, copy=True) for k, v in self.npz.items()}
        role_key = f"{self.key}__meta__split_role"
        group_key = f"{self.key}__meta__group_id"
        sid_key = f"{self.key}__meta__sample_id"
        # Move one source_train row into development_assess while retaining its group.
        tr_pos = int(np.where(bad_npz[role_key] == "source_train")[0][0])
        bad_npz[role_key][tr_pos] = "development_assess"
        bad = self._fixed(self.res, bad_npz)
        with self.assertRaisesRegex(ValueError, "Role/group leakage"):
            self._verify(bad, bad_npz)

    def test_assessment_informed_selection_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        bad["records"][self.key]["result"]["selected_add"] = (
            "add_joint" if bad["records"][self.key]["result"]["selected_add"] != "add_joint" else "add_cap"
        )
        with self.assertRaisesRegex(ValueError, "Comparator selection mismatch"):
            self._verify_with_selection_state(bad, self.npz)

    def test_invalid_donor_permutation_fails_closed(self) -> None:
        bad_npz = {k: np.array(v, copy=True) for k, v in self.npz.items()}
        dk = f"{self.key}__donor__source_assess__cc"
        arr = bad_npz[dk].copy()
        role = bad_npz[f"{self.key}__meta__split_role"]
        sa_idx = np.where(role == "source_assess")[0]
        outside = np.where(role != "source_assess")[0][0]
        arr[sa_idx[0]], arr[outside] = arr[outside], arr[sa_idx[0]]
        bad_npz[dk] = arr
        bad = self._fixed(self.res, bad_npz)
        with self.assertRaisesRegex(ValueError, "Invalid donor permutation"):
            self._verify(bad, bad_npz)

    def test_identity_only_intervention_fails_closed(self) -> None:
        bad_npz = {k: np.array(v, copy=True) for k, v in self.npz.items()}
        dk = f"{self.key}__donor__source_assess__cc"
        n = len(bad_npz[dk])
        bad_npz[dk] = np.arange(n, dtype=np.int64)
        bad = self._fixed(self.res, bad_npz)
        meta = bad["records"][self.key]["result"]["interventions"]["source_assess__cc"]
        meta["changed_pair_count"] = 0
        meta["changed_pair_fraction"] = 0.0
        meta["fixed_pair_count"] = meta["n_total"]
        meta["donor_sha256"] = replay.sha256_bytes(np.ascontiguousarray(bad_npz[dk], dtype=np.int64).tobytes())
        with self.assertRaisesRegex(ValueError, "Identity-only donor intervention"):
            self._verify(bad, bad_npz)

    def test_nonfinite_logits_fail_closed(self) -> None:
        bad_npz = {k: np.array(v, copy=True) for k, v in self.npz.items()}
        pk = f"{self.key}__pred__source_assess__int_erm"
        arr = bad_npz[pk].copy()
        arr[0, 0] = np.nan
        bad_npz[pk] = arr
        bad = self._fixed(self.res, bad_npz)
        with self.assertRaisesRegex(ValueError, "Non-finite learned logits"):
            self._verify(bad, bad_npz)

    def test_incorrect_emap_subset_identity_fails_closed(self) -> None:
        bad_npz = {k: np.array(v, copy=True) for k, v in self.npz.items()}
        sk = f"{self.key}__emap__source_assess__subset_idx"
        arr = bad_npz[sk].copy()
        if len(arr) >= 2:
            arr[0], arr[1] = arr[1], arr[0]
        bad_npz[sk] = arr
        bad = self._fixed(self.res, bad_npz)
        with self.assertRaisesRegex(ValueError, "EMAP subset identity mismatch"):
            self._verify(bad, bad_npz)

    def test_incorrect_comparator_selection_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        bad["records"][self.key]["result"]["selected_uni"] = (
            "unimodal_b" if bad["records"][self.key]["result"]["selected_uni"] != "unimodal_b" else "unimodal_a"
        )
        with self.assertRaisesRegex(ValueError, "Comparator selection mismatch"):
            self._verify_with_selection_state(bad, self.npz)

    def test_corrupted_replay_receipts_fail_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        bad["npz_manifest_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "NPZ artifact manifest checksum mismatch"):
            self._verify(bad, self.npz)
        bad = copy.deepcopy(self.res)
        bad["contract_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "Contract SHA mismatch/corrupted receipt"):
            self._verify(bad, self.npz)
        bad = copy.deepcopy(self.res)
        first_src = next(iter(bad["source_files_sha256"].keys()))
        bad["source_files_sha256"][first_src] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Source file hash mismatch in receipt"):
            self._verify(bad, self.npz)
        bad = copy.deepcopy(self.res)
        bad["records"][self.key]["result"]["state_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Model state file hash mismatch"):
            self._verify(bad, self.npz)

    def test_no_production_imports_in_replay(self) -> None:
        src_path = Path(replay.__file__)
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        forbidden = ("acmmm", "adapter", "models_v3p", "models_v2", "interventions", "til1p_hac_assessment")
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
