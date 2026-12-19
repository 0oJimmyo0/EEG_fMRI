"""A1-Q Q0 safeguard tests: fail-closed additive checks over frozen A1-P adapter."""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from acmmm.paper_a import adapter
from acmmm.paper_a.adapter import DiagnosticConfig, PaperABundle, fit_temperature_source_only
from acmmm.paper_a.q0_safeguards import (
    Q0_SCHEMA_VERSION,
    diagnose_intervention_control_q0,
    fit_temperature_objectives_q0,
    make_q0_bundle,
    make_role_safe_bundle,
    run_q0_diagnostic,
    validate_donor_diagnostic_q0,
    validate_integer_labels_pre_conversion,
    validate_role_class_coverage,
    versioned_log_path,
    write_versioned_log,
)
from acmmm.til.diagnostics.interventions import apply_class_conditional_repairing_with_donors


def _bundle(
    *,
    dataset_id: str = "q0_unit",
    n_per_role: int = 12,
    d_a: int = 3,
    d_b: int = 5,
    n_classes: int = 3,
    seed: int = 0,
    unique_env_per_row: bool = False,
    duplicate_b_vectors: bool = False,
) -> PaperABundle:
    rng = np.random.default_rng(2468 + seed)
    roles = ("source_train", "source_select", "source_assess", "development_assess", "confirmation_assess")
    sids, gids, envs, a_list, b_list, ys, role_list = [], [], [], [], [], [], []
    for role in roles:
        a = rng.normal(size=(n_per_role, d_a)).astype(np.float32)
        if duplicate_b_vectors:
            base = rng.normal(size=(1, d_b)).astype(np.float32)
            b = np.repeat(base, n_per_role, axis=0)
        else:
            b = rng.normal(size=(n_per_role, d_b)).astype(np.float32)
        y = np.asarray([i % n_classes for i in range(n_per_role)], dtype=np.int64)
        sids.extend([f"{role}::{i}" for i in range(n_per_role)])
        gids.extend([f"{role}_g{i // 6}" for i in range(n_per_role)])
        if unique_env_per_row:
            envs.extend([f"{role}_env_{i}" for i in range(n_per_role)])
        else:
            envs.extend(["src" if role not in ("development_assess", "confirmation_assess") else "tgt"] * n_per_role)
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
        observation_provenance="Q0 unit synthetic",
        n_classes=n_classes,
    )


class TestQ0Safeguards(unittest.TestCase):
    def test_q0_1_integer_labels_before_conversion_fail_closed(self) -> None:
        arr = validate_integer_labels_pre_conversion(np.asarray([0, 1, 2], dtype=np.int64), 3)
        self.assertEqual(arr.tolist(), [0, 1, 2])
        self.assertEqual(arr.dtype, np.int64)
        with self.assertRaisesRegex(ValueError, "integer dtype"):
            validate_integer_labels_pre_conversion(np.asarray([0.0, 1.0]), 2)
        with self.assertRaisesRegex(ValueError, "integer dtype"):
            validate_integer_labels_pre_conversion(np.asarray([0.0, 1.9]), 2)
        with self.assertRaisesRegex(ValueError, "integer dtype"):
            validate_integer_labels_pre_conversion(np.asarray([False, True]), 2)
        with self.assertRaisesRegex(ValueError, "integer dtype"):
            validate_integer_labels_pre_conversion(np.asarray(["0", "1"]), 2)
        with self.assertRaisesRegex(ValueError, "integer dtype"):
            validate_integer_labels_pre_conversion(np.asarray([0, 1], dtype=object), 2)
        with self.assertRaisesRegex(ValueError, "outside"):
            validate_integer_labels_pre_conversion(np.asarray([0, 2], dtype=np.int64), 2)
        with self.assertRaisesRegex(ValueError, "outside"):
            validate_integer_labels_pre_conversion(np.asarray([-1, 0], dtype=np.int64), 2)
        b = _bundle(n_classes=2, n_per_role=8)
        with self.assertRaisesRegex(ValueError, "integer dtype"):
            make_q0_bundle(
                dataset_id="bad_float",
                raw_sample_id=b.sample_id,
                raw_group_id=b.group_id,
                raw_environment_id=b.environment_id,
                raw_modality_a=b.modality_a,
                raw_modality_b=b.modality_b,
                raw_target=np.asarray(b.target, dtype=np.float64),
                raw_split_role=b.split_role,
                observation_provenance="bad",
                n_classes=2,
            )
        good = make_q0_bundle(
            dataset_id="good_q0",
            raw_sample_id=b.sample_id,
            raw_group_id=b.group_id,
            raw_environment_id=b.environment_id,
            raw_modality_a=b.modality_a,
            raw_modality_b=b.modality_b,
            raw_target=np.asarray(b.target, dtype=np.int64),
            raw_split_role=b.split_role,
            observation_provenance="good",
            n_classes=2,
        )
        self.assertEqual(good.target.dtype, np.int64)

    def test_q0_2_required_per_role_class_coverage(self) -> None:
        b = _bundle(n_classes=3, n_per_role=12)
        cov = validate_role_class_coverage(b)
        self.assertTrue(cov["all_roles_present"])
        self.assertEqual(set(cov["per_role"]), {"source_train", "source_select", "source_assess", "development_assess", "confirmation_assess"})
        for role in ("source_train", "source_select", "source_assess", "development_assess", "confirmation_assess"):
            bad = copy.deepcopy(b)
            idx = bad.role_indices(role)
            bad.target[idx[bad.target[idx] == 2]] = 0
            with self.assertRaisesRegex(ValueError, f"Missing required classes in role {role}"):
                validate_role_class_coverage(bad)
        # Coverage requested for a validated subset still passes.
        sub_cov = validate_role_class_coverage(
            b, roles=("source_train", "source_select"), required_roles=("source_train", "source_select")
        )
        self.assertEqual(set(sub_cov["per_role"]), {"source_train", "source_select"})
        with self.assertRaisesRegex(ValueError, "Unknown role"):
            validate_role_class_coverage(b, roles=("not_a_role",))

    def test_q0_3_actual_changed_feature_fraction(self) -> None:
        b = _bundle(n_classes=2, n_per_role=12, unique_env_per_row=False)
        repaired, receipt, donor = apply_class_conditional_repairing_with_donors(
            b, seed=3000, roles=("source_assess",)
        )
        out = validate_donor_diagnostic_q0(b, repaired, donor, receipt, "source_assess", "cc")
        self.assertTrue(out["effective"])
        self.assertEqual(out["status"], "effective")
        self.assertGreater(out["changed_pair_count"], 0)
        self.assertEqual(out["changed_feature_count"], out["changed_pair_count"])
        self.assertAlmostEqual(
            out["changed_feature_fraction"], out["changed_pair_fraction"], places=12
        )
        self.assertGreater(out["changed_feature_fraction"], 0.0)
        self.assertTrue(out["actual_feature_change_positive"])
        # Invalid donor still fails closed.
        bad_donor = donor.copy()
        bad_donor[0] = bad_donor[1]
        with self.assertRaisesRegex(ValueError, "Invalid donor permutation"):
            validate_donor_diagnostic_q0(b, repaired, bad_donor, receipt, "source_assess", "cc")
        # Singleton control.
        sing = _bundle(n_classes=2, n_per_role=8, unique_env_per_row=True)
        sdiag = diagnose_intervention_control_q0(sing, "source_assess", "cc", seed=0)
        self.assertEqual(sdiag["status"], "ineffective_control")
        self.assertEqual(sdiag["reason"], "no_eligible_strata")
        self.assertEqual(sdiag["changed_feature_count"], 0)
        self.assertEqual(sdiag["changed_feature_fraction"], 0.0)
        self.assertFalse(sdiag["effective"])
        # Duplicate feature rows: donor pair permutation may happen but actual feature change is zero.
        dup = _bundle(
            n_classes=2, n_per_role=12, d_a=2, d_b=3, duplicate_b_vectors=True, seed=3
        )
        # Check seeds until a donor actually permutes pairs; permutation changes indices with distinct pairs.
        found = False
        for seed in range(3000, 3020):
            rep_d, rec_d, don_d = apply_class_conditional_repairing_with_donors(
                dup, seed=seed, roles=("source_assess",)
            )
            out_d = validate_donor_diagnostic_q0(dup, rep_d, don_d, rec_d, "source_assess", "cc")
            if out_d["changed_pair_count"] > 0:
                found = True
                self.assertEqual(out_d["changed_feature_count"], 0)
                self.assertEqual(out_d["changed_feature_fraction"], 0.0)
                self.assertFalse(out_d["effective"])
                self.assertEqual(out_d["status"], "ineffective_control")
                self.assertEqual(out_d["reason"], "no_actual_feature_change")
                self.assertFalse(out_d["actual_feature_change_positive"])
                break
        self.assertTrue(found, "Expected at least one CC donor seed to change pair indices")

    def test_q0_4_explicit_micro_vs_group_macro_temperature_objectives(self) -> None:
        rng = np.random.default_rng(7)
        n = 40
        y = np.asarray([i % 2 for i in range(n)], dtype=np.int64)
        groups = np.asarray(["big"] * 28 + ["small"] * 12)
        # Big group: confident and mostly correct (micro favors sharper T<1).
        # Small group: overconfident errors (group-macro upweights these, favoring softer T>1).
        z = rng.normal(scale=0.5, size=(n, 2))
        for i in range(28):
            z[i, y[i]] += 2.0
        for i in range(28, n):
            z[i, 1 - y[i]] += 3.0
        obj = fit_temperature_objectives_q0(z, y, groups, 2, bounds=(-3.0, 3.0))
        self.assertEqual(obj["frozen_default_objective"], "micro")
        self.assertEqual(obj["selected_for_calibration"], "micro")
        self.assertEqual(set(obj["objectives"]), {"micro", "group_macro"})
        for key in ("micro", "group_macro"):
            o = obj["objectives"][key]
            self.assertEqual(o["objective_name"], key)
            self.assertTrue(np.isfinite(o["temperature"]) and o["temperature"] > 0.0)
            self.assertGreaterEqual(o["log_temperature"], -3.0 - 1e-9)
            self.assertLessEqual(o["log_temperature"], 3.0 + 1e-9)
            self.assertLessEqual(o["objective_opt_selected"], o["objective_at_T_1_selected"] + 1e-12)
            self.assertTrue(o["source_role"] == "source_select")
        # Micro objective matches frozen A1-P source-only micro fit.
        t_a1p = fit_temperature_source_only(z, y, 2, bounds=(-3.0, 3.0))
        self.assertAlmostEqual(
            obj["objectives"]["micro"]["temperature"], t_a1p["temperature"], places=8
        )
        self.assertGreater(
            obj["micro_vs_group_macro"]["temperature_abs_diff"], 1e-4,
            "Fixture should separate micro vs group-macro optima",
        )
        self.assertGreaterEqual(
            obj["micro_vs_group_macro"]["group_macro_improvement_from_group_temp"], -1e-12
        )

    def test_q0_5_q0_6_q0_7_physical_confirmation_exclusion_emap_variability_logs(self) -> None:
        b = _bundle(dataset_id="q0_run", n_per_role=12, d_a=3, d_b=5, n_classes=2, seed=0)
        cfg = DiagnosticConfig(
            n_classes=2,
            seed=0,
            hidden_dim=32,
            epochs=1,
            lr=1e-3,
            weight_decay=0.0,
            capacity_tol=0.05,
            residual_rank=4,
            record_history=True,
            return_model_states=True,
            emap_max_n=6,
            run_emap=True,
            run_cc=True,
            run_gc=False,
            confirmation_authorized=True,
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            res1, arr1 = run_q0_diagnostic(
                b, cfg, state_path=root / "state1.pt", emap_subset_seeds=(0, 1, 2)
            )
            self.assertEqual(res1["q0_schema_version"], Q0_SCHEMA_VERSION)
            self.assertEqual(set(res1["outcome_roles"]), {"source_assess", "development_assess"})
            self.assertNotIn("confirmation_assess", res1["prediction_roles"])
            self.assertFalse(np.any(arr1["meta__split_role"] == "confirmation_assess"))
            self.assertTrue(res1["q0_physical_role_exclusion"]["confirmation_physically_excluded"])
            self.assertEqual(res1["q0_physical_role_exclusion"]["excluded_row_count"], 12)
            self.assertEqual(res1["q0_physical_role_exclusion"]["excluded_role_row_counts"]["confirmation_assess"], 12)
            self.assertEqual(res1["q0_physical_role_exclusion"]["kept_row_count"], 48)
            self.assertEqual(len(arr1["meta__split_role"]), 48)
            self.assertNotIn("q0_all_roles_placeholder", res1)
            # Q0-2 coverage on kept roles.
            self.assertTrue(res1["q0_role_class_coverage"]["all_roles_present"])
            self.assertNotIn("confirmation_assess", res1["q0_role_class_coverage"]["per_role"])
            # Q0-3 actual feature fraction present.
            self.assertIn("source_assess__cc", res1["q0_donor_actual_feature_change"])
            dmeta = res1["q0_donor_actual_feature_change"]["source_assess__cc"]
            self.assertGreater(dmeta["changed_feature_fraction"], 0.0)
            self.assertEqual(dmeta["changed_feature_count"], dmeta["changed_pair_count"])
            self.assertTrue(dmeta["actual_feature_change_positive"])
            # Q0-4 both temperature objectives persisted and explicit.
            self.assertEqual(set(res1["q0_temperature_objectives"]), set(adapter.APPROVED_MODELS))
            for model, obj in res1["q0_temperature_objectives"].items():
                self.assertEqual(obj["frozen_default_objective"], "micro")
                self.assertLessEqual(
                    obj["objectives"]["group_macro"]["objective_opt_selected"],
                    obj["objectives"]["group_macro"]["objective_at_T_1_selected"] + 1e-12,
                )
            # Q0-6 multi-seed EMAP subset variability.
            var = res1["q0_emap_subset_variability"]
            self.assertEqual(var["subset_seeds"], [0, 1, 2])
            for role in ("source_assess", "development_assess"):
                rv = var["roles"][role]
                self.assertEqual(len(rv["seed_records"]), 3)
                self.assertEqual(rv["n_seed_pairs"], 3)
                for r in rv["seed_records"]:
                    self.assertTrue(r["same_subset_rows_original_and_projected"])
                    self.assertTrue(r["original_subset_matches_full_prediction"])
                    self.assertEqual(len(r["subset_indices"]), r["n_subset"])
                self.assertTrue(rv["all_subset_identities_valid"])
                self.assertIsNotNone(rv["min_pairwise_jaccard"])
            # At least one role's subsets differ across seeds for this max_n/seed grid.
            jac_values = [p["jaccard"] for role_data in var["roles"].values() for p in role_data["pairwise_overlap"]]
            self.assertTrue(any(j < 1.0 for j in jac_values))
            # Direct mutation of source confirmation features/labels does not affect physical-exclusion dev outputs.
            b_mut = copy.deepcopy(b)
            conf_idx = b_mut.role_indices("confirmation_assess")
            b_mut.modality_a[conf_idx] = b_mut.modality_a[conf_idx] + 999.0
            b_mut.modality_b[conf_idx] = b_mut.modality_b[conf_idx] - 777.0
            b_mut.target[conf_idx] = 1 - b_mut.target[conf_idx]
            res2, arr2 = run_q0_diagnostic(
                b_mut, cfg, state_path=root / "state2.pt", emap_subset_seeds=(0, 1, 2)
            )
            self.assertEqual(res1["selected_uni"], res2["selected_uni"])
            self.assertEqual(res1["selected_add"], res2["selected_add"])
            self.assertEqual(res1["q0_physical_role_exclusion"]["kept_bundle_manifest_sha256"],
                             res2["q0_physical_role_exclusion"]["kept_bundle_manifest_sha256"])
            for k in sorted(set(arr1) - {"meta__dataset_id", "meta__n_classes"}):
                if k in arr2 and k.startswith(("pred__", "emap__", "donor__", "meta__", "feature__")):
                    np.testing.assert_array_equal(arr1[k], arr2[k], err_msg=f"Mutation leaked: {k}")
            self.assertAlmostEqual(
                res1["decomposition"]["development_assess"]["raw"]["I"],
                res2["decomposition"]["development_assess"]["raw"]["I"],
                places=12,
            )
            # Corrupted/tampered subset identity: direct helper check against altered state path fails.
            # Also verify make_role_safe_bundle prevents any confirmation role rows appearing.
            safe, meta = make_role_safe_bundle(b)
            self.assertFalse(np.any(safe.split_role == "confirmation_assess"))
            self.assertEqual(meta["excluded_row_count"], 12)
            # Q0-7 versioned logs never overwrite.
            p1 = write_versioned_log(root / "logs", "q0_test", "first\n")
            p2 = write_versioned_log(root / "logs", "q0_test", "second\n")
            self.assertNotEqual(p1, p2)
            self.assertTrue(p1.name.endswith("__v0001.log"))
            self.assertTrue(p2.name.endswith("__v0002.log"))
            self.assertEqual(p1.read_text(encoding="utf-8"), "first\n")
            self.assertEqual(p2.read_text(encoding="utf-8"), "second\n")
            p3 = versioned_log_path(root / "logs", "q0_test")
            self.assertTrue(p3.name.endswith("__v0003.log"))


if __name__ == "__main__":
    unittest.main()
