#!/usr/bin/env python3
"""Synthetic/contract tests for P6-B1 production implementation (public-safe)."""
from __future__ import annotations

import hashlib
import inspect
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

import p6b1_common as common
import p6b1_fitting as fit

HERE = Path(__file__).resolve().parent


class TestFrozenBindingsAndManifest(unittest.TestCase):
    def test_public_config_and_preserved_hashes(self):
        cfg = common.verify_public_config()
        self.assertEqual(common.sha256_file(common.CONFIG_PATH), common.P6B1_CONFIG_SHA256)
        self.assertEqual(common.sha256_file(common.P6B0A_CONFIG_PATH), common.P6B0A_CONFIG_SHA256)
        self.assertEqual(common.sha256_file(common.P6B0A_LEDGER_PATH), common.P6B0A_LEDGER_SHA256)
        self.assertEqual(common.sha256_file(common.P6B0_CONFIG_PATH), common.P6B0_CONFIG_SHA256)
        self.assertEqual(common.sha256_file(common.MANIFEST_PATH), common.MANIFEST_SHA256)
        self.assertEqual(cfg["smoke_predeclaration"]["allocation_id"], "u1-d00-B360-N3")
        self.assertFalse(cfg["authorization"]["full_scientific_p6b1_execution_authorized"])
        self.assertFalse(cfg["authorization"]["p6_c_p6_d_p7_authorized"])
        self.assertEqual(cfg["authorization"]["resource_caps"]["cpu_core_hours"], 24.0)
        self.assertEqual(cfg["authorization"]["resource_caps"]["gpu_hours_a6000"], 6.0)
        self.assertEqual(cfg["authorization"]["resource_caps"]["peak_private_storage_bytes"], 40000000000)

    def test_manifest_predeclared_allocation_and_matrix(self):
        manifest = common.load_manifest()
        alloc = common.allocation_by_id(manifest, "u1-d00-B360-N3")
        self.assertEqual(alloc["universe"], 1)
        self.assertEqual(alloc["draw"], 0)
        self.assertEqual(alloc["budget"], 360)
        self.assertEqual(alloc["n_participants"], 3)
        self.assertEqual(alloc["sorted_slots"], [3, 6, 8])
        self.assertEqual(alloc["total_frames"], 360)
        self.assertEqual(alloc["inner_fit_frames"], 240)
        self.assertEqual(alloc["inner_validation_frames"], 120)
        inner = manifest["inner_partitions"][alloc["inner_partition_key"]]
        self.assertEqual(inner["sorted_slots"], [3, 6, 8])
        self.assertEqual(len(inner["folds"]), 3)
        for fold in inner["folds"]:
            self.assertEqual(len(fold["validation_slots"]), 1)
            self.assertEqual(len(fold["fit_slots"]), 2)
            self.assertTrue(set(fold["fit_slots"]).isdisjoint(fold["validation_slots"]))
        counts = fit.enumerate_full_matrix()
        self.assertEqual(counts["base_outer_fits"], 17280)
        self.assertEqual(counts["base_inner_partitions"], 29808)
        self.assertEqual(counts["base_ridge_solves_or_equivalent"], 404784)
        self.assertEqual(counts["bridge_outer_fits"], 3456)
        self.assertEqual(counts["bridge_inner_partitions"], 5184)
        self.assertEqual(counts["bridge_ridge_solves_or_equivalent"], 70848)
        self.assertEqual(counts["bridge_inclusive_outer_fits"], 20736)
        self.assertEqual(counts["bridge_inclusive_inner_partitions"], 34992)
        self.assertEqual(counts["bridge_inclusive_ridge_solves_or_equivalent"], 475632)

    def test_public_safety_sanitizer(self):
        safe = "public summary with aggregate counts only"
        common.assert_public_safe_text(safe)
        with self.assertRaises(common.P6B1Error):
            common.assert_public_safe_text("/" + "panfs/" + "somewhere")
        with self.assertRaises(common.P6B1Error):
            common.assert_public_safe_text("sub" + "-01 scan record")
        with self.assertRaises(common.P6B1Error):
            common.assert_public_safe_text(".work/" + "runs/private")


class TestRidgeSvdAndFixedDf(unittest.TestCase):
    def test_svd_reuse_path_matches_sklearn_all_alphas(self):
        rng = np.random.default_rng(101)
        n, d = 150, 40
        X = rng.normal(size=(n, d))
        X[:, 0] = 2.0  # zero-variance column
        X[:, 1] = X[:, 2]  # collinear columns
        Y = rng.normal(size=(n, 5))
        state = fit.prepare_design_state(X, Y)
        scaler = StandardScaler().fit(X)
        Xs = scaler.transform(X)
        self.assertLessEqual(np.max(np.abs(state["feature_mean"] - scaler.mean_)), 1e-12)
        self.assertLessEqual(np.max(np.abs(state["feature_scale"] - scaler.scale_)), 1e-12)
        Xtest = rng.normal(size=(30, d))
        for alpha in (1e-7, 1e-3, 1.0, 1e3, 1e5):
            params = fit.ridge_params(state, alpha * n)
            pred = fit.predict_params(state, params, Xtest)
            sk = Ridge(alpha=alpha * n, fit_intercept=True, solver="svd").fit(Xs, Y)
            pred_sk = sk.predict(scaler.transform(Xtest))
            self.assertLessEqual(float(np.max(np.abs(params["coef"] - sk.coef_.T))), 1e-10)
            self.assertLessEqual(float(np.max(np.abs(params["intercept"] - sk.intercept_))), 1e-10)
            self.assertLessEqual(float(np.max(np.abs(pred - pred_sk))), 1e-9)
        with self.assertRaises(common.P6B1Error):
            fit.ridge_params(state, 0.0)

    def test_fixed_df_bisection_accuracy_and_failures(self):
        rng = np.random.default_rng(102)
        for n, d in ((240, 64), (360, 120)):
            X = rng.normal(size=(n, d))
            X[:, 0] = 1.0
            X[:, 1] = X[:, 2]
            Y = rng.normal(size=(n, 2))
            state = fit.prepare_design_state(X, Y)
            for target in (0.01 * n, 0.02 * n, min(1.0, 0.5 * n)):
                sol = fit.solve_alpha_actual_for_df(state["singular_values"], target)
                self.assertLessEqual(abs(sol["achieved_df"] - target) / target, 1e-8)
                self.assertGreater(sol["alpha_actual"], 0.0)
                self.assertTrue(np.isfinite(sol["alpha_actual"]))
            mapping = fit.fixed_df_mapping(state, 0.01)
            self.assertEqual(mapping["target_df"], 0.01 * n)
            self.assertLessEqual(mapping["target_rel_error"], 1e-6)
            self.assertAlmostEqual(mapping["alpha_normalized"], mapping["alpha_actual"] / n, places=15)
            with self.assertRaises(common.P6B1Error):
                fit.solve_alpha_actual_for_df(state["singular_values"], 0.0)
            with self.assertRaises(common.P6B1Error):
                fit.solve_alpha_actual_for_df(state["singular_values"], float(state["rank"]))
        # extreme singular-spectrum stress
        s = np.logspace(8, -16, 200)
        sol = fit.solve_alpha_actual_for_df(s, 1e-6 * 200)
        self.assertTrue(np.isfinite(sol["alpha_actual"]) and sol["alpha_actual"] > 0)
        self.assertLessEqual(sol["target_rel_error"], 1e-6)


class TestPCATrainOnlyAndNestedSelection(unittest.TestCase):
    def test_pca_train_only_parity_and_rank_cap(self):
        rng = np.random.default_rng(103)
        X = rng.normal(size=(240, 90))
        Y = rng.normal(size=(240, 4))
        Xeval = rng.normal(size=(40, 90))
        state = fit.prepare_design_state(X, Y, pca_rank=64)
        scaler = StandardScaler().fit(X)
        Z = scaler.transform(X)
        pca = PCA(n_components=64, svd_solver="full").fit(Z)
        self.assertEqual(state["pca"]["components"].shape, (64, 90))
        self.assertLessEqual(np.max(np.abs(state["pca"]["explained_variance_ratio"] - pca.explained_variance_ratio_)), 1e-10)
        params = fit.ridge_params(state, 10.0 * len(X))
        pred = fit.predict_params(state, params, Xeval)
        sk = Ridge(alpha=10.0 * len(X), fit_intercept=True, solver="svd").fit(pca.transform(Z), Y)
        pred_sk = sk.predict(pca.transform(scaler.transform(Xeval)))
        self.assertLessEqual(float(np.max(np.abs(pred - pred_sk))), 1e-5)
        # train-only: transforming/perturbing eval data cannot change fitted state
        before = {k: np.asarray(state["pca"][k]).copy() for k in ("components", "explained_variance_ratio", "pca_mean")}
        _ = fit.transform_design(state, Xeval)
        _ = fit.transform_design(state, Xeval + 0.5)
        for k, v in before.items():
            self.assertTrue(np.array_equal(state["pca"][k], v))
        with self.assertRaises(common.P6B1Error):
            fit.prepare_design_state(X, Y, pca_rank=240)
        with self.assertRaises(common.P6B1Error):
            fit.prepare_design_state(X, Y, pca_rank=0)

    def _synthetic_segments(self, seed=104):
        rng = np.random.default_rng(seed)
        segs = {}
        for slot in (3, 6, 8):
            x = rng.normal(size=(120, 80))
            y = rng.normal(size=(120, 64))
            segs[slot] = {"alias": f"smoke_{slot}", "x": x, "y": y, "length": 120}
        folds = [
            {"inner_fold": 0, "validation_slots": [6], "fit_slots": [3, 8]},
            {"inner_fold": 1, "validation_slots": [3], "fit_slots": [6, 8]},
            {"inner_fold": 2, "validation_slots": [8], "fit_slots": [3, 6]},
        ]
        return segs, folds

    def test_inner_selection_shapes_tie_rule_and_arms(self):
        segs, folds = self._synthetic_segments()
        res = fit.inner_selection(segs, folds, alpha_grid=common.ALPHA_GRID_EXTENDED, budget=360, pca_rank=None)
        self.assertEqual(res["inner_folds"][0]["fit_frames"], 240)
        self.assertEqual(res["inner_folds"][0]["validation_frames"], 120)
        self.assertIn(res["selected_alpha_normalized"], common.ALPHA_GRID_EXTENDED)
        self.assertEqual(sorted(res["alpha_curve_by_string"]), sorted(str(a) for a in common.ALPHA_GRID_EXTENDED))
        self.assertEqual(res["tie_rule"], "exact floating-point equality selects lowest numeric normalized alpha")
        # zero-feature design yields identical predictions/scores across alphas -> lowest alpha selected
        segs_zero = {s: {"alias": f"s{s}", "x": np.zeros_like(v["x"]), "y": v["y"], "length": 120} for s, v in segs.items()}
        rz = fit.inner_selection(segs_zero, folds, alpha_grid=common.ALPHA_GRID_EXTENDED, budget=360)
        self.assertEqual(rz["selected_alpha_normalized"], common.ALPHA_GRID_EXTENDED[0])
        # Arm H restricts to historical 11 points
        rh = fit.arm_h_selection_from_arm_a(res)
        curve = {float(k): v for k, v in res["alpha_curve_by_string"].items()}
        self.assertEqual(rh["selected_alpha_normalized"], min(common.ALPHA_GRID_HISTORICAL, key=lambda a: (curve[a], a)))
        self.assertTrue(rh["reuses_arm_a_inner_curves"] and rh["no_new_inner_fits"])
        self.assertEqual(len(rh["alpha_curve_by_string"]), 11)
        # outer refits and PCA
        outer = fit.fit_outer(segs, alpha_normalized=res["selected_alpha_normalized"])
        self.assertEqual(outer["n_fit_rows"], 360)
        self.assertEqual(outer["params"]["coef"].shape, (80, 64))
        self.assertEqual(outer["params"]["intercept"].shape, (64,))
        outer_c = fit.fit_outer_fixed_df(segs, rho=0.01)
        self.assertAlmostEqual(outer_c["mapping"]["target_df"], 3.6, places=12)
        self.assertLessEqual(outer_c["mapping"]["target_rel_error"], 1e-6)
        outer_p = fit.fit_outer(segs, alpha_normalized=res["selected_alpha_normalized"], pca_rank=64)
        self.assertEqual(outer_p["params"]["coef"].shape, (64, 64))
        # no reference variance argument in fitting functions
        for fn in (fit.inner_selection, fit.fit_outer, fit.fit_outer_fixed_df, fit.prepare_design_state):
            self.assertFalse(any("reference" in p.lower() or p.lower() == "var" for p in inspect.signature(fn).parameters))

    def test_common_reference_variance_and_isolated_metrics(self):
        rng = np.random.default_rng(105)
        targets = {f"scan{i}": rng.normal(loc=1.0, scale=2.0, size=(501, 64)) for i in range(11)}
        ref = fit.common_reference_variance_from_targets(targets)
        joined = np.concatenate([targets[k] for k in sorted(targets)], axis=0)
        self.assertLessEqual(float(np.max(np.abs(ref["variance"] - joined.var(axis=0, ddof=0)))), 1e-14)
        self.assertTrue(ref["summary"]["evaluator_only"])
        self.assertFalse(ref["summary"]["used_for_fitting_or_selection"])
        self.assertEqual(ref["summary"]["scan_count"], 11)
        pred = rng.normal(loc=1.0, scale=1.0, size=(501, 64))
        m1 = fit.scan_metrics(pred, targets["scan0"], ref["variance"])
        m2 = fit.scan_metrics(pred, targets["scan0"], ref["variance"] * 1000.0)
        self.assertLessEqual(abs(m2["common_reference_nmse_roi_macro"] / m1["common_reference_nmse_roi_macro"] * 1000.0 - 1.0), 1e-10)
        # constant prediction r=0 convention
        const = np.zeros((501, 64))
        mc = fit.scan_metrics(const, targets["scan0"], ref["variance"])
        self.assertEqual(mc["pearson_r_roi_macro"], 0.0)
        # near-constant target fails closed
        bad = targets["scan0"].copy()
        bad[:, 0] = 1.0
        with self.assertRaises(common.P6B1Error):
            fit.scan_metrics(pred, bad, ref["variance"])
        # reference variance not part of segment/fit inputs: fits identical with different reference
        segs, folds = self._synthetic_segments(106)
        r = fit.fit_outer(segs, alpha_normalized=0.01)
        ref_dummy = np.ones(64) * 5.0
        _ = fit.scan_metrics(pred, targets["scan0"], ref_dummy)
        r2 = fit.fit_outer(segs, alpha_normalized=0.01)
        self.assertTrue(np.array_equal(r["params"]["coef"], r2["params"]["coef"]))
        self.assertTrue(np.array_equal(r["params"]["intercept"], r2["params"]["intercept"]))

    def test_segment_validation_fail_closed(self):
        segs, _ = self._synthetic_segments(107)
        alloc = {
            "allocation_id": "syn", "sorted_slots": [3, 6, 8], "budget": 360, "total_frames": 360, "n_participants": 3,
            "frames_per_participant": 120, "inner_partition_key": "syn",
            "slot_segments": [
                {"slot": 3, "start": 0, "end_exclusive": 120, "length": 120},
                {"slot": 6, "start": 120, "end_exclusive": 240, "length": 120},
                {"slot": 8, "start": 240, "end_exclusive": 360, "length": 120},
            ],
        }
        inner = {
            "sorted_slots": [3, 6, 8],
            "folds": [
                {"inner_fold": 0, "validation_slots": [6], "fit_slots": [3, 8]},
                {"inner_fold": 1, "validation_slots": [3], "fit_slots": [6, 8]},
                {"inner_fold": 2, "validation_slots": [8], "fit_slots": [3, 6]},
            ],
        }
        seg_starts = {3: 0, 6: 120, 8: 240}
        feats = {}
        targs = {}
        for s in segs:
            xf = np.zeros((501, 80), dtype=np.float64); yf = np.zeros((501, 64), dtype=np.float64)
            st = seg_starts[s]
            xf[st:st + 120] = segs[s]["x"]; yf[st:st + 120] = segs[s]["y"]
            feats[f"s{s}"] = xf; targs[f"s{s}"] = yf
        slot_to_alias = {3: "s3", 6: "s6", 8: "s8"}
        out, folds = fit.validate_allocation_and_build_segments(alloc, inner, slot_to_alias, feats, targs)
        self.assertEqual(set(out), {3, 6, 8})
        self.assertEqual(len(folds), 3)
        bad = {**alloc, "slot_segments": [dict(x) for x in alloc["slot_segments"]]}
        bad["slot_segments"][2]["start"] = 400
        with self.assertRaises(common.P6B1Error):
            fit.validate_allocation_and_build_segments(bad, inner, slot_to_alias, feats, targs)
        bad_feats = {k: v.copy() for k, v in feats.items()}
        bad_feats["s3"][0, 0] = np.nan
        with self.assertRaises(common.P6B1Error):
            fit.validate_allocation_and_build_segments(alloc, inner, slot_to_alias, bad_feats, targs)
        missing_feats = {"s3": feats["s3"], "s6": feats["s6"]}
        with self.assertRaises(common.P6B1Error):
            fit.validate_allocation_and_build_segments(alloc, inner, slot_to_alias, missing_feats, targs)
        bad_inner = {**inner, "sorted_slots": [0, 1, 2]}
        with self.assertRaises(common.P6B1Error):
            fit.validate_allocation_and_build_segments(alloc, bad_inner, slot_to_alias, feats, targs)


class TestDecisionRuleAndDiagnostics(unittest.TestCase):
    def test_exact_boundaries_and_oracle(self):
        parts = [-0.05] * 9 + [0.01, 0.02, 0.03]
        folds = [-0.1, -0.1, -0.1, -0.1]
        self.assertEqual(fit.classify_representation(-0.02, -0.001, parts, folds)["label"], fit.SUPPORTED_LABEL)
        self.assertEqual(fit.classify_representation(-0.01, -0.001, parts, folds)["label"], fit.SUPPORTED_LABEL)
        self.assertEqual(fit.classify_representation(float(np.nextafter(-0.01, 0.0)), -0.001, parts, folds)["label"], fit.NOT_SUPPORTED_LABEL)
        self.assertEqual(fit.classify_representation(-0.02, 0.0, parts, folds)["label"], fit.NOT_SUPPORTED_LABEL)
        self.assertEqual(fit.classify_representation(-0.02, float(np.nextafter(0.0, -1.0)), parts, folds)["label"], fit.SUPPORTED_LABEL)
        self.assertEqual(fit.classify_representation(-0.02, -0.01, [-0.05] * 9 + [0.0, 0.0, 0.0], folds)["label"], fit.SUPPORTED_LABEL)
        self.assertEqual(fit.classify_representation(-0.02, -0.01, [-0.05] * 8 + [0.0, 0.0, 0.0, 0.0], folds)["label"], fit.NOT_SUPPORTED_LABEL)
        self.assertEqual(fit.classify_representation(-0.02, -0.01, parts, [-0.1, 0.0, -0.1, -0.1])["label"], fit.NOT_SUPPORTED_LABEL)
        self.assertEqual(fit.classify_representation(-1, -1, [-1] * 12, [-1] * 4, technical_invalidation=True)["label"], fit.TECHNICAL_INVALID_LABEL)
        with self.assertRaises(common.P6B1Error):
            fit.classify_representation(-0.02, -0.01, parts, [-0.1] * 3)
        # exhaustive boundary grid
        for a in (-1.0, -0.01, float(np.nextafter(-0.01, 0.0)), 0.0):
            for b in (-1.0, float(np.nextafter(0.0, -1.0)), 0.0):
                for p in ([-0.1] * 9 + [0.0, 0.0, 0.0], [-0.1] * 8 + [0.0, 0.0, 0.0, 0.1]):
                    for f in ([-0.1] * 4, [-0.1, 0.0, -0.1, -0.1]):
                        expected = (a <= -0.01 and b < 0.0 and sum(x < 0 for x in p) >= 9 and all(x < 0 for x in f))
                        r = fit.classify_representation(a, b, p, f)
                        self.assertEqual(r["supported"], bool(expected))
        fm = fit.fold_means_from_participant_matrix(parts, [0, 1, 2, 3] * 3)
        self.assertEqual(len(fm), 4)
        self.assertTrue(all(abs(x - sum(parts[i] for i in range(12) if i % 4 == u) / 3.0) < 1e-15 for u, x in enumerate(fm)))

    def test_diagnostics_non_gating(self):
        interactions = {f"I_{r}({b})": [-0.02] * 12 for r in ("C2", "F1", "F2", "M1", "M2") for b in (1440, 720)}
        diag = fit.exact_signflip_holm_diagnostics(interactions)
        self.assertEqual(diag["n_sign_assignments"], 4096)
        self.assertTrue(diag["not_a_significance_or_fwer_gate"])
        self.assertFalse(diag["used_for_supported_classification"])
        self.assertFalse(diag["used_for_progression"])
        self.assertFalse(diag["confirmatory_or_fwer_claim_permitted"])
        row = diag["rows"][0]
        self.assertAlmostEqual(row["one_sided_signflip_p_arithmetic"], 1 / 4096)
        self.assertAlmostEqual(row["two_sided_signflip_p_arithmetic"], 2 / 4096)
        with self.assertRaises(common.P6B1Error):
            fit.exact_signflip_holm_diagnostics({"bad": [0.0] * 12})


class TestSyntheticRoleGuardAndCacheValidator(unittest.TestCase):
    def _make_fake_role_fixture(self, tmp: Path):
        # Fully synthetic fake scan/participant identifiers; no real data or IDs.
        participants = [f"sub{chr(ord('A') + i)}" for i in range(12)]  # 12 synthetic participants
        # universe 1 held synthetic {subA, subK, subL}; fit sorted 9 = subB..subJ
        fit_people = sorted(participants[1:10])  # subB..subJ
        assert len(fit_people) == 9
        # train scans: one scan each + 3 second scans for 15 total
        train_scans = [f"{p}-scan01" for p in participants] + ["subB-scan02", "subF-scan02", "subA-scan02"]
        dev_scans = [f"subX{i}-scan01" for i in range(6)]
        test_scans = [f"subY{i}-scan01" for i in range(8)]
        split_path = tmp / "split_syn.json"
        split_path.write_text(json.dumps({"train": sorted(train_scans), "dev": dev_scans, "test": test_scans}))
        # folds: held groups of 3 disjoint; universe1 held subA,subK,subL
        held_groups = [["subB", "subC", "subD"], ["subA", "subK", "subL"], ["subE", "subF", "subG"], ["subH", "subI", "subJ"]]
        scans_by_p = {p: sorted(s for s in train_scans if s.split("-scan")[0] == p) for p in participants}
        folds = []
        for held in held_groups:
            fit_ids = sorted(s for s in train_scans if s.split("-scan")[0] not in set(held))
            held_ids = sorted(s for s in train_scans if s.split("-scan")[0] in set(held))
            folds.append([fit_ids, held_ids])
        roi_names = [f"synthetic_roi_{i:02d}" for i in range(64)]
        roi_digest = hashlib.sha256(json.dumps(roi_names, separators=(",", ":")).encode("utf-8")).hexdigest()
        tm = {
            "schema": "t1-private-training-manifest-v1", "role": "training-only",
            "participant_count": 12, "scan_count": 15,
            "records": {s: {"synthetic": True} for s in train_scans},
            "roi_order": roi_names,
            "roi_order_sha256": roi_digest,
            "folds": folds,
            "access_flags": {"development": False, "locked_test": False},
        }
        tm_path = tmp / "training_manifest_syn.json"
        tm_path.write_text(json.dumps(tm))
        siblings = []
        for s in sorted(train_scans):
            for k in (f"EEG_set/{s}_eeg.set", f"EEG_set/{s}_eeg.fdt", f"fMRI_difumo64/{s}_difumo64_roi.pkl"):
                siblings.append({"rfilename": k, "size": 10, "lfs": {"sha256": hashlib.sha256(k.encode()).hexdigest()[:64], "size": 10}})
        rm = {"sha": "dcec0d2c7fb2e8902b54f5b0245e847667937ea4", "siblings": siblings}
        rm_path = tmp / "release_metadata_syn.json"
        rm_path.write_text(json.dumps(rm))
        universe_fit_scans = sorted(s for s in train_scans if s.split("-scan")[0] in set(fit_people))
        allow_path = tmp / "allowlist_syn.json"
        allow_path.write_text(json.dumps({
            "schema": "p6b1-training-scan-allowlist-private-v1", "role": "training-only",
            "development_access": False, "locked_test_access": False, "scan_ids": universe_fit_scans,
        }))
        alloc_slots = [3, 6, 8]
        bindings = []
        hist = {}
        for idx, (alias, slot) in enumerate(zip(["smoke_1", "smoke_2", "smoke_3"], alloc_slots), 1):
            p = fit_people[slot]
            sid = scans_by_p[p][0]
            bindings.append({"alias": alias, "slot": slot, "participant": p, "scan_id": sid})
            hist[alias] = {}
            for variant in ("C1_bridge26", "C2_bridge26", "F1_bridge26", "F2_bridge26"):
                hp = tmp / f"hist_{alias}_{variant}.txt"
                hp.write_text("synthetic historical parity placeholder")
                hist[alias][variant] = {"path": str(hp), "sha256": common.sha256_file(hp), "key": "features"}
        pre = {
            "schema": "p6b1-private-predeclaration-v1",
            "stage": "P6-B1", "role": "training-only",
            "access_flags": {"development": False, "locked_test": False, "full_scientific_run": False},
            "p6b0a_config_sha256": common.P6B0A_CONFIG_SHA256,
            "allocation_manifest_sha256": common.MANIFEST_SHA256,
            "p6b1_config_sha256": common.P6B1_CONFIG_SHA256,
            "immutable_split": {"path": str(split_path), "sha256": common.sha256_file(split_path)},
            "training_manifest": {"path": str(tm_path), "sha256": common.sha256_file(tm_path)},
            "release_metadata": {"path": str(rm_path), "sha256": common.sha256_file(rm_path)},
            "role_allowlist": {"path": str(allow_path), "sha256": common.sha256_file(allow_path)},
            "smoke_scan_bindings": bindings,
            "readout_target_scan_ids": universe_fit_scans,
            "historical_parity_caches": hist,
            "model_paths": {f: {"source_root": str(tmp), "checkpoint": str(tmp)} for f in ("F1", "F2", "M1", "M2")},
        }
        return pre, split_path, rm_path, tm_path, allow_path

    def test_synthetic_role_guard_pass_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            pre, split_path, rm_path, tm_path, allow_path = self._make_fake_role_fixture(tmp)
            old_split = common.IMMUTABLE_SPLIT_SHA256
            old_rm = common.TRAINING_RELEASE_METADATA_SHA256
            old_roi = common.ROI_ORDER_SHA256
            try:
                common.IMMUTABLE_SPLIT_SHA256 = common.sha256_file(split_path)
                common.TRAINING_RELEASE_METADATA_SHA256 = common.sha256_file(rm_path)
                common.ROI_ORDER_SHA256 = hashlib.sha256(json.dumps([f"synthetic_roi_{i:02d}" for i in range(64)], separators=(",", ":")).encode("utf-8")).hexdigest()
                rb = common.verify_private_role_binding(pre)
                self.assertEqual(len(rb["bindings_by_slot"]), 3)
                self.assertEqual(len(rb["universe_fit_scans"]), 11)
                self.assertEqual(len(rb["target_scan_ids"]), 11)
                # development flag must fail
                bad = json.loads(json.dumps(pre)); bad["access_flags"]["development"] = True
                with self.assertRaises(common.P6B1Error):
                    common.verify_private_role_binding(bad)
                # non-training scan in binding must fail
                bad = json.loads(json.dumps(pre)); bad["smoke_scan_bindings"][0]["scan_id"] = "subX0-scan01"; bad["smoke_scan_bindings"][0]["participant"] = "subX0"
                with self.assertRaises(common.P6B1Error):
                    common.verify_private_role_binding(bad)
                # duplicate slot must fail
                bad = json.loads(json.dumps(pre)); bad["smoke_scan_bindings"][1]["slot"] = 3
                with self.assertRaises(common.P6B1Error):
                    common.verify_private_role_binding(bad)
                # tampered allowlist hash must fail
                bad = json.loads(json.dumps(pre)); bad["role_allowlist"]["sha256"] = "0" * 64
                with self.assertRaises(common.P6B1Error):
                    common.verify_private_role_binding(bad)
                # tampered split hash must fail
                bad = json.loads(json.dumps(pre)); bad["immutable_split"]["sha256"] = "0" * 64
                with self.assertRaises(common.P6B1Error):
                    common.verify_private_role_binding(bad)
            finally:
                common.IMMUTABLE_SPLIT_SHA256 = old_split
                common.TRAINING_RELEASE_METADATA_SHA256 = old_rm
                common.ROI_ORDER_SHA256 = old_roi

    def test_synthetic_cache_validator_merge_and_failures(self):
        from p6b1_extract import validate_smoke_feature_cache

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pre = {"smoke_scan_bindings": [{"alias": f"smoke_{i}"} for i in range(1, 4)]}
            for i in range(1, 4):
                alias = f"smoke_{i}"
                d = root / "smoke" / "features" / alias
                d.mkdir(parents=True)
                # split variants into two partial jobs to test union merge
                part1 = {k: np.zeros((501, d_), dtype=np.float32) for k, d_ in common.ALL_REQUIRED_VARIANTS.items() if k.startswith(("C1", "C2"))}
                part2 = {k: np.zeros((501, d_), dtype=np.float32) for k, d_ in common.ALL_REQUIRED_VARIANTS.items() if not k.startswith(("C1", "C2"))}
                for job, part in (("job1", part1), ("job2", part2)):
                    p = d / f"{job}.npz"
                    with p.open("wb") as stream:
                        np.savez(stream, support_frames=np.arange(33, 534, dtype=np.int64), **part)
                    meta = {
                        "schema": "p6b1-smoke-feature-partial-v1", "job": job, "alias": alias,
                        "variant_keys": sorted(part), "bytes": p.stat().st_size,
                        "sha256": common.sha256_file(p), "target_source_opened": False,
                        "support_frames_first_last": [33, 533],
                    }
                    (d / f"{job}.meta.json").write_text(json.dumps(meta))
            res = validate_smoke_feature_cache(root, pre, {})
            self.assertEqual(res["variant_shapes"], dict(common.ALL_REQUIRED_VARIANTS))
            # wrong dtype reject
            d = root / "smoke" / "features" / "smoke_1"
            bad = d / "job1.npz"
            old_meta = json.loads((d / "job1.meta.json").read_text())
            with bad.open("wb") as stream:
                np.savez(stream, support_frames=np.arange(33, 534, dtype=np.int64),
                         **{k: np.zeros((501, v), dtype=np.float64) for k, v in common.ALL_REQUIRED_VARIANTS.items() if k.startswith(("C1", "C2"))})
            old_meta["bytes"] = bad.stat().st_size
            old_meta["sha256"] = common.sha256_file(bad)
            (d / "job1.meta.json").write_text(json.dumps(old_meta))
            with self.assertRaises(common.P6B1Error):
                validate_smoke_feature_cache(root, pre, {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
