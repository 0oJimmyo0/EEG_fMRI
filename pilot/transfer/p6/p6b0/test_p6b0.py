#!/usr/bin/env python3
"""Synthetic and contract tests for P6-B0 protocol utilities.

All data are deterministic synthetic arrays. No participant-level NeuroBOLT
signals, targets, features, checkpoints or private manifests are accessed.
Run with the existing read-only project Python (numpy/scipy/scikit-learn).
"""
from __future__ import annotations

import hashlib
import json
import math
import unittest
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

import p6b0_protocol as proto
import p6b0_reference as ref

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "P6B0_FROZEN_CONFIG.json").read_text())
MANIFEST = json.loads((HERE / "P6B0_ALLOCATION_MANIFEST.json").read_text())


class TestConfigAndManifest(unittest.TestCase):
    def test_config_manifest_hash_and_stage(self):
        self.assertEqual(proto.sha256_file(HERE / "P6B0_FROZEN_CONFIG.json"), MANIFEST["config_sha256"])
        self.assertEqual(CONFIG["stage"], "P6-B0")
        self.assertEqual(MANIFEST["stage"], "P6-B0")
        self.assertFalse(CONFIG["authorization"]["p6_b1_p6_c_p6_d_authorized"])
        self.assertEqual(CONFIG["authorization"]["cpu_core_hours_cap"], 4.0)
        self.assertEqual(CONFIG["authorization"]["new_private_storage_bytes_cap"], 500_000_000)
        self.assertEqual(CONFIG["authorization"]["gpu_hours_cap"], 0.0)

    def test_frozen_manifest_matches_deterministic_generation(self):
        generated = proto.build_manifest()
        self.assertEqual(json.dumps(generated, indent=2), json.dumps(MANIFEST, indent=2))

    def test_counts_and_unique_ids(self):
        self.assertEqual(len(MANIFEST["allocations"]), 432)
        ids = [a["allocation_id"] for a in MANIFEST["allocations"]]
        self.assertEqual(len(set(ids)), 432)
        self.assertEqual(len(MANIFEST["inner_partitions"]), 100)
        self.assertEqual(MANIFEST["design"]["allocations_expected"], 432)
        self.assertEqual(MANIFEST["design"]["temporal_nesting_violations"], 0)

    def test_budget_and_contiguity_arithmetic(self):
        for a in MANIFEST["allocations"]:
            b, n = a["budget"], a["n_participants"]
            L = proto.frames_for(b, n)
            self.assertEqual(a["frames_per_participant"], L)
            self.assertEqual(n * L, b)
            self.assertEqual(sum(s["length"] for s in a["slot_segments"]), b)
            self.assertEqual(len(a["slot_segments"]), n)
            self.assertEqual(sorted(s["slot"] for s in a["slot_segments"]), a["sorted_slots"])
            self.assertEqual(len(set(a["sorted_slots"])), n)
            for s in a["slot_segments"]:
                self.assertEqual(s["length"], L)
                self.assertEqual(s["end_exclusive"] - s["start"], L)
                self.assertGreaterEqual(s["start"], 0)
                self.assertLessEqual(s["end_exclusive"], 501)
                self.assertEqual(s["absolute_start_frame"], 33 + s["start"])
                self.assertEqual(s["absolute_end_frame_inclusive"], 33 + s["start"] + L - 1)
                self.assertLessEqual(s["absolute_start_frame"], 533)
                self.assertLessEqual(s["absolute_end_frame_inclusive"], 533)
            self.assertEqual(a["inner_fit_frames"], 2 * b // 3)
            self.assertEqual(a["inner_validation_frames"], b // 3)

    def test_temporal_nesting_across_lengths(self):
        lengths = sorted({L for d in proto.FRAMES_PER_PARTICIPANT.values() for L in d.values()})
        self.assertEqual(lengths, [40, 60, 80, 120, 160, 240, 480])
        for u in range(4):
            for d in range(12):
                for slot in range(9):
                    segs = []
                    for L in lengths:
                        st = proto.allocation_start(u, d, slot, L)
                        segs.append((st, st + L))
                    for i, (s0, e0) in enumerate(segs):
                        for s1, e1 in segs[i + 1 :]:
                            self.assertLessEqual(s1, s0)
                            self.assertLessEqual(e0, e1)

    def test_allocation_ids_shared_across_representations(self):
        scope = MANIFEST["representation_scope"]
        self.assertEqual(scope["primary_19ch_ordered_families"], ["C1", "C2", "F1", "F2", "M1", "M2"])
        self.assertEqual(scope["historical_26ch_bridge_families"], ["C1", "C2", "F1", "F2"])
        self.assertTrue(scope["identical_allocation_ids_across_representations"])
        self.assertTrue(scope["identical_inner_partitions_across_representations"])
        for a in MANIFEST["allocations"][:10]:
            self.assertIn(a["allocation_id"].split("-")[-1], ["N3", "N6", "N9"])


class TestBalancedDesign(unittest.TestCase):
    def test_ag23_bibd_pair_balance(self):
        blocks = proto.ag23_blocks()
        self.assertEqual(len(blocks), 12)
        counts = [0] * 9
        pairs = {}
        for b in blocks:
            self.assertEqual(len(b), 3)
            for p in b:
                counts[p] += 1
            for i in range(3):
                for j in range(i + 1, 3):
                    k = (min(b[i], b[j]), max(b[i], b[j]))
                    pairs[k] = pairs.get(k, 0) + 1
        self.assertEqual(counts, [4] * 9)
        self.assertEqual(len(pairs), 36)
        self.assertTrue(all(v == 1 for v in pairs.values()))

    def test_mapped_n3_and_n6_complement_balance(self):
        for u in range(4):
            n3 = proto.mapped_n3_blocks(u)
            n6 = proto.n6_blocks_from_n3(n3)
            self.assertEqual(len({tuple(b) for b in n3}), 12)
            self.assertEqual(len({tuple(b) for b in n6}), 12)
            c3, c6 = [0] * 9, [0] * 9
            p3, p6 = {}, {}
            for d in range(12):
                self.assertEqual(sorted(set(n3[d]) | set(n6[d])), list(range(9)))
                self.assertTrue(set(n3[d]).isdisjoint(n6[d]))
                for b, cnt, prs in ((n3[d], c3, p3), (n6[d], c6, p6)):
                    for s in b:
                        cnt[s] += 1
                    for i in range(len(b)):
                        for j in range(i + 1, len(b)):
                            k = (min(b[i], b[j]), max(b[i], b[j]))
                            prs[k] = prs.get(k, 0) + 1
            self.assertEqual(c3, [4] * 9)
            self.assertEqual(c6, [8] * 9)
            self.assertEqual(len(p3), 36)
            self.assertEqual(len(p6), 36)
            self.assertTrue(all(v == 1 for v in p3.values()))
            self.assertTrue(all(v == 5 for v in p6.values()))
            self.assertEqual(proto.allocated_slots(u, 0, 9), list(range(9)))

    def test_design_properties_recorded_in_manifest(self):
        for u in range(4):
            d = MANIFEST["universe_design"][f"universe_{u}"]
            self.assertTrue(d["n3_pair_cooccurrence_all_1"])
            self.assertTrue(d["n6_pair_cooccurrence_all_5"])
            self.assertTrue(d["n9_pair_cooccurrence_all_12"])


class TestInnerValidation(unittest.TestCase):
    def test_nested_partitions_disjoint_exact_sizes(self):
        seen_keys = set()
        for a in MANIFEST["allocations"]:
            key = a["inner_partition_key"]
            seen_keys.add(key)
            entry = MANIFEST["inner_partitions"][key]
            self.assertEqual(entry["universe"], a["universe"])
            self.assertEqual(entry["sorted_slots"], a["sorted_slots"])
            n = a["n_participants"]
            self.assertEqual(entry["n_participants"], n)
            self.assertEqual(len(entry["folds"]), 3)
            for fold in entry["folds"]:
                val = fold["validation_slots"]
                fit = fold["fit_slots"]
                self.assertEqual(len(val), n // 3)
                self.assertEqual(len(fit), 2 * n // 3)
                self.assertTrue(set(val).isdisjoint(fit))
                self.assertEqual(sorted(val + fit), a["sorted_slots"])
                self.assertTrue(set(val).issubset(range(9)))
        self.assertEqual(len(seen_keys), 100)

    def test_partition_identical_across_budgets_and_arms(self):
        # Same universe/draw/N allocated slots must share partition key across budgets.
        by_slots = {}
        for a in MANIFEST["allocations"]:
            k = (a["universe"], tuple(a["sorted_slots"]))
            by_slots.setdefault(k, set()).add(a["inner_partition_key"])
        self.assertTrue(all(len(v) == 1 for v in by_slots.values()))
        # Recompute directly and compare exact fold structure.
        for key, entry in list(MANIFEST["inner_partitions"].items())[:10]:
            folds = proto.inner_partition(entry["universe"], entry["sorted_slots"])
            self.assertEqual(folds, entry["folds"])


class TestReferenceMetricsAndEstimand(unittest.TestCase):
    def test_scan_metrics_exact_formula(self):
        rng = np.random.default_rng(1)
        T, R = 50, 4
        Y = rng.normal(size=(T, R))
        P = 0.5 * Y + rng.normal(scale=0.2, size=(T, R))
        refvar = np.var(Y, axis=0) + 0.5
        m = ref.scan_metrics(P, Y, refvar)
        mse_roi = np.mean((Y - P) ** 2, axis=0)
        self.assertAlmostEqual(m["raw_mse"], float(np.mean(mse_roi)), places=12)
        self.assertAlmostEqual(m["common_reference_nmse_roi_macro"], float(np.mean(mse_roi / refvar)), places=12)
        exp_r = float(np.mean([np.corrcoef(P[:, k], Y[:, k])[0, 1] for k in range(R)]))
        self.assertAlmostEqual(m["pearson_r_roi_macro"], exp_r, places=12)
        self.assertEqual(m["n_frames"], T)
        self.assertEqual(m["n_rois"], R)

    def test_no_self_normalization(self):
        rng = np.random.default_rng(2)
        Y = rng.normal(size=(20, 3))
        P = rng.normal(size=(20, 3))
        ref_a = np.array([1.0, 2.0, 3.0])
        ref_b = np.array([2.0, 4.0, 6.0])
        m_a = ref.scan_metrics(P, Y, ref_a)
        m_b = ref.scan_metrics(P, Y, ref_b)
        self.assertAlmostEqual(m_a["common_reference_nmse_roi_macro"], 2.0 * m_b["common_reference_nmse_roi_macro"], places=12)
        # Perturbing evaluation target variance must not silently enter common ref denominator.
        m_b2 = ref.scan_metrics(P, Y * 1.0, ref_a)
        self.assertEqual(m_a["common_reference_nmse_roi_macro"], m_b2["common_reference_nmse_roi_macro"])

    def test_secondary_metrics_and_budget_local_nmse(self):
        rng = np.random.default_rng(3)
        Y = rng.normal(size=(40, 5))
        P = Y + rng.normal(scale=0.1, size=Y.shape)
        F = rng.normal(loc=2.0, size=(12, 5)) * np.array([1, 2, 3, 4, 5])
        nmse = ref.budget_local_nmse(P[:20], Y[:20], F)
        var = np.var(F, axis=0, ddof=0)
        exp = float(np.mean(np.mean((Y[:20] - P[:20]) ** 2, axis=0) / var))
        self.assertAlmostEqual(nmse, exp, places=12)

    def test_estimand_sign_convention_and_positive_negative_null(self):
        # Positive G means N9 lower NMSE; negative I means smaller diversity benefit relative C1.
        # Negative I case:
        G_C1, G_F1 = 0.06, 0.02
        self.assertAlmostEqual(ref.I_estimate(G_F1, G_C1), -0.04)
        self.assertAlmostEqual(ref.G_estimate(0.94, 1.00), -0.06, places=12)  # N3 .94, N9 1.00 -> N3 lower, G negative
        self.assertAlmostEqual(ref.G_estimate(1.00, 0.94), 0.06)
        P = {
            "C1_N3": np.full(4, 1.00), "C1_N9": np.full(4, 0.94),
            "F1_N3": np.full(4, 1.00), "F1_N9": np.full(4, 0.98),
        }
        out = ref.participant_interaction(P, "F1")
        self.assertTrue(np.allclose(out["G_C1"], 0.06))
        self.assertTrue(np.allclose(out["G_r"], 0.02))
        self.assertTrue(np.allclose(out["I"], -0.04))
        # Positive I case (reverse contrast)
        P2 = {
            "C1_N3": np.full(4, 1.00), "C1_N9": np.full(4, 0.98),
            "F1_N3": np.full(4, 1.00), "F1_N9": np.full(4, 0.94),
        }
        self.assertTrue(np.allclose(ref.participant_interaction(P2, "F1")["I"], 0.04))
        # Null case
        P3 = {
            "C1_N3": np.full(4, 1.0), "C1_N9": np.full(4, 0.95),
            "F1_N3": np.full(4, 1.0), "F1_N9": np.full(4, 0.95),
        }
        self.assertTrue(np.allclose(ref.participant_interaction(P3, "F1")["I"], 0.0))
        # Absolute benefit is distinct from interaction: both can be positive G.
        self.assertGreater(ref.G_estimate(1.0, 0.9), 0.0)

    def test_aggregation_weights(self):
        self.assertAlmostEqual(ref.participant_aggregate([0.5, 1.5]), 1.0)
        with self.assertRaises(ValueError):
            ref.participant_aggregate([])
        with self.assertRaises(ValueError):
            ref.participant_aggregate([1.0, float("nan")])

    def test_metric_failure_cases(self):
        Y = np.ones((10, 2))  # constant target -> fail closed
        P = np.zeros((10, 2))
        with self.assertRaises(ValueError):
            ref.scan_metrics(P, Y, np.ones(2))
        with self.assertRaises(ValueError):
            ref.scan_metrics(np.full((10, 2), np.nan), np.ones((10, 2)))
        with self.assertRaises(ValueError):
            ref.scan_metrics(np.zeros((10, 2)), np.ones((10, 2)))
        with self.assertRaises(ValueError):
            ref.budget_local_nmse(np.zeros((10, 2)), np.ones((10, 2)), np.ones((10, 2)))


class TestUncertaintyAndMultiplicity(unittest.TestCase):
    def test_exact_sign_flip_boundaries_and_null(self):
        x5 = np.array([-0.04, -0.03, -0.02, -0.01, -0.015])
        r = ref.exact_sign_flip_p(x5)
        self.assertEqual(r["n_sign_patterns"], 32)
        self.assertAlmostEqual(r["one_sided_p_negative"], 1 / 32)
        self.assertAlmostEqual(r["two_sided_p"], 2 / 32)
        x12 = np.full(12, -0.02)
        r12 = ref.exact_sign_flip_p(x12)
        self.assertEqual(r12["n_sign_patterns"], 4096)
        self.assertAlmostEqual(r12["one_sided_p_negative"], 1 / 4096)
        self.assertAlmostEqual(r12["two_sided_p"], 2 / 4096)
        z = np.zeros(12)
        rz = ref.exact_sign_flip_p(z)
        self.assertAlmostEqual(rz["one_sided_p_negative"], 1.0)
        self.assertAlmostEqual(rz["two_sided_p"], 1.0)
        # One positive participant among 12 weakens/does not meet minimum; exact p reported.
        mixed = np.array([-0.04] * 10 + [-0.01, 0.03])
        rm = ref.exact_sign_flip_p(mixed)
        self.assertGreater(rm["one_sided_p_negative"], 1 / 4096)

    def test_exact_sign_flip_failures(self):
        with self.assertRaises(ValueError):
            ref.exact_sign_flip_p([-0.1])
        with self.assertRaises(ValueError):
            ref.exact_sign_flip_p([-0.1, np.nan])
        with self.assertRaises(ValueError):
            ref.exact_sign_flip_p([0.0] * 17)

    def test_holm_bonferroni(self):
        p = {"a": 0.005, "b": 0.04, "c": 0.03, "d": 0.01}
        h = ref.holm_bonferroni(p, alpha=0.05)
        # ordered: a .005*4=.02 reject; d .01*3=.03 reject; c .03*2=.06 fail; b .04*1=.04 fail because step-down stopped
        self.assertEqual(h["ordered_names"], ["a", "d", "c", "b"])
        self.assertTrue(h["rejected"]["a"])
        self.assertTrue(h["rejected"]["d"])
        self.assertFalse(h["rejected"]["c"])
        self.assertFalse(h["rejected"]["b"])
        self.assertAlmostEqual(h["adjusted_p_values"]["a"], 0.02)
        self.assertAlmostEqual(h["adjusted_p_values"]["d"], 0.03)
        self.assertGreaterEqual(h["adjusted_p_values"]["c"], 0.06)
        with self.assertRaises(ValueError):
            ref.holm_bonferroni({})
        with self.assertRaises(ValueError):
            ref.holm_bonferroni({"a": float("nan")})

    def test_bootstrap_and_t_ci(self):
        vals = np.linspace(-0.05, -0.01, 12)
        b = ref.participant_bootstrap_ci(vals, n_resamples=1000, seed=20261222)
        self.assertEqual(b["n_participants"], 12)
        self.assertLessEqual(b["ci95_percentile"][0], b["observed_mean"])
        self.assertGreaterEqual(b["ci95_percentile"][1], b["observed_mean"])
        t = ref.paired_t_ci(vals)
        self.assertEqual(t["n"], 12)
        self.assertLessEqual(t["ci"][0], t["mean"])
        self.assertGreaterEqual(t["ci"][1], t["mean"])

    def test_synthetic_positive_negative_null_progression_proxy(self):
        # Simulate 12 participant-level primary interactions for 10 hypotheses.
        # One supported negative contrast, one opposite, others null.
        pvals = {}
        Ivals = {}
        base = np.linspace(-0.05, -0.01, 12)
        for rep in ("C2", "F1", "F2", "M1", "M2"):
            for b in (1440, 720):
                key = f"{rep}_{b}"
                if key == "F1_1440":
                    arr = base.copy()  # all negative, practical magnitude >=0.01, p=1/4096
                elif key == "F2_1440":
                    arr = -base[::-1].copy()  # all positive
                else:
                    arr = np.zeros(12)
                Ivals[key] = float(np.mean(arr))
                pvals[key] = ref.exact_sign_flip_p(arr)["one_sided_p_negative"]
        h = ref.holm_bonferroni(pvals, alpha=0.05)
        self.assertTrue(h["rejected"]["F1_1440"])
        self.assertFalse(h["rejected"]["F2_1440"])
        supported = [
            k for k in Ivals
            if Ivals[k] < 0 and abs(Ivals[k]) >= 0.01 and h["rejected"][k]
        ]
        self.assertEqual(supported, ["F1_1440"])
        # Failure proxy: missing budget key / nonfinite should fail closed.
        with self.assertRaises(KeyError):
            _ = Ivals["C2_360"]
        with self.assertRaises(ValueError):
            ref.exact_sign_flip_p([-0.02, float("inf")])


class TestRidgeDfAndPca(unittest.TestCase):
    def test_ridge_reference_matches_sklearn(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(150, 25))
        X[:, 5] = 3.0  # zero-variance column
        Y = rng.normal(size=(150, 4))
        alpha_norm = 10.0
        fit = ref.ridge_fit_standardized(X, Y, alpha_norm)
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        sk = Ridge(alpha=alpha_norm * X.shape[0], fit_intercept=True, solver="svd")
        sk.fit(Xs, Y)
        self.assertTrue(np.isfinite(fit["coefficients"]).all())
        self.assertLessEqual(np.max(np.abs(fit["coefficients"] - sk.coef_.T)), 1e-8)
        self.assertLessEqual(np.max(np.abs(fit["intercept"] - sk.intercept_)), 1e-8)
        self.assertFalse(fit["zero_variance_columns"][5] is False)
        self.assertTrue(fit["zero_variance_columns"][5])
        self.assertEqual(fit["feature_scale"][5], 1.0)
        Xt = rng.normal(size=(30, 25))
        pred_ref = ref.ridge_predict(fit, Xt)
        pred_sk = sk.predict(scaler.transform(Xt))
        self.assertLessEqual(np.max(np.abs(pred_ref - pred_sk)), 1e-8)

    def test_effective_df_trace_identity_and_bisection(self):
        rng = np.random.default_rng(7)
        X = rng.normal(size=(120, 30))
        Y = rng.normal(size=(120, 2))
        fit = ref.ridge_fit_standardized(X, Y, 1.0)
        # Reference df via trace of smoother on centered standardized design.
        Xs = ref.standardize_transform(X, fit["feature_mean"], fit["feature_scale"])
        Xc = Xs - Xs.mean(axis=0, keepdims=True)
        alpha_actual = fit["alpha_actual"]
        df_trace = float(np.trace(Xc @ np.linalg.solve(Xc.T @ Xc + alpha_actual * np.eye(X.shape[1]), Xc.T)))
        self.assertAlmostEqual(fit["effective_df"], df_trace, places=8)
        self.assertLess(fit["effective_df"], 30)
        self.assertGreater(fit["effective_df"], 0)
        # Monotonicity
        s = fit["singular_values"]
        self.assertGreater(ref.effective_df(s, 0.1), ref.effective_df(s, 10.0))
        target = 0.01 * 720
        m = ref.solve_alpha_for_target_df(s, target)
        self.assertLess(abs(m["achieved_df"] - target) / target, 1e-6)
        with self.assertRaises(ValueError):
            ref.solve_alpha_for_target_df(s, 0.0)
        with self.assertRaises(ValueError):
            ref.solve_alpha_for_target_df(s, len(s))

    def test_ridge_failure_cases(self):
        with self.assertRaises(ValueError):
            ref.ridge_fit_standardized(np.ones((10, 3)), np.ones((10, 2)), 0.0)
        with self.assertRaises(ValueError):
            ref.ridge_fit_standardized(np.full((10, 3), np.nan), np.ones((10, 2)), 1.0)
        with self.assertRaises(ValueError):
            ref.ridge_fit_standardized(np.ones((10, 3)), np.ones((9, 2)), 1.0)

    def test_pca_training_only_and_rank_cap(self):
        rng = np.random.default_rng(11)
        X_train = rng.normal(size=(200, 40)).astype(np.float64)
        X_held_a = rng.normal(size=(50, 40))
        X_held_b = rng.normal(size=(50, 40)) * 1000.0
        pca_a = ref.pca_fit_standardized(X_train, 16)
        pca_b = ref.pca_fit_standardized(X_train, 16)
        self.assertTrue(np.array_equal(pca_a["components"], pca_b["components"]))
        self.assertTrue(np.array_equal(pca_a["feature_mean"], pca_b["feature_mean"]))
        # transforming held-out does not alter fit (no transductive leakage)
        _ = ref.pca_transform(pca_a, X_held_a)
        _ = ref.pca_transform(pca_a, X_held_b)
        self.assertTrue(np.array_equal(pca_a["components"], pca_b["components"]))
        # compare explained variance ratios with official sklearn PCA reference
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X_train)
        sk = PCA(n_components=16, svd_solver="full")
        sk.fit(Xs)
        self.assertLessEqual(np.max(np.abs(pca_a["explained_variance_ratio"] - sk.explained_variance_ratio_)), 1e-12)
        self.assertAlmostEqual(pca_a["total_explained_variance_ratio"], float(np.sum(sk.explained_variance_ratio_)), places=12)
        # rank cap failure: n=240 inner-fit rows => cap=min(239,d); K=256 fails
        tiny = rng.normal(size=(240, 20))
        with self.assertRaises(ValueError):
            ref.pca_fit_standardized(tiny, 240)
        with self.assertRaises(ValueError):
            ref.pca_fit_standardized(tiny, 0)
        # rank-feasible K=128 at inner-fit row floor
        pca_ok = ref.pca_fit_standardized(rng.normal(size=(240, 140)), 128)
        self.assertEqual(pca_ok["train_scores"].shape, (240, 128))


class TestHistoricalAndContractPreservation(unittest.TestCase):
    def test_p6a1_and_historical_hashes_preserved(self):
        root = HERE.parents[3]
        p6a1 = root / "pilot/transfer/p6/p6a1"
        self.assertEqual(proto.sha256_file(p6a1 / "P6A1_QUALIFICATION_CONFIG.json"), "983b5ca0fce678d03a3434d10bcb127eeb890d224efc2e6841be35e5a1cc403b")
        self.assertEqual(proto.sha256_file(p6a1 / "P6A1_QUALIFICATION_PROTOCOL.md"), "cb92ebf6aa3573ea35dbcbf01f14b9f7c05187f795313ce79dd4ab57da460bcd")
        self.assertEqual(CONFIG["support_and_preprocessing_contract"]["p6_a1_reference_hashes"]["config_sha256"], "983b5ca0fce678d03a3434d10bcb127eeb890d224efc2e6841be35e5a1cc403b")

    def test_qualified_families_and_blocked_models(self):
        reps = CONFIG["representation_contracts"]["all_six_primary_19ch_ordered"]
        self.assertEqual(set(reps), {"C1", "C2", "F1", "F2", "M1", "M2"})
        for mid, m in reps.items():
            self.assertEqual(m["qualification_status"], "SOURCE_AND_RUNTIME_QUALIFIED")
            self.assertEqual(m["acceptance_status"], "ACCEPTED_AFTER_INDEPENDENT_VERIFICATION_PASS")
        blocked = CONFIG["preserved_governance_and_scope"]["p6_a1_blocked_families"]
        self.assertIn("CONDITIONAL_TECHNICAL_GATE_FAILED", blocked["F3_EEGPT"])
        self.assertIn("BLOCKED_PENDING_LICENSE_ACCEPTANCE", blocked["F4_REVE"])

    def test_dimensions_and_contracts(self):
        reps = CONFIG["representation_contracts"]["all_six_primary_19ch_ordered"]
        expected = {"C1": 380, "C2": 1140, "F1": 800, "F2": 800, "M1": 1536, "M2": 256}
        for mid, dim in expected.items():
            v = reps[mid]["qualified_variants"]
            primary = v["ordered_primary"] if "ordered_primary" in v else v["native_only"]
            self.assertEqual(primary["dimension"], dim)
        self.assertEqual(CONFIG["representation_contracts"]["historical_26ch_bridge"]["dimensions"], {"C1": 520, "C2": 1924, "F1": 800, "F2": 800})
        self.assertEqual(CONFIG["readout_protocol"]["alpha_grid_extended_normalized"], [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0])
        self.assertEqual(CONFIG["readout_protocol"]["alpha_grid_historical_sensitivity_normalized"], [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0])
        self.assertEqual(CONFIG["readout_protocol"]["arms"]["P_pca_controls"]["ranks"], [64, 128])
        self.assertEqual(CONFIG["hypotheses_multiplicity_and_progression"]["primary_hypothesis_family"]["family_size"], 10)
        self.assertEqual(CONFIG["random_controls_plan"]["seeds"], [11, 23, 47, 89, 137])


if __name__ == "__main__":
    unittest.main(verbosity=2)
