"""Synthetic-only regression and fail-closed tests for P5-B0."""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from sklearn.linear_model import Ridge as SklearnRidge
from sklearn.preprocessing import StandardScaler

P5_DIR = Path(__file__).resolve().parent
if str(P5_DIR) not in sys.path:
    sys.path.insert(0, str(P5_DIR))

import p5b0_config as cfg
import p5b0_common as common
import p5b0_fitting as fit
import p5b0_guard as guard
import p5b0_sampling as samp
import p5b0_statistics as stats
import p5b0_stage_b_independent_verify as stage_b
import p5b0_stage_c_test_qualification as stage_c
import p5b0_stage_d_prediction as stage_d
import p5b0_stage_e_scoring as stage_e


@dataclass
class SynthScan:
    scan_id: str
    participant: str
    role: str
    features: dict[str, np.ndarray] | None = None
    target: np.ndarray | None = None


SYNTH_IDS = [
    "sub01-scan01", "sub01-scan02",
    "sub02-scan01", "sub02-scan02",
    "sub03-scan01", "sub04-scan01", "sub04-scan02",
    "sub05-scan01", "sub06-scan01", "sub07-scan01",
    "sub08-scan01", "sub09-scan01", "sub10-scan01",
    "sub11-scan01", "sub12-scan01",
]


def make_synth_scans(with_arrays: bool = True, role: str = "train") -> list[SynthScan]:
    rng = np.random.default_rng(20261221)
    scans: list[SynthScan] = []
    for sid in SYNTH_IDS:
        person = sid.split("-", 1)[0]
        if sid == SYNTH_IDS[0]:
            pass
        feats = None
        target = None
        if with_arrays:
            feats = {
                "band_power": rng.normal(size=(567, 520)).astype(np.float32),
                "pretrained_cbramod": rng.normal(size=(567, 800)).astype(np.float32),
            }
            target = rng.normal(size=(567, 64)).astype(np.float32)
        scans.append(SynthScan(sid, person, role, feats, target))
    return scans


class P5B0Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scans = make_synth_scans(with_arrays=True)
        cls.by_id = {s.scan_id: s for s in cls.scans}
        cls.folds = samp.ordered_folds(cls.scans)
        cls.design = samp.verify_design(cls.folds, cls.scans)
        cls.allocations = samp.build_allocations(cls.folds, cls.scans)

    def test_frozen_config_and_counts(self):
        self.assertEqual(cfg.SEED, 20261221)
        self.assertEqual(cfg.FOLD_SEED, 42)
        self.assertEqual(cfg.SUPPORT.tolist(), list(range(33, 534)))
        self.assertEqual(cfg.EXPECTED_OUTER_FITS, 768)
        self.assertEqual(cfg.EXPECTED_ARM_A_CONFIGS, 384)
        self.assertEqual(cfg.EXPECTED_ARM_CF_CONFIGS, 384)
        self.assertEqual(cfg.EXPECTED_INNER_PARTITIONS, 1152)
        self.assertEqual(cfg.EXPECTED_CANONICAL_ALLOCATIONS, 192)
        self.assertEqual(cfg.EXPECTED_DATASET_FAMILY, 384)
        self.assertEqual(cfg.ARMS, ("A_selected_alpha", "C_fixed_complexity"))
        self.assertEqual(cfg.FAMILIES, ("band_power", "pretrained_cbramod"))
        self.assertEqual(cfg.BUDGETS, (720, 1440))
        self.assertEqual(cfg.TOLERANCES["selected_alpha_exact"], True)
        self.assertEqual(int(cfg.PEAK_STORAGE_BYTES_MAX), 5_000_000_000)

    def test_role_enforcement_and_training_guard(self):
        self.assertEqual(len(self.folds), 4)
        all_people = {s.participant for s in self.scans}
        for fit_ids, held_ids in self.folds:
            fit_people = {self.by_id[s].participant for s in fit_ids}
            held_people = {self.by_id[s].participant for s in held_ids}
            self.assertEqual(len(fit_people), 9)
            self.assertEqual(len(held_people), 3)
            self.assertFalse(fit_people & held_people)
            self.assertEqual(fit_people | held_people, all_people)
        bad_scans = make_synth_scans(with_arrays=False, role="development")
        with self.assertRaises(PermissionError):
            samp.verify_design(self.folds, bad_scans)
        manifest = {
            "role": "training-only", "scan_count": 15, "participant_count": 12,
            "access_flags": {"development": False, "locked_test": False},
            "records": {s.scan_id: {} for s in self.scans},
        }
        self.assertEqual(guard.assert_training_only_scans(self.scans, manifest)["locked_test_access"], False)
        manifest_bad = dict(manifest, access_flags={"development": True, "locked_test": False})
        with self.assertRaises(PermissionError):
            guard.assert_training_only_scans(self.scans, manifest_bad)
        with self.assertRaises(PermissionError):
            guard.assert_training_only_scans(make_synth_scans(False, "locked_test"), manifest)

    def test_bibd_balance_bounds_nesting_budgets_and_seeds(self):
        self.assertTrue(self.design["passed"])
        self.assertEqual(self.design["canonical_allocations"], 192)
        self.assertEqual(self.design["outer_fit_configurations"], 768)
        self.assertEqual(self.design["arm_a_inner_fold_partitions_total"], 1152)
        self.assertEqual(self.design["role_violations"], 0)
        self.assertEqual(self.design["held_overlap"], 0)
        self.assertEqual(self.design["budget_mismatches"], 0)
        for u, (fit_ids, _) in enumerate(self.folds):
            people = sorted({self.by_id[s].participant for s in fit_ids})
            blocks = samp.bibd_blocks(u, people)
            result = samp.verify_bibd(blocks, people)
            self.assertEqual(result["block_count"], 12)
            self.assertEqual(result["appearance_min"], 4)
            self.assertEqual(result["appearance_max"], 4)
            self.assertEqual(result["pair_count"], 36)
            self.assertEqual(result["pair_cooccurrence_min"], 1)
            self.assertEqual(result["pair_cooccurrence_max"], 1)
        # Exact seed serialization/byte-order convention.
        expected_seed = int.from_bytes(hashlib.sha256(b"p5-fold-order|20261221|0").digest()[:8], "big")
        self.assertEqual(samp.deterministic_seed("p5-fold-order", 20261221, 0), expected_seed)
        q_expected = int.from_bytes(hashlib.sha256(b"p5-start|20261221|1|2|sub01").digest()[:8], "big") / float(1 << 64)
        self.assertEqual(samp.start_quantile(1, 2, "sub01"), q_expected)
        self.assertEqual(samp.start_quantile(1, 2, "sub01"), samp.start_quantile(1, 2, "sub01"))
        # Full-support nesting across lengths for every universe/draw/person.
        lengths = (80, 160, 240, 480)
        for u, (fit_ids, _) in enumerate(self.folds):
            people = sorted({self.by_id[s].participant for s in fit_ids})
            for d in range(12):
                for p in people:
                    segs = [samp.segment_bounds(u, d, p, L) for L in lengths]
                    for L, (st, en) in zip(lengths, segs):
                        self.assertEqual(en - st, L)
                        self.assertTrue(0 <= st < en <= 501)
                    for i in range(len(segs)):
                        for j in range(i + 1, len(segs)):
                            self.assertLessEqual(segs[j][0], segs[i][0])
                            self.assertLessEqual(segs[i][1], segs[j][1])
        # Exact budgets and participant/scan counts.
        for alloc in self.allocations.values():
            self.assertEqual(sum(e["length"] for e in alloc["entries"]), alloc["budget"])
            self.assertEqual(len(alloc["entries"]), alloc["n_participants"])
            self.assertEqual(len({e["scan_id"] for e in alloc["entries"]}), alloc["n_participants"])
            self.assertEqual(alloc["frames_per_participant"], cfg.FRAMES_BY_BUDGET_N[alloc["budget"]][alloc["n_participants"]])
        # Matched inner frame budgets.
        for alloc in self.allocations.values():
            people = [e["participant"] for e in alloc["entries"]]
            for fit_people, val_people in samp.inner_fold_partitions(people):
                self.assertEqual(len(fit_people) * alloc["frames_per_participant"] * 3, 2 * alloc["budget"])
                self.assertEqual(len(val_people) * alloc["frames_per_participant"] * 3, alloc["budget"])
        # Inner partition timing edge fixture: invalid role rejected.
        alloc = next(iter(self.allocations.values()))
        bad = dict(self.by_id)
        first_entry = alloc["entries"][0]
        orig = bad[first_entry["scan_id"]]
        bad[first_entry["scan_id"]] = SynthScan(orig.scan_id, orig.participant, "development", orig.features, orig.target)
        with self.assertRaises(PermissionError):
            fit.feature_segments(bad, alloc, "band_power")

    def test_scaler_ridge_and_effective_df_parity(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=(300, 24))
        x[:, 3] = 2.0  # zero-variance column must scale to 1
        y = x @ rng.normal(size=(24, 64)) + 0.05 * rng.normal(size=(300, 64))
        state = fit.prepare_svd(x, y)
        scaler = StandardScaler().fit(x)
        self.assertLess(np.max(np.abs(state["feature_mean"] - scaler.mean_)), 1e-12)
        self.assertLess(np.max(np.abs(state["feature_scale"] - scaler.scale_)), 1e-12)
        self.assertEqual(state["feature_scale"][3], 1.0)
        x_eval = rng.normal(size=(40, 24))
        for alpha_norm in (1e-3, 10.0):
            t = alpha_norm * len(x)
            coef, intercept = fit.ridge_coefficients(state, t)
            ref = SklearnRidge(alpha=t, fit_intercept=True, solver="svd").fit(scaler.transform(x), y)
            self.assertLess(np.max(np.abs(coef - ref.coef_.T)), 1e-8)
            self.assertLess(np.max(np.abs(intercept - ref.intercept_)), 1e-10)
            pred = fit.predict_with_params(x_eval, state["feature_mean"], state["feature_scale"], coef, intercept)
            self.assertLess(np.max(np.abs(pred - ref.predict(scaler.transform(x_eval)))), 1e-8)
        # Effective df trace identity and complexity inversion.
        t = 25.0
        x_small = rng.normal(size=(120, 12))
        y_small = rng.normal(size=(120, 64))
        st = fit.prepare_svd(x_small, y_small)
        df = fit.effective_df(st, t)
        self.assertAlmostEqual(df, float(np.sum(st["singular"] ** 2 / (st["singular"] ** 2 + t))), places=10)
        xs = (x_small - st["feature_mean"]) / st["feature_scale"]
        hat = xs @ np.linalg.inv(xs.T @ xs + t * np.eye(12)) @ xs.T
        self.assertAlmostEqual(df, float(np.trace(hat)), places=6)
        map_a = fit.complexity_mapping(st, 0.01)
        self.assertAlmostEqual(map_a["target_df"], 1.2, places=12)
        self.assertLess(map_a["target_rel_error"], 1e-8)
        self.assertAlmostEqual(map_a["alpha_normalized"] * len(x_small), map_a["alpha_actual"], places=10)
        with self.assertRaises(ValueError):
            fit.solve_alpha_actual_for_df(st, float(st["rank"]) + 1.0)
        # Fixed targets for n_fit 720/1440.
        st720 = fit.prepare_svd(rng.normal(size=(720, 16)), rng.normal(size=(720, 64)))
        m720 = fit.complexity_mapping(st720, 0.01)
        self.assertAlmostEqual(m720["target_df"], 7.2, places=10)
        self.assertLess(m720["target_rel_error"], 1e-8)

    def test_alpha_selection_and_fixed_df_reconstruction(self):
        alloc = samp.build_allocation(0, 0, 720, 3, self.folds, self.scans)
        cut_people = sorted(e["participant"] for e in alloc["entries"])
        selected = fit.arm_a_inner_selection(self.by_id, alloc, "band_power")
        self.assertEqual(selected["inner_fold_count"], 3)
        self.assertEqual(selected["inner_fit_frames_per_fold"], 480)
        self.assertEqual(selected["inner_val_frames_per_fold"], 240)
        self.assertEqual(len(selected["alpha_curve_by_string"]), 11)
        # Independent sklearn reconstruction of all 11 alpha scores for all folds.
        segments = fit.feature_segments(self.by_id, alloc, "band_power")
        grid = [float(a) for a in cfg.ALPHAS_NORMALIZED]
        parts = samp.inner_fold_partitions(cut_people)
        per_alpha = {a: [] for a in grid}
        for fold_idx, (fit_people, val_people) in enumerate(parts):
            self.assertEqual(selected["inner_folds"][fold_idx]["fit_participants"], list(fit_people))
            self.assertEqual(selected["inner_folds"][fold_idx]["val_participants"], list(val_people))
            xf = np.concatenate([segments[p]["x"] for p in fit_people], axis=0)
            yf = np.concatenate([segments[p]["y"] for p in fit_people], axis=0)
            sc = StandardScaler().fit(xf)
            var_in = yf.var(axis=0)
            for a in grid:
                t = a * len(xf)
                model = SklearnRidge(alpha=t, fit_intercept=True, solver="svd").fit(sc.transform(xf), yf)
                vals = []
                for p in val_people:
                    pred = model.predict(sc.transform(segments[p]["x"]))
                    resid = segments[p]["y"] - pred
                    vals.append(float(np.mean(np.mean(resid * resid, axis=0) / var_in)))
                score = float(np.mean(vals))
                per_alpha[a].append(score)
                self.assertAlmostEqual(score, selected["inner_folds"][fold_idx]["alpha_scores_by_string"][str(a)], places=7)
        ind_curve = {str(a): float(np.mean(per_alpha[a])) for a in grid}
        for k in ind_curve:
            self.assertAlmostEqual(ind_curve[k], selected["alpha_curve_by_string"][k], places=7)
        expected_alpha = min(grid, key=lambda a: (ind_curve[str(a)], a))
        self.assertEqual(float(selected["selected_alpha_normalized"]), expected_alpha)
        # Fixed-complexity outer mapping accuracy and arm metadata.
        result = fit.fit_dataset_family(self.by_id, alloc, "band_power")
        for arm in cfg.ARMS:
            self.assertIn(arm, result["arms"])
        meta_cf = result["arms"]["C_fixed_complexity"]["meta"]
        self.assertAlmostEqual(meta_cf["target_df"], 0.01 * 720, places=10)
        self.assertLess(abs(meta_cf["achieved_df"] - meta_cf["target_df"]) / meta_cf["target_df"], 1e-8)
        coef, intercept = fit.ridge_coefficients(
            fit.prepare_svd(
                np.concatenate([fit.feature_segments(self.by_id, alloc, "band_power")[e["participant"]]["x"] for e in alloc["entries"]], axis=0),
                np.concatenate([fit.feature_segments(self.by_id, alloc, "band_power")[e["participant"]]["y"] for e in alloc["entries"]], axis=0),
            ),
            meta_cf["alpha_actual"],
        )
        stored = result["arms"]["C_fixed_complexity"]["arrays"]
        self.assertLess(np.max(np.abs(coef - stored["coef"])), 1e-12)
        self.assertLess(np.max(np.abs(intercept - stored["intercept"])), 1e-12)

    def test_common_reference_denominator_and_prediction_invariance(self):
        # Fit/prediction parameters do not depend on reference variances; only the
        # common-reference metric denominator changes.
        rng = np.random.default_rng(9)
        x = rng.normal(size=(200, 8))
        y = rng.normal(size=(200, 64))
        state = fit.prepare_svd(x, y)
        coef, intercept = fit.ridge_coefficients(state, 10.0)
        probe = rng.normal(size=(30, 8))
        pred1 = fit.predict_with_params(probe, state["feature_mean"], state["feature_scale"], coef, intercept)
        pred2 = fit.predict_with_params(probe, state["feature_mean"], state["feature_scale"], coef.copy(), intercept.copy())
        self.assertEqual(pred1.tobytes(), pred2.tobytes())
        target = rng.normal(size=(30, 64))
        ref_a = np.ones(64) * 0.5
        ref_b = np.ones(64) * 2.0
        mse_roi = np.mean((target - pred1) ** 2, axis=0)
        nmse_a = float(np.mean(mse_roi / ref_a))
        nmse_b = float(np.mean(mse_roi / ref_b))
        self.assertAlmostEqual(nmse_a / nmse_b, 4.0, places=12)
        # Reference variance arrays are computed from all training fit scans only.
        ref = fit.training_reference_variances(self.by_id, self.folds)
        self.assertEqual(set(ref["arrays"]), {f"universe_{u}_{k}" for u in range(4) for k in ("mean", "variance")})
        self.assertEqual(ref["summary"]["0"]["support_frame_count"], 501)

    def test_exact_sign_flip_bootstrap_and_classification(self):
        all_neg = [-0.10, -0.09, -0.08, -0.07, -0.06]
        s = stats.exact_sign_flip(all_neg)
        self.assertEqual(s["pattern_count"], 32)
        self.assertEqual(s["one_sided_count"], 1)
        self.assertAlmostEqual(s["one_sided_p"], 0.03125)
        self.assertAlmostEqual(s["two_sided_p"], 0.0625)
        four_neg = [-0.10, -0.10, -0.10, -0.10, 0.01]
        s4 = stats.exact_sign_flip(four_neg)
        self.assertAlmostEqual(s4["one_sided_p"], 0.0625)
        # Bootstrap multiplicity and whole-participant cluster resampling.
        data = np.asarray([[1.0, 10.0, -2.0], [2.0, 20.0, -1.0], [3.0, 30.0, 0.0], [4.0, 40.0, 1.0], [5.0, 50.0, 2.0]])
        b1 = stats.bootstrap_participant_statistic(data, n_resamples=200, seed=123)
        b2 = stats.bootstrap_participant_statistic(data, n_resamples=200, seed=123)
        self.assertEqual(b1, b2)
        self.assertTrue(b1["participant_level_clusters"])
        self.assertLessEqual(b1["unique_resample_multisets_observed"], 126)
        self.assertEqual(b1["theoretical_unique_multisets"], 126)
        # Row-integrity check via direct custom statistic over resampled rows.
        # (statistic receives resampled data array; compare means of whole rows)
        row_values = data @ np.asarray([1.0, 0.1, -0.5])
        b4 = stats.bootstrap_participant_statistic(
            data,
            statistic=lambda sample: np.mean(sample @ np.asarray([1.0, 0.1, -0.5])),
            n_resamples=50, seed=8,
        )
        b4_repeat = stats.bootstrap_participant_statistic(
            data,
            statistic=lambda sample: np.mean(sample @ np.asarray([1.0, 0.1, -0.5])),
            n_resamples=50, seed=8,
        )
        self.assertEqual(b4, b4_repeat)
        self.assertGreaterEqual(b4["mean"], float(np.min(row_values)) - 1e-12)
        self.assertLessEqual(b4["mean"], float(np.max(row_values)) + 1e-12)
        # Classification categories.
        c1 = stats.classify_internal_result(-0.08, all_neg)
        self.assertEqual(c1["classification"], "INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED")
        self.assertTrue(c1["confirmed"])
        c2 = stats.classify_internal_result(float(np.mean(four_neg)), four_neg)
        self.assertEqual(c2["classification"], "DIRECTIONAL_UNDERPOWERED_OR_DESCRIPTIVE")
        small_neg = [-0.001, -0.001, -0.001, -0.001, -0.001]
        c3 = stats.classify_internal_result(float(np.mean(small_neg)), small_neg)
        self.assertEqual(c3["classification"], "NON_REPLICATION_OR_FAILURE")
        pos = [0.01, 0.01, 0.01, 0.01, 0.01]
        c4 = stats.classify_internal_result(float(np.mean(pos)), pos)
        self.assertEqual(c4["classification"], "NON_REPLICATION_OR_FAILURE")
        c5 = stats.classify_internal_result(float(np.mean(all_neg)), all_neg, blocked=True, technical_reason="fixture")
        self.assertEqual(c5["classification"], "TECHNICAL_INVALID_OR_BLOCKED")
        self.assertFalse(c5["confirmed"])
        # Multi-scan participant macro: equal scan weight within participant and
        # equal participant weight (not weighted by number of scans).
        macro = stats.participant_macro_scores([
            ("sub01-scan01", 0.2),
            ("sub01-scan02", 0.6),
            ("sub02-scan01", 1.0),
        ])
        self.assertEqual(macro, {"sub01": 0.4, "sub02": 1.0})
        with self.assertRaises(ValueError):
            stats.participant_macro_scores([])
        with self.assertRaises(ValueError):
            stats.participant_macro_scores([("sub01-scan01", float("nan"))])

    def test_storage_and_module_fail_closed_defaults(self):
        est = fit.expected_storage_estimate()
        self.assertEqual(est["configs"], 768)
        self.assertGreater(est["artifact_array_bytes_exact"], 200_000_000)
        self.assertLess(est["planned_total_upper_bound_bytes"], 5_000_000_000)
        # Production default Stage C/D/E must fail closed (no P5-B1 auth files).
        for fn in (stage_c.run_stage_c, stage_d.run_stage_d, stage_e.run_stage_e):
            with self.assertRaises(PermissionError):
                fn()
        with self.assertRaises(PermissionError):
            guard.require_future_authorization("C")
        # Regression: Stage B standalone inner solver must use stable SVD,
        # not ill-conditioned covariance/normal equations, at tiny alpha on a
        # low-rank synthetic design (old eigh solver differed ~6e-4 here).
        rng = np.random.default_rng(7)
        n_rows, n_cols = 480, 520
        base = rng.normal(size=(n_rows, 8))
        base -= base.mean(axis=0)
        base /= base.std(axis=0)
        weights = rng.normal(size=(8, n_cols)) / np.sqrt(8.0)
        x_fit = base @ weights + 1e-4 * rng.normal(size=(n_rows, n_cols))
        y_fit = rng.normal(size=(n_rows, 16))
        x_val = rng.normal(size=(30, n_cols))
        t_small = 1e-7 * n_rows
        sc = StandardScaler().fit(x_fit)
        xs = sc.transform(x_fit)
        xvs = sc.transform(x_val)
        y_mean = y_fit.mean(axis=0)
        design = np.vstack([xs, np.sqrt(t_small) * np.eye(n_cols)])
        rhs = np.vstack([y_fit - y_mean, np.zeros((n_cols, y_fit.shape[1]))])
        coef_ref = np.linalg.lstsq(design, rhs, rcond=None)[0]
        ref_pred = xvs @ coef_ref + y_mean
        preds = stage_b._independent_svd_ridge_predictions(
            x_fit, y_fit, [t_small], x_val
        )
        self.assertEqual(len(preds), 1)
        self.assertLess(float(np.max(np.abs(preds[0] - ref_pred))), 1e-6)
        self.assertTrue(np.isfinite(preds[0]).all())
        # Missing readiness receipt must stop Stage A (no fitting executed).
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(common, "READINESS_DIR", Path(td)):
                with self.assertRaises(PermissionError):
                    common.require_readiness_receipt()
        # Guarded loader refuses paths outside the allowed private root before data access.
        with tempfile.TemporaryDirectory() as td:
            allowed = Path(td) / "allowed"
            allowed.mkdir()
            outside = Path(td) / "outside_manifest_private.json"
            with self.assertRaises(PermissionError):
                guard.load_training_scans_guarded(outside, allowed_root=allowed)

    def test_synthetic_stage_c_d_e_fixture_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str)
            private_root = td / "private"
            private_root.mkdir()
            eval_cfg = {
                "schema": "p5b1-evaluation-freeze-v1",
                "stage": "P5-B1",
                "status": "SYNTHETIC_FIXTURE_NOT_AUTHORIZATION",
                "participant_count": 5,
                "scan_count": 8,
                "frame_count_per_scan": 4,
                "roi_count": 64,
                "support_frames_inclusive": [0, 1],
                "support_frame_count": 2,
                "feature_dimensions": {"band_power": 4, "pretrained_cbramod": 5},
                "expected_frozen_fit_artifact_count": 16,
                "expected_outer_configurations": 16,
                "expected_universes": 1,
                "expected_draws": 1,
                "budgets": [720, 1440],
                "primary_budget": 1440,
                "supporting_budget": 720,
                "n_participants": [3, 9],
                "families": ["band_power", "pretrained_cbramod"],
                "arms": ["A_selected_alpha", "C_fixed_complexity"],
                "bootstrap_seed": 20261221,
                "bootstrap_resamples": 100,
                "trigger_step_samples": 420,
                "trigger_step_atol": 2,
            }
            config_path = td / "fixture_eval_config.json"
            config_path.write_text(json.dumps(eval_cfg, sort_keys=True, indent=2) + "\n")
            scan_ids = ["sub01-scan01", "sub01-scan02", "sub02-scan01", "sub02-scan02", "sub03-scan01", "sub03-scan02", "sub04-scan01", "sub05-scan01"]
            allowlist = {
                "schema": "p5b1-locked-test-allowlist-v1",
                "role": "locked_test", "scope": "locked-test-only",
                "scan_ids": scan_ids, "scan_count": 8, "participant_count": 5,
            }
            allowlist_path = private_root / "p5b1_locked_test_allowlist_private.json"
            allowlist_path.write_text(json.dumps(allowlist, indent=2) + "\n")
            allow_sha = guard.sha256_file(allowlist_path)
            # Synthetic frozen fit manifest with 16 artifacts (tiny fixture dims).
            fit_root = private_root / "run_01"
            fit_artifacts_dir = fit_root / "fit_artifacts"
            fit_artifacts_dir.mkdir(parents=True)
            rng = np.random.default_rng(20261221)
            entries = {}
            for budget in (720, 1440):
                for n in (3, 9):
                    for fam, dim in (("band_power", 4), ("pretrained_cbramod", 5)):
                        for arm in ("A_selected_alpha", "C_fixed_complexity"):
                            artifact_id = f"fixture-u0-d00-b{budget}-n{n}-{fam}-{arm}"
                            arrays = {
                                "feature_mean": rng.normal(size=(dim,)).astype(np.float64),
                                "feature_scale": np.abs(rng.normal(size=(dim,))) + 0.5,
                                "coef": rng.normal(size=(dim, 64)).astype(np.float64),
                                "intercept": rng.normal(size=(64,)).astype(np.float64),
                                "outer_singular_values": rng.normal(size=(min(budget, dim),)).astype(np.float64),
                            }
                            art_path = fit_artifacts_dir / f"{artifact_id}.npz"
                            with art_path.open("wb") as stream:
                                np.savez(stream, **arrays)
                            entries[artifact_id] = {
                                "config_id": f"fixture|{budget}|{n}|{fam}|{arm}",
                                "artifact_id": artifact_id,
                                "dataset_id": "fixture-u0-d00",
                                "universe": 0, "draw": 0, "budget": budget,
                                "n_participants": n, "family": fam, "arm": arm,
                                "allocation_key": "a" * 64,
                                "artifact_file": f"fit_artifacts/{artifact_id}.npz",
                                "artifact_sha256": guard.sha256_file(art_path),
                                "artifact_bytes": int(art_path.stat().st_size),
                                "alpha_normalized": 1.0,
                                "alpha_actual": 1.0 * budget,
                                "achieved_df": 10.0,
                                "effective_df_fraction": 10.0 / budget,
                                "target_df": (0.01 * budget if arm == "C_fixed_complexity" else None),
                                "selection": {"inner_folds": [], "alpha_curve_by_string": {}, "selected_alpha_normalized": 1.0, "inner_fold_count": 3, "alpha_grid_normalized": [], "inner_fit_frames_per_fold": 0, "inner_val_frames_per_fold": 0, "inner_fold_best_agrees_with_selected_fraction": 0.0, "tie_break": "lowest normalized alpha"},
                            }
            ref_path = fit_root / "reference_variances_private.npz"
            with ref_path.open("wb") as stream:
                np.savez(stream, universe_0_mean=np.zeros(64), universe_0_variance=np.ones(64))
            fit_manifest = {
                "schema": "p5b0-fit-manifest-private-v1",
                "entries": entries,
                "reference_variances_sha256": guard.sha256_file(ref_path),
                "reference_variances_file": "reference_variances_private.npz",
            }
            fit_manifest_path = fit_root / "fit_manifest_private.json"
            fit_manifest_path.write_text(json.dumps(fit_manifest, indent=2, sort_keys=True) + "\n")
            fit_manifest_sha = guard.sha256_file(fit_manifest_path)

            def write_auth_and_readiness(prediction_manifest_sha: str | None = None):
                future_code_hashes = {name: guard.sha256_file(P5_DIR / name) for name in guard.FUTURE_STAGE_CODE_FILES}
                auth = {
                    "schema": "p5b1-authorization-v1", "stage": "P5-B1",
                    "locked_test_access_authorized": True,
                    "authorization_id": "synthetic-fixture-only",
                    "approved_stages": ["C", "D", "E"],
                    "role_scope": "locked_test_only",
                    "protocol_config_sha256": guard.sha256_file(config_path),
                    "training_execution_receipt_sha256": "b" * 64,
                    "frozen_fit_manifest_sha256": fit_manifest_sha,
                    "allowlist_sha256": allow_sha,
                }
                readiness = {
                    "schema": "p5b1-readiness-receipt-v1", "stage": "P5-B1",
                    "readiness_verdict": "PASS", "locked_test_access_authorized": True,
                    "protocol_config_sha256": guard.sha256_file(config_path),
                    "training_execution_receipt_sha256": "b" * 64,
                    "frozen_fit_manifest_sha256": fit_manifest_sha,
                    "allowlist_sha256": allow_sha,
                    "independent_verification_verdict": "PASS",
                    "code_sha256": future_code_hashes,
                }
                if prediction_manifest_sha is not None:
                    auth["prediction_manifest_sha256"] = prediction_manifest_sha
                    readiness["prediction_manifest_sha256"] = prediction_manifest_sha
                auth_path = private_root / "p5b1_authorization_private.json"
                readiness_path = private_root / "p5b1_readiness_receipt_private.json"
                auth_path.write_text(json.dumps(auth, indent=2, sort_keys=True) + "\n")
                readiness_path.write_text(json.dumps(readiness, indent=2, sort_keys=True) + "\n")
                return auth_path, readiness_path

            auth_path, readiness_path = write_auth_and_readiness()
            # Missing/stale/outside-root authorization material fails closed.
            for missing_label, kwargs in (
                ("missing_auth", {"auth_path": private_root / "missing_auth.json"}),
                ("missing_readiness", {"readiness_path": private_root / "missing_readiness.json"}),
                ("missing_allowlist", {"allowlist_path": private_root / "missing_allowlist.json"}),
            ):
                call_kwargs = {
                    "config_path": config_path, "auth_path": auth_path,
                    "readiness_path": readiness_path, "allowlist_path": allowlist_path,
                    "private_root": private_root,
                }
                call_kwargs.update(kwargs)
                with self.assertRaises(PermissionError, msg=missing_label):
                    guard.require_future_authorization("C", **call_kwargs)
            stale_readiness = json.loads(readiness_path.read_text())
            stale_readiness["code_sha256"]["p5b0_guard.py"] = "0" * 64
            stale_readiness_path = private_root / "stale_readiness.json"
            stale_readiness_path.write_text(json.dumps(stale_readiness, indent=2) + "\n")
            with self.assertRaises(PermissionError):
                guard.require_future_authorization(
                    "C", config_path=config_path, auth_path=auth_path,
                    readiness_path=stale_readiness_path, allowlist_path=allowlist_path,
                    private_root=private_root,
                )
            bad_config_auth = json.loads(auth_path.read_text())
            bad_config_auth["protocol_config_sha256"] = "0" * 64
            bad_config_auth_path = private_root / "bad_config_auth.json"
            bad_config_auth_path.write_text(json.dumps(bad_config_auth, indent=2) + "\n")
            with self.assertRaises(PermissionError):
                guard.require_future_authorization(
                    "C", config_path=config_path, auth_path=bad_config_auth_path,
                    readiness_path=readiness_path, allowlist_path=allowlist_path,
                    private_root=private_root,
                )
            outside_auth_path = td / "outside_auth.json"
            outside_auth_path.write_text(json.dumps(json.loads(auth_path.read_text()), indent=2) + "\n")
            with self.assertRaises(PermissionError):
                guard.require_future_authorization(
                    "C", config_path=config_path, auth_path=outside_auth_path,
                    readiness_path=readiness_path, allowlist_path=allowlist_path,
                    private_root=private_root,
                )
            # Synthetic records for Stage C.
            records = []
            for idx, sid in enumerate(scan_ids):
                person = sid.split("-", 1)[0]
                rr = np.random.default_rng(1000 + idx)
                records.append({
                    "scan_id": sid, "participant": person, "role": "locked_test",
                    "frames": np.arange(4, dtype=np.int64),
                    "triggers": np.arange(4, dtype=np.int64) * 420 + 3200,
                    "features": {
                        "band_power": rr.normal(size=(4, 4)),
                        "pretrained_cbramod": rr.normal(size=(4, 5)),
                    },
                    "target": np.ones((4, 64), dtype=np.float64) * 0.5,
                })
            c_out = private_root / "stage_c_out"
            c_receipt = stage_c.run_stage_c(
                config_path=config_path, auth_path=auth_path, readiness_path=readiness_path,
                allowlist_path=allowlist_path, private_root=private_root,
                data_loader=lambda _ids: records, output_dir=c_out,
            )
            self.assertEqual(c_receipt["counts"]["scans"], 8)
            # Unauthorized role in synthetic fixture fails closed and records
            # technical-failure/exposure status without silent rerun/replacement.
            bad_records = [dict(r) for r in records]
            bad_records[0]["role"] = "development"
            with self.assertRaises(stage_c.StageCQualificationError):
                stage_c.run_stage_c(
                    config_path=config_path, auth_path=auth_path, readiness_path=readiness_path,
                    allowlist_path=allowlist_path, private_root=private_root,
                    data_loader=lambda _ids: bad_records, output_dir=private_root / "stage_c_bad",
                )
            failure_receipt = json.loads((private_root / "stage_c_bad" / "qualification_failed_private.json").read_text())
            self.assertTrue(failure_receipt["technical_failure_exposure_recorded"])
            self.assertTrue(failure_receipt["data_loader_invoked"])
            self.assertTrue(failure_receipt["no_silent_rerun_or_replacement"])
            self.assertFalse(failure_receipt["outcome_dependent_exclusions"])
            # Stage D prediction generation from feature-only archive.
            d_out = private_root / "stage_d_out"
            d_receipt = stage_d.run_stage_d(
                config_path=config_path, fit_manifest_path=fit_manifest_path,
                feature_archive_path=c_out / "qualified_test_features_private.npz",
                qualification_receipt_path=c_out / "qualification_receipt_private.json",
                auth_path=auth_path, readiness_path=readiness_path,
                allowlist_path=allowlist_path, private_root=private_root,
                output_dir=d_out,
            )
            self.assertEqual(d_receipt["prediction_file_count"], 16)
            d_manifest = json.loads((d_out / "prediction_manifest_private.json").read_text())
            self.assertFalse(d_manifest["target_read"])
            self.assertFalse(d_manifest["target_archive_read"])
            self.assertTrue(d_manifest["one_shot_ready"])
            # Prediction stage rejects target-bearing feature archive.
            bad_feat = c_out / "bad_target_bearing_features_private.npz"
            with np.load(c_out / "qualified_test_features_private.npz", allow_pickle=False) as z:
                arrays = {k: z[k] for k in z.files}
            arrays["target|sub01-scan01"] = np.zeros((4, 64))
            with bad_feat.open("wb") as stream:
                np.savez(stream, **arrays)
            bad_qual = json.loads((c_out / "qualification_receipt_private.json").read_text())
            bad_qual["feature_archive"] = {"path": str(bad_feat), "sha256": guard.sha256_file(bad_feat), "bytes": bad_feat.stat().st_size}
            bad_qual_path = c_out / "bad_qualification_receipt.json"
            bad_qual_path.write_text(json.dumps(bad_qual, indent=2) + "\n")
            with self.assertRaises(PermissionError):
                stage_d.run_stage_d(
                    config_path=config_path, fit_manifest_path=fit_manifest_path,
                    feature_archive_path=bad_feat,
                    qualification_receipt_path=bad_qual_path,
                    auth_path=auth_path, readiness_path=readiness_path,
                    allowlist_path=allowlist_path, private_root=private_root,
                    output_dir=private_root / "stage_d_bad",
                )
            # Stage E requires prediction manifest hash bound in auth/readiness.
            pred_manifest_path = d_out / "prediction_manifest_private.json"
            with self.assertRaises(PermissionError):
                stage_e.run_stage_e(
                    config_path=config_path, prediction_manifest_path=pred_manifest_path,
                    target_archive_path=c_out / "qualified_test_targets_private.npz",
                    qualification_receipt_path=c_out / "qualification_receipt_private.json",
                    fit_manifest_path=fit_manifest_path,
                    reference_variances_path=ref_path,
                    auth_path=auth_path, readiness_path=readiness_path,
                    allowlist_path=allowlist_path, private_root=private_root,
                    output_dir=private_root / "stage_e_unbound",
                )
            auth_path, readiness_path = write_auth_and_readiness(guard.sha256_file(pred_manifest_path))
            e_out = private_root / "stage_e_out"
            e_receipt = stage_e.run_stage_e(
                config_path=config_path, prediction_manifest_path=pred_manifest_path,
                target_archive_path=c_out / "qualified_test_targets_private.npz",
                qualification_receipt_path=c_out / "qualification_receipt_private.json",
                fit_manifest_path=fit_manifest_path,
                reference_variances_path=ref_path,
                auth_path=auth_path, readiness_path=readiness_path,
                allowlist_path=allowlist_path, private_root=private_root,
                output_dir=e_out,
            )
            result = e_receipt["result"]
            self.assertTrue(result["one_shot"])
            self.assertTrue(result["target_read_after_prediction_freeze"])
            self.assertEqual(result["primary"]["participant_count"], 5)
            self.assertEqual(result["primary"]["exact_sign_flip"]["pattern_count"], 32)
            self.assertIn(result["classification"]["classification"], {
                "INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED",
                "DIRECTIONAL_UNDERPOWERED_OR_DESCRIPTIVE",
                "NON_REPLICATION_OR_FAILURE",
            })
            # Altered target archive fails closed before scoring.
            bad_target = c_out / "bad_targets_private.npz"
            with np.load(c_out / "qualified_test_targets_private.npz", allow_pickle=False) as z:
                t_arrays = {k: z[k] for k in z.files}
            t_arrays["target|sub01-scan01"] = t_arrays["target|sub01-scan01"] + 1.0
            with bad_target.open("wb") as stream:
                np.savez(stream, **t_arrays)
            with self.assertRaises(PermissionError):
                stage_e.run_stage_e(
                    config_path=config_path, prediction_manifest_path=pred_manifest_path,
                    target_archive_path=bad_target,
                    qualification_receipt_path=c_out / "qualification_receipt_private.json",
                    fit_manifest_path=fit_manifest_path,
                    reference_variances_path=ref_path,
                    auth_path=auth_path, readiness_path=readiness_path,
                    allowlist_path=allowlist_path, private_root=private_root,
                    output_dir=private_root / "stage_e_bad_target",
                )
            # Altered/stale prediction hash must fail closed.
            auth_bad = json.loads(auth_path.read_text())
            auth_bad["prediction_manifest_sha256"] = "0" * 64
            auth_bad_path = private_root / "p5b1_authorization_bad_private.json"
            auth_bad_path.write_text(json.dumps(auth_bad, indent=2) + "\n")
            with self.assertRaises(PermissionError):
                stage_e.run_stage_e(
                    config_path=config_path, prediction_manifest_path=pred_manifest_path,
                    target_archive_path=c_out / "qualified_test_targets_private.npz",
                    qualification_receipt_path=c_out / "qualification_receipt_private.json",
                    fit_manifest_path=fit_manifest_path, reference_variances_path=ref_path,
                    auth_path=auth_bad_path, readiness_path=readiness_path,
                    allowlist_path=allowlist_path, private_root=private_root,
                    output_dir=private_root / "stage_e_bad",
                )
            # Altered allowlist hash fails guard.
            allow_bad = dict(allowlist)
            allow_bad["scan_ids"] = scan_ids[:-1] + ["sub05-scan02"]
            allow_bad_path = private_root / "p5b1_locked_test_allowlist_bad_private.json"
            allow_bad_path.write_text(json.dumps(allow_bad, indent=2) + "\n")
            with self.assertRaises(PermissionError):
                guard.require_future_authorization(
                    "C", config_path=config_path, auth_path=auth_path,
                    readiness_path=readiness_path, allowlist_path=allow_bad_path,
                    private_root=private_root,
                )
            # Unexpected pre-existing output file causes fail closed at Stage D/E.
            d_out_nonempty = private_root / "stage_d_nonempty"
            d_out_nonempty.mkdir()
            (d_out_nonempty / "unexpected.txt").write_text("x")
            with self.assertRaises(FileExistsError):
                stage_d.run_stage_d(
                    config_path=config_path, fit_manifest_path=fit_manifest_path,
                    feature_archive_path=c_out / "qualified_test_features_private.npz",
                    qualification_receipt_path=c_out / "qualification_receipt_private.json",
                    auth_path=auth_path, readiness_path=readiness_path,
                    allowlist_path=allowlist_path, private_root=private_root,
                    output_dir=d_out_nonempty,
                )
            # Verify default production paths do not exist (no authorization installed).
            self.assertFalse((cfg.PRIVATE_ROOT / "p5b1_authorization_private.json").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
