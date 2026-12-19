"""Synthetic-only regression tests; no project data or checkpoints are loaded."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.signal import butter, freqz
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from core import (
    ALPHAS_NORMALIZED, Scan, apply_target_operator, banded_candidate_scores,
    banded_candidate_scores_cross_operator, banded_candidate_scores_reused_svd,
    common_support, fit_banded_ridge, fit_single_ridge, impulse_guard,
    interaction_did, outer_folds, participant_macro, relative_improvement,
    ridge_grid_predictions_cross_operator, ridge_grid_predictions_reused_svd,
    scan_metrics, shift_source_without_wrap,
    training_scale, validate_scan_contract,
)
from runner import (_macro_validation_score, _native_then_filter_score,
                    enforce_serialized_result_cap, main, run_experiment,
                    run_synthetic_smoke, synthetic_scans)
from archive import verify_resume


HIMALAYA = Path(__file__).resolve().parents[4] / "upstream" / "himalaya"


class BandedRidgeAdapterRegression(unittest.TestCase):
    def test_solver_intercept_return_contract_is_consumed(self):
        rng = np.random.default_rng(5)
        x1 = rng.normal(size=(120, 4))
        x2 = rng.normal(size=(120, 3))
        y = (x1[:, :1] + 0.5 * x2[:, 1:2])
        gammas = np.array([[0.5, 0.5], [0.9, 0.1], [0.1, 0.9]])
        scores = banded_candidate_scores(
            [x1[:100], x2[:100]], [x1[100:], x2[100:]], y[:100], y[100:],
            [0.01], gammas, y[:100].var(axis=0), HIMALAYA)
        self.assertEqual(scores.shape, (3, 1, 1))
        self.assertTrue(np.isfinite(scores).all())

    def test_participant_macro_aggregation_checks_scan_identity(self):
        rows = [("sub01-scan1", "sub01", 0.4), ("sub02-scan1", "sub02", 0.6)]
        self.assertAlmostEqual(_macro_validation_score(rows), 0.5)

    def test_reused_svd_matches_official_himalaya_full_gamma_alpha_score_tensor(self):
        rng = np.random.default_rng(20261214)
        x1 = rng.normal(size=(180, 7)); x2 = rng.normal(size=(180, 5))
        y = x1[:, :2] @ np.array([[0.5, -0.2], [0.3, 0.7]]) + 0.2 * rng.normal(size=(180, 2))
        gamma = np.array([[0.5, 0.5], [0.9, 0.1], [0.1, 0.9], [0.25, 0.75]])
        alphas = (1e-3, 1e-1, 10.0)
        variance = y[:140].var(axis=0)
        reference = banded_candidate_scores([x1[:140], x2[:140]], [x1[140:], x2[140:]],
                                            y[:140], y[140:], alphas, gamma, variance, HIMALAYA)
        optimized = banded_candidate_scores_reused_svd(
            [x1[:140], x2[:140]], [x1[140:], x2[140:]],
            y[:140], y[140:], alphas, gamma, variance)
        np.testing.assert_allclose(optimized, reference, atol=2e-10, rtol=2e-10)
        self.assertEqual(np.argmin(optimized.mean(axis=2)), np.argmin(reference.mean(axis=2)))

    def test_reused_svd_preserves_deterministic_near_tied_candidate_order(self):
        rng = np.random.default_rng(47)
        x1 = rng.normal(size=(100, 3)); x2 = rng.normal(size=(100, 2))
        y = np.zeros((100, 2), dtype=np.float64)
        gamma = np.array([[0.5, 0.5], [0.5, 0.5], [0.500000000001, 0.499999999999]])
        alphas = (1e-3, 1e-2, 1e-1)
        variance = np.ones(2)
        reference = banded_candidate_scores([x1[:80], x2[:80]], [x1[80:], x2[80:]],
                                            y[:80], y[80:], alphas, gamma, variance, HIMALAYA)
        optimized = banded_candidate_scores_reused_svd(
            [x1[:80], x2[:80]], [x1[80:], x2[80:]], y[:80], y[80:], alphas, gamma, variance)
        np.testing.assert_allclose(optimized, reference, atol=2e-10, rtol=2e-10)
        self.assertEqual(np.argmin(optimized.mean(axis=2)), np.argmin(reference.mean(axis=2)))


class OperatorTests(unittest.TestCase):
    def test_official_filter_coefficients_and_forward_backward_response(self):
        fs = 1 / 2.1
        cutoff = 0.15
        b, a = butter(5, cutoff / (fs / 2), btype="low", analog=False)
        from core import butter_coefficients
        actual = butter_coefficients(cutoff, fs)
        np.testing.assert_array_equal(actual[0], b)
        np.testing.assert_array_equal(actual[1], a)
        w, h = freqz(b, a, worN=32768, fs=fs)
        index = np.argmin(abs(w - cutoff))
        self.assertLess(abs(abs(h[index]) ** 2 - 0.5), 0.01)

    def test_identity_constant_impulse_guard_and_common_support(self):
        y = np.ones((567, 2))
        np.testing.assert_array_equal(apply_target_operator(y, 0), y)
        for q in (0.15, 0.10, 0.05):
            np.testing.assert_allclose(apply_target_operator(y, q), y, atol=2e-12, rtol=0)
        guard, radii = impulse_guard((0.0, 0.15, 0.10, 0.05))
        self.assertEqual(radii, {"0.0": 0, "0.15": 18, "0.1": 18, "0.05": 32})
        self.assertEqual(guard, 33)
        support = common_support(567, guard)
        self.assertEqual((support[0], support[-1], len(support)), (33, 533, 501))

    def test_shift_does_not_wrap(self):
        x = np.arange(10)[:, None]
        support = np.arange(3, 7)
        np.testing.assert_array_equal(shift_source_without_wrap(x, support, 2)[:, 0], [5, 6, 7, 8])
        with self.assertRaises(IndexError):
            shift_source_without_wrap(x, np.arange(8, 10), 1)


class SplitAndMetricTests(unittest.TestCase):
    def test_p0_grouped_fold_assignment_and_disjointness(self):
        ids = ([f"sub{p:02d}-scan{s}" for p in range(1, 4) for s in (1, 2)] +
               [f"sub{p:02d}-scan1" for p in range(4, 13)])
        folds = outer_folds(ids, seed=42)
        expected_people = sorted({x.split("-", 1)[0] for x in ids})
        perm = np.random.default_rng(42).permutation(expected_people).tolist()
        for i, (fit, held) in enumerate(folds):
            self.assertEqual({x.split("-", 1)[0] for x in held}, set(perm[i*3:(i+1)*3]))
            self.assertFalse({x.split("-", 1)[0] for x in fit} & {x.split("-", 1)[0] for x in held})

    def test_role_and_alignment_guards_reject_unauthorized_or_malformed_inputs(self):
        scan = synthetic_scans()[0]
        bad = Scan(scan.scan_id, scan.participant, "dev", scan.features, scan.target)
        with self.assertRaises(PermissionError):
            validate_scan_contract([bad])
        with self.assertRaises(ValueError):
            validate_scan_contract([scan, scan])
        bad_features = dict(scan.features)
        bad_features["band_power"] = bad_features["band_power"][:-1]
        with self.assertRaises(ValueError):
            validate_scan_contract([Scan(scan.scan_id, scan.participant, "train", bad_features, scan.target)])

    def test_training_normalization_and_complete_scan_metric_reference(self):
        yfit = np.array([[0., 2.], [2., 4.], [4., 6.]])
        mean, var = training_scale([yfit], np.arange(3))
        y = np.array([[0., 1.], [1., 2.], [2., 3.]])
        pred = y + 0.5
        m = scan_metrics(pred, y, mean, var)
        expected_mse = np.mean((pred-y)**2, axis=0).mean()
        expected_nmse = np.mean(np.mean((pred-y)**2, axis=0) / var)
        self.assertAlmostEqual(m["mse"], expected_mse)
        self.assertAlmostEqual(m["normalized_mse"], expected_nmse)
        self.assertAlmostEqual(m["rmse"], np.sqrt(expected_mse))
        with self.assertRaises(ValueError):
            training_scale([np.ones((5, 2))], np.arange(5))

    def test_participant_macro_scan_weighting_and_screening_directions(self):
        rows = []
        for sid, person, value in (("sub01-scan1", "sub01", 1.),
                                   ("sub01-scan2", "sub01", 3.),
                                   ("sub02-scan1", "sub02", 8.)):
            rows.append((sid, person, {"mse": value, "normalized_mse": value,
                                       "rmse": value, "pearson_r": 0.,
                                       "r2_evaluation_mean": 0., "r2_training_mean": 0.,
                                       "target_variance": 1., "residual_variance": 1.,
                                       "prediction_variance": 1., "bias": 0.,
                                       "residual_spectral_energy_0_00_0_05": 1.,
                                       "residual_spectral_energy_0_05_0_10": 1.,
                                       "residual_spectral_energy_0_10_0_15": 1.,
                                       "residual_spectral_energy_0_15_nyquist": 1.}))
        result = participant_macro(rows)
        self.assertAlmostEqual(result["mse"], (2. + 8.) / 2.)
        self.assertAlmostEqual(interaction_did(.9, .8, .7, .6), 0.)
        self.assertAlmostEqual(relative_improvement(1., .98), .02)
        with self.assertRaises(ValueError):
            relative_improvement(0., 0.2)


class ReadoutTests(unittest.TestCase):
    def test_single_ridge_matches_independent_sklearn_reference(self):
        rng = np.random.default_rng(17)
        x = rng.normal(size=(90, 5)); y = rng.normal(size=(90, 4)); xt = rng.normal(size=(13, 5))
        alpha = 0.03
        actual = fit_single_ridge(x, y, xt, alpha)
        scaler = StandardScaler().fit(x)
        ref = Ridge(alpha=alpha * len(x), fit_intercept=True, solver="svd")
        ref.fit(scaler.transform(x), y)
        np.testing.assert_allclose(actual, ref.predict(scaler.transform(xt)), atol=1e-11, rtol=1e-11)

    def test_reused_svd_ridge_grid_matches_sklearn_for_every_alpha(self):
        rng = np.random.default_rng(20261215)
        x = rng.normal(size=(180, 17)); y = rng.normal(size=(180, 6))
        evals = {"a": rng.normal(size=(31, 17)), "b": rng.normal(size=(27, 17))}
        alphas = (1e-7, 1e-4, 0.01, 1.0, 100.0)
        got = ridge_grid_predictions_reused_svd(x, y, evals, alphas)
        scaler = StandardScaler().fit(x)
        for alpha in alphas:
            ref = Ridge(alpha=alpha * len(y), fit_intercept=True, solver="svd").fit(
                scaler.transform(x), y)
            for key in evals:
                np.testing.assert_allclose(got[alpha][key],
                                           ref.predict(scaler.transform(evals[key])),
                                           atol=2e-10, rtol=2e-10)

    def test_reused_svd_ridge_grid_constant_target_tie_is_alpha_order_invariant(self):
        rng = np.random.default_rng(19)
        x = rng.normal(size=(70, 8)); y = np.ones((70, 3)) * np.array([1., 2., 3.])
        xe = rng.normal(size=(11, 8)); alphas = (1e-7, 1e-3, 1., 1e3)
        result = ridge_grid_predictions_reused_svd(x, y, {"eval": xe}, alphas)
        for alpha in alphas:
            np.testing.assert_allclose(result[alpha]["eval"], np.tile(y.mean(0), (len(xe), 1)),
                                       atol=2e-14, rtol=2e-14)

    def test_banded_fit_matches_independent_weighted_ridge_and_group_specificity(self):
        rng = np.random.default_rng(23)
        x1 = rng.normal(size=(140, 3)); x2 = rng.normal(size=(140, 2))
        y = (x1[:, :1] @ np.array([[2.0]]) + 0.05 * rng.normal(size=(140, 1)))
        g = np.array([0.8, 0.2]); alpha = 0.01
        actual = fit_banded_ridge([x1[:110], x2[:110]], [x1[110:], x2[110:]],
                                  y[:110], g, alpha, HIMALAYA)
        s1 = StandardScaler().fit(x1[:110]); s2 = StandardScaler().fit(x2[:110])
        z = np.concatenate([s1.transform(x1[:110])*np.sqrt(g[0]),
                            s2.transform(x2[:110])*np.sqrt(g[1])], axis=1)
        zt = np.concatenate([s1.transform(x1[110:])*np.sqrt(g[0]),
                             s2.transform(x2[110:])*np.sqrt(g[1])], axis=1)
        ref = Ridge(alpha=alpha*110, fit_intercept=True, solver="svd").fit(z, y[:110])
        np.testing.assert_allclose(actual, ref.predict(zt).reshape(-1, 1), atol=1e-9, rtol=1e-9)
        candidates = np.array([[0.5, 0.5], [0.95, 0.05], [0.05, 0.95]])
        scores = banded_candidate_scores([x1[:110], x2[:110]], [x1[110:], x2[110:]],
                                         y[:110], y[110:], [alpha], candidates,
                                         y[:110].var(0), HIMALAYA)
        self.assertLess(scores[1, 0, 0], scores[2, 0, 0])

    def test_tied_two_block_penalty_is_ordinary_ridge_with_rescaled_alpha(self):
        rng = np.random.default_rng(29)
        x1 = rng.normal(size=(80, 2)); x2 = rng.normal(size=(80, 4)); y = rng.normal(size=(80, 2))
        g = np.array([0.5, 0.5]); alpha = 0.2
        got = fit_banded_ridge([x1[:60], x2[:60]], [x1[60:], x2[60:]], y[:60], g, alpha, HIMALAYA)
        s1 = StandardScaler().fit(x1[:60]); s2 = StandardScaler().fit(x2[:60])
        x = np.concatenate([s1.transform(x1[:60]), s2.transform(x2[:60])], axis=1)
        xt = np.concatenate([s1.transform(x1[60:]), s2.transform(x2[60:])], axis=1)
        ref = Ridge(alpha=(alpha/0.5)*60, fit_intercept=True, solver="svd").fit(x, y[:60])
        np.testing.assert_allclose(got, ref.predict(xt), atol=1e-9, rtol=1e-9)


class ScientificControlTests(unittest.TestCase):
    def test_native_then_filter_normalizes_against_transformed_training_targets(self):
        train = [np.arange(567, dtype=np.float64)[:, None],
                 (2 * np.arange(567, dtype=np.float64) + 10)[:, None]]
        prediction = train[0].copy()
        q_target = apply_target_operator(train[0], 0.05)
        q_prediction = apply_target_operator(prediction, 0.05)
        support = common_support(567, 33)
        mean, variance = training_scale([apply_target_operator(y, 0.05) for y in train], support)
        expected = scan_metrics(q_prediction[support], q_target[support], mean, variance)
        actual = _native_then_filter_score(prediction, q_target, train, 0.05, support)
        self.assertAlmostEqual(actual["normalized_mse"], expected["normalized_mse"])

    def test_identity_prediction_path_is_exactly_native_scoring(self):
        rng = np.random.default_rng(19)
        train = [rng.normal(size=(567, 3)), rng.normal(size=(567, 3))]
        prediction = rng.normal(size=(567, 3))
        target = rng.normal(size=(567, 3))
        support = common_support(567, 33)
        mean, variance = training_scale(train, support)
        expected = scan_metrics(prediction[support], target[support], mean, variance)
        actual = _native_then_filter_score(prediction, target, train, 0.0, support)
        self.assertEqual(set(actual), set(expected))
        for key in expected:
            if key == "roi_mse":
                np.testing.assert_allclose(actual[key], expected[key], atol=0, rtol=0)
            else:
                self.assertEqual(actual[key], expected[key], key)

    def test_synthetic_saved_prediction_artifact_replays_metrics(self):
        rng = np.random.default_rng(23)
        target = rng.normal(size=(80, 4))
        prediction = target * 0.35 + rng.normal(scale=0.2, size=target.shape)
        train_mean = rng.normal(size=4)
        train_variance = rng.uniform(0.5, 2.0, size=4)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic_predictions.npz"
            np.savez_compressed(path, prediction=prediction, target=target,
                                train_mean=train_mean, train_variance=train_variance)
            with np.load(path, allow_pickle=False) as archive:
                replay = scan_metrics(archive["prediction"], archive["target"],
                                      archive["train_mean"], archive["train_variance"])
        residual = target - prediction
        mse_by_roi = np.mean(residual ** 2, axis=0)
        independent_nmse = np.mean(mse_by_roi / train_variance)
        self.assertAlmostEqual(replay["normalized_mse"], independent_nmse, places=14)
        self.assertAlmostEqual(replay["mse"], float(mse_by_roi.mean()), places=14)

    def test_runner_rejects_real_data_mode(self):
        with self.assertRaises(SystemExit):
            main(["--mode", "real"])

    def test_smoothing_rank_change_is_explained_by_residual_spectral_structure(self):
        t = np.arange(567)*2.1
        low = np.sin(2*np.pi*0.02*t)
        high = 2*np.sin(2*np.pi*0.18*t)
        y = (low+high)[:, None]
        pred_low = low[:, None]
        pred_high = high[:, None]
        native_low_error = np.mean((y-pred_low)**2)
        native_high_error = np.mean((y-pred_high)**2)
        qy = apply_target_operator(y, 0.05)
        qlow = apply_target_operator(pred_low, 0.05)
        qhigh = apply_target_operator(pred_high, 0.05)
        self.assertLess(native_high_error, native_low_error)
        self.assertLess(np.mean((qy-qlow)**2), np.mean((qy-qhigh)**2))
        # Native residual for pred_low is dominated by high-frequency energy.
        residual = y-pred_low
        f = np.fft.rfftfreq(len(residual), d=2.1)
        p = abs(np.fft.rfft(residual[:, 0]))**2
        self.assertGreater(p[f > 0.1].sum(), p[f <= 0.1].sum())

    def test_operator_that_preserves_ranking_does_not_create_an_interaction(self):
        native = (0.6, 0.8)
        transformed = (0.3, 0.5)
        did = interaction_did(*native, *transformed)
        self.assertAlmostEqual(did, 0.0)

    def test_runner_synthetic_integration_and_output_cap(self):
        with TemporaryDirectory() as directory:
            result = run_synthetic_smoke(directory)
            resumed = run_synthetic_smoke(directory)
            identity = {"code": "synthetic-code", "config": "synthetic-config",
                        "cache": "synthetic-cache"}
            for fold in range(1, 5):
                self.assertEqual(verify_resume(Path(directory), identity, fold)["status"],
                                 "verified_complete")
            self.assertEqual(result["metrics_participant_macro"],
                             resumed["metrics_participant_macro"])
            self.assertEqual(result["selected_conventional_family_per_outer_fold"],
                             resumed["selected_conventional_family_per_outer_fold"])
        self.assertTrue(result["synthetic_only"])
        self.assertEqual(result["support_count"], 501)
        self.assertEqual(result["synthetic_scan_count"], 15)
        self.assertEqual(result["synthetic_participant_count"], 12)
        self.assertFalse(result["locked_test_access"])
        self.assertFalse(result["development_access"])
        self.assertEqual(len(result["families"]), 8)
        self.assertEqual(result["cutoffs_hz"], [0.0, 0.15, 0.1, 0.05])
        self.assertIn("F7_conventional_pretrained_cbramod|0.05|direct", result["metrics_participant_macro"])
        self.assertIn("F8_conventional_random_cbramod|0.15|native_then_filter", result["metrics_participant_macro"])
        self.assertIn("F6_pretrained_labram|0.1|aligned_train_shifted_eval_+30TR", result["metrics_participant_macro"])
        self.assertIn("F5_pretrained_cbramod|0|aligned_train_shifted_eval_-30TR", result["metrics_participant_macro"])
        self.assertEqual(result["independent_archive_replay"]["scan_count"], 15)
        self.assertEqual(result["independent_archive_replay"]["participant_count"], 12)
        self.assertAlmostEqual(
            result["independent_archive_replay"]["primary_interaction"]["difference_in_differences"],
            result["primary_interaction"]["difference_in_differences"], places=10)
        self.assertEqual(
            result["independent_archive_replay"]["primary_interaction"]["participant_improvement_count_cbramod_over_band_native"],
            result["primary_interaction"]["participant_improvement_count_cbramod_over_band_native"])
        self.assertEqual(set(result["independent_archive_replay"]["secondary_screening"]),
                         set(result["secondary_screening"]))
        payload = enforce_serialized_result_cap(result, 5*1024*1024)
        self.assertGreater(len(payload), 100)
        with self.assertRaises(ValueError):
            enforce_serialized_result_cap(result, 10)

    def test_cross_operator_solvers_match_reference_and_parallel_workers(self):
        rng = np.random.default_rng(20261216)
        # Tall matrix (n_train > 1.2 * p) exercises QR+SVD path; rank-deficient column exercises conditioning.
        x1 = rng.normal(size=(200, 12))
        x1[:, -1] = x1[:, 0] * 2.0  # rank-deficient
        x2 = rng.normal(size=(200, 15))
        x3 = rng.normal(size=(200, 10))
        y_base = x1[:, :3] @ rng.normal(size=(3, 8)) + 0.5 * x2[:, :2] @ rng.normal(size=(2, 8))
        y_by_q = {
            0.0: y_base + 0.1 * rng.normal(size=(200, 8)),
            0.15: y_base * 0.8 + 0.2 * rng.normal(size=(200, 8)),
            0.05: y_base * 0.5 + 0.3 * rng.normal(size=(200, 8)),
        }
        y_tr = {q: y[:160] for q, y in y_by_q.items()}
        y_va = {q: y[160:] for q, y in y_by_q.items()}
        tvar = {q: np.maximum(y.var(axis=0), 1e-6) for q, y in y_tr.items()}
        alphas = ALPHAS_NORMALIZED[:5]

        # Single-family cross-operator Ridge vs reused_svd reference
        preds_cross = ridge_grid_predictions_cross_operator(
            x1[:160], y_tr, {"val": x1[160:]}, alphas)
        for q in y_tr:
            preds_ref = ridge_grid_predictions_reused_svd(
                x1[:160], y_tr[q], {"val": x1[160:]}, alphas)
            for a in alphas:
                np.testing.assert_allclose(
                    preds_cross[q][float(a)]["val"], preds_ref[float(a)]["val"],
                    rtol=1e-12, atol=1e-12)

        # Banded cross-operator (1 worker and 2 workers) vs official Himalaya reference
        gammas = np.array([[0.5, 0.3, 0.2], [0.9, 0.05, 0.05],
                           [0.05, 0.9, 0.05], [0.05, 0.05, 0.9]])
        scores_seq = banded_candidate_scores_cross_operator(
            [x1[:160], x2[:160], x3[:160]], [x1[160:], x2[160:], x3[160:]],
            y_tr, y_va, alphas, gammas, tvar, max_workers=1)
        scores_par = banded_candidate_scores_cross_operator(
            [x1[:160], x2[:160], x3[:160]], [x1[160:], x2[160:], x3[160:]],
            y_tr, y_va, alphas, gammas, tvar, max_workers=2)
        for q in y_tr:
            ref = banded_candidate_scores(
                [x1[:160], x2[:160], x3[:160]], [x1[160:], x2[160:], x3[160:]],
                y_tr[q], y_va[q], alphas, gammas, tvar[q], source=HIMALAYA)
            np.testing.assert_allclose(scores_seq[q], ref, rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(scores_par[q], scores_seq[q], rtol=1e-14, atol=1e-14)

    def test_partial_fold_execution_and_finalize_matches_single_run(self):
        scans = synthetic_scans()
        gammas = {2: np.array([[0.5, 0.5], [0.9, 0.1]]),
                  3: np.array([[1/3, 1/3, 1/3], [0.8, 0.1, 0.1]])}
        identity = {"code": "c", "config": "f", "cache": "a"}
        rois = [f"roi_{i:02d}" for i in range(64)]
        with TemporaryDirectory() as tmp1, TemporaryDirectory() as tmp2:
            full = run_experiment(
                scans, cutoffs_hz=(0.0, 0.05), edge_guard=33,
                alphas=(1e-2, 1e-1), families=("F1_band_power", "F5_pretrained_cbramod", "F7_conventional_pretrained_cbramod"),
                gamma_candidates=gammas, include_timing_controls=False,
                archive_dir=Path(tmp1), archive_identity=identity, roi_order=rois)
            p1 = run_experiment(
                scans, cutoffs_hz=(0.0, 0.05), edge_guard=33,
                alphas=(1e-2, 1e-1), families=("F1_band_power", "F5_pretrained_cbramod", "F7_conventional_pretrained_cbramod"),
                gamma_candidates=gammas, include_timing_controls=False,
                archive_dir=Path(tmp2), archive_identity=identity, roi_order=rois,
                fold_indices=(1, 2))
            self.assertEqual(p1["partial_folds"], [1, 2])
            p2 = run_experiment(
                scans, cutoffs_hz=(0.0, 0.05), edge_guard=33,
                alphas=(1e-2, 1e-1), families=("F1_band_power", "F5_pretrained_cbramod", "F7_conventional_pretrained_cbramod"),
                gamma_candidates=gammas, include_timing_controls=False,
                archive_dir=Path(tmp2), archive_identity=identity, roi_order=rois,
                fold_indices=(3, 4))
            self.assertEqual(p2["partial_folds"], [3, 4])
            resumed = run_experiment(
                scans, cutoffs_hz=(0.0, 0.05), edge_guard=33,
                alphas=(1e-2, 1e-1), families=("F1_band_power", "F5_pretrained_cbramod", "F7_conventional_pretrained_cbramod"),
                gamma_candidates=gammas, include_timing_controls=False,
                archive_dir=Path(tmp2), archive_identity=identity, roi_order=rois)
            self.assertAlmostEqual(
                full["primary_interaction"]["difference_in_differences"],
                resumed["primary_interaction"]["difference_in_differences"], places=12)
            self.assertEqual(
                full["independent_archive_replay"]["aggregates"],
                resumed["independent_archive_replay"]["aggregates"])


if __name__ == "__main__":
    unittest.main()
