"""Unit/regression tests for the frozen P1 implementation (CPU-only, synthetic)."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

P1_DIR = Path(__file__).resolve().parent
if str(P1_DIR) not in sys.path:
    sys.path.insert(0, str(P1_DIR))

from fitting import evaluate_predictions, fit_predict_outer, prepare_segments, select_alpha
from p1_common import t1_modules
from p1_config import (
    ALPHAS_NORMALIZED,
    BUDGETS,
    DRAWS,
    FAMILIES,
    FRAMES_BY_BUDGET_N,
    N_PARTICIPANTS,
    SUPPORT,
)
from sampling import (
    allocation_frame_indices,
    anchor_start,
    build_allocation,
    draw_permutation,
    metadata_scan_choice,
    ordered_folds,
    segment_local_bounds,
)


def _synthetic_scans():
    scans = []
    extra = {"sub01": 2, "sub02": 2, "sub03": 2}
    for i in range(1, 13):
        person = f"sub{i:02d}"
        count = 1 + extra.get(person, 0) - (1 if person == "sub01" else 0)
        # total scans: sub01=2, sub02=2, sub03=2, others=1 => 15
        count = 2 if person in extra else 1
        for j in range(1, count + 1):
            scans.append(SimpleNamespace(
                scan_id=f"{person}-scan{j:02d}",
                participant=person,
                role="train",
            ))
    assert len(scans) == 15 and len({s.participant for s in scans}) == 12
    return scans


class TestSampler(unittest.TestCase):
    def test_budget_equality_and_completeness(self):
        scans = _synthetic_scans()
        folds = ordered_folds(scans)
        by_id = {s.scan_id: s for s in scans}
        for fi, (fit_ids, held_ids) in enumerate(folds):
            fit_people = {by_id[s].participant for s in fit_ids}
            held_people = {by_id[s].participant for s in held_ids}
            self.assertEqual(len(fit_people), 9)
            self.assertEqual(len(held_people), 3)
            self.assertFalse(fit_people & held_people)
            for di in range(DRAWS):
                for budget in BUDGETS:
                    for n in N_PARTICIPANTS:
                        alloc = build_allocation(fi, di, budget, n, folds, scans)
                        expected_len = FRAMES_BY_BUDGET_N[budget][n]
                        self.assertEqual(alloc["total_fitted_frames"], budget)
                        self.assertEqual(alloc["unique_participants"], n)
                        self.assertEqual(alloc["unique_scans"], n)
                        self.assertEqual(alloc["unique_eeg_frames"], budget)
                        self.assertAlmostEqual(alloc["target_duration_seconds"], budget * 2.1)
                        self.assertEqual(len(alloc["entries"]), n)
                        self.assertEqual(sum(e["length"] for e in alloc["entries"]), budget)
                        people = [e["participant"] for e in alloc["entries"]]
                        self.assertEqual(len(set(people)), n)
                        self.assertTrue(set(people).issubset(fit_people))
                        self.assertFalse(set(people) & held_people)
                        for e in alloc["entries"]:
                            self.assertEqual(e["length"], expected_len)
                            self.assertEqual(e["segment_end"] - e["segment_start"], expected_len)
                            self.assertGreaterEqual(e["segment_start"], 0)
                            self.assertLessEqual(e["segment_end"], 501)
                            scan = by_id[e["scan_id"]]
                            self.assertEqual(scan.participant, e["participant"])
                            # metadata-only lexicographic first scan per person
                            fit_scans = [by_id[s] for s in fit_ids]
                            self.assertEqual(e["scan_id"], metadata_scan_choice(fit_scans, e["participant"]))
                            indices = allocation_frame_indices(e)
                            self.assertEqual(len(indices), expected_len)
                            self.assertTrue(np.all(indices >= 33) and np.all(indices <= 533))

    def test_deterministic_sampling(self):
        scans = _synthetic_scans()
        folds = ordered_folds(scans)
        by_id = {s.scan_id: s for s in scans}
        for fi in range(4):
            for di in range(DRAWS):
                fit_people = sorted({by_id[s].participant for s in folds[fi][0]})
                a = draw_permutation(fi, di, fit_people)
                b = draw_permutation(fi, di, fit_people)
                self.assertEqual(a, b)
                self.assertEqual(len(a), 9)
                self.assertEqual(set(a), set(fit_people))
        for fi in range(4):
            for di in range(DRAWS):
                for budget in BUDGETS:
                    for n in N_PARTICIPANTS:
                        x = build_allocation(fi, di, budget, n, folds, scans)
                        y = build_allocation(fi, di, budget, n, folds, scans)
                        self.assertEqual(x, y)

    def test_nested_subsets_and_segments(self):
        scans = _synthetic_scans()
        folds = ordered_folds(scans)
        by_id = {s.scan_id: s for s in scans}
        for fi in range(4):
            fit_people = sorted({by_id[s].participant for s in folds[fi][0]})
            for di in range(DRAWS):
                p = draw_permutation(fi, di, fit_people)
                self.assertEqual(set(p[:3]), set(p[:3]))
                self.assertTrue(set(p[:3]) < set(p[:6]))
                self.assertTrue(set(p[:6]) < set(p[:9]))
                intervals_by_person: dict[str, list[tuple[int, int, int]]] = {}
                for budget in BUDGETS:
                    for n in N_PARTICIPANTS:
                        alloc = build_allocation(fi, di, budget, n, folds, scans)
                        for e in alloc["entries"]:
                            intervals_by_person.setdefault(e["participant"], []).append(
                                (e["length"], e["segment_start"], e["segment_end"])
                            )
                            self.assertEqual(e["anchor_start"], anchor_start(fi, di, e["participant"]))
                            self.assertTrue(0 <= e["anchor_start"] <= 21)
                for person, intervals in intervals_by_person.items():
                    intervals.sort()
                    for shorter, longer in zip(intervals, intervals[1:]):
                        if shorter[0] == longer[0]:
                            continue
                        self.assertLessEqual(longer[1], shorter[1])
                        self.assertLessEqual(shorter[2], longer[2])

    def test_invalid_sampler_inputs_rejected(self):
        scans = _synthetic_scans()
        folds = ordered_folds(scans)
        with self.assertRaises(ValueError):
            build_allocation(0, 0, 999, 3, folds, scans)
        with self.assertRaises(ValueError):
            build_allocation(0, 0, 720, 4, folds, scans)
        with self.assertRaises(ValueError):
            build_allocation(4, 0, 720, 3, folds, scans)
        with self.assertRaises(ValueError):
            build_allocation(0, 3, 720, 3, folds, scans)
        with self.assertRaises(ValueError):
            segment_local_bounds(22, 480)
        with self.assertRaises(ValueError):
            segment_local_bounds(-1, 240)
        with self.assertRaises(ValueError):
            segment_local_bounds(0, 100)
        with self.assertRaises(ValueError):
            draw_permutation(0, 0, ["sub01", "sub02"])
        # overlapping fit/held fold must be rejected
        bad_folds = list(folds)
        fit_ids, held_ids = bad_folds[0]
        bad_folds[0] = (fit_ids, tuple(held_ids) + (fit_ids[0],))
        with self.assertRaises(ValueError):
            build_allocation(0, 0, 720, 3, bad_folds, scans)
        # unknown scan in fold
        bad_folds2 = list(folds)
        fit_ids, held_ids = bad_folds2[0]
        bad_folds2[0] = (tuple(fit_ids) + ("sub99-scan01",), held_ids)
        with self.assertRaises(ValueError):
            build_allocation(0, 0, 720, 3, bad_folds2, scans)
        # invalid participant/scan/frame argument validation
        with self.assertRaises(ValueError):
            allocation_frame_indices({"segment_start": 0, "segment_end": 100, "length": 80})
        with self.assertRaises(ValueError):
            allocation_frame_indices({"segment_start": 500, "segment_end": 560, "length": 60})
        with self.assertRaises(ValueError):
            metadata_scan_choice(scans, "sub99")

    def test_training_role_contract(self):
        t1_core, _ = t1_modules()
        scan = t1_core.Scan(
            scan_id="sub01-scan01", participant="sub01", role="test",
            features={"band_power": np.zeros((567, 2))},
            target=np.zeros((567, 64)),
        )
        with self.assertRaises(PermissionError):
            t1_core.validate_scan_contract([scan])
        scan2 = copy.copy(scan)
        scan2 = t1_core.Scan(
            scan_id=scan.scan_id, participant=scan.participant, role="train",
            features=scan.features, target=scan.target,
        )
        t1_core.validate_scan_contract([scan2])
        # fitting also refuses non-training scans
        bad = SimpleNamespace(
            scan_id="sub01-scan01", participant="sub01", role="test",
            features={"band_power": np.zeros((567, 520))},
            target=np.zeros((567, 64)),
        )
        alloc = {
            "entries": [{"participant": "sub01", "scan_id": "sub01-scan01",
                         "segment_start": 10, "segment_end": 90, "length": 80}],
            "budget": 80, "total_fitted_frames": 80,
        }
        with self.assertRaises(PermissionError):
            prepare_segments({"sub01-scan01": bad}, alloc, "band_power")


class TestFittingParity(unittest.TestCase):
    def test_ridge_scaling_and_alpha_grid_parity(self):
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler

        t1_core, _ = t1_modules()
        rng = np.random.default_rng(7)
        x_train = rng.normal(size=(90, 12)) * np.array([1.0, 3.0] * 6) + 0.5
        y_train = rng.normal(size=(90, 4))
        x_eval = rng.normal(size=(20, 12)) * 2.0 - 1.0
        alpha = 0.01
        pred_direct = t1_core.fit_single_ridge(x_train, y_train, x_eval, alpha)
        scaler = StandardScaler().fit(x_train)
        model = Ridge(alpha=alpha * len(x_train), fit_intercept=True, solver="svd")
        model.fit(scaler.transform(x_train), y_train)
        pred_manual = model.predict(scaler.transform(x_eval))
        np.testing.assert_allclose(pred_direct, pred_manual, rtol=1e-9, atol=1e-9)
        grid = t1_core.ridge_grid_predictions_reused_svd(
            x_train, y_train, {"eval": x_eval}, [alpha]
        )
        np.testing.assert_allclose(grid[alpha]["eval"], pred_direct, rtol=1e-9, atol=1e-9)
        # changing eval values must not alter train-only scaling/predictions linearly
        x_eval_alt = x_eval.copy()
        x_eval_alt[:, 0] += 100.0
        grid_alt = t1_core.ridge_grid_predictions_reused_svd(
            x_train, y_train, {"eval": x_eval_alt}, [alpha]
        )
        diff = grid_alt[alpha]["eval"] - grid[alpha]["eval"]
        expected = 100.0 * model.coef_[:, 0] / scaler.scale_[0]
        np.testing.assert_allclose(diff[0], expected, rtol=1e-7, atol=1e-7)
        np.testing.assert_allclose(diff, np.tile(expected, (len(x_eval), 1)), rtol=1e-7, atol=1e-7)

    def test_known_mapping_recovery_with_actual_p1_path(self):
        t1_core, _ = t1_modules()
        rng = np.random.default_rng(11)
        # tiny low-rank linear map, full 520 band-power dimension
        w = rng.normal(size=(520, 64)) / np.sqrt(520)
        scans = []
        for i in range(1, 5):
            x = rng.normal(size=(567, 520)).astype(np.float64)
            y = x @ w + 1e-4 * rng.normal(size=(567, 64))
            scans.append(SimpleNamespace(
                scan_id=f"sub{i:02d}-scan01", participant=f"sub{i:02d}",
                role="train", features={"band_power": x}, target=y,
            ))
        by_id = {s.scan_id: s for s in scans}
        entries = []
        for i in range(1, 4):
            entries.append({
                "participant": f"sub{i:02d}", "scan_id": f"sub{i:02d}-scan01",
                "anchor_start": 0, "segment_start": 10, "segment_end": 490,
                "length": 480,
            })
        alloc = {
            "fold": 0, "draw": 0, "budget": 1440, "n_participants": 3,
            "frames_per_participant": 480, "total_fitted_frames": 1440,
            "entries": entries,
        }
        selection = select_alpha(by_id, alloc, "band_power", t1_core)
        self.assertEqual(selection["inner_fold_count"], 3)
        self.assertTrue(np.isfinite(selection["selected_alpha_normalized"]))
        for rec in selection["inner_folds"]:
            self.assertNotIn(rec["val_participant"], rec["fit_participants"])
            self.assertTrue(set(rec["fit_participants"]) <= {e["participant"] for e in entries})
        outer = fit_predict_outer(
            by_id, alloc, "band_power", ["sub04-scan01"],
            selection["selected_alpha_normalized"], t1_core,
        )
        common_mean, common_var = t1_core.training_scale(
            [by_id[e["scan_id"]].target for e in entries], SUPPORT
        )
        evaluation = evaluate_predictions(
            by_id, outer["predictions"], ["sub04-scan01"],
            common_mean, common_var, outer["local_mean"], outer["local_variance"], t1_core,
        )
        self.assertLess(evaluation["participant_macro"]["normalized_mse"], 0.05)
        self.assertAlmostEqual(
            evaluation["participant_macro"]["mse"],
            evaluation["participant_macro_budget_local"]["mse"],
            places=12,
        )

    def test_common_variance_and_budget_local_metric(self):
        t1_core, _ = t1_modules()
        rng = np.random.default_rng(3)
        scans = {}
        for i in range(1, 5):
            sid = f"sub{i:02d}-scan01"
            scans[sid] = SimpleNamespace(
                scan_id=sid, participant=f"sub{i:02d}", role="train",
                features={"band_power": rng.normal(size=(567, 520))},
                target=rng.normal(loc=0.0, scale=1.0 + i, size=(567, 64)),
            )
        held = ["sub04-scan01"]
        pred = rng.normal(size=(501, 64))
        common_mean = np.zeros(64)
        common_var = np.ones(64) * 1.25
        local_mean = np.zeros(64)
        local_var = np.ones(64) * 2.75
        ev = evaluate_predictions(
            scans, {held[0]: pred}, held, common_mean, common_var,
            local_mean, local_var, t1_core,
        )
        target = scans[held[0]].target[SUPPORT]
        mse_roi = np.mean((target - pred) ** 2, axis=0)
        self.assertAlmostEqual(ev["participant_macro"]["normalized_mse"],
                               float(np.mean(mse_roi / common_var)))
        self.assertAlmostEqual(ev["participant_macro_budget_local"]["normalized_mse"],
                               float(np.mean(mse_roi / local_var)))
        self.assertNotAlmostEqual(ev["participant_macro"]["normalized_mse"],
                                  ev["participant_macro_budget_local"]["normalized_mse"])
        # explicit anti-leak formula: should differ from own-evaluation normalization
        own_var = np.var(target, axis=0)
        self.assertFalse(np.allclose(mse_roi / common_var, mse_roi / own_var))

    def test_nested_frames_are_shared_support(self):
        for anchor in range(22):
            lengths = [80, 120, 160, 240, 480]
            bounds = {L: segment_local_bounds(anchor, L) for L in lengths}
            for L in lengths:
                self.assertGreaterEqual(bounds[L][0], 0)
                self.assertLessEqual(bounds[L][1], 501)
            for a, b in zip(lengths, lengths[1:]):
                self.assertLessEqual(bounds[b][0], bounds[a][0])
                self.assertLessEqual(bounds[a][1], bounds[b][1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
