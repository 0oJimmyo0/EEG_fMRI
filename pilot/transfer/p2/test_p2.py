"""Unit and allocation-regression tests for the frozen P2 protocol."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

P2_DIR = Path(__file__).resolve().parent
if str(P2_DIR) not in sys.path:
    sys.path.insert(0, str(P2_DIR))

from p2_common import ordered_folds, scans_by_id, t1_modules
from p2_config import (
    ALPHAS_NORMALIZED,
    BUDGETS,
    FAMILY_DIMS,
    N_PARTICIPANTS,
    P1_DRAWS,
    P2C_DRAWS,
    SUPPORT_FRAMES,
    TR_SECONDS,
)
from p2_fitting import fit_predict_outer, select_alpha_3fold
from p2_sampling import (
    allocation_frame_indices,
    build_p2c_allocation,
    p1_build_allocation,
    p2b_inner_folds,
    p2c_participants,
    p2c_segment_bounds,
    verify_p2c_balance,
    waveform_coverage,
)


def synthetic_scans():
    t1_core, _ = t1_modules()
    rng = np.random.default_rng(123)
    people = [f"sub{i:02d}" for i in range(1, 13)]
    ids = [f"{p}-scan01" for p in people]
    ids += ["sub01-scan02", "sub02-scan02", "sub03-scan02"]
    scans = []
    for scan_id in ids:
        person = scan_id.split("-", 1)[0]
        features = {
            family: rng.normal(size=(567, dim)).astype(np.float32)
            for family, dim in FAMILY_DIMS.items()
        }
        target = rng.normal(size=(567, 64)).astype(np.float32)
        scans.append(t1_core.Scan(scan_id, person, "train", features, target))
    return scans


class P2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scans = synthetic_scans()
        cls.by_id = scans_by_id(cls.scans)
        cls.folds = ordered_folds(cls.scans)
        cls.t1_core, _ = t1_modules()

    def test_p2c_balance_and_temporal_nesting(self):
        result = verify_p2c_balance(self.folds, self.scans)
        self.assertGreater(result["nested_draw_checks"], 0)
        self.assertGreater(result["temporal_nesting_checks"], 0)
        for row in result["per_fold"].values():
            self.assertTrue(all(v == 3 for v in row["n3_counts"].values()))
            self.assertTrue(all(v == 6 for v in row["n6_counts"].values()))

    def test_p2c_exact_budget_and_metadata_scan_choice(self):
        for fi in range(4):
            fit_ids, held_ids = self.folds[fi]
            held_people = {self.by_id[sid].participant for sid in held_ids}
            for di in range(P2C_DRAWS):
                for budget in BUDGETS:
                    for n in N_PARTICIPANTS:
                        alloc = build_p2c_allocation(fi, di, budget, n, self.folds, self.scans)
                        self.assertEqual(alloc["total_fitted_frames"], budget)
                        self.assertEqual(len({e["participant"] for e in alloc["entries"]}), n)
                        self.assertEqual(len({e["scan_id"] for e in alloc["entries"]}), n)
                        self.assertFalse({e["participant"] for e in alloc["entries"]} & held_people)
                        for entry in alloc["entries"]:
                            idx = allocation_frame_indices(entry)
                            self.assertEqual(len(idx), entry["length"])
                            self.assertTrue(0 <= entry["segment_start"] < entry["segment_end"] <= SUPPORT_FRAMES)
                            choices = sorted(
                                s.scan_id for s in self.scans
                                if s.participant == entry["participant"]
                                and s.scan_id in fit_ids
                            )
                            self.assertEqual(entry["scan_id"], choices[0])

    def test_p2b_reuses_p1_allocations_and_inner_sizes(self):
        for fi in range(4):
            for di in range(P1_DRAWS):
                for budget in BUDGETS:
                    for n in N_PARTICIPANTS:
                        alloc = p1_build_allocation(fi, di, budget, n, self.folds, self.scans)
                        self.assertEqual(alloc["total_fitted_frames"], budget)
                        inner = p2b_inner_folds(alloc, fi, di)
                        self.assertEqual(len(inner), 3)
                        for fit, val in inner:
                            self.assertFalse(set(fit) & set(val))
                            self.assertEqual(set(fit) | set(val), {e["participant"] for e in alloc["entries"]})
                            self.assertEqual(len(fit) * alloc["frames_per_participant"], 2 * budget // 3)
                            self.assertEqual(len(val) * alloc["frames_per_participant"], budget // 3)

    def test_p2c_nested_segments(self):
        for fi in range(4):
            fit_ids, _ = self.folds[fi]
            people = sorted({self.by_id[sid].participant for sid in fit_ids})
            for di in range(P2C_DRAWS):
                for person in p2c_participants(fi, di, 3, people):
                    bounds = {
                        length: p2c_segment_bounds(fi, di, person, length)
                        for length in (80, 120, 160, 240, 480)
                    }
                    for long_len, (ls, le) in bounds.items():
                        for short_len, (ss, se) in bounds.items():
                            if short_len <= long_len:
                                self.assertTrue(ls <= ss and se <= le)

    def test_waveform_coverage(self):
        alloc = build_p2c_allocation(0, 0, 720, 3, self.folds, self.scans)
        cov = waveform_coverage(alloc)
        self.assertEqual(cov["target_frame_budget"], 720)
        self.assertEqual(cov["unique_target_frames"], 720)
        for row in cov["per_participant"]:
            self.assertEqual(row["waveform_samples"], 3200 + (row["target_frames"] - 1) * 420)
            self.assertAlmostEqual(row["waveform_seconds"], row["waveform_samples"] / 200.0)
        self.assertAlmostEqual(
            cov["unique_waveform_seconds_total"],
            3 * 16.0 + (720 - 3) * TR_SECONDS,
        )

    def test_independent_ridge_parity(self):
        from p2_audit import _independent_svd_predictions
        rng = np.random.default_rng(7)
        x = rng.normal(size=(120, 30))
        y = rng.normal(size=(120, 5))
        xv = rng.normal(size=(17, 30))
        alpha = 10.0
        a = _independent_svd_predictions(x, y, xv, alpha)
        b = self.t1_core.fit_single_ridge(x, y, xv, alpha)
        self.assertLess(float(np.max(np.abs(a - b))), 1e-10)

    def test_threefold_selection_exact_frames(self):
        alloc = p1_build_allocation(0, 0, 720, 3, self.folds, self.scans)
        selection = select_alpha_3fold(self.by_id, alloc, "band_power", self.t1_core)
        self.assertIn(selection["selected_alpha_normalized"], ALPHAS_NORMALIZED)
        self.assertEqual(selection["inner_fold_count"], 3)
        self.assertEqual(selection["inner_fit_frames_per_fold"], 480)
        self.assertEqual(selection["inner_val_frames_per_fold"], 240)
        self.assertEqual(len(selection["alpha_curve"]), 11)
        for fold in selection["inner_folds"]:
            self.assertEqual(fold["fit_frames"], 480)
            self.assertEqual(fold["val_frames"], 240)

    def test_outer_fit_frame_count(self):
        alloc = p1_build_allocation(0, 0, 720, 3, self.folds, self.scans)
        _, held = self.folds[0]
        out = fit_predict_outer(self.by_id, alloc, "band_power", held, 10.0, self.t1_core)
        self.assertEqual(out["fit_frames"], 720)
        self.assertEqual(set(out["predictions"]), set(held))

    def test_invalid_allocation_inputs_rejected(self):
        with self.assertRaises(ValueError):
            build_p2c_allocation(0, 0, 999, 3, self.folds, self.scans)
        with self.assertRaises(ValueError):
            build_p2c_allocation(0, 0, 720, 4, self.folds, self.scans)
        with self.assertRaises(ValueError):
            build_p2c_allocation(9, 0, 720, 3, self.folds, self.scans)
        with self.assertRaises(ValueError):
            build_p2c_allocation(0, P2C_DRAWS, 720, 3, self.folds, self.scans)

    def test_role_enforcement(self):
        from p2_fitting import prepare_segments
        alloc = p1_build_allocation(0, 0, 720, 3, self.folds, self.scans)
        entry = alloc["entries"][0]
        scan = self.by_id[entry["scan_id"]]
        bad = self.t1_core.Scan(scan.scan_id, scan.participant, "dev", scan.features, scan.target)
        bad_by_id = dict(self.by_id)
        bad_by_id[scan.scan_id] = bad
        with self.assertRaises(PermissionError):
            prepare_segments(bad_by_id, alloc, "band_power")


if __name__ == "__main__":
    unittest.main()
