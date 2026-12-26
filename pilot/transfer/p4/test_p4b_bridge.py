"""Synthetic-only regression tests for the frozen P4-B0 B360 bridge."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import numpy as np

P4_DIR = Path(__file__).resolve().parent
if str(P4_DIR) not in sys.path:
    sys.path.insert(0, str(P4_DIR))
_PROTOCOL_DIR = P4_DIR.parents[1]
if str(_PROTOCOL_DIR) not in sys.path:
    sys.path.insert(0, str(_PROTOCOL_DIR))

from p4b_common import (
    ALPHAS_NORMALIZED,
    BRIDGE_ARMS,
    BRIDGE_BUDGET,
    BRIDGE_DRAWS,
    BRIDGE_EXPECTED_LABELS,
    BRIDGE_FAMILIES,
    BRIDGE_FRAMES_BY_N,
    BRIDGE_PRIVATE,
    BRIDGE_SUPPORT,
    BRIDGE_SUPPORT_FRAMES,
    FAMILY_DIMS,
    SUPPORT,
    ordered_folds,
    scans_by_id,
    t1_modules,
)
from p4b_bridge_sampling import (
    bibd_blocks,
    build_allocation,
    build_unit_table,
    verify_design,
)
from p4b_bridge_fitting import fit_unit, prepare_segments
from p4b_bridge_runner import write_archive


def synthetic_scans():
    t1_core, _ = t1_modules()
    rng = np.random.default_rng(20261220)
    people = [f"subsynth{i:02d}" for i in range(1, 13)]
    ids = [f"{p}-scanone" for p in people]
    ids += ["subsynth01-scantwo", "subsynth02-scantwo", "subsynth03-scantwo"]
    scans = []
    for scan_id in ids:
        person = scan_id.split("-", 1)[0]
        features = {
            fam: rng.normal(size=(567, dim)).astype(np.float32)
            for fam, dim in FAMILY_DIMS.items()
        }
        target = rng.normal(size=(567, 64)).astype(np.float32)
        scans.append(t1_core.Scan(scan_id, person, "train", features, target))
    return scans


class BridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scans = synthetic_scans()
        cls.by_id = scans_by_id(cls.scans)
        cls.folds = ordered_folds(cls.scans)
        cls.t1_core, _ = t1_modules()

    def test_support_and_config_constants(self):
        self.assertEqual(len(SUPPORT), 501)
        self.assertEqual(BRIDGE_SUPPORT_FRAMES, 120)
        self.assertEqual(int(BRIDGE_SUPPORT[0]), 223)
        self.assertEqual(int(BRIDGE_SUPPORT[-1]), 342)
        self.assertEqual(BRIDGE_BUDGET, 360)
        self.assertEqual(BRIDGE_FRAMES_BY_N, {3: 120, 9: 40})
        self.assertEqual(BRIDGE_EXPECTED_LABELS, 192)
        self.assertEqual(len(BRIDGE_ARMS), 2)
        self.assertEqual(len(BRIDGE_FAMILIES), 2)
        cfg = json.loads((P4_DIR / "P4B_CONFIG.json").read_text())
        self.assertEqual(cfg["bridge"]["centered_support_frames_inclusive"], [223, 342])
        self.assertEqual(cfg["bridge"]["expected_fit_units_before_dedup"], 192)
        self.assertEqual(cfg["bridge"]["arms"]["fixed_complexity_rho"], 0.01)

    def test_bibd_balance_and_p3_match(self):
        import p3_sampling

        for fi in range(4):
            fit_ids, _ = self.folds[fi]
            fit_people = sorted({self.by_id[sid].participant for sid in fit_ids})
            blocks = bibd_blocks(fi, fit_people)
            self.assertEqual(blocks, p3_sampling.bibd_blocks(fi, fit_people))
            self.assertEqual(len(blocks), 12)
            app = {p: 0 for p in fit_people}
            pairs = {}
            for block in blocks:
                self.assertEqual(len(set(block)), 3)
                for p in block:
                    app[p] += 1
                for i in range(3):
                    for j in range(i + 1, 3):
                        pair = tuple(sorted((block[i], block[j])))
                        pairs[pair] = pairs.get(pair, 0) + 1
            self.assertEqual(set(app.values()), {4})
            self.assertEqual(len(pairs), 36)
            self.assertEqual(set(pairs.values()), {1})

    def test_allocations_budget_nesting_and_units(self):
        for fi in range(4):
            fit_ids, held_ids = self.folds[fi]
            held_people = {self.by_id[sid].participant for sid in held_ids}
            for draw in range(BRIDGE_DRAWS):
                n3 = build_allocation(fi, draw, 3, self.folds, self.scans)
                n9 = build_allocation(fi, draw, 9, self.folds, self.scans)
                for alloc, n, length in ((n3, 3, 120), (n9, 9, 40)):
                    self.assertEqual(alloc["total_fitted_frames"], 360)
                    self.assertEqual(len(alloc["entries"]), n)
                    for e in alloc["entries"]:
                        self.assertEqual(e["length"], length)
                        self.assertNotIn(e["participant"], held_people)
                        self.assertEqual(e["absolute_start_index"],
                                         int(BRIDGE_SUPPORT[e["segment_start"]]))
                        self.assertEqual(e["absolute_end_index_exclusive"] - 1,
                                         int(BRIDGE_SUPPORT[e["segment_end"] - 1]))
                        self.assertGreaterEqual(e["absolute_start_index"], 223)
                        self.assertLessEqual(e["absolute_end_index_exclusive"] - 1, 342)
                for e3 in n3["entries"]:
                    self.assertEqual(e3["absolute_start_index"], 223)
                    self.assertEqual(e3["absolute_end_index_exclusive"], 343)
                by_person = {e["participant"]: e for e in n3["entries"]}
                for e9 in n9["entries"]:
                    # For N=9 include all 9; use N3 block only if person selected;
                    # nesting target is the 120 support interval itself.
                    self.assertGreaterEqual(e9["absolute_start_index"], 223)
                    self.assertLessEqual(e9["absolute_end_index_exclusive"], 343)
                self.assertTrue(by_person)
        design = verify_design(self.folds, self.scans)
        self.assertTrue(design["passed"])
        self.assertEqual(design["labeled_config_count"], 192)
        self.assertEqual(design["unique_unit_count"], 192)
        self.assertEqual(design["held_overlap"], 0)
        self.assertEqual(design["role_violations"], 0)
        self.assertEqual(design["budget_mismatches"], 0)
        self.assertGreater(design["temporal_nesting_checks"], 0)
        self.assertEqual(design["inner_budget_checks"], 192)
        table = build_unit_table(self.folds, self.scans)
        self.assertEqual(table["unique_unit_count"], 192)

    def test_waveform_centered_formula(self):
        import protocol

        rng = np.random.default_rng(17)
        eeg = rng.normal(size=(26, 4000)).astype(np.float32)
        ends = np.array([3400, 3500, 3600])
        extended = protocol.windows(eeg, ends + 1, 3201)
        expected = (extended[..., :-1] - extended.mean(axis=-1, keepdims=True)).astype(np.float32)
        # Exact source contract in p4b source audit and d1.cache.centered_waveforms.
        self.assertEqual(expected.shape, (3, 26, 3200))
        self.assertTrue(np.isfinite(expected).all())
        # Verify equality of the centered formula to direct implementation.
        direct = np.stack([eeg[:, end - 3200:end] for end in ends])
        direct = direct - np.stack(
            [eeg[:, end - 3200:end + 1].mean(axis=-1, keepdims=True) for end in ends]
        )
        self.assertLess(float(np.max(np.abs(expected - direct))), 1e-6)

    def test_role_rejection_and_segments(self):
        alloc = build_allocation(0, 0, 3, self.folds, self.scans)
        entry = alloc["entries"][0]
        original = self.by_id[entry["scan_id"]]
        bad = self.t1_core.Scan(original.scan_id, original.participant, "development",
                                original.features, original.target)
        bad_map = dict(self.by_id)
        bad_map[entry["scan_id"]] = bad
        with self.assertRaises(PermissionError):
            prepare_segments(bad_map, alloc, "band_power")

    def test_fit_unit_arms_and_common_reference_invariance(self):
        fi = 0
        fit_ids, held_ids = self.folds[fi]
        alloc = build_allocation(fi, 0, 3, self.folds, self.scans)
        common_mean, common_var = self.t1_core.training_scale(
            [self.by_id[sid].target for sid in fit_ids], BRIDGE_SUPPORT
        )
        out = fit_unit(self.by_id, alloc, "band_power", held_ids,
                       common_mean, common_var, self.t1_core)
        self.assertEqual(out["fit_frames"], 360)
        self.assertEqual(len(out["inner_folds"]), 3)
        for f in out["inner_folds"]:
            self.assertEqual(f["fit_frames"], 240)
            self.assertEqual(f["val_frames"], 120)
        for arm in BRIDGE_ARMS:
            row = out["arms"][arm]
            self.assertAlmostEqual(row["alpha_normalized"] * 360, row["alpha_actual"], places=9)
            self.assertEqual(set(row["predictions"]), set(held_ids))
            for pred in row["predictions"].values():
                self.assertEqual(pred.shape, (120, 64))
                self.assertTrue(np.isfinite(pred).all())
            self.assertTrue(np.isfinite(row["participant_macro"]["normalized_mse"]))
        cf = out["arms"]["C_fixed_complexity"]
        self.assertLess(abs(cf["effective_df"] - cf["target_df"]) / cf["target_df"], 1e-7)
        out2 = fit_unit(self.by_id, alloc, "band_power", held_ids,
                        common_mean, common_var * 2.5, self.t1_core)
        self.assertEqual(
            out["arms"]["A_selected_alpha"]["selection"]["selected_alpha_normalized"],
            out2["arms"]["A_selected_alpha"]["selection"]["selected_alpha_normalized"],
        )
        for arm in BRIDGE_ARMS:
            for sid in held_ids:
                self.assertTrue(np.array_equal(out["arms"][arm]["predictions"][sid],
                                               out2["arms"][arm]["predictions"][sid]))
            self.assertNotAlmostEqual(
                out["arms"][arm]["participant_macro"]["normalized_mse"],
                out2["arms"][arm]["participant_macro"]["normalized_mse"],
                places=12,
            )

    def test_effective_df_parity(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(360, 30))
        y = rng.normal(size=(360, 4))
        from p3_fitting import prepare_svd, svd_predict, effective_df, solve_alpha_actual_for_df
        state = prepare_svd(x, y)
        t = 3.6 * 2
        s2 = np.asarray(state["singular"]) ** 2
        self.assertAlmostEqual(effective_df(state, t), float(np.sum(s2 / (s2 + t))), places=12)
        xs = (x - state["mean"]) / state["scale"]
        hat = xs @ np.linalg.inv(xs.T @ xs + t * np.eye(30)) @ xs.T
        self.assertAlmostEqual(effective_df(state, t), float(np.trace(hat)), places=6)
        t_sol = solve_alpha_actual_for_df(state, 3.6)
        self.assertLess(abs(effective_df(state, t_sol) - 3.6), 1e-8)
        x_eval = rng.normal(size=(20, 30))
        ours = svd_predict(state, x_eval, 10.0 * 360)
        ref = self.t1_core.fit_single_ridge(x, y, x_eval, 10.0)
        self.assertLess(float(np.max(np.abs(ours - ref))), 1e-10)

    def test_archive_roundtrip(self):
        held = ["subsynth01-scanone"]
        preds = {arm: {held[0]: np.zeros((120, 64), dtype=np.float64)} for arm in BRIDGE_ARMS}
        BRIDGE_PRIVATE.mkdir(parents=True, exist_ok=True)
        import tempfile
        with tempfile.TemporaryDirectory(prefix="bridge-test-", dir=str(BRIDGE_PRIVATE.parent)) as tmp:
            path = Path(tmp) / "unit.npz"
            sha = write_archive(path, preds, held)
            self.assertEqual(len(sha), 64)
            with np.load(path, allow_pickle=False) as z:
                self.assertEqual(set(z["arms"].tolist()), set(BRIDGE_ARMS))
                for arm in BRIDGE_ARMS:
                    self.assertEqual(z[f"{arm}|{held[0]}"].shape, (120, 64))


if __name__ == "__main__":
    unittest.main()
