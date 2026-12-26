"""Synthetic-only unit and design-regression tests for the frozen P3 protocol."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

P3_DIR = Path(__file__).resolve().parent
if str(P3_DIR) not in sys.path:
    sys.path.insert(0, str(P3_DIR))

import p3_config as cfg
from p3_common import ordered_folds, p2_modules, scans_by_id, t1_modules
from p3_fitting import (
    complexity_mapping,
    effective_df,
    fit_unit,
    inner_fold_partitions,
    prepare_segments,
    prepare_svd,
    solve_alpha_actual_for_df,
    svd_predict,
)
from p3_sampling import (
    ALLOCATIONS,
    build_allocation,
    build_unit_table,
    config_label,
    policy_participants,
    random_triples,
    segment_bounds,
    start_quantile,
    verify_bibd,
    verify_p3_design,
    bibd_blocks,
)
from p3_config import (
    ALPHAS_NORMALIZED,
    ARM_A,
    ARM_B,
    ARM_C,
    ARM_CF,
    ARMS,
    BUDGETS,
    FAMILY_DIMS,
    FIXED_ALPHA_NORMALIZED,
    FIXED_COMPLEXITY_FRACTION,
    N_PARTICIPANTS,
    P3_DRAWS,
    PLACEMENTS,
    SUPPORT,
    SUPPORT_FRAMES,
)


def synthetic_scans():
    t1_core, _ = t1_modules()
    rng = np.random.default_rng(20261219)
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


class P3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scans = synthetic_scans()
        cls.by_id = scans_by_id(cls.scans)
        cls.folds = ordered_folds(cls.scans)
        cls.t1_core, _ = t1_modules()

    def _fit_people(self, fi=0):
        fit_ids, _ = self.folds[fi]
        return sorted({self.by_id[sid].participant for sid in fit_ids})

    def test_config_json_matches_python(self):
        path = P3_DIR / "P3_CONFIG.json"
        self.assertTrue(path.is_file(), "P3_CONFIG.json must exist")
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data["seed"], cfg.SEED)
        self.assertEqual(data["p2_seed"], cfg.P2_SEED)
        self.assertEqual(data["support_frame_count"], cfg.SUPPORT_FRAMES)
        self.assertEqual(data["budgets"], list(cfg.BUDGETS))
        self.assertEqual(data["n_participants"], list(cfg.N_PARTICIPANTS))
        self.assertEqual(data["placements"], list(cfg.PLACEMENTS))
        self.assertEqual(data["allocation_policies"], list(cfg.ALLOCATIONS))
        self.assertEqual(data["draws"], cfg.P3_DRAWS)
        self.assertEqual(data["alpha_grid_normalized"], list(cfg.ALPHAS_NORMALIZED))
        self.assertEqual(data["fixed_alpha_normalized"], cfg.FIXED_ALPHA_NORMALIZED)
        self.assertEqual(data["complexity_fractions"], list(cfg.COMPLEXITY_FRACTIONS))
        self.assertEqual(data["fixed_complexity_fraction"], cfg.FIXED_COMPLEXITY_FRACTION)
        self.assertEqual(data["families"], list(cfg.FAMILIES))
        self.assertEqual(data["family_dimensions"], dict(cfg.FAMILY_DIMS))
        self.assertEqual(data["frames_per_participant"]["720"], {"3": 240, "9": 80})
        self.assertEqual(data["frames_per_participant"]["1440"], {"3": 480, "9": 160})
        self.assertEqual(data["matrix"]["labeled_config_count"], cfg.LABELED_CONFIG_COUNT)
        self.assertEqual(data["matrix"]["unique_unit_count"], 960)
        self.assertEqual(data["arms"], list(cfg.ARMS))

    def test_bibd_balance_and_pair_coverage(self):
        for fi in range(4):
            people = self._fit_people(fi)
            blocks = bibd_blocks(fi, people)
            result = verify_bibd(blocks, people)
            self.assertEqual(result["block_count"], 12)
            self.assertEqual(result["appearance_min"], 4)
            self.assertEqual(result["appearance_max"], 4)
            self.assertEqual(result["pair_count"], 36)
            self.assertEqual(result["pair_cooccurrence_min"], 1)
            self.assertEqual(result["pair_cooccurrence_max"], 1)

    def test_random_distinct_triples(self):
        for fi in range(4):
            people = self._fit_people(fi)
            triples = random_triples(fi, people)
            self.assertEqual(len(triples), P3_DRAWS)
            self.assertEqual(len({tuple(t) for t in triples}), P3_DRAWS)
            for triple in triples:
                self.assertEqual(len(triple), 3)
                self.assertEqual(len(set(triple)), 3)
                self.assertTrue(set(triple) <= set(people))
            self.assertEqual(triples, random_triples(fi, people))

    def test_common_quantile_and_placement_nesting(self):
        for fi in range(4):
            people = self._fit_people(fi)
            for draw in range(P3_DRAWS):
                for person in people:
                    q = start_quantile(fi, draw, person)
                    self.assertTrue(0.0 <= q < 1.0)
                    lengths = (80, 160, 240, 480)
                    for placement in PLACEMENTS:
                        bounds = [segment_bounds(placement, fi, draw, person, L) for L in lengths]
                        for i, (s1, e1) in enumerate(bounds):
                            self.assertEqual(e1 - s1, lengths[i])
                            self.assertTrue(0 <= s1 < e1 <= SUPPORT_FRAMES)
                            for j in range(i + 1, len(bounds)):
                                s2, e2 = bounds[j]
                                self.assertTrue(s2 <= s1 and e1 <= e2)
                for person in people:
                    if start_quantile(fi, draw, person) is not None:
                        self.assertEqual(
                            segment_bounds("anchor", fi, draw, person, 480),
                            segment_bounds("fullsup", fi, draw, person, 480),
                        )
        # Boundary behavior of the full-support quantile mapping.
        with mock.patch("p3_sampling.start_quantile", return_value=0.0):
            self.assertEqual(segment_bounds("fullsup", 0, 0, "p", 480), (0, 480))
            self.assertEqual(segment_bounds("anchor", 0, 0, "p", 480), (0, 480))
        with mock.patch("p3_sampling.start_quantile", return_value=1.0 - 1e-16):
            self.assertEqual(segment_bounds("fullsup", 0, 0, "p", 480), (21, 501))
            self.assertEqual(segment_bounds("fullsup", 0, 0, "p", 240), (261, 501))
            self.assertEqual(segment_bounds("anchor", 0, 0, "p", 240), (141, 381))

    def test_exact_budgets_and_role_enforcement(self):
        for fi in range(1):
            fit_ids, held_ids = self.folds[fi]
            held_people = {self.by_id[sid].participant for sid in held_ids}
            for draw in range(P3_DRAWS):
                for budget in BUDGETS:
                    for n in N_PARTICIPANTS:
                        for placement in PLACEMENTS:
                            for policy in ALLOCATIONS:
                                alloc = build_allocation(
                                    fi, draw, budget, n, placement, policy,
                                    self.folds, self.scans,
                                )
                                self.assertEqual(alloc["total_fitted_frames"], budget)
                                self.assertEqual(alloc["unique_participants"], n)
                                self.assertEqual(alloc["unique_scans"], n)
                                self.assertEqual(len(alloc["entries"]), n)
                                people = {e["participant"] for e in alloc["entries"]}
                                self.assertFalse(people & held_people)
                                self.assertEqual(people & held_people, set())
                                if n == 9:
                                    self.assertEqual(people, set(self._fit_people(fi)))
        alloc = build_allocation(
            0, 0, 720, 3, "anchor", "random", self.folds, self.scans
        )
        dev_scans = list(self.scans)
        entry = alloc["entries"][0]
        original = self.by_id[entry["scan_id"]]
        bad = self.t1_core.Scan(
            original.scan_id, original.participant, "development",
            original.features, original.target,
        )
        bad_map = dict(self.by_id)
        bad_map[entry["scan_id"]] = bad
        with self.assertRaises(PermissionError):
            prepare_segments(bad_map, alloc, "band_power")

    def test_n9_policy_and_unit_deduplication(self):
        table = build_unit_table(self.folds, self.scans)
        self.assertEqual(table["label_count"], cfg.LABELED_CONFIG_COUNT)
        units = table["units"]
        self.assertGreater(table["unique_unit_count"], 0)
        self.assertLess(table["unique_unit_count"], table["label_count"])
        labels = {row["label_id"]: row for row in table["labels"]}
        # N=9 random and BIBD labels share one unit.
        for fi in range(4):
            for draw in range(P3_DRAWS):
                for budget in BUDGETS:
                    a = config_label(fi, draw, budget, 9, "anchor", "random", "band_power")
                    b = config_label(fi, draw, budget, 9, "anchor", "bibd", "band_power")
                    self.assertEqual(labels[a]["unit_id"], labels[b]["unit_id"])
        # At L=480 (B1440,N3) anchor and full-support coincide per policy/draw.
        for fi in range(4):
            for draw in range(P3_DRAWS):
                for policy in ALLOCATIONS:
                    for family in ("band_power", "pretrained_cbramod"):
                        a = config_label(fi, draw, 1440, 3, "anchor", policy, family)
                        b = config_label(fi, draw, 1440, 3, "fullsup", policy, family)
                        self.assertEqual(labels[a]["unit_id"], labels[b]["unit_id"])
        # At L=240 the placement rules differ for at least some allocations.
        same_240 = 0
        total_240 = 0
        for fi in range(4):
            for draw in range(P3_DRAWS):
                for policy in ALLOCATIONS:
                    a = config_label(fi, draw, 720, 3, "anchor", policy, "band_power")
                    b = config_label(fi, draw, 720, 3, "fullsup", policy, "band_power")
                    total_240 += 1
                    same_240 += labels[a]["unit_id"] == labels[b]["unit_id"]
        self.assertGreater(total_240, 0)
        self.assertGreater(total_240 - same_240, 0)
        for unit in units.values():
            for spec in unit["label_specs"]:
                self.assertEqual(labels[spec["label_id"]]["unit_id"], unit["unit_id"])

    def test_design_verification(self):
        result = verify_p3_design(self.folds, self.scans)
        self.assertTrue(result["passed"])
        self.assertEqual(result["labeled_config_count"], cfg.LABELED_CONFIG_COUNT)
        self.assertEqual(result["budget_mismatch"], 0)
        self.assertEqual(result["held_participant_overlap"], 0)
        self.assertEqual(result["role_violations"], 0)
        self.assertGreater(result["temporal_nesting_checks"], 0)
        self.assertGreater(result["matched_inner_budget_checks"], 0)
        self.assertGreater(result["n9_allocation_policy_shared_labels"], 0)
        self.assertGreater(result["anchor_fullsup_identical_at_L480"], 0)

    def test_effective_df_mapping_and_ridge_parity(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(300, 24))
        beta = rng.normal(size=(24, 6))
        y = x @ beta + 0.05 * rng.normal(size=(300, 6))
        state = prepare_svd(x, y)
        t = 1000.0
        s2 = state["singular"] ** 2
        df = effective_df(state, t)
        self.assertAlmostEqual(df, float(np.sum(s2 / (s2 + t))), places=12)
        # Trace identity on a small matrix: df = trace(X (X^T X + t I)^-1 X^T).
        xs = (x - state["mean"]) / state["scale"]
        hat = xs @ np.linalg.inv(xs.T @ xs + t * np.eye(24)) @ xs.T
        self.assertAlmostEqual(df, float(np.trace(hat)), places=6)
        # SVD prediction matches verified core Ridge at normalized alpha.
        x_eval = rng.normal(size=(40, 24))
        alpha_norm = 10.0
        ours = svd_predict(state, x_eval, alpha_norm * len(x))
        ref = self.t1_core.fit_single_ridge(x, y, x_eval, alpha_norm)
        self.assertLess(float(np.max(np.abs(ours - ref))), 1e-10)
        # Complexity mapping hits the same target across different spectra.
        for target_frac in (0.0025, 0.05):
            mapping = complexity_mapping(state, target_frac)
            self.assertAlmostEqual(mapping["target_df"], target_frac * len(x), places=12)
            self.assertLess(mapping["target_rel_error"], 1e-8)
            self.assertAlmostEqual(
                mapping["alpha_normalized"] * len(x), mapping["alpha_actual"], places=12
            )
            self.assertGreater(mapping["alpha_normalized"], 0)
        x2 = rng.normal(size=(300, 80))
        y2 = x2 @ rng.normal(size=(80, 6)) + 0.05 * rng.normal(size=(300, 6))
        state2 = prepare_svd(x2, y2)
        m1 = complexity_mapping(state, 0.01)
        m2 = complexity_mapping(state2, 0.01)
        self.assertEqual(m1["target_df"], m2["target_df"])
        self.assertLess(abs(m1["achieved_df"] - m2["achieved_df"]), 1e-6)
        self.assertNotAlmostEqual(m1["alpha_normalized"], m2["alpha_normalized"], places=3)
        # Larger target complexity requires a smaller penalty.
        low = solve_alpha_actual_for_df(state, 2.0)
        high = solve_alpha_actual_for_df(state, 20.0)
        self.assertGreater(low, high)
        with self.assertRaises(ValueError):
            solve_alpha_actual_for_df(state, float(state["rank"]) + 1.0)

    def test_inner_partitions_identical_for_same_participants(self):
        people = sorted(self._fit_people(0))[:3]
        a = inner_fold_partitions(people)
        b = inner_fold_partitions(list(reversed(people)))
        self.assertEqual(a, b)
        # Regression: seed payload is pipe-joined with participant keys, not a
        # stringified Python tuple (caught by independent postverify replay).
        nine_ordered = sorted(self._fit_people(0))
        payload = "|".join(["p3-inner3", str(cfg.SEED)] + nine_ordered).encode("utf-8")
        import hashlib
        seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
        order = [
            str(x)
            for x in np.random.default_rng(seed).permutation(nine_ordered).tolist()
        ]
        expected = []
        for k in range(3):
            val = tuple(sorted(order[k * 3:(k + 1) * 3]))
            fit = tuple(sorted(p for p in order if p not in set(val)))
            expected.append((fit, val))
        self.assertEqual(inner_fold_partitions(nine_ordered), expected)
        self.assertEqual(len(a), 3)
        for fit, val in a:
            self.assertEqual(len(val), 1)
            self.assertEqual(len(fit), 2)
            self.assertFalse(set(fit) & set(val))
            self.assertEqual(set(fit) | set(val), set(people))
        nine = self._fit_people(0)
        p9 = inner_fold_partitions(nine)
        for fit, val in p9:
            self.assertEqual(len(fit), 6)
            self.assertEqual(len(val), 3)

    def test_fit_unit_end_to_end_four_arms(self):
        fi = 0
        _, held_ids = self.folds[fi]
        fit_ids, _ = self.folds[fi]
        common_mean, common_var = self.t1_core.training_scale(
            [self.by_id[sid].target for sid in fit_ids], SUPPORT
        )
        alloc = build_allocation(
            fi, 0, 720, 3, "anchor", "random", self.folds, self.scans
        )
        result = fit_unit(
            self.by_id, alloc, "band_power", held_ids,
            common_mean, common_var, self.t1_core,
        )
        self.assertEqual(len(result["inner_folds"]), 3)
        for fold in result["inner_folds"]:
            self.assertEqual(fold["fit_frames"], 480)
            self.assertEqual(fold["val_frames"], 240)
        self.assertEqual(result["fit_frames"], 720)
        for arm in ARMS:
            armrow = result["arms"][arm]
            self.assertTrue(np.isfinite(armrow["participant_macro"]["normalized_mse"]))
            self.assertGreater(armrow["effective_df"], 0)
            self.assertAlmostEqual(
                armrow["alpha_normalized"] * 720, armrow["alpha_actual"], places=9
            )
            self.assertEqual(set(armrow["predictions"]), set(held_ids))
            for pred in armrow["predictions"].values():
                self.assertEqual(pred.shape, (len(SUPPORT), 64))
                self.assertTrue(np.isfinite(pred).all())
        self.assertAlmostEqual(
            result["arms"][ARM_B]["alpha_normalized"], FIXED_ALPHA_NORMALIZED, places=12
        )
        self.assertAlmostEqual(
            result["arms"][ARM_A]["selection"]["selected_alpha_normalized"]
            * 720,
            result["arms"][ARM_A]["alpha_actual"],
            places=9,
        )
        c_rown = result["arms"][ARM_C]
        self.assertAlmostEqual(
            c_rown["target_df"],
            float(c_rown["selection"]["selected_complexity_fraction"]) * 720,
            places=10,
        )
        self.assertLess(abs(c_rown["effective_df"] - c_rown["target_df"]) / c_rown["target_df"], 1e-7)
        cf = result["arms"][ARM_CF]
        self.assertAlmostEqual(
            cf["target_df"], FIXED_COMPLEXITY_FRACTION * 720, places=10
        )

    def test_p2c_repeated_triple_regression(self):
        _, p2_sampling = p2_modules()
        people = self._fit_people(0)
        subsets = [
            frozenset(p2_sampling.p2c_participants(0, d, 3, people))
            for d in range(9)
        ]
        from collections import Counter
        counts = Counter(subsets)
        self.assertEqual(len(counts), 3)
        self.assertEqual(set(counts.values()), {3})
        pairs = set()
        for subset in counts:
            ordered = sorted(subset)
            pairs.add((ordered[0], ordered[1]))
            pairs.add((ordered[0], ordered[2]))
            pairs.add((ordered[1], ordered[2]))
        self.assertEqual(len(pairs), 9)

    def test_archive_roundtrip(self):
        from p3_common import PRIVATE
        import p3_runner
        held = ["sub01-scan01"]
        preds = {
            arm: {held[0]: np.zeros((len(SUPPORT), 64), dtype=np.float64)}
            for arm in ARMS
        }
        PRIVATE.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="p3test-", dir=str(PRIVATE)) as tmp:
            path = Path(tmp) / "unit.npz"
            sha = p3_runner.write_archive(path, preds, held)
            self.assertEqual(len(sha), 64)
            with np.load(path, allow_pickle=False) as z:
                self.assertEqual(set(z["arms"].tolist()), set(ARMS))
                for arm in ARMS:
                    self.assertEqual(z[f"{arm}|{held[0]}"].shape, (len(SUPPORT), 64))
                    self.assertTrue(np.isfinite(z[f"{arm}|{held[0]}"]).all())


if __name__ == "__main__":
    unittest.main()
