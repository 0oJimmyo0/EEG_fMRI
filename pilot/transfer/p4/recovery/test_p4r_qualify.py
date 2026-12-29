#!/usr/bin/env python3
"""Synthetic regression fixtures for P4-R independent qualification audit."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p4r_qualify as q  # noqa: E402


def etype(t, lat, duration=None, code="", urevent_raw=None):
    return {"type": t, "latency": lat, "duration": duration,
            "code": code, "urevent_raw": urevent_raw}


class BoundaryAndTimingFixtures(unittest.TestCase):
    def test_boundary_restoration_and_constant_initial_crop(self):
        ure = [{"type": "R128", "latency": 1000.0},
               {"type": "R128", "latency": 1525.0},
               {"type": "R128", "latency": 2050.0}]
        events = [
            etype("boundary", 1.0, float("nan"), "New Segment", 1),
            etype("boundary", 100.5, 200.0, "", None),
            etype("R128", 750.0, 0.05, "", 1),
            etype("R128", 1275.0, 0.05, "", 2),
            etype("R128", 1800.0, 0.05, "", 3),
        ]
        b = q.boundary_analysis(events, pnts=4000)
        t = q.analyze_r128_timing(events, ure, 250.0, b)
        self.assertTrue(b["valid"])
        self.assertEqual(b["start_marker_count"], 1)
        self.assertEqual(t["retained_r128_count"], 3)
        self.assertTrue(t["link_ok"])
        self.assertTrue(t["order_ok"])
        self.assertEqual(t["residual_median_samples"], 50.0)
        self.assertEqual(t["residual_range_samples"], 0.0)
        self.assertTrue(t["residual_consistent_constant_crop"])

    def test_boundary_duration_inconsistency_rejected(self):
        ure = [{"type": "R128", "latency": 1000.0},
               {"type": "R128", "latency": 1525.0},
               {"type": "R128", "latency": 2050.0}]
        events = [
            etype("boundary", 100.5, 200.0, "", None),
            etype("boundary", 1300.5, 100.0, "", None),
            etype("R128", 750.0, 0.05, "", 1),
            etype("R128", 1275.0, 0.05, "", 2),
            etype("R128", 1800.0, 0.05, "", 3),
        ]
        b = q.boundary_analysis(events, pnts=4000)
        t = q.analyze_r128_timing(events, ure, 250.0, b)
        self.assertTrue(b["valid"])
        self.assertGreater(t["residual_range_samples"], 1.0)
        self.assertFalse(t["residual_consistent_constant_crop"])

    def test_boundary_half_sample_rule_and_geometry(self):
        # Boundary latency p+0.5 cuts between raw samples p-1 and p; in raw
        # sample-grid time the cut coordinate is latency-1 = p-0.5.
        events = [
            etype("boundary", 212.5, 185.0, "", None),
            etype("R128", 860.9, 0.05, "", 1),
            etype("boundary", 860.5, 420.0, "", None),
            etype("R128", 870.0, 0.05, "", 2),
        ]
        b = q.boundary_analysis(events, pnts=5000)
        self.assertEqual(b["cuts_raw_coordinate"], [211.5, 859.5])
        self.assertTrue(b["valid"])

    def test_missing_trigger_breaks_contiguous_block(self):
        n = 288
        start = 5000.0
        ure = [{"type": "R128", "latency": start + i * 525.0} for i in range(n)]
        missing = 100
        events = [etype("R128", start + i * 525.0, 0.05, "", i + 1)
                  for i in range(n) if i != missing]
        b = q.boundary_analysis(events, pnts=200000)
        t = q.analyze_r128_timing(events, ure, 250.0, b)
        self.assertTrue(t["urevent_ok"])
        self.assertTrue(t["link_ok"])
        self.assertNotIn(str(missing), t["ordinal_to_latency"])
        sup = q.compute_temporal_support({int(k): v for k, v in t["ordinal_to_latency"].items()},
                                         pnts=200000, cuts=[], margin_seconds=0.0)
        self.assertEqual(sup["n_blocks"], 2)
        self.assertEqual(sup["longest_contiguous_block"], max(missing, n - missing - 1))
        self.assertEqual(sup["valid_total_frames"], n - 1)

    def test_duplicate_trigger_ordinal_and_latency_rejected(self):
        n = 288
        start = 5000.0
        ure = [{"type": "R128", "latency": start + i * 525.0} for i in range(n)]
        events = [etype("R128", start + i * 525.0, 0.05, "", i + 1)
                  for i in range(n)]
        events.append(etype("R128", start + 10 * 525.0, 0.05, "", 11))
        b = q.boundary_analysis(events, pnts=200000)
        t = q.analyze_r128_timing(events, ure, 250.0, b)
        self.assertFalse(t["link_ok"])
        self.assertFalse(t["order_ok"])
        self.assertTrue(any("duplicate_ordinal" in x for x in t["issues"]))
        self.assertTrue(any("duplicate_latency" in x for x in t["issues"]))

    def test_invalid_boundary_durations_fail_closed(self):
        for bad in [0.0, -5.0, float("inf"), float("nan")]:
            events = [etype("boundary", 100.5, bad, "", None)]
            b = q.boundary_analysis(events, pnts=5000)
            self.assertFalse(b["valid"], msg=f"duration {bad} should fail")
            self.assertTrue(any("invalid_duration" in x for x in b["issues"]))
        # New Segment NaN is allowed only at recording start.
        ok = q.boundary_analysis([etype("boundary", 1.0, float("nan"), "New Segment", 1)], 5000)
        self.assertTrue(ok["valid"])
        shifted = q.boundary_analysis([etype("boundary", 50.0, float("nan"), "New Segment", 1)], 5000)
        self.assertFalse(shifted["valid"])

    def test_trigger_clock_offset_and_tolerance(self):
        n = 288
        ure_lats = [5000.0 + i * 525.0 for i in range(n)]
        rows = []
        for i, lat in enumerate(ure_lats):
            t = lat / 250.0 - 5.0
            rows.append((t, 5.0))
            if i % 2 == 0:
                rows.append((t + 0.016, 5.0))
        good = q.trigger_cluster_analysis(rows, ure_lats, 250.0)
        self.assertTrue(good["valid"])
        self.assertEqual(good["clusters"], n)
        self.assertLess(good["clock_residual_max_s"], 1e-9)
        # Move one pulse onset by 0.2 s: must exceed 0.05 s tolerance.
        shifted_rows = list(rows)
        target_idx = [i for i, r in enumerate(rows) if abs(r[0] - (ure_lats[140] / 250.0 - 5.0)) < 1e-6][0]
        shifted_rows[target_idx] = (shifted_rows[target_idx][0] + 0.2, 5.0)
        bad = q.trigger_cluster_analysis(shifted_rows, ure_lats, 250.0)
        self.assertFalse(bad["valid"])
        self.assertTrue(any("trigger_clock_residual" in x for x in bad["issues"]))
        # Dropping one cluster must fail cluster count.
        missing = q.trigger_cluster_analysis(rows[:40], ure_lats, 250.0)
        self.assertFalse(missing["valid"])
        self.assertTrue(any("trigger_cluster_count" in x for x in missing["issues"]))


class EndpointAndSupportFixtures(unittest.TestCase):
    def test_exact_16s_inclusive_endpoint_bounds(self):
        pnts = 16000
        n200 = max(int(round(pnts * 0.8)), 1)
        # sample250=4000 -> end200=3200 exactly -> window start at raw 0.
        ok, info = q.frame_window_valid(4001.0, pnts, cuts=[], margin_seconds=0.0)
        self.assertTrue(ok)
        self.assertEqual(info["end200"], 3200)
        self.assertEqual(info["t0_raw_grid"], 0.0)
        # One native sample earlier lacks full 3200-sample history.
        bad, info2 = q.frame_window_valid(4000.0, pnts, cuts=[], margin_seconds=0.0)
        self.assertFalse(bad)
        self.assertEqual(info2["end200"], 3199)
        # A boundary cut anywhere inside [t0,t1], including the inclusive
        # endpoint coordinate t1, invalidates the window.
        lat = 8001.0  # sample250=8000 -> end200=6400 -> t0=4000, t1=8000
        valid, i0 = q.frame_window_valid(lat, pnts, cuts=[], margin_seconds=0.0)
        self.assertTrue(valid)
        self.assertEqual(i0["t0_raw_grid"], 4000.0)
        self.assertEqual(i0["t1_raw_grid"], 8000.0)
        for cut in [4000.0, 6000.0, 8000.0]:
            crossed, _ = q.frame_window_valid(lat, pnts, cuts=[cut], margin_seconds=0.0)
            self.assertFalse(crossed, msg=f"cut {cut} should invalidate")
        outside, _ = q.frame_window_valid(lat, pnts, cuts=[3999.9, 8000.1], margin_seconds=0.0)
        self.assertTrue(outside)
        # Required preprocessing edge margin rejects near scan edge.
        edge_ok, _ = q.frame_window_valid(4001.0, pnts, cuts=[], margin_seconds=0.05)
        self.assertFalse(edge_ok)

    def test_fragmented_valid_blocks_and_allocation_rule(self):
        valid = [True, True, False, True, True, True, False, True]
        blocks = q.blocks_from_valid(valid)
        self.assertEqual([(b["start"], b["end"], b["length"]) for b in blocks],
                         [(0, 1, 2), (3, 5, 3), (7, 7, 1)])
        # Build a 120-frame fragmented support across three blocks.
        blocks = [{"start": 0, "end": 19, "length": 20},
                  {"start": 50, "end": 99, "length": 50},
                  {"start": 150, "end": 199, "length": 50}]
        support = q.select_fragmented_support_120(blocks)
        self.assertIsNotNone(support)
        self.assertEqual(len(support), 120)
        self.assertEqual(len(set(support)), 120)
        self.assertTrue(all(not (20 <= x < 50 or 100 <= x < 150) for x in support))
        # Deterministic and nested: N9 40 frame subset is always inside support.
        self.assertEqual(support, q.select_fragmented_support_120(blocks))
        for qv in (0.0, 0.25, 0.5, 0.999999):
            sub = q.select_nested_40(support, qv)
            self.assertEqual(len(sub), 40)
            self.assertTrue(set(sub).issubset(set(support)))
        self.assertEqual(q.select_nested_40(support, 0.0), support[:40])
        self.assertEqual(q.select_nested_40(support, 0.999999), support[80:120])
        # Too few valid frames cannot form support.
        self.assertIsNone(q.select_fragmented_support_120(
            [{"start": 0, "end": 118, "length": 119}]))
        # Adjacency/effective-information structural metrics.
        adj = q.adjacency_metrics(support)
        self.assertEqual(adj["n_selected_blocks"], 3)
        self.assertLess(adj["adjacent_lag1_pairs"], 119)
        self.assertLess(q.ar1_effective_n(support, 0.3), 120.0)
        self.assertAlmostEqual(q.ar1_effective_n(list(range(120)), 0.0), 120.0)

    def test_channel_order_and_montage_fixture(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "sub-x" / "ses-y"
            eeg = root / "eeg"
            eeg.mkdir(parents=True)
            names = ["Fp1", "Fp2", "F3", "Fz", "C3", "Cz", "P3", "Pz", "O1", "Oz"]
            header = "name\ttype\tunits\tsampling_frequency\n"
            rows = "".join(f"{n}\teeg\tuV\t250\n" for n in names)
            (eeg / "sub-x_ses-y_task-rest_channels.tsv").write_text(header + rows)
            audit = q.channel_montage_audit(root, set_chanlocs_labels=names)
            self.assertTrue(audit["set_chanlocs_exact_match_tsv_order"])
            self.assertTrue(audit["metadata_uV_250hz"])
            self.assertFalse(audit["montages"]["standard_10_20_19"]["complete"])
            # Same set but different order must be detected if comparing order.
            audit_bad = q.channel_montage_audit(root, set_chanlocs_labels=list(reversed(names)))
            self.assertFalse(audit_bad["set_chanlocs_exact_match_tsv_order"])


class IntegrityFixture(unittest.TestCase):
    def test_manifest_hash_detects_tamper(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "raw"
            root.mkdir()
            p = root / "a.bin"
            p.write_bytes(b"hello")
            obj = {"relative_path": "a.bin", "bytes": 5,
                   "sha256": hashlib.sha256(b"hello").hexdigest()}
            ok = q.hash_tree_against_manifest([obj], root)
            self.assertTrue(ok["all_exact"])
            self.assertEqual(ok["sha256_matches"], 1)
            p.write_bytes(b"hell0")
            bad = q.hash_tree_against_manifest([obj], root)
            self.assertFalse(bad["all_exact"])
            self.assertEqual(bad["sha256_matches"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
