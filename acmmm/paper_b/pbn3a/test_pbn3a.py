#!/usr/bin/env python3
"""PB-N3A synthetic verification tests and receipt writer."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import time
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
PARENT = os.path.dirname(HERE)
PBN1_DIR = os.path.join(PARENT, "pbn1")
if PBN1_DIR not in sys.path:
    sys.path.insert(0, PBN1_DIR)

from pbn3a_wear_data import (  # noqa: E402
    AnnotationInterval,
    ParticipantAnnotations,
    ProcessedFeatureStore,
    SupportMetadata,
    WearAnnotationStore,
    official_window_starts,
    support_from_window_starts,
    uniform_support,
)
from pbn3a_wear_adapter import (  # noqa: E402
    AcquisitionSession,
    INERTIAL,
    UNAVAILABLE,
    UnavailablePayload,
    VISUAL,
    periodic_visual_indices,
    periodic_visual_schedule,
)
import pbn1_schedule  # noqa: E402

TOL = 1e-10


def make_stores(participant="sbj_syn_1", T=17, Din=3, Dv=4, visual_verified=True, visual_unknown=True):
    st, en = uniform_support(T, 1.0, 0.5, 0.0)
    sup_i = SupportMetadata(st, en, en.copy(), True, False)
    sup_v = SupportMetadata(st, en, en.copy(), visual_verified, visual_unknown)
    rows = np.arange(T, dtype=np.float64)[:, None]
    fi = 100.0 * rows + 0.25 * np.arange(Din, dtype=np.float64)[None, :] + 0.1
    fv = 1000.0 * rows - 0.5 * np.arange(Dv, dtype=np.float64)[None, :] + 0.125
    return (
        ProcessedFeatureStore(participant, "inertial", fi, sup_i),
        ProcessedFeatureStore(participant, "visual", fv, sup_v),
    )


class Boom:
    def __array__(self, *args, **kwargs):
        raise AssertionError("payload should not have been inspected")


class TestPBN3A(unittest.TestCase):
    def test_spec_manifest_and_preserved_prior_artifacts(self):
        spec_path = os.path.join(HERE, "CMJ_PBN3A_SPEC_FROZEN.json")
        man_path = os.path.join(HERE, "CMJ_PBN3A_ACQUISITION_MANIFEST.json")
        spec = json.load(open(spec_path, encoding="utf-8"))
        man = json.load(open(man_path, encoding="utf-8"))
        self.assertEqual(spec["status"], "FROZEN_BEFORE_FEATURE_PAYLOAD_DOWNLOAD")
        self.assertEqual(man["status"], "FROZEN_BEFORE_FEATURE_PAYLOAD_DOWNLOAD")
        self.assertTrue(man["frozen_before_feature_payloads"])
        self.assertEqual(man["split_selection"]["selected_participants_ascending"], ["sbj_1", "sbj_2"])
        self.assertEqual(sum(x["expected_size_bytes"] for x in man["files"]), man["expected_total_selected_bytes"])
        self.assertEqual(man["expected_total_selected_bytes"], 268835228)
        self.assertEqual(spec["resource_limits"]["gpu_hours_max"], 0.0)
        repo = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
        for rel, expected in spec["preserved_prior_artifacts"]["pbn1_spec_and_modules_sha256"].items():
            p = os.path.join(repo, rel)
            self.assertEqual(hashlib.sha256(open(p, "rb").read()).hexdigest(), expected)
        for rel, expected in spec["preserved_prior_artifacts"]["pbn2_spec_and_observation_sha256"].items():
            p = os.path.join(repo, rel)
            self.assertEqual(hashlib.sha256(open(p, "rb").read()).hexdigest(), expected)

    def test_official_preprocessing_parity(self):
        # Exact window counts for acquired sbj_1/sbj_2 durations.
        for dur, expected in ((2778.0, 5554), (3564.0, 7126)):
            n_samples = int(round(dur * 50.0))
            starts = official_window_starts(n_samples, 50, 50)
            self.assertEqual(starts.size, expected)
            self.assertEqual(int(starts[0]), 0)
            self.assertLess(int(starts[-1]), n_samples - 50)
            self.assertEqual(int(starts[-1]) + 25, n_samples - 50) if expected in (5554,) else None
            st, en = support_from_window_starts(starts / 50.0, 1.0)
            ust, uen = uniform_support(expected, 1.0, 0.5, 0.0)
            np.testing.assert_allclose(st, ust, atol=TOL, rtol=TOL)
            np.testing.assert_allclose(en, uen, atol=TOL, rtol=TOL)
            fstarts = official_window_starts(int(round(dur * 60.0)), 60, 50)
            self.assertEqual(fstarts.size, expected)
            fst, fen = support_from_window_starts(fstarts / 60.0, 1.0)
            np.testing.assert_allclose(fst, st, atol=TOL, rtol=TOL)
            np.testing.assert_allclose(fen, en, atol=TOL, rtol=TOL)
        # Loader offset consistency: seconds*60/30 - feat_offset grid equals center alignment.
        feat_offset = 0.5 * 60 / 30
        for t in range(5):
            center_s = t * 0.5 + 0.5
            grid = center_s * 60 / 30 - feat_offset
            self.assertAlmostEqual(grid, float(t), places=14)
        with self.assertRaises(ValueError):
            official_window_starts(100, 0, 50)
        with self.assertRaises(ValueError):
            official_window_starts(100, 50, -1)

    def test_store_validation_and_template_timing(self):
        si, sv = make_stores()
        self.assertEqual((si.T, si.D, si.modality), (17, 3, "inertial"))
        self.assertEqual((sv.T, sv.D, sv.modality), (17, 4, "visual"))
        self.assertTrue(si.window_end_provenance_verified)
        self.assertTrue(sv.unknown_or_noncausal_support)
        np.testing.assert_allclose(si.support_start_s, np.arange(17) * 0.5, atol=TOL, rtol=TOL)
        np.testing.assert_allclose(si.support_end_s, np.arange(17) * 0.5 + 1.0, atol=TOL, rtol=TOL)
        np.testing.assert_allclose(si.earliest_availability_s, si.support_end_s, atol=TOL, rtol=TOL)
        # immutable feature array
        with self.assertRaises(ValueError):
            si.features[0, 0] = 1.0
        st, en = uniform_support(4, 1.0, 0.5, 0.0)
        bad = np.zeros((4, 2), dtype=np.float64)
        bad[1, 0] = np.nan
        with self.assertRaises(ValueError):
            ProcessedFeatureStore("x", "inertial", bad, SupportMetadata(st, en, en.copy(), True, False))
        with self.assertRaises(ValueError):
            ProcessedFeatureStore("x", "inertial", np.zeros((4, 2), dtype=np.float32), SupportMetadata(st, en, en.copy(), True, False))
        with self.assertRaises(ValueError):
            ProcessedFeatureStore("x", "inertial", np.zeros((4, 2), dtype=np.float64), SupportMetadata(st, en, en - 0.1, True, False))
        with self.assertRaises(ValueError):
            ProcessedFeatureStore("x", "inertial", np.zeros((4, 2), dtype=np.float64), SupportMetadata(st, en, en.copy(), False, False))
        late = en + 0.5
        sup_late = SupportMetadata(st, en, late, False, False)
        s_late = ProcessedFeatureStore("x", "visual", np.zeros((4, 2), dtype=np.float64), sup_late)
        np.testing.assert_allclose(s_late.earliest_availability_s, late, atol=TOL, rtol=TOL)
        with self.assertRaises(ValueError):
            ProcessedFeatureStore("x", "visual", np.zeros((4, 2), dtype=np.float64), SupportMetadata(st, en, en.copy(), False, True))

    def test_participant_isolation_and_boundary_reset(self):
        si1, sv1 = make_stores("p1", 17, 3, 4)
        si2, sv2 = make_stores("p2", 10, 2, 3)
        with self.assertRaises(ValueError):
            AcquisitionSession("p1", si1, sv2)
        s = AcquisitionSession("p1", si1, sv1, visual_cost=2.5)
        s.authorize_periodic(3, 0)
        v1 = s.build_policy_view(4, s.collect_authorized_payloads(4))
        self.assertEqual(v1["obs"]["inertial"].shape, (5, 3))
        self.assertEqual(v1["obs"]["visual"].shape, (5, 4))
        self.assertEqual(v1["visual_count"], 6)
        self.assertEqual(v1["total_visual_cost"], 15.0)
        s.reset_participant("p2", si2, sv2, visual_cost=2.5)
        self.assertEqual(s.participant_id, "p2")
        self.assertEqual(s.visual_count, 0)
        self.assertEqual(s.total_visual_cost, 0.0)
        self.assertEqual(s.authorized_rows, [])
        self.assertFalse(s.visual_authorized.any())
        self.assertEqual(s.boundary_reset_count, 1)
        # No p1 authorization leaks; p2 view shapes and masks are clean.
        v2 = s.build_policy_view(2, {(0, 0): si2.features[0], (1, 0): si2.features[1]})
        self.assertEqual(v2["obs"]["inertial"].shape, (3, 2))
        self.assertEqual(v2["obs"]["visual"].shape, (3, 3))
        self.assertEqual(int(v2["mask"]["visual"].sum()), 0)
        self.assertEqual(int(v2["mask"]["inertial"].sum()), 2)
        s.authorize_periodic(2, 0)
        self.assertEqual(s.visual_count, 5)
        self.assertEqual(s.total_visual_cost, 12.5)
        with self.assertRaises(ValueError):
            s.reset_participant("p1", si2, sv2)
        with self.assertRaises(ValueError):
            AcquisitionSession("p1", si2, sv1)

    def test_strict_view_sentinel_future_hidden_invariance(self):
        si, sv = make_stores()
        s = AcquisitionSession("sbj_syn_1", si, sv, visual_cost=2.5)
        s.authorize_visual(0, 0)
        pl = {(0, 0): si.features[0], (1, 0): si.features[1], (2, 0): si.features[2], (0, 1): UNAVAILABLE}
        v = s.build_policy_view(2, pl)
        self.assertEqual(v["t"], 2)
        self.assertEqual(int(v["mask"]["inertial"].sum()), 3)
        self.assertEqual(int(v["mask"]["visual"].sum()), 0)
        self.assertTrue(np.all(v["obs"]["visual"] == 0.0))
        self.assertEqual(si.read_count, 0)
        self.assertEqual(sv.read_count, 0)
        with self.assertRaises(ValueError):
            s.build_policy_view(2, {(3, 0): si.features[3]})
        with self.assertRaises(ValueError):
            s.build_policy_view(2, {(1, 1): sv.features[0]})
        # Singleton sentinel never inspected.
        boom_sentinel = UnavailablePayload()
        with self.assertRaises(ValueError):
            s.build_policy_view(0, {(0, 0): boom_sentinel})
        # Hidden/future store perturbation does not affect policy view.
        fv_mod = np.array(sv.features, copy=True)
        fv_mod[3:, :] = 999999.0
        sup_v = SupportMetadata(sv.support_start_s, sv.support_end_s, sv.earliest_availability_s, True, True)
        sv_mod = ProcessedFeatureStore("sbj_syn_1", "visual", fv_mod, sup_v)
        s2 = AcquisitionSession("sbj_syn_1", si, sv_mod, visual_cost=2.5)
        s2.authorize_visual(0, 0)
        v2 = s2.build_policy_view(2, pl)
        for modality in ("inertial", "visual"):
            np.testing.assert_array_equal(v["obs"][modality], v2["obs"][modality])
            np.testing.assert_array_equal(v["mask"][modality], v2["mask"][modality])
        self.assertEqual((si.read_count, sv.read_count, sv_mod.read_count), (0, 0, 0))
        # No label/annotation fields in policy view.
        self.assertFalse(any(("label" in k.lower() or "annot" in k.lower()) for k in v.keys()))
        self.assertTrue(set(v["obs"].keys()) == {"inertial", "visual"})

    def test_unauthorized_visual_payload_rejection(self):
        si, sv = make_stores()
        s = AcquisitionSession("sbj_syn_1", si, sv, visual_cost=2.5)
        # Unauthorized current/future visual payloads rejected before inspection.
        with self.assertRaises(ValueError):
            s.build_policy_view(0, {(0, 1): Boom()})
        with self.assertRaises(ValueError):
            s.build_policy_view(2, {(2, 1): Boom()})
        with self.assertRaises(ValueError):
            s.build_policy_view(2, {(3, 1): Boom()})
        with self.assertRaises(ValueError):
            s.build_policy_view(2, {(0, 1): Boom()})  # unauthorized past also rejected
        # Authorize row 0 at tick 0; still unavailable to decision at tick 0 (strictly earlier only).
        ev = s.authorize_visual(0, 0)
        self.assertEqual(ev["count_after"], 1)
        with self.assertRaises(ValueError):
            s.build_policy_view(0, {(0, 1): Boom()})
        # At tick 1 row 0 authorized prior is acceptable if supplied; current row 1 rejected.
        v = s.build_policy_view(1, {(0, 1): sv.features[0], (1, 0): si.features[1]})
        self.assertEqual(int(v["mask"]["visual"][0]), 1)
        np.testing.assert_allclose(v["obs"]["visual"][0], sv.features[0], atol=TOL, rtol=TOL)
        with self.assertRaises(ValueError):
            s.build_policy_view(1, {(1, 1): Boom()})
        with self.assertRaises(ValueError):
            s.build_policy_view(1, {(2, 1): Boom()})
        # Authorize row1 at tick1: event_tick==decision_tick excluded at t=1, visible at t=2.
        s.authorize_visual(1, 1)
        with self.assertRaises(ValueError):
            s.build_policy_view(1, {(1, 1): sv.features[1]})
        v2 = s.build_policy_view(2, {(0, 1): sv.features[0], (1, 1): sv.features[1], (0, 0): si.features[0]})
        self.assertEqual(int(v2["mask"]["visual"].sum()), 2)
        # Duplicate authorization and future-row/early-availability auth rejected.
        with self.assertRaises(ValueError):
            s.authorize_visual(0, 2)
        with self.assertRaises(ValueError):
            s.authorize_visual(5, 4)
        self.assertEqual(s.visual_count, 2)
        self.assertEqual(s.total_visual_cost, 5.0)
        # Unauthorized visual key with UNAVAILABLE sentinel still rejected as key, not converted.
        with self.assertRaises(ValueError):
            s.build_policy_view(2, {(1, 1): UNAVAILABLE, (2, 1): UNAVAILABLE})

    def test_periodic_schedules_strides_and_budget(self):
        visual_cost = 2.5
        for participant, T, Din, Dv in (("sbj_syn_1", 17, 3, 4), ("sbj_syn_2", 10, 2, 3)):
            for stride in (2, 3, 5, 10):
                si, sv = make_stores(participant, T, Din, Dv)
                sess = AcquisitionSession(participant, si, sv, visual_cost=visual_cost)
                expected = np.zeros(T, dtype=np.int8)
                expected[::stride] = 1
                np.testing.assert_array_equal(periodic_visual_schedule(T, stride, 0), expected)
                expected_idx = [t for t in range(T) if t % stride == 0]
                np.testing.assert_array_equal(periodic_visual_indices(T, stride, 0), np.asarray(expected_idx, dtype=np.int64))
                count = sess.authorize_periodic(stride, 0)
                self.assertEqual(count, len(expected_idx))
                self.assertEqual(sess.visual_count, len(expected_idx))
                self.assertEqual(sess.total_visual_cost, len(expected_idx) * visual_cost)
                self.assertEqual(sess.authorized_rows, expected_idx)
                for t in (0, T // 2, T - 1):
                    payloads = sess.collect_authorized_payloads(t)
                    v = sess.build_policy_view(t, payloads)
                    self.assertEqual(v["visual_count"], len(expected_idx))
                    self.assertEqual(v["total_visual_cost"], len(expected_idx) * visual_cost)
                    self.assertEqual(int(v["mask"]["inertial"].sum()), t + 1)
                    expected_visible = np.zeros(t + 1, dtype=np.int8)
                    for u in range(t):
                        if expected[u] == 1:
                            expected_visible[u] = 1
                    np.testing.assert_array_equal(v["mask"]["visual"], expected_visible)
                    np.testing.assert_array_equal(
                        v["reference_schedule"][:, VISUAL].astype(np.int8), expected_visible
                    )
                with self.assertRaises(ValueError):
                    sess.authorize_visual(0, 0)
                self.assertEqual(sess.visual_count, len(expected_idx))
        # Nonzero phase and invalid schedule params.
        sched = periodic_visual_schedule(12, 5, 2)
        self.assertEqual(np.flatnonzero(sched).tolist(), [2, 7])
        with self.assertRaises(ValueError):
            periodic_visual_schedule(0, 2, 0)
        with self.assertRaises(ValueError):
            periodic_visual_schedule(10, 0, 0)
        with self.assertRaises(ValueError):
            periodic_visual_schedule(10, 5, 5)

    def test_pb_n1_single_exchange_invariants_generalization(self):
        T, stride = 17, 3
        A1 = periodic_visual_schedule(T, stride, 0).astype(np.int8)
        A = np.column_stack([np.ones(T, dtype=np.int8), A1])
        costs = [1.0, 4.0]
        valid = pbn1_schedule.enumerate_valid_exchanges(A, costs)
        self.assertGreater(len(valid), 0)
        for t, s, m in valid:
            A2 = pbn1_schedule.apply_exchange(A, t, s, m, costs)
            self.assertEqual(m, 1)
            self.assertTrue(np.array_equal(A2[:, 0], A[:, 0]))
            self.assertTrue(np.array_equal(A[:t, :], A2[:t, :]))
            self.assertTrue(np.array_equal(A2.sum(axis=0), A.sum(axis=0)))
            self.assertLessEqual(abs(pbn1_schedule.total_cost(A, costs) - pbn1_schedule.total_cost(A2, costs)), 1e-12)
            # Adapter schedule matches the binary visual column and exact count/cost.
            si, sv = make_stores("sbj_syn_1", T, 3, 4)
            sess = AcquisitionSession("sbj_syn_1", si, sv, visual_cost=4.0)
            for idx in np.flatnonzero(A2[:, 1]):
                sess.authorize_visual(int(idx), int(idx))
            self.assertEqual(sess.visual_count, int(A2[:, 1].sum()))
            self.assertEqual(sess.visual_count, int(A[:, 1].sum()))
            self.assertEqual(sess.total_visual_cost, sess.visual_count * 4.0)
        with self.assertRaises(ValueError):
            pbn1_schedule.apply_exchange(A, 0, 3, 1, costs)  # A[0,1] already 1
        with self.assertRaises(ValueError):
            pbn1_schedule.apply_exchange(A, 1, 3, 0, costs)  # cheap modality not exchangeable

    def test_label_isolation_separate_annotation_interface(self):
        raw = {
            "version": "Wear",
            "label_dict": {f"act{i}": i for i in range(18)},
            "database": {
                "sbj_1": {
                    "subset": "Training",
                    "duration": 10.0,
                    "fps": 60,
                    "annotations": [
                        {"label": "act0", "segment": [0.5, 2.0], "segment (frames)": [30.0, 120.0], "label_id": 0},
                        {"label": "act1", "segment": [3.0, 4.0], "segment (frames)": [180.0, 240.0], "label_id": 1},
                    ],
                }
            },
        }
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "ann.json")
            json.dump(raw, open(p, "w"))
            ann = WearAnnotationStore(p)
            self.assertEqual(ann.participant_ids(), ["sbj_1"])
            self.assertEqual(len(ann.intervals("sbj_1")), 2)
            self.assertEqual(ann.label_at("sbj_1", 0.6, 1.5), "act0")
            self.assertEqual(ann.label_at("sbj_1", 0.1, 0.4), "null")
            self.assertEqual(ann.label_at("sbj_1", 2.0, 3.1), "null")
            bg = ann.background_intervals("sbj_1")
            self.assertEqual(bg[0], (0.0, 0.5))
            self.assertEqual(bg[-1], (4.0, 10.0))
            si, sv = make_stores("sbj_1", 5, 2, 2)
            s = AcquisitionSession("sbj_1", si, sv)
            with self.assertRaises(TypeError):
                s.build_policy_view(1, {}, annotations=ann)
            with self.assertRaises((ValueError, TypeError)):
                s.build_policy_view(1, {(0, 0): ann})
            with self.assertRaises(TypeError):
                AcquisitionSession("sbj_1", si, sv, annotations=ann)
            self.assertFalse(hasattr(s, "annotations"))
        # Malformed annotation JSON rejected.
        bad = dict(raw)
        bad["database"] = {"sbj_1": {"subset": "Training", "duration": 10.0, "fps": 60, "annotations": [{"label": "act0", "segment": [2.0, 1.0], "label_id": 0}]}}
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "bad.json")
            json.dump(bad, open(p, "w"))
            with self.assertRaises(ValueError):
                WearAnnotationStore(p)

    def test_determinism_replay_and_malformed_inputs(self):
        def run_once():
            si, sv = make_stores("sbj_syn_1", 17, 3, 4)
            s = AcquisitionSession("sbj_syn_1", si, sv, visual_cost=2.5)
            s.authorize_periodic(3, 0)
            v = s.build_policy_view(16, s.collect_authorized_payloads(16))
            h = hashlib.sha256()
            h.update(v["obs"]["inertial"].tobytes())
            h.update(v["obs"]["visual"].tobytes())
            h.update(v["mask"]["inertial"].tobytes())
            h.update(v["mask"]["visual"].tobytes())
            h.update(v["reference_schedule"].tobytes())
            return h.hexdigest(), s.state_digest_fields(), v["total_visual_cost"]
        r1 = run_once()
        r2 = run_once()
        self.assertEqual(r1, r2)
        si, sv = make_stores("sbj_syn_1", 17, 3, 4)
        s = AcquisitionSession("sbj_syn_1", si, sv, visual_cost=2.5)
        s.authorize_visual(0, 0)
        malformed_payloads = [
            None,
            {(0,): si.features[0]},
            {(True, 0): si.features[0]},
            {(0, True): si.features[0]},
            {(-1, 0): si.features[0]},
            {(0, 2): si.features[0]},
            {(0, 0): np.zeros(4)},
            {(0, 0): np.asarray([np.nan, 0.0, 0.0])},
            {(0, 0): np.asarray([np.inf, 0.0, 0.0])},
            {(0, 1): np.zeros(3)},
        ]
        for pl in malformed_payloads:
            with self.assertRaises((ValueError, TypeError)):
                s.build_policy_view(1, pl)
        with self.assertRaises(ValueError):
            AcquisitionSession("sbj_syn_1", si, sv, visual_cost=0.0)
        with self.assertRaises(ValueError):
            AcquisitionSession("sbj_syn_1", si, sv, visual_cost=float("nan"))
        with self.assertRaises(ValueError):
            AcquisitionSession("sbj_syn_1", si, sv, inertial_cost=-1.0)
        # Misaligned T/store timing rejected.
        si_short, _ = make_stores("sbj_syn_1", 10, 3, 4)
        with self.assertRaises(ValueError):
            AcquisitionSession("sbj_syn_1", si_short, sv)
        sw = make_stores("sbj_syn_1", 17, 3, 4)[1]
        st_shift, en_shift = uniform_support(17, 1.0, 0.5, 0.25)
        sv_shift = ProcessedFeatureStore("sbj_syn_1", "visual", sw.features, SupportMetadata(st_shift, en_shift, en_shift.copy(), True, True))
        with self.assertRaises(ValueError):
            AcquisitionSession("sbj_syn_1", si, sv_shift)

    def test_data_verification_summary_and_real_adapter_smoke(self):
        p = os.path.join(HERE, "CMJ_PBN3A_DATA_VERIFICATION_SUMMARY.json")
        self.assertTrue(os.path.isfile(p))
        d = json.load(open(p, encoding="utf-8"))
        self.assertEqual(d["status"], "VERIFIED")
        self.assertEqual(d["manifest_sha256"], hashlib.sha256(open(os.path.join(HERE, "CMJ_PBN3A_ACQUISITION_MANIFEST.json"), "rb").read()).hexdigest())
        ann = [f for f in d["files"] if f["modality"] == "annotations"][0]
        self.assertTrue(ann["size_match"])
        self.assertEqual(ann["selected_participants"]["sbj_1"]["duration_s"], 2778.0)
        self.assertEqual(ann["selected_participants"]["sbj_2"]["duration_s"], 3564.0)
        features = [f for f in d["files"] if f["modality"] != "annotations"]
        self.assertEqual(len(features), 4)
        expected_shapes = {
            ("sbj_1", "inertial"): [5554, 600],
            ("sbj_2", "inertial"): [7126, 600],
            ("sbj_1", "visual"): [5554, 2048],
            ("sbj_2", "visual"): [7126, 2048],
        }
        for f in features:
            self.assertTrue(f["size_match"] and f["shape_match"] and f["dtype_match"] and f["finite_all"])
            self.assertTrue(f["row_count_matches_annotation_duration"])
            self.assertTrue(f["uniform_support_matches_official"])
            self.assertEqual(f["shape"], expected_shapes[(f["participant"], f["modality"])])
            self.assertEqual(f["dtype"], "float64")
            self.assertEqual(len(f["sha256"]), 64)
        self.assertEqual(len(d["adapter_real_smoke"]), 2)
        for sm in d["adapter_real_smoke"]:
            self.assertTrue(sm["exact_count_match"] and sm["exact_cost_match"] and sm["policy_view_has_no_labels"])
            self.assertTrue(sm["visual_unknown_or_noncausal_support_flagged"])
            self.assertTrue(sm["inertial_provenance_verified"])

    def test_access_computation_physical_distinction_and_scope_text(self):
        spec = json.load(open(os.path.join(HERE, "CMJ_PBN3A_SPEC_FROZEN.json"), encoding="utf-8"))
        note = spec["temporal_semantics_frozen"]["precomputation_vs_access_distinction"]
        self.assertIn("does not control physical camera/sensor acquisition", note)
        self.assertIn("no energy-saving claim", note)
        self.assertIn("unknown_or_noncausal_support_flag=true", spec["temporal_semantics_frozen"]["visual_provenance_status"])


class _Recorder(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.passed_names = []

    def addSuccess(self, test):
        super().addSuccess(test)
        self.passed_names.append(test._testMethodName)


def main():
    t0 = time.time()
    c0 = time.process_time()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestPBN3A)
    runner = unittest.TextTestRunner(verbosity=2, resultclass=_Recorder)
    result = runner.run(suite)
    wall = time.time() - t0
    cpu = time.process_time() - c0
    failed_names = [t._testMethodName for t, _ in result.failures + result.errors]
    receipt = {
        "schema": "cmj-pbn3a-unit-tests-receipt-v1",
        "stage": "PB-N3A — WEAR Data and Temporal Acquisition Qualification",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "PASSED" if result.wasSuccessful() else "FAILED",
        "tests_run": result.testsRun,
        "tests_passed": len(result.passed_names),
        "tests_failed": len(result.failures) + len(result.errors),
        "passed_test_names": sorted(result.passed_names),
        "failed_test_names": sorted(failed_names),
        "wall_seconds": wall,
        "process_cpu_seconds": cpu,
        "process_cpu_hours": cpu / 3600.0,
        "tolerance": {"atol": TOL, "rtol": TOL, "equal_nan": False},
    }
    rp = os.path.join(HERE, "CMJ_PBN3A_UNIT_TESTS_RECEIPT.json")
    with open(rp, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2)
        f.write("\n")
    print("receipt", rp, receipt["status"], receipt["tests_passed"], "/", receipt["tests_run"])
    if not result.wasSuccessful():
        sys.exit(1)


if __name__ == "__main__":
    main()
