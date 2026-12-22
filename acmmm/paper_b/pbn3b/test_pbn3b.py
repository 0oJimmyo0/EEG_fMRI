#!/usr/bin/env python3
"""PB-N3B unit tests: data integrity, labels, current-row-only wrappers, split isolation."""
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
PBN3A_DIR = os.path.abspath(os.path.join(HERE, "..", "pbn3a"))
if PBN3A_DIR not in sys.path:
    sys.path.insert(0, PBN3A_DIR)

from pbn3b_data import (  # noqa: E402
    CAMPAIGN_SPEC, DEV_PARTICIPANTS, EXPECTED_T, GROUPS, WearDevRepository,
    DevAnnotationStore, feature_path, load_campaign_spec, rotations,
    sha256_file, temporal_support,
)
from pbn3b_wrappers import CurrentRowAcquisitionWrapper, validate_current_row_schedule  # noqa: E402
from pbn3a_wear_data import ProcessedFeatureStore, SupportMetadata, uniform_support  # noqa: E402


def make_stores(participant="sbj_1", T=17, Din=3, Dv=4):
    st, en = uniform_support(T, 1.0, 0.5, 0.0)
    si = ProcessedFeatureStore(participant, "inertial", np.arange(T * Din, dtype=np.float64).reshape(T, Din),
                               SupportMetadata(st, en, en.copy(), True, False))
    sv = ProcessedFeatureStore(participant, "visual", np.arange(T * Dv, dtype=np.float64).reshape(T, Dv) + 0.5,
                               SupportMetadata(st, en, en.copy(), True, True))
    return si, sv


class TestPBN3B(unittest.TestCase):
    def test_frozen_spec_manifest_checklist_and_hashes(self):
        spec = json.load(open(CAMPAIGN_SPEC, encoding="utf-8"))
        self.assertEqual(spec["status"], "FROZEN_BEFORE_PREDICTIVE_SCORING")
        self.assertEqual(spec["base_head"], "a4641ae6c207c00cbb38471c0d7b5d621d03bc16")
        self.assertEqual(spec["PB_N3C_temporal_backbone"]["gru"]["input_size"], 258)
        self.assertEqual(spec["PB_N3C_temporal_backbone"]["standardization"]["std_floor"], 1e-6)
        man = json.load(open(os.path.join(HERE, "CMJ_PBN3B_ACQUISITION_MANIFEST.json"), encoding="utf-8"))
        self.assertEqual(man["status"], "FROZEN_BEFORE_FEATURE_PAYLOAD_DOWNLOAD")
        self.assertEqual(man["expected_total_feature_bytes"], 1922473024)
        self.assertEqual(len(man["files"]), 30)
        chk = json.load(open(os.path.join(HERE, "CMJ_PBN3B_CHECKLIST.json"), encoding="utf-8"))
        self.assertEqual(chk["frozen_hashes"]["CMJ_PBN3B_CAMPAIGN_SPEC_FROZEN.json"], sha256_file(CAMPAIGN_SPEC))
        self.assertEqual(chk["frozen_hashes"]["CMJ_PBN3B_ACQUISITION_MANIFEST.json"], sha256_file(os.path.join(HERE, "CMJ_PBN3B_ACQUISITION_MANIFEST.json")))
        self.assertTrue(spec["data"]["acquisition_wrappers"]["current_row_only"])
        self.assertFalse(spec["data"]["acquisition_wrappers"]["retrospective_acquisition_allowed"])

    def test_groups_and_rotation_isolation(self):
        self.assertEqual(sorted(sum(GROUPS.values(), [])), sorted(DEV_PARTICIPANTS))
        self.assertEqual(len(set(sum(GROUPS.values(), []))), 17)
        for r in rotations():
            ev, pf, bt = set(r["evaluation"]), set(r["policy_fit"]), set(r["backbone_train"])
            self.assertEqual(ev | pf | bt, set(DEV_PARTICIPANTS))
            self.assertFalse(ev & pf)
            self.assertFalse(ev & bt)
            self.assertFalse(pf & bt)
            self.assertEqual(len(ev), {"G0": 5, "G1": 4, "G2": 4, "G3": 4}[r["evaluation_group"]])

    def test_data_summary_and_no_sbj0(self):
        d = json.load(open(os.path.join(HERE, "CMJ_PBN3B_DATA_VERIFICATION_SUMMARY.json"), encoding="utf-8"))
        self.assertEqual(d["status"], "VERIFIED")
        self.assertFalse(d["sbj0_feature_access_or_presence"])
        self.assertTrue(d["pb_n3a_read_only_files_unchanged"])
        self.assertTrue(d["group_partition_exact"])
        self.assertTrue(d["rotation_role_partition_exact"])
        self.assertEqual(d["feature_file_count"], 34)
        self.assertEqual(len(d["files"]), 34)
        for f in d["files"]:
            self.assertTrue(f["row_count_match"] and f["dtype_match"] and f["finite_all"] and f["participant_filename_match"])
            self.assertEqual(f["shape"][0], EXPECTED_T[int(f["participant"].split("_")[1])])
        with self.assertRaises(ValueError):
            feature_path("sbj_0", "inertial")
        with self.assertRaises(ValueError):
            feature_path("sbj_18", "visual")
        with self.assertRaises(ValueError):
            feature_path("sbj_test_1", "visual")

    def test_annotation_midpoint_half_open_and_conflict_rejection(self):
        label_dict = {f"act{i}": i for i in range(18)}
        def write_ann(anns):
            obj = {"version": "Wear", "label_dict": label_dict, "database": {
                "sbj_1": {"subset": "Training", "duration": 10.0, "fps": 60, "annotations": anns},
                "sbj_2": {"subset": "Training", "duration": 10.0, "fps": 60, "annotations": []},
                "sbj_3": {"subset": "Training", "duration": 10.0, "fps": 60, "annotations": []},
                "sbj_4": {"subset": "Training", "duration": 10.0, "fps": 60, "annotations": []},
                "sbj_5": {"subset": "Training", "duration": 10.0, "fps": 60, "annotations": []},
                "sbj_6": {"subset": "Training", "duration": 10.0, "fps": 60, "annotations": []},
                "sbj_7": {"subset": "Training", "duration": 10.0, "fps": 60, "annotations": []},
                "sbj_8": {"subset": "Training", "duration": 10.0, "fps": 60, "annotations": []},
                "sbj_9": {"subset": "Training", "duration": 10.0, "fps": 60, "annotations": []},
                "sbj_10": {"subset": "Training", "duration": 10.0, "fps": 60, "annotations": []},
                "sbj_11": {"subset": "Training", "duration": 10.0, "fps": 60, "annotations": []},
                "sbj_12": {"subset": "Training", "duration": 10.0, "fps": 60, "annotations": []},
                "sbj_13": {"subset": "Training", "duration": 10.0, "fps": 60, "annotations": []},
                "sbj_14": {"subset": "Training", "duration": 10.0, "fps": 60, "annotations": []},
                "sbj_15": {"subset": "Training", "duration": 10.0, "fps": 60, "annotations": []},
                "sbj_16": {"subset": "Training", "duration": 10.0, "fps": 60, "annotations": []},
                "sbj_17": {"subset": "Training", "duration": 10.0, "fps": 60, "annotations": []},
            }}
            td = tempfile.mkdtemp()
            p = os.path.join(td, "a.json")
            json.dump(obj, open(p, "w"))
            return p
        # interval [0.5,2.0) covers midpoints 0.5,1.0,1.5 but not 2.0.
        p = write_ann([{"label": "act0", "segment": [0.5, 2.0], "segment (frames)": [30.0, 120.0], "label_id": 0},
                       {"label": "act1", "segment": [3.0, 4.0], "segment (frames)": [180.0, 240.0], "label_id": 1}])
        store = DevAnnotationStore(p)
        labels = store.labels_for_T("sbj_1", EXPECTED_T[1])
        mid = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
        # direct rule check for first six rows via independent formula
        intervals = [(0.5, 2.0, 1), (3.0, 4.0, 2)]
        for t, m in enumerate(mid):
            exp = 0
            for s, e, c in intervals:
                if s <= m < e:
                    exp = c
            self.assertEqual(int(labels[t]), exp)
        # adjacent intervals allowed; overlapping rejected.
        p_adj = write_ann([{"label": "act0", "segment": [0.5, 2.0], "label_id": 0}, {"label": "act1", "segment": [2.0, 3.0], "label_id": 1}])
        DevAnnotationStore(p_adj)
        p_bad = write_ann([{"label": "act0", "segment": [0.5, 2.1], "label_id": 0}, {"label": "act1", "segment": [2.0, 3.0], "label_id": 1}])
        with self.assertRaises(ValueError):
            DevAnnotationStore(p_bad)
        p_bad2 = write_ann([{"label": "act0", "segment": [0.5, 2.0], "label_id": 1}])
        with self.assertRaises(ValueError):
            DevAnnotationStore(p_bad2)

    def test_real_annotation_labels_and_isolation(self):
        repo = WearDevRepository()
        for p in ("sbj_1", "sbj_2", "sbj_17"):
            lab = repo.get_labels(p)
            self.assertEqual(lab.shape, (EXPECTED_T[int(p.split("_")[1])],))
            self.assertTrue(((lab >= 0) & (lab <= 18)).all())
            self.assertEqual(lab.dtype, np.int64)
            self.assertFalse(lab.flags.writeable)
            self.assertTrue((lab == 0).any() and (lab > 0).any())
        data = repo.get_participant("sbj_1")
        self.assertEqual(data["inertial_raw_float32"].shape, (5554, 600))
        self.assertEqual(data["visual_raw_float32"].shape, (5554, 2048))
        self.assertEqual(data["inertial_raw_float32"].dtype, np.float32)
        self.assertIn("labels", data)
        # labels are not in policy input structures constructed by wrappers
        si, sv = make_stores("sbj_1")
        w = CurrentRowAcquisitionWrapper("sbj_1", si, sv)
        w.authorize_current_visual(0)
        view = w.build_policy_view(1, w.collect_authorized_payloads(1))
        self.assertFalse(any("label" in k.lower() or "annot" in k.lower() for k in view.keys()))

    def test_current_row_only_wrapper_rejects_retrospective_and_future(self):
        si, sv = make_stores("sbj_1")
        w = CurrentRowAcquisitionWrapper("sbj_1", si, sv, visual_cost=2.0)
        with self.assertRaises(ValueError):
            w.authorize_visual(0, 1)  # retrospective
        with self.assertRaises(ValueError):
            w.authorize_visual(2, 1)  # future-row authorization
        with self.assertRaises(ValueError):
            w.authorize_visual(True, True)
        ev = w.authorize_current_visual(0)
        self.assertEqual(ev["count_after"], 1)
        with self.assertRaises(ValueError):
            w.authorize_current_visual(0)  # duplicate
        with self.assertRaises(ValueError):
            w.authorize_visual(1, 0)  # non-chronological event / wrong row too
        ev2 = w.authorize_current_visual(2)
        self.assertEqual(w.visual_count, 2)
        self.assertEqual(w.total_visual_cost, 4.0)
        with self.assertRaises(ValueError):
            w.authorize_current_visual(1)  # decreasing event tick
        # current visual not visible at same tick; prior visual visible next tick
        with self.assertRaises(ValueError):
            w.build_policy_view(2, {(2, 1): sv.features[2]})
        v = w.build_policy_view(3, w.collect_authorized_payloads(3))
        self.assertEqual(int(v["mask"]["visual"][0]), 1)
        self.assertEqual(int(v["mask"]["visual"][1]), 0)
        self.assertEqual(int(v["mask"]["visual"][2]), 1)
        with self.assertRaises(ValueError):
            validate_current_row_schedule(np.array([0, 2, 0]), 3)
        with self.assertRaises(ValueError):
            validate_current_row_schedule(np.array([0, 1]), 3)
        self.assertEqual(validate_current_row_schedule(np.array([1, 0, 1]), 3).tolist(), [1, 0, 1])

    def test_temporal_support_grid(self):
        st, en, av, mid = temporal_support(5)
        np.testing.assert_allclose(st, [0, 0.5, 1.0, 1.5, 2.0], atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(en, [1.0, 1.5, 2.0, 2.5, 3.0], atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(av, en, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(mid, [0.5, 1.0, 1.5, 2.0, 2.5], atol=1e-10, rtol=1e-10)


class _Recorder(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.passed_names = []
    def addSuccess(self, test):
        super().addSuccess(test)
        self.passed_names.append(test._testMethodName)


def main():
    c0 = time.process_time(); w0 = time.time()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestPBN3B)
    res = unittest.TextTestRunner(verbosity=2, resultclass=_Recorder).run(suite)
    cpu = time.process_time() - c0
    receipt = {
        "schema": "cmj-pbn3b-unit-tests-receipt-v1",
        "stage": "PB-N3B — Development cohort",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "PASSED" if res.wasSuccessful() else "FAILED",
        "tests_run": res.testsRun, "tests_passed": len(res.passed_names),
        "tests_failed": len(res.failures) + len(res.errors),
        "passed_test_names": sorted(res.passed_names),
        "failed_test_names": sorted([t._testMethodName for t, _ in res.failures + res.errors]),
        "wall_seconds": time.time() - w0, "process_cpu_seconds": cpu,
        "tolerance": {"atol": 1e-10, "rtol": 1e-10, "equal_nan": False},
    }
    with open(os.path.join(HERE, "CMJ_PBN3B_UNIT_TESTS_RECEIPT.json"), "w") as f:
        json.dump(receipt, f, indent=2); f.write("\n")
    print("receipt", receipt["status"], receipt["tests_passed"], "/", receipt["tests_run"])
    if not res.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
