"""TIL-1P P4 fail-closed negative tests for independent HAC factorial assessment replay."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import unittest
from pathlib import Path

import numpy as np

from acmmm.til.verification import til1p_hac_replay as replay
from acmmm.til.verification.til1p_hac_replay import CONFIG_IDS, INTERFACES, MANIFEST_PATH


def _manifest_sha(npz: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(npz):
        a = np.ascontiguousarray(npz[k])
        h.update(k.encode("utf-8")); h.update(str(a.shape).encode("utf-8")); h.update(str(a.dtype).encode("utf-8")); h.update(a.tobytes())
    return h.hexdigest()


class TestTIL1PHACReplayFailClosed(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ctx = replay.load_replay_context(load_feature_arrays=True)
        cls.res = copy.deepcopy(cls.ctx["results"])
        cls.npz = {k: v.copy() for k, v in cls.ctx["npz"].items()}
        cls.cid = CONFIG_IDS[0]
        cls.manifest = json.loads(Path(MANIFEST_PATH).read_text(encoding="utf-8"))

    def _verify(self, res, npz):
        return replay.verify_and_replay(res, npz, self.ctx, verify_provenance=False)

    def _fixed_res(self, res, npz):
        r = copy.deepcopy(res)
        r["npz_manifest_sha256"] = _manifest_sha(npz)
        return r

    def _npz_set(self, npz, key, fn):
        bad = dict(npz)
        arr = bad[key].copy()
        arr = fn(arr)
        bad[key] = arr
        return bad

    def _rec(self, res, cid=None, iface="R00", seed=0):
        cid = cid or self.cid
        ps = res["configs_results"][cid]["interfaces"][iface]["per_seed"]
        return next(r for r in ps if int(r["seed"]) == seed)

    def test_clean_replay_passes(self) -> None:
        out = self._verify(self.res, self.npz)
        self.assertEqual(out["status"], "VERIFIED")
        self.assertIn(out["decision"], {
            "REPRESENTATION-DEPENDENT INTERACTION LOSS SUPPORTED",
            "READOUT-LIMITED INTERACTION ACCESSIBILITY SUPPORTED",
            "MIXED OR INCONCLUSIVE EVIDENCE",
            "INTERACTION PRESERVATION HYPOTHESIS NOT SUPPORTED ON HAC",
        })
        self.assertLessEqual(out["max_abs_diff"], out["tolerance"])
        self.assertGreater(out["n_value_checks"], 0)

    def test_1_metadata_identity_mismatch_fails_closed(self) -> None:
        key = f"{self.cid}__meta__source_assess__sample_id"
        bad_npz = self._npz_set(self.npz, key, lambda a: _mut_string(a, 0, "WRONG_SAMPLE"))
        bad_res = self._fixed_res(self.res, bad_npz)
        with self.assertRaisesRegex(ValueError, "Role metadata identity mismatch"):
            self._verify(bad_res, bad_npz)

    def test_2_group_identity_leakage_fails_closed(self) -> None:
        key = f"{self.cid}__meta__source_assess__group_id"
        other = self.npz[f"{self.cid}__meta__target_assess__group_id"][0]
        bad_npz = self._npz_set(self.npz, key, lambda a: _mut_string(a, 0, other))
        bad_res = self._fixed_res(self.res, bad_npz)
        with self.assertRaisesRegex(ValueError, "Role metadata identity mismatch"):
            self._verify(bad_res, bad_npz)

    def test_3_invalid_timing_protocol_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        bad["protocol"]["interface_manifest"]["timing_semantics"]["interpolation_or_time_warp"] = True
        with self.assertRaisesRegex(ValueError, "Timing/protocol contract mismatch"):
            self._verify(bad, self.npz)

    def test_4_donor_role_leakage_fails_closed(self) -> None:
        cid = self.cid
        recs = self.manifest["configs"][cid]["records"]
        role_idx = [i for i, r in enumerate(recs) if r["split_role"] == "source_assess"]
        outside = [i for i, r in enumerate(recs) if r["split_role"] != "source_assess"]
        key = f"{cid}__R00__s0__donor__source_assess"
        def swap(arr):
            arr = arr.copy()
            a, b = role_idx[0], outside[0]
            arr[a], arr[b] = arr[b], arr[a]
            return arr
        bad_npz = self._npz_set(self.npz, key, swap)
        bad_res = self._fixed_res(self.res, bad_npz)
        with self.assertRaisesRegex(ValueError, "Donor role leakage not role-closed"):
            self._verify(bad_res, bad_npz)

    def test_5_wrong_comparator_selection_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        rec = self._rec(bad)
        rec["selected_uni"] = "unimodal_b" if rec["selected_uni"] != "unimodal_b" else "unimodal_a"
        with self.assertRaisesRegex(ValueError, "Comparator selection mismatch"):
            self._verify(bad, self.npz)

    def test_6_missing_configuration_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        del bad["configs_results"][self.cid]
        with self.assertRaisesRegex(ValueError, "Unexpected or missing configurations"):
            self._verify(bad, self.npz)

    def test_7_missing_interface_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        del bad["configs_results"][self.cid]["interfaces"]["R10"]
        with self.assertRaisesRegex(ValueError, "Unexpected or missing interfaces"):
            self._verify(bad, self.npz)

    def test_8_nonfinite_logits_fails_closed(self) -> None:
        key = f"{self.cid}__R00__s0__pred__source_assess__int_erm"
        bad_npz = self._npz_set(self.npz, key, lambda a: _set_element(a, (0, 0), np.nan))
        bad_res = self._fixed_res(self.res, bad_npz)
        with self.assertRaisesRegex(ValueError, "Non-finite learned logits"):
            self._verify(bad_res, bad_npz)

    def test_9_nonfinite_stored_metric_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        rec = self._rec(bad)
        rec["metrics_raw"]["source_assess"]["int_erm"]["nll_unclipped_group_macro"] = float("nan")
        with self.assertRaisesRegex(ValueError, "Non-finite stored value"):
            self._verify(bad, self.npz)

    def test_10_invalid_temperature_bounds_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        rec = self._rec(bad)
        rec["temperatures"]["int_erm"]["temperature"] = float(np.exp(3.1))
        with self.assertRaisesRegex(ValueError, "Temperature outside frozen bounds"):
            self._verify(bad, self.npz)

    def test_11_emap_corruption_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        rec = self._rec(bad)
        rec["emap"]["source_assess"]["emap_gap_unclipped_group_macro"] += 0.1
        with self.assertRaisesRegex(ValueError, "Value mismatch .*emap.*gap"):
            self._verify(bad, self.npz)

    def test_12_cc_shift_corruption_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        rec = self._rec(bad)
        rec["cc"]["source_assess"]["shifts_unclipped_group_macro"]["int_erm"] += 0.1
        with self.assertRaisesRegex(ValueError, "Value mismatch .*cc.*shift"):
            self._verify(bad, self.npz)

    def test_13_group_paired_vector_corruption_fails_closed(self) -> None:
        key = f"{self.cid}__R00__s0__group_paired__source_assess__add_selected_vs_int_erm"
        bad_npz = self._npz_set(self.npz, key, lambda a: _set_element(a, (0,), float(a[0]) + 0.1))
        bad_res = self._fixed_res(self.res, bad_npz)
        with self.assertRaisesRegex(ValueError, "Group paired vector mismatch"):
            self._verify(bad_res, bad_npz)

    def test_14_group_aggregate_corruption_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        blk = bad["configs_results"][self.cid]["interfaces"]["R00"]["group_level_paired_diffs"]["add_selected_vs_int_erm"]["source_assess"]["group_level_descriptive"]
        blk["mean"] += 0.1
        with self.assertRaisesRegex(ValueError, "Value mismatch .*group_desc.mean"):
            self._verify(bad, self.npz)

    def test_15_aggregate_corruption_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        bad["configs_results"][self.cid]["interfaces"]["R00"]["aggregate"]["source_assess"]["I"]["mean"] += 0.1
        with self.assertRaisesRegex(ValueError, "Value mismatch .*agg.source_assess.I.mean"):
            self._verify(bad, self.npz)

    def test_16_factorial_contrast_corruption_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        bad["factorial_contrasts"][self.cid]["int_erm_primary"]["I"]["pooling_official"]["source_assess"]["mean"] += 0.1
        with self.assertRaisesRegex(ValueError, "Value mismatch .*contrast.*pooling_official.*mean"):
            self._verify(bad, self.npz)

    def test_17_screening_gate_alteration_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        c = bad["screening"]["representation"]["configs"][self.cid]["pooling_official"]["criteria"]
        k0 = next(iter(c.keys()))
        c[k0] = not bool(c[k0])
        with self.assertRaisesRegex(ValueError, "Representation screen criterion mismatch"):
            self._verify(bad, self.npz)

    def test_18_final_decision_alteration_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        bad["decision"] = "MIXED OR INCONCLUSIVE EVIDENCE" if bad["decision"] != "MIXED OR INCONCLUSIVE EVIDENCE" else "IMPLEMENTATION OR BENCHMARK BLOCKED"
        with self.assertRaisesRegex(ValueError, "Final decision mismatch"):
            self._verify(bad, self.npz)

    def test_19_corrupted_artifact_manifest_hash_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        bad["npz_manifest_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "NPZ artifact manifest checksum mismatch"):
            self._verify(bad, self.npz)

    def test_20_corrupted_model_state_hash_fails_closed(self) -> None:
        bad = copy.deepcopy(self.res)
        self._rec(bad)["model_states_file_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Model state file hash mismatch"):
            self._verify(bad, self.npz)

    def test_21_missing_prediction_key_fails_closed(self) -> None:
        bad_npz = dict(self.npz)
        del bad_npz[f"{self.cid}__R00__s0__pred__source_assess__int_erm"]
        bad_res = self._fixed_res(self.res, bad_npz)
        with self.assertRaisesRegex(ValueError, "Missing required NPZ keys"):
            self._verify(bad_res, bad_npz)

    def test_22_no_production_imports_in_replay(self) -> None:
        src = (Path(__file__).resolve().parents[1] / "verification/til1p_hac_replay.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden = ("acmmm", "models_v3p", "til1p_hac_assessment", "til1h_hac_runner", "metrics")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        self.assertNotIn(bad, alias.name)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for bad in forbidden:
                    self.assertNotIn(bad, mod)


def _mut_string(arr: np.ndarray, index: int, value: str) -> np.ndarray:
    out = arr.astype("<U64").copy()
    out[index] = value
    return out


def _set_element(arr: np.ndarray, index: tuple, value) -> np.ndarray:
    out = arr.copy()
    out[index] = value
    return out


if __name__ == "__main__":
    unittest.main()
