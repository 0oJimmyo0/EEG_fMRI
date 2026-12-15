"""Regression tests for MM-4A evaluation, nuisance residualization, and synthetic controls."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from acmmm.qa.mm3a_alignment import reduced_rank_ridge_scores
from acmmm.qa.mm4a_diagnostics import (
    _safe_rrr4_scores,
    extract_ecg_40s_features,
    extract_feeltrace_40s_features,
    extract_motion_40s_features,
    loso_bidirectional_retrieval,
    loso_cka_summary,
    residualize_train_fit,
)
from acmmm.qa.run_mm4a_diagnostic_a import run_diagnostic_a


class MM4ADiagnosticsTests(unittest.TestCase):
    def test_planted_correspondence_recovered_by_loso_and_cka(self) -> None:
        rng = np.random.default_rng(42)
        w_x = rng.standard_normal((5, 32))
        w_y = rng.standard_normal((5, 48))
        x_by_role, y_by_role = {}, {}
        for role in ("sub-01", "sub-02", "sub-04"):
            z = rng.standard_normal((30, 5))
            x_by_role[role] = z @ w_x + 0.05 * rng.standard_normal((30, 32))
            y_by_role[role] = z @ w_y + 0.05 * rng.standard_normal((30, 48))

        res = loso_bidirectional_retrieval(x_by_role, y_by_role, method="ridge")
        self.assertGreater(res["macro_mrr"], 0.95)
        self.assertEqual(res["per_role"]["sub-01"]["exceeds_shifts"], 29)
        cka = loso_cka_summary(x_by_role, y_by_role)
        self.assertGreater(cka["macro_cka"], 0.90)

    def test_nuisance_residualization_removes_shared_confound_and_stays_train_only(self) -> None:
        rng = np.random.default_rng(99)
        w_x = rng.standard_normal((2, 16))
        w_y = rng.standard_normal((2, 24))
        x_by_role, y_by_role, nuis_by_role = {}, {}, {}
        for role in ("sub-01", "sub-02", "sub-04"):
            z = rng.standard_normal((25, 2))
            nuis_by_role[role] = z
            x_by_role[role] = z @ w_x + 0.1 * rng.standard_normal((25, 16))
            y_by_role[role] = z @ w_y + 0.1 * rng.standard_normal((25, 24))

        uncorrected = loso_bidirectional_retrieval(x_by_role, y_by_role, method="ridge")
        corrected = loso_bidirectional_retrieval(
            x_by_role, y_by_role, method="ridge", nuisance_y_by_role=nuis_by_role
        )
        self.assertGreater(uncorrected["macro_mrr"], 0.7)
        self.assertLess(corrected["macro_mrr"], 0.3)

        # Eval nuisance permutation must not change training residualization fit
        tr_y, ev_y1 = residualize_train_fit(y_by_role["sub-01"], nuis_by_role["sub-01"], y_by_role["sub-02"], nuis_by_role["sub-02"])
        tr_y2, _ = residualize_train_fit(y_by_role["sub-01"], nuis_by_role["sub-01"], y_by_role["sub-02"], nuis_by_role["sub-02"][::-1])
        self.assertTrue(np.allclose(tr_y, tr_y2))

    def test_nuisance_extractors_shapes(self) -> None:
        rng = np.random.default_rng(3)
        self.assertEqual(extract_ecg_40s_features(rng.standard_normal(8000)).shape, (7,))
        self.assertEqual(extract_motion_40s_features(rng.standard_normal((20, 6))).shape, (18,))
        self.assertEqual(extract_feeltrace_40s_features(rng.standard_normal((4, 8000))).shape, (12,))

    def test_safe_rrr4_scores_matches_gesvd_fallback(self) -> None:
        rng = np.random.default_rng(7)
        x_tr = rng.standard_normal((24, 16))
        y_tr = rng.standard_normal((24, 20))
        x_ev = rng.standard_normal((10, 16))
        y_ev = rng.standard_normal((10, 20))
        ref_xy, ref_yx = reduced_rank_ridge_scores(x_tr, y_tr, x_ev, y_ev)
        norm_xy, norm_yx = _safe_rrr4_scores(x_tr, y_tr, x_ev, y_ev)
        with patch("acmmm.qa.mm4a_diagnostics.reduced_rank_ridge_scores", side_effect=np.linalg.LinAlgError("svd")):
            fb_xy, fb_yx = _safe_rrr4_scores(x_tr, y_tr, x_ev, y_ev)
        self.assertTrue(np.allclose(ref_xy, norm_xy, atol=1e-12, rtol=1e-12))
        self.assertTrue(np.allclose(ref_yx, norm_yx, atol=1e-12, rtol=1e-12))
        self.assertTrue(np.allclose(ref_xy, fb_xy, atol=1e-12, rtol=1e-12))
        self.assertTrue(np.allclose(ref_yx, fb_yx, atol=1e-12, rtol=1e-12))

    def test_run_diagnostic_a_synthetic_end_to_end(self) -> None:
        rng = np.random.default_rng(11)
        starts = np.array([20, 40, 60, 80, 100, 120], dtype=np.int64)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            derived = root / "derived"
            work = root / "work"
            arrays: dict[str, np.ndarray] = {"candidate_starts": starts}
            for role in ("sub-01", "sub-02", "sub-04"):
                prefix = role.replace("-", "_")
                n = len(starts)
                arrays[f"{prefix}_log_band_power"] = rng.standard_normal((n, 95)).astype(np.float32)
                arrays[f"{prefix}_log_covariance"] = rng.standard_normal((n, 190)).astype(np.float32)
                arrays[f"{prefix}_log_band_power_plus_covariance"] = rng.standard_normal((n, 285)).astype(np.float32)
                arrays[f"{prefix}_ecg_nuisance"] = rng.standard_normal((n, 7)).astype(np.float32)
                arrays[f"{prefix}_feeltrace_nuisance"] = rng.standard_normal((n, 12)).astype(np.float32)
                arrays[f"{prefix}_trial_timing"] = rng.standard_normal((n, 3)).astype(np.float32)
                (derived / role).mkdir(parents=True)
                np.savez(derived / role / f"{role}_roi450_private.npz", roi=rng.standard_normal((450, 160)).astype(np.float32))
                (work / role).mkdir(parents=True)
                np.savetxt(work / role / "bold_mc.par", rng.standard_normal((160, 6)))
            eeg_cache = root / "eeg_cache.npz"
            out_json = root / "diag_a.json"
            np.savez(eeg_cache, **arrays)
            res = run_diagnostic_a(eeg_cache_path=eeg_cache, derived_root=derived, work_root=work, output_path=out_json)
            self.assertEqual(res["schema"], "acmmm-mm4a-diagnostic-a-v1")
            self.assertEqual(res["K"], 6)
            self.assertGreater(res["planted_positive_control"]["ridge"], 0.9)
            self.assertEqual(len(res["residualized_retrieval"]), 6)
            self.assertTrue(out_json.exists())


if __name__ == "__main__":
    unittest.main()
