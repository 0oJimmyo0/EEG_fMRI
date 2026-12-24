"""Regression tests for A2-S7C matched nonlinear fusion and teacher-quality validation."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "acmmm/paper_a"
RECEIPTS = PAPER / "receipts"


def _read(name: str) -> dict:
    return json.loads((RECEIPTS / name).read_text(encoding="utf-8"))


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class TestA2S7C(unittest.TestCase):
    def test_preflight_math_controls_pilot_and_freeze(self) -> None:
        cfg = json.loads((PAPER / "A2S7C_FROZEN_EXPERIMENT_CONFIG.json").read_text())
        pre = _read("A2S7C_PREFLIGHT_RECEIPT.json")
        mathr = _read("A2S7C_MATH_VERIFICATION_RECEIPT.json")
        ctrl = _read("A2S7C_ARCHITECTURE_CONTROLS_RECEIPT.json")
        pilot = _read("A2S7C_BLIND_PILOT_RECEIPT.json")
        freeze = _read("A2S7C_PROTOCOL_FREEZE_RECEIPT.json")
        self.assertEqual(cfg["schema_version"], "paper_a_a2s7c_frozen_experiment_config_v1")
        self.assertEqual(pre["status"], "A2S7C_PREFLIGHT_VERIFIED")
        self.assertTrue(pre["all_checks_passed"])
        self.assertEqual(mathr["status"], "A2S7C_MATH_VERIFIED")
        self.assertTrue(all(mathr["checks"].values()))
        self.assertEqual(ctrl["status"], "A2S7C_ARCHITECTURE_CONTROLS_PASSED")
        self.assertTrue(all(ctrl["checks"].values()))
        self.assertEqual(pilot["status"], "A2S7C_BLIND_PILOT_COMPLETED")
        self.assertLessEqual(pilot["projected_worst_case_gpu_hours"], 12.0)
        self.assertLessEqual(pilot["projected_cpu_core_hours"], 24.0)
        self.assertLessEqual(pilot["projected_storage_bytes"], 4 * (1024 ** 3))
        self.assertEqual(freeze["status"], "A2S7C_PROTOCOL_FROZEN_BEFORE_TRAINING_OR_PROJECTION_OUTCOMES")
        self.assertEqual(freeze["frozen_config_sha256"], _sha(PAPER / "A2S7C_FROZEN_EXPERIMENT_CONFIG.json"))
        self.assertFalse(freeze["new_training_or_projection_outcomes_computed_before_freeze"])

    def test_mathematical_verification_content(self) -> None:
        m = _read("A2S7C_MATH_VERIFICATION_RECEIPT.json")
        d = m["details"]
        self.assertTrue(d["oracle"]["oracle_inequality_holds"])
        self.assertTrue(d["oracle"]["finite_sample_L_below_Uhat_detected"])
        self.assertGreaterEqual(d["oracle"]["fitted_add_reversal_draws_L_below_Uhat"], 1)
        self.assertTrue(d["oracle"]["sample_oracle_bound_holds"])
        self.assertLessEqual(d["kl"]["max_per_observation_identity_residual"], 1e-10)
        self.assertGreaterEqual(d["kl"]["min_kl_value"], -1e-12)
        self.assertTrue(d["kl"]["onehot_estimator_unbiased"])
        self.assertTrue(d["emap"]["emap_is_additive"])
        self.assertTrue(d["emap"]["official_emap_sha_matches_pin"])
        self.assertTrue(d["emap"]["official_emap_parity_ok"])

    def test_architecture_controls_and_capacity(self) -> None:
        cfg = json.loads((PAPER / "A2S7C_FROZEN_EXPERIMENT_CONFIG.json").read_text())
        ctrl = _read("A2S7C_ARCHITECTURE_CONTROLS_RECEIPT.json")
        specs = cfg["architectures"]["architecture_specs"]
        for K in (2, 6, 10, 20):
            s = specs[f"d32_K{K}"]
            self.assertEqual(s["encoder_width"], 11)
            self.assertEqual(len({s["encoder_params"] for _ in range(7)}), 1)
            self.assertEqual(s["params"]["ADD"], s["target_params_ADD"])
            for a in ("CONCAT", "RES", "LRTF", "MIF"):
                self.assertLessEqual(abs(s["relative_param_deviation"][a]), 0.10 + 1e-12)
        for v in ctrl["details"]["forward_gradient_parity"].values():
            self.assertLess(v["manual_forward_max_abs_err"], 1e-10)
            self.assertLess(v["max_grad_rel_error"], 1e-6)
        for f in ctrl["details"]["residual_fallback"].values():
            self.assertTrue(f["exact_zero_residual_fallback"])
            self.assertTrue(f["residual_branch_active_when_nonzero"])

    def test_training_and_projection_receipts(self) -> None:
        cfg_sha = _sha(PAPER / "A2S7C_FROZEN_EXPERIMENT_CONFIG.json")
        tr = _read("A2S7C_ARCHITECTURE_TRAINING_RECEIPT.json")
        pj = _read("A2S7C_PROJECTION_COMPUTATION_RECEIPT.json")
        self.assertEqual(tr["status"], "A2S7C_ARCHITECTURES_TRAINED")
        self.assertTrue(tr["all_checks_passed"])
        self.assertEqual(tr["n_outer_models"], (4 * 5 + 2 * 10) * 7 * 3)
        self.assertEqual(tr["n_selection_records"], (4 * 5 + 2 * 10) * 7)
        self.assertEqual(tr["frozen_config_sha256"], cfg_sha)
        self.assertEqual(pj["status"], "A2S7C_PROJECTIONS_COMPUTED")
        self.assertTrue(pj["all_checks_passed"])
        self.assertEqual(pj["cases_completed"], pj["cases_expected"])
        self.assertLessEqual(pj["max_teacher_parity_abs"], 1e-5)

    def test_statistical_results_structure_and_identities(self) -> None:
        st = _read("A2S7C_STATISTICAL_RESULTS_RECEIPT.json")
        self.assertEqual(st["status"], "A2S7C_STATISTICAL_ANALYSIS_COMPLETED")
        self.assertTrue(st["all_checks_passed"])
        primary = [r for r in st["cell_rows"] if r["arch"] in ("CONCAT", "RES", "LRTF", "MIF")]
        self.assertEqual(len(primary), 96)
        self.assertEqual(st["global"]["primary_cells_total"], 96)
        self.assertLessEqual(st["global"]["max_G_identity_error"], 1e-10)
        self.assertLessEqual(st["global"]["max_KL_identity_error"], 1e-9)
        self.assertEqual(len(st["teacher_quality_strata_LG_rows"]), 384)
        d4p = [r for r in st["d4_contrast_rows"] if r["inference_tier"].startswith("primary")]
        self.assertEqual(len(d4p), 72)
        n_strict = sum(r["classification"]["strict_simultaneous_disagreement_supported"] for r in primary)
        self.assertEqual(n_strict, st["global"]["strict_simultaneous_disagreement_cells"])
        for r in st["kl_decomposition_rows"]:
            if r["arch"] in ("CONCAT", "RES", "LRTF", "MIF"):
                self.assertLessEqual(abs(r["sum_minus_L_mean"]), 1e-9)

    def test_independent_verification_and_resources(self) -> None:
        iv = _read("A2S7C_INDEPENDENT_VERIFICATION_RECEIPT.json")
        res = _read("A2S7C_RESOURCE_ACCOUNTING_RECEIPT.json")
        self.assertEqual(iv["status"], "A2S7C_INDEPENDENT_VERIFICATION_VERIFIED")
        self.assertTrue(iv["all_checks_passed"])
        self.assertEqual(iv["checks_passed"], iv["checks_total"])
        self.assertTrue(iv["zero_production_imports"])
        self.assertEqual(res["status"], "A2S7C_ALL_AUTHORIZED_CAPS_WITHIN")
        self.assertTrue(res["all_checks_passed"])
        self.assertLessEqual(res["cpu_core_hours"], 24.0)
        self.assertLessEqual(res["gpu_hours"], 12.0)
        self.assertLessEqual(res["max_gpus_concurrent_or_allocated"], 2)
        self.assertLessEqual(res["new_storage_bytes_accounted"], 4 * (1024 ** 3))
        self.assertEqual(res["package_installs"], 0)
        self.assertTrue(res["failed_attempts_preserved_in_private_logs"])

    def test_public_artifacts_vector_figures_and_public_safety(self) -> None:
        for name in ("A2S7C_FROZEN_EXPERIMENT_CONFIG.json", "A2S7C_SCIENTIFIC_REPORT.md",
                     "A2S7C_MATHEMATICAL_APPENDIX.md", "A2S7C_AGGREGATE_TABLES.md",
                     "A2S7C_OFFICIAL_SOURCE_PROVENANCE.md"):
            self.assertTrue((PAPER / name).is_file())
        rep = _read("A2S7C_REPORT_GENERATION_RECEIPT.json")
        for name, h in rep["artifacts"].items():
            self.assertEqual(_sha(PAPER / name), h)
        viz = _read("A2S7C_VISUALIZATION_RECEIPT.json")
        self.assertEqual(viz["status"], "A2S7C_VECTOR_FIGURES_GENERATED")
        self.assertEqual(len(viz["figures"]), 3)
        for f in viz["figures"]:
            p = PAPER / "figures" / f["file"]
            self.assertEqual(_sha(p), f["sha256"])
            raw = p.read_bytes()
            self.assertEqual(raw[:5], b"%PDF-")
            self.assertNotIn(b"/Subtype /Image", raw)
        forbidden = ("/panfs", "acmmm-data", "home/jiangm5", ".pth", "weights/torch/hub")
        files = [PAPER / "A2S7C_FROZEN_EXPERIMENT_CONFIG.json", PAPER / "A2S7C_SCIENTIFIC_REPORT.md",
                 PAPER / "A2S7C_MATHEMATICAL_APPENDIX.md", PAPER / "A2S7C_AGGREGATE_TABLES.md",
                 PAPER / "A2S7C_OFFICIAL_SOURCE_PROVENANCE.md"] + sorted(RECEIPTS.glob("A2S7C_*.json"))
        for p in files:
            txt = p.read_text(encoding="utf-8")
            for bad in forbidden:
                self.assertNotIn(bad, txt, f"{bad} found in {p.name}")
        for p in PAPER.rglob("*"):
            if p.is_file():
                self.assertNotIn(p.suffix, (".pt", ".pth", ".npz", ".npy", ".pkl"))


if __name__ == "__main__":
    unittest.main()
