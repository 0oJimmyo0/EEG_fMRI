"""P5-B0-Q synthetic/adversarial verification of superseding evaluation config,
historical CUDA-autocast contract, preserved legacy CPU path, frozen
budget-local reference archive verification and training-only isolation.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import copy
import hashlib
import inspect
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
import unittest

import numpy as np

P5_DIR = Path(__file__).resolve().parent
if str(P5_DIR) not in sys.path:
    sys.path.insert(0, str(P5_DIR))

ROOT = P5_DIR.parents[4]
PROD_CONFIG_PATH = P5_DIR / "P5B0Q_EVALUATION_CONFIG.json"
P5B0Q_CONFIG_PATH = P5_DIR / "P5B0Q_CONFIG.json"
P5B0R_CONFIG_PATH = P5_DIR / "P5B0R_EVALUATION_CONFIG.json"
OFFICIAL_SOURCE = ROOT / ".work/working/CBraMod"
OFFICIAL_CKPT = ROOT / ".work/weights/cbramod/pretrained_weights.pth"

import p5b0_guard as guard
import p5b0r_provenance as prov
import p5b1_production_loader as loader


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _write_json(path: Path, payload, mode: int = 0o600) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(path, mode)


class P5B0QTests(unittest.TestCase):
    def test_01_production_historical_config_bindings_and_fail_closed_tampering(self):
        cfg = json.loads(PROD_CONFIG_PATH.read_text(encoding="utf-8"))
        guard._validate_config_envelope(cfg, is_synthetic=False)
        # Preserved original P5-B0/P5-B0-R configs unchanged.
        self.assertEqual(_sha(P5B0R_CONFIG_PATH), "055adc75dabf7f5ece58106a8c030530feaaaaa46f217e12b65c9985fa4c7698")
        self.assertEqual(_sha(P5_DIR / "P5B0_EVALUATION_CONFIG.json"), "400edf6f6e5d9775a34bebf787560433b1837a35ddd241ed533ee45539d08ee3")
        # Frozen audit config/evidence and code hashes bound in superseding config.
        self.assertEqual(cfg["verified_historical_extraction"]["audit_config_sha256"], _sha(P5B0Q_CONFIG_PATH))
        self.assertEqual(
            cfg["evaluation_code_contract"]["code_sha256"],
            {name: _sha(P5_DIR / name) for name in guard.FUTURE_STAGE_CODE_FILES},
        )
        self.assertEqual(cfg["source_contract"]["cbramod"]["inference_device"], "cuda")
        self.assertEqual(cfg["source_contract"]["cbramod"]["autocast"]["dtype"], "float16")
        self.assertEqual(cfg["source_contract"]["cbramod"]["batch_size"], 16)
        self.assertEqual(cfg["verified_historical_extraction"]["fresh_features_sha256"], "43d6bc9a49dd173a4f4f6344109a03313e979f5b65d38ec953fa41f74e946140")
        self.assertEqual(cfg["budget_local_reference"]["mode"], "frozen_archive")
        # Public P5-B0-Q files contain no real scan/participant identifiers.
        for name in ("P5B0Q_CONFIG.json", "P5B0Q_HISTORICAL_FEATURE_AUDIT.md", "P5B0Q_HISTORICAL_FEATURE_AUDIT.json", "P5B0Q_PRE_EXECUTION_FREEZE.md", "P5B0Q_EVALUATION_CONFIG.json"):
            text = (P5_DIR / name).read_text(encoding="utf-8")
            self.assertIsNone(re.search(r"sub\d+-scan\d+", text), f"private identifier-like token in public file {name}")
        # Adversarial production config mutations fail closed.
        mutations = []
        m = copy.deepcopy(cfg); m["source_contract"]["cbramod"]["inference_device"] = "cpu"; mutations.append(m)
        m = copy.deepcopy(cfg); m["source_contract"]["cbramod"]["autocast"]["dtype"] = "bfloat16"; mutations.append(m)
        m = copy.deepcopy(cfg); m["source_contract"]["cbramod"]["batch_size"] = 8; mutations.append(m)
        m = copy.deepcopy(cfg); m["source_contract"]["cbramod"]["expected_loaded_state_sha256"] = "0" * 64; mutations.append(m)
        m = copy.deepcopy(cfg); m["budget_local_reference"]["mode"] = "verified_training_role_from_allocations"; mutations.append(m)
        m = copy.deepcopy(cfg); m["budget_local_reference"]["sha256"] = "0" * 64; mutations.append(m)
        m = copy.deepcopy(cfg); m["budget_local_reference"]["metadata_sha256"] = "0" * 64; mutations.append(m)
        m = copy.deepcopy(cfg); m["budget_local_reference"]["allocations_sha256"] = "0" * 64; mutations.append(m)
        m = copy.deepcopy(cfg); m["evaluation_code_contract"]["code_sha256"]["p5b1_production_loader.py"] = "0" * 64; mutations.append(m)
        m = copy.deepcopy(cfg); m["evaluation_isolation_contract"]["target_source_checksum_verified_before_decode"] = False; mutations.append(m)
        m = copy.deepcopy(cfg); m["verified_historical_extraction"]["audit_config_sha256"] = "0" * 64; mutations.append(m)
        m = copy.deepcopy(cfg); m["verified_historical_extraction"]["fresh_features_sha256"] = "0" * 64; mutations.append(m)
        m = copy.deepcopy(cfg); m["verified_historical_extraction"]["feature_parity_all_pass"] = False; mutations.append(m)
        for mutated in mutations:
            with self.assertRaises(PermissionError):
                guard._validate_config_envelope(mutated, is_synthetic=False)

    def test_02_legacy_cpu_implementation_preserved_and_cuda_path_refuses_cpu_fallback(self):
        cfg = json.loads(PROD_CONFIG_PATH.read_text(encoding="utf-8"))
        self.assertEqual(loader._cbramod_inference_mode(cfg), "historical_cuda")
        sig = inspect.signature(loader.encode_cbramod_features)
        self.assertEqual(sig.parameters["batch_size"].default, 16)
        self.assertTrue(callable(loader.encode_cbramod_features_historical_cuda))
        # Synthetic-only explicit legacy CPU path remains functional.
        cpu_cfg = copy.deepcopy(cfg)
        cpu_cfg["status"] = guard.SYNTHETIC_FIXTURE_STATUS
        cpu_cfg["source_contract"]["cbramod"].update({
            "inference_device": "cpu",
            "inference_backend": "torch.cpu",
            "inference_device_count_required": 0,
            "inference_device_name_contains": "cpu",
            "autocast": {"call": None, "device_type": None, "dtype": "none", "default_dtype": False, "enabled": False},
        })
        model, prov_cpu = loader.load_official_cbramod(OFFICIAL_SOURCE, OFFICIAL_CKPT, cpu_cfg)
        self.assertEqual(prov_cpu["inference_mode"], "legacy_cpu")
        self.assertEqual(prov_cpu["inference_device"], "cpu")
        self.assertFalse(prov_cpu["autocast"]["enabled"])
        rng = np.random.default_rng(7)
        waves = rng.normal(size=(2, 26, 3200)).astype(np.float32)
        features = loader.encode_cbramod_features(waves, model, batch_size=16)
        self.assertEqual(features.shape, (2, 800))
        self.assertEqual(features.dtype, np.float32)
        self.assertTrue(np.isfinite(features).all())
        # Production CUDA historical path refuses CPU model/unavailable CUDA.
        self.assertFalse(hasattr(loader, "_ALLOW_SILENT_CPU_FALLBACK"))
        if not __import__("torch").cuda.is_available():
            with self.assertRaises(loader.ProductionLoaderError):
                loader.encode_cbramod_features_historical_cuda(waves, model, batch_size=16)
            with self.assertRaises(loader.ProductionLoaderError):
                loader._verify_historical_cuda_runtime(cfg["source_contract"]["cbramod"])
        # Non-synthetic CPU config fails closed; wrong batch size fails closed.
        bad = copy.deepcopy(cpu_cfg)
        bad["status"] = "PROPOSED_NOT_AUTHORIZED_LOCKED_TEST_ACCESS_PROHIBITED"
        with self.assertRaises(loader.ProductionLoaderError):
            loader._cbramod_inference_mode(bad)
        bad_batch = copy.deepcopy(cfg)
        bad_batch["source_contract"]["cbramod"]["batch_size"] = 8
        with self.assertRaises(loader.ProductionLoaderError):
            loader._cbramod_inference_mode(bad_batch)

    def test_03_frozen_budget_local_reference_archive_verification_and_tampering(self):
        td = Path(tempfile.mkdtemp(prefix="p5b0q-ref-archive-"))
        try:
            ids = ["p5b0-u0-d00-b1440-n3", "p5b0-u0-d00-b1440-n9", "p5b0-u0-d00-b720-n3", "p5b0-u0-d00-b720-n9"]
            alloc_doc = {"allocations": {ds: {"dataset_id": ds, "budget": 1440 if "1440" in ds else 720} for ds in ids}}
            alloc_path = td / "alloc.json"
            _write_json(alloc_path, alloc_doc)
            alloc_sha = _sha(alloc_path)
            rng = np.random.default_rng(101)
            means = rng.normal(size=(4, 64)).astype(np.float64)
            variances = (np.abs(rng.normal(size=(4, 64))) + 0.5).astype(np.float64)
            archive = td / "archive.npz"
            with archive.open("wb") as stream:
                np.savez(stream, dataset_ids=np.asarray(ids), mean=means, variance=variances)
            archive_sha = _sha(archive)
            archive_bytes = archive.stat().st_size
            meta = {
                "schema": "p5b0q-budget-local-reference-archive-v1",
                "archive_sha256": archive_sha,
                "archive_bytes": archive_bytes,
                "source_allocations_sha256": alloc_sha,
                "support_frames_inclusive": [33, 533],
                "allocation_count": 4,
                "roi_count": 64,
                "dataset_ids_sha256": hashlib.sha256(json.dumps(ids, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest(),
                "uses": ["secondary_budget_local_nmse_only"],
                "forbidden_uses": ["fitting", "model_selection", "primary_common_reference_endpoint"],
                "training_role_only": True,
                "locked_test_access": False,
                "development_access": False,
            }
            meta_path = td / "archive.json"
            _write_json(meta_path, meta)
            meta_sha = _sha(meta_path)
            result = loader.verify_budget_local_reference_archive(
                archive, expected_archive_sha256=archive_sha, expected_archive_bytes=archive_bytes,
                metadata_path=meta_path, expected_metadata_sha256=meta_sha,
                allocations_document=alloc_doc, expected_allocations_sha256=alloc_sha,
                support_frames_inclusive=[33, 533], expected_allocation_count=4,
            )
            self.assertEqual(sorted(result), sorted(ids))
            self.assertLess(float(np.max(np.abs(result[ids[0]]["mean"] - means[0]))), 1e-15)
            # Tamper helper checks.
            def expect_fail(**overrides):
                kwargs = dict(
                    archive_path=archive, expected_archive_sha256=archive_sha, expected_archive_bytes=archive_bytes,
                    metadata_path=meta_path, expected_metadata_sha256=meta_sha,
                    allocations_document=alloc_doc, expected_allocations_sha256=alloc_sha,
                    support_frames_inclusive=[33, 533], expected_allocation_count=4,
                )
                kwargs.update(overrides)
                with self.assertRaises(loader.ProductionLoaderError):
                    loader.verify_budget_local_reference_archive(kwargs.pop("archive_path"), **kwargs)
            expect_fail(expected_archive_sha256="0" * 64)
            expect_fail(expected_archive_bytes=archive_bytes + 1)
            expect_fail(expected_metadata_sha256="0" * 64)
            expect_fail(metadata_path=None, expected_metadata_sha256=None)
            expect_fail(expected_allocations_sha256="0" * 64)
            expect_fail(support_frames_inclusive=[33, 532])
            expect_fail(expected_allocation_count=3)
            expect_fail(allocations_document={"allocations": {k: v for k, v in alloc_doc["allocations"].items() if k != ids[0]}})
            # Metadata mutation cases.
            for key, value in {
                "schema": "wrong", "source_allocations_sha256": "0" * 64,
                "archive_sha256": "0" * 64, "archive_bytes": archive_bytes + 1,
                "support_frames_inclusive": [0, 1], "allocation_count": 3, "roi_count": 63,
                "training_role_only": False, "locked_test_access": True, "development_access": True,
                "dataset_ids_sha256": "0" * 64, "uses": ["other"], "forbidden_uses": ["other"],
            }.items():
                bad_meta = copy.deepcopy(meta); bad_meta[key] = value
                bad_path = td / f"bad_meta_{key}.json"
                _write_json(bad_path, bad_meta)
                with self.assertRaises(loader.ProductionLoaderError, msg=key):
                    loader.verify_budget_local_reference_archive(
                        archive, expected_archive_sha256=archive_sha, expected_archive_bytes=archive_bytes,
                        metadata_path=bad_path, expected_metadata_sha256=_sha(bad_path),
                        allocations_document=alloc_doc, expected_allocations_sha256=alloc_sha,
                        support_frames_inclusive=[33, 533], expected_allocation_count=4,
                    )
            # Archive array tampering: wrong order, bad shape, nonfinite, zero variance.
            for tag, arrays in {
                "order": {"dataset_ids": np.asarray(list(reversed(ids))), "mean": means, "variance": variances},
                "shape": {"dataset_ids": np.asarray(ids), "mean": means[:3], "variance": variances},
                "nonfinite": {"dataset_ids": np.asarray(ids), "mean": np.where(np.arange(means.size).reshape(means.shape) == 0, np.nan, means), "variance": variances},
                "zero_var": {"dataset_ids": np.asarray(ids), "mean": means, "variance": np.where(np.arange(variances.size).reshape(variances.shape) == 0, 0.0, variances)},
            }.items():
                bad_archive = td / f"bad_archive_{tag}.npz"
                with bad_archive.open("wb") as stream:
                    np.savez(stream, **arrays)
                # Metadata still points to old archive hash; supply matching new metadata to reach array checks.
                bad_meta = copy.deepcopy(meta)
                bad_meta["archive_sha256"] = _sha(bad_archive)
                bad_meta["archive_bytes"] = bad_archive.stat().st_size
                bad_meta_path = td / f"bad_archive_meta_{tag}.json"
                _write_json(bad_meta_path, bad_meta)
                with self.assertRaises(loader.ProductionLoaderError, msg=tag):
                    loader.verify_budget_local_reference_archive(
                        bad_archive, expected_archive_sha256=_sha(bad_archive), expected_archive_bytes=bad_archive.stat().st_size,
                        metadata_path=bad_meta_path, expected_metadata_sha256=_sha(bad_meta_path),
                        allocations_document=alloc_doc, expected_allocations_sha256=alloc_sha,
                        support_frames_inclusive=[33, 533], expected_allocation_count=4,
                    )
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_04_existing_run04_artifacts_and_frozen_budget_local_archive_read_only(self):
        cfg = json.loads(PROD_CONFIG_PATH.read_text(encoding="utf-8"))
        provenance = prov.verify_training_provenance(guard.PRIVATE_ROOT, cfg)
        self.assertEqual(len(provenance["fit_entries"]), 768)
        self.assertEqual(provenance["fit_manifest_sha256"], "ec83c7dca039f23ce0a3fae14d330f1a45274574b013e347d1016809ec667e6d")
        # Frozen archive metadata binding verified read-only against real accepted allocations.
        alloc_path = Path(provenance["allocations_path"])
        alloc_doc = json.loads(alloc_path.read_text(encoding="utf-8"))
        budget = cfg["budget_local_reference"]
        archive_path = guard.PRIVATE_ROOT / budget["relative_path"]
        metadata_path = guard.PRIVATE_ROOT / budget["metadata_relative_path"]
        verified = loader.verify_budget_local_reference_archive(
            archive_path,
            expected_archive_sha256=budget["sha256"],
            expected_archive_bytes=budget["bytes"],
            metadata_path=metadata_path,
            expected_metadata_sha256=budget["metadata_sha256"],
            allocations_document=alloc_doc,
            expected_allocations_sha256=budget["allocations_sha256"],
            support_frames_inclusive=budget["support_frames_inclusive"],
            expected_allocation_count=budget["allocation_count"],
        )
        self.assertEqual(len(verified), 192)
        # Training-only qualification artifacts did not create production P5-B1 files/tokens.
        self.assertFalse((guard.PRIVATE_ROOT / "p5b1_authorization_private.json").exists())
        self.assertFalse((guard.PRIVATE_ROOT / "p5b1_readiness_receipt_private.json").exists())
        self.assertFalse((guard.PRIVATE_ROOT / "p5b1_locked_test_allowlist_private.json").exists())
        src = (P5_DIR / "p5b0q_qualification.py").read_text(encoding="utf-8")
        self.assertNotIn("issue_prediction_freeze_token(", src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
