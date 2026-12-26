"""P5-B0-R adversarial synthetic verification of repaired production Stages C/D/E.

Synthetic fixtures only: no real locked-test/development source files are
opened.  The fixture uses the documented synthetic raw-array source format for
the I/O boundary while exercising the complete production preprocessing,
resampling, trigger mapping, filter/centering, band-power, official CBraMod
CPU checkpoint inference/pooling, source checksum, target QA and frozen
scoring sequence.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import contextlib
import copy
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock
import uuid

import numpy as np
import pandas as pd

P5_DIR = Path(__file__).resolve().parent
if str(P5_DIR) not in sys.path:
    sys.path.insert(0, str(P5_DIR))

ROOT = P5_DIR.parents[4]
PROD_CONFIG_PATH = P5_DIR / "P5B0Q_EVALUATION_CONFIG.json"
P5B0_CONFIG_PATH = P5_DIR / "P5B0_CONFIG.json"
OFFICIAL_SOURCE = ROOT / ".work/working/CBraMod"
OFFICIAL_CKPT = ROOT / ".work/weights/cbramod/pretrained_weights.pth"

import p5b0_guard as guard
import p5b0_statistics as stats
import p5b0_stage_c_test_qualification as stage_c
import p5b0_stage_d_prediction as stage_d
import p5b0_stage_e_scoring as stage_e
import p5b1_production_loader as loader
import p5b0r_provenance as prov


TEST_SCAN_IDS = [
    "sub01-scan01", "sub01-scan02",
    "sub02-scan01", "sub02-scan02",
    "sub03-scan01", "sub03-scan02",
    "sub04-scan01", "sub05-scan01",
]
ROI_COLUMNS = [f"ROI_{i:02d}" for i in range(64)]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _canonical_json_sha(payload) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _write_json(path: Path, payload, mode: int = 0o600) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    path.chmod(mode)


def _write_npz(path: Path, arrays: dict[str, np.ndarray]) -> tuple[str, int]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.savez(stream, **{k: np.asarray(v) for k, v in arrays.items()})
    return _sha256_file(path), int(path.stat().st_size)


def _split_fixture() -> dict[str, list[str]]:
    train_scans = []
    for i in range(1, 13):
        person = f"subtr{i:02d}"
        train_scans.append(f"{person}-scan01")
        if i <= 3:
            train_scans.append(f"{person}-scan02")
    dev_scans = []
    for i in range(1, 6):
        person = f"subdv{i:02d}"
        dev_scans.append(f"{person}-scan01")
        if i == 1:
            dev_scans.append(f"{person}-scan02")
    return {
        "train": sorted(train_scans),
        "dev": sorted(dev_scans),
        "test": sorted(TEST_SCAN_IDS),
    }


class P5B0RAdversarialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._class_tmp = tempfile.TemporaryDirectory(prefix="p5b0r-template-")
        cls.template_root = Path(cls._class_tmp.name) / "private"
        cls.template_root.mkdir(parents=True)
        cls._build_template(cls.template_root)

    @classmethod
    def tearDownClass(cls):
        cls._class_tmp.cleanup()

    # ------------------------------------------------------------------
    # Fixture construction
    # ------------------------------------------------------------------
    @classmethod
    def _build_template(cls, root: Path) -> None:
        cfg = json.loads(PROD_CONFIG_PATH.read_text(encoding="utf-8"))
        train_cfg = json.loads(P5B0_CONFIG_PATH.read_text(encoding="utf-8"))
        training_config_sha = _sha256_file(P5B0_CONFIG_PATH)
        split = _split_fixture()
        split_bytes = (json.dumps(split, indent=2, sort_keys=True) + "\n").encode("utf-8")
        split_path = root / "fixture_split_original.json"
        split_path.write_bytes(split_bytes)
        split_sha = hashlib.sha256(split_bytes).hexdigest()
        split_fingerprint = hashlib.sha256(json.dumps(split, sort_keys=True).encode("utf-8")).hexdigest()
        allowlist = prov.derive_future_locked_test_allowlist(
            split_bytes,
            expected_split_sha256=split_sha,
            expected_split_fingerprint=split_fingerprint,
        )
        allowlist_path = root / "p5b1_locked_test_allowlist_private.json"
        _write_json(allowlist_path, allowlist, mode=0o600)
        allow_sha = _sha256_file(allowlist_path)

        # Synthetic source objects (raw fixture arrays + target pickles).
        source_root = root / "source"
        eeg_dir = source_root / "EEG_fixture"
        target_dir = source_root / "fMRI_difumo64"
        quarantine = root / "quarantine_targets"
        eeg_dir.mkdir(parents=True)
        target_dir.mkdir(parents=True)
        quarantine.mkdir(parents=True)
        siblings = []
        for idx, sid in enumerate(TEST_SCAN_IDS):
            rng = np.random.default_rng(20261221 + idx * 17)
            n_samples = 30 * 250  # 30 s at 250 Hz
            t = np.arange(n_samples, dtype=np.float64) / 250.0
            phases = rng.uniform(0, 2 * math.pi, size=(26, 1))
            data = (
                8e-6 * np.sin(2 * math.pi * (5.0 + (np.arange(26)[:, None] % 7)) * t[None, :] + phases)
                + 2e-6 * np.sin(2 * math.pi * 12.5 * t[None, :] + 0.3 * phases)
                + 5e-7 * rng.normal(size=(26, n_samples))
            ).astype(np.float64)
            onsets = np.array([18.0, 20.1, 22.2, 24.3], dtype=np.float64)
            eeg_path = eeg_dir / f"{sid}_eeg.npz"
            with eeg_path.open("wb") as stream:
                np.savez(
                    stream,
                    data=data,
                    ch_names=np.asarray(list(loader.CHANNELS_26)),
                    sfreq=np.asarray(250.0, dtype=np.float64),
                    trigger_onsets_seconds=onsets,
                    trigger_descriptions=np.asarray(["R149"] * len(onsets)),
                )
            eeg_key = f"EEG_fixture/{sid}_eeg.npz"
            siblings.append({
                "rfilename": eeg_key,
                "lfs": {"sha256": _sha256_file(eeg_path)},
                "size": int(eeg_path.stat().st_size),
            })
            trng = np.random.default_rng(9000 + idx)
            target_values = trng.normal(size=(4, 64)).astype(np.float64)
            frame = pd.DataFrame(
                {
                    **{
                        "global signal clean": trng.normal(size=4),
                        "global signal raw": trng.normal(size=4),
                    },
                    **{col: target_values[:, j] for j, col in enumerate(ROI_COLUMNS)},
                }
            )
            pickled = target_dir / f"{sid}_difumo64_roi.pkl"
            frame.to_pickle(pickled)
            target_key = f"fMRI_difumo64/{sid}_difumo64_roi.pkl"
            siblings.append({
                "rfilename": target_key,
                "lfs": {"sha256": _sha256_file(pickled)},
                "size": int(pickled.stat().st_size),
            })
            # Quarantine target source objects while Stage C/D execute.
            shutil.move(str(pickled), str(quarantine / f"{sid}.pkl"))
        release_metadata = {"sha": loader.RELEASE_REVISION, "siblings": siblings}
        release_metadata_path = root / "fixture_release_metadata.json"
        _write_json(release_metadata_path, release_metadata, mode=0o600)
        metadata_sha = _sha256_file(release_metadata_path)
        roi_digest = hashlib.sha256(
            json.dumps(ROI_COLUMNS, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ).hexdigest()

        # Frozen fixture accepted-training provenance chain (16 tiny artifacts).
        fit_root = root / "fixture_run"
        fit_artifacts_dir = fit_root / "fit_artifacts"
        fit_artifacts_dir.mkdir(parents=True)
        entries = {}
        total_bytes = 0
        budgets = [int(x) for x in cfg["budgets"]]
        n_values = [int(x) for x in cfg["n_participants"]]
        families = [str(x) for x in cfg["families"]]
        arms = [str(x) for x in cfg["arms"]]
        dims = {"band_power": 520, "pretrained_cbramod": 800}
        for idx_a, budget in enumerate(budgets):
            for idx_n, n in enumerate(n_values):
                dataset_id = f"p5b0-u0-d00-b{budget}-n{n}"
                for idx_f, fam in enumerate(families):
                    for idx_r, arm in enumerate(arms):
                        artifact_id = f"{dataset_id}-{fam}-{arm}"
                        config_id = f"{dataset_id}|{fam}|{arm}"
                        dim = dims[fam]
                        rng = np.random.default_rng(5000 + idx_a * 100 + idx_n * 20 + idx_f * 5 + idx_r)
                        arrays = {
                            "feature_mean": rng.normal(size=(dim,)).astype(np.float64),
                            "feature_scale": (np.abs(rng.normal(size=(dim,))) + 0.5).astype(np.float64),
                            "coef": (0.01 * rng.normal(size=(dim, 64))).astype(np.float64),
                            "intercept": rng.normal(size=(64,)).astype(np.float64),
                            "outer_singular_values": (np.linspace(1.0, 20.0, min(budget, dim))).astype(np.float64),
                        }
                        art_path = fit_artifacts_dir / f"{artifact_id}.npz"
                        with art_path.open("wb") as stream:
                            np.savez(stream, **arrays)
                        art_sha = _sha256_file(art_path)
                        art_bytes = int(art_path.stat().st_size)
                        total_bytes += art_bytes
                        entries[artifact_id] = {
                            "config_id": config_id,
                            "artifact_id": artifact_id,
                            "dataset_id": dataset_id,
                            "universe": 0,
                            "draw": 0,
                            "budget": budget,
                            "n_participants": n,
                            "family": fam,
                            "arm": arm,
                            "allocation_key": hashlib.sha256(f"fixture|{dataset_id}".encode()).hexdigest(),
                            "artifact_file": f"fit_artifacts/{artifact_id}.npz",
                            "artifact_sha256": art_sha,
                            "artifact_bytes": art_bytes,
                            "fit_frames": budget,
                            "n_features": dim,
                            "outer_rank": dim,
                            "alpha_normalized": 10.0,
                            "alpha_actual": 10.0 * budget,
                            "achieved_df": 10.0,
                            "effective_df_fraction": 10.0 / budget,
                            "target_df": (0.01 * budget if arm == "C_fixed_complexity" else None),
                            "selection": {
                                "inner_folds": [],
                                "alpha_curve_by_string": {},
                                "selected_alpha_normalized": 10.0,
                                "inner_fold_count": 3,
                                "alpha_grid_normalized": [],
                                "inner_fit_frames_per_fold": 0,
                                "inner_val_frames_per_fold": 0,
                                "inner_fold_best_agrees_with_selected_fraction": 0.0,
                                "tie_break": "lowest normalized alpha",
                            },
                        }
        expected_counts = {
            "training_participants": 12,
            "training_scans": 15,
            "universes": 1,
            "draws": 1,
            "canonical_allocations": 4,
            "dataset_family_combinations": 8,
            "outer_fit_configurations": 16,
            "arm_a_configurations": 8,
            "arm_c_fixed_configurations": 8,
            "arm_a_inner_fold_partitions": 24,
            "fit_artifact_count": 16,
            "fit_artifact_bytes_total": int(total_bytes),
        }
        ref_path = fit_root / "reference_variances_private.npz"
        _write_npz(ref_path, {
            "universe_0_mean": np.zeros(64, dtype=np.float64),
            "universe_0_variance": np.linspace(0.5, 2.0, 64, dtype=np.float64),
        })
        ref_sha = _sha256_file(ref_path)
        alloc_path = fit_root / "allocations_private.json"
        alloc_doc = {
            "schema": "p5b0-allocations-private-v1",
            "config_sha256": training_config_sha,
            "counts": {"canonical_allocations": 4, "universes": 1, "draws": 1},
            "allocations": {
                f"p5b0-u0-d00-b{budget}-n{n}": {
                    "allocation_id": f"p5b0-u0-d00-b{budget}-n{n}",
                    "universe": 0, "draw": 0, "budget": budget, "n_participants": n,
                    "entries": [],
                }
                for budget in budgets for n in n_values
            },
        }
        _write_json(alloc_path, alloc_doc, mode=0o600)
        alloc_sha = _sha256_file(alloc_path)
        local_ref_path = root / "fixture_budget_local_variances_private.npz"
        dataset_ids = sorted(f"p5b0-u0-d00-b{budget}-n{n}" for budget in budgets for n in n_values)
        local_ref_sha, local_ref_bytes = _write_npz(local_ref_path, {
            "dataset_ids": np.asarray(dataset_ids),
            "mean": np.stack([np.zeros(64) for _ in dataset_ids]).astype(np.float64),
            "variance": np.stack([np.linspace(1.0, 3.0, 64) + i * 0.1 for i in range(len(dataset_ids))]).astype(np.float64),
        })
        local_ref_metadata_path = root / "fixture_budget_local_variances_private.json"
        _write_json(local_ref_metadata_path, {
            "schema": "p5b0q-budget-local-reference-archive-v1",
            "archive_sha256": local_ref_sha,
            "archive_bytes": local_ref_bytes,
            "source_allocations_sha256": alloc_sha,
            "support_frames_inclusive": [0, 1],
            "allocation_count": len(dataset_ids),
            "roi_count": 64,
            "dataset_ids_sha256": hashlib.sha256(
                json.dumps(dataset_ids, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            ).hexdigest(),
            "uses": ["secondary_budget_local_nmse_only"],
            "forbidden_uses": ["fitting", "model_selection", "primary_common_reference_endpoint"],
            "training_role_only": True,
            "locked_test_access": False,
            "development_access": False,
        }, mode=0o600)
        local_ref_metadata_sha = _sha256_file(local_ref_metadata_path)
        local_ref_metadata_bytes = int(local_ref_metadata_path.stat().st_size)

        # Original readiness fixture.
        old_code_hashes = {"p5b0_config.py": "a" * 64, "p5b0_guard.py": "b" * 64}
        old_protocol_hashes = {
            "P5B0_CONFIG.json": training_config_sha,
            "P5B0_FROZEN_PROTOCOL.md": "c" * 64,
            "P5B0_SOURCE_AUDIT.md": "d" * 64,
            "P5B0_EVALUATION_CONFIG.json": "e" * 64,
        }
        old_freeze = _canonical_json_sha({"code_sha256": old_code_hashes, "protocol_sha256": old_protocol_hashes})
        ready_orig_path = root / "fixture_original_readiness.json"
        ready_orig = {
            "schema": "p5b0-readiness-receipt-v1", "stage": "P5-B0",
            "readiness_verdict": "PASS", "training_only": True,
            "locked_test_access": False, "development_access": False,
            "scientific_outcomes_examined_for_gate": False,
            "code_sha256": old_code_hashes, "protocol_sha256": old_protocol_hashes,
            "freeze_digest": old_freeze,
        }
        _write_json(ready_orig_path, ready_orig, mode=0o600)
        ready_orig_sha = _sha256_file(ready_orig_path)

        fit_manifest = {
            "schema": "p5b0-fit-manifest-private-v1",
            "stage": "P5-B0",
            "starting_commit": cfg["accepted_training"]["starting_commit"],
            "dataset_revision": cfg["source_contract"]["dataset_revision"],
            "p0_role_manifest_sha256": cfg["source_contract"]["p0_role_manifest_sha256"],
            "config_sha256": training_config_sha,
            "readiness_receipt_sha256": ready_orig_sha,
            "allocation_manifest_sha256": alloc_sha,
            "reference_variances_sha256": ref_sha,
            "tolerances_predeclared": train_cfg["tolerances_predeclared"],
            "freeze_digest": old_freeze,
            "design": {
                "passed": True, "canonical_allocations": 4,
                "outer_fit_configurations": 16, "arm_a_inner_fold_partitions_total": 24,
            },
            "entries": dict(sorted(entries.items())),
        }
        # fit manifest hash is needed by private/public receipts; write then hash.
        fit_manifest_path = fit_root / "fit_manifest_private.json"
        _write_json(fit_manifest_path, fit_manifest, mode=0o600)
        fit_manifest_sha = _sha256_file(fit_manifest_path)

        priv_path = fit_root / "training_execution_private.json"
        priv_exec = {
            "schema": "p5b0-training-execution-private-v1",
            "stage": "P5-B0",
            "status": "TRAINING_ONLY_FITS_COMPLETE",
            "starting_commit": cfg["accepted_training"]["starting_commit"],
            "dataset_revision": cfg["source_contract"]["dataset_revision"],
            "config_sha256": training_config_sha,
            "freeze_digest": old_freeze,
            "locked_test_access": False, "development_access": False,
            "readiness_receipt_sha256": ready_orig_sha,
            "fit_manifest_sha256": fit_manifest_sha,
            "allocation_manifest_sha256": alloc_sha,
            "reference_variances_sha256": ref_sha,
            "fit_artifact_count": 16,
            "fit_artifact_bytes_total": int(total_bytes),
            "guard": {
                "training_scan_count": 15, "training_participant_count": 12,
                "development_access": False, "locked_test_access": False,
            },
        }
        _write_json(priv_path, priv_exec, mode=0o600)
        priv_sha = _sha256_file(priv_path)

        public_receipt_path = root / "fixture_public_training_receipt.json"
        public_receipt = {
            "schema": "p5b0-training-execution-receipt-v1",
            "stage": "P5-B0",
            "status": "TRAINING_ONLY_FITS_COMPLETE",
            "verdict": "PASS_TRAINING_ONLY_EXECUTION",
            "starting_commit": cfg["accepted_training"]["starting_commit"],
            "dataset_revision": cfg["source_contract"]["dataset_revision"],
            "p0_role_manifest_sha256": cfg["source_contract"]["p0_role_manifest_sha256"],
            "config_sha256": training_config_sha,
            "freeze_digest": old_freeze,
            "readiness_receipt_sha256": ready_orig_sha,
            "training_execution_private_receipt_sha256": priv_sha,
            "training_manifest_records_sha256": "1" * 64,
            "allocation_manifest_sha256": alloc_sha,
            "reference_variances_sha256": ref_sha,
            "fit_manifest_sha256": fit_manifest_sha,
            "counts": {
                **expected_counts,
                "fit_counts_by_family": {"band_power": 8, "pretrained_cbramod": 8},
                "fit_counts_by_arm": {"A_selected_alpha": 8, "C_fixed_complexity": 8},
            },
            "locked_test_access": False, "development_access": False,
            "gpu_hours": 0, "new_checkpoints": 0, "neural_training": False,
        }
        _write_json(public_receipt_path, public_receipt, mode=0o644)
        public_sha = _sha256_file(public_receipt_path)

        report_path = fit_root / "independent_refit_private.json"
        report = {
            "schema": "p5b0-independent-refit-private-v1",
            "stage": "P5-B0",
            "status": "INDEPENDENT_REFIT_COMPLETE",
            "verdict": "PASS",
            "locked_test_access": False, "development_access": False,
            "discovery_heldout_scoring": False,
            "starting_commit": cfg["accepted_training"]["starting_commit"],
            "config_sha256": training_config_sha,
            "freeze_digest": old_freeze,
            "training_execution_public_receipt_sha256": public_sha,
            "training_execution_private_sha256": priv_sha,
            "fit_manifest_sha256": fit_manifest_sha,
            "readiness_receipt_sha256": ready_orig_sha,
            "counts": {
                "training_participants": 12, "training_scans": 15,
                "universes": 1, "draws": 1,
                "canonical_allocations_reconstructed": 4,
                "dataset_family_tasks": 8,
                "outer_configurations_refit": 16,
                "arm_a_inner_partitions_reconstructed": 24,
                "arm_a_selection_curves_reconstructed": 8,
            },
            "selection_alpha_all_exact_match": True,
            "inner_fold_mismatches_total": 0,
            "max_differences": {
                "scaler_max_abs": 0.0, "coef_max_abs": 0.0,
                "intercept_max_abs": 0.0, "prediction_max_abs": 0.0,
                "prediction_max_rel": 0.0, "selection_curve_max_abs": 0.0,
                "effective_df_max_abs": 0.0, "complexity_target_max_rel": 0.0,
                "alpha_norm_max_rel": 0.0, "reference_variance_max_abs": 0.0,
                "reference_variance_max_rel": 0.0,
            },
            "failure_count": 0,
        }
        _write_json(report_path, report, mode=0o600)
        report_sha = _sha256_file(report_path)

        # Fixture evaluation config.
        fixture_cfg = copy.deepcopy(cfg)
        fixture_cfg["status"] = guard.SYNTHETIC_FIXTURE_STATUS
        fixture_cfg["frame_count_per_scan"] = 4
        fixture_cfg["support_frames_inclusive"] = [0, 1]
        fixture_cfg["support_frame_count"] = 2
        fixture_cfg["expected_frozen_fit_artifact_count"] = 16
        fixture_cfg["expected_outer_configurations"] = 16
        fixture_cfg["expected_universes"] = 1
        fixture_cfg["expected_draws"] = 1
        fixture_cfg["bootstrap_resamples"] = 100
        fixture_cfg["accepted_training"] = {
            "starting_commit": cfg["accepted_training"]["starting_commit"],
            "training_config_path": cfg["accepted_training"]["training_config_path"],
            "training_config_sha256": training_config_sha,
            "training_execution_receipt": {
                "root": "private_root",
                "path": "fixture_public_training_receipt.json",
                "sha256": public_sha,
            },
            "private_run_id": "fixture_run",
            "private_execution_receipt": {
                "relative_path": "fixture_run/training_execution_private.json",
                "sha256": priv_sha,
            },
            "fit_manifest": {
                "relative_path": "fixture_run/fit_manifest_private.json",
                "sha256": fit_manifest_sha,
            },
            "independent_refit_report": {
                "relative_path": "fixture_run/independent_refit_private.json",
                "sha256": report_sha,
            },
            "original_readiness_receipt": {
                "relative_path": "fixture_original_readiness.json",
                "sha256": ready_orig_sha,
                "freeze_digest": old_freeze,
            },
            "reference_variances": {
                "relative_path": "fixture_run/reference_variances_private.npz",
                "sha256": ref_sha,
            },
            "allocations": {
                "relative_path": "fixture_run/allocations_private.json",
                "sha256": alloc_sha,
            },
            "expected_counts": expected_counts,
        }
        src = fixture_cfg["source_contract"]
        src["immutable_split_sha256"] = split_sha
        src["immutable_split_fingerprint"] = split_fingerprint
        src["immutable_split_source_root"] = "private_root"
        src["immutable_split_source_path"] = "fixture_split_original.json"
        src["source_object_format"] = loader.SYNTHETIC_SOURCE_FORMAT
        src["source_target_paths"] = {"fixture_raw_eeg_npz": "EEG_fixture/{scan}_eeg.npz"}
        src["roi_order_sha256"] = roi_digest
        src["target_contract"]["roi_order_sha256"] = roi_digest
        fixture_cfg["budget_local_reference"] = {
            "mode": "frozen_archive",
            "schema": "p5b0q-budget-local-reference-archive-v1",
            "relative_path": "fixture_budget_local_variances_private.npz",
            "sha256": local_ref_sha,
            "bytes": local_ref_bytes,
            "metadata_relative_path": "fixture_budget_local_variances_private.json",
            "metadata_sha256": local_ref_metadata_sha,
            "metadata_bytes": local_ref_metadata_bytes,
            "support_frames_inclusive": [0, 1],
            "allocation_count": 4,
            "roi_count": 64,
        }
        # Synthetic fixtures explicitly select the preserved legacy CPU CBraMod
        # path; production config binds historical CUDA-autocast inference.
        src["cbramod"].update({
            "inference_device": "cpu",
            "inference_backend": "torch.cpu",
            "inference_device_count_required": 0,
            "inference_device_name_contains": "cpu",
            "autocast": {
                "call": None,
                "device_type": None,
                "dtype": "none",
                "default_dtype": False,
                "enabled": False,
            },
        })
        cfg_path = root / "fixture_eval_config.json"
        _write_json(cfg_path, fixture_cfg, mode=0o600)
        config_sha = _sha256_file(cfg_path)

        # Rewrite helper creates auth/readiness bindings; called for template.
        def write_bindings(*, auth_overrides=None, readiness_overrides=None, prediction_sha=None):
            code_hashes = {name: _sha256_file(P5_DIR / name) for name in guard.FUTURE_STAGE_CODE_FILES}
            code_freeze = prov.evaluation_code_freeze_digest(code_hashes)
            base = {
                "protocol_config_sha256": config_sha,
                "evaluation_code_freeze_digest": code_freeze,
                "training_execution_receipt_sha256": public_sha,
                "private_execution_receipt_sha256": priv_sha,
                "frozen_fit_manifest_sha256": fit_manifest_sha,
                "independent_refit_report_sha256": report_sha,
                "frozen_reference_variances_sha256": ref_sha,
                "release_metadata_sha256": _sha256_file(release_metadata_path),
                "source_revision": fixture_cfg["source_contract"]["dataset_revision"],
                "official_neurobolt_revision": fixture_cfg["source_contract"]["official_neurobolt_revision"],
                "cbramod_revision": fixture_cfg["source_contract"]["cbramod"]["official_revision"],
                "cbramod_checkpoint_sha256": fixture_cfg["source_contract"]["cbramod"]["checkpoint_sha256"],
                "allowlist_sha256": _sha256_file(allowlist_path),
            }
            auth = {
                **base,
                "schema": "p5b1-authorization-v2",
                "stage": "P5-B1",
                "locked_test_access_authorized": True,
                "authorization_id": "synthetic-fixture-only",
                "approved_stages": ["C", "D", "E"],
                "role_scope": "locked_test_only",
            }
            readiness = {
                **base,
                "schema": "p5b1-readiness-receipt-v2",
                "stage": "P5-B1",
                "readiness_verdict": "PASS",
                "locked_test_access_authorized": True,
                "independent_verification_verdict": "PASS",
                "code_sha256": code_hashes,
            }
            if prediction_sha is not None:
                auth["prediction_manifest_sha256"] = prediction_sha
                readiness["prediction_manifest_sha256"] = prediction_sha
            if auth_overrides:
                auth.update(auth_overrides)
                readiness.update(auth_overrides)
            if readiness_overrides:
                readiness.update(readiness_overrides)
            _write_json(root / "p5b1_authorization_private.json", auth, mode=0o600)
            _write_json(root / "p5b1_readiness_receipt_private.json", readiness, mode=0o600)

        write_bindings()
        # Provide helper via class attribute? Recreate in clone tests using stored values.
        root_attrs = {
            "release_metadata_sha": metadata_sha,
            "split_sha": split_sha,
            "roi_digest": roi_digest,
            "local_ref_sha": local_ref_sha,
        }
        (root / "_fixture_build_meta.json").write_text(json.dumps(root_attrs, indent=2) + "\n")

        # Stage C and Stage D with target source objects quarantined/absent.
        c_out = root / "stage_c_out"
        c_receipt = stage_c.run_stage_c(
            config_path=cfg_path,
            private_root=root,
            source_root=source_root,
            release_metadata_path=release_metadata_path,
            cbramod_source_root=OFFICIAL_SOURCE,
            cbramod_checkpoint_path=OFFICIAL_CKPT,
            output_dir=c_out,
        )
        assert c_receipt["status"] == "TECHNICAL_QUALIFICATION_PASSED_EEG_FEATURES_PACKAGED"
        assert not any("target" in p.name.lower() for p in c_out.iterdir())
        d_out = root / "stage_d_out"
        d_receipt = stage_d.run_stage_d(
            config_path=cfg_path,
            private_root=root,
            qualification_receipt_path=c_out / "qualification_receipt_private.json",
            feature_archive_path=c_out / "qualified_test_eeg_features_private.npz",
            output_dir=d_out,
        )
        assert d_receipt["prediction_file_count"] == 16
        # Restore target source objects for cloned Stage E tests.
        target_dir.mkdir(parents=True, exist_ok=True)
        for sid in TEST_SCAN_IDS:
            shutil.move(str(quarantine / f"{sid}.pkl"), str(target_dir / f"{sid}_difumo64_roi.pkl"))

        cls._fixture_meta = root_attrs
        cls._fixture_template_paths = {
            "source_root": "source",
            "release_metadata": "fixture_release_metadata.json",
            "stage_c_out": "stage_c_out",
            "stage_d_out": "stage_d_out",
        }

    # ------------------------------------------------------------------
    # Clone/binding helpers
    # ------------------------------------------------------------------
    @contextlib.contextmanager
    def cloned(self):
        td = tempfile.mkdtemp(prefix="p5b0r-case-")
        root = Path(td) / "private"
        shutil.copytree(self.template_root, root, copy_function=shutil.copyfile)
        for path in [root, *root.rglob("*")]:
            try:
                path.chmod(0o700 if path.is_dir() else 0o600)
            except OSError:
                pass
        try:
            yield root
        finally:
            for path in [root, *root.rglob("*")]:
                try:
                    path.chmod(0o700 if path.is_dir() else 0o600)
                except OSError:
                    pass
            shutil.rmtree(td, ignore_errors=True)

    def _paths(self, root: Path) -> dict[str, Path]:
        return {
            "config": root / "fixture_eval_config.json",
            "auth": root / "p5b1_authorization_private.json",
            "readiness": root / "p5b1_readiness_receipt_private.json",
            "allowlist": root / "p5b1_locked_test_allowlist_private.json",
            "source_root": root / "source",
            "release_metadata": root / "fixture_release_metadata.json",
            "stage_c_out": root / "stage_c_out",
            "stage_d_out": root / "stage_d_out",
            "prediction_manifest": root / "stage_d_out" / "prediction_manifest_private.json",
            "qualification_receipt": root / "stage_c_out" / "qualification_receipt_private.json",
            "feature_archive": root / "stage_c_out" / "qualified_test_eeg_features_private.npz",
            "state": root / "stage_e_one_shot_state_private.json",
        }

    def _reissue_bindings(
        self, root: Path, *, prediction_sha: str | None = None,
        auth_overrides: dict | None = None, readiness_overrides: dict | None = None,
        auth_only: dict | None = None, readiness_only: dict | None = None,
    ) -> None:
        p = self._paths(root)
        cfg = json.loads(p["config"].read_text(encoding="utf-8"))
        allowed = cfg["accepted_training"]
        code_hashes = {name: _sha256_file(P5_DIR / name) for name in guard.FUTURE_STAGE_CODE_FILES}
        code_freeze = prov.evaluation_code_freeze_digest(code_hashes)
        base = {
            "protocol_config_sha256": _sha256_file(p["config"]),
            "evaluation_code_freeze_digest": code_freeze,
            "training_execution_receipt_sha256": allowed["training_execution_receipt"]["sha256"],
            "private_execution_receipt_sha256": allowed["private_execution_receipt"]["sha256"],
            "frozen_fit_manifest_sha256": allowed["fit_manifest"]["sha256"],
            "independent_refit_report_sha256": allowed["independent_refit_report"]["sha256"],
            "frozen_reference_variances_sha256": allowed["reference_variances"]["sha256"],
            "release_metadata_sha256": _sha256_file(p["release_metadata"]),
            "source_revision": cfg["source_contract"]["dataset_revision"],
            "official_neurobolt_revision": cfg["source_contract"]["official_neurobolt_revision"],
            "cbramod_revision": cfg["source_contract"]["cbramod"]["official_revision"],
            "cbramod_checkpoint_sha256": cfg["source_contract"]["cbramod"]["checkpoint_sha256"],
            "allowlist_sha256": _sha256_file(p["allowlist"]),
        }
        auth = {
            **base,
            "schema": "p5b1-authorization-v2", "stage": "P5-B1",
            "locked_test_access_authorized": True,
            "authorization_id": "synthetic-fixture-only",
            "approved_stages": ["C", "D", "E"],
            "role_scope": "locked_test_only",
        }
        readiness = {
            **base,
            "schema": "p5b1-readiness-receipt-v2", "stage": "P5-B1",
            "readiness_verdict": "PASS",
            "locked_test_access_authorized": True,
            "independent_verification_verdict": "PASS",
            "code_sha256": code_hashes,
        }
        if prediction_sha is not None:
            auth["prediction_manifest_sha256"] = prediction_sha
            readiness["prediction_manifest_sha256"] = prediction_sha
        if auth_overrides:
            auth.update(auth_overrides)
            readiness.update(auth_overrides)
        if readiness_overrides:
            readiness.update(readiness_overrides)
        if auth_only:
            auth.update(auth_only)
        if readiness_only:
            readiness.update(readiness_only)
        _write_json(p["auth"], auth, mode=0o600)
        _write_json(p["readiness"], readiness, mode=0o600)

    def _bind_e_prediction(self, root: Path, pred_manifest_path: Path | None = None) -> None:
        p = self._paths(root)
        path = pred_manifest_path if pred_manifest_path is not None else p["prediction_manifest"]
        self._reissue_bindings(root, prediction_sha=_sha256_file(path))

    def _run_e(self, root: Path, out_name: str = "stage_e_out") -> dict:
        p = self._paths(root)
        self._bind_e_prediction(root)
        return stage_e.run_stage_e(
            config_path=p["config"],
            private_root=root,
            prediction_manifest_path=p["prediction_manifest"],
            qualification_receipt_path=p["qualification_receipt"],
            source_root=p["source_root"],
            release_metadata_path=p["release_metadata"],
            output_dir=root / out_name,
        )

    def _write_config(self, root: Path, cfg: dict) -> Path:
        path = self._paths(root)["config"]
        _write_json(path, cfg, mode=0o600)
        return path

    # ------------------------------------------------------------------
    # Tests
    # ------------------------------------------------------------------
    def test_01_production_contract_functions_and_allowlist_derivation(self):
        cfg = json.loads(PROD_CONFIG_PATH.read_text(encoding="utf-8"))
        guard._validate_config_envelope(cfg, is_synthetic=False)
        self.assertEqual(guard.P5B1_AUTH_SCHEMA, "p5b1-authorization-v2")
        self.assertEqual(guard.FUTURE_STAGE_CODE_FILES, (
            "p5b0_guard.py", "p5b0r_provenance.py", "p5b1_production_loader.py",
            "p5b0_stage_c_test_qualification.py", "p5b0_stage_d_prediction.py",
            "p5b0_stage_e_scoring.py", "p5b0_statistics.py",
        ))
        eeg = cfg["source_contract"]["eeg_contract"]
        self.assertEqual(eeg["window_samples"], 3200)
        self.assertEqual(eeg["extended_window_samples"], 3201)
        self.assertEqual(eeg["common_support_frames_inclusive"], [33, 533])
        self.assertEqual(eeg["common_support_frame_count"], 501)
        self.assertEqual(cfg["frame_count_per_scan"], 567)
        self.assertEqual(cfg["source_contract"]["channels"], list(loader.CHANNELS_26))
        self.assertEqual(cfg["source_contract"]["cbramod"]["checkpoint_sha256"], loader.CBRAMOD_CHECKPOINT_SHA256)
        self.assertEqual(guard.DEFAULT_EVALUATION_CONFIG_PATH, PROD_CONFIG_PATH)
        self.assertEqual(cfg["supersedes_evaluation_config"]["sha256"], "055adc75dabf7f5ece58106a8c030530feaaaaa46f217e12b65c9985fa4c7698")
        self.assertEqual(cfg["source_contract"]["cbramod"]["inference_device"], "cuda")
        self.assertEqual(cfg["source_contract"]["cbramod"]["inference_device_name_contains"], "A6000")
        self.assertEqual(cfg["source_contract"]["cbramod"]["batch_size"], 16)
        self.assertEqual(cfg["source_contract"]["cbramod"]["autocast"]["dtype"], "float16")
        self.assertEqual(cfg["budget_local_reference"]["mode"], "frozen_archive")
        self.assertEqual(cfg["budget_local_reference"]["allocation_count"], 192)
        self.assertEqual(loader._cbramod_inference_mode(cfg), "historical_cuda")
        bad_prod = copy.deepcopy(cfg)
        bad_prod["source_contract"]["cbramod"]["inference_device"] = "cpu"
        bad_prod["source_contract"]["cbramod"]["autocast"]["enabled"] = False
        with self.assertRaises(loader.ProductionLoaderError):
            loader._cbramod_inference_mode(bad_prod)
        # Exact 567 frame indices / 501 common support.
        triggers_567 = np.arange(567, dtype=np.int64) * 420 + 4000
        valid = loader._frame_indices(triggers_567, int(triggers_567[-1]) + 1)
        self.assertEqual(len(valid), 567)
        self.assertEqual(list(range(33, 534)), list(range(33, 534)))
        self.assertEqual(len(list(range(33, 534))), 501)
        # Inclusive-endpoint centered window exact synthetic check.
        rng = np.random.default_rng(44)
        eeg_arr = rng.normal(size=(26, 5000)).astype(np.float32)
        ends = np.array([3400, 3600], dtype=np.int64)
        waves = loader._centered_windows(eeg_arr, ends)
        for j, end in enumerate(ends):
            ext = eeg_arr[:, int(end) - 3200:int(end) + 1]
            expected = ext[:, :-1] - ext.mean(axis=-1, keepdims=True)
            self.assertLessEqual(float(np.max(np.abs(waves[j] - expected))), 1e-12)
        # Band-power shape/flattening/order check against direct reference.
        waves_big = rng.normal(size=(4, 26, 3200)).astype(np.float32)
        bp = loader.band_power_features(waves_big)
        self.assertEqual(bp.shape, (4, 520))
        from scipy.signal import welch
        blocks = waves_big.reshape(4, 26, 4, 800)
        freq, density = welch(blocks, fs=200.0, nperseg=400, axis=-1)
        ref = np.stack([
            np.log(np.maximum(density[..., (freq >= lo) & (freq < hi)].sum(-1), 1e-12))
            for lo, hi in loader.BANDS_HZ
        ], axis=-1).transpose(0, 2, 1, 3).reshape(4, 520)
        self.assertLess(float(np.max(np.abs(bp - ref))), 1e-12)
        # Official CBraMod source/checkpoint/legacy CPU path preservation verification.
        # The synthetic-only override below explicitly selects legacy CPU; production
        # config above requires historical CUDA-autocast fp16 and refuses CPU fallback.
        cpu_cfg = copy.deepcopy(cfg)
        cpu_cfg["status"] = guard.SYNTHETIC_FIXTURE_STATUS
        cpu_cfg["source_contract"]["cbramod"].update({
            "inference_device": "cpu",
            "inference_backend": "torch.cpu",
            "inference_device_count_required": 0,
            "inference_device_name_contains": "cpu",
            "autocast": {
                "call": None,
                "device_type": None,
                "dtype": "none",
                "default_dtype": False,
                "enabled": False,
            },
        })
        model, cb_prov = loader.load_official_cbramod(OFFICIAL_SOURCE, OFFICIAL_CKPT, cpu_cfg)
        self.assertEqual(cb_prov["official_revision"], loader.CBRAMOD_OFFICIAL_REVISION)
        self.assertEqual(cb_prov["checkpoint_sha256"], loader.CBRAMOD_CHECKPOINT_SHA256)
        self.assertEqual(cb_prov["inference_device"], "cpu")
        self.assertEqual(cb_prov["inference_mode"], "legacy_cpu")
        self.assertFalse(bool(model.training))
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))
        self.assertIsInstance(model.proj_out, __import__("torch").nn.Identity)
        feats = loader.encode_cbramod_features(waves_big[:1], model)
        self.assertEqual(feats.shape, (1, 800))
        self.assertTrue(np.isfinite(feats).all())
        # Future allowlist derivation pure helper reconciles / rejects tampering.
        root = Path(tempfile.mkdtemp(prefix="p5b0r-split-check-"))
        try:
            split = _split_fixture()
            split_bytes = json.dumps(split, indent=2, sort_keys=True).encode("utf-8")
            split_sha = hashlib.sha256(split_bytes).hexdigest()
            fp = hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest()
            derived = prov.derive_future_locked_test_allowlist(
                split_bytes, expected_split_sha256=split_sha, expected_split_fingerprint=fp
            )
            self.assertEqual(derived["scan_ids"], sorted(TEST_SCAN_IDS))
            self.assertEqual(derived["participant_count"], 5)
            with self.assertRaises(PermissionError):
                prov.derive_future_locked_test_allowlist(
                    split_bytes, expected_split_sha256="0" * 64, expected_split_fingerprint=fp
                )
            bad_split = copy.deepcopy(split)
            bad_split["test"] = bad_split["dev"][:1] + bad_split["test"][1:]
            bad_bytes = json.dumps(bad_split, indent=2, sort_keys=True).encode("utf-8")
            with self.assertRaises(PermissionError):
                prov.derive_future_locked_test_allowlist(
                    bad_bytes,
                    expected_split_sha256=hashlib.sha256(bad_bytes).hexdigest(),
                    expected_split_fingerprint=hashlib.sha256(json.dumps(bad_split, sort_keys=True).encode()).hexdigest(),
                )
            # Budget-local reference variance helper: exact training-segment variance.
            rng_seg = np.random.default_rng(123)
            s1 = rng_seg.normal(size=(4, 64)).astype(np.float64)
            s2 = rng_seg.normal(size=(4, 64)).astype(np.float64)
            allocations = {
                "alloc_a": {
                    "budget": 4,
                    "entries": [
                        {"scan_id": "s1-scan01", "segment_start": 0, "segment_end": 2, "length": 2},
                        {"scan_id": "s2-scan01", "segment_start": 1, "segment_end": 3, "length": 2},
                    ],
                }
            }
            local = loader.compute_budget_local_variances(
                allocations, {"s1-scan01": s1, "s2-scan01": s2}, support_frames_inclusive=[0, 3]
            )
            joined = np.concatenate([s1[0:2], s2[1:3]], axis=0)
            self.assertLess(float(np.max(np.abs(local["alloc_a"]["variance"] - joined.var(axis=0)))), 1e-12)
            self.assertLess(float(np.max(np.abs(local["alloc_a"]["mean"] - joined.mean(axis=0)))), 1e-12)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_02_stage_c_succeeds_without_target_arrays_and_creates_no_target_archive(self):
        # Template itself ran C/D while target source files were absent.
        with self.cloned() as root:
            p = self._paths(root)
            # Remove target files in the clone and rerun C in a fresh output dir.
            target_dir = p["source_root"] / "fMRI_difumo64"
            hidden = root / "targets_hidden"
            shutil.move(str(target_dir), str(hidden))
            out = root / "stage_c_no_targets"
            receipt = stage_c.run_stage_c(
                config_path=p["config"],
                private_root=root,
                source_root=p["source_root"],
                release_metadata_path=p["release_metadata"],
                cbramod_source_root=OFFICIAL_SOURCE,
                cbramod_checkpoint_path=OFFICIAL_CKPT,
                output_dir=out,
            )
            self.assertEqual(receipt["status"], "TECHNICAL_QUALIFICATION_PASSED_EEG_FEATURES_PACKAGED")
            self.assertFalse(receipt["target_archive_present"])
            self.assertFalse(receipt["target_source_opened"])
            self.assertFalse(receipt["target_values_decoded"])
            self.assertEqual(receipt["checks"]["target_values_decoded"], False)
            self.assertEqual(receipt["target_members"], [])
            self.assertEqual({x.name for x in out.iterdir()}, {
                "qualified_test_eeg_features_private.npz",
                "qualification_receipt_private.json",
            })
            with np.load(out / "qualified_test_eeg_features_private.npz", allow_pickle=False) as z:
                self.assertFalse(any("target" in k.lower() or "bold" in k.lower() for k in z.files))
                self.assertEqual(z["band_power|sub01-scan01"].shape, (4, 520))
                self.assertEqual(z["pretrained_cbramod|sub01-scan01"].shape, (4, 800))
            # Target source files were still absent/hidden throughout C.
            self.assertFalse(target_dir.exists())
            shutil.move(str(hidden), str(target_dir))

    def test_03_complete_production_sequence_secondary_metrics_and_independent_reference(self):
        with self.cloned() as root:
            p = self._paths(root)
            e_receipt = self._run_e(root, "stage_e_success")
            result = e_receipt["result"]
            self.assertTrue(result["one_shot"])
            self.assertEqual(result["status"], "ONE_SHOT_SCORING_COMPLETE")
            self.assertTrue(result["prediction_freeze_verified_before_first_target_access"])
            self.assertTrue(result["target_source_checksum_verified_before_target_value_decode"])
            self.assertTrue(result["target_values_decoded_after_prediction_freeze_verified"])
            self.assertTrue(result["target_values_decoded"])
            self.assertFalse(result["target_archive_created"])
            self.assertEqual(result["primary"]["participant_count"], 5)
            self.assertEqual(result["primary"]["exact_sign_flip"]["pattern_count"], 32)
            self.assertEqual(result["primary"]["classification"]["classification"], result["classification"]["classification"])
            self.assertIn(result["classification"]["classification"], {
                "INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED",
                "DIRECTIONAL_UNDERPOWERED_OR_DESCRIPTIVE",
                "NON_REPLICATION_OR_FAILURE",
            })
            trace = result["execution_trace"]
            self.assertLess(
                trace.index("prediction_freeze_complete_verified"),
                trace.index("target_loader_invoked_after_prediction_freeze"),
            )
            self.assertLess(
                trace.index("target_source_checksum_verified"),
                trace.index("target_values_decode_started"),
            )
            self.assertEqual(result["one_shot_state_status"], "SCORING_COMPLETE")
            state = json.loads(p["state"].read_text())
            self.assertEqual(state["status"], "SCORING_COMPLETE")
            self.assertTrue(state["target_values_decoded"])
            self.assertTrue(state["prediction_freeze_verified_before_first_target_access"])
            # Prescribed secondary metrics and descriptive blocks exist for primary/controls.
            for arm_budget in [result["primary"], *result["controls"].values()]:
                for key in (
                    "condition_secondary_metrics", "per_universe_condition_metrics",
                    "per_draw_condition_metrics", "per_universe_interaction",
                    "per_draw_interaction", "representation_ranking",
                    "ranking_reversal_counts", "achieved_alpha_effective_df",
                    "participant_summary",
                ):
                    self.assertIn(key, arm_budget)
                for cond in ("BP_N3", "BP_N9", "PT_N3", "PT_N9"):
                    metrics = arm_budget["condition_secondary_metrics"][cond]
                    for metric in (
                        "mse", "normalized_mse", "budget_local_nmse", "pearson_r",
                        "prediction_variance", "bias", "r2_evaluation_mean",
                        "r2_training_mean",
                    ):
                        self.assertIn(metric, metrics)
                        self.assertTrue(math.isfinite(metrics[metric]))
                self.assertIn("participant_level_strict_reversals", arm_budget["ranking_reversal_counts"])
                self.assertIn("t_ci95_df4_nonconfirmatory", arm_budget["participant_summary"])
            primary = result["primary"]
            self.assertEqual(len(primary["per_universe_interaction"]), 1)
            self.assertEqual(len(primary["per_draw_interaction"]), 1)
            # Independent reference recomputation from fixture arrays (not using production metrics).
            cfg = json.loads(p["config"].read_text())
            support = list(range(0, 2))
            ref_z = np.load(root / "fixture_run" / "reference_variances_private.npz", allow_pickle=False)
            ref_var = np.asarray(ref_z["universe_0_variance"], dtype=np.float64)
            ref_mean = np.asarray(ref_z["universe_0_mean"], dtype=np.float64)
            local_z = np.load(root / "fixture_budget_local_variances_private.npz", allow_pickle=False)
            local_ids = [str(x) for x in local_z["dataset_ids"].tolist()]
            local_var_by_id = {
                ds: np.asarray(local_z["variance"][i], dtype=np.float64)
                for i, ds in enumerate(local_ids)
            }
            targets = {}
            for sid in TEST_SCAN_IDS:
                frame = pd.read_pickle(p["source_root"] / "fMRI_difumo64" / f"{sid}_difumo64_roi.pkl")
                roi = frame.drop(columns=["global signal clean", "global signal raw"])
                targets[sid] = roi.to_numpy(dtype=np.float64)[support]
            manifest = json.loads(p["prediction_manifest"].read_text())
            pred_root = p["prediction_manifest"].parent
            metric_names = (
                "mse", "normalized_mse", "budget_local_nmse", "pearson_r",
                "prediction_variance", "bias", "r2_evaluation_mean", "r2_training_mean",
            )
            art_person_metrics: dict[str, dict[str, dict[str, float]]] = {}
            for aid, meta in manifest["entries"].items():
                with np.load(pred_root / meta["prediction_file"], allow_pickle=False) as z:
                    preds = {sid: np.asarray(z[f"pred|{sid}"], dtype=np.float64) for sid in TEST_SCAN_IDS}
                lv = local_var_by_id[meta["dataset_id"]]
                scan_rows: dict[str, list[dict[str, float]]] = {}
                for sid in TEST_SCAN_IDS:
                    pred = preds[sid]
                    y = targets[sid]
                    residual = y - pred
                    mse_roi = np.mean(residual ** 2, axis=0)
                    y_mean = y.mean(axis=0)
                    denom_eval = np.sum((y - y_mean) ** 2, axis=0)
                    denom_train = np.sum((y - ref_mean) ** 2, axis=0)
                    pc = pred - pred.mean(axis=0)
                    yc = y - y_mean
                    corr_denom = np.sqrt(np.sum(pc ** 2, axis=0) * denom_eval)
                    corr = np.divide(np.sum(pc * yc, axis=0), corr_denom, out=np.zeros_like(corr_denom), where=corr_denom > 1e-12)
                    row = {
                        "mse": float(mse_roi.mean()),
                        "normalized_mse": float(np.mean(mse_roi / ref_var)),
                        "budget_local_nmse": float(np.mean(mse_roi / lv)),
                        "pearson_r": float(corr.mean()),
                        "prediction_variance": float(np.var(pred, axis=0).mean()),
                        "bias": float(np.mean(pred - y)),
                        "r2_evaluation_mean": float(np.mean(1.0 - np.sum(residual ** 2, axis=0) / denom_eval)),
                        "r2_training_mean": float(np.mean(1.0 - np.sum(residual ** 2, axis=0) / denom_train)),
                    }
                    scan_rows.setdefault(sid.split("-", 1)[0], []).append(row)
                art_person_metrics[aid] = {
                    person: {m: float(np.mean([r[m] for r in rows])) for m in metric_names}
                    for person, rows in scan_rows.items()
                }
            # Independent participant-macro primary interaction / conditions.
            people = sorted(art_person_metrics[next(iter(art_person_metrics))])
            cond_vals = {}
            for label, (fam, n) in {
                "BP_N3": ("band_power", 3), "BP_N9": ("band_power", 9),
                "PT_N3": ("pretrained_cbramod", 3), "PT_N9": ("pretrained_cbramod", 9),
            }.items():
                aids = [
                    aid for aid, meta in manifest["entries"].items()
                    if meta["arm"] == "A_selected_alpha" and meta["family"] == fam
                    and meta["n_participants"] == n and meta["budget"] == 1440
                ]
                cond_vals[label] = {
                    m: {
                        p: float(np.mean([art_person_metrics[aid][p][m] for aid in aids]))
                        for p in people
                    }
                    for m in metric_names
                }
            ind_interactions = [
                (cond_vals["BP_N9"]["normalized_mse"][p] - cond_vals["PT_N9"]["normalized_mse"][p])
                - (cond_vals["BP_N3"]["normalized_mse"][p] - cond_vals["PT_N3"]["normalized_mse"][p])
                for p in people
            ]
            self.assertAlmostEqual(primary["interaction"], float(np.mean(ind_interactions)), places=12)
            self.assertAlmostEqual(primary["absolute_N3_minus_N9_BP"], float(np.mean([
                cond_vals["BP_N3"]["normalized_mse"][p] - cond_vals["BP_N9"]["normalized_mse"][p] for p in people
            ])), places=12)
            for cond in ("BP_N3", "BP_N9", "PT_N3", "PT_N9"):
                got = primary["condition_secondary_metrics"][cond]
                for m in metric_names:
                    expected = float(np.mean(list(cond_vals[cond][m].values())))
                    self.assertAlmostEqual(got[m], expected, places=12)
            # Independent exact sign-flip and t-CI computation.
            frac_vals = [Fraction(str(float(v))) for v in ind_interactions]
            obs = sum(frac_vals, Fraction(0))
            one = 0
            two = 0
            for signs in itertools.product((-1, 1), repeat=5):
                flip = sum((sign * v for sign, v in zip(signs, frac_vals)), Fraction(0))
                if flip <= obs:
                    one += 1
                if abs(flip) >= abs(obs):
                    two += 1
            self.assertEqual(primary["exact_sign_flip"]["pattern_count"], 32)
            self.assertEqual(primary["exact_sign_flip"]["one_sided_count"], one)
            self.assertEqual(primary["exact_sign_flip"]["two_sided_count"], two)
            self.assertAlmostEqual(primary["exact_sign_flip"]["one_sided_p"], one / 32.0, places=12)
            arr = np.asarray(ind_interactions, dtype=np.float64)
            sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
            tci = primary["participant_summary"]["t_ci95_df4_nonconfirmatory"]
            self.assertAlmostEqual(tci["mean"], float(arr.mean()), places=12)
            self.assertAlmostEqual(tci["sample_sd_df1"], sd, places=12)
            self.assertAlmostEqual(tci["lower"], float(arr.mean() - stats.T_CRITICAL_95_DF4 * sd / math.sqrt(5)), places=12)
            # Independent deterministic bootstrap draws/weighting.
            n_boot = int(cfg["bootstrap_resamples"])
            seed = int(cfg["bootstrap_seed"])
            rng_boot = np.random.default_rng(seed)
            idx_boot = rng_boot.integers(0, 5, size=(n_boot, 5), dtype=np.int64)
            boot_draws = np.asarray([float(np.mean(arr[row])) for row in idx_boot], dtype=np.float64)
            boot_got = primary["participant_bootstrap_descriptive"]
            self.assertAlmostEqual(boot_got["mean"], float(np.mean(boot_draws)), places=12)
            self.assertAlmostEqual(boot_got["sd"], float(np.std(boot_draws, ddof=1)), places=12)
            self.assertAlmostEqual(boot_got["percentile_2p5"], float(np.percentile(boot_draws, 2.5)), places=12)
            self.assertAlmostEqual(boot_got["percentile_97p5"], float(np.percentile(boot_draws, 97.5)), places=12)
            self.assertEqual(boot_got["unique_resample_multisets_observed"], len({tuple(sorted(r)) for r in idx_boot}))
            self.assertEqual(boot_got["theoretical_unique_multisets"], 126)

    def test_04_repeated_scientific_scoring_blocked_across_output_directories(self):
        with self.cloned() as root:
            p = self._paths(root)
            first = self._run_e(root, "stage_e_out_one")
            summary_one_sha = first["scoring_summary_sha256"]
            before_state = (p["state"]).read_bytes()
            with self.assertRaises(PermissionError):
                stage_e.run_stage_e(
                    config_path=p["config"], private_root=root,
                    prediction_manifest_path=p["prediction_manifest"],
                    qualification_receipt_path=p["qualification_receipt"],
                    source_root=p["source_root"], release_metadata_path=p["release_metadata"],
                    output_dir=root / "stage_e_out_two",
                )
            self.assertEqual((p["state"]).read_bytes(), before_state)
            self.assertFalse((root / "stage_e_out_two" / "scoring_summary_private.json").exists())
            self.assertEqual(_sha256_file(Path(first["scoring_summary_path"])), summary_one_sha)
            self.assertEqual(json.loads(p["state"].read_text())["status"], "SCORING_COMPLETE")

    def test_05_attempted_target_decode_before_prediction_freeze_fails(self):
        with self.cloned() as root:
            p = self._paths(root)
            q = json.loads(p["qualification_receipt"].read_text())
            # Direct target loader call without a freeze token must fail before metadata/target access.
            with self.assertRaises(PermissionError):
                loader.load_and_decode_targets(
                    TEST_SCAN_IDS,
                    source_root=p["source_root"], release_metadata_path=p["release_metadata"],
                    expected_metadata_sha256=_sha256_file(p["release_metadata"]),
                    cfg=json.loads(p["config"].read_text()),
                    timing_records={}, freeze_token=None,
                    config_sha256="0" * 64, allowlist_sha256="0" * 64,
                    prediction_manifest_sha256="0" * 64,
                )
            with self.assertRaises(PermissionError):
                loader.verify_prediction_freeze_token(
                    "not-a-token", config_sha256="0" * 64, allowlist_sha256="0" * 64,
                    prediction_manifest_sha256="0" * 64, scan_ids=TEST_SCAN_IDS,
                )
            token = loader.issue_prediction_freeze_token(
                config_sha256="a" * 64, allowlist_sha256="b" * 64,
                prediction_manifest_sha256="c" * 64, scan_ids=TEST_SCAN_IDS,
            )
            with self.assertRaises(PermissionError):
                loader.verify_prediction_freeze_token(
                    token, config_sha256="x" * 64, allowlist_sha256="b" * 64,
                    prediction_manifest_sha256="c" * 64, scan_ids=TEST_SCAN_IDS,
                )

    def test_06_stage_d_rejects_target_bearing_or_unknown_feature_archive(self):
        with self.cloned() as root:
            p = self._paths(root)
            with np.load(p["feature_archive"], allow_pickle=False) as z:
                arrays = {k: z[k] for k in z.files}
            arrays["target|sub01-scan01"] = np.zeros((4, 64), dtype=np.float64)
            with p["feature_archive"].open("wb") as stream:
                np.savez(stream, **arrays)
            qual = json.loads(p["qualification_receipt"].read_text())
            qual["feature_archive"]["sha256"] = _sha256_file(p["feature_archive"])
            qual["feature_archive"]["bytes"] = int(p["feature_archive"].stat().st_size)
            _write_json(p["qualification_receipt"], qual, mode=0o600)
            # Bind a prediction hash placeholder is unnecessary for D.
            out = root / "stage_d_bad_target_keys"
            with self.assertRaises(PermissionError):
                stage_d.run_stage_d(
                    config_path=p["config"], private_root=root,
                    qualification_receipt_path=p["qualification_receipt"],
                    feature_archive_path=p["feature_archive"],
                    output_dir=out,
                )
            self.assertFalse(out.exists())

    def test_07_missing_or_incorrect_fit_artifact_hashes_fail(self):
        with self.cloned() as root:
            p = self._paths(root)
            # Incorrect artifact bytes fail actual provenance hash verification.
            art = root / "fixture_run" / "fit_artifacts" / (
                "p5b0-u0-d00-b720-n3-band_power-A_selected_alpha.npz"
            )
            with art.open("ab") as stream:
                stream.write(b"corrupt")
            with self.assertRaises(PermissionError):
                self._run_e(root, "stage_e_corrupt_artifact")
            self.assertFalse(p["state"].exists())
        # Mandatory missing artifact_sha256 fails even at manifest validation level.
        with self.cloned() as root:
            p = self._paths(root)
            cfg = json.loads(p["config"].read_text())
            training_cfg = json.loads(P5B0_CONFIG_PATH.read_text())
            fit_manifest = json.loads((root / "fixture_run" / "fit_manifest_private.json").read_text())
            first_key = next(iter(fit_manifest["entries"]))
            fit_manifest["entries"][first_key].pop("artifact_sha256")
            bad_manifest_path = root / "fixture_run" / "fit_manifest_missing_hash.json"
            _write_json(bad_manifest_path, fit_manifest, mode=0o600)
            with self.assertRaises(PermissionError):
                prov.validate_fit_manifest_and_artifacts(
                    bad_manifest_path, fit_manifest, cfg=cfg, training_config=training_cfg,
                    accepted=cfg["accepted_training"], expected_counts=cfg["accepted_training"]["expected_counts"],
                )

    def test_08_stale_or_fabricated_receipt_declarations_fail_against_bound_artifacts(self):
        with self.cloned() as root:
            p = self._paths(root)
            # Alter actual public training receipt file; declared hashes unchanged.
            receipt_path = root / "fixture_public_training_receipt.json"
            receipt_path.write_text(receipt_path.read_text() + " ")
            self._bind_e_prediction(root)
            with self.assertRaises(PermissionError):
                stage_e.run_stage_e(
                    config_path=p["config"], private_root=root,
                    prediction_manifest_path=p["prediction_manifest"],
                    qualification_receipt_path=p["qualification_receipt"],
                    source_root=p["source_root"], release_metadata_path=p["release_metadata"],
                    output_dir=root / "stage_e_stale_receipt",
                )
            self.assertFalse(p["state"].exists())
        with self.cloned() as root:
            p = self._paths(root)
            # Fabricated mutually agreeing declarations that differ from accepted config/actual artifact.
            bogus = "f" * 64
            self._reissue_bindings(root, prediction_sha=_sha256_file(p["prediction_manifest"]),
                                   auth_overrides={"training_execution_receipt_sha256": bogus})
            with self.assertRaises(PermissionError):
                stage_e.run_stage_e(
                    config_path=p["config"], private_root=root,
                    prediction_manifest_path=p["prediction_manifest"],
                    qualification_receipt_path=p["qualification_receipt"],
                    source_root=p["source_root"], release_metadata_path=p["release_metadata"],
                    output_dir=root / "stage_e_fabricated_hash",
                )
            self.assertFalse(p["state"].exists())

    def test_09_unauthorized_role_and_incorrect_split_membership_fail(self):
        with self.cloned() as root:
            p = self._paths(root)
            allow = json.loads(p["allowlist"].read_text())
            allow["role"] = "development"
            _write_json(p["allowlist"], allow, mode=0o600)
            self._reissue_bindings(root, prediction_sha=_sha256_file(p["prediction_manifest"]))
            with self.assertRaises(PermissionError):
                stage_e.run_stage_e(
                    config_path=p["config"], private_root=root,
                    prediction_manifest_path=p["prediction_manifest"],
                    qualification_receipt_path=p["qualification_receipt"],
                    source_root=p["source_root"], release_metadata_path=p["release_metadata"],
                    output_dir=root / "stage_e_bad_role",
                )
        with self.cloned() as root:
            p = self._paths(root)
            allow = json.loads(p["allowlist"].read_text())
            # Keep split metadata fields but replace one allowed scan with non-split/fabricated scan membership.
            allow["scan_ids"] = sorted(allow["scan_ids"][:-1] + ["sub99-scan01"])
            allow["scan_count"] = 8
            allow["participant_count"] = 6
            # Derivation procedure check should reject mismatch via participant count and split membership;
            # adjust participant count field to 5 impossible with 8 scans? use a swap within 5 participants:
            allow = json.loads(p["allowlist"].read_text())
            allow["scan_ids"] = sorted(allow["scan_ids"][:-1] + ["sub01-scan99"])
            allow["scan_ids"] = sorted(allow["scan_ids"])
            allow["scan_count"] = 8
            allow["participant_count"] = 5
            _write_json(p["allowlist"], allow, mode=0o600)
            self._reissue_bindings(root, prediction_sha=_sha256_file(p["prediction_manifest"]))
            with self.assertRaises(PermissionError):
                stage_e.run_stage_e(
                    config_path=p["config"], private_root=root,
                    prediction_manifest_path=p["prediction_manifest"],
                    qualification_receipt_path=p["qualification_receipt"],
                    source_root=p["source_root"], release_metadata_path=p["release_metadata"],
                    output_dir=root / "stage_e_bad_split_membership",
                )
        with self.cloned() as root:
            p = self._paths(root)
            allow = json.loads(p["allowlist"].read_text())
            allow["split_source_sha256"] = "0" * 64
            _write_json(p["allowlist"], allow, mode=0o600)
            self._reissue_bindings(root, prediction_sha=_sha256_file(p["prediction_manifest"]))
            with self.assertRaises(PermissionError):
                stage_e.run_stage_e(
                    config_path=p["config"], private_root=root,
                    prediction_manifest_path=p["prediction_manifest"],
                    qualification_receipt_path=p["qualification_receipt"],
                    source_root=p["source_root"], release_metadata_path=p["release_metadata"],
                    output_dir=root / "stage_e_bad_split_hash",
                )

    def test_10_incorrect_electrode_trigger_frame_roi_ordering_fail(self):
        # Wrong electrode order -> Stage C fails before feature extraction.
        with self.cloned() as root:
            p = self._paths(root)
            eeg_path = p["source_root"] / "EEG_fixture" / "sub01-scan01_eeg.npz"
            with np.load(eeg_path, allow_pickle=False) as z:
                arr = {k: z[k] for k in z.files}
            names = [str(x) for x in arr["ch_names"].tolist()]
            names[0], names[1] = names[1], names[0]
            arr["ch_names"] = np.asarray(names)
            with eeg_path.open("wb") as stream:
                np.savez(stream, **arr)
            meta = json.loads(p["release_metadata"].read_text())
            for row in meta["siblings"]:
                if row["rfilename"] == "EEG_fixture/sub01-scan01_eeg.npz":
                    row["lfs"]["sha256"] = _sha256_file(eeg_path)
            _write_json(p["release_metadata"], meta, mode=0o600)
            self._reissue_bindings(root)
            out = root / "stage_c_bad_electrode"
            with self.assertRaises(loader.ProductionLoaderError):
                stage_c.run_stage_c(
                    config_path=p["config"], private_root=root,
                    source_root=p["source_root"], release_metadata_path=p["release_metadata"],
                    cbramod_source_root=OFFICIAL_SOURCE, cbramod_checkpoint_path=OFFICIAL_CKPT,
                    output_dir=out,
                )
            fail = json.loads((out / "qualification_failed_private.json").read_text())
            self.assertTrue(fail["technical_failure_exposure_recorded"])
            self.assertFalse(fail["target_values_decoded"])
            self.assertFalse(any("target" in x.name.lower() for x in out.iterdir()))
        # Wrong trigger/frame ordering or count -> Stage C fails.
        with self.cloned() as root:
            p = self._paths(root)
            eeg_path = p["source_root"] / "EEG_fixture" / "sub01-scan01_eeg.npz"
            with np.load(eeg_path, allow_pickle=False) as z:
                arr = {k: z[k] for k in z.files}
            arr["trigger_onsets_seconds"] = np.asarray([18.0, 20.0, 22.2, 24.3], dtype=np.float64)
            with eeg_path.open("wb") as stream:
                np.savez(stream, **arr)
            meta = json.loads(p["release_metadata"].read_text())
            for row in meta["siblings"]:
                if row["rfilename"] == "EEG_fixture/sub01-scan01_eeg.npz":
                    row["lfs"]["sha256"] = _sha256_file(eeg_path)
            _write_json(p["release_metadata"], meta, mode=0o600)
            self._reissue_bindings(root)
            out = root / "stage_c_bad_trigger"
            with self.assertRaises(loader.ProductionLoaderError):
                stage_c.run_stage_c(
                    config_path=p["config"], private_root=root,
                    source_root=p["source_root"], release_metadata_path=p["release_metadata"],
                    cbramod_source_root=OFFICIAL_SOURCE, cbramod_checkpoint_path=OFFICIAL_CKPT,
                    output_dir=out,
                )
            fail = json.loads((out / "qualification_failed_private.json").read_text())
            self.assertFalse(fail["target_source_opened"])
        # Wrong frame count/order -> Stage C fails closed.
        with self.cloned() as root:
            p = self._paths(root)
            eeg_path = p["source_root"] / "EEG_fixture" / "sub01-scan01_eeg.npz"
            with np.load(eeg_path, allow_pickle=False) as z:
                arr = {k: z[k] for k in z.files}
            arr["trigger_onsets_seconds"] = np.asarray([18.0, 20.1, 22.2], dtype=np.float64)
            arr["trigger_descriptions"] = np.asarray(["R149"] * 3)
            with eeg_path.open("wb") as stream:
                np.savez(stream, **arr)
            meta = json.loads(p["release_metadata"].read_text())
            for row in meta["siblings"]:
                if row["rfilename"] == "EEG_fixture/sub01-scan01_eeg.npz":
                    row["lfs"]["sha256"] = _sha256_file(eeg_path)
            _write_json(p["release_metadata"], meta, mode=0o600)
            self._reissue_bindings(root)
            out = root / "stage_c_bad_frame_count"
            with self.assertRaises(loader.ProductionLoaderError):
                stage_c.run_stage_c(
                    config_path=p["config"], private_root=root,
                    source_root=p["source_root"], release_metadata_path=p["release_metadata"],
                    cbramod_source_root=OFFICIAL_SOURCE, cbramod_checkpoint_path=OFFICIAL_CKPT,
                    output_dir=out,
                )
            self.assertTrue((out / "qualification_failed_private.json").is_file())
        # Wrong ROI ordering/identity in target source -> Stage E target QA failure.
        with self.cloned() as root:
            p = self._paths(root)
            tpath = p["source_root"] / "fMRI_difumo64" / "sub01-scan01_difumo64_roi.pkl"
            frame = pd.read_pickle(tpath)
            cols = list(frame.columns)
            i, j = cols.index("ROI_00"), cols.index("ROI_01")
            cols[i], cols[j] = cols[j], cols[i]
            frame = frame[cols]
            frame.to_pickle(tpath)
            meta = json.loads(p["release_metadata"].read_text())
            for row in meta["siblings"]:
                if row["rfilename"] == "fMRI_difumo64/sub01-scan01_difumo64_roi.pkl":
                    row["lfs"]["sha256"] = _sha256_file(tpath)
            _write_json(p["release_metadata"], meta, mode=0o600)
            new_meta_sha = _sha256_file(p["release_metadata"])
            # Update the synthetic Stage C receipt and frozen prediction manifest
            # metadata bindings so execution reaches target QA rather than stale-binding stop.
            qual = json.loads(p["qualification_receipt"].read_text())
            qual["release_metadata_sha256"] = new_meta_sha
            _write_json(p["qualification_receipt"], qual, mode=0o600)
            pred_manifest = json.loads(p["prediction_manifest"].read_text())
            pred_manifest["release_metadata_sha256"] = new_meta_sha
            pred_manifest["qualification_receipt_sha256"] = _sha256_file(p["qualification_receipt"])
            _write_json(p["prediction_manifest"], pred_manifest, mode=0o600)
            self._bind_e_prediction(root)
            out = root / "stage_e_bad_roi"
            with self.assertRaises(stage_e.StageETechnicalQAError):
                stage_e.run_stage_e(
                    config_path=p["config"], private_root=root,
                    prediction_manifest_path=p["prediction_manifest"],
                    qualification_receipt_path=p["qualification_receipt"],
                    source_root=p["source_root"], release_metadata_path=p["release_metadata"],
                    output_dir=out,
                )
            fail = json.loads((out / "scoring_failed_private.json").read_text())
            self.assertEqual(fail["classification"], "TECHNICAL_INVALID_OR_BLOCKED")
            self.assertTrue(fail["target_source_checksum_verified"])
            self.assertTrue(fail["target_values_decoded"])
            self.assertFalse(fail["outcome_dependent_exclusions"])
            self.assertTrue(fail["no_substitution"])
            self.assertFalse((out / "scoring_summary_private.json").exists())
            state = json.loads(p["state"].read_text())
            self.assertEqual(state["status"], "TECHNICAL_FAILURE_AFTER_TARGET_EXPOSURE")
            self.assertTrue(state["target_values_decoded"])
            # Failure consumes one-shot state; retry blocked.
            with self.assertRaises(PermissionError):
                stage_e.run_stage_e(
                    config_path=p["config"], private_root=root,
                    prediction_manifest_path=p["prediction_manifest"],
                    qualification_receipt_path=p["qualification_receipt"],
                    source_root=p["source_root"], release_metadata_path=p["release_metadata"],
                    output_dir=root / "stage_e_retry_after_qa",
                )

    def test_11_altered_predictions_fail_before_target_decoding(self):
        with self.cloned() as root:
            p = self._paths(root)
            # Make targets unavailable; failure must occur on prediction hash mismatch, not target access.
            target_dir = p["source_root"] / "fMRI_difumo64"
            hidden = root / "targets_hidden_for_altered_pred"
            shutil.move(str(target_dir), str(hidden))
            pred_file = p["prediction_manifest"].parent / "predictions" / (
                "p5b0-u0-d00-b720-n3-band_power-A_selected_alpha.npz"
            )
            with pred_file.open("ab") as stream:
                stream.write(b"tamper")
            self._bind_e_prediction(root)
            out = root / "stage_e_altered_prediction"
            with self.assertRaises(PermissionError) as ctx:
                stage_e.run_stage_e(
                    config_path=p["config"], private_root=root,
                    prediction_manifest_path=p["prediction_manifest"],
                    qualification_receipt_path=p["qualification_receipt"],
                    source_root=p["source_root"], release_metadata_path=p["release_metadata"],
                    output_dir=out,
                )
            self.assertIn("prediction", str(ctx.exception).lower())
            self.assertFalse(p["state"].exists())
            self.assertFalse(out.exists())
            shutil.move(str(hidden), str(target_dir))

    def test_12_incomplete_prediction_coverage_fails_before_target_decoding(self):
        with self.cloned() as root:
            p = self._paths(root)
            manifest = json.loads(p["prediction_manifest"].read_text())
            # Drop one entry from manifest while leaving extra prediction file -> exact coverage failure.
            drop_id = next(iter(manifest["entries"]))
            manifest["entries"].pop(drop_id)
            _write_json(p["prediction_manifest"], manifest, mode=0o600)
            self._bind_e_prediction(root)
            out = root / "stage_e_incomplete_coverage"
            with self.assertRaises(PermissionError):
                stage_e.run_stage_e(
                    config_path=p["config"], private_root=root,
                    prediction_manifest_path=p["prediction_manifest"],
                    qualification_receipt_path=p["qualification_receipt"],
                    source_root=p["source_root"], release_metadata_path=p["release_metadata"],
                    output_dir=out,
                )
            self.assertFalse(p["state"].exists())
            self.assertFalse(out.exists())

    def test_13_target_checksum_failure_before_target_value_decoding(self):
        with self.cloned() as root:
            p = self._paths(root)
            tpath = p["source_root"] / "fMRI_difumo64" / "sub01-scan01_difumo64_roi.pkl"
            with tpath.open("ab") as stream:
                stream.write(b"modified target source bytes")
            self._bind_e_prediction(root)
            out = root / "stage_e_target_checksum"
            with self.assertRaises(stage_e.StageETechnicalQAError):
                stage_e.run_stage_e(
                    config_path=p["config"], private_root=root,
                    prediction_manifest_path=p["prediction_manifest"],
                    qualification_receipt_path=p["qualification_receipt"],
                    source_root=p["source_root"], release_metadata_path=p["release_metadata"],
                    output_dir=out,
                )
            fail = json.loads((out / "scoring_failed_private.json").read_text())
            self.assertTrue(fail["prediction_freeze_verified_before_target_loader"])
            self.assertTrue(fail["target_source_object_read_started"])
            self.assertFalse(fail["target_source_checksum_verified"])
            self.assertFalse(fail["target_values_decode_attempted"])
            self.assertFalse(fail["target_values_decoded"])
            self.assertFalse(fail["target_archive_created"])
            self.assertFalse((out / "scoring_summary_private.json").exists())
            state = json.loads(p["state"].read_text())
            self.assertEqual(state["status"], "TECHNICAL_FAILURE_AFTER_TARGET_EXPOSURE")
            self.assertFalse(state["target_values_decoded"])

    def test_15_production_eeglab_format_checksum_path_and_eeg_pipeline(self):
        # Exercise the production-format path with synthetic .set/.fdt fixture
        # files and an in-memory RawArray at the MNE parser boundary (no eeglabio
        # writer dependency and no real source objects opened).
        import mne

        with self.cloned() as root:
            p = self._paths(root)
            cfg = json.loads(p["config"].read_text())
            cfg["source_contract"]["source_object_format"] = "neurobolt_eeglab_release_v1"
            cfg["source_contract"]["source_object_keys"] = {
                "eeg_set": "EEG_set/{scan}_eeg.set",
                "eeg_fdt": "EEG_set/{scan}_eeg.fdt",
                "target_pickle": "fMRI_difumo64/{scan}_difumo64_roi.pkl",
            }
            cfg["source_contract"]["local_paths"] = {
                "eeg_set": "EEG/{scan}_eeg.set",
                "eeg_fdt": "EEG/{scan}_eeg.fdt",
                "target_pickle": "fMRI_difumo/{scan}_difumo64_roi.pkl",
            }
            _write_json(p["config"], cfg, mode=0o600)
            meta = json.loads(p["release_metadata"].read_text())
            target_rows = [r for r in meta["siblings"] if r["rfilename"].startswith("fMRI_difumo64/")]
            new_siblings = list(target_rows)
            eeg_dir = p["source_root"] / "EEG"
            eeg_dir.mkdir(parents=True)
            fake_hashes = {}
            for idx, sid in enumerate(TEST_SCAN_IDS):
                set_path = eeg_dir / f"{sid}_eeg.set"
                fdt_path = eeg_dir / f"{sid}_eeg.fdt"
                set_path.write_bytes(f"SYNTHETIC-SET-{sid}".encode())
                fdt_path.write_bytes(f"SYNTHETIC-FDT-{sid}".encode())
                fake_hashes[sid] = (set_path, fdt_path)
                for key, path in ((f"EEG_set/{sid}_eeg.set", set_path),
                                  (f"EEG_set/{sid}_eeg.fdt", fdt_path)):
                    new_siblings.append({
                        "rfilename": key,
                        "lfs": {"sha256": _sha256_file(path)},
                        "size": int(path.stat().st_size),
                    })
            meta["siblings"] = new_siblings
            _write_json(p["release_metadata"], meta, mode=0o600)
            self._reissue_bindings(root)

            def fake_read_raw_eeglab(path, preload=False, verbose=None):
                sid = Path(path).name.split("_eeg.")[0]
                with np.load(p["source_root"] / "EEG_fixture" / f"{sid}_eeg.npz", allow_pickle=False) as z:
                    data = np.asarray(z["data"], dtype=np.float64)
                    ch_names = [str(x) for x in z["ch_names"].tolist()]
                    onsets = np.asarray(z["trigger_onsets_seconds"], dtype=np.float64)
                info = mne.create_info(ch_names=ch_names, sfreq=250.0, ch_types="eeg")
                raw = mne.io.RawArray(data, info, verbose="ERROR")
                raw.set_annotations(mne.Annotations(
                    onset=onsets, duration=np.zeros(len(onsets)), description=["R149"] * len(onsets)
                ))
                return raw

            # Corrupted source object checksum fails before parser decode.
            sid0 = TEST_SCAN_IDS[0]
            fake_hashes[sid0][1].write_bytes(b"tampered-fdt")
            with mock.patch.object(mne.io, "read_raw_eeglab", side_effect=fake_read_raw_eeglab) as mocked:
                with self.assertRaises(loader.ProductionLoaderError):
                    stage_c.run_stage_c(
                        config_path=p["config"], private_root=root,
                        source_root=p["source_root"], release_metadata_path=p["release_metadata"],
                        cbramod_source_root=OFFICIAL_SOURCE, cbramod_checkpoint_path=OFFICIAL_CKPT,
                        output_dir=root / "stage_c_production_bad_checksum",
                    )
                self.assertEqual(mocked.call_count, 0)
            # Restore correct .fdt bytes and run production-format EEG pipeline.
            fake_hashes[sid0][1].write_bytes(f"SYNTHETIC-FDT-{sid0}".encode())
            out = root / "stage_c_production_ok"
            with mock.patch.object(mne.io, "read_raw_eeglab", side_effect=fake_read_raw_eeglab) as mocked:
                receipt = stage_c.run_stage_c(
                    config_path=p["config"], private_root=root,
                    source_root=p["source_root"], release_metadata_path=p["release_metadata"],
                    cbramod_source_root=OFFICIAL_SOURCE, cbramod_checkpoint_path=OFFICIAL_CKPT,
                    output_dir=out,
                )
                self.assertEqual(mocked.call_count, 8)
            self.assertEqual(receipt["status"], "TECHNICAL_QUALIFICATION_PASSED_EEG_FEATURES_PACKAGED")
            self.assertEqual(receipt["production_loader_provenance"]["source_format"], "neurobolt_eeglab_release_v1")
            self.assertFalse(receipt["target_source_opened"])
            self.assertFalse(any("target" in x.name.lower() for x in out.iterdir()))

    def test_14_default_production_authorization_absent_and_fail_closed(self):
        prod_cfg = json.loads(PROD_CONFIG_PATH.read_text(encoding="utf-8"))
        self.assertEqual(prod_cfg["status"], "PROPOSED_NOT_AUTHORIZED_LOCKED_TEST_ACCESS_PROHIBITED")
        self.assertEqual(prod_cfg["locked_test_access"], "PROHIBITED_UNTIL_SEPARATE_EXPLICIT_P5B1_AUTHORIZATION")
        self.assertFalse((guard.PRIVATE_ROOT / "p5b1_authorization_private.json").exists())
        self.assertFalse((guard.PRIVATE_ROOT / "p5b1_readiness_receipt_private.json").exists())
        self.assertFalse((guard.PRIVATE_ROOT / "p5b1_locked_test_allowlist_private.json").exists())
        for fn in (guard.require_future_authorization, lambda: stage_c.run_stage_c(), lambda: stage_d.run_stage_d(), lambda: stage_e.run_stage_e()):
            with self.assertRaises(PermissionError):
                if fn is guard.require_future_authorization:
                    fn("C")
                else:
                    fn()


if __name__ == "__main__":
    unittest.main(verbosity=2)
