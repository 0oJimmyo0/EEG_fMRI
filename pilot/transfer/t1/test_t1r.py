"""T1-R regressions: authorization, strict coverage, archives and replay."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from archive import mark_fold_verified, verify_resume, write_fold_archive
from core import Scan, relative_improvement, require_exact_endpoint, screening_relative_improvement, validate_scan_contract
from data import (_safe_path, sha256_file, validate_frame_trigger_order,
                  validate_roi_order_digest, verify_sha256)
from verify_archive import replay_fold
from profile_resources import _json_safe, resolve_project_roots
from execute_real import (dependency_identity, main as execute_real_main,
                          register_allocation, source_digest, validate_execution_gate)


class ContractTests(unittest.TestCase):
    def test_profile_payload_is_json_safe_for_numpy_scalars(self):
        payload = {"chosen": [np.int64(3), np.float64(0.125)],
                   "array": np.asarray([np.int64(2), np.int64(4)])}
        serialized = json.dumps(_json_safe(payload), allow_nan=False)
        self.assertEqual(json.loads(serialized), {"chosen": [3, 0.125], "array": [2, 4]})

    def test_contiguous_frame_labels_may_have_nonzero_source_offset(self):
        frames = np.arange(8, 575, dtype=np.int64)
        triggers = np.arange(567, dtype=np.int64) * 420 + 3360
        self.assertTrue(validate_frame_trigger_order(frames, triggers))
        self.assertFalse(validate_frame_trigger_order(
            frames + np.r_[np.zeros(100, dtype=np.int64), np.ones(467, dtype=np.int64)], triggers))
        self.assertFalse(validate_frame_trigger_order(
            frames, triggers + np.r_[np.zeros(20, dtype=np.int64), 3 * np.ones(547, dtype=np.int64)]))

    def test_screen_uses_ratio_of_macro_nmse_not_mean_individual_ratios(self):
        # One participant's tiny reference error can make the average of
        # participant ratios large while the ratio of macro scores is small.
        ref = np.array([0.01, 1.0])
        cand = np.array([0.0, 0.99])
        descriptive = np.mean((ref - cand) / ref)
        macro = screening_relative_improvement(ref.mean(), cand.mean())
        self.assertGreater(descriptive, 0.49)
        self.assertAlmostEqual(macro, 0.019801980198019802)
        self.assertNotAlmostEqual(macro, descriptive)
        with self.assertRaises(ValueError):
            screening_relative_improvement(0.0, 1.0)
        with self.assertRaises(ValueError):
            relative_improvement(float("nan"), 1.0)

    def test_exact_endpoint_rejects_missing_duplicate_or_wrong_cohort(self):
        people = [f"p{i:02d}" for i in range(12)]
        scans = [f"{p}-scan1" for p in people[:9]] + [f"{p}-scan1" for p in people[9:]]
        # Adapt synthetic IDs to the scan parser used by endpoint checks.
        scans = [s.replace("p", "sub") for s in scans]
        people = [s.split("-", 1)[0] for s in scans]
        # Three participants have a second scan: exactly 15 scan rows.
        scans += [f"{p}-scan2" for p in people[:3]]
        metrics = {"roi_mse": np.ones(64)}
        rows = [(s, s.split("-", 1)[0], metrics) for s in scans]
        require_exact_endpoint(rows, scans, people)
        with self.assertRaises(ValueError):
            require_exact_endpoint(rows[:-1], scans, people)
        with self.assertRaises(ValueError):
            require_exact_endpoint(rows + [rows[0]], scans, people)

    def test_path_traversal_and_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            allowed = root / "allowed"
            allowed.mkdir()
            (allowed / "ok.bin").write_bytes(b"ok")
            self.assertEqual(_safe_path(root, "allowed/ok.bin", allowed), (allowed / "ok.bin").resolve())
            with self.assertRaises(PermissionError):
                _safe_path(root, "allowed/../outside", allowed)
            outside = root / "elsewhere"
            outside.mkdir()
            (outside / "secret").write_bytes(b"x")
            try:
                (allowed / "link").symlink_to(outside / "secret")
            except OSError:
                self.skipTest("symlinks unavailable on this filesystem")
            with self.assertRaises(PermissionError):
                _safe_path(root, "allowed/link", allowed)

    def test_checksum_and_roi_order_mismatch_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.bin"
            path.write_bytes(b"expected-cache-content")
            digest = sha256_file(path)
            self.assertEqual(verify_sha256(path, digest), digest)
            with self.assertRaises(ValueError):
                verify_sha256(path, "0" * 64)
        order = [f"roi-{i:02d}" for i in range(64)]
        import hashlib
        expected = hashlib.sha256(json.dumps(order, separators=(",", ":"),
                                    ensure_ascii=False).encode()).hexdigest()
        self.assertTrue(validate_roi_order_digest(order, expected))
        with self.assertRaises(ValueError):
            validate_roi_order_digest(order[::-1], expected)

    def test_unauthorized_role_rejected_before_signal_array_access(self):
        class UnauthorizedScan:
            scan_id = "sub99-scan1"
            participant = "sub99"
            role = "dev"

            @property
            def target(self):
                raise AssertionError("unauthorized target array was accessed")

        with self.assertRaises(PermissionError):
            validate_scan_contract([UnauthorizedScan()])

    def test_training_loader_rejects_role_before_any_npz_decode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            worktree = root / ".work" / "isolated"
            worktree.mkdir(parents=True)
            out = Path(tmp) / "manifest.json"
            with mock.patch("data._role_preflight", side_effect=PermissionError("dev role denied")), \
                    mock.patch("data.np.load", side_effect=AssertionError("array decode attempted")):
                with self.assertRaises(PermissionError):
                    from data import load_training_scans
                    load_training_scans(root, worktree, out)

    def test_profile_root_resolution_matches_isolated_worktree_layout(self):
        script = Path(__file__).resolve().parent / "profile_resources.py"
        root, worktree = resolve_project_roots(script)
        self.assertEqual(root.name, "eeg-fmri")
        self.assertEqual(worktree.name, "t0-transfer")
        self.assertEqual(worktree.parent, root / ".work")

    def test_execution_dependency_fingerprint_matches_pinned_local_environment(self):
        root, _ = resolve_project_roots(Path(__file__).resolve())
        identity = dependency_identity(root, {
            "T1_HIMALAYA_SOURCE": str(root / ".work/upstream/himalaya")})
        self.assertEqual(identity["python"], "3.11.5")
        self.assertEqual(identity["himalaya_commit"], "8d7a5218081c611ca56687f5d9e466845005744e")
        self.assertTrue(identity["himalaya_clean"])
        self.assertEqual(identity["numerical_threads"], 1)
        self.assertEqual(len(identity["sha256"]), 64)

    def test_scientific_execution_fails_closed_without_t1e_go_and_authorization(self):
        env = {"SLURM_CPUS_PER_TASK": "16", "CUDA_VISIBLE_DEVICES": "",
               "SLURM_JOB_GPUS": "", "SLURM_JOB_START_TIME": "1000",
               "SLURM_JOB_END_TIME": "8200",
               "SLURM_MEM_PER_NODE": "32768", "SLURM_JOB_ID": "1"}
        receipt = {
            "schema": "eeg-fmri.transfer.t1-readiness.v1",
            "t1e_decision": "NO-GO",
            "implementation_identity": {
                "config_sha256": "c", "source_sha256": "s", "dependency_sha256": "d",
            },
        }
        authorization = {
            "schema": "eeg-fmri.transfer.t1-authorization.v1",
            "scope": "T1-E", "status": "authorized",
            "dataset_role": "training only",
            "output_namespace": ".work/runs/t1-transfer/t1e-output",
            "config_sha256": "c", "source_sha256": "s", "dependency_sha256": "d",
            "max_cpus_per_task": 16, "max_wall_seconds": 7200,
            "min_memory_mib": 32768, "max_cpu_hours": 128.0, "gpu_allowed": False,
        }
        # 1. NO-GO receipt rejection
        with self.assertRaises(PermissionError):
            validate_execution_gate(receipt, authorization, config_sha256="c",
                                    source_sha256="s", dependency_sha256="d", environment=env)
        receipt["t1e_decision"] = "GO"
        # 2. Missing/unauthorized authorization rejection
        with self.assertRaises(PermissionError):
            validate_execution_gate(receipt, {**authorization, "status": "missing"},
                                    config_sha256="c", source_sha256="s", dependency_sha256="d",
                                    environment=env)
        # 3. Stale config/source rejection
        with self.assertRaises(PermissionError):
            validate_execution_gate(receipt, authorization, config_sha256="stale",
                                    source_sha256="s", dependency_sha256="d", environment=env)
        with self.assertRaises(PermissionError):
            validate_execution_gate(receipt, authorization, config_sha256="c",
                                    source_sha256="stale", dependency_sha256="d", environment=env)
        # 4. Dependency mismatch rejection
        with self.assertRaises(PermissionError):
            validate_execution_gate(receipt, authorization, config_sha256="c",
                                    source_sha256="s", dependency_sha256="changed", environment=env)
        # 5. Unauthorized role rejection
        with self.assertRaises(PermissionError):
            validate_execution_gate(receipt, authorization, config_sha256="c",
                                    source_sha256="s", dependency_sha256="d", environment=env,
                                    config_role="dev")
        # 6. Incorrect output namespace rejection
        with self.assertRaises(PermissionError):
            validate_execution_gate(receipt, authorization, config_sha256="c",
                                    source_sha256="s", dependency_sha256="d", environment=env,
                                    output_namespace=".work/runs/t1-transfer/wrong")
        # 7. Invalid resource allocation rejection (CPUs, wall time, memory, GPU)
        with self.assertRaises(PermissionError):
            validate_execution_gate(receipt, authorization, config_sha256="c",
                                    source_sha256="s", dependency_sha256="d",
                                    environment={**env, "SLURM_CPUS_PER_TASK": "32"})
        with self.assertRaises(PermissionError):
            validate_execution_gate(receipt, authorization, config_sha256="c",
                                    source_sha256="s", dependency_sha256="d",
                                    environment={**env, "SLURM_JOB_END_TIME": "20000"})
        with self.assertRaises(PermissionError):
            validate_execution_gate(receipt, authorization, config_sha256="c",
                                    source_sha256="s", dependency_sha256="d",
                                    environment={**env, "SLURM_MEM_PER_NODE": "4096"})
        with self.assertRaises(PermissionError):
            validate_execution_gate(receipt, authorization, config_sha256="c",
                                    source_sha256="s", dependency_sha256="d",
                                    environment={**env, "CUDA_VISIBLE_DEVICES": "0"})
        # 8. Valid receipt + authorization passes
        validate_execution_gate(receipt, authorization, config_sha256="c",
                                source_sha256="s", dependency_sha256="d", environment=env)

    def test_execute_real_dry_run_with_published_receipt_structure(self):
        t1_dir = Path(__file__).resolve().parent
        root, worktree = resolve_project_roots(t1_dir / "profile_resources.py")
        config_path = worktree / "pilot/transfer/TRANSFER_T1_CONFIG.json"
        import hashlib
        config_sha = hashlib.sha256(config_path.read_bytes()).hexdigest()
        src_sha = source_digest(t1_dir)
        dep = dependency_identity(root, {"T1_HIMALAYA_SOURCE": str(root / ".work/upstream/himalaya")})
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            readiness_path = tmp_path / "readiness.json"
            auth_path = tmp_path / "auth.json"
            readiness_path.write_text(json.dumps({
                "schema": "eeg-fmri.transfer.t1-readiness.v1",
                "t1e_decision": "GO",
                "implementation_identity": {
                    "config_sha256": config_sha,
                    "source_sha256": src_sha,
                    "dependency_sha256": dep["sha256"],
                },
            }))
            auth_path.write_text(json.dumps({
                "schema": "eeg-fmri.transfer.t1-authorization.v1",
                "scope": "T1-E", "status": "authorized",
                "dataset_role": "training only",
                "output_namespace": ".work/runs/t1-transfer/t1e-output",
                "config_sha256": config_sha,
                "source_sha256": src_sha,
                "dependency_sha256": dep["sha256"],
                "max_cpus_per_task": 16, "max_wall_seconds": 7200,
                "min_memory_mib": 32768, "max_cpu_hours": 128.0, "gpu_allowed": False,
            }))
            env_patch = {
                "T1_HIMALAYA_SOURCE": str(root / ".work/upstream/himalaya"),
                "SLURM_CPUS_PER_TASK": "16", "CUDA_VISIBLE_DEVICES": "",
                "SLURM_JOB_GPUS": "", "SLURM_JOB_START_TIME": "1000",
                "SLURM_JOB_END_TIME": "8200", "SLURM_MEM_PER_NODE": "32768",
                "SLURM_JOB_ID": "999",
            }
            with mock.patch.dict(os.environ, env_patch, clear=False):
                rc = execute_real_main([
                    "--authorization", str(auth_path),
                    "--readiness", str(readiness_path),
                    "--config", str(config_path),
                    "--root", str(root),
                    "--worktree", str(worktree),
                    "--output", str(root / ".work/runs/t1-transfer/t1e-output"),
                    "--dry-run",
                ])
            self.assertEqual(rc, 0)

    def test_cumulative_slurm_allocation_cap_includes_failed_allocations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = {"SLURM_CPUS_PER_TASK": "16", "SLURM_JOB_START_TIME": "1000",
                   "SLURM_JOB_END_TIME": "8200", "SLURM_JOB_ID": "job-a"}
            first = register_allocation(root, job, limit_cpu_hours=40.0)
            allocation_id = "job-a:restart-0"
            self.assertEqual(first["jobs"][allocation_id]["allocated_cpu_hours"], 32.0)
            # Re-entry within one attempt is idempotent; a requeued attempt is charged again.
            self.assertEqual(register_allocation(root, job, limit_cpu_hours=40.0)["jobs"].keys(), {allocation_id})
            with self.assertRaises(PermissionError):
                register_allocation(root, {**job, "SLURM_RESTART_COUNT": "1"}, limit_cpu_hours=40.0)
            with self.assertRaises(PermissionError):
                register_allocation(root, {**job, "SLURM_JOB_ID": "job-b"}, limit_cpu_hours=40.0)


class ArchiveReplayTests(unittest.TestCase):
    def _record(self):
        rng = np.random.default_rng(73)
        train = {f"sub{i:02d}-scan1": rng.normal(size=(567, 64)) for i in range(1, 10)}
        target = rng.normal(size=(567, 64))
        support = np.arange(33, 534)
        joined = np.concatenate([y[support] for y in train.values()])
        return train, target, support, joined.mean(0), joined.var(0)

    def test_archive_atomicity_independent_replay_and_resume_identity(self):
        train, target, support, mean, var = self._record()
        identity = {"code": "c" * 64, "config": "f" * 64, "cache": "a" * 64}
        scan = "sub10-scan1"
        record = {"scan_id": scan, "participant": "sub10", "family": "F1_band_power",
                  "cutoff_hz": 0.0, "pathway": "direct", "prediction": target.copy(),
                  "target": target, "indices": np.arange(567), "train_mean": mean,
                  "train_variance": var, "alpha": 0.1, "gamma": None}
        with tempfile.TemporaryDirectory() as tmp:
            meta = write_fold_archive(Path(tmp), 1, [record], identity=identity,
                                      expected_scan_ids=[scan], roi_order=[f"r{i}" for i in range(64)],
                                      training_targets=train,
                                      candidate_score_curves=[{
                                          "family": "F1_band_power", "cutoff_hz": 0.0,
                                          "inner_selection": {"0.1": 0.1,
                                                              "selected_inner_nmse": 0.1}}])
            with self.assertRaises(ValueError):
                verify_resume(Path(tmp), identity, 1)  # not verified until replay passes
            endpoints = [(scan, "F1_band_power", 0.0, "direct")]
            replay = replay_fold(Path(tmp), 1, identity, {scan}, [f"r{i}" for i in range(64)],
                                 allow_unverified=True)
            with self.assertRaises(ValueError):
                mark_fold_verified(Path(tmp), 1, identity, [scan], endpoints, replay_rows=[])
            mark_fold_verified(Path(tmp), 1, identity, [scan], endpoints, replay_rows=replay)
            replay = replay_fold(Path(tmp), 1, identity, {scan}, [f"r{i}" for i in range(64)])
            self.assertEqual(len(replay), 1)
            self.assertLess(replay[0]["metrics"]["mse"], 1e-20)
            self.assertEqual(replay[0]["metrics"]["roi_mse"].shape, (64,))
            self.assertEqual(verify_resume(Path(tmp), identity, 1)["status"], "verified_complete")
            with self.assertRaises(ValueError):
                verify_resume(Path(tmp), {**identity, "config": "0" * 64}, 1)

    def test_incomplete_prediction_archive_cannot_be_marked_complete(self):
        train, target, support, mean, var = self._record()
        identity = {"code": "c", "config": "f", "cache": "a"}
        scan = "sub10-scan1"
        record = {"scan_id": scan, "participant": "sub10", "family": "F1",
                  "cutoff_hz": 0.0, "pathway": "direct", "prediction": target,
                  "target": target, "indices": np.arange(567), "train_mean": mean,
                  "train_variance": var, "alpha": 0.1, "gamma": None}
        with tempfile.TemporaryDirectory() as tmp:
            write_fold_archive(Path(tmp), 1, [record], identity=identity,
                               expected_scan_ids=[scan], roi_order=[f"r{i}" for i in range(64)],
                               training_targets=train)
            with self.assertRaises(ValueError):
                mark_fold_verified(Path(tmp), 1, identity, [scan], [(scan, "F1", 0.0, "direct"),
                                                                        (scan, "F1", 0.0, "shift")],
                                   replay_rows=[])

    def test_archive_output_cap_fails_before_serialization(self):
        train, target, support, mean, var = self._record()
        scan = "sub10-scan1"
        record = {"scan_id": scan, "participant": "sub10", "family": "F1",
                  "cutoff_hz": 0.0, "pathway": "direct", "prediction": target,
                  "target": target, "indices": np.arange(567), "train_mean": mean,
                  "train_variance": var, "alpha": 0.1, "gamma": None}
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(OSError):
                write_fold_archive(Path(tmp), 1, [record], identity={"code": "x"},
                                   expected_scan_ids=[scan], roi_order=[f"r{i}" for i in range(64)],
                                   training_targets=train, max_total_bytes=1024)
            self.assertFalse((Path(tmp) / "fold-01.npz").exists())


if __name__ == "__main__":
    unittest.main()
