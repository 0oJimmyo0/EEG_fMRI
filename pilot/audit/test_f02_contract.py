Lmod has detected the following error: Unable to load module because of error
when evaluating modulefile:
     /panfs/accrepfs.vampire/accre/software/custom/StdEnvACCRE/2023.lua:
[string "add_property( "lmod", "sticky")..."]:35: attempt to call a nil value
(global 'check_vm')
     Please check the modulefile and especially if there is a line number
specified in the above message 
While processing the following module(s):
    Module fullname   Module Filename
    ---------------   ---------------
    StdEnvACCRE/2023  /panfs/accrepfs.vampire/accre/software/custom/StdEnvACCRE/2023.lua
"""Synthetic F0.2 receipt tests; no private manifests or model files are read."""
import subprocess
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pilot.audit import core
from pilot.audit.f02_contract import (
    AUTHORIZATION,
    SCOPE,
    _relative_inside,
    f02_inputs,
    require_f02_receipt,
    verify_official_source,
)


class F02ContractTests(unittest.TestCase):
    def test_preflight_runs_scoped_f02_checks_and_uses_existing_official_cbramod(self):
        from pilot.audit.prepare_f02_receipt import audit_commands
        commands = audit_commands(Path("/source"), Path("/data"), "python")
        flat = [" ".join(command) for command, _ in commands]
        self.assertTrue(any("test_f02_contract.py" in command for command in flat))
        self.assertTrue(any("test_labram_parity.py" in command for command in flat))
        p0 = next(env for command, env in commands if "pilot/p0" in " ".join(command))
        self.assertEqual(p0.split(os.pathsep)[0], "/data/CBraMod")
        self.assertIn("/source/pilot/cbramod", p0)
        self.assertIn("/source/pilot/icme", p0)
        self.assertIn("/source/pilot/stage_c", p0)
        self.assertNotIn(".work/upstream/CBraMod", p0)

    def test_input_manifest_binds_worktree_data_features_and_official_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / ".work/f0-2"
            official = root / "LaBraM"
            checkpoint = root / ".work/checkpoint.pth"
            for name in (".work/data/neurobolt-release.json", ".work/runs/neurobolt-round2/split.json",
                         ".work/runs/primary-cohort-p0/manifest.json",
                         ".work/runs/primary-cohort-p0/feature-verification.json",
                         ".work/runs/stage-d-v1/upstream-extraction.json",
                         ".work/env/local.sh", ".work/env/package-versions.txt"):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("{}")
            manifest = root / ".work/runs/stage-d-v1/upstream-extraction.json"
            manifest.write_text(json.dumps({"runs": {"train-scan": {}, "dev-scan": {}}}))
            for name in __import__("pilot.audit.f02_contract", fromlist=["SOURCE_FILES"]).SOURCE_FILES:
                path = source / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("source")
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            checkpoint.write_bytes(b"checkpoint")
            official.mkdir()
            subprocess.run(["git", "init", str(official)], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(official), "config", "user.email", "audit@example.invalid"], check=True)
            subprocess.run(["git", "-C", str(official), "config", "user.name", "Audit Test"], check=True)
            for name in ("README.md", "requirements.txt", "model.py"):
                (official / name).write_text(name)
            subprocess.run(["git", "-C", str(official), "add", "."], check=True)
            subprocess.run(["git", "-C", str(official), "commit", "-m", "fixture"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(official), "remote", "add", "origin",
                            "https://github.com/935963004/LaBraM.git"], check=True)
            paths = f02_inputs(root, source, official, checkpoint)
            self.assertIn(".work/f0-2/pilot/stage_d/f02_labram_replay.py", paths)
            self.assertIn(".work/runs/stage-d-v1/upstream/train-scan-pooled.npz", paths)
            self.assertIn("LaBraM/model.py", paths)
            self.assertNotIn("LaBraM/.git/config", paths)
            verify_official_source(official, subprocess.check_output(
                ["git", "-C", str(official), "rev-parse", "HEAD"], text=True).strip())

    def test_paths_outside_project_root_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp, tempfile.TemporaryDirectory() as outside:
            with self.assertRaisesRegex(ValueError, "inside the authorized project root"):
                _relative_inside(Path(outside), Path(temp))

    def test_missing_and_stale_receipts_fail_closed(self):
        previous_root = core.ROOT
        self.addCleanup(setattr, core, "ROOT", previous_root)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            core.ROOT = root
            source = root / "source.py"
            source.write_text("first")
            log = root / ".work/audit/test.log"
            log.parent.mkdir(parents=True)
            log.write_text("synthetic test evidence\n")
            with patch("pilot.audit.f02_contract.verify_official_source"), \
                 patch("pilot.audit.f02_contract.f02_inputs", return_value=["source.py"]):
                with self.assertRaisesRegex(RuntimeError, "receipt missing"):
                    require_f02_receipt(data_root=root, source_root=root,
                                        official_root=root / "LaBraM", checkpoint=root / "checkpoint.pth")
                before = core.hash_inputs(["source.py"], root=root)
                core.write_receipt(
                    SCOPE, ["source.py"], ["synthetic-test"], log, 0,
                    {"unit_tests": "pass", "official_revision": "pinned", "checkpoint_sha256": "sha", "scope": "train-dev-only"},
                    before=before, authorization=AUTHORIZATION, root=root,
                )
                require_f02_receipt(data_root=root, source_root=root,
                                    official_root=root / "LaBraM", checkpoint=root / "checkpoint.pth")
                source.write_text("changed dependency")
                with self.assertRaisesRegex(RuntimeError, "stale code/config/dependency"):
                    require_f02_receipt(data_root=root, source_root=root,
                                        official_root=root / "LaBraM", checkpoint=root / "checkpoint.pth")


if __name__ == "__main__":
    unittest.main(verbosity=2)
