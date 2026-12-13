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
"""F0.2 receipt binding worktree code, authorized manifests, features and weights."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

from pilot.audit import core

SCOPE = "f02-labram-feature-replay"
AUTHORIZATION = "user-authorized-F0.2-A6000-feature-parity; train-dev-only; no-test-access"
REQUIRED_EVIDENCE = ("unit_tests", "official_revision", "checkpoint_sha256", "scope")
SOURCE_FILES = (
    "pilot/stage_d/f02_labram_replay.py",
    "pilot/stage_d/test_f02_labram_replay.py",
    "pilot/stage_d/test_stage_d.py",
    "pilot/stage_d/job.sbatch",
    "pilot/stage_d/f02_labram_replay.sbatch",
    "pilot/stage_d/tokens.py",
    "pilot/stage_c/audit.py",
    "pilot/stage_c/features.py",
    "pilot/extract.py",
    "pilot/protocol.py",
    "pilot/audit/f02_contract.py",
    "pilot/audit/test_f02_contract.py",
    "pilot/audit/prepare_f02_receipt.py",
    "pilot/audit/labram_parity.py",
    "pilot/p0/config.json",
    "pilot/p0/guard.py",
    "pilot/p0/metrics.py",
    "pilot/p0/run_baselines.py",
    "pilot/p0/verify_results.py",
)
DATA_FILES = (
    ".work/data/neurobolt-release.json",
    ".work/runs/neurobolt-round2/split.json",
    ".work/runs/primary-cohort-p0/manifest.json",
    ".work/runs/primary-cohort-p0/feature-verification.json",
    ".work/runs/stage-d-v1/upstream-extraction.json",
    ".work/env/local.sh",
    ".work/env/package-versions.txt",
)


def _relative_inside(path: Path, root: Path) -> str:
    resolved = path.resolve()
    base = root.resolve()
    try:
        return resolved.relative_to(base).as_posix()
    except ValueError as exc:
        raise ValueError("F0.2 source, data, model and checkpoint must be inside the authorized project root") from exc


def f02_inputs(data_root: Path, source_root: Path, official_root: Path,
               checkpoint: Path) -> list[str]:
    data_root = data_root.resolve()
    source_root = source_root.resolve()
    official_root = official_root.resolve()
    checkpoint = checkpoint.resolve()
    source_prefix = _relative_inside(source_root, data_root)
    paths = [f"{source_prefix}/{name}" for name in SOURCE_FILES]
    paths.extend(DATA_FILES)
    paths.append(_relative_inside(checkpoint, data_root))
    model_prefix = _relative_inside(official_root, data_root)
    model_files = subprocess.check_output(
        ["git", "-C", str(official_root), "ls-files", "-z"], text=False
    ).decode().split("\0")
    paths.extend(
        f"{model_prefix}/{name}" for name in model_files
        if name and (name == "README.md" or name == "requirements.txt" or name.endswith(".py"))
    )
    stage_manifest = json.loads((data_root / ".work/runs/stage-d-v1/upstream-extraction.json").read_text())
    allowed_feature_paths = [
        f".work/runs/stage-d-v1/upstream/{scan}-pooled.npz"
        for scan in sorted(stage_manifest.get("runs", {}))
    ]
    paths.extend(allowed_feature_paths)
    return sorted(set(paths))


def verify_official_source(official_root: Path, expected_revision: str) -> dict:
    remote = subprocess.check_output(
        ["git", "-C", str(official_root), "remote", "get-url", "origin"], text=True
    ).strip()
    revision = subprocess.check_output(
        ["git", "-C", str(official_root), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(official_root), "status", "--porcelain"], text=True
    ).strip()
    if "935963004/LaBraM" not in remote or revision != expected_revision or dirty:
        raise RuntimeError("F0.2 requires the pristine pinned official LaBraM checkout")
    return {"remote": remote, "revision": revision, "clean": True}


def require_f02_receipt(*, data_root: Path, source_root: Path,
                        official_root: Path | None = None, checkpoint: Path | None = None) -> dict:
    data_root = data_root.resolve()
    official_root = (official_root or data_root / "LaBraM").resolve()
    if checkpoint is None:
        checkpoint = official_root / "checkpoints/labram-base.pth"
    checkpoint = checkpoint.resolve()
    verify_official_source(official_root, "c431221e6cfd23dbfa9950e0180682fb322b0548")
    paths = f02_inputs(data_root, source_root, official_root, checkpoint)
    # core supports alternate roots; this worktree is nested under the data root.
    core.ROOT = data_root
    return core.require_receipt(
        SCOPE, paths, expected_authorization=AUTHORIZATION,
        required_evidence=list(REQUIRED_EVIDENCE), root=data_root,
    )
