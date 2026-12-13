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
"""Run scoped F0.2 checks and mint a dual-worktree/private-data receipt."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
import sys

from pilot.audit import core
from pilot.audit.f02_contract import AUTHORIZATION, SCOPE, f02_inputs, verify_official_source
from pilot.audit.labram_parity import EXPECTED_CHECKPOINT, OFFICIAL_REVISION


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audit_commands(source_root: Path, data_root: Path, python: str):
    """Return only F0.2 dependencies; the broader F0 runner needs a different checkout layout."""
    stage_pythonpath = os.pathsep.join((str(source_root / "pilot/stage_c"),
                                        str(source_root / "pilot/stage_d"),
                                        str(source_root), str(source_root / "pilot")))
    audit_pythonpath = os.pathsep.join((str(source_root / "pilot/audit"), str(source_root)))
    p0_pythonpath = os.pathsep.join((str(data_root / "CBraMod"), str(source_root / "pilot/p0"),
                                     str(source_root / "pilot/cbramod"), str(source_root / "pilot/icme"),
                                     str(source_root / "pilot/stage_c"), str(source_root / "pilot/stage_d"),
                                     str(source_root / "pilot"), str(source_root)))
    return [
        ([python, "-m", "unittest", "discover", "-s", "pilot/audit", "-p", "test_f02_contract.py", "-v"], audit_pythonpath),
        ([python, "-m", "unittest", "discover", "-s", "pilot/audit", "-p", "test_labram_parity.py", "-v"], audit_pythonpath),
        ([python, "-m", "unittest", "discover", "-s", "pilot/stage_d", "-p", "test_*.py", "-v"], stage_pythonpath),
        ([python, "-m", "unittest", "discover", "-s", "pilot/p0", "-p", "test_*.py", "-v"], p0_pythonpath),
        ([python, "-m", "compileall", "-q", "pilot/audit", "pilot/stage_d", "pilot/stage_c",
          "pilot/extract.py", "pilot/protocol.py"], stage_pythonpath),
        (["bash", "-n", "pilot/stage_d/job.sbatch", "pilot/stage_d/f02_labram_replay.sbatch"], stage_pythonpath),
    ]


def main() -> int:
    data_root = Path(os.environ["EEGFMRI_DATA_ROOT"]).resolve()
    source_root = Path(__file__).resolve().parents[2]
    if Path.cwd().resolve() != data_root:
        raise RuntimeError("F0.2 preflight must run from the project data root")
    official_root = data_root / "LaBraM"
    checkpoint = (official_root / "checkpoints/labram-base.pth").resolve()
    if data_root not in checkpoint.parents:
        raise RuntimeError("F0.2 checkpoint must be under approved project storage")
    source_identity = verify_official_source(official_root, OFFICIAL_REVISION)
    checkpoint_sha = sha256(checkpoint)
    if checkpoint_sha != EXPECTED_CHECKPOINT:
        raise RuntimeError("F0.2 checkpoint checksum does not match the pinned generic LaBraM checkpoint")

    paths = f02_inputs(data_root, source_root, official_root, checkpoint)
    before = core.hash_inputs(paths, root=data_root)
    audit_dir = data_root / ".work/audit"
    audit_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(audit_dir, 0o700)
    log = audit_dir / "f02-preflight.log"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPYCACHEPREFIX"] = str(data_root / ".work/tmp/f02-pycache")
    commands = audit_commands(source_root, data_root, sys.executable)
    return_code = 0
    with log.open("wb") as stream:
        for command, pythonpath in commands:
            stream.write(("\n$ " + " ".join(command) + "\n").encode())
            result = subprocess.run(command, cwd=source_root, env={**env, "PYTHONPATH": pythonpath},
                                    stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode:
                return_code = result.returncode
                break
    after = core.hash_inputs(paths, root=data_root)
    evidence = {
        "unit_tests": "passed" if return_code == 0 else "failed",
        "official_revision": source_identity["revision"],
        "official_remote": source_identity["remote"],
        "checkpoint_sha256": checkpoint_sha,
        "readme_sha256": sha256(official_root / "README.md"),
        "scan_scope": "12 training participants/15 scans plus 5 development participants/6 scans; five test participants locked",
        "scope": "train/dev EEG features only; no development BOLD values or test signals",
    }
    core.ROOT = data_root
    receipt_path = core.write_receipt(
        SCOPE, paths, ["prepare_f02_receipt.py", "scoped-audit-suite"], log,
        return_code, evidence, before=before, authorization=AUTHORIZATION, root=data_root,
    )
    print(f"F0.2 receipt={receipt_path.relative_to(data_root)} status={'PASS' if return_code == 0 and before == after else 'FAIL'}")
    return return_code if before == after else 3


if __name__ == "__main__":
    raise SystemExit(main())
