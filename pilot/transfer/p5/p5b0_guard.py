"""P5-B0 stage-specific role guard, hashing helpers and fail-closed future guard.

This module does not modify any historical guard.  Stage A/B are training-only
and reject non-train roles.  Future stages C/D/E require a valid P5-B1
authorization, readiness receipt and exact private locked-test allowlist; all
are absent during P5-B0 so production calls fail closed.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

P5_DIR = Path(__file__).resolve().parent
WORKTREE = P5_DIR.parents[2]
ROOT = P5_DIR.parents[4]
T1_DIR = WORKTREE / "pilot" / "transfer" / "t1"
PRIVATE_ROOT = ROOT / ".work/runs/p5b0-confirmatory"

P5B1_AUTH_SCHEMA = "p5b1-authorization-v1"
P5B1_READINESS_SCHEMA = "p5b1-readiness-receipt-v1"
P5B1_ALLOWLIST_SCHEMA = "p5b1-locked-test-allowlist-v1"
FUTURE_STAGE_CODE_FILES = (
    "p5b0_guard.py",
    "p5b0_stage_c_test_qualification.py",
    "p5b0_stage_d_prediction.py",
    "p5b0_stage_e_scoring.py",
    "p5b0_statistics.py",
)
ALLOWED_STAGES = ("C", "D", "E")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json_sha256(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return sha256_bytes(text.encode("utf-8"))


def json_read(path: Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path: Path, payload: Any, mode: int = 0o644) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.chmod(temp, mode)
    os.replace(temp, path)
    os.chmod(path, mode)


def assert_private_path(path: Path, allowed_root: Path = PRIVATE_ROOT) -> Path:
    """Resolve a path and require containment under the dedicated private root."""
    allowed = Path(allowed_root).resolve()
    candidate = Path(path).resolve()
    if not candidate.is_relative_to(allowed):
        raise PermissionError(f"path outside allowed P5 private root: {candidate}")
    return candidate


def make_private_dir(path: Path, allowed_root: Path = PRIVATE_ROOT) -> Path:
    path = Path(path)
    allowed = Path(allowed_root).resolve()
    path_resolved_parent = path.resolve()
    if not (path_resolved_parent == allowed or path_resolved_parent.is_relative_to(allowed)):
        # Directory may not exist yet; resolve its intended absolute form relative to allowed root
        if path.is_absolute():
            if not path_resolved_parent.is_relative_to(allowed):
                raise PermissionError("private directory outside allowed root")
        else:
            raise PermissionError("private directory must be absolute under allowed root")
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)
    assert_private_path(path, allowed_root)
    return path


def resolve_attempt_dir(run_id: str, allowed_root: Path = PRIVATE_ROOT) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", str(run_id)):
        raise ValueError("invalid run_id")
    root = Path(allowed_root)
    return assert_private_path(root / str(run_id), root)


def _t1_data_module():
    for text in (str(T1_DIR),):
        if text not in sys.path:
            sys.path.insert(0, text)
    import core  # type: ignore  # noqa: F401

    spec = importlib.util.spec_from_file_location("p5b0_t1_verified_data", T1_DIR / "data.py")
    if spec is None or spec.loader is None:
        raise ImportError("cannot load verified T1 training-only data module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def assert_training_only_scans(scans: Sequence[Any], manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Dedicated P5 stage guard: only 12 participants/15 training-role scans."""
    if len(scans) != 15 or len({s.scan_id for s in scans}) != 15:
        raise PermissionError("P5-B0 requires exactly 15 distinct training scans")
    people = {s.participant for s in scans}
    if len(people) != 12:
        raise PermissionError("P5-B0 requires exactly 12 training participants")
    for scan in scans:
        if getattr(scan, "role", None) != "train":
            raise PermissionError(f"P5 stage rejects non-training role {getattr(scan, 'role', None)!r}")
        if not getattr(scan, "scan_id", "") or not getattr(scan, "participant", ""):
            raise ValueError("empty scan/participant identity")
    if manifest.get("role") != "training-only":
        raise PermissionError("training manifest is not marked training-only")
    if manifest.get("scan_count") != 15 or manifest.get("participant_count") != 12:
        raise PermissionError("training manifest counts mismatch")
    flags = manifest.get("access_flags", {})
    if flags.get("development") is not False or flags.get("locked_test") is not False:
        raise PermissionError("training manifest access flags do not establish train-only access")
    records = manifest.get("records", {})
    if set(records) != {s.scan_id for s in scans}:
        raise PermissionError("training manifest records are not exact training-scan coverage")
    return {
        "training_scan_count": 15,
        "training_participant_count": 12,
        "development_access": False,
        "locked_test_access": False,
    }


def load_training_scans_guarded(
    manifest_output: Path,
    allowed_root: Path = PRIVATE_ROOT,
) -> tuple[list[Any], dict[str, Any]]:
    """Load the existing verified training role through the verified T1 loader.

    The manifest output is written only under the dedicated P5 private root.
    The verified loader validates the P0 role manifest/source/cache/feature/
    target hashes and only materializes the 15 training scans/12 participants.
    """
    output = Path(manifest_output)
    if not output.is_absolute():
        output = (ROOT / output).resolve()
    assert_private_path(output, allowed_root)
    output.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(output.parent, 0o700)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing private training manifest: {output}")
    t1_data = _t1_data_module()
    scans, manifest = t1_data.load_training_scans(ROOT, WORKTREE, output)
    guard_info = assert_training_only_scans(scans, manifest)
    return scans, {"manifest": manifest, "guard": guard_info}


def _read_future_allowlist(allowlist_path: Path, expected_sha: str) -> dict[str, Any]:
    if not allowlist_path.is_file():
        raise PermissionError("P5-B1 private locked-test allowlist missing; fail closed")
    if sha256_file(allowlist_path) != expected_sha:
        raise PermissionError("P5-B1 locked-test allowlist hash mismatch")
    data = json_read(allowlist_path)
    if not isinstance(data, dict) or data.get("schema") != P5B1_ALLOWLIST_SCHEMA:
        raise PermissionError("unexpected P5-B1 locked-test allowlist schema")
    if data.get("role") != "locked_test" or data.get("scope") != "locked-test-only":
        raise PermissionError("allowlist is not locked-test-only")
    scan_ids = data.get("scan_ids")
    if not isinstance(scan_ids, list) or len(scan_ids) != 8 or len(set(scan_ids)) != 8:
        raise PermissionError("P5-B1 allowlist must contain exactly 8 unique scans")
    if any(not isinstance(s, str) or "-scan" not in s for s in scan_ids):
        raise ValueError("malformed locked-test scan identity in allowlist")
    people = {s.split("-", 1)[0] for s in scan_ids}
    if len(people) != 5:
        raise PermissionError("P5-B1 allowlist must contain exactly 5 locked-test participants")
    if data.get("scan_count") != 8 or data.get("participant_count") != 5:
        raise PermissionError("P5-B1 allowlist counts mismatch")
    return data


def require_future_authorization(
    stage: str,
    config_path: Path | None = None,
    auth_path: Path | None = None,
    readiness_path: Path | None = None,
    allowlist_path: Path | None = None,
    private_root: Path | None = None,
) -> dict[str, Any]:
    """Fail-closed guard for synthetic-tested Stages C/D/E.

    Production defaults require three private files under PRIVATE_ROOT that do
    not exist in P5-B0.  Synthetic tests pass explicit temporary fixture paths.
    """
    if stage not in ALLOWED_STAGES:
        raise ValueError("future stage must be C, D or E")
    if config_path is None:
        config_path = P5_DIR / "P5B0_EVALUATION_CONFIG.json"
    config_path = Path(config_path)
    if not config_path.is_file():
        raise PermissionError("P5-B1 evaluation config missing; fail closed")
    config_hash = sha256_file(config_path)
    root = Path(private_root) if private_root is not None else PRIVATE_ROOT
    if auth_path is None:
        auth_path = root / "p5b1_authorization_private.json"
    if readiness_path is None:
        readiness_path = root / "p5b1_readiness_receipt_private.json"
    if allowlist_path is None:
        allowlist_path = root / "p5b1_locked_test_allowlist_private.json"
    auth_path, readiness_path, allowlist_path = Path(auth_path), Path(readiness_path), Path(allowlist_path)
    root_resolved = Path(root).resolve()
    for label, candidate in (
        ("authorization", auth_path),
        ("readiness receipt", readiness_path),
        ("locked-test allowlist", allowlist_path),
    ):
        if not Path(candidate).resolve().is_relative_to(root_resolved):
            raise PermissionError(f"P5-B1 {label} path is outside allowed private root")
    if not auth_path.is_file():
        raise PermissionError("P5-B1 authorization missing; locked-test stages fail closed")
    if not readiness_path.is_file():
        raise PermissionError("P5-B1 readiness receipt missing; locked-test stages fail closed")
    if not allowlist_path.is_file():
        raise PermissionError("P5-B1 locked-test allowlist missing; locked-test stages fail closed")
    auth = json_read(auth_path)
    readiness = json_read(readiness_path)
    if not isinstance(auth, dict) or auth.get("schema") != P5B1_AUTH_SCHEMA:
        raise PermissionError("unexpected P5-B1 authorization schema")
    if auth.get("stage") != "P5-B1" or auth.get("locked_test_access_authorized") is not True:
        raise PermissionError("P5-B1 authorization does not permit locked-test access")
    if not isinstance(auth.get("authorization_id"), str) or not auth["authorization_id"]:
        raise PermissionError("P5-B1 authorization_id missing")
    if not isinstance(auth.get("approved_stages"), list) or stage not in auth["approved_stages"]:
        raise PermissionError(f"stage {stage} not in P5-B1 authorization scope")
    if auth.get("role_scope") != "locked_test_only":
        raise PermissionError("P5-B1 authorization role scope is not locked-test-only")
    if auth.get("protocol_config_sha256") != config_hash:
        raise PermissionError("P5-B1 authorization evaluation config hash mismatch")
    if not isinstance(auth.get("training_execution_receipt_sha256"), str) or len(auth["training_execution_receipt_sha256"]) != 64:
        raise PermissionError("P5-B1 authorization missing training receipt binding")
    if not isinstance(auth.get("frozen_fit_manifest_sha256"), str) or len(auth["frozen_fit_manifest_sha256"]) != 64:
        raise PermissionError("P5-B1 authorization missing frozen fit manifest binding")
    allowlist_sha = sha256_file(allowlist_path)
    if auth.get("allowlist_sha256") != allowlist_sha:
        raise PermissionError("P5-B1 authorization allowlist hash mismatch")

    if not isinstance(readiness, dict) or readiness.get("schema") != P5B1_READINESS_SCHEMA:
        raise PermissionError("unexpected P5-B1 readiness receipt schema")
    if readiness.get("stage") != "P5-B1" or readiness.get("readiness_verdict") != "PASS":
        raise PermissionError("P5-B1 readiness receipt is not PASS")
    if readiness.get("locked_test_access_authorized") is not True:
        raise PermissionError("P5-B1 readiness does not permit locked-test access")
    if readiness.get("protocol_config_sha256") != config_hash:
        raise PermissionError("P5-B1 readiness evaluation config hash mismatch")
    if readiness.get("training_execution_receipt_sha256") != auth["training_execution_receipt_sha256"]:
        raise PermissionError("P5-B1 readiness training receipt hash mismatch")
    if readiness.get("frozen_fit_manifest_sha256") != auth["frozen_fit_manifest_sha256"]:
        raise PermissionError("P5-B1 readiness frozen fit manifest hash mismatch")
    if readiness.get("allowlist_sha256") != allowlist_sha:
        raise PermissionError("P5-B1 readiness allowlist hash mismatch")
    if readiness.get("independent_verification_verdict") != "PASS":
        raise PermissionError("P5-B1 readiness lacks PASS independent verification")
    code_hashes = readiness.get("code_sha256")
    if not isinstance(code_hashes, dict):
        raise PermissionError("P5-B1 readiness missing future code hashes")
    for name in FUTURE_STAGE_CODE_FILES:
        file_path = P5_DIR / name
        if not file_path.is_file() or code_hashes.get(name) != sha256_file(file_path):
            raise PermissionError(f"P5-B1 readiness stale/altered future-stage code: {name}")
    allowlist = _read_future_allowlist(allowlist_path, allowlist_sha)
    return {
        "config_path": config_path,
        "config_hash": config_hash,
        "authorization": auth,
        "readiness": readiness,
        "allowlist": allowlist,
        "allowlist_scan_ids": tuple(str(x) for x in allowlist["scan_ids"]),
        "authorization_path": auth_path,
        "readiness_path": readiness_path,
        "allowlist_path": allowlist_path,
    }
