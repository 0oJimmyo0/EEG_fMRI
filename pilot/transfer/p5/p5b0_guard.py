"""P5-B0-R stage-specific role guard and fail-closed future evaluation guard.

Training-only Stage A/B helpers are preserved.  The future evaluation guard now
uses P5B0R_EVALUATION_CONFIG.json, verifies actual accepted P5-B0 provenance
files/artifacts through p5b0r_provenance, binds current superseding evaluation
code hashes, checks private-root containment, reconciles allowlist derivation
with the immutable split metadata, and fails closed without authorization.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

from p5b0r_provenance import (
    ALLOWLIST_DERIVATION_SCHEMA,
    DEFAULT_EVALUATION_CONFIG_PATH,
    derive_future_locked_test_allowlist,
    evaluation_code_freeze_digest,
    read_json as _prov_read_json,
    safe_child,
    sha256_file as _prov_sha256_file,
    validate_allowlist_payload,
    verify_training_provenance,
)

P5_DIR = Path(__file__).resolve().parent
WORKTREE = P5_DIR.parents[2]
ROOT = P5_DIR.parents[4]
T1_DIR = WORKTREE / "pilot" / "transfer" / "t1"
PRIVATE_ROOT = ROOT / ".work/runs/p5b0-confirmatory"
DEFAULT_EVALUATION_CONFIG_PATH = P5_DIR / "P5B0Q_EVALUATION_CONFIG.json"

P5B1_AUTH_SCHEMA = "p5b1-authorization-v2"
P5B1_READINESS_SCHEMA = "p5b1-readiness-receipt-v2"
P5B1_ALLOWLIST_SCHEMA = "p5b1-locked-test-allowlist-v2"
SYNTHETIC_FIXTURE_STATUS = "SYNTHETIC_FIXTURE_NOT_AUTHORIZATION"
FUTURE_STAGE_CODE_FILES = (
    "p5b0_guard.py",
    "p5b0r_provenance.py",
    "p5b1_production_loader.py",
    "p5b0_stage_c_test_qualification.py",
    "p5b0_stage_d_prediction.py",
    "p5b0_stage_e_scoring.py",
    "p5b0_statistics.py",
)
ALLOWED_STAGES = ("C", "D", "E")
REQUIRED_FUTURE_FIELDS = (
    "protocol_config_sha256",
    "evaluation_code_freeze_digest",
    "training_execution_receipt_sha256",
    "private_execution_receipt_sha256",
    "frozen_fit_manifest_sha256",
    "independent_refit_report_sha256",
    "frozen_reference_variances_sha256",
    "release_metadata_sha256",
    "source_revision",
    "official_neurobolt_revision",
    "cbramod_revision",
    "cbramod_checkpoint_sha256",
    "allowlist_sha256",
)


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
    allowed = Path(allowed_root).resolve()
    candidate = Path(path).resolve()
    if not candidate.is_relative_to(allowed):
        raise PermissionError(f"path outside allowed P5 private root: {candidate}")
    return candidate


def make_private_dir(path: Path, allowed_root: Path = PRIVATE_ROOT) -> Path:
    path = Path(path)
    allowed = Path(allowed_root).resolve()
    resolved = path.resolve()
    if not resolved.is_relative_to(allowed):
        raise PermissionError("private directory outside allowed root")
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)
    assert_private_path(path, allowed_root)
    return path


def resolve_attempt_dir(run_id: str, allowed_root: Path = PRIVATE_ROOT) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", str(run_id)):
        raise ValueError("invalid run_id")
    root = Path(allowed_root)
    return assert_private_path(root / str(run_id), root)


def _contained_path(path: Path, root: Path, label: str, *, must_exist: bool = True) -> Path:
    root_resolved = Path(root).resolve()
    candidate = Path(path)
    if candidate.is_symlink():
        raise PermissionError(f"{label} path is symlinked")
    if not candidate.is_absolute():
        candidate = root_resolved / candidate
    # Reject symlink components inside the candidate path.
    try:
        rel = candidate.resolve(strict=False).relative_to(root_resolved)
    except ValueError as exc:
        raise PermissionError(f"{label} path outside allowed private root") from exc
    cursor = root_resolved
    for part in rel.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise PermissionError(f"{label} symlinked path component rejected")
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root_resolved):
        raise PermissionError(f"{label} path outside allowed private root")
    if must_exist and not resolved.is_file():
        raise PermissionError(f"{label} file missing")
    return resolved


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
    """Dedicated P5 training guard: only 12 participants/15 training-role scans."""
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


def _validate_config_envelope(cfg: Mapping[str, Any], *, is_synthetic: bool) -> None:
    if cfg.get("stage") != "P5-B1":
        raise PermissionError("evaluation config stage mismatch")
    if cfg.get("schema") not in ("p5b1-evaluation-freeze-v2",):
        raise PermissionError("evaluation config schema mismatch")
    if cfg.get("status") != (SYNTHETIC_FIXTURE_STATUS if is_synthetic else "PROPOSED_NOT_AUTHORIZED_LOCKED_TEST_ACCESS_PROHIBITED"):
        raise PermissionError("evaluation config status mismatch")
    if is_synthetic:
        return
    if cfg.get("schema") != "p5b1-evaluation-freeze-v2":
        raise PermissionError("production evaluation config schema mismatch")
    # Production frozen values must match approved P5-A/P5-B0 contract.
    if int(cfg.get("participant_count", -1)) != 5 or int(cfg.get("scan_count", -1)) != 8:
        raise PermissionError("production evaluation participant/scan count mismatch")
    if int(cfg.get("frame_count_per_scan", -1)) != 567 or int(cfg.get("roi_count", -1)) != 64:
        raise PermissionError("production evaluation frame/ROI count mismatch")
    if cfg.get("support_frames_inclusive") != [33, 533] or int(cfg.get("support_frame_count", -1)) != 501:
        raise PermissionError("production evaluation support contract mismatch")
    if cfg.get("feature_dimensions") != {"band_power": 520, "pretrained_cbramod": 800}:
        raise PermissionError("production evaluation feature dimensions mismatch")
    if cfg.get("budgets") != [720, 1440] or cfg.get("n_participants") != [3, 9]:
        raise PermissionError("production evaluation budgets/N mismatch")
    if cfg.get("families") != ["band_power", "pretrained_cbramod"] or cfg.get("arms") != ["A_selected_alpha", "C_fixed_complexity"]:
        raise PermissionError("production evaluation family/arm mismatch")
    if int(cfg.get("expected_frozen_fit_artifact_count", -1)) != 768 or int(cfg.get("expected_outer_configurations", -1)) != 768:
        raise PermissionError("production evaluation expected fit count mismatch")
    if int(cfg.get("expected_universes", -1)) != 4 or int(cfg.get("expected_draws", -1)) != 12:
        raise PermissionError("production evaluation universe/draw count mismatch")
    accepted = cfg.get("accepted_training", {})
    expected_hashes = {
        "training_config_sha256": "21cb2b42eea3189db97af3ccf2d8428e220ce9965d9d3863fe4f86e3afd1063d",
    }
    for key, val in expected_hashes.items():
        if accepted.get(key) != val:
            raise PermissionError(f"production accepted training binding mismatch: {key}")
    # Actual accepted P5-B0 hashes are also pinned here to prevent a fabricated production config.
    pinned = {
        ("training_execution_receipt", "sha256"): "8ffde69661f037847a7682d70a887d0eced4909e77bcf86e6847500cdda0b9b0",
        ("private_execution_receipt", "sha256"): "67d1b3686438aa0cb2c63f9181f2150bd974e12fff1d6e2f088be9c42abf7bb2",
        ("fit_manifest", "sha256"): "ec83c7dca039f23ce0a3fae14d330f1a45274574b013e347d1016809ec667e6d",
        ("independent_refit_report", "sha256"): "450cc92a6fd506a3888bcdb5c5ff317b9dc95526482d85dd1bbbfcd4a74acbf7",
        ("reference_variances", "sha256"): "41c7d4b3709061f55ade131a86a574b61710fdb034988ac03bd57961ab772991",
        ("allocations", "sha256"): "abde39d6f78d2b73fbb3a46c952b8246de13709d5c98bb555caf0a7fbdfaaa89",
        ("original_readiness_receipt", "sha256"): "67a8819347d710eb31ff5e635f742301e5abff05d960b6b13f87a7481b03c57d",
    }
    for (block, key), expected in pinned.items():
        if accepted.get(block, {}).get(key) != expected:
            raise PermissionError(f"production accepted provenance binding mismatch: {block}.{key}")
    source = cfg.get("source_contract", {})
    if (
        source.get("dataset_revision") != "dcec0d2c7fb2e8902b54f5b0245e847667937ea4"
        or source.get("official_neurobolt_revision") != "b51b966516a9b0c0a87e6ee6a7b997101a443394"
        or source.get("p0_role_manifest_sha256") != "dc542c4fd490ddb9304e3060a8611cabe709d2770369dbe9fcfdd4e1dc9bc120"
        or source.get("immutable_split_sha256") != "be6d8f1f6a51ea6dc1b5c65ec081ddd1750fc490f9a73b78c086ed24efe9f359"
        or source.get("immutable_split_fingerprint") != "606675d33a92936de7dad8a3d37747253e075b1b434314e66be706337ae1e33d"
        or source.get("channel_order_sha256") != "0a805ee4bbaeece87d75d63e8726e03159737b29f4b09f6014849a0bd56da66d"
        or source.get("roi_order_sha256") != "4dfb892b76d3564ae72f39788dfc2d59d0952a3336ffc0089c94cd51664ea443"
        or source.get("source_object_format") != "neurobolt_eeglab_release_v1"
        or source.get("cbramod", {}).get("official_revision") != "b9e961003214326972c567eff390e75b0287e32a"
        or source.get("cbramod", {}).get("checkpoint_sha256") != "0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178"
    ):
        raise PermissionError("production source contract invariant mismatch")
    cb = source.get("cbramod", {})
    if (
        cb.get("official_revision") != "b9e961003214326972c567eff390e75b0287e32a"
        or cb.get("checkpoint_sha256") != "0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178"
        or cb.get("expected_loaded_state_sha256") != "077f9978a7d372ca912221925a84956eacbdea6c9336af5fa6f250901aefe438"
        or cb.get("inference_device") != "cuda"
        or cb.get("inference_backend") != "torch.cuda"
        or int(cb.get("inference_device_count_required", -1)) != 1
        or cb.get("inference_device_name_contains") != "A6000"
        or cb.get("autocast") != {"call": 'torch.autocast("cuda")', "device_type": "cuda", "dtype": "float16", "default_dtype": True, "enabled": True}
        or int(cb.get("batch_size", -1)) != 16
        or cb.get("python_version") != "3.11.5"
        or cb.get("torch_version") != "2.12.1"
        or cb.get("torch_distribution_version") != "2.12.1+computecanada"
        or cb.get("cuda_runtime") != "13.2"
        or cb.get("numpy_module_version") != "2.4.2"
        or cb.get("numpy_distribution_version") != "2.4.2+computecanada"
        or cb.get("scipy_module_version") != "1.17.0"
        or cb.get("scipy_distribution_version") != "1.17.0+computecanada"
        or cb.get("pandas_module_version") != "2.3.3"
        or cb.get("pandas_distribution_version") != "2.3.3+computecanada"
        or cb.get("mne_version") != "1.12.1"
        or cb.get("proj_out") != "Identity"
        or cb.get("load_weights_only") is not True
        or cb.get("strict_state_dict") is not True
        or cb.get("eval_mode") is not True
        or cb.get("requires_grad") is not False
        or cb.get("inference_mode") is not True
    ):
        raise PermissionError("production historical CUDA-autocast inference contract mismatch")
    budget = cfg.get("budget_local_reference", {})
    if (
        budget.get("mode") != "frozen_archive"
        or budget.get("schema") != "p5b0q-budget-local-reference-archive-v1"
        or not isinstance(budget.get("relative_path"), str)
        or not re.fullmatch(r"[0-9a-f]{64}", str(budget.get("sha256", "")))
        or not isinstance(budget.get("bytes"), int) or isinstance(budget.get("bytes"), bool) or budget.get("bytes", 0) <= 0
        or not isinstance(budget.get("metadata_relative_path"), str)
        or not re.fullmatch(r"[0-9a-f]{64}", str(budget.get("metadata_sha256", "")))
        or not isinstance(budget.get("metadata_bytes"), int) or isinstance(budget.get("metadata_bytes"), bool) or budget.get("metadata_bytes", 0) <= 0
        or budget.get("allocations_sha256") != "abde39d6f78d2b73fbb3a46c952b8246de13709d5c98bb555caf0a7fbdfaaa89"
        or budget.get("support_frames_inclusive") != [33, 533]
        or int(budget.get("allocation_count", -1)) != 192
        or int(budget.get("roi_count", -1)) != 64
    ):
        raise PermissionError("production frozen budget-local reference archive binding mismatch")
    if not isinstance(budget.get("relative_path"), str) or not isinstance(budget.get("metadata_relative_path"), str):
        raise PermissionError("production frozen budget-local reference path binding mismatch")
    for label, rel_key, sha_key, bytes_key in (
        ("archive", "relative_path", "sha256", "bytes"),
        ("metadata", "metadata_relative_path", "metadata_sha256", "metadata_bytes"),
    ):
        try:
            path = safe_child(PRIVATE_ROOT, budget[rel_key], f"production frozen budget-local reference {label}")
        except PermissionError as exc:
            raise PermissionError(f"production frozen budget-local reference {label} missing/unsafe") from exc
        if path.is_symlink() or sha256_file(path) != budget[sha_key] or path.stat().st_size != int(budget[bytes_key]):
            raise PermissionError(f"production frozen budget-local reference {label} file hash/size mismatch")
    isolation = cfg.get("evaluation_isolation_contract", {})
    if not isinstance(isolation, dict):
        raise PermissionError("production evaluation isolation contract missing")
    isolation_truths = {
        "stage_c_never_opens_or_decodes_targets": True,
        "stage_d_prediction_freeze_before_target_access": True,
        "prediction_freeze_token_required_for_target_decode": True,
        "target_source_checksum_verified_before_decode": True,
        "exclusive_private_one_shot_scoring_state": True,
        "repeated_scoring_blocked_across_output_directories": True,
        "independent_replay_read_only": True,
        "production_p5b1_authorization_files_absent_at_freeze": True,
    }
    for key, expected_value in isolation_truths.items():
        if isolation.get(key) is not expected_value:
            raise PermissionError(f"production evaluation isolation contract mismatch: {key}")
    historical = cfg.get("verified_historical_extraction", {})
    if not isinstance(historical, dict):
        raise PermissionError("production verified historical extraction binding missing")
    audit_config_path = P5_DIR / "P5B0Q_CONFIG.json"
    if (
        not audit_config_path.is_file()
        or historical.get("audit_config_path") != "pilot/transfer/p5/P5B0Q_CONFIG.json"
        or historical.get("audit_config_sha256") != sha256_file(audit_config_path)
        or historical.get("feature_parity_all_pass") is not True
        or historical.get("prediction_parity_all_pass") is not True
        or historical.get("parser_target_reference_pass") is not True
        or str(historical.get("fresh_features_sha256", "")) != "43d6bc9a49dd173a4f4f6344109a03313e979f5b65d38ec953fa41f74e946140"
    ):
        raise PermissionError("production verified historical extraction evidence binding mismatch")
    code_contract = cfg.get("evaluation_code_contract", {})
    if (
        code_contract.get("code_files") != list(FUTURE_STAGE_CODE_FILES)
        or code_contract.get("code_sha256") != {name: sha256_file(P5_DIR / name) for name in FUTURE_STAGE_CODE_FILES}
    ):
        raise PermissionError("production superseding evaluation code hash contract mismatch")


def require_future_authorization(
    stage: str,
    config_path: Path | None = None,
    auth_path: Path | None = None,
    readiness_path: Path | None = None,
    allowlist_path: Path | None = None,
    private_root: Path | None = None,
) -> dict[str, Any]:
    """Fail-closed guard for Stages C/D/E with actual accepted provenance."""
    if stage not in ALLOWED_STAGES:
        raise ValueError("future stage must be C, D or E")
    root = Path(private_root) if private_root is not None else PRIVATE_ROOT
    root_resolved = Path(root).resolve()
    config_candidate = Path(config_path) if config_path is not None else DEFAULT_EVALUATION_CONFIG_PATH
    if not config_candidate.is_file() or config_candidate.is_symlink():
        raise PermissionError("P5-B1 evaluation config missing; fail closed")
    config_resolved = config_candidate.resolve()
    is_default_config = config_resolved == DEFAULT_EVALUATION_CONFIG_PATH.resolve()
    if not is_default_config:
        config_resolved = _contained_path(config_resolved, root_resolved, "evaluation config")
    cfg = json_read(config_resolved)
    is_synthetic = cfg.get("status") == SYNTHETIC_FIXTURE_STATUS
    if is_synthetic:
        if root_resolved == PRIVATE_ROOT.resolve():
            raise PermissionError("synthetic fixture evaluation config not allowed under production P5 private root")
        if not is_default_config and not config_resolved.is_relative_to(root_resolved):
            raise PermissionError("synthetic fixture config outside temp private root")
    else:
        if not is_default_config:
            raise PermissionError("production evaluation config must be the frozen public P5B0R_EVALUATION_CONFIG.json")
    _validate_config_envelope(cfg, is_synthetic=is_synthetic)
    config_hash = sha256_file(config_resolved)
    if auth_path is None:
        auth_path = root_resolved / "p5b1_authorization_private.json"
    if readiness_path is None:
        readiness_path = root_resolved / "p5b1_readiness_receipt_private.json"
    if allowlist_path is None:
        allowlist_path = root_resolved / "p5b1_locked_test_allowlist_private.json"
    auth_path = _contained_path(Path(auth_path), root_resolved, "authorization", must_exist=False)
    readiness_path = _contained_path(Path(readiness_path), root_resolved, "readiness receipt", must_exist=False)
    allowlist_path = _contained_path(Path(allowlist_path), root_resolved, "locked-test allowlist", must_exist=False)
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
    if not isinstance(auth.get("approved_stages"), list) or stage not in auth["approved_stages"] or not set(auth["approved_stages"]) <= set(ALLOWED_STAGES):
        raise PermissionError(f"stage {stage} not in P5-B1 authorization scope")
    if auth.get("role_scope") != "locked_test_only":
        raise PermissionError("P5-B1 authorization role scope is not locked-test-only")
    if not isinstance(readiness, dict) or readiness.get("schema") != P5B1_READINESS_SCHEMA:
        raise PermissionError("unexpected P5-B1 readiness receipt schema")
    if readiness.get("stage") != "P5-B1" or readiness.get("readiness_verdict") != "PASS":
        raise PermissionError("P5-B1 readiness receipt is not PASS")
    if readiness.get("locked_test_access_authorized") is not True:
        raise PermissionError("P5-B1 readiness does not permit locked-test access")
    if readiness.get("independent_verification_verdict") != "PASS":
        raise PermissionError("P5-B1 readiness lacks PASS independent verification")

    for field in REQUIRED_FUTURE_FIELDS:
        if field not in auth or field not in readiness:
            raise PermissionError(f"P5-B1 authorization/readiness missing required field: {field}")
        if auth[field] != readiness[field]:
            raise PermissionError(f"P5-B1 authorization/readiness disagreement on field: {field}")
    if auth["protocol_config_sha256"] != config_hash:
        raise PermissionError("P5-B1 evaluation config hash mismatch")
    if auth["source_revision"] != cfg["source_contract"]["dataset_revision"]:
        raise PermissionError("P5-B1 authorization source_revision mismatch")
    if auth["official_neurobolt_revision"] != cfg["source_contract"]["official_neurobolt_revision"]:
        raise PermissionError("P5-B1 authorization official NeuroBOLT revision mismatch")
    if auth["cbramod_revision"] != cfg["source_contract"]["cbramod"]["official_revision"]:
        raise PermissionError("P5-B1 authorization CBraMod revision mismatch")
    if auth["cbramod_checkpoint_sha256"] != cfg["source_contract"]["cbramod"]["checkpoint_sha256"]:
        raise PermissionError("P5-B1 authorization CBraMod checkpoint hash mismatch")
    for hash_field in ("release_metadata_sha256",):
        value = auth[hash_field]
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise PermissionError(f"P5-B1 {hash_field} malformed")
    if stage == "E":
        for field in ("prediction_manifest_sha256",):
            pval = auth.get(field)
            if not isinstance(pval, str) or not re.fullmatch(r"[0-9a-f]{64}", pval) or readiness.get(field) != pval:
                raise PermissionError("Stage E requires prediction_manifest_sha256 bound in authorization and readiness")

    code_hashes = {name: sha256_file(P5_DIR / name) for name in FUTURE_STAGE_CODE_FILES}
    readiness_codes = readiness.get("code_sha256")
    if not isinstance(readiness_codes, dict) or set(readiness_codes) != set(FUTURE_STAGE_CODE_FILES):
        raise PermissionError("readiness code_sha256 coverage invalid")
    for name in FUTURE_STAGE_CODE_FILES:
        if readiness_codes.get(name) != code_hashes[name]:
            raise PermissionError(f"stale/altered superseding evaluation code hash: {name}")
    if not is_synthetic:
        code_contract = cfg.get("evaluation_code_contract", {})
        if code_contract.get("code_files") != list(FUTURE_STAGE_CODE_FILES) or code_contract.get("code_sha256") != code_hashes:
            raise PermissionError("production superseding evaluation code hash contract mismatch")
    code_freeze = evaluation_code_freeze_digest(code_hashes)
    if auth["evaluation_code_freeze_digest"] != code_freeze:
        raise PermissionError("superseding evaluation code freeze digest mismatch")

    allowlist_sha = sha256_file(allowlist_path)
    allowlist = json_read(allowlist_path)
    validate_allowlist_payload(allowlist, expected_sha256=allowlist_sha, source_contract=cfg["source_contract"])

    # Reconcile exact allowlist membership with the immutable original split
    # bytes (future authorized execution); synthetic fixtures use their own
    # synthetic split file under the temporary private root.
    split_contract = cfg["source_contract"]
    split_root_mode = split_contract.get("immutable_split_source_root", "repo")
    split_rel = split_contract.get("immutable_split_source_path")
    if not isinstance(split_rel, str) or split_root_mode not in ("repo", "private_root"):
        raise PermissionError("immutable split source binding missing/malformed in source contract")
    if split_root_mode == "repo":
        split_path = safe_child(ROOT, split_rel, "immutable original NeuroBOLT split")
    else:
        split_path = safe_child(root_resolved, split_rel, "immutable synthetic split fixture")
    if split_path.is_symlink():
        raise PermissionError("immutable split source path must not be symlink")
    split_bytes = split_path.read_bytes()
    derived_allowlist = derive_future_locked_test_allowlist(
        split_bytes,
        expected_split_sha256=split_contract["immutable_split_sha256"],
        expected_split_fingerprint=split_contract["immutable_split_fingerprint"],
    )
    for key in ("schema", "role", "scope", "split_role", "derivation_schema",
                "split_source_sha256", "split_fingerprint", "scan_ids",
                "scan_count", "participant_count"):
        if allowlist.get(key) != derived_allowlist.get(key):
            raise PermissionError(f"allowlist does not reconcile exactly with immutable split: {key}")

    # Resolve and verify the actual accepted P5-B0 run_04 provenance chain.
    provenance = verify_training_provenance(root_resolved, cfg)
    actual_hashes = {
        "training_execution_receipt_sha256": provenance["training_receipt_sha256"],
        "private_execution_receipt_sha256": provenance["private_execution_receipt_sha256"],
        "frozen_fit_manifest_sha256": provenance["fit_manifest_sha256"],
        "independent_refit_report_sha256": provenance["independent_refit_report_sha256"],
        "frozen_reference_variances_sha256": provenance["reference_variances_sha256"],
        "allowlist_sha256": allowlist_sha,
    }
    for field, expected in actual_hashes.items():
        if auth[field] != expected:
            raise PermissionError(f"P5-B1 {field} differs from actual bound artifact/config")
    return {
        "config_path": config_resolved,
        "config_hash": config_hash,
        "config": cfg,
        "private_root": root_resolved,
        "authorization": auth,
        "readiness": readiness,
        "allowlist": allowlist,
        "allowlist_scan_ids": tuple(str(x) for x in allowlist["scan_ids"]),
        "allowlist_sha256": allowlist_sha,
        "authorization_path": auth_path,
        "readiness_path": readiness_path,
        "allowlist_path": allowlist_path,
        "evaluation_code_sha256": code_hashes,
        "evaluation_code_freeze_digest": code_freeze,
        "provenance": provenance,
        "release_metadata_sha256": auth["release_metadata_sha256"],
        "is_synthetic_fixture": bool(is_synthetic),
    }
