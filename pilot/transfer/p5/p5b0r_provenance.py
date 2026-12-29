"""P5-B0-R provenance, accepted-run resolution, allowlist derivation and
one-shot evaluation state helpers.

This module is self-contained and does not import the historical P5-B0 training
implementation.  It resolves the provisionally accepted P5-B0 run_04 only
through the accepted hashes frozen in P5B0R_EVALUATION_CONFIG.json, verifies
every underlying receipt/fit-artifact content hash, and enforces explicit
private-root containment.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import numpy as np

P5_DIR = Path(__file__).resolve().parent
WORKTREE = P5_DIR.parents[2]
ROOT = P5_DIR.parents[4]
PRIVATE_ROOT = ROOT / ".work/runs/p5b0-confirmatory"
DEFAULT_EVALUATION_CONFIG_PATH = P5_DIR / "P5B0Q_EVALUATION_CONFIG.json"

ALLOWLIST_DERIVATION_SCHEMA = "p5b0r-locked-test-allowlist-derivation-v1"
ONE_SHOT_STATE_SCHEMA = "p5b1-one-shot-evaluation-state-v1"
ONE_SHOT_STATES = (
    "TARGET_DECODE_STARTED",
    "SCORING_COMPLETE",
    "TECHNICAL_FAILURE_AFTER_TARGET_EXPOSURE",
)
SCAN_RE = re.compile(r"^(sub[^-]+)-scan\d+$")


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


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any, mode: int = 0o600) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(temp, mode)
    os.replace(temp, path)
    os.chmod(path, mode)


def safe_child(root: Path, relative: str | Path, label: str = "artifact", *, must_exist: bool = True) -> Path:
    """Resolve a relative path under root, rejecting traversal and symlinks."""
    root = Path(root).resolve()
    rel = Path(relative)
    if rel.is_absolute() or not rel.parts or ".." in rel.parts:
        raise PermissionError(f"{label} relative path rejected")
    cursor = root
    for part in rel.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise PermissionError(f"{label} symlinked path rejected")
    if must_exist:
        if not cursor.exists():
            raise PermissionError(f"{label} missing")
        if not cursor.is_file():
            raise PermissionError(f"{label} is not a regular file")
    resolved = cursor.resolve(strict=must_exist)
    if must_exist and not resolved.is_relative_to(root):
        raise PermissionError(f"{label} path escapes allowed root")
    if not cursor.exists():
        # check intended relative path does not escape via nonexistent parent symlink
        parent = cursor.parent
        while not parent.exists() and parent != parent.parent:
            parent = parent.parent
        if not parent.resolve().is_relative_to(root):
            raise PermissionError(f"{label} path escapes allowed root")
    return cursor if not cursor.exists() else resolved


def safe_private_file(private_root: Path, relative: str | Path, label: str) -> Path:
    return safe_child(private_root, relative, label, must_exist=True)


def validate_training_receipts_core(public: Mapping[str, Any], cfg: Mapping[str, Any],
                                     training_config: Mapping[str, Any]) -> None:
    """Validate accepted public receipt fields against the accepted hashes."""
    accepted = cfg["accepted_training"]
    expected_counts = accepted["expected_counts"]
    source = cfg["source_contract"]
    if public.get("schema") != "p5b0-training-execution-receipt-v1":
        raise PermissionError("unexpected public training receipt schema")
    if public.get("status") != "TRAINING_ONLY_FITS_COMPLETE" or public.get("verdict") != "PASS_TRAINING_ONLY_EXECUTION":
        raise PermissionError("public training receipt did not report PASS_TRAINING_ONLY_EXECUTION")
    if public.get("locked_test_access") is not False or public.get("development_access") is not False:
        raise PermissionError("public training receipt is not training-only")
    if public.get("starting_commit") != accepted["starting_commit"]:
        raise PermissionError("public training receipt starting commit mismatch")
    if public.get("dataset_revision") != source["dataset_revision"]:
        raise PermissionError("public training receipt dataset revision mismatch")
    if public.get("p0_role_manifest_sha256") != source["p0_role_manifest_sha256"]:
        raise PermissionError("public training receipt P0 role manifest mismatch")
    if public.get("config_sha256") != accepted["training_config_sha256"]:
        raise PermissionError("public training receipt P5-B0 config hash mismatch")
    if public.get("freeze_digest") != accepted["original_readiness_receipt"]["freeze_digest"]:
        raise PermissionError("public training receipt freeze digest mismatch")
    if public.get("readiness_receipt_sha256") != accepted["original_readiness_receipt"]["sha256"]:
        raise PermissionError("public training receipt readiness hash mismatch")
    if public.get("training_execution_private_receipt_sha256") != accepted["private_execution_receipt"]["sha256"]:
        raise PermissionError("public training receipt private execution hash mismatch")
    if public.get("allocation_manifest_sha256") != accepted["allocations"]["sha256"]:
        raise PermissionError("public training receipt allocation manifest hash mismatch")
    if public.get("reference_variances_sha256") != accepted["reference_variances"]["sha256"]:
        raise PermissionError("public training receipt reference variance hash mismatch")
    if public.get("fit_manifest_sha256") != accepted["fit_manifest"]["sha256"]:
        raise PermissionError("public training receipt fit manifest hash mismatch")
    counts = public.get("counts", {})
    if not isinstance(counts, dict):
        raise PermissionError("public training receipt counts malformed")
    for key in (
        "training_participants", "training_scans", "universes", "draws",
        "canonical_allocations", "dataset_family_combinations",
        "outer_fit_configurations", "arm_a_configurations",
        "arm_c_fixed_configurations", "arm_a_inner_fold_partitions",
        "fit_artifact_count", "fit_artifact_bytes_total",
    ):
        if int(counts.get(key, -1)) != int(expected_counts[key]):
            raise PermissionError(f"public training receipt count mismatch: {key}")
    if public.get("gpu_hours") not in (0, None) or public.get("new_checkpoints") not in (0, None):
        raise PermissionError("public training receipt prohibited resource declaration")
    if public.get("neural_training") not in (False, None):
        raise PermissionError("public training receipt neural_training must be false")
    if training_config.get("tolerances_predeclared") is None:
        raise PermissionError("accepted training config missing predeclared tolerances")


def validate_fit_manifest_and_artifacts(
    fit_manifest_path: Path,
    fit_manifest: Mapping[str, Any],
    *,
    cfg: Mapping[str, Any],
    training_config: Mapping[str, Any],
    accepted: Mapping[str, Any],
    expected_counts: Mapping[str, Any],
) -> tuple[dict[str, Any], Path]:
    """Verify exact 768-configuration fit metadata and every artifact hash."""
    if fit_manifest.get("schema") != "p5b0-fit-manifest-private-v1" or fit_manifest.get("stage") != "P5-B0":
        raise PermissionError("unexpected accepted fit manifest schema/stage")
    source = cfg["source_contract"]
    if fit_manifest.get("config_sha256") != accepted["training_config_sha256"]:
        raise PermissionError("fit manifest training config hash mismatch")
    if fit_manifest.get("freeze_digest") != accepted["original_readiness_receipt"]["freeze_digest"]:
        raise PermissionError("fit manifest original freeze digest mismatch")
    if fit_manifest.get("readiness_receipt_sha256") != accepted["original_readiness_receipt"]["sha256"]:
        raise PermissionError("fit manifest original readiness receipt binding mismatch")
    if fit_manifest.get("allocation_manifest_sha256") != accepted["allocations"]["sha256"]:
        raise PermissionError("fit manifest allocation manifest hash mismatch")
    if fit_manifest.get("reference_variances_sha256") != accepted["reference_variances"]["sha256"]:
        raise PermissionError("fit manifest reference variance hash mismatch")
    if fit_manifest.get("dataset_revision") != source["dataset_revision"]:
        raise PermissionError("fit manifest dataset revision mismatch")
    if fit_manifest.get("p0_role_manifest_sha256") != source["p0_role_manifest_sha256"]:
        raise PermissionError("fit manifest P0 role manifest mismatch")
    if fit_manifest.get("tolerances_predeclared") != training_config.get("tolerances_predeclared"):
        raise PermissionError("fit manifest predeclared tolerances differ from accepted P5-B0 config")
    design = fit_manifest.get("design")
    if not isinstance(design, dict) or design.get("passed") is not True:
        raise PermissionError("fit manifest design verification missing/not PASS")
    if int(design.get("canonical_allocations", -1)) != int(expected_counts["canonical_allocations"]):
        raise PermissionError("fit manifest design allocation count mismatch")
    if int(design.get("outer_fit_configurations", -1)) != int(expected_counts["outer_fit_configurations"]):
        raise PermissionError("fit manifest design outer count mismatch")
    if int(design.get("arm_a_inner_fold_partitions_total", -1)) != int(expected_counts["arm_a_inner_fold_partitions"]):
        raise PermissionError("fit manifest design inner partition count mismatch")

    entries = fit_manifest.get("entries")
    if not isinstance(entries, dict) or len(entries) != int(expected_counts["fit_artifact_count"]):
        raise PermissionError("fit manifest entry count mismatch")
    universes = int(expected_counts["universes"])
    draws = int(expected_counts["draws"])
    budgets = [int(x) for x in cfg["budgets"]]
    n_values = [int(x) for x in cfg["n_participants"]]
    families = [str(x) for x in cfg["families"]]
    arms = [str(x) for x in cfg["arms"]]
    expected_artifact_ids: set[str] = set()
    expected_grid: set[tuple[int, int, int, int, str, str]] = set()
    total_bytes = 0
    expected_artifact_names: set[str] = set()
    fit_root = fit_manifest_path.parent
    artifacts_dir = fit_root / "fit_artifacts"
    if not artifacts_dir.is_dir() or artifacts_dir.is_symlink():
        raise PermissionError("accepted fit_artifacts directory missing or symlinked")
    for u in range(universes):
        for d in range(draws):
            for budget in budgets:
                for n in n_values:
                    dataset_id = f"p5b0-u{u}-d{d:02d}-b{budget}-n{n}"
                    for family in families:
                        for arm in arms:
                            artifact_id = f"{dataset_id}-{family}-{arm}"
                            config_id = f"{dataset_id}|{family}|{arm}"
                            expected_artifact_ids.add(artifact_id)
                            expected_grid.add((u, d, budget, n, family, arm))
                            if artifact_id not in entries:
                                raise PermissionError(f"accepted fit artifact entry missing: {artifact_id}")
                            entry = entries[artifact_id]
                            if not isinstance(entry, dict):
                                raise PermissionError("fit manifest entry malformed")
                            expected_meta = {
                                "config_id": config_id,
                                "artifact_id": artifact_id,
                                "dataset_id": dataset_id,
                                "universe": u,
                                "draw": d,
                                "budget": budget,
                                "n_participants": n,
                                "family": family,
                                "arm": arm,
                                "artifact_file": f"fit_artifacts/{artifact_id}.npz",
                            }
                            for key, value in expected_meta.items():
                                if entry.get(key) != value:
                                    raise PermissionError(
                                        f"fit manifest metadata mismatch {artifact_id}/{key}"
                                    )
                            if not isinstance(entry.get("allocation_key"), str) or not re.fullmatch(r"[0-9a-f]{64}", entry["allocation_key"]):
                                raise PermissionError("fit manifest allocation_key missing/malformed")
                            sha = entry.get("artifact_sha256")
                            if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
                                raise PermissionError("fit manifest mandatory artifact_sha256 missing/malformed")
                            size = entry.get("artifact_bytes")
                            if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
                                raise PermissionError("fit manifest mandatory artifact_bytes missing/malformed")
                            artifact_path = safe_child(fit_root, entry["artifact_file"], "accepted fit artifact")
                            if sha256_file(artifact_path) != sha:
                                raise PermissionError(f"accepted fit artifact SHA-256 mismatch: {artifact_id}")
                            if artifact_path.stat().st_size != size:
                                raise PermissionError(f"accepted fit artifact byte size mismatch: {artifact_id}")
                            expected_artifact_names.add(f"{artifact_id}.npz")
                            total_bytes += size
    if set(entries) != expected_artifact_ids:
        raise PermissionError("fit manifest contains unexpected artifact entries")
    if total_bytes != int(expected_counts["fit_artifact_bytes_total"]):
        raise PermissionError("fit manifest artifact bytes total mismatch")
    actual_files = {p.name for p in artifacts_dir.iterdir()}
    if any((artifacts_dir / name).is_symlink() for name in actual_files):
        raise PermissionError("symlinked fit artifact file rejected")
    if actual_files != expected_artifact_names:
        raise PermissionError("accepted fit_artifacts exact coverage mismatch")
    return entries, artifacts_dir


def verify_training_provenance(private_root: Path, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve accepted run_04 from explicit accepted hashes and verify all
    underlying receipt/fit/reference/artifact files."""
    root = Path(private_root).resolve()
    if not root.is_dir():
        raise PermissionError("private root directory missing")
    accepted = cfg.get("accepted_training")
    if not isinstance(accepted, dict):
        raise PermissionError("evaluation config missing accepted_training block")
    source = cfg.get("source_contract", {})
    expected_counts = accepted.get("expected_counts")
    if not isinstance(expected_counts, dict):
        raise PermissionError("accepted_training missing expected_counts")

    training_config_path = safe_child(WORKTREE, accepted["training_config_path"], "accepted P5-B0 training config")
    if sha256_file(training_config_path) != accepted["training_config_sha256"]:
        raise PermissionError("accepted P5-B0 training config hash mismatch")
    training_config = read_json(training_config_path)

    # Public accepted training execution receipt.
    tr_spec = accepted["training_execution_receipt"]
    base = WORKTREE if tr_spec.get("root", "repo") == "repo" else root if tr_spec.get("root") == "private_root" else None
    if base is None:
        raise PermissionError("unexpected training receipt root binding")
    receipt_path = safe_child(base, tr_spec["path"], "accepted public training receipt")
    if sha256_file(receipt_path) != tr_spec["sha256"]:
        raise PermissionError("accepted public training execution receipt hash mismatch")
    public_receipt = read_json(receipt_path)
    validate_training_receipts_core(public_receipt, cfg, training_config)

    # Original private execution receipt.
    priv_path = safe_private_file(root, accepted["private_execution_receipt"]["relative_path"], "accepted private execution receipt")
    if sha256_file(priv_path) != accepted["private_execution_receipt"]["sha256"]:
        raise PermissionError("accepted private execution receipt hash mismatch")
    priv = read_json(priv_path)
    if priv.get("schema") != "p5b0-training-execution-private-v1" or priv.get("status") != "TRAINING_ONLY_FITS_COMPLETE":
        raise PermissionError("unexpected accepted private execution receipt schema/status")
    if priv.get("locked_test_access") is not False or priv.get("development_access") is not False:
        raise PermissionError("accepted private execution receipt is not training-only")
    if priv.get("starting_commit") != accepted["starting_commit"]:
        raise PermissionError("private execution receipt starting commit mismatch")
    if priv.get("dataset_revision") != source["dataset_revision"]:
        raise PermissionError("private execution receipt dataset revision mismatch")
    if priv.get("config_sha256") != accepted["training_config_sha256"]:
        raise PermissionError("private execution receipt config hash mismatch")
    if priv.get("freeze_digest") != accepted["original_readiness_receipt"]["freeze_digest"]:
        raise PermissionError("private execution receipt freeze digest mismatch")
    if priv.get("readiness_receipt_sha256") != accepted["original_readiness_receipt"]["sha256"]:
        raise PermissionError("private execution receipt readiness hash mismatch")
    if priv.get("fit_manifest_sha256") != accepted["fit_manifest"]["sha256"]:
        raise PermissionError("private execution receipt fit manifest hash mismatch")
    if priv.get("allocation_manifest_sha256") != accepted["allocations"]["sha256"]:
        raise PermissionError("private execution receipt allocation manifest hash mismatch")
    if priv.get("reference_variances_sha256") != accepted["reference_variances"]["sha256"]:
        raise PermissionError("private execution receipt reference variance hash mismatch")
    if int(priv.get("fit_artifact_count", -1)) != int(expected_counts["fit_artifact_count"]):
        raise PermissionError("private execution receipt artifact count mismatch")
    if int(priv.get("fit_artifact_bytes_total", -1)) != int(expected_counts["fit_artifact_bytes_total"]):
        raise PermissionError("private execution receipt artifact bytes mismatch")

    # Preserved original P5-B0 readiness receipt: verify its internal freeze digest
    # without treating superseded evaluation-code hashes as current code hashes.
    ready_path = safe_private_file(root, accepted["original_readiness_receipt"]["relative_path"], "accepted original readiness receipt")
    if sha256_file(ready_path) != accepted["original_readiness_receipt"]["sha256"]:
        raise PermissionError("accepted original readiness receipt hash mismatch")
    orig_ready = read_json(ready_path)
    if orig_ready.get("schema") != "p5b0-readiness-receipt-v1" or orig_ready.get("readiness_verdict") != "PASS":
        raise PermissionError("accepted original readiness receipt not PASS schema")
    if orig_ready.get("training_only") is not True or orig_ready.get("locked_test_access") is not False or orig_ready.get("development_access") is not False:
        raise PermissionError("accepted original readiness receipt role flags invalid")
    if orig_ready.get("scientific_outcomes_examined_for_gate") is not False:
        raise PermissionError("accepted original readiness receipt is not outcome-independent")
    original_digest = canonical_json_sha256({
        "code_sha256": orig_ready.get("code_sha256"),
        "protocol_sha256": orig_ready.get("protocol_sha256"),
    })
    if original_digest != accepted["original_readiness_receipt"]["freeze_digest"] or orig_ready.get("freeze_digest") != original_digest:
        raise PermissionError("accepted original readiness freeze digest mismatch")
    if orig_ready.get("protocol_sha256", {}).get("P5B0_CONFIG.json") != accepted["training_config_sha256"]:
        raise PermissionError("accepted original readiness training config binding mismatch")
    orig_code = orig_ready.get("code_sha256")
    orig_protocol = orig_ready.get("protocol_sha256")
    if not isinstance(orig_code, dict) or not orig_code or not isinstance(orig_protocol, dict) or not orig_protocol:
        raise PermissionError("accepted original readiness code/protocol hash maps malformed")

    # Independent Stage B PASS report.
    report_path = safe_private_file(root, accepted["independent_refit_report"]["relative_path"], "accepted independent refit report")
    if sha256_file(report_path) != accepted["independent_refit_report"]["sha256"]:
        raise PermissionError("accepted independent refit report hash mismatch")
    report = read_json(report_path)
    if report.get("schema") != "p5b0-independent-refit-private-v1" or report.get("stage") != "P5-B0":
        raise PermissionError("unexpected independent refit report schema/stage")
    if report.get("status") != "INDEPENDENT_REFIT_COMPLETE" or report.get("verdict") != "PASS":
        raise PermissionError("accepted independent refit report is not PASS")
    if int(report.get("failure_count", -1)) != 0 or report.get("selection_alpha_all_exact_match") is not True or int(report.get("inner_fold_mismatches_total", -1)) != 0:
        raise PermissionError("accepted independent refit report completeness mismatch")
    if report.get("locked_test_access") is not False or report.get("development_access") is not False or report.get("discovery_heldout_scoring") is not False:
        raise PermissionError("accepted independent refit report role/scope flags invalid")
    if report.get("starting_commit") != accepted["starting_commit"]:
        raise PermissionError("independent refit report starting commit mismatch")
    if report.get("config_sha256") != accepted["training_config_sha256"]:
        raise PermissionError("independent refit report training config hash mismatch")
    if report.get("training_execution_public_receipt_sha256") != accepted["training_execution_receipt"]["sha256"]:
        raise PermissionError("independent refit report public training receipt binding mismatch")
    if report.get("fit_manifest_sha256") != accepted["fit_manifest"]["sha256"]:
        raise PermissionError("independent refit report fit manifest binding mismatch")
    if report.get("training_execution_private_sha256") != accepted["private_execution_receipt"]["sha256"]:
        raise PermissionError("independent refit report private execution binding mismatch")
    if report.get("readiness_receipt_sha256") != accepted["original_readiness_receipt"]["sha256"]:
        raise PermissionError("independent refit report readiness binding mismatch")
    if report.get("freeze_digest") != accepted["original_readiness_receipt"]["freeze_digest"]:
        raise PermissionError("independent refit report freeze digest mismatch")
    rc = report.get("counts", {})
    if (
        int(rc.get("training_participants", -1)) != int(expected_counts["training_participants"])
        or int(rc.get("training_scans", -1)) != int(expected_counts["training_scans"])
        or int(rc.get("universes", -1)) != int(expected_counts["universes"])
        or int(rc.get("draws", -1)) != int(expected_counts["draws"])
        or int(rc.get("canonical_allocations_reconstructed", -1)) != int(expected_counts["canonical_allocations"])
        or int(rc.get("outer_configurations_refit", -1)) != int(expected_counts["outer_fit_configurations"])
        or int(rc.get("arm_a_inner_partitions_reconstructed", -1)) != int(expected_counts["arm_a_inner_fold_partitions"])
    ):
        raise PermissionError("independent refit report counts mismatch")
    gp = report.get("counts", {})
    if int(gp.get("arm_a_selection_curves_reconstructed", -1)) != int(expected_counts["canonical_allocations"]) * len(cfg["families"]):
        raise PermissionError("independent refit selection curve count mismatch")
    tols = training_config["tolerances_predeclared"]
    md = report.get("max_differences")
    if not isinstance(md, dict):
        raise PermissionError("independent refit report max_differences missing")
    tol_map = {
        "scaler_max_abs": "scaler_max_abs",
        "coef_max_abs": "coef_max_abs",
        "intercept_max_abs": "intercept_max_abs",
        "prediction_max_abs": "prediction_max_abs",
        "prediction_max_rel": "prediction_max_rel",
        "selection_curve_max_abs": "selection_curve_max_abs",
        "effective_df_max_abs": "effective_df_max_abs",
        "complexity_target_max_rel": "complexity_target_max_rel",
        "alpha_norm_max_rel": "alpha_norm_max_rel",
        "reference_variance_max_abs": "reference_variance_max_abs",
        "reference_variance_max_rel": "reference_variance_max_rel",
    }
    for report_key, tol_key in tol_map.items():
        value = md.get(report_key)
        if value is None or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise PermissionError(f"independent refit max difference missing/nonfinite: {report_key}")
        if float(value) > float(tols[tol_key]):
            raise PermissionError(f"independent refit difference exceeds predeclared tolerance: {report_key}")

    # Fit manifest and all artifact content hashes.
    fit_path = safe_private_file(root, accepted["fit_manifest"]["relative_path"], "accepted fit manifest")
    if sha256_file(fit_path) != accepted["fit_manifest"]["sha256"]:
        raise PermissionError("accepted fit manifest hash mismatch")
    fit_manifest = read_json(fit_path)
    entries, artifacts_dir = validate_fit_manifest_and_artifacts(
        fit_path, fit_manifest, cfg=cfg, training_config=training_config,
        accepted=accepted, expected_counts=expected_counts,
    )

    # Allocations content hash and shape.
    alloc_path = safe_private_file(root, accepted["allocations"]["relative_path"], "accepted allocation manifest")
    if sha256_file(alloc_path) != accepted["allocations"]["sha256"]:
        raise PermissionError("accepted allocation manifest hash mismatch")
    alloc = read_json(alloc_path)
    if alloc.get("schema") != "p5b0-allocations-private-v1":
        raise PermissionError("accepted allocation manifest schema mismatch")
    if alloc.get("config_sha256") != accepted["training_config_sha256"]:
        raise PermissionError("accepted allocation manifest config hash mismatch")
    if int(alloc.get("counts", {}).get("canonical_allocations", -1)) != int(expected_counts["canonical_allocations"]):
        raise PermissionError("accepted allocation manifest count mismatch")
    if not isinstance(alloc.get("allocations"), dict) or len(alloc["allocations"]) != int(expected_counts["canonical_allocations"]):
        raise PermissionError("accepted allocation entries count mismatch")

    # Reference variances content hash and array schema.
    ref_path = safe_private_file(root, accepted["reference_variances"]["relative_path"], "accepted reference variances")
    if sha256_file(ref_path) != accepted["reference_variances"]["sha256"]:
        raise PermissionError("accepted reference variances hash mismatch")
    with np.load(ref_path, allow_pickle=False) as z:
        ref_keys = set(z.files)
        for u in range(int(expected_counts["universes"])):
            for suffix in ("mean", "variance"):
                key = f"universe_{u}_{suffix}"
                if key not in ref_keys:
                    raise PermissionError(f"accepted reference variance key missing: {key}")
                arr = np.asarray(z[key], dtype=np.float64)
                if arr.shape != (64,) or not np.isfinite(arr).all():
                    raise PermissionError("accepted reference variance shape/finiteness invalid")
                if suffix == "variance" and np.any(arr <= 1e-12):
                    raise PermissionError("accepted reference variance contains near-zero ROI")

    return {
        "private_root": root,
        "training_config": training_config,
        "training_config_sha256": accepted["training_config_sha256"],
        "training_receipt_path": receipt_path,
        "training_receipt_sha256": accepted["training_execution_receipt"]["sha256"],
        "training_receipt": public_receipt,
        "private_execution_receipt_path": priv_path,
        "private_execution_receipt_sha256": accepted["private_execution_receipt"]["sha256"],
        "private_execution_receipt": priv,
        "fit_manifest_path": fit_path,
        "fit_manifest_sha256": accepted["fit_manifest"]["sha256"],
        "fit_manifest": fit_manifest,
        "fit_entries": entries,
        "fit_root": fit_path.parent,
        "fit_artifacts_dir": artifacts_dir,
        "independent_refit_report_path": report_path,
        "independent_refit_report_sha256": accepted["independent_refit_report"]["sha256"],
        "independent_refit_report": report,
        "original_readiness_receipt_path": ready_path,
        "original_readiness_receipt_sha256": accepted["original_readiness_receipt"]["sha256"],
        "original_freeze_digest": accepted["original_readiness_receipt"]["freeze_digest"],
        "reference_variances_path": ref_path,
        "reference_variances_sha256": accepted["reference_variances"]["sha256"],
        "allocations_path": alloc_path,
        "allocations_sha256": accepted["allocations"]["sha256"],
        "expected_counts": expected_counts,
    }


def validate_allowlist_payload(
    allowlist: Mapping[str, Any],
    *,
    expected_sha256: str,
    source_contract: Mapping[str, Any],
) -> dict[str, Any]:
    if not isinstance(allowlist, dict) or allowlist.get("schema") != "p5b1-locked-test-allowlist-v2":
        raise PermissionError("unexpected P5-B1 locked-test allowlist schema")
    if allowlist.get("role") != "locked_test" or allowlist.get("scope") != "locked-test-only":
        raise PermissionError("allowlist is not locked-test-only")
    if allowlist.get("split_role") != "test":
        raise PermissionError("allowlist split_role must be test")
    if allowlist.get("derivation_schema") != ALLOWLIST_DERIVATION_SCHEMA:
        raise PermissionError("allowlist derivation schema mismatch")
    if allowlist.get("split_source_sha256") != source_contract.get("immutable_split_sha256"):
        raise PermissionError("allowlist split source SHA-256 does not reconcile with immutable original split")
    if allowlist.get("split_fingerprint") != source_contract.get("immutable_split_fingerprint"):
        raise PermissionError("allowlist split fingerprint does not reconcile with immutable original split")
    scan_ids = allowlist.get("scan_ids")
    if not isinstance(scan_ids, list) or len(scan_ids) != 8 or len(set(scan_ids)) != 8:
        raise PermissionError("allowlist must contain exactly 8 unique scans")
    if any(not isinstance(s, str) or not SCAN_RE.match(s) for s in scan_ids):
        raise ValueError("malformed locked-test scan identity in allowlist")
    if list(scan_ids) != sorted(scan_ids):
        raise PermissionError("allowlist scan_ids must be sorted deterministic split order")
    people = {s.split("-", 1)[0] for s in scan_ids}
    if len(people) != 5:
        raise PermissionError("allowlist must contain exactly 5 locked-test participants")
    if allowlist.get("scan_count") != 8 or allowlist.get("participant_count") != 5:
        raise PermissionError("allowlist counts mismatch")
    return allowlist


def derive_future_locked_test_allowlist(
    split_bytes: bytes,
    *,
    expected_split_sha256: str,
    expected_split_fingerprint: str,
) -> dict[str, Any]:
    """Pure future allowlist derivation helper; never called with the real split
    during P5-B0-R. Reconciles the immutable original NeuroBOLT split exactly.
    """
    actual_sha = sha256_bytes(split_bytes)
    if actual_sha != expected_split_sha256:
        raise PermissionError("immutable NeuroBOLT split file SHA-256 mismatch")
    split = json.loads(split_bytes.decode("utf-8"))
    if not isinstance(split, dict) or set(split) != {"train", "dev", "test"}:
        raise PermissionError("immutable NeuroBOLT split role keys invalid")
    scan_sets: dict[str, set[str]] = {}
    participant_sets: dict[str, set[str]] = {}
    for role in ("train", "dev", "test"):
        scans = split[role]
        if not isinstance(scans, list) or not all(isinstance(s, str) and SCAN_RE.match(s) for s in scans):
            raise PermissionError(f"immutable NeuroBOLT split role {role} malformed")
        if len(scans) != len(set(scans)):
            raise PermissionError(f"immutable NeuroBOLT split role {role} has duplicate scans")
        scan_sets[role] = set(scans)
        participant_sets[role] = {s.split("-", 1)[0] for s in scans}
    expected_roles = {"train": (15, 12), "dev": (6, 5), "test": (8, 5)}
    for role, (scan_count, participant_count) in expected_roles.items():
        if len(scan_sets[role]) != scan_count or len(participant_sets[role]) != participant_count:
            raise PermissionError(f"immutable NeuroBOLT split role {role} counts mismatch")
    for i, a in enumerate(("train", "dev", "test")):
        for b in ("train", "dev", "test")[i + 1:]:
            if participant_sets[a] & participant_sets[b] or scan_sets[a] & scan_sets[b]:
                raise PermissionError("immutable NeuroBOLT split roles overlap")
    fingerprint = hashlib.sha256(json.dumps(split, sort_keys=True).encode("utf-8")).hexdigest()
    if fingerprint != expected_split_fingerprint:
        raise PermissionError("immutable NeuroBOLT split fingerprint mismatch")
    test_scans = sorted(split["test"])
    participants = sorted({s.split("-", 1)[0] for s in test_scans})
    return {
        "schema": "p5b1-locked-test-allowlist-v2",
        "role": "locked_test",
        "scope": "locked-test-only",
        "split_role": "test",
        "derivation_schema": ALLOWLIST_DERIVATION_SCHEMA,
        "split_source_sha256": actual_sha,
        "split_fingerprint": fingerprint,
        "scan_ids": test_scans,
        "scan_count": len(test_scans),
        "participant_count": len(participants),
    }


def one_shot_state_path(private_root: Path, cfg: Mapping[str, Any]) -> Path:
    rel = cfg.get("one_shot_evaluation_state", {}).get("relative_path")
    if not isinstance(rel, str) or not rel:
        raise PermissionError("evaluation config missing one-shot state path")
    return Path(private_root).resolve() / rel


def ensure_one_shot_available(state_path: Path) -> None:
    state_path = Path(state_path)
    if state_path.is_symlink():
        raise PermissionError("one-shot state path must not be a symlink")
    if state_path.exists():
        raise PermissionError(
            "P5-B1 one-shot scientific scoring state already exists; repeated scoring is blocked "
            "(independent verification of frozen outputs must use the separate read-only protocol)"
        )


def create_one_shot_state(state_path: Path, payload: Mapping[str, Any]) -> None:
    state_path = Path(state_path)
    if state_path.is_symlink():
        raise PermissionError("one-shot state path must not be a symlink")
    state_path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(state_path.parent, 0o700)
    try:
        fd = os.open(state_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise PermissionError("P5-B1 one-shot scientific scoring state already exists; repeated scoring blocked") from exc
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.chmod(state_path, 0o600)


def update_one_shot_state(state_path: Path, payload: Mapping[str, Any]) -> None:
    state_path = Path(state_path)
    if not state_path.is_file() or state_path.is_symlink():
        raise PermissionError("one-shot state file missing or symlinked")
    write_json(state_path, payload, mode=0o600)


def evaluation_code_freeze_digest(code_sha256: Mapping[str, str]) -> str:
    return canonical_json_sha256(dict(code_sha256))
