"""P5-B0 readiness verification: synthetic/regression gates, compile/config,
design checks, training-role preflight hashes, exact storage estimate and
fresh private PASS readiness receipt.  No locked-test/development data access,
no GPU, no model fitting.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import io
import json
import os
import py_compile
import resource
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np

P5_DIR = Path(__file__).resolve().parent
if str(P5_DIR) not in sys.path:
    sys.path.insert(0, str(P5_DIR))

from p5b0_config import (
    ALPHAS_NORMALIZED,
    ARMS,
    BUDGETS,
    CONFIG,
    CONFIG_PATH,
    CPU_CORE_HOURS_MAX,
    DATASET_REVISION,
    DRAWS,
    EVALUATION_CONFIG_PATH,
    EXPECTED_ARM_A_CONFIGS,
    EXPECTED_ARM_CF_CONFIGS,
    EXPECTED_CANONICAL_ALLOCATIONS,
    EXPECTED_DATASET_FAMILY,
    EXPECTED_INNER_PARTITIONS,
    EXPECTED_OUTER_FITS,
    FAMILIES,
    FIXED_COMPLEXITY_FRACTION,
    N_PARTICIPANTS,
    OFFICIAL_NEUROBOLT_REVISION,
    P0_ROLE_MANIFEST_SHA256,
    PEAK_STORAGE_BYTES_MAX,
    PRIVATE_ROOT,
    READINESS_DIR,
    SEED,
    SUPPORT,
    TOLERANCES,
    TRAINING_CODE_FILES,
    UNIVERSES,
)
from p5b0_common import (
    READINESS_SCHEMA,
    freeze_digest,
    json_read,
    load_training_scans_guarded,
    protocol_binding_hashes,
    save_npz_private,
    scan_records_sha256,
    sha256_file,
    training_code_hashes,
    training_manifest_public_summary,
    write_json,
)
from p5b0_fitting import expected_storage_estimate, training_reference_variances
from p5b0_sampling import build_allocations, ordered_folds, verify_design


def _run_unittest() -> dict[str, Any]:
    command = [
        sys.executable, "-m", "unittest", "discover", "-s", str(P5_DIR),
        "-p", "test_p5b0.py", "-v",
    ]
    env = dict(os.environ)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    proc = subprocess.run(command, capture_output=True, text=True, env=env)
    output = (proc.stdout + "\n" + proc.stderr).strip()
    passed = proc.returncode == 0 and "OK" in output
    count = None
    for line in output.splitlines():
        if line.startswith("Ran ") and " test" in line:
            try:
                count = int(line.split()[1])
            except Exception:
                pass
    if not passed or not count:
        raise RuntimeError("P5-B0 unit tests failed:\n" + output[-8000:])
    return {"passed": True, "test_count": int(count), "returncode": proc.returncode}


def _compile_all() -> dict[str, Any]:
    checked = []
    for name in TRAINING_CODE_FILES:
        path = P5_DIR / name
        if not path.is_file():
            raise FileNotFoundError(f"missing P5-B0 code file {name}")
        py_compile.compile(str(path), doraise=True)
        checked.append(name)
    return {"passed": True, "files": checked, "count": len(checked)}


def _verify_config() -> dict[str, Any]:
    checks = {
        "schema": (CONFIG["schema"], "p5b0-confirmatory-freeze-v1"),
        "stage": (CONFIG["stage"], "P5-B0"),
        "status": (CONFIG["status"], "TRAINING_ONLY_FREEZE_AUTHORIZED_NO_LOCKED_TEST_ACCESS"),
        "seed": (CONFIG["seed"], 20261221),
        "fold_seed": (CONFIG["fold_seed"], 42),
        "dataset_revision": (CONFIG["dataset_revision"], "dcec0d2c7fb2e8902b54f5b0245e847667937ea4"),
        "official_neurobolt_revision": (CONFIG["official_neurobolt_revision"], "b51b966516a9b0c0a87e6ee6a7b997101a443394"),
        "p0_role_manifest_sha256": (CONFIG["p0_role_manifest_sha256"], "dc542c4fd490ddb9304e3060a8611cabe709d2770369dbe9fcfdd4e1dc9bc120"),
        "support_frames_inclusive": (CONFIG["support_frames_inclusive"], [33, 533]),
        "support_frame_count": (CONFIG["support_frame_count"], 501),
        "budgets": (CONFIG["budgets"], [720, 1440]),
        "n_participants": (CONFIG["n_participants"], [3, 9]),
        "draws": (CONFIG["draws"], 12),
        "universes": (CONFIG["universes"], 4),
        "families": (CONFIG["families"], ["band_power", "pretrained_cbramod"]),
        "arms": (CONFIG["arms"], ["A_selected_alpha", "C_fixed_complexity"]),
        "expected_canonical_allocations": (CONFIG["expected_canonical_allocations"], 192),
        "expected_dataset_family_combinations": (CONFIG["expected_dataset_family_combinations"], 384),
        "expected_outer_fit_configurations": (CONFIG["expected_outer_fit_configurations"], 768),
        "expected_arm_a_configurations": (CONFIG["expected_arm_a_configurations"], 384),
        "expected_arm_c_fixed_configurations": (CONFIG["expected_arm_c_fixed_configurations"], 384),
        "expected_arm_a_inner_partitions": (CONFIG["expected_arm_a_inner_partitions"], 1152),
        "placement": (CONFIG["placement"], "fullsup"),
        "allocation_policy": (CONFIG["allocation_policy"], "bibd"),
        "fixed_complexity_fraction": (CONFIG["fixed_complexity_fraction"], 0.01),
        "resource_cpu_max": (CONFIG["resource_limits"]["cpu_core_hours_max"], 8.0),
        "resource_storage_max": (CONFIG["resource_limits"]["peak_private_storage_bytes_max"], 5000000000),
        "training_role_only": (CONFIG["public_private_boundary"]["training_role_only"], True),
        "development_read": (CONFIG["public_private_boundary"]["development_read"], False),
        "locked_test_read": (CONFIG["public_private_boundary"]["locked_test_read"], False),
    }
    mismatches = {k: {"config": a, "expected": b} for k, (a, b) in checks.items() if a != b}
    if mismatches:
        raise RuntimeError(f"P5B0_CONFIG.json invariant mismatch: {mismatches}")
    tol_expected = {
        "scaler_max_abs": 1e-10, "coef_max_abs": 1e-6, "intercept_max_abs": 1e-8,
        "prediction_max_abs": 1e-5, "prediction_max_rel": 1e-5,
        "selection_curve_max_abs": 1e-6, "selected_alpha_exact": True,
        "effective_df_max_abs": 1e-8, "complexity_target_max_rel": 1e-6,
        "alpha_norm_max_rel": 1e-7, "reference_variance_max_abs": 1e-10,
        "reference_variance_max_rel": 1e-10, "artifact_hash_exact": True,
    }
    if TOLERANCES != tol_expected:
        raise RuntimeError("predeclared tolerance mismatch from frozen expected set")
    if not EVALUATION_CONFIG_PATH.is_file():
        raise FileNotFoundError("P5B0_EVALUATION_CONFIG.json missing")
    eval_cfg = json_read(EVALUATION_CONFIG_PATH)
    if eval_cfg.get("stage") != "P5-B1" or "PROHIBITED" not in str(eval_cfg.get("locked_test_access", "")) or eval_cfg.get("status") != "PROPOSED_NOT_AUTHORIZED_LOCKED_TEST_ACCESS_PROHIBITED":
        raise RuntimeError("evaluation freeze config is not a non-authorized P5-B1 proposal")
    return {"passed": True, "checked_fields": len(checks) + len(tol_expected) + 3}


def _check_no_default_p5b1_authorization() -> dict[str, Any]:
    forbidden = [
        "p5b1_authorization_private.json",
        "p5b1_readiness_receipt_private.json",
        "p5b1_locked_test_allowlist_private.json",
    ]
    present = [name for name in forbidden if (PRIVATE_ROOT / name).exists()]
    if present:
        raise PermissionError(f"unexpected P5-B1 authorization material present during P5-B0: {present}")
    return {"passed": True, "present": []}


def run_verify(write_readiness: bool = True) -> dict[str, Any]:
    start_wall = time.monotonic()
    start_cpu = time.process_time()
    tests = _run_unittest()
    compile_result = _compile_all()
    config_check = _verify_config()
    PRIVATE_ROOT.mkdir(parents=True, exist_ok=True)
    os.chmod(PRIVATE_ROOT, 0o700)
    READINESS_DIR.mkdir(parents=True, exist_ok=True)
    os.chmod(READINESS_DIR, 0o700)
    auth_absent = _check_no_default_p5b1_authorization()
    # Real training-role preflight via the verified loader + dedicated P5 guard.
    manifest_name = f"training_manifest_preflight_{uuid.uuid4().hex[:10]}_private.json"
    scans, guarded = load_training_scans_guarded(READINESS_DIR / manifest_name, allowed_root=PRIVATE_ROOT)
    manifest = guarded["manifest"]
    guard_info = guarded["guard"]
    scans_by_id = {str(s.scan_id): s for s in scans}
    folds = ordered_folds(scans)
    p0_folds = manifest.get("folds", [])
    if len(p0_folds) != len(folds):
        raise ValueError("P0 fold count mismatch")
    for idx, ((fit_ids, held_ids), p0fold) in enumerate(zip(folds, p0_folds)):
        if isinstance(p0fold, dict):
            p0_train, p0_val = p0fold.get("train", []), p0fold.get("validation", [])
        else:
            p0_train, p0_val = p0fold[0], p0fold[1]
        if (
            {str(scans_by_id[s].participant) for s in fit_ids} != {str(scans_by_id[s].participant) for s in p0_train if s in scans_by_id}
            or {str(scans_by_id[s].participant) for s in held_ids} != {str(scans_by_id[s].participant) for s in p0_val if s in scans_by_id}
        ):
            raise ValueError(f"P0 fold participant partition differs in universe {idx}")
    design = verify_design(folds, scans)
    allocations = build_allocations(folds, scans)
    ref = training_reference_variances(scans_by_id, folds)
    # Exact expected storage and preflight metadata/variances sizes.
    storage = expected_storage_estimate()
    alloc_doc = {
        "schema": "p5b0-allocations-private-v1",
        "config_sha256": sha256_file(CONFIG_PATH),
        "counts": {"canonical_allocations": len(allocations), "universes": int(UNIVERSES), "draws": int(DRAWS)},
        "allocations": allocations,
    }
    alloc_bytes = len((json.dumps(alloc_doc, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    ref_buf = io.BytesIO()
    np.savez(ref_buf, **ref["arrays"])
    ref_npz_bytes = len(ref_buf.getvalue())
    manifest_bytes = (READINESS_DIR / manifest_name).stat().st_size
    # Fit metadata upper bound remains conservative; add exact preflight sizes.
    planned_upper = int(storage["planned_total_upper_bound_bytes"]) + max(0, alloc_bytes - int(storage["components_upper_bound"]["allocations_json"])) + max(0, ref_npz_bytes - int(storage["components_upper_bound"]["reference_variances_npz"]))
    if planned_upper > PEAK_STORAGE_BYTES_MAX:
        raise MemoryError("planned storage exceeds 5,000,000,000-byte cap")
    storage.update({
        "preflight_allocations_json_bytes_exact": int(alloc_bytes),
        "preflight_reference_variances_npz_bytes_exact": int(ref_npz_bytes),
        "preflight_training_manifest_bytes": int(manifest_bytes),
        "planned_total_upper_bound_bytes": int(planned_upper),
    })
    freeze = freeze_digest()
    code_hashes = training_code_hashes()
    protocol_hashes = protocol_binding_hashes()
    tests_count = tests["test_count"]
    code_hours = (time.process_time() - start_cpu) / 3600.0
    receipt = {
        "schema": READINESS_SCHEMA,
        "stage": "P5-B0",
        "created_utc_epoch": time.time(),
        "starting_commit": CONFIG["starting_commit"],
        "branch": "codex/t0-transfer",
        "worktree": str(Path(__file__).resolve().parents[3].relative_to(Path(__file__).resolve().parents[5])),
        "dataset_revision": DATASET_REVISION,
        "official_neurobolt_revision": OFFICIAL_NEUROBOLT_REVISION,
        "p0_role_manifest_sha256": P0_ROLE_MANIFEST_SHA256,
        "training_only": True,
        "locked_test_access": False,
        "development_access": False,
        "scientific_outcomes_examined_for_gate": False,
        "code_sha256": code_hashes,
        "protocol_sha256": protocol_hashes,
        "freeze_digest": freeze,
        "data_manifest": {
            **training_manifest_public_summary(manifest),
            "manifest_file": str((READINESS_DIR / manifest_name).resolve()),
            "manifest_sha256": sha256_file(READINESS_DIR / manifest_name),
            "manifest_bytes": int(manifest_bytes),
            "guard": guard_info,
        },
        "design": design,
        "storage_estimate": storage,
        "tolerances_predeclared": TOLERANCES,
        "resource_limits": CONFIG["resource_limits"],
        "checks": {
            "unit_regression_tests": tests,
            "compile_all": compile_result,
            "config_consistency": config_check,
            "p5b1_default_authorization_absent": auth_absent,
            "design_verification": {"passed": True, "allocations": 192, "outer_configs": 768, "inner_partitions": 1152},
            "training_role_preflight": {"passed": True, **guard_info, "records_sha256": scan_records_sha256(manifest)},
            "storage_estimate": {"passed": True, "planned_total_upper_bound_bytes": int(planned_upper), "cap_bytes": int(PEAK_STORAGE_BYTES_MAX)},
        },
        "readiness_verdict": "PASS",
        "parent_wall_seconds": float(time.monotonic() - start_wall),
        "parent_cpu_seconds": float(time.process_time() - start_cpu),
        "max_rss_kb_parent": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
    }
    receipt_path = READINESS_DIR / f"readiness_{freeze[:12]}.json"
    if receipt_path.exists():
        raise FileExistsError(f"fresh readiness receipt already exists: {receipt_path}")
    if write_readiness:
        write_json(receipt_path, receipt, mode=0o600)
    out = dict(receipt)
    out["_path"] = str(receipt_path)
    out["_sha256"] = sha256_file(receipt_path) if write_readiness else None
    print(
        f"P5-B0 verify PASS: tests={tests_count} compile={compile_result['count']} "
        f"design=(192/768/1152) readiness_sha256={out['_sha256']} "
        f"planned_storage_bytes={planned_upper} cpu_seconds={receipt['parent_cpu_seconds']:.3f}",
        flush=True,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    run_verify(write_readiness=not args.no_write)


if __name__ == "__main__":
    main()
