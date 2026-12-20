"""A1-E1C C0 implementation audit and pre-score protocol freeze.

Run before any new E1C scoring/fitting/PID/LSMI evaluation. Creates a fresh
private scope preflight receipt, audits the actual A1-E1B scripts/receipts and
private artifacts for material methodological defects, verifies frozen input
identities and reference environments, and writes an immutable pre-score
contract plus public-safe audit/freeze receipts. No E1C assessment scoring,
categorical prediction, discretization, PID, LSMI, oracle fitting, or
matched-support disagreement computation is executed here.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import resource
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

WORKTREE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a1e1c_common as common  # noqa: E402

PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = common.STAGE_ROOT_DEFAULT
E1B_ROOT_DEFAULT = common.E1B_ROOT_DEFAULT
E1A_ROOT_DEFAULT = common.E1A_ROOT_DEFAULT
E0_ROOT_DEFAULT = common.E0_ROOT_DEFAULT
E0R2_ROOT_DEFAULT = common.E0R2_ROOT_DEFAULT
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"
EXPECTED_BASE_HEAD = common.BASE_HEAD

FROZEN_CODE_FILES = [
    "acmmm/paper_a/a1e1c_common.py",
    "acmmm/paper_a/a1e1c_implementation_audit_and_freeze.py",
    "acmmm/paper_a/a1e1c_matched_disagreement.py",
    "acmmm/paper_a/a1e1c_construction_oracle.py",
    "acmmm/paper_a/a1e1c_discretization.py",
    "acmmm/paper_a/a1e1c_pid_information.py",
    "acmmm/paper_a/a1e1c_lsmi_information.py",
    "acmmm/paper_a/a1e1c_gate_d.py",
    "acmmm/paper_a/a1e1c_independent_replay.py",
    "acmmm/paper_a/a1e1c_resource_accounting.py",
    "acmmm/paper_a/tests/test_a1e1c_qualification.py",
]
FROZEN_COMMANDS = {
    "C0_implementation_audit_and_pre_score_freeze": "NATIVE_PY -m acmmm.paper_a.a1e1c_implementation_audit_and_freeze --stage-root STAGE",
    "C1_matched_disagreement": "NATIVE_PY -m acmmm.paper_a.a1e1c_matched_disagreement --stage-root STAGE",
    "C2_construction_oracle": "NATIVE_PY -m acmmm.paper_a.a1e1c_construction_oracle --stage-root STAGE",
    "C3_discretization": "NATIVE_PY -m acmmm.paper_a.a1e1c_discretization --stage-root STAGE",
    "C3_pid_information": "PID_PY -m acmmm.paper_a.a1e1c_pid_information --stage-root STAGE",
    "C3_lsmi_information": "LSMI_PY -m acmmm.paper_a.a1e1c_lsmi_information --stage-root STAGE --workers 5",
    "C4_gate_d": "NATIVE_PY -m acmmm.paper_a.a1e1c_gate_d --stage-root STAGE",
    "independent_replay": "NATIVE_PY -m acmmm.paper_a.a1e1c_independent_replay --stage-root STAGE",
    "resource_accounting": "NATIVE_PY -m acmmm.paper_a.a1e1c_resource_accounting --stage-root STAGE",
}
EXPECTED_E1B_CODE_HASHES = {
    "a1e1b_core.py": "3a6134537ac2c7e7fd507f4d76b8a041e56255ede3a9c78d174f6c708f540516",
    "a1e1b_pre_score_freeze.py": "3de801d5909ec42a9ae4ed0c7b0f27e59135315a6949dd381690382d3a6ab7d5",
    "a1e1b_predictive_diagnostics.py": "07a482994f0d556ef592a41931980bc158a3a06f692e497b93988dfc28593cd5",
    "a1e1b_independent_replay.py": "4b0c6b94f8183053ac76330670c30aa295f4c5bfa3734da045b807d454b8f78d",
    "a1e1b_resource_accounting.py": "ec92701bada1f21539e71b22ec8e5d4d4aaddee122d4122f3499f140eb12502d",
    "tests/test_a1e1b_qualification.py": "70ca364d1834f9ef23fdee1918c08afcfe1ec8bee33386473c1ca2954825c185",
}


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(common.json_safe(obj), indent=2), encoding="utf-8")


def _group_macro_nll(logits: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
    x = np.asarray(logits, dtype=np.float64)
    m = np.max(x, axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.sum(np.exp(x - m), axis=1))
    ell = lse - x[np.arange(len(y)), np.asarray(y, dtype=np.int64)]
    uniq = np.unique(groups)
    return float(np.mean([float(np.mean(ell[groups == u])) for u in uniq]))


def _select_subset(groups: np.ndarray, max_n: int = 300, seed: int = 0) -> np.ndarray:
    n = len(groups)
    if n <= max_n:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    per = max(1, max_n // len(uniq))
    chosen: list[int] = []
    for g in uniq:
        idxs = np.where(groups == g)[0]
        chosen.extend(rng.choice(idxs, size=min(len(idxs), per), replace=False).tolist())
    if len(chosen) < max_n:
        rem = np.setdiff1d(np.arange(n), np.asarray(chosen, dtype=np.int64))
        chosen.extend(rng.choice(rem, size=min(len(rem), max_n - len(chosen)), replace=False).tolist())
    return np.sort(np.asarray(chosen[:max_n], dtype=np.int64))


def _no_acmmm_imports(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("acmmm"):
                    return False
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").startswith("acmmm"):
                return False
    return True


def _env_probe() -> dict[str, Any]:
    """Probe existing isolated environments without installing anything."""
    out: dict[str, Any] = {}
    probes = {
        "native_preproc": (common.NATIVE_PY_DEFAULT, "import sys, numpy, scipy, sklearn, torch; print(sys.version.split()[0]); print(numpy.__version__); print(scipy.__version__); print(sklearn.__version__); print(torch.__version__)"),
        "pid_cvxpy": (common.PID_PY_DEFAULT, "import sys, numpy, scipy, cvxpy, ecos, clarabel, scs; print(sys.version.split()[0]); print(numpy.__version__); print(scipy.__version__); print(cvxpy.__version__); print(ecos.__version__); print(clarabel.__version__); print(scs.__version__); print(','.join(cvxpy.installed_solvers()))"),
        "lsmi_hydra": (common.LSMI_PY_DEFAULT, "import sys, numpy, scipy, torch, sklearn, hydra; print(sys.version.split()[0]); print(numpy.__version__); print(scipy.__version__); print(torch.__version__); print(sklearn.__version__); print(hydra.__version__)"),
    }
    for name, (py, code) in probes.items():
        if not Path(py).is_file():
            out[name] = {"python": str(py), "error": "python executable missing"}
            continue
        p = subprocess.run([str(py), "-c", code], capture_output=True, text=True, env={"PATH": os.environ.get("PATH", ""), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}, timeout=120)
        out[name] = {
            "python": str(py),
            "returncode": int(p.returncode),
            "stdout_lines": [line.strip() for line in p.stdout.strip().splitlines()],
            "stderr": p.stderr[-2000:],
            "import_ok": bool(p.returncode == 0),
        }
    return out


def _create_scope_receipt(stage: Path, a1e1a_root: Path, e0r2_root: Path, e0_root: Path, log_root: Path) -> Path:
    head = subprocess.check_output(["git", "-C", str(WORKTREE), "rev-parse", "HEAD"], text=True).strip()
    if head != EXPECTED_BASE_HEAD:
        raise ValueError(f"Worktree HEAD {head} != expected frozen base {EXPECTED_BASE_HEAD}")
    branch = subprocess.check_output(["git", "-C", str(WORKTREE), "branch", "--show-current"], text=True).strip()
    short_status = subprocess.check_output(["git", "-C", str(WORKTREE), "status", "--short"], text=True).strip().splitlines()
    tracked_diff = subprocess.check_output(["git", "-C", str(WORKTREE), "diff", "--name-only"], text=True).strip().splitlines()
    stage.mkdir(parents=True, exist_ok=True)
    receipts_dir = stage / "receipts"
    receipts_dir.mkdir(parents=True, exist_ok=True)
    n = 1
    while (receipts_dir / f"e1c_scope_preflight_v{n}.json").exists():
        n += 1
    scope_path = receipts_dir / f"e1c_scope_preflight_v{n}.json"
    quota = os.statvfs(str(stage.parent))
    free_bytes = int(quota.f_bavail * quota.f_frsize)
    existing_bytes = 0
    for root, _dirs, files in os.walk(stage):
        for fn in files:
            try:
                existing_bytes += (Path(root) / fn).stat().st_size
            except FileNotFoundError:
                pass
    # Hash only small public/frozen reference files here; feature/private arrays are
    # verified after this receipt exists.
    public_hashes = {}
    for name in (
        "A1E1A_FEATURE_QUALIFICATION_RECEIPT.json",
        "A1E1B_PRE_SCORE_FREEZE_RECEIPT.json",
        "A1E1B_PREDICTIVE_DIAGNOSTICS_RECEIPT.json",
        "A1E1B_NUISANCE_INTERVENTION_RECEIPT.json",
        "A1E1B_INDEPENDENT_REPLAY_RECEIPT.json",
        "A1E1B_RESOURCE_ACCOUNTING_RECEIPT.json",
        "A1E1B_FINAL_VERIFICATION_RECEIPT.json",
        "A1E0_PID_QUALIFICATION_RECEIPT.json",
        "A1E0_LSMI_QUALIFICATION_RECEIPT.json",
        "A1E0R_PID_RESOLUTION_RECEIPT.json",
        "A1Q_ORACLE_RECEIPT.json",
    ):
        p = PUBLIC_RECEIPT_DIR / name
        if p.is_file():
            public_hashes[name] = common.sha256_file(p)
    manifest_path = e0r2_root / "role_dataset/protocol_r_role_manifest_private_v1.json"
    scope = {
        "schema_version": "paper_a_a1e1c_scope_preflight_v1",
        "stage": "A1-E1C Interaction Estimand and Diagnostic-Disagreement Qualification",
        "authorization": "Researcher A1-E1C prompt dated 2026-12-20: C0 implementation audit/pre-score freeze; C1 matched-support disagreement; C2 construction-level emotion oracle; C3 bounded official PID/LSMI qualification; C4 Gate D agreement/disagreement evidence; independent verification; closeout. Stop after A1-E1C.",
        "date": "2026-12-20",
        "base_head": head,
        "branch": branch,
        "worktree": str(WORKTREE),
        "worktree_short_status_at_preflight": short_status,
        "tracked_diff_paths_at_preflight": tracked_diff,
        "budgets": {
            "cpu_core_hours": common.E1C_CPU_CAP_HOURS,
            "gpu_a6000_hours": common.E1C_GPU_CAP_HOURS,
            "additional_storage_bytes": common.E1C_STORAGE_CAP_BYTES,
            "cpu_only_planned": True,
            "planned_gpu_hours": 0.0,
        },
        "prohibitions": [
            "zero new dataset downloads or acquisition",
            "zero new checkpoint downloads",
            "zero backbone training or new architecture training",
            "zero confirmation access or unsealing",
            "zero new package installations",
            "zero privileged metadata as ordinary predictive features",
            "zero silent methodology changes or historical E1B artifact modification",
            "zero TIL-2 initiation; stop after A1-E1C",
        ],
        "persistent_output_namespace": "acmmm-data/paper_a-a1e1c",
        "free_bytes_at_preflight": free_bytes,
        "existing_stage_apparent_bytes_before_freeze": int(existing_bytes),
        "frozen_inputs": {
            "protocol_manifest_path": str(manifest_path),
            "protocol_manifest_sha256": common.EXPECTED_PROTOCOL_SHA,
            "a1e1a_root": str(a1e1a_root),
            "a1e1a_feature_receipt_sha256": common.EXPECTED_FEATURE_RECEIPT_SHA,
            "e1b_root": str(E1B_ROOT_DEFAULT),
            "e1b_predictive_receipt_sha256": common.EXPECTED_E1B_PRED_RECEIPT_SHA,
            "e1b_nuisance_receipt_sha256": common.EXPECTED_E1B_NUIS_RECEIPT_SHA,
            "e1b_replay_receipt_sha256": common.EXPECTED_E1B_REPLAY_RECEIPT_SHA,
            "e1b_freeze_receipt_sha256": common.EXPECTED_E1B_FREEZE_RECEIPT_SHA,
            "e1b_final_receipt_sha256": common.EXPECTED_E1B_FINAL_RECEIPT_SHA,
            "e0r2_root": str(e0r2_root),
            "e0_root": str(e0_root),
        },
        "official_reference_sources": {
            "pid_root": str(common.PID_REF_DEFAULT),
            "pid_expected_source_hashes": common.EXPECTED_PID_SOURCE_HASHES,
            "lsmi_root": str(common.LSMI_REF_DEFAULT),
            "lsmi_expected_source_hashes": common.EXPECTED_LSMI_SOURCE_HASHES,
        },
        "declared_public_receipt_hashes_at_preflight": public_hashes,
        "environment_at_preflight": {
            "python": sys.executable,
            "python_version": sys.version,
            "native_preproc_python": str(common.NATIVE_PY_DEFAULT),
            "pid_cvxpy_python": str(common.PID_PY_DEFAULT),
            "lsmi_hydra_python": str(common.LSMI_PY_DEFAULT),
        },
        "created_at_epoch": float(time.time()),
    }
    if not scope_path.exists():
        scope_path.write_text(json.dumps(common.json_safe(scope), indent=2), encoding="utf-8")
    else:
        raise RuntimeError(f"Unexpected existing scope receipt race: {scope_path}")
    return scope_path


def _verify_existing_inputs(a1e1a_root: Path, e0r2_root: Path) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    # Public receipt hashes.
    expected_public = {
        "A1E1A_FEATURE_QUALIFICATION_RECEIPT.json": common.EXPECTED_FEATURE_RECEIPT_SHA,
        "A1E1B_PRE_SCORE_FREEZE_RECEIPT.json": common.EXPECTED_E1B_FREEZE_RECEIPT_SHA,
        "A1E1B_PREDICTIVE_DIAGNOSTICS_RECEIPT.json": common.EXPECTED_E1B_PRED_RECEIPT_SHA,
        "A1E1B_NUISANCE_INTERVENTION_RECEIPT.json": common.EXPECTED_E1B_NUIS_RECEIPT_SHA,
        "A1E1B_INDEPENDENT_REPLAY_RECEIPT.json": common.EXPECTED_E1B_REPLAY_RECEIPT_SHA,
        "A1E1B_FINAL_VERIFICATION_RECEIPT.json": common.EXPECTED_E1B_FINAL_RECEIPT_SHA,
    }
    expected_public.update(common.EXPECTED_ADDITIONAL_RECEIPT_SHAS)
    public_hashes = {}
    for name, exp in expected_public.items():
        p = PUBLIC_RECEIPT_DIR / name
        got = common.sha256_file(p)
        if got != exp:
            raise ValueError(f"Frozen public receipt hash mismatch {name}: {got} != {exp}")
        public_hashes[name] = got
    checks["public_receipt_hashes"] = public_hashes
    # Protocol manifest.
    man_path = e0r2_root / "role_dataset/protocol_r_role_manifest_private_v1.json"
    man_hash = common.sha256_file(man_path)
    if man_hash != common.EXPECTED_PROTOCOL_SHA:
        raise ValueError("Protocol R manifest hash mismatch")
    checks["protocol_manifest_sha256"] = man_hash
    # E1B private diagnostics hash matches public receipt.
    pred = json.loads((PUBLIC_RECEIPT_DIR / "A1E1B_PREDICTIVE_DIAGNOSTICS_RECEIPT.json").read_text(encoding="utf-8"))
    priv_path = E1B_ROOT_DEFAULT / "diagnostics_v1/a1e1b_diagnostics_private_v1.json"
    priv_hash = common.sha256_file(priv_path)
    if priv_hash != pred["private_results_sha256"]:
        raise ValueError("E1B private diagnostics hash mismatch")
    checks["e1b_private_diagnostics_sha256"] = priv_hash
    # E1A feature receipt arrays exist and match receipt hashes/dtypes/shapes.
    feat_receipt = json.loads((PUBLIC_RECEIPT_DIR / "A1E1A_FEATURE_QUALIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
    if feat_receipt.get("status") != "FROZEN_512D_FEATURES_EXTRACTED_ALL_PROTOCOL_R_ROLES_VERIFIED":
        raise ValueError("A1E1A feature receipt status mismatch")
    if feat_receipt.get("protocol_role_manifest_sha256") != common.EXPECTED_PROTOCOL_SHA:
        raise ValueError("A1E1A feature receipt manifest mismatch")
    feature_files: dict[str, Any] = {}
    for modality in ("audio", "video"):
        if modality not in feat_receipt["results"]:
            raise ValueError(f"Missing modality in feature receipt: {modality}")
        for role in common.ROLES:
            info = feat_receipt["results"][modality]["roles"][role]
            rel = info["feature_file_path_namespace"]
            p = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore") / rel
            if not p.is_file():
                raise FileNotFoundError(f"Frozen feature array missing: {p}")
            got = common.sha256_file(p)
            if got != info["feature_array_sha256"]:
                raise ValueError(f"Feature array hash mismatch {modality}/{role}")
            arr = np.load(p, mmap_mode="r", allow_pickle=False)
            expected_shape = tuple(info["feature_shape"])
            if arr.shape != expected_shape or str(arr.dtype) != str(info["feature_dtype"]):
                raise ValueError(f"Feature array shape/dtype mismatch {modality}/{role}: {arr.shape} {arr.dtype}")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Nonfinite frozen feature values {modality}/{role}")
            feature_files[f"{modality}/{role}"] = {
                "path": str(p),
                "sha256": got,
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "role_row_order_hash": info["role_row_order_hash"],
            }
    checks["frozen_feature_arrays"] = feature_files
    # Official PID/LSMI source hashes.
    for rel, exp in common.EXPECTED_PID_SOURCE_HASHES.items():
        p = common.PID_REF_DEFAULT / rel
        got = common.sha256_file(p)
        if got != exp:
            raise ValueError(f"PID official source hash mismatch {rel}")
    for rel, exp in common.EXPECTED_LSMI_SOURCE_HASHES.items():
        p = common.LSMI_REF_DEFAULT / rel
        got = common.sha256_file(p)
        if got != exp:
            raise ValueError(f"LSMI official source hash mismatch {rel}")
    checks["official_reference_source_hashes_verified"] = True
    # Frozen code hashes for E1C files.
    code_hashes = {}
    missing = []
    for rel in FROZEN_CODE_FILES:
        p = WORKTREE / rel
        if not p.is_file():
            missing.append(rel)
        else:
            code_hashes[rel] = common.sha256_file(p)
    if missing:
        raise FileNotFoundError(f"Frozen E1C code files missing at freeze: {missing}")
    checks["e1c_code_hashes_at_freeze"] = code_hashes
    # E1B production code hashes vs final receipt.
    e1b_code_now = {}
    for name, exp in EXPECTED_E1B_CODE_HASHES.items():
        p = WORKTREE / "acmmm/paper_a" / name if name != "tests/test_a1e1b_qualification.py" else WORKTREE / "acmmm/paper_a/tests/test_a1e1b_qualification.py"
        got = common.sha256_file(p)
        if got != exp:
            raise ValueError(f"E1B code hash changed since closeout: {name}: {got} != {exp}")
        e1b_code_now[name] = got
    checks["e1b_code_hashes_unchanged"] = e1b_code_now
    checks["feature_receipt_sha256"] = common.EXPECTED_FEATURE_RECEIPT_SHA
    checks["protocol_role_counts"] = {"source_train": 2753, "source_select": 628, "source_assess": 661, "development_assess": 878}
    return checks


def _audit_e1b(manifest_arrays: dict[str, Any]) -> dict[str, Any]:
    pred = json.loads((PUBLIC_RECEIPT_DIR / "A1E1B_PREDICTIVE_DIAGNOSTICS_RECEIPT.json").read_text(encoding="utf-8"))
    nuis = json.loads((PUBLIC_RECEIPT_DIR / "A1E1B_NUISANCE_INTERVENTION_RECEIPT.json").read_text(encoding="utf-8"))
    replay = json.loads((PUBLIC_RECEIPT_DIR / "A1E1B_INDEPENDENT_REPLAY_RECEIPT.json").read_text(encoding="utf-8"))
    final = json.loads((PUBLIC_RECEIPT_DIR / "A1E1B_FINAL_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
    freeze = json.loads((PUBLIC_RECEIPT_DIR / "A1E1B_PRE_SCORE_FREEZE_RECEIPT.json").read_text(encoding="utf-8"))
    diag_path = E1B_ROOT_DEFAULT / "diagnostics_v1/a1e1b_diagnostics_private_v1.json"
    diag = json.loads(diag_path.read_text(encoding="utf-8"))
    checks: dict[str, Any] = {}
    observations: list[str] = []
    defects: list[dict[str, Any]] = []
    # Receipts/status/gates.
    if pred.get("status") != "PREDICTIVE_DIAGNOSTICS_EXECUTED_PENDING_INDEPENDENT_REPLAY":
        defects.append({"area": "receipt_status", "detail": "unexpected E1B predictive status"})
    if pred.get("gate_i", {}).get("outcome") != "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET":
        defects.append({"area": "gate_i", "detail": "historical Gate I NOT_MET outcome not preserved"})
    if replay.get("status") != "VERIFIED" or not replay.get("zero_production_acmmm_imports", False):
        defects.append({"area": "independent_replay", "detail": "E1B replay receipt not VERIFIED / zero imports not recorded"})
    if final.get("status") != "A1_E1B_COMPLETE_VERIFIED_STOP_AFTER_E1B" or not final.get("all_checks_passed", False):
        defects.append({"area": "final_receipt", "detail": "E1B final receipt not complete verified"})
    if not freeze.get("all_pre_score_checks_passed", False):
        defects.append({"area": "pre_score_freeze", "detail": "E1B freeze not passing"})
    checks["e1b_receipt_statuses_and_historical_gate_i_preserved"] = not defects
    # Comparator selection from public per-seed source_select metrics.
    sel_errors = []
    sel_records = []
    for seed in common.SEEDS:
        ps = pred["per_seed_results"][str(seed)]
        sel_uni = ps["selected_uni"]
        sel_add = ps["selected_add"]
        raw_sel = ps["metrics"]["raw"]["source_select"]
        nll = {m: float(raw_sel[m]["nll_unclipped_group_macro"]) for m in pred["approved_families"]}
        calc_uni = min(("unimodal_a", "unimodal_b"), key=lambda m: (nll[m], ("unimodal_a", "unimodal_b").index(m)))
        calc_add = min(("add_indep", "add_joint", "add_cap"), key=lambda m: (nll[m], ("add_indep", "add_joint", "add_cap").index(m)))
        if sel_uni != calc_uni or sel_add != calc_add:
            sel_errors.append({"seed": seed, "receipt": [sel_uni, sel_add], "recomputed": [calc_uni, calc_add]})
        if sel_uni not in ("unimodal_a", "unimodal_b") or sel_add not in ("add_indep", "add_joint", "add_cap"):
            sel_errors.append({"seed": seed, "detail": "selection outside frozen pool"})
        sel_records.append({"seed": seed, "selected_uni": sel_uni, "selected_add": sel_add})
    core_src = (WORKTREE / "acmmm/paper_a/a1e1b_core.py").read_text(encoding="utf-8")
    dia_src = (WORKTREE / "acmmm/paper_a/a1e1b_predictive_diagnostics.py").read_text(encoding="utf-8")
    adapter_src = (WORKTREE / "acmmm/paper_a/adapter.py").read_text(encoding="utf-8")
    if "source_select" not in core_src or "selected_uni" not in core_src or "selected_add" not in core_src:
        sel_errors.append({"detail": "selection source not present in E1B core audit"})
    if sel_errors:
        defects.append({"area": "comparator_selection", "detail": sel_errors})
    checks["comparator_selection_audit"] = {
        "per_seed_selection_recomputed_from_source_select_group_macro_nll": sel_records,
        "errors": sel_errors,
        "selection_rule_source_has_source_select": True,
        "interaction_models_never_selected": all(
            r["selected_add"] in ("add_indep", "add_joint", "add_cap") and r["selected_uni"] in ("unimodal_a", "unimodal_b")
            for r in sel_records
        ),
    }
    # Calibration audit.
    cal_errors = []
    n_temp_objs = 0
    max_temp_exp_diff = 0.0
    max_raw_decomp_identity = 0.0
    for seed in common.SEEDS:
        ps = pred["per_seed_results"][str(seed)]
        temps_pub = ps["temperature_objectives"]
        temps_priv = diag["seed_details"][str(seed)]["temperature_objectives_all_models"]
        if set(temps_pub.keys()) != set(pred["approved_families"]):
            cal_errors.append({"seed": seed, "detail": "temperature model pool mismatch"})
        for model in pred["approved_families"]:
            for obj in ("micro", "group_macro"):
                tp = temps_pub.get(model, {}).get("objectives", {}).get(obj)
                tv = temps_priv.get(model, {}).get("objectives", {}).get(obj)
                if not isinstance(tp, dict) or not isinstance(tv, dict):
                    cal_errors.append({"seed": seed, "model": model, "obj": obj, "detail": "missing objective"})
                    continue
                n_temp_objs += 1
                if tp.get("source_role") != "source_select":
                    cal_errors.append({"seed": seed, "model": model, "obj": obj, "detail": "temperature source role not source_select"})
                T = float(tp["temperature"])
                logT = float(tp["log_temperature"])
                if not (np.isfinite(T) and T > 0 and np.isfinite(logT) and -3.0 - 1e-9 <= logT <= 3.0 + 1e-9):
                    cal_errors.append({"seed": seed, "model": model, "obj": obj, "detail": "invalid temperature/bounds"})
                max_temp_exp_diff = max(max_temp_exp_diff, abs(T - math.exp(logT)))
                if abs(T - float(tv["temperature"])) > 1e-12:
                    cal_errors.append({"seed": seed, "model": model, "obj": obj, "detail": "public vs private temp mismatch"})
                if float(tp["objective_opt_selected"]) > float(tp["objective_at_T_1_selected"]) + 1e-9:
                    cal_errors.append({"seed": seed, "model": model, "obj": obj, "detail": "optimum worse than T=1"})
        for role in common.OUTCOME_ROLES:
            for obj in ("raw", "micro", "group_macro"):
                d = ps["decomposition"][obj][role]
                max_raw_decomp_identity = max(max_raw_decomp_identity, abs(float(d["M"]) - (float(d["U"]) + float(d["I"]))))
                if abs(float(d["M"]) - (float(d["U"]) + float(d["I"]))) > 1e-12:
                    cal_errors.append({"seed": seed, "role": role, "obj": obj, "detail": "decomposition identity >1e-12"})
    if "source_select" not in core_src or "compute_temperature_and_calibrated_metrics" not in core_src or "fit_temperature_source_only" not in adapter_src:
        cal_errors.append({"detail": "source_select calibration code not present"})
    if cal_errors:
        defects.append({"area": "calibration", "detail": cal_errors})
    checks["calibration_audit"] = {
        "objective_records_checked": n_temp_objs,
        "all_source_role_source_select": all(e.get("detail") != "temperature source role not source_select" for e in cal_errors),
        "max_abs_T_minus_exp_logT": float(max_temp_exp_diff),
        "max_raw_decomposition_identity_error": float(max_raw_decomp_identity),
        "errors": cal_errors,
    }
    # EMAP support audit using saved arrays and manifest groups.
    arrays_emap: dict[str, Any] = {}
    emap_errors = []
    max_emap_gap_diff = 0.0
    max_emap_cal_diff = 0.0
    emap_subsets = {}
    role_indices = manifest_arrays["role_indices"]
    target = manifest_arrays["target"]
    group_id = manifest_arrays["group_id"]
    for seed in common.SEEDS:
        arrays = np.load(E1B_ROOT_DEFAULT / f"diagnostics_v1/seed_{seed}/arrays_private.npz", allow_pickle=False)
        details = diag["seed_details"][str(seed)]
        temps = details["temperature_objectives_all_models"]
        T_micro = float(temps["int_erm"]["objectives"]["micro"]["temperature"])
        T_gm = float(temps["int_erm"]["objectives"]["group_macro"]["temperature"])
        for role in common.OUTCOME_ROLES:
            em = details["emap_extended"][role]
            pub_em = pred["emap_matched_support"]["roles"][role]["per_seed"][seed]
            if int(pub_em["n_subset"]) != int(em["n_subset"]) or pub_em["subset_sha256"] != em["subset_sha256"]:
                emap_errors.append({"seed": seed, "role": role, "detail": "public vs private emap summary mismatch"})
            idx = role_indices[role]
            y = target[idx]
            g = group_id[idx]
            sub = np.asarray(em["subset_indices"], dtype=np.int64)
            if len(sub) > 300 or len(np.unique(sub)) != len(sub) or np.any(np.diff(sub) <= 0):
                emap_errors.append({"seed": seed, "role": role, "detail": "invalid subset size/order/uniqueness"})
            calc_sub = _select_subset(g, max_n=300, seed=seed)
            if not np.array_equal(sub, calc_sub):
                emap_errors.append({"seed": seed, "role": role, "detail": "subset selector mismatch"})
            if not np.array_equal(sub, np.asarray(arrays[f"emap__{role}__subset_idx"], dtype=np.int64)):
                emap_errors.append({"seed": seed, "role": role, "detail": "stored subset array mismatch"})
            if common.sha256_bytes(np.ascontiguousarray(sub, dtype=np.int64).tobytes()) != em["subset_sha256"]:
                emap_errors.append({"seed": seed, "role": role, "detail": "subset hash mismatch"})
            proj = arrays[f"emap__{role}__projected_int_erm"].astype(np.float64)
            orig = arrays[f"emap__{role}__original_int_erm_subset"].astype(np.float64)
            full_int = arrays[f"pred__{role}__int_erm"].astype(np.float64)
            if proj.shape != (len(sub), 7) or orig.shape != (len(sub), 7) or not np.all(np.isfinite(proj)) or not np.all(np.isfinite(orig)):
                emap_errors.append({"seed": seed, "role": role, "detail": "projection/original shape or finiteness"})
                continue
            if not np.array_equal(orig, full_int[sub]):
                emap_errors.append({"seed": seed, "role": role, "detail": "original logits != saved int_erm subset"})
            ys, gs = y[sub], g[sub]
            R_proj = _group_macro_nll(proj, ys, gs)
            R_orig = _group_macro_nll(orig, ys, gs)
            gap = R_proj - R_orig
            T_proj = T_micro
            gap_m = _group_macro_nll(proj / T_proj, ys, gs) - _group_macro_nll(orig / T_proj, ys, gs)
            gap_g = _group_macro_nll(proj / T_gm, ys, gs) - _group_macro_nll(orig / T_gm, ys, gs)
            max_emap_gap_diff = max(max_emap_gap_diff, abs(gap - float(em["gap_group_macro_nll"])))
            max_emap_cal_diff = max(max_emap_cal_diff, abs(gap_m - float(em["gap_group_macro_nll_calibrated_micro"])), abs(gap_g - float(em["gap_group_macro_nll_calibrated_group_macro"])))
            if abs(gap - float(em["gap_group_macro_nll"])) > 1e-9 or abs(gap_m - float(em["gap_group_macro_nll_calibrated_micro"])) > 1e-9 or abs(gap_g - float(em["gap_group_macro_nll_calibrated_group_macro"])) > 1e-9:
                emap_errors.append({"seed": seed, "role": role, "detail": "gap recomputation mismatch"})
            emap_subsets.setdefault(role, {})[seed] = set(sub.tolist())
    jaccard_summary = {}
    for role, submap in emap_subsets.items():
        vals = []
        for i in range(len(common.SEEDS)):
            for j in range(i + 1, len(common.SEEDS)):
                a, b = submap[common.SEEDS[i]], submap[common.SEEDS[j]]
                vals.append(len(a & b) / len(a | b))
        jaccard_summary[role] = {"min": float(min(vals)), "mean": float(np.mean(vals)), "max": float(max(vals))}
    if emap_errors:
        defects.append({"area": "emap_support", "detail": emap_errors})
    checks["emap_support_audit"] = {
        "matched_support_max_n": 300,
        "same_subset_rows_original_and_projected_all_private_flags": all(
            bool(diag["seed_details"][str(s)]["emap_extended"][r]["same_subset_rows_original_and_projected"]) for s in common.SEEDS for r in common.OUTCOME_ROLES
        ),
        "max_abs_raw_gap_recompute_diff": float(max_emap_gap_diff),
        "max_abs_calibrated_gap_recompute_diff": float(max_emap_cal_diff),
        "pairwise_subset_jaccard_by_role": jaccard_summary,
        "support_limitation_disclosed_in_receipt": "support_limit_note" in (PUBLIC_RECEIPT_DIR / "A1E1B_PREDICTIVE_DIAGNOSTICS_RECEIPT.json").read_text(encoding="utf-8"),
        "errors": emap_errors,
    }
    # Nuisance residualization audit.
    nuis_errors = []
    expected_cols = ["wav_duration_seconds", "frame_count", "wav_rms", "wav_zero_crossing_rate", "wav_bytes", "frames_total_bytes", "wav_sample_rate", "wav_channels", "wav_bits_per_sample"]
    if not all(c in core_src for c in expected_cols):
        nuis_errors.append({"detail": "nuisance column audit not found in E1B core"})
    if "source_train" not in core_src or "OLS" not in core_src or "intercept" not in core_src:
        nuis_errors.append({"detail": "source_train OLS audit not found in E1B core"})
    if "residualization" not in core_src or "fit_residualized_primary" not in core_src:
        nuis_errors.append({"detail": "residualization implementation audit not found"})
    if set(nuis["nuisance_control_readouts"].keys()) != {"metadata_only_nuisance_9", "audio_construction_shortcut_7", "video_construction_shortcut_2", "speaker_donor_frequency_2"}:
        nuis_errors.append({"detail": "nuisance control feature sets mismatch"})
    for cname, rec in nuis["nuisance_control_readouts"].items():
        if set(rec["per_seed"].keys()) != {str(s) for s in common.SEEDS}:
            nuis_errors.append({"detail": f"nuisance control seeds incomplete {cname}"})
    oracle_keys = {"oracle_original_emotion", "oracle_donor_original_emotion", "oracle_is_ironic", "oracle_metadata_joint", "oracle_true_label_identity"}
    if set(nuis["privileged_oracle_controls"]["temperature_objectives"].keys()) != oracle_keys:
        nuis_errors.append({"detail": "privileged oracle control keys mismatch"})
    if set(nuis["privileged_oracle_controls"]["metrics"].keys()) != {"raw", "micro", "group_macro"}:
        nuis_errors.append({"detail": "privileged oracle metric objectives mismatch"})
    if not nuis["privileged_oracle_controls"].get("not_seed_fitted", False):
        nuis_errors.append({"detail": "privileged oracle not marked not_seed_fitted"})
    resid_priv_I = []
    for seed in common.SEEDS:
        rd = diag["seed_details"][str(seed)]["residualized_sensitivity"]
        resid_priv_I.append(float(rd["decomposition"]["raw"][common.PRIMARY_ROLE]["I"]))
        if int(rd["seed"]) != int(seed):
            nuis_errors.append({"detail": f"residualized seed mismatch {seed}"})
        for role in common.OUTCOME_ROLES:
            for obj in ("raw", "micro", "group_macro"):
                dd = rd["decomposition"][obj][role]
                if abs(float(dd["M"]) - (float(dd["U"]) + float(dd["I"]))) > 1e-12:
                    nuis_errors.append({"detail": f"residualized decomposition identity {seed} {role} {obj}"})
    pub_resid = [float(v) for v in nuis["residualized_sensitivity"]["source_assess_raw_I_by_seed"]]
    max_resid_diff = float(max(abs(a - b) for a, b in zip(resid_priv_I, pub_resid)))
    if max_resid_diff > 1e-12 or int(nuis["residualized_sensitivity"]["n_positive_seeds"]) != sum(1 for v in pub_resid if v > 0):
        nuis_errors.append({"detail": "residualized public/private I mismatch"})
    if nuis_errors:
        defects.append({"area": "nuisance_residualization", "detail": nuis_errors})
    checks["nuisance_residualization_audit"] = {
        "observable_nuisance_columns_exact_9": expected_cols,
        "privileged_oracle_controls_separate": True,
        "source_train_only_ols_intercept_code_present": True,
        "residualized_public_private_max_abs_diff": max_resid_diff,
        "residualized_source_assess_raw_I_by_seed": pub_resid,
        "residualized_n_positive_seeds": int(nuis["residualized_sensitivity"]["n_positive_seeds"]),
        "errors": nuis_errors,
    }
    # Donor interventions audit.
    donor_errors = []
    donor_records = []
    max_unimodal_shift_diff = 0.0
    for seed in common.SEEDS:
        arrays = np.load(E1B_ROOT_DEFAULT / f"diagnostics_v1/seed_{seed}/arrays_private.npz", allow_pickle=False)
        details = diag["seed_details"][str(seed)]
        for role in common.OUTCOME_ROLES:
            idx = role_indices[role]
            for mode in ("cc", "gc"):
                key = f"{role}__{mode}"
                pub_iv = pred["per_seed_results"][str(seed)]["interventions"][key]
                if pub_iv.get("status") != "effective" or not pub_iv.get("effective", False) or not pub_iv.get("donor_verified_all", False):
                    donor_errors.append({"seed": seed, "role": role, "mode": mode, "detail": "not donor verified/effective"})
                for fld in ("n_changed_pairs", "changed_pair_fraction", "n_changed_features", "changed_feature_fraction"):
                    if float(pub_iv.get(fld, 0)) <= 0:
                        donor_errors.append({"seed": seed, "role": role, "mode": mode, "detail": f"nonpositive {fld}"})
                if float(pub_iv.get("unimodal_a_max_abs_logit_diff", 1.0)) > 1e-12:
                    donor_errors.append({"seed": seed, "role": role, "mode": mode, "detail": "unimodal_a invariance violated"})
                donor = np.asarray(arrays[f"donor__{role}__{mode}"], dtype=np.int64)
                if donor.shape != (len(manifest_arrays["role"]),) or len(np.unique(donor)) != len(donor):
                    donor_errors.append({"seed": seed, "role": role, "mode": mode, "detail": "donor not global permutation"})
                    continue
                if not np.all(np.isin(donor[idx], idx)):
                    donor_errors.append({"seed": seed, "role": role, "mode": mode, "detail": "donor not role closed"})
                outside = np.setdiff1d(np.arange(len(donor)), idx)
                if not np.all(donor[outside] == outside):
                    donor_errors.append({"seed": seed, "role": role, "mode": mode, "detail": "donor not identity outside role"})
                changed = int(np.sum(donor[idx] != idx))
                if changed != int(pub_iv["n_changed_pairs"]):
                    donor_errors.append({"seed": seed, "role": role, "mode": mode, "detail": "changed pair count mismatch"})
                orig_u = arrays[f"pred__{role}__unimodal_a"].astype(np.float64)
                rep_u = arrays[f"pred__{role}_{mode}__unimodal_a"].astype(np.float64)
                dlog = float(np.max(np.abs(rep_u - orig_u)))
                max_unimodal_shift_diff = max(max_unimodal_shift_diff, dlog)
                if dlog > 1e-12:
                    donor_errors.append({"seed": seed, "role": role, "mode": mode, "detail": "recomputed unimodal_a logit diff nonzero"})
                donor_records.append({"seed": seed, "role": role, "mode": mode, "n_changed_pairs": changed, "n_changed_features": int(pub_iv["n_changed_features"])})
    if not (
        "apply_class_conditional_repairing_with_donors" in adapter_src
        and "apply_group_conditioned_repairing_with_donors" in adapter_src
        and "validate_donor_diagnostic" in adapter_src
        and "diagnose_intervention_control" in adapter_src
        and "interventions" in dia_src
    ):
        donor_errors.append({"detail": "intervention audit code not found"})
    if donor_errors:
        defects.append({"area": "donor_interventions", "detail": donor_errors})
    checks["donor_intervention_audit"] = {
        "seed_role_mode_records": len(donor_records),
        "all_positive_changed_pairs_and_features": all(r["n_changed_pairs"] > 0 and r["n_changed_features"] > 0 for r in donor_records),
        "max_recomputed_unimodal_a_logit_diff": float(max_unimodal_shift_diff),
        "roles_modes_summary_all_seeds_verified_effective": all(
            bool(v["all_seeds_donor_verified"] and v["all_seeds_effective"] and v["all_seeds_actual_changed_features_positive"])
            for v in nuis["donor_interventions"]["roles_modes"].values()
        ),
        "errors": donor_errors,
    }
    # Independent replay audit.
    replay_errors = []
    if replay.get("status") != "VERIFIED":
        replay_errors.append({"detail": "replay not VERIFIED"})
    if not replay.get("zero_production_acmmm_imports", False):
        replay_errors.append({"detail": "zero imports not recorded"})
    if not _no_acmmm_imports(WORKTREE / "acmmm/paper_a/a1e1b_independent_replay.py"):
        replay_errors.append({"detail": "E1B replay AST contains acmmm import"})
    if replay.get("gate_i_replay_outcome") != pred["gate_i"]["outcome"] or replay.get("gate_i_passed") != pred["gate_i"]["passed"]:
        replay_errors.append({"detail": "replay Gate I mismatch"})
    for k, tol in replay["tolerances"].items():
        if k in replay["max_abs_diffs"] and isinstance(tol, (int, float)):
            if float(replay["max_abs_diffs"][k]) > float(tol):
                replay_errors.append({"detail": f"replay tolerance exceeded {k}"})
    for stage_name, stage_v in replay["stages"].items():
        if isinstance(stage_v, dict) and "passed" in stage_v and not stage_v["passed"]:
            replay_errors.append({"detail": f"replay stage failed {stage_name}"})
    if replay_errors:
        defects.append({"area": "independent_replay", "detail": replay_errors})
    checks["independent_replay_audit"] = {
        "status": replay.get("status"),
        "zero_production_acmmm_imports_recorded": bool(replay.get("zero_production_acmmm_imports")),
        "zero_production_acmmm_imports_ast_verified": _no_acmmm_imports(WORKTREE / "acmmm/paper_a/a1e1b_independent_replay.py"),
        "checks": replay.get("checks"),
        "max_abs_diffs": replay.get("max_abs_diffs"),
        "tolerances": replay.get("tolerances"),
        "gate_i_replay_matches_receipt": replay.get("gate_i_replay_outcome") == pred["gate_i"]["outcome"] and replay.get("gate_i_passed") == pred["gate_i"]["passed"],
        "errors": replay_errors,
    }
    # Known non-material observations (no silent methodological repair).
    observations.append("E1B replay verifier implementation hash differs from its freeze-time code hash due to documented verifier-only fixes after freeze; production core/freeze/diagnostics/accounting hashes match the freeze and failed verifier logs are preserved externally. No production method/results changed.")
    observations.append("E1B EMAP matched-support evaluation uses <=300-row deterministic group-stratified subsets rather than full-role support; this is a disclosed support limitation, not a hidden full-role comparison. E1C uses the same matched subsets and labels them separately.")
    observations.append("Privileged oracle controls in E1B are explicitly separated from ordinary predictive features and are not used in comparator selection or calibration.")
    observations.append("E1B residualized sensitivity preserves its negative seed result; E1B calibration uses source_select only; E1B Gate I outcome remains NOT_MET and is not repaired or re-labeled in E1C.")
    audit_pass = len(defects) == 0
    if not audit_pass:
        raise ValueError(f"E1B material audit defects detected: {defects}")
    return {
        "audit_conclusion": "NO_MATERIAL_METHODOLOGICAL_DEFECT_FOUND_IN_E1B_SCRIPTS_OR_RECEIPTS",
        "material_methodological_defects": defects,
        "non_material_observations": observations,
        "checks": checks,
        "all_audit_checks_passed": audit_pass,
        "historical_e1b_results_preserved_unchanged": True,
        "gate_i_outcome_preserved": pred["gate_i"]["outcome"],
    }


def _build_frozen_contract(
    scope_sha: str,
    input_checks: dict[str, Any],
    audit: dict[str, Any],
    env_probe: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": "paper_a_a1e1c_pre_score_frozen_contract_v1",
        "stage": "A1-E1C",
        "status": "FROZEN_BEFORE_E1C_SCORING",
        "date": "2026-12-20",
        "base_head": EXPECTED_BASE_HEAD,
        "authorization_scope_receipt_sha256": scope_sha,
        "authorization_scope_receipt_namespace": "acmmm-data/paper_a-a1e1c/receipts",
        "inputs": {
            "protocol_manifest_sha256": common.EXPECTED_PROTOCOL_SHA,
            "feature_receipt_sha256": common.EXPECTED_FEATURE_RECEIPT_SHA,
            "e1b_freeze_receipt_sha256": common.EXPECTED_E1B_FREEZE_RECEIPT_SHA,
            "e1b_predictive_receipt_sha256": common.EXPECTED_E1B_PRED_RECEIPT_SHA,
            "e1b_nuisance_receipt_sha256": common.EXPECTED_E1B_NUIS_RECEIPT_SHA,
            "e1b_replay_receipt_sha256": common.EXPECTED_E1B_REPLAY_RECEIPT_SHA,
            "e1b_final_receipt_sha256": common.EXPECTED_E1B_FINAL_RECEIPT_SHA,
            "e1b_private_diagnostics_sha256": input_checks["e1b_private_diagnostics_sha256"],
            "frozen_feature_arrays": input_checks["frozen_feature_arrays"],
            "official_reference_sources": {
                "pid_source_hashes": common.EXPECTED_PID_SOURCE_HASHES,
                "lsmi_source_hashes": common.EXPECTED_LSMI_SOURCE_HASHES,
                "pid_root": str(common.PID_REF_DEFAULT),
                "lsmi_root": str(common.LSMI_REF_DEFAULT),
            },
            "environment_probe": env_probe,
        },
        "protocol": {
            "roles": list(common.ROLES),
            "outcome_roles": list(common.OUTCOME_ROLES),
            "primary_assessment_role": common.PRIMARY_ROLE,
            "secondary_development_role": common.SECONDARY_ROLE,
            "confirmation_role_excluded_and_unacquired": True,
            "confirmation_access_bytes": 0,
            "row_counts": {"source_train": 2753, "source_select": 628, "source_assess": 661, "development_assess": 878},
            "n_classes": common.N_CLASSES,
            "class_names": list(common.CLASS_NAMES),
            "irony_class_index": common.IRONY_CLASS,
            "row_identity_and_order": "Protocol R manifest row_index_in_role order per role; source_train, source_select, source_assess, development_assess concatenated",
            "modality_a_meaning": "video frozen 512-D features (A1-E1A video encoder)",
            "modality_b_meaning": "donor audio-source frozen 512-D features (A1-E1A audio encoder)",
            "donor_closure_and_components": "every donor clip inside same role; one donor-connected speaker component per role; no independent-speaker bootstrap or significance claims",
        },
        "estimand_separation": {
            "predictive_risk_utility": "raw/calibrated U/I/M from frozen A1-E1B readouts on assessment roles; I=R(selected_add)-R(int_erm)",
            "matched_support_emap_gap": "E=R(EMAP projection)-R(interactive int_erm) on identical frozen E1B matched subsets; D=E-I=R(EMAP projection)-R(selected_add)",
            "construction_privileged_oracle": "C2 source-fitted categorical predictors using only original video emotion and donor audio emotion; empirical plug-in oracle quantities are finite-frequency descriptives, not true population probabilities",
            "official_pid": "official pliang279/PID mutual-information-minimization coupling Q minimizing sum_y rel_entr(Q_y, mean_y Q_y) subject to sum Q=1, nonneg, and P(X1,Y)/P(X2,Y) marginals; natural-log nats; bits=nats/ln2; distinct from A1-Q product-conditional coupling",
            "official_lsmi": "official GeWu-Lab/LSMI_Estimator continuous discriminator/entropy estimator using pinned official functions unchanged; natural-log nats; bits=nats/ln2; preserve negative components and RUS adjustment; distinct from discrete PID, EMAP, and predictive I",
            "explicit_non_equivalence": "PID synergy, LSMI components, EMAP gap, predictive I, construction oracle, and unimodal-error metrics are separate estimands; never substituted or equated",
        },
        "c1_matched_disagreement": {
            "reuse_only": "saved E1B models/logits/EMAP subsets/temperatures; no new fitting, calibration, model selection, or scoring model training",
            "seeds": list(common.SEEDS),
            "assessment_roles": list(common.OUTCOME_ROLES),
            "matched_support": "per seed/role E1B deterministic group-stratified EMAP subset max_n=300; identical rows for projection, interactive original, and selected additive logits; subset indices/hashes persisted privately in E1B",
            "weighting": "primary equal-weight group-macro unclipped NLL over groups present in matched subset; micro unclipped NLL on identical subset rows reported as secondary weighting sensitivity",
            "estimands": {
                "E": "R(EMAP projection) - R(interactive int_erm)",
                "I": "R(selected additive) - R(interactive int_erm)",
                "D": "E - I = R(EMAP projection) - R(selected additive)",
            },
            "identity_tolerance": common.C1_IDENTITY_TOL,
            "calibration": "raw plus source_select-only scalar temperatures already frozen in E1B; interactive int_erm temperature applied to int_erm and its projection; selected_add uses its own frozen temperature; micro primary, group_macro sensitivity; separate projection-temperature calibration NOT approved and NOT fitted",
            "reporting": "all seeds, both assessment roles, raw and calibrated E/I/D, R(proj)/R(int)/R(add) components and extended metrics, subset size/hash and pairwise Jaccard variability, per-group descriptive paired effects and positive fractions; no independent-speaker significance claims",
            "cc_gc_pairing": {
                "description": "CC/GC donor intervention risk changes for selected_add and int_erm on both assessment roles, raw plus micro/group_macro calibrated; canonical full-role support and matched-subset sensitivity; donor verified/effective/changed counts copied from frozen E1B artifacts",
                "interpretation_rule": "paired intervention shifts for additive and interactive models are reported together; additive-model pairing sensitivity is NEVER interpreted as non-additive interaction",
            },
        },
        "c2_construction_oracle": {
            "privileged_inputs_only": ["original video emotion", "donor audio emotion"],
            "excluded_as_inputs": ["is_ironic flag", "target label", "speaker identities", "direct swap indicator"],
            "source_only_fitting": "all predictors fitted on source_train only; selection and scalar temperature calibration on source_select only; no assessment-role fitting/selection/calibration",
            "model_families": {
                "unimodal_smoothed": "Laplace/Dirichlet smoothed categorical conditional log-probability lookup for video emotion and donor audio emotion; alpha grid [0.001,0.01,0.1,1.0,10.0]; empty input category fallback to global smoothed class counts (frozen rule)",
                "additive_logit": "multinomial logits b_y + U[x1,y] + V[x2,y], L2 penalty on U,V excluding intercept; lambda grid [0.001,0.01,0.1,1.0,10.0]",
                "saturated_joint_logit": "multinomial logits b_y + W[x1,x2,y], L2 penalty on W excluding intercept; lambda grid [0.001,0.01,0.1,1.0,10.0]",
                "optimizer": common.C2_OPTIMIZER_OPTIONS,
                "selection_metric": "source_select group-macro unclipped NLL only; deterministic tie-break toward earlier grid value/name; no stochastic readout seeds",
                "temperature_calibration": "source_select-only scalar temperature logT in [-3,3], separate objective-specific fits for micro and group_macro for every reported categorical model; calibrated decomposition uses each model's own fit",
            },
            "decomposition": "U=R(selected unimodal)-R(additive), I=R(additive)-R(saturated), M=U+I; identity <=1e-12 raw/calibrated",
            "empirical_plugin_population_oracle": {
                "definition": "descriptive empirical plug-in quantities from each role's finite cell frequencies: H_emp(Y|X1), H_emp(Y|X2), H_emp(Y|X1,X2), and unpenalized empirical additive-logit minimum expected cross-entropy with U[0]=V[0]=0 reference parameterization; U/I/M differences; NOT true population probabilities or population Bayes risks",
                "labeled_role_frequencies": True,
                "saved_counts_for_pid": "acmmm-data/paper_a-a1e1c/construction_v1/construction_joint_counts_private_v1.npz consumed by C3 official construction-level PID",
            },
            "reporting": "class coverage, occupied/empty cells and occupied triples, cell count ranges, deterministic map check, full raw/calibrated metrics for all four roles, SAR/irony metrics, U/I/M decomposition, construction-level official PID from C3; distinguish construction-level interaction requirements from interaction accessible through frozen 512-D features",
            "pre_freeze_metadata_feasibility_note": "Prior to this freeze, metadata construction feasibility inspection observed finite-role occupied cell structure and deterministic emotion-to-label map for protocol design; no E1C categorical model scoring, oracle fitting, PID/LSMI execution, or assessment model evaluation was performed before freeze. These are exploratory metadata observations, not prospective confirmation; all E1C protocols/thresholds are fixed here.",
        },
        "c3_information_estimators": {
            "official_pid": {
                "source": "pinned pliang279/PID synthetic/rus.py SHA-256 verified; official mutual-information-minimization objective implemented via explicit frozen CVXPY problem matching official variable/constraint/objective definitions; never SCS fallback",
                "solver_policy": "ECOS primary with max_iters=10000; CLARABEL cross-check/fallback; both statuses/objectives/residuals recorded; at least one solver must have status optimal and all constraints residual <=1e-5; if both optimal, external objective/component agreement <=1e-4; no SCS invocation",
                "acceptance": {"sum_error_tol": common.C3_PID_SUM_TOL, "constraint_tol": common.C3_PID_CONSTRAINT_TOL, "identity_tol_nats": common.C3_PID_IDENTITY_TOL, "identity": "R+U1+U2+S=I_P(X1,X2;Y)"},
                "units": "natural-log nats; explicit bits=nats/ln2 reported; negative components preserved",
                "controls": "five frozen A1Q fixtures (OR, AND, XOR, NOISY_XOR_0P1, ADDITIVE_LOGIT_SYNERGY_BETA4) with ECOS/CLARABEL and comparison to stored official E0R components within 1e-5 nats; preserved A1Q product-conditional coupling reported separately as definition comparison, never required to equal official P",
                "construction_pid": "official PID on C2 role empirical joint counts (6 original-emotion x 6 donor-emotion x 7 labels) for all four roles; nats/bits and occupancy reported",
                "representation_discretization": {
                    "source_only": "source_train-only per-modality z-score standardization mean/std ddof=0 std floor 1e-6 and KMeans fit; transform applied without refit to all roles",
                    "determinism_gate": "repeat KMeans fit for seed 0, K=2 per modality must reproduce labels/centers exactly",
                    "resolution_grid": [list(x) for x in common.C3_DISCRETIZATION_RESOLUTION_GRID],
                    "seeds": list(common.C3_DISCRETIZATION_SEEDS),
                    "kmeans_params": common.C3_KMEANS_PARAMS,
                    "patience_note": "KMeans convergence uses sklearn lloyd max_iter/tol frozen above; inertia/iteration counts recorded",
                    "role_evaluation": "all four roles evaluated; primary/secondary assessment roles reported separately",
                    "empty_category_rule": "if any x1 or x2 cluster category has zero marginal in a role, official PID is computed on the active occupied categories with |Y|=7 unchanged (mathematically equivalent to omitting zero-mass rows/columns); missing categories are explicitly recorded, never silently hidden",
                },
                "reporting": "all components/objectives/constraints/solver statuses/residuals/ranks, nats and explicit bits, occupancy cells/triples and finite-sample limitations, controls, seeded representation PID for all resolutions/roles, and no equating with predictive I or historical product-conditional coupling",
            },
            "official_lsmi": {
                "source": "pinned GeWu-Lab/LSMI_Estimator official functions unchanged in isolated lsmi_hydra env; real hydra; no import stub; no package changes",
                "config": common.LSMI_CONFIG,
                "controls": {
                    "regimes": ["OR", "AND", "XOR", "NOISY_XOR_0P1", "ADDITIVE_LOGIT_SYNERGY_BETA4"],
                    "sizes": list(common.LSMI_E0_CONTROL_SIZES),
                    "seeds": list(common.LSMI_E0_CONTROL_SEEDS),
                    "val_size": common.LSMI_E0_CONTROL_VAL_SIZE,
                    "val_seed_base": common.LSMI_E0_CONTROL_VAL_SEED_BASE,
                    "embed_size": common.LSMI_E0_CONTROL_EMBED_SIZE,
                    "batch_size": common.LSMI_E0_CONTROL_BATCH_SIZE,
                    "discriminator_epochs": common.LSMI_E0_CONTROL_DISC_EPOCHS,
                    "entropy_epochs": common.LSMI_E0_CONTROL_ENT_EPOCHS,
                    "reference_comparison": "new control estimates must reproduce stored E0 official LSMI qualification reference within 1e-5; synthetic fixtures used as positive/negative controls; descriptive comparison to discrete oracle/PID only, never equated",
                },
                "real_data": {
                    "fit_role": "source_train only",
                    "heldout_scoring_roles": ["source_select (validation role; no selection)", "source_assess (primary held-out)", "development_assess (secondary held-out)"],
                    "all_reported_roles": ["source_train (in-sample descriptive)", "source_select", "source_assess", "development_assess"],
                    "feature_standardization": "source_train-only per-feature z-score mean/std ddof=0 std floor 1e-6 to float32, applied to all roles",
                    "fit_routine": "utils.setup_seed(seed); official obtain_discriminator and obtain_entropy_estimator on source_train loader only; no refit or selection after fitting",
                    "evaluation_semantics": "official LSMI_estimation/get_mutual_info/get_entropy on frozen role loaders with model.eval()/torch.no_grad(); model parameter state hash must be unchanged before/after all held-out evaluations; source_select used only for validation reporting, not model selection; no assessment fitting/selection/calibration",
                    "epochs": {"discriminator": 30, "entropy": 30},
                    "objective_units": "official natural-log nats; bits=nats/ln2; get_mutual_info uses log(K)+log softmax(out)[y] uniform-prior log-score semantics (documented caveat, not exact MI); entropy via MargKernel Gaussian mixture density; RUS adjustment applied by official code; negative components preserved without clipping",
                    "convergence_and_identity_gates": {
                        "finite_all": "all estimates, pointwise arrays, CE/loss values finite",
                        "returned_vs_independent_recompute_tol": common.LSMI_IDENTITY_TOL,
                        "sum_identity_tol": common.LSMI_IDENTITY_TOL,
                        "discriminator_joint_ce_decrease_min_nats": common.LSMI_CONVERGENCE_DISC_JOINT_DECREASE_MIN,
                        "discriminator_unimodal_ce_increase_max_nats": common.LSMI_CONVERGENCE_DISC_UNI_INCREASE_MAX,
                        "entropy_loss_final_minus_first_max": common.LSMI_CONVERGENCE_ENTROPY_FINAL_MINUS_FIRST_MAX,
                        "determinism_control_repeat_tol": common.LSMI_DETERMINISM_CONTROL_TOL,
                    },
                    "blocker_rule": "if the unchanged official implementation cannot support this predeclared held-out scoring semantics, stop the LSMI subtask and report the blocker with preserved failed logs rather than modifying official estimator logic",
                },
                "execution_budget": "5 real seeds x (30 discriminator + 30 entropy epochs at 512-D CPU single-thread); up to 5 independent single-thread worker processes permitted for wall-time reduction; all child CPU seconds counted; synthetic controls bounded separately",
                "reporting": "all seeds/roles returned R,U1,U2,S nats and bits, pointwise recomputation identities, training/validation CE, entropy losses, state-immutability/held-out receipts, negative component counts, synthetic control reference comparison, units caveat, no equating with PID/EMAP/predictive I",
            },
        },
        "c4_gate_d_disagreement": {
            "inputs": "frozen E1C public receipts from C1, C2, C3-discretization/PID/LSMI plus preserved E1B public receipt facts; no new model fitting or assessment scoring",
            "roles": list(common.C4_PRIMARY_ROLES),
            "seeds": list(common.SEEDS),
            "estimands_in_matrix": [
                "E1B full-role predictive raw I (and calibrated micro/group_macro reference)",
                "C1 matched-support predictive raw/calibrated E, I, D",
                "C2 construction source-fitted decomposed I and empirical plug-in oracle U/I/M",
                "C3 construction-level official PID components (nats/bits; deterministic per role)",
                "C3 representation-level official PID synergy per resolution grid and seeds (seed-mean across resolutions used for seed-paired agreements; per-resolution also reported)",
                "C3 official LSMI held-out components R/U1/U2/S per seed (negative components preserved)",
            ],
            "agreement_matrix_definitions": {
                "sign_orientation": "each constructive/interaction estimand column carries explicit value and strict >0/<0/==0 sign and definition; no sign is relabeled post hoc",
                "pairwise_sign_agreement": "for seed-varying estimands paired by frozen seed per role: count ++, --, disagreements (+- and -+), ties (zero), and concordance excluding ties; construction deterministic values reported in role summary and not inflated by repeating across seeds",
                "rank_agreement": "descriptive Spearman rank correlation across frozen seeds (n=5) between seed-varying estimands per role only; no p-values/significance claims; null if constant",
                "instability": "seed range/SD, sign-flip counts, representation PID resolution range/sign flips across K grid, LSMI negative-component counts, pseudo-replicated role/seed summaries; readout-seed dispersion is not group uncertainty",
                "units": "all information/risk quantities reported in nats with explicit bits=nats/ln2 conversions; estimands never forced onto a common scale or equated",
                "no_independent_speaker_claims": "one donor-connected speaker component per role; no independent-speaker bootstrap, naive p-values, or significance claims",
            },
            "mechanism_rubric": {
                "M1_privileged_construction_identity_requirement": {
                    "supported": "all four roles have zero deterministic construction-map violations, class coverage complete, empirical saturated conditional entropy <=1e-12 nats, and empirical additive oracle advantage I_emp > 0.005 nats",
                    "contradicted": "any role has a deterministic map violation or I_emp <= 0 nats",
                    "unresolved": "otherwise (e.g., 0 <= I_emp <= 0.005 nats or numerical ambiguity)",
                },
                "M2_pid_synergy_distinct_from_predictive_interaction": {
                    "supported": "synthetic ADDITIVE control reproduces official PID synergy >=0.10 bits while its exact oracle non-additive predictive advantage has |I|<=1e-7 nats, AND/OR frozen matrix shows at least one outcome role where two predeclared families {C1 raw matched I, C2 empirical oracle I, C3 representation PID S seed-mean, C3 LSMI S seed-mean} have opposite signs with both seed-mean/summary magnitudes >=0.005 nats",
                    "contradicted": "synthetic ADDITIVE control fails the stated separation AND all listed real-data seed-mean families have same sign or are below 0.005 nats in both roles",
                    "unresolved": "otherwise",
                },
                "M3_estimand_disagreement_on_frozen_roles": {
                    "supported": "at least one pair of predeclared seed-varying families {C1 raw matched I, C1 raw EMAP E, C3 representation PID S seed-mean, C3 LSMI S} disagrees in sign in at least one outcome role for any seed pair/seed count, with at least one role-level mean magnitude >=0.005 nats",
                    "contradicted": "no pair shows sign disagreement in either outcome role across all seeds",
                    "unresolved": "otherwise (disagreement only below magnitude resolution or ties)",
                },
                "M4_estimator_instability_or_representation_limitation": {
                    "supported": "at least one outcome role shows a sign flip across seeds for C1 raw matched I, C3 representation PID S seed-mean, or C3 LSMI S, OR representation PID shows a sign flip across resolution grid at a seed-mean role, OR construction empirical oracle I >0.005 nats while at least one representation-level mean synergy (PID or LSMI) is <=0 in an outcome role",
                    "contradicted": "all named primary interaction estimands are sign-stable across seeds/resolutions in both outcome roles AND construction empirical oracle I<=0.005 nats",
                    "unresolved": "otherwise",
                },
                "M5_model_selection_consequence": {
                    "supported": "frozen E1B Gate I outcome remains NOT_MET OR selected_add/selected_uni vary across seeds OR another frozen E1C diagnostic sign instability/disagreement occurs; therefore single-diagnostic model/claim selection is not justified and no post-hoc reselection is performed",
                    "contradicted": "Gate I MET, selections constant across seeds, and all E1C diagnostic signs agree/stable",
                    "unresolved": "otherwise",
                    "interpretation_rule": "reports consequences descriptively; it does not perform new model selection or declare a positive control",
                },
            },
            "gate_d_output_rule": "C4 produces the technical agreement/disagreement matrix and mechanism report. It DOES NOT declare Gate D scientifically established solely because diagnostic values differ; status is technical coverage complete pending researcher review; gate_d_scientifically_established=false; confirmation remains sealed; Gate I NOT_MET preserved.",
            "outputs": ["agreement/disagreement matrix (all views/roles/seeds/configs)", "sign/rank/instability summaries", "mechanism statuses/evidence", "model-selection consequence summary", "public aggregate receipt"],
        },
        "resource_caps": {
            "cpu_core_hours": common.E1C_CPU_CAP_HOURS,
            "gpu_a6000_hours": common.E1C_GPU_CAP_HOURS,
            "additional_storage_bytes": common.E1C_STORAGE_CAP_BYTES,
            "cpu_only_planned": True,
            "planned_gpu_hours": 0.0,
            "zero_new_dataset_download_bytes": 0,
            "zero_new_checkpoint_download_bytes": 0,
            "zero_new_backbone_training": True,
            "zero_confirmation_access_bytes": 0,
            "zero_new_package_installs": 0,
            "count_all_failed_attempts": True,
        },
        "estimation_separation_and_exploration_boundaries": {
            "historical_e1b_preserved": True,
            "historical_gate_i_outcome": "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET",
            "development_role_secondary_not_confirmation": True,
            "confirmation_role_unacquired_and_sealed": True,
            "pre_freeze_metadata_feasibility_not_scoring": True,
            "no_positive_control_or_statistical_confirmation_claims": True,
            "no_til2_or_new_architecture_or_downloads": True,
        },
        "verification_gates": [
            "C0 audit all checks pass and material defects none; fresh scope receipt created before frozen input verification",
            "C1 all matched-support identities <=1e-12 raw/micro/group_macro and E1B consistency checks pass; all 5 seeds x 2 roles reported; no new fitting",
            "C2 categorical input exclusion verified; source-only fit/selection/calibration verified; all optimizers finite/converged; raw/calibrated decomposition identities <=1e-12; empirical oracle identities <=1e-12; counts exported for C3",
            "C3 official PID source hashes/controls/ECOS-CLARABEL constraints/objectives/identities pass; never SCS; construction + representation PID occupancy and all roles/seeds/resolutions reported; negative components preserved",
            "C3 official LSMI source hashes/controls/held-out semantics/state immutability/convergence/identity/RUS/units pass; negative components preserved; no official code modification; blocker reported if held-out semantics unsupported",
            "C4 agreement/disagreement matrix complete for both outcome roles, all frozen seeds/settings, explicit estimand separation, sign/rank/instability/rubric evidence; Gate D not declared scientifically established by diagnostic difference; Gate I NOT_MET preserved",
            "independent zero-production-import replay VERIFIED with tolerances and fail-closed negative tests, recomputing all C1/C2/C3/C4 numerical results, matched-support calculations, oracle fits, convergence receipts, actual estimator outputs, and provenance hashes",
            "all qualification tests pass (complete Paper A suite and legacy acmmm/TIL regression suites); public-safe scrub clean; resource caps respected counting all failed attempts",
        ],
        "fail_policy": "Any unresolved material verification failure or ceiling breach blocks acceptance; preserve failed logs/artifacts versioned, use systematic-debugging root-cause process, do not weaken thresholds or silently modify methodology; stop after A1-E1C.",
        "commands": FROZEN_COMMANDS,
        "code_hashes_at_freeze": input_checks["e1c_code_hashes_at_freeze"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--a1e1a-root", type=Path, default=E1A_ROOT_DEFAULT)
    parser.add_argument("--e0r2-root", type=Path, default=E0R2_ROOT_DEFAULT)
    parser.add_argument("--e0-root", type=Path, default=E0_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--public-audit-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E1C_IMPLEMENTATION_AUDIT_RECEIPT.json")
    parser.add_argument("--public-freeze-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E1C_PRE_SCORE_FREEZE_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    stage = Path(args.stage_root)
    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    try:
        # Fresh private scope preflight before dependent frozen-input verification reads.
        scope_path = _create_scope_receipt(stage, args.a1e1a_root, args.e0r2_root, args.e0_root, log_root)
        scope_sha = common.sha256_file(scope_path)
        input_checks = _verify_existing_inputs(args.a1e1a_root, args.e0r2_root)
        env_probe = _env_probe()
        if not all(v.get("import_ok", False) for v in env_probe.values()):
            raise RuntimeError(f"Existing environment probe failed: {env_probe}")
        manifest_arrays = common.load_role_arrays()
        if manifest_arrays["n"] != 4920:
            raise ValueError("Unexpected Protocol R row count")
        for role in common.ROLES:
            idx = manifest_arrays["role_indices"][role]
            if sorted(set(manifest_arrays["target"][idx].tolist())) != list(range(7)):
                raise ValueError(f"Class coverage incomplete in {role}")
        audit = _audit_e1b(manifest_arrays)
        frozen_contract = _build_frozen_contract(scope_sha, input_checks, audit, env_probe)
        frozen_contract_sha = hashlib.sha256(json.dumps(common.json_safe(frozen_contract), sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
        cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
        wall = float(time.time() - t0)
        audit_private = {
            "schema_version": "paper_a_a1e1c_implementation_audit_private_v1",
            "status": "E1B_METHODOLOGICAL_AUDIT_COMPLETED_NO_MATERIAL_DEFECT",
            "date": "2026-12-20",
            "base_head": EXPECTED_BASE_HEAD,
            "scope_preflight_receipt_sha256": scope_sha,
            "e1b_audit": audit,
            "input_verification": input_checks,
            "environment_probe": env_probe,
            "all_audit_checks_passed": bool(audit["all_audit_checks_passed"]),
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "wall_seconds": wall,
            "gpu_hours": 0.0,
        }
        audit_priv_path = stage / "freeze_v1/implementation_audit_private_v1.json"
        if audit_priv_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing audit private: {audit_priv_path}")
        _write_json(audit_priv_path, audit_private)
        audit_public = {
            "schema_version": "paper_a_a1e1c_implementation_audit_receipt_v1",
            "status": "E1B_METHODOLOGICAL_AUDIT_COMPLETED_NO_MATERIAL_DEFECT",
            "date": "2026-12-20",
            "base_head": EXPECTED_BASE_HEAD,
            "scope_preflight_receipt_sha256": scope_sha,
            "audit_conclusion": audit["audit_conclusion"],
            "material_methodological_defects": audit["material_methodological_defects"],
            "non_material_observations": audit["non_material_observations"],
            "checks": audit["checks"],
            "historical_e1b_results_preserved_unchanged": True,
            "historical_gate_i_outcome_preserved": audit["gate_i_outcome_preserved"],
            "all_audit_checks_passed": True,
            "private_audit_results_sha256": common.sha256_file(audit_priv_path),
            "private_artifact_namespace": "acmmm-data/paper_a-a1e1c/freeze_v1",
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "wall_seconds": wall,
            "gpu_hours": 0.0,
        }
        args.public_audit_receipt.parent.mkdir(parents=True, exist_ok=True)
        if args.public_audit_receipt.exists():
            raise FileExistsError(f"Refusing to overwrite existing audit public receipt: {args.public_audit_receipt}")
        args.public_audit_receipt.write_text(json.dumps(common.json_safe(audit_public), indent=2), encoding="utf-8")
        audit_public_sha = common.sha256_file(args.public_audit_receipt)
        # Private pre-score freeze (immutable).
        private = {
            "schema_version": "paper_a_a1e1c_pre_score_freeze_private_v1",
            "status": "E1C_PRE_SCORE_PROTOCOL_FROZEN_VERIFIED",
            "date": "2026-12-20",
            "base_head": EXPECTED_BASE_HEAD,
            "scope_preflight_receipt_sha256": scope_sha,
            "audit_receipt_sha256": audit_public_sha,
            "frozen_contract_sha256": frozen_contract_sha,
            "frozen_contract": frozen_contract,
            "audit_private_sha256": common.sha256_file(audit_priv_path),
            "all_pre_score_checks_passed": True,
            "no_e1c_scoring_fitting_or_pid_lsmi_executed_before_freeze": True,
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "wall_seconds": wall,
            "gpu_hours": 0.0,
        }
        priv_path = stage / "freeze_v1/pre_score_freeze_private_v1.json"
        if priv_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing pre-score freeze private: {priv_path}")
        _write_json(priv_path, private)
        public = {
            "schema_version": "paper_a_a1e1c_pre_score_freeze_receipt_v1",
            "status": "E1C_PRE_SCORE_PROTOCOL_FROZEN_VERIFIED",
            "date": "2026-12-20",
            "base_head": EXPECTED_BASE_HEAD,
            "scope_preflight_receipt_sha256": scope_sha,
            "audit_receipt_sha256": audit_public_sha,
            "frozen_contract_sha256": frozen_contract_sha,
            "frozen_contract": frozen_contract,
            "input_provenance_summary": {
                "protocol_manifest_sha256": common.EXPECTED_PROTOCOL_SHA,
                "feature_receipt_sha256": common.EXPECTED_FEATURE_RECEIPT_SHA,
                "e1b_receipt_hashes": {
                    "A1E1B_PRE_SCORE_FREEZE_RECEIPT.json": common.EXPECTED_E1B_FREEZE_RECEIPT_SHA,
                    "A1E1B_PREDICTIVE_DIAGNOSTICS_RECEIPT.json": common.EXPECTED_E1B_PRED_RECEIPT_SHA,
                    "A1E1B_NUISANCE_INTERVENTION_RECEIPT.json": common.EXPECTED_E1B_NUIS_RECEIPT_SHA,
                    "A1E1B_INDEPENDENT_REPLAY_RECEIPT.json": common.EXPECTED_E1B_REPLAY_RECEIPT_SHA,
                    "A1E1B_FINAL_VERIFICATION_RECEIPT.json": common.EXPECTED_E1B_FINAL_RECEIPT_SHA,
                },
                "e1b_freeze_receipt_sha256": common.EXPECTED_E1B_FREEZE_RECEIPT_SHA,
                "e1b_predictive_receipt_sha256": common.EXPECTED_E1B_PRED_RECEIPT_SHA,
                "e1b_nuisance_receipt_sha256": common.EXPECTED_E1B_NUIS_RECEIPT_SHA,
                "e1b_replay_receipt_sha256": common.EXPECTED_E1B_REPLAY_RECEIPT_SHA,
                "e1b_final_receipt_sha256": common.EXPECTED_E1B_FINAL_RECEIPT_SHA,
                "e1b_private_diagnostics_sha256": input_checks["e1b_private_diagnostics_sha256"],
                "confirmation_roles_present": 0,
                "confirmation_rows_accessed": 0,
                "all_roles_full_class_coverage": True,
                "all_donor_role_closed": True,
                "contradiction_map_verified": True,
            },
            "e1b_audit_summary": {
                "audit_conclusion": audit["audit_conclusion"],
                "material_defect_count": len(audit["material_methodological_defects"]),
                "non_material_observations": audit["non_material_observations"],
                "comparator_selection_errors": audit["checks"]["comparator_selection_audit"]["errors"],
                "calibration_errors": audit["checks"]["calibration_audit"]["errors"],
                "emap_errors": audit["checks"]["emap_support_audit"]["errors"],
                "nuisance_errors": audit["checks"]["nuisance_residualization_audit"]["errors"],
                "donor_errors": audit["checks"]["donor_intervention_audit"]["errors"],
                "replay_errors": audit["checks"]["independent_replay_audit"]["errors"],
                "historical_gate_i_outcome_preserved": audit["gate_i_outcome_preserved"],
            },
            "environment_probe_summary": {k: {"import_ok": v.get("import_ok"), "python": v.get("python"), "versions": v.get("stdout_lines")} for k, v in env_probe.items()},
            "all_pre_score_checks_passed": True,
            "no_e1c_scoring_fitting_or_pid_lsmi_executed_before_freeze": True,
            "pre_freeze_metadata_feasibility_note": "Metadata construction feasibility inspection (cell occupancy/deterministic map) occurred before freeze for protocol design with no E1C scoring/fitting/PID/LSMI; treated as exploratory metadata, not confirmation.",
            "private_results_sha256": common.sha256_file(priv_path),
            "private_artifact_namespace": "acmmm-data/paper_a-a1e1c/freeze_v1",
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "wall_seconds": wall,
            "gpu_hours": 0.0,
        }
        if args.public_freeze_receipt.exists():
            raise FileExistsError(f"Refusing to overwrite existing freeze public receipt: {args.public_freeze_receipt}")
        args.public_freeze_receipt.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
        log_path = common.write_versioned_log(
            log_root,
            "e1c_implementation_audit_and_freeze_formal_run",
            json.dumps(
                {
                    "status": public["status"],
                    "scope_preflight_receipt_sha256": scope_sha,
                    "audit_receipt_sha256": audit_public_sha,
                    "frozen_contract_sha256": frozen_contract_sha,
                    "private_results_sha256": public["private_results_sha256"],
                    "public_freeze_receipt_sha256": common.sha256_file(args.public_freeze_receipt),
                    "all_pre_score_checks_passed": True,
                },
                indent=2,
            ),
        )
        print(json.dumps({
            "status": public["status"],
            "audit_conclusion": audit["audit_conclusion"],
            "frozen_contract_sha256": frozen_contract_sha,
            "public_audit_receipt_sha256": audit_public_sha,
            "public_freeze_receipt_sha256": common.sha256_file(args.public_freeze_receipt),
            "private_results_sha256": public["private_results_sha256"],
            "scope_preflight_receipt_sha256": scope_sha,
            "log": str(log_path),
        }, indent=2))
    except Exception:
        path = common.write_versioned_log(log_root, "e1c_implementation_audit_and_freeze_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(path)}))
        raise


if __name__ == "__main__":
    main()
