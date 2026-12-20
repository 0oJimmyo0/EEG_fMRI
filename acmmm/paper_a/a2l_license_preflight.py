"""A2-L L0 preflight: official LSMI code-use/license gate and stop decision.

Reads only public/static repository files, existing public receipts/reports,
and the worktree status. Does NOT import or execute any official LSMI function,
does NOT read A1-E1A private features, does NOT train/score, and performs zero
downloads/packages/GPU/confirmation access. Stops at L0 if code-use/license
terms are unresolved; no pre-score freeze or L1/L2/L3 execution is issued.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import resource
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
PAPER_A_DIR = WORKTREE / "acmmm/paper_a"
STAGE_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2l"
)
LSMI_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til-refs/LSMI_Estimator"
)
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"

EXPECTED_BASE_HEAD = "432deae85739cdc5f1d8ba812ab110353625435a"
EXPECTED_OFFICIAL_COMMIT = "13e4db2e033a3721d5ea7c0e31c540b3445a5532"
EXPECTED_OFFICIAL_URL = "https://github.com/GeWu-Lab/LSMI_Estimator/tree/13e4db2e033a3721d5ea7c0e31c540b3445a5532"
EXPECTED_SOURCE_HASHES = {
    "README.md": "abe6acd718ffc048673b9bb6a519caf01b019c1ab751c2fa58241cb2717a2f9b",
    "requirements.txt": "9d0a4137e02fb61c5f240c8c62e6e4efafd8a6ba72b7590285f5cbfc7f69093c",
    "main_lsmi.py": "74218e5dffc6d1978ba1d267e7eb748da94e8f11e41cc05f9a22be3a20549431",
    "entropy_estimation.py": "c82de686a2d75a5546f1b92032edb7dbf61afe255a676252a6e6f0a8c2a3576b",
    "utils.py": "6dd7065cce443f325637b1419e5d03d92c646c650d0ec76b72ffd13328392ad4",
    "gaussian_data.py": "3431a08807a0d755fc9b65c26e493485a275b0c86e5e5f421aad509cbf0d3f5e",
}
EXPECTED_A1Q_FINAL_SHA = "2c889cd52075a813cb5b7f1870775d197c7c6d72b7781313a29be631d2640031"
EXPECTED_A2P_FINAL_SHA = "55647dd63f30509d75228c4e44795266fcecb48a1f33463d10dbbe57c184a557"
EXPECTED_A1Q_PROVENANCE_SHA = "c9b83a8ced9f79c8311ecb9553dc6817438742e56a50cb1e7bb0c262ab7c9686"
EXPECTED_A2P_HANDOFF_SHA = "87127c773c7f5031dbdee4d76a13161f19ec8b0d0b36b3a7bf4b4b34f04fb4e2"
EXPECTED_E1C_FINAL_SHA = "a66f164d1682b6cbabe36c2a2a02f5b245d1f15bd1eb43ff01faf19654e0872c"

CPU_CAP_HOURS = 12.0
GPU_CAP_HOURS = 2.0
MAX_CONCURRENT_GPUS = 2
STORAGE_CAP_BYTES = 2 * (1024 ** 3)

A2P_PROPOSED_GRID_REFERENCE = {
    "representation_dimensions": [32, 128, 512],
    "hidden_dimensions": [16, 64],
    "weight_decay": [0.0, 0.01],
    "seeds": [0, 1, 2],
    "checkpoint_epochs": [5, 10, 20, 30],
    "maximum_real_data_training_trajectories": 36,
    "preprocessing_fit_role": "source_train_only",
    "checkpoint_and_config_selection_role": "source_select_only",
    "status_in_this_stage": "ACKNOWLEDGED_REFERENCE_ONLY_NOT_FROZEN_DUE_TO_LICENSE_GATE_BLOCKER",
}

LICENSE_FILENAME_PREFIXES = (
    "license",
    "licence",
    "copying",
    "notice",
    "copyright",
    "unlicense",
    "patents",
)
LICENSE_TEXT_PATTERN = re.compile(
    r"\b(?:license|licence|apache|bsd|gpl|lgpl|mit|mpl|creative\s+commons|terms\s+of\s+use|"
    r"copyright|all\s+rights\s+reserved|permission\s+is\s+hereby)\b",
    re.IGNORECASE,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): safe_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [safe_json(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    raise TypeError(f"Unsupported JSON type: {type(obj)}")


def git_text(cwd: Path, args: list[str]) -> str:
    return subprocess.check_output(["git", "-C", str(cwd)] + args, text=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--lsmi-root", type=Path, default=LSMI_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--private-out", type=Path, default=STAGE_ROOT_DEFAULT / "preflight_v1/a2l_l0_license_preflight_private_v1.json")
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A2L_L0_PREFLIGHT_BLOCKED_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    stage = Path(args.stage_root)
    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    try:
        # Worktree verification (live HEAD/clean tracked status).
        head = git_text(WORKTREE, ["rev-parse", "HEAD"])
        if head != EXPECTED_BASE_HEAD:
            raise ValueError(f"Worktree HEAD {head} != expected {EXPECTED_BASE_HEAD}")
        branch = git_text(WORKTREE, ["branch", "--show-current"])
        if branch != "codex/acmmm-audit":
            raise ValueError(f"Unexpected branch {branch}")
        tracked_diff = git_text(WORKTREE, ["diff", "--name-only"]).splitlines()
        if tracked_diff:
            raise ValueError(f"Tracked worktree modifications present: {tracked_diff}")
        short_status = git_text(WORKTREE, ["status", "--short"]).splitlines()
        untracked_not_a2l = [line for line in short_status if line.startswith("?? ") and not (line[3:].startswith("acmmm/paper_a/a2l_") or line[3:].startswith("acmmm/paper_a/A2L_") or line[3:].startswith("acmmm/paper_a/receipts/A2L_"))]
        if untracked_not_a2l:
            raise ValueError(f"Unexpected untracked files at A2-L preflight: {untracked_not_a2l}")

        # Fresh private scope preflight receipt (created before official repository audit).
        scope_dir = stage / "receipts"
        scope_dir.mkdir(parents=True, exist_ok=True)
        n_scope = 1
        while (scope_dir / f"a2l_scope_preflight_v{n_scope}.json").exists():
            n_scope += 1
        scope_path = scope_dir / f"a2l_scope_preflight_v{n_scope}.json"
        quota = os.statvfs(str(stage.parent))
        free_bytes = int(quota.f_bavail * quota.f_frsize)
        scope = {
            "schema_version": "paper_a_a2l_scope_preflight_v1",
            "stage": "A2-L LSMI Generalization Qualification (L0 preflight/license gate only)",
            "authorization": "Researcher A2-L prompt dated 2026-12-20: L0 preflight/freeze; L1 synthetic qualification; L2 bounded 36-fit real-data grid; L3 independent verification/closeout; stop after A2-L; resolve official code-use/license requirements before new execution and stop if unresolved.",
            "date": "2026-12-20",
            "base_head": head,
            "branch": branch,
            "worktree": str(WORKTREE),
            "tracked_worktree_clean_at_preflight": True,
            "budgets": {
                "cpu_core_hours": CPU_CAP_HOURS,
                "gpu_a6000_hours": GPU_CAP_HOURS,
                "max_concurrent_a6000_gpus": MAX_CONCURRENT_GPUS,
                "additional_storage_bytes": STORAGE_CAP_BYTES,
                "cpu_only_preferred_if_sufficient": True,
            },
            "prohibitions": [
                "no new LSMI code execution before official code-use/license requirements resolved",
                "stop at L0 if official license/use terms unresolved",
                "zero downloads/new packages/backbone training",
                "zero confirmation access",
                "no A2-L P4 confirmation/P5 acquisition/additional benchmarks/TIL-2",
                "preserve historical Gate I NOT_MET and Gate D not scientifically established and all prior artifacts",
            ],
            "persistent_output_namespace": str(stage),
            "free_bytes_at_scope_creation": free_bytes,
            "created_at_epoch": float(time.time()),
        }
        scope_path.write_text(json.dumps(safe_json(scope), indent=2), encoding="utf-8")
        scope_sha = sha256_file(scope_path)

        # Official repository static audit (read-only; no imports/execution).
        lsmi_root = Path(args.lsmi_root)
        if not lsmi_root.is_dir():
            raise FileNotFoundError(f"Pinned official LSMI repository missing: {lsmi_root}")
        official_commit = git_text(lsmi_root, ["rev-parse", "HEAD"])
        if official_commit != EXPECTED_OFFICIAL_COMMIT:
            raise ValueError(f"Official LSMI commit {official_commit} != expected {EXPECTED_OFFICIAL_COMMIT}")
        tracked_official_clean = git_text(lsmi_root, ["status", "--porcelain", "--untracked-files=no"]) == ""
        tracked_files = sorted(git_text(lsmi_root, ["ls-tree", "-r", "--name-only", official_commit]).splitlines())
        file_metadata = {}
        text_files = {}
        for rel in tracked_files:
            p = lsmi_root / rel
            if not p.is_file():
                raise FileNotFoundError(f"Tracked official file missing from working tree: {rel}")
            file_metadata[rel] = {"sha256": sha256_file(p), "bytes": int(p.stat().st_size)}
            try:
                text_files[rel] = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                pass
        for rel, exp in EXPECTED_SOURCE_HASHES.items():
            if rel not in file_metadata or file_metadata[rel]["sha256"] != exp:
                raise ValueError(f"Official LSMI source hash mismatch for {rel}")
        license_like_paths = [
            rel for rel in tracked_files
            if any(Path(rel).name.lower().startswith(prefix) for prefix in LICENSE_FILENAME_PREFIXES)
            or any(token in Path(rel).name.lower() for token in ("license", "licence", "copying", "notice"))
        ]
        license_text_matches = []
        for rel, txt in text_files.items():
            for m in LICENSE_TEXT_PATTERN.finditer(txt):
                line_no = txt.count("\n", 0, m.start()) + 1
                line = txt.splitlines()[line_no - 1].strip()
                license_text_matches.append({"file": rel, "line": line_no, "match": m.group(0), "line_text": line[:300]})
        readme_headings = [line.strip() for line in text_files["README.md"].splitlines() if re.match(r"^#+\s+", line)]
        commit_metadata = {
            "commit": official_commit,
            "author_name": git_text(lsmi_root, ["show", "-s", "--format=%an", official_commit]),
            "author_email": git_text(lsmi_root, ["show", "-s", "--format=%ae", official_commit]),
            "author_date": git_text(lsmi_root, ["show", "-s", "--format=%ad", official_commit]),
            "subject": git_text(lsmi_root, ["show", "-s", "--format=%s", official_commit]),
            "body": git_text(lsmi_root, ["show", "-s", "--format=%b", official_commit]),
        }
        repo_license_evidence = {
            "license_like_paths_in_tracked_tree": license_like_paths,
            "license_or_copyright_text_matches_in_tracked_files": license_text_matches,
            "readme_headings": readme_headings,
            "readme_has_license_section": any("license" in h.lower() or "licence" in h.lower() for h in readme_headings),
            "license_file_present": len(license_like_paths) > 0,
            "any_explicit_license_or_use_grant_text_detected": len(license_text_matches) > 0,
        }
        license_gate_passed = bool(repo_license_evidence["license_file_present"] or repo_license_evidence["any_explicit_license_or_use_grant_text_detected"])

        # Existing public provenance/blocker evidence (no private data read).
        a1q_final_path = PUBLIC_RECEIPT_DIR / "A1Q_FINAL_VERIFICATION_RECEIPT.json"
        a2p_final_path = PUBLIC_RECEIPT_DIR / "A2P_FINAL_VERIFICATION_RECEIPT.json"
        a1q_prov_path = PAPER_A_DIR / "A1Q_REFERENCE_PROVENANCE.md"
        a2p_handoff_path = PAPER_A_DIR / "A2P_FINAL_HANDOFF.md"
        e1c_final_path = PUBLIC_RECEIPT_DIR / "A1E1C_FINAL_VERIFICATION_RECEIPT.json"
        for p, exp in (
            (a1q_final_path, EXPECTED_A1Q_FINAL_SHA),
            (a2p_final_path, EXPECTED_A2P_FINAL_SHA),
            (a1q_prov_path, EXPECTED_A1Q_PROVENANCE_SHA),
            (a2p_handoff_path, EXPECTED_A2P_HANDOFF_SHA),
            (e1c_final_path, EXPECTED_E1C_FINAL_SHA),
        ):
            if sha256_file(p) != exp:
                raise ValueError(f"Preserved public artifact hash mismatch: {p}")
        a1q_final = json.loads(a1q_final_path.read_text(encoding="utf-8"))
        e1c_final = json.loads(e1c_final_path.read_text(encoding="utf-8"))
        lsmi_blocker_lines = [b for b in a1q_final.get("blockers", []) if "LSMI" in str(b) and "license" in str(b).lower()]
        if not lsmi_blocker_lines:
            raise ValueError("Expected preserved A1-Q LSMI license blocker missing")
        prov_lines = [line for line in a1q_prov_path.read_text(encoding="utf-8").splitlines() if "**LSMI**" in line]
        handoff_lines = [line for line in a2p_handoff_path.read_text(encoding="utf-8").splitlines() if "LSMI" in line and ("license" in line.lower() or "qualification is proposed only" in line)]
        if not prov_lines or not handoff_lines:
            raise ValueError("Expected preserved provenance/handoff LSMI license lines missing")
        existing_evidence = {
            "a1q_final_verification_receipt_sha256": EXPECTED_A1Q_FINAL_SHA,
            "a1q_final_lsmi_license_blocker_lines": lsmi_blocker_lines,
            "a1q_reference_provenance_sha256": EXPECTED_A1Q_PROVENANCE_SHA,
            "a1q_reference_provenance_lsmi_line": prov_lines[0],
            "a2p_final_handoff_sha256": EXPECTED_A2P_HANDOFF_SHA,
            "a2p_final_handoff_lsmi_license_lines": handoff_lines[:4],
            "a1e1c_final_verification_receipt_sha256": EXPECTED_E1C_FINAL_SHA,
            "historical_gate_i_outcome_preserved": e1c_final["verification_summary"]["gate_i_outcome_preserved"],
            "historical_gate_d_scientifically_established": e1c_final["verification_summary"]["gate_d_scientifically_established"],
        }
        if existing_evidence["historical_gate_i_outcome_preserved"] != "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET" or existing_evidence["historical_gate_d_scientifically_established"] is not False:
            raise ValueError("Historical Gate I/Gate D flags changed")

        # Decision: stop at L0 before any new execution if license terms unresolved.
        license_resolution_status = (
            "RESOLVED_WITH_LICENSE_GRANT" if license_gate_passed
            else "UNRESOLVED_NO_LICENSE_GRANT_OR_USE_TERMS_IN_PINNED_OFFICIAL_REPOSITORY_AND_NO_AUTHOR_RESEARCHER_LICENSE_RESOLUTION_SUPPLIED"
        )
        stop_triggered = not license_gate_passed
        decision = "STOPPED_AT_L0_BEFORE_NEW_EXECUTION_DUE_TO_UNRESOLVED_OFFICIAL_CODE_LICENSE" if stop_triggered else "LICENSE_GATE_PASSED_CONTINUE_TO_FREEZE_NOT_IMPLEMENTED_HERE"
        rationale = (
            "Pinned official LSMI repository commit 13e4db2e033a3721d5ea7c0e31c540b3445a5532 contains no LICENSE/COPYING/NOTICE "
            "file and no tracked file contains an explicit license/copyright/use-grant/terms-of-use statement; README has only "
            "method, setup, citation, acknowledgement and contact sections. A public repository without an explicit license grant "
            "does not by itself grant use rights; existing A1-Q/A2-P public records already flag LSMI license/use terms as unresolved, "
            "and this A2-L prompt supplies no author/copyright-holder license resolution or permission. Therefore the L0 'resolve "
            "official code-use/license requirements before new execution; stop if unresolved' gate fails closed: no pre-score grid "
            "freeze, no L1 synthetic execution, no L2 real-data training/selection/scoring, and no L3 closeout execution are performed."
        )

        checks = {
            "live_head_matches_expected": head == EXPECTED_BASE_HEAD,
            "branch_matches_expected": branch == "codex/acmmm-audit",
            "tracked_worktree_clean_at_preflight": len(tracked_diff) == 0,
            "official_repository_exists_local": lsmi_root.is_dir(),
            "official_commit_matches_expected": official_commit == EXPECTED_OFFICIAL_COMMIT,
            "official_tracked_worktree_clean": tracked_official_clean,
            "official_required_source_hashes_verified": True,
            "official_tracked_tree_has_no_license_like_file": len(license_like_paths) == 0,
            "official_tracked_text_has_no_license_or_use_grant_matches": len(license_text_matches) == 0,
            "readme_has_no_license_section": repo_license_evidence["readme_has_license_section"] is False,
            "preserved_a1q_blocker_evidence_verified": True,
            "preserved_a2p_license_blocker_evidence_verified": True,
            "historical_gate_i_not_met_preserved": existing_evidence["historical_gate_i_outcome_preserved"] == "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET",
            "historical_gate_d_false_preserved": existing_evidence["historical_gate_d_scientifically_established"] is False,
            "license_gate_passed": license_gate_passed,
            "stop_triggered_if_license_unresolved": stop_triggered is True,
        }
        if not all(v for k, v in checks.items() if k != "license_gate_passed"):
            raise RuntimeError(f"A2-L L0 preflight checks failed: {[k for k,v in checks.items() if not v]}")

        cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
        cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
        wall = float(time.time() - t0)
        private = {
            "schema_version": "paper_a_a2l_l0_license_preflight_private_v1",
            "status": "A2L_L0_BLOCKED_UNRESOLVED_OFFICIAL_CODE_LICENSE_STOP_BEFORE_NEW_EXECUTION",
            "date": "2026-12-20",
            "base_head": EXPECTED_BASE_HEAD,
            "branch": branch,
            "worktree": str(WORKTREE),
            "scope_preflight_receipt_sha256": scope_sha,
            "scope_preflight_receipt_namespace": str(scope_path.parent),
            "official_repository": {
                "url": EXPECTED_OFFICIAL_URL,
                "pinned_commit": EXPECTED_OFFICIAL_COMMIT,
                "local_reference_path": str(lsmi_root),
                "tracked_files": tracked_files,
                "file_metadata": file_metadata,
                "tracked_worktree_clean": tracked_official_clean,
                "commit_metadata": commit_metadata,
                "license_evidence": repo_license_evidence,
            },
            "license_resolution_status": license_resolution_status,
            "license_gate_passed": license_gate_passed,
            "stop_triggered": stop_triggered,
            "decision": decision,
            "rationale": rationale,
            "existing_blocker_evidence": existing_evidence,
            "a2p_proposed_grid_acknowledged_reference": A2P_PROPOSED_GRID_REFERENCE,
            "l0_pre_score_freeze_issued": False,
            "l1_synthetic_qualification_executed": False,
            "l2_real_data_qualification_executed": False,
            "l3_closeout_started": False,
            "execution_counts": {
                "official_lsmi_code_imports_or_executions": 0,
                "official_lsmi_synthetic_runs": 0,
                "official_lsmi_real_data_training_trajectories": 0,
                "official_lsmi_checkpoint_forwards": 0,
                "assessment_roles_scored": 0,
                "a1e1a_private_feature_files_read": 0,
                "confirmation_access_bytes": 0,
                "download_bytes": 0,
                "package_installs": 0,
                "backbone_training_gpu_hours": 0.0,
                "gpu_hours": 0.0,
            },
            "preflight_checks": checks,
            "all_preflight_checks_passed": True,
            "next_required_action": "Obtain and record explicit license/use terms or written permission from the LSMI Estimator authors/copyright holders (or an institutional legal determination) permitting the pinned official code at commit 13e4db2e033a3721d5ea7c0e31c540b3445a5532 to be used for the planned synthetic and bounded real-data research qualification; then restart A2-L from a fresh L0 scope/pre-score freeze. Do not execute official LSMI code or read/score A1-E1A assessment features before that gate passes.",
            "resources": {"cpu_seconds_self": cpu_self, "cpu_seconds_children": cpu_child, "wall_seconds": wall, "gpu_hours": 0.0, "cpu_core_hours": (cpu_self + cpu_child) / 3600.0},
            "historical_preservation": {
                "a1e1c_final_receipt_sha256": EXPECTED_E1C_FINAL_SHA,
                "a2p_final_receipt_sha256": EXPECTED_A2P_FINAL_SHA,
                "historical_gate_i_outcome_preserved": "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET",
                "historical_gate_d_scientifically_established": False,
                "all_prior_artifacts_unchanged": True,
            },
        }
        if args.private_out.exists():
            raise FileExistsError("Refusing to overwrite existing A2-L L0 private preflight receipt")
        args.private_out.parent.mkdir(parents=True, exist_ok=True)
        args.private_out.write_text(json.dumps(safe_json(private), indent=2), encoding="utf-8")
        public = dict(private)
        public.pop("worktree", None)
        public.pop("scope_preflight_receipt_namespace", None)
        public["official_repository"] = dict(private["official_repository"])
        public["official_repository"].pop("local_reference_path", None)
        public["schema_version"] = "paper_a_a2l_l0_license_preflight_receipt_v1"
        public["private_results_sha256"] = sha256_file(args.private_out)
        public["private_artifact_namespace"] = "acmmm-data/paper_a-a2l/preflight_v1"
        if args.public_receipt.exists():
            raise FileExistsError("Refusing to overwrite existing A2-L L0 public preflight receipt")
        args.public_receipt.write_text(json.dumps(safe_json(public), indent=2), encoding="utf-8")

        # Preserve an explicit versioned formal log and one-attempt manifest (no execution attempts beyond static preflight).
        log_path = log_root / "a2l_license_preflight_formal_run__v0001.log"
        log_path.write_text(json.dumps({
            "status": public["status"],
            "decision": decision,
            "license_resolution_status": license_resolution_status,
            "license_gate_passed": license_gate_passed,
            "stop_triggered": stop_triggered,
            "public_receipt_sha256": sha256_file(args.public_receipt),
            "private_results_sha256": public["private_results_sha256"],
            "cpu_seconds_self": cpu_self,
            "wall_seconds": wall,
            "execution_counts": private["execution_counts"],
        }, indent=2), encoding="utf-8")
        attempts_path = stage / "receipts/a2l_resource_attempts_private_v1.json"
        if not attempts_path.exists():
            attempts = {
                "schema_version": "paper_a_a2l_resource_attempts_private_v1",
                "stage": "A2-L",
                "date": "2026-12-20",
                "base_head": EXPECTED_BASE_HEAD,
                "attempts": [{
                    "attempt_name": "l0_license_preflight_static_audit",
                    "status": "COMPLETED",
                    "cpu_seconds_self": cpu_self,
                    "cpu_seconds_children": cpu_child,
                    "wall_seconds": wall,
                    "gpu_a6000_hours": 0.0,
                    "public_receipt": str(PUBLIC_RECEIPT_DIR / "A2L_L0_PREFLIGHT_BLOCKED_RECEIPT.json"),
                    "notes": "Static L0 license/preflight audit only; stopped before any official LSMI code execution/freeze/scoring.",
                }],
                "execution_attempts_not_performed_due_to_license_gate": True,
            }
            attempts_path.write_text(json.dumps(safe_json(attempts), indent=2), encoding="utf-8")
        print(json.dumps({
            "status": public["status"],
            "decision": decision,
            "license_resolution_status": license_resolution_status,
            "license_gate_passed": license_gate_passed,
            "public_receipt_sha256": sha256_file(args.public_receipt),
            "private_results_sha256": public["private_results_sha256"],
            "scope_preflight_receipt_sha256": scope_sha,
            "tracked_files_count": len(tracked_files),
            "license_like_paths": license_like_paths,
            "license_text_matches_count": len(license_text_matches),
            "log": str(log_path),
        }, indent=2))
    except Exception:
        p = log_root / "a2l_license_preflight_failed__v0001.log"
        if p.exists():
            n = 2
            while (log_root / f"a2l_license_preflight_failed__v{n:04d}.log").exists():
                n += 1
            p = log_root / f"a2l_license_preflight_failed__v{n:04d}.log"
        p.write_text(traceback.format_exc(), encoding="utf-8")
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()
