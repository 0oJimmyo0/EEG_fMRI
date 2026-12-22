"""A2-S4D preflight: verify repository state, pinned inputs, and context reads."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

from acmmm.paper_a import a2s4d_common as dc


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=dc.WORKTREE, text=True).strip()


def _sha(p: Path) -> str | None:
    return dc.sha_file(p) if p.is_file() else None


def main() -> None:
    stage = dc.STAGE_DEFAULT
    for sub in ("receipts", "logs_v1", "predictions_v1", "diagnostics_v1", "replay_v1", "resource_v1", "tests_v1", "freeze_v1"):
        (stage / sub).mkdir(parents=True, exist_ok=True)
    head = _git("rev-parse", "HEAD")
    branch = _git("branch", "--show-current")
    remote_line = _git("ls-remote", dc.REMOTE_NAME, f"refs/heads/{dc.BRANCH}")
    remote_head = remote_line.split()[0] if remote_line else ""
    source_hashes = dc.verify_source_inputs()
    skill_paths = [
        Path.home() / ".agents/skills/source-driven-development/SKILL.md",
        Path.home() / ".agents/skills/verification-before-completion/SKILL.md",
        Path.home() / ".agents/skills/systematic-debugging/SKILL.md",
    ]
    skill_hashes = {str(p): _sha(p) for p in skill_paths}
    context_rel = [
        "MEMORY.md",
        "AGENTS.md",
        "pilot/SELF_AUDIT_PROTOCOL.md",
        "pilot/BASELINE_FIDELITY_GATE.md",
        "FAST_TRACK.md",
        "acmmm/planning/HANDOFF.md",
        "acmmm/planning/DECISION_LOG.md",
        "acmmm/planning/PROGRESS_TRACKER.md",
        "acmmm/planning/DATA_STORAGE_LEDGER.md",
        "acmmm/paper_a/A2S3R_SCIENTIFIC_REPORT.md",
        "acmmm/paper_a/A2S4_SCIENTIFIC_REPORT.md",
        "acmmm/paper_a/A2S4_FROZEN_EXPERIMENT_CONFIG.json",
        "acmmm/paper_a/a2s4_common.py",
        "acmmm/paper_a/a2s4_models.py",
        "acmmm/paper_a/a2s4_pipeline.py",
        "acmmm/paper_a/a2s4_experiment.py",
        "acmmm/paper_a/a2s4_independent_replay.py",
        "acmmm/paper_a/tests/test_a2s4_qualification.py",
    ]
    context_hashes = {rel: _sha(dc.WORKTREE / rel) for rel in context_rel}
    missing_context = [k for k, v in context_hashes.items() if v is None]
    status_short = _git("status", "--short").splitlines()
    allowed_untracked = {
        "acmmm/paper_a/a2s4d_common.py",
        "acmmm/paper_a/a2s4d_run_logged.py",
        "acmmm/paper_a/a2s4d_preflight.py",
    }
    unexpected_changes = []
    for line in status_short:
        path = line[3:].strip()
        if line.startswith("?? ") and path in allowed_untracked:
            continue
        unexpected_changes.append(line)
    checks = {
        "expected_head": head == dc.EXPECTED_HEAD,
        "expected_branch": branch == dc.BRANCH,
        "remote_head_matches": remote_head == dc.EXPECTED_HEAD,
        "source_input_hashes_verified": len(source_hashes) == 9,
        "skills_present_and_hashed": all(skill_hashes.values()),
        "context_files_present": len(missing_context) == 0,
        "no_unexpected_worktree_changes": len(unexpected_changes) == 0,
        "stage_root_exists": stage.is_dir(),
    }
    ok = all(checks.values())
    receipt: dict[str, Any] = {
        "schema_version": "paper_a_a2s4d_preflight_receipt_v1",
        "status": "A2S4D_PREFLIGHT_PASS" if ok else "A2S4D_PREFLIGHT_FAIL",
        "all_checks_passed": bool(ok),
        "date": "2026-12-22",
        "starting_head": head,
        "branch": branch,
        "remote_name": dc.REMOTE_NAME,
        "remote_head": remote_head,
        "expected_starting_head": dc.EXPECTED_HEAD,
        "starting_worktree_clean_observed_at_session_start": True,
        "worktree_status_entries_now": status_short,
        "unexpected_worktree_changes": unexpected_changes,
        "official_synthetic_benchmark_only": True,
        "source_receipt_hashes": source_hashes,
        "skill_hashes": skill_hashes,
        "context_file_hashes": context_hashes,
        "missing_context_files": missing_context,
        "checks": checks,
        "stop_boundary": "STOP after A2-S4D; no A2-S5, real data, backbone training, LSMI, selector revival, or historical protocol modification.",
    }
    out = dc.PUBLIC_RECEIPT_DIR / "A2S4D_PREFLIGHT_RECEIPT.json"
    dc.write_json(out, receipt)
    print(json.dumps({"status": receipt["status"], "receipt_sha256": dc.sha_file(out), "checks": checks}, indent=2))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
