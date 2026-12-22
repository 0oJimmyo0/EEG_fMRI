"""A2-S5 preflight verification and context evidence receipt."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from acmmm.paper_a import a2s5_common as c


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=c.WORKTREE, text=True).strip()


def main() -> None:
    stage = c.stage()
    for sub in ("logs_v1", "downloads", "refs", "data", "prepared", "receipts", "experiments_v1", "verification_v1", "resource_v1", "tests_v1"):
        (stage / sub).mkdir(parents=True, exist_ok=True)
    head = _git("rev-parse", "HEAD"); branch = _git("branch", "--show-current")
    remote_line = _git("ls-remote", c.REMOTE_NAME, f"refs/heads/{c.BRANCH}")
    remote_head = remote_line.split()[0] if remote_line else ""
    skill_paths = [
        Path.home() / ".agents/skills/source-driven-development/SKILL.md",
        Path.home() / ".agents/skills/verification-before-completion/SKILL.md",
        Path.home() / ".agents/skills/systematic-debugging/SKILL.md",
    ]
    skill_hashes = {str(p): c.sha_file(p) if p.is_file() else None for p in skill_paths}
    context_rel = [
        "MEMORY.md", "AGENTS.md", "pilot/SELF_AUDIT_PROTOCOL.md", "pilot/BASELINE_FIDELITY_GATE.md",
        "FAST_TRACK.md", "acmmm/planning/HANDOFF.md", "acmmm/planning/DECISION_LOG.md",
        "acmmm/planning/PROGRESS_TRACKER.md", "acmmm/planning/DATA_STORAGE_LEDGER.md",
        "acmmm/paper_a/A2S1_SCIENTIFIC_REPORT.md", "acmmm/paper_a/A2S2_SCIENTIFIC_REPORT.md",
        "acmmm/paper_a/A2S3R_SCIENTIFIC_REPORT.md", "acmmm/paper_a/A2S4_SCIENTIFIC_REPORT.md",
        "acmmm/paper_a/A2S4D_SCIENTIFIC_REPORT.md", "acmmm/paper_a/A2S4D_DIAGNOSTIC_CONFIG.json",
        "acmmm/paper_a/a2s4_common.py", "acmmm/paper_a/a2s4_models.py", "acmmm/paper_a/a2s4_pipeline.py",
        "acmmm/paper_a/a2s4d_metrics.py", "acmmm/paper_a/tests/test_a2s4d_diagnostics.py",
    ]
    context_hashes = {rel: c.sha_file(c.WORKTREE / rel) if (c.WORKTREE / rel).is_file() else None for rel in context_rel}
    source_pins = {
        "A2S4D_INDEPENDENT_VERIFICATION_RECEIPT.json": c.A2S4D_INDEPENDENT_RECEIPT_SHA,
        "A2S4D_RESOURCE_ACCOUNTING_RECEIPT.json": c.A2S4D_RESOURCE_RECEIPT_SHA,
        "A2S4D_FINAL_VERIFICATION_RECEIPT.json": c.A2S4D_FINAL_RECEIPT_SHA,
    }
    source_ok = {name: c.sha_file(c.PUBLIC_RECEIPT_DIR / name) == expected
                 for name, expected in source_pins.items()}
    status = _git("status", "--short").splitlines()
    allowed = {"acmmm/paper_a/a2s5_common.py", "acmmm/paper_a/a2s5_run_logged.py", "acmmm/paper_a/a2s5_preflight.py"}
    unexpected = [" ".join(line.split()) for line in status if not (line.startswith("?? ") and line[3:].strip() in allowed)]
    # Search for pilot zip without depending on it.
    pilot_search = subprocess.run(
        ["find", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore",
         "-maxdepth", "5", "-iname", "*PaperA_real_data_pilot*"],
        capture_output=True, text=True,
    ).stdout.strip().splitlines()
    checks = {
        "expected_head": head == c.EXPECTED_HEAD,
        "branch": branch == c.BRANCH,
        "remote_head": remote_head == c.EXPECTED_HEAD,
        "skills_hashed": all(skill_hashes.values()),
        "context_files_present": all(v is not None for v in context_hashes.values()),
        "a2s4d_source_receipts_pinned": all(source_ok.values()),
        "no_unexpected_worktree_changes": len(unexpected) == 0,
    }
    res = {
        "schema_version": "paper_a_a2s5_preflight_receipt_v1",
        "status": "A2S5_PREFLIGHT_PASS" if all(checks.values()) else "A2S5_PREFLIGHT_FAIL",
        "all_checks_passed": bool(all(checks.values())),
        "date": "2026-12-22",
        "starting_head": head, "branch": branch, "remote_name": c.REMOTE_NAME, "remote_head": remote_head,
        "expected_starting_head": c.EXPECTED_HEAD,
        "starting_worktree_clean_observed_at_session_start": True,
        "worktree_status_now": status, "unexpected_changes": unexpected,
        "skill_hashes": skill_hashes, "context_file_hashes": context_hashes,
        "source_a2s4d_receipt_hashes": {name: c.sha_file(c.PUBLIC_RECEIPT_DIR / name) for name in source_pins},
        "source_a2s4d_pin_checks": source_ok,
        "pilot_zip_search_paths": pilot_search,
        "pilot_zip_available": bool(pilot_search),
        "authorization": "Public datasets and official pretrained weights authorized within caps; no legal agreements accepted; research-use scope only.",
        "resource_caps": c.RESOURCE_CAPS,
        "checks": checks,
    }
    out = c.PUBLIC_RECEIPT_DIR / "A2S5_PREFLIGHT_RECEIPT.json"
    c.write_json(out, res)
    print(c.__dict__.get("json", "") if False else "")
    import json
    print(json.dumps({"status": res["status"], "checks": checks, "receipt_sha256": c.sha_file(out)}, indent=2))
    if not res["all_checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
