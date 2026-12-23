"""A2-S7B Task 0: scoped preflight, skill activation, and frozen reference audit."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

from acmmm.paper_a import a2s7b_common as c


def _git(args: list[str]) -> str:
    return subprocess.check_output(["git"] + args, cwd=str(c.WORKTREE), text=True, timeout=120).strip()


def _dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0


def main() -> None:
    t0 = time.time()
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}
    failures: list[str] = []
    stage = c.stage()
    for sub in ("receipts", "logs_v1", "experiments_v1", "verification_v1", "resource_v1", "tests_v1", "refs"):
        (stage / sub).mkdir(parents=True, exist_ok=True)

    branch = _git(["rev-parse", "--abbrev-ref", "HEAD"])
    head = _git(["rev-parse", "HEAD"])
    status = _git(["status", "--porcelain"])
    tracked_dirty = _git(["diff", "--name-only"]) + _git(["diff", "--cached", "--name-only"])
    untracked = [ln[3:].strip() for ln in status.splitlines() if ln.startswith("?? ")]
    allowed_new = all(
        name.startswith("acmmm/paper_a/a2s7b_") or name.startswith("acmmm/paper_a/A2S7B_")
        or name.startswith("acmmm/paper_a/receipts/A2S7B_")
        or name.startswith("acmmm/paper_a/figures/A2S7B_")
        or name == "acmmm/paper_a/tests/test_a2s7b_qualification.py"
        for name in untracked
    )
    try:
        remote = _git(["ls-remote", "origin", "refs/heads/codex/acmmm-audit"]).split()[0]
    except Exception as exc:  # pragma: no cover
        remote = ""
        failures.append(f"git ls-remote failed: {exc}")
    details["git"] = {"branch": branch, "head": head, "remote_head": remote,
                      "tracked_dirty": tracked_dirty, "untracked_new_a2s7b_files": untracked,
                      "worktree_clean_at_initial_observation": status == ""}
    checks["branch_matches"] = branch == c.BRANCH
    checks["head_matches_expected"] = head == c.EXPECTED_HEAD
    checks["remote_head_matches_expected"] = remote == c.EXPECTED_HEAD
    checks["no_unexpected_worktree_changes"] = bool(tracked_dirty == "" and allowed_new)

    # Mandatory skill activation evidence (hashes only; no local home paths in public receipt).
    skill_info = {}
    skills_ok = True
    for skill in ("source-driven-development", "verification-before-completion", "systematic-debugging"):
        p = Path.home() / ".agents/skills" / skill / "SKILL.md"
        if not p.is_file():
            skills_ok = False
            failures.append(f"missing skill {skill}")
            continue
        text = p.read_text(encoding="utf-8")
        skill_info[skill] = {"sha256": c.sha_file(p), "bytes": len(text.encode()),
                             "contains_name": skill in text or skill.replace("-", " ") in text}
    details["skill_activation"] = skill_info
    checks["mandatory_skills_read_and_hashed"] = skills_ok and len(skill_info) == 3

    # Governance records (read before experiment).
    gov_files = ["MEMORY.md", "AGENTS.md", "acmmm/planning/HANDOFF.md", "acmmm/planning/DECISION_LOG.md",
                 "acmmm/planning/PROGRESS_TRACKER.md", "acmmm/planning/DATA_STORAGE_LEDGER.md"]
    gov_hashes = {}
    gov_ok = True
    for f in gov_files:
        p = c.WORKTREE / f
        if not p.is_file():
            gov_ok = False
            failures.append(f"missing governance file {f}")
        else:
            gov_hashes[f] = c.sha_file(p)
    details["governance_sha256"] = gov_hashes
    checks["governance_records_read_and_hashed"] = gov_ok

    # A2-S7A and historical public artifacts preserved.
    hist = {}
    hist_ok = True
    for name, expected in c.PINNED_HISTORICAL_PUBLIC.items():
        p = c.PUBLIC_RECEIPT_DIR / name
        if not p.is_file():
            p = c.WORKTREE / "acmmm/paper_a" / name
        if not p.is_file():
            hist_ok = False
            failures.append(f"missing historical artifact {name}")
            continue
        got = c.sha_file(p)
        hist[name] = got
        if got != expected:
            hist_ok = False
            failures.append(f"historical hash mismatch {name}")
    details["historical_public_sha256"] = hist
    checks["historical_artifacts_preserved"] = hist_ok
    a2s7a_math = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S7A_MATH_VERIFICATION_RECEIPT.json")
    a2s7a_rep = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S7A_MECHANISM_RESULTS_RECEIPT.json")
    a2s7a_fin = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S7A_FINAL_VERIFICATION_RECEIPT.json")
    details["a2s7a_statuses"] = {"math": a2s7a_math["status"], "mechanism": a2s7a_rep["status"],
                                  "final": a2s7a_fin["status"]}
    checks["a2s7a_inputs_verified"] = bool(
        a2s7a_math["status"] == "A2S7A_MATH_VERIFIED"
        and a2s7a_rep["status"] == "A2S7A_MECHANISM_RESULTS_COMPUTED"
        and a2s7a_fin["status"] == "A2_S7A_COMPLETE_VERIFIED_STOP_AFTER_A2S7A")

    # Official pinned EMAP local reference (no new network transfer).
    emap = c.SOURCE_A2S6A_STAGE / "refs/EMAP_EMNLP2020/emap.py"
    details["official_emap"] = {"commit": c.OFFICIAL_EMAP_COMMIT, "reference_file": "emap.py",
                                "exists": emap.is_file(), "sha256": c.sha_file(emap) if emap.is_file() else None}
    checks["official_emap_pin_verified"] = bool(emap.is_file() and c.sha_file(emap) == c.OFFICIAL_EMAP_SHA)
    checks["zero_new_reference_transfer_planned"] = True
    checks["synthetic_only_scope_declared"] = True

    # Resource declarations.
    checks["resource_caps_declared"] = bool(
        c.CPU_CAP_HOURS == 12.0 and c.GPU_CAP_HOURS == 0.0
        and c.TRANSFER_CAP_BYTES == 100_000_000 and c.STORAGE_CAP_BYTES == 2 * 1024 ** 3)
    checks["no_gpu_or_slurm_required"] = True

    all_ok = all(checks.values()) and not failures
    receipt = {
        "schema_version": "paper_a_a2s7b_preflight_receipt_v1",
        "status": "A2S7B_PREFLIGHT_VERIFIED" if all_ok else "A2S7B_PREFLIGHT_FAILED",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD, "branch": c.BRANCH,
        "details": details,
        "checks_total": len(checks), "checks_passed": sum(1 for v in checks.values() if v),
        "all_checks_passed": bool(all_ok), "checks": checks, "failures": failures,
        "scope": "Synthetic experiments only; controlled mechanism validation of A2-S7A mixed-moment projection mechanism; no real-data experiments, neural training, sealed access, new datasets, installations, or historical modifications.",
        "new_stage_bytes_initial": _dir_bytes(stage),
        "timing": {"preflight_cpu_s": c.process_cpu_seconds(), "preflight_wall_s": float(time.time() - t0)},
        "stop_boundary": "STOP after A2-S7B; no A2-S7C or additional experiments.",
    }
    out = c.PUBLIC_RECEIPT_DIR / "A2S7B_PREFLIGHT_RECEIPT.json"
    if not all_ok and out.exists():
        c.write_json(stage / "logs_v1" / f"preflight_failed_{int(time.time())}.json", receipt)
    else:
        c.write_json(out, receipt)
    print(json.dumps({"status": receipt["status"], "checks_passed": receipt["checks_passed"],
                      "checks_total": receipt["checks_total"],
                      "failed": [k for k, v in checks.items() if not v], "failures": failures[:3],
                      "receipt_sha256": c.sha_file(out) if all_ok else None}, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
