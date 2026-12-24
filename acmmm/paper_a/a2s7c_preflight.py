"""A2-S7C Task 0 preflight: scope, pins, skills, data and reference verification."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from acmmm.paper_a import a2s7c_common as c


def _git(args: list[str]) -> str:
    return subprocess.check_output(["git"] + args, cwd=str(c.WORKTREE), text=True, timeout=120).strip()


def main() -> None:
    t0 = time.time()
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}
    failures: list[str] = []
    stage = c.stage()
    for sub in ("receipts", "logs_v1", "experiments_v1", "models_v1", "projection_cases_v1",
                "projection_meta_v1", "verification_v1", "resource_v1", "tests_v1", "refs"):
        (stage / sub).mkdir(parents=True, exist_ok=True)

    branch = _git(["rev-parse", "--abbrev-ref", "HEAD"])
    head = _git(["rev-parse", "HEAD"])
    status = _git(["status", "--porcelain"])
    tracked_dirty = (_git(["diff", "--name-only"]) + "\n" + _git(["diff", "--cached", "--name-only"])).strip()
    untracked = [ln[3:].strip() for ln in status.splitlines() if ln.startswith("?? ")]
    allowed_prefixes = ("acmmm/paper_a/a2s7c_", "acmmm/paper_a/A2S7C_",
                        "acmmm/paper_a/receipts/A2S7C_", "acmmm/paper_a/figures/A2S7C_",
                        "acmmm/paper_a/tests/test_a2s7c_")
    unexpected = [n for n in untracked if not n.startswith(allowed_prefixes)]
    try:
        remote = _git(["ls-remote", "origin", "refs/heads/codex/acmmm-audit"]).split()[0]
    except Exception as exc:  # pragma: no cover
        remote = ""
        failures.append(f"git ls-remote failed: {exc}")
    details["git"] = {"branch": branch, "head": head, "remote_head": remote,
                      "tracked_dirty": [x for x in tracked_dirty.splitlines() if x],
                      "untracked_new_a2s7c_files": sorted(untracked),
                      "unexpected_untracked_files": unexpected,
                      "worktree_clean_at_initial_observation": status == ""}
    checks["branch_matches"] = branch == c.BRANCH
    checks["head_matches_expected"] = head == c.EXPECTED_HEAD
    checks["remote_head_matches_expected"] = remote == c.EXPECTED_HEAD
    checks["no_tracked_modifications"] = tracked_dirty == ""
    checks["only_allowed_new_a2s7c_files"] = len(unexpected) == 0

    # Mandatory skills: existence + hashes (no local home paths in public receipt).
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
    checks["mandatory_skills_read_and_hashed"] = bool(skills_ok and len(skill_info) == 3)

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
    details["governance_hashes"] = gov_hashes
    checks["governance_files_present_and_hashed"] = bool(gov_ok)

    # Pinned historical public artifacts unchanged.
    pinned = {}
    pin_ok = True
    for rel, exp in c.PINNED_HISTORICAL_PUBLIC.items():
        p = c.WORKTREE / "acmmm/paper_a" / rel
        got = c.sha_file(p) if p.is_file() else None
        pinned[rel] = {"expected": exp, "got": got, "match": got == exp}
        if got != exp:
            pin_ok = False
            failures.append(f"historical pin mismatch {rel}")
    details["pinned_historical_public"] = pinned
    checks["historical_public_pins_verified"] = bool(pin_ok)

    # Pinned official reference files (local reuse; zero new transfer).
    refs = {}
    refs_ok = True
    for rel, exp in c.PINNED_OFFICIAL_FILES.items():
        p = c.SOURCE_A2S6B_REFS / rel
        got = c.sha_file(p) if p.is_file() else None
        refs[rel] = {"expected": exp, "got": got, "match": got == exp}
        if got != exp:
            refs_ok = False
            failures.append(f"official ref mismatch {rel}")
    # CoMM pinned commit recorded in historical A2-S4 receipt.
    a2s4_rec = c.read_json(c.WORKTREE / "acmmm/paper_a/receipts/A2S4_TASK1_FIDELITY_RECEIPT.json")
    comm_commit_ok = (a2s4_rec.get("source_info", {}).get("commit") == c.COMM_COMMIT)
    refs["CoMM_source_commit"] = {"expected": c.COMM_COMMIT, "match": comm_commit_ok}
    if not comm_commit_ok:
        failures.append("CoMM commit pin mismatch")
    # MultiBench adapter source identical to official adapted reference file.
    adapter = c.WORKTREE / "acmmm/paper_a/a2s6b_official_common_fusions.py"
    adapter_ok = adapter.is_file() and c.sha_file(adapter) == c.MULTIBENCH_COMMON_FUSIONS_SHA
    refs["multibench_adapter_sha"] = {"expected": c.MULTIBENCH_COMMON_FUSIONS_SHA,
                                       "match": bool(adapter_ok)}
    if not adapter_ok:
        failures.append("MultiBench adapter hash mismatch")
    details["official_references"] = refs
    checks["official_reference_pins_verified"] = bool(refs_ok and comm_commit_ok and adapter_ok)

    # CoMM cached features present with expected shapes for all 10 generation seeds.
    comm_feat = {}
    comm_ok = True
    for seed in c.COMM_GENERATION_SEEDS:
        fpath = c.SOURCE_A2S4_STAGE / "features" / f"seed{seed}" / "resnet18_imagenet1k_v1_pooled_features.npz"
        dpath = c.SOURCE_A2S4_STAGE / "data" / f"trifeatures_seed{seed}"
        if not fpath.is_file() or not dpath.is_dir():
            comm_ok = False
            failures.append(f"missing CoMM artifacts seed{seed}")
            continue
        try:
            z = np_load_keys(fpath)
            shapes_ok = (z["train"].shape == (2400, 512) and z["test"].shape == (200, 512))
            comm_feat[str(seed)] = {"sha256": c.sha_file(fpath), "train_shape": list(z["train"].shape),
                                    "test_shape": list(z["test"].shape), "shapes_ok": bool(shapes_ok),
                                    "data_dir_present": True}
            if not shapes_ok:
                comm_ok = False
                failures.append(f"unexpected CoMM feature shape seed{seed}")
        except Exception as exc:
            comm_ok = False
            failures.append(f"CoMM feature read failure seed{seed}: {exc}")
    details["comm_cached_features"] = comm_feat
    checks["comm_cached_features_verified"] = bool(comm_ok and len(comm_feat) == 10)

    # A2-S5 prepared qualified development data present and hash-pinned.
    a2s5_expected = {
        "mosi_dev_features_private_v1.npz": "1331246b7face8eca3028b2d3569f2ab0d32009d2e96e46c7b064bb281ff5053",
        "enrico_dev_features_private_v1.npz": "4a68f91032609f43d4c19b1012d35cb4e157811ac64620f1b955bee987c8eb7f",
        "har_dev_features_private_v1.npz": "e493ba123a3c4b190d58f17d498b3bcea9704b5f785868ef756da8e74a9e41b7",
        "splits_private_v1.json": "6eab1d2e08dd10c6215c80e7a74015e6dc9e01c4251f68beb302700cc8181f91",
        "enrico_dev_manifest_private_v1.json": "590678e5fa56cd1254298f848364c3509cd1cd38f1e54f2ed848899787730cff",
    }
    a2s5_info = {}
    a2s5_ok = True
    for name, exp in a2s5_expected.items():
        p = c.SOURCE_A2S5_STAGE / "prepared" / name
        got = c.sha_file(p) if p.is_file() else None
        a2s5_info[name] = {"expected": exp, "got": got, "match": got == exp}
        if got != exp:
            a2s5_ok = False
            failures.append(f"A2-S5 prepared mismatch {name}")
    details["a2s5_prepared"] = a2s5_info
    checks["a2s5_prepared_data_verified"] = bool(a2s5_ok)

    env = {"python": sys.version.split()[0], "platform": platform.platform(),
           "cpu_count": os.cpu_count()}
    try:
        import numpy, scipy, sklearn, torch
        env.update({"numpy": numpy.__version__, "scipy": scipy.__version__,
                    "sklearn": sklearn.__version__, "torch": torch.__version__,
                    "cuda_available": bool(torch.cuda.is_available())})
    except Exception as exc:
        failures.append(f"environment import failure: {exc}")
    details["environment"] = env
    checks["environment_imports_ok"] = "torch" in env

    ok = all(checks.values())
    receipt = {
        "schema_version": "paper_a_a2s7c_preflight_receipt_v1",
        "status": "A2S7C_PREFLIGHT_VERIFIED" if ok else "A2S7C_PREFLIGHT_FAILED",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "all_checks_passed": bool(ok), "checks": checks, "details": details,
        "failures": failures,
        "scope": "A2-S7C matched nonlinear fusion and teacher-quality validation; existing qualified development data and cached CoMM features only; no sealed access, new datasets, backbone training, package installs or historical modification.",
        "timing": {"preflight_cpu_s": c.process_cpu_seconds(),
                   "preflight_wall_s": float(time.time() - t0)},
        "stop_boundary": "STOP after A2-S7C; no sealed evaluation or additional experiments.",
    }
    out = c.PUBLIC_RECEIPT_DIR / "A2S7C_PREFLIGHT_RECEIPT.json"
    c.write_json(out, receipt)
    print(json.dumps({"status": receipt["status"], "checks": checks, "failures": failures,
                      "receipt_sha256": c.sha_file(out)}, indent=2))
    if not ok:
        raise SystemExit(1)


def np_load_keys(path: Path) -> dict[str, Any]:
    import numpy as np
    with np.load(path, allow_pickle=False) as z:
        return {"train": z["train_features"], "test": z["test_features"]}


if __name__ == "__main__":
    main()
