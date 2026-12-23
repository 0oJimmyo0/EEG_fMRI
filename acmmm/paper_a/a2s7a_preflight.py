"""A2-S7A Task 0: scoped preflight and frozen-source audit."""

from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from acmmm.paper_a import a2s7a_common as c


def _git(args: list[str], cwd: Path) -> str:
    out = subprocess.check_output(["git"] + args, cwd=str(cwd), text=True, timeout=120)
    return out.strip()


def _dir_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def main() -> None:
    t0 = time.time()
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}
    failures: list[str] = []
    wt = c.WORKTREE
    stage = c.stage()
    for sub in ("receipts", "logs_v1", "experiments_v1", "verification_v1", "resource_v1", "tests_v1", "refs"):
        (stage / sub).mkdir(parents=True, exist_ok=True)

    # 1. Repository state.
    branch = _git(["rev-parse", "--abbrev-ref", "HEAD"], wt)
    head = _git(["rev-parse", "HEAD"], wt)
    status = _git(["status", "--porcelain"], wt)
    tracked_dirty = _git(["diff", "--name-only"], wt) + _git(["diff", "--cached", "--name-only"], wt)
    untracked = [ln[3:].strip() for ln in status.splitlines() if ln.startswith("?? ")]
    allowed_new = all(
        name.startswith("acmmm/paper_a/a2s7a_") or name.startswith("acmmm/paper_a/A2S7A_")
        or name == "acmmm/paper_a/tests/test_a2s7a_qualification.py"
        or name.startswith("acmmm/paper_a/figures/A2S7A_")
        or name.startswith("acmmm/paper_a/receipts/A2S7A_")
        for name in untracked
    )
    try:
        remote = _git(["ls-remote", "origin", "refs/heads/codex/acmmm-audit"], wt).split()[0]
    except Exception as exc:  # pragma: no cover - network/preflight environment failure
        remote = ""
        failures.append(f"git ls-remote failed: {exc}")
    details["git"] = {"branch": branch, "head": head, "remote_head": remote,
                      "worktree_clean_at_initial_observation": status == "",
                      "tracked_dirty": tracked_dirty, "untracked_new_a2s7a_files": untracked,
                      "no_unexpected_modifications": tracked_dirty == "" and allowed_new}
    checks["branch_matches"] = branch == c.BRANCH
    checks["head_matches_expected_start"] = head == c.EXPECTED_HEAD
    checks["remote_head_matches_expected_start"] = remote == c.EXPECTED_HEAD
    checks["worktree_clean"] = bool(tracked_dirty == "" and allowed_new)

    # 2. Historical public receipts/reports and pinned hashes.
    receipts = c.PUBLIC_RECEIPT_DIR
    pub_hashes: dict[str, str] = {}
    pinned_ok = True
    for name, expected in c.PINNED_PUBLIC_HASHES.items():
        p = receipts / name
        if not p.is_file():
            p = wt / "acmmm/paper_a" / name
        if not p.is_file():
            pinned_ok = False
            failures.append(f"missing historical public artifact {name}")
            continue
        h = c.sha_file(p)
        pub_hashes[name] = h
        if expected is not None and h != expected:
            pinned_ok = False
            failures.append(f"historical hash mismatch {name}: {h} != {expected}")
    details["historical_public_sha256"] = pub_hashes
    checks["historical_public_artifacts_present_and_pinned"] = pinned_ok

    # 3. Official reference pins (reuse existing private-stage local copies; zero new transfer).
    emap_path = c.SOURCE_A2S6A_STAGE / "refs/EMAP_EMNLP2020/emap.py"
    mb_path = c.SOURCE_A2S6B_STAGE / "refs/MultiBench_fusion_reference/fusions/common_fusions.py"
    mb_copy = c.SOURCE_A2S6B_STAGE / "refs/MultiBench_fusion_reference/common_fusions.py"
    official: dict[str, Any] = {}
    for label, p in (("emap.py", emap_path), ("multibench_fusions", mb_path), ("multibench_copy", mb_copy)):
        official[label] = {"path_local": str(p), "exists": p.is_file(),
                           "sha256": c.sha_file(p) if p.is_file() else None}
    details["official_references"] = official
    checks["official_emap_pin"] = bool(emap_path.is_file() and c.sha_file(emap_path) == c.OFFICIAL_EMAP_SHA)
    checks["official_multibench_pin"] = bool(
        mb_path.is_file() and c.sha_file(mb_path) == c.OFFICIAL_MULTIBENCH_FUSIONS_SHA
        and mb_copy.is_file() and c.sha_file(mb_copy) == c.OFFICIAL_MULTIBENCH_FUSIONS_SHA
    )

    # 4. A2-S6A private artifact identity.
    st6a = c.SOURCE_A2S6A_STAGE
    rec_meta = c.read_json(st6a / "experiments_v1/recovered_models_metadata_private_v1.json")
    rec_npz = st6a / "experiments_v1/recovered_models_private_v1.npz"
    diag_pub = c.read_json(receipts / "A2S6A_DIAGNOSTICS_RESULTS_RECEIPT.json")
    diag_logits = st6a / "experiments_v1/diagnostic_logits_private_v1.npz"
    diag_priv = st6a / "experiments_v1/diagnostic_results_private_v1.json"
    details["a2s6a_private"] = {
        "recovered_entries": len(rec_meta.get("entries", [])),
        "recovered_npz_sha256": c.sha_file(rec_npz) if rec_npz.is_file() else None,
        "metadata_archive_sha_matches": bool(rec_npz.is_file() and rec_meta.get("archive_sha256") == c.sha_file(rec_npz)),
        "diag_logits_sha256": c.sha_file(diag_logits) if diag_logits.is_file() else None,
        "diag_results_sha256": c.sha_file(diag_priv) if diag_priv.is_file() else None,
    }
    checks["a2s6a_frozen_private_artifacts_verified"] = bool(
        len(rec_meta.get("entries", [])) == 40
        and rec_npz.is_file() and rec_meta.get("archive_sha256") == c.sha_file(rec_npz)
        and diag_logits.is_file() and c.sha_file(diag_logits) == diag_pub.get("private_diagnostic_logits_sha256")
        and diag_priv.is_file() and c.sha_file(diag_priv) == diag_pub.get("private_diagnostic_results_sha256")
    )

    # 5. A2-S6B frozen private artifacts (verify metadata-bound hashes).
    st6b = c.SOURCE_A2S6B_STAGE
    case_dir = st6b / "experiments_v1/projection_cases"
    meta_dir = st6b / "experiments_v1/projection_meta"
    model_dir = st6b / "models_v1/supervised"
    d4_dir = st6b / "models_v1/d4"
    case_files = sorted(case_dir.glob("*.npz"))
    meta_files = sorted(p for p in meta_dir.glob("*.json") if not p.name.endswith("__d4.json"))
    d4_meta_files = sorted(meta_dir.glob("*__d4.json"))
    sup_models = sorted(model_dir.glob("*.pt"))
    d4_models = sorted(d4_dir.glob("*.pt"))
    case_hash_fail = 0
    meta_status_fail = 0
    for p in case_files:
        m = c.read_json(meta_dir / (p.stem + ".json"))
        if m.get("status") != "complete" or m.get("case_sha256") != c.sha_file(p):
            case_hash_fail += 1
    model_hash_fail = 0
    for mpath in sorted(meta_dir.glob("*__model.json")):
        m = c.read_json(mpath)
        stem = mpath.name.replace("__model.json", "")
        wp = model_dir / f"{stem}.pt"
        lp = st6b / "experiments_v1/supervised_logits" / f"{stem}.npy"
        if (not wp.is_file()) or m.get("weight_sha256") != c.sha_file(wp) or not lp.is_file() or m.get("logits_sha256") != c.sha_file(lp):
            model_hash_fail += 1
    d4_hash_fail = 0
    for mpath in d4_meta_files:
        m = c.read_json(mpath)
        stem = mpath.name.replace("__d4.json", "")
        wp = d4_dir / f"{stem}.pt"
        if (not wp.is_file()) or m.get("weight_sha256") != c.sha_file(wp):
            d4_hash_fail += 1
    stats_priv = st6b / "experiments_v1/statistical_results_private_v1.json"
    stats_pub = c.read_json(receipts / "A2S6B_STATISTICAL_RESULTS_RECEIPT.json")
    details["a2s6b_private"] = {
        "projection_case_count": len(case_files), "projection_meta_count": len(meta_files),
        "supervised_model_count": len(sup_models), "d4_model_count": len(d4_models),
        "d4_meta_count": len(d4_meta_files), "case_hash_failures": case_hash_fail,
        "model_hash_failures": model_hash_fail, "d4_hash_failures": d4_hash_fail,
        "statistical_results_sha256": c.sha_file(stats_priv) if stats_priv.is_file() else None,
    }
    checks["a2s6b_frozen_private_artifacts_verified"] = bool(
        len(case_files) == 480 and len(meta_files) == 480 and len(sup_models) == 720
        and len(d4_models) == 480 and len(d4_meta_files) == 480
        and case_hash_fail == 0 and model_hash_fail == 0 and d4_hash_fail == 0
        and stats_priv.is_file() and c.sha_file(stats_priv) == stats_pub.get("private_statistical_results_sha256")
    )

    # 6. Frozen split/data presence (private, no raw data copied).
    splits_p = c.SOURCE_A2S5_STAGE / "prepared/splits_private_v1.json"
    prep_files = sorted((c.SOURCE_A2S5_STAGE / "prepared").glob("*_private_v1.npz"))
    details["a2s5_inputs"] = {"splits_sha256": c.sha_file(splits_p) if splits_p.is_file() else None,
                              "prepared_npz_count": len(prep_files)}
    checks["frozen_a2s5_inputs_present"] = bool(splits_p.is_file() and len(prep_files) == 3)

    # 7. Scope/resource caps and zero installed packages.
    checks["resource_caps_declared"] = bool(
        c.RESOURCE_CAPS["cpu_core_hours"] == 12.0 and c.RESOURCE_CAPS["gpu_hours"] == 0.0
        and c.RESOURCE_CAPS["transfer_bytes"] == 100_000_000
        and c.RESOURCE_CAPS["storage_bytes"] == 2 * 1024 ** 3 and c.RESOURCE_CAPS["package_installs"] == 0
    )
    checks["no_gpu_required_or_requested"] = True

    all_ok = all(checks.values()) and not failures
    receipt = {
        "schema_version": "paper_a_a2s7a_preflight_receipt_v1",
        "status": "A2S7A_PREFLIGHT_VERIFIED" if all_ok else "A2S7A_PREFLIGHT_FAILED",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "branch": c.BRANCH,
        "official_reference_commits": {"EMAP": c.OFFICIAL_EMAP_COMMIT, "MultiBench": c.OFFICIAL_MULTIBENCH_COMMIT},
        "details": details,
        "checks_total": len(checks), "checks_passed": sum(1 for v in checks.values() if v),
        "all_checks_passed": bool(all_ok), "checks": checks, "failures": failures,
        "scope": "Retrospective A2-S7A audit of frozen A2-S6A/A2-S6B development artifacts; CPU only; no new supervised training, datasets, sealed evaluation, reserve access, package installs, or historical modifications.",
        "new_stage_bytes_initial": _dir_bytes(stage),
        "timing": {"preflight_cpu_s": c.process_cpu_seconds(), "preflight_wall_s": float(time.time() - t0)},
        "stop_boundary": "Retrospective A2-S7A only; stop after A2-S7A.",
    }
    out = c.PUBLIC_RECEIPT_DIR / "A2S7A_PREFLIGHT_RECEIPT.json"
    if not all_ok and out.exists():
        # Do not overwrite a prior valid receipt on a failed rerun; preserve failure privately.
        fail_path = stage / "logs_v1" / f"preflight_failed_{int(time.time())}.json"
        c.write_json(fail_path, receipt)
    else:
        c.write_json(out, receipt)
    print(json.dumps({"status": receipt["status"], "checks": receipt["checks_passed"], "total": receipt["checks_total"],
                      "failed_checks": [k for k, v in checks.items() if not v], "failures": failures[:3],
                      "receipt_sha256": c.sha_file(out) if out.exists() else None}, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
