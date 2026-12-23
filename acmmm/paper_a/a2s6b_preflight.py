"""A2-S6B preflight: verify frozen starting state, official references, caps."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from acmmm.paper_a import a2s6b_common as c


def _git(args: list[str]) -> str:
    return subprocess.run(["git", *args], cwd=c.WORKTREE, capture_output=True, text=True, check=True).stdout.strip()


def _dir_bytes(root: Path) -> int:
    return int(sum(p.stat().st_size for p in root.rglob("*") if p.is_file())) if root.exists() else 0


def main() -> None:
    cfg = c.read_json(c.config_path()); pub = c.PUBLIC_RECEIPT_DIR; st = c.stage()
    checks: dict[str, bool] = {}
    head = _git(["rev-parse", "HEAD"])
    checks["starting_head_matches"] = head == c.EXPECTED_HEAD
    checks["tracked_inputs_clean"] = len(_git(["diff", "--name-only"]).splitlines()) == 0
    checks["branch_matches"] = _git(["branch", "--show-current"]) == c.BRANCH
    checks["config_schema_v1"] = cfg.get("schema_version") == "paper_a_a2s6b_frozen_experiment_config_v1"
    checks["expected_head_in_config"] = cfg.get("starting_head") == c.EXPECTED_HEAD
    pins = cfg["input_pins"]
    pin_files = {
        "a2s5_frozen_config_sha256": c.WORKTREE / "acmmm/paper_a/A2S5_FROZEN_EXPERIMENT_CONFIG.json",
        "a2s5_protocol_freeze_receipt_sha256": pub / "A2S5_PROTOCOL_FREEZE_RECEIPT.json",
        "a2s5_experiment_results_receipt_sha256": pub / "A2S5_EXPERIMENT_RESULTS_RECEIPT.json",
        "a2s6a_frozen_config_sha256": c.WORKTREE / "acmmm/paper_a/A2S6A_FROZEN_ANALYSIS_CONFIG.json",
        "a2s6a_final_verification_receipt_sha256": pub / "A2S6A_FINAL_VERIFICATION_RECEIPT.json",
        "a2s6a_errata_sha256": c.WORKTREE / "acmmm/paper_a/A2S6A_A2S5_REPORTING_ERRATUM.md",
    }
    pchecks = {k: p.is_file() and c.sha_file(p) == pins[k] for k, p in pin_files.items()}
    checks["a2s5_a2s6a_public_pins_match"] = all(pchecks.values())
    st5 = c.SOURCE_A2S5_STAGE
    pr_files = {
        "a2s5_split_manifest_private_sha256": st5 / "prepared/splits_private_v1.json",
        "a2s5_prepared_mosi_private_sha256": st5 / "prepared/mosi_dev_features_private_v1.npz",
        "a2s5_prepared_enrico_private_sha256": st5 / "prepared/enrico_dev_features_private_v1.npz",
        "a2s5_prepared_har_private_sha256": st5 / "prepared/har_dev_features_private_v1.npz",
    }
    prchecks = {k: p.is_file() and c.sha_file(p) == pins[k] for k, p in pr_files.items()}
    checks["a2s5_private_pins_match"] = all(prchecks.values())
    ref_root = st / "refs"
    mb = ref_root / "MultiBench_fusion_reference"
    em = ref_root / "EMAP_EMNLP2020"
    vendored = c.WORKTREE / "acmmm/paper_a/a2s6b_official_common_fusions.py"
    checks["official_multibench_pinned"] = (
        (mb / "fusions/common_fusions.py").is_file() and (mb / "README.md").is_file() and (mb / "LICENSE").is_file()
        and c.sha_file(mb / "fusions/common_fusions.py") == pins["multibench_common_fusions_sha256"]
        and c.sha_file(mb / "README.md") == pins["multibench_readme_sha256"]
        and c.sha_file(mb / "LICENSE") == pins["multibench_license_sha256"]
        and vendored.is_file() and c.sha_file(vendored) == pins["multibench_common_fusions_sha256"]
    )
    checks["official_emap_pinned"] = (
        (em / "emap.py").is_file() and (em / "README.md").is_file()
        and c.sha_file(em / "emap.py") == pins["emap_py_sha256"]
        and c.sha_file(em / "README.md") == pins["emap_readme_sha256"]
    )
    ref_bytes = _dir_bytes(ref_root)
    checks["reference_transfer_within_200mb"] = ref_bytes <= c.RESOURCE_CAPS["transfer_bytes"]
    checks["no_a2s6b_training_or_outcomes_before_preflight"] = not (
        (pub / "A2S6B_ARCHITECTURE_TRAINING_RECEIPT.json").exists()
        or (pub / "A2S6B_PROJECTION_COMPUTATION_RECEIPT.json").exists()
        or (pub / "A2S6B_STATISTICAL_RESULTS_RECEIPT.json").exists()
        or (pub / "A2S6B_FINAL_VERIFICATION_RECEIPT.json").exists()
    )
    checks["resource_caps_configured"] = cfg["resource_caps"] == c.RESOURCE_CAPS
    checks["runtime_estimates_present"] = "runtime_estimates" in cfg and cfg["runtime_estimates"]["estimated_total_training_projection_gpu_hours"] < cfg["resource_caps"]["gpu_hours"]
    checks["profile_log_present"] = (st / "logs_v1/a2s6b_profile__attempt0003.log").is_file()
    checks["stage_dirs_present"] = all((st / d).is_dir() for d in ("refs", "logs_v1", "experiments_v1", "models_v1", "resource_v1", "tests_v1"))
    all_ok = all(checks.values())
    receipt = {
        "schema_version": "paper_a_a2s6b_preflight_receipt_v1",
        "status": "A2S6B_PREFLIGHT_PASS" if all_ok else "A2S6B_PREFLIGHT_FAILED",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD, "branch": c.BRANCH,
        "frozen_config_sha256": c.sha_file(c.config_path()),
        "checks_total": len(checks), "checks_passed": sum(1 for v in checks.values() if v),
        "all_checks_passed": all_ok, "checks": checks, "pin_checks": pchecks, "private_pin_checks": prchecks,
        "official_references": {"multibench_commit": c.MULTIBENCH_COMMIT, "multibench_url": c.MULTIBENCH_URL,
                                "multibench_common_fusions_sha256": pins["multibench_common_fusions_sha256"],
                                "emap_commit": c.EMAP_COMMIT, "emap_py_sha256": pins["emap_py_sha256"],
                                "lengerich_url": c.LENGERICH_URL,
                                "conservative_reference_bytes": ref_bytes,
                                "new_network_transfer_bytes": 0},
        "runtime_estimates": cfg.get("runtime_estimates", {}),
        "resource_caps": c.RESOURCE_CAPS, "stop_boundary": cfg["stop_boundary"],
    }
    out = pub / "A2S6B_PREFLIGHT_RECEIPT.json"; c.write_json(out, receipt)
    print(json.dumps({"status": receipt["status"], "checks": checks, "receipt_sha256": c.sha_file(out)}, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
