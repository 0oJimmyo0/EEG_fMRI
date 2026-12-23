"""A2-S6A preflight: verify frozen starting state, inputs, official reference, and caps."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from acmmm.paper_a import a2s6a_common as c


def _git(args: list[str]) -> str:
    return subprocess.run(["git", *args], cwd=c.WORKTREE, capture_output=True, text=True, check=True).stdout.strip()


def _dir_bytes(root: Path) -> int:
    if not root.exists():
        return 0
    return int(sum(p.stat().st_size for p in root.rglob("*") if p.is_file()))


def main() -> None:
    cfg = c.read_json(c.config_path())
    checks: dict[str, bool] = {}
    head = _git(["rev-parse", "HEAD"])
    checks["starting_head_matches"] = head == c.EXPECTED_HEAD
    tracked_diff = _git(["diff", "--name-only"]).splitlines()
    checks["tracked_inputs_clean"] = len(tracked_diff) == 0
    checks["branch_matches"] = _git(["branch", "--show-current"]) == c.BRANCH
    checks["config_v1_present"] = cfg.get("schema_version") == "paper_a_a2s6a_frozen_analysis_config_v1"
    checks["expected_head_in_config"] = cfg.get("starting_head") == c.EXPECTED_HEAD
    pins = cfg["input_pins"]
    pub = c.PUBLIC_RECEIPT_DIR
    pin_files = {
        "a2s5_frozen_config_sha256": c.WORKTREE / "acmmm/paper_a/A2S5_FROZEN_EXPERIMENT_CONFIG.json",
        "a2s5_protocol_freeze_receipt_sha256": pub / "A2S5_PROTOCOL_FREEZE_RECEIPT.json",
        "a2s5_experiment_results_receipt_sha256": pub / "A2S5_EXPERIMENT_RESULTS_RECEIPT.json",
        "a2s5_scientific_report_sha256": c.WORKTREE / "acmmm/paper_a/A2S5_SCIENTIFIC_REPORT.md",
        "a2s5_independent_verification_receipt_sha256": pub / "A2S5_INDEPENDENT_VERIFICATION_RECEIPT.json",
        "a2s5_final_verification_receipt_sha256": pub / "A2S5_FINAL_VERIFICATION_RECEIPT.json",
    }
    pin_checks = {k: p.is_file() and c.sha_file(p) == pins[k] for k, p in pin_files.items()}
    checks["a2s5_public_pins_match"] = all(pin_checks.values())
    st5 = c.SOURCE_A2S5_STAGE
    private_files = {
        "a2s5_split_manifest_private_sha256": st5 / "prepared/splits_private_v1.json",
        "a2s5_prepared_mosi_private_sha256": st5 / "prepared/mosi_dev_features_private_v1.npz",
        "a2s5_prepared_enrico_private_sha256": st5 / "prepared/enrico_dev_features_private_v1.npz",
        "a2s5_prepared_har_private_sha256": st5 / "prepared/har_dev_features_private_v1.npz",
    }
    private_checks = {k: p.is_file() and c.sha_file(p) == pins[k] for k, p in private_files.items()}
    checks["a2s5_private_pins_match"] = all(private_checks.values())
    ref = c.stage() / "refs/EMAP_EMNLP2020"
    emap_py = ref / "emap.py"
    readme = ref / "README.md"
    checks["official_emap_pinned"] = (
        ref.is_dir() and emap_py.is_file() and readme.is_file()
        and c.sha_file(emap_py) == pins["emap_py_sha256"]
        and c.sha_file(readme) == pins["emap_readme_sha256"]
        and _git(["-C", str(ref), "rev-parse", "HEAD"]) == c.EMAP_COMMIT
    )
    ref_bytes = _dir_bytes(ref)
    checks["reference_transfer_within_100mb"] = ref_bytes <= c.RESOURCE_CAPS["transfer_bytes"]
    checks["no_a2s6a_results_before_preflight"] = not (
        (pub / "A2S6A_EXPERIMENT_RESULTS_RECEIPT.json").exists()
        or (pub / "A2S6A_FINAL_VERIFICATION_RECEIPT.json").exists()
    )
    checks["no_gpu_required"] = c.RESOURCE_CAPS["gpu_hours"] == 0.0 and c.RESOURCE_CAPS["gpu_count_max"] == 0
    checks["stage_writable"] = c.stage().is_dir()
    receipt: dict[str, Any] = {
        "schema_version": "paper_a_a2s6a_preflight_receipt_v1",
        "status": "A2S6A_PREFLIGHT_PASS" if all(checks.values()) else "A2S6A_PREFLIGHT_FAILED",
        "date": "2026-12-23",
        "starting_head": c.EXPECTED_HEAD,
        "branch": c.BRANCH,
        "frozen_config_sha256": c.sha_file(c.config_path()),
        "checks_total": len(checks), "checks_passed": sum(1 for v in checks.values() if v),
        "all_checks_passed": all(checks.values()), "checks": checks,
        "pin_checks": pin_checks, "private_pin_checks": private_checks,
        "official_reference": {
            "repo_url": c.EMAP_REPO_URL, "commit": c.EMAP_COMMIT,
            "emap_py_sha256": c.sha_file(emap_py) if emap_py.is_file() else None,
            "readme_sha256": c.sha_file(readme) if readme.is_file() else None,
            "conservative_reference_bytes": ref_bytes,
            "lengerich_url": c.LENGERICH_URL,
        },
        "resource_caps": c.RESOURCE_CAPS,
        "stop_boundary": cfg["stop_boundary"],
    }
    out = pub / "A2S6A_PREFLIGHT_RECEIPT.json"
    c.write_json(out, receipt)
    print(json.dumps({"status": receipt["status"], "checks": checks, "receipt_sha256": c.sha_file(out)}, indent=2))
    if not receipt["all_checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
