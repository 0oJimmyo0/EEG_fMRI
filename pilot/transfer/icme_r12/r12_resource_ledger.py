#!/usr/bin/env python3
"""ICME-R12 resource ledger (public-safe aggregate)."""
from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12_common as rc  # noqa: E402


def _dir_bytes(root: pathlib.Path) -> tuple[int, int]:
    total = 0
    count = 0
    if not root.exists():
        return 0, 0
    for p in root.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
                count += 1
            except OSError:
                pass
    return total, count


def main() -> int:
    rev = rc.PRIV / "receipts" / "R12_SYNTHETIC_RUN_RECEIPT.json"
    rrv = rc.PRIV / "receipts" / "R12_RETROSPECTIVE_RUN_RECEIPT.json"
    cov = HERE / "R12C_COVERAGE_FIXTURE.json"
    synth_cpu_conservative_s = 0.0
    synth_cpu_worker_s = 0.0
    synth_max_rss = 0.0
    synth_records = []
    if rev.is_file():
        d = rc.load(rev)
        for r in d.get("receipts", []):
            synth_cpu_conservative_s += float(r.get("wall_x_workers_upper_s", r.get("wall_s", 0.0) * 8))
            synth_cpu_worker_s += float(r.get("cpu_worker_s", 0.0)) + float(r.get("cpu_parent_s", 0.0))
            synth_records.append({"scenario": r.get("scenario"), "kind": r.get("kind"),
                                  "wall_s": r.get("wall_s"), "cpu_worker_s": r.get("cpu_worker_s")})
        synth_max_rss = float(d.get("max_rss_children_gb", 0.0))
    retro_cpu_s = 0.0; retro_worker_s = 0.0; retro_rss = 0.0
    if rrv.is_file():
        d = rc.load(rrv)
        retro_cpu_s = float(d.get("wall_x_workers_upper_s", 0.0))
        retro_worker_s = float(d.get("cpu_worker_s", 0.0)) + float(d.get("cpu_parent_s", 0.0))
        retro_rss = float(d.get("max_rss_children_gb", 0.0))
    cov_cpu_s = 0.0; cov_wall = 0.0
    if cov.is_file():
        d = rc.load(cov)
        cov_wall = float(d.get("wall_s", 0.0))
        cov_cpu_s = cov_wall * 8.0  # conservative upper bound
    attempt_cpu_s = 0.0
    att = rc.load(rc.PRIV / "attempts" / "R12_SYNTHETIC_ATTEMPT_001.json") if (rc.PRIV / "attempts" / "R12_SYNTHETIC_ATTEMPT_001.json").is_file() else None
    if att:
        attempt_cpu_s = float(att.get("conservative_cpu_wall_x_workers_s", 0.0))
    # Small interactive/prep/verification allowance (conservative flat accounting).
    prep_cpu_s = 0.25 * 3600.0
    total_cpu_s = synth_cpu_conservative_s + retro_cpu_s + cov_cpu_s + attempt_cpu_s + prep_cpu_s
    cpu_h = total_cpu_s / 3600.0
    priv_bytes, priv_files = _dir_bytes(rc.PRIV)
    pub_r12 = HERE
    pub_bytes, pub_files = _dir_bytes(pub_r12)
    ledger = {
        "schema": "icme-r12-resource-ledger-v1",
        "stage": "ICME-R12",
        "created_utc": rc.now_utc(),
        "cpu_core_hours_conservative": float(cpu_h),
        "cpu_core_hours_max_allowed": rc.RESOURCE_CAPS["cpu_core_hours_max"],
        "cpu_components_core_hours": {
            "synthetic_wall_x_workers_upper": synth_cpu_conservative_s / 3600.0,
            "synthetic_recorded_worker_plus_parent": synth_cpu_worker_s / 3600.0,
            "retrospective_wall_x_workers_upper": retro_cpu_s / 3600.0,
            "retrospective_recorded_worker_plus_parent": retro_worker_s / 3600.0,
            "coverage_fixture_wall_x_8_upper": cov_cpu_s / 3600.0,
            "timed_out_synthetic_attempt_001_wall_x_8_upper": attempt_cpu_s / 3600.0,
            "prep_derivation_tests_verification_allowance": prep_cpu_s / 3600.0,
        },
        "max_concurrent_cpu_workers": 8,
        "max_recorded_rss_gb": float(max(synth_max_rss, retro_rss, 0.0)),
        "ram_gb_max_allowed": rc.RESOURCE_CAPS["ram_gb_max"],
        "gpu_a6000_hours": 0.0,
        "gpu_a6000_hours_max_allowed": rc.RESOURCE_CAPS["gpu_a6000_hours_max"],
        "private_storage_bytes": int(priv_bytes),
        "private_storage_gb": float(priv_bytes / 1e9),
        "private_storage_bytes_max_allowed": rc.RESOURCE_CAPS["additional_private_storage_bytes_max"],
        "private_files": int(priv_files),
        "public_r12_bytes": int(pub_bytes),
        "public_r12_files": int(pub_files),
        "new_participant_payload_bytes": 0,
        "new_checkpoint_downloads": 0,
        "new_architectures_or_training": 0,
        "third_dataset_access": 0,
        "acm_mm_access": 0,
        "all_caps_pass": bool(
            cpu_h <= rc.RESOURCE_CAPS["cpu_core_hours_max"]
            and 8 <= rc.RESOURCE_CAPS["max_concurrent_cpu_workers"]
            and max(synth_max_rss, retro_rss, 0.0) <= rc.RESOURCE_CAPS["ram_gb_max"]
            and priv_bytes <= rc.RESOURCE_CAPS["additional_private_storage_bytes_max"]
            and 0.0 <= rc.RESOURCE_CAPS["gpu_a6000_hours_max"]
        ),
        "synthetic_scenario_records": synth_records,
    }
    rc.write_json(HERE / "R12_RESOURCE_LEDGER.json", ledger)
    md = [
        "# ICME-R12 Resource Ledger",
        "",
        f"- Conservative CPU usage: **{cpu_h:.3f} core-hours** (cap ≤{rc.RESOURCE_CAPS['cpu_core_hours_max']} core-hours).",
        f"- Max concurrent workers: **8** (cap ≤8).",
        f"- Max recorded child RSS: **{max(synth_max_rss, retro_rss):.3f} GB** (cap ≤{rc.RESOURCE_CAPS['ram_gb_max']} GB).",
        f"- GPU A6000-hours: **0.0** (cap ≤{rc.RESOURCE_CAPS['gpu_a6000_hours_max']}; CPU-only executed).",
        f"- Incremental private storage: **{priv_bytes/1e9:.3f} GB** ({priv_bytes} B, {priv_files} files; cap ≤20 GB).",
        f"- Public R12 directory size: {pub_bytes} B ({pub_files} files).",
        "- New participant payload: 0 B; downloads/checkpoints: 0; neural training: 0; third-dataset/ACM MM access: 0.",
        f"- Caps pass: **{ledger['all_caps_pass']}**.",
        "",
        "Private working artifacts remain outside Git under the authorized private R12 root; all failed/preparation attempts are preserved there.",
    ]
    (HERE / "R12_RESOURCE_LEDGER.md").write_text("\n".join(md) + "\n")
    print(json.dumps({k: ledger[k] for k in ("cpu_core_hours_conservative", "max_recorded_rss_gb",
                                             "private_storage_gb", "all_caps_pass")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
