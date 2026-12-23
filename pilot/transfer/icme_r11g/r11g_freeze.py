#!/usr/bin/env python3
"""ICME-R11G freeze manifest generator (hashes all Task 1 protocol/config/scripts)."""
from __future__ import annotations

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from r11g_common import sha256_file, utc  # noqa: E402

FROZEN_NAMES = [
    "R11G_TECHNICAL_PROTOCOL_V1.md",
    "R11G_FROZEN_CONFIG.json",
    "r11g_common.py",
    "r11g_math_synthetic.py",
    "r11g_ds002725_acquire.py",
    "r11g_ds002725_screen_eeg.py",
    "r11g_ds002725_spatial.py",
    "r11g_ds003768_audit6.py",
    "r11g_ds003768_run2_wrapper.py",
    "R11G_TASK1_MATH_SYNTHETIC_RESULTS.json",
    "R11G_DS003768_R11F6_AUDIT.json",
]


def main():
    frozen = {}
    for name in FROZEN_NAMES:
        p = HERE / name
        if not p.exists():
            raise RuntimeError(f"missing file to freeze: {name}")
        rel = str(p.relative_to(WT))
        frozen[rel] = sha256_file(p)
    # Also pin references to R11B/R11C/R11F frozen configs/protocols so any drift fails closed
    refs = [
        "pilot/transfer/icme_r11b/R11B_FROZEN_CONFIG.json",
        "pilot/transfer/icme_r11b/R11B_PROTOCOL_AMENDMENT_V2.md",
        "pilot/transfer/icme_r11c/R11C_FROZEN_CONFIG.json",
        "pilot/transfer/icme_r11f/R11F_FROZEN_CONFIG.json",
    ]
    ref_hashes = {r: sha256_file(WT / r) for r in refs}
    man = {
        "schema": "icme-r11g-freeze-manifest-v1",
        "stage": "ICME-R11G",
        "status": "FROZEN_BEFORE_NEW_SIGNAL_ACCESS",
        "created_utc": utc(),
        "frozen_files": frozen,
        "inherited_reference_hashes": ref_hashes,
    }
    (HERE / "R11G_FREEZE_MANIFEST.json").write_text(json.dumps(man, indent=2) + "\n")
    print(f"FROZEN {len(frozen)} R11G files + {len(ref_hashes)} inherited refs")


if __name__ == "__main__":
    main()
