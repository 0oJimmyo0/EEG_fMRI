"""A2-S7B shared constants and public-safe helpers.

Scope: synthetic controlled mechanism validation only. No real-data access,
neural training, sealed access, new datasets, or package installations.
"""

from __future__ import annotations

import hashlib
import json
import os
import resource
from pathlib import Path
from typing import Any

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
FIG_DIR = WORKTREE / "acmmm/paper_a/figures"
STAGE_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s7b"
)
SOURCE_A2S6A_STAGE = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s6a"
)
SOURCE_A2S7A_STAGE = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s7a"
)

EXPECTED_HEAD = "fef4a64c1cf198f3e583415f1ddefa0ada0eb904"
BRANCH = "codex/acmmm-audit"
PROPOSED_BETA = 1.0
PROPOSED_THETA = 1.35
PROPOSED_GAMMA = 1.5
PRACTICAL = 0.005
CPU_CAP_HOURS = 12.0
GPU_CAP_HOURS = 0.0
TRANSFER_CAP_BYTES = 100_000_000
STORAGE_CAP_BYTES = 2 * (1024 ** 3)

PINNED_HISTORICAL_PUBLIC = {
    "A2S7A_FROZEN_ANALYSIS_CONFIG.json": "01be9d6ecaecdd0e112808da070ac81b58bb369f3c8827b030a09b55c58715ba",
    "A2S7A_MATHEMATICAL_APPENDIX.md": "f08ed4965c84cfcc6befa85cfb69089e2fd2d649335ef06ea67202b011e2000e",
    "A2S7A_SCIENTIFIC_REPORT.md": "f1a4d36522bbc3046414dcfcfc258c53f3a745ec54086294616a6ffbee2bec1b",
    "A2S7A_FINAL_VERIFICATION_RECEIPT.json": "bee4e69eeb72540646a757c133b80cb1218b5852d6569942a8bf9cfe7450fabb",
    "A2S6B_FROZEN_EXPERIMENT_CONFIG.json": "697b5e2711a6f78ae6d88c4e4e330bc7e11174ab3d9e78fed2381130b84eb9cb",
    "A2S6B_STATISTICAL_RESULTS_RECEIPT.json": "dd83884f1108b43b76f7f3bf6d5acf751929b9fce5b5b15847f37cedda655c9c",
    "A2S5_FROZEN_EXPERIMENT_CONFIG.json": "ffaccd57571fcbf1419626ffb23b5d685ba96da9c12d9d6f9c6177beba654100",
}
OFFICIAL_EMAP_COMMIT = "b14bed3dbb4b2bba417fa4974f113506e596483c"
OFFICIAL_EMAP_SHA = "7596430f0e66883bde53310c8c85ca15809abfdaa5e2f99db638248ebc82014e"
OFFICIAL_EMAP_URL = "https://github.com/jmhessel/EMAP_EMNLP2020"
LENGERICH_URL = "https://proceedings.mlr.press/v108/lengerich20a.html"


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canon(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def stage() -> Path:
    return Path(os.environ.get("A2S7B_STAGE", str(STAGE_DEFAULT)))


def config_path() -> Path:
    return WORKTREE / "acmmm/paper_a/A2S7B_FROZEN_EXPERIMENT_CONFIG.json"


def process_cpu_seconds() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return float(ru.ru_utime + ru.ru_stime)


def children_cpu_seconds() -> float:
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return float(ru.ru_utime + ru.ru_stime)
