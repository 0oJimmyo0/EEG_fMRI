"""A2-S7A shared constants and public-safe helpers.

Scope: retrospective mathematical mechanism and projection audit of frozen
A2-S6A / A2-S6B development artifacts only. No new supervised training.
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
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s7a"
)
SOURCE_A2S5_STAGE = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s5"
)
SOURCE_A2S6A_STAGE = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s6a"
)
SOURCE_A2S6B_STAGE = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s6b"
)

EXPECTED_HEAD = "c729d1bccb979b62d05e856f87cb82afaafefc95"
BRANCH = "codex/acmmm-audit"
DATASET_TASKS = ("mosi_lv", "mosi_la", "enrico_sw", "har_ag")
DIMS = (32, 8)
PRIMARY_DIM = 32
BUDGET_PCT = 100
OUTER_FOLDS = 5
INIT_SEEDS = (42, 1042, 2042)
ARCHS = ("U1", "U2", "ADD", "CONCAT", "LRTF", "MIF")
FULL_MODELS = ("ADD", "CONCAT", "LRTF", "MIF")
INTERACTION_MODELS = ("CONCAT", "LRTF", "MIF")
BILINEAR_NEURAL = ("LRTF", "MIF")
HIST_PROJECTIONS = ("D1", "D2", "D3", "D4")
ALL_PROJECTIONS = ("D1", "D2", "D2-I", "D2-S", "D3", "D4")
PROJECTION_LABELS = {
    "D0": "historical coefficient deletion (equal to D2 under zero training means)",
    "D1": "official evaluation-reference product-marginal EMAP",
    "D2": "training-reference product-marginal EMAP",
    "D2-I": "D2 with joint intercept correction only",
    "D2-S": "D2 with joint slope correction only",
    "D3": "full joint-distribution linear additive least-squares projection",
    "D4": "nonlinear additive logit distillation (historical; not KL projection)",
}
PRACTICAL = 0.005

# Pinned historical public artifact hashes (A2-S5/A2-S6A/A2-S6B).
PINNED_PUBLIC_HASHES = {
    "A2S5_FROZEN_EXPERIMENT_CONFIG.json": "ffaccd57571fcbf1419626ffb23b5d685ba96da9c12d9d6f9c6177beba654100",
    "A2S5_SCIENTIFIC_REPORT.md": "f95fbcb9f52b164876b03c100f6c990495aa2ce92c037b9f7522ad3d760f60d5",
    "A2S5_EXPERIMENT_RESULTS_RECEIPT.json": None,
    "A2S5_FINAL_VERIFICATION_RECEIPT.json": "545e03acb13bb4906989bb3a625d73fd2be91183a865618db5a192f79b65ede2",
    "A2S6A_FROZEN_ANALYSIS_CONFIG.json": "131bd2ef306e484f78f1577b8317d76ca931d1d63459d465ae65ba18c1c1a42e",
    "A2S6A_MATH_VERIFICATION_RECEIPT.json": None,
    "A2S6A_RECOVERY_RECEIPT.json": None,
    "A2S6A_DIAGNOSTICS_RESULTS_RECEIPT.json": None,
    "A2S6A_FINAL_VERIFICATION_RECEIPT.json": "f8ee709666750879503258942ce74ccd5c0445d28fd97af7b1ef26b30b6b22b8",
    "A2S6B_FROZEN_EXPERIMENT_CONFIG.json": "697b5e2711a6f78ae6d88c4e4e330bc7e11174ab3d9e78fed2381130b84eb9cb",
    "A2S6B_PROTOCOL_FREEZE_RECEIPT.json": None,
    "A2S6B_ARCHITECTURE_TRAINING_RECEIPT.json": None,
    "A2S6B_PROJECTION_COMPUTATION_RECEIPT.json": "7356afb9cb7eb26248790c0cfc214f9ecd7f143bed8deea60be128ed1887ab24",
    "A2S6B_STATISTICAL_RESULTS_RECEIPT.json": "dd83884f1108b43b76f7f3bf6d5acf751929b9fce5b5b15847f37cedda655c9c",
    "A2S6B_INDEPENDENT_VERIFICATION_RECEIPT.json": "e69cf25944c687c08b3c26c98be4d7a7778b8153007e7a4353803df3295d2190",
    "A2S6B_FINAL_VERIFICATION_RECEIPT.json": "d4d432d7ff16b5ea9e0a5484bc63a961c2fd44e809e41609558ee60d10656d03",
}
OFFICIAL_EMAP_SHA = "7596430f0e66883bde53310c8c85ca15809abfdaa5e2f99db638248ebc82014e"
OFFICIAL_MULTIBENCH_COMMIT = "49f9be224f342de005b7f001281f33df4301eb22"
OFFICIAL_MULTIBENCH_FUSIONS_SHA = "f2ac6316a519cb8d2de98db5d3af0180e3899a6480fb948272f08b126ffcd1fb"
OFFICIAL_EMAP_COMMIT = "b14bed3dbb4b2bba417fa4974f113506e596483c"
EMAP_URL = "https://github.com/jmhessel/EMAP_EMNLP2020"
MULTIBENCH_URL = "https://github.com/pliang279/MultiBench"
LENGERICH_URL = "https://proceedings.mlr.press/v108/lengerich20a.html"
CATALINA_URL = "https://proceedings.mlr.press/v151/catalina22a.html"

RESOURCE_CAPS = {
    "cpu_core_hours": 12.0,
    "gpu_hours": 0.0,
    "gpu_count_max": 0,
    "transfer_bytes": 100_000_000,
    "storage_bytes": 2 * (1024 ** 3),
    "package_installs": 0,
}


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canon(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def arr_sha(a: Any) -> str:
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a)).tobytes()).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def stage() -> Path:
    return Path(os.environ.get("A2S7A_STAGE", str(STAGE_DEFAULT)))


def config_path() -> Path:
    return WORKTREE / "acmmm/paper_a/A2S7A_FROZEN_ANALYSIS_CONFIG.json"


def process_cpu_seconds() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return float(ru.ru_utime + ru.ru_stime)


def children_cpu_seconds() -> float:
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return float(ru.ru_utime + ru.ru_stime)
