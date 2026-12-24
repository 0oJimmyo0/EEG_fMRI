"""A2-S7D-R shared constants, paths, guards, and helpers."""

from __future__ import annotations

import hashlib
import json
import os
import resource
from pathlib import Path
from typing import Any

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
START_HEAD = "68dbe2aefc8313f417c0de6230d9377deb9ec58e"
BRANCH = "codex/acmmm-audit"

STAGE_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s7dr"
)
HIST_A2S7D_STAGE = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s7d"
)
SOURCE_A2S4_STAGE = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s4"
)

COMM_SEEDS = (42, 1042, 2042, 3042, 4042, 5042, 6042, 7042, 8042, 9042)
BUDGETS = (256, 1024, 4096)
SPACES = ("d32", "raw")
REGIMES = ("natural", "balanced_prior_corrected")
ARCHS = ("U1", "U2", "ADD", "CONCAT", "RES", "LRTF", "MIF")
INTERACTION_ARCHS = ("CONCAT", "RES", "LRTF", "MIF")
INIT_SEEDS = (42, 1042, 2042)
MARGIN = 0.005
ALPHA = 0.05


def config_path() -> Path:
    return WORKTREE / "acmmm/paper_a/A2S7DR_FROZEN_AUDIT_CONFIG.json"


def stage(path: Path | None = None) -> Path:
    return Path(path) if path is not None else Path(os.environ.get("A2S7DR_STAGE", str(STAGE_DEFAULT)))


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def log_attempt(stage_dir: Path, label: str, cmd: list[str], rc: int,
                wall_s: float, cpu_s: float, gpu_h: float, log_path: Path,
                gpus: int = 0, cores: int = 0) -> None:
    import datetime as dt

    ledger = stage_dir / "attempts_log_v1.jsonl"
    stage_dir.mkdir(parents=True, exist_ok=True)
    rec = {
        "schema_version": "paper_a_a2s7dr_attempt_v1",
        "label": label,
        "command": cmd,
        "end_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "exit_code": int(rc),
        "status": "completed" if rc == 0 else "failed",
        "wall_s": float(wall_s),
        "cpu_core_seconds_accounted": float(cpu_s),
        "gpu_count": int(gpus),
        "gpu_hours": float(gpu_h),
        "cores_allocated": int(cores),
        "stdout_log": str(log_path),
    }
    with open(ledger, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
