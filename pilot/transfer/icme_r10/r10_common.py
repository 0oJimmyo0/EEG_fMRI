#!/usr/bin/env python3
"""Shared constants and helpers for ICME-R10 (ds007216 prospective replication).

No participant identifiers, private hashes, raw signals or private paths are
written to public artifacts by these helpers. All R9B caches are read-only.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import time
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(
    os.environ.get("ICME_R10_PRIVATE_ROOT", str(WT.parent / "runs/icme-r10-internal"))
)
R9B_PRIV = pathlib.Path(
    os.environ.get("ICME_R9B_PRIVATE_ROOT", str(WT.parent / "runs/icme-r9b-internal"))
)

CONFIG_PATH = HERE / "R10_FROZEN_CONFIG.json"
PROTOCOL_PATH = HERE / "R10_EXTERNAL_PROTOCOL_V1.md"
FREEZE_MANIFEST_PATH = HERE / "R10_PROTOCOL_FREEZE_MANIFEST.json"

R10_STAGE = "ICME-R10"
R10_STARTING_HEAD = "12559abefedff85a364c05bf10e3a18ac554478b"
DATASET_PIN = {
    "dataset": "ds007216",
    "version": "1.2.0",
    "commit": "b39a218f49dc980913abcb28a841987014b07832",
    "doi": "10.18112/openneuro.ds007216.v1.2.0",
    "license": "CC0",
}

CHANNELS_19 = (
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz",
    "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2",
)
CHANNEL_ORDER_SHA256 = hashlib.sha256("|".join(CHANNELS_19).encode()).hexdigest()

FS_HZ = 200.0
TR_SAMPLES = 400
SUPPORT_FRAMES = 120
HISTORY_SAMPLES = 3200
TARGET_ROIS = 64
B360 = {"N3": 120, "N6": 60, "N9": 40}
RANDOM_SEEDS = (11, 23, 47, 89, 137)
PRIMARY_REPS = ("C1", "C2", "F1", "F2")
RANDOM_REPS = tuple(f"R{a}_seed{s}" for a in (1, 2) for s in RANDOM_SEEDS)
ALL_REPS = PRIMARY_REPS + RANDOM_REPS
REP_DIMS = {
    "C1": 380,
    "C2": 1140,
    "F1": 800,
    "F2": 800,
    **{f"R1_seed{s}": 800 for s in RANDOM_SEEDS},
    **{f"R2_seed{s}": 800 for s in RANDOM_SEEDS},
}
SHIFT_FRAMES = (30, 60)

ALPHA_GRID_EXTENDED = (
    1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0
)
ALPHA_GRID_HISTORICAL = ALPHA_GRID_EXTENDED[:11]
FIXED_DF_RHO = 0.01
BOOTSTRAP_SEED = 20261222
BOOTSTRAP_REPLICATES = 10000

R10_CAPS = {
    "max_concurrent_a6000_gpus": 2,
    "aggregate_gpu_hours_max": 12.0,
    "cpu_core_hours_max": 150.0,
    "ram_gb_max": 64.0,
    "max_concurrent_cpu_workers": 8,
    "additional_private_storage_bytes_max": 30_000_000_000,
    "new_participant_payload_bytes": 0,
    "new_checkpoint_downloads": 0,
}

# Public-safe pinned asset identities (no private participant data).
MODEL_ASSETS = {
    "C1": {
        "source": "historical verified P6-A1 conventional extractor (p6a1_data/p6a1_conventional)",
        "dimension": 380,
        "checkpoint": None,
    },
    "C2": {
        "source": "historical verified P6-A1 conventional extractor (p6a1_data/p6a1_conventional)",
        "dimension": 1140,
        "checkpoint": None,
    },
    "F1": {
        "source_repo": "https://github.com/wjq-learning/CBraMod",
        "source_revision": "b9e961003214326972c567eff390e75b0287e32a",
        "source_file": "models/cbramod.py",
        "source_file_sha256": "caa7c5a0e4acd488a6f625b56f7b54dc4e7190d6b68ef5b76dff2cef86874a14",
        "checkpoint": "pretrained_weights.pth",
        "checkpoint_bytes": 19775842,
        "checkpoint_sha256": "0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178",
        "loaded_state_sha256": "077f9978a7d372ca912221925a84956eacbdea6c9336af5fa6f250901aefe438",
        "dimension": 800,
    },
    "F2": {
        "source_repo": "https://github.com/935963004/LaBraM",
        "source_revision": "c431221e6cfd23dbfa9950e0180682fb322b0548",
        "source_file": "modeling_finetune.py",
        "source_file_sha256": "7b3514c9a661ebd417a2dd9834a9f2fab0a2e518c8212c73ebebaaa165c29d88",
        "readme_sha256": "e5f410f36a9f97601dfef910958ed7a605f35b4ad1cae3d1d93793e61a17ba40",
        "checkpoint": "labram-base.pth",
        "checkpoint_bytes": 96612769,
        "checkpoint_sha256": "7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c",
        "loaded_state_sha256": "f5e9baef0fb4ad2b3867b89d0f2e1a945b5cb7e5159d4860b995fa80472ddc36",
        "f02_state_fingerprint_sha256": "f4c39e984c0df024fce3d77ca148f5611a8ea4a8e19c731d3a3e43cd59af0173",
        "dimension": 800,
    },
    "R1": {
        "architecture": "F1",
        "seeds": list(RANDOM_SEEDS),
        "dimension": 800,
        "state_fingerprints_sha256": {
            "11": "c565ab583dacf5d99206d46994935f6a502af1196e143cdef33ebe9da38e0ae3",
            "23": "bc349fd0aac91574c2aec7dc7e19f3a9b9e5f6330c2f5f3c25c4687e82f31782",
            "47": "6be5425b829c172000fa242be61a7f01bed0ed0d5c1585b7c543ad3503f9520c",
            "89": "459bbaf617976749612cd8fc6760f13aa78798ba3ee54b4b523b3ccf23a90833",
            "137": "475e5c43de260bfb2fdb665c07694a7eac1d8a55a218843588ecdc4b4a18c62d",
        },
        "key_layout_sha256": "5586815f35ea86926369fad144d7812662e15907f309b141a606fd3bc4609334",
    },
    "R2": {
        "architecture": "F2",
        "seeds": list(RANDOM_SEEDS),
        "dimension": 800,
        "state_fingerprints_sha256": {
            "11": "c5355b04cbc998e2f7664e497eb37c92a4f127868d1b4d625cc0dac6c0f73cd9",
            "23": "5eff0ccc2c4f0da65812a25f4cbf2d09a8f07f6bcff0803cc371f1c447fd6b65",
            "47": "4732f948e80fea8a1af2d332efc1c0fa4826c15fadc9db9ad1b2260fe4c3fdf1",
            "89": "03e2854b82b993d05a79e5f4b5eb5f75135199634bf33c153b7802a0f6c6d97a",
            "137": "98a1e9e7509785fbae39ad98ed562fd021e11e0a885e3b9d4c098e5da5802dc3",
        },
        "key_layout_sha256": "d7b4b6a0285792b99f3c44f654a986a4d4129f3985a13f8a4674eaf2a8cf17fd",
    },
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: pathlib.Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def write_json(path: pathlib.Path | str, obj: Any, *, private: bool = False) -> None:
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    text = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    tmp.write_text(text, encoding="utf-8")
    os.chmod(tmp, 0o600 if private else 0o644)
    os.replace(tmp, p)


def load_json(path: pathlib.Path | str) -> Any:
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def asset_paths() -> dict[str, pathlib.Path]:
    return {
        "CBRA_MOD_SOURCE": pathlib.Path(
            os.environ.get("R10_CBRAMOD_SOURCE", str(WT.parent / "upstream/CBraMod"))
        ),
        "CBRA_MOD_CHECKPOINT": pathlib.Path(
            os.environ.get(
                "R10_CBRAMOD_CHECKPOINT",
                str(WT.parent / "weights/cbramod/pretrained_weights.pth"),
            )
        ),
        "LABRAM_SOURCE": pathlib.Path(
            os.environ.get(
                "R10_LABRAM_SOURCE",
                str(WT.parent / "runs/p6a1-qualification/upstream/LaBraM-official"),
            )
        ),
        "LABRAM_CHECKPOINT": pathlib.Path(
            os.environ.get(
                "R10_LABRAM_CHECKPOINT",
                str(WT.parent.parent / "LaBraM/checkpoints/labram-base.pth"),
            )
        ),
    }


def load_frozen_config() -> dict[str, Any]:
    if not CONFIG_PATH.is_file():
        raise RuntimeError("R10 frozen config missing")
    cfg = load_json(CONFIG_PATH)
    if cfg.get("schema") != "r10-frozen-config-v1":
        raise RuntimeError("R10 config schema mismatch")
    return cfg


def verify_freeze(*, require_manifest: bool = True) -> dict[str, Any]:
    if not CONFIG_PATH.is_file():
        raise RuntimeError("R10 frozen config missing")
    if not require_manifest:
        return {"config_sha256": sha256_file(CONFIG_PATH)}
    if not FREEZE_MANIFEST_PATH.is_file():
        raise RuntimeError("R10 protocol freeze manifest missing")
    manifest = load_json(FREEZE_MANIFEST_PATH)
    for name, expected in manifest.get("frozen_files_sha256", {}).items():
        p = HERE / name
        if not p.is_file() or sha256_file(p) != expected:
            raise RuntimeError(f"R10 frozen file hash mismatch: {name}")
    for rel, expected in manifest.get("dependency_files_sha256", {}).items():
        p = WT / rel
        if not p.is_file() or sha256_file(p) != expected:
            raise RuntimeError(f"R10 dependency hash mismatch: {rel}")
    return manifest


def load_r9b_metadata() -> dict[str, Any]:
    """Load frozen R9B private metadata only (never signal arrays)."""
    if not R9B_PRIV.is_dir():
        raise RuntimeError("R9B private root unavailable")
    elig = load_json(R9B_PRIV / "R9B_COHORT_ELIGIBILITY_MANIFEST_PRIVATE.json")
    sealed = load_json(R9B_PRIV / "R9B_SEALED_EVALUATION_PARTITION_PRIVATE.json")
    alloc = load_json(R9B_PRIV / "R9B_ALLOCATION_MANIFEST_PRIVATE.json")
    rows = [r for r in elig["participants"] if r.get("B360_eligible")]
    if len(rows) != 23:
        raise RuntimeError(f"R9B B360 eligible count mismatch: {len(rows)}")
    alias_by_pid = {r["actual_private"]: r["alias"] for r in rows}
    role_by_pid = dict(elig["roles_private"])
    train = sorted(sealed["B360_training_core_participants_private"])
    ev = sorted(sealed["B360_untouched_evaluation_participants_private"])
    if len(train) != 10 or len(ev) != 13 or set(train) & set(ev):
        raise RuntimeError("R9B role partition invalid")
    if set(alias_by_pid) != set(train) | set(ev):
        raise RuntimeError("R9B eligible alias map differs from role partition")
    b360 = alloc["budgets"]["B360"]
    supports = b360["support_intervals_private"]
    if set(supports) != set(alias_by_pid):
        raise RuntimeError("R9B B360 support interval keys differ from eligible set")
    if any(len(v) != SUPPORT_FRAMES for v in supports.values()):
        raise RuntimeError("R9B B360 support intervals must have length 120")
    universes = b360["universes"]
    if len(universes) != 10:
        raise RuntimeError("R9B B360 universes must be 10")
    return {
        "eligibility": elig,
        "sealed": sealed,
        "allocation": alloc,
        "b360": b360,
        "rows": rows,
        "alias_by_pid": alias_by_pid,
        "role_by_pid": role_by_pid,
        "train_pids": train,
        "eval_pids": ev,
        "supports": supports,
        "universes": universes,
    }


def participant_alias_dir(meta: dict[str, Any], pid: str) -> pathlib.Path:
    alias = meta["alias_by_pid"][pid]
    p = R9B_PRIV / "analysis_ready" / alias
    if not p.is_dir():
        raise RuntimeError(f"R9B analysis-ready cache missing for alias {alias}")
    return p


def scoped_pids(meta: dict[str, Any], scope: str) -> list[str]:
    if scope == "training_core":
        return list(meta["train_pids"])
    if scope == "all":
        return sorted(meta["train_pids"] + meta["eval_pids"])
    raise ValueError("scope must be training_core or all")


def append_resource_event(event: dict[str, Any]) -> None:
    """Append private R10 resource ledger event (append-only JSONL)."""
    PRIV.mkdir(parents=True, exist_ok=True)
    path = PRIV / "results" / "resource_events_private.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {"utc": now_utc(), **event}
    with path.open("a", encoding="utf-8") as fh:
        fh.write(canonical_json(rec) + "\n")
