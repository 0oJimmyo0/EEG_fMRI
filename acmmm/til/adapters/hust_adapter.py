"""TIL-1B/C HUST Motor adapter reusing MMDG_Benchmark HUST_preprocess and data_loader_1d."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np

from acmmm.til.protocols.schema_v2 import TILDatasetBundleV2

HUST_RAW_ROOT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1-hust/raw")
MMDG_HUST_ROOT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til-refs/MMDG_Benchmark/HUSTmotor")

HEALTH_STATES = ("H", "BF", "BOW", "BROKEN", "MISAL", "UNBAL")
WORKING_CONDITIONS = ("5HZ", "10HZ", "20HZ", "30HZ")
WINDOW_SAMPLES = 1024
FS_HZ = 25600.0

# Chronological disjoint window blocks (160 non-overlapping 1024-pt windows per 163,840-pt file)
# 1-window (1024-sample) exclusion margins at indices 88, 110, 135.
DEFAULT_BLOCKS: dict[str, tuple[int, int]] = {
    "source_train": (0, 88),     # 88 windows [0..87]
    "source_select": (89, 110),  # 21 windows [89..109]
    "source_assess": (111, 135), # 24 windows [111..134]
    "target_assess": (136, 160), # 24 windows [136..159]
}


def _load_mmdg_module(rel_path: str, module_name: str) -> Any:
    path = MMDG_HUST_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_hust_til_lodo(
    target_domain: str,
    *,
    raw_root: Path = HUST_RAW_ROOT,
    blocks: dict[str, tuple[int, int]] = DEFAULT_BLOCKS,
    spectral: bool = True,
) -> TILDatasetBundleV2:
    """Load HUST Motor LODO task using official parse_txt_file, fuse_triaxial_vibration, and process_signal."""
    if target_domain not in WORKING_CONDITIONS:
        raise ValueError(f"Unknown target_domain: {target_domain}; expected one of {WORKING_CONDITIONS}")

    hust_pre = _load_mmdg_module("utils/HUST_preprocess.py", "mmdg_hust_preprocess")
    dl_1d = _load_mmdg_module("utils/data_loader_1d.py", "mmdg_hust_data_loader_1d")

    source_domains = [c for c in WORKING_CONDITIONS if c != target_domain]

    vib_list: list[np.ndarray] = []
    aud_list: list[np.ndarray] = []
    y_list: list[int] = []
    sample_ids: list[str] = []
    group_ids: list[str] = []
    env_ids: list[str] = []
    roles: list[str] = []
    run_ids: list[str] = []
    timestamps: list[float] = []

    for label_idx, health in enumerate(HEALTH_STATES):
        for cond in WORKING_CONDITIONS:
            fpath = raw_root / f"{health}_{cond}.txt"
            if not fpath.exists():
                raise FileNotFoundError(f"Missing HUST raw file: {fpath}")
            vib_xyz, aud_raw = hust_pre.parse_txt_file(str(fpath))
            vib_fused = hust_pre.fuse_triaxial_vibration(vib_xyz)
            n_win = min(len(vib_fused), len(aud_raw)) // WINDOW_SAMPLES
            if n_win < 160:
                raise ValueError(f"Expected >=160 windows in {fpath}, got {n_win}")

            vib_wins = vib_fused[: n_win * WINDOW_SAMPLES].reshape(n_win, WINDOW_SAMPLES)
            aud_wins = aud_raw[: n_win * WINDOW_SAMPLES].reshape(n_win, WINDOW_SAMPLES)
            if spectral:
                # Official MMDG_Benchmark/HUSTmotor/utils/data_loader_1d.py :: process_signal
                vib_feat = dl_1d.process_signal({"sig": vib_wins.T}, "sig", True, 512).astype(np.float32)
                aud_feat = dl_1d.process_signal({"sig": aud_wins.T}, "sig", True, 512).astype(np.float32)
            else:
                vib_feat = vib_wins.astype(np.float32)
                aud_feat = aud_wins.astype(np.float32)

            rec_id = f"{health}_{cond}"
            role_keys = ["target_assess"] if cond == target_domain else ["source_train", "source_select", "source_assess"]
            for role in role_keys:
                w_start, w_end = blocks[role]
                grp = f"{rec_id}__{role}"
                for w in range(w_start, w_end):
                    vib_list.append(vib_feat[w])
                    aud_list.append(aud_feat[w])
                    y_list.append(label_idx)
                    sample_ids.append(f"HUST::{target_domain}::{rec_id}::w{w:03d}")
                    group_ids.append(grp)
                    env_ids.append(cond)
                    roles.append(role)
                    run_ids.append(rec_id)
                    timestamps.append(float(w * WINDOW_SAMPLES) / FS_HZ)

    return TILDatasetBundleV2(
        dataset_id=f"HUST_LODO_{target_domain}",
        sample_id=np.asarray(sample_ids, dtype=str),
        group_id=np.asarray(group_ids, dtype=str),
        environment_id=np.asarray(env_ids, dtype=str),
        modality_a=np.stack(vib_list, axis=0).astype(np.float32),
        modality_b=np.stack(aud_list, axis=0).astype(np.float32),
        target=np.asarray(y_list, dtype=np.int64),
        split_role=np.asarray(roles, dtype=str),
        observation_provenance=(
            f"MMDG_Benchmark/HUSTmotor parse_txt_file+fuse_triaxial_vibration+process_signal(512-FFT); "
            f"chronological non-overlapping 1024-pt windows with 1-window exclusion margins; LODO target={target_domain}"
        ),
        n_classes=len(HEALTH_STATES),
        run_id=np.asarray(run_ids, dtype=str),
        original_timestamp=np.asarray(timestamps, dtype=np.float64),
        extra={
            "target_domain": target_domain,
            "source_domains": source_domains,
            "blocks": {k: list(v) for k, v in blocks.items()},
            "spectral": spectral,
        },
    )
