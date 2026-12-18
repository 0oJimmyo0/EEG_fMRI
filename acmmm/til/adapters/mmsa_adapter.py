"""TIL-1B/C MMSA cross-dataset adapter (CMU-MOSI train -> CH-SIMS test)."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from acmmm.til.protocols.schema_v2 import TILDatasetBundleV2

MMSA_ROOT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1-mmsa")


def _pool_nonzero_steps(seq: np.ndarray) -> np.ndarray:
    """Mean-pool valid non-zero temporal steps for shape (N, T, D) -> (N, D)."""
    mask = np.abs(seq).sum(axis=-1) > 0
    counts = np.maximum(mask.sum(axis=1, keepdims=True), 1)
    pooled = (seq * mask[:, :, None]).sum(axis=1) / counts
    return pooled.astype(np.float32)


def load_mmsa_mosi_to_sims(
    *,
    mmsa_root: Path = MMSA_ROOT,
    split_seed: int = 20261217,
    n_train_videos: int = 32,
    n_select_videos: int = 10,
) -> TILDatasetBundleV2:
    """Load MMSA MOSI train (768-D text, 25-D audio) -> CH-SIMS test (768-D text, 25-D audio).

    Strictly reads only mosi.pkl['train'] and sims.pkl['test'], preserving mosi.pkl['valid'] and ['test'] sealed.
    """
    mosi_path = mmsa_root / "mosi.pkl"
    sims_path = mmsa_root / "sims.pkl"
    if not mosi_path.exists() or not sims_path.exists():
        raise FileNotFoundError(f"Missing MMSA files under {mmsa_root}")

    with open(mosi_path, "rb") as f:
        mosi_all = pickle.load(f)
    # Access ONLY 'train' from mosi.pkl
    mosi_tr = mosi_all["train"]
    del mosi_all

    with open(sims_path, "rb") as f:
        sims_all = pickle.load(f)
    # Access ONLY 'test' from sims.pkl
    sims_te = sims_all["test"]
    del sims_all

    mosi_ids = [str(x) for x in mosi_tr["id"]]
    mosi_vids = [x.split("$_$")[0] for x in mosi_ids]
    unique_vids = sorted(set(mosi_vids))
    if n_train_videos + n_select_videos >= len(unique_vids):
        raise ValueError(f"Insufficient MOSI train videos ({len(unique_vids)}) for split")

    rng = np.random.default_rng(split_seed)
    perm_vids = [unique_vids[i] for i in rng.permutation(len(unique_vids))]
    train_vids = set(perm_vids[:n_train_videos])
    select_vids = set(perm_vids[n_train_videos : n_train_videos + n_select_videos])
    assess_vids = set(perm_vids[n_train_videos + n_select_videos :])

    mosi_text = _pool_nonzero_steps(np.asarray(mosi_tr["text"], dtype=np.float32))
    mosi_audio = _pool_nonzero_steps(np.asarray(mosi_tr["audio"], dtype=np.float32))
    mosi_y = (np.asarray(mosi_tr["regression_labels"], dtype=np.float64) > 0.0).astype(np.int64)

    mosi_roles: list[str] = []
    for vid in mosi_vids:
        if vid in train_vids:
            mosi_roles.append("source_train")
        elif vid in select_vids:
            mosi_roles.append("source_select")
        elif vid in assess_vids:
            mosi_roles.append("source_assess")
        else:
            raise RuntimeError(f"Unassigned MOSI video: {vid}")

    sims_ids = [str(x) for x in sims_te["id"]]
    sims_vids = [x.split("$_$")[0] for x in sims_ids]
    sims_text = _pool_nonzero_steps(np.asarray(sims_te["text"], dtype=np.float32))
    sims_audio = _pool_nonzero_steps(np.asarray(sims_te["audio"], dtype=np.float32))
    sims_y = (np.asarray(sims_te["regression_labels"], dtype=np.float64) > 0.0).astype(np.int64)
    sims_roles = ["target_assess"] * len(sims_ids)

    sample_ids = np.asarray([f"MOSI::{sid}" for sid in mosi_ids] + [f"SIMS::{sid}" for sid in sims_ids], dtype=str)
    group_ids = np.asarray([f"MOSI::{v}" for v in mosi_vids] + [f"SIMS::{v}" for v in sims_vids], dtype=str)
    video_ids = np.asarray(mosi_vids + sims_vids, dtype=str)
    env_ids = np.asarray(["MOSI"] * len(mosi_ids) + ["SIMS"] * len(sims_ids), dtype=str)
    roles = np.asarray(mosi_roles + sims_roles, dtype=str)

    mod_a = np.concatenate([mosi_text, sims_text], axis=0)
    mod_b = np.concatenate([mosi_audio, sims_audio], axis=0)
    target = np.concatenate([mosi_y, sims_y], axis=0)

    return TILDatasetBundleV2(
        dataset_id="MMSA_MOSI_TO_SIMS",
        sample_id=sample_ids,
        group_id=group_ids,
        environment_id=env_ids,
        modality_a=mod_a,
        modality_b=mod_b,
        target=target,
        split_role=roles,
        observation_provenance=(
            "casp_dataset.zip mosi.pkl['train'] (52 videos, video-disjoint 32/10/10 split) -> "
            "sims.pkl['test'] (59 videos); non-zero-step mean-pooled text(768-D)+audio(25-D), binary sentiment (reg>0)"
        ),
        n_classes=2,
        video_id=video_ids,
        extra={
            "split_seed": split_seed,
            "n_mosi_train_videos": len(train_vids),
            "n_mosi_select_videos": len(select_vids),
            "n_mosi_assess_videos": len(assess_vids),
            "n_sims_test_videos": len(set(sims_vids)),
        },
    )
