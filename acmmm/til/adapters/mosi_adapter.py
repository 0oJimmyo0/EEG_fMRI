"""TIL-0D: CMU-MOSI train-only adapter (official valid & test remain untouched)."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from acmmm.qa.gt2_mosi_data import MOSI_RAW_PATH, _extract_valid_instances, aggregate_segment_probs
from acmmm.til.protocols.schema import TILDatasetBundle


def load_mosi_til_train_only(path: Path = MOSI_RAW_PATH) -> TILDatasetBundle:
    """Load video-disjoint source_train, source_val, target_eval from mosi_raw['train'] ONLY."""
    with open(path, "rb") as f:
        raw = pickle.load(f)
    # Strictly access train ONLY; valid & test untouched
    train_raw = raw["train"]
    train_vids = sorted({str(x).split("[")[0] for x in train_raw["id"]})

    # Deterministic video-disjoint split: 60% source_train, 20% source_val, 20% target_eval
    role_by_vid = {}
    for i, vid in enumerate(train_vids):
        m = i % 5
        if m in (0, 1, 2):
            role_by_vid[vid] = "source_train"
        elif m == 3:
            role_by_vid[vid] = "source_val"
        else:
            role_by_vid[vid] = "target_eval"

    sp = _extract_valid_instances(train_raw, set(train_vids), "mosi_train_only", seg_offset=0)
    uniq_segs, seg_text = aggregate_segment_probs(sp.x_text, sp.seg_id)
    _, seg_audio = aggregate_segment_probs(sp.x_audio, sp.seg_id)

    sample_ids = np.asarray([f"mosi_seg_{int(s)}" for s in uniq_segs])
    group_ids = sp.seg_video_id
    env_ids = np.asarray([role_by_vid[str(v)] for v in group_ids])
    split_roles = env_ids.copy()

    return TILDatasetBundle(
        dataset_id="cmu_mosi_train_only",
        sample_id=sample_ids,
        group_id=group_ids,
        environment_id=env_ids,
        modality_a=seg_text.astype(np.float32),
        modality_b=seg_audio.astype(np.float32),
        target=sp.seg_y.astype(np.int64),
        split_role=split_roles,
        observation_provenance=f"MultiBench mosi_raw.pkl['train'] only ({path.name})",
        n_classes=2,
        video_id=group_ids.copy(),
        speaker_id=group_ids.copy(),
    )
