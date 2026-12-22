"""Load qualified A2-S5 development feature arrays (private external stage only)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from acmmm.paper_a import a2s5_common as c


def load_task(task: str, prep_dir: Path | None = None) -> dict[str, Any]:
    if prep_dir is None:
        prep_dir = c.stage() / "prepared"
    if task == "mosi_lv":
        z = np.load(prep_dir / "mosi_dev_features_private_v1.npz", allow_pickle=False)
        return {"task": task, "dataset": "CMU-MOSI", "modalities": ["language", "vision"],
                "X1": np.asarray(z["text"], dtype=np.float64), "X2": np.asarray(z["vision"], dtype=np.float64),
                "y": np.asarray(z["y"], dtype=np.int64), "groups": np.asarray(z["groups"]).astype(str),
                "class_names": ["negative_or_neutral", "positive"],
                "feature_blocks": {"language_text_300": int(z["text"].shape[1]), "vision_FACET_4_2_35": int(z["vision"].shape[1])},
                "source_file": "mosi_dev_features_private_v1.npz"}
    if task == "mosi_la":
        z = np.load(prep_dir / "mosi_dev_features_private_v1.npz", allow_pickle=False)
        return {"task": task, "dataset": "CMU-MOSI", "modalities": ["language", "audio"],
                "X1": np.asarray(z["text"], dtype=np.float64), "X2": np.asarray(z["audio"], dtype=np.float64),
                "y": np.asarray(z["y"], dtype=np.int64), "groups": np.asarray(z["groups"]).astype(str),
                "class_names": ["negative_or_neutral", "positive"],
                "feature_blocks": {"language_text_300": int(z["text"].shape[1]), "audio_COVAREP_74": int(z["audio"].shape[1])},
                "source_file": "mosi_dev_features_private_v1.npz"}
    if task == "enrico_sw":
        z = np.load(prep_dir / "enrico_dev_features_private_v1.npz", allow_pickle=False)
        return {"task": task, "dataset": "Enrico", "modalities": ["screenshot", "wireframe"],
                "X1": np.asarray(z["screenshot_features"], dtype=np.float64),
                "X2": np.asarray(z["wireframe_features"], dtype=np.float64),
                "y": np.asarray(z["y"], dtype=np.int64), "groups": np.asarray(z["group_names"]).astype(str),
                "class_names": [str(x) for x in z["class_names"].tolist()],
                "feature_blocks": {"screenshot_resnet18_512": 512, "wireframe_resnet18_512": 512},
                "source_file": "enrico_dev_features_private_v1.npz"}
    if task == "har_ag":
        z = np.load(prep_dir / "har_dev_features_private_v1.npz", allow_pickle=False)
        return {"task": task, "dataset": "UCI HAR", "modalities": ["accelerometer", "gyroscope"],
                "X1": np.asarray(z["accelerometer"], dtype=np.float64),
                "X2": np.asarray(z["gyroscope"], dtype=np.float64),
                "y": np.asarray(z["y"], dtype=np.int64), "groups": np.asarray(z["groups"]).astype(str),
                "class_names": ["walking", "walking_upstairs", "walking_downstairs", "sitting", "standing", "laying"],
                "feature_blocks": {"accelerometer_raw_features_144": int(z["accelerometer"].shape[1]),
                                   "gyroscope_raw_features_72": int(z["gyroscope"].shape[1])},
                "source_file": "har_dev_features_private_v1.npz"}
    raise ValueError(task)
