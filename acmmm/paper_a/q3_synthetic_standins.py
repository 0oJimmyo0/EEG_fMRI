"""Deterministic synthetic stand-ins for A1-Q Q3 adapter verification.

Contains no real participant/benchmark data. Used only to qualify deterministic row,
group, class-coverage, donor, missingness, and confirmation-exclusion behavior.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

ROLES = (
    "source_train",
    "source_select",
    "source_assess",
    "development_assess",
    "confirmation_assess",
)


def make_crema_standin(seed: int = 0) -> tuple[dict[str, Any], dict[str, Any]]:
    rng = np.random.default_rng(9100 + int(seed))
    records: list[dict[str, Any]] = []
    n_per_role = 14
    for role in ROLES:
        role_rows: list[dict[str, Any]] = []
        for i in range(n_per_role):
            speaker_idx = i // 7
            speaker = f"crema_{role}_spk{speaker_idx}"
            label = i % 7
            original_emotion = 1 if label == 6 else int(label)
            clip = f"{speaker}_{i:02d}_{label}"
            role_rows.append(
                {
                    "sample_id": f"{role}__crema_clip_{i:02d}",
                    "video_clip_id": clip,
                    "video_speaker_id": speaker,
                    "original_emotion": int(original_emotion),
                    "label": int(label),
                    "role": role,
                    "split": "train" if role in ("source_train", "source_select") else ("val" if role == "source_assess" else "test"),
                    "audio_source_clip_id": clip,
                    "fold": 0,
                }
            )
        # Choose donor clip in same role with original_emotion complement for HAP (1): SAD (2).
        donor_clip = next(
            r["video_clip_id"] for r in role_rows if r["original_emotion"] == 2 and r["label"] == 2
        )
        donor_speaker = next(
            r["video_speaker_id"] for r in role_rows if r["video_clip_id"] == donor_clip
        )
        for r in role_rows:
            if int(r["label"]) == 6:
                r["audio_source_clip_id"] = donor_clip
                r["audio_speaker_id"] = donor_speaker
                r["is_ironic"] = True
                r["donor_clip"] = donor_clip
            else:
                r["audio_speaker_id"] = r["video_speaker_id"]
                r["is_ironic"] = False
            records.append(r)
    n = len(records)
    labels = np.asarray([r["label"] for r in records], dtype=np.int64)
    a = rng.normal(size=(n, 4)).astype(np.float32)
    b = rng.normal(size=(n, 5)).astype(np.float32)
    a[:, 0] += 0.35 * labels.astype(np.float32)
    b[:, 1] -= 0.25 * labels.astype(np.float32)
    manifest = {
        "dataset": "crema_d_irony",
        "synthetic_standin": True,
        "provenance": {
            "source_version": f"q3_synthetic_crema_standin_seed{seed}",
            "note": "Synthetic-only stand-in; no CREMA-D payload downloaded.",
        },
        "records": records,
    }
    features = {
        "sample_id": [r["sample_id"] for r in records],
        "modality_a": a,
        "modality_b": b,
    }
    return manifest, features


def make_hm_standin(seed: int = 0, n_per_role: int = 4) -> tuple[dict[str, Any], dict[str, Any]]:
    rng = np.random.default_rng(9200 + int(seed))
    records: list[dict[str, Any]] = []
    n_per_role = int(n_per_role)
    split_for_role = {
        "source_train": "train",
        "source_select": "train",
        "source_assess": "dev_seen",
        "development_assess": "dev_unseen",
        "confirmation_assess": "test_seen",
    }
    for role in ROLES:
        for i in range(n_per_role):
            rid = f"hm_{role}_{i:02d}"
            label = int(i % 2)
            image_sha = hashlib.sha256(f"standin_image::{rid}".encode("utf-8")).hexdigest()
            records.append(
                {
                    "id": rid,
                    "text": f"synthetic standin {role} phrase {i}",
                    "label": label,
                    "role": role,
                    "split": split_for_role[role],
                    "group_id": f"grp_{role}_{i}",
                    "template_group_id": f"tpl_{role}_{i}",
                    "phrase_group_id": f"phrase_{role}_{i}",
                    "source_group_id": f"src_{role}_{i}",
                    "image_sha256": image_sha,
                    "image_subdir": "img_clean",
                }
            )
    n = len(records)
    labels = np.asarray([r["label"] for r in records], dtype=np.int64)
    a = rng.normal(size=(n, 8)).astype(np.float32)
    b = rng.normal(size=(n, 6)).astype(np.float32)
    a[:, 0] += 0.30 * labels.astype(np.float32)
    b[:, 2] -= 0.30 * labels.astype(np.float32)
    manifest = {
        "dataset": "hateful_memes",
        "synthetic_standin": True,
        "provenance": {
            "source_version": f"q3_synthetic_hm_standin_seed{seed}",
            "note": "Synthetic-only stand-in; no Hateful Memes payload downloaded.",
        },
        "records": records,
    }
    features = {
        "sample_id": [r["id"] for r in records],
        "modality_a": a,
        "modality_b": b,
    }
    return manifest, features
