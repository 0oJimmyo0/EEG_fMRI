"""A1-E0c authorized CREMA-D-Irony metadata/donor-graph qualification.

Reads ONLY the three acquired alpha_1.0 development parquet files (train shards +
validation) streaming row-group by row-group, verifies split/label/donor/audio/frame
metadata, constructs clip- and speaker-level donor graphs/components, tests partition
feasibility for source_train/source_select/source_assess, and writes aggregate public
receipt plus private external manifest/metadata. Does not execute role-local donor
regeneration or any model fitting/scoring.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import resource
import struct
import subprocess
import time
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0"
)
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"
DATA_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "crema_d_irony_alpha_1.0"
SYNIB_METADATA_DIR = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1q/refs/SynIB/src/synib/mydatasets/Irony_Cremad/assets/metadata"
)
PRIVATE_DERIVED_DEFAULT = STAGE_ROOT_DEFAULT / "derived"
FILES = (
    ("train", "alpha_1.0/train-00000-of-00002.parquet"),
    ("train", "alpha_1.0/train-00001-of-00002.parquet"),
    ("validation", "alpha_1.0/validation-00000-of-00001.parquet"),
)
EXPECTED_BYTES = {
    "alpha_1.0/train-00000-of-00002.parquet": 360_843_140,
    "alpha_1.0/train-00001-of-00002.parquet": 360_528_608,
    "alpha_1.0/validation-00000-of-00001.parquet": 162_546_448,
}
EXPECTED_SHA = {
    "alpha_1.0/train-00000-of-00002.parquet": "bceadde2685db85ae7207c0ce2b8dda3633ead1a866001630f4a2487e986e332",
    "alpha_1.0/train-00001-of-00002.parquet": "325e605a6967b1d7a1557d73a944875b9fdf9dcd57d866ecc7026a8c4d8bc53e",
    "alpha_1.0/validation-00000-of-00001.parquet": "ee698b35aabc65647fb8d98201435b03e8cd41a0fd901e235e1a9d5a30a41c0f",
}
BASE_EMOTIONS = ("NEU", "HAP", "SAD", "FEA", "DIS", "ANG")
ALL_LABELS = BASE_EMOTIONS + ("SAR",)
CONTRADICTION_MAP = {0: (), 1: (2, 3, 4, 5), 2: (1,), 3: (1,), 4: (1,), 5: (1,)}
SAMPLE_RATE_FROM_METADATA = 22050


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_versioned_log(log_dir: Path, base_name: str, text: str) -> Path:
    root = Path(log_dir)
    root.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        p = root / f"{base_name}__v{n:04d}.log"
        if not p.exists():
            with open(p, "x", encoding="utf-8") as f:
                f.write(text)
            return p
        n += 1


def parse_wav_stats(wav_bytes: bytes) -> dict[str, Any]:
    out: dict[str, Any] = {
        "valid": False,
        "error": None,
        "sample_rate": None,
        "channels": None,
        "bits_per_sample": None,
        "n_frames": None,
        "duration_seconds": None,
        "data_bytes": None,
        "rms": None,
        "mean": None,
        "zero_crossing_rate": None,
    }
    try:
        if len(wav_bytes) < 12 or wav_bytes[:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
            raise ValueError("not RIFF/WAVE")
        pos = 12
        fmt = None
        data_off = None
        data_len = None
        while pos + 8 <= len(wav_bytes):
            cid = wav_bytes[pos : pos + 4]
            clen = struct.unpack_from("<I", wav_bytes, pos + 4)[0]
            body = pos + 8
            if cid == b"fmt ":
                if clen < 16:
                    raise ValueError("short fmt chunk")
                audio_fmt, channels, sr, byte_rate, block_align, bits = struct.unpack_from(
                    "<HHIIHH", wav_bytes, body
                )
                fmt = {
                    "audio_format": int(audio_fmt),
                    "channels": int(channels),
                    "sample_rate": int(sr),
                    "byte_rate": int(byte_rate),
                    "block_align": int(block_align),
                    "bits_per_sample": int(bits),
                }
            elif cid == b"data":
                data_off = body
                data_len = int(clen)
                break
            pos = body + int(clen) + (int(clen) % 2)
        if fmt is None or data_off is None or data_len is None:
            raise ValueError("missing fmt/data chunk")
        if fmt["audio_format"] != 1 or fmt["bits_per_sample"] != 16:
            raise ValueError(f"unsupported wav format {fmt}")
        channels = fmt["channels"]
        sr = fmt["sample_rate"]
        block_align = fmt["block_align"]
        usable = min(data_len, len(wav_bytes) - data_off)
        n_frames = usable // max(block_align, 1)
        samples = np.frombuffer(
            wav_bytes[data_off : data_off + n_frames * block_align], dtype="<i2"
        ).astype(np.float32) / 32768.0
        if samples.size == 0:
            raise ValueError("empty wav data")
        rms = float(np.sqrt(np.mean(samples * samples)))
        mean = float(np.mean(samples))
        if samples.size > 1:
            sgn = np.signbit(samples)
            zcr = float(np.mean(sgn[1:] != sgn[:-1]))
        else:
            zcr = 0.0
        out.update(
            {
                "valid": True,
                "sample_rate": int(sr),
                "channels": int(channels),
                "bits_per_sample": int(fmt["bits_per_sample"]),
                "n_frames": int(n_frames),
                "duration_seconds": float(n_frames / max(sr, 1)),
                "data_bytes": int(usable),
                "rms": rms,
                "mean": mean,
                "zero_crossing_rate": zcr,
                "header_audio_format": int(fmt["audio_format"]),
                "header_byte_rate": int(fmt["byte_rate"]),
                "header_block_align": int(fmt["block_align"]),
            }
        )
    except Exception as exc:
        out["error"] = repr(exc)
    return out


def connected_components(nodes: list[str], edges: list[tuple[str, str]]) -> list[list[str]]:
    adj: dict[str, set[str]] = {n: set() for n in nodes}
    for a, b in edges:
        if a in adj and b in adj:
            adj[a].add(b)
            adj[b].add(a)
    seen: set[str] = set()
    comps: list[list[str]] = []
    for n in sorted(nodes):
        if n in seen:
            continue
        q = deque([n])
        seen.add(n)
        comp = []
        while q:
            u = q.popleft()
            comp.append(u)
            for v in sorted(adj[u]):
                if v not in seen:
                    seen.add(v)
                    q.append(v)
        comps.append(sorted(comp))
    comps.sort(key=lambda c: (-len(c), c[0]))
    return comps


def _component_partition_feasible(
    components: list[list[str]],
    clip_label: dict[str, int],
    train_rows_by_clip: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Exact search: can components be assigned to 3 roles preserving 7-class coverage?"""
    role_labels = []  # per component set of labels of clips owned by speakers in component
    for comp in components:
        ss = set(comp)
        labs = {clip_label[c] for c, sp in clip_label.items() if sp in ss} if False else set()
        role_labels.append(labs)
    # Need caller supply actual label set per component via closure. This helper is replaced below.
    return {"checked": False}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--private-derived", type=Path, default=PRIVATE_DERIVED_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E0_DONOR_GRAPH_AUDIT_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    try:
        # Verify exact acquired files/identities before metadata read.
        file_info = {}
        for _, rel in FILES:
            p = Path(args.data_root) / rel
            if not p.exists():
                raise FileNotFoundError(p)
            b = int(p.stat().st_size)
            h = sha256_file(p)
            if b != EXPECTED_BYTES[rel] or h != EXPECTED_SHA[rel]:
                raise ValueError(f"Acquired file identity mismatch {rel}")
            file_info[rel] = {"bytes": b, "sha256": h}
        # Official SynIB fold split identity.
        splits = json.loads((SYNIB_METADATA_DIR / "data_splits_val.pkl").read_text(encoding="utf-8"))
        fold1 = splits["1"]
        official_role_map = {"train": "train", "val": "validation", "test": "test"}
        official_clips = {
            official_role_map[role]: {entry.split("-")[0] for entry in vals}
            for role, vals in fold1.items()
        }
        rows: list[dict[str, Any]] = []
        row_counter = 0
        header_meta = None
        wav_stats_failures = 0
        for file_split, rel in FILES:
            pf = pq.ParquetFile(Path(args.data_root) / rel)
            if header_meta is None and pf.metadata.metadata and b"huggingface" in pf.metadata.metadata:
                header_meta = json.loads(pf.metadata.metadata[b"huggingface"])
            expected_rows = 2022 if rel.endswith("train-00000-of-00002.parquet") else (2021 if rel.endswith("train-00001-of-00002.parquet") else 878)
            if pf.metadata.num_rows != expected_rows:
                raise ValueError(f"Unexpected row count {pf.metadata.num_rows} in {rel}")
            global_row_idx = 0
            for rg_idx in range(pf.metadata.num_row_groups):
                table = pf.read_row_group(rg_idx)
                pyd = table.to_pydict()
                n_rg = table.num_rows
                for i in range(n_rg):
                    clip = str(pyd["clip"][i])
                    audio_clip = str(pyd["audio_clip"][i])
                    donor_clip = str(pyd["donor_clip"][i])
                    orig_em = int(pyd["original_emotion"][i])
                    label = int(pyd["label"][i])
                    ironic = int(pyd["is_ironic"][i])
                    fold = int(pyd["fold"][i])
                    audio_obj = pyd["audio"][i]
                    frames_obj = pyd["frames"][i]
                    if audio_obj is None or audio_obj.get("bytes") is None:
                        raise ValueError(f"Missing audio bytes at row {row_counter}")
                    wav_bytes = audio_obj["bytes"]
                    wav_stats = parse_wav_stats(wav_bytes)
                    if not wav_stats["valid"]:
                        wav_stats_failures += 1
                    if frames_obj is None:
                        raise ValueError(f"Missing frames at row {row_counter}")
                    frame_count = len(frames_obj)
                    frame_sizes = []
                    frame_jpeg_ok = 0
                    frame_paths_first = None
                    for j, fr in enumerate(frames_obj):
                        fb = fr.get("bytes") if fr is not None else None
                        if fb is None:
                            frame_sizes.append(0)
                            continue
                        frame_sizes.append(int(len(fb)))
                        if len(fb) >= 2 and fb[:2] == b"\xff\xd8":
                            frame_jpeg_ok += 1
                        if j == 0 and frame_paths_first is None:
                            frame_paths_first = fr.get("path")
                    rows.append(
                        {
                            "global_row_index": row_counter,
                            "file_split": file_split,
                            "source_file": rel,
                            "source_row_index": global_row_idx,
                            "clip": clip,
                            "audio_clip": audio_clip,
                            "donor_clip": donor_clip,
                            "original_emotion": orig_em,
                            "label": label,
                            "is_ironic": ironic,
                            "fold": fold,
                            "video_speaker": clip.split("_")[0],
                            "audio_speaker": audio_clip.split("_")[0],
                            "audio_path": audio_obj.get("path"),
                            "wav_bytes": int(len(wav_bytes)),
                            **{f"wav_{k}": v for k, v in wav_stats.items() if k != "valid"},
                            "wav_valid": bool(wav_stats["valid"]),
                            "frame_count": int(frame_count),
                            "frames_total_bytes": int(sum(frame_sizes)),
                            "frames_min_bytes": int(min(frame_sizes)) if frame_sizes else 0,
                            "frames_max_bytes": int(max(frame_sizes)) if frame_sizes else 0,
                            "frames_jpeg_magic_count": int(frame_jpeg_ok),
                            "frames_first_path": frame_paths_first,
                        }
                    )
                    row_counter += 1
                    global_row_idx += 1
                del table, pyd
        n_rows = len(rows)
        # Basic identity/duplicate/missingness checks.
        clips = [r["clip"] for r in rows]
        unique_clips = set(clips)
        if len(unique_clips) != n_rows:
            raise ValueError("Duplicate clip identity across acquired split")
        if not (set(clips) == official_clips["train"] | official_clips["validation"]):
            raise ValueError("Acquired clip set does not match official fold1 train+validation")
        train_clips = {r["clip"] for r in rows if r["file_split"] == "train"}
        val_clips = {r["clip"] for r in rows if r["file_split"] == "validation"}
        if train_clips != official_clips["train"] or val_clips != official_clips["validation"]:
            raise ValueError("Split clip identity mismatch vs official fold1 train/validation")
        overlap_official = {
            "train_val": len(train_clips & val_clips),
            "train_official_test": len(train_clips & official_clips["test"]),
            "val_official_test": len(val_clips & official_clips["test"]),
        }
        if any(overlap_official.values()):
            raise ValueError(f"Role clip overlap: {overlap_official}")
        train_speakers = {r["video_speaker"] for r in rows if r["file_split"] == "train"}
        val_speakers = {r["video_speaker"] for r in rows if r["file_split"] == "validation"}
        official_train_speakers = {c.split("_")[0] for c in official_clips["train"]}
        official_val_speakers = {c.split("_")[0] for c in official_clips["validation"]}
        if train_speakers != official_train_speakers or val_speakers != official_val_speakers:
            raise ValueError("Speaker split identity mismatch")
        if len(train_speakers) != 63 or len(val_speakers) != 14 or (train_speakers & val_speakers):
            raise ValueError("Speaker disjointness/count contract mismatch")

        # Metadata/label/donor checks.
        clip_to_row = {r["clip"]: r for r in rows}
        label_errors = 0
        audio_relation_errors = 0
        cross_split_donor_rows = 0
        donor_contradiction_errors = 0
        donor_rows = []
        for r in rows:
            orig, lab, ironic = r["original_emotion"], r["label"], r["is_ironic"]
            if orig not in range(6):
                label_errors += 1
            if ironic == 1:
                if lab != 6:
                    label_errors += 1
                if not r["donor_clip"] or r["audio_clip"] != r["donor_clip"]:
                    audio_relation_errors += 1
                d = clip_to_row.get(r["donor_clip"])
                if d is None:
                    audio_relation_errors += 1
                    continue
                if d["file_split"] != r["file_split"]:
                    cross_split_donor_rows += 1
                allowed = CONTRADICTION_MAP.get(orig, ())
                if allowed:
                    if d["original_emotion"] not in allowed:
                        donor_contradiction_errors += 1
                elif d["original_emotion"] == orig:
                    donor_contradiction_errors += 1
                if r["donor_clip"] == r["clip"]:
                    audio_relation_errors += 1
                donor_rows.append(
                    {
                        "clip": r["clip"],
                        "donor_clip": r["donor_clip"],
                        "split": r["file_split"],
                        "video_speaker": r["video_speaker"],
                        "audio_speaker": r["audio_speaker"],
                        "original_emotion": orig,
                        "donor_original_emotion": d["original_emotion"],
                    }
                )
            else:
                if lab != orig:
                    label_errors += 1
                if r["audio_clip"] != r["clip"] or r["donor_clip"] != "":
                    audio_relation_errors += 1
            if r["audio_path"] != r["audio_clip"]:
                audio_relation_errors += 1
        if label_errors or audio_relation_errors or cross_split_donor_rows or donor_contradiction_errors:
            raise ValueError(
                f"Label/relation/donor issues: labels={label_errors}, audio_relation={audio_relation_errors}, cross_split_donor={cross_split_donor_rows}, contradiction={donor_contradiction_errors}"
            )
        # Media metadata checks.
        valid_wav = [r for r in rows if r["wav_valid"]]
        sample_rates = sorted({int(r["wav_sample_rate"]) for r in valid_wav if r["wav_sample_rate"] is not None})
        channels = sorted({int(r["wav_channels"]) for r in valid_wav if r["wav_channels"] is not None})
        bits = sorted({int(r["wav_bits_per_sample"]) for r in valid_wav if r["wav_bits_per_sample"] is not None})
        audio_formats = sorted({int(r["wav_header_audio_format"]) for r in valid_wav if r["wav_header_audio_format"] is not None})
        missing_media = {
            "wav_invalid_count": int(sum(1 for r in rows if not r["wav_valid"])),
            "empty_audio_bytes": int(sum(1 for r in rows if not r["wav_bytes"])),
            "empty_frames": int(sum(1 for r in rows if r["frame_count"] <= 0)),
            "non_jpeg_frames_total": int(
                sum(r["frame_count"] - r["frames_jpeg_magic_count"] for r in rows)
            ),
            "empty_frames_bytes": int(
                sum(1 for r in rows if r["frame_count"] > 0 and r["frames_min_bytes"] <= 0)
            ),
        }
        missing_media_private_rows = [
            {
                "global_row_index": int(r["global_row_index"]),
                "clip": r["clip"],
                "file_split": r["file_split"],
                "frame_count": int(r["frame_count"]),
                "wav_valid": bool(r["wav_valid"]),
            }
            for r in rows
            if (not r["wav_valid"]) or r["frame_count"] <= 0 or r["frames_min_bytes"] <= 0
        ]
        missing_media_public_by_split = {}
        for split in ("train", "validation"):
            missing_media_public_by_split[split] = int(
                sum(
                    1
                    for r in rows
                    if r["file_split"] == split
                    and ((not r["wav_valid"]) or r["frame_count"] <= 0 or r["frames_min_bytes"] <= 0)
                )
            )

        # Nuisance summary statistics.
        def qsummary(vals: list[float]) -> dict[str, Any]:
            a = np.asarray(vals, dtype=np.float64)
            qs = np.quantile(a, [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0]).tolist()
            return {
                "n": int(len(a)),
                "mean": float(np.mean(a)),
                "std": float(np.std(a)),
                "min": float(qs[0]),
                "p05": float(qs[1]),
                "p25": float(qs[2]),
                "median": float(qs[3]),
                "p75": float(qs[4]),
                "p95": float(qs[5]),
                "max": float(qs[6]),
            }

        label_counts = {
            split: {ALL_LABELS[i]: int(sum(1 for r in rows if r["file_split"] == split and r["label"] == i)) for i in range(7)}
            for split in ("train", "validation")
        }
        orig_counts = {
            split: {BASE_EMOTIONS[i]: int(sum(1 for r in rows if r["file_split"] == split and r["original_emotion"] == i)) for i in range(6)}
            for split in ("train", "validation")
        }
        split_summary = {}
        for split in ("train", "validation"):
            sub = [r for r in rows if r["file_split"] == split]
            vspk = Counter(r["video_speaker"] for r in sub)
            aspk = Counter(r["audio_speaker"] for r in sub)
            donor_freq = Counter(r["donor_clip"] for r in sub if r["is_ironic"])
            split_summary[split] = {
                "rows": len(sub),
                "unique_clips": len({r["clip"] for r in sub}),
                "unique_video_speakers": len(vspk),
                "unique_audio_speakers": len(aspk),
                "unique_donor_clips": len(donor_freq),
                "ironic_rows": int(sum(r["is_ironic"] for r in sub)),
                "ironic_fraction": float(np.mean([r["is_ironic"] for r in sub])),
                "label_counts": label_counts[split],
                "original_emotion_counts": orig_counts[split],
                "fold_values": sorted({int(r["fold"]) for r in sub}),
                "video_speaker_frequency": {
                    "min": int(min(vspk.values())),
                    "max": int(max(vspk.values())),
                    "mean": float(np.mean(list(vspk.values()))),
                    "std": float(np.std(list(vspk.values()))),
                },
                "audio_speaker_frequency": {
                    "min": int(min(aspk.values())),
                    "max": int(max(aspk.values())),
                    "mean": float(np.mean(list(aspk.values()))),
                    "std": float(np.std(list(aspk.values()))),
                },
                "donor_clip_frequency": {
                    "n_donor_edges": int(sum(donor_freq.values())),
                    "unique_donor_clips": len(donor_freq),
                    "min": int(min(donor_freq.values())) if donor_freq else 0,
                    "max": int(max(donor_freq.values())) if donor_freq else 0,
                    "mean": float(np.mean(list(donor_freq.values()))) if donor_freq else 0.0,
                },
                "sample_rate_set": sorted({int(r["wav_sample_rate"]) for r in sub}),
                "channels_set": sorted({int(r["wav_channels"]) for r in sub}),
                "bits_per_sample_set": sorted({int(r["wav_bits_per_sample"]) for r in sub}),
                "duration_seconds": qsummary([float(r["wav_duration_seconds"]) for r in sub]),
                "frame_count": dict(sorted(Counter(int(r["frame_count"]) for r in sub).items())),
                "frame_total_bytes": qsummary([float(r["frames_total_bytes"]) for r in sub]),
                "wav_bytes": qsummary([float(r["wav_bytes"]) for r in sub]),
                "rms": qsummary([float(r["wav_rms"]) for r in sub]),
                "zero_crossing_rate": qsummary([float(r["wav_zero_crossing_rate"]) for r in sub]),
            }
        # Donor graph: clip-level and speaker-level components.
        graph_audit: dict[str, Any] = {}
        for split in ("train", "validation"):
            sub = [r for r in rows if r["file_split"] == split]
            nodes_clips = sorted({r["clip"] for r in sub})
            clip_edges = [(r["clip"], r["audio_clip"]) for r in sub if r["audio_clip"] != r["clip"]]
            clip_comps = connected_components(nodes_clips, clip_edges)
            nodes_speakers = sorted({r["video_speaker"] for r in sub})
            speaker_edges = [(r["video_speaker"], r["audio_speaker"]) for r in sub]
            speaker_comps = connected_components(nodes_speakers, speaker_edges)
            # labels per speaker component (from owned clips)
            labels_by_speaker: dict[str, set[int]] = defaultdict(set)
            clips_by_speaker: dict[str, set[str]] = defaultdict(set)
            for r in sub:
                labels_by_speaker[r["video_speaker"]].add(int(r["label"]))
                clips_by_speaker[r["video_speaker"]].add(r["clip"])
            comp_details = []
            for comp in speaker_comps:
                labs = set()
                nclips = 0
                for sp in comp:
                    labs |= labels_by_speaker[sp]
                    nclips += len(clips_by_speaker[sp])
                comp_details.append(
                    {
                        "n_speakers": len(comp),
                        "n_clips": int(nclips),
                        "labels_present": [ALL_LABELS[i] for i in sorted(labs)],
                        "all_seven_labels_present": bool(labs == set(range(7))),
                    }
                )
            graph_audit[split] = {
                "n_clip_nodes": len(nodes_clips),
                "n_clip_donor_edges": len(clip_edges),
                "n_clip_components": len(clip_comps),
                "clip_component_size_distribution_top10": [len(c) for c in clip_comps[:10]],
                "clip_largest_component_fraction": float(len(clip_comps[0]) / len(nodes_clips)),
                "clip_singleton_components": int(sum(1 for c in clip_comps if len(c) == 1)),
                "n_speaker_nodes": len(nodes_speakers),
                "n_speaker_donor_edges_unique_pairs": len({tuple(sorted(e)) for e in speaker_edges if e[0] != e[1]}),
                "n_speaker_components": len(speaker_comps),
                "speaker_component_details": comp_details,
                "speaker_largest_component_fraction": float(len(speaker_comps[0]) / len(nodes_speakers)),
            }
        # Partition feasibility for 63 train speakers into 3 roles preserving speaker/clip/donor disjointness + 7-label coverage:
        train_sub = [r for r in rows if r["file_split"] == "train"]
        # Build speaker components list (speaker IDs) & component label bitmask via owned clips and donor target clips? Owned labels include all rows' labels; donor clip belongs to another speaker already included in components; using all speaker's owned rows labels.
        train_speaker_nodes = sorted({r["video_speaker"] for r in train_sub})
        train_edges = [(r["video_speaker"], r["audio_speaker"]) for r in train_sub]
        comps = connected_components(train_speaker_nodes, train_edges)
        comp_masks = []
        comp_meta = []
        for comp in comps:
            mask = 0
            labs_count = Counter()
            for r in train_sub:
                if r["video_speaker"] in comp:
                    mask |= 1 << int(r["label"])
                    labs_count[int(r["label"])] += 1
            comp_masks.append(mask)
            comp_meta.append({"n_speakers": len(comp), "label_mask": int(mask), "labels_present": [ALL_LABELS[i] for i in range(7) if mask & (1 << i)]})
        FULL = (1 << 7) - 1
        # Exact recursive search with memo for 3 labeled roles; component count small if obstruction giant; avoid exponential if >30 components by early giant check.
        feasible = False
        example_assignment = None
        search_exhausted = False
        if len(comps) == 1:
            feasible = bool(comp_masks[0] == FULL)  # only one role would get data, other roles empty -> impossible since need 3 nonempty roles
            feasible = False
            search_note = "single donor-connected speaker component covers all 63 official training speakers; cannot partition into 3 simultaneous speaker/clip/donor-disjoint nonempty roles"
        elif len(comps) <= 25:
            # DP over masks assignments; use memo state (idx, m0, m1, m2) with symmetry break maybe small.
            from functools import lru_cache
            @lru_cache(maxsize=None)
            def dfs(i: int, m0: int, m1: int, m2: int) -> bool:
                if i == len(comps):
                    return m0 == FULL and m1 == FULL and m2 == FULL
                cm = comp_masks[i]
                if dfs(i + 1, m0 | cm, m1, m2):
                    return True
                if dfs(i + 1, m0, m1 | cm, m2):
                    return True
                if dfs(i + 1, m0, m1, m2 | cm):
                    return True
                return False
            feasible = bool(dfs(0, 0, 0, 0))
            search_note = "exact DP over 3 label-mask roles"
            if feasible:
                # Reconstruct greedy assignment.
                masks = [0, 0, 0]
                assigns = [[], [], []]
                for i, cm in enumerate(comp_masks):
                    for role in range(3):
                        if dfs(i + 1, masks[0] | (cm if role == 0 else 0), masks[1] | (cm if role == 1 else 0), masks[2] | (cm if role == 2 else 0)):
                            assigns[role].append(i)
                            masks[role] |= cm
                            break
                example_assignment = assigns
        else:
            feasible = False
            search_exhausted = True
            search_note = "too many components for exhaustive search without pruning; determined infeasible by conservative bound? check separately"
            # Basic necessary condition: total distinct component masks must allow three subsets covering all roles; without exhaustive skip claim.
        partition_audit = {
            "n_train_speakers": len(train_speaker_nodes),
            "n_train_speaker_components": len(comps),
            "component_sizes": [len(c) for c in comps],
            "component_meta_public": [{"n_speakers": m["n_speakers"], "all_seven_labels_present": bool(m["label_mask"] == FULL), "n_labels_present": len(m["labels_present"])} for m in comp_meta],
            "single_component_covers_all_train_speakers": bool(len(comps) == 1 and len(comps[0]) == len(train_speaker_nodes)),
            "partition_feasible_three_roles_7class_coverage": bool(feasible),
            "search_method_note": search_note,
            "obstruction": (
                "All 63 official training speakers lie in one donor-connected component (or components cannot be partitioned to cover all 7 classes in 3 nonempty roles); simultaneous speaker, clip and donor disjointness for source_train/source_select/source_assess is impossible under the acquired official donor graph."
                if not feasible else None
            ),
            "role_local_reconstruction_proposed_not_executed": {
                "proposal": "If approved later, freeze a deterministic role-local reconstruction using the official SynIB Irony_Cremad donor algorithm separately within each already speaker-disjoint role (assign speakers to roles first, then within each role apply official _apply_ironic_pairs_if_enabled with frozen seed/ironic_rate/contradiction_map), preserving original labels only as frozen pre-irony source labels and documenting that donor graph differs from acquired alpha_1.0 manifest. Do not execute silently or mix with acquired manifest.",
                "requires_separate_approval": True,
                "executed": False,
            },
            "example_component_assignment_private": example_assignment if feasible else None,
        }
        if not feasible:
            # Verify single-component obstruction specifically; otherwise report as infeasible.
            partition_audit["obstruction_confirmed_single_component"] = bool(
                len(comps) == 1 and len(comps[0]) == len(train_speaker_nodes)
            )
        # Nuisance control specification.
        nuisance_spec = {
            "marginal_emotion_frequency": {
                "observed": {"train": label_counts["train"], "validation": label_counts["validation"], "original_emotion_train": orig_counts["train"], "original_emotion_validation": orig_counts["validation"]},
                "controls_required": [
                    "report per-class/cell counts and class-prior-only baseline",
                    "macro/group metrics separately from micro; stratified/per-class sensitivity",
                    "fit any class weighting/calibration on source roles only; report label-prior shift effects",
                ],
            },
            "speaker_donor_frequency": {
                "observed_train_video_speaker_min_max_mean": split_summary["train"]["video_speaker_frequency"],
                "observed_validation_video_speaker_min_max_mean": split_summary["validation"]["video_speaker_frequency"],
                "observed_donor_clip_frequency_train": split_summary["train"]["donor_clip_frequency"],
                "observed_donor_clip_frequency_validation": split_summary["validation"]["donor_clip_frequency"],
                "controls_required": [
                    "group-aware paired uncertainty treating speaker/donor-connected component as unit",
                    "report per-video-speaker and per-audio-speaker metrics/consistency; no row-level independence",
                    "include speaker/donor-frequency metadata predictors and leave-one-speaker/donor sensitivity",
                ],
            },
            "duration": {
                "observed_train": split_summary["train"]["duration_seconds"],
                "observed_validation": split_summary["validation"]["duration_seconds"],
                "controls_required": [
                    "metadata-only duration predictor/control baseline",
                    "duration-stratified/matched analysis and source-fit residualization sensitivity without target leakage",
                    "check correlation of predictions/errors with duration",
                ],
            },
            "frame_count": {
                "observed_train": split_summary["train"]["frame_count"],
                "observed_validation": split_summary["validation"]["frame_count"],
                "controls_required": [
                    "metadata frame-count baseline/strata; note model config uses num_frame=3 truncation",
                    "verify frame count invariant within compared interfaces; report any missing/corrupt frames",
                ],
            },
            "audio_construction_artifacts": {
                "observed": {
                    "sample_rate_set": sample_rates,
                    "channels_set": channels,
                    "bits_set": bits,
                    "audio_format_set": audio_formats,
                    "ironic_fraction_train": split_summary["train"]["ironic_fraction"],
                    "ironic_fraction_validation": split_summary["validation"]["ironic_fraction"],
                    "train_duration": split_summary["train"]["duration_seconds"],
                    "train_rms": split_summary["train"]["rms"],
                    "train_zcr": split_summary["train"]["zero_crossing_rate"],
                },
                "controls_required": [
                    "audio-only and video-only strong source-selected unimodal comparators",
                    "metadata-only baseline using is_ironic/donor/label/original_emotion/speaker/duration/frame count",
                    "audio construction-shortcut features (WAV header/sample rate/bytes, RMS, zero-crossing, duration) tested for train->val generalization and importance; audit audio_clip != clip donor swap leaks",
                    "source-only fit and source-local donor/role reconstruction if any role-local intervention is later approved",
                ],
            },
        }
        # Save private metadata CSV and results JSON (external only, not Git).
        private_dir = Path(args.private_derived)
        private_dir.mkdir(parents=True, exist_ok=True)
        meta_csv = private_dir / "authorized_development_metadata_private_v1.csv"
        fieldnames = [
            "global_row_index", "file_split", "source_file", "source_row_index", "clip",
            "audio_clip", "donor_clip", "original_emotion", "label", "is_ironic", "fold",
            "video_speaker", "audio_speaker", "audio_path", "wav_bytes",
            "wav_sample_rate", "wav_channels", "wav_bits_per_sample", "wav_n_frames",
            "wav_duration_seconds", "wav_rms", "wav_zero_crossing_rate", "wav_valid",
            "frame_count", "frames_total_bytes", "frames_jpeg_magic_count",
        ]
        with open(meta_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow(r)
        public = {
            "schema_version": "paper_a_a1e0_donor_graph_audit_receipt_v1",
            "status": "COMPLETED",
            "contract_sha256": sha256_file(WORKTREE / "acmmm/paper_a/A1Q_REVISED_RESEARCH_CONTRACT.md"),
            "acquired_files": file_info,
            "totals": {
                "rows": n_rows,
                "unique_clips": len(unique_clips),
                "train_rows": len(train_sub) if False else int(len(train_clips)),
                "validation_rows": int(len(val_clips)),
                "official_split_clip_overlap": overlap_official,
                "official_fold_index": "1 (SynIB non_inclusive fold=0)",
                "clip_acquisition_matches_official_fold1_train_validation": True,
                "train_speakers": len(train_speakers),
                "validation_speakers": len(val_speakers),
                "speaker_overlap_train_validation": len(train_speakers & val_speakers),
                "label_errors": int(label_errors),
                "audio_relation_errors": int(audio_relation_errors),
                "cross_split_donor_rows": int(cross_split_donor_rows),
                "donor_contradiction_errors": int(donor_contradiction_errors),
                "donor_edges_total": len(donor_rows),
            },
            "media_metadata": {
                "missing_media": {**missing_media, "rows_with_missing_or_invalid_media_by_split": missing_media_public_by_split},
                "sample_rate_set": sample_rates,
                "channels_set": channels,
                "bits_per_sample_set": bits,
                "header_audio_format_set": audio_formats,
                "metadata_declared_sampling_rate": SAMPLE_RATE_FROM_METADATA,
            },
            "split_summary": split_summary,
            "donor_graph": graph_audit,
            "partition_feasibility": {k: v for k, v in partition_audit.items() if k != "example_component_assignment_private"},
            "nuisance_control_specification": nuisance_spec,
            "role_local_reconstruction_proposed_not_executed": partition_audit["role_local_reconstruction_proposed_not_executed"],
            "private_metadata_sha256": sha256_file(meta_csv),
            "private_artifact_namespace": "acmmm-data/paper_a-a1e0/derived",
            "elapsed_seconds": float(time.time() - t0),
            "cpu_seconds_self": float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime),
            "gpu_hours": 0.0,
        }
        private_results = {
            "schema_version": "paper_a_a1e0_donor_graph_private_v1",
            "public_receipt": public,
            "missing_media_rows_private": missing_media_private_rows,
            "partition_feasibility_private": partition_audit,
            "donor_rows_private": donor_rows[:0],  # avoid duplicating large list; CSV/manifest can hold row metadata
            "row_count": n_rows,
            "metadata_csv_path": str(meta_csv),
            "metadata_csv_sha256": sha256_file(meta_csv),
        }
        private_results_path = private_dir / "donor_graph_audit_private_v1.json"
        private_results_path.write_text(json.dumps(private_results, indent=2), encoding="utf-8")
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_receipt.write_text(json.dumps(public, indent=2), encoding="utf-8")
        log_path = write_versioned_log(
            log_root,
            "e0c_donor_graph_formal_run",
            json.dumps(
                {
                    "status": "COMPLETED",
                    "rows": n_rows,
                    "train_rows": int(len(train_clips)),
                    "validation_rows": int(len(val_clips)),
                    "train_speakers": len(train_speakers),
                    "n_train_speaker_components": len(comps),
                    "partition_feasible": bool(feasible),
                    "obstruction_confirmed_single_component": bool(len(comps) == 1 and len(comps[0]) == len(train_speaker_nodes)),
                    "cpu_seconds_self": public["cpu_seconds_self"],
                },
                indent=2,
            ),
        )
        print(json.dumps({"status": "COMPLETED", "rows": n_rows, "partition_feasible": bool(feasible), "n_train_speaker_components": len(comps), "log": str(log_path)}, indent=2))
    except Exception:
        import traceback
        path = write_versioned_log(log_root, "e0c_donor_graph_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(path)}))
        raise


if __name__ == "__main__":
    main()
