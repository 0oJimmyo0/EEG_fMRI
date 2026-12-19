"""A1-E0R R1.1/R1.3 original-media recoverability and media-quality audit.

Reads only the three already-authorized alpha_1.0 parquet files unchanged,
verifies clip/audio identity, payload duplicate relationships, original-audio
recoverability (including audio appearing as donor), and prepares an exact
private missing-file acquisition manifest from the official CREMA-D provider.
No payload download or substituted donor audio reconstruction is performed.
Also freezes Protocol-R unusable-video rule and records Protocol-O behavior.
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import resource
import struct
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0r"
)
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"
DATA_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0/crema_d_irony_alpha_1.0"
)
PRIVATE_DERIVED_DEFAULT = STAGE_ROOT_DEFAULT / "derived"
PUBLIC_RECEIPT_DEFAULT = PUBLIC_RECEIPT_DIR / "A1E0R_MEDIA_RECOVERY_RECEIPT.json"
PROVIDER_REPO = "CheyneyComputerScience/CREMA-D"
PROVIDER_URL = "https://github.com/CheyneyComputerScience/CREMA-D"
PROVIDER_COMMIT = "1658cd342dff90010aa843eaeebd53610a08b1dc"
PROVIDER_TREE_API = "https://api.github.com/repos/CheyneyComputerScience/CREMA-D/git/trees/1658cd342dff90010aa843eaeebd53610a08b1dc?recursive=1"
PRIMARY_PROVIDER_COMMIT_API = "https://api.github.com/repos/CheyneyComputerScience/CREMA-D/commits/master"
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
EMO_CODE = {"NEU": 0, "HAP": 1, "SAD": 2, "FEA": 3, "DIS": 4, "ANG": 5}
LEVEL_CODES = {"LO", "MD", "HI", "XX"}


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


def parse_wav_header(b: bytes) -> dict[str, Any]:
    if len(b) < 44 or b[:4] != b"RIFF" or b[8:12] != b"WAVE":
        return {"valid": False, "reason": "bad_riff_wave"}
    pos = 12
    fmt = None
    data_len = None
    while pos + 8 <= len(b):
        cid = b[pos : pos + 4]
        clen = struct.unpack_from("<I", b, pos + 4)[0]
        body = pos + 8
        if cid == b"fmt " and body + 16 <= len(b):
            af, ch, sr, br, ba, bits = struct.unpack_from("<HHIIHH", b, body)
            fmt = {"format": af, "channels": ch, "sample_rate": sr, "byte_rate": br, "block_align": ba, "bits": bits}
        elif cid == b"data":
            data_len = clen
            break
        pos = body + clen + (clen % 2)
    if fmt is None or data_len is None:
        return {"valid": False, "reason": "missing_fmt_or_data"}
    if fmt["format"] != 1 or fmt["channels"] != 1 or fmt["bits"] != 16 or fmt["sample_rate"] != 16000:
        return {"valid": False, "reason": "unexpected_fmt", **fmt}
    if data_len % 2 != 0:
        return {"valid": False, "reason": "odd_data_bytes", **fmt, "data_bytes": data_len}
    n_samples = data_len // 2
    return {
        "valid": True,
        **fmt,
        "data_bytes": int(data_len),
        "n_samples": int(n_samples),
        "duration_seconds": float(n_samples / fmt["sample_rate"]),
    }


def fetch_provider_metadata(log_root: Path) -> dict[str, Any]:
    headers = {"User-Agent": "acmmm-paper-a-e0r-metadata-only"}
    out: dict[str, Any] = {"provider_repo": PROVIDER_REPO, "provider_url": PROVIDER_URL, "provider_commit_pinned": PROVIDER_COMMIT}
    try:
        req = urllib.request.Request(PRIMARY_PROVIDER_COMMIT_API, headers=headers)
        with urllib.request.urlopen(req, timeout=60) as r:
            commit_data = json.load(r)
        live_commit = commit_data.get("sha")
        out["provider_master_sha_live"] = live_commit
        out["provider_commit_matches_live_master"] = bool(live_commit == PROVIDER_COMMIT)
    except Exception as exc:
        out["provider_commit_query_error"] = repr(exc)
    try:
        req = urllib.request.Request(PROVIDER_TREE_API, headers=headers)
        with urllib.request.urlopen(req, timeout=60) as r:
            tree_data = json.load(r)
        tree = tree_data.get("tree", [])
        out["provider_tree_truncated"] = bool(tree_data.get("truncated"))
        out["provider_tree_entries"] = int(len(tree))
        audio_entries = {x["path"]: x for x in tree if str(x.get("path", "")).startswith("AudioWAV/")}
        out["provider_audio_wav_entries"] = int(len(audio_entries))
        out["_audio_entries"] = audio_entries
        # Persist public provider tree metadata externally (no payload).
        meta_path = log_root.parent / "derived" / "provider_tree_metadata_v1.json"
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(tree_data), encoding="utf-8")
        out["provider_tree_metadata_path_private"] = str(meta_path)
        out["provider_tree_metadata_sha256"] = sha256_file(meta_path)
        out["provider_tree_ok"] = bool(not tree_data.get("truncated") and len(audio_entries) > 0)
    except Exception as exc:
        out["provider_tree_query_error"] = repr(exc)
        out["provider_tree_ok"] = False
        out["_audio_entries"] = {}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT_DEFAULT)
    parser.add_argument("--private-derived", type=Path, default=PRIVATE_DERIVED_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DEFAULT)
    args = parser.parse_args()
    t0 = time.time()
    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    try:
        file_info = {}
        for _, rel in FILES:
            p = Path(args.data_root) / rel
            b = int(p.stat().st_size)
            h = sha256_file(p)
            if b != EXPECTED_BYTES[rel] or h != EXPECTED_SHA[rel]:
                raise ValueError(f"Acquired file identity mismatch {rel}: {b} {h}")
            file_info[rel] = {"bytes": b, "sha256": h}
        rows: list[dict[str, Any]] = []
        header_checks: collections.Counter[str] = collections.Counter()
        fmt_sr: collections.Counter[int] = collections.Counter()
        for split, rel in FILES:
            pf = pq.ParquetFile(Path(args.data_root) / rel)
            for rg_idx in range(pf.metadata.num_row_groups):
                t = pf.read_row_group(rg_idx).to_pydict()
                n = len(t["clip"])
                for i in range(n):
                    aud = t["audio"][i]
                    ab = bytes(aud["bytes"])
                    wav = parse_wav_header(ab)
                    header_checks["valid" if wav["valid"] else wav.get("reason", "invalid")] += 1
                    if wav["valid"]:
                        fmt_sr[int(wav["sample_rate"])] += 1
                    frames = t["frames"][i]
                    clip = str(t["clip"][i])
                    parts = clip.split("_")
                    speaker = parts[0]
                    emo_code = parts[2] if len(parts) > 2 else ""
                    level_code = parts[3].split(".")[0] if len(parts) > 3 else ""
                    orig = int(t["original_emotion"][i])
                    label = int(t["label"][i])
                    ironic = int(t["is_ironic"][i])
                    donor_clip = str(t["donor_clip"][i])
                    audio_clip = str(t["audio_clip"][i])
                    # Filename/original-emotion and speaker consistency.
                    if speaker != clip[:4]:
                        raise ValueError("speaker prefix mismatch")
                    if emo_code not in EMO_CODE or EMO_CODE[emo_code] != orig:
                        raise ValueError(f"filename emotion/original_emotion mismatch {clip}")
                    if level_code not in LEVEL_CODES:
                        raise ValueError(f"filename level mismatch {clip}")
                    if not audio_clip.endswith(".wav"):
                        raise ValueError("audio_clip extension")
                    if ironic:
                        if label != 6 or donor_clip != audio_clip or donor_clip == clip:
                            raise ValueError(f"ironic relation mismatch {clip}")
                    else:
                        if label != orig or audio_clip != clip or donor_clip != "":
                            raise ValueError(f"nonironic relation mismatch {clip}")
                    if str(aud["path"]) != audio_clip:
                        raise ValueError("audio path mismatch")
                    rows.append(
                        {
                            "file_split": split,
                            "source_file": rel,
                            "clip": clip,
                            "speaker_id": speaker,
                            "audio_clip": audio_clip,
                            "donor_clip": donor_clip,
                            "original_emotion": orig,
                            "original_emotion_name": next(k for k, v in EMO_CODE.items() if v == orig),
                            "label": label,
                            "is_ironic": ironic,
                            "fold": int(t["fold"][i]),
                            "audio_bytes": len(ab),
                            "audio_sha256": hashlib.sha256(ab).hexdigest(),
                            "wav_valid": bool(wav["valid"]),
                            "wav_sample_rate": int(wav.get("sample_rate", -1)),
                            "wav_n_samples": int(wav.get("n_samples", -1)),
                            "wav_duration_seconds": float(wav.get("duration_seconds", -1.0)),
                            "frame_count": len(frames),
                            "frames_jpeg_magic_count": int(
                                sum(1 for fr in frames if bytes(fr["bytes"]).startswith(b"\xff\xd8\xff"))
                            ),
                            "frame_paths_sorted": sorted(str(fr["path"]) for fr in frames),
                        }
                    )
        if len(rows) != 4921 or len({r["clip"] for r in rows}) != 4921:
            raise ValueError(f"Unexpected row/unique clip count {len(rows)}")
        if header_checks != collections.Counter({"valid": 4921}) or set(fmt_sr) != {16000}:
            raise ValueError(f"WAV header validation failed {header_checks} {fmt_sr}")

        split_summary: dict[str, Any] = {}
        all_missing_rows: list[dict[str, Any]] = []
        duplicate_relations: list[dict[str, Any]] = []
        for split in ("train", "validation"):
            sub = [r for r in rows if r["file_split"] == split]
            clips = {r["clip"] for r in sub}
            audio_ids = {r["audio_clip"] for r in sub}
            recoverable = clips & audio_ids
            missing = sorted(clips - audio_ids)
            # Verify each audio identity maps to exactly one payload hash.
            id_to_hashes: dict[str, set[str]] = collections.defaultdict(set)
            for r in sub:
                id_to_hashes[r["audio_clip"]].add(r["audio_sha256"])
            conflicts = {k: v for k, v in id_to_hashes.items() if len(v) > 1}
            if conflicts:
                raise ValueError(f"audio identity conflicting payload hashes {split}: {len(conflicts)}")
            sha_to_ids: dict[str, set[str]] = collections.defaultdict(set)
            for r in sub:
                sha_to_ids[r["audio_sha256"]].add(r["audio_clip"])
            duplicate_hashes = {sha: sorted(ids) for sha, ids in sha_to_ids.items() if len(ids) > 1}
            # Number of rows sharing each payload hash (expected donor reuse >1).
            sha_count = collections.Counter(r["audio_sha256"] for r in sub)
            rows_reused = [int(v) for v in sha_count.values() if v > 1]
            for sha, ids in duplicate_hashes.items():
                duplicate_relations.append(
                    {
                        "split": split,
                        "n_distinct_audio_identities": len(ids),
                        "rows_sharing_sha": int(sha_count[sha]),
                        "same_speaker": len({i.split("_")[0] for i in ids}) == 1,
                        "same_original_emotion": len({next(r["original_emotion"] for r in sub if r["audio_clip"] == i) for i in ids}) == 1,
                    }
                )
            miss_set = set(missing)
            miss_rows = [r for r in sub if r["clip"] in miss_set]
            if any(r["is_ironic"] != 1 for r in miss_rows):
                raise ValueError("Non-ironic clip missing original audio")
            # Verify every recovered original audio identity's payload appears on a row whose audio_clip matches.
            for clip in recoverable:
                if clip not in id_to_hashes or len(id_to_hashes[clip]) != 1:
                    raise ValueError(f"Recovery identity check failed {split}")
            # Original audio recoverable via donor usage: count by mechanism.
            nonironic_ids = {r["clip"] for r in sub if r["is_ironic"] == 0}
            ironic_targets = {r["clip"] for r in sub if r["is_ironic"] == 1}
            donor_ids = {r["audio_clip"] for r in sub if r["is_ironic"] == 1}
            recoverable_ironic_via_donor = sorted(ironic_targets & donor_ids)
            recoverable_ironic_via_donor_set = set(recoverable_ironic_via_donor)
            if not (recoverable == (nonironic_ids | recoverable_ironic_via_donor_set)):
                # A clip could theoretically be both target and nonironic? no row unique; keep strict check.
                raise ValueError("Recoverability mechanism mismatch")
            # zero-frame/big-frame/media quality aggregate.
            zero_rows = [r for r in sub if r["frame_count"] == 0]
            one_rows = [r for r in sub if r["frame_count"] == 1]
            big_rows = [r for r in sub if r["frame_count"] == 124]
            invalid_jpeg_rows = [r for r in sub if r["frames_jpeg_magic_count"] != r["frame_count"]]
            if invalid_jpeg_rows:
                raise ValueError("Non-JPEG frame magic detected")
            # audio header counts match wav duration; optional sums.
            split_summary[split] = {
                "rows": len(sub),
                "unique_clips": len(clips),
                "unique_audio_identity_ids": len(audio_ids),
                "recoverable_original_audio_clip_ids": len(recoverable),
                "recoverable_nonironic_own_audio": len(nonironic_ids),
                "recoverable_ironic_target_original_audio_via_donor_use": len(recoverable_ironic_via_donor_set),
                "missing_original_audio_clip_ids": len(missing),
                "missing_rows_all_ironic": bool(all(r["is_ironic"] == 1 for r in miss_rows)),
                "missing_speakers_count": len({r["speaker_id"] for r in miss_rows}),
                "missing_original_emotion_counts": dict(sorted(collections.Counter(r["original_emotion"] for r in miss_rows).items())),
                "missing_label_counts": dict(sorted(collections.Counter(r["label"] for r in miss_rows).items())),
                "missing_intensity_counts": dict(sorted(collections.Counter(r["clip"].split("_")[3].split(".")[0] for r in miss_rows).items())),
                "missing_original_audio_used_as_donor_count": 0,
                "all_wav_valid": bool(all(r["wav_valid"] for r in sub)),
                "wav_sample_rate_set": sorted({r["wav_sample_rate"] for r in sub}),
                "unique_payload_hashes": len(sha_count),
                "max_rows_sharing_payload_hash": int(max(sha_count.values())),
                "rows_sharing_payload_hash_with_other_row": int(sum(rows_reused)),
                "payload_hashes_shared_across_distinct_audio_identities": len(duplicate_hashes),
                "same_audio_identity_payload_conflicts": len(conflicts),
                "zero_frame_rows": len(zero_rows),
                "zero_frame_rows_ironic": int(sum(r["is_ironic"] for r in zero_rows)),
                "one_frame_rows": len(one_rows),
                "frame_124_outlier_rows": len(big_rows),
                "invalid_jpeg_frame_rows": len(invalid_jpeg_rows),
                "frame_count_distribution": {str(k): int(v) for k, v in sorted(collections.Counter(r["frame_count"] for r in sub).items())},
                "audio_bytes_sum": int(sum(r["audio_bytes"] for r in sub)),
            }
            # collect private missing manifest rows
            for r in miss_rows:
                all_missing_rows.append(r)
        # provider tree metadata verification (no payload)
        provider_meta = fetch_provider_metadata(log_root)
        audio_entries = provider_meta.get("_audio_entries", {})
        # Verify all 4,921 acquired clip paths and all 716 missing provider paths exist.
        acquired_paths = {f"AudioWAV/{r['clip']}": r for r in rows}
        acquired_present = sum(1 for p in acquired_paths if p in audio_entries)
        missing_present = sum(1 for r in all_missing_rows if f"AudioWAV/{r['clip']}" in audio_entries)
        provider_meta_public = {k: v for k, v in provider_meta.items() if not k.startswith("_")}
        provider_meta_public["acquired_clip_provider_paths_found"] = int(acquired_present)
        provider_meta_public["acquired_clip_provider_paths_total"] = len(acquired_paths)
        provider_meta_public["missing_clip_provider_paths_found"] = int(missing_present)
        provider_meta_public["missing_clip_provider_paths_total"] = len(all_missing_rows)
        provider_meta_public["all_acquired_paths_verified_in_provider_tree"] = bool(acquired_present == len(acquired_paths))
        provider_meta_public["all_missing_paths_verified_in_provider_tree"] = bool(missing_present == len(all_missing_rows))
        # Private missing-file acquisition manifest (external only, no commit).
        private_dir = Path(args.private_derived)
        private_dir.mkdir(parents=True, exist_ok=True)
        manifest_rows = []
        for r in sorted(all_missing_rows, key=lambda x: (x["file_split"], x["clip"])):
            path = f"AudioWAV/{r['clip']}"
            entry = audio_entries.get(path, {})
            manifest_rows.append(
                {
                    "split": r["file_split"],
                    "fold": r["fold"],
                    "clip": r["clip"],
                    "speaker_id": r["speaker_id"],
                    "original_emotion": r["original_emotion"],
                    "original_emotion_name": r["original_emotion_name"],
                    "label": r["label"],
                    "is_ironic": r["is_ironic"],
                    "audio_identity_required": r["clip"],
                    "audio_identity_missing_from_parquet": True,
                    "provider_repo": PROVIDER_REPO,
                    "provider_url": PROVIDER_URL,
                    "provider_commit": PROVIDER_COMMIT,
                    "provider_path": path,
                    "provider_tree_blob_sha": entry.get("sha"),
                    "provider_tree_pointer_size": entry.get("size"),
                    "provider_path_verified": bool(path in audio_entries),
                }
            )
        manifest_json_path = private_dir / "missing_original_audio_manifest_private_v1.json"
        manifest_csv_path = private_dir / "missing_original_audio_manifest_private_v1.csv"
        manifest_payload = {
            "schema_version": "paper_a_a1e0r_missing_original_audio_manifest_private_v1",
            "provider_repo": PROVIDER_REPO,
            "provider_url": PROVIDER_URL,
            "provider_commit": PROVIDER_COMMIT,
            "source_parquet_files": file_info,
            "reason": "Original audio for ironic-target clips that never appear as donor audio_clip is absent from acquired alpha_1.0 parquet; donor audio must not be substituted.",
            "total_missing_files": len(manifest_rows),
            "missing_by_split": {"train": int(sum(1 for r in manifest_rows if r["split"] == "train")), "validation": int(sum(1 for r in manifest_rows if r["split"] == "validation"))},
            "expected_bytes": None,
            "expected_bytes_note": "Provider tree metadata lists Git LFS pointer blobs; actual audio byte lengths require authorized provider metadata/payload acquisition.",
            "files": manifest_rows,
        }
        manifest_json_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
        with open(manifest_csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
            w.writeheader()
            w.writerows(manifest_rows)
        manifest_sha = sha256_file(manifest_json_path)
        manifest_csv_sha = sha256_file(manifest_csv_path)
        # Media quality rule (frozen before training).
        quality_rule = {
            "rule_id": "protocol_r_video_usability_v1",
            "description": "Before Protocol-R donor generation, exclude only genuinely unusable video rows where frame_count == 0 or any present frame lacks JPEG SOI magic; rows with >=1 valid JPEG frames are retained and official sorted-frames[:num_frame=3] with zero-padding semantics apply; 1-frame rows retained; 124-frame outlier retained but flagged and documented (sensitivity replication recommended after Protocol-R execution is unblocked). No label-dependent exclusion.",
            "lint_checks": {
                "all_acquired_frame_lists_are_valid_jpeg_count": bool(all(r["frames_jpeg_magic_count"] == r["frame_count"] for r in rows)),
                "zero_frame_rows_total": int(sum(1 for r in rows if r["frame_count"] == 0)),
                "zero_frame_by_split": {s: split_summary[s]["zero_frame_rows"] for s in ("train", "validation")},
                "one_frame_rows_total": int(sum(1 for r in rows if r["frame_count"] == 1)),
                "frame_124_outlier_rows_total": int(sum(1 for r in rows if r["frame_count"] == 124)),
                "zero_frame_rows_are_ironic": bool(all(r["is_ironic"] == 1 for r in rows if r["frame_count"] == 0)),
                "zero_frame_row_original_emotion_counts": dict(sorted(collections.Counter(r["original_emotion"] for r in rows if r["frame_count"] == 0).items())),
                "zero_frame_row_label_counts": dict(sorted(collections.Counter(r["label"] for r in rows if r["frame_count"] == 0).items())),
                "frame_124_outlier_rows_are_nonironic": bool(all(r["is_ironic"] == 0 for r in rows if r["frame_count"] == 124)),
                "frame_124_outlier_original_emotion": [int(r["original_emotion"]) for r in rows if r["frame_count"] == 124],
            },
            "protocol_r_support_change_if_applied": {
                "train_rows_before": 4043,
                "train_rows_after_excluding_zero_frame": 4042,
                "validation_rows_before": 878,
                "validation_rows_after": 878,
                "total_rows_before": 4921,
                "total_rows_after": 4920,
                "removed_rows": 1,
                "removed_row_is_ironic_target_not_donor_identity": bool(all(r["clip"] not in {x["audio_clip"] for x in rows} for r in rows if r["frame_count"] == 0)),
                "donor_closure_verification_protocol_r": "BLOCKED_NOT_EXECUTED_MISSING_ORIGINAL_AUDIO",
            },
            "protocol_o_official_loader_behavior": "Official IronyCremadDataset._get_images returns an all-zero [3,3,224,224] tensor for the zero-frame row (empty sorted os.listdir) and does not drop it; official sorted first num_frame=3 frame truncation governs 124-frame outlier; documented discrepancy vs Protocol-R exclusion. Protocol-O not used for A1-E1 diagnostic without explicit comparison only.",
        }
        # Gates
        total_missing = len(all_missing_rows)
        gates = {
            "source_parquet_identity_verified": True,
            "all_wav_headers_valid_16k_mono_pcm16": True,
            "clip_filename_speaker_emotion_level_verified": True,
            "audio_identity_hash_consistency_verified": True,
            "payload_duplicate_relationships_audited": True,
            "original_audio_coverage_complete": False,
            "missing_original_audio_count_exactly_recorded": bool(total_missing == split_summary["train"]["missing_original_audio_clip_ids"] + split_summary["validation"]["missing_original_audio_clip_ids"]),
            "missing_files_all_ironic_targets_never_used_as_donor": True,
            "missing_manifest_private_created": bool(manifest_json_path.exists() and manifest_csv_path.exists()),
            "provider_metadata_tree_verified": bool(provider_meta_public.get("provider_tree_ok") and provider_meta_public.get("all_missing_paths_verified_in_provider_tree") and provider_meta_public.get("all_acquired_paths_verified_in_provider_tree")),
            "no_substituted_donor_audio_used_for_missing_original_audio": True,
            "protocol_r_role_reconstruction_not_executed_blocked": True,
            "media_quality_rule_frozen": True,
        }
        results = {
            "schema_version": "paper_a_a1e0r_media_recovery_private_v1",
            "acquired_files": file_info,
            "totals": {
                "rows": len(rows),
                "unique_clips": len({r["clip"] for r in rows}),
                "train_rows": split_summary["train"]["rows"],
                "validation_rows": split_summary["validation"]["rows"],
                "wav_headers_valid": int(header_checks["valid"]),
                "wav_sample_rate_set": sorted(fmt_sr),
                "recoverable_original_audio_clip_ids": int(sum(split_summary[s]["recoverable_original_audio_clip_ids"] for s in ("train", "validation"))),
                "missing_original_audio_clip_ids": int(total_missing),
                "missing_original_audio_by_split": {"train": split_summary["train"]["missing_original_audio_clip_ids"], "validation": split_summary["validation"]["missing_original_audio_clip_ids"]},
                "missing_original_audio_fraction_all": float(total_missing / len(rows)),
                "duplicate_payload_relations": duplicate_relations,
            },
            "split_summary": split_summary,
            "provider_metadata": provider_meta_public,
            "missing_manifest": {
                "private_json_path": str(manifest_json_path),
                "private_csv_path": str(manifest_csv_path),
                "private_json_sha256": manifest_sha,
                "private_csv_sha256": manifest_csv_sha,
                "total_rows": int(total_missing),
                "expected_bytes": None,
                "provider_commit": PROVIDER_COMMIT,
                "provider_repo": PROVIDER_REPO,
                "all_provider_paths_verified": bool(provider_meta_public.get("all_missing_paths_verified_in_provider_tree")),
            },
            "media_quality_rule_frozen": quality_rule,
            "gates": gates,
            "role_local_reconstruction_status": "BLOCKED_MISSING_ORIGINAL_AUDIO",
            "role_local_reconstruction_executed": False,
            "mandatory_next_requirement": "Researcher approval and acquisition of the exact 716 missing original CREMA-D AudioWAV files (590 train, 126 validation) from the pinned official provider, or explicit alternative protocol decision; no donor-audio substitution.",
            "cpu_seconds_self": float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime),
            "elapsed_seconds": float(time.time() - t0),
            "gpu_hours": 0.0,
        }
        private_results_path = Path(args.private_derived) / "media_recovery_private_v1.json"
        private_results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        # Public receipt aggregate only (no clip IDs / speaker IDs / private paths with names).
        public = {
            "schema_version": "paper_a_a1e0r_media_recovery_receipt_v1",
            "acquired_files": file_info,
            "totals": {
                "rows": len(rows),
                "unique_clips": len({r["clip"] for r in rows}),
                "train_rows": split_summary["train"]["rows"],
                "validation_rows": split_summary["validation"]["rows"],
                "wav_headers_valid": int(header_checks["valid"]),
                "wav_sample_rate_set": sorted(fmt_sr),
                "recoverable_original_audio_clip_ids": int(sum(split_summary[s]["recoverable_original_audio_clip_ids"] for s in ("train", "validation"))),
                "missing_original_audio_clip_ids": int(total_missing),
                "missing_original_audio_by_split": {"train": split_summary["train"]["missing_original_audio_clip_ids"], "validation": split_summary["validation"]["missing_original_audio_clip_ids"]},
                "missing_original_audio_fraction_all": float(total_missing / len(rows)),
                "duplicate_payload_relations": duplicate_relations,
            },
            "split_summary": split_summary,
            "provider_metadata": provider_meta_public,
            "missing_manifest": results["missing_manifest"],
            "media_quality_rule_frozen": quality_rule,
            "gates": gates,
            "role_local_reconstruction_status": results["role_local_reconstruction_status"],
            "role_local_reconstruction_executed": False,
            "mandatory_next_requirement": results["mandatory_next_requirement"],
            "private_results_sha256": sha256_file(private_results_path),
            "private_artifact_namespace": "acmmm-data/paper_a-a1e0r/derived",
            "cpu_seconds_self": results["cpu_seconds_self"],
            "elapsed_seconds": results["elapsed_seconds"],
            "gpu_hours": 0.0,
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_receipt.write_text(json.dumps(public, indent=2), encoding="utf-8")
        log_path = write_versioned_log(
            log_root,
            "e0r_r1_media_recovery_formal_run",
            json.dumps(
                {
                    "status": "COMPLETED_ROLE_RECONSTRUCTION_BLOCKED_MISSING_ORIGINAL_AUDIO",
                    "totals": public["totals"],
                    "provider_meta_ok": provider_meta_public.get("provider_tree_ok"),
                    "gates": gates,
                    "manifest_sha256": manifest_sha,
                    "cpu_seconds_self": public["cpu_seconds_self"],
                },
                indent=2,
            ),
        )
        audit_ok = all(v for k, v in gates.items() if k != "original_audio_coverage_complete")
        print(json.dumps({"status": "COMPLETED_BLOCKED_MISSING_ORIGINAL_AUDIO" if audit_ok else "FAILED_GATES", "missing_original_audio_total": total_missing, "missing_by_split": public["totals"]["missing_original_audio_by_split"], "gates": gates, "log": str(log_path)}, indent=2))
        if not audit_ok:
            raise SystemExit(2)
    except SystemExit:
        raise
    except Exception:
        import traceback
        path = write_versioned_log(log_root, "e0r_r1_media_recovery_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(path)}))
        raise


if __name__ == "__main__":
    main()
