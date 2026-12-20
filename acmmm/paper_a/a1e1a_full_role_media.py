"""A1-E1A full Protocol R role media materialization for frozen feature extraction.

Runs only after full backbone training technical verification. Reuses already
materialized source_train/source_select media via hardlinks/copies and extracts
the remaining authorized source_assess/development_assess original media from
the already-acquired parquet files and selectively acquired missing WAVs.
Builds deterministic official-loader-compatible role assets and verifies exact
role order, six-class original labels, and Protocol R reconstructed donor audio
pairings with ironic_rate=1.0/seed109 independently per role. No confirmation or
test data is accessed; no scoring/metrics are computed.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import pickle
import resource
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from easydict import EasyDict

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e1a"
)
E0R2_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0r2"
)
SYNIB_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1q/refs/SynIB"
)
E0_ROOT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0"
)
DATA_ROOT_DEFAULT = E0_ROOT / "crema_d_irony_alpha_1.0"
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"
FILES = [
    ("train", "alpha_1.0/train-00000-of-00002.parquet"),
    ("train", "alpha_1.0/train-00001-of-00002.parquet"),
    ("validation", "alpha_1.0/validation-00000-of-00001.parquet"),
]
EXPECTED_SHA = {
    "alpha_1.0/train-00000-of-00002.parquet": "bceadde2685db85ae7207c0ce2b8dda3633ead1a866001630f4a2487e986e332",
    "alpha_1.0/train-00001-of-00002.parquet": "325e605a6967b1d7a1557d73a944875b9fdf9dcd57d866ecc7026a8c4d8bc53e",
    "alpha_1.0/validation-00000-of-00001.parquet": "ee698b35aabc65647fb8d98201435b03e8cd41a0fd901e235e1a9d5a30a41c0f",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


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
        return {"valid": False}
    pos = 12
    fmt = None
    data_len = None
    while pos + 8 <= len(b):
        cid = b[pos : pos + 4]
        clen = struct.unpack_from("<I", b, pos + 4)[0]
        body = pos + 8
        if cid == b"fmt " and body + 16 <= len(b):
            af, ch, sr, br, ba, bits = struct.unpack_from("<HHIIHH", b, body)
            fmt = (af, ch, sr, bits)
        elif cid == b"data":
            data_len = int(clen)
            break
        pos = body + clen + (clen % 2)
    if fmt is None or data_len is None:
        return {"valid": False}
    af, ch, sr, bits = fmt
    return {"valid": bool(af == 1 and ch == 1 and sr == 16000 and bits == 16 and data_len > 0 and data_len % 2 == 0), "sample_rate": sr, "channels": ch, "bits": bits, "n_samples": data_len // 2, "duration_seconds": float((data_len // 2) / 16000.0)}


def link_or_copy(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        raise FileExistsError(dst)
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--e0r2-root", type=Path, default=E0R2_ROOT_DEFAULT)
    parser.add_argument("--synib-root", type=Path, default=SYNIB_ROOT_DEFAULT)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--media-out", type=Path, default=STAGE_ROOT_DEFAULT / "role_dataset/full_media_v1")
    parser.add_argument("--assets-out", type=Path, default=STAGE_ROOT_DEFAULT / "role_dataset/full_role_assets_v1")
    parser.add_argument("--private-out", type=Path, default=STAGE_ROOT_DEFAULT / "reference_v1/full_role_media_private_v1.json")
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E1A_FULL_ROLE_MEDIA_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    try:
        from acmmm.paper_a import a1e1a_train_launcher as launcher
        from acmmm.paper_a import a1e1a_pre_training_freeze as freeze
        stage = Path(args.stage_root)
        e0r2 = Path(args.e0r2_root)
        synib_root = Path(args.synib_root)
        # Full training verification receipt must exist and pass first.
        ver_path = PUBLIC_RECEIPT_DIR / "A1E1A_BACKBONE_TRAINING_VERIFICATION_RECEIPT.json"
        if not ver_path.is_file() or not json.loads(ver_path.read_text()).get("all_checks_passed"):
            raise ValueError("Full backbone training technical verification must pass before assessment media access")
        media_out = Path(args.media_out)
        assets_out = Path(args.assets_out)
        if media_out.exists() and any(media_out.iterdir()):
            raise ValueError(f"Refusing non-empty media output {media_out}")
        if assets_out.exists() and any(assets_out.iterdir()):
            raise ValueError(f"Refusing non-empty assets output {assets_out}")
        protocol_path = e0r2 / "role_dataset/protocol_r_role_manifest_private_v1.json"
        protocol_sha = sha256_file(protocol_path)
        protocol = json.loads(protocol_path.read_text())
        roles = ["source_train", "source_select", "source_assess", "development_assess"]
        rows_by_role = {r: sorted([x for x in protocol["rows"] if x["role"] == r], key=lambda z: int(z["row_index_in_role"])) for r in roles}
        expected_counts = {"source_train": 2753, "source_select": 628, "source_assess": 661, "development_assess": 878}
        if {r: len(rows_by_role[r]) for r in roles} != expected_counts:
            raise ValueError("Role counts mismatch")
        all_rows = [r for role in roles for r in rows_by_role[role]]
        all_clips = {r["video_clip_id"] for r in all_rows}
        if len(all_clips) != 4920:
            raise ValueError("Expected 4920 unique retained clip identities")
        # Load E0R2 source-only private materialization receipt.
        data_priv_path = e0r2 / "reference_v1/probe_data_materialization_private_v1.json"
        data_priv = json.loads(data_priv_path.read_text())
        data_pub = json.loads((PUBLIC_RECEIPT_DIR / "A1E0R2_PROBE_DATA_RECEIPT.json").read_text())
        if sha256_file(data_priv_path) != data_pub["private_results_sha256"]:
            raise ValueError("Probe data private receipt hash mismatch")
        source_media_root = Path(data_priv["media_root"])
        source_items = {x["video_clip_id"] for x in rows_by_role["source_train"] + rows_by_role["source_select"]}
        assess_items = {x["video_clip_id"] for x in rows_by_role["source_assess"] + rows_by_role["development_assess"]}
        if source_items & assess_items or source_items | assess_items != all_clips:
            raise ValueError("Source/assessment clip disjointness/union mismatch")
        acquire_dir = e0r2 / "missing_audio_716"
        (media_out / "AudioWAV").mkdir(parents=True, exist_ok=True)
        (media_out / "Image-01-FPS").mkdir(parents=True, exist_ok=True)
        (media_out / "Face_features").mkdir(parents=True, exist_ok=True)
        # Link/copy existing source-role media (hardlinks share disk blocks; fallback copy).
        link_counts = collections.Counter()
        for sub in ("AudioWAV", "Image-01-FPS", "Face_features"):
            src_sub = source_media_root / sub
            for p in sorted(x for x in src_sub.rglob("*") if x.is_file()):
                rel = p.relative_to(src_sub)
                dst = media_out / sub / rel
                link_counts[link_or_copy(p, dst)] += 1
        # Extract assessment-role original audio and video frames from authorized acquired parquet/acquired WAVs.
        rows_needed = {**{x["video_clip_id"]: x for x in rows_by_role["source_assess"]}, **{x["video_clip_id"]: x for x in rows_by_role["development_assess"]}}
        if set(rows_needed) != assess_items:
            raise ValueError("Assessment row map mismatch")
        written_audio: dict[str, str] = {}
        written_audio_kind = collections.Counter()
        acquired_needed = {c for c in assess_items if rows_needed[c]["original_audio_kind"] == "provider_selective_missing_audio"}
        for c in sorted(acquired_needed):
            src = acquire_dir / c
            if not src.is_file():
                raise FileNotFoundError(f"Missing acquired WAV {c}")
            b = src.read_bytes()
            w = parse_wav_header(b)
            if not w["valid"] or sha256_bytes(b) != rows_needed[c]["original_audio_sha256"]:
                raise ValueError("Assessment acquired original audio invalid/hash mismatch")
            dst = media_out / "AudioWAV" / c
            if dst.exists():
                raise FileExistsError(dst)
            dst.write_bytes(b)
            written_audio[c] = "provider_selective_missing_audio"
            written_audio_kind["provider_selective_missing_audio"] += 1
        # Stream parquet rows for recovered assessment original audio and assessment video frames.
        recovered_needed = assess_items - acquired_needed
        frame_counts: dict[str, int] = {}
        for split, rel in FILES:
            p = Path(args.data_root) / rel
            if sha256_file(p) != EXPECTED_SHA[rel]:
                raise ValueError(f"Parquet hash mismatch {rel}")
            pf = pq.ParquetFile(p)
            for rg in range(pf.metadata.num_row_groups):
                t = pf.read_row_group(rg).to_pydict()
                for i in range(len(t["clip"])):
                    clip = str(t["clip"][i])
                    audio_clip = str(t["audio_clip"][i])
                    if audio_clip in recovered_needed and audio_clip not in written_audio:
                        # Must correspond to an assessment row target original audio identity.
                        if audio_clip not in rows_needed:
                            raise ValueError("Recovered assessment audio identity not in assessment roles")
                        ab = bytes(t["audio"][i]["bytes"])
                        w = parse_wav_header(ab)
                        if not w["valid"] or sha256_bytes(ab) != rows_needed[audio_clip]["original_audio_sha256"]:
                            raise ValueError("Recovered original audio invalid/hash mismatch")
                        dst = media_out / "AudioWAV" / audio_clip
                        if dst.exists():
                            raise FileExistsError(dst)
                        dst.write_bytes(ab)
                        written_audio[audio_clip] = "parquet_recovered_original_audio"
                        written_audio_kind["parquet_recovered_original_audio"] += 1
                    if clip in assess_items and clip not in frame_counts:
                        frames = t["frames"][i]
                        if len(frames) == 0:
                            raise ValueError("Zero-frame assessment row")
                        uid = clip.rsplit(".wav", 1)[0]
                        vdir = media_out / "Image-01-FPS" / uid
                        vdir.mkdir(parents=True, exist_ok=True)
                        for fr in frames:
                            fb = bytes(fr["bytes"])
                            if not fb.startswith(b"\xff\xd8\xff"):
                                raise ValueError("Non-JPEG frame in assessment target")
                            fp = vdir / str(fr["path"])
                            if fp.exists():
                                raise FileExistsError(fp)
                            fp.write_bytes(fb)
                        frame_counts[clip] = len(frames)
                del t
        if set(written_audio) != assess_items or set(frame_counts) != assess_items:
            raise ValueError(f"Assessment materialization incomplete audio={len(written_audio)} frames={len(frame_counts)} expected={len(assess_items)}")
        # Face placeholders for assessment clips.
        for clip in sorted(assess_items):
            uid = clip.rsplit(".wav", 1)[0]
            np.save(media_out / "Face_features" / f"{uid}.npy", np.zeros((1, 1), dtype=np.float32))
        # Verify complete sets and all original audio hashes/headers.
        audio_files = {p.name for p in (media_out / "AudioWAV").glob("*.wav")}
        video_dirs = {p.name for p in (media_out / "Image-01-FPS").iterdir() if p.is_dir()}
        face_files = {p.name for p in (media_out / "Face_features").glob("*.npy")}
        expected_uids = {c.rsplit(".wav", 1)[0] for c in all_clips}
        if audio_files != all_clips or len(audio_files) != 4920 or video_dirs != expected_uids or len(video_dirs) != 4920 or face_files != {u + ".npy" for u in expected_uids} or len(face_files) != 4920:
            raise ValueError("Full role media set mismatch")
        audio_hash_checks = 0
        durations = []
        for r in all_rows:
            p = media_out / "AudioWAV" / r["video_clip_id"]
            b = p.read_bytes()
            w = parse_wav_header(b)
            if not w["valid"] or sha256_bytes(b) != r["original_audio_sha256"]:
                raise ValueError("Full role original audio hash/validity mismatch")
            durations.append(w["duration_seconds"])
            audio_hash_checks += 1
        # Build role assets roots and verify official dataset reconstruction of Protocol R pairings.
        launcher.install_runtime_shims()
        components = freeze.load_official_components(synib_root, launcher)
        dl = components["dl"]
        norm_path = Path(data_priv["source_train_only_wav_norm_path"])
        role_verification: dict[str, Any] = {}
        assets_summary = {}
        for role in roles:
            role_dir = assets_out / role
            (role_dir / "metadata").mkdir(parents=True, exist_ok=True)
            (role_dir / "norms").mkdir(parents=True, exist_ok=True)
            rr = rows_by_role[role]
            clips = [x["video_clip_id"] for x in rr]
            split = {"1": {"train": [], "val": [f"{c}-0" for c in clips], "test": []}}
            split_path = role_dir / "metadata" / "data_splits_val.pkl"
            split_path.write_text(json.dumps(split), encoding="utf-8")
            (role_dir / "metadata" / "normalization_audio.pkl").write_text(json.dumps({"total": {"mean": 0.0, "std": 1.0}, "per_req": {"mean": [0.0], "std": [1.0]}, "used_by_frozen_config": False}), encoding="utf-8")
            cfg = EasyDict({
                "training_params": {"seed": 109},
                "dataset": {
                    "assets_root": str(role_dir),
                    "data_roots": str(media_out),
                    "norm_wav_path": str(norm_path),
                    "norm": False,
                    "return_data": {"video": True, "spectrogram": True, "audio": False, "face": False},
                    "data_split": {"method": "non_inclusive", "fold": 0},
                    "fps": 1,
                    "sampling_rate": 22050,
                    "num_frame": 3,
                    "ironic_rate": 1.0,
                    "ironic_label_name": "SARCASM",
                    "ironic_modes": ["val"],
                },
            })
            ds = dl.IronyCremadDataset(config=cfg, mode="val")
            if len(ds) != len(rr) or list(ds.item) != clips:
                raise ValueError(f"Role dataset length/order mismatch {role}")
            clip_index = {c: i for i, c in enumerate(clips)}
            for i, r in enumerate(rr):
                src_idx = int(ds.audio_src_index[i])
                expected_src = clip_index[r["audio_source_clip_id"]]
                if src_idx != expected_src:
                    raise ValueError(f"Protocol R audio donor mapping mismatch {role} row {i}")
                if int(ds.label[i]) != int(r["label"]):
                    raise ValueError(f"Protocol R 7-class label mismatch {role} row {i}")
                if bool(ds.ironic_mask[i]) != bool(r["is_ironic"]):
                    raise ValueError(f"Protocol R ironic mask mismatch {role} row {i}")
                # Verify actual reconstructed audio/video path identities.
                audio_path = Path(ds.audio[src_idx]).resolve()
                video_path = Path(ds.image[i]).resolve()
                if audio_path != (media_out / "AudioWAV" / r["audio_source_clip_id"]).resolve():
                    raise ValueError("Reconstructed audio path mismatch")
                if video_path != (media_out / "Image-01-FPS" / r["video_clip_id"].rsplit(".wav", 1)[0]).resolve():
                    raise ValueError("Reconstructed video path mismatch")
            # Verify one original audio and video sample can be loaded by official getter deterministically.
            sample = ds[0]
            if tuple(sample["data"][0].shape) != (257, 188) or tuple(sample["data"][1].shape) != (3, 3, 224, 224):
                raise ValueError(f"Role official sample shape mismatch {role}")
            if not torch.isfinite(sample["data"][0]).all() or not torch.isfinite(sample["data"][1]).all():
                raise ValueError(f"Nonfinite role sample {role}")
            ironic_rows = sum(1 for r in rr if r["is_ironic"])
            reconstructed_swaps = sum(1 for r in rr if r["audio_source_clip_id"] != r["video_clip_id"])
            if reconstructed_swaps != ironic_rows:
                raise ValueError(f"Ironic swap count mismatch {role}")
            role_verification[role] = {
                "n_rows": len(rr),
                "n_video_clips": len(clips),
                "n_ironic_reconstructed_pairs": int(ironic_rows),
                "n_reconstructed_audio_swap_pairs": int(reconstructed_swaps),
                "official_dataset_order_matches_manifest": True,
                "official_labels_match_frozen_7_class_manifest": True,
                "official_audio_src_index_matches_frozen_manifest": True,
                "official_audio_video_paths_match_frozen_pairing": True,
                "n_sample_shape_spec": [257, 188],
                "n_sample_shape_video": [3, 3, 224, 224],
                "role_split_sha256": sha256_file(split_path),
                "row_order_hash": hashlib.sha256("\n".join(clips).encode()).hexdigest(),
            }
            assets_summary[role] = {"assets_root": str(role_dir), "split_sha256": sha256_file(split_path), "norm_wav_path": str(norm_path), "norm_sha256": sha256_file(norm_path)}
        # Full media manifest hash.
        entries = []
        total_bytes = 0
        for p in sorted(x for x in media_out.rglob("*") if x.is_file()):
            sz = p.stat().st_size
            total_bytes += sz
            entries.append({"relpath": str(p.relative_to(media_out)), "bytes": sz, "sha256": sha256_file(p)})
        media_manifest_hash = hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        private = {
            "schema_version": "paper_a_a1e1a_full_role_media_private_v1",
            "status": "FULL_PROTOCOL_R_MEDIA_MATERIALIZED_AND_PAIRINGS_VERIFIED",
            "protocol_role_manifest_sha256": protocol_sha,
            "source_roles_reused_from": str(source_media_root),
            "media_root": str(media_out),
            "assets_root": str(assets_out),
            "roles_materialized": roles,
            "assessment_media_extracted_after_training_verification": True,
            "confirmation_or_test_accessed": False,
            "role_rows": expected_counts,
            "total_clip_identities": len(all_clips),
            "assessment_original_audio_kinds": dict(written_audio_kind),
            "original_audio_files_sha_verified": audio_hash_checks,
            "audio_duration_summary": {"mean": float(np.mean(durations)), "min": float(np.min(durations)), "max": float(np.max(durations))},
            "link_counts": dict(link_counts),
            "file_count": len(entries),
            "total_apparent_bytes": total_bytes,
            "media_files_manifest_sha256": media_manifest_hash,
            "role_verification": role_verification,
            "assets_summary": assets_summary,
            "files": entries,
            "cpu_seconds_self": float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime),
            "elapsed_seconds": float(time.time() - t0),
            "gpu_hours": 0.0,
        }
        args.private_out.parent.mkdir(parents=True, exist_ok=True)
        args.private_out.write_text(json.dumps(private, indent=2), encoding="utf-8")
        public = {
            "schema_version": "paper_a_a1e1a_full_role_media_receipt_v1",
            "status": "FULL_PROTOCOL_R_MEDIA_MATERIALIZED_AND_PAIRINGS_VERIFIED",
            "date": "2026-12-19",
            "protocol_role_manifest_sha256": protocol_sha,
            "training_verification_receipt_sha256": sha256_file(ver_path),
            "roles_materialized": roles,
            "assessment_media_extracted_after_training_verification": True,
            "confirmation_or_test_accessed": False,
            "role_rows": expected_counts,
            "total_clip_identities": len(all_clips),
            "assessment_original_audio_kinds": dict(written_audio_kind),
            "original_audio_files_sha_verified": audio_hash_checks,
            "file_count": len(entries),
            "total_apparent_bytes": total_bytes,
            "media_files_manifest_sha256": media_manifest_hash,
            "role_verification": role_verification,
            "assets_summary_namespace": "acmmm-data/paper_a-a1e1a/role_dataset/full_role_assets_v1",
            "private_results_sha256": sha256_file(args.private_out),
            "private_artifact_namespace": "acmmm-data/paper_a-a1e1a/role_dataset/full_media_v1",
            "elapsed_seconds": private["elapsed_seconds"],
            "cpu_seconds_self": private["cpu_seconds_self"],
            "gpu_hours": 0.0,
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_receipt.write_text(json.dumps(public, indent=2), encoding="utf-8")
        log_path = write_versioned_log(args.log_root, "e1a_full_role_media_formal_run", json.dumps({"status": public["status"], "file_count": len(entries), "total_apparent_bytes": total_bytes, "role_verification": role_verification, "public_receipt_sha256": sha256_file(args.public_receipt)}, indent=2))
        print(json.dumps({"status": public["status"], "file_count": len(entries), "total_apparent_bytes": total_bytes, "media_files_manifest_sha256": media_manifest_hash, "public_receipt_sha256": sha256_file(args.public_receipt), "log": str(log_path)}, indent=2))
    except Exception:
        import traceback
        path = write_versioned_log(args.log_root, "e1a_full_role_media_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(path)}))
        raise


if __name__ == "__main__":
    main()
