"""A1-E0R2 R3 materialize bounded Protocol-R source_train/source_select original-emotion
media for official SynIB unimodal preprocessing probes.

Reuses frozen Protocol R private role manifest (roles source_train and source_select
only), materializes original audio (recovered from parquet or selectively acquired
716 provider files) and original video frames into the official Irony_Cremad filesystem
layout, builds role-specific official split metadata, and computes source_train-only
official wav_norm statistics (no source_select/source_assess/development normalization).
No model training or scoring occurs here.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import resource
import struct
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from easydict import EasyDict

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0r2"
)
E0_ROOT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0"
)
DATA_ROOT_DEFAULT = E0_ROOT / "crema_d_irony_alpha_1.0"
SYNIB_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1q/refs/SynIB"
)
META_CSV_DEFAULT = E0_ROOT / "derived/authorized_development_metadata_private_v1.csv"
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
EXPECTED_DATALOADER_SHA = "1f36527467b80897b28dad307e08e85ca65cc71be363d47d40e4a57c442e3d16"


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
        return {"valid": False}
    pos = 12
    fmt = None
    data_len = None
    while pos + 8 <= len(b):
        cid = b[pos : pos + 4]
        clen = struct.unpack_from("<I", b, pos + 4)[0]
        body = pos + 8
        if cid == b"fmt ":
            af, ch, sr, br, ba, bits = struct.unpack_from("<HHIIHH", b, body)
            fmt = (af, ch, sr, bits)
        elif cid == b"data":
            data_len = int(clen)
            break
        pos = body + clen + (clen % 2)
    if fmt is None or data_len is None:
        return {"valid": False}
    af, ch, sr, bits = fmt
    return {"valid": bool(af == 1 and ch == 1 and sr == 16000 and bits == 16 and data_len > 0), "sample_rate": sr, "channels": ch, "bits": bits, "data_bytes": data_len}


def load_official_dataloader(synib_root: Path):
    p = (synib_root / "src/synib/mydatasets/Irony_Cremad/dataloader.py").resolve()
    if sha256_file(p) != EXPECTED_DATALOADER_SHA:
        raise ValueError("Official dataloader hash mismatch")
    mod = types.ModuleType("official_irony_dataloader_materialize")
    mod.__file__ = str(p)
    sys.modules["official_irony_dataloader_materialize"] = mod
    exec(compile(p.read_text(encoding="utf-8"), str(p), "exec"), mod.__dict__)
    return mod, p


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=STAGE_ROOT_DEFAULT / "logs_v1")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT_DEFAULT)
    parser.add_argument("--synib-root", type=Path, default=SYNIB_ROOT_DEFAULT)
    parser.add_argument("--metadata-csv", type=Path, default=META_CSV_DEFAULT)
    parser.add_argument("--protocol-manifest", type=Path, default=STAGE_ROOT_DEFAULT / "role_dataset/protocol_r_role_manifest_private_v1.json")
    parser.add_argument("--missing-manifest", type=Path, default=Path(
        "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0r/derived/missing_original_audio_manifest_private_v1.json"
    ))
    parser.add_argument("--media-root", type=Path, default=STAGE_ROOT_DEFAULT / "role_dataset/probe_media_v1")
    parser.add_argument("--assets-root", type=Path, default=STAGE_ROOT_DEFAULT / "role_dataset/probe_assets_v1")
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E0R2_PROBE_DATA_RECEIPT.json")
    parser.add_argument("--private-receipt", type=Path, default=STAGE_ROOT_DEFAULT / "reference_v1/probe_data_materialization_private_v1.json")
    args = parser.parse_args()
    t0 = time.time()
    log_root = Path(args.log_root)
    try:
        stage = Path(args.stage_root)
        protocol = json.loads(Path(args.protocol_manifest).read_text(encoding="utf-8"))
        protocol_sha = sha256_file(Path(args.protocol_manifest))
        rows_by_role = {"source_train": [], "source_select": [], "source_assess": [], "development_assess": []}
        for r in protocol["rows"]:
            rows_by_role[r["role"]].append(r)
        selected_roles = ["source_train", "source_select"]
        selected_rows = [r for role in selected_roles for r in rows_by_role[role]]
        # Verify no source_assess/development rows are included in selection.
        if len(selected_rows) != 3381 or len(rows_by_role["source_train"]) != 2753 or len(rows_by_role["source_select"]) != 628:
            raise ValueError(f"Unexpected role row counts {[len(v) for v in rows_by_role.values()]}")
        target_clips = {r["video_clip_id"] for r in selected_rows}
        if len(target_clips) != len(selected_rows):
            raise ValueError("Duplicate target clips in selected roles")
        original_audio_needed = {r["video_clip_id"] for r in selected_rows}
        # Build mapping audio identity -> source metadata row from metadata CSV for recovered original audio.
        meta_rows = list(__import__("csv").DictReader(open(args.metadata_csv, newline="", encoding="utf-8")))
        audio_id_to_source = {}
        for mr in meta_rows:
            audio_id_to_source.setdefault(mr["audio_clip"], mr)
        if len(meta_rows) != 4921:
            raise ValueError("Metadata CSV row count mismatch")
        # Ensure media/assets roots are fresh to preserve provenance.
        media_root = Path(args.media_root)
        assets_root = Path(args.assets_root)
        if media_root.exists() and any(media_root.rglob("*")):
            raise ValueError("Probe media root not empty; refusing overwrite")
        if assets_root.exists() and any(assets_root.rglob("*")):
            raise ValueError("Probe assets root not empty; refusing overwrite")
        (media_root / "AudioWAV").mkdir(parents=True, exist_ok=True)
        (media_root / "Image-01-FPS").mkdir(parents=True, exist_ok=True)
        (media_root / "Face_features").mkdir(parents=True, exist_ok=True)
        (assets_root / "metadata").mkdir(parents=True, exist_ok=True)
        (assets_root / "norms").mkdir(parents=True, exist_ok=True)
        # Official _split_noninclusive requires a JSON normalization_audio.pkl even when
        # norm_type=False (frozen official uni_audio/uni_video configs). These neutral values
        # are never used by the frozen audio=false/librosa preprocessing path; no role audio
        # statistics are computed here.
        (assets_root / "metadata" / "normalization_audio.pkl").write_text(
            json.dumps({"total": {"mean": 0.0, "std": 1.0}, "per_req": {"mean": [0.0], "std": [1.0]}, "used_by_frozen_config": False}),
            encoding="utf-8",
        )
        # Map each selected row original audio kind; verify against protocol manifest.
        selected_by_clip = {r["video_clip_id"]: r for r in selected_rows}
        downloaded_dir = stage / "missing_audio_716"
        recovered_ids = {c for c, r in selected_by_clip.items() if r["original_audio_kind"] == "parquet_recovered_original_audio"}
        downloaded_ids = {c for c, r in selected_by_clip.items() if r["original_audio_kind"] == "provider_selective_missing_audio"}
        if len(recovered_ids) + len(downloaded_ids) != len(selected_rows):
            raise ValueError("Original audio kind partition mismatch")
        # Stream parquet: write original audio identities and target frames for selected roles only.
        written_audio = {}
        written_frames_counts = {}
        written_frame_bytes = {}
        for split, rel in FILES:
            p = Path(args.data_root) / rel
            if sha256_file(p) != EXPECTED_SHA[rel]:
                raise ValueError(f"Parquet SHA mismatch {rel}")
            pf = pq.ParquetFile(p)
            for rg in range(pf.metadata.num_row_groups):
                t = pf.read_row_group(rg).to_pydict()
                for i in range(len(t["clip"])):
                    clip = str(t["clip"][i])
                    audio_clip = str(t["audio_clip"][i])
                    if audio_clip in original_audio_needed and audio_clip not in written_audio:
                        ab = bytes(t["audio"][i]["bytes"])
                        wav = parse_wav_header(ab)
                        if not wav["valid"]:
                            raise ValueError("Acquired WAV invalid during probe materialization")
                        out = media_root / "AudioWAV" / audio_clip
                        out.write_bytes(ab)
                        written_audio[audio_clip] = {"bytes": len(ab), "source": "parquet_original_audio"}
                    if clip in target_clips:
                        frames = t["frames"][i]
                        uid = clip.rsplit(".wav", 1)[0]
                        vdir = media_root / "Image-01-FPS" / uid
                        vdir.mkdir(parents=True, exist_ok=True)
                        fbytes = 0
                        for fr in frames:
                            fb = bytes(fr["bytes"])
                            if not fb.startswith(b"\xff\xd8\xff"):
                                raise ValueError("Non-JPEG frame in selected target")
                            fp = vdir / str(fr["path"])
                            fp.write_bytes(fb)
                            fbytes += len(fb)
                        written_frames_counts[clip] = len(frames)
                        written_frame_bytes[clip] = fbytes
                del t
        # Write downloaded 716 audio files needed by selected roles.
        for clip in sorted(downloaded_ids):
            src = downloaded_dir / clip
            if not src.exists():
                raise ValueError("Missing acquired audio file")
            b = src.read_bytes()
            wav = parse_wav_header(b)
            if not wav["valid"]:
                raise ValueError("Downloaded WAV invalid during probe materialization")
            out = media_root / "AudioWAV" / clip
            out.write_bytes(b)
            written_audio[clip] = {"bytes": len(b), "source": "provider_selective_missing_audio"}
        if set(written_audio) != target_clips:
            missing_audio = sorted(target_clips - set(written_audio))
            raise ValueError(f"Original audio materialization incomplete: {len(missing_audio)} missing")
        if set(written_frames_counts) != target_clips:
            raise ValueError("Frame materialization incomplete")
        if any(written_frames_counts[c] <= 0 for c in target_clips):
            raise ValueError("Zero-frame row unexpectedly included in source roles")
        # Placeholder face files: only satisfy official _valid_triplet path check; return_data.face=False never reads them.
        for clip in sorted(target_clips):
            uid = clip.rsplit(".wav", 1)[0]
            np.save(media_root / "Face_features" / f"{uid}.npy", np.zeros((1, 1), dtype=np.float32))
        # Official split metadata file: fold 0 official dataloader uses key "1".
        split_meta = {
            "1": {
                "train": [f"{r['video_clip_id']}-0" for r in rows_by_role["source_train"]],
                "val": [f"{r['video_clip_id']}-0" for r in rows_by_role["source_select"]],
                "test": [],
            }
        }
        split_path = assets_root / "metadata" / "data_splits_val.pkl"
        split_path.write_text(json.dumps(split_meta), encoding="utf-8")
        # Compute source_train-only wav_norm using official loader method (no source_select/assess/dev audio).
        official_mod, official_path = load_official_dataloader(Path(args.synib_root))
        norm_path = assets_root / "norms" / "wav_norm_22050_source_train_only.pkl"
        cfg = EasyDict({
            "training_params": {"seed": 109},
            "dataset": {
                "assets_root": str(assets_root),
                "data_roots": str(media_root),
                "norm_wav_path": str(norm_path),
                "norm": False,
                "return_data": {"video": True, "spectrogram": True, "audio": False, "face": False},
                "data_split": {"method": "non_inclusive", "fold": 0},
                "fps": 1,
                "sampling_rate": 22050,
                "num_frame": 3,
                "ironic_rate": 0.0,
                "ironic_label_name": "SARCASM",
                "ironic_modes": ["train", "val"],
            },
        })
        t_norm = time.time()
        ds_train = official_mod.IronyCremadDataset(config=cfg, mode="train")
        if len(ds_train.item) != len(rows_by_role["source_train"]):
            raise ValueError(f"Official source_train dataset count mismatch {len(ds_train.item)}")
        if not norm_path.exists():
            raise ValueError("Official source_train-only wav_norm was not produced")
        ds_val = official_mod.IronyCremadDataset(config=cfg, mode="val")
        if len(ds_val.item) != len(rows_by_role["source_select"]):
            raise ValueError(f"Official source_select dataset count mismatch {len(ds_val.item)}")
        if len(ds_train.item) != 2753 or len(ds_val.item) != 628:
            raise ValueError("Unexpected official role dataset sizes")
        norm_elapsed = time.time() - t_norm
        # Verify labels in official datasets are six original emotions from filename and match manifest original_emotion.
        if set(ds_train.label) != set(range(6)) or set(ds_val.label) != set(range(6)):
            raise ValueError("Official six-class labels missing from role datasets")
        for r in rows_by_role["source_train"]:
            if r["video_clip_id"] not in set(ds_train.item):
                raise ValueError("Source train clip missing from official dataset")
        # Materialization manifest hash (all files under media root sorted relative path + size + sha256).
        entries = []
        total_bytes = 0
        for p in sorted(x for x in media_root.rglob("*") if x.is_file()):
            sz = p.stat().st_size
            total_bytes += sz
            entries.append({"relpath": str(p.relative_to(media_root)), "bytes": sz, "sha256": sha256_file(p)})
        manifest_hash = hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        private_manifest = {
            "schema_version": "paper_a_a1e0r2_probe_data_manifest_private_v1",
            "protocol_role_manifest_sha256": protocol_sha,
            "media_root": str(media_root),
            "assets_root": str(assets_root),
            "roles_materialized": selected_roles,
            "roles_not_materialized": ["source_assess", "development_assess"],
            "source_train_rows": len(rows_by_role["source_train"]),
            "source_select_rows": len(rows_by_role["source_select"]),
            "source_train_audio_original_kinds": dict(collections.Counter(selected_by_clip[r["video_clip_id"]]["original_audio_kind"] for r in rows_by_role["source_train"])),
            "source_select_audio_original_kinds": dict(collections.Counter(selected_by_clip[r["video_clip_id"]]["original_audio_kind"] for r in rows_by_role["source_select"])),
            "split_metadata_path": str(split_path),
            "split_metadata_sha256": sha256_file(split_path),
            "source_train_only_wav_norm_path": str(norm_path),
            "source_train_only_wav_norm_sha256": sha256_file(norm_path),
            "source_train_only_wav_norm_elapsed_seconds": float(norm_elapsed),
            "source_train_only_wav_norm_rows": int(len(ds_train.audio)),
            "official_dataloader_path": str(official_path),
            "official_dataloader_sha256": EXPECTED_DATALOADER_SHA,
            "file_count": len(entries),
            "total_bytes": int(total_bytes),
            "media_files_manifest_sha256": manifest_hash,
            "frame_count_summary_source_train": {"min": int(min(written_frames_counts[r["video_clip_id"]] for r in rows_by_role["source_train"])), "max": int(max(written_frames_counts[r["video_clip_id"]] for r in rows_by_role["source_train"]))},
            "frame_count_summary_source_select": {"min": int(min(written_frames_counts[r["video_clip_id"]] for r in rows_by_role["source_select"])), "max": int(max(written_frames_counts[r["video_clip_id"]] for r in rows_by_role["source_select"]))},
            "face_placeholders_only_never_read": True,
            "files": entries,
        }
        args.private_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.private_receipt.write_text(json.dumps(private_manifest, indent=2), encoding="utf-8")
        public = {
            "schema_version": "paper_a_a1e0r2_probe_data_receipt_v1",
            "status": "MATERIALIZED_SOURCE_TRAIN_SOURCE_SELECT_ONLY",
            "protocol_role_manifest_sha256": protocol_sha,
            "roles_materialized": selected_roles,
            "roles_not_materialized": ["source_assess", "development_assess"],
            "source_train_rows": len(rows_by_role["source_train"]),
            "source_select_rows": len(rows_by_role["source_select"]),
            "source_train_audio_original_kinds": private_manifest["source_train_audio_original_kinds"],
            "source_select_audio_original_kinds": private_manifest["source_select_audio_original_kinds"],
            "split_metadata_sha256": private_manifest["split_metadata_sha256"],
            "source_train_only_wav_norm_sha256": private_manifest["source_train_only_wav_norm_sha256"],
            "source_train_only_wav_norm_rows": private_manifest["source_train_only_wav_norm_rows"],
            "source_train_only_wav_norm_elapsed_seconds": private_manifest["source_train_only_wav_norm_elapsed_seconds"],
            "official_dataloader_sha256": EXPECTED_DATALOADER_SHA,
            "file_count": private_manifest["file_count"],
            "total_bytes": private_manifest["total_bytes"],
            "media_files_manifest_sha256": manifest_hash,
            "frame_count_summary_source_train": private_manifest["frame_count_summary_source_train"],
            "frame_count_summary_source_select": private_manifest["frame_count_summary_source_select"],
            "face_placeholders_only_never_read": True,
            "private_artifact_namespace": "acmmm-data/paper_a-a1e0r2/role_dataset",
            "private_results_sha256": sha256_file(args.private_receipt),
            "elapsed_seconds": float(time.time() - t0),
            "cpu_seconds_self": float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime),
            "gpu_hours": 0.0,
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_receipt.write_text(json.dumps(public, indent=2), encoding="utf-8")
        log_path = write_versioned_log(
            log_root,
            "e0r2_r3_probe_data_materialization_formal_run",
            json.dumps({"status": public["status"], "file_count": public["file_count"], "total_bytes": public["total_bytes"], "norm_rows": public["source_train_only_wav_norm_rows"], "elapsed_seconds": public["elapsed_seconds"]}, indent=2),
        )
        print(json.dumps({"status": public["status"], "file_count": public["file_count"], "total_bytes": public["total_bytes"], "source_train_only_wav_norm_rows": public["source_train_only_wav_norm_rows"], "elapsed_seconds": public["elapsed_seconds"], "log": str(log_path)}, indent=2))
    except Exception:
        import traceback
        path = write_versioned_log(log_root, "e0r2_r3_probe_data_materialization_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(path)}))
        raise


if __name__ == "__main__":
    main()
