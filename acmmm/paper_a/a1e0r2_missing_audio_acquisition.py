"""A1-E0R2 R1 selective acquisition of exact 716 missing original CREMA-D WAVs.

Stage 1 resolves Git LFS pointer metadata (oid SHA-256 + byte size) for the exact
716-file allowlist from pinned CheyneyComputerScience/CREMA-D commit, verifies
pointer Git blob SHA-1 against the existing private manifest, verifies total cap
and destination quota, and writes pre-transfer receipts. Stage 2 selectively
downloads only those 716 exact paths from media.githubusercontent.com at the
pinned commit (no git clone, no automatic LFS media download), verifies object
size/SHA-256, WAV integrity/compatibility, and writes private/public receipts.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import resource
import struct
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0r2"
)
MANIFEST_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0r/derived/missing_original_audio_manifest_private_v1.json"
)
EXPECTED_MANIFEST_SHA = "9fea8cffbf0804fc67f3bc7501e92891f21e7607e3caa0284a570c5dfdd3f35d"
PROVIDER_REPO = "CheyneyComputerScience/CREMA-D"
PROVIDER_COMMIT = "1658cd342dff90010aa843eaeebd53610a08b1dc"
PAYLOAD_CAP_BYTES = 500_000_000
ALLOWLIST_COUNT = 716


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def git_blob_sha1(data: bytes) -> str:
    h = hashlib.sha1()
    h.update(f"blob {len(data)}\0".encode())
    h.update(data)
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


def fetch_url(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "acmmm-paper-a-e0r2-selective-acquisition"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def parse_lfs_pointer(b: bytes) -> tuple[str, int]:
    lines = b.decode("utf-8").splitlines()
    if not lines or lines[0].strip() != "version https://git-lfs.github.com/spec/v1":
        raise ValueError("Not a Git LFS pointer")
    oid = size = None
    for line in lines[1:]:
        if line.startswith("oid sha256:"):
            oid = line.split(":", 1)[1].strip()
        elif line.startswith("size "):
            size = int(line.split()[1])
    if oid is None or len(oid) != 64 or any(c not in "0123456789abcdef" for c in oid) or size is None or size <= 0:
        raise ValueError(f"Malformed LFS pointer fields oid={oid} size={size}")
    return oid, int(size)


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
            fmt = {"format": int(af), "channels": int(ch), "sample_rate": int(sr), "byte_rate": int(br), "block_align": int(ba), "bits": int(bits)}
        elif cid == b"data":
            data_len = int(clen)
            break
        pos = body + clen + (clen % 2)
    if fmt is None or data_len is None:
        return {"valid": False, "reason": "missing_fmt_or_data"}
    if fmt["format"] != 1 or fmt["channels"] != 1 or fmt["bits"] != 16 or fmt["sample_rate"] != 16000:
        return {"valid": False, "reason": "unexpected_fmt", **fmt}
    if data_len % 2 != 0 or data_len <= 0:
        return {"valid": False, "reason": "bad_data_len", **fmt, "data_bytes": data_len}
    n_samples = data_len // 2
    if data_len + 44 > len(b):
        return {"valid": False, "reason": "truncated_data", **fmt, "data_bytes": data_len}
    return {"valid": True, **fmt, "data_bytes": data_len, "n_samples": n_samples, "duration_seconds": float(n_samples / fmt["sample_rate"])}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=STAGE_ROOT_DEFAULT / "logs_v1")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_DEFAULT)
    parser.add_argument("--public-pointer-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E0R2_MISSING_AUDIO_POINTER_RECEIPT.json")
    parser.add_argument("--public-acquisition-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E0R2_MISSING_AUDIO_ACQUISITION_RECEIPT.json")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    t0 = time.time()
    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    try:
        manifest_path = Path(args.manifest)
        if sha256_file(manifest_path) != EXPECTED_MANIFEST_SHA:
            raise ValueError("Existing private manifest SHA-256 mismatch")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = manifest["files"]
        if len(files) != ALLOWLIST_COUNT or manifest["total_missing_files"] != ALLOWLIST_COUNT:
            raise ValueError("Manifest allowlist count mismatch")
        splits = {"train": 0, "validation": 0}
        for r in files:
            splits[r["split"]] = splits.get(r["split"], 0) + 1
        if splits != {"train": 590, "validation": 126}:
            raise ValueError(f"Manifest split counts mismatch {splits}")
        dest_root = Path(args.stage_root) / "missing_audio_716"
        dest_root.mkdir(parents=True, exist_ok=True)
        # Verify destination empty at formal acquisition start; allow verified resume if all expected metadata? Fail closed otherwise.
        existing = [p for p in dest_root.rglob("*") if p.is_file()]
        if existing:
            raise ValueError(f"Destination not empty before acquisition: {len(existing)} files")

        # Stage 1: resolve all LFS pointers before any payload transfer.
        def resolve_one(r: dict[str, Any]) -> dict[str, Any]:
            path = r["provider_path"]
            if not path.startswith("AudioWAV/") or not path.endswith(".wav"):
                raise ValueError("Unexpected provider path")
            url = f"https://raw.githubusercontent.com/{PROVIDER_REPO}/{PROVIDER_COMMIT}/{path}"
            last_err = None
            for attempt in range(3):
                try:
                    ptr = fetch_url(url, timeout=30)
                    break
                except Exception as exc:
                    last_err = exc
                    time.sleep(0.5 * (attempt + 1))
            else:
                raise RuntimeError(f"Pointer fetch failed for path index: {last_err}")
            blob_sha1 = git_blob_sha1(ptr)
            if blob_sha1 != r["provider_tree_blob_sha"]:
                raise ValueError(f"Pointer Git blob SHA1 mismatch for {path}: {blob_sha1} != {r['provider_tree_blob_sha']}")
            oid, size = parse_lfs_pointer(ptr)
            if len(ptr) != int(r["provider_tree_pointer_size"]):
                # pointer size in manifest is tree blob size; verify exact if populated
                raise ValueError(f"Pointer byte length mismatch {len(ptr)} vs {r['provider_tree_pointer_size']}")
            return {
                "clip": r["clip"],
                "split": r["split"],
                "speaker_id": r["speaker_id"],
                "original_emotion": int(r["original_emotion"]),
                "provider_path": path,
                "provider_commit": PROVIDER_COMMIT,
                "provider_tree_blob_sha": blob_sha1,
                "lfs_oid_sha256": oid,
                "lfs_size_bytes": int(size),
                "pointer_bytes": len(ptr),
                "pointer_sha256": sha256_bytes(ptr),
            }

        t_ptr = time.time()
        pointers = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
            futs = [ex.submit(resolve_one, r) for r in files]
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                pointers.append(fut.result())
        pointers.sort(key=lambda x: x["provider_path"])
        if len({p["provider_path"] for p in pointers}) != ALLOWLIST_COUNT or len({p["clip"] for p in pointers}) != ALLOWLIST_COUNT:
            raise ValueError("Duplicate allowlist paths/clips resolved")
        total_bytes = int(sum(p["lfs_size_bytes"] for p in pointers))
        unique_oids = sorted({p["lfs_oid_sha256"] for p in pointers})
        if total_bytes > PAYLOAD_CAP_BYTES:
            raise ValueError(f"Resolved payload bytes {total_bytes} exceed cap {PAYLOAD_CAP_BYTES}")
        # Destination quota check after resolution metadata, before payload transfer.
        free_bytes = int(__import__("shutil").disk_usage(dest_root).free)
        if free_bytes < total_bytes * 2:
            raise ValueError("Insufficient destination free space")
        pointer_private = {
            "schema_version": "paper_a_a1e0r2_missing_audio_pointer_resolution_private_v1",
            "manifest_path": str(manifest_path),
            "manifest_sha256": EXPECTED_MANIFEST_SHA,
            "provider_repo": PROVIDER_REPO,
            "provider_commit": PROVIDER_COMMIT,
            "resolved_files": pointers,
            "total_files": len(pointers),
            "missing_by_split": splits,
            "total_lfs_size_bytes": total_bytes,
            "unique_lfs_oids": len(unique_oids),
            "payload_cap_bytes": PAYLOAD_CAP_BYTES,
            "within_cap": bool(total_bytes <= PAYLOAD_CAP_BYTES),
            "destination_free_bytes_before_transfer": free_bytes,
            "elapsed_seconds_pointer_stage": float(time.time() - t_ptr),
        }
        pointer_private_path = Path(args.stage_root) / "reference_v1" / "missing_audio_pointer_resolution_private_v1.json"
        pointer_private_path.parent.mkdir(parents=True, exist_ok=True)
        pointer_private_path.write_text(json.dumps(pointer_private, indent=2), encoding="utf-8")
        pointer_public = {
            "schema_version": "paper_a_a1e0r2_missing_audio_pointer_receipt_v1",
            "manifest_sha256": EXPECTED_MANIFEST_SHA,
            "provider_repo": PROVIDER_REPO,
            "provider_commit": PROVIDER_COMMIT,
            "resolved_lfs_object_count": len(pointers),
            "resolved_by_split": splits,
            "total_lfs_size_bytes": total_bytes,
            "payload_cap_bytes": PAYLOAD_CAP_BYTES,
            "within_cap": bool(total_bytes <= PAYLOAD_CAP_BYTES),
            "unique_lfs_oid_count": len(unique_oids),
            "all_pointer_git_blob_sha1_verified": True,
            "pointer_stage_completed_before_payload_transfer": True,
            "destination_free_bytes_before_transfer": free_bytes,
            "private_results_sha256": sha256_file(pointer_private_path),
            "elapsed_seconds_pointer_stage": pointer_private["elapsed_seconds_pointer_stage"],
        }
        args.public_pointer_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_pointer_receipt.write_text(json.dumps(pointer_public, indent=2), encoding="utf-8")

        # Stage 2: selective download of exact 716 paths (media.githubusercontent.com at pinned commit).
        by_clip = {p["clip"]: p for p in pointers}

        def download_one(r: dict[str, Any]) -> dict[str, Any]:
            p = by_clip[r["clip"]]
            path = r["provider_path"]
            url = f"https://media.githubusercontent.com/media/{PROVIDER_REPO}/{PROVIDER_COMMIT}/{path}"
            last_err = None
            data = None
            for attempt in range(4):
                try:
                    data = fetch_url(url, timeout=120)
                    break
                except Exception as exc:
                    last_err = exc
                    time.sleep(1.0 * (attempt + 1))
            if data is None:
                raise RuntimeError(f"Payload fetch failed: {last_err}")
            got_sha = sha256_bytes(data)
            if len(data) != p["lfs_size_bytes"] or got_sha != p["lfs_oid_sha256"]:
                raise ValueError(f"Payload identity mismatch {path}: bytes={len(data)}/{p['lfs_size_bytes']} sha={got_sha[:12]}/{p['lfs_oid_sha256'][:12]}")
            wav = parse_wav_header(data)
            if not wav["valid"]:
                raise ValueError(f"WAV integrity failure {path}: {wav}")
            out = dest_root / r["clip"]
            with open(out, "xb") as f:
                f.write(data)
            # Verify written file identity and permissions.
            if out.stat().st_size != len(data) or sha256_file(out) != got_sha:
                raise ValueError("Written file identity mismatch")
            return {
                "clip": r["clip"],
                "split": r["split"],
                "speaker_id": r["speaker_id"],
                "original_emotion": int(r["original_emotion"]),
                "source_path": path,
                "destination_filename": r["clip"],
                "bytes": len(data),
                "sha256": got_sha,
                "lfs_oid_sha256": p["lfs_oid_sha256"],
                "lfs_size_bytes": p["lfs_size_bytes"],
                "size_matches_pointer": len(data) == p["lfs_size_bytes"],
                "sha256_matches_lfs_oid": got_sha == p["lfs_oid_sha256"],
                "wav_valid": True,
                "wav_sample_rate": wav["sample_rate"],
                "wav_channels": wav["channels"],
                "wav_bits_per_sample": wav["bits"],
                "wav_n_samples": wav["n_samples"],
                "wav_duration_seconds": wav["duration_seconds"],
            }

        t_dl = time.time()
        downloaded = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
            futs = [ex.submit(download_one, r) for r in files]
            for fut in concurrent.futures.as_completed(futs):
                downloaded.append(fut.result())
        downloaded.sort(key=lambda x: x["source_path"])
        if len(downloaded) != ALLOWLIST_COUNT:
            raise ValueError("Downloaded count mismatch")
        if len(list(dest_root.iterdir())) != ALLOWLIST_COUNT:
            raise ValueError("Destination file count mismatch")
        total_actual = int(sum(x["bytes"] for x in downloaded))
        if total_actual != total_bytes or total_actual > PAYLOAD_CAP_BYTES:
            raise ValueError("Downloaded total byte mismatch/cap")
        dur = [float(x["wav_duration_seconds"]) for x in downloaded]
        private_acq = {
            "schema_version": "paper_a_a1e0r2_missing_audio_acquisition_private_v1",
            "manifest_sha256": EXPECTED_MANIFEST_SHA,
            "pointer_receipt_sha256": sha256_file(args.public_pointer_receipt),
            "provider_repo": PROVIDER_REPO,
            "provider_commit": PROVIDER_COMMIT,
            "destination_root": str(dest_root),
            "files": downloaded,
            "total_files": len(downloaded),
            "total_bytes": total_actual,
            "by_split": {
                "train": {"files": int(sum(1 for x in downloaded if x["split"] == "train")), "bytes": int(sum(x["bytes"] for x in downloaded if x["split"] == "train"))},
                "validation": {"files": int(sum(1 for x in downloaded if x["split"] == "validation")), "bytes": int(sum(x["bytes"] for x in downloaded if x["split"] == "validation"))},
            },
            "all_size_match_pointer": True,
            "all_sha256_match_lfs_oid": True,
            "all_wav_valid_16k_mono_pcm16": True,
            "duration_seconds": {"mean": float(sum(dur) / len(dur)), "min": float(min(dur)), "max": float(max(dur))},
            "elapsed_seconds_download": float(time.time() - t_dl),
            "elapsed_seconds_total": float(time.time() - t0),
            "cpu_seconds_self": float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime),
            "gpu_hours": 0.0,
        }
        private_acq_path = Path(args.stage_root) / "reference_v1" / "missing_audio_acquisition_private_v1.json"
        private_acq_path.write_text(json.dumps(private_acq, indent=2), encoding="utf-8")
        public_acq = {
            "schema_version": "paper_a_a1e0r2_missing_audio_acquisition_receipt_v1",
            "status": "ACQUIRED_AND_IDENTITY_VERIFIED",
            "manifest_sha256": EXPECTED_MANIFEST_SHA,
            "pointer_receipt_sha256": sha256_file(args.public_pointer_receipt),
            "provider_repo": PROVIDER_REPO,
            "provider_commit": PROVIDER_COMMIT,
            "exact_allowlist_files": ALLOWLIST_COUNT,
            "acquired_files": len(downloaded),
            "total_bytes": total_actual,
            "payload_cap_bytes": PAYLOAD_CAP_BYTES,
            "within_cap": bool(total_actual <= PAYLOAD_CAP_BYTES),
            "by_split": private_acq["by_split"],
            "all_size_match_pointer": True,
            "all_sha256_match_lfs_oid": True,
            "all_wav_valid_16k_mono_pcm16": True,
            "duration_seconds": private_acq["duration_seconds"],
            "selective_acquisition_no_clone": True,
            "other_alpha_configs_acquired": False,
            "confirmation_payload_acquired": False,
            "private_artifact_namespace": "acmmm-data/paper_a-a1e0r2/missing_audio_716",
            "private_results_sha256": sha256_file(private_acq_path),
            "elapsed_seconds_total": private_acq["elapsed_seconds_total"],
            "cpu_seconds_self": private_acq["cpu_seconds_self"],
            "gpu_hours": 0.0,
        }
        args.public_acquisition_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_acquisition_receipt.write_text(json.dumps(public_acq, indent=2), encoding="utf-8")
        log_path = write_versioned_log(
            log_root,
            "e0r2_r1_missing_audio_acquisition_formal_run",
            json.dumps(
                {
                    "status": "ACQUIRED_AND_IDENTITY_VERIFIED",
                    "pointer_resolution": {"files": len(pointers), "bytes": total_bytes, "unique_oids": len(unique_oids)},
                    "acquisition": private_acq["by_split"],
                    "wav_valid": True,
                    "duration_seconds": private_acq["duration_seconds"],
                    "elapsed_seconds_total": private_acq["elapsed_seconds_total"],
                    "cpu_seconds_self": private_acq["cpu_seconds_self"],
                },
                indent=2,
            ),
        )
        print(json.dumps({"status": "ACQUIRED_AND_IDENTITY_VERIFIED", "files": 716, "total_bytes": total_actual, "unique_lfs_oids": len(unique_oids), "duration_seconds": private_acq["duration_seconds"], "log": str(log_path)}, indent=2))
    except Exception:
        import traceback
        path = write_versioned_log(log_root, "e0r2_r1_missing_audio_acquisition_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(path)}))
        raise


if __name__ == "__main__":
    main()
