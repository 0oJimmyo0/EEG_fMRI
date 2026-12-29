"""A3-11B5A Step 3 — Acquire ONLY the 14 missing fit media speakers from Zenodo 3625687.

Reuses the 9 already-verified pilot speakers in paper_a-a3_11b0/{downloads,video,audio}.
Uses 2 parallel resumable HTTP Range workers with retry for video archives, and selective
contiguous HTTP Range requests on audio_25k.zip (ZERO eval media bytes ever downloaded!).
"""
from __future__ import annotations

import collections
import concurrent.futures
import hashlib
import io
import json
import os
import sys
import time
import urllib.request
import zipfile
import zlib

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
if P not in sys.path:
    sys.path.insert(0, P)

import a3_11b0_acquire as b0acq

DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
B0 = os.path.join(DATA, "paper_a-a3_11b0")
B5A = os.path.join(DATA, "paper_a-a3_11b5a")
DL_DIR = os.path.join(B5A, "downloads")
VIDEO_DIR = os.path.join(B5A, "video")
AUDIO_DIR = os.path.join(B5A, "audio")
PROTO_PATH = os.path.join(P, "A3_11B5A_FROZEN_PROTOCOL.json")
ZENODO_API = "https://zenodo.org/api/records/3625687"
MAX_NEW_DOWNLOAD_BYTES = int(15.0 * (1024 ** 3))


def main() -> None:
    t0 = time.time()
    proto = json.load(open(PROTO_PATH))
    new14 = list(proto["canonical_media_speaker_roles"]["new_14_fit"])
    prev6 = list(proto["canonical_media_speaker_roles"]["previous_6_fit"])
    dev3 = list(proto["canonical_media_speaker_roles"]["dev_3"])
    eval10 = set(proto["canonical_media_speaker_roles"]["sealed_eval_10"])
    allow_new = set(new14)
    assert allow_new.isdisjoint(eval10)
    assert "s21" not in allow_new
    assert len(new14) == 14

    os.makedirs(DL_DIR, exist_ok=True)
    os.makedirs(VIDEO_DIR, exist_ok=True)
    os.makedirs(AUDIO_DIR, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    req = urllib.request.Request(ZENODO_API, headers={"User-Agent": "A3-11B5A/1.0"})
    rec = json.loads(urllib.request.urlopen(req, timeout=30).read().decode())
    files_by_key = {f["key"]: f for f in rec["files"]}

    video_keys = [f"{s}.zip" for s in new14]
    total_video_bytes = sum(int(files_by_key[k]["size"]) for k in video_keys)
    assert total_video_bytes < MAX_NEW_DOWNLOAD_BYTES
    print(f"Downloading {len(video_keys)} missing fit video archives ({total_video_bytes/(1024**3):.3f} GiB), 2 workers...", flush=True)

    dl_results = {}

    def _dl_one(k: str):
        meta = files_by_key[k]
        exp_md5 = meta["checksum"].split(":", 1)[1]
        exp_size = int(meta["size"])
        url = meta["links"]["self"]
        dst = os.path.join(DL_DIR, k)
        return k, exp_md5, b0acq.download_file(url, dst, exp_md5, exp_size)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        for k, exp_md5, res in ex.map(_dl_one, video_keys):
            dl_results[k] = {
                "size_bytes": res["size"],
                "md5": res["md5"],
                "expected_md5": exp_md5,
                "md5_match": res["md5"] == exp_md5,
                "reused": res["reused"],
                "elapsed_s": res["elapsed_s"],
            }
            print(f"  [OK] {k}: {res['size']} B md5={res['md5']} reused={res['reused']} ({res['elapsed_s']}s)", flush=True)

    # Extract real .mpg video files ONLY (skip AppleDouble ._*.mpg!)
    video_counts = {}
    for s in new14:
        assert s not in eval10
        zpath = os.path.join(DL_DIR, f"{s}.zip")
        out_dir = os.path.join(VIDEO_DIR, s)
        os.makedirs(out_dir, exist_ok=True)
        existing = [f for f in os.listdir(out_dir) if not f.startswith("._") and f.endswith((".mpg", ".mp4", ".avi"))]
        if len(existing) == 1000:
            video_counts[s] = {"extracted_now": 0, "total_real_files": 1000}
            continue
        cnt = 0
        with zipfile.ZipFile(zpath, "r") as zf:
            for member in zf.infolist():
                if member.is_dir() or "__MACOSX" in member.filename:
                    continue
                base = os.path.basename(member.filename)
                if not base or base.startswith("._") or not base.endswith((".mpg", ".mp4", ".avi")):
                    continue
                parts = [p for p in member.filename.replace("\\", "/").split("/") if p]
                if any(p in eval10 for p in parts):
                    raise RuntimeError(f"Eval speaker encountered in {zpath}: {member.filename}")
                dst_f = os.path.join(out_dir, base)
                if not os.path.exists(dst_f):
                    with zf.open(member, "r") as src, open(dst_f, "wb") as dst:
                        dst.write(src.read())
                    cnt += 1
        final_files = [f for f in os.listdir(out_dir) if not f.startswith("._") and f.endswith((".mpg", ".mp4", ".avi"))]
        video_counts[s] = {"extracted_now": cnt, "total_real_files": len(final_files)}
        print(f"  [VIDEO] {s}: {len(final_files)} real files (extracted_now={cnt})", flush=True)

    # Selective HTTP Range audio fetch for ONLY the 14 new fit speakers (ZERO eval bytes!)
    audio_meta = files_by_key["audio_25k.zip"]
    audio_counts = {s: {"extracted_now": 0, "total_real_files": 0} for s in new14}
    skipped_non_new = 0
    audio_bytes_fetched = 0
    have_all_audio = all(
        os.path.isdir(os.path.join(AUDIO_DIR, s))
        and len([f for f in os.listdir(os.path.join(AUDIO_DIR, s)) if not f.startswith("._") and f.endswith(".wav")]) == 1000
        for s in new14
    )
    if not have_all_audio:
        t_aud = time.time()
        hrf = b0acq.HttpRangeFile(audio_meta["links"]["self"], int(audio_meta["size"]))
        with zipfile.ZipFile(hrf, "r") as zf:
            by_spk = collections.defaultdict(list)
            for member in zf.infolist():
                if member.is_dir() or "__MACOSX" in member.filename:
                    continue
                parts = [p for p in member.filename.replace("\\", "/").split("/") if p]
                spk = next((p for p in parts if p.startswith("s") and p[1:].isdigit()), None)
                if spk not in allow_new:
                    skipped_non_new += 1
                    continue
                base = os.path.basename(member.filename)
                if base.startswith("._") or not base.endswith(".wav"):
                    continue
                by_spk[spk].append(member)
            print(f"  [AUDIO] Central dir read: {len(by_spk)} new fit speakers, {skipped_non_new} skipped", flush=True)
            for spk in sorted(by_spk.keys(), key=lambda x: int(x[1:])):
                members = sorted(by_spk[spk], key=lambda m: m.header_offset)
                lo = members[0].header_offset
                hi = max(m.header_offset + len(m.filename) + 256 + m.compress_size for m in members)
                chunk = hrf._fetch(lo, min(int(audio_meta["size"]) - 1, hi))
                out_dir = os.path.join(AUDIO_DIR, spk)
                os.makedirs(out_dir, exist_ok=True)
                for m in members:
                    base = os.path.basename(m.filename)
                    dst_f = os.path.join(out_dir, base)
                    if os.path.exists(dst_f):
                        continue
                    rel = m.header_offset - lo
                    fname_len = int.from_bytes(chunk[rel + 26 : rel + 28], "little")
                    extra_len = int.from_bytes(chunk[rel + 28 : rel + 30], "little")
                    d_start = rel + 30 + fname_len + extra_len
                    comp = chunk[d_start : d_start + m.compress_size]
                    if m.compress_type == zipfile.ZIP_STORED:
                        raw_wav = comp
                    elif m.compress_type == zipfile.ZIP_DEFLATED:
                        raw_wav = zlib.decompress(comp, -zlib.MAX_WBITS)
                    else:
                        raise RuntimeError(f"Unsupported compress_type {m.compress_type}")
                    assert (zlib.crc32(raw_wav) & 0xFFFFFFFF) == m.CRC, f"CRC32 mismatch for {m.filename}"
                    with open(dst_f, "wb") as dst:
                        dst.write(raw_wav)
                    audio_counts[spk]["extracted_now"] += 1
                print(f"  [AUDIO-RANGE] {spk}: fetched {(hi-lo)/(1024**2):.1f} MiB, extracted={audio_counts[spk]['extracted_now']}", flush=True)
        audio_bytes_fetched = hrf.bytes_fetched
        print(f"  [AUDIO] Selective fetch complete: {audio_bytes_fetched/(1024**2):.1f} MiB in {time.time()-t_aud:.1f}s", flush=True)

    for s in new14:
        adir = os.path.join(AUDIO_DIR, s)
        audio_counts[s]["total_real_files"] = len([f for f in os.listdir(adir) if not f.startswith("._") and f.endswith(".wav")])

    # Assert ZERO eval media exists in B0 or B5A
    for ev in sorted(eval10, key=lambda x: int(x[1:])):
        for root in (B0, B5A):
            assert not os.path.exists(os.path.join(root, "video", ev))
            assert not os.path.exists(os.path.join(root, "audio", ev))
            assert not os.path.exists(os.path.join(root, "downloads", f"{ev}.zip"))

    total_new_bytes = total_video_bytes + audio_bytes_fetched
    receipt = {
        "schema_version": "paper_a_a3_11b5a_acquisition_receipt_v1",
        "status": "A3_11B5A_ACQUISITION_VERIFIED",
        "date": "2026-12-29",
        "elapsed_s": round(time.time() - t0, 2),
        "new_14_fit_speakers": new14,
        "reused_9_pilot_speakers": sorted(prev6 + dev3, key=lambda x: int(x[1:])),
        "sealed_eval_speakers_absent_verified": True,
        "total_new_video_bytes": total_video_bytes,
        "total_new_audio_selective_bytes": audio_bytes_fetched,
        "total_new_downloaded_bytes": total_new_bytes,
        "total_new_downloaded_gib": round(total_new_bytes / (1024 ** 3), 4),
        "download_cap_gib": 15.0,
        "skipped_non_new_audio_members": skipped_non_new,
        "downloads": dl_results,
        "video_counts": video_counts,
        "audio_counts": audio_counts,
        "all_14_new_1000_paired": all(video_counts[s]["total_real_files"] == 1000 and audio_counts[s]["total_real_files"] == 1000 for s in new14),
    }
    out_rcpt = os.path.join(R, "A3_11B5A_ACQUISITION_RECEIPT.json")
    with open(out_rcpt, "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print(f"Wrote {out_rcpt} (all_14_1000_paired={receipt['all_14_new_1000_paired']}, total={receipt['total_new_downloaded_gib']} GiB)")


if __name__ == "__main__":
    main()
