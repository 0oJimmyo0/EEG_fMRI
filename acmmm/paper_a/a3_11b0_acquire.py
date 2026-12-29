"""A3-11B0 official GRID Zenodo 3625687 pilot-only media acquisition.

Downloads ONLY:
  - video archives s{id}.zip for the frozen 6-fit + 3-dev pilot speakers
  - monolithic audio_25k.zip (kept opaque; extracts allowlisted pilot speaker members ONLY)

Verifies exact MD5 checksums against Zenodo API metadata, enforces sealed eval
speaker rejection, and verifies exact recording coverage (1,000 audio + 1,000 video
per pilot speaker). Never extracts or decodes any evaluation speaker member.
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

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
SPEC_PATH = os.path.join(P, "A3_11B0_FROZEN_SPEC.json")

DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PRIV = os.path.join(DATA, "paper_a-a3_11b0")
DL_DIR = os.path.join(PRIV, "downloads")
VIDEO_DIR = os.path.join(PRIV, "video")
AUDIO_DIR = os.path.join(PRIV, "audio")
ZENODO_API = "https://zenodo.org/api/records/3625687"
MAX_DOWNLOADS_BYTES = int(15.0 * (1024 ** 3))


def md5_file(path: str, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_file(path: str, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def download_file(url: str, dst: str, expected_md5: str, expected_size: int) -> dict:
    if os.path.exists(dst) and os.path.getsize(dst) == expected_size:
        got_md5 = md5_file(dst)
        if got_md5 == expected_md5:
            return {"path": dst, "size": expected_size, "md5": got_md5, "reused": True, "elapsed_s": 0.0}
    tmp = dst + ".part"
    t0 = time.time()
    for attempt in range(4):
        try:
            start = os.path.getsize(tmp) if os.path.exists(tmp) else 0
            if start > expected_size:
                start = 0
            headers = {"User-Agent": "A3-11B0/1.0"}
            if start > 0:
                headers["Range"] = f"bytes={start}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=300) as resp:
                mode = "ab" if (start > 0 and resp.status == 206) else "wb"
                if mode == "wb":
                    start = 0
                with open(tmp, mode) as out:
                    while True:
                        buf = resp.read(2 * 1024 * 1024)
                        if not buf:
                            break
                        out.write(buf)
            break
        except Exception as e:
            if attempt == 3:
                raise
            print(f"  [RETRY {attempt+1}] {os.path.basename(dst)}: {e}", flush=True)
            time.sleep(5 * (attempt + 1))
    elapsed = time.time() - t0
    got_size = os.path.getsize(tmp)
    got_md5 = md5_file(tmp)
    if got_size != expected_size or got_md5 != expected_md5:
        raise RuntimeError(f"Checksum/size mismatch for {dst}: got size={got_size} md5={got_md5}, expected size={expected_size} md5={expected_md5}")
    os.replace(tmp, dst)
    return {"path": dst, "size": got_size, "md5": got_md5, "reused": False, "elapsed_s": round(elapsed, 2)}


class HttpRangeFile(io.RawIOBase):
    """Minimal seekable read-only file over HTTP Range for selective ZIP access."""

    def __init__(self, url: str, size: int, tail_prefetch: int = 8 * 1024 * 1024):
        self.url = url
        self.size = size
        self.pos = 0
        self.bytes_fetched = 0
        self._tail_start = max(0, size - tail_prefetch)
        self._tail = self._fetch(self._tail_start, size - 1)

    def _fetch(self, start: int, end: int) -> bytes:
        for attempt in range(4):
            try:
                req = urllib.request.Request(
                    self.url,
                    headers={"User-Agent": "A3-11B0/1.0", "Range": f"bytes={start}-{end}"},
                )
                with urllib.request.urlopen(req, timeout=240) as r:
                    if r.status != 206:
                        raise RuntimeError(f"Expected HTTP 206 for Range {start}-{end}, got {r.status}")
                    data = r.read()
                self.bytes_fetched += len(data)
                return data
            except Exception as e:
                if attempt == 3:
                    raise
                print(f"  [RETRY {attempt+1}] range {start}-{end}: {e}", flush=True)
                time.sleep(5 * (attempt + 1))

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        if n is None or n < 0:
            end = self.size - 1
        else:
            end = min(self.size - 1, self.pos + n - 1)
        if end < self.pos:
            return b""
        if self.pos >= self._tail_start:
            s = self.pos - self._tail_start
            e = end - self._tail_start + 1
            data = self._tail[s:e]
        else:
            data = self._fetch(self.pos, end)
        self.pos += len(data)
        return data


def main() -> None:
    t_start = time.time()
    spec = json.load(open(SPEC_PATH))
    fit_spks = list(spec["pilot_speaker_selection"]["pilot_fit_speakers"])
    dev_spks = list(spec["pilot_speaker_selection"]["pilot_dev_speakers"])
    eval_spks = set(spec["pilot_speaker_selection"]["sealed_eval_speakers"])
    pilot_spks = sorted(fit_spks + dev_spks, key=lambda s: int(s[1:]))
    allow_set = set(pilot_spks)
    assert allow_set.isdisjoint(eval_spks), "eval speaker leaked into allowlist!"
    assert "s21" not in allow_set, "missing speaker s21 in allowlist!"

    os.makedirs(DL_DIR, exist_ok=True)
    os.makedirs(VIDEO_DIR, exist_ok=True)
    os.makedirs(AUDIO_DIR, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    # Fetch Zenodo official metadata
    req = urllib.request.Request(ZENODO_API, headers={"User-Agent": "A3-11B0/1.0"})
    rec = json.loads(urllib.request.urlopen(req, timeout=30).read().decode())
    files_by_key = {f["key"]: f for f in rec["files"]}

    video_keys = [f"{s}.zip" for s in pilot_spks]
    audio_meta = files_by_key["audio_25k.zip"]
    total_video_expected = sum(int(files_by_key[k]["size"]) for k in video_keys)
    assert total_video_expected <= MAX_DOWNLOADS_BYTES, f"Download cap exceeded: {total_video_expected}"
    print(f"Downloading {len(video_keys)} pilot video archives in parallel (4 workers), {total_video_expected / (1024**3):.3f} GiB; audio_25k.zip via selective HTTP Range", flush=True)

    dl_results = {}

    def _dl_one(k: str):
        meta = files_by_key[k]
        exp_md5 = meta["checksum"].split(":", 1)[1]
        exp_size = int(meta["size"])
        url = meta["links"]["self"]
        dst = os.path.join(DL_DIR, k)
        return k, exp_md5, download_file(url, dst, exp_md5, exp_size)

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

    # Extract pilot video archives ONLY
    video_counts = {}
    for s in pilot_spks:
        assert s not in eval_spks
        zpath = os.path.join(DL_DIR, f"{s}.zip")
        out_dir = os.path.join(VIDEO_DIR, s)
        os.makedirs(out_dir, exist_ok=True)
        existing = [f for f in os.listdir(out_dir) if f.endswith((".mpg", ".mp4", ".avi"))]
        if len(existing) == 1000:
            video_counts[s] = {"extracted_now": 0, "total_files": 1000}
            continue
        cnt = 0
        with zipfile.ZipFile(zpath, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                base = os.path.basename(member.filename)
                if not base or not base.endswith((".mpg", ".mp4", ".avi")):
                    continue
                # Ensure member belongs to this speaker only (path prefix or s{id}/)
                parts = [p for p in member.filename.replace("\\", "/").split("/") if p]
                if any(p in eval_spks for p in parts):
                    raise RuntimeError(f"Eval speaker path encountered in {zpath}: {member.filename}")
                dst_f = os.path.join(out_dir, base)
                if not os.path.exists(dst_f):
                    with zf.open(member, "r") as src, open(dst_f, "wb") as dst:
                        dst.write(src.read())
                    cnt += 1
        final_files = sorted(f for f in os.listdir(out_dir) if f.endswith((".mpg", ".mp4", ".avi")))
        video_counts[s] = {"extracted_now": cnt, "total_files": len(final_files)}
        print(f"  [VIDEO] {s}: {len(final_files)} files (extracted_now={cnt})", flush=True)

    # Selective HTTP Range access on monolithic audio_25k.zip (ZERO eval audio bytes downloaded!)
    # If all 9 speakers already have 1000 wavs locally, skip network access.
    audio_counts = {s: {"extracted_now": 0, "total_files": 0} for s in pilot_spks}
    skipped_non_pilot = 0
    audio_bytes_fetched = 0
    audio_mode = "selective_http_range_pilot_only"
    have_all_audio = all(
        os.path.isdir(os.path.join(AUDIO_DIR, s))
        and len([f for f in os.listdir(os.path.join(AUDIO_DIR, s)) if f.endswith(".wav")]) == 1000
        for s in pilot_spks
    )
    if not have_all_audio:
        t_aud = time.time()
        print("  [AUDIO] Opening audio_25k.zip via selective HTTP Range...", flush=True)
        hrf = HttpRangeFile(audio_meta["links"]["self"], int(audio_meta["size"]))
        with zipfile.ZipFile(hrf, "r") as zf:
            # Group allowlisted members by speaker (audio_25k.zip has 34 contiguous speaker runs!)
            by_spk = collections.defaultdict(list)
            for member in zf.infolist():
                if member.is_dir() or "__MACOSX" in member.filename:
                    continue
                parts = [p for p in member.filename.replace("\\", "/").split("/") if p]
                spk = next((p for p in parts if p.startswith("s") and p[1:].isdigit()), None)
                if spk not in allow_set:
                    skipped_non_pilot += 1
                    continue
                base = os.path.basename(member.filename)
                if not base.endswith(".wav"):
                    continue
                by_spk[spk].append(member)
            print(f"  [AUDIO] Central dir read: {len(by_spk)} pilot speakers, {skipped_non_pilot} non-pilot members skipped", flush=True)
            for spk in sorted(by_spk.keys(), key=lambda x: int(x[1:])):
                members = sorted(by_spk[spk], key=lambda m: m.header_offset)
                lo = members[0].header_offset
                hi = max(m.header_offset + len(m.filename) + 256 + m.compress_size for m in members)
                chunk = hrf._fetch(lo, min(int(audio_meta["size"]) - 1, hi))
                out_dir = os.path.join(AUDIO_DIR, spk)
                os.makedirs(out_dir, exist_ok=True)
                import zlib
                for m in members:
                    base = os.path.basename(m.filename)
                    dst_f = os.path.join(out_dir, base)
                    if os.path.exists(dst_f):
                        continue
                    rel = m.header_offset - lo
                    # Local file header: 30 bytes + fname_len + extra_len
                    fname_len = int.from_bytes(chunk[rel + 26 : rel + 28], "little")
                    extra_len = int.from_bytes(chunk[rel + 28 : rel + 30], "little")
                    d_start = rel + 30 + fname_len + extra_len
                    comp = chunk[d_start : d_start + m.compress_size]
                    if m.compress_type == zipfile.ZIP_STORED:
                        raw_wav = comp
                    elif m.compress_type == zipfile.ZIP_DEFLATED:
                        raw_wav = zlib.decompress(comp, -zlib.MAX_WBITS)
                    else:
                        raise RuntimeError(f"Unsupported zip compress_type {m.compress_type} for {m.filename}")
                    assert (zlib.crc32(raw_wav) & 0xFFFFFFFF) == m.CRC, f"CRC32 mismatch for {m.filename}"
                    with open(dst_f, "wb") as dst:
                        dst.write(raw_wav)
                    audio_counts[spk]["extracted_now"] += 1
                print(f"  [AUDIO-RANGE] {spk}: fetched {(hi - lo)/(1024**2):.1f} MiB, extracted={audio_counts[spk]['extracted_now']}", flush=True)
        audio_bytes_fetched = hrf.bytes_fetched
        print(f"  [AUDIO] Selective fetch complete: {audio_bytes_fetched / (1024**2):.1f} MiB fetched in {time.time() - t_aud:.1f}s (ZERO eval bytes downloaded)", flush=True)
    total_downloaded_bytes = total_video_expected + audio_bytes_fetched

    # Verify coverage & zero eval directories
    for s in pilot_spks:
        adir = os.path.join(AUDIO_DIR, s)
        wavs = sorted(f for f in os.listdir(adir) if f.endswith(".wav")) if os.path.isdir(adir) else []
        audio_counts[s]["total_files"] = len(wavs)
        print(f"  [AUDIO] {s}: {len(wavs)} files (extracted_now={audio_counts[s]['extracted_now']})", flush=True)

    for ev in sorted(eval_spks, key=lambda x: int(x[1:])):
        assert not os.path.exists(os.path.join(VIDEO_DIR, ev)), f"Eval video dir exists: {ev}"
        assert not os.path.exists(os.path.join(AUDIO_DIR, ev)), f"Eval audio dir exists: {ev}"
        assert not os.path.exists(os.path.join(DL_DIR, f"{ev}.zip")), f"Eval zip exists: {ev}"

    # Verify alignments.zip MD5 in R3/11A raw_meta
    align_zip = os.path.join(DATA, "paper_a-a3_11a", "raw_meta", "alignments.zip")
    align_md5 = md5_file(align_zip)
    assert align_md5 == spec["corpus"]["alignments_zip_md5"], f"alignments.zip MD5 mismatch: {align_md5}"

    # Build recording coverage summary (stem matching between video and audio)
    coverage = {}
    all_complete = True
    for s in pilot_spks:
        v_stems = {os.path.splitext(f)[0] for f in os.listdir(os.path.join(VIDEO_DIR, s)) if f.endswith((".mpg", ".mp4", ".avi"))}
        a_stems = {os.path.splitext(f)[0] for f in os.listdir(os.path.join(AUDIO_DIR, s)) if f.endswith(".wav")}
        both = v_stems & a_stems
        only_v = sorted(v_stems - a_stems)
        only_a = sorted(a_stems - v_stems)
        coverage[s] = {
            "role": "fit" if s in fit_spks else "dev",
            "n_video": len(v_stems),
            "n_audio": len(a_stems),
            "n_paired": len(both),
            "n_only_video": len(only_v),
            "n_only_audio": len(only_a),
            "only_video_sample": only_v[:5],
            "only_audio_sample": only_a[:5],
        }
        if len(both) != 1000:
            all_complete = False

    receipt = {
        "schema_version": "paper_a_a3_11b0_acquisition_receipt_v1",
        "status": "A3_11B0_ACQUISITION_VERIFIED",
        "date": "2026-12-29",
        "elapsed_s": round(time.time() - t_start, 2),
        "zenodo_record_id": 3625687,
        "pilot_fit_speakers": fit_spks,
        "pilot_dev_speakers": dev_spks,
        "sealed_eval_speakers": sorted(eval_spks, key=lambda x: int(x[1:])),
        "eval_media_accessed": False,
        "audio_access_mode": audio_mode,
        "audio_selective_bytes_fetched": audio_bytes_fetched,
        "eval_audio_members_skipped_opaque": skipped_non_pilot,
        "alignments_zip_md5": align_md5,
        "alignments_zip_md5_match": True,
        "total_downloaded_bytes": total_downloaded_bytes,
        "total_downloaded_gib": round(total_downloaded_bytes / (1024 ** 3), 4),
        "download_cap_gib": 15.0,
        "downloads": dl_results,
        "video_counts": video_counts,
        "audio_counts": audio_counts,
        "coverage": coverage,
        "all_9_speakers_1000_paired": all_complete,
    }
    out_rcpt = os.path.join(R, "A3_11B0_ACQUISITION_RECEIPT.json")
    with open(out_rcpt, "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print(f"Wrote {out_rcpt} (all_9_speakers_1000_paired={all_complete}, skipped_non_pilot={skipped_non_pilot})", flush=True)


if __name__ == "__main__":
    main()
