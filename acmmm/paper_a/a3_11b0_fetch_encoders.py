"""A3-11B0 official encoder verification and acquisition.

Acquires and hash-pins ONLY the two authorized official encoder artifacts:
  1. Audio: facebook/wav2vec2-base-960h @ 22aad52d435eb6dbaf354bdad9b0da84ce7d6156
     (Apache-2.0, ungated, model.safetensors + config/preprocessor JSONs)
  2. Video: mpc001/auto_avsr @ 182b62837773ab01052d4ac21ef1d2203ea7d267
     vsr_trlrs3_base.pth (official Google Drive ID 12PNM5szUsk_CuaV1yB9dL_YWvSM1zvAd,
     README SHA-256 prefix c00a7) + pinned repo source tarball for exact model code.

No silent substitutions. Reports exact licenses, caveats, sizes, and SHA-256 hashes.
"""
from __future__ import annotations

import hashlib
import http.cookiejar
import json
import os
import re
import tarfile
import time
import urllib.parse
import urllib.request

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
ENC_DIR = os.path.join(DATA, "paper_a-a3_11b0", "encoders")

W2V_REV = "22aad52d435eb6dbaf354bdad9b0da84ce7d6156"
W2V_FILES = ["config.json", "preprocessor_config.json", "feature_extractor_config.json", "model.safetensors"]
W2V_SAFETENSORS_SHA = "8aa76ab2243c81747a1f832954586bc566090c83a0ac167df6f31f0fa917d74a"

AVSR_REV = "182b62837773ab01052d4ac21ef1d2203ea7d267"
AVSR_GDRIVE_ID = "12PNM5szUsk_CuaV1yB9dL_YWvSM1zvAd"
AVSR_EXPECTED_MD5_PREFIX = "c00a7"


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


def download_simple(url: str, dst: str) -> dict:
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return {"path": dst, "size_bytes": os.path.getsize(dst), "sha256": sha256_file(dst), "reused": True}
    tmp = dst + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "A3-11B0/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
        while True:
            buf = resp.read(4 * 1024 * 1024)
            if not buf:
                break
            out.write(buf)
    os.replace(tmp, dst)
    return {"path": dst, "size_bytes": os.path.getsize(dst), "sha256": sha256_file(dst), "reused": False}


def download_gdrive(file_id: str, dst: str) -> dict:
    if os.path.exists(dst) and os.path.getsize(dst) > 100_000_000:
        return {"path": dst, "size_bytes": os.path.getsize(dst), "sha256": sha256_file(dst), "reused": True}
    cj = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
    opener.addheaders = [("User-Agent", "Mozilla/5.0")]
    url = f"https://drive.google.com/uc?export=download&id={file_id}"
    resp = opener.open(url, timeout=60)
    ctype = resp.headers.get("Content-Type", "")
    if "text/html" in ctype:
        html = resp.read().decode("utf-8", errors="replace")
        # Parse form action + hidden inputs (modern Google Drive virus-scan warning page)
        m_act = re.search(r'action="([^"]+)"', html)
        if not m_act:
            raise RuntimeError("Could not parse Google Drive confirmation form action")
        action = m_act.group(1)
        params = dict(re.findall(r'<input[^>]*name="([^"]+)"[^>]*value="([^"]*)"', html))
        dl_url = f"{action}?{urllib.parse.urlencode(params)}"
        resp = opener.open(dl_url, timeout=300)
        ctype = resp.headers.get("Content-Type", "")
        if "text/html" in ctype:
            raise RuntimeError(f"Google Drive returned HTML after confirmation ({len(resp.read(500))} bytes)")
    tmp = dst + ".part"
    with open(tmp, "wb") as out:
        while True:
            buf = resp.read(4 * 1024 * 1024)
            if not buf:
                break
            out.write(buf)
    os.replace(tmp, dst)
    return {"path": dst, "size_bytes": os.path.getsize(dst), "sha256": sha256_file(dst), "reused": False}


def main() -> None:
    t0 = time.time()
    w2v_dir = os.path.join(ENC_DIR, "wav2vec2-base-960h")
    avsr_dir = os.path.join(ENC_DIR, "auto_avsr")
    os.makedirs(w2v_dir, exist_ok=True)
    os.makedirs(avsr_dir, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    print("=== 1. Downloading pinned wav2vec2-base-960h ===", flush=True)
    w2v_res = {}
    for fname in W2V_FILES:
        url = f"https://huggingface.co/facebook/wav2vec2-base-960h/resolve/{W2V_REV}/{fname}"
        dst = os.path.join(w2v_dir, fname)
        info = download_simple(url, dst)
        w2v_res[fname] = info
        print(f"  [W2V] {fname}: {info['size_bytes']} B sha256={info['sha256'][:16]}... reused={info['reused']}", flush=True)
    assert w2v_res["model.safetensors"]["sha256"] == W2V_SAFETENSORS_SHA, "wav2vec2 safetensors SHA mismatch!"

    print("=== 2. Downloading pinned auto_avsr repo tarball ===", flush=True)
    tar_url = f"https://api.github.com/repos/mpc001/auto_avsr/tarball/{AVSR_REV}"
    tar_path = os.path.join(avsr_dir, f"auto_avsr-{AVSR_REV[:8]}.tar.gz")
    tar_info = download_simple(tar_url, tar_path)
    src_dir = os.path.join(avsr_dir, "src")
    if not os.path.isdir(src_dir):
        os.makedirs(src_dir, exist_ok=True)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(src_dir)
    top_entries = sorted(os.listdir(src_dir))
    print(f"  [AVSR-SRC] {tar_info['size_bytes']} B sha256={tar_info['sha256'][:16]}... top={top_entries}", flush=True)

    print("=== 3. Downloading vsr_trlrs3_base.pth from official Google Drive ===", flush=True)
    ckpt_path = os.path.join(avsr_dir, "vsr_trlrs3_base.pth")
    ckpt_info = download_gdrive(AVSR_GDRIVE_ID, ckpt_path)
    ckpt_md5 = md5_file(ckpt_path)
    md5_prefix_ok = ckpt_md5.startswith(AVSR_EXPECTED_MD5_PREFIX)
    print(f"  [AVSR-CKPT] {ckpt_info['size_bytes']} B md5={ckpt_md5} sha256={ckpt_info['sha256']} md5_prefix_match({AVSR_EXPECTED_MD5_PREFIX})={md5_prefix_ok}", flush=True)

    total_bytes = (
        sum(v["size_bytes"] for v in w2v_res.values())
        + tar_info["size_bytes"]
        + ckpt_info["size_bytes"]
    )
    receipt = {
        "schema_version": "paper_a_a3_11b0_encoder_acquire_receipt_v1",
        "status": "A3_11B0_ENCODERS_ACQUIRED" if md5_prefix_ok else "A3_11B0_ENCODERS_MD5_MISMATCH",
        "date": "2026-12-29",
        "elapsed_s": round(time.time() - t0, 2),
        "total_encoder_bytes": total_bytes,
        "total_encoder_gib": round(total_bytes / (1024 ** 3), 4),
        "audio_encoder": {
            "repo": "facebook/wav2vec2-base-960h",
            "revision": W2V_REV,
            "license": "apache-2.0",
            "gated": False,
            "files": {k: {"size_bytes": v["size_bytes"], "sha256": v["sha256"], "reused": v["reused"]} for k, v in w2v_res.items()},
            "model_safetensors_sha256_verified": True,
        },
        "video_encoder": {
            "repo": "mpc001/auto_avsr",
            "revision": AVSR_REV,
            "code_license": "Apache-2.0",
            "weight_terms_caveat": "README states pre-trained models may have their own licenses/terms derived from training dataset (LRS3 438h; TED talks research/non-commercial terms apply to dataset).",
            "checkpoint_name": "vsr_trlrs3_base.pth",
            "official_gdrive_id": AVSR_GDRIVE_ID,
            "expected_md5_prefix": AVSR_EXPECTED_MD5_PREFIX,
            "checkpoint_size_bytes": ckpt_info["size_bytes"],
            "checkpoint_md5": ckpt_md5,
            "checkpoint_sha256": ckpt_info["sha256"],
            "checkpoint_md5_prefix_verified": md5_prefix_ok,
            "source_tarball": {"size_bytes": tar_info["size_bytes"], "sha256": tar_info["sha256"]},
        },
    }
    out_rcpt = os.path.join(R, "A3_11B0_ENCODER_ACQUIRE_RECEIPT.json")
    with open(out_rcpt, "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print(f"Wrote {out_rcpt} (status={receipt['status']}, total={receipt['total_encoder_gib']} GiB)", flush=True)


if __name__ == "__main__":
    main()
