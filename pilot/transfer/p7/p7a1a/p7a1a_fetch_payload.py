#!/usr/bin/env python3
"""Bounded allowlist-only downloader/verifier for P7-A1a ds003768 pilot.

Public-safe implementation: no participant identifiers, private paths or
checksums are hardcoded. Reads a private allowlist JSON prepared before transfer
and queries the pinned OpenNeuro GraphQL snapshot only to resolve provider URLs;
verifies exact allowlist, object size, MD5/SHA-256 before/after transfer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

GQL_URL = "https://openneuro.org/crn/graphql"
DATASET_ID = "ds003768"
SNAPSHOT_TAG = "1.0.13"
SNAPSHOT_COMMIT = "a3b1ccbc491ab764618bda8611311eb710ebbe38"
DOI = "10.18112/openneuro.ds003768.v1.0.13"
MAX_PAYLOAD_BYTES = 2_000_000_000


def post_json(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "p7a1a-pilot/1.0"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.load(resp)


def get_provider_files():
    query = """
    query($id:ID!,$tag:String!){
      dataset(id:$id){
        id
        latestSnapshot{ tag hexsha }
        snapshots{ tag hexsha }
        latestSnapshot @include(if:false){ tag }
      }
      snapshot(datasetId:$id, tag:$tag){
        tag hexsha size
        files(recursive:true){ filename size urls }
      }
    }"""
    data = post_json(GQL_URL, {"query": query, "variables": {"id": DATASET_ID, "tag": SNAPSHOT_TAG}})
    if data.get("errors"):
        raise RuntimeError(f"GraphQL errors: {data['errors']}")
    snap = data["data"]["snapshot"]
    if snap["tag"] != SNAPSHOT_TAG or snap["hexsha"] != SNAPSHOT_COMMIT:
        raise RuntimeError(f"Pinned snapshot mismatch: {snap['tag']} {snap['hexsha']}")
    return {f["filename"]: f for f in snap["files"] if not f.get("directory")}


def stream_download(url: str, dest: Path):
    req = urllib.request.Request(url, headers={"User-Agent": "p7a1a-pilot/1.0"})
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(req, timeout=180) as resp, open(dest, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)


def file_hashes(path: Path):
    md5 = hashlib.md5()
    sha = hashlib.sha256()
    size = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            size += len(chunk)
            md5.update(chunk)
            sha.update(chunk)
    return size, md5.hexdigest(), sha.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allowlist", required=True, help="private allowlist JSON")
    ap.add_argument("--raw-root", required=True, help="private raw output directory")
    ap.add_argument("--receipt-out", required=True, help="private acquisition receipt JSON")
    args = ap.parse_args()

    allow = json.loads(Path(args.allowlist).read_text())
    pin = allow["pinned"]
    if (
        pin["dataset"] != DATASET_ID
        or pin["tag"] != SNAPSHOT_TAG
        or pin["commit"] != SNAPSHOT_COMMIT
        or pin["doi"] != DOI
    ):
        raise RuntimeError("Private allowlist dataset pin does not match frozen P7-A1a pin")
    items = allow["items"]
    if len(items) != 31 or sum(it["size"] for it in items) != 836738141:
        raise RuntimeError("Private allowlist aggregate does not match frozen 31 objects / 836738141 bytes")
    if sum(it["size"] for it in items) > MAX_PAYLOAD_BYTES:
        raise RuntimeError("Allowlist exceeds 2 GB payload cap")

    provider = get_provider_files()
    raw_root = Path(args.raw_root)
    raw_root.mkdir(parents=True, exist_ok=True)

    # Pre-transfer verification of pinned identity, exact paths/sizes/urls and no unapproved items.
    pre = []
    for it in items:
        fn = it["path"]
        if fn not in provider:
            raise RuntimeError(f"Allowlisted object absent from pinned provider snapshot: {fn}")
        pf = provider[fn]
        if pf.get("size") != it["size"]:
            raise RuntimeError(f"Provider size mismatch before transfer for {fn}: {pf.get('size')} != {it['size']}")
        urls = pf.get("urls") or []
        if len(urls) != 1:
            raise RuntimeError(f"Expected exactly one pinned download URL for {fn}, got {len(urls)}")
        pre.append({"path": fn, "size": pf["size"], "url": urls[0], "provider_ok": True})
    allowset = {it["path"] for it in items}
    # Ensure raw root contains no unexpected files before transfer.
    existing = {str(p.relative_to(raw_root)) for p in raw_root.rglob("*") if p.is_file()}
    unexpected = existing - allowset
    if unexpected:
        raise RuntimeError(f"Unexpected pre-existing files in raw root: {sorted(unexpected)[:5]}")

    post = []
    total = 0
    t0 = time.time()
    for it, pre_item in zip(items, pre):
        fn = it["path"]
        dest = raw_root / fn
        stream_download(pre_item["url"], dest)
        size, md5, sha = file_hashes(dest)
        total += size
        expected_type = it.get("expected_checksum_type")
        expected_hash = it.get("expected_checksum")
        if size != it["size"]:
            raise RuntimeError(f"Size mismatch after transfer for {fn}: {size} != {it['size']}")
        if expected_type == "md5" and md5 != expected_hash:
            raise RuntimeError(f"MD5 mismatch for {fn}: {md5} != {expected_hash}")
        if expected_type not in ("md5", "sha256_raw_github_at_pinned_commit"):
            raise RuntimeError(f"Unknown frozen checksum type for {fn}")
        if expected_type.startswith("sha256") and sha != expected_hash:
            raise RuntimeError(f"SHA-256 mismatch for {fn}: {sha} != {expected_hash}")
        post.append(
            {
                "path": fn,
                "size": size,
                "md5": md5,
                "sha256": sha,
                "expected_checksum_type": expected_type,
                "expected_checksum_match": True,
            }
        )
    # Exact allowlist check after transfer.
    actual = {str(p.relative_to(raw_root)) for p in raw_root.rglob("*") if p.is_file()}
    if actual != allowset:
        raise RuntimeError(f"Post-transfer file set differs from allowlist: extra={sorted(actual-allowset)[:5]} missing={sorted(allowset-actual)[:5]}")
    if total > MAX_PAYLOAD_BYTES or total != 836738141:
        raise RuntimeError(f"Payload byte cap/aggregate mismatch: {total}")
    elapsed = time.time() - t0
    receipt = {
        "schema": "p7a1a-private-acquisition-receipt-v1",
        "dataset": DATASET_ID,
        "tag": SNAPSHOT_TAG,
        "snapshot_commit": SNAPSHOT_COMMIT,
        "doi": DOI,
        "allowlist_objects": len(items),
        "transferred_objects": len(post),
        "transferred_bytes": total,
        "elapsed_seconds": elapsed,
        "pre_transfer_provider_verification_passed": True,
        "post_transfer_size_and_checksum_verification_passed": True,
        "post_transfer_exact_allowlist_match": True,
        "payload_cap_bytes_decimal": MAX_PAYLOAD_BYTES,
        "objects": post,
    }
    Path(args.receipt_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.receipt_out).write_text(json.dumps(receipt, indent=2))
    print(f"ACQUISITION PASS: objects={len(post)} bytes={total} elapsed={elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
