#!/usr/bin/env python3
"""ICME-R11G resumable parallel (8-worker) allowlist-only fetcher for ds003768.

Preserves exact pinned OpenNeuro snapshot verification (ds003768 1.0.13,
commit a3b1ccbc491ab764618bda8611311eb710ebbe38), exact allowlist paths/sizes,
and MD5/SHA-256 checksums verbatim from r11f_fetch_payload.py.
Skips any already-present file whose size and checksum match the allowlist.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import pathlib
import sys
import time
import urllib.request

GQL_URL = "https://openneuro.org/crn/graphql"
DATASET_ID = "ds003768"
SNAPSHOT_TAG = "1.0.13"
SNAPSHOT_COMMIT = "a3b1ccbc491ab764618bda8611311eb710ebbe38"
DOI = "10.18112/openneuro.ds003768.v1.0.13"
MAX_PAYLOAD_BYTES = 25_000_000_000


def post_json(url: str, payload: dict):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "icme-r11g-fetch/1.0"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.load(r)


def get_provider_files() -> dict:
    query = """query($id:ID!,$tag:String!){dataset(id:$id){id latestSnapshot{tag hexsha}}
      snapshot(datasetId:$id,tag:$tag){tag hexsha size files(recursive:true){filename size urls}}}"""
    d = post_json(GQL_URL, {"query": query, "variables": {"id": DATASET_ID, "tag": SNAPSHOT_TAG}})
    if d.get("errors"):
        raise RuntimeError(f"GraphQL errors: {d['errors']}")
    snap = d["data"]["snapshot"]
    if snap["tag"] != SNAPSHOT_TAG or snap["hexsha"] != SNAPSHOT_COMMIT:
        raise RuntimeError(f"Pinned snapshot mismatch: {snap['tag']} {snap['hexsha']}")
    return {f["filename"]: f for f in snap["files"] if not f.get("directory") and f.get("urls")}


def file_hashes(path: pathlib.Path):
    md5 = hashlib.md5()
    sha = hashlib.sha256()
    size = 0
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            size += len(c)
            md5.update(c)
            sha.update(c)
    return size, md5.hexdigest(), sha.hexdigest()


def verify_file(path: pathlib.Path, it: dict):
    if not path.exists() or path.stat().st_size != int(it["size"]):
        return None
    size, md5, sha = file_hashes(path)
    et = it["expected_checksum_type"]
    eh = it["expected_checksum"]
    if et == "md5" and md5 != eh:
        return None
    if et == "sha256_raw_github_at_pinned_commit" and sha != eh:
        return None
    return {"path": it["path"], "size": size, "md5": md5, "sha256": sha, "verified": True}


def download_and_verify(it: dict, url: str, raw_root: pathlib.Path, tries: int = 4):
    dest = raw_root / it["path"]
    cached = verify_file(dest, it)
    if cached is not None:
        return cached
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "icme-r11g-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=240) as resp, open(tmp, "wb") as out:
                while True:
                    c = resp.read(1 << 20)
                    if not c:
                        break
                    out.write(c)
            tmp.replace(dest)
            rec = verify_file(dest, it)
            if rec is None:
                raise RuntimeError(f"checksum/size mismatch after transfer for {it['path']}")
            return rec
        except Exception as e:
            last = e
            if tmp.exists():
                try:
                    tmp.unlink()
                except Exception:
                    pass
            time.sleep(2.0 * (k + 1))
    raise RuntimeError(f"failed {it['path']} after {tries} tries: {last!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allowlist", required=True)
    ap.add_argument("--raw-root", required=True)
    ap.add_argument("--receipt-out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    workers = max(1, min(8, args.workers))
    allow = json.loads(pathlib.Path(args.allowlist).read_text())
    pin = allow["pinned"]
    if (pin["dataset"], pin["tag"], pin["commit"], pin["doi"]) != (DATASET_ID, SNAPSHOT_TAG, SNAPSHOT_COMMIT, DOI):
        raise RuntimeError("Private allowlist pinned identity mismatch")
    items = allow["items"]
    if len(items) != int(allow["allowlist_objects"]) or sum(it["size"] for it in items) != int(allow["allowlist_bytes"]):
        raise RuntimeError("Allowlist aggregate mismatch")
    if sum(it["size"] for it in items) > MAX_PAYLOAD_BYTES:
        raise RuntimeError("Allowlist exceeds 25 GB payload cap")

    provider = get_provider_files()
    raw_root = pathlib.Path(args.raw_root)
    raw_root.mkdir(parents=True, exist_ok=True)
    tasks = []
    for it in items:
        fn = it["path"]
        pf = provider.get(fn)
        if pf is None or int(pf.get("size")) != int(it["size"]) or len(pf.get("urls") or []) != 1:
            raise RuntimeError(f"Provider mismatch for {fn}")
        tasks.append((it, pf["urls"][0]))

    allowset = {it["path"] for it in items}
    t0 = time.time()
    post = []
    done = 0
    # Largest files first minimizes straggler tail
    tasks.sort(key=lambda x: -int(x[0]["size"]))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(download_and_verify, it, url, raw_root) for it, url in tasks]
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            post.append(rec)
            done += 1
            if done % 25 == 0 or done == len(tasks):
                print(f"PROGRESS {done}/{len(tasks)} bytes={sum(x['size'] for x in post)} elapsed={time.time()-t0:.1f}s", flush=True)

    # Remove any leftover .part files
    actual = {str(p.relative_to(raw_root)) for p in raw_root.rglob("*") if p.is_file()}
    if actual != allowset:
        raise RuntimeError(f"Exact allowlist mismatch: extra={len(actual-allowset)} missing={len(allowset-actual)}")
    total = sum(x["size"] for x in post)
    if total != int(allow["allowlist_bytes"]) or total > MAX_PAYLOAD_BYTES:
        raise RuntimeError("Payload aggregate mismatch")

    receipt = {
        "schema": "icme-r11g-ds003768-acq-private-v1",
        "stage": allow.get("stage"), "dataset": DATASET_ID, "tag": SNAPSHOT_TAG,
        "snapshot_commit": SNAPSHOT_COMMIT, "doi": DOI,
        "allowlist_objects": len(items), "transferred_objects": len(post),
        "transferred_bytes": total, "elapsed_seconds": round(time.time() - t0, 1),
        "workers": workers, "verified_all": True, "objects": sorted(post, key=lambda x: x["path"]),
    }
    pathlib.Path(args.receipt_out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.receipt_out).write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"ACQUISITION PASS: stage={receipt['stage']} objects={len(post)} bytes={total} elapsed={receipt['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
