#!/usr/bin/env python3
"""Bounded NATVIEW rest-object acquisition under the P4-B1 readiness receipt."""
from __future__ import annotations

import concurrent.futures
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time
import urllib.request

P4_DIR = Path(__file__).resolve().parent
WORKTREE = P4_DIR.parents[2]
ROOT = WORKTREE.parents[1]
PRIVATE = WORKTREE.parent / "runs/p4-external-validation"
ACQ = PRIVATE / "acquisition"
ALLOWLIST = ACQ / "allowlist.json"
RAW = PRIVATE / "raw"
READINESS = P4_DIR / "P4B_ACQUISITION_READINESS_RECEIPT.json"
RECEIPT = P4_DIR / "P4B_ACQUISITION_RECEIPT.json"
LOCAL_MANIFEST = ACQ / "local_raw_manifest_private.json"
SCHEMA = "p4b-acquisition-receipt-v1"
PREFIX = "s3://fcp-indi/data/Projects/NATVIEW_EEGFMRI/"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path: Path, data: dict, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    os.chmod(tmp, mode)
    os.replace(tmp, path)
    os.chmod(path, mode)


def require_readiness() -> dict:
    if not READINESS.is_file():
        raise PermissionError("P4-B1 readiness receipt missing")
    r = json.loads(READINESS.read_text())
    if r.get("schema") != "p4b-acquisition-readiness-receipt-v1" or r.get("readiness_verdict") != "PASS":
        raise PermissionError("P4-B1 readiness receipt is not PASS")
    if r.get("scientific_outcomes_examined_for_gate") is not False:
        raise PermissionError("readiness gate must not depend on outcomes")
    for section in ("code_sha256", "config_sha256", "reused_sha256"):
        for rel, expected in r[section].items():
            path = WORKTREE / rel
            if not path.is_file() or sha256(path) != expected:
                raise PermissionError(f"stale readiness binding: {rel}")
    if sha256(ALLOWLIST) != r["provider_allowlist"]["allowlist_sha256"]:
        raise PermissionError("allowlist changed since readiness receipt")
    if r["transfer_accounting"]["projected_total_bytes_decimal"] > r["caps"]["transfer_bytes_decimal"]:
        raise PermissionError("transfer cap exceeded")
    return r


def rel_from_key(key: str) -> str:
    if not key.startswith(PREFIX):
        raise ValueError(f"unexpected provider key prefix: {key}")
    rel = key[len(PREFIX):]
    if rel.startswith("/") or ".." in Path(rel).parts:
        raise ValueError("unsafe provider key")
    return rel


def fetch_one(item: dict) -> dict:
    key = item["url_key"]
    rel = rel_from_key(key)
    dest = RAW / rel
    expected = int(item["bytes"])
    dest.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if dest.is_file():
        actual = dest.stat().st_size
        if actual != expected:
            raise RuntimeError(f"existing file size mismatch for {rel}: {actual} != {expected}")
        return {"url_key": key, "relative_path": rel, "category": item["category"],
                "bytes": actual, "sha256": sha256(dest), "resumed": True}
    url = key.replace("s3://fcp-indi/", "https://fcp-indi.s3.amazonaws.com/")
    temp = dest.with_name(dest.name + f".part-{os.getpid()}")
    h = hashlib.sha256()
    total = 0
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "p4b-acquisition"})
        with urllib.request.urlopen(req, timeout=120) as resp, temp.open("wb") as out:
            while True:
                block = resp.read(1 << 20)
                if not block:
                    break
                total += len(block)
                if total > expected:
                    raise RuntimeError(f"download exceeded expected size for {rel}")
                h.update(block)
                out.write(block)
            out.flush()
            os.fsync(out.fileno())
        if total != expected:
            raise RuntimeError(f"size mismatch for {rel}: got {total}, expected {expected}")
        os.chmod(temp, 0o600)
        os.replace(temp, dest)
        os.chmod(dest, 0o600)
        return {"url_key": key, "relative_path": rel, "category": item["category"],
                "bytes": total, "sha256": h.hexdigest(), "resumed": False}
    except Exception:
        try:
            temp.unlink()
        except FileNotFoundError:
            pass
        raise


def main() -> int:
    start = time.monotonic()
    readiness = require_readiness()
    manifest = json.loads(ALLOWLIST.read_text())
    objects = manifest["objects"]
    if len(objects) != 436 or sum(int(o["bytes"]) for o in objects) != 4_808_204_848:
        raise AssertionError("unexpected allowlist contents")
    cap = int(readiness["caps"]["transfer_bytes_decimal"])
    if manifest["total_bytes"] > cap:
        raise AssertionError("allowlist exceeds cap")
    RAW.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(RAW, 0o700)
    workers = int(os.environ.get("P4B_DOWNLOAD_WORKERS", "6"))
    workers = max(1, min(workers, 12))
    records = []
    done_bytes = 0
    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch_one, item): item for item in objects}
        for i, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            item = futures[fut]
            try:
                rec = fut.result()
                records.append(rec)
                done_bytes += int(rec["bytes"])
            except Exception as exc:
                failed.append({"key_hash": hashlib.sha256(item["url_key"].encode()).hexdigest()[:12], "error": str(exc)})
            if i % 25 == 0 or i == len(objects):
                print(f"acquisition {i}/{len(objects)} objects, {done_bytes/1e9:.3f} GB, "
                      f"failed={len(failed)}, wall={time.monotonic()-start:.1f}s", flush=True)
    if failed:
        raise RuntimeError(f"{len(failed)} acquisition failures: {failed[:3]}")
    if sum(r["bytes"] for r in records) != manifest["total_bytes"]:
        raise AssertionError("acquired byte total mismatch")
    # Ensure no unexpected files in raw tree.
    expected_rels = {rel_from_key(item["url_key"]) for item in objects}
    actual_rels = {str(p.relative_to(RAW)) for p in RAW.rglob("*") if p.is_file()}
    extra = sorted(actual_rels - expected_rels)
    missing = sorted(expected_rels - actual_rels)
    if extra or missing:
        raise AssertionError(f"raw tree mismatch extra={extra[:3]} missing={missing[:3]}")
    records_by_key = {r["url_key"]: r for r in records}
    local_manifest = {
        "schema": "p4b-local-raw-manifest-v1",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "readiness_receipt_sha256": sha256(READINESS),
        "allowlist_sha256": sha256(ALLOWLIST),
        "object_count": len(records),
        "total_bytes": sum(int(r["bytes"]) for r in records),
        "note": "Local SHA-256 values are computed locally; provider ETags are opaque and not treated as cryptographic authentication.",
        "objects": sorted(records, key=lambda r: r["relative_path"]),
    }
    write_json(LOCAL_MANIFEST, local_manifest, mode=0o600)
    by_cat = {}
    for r in records:
        c = by_cat.setdefault(r["category"], {"count": 0, "bytes": 0})
        c["count"] += 1
        c["bytes"] += int(r["bytes"])
    usage = sum(p.stat().st_size for p in PRIVATE.rglob("*") if p.is_file())
    wall = round(time.monotonic() - start, 3)
    receipt = {
        "schema": SCHEMA,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "created_utc_epoch": time.time(),
        "readiness_receipt_sha256": sha256(READINESS),
        "allowlist_sha256": sha256(ALLOWLIST),
        "base_commit": readiness["base_commit"],
        "object_count": len(records),
        "bytes_total": sum(int(r["bytes"]) for r in records),
        "all_size_checks_passed": True,
        "local_raw_manifest_sha256": sha256(LOCAL_MANIFEST),
        "categories": by_cat,
        "extra_files": 0,
        "missing_files": 0,
        "provider_checksum_note": "Provider ETags are opaque; local SHA-256 hashes recorded privately. Sizes match provider HEAD metadata; no provider cryptographic checksum claim.",
        "transfer_cap_bytes_decimal": cap,
        "remaining_transfer_bytes_decimal": cap - (int(readiness["transfer_accounting"]["atlas_asset_bytes"]) + sum(int(r["bytes"]) for r in records)),
        "workers": workers,
        "private_root_bytes_after": usage,
        "wall_seconds": wall,
        "max_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "gpu_jobs_launched": 0,
        "acceptance_state": "ACQUIRED_PENDING_QUALIFICATION",
    }
    write_json(RECEIPT, receipt, mode=0o644)
    print(json.dumps({"receipt": str(RECEIPT), "objects": len(records),
                      "bytes": receipt["bytes_total"], "wall_seconds": wall,
                      "state": receipt["acceptance_state"]}, indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"P4-B1 ACQUISITION FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
