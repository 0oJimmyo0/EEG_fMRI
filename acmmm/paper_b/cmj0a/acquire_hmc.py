#!/usr/bin/env python3
"""Bounded resumable HMC v1.1 acquisition for CMJ-0A (130 nonsealed subjects only).

Uses frozen partition manifest + sealed guard + official SHA256SUMS.txt.
Never accesses sealed subjects or downloads full archive.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sealed_guard import SealedGuard, SealedAccessError, default_manifest_path

PRIMARY_BASE = "https://physionet.org/files/hmc-sleep-staging/1.1/"
FALLBACK_BASE = "https://physionet-open.s3.amazonaws.com/hmc-sleep-staging/1.1/"
CAP_NETWORK_BYTES = 20_000_000_000
CAP_STORAGE_BYTES = 20_000_000_000
USER_AGENT = "CMJ-0A-HMC-acquisition/1.0"


def utcnow() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_sha256sums(path: Path) -> dict[str, tuple[str, str]]:
    out = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        digest, rel = line.split(None, 1)
        rel = rel.strip().lstrip("*")
        out[rel] = (digest.lower(), rel)
    if len(out) != 457:
        raise ValueError(f"expected 457 official SHA256SUMS entries, got {len(out)}")
    return out


def endpoint_candidates(primary: str, fallback: str) -> list[str]:
    bases = [primary]
    if fallback and fallback != primary:
        bases.append(fallback)
    return [b.rstrip("/") + "/" for b in bases]


def head_size(url: str, timeout: float = 30.0) -> tuple[int | None, str | None, int, str]:
    """HEAD only a single allowlisted path; returns (size, etag, status, final_url)."""
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        size = resp.headers.get("Content-Length")
        etag = resp.headers.get("ETag")
        status = getattr(resp, "status", 200)
        final = resp.geturl()
        return (int(size) if size is not None else None), etag, int(status), final


def probe_file(base: str, rel: str, guard: SealedGuard, timeout: float = 30.0) -> dict:
    rel = guard.assert_path_allowed(rel)
    url = base + rel
    try:
        size, etag, status, final = head_size(url, timeout)
        return {"ok": True, "url": url, "final_url": final, "status": status, "size": size, "etag": etag}
    except Exception as exc:
        return {"ok": False, "url": url, "error": f"{type(exc).__name__}: {exc}"}


def plan_files(guard: SealedGuard, sums: dict[str, tuple[str, str]]) -> list[dict]:
    files = []
    for rel in guard.authorized_files():
        guard.assert_path_allowed(rel)
        if rel not in sums:
            raise ValueError(f"allowlisted file missing from official SHA256SUMS: {rel}")
        digest, _ = sums[rel]
        parts = rel.split("/")[1]
        subject = next(sid for sid in guard.authorized_subjects if parts.startswith(sid))
        if parts == f"{subject}.edf":
            suffix = ".edf"
        elif parts == f"{subject}_sleepscoring.edf":
            suffix = "_sleepscoring.edf"
        elif parts == f"{subject}_sleepscoring.txt":
            suffix = "_sleepscoring.txt"
        else:
            raise ValueError(f"unexpected allowlist name {rel}")
        files.append({"rel_path": rel, "subject_id": subject, "partition": guard.partition_of(subject),
                      "suffix": suffix, "expected_sha256": digest})
    if len(files) != 390 or len({f["rel_path"] for f in files}) != 390:
        raise ValueError("expected exactly 390 unique authorized files")
    return files


def download_one(item: dict, bases: list[str], out_root: Path, guard: SealedGuard, timeout: float = 120.0,
                 max_retries: int = 3) -> dict:
    rel = guard.assert_path_allowed(item["rel_path"])
    dest = out_root / rel
    if out_root.resolve() not in dest.resolve().parents:
        raise SealedAccessError(f"destination escapes private root: {dest}")
    expected = item["expected_sha256"]
    rec = dict(item)
    rec.update({"bytes_expected": None, "bytes_downloaded_this_call": 0, "source_url": None, "status": None})
    if dest.is_file():
        actual = sha256_file(dest)
        if actual == expected:
            rec.update({"bytes_expected": dest.stat().st_size, "status": "SKIPPED_VERIFIED"})
            return rec
        rec.update({"status": "FAILED_EXISTING_HASH_MISMATCH", "actual_sha256": actual})
        return rec
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = Path(str(dest) + ".part")
    last_err = None
    for attempt in range(1, max_retries + 1):
        for base in bases:
            url = base + rel
            try:
                existing = part.stat().st_size if part.is_file() else 0
                headers = {"User-Agent": USER_AGENT}
                if existing > 0:
                    headers["Range"] = f"bytes={existing}-"
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    status = getattr(resp, "status", 200)
                    if existing > 0 and status == 206:
                        mode = "ab"
                        start = existing
                    else:
                        mode = "wb"
                        start = 0
                    clen = resp.headers.get("Content-Length")
                    rec["bytes_expected"] = (int(clen) + start) if clen is not None else None
                    got = 0
                    with open(part, mode) as f:
                        while True:
                            chunk = resp.read(1 << 20)
                            if not chunk:
                                break
                            f.write(chunk)
                            got += len(chunk)
                rec["bytes_downloaded_this_call"] += got
                rec["source_url"] = resp.geturl()
                actual = sha256_file(part)
                if actual != expected:
                    failed = Path(str(part) + ".hash_mismatch")
                    if failed.exists():
                        failed.unlink()
                    os.replace(part, failed)
                    rec.update({"status": "FAILED_HASH_MISMATCH", "actual_sha256": actual,
                                "part_bytes": part.stat().st_size if part.exists() else 0})
                    return rec
                os.replace(part, dest)
                rec.update({"status": "DOWNLOADED_VERIFIED", "actual_sha256": actual,
                            "final_bytes": dest.stat().st_size})
                return rec
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                time.sleep(min(2 * attempt, 5))
    rec.update({"status": "FAILED_DOWNLOAD", "error": last_err})
    return rec


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(default_manifest_path()))
    ap.add_argument("--sums", default="/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0a/refs/cmj0p/hmc_metadata/SHA256SUMS.txt")
    ap.add_argument("--output-root", default="/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0a/raw")
    ap.add_argument("--receipt-dir", default="/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0a/acquisition")
    ap.add_argument("--primary-base", default=PRIMARY_BASE)
    ap.add_argument("--fallback-base", default=FALLBACK_BASE)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--head-check", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--network-cap-bytes", type=int, default=CAP_NETWORK_BYTES)
    ap.add_argument("--storage-cap-bytes", type=int, default=CAP_STORAGE_BYTES)
    ap.add_argument("--existing-stage-storage-bytes", type=int, default=0)
    ap.add_argument("--receipt-tag", default="v1")
    args = ap.parse_args()

    guard = SealedGuard(args.manifest)
    sums_path = Path(args.sums)
    sums = parse_sha256sums(sums_path)
    files = plan_files(guard, sums)
    bases = endpoint_candidates(args.primary_base, args.fallback_base)
    allowlist_blob = json.dumps([{"rel_path": f["rel_path"], "expected_sha256": f["expected_sha256"]} for f in files],
                                sort_keys=True, separators=(",", ":")).encode()
    allowlist_sha = hashlib.sha256(allowlist_blob).hexdigest()
    started = utcnow()
    receipt = {
        "schema": "cmj0a-hmc-acquisition-receipt-v1",
        "stage": "CMJ-0A Task 3 bounded acquisition",
        "started_utc": started, "dry_run": bool(args.dry_run), "head_check": bool(args.head_check),
        "partition_manifest": str(Path(args.manifest).resolve()),
        "partition_manifest_sha256": sha256_file(Path(args.manifest)),
        "official_sha256sums_path": str(sums_path.resolve()),
        "official_sha256sums_sha256": sha256_file(sums_path),
        "allowlist_file_count": len(files), "allowlist_sha256": allowlist_sha,
        "endpoint_bases": bases,
        "caps": {"network_bytes": args.network_cap_bytes, "storage_bytes": args.storage_cap_bytes},
        "sealed_subjects_accessed": 0, "sealed_files_accessed": 0,
    }

    if args.head_check:
        # Probe only explicit allowlisted paths; never list sealed objects.
        head_results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {}
            for base in bases:
                for item in files:
                    futs[pool.submit(probe_file, base, item["rel_path"], guard)] = (base, item["rel_path"])
            for fut in concurrent.futures.as_completed(futs):
                r = fut.result()
                r["base"] = futs[fut][0]
                head_results.append(r)
        # Prefer primary if it gives size; otherwise fallback.
        per_rel = {}
        for r in head_results:
            rel = r["url"][len(r.get("base", "")):]
            if r.get("ok"):
                cur = per_rel.get(rel)
                if cur is None or (cur.get("base") != bases[0] and r["base"] == bases[0]):
                    per_rel[rel] = r
        sizes = {}
        errors = []
        for item in files:
            rel = item["rel_path"]
            r = per_rel.get(rel)
            if r is None or r.get("size") is None:
                errors.append(rel)
            else:
                sizes[rel] = r["size"]
        total_expected = sum(sizes.values())
        receipt["head_check_summary"] = {
            "files_with_content_length": len(sizes), "files_expected": len(files),
            "missing_or_error": len(errors), "error_sample": errors[:10],
            "total_authorized_bytes": total_expected,
            "within_network_cap": total_expected <= args.network_cap_bytes,
            "within_storage_cap_with_existing": (total_expected + args.existing_stage_storage_bytes) <= args.storage_cap_bytes,
        }
        write_json(Path(args.receipt_dir) / f"acquisition_head_check_{args.receipt_tag}.json", receipt)
        if errors:
            print(json.dumps(receipt["head_check_summary"], indent=2))
            return 2
        if total_expected > args.network_cap_bytes or (total_expected + args.existing_stage_storage_bytes) > args.storage_cap_bytes:
            print(json.dumps(receipt["head_check_summary"], indent=2))
            return 3

    if args.dry_run:
        receipt["ended_utc"] = utcnow()
        receipt["status"] = "DRY_RUN_OK"
        write_json(Path(args.receipt_dir) / f"acquisition_dry_run_{args.receipt_tag}.json", receipt)
        print(json.dumps({"status": "DRY_RUN_OK", "allowlist_files": len(files), "allowlist_sha256": allowlist_sha}, indent=2))
        return 0

    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(download_one, item, bases, out_root, guard): item for item in files}
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            rec = fut.result()
            records.append(rec)
            if i % 20 == 0 or rec.get("status") not in ("DOWNLOADED_VERIFIED", "SKIPPED_VERIFIED"):
                print(f"[{i}/{len(files)}] {rec['rel_path']} {rec['status']}", flush=True)
            if rec.get("status") not in ("DOWNLOADED_VERIFIED", "SKIPPED_VERIFIED"):
                # Fail closed: cancel pending work, preserve partial evidence.
                for pending in futs:
                    pending.cancel()
                break
    records.sort(key=lambda x: x["rel_path"])
    failures = [r for r in records if r.get("status") not in ("DOWNLOADED_VERIFIED", "SKIPPED_VERIFIED")]
    total_files = len(records)
    verified_files = sum(1 for r in records if r.get("status") in ("DOWNLOADED_VERIFIED", "SKIPPED_VERIFIED"))
    total_bytes = sum((r.get("final_bytes") or 0) for r in records if r.get("status") == "DOWNLOADED_VERIFIED")
    skipped_bytes = sum(r.get("bytes_expected") or 0 for r in records if r.get("status") == "SKIPPED_VERIFIED")
    downloaded_bytes = sum(int(r.get("bytes_downloaded_this_call", 0)) for r in records)
    private_receipt = dict(receipt)
    private_receipt.update({
        "ended_utc": utcnow(),
        "status": "VERIFIED" if not failures and verified_files == 390 else "FAILED",
        "file_count_planned": 390, "file_count_processed": total_files,
        "verified_file_count": verified_files, "failure_count": len(failures),
        "files": records,
        "totals": {"verified_bytes": total_bytes + skipped_bytes, "downloaded_this_call_bytes": downloaded_bytes,
                   "skipped_verified_bytes": skipped_bytes},
    })
    write_json(Path(args.receipt_dir) / f"acquisition_private_receipt_{args.receipt_tag}.json", private_receipt)
    public = {
        "schema": "cmj0a-hmc-acquisition-and-provenance-manifest-v1",
        "stage": "CMJ-0A Task 3",
        "status": private_receipt["status"],
        "started_utc": started, "ended_utc": private_receipt["ended_utc"],
        "dataset": {"name": "HMC sleep staging", "version": "1.1", "doi": "10.13026/t79q-fr32",
                    "official_url": "https://physionet.org/content/hmc-sleep-staging/1.1/", "license": "CC BY 4.0"},
        "partition_manifest_sha256": receipt["partition_manifest_sha256"],
        "allowlist_file_count": 390, "allowlist_sha256": allowlist_sha,
        "authorized_subject_count": 130,
        "partition_subject_counts": {"source_train": 90, "validation": 20, "dev_test": 20},
        "sealed_subject_count": 21, "sealed_subjects_accessed": 0, "sealed_files_accessed": 0,
        "endpoint_bases": bases, "official_sha256sums_sha256": receipt["official_sha256sums_sha256"],
        "file_count_processed": total_files, "verified_file_count": verified_files, "failure_count": len(failures),
        "totals": private_receipt["totals"],
        "private_raw_root": str(out_root),
        "private_receipt_path": str((Path(args.receipt_dir) / f"acquisition_private_receipt_{args.receipt_tag}.json").resolve()),
        "notes": "Only 130 nonsealed subjects/390 allowlisted files were targeted; no full archive; individual file SHA-256 verified against official SHA256SUMS.txt; sealed subjects never requested.",
    }
    write_json(Path(args.receipt_dir) / f"acquisition_public_manifest_{args.receipt_tag}.json", public)
    print(json.dumps({"status": private_receipt["status"], "verified": verified_files, "failures": len(failures),
                      "totals": private_receipt["totals"]}, indent=2))
    return 0 if private_receipt["status"] == "VERIFIED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
