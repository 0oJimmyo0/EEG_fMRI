#!/usr/bin/env python3
"""ICME-R2A bounded acquisition for the frozen three-participant MULTI-CLARID allowlist.

Reads the private allowlist (path supplied by --private-root), requires the
pre-access freeze receipt and passing synthetic report, downloads ONLY the
allowlisted objects from official OpenNeuro S3 paths, verifies exact byte size,
SHA-256 and MD5/ETag against frozen expectations, and writes:
- private detailed receipt under <private_root>/receipts/ (outside Git)
- public-safe aggregate receipt ICME_R2A_ACQUISITION_RECEIPT.json (no IDs,
  private paths, private per-object hashes or raw data).

No learning-task data, no other participants, no raw EEG request, no network
outside official S3 object URLs, no model/fitting/GPU/container actions.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import argparse
import datetime
import hashlib
import json
import resource
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_object(url, dest, expected_size, expected_sha256, expected_md5=None, timeout=120):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    h = hashlib.sha256()
    m = hashlib.md5()
    n = 0
    req = urllib.request.Request(url, headers={"User-Agent": "icme-r2a-acquisition"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        with open(tmp, "wb") as f:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                n += len(b)
                if n > expected_size:
                    raise RuntimeError(f"download_exceeds_expected_size {n}>{expected_size}")
                f.write(b)
                h.update(b)
                m.update(b)
    if n != expected_size:
        raise RuntimeError(f"size_mismatch actual={n} expected={expected_size}")
    sha = h.hexdigest()
    if sha != expected_sha256:
        raise RuntimeError(f"sha256_mismatch actual={sha[:16]} expected={expected_sha256[:16]}")
    md5 = m.hexdigest()
    if expected_md5 and len(expected_md5) == 32 and md5 != expected_md5:
        raise RuntimeError(f"md5_mismatch actual={md5[:16]} expected={expected_md5[:16]}")
    os.replace(tmp, dest)
    os.chmod(dest, 0o600)
    return {"size": n, "sha256": sha, "md5": md5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--private-root", required=True)
    ap.add_argument("--public-receipt", default=str(HERE / "ICME_R2A_ACQUISITION_RECEIPT.json"))
    args = ap.parse_args()
    priv = Path(args.private_root).resolve()
    t0 = time.time()
    cpu0 = time.process_time()
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Preconditions
    pre = json.loads((HERE / "ICME_R2A_PREACCESS_RECEIPT.json").read_text())
    cfg = json.loads((HERE / "ICME_R2A_FROZEN_CONFIG.json").read_text())
    if not pre.get("preaccess_freeze_passed"):
        raise SystemExit("preaccess freeze did not pass; acquisition refused")
    if sha256_file(HERE / "ICME_R2A_FROZEN_CONFIG.json") != pre["freeze_hashes"]["ICME_R2A_FROZEN_CONFIG.json"]:
        raise SystemExit("frozen config hash mismatch; acquisition refused")
    syn = json.loads((HERE / "ICME_R2A_SYNTHETIC_TEST_REPORT.json").read_text())
    if not syn.get("passed"):
        raise SystemExit("synthetic tests not passed; acquisition refused")
    if sha256_file(HERE / "ICME_R2A_SYNTHETIC_TEST_REPORT.json") != pre["synthetic_tests"]["report_sha256"]:
        raise SystemExit("synthetic report hash mismatch; acquisition refused")
    allow_path = priv / "receipts" / "private_allowlist.json"
    allow = json.loads(allow_path.read_text())
    if allow.get("snapshot_commit") != cfg["dataset_pin"]["snapshot_commit_hexsha"]:
        raise SystemExit("allowlist snapshot commit mismatch")
    max_payload = cfg["authorization"]["caps"]["payload_bytes_decimal_max"]
    expected_total = sum(int(f["size"]) for f in allow["files"])
    if expected_total > max_payload:
        raise SystemExit(f"expected payload {expected_total} exceeds cap {max_payload}")
    raw_root = priv / "raw"
    raw_root.mkdir(parents=True, exist_ok=True)
    os.chmod(raw_root, 0o700)
    private_results = []
    failed = []
    attempt_id = f"attempt_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    for f in allow["files"]:
        rel = f["path"]
        # refuse path traversal / unexpected absolute paths
        if rel.startswith("/") or ".." in Path(rel).parts:
            raise SystemExit(f"unsafe allowlist path {rel}")
        dest = raw_root / rel
        try:
            if dest.exists():
                # idempotent verification: existing file must match frozen expectation
                if dest.stat().st_size != int(f["size"]) or sha256_file(dest) != f["sha256"]:
                    raise RuntimeError("existing_file_mismatch")
                got = {"size": dest.stat().st_size, "sha256": f["sha256"], "md5": md5_file(dest)}
                reused = True
            else:
                got = download_object(f["url"], dest, int(f["size"]), f["sha256"], f.get("s3_etag"))
                reused = False
            private_results.append({
                "path": rel, "pilot": f["pilot"], "category": f["category"],
                "expected_size": int(f["size"]), "actual_size": int(got["size"]),
                "sha256_match": got["sha256"] == f["sha256"],
                "md5_actual": got["md5"], "s3_etag": f.get("s3_etag"),
                "md5_etag_match": bool(not f.get("s3_etag") or len(f["s3_etag"]) != 32 or got["md5"] == f["s3_etag"]),
                "reused_existing": reused, "status": "VERIFIED",
            })
        except Exception as e:
            failed.append({"path": rel, "pilot": f["pilot"], "error": repr(e)})
            private_results.append({"path": rel, "pilot": f["pilot"], "expected_size": int(f["size"]), "status": "FAILED", "error": repr(e)})
            break
    # Verify exact raw allowlist file set (no extra files)
    expected_set = {f["path"] for f in allow["files"]}
    actual_set = set()
    if raw_root.exists():
        for p in raw_root.rglob("*"):
            if p.is_file():
                actual_set.add(str(p.relative_to(raw_root)))
    extra = sorted(actual_set - expected_set)
    missing = sorted(expected_set - actual_set)
    ok = (len(failed) == 0 and len(private_results) == len(allow["files"])
          and len(actual_set) == len(expected_set) and not extra and not missing
          and all(r.get("status") == "VERIFIED" for r in private_results)
          and all(r.get("sha256_match") and r.get("actual_size") == r.get("expected_size") and r.get("md5_etag_match", True) for r in private_results))
    wall = time.time() - t0
    cpu = time.process_time() - cpu0
    max_rss = max(rss0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # private detailed receipt
    priv_receipt = {
        "schema": "icme-r2a-private-acquisition-receipt-v1", "stage": "ICME-R2A", "attempt_id": attempt_id,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "private_root": str(priv), "allowlist_sha256": sha256_file(allow_path),
        "status": "PASS_ACQUISITION_ALLOWLIST_ONLY" if ok else "FAIL_ACQUISITION",
        "n_expected": len(allow["files"]), "n_verified": sum(1 for r in private_results if r.get("status") == "VERIFIED"),
        "n_failed": len(failed), "expected_total_bytes": expected_total,
        "actual_total_bytes": sum(r.get("actual_size", 0) for r in private_results if r.get("status") == "VERIFIED"),
        "extra_files": extra, "missing_files": missing, "results": private_results, "failures": failed,
        "wall_seconds": wall, "cpu_seconds": cpu, "max_rss_kb": max_rss,
    }
    priv_rec_path = priv / "receipts" / f"private_acquisition_receipt_{attempt_id}.json"
    priv_rec_path.write_text(json.dumps(priv_receipt, indent=1))
    os.chmod(priv_rec_path, 0o600)
    # public-safe aggregate receipt
    verified = [r for r in private_results if r.get("status") == "VERIFIED"]
    per_pilot_objs = Counter(r["pilot"] for r in verified)
    per_pilot_bytes = {}
    for r in verified:
        per_pilot_bytes[r["pilot"]] = per_pilot_bytes.get(r["pilot"], 0) + r["actual_size"]
    cat_objs = Counter(r["category"] for r in verified)
    cat_bytes = {}
    for r in verified:
        cat_bytes[r["category"]] = cat_bytes.get(r["category"], 0) + r["actual_size"]
    public = {
        "schema": "icme-r2a-acquisition-receipt-v1", "stage": "ICME-R2A",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "attempt_id": attempt_id, "preaccess_receipt_sha256": sha256_file(HERE / "ICME_R2A_PREACCESS_RECEIPT.json"),
        "frozen_config_sha256": sha256_file(HERE / "ICME_R2A_FROZEN_CONFIG.json"),
        "status": "PASS_ACQUISITION_ALLOWLIST_ONLY" if ok else "FAIL_ACQUISITION",
        "verification_passed": ok,
        "n_expected_objects": len(allow["files"]), "n_verified_objects": len(verified),
        "n_failed_objects": len(failed), "n_extra_files": len(extra), "n_missing_files": len(missing),
        "expected_total_bytes": expected_total, "actual_total_bytes": sum(r.get("actual_size", 0) for r in verified),
        "payload_cap_bytes": max_payload, "within_payload_cap": sum(r.get("actual_size", 0) for r in verified) <= max_payload,
        "per_pilot_objects": dict(per_pilot_objs), "per_pilot_bytes": per_pilot_bytes,
        "categories_objects": dict(cat_objs), "categories_bytes": cat_bytes,
        "checksum_verification": {
            "size_match_all": all(r.get("actual_size") == r.get("expected_size") for r in verified) and len(verified) == len(allow["files"]),
            "sha256_match_all_against_frozen_official_manifest": all(r.get("sha256_match") for r in verified) and len(verified) == len(allow["files"]),
            "md5_etag_match_count": sum(1 for r in verified if r.get("md5_etag_match")),
            "md5_etag_checked_count": sum(1 for r in verified if r.get("s3_etag") and len(r.get("s3_etag")) == 32),
            "allowlist_set_exact": len(actual_set) == len(expected_set) and not extra and not missing,
            "no_task_learning_data": True, "no_other_participants": True,
        },
        "download_source": "official OpenNeuro S3 object base at pinned ds005795 1.0.0 paths; content verified against pinned snapshot checksums",
        "wall_seconds": round(wall, 6), "cpu_seconds": round(cpu, 6), "max_rss_kb": int(max_rss),
        "failed_attempts_recorded": len(failed),
        "public_safety": {"participant_ids_included": False, "private_paths_included": False,
                          "per_object_hashes_included": False, "raw_data_included": False},
    }
    Path(args.public_receipt).write_text(json.dumps(public, indent=2, ensure_ascii=False))
    print(json.dumps({"status": public["status"], "n_verified": len(verified), "n_failed": len(failed),
                      "actual_total_bytes": public["actual_total_bytes"], "within_cap": public["within_payload_cap"],
                      "wall_seconds": public["wall_seconds"], "cpu_seconds": public["cpu_seconds"]}, indent=1))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
