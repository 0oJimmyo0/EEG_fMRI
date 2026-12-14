"""Fail-closed, exact-allowlist transfer for the MM-2F public spatial assets.

Uses Python's standard ``urllib.request`` HTTPS client and ``hashlib`` digest
interfaces. Source documentation: https://docs.python.org/3/library/urllib.request.html
and https://docs.python.org/3/library/hashlib.html.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from urllib.parse import urlparse


EXPECTED_IDS = {f"A{i}" for i in range(1, 10)}
EXPECTED_TOTAL = 242_634_642
ALLOWED_HOSTS = {"raw.githubusercontent.com", "templateflow.s3.amazonaws.com"}
MANIFEST_SCHEMA = "acmmm-mm2f-spatial-assets-v1"
RECEIPT_SCHEMA = "acmmm-mm2f-preflight-v1"
CHUNK_SIZE = 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def git_blob_sha1(data: bytes) -> str:
    header = f"blob {len(data)}\0".encode("ascii")
    return hashlib.sha1(header + data).hexdigest()


def validate_manifest(manifest: dict, expected_ids: set[str] = EXPECTED_IDS) -> int:
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise ValueError("unexpected manifest schema")
    if manifest.get("status") != "FROZEN_ALLOWLIST_PENDING_FRESH_RECEIPT":
        raise ValueError("manifest is not the frozen pre-transfer allowlist")
    assets = manifest.get("assets")
    if not isinstance(assets, list) or {a.get("id") for a in assets} != expected_ids:
        raise ValueError("asset IDs do not exactly match the approved allowlist")
    if len(assets) != len(expected_ids):
        raise ValueError("duplicate or missing asset ID")
    total = 0
    for asset in assets:
        size = asset.get("bytes")
        if not isinstance(size, int) or size <= 0:
            raise ValueError(f"invalid size for {asset.get('id')}")
        total += size
        parsed = urlparse(asset.get("url", ""))
        if parsed.scheme != "https" or parsed.hostname not in ALLOWED_HOSTS:
            raise ValueError(f"unapproved HTTPS source for {asset.get('id')}")
        if not parsed.path or ".." in parsed.path.split("/"):
            raise ValueError(f"unsafe source path for {asset.get('id')}")
        provider = asset.get("provider_identity", {})
        kind, value = provider.get("type"), provider.get("value", "")
        if kind == "git_blob_sha1":
            if not re.fullmatch(r"[0-9a-f]{40}", value):
                raise ValueError(f"invalid Git blob identity for {asset.get('id')}")
        elif kind == "s3_etag_md5":
            if not re.fullmatch(r"[0-9a-f]{32}", value):
                raise ValueError(f"invalid S3 ETag/MD5 identity for {asset.get('id')}")
        else:
            raise ValueError(f"unsupported provider identity for {asset.get('id')}")
    if total != manifest.get("total_expected_bytes"):
        raise ValueError("manifest total does not equal sum of individual sizes")
    if expected_ids == EXPECTED_IDS and total != EXPECTED_TOTAL:
        raise ValueError("production allowlist byte total changed")
    return total


def verify_asset_bytes(asset: dict, data: bytes, response_etag: str | None = None) -> str:
    if len(data) != asset["bytes"]:
        raise ValueError(f"byte count mismatch for {asset['id']}")
    provider = asset["provider_identity"]
    if provider["type"] == "git_blob_sha1":
        actual = git_blob_sha1(data)
        if actual != provider["value"]:
            raise ValueError(f"Git blob identity mismatch for {asset['id']}")
    elif provider["type"] == "s3_etag_md5":
        actual = hashlib.md5(data).hexdigest()
        if actual != provider["value"]:
            raise ValueError(f"S3 object MD5 mismatch for {asset['id']}")
        if response_etag is not None and response_etag.strip('"') != provider["value"]:
            raise ValueError(f"HTTP ETag mismatch for {asset['id']}")
    else:
        raise ValueError(f"unsupported provider identity for {asset['id']}")
    return hashlib.sha256(data).hexdigest()


def _load_private_receipt(path: Path, manifest_path: Path, destination: Path) -> dict:
    info = path.lstat()
    if path.is_symlink() or not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600:
        raise ValueError("private preflight receipt must be a regular file with mode 0600")
    receipt = json.loads(path.read_text())
    if receipt.get("schema") != RECEIPT_SCHEMA or receipt.get("status") != "PREFLIGHT_VERIFIED_FOR_SPATIAL_ASSET_TRANSFER":
        raise ValueError("fresh MM-2F transfer preflight receipt is absent or not valid")
    if receipt.get("stage") != "MM-2F" or receipt.get("authorization_track") != "ACM Multimedia / NeuroPlatonic":
        raise ValueError("receipt is not bound to the approved ACM MM-2F scope")
    if receipt.get("manifest_sha256") != sha256_file(manifest_path):
        raise ValueError("receipt does not bind the current asset manifest")
    current_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if receipt.get("repository_commit") != current_commit:
        raise ValueError("receipt is stale for the current repository commit")
    dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True)
    if dirty:
        raise ValueError("worktree is dirty; refresh receipt after committing reviewed changes")
    if Path(receipt.get("destination", "")).resolve() != destination.resolve():
        raise ValueError("destination differs from the one bound by the receipt")
    if receipt.get("asset_count") != len(EXPECTED_IDS) or receipt.get("asset_total_bytes") != EXPECTED_TOTAL:
        raise ValueError("receipt has a different asset count or transfer total")
    if receipt.get("new_signal_bytes") != 0 or receipt.get("checkpoint_transfer_authorized") is not False:
        raise ValueError("receipt does not preserve the no-signal/no-checkpoint transfer boundary")
    return receipt


def _safe_destination(destination: Path, repository_root: Path) -> None:
    resolved = destination.resolve()
    worktrees = subprocess.check_output(["git", "worktree", "list", "--porcelain"], text=True)
    roots = [Path(line.removeprefix("worktree ")).resolve() for line in worktrees.splitlines() if line.startswith("worktree ")]
    roots.append(repository_root.resolve())
    if any(resolved == root or root in resolved.parents for root in roots):
        raise ValueError("asset destination must be outside every Git worktree")
    if destination.exists() and destination.is_symlink():
        raise ValueError("destination may not be a symlink")
    destination.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(destination, 0o700)
    info = destination.stat()
    if stat.S_IMODE(info.st_mode) != 0o700 or info.st_uid != os.getuid():
        raise ValueError("destination ownership or privacy mode is incorrect")


def _filename(asset: dict) -> str:
    name = Path(urlparse(asset["url"]).path).name
    if not name or name in {".", ".."} or "/" in name or "\\" in name:
        raise ValueError(f"unsafe destination name for {asset['id']}")
    return f"{asset['id']}_{name}"


def download_assets(manifest_path: Path, receipt_path: Path, destination: Path) -> dict:
    manifest = json.loads(manifest_path.read_text())
    total = validate_manifest(manifest)
    receipt = _load_private_receipt(receipt_path, manifest_path, destination)
    repository_root = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip())
    _safe_destination(destination, repository_root)
    free = shutil.disk_usage(destination).free
    if free < total:
        raise ValueError("insufficient local free space for exact allowlist")
    allowed_names = {_filename(asset) for asset in manifest["assets"]} | {"MM2F_asset_download_receipt_private.json"}
    unexpected = {p.name for p in destination.iterdir()} - allowed_names
    if unexpected:
        raise ValueError("destination contains files outside the exact asset allowlist")

    results = []
    for asset in manifest["assets"]:
        final = destination / _filename(asset)
        if final.exists():
            if not final.is_file() or final.is_symlink() or final.stat().st_size != asset["bytes"]:
                raise ValueError(f"unexpected pre-existing object at {asset['id']} destination")
            digest = sha256_file(final)
            if asset["provider_identity"]["type"] == "git_blob_sha1":
                h = hashlib.sha1()
                h.update(f"blob {asset['bytes']}\0".encode("ascii"))
                with final.open("rb") as f:
                    while chunk := f.read(CHUNK_SIZE):
                        h.update(chunk)
                if h.hexdigest() != asset["provider_identity"]["value"]:
                    raise ValueError(f"pre-existing Git object mismatch for {asset['id']}")
            else:
                h = hashlib.md5()
                with final.open("rb") as f:
                    while chunk := f.read(CHUNK_SIZE):
                        h.update(chunk)
                if h.hexdigest() != asset["provider_identity"]["value"]:
                    raise ValueError(f"pre-existing S3 object mismatch for {asset['id']}")
            results.append({"id": asset["id"], "bytes": asset["bytes"], "sha256": digest, "status": "VERIFIED_EXISTING"})
            continue

        request = urllib.request.Request(asset["url"], headers={"User-Agent": "ACMMM-NeuroPlatonic-MM2F/1.0"})
        part_path = None
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                final_url = urlparse(response.geturl())
                if final_url.scheme != "https" or final_url.hostname != urlparse(asset["url"]).hostname:
                    raise ValueError(f"unexpected HTTPS redirect for {asset['id']}")
                if response.status != 200:
                    raise ValueError(f"unexpected HTTP status {response.status} for {asset['id']}")
                content_length = response.headers.get("Content-Length")
                if content_length is not None and int(content_length) != asset["bytes"]:
                    raise ValueError(f"provider size changed for {asset['id']}")
                etag = response.headers.get("ETag")
                fd, tmp_name = tempfile.mkstemp(prefix=f".{asset['id']}.", suffix=".part", dir=destination)
                part_path = Path(tmp_name)
                os.fchmod(fd, 0o600)
                sha256 = hashlib.sha256()
                provider_sha1 = hashlib.sha1(f"blob {asset['bytes']}\0".encode("ascii"))
                md5 = hashlib.md5()
                count = 0
                with os.fdopen(fd, "wb") as output:
                    while chunk := response.read(CHUNK_SIZE):
                        count += len(chunk)
                        if count > asset["bytes"]:
                            raise ValueError(f"provider sent more than the frozen size for {asset['id']}")
                        output.write(chunk)
                        sha256.update(chunk)
                        provider_sha1.update(chunk)
                        md5.update(chunk)
                if count != asset["bytes"]:
                    raise ValueError(f"truncated transfer for {asset['id']}")
                provider = asset["provider_identity"]
                expected = provider_sha1.hexdigest() if provider["type"] == "git_blob_sha1" else md5.hexdigest()
                if expected != provider["value"]:
                    raise ValueError(f"provider content identity mismatch for {asset['id']}")
                if provider["type"] == "s3_etag_md5" and etag and etag.strip('"') != provider["value"]:
                    raise ValueError(f"S3 response ETag mismatch for {asset['id']}")
            os.replace(part_path, final)
            os.chmod(final, 0o600)
            results.append({"id": asset["id"], "bytes": count, "sha256": sha256.hexdigest(), "status": "DOWNLOADED_AND_VERIFIED"})
        except Exception:
            if part_path is not None:
                part_path.unlink(missing_ok=True)
            raise

    result = {
        "schema": "acmmm-mm2f-asset-download-v1",
        "status": "ALL_NINE_ASSETS_VERIFIED",
        "repository_commit": receipt["repository_commit"],
        "manifest_sha256": sha256_file(manifest_path),
        "preflight_receipt_sha256": sha256_file(receipt_path),
        "total_bytes": total,
        "assets": results,
    }
    result_path = destination / "MM2F_asset_download_receipt_private.json"
    if result_path.exists():
        raise ValueError("download receipt already exists; do not overwrite audit history")
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    os.chmod(result_path, 0o600)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = download_assets(args.manifest, args.receipt, args.destination)
    except Exception as exc:
        print(f"MM-2F transfer stopped: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"status": result["status"], "total_bytes": result["total_bytes"], "assets": len(result["assets"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
