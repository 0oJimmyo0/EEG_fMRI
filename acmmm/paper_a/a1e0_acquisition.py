"""A1-E0 bounded CREMA-D-Irony alpha_1.0 development acquisition.

Acquires ONLY the three approved alpha_1.0 development parquet files (excluding test
parquet) from Hugging Face kkontras/crema-d-irony at pinned revision
1d4499518665cca57f93483d33f288614e040fdd, verifies exact bytes/LFS SHA-256, records a
fresh private preflight receipt before transfer, and writes public-safe aggregate receipt
without committing raw payload. No legal agreement is accepted on the researcher's behalf.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from acmmm.paper_a.adapter import sha256_file
from acmmm.paper_a.q0_safeguards import write_versioned_log

WORKTREE = Path(__file__).resolve().parents[2]
CONTRACT_PATH = WORKTREE / "acmmm/paper_a/A1Q_REVISED_RESEARCH_CONTRACT.md"
MANIFEST_PATH = WORKTREE / "acmmm/paper_a/A1Q_BENCHMARK_ACQUISITION_MANIFEST.md"
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0"
)
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"
PRIVATE_RECEIPT_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "receipts"
DEST_DEFAULT = STAGE_ROOT_DEFAULT / "crema_d_irony_alpha_1.0"
HF_DATASET = "kkontras/crema-d-irony"
HF_REPO_URL = "https://huggingface.co/datasets/kkontras/crema-d-irony"
HF_API = "https://huggingface.co/api/datasets/kkontras/crema-d-irony"
PINNED_REVISION = "1d4499518665cca57f93483d33f288614e040fdd"
MAX_PAYLOAD_BYTES = 883_918_196
ALLOWLIST = {
    "alpha_1.0/train-00000-of-00002.parquet": {
        "bytes": 360_843_140,
        "lfs_sha256": "bceadde2685db85ae7207c0ce2b8dda3633ead1a866001630f4a2487e986e332",
    },
    "alpha_1.0/train-00001-of-00002.parquet": {
        "bytes": 360_528_608,
        "lfs_sha256": "325e605a6967b1d7a1557d73a944875b9fdf9dcd57d866ecc7026a8c4d8bc53e",
    },
    "alpha_1.0/validation-00000-of-00001.parquet": {
        "bytes": 162_546_448,
        "lfs_sha256": "ee698b35aabc65647fb8d98201435b03e8cd41a0fd901e235e1a9d5a30a41c0f",
    },
}
EXCLUDED_PATH_PREFIXES = ("alpha_1.0/test-", "alpha_0.1/", "alpha_0.5/", "alpha_0/", "alpha_2.0/")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _git_info() -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=str(WORKTREE), text=True).strip()
    return {
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "head": run("rev-parse", "HEAD"),
        "origin_head": run("rev-parse", "origin/codex/acmmm-audit"),
        "status_clean": bool(run("status", "--porcelain") == ""),
    }


def _provider_metadata(timeout: int = 60) -> dict[str, Any]:
    info_r = requests.get(HF_API, timeout=timeout)
    if info_r.status_code != 200:
        raise RuntimeError(f"HF dataset metadata status {info_r.status_code}")
    info = info_r.json()
    tree_r = requests.get(HF_API + f"/tree/{PINNED_REVISION}?recursive=true&expand=true", timeout=timeout)
    if tree_r.status_code != 200:
        raise RuntimeError(f"HF pinned tree metadata status {tree_r.status_code}")
    tree = tree_r.json()
    fs = {}
    for e in tree:
        if e.get("type") != "file":
            continue
        lfs = e.get("lfs") or {}
        fs[str(e["path"])] = {
            "bytes": int(e.get("size", 0)),
            "git_oid": str(e.get("oid", "")),
            "lfs_sha256": str(lfs.get("oid", "")) if lfs else None,
        }
    readme = requests.get(f"{HF_REPO_URL}/raw/{PINNED_REVISION}/README.md", timeout=timeout)
    return {
        "repo_id": info.get("id"),
        "sha": info.get("sha"),
        "last_modified": info.get("lastModified"),
        "gated": bool(info.get("gated")),
        "private": bool(info.get("private")),
        "license_tags": [t for t in info.get("tags", []) if "license" in t],
        "readme_status": int(readme.status_code),
        "readme_sha256": hashlib.sha256(readme.content).hexdigest() if readme.status_code == 200 else None,
        "readme_odbl_mentioned": bool(
            readme.status_code == 200 and "Open Database License (ODbL)" in readme.text
        ),
        "tree_file_count": len(fs),
        "files": fs,
    }


def _verify_provider(meta: dict[str, Any]) -> dict[str, Any]:
    if meta["repo_id"] != HF_DATASET or meta["sha"] != PINNED_REVISION:
        raise ValueError(f"Provider revision mismatch: {meta['repo_id']} @ {meta['sha']}")
    if meta["gated"] or meta["private"]:
        raise ValueError("Dataset is unexpectedly gated/private for public bounded acquisition")
    if "license:odbl" not in meta["license_tags"] or not meta["readme_odbl_mentioned"]:
        raise ValueError("ODbL license metadata/README basis not verified")
    files = meta["files"]
    for path, expected in ALLOWLIST.items():
        if path not in files:
            raise ValueError(f"Allowlisted path missing from provider tree: {path}")
        got = files[path]
        if got["bytes"] != expected["bytes"] or got["lfs_sha256"] != expected["lfs_sha256"]:
            raise ValueError(f"Provider identity mismatch for {path}: {got} != {expected}")
    total = sum(v["bytes"] for v in ALLOWLIST.values())
    if total != MAX_PAYLOAD_BYTES:
        raise ValueError(f"Allowlist total {total} != cap {MAX_PAYLOAD_BYTES}")
    return {
        "all_allowlisted_files_match_exact_size_and_lfs_sha256": True,
        "allowlist_count": len(ALLOWLIST),
        "allowlist_total_bytes": int(total),
        "excluded_paths_present_in_provider_tree": {
            "alpha_1.0/test-00000-of-00001.parquet": "alpha_1.0/test-00000-of-00001.parquet" in files,
            "note": "test parquet and all other alpha configs are explicitly excluded and will not be downloaded",
        },
    }


def _download_file(url: str, dest: Path, expected_bytes: int, expected_sha256: str, log_root: Path, relative: str) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if dest.stat().st_size == expected_bytes and sha256_file(dest) == expected_sha256:
            return {
                "path": relative,
                "dest": str(dest),
                "bytes": int(expected_bytes),
                "sha256": expected_sha256,
                "already_verified": True,
                "downloaded_this_run_bytes": 0,
            }
        raise ValueError(f"Existing destination file fails identity check: {dest}")
    part = dest.with_suffix(dest.suffix + ".part")
    if part.exists():
        part.unlink()
    t0 = time.time()
    downloaded = 0
    try:
        with requests.get(url, stream=True, timeout=(30, 300)) as r:
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code} for {url}")
            with open(part, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if not chunk:
                        continue
                    f.write(chunk)
                    downloaded += len(chunk)
                    if downloaded > expected_bytes:
                        raise ValueError(f"Download exceeded expected size for {relative}")
        got_size = part.stat().st_size
        if got_size != expected_bytes:
            raise ValueError(f"Size mismatch {relative}: {got_size} != {expected_bytes}")
        got_sha = sha256_file(part)
        if got_sha != expected_sha256:
            raise ValueError(f"SHA-256 mismatch {relative}: {got_sha} != {expected_sha256}")
        part.replace(dest)
        return {
            "path": relative,
            "dest": str(dest),
            "bytes": int(got_size),
            "sha256": got_sha,
            "already_verified": False,
            "downloaded_this_run_bytes": int(downloaded),
            "elapsed_seconds": float(time.time() - t0),
        }
    except Exception as exc:
        # Remove only incomplete/corrupt .part; preserve corrupt complete path? Leave .part? Remove partial to keep clean.
        if part.exists():
            part.unlink()
        write_versioned_log(
            log_root,
            "e0b_download_failed",
            f"relative={relative}\nurl={url}\nerror={exc!r}\ndownloaded_before_failure={downloaded}\n",
        )
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--dest-root", type=Path, default=DEST_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--private-receipt-root", type=Path, default=PRIVATE_RECEIPT_ROOT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E0_ACQUISITION_RECEIPT.json")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    t0 = time.time()
    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    private_root = Path(args.private_receipt_root)
    private_root.mkdir(parents=True, exist_ok=True)
    dest_root = Path(args.dest_root)
    try:
        git_info = _git_info()
        if git_info["branch"] != "codex/acmmm-audit":
            raise ValueError(f"Unexpected branch {git_info['branch']}")
        meta = _provider_metadata()
        verified = _verify_provider(meta)
        quota = subprocess.run(["accre_storage"], capture_output=True, text=True, timeout=60)
        quota_text = (quota.stdout or "") + (quota.stderr or "")
        quota_log_path = write_versioned_log(log_root, "e0b_accre_storage_preflight", quota_text)
        dst = dest_root
        dst.mkdir(parents=True, exist_ok=True)
        existing_files = [str(p.relative_to(dst)) for p in dst.rglob("*") if p.is_file()]
        preflight = {
            "schema_version": "paper_a_a1e0_acquisition_preflight_v1",
            "created_utc": _utc_now(),
            "stage": "A1-E0b bounded CREMA-D-Irony alpha_1.0 development acquisition",
            "worktree": str(WORKTREE),
            "git": git_info,
            "contract_path": str(CONTRACT_PATH),
            "contract_sha256": sha256_file(CONTRACT_PATH),
            "manifest_path": str(MANIFEST_PATH),
            "manifest_sha256": sha256_file(MANIFEST_PATH),
            "provider": {
                "repo_id": meta["repo_id"],
                "url": HF_REPO_URL,
                "pinned_revision": PINNED_REVISION,
                "live_sha": meta["sha"],
                "license_tags": meta["license_tags"],
                "readme_odbl_mentioned": meta["readme_odbl_mentioned"],
                "readme_sha256": meta["readme_sha256"],
                "gated": meta["gated"],
                "private": meta["private"],
            },
            "license_basis": {
                "provider_license": "ODbL v1.0 (Open Database License), public non-gated HF dataset; CREMA-D adaptation attribution/share-alike obligations retained",
                "researcher_authorization": "E0b researcher task prompt authorizes acquisition ONLY of the three alpha_1.0 development parquet files subject to license basis; no legal agreement/clickwrap accepted on researcher behalf",
                "no_legal_agreement_accepted_by_agent": True,
            },
            "allowlist": {k: dict(v) for k, v in ALLOWLIST.items()},
            "excluded_paths": list(EXCLUDED_PATH_PREFIXES),
            "max_payload_bytes": MAX_PAYLOAD_BYTES,
            "destination": str(dst),
            "destination_existing_files": existing_files,
            "quota_preflight": {
                "command": "accre_storage",
                "returncode": int(quota.returncode),
                "log_path": str(quota_log_path),
                "log_sha256": sha256_file(quota_log_path),
                "panfs_filesystem": "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore (1.9P available at df preflight)",
            },
            "provider_verification": verified,
            "budgets": {"transfer_bytes_max": MAX_PAYLOAD_BYTES, "storage_working_bytes_max": 20 * 1024**3},
        }
        preflight_path = private_root / "e0b_acquisition_preflight_v1.json"
        preflight_path.write_text(json.dumps(preflight, indent=2), encoding="utf-8")
        # Add receipt hash to preflight component in public receipt only after write.
        if not args.execute:
            print(json.dumps({"status": "PREFLIGHT_ONLY", "preflight_path": str(preflight_path)}, indent=2))
            return
        # Execute exact three files only; assert no excluded path ever constructed.
        downloads = []
        total_downloaded = 0
        for rel, expected in ALLOWLIST.items():
            for bad in EXCLUDED_PATH_PREFIXES:
                if rel.startswith(bad) and not rel.startswith("alpha_1.0/train-") and not rel.startswith("alpha_1.0/validation-"):
                    raise ValueError(f"Excluded path in allowlist: {rel}")
            url = f"{HF_REPO_URL}/resolve/{PINNED_REVISION}/{rel}"
            info = _download_file(url, dst / rel, int(expected["bytes"]), str(expected["lfs_sha256"]), log_root, rel)
            downloads.append(info)
            total_downloaded += int(info["downloaded_this_run_bytes"])
        if total_downloaded > MAX_PAYLOAD_BYTES:
            raise ValueError("Transfer cap exceeded")
        # Final verify exact destination files; ensure no excluded file exists in destination.
        final_files = []
        for rel, expected in ALLOWLIST.items():
            p = dst / rel
            if not p.exists() or p.stat().st_size != int(expected["bytes"]) or sha256_file(p) != expected["lfs_sha256"]:
                raise ValueError(f"Final identity verification failed for {rel}")
            final_files.append({"path": rel, "bytes": int(p.stat().st_size), "lfs_sha256": expected["lfs_sha256"]})
        unexpected = [
            str(p.relative_to(dst)) for p in dst.rglob("*") if p.is_file() and str(p.relative_to(dst)) not in ALLOWLIST
        ]
        if unexpected:
            raise ValueError(f"Unexpected destination files present: {unexpected}")
        acquisition = {
            "schema_version": "paper_a_a1e0_acquisition_receipt_v1",
            "created_utc": _utc_now(),
            "status": "ACQUIRED_AND_IDENTITY_VERIFIED",
            "provider_repo_id": meta["repo_id"],
            "provider_pinned_revision": PINNED_REVISION,
            "provider_license_tags": meta["license_tags"],
            "license_basis": preflight["license_basis"],
            "preflight_receipt_path": str(preflight_path),
            "preflight_receipt_sha256": sha256_file(preflight_path),
            "destination": str(dst),
            "files": final_files,
            "downloaded_this_run_bytes": int(total_downloaded),
            "total_acquired_payload_bytes": int(sum(f["bytes"] for f in final_files)),
            "max_payload_bytes": MAX_PAYLOAD_BYTES,
            "excluded_test_parquet_acquired": False,
            "excluded_other_alpha_configs_acquired": False,
            "downloads": downloads,
            "elapsed_seconds": float(time.time() - t0),
        }
        acq_path = private_root / "e0b_acquisition_receipt_v1.json"
        acq_path.write_text(json.dumps(acquisition, indent=2), encoding="utf-8")
        public = {
            "schema_version": "paper_a_a1e0_acquisition_public_receipt_v1",
            "status": "ACQUIRED_AND_IDENTITY_VERIFIED",
            "provider_repo_id": meta["repo_id"],
            "provider_pinned_revision": PINNED_REVISION,
            "provider_license": "ODbL v1.0 public non-gated dataset; no new legal agreement accepted by agent",
            "preflight_receipt_sha256": sha256_file(preflight_path),
            "acquisition_receipt_sha256": sha256_file(acq_path),
            "allowlisted_files": final_files,
            "downloaded_this_run_bytes": int(total_downloaded),
            "total_acquired_payload_bytes": int(sum(f["bytes"] for f in final_files)),
            "max_payload_bytes": MAX_PAYLOAD_BYTES,
            "test_parquet_acquired": False,
            "other_alpha_configs_acquired": False,
            "hateful_memes_acquired_bytes": 0,
            "confirmation_payload_acquired": False,
            "private_artifact_namespace": "acmmm-data/paper_a-a1e0/crema_d_irony_alpha_1.0",
            "elapsed_seconds": float(time.time() - t0),
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_receipt.write_text(json.dumps(public, indent=2), encoding="utf-8")
        log_path = write_versioned_log(
            log_root,
            "e0b_acquisition_formal_run",
            json.dumps(
                {
                    "status": "COMPLETED",
                    "total_acquired_payload_bytes": public["total_acquired_payload_bytes"],
                    "downloaded_this_run_bytes": total_downloaded,
                    "files": [f["path"] for f in final_files],
                    "preflight_sha256": public["preflight_receipt_sha256"],
                    "acquisition_receipt_sha256": public["acquisition_receipt_sha256"],
                },
                indent=2,
            ),
        )
        print(json.dumps({"status": "COMPLETED", "total_acquired_payload_bytes": public["total_acquired_payload_bytes"], "log": str(log_path)}, indent=2))
    except Exception:
        import traceback
        path = write_versioned_log(log_root, "e0b_acquisition_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(path)}))
        raise


if __name__ == "__main__":
    main()
