"""MM-5D bounded 352-object manifest & S3 acquisition for ds006040 v1.0.2 sub-010..sub-017."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

from acmmm.qa.mm5d_prospective import QUAL_ROLES


S3_BASE = "https://s3.amazonaws.com/openneuro.org/ds006040"
MAX_TRANSFER_BYTES = 22_000_000_000


def build_qual_manifest_paths(qual_roles: tuple[str, ...] = QUAL_ROLES) -> list[str]:
    """Build exact 352-object relative paths for sub-010..sub-017 (44 objects/subject)."""
    paths: list[str] = []
    for s in qual_roles:
        assert s in {f"sub-{i:03d}" for i in range(10, 18)}, f"Unauthorized subject: {s}"
        for ft in ("GRAD", "IMGRAD"):
            for rn in ("run-1", "run-2"):
                paths.append(f"{s}/func/{s}_task-{ft}_{rn}_bold.json")
                paths.append(f"derivatives/{s}/func/{s}_task-{ft}_{rn}_desc-confounds_timeseries.tsv")
                paths.append(f"derivatives/{s}/func/{s}_task-{ft}_{rn}_desc-confounds_timeseries.json")
                paths.append(f"derivatives/{s}/func/{s}_task-{ft}_{rn}_space-MNI152NLin2009cAsym_desc-brain_mask.json")
                paths.append(f"derivatives/{s}/func/{s}_task-{ft}_{rn}_space-MNI152NLin2009cAsym_desc-brain_mask.nii.gz")
                paths.append(f"derivatives/{s}/func/{s}_task-{ft}_{rn}_space-MNI152NLin2009cAsym_desc-preproc_bold.json")
                paths.append(f"derivatives/{s}/func/{s}_task-{ft}_{rn}_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz")
        for et in ("GRADON", "IMGRADON"):
            for rn in ("run-1", "run-2"):
                paths.append(f"{s}/eeg/{s}_task-{et}_{rn}_eeg.json")
                paths.append(f"derivatives/{s}/eeg/{s}_task-{et}_{rn}_desc-anc0qrsrm_eeg.json")
                paths.append(f"derivatives/{s}/eeg/{s}_task-{et}_{rn}_desc-anc0qrsrm_eeg.fdt")
                paths.append(f"derivatives/{s}/eeg/{s}_task-{et}_{rn}_desc-anc0qrsrm_eeg.set")
    assert len(paths) == 352, len(paths)
    return paths


def acquire_manifest(raw_root: Path, receipt_out: Path) -> dict:
    """Download the 352 allowlisted objects from verified-TLS OpenNeuro S3 with transfer cap check."""
    paths = build_qual_manifest_paths()
    records = []
    total_bytes = 0
    for idx, rel in enumerate(paths, 1):
        url = f"{S3_BASE}/{rel}"
        dest = raw_root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.stat().st_size > 0:
            sz = dest.stat().st_size
            total_bytes += sz
            records.append({"path": rel, "bytes": sz, "status": "existing"})
            continue
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(url, timeout=120) as resp:
            cl = int(resp.headers.get("Content-Length", "0"))
            if total_bytes + cl > MAX_TRANSFER_BYTES:
                raise RuntimeError(f"Transfer cap {MAX_TRANSFER_BYTES} exceeded at {rel}")
            h = hashlib.sha256()
            sz = 0
            with tmp.open("wb") as fh:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
                    h.update(chunk)
                    sz += len(chunk)
            etag = resp.headers.get("ETag", "").strip('"')
        tmp.replace(dest)
        total_bytes += sz
        if total_bytes > MAX_TRANSFER_BYTES:
            raise RuntimeError(f"Transfer cap {MAX_TRANSFER_BYTES} exceeded after {rel}")
        records.append({"path": rel, "bytes": sz, "sha256": h.hexdigest(), "etag": etag, "status": "downloaded"})
        if idx % 44 == 0:
            print(f"[MM-5D Acquire] {idx}/352 objects, total_bytes={total_bytes}", flush=True)

    receipt = {"n_objects": len(records), "total_bytes": total_bytes, "records": records}
    receipt_out.parent.mkdir(parents=True, exist_ok=True)
    receipt_out.write_text(json.dumps(receipt, indent=2))
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--data-root",
        type=Path,
        default=Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/ds006040-mm5bo"),
    )
    args = p.parse_args()
    acquire_manifest(args.data_root / "raw", args.data_root / "receipts/mm5d_acquisition_receipt_private.json")
