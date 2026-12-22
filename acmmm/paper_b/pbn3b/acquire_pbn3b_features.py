#!/usr/bin/env python3
"""PB-N3B bounded acquisition + verification of sbj_3..sbj_17 inertial/I3D features."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import sys
import time
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn3b"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_one(entry):
    dest = os.path.join(PRIV, entry["destination_relative_to_private_pbn3b"])
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    downloaded = 0
    status = None
    clen = None
    if not os.path.exists(dest) or os.path.getsize(dest) != entry["expected_size_bytes"]:
        req = urllib.request.Request(entry["url"], headers={"User-Agent": "PB-N3B-bounded-acquisition/1"})
        with urllib.request.urlopen(req, timeout=180) as r:
            status = r.status
            clen = int(r.headers.get("Content-Length")) if r.headers.get("Content-Length") else None
            total = 0
            tmp = dest + ".part"
            with open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    total += len(chunk)
                    f.write(chunk)
                    if total > entry["expected_size_bytes"]:
                        f.close()
                        os.remove(tmp)
                        raise RuntimeError("download exceeded expected size")
            os.replace(tmp, dest)
            downloaded = total
    size = os.path.getsize(dest)
    sha = sha256_file(dest)
    arr = np.load(dest, allow_pickle=False)
    rec = {
        "id": entry["id"], "participant": entry["participant"], "modality": entry["modality"],
        "dataset_relative_path": entry["relative_path"], "private_relative_path": entry["destination_relative_to_private_pbn3b"],
        "size_bytes": size, "expected_size_bytes": entry["expected_size_bytes"], "size_match": size == entry["expected_size_bytes"],
        "http_status": status, "http_content_length": clen, "http_content_length_match": clen is None or clen == entry["expected_size_bytes"],
        "downloaded_bytes": downloaded, "sha256": sha,
        "shape": [int(x) for x in arr.shape], "expected_shape": entry["expected_shape"], "shape_match": [int(x) for x in arr.shape] == entry["expected_shape"],
        "dtype": str(arr.dtype), "dtype_match": str(arr.dtype) == entry["expected_dtype"],
        "finite_all": bool(np.isfinite(arr).all()),
    }
    return rec


def main():
    manifest_path = os.path.join(HERE, "CMJ_PBN3B_ACQUISITION_MANIFEST.json")
    manifest = json.load(open(manifest_path, encoding="utf-8"))
    os.makedirs(os.path.join(PRIV, "receipts"), exist_ok=True)
    out_path = os.path.join(PRIV, "receipts", "data_acquisition_receipt.json")
    t0 = time.time()
    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(download_one, e): e for e in manifest["files"]}
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            records.append(rec)
            print(rec["id"], rec["size_bytes"], rec["shape"], rec["dtype"], rec["finite_all"], flush=True)
    records.sort(key=lambda r: (int(r["participant"].split("_")[1]), r["modality"]))
    # Re-verify annotation durations/window counts and read-only PB-N3A reuse metadata.
    ann_path = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn3a/annotations/60fps/wear_split_1.json"
    ann = json.load(open(ann_path, encoding="utf-8"))
    for rec in records:
        p = rec["participant"]
        dur = float(ann["database"][p]["duration"])
        n_samples = int(round(dur * 50.0))
        starts = []
        curr = 0
        win = 50
        ov = 50
        step = win - int(ov / 100.0 * win)
        while curr < n_samples - win:
            starts.append(curr)
            curr += step
        rec["annotation_duration_s"] = dur
        rec["official_window_count_from_duration"] = len(starts)
        rec["row_count_matches_annotation_duration"] = len(starts) == rec["shape"][0]
    receipt = {
        "schema": "cmj-pbn3b-data-acquisition-receipt-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "manifest_sha256": sha256_file(manifest_path),
        "files": records,
        "total_downloaded_bytes": sum(r["downloaded_bytes"] for r in records),
        "total_feature_bytes_on_disk": sum(r["size_bytes"] for r in records),
        "all_sizes_match": all(r["size_match"] and r["http_content_length_match"] for r in records),
        "all_shapes_match": all(r["shape_match"] for r in records),
        "all_dtypes_match": all(r["dtype_match"] for r in records),
        "all_finite": all(r["finite_all"] for r in records),
        "all_row_counts_match_annotation_duration": all(r["row_count_matches_annotation_duration"] for r in records),
        "elapsed_seconds": time.time() - t0,
    }
    receipt["status"] = "VERIFIED" if all(receipt[k] for k in ("all_sizes_match", "all_shapes_match", "all_dtypes_match", "all_finite", "all_row_counts_match_annotation_duration")) else "FAILED"
    with open(out_path, "w") as f:
        json.dump(receipt, f, indent=2)
        f.write("\n")
    print("STATUS", receipt["status"], "bytes", receipt["total_downloaded_bytes"], "elapsed", round(receipt["elapsed_seconds"], 1), "receipt", out_path)


if __name__ == "__main__":
    main()
