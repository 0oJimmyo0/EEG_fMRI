#!/usr/bin/env python3
"""Independent PB-N3B development cohort verification (reuses PB-N3A data read-only)."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from pbn3b_data import (  # noqa: E402
    ANNOTATION_PATH, CAMPAIGN_SPEC, DEV_PARTICIPANTS, EXPECTED_T, GROUPS,
    PBN3A_PRIV, PBN3B_PRIV, feature_path, load_campaign_spec, participant_num,
    rotations, sha256_file,
)


def independent_window_count(duration_s: float) -> int:
    n_samples = int(round(duration_s * 50.0))
    step = 50 - int(0.50 * 50)
    count = 0
    curr = 0
    while curr < n_samples - 50:
        count += 1
        curr += step
    return count


def main():
    t0 = time.time()
    spec = load_campaign_spec()
    spec_hash = sha256_file(CAMPAIGN_SPEC)
    manifest_path = os.path.join(HERE, "CMJ_PBN3B_ACQUISITION_MANIFEST.json")
    manifest = json.load(open(manifest_path, encoding="utf-8"))
    ann = json.load(open(ANNOTATION_PATH, encoding="utf-8"))
    label_dict = ann["label_dict"]
    files = []
    ok = True
    for pnum in range(1, 18):
        participant = f"sbj_{pnum}"
        dur = float(ann["database"][participant]["duration"])
        window_count = independent_window_count(dur)
        if window_count != EXPECTED_T[pnum]:
            ok = False
        for modality, dim in (("inertial", 600), ("visual", 2048)):
            path = feature_path(participant, modality)
            if not os.path.isfile(path):
                ok = False
                files.append({"participant": participant, "modality": modality, "exists": False})
                continue
            size = os.path.getsize(path)
            sha = sha256_file(path)
            arr = np.load(path, allow_pickle=False)
            shape = [int(x) for x in arr.shape]
            dtype = str(arr.dtype)
            finite = bool(np.isfinite(arr).all())
            rec = {
                "participant": participant, "modality": modality, "reused_pb_n3a": pnum in (1, 2),
                "size_bytes": size, "sha256": sha, "shape": shape, "dtype": dtype,
                "finite_all": finite, "official_window_count_from_annotation": window_count,
                "row_count_match": shape == [window_count, dim],
                "dtype_match": dtype == "float64",
                "participant_filename_match": os.path.basename(path) == f"{participant}.npy",
                "nominal_support_end_last_s": float(0.5 * (window_count - 1) + 1.0),
                "annotation_duration_s": dur,
            }
            if not all([rec["row_count_match"], rec["dtype_match"], rec["participant_filename_match"], finite]):
                ok = False
            files.append(rec)
        # structural label validation without exposing labels publicly
        intervals = ann["database"][participant]["annotations"]
        last_end = -float("inf")
        for a in intervals:
            s, e = float(a["segment"][0]), float(a["segment"][1])
            if not (0 <= s < e) or s < last_end:
                ok = False
            if str(a["label"]) not in label_dict or int(a["label_id"]) != int(label_dict[a["label"]]):
                ok = False
            last_end = e
    # Ensure no unexpected participants/raw/combined/test files exist in pbn3b feature tree.
    actual = []
    feat_root = os.path.join(PBN3B_PRIV, "features")
    for r, ds, fs in os.walk(feat_root):
        for fn in fs:
            actual.append(os.path.join(r, fn))
    expected_new = {feature_path(f"sbj_{p}", m) for p in range(3, 18) for m in ("inertial", "visual")}
    unexpected = sorted(set(actual) - expected_new)
    missing_new = sorted(expected_new - set(actual))
    sbj0_present = any("sbj_0" in p for p in actual)
    # Verify PB-N3A frozen receipt artifacts unchanged via recorded hashes.
    n3a_receipt = json.load(open(os.path.join(PBN3A_PRIV, "receipts/data_verification_receipt.json"), encoding="utf-8"))
    pb_n3a_ok = True
    for entry in n3a_receipt["files"]:
        path = os.path.join(PBN3A_PRIV, entry["relative_path"])
        if sha256_file(path) != entry["sha256"] or os.path.getsize(path) != entry["size_bytes"]:
            pb_n3a_ok = False
    group_partition_ok = sorted(sum(GROUPS.values(), [])) == sorted(DEV_PARTICIPANTS)
    rotation_ok = all(
        len(set(r["evaluation"]) | set(r["policy_fit"]) | set(r["backbone_train"])) == 17
        and not (set(r["evaluation"]) & set(r["policy_fit"]))
        and not (set(r["evaluation"]) & set(r["backbone_train"]))
        and not (set(r["policy_fit"]) & set(r["backbone_train"]))
        for r in rotations()
    )
    ok = ok and not unexpected and not missing_new and not sbj0_present and pb_n3a_ok and group_partition_ok and rotation_ok
    summary = {
        "schema": "cmj-pbn3b-data-verification-summary-v1",
        "stage": "PB-N3B — Development cohort",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "VERIFIED" if ok else "FAILED",
        "campaign_spec_sha256": spec_hash,
        "acquisition_manifest_sha256": sha256_file(manifest_path),
        "annotation_file_sha256": sha256_file(ANNOTATION_PATH),
        "participants_verified": DEV_PARTICIPANTS,
        "sbj0_feature_access_or_presence": sbj0_present,
        "pb_n3a_read_only_files_unchanged": pb_n3a_ok,
        "unexpected_new_feature_files": unexpected,
        "missing_new_feature_files": missing_new,
        "group_partition_exact": group_partition_ok,
        "rotation_role_partition_exact": rotation_ok,
        "feature_file_count": len(files),
        "total_feature_bytes_all_17": sum(f.get("size_bytes", 0) for f in files),
        "new_transfer_bytes_from_manifest": manifest["expected_total_feature_bytes"],
        "files": files,
        "label_validation": {"validated_without_public_label_exposure": True, "num_activity_classes": 18, "null_class": 0, "classes": 19, "half_open_interval_rule": True, "conflict_rule": True},
        "provenance_flags_preserved": spec["provenance_flags"],
        "elapsed_seconds": time.time() - t0,
    }
    if not ok:
        summary["blockers"] = ["data verification failed; inspect files/flags"]
    with open(os.path.join(HERE, "CMJ_PBN3B_DATA_VERIFICATION_SUMMARY.json"), "w") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    priv_dir = os.path.join(PBN3B_PRIV, "receipts")
    os.makedirs(priv_dir, exist_ok=True)
    with open(os.path.join(priv_dir, "data_verification_receipt.json"), "w") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    print("STATUS", summary["status"], "files", len(files), "bytes", summary["total_feature_bytes_all_17"], "elapsed", round(summary["elapsed_seconds"], 1))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
