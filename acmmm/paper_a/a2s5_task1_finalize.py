"""Finalize A2-S5 Task 1 qualification receipt tying audits, features, and reserve isolation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from acmmm.paper_a import a2s5_common as c


def main() -> None:
    stage = c.stage(); prep = stage / "prepared"
    audit = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S5_TASK1_DATA_AUDIT_RECEIPT.json")
    extr = c.read_json(stage / "receipts/A2S5_ENRICO_RESNET_FEATURES_RECEIPT.json")
    manifest = c.read_json(prep / "enrico_dev_manifest_private_v1.json")
    checks: list[dict[str, Any]] = []
    def check(name: str, cond: bool, detail: Any = None) -> None:
        checks.append({"check": name, "passed": bool(cond), "detail": detail})
    check("audit_completed", audit.get("status") == "A2S5_TASK1_DATA_AUDIT_COMPLETED_PENDING_ENRICO_FEATURES")
    check("enrico_extraction_completed", extr.get("status") == "A2S5_ENRICO_RESNET18_FEATURES_COMPLETE")
    check("weights_hash_and_size", extr["weights_sha256"] == "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec" and extr["weights_bytes"] == 46830571)
    # Verify prepared files against audit/extraction hashes and dimensional support.
    mosi = np.load(prep / "mosi_dev_features_private_v1.npz", allow_pickle=False)
    har = np.load(prep / "har_dev_features_private_v1.npz", allow_pickle=False)
    enr = np.load(prep / "enrico_dev_features_private_v1.npz", allow_pickle=False)
    check("mosi_feature_file_hash", c.sha_file(prep / "mosi_dev_features_private_v1.npz") == audit["mosi"]["private_feature_file_hash"])
    check("har_feature_file_hash", c.sha_file(prep / "har_dev_features_private_v1.npz") == audit["har"]["private_feature_file_hash"])
    check("enrico_feature_file_hash", c.sha_file(prep / "enrico_dev_features_private_v1.npz") == extr["private_feature_file_hash"])
    check("enrico_ids_labels_groups_match_manifest",
          [str(x) for x in enr["screen_ids"].tolist()] == [r["screen_id"] for r in manifest["screens"]] and
          [str(x) for x in enr["class_names"].tolist()] == manifest["classes"] and
          c.arr_sha(enr["screenshot_features"]) == extr["screenshot_sha256"] and
          c.arr_sha(enr["wireframe_features"]) == extr["wireframe_sha256"])
    reserve_set = set(manifest["reserve"]["screen_ids"])
    check("enrico_reserve_untouched", len(reserve_set & set(str(x) for x in enr["screen_ids"].tolist())) == 0,
          {"reserve_screen_count": len(reserve_set)})
    check("enrico_reserve_class_coverage", len(manifest["reserve"]["class_counts"]) == len(manifest["classes"]) and
          all(v > 0 for v in manifest["reserve"]["class_counts"].values()))
    check("mosi_finite_targets", bool(np.isfinite(mosi["y"]).all()) and len(mosi["y"]) == audit["mosi"]["development_rows"])
    check("har_finite", bool(np.isfinite(har["accelerometer"]).all() and np.isfinite(har["gyroscope"]).all()))
    dims = {
        "mosi_language_text": int(mosi["text"].shape[1]), "mosi_vision_facet42": int(mosi["vision"].shape[1]),
        "mosi_audio_covarep": int(mosi["audio"].shape[1]),
        "enrico_screenshot_resnet18": int(enr["screenshot_features"].shape[1]),
        "enrico_wireframe_resnet18": int(enr["wireframe_features"].shape[1]),
        "har_accelerometer": int(har["accelerometer"].shape[1]), "har_gyroscope": int(har["gyroscope"].shape[1]),
    }
    check("all_blocks_support_dims_8_and_32", all(v >= 32 for v in dims.values()), dims)
    check("mosi_dims_match_audit", c.arr_sha(mosi["text"].astype(np.float32)) == audit["mosi"]["feature_hashes"]["language_text"] and
          c.arr_sha(mosi["vision"].astype(np.float32)) == audit["mosi"]["feature_hashes"]["vision_FACET_4_2"] and
          c.arr_sha(mosi["audio"].astype(np.float32)) == audit["mosi"]["feature_hashes"]["audio_COVAREP"])
    check("har_dims_match_audit", c.arr_sha(har["accelerometer"].astype(np.float32)) == audit["har"]["feature_hashes"]["accelerometer"] and
          c.arr_sha(har["gyroscope"].astype(np.float32)) == audit["har"]["feature_hashes"]["gyroscope"])
    ok = all(c_["passed"] for c_ in checks)
    out = c.PUBLIC_RECEIPT_DIR / "A2S5_TASK1_QUALIFICATION_RECEIPT.json"
    receipt = {
        "schema_version": "paper_a_a2s5_task1_qualification_receipt_v1",
        "status": "A2S5_TASK1_QUALIFICATION_COMPLETE" if ok else "A2S5_TASK1_QUALIFICATION_FAILED",
        "all_checks_passed": bool(ok), "date": "2026-12-22", "starting_head": c.EXPECTED_HEAD,
        "source_audit_receipt_sha256": c.sha_file(c.PUBLIC_RECEIPT_DIR / "A2S5_TASK1_DATA_AUDIT_RECEIPT.json"),
        "enrico_feature_receipt_sha256": c.sha_file(stage / "receipts/A2S5_ENRICO_RESNET_FEATURES_RECEIPT.json"),
        "transfer_bytes_conservative": audit["transfer"]["total_conservative_transfer_bytes"],
        "feature_dims": dims,
        "mosi_development_rows": int(len(mosi["y"])), "mosi_positive_prevalence": float(mosi["y"].mean()),
        "har_development_windows": int(len(har["y"])), "har_train_participants": len(set(str(x) for x in har["groups"].tolist())),
        "enrico_development_screens": int(len(enr["y"])), "enrico_development_groups": int(len(set(str(x) for x in enr["group_names"].tolist()))),
        "enrico_reserve_screens": len(manifest["reserve"]["screen_ids"]), "enrico_reserve_groups": len(manifest["reserve"]["groups"]),
        "enrico_reserve_features_not_extracted": True,
        "excluded_enrico_issue_screens": audit["enrico"]["annotation_issue_audit"]["excluded_screens"],
        "raw_private_assets_never_committed": True,
        "checks": checks, "checks_total": len(checks), "checks_passed": sum(1 for c_ in checks if c_["passed"]),
        "pilot_zip_available": False,
        "stop_boundary": "A2-S5 only; sealed test/reserve never scored; no A2-S6.",
    }
    c.write_json(out, receipt)
    print(json.dumps({"status": receipt["status"], "checks_passed": receipt["checks_passed"], "checks_total": len(checks),
                      "feature_dims": dims, "receipt_sha256": c.sha_file(out)}, indent=2))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
