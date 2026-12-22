#!/usr/bin/env python3
"""Verify acquired WEAR files in authorized private storage and smoke-test real adapter."""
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
from pbn3a_wear_data import (  # noqa: E402
    ProcessedFeatureStore,
    SupportMetadata,
    WearAnnotationStore,
    official_window_starts,
    support_from_window_starts,
    uniform_support,
)
from pbn3a_wear_adapter import AcquisitionSession  # noqa: E402

PRIVATE_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn3a"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    manifest_path = os.path.join(HERE, "CMJ_PBN3A_ACQUISITION_MANIFEST.json")
    manifest = json.load(open(manifest_path, "r", encoding="utf-8"))
    out_path = os.path.join(HERE, "CMJ_PBN3A_DATA_VERIFICATION_SUMMARY.json")
    files_out = []
    arrays_meta = {}
    annotation_store = None
    overall_ok = True
    for entry in manifest["files"]:
        path = os.path.join(PRIVATE_ROOT, entry["relative_path"])
        exists = os.path.isfile(path)
        size = os.path.getsize(path) if exists else None
        sha = sha256_file(path) if exists else None
        rec = {
            "id": entry["id"],
            "participant": entry["participant"],
            "modality": entry["modality"],
            "dataset_relative_path": entry["relative_path"],
            "exists": exists,
            "size_bytes": size,
            "expected_size_bytes": entry["expected_size_bytes"],
            "size_match": size == entry["expected_size_bytes"],
            "sha256": sha,
        }
        if entry.get("expected_sha256") is not None:
            rec["sha256_expected_match"] = sha == entry["expected_sha256"]
        if entry["modality"] == "annotations":
            if exists:
                annotation_store = WearAnnotationStore(path)
                ann = json.load(open(path, "r", encoding="utf-8"))
                rec["json_valid"] = True
                rec["top_level_keys"] = sorted(ann.keys())
                rec["participant_count"] = len(ann["database"])
                rec["selected_participants"] = {
                    p: {
                        "subset": ann["database"][p]["subset"],
                        "duration_s": float(ann["database"][p]["duration"]),
                        "fps": int(ann["database"][p]["fps"]),
                        "annotation_count": len(ann["database"][p]["annotations"]),
                        "distinct_labels": len({a["label"] for a in ann["database"][p]["annotations"]}),
                    }
                    for p in manifest["split_selection"]["selected_participants_ascending"]
                }
        else:
            if not exists:
                overall_ok = False
                files_out.append(rec)
                continue
            arr = np.load(path, allow_pickle=False)
            rec["shape"] = [int(x) for x in arr.shape]
            rec["dtype"] = str(arr.dtype)
            rec["ndim"] = int(arr.ndim)
            rec["shape_match"] = rec["shape"] == entry["expected_shape"]
            rec["dtype_match"] = rec["dtype"] == entry["expected_dtype"]
            rec["finite_all"] = bool(np.isfinite(arr).all())
            rec["min"] = float(arr.min())
            rec["max"] = float(arr.max())
            rec["mem_bytes"] = int(arr.nbytes)
            p = entry["participant"]
            dur = annotation_store.get(p).duration_s if annotation_store is not None else None
            if dur is not None:
                if entry["modality"] == "inertial":
                    starts = official_window_starts(int(round(dur * 50.0)), 50, 50)
                    starts_s = starts.astype(np.float64) / 50.0
                    st, en = support_from_window_starts(starts_s, 1.0)
                else:
                    starts = official_window_starts(int(round(dur * 60.0)), 60, 50)
                    starts_s = starts.astype(np.float64) / 60.0
                    st, en = support_from_window_starts(starts_s, 1.0)
                rec["official_window_count_from_duration"] = int(starts.size)
                rec["row_count_matches_annotation_duration"] = bool(starts.size == arr.shape[0])
                rec["uniform_support_matches_official"] = bool(
                    np.allclose(st, uniform_support(arr.shape[0], 1.0, 0.5, 0.0)[0], atol=1e-10, rtol=1e-10)
                    and np.allclose(en, uniform_support(arr.shape[0], 1.0, 0.5, 0.0)[1], atol=1e-10, rtol=1e-10)
                )
            arrays_meta[(p, entry["modality"])] = {
                "path": path,
                "shape": rec["shape"],
                "dtype": rec["dtype"],
                "support_start_s": st.tolist()[:3] + st.tolist()[-3:],
                "first_start_s": float(st[0]),
                "last_end_s": float(en[-1]),
                "availability_flag": True if entry["modality"] == "inertial" else True,
            }
        files_out.append(rec)

    # Real adapter smoke test using acquired stores (metadata/early rows only, no full obs allocation).
    smoke = []
    if annotation_store is not None:
        for participant in manifest["split_selection"]["selected_participants_ascending"]:
            dur = annotation_store.get(participant).duration_s
            stores = {}
            for modality, n_frames, folder in (
                ("inertial", int(round(dur * 50.0)), "processed/inertial_features/50hz/60_frames_30_stride"),
                ("visual", int(round(dur * 60.0)), "processed/i3d_features/60fps/60_frames_30_stride"),
            ):
                path = os.path.join(PRIVATE_ROOT, folder, f"{participant}.npy")
                arr = np.load(path, allow_pickle=False)
                T = arr.shape[0]
                st, en = uniform_support(T, 1.0, 0.5, 0.0)
                sup = SupportMetadata(
                    st,
                    en,
                    en.copy(),
                    True,
                    modality == "visual",  # visual internal support unknown flagged
                )
                stores[modality] = ProcessedFeatureStore.from_npy(
                    path, participant, modality, sup, dtype_expected="float64"
                )
            sess = AcquisitionSession(participant, stores["inertial"], stores["visual"], visual_cost=2.5)
            expected_count = sess.authorize_periodic(10, 0)
            expected_formula = len([t for t in range(sess.T) if t % 10 == 0])
            t_smoke = 3
            payloads = sess.collect_authorized_payloads(t_smoke)
            view = sess.build_policy_view(t_smoke, payloads)
            smoke.append({
                "participant": participant,
                "T": int(sess.T),
                "D_inertial": int(sess.D_inertial),
                "D_visual": int(sess.D_visual),
                "schedule_stride": 10,
                "authorized_count": int(expected_count),
                "expected_formula_count": int(expected_formula),
                "exact_count_match": bool(expected_count == expected_formula),
                "total_visual_cost": float(sess.total_visual_cost),
                "exact_cost_match": bool(abs(sess.total_visual_cost - expected_formula * 2.5) <= 1e-10),
                "smoke_tick": t_smoke,
                "smoke_obs_shapes": {
                    "inertial": list(view["obs"]["inertial"].shape),
                    "visual": list(view["obs"]["visual"].shape),
                },
                "smoke_mask_inertial_sum": int(view["mask"]["inertial"].sum()),
                "smoke_mask_visual_sum": int(view["mask"]["visual"].sum()),
                "policy_view_has_no_labels": bool(
                    not any(("label" in str(k).lower() or "annotation" in str(k).lower()) for k in view.keys())
                ),
                "inertial_store_read_count_at_smoke": int(stores["inertial"].read_count),
                "visual_store_read_count_at_smoke": int(stores["visual"].read_count),
                "visual_unknown_or_noncausal_support_flagged": bool(stores["visual"].unknown_or_noncausal_support),
                "inertial_provenance_verified": bool(stores["inertial"].window_end_provenance_verified),
            })

    for f in files_out:
        if not all(f.get(k, True) for k in (
            "size_match", "shape_match", "dtype_match", "finite_all",
            "row_count_matches_annotation_duration", "uniform_support_matches_official",
            "sha256_expected_match",
        )):
            overall_ok = False
    for s in smoke:
        if not all(s.get(k, True) for k in ("exact_count_match", "exact_cost_match", "policy_view_has_no_labels")):
            overall_ok = False

    summary = {
        "schema": "cmj-pbn3a-data-verification-summary-v1",
        "stage": "PB-N3A — WEAR Data and Temporal Acquisition Qualification",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "VERIFIED" if overall_ok else "FAILED",
        "manifest_sha256": sha256_file(manifest_path),
        "private_receipt_relative": "receipts/data_verification_receipt.json",
        "files": files_out,
        "adapter_real_smoke": smoke,
        "blockers": [],
        "unresolved_assumptions": [
            "Official I3D extraction script is absent from pinned repo; clip window boundary verified by official config/loader while internal receptive-field/flow support flagged unknown/noncausal.",
            "No claim is made about physical sensor/camera capture timing, feature computation latency, or energy savings.",
        ],
    }
    if not overall_ok:
        summary["blockers"].append("At least one acquired-file verification or real adapter smoke check failed; inspect files list.")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    print("status", summary["status"], "wrote", out_path, "bytes", os.path.getsize(out_path))


if __name__ == "__main__":
    main()
