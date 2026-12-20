"""Fail-closed training-role target loader for P6-B1 readout smoke.

Only authorized training-role targets explicitly bound in the private
predeclaration are opened. Checksums are verified before pickle decode. Never
persists target arrays to disk. Extraction code paths must not import this
module.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from p6b1_common import (
    FRAMES_PER_SCAN,
    P6B1Error,
    ROI_ORDER_SHA256,
    SUPPORT,
    SUPPORT_COUNT,
    TR_SAMPLES,
    sha256_file,
)
from p6b1_data import _files_from_metadata, _safe_under, data_root_from_env

GLOBAL_COLUMNS = ("global signal clean", "global signal raw")


def load_training_target_support(
    predecl: Mapping[str, Any],
    *,
    role_binding: Mapping[str, Any],
    scan_id: str,
    timing: Mapping[str, Any] | None = None,
    data_root: Path | None = None,
) -> dict[str, Any]:
    """Verify target source checksum before decode, validate QA, return support rows.

    Returns support target rows (501, 64) float64 with support frame labels
    41..541 and QA metadata; no target values in metadata.
    """
    scan_id = str(scan_id)
    allowed_targets = set(role_binding["target_scan_ids"])
    if scan_id not in allowed_targets:
        raise PermissionError("scan is not in predeclared training-role target scan scope")
    if scan_id not in set(role_binding["split"]["train"]):
        raise PermissionError("scan is not in immutable training split")
    if scan_id in set(role_binding["split"]["dev"]) | set(role_binding["split"]["test"]):
        raise PermissionError("scan belongs to closed/exposed role")
    root = data_root_from_env() if data_root is None else Path(data_root).resolve()
    metadata = role_binding["release_metadata"]
    files = _files_from_metadata(metadata)
    virtual_key = f"fMRI_difumo64/{scan_id}_difumo64_roi.pkl"
    if virtual_key not in files:
        raise P6B1Error("release metadata missing target pickle entry")
    rel = Path("fMRI_difumo") / f"{scan_id}_difumo64_roi.pkl"
    path = _safe_under(root, rel, "target pickle")
    expected_sha = files[virtual_key]["lfs"]["sha256"]
    actual_sha = sha256_file(path)
    if actual_sha != expected_sha:
        raise P6B1Error("target source SHA-256 mismatch before decode")
    import pandas as pd

    frame = pd.read_pickle(path)
    if not isinstance(frame, pd.DataFrame):
        raise P6B1Error("target pickle did not decode to DataFrame")
    columns = list(frame.columns)
    if any(col not in columns for col in GLOBAL_COLUMNS) or len(columns) != 66:
        raise P6B1Error("target columns must be two globals plus 64 ROIs")
    roi = frame.drop(columns=list(GLOBAL_COLUMNS))
    roi_cols = [str(c) for c in roi.columns]
    if len(roi_cols) != 64 or len(set(roi_cols)) != 64:
        raise P6B1Error("target ROI identity/order count invalid")
    digest = __import__("hashlib").sha256(
        json.dumps(roi_cols, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    if digest != ROI_ORDER_SHA256:
        raise P6B1Error("target ROI identity/order digest mismatch")
    if len(frame) != 575:
        raise P6B1Error("target row count must equal historical trigger count 575")
    # Frozen historical aligned frame labels 8..574 are contiguous rows of the
    # 575-row trigger sequence -> selected (567,64); support rows 33..533 ->
    # underlying frame labels 41..541 (verified historical target contract).
    default_timing = {
        "frames": np.arange(8, 575, dtype=np.int64),
        "triggers": np.arange(8, 575, dtype=np.int64) * TR_SAMPLES,  # placeholder spacing only
        "source_trigger_count": 575,
    }
    if timing is not None:
        frames = np.asarray(timing["frames"], dtype=np.int64)
        triggers = np.asarray(timing["triggers"], dtype=np.int64)
        if int(timing["source_trigger_count"]) != 575:
            raise P6B1Error("target timing source trigger count differs from 575")
        if len(frames) != FRAMES_PER_SCAN or not np.array_equal(frames, np.arange(8, 575, dtype=np.int64)):
            raise P6B1Error("target timing frames differ from frozen 8..574 contract")
        if len(triggers) != FRAMES_PER_SCAN or not np.allclose(np.diff(triggers), TR_SAMPLES, atol=2, rtol=0):
            raise P6B1Error("target timing trigger spacing invalid")
        timing_verified_from_parser = True
    else:
        frames = default_timing["frames"]
        timing_verified_from_parser = False
    if int(frames.min()) < 0 or int(frames.max()) >= len(frame) or np.any(np.diff(frames) != 1):
        raise P6B1Error("target frame selection invalid")
    selected_full = roi.iloc[frames].to_numpy(dtype=np.float64)
    if selected_full.shape != (FRAMES_PER_SCAN, 64) or not np.isfinite(selected_full).all():
        raise P6B1Error("selected target shape/finiteness invalid")
    support = selected_full[list(SUPPORT)]
    if support.shape != (SUPPORT_COUNT, 64) or not np.isfinite(support).all():
        raise P6B1Error("support target shape/finiteness invalid")
    return {
        "support_target": support,
        "qa": {
            "scan_alias": None,
            "source_checksum_verified_before_decode": True,
            "row_count": int(len(frame)),
            "selected_frames": int(len(frames)),
            "roi_count": 64,
            "roi_order_digest_verified": True,
            "support_rows_verified": True,
            "support_frame_labels_first_last": [41, 541],
            "target_values_finite": True,
            "target_pickle_decoded": True,
            "target_array_persisted": False,
            "timing_verified_from_parser": timing_verified_from_parser,
            "timing_frames_frozen_contract": True,
        },
    }


def compute_common_reference_variance(
    predecl: Mapping[str, Any],
    *,
    role_binding: Mapping[str, Any],
    data_root: Path | None = None,
) -> dict[str, Any]:
    """Compute evaluator-only Var_{u,k} from all outer-fit participant scans.

    Concatenates full 501-frame support targets of all scans of the nine
    outer-fit participants of the predeclared universe; population variance
    ddof=0 per ROI. Does not persist target arrays.
    """
    scan_ids = list(role_binding["universe_fit_scans"])
    if sorted(scan_ids) != sorted(role_binding["target_scan_ids"]):
        raise P6B1Error("outer-fit scan scope differs from predeclared target scan scope")
    blocks = []
    qa_count = 0
    for sid in scan_ids:
        res = load_training_target_support(predecl, role_binding=role_binding, scan_id=sid, timing=None, data_root=data_root)
        blocks.append(res["support_target"])
        qa_count += 1
    joined = np.concatenate(blocks, axis=0)
    if joined.ndim != 2 or joined.shape[1] != 64 or not np.isfinite(joined).all():
        raise P6B1Error("joined reference targets invalid")
    mean = joined.mean(axis=0)
    variance = joined.var(axis=0, ddof=0)
    if not (np.isfinite(mean).all() and np.isfinite(variance).all()) or np.any(variance <= 1e-12):
        raise P6B1Error("near-zero/invalid common-reference ROI variance")
    return {
        "mean": mean,
        "variance": variance,
        "summary": {
            "universe": int(role_binding["allocation"]["universe"]),
            "fit_participant_count": 9,
            "fit_scan_count": int(len(scan_ids)),
            "support_frame_count": SUPPORT_COUNT,
            "joined_target_frame_count": int(len(joined)),
            "evaluator_only": True,
            "used_for_fitting_or_selection": False,
            "scan_qa_count": qa_count,
        },
    }
