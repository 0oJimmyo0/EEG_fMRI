"""A2-S8A Gate 1: Executable audit of existing exposed development-only S5 real-data assets.

Reads ONLY authorized development files under paper_a-a2s5/prepared/.
NEVER reads official test or reserve payloads, NEVER fits models, NEVER scores predictions.
Verifies:
  - shapes, dtypes, NaN/Inf missingness, exact duplicates, group overlaps across outer/inner folds
  - class support per dataset, outer fold, and inner fold
  - nested total-label budget feasibility & PCA d={8,32} support
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

WORKTREE = Path(__file__).resolve().parents[2]
RECEIPTS = WORKTREE / "acmmm/paper_a/receipts"
PREP = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s5/prepared")


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _audit_array(arr: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(arr)
    nan_c = int(np.isnan(arr).sum()) if np.issubdtype(arr.dtype, np.floating) else 0
    inf_c = int(np.isinf(arr).sum()) if np.issubdtype(arr.dtype, np.floating) else 0
    uniq_rows = int(np.unique(np.nan_to_num(arr, nan=-999999.0), axis=0).shape[0])
    zero_var = int((np.nanstd(arr, axis=0) == 0).sum()) if arr.ndim == 2 else 0
    return {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "nan_cells": nan_c,
        "inf_cells": inf_c,
        "exact_duplicate_rows": int(arr.shape[0] - uniq_rows),
        "zero_variance_cols": zero_var,
    }


def _audit_splits(name: str, ds_splits: dict[str, Any], groups: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    outer_list = ds_splits["outer_folds"]
    n_outer = len(outer_list)
    outer_overlap_count = 0
    inner_overlap_count = 0
    min_outer_eval_rows = 10**9
    all_eval_groups: set[Any] = set()
    budget_stats: dict[str, Any] = {}
    is_binary = len(np.unique(y)) == 2
    g_list = groups.tolist()
    g_to_rows: dict[Any, list[int]] = {}
    for idx, g in enumerate(g_list):
        g_to_rows.setdefault(g, []).append(idx)

    for f_obj in outer_list:
        g_ev = set(f_obj["eval_groups"])
        g_tr = set(f_obj["all_outer_train_groups"])
        if g_ev & g_tr:
            outer_overlap_count += 1
        all_eval_groups.update(g_ev)
        ev_n = sum(len(g_to_rows.get(g, ())) for g in g_ev)
        min_outer_eval_rows = min(min_outer_eval_rows, ev_n)

        for bp, b_obj in f_obj["budgets"].items():
            sel_g = set(b_obj["selected_train_groups"])
            sel_n = sum(len(g_to_rows.get(g, ())) for g in sel_g)
            bs = budget_stats.setdefault(str(bp), {
                "min_sel_n": 10**9, "max_sel_n": 0,
                "min_sel_groups": 10**9,
                "min_inner_tr_n": 10**9, "min_inner_tr_cls": 10**9,
                "pca_d8_ok": True, "pca_d32_ok": True,
                "min_inner_va_min_cls": 10**9,
            })
            bs["min_sel_n"] = min(bs["min_sel_n"], sel_n)
            bs["max_sel_n"] = max(bs["max_sel_n"], sel_n)
            bs["min_sel_groups"] = min(bs["min_sel_groups"], len(sel_g))
            for inf in b_obj["inner_folds"]:
                ig_tr = set(inf["train_groups"])
                ig_va = set(inf["val_groups"])
                if ig_tr & ig_va:
                    inner_overlap_count += 1
                itr_rows = [i for g in ig_tr for i in g_to_rows.get(g, ())]
                iva_rows = [i for g in ig_va for i in g_to_rows.get(g, ())]
                bs["min_inner_tr_n"] = min(bs["min_inner_tr_n"], len(itr_rows))
                cnts = Counter(y[itr_rows].tolist()) if itr_rows else Counter()
                bs["min_inner_tr_cls"] = min(bs["min_inner_tr_cls"], int(min(cnts.values()) if cnts else 0))
                if len(itr_rows) <= 8:
                    bs["pca_d8_ok"] = False
                if len(itr_rows) <= 32:
                    bs["pca_d32_ok"] = False
                vcnts = Counter(y[iva_rows].tolist()) if iva_rows else Counter()
                bs["min_inner_va_min_cls"] = min(
                    bs["min_inner_va_min_cls"],
                    int(vcnts.get(1, 0) if is_binary else (min(vcnts.values()) if vcnts else 0)),
                )

    return {
        "n_outer_folds": n_outer,
        "unique_eval_groups_covered": len(all_eval_groups),
        "total_dev_groups": len(set(g_list)),
        "outer_group_overlap_violations": outer_overlap_count,
        "inner_group_overlap_violations": inner_overlap_count,
        "min_outer_eval_rows": min_outer_eval_rows,
        "by_budget_pct": budget_stats,
    }


def main() -> None:
    t0 = time.time()
    splits_path = PREP / "splits_private_v1.json"
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    s5_cfg = json.loads((WORKTREE / "acmmm/paper_a/A2S5_FROZEN_EXPERIMENT_CONFIG.json").read_text(encoding="utf-8"))

    # Verify private prepared file hashes match A2S5 frozen config pins!
    pins = s5_cfg["input_pins"]
    hash_ok = {
        "mosi": _sha(PREP / "mosi_dev_features_private_v1.npz") == pins["prepared_mosi_private_sha256"],
        "har": _sha(PREP / "har_dev_features_private_v1.npz") == pins["prepared_har_private_sha256"],
        "enrico": _sha(PREP / "enrico_dev_features_private_v1.npz") == pins["prepared_enrico_private_sha256"],
        "splits": _sha(splits_path) == pins["split_manifest_private_sha256"],
    }

    mosi = np.load(PREP / "mosi_dev_features_private_v1.npz", allow_pickle=False)
    har = np.load(PREP / "har_dev_features_private_v1.npz", allow_pickle=False)
    enr = np.load(PREP / "enrico_dev_features_private_v1.npz", allow_pickle=False)

    def _pick(npz, candidates):
        for k in candidates:
            if k in npz.files:
                return npz[k]
        raise KeyError(f"none of {candidates} in {npz.files}")

    m_y, m_g = _pick(mosi, ("y", "labels")), _pick(mosi, ("groups", "group_ids", "group_names", "video_ids"))
    h_y, h_g = _pick(har, ("y", "labels")), _pick(har, ("groups", "group_ids", "group_names", "subjects", "subject_ids"))
    e_y, e_g = _pick(enr, ("y", "labels")), _pick(enr, ("groups", "group_ids", "group_names"))

    datasets = {
        "mosi_lv": {
            "modalities": {
                "text_GloVe300": _audit_array(_pick(mosi, ("text", "text_features", "language", "language_features", "m1", "x1"))),
                "vision_FACET35": _audit_array(_pick(mosi, ("vision", "vision_features", "m2", "x2"))),
            },
            "n_rows": int(m_y.shape[0]),
            "class_counts": {str(k): int(v) for k, v in sorted(Counter(m_y.tolist()).items())},
            "splits": _audit_splits("mosi_lv", splits["datasets"]["mosi_lv"], m_g, m_y),
        },
        "mosi_la": {
            "modalities": {
                "text_GloVe300": _audit_array(_pick(mosi, ("text", "text_features", "language", "language_features", "m1", "x1"))),
                "audio_COVAREP74": _audit_array(_pick(mosi, ("audio", "audio_features", "m3", "x3"))),
            },
            "n_rows": int(m_y.shape[0]),
            "class_counts": {str(k): int(v) for k, v in sorted(Counter(m_y.tolist()).items())},
            "splits": _audit_splits("mosi_la", splits["datasets"]["mosi_la"], m_g, m_y),
        },
        "enrico_sw": {
            "modalities": {
                "screenshot_R18_512": _audit_array(_pick(enr, ("screenshot", "screenshot_features", "screenshots", "m1", "x1"))),
                "wireframe_R18_512": _audit_array(_pick(enr, ("wireframe", "wireframe_features", "wireframes", "m2", "x2"))),
            },
            "n_rows": int(e_y.shape[0]),
            "class_counts": {str(k): int(v) for k, v in sorted(Counter(e_y.tolist()).items())},
            "splits": _audit_splits("enrico_sw", splits["datasets"]["enrico_sw"], e_g, e_y),
        },
        "har_ag": {
            "modalities": {
                "accelerometer_144": _audit_array(_pick(har, ("accelerometer", "accelerometer_features", "acc", "acc_features", "m1", "x1"))),
                "gyroscope_72": _audit_array(_pick(har, ("gyroscope", "gyroscope_features", "gyro", "gyro_features", "m2", "x2"))),
            },
            "n_rows": int(h_y.shape[0]),
            "class_counts": {str(k): int(v) for k, v in sorted(Counter(h_y.tolist()).items())},
            "splits": _audit_splits("har_ag", splits["datasets"]["har_ag"], h_g, h_y),
        },
    }

    receipt = {
        "schema_version": "paper_a_a2s8a_gate1_v1",
        "status": "A2S8A_GATE1_COMPLETE",
        "date": "2026-12-25",
        "prepared_hashes_match_a2s5_pins": hash_ok,
        "all_hashes_match": all(hash_ok.values()),
        "datasets": datasets,
        "mosi_keys": sorted(mosi.files),
        "har_keys": sorted(har.files),
        "enrico_keys": sorted(enr.files),
        "elapsed_s": float(time.time() - t0),
    }
    (RECEIPTS / "A2S8A_GATE1_EXISTING_REAL_DATA_AUDIT_RECEIPT.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps({
        "status": receipt["status"],
        "all_hashes_match": receipt["all_hashes_match"],
        "summary": {
            k: {
                "n_rows": v["n_rows"],
                "n_groups": v["splits"]["total_dev_groups"],
                "outer_leaks": v["splits"]["outer_group_overlap_violations"],
                "inner_leaks": v["splits"]["inner_group_overlap_violations"],
                "budgets": v["splits"]["by_budget_pct"],
            }
            for k, v in datasets.items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
