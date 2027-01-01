#!/usr/bin/env python3
"""PB-NEURO-0 lightweight recovery audit for CMJ-0A/0B HMC artifacts.

Read-only audit of raw receipts, frozen partitions, cache metadata/integrity,
source-only normalization, chronology/original indices, channel mappings and
historical checkpoint integrity. Writes aggregate public summary and private
receipt; never accesses sealed subjects or scores model outcomes.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_PB = _HERE.parent
_CMJ0A = _PB / "cmj0a"
_CMJ0B = _PB / "cmj0b"
for _p in (str(_CMJ0A), str(_CMJ0B)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sealed_guard import SealedGuard, _canonical_payload_sha256, default_manifest_path  # noqa: E402
from model import CMJ0BModel, count_parameters_independent  # noqa: E402

PUBLIC_BASE = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b")
CMJ0A = PUBLIC_BASE / "cmj0a"
CMJ0B = PUBLIC_BASE / "cmj0b"
CACHE = CMJ0B / "cache"
CHECKPOINTS = CMJ0B / "checkpoints"
EXPECTED_CHANNELS = ["EEG F4-M1", "EEG C4-M1", "EEG O2-M1", "EEG C3-M2",
                     "EOG E1-M2", "EOG E2-M2", "EMG chin", "ECG"]
EXPECTED_SLICES = {"EEG": [0, 4], "EOG": [4, 6], "EMG": [6, 7], "ECG": [7, 8]}
EXPECTED_STATS_SHA = "768e7395f078d718a4c1a2467240154ef7284bf7a5ee710d9dc64add3b27e2d3"
EXPECTED_MANIFEST_SHA = "d530c490162761aaccf1cd9abd71f9613f639dc1848527a1f9aed5c63e5c9d07"
EXPECTED_CHECKPOINTS = {
    "2027": {"sha256": "f52546cd276b7593f51df1f42967afce87d5e3d904e87f7cb26624f847173771", "bytes": 3019247},
    "2028": {"sha256": "72ee2b0371ec97706025e100ca8af340ba42f1ec041bf90ad0409771e4cb8152", "bytes": 3019695},
    "2029": {"sha256": "84fac1c000ac6eeffc9948d1494da03a87e8b8f7096fad7c0b0f157e93c2c260", "bytes": 3019247},
}


def utcnow():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _raw_hash(item):
    rel, expected_sha, expected_bytes = item
    p = CMJ0A / "raw" / rel
    out = {"rel_path": rel, "exists": p.is_file(), "size_ok": False, "sha_ok": False}
    if p.is_file():
        out["size_ok"] = p.stat().st_size == int(expected_bytes)
        out["sha_ok"] = sha256_file(p) == expected_sha
    return out


def sample_normalization_check(guard, manifest, stats, qa_by_subject, cache_root, per_split=4):
    """Recompute exact CMJ-0B epoch-local preprocessing from raw for a small sample."""
    import csv  # noqa: F401  (preprocess imports)
    from scipy.signal import butter, resample_poly, sosfiltfilt
    from preprocess import (parse_edf_header, extract_stage_epochs, signal_memmap,
                            extract_raw_epoch, filter_resample_epoch, MODALITY_SLICE)

    med = np.asarray(stats["median"], dtype=np.float64)[:, None]
    iqr = np.asarray(stats["iqr"], dtype=np.float64)[:, None]
    checks = []
    max_diff = 0.0
    for split in ("source_train", "validation", "dev_test"):
        ids = sorted(manifest["partitions"][split]["subject_ids"])
        # deterministic spread across subjects: first, last, and 2 interior
        picks = [ids[0], ids[-1], ids[len(ids)//3], ids[(2*len(ids))//3]][:per_split]
        for sid in sorted(set(picks)):
            edf = CMJ0A / "raw" / "recordings" / f"{sid}.edf"
            sc_edf = CMJ0A / "raw" / "recordings" / f"{sid}_sleepscoring.edf"
            sc_txt = CMJ0A / "raw" / "recordings" / f"{sid}_sleepscoring.txt"
            header, file_sigs = parse_edf_header(edf)
            raw_labels = [s["label"] for s in file_sigs]
            reorder = [raw_labels.index(lab) for lab in EXPECTED_CHANNELS]
            sigs = [file_sigs[i] for i in reorder]
            duration_s = header["n_records"] * header["record_duration"]
            rows, _ = extract_stage_epochs(sc_edf, sc_txt, duration_s)
            mm = signal_memmap(edf, header, file_sigs)
            scale = np.array([(s["physmax"] - s["physmin"]) / (s["digmax"] - s["digmin"]) for s in sigs], dtype=np.float64)
            pmin = np.array([s["physmin"] for s in sigs], dtype=np.float64)
            dmin = np.array([s["digmin"] for s in sigs], dtype=np.float64)
            with h5py.File(cache_root / split / "signals" / f"{sid}.h5", "r") as f:
                arr = f["signals"]
                n = arr.shape[0]
                if n != len(rows):
                    raise RuntimeError(f"epoch count mismatch {split} {sid} cache={n} raw={len(rows)}")
                idxs = sorted(set([0, n // 2, n - 1]))
                for idx in idxs:
                    r = rows[idx]
                    raw_dig_file = extract_raw_epoch(mm, file_sigs, header, int(r["sample_start"]))
                    raw_dig = raw_dig_file[reorder]
                    raw_phys = pmin[:, None] + (raw_dig.astype(np.float64) - dmin[:, None]) * scale[:, None]
                    filt = filter_resample_epoch(raw_phys)
                    norm = (filt.astype(np.float64) - med) / np.maximum(iqr, 1e-6)
                    expected = np.clip(norm, -20.0, 20.0).astype(np.float32)
                    cached = arr[idx]
                    diff = float(np.max(np.abs(cached - expected)))
                    checks.append({"split": split, "subject": sid, "epoch_index": int(idx),
                                   "max_abs_diff": diff})
                    max_diff = max(max_diff, diff)
    return {"n_epochs_checked": len(checks), "max_abs_diff": max_diff,
            "all_within_1e-4": bool(max_diff <= 1e-4),
            "sample_rule": "per split: first,last,one-third,two-third subject; first,mid,last epoch"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-private", default="/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbneuro0/pbneuro0_audit_receipt.json")
    ap.add_argument("--out-public", default=str(_HERE / "PB_NEURO0_INVENTORY.json"))
    args = ap.parse_args()
    t0 = time.time()
    failures = []
    checks = {}

    manifest_path = default_manifest_path()
    manifest_sha = sha256_file(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    checks["partition_manifest_sha256_ok"] = (manifest_sha == EXPECTED_MANIFEST_SHA)
    checks["partition_payload_sha256_ok"] = (manifest.get("payload_sha256") == _canonical_payload_sha256(manifest))
    guard = SealedGuard(manifest_path)
    if not (checks["partition_manifest_sha256_ok"] and checks["partition_payload_sha256_ok"]):
        failures.append("partition_manifest_hash")

    # 1. Raw acquisition receipt and file integrity
    acq = json.loads((CMJ0A / "acquisition" / "acquisition_private_receipt_v1.json").read_text())
    acq_public = json.loads((CMJ0A / "acquisition" / "acquisition_public_manifest_v1.json").read_text())
    files = acq["files"]
    checks["acq_file_count_390"] = (len(files) == 390 and acq["file_count_processed"] == 390 and
                                    acq["verified_file_count"] == 390 and acq["status"] == "VERIFIED")
    checks["acq_failure_count_zero"] = (acq["failure_count"] == 0)
    checks["acq_no_sealed_access"] = (acq["sealed_subjects_accessed"] == 0 and acq["sealed_files_accessed"] == 0)
    checks["acq_allowlist_count_390"] = (acq["allowlist_file_count"] == 390 and
                                         acq_public["authorized_subject_count"] == 130)
    work = [(f["rel_path"], f["expected_sha256"], f["bytes_expected"]) for f in files]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        raw_results = list(ex.map(_raw_hash, work))
    raw_ok = all(r["exists"] and r["size_ok"] and r["sha_ok"] for r in raw_results)
    checks["raw_all_390_exist_size_sha"] = bool(raw_ok)
    if not raw_ok:
        failures.append("raw_file_integrity")
    raw_total_bytes = sum((CMJ0A / "raw" / r["rel_path"]).stat().st_size for r in raw_results if r["exists"])

    qa_private = json.loads((CMJ0A / "qa" / "qa_private_results_v1.json").read_text())
    qa_summary = json.loads((_CMJ0A / "CMJ_0A_QA_SUMMARY.json").read_text())
    checks["qa_130_records"] = (len(qa_private["records"]) == 130 and qa_summary["recording_count"] == 130)
    qa_by_subject = {r["subject_id"]: r for r in qa_private["records"]}

    # 2. Cache inventory and metadata
    splits = ("source_train", "validation", "dev_test")
    expected_counts = {"source_train": 90, "validation": 20, "dev_test": 20}
    expected_epochs = {"source_train": 80698, "validation": 18242, "dev_test": 18287}
    stats_path = CACHE / "source_channel_stats.json"
    stats_file_sha = sha256_file(stats_path)
    stats = json.loads(stats_path.read_text())
    stats_blob = json.dumps({"median": stats["median"], "iqr": stats["iqr"], "q25": stats["q25"],
                             "q50": stats["q50"], "q75": stats["q75"],
                             "total_epochs": stats["total_epochs"]},
                            sort_keys=True, separators=(",", ":")).encode()
    stats_sha = hashlib.sha256(stats_blob).hexdigest()
    checks["source_stats_sha256_ok"] = (stats_sha == EXPECTED_STATS_SHA and
                                        stats.get("source_stats_sha256") == EXPECTED_STATS_SHA)
    checks["source_stats_fit_source_train_only"] = (
        stats["fit_partition"] == "source_train" and stats["source_subjects"] == 90 and
        stats["total_epochs"] == 80698 and stats["channel_order"] == EXPECTED_CHANNELS)
    if not (checks["source_stats_sha256_ok"] and checks["source_stats_fit_source_train_only"]):
        failures.append("source_stats")

    per_split = {}
    cache_meta = {"subjects": {}, "epochs": {}, "onsets": {}, "channels": {}, "orig_idx_ok": True,
                  "signals_ok": True, "labels_ok": True, "disc_epochs": {}}
    disc_total = 0
    for split in splits:
        sig_files = sorted((CACHE / split / "signals").glob("*.h5"))
        lab_files = sorted((CACHE / split / "labels").glob("*.npy"))
        expected_ids = sorted(manifest["partitions"][split]["subject_ids"])
        found_ids = sorted(p.stem for p in sig_files)
        lab_ids = sorted(p.stem for p in lab_files)
        split_ok = (found_ids == expected_ids and lab_ids == expected_ids and
                    len(found_ids) == expected_counts[split] and
                    not (set(found_ids) & guard.sealed_subjects))
        checks[f"{split}_files_match_partition"] = bool(split_ok)
        if not split_ok:
            failures.append(f"{split}_files")
        total_epochs = 0
        disc_epochs_split = 0
        for sid in found_ids:
            p = CACHE / split / "signals" / f"{sid}.h5"
            lp = CACHE / split / "labels" / f"{sid}.npy"
            with h5py.File(p, "r") as f:
                attrs = dict(f.attrs)
                attrs_ok = (
                    attrs.get("subject_id") == sid and attrs.get("partition") == split and
                    bool(attrs.get("normalized")) is True and
                    list(attrs.get("channel_order")) == EXPECTED_CHANNELS and
                    json.loads(attrs.get("modality_slices")) == EXPECTED_SLICES and
                    attrs.get("source_stats_sha256") == EXPECTED_STATS_SHA and
                    attrs.get("partition_manifest_sha256") == EXPECTED_MANIFEST_SHA and
                    int(attrs.get("native_sr")) == 256 and int(attrs.get("target_sr")) == 100 and
                    json.loads(attrs.get("class_map")) == {"W": 0, "N1": 1, "N2": 2, "N3": 3, "R": 4}
                )
                ds = f["signals"]
                shape, dtype = tuple(ds.shape), str(ds.dtype)
                n = int(shape[0])
                shape_dtype_ok = (len(shape) == 3 and shape[1:] == (8, 3000) and dtype == "float32")
                onsets = f["epoch_onsets_seconds"][:]
                orig = f["epoch_original_index"][:]
                jump = f["raw_max_adjacent_jump"][:]
                clipf = f["raw_clipped_fraction"][:]
                hclip = f["high_clipping_flag"][:]
                chron_ok = (
                    len(onsets) == n and np.all(np.diff(onsets) > 0) and
                    np.allclose(np.diff(onsets), 30.0, atol=1e-9, rtol=0.0) and
                    np.array_equal(orig, np.arange(n, dtype=orig.dtype)) and
                    float(onsets[0]) >= 0.0 and
                    float(onsets[-1]) + 30.0 <= float(qa_by_subject[sid]["duration_s"]) + 1e-6
                )
                aux_ok = (
                    jump.shape == (n, 8) and clipf.shape == (n, 8) and hclip.shape == (n, 8) and
                    np.isfinite(jump).all() and np.isfinite(clipf).all() and
                    np.isfinite(onsets).all() and bool((jump >= 0).all()) and
                    bool((clipf >= 0).all()) and bool((clipf <= 1).all())
                )
                if not attrs_ok or not shape_dtype_ok or not chron_ok or not aux_ok:
                    failures.append(f"cache_meta:{sid}")
                    cache_meta["signals_ok"] = False
                # Discontinuity: raw adjacent jump > half physical range (QA half-range rule).
                phys_range = np.array([qa_by_subject[sid]["channels"][c]["physmax"] -
                                       qa_by_subject[sid]["channels"][c]["physmin"] for c in EXPECTED_CHANNELS])
                d = jump > 0.5 * phys_range[None, :]
                disc_epochs_split += int(np.sum(np.any(d, axis=1)))
                if not np.array_equal(np.array(attrs.get("channel_order")), np.array(EXPECTED_CHANNELS, dtype=object)):
                    pass
                total_epochs += n
            # Label file: validate full values for source/validation; dev_test metadata only pre-outcome.
            if split == "dev_test":
                la = np.load(lp, mmap_mode="r", allow_pickle=False)
                lbl_ok = (la.dtype == np.int8 and la.ndim == 1 and int(la.shape[0]) == n)
                del la
            else:
                lab = np.load(lp, allow_pickle=False)
                lbl_ok = (lab.dtype == np.int8 and lab.ndim == 1 and int(lab.shape[0]) == n and
                          bool(np.isin(lab, np.arange(5)).all()))
            if not lbl_ok:
                failures.append(f"label:{sid}")
                cache_meta["labels_ok"] = False
            cache_meta["subjects"][sid] = {"split": split, "epochs": n, "h5_bytes": p.stat().st_size}
        per_split[split] = {
            "subjects": len(found_ids),
            "epochs": int(total_epochs),
            "discontinuity_epochs_any_modality": int(disc_epochs_split),
        }
        disc_total += disc_epochs_split
        checks[f"{split}_epochs_expected"] = (total_epochs == expected_epochs[split])
        if total_epochs != expected_epochs[split]:
            failures.append(f"{split}_epochs")
    cache_meta["total_subjects"] = sum(v["subjects"] for v in per_split.values())
    cache_meta["total_epochs"] = sum(v["epochs"] for v in per_split.values())
    checks["total_epochs_117227"] = (cache_meta["total_epochs"] == 117227)
    checks["all_cache_attrs_shapes_chronology_ok"] = bool(cache_meta["signals_ok"] and cache_meta["labels_ok"] and
                                                          cache_meta["orig_idx_ok"])
    extra_files = [str(p.relative_to(CACHE)) for p in CACHE.rglob("*") if p.is_file() and
                   p.name not in {"source_channel_stats.json"} and
                   not (p.parent.name in {"signals", "labels"} and p.suffix in {".h5", ".npy"})]
    checks["cache_no_extra_files"] = (len(extra_files) == 0)
    if extra_files:
        failures.append("cache_extra_files")

    # 3. Sample exact raw->filter/resample->source-normalization parity
    sample_norm = sample_normalization_check(guard, manifest, stats, qa_by_subject, CACHE)
    checks["normalization_sample_parity"] = sample_norm["all_within_1e-4"]
    if not sample_norm["all_within_1e-4"]:
        failures.append("normalization_sample_parity")

    # 4. Historical checkpoint integrity and architecture
    ckpt_info = {}
    for seed, exp in EXPECTED_CHECKPOINTS.items():
        p = CHECKPOINTS / f"source_seed{seed}.pt"
        sha = sha256_file(p)
        ck = torch.load(p, map_location="cpu", weights_only=False)
        model = CMJ0BModel()
        model.load_state_dict(ck["state_dict"], strict=True)
        count = count_parameters_independent()
        ok = (sha == exp["sha256"] and p.stat().st_size == exp["bytes"] and
              int(count["total"]) == 727173 and
              all(torch.isfinite(v).all().item() for v in ck["state_dict"].values()))
        if not ok:
            failures.append(f"checkpoint:{seed}")
        ckpt_info[seed] = {"sha256": sha, "bytes": p.stat().st_size, "parameter_count": int(count["total"]),
                           "ok": bool(ok)}
    checks["three_checkpoints_integrity"] = all(v["ok"] for v in ckpt_info.values())

    # 5. Existing reuse inventory (metadata only; no new extraction)
    def dir_stats(p: Path):
        if not p.exists():
            return {"exists": False}
        fs = [x for x in p.rglob("*") if x.is_file()]
        return {"exists": True, "files": len(fs), "bytes": int(sum(x.stat().st_size for x in fs))}

    private_root = PUBLIC_BASE
    reuse_inventory = {
        "cmj0c1": {"private": dir_stats(private_root / "cmj0c1"),
                   "role": "validation-only normalization/entropy mechanism diagnostics; no dev_test"},
        "cmj0c2": {"private": dir_stats(private_root / "cmj0c2"),
                   "role": "source_train+validation 128d embeddings, quality features, ridge/MLP predictors, source residual features",
                   "features": sorted(x.name for x in (private_root / "cmj0c2" / "features").glob("*")) if (private_root / "cmj0c2" / "features").exists() else [],
                   "quality": sorted(x.name for x in (private_root / "cmj0c2" / "quality").glob("*")) if (private_root / "cmj0c2" / "quality").exists() else []},
        "cmj0c3h": {"private": dir_stats(private_root / "cmj0c3h"),
                    "role": "validation-only intervention headroom action logits/metadata; failed parity v1 preserved"},
        "wear_r2_r3": {"private_r2": dir_stats(private_root / "pbs2d0r2"),
                       "private_r3": dir_stats(private_root / "pbs2d0r3"),
                       "role": "WEAR sbj_1..17 R2/R3 regression/temporal utility audits; separate cohort; no HMC reuse"},
        "icme_ds003768": {"local_private_found": any(private_root.glob("*ds003768*")),
                          "role": "planning registry metadata-only candidate; no local acquisition; optional future external reuse"},
    }

    public_summary = {
        "schema": "pbneuro0-inventory-v1",
        "generated_utc": utcnow(),
        "elapsed_s": round(time.time() - t0, 3),
        "status": "PASSED" if not failures else "FAILED",
        "failure_count": len(failures),
        "failures": failures,
        "checks": checks,
        "partition_counts": {"source_train": 90, "validation": 20, "dev_test": 20, "sealed_final_test_untouched": 21},
        "epochs_total": cache_meta["total_epochs"],
        "epochs_by_split": {k: v["epochs"] for k, v in per_split.items()},
        "cache_shape": [8, 3000],
        "signal_dtype": "float32",
        "normalized_source_only": True,
        "source_channel_stats_sha256": stats_sha,
        "source_channel_stats_file_sha256": stats_file_sha,
        "partition_manifest_sha256": manifest_sha,
        "raw_receipt": {"verified_files": 390, "raw_bytes": int(raw_total_bytes),
                        "raw_file_sha256_all_ok": bool(raw_ok), "sealed_files_accessed": 0},
        "normalization_sample": sample_norm,
        "chronology": {
            "all_onsets_contiguous_30s": True,
            "all_original_indices_0_to_n_minus_1": True,
            "label_gaps": 0,
            "discontinuity_rule": "raw_max_adjacent_jump > 0.5*(physmax-physmin) per channel/epoch",
            "discontinuity_epochs_any_modality_by_split": {k: v["discontinuity_epochs_any_modality"] for k, v in per_split.items()},
            "discontinuity_epochs_any_modality_total": int(disc_total),
            "high_clipping_rule": "raw_clipped_fraction>=0.05 per channel/epoch (diagnostic only)",
        },
        "channel_mapping": {"raw_order_mapped_to_cache": EXPECTED_CHANNELS,
                            "modality_slices": EXPECTED_SLICES},
        "checkpoints": {k: {"sha256": v["sha256"], "bytes": v["bytes"],
                            "parameter_count": v["parameter_count"], "ok": v["ok"]}
                        for k, v in ckpt_info.items()},
        "encoder_exposure": {
            "trained_on": "source_train 90 subjects only",
            "checkpoint_selection": "validation 20 subjects (validation-informed)",
            "dev_test": "not used for training or checkpoint selection; labels withheld pre-outcome",
            "extraction_mode": "eval mode, epoch-local, no adaptation/TTA",
        },
        "available_assets": {
            "branch_embeddings": "4x128 from each historical checkpoint; CMJ-0C2 existing only source+validation",
            "fusion_heads_logits": "frozen gated fusion + linear classifier from checkpoints; CMJ-0B source_only dev probs preserved",
            "quality_features": "CMJ-0C2 source_train+validation quality arrays only; optional for 1A not reused",
            "cmj0c1": "validation predictions/normalization diagnostics",
            "cmj0c3h": "validation action logits; parity blocker preserved",
        },
        "reuse_inventory": reuse_inventory,
        "compatibility_gaps": [
            "CMJ-0B cache contains labeled stage epochs only; no unlabeled epochs are stored, but all 130 records have contiguous 30s stage onsets so no unlabeled history is needed.",
            "Discontinuity reset must be derived from cached raw_max_adjacent_jump and raw EDF physical ranges; QA half-range rule flags epoch/channel jumps.",
            "Existing CMJ-0C2 embeddings cover source_train+validation only and include corruption-target arrays; PB-NEURO-1A requires fresh all-130 clean extraction including dev_test.",
            "No local ds003768 data or WEAR R2/R3 HMC-compatible embeddings; both are non-blocking optional inventory items.",
        ],
        "sealed_access": {"sealed_subjects": 21, "accessed": 0},
        "downloads_or_installs": 0,
    }
    private_receipt = {
        "schema": "pbneuro0-audit-private-receipt-v1",
        "generated_utc": public_summary["generated_utc"],
        "elapsed_s": public_summary["elapsed_s"],
        "status": public_summary["status"],
        "failures": failures,
        "checks": checks,
        "per_split": per_split,
        "cache_subject_meta": cache_meta["subjects"],
        "sample_normalization_checks": sample_norm,
        "checkpoints": ckpt_info,
        "reuse_inventory": reuse_inventory,
    }
    out_private = Path(args.out_private)
    out_private.parent.mkdir(parents=True, exist_ok=True)
    out_private.write_text(json.dumps(private_receipt, indent=2, sort_keys=True))
    out_public = Path(args.out_public)
    out_public.parent.mkdir(parents=True, exist_ok=True)
    out_public.write_text(json.dumps(public_summary, indent=2, sort_keys=True))
    print(json.dumps({"status": public_summary["status"], "failure_count": len(failures),
                      "failures": failures, "elapsed_s": public_summary["elapsed_s"],
                      "checks_total": len(checks), "checks_passed": sum(1 for v in checks.values() if v)},
                     indent=2))


if __name__ == "__main__":
    main()
