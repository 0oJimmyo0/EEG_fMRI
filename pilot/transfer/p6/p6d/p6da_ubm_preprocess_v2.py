#!/usr/bin/env python3
"""P6-D-A Task 2 (CPU, official UBM env): official filtering/resampling base per authorized scan.

Extracts the official UBM EegExtractor notch[50,60]->FIR 0.1-75Hz->200Hz resampled full-recording
base BEFORE official RobustScaler, plus exact support-frame sample ends (target-free). This base is
used only for the predeclared official UBM alternative allocation-specific RobustScaler sensitivity;
no target source is opened.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import json
import os
import resource
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import mne

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[3]
for _d in (str(HERE), str(WORKTREE / "pilot/transfer/p6/p6b1"), str(WORKTREE / "pilot/transfer/p6/p/p6a1").replace("/p6/p/p6a1", "/p6/p6a1")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from p6da_common import (P6DA_CONFIG_PATH, P6DAError, append_p6da_resource_event, load_json, load_p6da_predeclaration,
                         now, sha256_file, verify_p6da_config, verify_p6da_preaccess_freeze, verify_p6da_role_binding,
                         write_json)
import p6b1_data as b1data


def _official_filtered_base(source_microvolts: np.ndarray, source_root: Path, local_folder: Path, tmpdir: Path):
    """Capture official post-filtering/resampling base in float64 BEFORE official MneTimedArray float32 cast.

    Official EegExtractor applies RobustScaler on the float64 MNE raw array before
    MneTimedArray.from_native casts to float32. Capturing the float64 array at that
    exact point preserves the official scaler/window domain so a manual RobustScaler
    baseline reproduces official Processor windows bit-identically.
    """
    source_root = Path(source_root).resolve()
    root_text = str(source_root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    import universal_brain
    if not Path(universal_brain.__file__).resolve().is_relative_to(source_root):
        raise P6DAError("imported universal_brain module outside pinned official source root")
    import neuralset as ns
    from neuraltrain.pretrain import encoder as ntencoder
    import p6a1_ubm as adapter
    exp = ntencoder.read_release_config(str(local_folder))
    tok = {k: copy.deepcopy(v) for k, v in exp["brain_model_config"]["tokenizers"]["eeg"].items()}
    tok["extractor"]["scaler"] = None
    tok["extractor"]["clamp"] = None
    tok["extractor"]["store_dtype"] = "float32"
    n = tok.get("patchifiers", {}).get("space", {}).get("position_extractor", {}).get("neuro")
    if isinstance(n, dict):
        n["scaler"] = None; n["clamp"] = None; n["store_dtype"] = "float32"
    proc = universal_brain.Processor.from_tokenizer(tok)
    raw_full = adapter.make_raw_for_processor(source_microvolts, sfreq=250.0)
    captured: dict[str, Any] = {}
    MTA = ns.extractors.neuro.MneTimedArray
    orig_from_native_cm = MTA.from_native.__func__
    def _patched_from_native(cls, raw_arg, start=None):
        arr = raw_arg.get_data()
        if arr.ndim == 2 and arr.shape[0] == 19:
            captured["data"] = np.array(arr, dtype=np.float64, copy=True)
        return orig_from_native_cm(cls, raw_arg, start=start)
    MTA.from_native = classmethod(_patched_from_native)
    try:
        with tempfile.TemporaryDirectory(dir=str(tmpdir)) as td:
            fif = Path(td) / "recording_raw.fif"
            raw_full.save(fif, verbose=False)
            event = ns.events.etypes.Eeg(filepath=str(fif), timeline=str(fif), subject="0",
                                         extra={"study": "universal_brain.processor"}, start="auto")
            with mne.utils.use_log_level("WARNING"):
                proc.neuro.prepare([event])
                ta = proc.neuro._preprocess_raw(event.read(), event)
                freq = float(ta.frequency)
    finally:
        MTA.from_native = classmethod(orig_from_native_cm)
    if "data" not in captured:
        raise P6DAError("official filtered float64 base capture missing")
    data = np.ascontiguousarray(captured["data"], dtype=np.float64)
    if data.ndim != 2 or data.shape[0] != 19 or data.shape[1] < 4000 or not np.isfinite(data).all():
        raise P6DAError(f"official filtered base shape/finiteness invalid {data.shape}")
    if abs(freq - 200.0) > 1e-9:
        raise P6DAError(f"official filtered base frequency {freq} != 200")
    return data, {"official_filtered_base_frequency_hz": freq,
                   "official_filtered_base_shape": [int(data.shape[0]), int(data.shape[1])],
                   "official_filtered_base_dtype": "float64",
                   "captured_before_official_from_native_float32_cast": True,
                   "official_tokenizer_config_sha256": hashlib.sha256(
                       json.dumps(tok, sort_keys=True, default=str).encode()).hexdigest()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--private-root", type=Path, default=None)
    args = ap.parse_args()
    started = time.monotonic(); cpu_start = time.process_time()
    root = args.private_root.resolve() if args.private_root else Path(os.environ.get("P6DA_PRIVATE_ROOT") or os.environ["P6D_PRIVATE_ROOT"]).resolve()
    success = False; err_msg = None
    try:
        verify_p6da_config(); verify_p6da_preaccess_freeze()
        pre = load_p6da_predeclaration(root); rb = verify_p6da_role_binding(pre, verify_reuse_hashes=False)
        aliases = list(rb["all_scan_aliases"])
        if len(aliases) != 15: raise P6DAError("expected 15 training-role aliases")
        mp1 = rb["model_paths"]["M1"]
        src_root = Path(mp1["source_root"]).resolve(); local_folder = Path(mp1["local_folder"]).resolve()
        import p6a1_ubm as adapter
        sinfo = adapter.verify_source(src_root)
        cinfo = adapter.verify_checkpoint_files(local_folder)
        if sinfo.get("source_revision") != "8bb91c7dfe6336eb3839436aee4568d4b9bad0ed":
            raise P6DAError("UBM source revision mismatch")
        if cinfo.get("checkpoint_sha256") != "43ff00ec3aa96ea2756def8be94512de01d24df99c53ed02903253e7ef3aad83":
            raise P6DAError("UBM checkpoint identity mismatch")
        allowed = set(rb["allowlist_scans"])
        meta_rel = rb["release_metadata"]
        out_dir = root / "features" / "ubm_filtered_base"
        out_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        recs = {}
        tmpdir = root / "tmp"; tmpdir.mkdir(parents=True, exist_ok=True, mode=0o700)
        for alias in aliases:
            out_npy = out_dir / f"{alias}.npy"; out_meta = out_dir / f"{alias}.meta.json"
            if out_npy.exists() or out_meta.exists(): raise P6DAError(f"refusing overwrite filtered base {alias}")
            sid = rb["scan_alias_to_id"][alias]
            loaded = b1data.load_raw_eeg_only(sid, release_metadata=meta_rel, allowed_scans=allowed, channels="19")
            checks = {
                "source_checksums_verified_before_decode": True,
                "source_sampling_hz_250": True,
                "sampling_hz_200": True,
                "frames_567_contiguous": bool(len(loaded["frames"]) == 567 and np.all(np.diff(loaded["frames"]) == 1)),
                "frame_labels_first_last": [int(loaded["frames"][0]), int(loaded["frames"][-1])],
                "support_rows_33_533": bool(len(loaded["support_frames"]) == 501 and int(loaded["support_frames"][0]) == 33 and int(loaded["support_frames"][-1]) == 533),
                "support_frame_labels_first_last": [int(loaded["support_frame_labels"][0]), int(loaded["support_frame_labels"][-1])],
                "channel_order_exact": bool(list(loaded["channels_used"]) == list(adapter.CHANNELS_19)),
                "channel_count": int(len(loaded["channels_used"])),
                "all_finite_source_eeg": bool(np.isfinite(loaded["source_eeg_microvolts"]).all()),
                "target_source_opened": False,
            }
            if checks["frame_labels_first_last"] != [8, 574] or checks["support_frame_labels_first_last"] != [41, 541] or checks["channel_count"] != 19 or not checks["all_finite_source_eeg"]:
                raise P6DAError("raw support checks failed")
            base, filt_info = _official_filtered_base(loaded["source_eeg_microvolts"], src_root, local_folder, tmpdir)
            ends = np.asarray(loaded["support_ends"], dtype=np.int64)
            if ends.shape != (501,) or np.any(ends < 3200) or np.any(ends > base.shape[1]):
                raise P6DAError(f"support_ends outside filtered base bounds {ends.shape} {base.shape}")
            if np.any(np.diff(ends) <= 0):
                raise P6DAError("support_ends not strictly increasing")
            tmp_npy = out_dir / f".{alias}.tmp.npy"
            if tmp_npy.exists(): raise P6DAError("stale temp filtered base")
            with tmp_npy.open("wb") as f:
                np.save(f, base, allow_pickle=False)
            os.chmod(tmp_npy, 0o600); h = sha256_file(tmp_npy); nb = int(tmp_npy.stat().st_size)
            os.replace(tmp_npy, out_npy)
            meta = {
                "schema": "p6da-ubm-filtered-base-v1", "stage": "P6-D-A", "alias": alias,
                "created_utc": now(), "supported_target_free": True, "target_source_opened": False,
                "units": "official UBM input units at filtered/resampled stage (volts/physical source via make_raw_for_processor)",
                "dtype": "float64", "shape": [int(base.shape[0]), int(base.shape[1])], "n_samples": int(base.shape[1]),
                "bytes": nb, "sha256": h, "support_ends_200hz_samples": [int(x) for x in ends.tolist()],
                "support_end_min": int(ends.min()), "support_end_max": int(ends.max()),
                "official_filtered_base_frequency_hz": filt_info["official_filtered_base_frequency_hz"],
                "official_filtered_base_shape": filt_info["official_filtered_base_shape"],
                "official_filtered_base_dtype": filt_info.get("official_filtered_base_dtype", "float64"),
                "captured_before_official_from_native_float32_cast": True,
                "official_tokenizer_config_sha256": filt_info["official_tokenizer_config_sha256"],
                "official_source_revision": sinfo["source_revision"],
                "official_processor_source_sha256": sinfo["processor_source_sha256"],
                "official_checkpoint_sha256": cinfo["checkpoint_sha256"],
                "official_config_sha256": cinfo["config_sha256"],
                "preprocessing": "official EegExtractor path before RobustScaler: notch[50,60] harmonics, FIR band-pass 0.1-75Hz, resample 200Hz; scaler/clamp disabled only to capture filtered/resampled base; official clamp +-20 and official encoder applied later",
                "support_checks": checks, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            }
            write_json(out_meta, meta, private=True)
            recs[alias] = {"path": str(out_npy.resolve()), "sha256": h, "bytes": nb, "meta_sha256": sha256_file(out_meta),
                           "n_samples": int(base.shape[1]), "support_ends_count": len(ends)}
            print(f"filtered base complete {alias}", flush=True)
        # job receipt
        jr = {"schema": "p6da-ubm-filtered-base-private-v1", "stage": "P6-D-A", "created_utc": now(),
              "config_sha256": sha256_file(P6DA_CONFIG_PATH), "aliases": aliases, "records": recs,
              "target_source_opened": False, "development_access": False, "locked_test_access": False,
              "runtime": {"wall_seconds": float(time.monotonic() - started), "process_cpu_seconds": float(time.process_time() - cpu_start),
                          "max_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)},
              "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
        jp = root / "extraction" / "ubm_filtered_base_private.json"
        if jp.exists() or jp.is_symlink(): raise P6DAError("filtered base receipt exists")
        write_json(jp, jr, private=True)
        wall = time.monotonic() - started
        ledger = append_p6da_resource_event(root, {"phase": "p6da_ubm_filtered_base", "job": "p6da_ubm_preprocess",
                                                     "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                                                     "allocated_cpu_core_hours": float(wall / 3600.0), "allocated_gpu_hours": 0.0,
                                                     "success": True, "error": None})
        if not (ledger["within_cpu_cap"] and ledger["within_gpu_cap"] and ledger["within_storage_cap"]):
            raise P6DAError("P6-D-A cap exceeded after filtered base")
        success = True
        print(json.dumps({"status": "PASS", "phase": "p6da_ubm_filtered_base", "aliases": len(aliases),
                          "total_bytes": int(sum(v["bytes"] for v in recs.values())),
                          "wall_seconds": round(float(wall), 3),
                          "private_storage_bytes": ledger["storage_current_p6da_root"]["apparent_bytes"]}, sort_keys=True))
        return 0
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"; raise
    finally:
        if not success:
            try:
                wall = time.monotonic() - started
                append_p6da_resource_event(root, {"phase": "p6da_ubm_filtered_base_failed", "job": "p6da_ubm_preprocess",
                                                    "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                                                    "allocated_cpu_core_hours": float(wall / 3600.0), "allocated_gpu_hours": 0.0,
                                                    "success": False, "error": err_msg})
            except Exception: pass


if __name__ == "__main__":
    raise SystemExit(main())
