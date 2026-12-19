"""Build D1 private waveform and frozen native-token caches from training scans only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import mne
import numpy as np

from common import (
    CHANNELS,
    CBRAMOD_CHECKPOINT_SHA256,
    CBRAMOD_REVISION,
    DATASET_REVISION,
    PRIVATE,
    ROOT,
    SUPPORT,
    json_read,
    sha256_file,
    split_and_files,
    write_json,
)


def waveform_cache_dir() -> Path:
    return PRIVATE / "cache/waveforms"


def token_cache_dir(model: str) -> Path:
    return PRIVATE / "cache/tokens" / model


def read_waveform_cache(scan_id: str) -> dict[str, np.ndarray]:
    path = waveform_cache_dir() / f"{scan_id}.npz"
    with np.load(path, allow_pickle=False) as z:
        return {key: np.asarray(z[key]) for key in ("eeg", "frames", "trigger_samples", "bold", "support_ends", "support_frames")}


def centered_waveforms(eeg: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Centered 16-second upstream windows using the inclusive endpoint guard."""
    from protocol import windows

    ends = np.asarray(ends, dtype=np.int64)
    if len(ends) == 0 or np.max(ends) + 1 > eeg.shape[1]:
        raise ValueError("inclusive endpoint exceeds recording")
    extended = windows(eeg, ends + 1, 3201)
    return (extended[..., :-1] - extended.mean(axis=-1, keepdims=True)).astype(np.float32)


def build_waveforms(resume: bool = False) -> dict:
    split, files = split_and_files()
    train = tuple(split["train"])
    if len(train) != 15:
        raise ValueError("expected 15 training scans")
    out_dir = waveform_cache_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = PRIVATE / "cache/waveform-manifest.json"
    if manifest_path.exists() and not resume:
        raise FileExistsError("waveform manifest already exists; rerun with --resume")
    existing = json_read(manifest_path) if manifest_path.exists() else {}
    records = dict(existing.get("records", {}))
    from extract import read_run

    mne.set_log_level("ERROR")
    data_root = Path("/data/neurogroup/somasum/NeuroBOLT/data")
    for scan_id in train:
        if scan_id not in split["train"]:
            raise PermissionError("scan outside authorized training split")
        path = out_dir / f"{scan_id}.npz"
        if resume and path.exists() and scan_id in records:
            if sha256_file(path) != records[scan_id]["sha256"]:
                raise ValueError("existing waveform cache hash mismatch")
            continue
        tick = time.monotonic()
        eeg, ends, bold, frames, qc = read_run(scan_id, data_root, files, CHANNELS, split)
        if tuple(qc["channels"]) != CHANNELS:
            raise ValueError("raw channel order differs from frozen channel order")
        if frames.shape != (567,) or bold.shape != (567, 64) or ends.shape != (567,):
            raise ValueError("unexpected training scan dimensions")
        with np.load(ROOT / ".work/runs/neurobolt-round2/context" / f"{scan_id}.npz", allow_pickle=False) as z:
            if not (np.array_equal(z["frames"], frames)
                    and np.array_equal(z["trigger_samples"], ends)
                    and np.array_equal(z["bold"], bold)):
                raise ValueError("D1 raw alignment differs from verified training context")
        filtered = mne.filter.filter_data(
            eeg.astype(np.float64), 200.0, 0.5, None, verbose="ERROR"
        ).astype(np.float32)
        support_ends = ends[SUPPORT]
        support_frames = frames[SUPPORT]
        waves = centered_waveforms(filtered, support_ends)
        if waves.shape != (501, 26, 3200) or not np.isfinite(waves).all():
            raise ValueError("invalid centered waveform cache")
        temp = path.with_suffix(".partial")
        with temp.open("wb") as stream:
            np.savez(
                stream, eeg=filtered, frames=frames, trigger_samples=ends, bold=bold,
                support_ends=support_ends, support_frames=support_frames,
            )
        temp.replace(path)
        records[scan_id] = {
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
            "source_context_sha256": sha256_file(ROOT / ".work/runs/neurobolt-round2/context" / f"{scan_id}.npz"),
            "raw_qc": qc,
            "channels": list(CHANNELS),
            "support_frames": [33, 533],
            "support_count": 501,
            "filter": "mne.filter.filter_data(0.5,None) float64->float32",
            "epoch_window": "centered inclusive endpoint; 3200 samples",
        }
        write_json(manifest_path, {
            "schema": "d1-waveform-cache-v1",
            "dataset_revision": DATASET_REVISION,
            "role": "training-only",
            "access_flags": {"development": False, "locked_test": False},
            "records": records,
        })
        print(f"waveforms {scan_id} {qc['samples']} samples {time.monotonic()-tick:.1f}s", flush=True)
    if set(records) != set(train):
        raise ValueError("waveform cache incomplete")
    manifest = json_read(manifest_path)
    manifest["records"] = records
    write_json(manifest_path, manifest)
    return manifest


def build_tokens(model_names: list[str], batch_size: int = 32, device: str = "cuda") -> dict:
    import torch
    from models.cbramod import CBraMod
    from torch import nn

    split, _ = split_and_files()
    train = tuple(split["train"])
    checkpoint_path = ROOT / ".work/weights/cbramod/pretrained_weights.pth"
    if sha256_file(checkpoint_path) != CBRAMOD_CHECKPOINT_SHA256:
        raise ValueError("CBraMod checkpoint SHA-256 mismatch")
    if not torch.cuda.is_available():
        raise RuntimeError("token extraction requires GPU")
    if "A6000" not in torch.cuda.get_device_name():
        raise RuntimeError("expected A6000 GPU for CBraMod token cache")
    manifest_path = PRIVATE / "cache/token-manifest.json"
    if manifest_path.exists():
        manifest = json_read(manifest_path)
    else:
        manifest = {
            "schema": "d1-native-token-cache-v1",
            "dataset_revision": DATASET_REVISION,
            "cbramod_revision": CBRAMOD_REVISION,
            "checkpoint_sha256": CBRAMOD_CHECKPOINT_SHA256,
            "role": "training-only",
            "access_flags": {"development": False, "locked_test": False},
            "models": {},
        }
    for model_name in model_names:
        if model_name != "pretrained" and (
                not model_name.startswith("random") or not model_name[6:].isdigit()):
            raise ValueError("unsupported token model")
        model_seed = int(model_name[6:]) if model_name.startswith("random") else 12345
        out_dir = token_cache_dir(model_name)
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(model_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(model_seed)
        backbone = CBraMod()
        if model_name == "pretrained":
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            result = backbone.load_state_dict(state, strict=True)
            if result.missing_keys or result.unexpected_keys:
                raise ValueError("CBraMod checkpoint mapping incomplete")
        backbone.proj_out = nn.Identity()
        backbone.eval().requires_grad_(False).to(device)
        records = {}
        for scan_id in train:
            out_path = out_dir / f"{scan_id}.npz"
            cache = read_waveform_cache(scan_id)
            waves = centered_waveforms(cache["eeg"], cache["support_ends"])
            waves = waves.reshape(501, 26, 16, 200) / 100.0
            tokens = []
            with torch.inference_mode():
                for start in range(0, len(waves), batch_size):
                    x = torch.from_numpy(waves[start:start + batch_size]).to(device)
                    with torch.autocast(device, enabled=False):
                        t = backbone(x)
                    if t.shape != (len(x), 26, 16, 200) or not torch.isfinite(t).all():
                        raise ValueError("invalid native token output")
                    tokens.append(t.float().cpu().numpy().astype(np.float16))
            arr = np.concatenate(tokens, axis=0)
            if arr.shape != (501, 26, 16, 200) or not np.isfinite(arr).all():
                raise ValueError("invalid token cache")
            temp = out_path.with_suffix(".partial")
            with temp.open("wb") as stream:
                np.savez_compressed(
                    stream, tokens=arr, support_frames=cache["support_frames"],
                    model=model_name, source_waveform_sha256=sha256_file(waveform_cache_dir() / f"{scan_id}.npz"),
                )
            temp.replace(out_path)
            records[scan_id] = {
                "sha256": sha256_file(out_path),
                "bytes": out_path.stat().st_size,
                "shape": list(arr.shape),
                "dtype": "float16",
                "source_waveform_sha256": records_scan_source(scan_id),
            }
            print(f"tokens {model_name} {scan_id} {time.monotonic():.1f}", flush=True)
        manifest["models"][model_name] = {"records": records}
        write_json(manifest_path, manifest)
        del backbone
        torch.cuda.empty_cache()
    return manifest


def records_scan_source(scan_id: str) -> str:
    manifest = json_read(PRIVATE / "cache/waveform-manifest.json")
    return manifest["records"][scan_id]["sha256"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("waveforms", "tokens"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--models", default="pretrained,random12345")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.command == "waveforms":
        build_waveforms(resume=args.resume)
    else:
        build_tokens(args.models.split(","), batch_size=args.batch_size, device=args.device)


if __name__ == "__main__":
    main()
