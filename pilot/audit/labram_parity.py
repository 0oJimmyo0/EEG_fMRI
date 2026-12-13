"""Compare official and historical LaBraM on one authorized cached EEG window."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

CHANNELS = ("FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8",
            "T7", "T8", "P7", "P8", "FPZ", "FZ", "CZ", "PZ", "POZ", "OZ", "FT9", "FT10", "TP9", "TP10")
EXPECTED_CHECKPOINT = "7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c"
OFFICIAL_REVISION = "c431221e6cfd23dbfa9950e0180682fb322b0548"
HISTORICAL_REVISION = "72023b7cad5e864442441855e3e3a1195d7e532c"
ATOL = 1e-6
RTOL = 1e-5
CACHE_ATOL = 1e-3
CACHE_RTOL = 1e-3
FS = 200
HISTORICAL_BATCH_SIZE = 16
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "pilot"))
from protocol import frame_indices


def prepare_signal(raw, mne):
    """Apply the repository's event-preserving resample before windowing."""
    events, labels = mne.events_from_annotations(raw, verbose="ERROR")
    events = events[events[:, 2] == labels["R149"]]
    if raw.info["sfreq"] != FS:
        raw, events = raw.resample(FS, events=events, verbose="ERROR")
    triggers = events[:, 0] - raw.first_samp
    valid = frame_indices(triggers, raw.n_times, history=16 * FS, interval=round(2.1 * FS))
    return raw, triggers[valid]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validate_source_identity(official_revision: str, historical_revision: str,
                             official_remote: str, historical_remote: str) -> None:
    if official_revision != OFFICIAL_REVISION or "935963004/LaBraM" not in official_remote:
        raise RuntimeError("Official LaBraM checkout does not match the pinned author repository")
    if historical_revision != HISTORICAL_REVISION or "0oJimmyo0/labram_rep" not in historical_remote:
        raise RuntimeError("Historical LaBraM fork does not match the recorded project source")
    if official_revision == historical_revision or official_remote == historical_remote:
        raise RuntimeError("Official and historical LaBraM sources resolve to the same repository")


def precision_contract(cuda_autocast_fp16: bool, window_count: int) -> tuple[str, str]:
    if cuda_autocast_fp16 and window_count != HISTORICAL_BATCH_SIZE:
        raise ValueError("CUDA cache replay must use the original 16-window batch size")
    return (("cuda_autocast_fp16", "float16") if cuda_autocast_fp16
            else ("cpu_fp32", "float32"))


def cache_storage_features(features: np.ndarray, *, cuda_autocast_fp16: bool) -> np.ndarray:
    return np.asarray(features, dtype=np.float16 if cuda_autocast_fp16 else np.float32)


def classify_parity_status(source_parity: bool, cache_parity: bool | None) -> tuple[str, str, str]:
    source_status = "PASS" if source_parity else "FAIL"
    cache_status = "INCOMPARABLE" if cache_parity is None else "PASS" if cache_parity else "MISMATCH"
    overall = ("PASS" if source_parity and cache_parity else
               "PARTIAL" if source_parity else "FAIL")
    return overall, source_status, cache_status


def project_context_features(eeg, ends, model, channels, device, batch_size=HISTORICAL_BATCH_SIZE):
    """Replay the exact project extractor that produced the context cache."""
    from extract import embed_context
    return embed_context(eeg, ends, model, channels, device, batch_size)["ctx16"]


def source_channel_vocabulary(utils_path: Path) -> list[str]:
    """Read the literal upstream channel vocabulary without importing optional metrics."""
    tree = ast.parse(utils_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "standard_1020" for target in node.targets
        ):
            value = ast.literal_eval(node.value)
            if isinstance(value, list) and len(value) == len(set(value)) and all(isinstance(x, str) for x in value):
                return value
    raise RuntimeError("Pinned LaBraM utils.py has no literal standard_1020 vocabulary")


def _child(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cuda-autocast-fp16", action="store_true")
    parser.add_argument("--project-context-extractor", action="store_true")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(args.repo.resolve()))
    import torch
    from modeling_finetune import labram_base_patch200_200

    if digest(args.checkpoint) != EXPECTED_CHECKPOINT:
        raise RuntimeError("Unexpected LaBraM checkpoint")
    model = labram_base_patch200_200(num_classes=0, use_mean_pooling=False, init_values=0.1)
    with torch.serialization.safe_globals([
        __import__("argparse").Namespace,
        (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"), np.dtype,
        np.dtypes.Float64DType, np.dtypes.Float32DType,
    ]):
        loaded = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = loaded.get("model", loaded.get("module", loaded))
    if any(key.startswith("student.") for key in state):
        state = {key.removeprefix("student."): value for key, value in state.items()
                 if key.startswith("student.")}
    report = model.load_state_dict(state, strict=False)
    if report.missing_keys or any(not key.startswith(("head.", "lm_head.", "mask_token"))
                                  for key in report.unexpected_keys):
        raise RuntimeError(f"Unexpected checkpoint mapping: {report}")
    loaded_keys = sorted(set(model.state_dict()) & set(state))
    state_hash = hashlib.sha256()
    with torch.no_grad():
        for key in loaded_keys:
            value = model.state_dict()[key].detach().contiguous().view(torch.uint8).numpy().tobytes()
            state_hash.update(key.encode() + b"\0" + hashlib.sha256(value).digest())
    model.eval().requires_grad_(False)
    device = torch.device("cuda" if args.cuda_autocast_fp16 else "cpu")
    if args.cuda_autocast_fp16:
        if not torch.cuda.is_available() or "A6000" not in torch.cuda.get_device_name(0):
            raise RuntimeError("CUDA autocast replay requires the allocated A6000 GPU")
    model.to(device)
    sample = np.load(args.input, allow_pickle=False)
    batch_size = int(sample["window"].shape[0])
    vocab = source_channel_vocabulary(args.repo / "utils.py")
    channels = [0] + [vocab.index(ch) + 1 for ch in CHANNELS]
    if args.project_context_extractor:
        if "eeg" not in sample or "ends" not in sample:
            raise RuntimeError("Exact project extractor replay requires raw EEG and aligned triggers")
        features = project_context_features(sample["eeg"], sample["ends"], model, channels,
                                            device, HISTORICAL_BATCH_SIZE)
    else:
        x = torch.from_numpy(sample["window"].copy()).to(device).float().reshape(batch_size, 26, 16, 200) / 100
        with torch.inference_mode(), torch.autocast(device.type, enabled=args.cuda_autocast_fp16):
            tokens = model.forward_features(x, input_chans=channels, return_patch_tokens=True)
            features = tokens.reshape(batch_size, 26, 16, 200).mean(dim=1).float().cpu().numpy()
    if not args.project_context_extractor:
        features = cache_storage_features(features, cuda_autocast_fp16=args.cuda_autocast_fp16)
    np.savez(args.output, features=features)
    source_files = {}
    repo_root = args.repo.resolve()
    for module in tuple(sys.modules.values()):
        source = getattr(module, "__file__", None)
        if not source:
            continue
        path = Path(source).resolve()
        try:
            relative = path.relative_to(repo_root).as_posix()
        except ValueError:
            continue
        if path.is_file() and path.suffix == ".py":
            source_files[relative] = digest(path)
    adapter = getattr(model, "native_axis_adapter", None)
    lora_module_count = sum(module.__class__.__name__ == "LoRALinear" for module in model.modules())
    return {"state_sha256": state_hash.hexdigest(), "matched_tensors": len(loaded_keys),
            "feature_shape": list(features.shape), "missing_key_count": len(report.missing_keys),
            "unexpected_keys": report.unexpected_keys, "imported_source_files": source_files,
            "adapter_active": adapter is not None, "lora_module_count": lora_module_count,
            "precision_mode": "cuda_autocast_fp16" if args.cuda_autocast_fp16 else "cpu_fp32",
            "stored_dtype": str(features.dtype), "device": torch.cuda.get_device_name(0) if args.cuda_autocast_fp16 else "cpu",
            "torch_version": torch.__version__, "cuda_runtime": torch.version.cuda}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--official-root", type=Path, required=True)
    parser.add_argument("--historical-root", type=Path, required=True)
    parser.add_argument("--calibration-manifest", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--context-dir", type=Path, required=True)
    parser.add_argument("--release-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cuda-autocast-fp16", action="store_true")
    parser.add_argument("--project-context-extractor", action="store_true")
    parser.add_argument("--window-count", type=int, default=8)
    args = parser.parse_args(argv)
    precision_mode, stored_dtype = precision_contract(args.cuda_autocast_fp16, args.window_count)
    if args.project_context_extractor:
        stored_dtype = "float16"
    if args.window_count <= 0 or args.window_count > HISTORICAL_BATCH_SIZE:
        raise ValueError("Window count must be between 1 and the original 16-window extraction batch")
    if args.checkpoint.is_symlink() or digest(args.checkpoint) != EXPECTED_CHECKPOINT:
        raise RuntimeError("Checkpoint provenance does not match the audited generic LaBraM checkpoint")
    official_revision = subprocess.check_output(["git", "-C", str(args.official_root), "rev-parse", "HEAD"], text=True).strip()
    historical_revision = subprocess.check_output(["git", "-C", str(args.historical_root), "rev-parse", "HEAD"], text=True).strip()
    official_remote = subprocess.check_output(["git", "-C", str(args.official_root), "remote", "get-url", "origin"], text=True).strip()
    historical_remote = subprocess.check_output(["git", "-C", str(args.historical_root), "remote", "get-url", "origin"], text=True).strip()
    validate_source_identity(official_revision, historical_revision, official_remote, historical_remote)

    manifest = json.loads(args.calibration_manifest.read_text())
    split = json.loads(args.split.read_text())
    draw = manifest.get("draw", [])
    if len({item.split("-", 1)[0] for item in draw}) != 4 or set(split) != {"train", "dev", "test"}:
        raise RuntimeError("Unexpected calibration or split manifest")
    # Use one existing four-participant calibration scan; no development/test scan is opened.
    scan = manifest["draw"][0]
    if scan not in split["train"]:
        raise RuntimeError("Calibration draw contains a scan outside training participants")
    context_path = args.context_dir / f"{scan}.npz"
    with np.load(context_path, allow_pickle=False) as z:
        if "trigger_samples" not in z or "ctx16" not in z or "qc" not in z:
            raise RuntimeError("Authorized context cache lacks input alignment evidence")
        ends = z["trigger_samples"][:args.window_count].astype(np.int64)
        historical_feature = z["ctx16"][:args.window_count].astype(np.float32)
        qc = json.loads(str(z["qc"].item()))
    if tuple(qc.get("channels", ())) != CHANNELS:
        raise RuntimeError("Cached EEG channel order differs from the locked 26-channel order")
    eeg_path = args.data_root / "EEG" / f"{scan}_eeg.set"
    eeg_manifest = json.loads(args.release_manifest.read_text())
    for suffix in (".set", ".fdt"):
        relative = f"EEG/{scan}_eeg{suffix}"
        expected_file = next((item for item in eeg_manifest["siblings"]
                              if item.get("rfilename", "").endswith(f"{scan}_eeg{suffix}")), None)
        actual_path = args.data_root / relative
        if expected_file is None or digest(actual_path) != expected_file["lfs"]["sha256"]:
            raise RuntimeError("Calibration EEG checksum does not match release manifest")

    import mne
    raw = mne.io.read_raw_eeglab(eeg_path, preload=True, verbose="ERROR")
    names = [name.upper().rstrip("'") for name in raw.ch_names]
    raw, trigger_samples = prepare_signal(raw, mne)
    with np.load(context_path, allow_pickle=False) as z:
        cached_triggers = z["trigger_samples"].astype(np.int64)
    if not np.array_equal(trigger_samples, cached_triggers):
        raise RuntimeError("Resampled scanner events differ from the audited EEG-BOLD alignment")
    picks = [names.index(name) for name in CHANNELS]
    eeg = raw.get_data(picks=picks, units="uV").astype(np.float32)
    if (raw.info["sfreq"] != FS or len(ends) != args.window_count or
            ends.min() < 3200 or ends.max() > eeg.shape[-1]):
        raise RuntimeError("Cached calibration window does not match 200-Hz, 16-second preprocessing")
    window = np.stack([eeg[:, end - 3200:end] for end in ends])

    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        temp = Path(temp)
        source_input, official_output, historical_output = temp / "input.npz", temp / "official.npz", temp / "historical.npz"
        np.savez(source_input, window=window, eeg=eeg, ends=ends)
        results = {}
        for label, repo, output in (("official", args.official_root, official_output),
                                    ("historical", args.historical_root, historical_output)):
            child_cmd = [sys.executable, str(Path(__file__).resolve()), "--child", "--repo", str(repo),
                         "--input", str(source_input), "--checkpoint", str(args.checkpoint), "--output", str(output)]
            if args.cuda_autocast_fp16:
                child_cmd.append("--cuda-autocast-fp16")
            if args.project_context_extractor:
                child_cmd.append("--project-context-extractor")
            check = subprocess.run(child_cmd, check=False, capture_output=True, text=True)
            if check.returncode:
                raise RuntimeError(f"{label} LaBraM replay failed: {check.stderr[-1500:]}")
            # The child prints only safe aggregate evidence.
            with np.load(output, allow_pickle=False) as z:
                results[label] = {"features": z["features"].copy()}
            results[label]["source_revision"] = subprocess.check_output(
                ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
            results[label]["source_readme_sha256"] = digest(repo / "README.md")
            results[label]["model_source_sha256"] = digest(repo / "modeling_finetune.py")
            results[label]["loaded_state"] = json.loads(check.stdout) if check.stdout.strip().startswith("{") else None

        official = results["official"]["features"]
        historical = results["historical"]["features"]
        if official.shape != historical.shape or official.shape != historical_feature.shape:
            raise RuntimeError("Official, historical, and cached feature dimensions differ")
        delta = official.astype(np.float64) - historical.astype(np.float64)
        cached_delta = historical.astype(np.float64) - historical_feature.astype(np.float64)
        official_cached_delta = official.astype(np.float64) - historical_feature.astype(np.float64)
        cached_norm = float(np.linalg.norm(historical_feature.astype(np.float64)))
        imported_sources_equal = (results["official"]["loaded_state"]["imported_source_files"] ==
                                  results["historical"]["loaded_state"]["imported_source_files"])
        numeric_parity = np.allclose(official, historical, atol=ATOL, rtol=RTOL)
        state_parity = (results["official"]["loaded_state"]["state_sha256"] ==
                        results["historical"]["loaded_state"]["state_sha256"])
        adapters_disabled = all(not results[k]["loaded_state"]["adapter_active"] and
                                results[k]["loaded_state"]["lora_module_count"] == 0 for k in results)
        cached_parity = (bool(np.allclose(historical, historical_feature,
                                          atol=CACHE_ATOL, rtol=CACHE_RTOL))
                         if args.cuda_autocast_fp16 else None)
        overall_status, source_status, cache_status = classify_parity_status(
            numeric_parity and state_parity and adapters_disabled, cached_parity)
        metrics = {"status": overall_status, "source_parity_status": source_status,
                   "historical_cache_status": cache_status,
                   "source_tree_equivalence": "NO; historical fork adds adapter/LoRA support and utility changes",
                   "scan_count": 1, "sample_count": len(window), "input_shape": list(window.shape),
                   "feature_shape": list(official.shape), "input_preprocessing": "official release EEG, 26 fixed channels, µV, 200 Hz, contiguous 16-s pre-trigger window, divide by 100 in encoder",
                   "checkpoint_sha256": digest(args.checkpoint), "absolute_tolerance": ATOL,
                   "relative_tolerance": RTOL, "official_historical_max_abs": float(np.max(np.abs(delta))),
                   "official_historical_rmse": float(np.sqrt(np.mean(delta * delta))),
                   "historical_cached_max_abs": float(np.max(np.abs(cached_delta))),
                   "historical_cached_rmse": float(np.sqrt(np.mean(cached_delta * cached_delta))),
                   "historical_cached_relative_l2": float(np.linalg.norm(cached_delta) / max(cached_norm, 1e-12)),
                   "official_cached_max_abs": float(np.max(np.abs(official_cached_delta))),
                   "official_cached_rmse": float(np.sqrt(np.mean(official_cached_delta * official_cached_delta))),
                   "precision_mode": precision_mode, "cache_storage_dtype": stored_dtype,
                   "extraction_method": ("pilot.extract.embed_context ctx16" if args.project_context_extractor
                                         else "parity harness direct forward_features"),
                   "historical_extraction_batch_size": HISTORICAL_BATCH_SIZE,
                   "cache_comparison_tolerance": {"atol": CACHE_ATOL, "rtol": CACHE_RTOL},
                   "historical_cached_within_tolerance": cached_parity,
                   "historical_cached_comparison": ("same CUDA-autocast/FP16 path replayed" if args.cuda_autocast_fp16
                                                    else "CPU FP32 versus historical CUDA-autocast/FP16 remains incomparable"),
                   "runtime": {k: results["historical"]["loaded_state"][k]
                              for k in ("device", "torch_version", "cuda_runtime")},
                   "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                   "project_extractor_sha256": digest(PROJECT_ROOT / "pilot/extract.py"),
                   "state_fingerprints_equal": state_parity,
                   "default_adapter_disabled": adapters_disabled,
                   "imported_source_modules_equal": imported_sources_equal,
                   "imported_source_module_count": len(results["official"]["loaded_state"]["imported_source_files"]),
                   "source_revisions": {k: results[k]["source_revision"] for k in results},
                   "source_remotes": {"official": official_remote, "historical": historical_remote},
                   "readme_sha256_equal": results["official"]["source_readme_sha256"] == results["historical"]["source_readme_sha256"],
                   "model_source_sha256_equal": results["official"]["model_source_sha256"] == results["historical"]["model_source_sha256"],
                   "matched_loaded_tensor_counts": {k: results[k]["loaded_state"]["matched_tensors"] for k in results}}
        metrics["source_review_note"] = "Numerical parity is checked on the actual default feature path; source trees are not identical."
        args.output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        args.output.write_text(json.dumps(metrics, sort_keys=True, indent=2) + "\n")
        args.output.chmod(0o600)
        print(json.dumps({k: v for k, v in metrics.items() if k not in {"source_revisions"}}, sort_keys=True))
        if metrics["status"] != "PASS":
            raise RuntimeError("LaBraM source/weight/feature parity verification failed")


if __name__ == "__main__":
    if "--child" in sys.argv:
        child_args = sys.argv[sys.argv.index("--child") + 1:]
        print(json.dumps(_child(child_args), sort_keys=True))
    else:
        main()
