#!/usr/bin/env python3
"""Stream official frozen CBraMod ISRUC features from authorized train/val cache."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pilot.icml_privileged.s2.audit_isruc_cache import (
    EXPECTED_SEQ_SHAPE, EXPECTED_LABEL_SHAPE, build_allowlist,
)
from pilot.icml_privileged.s2.verify_cbramod import (
    EXPECTED_CHECKPOINT_BYTES, EXPECTED_CHECKPOINT_SHA256, EXPECTED_REVISION,
    import_upstream_model, sha256, source_snapshot,
)


def pooled_tokens(tokens: torch.Tensor) -> torch.Tensor:
    if tokens.ndim != 4 or tuple(tokens.shape[1:]) != (6, 30, 200):
        raise RuntimeError(f"expected native ISRUC tokens [B,6,30,200], got {tuple(tokens.shape)}")
    # Six ordered 5-second bins; average six positional channels and five 1-s patches.
    result = tokens.reshape(tokens.shape[0], 6, 6, 5, 200).mean(dim=(1, 3)).reshape(tokens.shape[0], 1200)
    if not torch.isfinite(result).all():
        raise RuntimeError("nonfinite pooled CBraMod features")
    return result


def compare_native_forward(model: nn.Module, inputs: torch.Tensor,
                          atol: float = 1e-6, rtol: float = 1e-5) -> float:
    """Compare production forward to its unchanged upstream token operations."""
    with torch.no_grad():
        actual = model(inputs)
        reference = model.encoder(model.patch_embedding(inputs))
    if actual.shape != reference.shape or not torch.isfinite(actual).all() or not torch.isfinite(reference).all():
        raise RuntimeError("native and direct encoder outputs have invalid shape or values")
    max_abs = float((actual - reference).abs().max().item())
    if not torch.allclose(actual, reference, rtol=rtol, atol=atol):
        raise RuntimeError(f"native forward parity failed: max_abs={max_abs:.9g}, atol={atol}, rtol={rtol}")
    return max_abs


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def output_manifest_path(output_root: Path, scope: str) -> Path:
    if scope not in {"profile", "train-validation"}:
        raise ValueError("unsupported extraction scope")
    filename = "profile-result.private.json" if scope == "profile" else "extraction-manifest.private.json"
    return output_root / filename


def extraction_status(scope: str, parity_max_abs: float | None) -> str:
    if scope not in {"profile", "train-validation"}:
        raise ValueError("unsupported extraction scope")
    if parity_max_abs is None:
        raise RuntimeError("extraction receipt requires an actual-input parity check")
    if scope == "profile":
        return "PROFILE_ONLY"
    return "FEATURES_COMPLETE"


def _state_fingerprint(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        val = tensor.detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str(val.dtype).encode())
        digest.update(json.dumps(list(val.shape)).encode())
        digest.update(val.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _read_cache_array(path: Path, entry: dict, expected_shape: tuple[int, ...]) -> np.ndarray:
    raw = path.read_bytes()
    if len(raw) != entry["size"] or _sha(raw) != entry["sha256"]:
        raise RuntimeError(f"cache file no longer matches the sealed S2C manifest: {path.name}")
    arr = np.load(io.BytesIO(raw), allow_pickle=False)
    if arr.shape != expected_shape or arr.dtype.hasobject or not np.issubdtype(arr.dtype, np.number):
        raise RuntimeError(f"invalid authorized cache array: {path.name}")
    if not np.isfinite(arr).all():
        raise RuntimeError(f"nonfinite authorized cache array: {path.name}")
    return arr


def _models(repo: Path, checkpoint: Path, devices: tuple[torch.device, torch.device], seed: int):
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if revision != EXPECTED_REVISION:
        raise RuntimeError(f"CBraMod source revision mismatch: {revision}")
    before_sources = source_snapshot(repo)
    cp_hash = sha256(checkpoint)
    if checkpoint.stat().st_size != EXPECTED_CHECKPOINT_BYTES or cp_hash != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError("official CBraMod checkpoint size or SHA-256 mismatch")
    model_type, origin = import_upstream_model(repo)

    pretrained = model_type().to(devices[0])
    raw_state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    loaded = pretrained.load_state_dict(raw_state, strict=True)
    if loaded.missing_keys or loaded.unexpected_keys:
        raise RuntimeError("strict pretrained checkpoint load reported missing/unexpected tensors")
    pretrained_state = pretrained.state_dict()
    if set(pretrained_state) != set(raw_state):
        raise RuntimeError("model and checkpoint parameter-name sets differ")
    for name, value in raw_state.items():
        if not torch.equal(pretrained_state[name].detach().cpu(), value):
            raise RuntimeError(f"production pretrained tensor differs from checkpoint: {name}")

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    random = model_type().to(devices[1])
    if type(random.proj_out) is not nn.Sequential:
        raise RuntimeError("random encoder does not have the official pre-replacement projection")
    random_state = random.state_dict()
    if set(random_state) != set(pretrained_state):
        raise RuntimeError("random/pretrained model parameter names differ")
    random_encoder = {k: v for k, v in random_state.items() if not k.startswith("proj_out.")}
    pretrained_encoder = {k: v for k, v in pretrained_state.items() if not k.startswith("proj_out.")}
    random_hash = _state_fingerprint(random_encoder)
    pretrained_hash = _state_fingerprint(pretrained_encoder)
    if random_hash == pretrained_hash:
        raise RuntimeError("random encoder unexpectedly matches the pretrained encoder")

    for model in (pretrained, random):
        model.proj_out = nn.Identity()
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    return (pretrained, random), {
        "revision": revision, "import_origin": origin, "checkpoint_sha256": cp_hash,
        "checkpoint_bytes": checkpoint.stat().st_size,
        "strict_load": True, "loaded_tensor_count": len(raw_state),
        "loaded_element_count": sum(v.numel() for v in raw_state.values()),
        "all_pretrained_values_equal_checkpoint": True,
        "pretrained_encoder_fingerprint": pretrained_hash,
        "random_encoder_fingerprint": random_hash, "random_seed": seed,
        "source_snapshot_before": before_sources,
    }


def run(args) -> dict:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        raise RuntimeError("S2D extraction requires exactly two allocated GPUs")
    devices = (torch.device("cuda:0"), torch.device("cuda:1"))
    gpu_names = [torch.cuda.get_device_name(d) for d in devices]
    if any("A6000" not in name for name in gpu_names):
        raise RuntimeError(f"only A6000 GPUs are authorized, got {gpu_names}")
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    repo = args.repo.resolve()
    checkpoint = args.checkpoint.resolve()
    split_bytes = args.split.read_bytes()
    if hashlib.sha256(split_bytes).hexdigest() != args.expected_split_sha256:
        raise RuntimeError("frozen ISRUC split hash mismatch")
    allowlist = build_allowlist(split_bytes)
    hash_manifest_bytes = args.hash_manifest.read_bytes()
    rows = json.loads(hash_manifest_bytes)
    cache_hashes = {(r["role"], r["kind"], r["relative_path"]): r for r in rows}
    groups = {role: sorted(allowlist[role]) for role in ("train", "val")}
    if args.scope == "profile":
        if args.max_batches < 1:
            raise RuntimeError("profile scope needs a positive --max-batches")
        needed_sequences = math.ceil(args.max_batches * args.batch_size / EXPECTED_LABEL_SHAPE[0])
        groups = {"train": groups["train"][:needed_sequences]}
    models, model_record = _models(repo, checkpoint, devices, args.random_seed)
    model_hashes = [_state_fingerprint(m.state_dict()) for m in models]
    started = time.monotonic()
    batch_x: list[np.ndarray] = []
    batch_y: list[int] = []
    batch_groups: list[int] = []
    completed_batches = 0
    total_windows = 0
    parity_max_abs = None
    outputs: dict[str, dict[str, Path]] = {}
    participant_index = {p: i for i, p in enumerate(sorted({
        Path(rel).parts[0] for role in ("train", "val") for rel in allowlist[role]
    }))}

    def flush(role: str, feature_maps, label_map, group_map, cursor: int) -> int:
        nonlocal completed_batches, total_windows, parity_max_abs
        if not batch_x:
            return cursor
        array = np.stack(batch_x).astype(np.float32, copy=False)
        x = torch.from_numpy(array)
        with torch.no_grad():
            tokens0 = models[0](x.to(devices[0], non_blocking=False))
            tokens1 = models[1](x.to(devices[1], non_blocking=False))
            p0 = pooled_tokens(tokens0).cpu().numpy()
            p1 = pooled_tokens(tokens1).cpu().numpy()
        if completed_batches == 0:
            parity_max_abs = compare_native_forward(models[0], x[:1].to(devices[0]))
            if p0.shape[1] != 1200 or p1.shape[1] != 1200:
                raise RuntimeError("native ISRUC token pooling did not produce 1200 features")
        if args.scope == "train-validation":
            stop = cursor + len(array)
            feature_maps["pretrained"][cursor:stop] = p0
            feature_maps["random"][cursor:stop] = p1
            label_map[cursor:stop] = np.asarray(batch_y, dtype=np.int64)
            group_map[cursor:stop] = np.asarray(batch_groups, dtype=np.int16)
            cursor = stop
        completed_batches += 1
        total_windows += len(array)
        batch_x.clear(); batch_y.clear(); batch_groups.clear()
        return cursor

    for role, relatives in groups.items():
        seq_count = len(relatives)
        window_count = seq_count * EXPECTED_LABEL_SHAPE[0]
        cursor = 0
        feature_maps = label_map = group_map = None
        if args.scope == "train-validation":
            role_dir = args.output_root / role
            role_dir.mkdir(parents=True, exist_ok=True)
            names = {"pretrained": f"{role}.pretrained.1200.npy", "random": f"{role}.random.1200.npy"}
            if any((role_dir / name).exists() for name in names.values()):
                raise RuntimeError("refusing to overwrite an existing feature artifact")
            feature_maps = {kind: np.lib.format.open_memmap(role_dir / name, mode="w+",
                                                            dtype=np.float32, shape=(window_count, 1200))
                            for kind, name in names.items()}
            label_path = role_dir / f"{role}.labels.npy"
            group_path = role_dir / f"{role}.groups.npy"
            label_map = np.lib.format.open_memmap(label_path, mode="w+", dtype=np.int64, shape=(window_count,))
            group_map = np.lib.format.open_memmap(group_path, mode="w+", dtype=np.int16, shape=(window_count,))
            outputs[role] = {**{k: role_dir / v for k, v in names.items()},
                             "labels": label_path, "groups": group_path}
        for rel in relatives:
            participant = Path(rel).parts[0]
            seq_entry = cache_hashes.get((role, "sequence", rel))
            lab_entry = cache_hashes.get((role, "label", rel))
            if not seq_entry or not lab_entry:
                raise RuntimeError("authorized sequence or label has no S2C hash-manifest entry")
            seq = _read_cache_array(args.data_root / "seq" / rel, seq_entry, EXPECTED_SEQ_SHAPE)
            labels = _read_cache_array(args.data_root / "labels" / rel, lab_entry, EXPECTED_LABEL_SHAPE)
            if not np.array_equal(labels, np.rint(labels)) or not set(np.unique(labels).astype(int)) <= set(range(5)):
                raise RuntimeError("invalid ISRUC label IDs during production extraction")
            eeg = (seq.astype(np.float32, copy=False) / np.float32(100.0)).reshape(20, 6, 30, 200)
            for window, label in zip(eeg, labels):
                batch_x.append(window)
                batch_y.append(int(label))
                batch_groups.append(participant_index[participant])
                if len(batch_x) == args.batch_size:
                    cursor = flush(role, feature_maps, label_map, group_map, cursor)
                    if args.scope == "profile" and completed_batches >= args.max_batches:
                        break
            if args.scope == "profile" and completed_batches >= args.max_batches:
                break
        if batch_x and (args.scope != "profile" or completed_batches < args.max_batches):
            cursor = flush(role, feature_maps, label_map, group_map, cursor)
        if args.scope == "train-validation":
            cursor = flush(role, feature_maps, label_map, group_map, cursor)
            if cursor != window_count:
                raise RuntimeError(f"feature output count mismatch for {role}: {cursor} != {window_count}")
            for value in list(feature_maps.values()) + [label_map, group_map]:
                value.flush()
            del feature_maps, label_map, group_map
        if args.scope == "profile":
            break

    elapsed = time.monotonic() - started
    status = extraction_status(args.scope, parity_max_abs)
    if args.scope == "profile":
        record = {"status": status, "windows": total_windows, "batches": completed_batches,
                  "seconds": elapsed, "windows_per_second": total_windows / elapsed,
                  "allocated_gpu_names": gpu_names, "scope": "first sorted training container only"}
    else:
        output_hashes = {
            role: {key: {"path": str(path), "bytes": path.stat().st_size,
                         "sha256": sha256(path)} for key, path in files.items()}
            for role, files in outputs.items()
        }
        record = {"status": status, "windows": total_windows, "seconds": elapsed,
                  "windows_per_second": total_windows / elapsed, "allocated_gpu_names": gpu_names,
                  "role_outputs": output_hashes,
                  "role_windows": {role: len(paths) * EXPECTED_LABEL_SHAPE[0]
                                   for role, paths in groups.items()},
                  "participant_index_private": participant_index,
                  "locked_test_files_opened": False, "locked_test_paths_constructed": False}
    model_record["source_snapshot_after"] = source_snapshot(repo)
    model_record["model_state_fingerprints_after"] = [_state_fingerprint(m.state_dict()) for m in models]
    model_record["checkpoint_sha256_after"] = sha256(checkpoint)
    if model_record["source_snapshot_before"] != model_record["source_snapshot_after"]:
        raise RuntimeError("official CBraMod source changed during feature extraction")
    if model_record["model_state_fingerprints_after"] != model_hashes:
        raise RuntimeError("frozen encoder parameters changed during feature extraction")
    if model_record["checkpoint_sha256_after"] != model_record["checkpoint_sha256"]:
        raise RuntimeError("checkpoint changed during feature extraction")
    record.update({"model": model_record, "split_sha256": args.expected_split_sha256,
                   "cache_hash_manifest_sha256": _sha(hash_manifest_bytes),
                   "feature_script_sha256": sha256(Path(__file__)),
                   "actual_input_forward_parity": {
                       "max_abs_difference": parity_max_abs,
                       "atol": 1e-6, "rtol": 1e-5,
                   },
                   "input_scaling": "official seq/100 exactly once",
                   "native_pooling": "six consecutive 5-token 1-second patches per 5-second bin; average channel and patch axes; concatenate 6x200",
                   "config_sha256": sha256(args.config), "scope": args.scope})
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--hash-manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--scope", choices=("profile", "train-validation"), required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-batches", type=int, default=8)
    parser.add_argument("--random-seed", type=int, default=20261214)
    parser.add_argument("--expected-split-sha256", required=True)
    args = parser.parse_args()
    if args.batch_size < 1 or args.batch_size > 64:
        raise SystemExit("batch size must be within the predeclared 1..64 range")
    result = run(args)
    if args.scope == "profile":
        args.output_root.mkdir(parents=True, exist_ok=True)
        manifest = output_manifest_path(args.output_root, args.scope)
        if manifest.exists():
            raise SystemExit("refusing to overwrite an existing profile receipt")
        manifest.write_text(json.dumps(result, indent=2) + "\n")
    else:
        args.output_root.mkdir(parents=True, exist_ok=True)
        manifest = output_manifest_path(args.output_root, args.scope)
        if manifest.exists():
            raise SystemExit("refusing to overwrite an existing extraction manifest")
        manifest.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
