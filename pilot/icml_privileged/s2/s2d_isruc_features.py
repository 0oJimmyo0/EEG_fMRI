#!/usr/bin/env python3
"""Extract frozen CBraMod and conventional features from authorized ISRUC roles.

CBraMod is instantiated from the pinned official checkout and follows its
downstream README order: strict checkpoint load, then ``proj_out=Identity``.
Official sources: https://github.com/wjq-learning/CBraMod/tree/b9e961003214326972c567eff390e75b0287e32a
and https://github.com/wjq-learning/CBraMod/blob/b9e961003214326972c567eff390e75b0287e32a/README.md.
The representation pooling and cache scaling are project-specific linear-probe
choices, not the authors' full ISRUC downstream classifier.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import torch
from scipy.signal import welch
from sklearn.covariance import LedoitWolf
from torch import nn

from pilot.icml_privileged.s2.audit_isruc_cache import (
    EXPECTED_LABEL_SHAPE,
    EXPECTED_SEQ_SHAPE,
    EXPECTED_SPLIT_SHA256,
    build_allowlist,
)
from pilot.icml_privileged.s2.s2d_isruc_anomaly import _load_manifest, _sha
from pilot.icml_privileged.s2.verify_cbramod import (
    EXPECTED_CHECKPOINT_BYTES,
    EXPECTED_CHECKPOINT_SHA256,
    EXPECTED_REVISION,
    import_upstream_model,
    source_snapshot,
)
from pilot.icml_privileged.s2.s2c_acquisition import tree_bytes


BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "sigma": (12.0, 16.0),
    "beta": (16.0, 30.0),
}


class S2DFeatureError(RuntimeError):
    pass


def _state_hash(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(json.dumps(list(value.shape)).encode("ascii"))
        digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def pool_sleep_tokens(tokens: torch.Tensor) -> torch.Tensor:
    """Average channel × five native 1-s patch tokens in six ordered bins."""
    if tokens.ndim != 4 or tuple(tokens.shape[1:]) != (6, 30, 200):
        raise S2DFeatureError(f"expected [batch,6,30,200] official encoder tokens, got {tuple(tokens.shape)}")
    if not torch.isfinite(tokens).all():
        raise S2DFeatureError("nonfinite CBraMod token output")
    # Axes after reshape: batch, channel, temporal_bin, within_bin_patch, width.
    binned = tokens.reshape(tokens.shape[0], 6, 6, 5, 200).mean(dim=(1, 3))
    pooled = binned.reshape(tokens.shape[0], 1200)
    if not torch.isfinite(pooled).all() or pooled.shape[1] != 1200:
        raise S2DFeatureError("invalid six-bin CBraMod readout")
    return pooled


def epoch_to_cbramod_input(sequence_epoch: np.ndarray) -> np.ndarray:
    """Apply the official ISRUC ``seq/100`` cache convention exactly once."""
    value = np.asarray(sequence_epoch)
    if value.shape != (6, 6000) or value.dtype.hasobject or not np.issubdtype(value.dtype, np.number):
        raise S2DFeatureError("expected numeric [6,6000] cache epoch")
    if not np.isfinite(value).all():
        raise S2DFeatureError("nonfinite cache epoch")
    scaled = (value.astype(np.float32, copy=False) / np.float32(100.0)).reshape(6, 30, 200)
    if not np.isfinite(scaled).all():
        raise S2DFeatureError("invalid scaled CBraMod input")
    return scaled


def bandpower_features(epoch: np.ndarray) -> np.ndarray:
    """Return positional channel × band log-integrated Welch power (30 values)."""
    x = np.asarray(epoch, dtype=np.float64)
    if x.shape != (6, 30, 200) or not np.isfinite(x).all():
        raise S2DFeatureError("band-power input must be finite [6,30,200]")
    x = x.reshape(6, 6000)
    frequency, density = welch(x, fs=200.0, nperseg=1000, noverlap=500,
                               axis=-1, detrend="constant", scaling="density")
    values = []
    for low, high in BANDS.values():
        mask = (frequency >= low) & (frequency <= high)
        if int(mask.sum()) < 2:
            raise S2DFeatureError("Welch grid cannot resolve a frozen band")
        power = np.trapezoid(density[:, mask], frequency[mask], axis=-1)
        values.extend(np.log10(np.maximum(power, 1e-12)).tolist())
    result = np.asarray(values, dtype=np.float32)
    if result.shape != (30,) or not np.isfinite(result).all():
        raise S2DFeatureError("invalid band-power feature")
    return result


def covariance_features(epoch: np.ndarray) -> np.ndarray:
    """Return upper-triangle log-Euclidean Ledoit-Wolf covariance (21 values)."""
    x = np.asarray(epoch, dtype=np.float64)
    if x.shape != (6, 30, 200) or not np.isfinite(x).all():
        raise S2DFeatureError("covariance input must be finite [6,30,200]")
    covariance = LedoitWolf(assume_centered=False, store_precision=False).fit(x.reshape(6, 6000).T).covariance_
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    if not np.isfinite(eigenvalues).all() or np.any(eigenvalues <= 0):
        raise S2DFeatureError("Ledoit-Wolf covariance is not positive definite")
    log_cov = (eigenvectors * np.log(eigenvalues)) @ eigenvectors.T
    log_cov = (log_cov + log_cov.T) * 0.5
    result = log_cov[np.triu_indices(6)].astype(np.float32)
    if result.shape != (21,) or not np.isfinite(result).all():
        raise S2DFeatureError("invalid log-covariance feature")
    return result


def expected_cache_bytes(epoch_count: int) -> int:
    """Exact fixed-array payload before small JSON metadata files."""
    if epoch_count < 0:
        raise S2DFeatureError("negative epoch count")
    per_row = (2 * 1200 * 4) + (30 * 4) + (21 * 4) + 8 + (32 * 4)
    return epoch_count * per_row


def _load_model(repo: Path, checkpoint: Path, *, device: torch.device,
                pretrained: bool, seed: int) -> tuple[torch.nn.Module, str, dict[str, Any]]:
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if revision != EXPECTED_REVISION:
        raise S2DFeatureError("CBraMod source revision is not the pinned official revision")
    if checkpoint.stat().st_size != EXPECTED_CHECKPOINT_BYTES or _sha(checkpoint.read_bytes()) != EXPECTED_CHECKPOINT_SHA256:
        raise S2DFeatureError("CBraMod checkpoint size or SHA-256 mismatch")
    sources_before = source_snapshot(repo)
    model_type, import_origin = import_upstream_model(repo)
    torch.manual_seed(seed)
    model = model_type()
    details: dict[str, Any] = {"revision": revision, "import_origin": import_origin,
                               "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
                               "source_snapshot": sources_before}
    if pretrained:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        load_result = model.load_state_dict(state, strict=True)
        if load_result.missing_keys or load_result.unexpected_keys:
            raise S2DFeatureError("strict CBraMod checkpoint load reported key discrepancies")
        loaded = model.state_dict()
        if set(loaded) != set(state) or any(not torch.equal(loaded[k], state[k]) for k in state):
            raise S2DFeatureError("loaded CBraMod state differs from the official checkpoint")
        details.update({"strict_load": True, "loaded_tensors": len(state),
                        "loaded_elements": sum(t.numel() for t in state.values()),
                        "missing_keys": 0, "unexpected_keys": 0,
                        "checkpoint_state_sha256": _state_hash(loaded)})
    model.proj_out = nn.Identity()
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if not isinstance(model.proj_out, nn.Identity) or any(p.requires_grad for p in model.parameters()):
        raise S2DFeatureError("CBraMod downstream model is not identity-projection/frozen")
    details["loaded_model_state_sha256"] = _state_hash(model.state_dict())
    return model, import_origin, details


def _manifest_entries(manifest_bytes: bytes) -> dict[tuple[str, str, str], dict[str, Any]]:
    return _load_manifest(manifest_bytes)


def extract(*, split_path: Path, hash_manifest_path: Path, data_root: Path,
            anomaly_report_path: Path, repo: Path, checkpoint: Path,
            output_root: Path, config_path: Path, s2c_budget_root: Path,
            s2d_budget_root: Path, device_name: str,
            batch_size: int = 64) -> dict[str, Any]:
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes)
    if config.get("stage") != "ICML-S2D" or config.get("version") != "s2d-v1.1":
        raise S2DFeatureError("unexpected or unsealed S2D configuration")
    config_sha = _sha(config_bytes)
    split_bytes = split_path.read_bytes()
    allowlist = build_allowlist(split_bytes, EXPECTED_SPLIT_SHA256)
    n_total = sum(len(allowlist[r]) for r in ("train", "val")) * EXPECTED_LABEL_SHAPE[0]
    expected_bytes = expected_cache_bytes(n_total)
    current_bytes = tree_bytes(s2c_budget_root) + tree_bytes(s2d_budget_root)
    if current_bytes + expected_bytes > int(config["resources"]["total_new_local_bytes_cap"]):
        raise S2DFeatureError("planned ISRUC feature cache exceeds the cumulative 10 GiB storage cap")
    private_manifest_bytes = hash_manifest_path.read_bytes()
    manifest = _manifest_entries(private_manifest_bytes)
    anomaly_bytes = anomaly_report_path.read_bytes()
    anomaly = json.loads(anomaly_bytes)
    if anomaly.get("split_sha256") != _sha(split_bytes) or anomaly.get("private_s2c_hash_manifest_sha256") != _sha(private_manifest_bytes):
        raise S2DFeatureError("training anomaly report does not match current frozen cache identities")
    if anomaly.get("roles_read") != ["train"] or anomaly.get("validation_arrays_read") is not False or anomaly.get("locked_test_paths_constructed") is not False:
        raise S2DFeatureError("anomaly report is not an exact training-only report")
    if anomaly.get("anomaly_flag_counts"):
        raise S2DFeatureError("training-only anomaly flags require review before fitting")
    if device_name != "cuda:0" or not torch.cuda.is_available():
        raise S2DFeatureError("approved S2D feature extraction requires the authorized A6000 GPU")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    actual_device = torch.cuda.get_device_name(0)
    if "A6000" not in actual_device:
        raise S2DFeatureError(f"expected an A6000 allocation, received {actual_device}")
    if batch_size < 1 or batch_size > 128:
        raise S2DFeatureError("batch size must be in the preflight range 1..128")
    if output_root.exists() and any(output_root.iterdir()):
        raise S2DFeatureError("refusing to overwrite an existing S2D feature namespace")
    checkpoint_hash_before = _sha(checkpoint.read_bytes())
    sources_before = source_snapshot(repo)
    device = torch.device(device_name)
    pretrained, pretrained_origin, pretrained_details = _load_model(
        repo, checkpoint, device=device, pretrained=True, seed=int(config["isruc"]["random_encoder_seed"]))
    random_model, random_origin, random_details = _load_model(
        repo, checkpoint, device=device, pretrained=False, seed=int(config["isruc"]["random_encoder_seed"]))
    if pretrained_origin != random_origin:
        raise S2DFeatureError("pretrained and random arms imported different model source files")
    if pretrained_details["loaded_model_state_sha256"] == random_details["loaded_model_state_sha256"]:
        raise S2DFeatureError("random control unexpectedly has the pretrained state fingerprint")

    output_root.mkdir(parents=True, exist_ok=True)
    role_details: dict[str, Any] = {}
    repeated_models: set[str] = set()
    for role in ("train", "val"):
        entries = allowlist[role]
        n = len(entries) * EXPECTED_LABEL_SHAPE[0]
        role_dir = output_root / role
        role_dir.mkdir()
        tokens_pre = np.lib.format.open_memmap(role_dir / "cbramod_pretrained.npy", mode="w+", dtype=np.float32, shape=(n, 1200))
        tokens_rand = np.lib.format.open_memmap(role_dir / "cbramod_random.npy", mode="w+", dtype=np.float32, shape=(n, 1200))
        band = np.lib.format.open_memmap(role_dir / "bandpower.npy", mode="w+", dtype=np.float32, shape=(n, 30))
        cov = np.lib.format.open_memmap(role_dir / "covariance_logeuclidean.npy", mode="w+", dtype=np.float32, shape=(n, 21))
        labels_out = np.lib.format.open_memmap(role_dir / "labels.npy", mode="w+", dtype=np.int64, shape=(n,))
        participants_out = np.lib.format.open_memmap(role_dir / "participants.npy", mode="w+", dtype="<U32", shape=(n,))
        input_rows = []
        cursor = 0
        batch_x: list[np.ndarray] = []
        batch_indices: list[int] = []

        def infer_batch() -> None:
            nonlocal repeated_models
            if not batch_x:
                return
            x = torch.from_numpy(np.stack(batch_x)).to(device=device, dtype=torch.float32)
            with torch.no_grad():
                pre_out = pretrained(x)
                rand_out = random_model(x)
                if pre_out.shape != (len(batch_x), 6, 30, 200) or rand_out.shape != pre_out.shape:
                    raise S2DFeatureError("unexpected official CBraMod output axes")
                if not torch.isfinite(pre_out).all() or not torch.isfinite(rand_out).all():
                    raise S2DFeatureError("nonfinite CBraMod feature output")
                if "pretrained" not in repeated_models:
                    repeat_pre = pretrained(x[:1])
                    if not torch.allclose(pre_out[:1], repeat_pre, atol=1e-6, rtol=1e-5):
                        raise S2DFeatureError("pretrained CBraMod repeated inference exceeded frozen tolerance")
                    repeated_models.add("pretrained")
                if "random" not in repeated_models:
                    repeat_rand = random_model(x[:1])
                    if not torch.allclose(rand_out[:1], repeat_rand, atol=1e-6, rtol=1e-5):
                        raise S2DFeatureError("random CBraMod repeated inference exceeded frozen tolerance")
                    repeated_models.add("random")
                pre = pool_sleep_tokens(pre_out).cpu().numpy()
                rnd = pool_sleep_tokens(rand_out).cpu().numpy()
            idx = np.asarray(batch_indices, dtype=np.int64)
            tokens_pre[idx] = pre
            tokens_rand[idx] = rnd
            batch_x.clear()
            batch_indices.clear()

        for rel in entries:
            clean = PurePosixPath(rel)
            seq_path = data_root / "seq" / clean
            label_path = data_root / "labels" / clean
            if len(clean.parts) != 2 or clean.is_absolute() or ".." in clean.parts:
                raise S2DFeatureError("unsafe path in frozen ISRUC role manifest")
            for kind, path in (("sequence", seq_path), ("label", label_path)):
                row = manifest.get((role, kind, rel))
                if row is None:
                    raise S2DFeatureError("train/validation cache file missing from S2C identity manifest")
                raw = path.read_bytes()
                if len(raw) != row.get("size") or _sha(raw) != row.get("sha256"):
                    raise S2DFeatureError("ISRUC cache identity changed since S2C QA")
                if kind == "sequence":
                    seq = np.load(io.BytesIO(raw), allow_pickle=False)
                    input_rows.append({"role": role, "relative_path": rel, "bytes": len(raw), "sha256": _sha(raw)})
                else:
                    y = np.load(io.BytesIO(raw), allow_pickle=False)
                    if y.shape != EXPECTED_LABEL_SHAPE or y.dtype.hasobject or not np.issubdtype(y.dtype, np.number):
                        raise S2DFeatureError("invalid ISRUC labels")
                    rounded = np.rint(y)
                    if not np.array_equal(y, rounded) or not set(map(int, rounded)) <= set(range(5)):
                        raise S2DFeatureError("invalid ISRUC label values")
                    y = rounded.astype(np.int64)
            if seq.shape != EXPECTED_SEQ_SHAPE or seq.dtype.hasobject or not np.issubdtype(seq.dtype, np.number) or not np.isfinite(seq).all():
                raise S2DFeatureError("invalid ISRUC sequence values")
            if len(y) != len(seq):
                raise S2DFeatureError("sequence/label epochs do not align")
            participant = clean.parts[0]
            lo = cursor
            for i, (epoch, label) in enumerate(zip(seq, y)):
                converted = epoch_to_cbramod_input(epoch)
                row_index = cursor + i
                band[row_index] = bandpower_features(converted)
                cov[row_index] = covariance_features(converted)
                labels_out[row_index] = int(label)
                participants_out[row_index] = participant
                batch_x.append(converted)
                batch_indices.append(row_index)
                if len(batch_x) >= batch_size:
                    infer_batch()
            cursor += len(y)
            if cursor - lo != len(y):
                raise S2DFeatureError("epoch offset accounting mismatch")
        infer_batch()
        if cursor != n:
            raise S2DFeatureError("cache row count differs from the frozen allowlist")
        for array in (tokens_pre, tokens_rand, band, cov, labels_out, participants_out):
            array.flush()
        role_details[role] = {
            "participant_count": len({PurePosixPath(x).parts[0] for x in entries}),
            "container_count": len(entries), "epoch_count": n,
            "feature_shapes": {"cbramod_pretrained": [n, 1200], "cbramod_random": [n, 1200],
                               "bandpower": [n, 30], "covariance": [n, 21]},
            "private_input_hash_rows": input_rows,
            "feature_files": {p.name: {"bytes": p.stat().st_size, "sha256": _sha(p.read_bytes())}
                              for p in role_dir.glob("*.npy")},
            "label_counts": {str(k): int(np.sum(labels_out == k)) for k in range(5)},
        }
        del tokens_pre, tokens_rand, band, cov, labels_out, participants_out

    sources_after = source_snapshot(repo)
    checkpoint_hash_after = _sha(checkpoint.read_bytes())
    if sources_before != sources_after or checkpoint_hash_before != checkpoint_hash_after:
        raise S2DFeatureError("official CBraMod source or checkpoint changed during extraction")
    if tree_bytes(s2c_budget_root) + tree_bytes(s2d_budget_root) > int(config["resources"]["total_new_local_bytes_cap"]):
        raise S2DFeatureError("actual ISRUC feature cache exceeded the cumulative 10 GiB storage cap")
    result = {
        "stage": "S2D_ISRUC_FROZEN_FEATURE_EXTRACTION",
        "config_sha256": config_sha, "split_sha256": _sha(split_bytes),
        "private_s2c_hash_manifest_sha256": _sha(private_manifest_bytes),
        "private_anomaly_report_sha256": _sha(anomaly_bytes),
        "source_revision": EXPECTED_REVISION, "source_snapshot_sha256": sources_after,
        "checkpoint_bytes": checkpoint.stat().st_size, "checkpoint_sha256": checkpoint_hash_after,
        "device_name": actual_device, "batch_size": batch_size,
        "pretrained_model": pretrained_details, "random_model": random_details,
        "readout": "six ordered five-second bins; mean across six positional channels and five temporal patches in each bin; flatten six x 200",
        "scale": "historical ISRUC cache seq/100 exactly once; physical units unresolved",
        "roles": role_details, "locked_test_paths_constructed": False,
        "cross_modal_metrics": False,
    }
    private_manifest = output_root / "feature-extraction.private.json"
    private_manifest.write_text(json.dumps(result, indent=2) + "\n")
    safe = {k: v for k, v in result.items() if k != "roles"}
    safe["roles"] = {r: {k: v for k, v in d.items() if k != "private_input_hash_rows"}
                     for r, d in role_details.items()}
    safe["private_manifest_sha256"] = _sha(private_manifest.read_bytes())
    return safe


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--hash-manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--anomaly-report", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--s2c-budget-root", type=Path, required=True)
    parser.add_argument("--s2d-budget-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    print(json.dumps(extract(split_path=args.split, hash_manifest_path=args.hash_manifest,
                             data_root=args.data_root, anomaly_report_path=args.anomaly_report,
                             repo=args.repo, checkpoint=args.checkpoint, output_root=args.output_root,
                             config_path=args.config, s2c_budget_root=args.s2c_budget_root,
                             s2d_budget_root=args.s2d_budget_root,
                             device_name=args.device, batch_size=args.batch_size), indent=2))


if __name__ == "__main__":
    main()
