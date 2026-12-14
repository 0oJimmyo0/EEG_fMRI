"""Receipt-gated single-batch frozen CBraMod smoke; no fitting or metrics."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))

from acmmm.qa.cbramod_input import EXPECTED_CHECKPOINT_SHA256, verify_checkpoint_identity


EXPECTED_SOURCE_REVISION = "b9e961003214326972c567eff390e75b0287e32a"
EXPECTED_OUTPUT_SHAPE = (1, 19, 30, 200)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def state_digest(state: dict[str, object]) -> str:
    import torch

    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def atomic_private_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n")
    os.chmod(temporary, 0o600)
    temporary.replace(path)
    os.chmod(path, 0o600)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--official-source", required=True, type=Path)
    parser.add_argument("--expected-revision", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    receipt = json.loads(args.receipt.read_text())
    if receipt.get("schema") != "acmmm-mm2b-execution-receipt-v1" or receipt.get("status") != "INFERENCE_READY":
        raise RuntimeError("fresh MM-2B inference receipt is missing or not ready")
    if receipt.get("command_argv") != sys.argv:
        raise RuntimeError("actual command differs from the receipt-bound command")
    if str(args.output.resolve()) != receipt.get("output_namespace"):
        raise RuntimeError("output namespace differs from the receipt-bound location")
    if str(args.device) != "cuda:0":
        raise RuntimeError("the approved smoke is restricted to cuda:0")
    if args.expected_revision != EXPECTED_SOURCE_REVISION:
        raise RuntimeError("CBraMod source revision is not the approved revision")
    if not args.official_source.is_dir():
        raise RuntimeError("pinned official CBraMod source checkout is unavailable")

    repo = REPOSITORY_ROOT
    import subprocess
    actual_repo_revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo, text=True
    ).strip()
    if actual_repo_revision != receipt.get("repository_revision"):
        raise RuntimeError("repository revision differs from the fresh receipt")
    if sha256_file(Path(__file__).resolve()) != receipt.get("runner_sha256"):
        raise RuntimeError("smoke runner differs from the fresh receipt")
    official_revision = subprocess.check_output(
        ["git", "-C", str(args.official_source), "rev-parse", "HEAD"], text=True
    ).strip()
    if official_revision != EXPECTED_SOURCE_REVISION:
        raise RuntimeError("official CBraMod checkout revision mismatch")
    tracked_changes = subprocess.run(
        ["git", "-C", str(args.official_source), "diff", "--quiet", "HEAD", "--"],
        check=False,
    )
    if tracked_changes.returncode != 0:
        raise RuntimeError("official CBraMod source checkout has tracked modifications")
    source_files = {
        "README.md": args.official_source / "README.md",
        "models/cbramod.py": args.official_source / "models/cbramod.py",
        "preprocessing/preprocessing_tueg_for_pretraining.py": (
            args.official_source / "preprocessing/preprocessing_tueg_for_pretraining.py"
        ),
    }
    for relative, path in source_files.items():
        expected_hash = receipt.get("official_source_file_sha256", {}).get(relative)
        if not expected_hash or sha256_file(path) != expected_hash:
            raise RuntimeError("official CBraMod source file hash differs from the receipt")

    checkpoint_sha = verify_checkpoint_identity(str(args.checkpoint))
    if checkpoint_sha != receipt.get("checkpoint_sha256"):
        raise RuntimeError("checkpoint identity differs from the fresh receipt")
    input_sha = sha256_file(args.input)
    if input_sha != receipt.get("input_sha256"):
        raise RuntimeError("prepared input identity differs from the fresh receipt")
    if str(args.checkpoint.resolve()) != receipt.get("checkpoint_path"):
        raise RuntimeError("checkpoint path differs from the receipt")
    if str(args.input.resolve()) != receipt.get("input_path"):
        raise RuntimeError("input path differs from the receipt")

    values = np.load(args.input, allow_pickle=False)
    if values.shape != (19, 30, 200) or not np.isfinite(values).all():
        raise ValueError("prepared tensor violates the approved [19,30,200] input contract")
    if values.dtype != np.float32:
        raise ValueError("prepared tensor dtype is not float32")

    # Import the model only from the pristine pinned official checkout.
    sys.path.insert(0, str(args.official_source.resolve()))
    from models.cbramod import CBraMod

    imported_file = Path(sys.modules["models.cbramod"].__file__).resolve()
    expected_file = (args.official_source / "models/cbramod.py").resolve()
    if imported_file != expected_file:
        raise RuntimeError("CBraMod import resolved outside the pinned official source")

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable on the allocated execution host")
    if "A6000" not in torch.cuda.get_device_name(0).upper():
        raise RuntimeError("allocated GPU is not an NVIDIA A6000")

    # PyTorch weights_only=True prevents arbitrary object reconstruction.
    loaded = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(loaded, dict) or not all(torch.is_tensor(v) for v in loaded.values()):
        raise ValueError("checkpoint is not a plain tensor state dictionary")
    model = CBraMod(in_dim=200, out_dim=200, d_model=200,
                    dim_feedforward=800, seq_len=30, n_layer=12, nhead=8)
    expected_state = model.state_dict()
    if set(loaded) != set(expected_state):
        raise ValueError("checkpoint parameter names differ from the official model")
    for name, expected in expected_state.items():
        if tuple(loaded[name].shape) != tuple(expected.shape):
            raise ValueError("checkpoint tensor shape differs from the official model")
    model.load_state_dict(loaded, strict=True)
    actual_state = model.state_dict()
    for name, expected in actual_state.items():
        if not torch.equal(expected.cpu(), loaded[name].cpu()):
            raise ValueError("loaded model tensor differs from the approved checkpoint")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("frozen inference setup failed")

    input_tensor = torch.from_numpy(values[None, ...]).to(device=args.device)
    model = model.to(args.device)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(0)
    start = time.perf_counter()
    with torch.inference_mode():
        first = model(input_tensor)
        torch.cuda.synchronize()
        second = model(input_tensor)
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    if tuple(first.shape) != EXPECTED_OUTPUT_SHAPE or tuple(second.shape) != EXPECTED_OUTPUT_SHAPE:
        raise ValueError("official CBraMod output axes differ from the verified contract")
    if not bool(torch.isfinite(first).all()) or not bool(torch.isfinite(second).all()):
        raise ValueError("CBraMod output contains nonfinite values")
    max_repeat_difference = float(torch.max(torch.abs(first - second)).item())
    repeat_pass = bool(torch.allclose(first, second, rtol=1e-5, atol=1e-6))
    if not repeat_pass:
        raise ValueError("repeated frozen inference exceeds prespecified tolerance")
    variance = float(torch.var(first.float(), unbiased=False).item())
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("CBraMod output has zero or invalid representation variance")
    output_bytes = first.detach().cpu().contiguous().numpy().tobytes()
    peak_memory = int(torch.cuda.max_memory_allocated(0))
    if elapsed > 0.25 * 3600:
        raise RuntimeError("CBraMod smoke exceeded its approved aggregate GPU-hour cap")

    result = {
        "schema": "acmmm-mm2b-cbramod-smoke-result-v1",
        "status": "TECHNICAL_PASS",
        "repository_revision": actual_repo_revision,
        "official_source_revision": official_revision,
        "official_import_path_verified": True,
        "checkpoint_sha256": checkpoint_sha,
        "loaded_state_strict": True,
        "loaded_state_matches_checkpoint_tensorwise": True,
        "loaded_state_sha256": state_digest(actual_state),
        "input_sha256": input_sha,
        "input_shape_b_c_s_t": list(EXPECTED_OUTPUT_SHAPE),
        "output_shape_b_c_s_d": list(first.shape),
        "output_all_finite": True,
        "output_population_variance": variance,
        "repeat_tolerance": {"rtol": 1e-5, "atol": 1e-6},
        "repeat_max_abs_difference": max_repeat_difference,
        "repeat_pass": repeat_pass,
        "output_sha256": hashlib.sha256(output_bytes).hexdigest(),
        "device": torch.cuda.get_device_name(0),
        "peak_allocated_gpu_bytes": peak_memory,
        "elapsed_seconds_two_forwards": elapsed,
        "aggregate_gpu_hours": elapsed / 3600,
        "training": False,
        "cross_modal_calculation": False,
    }
    atomic_private_json(args.output, result)
    print(json.dumps({k: result[k] for k in (
        "status", "output_shape_b_c_s_d", "output_all_finite",
        "output_population_variance", "repeat_max_abs_difference",
        "device", "peak_allocated_gpu_bytes", "elapsed_seconds_two_forwards",
        "aggregate_gpu_hours",
    )}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
