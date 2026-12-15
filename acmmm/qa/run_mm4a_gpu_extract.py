"""Batch-one frozen CBraMod (encoder vs proj_out) and SwiFT extraction for MM-4A Diagnostics B & C."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from acmmm.qa.cbramod_input import EXPECTED_CHECKPOINT_SHA256, verify_checkpoint_identity
from acmmm.qa.mm3a_readouts import pool_cbramod_tokens, pool_swift_tokens
from acmmm.qa.mm4a_ds002725 import extract_cbramod_both_readouts


ROLES = ("sub-01", "sub-02", "sub-04")
SEED = 20261215
EXPECTED_CB_SOURCE = "b9e961003214326972c567eff390e75b0287e32a"
EXPECTED_SWIFT_SOURCE = "0b07cb156d77a7de33078c8f6fe3ddffa7b5ae9c"
EXPECTED_SWIFT_SHA256 = "5922c84b31b4e59de1c26ed4839689234ce401216f5a2a4fbbf6a4d5940cce3e"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _state_digest(state: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for name in sorted(state):
        t = state[name].detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def _freeze(model: nn.Module, device: torch.device) -> nn.Module:
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("model failed freeze check")
    return model.to(device)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eeg-cache", required=True, type=Path)
    parser.add_argument("--derived-root", required=True, type=Path)
    parser.add_argument("--cb-source", required=True, type=Path)
    parser.add_argument("--cb-checkpoint", required=True, type=Path)
    parser.add_argument("--swift-source", required=True, type=Path)
    parser.add_argument("--swift-pydeps", required=True, type=Path)
    parser.add_argument("--swift-official-deps", required=True, type=Path)
    parser.add_argument("--swift-checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--receipt-output", required=True, type=Path)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for MM-4A GPU extraction")
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    if "A6000" not in gpu_name.upper():
        raise RuntimeError(f"Expected A6000 GPU, got {gpu_name}")

    t_all = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(0)

    # 1. Verify pinned CBraMod source & checkpoint
    cb_head = subprocess.check_output(["git", "-C", str(args.cb_source), "rev-parse", "HEAD"], text=True).strip()
    if cb_head != EXPECTED_CB_SOURCE:
        raise RuntimeError(f"CBraMod source revision mismatch: {cb_head}")
    verify_checkpoint_identity(str(args.cb_checkpoint), EXPECTED_CHECKPOINT_SHA256)

    sys.path.insert(0, str(args.cb_source.resolve()))
    from models.cbramod import CBraMod

    cb_kwargs = dict(in_dim=200, out_dim=200, d_model=200, dim_feedforward=800, seq_len=30, n_layer=12, nhead=8)
    cb_state = torch.load(args.cb_checkpoint, map_location="cpu", weights_only=True)
    pretrained_cb = CBraMod(**cb_kwargs)
    if set(cb_state) != set(pretrained_cb.state_dict()):
        raise RuntimeError("CBraMod state namespace mismatch")
    pretrained_cb.load_state_dict(cb_state, strict=True)
    for k, v in pretrained_cb.state_dict().items():
        if not torch.equal(v.detach().cpu(), cb_state[k].detach().cpu()):
            raise RuntimeError(f"CBraMod tensor mismatch: {k}")
    cb_loaded_digest = _state_digest(pretrained_cb.state_dict())

    # Verify encoder output matches proj_out = nn.Identity() numerically
    id_cb = copy.deepcopy(pretrained_cb)
    id_cb.proj_out = nn.Identity()
    id_cb = _freeze(id_cb, device)
    pretrained_cb = _freeze(pretrained_cb, device)

    torch.manual_seed(SEED)
    random_cb = _freeze(CBraMod(**cb_kwargs), device)
    cb_random_digest = _state_digest(random_cb.state_dict())
    if cb_random_digest == cb_loaded_digest:
        raise RuntimeError("Random CBraMod equals pretrained state")

    eeg_npz = np.load(args.eeg_cache, allow_pickle=False)
    starts = tuple(int(x) for x in eeg_npz["candidate_starts"].tolist())

    artifact: dict[str, np.ndarray] = {"candidate_starts": np.asarray(starts, dtype=np.int64)}

    # Test equivalence on sample 0 of sub-01
    x0 = torch.from_numpy(np.ascontiguousarray(eeg_npz["sub_01_cbramod_centered_scaled"][0][None])).to(device=device, dtype=torch.float32)
    enc0, proj0 = extract_cbramod_both_readouts(pretrained_cb, x0, torch_module=torch)
    with torch.inference_mode():
        id0 = id_cb(x0)
        full0 = pretrained_cb(x0)
    enc_id_max_diff = float(torch.max(torch.abs(enc0 - id0)).item())
    proj_full_max_diff = float(torch.max(torch.abs(proj0 - full0)).item())
    if enc_id_max_diff > 1e-6 or proj_full_max_diff > 1e-6:
        raise RuntimeError(f"CBraMod extraction equivalence failed: enc={enc_id_max_diff}, proj={proj_full_max_diff}")
    del id_cb

    # Repeatability check on CBraMod
    enc0_rep, proj0_rep = extract_cbramod_both_readouts(pretrained_cb, x0, torch_module=torch)
    cb_repeat_max = float(max(torch.max(torch.abs(enc0 - enc0_rep)).item(), torch.max(torch.abs(proj0 - proj0_rep)).item()))
    if cb_repeat_max > 1e-6:
        raise RuntimeError(f"CBraMod repeatability failed: {cb_repeat_max}")

    def _run_cb_array(model: nn.Module, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        enc_rows, proj_rows = [], []
        for row in arr:
            xt = torch.from_numpy(np.ascontiguousarray(row[None])).to(device=device, dtype=torch.float32)
            enc, proj = extract_cbramod_both_readouts(model, xt, torch_module=torch)
            enc_rows.append(pool_cbramod_tokens(enc.detach().float().cpu().numpy())[0])
            proj_rows.append(pool_cbramod_tokens(proj.detach().float().cpu().numpy())[0])
        return np.stack(enc_rows).astype(np.float32), np.stack(proj_rows).astype(np.float32)

    for role in ROLES:
        prefix = role.replace("-", "_")
        cent = np.asarray(eeg_npz[f"{prefix}_cbramod_centered_scaled"], dtype=np.float32)
        two = np.asarray(eeg_npz[f"{prefix}_cbramod_two_context_scaled"], dtype=np.float32)
        for tag, mod in (("pretrained", pretrained_cb), ("random", random_cb)):
            ec, pc = _run_cb_array(mod, cent)
            artifact[f"{prefix}_cb_{tag}_enc_centered"] = ec
            artifact[f"{prefix}_cb_{tag}_proj_centered"] = pc

            e0, p0 = _run_cb_array(mod, two[:, 0])
            e1, p1 = _run_cb_array(mod, two[:, 1])
            artifact[f"{prefix}_cb_{tag}_enc_two_context"] = ((e0 + e1) * 0.5).astype(np.float32)
            artifact[f"{prefix}_cb_{tag}_proj_two_context"] = ((p0 + p1) * 0.5).astype(np.float32)
        print(f"{role}: CBraMod extraction complete", flush=True)

    # Free CBraMod from GPU before loading SwiFT
    del pretrained_cb, random_cb
    torch.cuda.empty_cache()

    # 2. Verify pinned SwiFT source & checkpoint
    if _sha256(args.swift_checkpoint) != EXPECTED_SWIFT_SHA256:
        raise RuntimeError("SwiFT checkpoint SHA-256 mismatch")
    sys.path.insert(0, str(args.swift_official_deps.resolve()))
    sys.path.insert(0, str(args.swift_pydeps.resolve()))
    sys.path.insert(0, str(args.swift_source.resolve()))
    from project.module.models.load_model import load_model

    ckpt = torch.load(args.swift_checkpoint, map_location="cpu", weights_only=True)
    hparams = ckpt["hyper_parameters"]
    hp = SimpleNamespace(**hparams)
    state = ckpt["state_dict"]
    model_state = {k[len("model."):]: v for k, v in state.items() if k.startswith("model.")}
    backbone = {k: v for k, v in model_state.items() if k not in ("head.weight", "head.bias")}
    if len(backbone) != 165:
        raise RuntimeError(f"Expected 165 SwiFT backbone tensors, got {len(backbone)}")
    pretrained_swift = load_model(hparams["model"], hp)
    ls = pretrained_swift.load_state_dict(backbone, strict=True)
    if ls.missing_keys or ls.unexpected_keys:
        raise RuntimeError("SwiFT strict load mismatch")
    for k, v in pretrained_swift.state_dict().items():
        if not torch.equal(v.detach().cpu(), backbone[k].detach().cpu()):
            raise RuntimeError(f"SwiFT tensor mismatch: {k}")
    swift_loaded_digest = _state_digest(pretrained_swift.state_dict())
    pretrained_swift = _freeze(pretrained_swift, device)

    torch.manual_seed(SEED)
    random_swift = _freeze(load_model(hparams["model"], hp), device)
    swift_random_digest = _state_digest(random_swift.state_dict())
    if swift_random_digest == swift_loaded_digest:
        raise RuntimeError("Random SwiFT equals pretrained state")

    def _forward_swift_one(model: nn.Module, win: np.ndarray) -> np.ndarray:
        xt = torch.from_numpy(np.ascontiguousarray(win[None, None, ...])).to(device=device, dtype=torch.float16)
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
            y = model(xt)
        torch.cuda.synchronize(device)
        if tuple(y.shape) != (1, 288, 2, 2, 2, 20) or not torch.isfinite(y).all():
            raise RuntimeError("Invalid SwiFT output")
        return pool_swift_tokens(y.detach().float().cpu().numpy())[0]

    swift_repeat_checked = False
    swift_repeat_max = 0.0
    for role in ROLES:
        prefix = role.replace("-", "_")
        vol = np.load(args.derived_root / role / f"{role}_swift_norm_crop96_f16.npy", mmap_mode="r")
        for lag_name, offset in (("lag0", 0), ("lag4s", 2)):
            for tag, mod in (("pretrained", pretrained_swift), ("random", random_swift)):
                rows = []
                for k in starts:
                    w = np.asarray(vol[..., k + offset : k + offset + 20], dtype=np.float16)
                    feat = _forward_swift_one(mod, w)
                    if not swift_repeat_checked and tag == "pretrained":
                        rep = _forward_swift_one(mod, w)
                        swift_repeat_max = float(np.max(np.abs(feat - rep)))
                        if not np.allclose(feat, rep, rtol=1e-4, atol=1e-4):
                            raise RuntimeError(f"SwiFT repeatability failed: {swift_repeat_max}")
                        swift_repeat_checked = True
                    rows.append(feat)
                artifact[f"{prefix}_swift_{tag}_{lag_name}"] = np.stack(rows).astype(np.float32)
        print(f"{role}: SwiFT batch-one extraction complete", flush=True)

    for k, v in artifact.items():
        if not np.isfinite(v).all():
            raise RuntimeError(f"Nonfinite feature in {k}")
        if v.ndim == 2 and np.std(v) <= 0:
            raise RuntimeError(f"Collapsed feature in {k}")

    args.output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    np.savez_compressed(args.output, **artifact)
    os.chmod(args.output, 0o600)

    receipt = {
        "schema": "acmmm-mm4a-gpu-features-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": gpu_name,
        "elapsed_seconds": time.perf_counter() - t_all,
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(0)),
        "cb_source_revision": cb_head,
        "cb_loaded_digest": cb_loaded_digest,
        "cb_random_digest": cb_random_digest,
        "cb_enc_vs_identity_max_diff": enc_id_max_diff,
        "cb_proj_vs_full_max_diff": proj_full_max_diff,
        "cb_repeat_max_diff": cb_repeat_max,
        "swift_source_revision": EXPECTED_SWIFT_SOURCE,
        "swift_loaded_digest": swift_loaded_digest,
        "swift_random_digest": swift_random_digest,
        "swift_repeat_max_diff": swift_repeat_max,
        "output_sha256": _sha256(args.output),
        "output_bytes": args.output.stat().st_size,
        "K": len(starts),
        "roles": list(ROLES),
    }
    args.receipt_output.write_text(json.dumps(receipt, indent=2) + "\n")
    os.chmod(args.receipt_output, 0o600)
    print("GPU extraction done:", json.dumps({k: receipt[k] for k in ("elapsed_seconds", "cb_enc_vs_identity_max_diff", "cb_repeat_max_diff", "swift_repeat_max_diff", "output_bytes")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
