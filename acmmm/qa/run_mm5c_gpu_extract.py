"""Batch-one frozen CBraMod and SwiFT native unpooled token extraction for MM-5C (reuses sub-001/002, extracts sub-004..009)."""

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
from acmmm.qa.mm4a_ds002725 import extract_cbramod_both_readouts
from acmmm.qa.mm5a_token_contract import validate_cbramod_unpooled, validate_swift_unpooled


EXISTING_ROLES = ("sub-001", "sub-002")
NEW_ROLES = ("sub-004", "sub-005", "sub-006", "sub-007", "sub-008", "sub-009")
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
    parser.add_argument("--cpu-cache", required=True, type=Path)
    parser.add_argument("--mm5bo-gpu-cache", required=True, type=Path)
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
        raise RuntimeError("CUDA required for MM-5C GPU extraction")
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    if "A6000" not in gpu_name.upper():
        raise RuntimeError(f"Expected A6000 GPU, got {gpu_name}")

    t_all = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(0)

    cb_head = subprocess.check_output(["git", "-C", str(args.cb_source), "rev-parse", "HEAD"], text=True).strip()
    if cb_head != EXPECTED_CB_SOURCE:
        raise RuntimeError(f"CBraMod source revision mismatch: {cb_head}")
    verify_checkpoint_identity(str(args.cb_checkpoint), EXPECTED_CHECKPOINT_SHA256)

    sys.path.insert(0, str(args.cb_source.resolve()))
    from models.cbramod import CBraMod

    cb_kwargs = dict(in_dim=200, out_dim=200, d_model=200, dim_feedforward=800, seq_len=30, n_layer=12, nhead=8)
    cb_state = torch.load(args.cb_checkpoint, map_location="cpu", weights_only=True)
    pretrained_cb = CBraMod(**cb_kwargs)
    pretrained_cb.load_state_dict(cb_state, strict=True)
    cb_loaded_digest = _state_digest(pretrained_cb.state_dict())

    id_cb = copy.deepcopy(pretrained_cb)
    id_cb.proj_out = nn.Identity()
    id_cb = _freeze(id_cb, device)
    pretrained_cb = _freeze(pretrained_cb, device)

    torch.manual_seed(SEED)
    random_cb = _freeze(CBraMod(**cb_kwargs), device)
    cb_random_digest = _state_digest(random_cb.state_dict())

    cpu_npz = np.load(args.cpu_cache, allow_pickle=False)
    mm5bo_gpu_npz = np.load(args.mm5bo_gpu_cache, allow_pickle=False)
    artifact: dict[str, np.ndarray] = {"candidate_starts": np.asarray(cpu_npz["candidate_starts"], dtype=np.int64)}

    for role in EXISTING_ROLES:
        prefix = role.replace("-", "_")
        for tag in ("pretrained", "random"):
            artifact[f"{prefix}_cb_{tag}_enc_tokens"] = validate_cbramod_unpooled(mm5bo_gpu_npz[f"{prefix}_cb_{tag}_enc_tokens"])
            artifact[f"{prefix}_cb_{tag}_proj_tokens"] = validate_cbramod_unpooled(mm5bo_gpu_npz[f"{prefix}_cb_{tag}_proj_tokens"])
            artifact[f"{prefix}_swift_{tag}_tokens"] = validate_swift_unpooled(mm5bo_gpu_npz[f"{prefix}_swift_{tag}_tokens"])
        print(f"{role}: reused verified MM-5B-O CBraMod & SwiFT tokens", flush=True)

    x0 = torch.from_numpy(np.ascontiguousarray(cpu_npz["sub_004_cb_input_scaled"][0][None])).to(device=device, dtype=torch.float32)
    enc0, proj0 = extract_cbramod_both_readouts(pretrained_cb, x0, torch_module=torch)
    with torch.inference_mode():
        id0 = id_cb(x0)
        full0 = pretrained_cb(x0)
    enc_id_max_diff = float(torch.max(torch.abs(enc0 - id0)).item())
    proj_full_max_diff = float(torch.max(torch.abs(proj0 - full0)).item())
    if enc_id_max_diff > 1e-6 or proj_full_max_diff > 1e-6:
        raise RuntimeError(f"CBraMod extraction equivalence failed: {enc_id_max_diff}, {proj_full_max_diff}")
    del id_cb

    enc0_rep, proj0_rep = extract_cbramod_both_readouts(pretrained_cb, x0, torch_module=torch)
    cb_repeat_max = float(max(torch.max(torch.abs(enc0 - enc0_rep)).item(), torch.max(torch.abs(proj0 - proj0_rep)).item()))
    if cb_repeat_max > 1e-6:
        raise RuntimeError(f"CBraMod repeatability failed: {cb_repeat_max}")

    for role in NEW_ROLES:
        prefix = role.replace("-", "_")
        arr = np.asarray(cpu_npz[f"{prefix}_cb_input_scaled"], dtype=np.float32)
        for tag, mod in (("pretrained", pretrained_cb), ("random", random_cb)):
            enc_rows, proj_rows = [], []
            for row in arr:
                xt = torch.from_numpy(np.ascontiguousarray(row[None])).to(device=device, dtype=torch.float32)
                enc, proj = extract_cbramod_both_readouts(mod, xt, torch_module=torch)
                enc_rows.append(enc.detach().float().cpu().numpy()[0])
                proj_rows.append(proj.detach().float().cpu().numpy()[0])
            artifact[f"{prefix}_cb_{tag}_enc_tokens"] = validate_cbramod_unpooled(np.stack(enc_rows, axis=0))
            artifact[f"{prefix}_cb_{tag}_proj_tokens"] = validate_cbramod_unpooled(np.stack(proj_rows, axis=0))
        print(f"{role}: native CBraMod tokens [36,19,30,200] complete", flush=True)

    del pretrained_cb, random_cb
    torch.cuda.empty_cache()

    if _sha256(args.swift_checkpoint) != EXPECTED_SWIFT_SHA256:
        raise RuntimeError("SwiFT checkpoint SHA-256 mismatch")
    sys.path.insert(0, str(args.swift_official_deps.resolve()))
    sys.path.insert(0, str(args.swift_pydeps.resolve()))
    sys.path.insert(0, str(args.swift_source.resolve()))
    from project.module.models.load_model import load_model

    ckpt = torch.load(args.swift_checkpoint, map_location="cpu", weights_only=True)
    hparams = ckpt["hyper_parameters"]
    hp = SimpleNamespace(**hparams)
    backbone = {k[len("model."):]: v for k, v in ckpt["state_dict"].items() if k.startswith("model.") and k[len("model."):] not in ("head.weight", "head.bias")}
    pretrained_swift = load_model(hparams["model"], hp)
    pretrained_swift.load_state_dict(backbone, strict=True)
    swift_loaded_digest = _state_digest(pretrained_swift.state_dict())
    pretrained_swift = _freeze(pretrained_swift, device)

    torch.manual_seed(SEED)
    random_swift = _freeze(load_model(hparams["model"], hp), device)
    swift_random_digest = _state_digest(random_swift.state_dict())

    def _forward_swift_one(model: nn.Module, win: np.ndarray) -> np.ndarray:
        w4 = np.asarray(win, dtype=np.float16)
        if w4.ndim == 6:
            w4 = w4[0, 0]
        xt = torch.from_numpy(np.ascontiguousarray(w4[None, None, ...])).to(device=device, dtype=torch.float16)
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
            y = model(xt)
        torch.cuda.synchronize(device)
        if tuple(y.shape) != (1, 288, 2, 2, 2, 20) or not torch.isfinite(y).all():
            raise RuntimeError("Invalid SwiFT output")
        return y.detach().float().cpu().numpy()[0]

    swift_repeat_checked = False
    swift_repeat_max = 0.0
    for role in NEW_ROLES:
        prefix = role.replace("-", "_")
        wins = np.load(args.derived_root / f"{role}_swift_inputs_f16_private.npy", mmap_mode="r")
        for tag, mod in (("pretrained", pretrained_swift), ("random", random_swift)):
            rows = []
            for idx in range(wins.shape[0]):
                w = np.asarray(wins[idx], dtype=np.float16)
                tok = _forward_swift_one(mod, w)
                if not swift_repeat_checked and tag == "pretrained":
                    rep = _forward_swift_one(mod, w)
                    swift_repeat_max = float(np.max(np.abs(tok - rep)))
                    if not np.allclose(tok, rep, rtol=1e-4, atol=1e-4):
                        raise RuntimeError(f"SwiFT repeatability failed: {swift_repeat_max}")
                    swift_repeat_checked = True
                rows.append(tok)
            artifact[f"{prefix}_swift_{tag}_tokens"] = validate_swift_unpooled(np.stack(rows, axis=0))
        print(f"{role}: native SwiFT tokens [36,288,2,2,2,20] complete", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    np.savez_compressed(args.output, **artifact)
    os.chmod(args.output, 0o600)

    receipt = {
        "schema": "acmmm-mm5c-gpu-tokens-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": gpu_name,
        "elapsed_seconds": time.perf_counter() - t_all,
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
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
    }
    args.receipt_output.write_text(json.dumps(receipt, indent=2) + "\n")
    os.chmod(args.receipt_output, 0o600)
    print("MM5C_GPU_DONE:", json.dumps({k: receipt[k] for k in ("elapsed_seconds", "cb_enc_vs_identity_max_diff", "cb_repeat_max_diff", "swift_repeat_max_diff", "output_bytes")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
