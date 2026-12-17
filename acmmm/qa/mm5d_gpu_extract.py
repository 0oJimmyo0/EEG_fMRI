"""MM-5D GPU extraction: 3-seed random CBraMod for dev+qual & pretrained enc/proj for qual."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from acmmm.qa.cbramod_input import EXPECTED_CHECKPOINT_SHA256, verify_checkpoint_identity
from acmmm.qa.mm4a_ds002725 import extract_cbramod_both_readouts
from acmmm.qa.mm5d_prospective import DEV_ROLES, QUAL_ROLES, RAND_SEEDS
from acmmm.qa.nc0r_preprocessing import sha256_file


EXPECTED_CB_SOURCE = "b9e961003214326972c567eff390e75b0287e32a"
EXPECTED_SEED0_RAND_DIGEST = "f358b1b76f113c24308de1e5c4ecd817b0c80d185d96bec55c30f15126492b3f"


def _state_digest(state: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for name in sorted(state):
        t = state[name].detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def _extract_tokens(model: torch.nn.Module, x_in: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    enc_rows, proj_rows = [], []
    for row in x_in:
        xt = torch.from_numpy(np.ascontiguousarray(row[None])).to(device=device, dtype=torch.float32)
        enc, proj = extract_cbramod_both_readouts(model, xt, torch_module=torch)
        enc_rows.append(enc.detach().float().cpu().numpy()[0])
        proj_rows.append(proj.detach().float().cpu().numpy()[0])
    return np.stack(enc_rows, axis=0), np.stack(proj_rows, axis=0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/ds006040-mm5bo"))
    parser.add_argument("--cb-source", type=Path, default=Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11/third_party/CBraMod"))
    parser.add_argument("--cb-checkpoint", type=Path, default=Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/weights/pretrained_weights.pth"))
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for MM-5D GPU extraction")
    device = torch.device("cuda:0")
    t0 = time.perf_counter()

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
    pretrained_cb.eval().requires_grad_(False).to(device)
    pre_digest = _state_digest(pretrained_cb.state_dict())

    rand_models = {}
    rand_digests = {}
    for seed in RAND_SEEDS:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        m = CBraMod(**cb_kwargs).eval().requires_grad_(False).to(device)
        rand_models[seed] = m
        rand_digests[str(seed)] = _state_digest(m.state_dict())
    assert rand_digests[str(RAND_SEEDS[0])] == EXPECTED_SEED0_RAND_DIGEST, rand_digests[str(RAND_SEEDS[0])]

    derived = args.data_root / "derived"
    dev_cpu = np.load(derived / "mm5c_cpu_features_private.npz", allow_pickle=False)
    dev_gpu = np.load(derived / "mm5c_gpu_native_tokens_private.npz", allow_pickle=False)
    qual_cpu = np.load(derived / "mm5d_qual_cpu_features_private.npz", allow_pickle=False)

    out_arrays: dict[str, np.ndarray] = {}

    # Dev: reuse seed 20261215 with parity check, extract seeds 20261216 & 20261217
    for sub in DEV_ROLES:
        p = sub.replace("-", "_")
        x_in = np.asarray(dev_cpu[f"{p}_cb_input_scaled"], dtype=np.float32)
        s0_saved = np.asarray(dev_gpu[f"{p}_cb_random_enc_tokens"], dtype=np.float32)
        s0_fresh, _ = _extract_tokens(rand_models[RAND_SEEDS[0]], x_in, device)
        max_s0_diff = float(np.max(np.abs(s0_fresh - s0_saved)))
        assert max_s0_diff < 1e-4, (sub, max_s0_diff)
        out_arrays[f"{p}_cb_rand_seed{RAND_SEEDS[0]}"] = s0_saved
        for seed in RAND_SEEDS[1:]:
            enc_r, _ = _extract_tokens(rand_models[seed], x_in, device)
            out_arrays[f"{p}_cb_rand_seed{seed}"] = enc_r

    # Qual: extract pretrained enc/proj + all 3 random seeds
    for sub in QUAL_ROLES:
        p = sub.replace("-", "_")
        x_in = np.asarray(qual_cpu[f"{p}_cb_input_scaled"], dtype=np.float32)
        enc_p, proj_p = _extract_tokens(pretrained_cb, x_in, device)
        out_arrays[f"{p}_cb_pre_enc"] = enc_p
        out_arrays[f"{p}_cb_pre_proj"] = proj_p
        for seed in RAND_SEEDS:
            enc_r, _ = _extract_tokens(rand_models[seed], x_in, device)
            out_arrays[f"{p}_cb_rand_seed{seed}"] = enc_r

    out_p = derived / "mm5d_cb_tokens_private.npz"
    np.savez(out_p, **out_arrays)
    receipt = {
        "cb_source_revision": cb_head,
        "cb_pre_digest": pre_digest,
        "rand_digests": rand_digests,
        "elapsed_sec": float(time.perf_counter() - t0),
        "output_sha256": sha256_file(out_p),
    }
    (args.data_root / "receipts/mm5d_gpu_tokens_receipt_private.json").write_text(json.dumps(receipt, indent=2))
    print(f"[MM-5D GPU] Complete in {receipt['elapsed_sec']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
