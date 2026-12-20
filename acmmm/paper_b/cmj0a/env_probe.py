#!/usr/bin/env python3
"""CMJ-0A environment qualification probe (CPU or GPU, no dataset dependency)."""
from __future__ import annotations

import argparse
import json
import os
import platform
import struct
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import scipy
import sklearn
import mne
import h5py
import pandas
import einops
import torch


def versions():
    import importlib
    mods = {
        "python": sys.version.split()[0], "executable": sys.executable, "platform": platform.platform(),
        "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
        "mne": mne.__version__, "h5py": h5py.__version__, "pandas": pandas.__version__,
        "einops": einops.__version__, "torch": torch.__version__, "torch_cuda_build": torch.version.cuda,
    }
    for name in ("torchvision", "torchaudio", "timm", "edfio", "pyedflib"):
        try:
            mod = importlib.import_module(name)
            mods[name] = getattr(mod, "__version__", "present")
        except Exception as exc:
            mods[name] = f"MISSING ({type(exc).__name__})"
    return mods


def make_synthetic_edf(path: Path, n_samples: int = 256) -> None:
    ns = 2
    fixed = (
        b"0       " + b"X".ljust(80, b" ") + b"Startdate 01.01.24".ljust(80, b" ")
        + b"01.01.24" + b"00.00.00" + str(256 * (ns + 1)).encode().ljust(8)
        + b" " * 44 + b"1".ljust(8) + b"1".ljust(8) + str(ns).encode().ljust(4)
    )
    assert len(fixed) == 256, len(fixed)
    labels = [b"EEG Fp1".ljust(16, b" "), b"EEG Fp2".ljust(16, b" ")]
    transducers = [b"AgAgCl".ljust(80, b" ")] * ns
    dimensions = [b"uV".ljust(8, b" ")] * ns
    phys_min = [b"-100".ljust(8, b" ")] * ns
    phys_max = [b"100".ljust(8, b" ")] * ns
    dig_min = [b"-32768".ljust(8, b" ")] * ns
    dig_max = [b"32767".ljust(8, b" ")] * ns
    prefilters = [b"HP:0.1Hz LP:75Hz".ljust(80, b" ")] * ns
    samples = [str(n_samples).encode().ljust(8, b" ")] * ns
    reserved = [b" " * 32] * ns
    sig = b"".join(labels + transducers + dimensions + phys_min + phys_max + dig_min + dig_max
                   + prefilters + samples + reserved)
    assert len(sig) == ns * 256, len(sig)
    t = np.arange(n_samples, dtype=np.float64) / 256.0
    d1 = np.round(1000.0 * np.sin(2 * np.pi * 2 * t)).astype("<i2")
    d2 = np.round(500.0 * np.cos(2 * np.pi * 1 * t)).astype("<i2")
    path.write_bytes(fixed + sig + d1.tobytes() + d2.tobytes())


def edf_check():
    out = {"synthetic_edf_written": False, "mne_parse_ok": False}
    with tempfile.TemporaryDirectory(prefix="cmj0a_edf_") as td:
        p = Path(td) / "synthetic.edf"
        make_synthetic_edf(p)
        out["synthetic_edf_written"] = True
        out["synthetic_edf_bytes"] = p.stat().st_size
        raw = mne.io.read_raw_edf(str(p), preload=True, verbose="ERROR")
        out["mne_parse_ok"] = True
        out["n_channels"] = len(raw.ch_names)
        out["ch_names"] = list(raw.ch_names)
        out["sfreq"] = float(raw.info["sfreq"])
        out["n_times"] = int(raw.n_times)
        out["duration_s"] = float(raw.n_times / raw.info["sfreq"])
        data = raw.get_data()
        out["finite"] = bool(np.isfinite(data).all())
        out["n_scalings"] = len(raw.info["chs"])
        out["ch_units"] = [str(ch["unit"]) for ch in raw.info["chs"]]
    return out


def deterministic_cpu():
    out = {}
    out["torch_num_threads_before"] = int(torch.get_num_threads())
    torch.set_num_threads(1)
    torch.manual_seed(2027)
    x = torch.randn(8, 4)
    w = torch.randn(4, 3)
    y1 = (x @ w).detach().numpy().copy()
    y2 = (x @ w).detach().numpy().copy()
    out["cpu_forward_bitwise_identical"] = bool(np.array_equal(y1, y2))
    out["cpu_forward_checksum"] = float(y1.sum())
    torch.manual_seed(2027)
    lin = torch.nn.Linear(4, 3)
    xx = torch.randn(8, 4, requires_grad=True)
    loss1 = lin(xx).square().mean(); loss1.backward(); g1 = xx.grad.detach().numpy().copy()
    torch.manual_seed(2027)
    lin2 = torch.nn.Linear(4, 3)
    xx2 = torch.randn(8, 4, requires_grad=True)
    loss2 = lin2(xx2).square().mean(); loss2.backward(); g2 = xx2.grad.detach().numpy().copy()
    out["cpu_backward_bitwise_identical"] = bool(np.array_equal(g1, g2))
    out["cpu_backward_checksum"] = float(g1.sum())
    g_a = np.random.Generator(np.random.PCG64(2027)).permutation(np.arange(151))
    g_b = np.random.Generator(np.random.PCG64(2027)).permutation(np.arange(151))
    out["numpy_pcg64_2027_identical"] = bool(np.array_equal(g_a, g_b))
    out["numpy_pcg64_first10"] = [int(x) for x in g_a[:10]]
    out["numpy_generator_bit_generator"] = str(np.random.Generator(np.random.PCG64(2027)).bit_generator)
    with tempfile.TemporaryDirectory(prefix="cmj0a_h5_") as td:
        p = os.path.join(td, "x.h5")
        arr = np.arange(12, dtype=np.float64).reshape(3, 4)
        with h5py.File(p, "w") as f:
            f.create_dataset("a", data=arr)
        with h5py.File(p, "r") as f:
            out["h5py_roundtrip_ok"] = bool(np.array_equal(f["a"][:], arr))
    out["mne_version"] = mne.__version__
    return out


def gpu_check():
    out = {"cuda_available": bool(torch.cuda.is_available())}
    if not out["cuda_available"]:
        return out
    out["device_count"] = int(torch.cuda.device_count())
    props = torch.cuda.get_device_properties(0)
    out["device_name"] = props.name
    out["device_total_memory_bytes"] = int(props.total_memory)
    out["compute_capability"] = [int(props.major), int(props.minor)]
    out["device_index"] = int(torch.cuda.current_device())
    try:
        import subprocess
        out["nvidia_smi"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            text=True, timeout=15,
        ).strip()
    except Exception as exc:
        out["nvidia_smi"] = f"unavailable ({type(exc).__name__}: {exc})"
    torch.set_num_threads(1)
    torch.manual_seed(2027)
    torch.cuda.manual_seed_all(2027)
    net = torch.nn.Sequential(
        torch.nn.Conv2d(1, 4, 3, padding=1), torch.nn.ReLU(), torch.nn.AdaptiveAvgPool2d(1),
        torch.nn.Flatten(), torch.nn.Linear(4, 3),
    ).cuda()
    torch.manual_seed(2027)
    torch.cuda.manual_seed_all(2027)
    x = torch.randn(4, 1, 8, 8, device="cuda", requires_grad=True)
    t0 = time.time()
    y = net(x)
    loss = y.square().mean()
    loss.backward()
    torch.cuda.synchronize()
    out["forward_backward_ok"] = bool(torch.isfinite(loss).all() and torch.isfinite(x.grad).all())
    out["loss"] = float(loss.detach().cpu())
    out["grad_norm"] = float(x.grad.norm().detach().cpu())
    out["elapsed_s"] = time.time() - t0
    out["max_memory_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
    # deterministic repeat with fixed seed and single thread
    torch.manual_seed(2027); torch.cuda.manual_seed_all(2027)
    net2 = torch.nn.Sequential(
        torch.nn.Conv2d(1, 4, 3, padding=1), torch.nn.ReLU(), torch.nn.AdaptiveAvgPool2d(1),
        torch.nn.Flatten(), torch.nn.Linear(4, 3),
    ).cuda()
    torch.manual_seed(2027)
    torch.cuda.manual_seed_all(2027)
    x2 = torch.randn(4, 1, 8, 8, device="cuda", requires_grad=True)
    y2 = net2(x2); l2 = y2.square().mean(); l2.backward(); torch.cuda.synchronize()
    out["gpu_repeat_loss_abs_diff"] = float(abs(loss.detach().cpu() - l2.detach().cpu()))
    out["gpu_repeat_grad_norm_abs_diff"] = float(abs(x.grad.norm().detach().cpu() - x2.grad.norm().detach().cpu()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cpu", "gpu"], required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    result = {
        "mode": args.mode,
        "hostname": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"),
        "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
        "versions": versions(),
    }
    result["edf_check"] = edf_check()
    result["deterministic_cpu"] = deterministic_cpu()
    result["torch_cuda_is_available"] = bool(torch.cuda.is_available())
    if args.mode == "gpu":
        result["gpu"] = gpu_check()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
