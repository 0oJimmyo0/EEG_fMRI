"""Pre-freeze synthetic GPU/CPU runtime profile (no real data or outcomes)."""

from __future__ import annotations

import json
import time

import torch
from torch import nn

from acmmm.paper_a import a2s6b_common as c
from acmmm.paper_a import a2s6b_models as M


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    out = {"device": str(device), "cuda_available": bool(torch.cuda.is_available()),
           "torch": torch.__version__}
    if device.type == "cuda":
        out["device_name"] = torch.cuda.get_device_name(0)
    # Synthetic one-epoch full-batch training timing and forward pair throughput.
    specs = [(32, 20, 1000), (32, 6, 6000), (32, 2, 1200)]
    timings = []
    for d, K, n in specs:
        spec = M.choose_architecture_spec(d, K)
        X1 = torch.randn(n, d, device=device); X2 = torch.randn(n, d, device=device)
        y = torch.randint(0, K, (n,), device=device)
        lossf = nn.CrossEntropyLoss()
        for arch in ("ADD", "CONCAT", "LRTF", "MIF"):
            model = M.build_model(arch, spec, 42, device)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-4)
            for _ in range(3):
                opt.zero_grad(); loss = lossf(model(X1, X2), y); loss.backward(); opt.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time(); steps = 30
            for _ in range(steps):
                opt.zero_grad(); loss = lossf(model(X1, X2), y); loss.backward(); opt.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = (time.time() - t0) / steps
            timings.append({"arch": arch, "d": d, "K": K, "n": n, "sec_per_full_batch_epoch": dt})
        # synthetic pair-forward throughput at batch 65536
        pair_batch = 65536
        z1 = torch.randn(pair_batch, d, device=device); z2 = torch.randn(pair_batch, d, device=device)
        for arch in ("ADD", "CONCAT", "LRTF", "MIF"):
            model = M.build_model(arch, spec, 42, device).eval()
            with torch.no_grad():
                for _ in range(2):
                    _ = model(z1, z2)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.time(); reps = 10
                for _ in range(reps):
                    _ = model(z1, z2)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                dt = (time.time() - t0) / reps
            out.setdefault("pair_forward_sec_per_65536", []).append(
                {"arch": arch, "d": d, "K": K, "sec": dt, "pairs_per_sec": pair_batch / max(dt, 1e-9)})
    out["training_epoch_timings"] = timings
    if device.type == "cuda":
        out["gpu_peak_memory_bytes"] = int(torch.cuda.max_memory_allocated())
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
