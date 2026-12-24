"""A2-S7C outcome-blind synthetic runtime/profile pilot and budget projection.

Uses only synthetic random arrays (no real labels or outcomes) to validate
implementation plumbing and estimate worst-case GPU/CPU time and storage.
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from acmmm.paper_a import a2s7c_common as c
from acmmm.paper_a import a2s7c_core as core
from acmmm.paper_a import a2s7c_models as M
from acmmm.paper_a import a2s7c_train as tr_mod


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _epoch_time(arch: str, spec: dict[str, Any], n: int, K: int, device: torch.device,
                reps: int = 4) -> float:
    rng = np.random.default_rng(1)
    z1 = torch.tensor(rng.normal(size=(n, int(spec["d"]))), dtype=torch.float32, device=device)
    z2 = torch.tensor(rng.normal(size=(n, int(spec["d"]))), dtype=torch.float32, device=device)
    y = torch.tensor(rng.integers(0, K, size=n), dtype=torch.int64, device=device)
    model = M.build_model(arch, spec, 3, device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    # warmup
    for _ in range(2):
        opt.zero_grad(set_to_none=True); F.cross_entropy(model(z1, z2), y).backward(); opt.step()
    _sync(device)
    t0 = time.time()
    for _ in range(reps):
        opt.zero_grad(set_to_none=True); F.cross_entropy(model(z1, z2), y).backward(); opt.step()
    _sync(device)
    return float((time.time() - t0) / reps)


def _d4_epoch_time(spec: dict[str, Any], n: int, K: int, device: torch.device, reps: int = 4) -> float:
    rng = np.random.default_rng(2)
    z1 = torch.tensor(rng.normal(size=(n, int(spec["d"]))), dtype=torch.float32, device=device)
    z2 = torch.tensor(rng.normal(size=(n, int(spec["d"]))), dtype=torch.float32, device=device)
    tgt = torch.tensor(rng.normal(size=(n, K)), dtype=torch.float32, device=device)
    model = M.build_model("ADD", spec, 3, device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        out = M.center_logits(model(z1, z2)); F.mse_loss(out, tgt).backward(); opt.step()
    _sync(device)
    t0 = time.time()
    for _ in range(reps):
        opt.zero_grad(set_to_none=True)
        out = M.center_logits(model(z1, z2)); F.mse_loss(out, tgt).backward(); opt.step()
    _sync(device)
    return float((time.time() - t0) / reps)


def _emap_throughput(arch: str, spec: dict[str, Any], device: torch.device,
                     n_pairs: int = 65536) -> float:
    rng = np.random.default_rng(3)
    model = M.build_model(arch, spec, 3, device); model.eval()
    z1 = torch.tensor(rng.normal(size=(n_pairs, int(spec["d"]))), dtype=torch.float32, device=device)
    z2 = torch.tensor(rng.normal(size=(n_pairs, int(spec["d"]))), dtype=torch.float32, device=device)
    with torch.no_grad():
        _ = core.torch_forward_centered(model, z1, z2)
        _sync(device); t0 = time.time()
        _ = core.torch_forward_centered(model, z1, z2)
        _sync(device)
    return float(n_pairs / max(1e-9, time.time() - t0))


def _smoke(device: torch.device | None = None) -> dict[str, Any]:
    if device is None:
        device = torch.device("cpu")
    torch.manual_seed(11)
    rng = np.random.default_rng(11)
    spec = M.choose_architecture_spec(8, 3)
    d = 8; n = 48
    Z1 = rng.normal(size=(n, d)); Z2 = rng.normal(size=(n, d)); y = rng.integers(0, 3, size=n)
    v = {"Z1": Z1[:16], "Z2": Z2[:16], "y": y[:16], "codes": np.arange(16), "counts": np.ones(16)}
    out: dict[str, Any] = {}
    for arch in M.ARCHS:
        r = tr_mod.train_supervised(arch, spec, Z1[16:], Z2[16:], y[16:], (0.01, 0.0), 9,
                                    epochs=0, val_data=v, max_epochs=5, patience=5,
                                    device=device)
        out[f"train_{arch}"] = bool(math.isfinite(float(r["best_val_nll"])) and
                                    float(r["best_val_nll"]) >= 0.0)
    target = rng.normal(size=(n, 3))
    r4 = tr_mod.train_d4(spec, Z1, Z2, target, (0.01, 0.0), 9, epochs=4, val_data=None,
                         max_epochs=4, patience=0, device=device)
    out["train_d4"] = bool(math.isfinite(float(r4["final_train_loss"])))
    # EMAP weighted-unique equals full-row formula on synthetic duplicated inputs
    spec2 = M.choose_architecture_spec(d, 2)
    model = M.build_model("CONCAT", spec2, 4, device); model.eval()
    ze1 = rng.normal(size=(23, d)); ze2 = rng.normal(size=(23, d))
    # duplicate some rows to exercise weights
    ze1[3] = ze1[0]; ze1[7] = ze1[0]; ze2[5] = ze2[1]; ze2[9] = ze2[1]
    zr1 = rng.normal(size=(17, d)); zr2 = rng.normal(size=(17, d))
    w = core.emap_weighted_terms(model, ze1, ze2, zr1, zr2, 2, device, 1024)
    f = core.emap_full_row_terms(model, ze1, ze2, zr1, zr2, 2, device, 1024)
    out["emap_weighted_vs_full_max_abs"] = float(np.max(np.abs(w["emap_obs"] - f["emap_obs"])))
    out["emap_smoke_ok"] = bool(out["emap_weighted_vs_full_max_abs"] <= 2e-6)
    out["all_smoke_ok"] = bool(all(v for k, v in out.items() if isinstance(v, bool)))
    return out


def main() -> None:
    t0 = time.time()
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    torch.set_num_threads(2)
    force = os.environ.get("A2S7C_PILOT_DEVICE", "")
    if force == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    smoke = _smoke(device)
    # Representative conservative worst-case shapes (max training rows, K) covering all tasks.
    shapes = {"mosi": (1200, 2), "enrico": (940, 20), "har": (5900, 6), "comm_share": (1024, 10)}
    # Worst-case per-epoch timing on the four shapes (slowest largest n). To bound
    # all shapes we time each architecture at every shape (n,K).
    epoch_times: dict[str, dict[str, float]] = {}
    for sname, (n, K) in shapes.items():
        spec = M.choose_architecture_spec(32, K)
        epoch_times[sname] = {}
        for arch in M.ARCHS:
            epoch_times[sname][arch] = _epoch_time(arch, spec, n, K, device, reps=3)
        epoch_times[sname]["D4_ADD"] = _d4_epoch_time(spec, n, K, device, reps=3)
    # Pair throughput by architecture on one representative spec.
    spec_har = M.choose_architecture_spec(32, 6)
    pair_throughput = {a: _emap_throughput(a, spec_har, device) for a in M.ARCHS}

    # Projection frontier counts. Instance structure:
    #   A2-S5: 4 tasks x 5 outer folds, eval rows per fold; instance inner train ~ shown
    #   CoMM: 2 tasks x 10 seeds, outer train 1024 pairs, eval ~4300 pairs
    # Use conservative unique row counts (all rows distinct) based on known design sizes.
    a2s5_rows = {"mosi_lv": (1497, 0.8), "mosi_la": (1497, 0.8),
                 "enrico_sw": (1174, 0.8), "har_ag": (7352, 0.8)}
    proj_pairs_by_arch = {a: 0 for a in M.ARCHS}
    for task, (N, frac) in a2s5_rows.items():
        ne = 0.25 * N; nt = 0.85 * N  # conservative overestimate of per-fold unique rows
        # fold eval/train sums over 5 folds for one arch/teacher
        per_teacher = 5 * (3 * ne * ne + ne * nt + nt * ne + nt * nt)
        n_teachers = 7 * 3  # archs x init seeds for this task
        # scale by arch pair throughput share later; count all pairs once per model
        proj_pairs_by_arch["ADD"] += int(per_teacher * n_teachers)
    for task in c.COMM_TASKS:
        for seed in c.COMM_GENERATION_SEEDS:
            # 200 unique eval m1/m2, conservative unique train 1024
            ue = 200; ur = 1024
            per_teacher = 3 * ue * ue + ue * ur + ur * ue + ur * ur
            proj_pairs_by_arch["ADD"] += int(per_teacher * 7 * 3)
    # Same pair counts apply to every architecture; compute time per architecture using its throughput
    proj_time_s = 0.0
    for a in M.ARCHS:
        proj_time_s += proj_pairs_by_arch["ADD"] / max(1.0, pair_throughput[a])
    proj_pair_forward_total = int(proj_pairs_by_arch["ADD"] * len(M.ARCHS))

    # Training time worst-case (all fits at max_epochs=240)
    max_epochs = 240
    # A2-S5: each task -> 5 folds. Inner selection fits: 7 archs x 4 hp x 3 inner folds per instance.
    # Outer refits: 7 archs x 3 seeds per instance.
    task_shape_key = {"mosi_lv": "mosi", "mosi_la": "mosi", "enrico_sw": "enrico", "har_ag": "har"}
    sup_time_s = 0.0
    d4_time_s = 0.0
    for task in c.A2S5_TASKS:
        sk = task_shape_key[task]
        for fold in range(5):
            for a in M.ARCHS:
                sup_time_s += max_epochs * (4 * 3 + 3) * epoch_times[sk][a]
        sup_time_s += 0  # inner per-instance count already per fold
    # CoMM: 2 tasks x 10 seeds, inner n=1024, outer n=1024
    for task in c.COMM_TASKS:
        for seed in c.COMM_GENERATION_SEEDS:
            for a in M.ARCHS:
                sup_time_s += max_epochs * (4 * 3 + 3) * epoch_times["comm_share"][a]
    # D4: per teacher (task-fold/seed x arch x init seed): 4 hp x 3 inner + 1 outer fits
    n_instances_s5 = len(c.A2S5_TASKS) * 5
    n_instances_cm = len(c.COMM_TASKS) * len(c.COMM_GENERATION_SEEDS)
    for task in c.A2S5_TASKS:
        sk = task_shape_key[task]
        for fold in range(5):
            for a in M.ARCHS:
                for seed in c.INIT_SEEDS:
                    d4_time_s += max_epochs * (4 * 3 + 1) * epoch_times[sk]["D4_ADD"]
    for task in c.COMM_TASKS:
        for seed in c.COMM_GENERATION_SEEDS:
            for a in M.ARCHS:
                for s2 in c.INIT_SEEDS:
                    d4_time_s += max_epochs * (4 * 3 + 1) * epoch_times["comm_share"]["D4_ADD"]
    worst_gpu_hours = float((sup_time_s + d4_time_s + proj_time_s) / 3600.0)
    # CPU accounting: assume all GPU work runs under srun with 2 allocated cores (conservative wall*2),
    # plus 0.5 CPU core-hour reserved for local analysis/verification/report scripts.
    projected_cpu_hours = float(worst_gpu_hours * 2.0 + 0.5)

    # Storage projection (bytes)
    model_bytes = 0
    logits_bytes = 0
    for task in c.A2S5_TASKS:
        N = a2s5_rows[task][0]
        K = {"mosi_lv": 2, "mosi_la": 2, "enrico_sw": 20, "har_ag": 6}[task]
        # eval rows across folds sum to N
        logits_bytes += N * K * 4 * 7 * 3
    for task in c.COMM_TASKS:
        K = 10 if task == "comm_share" else 2
        logits_bytes += 4300 * K * 4 * 7 * 3 * 10
    logits_bytes_sup = logits_bytes
    logits_bytes_proj = logits_bytes * 5  # FULL + D1..D4 arrays stored
    param_bytes = 0
    for task in c.A2S5_TASKS:
        K = {"mosi_lv": 2, "mosi_la": 2, "enrico_sw": 20, "har_ag": 6}[task]
        spec = M.choose_architecture_spec(32, K)
        for a in M.ARCHS:
            param_bytes += spec["params"][a] * 4 * 5 * 3  # 5 folds x 3 seeds
    for task in c.COMM_TASKS:
        K = 10 if task == "comm_share" else 2
        spec = M.choose_architecture_spec(32, K)
        for a in M.ARCHS:
            param_bytes += spec["params"][a] * 4 * 10 * 3
    param_bytes_sup = param_bytes
    param_bytes_d4 = int(sum(M.choose_architecture_spec(32, K)["params"]["ADD"] * 4
                             for _ in range(5) for K in (2, 2, 20, 6)) * 7 * 3 +
                         sum(M.choose_architecture_spec(32, K)["params"]["ADD"] * 4
                             for _ in range(10) for K in (10, 2)) * 7 * 3)
    projected_private_bytes = int(param_bytes_sup + param_bytes_d4 + logits_bytes_proj +
                                  logits_bytes_sup + 80_000_000)  # logs/meta/safety

    checks = {
        "smoke_checks_passed": bool(smoke["all_smoke_ok"]),
        "projected_worst_case_gpu_within_cap": worst_gpu_hours <= c.RESOURCE_CAPS["gpu_hours"],
        "projected_cpu_within_cap": projected_cpu_hours <= c.RESOURCE_CAPS["cpu_core_hours"],
        "projected_storage_within_cap": projected_private_bytes <= c.RESOURCE_CAPS["storage_bytes"],
        "no_real_outcomes_used": True,
    }
    ok = all(checks.values())
    receipt = {
        "schema_version": "paper_a_a2s7c_blind_pilot_receipt_v1",
        "status": "A2S7C_BLIND_PILOT_COMPLETED" if ok else "A2S7C_BLIND_PILOT_BUDGET_EXCEEDED",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "device": str(device), "cuda_available": bool(torch.cuda.is_available()),
        "torch_version": torch.__version__, "numpy_version": np.__version__,
        "all_checks_passed": bool(ok), "checks": checks,
        "smoke": smoke,
        "epoch_seconds_by_shape_arch": epoch_times,
        "emap_pair_throughput_pairs_per_s": pair_throughput,
        "projection_pair_forwards_estimated": int(proj_pair_forward_total),
        "projection_time_estimated_s": float(proj_time_s),
        "supervised_time_worst_case_s": float(sup_time_s),
        "d4_time_worst_case_s": float(d4_time_s),
        "projected_worst_case_gpu_hours": worst_gpu_hours,
        "projected_cpu_core_hours": projected_cpu_hours,
        "projected_storage_bytes": projected_private_bytes,
        "projected_storage_gib": float(projected_private_bytes / (1024 ** 3)),
        "storage_breakdown_bytes": {"supervised_models": int(param_bytes_sup),
                                    "d4_models": int(param_bytes_d4),
                                    "supervised_logits": int(logits_bytes_sup),
                                    "projection_cases_logits": int(logits_bytes_proj),
                                    "reserve": 80_000_000},
        "timing": {"pilot_cpu_s": c.process_cpu_seconds(),
                   "pilot_wall_s": float(time.time() - t0)},
        "note": "Worst-case projection assumes every fit runs 240 epochs and every row unique; no real labels or outcomes were evaluated.",
        "stop_boundary": "STOP after A2-S7C; no sealed evaluation or additional experiments.",
    }
    out = c.PUBLIC_RECEIPT_DIR / "A2S7C_BLIND_PILOT_RECEIPT.json"
    c.write_json(out, receipt)
    print(json.dumps({"status": receipt["status"], "checks": checks,
                      "projected_gpu_hours": worst_gpu_hours,
                      "projected_cpu_hours": projected_cpu_hours,
                      "projected_storage_gib": receipt["projected_storage_gib"],
                      "device": str(device), "receipt_sha256": c.sha_file(out)}, indent=2))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
