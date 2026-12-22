#!/usr/bin/env python3
"""PB-N6B representative linear-algebra profile (synthetic shapes only; no data/outcomes)."""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
P6A = os.path.abspath(os.path.join(HERE, "..", "pbn6a"))
sys.path.insert(0, P6A)
from pbn6_core import P6_PRIV, save_json, sha256_file  # noqa: E402


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def timed(fn, device, repeats=1):
    sync(device); t0 = time.perf_counter()
    out = None
    for _ in range(repeats):
        out = fn()
    sync(device)
    return (time.perf_counter() - t0) / repeats, out


def profile_once(device, Ntr, Nte, K):
    ops = {}
    # E1/core standardize+gram
    X = torch.randn((Ntr, 730), device=device, dtype=torch.float64)
    Xe = torch.randn((Nte, 730), device=device, dtype=torch.float64)
    def std_gram():
        mean = X.mean(dim=0); var = torch.clamp((X*X).mean(dim=0)-mean*mean, min=0.0)
        std = torch.where(var.sqrt() == 0, torch.ones_like(var), var.sqrt())
        Z = (X - mean)/std; m = Z.mean(dim=0); Z = Z - m
        return Z @ Z.T
    t, G_e1 = timed(std_gram, device, 1); ops["std_gram_dim730"] = t
    t, chol = timed(lambda: torch.linalg.cholesky(G_e1 + torch.eye(Ntr, device=device, dtype=torch.float64)), device, 1); ops["cholesky_Nfit"] = t
    # flat inertial (dim K*600)
    p_in = K * 600
    Xin = torch.randn((Ntr, p_in), device=device, dtype=torch.float64)
    Xin_e = torch.randn((Nte, p_in), device=device, dtype=torch.float64)
    def std_gram_in():
        mean = Xin.mean(dim=0); var = torch.clamp((Xin*Xin).mean(dim=0)-mean*mean, min=0.0)
        std = torch.where(var.sqrt() == 0, torch.ones_like(var), var.sqrt())
        Z = (Xin-mean)/std; m = Z.mean(dim=0); Z = Z - m
        return Z, Z @ Z.T
    t, (Zin, G_in) = timed(std_gram_in, device, 1); ops["std_gram_inertial_flat"] = t
    # W and prediction for R=18 on 4 parts worst-case E4 (use Zin + dummy visual sized? allocate visual)
    p_vis = K * 2048
    Xvis = torch.randn((Ntr, p_vis), device=device, dtype=torch.float64)
    Xvis_e = torch.randn((Nte, p_vis), device=device, dtype=torch.float64)
    def std_gram_vis():
        mean = Xvis.mean(dim=0); var = torch.clamp((Xvis*Xvis).mean(dim=0)-mean*mean, min=0.0)
        std = torch.where(var.sqrt() == 0, torch.ones_like(var), var.sqrt())
        Z = (Xvis-mean)/std; m = Z.mean(dim=0); Z = Z - m
        return Z, Z @ Z.T
    t, (Zvis, G_vis) = timed(std_gram_vis, device, 1); ops["std_gram_visual_flat"] = t
    R = 2 * (K - 1)
    A = torch.randn((Ntr, R), device=device, dtype=torch.float64)
    def w_flat():
        return (Zin.T @ A, Zvis.T @ A)
    t, (W1, W2) = timed(w_flat, device, 1)
    ops["w_flat_R_worst"] = t
    Zin_e = torch.randn((Nte, p_in), device=device, dtype=torch.float64)
    Zvis_e = torch.randn((Nte, p_vis), device=device, dtype=torch.float64)
    def pred_flat():
        return Zin_e @ W1 + Zvis_e @ W2
    t, _ = timed(pred_flat, device, 1)
    ops["pred_flat_R_worst"] = t
    del X, Xe, G_e1, chol, Xin, Xin_e, Zin, G_in, Xvis, Xvis_e, Zvis, G_vis, A, W1, W2, Zin_e, Zvis_e
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return ops


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda"); args = ap.parse_args()
    torch.use_deterministic_algorithms(True)
    dev = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    torch.set_num_threads(4)
    results = {}
    for K in (5, 10):
        Ntr = 5661 if K == 5 else 2830
        Nte = 4983 if K == 5 else 2490
        if dev.type == "cpu":
            Ntr = min(Ntr, 1200); Nte = min(Nte, 1000)
        torch.manual_seed(6202)
        ops = profile_once(dev, Ntr, Nte, K)
        results[str(K)] = {"Ntr_profile": int(Ntr), "Nte_profile": int(Nte), "ops_seconds": ops}
    # Conservative projection based on measured per-job counts (K5 12 jobs, K10 12 jobs)
    rec = {
        "schema": "cmj-pbn6b-profile-receipt-v1",
        "device": str(dev),
        "cuda_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None,
        "results": results,
        "projection": {
            "jobs": 12,
            "per_job_matrices_K5": {"E0": 1, "E1": 1, "E2_and_E2delay_designs": 4, "E3": 4, "E4": 4, "total_cholesky": 14},
            "per_job_matrices_K10": {"E0": 1, "E1": 1, "E2_and_E2delay_designs": 9, "E3": 9, "E4": 9, "total_cholesky": 29},
            "note": "Profile synthetic linear algebra only. Full job wall includes model forwards/candidate losses/prefix and metrics; projected order <0.5 GPU-h for 12 jobs at 2 concurrent. Recheck ledger before/during array.",
        },
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out = os.path.join(HERE, "CMJ_PBN6B_PROFILE_RECEIPT.json")
    save_json(out, rec)
    print("PROFILE", dev, json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
