#!/usr/bin/env python3
"""Injects 1 real artifact corruption into a temp copy and runs the BLIND verifier."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import torch

THIS = os.path.dirname(os.path.abspath(__file__))
PRIV_OUT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb3cr2"
VERIFIER = os.path.join(THIS, "pbb3cr2_standalone_verify.py")


def _stage_clean(dst):
    if os.path.exists(dst): shutil.rmtree(dst)
    os.makedirs(os.path.join(dst, "manifests"), exist_ok=True)
    os.makedirs(os.path.join(dst, "checkpoints"), exist_ok=True)
    for f in ("CMJ_PBB3CR2_TASKS23_RESULTS.json", "CMJ_PBB3CR2_TASK4_RESULTS.json"):
        shutil.copy2(os.path.join(THIS, f), os.path.join(dst, f))
    for f in ("task4_fold_manifest.json", "tasks23_data_and_pairings.npz", "task4_s42_preds.npz"):
        shutil.copy2(os.path.join(PRIV_OUT, "manifests", f), os.path.join(dst, "manifests", f))
    for f in ("C_direct_paired_disp_correct_full_seed42.pt", "E_vis_phys_future_distill_correct_full_seed42.pt",
              "E_vis_phys_future_distill_random_wrong_full_seed42.pt", "E_vis_phys_future_distill_pose_wrong_full_seed42.pt"):
        shutil.copy2(os.path.join(PRIV_OUT, "checkpoints", f), os.path.join(dst, "checkpoints", f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=[
        "fold_membership", "norm_provenance", "timestamps", "targets",
        "dup_pairing", "overlap_pairing", "weights", "metrics",
    ])
    args = ap.parse_args()
    dst = os.path.join(PRIV_OUT, "corrupt_tmp", args.mode)
    _stage_clean(dst)

    if args.mode == "fold_membership":
        p = os.path.join(dst, "manifests", "task4_fold_manifest.json")
        d = json.load(open(p)); d["holdout_U0109"]["train_workers"].append("U0109")
        json.dump(d, open(p, "w"), indent=2)
    elif args.mode == "norm_provenance":
        p = os.path.join(dst, "manifests", "task4_fold_manifest.json")
        d = json.load(open(p)); d["holdout_U0111"]["mu_imu_sha256"] = d["holdout_U0109"]["mu_imu_sha256"]
        json.dump(d, open(p, "w"), indent=2)
    elif args.mode == "timestamps":
        p = os.path.join(dst, "manifests", "tasks23_data_and_pairings.npz")
        z = dict(np.load(p)); rids = z["eval_row_ids"].copy()
        u, s, ts = str(rids[1]).split("_"); rids[1] = f"{u}_{s}_{int(ts) - 5000}"
        z["eval_row_ids"] = rids; np.savez(p, **z)
    elif args.mode == "targets":
        p = os.path.join(dst, "manifests", "tasks23_data_and_pairings.npz")
        z = dict(np.load(p)); d3 = z["d3_e"].copy(); d3[0, 0] += 2.5; z["d3_e"] = d3; np.savez(p, **z)
    elif args.mode == "dup_pairing":
        p = os.path.join(dst, "manifests", "tasks23_data_and_pairings.npz")
        z = dict(np.load(p)); pr = z["perm_rand_s42"].copy(); pr[1] = pr[0]; z["perm_rand_s42"] = pr; np.savez(p, **z)
    elif args.mode == "overlap_pairing":
        p = os.path.join(dst, "manifests", "tasks23_data_and_pairings.npz")
        z = dict(np.load(p)); pp = z["perm_pose_s42"].copy()
        # Find two rows in same session with |dt| < 6000ms and swap target
        rids = [str(x).split("_") for x in z["anchor_row_ids"]]
        for i in range(len(rids) - 1):
            if rids[i][0] == rids[i + 1][0] and rids[i][1] == rids[i + 1][1] and abs(int(rids[i][2]) - int(rids[i + 1][2])) < 6000:
                pp[i] = i + 1; break
        z["perm_pose_s42"] = pp; np.savez(p, **z)
    elif args.mode == "weights":
        p = os.path.join(dst, "checkpoints", "E_vis_phys_future_distill_random_wrong_full_seed42.pt")
        ck = torch.load(p, map_location="cpu", weights_only=True)
        ck["enc"]["norm.weight"] = ck["enc"]["norm.weight"] + 0.5
        torch.save(ck, p)
    elif args.mode == "metrics":
        p = os.path.join(dst, "CMJ_PBB3CR2_TASKS23_RESULTS.json")
        d = json.load(open(p)); d["features"]["aa_hc160"]["controls"]["A_correct"]["at_correct_sel"]["u02_mse"] += 0.05
        json.dump(d, open(p, "w"), indent=2)

    # Invoke BLIND verifier (passes ONLY --artifact-dir!)
    proc = subprocess.run([sys.executable, "-u", VERIFIER, "--artifact-dir", dst])
    shutil.rmtree(dst, ignore_errors=True)
    if proc.returncode == 0:
        print(f"ERROR: corruption mode={args.mode} was NOT rejected!", file=sys.stderr)
        sys.exit(2)
    print(f"OK: blind verifier rejected artifact corruption mode={args.mode} exit={proc.returncode}")


if __name__ == "__main__":
    main()
