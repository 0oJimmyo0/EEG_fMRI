#!/usr/bin/env python3
"""PB-B4A-R1 Blind 8-Mutation Corruption Suite.

Copies real artifacts to temp dirs, applies 8 targeted blind mutations:
  rank, c, pairing, normalization, projector, targets, bootstrap_strata, metrics.
Runs the blind zero-import verifier (--artifact-dir only) and asserts exit=1 on all 8.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import numpy as np

THIS = os.path.dirname(os.path.abspath(__file__))
VERIFIER = os.path.join(THIS, "pbb4ar1_standalone_verify.py")
REAL_PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb4ar1"
B4A_MAN = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb4a/manifests"


def _copy_art(dst: str):
    os.makedirs(os.path.join(dst, "manifests"), exist_ok=True)
    shutil.copy2(os.path.join(REAL_PRIV, "results_full.json"), os.path.join(dst, "results_full.json"))
    shutil.copy2(os.path.join(REAL_PRIV, "manifests", "pbb4ar1_oof.npz"), os.path.join(dst, "manifests", "pbb4ar1_oof.npz"))
    shutil.copy2(os.path.join(B4A_MAN, "pairing_manifests.npz"), os.path.join(dst, "manifests", "pairing_manifests_copy.npz"))


def _mut_json(path: str, fn):
    d = json.load(open(path))
    fn(d)
    with open(path, "w") as f:
        json.dump(d, f)


def _mut_npz(path: str, fn):
    d = dict(np.load(path, allow_pickle=False))
    fn(d)
    np.savez(path, **d)


def main():
    muts = {
        "rank": lambda dst: _mut_json(
            os.path.join(dst, "results_full.json"),
            lambda d: d["results"]["X0/V3"]["correct"]["folds_seed42"]["U0109->U0111"]["selected"]["S3"].__setitem__("k", 99),
        ),
        "c": lambda dst: _mut_json(
            os.path.join(dst, "results_full.json"),
            lambda d: d["results"]["X0/V3"]["correct"]["folds_seed42"]["U0109->U0111"]["selected"]["S3"].__setitem__("c", 9.99),
        ),
        "pairing": lambda dst: _mut_npz(
            os.path.join(dst, "manifests", "pairing_manifests_copy.npz"),
            lambda d: d["U0109_to_U0111_pose_wrong"].__setitem__(0, 0),
        ),
        "normalization": lambda dst: _mut_npz(
            os.path.join(dst, "manifests", "pbb4ar1_oof.npz"),
            lambda d: d["X0_V3_correct_direct_x"].__setitem__((0, 0), d["X0_V3_correct_direct_x"][0, 0] + 0.5),
        ),
        "projector": lambda dst: _mut_json(
            os.path.join(dst, "results_full.json"),
            lambda d: d["results"]["X0/V3"]["correct"]["folds_seed42"]["U0109->U0111"]["structured_ridge"].__setitem__("projector_idem_err", 1e-3),
        ),
        "targets": lambda dst: _mut_npz(
            os.path.join(dst, "manifests", "pbb4ar1_oof.npz"),
            lambda d: d["X0_V3_correct_S3"].__setitem__((0, 0), d["X0_V3_correct_S3"][0, 0] + 0.25),
        ),
        "bootstrap_strata": lambda dst: _mut_json(
            os.path.join(dst, "results_full.json"),
            lambda d: d["stratified_bootstrap_30s"]["X0/V3"]["S3_vs_S0_correct"]["stratum_counts"].__setitem__("U0109_S0100", 999),
        ),
        "metrics": lambda dst: _mut_json(
            os.path.join(dst, "results_full.json"),
            lambda d: d["results"]["X0/V3"]["correct"]["loss_avg_wmse"].__setitem__("S3", d["results"]["X0/V3"]["correct"]["loss_avg_wmse"]["S3"] + 0.05),
        ),
    }

    rep = {"schema": "pbb4ar1-corruption-receipt-v1", "results": {}}
    all_ok = True
    with tempfile.TemporaryDirectory(prefix="pbb4ar1_mut_") as tmp:
        for nm, fn in muts.items():
            dst = os.path.join(tmp, nm)
            _copy_art(dst)
            fn(dst)
            p = subprocess.run([sys.executable, VERIFIER, "--artifact-dir", dst], capture_output=True, text=True)
            rej = p.returncode == 1
            all_ok &= rej
            failed = []
            try:
                failed = json.loads(p.stdout).get("failed", [])
            except Exception:
                pass
            rep["results"][nm] = {"exit_code": p.returncode, "rejected": rej, "failed_checks": failed}
            print(f"[{nm}] exit={p.returncode} rejected={rej} failed={failed}")
    rep["n_rejected"] = sum(1 for v in rep["results"].values() if v["rejected"])
    rep["n_total"] = len(muts)
    rep["all_rejected"] = all_ok
    with open(os.path.join(THIS, "CMJ_PBB4AR1_CORRUPTION_RECEIPT.json"), "w") as f:
        json.dump(rep, f, indent=2)
    print(f"Mutations rejected: {rep['n_rejected']}/{rep['n_total']}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
