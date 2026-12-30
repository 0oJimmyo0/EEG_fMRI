#!/usr/bin/env python3
"""PB-B5A Blind 6-Mutation Corruption Suite.

Covers: leakage (budget_orders), covariance, rotation, masks (missing/corrupted OOF),
selection (alpha/tau), and metrics. Runs blind verifier (--artifact-dir only).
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
VERIFIER = os.path.join(THIS, "pbb5a_standalone_verify.py")
REAL_PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb5a"


def _copy_art(dst: str):
    os.makedirs(os.path.join(dst, "manifests"), exist_ok=True)
    shutil.copy2(os.path.join(REAL_PRIV, "results_full.json"), os.path.join(dst, "results_full.json"))
    for fn in ["frozen_priors.npz", "budget_orders.npz", "pbb5a_oof.npz"]:
        shutil.copy2(os.path.join(REAL_PRIV, "manifests", fn), os.path.join(dst, "manifests", fn))


def _mut_json(p, fn):
    d = json.load(open(p))
    fn(d)
    with open(p, "w") as f:
        json.dump(d, f)


def _mut_npz(p, fn):
    d = dict(np.load(p, allow_pickle=False))
    fn(d)
    np.savez(p, **d)


def main():
    muts = {
        "leakage": lambda dst: _mut_npz(
            os.path.join(dst, "manifests", "budget_orders.npz"),
            lambda d: d["U0109_s42"].__setitem__(slice(0, 64), np.arange(64)),
        ),
        "covariance": lambda dst: _mut_npz(
            os.path.join(dst, "manifests", "frozen_priors.npz"),
            lambda d: d["S_src"].__setitem__((0, 0), d["S_src"][0, 0] + 0.5),
        ),
        "rotation": lambda dst: _mut_npz(
            os.path.join(dst, "manifests", "frozen_priors.npz"),
            lambda d: d["S_rot_s42"].__setitem__((0, 0), d["S_rot_s42"][0, 0] + 0.25),
        ),
        "masks": lambda dst: _mut_npz(
            os.path.join(dst, "manifests", "pbb5a_oof.npz"),
            lambda d: d["bfull_D_src_full"].__setitem__((0, 0), d["bfull_D_src_full"][0, 0] + 0.2),
        ),
        "selection": lambda dst: _mut_json(
            os.path.join(dst, "results_full.json"),
            lambda d: d["budgets"]["full"]["selected_seed42"]["D_src_full"]["U0109->U0111"].__setitem__("tau", 0.99 if d["budgets"]["full"]["selected_seed42"]["D_src_full"]["U0109->U0111"]["tau"] != 0.99 else 0.0),
        ),
        "metrics": lambda dst: _mut_json(
            os.path.join(dst, "results_full.json"),
            lambda d: d["budgets"]["full"]["loss_avg_wmse"].__setitem__("D_src_full", d["budgets"]["full"]["loss_avg_wmse"]["D_src_full"] + 0.05),
        ),
    }

    rep = {"schema": "pbb5a-corruption-receipt-v1", "results": {}}
    all_ok = True
    with tempfile.TemporaryDirectory(prefix="pbb5a_mut_") as tmp:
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
    with open(os.path.join(THIS, "CMJ_PBB5A_CORRUPTION_RECEIPT.json"), "w") as f:
        json.dump(rep, f, indent=2)
    print(f"Mutations rejected: {rep['n_rejected']}/{rep['n_total']}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
