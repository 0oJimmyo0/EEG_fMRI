#!/usr/bin/env python3
"""PB-B5A-R1 Blind 7-Mutation Corruption Suite.

Covers: covariance, inner_fold_leakage, selection, masks, horizon_timestamps, orders, metrics.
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
VERIFIER = os.path.join(THIS, "pbb5ar1_standalone_verify.py")
REAL_PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb5ar1"
B5A_MAN = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb5a/manifests"


def _copy_art(dst: str):
    os.makedirs(os.path.join(dst, "manifests"), exist_ok=True)
    shutil.copy2(os.path.join(REAL_PRIV, "results_full.json"), os.path.join(dst, "results_full.json"))
    for fn in ["pbb5ar1_priors.npz", "pbb5ar1_all_orders.npz", "pbb5ar1_surfaces.npz"]:
        shutil.copy2(os.path.join(REAL_PRIV, "manifests", fn), os.path.join(dst, "manifests", fn))
    shutil.copy2(os.path.join(B5A_MAN, "budget_orders.npz"), os.path.join(dst, "manifests", "budget_orders_copy.npz"))


def _mj(p, fn):
    d = json.load(open(p)); fn(d); json.dump(d, open(p, "w"))


def _mn(p, fn):
    d = dict(np.load(p, allow_pickle=False)); fn(d); np.savez(p, **d)


def main():
    muts = {
        "covariance": lambda dst: _mn(os.path.join(dst, "manifests", "pbb5ar1_priors.npz"), lambda d: d["S_pred_3"].__setitem__((0, 0), d["S_pred_3"][0, 0] + 0.5)),
        "inner_fold_leakage": lambda dst: _mn(os.path.join(dst, "manifests", "pbb5ar1_all_orders.npz"), lambda d: d["bfull_s42_F_anchor_repaired"].__setitem__((0, 0), d["bfull_s42_F_anchor_repaired"][0, 0] + 0.15)),
        "selection": lambda dst: _mj(os.path.join(dst, "results_full.json"), lambda d: d["budgets"]["full"]["selected_seed42"]["D_total"]["U0109->U0111"]["selected"].__setitem__("tau", 0.99 if d["budgets"]["full"]["selected_seed42"]["D_total"]["U0109->U0111"]["selected"]["tau"] != 0.99 else 0.0)),
        "masks": lambda dst: _mn(os.path.join(dst, "manifests", "pbb5ar1_all_orders.npz"), lambda d: d["b1024_s666_D_total"].__setitem__((0, 0), d["b1024_s666_D_total"][0, 0] + 0.25)),
        "horizon_timestamps": lambda dst: _mn(os.path.join(dst, "manifests", "pbb5ar1_priors.npz"), lambda d: d["anc_d1"].__setitem__((0, 0), d["anc_d1"][0, 0] + 0.5)),
        "orders": lambda dst: _mn(os.path.join(dst, "manifests", "budget_orders_copy.npz"), lambda d: d["U0109_s42"].__setitem__(1, d["U0109_s42"][0])),
        "metrics": lambda dst: _mj(os.path.join(dst, "results_full.json"), lambda d: d["budgets"]["full"]["loss_avg_wmse"].__setitem__("D_total", d["budgets"]["full"]["loss_avg_wmse"]["D_total"] + 0.05)),
    }
    rep = {"schema": "pbb5ar1-corruption-receipt-v1", "results": {}}
    all_ok = True
    with tempfile.TemporaryDirectory(prefix="pbb5ar1_mut_") as tmp:
        for nm, fn in muts.items():
            dst = os.path.join(tmp, nm); _copy_art(dst); fn(dst)
            p = subprocess.run([sys.executable, VERIFIER, "--artifact-dir", dst], capture_output=True, text=True)
            rej = p.returncode == 1; all_ok &= rej
            failed = json.loads(p.stdout).get("failed", []) if p.stdout.strip().startswith("{") else []
            rep["results"][nm] = {"exit_code": p.returncode, "rejected": rej, "failed_checks": failed}
            print(f"[{nm}] exit={p.returncode} rejected={rej} failed={failed}")
    rep["n_rejected"] = sum(1 for v in rep["results"].values() if v["rejected"])
    rep["n_total"] = len(muts); rep["all_rejected"] = all_ok
    json.dump(rep, open(os.path.join(THIS, "CMJ_PBB5AR1_CORRUPTION_RECEIPT.json"), "w"), indent=2)
    print(f"Mutations rejected: {rep['n_rejected']}/{rep['n_total']}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
