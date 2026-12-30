#!/usr/bin/env python3
"""PB-B4A Blind Real-Artifact Corruption Suite.

Copies real persisted artifacts into temporary dirs, applies 7 targeted corruptions
(membership, timestamps, pairing, normalization, projections, targets, metrics),
runs the BLIND verifier (--artifact-dir only), and asserts exit code 1 on every one.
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
VERIFIER = os.path.join(THIS, "pbb4a_standalone_verify.py")
REAL_PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb4a"


def _copy_art(dst: str):
    os.makedirs(os.path.join(dst, "manifests"), exist_ok=True)
    shutil.copy2(os.path.join(REAL_PRIV, "results_full.json"), os.path.join(dst, "results_full.json"))
    for fn in os.listdir(os.path.join(REAL_PRIV, "manifests")):
        if fn.endswith(".npz"):
            shutil.copy2(os.path.join(REAL_PRIV, "manifests", fn), os.path.join(dst, "manifests", fn))


def _mut_npz(path: str, fn):
    d = dict(np.load(path, allow_pickle=False))
    fn(d)
    np.savez(path, **d)


def _mut_json(path: str, fn):
    d = json.load(open(path))
    fn(d)
    with open(path, "w") as f:
        json.dump(d, f)


def main():
    corruptions = {
        "membership": lambda dst: _mut_npz(
            os.path.join(dst, "manifests", "anchor_representations.npz"),
            lambda d: d.__setitem__("anchor_row_ids", np.where(np.arange(len(d["anchor_row_ids"])) == 0, "U0206_S0100_100000", d["anchor_row_ids"])),
        ),
        "timestamps": lambda dst: _mut_npz(
            os.path.join(dst, "manifests", "anchor_representations.npz"),
            lambda d: d.__setitem__("anchor_row_ids", np.where(np.arange(len(d["anchor_row_ids"])) == 1, d["anchor_row_ids"][0], d["anchor_row_ids"])),
        ),
        "pairing": lambda dst: _mut_npz(
            os.path.join(dst, "manifests", "pairing_manifests.npz"),
            lambda d: d["U0109_to_U0111_pose_wrong"].__setitem__(0, 0),
        ),
        "normalization": lambda dst: _mut_npz(
            os.path.join(dst, "manifests", "anchor_representations.npz"),
            lambda d: d["V1"].__setitem__((0, 0), d["V1"][0, 0] + 0.5),
        ),
        "projections": lambda dst: _mut_json(
            os.path.join(dst, "results_full.json"),
            lambda d: d["results"]["X0/V3"]["correct"]["folds_seed42"]["U0109->U0111"]["2B"]["test_corrs"].__setitem__(0, -d["results"]["X0/V3"]["correct"]["folds_seed42"]["U0109->U0111"]["2B"]["test_corrs"][0] + 0.25),
        ),
        "targets": lambda dst: _mut_npz(
            os.path.join(dst, "manifests", "anchor_representations.npz"),
            lambda d: d["d3"].__setitem__((0, 0), d["d3"][0, 0] + 1.0),
        ),
        "metrics": lambda dst: _mut_json(
            os.path.join(dst, "results_full.json"),
            lambda d: d["primary_predeclared"].__setitem__("correct_2A_mv_r2", d["primary_predeclared"]["correct_2A_mv_r2"] + 0.05),
        ),
    }

    report = {"schema": "pbb4a-corruption-receipt-v1", "results": {}}
    all_rejected = True
    with tempfile.TemporaryDirectory(prefix="pbb4a_corr_") as tmp:
        for name, mutate in corruptions.items():
            dst = os.path.join(tmp, name)
            _copy_art(dst)
            mutate(dst)
            proc = subprocess.run(
                [sys.executable, VERIFIER, "--artifact-dir", dst],
                capture_output=True, text=True,
            )
            rej = proc.returncode == 1
            all_rejected &= rej
            failed = []
            try:
                failed = json.loads(proc.stdout).get("failed", [])
            except Exception:
                pass
            report["results"][name] = {"exit_code": proc.returncode, "rejected": rej, "failed_checks": failed}
            print(f"[{name}] exit={proc.returncode} rejected={rej} failed={failed}")

    report["n_rejected"] = sum(1 for v in report["results"].values() if v["rejected"])
    report["n_total"] = len(corruptions)
    report["all_rejected"] = all_rejected
    out_p = os.path.join(THIS, "CMJ_PBB4A_CORRUPTION_RECEIPT.json")
    with open(out_p, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Corruptions rejected: {report['n_rejected']}/{report['n_total']}")
    sys.exit(0 if all_rejected else 1)


if __name__ == "__main__":
    main()
