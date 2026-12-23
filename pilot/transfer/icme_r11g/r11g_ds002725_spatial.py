#!/usr/bin/env python3
"""ICME-R11G ds002725 spatial wrapper (executes frozen R11B spatial stage verbatim).

Sets ICME_R11B_PRIVATE_ROOT to R11G private root so R11B private caches remain
untouched. Evaluates spatial_core_pass independently of the historical B360
support gate, then records exact B180/B270/B360 eligibility.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from r11g_common import PRIV, PRIV_R11B, check_freeze, support_budget_flags, utc  # noqa: E402

PY_SPATIAL = WT.parent / "env/neurobolt-f1a/bin/python"
SITK_PATH = WT.parent / "runs/icme-r8-internal/software/python"
R11B_SPATIAL = HERE.parent / "icme_r11b/r11b_spatial_stage.py"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias", required=True)
    args = ap.parse_args()
    alias = args.alias
    cfg, _ = check_freeze()
    if alias not in cfg["datasets"]["ds002725"]["unattempted_aliases"]:
        raise SystemExit(f"alias {alias} not permitted")

    order = json.loads((PRIV_R11B / "outputs/r11c_order_private.json").read_text())
    sub = order["participant_by_public_alias"][alias]
    pdir = PRIV / "payload/ds002725" / alias / sub
    if not pdir.exists():
        raise RuntimeError(f"payload missing for {alias}")

    env = os.environ.copy()
    env["ICME_R11B_PRIVATE_ROOT"] = str(PRIV)
    env["PYTHONPATH"] = str(SITK_PATH) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"

    cmd = [str(PY_SPATIAL), str(R11B_SPATIAL), "--alias", alias, "--scope", "ds002725", "--payload-dir", str(pdir)]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    sp_path = PRIV / "outputs/spatial" / alias / "spatial_metrics_private.json"
    if not sp_path.exists():
        raise RuntimeError(f"spatial metrics missing for {alias} (rc={proc.returncode}): {proc.stderr[-1000:]}")
    sp = json.loads(sp_path.read_text())
    eeg_m = json.loads((PRIV / "outputs/eeg" / alias / "eeg_stage_metrics_private.json").read_text())

    motion_ok = bool(sp["motion_qc"]["all_pass"])
    reg_ok = bool(sp["registration_qc"]["all_pass"])
    roi_ok = bool(sp.get("roi_metrics") is not None and sp.get("independent_ls_recompute", {}).get("status") == "verified")
    nuis_ok = bool(sp.get("nuisance_info") is not None and sp["nuisance_info"].get("residual_finite", False))
    spatial_core_pass = bool(motion_ok and reg_ok and roi_ok and nuis_ok)
    sig_ok = bool(eeg_m.get("signal_integrity_pass", False))
    longest = int(sp["support_qc"]["primary"]["longest_contiguous_valid_frames"])
    bflags = support_budget_flags(longest)
    elig = {
        "B180": bool(sig_ok and spatial_core_pass and bflags["B180"]["N3_60"]),
        "B270": bool(sig_ok and spatial_core_pass and bflags["B270"]["N3_90"]),
        "B360": bool(sig_ok and spatial_core_pass and bflags["B360"]["N3_120"]),
    }

    pub = {
        "schema": "icme-r11g-ds002725-spatial-public-v1",
        "alias": alias, "created_utc": utc(),
        "n_volumes_analyzed": sp["n_volumes_analyzed"],
        "n_interior_frames": sp["n_interior_frames"],
        "motion_pass": motion_ok, "registration_pass": reg_ok,
        "roi_ls_verified": roi_ok, "nuisance_finite": nuis_ok,
        "nuisance_rank": sp["nuisance_info"]["rank"] if sp.get("nuisance_info") else None,
        "nuisance_columns": sp["nuisance_info"]["columns"] if sp.get("nuisance_info") else None,
        "spatial_core_pass": spatial_core_pass,
        "signal_integrity_pass": sig_ok,
        "longest_contiguous_valid_frames": longest,
        "support": bflags,
        "eligible_by_budget": elig,
        "r11b_wrapper_rc": int(proc.returncode),
        "wall_seconds": round(float(sp.get("wall_seconds", 0.0)), 2),
    }
    pubdir = HERE / "results/ds002725"
    pubdir.mkdir(parents=True, exist_ok=True)
    (pubdir / f"SPATIAL_{alias}.json").write_text(json.dumps(pub, indent=2, sort_keys=True) + "\n")
    (PRIV / "outputs/spatial" / alias / "r11g_eligibility_private.json").write_text(json.dumps(pub, indent=2) + "\n")
    print(json.dumps({"alias": alias, "spatial_core": spatial_core_pass, "longest": longest, "elig": elig, "wall_s": pub["wall_seconds"]}))


if __name__ == "__main__":
    main()
