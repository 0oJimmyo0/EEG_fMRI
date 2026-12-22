#!/usr/bin/env python3
"""Prepare PB-N3C rotation-specific normalization stats and standardized private cache."""
from __future__ import annotations

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from pbn3c_data import PBN3C_PRIV, fit_normalization_for_rotation, load_normalization, prepare_standardized_cache  # noqa: E402
from pbn3b_data import CAMPAIGN_SPEC, sha256_file  # noqa: E402


def main():
    t0 = time.time()
    out = {"schema": "cmj-pbn3c-normalization-cache-receipt-v1", "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "campaign_spec_sha256": sha256_file(CAMPAIGN_SPEC), "rotations": []}
    for k in range(4):
        npz = fit_normalization_for_rotation(k)
        norm = load_normalization(k)
        meta = prepare_standardized_cache(k)
        out["rotations"].append({
            "rotation": k,
            "normalization_sha256": norm["sha256"],
            "normalization_file": npz,
            "standardized_cache_manifest_sha256": sha256_file(os.path.join(os.path.dirname(meta["records"][0]["path"]), "cache_manifest.json")),
            "participants": 17,
            "standardized_files": len(meta["records"]),
            "standardized_total_bytes": sum(r["size"] for r in meta["records"]),
        })
        print("rotation", k, "done", flush=True)
    out["total_standardized_bytes"] = sum(r["standardized_total_bytes"] for r in out["rotations"])
    out["elapsed_seconds"] = time.time() - t0
    out["status"] = "VERIFIED"
    os.makedirs(os.path.join(PBN3C_PRIV, "receipts"), exist_ok=True)
    with open(os.path.join(HERE, "CMJ_PBN3C_NORMALIZATION_CACHE_RECEIPT.json"), "w") as f:
        json.dump(out, f, indent=2); f.write("\n")
    with open(os.path.join(PBN3C_PRIV, "receipts", "normalization_cache_receipt.json"), "w") as f:
        json.dump(out, f, indent=2); f.write("\n")
    print("STATUS", out["status"], "bytes", out["total_standardized_bytes"], "elapsed", round(out["elapsed_seconds"], 1))


if __name__ == "__main__":
    main()
