"""A3-10A resource accounting receipt."""
from __future__ import annotations

import hashlib
import json
import os
import time

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PRIV = os.path.join(DATA, "paper_a-a3_10a")
OUT = os.path.join(R, "A3_10A_RESOURCE_ACCOUNTING_RECEIPT.json")


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dir_stats(root):
    files = []
    total = 0
    for base, _, names in os.walk(root):
        for n in sorted(names):
            p = os.path.join(base, n)
            sz = os.path.getsize(p)
            total += sz
            files.append({"path": os.path.relpath(p, root), "bytes": sz, "sha256": sha_file(p)})
    return total, files


def main():
    t0 = time.time(); c0 = time.process_time()
    const = json.load(open(os.path.join(R, "A3_10A_CONSTRUCTION_RECEIPT.json")))
    synth = json.load(open(os.path.join(R, "A3_10A_SYNTHETIC_RECEIPT.json")))
    ver = json.load(open(os.path.join(R, "A3_10A_VERIFY_RECEIPT.json")))
    priv_bytes, priv_files = dir_stats(PRIV) if os.path.isdir(PRIV) else (0, [])
    pub_files = []
    for folder, prefixes in ((P, ("A3_10A_", "a3_10a_")), (R, ("A3_10A_",))):
        for fn in sorted(os.listdir(folder)):
            if fn == os.path.basename(OUT):
                continue
            if any(fn.startswith(pref) for pref in prefixes):
                path = os.path.join(folder, fn)
                if os.path.isfile(path):
                    pub_files.append({"path": os.path.relpath(path, WORKTREE), "bytes": os.path.getsize(path), "sha256": sha_file(path)})
    pub_bytes = sum(x["bytes"] for x in pub_files)
    # measured CPU from receipts plus conservative allowance for freeze/reports/failed attempts
    measured = {
        "freeze_est_s": 1.0,
        "construct_final_cpu_s": float(const["cpu_s"]),
        "construct_first_failed_attempt_cpu_s": 101.179234026,
        "synthetic_cpu_s": float(synth["cpu_s"]),
        "verify_final_cpu_s": float(ver["cpu_s"]),
        "verify_first_failed_attempt_cpu_s": 3.4001867069999997,
        "reports_and_this_script_est_s": 2.0,
    }
    measured_total_s = sum(measured.values())
    measured_core_h = measured_total_s / 3600.0
    conservative_core_h = 0.10
    receipt = {
        "schema_version": "paper_a_a3_10a_resource_accounting_receipt_v1",
        "status": "A3_10A_RESOURCES_RECORDED",
        "date": "2026-12-28",
        "scope": {"cpu_only": True, "gpu_hours": 0.0, "model_training_runs": 0, "new_outcome_scoring": 0,
                  "downloads": 0, "installs": 0, "backbone_extraction": 0, "sealed_access": False,
                  "historical_modification": False},
        "private_stage": {
            "label": "private:paper_a-a3_10a", "root_name": "paper_a-a3_10a",
            "total_bytes": int(priv_bytes), "total_mib": round(priv_bytes / (1024 * 1024), 6),
            "n_files": len(priv_files), "files": priv_files,
            "contents": "inventory_private_v1.json (nested selections, background groups, 90 schedules) and certificates_private_v1.json (item1 audit, certificates); no new feature arrays/datasets/media copied.",
        },
        "public_new_files": {
            "total_bytes_excluding_this_receipt": int(pub_bytes),
            "n_files": len(pub_files), "files": pub_files,
            "note": "governance edits to MEMORY.md/AGENTS.md/planning are tracked separately in Git diff and are not counted as new experiment artifacts here.",
        },
        "cpu_accounting": {
            "measured_breakdown_s": measured,
            "measured_total_cpu_s": float(measured_total_s),
            "measured_total_core_h": float(measured_core_h),
            "conservative_reported_core_h": float(conservative_core_h),
            "note": "Includes first failed construction/verifier attempts preserved in A3_10A_FAILURE_LOG.md; freeze/report allowances conservative.",
        },
        "resource_estimate_future_contract": {
            "fuse2_runs": 360, "add2_control_runs_if_authorized": 360,
            "epochs_per_run": 20, "fuse2_epochs": 7200, "both_arms_epochs": 14400,
            "historical_cpu_s_per_epoch_range": [0.47425, 0.54048],
            "fuse2_estimated_core_h": 1.10, "both_arms_estimated_core_h": 2.20,
            "recommended_cpu_core_h_cap": 4.0, "gpu_hours": 0.0,
            "private_storage_estimate_gib": {"fuse2_only": 0.70, "both_arms": 1.40},
            "recommended_storage_gib_cap": 3.0,
            "note": "Estimate only; separate approval and freeze required before any training/scoring.",
        },
        "elapsed_s": time.time() - t0, "cpu_s": time.process_time() - c0,
    }
    json.dump(receipt, open(OUT, "w"), indent=2, sort_keys=True)
    print(json.dumps({"status": receipt["status"], "private_bytes": priv_bytes, "private_files": len(priv_files),
                      "public_bytes": pub_bytes, "public_files": len(pub_files),
                      "measured_cpu_s": measured_total_s, "measured_core_h": measured_core_h}, indent=1))


if __name__ == "__main__":
    main()
