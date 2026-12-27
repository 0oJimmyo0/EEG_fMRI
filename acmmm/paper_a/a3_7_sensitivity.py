"""A3-7 post-hoc exploratory sensitivity (not part of frozen primary decision).

Checks stronger matched controls that additionally match on latent_A_add,
latent_S_BROJA, probe accuracies/MIs, joint Bayes accuracy and joint MI.
This was added after the frozen primary analysis and is explicitly
exploratory; it does not alter the frozen Gate-3 decision or receipt.
"""
from __future__ import annotations

import csv
import json
import os
import numpy as np

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PAPER = os.path.join(WORKTREE, "acmmm", "paper_a")
CSV = os.path.join(PAPER, "A3_7_SYNTHETIC_EVIDENCE.csv")
OUT = os.path.join(PAPER, "receipts", "A3_7_SYNTHETIC_SENSITIVITY_RECEIPT.json")

FULL = ["latent_A_add", "latent_S_BROJA", "probe_acc1", "probe_acc2",
        "MI_R1_Y", "MI_R2_Y", "joint_bayes_acc", "MI_R1R2_Y"]


def main():
    rows = []
    with open(CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["orbit_id"] = int(r["orbit_id"]); r["orientation"] = int(r["orientation"])
            for k in FULL + ["A_repr"]:
                r[k] = float(r[k])
            rows.append(r)
    # dedup by canonical channel signature per ordered task
    uniq = {}
    for r in rows:
        uniq[(r["orbit_id"], r["orientation"], r["channel_signature"])] = r
    U = list(uniq.values())
    D = np.array([[r[k] for k in FULL] for r in U], dtype=float)
    A = np.array([r["A_repr"] for r in U], dtype=float)
    task = [(r["orbit_id"], r["orientation"]) for r in U]
    out = {"n_unique": len(U), "matching_vector": FULL, "results": {}}
    for tol in (0.005, 0.01, 0.02):
        count = 0; count_sep = 0; max_sep = 0.0; examples = []
        for i in range(len(U)):
            dif = np.max(np.abs(D[i + 1:] - D[i]), axis=1)
            ok = np.where(dif <= tol)[0] + i + 1
            if not ok.size:
                continue
            count += int(ok.size)
            sep = np.abs(A[ok] - A[i])
            mask = sep >= 0.01
            count_sep += int(mask.sum())
            for idx in np.where(mask)[0]:
                j = int(ok[idx])
                if sep[idx] > max_sep:
                    max_sep = float(sep[idx])
                if len(examples) < 5:
                    examples.append({
                        "left": {"orbit_id": U[i]["orbit_id"], "orientation": U[i]["orientation"],
                                 "channel": U[i]["channel_label"], "A_repr": U[i]["A_repr"]},
                        "right": {"orbit_id": U[j]["orbit_id"], "orientation": U[j]["orientation"],
                                  "channel": U[j]["channel_label"], "A_repr": U[j]["A_repr"]},
                        "max_diag_abs_diff": float(np.max(np.abs(D[j] - D[i]))),
                        "abs_delta_A": float(sep[idx])})
        out["results"][str(tol)] = {"pairs_within_tol": count,
                                    "pairs_within_tol_and_A_sep_ge_0.01": count_sep,
                                    "max_abs_delta_A": max_sep,
                                    "examples": examples}
    out["schema_version"] = "paper_a_a3_7_sensitivity_v1"
    out["status"] = "A3_7_POSTHOC_SENSITIVITY_EXPLORATORY"
    out["note"] = "Post-hoc exploratory analysis; frozen primary Gate-3 decision unchanged (INSUFFICIENT_IDENTIFIABILITY)."
    json.dump(out, open(OUT, "w"), indent=2, sort_keys=True)
    print(json.dumps({t: {k: v for k, v in res.items() if k != "examples"} for t, res in out["results"].items()}, indent=2))


if __name__ == "__main__":
    main()
