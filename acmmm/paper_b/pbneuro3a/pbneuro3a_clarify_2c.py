#!/usr/bin/env python3
"""Generate exact 2C reporting clarification (pooled vs participant ECE + transition-net accounting).

Reads historical 2C artifacts read-only; modifies NO historical 2C files.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import pbneuro3a_common as S  # noqa: E402
import pbneuro2c_common as P2C  # noqa: E402
import pbneuro1a_common as A  # noqa: E402


def main():
    ids = A.split_subject_ids()
    off_d = A.load_offsets_and_counts("dev_test", ids["dev_test"])[2]
    y_d = A.load_concat_labels("dev_test", ids["dev_test"]).astype(np.int64)
    res2c = json.loads((S.TWOC_PUBLIC / "PB_NEURO2C_RESULTS.json").read_text())

    ece_table = {}
    for fam in S.FAMILIES:
        ece_table[fam] = {}
        for tag in ("C", "H"):
            pooled_l, pmean_l = [], []
            for ck in S.CHECKPOINT_SEEDS:
                for ps in S.PROBE_SEEDS:
                    cz = np.load(S.TWOC_PRIVATE / "runs" / fam / "calibration" / f"ckpt_{ck}_seed_{ps}.npz")
                    pe, pm = S.ece_pooled_and_pmean(cz[f"cal_dev_{tag}"], y_d, off_d)
                    pooled_l.append(pe); pmean_l.append(pm)
            ece_table[fam][f"cal_{tag}"] = {
                "pooled_ece": float(np.mean(pooled_l)),
                "participant_mean_ece": float(np.mean(pmean_l)),
            }
        # Also MG arm
        pooled_l, pmean_l = [], []
        for ck in S.CHECKPOINT_SEEDS:
            for ps in S.PROBE_SEEDS:
                pd = np.load(S.TWOC_PRIVATE / "runs" / fam / "cal" / "MG" / f"ckpt_{ck}_seed_{ps}" / "predictions.npz")["dev_probs"]
                pe, pm = S.ece_pooled_and_pmean(pd, y_d, off_d)
                pooled_l.append(pe); pmean_l.append(pm)
        ece_table[fam]["cal_MG"] = {
            "pooled_ece": float(np.mean(pooled_l)),
            "participant_mean_ece": float(np.mean(pmean_l)),
        }

    net_table = {}
    for fam in S.FAMILIES:
        net_table[fam] = {}
        for arm in ("WAVG", "MG", "MU"):
            bs = res2c["families"][fam]["harmful_correction_diagnosis"][arm]["by_stability"]
            ov = bs["overall"]["mean_net"]
            st = bs["stable"]["mean_net"]
            tr = bs["transition"]["mean_net"]
            ob = bs["other_boundary"]["mean_net"]
            net_table[fam][arm] = {
                "overall_net": float(ov), "stable_net": float(st),
                "transition_net": float(tr), "other_boundary_net": float(ob),
                "sum_check_diff": float(abs((st + tr + ob) - ov)),
            }

    out = {
        "schema": "pbneuro2c-clarification-note-v1",
        "historical_artifacts_modified": False,
        "ece_clarification": (
            "In PB-NEURO-2C, Section 1 expert calibration reported pooled ECE across all 18,287 dev_test epochs "
            "(lower due to cross-subject averaging in bins), whereas Section 2 arm tables reported participant-mean "
            "ECE averaged across the 20 participants (higher due to finite-sample bin variance per night)."
        ),
        "ece_comparison": ece_table,
        "transition_net_clarification": (
            "overall_net = stable_net + transition_net + other_boundary_net. "
            "When stable_net + other_boundary_net is negative (e.g., GRU MG), transition_net exceeds overall_net."
        ),
        "net_decomposition": net_table,
    }
    (S.PUBLIC_OUT / "PB_NEURO2C_CLARIFICATION_NOTE.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
