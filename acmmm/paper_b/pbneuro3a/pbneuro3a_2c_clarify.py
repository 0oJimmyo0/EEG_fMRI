#!/usr/bin/env python3
"""Generate PB-NEURO-2C clarification note (pooled vs participant-mean ECE & transition-net accounting).

Reads historical 2C artifacts ONLY (zero modification to any historical 2C file).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import pbneuro3a_common as C  # noqa: E402
import pbneuro2c_common as P2C  # noqa: E402
import pbneuro2b_common as P2B  # noqa: E402
import pbneuro1a_common as A1  # noqa: E402


def main():
    ids = A1.split_subject_ids()
    offsets = A1.load_offsets_and_counts("dev_test", ids["dev_test"])[2]
    labels = A1.load_concat_labels("dev_test", ids["dev_test"]).astype(np.int64)
    onsets = A1.load_onsets_concat("dev_test", ids["dev_test"])
    trans, stable, _ = P2B.epoch_stability_masks(labels, onsets, offsets)
    other = (~trans) & (~stable)
    run_keys = [(ck, ps) for ck in C.CHECKPOINT_SEEDS for ps in C.PROBE_SEEDS]

    lines = [
        "# PB-NEURO-2C Clarification Note — Pooled vs Participant-Mean ECE & Transition-Net Accounting",
        "",
        "Historical 2C files under `acmmm/paper_b/pbneuro2c/` are preserved untouched.",
        "",
        "## 1. Pooled ECE vs Participant-Mean ECE (2C calibrated, `dev_test` 20 participants, 15 paired runs)",
        "",
        "In 2C Section 1 (expert table), ECE was computed **pooled** across all 18,287 `dev_test` epochs. "
        "In 2C Section 2 (arm comparison table), ECE was computed **per participant** and averaged across the 20 participants. "
        "Because 15-bin finite-sample ECE is upward biased on smaller per-participant counts (~914 epochs vs 18,287 pooled), "
        "participant-mean ECE is systematically higher than pooled ECE. Both are tabulated side-by-side below:",
        "",
        "| Family | Arm | Pooled ECE | Participant-Mean ECE | Difference (Part−Pool) |",
        "|---|---|---:|---:|---:|",
    ]
    clar = {"ece": {}, "net_accounting": {}}
    for fam in ("GRU", "TCN"):
        clar["ece"][fam] = {}
        clar["net_accounting"][fam] = {}
        h_preds = {}
        for ck, ps in run_keys:
            h_preds[(ck, ps)] = np.load(C.TWOC_PRIVATE / "runs" / fam / "cal" / "H" / f"ckpt_{ck}_seed_{ps}" / "predictions.npz")["dev_probs"]
        for arm in ("C", "H", "AVG", "WAVG", "G", "MG", "MU", "add_dis_conf"):
            pooled_l, part_l = [], []
            net_ov, net_st, net_tr, net_ob = [], [], [], []
            for ck, ps in run_keys:
                if arm == "add_dis_conf":
                    p = np.load(C.TWOC_PRIVATE / "runs" / fam / "ablations" / "MG" / "add_dis_conf" / f"ckpt_{ck}_seed_{ps}" / "predictions.npz")["dev_probs"]
                else:
                    p = np.load(C.TWOC_PRIVATE / "runs" / fam / "cal" / arm / f"ckpt_{ck}_seed_{ps}" / "predictions.npz")["dev_probs"]
                pooled_l.append(P2C.ece_multiclass(p, labels))
                pe = [P2C.ece_multiclass(p[int(offsets[i]):int(offsets[i + 1])], labels[int(offsets[i]):int(offsets[i + 1])])
                      for i in range(len(offsets) - 1)]
                part_l.append(float(np.mean(pe)))
                if arm in ("WAVG", "MG", "MU", "add_dis_conf"):
                    ph = h_preds[(ck, ps)].argmax(1)
                    pa = p.argmax(1)
                    def _net(m):
                        return int(np.sum((ph != labels) & (pa == labels) & m)) - int(np.sum((ph == labels) & (pa != labels) & m))
                    net_ov.append(_net(np.ones(len(labels), dtype=bool)))
                    net_st.append(_net(stable))
                    net_tr.append(_net(trans))
                    net_ob.append(_net(other))
            pe_v = float(np.mean(pooled_l))
            pa_v = float(np.mean(part_l))
            lines.append(f"| {fam} | {arm} | {pe_v:.4f} | {pa_v:.4f} | {pa_v - pe_v:+.4f} |")
            clar["ece"][fam][arm] = {"pooled_ece": pe_v, "participant_mean_ece": pa_v}
            if arm in ("WAVG", "MG", "MU", "add_dis_conf"):
                clar["net_accounting"][fam][arm] = {
                    "overall_net": float(np.mean(net_ov)),
                    "stable_net": float(np.mean(net_st)),
                    "transition_net": float(np.mean(net_tr)),
                    "other_boundary_net": float(np.mean(net_ob)),
                }

    lines += [
        "",
        "## 2. Exact Net-Correction Partition (`overall = stable + transition + other_boundary`, mean/run vs `H`)",
        "",
        "| Family | Arm | Overall Net | Stable Interior Net | Transition Net | Other Boundary Net | Check Sum |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for fam in ("GRU", "TCN"):
        for arm, d in clar["net_accounting"][fam].items():
            s = d["stable_net"] + d["transition_net"] + d["other_boundary_net"]
            lines.append(
                f"| {fam} | {arm} | {d['overall_net']:+.1f} | {d['stable_net']:+.1f} | "
                f"{d['transition_net']:+.1f} | {d['other_boundary_net']:+.1f} | {s:+.1f} |"
            )

    (C.PUBLIC_OUT / "PB_NEURO2C_CLARIFICATION_NOTE.md").write_text("\n".join(lines) + "\n")
    (C.PUBLIC_OUT / "PB_NEURO2C_CLARIFICATION.json").write_text(json.dumps(clar, indent=2))
    print(json.dumps({"status": "CLARIFICATION_COMPLETE"}, indent=2))


if __name__ == "__main__":
    main()
