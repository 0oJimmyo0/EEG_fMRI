#!/usr/bin/env python3
"""Merge GRU + TCN private PB-NEURO-2C result JSONs into public aggregate tables."""
from __future__ import annotations

import csv
import json
from pathlib import Path

_HERE = Path(__file__).resolve().parent
PRIV = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbneuro2c")
PUB = _HERE


def _write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    fams = {}
    for fam in ("GRU", "TCN"):
        fams[fam] = json.loads((PRIV / "results" / f"{fam}_results.json").read_text())

    merged = {
        "schema": "pbneuro2c-results-v1",
        "head_level_crossfit_only_disclosure": (
            "Frozen upstream CMJ-0B encoders saw source_train participants during historical training; "
            "validation informed historical checkpoint selection. Cross-fitting is head-level only."
        ),
        "families": fams,
    }
    (PUB / "PB_NEURO2C_RESULTS.json").write_text(json.dumps(merged, indent=2))

    # 1. Expert calibration table
    exp_rows = []
    for fam, fd in fams.items():
        ec = fd["expert_calibration"]
        for mode in ("raw", "cal"):
            for tag, vals in ec[mode].items():
                exp_rows.append({"family": fam, "mode": mode, "expert": tag, **vals})
    _write_csv(PUB / "PB_NEURO2C_EXPERT_CALIBRATION_TABLE.csv", exp_rows)

    # 2. Main comparison table (raw + cal)
    comp_rows = []
    contr_rows = []
    op_rows = []
    for fam, fd in fams.items():
        for mode, md in fd["modes"].items():
            for arm, ad in md["arms"].items():
                for mk, s in ad["metrics"].items():
                    comp_rows.append({
                        "family": fam, "mode": mode, "arm": arm, "metric": mk,
                        "point": s["point"], "ci_low": s["ci_low"], "ci_high": s["ci_high"],
                        "pos": s["positive_participants"], "neg": s["negative_participants"], "tie": s["tie_participants"],
                        "seed_min": s["seed_min"], "seed_max": s["seed_max"],
                        "ckpt_min": s["checkpoint_min"], "ckpt_max": s["checkpoint_max"],
                    })
            for ckey, cdict in md["contrasts"].items():
                for mk, s in cdict.items():
                    contr_rows.append({
                        "family": fam, "mode": mode, "contrast": ckey, "metric": mk,
                        "delta": s["delta"], "ci_low": s["ci_low"], "ci_high": s["ci_high"],
                        "p_two_sided": s["p_two_sided_bootstrap"],
                        "p_holm_4_key": s.get("p_holm_4_key"),
                        "pos": s["positive_participants"], "neg": s["negative_participants"], "tie": s["tie_participants"],
                    })
            for arm, odict in md["operating_curves"].items():
                for _, od in odict.items():
                    op_rows.append({
                        "family": fam, "mode": mode, "arm": arm, "target": od["target"],
                        "val_coverage": od["val_coverage"], "val_mean_abs_res": od["val_mean_abs_res"],
                        "selected_delta_mean": od["selected_delta_mean"],
                        "dev_realized_fcr": od["dev_realized_fcr"], "dev_minus_target": od["dev_minus_target"],
                        "dev_abs_res": od["dev_abs_res"],
                        "primary_f1": od["metrics"]["primary_subject_macro_f1"]["point"],
                        "exact_recall": od["metrics"]["exact_transition_recall"]["point"],
                        "pm1_recall": od["metrics"]["one_to_one_recall"]["point"],
                        "stable_acc": od["metrics"]["stable_interior_accuracy"]["point"],
                    })
    _write_csv(PUB / "PB_NEURO2C_COMPARISON_TABLE.csv", comp_rows)
    _write_csv(PUB / "PB_NEURO2C_CONTRASTS_TABLE.csv", contr_rows)
    _write_csv(PUB / "PB_NEURO2C_OPERATING_TABLE.csv", op_rows)

    # 3. Ablation table
    abl_rows = []
    for fam, fd in fams.items():
        for obj, od in fd["ablations_calibrated"].items():
            for cfg, ad in od["arms"].items():
                f1 = ad["primary_subject_macro_f1"]
                abl_rows.append({
                    "family": fam, "objective": obj, "config": cfg,
                    "primary_f1": f1["point"], "ci_low": f1["ci_low"], "ci_high": f1["ci_high"],
                    "nll": ad["nll"]["point"], "brier": ad["brier"]["point"], "ece": ad["ece"]["point"],
                    "stable_acc": ad["stable_interior_accuracy"]["point"],
                    "trans_acc": ad["transition_epoch_accuracy"]["point"],
                    "fcr_per_h": ad["false_changes_per_hour"]["point"],
                })
    _write_csv(PUB / "PB_NEURO2C_ABLATION_TABLE.csv", abl_rows)

    # 4. Harmful correction & selectivity tables
    harm_rows = []
    sel_rows = []
    for fam, fd in fams.items():
        for arm, hd in fd["harmful_correction_diagnosis"].items():
            for stratum in ("by_stability", "by_disagreement", "by_h_margin", "by_modality_agreement", "by_gate_strength", "by_transition_pair"):
                for bkey, bd in hd[stratum].items():
                    harm_rows.append({"family": fam, "arm": arm, "stratum": stratum, "bin": bkey, **bd})
        for arm, sd in fd["selectivity_curves"].items():
            for _, vd in sd["fixed_thresholds"].items():
                sel_rows.append({
                    "family": fam, "arm": arm, "kind": "fixed_tau", "param": vd["tau"],
                    "dev_coverage": vd["dev_coverage"], "mean_corrected": vd["mean_corrected"],
                    "mean_introduced": vd["mean_introduced"], "mean_net": vd["mean_net"],
                    "primary_f1": vd["primary_f1"]["point"],
                    "fcr_per_h": vd["false_changes_per_hour"],
                    "exact_recall": vd["exact_transition_recall"],
                    "pm1_recall": vd["one_to_one_recall"],
                })
            for _, vd in sd["val_target_rates"].items():
                sel_rows.append({
                    "family": fam, "arm": arm, "kind": "val_target_rate", "param": vd["target_val_rate"],
                    "dev_coverage": vd["dev_realized_coverage"], "mean_corrected": vd["mean_corrected"],
                    "mean_introduced": vd["mean_introduced"], "mean_net": vd["mean_net"],
                    "primary_f1": vd["primary_f1"]["point"],
                    "fcr_per_h": vd["false_changes_per_hour"],
                    "exact_recall": vd["exact_transition_recall"],
                    "pm1_recall": vd["one_to_one_recall"],
                })
    _write_csv(PUB / "PB_NEURO2C_HARMFUL_CORRECTION_TABLE.csv", harm_rows)
    _write_csv(PUB / "PB_NEURO2C_SELECTIVITY_TABLE.csv", sel_rows)

    print(json.dumps({
        "status": "MERGE_COMPLETE",
        "expert_rows": len(exp_rows), "comp_rows": len(comp_rows), "contr_rows": len(contr_rows),
        "op_rows": len(op_rows), "abl_rows": len(abl_rows), "harm_rows": len(harm_rows), "sel_rows": len(sel_rows),
    }, indent=2))


if __name__ == "__main__":
    main()
