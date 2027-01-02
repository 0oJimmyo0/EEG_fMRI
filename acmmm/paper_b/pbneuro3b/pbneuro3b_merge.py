#!/usr/bin/env python3
"""Merge PB-NEURO-3B Stage 1-3 and Stage 4 results into public-safe JSON and CSV tables."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import pbneuro3b_common as C  # noqa: E402


def _write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    C.verify_protocol_3b()
    s1_by_ck = {
        ck: json.loads((C.PRIVATE_OUT / "predictors" / f"ckpt_{ck}" / "stage1_summary.json").read_text())
        for ck in C.CHECKPOINT_SEEDS
    }
    fam_res = {
        fam: json.loads((C.PRIVATE_OUT / "results" / f"{fam}_results.json").read_text())
        for fam in C.EXPERT_FAMILIES
    }

    # 1. Prediction table (averaged across 3 checkpoints)
    pred_rows = []
    for K in C.K_LIST:
        kk = f"K{K}"
        for pname in C.PREDICTOR_NAMES:
            for sp in ("validation", "dev_test"):
                mses = [s1_by_ck[ck]["stage1"][kk][pname][sp]["mean"]["mse"] for ck in C.CHECKPOINT_SEEDS]
                coss = [s1_by_ck[ck]["stage1"][kk][pname][sp]["mean"]["cosine"] for ck in C.CHECKPOINT_SEEDS]
                sk0 = [s1_by_ck[ck]["stage1"][kk][pname][sp]["mean"]["skill_vs_p0"] for ck in C.CHECKPOINT_SEEDS]
                sk2 = [s1_by_ck[ck]["stage1"][kk][pname][sp]["mean"]["skill_vs_p2"] for ck in C.CHECKPOINT_SEEDS]
                vr = [s1_by_ck[ck]["stage1"][kk][pname][sp]["mean"]["var_ratio"] for ck in C.CHECKPOINT_SEEDS]
                erp = [s1_by_ck[ck]["stage1"][kk][pname][sp]["mean"]["eff_rank_pred"] for ck in C.CHECKPOINT_SEEDS]
                ert = [s1_by_ck[ck]["stage1"][kk][pname][sp]["mean"]["eff_rank_target"] for ck in C.CHECKPOINT_SEEDS]
                row = {
                    "K": K, "predictor": pname, "split": sp, "scope": "MEAN_4MOD",
                    "mse": float(np.mean(mses)), "cosine": float(np.mean(coss)),
                    "skill_vs_p0": float(np.mean(sk0)), "skill_vs_p2": float(np.mean(sk2)),
                    "var_ratio": float(np.mean(vr)), "eff_rank_pred": float(np.mean(erp)), "eff_rank_target": float(np.mean(ert)),
                    "mse_stable": "", "mse_transition": "", "mse_common": "",
                }
                pred_rows.append(row)
                for mn in C.MODALITIES:
                    pm = [s1_by_ck[ck]["stage1"][kk][pname][sp]["per_mod"][mn] for ck in C.CHECKPOINT_SEEDS]
                    pred_rows.append({
                        "K": K, "predictor": pname, "split": sp, "scope": mn,
                        "mse": float(np.mean([x["mse"] for x in pm])),
                        "cosine": float(np.mean([x["cosine"] for x in pm])),
                        "skill_vs_p0": float(np.mean([x["skill_vs_p0"] for x in pm])),
                        "skill_vs_p2": float(np.mean([x["skill_vs_p2"] for x in pm])),
                        "var_ratio": float(np.mean([x["var_ratio"] for x in pm])),
                        "eff_rank_pred": float(np.mean([x["eff_rank_pred"] for x in pm])),
                        "eff_rank_target": float(np.mean([x["eff_rank_target"] for x in pm])),
                        "mse_stable": float(np.mean([x.get("mse_stable", float("nan")) for x in pm])),
                        "mse_transition": float(np.mean([x.get("mse_transition", float("nan")) for x in pm])),
                        "mse_common": float(np.mean([x.get("mse_common", float("nan")) for x in pm])),
                    })
    _write_csv(C.PUBLIC_OUT / "PB_NEURO3B_PREDICTION_TABLE.csv", pred_rows)

    # 2. Geometry table (averaged across 3 checkpoints x 5 seeds per anchor draw)
    geom_rows = []
    controls = ("paired_pred", "raw_current", "ordinary_diff", "shuffled_anchor", "participant_perm", "stage_cond_perm")
    for aseed in C.ANCHOR_DRAW_SEEDS:
        ak = f"anchor_{aseed}"
        for sp in ("validation", "dev_test"):
            for ctrl in controls:
                for st in ("all", "stable", "transition"):
                    vals_m, vals_a = [], []
                    for ck in C.CHECKPOINT_SEEDS:
                        for ps in C.PROBE_SEEDS:
                            sk = f"seed_{ps}"
                            if sk in s1_by_ck[ck]["geometry_sensitivity"]:
                                ent = s1_by_ck[ck]["geometry_sensitivity"][sk][ak][sp][ctrl][st]
                                if ent["mean"] is not None:
                                    vals_m.append(ent["mean"])
                                    vals_a.append(ent["abs_mean"])
                    geom_rows.append({
                        "anchor_seed": aseed, "split": sp, "control": ctrl, "stratum": st,
                        "mean_cos": float(np.mean(vals_m)) if vals_m else None,
                        "abs_mean_cos": float(np.mean(vals_a)) if vals_a else None,
                        "n_runs": len(vals_m),
                    })
    _write_csv(C.PUBLIC_OUT / "PB_NEURO3B_GEOMETRY_TABLE.csv", geom_rows)

    # 3. Downstream 5-class table
    down_rows = []
    for fam in C.EXPERT_FAMILIES:
        for arm in C.PROBE_ARMS:
            s = fam_res[fam]["stage_arms"][arm]
            down_rows.append({
                "family": fam, "arm": arm,
                "f1": s["primary_subject_macro_f1"]["mean"],
                "f1_ci_low": s["primary_subject_macro_f1"]["ci_low"],
                "f1_ci_high": s["primary_subject_macro_f1"]["ci_high"],
                "nll": s["nll"]["mean"],
                "brier": s["brier"]["mean"],
                "stable_acc": s["stable_interior_acc"]["mean"],
                "trans_acc": s["transition_epoch_acc"]["mean"],
                "exact_trans_recall": s["exact_transition_recall"]["mean"],
                "one_to_one_recall": s["one_to_one_recall"]["mean"],
                "false_changes_per_hour": s["false_changes_per_hour"]["mean"],
                "run1_recall": s["run1_epoch_recall"]["mean"],
                "run2_recall": s["run2_epoch_recall"]["mean"],
            })
    _write_csv(C.PUBLIC_OUT / "PB_NEURO3B_DOWNSTREAM_TABLE.csv", down_rows)

    # 4. Contrasts table
    con_rows = []
    for fam in C.EXPERT_FAMILIES:
        for cname, cval in fam_res[fam]["contrasts"].items():
            f1c = cval["primary_subject_macro_f1"]
            nllc = cval["nll"]
            con_rows.append({
                "family": fam, "contrast": cname,
                "delta_f1": f1c["delta"], "ci_low": f1c["ci_low"], "ci_high": f1c["ci_high"],
                "raw_p": f1c["raw_p"], "holm3_p": f1c.get("holm3_p", ""),
                "pos": f1c["pos"], "neg": f1c["neg"], "tie": f1c["tie"],
                "part_min": f1c["participant_min"], "part_median": f1c["participant_median"], "part_max": f1c["participant_max"],
                "delta_nll": nllc["delta"],
            })
    _write_csv(C.PUBLIC_OUT / "PB_NEURO3B_CONTRASTS_TABLE.csv", con_rows)

    # 5. Binary probes table
    bin_rows = []
    for fam in C.EXPERT_FAMILIES:
        for task, arms_d in fam_res[fam]["binary_probes"].items():
            for arm in C.PROBE_ARMS:
                m = arms_d[arm]
                bin_rows.append({
                    "family": fam, "task": task, "arm": arm,
                    "auroc": m["auroc"], "auprc": m["auprc"],
                    "brier": m["brier"], "nll": m["nll"],
                    "pos_rate": m["pos_rate"], "n": m["n"],
                })
    _write_csv(C.PUBLIC_OUT / "PB_NEURO3B_BINARY_PROBES_TABLE.csv", bin_rows)

    merged = {
        "schema": "pbneuro3b-merged-results-v1",
        "merged_utc": C.utcnow(),
        "val_selected_archs": {str(ck): s1_by_ck[ck]["val_selected_arch"] for ck in C.CHECKPOINT_SEEDS},
        "stage1_by_ckpt": {
            str(ck): {
                "val_selected_arch": s1_by_ck[ck]["val_selected_arch"],
                "val_mse_k8_p3": s1_by_ck[ck]["val_mse_k8_p3"],
                "val_mse_k8_p4": s1_by_ck[ck]["val_mse_k8_p4"],
                "stage1": s1_by_ck[ck]["stage1"],
            }
            for ck in C.CHECKPOINT_SEEDS
        },
        "downstream_by_family": fam_res,
    }
    out_path = C.PUBLIC_OUT / "PB_NEURO3B_RESULTS.json"
    out_path.write_text(json.dumps(merged, indent=2))
    print(f"[3b-merge] wrote {out_path} and 5 CSV tables", flush=True)


if __name__ == "__main__":
    main()
