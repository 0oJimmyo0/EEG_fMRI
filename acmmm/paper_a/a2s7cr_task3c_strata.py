"""Task 3C: teacher-quality strata counts, flag assignment and initialization variability audit."""

from __future__ import annotations

import json
import math
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from acmmm.paper_a import a2s7c_common as c7
from acmmm.paper_a import a2s7c_core as core7
from acmmm.paper_a import a2s7cr_common as r

PRIMARY_ARCHS = ("CONCAT", "RES", "LRTF", "MIF")
ALL_TASKS = ("comm_share", "comm_synergy", "mosi_lv", "mosi_la", "enrico_sw", "har_ag")


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    t0 = time.time()
    stage = r.stage()
    out_dir = stage / "task3_audit_v1"; out_dir.mkdir(parents=True, exist_ok=True)
    cfg = c7.read_json(c7.config_path())
    max_epochs = int(cfg["training"]["max_epochs"])
    splits = c7.read_json(c7.SOURCE_A2S5_STAGE / "prepared/splits_private_v1.json")
    hist = c7.read_json(c7.PUBLIC_RECEIPT_DIR / "A2S7C_STATISTICAL_RESULTS_RECEIPT.json")
    corr = c7.read_json(c7.PUBLIC_RECEIPT_DIR / "A2S7CR_CORRECTED_A2S7C_STATISTICAL_RESULTS_RECEIPT.json")
    sel_dir = r.SOURCE_A2S7C_STAGE / "experiments_v1/supervised_selection"
    sels = {}
    for p in sel_dir.glob("*__selection.json"):
        m = c7.read_json(p); sels[(m["instance_id"], m["arch"])] = m
    receipt: dict[str, Any] = {"schema_version": "paper_a_a2s7cr_task3c_strata_v1",
                               "status": "TASK3C_COMPUTED", "starting_head": r.AUDIT_START_HEAD}

    # instance and evaluation-unit counts per task
    task_counts = {}
    for task in c7.A2S5_TASKS:
        d = core7.load_a2s5_task(task)
        gs = d["groups"].astype(str)
        units = sorted(set(gs.tolist()))
        # units appearing in each fold / eval fold
        per_fold = []
        for fold in range(c7.OUTER_FOLDS):
            sf = splits["datasets"][task]["outer_folds"][fold]
            ev = set(sf["eval_groups"])
            tr = set(sf["budgets"]["100"]["selected_train_groups"])
            per_fold.append({"fold": fold, "n_eval_groups": len(ev), "n_train_groups": len(tr),
                             "overlap_eval_train": len(ev & tr)})
        task_counts[task] = {
            "domain": "a2s5", "K": int(d["K"]), "n_training_instances": 5,
            "n_evaluation_units": len(units), "n_development_rows": int(d["y"].size),
            "n_eval_groups_per_fold": [x["n_eval_groups"] for x in per_fold],
            "n_train_groups_per_fold": [x["n_train_groups"] for x in per_fold],
            "eval_train_group_overlap_all_zero": all(x["overlap_eval_train"] == 0 for x in per_fold),
            "eval_groups_disjoint_across_folds": (
                sum(len(set(splits["datasets"][task]["outer_folds"][f]["eval_groups"]))
                    for f in range(5)) == len(set(g for f in range(5)
                    for g in splits["datasets"][task]["outer_folds"][f]["eval_groups"]))),
            "n_eval_groups_sum_over_folds": sum(len(set(splits["datasets"][task]["outer_folds"][f]["eval_groups"]))
                                                for f in range(5)),
        }
    for task in ("comm_share", "comm_synergy"):
        task_counts[task] = {"domain": "comm", "K": 10 if task == "comm_share" else 2,
                             "n_training_instances": len(c7.COMM_GENERATION_SEEDS),
                             "n_evaluation_units": len(c7.COMM_GENERATION_SEEDS),
                             "n_eval_pairs_per_seed": None,
                             "note": "each generation seed is an independent unit; all allowed unbiased test pairs within seed"}
    receipt["task_instance_unit_counts"] = task_counts

    # Recompute teacher quality flags and verify against historical summary
    quality_rows = []
    flags_by_task = {}
    flag_mismatch = []
    hist_q = {(x["task"], x["arch"]): x for x in hist["teacher_quality_summary"]}
    for task in ALL_TASKS:
        if task in c7.A2S5_TASKS:
            instance_ids = [f"s5__{task}__f{f}" for f in range(5)]
        else:
            instance_ids = [f"cm__{task}__seed{s}" for s in c7.COMM_GENERATION_SEEDS]
        # unit mapping
        if task in c7.A2S5_TASKS:
            d = core7.load_a2s5_task(task); gs = d["groups"].astype(str)
            unit_names = sorted(set(gs.tolist()))
            unit_inst = np.full(len(unit_names), -1, dtype=np.int64)
            uid = {g: i for i, g in enumerate(unit_names)}
            for f in range(5):
                sf = splits["datasets"][task]["outer_folds"][f]
                for g in sf["eval_groups"]:
                    unit_inst[uid[g]] = f
        else:
            unit_names = [f"seed{s}" for s in c7.COMM_GENERATION_SEEDS]
            unit_inst = np.arange(len(unit_names), dtype=np.int64)
        n_units = len(unit_names)
        for arch in c7.ARCHS:
            comp = np.zeros(n_units, dtype=bool); unst = np.zeros(n_units, dtype=bool)
            val_means = []; val_ranges = []; add_means = []
            comp_inst = 0; unst_inst = 0
            for inst_pos, iid in enumerate(instance_ids):
                add_sel = sels[(iid, "ADD")]
                sel = sels[(iid, arch)]
                q = core7.teacher_quality_flags(sel, add_sel, max_epochs)
                mask = unit_inst == inst_pos
                comp[mask] = q["competitive"]; unst[mask] = q["unstable"]
                comp_inst += int(q["competitive"]); unst_inst += int(q["unstable"])
                val_means.append(q["teacher_val_nll_mean"]); val_ranges.append(q["teacher_val_nll_range"])
                add_means.append(q["add_val_nll_mean"])
            row = {
                "task": task, "arch": arch, "n_instances": len(instance_ids),
                "n_units": n_units,
                "n_competitive_instances": int(comp_inst),
                "n_noncompetitive_instances": int(len(instance_ids) - comp_inst),
                "n_unstable_instances": int(unst_inst),
                "n_stable_instances": int(len(instance_ids) - unst_inst),
                "n_units_competitive": int(comp.sum()),
                "n_units_noncompetitive": int((~comp).sum()),
                "n_units_unstable": int(unst.sum()),
                "n_units_stable": int((~unst).sum()),
                "fraction_units_competitive": float(comp.mean()),
                "fraction_units_unstable": float(unst.mean()),
                "teacher_val_nll_mean": float(np.mean(val_means)),
                "teacher_val_nll_range_mean": float(np.mean(val_ranges)),
                "add_val_nll_mean": float(np.mean(add_means)),
            }
            quality_rows.append(row)
            flags_by_task.setdefault(task, {})[arch] = {"comp": comp.tolist(), "unst": unst.tolist(),
                                                        "unit_names": unit_names}
            hq = hist_q.get((task, arch))
            if hq:
                for k in ("n_instances", "n_units", "n_competitive_instances", "n_unstable_instances",
                          "fraction_units_competitive", "fraction_units_unstable"):
                    if isinstance(hq.get(k), float):
                        if abs(float(hq[k]) - float(row[k])) > 1e-9:
                            flag_mismatch.append([task, arch, k, hq[k], row[k]])
                    elif int(hq.get(k, -999)) != int(row[k]):
                        flag_mismatch.append([task, arch, k, hq.get(k), row[k]])
    receipt["teacher_quality_recomputed_rows"] = quality_rows
    receipt["historical_summary_mismatches"] = flag_mismatch
    receipt["historical_summary_verified"] = bool(len(flag_mismatch) == 0)

    # Flag mechanics audit: competitive/unstable reasons and inner-fold variation
    comp_count = 0; unstable_range = 0; unstable_epoch = 0; unstable_either = 0; total_rec = 0
    ranges = []; epochs_argmax = []; forder = []
    coMM_selection_affected = 0
    for (iid, arch), sel in sels.items():
        total_rec += 1
        add_sel = sels[(iid, "ADD")]
        vals = [float(x) for x in sel["inner_fold_best_val_nll"]]
        eps = [int(x) for x in sel["inner_fold_best_epochs"]]
        rg = max(vals) - min(vals)
        ranges.append(rg); epochs_argmax.append(max(eps))
        if vals and float(np.mean(vals)) <= float(np.mean(add_sel["inner_fold_best_val_nll"])) + 1e-12:
            comp_count += 1
        if rg > c7.UNSTABLE_RANGE_NATS:
            unstable_range += 1
        if max(eps) >= max_epochs - c7.UNSTABLE_EPOCH_CAP_MARGIN:
            unstable_epoch += 1
        if rg > c7.UNSTABLE_RANGE_NATS or max(eps) >= max_epochs - c7.UNSTABLE_EPOCH_CAP_MARGIN:
            unstable_either += 1
        if iid.startswith("cm__"):
            coMM_selection_affected += 1
    receipt["flag_mechanics"] = {
        "total_selection_records": total_rec,
        "n_competitive_records": int(comp_count),
        "fraction_competitive_records": float(comp_count / max(1, total_rec)),
        "n_unstable_range_records": int(unstable_range),
        "n_unstable_epoch_cap_records": int(unstable_epoch),
        "n_unstable_either_records": int(unstable_either),
        "fraction_unstable_records": float(unstable_either / max(1, total_rec)),
        "inner_fold_range_nats": {"min": float(np.min(ranges)), "median": float(np.median(ranges)),
                                   "mean": float(np.mean(ranges)), "max": float(np.max(ranges)),
                                   "fraction_gt_0.01": float(np.mean(np.array(ranges) > 0.01))},
        "note": "inner folds reuse one fixed inner_selection_seed across folds and vary training/validation group composition; inner-fold range therefore confounds fold composition/validation difficulty with optimization, not outer initialization-seed instability.",
        "coMM_selection_records_potentially_affected_by_Z2_val_basis_defect": int(coMM_selection_affected),
    }

    # Stratum cell counts: empty / insufficient / inconclusive / supported
    def classify_strata(receipt_stats, label):
        strata = ("competitive", "noncompetitive", "stable", "unstable")
        rows_lg = receipt_stats["teacher_quality_strata_LG_rows"]
        rows_u = {(x["task"], x["arch"], x["stratum"]): x for x in receipt_stats["teacher_quality_strata_U_rows"]}
        out = {}
        for s in strata:
            sub = [x for x in rows_lg if x["stratum"] == s]
            cell_status = Counter()
            strict_ok = 0; practical_ok = 0; opp = 0
            per_task = Counter()
            for x in sub:
                n = int(x["n_units"])
                key = (x["task"], x["arch"], s)
                if n == 0:
                    status = "EMPTY"
                elif n == 1:
                    status = "INSUFFICIENT"
                else:
                    cl = x["classification"]
                    is_strict = bool(cl.get("strict_simultaneous_disagreement_supported"))
                    is_practical = bool(cl.get("practical_both_supported"))
                    if is_strict:
                        strict_ok += 1
                    if is_practical:
                        practical_ok += 1
                    if is_practical:
                        status = "PRACTICAL_SUPPORTED"
                    elif is_strict:
                        status = "STRICT_SUPPORTED"
                    else:
                        status = "INCONCLUSIVE_OR_UNSUPPORTED"
                    if cl.get("opposite_direction_supported"):
                        opp += 1
                cell_status[status] += 1
                per_task[(h_key := x["task"], status)] += 1
            out[s] = {
                "cells": len(sub),
                "strict_supported": int(strict_ok),
                "practical_both_supported": int(practical_ok),
                "opposite_direction_supported": int(opp),
                "cell_status_counts": dict(cell_status),
                "n_units_distribution": dict(Counter(int(x["n_units"]) for x in sub)),
                "cells_empty": int(cell_status.get("EMPTY", 0)),
                "cells_insufficient": int(cell_status.get("INSUFFICIENT", 0)),
                "cells_inconclusive_or_unsupported": int(cell_status.get("INCONCLUSIVE_OR_UNSUPPORTED", 0)),
                "cells_supported": int(strict_ok + practical_ok),
            }
        return out
    receipt["strata_cell_classification_historical"] = classify_strata(hist, "historical")
    receipt["strata_cell_classification_corrected_D4"] = classify_strata(corr, "corrected")
    # global cell counts reconciled
    for label, stats in (("historical", hist), ("corrected", corr)):
        pc = [x for x in stats["cell_rows"] if x["arch"] in PRIMARY_ARCHS]
        receipt[f"global_reconciliation_{label}"] = {
            "primary_cells": len(pc),
            "strict": int(sum(x["classification"]["strict_simultaneous_disagreement_supported"] for x in pc)),
            "practical_both": int(sum(x["classification"]["practical_both_supported"] for x in pc)),
            "opposite": int(sum(x["classification"]["opposite_direction_supported"] for x in pc)),
            "gap_positive": int(sum(x["G_classification"] == "PRACTICAL_POSITIVE_GAP" for x in pc)),
            "gap_negative": int(sum(x["G_classification"] == "PRACTICAL_NEGATIVE_GAP" for x in pc)),
            "D4_contrast_rows": int(len([x for x in stats["d4_contrast_rows"] if x["inference_tier"].startswith("primary")])),
        }

    # Outer initialization variability descriptive (seed-resolved L and FULL NLL per unit)
    # Parse cell rows / loss from historical receipt not stored per seed; recompute from cases.
    seed_nll_sd_by_task_arch = {}
    seed_L_sd_by_task_arch = {}
    for task in ALL_TASKS:
        tinfo_hist = None
        # labels and units
        if task in c7.A2S5_TASKS:
            d = core7.load_a2s5_task(task); y_all = d["y"]; gs = d["groups"].astype(str)
            units = sorted(set(gs.tolist())); uid = {g: i for i, g in enumerate(units)}
            n_units = len(units)
            unit_inst = np.full(n_units, -1, dtype=np.int64)
            y_by_inst = {}; gev_by_inst = {}
            for f in range(5):
                sf = splits["datasets"][task]["outer_folds"][f]
                tr, ev, _ = core7.a2s5_fold_indices(d, sf, c7.A2S5_BUDGET)
                iid = f"s5__{task}__f{f}"
                y_by_inst[iid] = y_all[ev]; gev_by_inst[iid] = gs[ev]
                for g in np.unique(gs[ev]).tolist():
                    unit_inst[uid[g]] = f
            instance_ids = [f"s5__{task}__f{f}" for f in range(5)]
        else:
            n_units = 10
            units = [f"seed{s}" for s in c7.COMM_GENERATION_SEEDS]
            unit_inst = np.arange(10, dtype=np.int64)
            instance_ids = [f"cm__{task}__seed{s}" for s in c7.COMM_GENERATION_SEEDS]
            y_by_inst = {}; gev_by_inst = {}
            for s in c7.COMM_GENERATION_SEEDS:
                zf = np.load(c7.SOURCE_A2S4_STAGE / "features" / f"seed{s}" /
                             "resnet18_imagenet1k_v1_pooled_features.npz", allow_pickle=False)
                eshape = zf["test_shape"].astype(np.int64); etex = zf["test_texture"].astype(np.int64)
                ecol = zf["test_color"].astype(np.int64)
                ep = np.argwhere(eshape[:, None] == eshape[None, :]).astype(np.int64)
                perm = np.random.default_rng(int(s)).permutation(10).astype(np.int64)
                pset = {(int(t), int(perm[t])) for t in range(10)}
                iid = f"cm__{task}__seed{s}"
                if task == "comm_share":
                    y_by_inst[iid] = eshape[ep[:, 0]].astype(np.int64)
                else:
                    y_by_inst[iid] = np.array([1 if (int(etex[i]), int(ecol[j])) in pset else 0
                                               for i, j in ep], dtype=np.int64)
                gev_by_inst[iid] = np.full(y_by_inst[iid].size, f"seed{s}", dtype=object)
        K = 10 if task == "comm_share" else 2 if task == "comm_synergy" else int(core7.load_a2s5_task(task)["K"])
        for arch in PRIMARY_ARCHS:
            nll_seed = {s: np.full(n_units, np.nan) for s in c7.INIT_SEEDS}
            loss_seed = {cnd: {s: np.full(n_units, np.nan) for s in c7.INIT_SEEDS}
                         for cnd in ("FULL", "D1", "D2", "D3", "D4")}
            for iid in instance_ids:
                y = y_by_inst[iid]; gev = np.asarray(gev_by_inst[iid]).astype(str)
                if task in c7.A2S5_TASKS:
                    gnames = sorted(set(gev.tolist())); gcode = np.array([gnames.index(g) for g in gev], dtype=np.int64)
                    gcount = np.bincount(gcode, minlength=len(gnames)).astype(np.float64)
                for init in c7.INIT_SEEDS:
                    key = f"{iid}__{arch}__s{init}"
                    cp = r.stage() / "a2s7c_v2/projection_cases_v2" / f"{key}.npz"
                    hp = r.SOURCE_A2S7C_STAGE / "experiments_v1/projection_cases" / f"{key}.npz"
                    z = np.load(cp if cp.is_file() else hp, allow_pickle=False)
                    for cnd in ("FULL", "D1", "D2", "D3", "D4"):
                        eta = np.asarray(z[cnd], dtype=np.float64)
                        loss = np.log(np.exp(eta - eta.max(axis=1, keepdims=True)).sum(axis=1)) + eta.max(axis=1) - eta[np.arange(y.size), y]
                        if task in c7.A2S5_TASKS:
                            sums = np.bincount(gcode, weights=loss, minlength=len(gnames))
                            gl = sums / gcount
                            for gname in gnames:
                                ui = uid[gname]
                                loss_seed[cnd][init][ui] = gl[gnames.index(gname)]
                        else:
                            ui = c7.COMM_GENERATION_SEEDS.index(int(iid.split("seed")[-1]))
                            loss_seed[cnd][init][ui] = float(loss.mean())
                        if cnd == "FULL":
                            if task in c7.A2S5_TASKS:
                                sums = np.bincount(gcode, weights=loss, minlength=len(gnames))
                                gl = sums / gcount
                                for gname in gnames:
                                    nll_seed[init][uid[gname]] = gl[gnames.index(gname)]
                            else:
                                ui = c7.COMM_GENERATION_SEEDS.index(int(iid.split("seed")[-1]))
                                nll_seed[init][ui] = float(loss.mean())
            L_seed = np.stack([loss_seed["D4"][s] - loss_seed["FULL"][s] for s in c7.INIT_SEEDS], axis=0)
            within_sd = float(np.mean(np.std(L_seed, axis=0, ddof=1)))
            seed_mean_sd = float(np.std(L_seed.mean(axis=1), ddof=1))
            seed_nll_sd_by_task_arch[f"{task}__{arch}"] = {
                "mean_within_unit_seed_sd_FULL_nll": float(np.mean([
                    np.std(np.stack([nll_seed[s][u] for s in c7.INIT_SEEDS]), ddof=1)
                    for u in range(n_units)])),
                "mean_within_unit_seed_sd_L_D4": within_sd,
                "seed_mean_L_D4_sd": seed_mean_sd,
            }
            seed_L_sd_by_task_arch[f"{task}__{arch}"] = within_sd
    receipt["outer_initialization_variability"] = seed_nll_sd_by_task_arch
    # Compare unstable inner range (from flags per task/arch) with outer seed L SD
    comp_outer = []
    for q in quality_rows:
        if q["arch"] in PRIMARY_ARCHS:
            k = f"{q['task']}__{q['arch']}"
            if k in seed_nll_sd_by_task_arch:
                comp_outer.append({"task": q["task"], "arch": q["arch"],
                                   "inner_val_range_mean": q["teacher_val_nll_range_mean"],
                                   "fraction_units_unstable": q["fraction_units_unstable"],
                                   "outer_seed_L_D4_within_unit_sd": seed_nll_sd_by_task_arch[k]["mean_within_unit_seed_sd_L_D4"],
                                   "outer_seed_FULL_nll_within_unit_sd": seed_nll_sd_by_task_arch[k]["mean_within_unit_seed_sd_FULL_nll"]})
    receipt["inner_range_vs_outer_seed_variability"] = comp_outer
    receipt["summary"] = {
        "strata_historical_competitive_strict": receipt["strata_cell_classification_historical"]["competitive"]["strict_supported"],
        "strata_historical_noncompetitive_strict": receipt["strata_cell_classification_historical"]["noncompetitive"]["strict_supported"],
        "strata_historical_stable_strict": receipt["strata_cell_classification_historical"]["stable"]["strict_supported"],
        "strata_historical_unstable_strict": receipt["strata_cell_classification_historical"]["unstable"]["strict_supported"],
        "strata_historical_competitive_empty_cells": receipt["strata_cell_classification_historical"]["competitive"]["cells_empty"],
        "strata_historical_competitive_insufficient_cells": receipt["strata_cell_classification_historical"]["competitive"]["cells_insufficient"],
        "strata_historical_noncompetitive_supported": receipt["strata_cell_classification_historical"]["noncompetitive"]["strict_supported"],
        "strata_historical_stable_empty_cells": receipt["strata_cell_classification_historical"]["stable"]["cells_empty"],
        "strata_historical_unstable_supported": receipt["strata_cell_classification_historical"]["unstable"]["strict_supported"],
        "historical_flags_reconciled": receipt["historical_summary_verified"],
        "coMM_supervised_selection_z2val_defect_note": "A2-S7C CoMM supervised selection used modality-1 PCA coordinates for modality-2 inner validation features; teacher-quality flags and CoMM supervised teacher outputs remain affected (no new supervised training authorized).",
    }
    priv = out_dir / "task3c_strata.json"
    r.write_json(priv, receipt)
    pub = r.PUBLIC_RECEIPT_DIR / "A2S7CR_TASK3C_STRATA_RECEIPT.json"
    pub_out = dict(receipt); pub_out["private_summary_sha256"] = r.sha_file(priv)
    r.write_json(pub, pub_out)
    print(json.dumps({"status": receipt["status"], "flags_reconciled": receipt["historical_summary_verified"],
                      "summary": receipt["summary"], "receipt_sha256": r.sha_file(pub),
                      "wall_s": float(time.time() - t0)}, indent=2))


if __name__ == "__main__":
    main()
