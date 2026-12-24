"""Task 1: D4 coordinate-system audit across all affected A2-S6B and A2-S7C cases."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from acmmm.paper_a import a2s7cr_common as c
from acmmm.paper_a import a2s7cr_core as core

A2S6B_TASKS = ("mosi_lv", "mosi_la", "enrico_sw", "har_ag")
A2S6B_DIMS = (32, 8)
A2S6B_ARCHS = ("ADD", "CONCAT", "LRTF", "MIF")
A2S7C_ARCHS = ("U1", "U2", "ADD", "CONCAT", "RES", "LRTF", "MIF")
A2S5_TASKS = ("mosi_lv", "mosi_la", "enrico_sw", "har_ag")
COMM_TASKS = ("comm_share", "comm_synergy")
COMM_TASK_TO_INNER = {"comm_share": "share", "comm_synergy": "synergy"}
COMM_SEEDS = (42, 1042, 2042, 3042, 4042, 5042, 6042, 7042, 8042, 9042)
INIT_SEEDS = (42, 1042, 2042)


def build_s5_fold_bundle(task: str, dim: int, fold: int, splits: dict, data: dict) -> dict:
    from acmmm.paper_a import a2s6b_core as core6
    sf = splits["datasets"][task]["outer_folds"][fold]
    tr_idx, ev_idx, inner = core6.fold_indices(data, sf)
    X1, X2 = data["X1"], data["X2"]
    t1o, m1o = core.s5_impute_pca_transform(X1[tr_idx], int(dim))
    t2o, m2o = core.s5_impute_pca_transform(X2[tr_idx], int(dim))
    # parity against production preprocess_outer
    prod = core6.preprocess_outer(X1, X2, tr_idx, ev_idx, int(dim))
    our_outer = (t1o(X1[tr_idx]), t1o(X1[ev_idx]), t2o(X2[tr_idx]), t2o(X2[ev_idx]))
    prod_err = max(float(np.max(np.abs(a - b))) for a, b in zip(our_outer, prod[:4]))
    inner_list = []
    for inf in inner:
        t1h, _ = core.s5_impute_pca_transform(X1[inf["train_idx"]], int(dim))
        t2h, _ = core.s5_impute_pca_transform(X2[inf["train_idx"]], int(dim))
        prod_i = core6.preprocess_outer(X1, X2, inf["train_idx"], inf["val_idx"], int(dim))
        our_i = (t1h(X1[inf["train_idx"]]), t1h(X1[inf["val_idx"]]),
                 t2h(X2[inf["train_idx"]]), t2h(X2[inf["val_idx"]]))
        inner_err = max(float(np.max(np.abs(a - b))) for a, b in zip(our_i, prod_i[:4]))
        hist = {"Z1tr": our_i[0], "Z1va": our_i[1], "Z2tr": our_i[2], "Z2va": our_i[3]}
        student = {"Z1tr": our_i[0], "Z1va": our_i[1], "Z2tr": our_i[2], "Z2va": our_i[3]}
        teacher_outer = {
            "Z1tr": t1o(X1[inf["train_idx"]]), "Z1va": t1o(X1[inf["val_idx"]]),
            "Z2tr": t2o(X2[inf["train_idx"]]), "Z2va": t2o(X2[inf["val_idx"]]),
        }
        coord_diff = max(
            float(np.max(np.abs(hist["Z1tr"] - teacher_outer["Z1tr"]))),
            float(np.max(np.abs(hist["Z1va"] - teacher_outer["Z1va"]))),
            float(np.max(np.abs(hist["Z2tr"] - teacher_outer["Z2tr"]))),
            float(np.max(np.abs(hist["Z2va"] - teacher_outer["Z2va"]))),
        )
        inner_list.append({"fold": int(inf["fold"]), "hist": hist, "student": student,
                           "teacher_outer": teacher_outer,
                           "hist_vs_outer_coord_max_abs": coord_diff,
                           "prod_parity_max_abs": inner_err,
                           "n_train": int(inf["train_idx"].size),
                           "n_val": int(inf["val_idx"].size)})
    return {
        "task": task, "dim": int(dim), "fold": int(fold), "K": int(data["K"]),
        "outer": {"Z1tr": our_outer[0], "Z1va": our_outer[1],
                  "Z2tr": our_outer[2], "Z2ev": our_outer[3]},
        "n_train": int(tr_idx.size), "n_eval": int(ev_idx.size),
        "prod_outer_parity_max_abs": prod_err,
        "inner": inner_list,
    }


def summarize_targets(hist: dict[str, np.ndarray], outer: dict[str, np.ndarray],
                      teacher, device) -> dict[str, Any]:
    d: dict[str, Any] = {}
    for split in ("tr", "va"):
        th = core.forward_centered_a2s6b(teacher, hist[f"Z1{split}"], hist[f"Z2{split}"], device)
        to = core.forward_centered_a2s6b(teacher, outer[f"Z1{split}"], outer[f"Z2{split}"], device)
        diff = np.abs(th - to)
        d[f"max_abs_{split}"] = float(diff.max())
        d[f"mean_abs_{split}"] = float(diff.mean())
        d[f"max_row_mean_abs_{split}"] = float(diff.mean(axis=1).max())
        d[f"n_rows_{split}"] = int(th.shape[0])
    return d


def audit_a2s6b(stage: Path, device) -> dict:
    splits = c.read_json(c.SOURCE_A2S5_STAGE / "prepared/splits_private_v1.json")
    from acmmm.paper_a import a2s6b_core as core6
    case_records = []
    parity_max = 0.0; coord_parity_max = 0.0
    for task in A2S6B_TASKS:
        data = core6.load_task_data(task)
        for dim in A2S6B_DIMS:
            for fold in range(5):
                bundle = build_s5_fold_bundle(task, dim, fold, splits, data)
                parity_max = max(parity_max, bundle["prod_outer_parity_max_abs"])
                coord_parity_max = max(coord_parity_max,
                                       max(x["prod_parity_max_abs"] for x in bundle["inner"]))
                Z1tr, Z1va, Z2tr, Z2ev = (bundle["outer"]["Z1tr"], bundle["outer"]["Z1va"],
                                          bundle["outer"]["Z2tr"], bundle["outer"]["Z2ev"])
                for arch in A2S6B_ARCHS:
                    for seed in INIT_SEEDS:
                        key = f"{task}__d{dim}__f{fold}__s{seed}__{arch}"
                        teacher, spec, _ = core.load_a2s6b_teacher(task, dim, fold, arch, seed, device)
                        z = np.load(c.SOURCE_A2S6B_STAGE / "experiments_v1/projection_cases" / f"{key}.npz")
                        eta_outer = core.forward_centered_a2s6b(teacher, Z1va, Z2ev, device)
                        full_parity = float(np.max(np.abs(eta_outer - z["FULL"].astype(np.float64))))
                        rec = {"key": key, "task": task, "dim": dim, "fold": fold,
                               "arch": arch, "seed": seed, "teacher_outer_parity_max_abs": full_parity,
                               "inner": []}
                        for ib in bundle["inner"]:
                            s = summarize_targets(ib["hist"], ib["teacher_outer"], teacher, device)
                            s["fold"] = ib["fold"]
                            s["hist_vs_outer_coord_max_abs"] = ib["hist_vs_outer_coord_max_abs"]
                            rec["inner"].append(s)
                        rec["max_abs_hist_vs_outer"] = max(
                            max(x["max_abs_tr"], x["max_abs_va"]) for x in rec["inner"])
                        case_records.append(rec)
        print(json.dumps({"a2s6b_task_done": task, "cases_so_far": len(case_records)}), flush=True)
    worst = max(case_records, key=lambda r: r["max_abs_hist_vs_outer"])
    summary = {
        "n_cases": len(case_records),
        "n_cases_gt_1e-3": int(sum(r["max_abs_hist_vs_outer"] > 1e-3 for r in case_records)),
        "max_abs_hist_vs_outer_overall": float(worst["max_abs_hist_vs_outer"]),
        "worst_case_key": worst["key"],
        "median_case_max_abs": float(np.median([r["max_abs_hist_vs_outer"] for r in case_records])),
        "max_teacher_outer_parity": float(max(r["teacher_outer_parity_max_abs"] for r in case_records)),
        "prod_outer_parity_max_abs": float(parity_max),
        "prod_inner_parity_max_abs": float(coord_parity_max),
        "max_inner_coord_hist_vs_outer_max_abs": float(max(
            x["hist_vs_outer_coord_max_abs"] for r in case_records for x in r["inner"])) if case_records else None,
    }
    return {"summary": summary, "records": case_records}


def audit_a2s7c(stage: Path, device) -> dict:
    splits = c.read_json(c.SOURCE_A2S5_STAGE / "prepared/splits_private_v1.json")
    from acmmm.paper_a import a2s6b_core as core6
    records = []
    parity_max = 0.0; coord_parity_max = 0.0
    # A2-S5 instances
    for task in A2S5_TASKS:
        data = core6.load_task_data(task)
        K = int(data["K"])
        for fold in range(5):
            bundle = build_s5_fold_bundle(task, 32, fold, splits, data)
            parity_max = max(parity_max, bundle["prod_outer_parity_max_abs"])
            coord_parity_max = max(coord_parity_max,
                                   max(x["prod_parity_max_abs"] for x in bundle["inner"]))
            Z1va, Z2ev = bundle["outer"]["Z1va"], bundle["outer"]["Z2ev"]
            iid = f"s5__{task}__f{fold}"
            for arch in A2S7C_ARCHS:
                for seed in INIT_SEEDS:
                    key = f"{iid}__{arch}__s{seed}"
                    teacher, spec = core.load_a2s7c_teacher(iid, arch, seed, device, K)
                    z = np.load(c.SOURCE_A2S7C_STAGE / "experiments_v1/projection_cases" / f"{key}.npz")
                    eta_outer = core.forward_centered_a2s7c(teacher, Z1va, Z2ev, device)
                    full_parity = float(np.max(np.abs(eta_outer - z["FULL"].astype(np.float64))))
                    rec = {"key": key, "domain": "a2s5", "task": task, "fold": fold,
                           "arch": arch, "seed": seed,
                           "teacher_outer_parity_max_abs": full_parity, "inner": []}
                    for ib in bundle["inner"]:
                        s = summarize_targets(ib["hist"], ib["teacher_outer"], teacher, device)
                        s["fold"] = ib["fold"]
                        # corrected student frame (same as hist for A2-S5)
                        s["student_vs_hist_max_abs"] = 0.0
                        s["hist_vs_outer_coord_max_abs"] = ib["hist_vs_outer_coord_max_abs"]
                        rec["inner"].append(s)
                    rec["max_abs_hist_vs_outer"] = max(
                        max(x["max_abs_tr"], x["max_abs_va"]) for x in rec["inner"])
                    records.append(rec)
        print(json.dumps({"a2s7c_a2s5_task_done": task, "cases_so_far": len(records)}), flush=True)
    # CoMM instances
    for seed in COMM_SEEDS:
        sd = core.load_comm_seed_objects(seed, 1024)
        bundle = core.comm_seed_corrected_bundle(seed, 32, 1024, sd=sd)
        Z1ev = bundle["outer_teacher"]["Z1_eval"]; Z2ev = bundle["outer_teacher"]["Z2_eval"]
        for task in COMM_TASKS:
            K = 10 if task == "comm_share" else 2
            iid = f"cm__{task}__seed{seed}"
            for arch in A2S7C_ARCHS:
                for init_seed in INIT_SEEDS:
                    key = f"{iid}__{arch}__s{init_seed}"
                    teacher, spec = core.load_a2s7c_teacher(iid, arch, init_seed, device, K)
                    z = np.load(c.SOURCE_A2S7C_STAGE / "experiments_v1/projection_cases" / f"{key}.npz")
                    eta_outer = core.forward_centered_a2s7c(teacher, Z1ev, Z2ev, device)
                    full_parity = float(np.max(np.abs(eta_outer - z["FULL"].astype(np.float64))))
                    rec = {"key": key, "domain": "comm", "task": task, "generation_seed": seed,
                           "arch": arch, "seed": init_seed,
                           "teacher_outer_parity_max_abs": full_parity, "inner": []}
                    for ib in bundle["inner"]:
                        s = summarize_targets(ib["hist"], ib["teacher_outer"], teacher, device)
                        s["fold"] = ib["fold"]
                        s["hist_vs_outer_coord_max_abs"] = float(max(
                            np.max(np.abs(ib["hist"][k] - ib["teacher_outer"][k]))
                            for k in ("Z1tr", "Z2tr", "Z1va", "Z2va")))
                        # Isolate H2: teacher on historical student val coords vs fixed inner val coords
                        th_va = core.forward_centered_a2s7c(
                            teacher, ib["hist"]["Z1va"], ib["hist"]["Z2va"], device)
                        tf_va = core.forward_centered_a2s7c(
                            teacher, ib["student"]["Z1va"], ib["student"]["Z2va"], device)
                        s["h2_wrong_z2val_target_max_abs"] = float(np.max(np.abs(th_va - tf_va)))
                        rec["inner"].append(s)
                    rec["max_abs_hist_vs_outer"] = max(
                        max(x["max_abs_tr"], x["max_abs_va"]) for x in rec["inner"])
                    rec["max_h2_wrong_z2val_target"] = max(
                        x["h2_wrong_z2val_target_max_abs"] for x in rec["inner"])
                    records.append(rec)
        print(json.dumps({"comm_seed_done": seed, "cases_so_far": len(records)}), flush=True)
    worst = max(records, key=lambda r: r["max_abs_hist_vs_outer"])
    comm_recs = [r for r in records if r["domain"] == "comm"]
    s5_recs = [r for r in records if r["domain"] == "a2s5"]
    summary = {
        "n_cases": len(records),
        "n_a2s5_cases": len(s5_recs), "n_comm_cases": len(comm_recs),
        "n_cases_gt_1e-3": int(sum(r["max_abs_hist_vs_outer"] > 1e-3 for r in records)),
        "max_abs_hist_vs_outer_overall": float(worst["max_abs_hist_vs_outer"]),
        "worst_case_key": worst["key"],
        "median_case_max_abs": float(np.median([r["max_abs_hist_vs_outer"] for r in records])),
        "max_teacher_outer_parity": float(max(r["teacher_outer_parity_max_abs"] for r in records)),
        "prod_outer_parity_max_abs": float(parity_max),
        "prod_inner_parity_max_abs": float(coord_parity_max),
        "max_inner_coord_hist_vs_outer_max_abs": float(max(
            x["hist_vs_outer_coord_max_abs"] for r in records for x in r["inner"])),
        "comm_max_h2_wrong_z2val_target": float(max(
            r["max_h2_wrong_z2val_target"] for r in comm_recs)) if comm_recs else None,
        "comm_n_cases_gt_1e-3": int(sum(r["max_abs_hist_vs_outer"] > 1e-3 for r in comm_recs)),
    }
    return {"summary": summary, "records": records}


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    torch.set_num_threads(1)
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    stage = c.stage()
    out_dir = stage / "task1_coordinate_audit_v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {}
    res["a2s6b"] = audit_a2s6b(stage, device)
    c.write_json(out_dir / "a2s6b_coordinate_audit.json", res["a2s6b"])
    res["a2s7c"] = audit_a2s7c(stage, device)
    c.write_json(out_dir / "a2s7c_coordinate_audit.json", res["a2s7c"])
    summary = {"schema_version": "paper_a_a2s7cr_task1_coordinate_audit_v1",
               "status": "COORDINATE_AUDIT_COMPUTED",
               "starting_head": c.AUDIT_START_HEAD,
               "date": "2026-12-23",
               "a2s6b": res["a2s6b"]["summary"],
               "a2s7c": res["a2s7c"]["summary"],
               "timing": {"wall_s": float(time.time() - t0),
                          "cpu_s": c.process_cpu_seconds()},
               "device": str(device)}
    priv = out_dir / "task1_coordinate_audit_summary.json"
    c.write_json(priv, summary)
    pub = c.PUBLIC_RECEIPT_DIR / "A2S7CR_TASK1_COORDINATE_AUDIT_RECEIPT.json"
    pub_clean = {k: v for k, v in summary.items() if k != "private_sha256"}
    pub_clean["private_summary_sha256"] = c.sha_file(priv)
    c.write_json(pub, pub_clean)
    print(json.dumps({"receipt_sha256": c.sha_file(pub),
                      "a2s6b": summary["a2s6b"], "a2s7c": summary["a2s7c"],
                      "wall_s": summary["timing"]["wall_s"]}, indent=2))


if __name__ == "__main__":
    main()
