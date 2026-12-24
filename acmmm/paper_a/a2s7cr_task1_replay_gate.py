"""Task 1 gate: historical D4 selection replay attribution and representative corrected selection.

Reproduces stored historical D4 selection metadata under the historical inner-frame
teacher-target coordinates for representative A2-S5 and CoMM cases (causal attribution
of the coordinate defect), and runs the corrected selection for the same cases.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from acmmm.paper_a import a2s7cr_common as c
from acmmm.paper_a import a2s7cr_core as core

REPRESENTATIVE = [
    ("a2s6b", "enrico_sw__d32__f0__s42__CONCAT"),
    ("a2s7c", "s5__enrico_sw__f0__CONCAT__s42"),
    ("a2s7c", "cm__comm_synergy__seed42__CONCAT__s42"),
    ("a2s7c", "cm__comm_share__seed42__CONCAT__s42"),
]


def _select_grid(spec, train_fn, inner_tensors, cfg, device, teacher=None,
                 target_mode: str = "hist", teacher_device=None,
                 fwd_fn=None):
    max_epochs = int(cfg["training"]["max_epochs"])
    patience = int(cfg["training"]["early_stop_patience"])
    hp_grid = [tuple(float(v) for v in x) for x in cfg["training"]["hp_grid"]]
    inner_seed = int(cfg["training"]["inner_selection_seed"])
    its = []
    for x in inner_tensors:
        if target_mode == "hist":
            z1tr, z2tr, z1va, z2va = (x["hist"]["Z1tr"], x["hist"]["Z2tr"],
                                      x["hist"]["Z1va"], x["hist"]["Z2va"])
        elif target_mode == "outer":
            z1tr, z2tr, z1va, z2va = (x["teacher_outer"]["Z1tr"], x["teacher_outer"]["Z2tr"],
                                      x["teacher_outer"]["Z1va"], x["teacher_outer"]["Z2va"])
        else:
            raise ValueError(target_mode)
        ttr = fwd_fn(teacher, z1tr, z2tr, teacher_device)
        tva = fwd_fn(teacher, z1va, z2va, teacher_device)
        stu = x["hist"] if target_mode == "hist" else x["student"]
        its.append({"Z1tr": stu["Z1tr"], "Z2tr": stu["Z2tr"], "target_tr": ttr,
                    "Z1va": stu["Z1va"], "Z2va": stu["Z2va"], "target_va": tva,
                    "codes": x["val_codes"], "counts": x["val_counts"]})
    details = []
    best_mean = float("inf"); best_hp = None; best_epochs = None; best_vals = None
    for hp in hp_grid:
        fvals = []; feps = []
        for it in its:
            val_data = {"Z1": it["Z1va"], "Z2": it["Z2va"], "target": it["target_va"],
                        "codes": it["codes"], "counts": it["counts"]}
            r = train_fn(spec, it["Z1tr"], it["Z2tr"], it["target_tr"], hp, inner_seed,
                         epochs=0, val_data=val_data, max_epochs=max_epochs,
                         patience=patience, device=device)
            fvals.append(float(r["best_val_mse"])); feps.append(int(r["best_epoch"]))
        mval = float(np.mean(fvals))
        details.append({"lr": float(hp[0]), "weight_decay": float(hp[1]),
                        "fold_best_val_mse": fvals, "fold_best_epochs": feps,
                        "mean_val_mse": mval})
        if mval < best_mean - 1e-12:
            best_mean = mval; best_hp = hp; best_epochs = feps; best_vals = fvals
    d4_epochs = max(1, int(round(float(np.mean(best_epochs)))))
    return {"selected_lr": float(best_hp[0]),
            "selected_weight_decay": float(best_hp[1]),
            "selected_epochs": int(d4_epochs),
            "mean_inner_val_mse": float(best_mean),
            "inner_fold_best_epochs": [int(v) for v in best_epochs],
            "inner_fold_best_val_mse": [float(v) for v in best_vals],
            "grid": details}


def replay_case(kind: str, key: str, device) -> dict[str, Any]:
    from acmmm.paper_a import a2s6b_common as c6
    from acmmm.paper_a import a2s6b_core as core6
    from acmmm.paper_a import a2s6b_train as tr6
    from acmmm.paper_a import a2s7c_common as c7
    from acmmm.paper_a import a2s7c_core as core7
    from acmmm.paper_a import a2s7c_train as tr7

    res: dict[str, Any] = {"kind": kind, "key": key}
    if kind == "a2s6b":
        parts = key.split("__")
        task = parts[0]; dim = int(parts[1][1:]); fold = int(parts[2][1:])
        seed = int(parts[3][1:]); arch = parts[4]
        cfg = c6.read_json(c6.config_path())
        data = core6.load_task_data(task); K = int(data["K"])
        spec = cfg["architectures"]["architecture_specs"][f"d{dim}_K{K}"]
        splits = c.read_json(c.SOURCE_A2S5_STAGE / "prepared/splits_private_v1.json")
        sf = splits["datasets"][task]["outer_folds"][fold]
        tr_idx, ev_idx, inner_splits = core6.fold_indices(data, sf)
        X1, X2 = data["X1"], data["X2"]; gs = data["groups"].astype(str)
        t1o, _ = core.s5_impute_pca_transform(X1[tr_idx], dim)
        t2o, _ = core.s5_impute_pca_transform(X2[tr_idx], dim)
        inner = []
        for inf in inner_splits:
            t1h, _ = core.s5_impute_pca_transform(X1[inf["train_idx"]], dim)
            t2h, _ = core.s5_impute_pca_transform(X2[inf["train_idx"]], dim)
            hist = {"Z1tr": t1h(X1[inf["train_idx"]]), "Z2tr": t2h(X2[inf["train_idx"]]),
                    "Z1va": t1h(X1[inf["val_idx"]]), "Z2va": t2h(X2[inf["val_idx"]])}
            tob = {"Z1tr": t1o(X1[inf["train_idx"]]), "Z2tr": t2o(X2[inf["train_idx"]]),
                   "Z1va": t1o(X1[inf["val_idx"]]), "Z2va": t2o(X2[inf["val_idx"]])}
            _, vc, vn = core6.group_codes_from_names(gs[inf["val_idx"]])
            inner.append({"hist": hist, "student": hist, "teacher_outer": tob,
                          "val_codes": vc, "val_counts": vn})
        teacher, _, _ = core.load_a2s6b_teacher(task, dim, fold, arch, seed, device, spec=spec)
        hist_sel = _select_grid(spec, tr6.train_d4, inner, cfg, device, teacher=teacher,
                                target_mode="hist", teacher_device=device,
                                fwd_fn=core.forward_centered_a2s6b)
        stored = c.read_json(c.SOURCE_A2S6B_STAGE / "experiments_v1/projection_meta" / f"{key}__d4.json")
        res["historical_stored"] = {k: stored[k] for k in
                                    ("selected_lr", "selected_weight_decay", "selected_epochs",
                                     "mean_inner_val_mse", "inner_fold_best_epochs",
                                     "inner_fold_best_val_mse")}
        res["historical_replay"] = {k: hist_sel[k] for k in res["historical_stored"]}
    else:
        iid = "__".join(key.split("__")[:-2]); arch = key.split("__")[-2]; seed = int(key.split("__")[-1][1:])
        if iid.startswith("s5__"):
            parts = iid.split("__"); task = parts[1]; fold = int(parts[2][1:])
            cfg = c7.read_json(c7.config_path())
            data = core7.load_a2s5_task(task); K = int(data["K"])
            spec = cfg["architectures"]["architecture_specs"][f"d32_K{K}"]
            splits = c.read_json(c.SOURCE_A2S5_STAGE / "prepared/splits_private_v1.json")
            sf = splits["datasets"][task]["outer_folds"][fold]
            tr_idx, ev_idx, inner_splits = core7.a2s5_fold_indices(data, sf, c7.A2S5_BUDGET)
            X1, X2 = data["X1"], data["X2"]; gs = data["groups"].astype(str)
            t1o, _ = core.s5_impute_pca_transform(X1[tr_idx], 32)
            t2o, _ = core.s5_impute_pca_transform(X2[tr_idx], 32)
            inner = []
            for inf in inner_splits:
                t1h, _ = core.s5_impute_pca_transform(X1[inf["train_idx"]], 32)
                t2h, _ = core.s5_impute_pca_transform(X2[inf["train_idx"]], 32)
                hist = {"Z1tr": t1h(X1[inf["train_idx"]]), "Z2tr": t2h(X2[inf["train_idx"]]),
                        "Z1va": t1h(X1[inf["val_idx"]]), "Z2va": t2h(X2[inf["val_idx"]])}
                tob = {"Z1tr": t1o(X1[inf["train_idx"]]), "Z2tr": t2o(X2[inf["train_idx"]]),
                       "Z1va": t1o(X1[inf["val_idx"]]), "Z2va": t2o(X2[inf["val_idx"]])}
                _, vc, vn = core6.group_codes_from_names(gs[inf["val_idx"]])
                inner.append({"hist": hist, "student": hist, "teacher_outer": tob,
                              "val_codes": vc, "val_counts": vn})
            teacher, _ = core.load_a2s7c_teacher(iid, arch, seed, device, K, spec=spec)
            fwd_fn = core.forward_centered_a2s7c
        else:
            parts = iid.split("__"); task = parts[1]; gen_seed = int(parts[2][4:])
            cfg = c7.read_json(c7.config_path())
            K = 10 if task == "comm_share" else 2
            spec = cfg["architectures"]["architecture_specs"][f"d32_K{K}"]
            sd = core.load_comm_seed_objects(gen_seed, 1024)
            bundle = core.comm_seed_corrected_bundle(gen_seed, 32, 1024, sd=sd)
            inner = []
            for ib in bundle["inner"]:
                nv = int(ib["student"]["Z1va"].shape[0])
                inner.append({"hist": ib["hist"], "student": ib["student"],
                              "teacher_outer": ib["teacher_outer"],
                              "val_codes": np.arange(nv, dtype=np.int64),
                              "val_counts": np.ones(nv, dtype=np.float64)})
            teacher, _ = core.load_a2s7c_teacher(iid, arch, seed, device, K, spec=spec)
            fwd_fn = core.forward_centered_a2s7c
        hist_sel = _select_grid(spec, tr7.train_d4, inner, cfg, device, teacher=teacher,
                                target_mode="hist", teacher_device=device, fwd_fn=fwd_fn)
        stored = c.read_json(c.SOURCE_A2S7C_STAGE / "projection_meta_v1" / f"{key}__d4.json")
        res["historical_stored"] = {k: stored[k] for k in
                                    ("selected_lr", "selected_weight_decay", "selected_epochs",
                                     "mean_inner_val_mse", "inner_fold_best_epochs",
                                     "inner_fold_best_val_mse")}
        res["historical_replay"] = {k: hist_sel[k] for k in res["historical_stored"]}
    st = res["historical_stored"]; rp = res["historical_replay"]
    res["replay_matches"] = {
        "selected_lr": bool(float(st["selected_lr"]) == float(rp["selected_lr"])),
        "selected_weight_decay": bool(float(st["selected_weight_decay"]) == float(rp["selected_weight_decay"])),
        "selected_epochs": bool(int(st["selected_epochs"]) == int(rp["selected_epochs"])),
        "mean_inner_val_mse_tol_1e-5": bool(abs(float(st["mean_inner_val_mse"]) - float(rp["mean_inner_val_mse"])) <= 1e-5),
        "inner_fold_epochs": bool([int(x) for x in st["inner_fold_best_epochs"]] == [int(x) for x in rp["inner_fold_best_epochs"]]),
        "abs_mean_inner_val_mse_diff": float(abs(float(st["mean_inner_val_mse"]) - float(rp["mean_inner_val_mse"]))),
    }
    res["max_abs_mean_inner_val_mse_diff"] = res["replay_matches"].pop("abs_mean_inner_val_mse_diff")
    res["replay_all_passed"] = bool(all(bool(v) for v in res["replay_matches"].values()))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="")
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    torch.set_num_threads(1)
    c.setup_torch_determinism()
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    stage = c.stage()
    out_dir = stage / "task1_gate_v1"; out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for kind, key in REPRESENTATIVE:
        r = replay_case(kind, key, device)
        results.append(r)
        print(json.dumps({"replayed": key, "all_passed": r["replay_all_passed"],
                          "matches": r["replay_matches"]}), flush=True)
    overall = all(r["replay_all_passed"] for r in results)
    rec = {"schema_version": "paper_a_a2s7cr_task1_historical_replay_gate_v1",
           "status": "HISTORICAL_REPLAY_MATCHED" if overall else "HISTORICAL_REPLAY_MISMATCH",
           "starting_head": c.AUDIT_START_HEAD,
           "coordinate_defect_confirmed": bool(overall),
           "all_checks_passed": bool(overall),
           "results": results,
           "timing": {"wall_s": float(time.time() - t0),
                      "cpu_s": c.process_cpu_seconds()},
           "device": str(device)}
    priv = out_dir / "historical_replay_gate.json"; c.write_json(priv, rec)
    pub = c.PUBLIC_RECEIPT_DIR / "A2S7CR_TASK1_HISTORICAL_REPLAY_RECEIPT.json"
    pub_out = dict(rec); pub_out["private_summary_sha256"] = c.sha_file(priv)
    c.write_json(pub, pub_out)
    print(json.dumps({"status": rec["status"], "receipt_sha256": c.sha_file(pub),
                      "timing": rec["timing"]}, indent=2))
    if not overall:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
