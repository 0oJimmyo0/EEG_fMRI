"""A2-S7C-R Task 2: versioned corrected D4 selection and outer refits.

Corrects:
  (1) inner-fold teacher targets evaluated in the frozen outer-fold teacher
      coordinate system (outer-fold preprocessing applied to the same raw
      inner observation/pair), for A2-S6B and A2-S7C (A2-S5 + CoMM);
  (2) A2-S7C CoMM inner student validation modality-2 coordinates use the
      inner-fold modality-2 PCA transform (historical code used modality-1 PCA).

Historical frozen teachers, grids, splits, seeds, budgets, early stopping,
capacities and estimands are unchanged.  D4 remains label-free.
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

A2S6B_TASKS = ("mosi_lv", "mosi_la", "enrico_sw", "har_ag")
A2S6B_DIMS = (32, 8)
A2S6B_ARCHS = ("ADD", "CONCAT", "LRTF", "MIF")
A2S7C_ARCHS = ("U1", "U2", "ADD", "CONCAT", "RES", "LRTF", "MIF")
A2S5_TASKS = ("mosi_lv", "mosi_la", "enrico_sw", "har_ag")
COMM_TASKS = ("comm_share", "comm_synergy")
COMM_SEEDS = (42, 1042, 2042, 3042, 4042, 5042, 6042, 7042, 8042, 9042)
INIT_SEEDS = (42, 1042, 2042)
CORRECTION_VERSION = "a2s7cr_d4_v2"
ONLY_KEYS = {x.strip() for x in os.environ.get("A2S7CR_ONLY_KEYS", "").split(",") if x.strip()}


def _valid_meta(meta_path: Path, weight_path: Path, key: str) -> bool:
    if not meta_path.is_file() or not weight_path.is_file():
        return False
    try:
        m = c.read_json(meta_path)
    except Exception:
        return False
    return (m.get("status") == "complete" and m.get("correction_version") == CORRECTION_VERSION
            and m.get("key") == key
            and m.get("weight_sha256") == c.sha_file(weight_path))


def _outputs_valid(stage: Path, part: str, key: str) -> bool:
    base = stage / (f"{part}_v2")
    wp = base / "models_d4_v2" / f"{key}.pt"
    mp = base / "d4_meta_v2" / f"{key}__d4.json"
    cp = base / "projection_cases_v2" / f"{key}.npz"
    pp = base / "projection_meta_v2" / f"{key}.json"
    if not (wp.is_file() and mp.is_file() and cp.is_file() and pp.is_file()):
        return False
    try:
        m = c.read_json(mp); pm = c.read_json(pp)
    except Exception:
        return False
    return (m.get("status") == "complete" and m.get("correction_version") == CORRECTION_VERSION
            and m.get("key") == key and m.get("weight_sha256") == c.sha_file(wp)
            and pm.get("correction_version") == CORRECTION_VERSION
            and pm.get("case_sha256") == c.sha_file(cp)
            and pm.get("d4_weight_sha256") == m.get("weight_sha256"))


def _select_and_refit_a2s6b(spec: dict, teacher, outer: dict, inner: list[dict],
                            key: str, outer_seed: int, cfg: dict, device,
                            d4_dir: Path, meta_dir: Path, a2s6b_train, a2s6b_models,
                            teacher_outer_train_target: np.ndarray) -> tuple[torch.nn.Module, dict, bool]:
    d4_weight_path = d4_dir / f"{key}.pt"
    d4_meta_path = meta_dir / f"{key}__d4.json"
    if _valid_meta(d4_meta_path, d4_weight_path, key):
        m = a2s6b_models.build_model("ADD", spec, int(outer_seed), torch.device("cpu"))
        m.load_state_dict(torch.load(d4_weight_path, map_location="cpu", weights_only=True))
        m.eval()
        return m, c.read_json(d4_meta_path), True
    max_epochs = int(cfg["training"]["max_epochs"])
    patience = int(cfg["training"]["early_stop_patience"])
    hp_grid = [tuple(float(v) for v in x) for x in cfg["training"]["hp_grid"]]
    inner_seed = int(cfg["training"]["inner_selection_seed"])
    inner_tensors = []
    for ib in inner:
        hist = ib["hist"]
        tob = ib["teacher_outer"]
        ttr = core.forward_centered_a2s6b(teacher, tob["Z1tr"], tob["Z2tr"], torch.device("cpu"))
        tva = core.forward_centered_a2s6b(teacher, tob["Z1va"], tob["Z2va"], torch.device("cpu"))
        inner_tensors.append({
            "fold": int(ib["fold"]),
            "Z1tr": hist["Z1tr"], "Z2tr": hist["Z2tr"], "target_tr": ttr,
            "Z1va": hist["Z1va"], "Z2va": hist["Z2va"], "target_va": tva,
            "codes": ib["val_codes"], "counts": ib["val_counts"],
        })
    details = []
    best_mean = float("inf"); best_hp = None; best_epochs_list = None; best_vals = None
    for hp in hp_grid:
        fvals = []; feps = []
        for it in inner_tensors:
            val_data = {"Z1": it["Z1va"], "Z2": it["Z2va"], "target": it["target_va"],
                        "codes": it["codes"], "counts": it["counts"]}
            r = a2s6b_train.train_d4(spec, it["Z1tr"], it["Z2tr"], it["target_tr"], hp,
                                     inner_seed, epochs=0, val_data=val_data,
                                     max_epochs=max_epochs, patience=patience, device=device)
            fvals.append(float(r["best_val_mse"])); feps.append(int(r["best_epoch"]))
        mval = float(np.mean(fvals))
        details.append({"lr": float(hp[0]), "weight_decay": float(hp[1]),
                        "fold_best_val_mse": fvals, "fold_best_epochs": feps,
                        "mean_val_mse": mval})
        if mval < best_mean - 1e-12:
            best_mean = mval; best_hp = hp; best_epochs_list = feps; best_vals = fvals
    d4_epochs = max(1, int(round(float(np.mean(best_epochs_list)))))
    r4 = a2s6b_train.train_d4(spec, outer["Z1tr"], outer["Z2tr"],
                              teacher_outer_train_target, tuple(best_hp), int(outer_seed),
                              epochs=d4_epochs, val_data=None, max_epochs=d4_epochs,
                              patience=0, device=device)
    d4_model = r4["model"]
    torch.save({k: v.detach().cpu() for k, v in d4_model.state_dict().items()}, d4_weight_path)
    d4_model = d4_model.to(torch.device("cpu")); d4_model.eval()
    meta = {
        "status": "complete", "correction_version": CORRECTION_VERSION, "key": key,
        "freeze_hash": c.sha_file(c.config_path()),
        "selected_lr": float(best_hp[0]), "selected_weight_decay": float(best_hp[1]),
        "selected_epochs": int(d4_epochs), "mean_inner_val_mse": float(best_mean),
        "inner_fold_best_epochs": [int(x) for x in best_epochs_list],
        "inner_fold_best_val_mse": [float(x) for x in best_vals],
        "grid": details, "weight_sha256": c.sha_file(d4_weight_path),
        "first_train_loss": float(r4["first_train_loss"]),
        "final_train_loss": float(r4["final_train_loss"]),
        "uses_labels": False,
        "teacher_target_frame": "outer_fold_preprocessing_applied_to_inner_source_observations",
        "student_input_frame": "inner_fold_student_preprocessing",
        "teacher_outer_refit_target_sha256": c.arr_sha(teacher_outer_train_target.astype(np.float32)),
        "inner_teacher_target_sha256": c.canon([
            {"fold": int(x["fold"]),
             "train_sha256": c.arr_sha(x["target_tr"].astype(np.float32)),
             "val_sha256": c.arr_sha(x["target_va"].astype(np.float32))}
            for x in inner_tensors]),
    }
    c.write_json(d4_meta_path, meta)
    return d4_model, meta, False


def _select_and_refit_a2s7c(spec: dict, teacher, outer_student: dict, inner: list[dict],
                            key: str, outer_seed: int, cfg: dict, device,
                            d4_dir: Path, meta_dir: Path, a2s7c_train, a2s7c_models,
                            teacher_outer_train_target: np.ndarray,
                            student_frame: str = "inner_fold_pca") -> tuple[torch.nn.Module, dict, bool]:
    d4_weight_path = d4_dir / f"{key}.pt"
    d4_meta_path = meta_dir / f"{key}__d4.json"
    if _valid_meta(d4_meta_path, d4_weight_path, key):
        m = a2s7c_models.build_model("ADD", spec, int(outer_seed), torch.device("cpu"))
        m.load_state_dict(torch.load(d4_weight_path, map_location="cpu", weights_only=True))
        m.eval()
        return m, c.read_json(d4_meta_path), True
    max_epochs = int(cfg["training"]["max_epochs"])
    patience = int(cfg["training"]["early_stop_patience"])
    hp_grid = [tuple(float(v) for v in x) for x in cfg["training"]["hp_grid"]]
    inner_seed = int(cfg["training"]["inner_selection_seed"])
    inner_tensors = []
    for ib in inner:
        stu = ib["student"]
        tob = ib["teacher_outer"]
        ttr = core.forward_centered_a2s7c(teacher, tob["Z1tr"], tob["Z2tr"], torch.device("cpu"))
        tva = core.forward_centered_a2s7c(teacher, tob["Z1va"], tob["Z2va"], torch.device("cpu"))
        inner_tensors.append({
            "fold": int(ib["fold"]),
            "Z1tr": stu["Z1tr"], "Z2tr": stu["Z2tr"], "target_tr": ttr,
            "Z1va": stu["Z1va"], "Z2va": stu["Z2va"], "target_va": tva,
            "codes": ib["val_codes"], "counts": ib["val_counts"],
        })
    details = []
    best_mean = float("inf"); best_hp = None; best_epochs = None; best_vals = None
    for hp in hp_grid:
        fvals = []; feps = []
        for it in inner_tensors:
            val_data = {"Z1": it["Z1va"], "Z2": it["Z2va"], "target": it["target_va"],
                        "codes": it["codes"], "counts": it["counts"]}
            r = a2s7c_train.train_d4(spec, it["Z1tr"], it["Z2tr"], it["target_tr"], hp,
                                     inner_seed, epochs=0, val_data=val_data,
                                     max_epochs=max_epochs, patience=patience, device=device)
            fvals.append(float(r["best_val_mse"])); feps.append(int(r["best_epoch"]))
        mval = float(np.mean(fvals))
        details.append({"lr": float(hp[0]), "weight_decay": float(hp[1]),
                        "fold_best_val_mse": fvals, "fold_best_epochs": feps,
                        "mean_val_mse": mval})
        if mval < best_mean - 1e-12:
            best_mean = mval; best_hp = hp; best_epochs = feps; best_vals = fvals
    d4_epochs = max(1, int(round(float(np.mean(best_epochs)))))
    z1o = outer_student["Z1tr"]
    z2o = outer_student["Z2tr"]
    r4 = a2s7c_train.train_d4(spec, z1o, z2o, teacher_outer_train_target,
                              tuple(best_hp), int(outer_seed), epochs=int(d4_epochs),
                              val_data=None, max_epochs=int(d4_epochs), patience=0, device=device)
    d4_model = r4["model"]
    torch.save({k: v.detach().cpu() for k, v in d4_model.state_dict().items()}, d4_weight_path)
    d4_model = d4_model.to(torch.device("cpu")); d4_model.eval()
    meta = {
        "status": "complete", "correction_version": CORRECTION_VERSION, "key": key,
        "freeze_hash": c.sha_file(c.config_path()),
        "selected_lr": float(best_hp[0]), "selected_weight_decay": float(best_hp[1]),
        "selected_epochs": int(d4_epochs), "mean_inner_val_mse": float(best_mean),
        "inner_fold_best_epochs": [int(x) for x in best_epochs],
        "inner_fold_best_val_mse": [float(x) for x in best_vals],
        "grid": details, "weight_sha256": c.sha_file(d4_weight_path),
        "first_train_loss": float(r4["first_train_loss"]),
        "final_train_loss": float(r4["final_train_loss"]),
        "uses_labels": False, "architecture_class": "ADD",
        "teacher_target_frame": "outer_fold_preprocessing_applied_to_inner_source_observations",
        "student_input_frame": student_frame,
        "teacher_outer_refit_target_sha256": c.arr_sha(teacher_outer_train_target.astype(np.float32)),
        "inner_teacher_target_sha256": c.canon([
            {"fold": int(x["fold"]),
             "train_sha256": c.arr_sha(x["target_tr"].astype(np.float32)),
             "val_sha256": c.arr_sha(x["target_va"].astype(np.float32))}
            for x in inner_tensors]),
    }
    c.write_json(d4_meta_path, meta)
    return d4_model, meta, False


def run_a2s6b(stage: Path, device, shard: tuple[int, int] | None) -> dict:
    from acmmm.paper_a import a2s6b_common as c6
    from acmmm.paper_a import a2s6b_core as core6
    from acmmm.paper_a import a2s6b_models as M6
    from acmmm.paper_a import a2s6b_train as tr6

    cfg = c6.read_json(c6.config_path())
    splits = c.read_json(c.SOURCE_A2S5_STAGE / "prepared/splits_private_v1.json")
    out = stage / "a2s6b_v2"
    d4_dir = out / "models_d4_v2"; d4_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = out / "d4_meta_v2"; meta_dir.mkdir(parents=True, exist_ok=True)
    case_v2_dir = out / "projection_cases_v2"; case_v2_dir.mkdir(parents=True, exist_ok=True)
    pmeta_v2_dir = out / "projection_meta_v2"; pmeta_v2_dir.mkdir(parents=True, exist_ok=True)
    raw_case_dir = c.SOURCE_A2S6B_STAGE / "experiments_v1/projection_cases"
    raw_meta_dir = c.SOURCE_A2S6B_STAGE / "experiments_v1/projection_meta"
    init_seeds = [int(x) for x in cfg["design"]["init_seeds"]]
    all_keys6 = [f"{t}__d{d}__f{f}__s{se}__{a}" for t in A2S6B_TASKS for d in A2S6B_DIMS
                 for f in range(5) for a in A2S6B_ARCHS for se in init_seeds]
    target_keys = set(all_keys6)
    if ONLY_KEYS:
        target_keys &= set(ONLY_KEYS)
    if shard is not None:
        target_keys &= set(all_keys6[shard[0]::shard[1]])
    done = 0; skipped = 0
    for task in A2S6B_TASKS:
        d = core6.load_task_data(task); K = int(d["K"])
        X1, X2 = d["X1"], d["X2"]; gs_all = d["groups"].astype(str)
        for dim in A2S6B_DIMS:
            spec = cfg["architectures"]["architecture_specs"][f"d{dim}_K{K}"]
            for fold in range(5):
                if not any(k.startswith(f"{task}__d{dim}__f{fold}__") for k in target_keys):
                    continue
                sf = splits["datasets"][task]["outer_folds"][fold]
                tr_idx, ev_idx, inner_splits = core6.fold_indices(d, sf)
                # outer teacher preprocessing (fit on outer training indices only)
                t1o, _ = core.s5_impute_pca_transform(X1[tr_idx], int(dim))
                t2o, _ = core.s5_impute_pca_transform(X2[tr_idx], int(dim))
                outer = {"Z1tr": t1o(X1[tr_idx]), "Z2tr": t2o(X2[tr_idx]),
                         "Z1ev": t1o(X1[ev_idx]), "Z2ev": t2o(X2[ev_idx])}
                ev_gnames, ev_codes, ev_counts = core6.group_codes_from_names(gs_all[ev_idx])
                n_eval = int(ev_idx.size); perm = np.roll(np.arange(n_eval, dtype=np.int64), n_eval // 2)
                Z2ev_cross = outer["Z2ev"][perm]
                inner = []
                for inf in inner_splits:
                    t1h, _ = core.s5_impute_pca_transform(X1[inf["train_idx"]], int(dim))
                    t2h, _ = core.s5_impute_pca_transform(X2[inf["train_idx"]], int(dim))
                    hist = {"Z1tr": t1h(X1[inf["train_idx"]]), "Z2tr": t2h(X2[inf["train_idx"]]),
                            "Z1va": t1h(X1[inf["val_idx"]]), "Z2va": t2h(X2[inf["val_idx"]])}
                    tob = {"Z1tr": t1o(X1[inf["train_idx"]]), "Z2tr": t2o(X2[inf["train_idx"]]),
                           "Z1va": t1o(X1[inf["val_idx"]]), "Z2va": t2o(X2[inf["val_idx"]])}
                    _, vcodes, vcounts = core6.group_codes_from_names(gs_all[inf["val_idx"]])
                    inner.append({"fold": int(inf["fold"]), "hist": hist, "teacher_outer": tob,
                                  "student": hist, "val_codes": vcodes, "val_counts": vcounts})
                for arch in A2S6B_ARCHS:
                    for seed in init_seeds:
                        key = f"{task}__d{dim}__f{fold}__s{seed}__{arch}"
                        if key not in target_keys:
                            continue
                        teacher_cpu = torch.device("cpu")
                        teacher, _spec, _ = core.load_a2s6b_teacher(
                            task, dim, fold, arch, seed, teacher_cpu, spec=spec)
                        tgt_outer_tr = core.forward_centered_a2s6b(
                            teacher, outer["Z1tr"], outer["Z2tr"], torch.device("cpu"))
                        d4_model, d4m, cached = _select_and_refit_a2s6b(
                            spec, teacher, outer, inner, key, seed, cfg, device,
                            d4_dir, meta_dir, tr6, M6, tgt_outer_tr)
                        D4 = a2s6b_d4_eval(d4_model, outer["Z1ev"], outer["Z2ev"], torch.device("cpu"))
                        D4_cross = a2s6b_d4_eval(d4_model, outer["Z1ev"], Z2ev_cross, torch.device("cpu"))
                        # compute corrected D4 cross_support row
                        hm = c.read_json(raw_meta_dir / f"{key}.json")
                        D4_summary = _cross_summary(D4, D4_cross, outer["Z1ev"], outer["Z2ev"],
                                                    outer["Z1ev"], outer["Z2ev"], n_eval, perm,
                                                    d["y"][ev_idx], K, ev_codes, ev_counts)
                        # copy historical case, replace D4
                        z = np.load(raw_case_dir / f"{key}.npz")
                        arrs = {k: z[k] for k in z.files}
                        arrs["D4"] = D4.astype(np.float32)
                        np.savez(case_v2_dir / f"{key}.npz", **arrs)
                        new_pm = dict(hm)
                        new_pm.update({
                            "correction_version": CORRECTION_VERSION,
                            "historical_d4_selected_lr": hm.get("d4_selected_lr"),
                            "historical_d4_selected_weight_decay": hm.get("d4_selected_weight_decay"),
                            "historical_d4_selected_epochs": hm.get("d4_selected_epochs"),
                            "historical_d4_weight_sha256": hm.get("d4_weight_sha256"),
                            "historical_case_sha256": hm.get("case_sha256"),
                            "d4_selected_lr": float(d4m["selected_lr"]),
                            "d4_selected_weight_decay": float(d4m["selected_weight_decay"]),
                            "d4_selected_epochs": int(d4m["selected_epochs"]),
                            "d4_mean_inner_val_mse": float(d4m["mean_inner_val_mse"]),
                            "d4_weight_sha256": d4m["weight_sha256"],
                            "case_sha256": c.sha_file(case_v2_dir / f"{key}.npz"),
                            "teacher_target_frame": d4m["teacher_target_frame"],
                        })
                        cs = dict(hm.get("cross_support", {}))
                        cs["D4"] = D4_summary
                        new_pm["cross_support"] = cs
                        c.write_json(pmeta_v2_dir / f"{key}.json", new_pm)
                        done += 1; skipped += int(cached)
                print(json.dumps({"a2s6b_corrected": f"{task}__d{dim}__f{fold}",
                                  "done": done, "cached": skipped}), flush=True)
    return {"done": done, "cached": skipped}


def a2s6b_d4_eval(d4_model, Z1, Z2, device):
    return core.forward_centered_a2s6b(d4_model, Z1, Z2, device)


def _cross_summary(D, D_cross, Z1ev, Z2ev, Z1ref, Z2ref, n_eval, perm, y, K, codes, counts):
    def gm(eta):
        gl = __import__("acmmm.paper_a.a2s6b_core", fromlist=["group_mean_nll_np"]).group_mean_nll_np(
            eta, y, K, codes, counts)
        met = __import__("acmmm.paper_a.a2s6b_core", fromlist=["obs_metrics"]).obs_metrics(eta, y, K)
        return {"nll_group_mean": float(np.mean(gl)), "nll_obs": float(met["nll_mean_obs"]),
                "accuracy": float(met["accuracy"]),
                "balanced_accuracy": float(met["balanced_accuracy"])}
    om = gm(D); cm = gm(D_cross)
    return {"observed_nll_group": om["nll_group_mean"],
            "crossed_nll_group": cm["nll_group_mean"],
            "crossed_minus_observed_nll": float(cm["nll_group_mean"] - om["nll_group_mean"]),
            "observed_accuracy": om["accuracy"], "crossed_accuracy": cm["accuracy"],
            "observed_balanced_accuracy": om["balanced_accuracy"],
            "crossed_balanced_accuracy": cm["balanced_accuracy"]}


def run_a2s7c(stage: Path, device, shard: tuple[int, int] | None) -> dict:
    from acmmm.paper_a import a2s7c_common as c7
    from acmmm.paper_a import a2s7c_core as core7
    from acmmm.paper_a import a2s7c_models as M7
    from acmmm.paper_a import a2s7c_train as tr7

    cfg = c7.read_json(c7.config_path())
    splits = c7.read_json(c.SOURCE_A2S5_STAGE / "prepared/splits_private_v1.json")
    out = stage / "a2s7c_v2"
    d4_dir = out / "models_d4_v2"; d4_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = out / "d4_meta_v2"; meta_dir.mkdir(parents=True, exist_ok=True)
    case_v2_dir = out / "projection_cases_v2"; case_v2_dir.mkdir(parents=True, exist_ok=True)
    pmeta_v2_dir = out / "projection_meta_v2"; pmeta_v2_dir.mkdir(parents=True, exist_ok=True)
    raw_case_dir = c.SOURCE_A2S7C_STAGE / "experiments_v1/projection_cases"
    raw_pmeta_dir = c.SOURCE_A2S7C_STAGE / "projection_meta_v1"
    init_seeds = [int(x) for x in cfg["design"]["init_seeds"]]
    all_keys7 = ([f"s5__{t}__f{f}__{a}__s{se}" for t in A2S5_TASKS for f in range(5)
                  for a in A2S7C_ARCHS for se in init_seeds] +
                 [f"cm__{t}__seed{gs}__{a}__s{se}" for gs in COMM_SEEDS for t in COMM_TASKS
                  for a in A2S7C_ARCHS for se in init_seeds])
    target_keys = set(all_keys7)
    if ONLY_KEYS:
        target_keys &= set(ONLY_KEYS)
    if shard is not None:
        target_keys &= set(all_keys7[shard[0]::shard[1]])
    done = 0; cached_n = 0
    # ---- A2-S5 instances ----
    for task in A2S5_TASKS:
        d = core7.load_a2s5_task(task); K = int(d["K"])
        X1, X2 = d["X1"], d["X2"]; gs_all = d["groups"].astype(str)
        for fold in range(5):
            if not any(k.startswith(f"s5__{task}__f{fold}__") for k in target_keys):
                continue
            fold_keys = [f"s5__{task}__f{fold}__{a}__s{se}" for a in A2S7C_ARCHS for se in init_seeds]
            if all((k not in target_keys) or _outputs_valid(stage, "a2s7c", k) for k in fold_keys):
                continue
            sf = splits["datasets"][task]["outer_folds"][fold]
            tr_idx, ev_idx, inner_splits = core7.a2s5_fold_indices(d, sf, c7.A2S5_BUDGET)
            t1o, _ = core.s5_impute_pca_transform(X1[tr_idx], 32)
            t2o, _ = core.s5_impute_pca_transform(X2[tr_idx], 32)
            outer_student = {"Z1tr": t1o(X1[tr_idx]), "Z2tr": t2o(X2[tr_idx]),
                             "Z1ev": t1o(X1[ev_idx]), "Z2ev": t2o(X2[ev_idx])}
            inner = []
            for inf in inner_splits:
                t1h, _ = core.s5_impute_pca_transform(X1[inf["train_idx"]], 32)
                t2h, _ = core.s5_impute_pca_transform(X2[inf["train_idx"]], 32)
                hist = {"Z1tr": t1h(X1[inf["train_idx"]]), "Z2tr": t2h(X2[inf["train_idx"]]),
                        "Z1va": t1h(X1[inf["val_idx"]]), "Z2va": t2h(X2[inf["val_idx"]])}
                tob = {"Z1tr": t1o(X1[inf["train_idx"]]), "Z2tr": t2o(X2[inf["train_idx"]]),
                       "Z1va": t1o(X1[inf["val_idx"]]), "Z2va": t2o(X2[inf["val_idx"]])}
                _, vcodes, vcounts = core6_group_codes(gs_all[inf["val_idx"]])
                inner.append({"fold": int(inf["fold"]), "hist": hist, "teacher_outer": tob,
                              "student": hist, "val_codes": vcodes, "val_counts": vcounts})
            iid = f"s5__{task}__f{fold}"
            spec = M7.choose_architecture_spec(c7.PRIMARY_DIM, K)
            for arch in A2S7C_ARCHS:
                for seed in init_seeds:
                    key = f"{iid}__{arch}__s{seed}"
                    if key not in target_keys:
                        continue
                    if _outputs_valid(stage, "a2s7c", key):
                        done += 1; cached_n += 1
                        continue
                    teacher_cpu = torch.device("cpu")
                    teacher, _ = core.load_a2s7c_teacher(iid, arch, seed, teacher_cpu, K, spec=spec)
                    tgt_outer_tr = core.forward_centered_a2s7c(
                        teacher, outer_student["Z1tr"], outer_student["Z2tr"], teacher_cpu)
                    d4_model, d4m, is_cached = _select_and_refit_a2s7c(
                        spec, teacher, outer_student, inner, key, seed, cfg, device,
                        d4_dir, meta_dir, tr7, M7, tgt_outer_tr,
                        student_frame="inner_fold_pca")
                    D4 = core.forward_centered_a2s7c(d4_model, outer_student["Z1ev"],
                                                     outer_student["Z2ev"], torch.device("cpu"))
                    _write_corrected_case(raw_case_dir, raw_pmeta_dir, case_v2_dir, pmeta_v2_dir,
                                          key, D4, d4m)
                    done += 1; cached_n += int(is_cached)
        print(json.dumps({"a2s7c_a2s5_corrected": task, "done": done}), flush=True)
    # ---- CoMM instances ----
    for gen_seed in COMM_SEEDS:
        seed_keys = [f"cm__{t}__seed{gen_seed}__{a}__s{se}" for t in COMM_TASKS
                     for a in A2S7C_ARCHS for se in init_seeds]
        if not any(k in target_keys and not _outputs_valid(stage, "a2s7c", k) for k in seed_keys):
            continue
        sd = core.load_comm_seed_objects(gen_seed, 1024)
        bundle = core.comm_seed_corrected_bundle(gen_seed, 32, 1024, sd=sd)
        Z1ev, Z2ev = bundle["outer_teacher"]["Z1_eval"], bundle["outer_teacher"]["Z2_eval"]
        Z1tr_o, Z2tr_o = bundle["outer_teacher"]["Z1_train"], bundle["outer_teacher"]["Z2_train"]
        for task in COMM_TASKS:
            K = 10 if task == "comm_share" else 2
            iid = f"cm__{task}__seed{gen_seed}"
            spec = M7.choose_architecture_spec(c7.PRIMARY_DIM, K)
            inner = []
            for ib in bundle["inner"]:
                nv = int(ib["student"]["Z1va"].shape[0])
                # historical val_metric is mean MSE over pairs -> one code per pair
                inner.append({"fold": int(ib["fold"]), "hist": ib["hist"],
                              "teacher_outer": ib["teacher_outer"], "student": ib["student"],
                              "val_codes": np.arange(nv, dtype=np.int64),
                              "val_counts": np.ones(nv, dtype=np.float64)})
            outer_student = {"Z1tr": Z1tr_o, "Z2tr": Z2tr_o}
            for arch in A2S7C_ARCHS:
                for seed in init_seeds:
                    key = f"{iid}__{arch}__s{seed}"
                    if key not in target_keys:
                        continue
                    if _outputs_valid(stage, "a2s7c", key):
                        done += 1; cached_n += 1
                        continue
                    teacher_cpu = torch.device("cpu")
                    teacher, _ = core.load_a2s7c_teacher(iid, arch, seed, teacher_cpu, K, spec=spec)
                    tgt_outer_tr = core.forward_centered_a2s7c(teacher, Z1tr_o, Z2tr_o, teacher_cpu)
                    d4_model, d4m, is_cached = _select_and_refit_a2s7c(
                        spec, teacher, outer_student, inner, key, seed, cfg, device,
                        d4_dir, meta_dir, tr7, M7, tgt_outer_tr,
                        student_frame="inner_fold_pca_z2_validation_basis_fixed")
                    D4 = core.forward_centered_a2s7c(d4_model, Z1ev, Z2ev, torch.device("cpu"))
                    _write_corrected_case(raw_case_dir, raw_pmeta_dir, case_v2_dir, pmeta_v2_dir,
                                          key, D4, d4m)
                    done += 1; cached_n += int(is_cached)
        print(json.dumps({"a2s7c_comm_corrected_seed": gen_seed, "done": done}), flush=True)
    return {"done": done, "cached": cached_n}


def core6_group_codes(gs):
    from acmmm.paper_a import a2s6b_core as core6
    return core6.group_codes_from_names(gs)


def _write_corrected_case(raw_case_dir, raw_pmeta_dir, case_v2_dir, pmeta_v2_dir,
                          key, D4, d4m):
    z = np.load(raw_case_dir / f"{key}.npz")
    arrs = {k: z[k] for k in z.files}
    arrs["D4"] = D4.astype(np.float32)
    np.savez(case_v2_dir / f"{key}.npz", **arrs)
    pm = c.read_json(raw_pmeta_dir / f"{key}.json")
    new_pm = dict(pm)
    new_pm.update({
        "correction_version": CORRECTION_VERSION,
        "historical_d4_selected_lr": pm.get("d4_selected_lr"),
        "historical_d4_selected_weight_decay": pm.get("d4_selected_weight_decay"),
        "historical_d4_selected_epochs": pm.get("d4_selected_epochs"),
        "historical_d4_weight_sha256": pm.get("d4_weight_sha256"),
        "historical_case_sha256": pm.get("case_sha256"),
        "d4_selected_lr": float(d4m["selected_lr"]),
        "d4_selected_weight_decay": float(d4m["selected_weight_decay"]),
        "d4_selected_epochs": int(d4m["selected_epochs"]),
        "d4_mean_inner_val_mse": float(d4m["mean_inner_val_mse"]),
        "d4_weight_sha256": d4m["weight_sha256"],
        "case_sha256": c.sha_file(case_v2_dir / f"{key}.npz"),
        "teacher_target_frame": d4m["teacher_target_frame"],
        "student_input_frame": d4m["student_input_frame"],
    })
    c.write_json(pmeta_v2_dir / f"{key}.json", new_pm)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["a2s6b", "a2s7c", "all"], default="all")
    ap.add_argument("--shard", default=os.environ.get("A2S7CR_SHARD", ""))
    ap.add_argument("--only-keys", default="")
    ap.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    args = ap.parse_args()
    global ONLY_KEYS
    if args.only_keys.strip():
        ONLY_KEYS = {x.strip() for x in args.only_keys.split(",") if x.strip()}
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    torch.set_num_threads(1)
    c.setup_torch_determinism()
    t0 = time.time()
    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        device = torch.device("cuda:0")
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    stage = c.stage()
    shard = None
    if args.shard.strip():
        a, b = args.shard.strip().split("/")
        shard = (int(a), int(b))
    out: dict[str, Any] = {"schema_version": "paper_a_a2s7cr_d4_correction_receipt_v1",
                           "status": "A2S7CR_D4_CORRECTION_COMPUTED",
                           "starting_head": c.AUDIT_START_HEAD,
                           "correction_version": CORRECTION_VERSION,
                           "device": str(device), "part": args.part,
                           "shard": args.shard}
    if args.part in ("a2s6b", "all"):
        out["a2s6b"] = run_a2s6b(stage, device, shard)
    if args.part in ("a2s7c", "all"):
        out["a2s7c"] = run_a2s7c(stage, device, shard)
    out["timing"] = {"wall_s": float(time.time() - t0),
                     "process_cpu_s": c.process_cpu_seconds(),
                     "children_cpu_s": c.children_cpu_seconds()}
    out_dir = stage / "d4_correction_v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.part}" + (f"_shard{args.shard.replace('/', 'of')}" if args.shard else "") + ("_gate" if ONLY_KEYS else "")
    priv = out_dir / f"d4_correction_summary{suffix}.json"
    c.write_json(priv, out)
    pub = c.PUBLIC_RECEIPT_DIR / f"A2S7CR_D4_CORRECTION_RECEIPT{suffix}.json"
    pub_out = dict(out)
    pub_out["private_summary_sha256"] = c.sha_file(priv)
    c.write_json(pub, pub_out)
    print(json.dumps({"status": out["status"], "part": args.part,
                      "a2s6b": out.get("a2s6b"), "a2s7c": out.get("a2s7c"),
                      "timing": out["timing"],
                      "receipt_sha256": c.sha_file(pub)}, indent=2))


if __name__ == "__main__":
    main()
