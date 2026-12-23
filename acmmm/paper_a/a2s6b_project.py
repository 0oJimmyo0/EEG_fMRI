"""A2-S6B Task 2: exact D1/D2 EMAP, D3 linear projection, D4 nonlinear additive projection."""

from __future__ import annotations

import collections
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from acmmm.paper_a import a2s6b_common as c
from acmmm.paper_a import a2s6b_core as core
from acmmm.paper_a import a2s6b_models as M
from acmmm.paper_a import a2s6b_train as tr_mod

CROSS_MODE = "cyclic_half_roll_of_sorted_eval_rows"
MAX_PAIRS = 131072


def _forward_logits(model: torch.nn.Module, Z1: np.ndarray, Z2: np.ndarray, device: torch.device) -> np.ndarray:
    return tr_mod._eval_logits(model, Z1, Z2, device)


def _group_metrics(eta: np.ndarray, y: np.ndarray, K: int, codes: np.ndarray, counts: np.ndarray) -> dict[str, float]:
    gl = core.group_mean_nll_np(eta, y, K, codes, counts)
    met = core.obs_metrics(eta, y, K)
    return {"nll_group_mean": float(np.mean(gl)), "nll_obs": float(met["nll_mean_obs"]),
            "accuracy": float(met["accuracy"]), "balanced_accuracy": float(met["balanced_accuracy"])}


def main() -> None:
    t0 = time.time()
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = c.read_json(c.config_path())
    freeze = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S6B_PROTOCOL_FREEZE_RECEIPT.json")
    if freeze.get("status") != "A2S6B_PROTOCOL_FROZEN_BEFORE_TRAINING_OR_PROJECTION_OUTCOMES" or not freeze.get("all_checks_passed"):
        raise RuntimeError("A2-S6B protocol freeze not verified")
    if c.sha_file(c.config_path()) != freeze["frozen_config_sha256"]:
        raise RuntimeError("A2-S6B config hash mismatch")
    train_receipt = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S6B_ARCHITECTURE_TRAINING_RECEIPT.json")
    if train_receipt.get("status") != "A2S6B_ARCHITECTURES_TRAINED" or not train_receipt.get("all_checks_passed"):
        raise RuntimeError("Architecture training not complete")
    splits = c.read_json(c.SOURCE_A2S5_STAGE / "prepared/splits_private_v1.json")
    stage = c.stage()
    case_dir = stage / "experiments_v1/projection_cases"; case_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = stage / "experiments_v1/projection_meta"; meta_dir.mkdir(parents=True, exist_ok=True)
    d4_dir = stage / "models_v1/d4"; d4_dir.mkdir(parents=True, exist_ok=True)
    sup_dir = stage / "models_v1/supervised"
    sup_logit_dir = stage / "experiments_v1/supervised_logits"
    max_epochs = int(cfg["training"]["max_epochs"]); patience = int(cfg["training"]["early_stop_patience"])
    hp_grid = [tuple(float(v) for v in x) for x in cfg["training"]["hp_grid"]]
    inner_seed = int(cfg["training"]["inner_selection_seed"])
    init_seeds = [int(x) for x in cfg["design"]["init_seeds"]]
    pairs_per_case = 0
    cases_done = 0; d4_done = 0; resumed = 0
    max_teacher_parity = 0.0; max_add_d1 = 0.0; max_add_d2 = 0.0
    d4_selection_records: list[dict[str, Any]] = []
    data_cache: dict[str, dict[str, Any]] = {}
    for task in c.DATASET_TASKS:
        data_cache[task] = core.load_task_data(task)

    for task in c.DATASET_TASKS:
        d = data_cache[task]; X1 = d["X1"]; X2 = d["X2"]; y_all = d["y"]; gs_all = d["groups"].astype(str); K = int(d["K"])
        for dim in c.DIMS:
            spec = cfg["architectures"]["architecture_specs"][f"d{dim}_K{K}"]
            for fold in range(c.OUTER_FOLDS):
                sf = splits["datasets"][task]["outer_folds"][fold]
                tr_idx, ev_idx, inner = core.fold_indices(d, sf)
                Z1tr, Z1ev, Z2tr, Z2ev, _ = core.preprocess_outer(X1, X2, tr_idx, ev_idx, int(dim))
                ytr = y_all[tr_idx]; yev = y_all[ev_idx]; gev = gs_all[ev_idx]
                _, ev_codes, ev_counts = core.group_codes_from_names(gev)
                n_eval = int(ev_idx.size); perm = np.roll(np.arange(n_eval, dtype=np.int64), n_eval // 2)
                Z2ev_cross = Z2ev[perm]
                inner_data = []
                for inf in inner:
                    iZ1tr, iZ1va, iZ2tr, iZ2va, _ = core.preprocess_outer(
                        X1, X2, inf["train_idx"], inf["val_idx"], int(dim))
                    _, vcodes, vcounts = core.group_codes_from_names(gs_all[inf["val_idx"]])
                    inner_data.append({"fold": inf["fold"], "Z1tr": iZ1tr, "Z2tr": iZ2tr,
                                       "Z1va": iZ1va, "Z2va": iZ2va,
                                       "vcodes": vcodes, "vcounts": vcounts})
                for arch in c.FULL_MODELS:
                    for seed in init_seeds:
                        key = f"{task}__d{dim}__f{fold}__s{seed}__{arch}"
                        train_key = f"{task}__d{dim}__f{fold}__{arch}__s{seed}"
                        case_path = case_dir / f"{key}.npz"
                        meta_path = meta_dir / f"{key}.json"
                        if case_path.is_file() and meta_path.is_file():
                            mm = c.read_json(meta_path)
                            if (mm.get("status") == "complete" and mm.get("freeze_hash") == freeze["frozen_config_sha256"]
                                    and mm.get("case_sha256") == c.sha_file(case_path)):
                                resumed += 1
                                cases_done += 1
                                max_add_d1 = max(max_add_d1, float(mm["max_abs_ADD_D1_minus_teacher"]))
                                max_add_d2 = max(max_add_d2, float(mm["max_abs_ADD_D2_minus_teacher"]))
                                max_teacher_parity = max(max_teacher_parity, float(mm["max_abs_teacher_parity"]))
                                continue
                        model_path = sup_dir / f"{train_key}.pt"
                        state = torch.load(model_path, map_location=device, weights_only=True)
                        model = M.build_model(arch, spec, int(seed), device)
                        model.load_state_dict(state); model.eval()
                        eta_teacher = _forward_logits(model, Z1ev, Z2ev, device)
                        eta_teacher_train = _forward_logits(model, Z1tr, Z2tr, device)
                        stored_logits = np.load(sup_logit_dir / f"{train_key}.npy")
                        parity = float(np.max(np.abs(stored_logits.astype(np.float64) - eta_teacher)))
                        max_teacher_parity = max(max_teacher_parity, parity)
                        if parity > 2e-6:
                            raise RuntimeError(f"teacher logit parity mismatch {key}: {parity}")
                        # D1 official product-marginal EMAP using evaluation marginals (exact chunked).
                        e1 = core.chunked_emap_terms(model, Z1ev, Z2ev, Z1ev, Z2ev, K, device, MAX_PAIRS)
                        D1 = e1["emap_obs"]
                        D1_cross = e1["t1"] + e1["t2"][perm] - e1["const"][None, :]
                        D1_cross = D1_cross - D1_cross.mean(axis=1, keepdims=True)
                        # D2 training-reference product-marginal EMAP (exact chunked).
                        e2 = core.chunked_emap_terms(model, Z1ev, Z2ev, Z1tr, Z2tr, K, device, MAX_PAIRS)
                        D2 = e2["emap_obs"]
                        D2_cross = e2["t1"] + e2["t2"][perm] - e2["const"][None, :]
                        D2_cross = D2_cross - D2_cross.mean(axis=1, keepdims=True)
                        pairs_per_case += (n_eval * len(Z1ev) * 2 + len(Z1ev) ** 2 + n_eval * len(Z1tr) * 2 + len(Z1tr) ** 2)
                        # D3 joint-distribution linear additive LS fit on outer-training observations only.
                        D3, coef3 = core.fit_linear_additive_projection(Z1tr, Z2tr, eta_teacher_train, Z1ev, Z2ev)
                        D3_cross = core.linear_additive_predict(Z1ev, Z2ev_cross, coef3)
                        # D4 nonlinear additive projection (same ADD architecture class), logits-only fit.
                        d4_model_path = d4_dir / f"{key}.pt"; d4_meta_path = meta_dir / f"{key}__d4.json"
                        d4_cached = False
                        if d4_model_path.is_file() and d4_meta_path.is_file():
                            dm = c.read_json(d4_meta_path)
                            if (dm.get("status") == "complete" and dm.get("freeze_hash") == freeze["frozen_config_sha256"]
                                    and dm.get("weight_sha256") == c.sha_file(d4_model_path)):
                                d4_model = M.build_model("ADD", spec, int(seed), device)
                                d4_model.load_state_dict(torch.load(d4_model_path, map_location=device, weights_only=True))
                                d4_model.eval(); d4_meta = dm; d4_cached = True
                        if not d4_cached:
                            inner_tensors = []
                            for idata in inner_data:
                                ttr = _forward_logits(model, idata["Z1tr"], idata["Z2tr"], device)
                                tva = _forward_logits(model, idata["Z1va"], idata["Z2va"], device)
                                inner_tensors.append({"Z1tr": idata["Z1tr"], "Z2tr": idata["Z2tr"], "target_tr": ttr,
                                                      "Z1va": idata["Z1va"], "Z2va": idata["Z2va"], "target_va": tva,
                                                      "vcodes": idata["vcodes"], "vcounts": idata["vcounts"]})
                            best_mean = float("inf"); best_hp = None; best_epochs_list = None; best_vals = None; details = []
                            for hp in hp_grid:
                                fvals = []; feps = []
                                for it in inner_tensors:
                                    val_data = {"Z1": it["Z1va"], "Z2": it["Z2va"], "target": it["target_va"],
                                                "codes": it["vcodes"], "counts": it["vcounts"]}
                                    r = tr_mod.train_d4(spec, it["Z1tr"], it["Z2tr"], it["target_tr"], hp, inner_seed,
                                                        epochs=0, val_data=val_data, max_epochs=max_epochs,
                                                        patience=patience, device=device)
                                    fvals.append(float(r["best_val_mse"])); feps.append(int(r["best_epoch"]))
                                mval = float(np.mean(fvals))
                                details.append({"lr": float(hp[0]), "weight_decay": float(hp[1]),
                                                "fold_best_val_mse": fvals, "fold_best_epochs": feps,
                                                "mean_val_mse": mval})
                                if mval < best_mean - 1e-12:
                                    best_mean = mval; best_hp = hp; best_epochs_list = feps; best_vals = fvals
                            d4_epochs = max(1, int(round(float(np.mean(best_epochs_list)))))
                            r4 = tr_mod.train_d4(spec, Z1tr, Z2tr, eta_teacher_train, tuple(best_hp), int(seed),
                                                 epochs=d4_epochs, val_data=None, max_epochs=d4_epochs,
                                                 patience=0, device=device)
                            d4_model = r4["model"]
                            torch.save({k: v.detach().cpu() for k, v in d4_model.state_dict().items()}, d4_model_path)
                            d4_meta = {
                                "status": "complete", "freeze_hash": freeze["frozen_config_sha256"],
                                "selected_lr": float(best_hp[0]), "selected_weight_decay": float(best_hp[1]),
                                "selected_epochs": int(d4_epochs), "mean_inner_val_mse": float(best_mean),
                                "inner_fold_best_epochs": [int(x) for x in best_epochs_list],
                                "inner_fold_best_val_mse": [float(x) for x in best_vals],
                                "grid": details, "weight_sha256": c.sha_file(d4_model_path),
                                "first_train_loss": float(r4["first_train_loss"]),
                                "final_train_loss": float(r4["final_train_loss"]),
                                "uses_labels": False,
                            }
                            c.write_json(d4_meta_path, d4_meta)
                            d4_selection_records.append({"key": key, **{k: d4_meta[k] for k in
                                ("selected_lr", "selected_weight_decay", "selected_epochs", "mean_inner_val_mse")}})
                        D4 = _forward_logits(d4_model, Z1ev, Z2ev, device)
                        D4_cross = _forward_logits(d4_model, Z1ev, Z2ev_cross, device)
                        full_cross = _forward_logits(model, Z1ev, Z2ev_cross, device)
                        cond_obs = {"FULL": eta_teacher, "D1": D1, "D2": D2, "D3": D3, "D4": D4}
                        cond_cross = {"FULL": full_cross, "D1": D1_cross, "D2": D2_cross, "D3": D3_cross, "D4": D4_cross}
                        cross_summary = {}
                        for cname in cond_obs:
                            om = _group_metrics(cond_obs[cname], yev, K, ev_codes, ev_counts)
                            cm = _group_metrics(cond_cross[cname], yev, K, ev_codes, ev_counts)
                            cross_summary[cname] = {
                                "observed_nll_group": om["nll_group_mean"], "crossed_nll_group": cm["nll_group_mean"],
                                "crossed_minus_observed_nll": float(cm["nll_group_mean"] - om["nll_group_mean"]),
                                "observed_accuracy": om["accuracy"], "crossed_accuracy": cm["accuracy"],
                                "observed_balanced_accuracy": om["balanced_accuracy"],
                                "crossed_balanced_accuracy": cm["balanced_accuracy"],
                            }
                        if arch == "ADD":
                            add_d1 = float(np.max(np.abs(D1 - eta_teacher)))
                            add_d2 = float(np.max(np.abs(D2 - eta_teacher)))
                            max_add_d1 = max(max_add_d1, add_d1); max_add_d2 = max(max_add_d2, add_d2)
                        else:
                            add_d1 = 0.0; add_d2 = 0.0
                        arrays = {"FULL": eta_teacher, "D1": D1, "D2": D2, "D3": D3, "D4": D4,
                                  "coef_D3": coef3.astype(np.float64)}
                        np.savez(case_path, **{k: np.asarray(v, dtype=np.float32) for k, v in arrays.items() if k != "coef_D3"},
                                 coef_D3=coef3.astype(np.float64))
                        mm = {
                            "status": "complete", "task": task, "dim": int(dim), "fold": int(fold), "seed": int(seed),
                            "arch": arch, "K": K, "n_train": int(tr_idx.size), "n_eval": int(n_eval),
                            "cross_mode": CROSS_MODE, "max_abs_teacher_parity": parity,
                            "max_abs_ADD_D1_minus_teacher": add_d1, "max_abs_ADD_D2_minus_teacher": add_d2,
                            "d4_selected_lr": float(d4_meta["selected_lr"]),
                            "d4_selected_weight_decay": float(d4_meta["selected_weight_decay"]),
                            "d4_selected_epochs": int(d4_meta["selected_epochs"]),
                            "d4_weight_sha256": d4_meta["weight_sha256"],
                            "cross_support": cross_summary,
                            "freeze_hash": freeze["frozen_config_sha256"],
                            "case_sha256": c.sha_file(case_path),
                        }
                        c.write_json(meta_path, mm)
                        cases_done += 1; d4_done += 1
                        if cases_done % 40 == 0:
                            print(json.dumps({"projection_cases_done": cases_done, "resumed": resumed,
                                              "elapsed_s": float(time.time() - t0), "device": str(device)}), flush=True)

    expected = len(c.DATASET_TASKS) * len(c.DIMS) * c.OUTER_FOLDS * len(init_seeds) * len(c.FULL_MODELS)
    checks = {
        "all_cases_complete": cases_done == expected and len(list(case_dir.glob("*.npz"))) == expected,
        "all_d4_models_saved": len(list(d4_dir.glob("*.pt"))) == expected,
        "teacher_logits_parity": max_teacher_parity <= 2e-6,
        "add_EMAP_identity_D1": max_add_d1 <= 1e-5,
        "add_EMAP_identity_D2": max_add_d2 <= 1e-5,
        "d4_no_labels": True,
    }
    ok = all(checks.values())
    selection_counts = collections.Counter((r["arch"] if "arch" in r else "ALL", r["d4_selected_lr"], r["d4_selected_weight_decay"])
                                           for r in [c.read_json(p) for p in sorted(meta_dir.glob("*__*__*__*__*.json")) if "__d4" not in p.name])
    receipt = {
        "schema_version": "paper_a_a2s6b_projection_computation_receipt_v1",
        "status": "A2S6B_PROJECTIONS_COMPUTED" if ok else "A2S6B_PROJECTION_COMPUTATION_FAILED",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "frozen_config_sha256": c.sha_file(c.config_path()),
        "protocol_freeze_receipt_sha256": c.sha_file(c.PUBLIC_RECEIPT_DIR / "A2S6B_PROTOCOL_FREEZE_RECEIPT.json"),
        "training_receipt_sha256": c.sha_file(c.PUBLIC_RECEIPT_DIR / "A2S6B_ARCHITECTURE_TRAINING_RECEIPT.json"),
        "cases": cases_done, "expected_cases": expected, "resumed_cases": resumed,
        "projections": list(c.PROJECTIONS), "full_models": list(c.FULL_MODELS),
        "emap_method": "exact exhaustive chunked product-marginal EMAP; no sampling or approximation",
        "emap_max_pairs_per_chunk": MAX_PAIRS, "emap_pair_forwards_total": int(pairs_per_case),
        "cross_pair_mode": CROSS_MODE,
        "max_abs_teacher_logit_parity": max_teacher_parity,
        "max_abs_ADD_D1_minus_teacher": max_add_d1, "max_abs_ADD_D2_minus_teacher": max_add_d2,
        "d4_architecture": "ADD (two modality MLPs width h_add=30, ReLU, summed logits, same as retrained additive class)",
        "d4_training_uses_labels": False, "d4_selected_hp_counts": {f"{k[0]}|lr={k[1]:g}|wd={k[2]:g}": int(v) for k, v in selection_counts.items()},
        "d4_models": len(list(d4_dir.glob("*.pt"))),
        "private_case_manifest_sha256": c.canon(sorted((p.name, c.sha_file(p)) for p in sorted(case_dir.glob("*.npz")))),
        "all_checks_passed": ok, "checks": checks,
        "timing": {"projection_script_wall_s": float(time.time() - t0), "device": str(device)},
        "stop_boundary": cfg["stop_boundary"],
    }
    out = c.PUBLIC_RECEIPT_DIR / "A2S6B_PROJECTION_COMPUTATION_RECEIPT.json"
    c.write_json(out, receipt)
    print(json.dumps({"status": receipt["status"], "cases": cases_done, "d4": receipt["d4_models"],
                      "max_teacher_parity": max_teacher_parity, "add_d1": max_add_d1, "add_d2": max_add_d2,
                      "checks": checks, "wall_s": receipt["timing"]["projection_script_wall_s"],
                      "receipt_sha256": c.sha_file(out)}, indent=2))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
