"""A2-S7C Task 2: exact D1/D2 EMAP, D3 linear additive, D4 nonlinear ADD distillation."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from acmmm.paper_a import a2s7c_common as c
from acmmm.paper_a import a2s7c_core as core
from acmmm.paper_a import a2s7c_models as M
from acmmm.paper_a import a2s7c_train as tr_mod


def _load_teacher(arch: str, spec: dict[str, Any], seed: int, path: Path,
                  device: torch.device):
    model = M.build_model(arch, spec, int(seed), device)
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def _d4_fit_for_teacher(spec: dict[str, Any], inst: dict[str, Any], teacher: torch.nn.Module,
                        key: str, outer_seed: int, cfg: dict[str, Any], freeze_hash: str,
                        device: torch.device, d4_dir: Path, meta_dir: Path) -> tuple[torch.nn.Module, dict[str, Any], bool]:
    d4_model_path = d4_dir / f"{key}.pt"
    d4_meta_path = meta_dir / f"{key}__d4.json"
    if d4_model_path.is_file() and d4_meta_path.is_file():
        dm = c.read_json(d4_meta_path)
        if (dm.get("status") == "complete" and dm.get("freeze_hash") == freeze_hash and
                dm.get("weight_sha256") == c.sha_file(d4_model_path)):
            m = M.build_model("ADD", spec, int(outer_seed), device)
            m.load_state_dict(torch.load(d4_model_path, map_location=device, weights_only=True))
            m.eval()
            return m, dm, True
    max_epochs = int(cfg["training"]["max_epochs"])
    patience = int(cfg["training"]["early_stop_patience"])
    hp_grid = [tuple(float(v) for v in x) for x in cfg["training"]["hp_grid"]]
    inner_seed = int(cfg["training"]["inner_selection_seed"])
    inner_tensors = []
    for idata in inst["inner"]:
        ttr = tr_mod.eval_logits(teacher, idata["Z1tr"], idata["Z2tr"], device)
        tva = tr_mod.eval_logits(teacher, idata["Z1va"], idata["Z2va"], device)
        inner_tensors.append({
            "Z1tr": idata["Z1tr"], "Z2tr": idata["Z2tr"], "target_tr": ttr,
            "Z1va": idata["Z1va"], "Z2va": idata["Z2va"], "target_va": tva,
            "codes": idata["val_codes"], "counts": idata["val_counts"],
        })
    details = []
    best_mean = float("inf"); best_hp = None; best_epochs = None; best_vals = None
    for hp in hp_grid:
        fvals = []; feps = []
        for it in inner_tensors:
            val_data = {"Z1": it["Z1va"], "Z2": it["Z2va"], "target": it["target_va"],
                        "codes": it["codes"], "counts": it["counts"]}
            r = tr_mod.train_d4(spec, it["Z1tr"], it["Z2tr"], it["target_tr"], hp, inner_seed,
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
    target_tr = tr_mod.eval_logits(teacher, inst["Z1tr"], inst["Z2tr"], device)
    r4 = tr_mod.train_d4(spec, inst["Z1tr"], inst["Z2tr"], target_tr, tuple(best_hp),
                         int(outer_seed), epochs=int(d4_epochs), val_data=None,
                         max_epochs=int(d4_epochs), patience=0, device=device)
    d4_model = r4["model"]
    torch.save({k: v.detach().cpu() for k, v in d4_model.state_dict().items()}, d4_model_path)
    dm = {
        "status": "complete", "freeze_hash": freeze_hash, "key": key,
        "selected_lr": float(best_hp[0]), "selected_weight_decay": float(best_hp[1]),
        "selected_epochs": int(d4_epochs), "mean_inner_val_mse": float(best_mean),
        "inner_fold_best_epochs": [int(x) for x in best_epochs],
        "inner_fold_best_val_mse": [float(x) for x in best_vals],
        "grid": details, "weight_sha256": c.sha_file(d4_model_path),
        "first_train_loss": float(r4["first_train_loss"]),
        "final_train_loss": float(r4["final_train_loss"]),
        "uses_labels": False, "architecture_class": "ADD",
        "inner_val_metric_groups": inst["val_metric"],
    }
    c.write_json(d4_meta_path, dm)
    return d4_model, dm, False


def main() -> None:
    t0 = time.time()
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = c.read_json(c.config_path())
    freeze = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S7C_PROTOCOL_FREEZE_RECEIPT.json")
    if freeze.get("status") != "A2S7C_PROTOCOL_FROZEN_BEFORE_TRAINING_OR_PROJECTION_OUTCOMES" or not freeze.get("all_checks_passed"):
        raise RuntimeError("A2-S7C protocol freeze not verified")
    if c.sha_file(c.config_path()) != freeze["frozen_config_sha256"]:
        raise RuntimeError("A2-S7C config hash mismatch")
    freeze_hash = freeze["frozen_config_sha256"]
    train_rec = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S7C_ARCHITECTURE_TRAINING_RECEIPT.json")
    if train_rec.get("status") != "A2S7C_ARCHITECTURES_TRAINED" or not train_rec.get("all_checks_passed"):
        raise RuntimeError("architecture training not complete")
    stage = c.stage()
    model_dir = stage / "models_v1/supervised"
    logit_dir = stage / "experiments_v1/supervised_logits"
    meta_dir_in = stage / "experiments_v1/supervised_meta"
    case_dir = stage / "experiments_v1/projection_cases"; case_dir.mkdir(parents=True, exist_ok=True)
    pmeta_dir = stage / "projection_meta_v1"; pmeta_dir.mkdir(parents=True, exist_ok=True)
    d4_dir = stage / "models_v1/d4"; d4_dir.mkdir(parents=True, exist_ok=True)
    init_seeds = [int(x) for x in cfg["design"]["init_seeds"]]
    max_pairs = int(cfg["projections"].get("max_forward_pairs_per_chunk", c.EMAP_MAX_PAIRS))
    shard_env = os.environ.get("A2S7C_SHARD", "").strip()
    if shard_env:
        shard_i, n_shards = (int(x) for x in shard_env.split("/"))
    else:
        shard_i, n_shards = 0, 1
    resumed = 0; cases_done = 0; d4_done = 0; d4_cached = 0
    max_teacher_parity = 0.0
    max_d1_centering = 0.0; max_d2_centering = 0.0
    emap_pair_counts = {"D1_unique_pairs": 0, "D2_unique_pairs": 0}
    for inst_position, inst in enumerate(core.iter_instances()):
        if n_shards > 1 and (inst_position % n_shards) != shard_i:
            continue
        spec = M.choose_architecture_spec(c.PRIMARY_DIM, int(inst["K"]))
        for arch in M.ARCHS:
            for seed in init_seeds:
                key = f"{inst['instance_id']}__{arch}__s{seed}"
                case_path = case_dir / f"{key}.npz"
                pmeta_path = pmeta_dir / f"{key}.json"
                if case_path.is_file() and pmeta_path.is_file():
                    pm = c.read_json(pmeta_path)
                    if (pm.get("status") == "complete" and pm.get("freeze_hash") == freeze_hash and
                            pm.get("case_sha256") == c.sha_file(case_path)):
                        resumed += 1; cases_done += 1
                        max_teacher_parity = max(max_teacher_parity, float(pm["teacher_parity_max_abs"]))
                        continue
                teacher_path = model_dir / f"{key}.pt"
                stored_path = logit_dir / f"{key}.npy"
                teacher = _load_teacher(arch, spec, seed, teacher_path, device)
                eta_teacher = tr_mod.eval_logits(teacher, inst["Z1ev"], inst["Z2ev"], device)
                stored_logits = np.load(stored_path).astype(np.float64)
                parity = float(np.max(np.abs(stored_logits - eta_teacher)))
                max_teacher_parity = max(max_teacher_parity, parity)
                if parity > 1e-5:
                    raise RuntimeError(f"teacher logit parity mismatch {key}: {parity}")
                Z1tr, Z2tr = inst["Z1tr"], inst["Z2tr"]
                Z1ev, Z2ev = inst["Z1ev"], inst["Z2ev"]
                K = int(inst["K"])
                # D1 evaluation-reference product-marginal EMAP
                e1 = core.emap_weighted_terms(teacher, Z1ev, Z2ev, Z1ev, Z2ev, K, device, max_pairs)
                D1 = e1["emap_obs"]
                # D2 training-reference product-marginal EMAP
                e2 = core.emap_weighted_terms(teacher, Z1ev, Z2ev, Z1tr, Z2tr, K, device, max_pairs)
                D2 = e2["emap_obs"]
                max_d1_centering = max(max_d1_centering, float(np.max(np.abs(D1.mean(axis=1)))))
                max_d2_centering = max(max_d2_centering, float(np.max(np.abs(D2.mean(axis=1)))))
                # D3 training-joint linear additive OLS
                eta_train = tr_mod.eval_logits(teacher, Z1tr, Z2tr, device)
                D3, coef3 = core.fit_linear_additive_projection(Z1tr, Z2tr, eta_train, Z1ev, Z2ev)
                # D4 training-joint nonlinear ADD-class logit distillation
                d4_model, d4_meta, cached = _d4_fit_for_teacher(
                    spec, inst, teacher, key, seed, cfg, freeze_hash, device, d4_dir, pmeta_dir)
                if cached:
                    d4_cached += 1
                else:
                    d4_done += 1
                D4 = tr_mod.eval_logits(d4_model, Z1ev, Z2ev, device)
                FULL = eta_teacher
                np.savez(case_path,
                         FULL=FULL.astype(np.float32), D1=D1.astype(np.float32),
                         D2=D2.astype(np.float32), D3=D3.astype(np.float32),
                         D4=D4.astype(np.float32))
                u1e = len(np.unique(Z1ev, axis=0)); u2e = len(np.unique(Z2ev, axis=0))
                u1r = len(np.unique(Z1tr, axis=0)); u2r = len(np.unique(Z2tr, axis=0))
                d1_pairs = int(u1e * u2e + u1e * u2e + u1e * u2e)
                d2_pairs = int(u1e * u2r + u1r * u2e + u1r * u2r)
                emap_pair_counts["D1_unique_pairs"] += d1_pairs
                emap_pair_counts["D2_unique_pairs"] += d2_pairs
                pm = {
                    "status": "complete", "freeze_hash": freeze_hash, "key": key,
                    "instance_id": inst["instance_id"], "domain": inst["domain"],
                    "task": inst["task"], "fold": inst["fold"], "generation_seed": inst["seed"],
                    "arch": arch, "init_seed": int(seed), "K": K,
                    "n_train": int(inst["n_train"]), "n_eval": int(inst["n_eval"]),
                    "teacher_parity_max_abs": parity,
                    "d1_unique_m1_eval": int(u1e), "d1_unique_m2_eval": int(u2e),
                    "d2_unique_m1_train": int(u1r), "d2_unique_m2_train": int(u2r),
                    "d1_unique_pair_forwards": d1_pairs, "d2_unique_pair_forwards": d2_pairs,
                    "emap_method": "exact weighted unique-value product-marginal averaging",
                    "d3_coef_sha256": c.arr_sha(coef3),
                    "d3_coef_l2": float(np.linalg.norm(coef3)),
                    "d4_weight_sha256": d4_meta["weight_sha256"],
                    "d4_selected_lr": d4_meta["selected_lr"],
                    "d4_selected_weight_decay": d4_meta["selected_weight_decay"],
                    "d4_selected_epochs": d4_meta["selected_epochs"],
                    "d4_mean_inner_val_mse": d4_meta["mean_inner_val_mse"],
                    "case_sha256": c.sha_file(case_path),
                    "uses_eval_labels_for_d3_d4": False,
                }
                c.write_json(pmeta_path, pm)
                cases_done += 1
        print(json.dumps({"projected_instance": inst["instance_id"], "cases_done": cases_done}), flush=True)
    total_instances = len(c.A2S5_TASKS) * c.OUTER_FOLDS + len(c.COMM_TASKS) * len(c.COMM_GENERATION_SEEDS)
    expected_cases_all = total_instances * len(M.ARCHS) * len(init_seeds)
    expected_cases = expected_cases_all if n_shards == 1 else (expected_cases_all // n_shards)
    if n_shards > 1:
        print(json.dumps({"shard": shard_env, "cases_done": cases_done,
                          "expected_cases_shard": expected_cases,
                          "shard_ok": bool(cases_done == expected_cases)}), flush=True)
        if cases_done != expected_cases:
            raise SystemExit(1)
        return
    checks = {
        "all_cases_complete": cases_done == expected_cases,
        "teacher_parity_within_1e-5": max_teacher_parity <= 1e-5,
        "d1_centered": max_d1_centering <= 1e-12,
        "d2_centered": max_d2_centering <= 1e-12,
        "all_d4_models_present": all(
            (d4_dir / f"{p.stem.split('__d4')[0]}.pt").is_file()
            for p in pmeta_dir.glob("*__d4.json")),
        "d4_uses_no_labels": True,
    }
    ok = all(checks.values())
    receipt = {
        "schema_version": "paper_a_a2s7c_projection_computation_receipt_v1",
        "status": "A2S7C_PROJECTIONS_COMPUTED" if ok else "A2S7C_PROJECTION_COMPUTATION_FAILED",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "frozen_config_sha256": freeze_hash,
        "cases_expected": int(expected_cases_all), "cases_completed": int(cases_done),
        "cases_resumed": int(resumed), "d4_fits_new": int(d4_done), "d4_fits_cached": int(d4_cached),
        "max_teacher_parity_abs": float(max_teacher_parity),
        "max_d1_abs_row_mean": float(max_d1_centering),
        "max_d2_abs_row_mean": float(max_d2_centering),
        "emap_pair_counts": emap_pair_counts,
        "all_checks_passed": bool(ok), "checks": checks,
        "timing": {"projection_cpu_s": c.process_cpu_seconds(),
                   "projection_wall_s": float(time.time() - t0)},
        "stop_boundary": "STOP after A2-S7C; no sealed evaluation or additional experiments.",
    }
    out = c.PUBLIC_RECEIPT_DIR / "A2S7C_PROJECTION_COMPUTATION_RECEIPT.json"
    c.write_json(out, receipt)
    print(json.dumps({"status": receipt["status"], "checks": checks,
                      "receipt_sha256": c.sha_file(out)}, indent=2))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
