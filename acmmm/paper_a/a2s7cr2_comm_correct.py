"""A2-S7C-R2 CoMM supervised correction (selection gate phase + outer/projection phase).

New versioned artifacts only under isolated stage paper_a-a2s7cr2. Historical code,
protocols, receipts and private outputs are read-only.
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

from acmmm.paper_a import a2s7cr2_common as c
from acmmm.paper_a import a2s7cr2_comm_v2 as v2
from acmmm.paper_a import a2s7c_common as c7
from acmmm.paper_a import a2s7c_core as core7
from acmmm.paper_a import a2s7c_models as M7
from acmmm.paper_a import a2s7c_train as tr7
from acmmm.paper_a import a2s7cr_core as coreCR


def _atomic_npz(path: Path, **arrays: Any) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + f".tmp{os.getpid()}" + path.suffix)
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _atomic_save_torch(path: Path, obj: Any) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_json(path: Path, obj: Any) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def build_inst(loader_data: dict[str, Any], task: str, seed: int) -> dict[str, Any]:
    td = loader_data["tasks"][task]
    inner = []
    for raw in td["inner"]:
        nv = int(raw["y_val"].size)
        inner.append({
            "fold": int(raw["fold"]),
            "Z1tr": raw["Z1_train"], "Z2tr": raw["Z2_train"], "ytr": raw["y_train"],
            "Z1va": raw["Z1_val"], "Z2va": raw["Z2_val"], "yva": raw["y_val"],
            "val_codes": np.arange(nv, dtype=np.int64),
            "val_counts": np.ones(nv, dtype=np.float64),
            "raw": raw,
        })
    return {
        "instance_id": f"cm__{task}__seed{int(seed)}", "domain": "comm", "task": task,
        "fold": None, "seed": int(seed), "K": int(td["K"]),
        "Z1_train": loader_data["Z1_train"], "Z2_train": loader_data["Z2_train"],
        "Z1_eval": loader_data["Z1_eval"], "Z2_eval": loader_data["Z2_eval"],
        "y_train": td["y_train"], "y_eval": td["y_eval"],
        "inner": inner, "n_train": int(loader_data["n_train"]), "n_eval": int(loader_data["n_eval"]),
        "val_metric": "mean_nll_over_pairs",
    }


def valid_selection_file(path: Path, key: str, kind: str, freeze_sha: str) -> bool:
    if not path.is_file():
        return False
    try:
        m = c.read_json(path)
    except Exception:
        return False
    return (m.get("status") == "complete" and m.get("correction_version") == c.CORRECTION_VERSION
            and m.get("key") == key and m.get("selection_kind") == kind
            and m.get("freeze_config_sha256") == freeze_sha)


def run_selection_for_arch(inst: dict[str, Any], arch: str, spec: dict[str, Any],
                           cfg: dict[str, Any], device) -> dict[str, Any]:
    hp_grid = [tuple(float(v) for v in x) for x in cfg["training"]["hp_grid"]]
    max_epochs = int(cfg["training"]["max_epochs"])
    patience = int(cfg["training"]["early_stop_patience"])
    inner_seed = int(cfg["training"]["inner_selection_seed"])
    r = tr7._selection_for_arch(arch, spec, inst, hp_grid, inner_seed, max_epochs, patience, device)
    return r


def phase_selection(stage: Path, shard: tuple[int, int] | None, only_key: str) -> dict[str, Any]:
    cfg = c7.read_json(c7.config_path())
    freeze_sha = c.sha_file(c.config_path())
    sel_dir = stage / "comm_v2" / "selection_v2"
    ctrl_dir = stage / "comm_v2" / "selection_control_buggy_v1"
    sel_dir.mkdir(parents=True, exist_ok=True); ctrl_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    done_new = 0; done_cached = 0; control_new = 0; control_cached = 0
    for si, gen_seed in enumerate(c.COMM_SEEDS):
        if shard is not None and (si % shard[1]) != shard[0]:
            continue
        seed_keys = [f"cm__{t}__seed{gen_seed}__{a}" for t in c.COMM_TASKS for a in c.ARCHS]
        if only_key and only_key not in seed_keys:
            continue
        # Check if all target selection files already valid before loading data.
        pending = [k for k in seed_keys if (only_key == "" or k == only_key)
                   and not (valid_selection_file(sel_dir / f"{k}__selection.json", k, "corrected_v2", freeze_sha)
                            and valid_selection_file(ctrl_dir / f"{k}__selection.json", k, "historical_buggy_control", freeze_sha))]
        if not pending:
            done_cached += len([k for k in seed_keys if only_key == "" or k == only_key])
            continue
        corrected = v2.load_comm_seed_data_v2(int(gen_seed), 32, 1024)
        historical = core7.load_comm_seed_data(int(gen_seed), 32, 1024)
        insts = {t: build_inst(corrected, t, int(gen_seed)) for t in c.COMM_TASKS}
        ctrl_insts = {t: build_inst(historical, t, int(gen_seed)) for t in c.COMM_TASKS}
        for task in c.COMM_TASKS:
            K = int(corrected["tasks"][task]["K"])
            spec = cfg["architectures"]["architecture_specs"][f"d32_K{K}"]
            for arch in c.ARCHS:
                key = f"cm__{task}__seed{gen_seed}__{arch}"
                if only_key and key != only_key:
                    continue
                sel_path = sel_dir / f"{key}__selection.json"
                ctrl_path = ctrl_dir / f"{key}__selection.json"
                if valid_selection_file(sel_path, key, "corrected_v2", freeze_sha):
                    done_cached += 1
                else:
                    rec = run_selection_for_arch(insts[task], arch, spec, cfg, device)
                    rec.update({"schema_version": "paper_a_a2s7cr2_comm_selection_v1",
                                "status": "complete", "correction_version": c.CORRECTION_VERSION,
                                "selection_kind": "corrected_v2", "key": key,
                                "freeze_config_sha256": freeze_sha,
                                "exposed_to_corrected_loader": True,
                                "loader": "a2s7cr2_comm_v2.load_comm_seed_data_v2"})
                    _atomic_json(sel_path, rec)
                    done_new += 1
                if valid_selection_file(ctrl_path, key, "historical_buggy_control", freeze_sha):
                    control_cached += 1
                else:
                    rec = run_selection_for_arch(ctrl_insts[task], arch, spec, cfg, device)
                    rec.update({"schema_version": "paper_a_a2s7cr2_comm_selection_v1",
                                "status": "complete", "correction_version": c.CORRECTION_VERSION,
                                "selection_kind": "historical_buggy_control", "key": key,
                                "freeze_config_sha256": freeze_sha,
                                "exposed_to_corrected_loader": True,
                                "loader": "historical a2s7c_core.load_comm_seed_data"})
                    _atomic_json(ctrl_path, rec)
                    control_new += 1
        print(json.dumps({"selection_seed_done": int(gen_seed), "new": done_new,
                          "cached": done_cached, "control_new": control_new,
                          "control_cached": control_cached}), flush=True)
    return {"done_new": done_new, "done_cached": done_cached,
            "control_new": control_new, "control_cached": control_cached}


def valid_outer_artifacts(stage: Path, key: str, freeze_sha: str) -> bool:
    base = stage / "comm_v2"
    mp = base / "supervised_meta_v2" / f"{key}__model.json"
    wp = base / "models_v2" / f"{key}.pt"
    lp = base / "supervised_logits_v2" / f"{key}.npy"
    cm = base / "d4_meta_v2" / f"{key}__d4.json"
    dw = base / "models_d4_v2" / f"{key}.pt"
    cp = base / "projection_cases_v2" / f"{key}.npz"
    pp = base / "projection_meta_v2" / f"{key}.json"
    if not all(p.is_file() for p in (mp, wp, lp, cm, dw, cp, pp)):
        return False
    try:
        m = c.read_json(mp); d4m = c.read_json(cm); pm = c.read_json(pp)
    except Exception:
        return False
    return (m.get("status") == "complete" and m.get("correction_version") == c.CORRECTION_VERSION
            and m.get("freeze_config_sha256") == freeze_sha and m.get("key") == key
            and m.get("weight_sha256") == c.sha_file(wp)
            and m.get("logits_sha256") == c.sha_file(lp)
            and d4m.get("status") == "complete" and d4m.get("correction_version") == c.CORRECTION_VERSION
            and d4m.get("key") == key and d4m.get("weight_sha256") == c.sha_file(dw)
            and d4m.get("uses_labels") is False
            and pm.get("correction_version") == c.CORRECTION_VERSION
            and pm.get("key") == key and pm.get("case_sha256") == c.sha_file(cp)
            and pm.get("d4_weight_sha256") == d4m.get("weight_sha256"))


def _d4_select_refit(spec: dict[str, Any], teacher, inst: dict[str, Any],
                     bundle_inner: list[dict[str, Any]], cfg: dict[str, Any],
                     init_seed: int, device) -> tuple[torch.nn.Module, dict[str, Any]]:
    hp_grid = [tuple(float(v) for v in x) for x in cfg["training"]["hp_grid"]]
    max_epochs = int(cfg["training"]["max_epochs"])
    patience = int(cfg["training"]["early_stop_patience"])
    inner_seed = int(cfg["training"]["inner_selection_seed"])
    inner_tensors = []
    for f, ib in enumerate(inst["inner"]):
        tob = bundle_inner[f]["teacher_outer"]
        ttr = tr7.eval_logits(teacher, tob["Z1tr"], tob["Z2tr"], device)
        tva = tr7.eval_logits(teacher, tob["Z1va"], tob["Z2va"], device)
        inner_tensors.append({
            "fold": int(f), "Z1tr": ib["Z1tr"], "Z2tr": ib["Z2tr"], "target_tr": ttr,
            "Z1va": ib["Z1va"], "Z2va": ib["Z2va"], "target_va": tva,
            "codes": ib["val_codes"], "counts": ib["val_counts"],
        })
    details = []
    best_mean = float("inf"); best_hp = None; best_epochs = None; best_vals = None
    for hp in hp_grid:
        fvals = []; feps = []
        for it in inner_tensors:
            val_data = {"Z1": it["Z1va"], "Z2": it["Z2va"], "target": it["target_va"],
                        "codes": it["codes"], "counts": it["counts"]}
            r = tr7.train_d4(spec, it["Z1tr"], it["Z2tr"], it["target_tr"], hp, inner_seed,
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
    tgt_outer_train = tr7.eval_logits(teacher, inst["Z1_train"], inst["Z2_train"], device)
    r4 = tr7.train_d4(spec, inst["Z1_train"], inst["Z2_train"], tgt_outer_train,
                      tuple(best_hp), int(init_seed), epochs=int(d4_epochs), val_data=None,
                      max_epochs=int(d4_epochs), patience=0, device=device)
    meta = {
        "status": "complete", "correction_version": c.CORRECTION_VERSION,
        "freeze_config_sha256": c.sha_file(c.config_path()),
        "selected_lr": float(best_hp[0]), "selected_weight_decay": float(best_hp[1]),
        "selected_epochs": int(d4_epochs), "mean_inner_val_mse": float(best_mean),
        "inner_fold_best_epochs": [int(x) for x in best_epochs],
        "inner_fold_best_val_mse": [float(x) for x in best_vals],
        "grid": details,
        "first_train_loss": float(r4["first_train_loss"]),
        "final_train_loss": float(r4["final_train_loss"]),
        "uses_labels": False, "architecture_class": "ADD",
        "teacher_target_frame": "outer_fold_preprocessing_applied_to_inner_source_pairs",
        "student_input_frame": "inner_fold_pca_z2_validation_basis_fixed",
        "teacher_outer_refit_target_sha256": c.arr_sha(tgt_outer_train.astype(np.float32)),
        "inner_teacher_target_sha256": c.canon([
            {"fold": int(x["fold"]),
             "train_sha256": c.arr_sha(x["target_tr"].astype(np.float32)),
             "val_sha256": c.arr_sha(x["target_va"].astype(np.float32))}
            for x in inner_tensors]),
    }
    return r4["model"], meta


def phase_outer(stage: Path, shard: tuple[int, int] | None, only_key: str) -> dict[str, Any]:
    cfg = c7.read_json(c7.config_path())
    freeze_sha = c.sha_file(c.config_path())
    base = stage / "comm_v2"
    for d in ("models_v2", "supervised_logits_v2", "supervised_meta_v2",
              "models_d4_v2", "d4_meta_v2", "projection_cases_v2", "projection_meta_v2"):
        (base / d).mkdir(parents=True, exist_ok=True)
    sel_dir = base / "selection_v2"
    device = torch.device("cpu")
    done_new = 0; done_cached = 0
    for si, gen_seed in enumerate(c.COMM_SEEDS):
        if shard is not None and (si % shard[1]) != shard[0]:
            continue
        keys_for_seed = [f"cm__{t}__seed{gen_seed}__{a}__s{s}"
                         for t in c.COMM_TASKS for a in c.ARCHS for s in c.INIT_SEEDS]
        if only_key and only_key not in keys_for_seed:
            continue
        pending = [k for k in keys_for_seed if (only_key == "" or k == only_key)
                   and not valid_outer_artifacts(stage, k, freeze_sha)]
        if not pending:
            done_cached += len([k for k in keys_for_seed if only_key == "" or k == only_key])
            continue
        corrected = v2.load_comm_seed_data_v2(int(gen_seed), 32, 1024)
        bundle = coreCR.comm_seed_corrected_bundle(int(gen_seed), 32, 1024)
        insts = {t: build_inst(corrected, t, int(gen_seed)) for t in c.COMM_TASKS}
        # verify corrected loader inner student features match bundle inner
        for task in c.COMM_TASKS:
            for f in range(3):
                for k in ("Z1tr", "Z2tr", "Z1va", "Z2va"):
                    bkey = {"Z1tr": "Z1tr", "Z2tr": "Z2tr", "Z1va": "Z1va", "Z2va": "Z2va"}[k]
                    if float(np.max(np.abs(insts[task]["inner"][f][k] - bundle["inner"][f]["student"][bkey]))) > 1e-10:
                        raise RuntimeError(f"loader/bundle student mismatch {task} seed{gen_seed} fold{f} {k}")
        for task in c.COMM_TASKS:
            K = int(corrected["tasks"][task]["K"])
            spec = cfg["architectures"]["architecture_specs"][f"d32_K{K}"]
            inst = insts[task]
            for arch in c.ARCHS:
                sel_key = f"cm__{task}__seed{gen_seed}__{arch}"
                srec = c.read_json(sel_dir / f"{sel_key}__selection.json")
                if srec.get("selection_kind") != "corrected_v2":
                    raise RuntimeError(f"missing corrected selection {sel_key}")
                hp = (float(srec["selected_lr"]), float(srec["selected_weight_decay"]))
                sel_epochs = int(srec["selected_epochs"])
                for init_seed in c.INIT_SEEDS:
                    key = f"{sel_key}__s{init_seed}"
                    if only_key and key != only_key:
                        continue
                    if valid_outer_artifacts(stage, key, freeze_sha):
                        done_cached += 1
                        continue
                    r = tr7.train_supervised(arch, spec, inst["Z1_train"], inst["Z2_train"],
                                             inst["y_train"], hp, int(init_seed), epochs=sel_epochs,
                                             val_data=None, max_epochs=sel_epochs, patience=0,
                                             device=device)
                    teacher = r["model"]
                    wpath = base / "models_v2" / f"{key}.pt"
                    _atomic_save_torch(wpath, {k: v.detach().cpu() for k, v in teacher.state_dict().items()})
                    eta_full = tr7.eval_logits(teacher, inst["Z1_eval"], inst["Z2_eval"], device)
                    lpath = base / "supervised_logits_v2" / f"{key}.npy"
                    np.save(lpath.with_suffix(".tmp.npy"), eta_full.astype(np.float32)); os.replace(lpath.with_suffix(".tmp.npy"), lpath)
                    mm = {
                        "status": "complete", "correction_version": c.CORRECTION_VERSION,
                        "freeze_config_sha256": freeze_sha, "key": key,
                        "instance_id": inst["instance_id"], "domain": "comm", "task": task,
                        "generation_seed": int(gen_seed), "arch": arch, "init_seed": int(init_seed),
                        "K": K, "n_train": int(inst["n_train"]), "n_eval": int(inst["n_eval"]),
                        "selected_lr": float(hp[0]), "selected_weight_decay": float(hp[1]),
                        "selected_epochs": sel_epochs,
                        "mean_inner_val_nll": float(srec["mean_inner_val_nll"]),
                        "param_count": int(M7.param_count(teacher)),
                        "first_train_loss": float(r["first_train_loss"]),
                        "final_train_loss": float(r["final_train_loss"]),
                        "weight_sha256": c.sha_file(wpath),
                        "logits_sha256": c.sha_file(lpath),
                        "eval_target_sha256": c.arr_sha(np.asarray(inst["y_eval"], dtype=np.int64)),
                        "eval_features_sha256": c.arr_sha(np.concatenate(
                            [np.asarray(inst["Z1_eval"], dtype=np.float32),
                             np.asarray(inst["Z2_eval"], dtype=np.float32)], axis=1)),
                        "selection_sha256": c.sha_file(sel_dir / f"{sel_key}__selection.json"),
                    }
                    _atomic_json(base / "supervised_meta_v2" / f"{key}__model.json", mm)
                    # D1, D2, D3 projections from corrected teacher
                    max_pairs = int(cfg["projections"].get("max_forward_pairs_per_chunk", 131072))
                    e1 = core7.emap_weighted_terms(teacher, inst["Z1_eval"], inst["Z2_eval"],
                                                   inst["Z1_eval"], inst["Z2_eval"], K, device, max_pairs)
                    D1 = e1["emap_obs"]
                    e2 = core7.emap_weighted_terms(teacher, inst["Z1_eval"], inst["Z2_eval"],
                                                   inst["Z1_train"], inst["Z2_train"], K, device, max_pairs)
                    D2 = e2["emap_obs"]
                    eta_train = tr7.eval_logits(teacher, inst["Z1_train"], inst["Z2_train"], device)
                    D3, coef3 = core7.fit_linear_additive_projection(
                        inst["Z1_train"], inst["Z2_train"], eta_train, inst["Z1_eval"], inst["Z2_eval"])
                    # D4-v2 preserving S7C-R outer-coordinate teacher-target correction
                    d4_model, d4_meta = _d4_select_refit(spec, teacher, inst, bundle["inner"], cfg, int(init_seed), device)
                    dwpath = base / "models_d4_v2" / f"{key}.pt"
                    _atomic_save_torch(dwpath, {k: v.detach().cpu() for k, v in d4_model.state_dict().items()})
                    d4_meta.update({"key": key, "weight_sha256": c.sha_file(dwpath)})
                    _atomic_json(base / "d4_meta_v2" / f"{key}__d4.json", d4_meta)
                    D4 = tr7.eval_logits(d4_model, inst["Z1_eval"], inst["Z2_eval"], device)
                    cpath = base / "projection_cases_v2" / f"{key}.npz"
                    _atomic_npz(cpath, FULL=eta_full.astype(np.float32), D1=D1.astype(np.float32),
                                D2=D2.astype(np.float32), D3=D3.astype(np.float32),
                                D4=D4.astype(np.float32), coef_D3=coef3.astype(np.float64))
                    pm = {
                        "status": "complete", "correction_version": c.CORRECTION_VERSION,
                        "freeze_config_sha256": freeze_sha, "key": key,
                        "instance_id": inst["instance_id"], "domain": "comm", "task": task,
                        "generation_seed": int(gen_seed), "arch": arch, "init_seed": int(init_seed),
                        "K": K, "n_train": int(inst["n_train"]), "n_eval": int(inst["n_eval"]),
                        "teacher_logits_sha256": c.sha_file(lpath),
                        "d1_emap_method": "exact weighted unique-value product-marginal averaging",
                        "d2_emap_method": "exact weighted unique-value product-marginal averaging",
                        "d3_coef_sha256": c.arr_sha(coef3), "d3_coef_l2": float(np.linalg.norm(coef3)),
                        "d4_weight_sha256": d4_meta["weight_sha256"],
                        "d4_selected_lr": d4_meta["selected_lr"],
                        "d4_selected_weight_decay": d4_meta["selected_weight_decay"],
                        "d4_selected_epochs": d4_meta["selected_epochs"],
                        "d4_mean_inner_val_mse": d4_meta["mean_inner_val_mse"],
                        "case_sha256": c.sha_file(cpath),
                        "uses_eval_labels_for_d3_d4": False,
                        "d4_teacher_target_frame": d4_meta["teacher_target_frame"],
                        "d4_student_input_frame": d4_meta["student_input_frame"],
                    }
                    _atomic_json(base / "projection_meta_v2" / f"{key}.json", pm)
                    done_new += 1
        print(json.dumps({"outer_seed_done": int(gen_seed), "new": done_new, "cached": done_cached}), flush=True)
    return {"done_new": done_new, "done_cached": done_cached}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["selection", "outer"], required=True)
    ap.add_argument("--shard", default="")
    ap.add_argument("--only-key", default="")
    ap.add_argument("--stage", type=Path, default=None)
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    c.setup_torch_determinism_cpu(1)
    t0 = time.time()
    stage = c.stage(args.stage)
    shard = None
    if args.shard.strip():
        a, b = args.shard.strip().split("/")
        shard = (int(a), int(b))
    if args.phase == "selection":
        pre = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S7CR2_TASK1_PREPROCESSING_QUALIFICATION_RECEIPT.json")
        if pre.get("status") != "A2S7CR2_TASK1_PREPROCESSING_QUALIFIED" or not pre.get("all_checks_passed"):
            raise RuntimeError("Task 1 independent preprocessing qualification gate not passed")
        res = phase_selection(stage, shard, args.only_key.strip())
    else:
        gate = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S7CR2_TASK2_SELECTION_GATE_RECEIPT.json")
        if gate.get("status") != "A2S7CR2_SELECTION_GATE_PASSED" or not gate.get("all_checks_passed"):
            raise RuntimeError("Task 2 selection gate (including U1 invariance) not passed")
        res = phase_outer(stage, shard, args.only_key.strip())
    out = {"schema_version": f"paper_a_a2s7cr2_comm_{args.phase}_phase_v1",
           "status": f"A2S7CR2_COMM_{args.phase.upper()}_PHASE_COMPLETE" if not args.only_key.strip() else "A2S7CR2_COMM_SLICE_TEST_COMPLETE",
           "phase": args.phase, "shard": args.shard, "only_key": args.only_key.strip(),
           "result": res, "starting_head": c.AUDIT_START_HEAD,
           "timing": {"wall_s": float(time.time() - t0), "cpu_s": c.process_cpu_seconds()}}
    out_dir = stage / "comm_v2" / "phase_summaries_v1"; out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.phase}" + (f"_shard{args.shard.replace('/', 'of')}" if args.shard else "") + ("_slice" if args.only_key.strip() else "")
    priv = out_dir / f"phase_summary{suffix}.json"; _atomic_json(priv, out)
    pub = c.PUBLIC_RECEIPT_DIR / f"A2S7CR2_COMM_{args.phase.upper()}_PHASE_RECEIPT{suffix}.json"
    pub_out = dict(out); pub_out["private_summary_sha256"] = c.sha_file(priv)
    c.write_json(pub, pub_out)
    print(json.dumps({"status": out["status"], "phase": args.phase, "result": res,
                      "timing": out["timing"], "receipt_sha256": c.sha_file(pub)}, indent=2))


if __name__ == "__main__":
    main()
