"""Task 1 gate: dump production-adjacent corrected coordinates/targets for independent parity checks."""

from __future__ import annotations

import json
import os
from pathlib import Path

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


def dump_a2s6b(key: str, out_dir: Path) -> dict:
    from acmmm.paper_a import a2s6b_common as c6
    from acmmm.paper_a import a2s6b_core as core6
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
    t1o, m1o = core.s5_impute_pca_transform(X1[tr_idx], dim)
    t2o, m2o = core.s5_impute_pca_transform(X2[tr_idx], dim)
    teacher, _, _ = core.load_a2s6b_teacher(task, dim, fold, arch, seed, torch.device("cpu"), spec=spec)
    arrays = {
        "outer_Z1tr": t1o(X1[tr_idx]), "outer_Z1ev": t1o(X1[ev_idx]),
        "outer_Z2tr": t2o(X2[tr_idx]), "outer_Z2ev": t2o(X2[ev_idx]),
        "ev_idx": ev_idx, "tr_idx": tr_idx,
    }
    for i, inf in enumerate(inner_splits):
        t1h, _ = core.s5_impute_pca_transform(X1[inf["train_idx"]], dim)
        t2h, _ = core.s5_impute_pca_transform(X2[inf["train_idx"]], dim)
        hist = {"Z1tr": t1h(X1[inf["train_idx"]]), "Z2tr": t2h(X2[inf["train_idx"]]),
                "Z1va": t1h(X1[inf["val_idx"]]), "Z2va": t2h(X2[inf["val_idx"]])}
        tob = {"Z1tr": t1o(X1[inf["train_idx"]]), "Z2tr": t2o(X2[inf["train_idx"]]),
               "Z1va": t1o(X1[inf["val_idx"]]), "Z2va": t2o(X2[inf["val_idx"]])}
        ttr = core.forward_centered_a2s6b(teacher, tob["Z1tr"], tob["Z2tr"], torch.device("cpu"))
        tva = core.forward_centered_a2s6b(teacher, tob["Z1va"], tob["Z2va"], torch.device("cpu"))
        for k, v in hist.items():
            arrays[f"inner{i}_student_{k}"] = v
        for k, v in tob.items():
            arrays[f"inner{i}_teacher_outer_{k}"] = v
        arrays[f"inner{i}_target_tr"] = ttr.astype(np.float32)
        arrays[f"inner{i}_target_va"] = tva.astype(np.float32)
        arrays[f"inner{i}_train_idx"] = inf["train_idx"]
        arrays[f"inner{i}_val_idx"] = inf["val_idx"]
    np.savez(out_dir / f"{key}.npz", **arrays)
    return {"key": key, "kind": "a2s6b", "teacher_spec": spec, "K": K,
            "target_tr_sha": [c.arr_sha(arrays[f"inner{i}_target_tr"]) for i in range(3)],
            "target_va_sha": [c.arr_sha(arrays[f"inner{i}_target_va"]) for i in range(3)]}


def dump_a2s7c(key: str, out_dir: Path) -> dict:
    from acmmm.paper_a import a2s7c_common as c7
    from acmmm.paper_a import a2s7c_core as core7
    parts = key.split("__")
    iid = "__".join(parts[:-2]); arch = parts[-2]; seed = int(parts[-1][1:])
    cfg = c7.read_json(c7.config_path())
    arrays = {}
    if iid.startswith("s5__"):
        p = iid.split("__"); task = p[1]; fold = int(p[2][1:])
        data = core7.load_a2s5_task(task); K = int(data["K"])
        spec = cfg["architectures"]["architecture_specs"][f"d32_K{K}"]
        splits = c.read_json(c.SOURCE_A2S5_STAGE / "prepared/splits_private_v1.json")
        sf = splits["datasets"][task]["outer_folds"][fold]
        tr_idx, ev_idx, inner_splits = core7.a2s5_fold_indices(data, sf, c7.A2S5_BUDGET)
        X1, X2 = data["X1"], data["X2"]; gs = data["groups"].astype(str)
        t1o, _ = core.s5_impute_pca_transform(X1[tr_idx], 32)
        t2o, _ = core.s5_impute_pca_transform(X2[tr_idx], 32)
        teacher, _ = core.load_a2s7c_teacher(iid, arch, seed, torch.device("cpu"), K, spec=spec)
        arrays.update({"outer_Z1tr": t1o(X1[tr_idx]), "outer_Z1ev": t1o(X1[ev_idx]),
                       "outer_Z2tr": t2o(X2[tr_idx]), "outer_Z2ev": t2o(X2[ev_idx]),
                       "ev_idx": ev_idx, "tr_idx": tr_idx})
        for i, inf in enumerate(inner_splits):
            t1h, _ = core.s5_impute_pca_transform(X1[inf["train_idx"]], 32)
            t2h, _ = core.s5_impute_pca_transform(X2[inf["train_idx"]], 32)
            hist = {"Z1tr": t1h(X1[inf["train_idx"]]), "Z2tr": t2h(X2[inf["train_idx"]]),
                    "Z1va": t1h(X1[inf["val_idx"]]), "Z2va": t2h(X2[inf["val_idx"]])}
            student = dict(hist)
            tob = {"Z1tr": t1o(X1[inf["train_idx"]]), "Z2tr": t2o(X2[inf["train_idx"]]),
                   "Z1va": t1o(X1[inf["val_idx"]]), "Z2va": t2o(X2[inf["val_idx"]])}
            ttr = core.forward_centered_a2s7c(teacher, tob["Z1tr"], tob["Z2tr"], torch.device("cpu"))
            tva = core.forward_centered_a2s7c(teacher, tob["Z1va"], tob["Z2va"], torch.device("cpu"))
            for k, v in student.items():
                arrays[f"inner{i}_student_{k}"] = v
            for k, v in hist.items():
                arrays[f"inner{i}_hist_{k}"] = v
            for k, v in tob.items():
                arrays[f"inner{i}_teacher_outer_{k}"] = v
            arrays[f"inner{i}_target_tr"] = ttr.astype(np.float32)
            arrays[f"inner{i}_target_va"] = tva.astype(np.float32)
            arrays[f"inner{i}_train_idx"] = inf["train_idx"]
            arrays[f"inner{i}_val_idx"] = inf["val_idx"]
    else:
        p = iid.split("__"); task = p[1]; gen_seed = int(p[2][4:])
        K = 10 if task == "comm_share" else 2
        spec = cfg["architectures"]["architecture_specs"][f"d32_K{K}"]
        sd = core.load_comm_seed_objects(gen_seed, 1024)
        bundle = core.comm_seed_corrected_bundle(gen_seed, 32, 1024, sd=sd)
        teacher, _ = core.load_a2s7c_teacher(iid, arch, seed, torch.device("cpu"), K, spec=spec)
        arrays.update({
            "outer_Z1tr": bundle["outer_teacher"]["Z1_train"],
            "outer_Z2tr": bundle["outer_teacher"]["Z2_train"],
            "outer_Z1ev": bundle["outer_teacher"]["Z1_eval"],
            "outer_Z2ev": bundle["outer_teacher"]["Z2_eval"],
            "outer_pairs": sd.outer_pairs[:1024],
            "eval_pairs": sd.eval_pairs,
        })
        for i, ib in enumerate(bundle["inner"]):
            ttr = core.forward_centered_a2s7c(teacher, ib["teacher_outer"]["Z1tr"],
                                              ib["teacher_outer"]["Z2tr"], torch.device("cpu"))
            tva = core.forward_centered_a2s7c(teacher, ib["teacher_outer"]["Z1va"],
                                              ib["teacher_outer"]["Z2va"], torch.device("cpu"))
            for k, v in ib["student"].items():
                arrays[f"inner{i}_student_{k}"] = v
            for k, v in ib["hist"].items():
                arrays[f"inner{i}_hist_{k}"] = v
            for k, v in ib["teacher_outer"].items():
                arrays[f"inner{i}_teacher_outer_{k}"] = v
            arrays[f"inner{i}_target_tr"] = ttr.astype(np.float32)
            arrays[f"inner{i}_target_va"] = tva.astype(np.float32)
            arrays[f"inner{i}_train_pairs"] = sd.fold_train_pairs[i][:1024]
            arrays[f"inner{i}_val_pairs"] = sd.fold_val_pairs[i]
    np.savez(out_dir / f"{key}.npz", **arrays)
    return {"key": key, "kind": "a2s7c", "teacher_spec": spec, "K": K,
            "target_tr_sha": [c.arr_sha(arrays[f"inner{i}_target_tr"]) for i in range(3)],
            "target_va_sha": [c.arr_sha(arrays[f"inner{i}_target_va"]) for i in range(3)]}


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    torch.set_num_threads(1)
    stage = c.stage()
    out_dir = stage / "task1_gate_v1/targets_arrays_v1"; out_dir.mkdir(parents=True, exist_ok=True)
    meta = []
    for kind, key in REPRESENTATIVE:
        if kind == "a2s6b":
            r = dump_a2s6b(key, out_dir)
        else:
            r = dump_a2s7c(key, out_dir)
        r["arrays_sha256"] = c.sha_file(out_dir / f"{key}.npz")
        meta.append(r)
        print(json.dumps(r), flush=True)
    c.write_json(stage / "task1_gate_v1/targets_arrays_meta.json",
                 {"schema_version": "paper_a_a2s7cr_task1_gate_arrays_v1", "entries": meta})


if __name__ == "__main__":
    main()
