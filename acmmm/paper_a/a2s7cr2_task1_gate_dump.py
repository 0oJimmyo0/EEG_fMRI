"""Task 1: dump corrected/historical CoMM loader arrays for independent qualification."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from acmmm.paper_a import a2s7cr2_common as c
from acmmm.paper_a import a2s7cr2_comm_v2 as v2
from acmmm.paper_a import a2s7c_common as c7
from acmmm.paper_a import a2s7c_core as core7
from acmmm.paper_a import a2s4_common as c4
from acmmm.paper_a import a2s4_pipeline as p4


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    t0 = time.time()
    stage = c.stage()
    out_dir = stage / "task1_gate_v1" / "seeds_v1"; out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for seed in c.COMM_SEEDS:
        corrected = v2.load_comm_seed_data_v2(int(seed), 32, 1024)
        historical = core7.load_comm_seed_data(int(seed), 32, 1024)
        sd = p4.SeedData(int(seed), c4.STAGE_ROOT_DEFAULT, 1024)
        arrays = {
            "seed": np.array(int(seed)),
            "outer_pairs": sd.outer_pairs[:1024].astype(np.int64),
            "eval_pairs": sd.eval_pairs.astype(np.int64),
            "fold_of_image": sd.fold_of_image.astype(np.int64),
            "Z1_train": corrected["Z1_train"].astype(np.float64),
            "Z2_train": corrected["Z2_train"].astype(np.float64),
            "Z1_eval": corrected["Z1_eval"].astype(np.float64),
            "Z2_eval": corrected["Z2_eval"].astype(np.float64),
        }
        # PCA parameters for outer and inner fits
        po = p4.fit_pca_pair_features(sd.train_features, sd.test_features, sd.outer_pairs[:1024], 32, need_test=True)
        for k in ("pca1_components", "pca1_mean", "pca2_components", "pca2_mean"):
            arrays[f"outer_{k}"] = np.asarray(po[k], dtype=np.float64)
        for f in range(3):
            p_tr = sd.fold_train_pairs[f][:1024]; p_va = sd.fold_val_pairs[f]
            arrays[f"fold{f}_train_pairs"] = p_tr.astype(np.int64)
            arrays[f"fold{f}_val_pairs"] = p_va.astype(np.int64)
            pf = p4.fit_pca_pair_features(sd.train_features, sd.test_features, p_tr, 32, need_test=False)
            for k in ("pca1_components", "pca1_mean", "pca2_components", "pca2_mean"):
                arrays[f"fold{f}_{k}"] = np.asarray(pf[k], dtype=np.float64)
            for task in c.COMM_TASKS:
                tk = corrected["tasks"][task]
                hk = historical["tasks"][task]
                arrays[f"fold{f}_{task}_Z1_train"] = tk["inner"][f]["Z1_train"].astype(np.float64)
                arrays[f"fold{f}_{task}_Z2_train"] = tk["inner"][f]["Z2_train"].astype(np.float64)
                arrays[f"fold{f}_{task}_Z1_val"] = tk["inner"][f]["Z1_val"].astype(np.float64)
                arrays[f"fold{f}_{task}_Z2_val_corrected"] = tk["inner"][f]["Z2_val"].astype(np.float64)
                arrays[f"fold{f}_{task}_Z2_val_historical"] = hk["inner"][f]["Z2_val"].astype(np.float64)
                arrays[f"fold{f}_{task}_y_train"] = tk["inner"][f]["y_train"].astype(np.int64)
                arrays[f"fold{f}_{task}_y_val"] = tk["inner"][f]["y_val"].astype(np.int64)
        for task in c.COMM_TASKS:
            tk = corrected["tasks"][task]; hk = historical["tasks"][task]
            arrays[f"{task}_y_train"] = tk["y_train"].astype(np.int64)
            arrays[f"{task}_y_eval"] = tk["y_eval"].astype(np.int64)
            arrays[f"{task}_K"] = np.array(int(tk["K"]))
            arrays[f"{task}_labels_equal_historical"] = np.array(
                bool(np.array_equal(tk["y_eval"], hk["y_eval"]) and
                     np.array_equal(tk["y_train"], hk["y_train"])))
            max_bug = 0.0
            for f in range(3):
                max_bug = max(max_bug, float(np.max(np.abs(
                    tk["inner"][f]["Z2_val"] - hk["inner"][f]["Z2_val"]))))
            records.append({"seed": int(seed), "n_eval": int(corrected["n_eval"]),
                            "n_train": int(corrected["n_train"]),
                            "historical_corrected_Z2_val_max_abs": max_bug})
        np.savez(out_dir / f"seed{seed}.npz", **arrays)
        print(json.dumps({"seed": int(seed), "n_eval": int(corrected["n_eval"]),
                          "max_Z2_val_change_vs_historical": records[-1]["historical_corrected_Z2_val_max_abs"]}),
              flush=True)
    rec = {"schema_version": "paper_a_a2s7cr2_task1_gate_dump_v1",
           "status": "TASK1_GATE_ARRAYS_DUMPED", "starting_head": c.AUDIT_START_HEAD,
           "seeds": records,
           "n_seeds": len(records),
           "n_outer_models": 0,
           "all_checks_passed": all(r["n_eval"] > 0 and r["n_train"] == 1024 and
                                    r["historical_corrected_Z2_val_max_abs"] > 1e-3
                                    for r in records),
           "timing": {"wall_s": float(time.time() - t0), "cpu_s": c.process_cpu_seconds()}}
    priv = stage / "task1_gate_v1" / "task1_gate_dump.json"; c.write_json(priv, rec)
    pub = c.PUBLIC_RECEIPT_DIR / "A2S7CR2_TASK1_GATE_DUMP_RECEIPT.json"
    pub_out = dict(rec); pub_out["private_summary_sha256"] = c.sha_file(priv)
    c.write_json(pub, pub_out)
    print(json.dumps({"status": rec["status"], "receipt_sha256": c.sha_file(pub),
                      "all_checks_passed": rec["all_checks_passed"],
                      "timing": rec["timing"]}, indent=2))
    if not rec["all_checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
