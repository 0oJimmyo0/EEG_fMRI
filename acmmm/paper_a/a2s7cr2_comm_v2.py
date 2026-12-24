"""A2-S7C-R2 additive CoMM loader correction (historical a2s7c_core untouched).

Historical defect in a2s7c_core.load_comm_seed_data line 88:
    'Z2_val': pf["Z1_train_all"][p_va[:, 1]]
Corrected validation modality-2 transform (modality-2 PCA fit on inner training
pair rows only):
    'Z2_val': pf["Z2_train_all"][p_va[:, 1]]
All other fields, fits, pair pools, labels and schedules are identical.
"""

from __future__ import annotations

from typing import Any

from acmmm.paper_a import a2s7c_common as c


def load_comm_seed_data_v2(seed: int, dim: int = 32, budget: int = 1024) -> dict[str, Any]:
    """Corrected copy of historical a2s7c_core.load_comm_seed_data."""
    from acmmm.paper_a import a2s4_pipeline as p4

    sd = p4.SeedData(int(seed), c.SOURCE_A2S4_STAGE, int(budget))
    p_out = sd.outer_pairs[: int(budget)]
    po = p4.fit_pca_pair_features(sd.train_features, sd.test_features, p_out,
                                  int(dim), need_test=True)
    out: dict[str, Any] = {
        "seed": int(seed), "dim": int(dim),
        "Z1_train": po["Z1_train_all"][p_out[:, 0]],
        "Z2_train": po["Z2_train_all"][p_out[:, 1]],
        "Z1_eval": po["Z1_test_all"][sd.eval_pairs[:, 0]],
        "Z2_eval": po["Z2_test_all"][sd.eval_pairs[:, 1]],
        "tasks": {},
    }
    eval_pairs = sd.eval_pairs
    inner_raw = []
    for f in range(3):
        p_tr = sd.fold_train_pairs[f][: int(budget)]
        p_va = sd.fold_val_pairs[f]
        pf = p4.fit_pca_pair_features(sd.train_features, sd.test_features, p_tr,
                                      int(dim), need_test=False)
        inner_raw.append({
            "fold": f,
            "Z1_train": pf["Z1_train_all"][p_tr[:, 0]],
            "Z2_train": pf["Z2_train_all"][p_tr[:, 1]],
            "Z1_val": pf["Z1_train_all"][p_va[:, 0]],
            "Z2_val": pf["Z2_train_all"][p_va[:, 1]],
        })
    for task in c.COMM_TASKS:
        inner_task = c.COMM_TASK_TO_INNER[task]
        y_eval = sd.labels_for(inner_task, "eval")
        y_outer = sd.labels_for(inner_task, "outer", int(budget))
        inner = []
        for f, raw in enumerate(inner_raw):
            y_tr = sd.labels_for(inner_task, f"fold{f}_train", int(budget))
            y_va = sd.labels_for(inner_task, f"fold{f}_val")
            inner.append({**raw, "y_train": y_tr, "y_val": y_va})
        K = 10 if inner_task == "share" else 2
        out["tasks"][task] = {"K": int(K), "inner_task": inner_task,
                              "y_train": y_outer, "y_eval": y_eval,
                              "inner": inner}
    out["n_eval"] = int(eval_pairs.shape[0])
    out["n_train"] = int(p_out.shape[0])
    return out
