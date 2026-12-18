"""TIL-1C Gate C: Official/adapted baseline qualification on HUST Motor and MMSA."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from acmmm.til.adapters.hust_adapter import MMDG_HUST_ROOT, _load_mmdg_module, load_hust_til_lodo
from acmmm.til.adapters.mmsa_adapter import load_mmsa_mosi_to_sims
from acmmm.til.baselines.models_v2 import fit_and_predict_til_v2
from acmmm.til.verification.metrics_v2 import evaluate_predictions_v2

OUT_DIR = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1-results")


def _run_mmdg_erm_cnn_control(bundle: Any, seed: int = 0, epochs: int = 30) -> dict[str, Any]:
    """Positive control using official MMDG_Benchmark/HUSTmotor/models/ERM_Model.py 1D CNN."""
    erm_mod = _load_mmdg_module("models/ERM_Model.py", "mmdg_erm_model")
    torch.manual_seed(seed)
    np.random.seed(seed)

    # ERM_Model.Model expects dict with input_shape=(1, 512), num_classes=6
    # Wait: let's inspect CNN forward in ERM_Model: x shape (B, 1, 512) -> features (B, 128)
    cnn_a = erm_mod.CNN(1)
    cnn_b = erm_mod.CNN(1)
    clf = nn.Linear(256, bundle.n_classes)
    model = nn.ModuleDict({"cnn_a": cnn_a, "cnn_b": cnn_b, "clf": clf})

    tr = bundle.role_indices("source_train")
    sel = bundle.role_indices("source_select")
    sa = bundle.role_indices("source_assess")
    ta = bundle.role_indices("target_assess")

    xa_tr = torch.tensor(bundle.modality_a[tr], dtype=torch.float32)
    xb_tr = torch.tensor(bundle.modality_b[tr], dtype=torch.float32)
    y_tr = torch.tensor(bundle.target[tr], dtype=torch.long)

    xa_sel = torch.tensor(bundle.modality_a[sel], dtype=torch.float32)
    xb_sel = torch.tensor(bundle.modality_b[sel], dtype=torch.float32)
    y_sel = torch.tensor(bundle.target[sel], dtype=torch.long)

    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss()
    best_loss = math.inf
    best_state = None
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(y_tr))
        for start in range(0, len(y_tr), 128):
            idx = perm[start : start + 128]
            opt.zero_grad()
            feat = torch.cat([model["cnn_a"](xa_tr[idx]), model["cnn_b"](xb_tr[idx])], dim=-1)
            loss = ce(model["clf"](feat), y_tr[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            feat_s = torch.cat([model["cnn_a"](xa_sel), model["cnn_b"](xb_sel)], dim=-1)
            val_loss = float(ce(model["clf"](feat_s), y_sel).item())
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits_sa = model["clf"](
            torch.cat(
                [
                    model["cnn_a"](torch.tensor(bundle.modality_a[sa], dtype=torch.float32)),
                    model["cnn_b"](torch.tensor(bundle.modality_b[sa], dtype=torch.float32)),
                ],
                dim=-1,
            )
        ).numpy()
        logits_ta = model["clf"](
            torch.cat(
                [
                    model["cnn_a"](torch.tensor(bundle.modality_a[ta], dtype=torch.float32)),
                    model["cnn_b"](torch.tensor(bundle.modality_b[ta], dtype=torch.float32)),
                ],
                dim=-1,
            )
        ).numpy()
    m_sa = evaluate_predictions_v2(logits_sa, bundle.target[sa], bundle.group_id[sa], bundle.n_classes)
    m_ta = evaluate_predictions_v2(logits_ta, bundle.target[ta], bundle.group_id[ta], bundle.n_classes)
    return {
        "source_assess": {k: v for k, v in m_sa.items() if isinstance(v, float)},
        "target_assess": {k: v for k, v in m_ta.items() if isinstance(v, float)},
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hust = load_hust_til_lodo("30HZ")
    mmsa = load_mmsa_mosi_to_sims()

    results: dict[str, Any] = {}
    for name, bundle in [("HUST_LODO_30HZ", hust), ("MMSA_MOSI_TO_SIMS", mmsa)]:
        res = fit_and_predict_til_v2(bundle, hidden_dim=64, seed=0, epochs=80, run_emap=False)
        sa = bundle.role_indices("source_assess")
        ta = bundle.role_indices("target_assess")
        summary: dict[str, Any] = {
            "n_obs": int(len(bundle.sample_id)),
            "n_classes": int(bundle.n_classes),
            "param_counts": res["param_counts"],
            "models": {},
        }
        for mname in ("unimodal_a", "unimodal_b", "add_cap", "int_erm", "mro_adapted", "frozen_add_plus_res"):
            m_sa = evaluate_predictions_v2(res["preds"][mname]["source_assess"], bundle.target[sa], bundle.group_id[sa], bundle.n_classes)
            m_ta = evaluate_predictions_v2(res["preds"][mname]["target_assess"], bundle.target[ta], bundle.group_id[ta], bundle.n_classes)
            summary["models"][mname] = {
                "source_assess": {k: v for k, v in m_sa.items() if isinstance(v, float)},
                "target_assess": {k: v for k, v in m_ta.items() if isinstance(v, float)},
            }
        if name == "HUST_LODO_30HZ":
            summary["mmdg_erm_cnn_control"] = _run_mmdg_erm_cnn_control(bundle, seed=0, epochs=30)
        results[name] = summary

    out_path = OUT_DIR / "til1c_gate_c.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
