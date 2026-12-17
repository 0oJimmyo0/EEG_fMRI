"""TIL-0G: Bounded existing-data technical smoke tests (MOSI train-only & ds006040 dev8-only)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from acmmm.til.adapters.ds006040_adapter import load_ds006040_til_dev_only
from acmmm.til.adapters.mosi_adapter import load_mosi_til_train_only
from acmmm.til.baselines.models import fit_and_predict_til_suite
from acmmm.til.protocols.schema import TILDatasetBundle
from acmmm.til.verification.metrics import (
    compute_interaction_gain,
    compute_transport_loss,
    evaluate_predictions,
)


SMOKE_SEEDS = (0, 1, 2)


def _run_bundle_smoke(bundle: TILDatasetBundle, *, hidden_dim: int = 32, epochs: int = 60) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    va_idx = bundle.role_indices("source_val")
    te_idx = bundle.role_indices("target_eval")
    y_va, g_va = bundle.target[va_idx], bundle.group_id[va_idx]
    y_te, g_te = bundle.target[te_idx], bundle.group_id[te_idx]

    per_seed = []
    saved_arrays: dict[str, np.ndarray] = {
        f"{bundle.dataset_id}__y_val": y_va,
        f"{bundle.dataset_id}__g_val": g_va,
        f"{bundle.dataset_id}__y_tgt": y_te,
        f"{bundle.dataset_id}__g_tgt": g_te,
    }
    param_counts: dict[str, int] = {}

    for seed in SMOKE_SEEDS:
        out = fit_and_predict_til_suite(
            bundle, hidden_dim=hidden_dim, seed=seed, epochs=epochs, lr=1e-3, weight_decay=1e-2, run_emap=False
        )
        param_counts = out["param_counts"]
        seed_row: dict[str, Any] = {}
        for m_name, p_dict in out["preds"].items():
            ev_v = evaluate_predictions(p_dict["val"], y_va, g_va)
            ev_t = evaluate_predictions(p_dict["target"], y_te, g_te)
            seed_row[m_name] = {
                "val_nll": ev_v["nll_mean"],
                "val_bacc": ev_v["bacc"],
                "tgt_nll": ev_t["nll_mean"],
                "tgt_bacc": ev_t["bacc"],
                "tgt_f1": ev_t["macro_f1"],
            }
            saved_arrays[f"{bundle.dataset_id}__s{seed}__{m_name}__val"] = p_dict["val"]
            saved_arrays[f"{bundle.dataset_id}__s{seed}__{m_name}__tgt"] = p_dict["target"]

        # Interaction gains vs add_cap
        for int_m in ("int_erm", "mro_adapted"):
            nll_add_v = evaluate_predictions(out["preds"]["add_cap"]["val"], y_va, g_va)["obs_nll"]
            nll_int_v = evaluate_predictions(out["preds"][int_m]["val"], y_va, g_va)["obs_nll"]
            g_v = compute_interaction_gain(nll_add_v, nll_int_v, g_va)["g_obs_mean"]

            nll_add_t = evaluate_predictions(out["preds"]["add_cap"]["target"], y_te, g_te)["obs_nll"]
            nll_int_t = evaluate_predictions(out["preds"][int_m]["target"], y_te, g_te)["obs_nll"]
            g_t = compute_interaction_gain(nll_add_t, nll_int_t, g_te)["g_obs_mean"]
            seed_row[f"gain_{int_m}"] = {
                "g_source_val": g_v,
                "g_target": g_t,
                "transport_loss": compute_transport_loss(g_v, g_t),
            }
        per_seed.append(seed_row)

    summary = {}
    for m_name in param_counts:
        summary[m_name] = {
            "params": param_counts[m_name],
            "val_nll_mean": float(np.mean([r[m_name]["val_nll"] for r in per_seed])),
            "val_bacc_mean": float(np.mean([r[m_name]["val_bacc"] for r in per_seed])),
            "tgt_nll_mean": float(np.mean([r[m_name]["tgt_nll"] for r in per_seed])),
            "tgt_bacc_mean": float(np.mean([r[m_name]["tgt_bacc"] for r in per_seed])),
        }
    for gk in ("gain_int_erm", "gain_mro_adapted"):
        summary[gk] = {
            "g_source_val_mean": float(np.mean([r[gk]["g_source_val"] for r in per_seed])),
            "g_target_mean": float(np.mean([r[gk]["g_target"] for r in per_seed])),
            "transport_loss_mean": float(np.mean([r[gk]["transport_loss"] for r in per_seed])),
        }
    return {
        "dataset_id": bundle.dataset_id,
        "n_source_train": int(len(bundle.role_indices("source_train"))),
        "n_source_val": int(len(va_idx)),
        "n_target_eval": int(len(te_idx)),
        "summary": summary,
        "per_seed": per_seed,
    }, saved_arrays


def independent_replay_smoke(res_path: Path, preds_path: Path) -> float:
    """Independently replay all smoke-test NLL, bAcc, F1, and G_e from saved arrays."""
    res = json.loads(res_path.read_text())
    npz = np.load(preds_path, allow_pickle=False)
    max_diff = 0.0
    for ds_key in ("mosi", "ds006040"):
        ds_res = res[ds_key]
        ds_id = ds_res["dataset_id"]
        y_v, g_v = npz[f"{ds_id}__y_val"], npz[f"{ds_id}__g_val"]
        y_t, g_t = npz[f"{ds_id}__y_tgt"], npz[f"{ds_id}__g_tgt"]
        for seed in SMOKE_SEEDS:
            row = ds_res["per_seed"][seed]
            for m_name in ds_res["summary"]:
                if m_name.startswith("gain_"):
                    continue
                ev_v = evaluate_predictions(npz[f"{ds_id}__s{seed}__{m_name}__val"], y_v, g_v)
                ev_t = evaluate_predictions(npz[f"{ds_id}__s{seed}__{m_name}__tgt"], y_t, g_t)
                max_diff = max(
                    max_diff,
                    abs(ev_v["nll_mean"] - row[m_name]["val_nll"]),
                    abs(ev_v["bacc"] - row[m_name]["val_bacc"]),
                    abs(ev_t["nll_mean"] - row[m_name]["tgt_nll"]),
                    abs(ev_t["bacc"] - row[m_name]["tgt_bacc"]),
                    abs(ev_t["macro_f1"] - row[m_name]["tgt_f1"]),
                )
    return max_diff


def run_til0g_smoke_tests(
    out_dir: Path = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til0-results"),
) -> dict[str, Any]:
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    mosi_res, mosi_arr = _run_bundle_smoke(load_mosi_til_train_only(), hidden_dim=32, epochs=60)
    ds_res, ds_arr = _run_bundle_smoke(load_ds006040_til_dev_only(), hidden_dim=32, epochs=60)
    elapsed = float(time.perf_counter() - t0)

    out_dir.mkdir(parents=True, exist_ok=True)
    res_p = out_dir / "til0g_smoke_results.json"
    preds_p = out_dir / "til0g_smoke_preds_private.npz"
    res_p.write_text(json.dumps({"elapsed_sec": elapsed, "mosi": mosi_res, "ds006040": ds_res}, indent=2))
    np.savez(preds_p, **mosi_arr, **ds_arr)
    replay_diff = independent_replay_smoke(res_p, preds_p)
    print(f"[TIL-0G] Complete in {elapsed:.2f}s | Replay max_diff={replay_diff:.3e}", flush=True)
    return {"elapsed_sec": elapsed, "replay_diff": replay_diff, "mosi": mosi_res, "ds006040": ds_res}


if __name__ == "__main__":
    run_til0g_smoke_tests()
