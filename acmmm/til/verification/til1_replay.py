"""TIL-1 independent numerical replay from persisted til1d_preds_private.npz and til1d_results.json.

Strictly avoids importing models_v2, metrics_v2, or til1d_runner.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_RESULTS_DIR = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1-results")
MODEL_NAMES = (
    "unimodal_a",
    "unimodal_b",
    "add_indep",
    "add_joint",
    "add_cap",
    "int_erm",
    "mro_adapted",
    "frozen_add_plus_res",
)


def _independent_nll(logits: np.ndarray, targets: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    x = logits.astype(np.float64)
    shifted = x - np.max(x, axis=1, keepdims=True)
    exps = np.exp(shifted)
    probs = exps / np.sum(exps, axis=1, keepdims=True)
    p_true = np.clip(probs[np.arange(len(targets)), targets], eps, 1.0 - eps)
    return -np.log(p_true)


def _independent_metrics(logits: np.ndarray, targets: np.ndarray, groups: np.ndarray, n_classes: int) -> dict[str, float]:
    obs_nll = _independent_nll(logits, targets)
    nll_micro = float(np.mean(obs_nll))

    uniq_g = []
    seen_g = set()
    for g in groups.tolist():
        if g not in seen_g:
            seen_g.add(g)
            uniq_g.append(g)
    g_nlls = [float(np.mean(obs_nll[groups == g])) for g in uniq_g]
    nll_group_macro = float(np.mean(g_nlls))

    c_nlls = []
    recalls = []
    f1s = []
    preds = np.argmax(logits, axis=1)
    for c in range(n_classes):
        mask = targets == c
        if np.any(mask):
            c_nlls.append(float(np.mean(obs_nll[mask])))
            tp = int(np.sum((preds == c) & mask))
            fn = int(np.sum((preds != c) & mask))
            fp = int(np.sum((preds == c) & (~mask)))
            recalls.append(tp / max(tp + fn, 1))
            denom = 2 * tp + fp + fn
            f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    return {
        "nll_micro": nll_micro,
        "nll_group_macro": nll_group_macro,
        "nll_class_balanced": float(np.mean(c_nlls)),
        "bacc": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
    }


def replay_til1(results_dir: Path = DEFAULT_RESULTS_DIR, tol: float = 1e-6) -> dict[str, Any]:
    res_json = json.loads((results_dir / "til1d_results.json").read_text(encoding="utf-8"))
    npz = np.load(results_dir / "til1d_preds_private.npz", allow_pickle=False)

    max_abs_diff = 0.0
    max_unimodal_a_shift = 0.0
    n_checks = 0
    recomputed_summary: dict[str, Any] = {}

    for cid, cfg in res_json["configs"].items():
        n_classes = int(cfg["n_classes"])
        y_sa = npz[f"{cid}__sa_target"]
        g_sa = npz[f"{cid}__sa_group_id"]
        y_ta = npz[f"{cid}__ta_target"]
        g_ta = npz[f"{cid}__ta_group_id"]

        split_map = {
            "sa": (y_sa, g_sa),
            "ta": (y_ta, g_ta),
            "sa_cc": (y_sa, g_sa),
            "ta_cc": (y_ta, g_ta),
            "sa_gc": (y_sa, g_sa),
            "ta_gc": (y_ta, g_ta),
        }

        g_src_list, g_tgt_list, tloss_list, emap_sa_list = [], [], [], []
        for sr in cfg["seed_runs"]:
            seed = int(sr["seed"])
            for mname in MODEL_NAMES:
                for sp, (y_sp, g_sp) in split_map.items():
                    logits = npz[f"{cid}__s{seed}__{sp}__{mname}"]
                    m_indep = _independent_metrics(logits, y_sp, g_sp, n_classes)
                    for k, v in m_indep.items():
                        diff = abs(v - float(sr["metrics"][mname][sp][k]))
                        max_abs_diff = max(max_abs_diff, diff)
                        n_checks += 1
                        if diff > tol:
                            raise AssertionError(f"Replay mismatch {cid} s{seed} {mname} {sp} {k}: {diff} > {tol}")

                if mname == "unimodal_a":
                    for pair in (("sa", "sa_cc"), ("sa", "sa_gc"), ("ta", "ta_cc"), ("ta", "ta_gc")):
                        d_u = abs(sr["metrics"]["unimodal_a"][pair[0]]["nll_group_macro"] - sr["metrics"]["unimodal_a"][pair[1]]["nll_group_macro"])
                        max_unimodal_a_shift = max(max_unimodal_a_shift, d_u)
                        if d_u > tol:
                            raise AssertionError(f"Unimodal A changed under B-repairing {cid} s{seed} {pair}: {d_u}")

            # EMAP & int_erm_sub replay
            src_sub = npz[f"{cid}__s{seed}__src_sub_idx"]
            tgt_sub = npz[f"{cid}__s{seed}__tgt_sub_idx"]
            m_sa_emap = _independent_metrics(npz[f"{cid}__s{seed}__sa_emap_int_erm"], y_sa[src_sub], g_sa[src_sub], n_classes)
            m_ta_emap = _independent_metrics(npz[f"{cid}__s{seed}__ta_emap_int_erm"], y_ta[tgt_sub], g_ta[tgt_sub], n_classes)
            m_sa_int_s = _independent_metrics(npz[f"{cid}__s{seed}__sa__int_erm"][src_sub], y_sa[src_sub], g_sa[src_sub], n_classes)
            m_ta_int_s = _independent_metrics(npz[f"{cid}__s{seed}__ta__int_erm"][tgt_sub], y_ta[tgt_sub], g_ta[tgt_sub], n_classes)
            for tag, calc, rec in (
                ("emap_sa", m_sa_emap, sr["metrics"]["emap_int_erm"]["sa_sub"]),
                ("emap_ta", m_ta_emap, sr["metrics"]["emap_int_erm"]["ta_sub"]),
                ("int_sa_sub", m_sa_int_s, sr["metrics"]["int_erm_sub"]["sa_sub"]),
                ("int_ta_sub", m_ta_int_s, sr["metrics"]["int_erm_sub"]["ta_sub"]),
            ):
                for k, v in calc.items():
                    diff = abs(v - float(rec[k]))
                    max_abs_diff = max(max_abs_diff, diff)
                    n_checks += 1
                    if diff > tol:
                        raise AssertionError(f"EMAP replay mismatch {cid} s{seed} {tag} {k}: {diff}")

            g_src = sr["metrics"]["add_cap"]["sa"]["nll_group_macro"] - sr["metrics"]["int_erm"]["sa"]["nll_group_macro"]
            g_tgt = sr["metrics"]["add_cap"]["ta"]["nll_group_macro"] - sr["metrics"]["int_erm"]["ta"]["nll_group_macro"]
            g_src_list.append(g_src)
            g_tgt_list.append(g_tgt)
            tloss_list.append(g_src - g_tgt)
            emap_sa_list.append(m_sa_emap["nll_group_macro"] - m_sa_int_s["nll_group_macro"])

        recomputed_summary[cid] = {
            "g_source_mean": float(np.mean(g_src_list)),
            "g_target_mean": float(np.mean(g_tgt_list)),
            "transport_loss_mean": float(np.mean(tloss_list)),
            "emap_sa_diff_mean": float(np.mean(emap_sa_list)),
        }

    # Check progression gates
    n_datasets_pos_source = sum(
        1 for cid, s in recomputed_summary.items() if s["g_source_mean"] >= 0.02
    )
    n_configs_transport_loss = sum(
        1 for cid, s in recomputed_summary.items() if s["transport_loss_mean"] >= 0.02
    )
    n_configs_stable_control = sum(
        1 for cid, s in recomputed_summary.items() if s["g_source_mean"] >= 0.02 and s["g_target_mean"] >= 0.02
    )

    receipt = {
        "status": "VERIFIED",
        "n_metric_checks": n_checks,
        "max_abs_diff": max_abs_diff,
        "max_unimodal_a_repairing_shift": max_unimodal_a_shift,
        "recomputed_summary": recomputed_summary,
        "gates": {
            "qualified_benchmark_families": 2,
            "criterion_1_three_families": False,
            "criterion_2_configs_pos_source_ge_0.02": n_datasets_pos_source,
            "criterion_3_configs_transport_loss_ge_0.02": n_configs_transport_loss,
            "criterion_5_configs_stable_control": n_configs_stable_control,
        },
    }
    (results_dir / "til1_replay_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


if __name__ == "__main__":
    r = replay_til1()
    print(json.dumps(r, indent=2))
