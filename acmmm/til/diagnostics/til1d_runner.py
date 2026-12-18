"""TIL-1D: Multi-dataset 5-seed characterization of interaction transportability & interventions."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from acmmm.til.adapters.hust_adapter import (
    DEFAULT_BLOCKS,
    FS_HZ,
    HEALTH_STATES,
    HUST_RAW_ROOT,
    WINDOW_SAMPLES,
    WORKING_CONDITIONS,
    _load_mmdg_module,
)
from acmmm.til.adapters.mmsa_adapter import load_mmsa_mosi_to_sims
from acmmm.til.baselines.models_v2 import fit_and_predict_til_v2
from acmmm.til.diagnostics.interventions import (
    apply_class_conditional_repairing,
    apply_group_conditioned_repairing,
)
from acmmm.til.protocols.schema_v2 import TILDatasetBundleV2
from acmmm.til.verification.metrics import compute_interaction_gain
from acmmm.til.verification.metrics_v2 import evaluate_predictions_v2

OUT_DIR = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1-results")
SEEDS = (0, 1, 2, 3, 4)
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


def _preload_hust_recordings() -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
    """Parse all 24 HUST raw files once and compute official 512-FFT features."""
    hust_pre = _load_mmdg_module("utils/HUST_preprocess.py", "mmdg_hust_preprocess")
    dl_1d = _load_mmdg_module("utils/data_loader_1d.py", "mmdg_hust_data_loader_1d")
    cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for health in HEALTH_STATES:
        for cond in WORKING_CONDITIONS:
            fpath = HUST_RAW_ROOT / f"{health}_{cond}.txt"
            vib_xyz, aud_raw = hust_pre.parse_txt_file(str(fpath))
            vib_fused = hust_pre.fuse_triaxial_vibration(vib_xyz)
            n_win = min(len(vib_fused), len(aud_raw)) // WINDOW_SAMPLES
            vib_wins = vib_fused[: n_win * WINDOW_SAMPLES].reshape(n_win, WINDOW_SAMPLES)
            aud_wins = aud_raw[: n_win * WINDOW_SAMPLES].reshape(n_win, WINDOW_SAMPLES)
            vib_feat = dl_1d.process_signal({"sig": vib_wins.T}, "sig", True, 512).astype(np.float32)
            aud_feat = dl_1d.process_signal({"sig": aud_wins.T}, "sig", True, 512).astype(np.float32)
            cache[(health, cond)] = (vib_feat, aud_feat)
    return cache


def _build_hust_lodo_from_cache(
    cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]],
    target_domain: str,
) -> TILDatasetBundleV2:
    vib_list, aud_list, y_list = [], [], []
    sample_ids, group_ids, env_ids, roles, run_ids, timestamps = [], [], [], [], [], []
    for label_idx, health in enumerate(HEALTH_STATES):
        for cond in WORKING_CONDITIONS:
            vib_feat, aud_feat = cache[(health, cond)]
            rec_id = f"{health}_{cond}"
            role_keys = ["target_assess"] if cond == target_domain else ["source_train", "source_select", "source_assess"]
            for role in role_keys:
                w_start, w_end = DEFAULT_BLOCKS[role]
                grp = f"{rec_id}__{role}"
                for w in range(w_start, w_end):
                    vib_list.append(vib_feat[w])
                    aud_list.append(aud_feat[w])
                    y_list.append(label_idx)
                    sample_ids.append(f"HUST::{target_domain}::{rec_id}::w{w:03d}")
                    group_ids.append(grp)
                    env_ids.append(cond)
                    roles.append(role)
                    run_ids.append(rec_id)
                    timestamps.append(float(w * WINDOW_SAMPLES) / FS_HZ)

    return TILDatasetBundleV2(
        dataset_id=f"HUST_LODO_{target_domain}",
        sample_id=np.asarray(sample_ids, dtype=str),
        group_id=np.asarray(group_ids, dtype=str),
        environment_id=np.asarray(env_ids, dtype=str),
        modality_a=np.stack(vib_list, axis=0).astype(np.float32),
        modality_b=np.stack(aud_list, axis=0).astype(np.float32),
        target=np.asarray(y_list, dtype=np.int64),
        split_role=np.asarray(roles, dtype=str),
        observation_provenance=(
            f"MMDG_Benchmark/HUSTmotor parse_txt_file+fuse_triaxial_vibration+process_signal(512-FFT); "
            f"chronological non-overlapping 1024-pt windows with 1-window exclusion margins; LODO target={target_domain}"
        ),
        n_classes=len(HEALTH_STATES),
        run_id=np.asarray(run_ids, dtype=str),
        original_timestamp=np.asarray(timestamps, dtype=np.float64),
        extra={"target_domain": target_domain},
    )


def _strip_arrays(m: dict[str, Any]) -> dict[str, float]:
    return {k: float(v) for k, v in m.items() if isinstance(v, (int, float, np.floating))}


def _agg_mean_sd(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "se": float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0,
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hust_cache = _preload_hust_recordings()
    bundles: list[TILDatasetBundleV2] = [
        _build_hust_lodo_from_cache(hust_cache, cond) for cond in WORKING_CONDITIONS
    ]
    bundles.append(load_mmsa_mosi_to_sims())

    npz_store: dict[str, np.ndarray] = {}
    summary: dict[str, Any] = {
        "seeds": list(SEEDS),
        "hac_status": "BLOCKED (missing mmcv, soundfile, imageio in venv-nifti; 0 B downloaded)",
        "configs": {},
    }

    for bundle in bundles:
        cid = bundle.dataset_id
        sa = bundle.role_indices("source_assess")
        ta = bundle.role_indices("target_assess")

        npz_store[f"{cid}__sa_sample_id"] = bundle.sample_id[sa]
        npz_store[f"{cid}__sa_group_id"] = bundle.group_id[sa]
        npz_store[f"{cid}__sa_target"] = bundle.target[sa]
        npz_store[f"{cid}__ta_sample_id"] = bundle.sample_id[ta]
        npz_store[f"{cid}__ta_group_id"] = bundle.group_id[ta]
        npz_store[f"{cid}__ta_target"] = bundle.target[ta]

        cfg_rec: dict[str, Any] = {
            "n_classes": int(bundle.n_classes),
            "n_source_train": int(len(bundle.role_indices("source_train"))),
            "n_source_select": int(len(bundle.role_indices("source_select"))),
            "n_source_assess": int(len(sa)),
            "n_target_assess": int(len(ta)),
            "seed_runs": [],
            "aggregate": {},
        }

        for seed in SEEDS:
            b_cc, rec_cc = apply_class_conditional_repairing(
                bundle, seed=1000 + seed, roles=("source_assess", "target_assess")
            )
            b_gc, rec_gc = apply_group_conditioned_repairing(
                bundle, seed=2000 + seed, roles=("source_assess", "target_assess")
            )
            extra_eval = {
                "sa_cc": (b_cc.modality_a[sa], b_cc.modality_b[sa]),
                "ta_cc": (b_cc.modality_a[ta], b_cc.modality_b[ta]),
                "sa_gc": (b_gc.modality_a[sa], b_gc.modality_b[sa]),
                "ta_gc": (b_gc.modality_a[ta], b_gc.modality_b[ta]),
            }
            res = fit_and_predict_til_v2(
                bundle, hidden_dim=64, seed=seed, epochs=80, run_emap=True, extra_eval=extra_eval
            )

            # Save EMAP subset indices and logits
            src_sub = res["emap"]["source_sub_idx"]
            tgt_sub = res["emap"]["target_sub_idx"]
            npz_store[f"{cid}__s{seed}__src_sub_idx"] = src_sub
            npz_store[f"{cid}__s{seed}__tgt_sub_idx"] = tgt_sub
            npz_store[f"{cid}__s{seed}__sa_emap_int_erm"] = res["emap"]["source_emap_int_erm"]
            npz_store[f"{cid}__s{seed}__ta_emap_int_erm"] = res["emap"]["target_emap_int_erm"]

            seed_rec: dict[str, Any] = {
                "seed": seed,
                "config_hash": res["config_hash"],
                "int_erm_state_sha256": res["int_erm_state_sha256"],
                "param_counts": res["param_counts"],
                "receipt_cc": rec_cc,
                "receipt_gc": rec_gc,
                "metrics": {},
            }

            eval_splits = {
                "sa": (bundle.target[sa], bundle.group_id[sa], "source_assess"),
                "ta": (bundle.target[ta], bundle.group_id[ta], "target_assess"),
                "sa_cc": (bundle.target[sa], bundle.group_id[sa], "sa_cc"),
                "ta_cc": (bundle.target[ta], bundle.group_id[ta], "ta_cc"),
                "sa_gc": (bundle.target[sa], bundle.group_id[sa], "sa_gc"),
                "ta_gc": (bundle.target[ta], bundle.group_id[ta], "ta_gc"),
            }

            for mname in MODEL_NAMES:
                seed_rec["metrics"][mname] = {}
                for sp_short, (y_sp, g_sp, pred_key) in eval_splits.items():
                    logits = res["preds"][mname][pred_key]
                    npz_store[f"{cid}__s{seed}__{sp_short}__{mname}"] = logits
                    m_eval = evaluate_predictions_v2(logits, y_sp, g_sp, bundle.n_classes)
                    seed_rec["metrics"][mname][sp_short] = _strip_arrays(m_eval)

            # EMAP & matched-subset int_erm
            m_sa_emap = evaluate_predictions_v2(
                res["emap"]["source_emap_int_erm"], bundle.target[sa][src_sub], bundle.group_id[sa][src_sub], bundle.n_classes
            )
            m_ta_emap = evaluate_predictions_v2(
                res["emap"]["target_emap_int_erm"], bundle.target[ta][tgt_sub], bundle.group_id[ta][tgt_sub], bundle.n_classes
            )
            m_sa_int_sub = evaluate_predictions_v2(
                res["preds"]["int_erm"]["source_assess"][src_sub], bundle.target[sa][src_sub], bundle.group_id[sa][src_sub], bundle.n_classes
            )
            m_ta_int_sub = evaluate_predictions_v2(
                res["preds"]["int_erm"]["target_assess"][tgt_sub], bundle.target[ta][tgt_sub], bundle.group_id[ta][tgt_sub], bundle.n_classes
            )
            seed_rec["metrics"]["emap_int_erm"] = {
                "sa_sub": _strip_arrays(m_sa_emap),
                "ta_sub": _strip_arrays(m_ta_emap),
            }
            seed_rec["metrics"]["int_erm_sub"] = {
                "sa_sub": _strip_arrays(m_sa_int_sub),
                "ta_sub": _strip_arrays(m_ta_int_sub),
            }

            # Interaction gains (group-macro NLL: add_cap - int_erm)
            g_sa = compute_interaction_gain(
                np.asarray(evaluate_predictions_v2(res["preds"]["add_cap"]["source_assess"], bundle.target[sa], bundle.group_id[sa], bundle.n_classes)["obs_nll"]),
                np.asarray(evaluate_predictions_v2(res["preds"]["int_erm"]["source_assess"], bundle.target[sa], bundle.group_id[sa], bundle.n_classes)["obs_nll"]),
                bundle.group_id[sa],
            )
            g_ta = compute_interaction_gain(
                np.asarray(evaluate_predictions_v2(res["preds"]["add_cap"]["target_assess"], bundle.target[ta], bundle.group_id[ta], bundle.n_classes)["obs_nll"]),
                np.asarray(evaluate_predictions_v2(res["preds"]["int_erm"]["target_assess"], bundle.target[ta], bundle.group_id[ta], bundle.n_classes)["obs_nll"]),
                bundle.group_id[ta],
            )
            g_sa_val = seed_rec["metrics"]["add_cap"]["sa"]["nll_group_macro"] - seed_rec["metrics"]["int_erm"]["sa"]["nll_group_macro"]
            g_ta_val = seed_rec["metrics"]["add_cap"]["ta"]["nll_group_macro"] - seed_rec["metrics"]["int_erm"]["ta"]["nll_group_macro"]
            seed_rec["gains"] = {
                "g_source_assess": float(g_sa_val),
                "g_target_assess": float(g_ta_val),
                "transport_loss": float(g_sa_val - g_ta_val),
                "g_sa_cc": float(seed_rec["metrics"]["add_cap"]["sa_cc"]["nll_group_macro"] - seed_rec["metrics"]["int_erm"]["sa_cc"]["nll_group_macro"]),
                "g_ta_cc": float(seed_rec["metrics"]["add_cap"]["ta_cc"]["nll_group_macro"] - seed_rec["metrics"]["int_erm"]["ta_cc"]["nll_group_macro"]),
                "emap_sa_diff": float(seed_rec["metrics"]["emap_int_erm"]["sa_sub"]["nll_group_macro"] - seed_rec["metrics"]["int_erm_sub"]["sa_sub"]["nll_group_macro"]),
                "emap_ta_diff": float(seed_rec["metrics"]["emap_int_erm"]["ta_sub"]["nll_group_macro"] - seed_rec["metrics"]["int_erm_sub"]["ta_sub"]["nll_group_macro"]),
                "g_source_group_se": float(g_sa["g_group_se"]),
                "g_target_group_se": float(g_ta["g_group_se"]),
            }
            cfg_rec["seed_runs"].append(seed_rec)
            print(
                f"[{cid} seed={seed}] G_src={g_sa_val:+.4f}, G_tgt={g_ta_val:+.4f}, "
                f"T_loss={g_sa_val - g_ta_val:+.4f}, EMAP_src={seed_rec['gains']['emap_sa_diff']:+.4f} "
                f"({time.time() - t0:.1f}s)",
                flush=True,
            )

        # Aggregate across 5 seeds
        for gk in ("g_source_assess", "g_target_assess", "transport_loss", "g_sa_cc", "g_ta_cc", "emap_sa_diff", "emap_ta_diff"):
            cfg_rec["aggregate"][gk] = _agg_mean_sd([sr["gains"][gk] for sr in cfg_rec["seed_runs"]])
        cfg_rec["aggregate"]["models"] = {}
        for mname in MODEL_NAMES:
            cfg_rec["aggregate"]["models"][mname] = {
                sp: {
                    metric: _agg_mean_sd([sr["metrics"][mname][sp][metric] for sr in cfg_rec["seed_runs"]])
                    for metric in ("nll_group_macro", "nll_micro", "nll_class_balanced", "bacc", "macro_f1")
                }
                for sp in ("sa", "ta", "sa_cc", "ta_cc", "sa_gc", "ta_gc")
            }
        summary["configs"][cid] = cfg_rec

    summary["elapsed_seconds"] = float(time.time() - t0)
    np.savez_compressed(OUT_DIR / "til1d_preds_private.npz", **npz_store)
    (OUT_DIR / "til1d_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"DONE in {summary['elapsed_seconds']:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
