"""TIL-1R Task A6: Reproducible public-safe MMSA feature provenance & unimodal error audit."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from acmmm.til.adapters.mmsa_adapter import MMSA_ROOT, load_mmsa_mosi_to_sims

HIST_DIR = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1-results")
OUT_DIR = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1v-results")


def _mod_stats(x_tr: np.ndarray, x_sa: np.ndarray, x_ta: np.ndarray) -> dict[str, Any]:
    mu = x_tr.mean(axis=0)
    sd_raw = x_tr.std(axis=0)
    n_floor = int((sd_raw < 1e-6).sum())
    n_zero_var = int((sd_raw == 0.0).sum())
    sd = np.maximum(sd_raw, 1e-6)
    z_sa = (x_sa - mu) / sd
    z_ta = (x_ta - mu) / sd
    return {
        "dim": int(x_tr.shape[1]),
        "tr_raw_mean_range": [float(mu.min()), float(mu.max())],
        "tr_raw_std_range": [float(sd_raw.min()), float(sd_raw.max())],
        "tr_n_std_lt_1e-6": n_floor,
        "tr_n_std_eq_0": n_zero_var,
        "ta_raw_mean_range": [float(x_ta.mean(0).min()), float(x_ta.mean(0).max())],
        "ta_raw_std_range": [float(x_ta.std(0).min()), float(x_ta.std(0).max())],
        "z_sa_abs_max": float(np.max(np.abs(z_sa))),
        "z_sa_q99": float(np.quantile(np.abs(z_sa), 0.99)),
        "z_sa_frac_gt_10": float(np.mean(np.abs(z_sa) > 10.0)),
        "z_ta_abs_max": float(np.max(np.abs(z_ta))),
        "z_ta_q99": float(np.quantile(np.abs(z_ta), 0.99)),
        "z_ta_frac_gt_10": float(np.mean(np.abs(z_ta) > 10.0)),
        "z_ta_per_dim_abs_mean_max": float(np.max(np.abs(z_ta.mean(0)))),
    }


def _class_conditional_unimodal_errors(hist_npz: Any) -> dict[str, Any]:
    y_sa = hist_npz["MMSA_MOSI_TO_SIMS__sa_target"]
    y_ta = hist_npz["MMSA_MOSI_TO_SIMS__ta_target"]
    out: dict[str, Any] = {}
    for mod in ("unimodal_a", "unimodal_b"):
        out[mod] = {}
        for sp, y in (("sa", y_sa), ("ta", y_ta)):
            cls_acc: dict[str, list[float]] = {"class_0_acc": [], "class_1_acc": []}
            for seed in range(5):
                logits = hist_npz[f"MMSA_MOSI_TO_SIMS__s{seed}__{sp}__{mod}"]
                preds = np.argmax(logits, axis=1)
                for c in (0, 1):
                    mask = y == c
                    cls_acc[f"class_{c}_acc"].append(float(np.mean(preds[mask] == c)))
            out[mod][sp] = {
                k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))}
                for k, v in cls_acc.items()
            }
    return out


def run_mmsa_audit() -> dict[str, Any]:
    with open(MMSA_ROOT / "mosi.pkl", "rb") as f:
        mosi_tr = pickle.load(f)["train"]
    with open(MMSA_ROOT / "sims.pkl", "rb") as f:
        sims_te = pickle.load(f)["test"]

    bundle = load_mmsa_mosi_to_sims()
    tr = bundle.role_indices("source_train")
    sa = bundle.role_indices("source_assess")
    ta = bundle.role_indices("target_assess")

    hist_npz = np.load(HIST_DIR / "til1d_preds_private.npz", allow_pickle=False)

    audit = {
        "mosi_raw_text_samples": [str(x) for x in mosi_tr["raw_text"][:3]],
        "sims_raw_text_samples": [str(x) for x in sims_te["raw_text"][:3]],
        "mosi_audio_first_dim_means": [float(x) for x in bundle.modality_b[tr].mean(0)[:6]],
        "sims_audio_first_dim_means": [float(x) for x in bundle.modality_b[ta].mean(0)[:6]],
        "mosi_audio_first_dim_stds": [float(x) for x in bundle.modality_b[tr].std(0)[:6]],
        "sims_audio_first_dim_stds": [float(x) for x in bundle.modality_b[ta].std(0)[:6]],
        "text_768d": _mod_stats(bundle.modality_a[tr], bundle.modality_a[sa], bundle.modality_a[ta]),
        "audio_25d": _mod_stats(bundle.modality_b[tr], bundle.modality_b[sa], bundle.modality_b[ta]),
        "sims_audio_lengths_range": [int(np.min(sims_te["audio_lengths"])), int(np.max(sims_te["audio_lengths"]))],
        "class_conditional_unimodal_errors": _class_conditional_unimodal_errors(hist_npz),
        "classification": "FEATURE PROVENANCE UNRESOLVED (numerical distribution mismatch + cross-lingual English/Mandarin text)",
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "til1v_mmsa_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return audit


if __name__ == "__main__":
    print(json.dumps(run_mmsa_audit(), indent=2, ensure_ascii=False))
