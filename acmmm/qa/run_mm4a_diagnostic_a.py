"""Execute MM-4A Diagnostic A (conventional EEG vs 450-ROI BOLD + nuisance/null controls)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from acmmm.qa.mm3a_readouts import pool_roi_windows
from acmmm.qa.mm4a_diagnostics import (
    extract_motion_40s_features,
    loso_bidirectional_retrieval,
    loso_cka_summary,
)


ROLES = ("sub-01", "sub-02", "sub-04")


def _lag1_autocorr_mean(x: np.ndarray) -> float:
    corrs = []
    for col in range(x.shape[1]):
        v = x[:, col]
        if np.std(v[:-1]) > 0 and np.std(v[1:]) > 0:
            corrs.append(float(np.corrcoef(v[:-1], v[1:])[0, 1]))
    return float(np.mean(corrs)) if corrs else 0.0


def run_diagnostic_a(
    *,
    eeg_cache_path: Path,
    derived_root: Path,
    work_root: Path,
    output_path: Path,
) -> dict[str, Any]:
    eeg_npz = np.load(eeg_cache_path, allow_pickle=False)
    starts = tuple(int(x) for x in eeg_npz["candidate_starts"].tolist())

    eeg_by_feat: dict[str, dict[str, np.ndarray]] = {
        "log_band_power": {},
        "log_covariance": {},
        "log_band_power_plus_covariance": {},
    }
    ecg_by_role: dict[str, np.ndarray] = {}
    ft_by_role: dict[str, np.ndarray] = {}
    stim_by_role: dict[str, np.ndarray] = {}
    motion_by_role: dict[str, np.ndarray] = {}
    roi_by_lag: dict[str, dict[str, np.ndarray]] = {"lag0": {}, "lag4s": {}, "lag6s": {}}

    for role in ROLES:
        prefix = role.replace("-", "_")
        for fname in eeg_by_feat:
            eeg_by_feat[fname][role] = np.asarray(eeg_npz[f"{prefix}_{fname}"], dtype=np.float64)
        ecg_by_role[role] = np.asarray(eeg_npz[f"{prefix}_ecg_nuisance"], dtype=np.float64)
        ft_by_role[role] = np.asarray(eeg_npz[f"{prefix}_feeltrace_nuisance"], dtype=np.float64)
        stim_by_role[role] = np.asarray(eeg_npz[f"{prefix}_trial_timing"], dtype=np.float64)

        roi_npz = np.load(derived_root / role / f"{role}_roi450_private.npz", allow_pickle=False)
        roi_ts = np.asarray(roi_npz["roi"], dtype=np.float64)
        roi_by_lag["lag0"][role] = pool_roi_windows(roi_ts, starts, frame_count=20).astype(np.float64)
        roi_by_lag["lag4s"][role] = pool_roi_windows(roi_ts, [k + 2 for k in starts], frame_count=20).astype(np.float64)
        roi_by_lag["lag6s"][role] = pool_roi_windows(roi_ts, [k + 3 for k in starts], frame_count=20).astype(np.float64)

        par = np.loadtxt(work_root / role / "bold_mc.par", dtype=np.float64)
        motion_by_role[role] = np.stack([extract_motion_40s_features(par[k : k + 20]) for k in starts]).astype(np.float64)

    # 1. Within-modality temporal structure checks
    within = {
        role: {
            "eeg_both_lag1_r": _lag1_autocorr_mean(eeg_by_feat["log_band_power_plus_covariance"][role]),
            "roi_lag0_lag1_r": _lag1_autocorr_mean(roi_by_lag["lag0"][role]),
        }
        for role in ROLES
    }

    # 2. Synthetic planted correspondence positive control (matched K=44, 3 roles)
    rng = np.random.default_rng(20261215)
    wx = rng.standard_normal((4, 285))
    wy = rng.standard_normal((4, 450))
    syn_x, syn_y = {}, {}
    for role in ROLES:
        z = rng.standard_normal((len(starts), 4))
        syn_x[role] = z @ wx + 0.05 * rng.standard_normal((len(starts), 285))
        syn_y[role] = z @ wy + 0.05 * rng.standard_normal((len(starts), 450))
    planted_control = {
        method: loso_bidirectional_retrieval(syn_x, syn_y, method=method)["macro_mrr"]
        for method in ("ridge", "rrr4", "cca4")
    }
    planted_control["cka"] = loso_cka_summary(syn_x, syn_y)["macro_cka"]

    # 3. Conventional EEG vs 450-ROI BOLD (lag0, lag4s, lag6s)
    retrieval_rows = []
    geometry_rows = []
    for lag_name, roi_dict in roi_by_lag.items():
        for feat_name, feat_dict in eeg_by_feat.items():
            cka = loso_cka_summary(feat_dict, roi_dict)
            geometry_rows.append({"lag": lag_name, "eeg_feature": feat_name, "fmri_feature": "ROI-450", **cka})
            for method in ("ridge", "rrr4", "cca4"):
                ret = loso_bidirectional_retrieval(feat_dict, roi_dict, method=method)
                retrieval_rows.append({"lag": lag_name, "eeg_feature": feat_name, "fmri_feature": "ROI-450", **ret})

    # 4. Nuisance-only & confound-residualized controls
    nuisance_rows = []
    combined_nuis = {
        role: np.concatenate((ecg_by_role[role], motion_by_role[role], ft_by_role[role], stim_by_role[role]), axis=1)
        for role in ROLES
    }
    for nuis_name, nuis_dict in (
        ("ECG", ecg_by_role),
        ("Motion", motion_by_role),
        ("FEELTRACE", ft_by_role),
        ("TrialTiming", stim_by_role),
        ("AllNuisance", combined_nuis),
    ):
        for lag_name in ("lag0", "lag4s"):
            ret = loso_bidirectional_retrieval(nuis_dict, roi_by_lag[lag_name], method="ridge")
            cka = loso_cka_summary(nuis_dict, roi_by_lag[lag_name])
            nuisance_rows.append({
                "predictor": nuis_name,
                "target": f"ROI-450_{lag_name}",
                "ridge_macro_mrr": ret["macro_mrr"],
                "ridge_shift_null_mean": ret["macro_shift_null_mean"],
                "macro_chance": ret["macro_chance"],
                "macro_cka": cka["macro_cka"],
                "macro_cka_minus_shift": cka["macro_cka_minus_shift_mean"],
            })

    # Also test EEG predicting each nuisance modality + EEG->ROI after AllNuisance residualization
    for nuis_name, nuis_dict in (("ECG", ecg_by_role), ("Motion", motion_by_role), ("FEELTRACE", ft_by_role)):
        ret = loso_bidirectional_retrieval(eeg_by_feat["log_band_power_plus_covariance"], nuis_dict, method="ridge")
        cka = loso_cka_summary(eeg_by_feat["log_band_power_plus_covariance"], nuis_dict)
        nuisance_rows.append({
            "predictor": "EEG_bp_cov",
            "target": nuis_name,
            "ridge_macro_mrr": ret["macro_mrr"],
            "ridge_shift_null_mean": ret["macro_shift_null_mean"],
            "macro_chance": ret["macro_chance"],
            "macro_cka": cka["macro_cka"],
            "macro_cka_minus_shift": cka["macro_cka_minus_shift_mean"],
        })

    residualized_rows = []
    for lag_name in ("lag0", "lag4s"):
        for method in ("ridge", "rrr4", "cca4"):
            ret = loso_bidirectional_retrieval(
                eeg_by_feat["log_band_power_plus_covariance"],
                roi_by_lag[lag_name],
                method=method,
                nuisance_y_by_role=combined_nuis,
            )
            residualized_rows.append({
                "lag": lag_name,
                "eeg_feature": "log_band_power_plus_covariance",
                "target": "ROI-450_residualized_AllNuisance",
                **ret,
            })

    result = {
        "schema": "acmmm-mm4a-diagnostic-a-v1",
        "roles": list(ROLES),
        "K": len(starts),
        "eeg_cache_sha256": hashlib.sha256(eeg_cache_path.read_bytes()).hexdigest(),
        "within_modality_autocorr": within,
        "planted_positive_control": planted_control,
        "geometry": geometry_rows,
        "retrieval": retrieval_rows,
        "nuisance_controls": nuisance_rows,
        "residualized_retrieval": residualized_rows,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eeg-cache", required=True, type=Path)
    parser.add_argument("--derived-root", required=True, type=Path)
    parser.add_argument("--work-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run_diagnostic_a(
        eeg_cache_path=args.eeg_cache,
        derived_root=args.derived_root,
        work_root=args.work_root,
        output_path=args.output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
