"""Execute MM-4B CPU-only diagnostics (Tasks B, C, D, E) on existing verified ds002725 caches."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from acmmm.qa.mm3a_readouts import pool_roi_windows
from acmmm.qa.mm4a_diagnostics import extract_motion_40s_features
from acmmm.qa.mm4b_diagnostics import (
    continuous_ridge_prediction,
    evaluate_half_gallery_comparison,
    evaluate_loso_44,
    extract_eeg_temporal_readouts,
    extract_roi_temporal_readouts,
    within_subject_blocked_splits,
)


ROLES = ("sub-01", "sub-02", "sub-04")


def run_mm4b(
    *,
    eeg_cache_path: Path,
    gpu_cache_path: Path,
    derived_root: Path,
    work_root: Path,
    output_path: Path,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    eeg_npz = np.load(eeg_cache_path, allow_pickle=False)
    gpu_npz = np.load(gpu_cache_path, allow_pickle=False)
    starts = tuple(int(x) for x in eeg_npz["candidate_starts"].tolist())

    conv_eeg: dict[str, np.ndarray] = {}
    cb_enc: dict[str, np.ndarray] = {}
    swift_pre_0: dict[str, np.ndarray] = {}
    roi_0: dict[str, np.ndarray] = {}
    roi_4: dict[str, np.ndarray] = {}

    n1_tech: dict[str, np.ndarray] = {}
    n2_stim: dict[str, np.ndarray] = {}
    n3_all: dict[str, np.ndarray] = {}

    roi_readouts: dict[str, dict[str, np.ndarray]] = {
        "roi_global_mean": {},
        "roi_4bins_raw": {},
        "roi_hrf_weighted": {},
        "roi_hamming_control": {},
        "roi_10s_lag4s": {},
    }
    eeg_readouts: dict[str, dict[str, np.ndarray]] = {
        "eeg_30s_bp": {},
        "eeg_3x10s_bp_raw": {},
        "eeg_10s_center": {},
    }

    for role in ROLES:
        p = role.replace("-", "_")
        conv_eeg[role] = np.asarray(eeg_npz[f"{p}_log_band_power_plus_covariance"], dtype=np.float64)
        cb_enc[role] = np.asarray(gpu_npz[f"{p}_cb_pretrained_enc_centered"], dtype=np.float64)
        swift_pre_0[role] = np.asarray(gpu_npz[f"{p}_swift_pretrained_lag0"], dtype=np.float64)

        ecg = np.asarray(eeg_npz[f"{p}_ecg_nuisance"], dtype=np.float64)
        ft = np.asarray(eeg_npz[f"{p}_feeltrace_nuisance"], dtype=np.float64)
        tt = np.asarray(eeg_npz[f"{p}_trial_timing"], dtype=np.float64)
        par = np.loadtxt(work_root / role / "bold_mc.par", dtype=np.float64)
        mot = np.stack([extract_motion_40s_features(par[k : k + 20]) for k in starts]).astype(np.float64)
        n1_tech[role] = np.concatenate((mot, ecg), axis=1)
        n2_stim[role] = np.concatenate((tt, ft), axis=1)
        n3_all[role] = np.concatenate((n1_tech[role], n2_stim[role]), axis=1)

        roi_ts = np.asarray(
            np.load(derived_root / role / f"{role}_roi450_private.npz", allow_pickle=False)["roi"],
            dtype=np.float64,
        )
        roi_0[role] = pool_roi_windows(roi_ts, starts, frame_count=20).astype(np.float64)
        roi_4[role] = pool_roi_windows(roi_ts, [k + 2 for k in starts], frame_count=20).astype(np.float64)

        r_ro = extract_roi_temporal_readouts(roi_ts, starts)
        for k_name, arr in r_ro.items():
            roi_readouts[k_name][role] = arr
        e_ro = extract_eeg_temporal_readouts(eeg_npz[f"{p}_cbramod_centered_scaled"])
        for k_name, arr in e_ro.items():
            eeg_readouts[k_name][role] = arr

    nuis_map = {"N0": None, "N1_tech_phys": n1_tech, "N2_stim_behav": n2_stim, "N3_all": n3_all}

    # --- Task B: Nuisance decomposition (N0, N1, N2, N3 y_only) + Incremental ROI prediction ---
    task_b_retrieval = []
    for n_name, n_dict in nuis_map.items():
        rmode = "none" if n_name == "N0" else "y_only"
        for lag_name, y_dict in (("lag0", roi_0), ("lag4s", roi_4)):
            for method in ("ridge", "rrr4"):
                res = evaluate_loso_44(
                    conv_eeg,
                    y_dict,
                    nuis_by_role=n_dict,
                    residualize_mode=rmode,
                    method=method,
                )
                task_b_retrieval.append({"nuisance": n_name, "lag": lag_name, **res})

    task_b_incremental = []
    splits = within_subject_blocked_splits(44, purge_windows=2)
    for lag_name, y_dict in (("lag0", roi_0), ("lag4s", roi_4)):
        for alpha in (100.0, 1.0):
            # LOSO incremental prediction
            for n_name in ("N1_tech_phys", "N2_stim_behav", "N3_all"):
                n_dict = nuis_map[n_name]
                assert n_dict is not None
                loso_nuis, loso_eeg, loso_both = [], [], []
                within_nuis, within_eeg, within_both = [], [], []
                for ev in ROLES:
                    tr_roles = [r for r in ROLES if r != ev]
                    x_e_tr = np.concatenate([conv_eeg[r] for r in tr_roles], axis=0)
                    x_n_tr = np.concatenate([n_dict[r] for r in tr_roles], axis=0)
                    y_tr = np.concatenate([y_dict[r] for r in tr_roles], axis=0)
                    x_e_ev, x_n_ev, y_ev = conv_eeg[ev], n_dict[ev], y_dict[ev]

                    loso_nuis.append(continuous_ridge_prediction(x_n_tr, y_tr, x_n_ev, y_ev, alpha=alpha))
                    loso_eeg.append(continuous_ridge_prediction(x_e_tr, y_tr, x_e_ev, y_ev, alpha=alpha))
                    loso_both.append(
                        continuous_ridge_prediction(
                            np.concatenate((x_n_tr, x_e_tr), axis=1),
                            y_tr,
                            np.concatenate((x_n_ev, x_e_ev), axis=1),
                            y_ev,
                            alpha=alpha,
                        )
                    )
                    for tr_idx, _, ev_idx in splits:
                        wn = continuous_ridge_prediction(n_dict[ev][tr_idx], y_dict[ev][tr_idx], n_dict[ev][ev_idx], y_dict[ev][ev_idx], alpha=alpha)
                        we = continuous_ridge_prediction(conv_eeg[ev][tr_idx], y_dict[ev][tr_idx], conv_eeg[ev][ev_idx], y_dict[ev][ev_idx], alpha=alpha)
                        wb = continuous_ridge_prediction(
                            np.concatenate((n_dict[ev][tr_idx], conv_eeg[ev][tr_idx]), axis=1),
                            y_dict[ev][tr_idx],
                            np.concatenate((n_dict[ev][ev_idx], conv_eeg[ev][ev_idx]), axis=1),
                            y_dict[ev][ev_idx],
                            alpha=alpha,
                        )
                        within_nuis.append(wn)
                        within_eeg.append(we)
                        within_both.append(wb)
                for cv_name, r_n, r_e, r_b in (
                    ("loso", loso_nuis, loso_eeg, loso_both),
                    ("within_blocked", within_nuis, within_eeg, within_both),
                ):
                    mn_r = float(np.mean([d["mean_roi_r"] for d in r_n]))
                    me_r = float(np.mean([d["mean_roi_r"] for d in r_e]))
                    mb_r = float(np.mean([d["mean_roi_r"] for d in r_b]))
                    mn_r2 = float(np.mean([d["mean_roi_r2"] for d in r_n]))
                    mb_r2 = float(np.mean([d["mean_roi_r2"] for d in r_b]))
                    task_b_incremental.append({
                        "cv": cv_name,
                        "lag": lag_name,
                        "alpha": alpha,
                        "nuisance": n_name,
                        "nuis_only_mean_r": mn_r,
                        "eeg_only_mean_r": me_r,
                        "nuis_plus_eeg_mean_r": mb_r,
                        "delta_r": mb_r - mn_r,
                        "nuis_only_mean_r2": mn_r2,
                        "nuis_plus_eeg_mean_r2": mb_r2,
                        "delta_r2": mb_r2 - mn_r2,
                    })

    # --- Task C: Within-participant blocked CV vs Matched-budget LOSO vs Natural-budget LOSO (K=22) ---
    task_c = []
    for pair_name, x_d, y_d in (
        ("Conv_bp_cov__ROI-450_lag0", conv_eeg, roi_0),
        ("Conv_bp_cov__ROI-450_lag4s", conv_eeg, roi_4),
        ("CB_pretrained_enc__SwiFT_pretrained_lag0", cb_enc, swift_pre_0),
    ):
        for n_name, rmode in (("N0", "none"), ("N3_all", "y_only")):
            n_dict = nuis_map[n_name]
            for mode in ("within_22", "loso_matched_22", "loso_natural_22"):
                for method in ("ridge", "rrr4"):
                    res = evaluate_half_gallery_comparison(
                        x_d,
                        y_d,
                        mode=mode,
                        nuis_by_role=n_dict,
                        residualize_mode=rmode,
                        method=method,
                    )
                    task_c.append({"pair": pair_name, "nuisance": n_name, **res})

    # --- Task D: Temporal readout diagnostic on available caches ---
    task_d = []
    roi_configs = (
        ("roi_global_mean", roi_readouts["roi_global_mean"], None),
        ("roi_4bins_pca32", roi_readouts["roi_4bins_raw"], 32),
        ("roi_hrf_weighted", roi_readouts["roi_hrf_weighted"], None),
        ("roi_hamming_control", roi_readouts["roi_hamming_control"], None),
    )
    for r_name, y_d, pca_d in roi_configs:
        for n_name, rmode in (("N0", "none"), ("N3_all", "y_only")):
            n_dict = nuis_map[n_name]
            for method in ("ridge", "rrr4"):
                res_l = evaluate_loso_44(conv_eeg, y_d, nuis_by_role=n_dict, residualize_mode=rmode, method=method, pca_dim=pca_d)
                res_w = evaluate_half_gallery_comparison(conv_eeg, y_d, mode="within_22", nuis_by_role=n_dict, residualize_mode=rmode, method=method, pca_dim=16 if pca_d else None)
                task_d.append({"comparison": "roi_readout", "readout": r_name, "nuisance": n_name, **res_l})
                task_d.append({"comparison": "roi_readout", "readout": r_name, "nuisance": n_name, **res_w})

    eeg_configs = (
        ("eeg_30s_bp__vs__roi_global_mean", eeg_readouts["eeg_30s_bp"], roi_readouts["roi_global_mean"], None),
        ("eeg_3x10s_bp_pca16__vs__roi_global_mean", eeg_readouts["eeg_3x10s_bp_raw"], roi_readouts["roi_global_mean"], 16),
        ("eeg_10s_center__vs__roi_10s_lag4s", eeg_readouts["eeg_10s_center"], roi_readouts["roi_10s_lag4s"], None),
    )
    for e_name, x_d, y_d, pca_d in eeg_configs:
        for n_name, rmode in (("N0", "none"), ("N3_all", "y_only")):
            n_dict = nuis_map[n_name]
            for method in ("ridge", "rrr4"):
                res_l = evaluate_loso_44(x_d, y_d, nuis_by_role=n_dict, residualize_mode=rmode, method=method, pca_dim=pca_d)
                res_w = evaluate_half_gallery_comparison(x_d, y_d, mode="within_22", nuis_by_role=n_dict, residualize_mode=rmode, method=method, pca_dim=pca_d)
                task_d.append({"comparison": "eeg_readout", "readout": e_name, "nuisance": n_name, **res_l})
                task_d.append({"comparison": "eeg_readout", "readout": e_name, "nuisance": n_name, **res_w})

    # --- Task E: Low-sample train-only PCA estimation diagnostic ---
    task_e = []
    for pair_name, x_d, y_d, n_name, rmode in (
        ("Conv_bp_cov__ROI-450_lag0", conv_eeg, roi_0, "N0", "none"),
        ("Conv_bp_cov__ROI-450_lag0", conv_eeg, roi_0, "N3_all", "y_only"),
        ("Conv_bp_cov__ROI-450_lag4s", conv_eeg, roi_4, "N3_all", "y_only"),
        ("CB_pretrained_enc__SwiFT_pretrained_lag0", cb_enc, swift_pre_0, "N0", "none"),
    ):
        n_dict = nuis_map[n_name]
        for pca_d in (None, 8, 16, 32):
            for method in ("ridge", "rrr4", "cca4"):
                res_l = evaluate_loso_44(x_d, y_d, nuis_by_role=n_dict, residualize_mode=rmode, method=method, pca_dim=pca_d)
                task_e.append({"pair": pair_name, "nuisance": n_name, **res_l})
                if pca_d in (None, 8, 16):
                    res_w = evaluate_half_gallery_comparison(x_d, y_d, mode="within_22", nuis_by_role=n_dict, residualize_mode=rmode, method=method, pca_dim=pca_d)
                    task_e.append({"pair": pair_name, "nuisance": n_name, **res_w})

    result = {
        "schema": "acmmm-mm4b-diagnostics-v1",
        "elapsed_seconds": time.perf_counter() - t0,
        "eeg_cache_sha256": hashlib.sha256(eeg_cache_path.read_bytes()).hexdigest(),
        "gpu_cache_sha256": hashlib.sha256(gpu_cache_path.read_bytes()).hexdigest(),
        "unavailable_native_tokens": {
            "cbramod_unpooled": "(44, 19, 30, 200) not saved in mm4a_gpu_frozen_features_private.npz (pooled to 200-D during GPU job 15378728)",
            "swift_unpooled": "(44, 288, 2, 2, 2, 20) not saved in mm4a_gpu_frozen_features_private.npz (pooled to 288-D during GPU job 15378728)",
        },
        "task_b_retrieval": task_b_retrieval,
        "task_b_incremental": task_b_incremental,
        "task_c_within_vs_loso": task_c,
        "task_d_temporal_readouts": task_d,
        "task_e_low_sample_pca": task_e,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eeg-cache", required=True, type=Path)
    parser.add_argument("--gpu-cache", required=True, type=Path)
    parser.add_argument("--derived-root", required=True, type=Path)
    parser.add_argument("--work-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    res = run_mm4b(
        eeg_cache_path=args.eeg_cache,
        gpu_cache_path=args.gpu_cache,
        derived_root=args.derived_root,
        work_root=args.work_root,
        output_path=args.output,
    )
    print(f"MM4B_DONE: elapsed_s={res['elapsed_seconds']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
