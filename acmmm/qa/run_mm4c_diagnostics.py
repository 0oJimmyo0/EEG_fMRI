"""Execute MM-4C CPU-only diagnostics (Tasks C, D, E) on existing verified ds002725 caches."""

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
from acmmm.qa.mm4b_diagnostics import within_subject_blocked_splits
from acmmm.qa.mm4c_diagnostics import (
    block_aware_ridge_roi_prediction,
    evaluate_functional_correspondence,
    evaluate_functional_observability,
)


ROLES = ("sub-01", "sub-02", "sub-04")


def run_mm4c(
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

    reps_eeg: dict[str, dict[str, np.ndarray]] = {
        "log_band_power": {},
        "Conv_bp_cov": {},
        "CB_pretrained_enc": {},
        "CB_pretrained_proj": {},
        "CB_random_enc": {},
    }
    reps_fmri: dict[str, dict[str, np.ndarray]] = {
        "ROI-450_lag0": {},
        "ROI-450_lag4s": {},
        "SwiFT_pretrained_lag0": {},
        "SwiFT_pretrained_lag4s": {},
        "SwiFT_random_lag0": {},
    }
    refs: dict[str, dict[str, np.ndarray]] = {
        "N1_tech": {},
        "Motor_cursor": {},
        "TrialTiming": {},
        "N1_plus_Motor": {},
    }
    valence: dict[str, np.ndarray] = {}
    arousal: dict[str, np.ndarray] = {}
    affect_2d: dict[str, np.ndarray] = {}

    for role in ROLES:
        p = role.replace("-", "_")
        reps_eeg["log_band_power"][role] = np.asarray(eeg_npz[f"{p}_log_band_power"], dtype=np.float64)
        reps_eeg["Conv_bp_cov"][role] = np.asarray(eeg_npz[f"{p}_log_band_power_plus_covariance"], dtype=np.float64)
        reps_eeg["CB_pretrained_enc"][role] = np.asarray(gpu_npz[f"{p}_cb_pretrained_enc_centered"], dtype=np.float64)
        reps_eeg["CB_pretrained_proj"][role] = np.asarray(gpu_npz[f"{p}_cb_pretrained_proj_centered"], dtype=np.float64)
        reps_eeg["CB_random_enc"][role] = np.asarray(gpu_npz[f"{p}_cb_random_enc_centered"], dtype=np.float64)

        roi_ts = np.asarray(
            np.load(derived_root / role / f"{role}_roi450_private.npz", allow_pickle=False)["roi"],
            dtype=np.float64,
        )
        reps_fmri["ROI-450_lag0"][role] = pool_roi_windows(roi_ts, starts, frame_count=20).astype(np.float64)
        reps_fmri["ROI-450_lag4s"][role] = pool_roi_windows(roi_ts, [k + 2 for k in starts], frame_count=20).astype(np.float64)
        reps_fmri["SwiFT_pretrained_lag0"][role] = np.asarray(gpu_npz[f"{p}_swift_pretrained_lag0"], dtype=np.float64)
        reps_fmri["SwiFT_pretrained_lag4s"][role] = np.asarray(gpu_npz[f"{p}_swift_pretrained_lag4s"], dtype=np.float64)
        reps_fmri["SwiFT_random_lag0"][role] = np.asarray(gpu_npz[f"{p}_swift_random_lag0"], dtype=np.float64)

        ecg = np.asarray(eeg_npz[f"{p}_ecg_nuisance"], dtype=np.float64)
        ft = np.asarray(eeg_npz[f"{p}_feeltrace_nuisance"], dtype=np.float64)
        tt = np.asarray(eeg_npz[f"{p}_trial_timing"], dtype=np.float64)
        par = np.loadtxt(work_root / role / "bold_mc.par", dtype=np.float64)
        mot = np.stack([extract_motion_40s_features(par[k : k + 20]) for k in starts]).astype(np.float64)

        n1 = np.concatenate((mot, ecg), axis=1)
        mcur = ft[:, [2, 3, 6, 7, 10, 11]]
        refs["N1_tech"][role] = n1
        refs["Motor_cursor"][role] = mcur
        refs["TrialTiming"][role] = tt
        refs["N1_plus_Motor"][role] = np.concatenate((n1, mcur), axis=1)

        valence[role] = ft[:, 0]
        arousal[role] = ft[:, 1]
        affect_2d[role] = ft[:, :2]

    # --- Task C: Functional Observability (Valence & Arousal) ---
    task_c = []
    for target_name, target_dict in (("valence", valence), ("arousal", arousal)):
        for group_name, group_dict in (("EEG", reps_eeg), ("fMRI", reps_fmri), ("Ref", refs)):
            for rep_name, x_dict in group_dict.items():
                res = evaluate_functional_observability(x_dict, target_dict, alpha=100.0)
                task_c.append({"target": target_name, "group": group_name, "representation": rep_name, **res})

    # --- Task D: Functionally Grounded Affect Correspondence (mAP & P@5) ---
    task_d = []
    for pair_name, x_d, y_d in (
        ("Conv_bp_cov__ROI-450_lag0", reps_eeg["Conv_bp_cov"], reps_fmri["ROI-450_lag0"]),
        ("Conv_bp_cov__ROI-450_lag4s", reps_eeg["Conv_bp_cov"], reps_fmri["ROI-450_lag4s"]),
        ("CB_pretrained_enc__SwiFT_pretrained_lag0", reps_eeg["CB_pretrained_enc"], reps_fmri["SwiFT_pretrained_lag0"]),
        ("Motor_cursor__ROI-450_lag0", refs["Motor_cursor"], reps_fmri["ROI-450_lag0"]),
        ("TrialTiming__ROI-450_lag0", refs["TrialTiming"], reps_fmri["ROI-450_lag0"]),
    ):
        for n_label, n_dict in (("N0", None), ("N1_tech_y_only", refs["N1_tech"]), ("N1_plus_Motor_y_only", refs["N1_plus_Motor"])):
            if "Motor_cursor__" in pair_name and n_label == "N1_plus_Motor_y_only":
                continue
            res = evaluate_functional_correspondence(x_d, y_d, affect_2d, nuis_y_by_role=n_dict)
            task_d.append({"pair": pair_name, "nuisance": n_label, **res})

    # --- Task E: N1 Incremental EEG Lead Verification (Per-Subject + Block-Aware Ridge) ---
    task_e = []
    splits = within_subject_blocked_splits(44, purge_windows=2)
    for lag_name, y_d in (("lag0", reps_fmri["ROI-450_lag0"]), ("lag4s", reps_fmri["ROI-450_lag4s"])):
        for reg_name, a_nuis, a_eeg in (("uniform_a100", 100.0, 100.0), ("block_aware_10_300", 10.0, 300.0)):
            loso_per_sub, win_per_sub = {}, {}
            for ev in ROLES:
                tr = [r for r in ROLES if r != ev]
                n_tr = np.concatenate([refs["N1_tech"][r] for r in tr], axis=0)
                e_tr = np.concatenate([reps_eeg["Conv_bp_cov"][r] for r in tr], axis=0)
                y_tr = np.concatenate([y_d[r] for r in tr], axis=0)
                n_ev, e_ev, y_ev = refs["N1_tech"][ev], reps_eeg["Conv_bp_cov"][ev], y_d[ev]

                r_nuis = block_aware_ridge_roi_prediction(n_tr, None, y_tr, n_ev, None, y_ev, alpha_nuis=a_nuis, alpha_eeg=1e9)
                r_both = block_aware_ridge_roi_prediction(n_tr, e_tr, y_tr, n_ev, e_ev, y_ev, alpha_nuis=a_nuis, alpha_eeg=a_eeg)
                loso_per_sub[ev] = {
                    "nuis_r": r_nuis["mean_roi_r"],
                    "both_r": r_both["mean_roi_r"],
                    "delta_r": r_both["mean_roi_r"] - r_nuis["mean_roi_r"],
                    "nuis_mse": r_nuis["mean_roi_mse"],
                    "both_mse": r_both["mean_roi_mse"],
                    "delta_mse": r_both["mean_roi_mse"] - r_nuis["mean_roi_mse"],
                }

                wn_list, wb_list = [], []
                for tr_i, _, ev_i in splits:
                    wn = block_aware_ridge_roi_prediction(n_ev[tr_i], None, y_ev[tr_i], n_ev[ev_i], None, y_ev[ev_i], alpha_nuis=a_nuis, alpha_eeg=1e9)
                    wb = block_aware_ridge_roi_prediction(n_ev[tr_i], e_ev[tr_i], y_ev[tr_i], n_ev[ev_i], e_ev[ev_i], y_ev[ev_i], alpha_nuis=a_nuis, alpha_eeg=a_eeg)
                    wn_list.append(wn)
                    wb_list.append(wb)
                win_per_sub[ev] = {
                    "nuis_r": float(np.mean([d["mean_roi_r"] for d in wn_list])),
                    "both_r": float(np.mean([d["mean_roi_r"] for d in wb_list])),
                    "delta_r": float(np.mean([d["mean_roi_r"] for d in wb_list])) - float(np.mean([d["mean_roi_r"] for d in wn_list])),
                    "nuis_mse": float(np.mean([d["mean_roi_mse"] for d in wn_list])),
                    "both_mse": float(np.mean([d["mean_roi_mse"] for d in wb_list])),
                }
            task_e.append({
                "lag": lag_name,
                "reg": reg_name,
                "loso_macro_nuis_r": float(np.mean([loso_per_sub[r]["nuis_r"] for r in ROLES])),
                "loso_macro_both_r": float(np.mean([loso_per_sub[r]["both_r"] for r in ROLES])),
                "loso_macro_delta_r": float(np.mean([loso_per_sub[r]["delta_r"] for r in ROLES])),
                "loso_macro_delta_mse": float(np.mean([loso_per_sub[r]["delta_mse"] for r in ROLES])),
                "within_macro_delta_r": float(np.mean([win_per_sub[r]["delta_r"] for r in ROLES])),
                "loso_per_sub": loso_per_sub,
                "within_per_sub": win_per_sub,
            })

    result = {
        "schema": "acmmm-mm4c-diagnostics-v1",
        "elapsed_seconds": time.perf_counter() - t0,
        "eeg_cache_sha256": hashlib.sha256(eeg_cache_path.read_bytes()).hexdigest(),
        "gpu_cache_sha256": hashlib.sha256(gpu_cache_path.read_bytes()).hexdigest(),
        "task_c_functional_observability": task_c,
        "task_d_affect_correspondence": task_d,
        "task_e_n1_verification": task_e,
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
    res = run_mm4c(
        eeg_cache_path=args.eeg_cache,
        gpu_cache_path=args.gpu_cache,
        derived_root=args.derived_root,
        work_root=args.work_root,
        output_path=args.output,
    )
    print(f"MM4C_DONE: elapsed_s={res['elapsed_seconds']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
