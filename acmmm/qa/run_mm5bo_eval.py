"""Execute MM-5B-O technical pilot evaluation on ds006040 (Tasks F, G, H)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from acmmm.qa.mm3a_alignment import fit_standardizer, ridge_scores, score_directions, transform_standardizer
from acmmm.qa.mm3a_evaluation import random_ranking_mrr_chance, require_disjoint_roles
from acmmm.qa.mm4a_diagnostics import _safe_rrr4_scores, residualize_train_fit
from acmmm.qa.mm4b_diagnostics import fit_apply_train_pca
from acmmm.qa.mm4c_diagnostics import multi_positive_map_and_pk
from acmmm.qa.mm5a_token_contract import cbramod_temporal_readout, swift_temporal_readout


ROLES = ("sub-001", "sub-002")


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    accs = []
    for c in (0, 1):
        m = yt == c
        if np.any(m):
            accs.append(float(np.mean(yp[m] == c)))
    return float(np.mean(accs))


def ridge_binary_bacc(
    train_x: np.ndarray,
    train_y: np.ndarray,
    eval_x: np.ndarray,
    eval_y: np.ndarray,
    *,
    alpha: float = 100.0,
) -> float:
    sx = fit_standardizer(train_x)
    xt = transform_standardizer(train_x, sx)
    xe = transform_standardizer(eval_x, sx)
    yt = np.asarray(train_y, dtype=np.float64) * 2.0 - 1.0
    w = np.linalg.solve(xt.T @ xt + float(alpha) * np.eye(xt.shape[1]), xt.T @ yt)
    preds = ((xe @ w) >= 0.0).astype(np.int64)
    return balanced_accuracy(eval_y, preds)


def _eval_cls(
    x_by_role: dict[str, np.ndarray],
    y_by_role: dict[str, np.ndarray],
    run_by_role: dict[str, np.ndarray],
    *,
    pca_dim: int | None = None,
) -> dict[str, float]:
    # 1) Run-disjoint within-subject (pair0 = runs {0,2} vs pair1 = runs {1,3})
    w_baccs = []
    for r in ROLES:
        rid = run_by_role[r]
        m0 = np.isin(rid, (0, 2))
        m1 = np.isin(rid, (1, 3))
        for tr_m, ev_m in ((m0, m1), (m1, m0)):
            xtr, xev = x_by_role[r][tr_m], x_by_role[r][ev_m]
            if pca_dim is not None:
                xtr, xev = fit_apply_train_pca(xtr, xev, pca_dim)
            w_baccs.append(ridge_binary_bacc(xtr, y_by_role[r][tr_m], xev, y_by_role[r][ev_m]))
    # 2) Participant-disjoint LOSO
    l_baccs = []
    for ev in ROLES:
        tr = [r for r in ROLES if r != ev][0]
        require_disjoint_roles((tr,), (ev,))
        xtr, xev = x_by_role[tr], x_by_role[ev]
        if pca_dim is not None:
            xtr, xev = fit_apply_train_pca(xtr, xev, pca_dim)
        l_baccs.append(ridge_binary_bacc(xtr, y_by_role[tr], xev, y_by_role[ev]))
    return {"within_run_disjoint_bacc": float(np.mean(w_baccs)), "loso_bacc": float(np.mean(l_baccs))}


def _eval_retrieval(
    x_by_role: dict[str, np.ndarray],
    y_by_role: dict[str, np.ndarray],
    run_by_role: dict[str, np.ndarray],
    task_by_role: dict[str, np.ndarray],
    *,
    nuis_by_role: dict[str, np.ndarray] | None = None,
    pca_dim: int | None = None,
    method: str = "ridge",
    subset_cond: int | None = None,
) -> dict[str, float]:
    scorer = ridge_scores if method == "ridge" else _safe_rrr4_scores
    mrrs, maps, p5s = [], [], []
    for ev in ROLES:
        tr = [r for r in ROLES if r != ev][0]
        require_disjoint_roles((tr,), (ev,))
        mtr = np.ones(x_by_role[tr].shape[0], dtype=bool) if subset_cond is None else (task_by_role[tr] == subset_cond)
        mev = np.ones(x_by_role[ev].shape[0], dtype=bool) if subset_cond is None else (task_by_role[ev] == subset_cond)
        xtr, ytr = np.asarray(x_by_role[tr][mtr], dtype=np.float64), np.asarray(y_by_role[tr][mtr], dtype=np.float64)
        xev, yev = np.asarray(x_by_role[ev][mev], dtype=np.float64), np.asarray(y_by_role[ev][mev], dtype=np.float64)
        if nuis_by_role is not None:
            ntr, nev = np.asarray(nuis_by_role[tr][mtr], dtype=np.float64), np.asarray(nuis_by_role[ev][mev], dtype=np.float64)
            ytr, yev = residualize_train_fit(ytr, ntr, yev, nev, alpha=1.0)
        if pca_dim is not None:
            xtr, xev = fit_apply_train_pca(xtr, xev, pca_dim)
            ytr, yev = fit_apply_train_pca(ytr, yev, pca_dim)
        s_xy, s_yx = scorer(xtr, ytr, xev, yev)
        mrrs.append(float(score_directions(s_xy, s_yx)["bidirectional_mrr"]))
        if subset_cond is None:
            rel = task_by_role[ev][:, None] == task_by_role[ev][None, :]
            m1, p1 = multi_positive_map_and_pk(s_xy, rel, k_top=5)
            m2, p2 = multi_positive_map_and_pk(s_yx, rel.T, k_top=5)
            maps.append(0.5 * (m1 + m2))
            p5s.append(0.5 * (p1 + p2))
    k_gal = 36 if subset_cond is None else 18
    out = {
        "K": k_gal,
        "chance_mrr": random_ranking_mrr_chance(k_gal),
        "loso_macro_mrr": float(np.mean(mrrs)),
    }
    if subset_cond is None:
        out["loso_task_map"] = float(np.mean(maps))
        out["loso_task_p5"] = float(np.mean(p5s))
    return out


def run_mm5bo_eval(
    *,
    cpu_cache_path: Path,
    gpu_cache_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cpu_npz = np.load(cpu_cache_path, allow_pickle=False)
    gpu_npz = np.load(gpu_cache_path, allow_pickle=False)

    y_task, run_id, n1_tech, pos_ctrl = {}, {}, {}, {}
    eeg_reps: dict[str, tuple[dict[str, np.ndarray], int | None]] = {}
    fmri_reps: dict[str, tuple[dict[str, np.ndarray], int | None]] = {}

    for name in (
        "Motion_18D", "ECG_7D", "N1_tech_25D", "WithinRunPos_1D",
        "EEG_log_bp", "EEG_bp_cov",
        "CB_pre_enc_global", "CB_pre_enc_bins16", "CB_pre_enc_hrf", "CB_pre_enc_hamming",
        "CB_pre_proj_global", "CB_rand_enc_global",
    ):
        eeg_reps[name] = ({}, 16 if "bins16" in name else None)
    for name in (
        "ROI_common_449",
        "SwiFT_pre_global", "SwiFT_pre_bins16", "SwiFT_pre_hrf", "SwiFT_pre_hamming",
        "SwiFT_rand_global",
    ):
        fmri_reps[name] = ({}, 16 if "bins16" in name else None)

    for r in ROLES:
        p = r.replace("-", "_")
        y_task[r] = np.asarray(cpu_npz[f"{p}_y_task"], dtype=np.int64)
        run_id[r] = np.asarray(cpu_npz[f"{p}_run_id"], dtype=np.int64)
        mot = np.asarray(cpu_npz[f"{p}_motion_nuisance"], dtype=np.float64)
        ecg = np.asarray(cpu_npz[f"{p}_ecg_nuisance"], dtype=np.float64)
        n1_tech[r] = np.concatenate((mot, ecg), axis=1)

        eeg_reps["Motion_18D"][0][r] = mot
        eeg_reps["ECG_7D"][0][r] = ecg
        eeg_reps["N1_tech_25D"][0][r] = n1_tech[r]
        eeg_reps["WithinRunPos_1D"][0][r] = np.tile(np.arange(9, dtype=np.float64)[:, None], (4, 1))
        eeg_reps["EEG_log_bp"][0][r] = np.asarray(cpu_npz[f"{p}_log_band_power"], dtype=np.float64)
        eeg_reps["EEG_bp_cov"][0][r] = np.asarray(cpu_npz[f"{p}_log_band_power_plus_covariance"], dtype=np.float64)

        cb_pre_enc = gpu_npz[f"{p}_cb_pretrained_enc_tokens"]
        cb_pre_proj = gpu_npz[f"{p}_cb_pretrained_proj_tokens"]
        cb_rand_enc = gpu_npz[f"{p}_cb_random_enc_tokens"]
        eeg_reps["CB_pre_enc_global"][0][r] = cbramod_temporal_readout(cb_pre_enc, "global_avg")
        eeg_reps["CB_pre_enc_bins16"][0][r] = cbramod_temporal_readout(cb_pre_enc, "ordered_bins")
        eeg_reps["CB_pre_enc_hrf"][0][r] = cbramod_temporal_readout(cb_pre_enc, "hrf_or_task_weighted")
        eeg_reps["CB_pre_enc_hamming"][0][r] = cbramod_temporal_readout(cb_pre_enc, "hamming_control")
        eeg_reps["CB_pre_proj_global"][0][r] = cbramod_temporal_readout(cb_pre_proj, "global_avg")
        eeg_reps["CB_rand_enc_global"][0][r] = cbramod_temporal_readout(cb_rand_enc, "global_avg")

        fmri_reps["ROI_common_449"][0][r] = np.asarray(cpu_npz[f"{p}_roi_common_lag0"], dtype=np.float64)
        sw_pre = gpu_npz[f"{p}_swift_pretrained_tokens"]
        sw_rand = gpu_npz[f"{p}_swift_random_tokens"]
        fmri_reps["SwiFT_pre_global"][0][r] = swift_temporal_readout(sw_pre, "global_avg", tr_s=2.0)
        fmri_reps["SwiFT_pre_bins16"][0][r] = swift_temporal_readout(sw_pre, "ordered_bins", tr_s=2.0)
        fmri_reps["SwiFT_pre_hrf"][0][r] = swift_temporal_readout(sw_pre, "hrf_or_task_weighted", tr_s=2.0)
        fmri_reps["SwiFT_pre_hamming"][0][r] = swift_temporal_readout(sw_pre, "hamming_control", tr_s=2.0)
        fmri_reps["SwiFT_rand_global"][0][r] = swift_temporal_readout(sw_rand, "global_avg", tr_s=2.0)

    # 1. Task G: GRAD vs IMGRAD classification (balanced accuracy)
    cls_rows = []
    for name, (d, pdim) in {**eeg_reps, **fmri_reps}.items():
        cls_rows.append({"representation": name, **_eval_cls(d, y_task, run_id, pca_dim=pdim)})

    # 2. Cross-modal correspondence (pooled K=36 + within-condition K=18, N0 & N1 y_only)
    ret_rows = []
    pairs = (
        ("EEG_bp_cov__ROI_common", "EEG_bp_cov", "ROI_common_449"),
        ("EEG_bp_cov__SwiFT_pre_global", "EEG_bp_cov", "SwiFT_pre_global"),
        ("CB_pre_enc_global__ROI_common", "CB_pre_enc_global", "ROI_common_449"),
        ("CB_pre_enc_global__SwiFT_pre_global", "CB_pre_enc_global", "SwiFT_pre_global"),
        ("CB_pre_proj_global__SwiFT_pre_global", "CB_pre_proj_global", "SwiFT_pre_global"),
        ("CB_rand_enc_global__SwiFT_rand_global", "CB_rand_enc_global", "SwiFT_rand_global"),
        ("CB_pre_enc_bins16__SwiFT_pre_bins16", "CB_pre_enc_bins16", "SwiFT_pre_bins16"),
        ("CB_pre_enc_hrf__SwiFT_pre_hrf", "CB_pre_enc_hrf", "SwiFT_pre_hrf"),
        ("CB_pre_enc_hamming__SwiFT_pre_hamming", "CB_pre_enc_hamming", "SwiFT_pre_hamming"),
    )
    for pname, en, fn in pairs:
        xd, xp = eeg_reps[en]
        yd, yp = fmri_reps[fn]
        pdim = xp if xp is not None else yp
        for n_lbl, nd in (("N0", None), ("N1_y_only", n1_tech)):
            for cond_lbl, cond in (("pooled_36", None), ("GRAD_only_18", 0), ("IMGRAD_only_18", 1)):
                res = _eval_retrieval(xd, yd, run_id, y_task, nuis_by_role=nd, pca_dim=pdim, method="ridge", subset_cond=cond)
                ret_rows.append({"pair": pname, "nuisance": n_lbl, "eval_set": cond_lbl, **res})

    result = {
        "schema": "acmmm-mm5bo-eval-v1",
        "elapsed_seconds": time.perf_counter() - t0,
        "cpu_cache_sha256": hashlib.sha256(cpu_cache_path.read_bytes()).hexdigest(),
        "gpu_cache_sha256": hashlib.sha256(gpu_cache_path.read_bytes()).hexdigest(),
        "task_classification": cls_rows,
        "cross_modal_retrieval": ret_rows,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-cache", required=True, type=Path)
    parser.add_argument("--gpu-cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    res = run_mm5bo_eval(cpu_cache_path=args.cpu_cache, gpu_cache_path=args.gpu_cache, output_path=args.output)
    print(f"MM5BO_EVAL_DONE: elapsed_s={res['elapsed_seconds']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
