"""Execute MM-5C expanded active-task diagnostics (Experiments C1-C4) on ds006040 (N=8)."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from acmmm.qa.mm3a_alignment import fit_standardizer, ridge_scores, score_directions, transform_standardizer
from acmmm.qa.mm3a_evaluation import random_ranking_mrr_chance, require_disjoint_roles
from acmmm.qa.mm4a_diagnostics import _safe_rrr4_scores, residualize_train_fit
from acmmm.qa.mm4b_diagnostics import fit_apply_train_pca
from acmmm.qa.mm4c_diagnostics import multi_positive_map_and_pk
from acmmm.qa.mm5a_token_contract import cbramod_temporal_readout, swift_temporal_readout


ROLES = ("sub-001", "sub-002", "sub-004", "sub-005", "sub-006", "sub-007", "sub-008", "sub-009")


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    accs = [float(np.mean(yp[yt == c] == c)) for c in (0, 1) if np.any(yt == c)]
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


def uniform_random_task_map_p5(n_gallery: int = 36, n_pos: int = 18, k_top: int = 5, n_draws: int = 500, seed: int = 20261215) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    rel = np.zeros((n_gallery, n_gallery), dtype=bool)
    rel[:n_pos, :n_pos] = True
    rel[n_pos:, n_pos:] = True
    maps, p5s = [], []
    for _ in range(n_draws):
        scores = rng.standard_normal((n_gallery, n_gallery))
        m, p = multi_positive_map_and_pk(scores, rel, k_top=k_top)
        maps.append(m)
        p5s.append(p)
    return {"chance_task_map": float(np.mean(maps)), "chance_task_p5": float(np.mean(p5s))}


def _summarize(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "sem": float(np.std(arr, ddof=1) / np.sqrt(arr.size)) if arr.size > 1 else 0.0,
        "per_subject": [float(v) for v in arr],
    }


def _eval_c1_cls(
    x_by_role: dict[str, np.ndarray],
    y_by_role: dict[str, np.ndarray],
    run_by_role: dict[str, np.ndarray],
    *,
    pca_dim: int | None = None,
) -> dict[str, Any]:
    # P1: Complete-run-disjoint within-participant (run-1 {0,2} vs run-2 {1,3})
    p1_vals = []
    for r in ROLES:
        rid = run_by_role[r]
        m0 = np.isin(rid, (0, 2))
        m1 = np.isin(rid, (1, 3))
        sub_baccs = []
        for tr_m, ev_m in ((m0, m1), (m1, m0)):
            xtr, xev = x_by_role[r][tr_m], x_by_role[r][ev_m]
            if pca_dim is not None:
                xtr, xev = fit_apply_train_pca(xtr, xev, pca_dim)
            sub_baccs.append(ridge_binary_bacc(xtr, y_by_role[r][tr_m], xev, y_by_role[r][ev_m]))
        p1_vals.append(float(np.mean(sub_baccs)))

    # P2: Participant-disjoint 8-fold LOSO
    p2_vals = []
    for ev in ROLES:
        trs = tuple(r for r in ROLES if r != ev)
        require_disjoint_roles(trs, (ev,))
        xtr = np.concatenate([x_by_role[t] for t in trs], axis=0)
        ytr = np.concatenate([y_by_role[t] for t in trs], axis=0)
        xev, yev = x_by_role[ev], y_by_role[ev]
        if pca_dim is not None:
            xtr, xev = fit_apply_train_pca(xtr, xev, pca_dim)
        p2_vals.append(ridge_binary_bacc(xtr, ytr, xev, yev))

    return {"p1_run_disjoint": _summarize(p1_vals), "p2_loso": _summarize(p2_vals)}


def _eval_retrieval_subset(
    x_by_role: dict[str, np.ndarray],
    y_by_role: dict[str, np.ndarray],
    task_by_role: dict[str, np.ndarray],
    *,
    train_roles_by_ev: dict[str, tuple[str, ...]],
    nuis_by_role: dict[str, np.ndarray] | None = None,
    pca_dim: int | None = None,
    method: str = "ridge",
    subset_cond: int | None = None,
) -> dict[str, Any]:
    scorer = ridge_scores if method == "ridge" else _safe_rrr4_scores
    mrrs, maps, p5s, k_gals, ch_mrrs = [], [], [], [], []
    for ev in ROLES:
        trs = train_roles_by_ev[ev]
        require_disjoint_roles(trs, (ev,))
        xtr_l, ytr_l, ntr_l = [], [], []
        for t in trs:
            mt = np.ones(x_by_role[t].shape[0], dtype=bool) if subset_cond is None else (task_by_role[t] == subset_cond)
            xtr_l.append(np.asarray(x_by_role[t][mt], dtype=np.float64))
            ytr_l.append(np.asarray(y_by_role[t][mt], dtype=np.float64))
            if nuis_by_role is not None:
                ntr_l.append(np.asarray(nuis_by_role[t][mt], dtype=np.float64))
        xtr, ytr = np.concatenate(xtr_l, axis=0), np.concatenate(ytr_l, axis=0)

        mev = np.ones(x_by_role[ev].shape[0], dtype=bool) if subset_cond is None else (task_by_role[ev] == subset_cond)
        xev, yev = np.asarray(x_by_role[ev][mev], dtype=np.float64), np.asarray(y_by_role[ev][mev], dtype=np.float64)

        if nuis_by_role is not None:
            ntr = np.concatenate(ntr_l, axis=0)
            nev = np.asarray(nuis_by_role[ev][mev], dtype=np.float64)
            ytr, yev = residualize_train_fit(ytr, ntr, yev, nev, alpha=1.0)
        if pca_dim is not None:
            xtr, xev = fit_apply_train_pca(xtr, xev, pca_dim)
            ytr, yev = fit_apply_train_pca(ytr, yev, pca_dim)
        s_xy, s_yx = scorer(xtr, ytr, xev, yev)
        mrrs.append(float(score_directions(s_xy, s_yx)["bidirectional_mrr"]))
        k_ev = int(xev.shape[0])
        k_gals.append(k_ev)
        ch_mrrs.append(random_ranking_mrr_chance(k_ev))
        if subset_cond is None:
            rel = task_by_role[ev][:, None] == task_by_role[ev][None, :]
            m1, p1 = multi_positive_map_and_pk(s_xy, rel, k_top=5)
            m2, p2 = multi_positive_map_and_pk(s_yx, rel.T, k_top=5)
            maps.append(0.5 * (m1 + m2))
            p5s.append(0.5 * (p1 + p2))
    out: dict[str, Any] = {
        "K_per_subject": k_gals,
        "chance_mrr": float(np.mean(ch_mrrs)),
        "mrr": _summarize(mrrs),
    }
    if subset_cond is None:
        out["task_map"] = _summarize(maps)
        out["task_p5"] = _summarize(p5s)
    return out


def _eval_roi_prediction(
    eeg_by_role: dict[str, np.ndarray],
    n1_by_role: dict[str, np.ndarray],
    roi_by_role: dict[str, np.ndarray],
    *,
    alpha: float = 100.0,
) -> dict[str, Any]:
    res: dict[str, list[float]] = {k: [] for k in ("n1_r", "eeg_r", "both_r", "n1_mse", "eeg_mse", "both_mse", "delta_r", "delta_mse")}
    for ev in ROLES:
        trs = tuple(r for r in ROLES if r != ev)
        require_disjoint_roles(trs, (ev,))
        ytr = np.concatenate([roi_by_role[t] for t in trs], axis=0)
        yev = roi_by_role[ev]
        sy = fit_standardizer(ytr)
        yt, ye = transform_standardizer(ytr, sy), transform_standardizer(yev, sy)

        metrics_fold = {}
        for tag, xtr_raw, xev_raw in (
            ("n1", np.concatenate([n1_by_role[t] for t in trs], axis=0), n1_by_role[ev]),
            ("eeg", np.concatenate([eeg_by_role[t] for t in trs], axis=0), eeg_by_role[ev]),
            (
                "both",
                np.concatenate([np.concatenate((n1_by_role[t], eeg_by_role[t]), axis=1) for t in trs], axis=0),
                np.concatenate((n1_by_role[ev], eeg_by_role[ev]), axis=1),
            ),
        ):
            sx = fit_standardizer(xtr_raw)
            xt, xe = transform_standardizer(xtr_raw, sx), transform_standardizer(xev_raw, sx)
            w = np.linalg.solve(xt.T @ xt + float(alpha) * np.eye(xt.shape[1]), xt.T @ yt)
            pred = xe @ w
            mse = float(np.mean((pred - ye) ** 2))
            rs = []
            for j in range(ye.shape[1]):
                sp, se = np.std(pred[:, j]), np.std(ye[:, j])
                rs.append(float(np.corrcoef(pred[:, j], ye[:, j])[0, 1]) if sp > 1e-12 and se > 1e-12 else 0.0)
            metrics_fold[tag] = (float(np.mean(rs)), mse)
            res[f"{tag}_r"].append(metrics_fold[tag][0])
            res[f"{tag}_mse"].append(metrics_fold[tag][1])
        res["delta_r"].append(metrics_fold["both"][0] - metrics_fold["n1"][0])
        res["delta_mse"].append(metrics_fold["both"][1] - metrics_fold["n1"][1])
    return {k: _summarize(v) for k, v in res.items()}


def run_mm5c_eval(*, cpu_cache_path: Path, gpu_cache_path: Path, output_path: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    cpu_npz = np.load(cpu_cache_path, allow_pickle=False)
    gpu_npz = np.load(gpu_cache_path, allow_pickle=False)

    y_task, run_id, n1_tech = {}, {}, {}
    eeg_reps: dict[str, tuple[dict[str, np.ndarray], int | None]] = {
        k: ({}, 16 if "bins16" in k else None)
        for k in (
            "Motion_18D", "ECG_7D", "N1_tech_25D", "RunOrder_1D", "WithinRunPos_1D",
            "EEG_log_bp", "EEG_bp_cov",
            "CB_pre_enc_global", "CB_pre_enc_bins16", "CB_pre_enc_hrf", "CB_pre_enc_hamming",
            "CB_pre_proj_global", "CB_rand_enc_global", "CB_rand_enc_bins16",
        )
    }
    fmri_reps: dict[str, tuple[dict[str, np.ndarray], int | None]] = {
        k: ({}, 16 if "bins16" in k else None)
        for k in (
            "ROI_common",
            "SwiFT_pre_global", "SwiFT_pre_bins16", "SwiFT_pre_hrf", "SwiFT_pre_hamming",
            "SwiFT_rand_global", "SwiFT_rand_bins16",
        )
    }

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
        eeg_reps["RunOrder_1D"][0][r] = np.asarray(cpu_npz[f"{p}_run_order"], dtype=np.float64)[:, None]
        eeg_reps["WithinRunPos_1D"][0][r] = np.asarray(cpu_npz[f"{p}_within_run_pos"], dtype=np.float64)[:, None]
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
        eeg_reps["CB_rand_enc_bins16"][0][r] = cbramod_temporal_readout(cb_rand_enc, "ordered_bins")

        fmri_reps["ROI_common"][0][r] = np.asarray(cpu_npz[f"{p}_roi_common_lag0"], dtype=np.float64)
        sw_pre = gpu_npz[f"{p}_swift_pretrained_tokens"]
        sw_rand = gpu_npz[f"{p}_swift_random_tokens"]
        fmri_reps["SwiFT_pre_global"][0][r] = swift_temporal_readout(sw_pre, "global_avg", tr_s=2.0)
        fmri_reps["SwiFT_pre_bins16"][0][r] = swift_temporal_readout(sw_pre, "ordered_bins", tr_s=2.0)
        fmri_reps["SwiFT_pre_hrf"][0][r] = swift_temporal_readout(sw_pre, "hrf_or_task_weighted", tr_s=2.0)
        fmri_reps["SwiFT_pre_hamming"][0][r] = swift_temporal_readout(sw_pre, "hamming_control", tr_s=2.0)
        fmri_reps["SwiFT_rand_global"][0][r] = swift_temporal_readout(sw_rand, "global_avg", tr_s=2.0)
        fmri_reps["SwiFT_rand_bins16"][0][r] = swift_temporal_readout(sw_rand, "ordered_bins", tr_s=2.0)

    c1_rows = [
        {"representation": name, **_eval_c1_cls(d, y_task, run_id, pca_dim=pdim)}
        for name, (d, pdim) in {**eeg_reps, **fmri_reps}.items()
    ]

    full_loso_map = {ev: tuple(r for r in ROLES if r != ev) for ev in ROLES}
    pairs = (
        ("N1_tech_25D__ROI_common", "N1_tech_25D", "ROI_common"),
        ("EEG_bp_cov__ROI_common", "EEG_bp_cov", "ROI_common"),
        ("EEG_bp_cov__SwiFT_pre_global", "EEG_bp_cov", "SwiFT_pre_global"),
        ("CB_pre_enc_global__ROI_common", "CB_pre_enc_global", "ROI_common"),
        ("CB_pre_enc_global__SwiFT_pre_global", "CB_pre_enc_global", "SwiFT_pre_global"),
        ("CB_pre_proj_global__SwiFT_pre_global", "CB_pre_proj_global", "SwiFT_pre_global"),
        ("CB_rand_enc_global__SwiFT_rand_global", "CB_rand_enc_global", "SwiFT_rand_global"),
        ("CB_pre_enc_bins16__SwiFT_pre_bins16", "CB_pre_enc_bins16", "SwiFT_pre_bins16"),
        ("CB_rand_enc_bins16__SwiFT_rand_bins16", "CB_rand_enc_bins16", "SwiFT_rand_bins16"),
        ("CB_pre_enc_hrf__SwiFT_pre_hrf", "CB_pre_enc_hrf", "SwiFT_pre_hrf"),
        ("CB_pre_enc_hamming__SwiFT_pre_hamming", "CB_pre_enc_hamming", "SwiFT_pre_hamming"),
    )
    c2_c3_rows = []
    for pname, en, fn in pairs:
        xd, xp = eeg_reps[en]
        yd, yp = fmri_reps[fn]
        pdim = xp if xp is not None else yp
        methods = ("ridge", "rrr4") if pname in ("EEG_bp_cov__ROI_common", "CB_pre_enc_global__SwiFT_pre_global", "CB_pre_enc_global__ROI_common") else ("ridge",)
        nuis_modes = (("N0", None),) if pname.startswith("N1_tech") else (("N0", None), ("N1_y_only", n1_tech))
        for mth in methods:
            for n_lbl, nd in nuis_modes:
                for cond_lbl, cond in (("pooled_36", None), ("GRAD_only_18", 0), ("IMGRAD_only_18", 1)):
                    res = _eval_retrieval_subset(xd, yd, y_task, train_roles_by_ev=full_loso_map, nuis_by_role=nd, pca_dim=pdim, method=mth, subset_cond=cond)
                    c2_c3_rows.append({"pair": pname, "method": mth, "nuisance": n_lbl, "eval_set": cond_lbl, **res})

    c2_roi_pred = _eval_roi_prediction(eeg_reps["EEG_bp_cov"][0], n1_tech, fmri_reps["ROI_common"][0])

    # C4: Nested paired-calibration-budget curves (B in {1, 2, 4, 7}, 2 cyclic orders for B < 7)
    c4_rows = []
    c4_pairs = (
        ("EEG_bp_cov__ROI_common", "EEG_bp_cov", "ROI_common"),
        ("CB_pre_enc_global__ROI_common", "CB_pre_enc_global", "ROI_common"),
        ("CB_pre_enc_global__SwiFT_pre_global", "CB_pre_enc_global", "SwiFT_pre_global"),
        ("CB_rand_enc_global__SwiFT_rand_global", "CB_rand_enc_global", "SwiFT_rand_global"),
    )
    for pname, en, fn in c4_pairs:
        xd, _ = eeg_reps[en]
        yd, _ = fmri_reps[fn]
        for n_lbl, nd in (("N0", None), ("N1_y_only", n1_tech)):
            for b in (1, 2, 4, 7):
                orders = (0,) if b == 7 else (0, 1)
                order_mrrs_p, order_mrrs_g, order_mrrs_i = [], [], []
                for ord_idx in orders:
                    tr_map = {}
                    for idx_ev, ev in enumerate(ROLES):
                        others = [r for r in ROLES if r != ev]
                        rotated = others[ord_idx:] + others[:ord_idx]
                        tr_map[ev] = tuple(rotated[:b])
                    rp = _eval_retrieval_subset(xd, yd, y_task, train_roles_by_ev=tr_map, nuis_by_role=nd, subset_cond=None)
                    rg = _eval_retrieval_subset(xd, yd, y_task, train_roles_by_ev=tr_map, nuis_by_role=nd, subset_cond=0)
                    ri = _eval_retrieval_subset(xd, yd, y_task, train_roles_by_ev=tr_map, nuis_by_role=nd, subset_cond=1)
                    order_mrrs_p.append(rp["mrr"]["mean"])
                    order_mrrs_g.append(rg["mrr"]["mean"])
                    order_mrrs_i.append(ri["mrr"]["mean"])
                c4_rows.append({
                    "pair": pname,
                    "nuisance": n_lbl,
                    "budget_subjects": b,
                    "train_pairs_pooled": b * 36,
                    "pooled_36_mrr_mean": float(np.mean(order_mrrs_p)),
                    "pooled_36_mrr_orders": order_mrrs_p,
                    "grad_18_mrr_mean": float(np.mean(order_mrrs_g)),
                    "imgrad_18_mrr_mean": float(np.mean(order_mrrs_i)),
                })

    # Full-pipeline pure-noise + real-N1 null audit
    rng = np.random.default_rng(20261215)
    noise_x = {r: rng.standard_normal((y_task[r].shape[0], 200)) for r in ROLES}
    noise_y = {r: rng.standard_normal((y_task[r].shape[0], 288)) for r in ROLES}
    null_audit = {
        "y_only_pooled_36": _eval_retrieval_subset(noise_x, noise_y, y_task, train_roles_by_ev=full_loso_map, nuis_by_role=n1_tech, subset_cond=None)["mrr"]["mean"],
        "y_only_grad_18": _eval_retrieval_subset(noise_x, noise_y, y_task, train_roles_by_ev=full_loso_map, nuis_by_role=n1_tech, subset_cond=0)["mrr"]["mean"],
    }

    result = {
        "schema": "acmmm-mm5c-eval-v1",
        "elapsed_seconds": time.perf_counter() - t0,
        "cpu_cache_sha256": hashlib.sha256(cpu_cache_path.read_bytes()).hexdigest(),
        "gpu_cache_sha256": hashlib.sha256(gpu_cache_path.read_bytes()).hexdigest(),
        "common_roi_count": int(np.sum(cpu_npz["common_roi_mask"])),
        "uniform_random_task_ref_36": uniform_random_task_map_p5(),
        "null_audit": null_audit,
        "c1_task_classification": c1_rows,
        "c2_c3_cross_modal_retrieval": c2_c3_rows,
        "c2_continuous_roi_prediction": c2_roi_pred,
        "c4_calibration_budgets": c4_rows,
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
    res = run_mm5c_eval(cpu_cache_path=args.cpu_cache, gpu_cache_path=args.gpu_cache, output_path=args.output)
    print(f"MM5C_EVAL_DONE: elapsed_s={res['elapsed_seconds']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
