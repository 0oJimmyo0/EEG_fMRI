"""MM-5C-Q: Final task-conditioned correspondence qualification (GRAD-only vs IMGRAD-only)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from acmmm.qa.mm3a_alignment import fit_standardizer, score_directions, transform_standardizer
from acmmm.qa.mm3a_evaluation import random_ranking_mrr_chance, require_disjoint_roles
from acmmm.qa.mm4a_diagnostics import residualize_train_fit
from acmmm.qa.mm5a_token_contract import cbramod_temporal_readout
from acmmm.qa.mm5cr_eval import ALPHA_GRID, ridge_scores_alpha
from acmmm.qa.mm5cr_roi_prep import MM5CR_ROI_CACHE_VERSION
from acmmm.qa.nc0r_preprocessing import sha256_file
from acmmm.qa.run_mm5c_eval import ROLES, _summarize


def select_alpha_inner_loso_clean(
    x_list: list[np.ndarray],
    y_list: list[np.ndarray],
    n_list: list[np.ndarray] | None,
    *,
    alpha_grid: tuple[float, ...] = ALPHA_GRID,
) -> float:
    """Select ridge alpha via inner LOSO with nuisance residualization strictly inside each inner split."""
    n_subs = len(x_list)
    if n_subs < 2:
        raise ValueError("Inner LOSO requires >= 2 training subjects")

    splits: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for i in range(n_subs):
        x_tr = np.concatenate([x_list[j] for j in range(n_subs) if j != i], axis=0)
        y_tr = np.concatenate([y_list[j] for j in range(n_subs) if j != i], axis=0)
        x_va, y_va = x_list[i], y_list[i]
        if n_list is not None:
            n_tr = np.concatenate([n_list[j] for j in range(n_subs) if j != i], axis=0)
            n_va = n_list[i]
            y_tr, y_va = residualize_train_fit(y_tr, n_tr, y_va, n_va, alpha=1.0)
        splits.append((x_tr, y_tr, x_va, y_va))

    best_alpha = alpha_grid[-1]
    best_mrr = -1.0
    for alpha in alpha_grid:
        mrrs = []
        for x_tr, y_tr, x_va, y_va in splits:
            sxy, syx = ridge_scores_alpha(x_tr, y_tr, x_va, y_va, alpha=alpha)
            mrrs.append(float(score_directions(sxy, syx)["bidirectional_mrr"]))
        mean_mrr = float(np.mean(mrrs))
        if mean_mrr > best_mrr + 1e-12 or (abs(mean_mrr - best_mrr) <= 1e-12 and alpha > best_alpha):
            best_mrr = mean_mrr
            best_alpha = alpha
    return best_alpha


def eval_condition_loso(
    x_by_role: dict[str, np.ndarray],
    y_by_role: dict[str, np.ndarray],
    nuis_by_role: dict[str, np.ndarray] | None,
    *,
    alpha_grid: tuple[float, ...] = ALPHA_GRID,
    fixed_alpha: float | None = None,
    save_scores: bool = False,
) -> dict[str, Any]:
    """Evaluate 8-fold LOSO retrieval with inner-CV nuisance residualization and alpha selection."""
    mrr_bi, mrr_xy, mrr_yx, k_gals, ch_mrrs, alphas = [], [], [], [], [], []
    scores_out: dict[str, np.ndarray] = {}

    for ev in ROLES:
        trs = tuple(r for r in ROLES if r != ev)
        require_disjoint_roles(trs, (ev,))
        xtr_l = [np.asarray(x_by_role[t], dtype=np.float64) for t in trs]
        ytr_l = [np.asarray(y_by_role[t], dtype=np.float64) for t in trs]
        ntr_l = [np.asarray(nuis_by_role[t], dtype=np.float64) for t in trs] if nuis_by_role is not None else None

        if fixed_alpha is not None:
            alpha = float(fixed_alpha)
        else:
            alpha = select_alpha_inner_loso_clean(xtr_l, ytr_l, ntr_l, alpha_grid=alpha_grid)
        alphas.append(alpha)

        xtr = np.concatenate(xtr_l, axis=0)
        ytr = np.concatenate(ytr_l, axis=0)
        xev = np.asarray(x_by_role[ev], dtype=np.float64)
        yev = np.asarray(y_by_role[ev], dtype=np.float64)
        if nuis_by_role is not None and ntr_l is not None:
            ntr = np.concatenate(ntr_l, axis=0)
            nev = np.asarray(nuis_by_role[ev], dtype=np.float64)
            ytr, yev = residualize_train_fit(ytr, ntr, yev, nev, alpha=1.0)

        s_xy, s_yx = ridge_scores_alpha(xtr, ytr, xev, yev, alpha=alpha)
        sc = score_directions(s_xy, s_yx)
        mrr_bi.append(float(sc["bidirectional_mrr"]))
        mrr_xy.append(float(sc["query_to_gallery_mrr"]))
        mrr_yx.append(float(sc["gallery_to_query_mrr"]))
        k_ev = int(xev.shape[0])
        k_gals.append(k_ev)
        ch_mrrs.append(random_ranking_mrr_chance(k_ev))
        if save_scores:
            scores_out[f"{ev}__xy"] = s_xy
            scores_out[f"{ev}__yx"] = s_yx

    out: dict[str, Any] = {
        "K_per_subject": k_gals,
        "chance_mrr": float(np.mean(ch_mrrs)),
        "mrr": _summarize(mrr_bi),
        "mrr_xy": _summarize(mrr_xy),
        "mrr_yx": _summarize(mrr_yx),
        "alphas_used": alphas,
    }
    if save_scores:
        out["scores"] = scores_out
    return out


def circular_shift_by_run(
    arr_by_role: dict[str, np.ndarray],
    run_by_role: dict[str, np.ndarray],
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Independently circular-shift each run within each subject by a non-zero offset."""
    shifted: dict[str, np.ndarray] = {}
    for r in ROLES:
        arr = arr_by_role[r]
        rid = run_by_role[r]
        out = arr.copy()
        for run_val in sorted(set(rid.tolist())):
            idx = np.where(rid == run_val)[0]
            if len(idx) >= 2:
                shift = int(rng.integers(1, len(idx)))
                out[idx] = arr[np.roll(idx, shift)]
        shifted[r] = out
    return shifted


def run_circular_shift_null(
    x_by_role: dict[str, np.ndarray],
    y_by_role: dict[str, np.ndarray],
    nuis_by_role: dict[str, np.ndarray] | None,
    run_by_role: dict[str, np.ndarray],
    *,
    n_shifts: int = 99,
    seed: int = 20261216,
    fixed_alpha: float | None = None,
) -> dict[str, Any]:
    """Run within-run circular-shift null with identical preprocessing, residualization, tuning, and scoring."""
    rng = np.random.default_rng(seed)
    null_mrrs = []
    for _ in range(n_shifts):
        y_sh = circular_shift_by_run(y_by_role, run_by_role, rng)
        n_sh = circular_shift_by_run(nuis_by_role, run_by_role, rng) if nuis_by_role is not None else None
        res = eval_condition_loso(x_by_role, y_sh, n_sh, fixed_alpha=fixed_alpha, save_scores=False)
        null_mrrs.append(res["mrr"]["mean"])
    arr = np.asarray(null_mrrs, dtype=np.float64)
    return {
        "n_shifts": n_shifts,
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)),
        "p95": float(np.percentile(arr, 95)),
        "values": [float(v) for v in arr],
    }


def synthetic_ar1_null_calibration_check(
    n_reps: int = 40,
    n_shifts: int = 39,
    rho: float = 0.7,
    seed: int = 999,
) -> dict[str, Any]:
    """Qualify within-run circular-shift null on synthetic AR(1) data matching GRAD structure."""
    rng = np.random.default_rng(seed)

    def _gen_ar1(n_win: int, dim: int) -> np.ndarray:
        out = np.empty((n_win, dim), dtype=np.float64)
        out[0] = rng.standard_normal(dim)
        innov = np.sqrt(1.0 - rho * rho)
        for t in range(1, n_win):
            out[t] = rho * out[t - 1] + innov * rng.standard_normal(dim)
        return out

    rejects = 0
    for _ in range(n_reps):
        x_d, y_d, n_d, r_d = {}, {}, {}, {}
        for role in ROLES:
            r_d[role] = np.concatenate([np.zeros(9, dtype=np.int64), np.ones(9, dtype=np.int64)])
            n_d[role] = np.vstack([_gen_ar1(9, 10), _gen_ar1(9, 10)])
            x_d[role] = np.vstack([_gen_ar1(9, 40), _gen_ar1(9, 40)])
            y_d[role] = np.vstack([_gen_ar1(9, 40), _gen_ar1(9, 40)])
        obs = eval_condition_loso(x_d, y_d, n_d, save_scores=False)["mrr"]["mean"]
        # Use same pipeline in shifts
        null_vals = run_circular_shift_null(
            x_d, y_d, n_d, r_d, n_shifts=n_shifts, seed=int(rng.integers(0, 1_000_000))
        )["values"]
        pval = (1.0 + sum(1 for v in null_vals if v >= obs - 1e-12)) / (n_shifts + 1.0)
        if pval <= 0.05:
            rejects += 1

    fpr = float(rejects) / float(n_reps)
    return {"n_reps": n_reps, "n_shifts": n_shifts, "rho": rho, "rejects": rejects, "fpr": fpr}


def paired_diff_stats(a: list[float], b: list[float]) -> dict[str, Any]:
    diffs = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    sd = float(np.std(diffs, ddof=1))
    return {
        "mean": float(np.mean(diffs)),
        "sd": sd,
        "se": float(sd / np.sqrt(len(diffs))),
        "wins": int(np.sum(diffs > 0.0)),
        "n": int(len(diffs)),
        "per_subject": [float(d) for d in diffs],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/ds006040-mm5bo"),
    )
    parser.add_argument("--skip-synthetic-cal", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    derived = args.data_root / "derived"
    cpu_p = derived / "mm5c_cpu_features_private.npz"
    gpu_p = derived / "mm5c_gpu_native_tokens_private.npz"
    roi_p = derived / "mm5cr_roi_psc_detrended_v1_private.npz"

    cpu_npz = np.load(cpu_p, allow_pickle=False)
    gpu_npz = np.load(gpu_p, allow_pickle=False)
    roi_npz = np.load(roi_p, allow_pickle=False)
    assert str(roi_npz["cache_version"].item()) == MM5CR_ROI_CACHE_VERSION
    assert str(roi_npz["cpu_npz_sha256"].item()) == sha256_file(cpu_p)

    syn_cal = {"skipped": True} if args.skip_synthetic_cal else synthetic_ar1_null_calibration_check(n_reps=40, n_shifts=39)
    print("[MM-5C-Q] Synthetic AR(1) null calibration:", syn_cal, flush=True)

    results: dict[str, Any] = {
        "provenance": {
            "cpu_npz_sha256": sha256_file(cpu_p),
            "gpu_npz_sha256": sha256_file(gpu_p),
            "roi_clean_npz_sha256": sha256_file(roi_p),
        },
        "synthetic_null_calibration": syn_cal,
        "conditions": {},
    }
    score_arrays: dict[str, np.ndarray] = {}

    for cond_name, cond_val in (("GRAD", 0), ("IMGRAD", 1)):
        y_roi, n1_map, run_map = {}, {}, {}
        predictors: dict[str, dict[str, np.ndarray]] = {
            k: {} for k in ("EEG_bp_cov", "CB_pre_enc", "CB_pre_proj", "CB_rand_enc", "N1_tech_25D", "Timing_2D")
        }
        for r in ROLES:
            p = r.replace("-", "_")
            yt = np.asarray(cpu_npz[f"{p}_y_task"], dtype=np.int64)
            mask = yt == cond_val
            rid = np.asarray(cpu_npz[f"{p}_run_id"], dtype=np.int64)[mask]
            wpos = np.asarray(cpu_npz[f"{p}_within_run_pos"], dtype=np.float64)[mask]
            run_map[r] = rid
            y_roi[r] = np.asarray(roi_npz[f"{p}_roi_psc_detrended"], dtype=np.float64)[mask]
            n1 = np.concatenate((cpu_npz[f"{p}_motion_nuisance"], cpu_npz[f"{p}_ecg_nuisance"]), axis=1).astype(np.float64)[mask]
            n1_map[r] = n1
            predictors["EEG_bp_cov"][r] = np.asarray(cpu_npz[f"{p}_log_band_power_plus_covariance"], dtype=np.float64)[mask]
            predictors["CB_pre_enc"][r] = cbramod_temporal_readout(gpu_npz[f"{p}_cb_pretrained_enc_tokens"][mask], "global_avg")
            predictors["CB_pre_proj"][r] = cbramod_temporal_readout(gpu_npz[f"{p}_cb_pretrained_proj_tokens"][mask], "global_avg")
            predictors["CB_rand_enc"][r] = cbramod_temporal_readout(gpu_npz[f"{p}_cb_random_enc_tokens"][mask], "global_avg")
            predictors["N1_tech_25D"][r] = n1
            predictors["Timing_2D"][r] = np.column_stack([rid.astype(np.float64), wpos])

        cond_res: dict[str, Any] = {"models": {}, "paired_diffs": {}, "circular_shift_null": {}}
        for nuis_lbl, nd in (("N0", None), ("N1_y_only", n1_map)):
            cond_res["models"][nuis_lbl] = {}
            for pname, pmap in predictors.items():
                res = eval_condition_loso(pmap, y_roi, nd, save_scores=True)
                sc_dict = res.pop("scores")
                for sk_s, arr_s in sc_dict.items():
                    score_arrays[f"{cond_name}__{nuis_lbl}__{pname}__{sk_s}"] = arr_s
                cond_res["models"][nuis_lbl][pname] = res
                print(
                    f"[MM-5C-Q] {cond_name:6s} {nuis_lbl:9s} {pname:12s}: "
                    f"MRR={res['mrr']['mean']:.4f} (xy={res['mrr_xy']['mean']:.4f}, yx={res['mrr_yx']['mean']:.4f}, ch={res['chance_mrr']:.4f})",
                    flush=True,
                )

            # Paired diffs vs CB_pre_enc
            cb_mrrs = cond_res["models"][nuis_lbl]["CB_pre_enc"]["mrr"]["per_subject"]
            cond_res["paired_diffs"][nuis_lbl] = {
                f"CB_pre_enc_minus_{comp}": paired_diff_stats(cb_mrrs, cond_res["models"][nuis_lbl][comp]["mrr"]["per_subject"])
                for comp in ("EEG_bp_cov", "CB_rand_enc", "N1_tech_25D", "Timing_2D")
            }

            # Descriptive within-run circular-shift null for CB_pre_enc and EEG_bp_cov (99 shifts each)
            cond_res["circular_shift_null"][nuis_lbl] = {}
            for pname in ("CB_pre_enc", "EEG_bp_cov"):
                null_r = run_circular_shift_null(predictors[pname], y_roi, nd, run_map, n_shifts=99, seed=20261216)
                obs_m = cond_res["models"][nuis_lbl][pname]["mrr"]["mean"]
                pval = (1.0 + sum(1 for v in null_r["values"] if v >= obs_m - 1e-12)) / (99.0 + 1.0)
                null_r["add_one_p"] = float(pval)
                null_r.pop("values")
                cond_res["circular_shift_null"][nuis_lbl][pname] = null_r

        results["conditions"][cond_name] = cond_res

    results["elapsed_sec"] = float(time.perf_counter() - t0)
    (derived / "mm5cq_results_private.json").write_text(json.dumps(results, indent=2))
    np.savez(derived / "mm5cq_scores_private.npz", **score_arrays)
    print(f"[MM-5C-Q] Complete in {results['elapsed_sec']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
