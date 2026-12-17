"""MM-5D-P Task A: Corrected joint circular-shift null, physical timing, and matched-gallery GRAD-IMGRAD interaction on existing dev caches."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from acmmm.qa.mm5a_token_contract import cbramod_temporal_readout
from acmmm.qa.mm5cq_eval import eval_condition_loso, paired_diff_stats
from acmmm.qa.mm5cr_roi_prep import STARTS
from acmmm.qa.run_mm5c_eval import ROLES


def circular_shift_joint_by_run(
    y_by_role: dict[str, np.ndarray],
    n_by_role: dict[str, np.ndarray] | None,
    run_by_role: dict[str, np.ndarray],
    rng: np.random.Generator,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None]:
    """Circular-shift Y and N1 jointly with the exact same offset per run to preserve (Y, N1) pairing."""
    y_out: dict[str, np.ndarray] = {}
    n_out: dict[str, np.ndarray] | None = {} if n_by_role is not None else None
    for r in ROLES:
        y_arr = y_by_role[r]
        rid = run_by_role[r]
        yo = y_arr.copy()
        no = n_by_role[r].copy() if n_by_role is not None else None
        for rv in sorted(set(rid.tolist())):
            idx = np.where(rid == rv)[0]
            if len(idx) >= 2:
                shift = int(rng.integers(1, len(idx)))
                rolled = np.roll(idx, shift)
                yo[idx] = y_arr[rolled]
                if no is not None and n_by_role is not None:
                    no[idx] = n_by_role[r][rolled]
        y_out[r] = yo
        if n_out is not None and no is not None:
            n_out[r] = no
    return y_out, n_out


def run_joint_circular_shift_null(
    x_by_role: dict[str, np.ndarray],
    y_by_role: dict[str, np.ndarray],
    n_by_role: dict[str, np.ndarray] | None,
    run_by_role: dict[str, np.ndarray],
    *,
    n_shifts: int = 99,
    seed: int = 20261216,
    fixed_alpha: float | None = None,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_shifts):
        y_sh, n_sh = circular_shift_joint_by_run(y_by_role, n_by_role, run_by_role, rng)
        res = eval_condition_loso(x_by_role, y_sh, n_sh, fixed_alpha=fixed_alpha, save_scores=False)
        vals.append(res["mrr"]["mean"])
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n_shifts": n_shifts,
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)),
        "p95": float(np.percentile(arr, 95)),
        "values": [float(v) for v in arr],
    }


def synthetic_shared_nuisance_ar1_calibration(
    n_reps: int = 40,
    n_shifts: int = 39,
    rho: float = 0.7,
    seed: int = 20261217,
) -> dict[str, Any]:
    """Qualify joint circular-shift null under shared AR(1) nuisance and unequal GRAD run lengths."""
    rng = np.random.default_rng(seed)
    # Exact unequal GRAD run lengths: [18, 18, 18, 18, 16, 6, 15, 18]
    run_lengths = ((9, 9), (9, 9), (9, 9), (9, 9), (8, 8), (2, 4), (9, 6), (9, 9))

    def _gen_ar1(n_win: int, dim: int) -> np.ndarray:
        out = np.empty((n_win, dim), dtype=np.float64)
        out[0] = rng.standard_normal(dim)
        innov = np.sqrt(1.0 - rho * rho)
        for t in range(1, n_win):
            out[t] = rho * out[t - 1] + innov * rng.standard_normal(dim)
        return out

    rejects = 0
    for _ in range(n_reps):
        a_x = rng.normal(scale=0.3, size=(10, 40))
        a_y = rng.normal(scale=0.5, size=(10, 40))
        x_d, y_d, n_d, r_d = {}, {}, {}, {}
        for role, (l0, l1) in zip(ROLES, run_lengths):
            r_d[role] = np.concatenate([np.zeros(l0, dtype=np.int64), np.ones(l1, dtype=np.int64)])
            n_run = np.vstack([_gen_ar1(l0, 10), _gen_ar1(l1, 10)])
            n_d[role] = n_run
            x_d[role] = n_run @ a_x + np.vstack([_gen_ar1(l0, 40), _gen_ar1(l1, 40)])
            y_d[role] = n_run @ a_y + np.vstack([_gen_ar1(l0, 40), _gen_ar1(l1, 40)])

        obs = eval_condition_loso(x_d, y_d, n_d, fixed_alpha=100.0, save_scores=False)["mrr"]["mean"]
        null_vals = run_joint_circular_shift_null(
            x_d, y_d, n_d, r_d, n_shifts=n_shifts, seed=int(rng.integers(0, 1_000_000)), fixed_alpha=100.0
        )["values"]
        pval = (1.0 + sum(1 for v in null_vals if v >= obs - 1e-12)) / (n_shifts + 1.0)
        if pval <= 0.05:
            rejects += 1

    return {
        "n_reps": n_reps,
        "n_shifts": n_shifts,
        "rho": rho,
        "rejects": rejects,
        "fpr": float(rejects) / float(n_reps),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/ds006040-mm5bo"),
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    derived = args.data_root / "derived"
    cpu_npz = np.load(derived / "mm5c_cpu_features_private.npz", allow_pickle=False)
    gpu_npz = np.load(derived / "mm5c_gpu_native_tokens_private.npz", allow_pickle=False)
    roi_npz = np.load(derived / "mm5cr_roi_psc_detrended_v1_private.npz", allow_pickle=False)

    syn_cal = synthetic_shared_nuisance_ar1_calibration(n_reps=40, n_shifts=39)
    print("[MM-5D-P] Synthetic shared-nuisance AR(1) joint circular-shift calibration:", syn_cal, flush=True)

    # 1. Corrected physical Timing_2D on GRAD & joint circular-shift null on GRAD CB_pre_enc (N1_y_only)
    y_grad, n1_grad, run_grad, timing_phys_grad, cb_pre_grad, cb_rand_grad = {}, {}, {}, {}, {}, {}
    for r in ROLES:
        p = r.replace("-", "_")
        yt = np.asarray(cpu_npz[f"{p}_y_task"], dtype=np.int64)
        mg = yt == 0
        rid = np.asarray(cpu_npz[f"{p}_run_id"], dtype=np.int64)[mg]
        sidx = np.asarray(roi_npz[f"{p}_kept_start_idx"], dtype=np.int64)[mg]
        phys_tr = np.array([STARTS[i] for i in sidx], dtype=np.float64)
        run_grad[r] = rid
        timing_phys_grad[r] = np.column_stack([rid.astype(np.float64), phys_tr * 2.0])
        y_grad[r] = np.asarray(roi_npz[f"{p}_roi_psc_detrended"], dtype=np.float64)[mg]
        n1_grad[r] = np.concatenate((cpu_npz[f"{p}_motion_nuisance"], cpu_npz[f"{p}_ecg_nuisance"]), axis=1).astype(np.float64)[mg]
        cb_pre_grad[r] = cbramod_temporal_readout(gpu_npz[f"{p}_cb_pretrained_enc_tokens"][mg], "global_avg")
        cb_rand_grad[r] = cbramod_temporal_readout(gpu_npz[f"{p}_cb_random_enc_tokens"][mg], "global_avg")

    timing_res_n0 = eval_condition_loso(timing_phys_grad, y_grad, None)
    timing_res_n1 = eval_condition_loso(timing_phys_grad, y_grad, n1_grad)
    joint_null = run_joint_circular_shift_null(cb_pre_grad, y_grad, n1_grad, run_grad, n_shifts=99, seed=20261216)
    obs_grad_cb = eval_condition_loso(cb_pre_grad, y_grad, n1_grad)["mrr"]["mean"]
    joint_p = (1.0 + sum(1 for v in joint_null["values"] if v >= obs_grad_cb - 1e-12)) / 100.0
    joint_null.pop("values")
    joint_null["add_one_p"] = float(joint_p)

    # 2. Matched-gallery GRAD vs IMGRAD comparison & participant-level interaction
    # For each subject, match K_match[s] = min(n_GRAD, n_IMGRAD) using deterministic prefix per run-pair
    mg_y_g, mg_n1_g, mg_pre_g, mg_rand_g = {}, {}, {}, {}
    mg_y_i, mg_n1_i, mg_pre_i, mg_rand_i = {}, {}, {}, {}
    k_match = []
    for r in ROLES:
        p = r.replace("-", "_")
        yt = np.asarray(cpu_npz[f"{p}_y_task"], dtype=np.int64)
        mg_m = np.where(yt == 0)[0]
        mi_m = np.where(yt == 1)[0]
        k = min(len(mg_m), len(mi_m))
        k_match.append(k)
        idx_g = mg_m[:k]
        idx_i = mi_m[:k]
        roi_all = np.asarray(roi_npz[f"{p}_roi_psc_detrended"], dtype=np.float64)
        n1_all = np.concatenate((cpu_npz[f"{p}_motion_nuisance"], cpu_npz[f"{p}_ecg_nuisance"]), axis=1).astype(np.float64)
        pre_all = cbramod_temporal_readout(gpu_npz[f"{p}_cb_pretrained_enc_tokens"], "global_avg")
        rand_all = cbramod_temporal_readout(gpu_npz[f"{p}_cb_random_enc_tokens"], "global_avg")

        mg_y_g[r], mg_n1_g[r], mg_pre_g[r], mg_rand_g[r] = roi_all[idx_g], n1_all[idx_g], pre_all[idx_g], rand_all[idx_g]
        mg_y_i[r], mg_n1_i[r], mg_pre_i[r], mg_rand_i[r] = roi_all[idx_i], n1_all[idx_i], pre_all[idx_i], rand_all[idx_i]

    res_mg_pre_g = eval_condition_loso(mg_pre_g, mg_y_g, mg_n1_g)
    res_mg_rand_g = eval_condition_loso(mg_rand_g, mg_y_g, mg_n1_g)
    res_mg_pre_i = eval_condition_loso(mg_pre_i, mg_y_i, mg_n1_i)
    res_mg_rand_i = eval_condition_loso(mg_rand_i, mg_y_i, mg_n1_i)

    diff_g = np.array(res_mg_pre_g["mrr"]["per_subject"]) - np.array(res_mg_rand_g["mrr"]["per_subject"])
    diff_i = np.array(res_mg_pre_i["mrr"]["per_subject"]) - np.array(res_mg_rand_i["mrr"]["per_subject"])
    interaction = diff_g - diff_i

    out = {
        "synthetic_shared_nuisance_ar1_cal": syn_cal,
        "grad_physical_timing_n0": timing_res_n0,
        "grad_physical_timing_n1": timing_res_n1,
        "grad_cb_pre_enc_n1_mrr": obs_grad_cb,
        "grad_joint_circular_shift_null": joint_null,
        "matched_gallery": {
            "K_match": k_match,
            "chance_mrr": res_mg_pre_g["chance_mrr"],
            "grad_pre_mrr": res_mg_pre_g["mrr"]["mean"],
            "grad_rand_mrr": res_mg_rand_g["mrr"]["mean"],
            "imgrad_pre_mrr": res_mg_pre_i["mrr"]["mean"],
            "imgrad_rand_mrr": res_mg_rand_i["mrr"]["mean"],
            "interaction_mean": float(np.mean(interaction)),
            "interaction_sd": float(np.std(interaction, ddof=1)),
            "interaction_se": float(np.std(interaction, ddof=1) / np.sqrt(len(interaction))),
            "interaction_wins": int(np.sum(interaction > 0.0)),
            "interaction_per_sub": [float(x) for x in interaction],
        },
        "elapsed_sec": float(time.perf_counter() - t0),
    }
    out_p = derived / "mm5dp_dev_eval_private.json"
    out_p.write_text(json.dumps(out, indent=2))
    print("[MM-5D-P] Timing_phys N0/N1:", timing_res_n0["mrr"]["mean"], timing_res_n1["mrr"]["mean"])
    print("[MM-5D-P] Joint null:", joint_null)
    print("[MM-5D-P] Matched-gallery interaction:", out["matched_gallery"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
