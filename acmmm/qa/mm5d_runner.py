"""End-to-end frozen prospective MM-5D runner (Task C & D)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from acmmm.qa.mm5a_token_contract import cbramod_temporal_readout
from acmmm.qa.mm5cq_eval import paired_diff_stats
from acmmm.qa.mm5d_prospective import (
    DEV_ROLES,
    QUAL_ROLES,
    RAND_SEEDS,
    check_mm5d_progression_gate,
    evaluate_prospective_predictor,
)
from acmmm.qa.mm5cr_roi_prep import STARTS
from acmmm.qa.nc0r_preprocessing import sha256_file


def match_grad_imgrad_indices(
    y_task: np.ndarray,
    run_id: np.ndarray,
    kept_start_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Match GRAD and IMGRAD windows by corresponding (run_id % 2, kept_start_idx)."""
    grad_map = {
        (int(run_id[i]) % 2, int(kept_start_idx[i])): i
        for i in range(len(y_task))
        if int(y_task[i]) == 0
    }
    imgrad_map = {
        (int(run_id[i]) % 2, int(kept_start_idx[i])): i
        for i in range(len(y_task))
        if int(y_task[i]) == 1
    }
    common_keys = sorted(set(grad_map) & set(imgrad_map))
    return (
        np.array([grad_map[k] for k in common_keys], dtype=np.int64),
        np.array([imgrad_map[k] for k in common_keys], dtype=np.int64),
    )


def run_prospective_evaluation(
    dev_data: dict[str, dict[str, np.ndarray]],
    qual_data: dict[str, dict[str, np.ndarray]],
    *,
    dev_roles: tuple[str, ...] = DEV_ROLES,
    qual_roles: tuple[str, ...] = QUAL_ROLES,
    rand_seeds: tuple[int, ...] = RAND_SEEDS,
) -> dict[str, Any]:
    """Execute frozen MM-5D prospective evaluation on matched cohorts."""
    if len(qual_roles) != 8:
        return {"gate": {"outcome": "BLOCKED/INCONCLUSIVE", "reason": f"Expected 8 qual subjects, got {len(qual_roles)}"}}
    if len(set(rand_seeds)) != 3:
        return {"gate": {"outcome": "BLOCKED/INCONCLUSIVE", "reason": "Expected 3 distinct random seeds"}}

    out: dict[str, Any] = {"conditions": {}}
    for cond_name, cond_val in (("GRAD", 0), ("IMGRAD", 1)):
        def _slice_cond(d: dict[str, dict[str, np.ndarray]], key: str, roles: tuple[str, ...]) -> dict[str, np.ndarray]:
            return {r: d[r][key][d[r]["y_task"] == cond_val] for r in roles}

        y_dev, n_dev = _slice_cond(dev_data, "roi_clean", dev_roles), _slice_cond(dev_data, "nuis", dev_roles)
        y_qual, n_qual = _slice_cond(qual_data, "roi_clean", qual_roles), _slice_cond(qual_data, "nuis", qual_roles)

        cond_res: dict[str, Any] = {}
        for nuis_lbl, nd_dev, nd_qual in (("N0", None, None), ("N1_y_only", n_dev, n_qual)):
            cond_res[nuis_lbl] = {}
            pred_keys = ["EEG_bp_cov", "CB_pre_enc", "CB_pre_proj", "N1_tech_25D", "Timing_2D"] + [
                f"CB_rand_seed{s}" for s in rand_seeds
            ]
            for pk in pred_keys:
                cond_res[nuis_lbl][pk] = evaluate_prospective_predictor(
                    _slice_cond(dev_data, pk, dev_roles),
                    y_dev,
                    nd_dev,
                    _slice_cond(qual_data, pk, qual_roles),
                    y_qual,
                    nd_qual,
                    dev_roles=dev_roles,
                    qual_roles=qual_roles,
                )
        out["conditions"][cond_name] = cond_res

    # Matched-gallery (run%2, start_idx) GRAD-IMGRAD interaction under N1_y_only
    mg_dev_g, mg_dev_i, mg_qual_g, mg_qual_i = {}, {}, {}, {}
    for roles, src, dst_g, dst_i in (
        (dev_roles, dev_data, mg_dev_g, mg_dev_i),
        (qual_roles, qual_data, mg_qual_g, mg_qual_i),
    ):
        for r in roles:
            ig, ii = match_grad_imgrad_indices(src[r]["y_task"], src[r]["run_id"], src[r]["kept_start_idx"])
            dst_g[r] = {k: v[ig] for k, v in src[r].items()}
            dst_i[r] = {k: v[ii] for k, v in src[r].items()}

    mg_pre_g = evaluate_prospective_predictor(
        {r: mg_dev_g[r]["CB_pre_enc"] for r in dev_roles},
        {r: mg_dev_g[r]["roi_clean"] for r in dev_roles},
        {r: mg_dev_g[r]["nuis"] for r in dev_roles},
        {r: mg_qual_g[r]["CB_pre_enc"] for r in qual_roles},
        {r: mg_qual_g[r]["roi_clean"] for r in qual_roles},
        {r: mg_qual_g[r]["nuis"] for r in qual_roles},
        dev_roles=dev_roles,
        qual_roles=qual_roles,
    )
    mg_pre_i = evaluate_prospective_predictor(
        {r: mg_dev_i[r]["CB_pre_enc"] for r in dev_roles},
        {r: mg_dev_i[r]["roi_clean"] for r in dev_roles},
        {r: mg_dev_i[r]["nuis"] for r in dev_roles},
        {r: mg_qual_i[r]["CB_pre_enc"] for r in qual_roles},
        {r: mg_qual_i[r]["roi_clean"] for r in qual_roles},
        {r: mg_qual_i[r]["nuis"] for r in qual_roles},
        dev_roles=dev_roles,
        qual_roles=qual_roles,
    )
    mg_rand_g = [
        evaluate_prospective_predictor(
            {r: mg_dev_g[r][f"CB_rand_seed{s}"] for r in dev_roles},
            {r: mg_dev_g[r]["roi_clean"] for r in dev_roles},
            {r: mg_dev_g[r]["nuis"] for r in dev_roles},
            {r: mg_qual_g[r][f"CB_rand_seed{s}"] for r in qual_roles},
            {r: mg_qual_g[r]["roi_clean"] for r in qual_roles},
            {r: mg_qual_g[r]["nuis"] for r in qual_roles},
            dev_roles=dev_roles,
            qual_roles=qual_roles,
        )
        for s in rand_seeds
    ]
    mg_rand_i = [
        evaluate_prospective_predictor(
            {r: mg_dev_i[r][f"CB_rand_seed{s}"] for r in dev_roles},
            {r: mg_dev_i[r]["roi_clean"] for r in dev_roles},
            {r: mg_dev_i[r]["nuis"] for r in dev_roles},
            {r: mg_qual_i[r][f"CB_rand_seed{s}"] for r in qual_roles},
            {r: mg_qual_i[r]["roi_clean"] for r in qual_roles},
            {r: mg_qual_i[r]["nuis"] for r in qual_roles},
            dev_roles=dev_roles,
            qual_roles=qual_roles,
        )
        for s in rand_seeds
    ]
    rand_g_mean = np.mean([x["per_subject"] for x in mg_rand_g], axis=0)
    rand_i_mean = np.mean([x["per_subject"] for x in mg_rand_i], axis=0)
    inter_stats = paired_diff_stats(
        (np.array(mg_pre_g["per_subject"]) - rand_g_mean).tolist(),
        (np.array(mg_pre_i["per_subject"]) - rand_i_mean).tolist(),
    )

    grad_n1 = out["conditions"]["GRAD"]["N1_y_only"]
    gate = check_mm5d_progression_gate(
        grad_n1["CB_pre_enc"],
        [grad_n1[f"CB_rand_seed{s}"] for s in rand_seeds],
        grad_n1["EEG_bp_cov"],
        grad_n1["Timing_2D"],
        grad_n1["N1_tech_25D"],
        inter_stats,
    )
    out["matched_gallery_interaction"] = {
        "K_match": mg_pre_g["K_per_subject"],
        "chance_mrr": mg_pre_g["chance_mrr"],
        "grad_pre_mrr": mg_pre_g["mrr_mean"],
        "grad_rand3_mrr": float(np.mean(rand_g_mean)),
        "imgrad_pre_mrr": mg_pre_i["mrr_mean"],
        "imgrad_rand3_mrr": float(np.mean(rand_i_mean)),
        "interaction": inter_stats,
    }
    out["gate"] = gate
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/ds006040-mm5bo"))
    args = parser.parse_args()

    derived = args.data_root / "derived"
    dev_cpu = np.load(derived / "mm5c_cpu_features_private.npz", allow_pickle=False)
    dev_gpu = np.load(derived / "mm5c_gpu_native_tokens_private.npz", allow_pickle=False)
    dev_roi = np.load(derived / "mm5cr_roi_psc_detrended_v1_private.npz", allow_pickle=False)
    qual_cpu = np.load(derived / "mm5d_qual_cpu_features_private.npz", allow_pickle=False)
    cb_tok = np.load(derived / "mm5d_cb_tokens_private.npz", allow_pickle=False)

    def _pack(roles: tuple[str, ...], cpu_src: Any, roi_src: Any, is_dev: bool) -> dict[str, dict[str, np.ndarray]]:
        out_d: dict[str, dict[str, np.ndarray]] = {}
        for r in roles:
            p = r.replace("-", "_")
            yt = np.asarray(cpu_src[f"{p}_y_task"], dtype=np.int64)
            rid = np.asarray(cpu_src[f"{p}_run_id"], dtype=np.int64)
            sidx = np.asarray(roi_src[f"{p}_kept_start_idx"], dtype=np.int64)
            phys_t = np.array([STARTS[i] * 2.0 for i in sidx], dtype=np.float64)
            nuis = np.concatenate((cpu_src[f"{p}_motion_nuisance"], cpu_src[f"{p}_ecg_nuisance"]), axis=1).astype(np.float64)
            d_sub = {
                "y_task": yt,
                "run_id": rid,
                "kept_start_idx": sidx,
                "roi_clean": np.asarray(roi_src[f"{p}_roi_psc_detrended"], dtype=np.float64),
                "nuis": nuis,
                "N1_tech_25D": nuis,
                "Timing_2D": np.column_stack([(rid % 2).astype(np.float64), phys_t]),
                "EEG_bp_cov": np.asarray(cpu_src[f"{p}_log_band_power_plus_covariance"], dtype=np.float64),
                "CB_pre_enc": cbramod_temporal_readout(dev_gpu[f"{p}_cb_pretrained_enc_tokens"] if is_dev else cb_tok[f"{p}_cb_pre_enc"], "global_avg"),
                "CB_pre_proj": cbramod_temporal_readout(dev_gpu[f"{p}_cb_pretrained_proj_tokens"] if is_dev else cb_tok[f"{p}_cb_pre_proj"], "global_avg"),
            }
            for s in RAND_SEEDS:
                d_sub[f"CB_rand_seed{s}"] = cbramod_temporal_readout(cb_tok[f"{p}_cb_rand_seed{s}"], "global_avg")
            out_d[r] = d_sub
        return out_d

    dev_data = _pack(DEV_ROLES, dev_cpu, dev_roi, True)
    qual_data = _pack(QUAL_ROLES, qual_cpu, qual_cpu, False)
    res = run_prospective_evaluation(dev_data, qual_data)
    res["provenance"] = {
        "mm5d_cb_tokens_sha256": sha256_file(derived / "mm5d_cb_tokens_private.npz"),
        "mm5d_qual_cpu_sha256": sha256_file(derived / "mm5d_qual_cpu_features_private.npz"),
    }
    (derived / "mm5d_results_private.json").write_text(json.dumps(res, indent=2))
    print("[MM-5D] Gate outcome:", res["gate"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
