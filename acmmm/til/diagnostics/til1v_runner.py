"""TIL-1-V Tasks B & C runner: exact seeded refit for source_select, HUST [111,135) target match, and calibration."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import balanced_accuracy_score, f1_score

from acmmm.til.adapters.hust_adapter import (
    DEFAULT_BLOCKS,
    FS_HZ,
    HEALTH_STATES,
    WINDOW_SAMPLES,
    WORKING_CONDITIONS,
)
from acmmm.til.adapters.mmsa_adapter import load_mmsa_mosi_to_sims
from acmmm.til.baselines.models_v2 import fit_and_predict_til_v2
from acmmm.til.diagnostics.til1d_runner import _build_hust_lodo_from_cache, _preload_hust_recordings
from acmmm.til.protocols.schema_v2 import TILDatasetBundleV2

HIST_DIR = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1-results")
OUT_DIR = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1v-results")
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
ADD_POOL = ("add_indep", "add_joint", "add_cap")
UNI_POOL = ("unimodal_a", "unimodal_b")


def _nll_arrays(logits: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (clipped_nll_eps1e-7, unclipped_lse_nll) per observation."""
    x = logits.astype(np.float64)
    m = np.max(x, axis=1, keepdims=True)
    shifted = x - m
    log_z = m[:, 0] + np.log(np.sum(np.exp(shifted), axis=1))
    unclipped = log_z - x[np.arange(len(targets)), targets]
    exps = np.exp(shifted)
    probs = exps / np.sum(exps, axis=1, keepdims=True)
    p_true = np.clip(probs[np.arange(len(targets)), targets], 1e-7, 1.0 - 1e-7)
    clipped = -np.log(p_true)
    return clipped, unclipped


def _brier_array(logits: np.ndarray, targets: np.ndarray, n_classes: int) -> np.ndarray:
    x = logits.astype(np.float64)
    shifted = x - np.max(x, axis=1, keepdims=True)
    exps = np.exp(shifted)
    probs = exps / np.sum(exps, axis=1, keepdims=True)
    onehot = np.eye(n_classes, dtype=np.float64)[targets]
    return np.sum((probs - onehot) ** 2, axis=1)


def _eval_full(logits: np.ndarray, targets: np.ndarray, groups: np.ndarray, n_classes: int) -> dict[str, Any]:
    clip_obs, unclip_obs = _nll_arrays(logits, targets)
    brier_obs = _brier_array(logits, targets, n_classes)
    preds = np.argmax(logits, axis=1)
    uniq_g = np.unique(groups)
    return {
        "nll_clipped_micro": float(np.mean(clip_obs)),
        "nll_clipped_group_macro": float(np.mean([np.mean(clip_obs[groups == g]) for g in uniq_g])),
        "nll_clipped_class_balanced": float(np.mean([np.mean(clip_obs[targets == c]) for c in range(n_classes) if np.any(targets == c)])),
        "nll_unclipped_micro": float(np.mean(unclip_obs)),
        "nll_unclipped_group_macro": float(np.mean([np.mean(unclip_obs[groups == g]) for g in uniq_g])),
        "nll_unclipped_class_balanced": float(np.mean([np.mean(unclip_obs[targets == c]) for c in range(n_classes) if np.any(targets == c)])),
        "brier_micro": float(np.mean(brier_obs)),
        "brier_group_macro": float(np.mean([np.mean(brier_obs[groups == g]) for g in uniq_g])),
        "bacc": float(balanced_accuracy_score(targets, preds)),
        "macro_f1": float(f1_score(targets, preds, average="macro")),
        "clip_obs": clip_obs,
        "unclip_obs": unclip_obs,
        "brier_obs": brier_obs,
    }


def _fit_temp_source_select(logits_sel: np.ndarray, y_sel: np.ndarray) -> float:
    """Fit scalar temperature T > 0 strictly on source_select minimizing unclipped micro NLL."""
    def obj(log_t: float) -> float:
        t = float(np.exp(log_t))
        _, unclip = _nll_arrays(logits_sel / t, y_sel)
        return float(np.mean(unclip))

    res = minimize_scalar(obj, bounds=(-3.0, 3.0), method="bounded")
    return float(np.exp(res.x))


def _repair_with_donors(
    mod_b: np.ndarray,
    strata_keys: list[tuple[Any, ...]],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Permute modality B within strata and return (new_b, donor_idx, receipt)."""
    rng = np.random.default_rng(seed)
    n = len(mod_b)
    donor = np.arange(n, dtype=np.int64)
    strata_map: dict[tuple[Any, ...], list[int]] = {}
    for i, k in enumerate(strata_keys):
        strata_map.setdefault(k, []).append(i)
    singletons = 0
    changed = 0
    for idxs in strata_map.values():
        if len(idxs) == 1:
            singletons += 1
            continue
        perm = rng.permutation(idxs)
        for src, dst in zip(idxs, perm):
            donor[src] = int(dst)
            if src != dst:
                changed += 1
    return mod_b[donor].copy(), donor, {
        "n_total": n,
        "n_strata": len(strata_map),
        "n_singleton_strata": singletons,
        "n_changed": changed,
    }


def _strip(m: dict[str, Any]) -> dict[str, float]:
    return {k: float(v) for k, v in m.items() if isinstance(v, (int, float, np.floating))}


def _paired_summary(diffs: list[float]) -> dict[str, Any]:
    arr = np.asarray(diffs, dtype=np.float64)
    return {
        "values": [float(x) for x in arr],
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "se": float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0,
        "wins_pos": int(np.sum(arr > 0)),
        "n": int(len(arr)),
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hist_npz = np.load(HIST_DIR / "til1d_preds_private.npz", allow_pickle=False)
    hust_cache = _preload_hust_recordings()

    bundles: list[TILDatasetBundleV2] = [
        _build_hust_lodo_from_cache(hust_cache, cond) for cond in WORKING_CONDITIONS
    ]
    bundles.append(load_mmsa_mosi_to_sims())

    npz_out: dict[str, np.ndarray] = {}
    out_json: dict[str, Any] = {"seeds": list(SEEDS), "configs": {}}

    for bundle in bundles:
        cid = bundle.dataset_id
        sel = bundle.role_indices("source_select")
        sa = bundle.role_indices("source_assess")
        ta = bundle.role_indices("target_assess")

        npz_out[f"{cid}__sel_group_id"] = bundle.group_id[sel]
        npz_out[f"{cid}__sel_target"] = bundle.target[sel]
        npz_out[f"{cid}__sa_group_id"] = bundle.group_id[sa]
        npz_out[f"{cid}__sa_target"] = bundle.target[sa]
        npz_out[f"{cid}__ta_group_id"] = bundle.group_id[ta]
        npz_out[f"{cid}__ta_target"] = bundle.target[ta]

        # Build time-matched HUST target windows [111, 135) if HUST
        extra_base: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        is_hust = cid.startswith("HUST_LODO_")
        if is_hust:
            tgt_dom = str(bundle.extra["target_domain"])
            tm_a, tm_b, tm_y, tm_g, tm_env, tm_run = [], [], [], [], [], []
            w_start, w_end = DEFAULT_BLOCKS["source_assess"]  # [111, 135)
            for label_idx, health in enumerate(HEALTH_STATES):
                vf, af = hust_cache[(health, tgt_dom)]
                rec_id = f"{health}_{tgt_dom}"
                for w in range(w_start, w_end):
                    tm_a.append(vf[w])
                    tm_b.append(af[w])
                    tm_y.append(label_idx)
                    tm_g.append(f"{rec_id}__target_matched")
                    tm_env.append(tgt_dom)
                    tm_run.append(rec_id)
            tm_a_arr = np.stack(tm_a, axis=0).astype(np.float32)
            tm_b_arr = np.stack(tm_b, axis=0).astype(np.float32)
            tm_y_arr = np.asarray(tm_y, dtype=np.int64)
            tm_g_arr = np.asarray(tm_g, dtype=str)
            npz_out[f"{cid}__tm_group_id"] = tm_g_arr
            npz_out[f"{cid}__tm_target"] = tm_y_arr
            npz_out[f"{cid}__tm_run_id"] = np.asarray(tm_run, dtype=str)
            extra_base["ta_matched"] = (tm_a_arr, tm_b_arr)

        cfg_rec: dict[str, Any] = {"max_refit_parity_diff": 0.0, "seed_runs": [], "comparisons": {}}

        for seed in SEEDS:
            extra_eval = dict(extra_base)
            # Build HUST time-matched interventions with persisted donor indices
            if is_hust:
                cc_keys = [(tm_env[i], int(tm_y_arr[i])) for i in range(len(tm_y_arr))]
                gc_keys = [(tm_env[i], str(tm_g_arr[i]), int(tm_y_arr[i])) for i in range(len(tm_y_arr))]
                tm_b_cc, d_tm_cc, rec_tm_cc = _repair_with_donors(tm_b_arr, cc_keys, seed=3000 + seed)
                tm_b_gc, d_tm_gc, rec_tm_gc = _repair_with_donors(tm_b_arr, gc_keys, seed=4000 + seed)
                extra_eval["ta_matched_cc"] = (tm_a_arr, tm_b_cc)
                extra_eval["ta_matched_gc"] = (tm_a_arr, tm_b_gc)
                npz_out[f"{cid}__s{seed}__tm_cc_donor"] = d_tm_cc
                npz_out[f"{cid}__s{seed}__tm_gc_donor"] = d_tm_gc

            res = fit_and_predict_til_v2(
                bundle, hidden_dim=64, seed=seed, epochs=80, run_emap=False, extra_eval=extra_eval if extra_eval else None
            )

            # Verify exact logit parity against historical til1d_preds_private.npz
            max_diff_seed = 0.0
            for mname in MODEL_NAMES:
                d_sa = float(np.max(np.abs(res["preds"][mname]["source_assess"] - hist_npz[f"{cid}__s{seed}__sa__{mname}"])))
                d_ta = float(np.max(np.abs(res["preds"][mname]["target_assess"] - hist_npz[f"{cid}__s{seed}__ta__{mname}"])))
                max_diff_seed = max(max_diff_seed, d_sa, d_ta)
                if max(d_sa, d_ta) > 1e-5:
                    raise RuntimeError(f"Refit parity failed {cid} s{seed} {mname}: d_sa={d_sa}, d_ta={d_ta}")
            cfg_rec["max_refit_parity_diff"] = max(cfg_rec["max_refit_parity_diff"], max_diff_seed)

            seed_rec: dict[str, Any] = {
                "seed": seed,
                "refit_parity_max_diff": max_diff_seed,
                "temperatures": {},
                "models": {},
            }
            if is_hust:
                seed_rec["tm_cc_receipt"] = rec_tm_cc
                seed_rec["tm_gc_receipt"] = rec_tm_gc

            for mname in MODEL_NAMES:
                l_sel = res["preds"][mname]["source_select"]
                l_sa = hist_npz[f"{cid}__s{seed}__sa__{mname}"]
                l_ta = hist_npz[f"{cid}__s{seed}__ta__{mname}"]
                npz_out[f"{cid}__s{seed}__sel__{mname}"] = l_sel

                temp = _fit_temp_source_select(l_sel, bundle.target[sel])
                seed_rec["temperatures"][mname] = temp

                m_dict = {
                    "sel": _strip(_eval_full(l_sel, bundle.target[sel], bundle.group_id[sel], bundle.n_classes)),
                    "sa": _strip(_eval_full(l_sa, bundle.target[sa], bundle.group_id[sa], bundle.n_classes)),
                    "ta": _strip(_eval_full(l_ta, bundle.target[ta], bundle.group_id[ta], bundle.n_classes)),
                    "sa_temp": _strip(_eval_full(l_sa / temp, bundle.target[sa], bundle.group_id[sa], bundle.n_classes)),
                    "ta_temp": _strip(_eval_full(l_ta / temp, bundle.target[ta], bundle.group_id[ta], bundle.n_classes)),
                }
                if is_hust:
                    for tk in ("ta_matched", "ta_matched_cc", "ta_matched_gc"):
                        l_tk = res["preds"][mname][tk]
                        npz_out[f"{cid}__s{seed}__{tk}__{mname}"] = l_tk
                        m_dict[tk] = _strip(_eval_full(l_tk, tm_y_arr, tm_g_arr, bundle.n_classes))
                    m_dict["ta_matched_temp"] = _strip(_eval_full(res["preds"][mname]["ta_matched"] / temp, tm_y_arr, tm_g_arr, bundle.n_classes))
                seed_rec["models"][mname] = m_dict

            # Source-select-only comparator selection (unclipped group-macro NLL on source_select)
            best_add = min(ADD_POOL, key=lambda m: seed_rec["models"][m]["sel"]["nll_unclipped_group_macro"])
            best_uni = min(UNI_POOL, key=lambda m: seed_rec["models"][m]["sel"]["nll_unclipped_group_macro"])
            seed_rec["selected_add"] = best_add
            seed_rec["selected_uni"] = best_uni
            cfg_rec["seed_runs"].append(seed_rec)

        # Compute paired comparisons across 5 seeds (using unclipped and clipped group-macro NLL)
        pairs = [
            ("add_cap_vs_int_erm", lambda sr: "add_cap", lambda sr: "int_erm"),
            ("add_joint_vs_int_erm", lambda sr: "add_joint", lambda sr: "int_erm"),
            ("add_indep_vs_int_erm", lambda sr: "add_indep", lambda sr: "int_erm"),
            ("add_selected_vs_int_erm", lambda sr: sr["selected_add"], lambda sr: "int_erm"),
            ("uni_selected_vs_int_erm", lambda sr: sr["selected_uni"], lambda sr: "int_erm"),
            ("add_cap_vs_frozen_res", lambda sr: "add_cap", lambda sr: "frozen_add_plus_res"),
        ]
        for pname, fn_base, fn_comp in pairs:
            for cal_suffix, sp_sa, sp_ta in (("", "sa", "ta"), ("_temp", "sa_temp", "ta_temp")):
                for nll_key in ("nll_unclipped_group_macro", "nll_clipped_group_macro"):
                    g_src = [sr["models"][fn_base(sr)][sp_sa][nll_key] - sr["models"][fn_comp(sr)][sp_sa][nll_key] for sr in cfg_rec["seed_runs"]]
                    g_tgt = [sr["models"][fn_base(sr)][sp_ta][nll_key] - sr["models"][fn_comp(sr)][sp_ta][nll_key] for sr in cfg_rec["seed_runs"]]
                    t_loss = [a - b for a, b in zip(g_src, g_tgt)]
                    cfg_rec["comparisons"][f"{pname}{cal_suffix}__{nll_key}"] = {
                        "g_source": _paired_summary(g_src),
                        "g_target": _paired_summary(g_tgt),
                        "transport_loss": _paired_summary(t_loss),
                    }

        out_json["configs"][cid] = cfg_rec
        print(
            f"[{cid}] refit_max_diff={cfg_rec['max_refit_parity_diff']:.2e}, "
            f"G_add_sel(unclip)={cfg_rec['comparisons']['add_selected_vs_int_erm__nll_unclipped_group_macro']['g_source']['mean']:+.4f}, "
            f"G_uni_sel(unclip)={cfg_rec['comparisons']['uni_selected_vs_int_erm__nll_unclipped_group_macro']['g_source']['mean']:+.4f} "
            f"({time.time() - t0:.1f}s)",
            flush=True,
        )

    out_json["elapsed_seconds"] = float(time.time() - t0)
    np.savez_compressed(OUT_DIR / "til1v_private.npz", **npz_out)
    (OUT_DIR / "til1v_results.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"DONE in {out_json['elapsed_seconds']:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
