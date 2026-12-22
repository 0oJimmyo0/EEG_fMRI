"""A2-S4D Task 1: recover final-model predictions from frozen A2-S4 selections.

No selection, split, image, feature-extraction, or protocol change is made.
Only selected outer final models are refit from existing cached official
synthetic features and training pairs; identical selected configurations reuse
one fit (F, F_matched, exact additive fallback, equal-penalty wrappers).
Predictions and logit components remain in the external private stage.
"""

from __future__ import annotations

import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from acmmm.paper_a import a2s4_common as c
from acmmm.paper_a import a2s4_models as m
from acmmm.paper_a import a2s4_pipeline as p
from acmmm.paper_a import a2s4d_common as dc


def _arr_sha(a: Any) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(np.asarray(a)).tobytes())
    return h.hexdigest()


def _pca_hash(pf: dict[str, Any]) -> str:
    h = hashlib.sha256()
    for key in ("pca1_components", "pca1_mean", "pca2_components", "pca2_mean"):
        a = np.ascontiguousarray(np.asarray(pf[key], dtype=np.float64))
        h.update(a.tobytes())
    return h.hexdigest()


def _fit_components(fit: dict[str, Any], d: int, K: int, XA: np.ndarray, Xint: np.ndarray) -> dict[str, Any]:
    """Extract raw intercept/additive/interaction class logits and centered components."""
    kind = fit["kind"]
    if kind == "shared":
        coef = np.asarray(fit["coef_add"], dtype=np.float64)
        ncoef = coef.shape[0] if coef.ndim > 1 else coef.shape[0]
        p_add = 2 * d
        if ncoef == p_add:
            W_add = coef
            W_int = np.zeros((d * d, K), dtype=np.float64) if K > 2 else np.zeros(d * d, dtype=np.float64)
        elif ncoef == p_add + d * d:
            W_add = coef[:p_add]
            W_int = coef[p_add:]
        else:
            raise ValueError(f"Unexpected shared coefficient length {ncoef} for d={d}, K={K}")
    elif kind == "separate":
        W_add = np.asarray(fit["coef_add"], dtype=np.float64)
        W_int = np.asarray(fit["coef_int"], dtype=np.float64)
    else:
        raise ValueError(f"Unsupported fit kind for mechanism components: {kind}")

    if K == 2:
        b = float(fit["intercept"])
        add_scalar = np.asarray(XA @ W_add, dtype=np.float64)
        int_scalar = np.asarray(Xint @ W_int, dtype=np.float64)
        # Raw class logits with reference class 0 fixed to zero.
        b_logits = np.array([0.0, b], dtype=np.float64)
        add_logits = np.column_stack([np.zeros_like(add_scalar), add_scalar])
        int_logits = np.column_stack([np.zeros_like(int_scalar), int_scalar])
        full_raw = np.column_stack([np.zeros_like(add_scalar), b + add_scalar + int_scalar])
        no_int_raw = np.column_stack([np.zeros_like(add_scalar), b + add_scalar])
        b_cent = b_logits - np.mean(b_logits)
        add_cent = add_logits - np.mean(add_logits, axis=1, keepdims=True)
        int_cent = int_logits - np.mean(int_logits, axis=1, keepdims=True)
        full_cent = full_raw - np.mean(full_raw, axis=1, keepdims=True)
        return {
            "intercept_cent": b_cent,
            "add_cent": add_cent,
            "int_cent": int_cent,
            "full_cent": full_cent,
            "eta_full": b + add_scalar + int_scalar,
            "eta_no_int": b + add_scalar,
            "interaction_scalar": int_scalar,
            "intercept_raw": b_logits,
        }
    b = np.asarray(fit["intercept"], dtype=np.float64)
    add_raw = np.asarray(XA @ W_add, dtype=np.float64)
    int_raw = np.asarray(Xint @ W_int, dtype=np.float64)
    full_raw = b[None, :] + add_raw + int_raw
    no_int_raw = b[None, :] + add_raw
    b_cent = b - np.mean(b)
    add_cent = add_raw - np.mean(add_raw, axis=1, keepdims=True)
    int_cent = int_raw - np.mean(int_raw, axis=1, keepdims=True)
    full_cent = full_raw - np.mean(full_raw, axis=1, keepdims=True)
    return {
        "intercept_cent": b_cent,
        "add_cent": add_cent,
        "int_cent": int_cent,
        "full_cent": full_cent,
        "eta_full": full_raw,
        "eta_no_int": no_int_raw,
        "interaction_scalar": None,
        "intercept_raw": b,
    }


def main() -> None:
    t0 = time.time()
    tc0 = time.process_time()
    stage = dc.STAGE_DEFAULT
    pred_dir = stage / "predictions_v1"
    pred_dir.mkdir(parents=True, exist_ok=True)
    cfg = dc.read_json(dc.diagnostic_config_path())
    cfg_sha = dc.sha_file(dc.diagnostic_config_path())
    freeze = dc.read_json(dc.diagnostic_freeze_receipt_path())
    if freeze.get("status") != "A2S4D_PROTOCOL_FROZEN_BEFORE_DIAGNOSTIC_METRICS" or not freeze.get("all_checks_passed"):
        raise RuntimeError("A2-S4D protocol freeze is not verified")
    source_cfg_sha = dc.verify_source_inputs()
    exp_receipt = dc.read_json(dc.source_receipt_path("A2S4_EXPERIMENT_RESULTS_RECEIPT.json"))
    src_results = dc.read_json(dc.SOURCE_STAGE_DEFAULT / "experiment_v1/prospective_results_private_v1.json")
    src_sha = dc.sha_file(dc.SOURCE_STAGE_DEFAULT / "experiment_v1/prospective_results_private_v1.json")
    if src_sha != exp_receipt["private_results_json_sha256"]:
        raise RuntimeError("Source private results hash mismatch")
    if src_results["frozen_config_sha256"] != dc.SOURCE_CONFIG_SHA:
        raise RuntimeError("Source experiment config hash mismatch")
    condition_records = src_results["condition_selection_records"]
    cond_map = {
        (int(r["seed"]), str(r["task"]), int(r["dim"]), int(r["budget"])): r
        for r in condition_records
    }
    split_records = {int(r["seed"]): r for r in src_results["seed_split_label_hashes"]}
    if len(cond_map) != 80 or len(split_records) != 10:
        raise RuntimeError("Incomplete source selections or split manifests")
    exp_rows = src_results["condition_rows"]
    # Map (seed, task, dim, budget, model) -> original aggregate row.
    orig_rows = {
        (int(r["seed"]), str(r["task"]), int(r["dim"]), int(r["budget"]), str(r["model"])): r
        for r in exp_rows
    }

    arrays: dict[str, np.ndarray] = {}
    split_hash_checks: list[dict[str, Any]] = []
    pca_checks: list[dict[str, Any]] = []
    model_meta: list[dict[str, Any]] = []
    fit_cache_summary: list[dict[str, Any]] = []
    max_metric_diff = {k: 0.0 for k in ("nll_mean", "brier", "accuracy", "balanced_accuracy")}

    for seed in dc.SEEDS:
        sd = p.SeedData(seed, c.STAGE_ROOT_DEFAULT, max(dc.BUDGETS))
        rec = split_records[seed]
        # Verify all recorded split/label hashes for this generation seed.
        checks = {
            "eval_pairs": _arr_sha(sd.eval_pairs) == rec["eval_pairs_sha256"],
            "outer_pairs": _arr_sha(sd.outer_pairs) == rec["outer_pairs_sha256"],
            "fold_train_pairs": all(_arr_sha(sd.fold_train_pairs[f]) == rec["fold_train_pairs_sha256"][f] for f in range(c.CV_FOLDS)),
            "fold_val_pairs": all(_arr_sha(sd.fold_val_pairs[f]) == rec["fold_val_pairs_sha256"][f] for f in range(c.CV_FOLDS)),
        }
        for task in dc.TASKS:
            lh = rec["labels_sha256"][task]
            checks[f"labels_{task}_eval"] = _arr_sha(sd.labels_for(task, "eval", None)) == lh["eval"]
            checks[f"labels_{task}_outer"] = _arr_sha(sd.labels_for(task, "outer", None)) == lh["outer"]
            checks[f"labels_{task}_fold_train"] = all(
                _arr_sha(sd.labels_for(task, f"fold{f}_train", None)) == lh["fold_train"][f] for f in range(c.CV_FOLDS)
            )
            checks[f"labels_{task}_fold_val"] = all(
                _arr_sha(sd.labels_for(task, f"fold{f}_val", None)) == lh["fold_val"][f] for f in range(c.CV_FOLDS)
            )
        if not all(checks.values()):
            raise RuntimeError(f"Split/label hash mismatch for seed {seed}: {[k for k, v in checks.items() if not v]}")
        split_hash_checks.append({"seed": seed, "checks": len(checks), "all_passed": True})
        arrays[f"pairs_seed{seed}"] = sd.eval_pairs.astype(np.int32)
        arrays[f"outer_pairs_seed{seed}"] = sd.outer_pairs.astype(np.int32)
        for task in dc.TASKS:
            arrays[f"y_eval_seed{seed}_{task}"] = sd.labels_for(task, "eval", None).astype(np.int8)
            arrays[f"y_outer_seed{seed}_{task}"] = sd.labels_for(task, "outer", None).astype(np.int8)

        for d in dc.DIMS:
            for budget in dc.BUDGETS:
                # Exact outer training-only PCA and designs from frozen A2-S4 procedure.
                p_out = sd.outer_pairs[:budget]
                po = p.fit_pca_pair_features(sd.train_features, sd.test_features, p_out, d, need_test=True)
                z1tr = po["Z1_train_all"][p_out[:, 0]]; z2tr = po["Z2_train_all"][p_out[:, 1]]
                z1ev = po["Z1_test_all"][sd.eval_pairs[:, 0]]; z2ev = po["Z2_test_all"][sd.eval_pairs[:, 1]]
                tr = p.build_design(d, z1tr, z2tr)
                ev = p.build_design(d, z1ev, z2ev)
                for task in dc.TASKS:
                    key = (seed, task, d, budget)
                    crec = cond_map[key]
                    if crec["pca_hashes"]["outer"]["pca_sha256"] != _pca_hash(po) or \
                       int(crec["pca_unique_m1_outer"]) != int(po["n_unique_m1"]) or \
                       int(crec["pca_unique_m2_outer"]) != int(po["n_unique_m2"]):
                        raise RuntimeError(f"PCA parity failure for {key}")
                    pca_checks.append({"seed": seed, "task": task, "dim": d, "budget": budget, "pca_hash_match": True})
                    K = 10 if task == "share" else 2
                    y_outer = sd.labels_for(task, "outer", budget)
                    y_eval = sd.labels_for(task, "eval", None)
                    n_eval = int(y_eval.size)
                    if n_eval != int(sd.eval_pairs.shape[0]):
                        raise RuntimeError("Evaluation pair/label count mismatch")
                    # Cross-check original held-out n for this exact seed/task/d/budget.
                    for model in dc.RECOVERED_MODELS:
                        orow = orig_rows.get((seed, task, d, budget, model))
                        if orow is None or int(orow["n"]) != n_eval:
                            raise RuntimeError(f"Evaluation count mismatch vs source receipt for {key} {model}")
                    sel = crec["selection"]
                    shared_cache: dict[tuple[str, float], dict[str, Any]] = {}
                    sep_cache: dict[tuple[float, float], dict[str, Any]] = {}
                    counter = {"fits": 0}

                    def get_shared(design_key: str, lam: float) -> dict[str, Any]:
                        k = (design_key, float(lam))
                        if k not in shared_cache:
                            Xtr = tr[design_key]
                            shared_cache[k] = m.fit_shared_model(Xtr, y_outer, float(lam), K)
                            counter["fits"] += 1
                        return shared_cache[k]

                    def get_sep(la: float, li: float) -> dict[str, Any]:
                        k = (float(la), float(li))
                        if k not in sep_cache:
                            if math.isinf(k[1]):
                                fit = get_shared("XA", k[0])
                            elif abs(k[0] - k[1]) == 0.0:
                                fit = get_shared("XB", k[0])
                            else:
                                fit = m.fit_separate_model(tr["XA"], tr["Xint"], y_outer, k[0], k[1], K)
                                counter["fits"] += 1
                            sep_cache[k] = fit
                        return sep_cache[k]

                    fits: dict[str, tuple[dict[str, Any], str]] = {}
                    # U1/U2
                    fits["U1"] = (get_shared("Z1", sel["U1"]["lambda"]), "Z1")
                    fits["U2"] = (get_shared("Z2", sel["U2"]["lambda"]), "Z2")
                    # A/B
                    fits["A"] = (get_shared("XA", sel["A"]["lambda"]), "XA")
                    fits["B"] = (get_shared("XB", sel["B"]["lambda"]), "XB")
                    # C/D wrappers via get_sep
                    c_sel, d_sel = sel["C"], sel["D"]
                    fits["C"] = (get_sep(c_sel["lambda_add"], c_sel["lambda_int"]), "XB")
                    fits["D"] = (get_sep(d_sel["lambda_add"], d_sel["lambda_int"]), "XB")
                    # F reuse
                    if sel["F"]["family"] == "A":
                        fits["F"] = (fits["A"][0], "XA")
                    else:
                        fits["F"] = (fits["B"][0], "XB")
                    # Matched
                    fits["A_matched"] = (get_shared("XA", sel["A_matched"]["lambda"]), "XA")
                    fits["B_matched"] = (get_shared("XB", sel["B_matched"]["lambda"]), "XB")
                    if sel["F_matched"]["family"] == "A":
                        fits["F_matched"] = (fits["A_matched"][0], "XA")
                    else:
                        fits["F_matched"] = (fits["B_matched"][0], "XB")

                    # Infer design for shared/separate C/D exactly as pipeline.
                    for model in ("C", "D"):
                        fit, _ = fits[model]
                        if fit["kind"] == "shared":
                            p_add = int(fit["p_add"])
                            fits[model] = (fit, "XA" if p_add == 2 * d else "XB")
                        else:
                            fits[model] = (fit, "XB")

                    cond_name = f"{task}_d{d}_n{budget}"
                    for model in dc.RECOVERED_MODELS:
                        fit, design_key = fits[model]
                        if fit["kind"] == "shared":
                            eta_full = m.predict_eta(fit, X=ev[design_key])
                        elif fit["kind"] == "separate":
                            eta_full = m.predict_eta(fit, XB=ev["XB"])
                        else:
                            raise RuntimeError(f"Unexpected non-convex fit kind for recovered model {model}: {fit['kind']}")
                        if K == 2:
                            eta_full = np.asarray(eta_full, dtype=np.float64).reshape(-1)
                            if eta_full.shape != (n_eval,):
                                raise RuntimeError(f"Binary eta shape mismatch {model} {key}: {eta_full.shape}")
                        else:
                            eta_full = np.asarray(eta_full, dtype=np.float64)
                            if eta_full.shape != (n_eval, K):
                                raise RuntimeError(f"Multiclass eta shape mismatch {model} {key}: {eta_full.shape}")
                        arrays[f"eta__{seed}__{cond_name}__{model}"] = eta_full.astype(np.float64)
                        probs = m.probs_from_eta(eta_full, K)
                        nll_obs = m.nll_obs_from_eta(eta_full, y_eval, K)
                        met = c.summary_metrics(nll_obs, y_eval, probs)
                        # Norms/params mirroring pipeline record().
                        if model in ("U1", "U2") and fit["kind"] == "shared":
                            coef = np.asarray(fit["coef_add"], dtype=np.float64)
                            norms = {"additive_l2_norm": float(np.linalg.norm(coef)),
                                     "interaction_l2_norm": 0.0,
                                     "shared_l2_norm": float(np.linalg.norm(coef))}
                        else:
                            norms = m.coefficient_norms(fit, d)
                        # Effective df exactly as frozen A2-S4 pipeline.
                        edf = None
                        if K == 2:
                            if model == "U1":
                                edf = m.binary_effective_df(fit, X=tr["Z1"], lam_add=float(sel["U1"]["lambda"]), d=d)
                            elif model == "U2":
                                edf = m.binary_effective_df(fit, X=tr["Z2"], lam_add=float(sel["U2"]["lambda"]), d=d)
                            elif model == "A" or (model == "F" and sel["F"]["family"] == "A"):
                                edf = m.binary_effective_df(fit, X=tr["XA"], lam_add=float(sel["A"]["lambda"]), d=d)
                            elif model == "B" or (model == "F" and sel["F"]["family"] == "B"):
                                edf = m.binary_effective_df(fit, X=tr["XB"], lam_add=float(sel["B"]["lambda"]), d=d)
                            elif model in ("C", "D"):
                                ms = sel[model]
                                if fit["kind"] == "shared":
                                    design = "XA" if (model == "C" and math.isinf(float(ms["lambda_int"]))) else "XB"
                                    edf = m.binary_effective_df(fit, X=tr[design], lam_add=float(ms["lambda_add"]), d=d)
                                else:
                                    edf = m.binary_effective_df(fit, XB=tr["XB"], d=d,
                                                                lam_add=float(ms["lambda_add"]),
                                                                lam_int=float(ms["lambda_int"]))
                            elif model == "A_matched" or (model == "F_matched" and sel["F_matched"]["family"] == "A"):
                                edf = m.binary_effective_df(fit, X=tr["XA"], lam_add=float(sel["A_matched"]["lambda"]), d=d)
                            elif model == "B_matched" or (model == "F_matched" and sel["F_matched"]["family"] == "B"):
                                edf = m.binary_effective_df(fit, X=tr["XB"], lam_add=float(sel["B_matched"]["lambda"]), d=d)
                        # Components for B/C/D.
                        if model in dc.MECHANISM_MODELS:
                            comp = _fit_components(fit, d, K, ev["XA"], ev["Xint"])
                            # Full eta consistency check with stored prediction.
                            if K == 2:
                                if not np.allclose(comp["eta_full"], eta_full, rtol=0, atol=1e-12):
                                    raise RuntimeError(f"Component full eta mismatch {model} {key}")
                            else:
                                if not np.allclose(comp["eta_full"], eta_full, rtol=0, atol=1e-10):
                                    raise RuntimeError(f"Component full eta mismatch {model} {key}")
                            arrays[f"noint_eta__{seed}__{cond_name}__{model}"] = comp["eta_no_int"].astype(np.float64)
                            arrays[f"add_cent__{seed}__{cond_name}__{model}"] = comp["add_cent"].astype(np.float64)
                            arrays[f"int_cent__{seed}__{cond_name}__{model}"] = comp["int_cent"].astype(np.float64)
                            arrays[f"intercept_cent__{seed}__{cond_name}__{model}"] = comp["intercept_cent"].astype(np.float64)
                        # Compare recovery fit metrics against source aggregate row (full parity is
                        # independently recomputed in the separate parity verifier).
                        orow = orig_rows[(seed, task, d, budget, model)]
                        for mk in max_metric_diff:
                            max_metric_diff[mk] = max(max_metric_diff[mk], abs(float(met[mk]) - float(orow[mk])))
                        model_meta.append({
                            "seed": seed, "task": task, "dim": d, "budget": budget, "condition": cond_name,
                            "model": model, "K": K, "n_eval": n_eval,
                            "nll_mean": float(met["nll_mean"]), "brier": float(met["brier"]),
                            "accuracy": float(met["accuracy"]), "balanced_accuracy": float(met["balanced_accuracy"]),
                            "ece_10bin": float(met["ece_10bin"]),
                            "selected": sel.get(model),
                            "design_key": design_key,
                            "fit_kind": fit["kind"], "p_add": int(fit["p_add"]), "p_int": int(fit["p_int"]),
                            "solver_used": fit.get("solver_used", "unknown"),
                            "fallback_single_class": bool(fit.get("fallback_single_class", False)),
                            "n_iter": int(fit.get("n_iter", 0)),
                            "grad_inf": float(fit.get("grad_inf", float("nan"))),
                            "additive_l2_norm": float(norms["additive_l2_norm"]),
                            "interaction_l2_norm": float(norms["interaction_l2_norm"]),
                            "parameter_count": int(m.parameter_count(fit, d)),
                            "effective_df": (None if edf is None else float(edf)),
                            "eta_sha256": _arr_sha(eta_full),
                        })
                    fit_cache_summary.append({
                        "seed": seed, "task": task, "dim": d, "budget": budget,
                        "fits_executed": counter["fits"], "unique_shared_fits": len(shared_cache),
                        "unique_separate_fits": len(sep_cache),
                    })
        print(f"seed {seed} recovered", flush=True)

    # Save private prediction arrays uncompressed (fast, under 1 GiB cap).
    npz_path = pred_dir / "predictions_private_v1.npz"
    np.savez(npz_path, **arrays)
    npz_sha = dc.sha_file(npz_path)
    npz_size = npz_path.stat().st_size
    meta = {
        "schema_version": "paper_a_a2s4d_recovered_predictions_meta_v1",
        "date": "2026-12-22",
        "starting_head": dc.EXPECTED_HEAD,
        "official_synthetic_benchmark_only": True,
        "diagnostic_config_sha256": cfg_sha,
        "protocol_freeze_receipt_sha256": dc.sha_file(dc.diagnostic_freeze_receipt_path()),
        "source_receipt_hashes": source_cfg_sha,
        "source_private_results_sha256": src_sha,
        "npz_path_relative": "predictions_v1/predictions_private_v1.npz",
        "npz_sha256": npz_sha,
        "npz_bytes": int(npz_size),
        "n_array_keys": int(len(arrays)),
        "n_models_total": int(len(dc.RECOVERED_MODELS) * 80),
        "n_condition_runs": 80,
        "n_fits_executed_sum": int(sum(x["fits_executed"] for x in fit_cache_summary)),
        "split_hash_checks": split_hash_checks,
        "pca_checks_count": len(pca_checks),
        "pca_checks_all_passed": all(x["pca_hash_match"] for x in pca_checks),
        "model_meta": model_meta,
        "fit_cache_summary": fit_cache_summary,
        "max_metric_diff_vs_source_receipt": {k: float(v) for k, v in max_metric_diff.items()},
        "fit_meta_field": "model_meta[].selected; exact selected values copied from frozen source receipt",
        "recovery_wall_s": float(time.time() - t0),
        "recovery_cpu_s": float(time.process_time() - tc0),
        "note": "Private predictions not committed; public parity verifier independently recomputes metrics from this npz.",
    }
    meta_path = pred_dir / "predictions_metadata_private_v1.json"
    dc.write_json(meta_path, meta)
    print(json.dumps({
        "npz_sha256": npz_sha, "npz_bytes": npz_size,
        "n_models_total": meta["n_models_total"], "n_fits_executed_sum": meta["n_fits_executed_sum"],
        "max_metric_diff_vs_source_receipt": meta["max_metric_diff_vs_source_receipt"],
        "metadata_sha256": dc.sha_file(meta_path),
        "wall_s": meta["recovery_wall_s"], "cpu_s": meta["recovery_cpu_s"],
    }, indent=2))


if __name__ == "__main__":
    main()
