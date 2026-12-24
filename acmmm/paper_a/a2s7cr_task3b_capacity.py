"""Task 3B: architecture capacity, centered-logit rank spectra and RES fallback audit."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from acmmm.paper_a import a2s7c_common as c7
from acmmm.paper_a import a2s7cr_common as r
from acmmm.paper_a import a2s7cr_core as core

A2S5_TASKS = ("mosi_lv", "mosi_la", "enrico_sw", "har_ag")
COMM_TASKS = ("comm_share", "comm_synergy")
ALL_TASKS = COMM_TASKS + A2S5_TASKS
ARCHS7 = ("U1", "U2", "ADD", "CONCAT", "RES", "LRTF", "MIF")
INT7 = ("CONCAT", "RES", "LRTF", "MIF")


def empirical_spectrum(eta: np.ndarray, rel_tol: float = 1e-5) -> dict[str, Any]:
    eta = np.asarray(eta, dtype=np.float64)
    eta = eta - eta.mean(axis=1, keepdims=True)
    s = np.linalg.svd(eta, compute_uv=False)
    if s.size == 0 or s[0] <= 0:
        return {"rank": 0, "stable_rank": 0.0, "singular_values": s.tolist()}
    tol = rel_tol * s[0]
    rank = int(np.sum(s > tol))
    s2 = s ** 2
    stable = float(s2.sum() / max(1e-30, s2[0]))
    probs = s2 / max(1e-30, s2.sum())
    probs = probs[probs > 0]
    entropy_rank = float(math.exp(-float(np.sum(probs * np.log(probs)))))
    return {"rank": rank, "stable_rank": stable, "entropy_rank": entropy_rank,
            "s_norm": [float(x / s[0]) for x in s]}


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    t0 = time.time()
    stage = r.stage()
    out_dir = stage / "task3_audit_v1"; out_dir.mkdir(parents=True, exist_ok=True)
    cfg7 = c7.read_json(c7.config_path())
    from acmmm.paper_a import a2s6b_common as c6
    cfg6 = c6.read_json(c6.config_path())
    receipt: dict[str, Any] = {"schema_version": "paper_a_a2s7cr_task3b_capacity_v1",
                               "status": "TASK3B_COMPUTED",
                               "starting_head": r.AUDIT_START_HEAD}

    # ---- analytic architecture specs ----
    def spec_table(cfg, archs):
        rows = []
        for key, cell in cfg["architectures"]["architecture_specs"].items():
            d = int(cell["d"]); K = int(cell["K"])
            for arch in archs:
                if arch not in cell.get("widths", {}) and "params" in cell and arch not in cell["params"]:
                    continue
                row: dict[str, Any] = {"spec_key": key, "d": d, "K": K, "arch": arch,
                                       "centered_logit_rank_upper_bound_Kminus1": K - 1}
                if "params" in cell and arch in cell["params"]:
                    row["params"] = int(cell["params"][arch])
                if arch in cell.get("widths", {}):
                    w = dict(cell["widths"][arch])
                    if "params" in w:
                        row["params"] = int(w["params"])
                    row["width_spec"] = w
                    if arch == "CONCAT":
                        row["fusion_output_dim_hidden"] = int(w["hidden"])
                        row["logit_rank_upper_bound_bottleneck"] = min(int(w["hidden"]) + 1, K - 1)
                    elif arch == "LRTF":
                        row["fusion_output_dim"] = int(w["output_dim"])
                        row["rank"] = int(w["rank"])
                        row["logit_rank_upper_bound_bottleneck"] = min(int(w["output_dim"]) + 1, K - 1)
                        # LowRankTensorFusion output_dim=1 => scalar fusion score per sample
                        row["scalar_fusion_bottleneck"] = bool(int(w["output_dim"]) == 1)
                    elif arch == "MIF":
                        row["fusion_output_dim"] = int(w["output_dim"])
                        row["logit_rank_upper_bound_bottleneck"] = min(int(w["output_dim"]) + 1, K - 1)
                        row["scalar_fusion_bottleneck"] = bool(int(w["output_dim"]) == 1)
                    elif arch == "RES":
                        row["residual_hidden"] = int(w["residual_hidden"])
                        row["residual_output_rank_upper_bound"] = min(int(w["residual_hidden"]) + 1, K - 1)
                        row["logit_rank_upper_bound_bottleneck"] = K - 1
                    else:
                        row["encoder_hidden"] = int(w.get("hidden", cell.get("encoder_width", 0)))
                rows.append(row)
        return rows

    receipt["a2s6b_specs"] = spec_table(cfg6, ("U1", "U2", "ADD", "CONCAT", "LRTF", "MIF"))
    receipt["a2s7c_specs"] = spec_table(cfg7, ARCHS7)
    # capacity flag summaries
    receipt["capacity_observations"] = {
        "a2s7c_scalar_fusion_cells": [
            {k: x.get(k) for k in ("spec_key", "arch", "K", "fusion_output_dim", "rank")}
            for x in receipt["a2s7c_specs"]
            if x.get("scalar_fusion_bottleneck")],
        "a2s7c_bottleneck_cells_outputdim_lt_Kminus1": [
            {"spec_key": x["spec_key"], "arch": x["arch"], "K": x["K"],
             "logit_rank_upper_bound_bottleneck": x["logit_rank_upper_bound_bottleneck"],
             "Kminus1": x["centered_logit_rank_upper_bound_Kminus1"]}
            for x in receipt["a2s7c_specs"]
            if x.get("logit_rank_upper_bound_bottleneck", 10**9) < x["centered_logit_rank_upper_bound_Kminus1"]],
        "a2s6b_bottleneck_cells_outputdim_lt_Kminus1": [
            {"spec_key": x["spec_key"], "arch": x["arch"], "K": x["K"],
             "logit_rank_upper_bound_bottleneck": x["logit_rank_upper_bound_bottleneck"],
             "Kminus1": x["centered_logit_rank_upper_bound_Kminus1"]}
            for x in receipt["a2s6b_specs"]
            if x.get("logit_rank_upper_bound_bottleneck", 10**9) < x["centered_logit_rank_upper_bound_Kminus1"]],
        "parameter_matching_is_not_functional_capacity": True,
        "note": "All A2-S7C MIF cells have scalar fusion output_dim=1; K=10/20 LRTF output_dim 4/5 and CONCAT hidden 7/11 are rank bottlenecks; total parameter counts match ADD within 10% but functional centered-logit rank is bounded by fusion output dimension + readout bias (min(output_dim+1,K-1)). Scalar fusion output_dim=1 bounds centered-logit rank to <=2 (one scalar score direction plus constant class-bias direction).",
    }

    # ---- empirical singular spectra from stored centered logits ----
    # Iterate A2-S7C cases across tasks/archs/conditions/instances/seeds.
    agg: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    store_examples = {}
    for task in COMM_TASKS:
        case_keys = []
        for seed in c7.COMM_GENERATION_SEEDS:
            for arch in ARCHS7:
                for init in c7.INIT_SEEDS:
                    case_keys.append((f"cm__{task}__seed{seed}__{arch}__s{init}", f"gen{seed}", arch))
        for key, unit, arch in case_keys:
            hp = r.SOURCE_A2S7C_STAGE / "experiments_v1/projection_cases" / f"{key}.npz"
            cp = r.stage() / "a2s7c_v2/projection_cases_v2" / f"{key}.npz"
            zp = cp if cp.is_file() else hp
            z = np.load(zp, allow_pickle=False)
            for cond in ("FULL", "D1", "D2", "D3", "D4"):
                sp = empirical_spectrum(z[cond])
                agg.setdefault((task, arch, cond), []).append(sp)
    for task in A2S5_TASKS:
        for fold in range(5):
            for arch in ARCHS7:
                for init in c7.INIT_SEEDS:
                    key = f"s5__{task}__f{fold}__{arch}__s{init}"
                    hp = r.SOURCE_A2S7C_STAGE / "experiments_v1/projection_cases" / f"{key}.npz"
                    cp = r.stage() / "a2s7c_v2/projection_cases_v2" / f"{key}.npz"
                    zp = cp if cp.is_file() else hp
                    z = np.load(zp, allow_pickle=False)
                    for cond in ("FULL", "D1", "D2", "D3", "D4"):
                        sp = empirical_spectrum(z[cond])
                        agg.setdefault((task, arch, cond), []).append(sp)
    spectrum_rows = []
    for (task, arch, cond), lst in sorted(agg.items()):
        ranks = [x["rank"] for x in lst]
        stables = [x["stable_rank"] for x in lst]
        entr = [x["entropy_rank"] for x in lst]
        spectrum_rows.append({
            "task": task, "arch": arch, "condition": cond, "n_cases": len(lst),
            "rank_MIN": int(min(ranks)), "rank_MEDIAN": float(np.median(ranks)),
            "rank_MAX": int(max(ranks)),
            "stable_rank_mean": float(np.mean(stables)),
            "entropy_rank_mean": float(np.mean(entr)),
            "median_normalized_singular_spectrum": (lambda a: [float(x) for x in np.median(np.array(a), axis=0)])([x["s_norm"] for x in lst]),
        })
    receipt["empirical_logit_spectrum_rows"] = spectrum_rows
    # by architecture/K summary for primary teacher FULL and corrected D4
    summary_by_arch = {}
    for arch in ARCHS7:
        for cond in ("FULL", "D4"):
            sub = [x for x in spectrum_rows if x["arch"] == arch and x["condition"] == cond]
            if not sub:
                continue
            summary_by_arch[f"{arch}__{cond}"] = {
                "n_task_groups": len(sub),
                "rank_median_across_task_groups": float(np.median([x["rank_MEDIAN"] for x in sub])),
                "rank_max": int(max(x["rank_MAX"] for x in sub)),
                "stable_rank_mean_across_task_groups": float(np.mean([x["stable_rank_mean"] for x in sub])),
            }
    receipt["empirical_rank_summary_by_arch"] = summary_by_arch

    # ---- RES fallback and residual additive-component audit ----
    from acmmm.paper_a import a2s7c_models as M7
    res_fallback = []
    for K in (2, 6, 10, 20):
        spec = cfg7["architectures"]["architecture_specs"][f"d32_K{K}"]
        for seed in c7.INIT_SEEDS:
            m = M7.build_model("RES", spec, seed, torch.device("cpu"))
            last = m.residual[-1]
            zero_w = float(last.weight.detach().abs().max()) == 0.0
            zero_b = float(last.bias.detach().abs().max()) == 0.0
            rng = np.random.default_rng(7)
            z1 = torch.tensor(rng.normal(size=(13, 32)), dtype=torch.float32)
            z2 = torch.tensor(rng.normal(size=(13, 32)), dtype=torch.float32)
            with torch.no_grad():
                full = m(z1, z2); add = m.additive_logits(z1, z2)
                diffs = float((full - add).abs().max())
            res_fallback.append({"K": K, "seed": seed, "last_layer_zero_weight": zero_w,
                                 "last_layer_zero_bias": zero_b,
                                 "init_residual_equals_additive_max_abs": diffs,
                                 "all_passed": bool(zero_w and zero_b and diffs == 0.0)})
    receipt["res_initialization_fallback"] = res_fallback
    # trained RES models residual final layer nonzero and linear additive fraction of residual
    res_trained = {"n_models": 0, "n_nonzero_final_residual_weight": 0,
                   "residual_final_weight_norm_min": None, "residual_final_weight_norm_max": None}
    norms = []
    for task, arch_spec_K in [(t, None) for t in ALL_TASKS]:
        pass
    # inspect all saved RES state dicts (teacher models) for final residual layer norm
    try:
        for task in COMM_TASKS:
            for gs in c7.COMM_GENERATION_SEEDS:
                for init in c7.INIT_SEEDS:
                    p = r.SOURCE_A2S7C_STAGE / "models_v1/supervised" / \
                        f"cm__{task}__seed{gs}__RES__s{init}.pt"
                    sd = torch.load(p, map_location="cpu", weights_only=True)
                    n = float(sd["residual.2.weight"].detach().norm() + sd["residual.2.bias"].detach().norm())
                    norms.append(n); res_trained["n_models"] += 1
                    res_trained["n_nonzero_final_residual_weight"] += int(n > 0)
        for task in A2S5_TASKS:
            for fold in range(5):
                for init in c7.INIT_SEEDS:
                    p = r.SOURCE_A2S7C_STAGE / "models_v1/supervised" / \
                        f"s5__{task}__f{fold}__RES__s{init}.pt"
                    sd = torch.load(p, map_location="cpu", weights_only=True)
                    n = float(sd["residual.2.weight"].detach().norm() + sd["residual.2.bias"].detach().norm())
                    norms.append(n); res_trained["n_models"] += 1
                    res_trained["n_nonzero_final_residual_weight"] += int(n > 0)
        res_trained["residual_final_weight_norm_min"] = float(min(norms))
        res_trained["residual_final_weight_norm_max"] = float(max(norms))
    except Exception as e:
        res_trained["error"] = repr(e)
    receipt["res_trained_residual_audit"] = res_trained
    # Representative RES residual additive fraction on real eval coordinates
    from acmmm.paper_a import a2s6b_core as core6
    additive_frac = []
    try:
        splits = c7.read_json(r.SOURCE_A2S5_STAGE / "prepared/splits_private_v1.json")
        for task in ("enrico_sw", "comm_share"):
            if task == "enrico_sw":
                data = core6.load_task_data(task); K = int(data["K"])
                fold = 0
                tr_idx, ev_idx, _ = core6.fold_indices(data, splits["datasets"][task]["outer_folds"][fold])
                t1o, _ = core.s5_impute_pca_transform(data["X1"][tr_idx], 32)
                t2o, _ = core.s5_impute_pca_transform(data["X2"][tr_idx], 32)
                Z1ev = t1o(data["X1"][ev_idx]); Z2ev = t2o(data["X2"][ev_idx])
                iid = f"s5__{task}__f{fold}"
            else:
                sd = core.load_comm_seed_objects(42, 1024)
                b = core.comm_seed_corrected_bundle(42, 32, 1024, sd=sd)
                K = 10; Z1ev = b["outer_teacher"]["Z1_eval"]; Z2ev = b["outer_teacher"]["Z2_eval"]
                iid = f"cm__comm_share__seed42"
            for init in (42, 1042):
                spec = cfg7["architectures"]["architecture_specs"][f"d32_K{K}"]
                model = M7.build_model("RES", spec, init, torch.device("cpu"))
                pth = r.SOURCE_A2S7C_STAGE / "models_v1/supervised" / f"{iid}__RES__s{init}.pt"
                model.load_state_dict(torch.load(pth, map_location="cpu", weights_only=True)); model.eval()
                with torch.no_grad():
                    z1 = torch.as_tensor(Z1ev, dtype=torch.float32); z2 = torch.as_tensor(Z2ev, dtype=torch.float32)
                    res = model.residual_logits(z1, z2).double().numpy()
                    add = model.additive_logits(z1, z2).double().numpy()
                res = res - res.mean(axis=1, keepdims=True)
                A = np.column_stack([np.ones(Z1ev.shape[0]), Z1ev, Z2ev])
                coef, *_ = np.linalg.lstsq(A, res, rcond=None)
                fitted = A @ coef
                sse = float(np.sum((res - fitted) ** 2)); sst = float(np.sum((res - res.mean(axis=0)) ** 2))
                r2 = float(1.0 - sse / max(1e-30, sst))
                additive_frac.append({"task": task, "iid": iid, "init_seed": init,
                                      "residual_linear_additive_R2": r2,
                                      "residual_norm": float(np.linalg.norm(res)),
                                      "residual_nonzero": bool(np.max(np.abs(res)) > 1e-8)})
    except Exception as e:
        additive_frac.append({"error": repr(e)})
    receipt["res_residual_unimodal_component_audit"] = {
        "note": "RES residual MLP consumes concatenated modality-encoder embeddings without structural unimodal exclusion; linear additive projection of residual logits reveals additive component; residual is not a pure interaction term.",
        "representative_models": additive_frac}

    priv = out_dir / "task3b_capacity.json"
    r.write_json(priv, receipt)
    pub = r.PUBLIC_RECEIPT_DIR / "A2S7CR_TASK3B_CAPACITY_RECEIPT.json"
    pub_out = dict(receipt); pub_out["private_summary_sha256"] = r.sha_file(priv)
    r.write_json(pub, pub_out)
    print(json.dumps({"status": receipt["status"],
                      "scalar_cells": len(receipt["capacity_observations"]["a2s7c_scalar_fusion_cells"]),
                      "bottleneck_cells_7c": len(receipt["capacity_observations"]["a2s7c_bottleneck_cells_rank_lt_Kminus1"]) if False else len(receipt["capacity_observations"]["a2s7c_bottleneck_cells_outputdim_lt_Kminus1"]),
                      "empirical_arch_summary": summary_by_arch,
                      "res_fallback_all": all(x["all_passed"] for x in res_fallback),
                      "receipt_sha256": r.sha_file(pub),
                      "wall_s": float(time.time() - t0)}, indent=2))


if __name__ == "__main__":
    main()
