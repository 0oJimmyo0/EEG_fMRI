"""A2-S7C Task 3 statistical analysis: L/U/G, reversals, KL decomposition, strata."""

from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from acmmm.paper_a import a2s7c_common as c
from acmmm.paper_a import a2s7c_core as core
from acmmm.paper_a import a2s7cr2_common as r

PRACTICAL = c.PRACTICAL
# Multiplicity families (pre-specified in frozen config):
M_SIMULTANEOUS = 2 * len(c.ALL_TASKS) * len(c.INTERACTION_ARCHS) * len(c.PROJECTIONS)  # 192
M_GAP = len(c.ALL_TASKS) * len(c.INTERACTION_ARCHS) * len(c.PROJECTIONS)  # 96
M_D4 = len(c.ALL_TASKS) * len(c.INTERACTION_ARCHS) * 3  # 72
M_KL = 2 * len(c.ALL_TASKS) * len(c.INTERACTION_ARCHS) * len(c.PROJECTIONS)  # 192
M_STRATA = 4 * len(c.ALL_TASKS) * len(c.INTERACTION_ARCHS) * len(c.PROJECTIONS)  # 384


def _row_safe(diffs: np.ndarray, M: int | None, practical: bool = True) -> dict[str, Any]:
    d = np.asarray(diffs, dtype=np.float64)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return {"n_units": 0, "mean": None, "sd": None, "se": None, "df": None,
                "ci95_unadjusted": [None, None], "ci95_adjusted": [None, None],
                "M": M, "ci_sign_support": "NO_UNITS", "practical_positive": False,
                "practical_negative": False, "practical_positive_supported": False,
                "practical_negative_supported": False}
    if d.size == 1:
        return {"n_units": 1, "mean": float(d[0]), "sd": None, "se": None, "df": 0,
                "ci95_unadjusted": [None, None], "ci95_adjusted": [None, None],
                "M": M, "ci_sign_support": "INSUFFICIENT_UNITS",
                "practical_positive": bool(d[0] >= PRACTICAL),
                "practical_negative": bool(d[0] <= -PRACTICAL),
                "practical_positive_supported": False,
                "practical_negative_supported": False}
    return core.paired_row(d, M, practical=practical, margin=PRACTICAL)


def _adj_bounds(row: dict[str, Any], M: int | None) -> list[float] | None:
    if M is None:
        return row.get("ci95_unadjusted")
    b = row.get("ci95_adjusted")
    if b is None or b[0] is None:
        return None
    return b


def _classify_disagreement(L_row: dict[str, Any], U_row: dict[str, Any], M: int | None) -> dict[str, Any]:
    lo_L, hi_L = (_adj_bounds(L_row, M) or [None, None])
    lo_U, hi_U = (_adj_bounds(U_row, M) or [None, None])
    strict = bool(lo_L is not None and lo_U is not None and lo_L > 0 and hi_U < 0)
    practical = bool(strict and L_row["mean"] is not None and U_row["mean"] is not None and
                     L_row["mean"] >= PRACTICAL and U_row["mean"] <= -PRACTICAL)
    opposite = bool(lo_U is not None and hi_L is not None and
                    U_row["mean"] > 0 and L_row["mean"] < 0 and lo_U > 0 and hi_L < 0)
    return {"strict_simultaneous_disagreement_supported": strict,
            "practical_both_supported": practical,
            "opposite_direction_supported": opposite}


def _classify_gap(row: dict[str, Any], M: int | None) -> str:
    b = _adj_bounds(row, M)
    if row["mean"] is None or b is None or b[0] is None:
        return "INCONCLUSIVE_OR_INSUFFICIENT"
    lo, hi = b
    if row["mean"] >= PRACTICAL and lo > 0:
        return "PRACTICAL_POSITIVE_GAP"
    if row["mean"] <= -PRACTICAL and hi < 0:
        return "PRACTICAL_NEGATIVE_GAP"
    return "INCONCLUSIVE"


def _load_supervised_meta(stage: Path, freeze_hash: str) -> dict[tuple[str, str, int], dict[str, Any]]:
    out = {}
    for p in (stage / "experiments_v1/supervised_meta").glob("*__model.json"):
        m = c.read_json(p)
        if m.get("instance_id", "").startswith("cm__"):
            continue
        if m.get("status") == "complete" and m.get("freeze_hash") == freeze_hash:
            out[(m["instance_id"], m["arch"], int(m["init_seed"]))] = m
    for p in (r.stage() / "comm_v2/supervised_meta_v2").glob("*__model.json"):
        m = c.read_json(p)
        if (m.get("status") == "complete" and m.get("correction_version") == r.CORRECTION_VERSION
                and m.get("instance_id", "").startswith("cm__")):
            out[(m["instance_id"], m["arch"], int(m["init_seed"]))] = m
    return out


def _load_selection(stage: Path) -> dict[tuple[str, str], dict[str, Any]]:
    out = {}
    for p in (stage / "experiments_v1/supervised_selection").glob("*__selection.json"):
        m = c.read_json(p)
        if m.get("instance_id", "").startswith("cm__"):
            continue
        out[(m["instance_id"], m["arch"])] = m
    for p in (r.stage() / "comm_v2/selection_v2").glob("*__selection.json"):
        m = c.read_json(p)
        if m.get("status") == "complete" and m.get("selection_kind") == "corrected_v2":
            out[(m["instance_id"], m["arch"])] = m
    return out


def _task_units_and_labels(stage: Path, task: str) -> dict[str, Any]:
    if task in c.A2S5_TASKS:
        d = core.load_a2s5_task(task)
        y_all = d["y"]; gs_all = d["groups"].astype(str)
        splits = core.load_a2s5_splits()
        instance_ids = [f"s5__{task}__f{f}" for f in range(c.OUTER_FOLDS)]
        unit_names = sorted(set(gs_all.tolist()))
        unit_idx = {g: i for i, g in enumerate(unit_names)}
        unit_inst = np.full(len(unit_names), -1, dtype=np.int64)
        y_by_inst = {}; groups_by_inst = {}; rows_by_inst = {}
        for f in range(c.OUTER_FOLDS):
            sf = splits["datasets"][task]["outer_folds"][f]
            _, ev_idx, _ = core.a2s5_fold_indices(d, sf, c.A2S5_BUDGET)
            yev = y_all[ev_idx]; gev = gs_all[ev_idx]
            iid = instance_ids[f]
            y_by_inst[iid] = yev
            codes, counts = np.unique(gev, return_counts=True)
            for code, cnt in zip(codes.tolist(), counts.tolist()):
                unit_inst[unit_idx[code]] = f
            rows_by_inst[iid] = gev
            groups_by_inst[iid] = gev
        return {"domain": "a2s5", "task": task, "K": int(d["K"]),
                "instance_ids": instance_ids, "instance_unit": {iid: i for i, iid in enumerate(instance_ids)},
                "unit_names": unit_names, "unit_idx": unit_idx, "unit_instance": unit_inst,
                "y_by_inst": y_by_inst, "groups_by_inst": groups_by_inst,
                "group_names_by_inst": {iid: np.unique(groups_by_inst[iid]).tolist() for iid in instance_ids}}
    # CoMM: each generation seed is an independent unit.
    labels: dict[str, np.ndarray] = {}
    for seed in c.COMM_GENERATION_SEEDS:
        fpath = c.SOURCE_A2S4_STAGE / "features" / f"seed{seed}" / "resnet18_imagenet1k_v1_pooled_features.npz"
        z = np.load(fpath, allow_pickle=False)
        eshape = np.asarray(z["test_shape"], dtype=np.int64)
        etex = np.asarray(z["test_texture"], dtype=np.int64)
        ecol = np.asarray(z["test_color"], dtype=np.int64)
        epairs = np.argwhere(eshape[:, None] == eshape[None, :]).astype(np.int64)
        perm = np.random.default_rng(int(seed)).permutation(10).astype(np.int64)
        pset = {(int(t), int(perm[t])) for t in range(10)}
        labels[f"cm__comm_share__seed{seed}"] = eshape[epairs[:, 0]].astype(np.int64)
        labels[f"cm__comm_synergy__seed{seed}"] = np.array(
            [1 if (int(etex[i]), int(ecol[j])) in pset else 0 for i, j in epairs], dtype=np.int64)
    instance_ids = [f"cm__{task}__seed{s}" for s in c.COMM_GENERATION_SEEDS]
    unit_names = [f"seed{s}" for s in c.COMM_GENERATION_SEEDS]
    unit_idx = {u: i for i, u in enumerate(unit_names)}
    K = 10 if task == "comm_share" else 2
    unit_inst = np.arange(len(unit_names), dtype=np.int64)
    return {"domain": "comm", "task": task, "K": int(K),
            "instance_ids": instance_ids,
            "instance_unit": {iid: i for i, iid in enumerate(instance_ids)},
            "unit_names": unit_names, "unit_idx": unit_idx, "unit_instance": unit_inst,
            "y_by_inst": {iid: labels[iid] for iid in instance_ids},
            "groups_by_inst": {iid: np.full(labels[iid].size, unit_names[i], dtype=object)
                               for i, iid in enumerate(instance_ids)}}


def _metrics_mean(metric_list: list[dict[str, Any]]) -> dict[str, Any]:
    keys = ["nll_mean_obs", "accuracy", "balanced_accuracy", "brier", "ece_10bin",
            "auroc", "average_precision", "auroc_ovr_macro", "average_precision_ovr_macro",
            "calibration_intercept", "calibration_slope"]
    out = {}
    for k in keys:
        vals = [float(m[k]) for m in metric_list if m.get(k) is not None and math.isfinite(float(m[k]))]
        out[k] = float(np.mean(vals)) if vals else None
    return out


def main() -> None:
    t0 = time.time()
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    cfg = c.read_json(c.config_path())
    freeze = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S7C_PROTOCOL_FREEZE_RECEIPT.json")
    if freeze.get("status") != "A2S7C_PROTOCOL_FROZEN_BEFORE_TRAINING_OR_PROJECTION_OUTCOMES" or not freeze.get("all_checks_passed"):
        raise RuntimeError("protocol freeze invalid")
    if c.sha_file(c.config_path()) != freeze["frozen_config_sha256"]:
        raise RuntimeError("config hash mismatch")
    freeze_hash = freeze["frozen_config_sha256"]
    train_rec = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S7C_ARCHITECTURE_TRAINING_RECEIPT.json")
    proj_rec = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S7C_PROJECTION_COMPUTATION_RECEIPT.json")
    if train_rec.get("status") != "A2S7C_ARCHITECTURES_TRAINED" or proj_rec.get("status") != "A2S7C_PROJECTIONS_COMPUTED":
        raise RuntimeError("training/projection incomplete")
    stage = c.stage()
    case_dir = stage / "experiments_v1/projection_cases"
    metas = _load_supervised_meta(stage, freeze_hash)
    sels = _load_selection(stage)
    max_epochs = int(cfg["training"]["max_epochs"])
    init_seeds = [int(x) for x in cfg["design"]["init_seeds"]]

    task_results: dict[str, Any] = {}
    metrics_rows: list[dict[str, Any]] = []
    cell_rows: list[dict[str, Any]] = []
    gap_rows: list[dict[str, Any]] = []
    kl_rows: list[dict[str, Any]] = []
    contrast_rows: list[dict[str, Any]] = []
    strata_LG_rows: list[dict[str, Any]] = []
    strata_U_rows: list[dict[str, Any]] = []
    quality_rows: list[dict[str, Any]] = []
    max_g_identity_err = 0.0
    max_kl_identity_err = 0.0
    n_cases_loaded = 0
    max_teacher_meta_eval_sha_mismatch = 0

    for task in c.ALL_TASKS:
        tinfo = _task_units_and_labels(stage, task)
        K = int(tinfo["K"]); n_units = len(tinfo["unit_names"])
        instance_ids = tinfo["instance_ids"]
        unit_instance = tinfo["unit_instance"]
        # Teacher-quality flags from training-only inner-CV selection records.
        flags: dict[tuple[str, str], dict[str, Any]] = {}
        unit_comp: dict[str, np.ndarray] = {}
        unit_unstable: dict[str, np.ndarray] = {}
        for arch in c.ARCHS:
            comp = np.zeros(n_units, dtype=bool); unst = np.zeros(n_units, dtype=bool)
            val_means = []; val_ranges = []; add_means = []
            for inst_pos, iid in enumerate(instance_ids):
                add_sel = sels[(iid, "ADD")]
                sel = sels[(iid, arch)]
                q = core.teacher_quality_flags(sel, add_sel, max_epochs)
                flags[(iid, arch)] = q
                add_means.append(q["add_val_nll_mean"])
                val_means.append(q["teacher_val_nll_mean"]); val_ranges.append(q["teacher_val_nll_range"])
                mask = unit_instance == inst_pos
                comp[mask] = q["competitive"]; unst[mask] = q["unstable"]
            unit_comp[arch] = comp; unit_unstable[arch] = unst
            quality_rows.append({
                "task": task, "arch": arch, "n_instances": len(instance_ids),
                "n_units": n_units,
                "n_competitive_instances": int(sum(flags[(iid, arch)]["competitive"] for iid in instance_ids)),
                "n_unstable_instances": int(sum(flags[(iid, arch)]["unstable"] for iid in instance_ids)),
                "fraction_units_competitive": float(np.mean(comp)),
                "fraction_units_unstable": float(np.mean(unst)),
                "teacher_val_nll_mean": float(np.mean(val_means)),
                "teacher_val_nll_range_mean": float(np.mean(val_ranges)),
                "add_val_nll_mean": float(np.mean(add_means)),
            })
        # Unit losses (seed-averaged) and seed-resolved losses; KL/alignment unit means.
        loss: dict[str, dict[str, np.ndarray]] = {a: {} for a in c.ARCHS}
        loss_seed: dict[str, dict[str, np.ndarray]] = {a: {} for a in c.ARCHS}
        kl_u: dict[str, dict[str, np.ndarray]] = {a: {} for a in c.ARCHS}
        align_u: dict[str, dict[str, np.ndarray]] = {a: {} for a in c.ARCHS}
        task_metric_acc: dict[tuple[str, str], list[dict[str, Any]]] = {}

        for arch in c.ARCHS:
            seed_loss = {cond: np.full((len(init_seeds), n_units), np.nan) for cond in c.CONDS}
            seed_kl = {P: np.full((len(init_seeds), n_units), np.nan) for P in c.PROJECTIONS}
            seed_al = {P: np.full((len(init_seeds), n_units), np.nan) for P in c.PROJECTIONS}
            # for pooled observation metrics (A2-S5 concatenated OOF; CoMM per-seed mean)
            concat_logits = {cond: {si: [] for si in range(len(init_seeds))} for cond in c.CONDS}
            concat_y = {si: [] for si in range(len(init_seeds))}
            comm_metrics = {cond: [] for cond in c.CONDS}
            for inst_pos, iid in enumerate(instance_ids):
                yev = np.asarray(tinfo["y_by_inst"][iid], dtype=np.int64)
                gev = np.asarray(tinfo["groups_by_inst"][iid]).astype(str)
                meta0 = metas[(iid, arch, init_seeds[0])]
                if c.arr_sha(yev) != meta0["eval_target_sha256"]:
                    max_teacher_meta_eval_sha_mismatch += 1
                    raise RuntimeError(f"eval target hash mismatch {iid}")
                is_s5 = tinfo["domain"] == "a2s5"
                if is_s5:
                    gcodes, gcounts = np.unique(gev, return_inverse=True)
                for si, seed in enumerate(init_seeds):
                    key = f"{iid}__{arch}__s{seed}"
                    if iid.startswith("cm__"):
                        z = np.load(r.stage() / "comm_v2/projection_cases_v2" / f"{key}.npz")
                    else:
                        z = np.load(r.SOURCE_A2S7CR_STAGE / "a2s7c_v2/projection_cases_v2" / f"{key}.npz")
                    n_cases_loaded += 1
                    conds = {cn: np.asarray(z[cn], dtype=np.float64) for cn in c.CONDS}
                    eta_full = conds["FULL"]
                    row_loss = {cn: core.nll_from_logits(conds[cn], yev) for cn in c.CONDS}
                    if is_s5:
                        for cn in c.CONDS:
                            concat_logits[cn][si].append(conds[cn].astype(np.float32))
                        concat_y[si].append(yev)
                    for cn in c.CONDS:
                        if is_s5:
                            # group means for groups present in this fold
                            for gname in np.unique(gev).tolist():
                                ui = tinfo["unit_idx"][gname]
                                m = gev == gname
                                seed_loss[cn][si, ui] = float(np.mean(row_loss[cn][m]))
                        else:
                            ui = tinfo["instance_unit"][iid]
                            seed_loss[cn][si, ui] = float(np.mean(row_loss[cn]))
                    for P in c.PROJECTIONS:
                        kd = core.kl_decomposition(eta_full, conds[P], yev)
                        max_kl_identity_err = max(max_kl_identity_err,
                                                  float(np.max(np.abs(kd["identity_residual"]))))
                        if is_s5:
                            for gname in np.unique(gev).tolist():
                                ui = tinfo["unit_idx"][gname]
                                m = gev == gname
                                seed_kl[P][si, ui] = float(np.mean(kd["kl"][m]))
                                seed_al[P][si, ui] = float(np.mean(kd["alignment"][m]))
                        else:
                            ui = tinfo["instance_unit"][iid]
                            seed_kl[P][si, ui] = float(np.mean(kd["kl"]))
                            seed_al[P][si, ui] = float(np.mean(kd["alignment"]))
                    if not is_s5:
                        for cn in c.CONDS:
                            comm_metrics[cn].append(core.obs_metrics(conds[cn], yev, K))
            for cn in c.CONDS:
                arr = seed_loss[cn]
                if np.any(~np.isfinite(arr)):
                    raise RuntimeError(f"missing unit losses {task} {arch} {cn}")
                loss[arch][cn] = arr.mean(axis=0)
                loss_seed[arch][cn] = arr
            for P in c.PROJECTIONS:
                kl_u[arch][P] = seed_kl[P].mean(axis=0)
                align_u[arch][P] = seed_al[P].mean(axis=0)
            # Metrics per condition
            for cn in c.CONDS:
                if tinfo["domain"] == "a2s5":
                    mlist = []
                    for si in range(len(init_seeds)):
                        eta_all = np.concatenate(concat_logits[cn][si], axis=0).astype(np.float64)
                        y_all = np.concatenate(concat_y[si], axis=0).astype(np.int64)
                        mlist.append(core.obs_metrics(eta_all, y_all, K))
                    mm = _metrics_mean(mlist)
                else:
                    mm = _metrics_mean(comm_metrics[cn])
                task_metric_acc[(arch, cn)] = [mm]
                metrics_rows.append({"task": task, "arch": arch, "condition": cn, **mm,
                                     "n_eval_rows": int(sum(np.asarray(tinfo["y_by_inst"][iid]).size
                                                            for iid in instance_ids)) if tinfo["domain"] == "a2s5"
                                     else "per_seed_unit_mean"})

        # Cell-level paired inference
        add_full = loss["ADD"]["FULL"]
        for arch in c.ARCHS:
            is_primary = arch in c.INTERACTION_ARCHS
            U_g = add_full - loss[arch]["FULL"]
            U_row = _row_safe(U_g, M_SIMULTANEOUS if is_primary else None, practical=True)
            if is_primary:
                U_row["inference_tier"] = "primary_family_M192"
            else:
                U_row["inference_tier"] = "control_exploratory_unadjusted"
            for P in c.PROJECTIONS:
                L_g = loss[arch][P] - loss[arch]["FULL"]
                G_g = loss[arch][P] - add_full
                ident = float(np.max(np.abs(G_g - (L_g - U_g))))
                max_g_identity_err = max(max_g_identity_err, ident)
                L_row = _row_safe(L_g, M_SIMULTANEOUS if is_primary else None, practical=True)
                G_row = _row_safe(G_g, M_GAP if is_primary else None, practical=True)
                cls = _classify_disagreement(L_row, U_row,
                                             M_SIMULTANEOUS if is_primary else None)
                gcls = _classify_gap(G_row, M_GAP if is_primary else None)
                L_seed = loss_seed[arch][P] - loss_seed[arch]["FULL"]
                init_sd_within_unit = float(np.mean(np.std(L_seed, axis=0, ddof=1)))
                init_sd_seed_means = float(np.std(L_seed.mean(axis=1), ddof=1))
                unit_same_sign = int(np.sum((L_g > 0) & (U_g < 0)))
                unit_opposite_sign = int(np.sum((L_g < 0) & (U_g > 0)))
                cell_rows.append({
                    "task": task, "arch": arch, "projection": P,
                    "inference_tier": "primary_family_M192_M96" if is_primary else "control_exploratory_unadjusted",
                    "n_units": int(n_units), "K": K,
                    "L": L_row, "U": U_row, "G": G_row,
                    "G_identity_max_abs_error": ident,
                    "classification": cls,
                    "G_classification": gcls,
                    "unit_counts": {"L_positive": int(np.sum(L_g > 0)),
                                    "U_negative": int(np.sum(U_g < 0)),
                                    "L_positive_and_U_negative": unit_same_sign,
                                    "L_negative_and_U_positive": unit_opposite_sign,
                                    "n_units": int(n_units)},
                    "initialization_stability": {
                        "mean_within_unit_seed_sd_L": init_sd_within_unit,
                        "seed_mean_L_sd": init_sd_seed_means,
                    },
                })
                gap_rows.append({"task": task, "arch": arch, "projection": P,
                                 "inference_tier": "primary_family_M96" if is_primary else "control_exploratory_unadjusted",
                                 "G": G_row, "G_classification": gcls})
                # KL decomposition rows
                kl_g = kl_u[arch][P]; al_g = align_u[arch][P]
                kl_row = _row_safe(kl_g, M_KL if is_primary else None, practical=False)
                al_row = _row_safe(al_g, M_KL if is_primary else None, practical=False)
                comp_sum_err = float(abs((kl_g.mean() + al_g.mean()) - L_g.mean()))
                max_kl_identity_err = max(max_kl_identity_err, comp_sum_err)
                kl_rows.append({
                    "task": task, "arch": arch, "projection": P,
                    "inference_tier": "primary_family_M192" if is_primary else "control_exploratory_unadjusted",
                    "KL_distortion": kl_row, "teacher_error_alignment": al_row,
                    "sum_minus_L_mean": comp_sum_err,
                    "mean_KL_positive": bool(kl_row["mean"] is not None and kl_row["mean"] > 0),
                    "mean_alignment_negative": bool(al_row["mean"] is not None and al_row["mean"] < 0),
                })
        # D4 contrasts
        for arch in c.ARCHS:
            is_primary = arch in c.INTERACTION_ARCHS
            for comp in ("D1", "D2", "D3"):
                d_g = loss[arch]["D4"] - loss[arch][comp]
                row = _row_safe(d_g, M_D4 if is_primary else None, practical=True)
                b = _adj_bounds(row, M_D4 if is_primary else None)
                if row["mean"] is None or b is None or b[0] is None:
                    cls = "INCONCLUSIVE_OR_INSUFFICIENT"
                elif row["mean"] <= -PRACTICAL and b[1] < 0:
                    cls = "D4_PRACTICAL_GAP_REDUCTION"
                elif row["mean"] >= PRACTICAL and b[0] > 0:
                    cls = "D4_PRACTICAL_GAP_INCREASE"
                else:
                    cls = "INCONCLUSIVE"
                contrast_rows.append({"task": task, "arch": arch, "contrast": f"D4_minus_{comp}",
                                      "inference_tier": "primary_family_M72" if is_primary else "control_exploratory_unadjusted",
                                      "delta_nll": row, "classification": cls})
        # Strata (primary interaction archs only, exploratory family M=384)
        for s_arch in c.INTERACTION_ARCHS:
            masks = {"competitive": unit_comp[s_arch], "noncompetitive": ~unit_comp[s_arch],
                     "unstable": unit_unstable[s_arch], "stable": ~unit_unstable[s_arch]}
            U_row_strata = {name: _row_safe((add_full - loss[s_arch]["FULL"])[mask], M_STRATA, practical=True)
                            for name, mask in masks.items()}
            for name in masks:
                strata_U_rows.append({"task": task, "arch": s_arch, "stratum": name,
                                      "n_units": int(np.sum(masks[name])), "U": U_row_strata[name]})
            for P in c.PROJECTIONS:
                for name, mask in masks.items():
                    L_g = (loss[s_arch][P] - loss[s_arch]["FULL"])[mask]
                    G_g = (loss[s_arch][P] - add_full)[mask]
                    L_row = _row_safe(L_g, M_STRATA, practical=True)
                    G_row = _row_safe(G_g, M_STRATA, practical=True)
                    cls = _classify_disagreement(L_row, U_row_strata[name], M_STRATA)
                    strata_LG_rows.append({
                        "task": task, "arch": s_arch, "projection": P, "stratum": name,
                        "n_units": int(np.sum(mask)), "L": L_row, "G": G_row,
                        "G_classification": _classify_gap(G_row, M_STRATA),
                        "classification": cls,
                        "inference_tier": "teacher_quality_stratified_exploratory_M384",
                    })
        task_results[task] = {"K": K, "n_units": n_units, "domain": tinfo["domain"]}

    # Global summaries
    primary_cells = [r for r in cell_rows if r["arch"] in c.INTERACTION_ARCHS]
    control_cells = [r for r in cell_rows if r["arch"] not in c.INTERACTION_ARCHS]
    n_strict = sum(r["classification"]["strict_simultaneous_disagreement_supported"] for r in primary_cells)
    n_practical = sum(r["classification"]["practical_both_supported"] for r in primary_cells)
    n_opp = sum(r["classification"]["opposite_direction_supported"] for r in primary_cells)
    n_gap_pos = sum(r["G_classification"] == "PRACTICAL_POSITIVE_GAP" for r in primary_cells)
    n_gap_neg = sum(r["G_classification"] == "PRACTICAL_NEGATIVE_GAP" for r in primary_cells)
    contrast_primary = [r for r in contrast_rows if r["inference_tier"].startswith("primary")]
    n_d4_red = sum(r["classification"] == "D4_PRACTICAL_GAP_REDUCTION" for r in contrast_primary)
    n_d4_inc = sum(r["classification"] == "D4_PRACTICAL_GAP_INCREASE" for r in contrast_primary)
    by_task = {}
    for task in c.ALL_TASKS:
        pc = [r for r in primary_cells if r["task"] == task]
        by_task[task] = {
            "n_primary_cells": len(pc),
            "strict_disagreement_cells": int(sum(r["classification"]["strict_simultaneous_disagreement_supported"] for r in pc)),
            "practical_both_cells": int(sum(r["classification"]["practical_both_supported"] for r in pc)),
            "practical_positive_gap_cells": int(sum(r["G_classification"] == "PRACTICAL_POSITIVE_GAP" for r in pc)),
            "practical_negative_gap_cells": int(sum(r["G_classification"] == "PRACTICAL_NEGATIVE_GAP" for r in pc)),
        }
    # Convergence diagnostics from stored metas (public aggregate)
    sel_list = list(sels.values())
    meta_list = list(metas.values())
    conv = {
        "n_selection_records": len(sel_list),
        "n_outer_models": len(meta_list),
        "selected_epochs_mean": float(np.mean([x["selected_epochs"] for x in sel_list])),
        "selected_epochs_median": float(np.median([x["selected_epochs"] for x in sel_list])),
        "selected_epochs_max": int(max(x["selected_epochs"] for x in sel_list)),
        "selected_epochs_at_cap_fraction": float(np.mean([x["selected_epochs"] >= max_epochs - c.PATIENCE for x in sel_list])),
        "outer_final_train_loss_finite": bool(all(math.isfinite(float(x["final_train_loss"])) for x in meta_list)),
        "outer_train_loss_decreased_fraction": float(np.mean([x["final_train_loss"] < x["first_train_loss"] for x in meta_list])),
        "outer_final_train_loss_mean": float(np.mean([x["final_train_loss"] for x in meta_list])),
    }
    # Init stability summary across primary cells
    init_sd = [r["initialization_stability"]["seed_mean_L_sd"] for r in primary_cells]
    init_sd_within = [r["initialization_stability"]["mean_within_unit_seed_sd_L"] for r in primary_cells]
    checks = {
        "all_cases_present": n_cases_loaded == (len(c.A2S5_TASKS) * c.OUTER_FOLDS + len(c.COMM_TASKS) * len(c.COMM_GENERATION_SEEDS)) * len(c.ARCHS) * len(init_seeds),
        "all_primary_cells": len(primary_cells) == len(c.ALL_TASKS) * len(c.INTERACTION_ARCHS) * len(c.PROJECTIONS),
        "G_identity_numeric": max_g_identity_err <= 1e-10,
        "KL_identity_numeric": max_kl_identity_err <= 1e-9,
        "eval_target_hashes_match": max_teacher_meta_eval_sha_mismatch == 0,
    }
    ok = all(checks.values())
    receipt = {
        "schema_version": "paper_a_a2s7cr2_corrected_a2s7c_statistical_results_receipt_v2",
        "status": "A2S7CR2_CORRECTED_A2S7C_STATISTICAL_RESULTS_COMPUTED" if ok else "A2S7CR2_CORRECTED_A2S7C_STATISTICAL_RESULTS_FAILED",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "frozen_config_sha256": freeze_hash,
        "all_checks_passed": bool(ok), "checks": checks,
        "families": {"primary_simultaneous_M": M_SIMULTANEOUS, "primary_gap_M": M_GAP,
                     "primary_D4_contrast_M": M_D4, "primary_KL_components_M": M_KL,
                     "teacher_quality_strata_M": M_STRATA,
                     "practical_margin_nats": PRACTICAL,
                     "adjustment": "Bonferroni two-sided 95% t intervals"},
        "tasks": task_results,
        "global": {
            "primary_cells_total": len(primary_cells),
            "strict_simultaneous_disagreement_cells": int(n_strict),
            "practical_both_cells": int(n_practical),
            "opposite_direction_cells": int(n_opp),
            "practical_positive_gap_cells": int(n_gap_pos),
            "practical_negative_gap_cells": int(n_gap_neg),
            "D4_contrast_cells": len(contrast_primary),
            "D4_practical_gap_reduction_cells": int(n_d4_red),
            "D4_practical_gap_increase_cells": int(n_d4_inc),
            "by_task_primary": by_task,
            "max_G_identity_error": max_g_identity_err,
            "max_KL_identity_error": max_kl_identity_err,
            "control_cells_total": len(control_cells),
            "initialization_stability_primary": {
                "mean_seed_mean_L_sd": float(np.mean(init_sd)),
                "max_seed_mean_L_sd": float(np.max(init_sd)),
                "mean_within_unit_seed_sd_L": float(np.mean(init_sd_within)),
            },
            "convergence": conv,
        },
        "teacher_quality_summary": quality_rows,
        "cell_rows": cell_rows,
        "gap_rows": gap_rows,
        "kl_decomposition_rows": kl_rows,
        "d4_contrast_rows": contrast_rows,
        "teacher_quality_strata_LG_rows": strata_LG_rows,
        "teacher_quality_strata_U_rows": strata_U_rows,
        "metrics_rows": metrics_rows,
        "timing": {"analysis_cpu_s": c.process_cpu_seconds(),
                   "analysis_wall_s": float(time.time() - t0)},
        "stop_boundary": "STOP after A2-S7C; no sealed evaluation or additional experiments.",
    }
    receipt["correction_version"] = r.CORRECTION_VERSION
    receipt["historical_receipt_sha256"] = c.sha_file(c.PUBLIC_RECEIPT_DIR / "A2S7C_STATISTICAL_RESULTS_RECEIPT.json")
    receipt["corrected_case_sources"] = {
        "comm_v2": "paper_a-a2s7cr2/comm_v2/projection_cases_v2 (corrected CoMM supervised + D1-D4-v2)",
        "non_comm": "paper_a-a2s7cr/a2s7c_v2/projection_cases_v2 (unchanged A2-S5 D4-v2)"}
    receipt["corrected_selection_sources"] = {
        "comm_v2": "paper_a-a2s7cr2/comm_v2/selection_v2",
        "non_comm": "historical A2-S7C supervised_selection"}
    out = c.PUBLIC_RECEIPT_DIR / "A2S7CR2_CORRECTED_A2S7C_STATISTICAL_RESULTS_RECEIPT.json"
    c.write_json(out, receipt)
    print(json.dumps({"status": receipt["status"], "checks": checks,
                      "global": {k: v for k, v in receipt["global"].items() if k not in ("by_task_primary", "convergence")},
                      "receipt_sha256": c.sha_file(out)}, indent=2))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
