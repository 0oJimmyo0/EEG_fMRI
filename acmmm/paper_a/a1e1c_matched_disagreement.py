"""A1-E1C C1: matched-support predictive disagreement using saved E1B artifacts.

Reuses saved E1B models/logits/EMAP subsets/calibrations. On identical EMAP
matched-support rows and group-macro weighting computes:
  E = R(EMAP projection) - R(interactive int_erm)
  I = R(selected additive) - R(interactive int_erm)
  D = E - I = R(EMAP projection) - R(selected additive)
and verifies the identity to <=1e-12 raw and calibrated. Also reports paired
CC/GC donor-intervention risk changes for selected additive vs int_erm on
canonical full-role support and matched-subset sensitivity without interpreting
additive pairing sensitivity as non-additive interaction.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

WORKTREE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a1e1c_common as common  # noqa: E402
from acmmm.til.baselines.models_v2 import select_group_stratified_subset  # noqa: E402

PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = common.STAGE_ROOT_DEFAULT
E1B_ROOT_DEFAULT = common.E1B_ROOT_DEFAULT
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"


def _verify_e1b_inputs() -> tuple[dict[str, Any], dict[str, Any]]:
    e1b_final_path = PUBLIC_RECEIPT_DIR / "A1E1B_FINAL_VERIFICATION_RECEIPT.json"
    if common.sha256_file(e1b_final_path) != common.EXPECTED_E1B_FINAL_RECEIPT_SHA:
        raise ValueError("A1-E1B final verification receipt hash mismatch")
    e1b_final = json.loads(e1b_final_path.read_text(encoding="utf-8"))
    if e1b_final.get("status") != "A1_E1B_COMPLETE_VERIFIED_STOP_AFTER_E1B" or e1b_final.get("all_checks_passed") is not True:
        raise ValueError("A1-E1B final receipt status mismatch")
    if e1b_final["verification_summary"]["gate_i_outcome"] != "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET":
        raise ValueError("Historical Gate I failure outcome not preserved")
    for name, expected in (
        ("A1E1B_PREDICTIVE_DIAGNOSTICS_RECEIPT.json", common.EXPECTED_E1B_PRED_RECEIPT_SHA),
        ("A1E1B_NUISANCE_INTERVENTION_RECEIPT.json", common.EXPECTED_E1B_NUIS_RECEIPT_SHA),
        ("A1E1B_INDEPENDENT_REPLAY_RECEIPT.json", common.EXPECTED_E1B_REPLAY_RECEIPT_SHA),
        ("A1E1B_PRE_SCORE_FREEZE_RECEIPT.json", common.EXPECTED_E1B_FREEZE_RECEIPT_SHA),
    ):
        if common.sha256_file(PUBLIC_RECEIPT_DIR / name) != expected:
            raise ValueError(f"E1B receipt hash mismatch: {name}")
    pred = json.loads((PUBLIC_RECEIPT_DIR / "A1E1B_PREDICTIVE_DIAGNOSTICS_RECEIPT.json").read_text(encoding="utf-8"))
    priv_path = E1B_ROOT_DEFAULT / "diagnostics_v1/a1e1b_diagnostics_private_v1.json"
    if common.sha256_file(priv_path) != pred["private_results_sha256"]:
        raise ValueError("E1B private diagnostics hash mismatch")
    priv = json.loads(priv_path.read_text(encoding="utf-8"))
    if priv.get("status") != "PREDICTIVE_DIAGNOSTICS_EXECUTED_PENDING_INDEPENDENT_REPLAY":
        raise ValueError("Unexpected E1B private status")
    return pred, priv


def _metrics_for_subset(logits: np.ndarray, y: np.ndarray, g: np.ndarray) -> dict[str, Any]:
    return common.compute_extended_metrics(logits, y, g)


def _analyze_seed(seed: int, B: dict[str, Any], details: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    arrays_path = E1B_ROOT_DEFAULT / f"diagnostics_v1/seed_{seed}/arrays_private.npz"
    if not arrays_path.is_file():
        raise FileNotFoundError(arrays_path)
    arrays = np.load(arrays_path, allow_pickle=False)
    det = details[str(seed)]
    sel_add = det["selected_add"]
    sel_uni = det["selected_uni"]
    if sel_add not in ("add_indep", "add_joint", "add_cap"):
        raise ValueError(f"selected_add outside frozen pool seed {seed}")
    if sel_uni not in ("unimodal_a", "unimodal_b"):
        raise ValueError(f"selected_uni outside frozen pool seed {seed}")
    temps = det["temperature_objectives_all_models"]
    proj_info: dict[str, Any] = {}
    private_groups: dict[str, Any] = {}
    for role in common.OUTCOME_ROLES:
        idx = B["role_indices"][role]
        y_all = B["target"][idx]
        g_all = B["group_id"][idx]
        em = det["emap_extended"][role]
        sub = np.asarray(em["subset_indices"], dtype=np.int64)
        sub_check = select_group_stratified_subset(g_all, max_n=300, seed=seed)
        if not np.array_equal(sub, sub_check):
            raise ValueError(f"EMAP subset selector mismatch seed {seed} {role}")
        if not np.array_equal(sub, np.asarray(arrays[f"emap__{role}__subset_idx"], dtype=np.int64)):
            raise ValueError(f"EMAP stored subset array mismatch seed {seed} {role}")
        if len(sub) != int(em["n_subset"]) or len(np.unique(sub)) != len(sub):
            raise ValueError("EMAP subset size/duplicates mismatch")
        if common.sha256_bytes(np.ascontiguousarray(sub, dtype=np.int64).tobytes()) != em["subset_sha256"]:
            raise ValueError("EMAP subset hash mismatch")
        y = y_all[sub]
        g = g_all[sub]
        proj = arrays[f"emap__{role}__projected_int_erm"].astype(np.float64)
        orig = arrays[f"emap__{role}__original_int_erm_subset"].astype(np.float64)
        full_int = arrays[f"pred__{role}__int_erm"].astype(np.float64)
        add_full = arrays[f"pred__{role}__{sel_add}"].astype(np.float64)
        if proj.shape != (len(sub), common.N_CLASSES) or orig.shape != (len(sub), common.N_CLASSES):
            raise ValueError("EMAP array shape mismatch")
        if not np.array_equal(orig, full_int[sub]):
            raise ValueError("Original EMAP subset logits do not equal saved int_erm subset")
        if add_full.shape != (len(idx), common.N_CLASSES):
            raise ValueError("selected_add full logits shape mismatch")
        add_sub = add_full[sub]
        T_add_micro = float(temps[sel_add]["objectives"]["micro"]["temperature"])
        T_add_gm = float(temps[sel_add]["objectives"]["group_macro"]["temperature"])
        T_int_micro = float(temps["int_erm"]["objectives"]["micro"]["temperature"])
        T_int_gm = float(temps["int_erm"]["objectives"]["group_macro"]["temperature"])
        for t in (T_add_micro, T_add_gm, T_int_micro, T_int_gm):
            if not (np.isfinite(t) and t > 0.0):
                raise ValueError("Invalid saved calibration temperature")
        # Raw matched-support group-macro and micro weighting.
        R_proj = common.group_macro_nll(proj, y, g)
        R_int = common.group_macro_nll(orig, y, g)
        R_add = common.group_macro_nll(add_sub, y, g)
        E = R_proj - R_int
        I = R_add - R_int
        D = R_proj - R_add
        id_err = abs(D - (E - I))
        if id_err > common.C1_IDENTITY_TOL:
            raise ValueError(f"Raw matched-support identity violated {id_err}")
        raw_micro = {
            "R_proj": common.micro_nll(proj, y),
            "R_int": common.micro_nll(orig, y),
            "R_add": common.micro_nll(add_sub, y),
        }
        raw_micro["E"] = raw_micro["R_proj"] - raw_micro["R_int"]
        raw_micro["I"] = raw_micro["R_add"] - raw_micro["R_int"]
        raw_micro["D"] = raw_micro["R_proj"] - raw_micro["R_add"]
        raw_micro["identity_error"] = abs(raw_micro["D"] - (raw_micro["E"] - raw_micro["I"]))
        if raw_micro["identity_error"] > common.C1_IDENTITY_TOL:
            raise ValueError("Raw micro matched-support identity violated")
        # Matched-support metrics for original/projection/add subset.
        m_proj = common.compute_extended_metrics(proj, y, g)
        m_orig = common.compute_extended_metrics(orig, y, g)
        m_add = common.compute_extended_metrics(add_sub, y, g)
        # E1B consistency checks.
        e1b_gap = float(em["gap_group_macro_nll"])
        e1b_gap_cal_micro = float(em["gap_group_macro_nll_calibrated_micro"])
        e1b_gap_cal_gm = float(em["gap_group_macro_nll_calibrated_group_macro"])
        if abs(E - e1b_gap) > 1e-9:
            raise ValueError(f"C1 E differs from E1B stored EMAP raw gap seed {seed} {role}")
        cal: dict[str, Any] = {}
        for obj_name, T_int, T_add in (("micro", T_int_micro, T_add_micro), ("group_macro", T_int_gm, T_add_gm)):
            proj_c = proj / T_int
            orig_c = orig / T_int
            add_c = add_sub / T_add
            R_p = common.group_macro_nll(proj_c, y, g)
            R_i = common.group_macro_nll(orig_c, y, g)
            R_a = common.group_macro_nll(add_c, y, g)
            E_c = R_p - R_i
            I_c = R_a - R_i
            D_c = R_p - R_a
            err_c = abs(D_c - (E_c - I_c))
            if err_c > common.C1_IDENTITY_TOL:
                raise ValueError(f"Calibrated {obj_name} identity violated {err_c}")
            cal[obj_name] = {
                "objective": obj_name,
                "T_int_erm": T_int,
                "T_selected_add": T_add,
                "R_proj": R_p, "R_int": R_i, "R_add": R_a,
                "E": E_c, "I": I_c, "D": D_c, "identity_error": err_c,
                "uses_int_erm_temperature_for_projection": True,
                "separate_projection_temperature_fitted": False,
            }
            if obj_name == "micro" and abs(E_c - e1b_gap_cal_micro) > 1e-9:
                raise ValueError(f"C1 calibrated E differs from E1B calibrated micro gap seed {seed} {role}")
            if obj_name == "group_macro" and abs(E_c - e1b_gap_cal_gm) > 1e-9:
                raise ValueError(f"C1 calibrated E differs from E1B calibrated gm gap seed {seed} {role}")
        # Descriptive paired group effects for E/I/D on subset rows.
        nll_proj = common.unclipped_nll_obs(proj, y)
        nll_orig = common.unclipped_nll_obs(orig, y)
        nll_add = common.unclipped_nll_obs(add_sub, y)
        rowE = nll_proj - nll_orig
        rowI = nll_add - nll_orig
        rowD = nll_proj - nll_add
        uniq_g = sorted(set(g.tolist()))
        group_means = {
            gr: {
                "E": float(np.mean(rowE[g == gr])),
                "I": float(np.mean(rowI[g == gr])),
                "D": float(np.mean(rowD[g == gr])),
                "n": int(np.sum(g == gr)),
            }
            for gr in uniq_g
        }
        # Paired CC/GC risk changes: canonical full-role + matched-subset sensitivity, raw + calibrated micro/gm.
        ccgc: dict[str, Any] = {}
        for mode in ("cc", "gc"):
            rep_key = f"{role}_{mode}"
            rep_add = arrays[f"pred__{rep_key}__{sel_add}"].astype(np.float64)
            rep_int = arrays[f"pred__{rep_key}__int_erm"].astype(np.float64)
            if rep_add.shape != add_full.shape or rep_int.shape != full_int.shape:
                raise ValueError("Repaired logits shape mismatch")
            e1b_meta = det["q0_result"]["interventions"][f"{role}__{mode}"]
            rec: dict[str, Any] = {"mode": mode, "support": "full_role", "n": int(len(idx))}
            for obj_name, T_add, T_int in (("raw", 1.0, 1.0), ("micro", T_add_micro, T_int_micro), ("group_macro", T_add_gm, T_int_gm)):
                if obj_name == "raw":
                    oa, oi, ra, ri = (
                        arrays[f"pred__{role}__{sel_add}"].astype(np.float64),
                        arrays[f"pred__{role}__int_erm"].astype(np.float64), rep_add, rep_int,
                    )
                else:
                    oa = arrays[f"pred__{role}__{sel_add}"].astype(np.float64) / T_add
                    oi = arrays[f"pred__{role}__int_erm"].astype(np.float64) / T_int
                    ra = rep_add / T_add
                    ri = rep_int / T_int
                dR_add = common.group_macro_nll(ra, y_all, g_all) - common.group_macro_nll(oa, y_all, g_all)
                dR_int = common.group_macro_nll(ri, y_all, g_all) - common.group_macro_nll(oi, y_all, g_all)
                rec[obj_name] = {
                    "delta_R_selected_add": dR_add,
                    "delta_R_int_erm": dR_int,
                    "paired_contrast_int_minus_add": dR_int - dR_add,
                }
                if obj_name == "raw":
                    if abs(dR_add - float(e1b_meta["shifts_group_macro_nll"][sel_add])) > 1e-9 or abs(dR_int - float(e1b_meta["shifts_group_macro_nll"]["int_erm"])) > 1e-9:
                        raise ValueError(f"CC/GC raw shift differs from E1B receipt seed {seed} {role} {mode}")
            # Matched-subset sensitivity for same intervention pairs.
            rec["matched_subset_sensitivity"] = {
                "support": "E1B_emap_matched_subset",
                "n": int(len(sub)),
            }
            for obj_name, T_add, T_int in (("raw", 1.0, 1.0), ("micro", T_add_micro, T_int_micro), ("group_macro", T_add_gm, T_int_gm)):
                oa = arrays[f"pred__{role}__{sel_add}"].astype(np.float64)[sub] / T_add
                oi = arrays[f"pred__{role}__int_erm"].astype(np.float64)[sub] / T_int
                ra = rep_add[sub] / T_add
                ri = rep_int[sub] / T_int
                dR_add = common.group_macro_nll(ra, y, g) - common.group_macro_nll(oa, y, g)
                dR_int = common.group_macro_nll(ri, y, g) - common.group_macro_nll(oi, y, g)
                rec["matched_subset_sensitivity"][obj_name] = {
                    "delta_R_selected_add": dR_add,
                    "delta_R_int_erm": dR_int,
                    "paired_contrast_int_minus_add": dR_int - dR_add,
                }
            # Unimodal_a invariance check (audio permutation should not affect video-only logits).
            rep_u = arrays[f"pred__{rep_key}__unimodal_a"].astype(np.float64)
            orig_u = arrays[f"pred__{role}__unimodal_a"].astype(np.float64)
            rec["unimodal_a_max_abs_logit_diff"] = float(np.max(np.abs(rep_u - orig_u)))
            rec["donor_verification_from_e1b"] = bool(e1b_meta["all_verified"])
            rec["donor_effective_from_e1b"] = bool(e1b_meta["effective"])
            rec["changed_pair_count"] = int(e1b_meta.get("changed_pair_count", -1))
            rec["changed_pair_fraction"] = float(e1b_meta.get("changed_pair_fraction", float("nan")))
            rec["changed_feature_count"] = int(e1b_meta.get("changed_feature_count", -1))
            rec["changed_feature_fraction"] = float(e1b_meta.get("changed_feature_fraction", float("nan")))
            ccgc[mode] = rec
        proj_info[role] = {
            "seed": seed,
            "selected_add": sel_add,
            "selected_uni": sel_uni,
            "n_subset": int(len(sub)),
            "subset_sha256": em["subset_sha256"],
            "n_groups_in_subset": int(len(np.unique(g))),
            "raw": {"R_proj": R_proj, "R_int": R_int, "R_add": R_add, "E": E, "I": I, "D": D, "identity_error": id_err,
                    "weighting": "group_macro_unclipped_nll_equal_weight_groups_present"},
            "raw_micro_weighting_sensitivity": raw_micro,
            "calibrated": cal,
            "metrics_projected": m_proj,
            "metrics_interactive_original_subset": m_orig,
            "metrics_selected_add_subset": m_add,
            "group_descriptive_paired_effects": {
                "n_groups": int(len(uniq_g)),
                "E_mean_of_group_means": float(np.mean([v["E"] for v in group_means.values()])),
                "I_mean_of_group_means": float(np.mean([v["I"] for v in group_means.values()])),
                "D_mean_of_group_means": float(np.mean([v["D"] for v in group_means.values()])),
                "E_group_positive_fraction": float(np.mean([v["E"] > 0 for v in group_means.values()])),
                "I_group_positive_fraction": float(np.mean([v["I"] > 0 for v in group_means.values()])),
                "D_group_positive_fraction": float(np.mean([v["D"] > 0 for v in group_means.values()])),
                "no_independent_speaker_significance_claims": True,
            },
            "cc_gc_paired_risk_changes": ccgc,
            "projection_uses_int_erm_temperature": True,
            "separate_projection_temperature_fitted": False,
            "additive_pairing_sensitivity_note": "CC/GC changes for selected_add and int_erm are paired intervention risk shifts; additive-model changes are pairing sensitivity and are not interpreted as non-additive interaction.",
        }
        private_groups[role] = group_means
    return proj_info, private_groups


def _aggregate_seed_results(per_seed: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for role in common.OUTCOME_ROLES:
        recs = [per_seed[str(s)][role] for s in common.SEEDS]
        def vals(path: tuple[str, ...]) -> list[float]:
            arr = []
            for r in recs:
                cur: Any = r
                for p in path:
                    cur = cur[p]
                arr.append(float(cur))
            return arr
        summary: dict[str, Any] = {}
        for name, path in (
            ("raw_E", ("raw", "E")), ("raw_I", ("raw", "I")), ("raw_D", ("raw", "D")),
            ("cal_micro_E", ("calibrated", "micro", "E")), ("cal_micro_I", ("calibrated", "micro", "I")), ("cal_micro_D", ("calibrated", "micro", "D")),
            ("cal_gm_E", ("calibrated", "group_macro", "E")), ("cal_gm_I", ("calibrated", "group_macro", "I")), ("cal_gm_D", ("calibrated", "group_macro", "D")),
        ):
            v = vals(path)
            summary[name] = {
                "per_seed": v,
                "mean": float(np.mean(v)),
                "std_readout_seed": float(np.std(v)),
                "min": float(np.min(v)),
                "max": float(np.max(v)),
                "n_positive_seeds": int(sum(1 for x in v if x > 0.0)),
                "n_negative_seeds": int(sum(1 for x in v if x < 0.0)),
                "sign_stable": bool(all(x >= 0 for x in v) or all(x <= 0 for x in v)),
            }
        summary["subset_size"] = int(recs[0]["n_subset"])
        summary["subset_jaccard_pairwise"] = None
        subsets = []
        for r in recs:
            # subset indices are not in public detail; use stored private detail later; recompute from stored hash not needed
            subsets.append(r["subset_sha256"])
        summary["group_descriptive_paired_effects_mean"] = {
            k: float(np.mean([r["group_descriptive_paired_effects"][k] for r in recs]))
            for k in ("n_groups", "E_mean_of_group_means", "I_mean_of_group_means", "D_mean_of_group_means", "E_group_positive_fraction", "I_group_positive_fraction", "D_group_positive_fraction")
        }
        summary["cc_gc_summary"] = {}
        for mode in ("cc", "gc"):
            summary["cc_gc_summary"][mode] = {}
            for obj_name in ("raw", "micro", "group_macro"):
                for field in ("delta_R_selected_add", "delta_R_int_erm", "paired_contrast_int_minus_add"):
                    v = [float(recs[i]["cc_gc_paired_risk_changes"][mode][obj_name][field]) for i in range(len(common.SEEDS))]
                    summary["cc_gc_summary"][mode][f"{obj_name}_{field}"] = {
                        "per_seed": v, "mean": float(np.mean(v)), "std_readout_seed": float(np.std(v)),
                        "min": float(np.min(v)), "max": float(np.max(v)),
                    }
            # matched subset sensitivity
            summary["cc_gc_summary"][mode]["matched_subset"] = {}
            for obj_name in ("raw", "micro", "group_macro"):
                for field in ("delta_R_selected_add", "delta_R_int_erm", "paired_contrast_int_minus_add"):
                    v = [float(recs[i]["cc_gc_paired_risk_changes"][mode]["matched_subset_sensitivity"][obj_name][field]) for i in range(len(common.SEEDS))]
                    summary["cc_gc_summary"][mode]["matched_subset"][f"{obj_name}_{field}"] = {
                        "per_seed": v, "mean": float(np.mean(v)), "std_readout_seed": float(np.std(v)),
                        "min": float(np.min(v)), "max": float(np.max(v)),
                    }
        out[role] = summary
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--private-out", type=Path, default=STAGE_ROOT_DEFAULT / "matched_v1/matched_disagreement_private_v1.json")
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E1C_MATCHED_DISAGREEMENT_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    stage = Path(args.stage_root)
    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    try:
        freeze_pub = common.require_pre_score_freeze(stage)
        pred, priv = _verify_e1b_inputs()
        B = common.load_role_arrays()
        details = priv["seed_details"]
        per_seed: dict[str, Any] = {}
        groups_private: dict[str, Any] = {}
        for seed in common.SEEDS:
            info, gp = _analyze_seed(seed, B, details)
            per_seed[str(seed)] = info
            groups_private[str(seed)] = gp
        agg = _aggregate_seed_results(per_seed)
        # Subset pairwise Jaccard from stored private detail subsets.
        for role in common.OUTCOME_ROLES:
            subsets = {s: set(details[str(s)]["emap_extended"][role]["subset_indices"]) for s in common.SEEDS}
            jacs = []
            pairs = []
            for i in range(len(common.SEEDS)):
                for j in range(i + 1, len(common.SEEDS)):
                    a = subsets[common.SEEDS[i]]
                    b = subsets[common.SEEDS[j]]
                    jac = len(a & b) / len(a | b) if (a | b) else 1.0
                    jacs.append(jac)
                    pairs.append({"seed_i": int(common.SEEDS[i]), "seed_j": int(common.SEEDS[j]), "jaccard": float(jac)})
            agg[role]["subset_jaccard_pairwise"] = {
                "pairs": pairs,
                "min": float(min(jacs)),
                "mean": float(np.mean(jacs)),
                "max": float(max(jacs)),
                "subset_variability_note": "EMAP subsets vary across readout seeds; per-seed E/I/D values are reported separately and no group-inferential claims are made.",
            }
        # Verify all identity errors <=1e-12.
        max_id_err = 0.0
        for s in common.SEEDS:
            for role in common.OUTCOME_ROLES:
                rec = per_seed[str(s)][role]
                max_id_err = max(max_id_err, float(rec["raw"]["identity_error"]), float(rec["raw_micro_weighting_sensitivity"]["identity_error"]))
                for obj in ("micro", "group_macro"):
                    max_id_err = max(max_id_err, float(rec["calibrated"][obj]["identity_error"]))
        if max_id_err > common.C1_IDENTITY_TOL:
            raise ValueError(f"C1 identity error {max_id_err}")
        private = {
            "schema_version": "paper_a_a1e1c_matched_disagreement_private_v1",
            "status": "MATCHED_SUPPORT_PREDICTIVE_DISAGREEMENT_COMPLETED",
            "date": "2026-12-20",
            "base_head": common.BASE_HEAD,
            "freeze_receipt_sha256": common.sha256_file(PUBLIC_RECEIPT_DIR / "A1E1C_PRE_SCORE_FREEZE_RECEIPT.json"),
            "e1b_pred_receipt_sha256": common.EXPECTED_E1B_PRED_RECEIPT_SHA,
            "e1b_private_diagnostics_sha256": common.sha256_file(E1B_ROOT_DEFAULT / "diagnostics_v1/a1e1b_diagnostics_private_v1.json"),
            "protocol_manifest_sha256": common.EXPECTED_PROTOCOL_SHA,
            "config": {
                "seeds": list(common.SEEDS),
                "outcome_roles": list(common.OUTCOME_ROLES),
                "support": "E1B saved EMAP matched subsets max_n=300 and identical original/projection/selected_add rows",
                "primary_weighting": "equal-weight group-macro unclipped NLL over groups present in matched subset",
                "secondary_weighting_sensitivity": "micro unclipped NLL on same subset rows",
                "calibration": "interactive int_erm temperature for int_erm and its projection; selected_add uses its own source_select-fitted temperature; micro primary, group_macro sensitivity; no separate projection temperature fit",
                "separate_projection_temperature_calibration_approved": False,
                "identity_tolerance": common.C1_IDENTITY_TOL,
                "cc_gc_supports": ["canonical full outcome role rows", "matched E1B subset sensitivity"],
                "cc_gc_interpretation": "paired intervention risk shifts for selected_add and int_erm are reported together; additive-model pairing sensitivity is never interpreted as non-additive interaction",
            },
            "per_seed": per_seed,
            "aggregate": agg,
            "private_group_means": groups_private,
            "max_identity_error": float(max_id_err),
            "all_identity_checks_pass": bool(max_id_err <= common.C1_IDENTITY_TOL),
            "no_independent_speaker_significance_claims": True,
            "additive_pairing_not_interpreted_as_non_additive_interaction": True,
            "no_new_model_fitting": True,
            "cpu_seconds_self": float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime),
            "cpu_seconds_children": float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime),
            "wall_seconds": float(time.time() - t0),
            "gpu_hours": 0.0,
        }
        args.private_out.parent.mkdir(parents=True, exist_ok=True)
        args.private_out.write_text(json.dumps(common.json_safe(private), indent=2), encoding="utf-8")
        public = {
            "schema_version": "paper_a_a1e1c_matched_disagreement_receipt_v1",
            "status": "MATCHED_SUPPORT_PREDICTIVE_DISAGREEMENT_COMPLETED",
            "date": "2026-12-20",
            "base_head": common.BASE_HEAD,
            "freeze_receipt_sha256": private["freeze_receipt_sha256"],
            "e1b_pred_receipt_sha256": private["e1b_pred_receipt_sha256"],
            "e1b_private_diagnostics_sha256": private["e1b_private_diagnostics_sha256"],
            "protocol_manifest_sha256": common.EXPECTED_PROTOCOL_SHA,
            "config": private["config"],
            "per_seed": per_seed,
            "aggregate": agg,
            "max_identity_error": float(max_id_err),
            "all_identity_checks_pass": bool(max_id_err <= common.C1_IDENTITY_TOL),
            "private_results_sha256": common.sha256_file(args.private_out),
            "private_artifact_namespace": "acmmm-data/paper_a-a1e1c/matched_v1",
            "no_new_model_fitting": True,
            "no_independent_speaker_significance_claims": True,
            "additive_pairing_not_interpreted_as_non_additive_interaction": True,
            "cpu_seconds_self": private["cpu_seconds_self"],
            "cpu_seconds_children": private["cpu_seconds_children"],
            "wall_seconds": private["wall_seconds"],
            "gpu_hours": 0.0,
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_receipt.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
        log_path = common.write_versioned_log(
            log_root, "e1c_matched_disagreement_formal_run",
            json.dumps({"status": public["status"], "max_identity_error": max_id_err,
                        "public_receipt_sha256": common.sha256_file(args.public_receipt),
                        "private_results_sha256": public["private_results_sha256"],
                        "cpu_seconds_self": public["cpu_seconds_self"], "wall_seconds": public["wall_seconds"]}, indent=2),
        )
        print(json.dumps({"status": public["status"], "public_receipt_sha256": common.sha256_file(args.public_receipt), "max_identity_error": max_id_err, "log": str(log_path)}, indent=2))
    except Exception:
        p = common.write_versioned_log(log_root, "e1c_matched_disagreement_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()
