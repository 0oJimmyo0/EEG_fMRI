"""A1-E1C C4: Gate D agreement/disagreement matrix and mechanism qualification.

Reads only frozen public E1C C1/C2/C3 receipts plus preserved E1B public facts.
Performs no new fitting, scoring, discretization, PID, LSMI, or model selection.
Reports agreement/disagreement views for both frozen outcome roles and all seeds,
estimand definitions and units, sign/rank/instability/representation summaries,
predeclared mechanism rubric statuses, and descriptive model-selection
consequences. Does NOT declare Gate D scientifically established solely because
diagnostic values differ; technical coverage remains pending researcher review.
"""

from __future__ import annotations

import argparse
import json
import math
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

PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = common.STAGE_ROOT_DEFAULT
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"
LN2 = float(np.log(2.0))
FAMILY_SPECS = [
    ("E1B_full_I_raw", "E1B full-role raw predictive I = R(selected_add)-R(int_erm), nats", "E1B_predictive"),
    ("E1B_full_I_cal_micro", "E1B full-role micro-calibrated predictive I, nats", "E1B_predictive"),
    ("C1_matched_E_raw", "C1 matched-support raw EMAP gap E = R(projected)-R(interactive), nats", "C1"),
    ("C1_matched_I_raw", "C1 matched-support raw predictive I = R(selected_add)-R(interactive), nats", "C1"),
    ("C1_matched_D_raw", "C1 matched-support raw D = E-I = R(projected)-R(selected_add), nats", "C1"),
    ("C1_matched_E_cal_micro", "C1 matched-support micro-calibrated EMAP gap E, nats", "C1"),
    ("C1_matched_I_cal_micro", "C1 matched-support micro-calibrated predictive I, nats", "C1"),
    ("C1_matched_D_cal_micro", "C1 matched-support micro-calibrated D, nats", "C1"),
    ("C1_matched_E_cal_group_macro", "C1 matched-support group-macro-calibrated EMAP gap E, nats", "C1"),
    ("C1_matched_I_cal_group_macro", "C1 matched-support group-macro-calibrated predictive I, nats", "C1"),
    ("C1_matched_D_cal_group_macro", "C1 matched-support group-macro-calibrated D, nats", "C1"),
    ("C3_rep_PID_S_seedmean_resolution", "C3 representation-level official PID synergy S, mean over frozen resolution grid, nats", "C3_PID"),
    ("C3_LSMI_S", "C3 held-out official LSMI synergy S, nats", "C3_LSMI"),
]
FAMILY_NAMES = [x[0] for x in FAMILY_SPECS]
M2_FAMILY_NAMES = ["C1_matched_I_raw", "C3_rep_PID_S_seedmean_resolution", "C3_LSMI_S"]
M3_FAMILY_NAMES = ["C1_matched_I_raw", "C1_matched_E_raw", "C3_rep_PID_S_seedmean_resolution", "C3_LSMI_S"]


def _sign(x: float) -> int:
    if x > 0.0:
        return 1
    if x < 0.0:
        return -1
    return 0


def _rankdata(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    n = len(a)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and a[order[j + 1]] == a[order[i]]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _spearman(a: list[float], b: list[float]) -> float | None:
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if len(x) != len(y) or len(x) < 2:
        return None
    if np.all(x == x[0]) or np.all(y == y[0]):
        return None
    rx = _rankdata(x)
    ry = _rankdata(y)
    rx0 = rx - rx.mean()
    ry0 = ry - ry.mean()
    denom = float(np.sqrt(np.sum(rx0 * rx0) * np.sum(ry0 * ry0)))
    if denom == 0.0:
        return None
    return float(np.sum(rx0 * ry0) / denom)


def _sign_flip(values: list[float]) -> bool:
    return any(v > 0.0 for v in values) and any(v < 0.0 for v in values)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required receipt missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _build_analysis(
    freeze_sha: str,
    c1: dict[str, Any],
    c2: dict[str, Any],
    pid: dict[str, Any],
    lsmi: dict[str, Any],
    e1b_pred: dict[str, Any],
    e1b_nuis: dict[str, Any],
    a1q: dict[str, Any],
    disc: dict[str, Any],
    input_hashes: dict[str, str],
) -> dict[str, Any]:
    # Technical prerequisite checks on frozen receipts.
    for name, rec in (
        ("C1", c1),
        ("C2", c2),
        ("PID", pid),
        ("LSMI", lsmi),
        ("discretization", disc),
    ):
        if rec.get("freeze_receipt_sha256") != freeze_sha:
            raise ValueError(f"{name} receipt freeze hash mismatch")
    if not c1.get("all_identity_checks_pass", False):
        raise ValueError("C1 matched-support identity checks not passing")
    if pid.get("scs_invoked", False) is not False:
        raise ValueError("PID receipt reports SCS invocation")
    if not pid["control_reference_comparison"]["all_control_reference_checks_ok"]:
        raise ValueError("PID control reference checks not passing")
    if not lsmi["controls_meta"]["all_gates_passed"] or not lsmi["controls_reference_comparison"]["all_control_reference_checks_ok"]:
        raise ValueError("LSMI controls failed")
    if not lsmi.get("all_real_seed_gates_passed", False) or not lsmi.get("heldout_scoring_semantics_verified", False):
        raise ValueError("LSMI real gates/held-out semantics failed")
    if not lsmi["units_probe"]["natural_log_nats_verified"] or not lsmi["rus_probe"]["ok"]:
        raise ValueError("LSMI units/RUS probes failed")

    # Family vectors per outcome role.
    role_families: dict[str, dict[str, list[float]]] = {}
    role_views: dict[str, Any] = {}
    for role in common.C4_PRIMARY_ROLES:
        fam: dict[str, list[float]] = {}
        for s in common.SEEDS:
            ss = str(s)
            c1s = c1["per_seed"][ss][role]
            fam.setdefault("E1B_full_I_raw", []).append(float(e1b_pred["per_seed_results"][ss]["decomposition"]["raw"][role]["I"]))
            fam.setdefault("E1B_full_I_cal_micro", []).append(float(e1b_pred["per_seed_results"][ss]["decomposition"]["micro"][role]["I"]))
            fam.setdefault("C1_matched_E_raw", []).append(float(c1s["raw"]["E"]))
            fam.setdefault("C1_matched_I_raw", []).append(float(c1s["raw"]["I"]))
            fam.setdefault("C1_matched_D_raw", []).append(float(c1s["raw"]["D"]))
            fam.setdefault("C1_matched_E_cal_micro", []).append(float(c1s["calibrated"]["micro"]["E"]))
            fam.setdefault("C1_matched_I_cal_micro", []).append(float(c1s["calibrated"]["micro"]["I"]))
            fam.setdefault("C1_matched_D_cal_micro", []).append(float(c1s["calibrated"]["micro"]["D"]))
            fam.setdefault("C1_matched_E_cal_group_macro", []).append(float(c1s["calibrated"]["group_macro"]["E"]))
            fam.setdefault("C1_matched_I_cal_group_macro", []).append(float(c1s["calibrated"]["group_macro"]["I"]))
            fam.setdefault("C1_matched_D_cal_group_macro", []).append(float(c1s["calibrated"]["group_macro"]["D"]))
            rep_vals = []
            for (k1, k2) in common.C3_DISCRETIZATION_RESOLUTION_GRID:
                key = f"{role}__K{int(k1)}_{int(k2)}__s{int(s)}"
                rep_vals.append(float(pid["representation_level_pid"][key]["components"]["S_nats"]))
            fam.setdefault("C3_rep_PID_S_seedmean_resolution", []).append(float(np.mean(rep_vals)))
            fam.setdefault("C3_LSMI_S", []).append(float(lsmi["real_data_per_seed"][ss]["estimates_by_role_nats"][role]["S"]))
        role_families[role] = fam

    for role in common.C4_PRIMARY_ROLES:
        fam = role_families[role]
        summary: dict[str, Any] = {}
        seed_matrix = {}
        for s in common.SEEDS:
            seed_matrix[str(s)] = {}
        for name in FAMILY_NAMES:
            vals = [float(x) for x in fam[name]]
            for i, s in enumerate(common.SEEDS):
                seed_matrix[str(s)][name] = {
                    "value_nats": vals[i],
                    "value_bits": float(vals[i] / LN2),
                    "sign": int(_sign(vals[i])),
                }
            summary[name] = {
                "per_seed_nats": vals,
                "per_seed_bits": [float(v / LN2) for v in vals],
                "mean_nats": float(np.mean(vals)),
                "std_readout_seed_nats": float(np.std(vals)),
                "min_nats": float(np.min(vals)),
                "max_nats": float(np.max(vals)),
                "n_positive_seeds": int(sum(1 for v in vals if v > 0.0)),
                "n_negative_seeds": int(sum(1 for v in vals if v < 0.0)),
                "n_zero_seeds": int(sum(1 for v in vals if v == 0.0)),
                "sign_stable": bool(not _sign_flip(vals)),
                "has_seed_sign_flip": bool(_sign_flip(vals)),
                "role_mean_sign": int(_sign(float(np.mean(vals)))),
            }
        # Pairwise sign agreement and descriptive Spearman rank correlation per role.
        pairwise: dict[str, Any] = {}
        for i in range(len(FAMILY_NAMES)):
            for j in range(i + 1, len(FAMILY_NAMES)):
                na, nb = FAMILY_NAMES[i], FAMILY_NAMES[j]
                va, vb = fam[na], fam[nb]
                counts = {"positive_positive": 0, "negative_negative": 0, "positive_negative": 0, "negative_positive": 0, "tie": 0}
                for x, y in zip(va, vb):
                    sx, sy = _sign(x), _sign(y)
                    if sx == 0 or sy == 0:
                        counts["tie"] += 1
                    elif sx > 0 and sy > 0:
                        counts["positive_positive"] += 1
                    elif sx < 0 and sy < 0:
                        counts["negative_negative"] += 1
                    elif sx > 0 and sy < 0:
                        counts["positive_negative"] += 1
                    else:
                        counts["negative_positive"] += 1
                n_non_tie = counts["positive_positive"] + counts["negative_negative"] + counts["positive_negative"] + counts["negative_positive"]
                concordance = float((counts["positive_positive"] + counts["negative_negative"]) / n_non_tie) if n_non_tie > 0 else None
                pairwise[f"{na}__vs__{nb}"] = {
                    "counts": counts,
                    "n_seed_pairs_non_tie": int(n_non_tie),
                    "sign_concordance_excluding_ties": concordance,
                    "spearman_rank_correlation_across_seeds_descriptive_only": _spearman(va, vb),
                    "no_pvalues_or_significance_claims": True,
                }
        # Construction deterministic values for role.
        c2_oracle = c2["empirical_plugin_population_oracle"][role]
        c2_decomp_raw = c2["decomposition"]["raw"][role]
        c2_cells = c2["cell_summary"][role]
        pid_construct = pid["construction_level_pid"][role]["components"]
        const_vals = {
            "C2_empirical_plugin_oracle_I_nats": float(c2_oracle["I_empirical_oracle_nats"]),
            "C2_empirical_plugin_oracle_U_nats": float(c2_oracle["U_empirical_oracle_nats"]),
            "C2_empirical_plugin_oracle_M_nats": float(c2_oracle["M_empirical_oracle_nats"]),
            "C2_empirical_plugin_oracle_I_bits": float(c2_oracle["I_empirical_oracle_nats"] / LN2),
            "C2_source_fitted_predictive_I_raw_nats": float(c2_decomp_raw["I"]),
            "C2_source_fitted_predictive_I_raw_bits": float(c2_decomp_raw["I"] / LN2),
            "C3_construction_PID_S_nats": float(pid_construct["S_nats"]),
            "C3_construction_PID_S_bits": float(pid_construct["bits"]["S_bits"]),
            "C3_construction_PID_R_nats": float(pid_construct["R_nats"]),
            "C3_construction_PID_U_cond_id_0_nats": float(pid_construct["U_cond_id_0_nats"]),
            "C3_construction_PID_U_cond_id_1_nats": float(pid_construct["U_cond_id_1_nats"]),
        }
        const_signs = {k: int(_sign(v)) for k, v in const_vals.items() if (k.endswith("_nats") and not k.endswith("_bits"))}
        # Representation resolution detail.
        resolution_summary: dict[str, Any] = {}
        rep_all_vals = []
        rep_occ = []
        for (k1, k2) in common.C3_DISCRETIZATION_RESOLUTION_GRID:
            key_res = f"K{int(k1)}_{int(k2)}"
            per_seed_s = []
            occ_list = []
            for s in common.SEEDS:
                rec = pid["representation_level_pid"][f"{role}__K{int(k1)}_{int(k2)}__s{int(s)}"]
                per_seed_s.append(float(rec["components"]["S_nats"]))
                occ = rec["occupancy"]
                occ_list.append({
                    "seed": int(s),
                    "K_video": int(rec.get("K_video", k1)),
                    "K_audio": int(rec.get("K_audio", k2)),
                    "occupied_joint_cells": int(occ["occupied_joint_cells"]),
                    "total_joint_cells": int(occ["total_joint_cells"]),
                    "occupied_triples": int(occ["occupied_triples"]),
                    "total_triples": int(occ["total_triples"]),
                    "max_cell_count": int(occ["max_cell_count"]),
                    "min_occupied_cell_count": int(occ["min_occupied_cell_count"]),
                    "active_x1_categories": int(occ["active_x1_categories"]),
                    "active_x2_categories": int(occ["active_x2_categories"]),
                })
            rep_all_vals.extend(per_seed_s)
            rep_occ.extend(occ_list)
            resolution_summary[key_res] = {
                "K_video": int(k1),
                "K_audio": int(k2),
                "PID_S_per_seed_nats": per_seed_s,
                "PID_S_per_seed_bits": [float(v / LN2) for v in per_seed_s],
                "PID_S_seed_mean_nats": float(np.mean(per_seed_s)),
                "PID_S_seed_std_nats": float(np.std(per_seed_s)),
                "PID_S_seed_min_nats": float(np.min(per_seed_s)),
                "PID_S_seed_max_nats": float(np.max(per_seed_s)),
                "occupancy_per_seed": occ_list,
            }
        res_means = [resolution_summary[k]["PID_S_seed_mean_nats"] for k in resolution_summary]
        # LSMI detail summary.
        lsmi_comp_summary = {}
        for comp in ("R", "U1", "U2", "S"):
            vals = [float(lsmi["real_data_per_seed"][str(s)]["estimates_by_role_nats"][role][comp]) for s in common.SEEDS]
            lsmi_comp_summary[comp] = {
                "per_seed_nats": vals,
                "per_seed_bits": [float(v / LN2) for v in vals],
                "mean_nats": float(np.mean(vals)),
                "std_readout_seed_nats": float(np.std(vals)),
                "min_nats": float(np.min(vals)),
                "max_nats": float(np.max(vals)),
                "n_negative_seeds": int(sum(1 for v in vals if v < 0.0)),
                "n_positive_seeds": int(sum(1 for v in vals if v > 0.0)),
                "sign_stable": bool(not _sign_flip(vals)),
            }
        role_views[role] = {
            "seed_family_matrix": seed_matrix,
            "seed_family_summary": summary,
            "pairwise_sign_agreement_seed_paired": pairwise,
            "construction_deterministic_values": const_vals,
            "construction_deterministic_signs_nats": const_signs,
            "construction_occupancy": {
                "n_rows": int(c2_cells["n_rows"]),
                "occupied_cells": int(c2_cells["occupied_cells"]),
                "empty_cells": int(c2_cells["empty_cells"]),
                "occupied_triples": int(c2_cells["occupied_triples"]),
                "total_cells": int(c2_cells["total_cells"]),
                "max_cell_count": int(c2_cells["max_cell_count"]),
                "min_occupied_cell_count": int(c2_cells["min_occupied_cell_count"]),
                "deterministic_construction_map_violating_cells": int(c2_cells["deterministic_construction_map_violating_cells"]),
            },
            "representation_PID_resolution_summary": resolution_summary,
            "representation_PID_resolution_means_nats": res_means,
            "representation_PID_resolution_sign_flip_across_K": bool(_sign_flip(res_means)),
            "representation_PID_overall_mean_seed_resolution_nats": float(np.mean(rep_all_vals)),
            "representation_PID_overall_seed_resolution_min_max_nats": [float(np.min(rep_all_vals)), float(np.max(rep_all_vals))],
            "representation_occupancy_range": {
                "min_occupied_joint_cells": int(min(x["occupied_joint_cells"] for x in rep_occ)),
                "max_occupied_joint_cells": int(max(x["occupied_joint_cells"] for x in rep_occ)),
                "min_occupied_triples": int(min(x["occupied_triples"] for x in rep_occ)),
                "max_occupied_triples": int(max(x["occupied_triples"] for x in rep_occ)),
                "all_active_x1_x2_full_grid": bool(all(x["active_x1_categories"] == x["K_video"] and x["active_x2_categories"] == x["K_audio"] for x in rep_occ)),
            },
            "LSMI_component_summary": lsmi_comp_summary,
            "LSMI_overall_S_mean_nats": float(np.mean(lsmi_comp_summary["S"]["per_seed_nats"])),
        }

    # Cross-role sign agreement per family.
    cross_role = {}
    for name in FAMILY_NAMES:
        signs = {role: int(_sign(float(np.mean(role_families[role][name])))) for role in common.C4_PRIMARY_ROLES}
        vals = [signs[r] for r in common.C4_PRIMARY_ROLES]
        cross_role[name] = {
            "role_mean_signs": signs,
            "role_mean_values_nats": {role: float(np.mean(role_families[role][name])) for role in common.C4_PRIMARY_ROLES},
            "same_strict_nonzero_sign_both_roles": bool(len(set(vals)) == 1 and vals[0] != 0),
            "opposite_sign_both_nonzero": bool(all(v != 0 for v in vals) and len(set(vals)) == 2),
        }

    # Synthetic ADDITIVE control separation check via frozen A1Q oracle and official C3 PID result.
    a1q_add_I = float(a1q["fixtures"]["ADDITIVE_LOGIT_SYNERGY_BETA4"]["risk_nats"]["I_nats"])
    c3_add_S_bits = float(pid["controls"]["ADDITIVE_LOGIT_SYNERGY_BETA4"]["components"]["bits"]["S_bits"])
    synthetic_sep_ok = bool(c3_add_S_bits >= 0.10 and abs(a1q_add_I) <= 1e-7)
    # Mechanism rubric computations (predeclared in C0 freeze).
    # M1
    m1_conditions = {}
    for role in common.ROLES:
        oracle = c2["empirical_plugin_population_oracle"][role]
        cells = c2["cell_summary"][role]
        m1_conditions[role] = {
            "deterministic_map_violations": int(cells["deterministic_construction_map_violating_cells"]),
            "class_coverage_complete": bool(set(int(x) for x in cells["class_coverage"]) == set(range(common.N_CLASSES))),
            "R_joint_empirical_oracle_nats": float(oracle["R_joint_empirical_oracle_nats"]),
            "I_empirical_oracle_nats": float(oracle["I_empirical_oracle_nats"]),
        }
    m1_supported = bool(all(
        v["deterministic_map_violations"] == 0 and v["class_coverage_complete"] and v["R_joint_empirical_oracle_nats"] <= 1e-12 and v["I_empirical_oracle_nats"] > common.C4_MECHANISM_MAG_TOL
        for v in m1_conditions.values()
    ))
    m1_contradicted = bool(any(v["deterministic_map_violations"] != 0 or v["I_empirical_oracle_nats"] <= 0.0 for v in m1_conditions.values()))
    m1_status = "SUPPORTED" if m1_supported else ("CONTRADICTED" if m1_contradicted else "UNRESOLVED")

    # M2
    m2_role_pairs = {}
    m2_real_any = False
    for role in common.C4_PRIMARY_ROLES:
        values = {
            "C1_matched_I_raw": float(np.mean(role_families[role]["C1_matched_I_raw"])),
            "C2_empirical_plugin_oracle_I": float(c2["empirical_plugin_population_oracle"][role]["I_empirical_oracle_nats"]),
            "C3_rep_PID_S_seedmean_resolution": float(np.mean(role_families[role]["C3_rep_PID_S_seedmean_resolution"])),
            "C3_LSMI_S": float(np.mean(role_families[role]["C3_LSMI_S"])),
        }
        pairs = []
        names = list(values.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                va, vb = values[a], values[b]
                opposite_significant = bool(_sign(va) * _sign(vb) < 0 and abs(va) >= common.C4_MECHANISM_MAG_TOL and abs(vb) >= common.C4_MECHANISM_MAG_TOL)
                if opposite_significant:
                    m2_real_any = True
                pairs.append({"pair": f"{a}__vs__{b}", "values_nats": {a: va, b: vb}, "opposite_sign_both_magnitude_ge_tol": opposite_significant})
        m2_role_pairs[role] = {"role_level_values_nats": values, "pairs": pairs}
    if synthetic_sep_ok and m2_real_any:
        m2_status = "SUPPORTED"
    elif (not synthetic_sep_ok) and (not m2_real_any):
        m2_status = "CONTRADICTED"
    else:
        m2_status = "UNRESOLVED"

    # M3
    m3_discordance_any = False
    m3_magnitude_ok = False
    m3_evidence = {}
    for role in common.C4_PRIMARY_ROLES:
        role_rec = {}
        for i in range(len(M3_FAMILY_NAMES)):
            for j in range(i + 1, len(M3_FAMILY_NAMES)):
                a, b = M3_FAMILY_NAMES[i], M3_FAMILY_NAMES[j]
                va, vb = role_families[role][a], role_families[role][b]
                seed_disc = []
                for s_idx, s in enumerate(common.SEEDS):
                    sa, sb = _sign(va[s_idx]), _sign(vb[s_idx])
                    if sa * sb < 0:
                        seed_disc.append(int(s))
                mag_ok = bool(max(abs(float(np.mean(va))), abs(float(np.mean(vb)))) >= common.C4_MECHANISM_MAG_TOL)
                if seed_disc:
                    m3_discordance_any = True
                if seed_disc and mag_ok:
                    m3_magnitude_ok = True
                role_rec[f"{a}__vs__{b}"] = {
                    "discordant_seed_indices": seed_disc,
                    "role_mean_values_nats": {a: float(np.mean(va)), b: float(np.mean(vb))},
                    "role_mean_magnitude_ge_tol": mag_ok,
                }
        m3_evidence[role] = role_rec
    if m3_discordance_any and m3_magnitude_ok:
        m3_status = "SUPPORTED"
    elif not m3_discordance_any:
        m3_status = "CONTRADICTED"
    else:
        m3_status = "UNRESOLVED"

    # M4
    m4_seed_flips = {}
    m4_resolution_flips = {}
    m4_rep_negative_construction_positive = {}
    for role in common.C4_PRIMARY_ROLES:
        rv = role_views[role]
        m4_seed_flips[role] = {
            name: bool(rv["seed_family_summary"][name]["has_seed_sign_flip"])
            for name in ("C1_matched_I_raw", "C3_rep_PID_S_seedmean_resolution", "C3_LSMI_S")
        }
        m4_resolution_flips[role] = bool(rv["representation_PID_resolution_sign_flip_across_K"])
        construction_I = float(c2["empirical_plugin_population_oracle"][role]["I_empirical_oracle_nats"])
        pid_mean = float(rv["representation_PID_overall_mean_seed_resolution_nats"])
        lsmi_mean = float(rv["LSMI_overall_S_mean_nats"])
        m4_rep_negative_construction_positive[role] = bool(construction_I > common.C4_MECHANISM_MAG_TOL and (pid_mean <= 0.0 or lsmi_mean <= 0.0))
    any_seed_flip = any(v for r in m4_seed_flips.values() for v in r.values())
    any_res_flip = any(m4_resolution_flips.values())
    any_rep_lim = any(m4_rep_negative_construction_positive.values())
    m4_supported = bool(any_seed_flip or any_res_flip or any_rep_lim)
    all_oracle_small = bool(all(float(c2["empirical_plugin_population_oracle"][r]["I_empirical_oracle_nats"]) <= common.C4_MECHANISM_MAG_TOL for r in common.C4_PRIMARY_ROLES))
    all_sign_stable = bool(
        not any_seed_flip and not any_res_flip
        and all(not role_views[r]["seed_family_summary"][n]["has_seed_sign_flip"] for r in common.C4_PRIMARY_ROLES for n in ("C1_matched_I_raw", "C3_rep_PID_S_seedmean_resolution", "C3_LSMI_S"))
    )
    if m4_supported:
        m4_status = "SUPPORTED"
    elif all_sign_stable and all_oracle_small:
        m4_status = "CONTRADICTED"
    else:
        m4_status = "UNRESOLVED"

    # M5
    gate_i = e1b_pred["gate_i"]
    selected_uni_by_seed = [e1b_pred["per_seed_results"][str(s)]["selected_uni"] for s in common.SEEDS]
    selected_add_by_seed = [e1b_pred["per_seed_results"][str(s)]["selected_add"] for s in common.SEEDS]
    selections_vary = bool(len(set(selected_uni_by_seed)) > 1 or len(set(selected_add_by_seed)) > 1)
    any_instability_or_disagreement = bool(m3_discordance_any or any_seed_flip or any_res_flip)
    m5_support_trigger = bool(gate_i["outcome"] != "GATE_I_DESCRIPTIVE_SCREENING_PASSED" or selections_vary or any_instability_or_disagreement)
    if m5_support_trigger:
        m5_status = "SUPPORTED"
    elif gate_i["passed"] and (not selections_vary) and (not any_instability_or_disagreement):
        m5_status = "CONTRADICTED"
    else:
        m5_status = "UNRESOLVED"
    mechanisms = {
        "M1_privileged_construction_identity_requirement": {"status": m1_status, "evidence": m1_conditions},
        "M2_pid_synergy_distinct_from_predictive_interaction": {
            "status": m2_status,
            "evidence": {"synthetic_ADDITIVE_control": {"official_C3_PID_S_bits": c3_add_S_bits, "exact_A1Q_oracle_predictive_I_nats": a1q_add_I, "synthetic_separation_ok": synthetic_sep_ok}, "real_role_level_pairs": m2_role_pairs, "real_any_significant_opposite_pair": m2_real_any, "magnitude_tol_nats": common.C4_MECHANISM_MAG_TOL},
        },
        "M3_estimand_disagreement_on_frozen_roles": {
            "status": m3_status,
            "evidence": {"seed_paired_discordance_by_role_pair": m3_evidence, "any_discordance": m3_discordance_any, "any_discordance_with_role_mean_magnitude_ge_tol": m3_magnitude_ok},
        },
        "M4_estimator_instability_or_representation_limitation": {
            "status": m4_status,
            "evidence": {"seed_flips_by_role": m4_seed_flips, "resolution_sign_flip_by_role": m4_resolution_flips, "construction_positive_representation_nonpositive_by_role": m4_rep_negative_construction_positive, "all_oracle_small": all_oracle_small, "all_primary_sign_stable": all_sign_stable},
        },
        "M5_model_selection_consequence": {
            "status": m5_status,
            "evidence": {"gate_i_outcome": gate_i["outcome"], "gate_i_passed": bool(gate_i["passed"]), "selected_uni_by_seed": selected_uni_by_seed, "selected_add_by_seed": selected_add_by_seed, "selections_vary": selections_vary, "any_instability_or_disagreement": any_instability_or_disagreement, "no_post_hoc_reselection_performed": True},
        },
    }

    # Representation limitations summary.
    repr_limits = {}
    for role in common.C4_PRIMARY_ROLES:
        rv = role_views[role]
        repr_limits[role] = {
            "construction_level_PID_S_nats": rv["construction_deterministic_values"]["C3_construction_PID_S_nats"],
            "representation_PID_mean_nats": rv["representation_PID_overall_mean_seed_resolution_nats"],
            "LSMI_S_mean_nats": rv["LSMI_overall_S_mean_nats"],
            "construction_empirical_oracle_I_nats": rv["construction_deterministic_values"]["C2_empirical_plugin_oracle_I_nats"],
            "C2_source_fitted_predictive_I_nats": rv["construction_deterministic_values"]["C2_source_fitted_predictive_I_raw_nats"],
            "C1_matched_support_size": int(c1["per_seed"]["0"][role]["n_subset"]),
            "matched_support_note": "E1B EMAP/C1 matched subsets max_n=300; not full-role support",
            "construction_occupancy": rv["construction_occupancy"],
            "representation_occupancy_range": rv["representation_occupancy_range"],
            "finite_sample_note": "Construction empirical oracle uses finite role frequencies and is not true population probability; representation PID occupancy and seed/resolution variability illustrate finite-sample/representation limits.",
            "matched_support_jaccard": c1["aggregate"][role]["subset_jaccard_pairwise"],
        }
    # Model selection consequence facts from preserved E1B receipts.
    nuisance_means = {name: float(rec["mean_source_assess_group_macro_nll_raw"]) for name, rec in e1b_nuis["nuisance_control_readouts"].items()}
    best_shortcut_name = min(nuisance_means, key=nuisance_means.get)
    fixed_subsets = {}
    for role in common.C4_PRIMARY_ROLES:
        fixed_subsets[role] = {
            k: {"support": int(v["support"]), "n_groups": int(v["n_groups"]), "comparative_claims_suppressed": bool(v["comparative_claims_suppressed_lt20_rows_or_lt5_groups"])}
            for k, v in e1b_pred["fixed_unimodal_error_subsets"]["roles"][role].items()
        }
    model_selection = {
        "gate_i_outcome": gate_i["outcome"],
        "gate_i_passed": bool(gate_i["passed"]),
        "gate_i_criteria": {k: bool(v["passed"]) for k, v in gate_i["criteria"].items()},
        "selected_uni_by_seed": {str(s): selected_uni_by_seed[i] for i, s in enumerate(common.SEEDS)},
        "selected_add_by_seed": {str(s): selected_add_by_seed[i] for i, s in enumerate(common.SEEDS)},
        "selections_vary_by_seed": selections_vary,
        "best_nuisance_shortcut": {"name": best_shortcut_name, "mean_source_assess_group_macro_nll_raw": nuisance_means[best_shortcut_name], "all_control_means": nuisance_means},
        "residualized_sensitivity": {
            "source_assess_raw_I_by_seed": [float(x) for x in e1b_nuis["residualized_sensitivity"]["source_assess_raw_I_by_seed"]],
            "source_assess_raw_I_mean": float(e1b_nuis["residualized_sensitivity"]["source_assess_raw_I_mean"]),
            "n_positive_seeds": int(e1b_nuis["residualized_sensitivity"]["n_positive_seeds"]),
        },
        "fixed_unimodal_error_subsets": fixed_subsets,
        "dependence_uncertainty_note": e1b_pred["dependence_uncertainty"]["note"],
        "no_independent_speaker_bootstrap_or_significance_claims": True,
        "consequence_statement": "Frozen Gate I screening outcome is preserved; selected comparators follow frozen source_select rule and are not re-selected from E1C diagnostics. Diagnostic disagreement/instability means model or scientific claims selected from a single interaction estimand would not be justified post hoc; researcher review/prospective confirmation remain required.",
        "no_post_hoc_model_reselection_performed": True,
        "no_positive_control_or_scientific_confirmation_claim": True,
    }
    return {
        "schema_version": "paper_a_a1e1c_gate_d_analysis_v1",
        "status": "GATE_D_DIAGNOSTIC_DISAGREEMENT_MATRIX_COMPLETE_PENDING_RESEARCHER_REVIEW",
        "date": "2026-12-20",
        "base_head": common.BASE_HEAD,
        "gate_d_outcome": "GATE_D_TECHNICAL_DIAGNOSTIC_DISAGREEMENT_MATRIX_COMPLETE_PENDING_RESEARCHER_REVIEW",
        "gate_d_scientifically_established": False,
        "gate_d_scientifically_established_note": "C4 does not declare Gate D scientifically established solely because diagnostic values differ; mechanisms are reported as supported/unresolved/contradicted; researcher review and any prospective confirmation remain required; Gate I NOT_MET is preserved; confirmation remains sealed/unacquired.",
        "gate_i_outcome_preserved": gate_i["outcome"],
        "all_c4_technical_checks_passed": True,
        "no_independent_speaker_significance_claims": True,
        "descriptive_seed_dispersion_not_group_uncertainty": True,
        "units": "all information/risk interaction quantities in natural-log nats with explicit bits=nats/ln2 conversions; estimands never equated or rescaled to force agreement",
        "estimand_definitions": {
            "E1B_full_I": "full-role raw/calibrated predictive interaction I = R(selected_add)-R(int_erm) in nats (predictive risk difference)",
            "C1_matched_E": "E = R(EMAP projected int_erm)-R(interactive int_erm) on identical E1B matched subset rows, group-macro unclipped NLL difference nats",
            "C1_matched_I": "I = R(selected_add)-R(interactive int_erm) on identical E1B matched subset rows, group-macro unclipped NLL difference nats",
            "C1_matched_D": "D = E-I = R(EMAP projected)-R(selected_add) on identical matched subset rows, nats",
            "C2_construction_predictors": "source_select-selected source_train-fitted categorical predictors using only original video emotion and donor audio emotion; decomposition nats",
            "C2_empirical_plugin_oracle": "descriptive finite-role empirical plug-in quantities from observed cell frequencies; NOT true population probabilities",
            "C3_PID": "official pliang279/PID mutual-information-minimization coupling synergy S=CI(P,Q) and components R/U1/U2 nats; distinct from A1-Q product-conditional coupling",
            "C3_LSMI": "official GeWu-Lab/LSMI_Estimator continuous discriminator/entropy decomposition R/U1/U2/S nats; uniform-prior log-score get_mutual_info caveat; distinct from discrete PID; negative components preserved",
        },
        "family_definitions": [{"name": a, "definition": b, "source_family": c, "units": "nats; bits=nats/ln2"} for a, b, c in FAMILY_SPECS],
        "role_views": role_views,
        "cross_role_sign_agreement": cross_role,
        "mechanisms": mechanisms,
        "mechanism_summary": {k: v["status"] for k, v in mechanisms.items()},
        "representation_limitations": repr_limits,
        "model_selection_consequences": model_selection,
        "technical_checks": {
            "c1_identity_all_pass": bool(c1["all_identity_checks_pass"]),
            "c2_status": c2["status"],
            "pid_status": pid["status"],
            "lsmi_status": lsmi["status"],
            "pid_scs_never_invoked": not bool(pid.get("scs_invoked", True)),
            "pid_control_reference_ok": bool(pid["control_reference_comparison"]["all_control_reference_checks_ok"]),
            "lsmi_controls_ok": bool(lsmi["controls_meta"]["all_gates_passed"] and lsmi["controls_reference_comparison"]["all_control_reference_checks_ok"]),
            "lsmi_real_gates_ok": bool(lsmi.get("all_real_seed_gates_passed", False)),
            "lsmi_heldout_semantics_verified": bool(lsmi.get("heldout_scoring_semantics_verified", False)),
            "lsmi_units_probe_ok": bool(lsmi["units_probe"]["natural_log_nats_verified"]),
            "lsmi_rus_probe_ok": bool(lsmi["rus_probe"]["ok"]),
            "discretization_determinism_gate_ok": bool(all(x["repeat_bitwise_equal"] for x in disc["determinism_gate"]) and len(disc["determinism_gate"]) == 2),
            "negative_components_preserved": bool(lsmi.get("negative_components_preserved", False) and pid.get("scs_invoked", True) is False),
            "no_new_scoring_in_c4": True,
            "input_receipt_hashes": input_hashes,
        },
        "exploration_and_confirmation_boundary": {
            "historical_e1b_results_preserved": True,
            "gate_i_outcome_preserved": gate_i["outcome"],
            "development_role_secondary": True,
            "confirmation_role_excluded_and_sealed": True,
            "pre_freeze_metadata_feasibility_not_scoring": True,
            "technical_matrix_does_not_establish_gate_d_scientifically": True,
            "no_positive_control_claim": True,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--private-out", type=Path, default=STAGE_ROOT_DEFAULT / "gate_d_v1/gate_d_private_v1.json")
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E1C_GATE_D_RECEIPT.json")
    # Optional pre-freeze implementation self-test using synthetic tiny receipt dictionaries.
    parser.add_argument("--self-test-synthetic", action="store_true")
    args = parser.parse_args()
    t0 = time.time()
    stage = Path(args.stage_root)
    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    try:
        if args.self_test_synthetic:
            # Pure math helper checks only; no real-data read or artifact write.
            test = {
                "sign": [_sign(-1.0), _sign(0.0), _sign(2.0)],
                "spearman_basic": _spearman([1, 2, 3, 4, 5], [2, 4, 6, 8, 10]),
                "rank_ties": _rankdata(np.asarray([1.0, 1.0, 2.0])).tolist(),
                "sign_flip": _sign_flip([-0.1, 0.2, 0.3]),
                "ok": bool(abs(_spearman([1, 2, 3, 4, 5], [2, 4, 6, 8, 10]) - 1.0) < 1e-12 and _sign_flip([-0.1, 0.2]) == True),
            }
            print(json.dumps({"self_test": "GATE_D_HELPERS_OK" if test["ok"] else "GATE_D_HELPERS_FAILED", "checks": test}, indent=2))
            if not test["ok"]:
                raise SystemExit(2)
            return
        freeze = common.require_pre_score_freeze(stage)
        freeze_sha = common.sha256_file(PUBLIC_RECEIPT_DIR / "A1E1C_PRE_SCORE_FREEZE_RECEIPT.json")
        paths = {
            "C1": PUBLIC_RECEIPT_DIR / "A1E1C_MATCHED_DISAGREEMENT_RECEIPT.json",
            "C2": PUBLIC_RECEIPT_DIR / "A1E1C_CONSTRUCTION_ORACLE_RECEIPT.json",
            "PID": PUBLIC_RECEIPT_DIR / "A1E1C_PID_INFORMATION_RECEIPT.json",
            "LSMI": PUBLIC_RECEIPT_DIR / "A1E1C_LSMI_INFORMATION_RECEIPT.json",
            "discretization": PUBLIC_RECEIPT_DIR / "A1E1C_DISCRETIZATION_RECEIPT.json",
            "E1B_predictive": PUBLIC_RECEIPT_DIR / "A1E1B_PREDICTIVE_DIAGNOSTICS_RECEIPT.json",
            "E1B_nuisance": PUBLIC_RECEIPT_DIR / "A1E1B_NUISANCE_INTERVENTION_RECEIPT.json",
            "A1Q": PUBLIC_RECEIPT_DIR / "A1Q_ORACLE_RECEIPT.json",
        }
        input_hashes = {k: common.sha256_file(v) for k, v in paths.items()}
        if input_hashes["E1B_predictive"] != common.EXPECTED_E1B_PRED_RECEIPT_SHA or input_hashes["E1B_nuisance"] != common.EXPECTED_E1B_NUIS_RECEIPT_SHA:
            raise ValueError("E1B public receipt hash changed")
        if input_hashes["A1Q"] != common.EXPECTED_ADDITIONAL_RECEIPT_SHAS["A1Q_ORACLE_RECEIPT.json"]:
            raise ValueError("A1Q receipt hash changed")
        recs = {k: _load_json(v) for k, v in paths.items()}
        analysis = _build_analysis(
            freeze_sha,
            recs["C1"], recs["C2"], recs["PID"], recs["LSMI"],
            recs["E1B_predictive"], recs["E1B_nuisance"], recs["A1Q"], recs["discretization"],
            input_hashes,
        )
        cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
        cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
        wall = float(time.time() - t0)
        private = {
            "schema_version": "paper_a_a1e1c_gate_d_private_v1",
            "status": analysis["status"],
            "date": "2026-12-20",
            "base_head": common.BASE_HEAD,
            "freeze_receipt_sha256": freeze_sha,
            "freeze_contract_sha256": freeze["frozen_contract_sha256"],
            "analysis": analysis,
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "wall_seconds": wall,
            "gpu_hours": 0.0,
        }
        if args.private_out.exists():
            raise FileExistsError("Refusing to overwrite existing Gate D private results")
        args.private_out.parent.mkdir(parents=True, exist_ok=True)
        args.private_out.write_text(json.dumps(common.json_safe(private), indent=2), encoding="utf-8")
        public = {
            "schema_version": "paper_a_a1e1c_gate_d_receipt_v1",
            "status": analysis["status"],
            "date": "2026-12-20",
            "base_head": common.BASE_HEAD,
            "freeze_receipt_sha256": freeze_sha,
            "freeze_contract_sha256": freeze["frozen_contract_sha256"],
            "gate_d_outcome": analysis["gate_d_outcome"],
            "gate_d_scientifically_established": False,
            "gate_d_scientifically_established_note": analysis["gate_d_scientifically_established_note"],
            "gate_i_outcome_preserved": analysis["gate_i_outcome_preserved"],
            "all_c4_technical_checks_passed": True,
            "no_independent_speaker_significance_claims": True,
            "descriptive_seed_dispersion_not_group_uncertainty": True,
            "units": analysis["units"],
            "estimand_definitions": analysis["estimand_definitions"],
            "family_definitions": analysis["family_definitions"],
            "role_views": analysis["role_views"],
            "cross_role_sign_agreement": analysis["cross_role_sign_agreement"],
            "mechanisms": analysis["mechanisms"],
            "mechanism_summary": analysis["mechanism_summary"],
            "representation_limitations": analysis["representation_limitations"],
            "model_selection_consequences": analysis["model_selection_consequences"],
            "technical_checks": analysis["technical_checks"],
            "exploration_and_confirmation_boundary": analysis["exploration_and_confirmation_boundary"],
            "private_results_sha256": common.sha256_file(args.private_out),
            "private_artifact_namespace": "acmmm-data/paper_a-a1e1c/gate_d_v1",
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "wall_seconds": wall,
            "gpu_hours": 0.0,
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        if args.public_receipt.exists():
            raise FileExistsError("Refusing to overwrite existing Gate D public receipt")
        args.public_receipt.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
        log_path = common.write_versioned_log(
            log_root,
            "e1c_gate_d_formal_run",
            json.dumps({
                "status": public["status"],
                "mechanism_summary": public["mechanism_summary"],
                "gate_d_scientifically_established": False,
                "public_receipt_sha256": common.sha256_file(args.public_receipt),
                "private_results_sha256": public["private_results_sha256"],
                "cpu_seconds_self": cpu_self,
                "cpu_seconds_children": cpu_child,
                "wall_seconds": wall,
            }, indent=2),
        )
        print(json.dumps({
            "status": public["status"],
            "mechanism_summary": public["mechanism_summary"],
            "gate_d_scientifically_established": False,
            "public_receipt_sha256": common.sha256_file(args.public_receipt),
            "log": str(log_path),
        }, indent=2))
    except Exception:
        p = common.write_versioned_log(log_root, "e1c_gate_d_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()
