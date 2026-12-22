"""ICME-R2B-R4 E1: consolidate existing P2-P6 experimental evidence.

Reads only committed public-safe result JSONs (no private predictions/targets,
no re-fitting). Reconstructs compatible conditions and effects G/I/J across
distinct montage/support/preprocessing/cohort/scoring contracts without pooling.
Writes CONSOLIDATED_RESULTS.csv and MIS_SING_CELLS.md plus an E1 verification
receipt. Never modifies historical artifacts.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]

FIELDS = [
    "record_type", "source_stage", "contract_id", "cohort_role", "montage", "preprocessing_contract",
    "support_contract", "representation", "representation_group", "arm", "placement", "allocation_policy",
    "pca_rank", "budget", "n_participants", "alpha_or_sensitivity", "metric_primary",
    "nmse_mean", "raw_mse_mean", "pearson_r_mean", "r2_eval_mean", "r2_train_mean", "bias_mean",
    "prediction_variance_mean", "target_variance_mean", "budget_local_nmse_mean", "residual_variance_mean",
    "alpha_normalized_mean", "alpha_normalized_median", "alpha_upper_boundary_extended_rate",
    "alpha_upper_boundary_historical_rate", "alpha_lower_boundary_rate", "achieved_df_mean",
    "achieved_df_median", "n_fits", "effect_type", "effect_name", "effect_reference", "effect_mean",
    "effect_sd", "effect_min", "effect_max", "n_effect_units", "negative_count", "positive_count",
    "random_seed", "notes",
]


def load_json(rel: str):
    return json.loads((WT / rel).read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stat_mean(v):
    if isinstance(v, dict):
        if "mean" in v and isinstance(v["mean"], (int, float)):
            return float(v["mean"])
        if "interaction" in v and isinstance(v["interaction"], (int, float)):
            return float(v["interaction"])
        return None
    if isinstance(v, (int, float)) and math.isfinite(float(v)):
        return float(v)
    return None


def stat_field(v, key):
    if isinstance(v, dict):
        x = v.get(key)
        if isinstance(x, (int, float)) and math.isfinite(float(x)):
            return float(x)
    return None


def stat_row(v, effect_type, effect_name, reference=""):
    if isinstance(v, (int, float)):
        return {
            "effect_type": effect_type, "effect_name": effect_name, "effect_reference": reference,
            "effect_mean": float(v), "effect_sd": None, "effect_min": None, "effect_max": None,
            "n_effect_units": None, "negative_count": None, "positive_count": None,
        }
    if not isinstance(v, dict):
        return None
    mean = stat_mean(v)
    sd = stat_field(v, "sd_sample")
    if sd is None:
        sd = stat_field(v, "sd")
    if sd is None:
        sd = stat_field(v, "std")
    n = stat_field(v, "n")
    if n is None:
        n = stat_field(v, "n_participants")
    return {
        "effect_type": effect_type, "effect_name": effect_name, "effect_reference": reference,
        "effect_mean": mean, "effect_sd": sd, "effect_min": stat_field(v, "min"),
        "effect_max": stat_field(v, "max"),
        "n_effect_units": int(n) if n is not None else None,
        "negative_count": (int(stat_field(v, "negative_count")) if stat_field(v, "negative_count") is not None else None),
        "positive_count": (int(stat_field(v, "positive_count")) if stat_field(v, "positive_count") is not None else None),
    }


def blank_row(**kw):
    r = {k: None for k in FIELDS}
    r.update(kw)
    return r


def main() -> int:
    t0 = time.time()
    rows = []
    checks = []
    def ck(name, cond, detail=""):
        checks.append({"name": name, "passed": bool(cond), "detail": str(detail)})
        if not cond:
            print("FAIL", name, detail)

    master = load_json("pilot/transfer/icme_internal/MASTER_FROZEN_SPEC.json")
    for rel, info in master["public_input_manifest"].items():
        ck(f"input_hash_{rel}", sha256_file(WT / rel) == info["sha256"])

    # ---------------- P2 ----------------
    p2 = load_json("pilot/transfer/p2/P2_RESULTS.json")
    p2_contract = {
        "source_stage": "P2", "contract_id": "P2_26ch_historical_bridge",
        "cohort_role": "discovery_12participants_15scans_training_role",
        "montage": "historical_26ch", "preprocessing_contract": "historical_26ch_bridge_P2",
        "support_contract": "501_frame_common_reference_support",
    }
    p2_rep = {
        "band_power": "C1", "pretrained_cbramod": "F1", "pretrained_labram": "F2",
        "random_cbramod": "F1_random_26ch",
    }
    for block_name, arm_label in (("p2b", "A_selected_alpha_3fold"), ("p2c", "A_selected_alpha_balanced_sampling")):
        conds = p2[block_name]["conditions"]
        n_cond = 0
        for key, c in conds.items():
            parts = key.split("_")
            budget = int(parts[0][1:])
            npar = int(parts[1][1:])
            fam = "_".join(parts[2:])
            r = blank_row(
                record_type="condition", **p2_contract,
                representation=p2_rep.get(fam, fam), representation_group="historical26_bridge",
                arm=arm_label, placement="fullsup" if block_name == "p2b" else "balanced_sampling",
                allocation_policy="bibd" if block_name == "p2b" else "balanced_p1_p2c",
                budget=budget, n_participants=npar, metric_primary="common_reference_nmse",
                nmse_mean=stat_mean(c.get("primary_common_nmse")),
                raw_mse_mean=stat_mean(c.get("raw_mse")),
                pearson_r_mean=stat_mean(c.get("pearson_r")),
                r2_eval_mean=stat_mean(c.get("r2_evaluation_mean")),
                bias_mean=stat_mean(c.get("bias")),
                prediction_variance_mean=stat_mean(c.get("prediction_variance")),
                residual_variance_mean=stat_mean(c.get("residual_variance")),
                notes=f"P2 {block_name} condition key {key}; separate P2 sampling/selection contract",
            )
            rows.append(r)
            n_cond += 1
        ck(f"P2_{block_name}_condition_count", n_cond == 24, f"n={n_cond}")
        inter = p2[block_name]["interactions"]
        for bkey, iv in inter.items():
            st = stat_row(iv.get("participant_level"), "I", "I_P2_band_power_vs_pretrained_cbramod", "C1_vs_F1")
            if st:
                row = blank_row(
                    record_type="contrast", **p2_contract,
                    representation="F1", representation_group="historical26_bridge",
                    arm=arm_label, placement="fullsup" if block_name == "p2b" else "balanced_sampling",
                    allocation_policy="bibd" if block_name == "p2b" else "balanced_p1_p2c",
                    budget=int(bkey[1:]), metric_primary="common_reference_nmse",
                    notes=f"formula={iv.get('formula')}; published interaction={iv.get('interaction')}",
                )
                row.update(st)
                rows.append(row)
                ck(f"P2_{block_name}_{bkey}_interaction_screen_mean",
                   st["effect_mean"] is not None and abs(st["effect_mean"] - float(iv.get("interaction"))) <= 1e-10,
                   f"stat={st['effect_mean']} stored={iv.get('interaction')}")
    # fixed alpha rows
    fixed = p2["p2b_fixed_alpha"]["rows"]
    ck("P2_fixed_alpha_row_count", len(fixed) == 24, f"n={len(fixed)}")
    for row in fixed:
        fam = row["family"]
        rows.append(blank_row(
            record_type="condition", **p2_contract,
            representation=p2_rep.get(fam, fam), representation_group="historical26_bridge",
            arm="B_fixed_alpha", placement="fullsup", allocation_policy="bibd",
            budget=int(row["budget"]), n_participants=int(row["n_participants"]),
            alpha_or_sensitivity=f"alpha_normalized={row['alpha']}",
            metric_primary="common_reference_nmse",
            nmse_mean=stat_mean(row.get("primary_common_nmse")),
            raw_mse_mean=stat_mean(row.get("raw_mse")),
            notes="P2 fixed-alpha sensitivity (no outer alpha selection)",
        ))

    # ---------------- P3 ----------------
    p3 = load_json("pilot/transfer/p3/P3_RESULTS.json")
    p3_contract = {
        "source_stage": "P3", "contract_id": "P3_26ch_allocation_mechanism",
        "cohort_role": "discovery_12participants_15scans_training_role",
        "montage": "historical_26ch", "preprocessing_contract": "historical_26ch_bridge_P3",
        "support_contract": "501_frame_common_reference_support",
    }
    p3_rep = {"band_power": "C1", "pretrained_cbramod": "F1"}
    p3_cell_checks = 0
    p3_inter_checks = 0
    for cell_key, cell in p3["cells"].items():
        # key B1440_fullsup_bibd_A_selected_alpha
        bp, placement, policy, arm = cell_key.split("_", 3)
        budget = int(bp[1:])
        am = cell.get("arm_metadata_overall", {})
        alpha_meta = am.get("alpha_normalized", {})
        df_meta = am.get("effective_df", {})
        cond_means = {}
        for ck_key, cond in cell["conditions"].items():
            npar = int(ck_key.split("_")[0][1:])
            fam = "_".join(ck_key.split("_")[1:])
            m = cond.get("primary_common_nmse")
            nmse = stat_mean(m)
            cond_means[(npar, fam)] = nmse
            rows.append(blank_row(
                record_type="condition", **p3_contract,
                representation=p3_rep.get(fam, fam), representation_group="historical26_bridge",
                arm=arm, placement=placement, allocation_policy=policy,
                budget=budget, n_participants=npar, metric_primary="common_reference_nmse",
                nmse_mean=nmse,
                raw_mse_mean=stat_mean(cond.get("raw_mse")),
                pearson_r_mean=stat_mean(cond.get("pearson_r")),
                r2_eval_mean=stat_mean(cond.get("r2_evaluation_mean")),
                r2_train_mean=stat_mean(cond.get("r2_training_mean")),
                bias_mean=stat_mean(cond.get("bias")),
                prediction_variance_mean=stat_mean(cond.get("prediction_variance")),
                budget_local_nmse_mean=stat_mean(cond.get("primary_budget_local_nmse")),
                residual_variance_mean=stat_mean(cond.get("residual_variance")),
                alpha_normalized_mean=alpha_meta.get("mean"),
                alpha_normalized_median=alpha_meta.get("median"),
                alpha_upper_boundary_historical_rate=(alpha_meta.get("upper_boundary_count", 0) / alpha_meta["count"]) if alpha_meta.get("count") else None,
                alpha_lower_boundary_rate=(alpha_meta.get("lower_boundary_count", 0) / alpha_meta["count"]) if alpha_meta.get("count") else None,
                achieved_df_mean=df_meta.get("mean"),
                achieved_df_median=df_meta.get("median"),
                n_fits=am.get("effective_df", {}).get("count"),
                notes=f"P3 cell {cell_key}; cell-level arm metadata overall",
            ))
            # verify stored condition mean from sorted participant values
            pv = m.get("values_anonymized_sorted") if isinstance(m, dict) else None
            if pv:
                ck(f"P3_{cell_key}_{ck_key}_mean_from_participants",
                   abs(sum(pv) / len(pv) - nmse) <= 1e-10, f"computed={sum(pv)/len(pv)} stored={nmse}")
                p3_cell_checks += 1
        # interactions
        iv = cell.get("interaction", {})
        st = stat_row(iv.get("participant_level"), "I", "I_P3_band_power_vs_pretrained_cbramod", "C1_vs_F1")
        if st:
            row = blank_row(
                record_type="contrast", **p3_contract,
                representation="F1", representation_group="historical26_bridge",
                arm=arm, placement=placement, allocation_policy=policy,
                budget=budget, metric_primary="common_reference_nmse",
                alpha_normalized_mean=alpha_meta.get("mean"),
                achieved_df_mean=df_meta.get("mean"),
                notes=f"P3 cell {cell_key}; formula={iv.get('formula')}; published interaction={iv.get('interaction')}",
            )
            row.update(st)
            rows.append(row)
            recomputed = (
                cond_means.get((9, "band_power"), 0) - cond_means.get((9, "pretrained_cbramod"), 0)
                - cond_means.get((3, "band_power"), 0) + cond_means.get((3, "pretrained_cbramod"), 0)
            )
            ck(f"P3_{cell_key}_interaction_recomputed",
               abs(recomputed - float(iv.get("interaction"))) <= 1e-10,
               f"recomputed={recomputed} stored={iv.get('interaction')}")
            p3_inter_checks += 1
        # G absolute N improvements per family
        for fam, gv in cell.get("absolute_N_improvement", {}).items():
            st = stat_row(gv, "G", f"G_{p3_rep.get(fam, fam)}", "none")
            if st:
                row = blank_row(
                    record_type="contrast", **p3_contract,
                    representation=p3_rep.get(fam, fam), representation_group="historical26_bridge",
                    arm=arm, placement=placement, allocation_policy=policy,
                    budget=budget, metric_primary="common_reference_nmse",
                    notes=f"G=NMSE(N3)-NMSE(N9) P3 cell {cell_key}",
                )
                row.update(st)
                rows.append(row)
                recomputed_g = cond_means.get((3, fam), 0) - cond_means.get((9, fam), 0)
                ck(f"P3_{cell_key}_G_{fam}_recomputed", abs(recomputed_g - st["effect_mean"]) <= 1e-10)
    ck("P3_cells_32", len(p3["cells"]) == 32, f"n={len(p3['cells'])}")

    # ---------------- P4-B0 ----------------
    p4 = load_json("pilot/transfer/p4/P4B_BRIDGE_RESULTS.json")
    p4_contract = {
        "source_stage": "P4-B0", "contract_id": "P4B_B360_26ch_budget_transport",
        "cohort_role": "discovery_12participants_15scans_training_role",
        "montage": "historical_26ch", "preprocessing_contract": "historical_26ch_bridge_P4B",
        "support_contract": "120_frame_subset_of_501_support_frames_223_to_342",
    }
    p4_rep = {"band_power": "C1", "pretrained_cbramod": "F1"}
    p4_arm = {"A_selected_alpha": "A_selected_alpha", "C_fixed_complexity": "C_fixed_rho0.01"}
    p4_means = {}
    for key, cond in p4["conditions"].items():
        arm, rest = key.split("|", 1)
        npar = int(rest.split("_")[0][1:])
        fam = "_".join(rest.split("_")[1:])
        nmse = stat_mean(cond.get("primary_common_nmse"))
        p4_means[(arm, npar, fam)] = nmse
        rows.append(blank_row(
            record_type="condition", **p4_contract,
            representation=p4_rep.get(fam, fam), representation_group="historical26_bridge",
            arm=p4_arm.get(arm, arm), placement="fullsup_within_120frame_support",
            allocation_policy="bibd", budget=360, n_participants=npar,
            metric_primary="common_reference_nmse", nmse_mean=nmse,
            raw_mse_mean=stat_mean(cond.get("raw_mse")),
            pearson_r_mean=stat_mean(cond.get("pearson_r")),
            r2_eval_mean=stat_mean(cond.get("r2_evaluation_mean")),
            r2_train_mean=stat_mean(cond.get("r2_training_mean")),
            bias_mean=stat_mean(cond.get("bias")),
            prediction_variance_mean=stat_mean(cond.get("prediction_variance")),
            residual_variance_mean=stat_mean(cond.get("residual_variance")),
            notes=f"P4-B0 B360 120-frame support; key {key}",
        ))
    for arm_key, iv in p4["interactions"].items():
        st = stat_row(iv.get("participant_level"), "I", "I_P4B_band_power_vs_pretrained_cbramod", "C1_vs_F1")
        if st:
            row = blank_row(
                record_type="contrast", **p4_contract,
                representation="F1", representation_group="historical26_bridge",
                arm=p4_arm.get(arm_key, arm_key), placement="fullsup_within_120frame_support",
                allocation_policy="bibd", budget=360, metric_primary="common_reference_nmse",
                notes=f"P4-B0 formula={iv.get('formula')}; published={iv.get('interaction')}",
            )
            row.update(st)
            rows.append(row)
            recomputed = (
                p4_means.get((arm_key, 9, "band_power"), 0) - p4_means.get((arm_key, 9, "pretrained_cbramod"), 0)
                - p4_means.get((arm_key, 3, "band_power"), 0) + p4_means.get((arm_key, 3, "pretrained_cbramod"), 0)
            )
            ck(f"P4B_{arm_key}_interaction_recomputed", abs(recomputed - float(iv.get("interaction"))) <= 1e-10)
    for gk, gv in p4["absolute_N_improvement"].items():
        st = stat_row(gv, "G", f"G_{gk}", "none")
        if st:
            arm_key, fam = gk.split("|")
            row = blank_row(
                record_type="contrast", **p4_contract,
                representation=p4_rep.get(fam, fam), representation_group="historical26_bridge",
                arm=p4_arm.get(arm_key, arm_key), placement="fullsup_within_120frame_support",
                allocation_policy="bibd", budget=360, metric_primary="common_reference_nmse",
                notes="G=NMSE(N3)-NMSE(N9) P4-B0",
            )
            row.update(st)
            rows.append(row)

    # ---------------- P5 locked-test public-safe aggregates only ----------------
    p5 = load_json("pilot/transfer/p5/P5B1_RESULTS.json")
    p5_contract = {
        "source_stage": "P5-B1", "contract_id": "P5_B1_locked_test_26ch_one_shot_EXPOSED",
        "cohort_role": "locked_test_5participants_EXPOSED_one_shot_public_aggregates_only",
        "montage": "historical_26ch", "preprocessing_contract": "historical_26ch_bridge_P5",
        "support_contract": "501_frame_common_reference_support_locked_test",
    }
    p5_rep = {"BP": "C1", "PT": "F1"}
    p5_configs = [("primary", p5["primary"])] + list(p5["controls"].items())
    for cfg_name, v in p5_configs:
        budget = int(v["budget"])
        arm = v["arm"]
        for ckey, nmse in v["condition_nmse_mean"].items():
            fam, nlab = ckey.split("_")
            npar = int(nlab[1:])
            sec = v["condition_secondary_metrics"].get(ckey, {})
            diag = v["achieved_alpha_effective_df"].get(ckey, {})
            a_norm = diag.get("alpha_normalized", {})
            dfv = diag.get("achieved_df", {})
            rows.append(blank_row(
                record_type="condition", **p5_contract,
                representation=p5_rep.get(fam, fam), representation_group="historical26_bridge",
                arm=arm, placement="fullsup", allocation_policy="bibd", budget=budget,
                n_participants=npar, metric_primary="common_reference_nmse",
                nmse_mean=float(nmse), raw_mse_mean=sec.get("mse"),
                pearson_r_mean=sec.get("pearson_r"), r2_eval_mean=sec.get("r2_evaluation_mean"),
                r2_train_mean=sec.get("r2_training_mean"), bias_mean=sec.get("bias"),
                prediction_variance_mean=sec.get("prediction_variance"),
                target_variance_mean=sec.get("target_variance"),
                budget_local_nmse_mean=sec.get("budget_local_nmse"),
                residual_variance_mean=sec.get("residual_variance"),
                alpha_normalized_mean=a_norm.get("mean"), achieved_df_mean=dfv.get("mean"),
                n_fits=diag.get("count"),
                notes=f"P5 locked-test public-safe aggregate only; config {cfg_name}; private predictions/targets inaccessible",
            ))
        st = stat_row(v.get("interaction"), "I", "I_P5_band_power_vs_pretrained_cbramod", "C1_vs_F1")
        if st:
            row = blank_row(
                record_type="contrast", **p5_contract,
                representation="F1", representation_group="historical26_bridge",
                arm=arm, placement="fullsup", allocation_policy="bibd", budget=budget,
                metric_primary="common_reference_nmse",
                notes=f"P5 locked-test public-safe one-shot aggregate; config {cfg_name}; exact_sign_flip={v.get('exact_sign_flip')}",
            )
            row.update(st)
            rows.append(row)
        for gk in ("absolute_N3_minus_N9_BP", "absolute_N3_minus_N9_PT"):
            gv = v.get(gk)
            stg = stat_row(gv, "G", gk, "none")
            if stg:
                fam = "C1" if gk.endswith("BP") else "F1"
                row = blank_row(
                    record_type="contrast", **p5_contract,
                    representation=fam, representation_group="historical26_bridge",
                    arm=arm, placement="fullsup", allocation_policy="bibd", budget=budget,
                    metric_primary="common_reference_nmse",
                    notes="P5 locked-test G=NMSE(N3)-NMSE(N9); public-safe aggregate only",
                )
                row.update(stg)
                rows.append(row)

    # ---------------- P6-B1 ----------------
    p6b1 = load_json("pilot/transfer/p6/p6b1/P6B1_SCIENTIFIC_RESULTS.json")
    ck("P6B1_condition_count_432", len(p6b1["condition_summaries"]) == 432)
    ck("P6B1_contrast_count_207", len(p6b1["contrasts"]) == 207)
    p6_cond_means = {k: v["condition_nmse_mean"] for k, v in p6b1["condition_summaries"].items()}
    p6_verified_means = 0
    for key, c in p6b1["condition_summaries"].items():
        group, variant, arm, pca, bstr, nstr = key.split("|")
        budget = int(bstr[1:])
        npar = int(nstr[1:])
        mm = c["metric_means"]
        diag = p6b1["alpha_boundary_and_df_diagnostics"][key]
        nfits = int(diag.get("n_fits", 0))
        rows.append(blank_row(
            record_type="condition", source_stage="P6-B1",
            contract_id=f"P6B1_{group}_19ch_ordered" if group != "bridge26" else "P6B1_bridge26_historical26ch",
            cohort_role="discovery_12participants_15scans_training_role",
            montage="historical_26ch" if (group == "bridge26" or variant.endswith("bridge26")) else "primary_19ch",
            preprocessing_contract="P6B1_trackA_p6a1_qualified",
            support_contract="501_frame_common_reference_support",
            representation=variant, representation_group=group, arm=arm,
            placement="fullsup_contiguous_common_quantile",
            allocation_policy="bibd_balanced_12draw", pca_rank=int(pca) if pca != "None" else None,
            budget=budget, n_participants=npar, metric_primary="common_reference_nmse",
            nmse_mean=mm.get("common_reference_nmse"), raw_mse_mean=mm.get("raw_mse"),
            pearson_r_mean=mm.get("pearson_r"), r2_eval_mean=mm.get("r2_eval"),
            bias_mean=mm.get("bias"), prediction_variance_mean=mm.get("prediction_variance"),
            target_variance_mean=mm.get("target_variance"),
            budget_local_nmse_mean=mm.get("budget_local_nmse"),
            residual_variance_mean=mm.get("R_var"),
            alpha_normalized_median=diag.get("selected_alpha_median"),
            alpha_upper_boundary_extended_rate=(diag.get("boundary_extended_upper_1e5_count", 0) / nfits) if nfits else None,
            alpha_upper_boundary_historical_rate=(diag.get("boundary_historical_upper_1e3_count", 0) / nfits) if nfits else None,
            alpha_lower_boundary_rate=(diag.get("boundary_lower_1e-7_count", 0) / nfits) if nfits else None,
            achieved_df_median=diag.get("achieved_df_median"),
            n_fits=nfits,
            notes=f"P6-B1 condition key {key}; group={group}; arm={arm}; pca_rank={pca}",
        ))
        pv = c.get("condition_nmse_participant_values_sorted_anonymized", [])
        if pv:
            ck(f"P6B1_mean_from_participants_{key}", abs(sum(pv) / len(pv) - c["condition_nmse_mean"]) <= 1e-10)
            p6_verified_means += 1
    fam_to_variant = {"C1": "C1_ordered", "C2": "C2_ordered", "F1": "F1_ordered",
                      "F2": "F2_ordered", "M1": "M1_ordered", "M2": "M2_native"}
    def parse_p6b1_contrast_key(k):
        parts = k.split("|")
        npair = None
        if len(parts) == 4:
            g, fam, arm_, b = parts
            if g in ("pca64", "pca128"):
                pca_ = g.replace("pca", "")
                gbase = "pca"
            else:
                pca_ = "None"
                gbase = g
        elif len(parts) == 5:
            if parts[0] == "primary_Npair":
                gbase, fam, arm_, b, npair = parts
                pca_ = "None"
            else:
                gbase, fam, arm_, pca_, b = parts
        else:
            raise ValueError(f"unexpected contrast key {k}")
        return gbase, fam, arm_, pca_, b, npair
    for key, c in p6b1["contrasts"].items():
        group, tgt_fam, arm, pca, bstr, npair = parse_p6b1_contrast_key(key)
        budget = int(bstr[1:])
        group_label = "primary" if group == "primary_Npair" else group
        extra_note = (f"; pair={npair}; N_first={c.get('N_first')}; N_second={c.get('N_second')}"
                      if group == "primary_Npair" else "")
        condition_means = c.get("condition_NMSE_means", {})
        for stat_name, field, et, rep, ref in (
            ("G_target", "G_target", "G", tgt_fam, "none"),
            ("G_ref_C1", "G_ref_C1", "G", "C1", "none"),
            ("I", "I", "I", tgt_fam, "C1"),
        ):
            st = stat_row(c.get(field), et, stat_name, ref)
            if not st:
                continue
            row = blank_row(
                record_type="contrast", source_stage="P6-B1",
                contract_id=f"P6B1_{group_label}_19ch_ordered" if group_label != "bridge26" else "P6B1_bridge26_historical26ch",
                cohort_role="discovery_12participants_15scans_training_role",
                montage="historical_26ch" if (group_label == "bridge26" or tgt_fam.endswith("bridge26")) else "primary_19ch",
                preprocessing_contract="P6B1_trackA_p6a1_qualified",
                support_contract="501_frame_common_reference_support",
                representation=rep, representation_group=group_label, arm=arm,
                placement="fullsup_contiguous_common_quantile",
                allocation_policy="bibd_balanced_12draw", pca_rank=int(pca) if pca != "None" else None,
                budget=budget, metric_primary="common_reference_nmse",
                notes=f"P6-B1 contrast key {key}; ref_family={c.get('ref_family')}; target_family={c.get('target_family')}{extra_note}",
            )
            row.update(st)
            rows.append(row)
        # Recompute I from condition means if available.
        if condition_means:
            # derive target/ref names from contrast metadata if possible
            pass
    # Recompute all P6B1 I from condition summaries directly.
    p6_recomputed_contrasts = 0
    for key in p6b1["contrasts"]:
        group, tgt_fam, arm, pca, bstr, npair = parse_p6b1_contrast_key(key)
        if group == "primary":
            tvar = fam_to_variant[tgt_fam]
            rvar = "C1_ordered"
            n1, n2 = "N3", "N9"
            cond_group = "primary"
        elif group == "primary_Npair":
            tvar = fam_to_variant[tgt_fam]
            rvar = "C1_ordered"
            n1 = f"N{int(p6b1['contrasts'][key]['N_first'])}"
            n2 = f"N{int(p6b1['contrasts'][key]['N_second'])}"
            cond_group = "primary"
        elif group == "bridge26":
            tvar = f"{tgt_fam}_bridge26"
            rvar = "C1_bridge26"
            n1, n2 = "N3", "N9"
            cond_group = "bridge26"
        elif group == "global":
            tvar = f"{tgt_fam}_global"
            rvar = "C1_global"
            n1, n2 = "N3", "N9"
            cond_group = "global"
        elif group == "pca":
            tvar = fam_to_variant[tgt_fam]
            rvar = "C1_ordered"
            n1, n2 = "N3", "N9"
            cond_group = "pca"
        else:
            raise ValueError(f"unknown P6-B1 contrast group {group}")
        tkey = f"{cond_group}|{tvar}|{arm}|{pca}|{bstr}|{n1}"
        tkey2 = f"{cond_group}|{tvar}|{arm}|{pca}|{bstr}|{n2}"
        rkey = f"{cond_group}|{rvar}|{arm}|{pca}|{bstr}|{n1}"
        rkey2 = f"{cond_group}|{rvar}|{arm}|{pca}|{bstr}|{n2}"
        ck(f"P6B1_contrast_condition_keys_exist_{key}", all(k in p6_cond_means for k in (tkey, tkey2, rkey, rkey2)),
           f"missing={[k for k in (tkey,tkey2,rkey,rkey2) if k not in p6_cond_means]}")
        if all(k in p6_cond_means for k in (tkey, tkey2, rkey, rkey2)):
            I_rec = (p6_cond_means[tkey] - p6_cond_means[tkey2]) - (p6_cond_means[rkey] - p6_cond_means[rkey2])
            ck(f"P6B1_I_recomputed_{key}", abs(I_rec - p6b1["contrasts"][key]["I"]["mean"]) <= 1e-10)
            p6_recomputed_contrasts += 1
    ck("P6B1_all_207_contrasts_recomputed", p6_recomputed_contrasts == 207, f"n={p6_recomputed_contrasts}")
    # ---------------- P6-C random controls ----------------
    p6c = load_json("pilot/transfer/p6/p6c/P6C_SCIENTIFIC_RESULTS.json")
    ck("P6C_condition_count_96", len(p6c["condition_summaries"]) == 96)
    for key, c in p6c["condition_summaries"].items():
        group, variant, arm, pca, bstr, nstr = key.split("|")
        budget = int(bstr[1:]); npar = int(nstr[1:]); mm = c["metric_means"]
        diag = p6c["alpha_boundary_and_df_diagnostics"][key]
        nfits = int(diag.get("n_fits", 0))
        rows.append(blank_row(
            record_type="condition", source_stage="P6-C", contract_id="P6C_random_encoder_19ch_primary",
            cohort_role="discovery_12participants_15scans_training_role",
            montage="primary_19ch", preprocessing_contract="P6C_random_encoder_trackA",
            support_contract="501_frame_common_reference_support",
            representation=variant, representation_group="random_or_pretrained_reused",
            arm=arm, placement="fullsup_contiguous_common_quantile",
            allocation_policy="bibd_balanced_12draw", pca_rank=None,
            budget=budget, n_participants=npar, metric_primary="common_reference_nmse",
            nmse_mean=mm.get("common_reference_nmse"), raw_mse_mean=mm.get("raw_mse"),
            pearson_r_mean=mm.get("pearson_r"), r2_eval_mean=mm.get("r2_eval"),
            bias_mean=mm.get("bias"), prediction_variance_mean=mm.get("prediction_variance"),
            target_variance_mean=mm.get("target_variance"),
            budget_local_nmse_mean=mm.get("budget_local_nmse"),
            residual_variance_mean=mm.get("R_var"),
            alpha_normalized_median=diag.get("selected_alpha_median"),
            alpha_upper_boundary_extended_rate=(diag.get("boundary_extended_upper_1e5_count", 0) / nfits) if nfits else None,
            alpha_upper_boundary_historical_rate=(diag.get("boundary_historical_upper_1e3_count", 0) / nfits) if nfits else None,
            alpha_lower_boundary_rate=(diag.get("boundary_lower_1e-7_count", 0) / nfits) if nfits else None,
            achieved_df_median=diag.get("achieved_df_median"), n_fits=nfits,
            random_seed=c.get("seed"), notes=f"P6-C key {key}; group={group}; architecture={c.get('architecture')}",
        ))
    p6c_arch = p6c["analysis_results"]["architectures"]
    for arch, ab in p6c_arch.items():
        for bstr, bb in ab["budgets"].items():
            budget = int(bstr[1:])
            for arm, av in bb["arms"].items():
                # J main
                stj = stat_row(av.get("J"), "J", f"J_{arch}", "pretrained_vs_mean_random")
                if stj:
                    row = blank_row(
                        record_type="contrast", source_stage="P6-C", contract_id="P6C_random_encoder_19ch_primary",
                        cohort_role="discovery_12participants_15scans_training_role",
                        montage="primary_19ch", preprocessing_contract="P6C_random_encoder_trackA",
                        support_contract="501_frame_common_reference_support",
                        representation=arch, representation_group="random_or_pretrained_reused",
                        arm=arm, placement="fullsup_contiguous_common_quantile",
                        allocation_policy="bibd_balanced_12draw", budget=budget,
                        metric_primary="common_reference_nmse",
                        notes="J=G_pretrained - mean_seed(G_random); seeds [11,23,47,89,137]; descriptive only",
                    )
                    row.update(stj)
                    rows.append(row)
                for label, field, et in (
                    ("G_pretrained", "G_pretrained", "G"),
                    ("G_random_mean_seed", "mean_seed_G_random_participant_values", "G"),
                ):
                    st = stat_row(av.get(field), et, label, "none")
                    if st:
                        row = blank_row(
                            record_type="contrast", source_stage="P6-C", contract_id="P6C_random_encoder_19ch_primary",
                            cohort_role="discovery_12participants_15scans_training_role",
                            montage="primary_19ch", preprocessing_contract="P6C_random_encoder_trackA",
                            support_contract="501_frame_common_reference_support",
                            representation=arch, representation_group="random_or_pretrained_reused",
                            arm=arm, placement="fullsup_contiguous_common_quantile",
                            allocation_policy="bibd_balanced_12draw", budget=budget,
                            metric_primary="common_reference_nmse", notes=f"P6-C {label}",
                        )
                        row.update(st)
                        rows.append(row)
                for seed, gv in (av.get("G_random_by_seed") or {}).items():
                    st = stat_row(gv, "G", f"G_random_seed{seed}", "none")
                    if st:
                        row = blank_row(
                            record_type="contrast", source_stage="P6-C", contract_id="P6C_random_encoder_19ch_primary",
                            cohort_role="discovery_12participants_15scans_training_role",
                            montage="primary_19ch", preprocessing_contract="P6C_random_encoder_trackA",
                            support_contract="501_frame_common_reference_support",
                            representation=arch, representation_group="random_or_pretrained_reused",
                            arm=arm, placement="fullsup_contiguous_common_quantile",
                            allocation_policy="bibd_balanced_12draw", budget=budget,
                            metric_primary="common_reference_nmse", random_seed=int(seed),
                            notes="Per-seed G_random; seeds are repeated initialization controls, not participants",
                        )
                        row.update(st)
                        rows.append(row)
                # verify J mean equals G_pretrained - mean_seed
                gmean = stat_mean(av.get("G_pretrained"))
                rmean = stat_mean(av.get("mean_seed_G_random_participant_values"))
                jmean = stat_mean(av.get("J"))
                if None not in (gmean, rmean, jmean):
                    ck(f"P6C_J_recomputed_{arch}_{bstr}_{arm}", abs((gmean - rmean) - jmean) <= 1e-10,
                       f"g-r={gmean-rmean} stored={jmean}")
    # ---------------- P6-D interventions ----------------
    p6d = load_json("pilot/transfer/p6/p6d/P6DA_INTERVENTION_RESULTS.json")
    cs = p6d["analysis_results"]["condition_summaries"]
    ck("P6D_intervention_condition_count_28", len(cs) == 28, f"n={len(cs)}")
    for key, c in cs.items():
        group, variant, arm, pca, bstr, nstr = key.split("|")
        budget = int(bstr[1:]); npar = int(nstr[1:]); mm = c["metric_means"]
        rows.append(blank_row(
            record_type="condition", source_stage="P6-D",
            contract_id=f"P6D_{group}_19ch_descriptive_intervention",
            cohort_role="discovery_12participants_15scans_training_role",
            montage="primary_19ch",
            preprocessing_contract="P6D_transductive_standardization_or_UBM_alternative",
            support_contract="501_frame_common_reference_support",
            representation=variant, representation_group=group, arm=arm,
            placement="fullsup_contiguous_common_quantile",
            allocation_policy="bibd_balanced_12draw", budget=budget, n_participants=npar,
            metric_primary="common_reference_nmse",
            nmse_mean=mm.get("common_reference_nmse"), raw_mse_mean=mm.get("raw_mse"),
            pearson_r_mean=mm.get("pearson_r"), r2_eval_mean=mm.get("r2_eval"),
            bias_mean=mm.get("bias"), prediction_variance_mean=mm.get("prediction_variance"),
            target_variance_mean=mm.get("target_variance"),
            budget_local_nmse_mean=mm.get("budget_local_nmse"),
            residual_variance_mean=mm.get("R_var"),
            notes=f"P6-D descriptive intervention; key {key}; not baseline-compatible pooled",
        ))
    for field, et in (
        ("transductive_interaction_contrasts_vs_C1", "I_transductive_vs_C1"),
        ("ubm_alternative_interaction_contrasts_vs_C1", "I_ubm_alternative_vs_C1"),
    ):
        for key, v in p6d["analysis_results"].get(field, {}).items():
            # values may be dict with mean or nested stats; extract generic
            mean = stat_mean(v)
            if mean is None and isinstance(v, dict):
                # try nested 'interaction' or first numeric stat
                for kk in ("interaction", "mean"):
                    if isinstance(v.get(kk), (int, float)):
                        mean = float(v[kk]); break
            if mean is not None:
                rows.append(blank_row(
                    record_type="contrast", source_stage="P6-D",
                    contract_id="P6D_descriptive_intervention_contrast",
                    cohort_role="discovery_12participants_15scans_training_role",
                    montage="primary_19ch", preprocessing_contract="P6D_intervention",
                    support_contract="501_frame_common_reference_support",
                    arm="A", placement="fullsup_contiguous_common_quantile",
                    allocation_policy="bibd_balanced_12draw",
                    metric_primary="common_reference_nmse",
                    effect_type=et, effect_name=key, effect_reference="C1", effect_mean=mean,
                    notes=f"P6-D descriptive only; source field {field}",
                ))

    # ---------------- Explicit missing cells / incompatibilities ----------------
    missing = [
        ("C2 conventional bundle absent in P2/P3/P4-B0/P5", "C2 only exists in P6 stages; do not impute/pool"),
        ("F2 LaBraM and random_cbramod absent in P3", "P3 only band_power and pretrained_cbramod"),
        ("M1 UBM and M2 Brain-OF absent in P2/P3/P4-B0/P5", "M1/M2 only P6-B1/P6-D"),
        ("B360, N6 absent in P3; B360 and N6 absent in P5", "distinct stage grids; complete grids not available cross-stage"),
        ("P4-B0 only B360 120-frame support 26ch bridge A/C N3/N9", "not comparable with 501-frame B360 P6-B1"),
        ("P5 private predictions/targets unavailable (locked test EXPOSED)", "public-safe aggregate only; no participant-level reanalysis"),
        ("P6-C random controls only F1/F2 five seeds; no M1/M2 random encoders", "random-control J defined only F1/F2"),
        ("F3 EEGPT and F4 REVE blocked", "no condition cells; preserved blockers"),
        ("P2/P3/P4-B0/P5 26ch historical bridge vs P6-B1 19ch primary/global/PCA and 26ch bridge", "contracts kept separate; never pooled"),
        ("E4 matched temporal blocks only B720 C1/C2/F1/F2 arms A/C", "new exploratory condition family; not cross-budget"),
    ]
    for desc, note in missing:
        rows.append(blank_row(record_type="missing_cell", source_stage="cross_stage", contract_id="explicit_missing_or_incompatible",
                              notes=f"{desc}: {note}"))

    # ---------------- Write CSV ----------------
    csv_path = HERE / "CONSOLIDATED_RESULTS.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in FIELDS})
    # Missing-cells markdown.
    md_lines = ["# ICME-R2B-R4 E1 — Missing / Incompatible Cells", ""]
    for desc, note in missing:
        md_lines.append(f"- **{desc}** — {note}")
    md_lines.append("")
    md_lines.append("No missing cell was imputed, pooled across contracts, or silently dropped from CONSOLIDATED_RESULTS.csv (record_type=missing_cell).")
    (HERE / "MISSING_CELLS.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    failures = sum(1 for x in checks if not x["passed"])
    receipt = {
        "schema": "icme-r2b-r4-e1-verification-receipt-v1",
        "stage": "ICME-R2B-R4_E1",
        "decision": "E1_CONSOLIDATION_VERIFIED" if failures == 0 else "E1_CONSOLIDATION_FAIL",
        "verification_passed": failures == 0,
        "checks_total": len(checks), "failures_total": failures,
        "counts": {
            "total_csv_rows": len(rows),
            "condition_rows": sum(1 for r in rows if r["record_type"] == "condition"),
            "contrast_rows": sum(1 for r in rows if r["record_type"] == "contrast"),
            "missing_cell_rows": sum(1 for r in rows if r["record_type"] == "missing_cell"),
            "by_source": {s: sum(1 for r in rows if r["source_stage"] == s) for s in sorted({r["source_stage"] for r in rows})},
            "P6B1_conditions_mean_from_participants_checked": p6_verified_means,
            "P3_condition_participant_means_checked": p3_cell_checks,
            "P3_interactions_checked": p3_inter_checks,
        },
        "checks": checks,
        "runtime": {"wall_seconds": float(time.time() - t0)},
        "outputs": {"consolidated_csv": "CONSOLIDATED_RESULTS.csv", "missing_cells_md": "MISSING_CELLS.md"},
    }
    (HERE / "ICME_R2B_R4_E1_VERIFICATION_RECEIPT.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"decision": receipt["decision"], "checks_total": len(checks), "failures_total": failures,
                      "rows": len(rows)}))
    for x in checks:
        if not x["passed"]:
            print("FAIL", x["name"], x["detail"])
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
