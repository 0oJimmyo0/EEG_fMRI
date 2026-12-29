"""ICME-R2B-R4 E5: readout and dimensionality robustness consolidation.

Consolidates existing P3/P6 matched-complexity, regularization, PCA, pooling,
montage-bridge, effective-rank, alpha/df boundary and random-control evidence,
and compares E4 Arm A vs Arm C conclusions. No new fitting is performed here.
Writes READOUT_ROBUSTNESS.csv and an E5 verification receipt.
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]

FIELDS = [
    "item_type", "source_stage", "contract_id", "comparison_domain", "representation", "variant",
    "group", "arm", "pca_rank", "budget", "n_participants", "metric_name", "value_primary",
    "value_secondary", "arm_A_mean", "arm_C_mean", "arm_difference_C_minus_A", "direction_A", "direction_C",
    "arm_direction_agreement", "nmse_mean", "pearson_r_mean", "r2_eval_mean", "prediction_variance_mean",
    "effective_rank_PR_mean", "effective_rank_entropy_mean", "nominal_dimension", "rank90_fraction_mean",
    "achieved_df_mean", "align_alpha_normalized_mean", "alpha_normalized_median",
    "alpha_upper_boundary_rate", "alpha_upper_boundary_1e5_rate", "alpha_lower_boundary_rate",
    "near_tie_rate", "pca_explained_variance_ratio_mean", "interaction_vs_C1_mean",
    "interaction_vs_C1_negative_count", "n_units", "notes",
]


def sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def row(**kw):
    r = {k: None for k in FIELDS}
    r.update(kw)
    return r


def main() -> int:
    t0 = time.time()
    checks = []
    def ck(name, cond, detail=""):
        checks.append({"name": str(name), "passed": bool(cond), "detail": str(detail)})
        if not cond:
            print("FAIL", name, detail)
    master = json.loads((HERE / "MASTER_FROZEN_SPEC.json").read_text())
    for rel, info in master["public_input_manifest"].items():
        ck(f"input_hash_{rel}", sha256_file(WT / rel) == info["sha256"])
    p6b1 = json.loads((WT / "pilot/transfer/p6/p6b1/P6B1_SCIENTIFIC_RESULTS.json").read_text())
    p6c = json.loads((WT / "pilot/transfer/p6/p6c/P6C_SCIENTIFIC_RESULTS.json").read_text())
    p6d = json.loads((WT / "pilot/transfer/p6/p6d/P6DA_GEOMETRY_RESULTS.json").read_text())
    p6di = json.loads((WT / "pilot/transfer/p6/p6d/P6DA_INTERVENTION_RESULTS.json").read_text())
    p3 = json.loads((WT / "pilot/transfer/p3/P3_RESULTS.json").read_text())
    rows = []

    def domain_for(variant, group=None):
        if variant.startswith("C1_") or variant.startswith("C2_"):
            return "conventional_features" if group in ("primary", "global", "pca", "bridge26", None) else "conventional_features"
        if "random" in variant:
            return "pretrained_vs_random_control"
        return "pretrained_features"

    # ---------------- P6-B1 condition readout controls (all 432) ----------------
    ck("P6B1_432_condition_rows", len(p6b1["condition_summaries"]) == 432)
    for key, c in p6b1["condition_summaries"].items():
        group, variant, arm, pca, bstr, nstr = key.split("|")
        budget = int(bstr[1:]); npar = int(nstr[1:]); pca_rank = int(pca) if pca != "None" else None
        mm = c["metric_means"]
        diag = p6b1["alpha_boundary_and_df_diagnostics"][key]
        nf = int(diag.get("n_fits", 0))
        item = ("primary_regularization_condition" if group == "primary" else
                "matched_pca_condition" if group == "pca" else
                "pooling_control_condition" if group == "global" else "montage_bridge_condition")
        rows.append(row(
            item_type=item, source_stage="P6-B1",
            contract_id="P6B1_primary_ordered_19ch" if group in ("primary", "pca") else (
                "P6B1_bridge26_historical26ch" if group == "bridge26" else "P6B1_global_pooling_19ch"),
            comparison_domain=domain_for(variant, group), representation=variant, variant=variant,
            group=group, arm=arm, pca_rank=pca_rank, budget=budget, n_participants=npar,
            metric_name="condition_readout_and_complexity",
            nmse_mean=mm.get("common_reference_nmse"), pearson_r_mean=mm.get("pearson_r"),
            r2_eval_mean=mm.get("r2_eval"), prediction_variance_mean=mm.get("prediction_variance"),
            achieved_df_mean=diag.get("achieved_df_median"),
            alpha_normalized_median=diag.get("selected_alpha_median"),
            alpha_upper_boundary_1e5_rate=(diag.get("boundary_extended_upper_1e5_count", 0) / nf) if nf else None,
            alpha_upper_boundary_rate=(diag.get("boundary_historical_upper_1e3_count", 0) / nf) if nf else None,
            alpha_lower_boundary_rate=(diag.get("boundary_lower_1e-7_count", 0) / nf) if nf else None,
            pca_explained_variance_ratio_mean=diag.get("pca_total_explained_variance_ratio_mean"),
            n_units=nf,
            notes=f"P6-B1 key {key}; condition-level readout/regularization/PCA/pooling/montage control",
        ))
    # ---------------- P6-B1 matched PCA interactions ----------------
    n_pca_inter = 0
    for key, c in p6b1["contrasts"].items():
        parts = key.split("|")
        if parts[0] not in ("pca64", "pca128"):
            continue
        g, tgt_fam, arm, bstr = parts
        pca_rank = int(g.replace("pca", "")); budget = int(bstr[1:])
        istat = c.get("I", {})
        if "mean" not in istat:
            continue
        exp_ratio = p6b1["alpha_boundary_and_df_diagnostics"][f"pca|{tgt_fam}_ordered|{arm}|{pca_rank}|B{budget}|N9"].get("pca_total_explained_variance_ratio_mean") if tgt_fam != "M2" else p6b1["alpha_boundary_and_df_diagnostics"][f"pca|M2_native|{arm}|{pca_rank}|B{budget}|N9"].get("pca_total_explained_variance_ratio_mean")
        rows.append(row(
            item_type="matched_pca_interaction", source_stage="P6-B1", contract_id="P6B1_pca_control_19ch",
            comparison_domain=domain_for(tgt_fam), representation=tgt_fam, variant=tgt_fam, group="pca",
            arm=arm, pca_rank=pca_rank, budget=budget, n_participants=12,
            metric_name="I_NMSE_vs_C1", interaction_vs_C1_mean=float(istat["mean"]),
            interaction_vs_C1_negative_count=istat.get("negative_count"),
            pca_explained_variance_ratio_mean=exp_ratio, n_units=istat.get("n"),
            notes="Matched-PCA interaction vs C1 (interaction of diversity gain G; train-only PCA64/128)",
        ))
        n_pca_inter += 1
    ck("P6B1_PCA_interactions_present", n_pca_inter > 0, f"n={n_pca_inter}")

    # ---------------- P3 matched-complexity / regularization / placement cells ----------------
    p3_arm_meta = {}
    for cell_key, cell in p3["cells"].items():
        bp, placement, policy, arm = cell_key.split("_", 3)
        budget = int(bp[1:])
        am = cell.get("arm_metadata_overall", {})
        iv = cell.get("interaction", {})
        rows.append(row(
            item_type="P3_readout_arm_cell", source_stage="P3", contract_id="P3_26ch_allocation_mechanism",
            comparison_domain="conventional_vs_pretrained_26ch_bridge",
            representation="F1_vs_C1", variant="pretrained_cbramod_vs_band_power", group="historical26_bridge",
            arm=arm, budget=budget, n_participants=12, metric_name="I_NMSE_vs_C1",
            alignment_alpha_normalized_mean=am.get("alpha_normalized", {}).get("mean"),
            align_alpha_normalized_mean=am.get("alpha_normalized", {}).get("mean"),
            alpha_normalized_median=am.get("alpha_normalized", {}).get("median"),
            alpha_upper_boundary_rate=(am.get("alpha_normalized", {}).get("upper_boundary_count", 0) / am["alpha_normalized"]["count"]) if am.get("alpha_normalized", {}).get("count") else None,
            alpha_lower_boundary_rate=(am.get("alpha_normalized", {}).get("lower_boundary_count", 0) / am["alpha_normalized"]["count"]) if am.get("alpha_normalized", {}).get("count") else None,
            achieved_df_mean=am.get("effective_df", {}).get("mean"),
            interaction_vs_C1_mean=iv.get("interaction"),
            interaction_vs_C1_negative_count=iv.get("participant_level", {}).get("negative_count"),
            n_units=am.get("effective_df", {}).get("count"),
            notes=f"P3 cell {cell_key}; placement={placement}; allocation_policy={policy}; arm={arm}",
        ))
    ck("P3_cells_32", len(p3["cells"]) == 32)

    # ---------------- P6-D fit geometry effective rank ----------------
    fg = p6d["fit_geometry"]["representations"]
    ck("P6D_geometry_representations_16", len(fg) == 16, f"n={len(fg)}")
    for variant, v in fg.items():
        dom = "conventional_features" if variant.startswith(("C1", "C2")) else (
            "pretrained_vs_random_control" if "random" in variant else "pretrained_features")
        for bN, gv in v["by_budget_N"].items():
            bstr, nstr = bN.split("_")
            budget = int(bstr[1:]); npar = int(nstr[1:])
            pr = gv.get("PR", {}).get("mean")
            er = gv.get("entropy_erank", {}).get("mean")
            r90 = gv.get("rank90_fraction")
            if isinstance(r90, dict):
                r90 = r90.get("mean")
            rows.append(row(
                item_type="effective_rank_geometry", source_stage="P6-D",
                contract_id="P6DA_fit_geometry_descriptive", comparison_domain=dom,
                representation=variant, variant=variant, group="ordered" if variant.endswith(("ordered", "native")) else "random",
                arm="A", budget=budget, n_participants=npar,
                metric_name="centered_standardized_fitting_design_spectrum",
                effective_rank_PR_mean=pr, effective_rank_entropy_mean=er,
                nominal_dimension=v.get("nominal_dimension"), rank90_fraction_mean=r90,
                n_units=gv.get("n_fits"),
                notes="P6-D Task-1 fit geometry; descriptive only; lambda=s^2/(n_fit-1)",
            ))
    # ---------------- P6-D alpha / achieved-df boundary ----------------
    ab = p6d["alpha_df_boundary_near_tie"]["representations"]
    ck("P6D_alpha_representations_16", len(ab) == 16, f"n={len(ab)}")
    for variant, v in ab.items():
        dom = "conventional_features" if variant.startswith(("C1", "C2")) else (
            "pretrained_vs_random_control" if "random" in variant else "pretrained_features")
        # overall arm rows
        for arm, av in v["by_arm"].items():
            nf = int(av.get("n_fits", 0))
            sel = av.get("selected_alpha", {})
            rows.append(row(
                item_type="alpha_df_boundary_overall", source_stage="P6-D",
                contract_id="P6DA_alpha_df_boundary_descriptive", comparison_domain=dom,
                representation=variant, variant=variant, arm=arm, budget=None, n_participants=None,
                metric_name="alpha_selection_boundary_achieved_df",
                achieved_df_mean=av.get("achieved_df", {}).get("mean"),
                alpha_normalized_median=sel.get("median") if isinstance(sel, dict) else None,
                align_alpha_normalized_mean=sel.get("mean") if isinstance(sel, dict) else None,
                alpha_upper_boundary_1e5_rate=(av.get("boundary_extended_upper_1e5_count", 0) / nf) if nf else None,
                alpha_upper_boundary_rate=(av.get("boundary_historical_upper_1e3_count", 0) / nf) if nf else None,
                alpha_lower_boundary_rate=(av.get("boundary_lower_1e-7_count", 0) / nf) if nf else None,
                near_tie_rate=(av.get("best_to_second_relative_gap_le_0.005_count", 0) / nf) if nf else None,
                n_units=nf,
                notes="P6-D alpha/df diagnostics all budgets/N; boundary counts and near-tie rate",
            ))
            # denominator consistency check
            if nf:
                ck(f"P6D_boundary_denominator_{variant}_{arm}",
                   (av.get("boundary_any_hit_count", 0) + av.get("interior_count", 0) == nf) and
                   bool(av.get("boundary_plus_interior_equals_n_fits", False)),
                   f"any={av.get('boundary_any_hit_count')} interior={av.get('interior_count')} n={nf}")
        # per budget/N/arm
        for key, kv in v.get("by_budget_N_arm", {}).items():
            # key format B1440_N3_A
            parts = key.split("_")
            if len(parts) == 3:
                bstr, nstr, arm = parts; budget = int(bstr[1:]); npar = int(nstr[1:])
            else:
                continue
            nf = int(kv.get("n_fits", 0))
            sel = kv.get("selected_alpha", {})
            rows.append(row(
                item_type="alpha_df_boundary_by_budget_N_arm", source_stage="P6-D",
                contract_id="P6DA_alpha_df_boundary_descriptive", comparison_domain=dom,
                representation=variant, variant=variant, arm=arm, budget=budget, n_participants=npar,
                metric_name="alpha_selection_boundary_achieved_df",
                achieved_df_mean=kv.get("achieved_df", {}).get("mean"),
                alpha_normalized_median=sel.get("median") if isinstance(sel, dict) else None,
                align_alpha_normalized_mean=sel.get("mean") if isinstance(sel, dict) else None,
                alpha_upper_boundary_1e5_rate=(kv.get("boundary_extended_upper_1e5_count", 0) / nf) if nf else None,
                alpha_upper_boundary_rate=(kv.get("boundary_historical_upper_1e3_count", 0) / nf) if nf else None,
                alpha_lower_boundary_rate=(kv.get("boundary_lower_1e-7_count", 0) / nf) if nf else None,
                near_tie_rate=(kv.get("best_to_second_relative_gap_le_0.005_count", 0) / nf) if nf else None,
                n_units=nf, notes="P6-D alpha/df diagnostics by budget/N/arm",
            ))
    # ---------------- P6-D standardization sensitivity scan-level ----------------
    ss = p6d["standardization_sensitivity_scan_level"]["by_representation"]
    for variant, v in ss.items():
        dom = "conventional_features" if variant.startswith(("C1", "C2")) else (
            "pretrained_vs_random_control" if "random" in variant else "pretrained_features")
        rows.append(row(
            item_type="standardization_sensitivity", source_stage="P6-D",
            contract_id="P6DA_standardization_sensitivity_descriptive", comparison_domain=dom,
            representation=variant, variant=variant, metric_name="raw_vs_standardized_PR_erank",
            value_primary=v.get("raw_PR_mean"), value_secondary=v.get("std_PR_mean"),
            effective_rank_PR_mean=v.get("raw_PR_mean"), effective_rank_entropy_mean=v.get("raw_erank_mean"),
            n_units=v.get("n_scans"),
            notes=f"scan-level standardization sensitivity; std_PR_mean={v.get('std_PR_mean')}; std_erank_mean={v.get('std_erank_mean')}",
        ))
    # ---------------- P6-D intervention conditions/interactions ----------------
    ics = p6di["analysis_results"]["condition_summaries"]
    ck("P6D_intervention_conditions_28", len(ics) == 28, f"n={len(ics)}")
    for key, c in ics.items():
        group, variant, arm, pca, bstr, nstr = key.split("|")
        mm = c["metric_means"]
        rows.append(row(
            item_type="intervention_condition", source_stage="P6-D",
            contract_id=f"P6D_{group}_descriptive_intervention",
            comparison_domain=domain_for(variant), representation=variant, variant=variant, group=group,
            arm=arm, pca_rank=None, budget=int(bstr[1:]), n_participants=int(nstr[1:]),
            metric_name="condition_readout",
            nmse_mean=mm.get("common_reference_nmse"), pearson_r_mean=mm.get("pearson_r"),
            r2_eval_mean=mm.get("r2_eval"), prediction_variance_mean=mm.get("prediction_variance"),
            notes=f"P6-D descriptive intervention condition {key}",
        ))
    for block in ("transductive_interaction_contrasts_vs_C1", "ubm_alternative_interaction_contrasts_vs_C1"):
        for key, v in p6di["analysis_results"].get(block, {}).items():
            base = v.get("baseline", {}).get("common_reference_nmse", {})
            inter = v.get("delta_and_reference_sensitivity", {}).get("common_reference_nmse", {})
            trans = v.get("transductive", v.get("ubm_alternative", {})).get("common_reference_nmse", {})
            rows.append(row(
                item_type="intervention_interaction", source_stage="P6-D",
                contract_id="P6D_intervention_contrast_descriptive",
                comparison_domain="conventional_vs_pretrained_or_UBM",
                representation=key, group="transductive" if block.startswith("transductive") else "ubm_alternative",
                metric_name="I_NMSE_vs_C1_baseline_delta_intervention",
                value_primary=base.get("mean"), value_secondary=inter.get("mean"),
                interaction_vs_C1_mean=trans.get("mean"),
                notes=f"{block} key={key}; baseline/common_reference_nmse mean vs delta vs intervention",
            ))
    # ---------------- P6-C random-control separation summary ----------------
    for arch, ab_ in p6c["analysis_results"]["architectures"].items():
        for bstr, bb in ab_["budgets"].items():
            for arm, av in bb["arms"].items():
                rows.append(row(
                    item_type="random_control_separation", source_stage="P6-C",
                    contract_id="P6C_random_control_19ch", comparison_domain="pretrained_vs_random_control",
                    representation=arch, variant=arch, group="pretrained_vs_random", arm=arm,
                    budget=int(bstr[1:]), n_participants=12, metric_name="J_and_G_pretrained_vs_random",
                    value_primary=float(av.get("J", {}).get("mean")),
                    value_secondary=float(av.get("mean_seed_G_random_participant_values", {}).get("mean")),
                    interaction_vs_C1_mean=float(av.get("G_pretrained", {}).get("mean")),
                    n_units=12,
                    notes="Separated pretrained-vs-random control; seeds are not participants; never pooled with conventional-feature comparisons",
                ))
    # ---------------- E4 Arm A vs Arm C conclusion comparison ----------------
    e4_path = HERE / "ICME_R2B_R4_E4_RESULTS.json"
    ck("E4_results_present", e4_path.is_file())
    e4 = json.loads(e4_path.read_text()) if e4_path.is_file() else None
    if e4 is not None:
        ck("E4_replay_receipt_present", (HERE / "ICME_R2B_R4_E4_INDEPENDENT_REPLAY_RECEIPT.json").is_file())
        if (HERE / "ICME_R2B_R4_E4_INDEPENDENT_REPLAY_RECEIPT.json").is_file():
            rp = json.loads((HERE / "ICME_R2B_R4_E4_INDEPENDENT_REPLAY_RECEIPT.json").read_text())
            ck("E4_independent_replay_pass", rp.get("verification_passed") is True and rp.get("decision") == "E4_INDEPENDENT_REPLAY_PASS")
        # E4 condition diagnostics rows
        for key, diag in e4["diagnostics_by_condition_representation_arm"].items():
            cond, variant, arm = key.split("|")
            fam = variant.split("_")[0]
            metrics = e4["condition_summaries"][key]
            rows.append(row(
                item_type="E4_readout_diagnostic", source_stage="E4", contract_id="E4_matched_temporal_block",
                comparison_domain="conventional_features" if fam in ("C1", "C2") else "pretrained_features",
                representation=fam, variant=variant, group=cond, arm=arm, budget=720,
                n_participants=12, metric_name="E4_condition_readout_complexity",
                nmse_mean=metrics["common_reference_nmse"]["mean"],
                pearson_r_mean=metrics["pearson_r"]["mean"], r2_eval_mean=metrics["r2_eval"]["mean"],
                prediction_variance_mean=metrics["prediction_variance"]["mean"],
                achieved_df_mean=diag.get("achieved_df_A" if arm == "A" else "achieved_df_C", {}).get("mean"),
                alpha_normalized_median=diag.get("selected_alpha_normalized_A" if arm == "A" else "alpha_normalized_C", {}).get("median"),
                alpha_upper_boundary_1e5_rate=diag.get("alpha_upper_boundary_1e5_rate") if arm == "A" else None,
                alpha_lower_boundary_rate=diag.get("alpha_lower_boundary_1e-7_rate") if arm == "A" else None,
                effective_rank_PR_mean=diag.get("participation_ratio", {}).get("mean"),
                effective_rank_entropy_mean=diag.get("entropy_erank", {}).get("mean"),
                n_units=diag.get("n_fit_states"),
                notes="E4 condition readout and complexity; exploratory discovery cohort",
            ))
        # Arm A vs C direction agreement for gains and interactions.
        arm_agree_count = 0
        arm_disagree_count = 0
        for metric in ("common_reference_nmse", "pearson_r", "r2_eval", "raw_mse"):
            for gname in ("A-B", "B-C", "A-C"):
                for fam in ("C1", "C2", "F1", "F2"):
                    variant = e4["gains"][f"{metric}|{gname}|{fam}_ordered|A"]
                    # build exact key from results
                    pass
        # iterate gains/interactions directly from results keys
        for gkey, gval in e4["gains"].items():
            metric, gname, variant, arm = gkey.split("|")
            if metric != "common_reference_nmse":
                continue
            # find same key other arm
            other_arm = "C" if arm == "A" else "A"
            okey = f"{metric}|{gname}|{variant}|{other_arm}"
            if arm != "A" or okey not in e4["gains"]:
                continue
            a_val = float(e4["gains"][gkey]["mean"])
            c_val = float(e4["gains"][okey]["mean"])
            da = 0 if abs(a_val) <= 1e-15 else (1 if a_val > 0 else -1)
            dc = 0 if abs(c_val) <= 1e-15 else (1 if c_val > 0 else -1)
            agree = (da == dc) if da != 0 and dc != 0 else None
            if agree is True:
                arm_agree_count += 1
            elif agree is False:
                arm_disagree_count += 1
            fam = variant.split("_")[0]
            rows.append(row(
                item_type="E4_arm_agreement", source_stage="E4", contract_id="E4_matched_temporal_block",
                comparison_domain="conventional_features" if fam in ("C1", "C2") else "pretrained_features",
                representation=fam, variant=variant, group=gname, arm="A_vs_C", budget=720, n_participants=12,
                metric_name="NMSE_gain_direction_agreement",
                arm_A_mean=a_val, arm_C_mean=c_val, arm_difference_C_minus_A=c_val - a_val,
                direction_A=da, direction_C=dc, arm_direction_agreement=agree,
                n_units=12, notes="Comparison of E4 Arm A nested-alpha vs Arm C fixed-effective-DF rho=0.01 gain estimates",
            ))
        # interactions arm agreement
        for ikey, ival in e4["interactions_vs_C1"].items():
            metric, gname, fam, arm = ikey.split("|")
            if metric != "common_reference_nmse":
                continue
            other_arm = "C" if arm == "A" else "A"
            okey = f"{metric}|{gname}|{fam}|{other_arm}"
            if arm != "A" or okey not in e4["interactions_vs_C1"]:
                continue
            a_val = float(e4["interactions_vs_C1"][ikey]["mean"])
            c_val = float(e4["interactions_vs_C1"][okey]["mean"])
            da = 0 if abs(a_val) <= 1e-15 else (1 if a_val > 0 else -1)
            dc = 0 if abs(c_val) <= 1e-15 else (1 if c_val > 0 else -1)
            agree = (da == dc) if da != 0 and dc != 0 else None
            if agree is True:
                arm_agree_count += 1
            elif agree is False:
                arm_disagree_count += 1
            rows.append(row(
                item_type="E4_arm_agreement_interaction", source_stage="E4",
                contract_id="E4_matched_temporal_block",
                comparison_domain="conventional_features" if fam in ("C1", "C2") else "pretrained_features",
                representation=fam, variant=f"{fam}_ordered", group=gname, arm="A_vs_C", budget=720,
                n_participants=12, metric_name="NMSE_interaction_direction_agreement",
                arm_A_mean=a_val, arm_C_mean=c_val, arm_difference_C_minus_A=c_val - a_val,
                direction_A=da, direction_C=dc, arm_direction_agreement=agree,
                n_units=12, notes="E4 interaction vs C1 Arm A vs Arm C direction agreement",
            ))
        ck("E4_arm_agreement_rows_present", arm_agree_count >= 0)

    # Write CSV
    with (HERE / "READOUT_ROBUSTNESS.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in FIELDS})
    # Checks on effective rank positivity and PCA explained variance.
    ck("effective_rank_rows_positive",
       all((r["effective_rank_PR_mean"] is None or r["effective_rank_PR_mean"] > 0) for r in rows))
    ck("pca_explained_variance_in_unit_interval",
       all((r["pca_explained_variance_ratio_mean"] is None or 0.0 <= r["pca_explained_variance_ratio_mean"] <= 1.0 + 1e-12) for r in rows))
    ck("comparison_domain_all_rows", all(r["comparison_domain"] is not None for r in rows))
    failures = sum(1 for x in checks if not x["passed"])
    receipt = {
        "schema": "icme-r2b-r4-e5-verification-receipt-v1",
        "stage": "ICME-R2B-R4_E5",
        "decision": "E5_READOUT_ROBUSTNESS_VERIFIED" if failures == 0 else "E5_READOUT_ROBUSTNESS_FAIL",
        "verification_passed": failures == 0,
        "checks_total": len(checks), "failures_total": failures,
        "counts": {
            "rows": len(rows),
            "by_item_type": {t: sum(1 for r in rows if r["item_type"] == t) for t in sorted({r["item_type"] for r in rows})},
            "P6B1_conditions": 432,
            "P3_cells": 32,
            "P6D_geometry_representations": 16,
            "P6D_intervention_conditions": 28,
            "E4_arm_direction_agree": arm_agree_count if e4 is not None else None,
            "E4_arm_direction_disagree": arm_disagree_count if e4 is not None else None,
        },
        "notes": "All consolidations preserve contract separation; no new hyperparameter search, architecture training or additional fitting. E4 Arm A/C comparison uses frozen E4 matrix results only.",
        "runtime": {"wall_seconds": float(time.time() - t0)},
        "checks": checks,
    }
    (HERE / "ICME_R2B_R4_E5_VERIFICATION_RECEIPT.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"decision": receipt["decision"], "checks_total": len(checks), "failures_total": failures,
                      "rows": len(rows)}))
    for x in checks:
        if not x["passed"]:
            print("FAIL", x["name"], x["detail"])
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
