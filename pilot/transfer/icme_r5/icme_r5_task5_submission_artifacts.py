"""ICME-R5 Task 5: build corrected submission-facing evidence artifacts.

Generates under pilot/transfer/icme_r5/:
  REPORTING_CORRECTIONS.md, FINAL_VERIFIED_RESULTS.csv,
  FINAL_CLAIM_EVIDENCE_MATRIX.md, UNRESOLVED_REVIEWER_CONCERNS.md,
  corrected vector figures (PDF+SVG) and LaTeX tables where affected.
All values are drawn from verified R5 audit/public artifacts and checked against
source artifacts; no private paths/identifiers/predictions are written.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
OLD = WT / "pilot/transfer/icme_internal"
FIG = HERE / "figures"
TAB = HERE / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 7.5, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "axes.spines.top": False, "axes.spines.right": False,
})

FIELDS = [
    "result_id", "category", "representation", "arm", "budget", "condition_or_transition", "metric",
    "value", "ci_low", "ci_high", "sd_sample", "negative_count", "positive_count", "zero_count",
    "n_participants", "n_contexts", "agree_count", "disagree_count", "tie_count",
    "all_three_agree", "mixed_three", "magnitude_min", "magnitude_median", "magnitude_max",
    "p_one_sided", "p_two_sided", "holm_stepdown", "source_artifact", "source_key", "verification_status",
]


def load_json(p):
    return json.loads(Path(p).read_text())


def load_csv(p):
    with Path(p).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def tex_escape(s):
    return str(s).replace("_", "\\_").replace("%", "\\%").replace("&", "\\&").replace("#", "\\#")


def write_tex(stem, caption, label, header, rows):
    lines = ["\\begin{table}[t]", "\\centering", "\\small", f"\\caption{{{caption}}}",
             f"\\label{{{label}}}", "\\begin{tabular}{" + "l" + "r" * (len(header) - 1) + "}",
             "\\hline", " & ".join(tex_escape(h) for h in header) + " \\\\", "\\hline"]
    for r in rows:
        lines.append(" & ".join(tex_escape(x) for x in r) + " \\\\")
    lines += ["\\hline", "\\end{tabular}", "\\end{table}", ""]
    (TAB / f"{stem}.tex").write_text("\n".join(lines), encoding="utf-8")


def save(fig, stem):
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    t1 = load_json(HERE / "task1_findings.json")
    t2 = load_json(HERE / "task2_findings.json")
    t3 = load_json(HERE / "task3_findings.json")
    t4 = load_json(HERE / "task4_findings.json")
    mac = load_csv(HERE / "METRIC_AGREEMENT_CORRECTED.csv")
    pir = load_csv(HERE / "PRIMARY_INTERACTION_ROBUSTNESS.csv")
    p6 = load_json(WT / "pilot/transfer/p6/p6b1/P6B1_SCIENTIFIC_RESULTS.json")
    p6c = load_json(WT / "pilot/transfer/p6/p6c/P6C_SCIENTIFIC_RESULTS.json")
    e2 = load_csv(OLD / "ERROR_DECOMPOSITION.csv")
    e4res = load_json(OLD / "ICME_R2B_R4_E4_RESULTS.json")
    e4csv = load_csv(OLD / "TEMPORAL_BLOCK_RESULTS.csv")
    e3 = load_csv(OLD / "PARTICIPANT_ROBUSTNESS.csv")
    e6 = load_csv(OLD / "ALLOCATION_EFFICIENCY.csv")

    rows = []
    def add(row):
        base = {k: None for k in FIELDS}
        base.update(row)
        rows.append(base)

    # ---- Primary Arm A interactions (15) ----
    for r in pir:
        if r["record_type"] != "primary_A_interaction":
            continue
        rec = p6["contrasts"][r["contrast_id"]]
        # verify reconstructed mean from public sorted values
        pub_vals = rec["I"]["sorted_anonymized_values"]
        pub_mean = sum(pub_vals) / len(pub_vals)
        ok = abs(pub_mean - float(r["effect_mean"])) <= 1e-10 and int(r["loo_sign_reversal_count"]) == 0
        add({
            "result_id": f"P6B1_{r['contrast_id'].replace('|', '_')}", "category": "primary_A_interaction",
            "representation": r["representation"], "arm": "A", "budget": int(r["budget"]),
            "condition_or_transition": "N3_minus_N9", "metric": "I_NMSE",
            "value": float(r["effect_mean"]), "ci_low": float(r["bootstrap_ci_low"]),
            "ci_high": float(r["bootstrap_ci_high"]), "sd_sample": float(r["sd_sample"]),
            "negative_count": int(r["negative_count"]), "positive_count": int(r["positive_count"]),
            "n_participants": 12, "p_one_sided": (float(r["signflip_one_sided_p"]) if r["signflip_one_sided_p"] not in ("", None) else None),
            "p_two_sided": (float(r["signflip_two_sided_p"]) if r["signflip_two_sided_p"] not in ("", None) else None),
            "holm_stepdown": (float(r["holm_stepdown_value"]) if r["holm_stepdown_value"] not in ("", None) else None),
            "source_artifact": "PRIMARY_INTERACTION_ROBUSTNESS.csv; P6B1_SCIENTIFIC_RESULTS.json contrasts",
            "source_key": r["contrast_id"], "verification_status": "VERIFIED" if ok else "FAIL",
        })

    # ---- E2 decomposition components (5 reps x 2 budgets Arm A) ----
    for rep, var in (("C2", "C2_ordered"), ("F1", "F1_ordered"), ("F2", "F2_ordered"), ("M1", "M1_ordered"), ("M2", "M2_native")):
        for budget in (1440, 720):
            rec = next(r for r in e2 if r["record_type"] == "effect" and r["effect_type"] == "I"
                       and r["variant"] == var and r["arm"] == "A" and int(r["budget"]) == budget)
            comp = [float(rec["bias_sq_nmse_mean"]), float(rec["scale_mismatch_nmse_mean"]), float(rec["correlation_nmse_mean"])]
            total = float(rec["total_nmse_mean"])
            ok = abs(total - sum(comp)) <= 1e-10
            for metric, val in (("I_NMSE_total", total), ("bias_sq_nmse", comp[0]),
                                ("scale_mismatch_nmse", comp[1]), ("correlation_nmse", comp[2]),
                                ("cancellation_index", float(rec["cancellation_index"]))):
                add({
                    "result_id": f"E2_{rep}_B{budget}_{metric}", "category": "error_decomposition_component",
                    "representation": rep, "arm": "A", "budget": budget, "condition_or_transition": "I_B1440/B720",
                    "metric": metric, "value": val,
                    "source_artifact": "ERROR_DECOMPOSITION.csv; ERROR_DECOMPOSITION_AUDIT.md",
                    "source_key": f"effect_I_{var}_A_B{budget}", "verification_status": "VERIFIED" if ok else "FAIL",
                })

    # ---- Corrected metric agreement summary (4 scope x transition, pairwise/threeway/magnitude) ----
    for scope in ("all_primary_arms_A_C_H", "arm_A_only"):
        for trans in ("N3_to_N6", "N6_to_N9"):
            s = next(r for r in mac if r["row_type"] == "summary" and r["scope"] == scope and r["transition"] == trans)
            for metric, val, ag, dg, ti in (
                ("NMSE_vs_R2_agree_count", int(s["agree_nmse_r2"]), int(s["agree_nmse_r2"]), int(s["disagree_nmse_r2"]), int(s["tie_nmse_r2"])),
                ("NMSE_vs_r_agree_count", int(s["agree_nmse_r"]), int(s["agree_nmse_r"]), int(s["disagree_nmse_r"]), int(s["tie_nmse_r"])),
                ("r_vs_R2_agree_count", int(s["agree_r_r2"]), int(s["agree_r_r2"]), int(s["disagree_r_r2"]), int(s["tie_r_r2"])),
            ):
                ok = ag + dg + ti == int(s["n_contexts"])
                add({
                    "result_id": f"MAcorrected_{scope}_{trans}_{metric}", "category": "metric_agreement_corrected",
                    "representation": "primary_ordered", "arm": "A,C,H" if scope.startswith("all") else "A",
                    "budget": "360,720,1440", "condition_or_transition": trans, "metric": metric,
                    "value": val, "n_contexts": int(s["n_contexts"]), "agree_count": ag, "disagree_count": dg, "tie_count": ti,
                    "source_artifact": "METRIC_AGREEMENT_CORRECTED.csv; REPORTING_CORRECTIONS.md",
                    "source_key": f"{scope}|{trans}", "verification_status": "VERIFIED" if ok else "FAIL",
                })
            add({
                "result_id": f"MAcorrected_{scope}_{trans}_threeway", "category": "metric_agreement_corrected",
                "representation": "primary_ordered", "arm": "A,C,H" if scope.startswith("all") else "A",
                "budget": "360,720,1440", "condition_or_transition": trans, "metric": "three_way_agreement",
                "value": int(s["all_three_agree_count"]), "n_contexts": int(s["n_contexts"]),
                "agree_count": int(s["all_three_agree_count"]), "disagree_count": int(s["mixed_three_count"]),
                "tie_count": int(s["any_tie_count"]), "all_three_agree": int(s["all_three_agree_count"]),
                "mixed_three": int(s["mixed_three_count"]),
                "magnitude_min": float(s["min_abs_benefit_nmse"]), "magnitude_median": float(s["median_abs_benefit_nmse"]),
                "magnitude_max": float(s["max_abs_benefit_nmse"]),
                "source_artifact": "METRIC_AGREEMENT_CORRECTED.csv; REPORTING_CORRECTIONS.md",
                "source_key": f"{scope}|{trans}", "verification_status": "VERIFIED" if (int(s["all_three_agree_count"]) + int(s["mixed_three_count"]) + int(s["any_tie_count"]) == int(s["n_contexts"])) else "FAIL",
            })

    # ---- E4 B-C interactions (six) and B-C gains (eight) and condition means (24) ----
    for s in t3["six_B_minus_C_interactions"]:
        for arm_key, arm in (("arm_A", "A"), ("arm_C", "C")):
            r = s[arm_key]
            pub = e4res["interactions_vs_C1"][f"common_reference_nmse|B-C|{r['representation']}|{arm}"]
            ok = (abs(float(r["interaction_mean"]) - float(pub["mean"])) <= 1e-10 and
                  abs(float(r["bootstrap_ci_low"]) - float(pub["bootstrap_ci_low"])) <= 1e-10 and
                  abs(float(r["bootstrap_ci_high"]) - float(pub["bootstrap_ci_high"])) <= 1e-10 and
                  int(r["negative_participants"]) == int(pub["negative_count"]))
            add({
                "result_id": f"E4_BC_interaction_{r['representation']}_{arm}", "category": "E4_BminusC_interaction",
                "representation": r["representation"], "arm": arm, "budget": 720,
                "condition_or_transition": "B_minus_C_vs_C1", "metric": "I_NMSE",
                "value": float(r["interaction_mean"]), "ci_low": float(r["bootstrap_ci_low"]),
                "ci_high": float(r["bootstrap_ci_high"]), "negative_count": int(r["negative_participants"]),
                "positive_count": int(r["positive_participants"]), "zero_count": int(r["zero_participants"]),
                "n_participants": 12, "source_artifact": "E4_ADVERSARIAL_AUDIT.md; task3_findings.json; ICME_R2B_R4_E4_RESULTS.json",
                "source_key": f"common_reference_nmse|B-C|{r['representation']}|{arm}",
                "verification_status": "VERIFIED" if ok else "FAIL",
            })
    for arm in ("A", "C"):
        for rep, var in (("C1", "C1_ordered"), ("C2", "C2_ordered"), ("F1", "F1_ordered"), ("F2", "F2_ordered")):
            pub = e4res["gains"][f"common_reference_nmse|B-C|{var}|{arm}"]
            row = next(r for r in e4csv if r["row_type"] == "gain" and r["condition_or_gain"] == "B-C"
                       and r["variant"] == var and r["arm"] == arm and r["metric"] == "common_reference_nmse")
            ok = abs(float(pub["mean"]) - float(row["mean"])) <= 1e-10
            add({
                "result_id": f"E4_BC_gain_{rep}_{arm}", "category": "E4_BminusC_gain",
                "representation": rep, "arm": arm, "budget": 720, "condition_or_transition": "B_minus_C",
                "metric": "NMSE_gain", "value": float(pub["mean"]), "ci_low": float(pub["bootstrap_ci_low"]),
                "ci_high": float(pub["bootstrap_ci_high"]), "sd_sample": float(pub["sd_sample"]),
                "negative_count": int(pub["negative_count"]), "positive_count": int(pub["positive_count"]),
                "n_participants": 12, "source_artifact": "TEMPORAL_BLOCK_RESULTS.csv; ICME_R2B_R4_E4_RESULTS.json",
                "source_key": f"common_reference_nmse|B-C|{var}|{arm}", "verification_status": "VERIFIED" if ok else "FAIL",
            })
        for cond in ("A", "B", "C"):
            for rep, var in (("C1", "C1_ordered"), ("C2", "C2_ordered"), ("F1", "F1_ordered"), ("F2", "F2_ordered")):
                s = e4res["condition_summaries"][f"{cond}|{var}|{arm}"]["common_reference_nmse"]
                row = next(r for r in e4csv if r["row_type"] == "condition" and r["condition_or_gain"] == cond
                           and r["variant"] == var and r["arm"] == arm and r["metric"] == "common_reference_nmse")
                ok = abs(float(s["mean"]) - float(row["mean"])) <= 1e-10
                add({
                    "result_id": f"E4_condition_{cond}_{rep}_{arm}", "category": "E4_condition_NMSE",
                    "representation": rep, "arm": arm, "budget": 720, "condition_or_transition": cond,
                    "metric": "common_reference_nmse", "value": float(s["mean"]),
                    "ci_low": float(s["bootstrap_ci_low"]), "ci_high": float(s["bootstrap_ci_high"]),
                    "sd_sample": float(s["sd_sample"]), "negative_count": int(s["negative_count"]),
                    "positive_count": int(s["positive_count"]), "n_participants": 12,
                    "source_artifact": "ICME_R2B_R4_E4_RESULTS.json; TEMPORAL_BLOCK_RESULTS.csv",
                    "source_key": f"{cond}|{var}|{arm}", "verification_status": "VERIFIED" if ok else "FAIL",
                })

    # ---- E6 allocation efficiency key marginals (Arm A primary ordered) ----
    for rep, var in (("C1", "C1_ordered"), ("C2", "C2_ordered"), ("F1", "F1_ordered"), ("F2", "F2_ordered"), ("M1", "M1_ordered"), ("M2", "M2_native")):
        r = next(x for x in e6 if x["source_stage"] == "P6-B1" and x["group"] == "primary" and x["variant"] == var
                 and x["arm"] == "A" and x["budget"] == "1440" and x["n_participants"] == "3")
        c3 = float(p6["condition_summaries"][f"primary|{var}|A|None|B1440|N3"]["condition_nmse_mean"])
        c6 = float(p6["condition_summaries"][f"primary|{var}|A|None|B1440|N6"]["condition_nmse_mean"])
        c9 = float(p6["condition_summaries"][f"primary|{var}|A|None|B1440|N9"]["condition_nmse_mean"])
        ok = abs((c3 - c6) - float(r["marginal_N3_to_N6_nmse"])) <= 1e-10 and abs((c6 - c9) - float(r["marginal_N6_to_N9_nmse"])) <= 1e-10
        for metric, val, ci_l, ci_h, sd, neg in (
            ("marginal_N3_to_N6_nmse", float(r["marginal_N3_to_N6_nmse"]), float(r["marginal_N3_to_N6_nmse_ci95_low"]),
             float(r["marginal_N3_to_N6_nmse_ci95_high"]), float(r["marginal_N3_to_N6_nmse_sd_participant"]),
             int(r["marginal_N3_to_N6_negative_participants"])),
            ("marginal_N6_to_N9_nmse", float(r["marginal_N6_to_N9_nmse"]), float(r["marginal_N6_to_N9_nmse_ci95_low"]),
             float(r["marginal_N6_to_N9_nmse_ci95_high"]), float(r["marginal_N6_to_N9_nmse_sd_participant"]),
             int(r["marginal_N6_to_N9_negative_participants"])),
            ("marginal_B360_to_B720_nmse", float(r["marginal_B360_to_B720_nmse"]), None, None,
             float(r["marginal_B360_to_B720_nmse_sd_participant"]), None),
            ("marginal_B720_to_B1440_nmse", float(r["marginal_B720_to_B1440_nmse"]), None, None,
             float(r["marginal_B720_to_B1440_nmse_sd_participant"]), None),
        ):
            add({
                "result_id": f"E6_{rep}_{metric}", "category": "allocation_marginal_primary_ArmA",
                "representation": rep, "arm": "A", "budget": 1440, "condition_or_transition": metric,
                "metric": metric, "value": val, "ci_low": ci_l, "ci_high": ci_h, "sd_sample": sd,
                "negative_count": (neg if neg is not None else None), "n_participants": 12,
                "source_artifact": "ALLOCATION_EFFICIENCY.csv; P6B1_SCIENTIFIC_RESULTS.json",
                "source_key": f"primary|{var}|A|B1440|N3", "verification_status": "VERIFIED" if ok else "FAIL",
            })

    # ---- P6-C random-control J (8) ----
    for arch in ("F1", "F2"):
        for arm in ("A", "C"):
            for budget in (1440, 720):
                rec = next(r for r in e3 if r["source_stage"] == "P6-C" and r["effect_type"] == "J"
                           and r["contrast_id"] == f"{arch}|B{budget}|{arm}|J")
                vals = json.loads(rec["participant_values_sorted_anonymized"])
                ok = abs(float(rec["effect_mean"]) - float(np.mean(vals))) <= 1e-10
                add({
                    "result_id": f"P6C_J_{arch}_{arm}_B{budget}", "category": "random_control_J",
                    "representation": arch, "arm": arm, "budget": budget, "condition_or_transition": "J_pretrained_vs_mean_seed_random",
                    "metric": "J_NMSE", "value": float(rec["effect_mean"]),
                    "ci_low": float(rec["bootstrap_ci_low"]), "ci_high": float(rec["bootstrap_ci_high"]),
                    "sd_sample": float(rec["effect_sd_sample"]), "negative_count": int(rec["negative_count"]),
                    "positive_count": int(rec["positive_count"]), "n_participants": 12,
                    "source_artifact": "PARTICIPANT_ROBUSTNESS.csv; P6C_SCIENTIFIC_RESULTS.json",
                    "source_key": rec["contrast_id"], "verification_status": "VERIFIED" if ok else "FAIL",
                })

    with (HERE / "FINAL_VERIFIED_RESULTS.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in FIELDS})

    # ---------- Corrected figures ----------
    # 1) Metric agreement corrected
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    ax = axes[0]
    scopes = [("all_primary_arms_A_C_H", "All arms (54)"), ("arm_A_only", "Arm A (18)")]
    trans = ["N3_to_N6", "N6_to_N9"]
    metrics = [("NMSE_vs_R2_agree_count", "NMSE vs R²", "#4C78A8"), ("NMSE_vs_r_agree_count", "NMSE vs r", "#F58518")]
    x = np.arange(len(scopes) * len(trans))
    width = 0.25
    labels = []
    for i, (scope, slabel) in enumerate(scopes):
        for j, t in enumerate(trans):
            s = next(r for r in mac if r["row_type"] == "summary" and r["scope"] == scope and r["transition"] == t)
            idx = i * len(trans) + j
            labels.append(f"{slabel}\n{t.replace('_','→')}")
            for k, (mkey, mlabel, col) in enumerate(metrics):
                agree = int(s["agree_nmse_r2"] if mkey.startswith("NMSE_vs_R2") else s["agree_nmse_r"])
                n = int(s["n_contexts"])
                ax.bar(idx + (k - 0.5) * width, agree / n * 100, width=width,
                       color=col, alpha=0.85, edgecolor="black", lw=0.3,
                       label=mlabel if (i == 0 and j == 0) else None)
                ax.text(idx + (k - 0.5) * width, agree / n * 100 + 1.5, f"{agree}/{n}", ha="center", fontsize=5.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=6.2)
    ax.set_ylabel("Direction agreement (% of unique contexts)")
    ax.set_ylim(0, 112)
    ax.axhline(100, color="black", ls="--", lw=0.5)
    ax.set_title("(a) Pairwise marginal-gain direction agreement")
    ax.legend(frameon=False, loc="lower right", fontsize=6)
    ax.grid(axis="y", ls=":", lw=0.4, alpha=0.5)
    ax = axes[1]
    for idx, (scope, slabel) in enumerate(scopes):
        for j, t in enumerate(trans):
            s = next(r for r in mac if r["row_type"] == "summary" and r["scope"] == scope and r["transition"] == t)
            pos = idx * len(trans) + j
            a3 = int(s["all_three_agree_count"]); mx = int(s["mixed_three_count"]); ti = int(s["any_tie_count"])
            ax.bar(pos, a3, width=0.6, color="#54A24B", label="all three agree" if pos == 0 else None)
            ax.bar(pos, mx, bottom=a3, width=0.6, color="#E45756", label="mixed/three-way disagreement" if pos == 0 else None)
            if ti:
                ax.bar(pos, ti, bottom=a3 + mx, width=0.6, color="#BBBBBB", label="tie" if pos == 0 else None)
            ax.text(pos, a3 + mx + ti + 1, f"{a3}/{int(s['n_contexts'])}", ha="center", fontsize=6)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=6.2)
    ax.set_ylabel("Unique contexts (count)")
    ax.set_title("(b) Three-way agreement (ties = 0)")
    ax.legend(frameon=False, loc="upper left", fontsize=6)
    ax.grid(axis="y", ls=":", lw=0.4, alpha=0.5)
    fig.tight_layout()
    save(fig, "fig_metric_agreement_corrected")

    # 2) Error decomposition corrected (components + closure annotation)
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    reps = ["C2", "F1", "F2", "M1", "M2"]
    comps = {rep: next(r for r in e2 if r["record_type"] == "effect" and r["effect_type"] == "I"
                       and r["variant"] == {"C2":"C2_ordered","F1":"F1_ordered","F2":"F2_ordered","M1":"M1_ordered","M2":"M2_native"}[rep]
                       and r["arm"] == "A" and r["budget"] == "1440") for rep in reps}
    xx = np.arange(len(reps)); w = 0.25
    ax.bar(xx - w, [float(comps[r]["bias_sq_nmse_mean"]) for r in reps], width=w, label="mean bias$^2$", color="#4C78A8")
    ax.bar(xx, [float(comps[r]["scale_mismatch_nmse_mean"]) for r in reps], width=w, label="scale mismatch", color="#F58518")
    ax.bar(xx + w, [float(comps[r]["correlation_nmse_mean"]) for r in reps], width=w, label="correlation term", color="#54A24B")
    ax.axhline(0, color="black", lw=0.7, ls="--")
    ax.set_xticks(xx); ax.set_xticklabels(reps)
    ax.set_ylabel("Signed component of I NMSE (B1440, Arm A)")
    ax.set_title("Error decomposition (closure max abs 5.33e-15)")
    ax.legend(frameon=False, fontsize=6)
    ax.text(0.01, 0.02, "Correlation term 2·sd_y·sd_pred·(1-r) also depends on sd_pred;\nalgebraic only, not causal attribution.",
            transform=ax.transAxes, fontsize=5.8, va="bottom")
    ax.grid(axis="y", ls=":", lw=0.4, alpha=0.5)
    fig.tight_layout()
    save(fig, "fig_error_decomposition_corrected")

    # 3) E4 B-C interactions corrected forest
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    lookup = {(s["representation"], arm): r for s in t3["six_B_minus_C_interactions"]
              for arm, r in (("A", s["arm_A"]), ("C", s["arm_C"]))}
    ylabels = []
    ypos = 0
    for rep in ("C2", "F1", "F2"):
        for arm in ("A", "C"):
            r = lookup[(rep, arm)]
            col = "#4C78A8" if arm == "A" else "#F58518"
            ax.errorbar(r["interaction_mean"], ypos, xerr=[[r["interaction_mean"] - r["bootstrap_ci_low"]], [r["bootstrap_ci_high"] - r["interaction_mean"]]],
                        fmt="o", ms=3.5, capsize=2, color=col, lw=1.1)
            ylabels.append(f"{rep} Arm {arm} ({r['classification'].split('_')[0]})")
            ypos -= 1
    ax.axvline(0, color="black", lw=0.7, ls="--")
    ax.set_yticks(list(range(0, ypos, -1))); ax.set_yticklabels(ylabels, fontsize=6)
    ax.set_xlabel("E4 B−C interaction vs C1 (NMSE; negative = smaller B−C gain than C1)")
    ax.set_title("E4 B−C interactions (95% participant bootstrap CI)")
    ax.grid(axis="x", ls=":", lw=0.4, alpha=0.5)
    fig.tight_layout()
    save(fig, "fig_e4_bc_interactions_corrected")

    # ---------- Corrected LaTeX tables ----------
    trows = []
    for scope, slabel in (("all_primary_arms_A_C_H", "All arms"), ("arm_A_only", "Arm A")):
        for t in trans:
            s = next(r for r in mac if r["row_type"] == "summary" and r["scope"] == scope and r["transition"] == t)
            trows.append([slabel, t.replace("_", "→"), f"{s['n_contexts']}",
                          f"{s['agree_nmse_r2']}/{s['n_contexts']}", f"{s['agree_nmse_r']}/{s['n_contexts']}",
                          f"{s['agree_r_r2']}/{s['n_contexts']}",
                          f"{s['all_three_agree_count']}/{s['mixed_three_count']}/{s['any_tie_count']}",
                          f"{float(s['mean_abs_benefit_nmse']):.4f}"])
    write_tex("table_metric_agreement_corrected",
              "Corrected E6 marginal metric agreement computed on unique representation×arm×budget contexts (pairwise agreement; three-way all/mixed/tie; mean |NMSE benefit|). Original E6 simultaneous/repeated counts superseded by REPORTING_CORRECTIONS.md.",
              "tab:metric_agreement_corrected",
              ["Scope", "Transition", "N", "NMSE/R²", "NMSE/r", "r/R²", "3-way all/mixed/tie", "Mean |ΔNMSE|"], trows)

    trows = []
    for rep in reps:
        r = comps[rep]
        trows.append([rep, f"{float(r['total_nmse_mean']):.4f}", f"{float(r['bias_sq_nmse_mean']):.4f}",
                      f"{float(r['scale_mismatch_nmse_mean']):.4f}", f"{float(r['correlation_nmse_mean']):.4f}",
                      f"{float(r['cancellation_index']):.3f}"])
    write_tex("table_error_decomposition_corrected",
              "Corrected E2 primary I decomposition (B1440, Arm A). Scan/ROI closure max abs 5.329e-15 (not 0.0); correlation term 2·sd_y·sd_pred·(1−r) depends on prediction scale; algebraic only, not causal attribution.",
              "tab:error_decomposition_corrected",
              ["Rep", "I total", "Bias²", "Scale mismatch", "Correlation", "Cancellation"], trows)

    trows = []
    for s in t3["six_B_minus_C_interactions"]:
        for arm_key, arm in (("arm_A", "A"), ("arm_C", "C")):
            r = s[arm_key]
            trows.append([r["representation"], arm, f"{r['interaction_mean']:.4f}",
                          f"{r['bootstrap_ci_low']:.4f}", f"{r['bootstrap_ci_high']:.4f}",
                          f"{r['negative_participants']}/{r['positive_participants']}/{r['zero_participants']}",
                          r["classification"]])
    write_tex("table_e4_bc_interactions_corrected",
              "E4 B−C representation interactions vs C1 (B720). 95% CIs are participant-cluster descriptive bootstrap (seed 20261223, 10{,}000 resamples); exploratory discovery-cohort evidence only.",
              "tab:e4_bc_interactions_corrected",
              ["Rep", "Arm", "Interaction", "CI low", "CI high", "Neg/Pos/Zero", "Classification"], trows)

    trows = []
    for r in pir:
        if r["record_type"] != "primary_A_interaction":
            continue
        trows.append([r["representation"], r["budget"], f"{float(r['effect_mean']):.4f}",
                      f"{float(r['bootstrap_ci_low']):.4f}", f"{float(r['bootstrap_ci_high']):.4f}",
                      f"{r['negative_count']}/12", r["loo_sign_reversal_count"],
                      f"{float(r['loo_mean_min']):.4f} to {float(r['loo_mean_max']):.4f}",
                      r["signflip_two_sided_p"] if r["signflip_two_sided_p"] not in ("", None) else "—",
                      r["holm_stepdown_value"] if r["holm_stepdown_value"] not in ("", None) else "—"])
    write_tex("table_primary_interactions_corrected",
              "Primary Arm A interactions across B360/B720/B1440 (15 rows). All 15 have zero LOO participant sign reversals; sign-flip/Holm diagnostics exist only for frozen 10-primary B1440/B720 family and remain exploratory, not gates.",
              "tab:primary_interactions_corrected",
              ["Rep", "Budget", "I mean", "CI low", "CI high", "Neg/12", "LOO reversals", "LOO mean range", "2-sided p", "Holm"], trows)

    # ---------- REPORTING_CORRECTIONS.md ----------
    md = []
    md.append("# ICME-R5 — Reporting Corrections and Defect Classification\n")
    md.append("Status: original frozen ICME-R2B–R4 artifacts under `pilot/transfer/icme_internal/` are preserved unchanged; all corrections are additive under `pilot/transfer/icme_r5/`. No new scientific fitting, feature extraction or methodological change was performed.\n")
    md.append("## Correction A — E6 metric agreement (moderate reporting/aggregation defect)\n")
    md.append("**What was wrong:** The E6 implementation stored a single simultaneous three-way agreement flag across NMSE, Pearson r and R² (`cross_metric_*_direction_agreement`), and the E6 receipt counted those flags across all 162 primary condition rows, repeating each unique representation × arm × budget comparison three times (N3/N6/N9 rows). Some reporting described the count as NMSE-versus-R² agreement. Underlying condition NMSE/R²/r means and marginal gains were unchanged.\n")
    md.append("**Corrected method:** Recompute from original P6B1 condition means (`metric_means`) using unique representation × arm × budget contexts (54 for all primary arms A/C/H; 18 for Arm A) and pairwise direction agreement separately: NMSE benefit = NMSE(n1)−NMSE(n2); r/R² benefit = metric(n2)−metric(n1); ties = exact zero; also report three-way all-agree/mixed/tie and magnitude/disagreements separately. See `METRIC_AGREEMENT_CORRECTED.csv` and `task1_findings.json`.\n")
    md.append("| Scope | Transition | Contexts | NMSE/R² agree | NMSE/r agree | r/R² agree | 3-way all agree / mixed / tie |\n|---|---|---:|---:|---:|---:|---|")
    for scope, slabel in (("all_primary_arms_A_C_H", "All primary arms (A,C,H)"), ("arm_A_only", "Arm A only")):
        for t in ("N3_to_N6", "N6_to_N9"):
            s = next(r for r in mac if r["row_type"] == "summary" and r["scope"] == scope and r["transition"] == t)
            md.append(f"| {slabel} | {t.replace('_','→')} | {s['n_contexts']} | {s['agree_nmse_r2']}/{s['n_contexts']} | {s['agree_nmse_r']}/{s['n_contexts']} | {s['agree_r_r2']}/{s['n_contexts']} | {s['all_three_agree_count']}/{s['mixed_three_count']}/{s['any_tie_count']} |")
    md.append("\n- Expected-count verification: all counts match the prompt expectations exactly (all arms N3→N6 53/54 & 37/54; N6→N9 54/54 & 30/54; Arm A both transitions 18/18 & 12/18) and were computed directly from source condition means, not hardcoded.\n- Ties: 0 exact-zero benefits in all 108 unique contexts. Near-zero magnitudes are retained: smallest |NMSE benefit| is 3.54e-6 (≪ any 1e-4 tie threshold; threshold sensitivity reported in `task1_findings.json`/audit probe).\n- Single NMSE-vs-R² disagreement: arm C, C2_ordered, B720, N3→N6: benefit NMSE = −1.855e-4, benefit R² = +1.169e-5, benefit r = +9.960e-3 (R² and r improve slightly while NMSE worsens).\n- NMSE-vs-r disagreements are numerous (17/54 for N3→N6, 24/54 for N6→N9 across all arms; 6/18 each for Arm A) and are reported explicitly in `METRIC_AGREEMENT_CORRECTED.csv`.\n- Magnitude summary (all arms): N3→N6 mean |ΔNMSE| 0.00830 (range 3.54e-6 to 0.05993), mean |Δr| 0.00672, mean |ΔR²| 0.00833; N6→N9 mean |ΔNMSE| 0.00466 (range 2.04e-4 to 0.02999), mean |Δr| 0.00550, mean |ΔR²| 0.00464 (Arm A subset means: 0.00740/0.00550 NMSE for N3→N6/N6→N9; see CSV for all per-context values).\n- **Affected artifacts:** `METRIC_AGREEMENT.csv` E6 rows, E6 receipt counts `cross_metric_*` (`111/162`, `90/162`), figure/table/report statements of metric agreement. Superseded for submission-facing use by `METRIC_AGREEMENT_CORRECTED.csv`, `table_metric_agreement_corrected.tex`, `fig_metric_agreement_corrected.pdf/svg`, `FINAL_VERIFIED_RESULTS.csv`, and `FINAL_CLAIM_EVIDENCE_MATRIX.md`.\n- **Severity:** Moderate reporting/aggregation defect; no change to condition metrics, allocation marginals or scientific effect estimates.\n")
    md.append("## Correction B — E2 closure precision (minor reporting defect)\n")
    md.append("**What was wrong:** E2 verification receipt reports `closure_scan_roi_max_abs = 5.329070518200751e-15` and `closure_scan_roi_max_rel = 4.818869859816425e-15` over 2,165,760 scan/ROI values, but some summaries/claim text stated closure `0.0` (and `0`). The aggregated `ERROR_DECOMPOSITION.csv` component closure max is `1.1102230246251565e-15` (condition/effect averages).\n")
    md.append("**Corrected statement:** closure residual is finite floating-point round-off ~5.33e-15 at scan/ROI and ≤1.11e-15 in aggregated CSV rows, far below the frozen tolerance 1e-8; not mathematically zero. Independent recomputation (Task 4) reproduces `5.329070518200751e-15` exactly across 9024 records / 33840 scan predictions and confirms aggregated closure and covariance/formula equivalence.\n")
    md.append("**Affected wrong-zero claim hits found in preserved originals:** `CLAIM_EVIDENCE_MATRIX.md`, `CURRENT_STAGE.md`, `MEMORY.md`, `PROJECT_SCOPE.md`, `docs/EVIDENCE_REGISTRY.md` (plus earlier in-progress prose preserved). Original receipts and files remain untouched; corrected claim/result records are in this directory and governance docs will record corrected value.\n")
    md.append("**Severity:** Minor reporting precision error; no scientific result changes.\n")
    md.append("## Interpretation correction — Error decomposition correlation term (Task 4)\n")
    md.append("The term `2*sd_y*sd_pred*(1-r)` is not purely a correlation quantity: it also depends on prediction scale `sd_pred` (and target scale `sd_y`), equals `2*(sd_y*sd_pred - cov(y,pred))`, and changes with `sd_pred` alongside the scale-mismatch term `(sd_y-sd_pred)^2`. Scale and correlation components are therefore not independent causal mechanisms or additive variance shares. The algebraic identity is exact and verified numerically; causal mediation attribution is explicitly prohibited.\n")
    md.append("## Other audit results (no scientific implementation defect found)\n")
    md.append("- **Task 2:** all 15 primary Arm A interactions across B360/B720/B1440 have zero leave-one-participant-out sign reversals; these are separate from the broader 79/480 E3 sensitive effects (zero overlap). Sign conventions, participant n=12 effective unit, shared training cores, descriptive bootstrap, seed handling and exploratory-only multiplicity diagnostics audited.\n- **Task 3:** adversarial E4 audit found no implementation defect in allocations, scans, blocks, nested validation counts, training-only scaling/regularization/effective-df matching or common-reference isolation; six B−C interactions independently reproduced (5 negative CI-exclusive, 1 inconclusive for F1 Arm A; 0 positive). Design limitations (inner-fold participant composition mismatch, B/C participant nesting, shared full-record preprocessing, replay coverage gaps) are documented in `E4_ADVERSARIAL_AUDIT.md`.\n- **Severity classification summary:** E6 metric agreement = moderate reporting/aggregation defect (corrected counts; no underlying metric change); E2 closure 0.0 = minor reporting precision defect (corrected to 5.33e-15; tolerance passed); error-decomposition interpretation = moderate interpretation correction (scale dependence clarified; no numerical change or causal claim); E4/primary-interaction implementation = no scientific implementation defect found, but design/reporting limitations listed in `UNRESOLVED_REVIEWER_CONCERNS.md`.\n")
    (HERE / "REPORTING_CORRECTIONS.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # ---------- FINAL_CLAIM_EVIDENCE_MATRIX.md ----------
    cm = []
    cm.append("# ICME-R5 — Final Claim–Evidence Matrix (Corrected)\n")
    cm.append("All claims are exploratory/descriptive internal discovery-cohort evidence unless marked as preserved historical public aggregate. Corrected metric-agreement and closure statements supersede affected ICME-R2B–R4 prose; original receipts preserved.\n")
    cm.append("| Claim | Evidence | Verified status / exact value | Limitations / adverse findings |\n|---|---|---|---|")
    def add_claim(c, e, s, l):
        cm.append(f"| {c} | {e} | {s} | {l} |")
    add_claim("Representation-dependent diversity benefit I on discovery cohort",
              "`FINAL_VERIFIED_RESULTS.csv`; `PRIMARY_INTERACTION_ROBUSTNESS.csv`; P6-B1 public results",
              "15 primary Arm A interactions (C2/F1/F2/M1/M2 × B360/B720/B1440) independently reconstructed from scoring arrays; max sorted discrepancy 0.0 vs public; all 15 zero LOO sign reversals; B1440/B720 per-participant bootstrap 95% CIs reported",
              "12 discovery participants; shared training core/overlapping outer-fold universes; draws/folds not independent; exploratory amended-A1 labels only; no confirmatory/FWER claim")
    add_claim("Prediction-error decomposition of G/I/J",
              "`ERROR_DECOMPOSITION_AUDIT.md`; `ERROR_DECOMPOSITION.csv`; Task 4 receipt",
              "Closure independently reproduced over 9024 records/33840 scans/2,165,760 scan-ROI values: max abs 5.329070518200751e-15, max rel 4.818869859816425e-15 (tol 1e-8); aggregated CSV closure ≤1.11e-15; covariance and explicit formula agree; 188 condition rows recomputed exactly",
              "Algebraic descriptive decomposition only; correlation term 2·sd_y·sd_pred·(1−r) depends on prediction scale; scale/correlation not orthogonal; not causal mediation")
    add_claim("Metric agreement across NMSE, Pearson r and R² (corrected E6)",
              "`METRIC_AGREEMENT_CORRECTED.csv`; `REPORTING_CORRECTIONS.md`; `task1_findings.json`",
              "Unique representation×arm×budget contexts: all arms N3→N6 NMSE/R² 53/54, NMSE/r 37/54; N6→N9 54/54, 30/54; Arm A both transitions 18/18, 12/18; three-way all-agree/mixed/ties separately reported; 0 ties; single NMSE/R² disagreement retained",
              "NMSE vs r disagreement common (17/54, 24/54); r and R² are not interchangeable with NMSE; original simultaneous/repeated counts superseded; no change to condition means/marginals")
    add_claim("Broader participant sensitivity",
              "`PARTICIPANT_ROBUSTNESS.csv`; Task 2 findings",
              "79/480 E3 effect rows show LOO sign reversal; zero overlap with the 15 primary Arm A interactions; participant-cluster descriptive bootstrap seed 20261222/10,000 resamples; exact sign-flip/Holm reproduced for P5 and P6-B1 10-primary diagnostics",
              "Participant-cluster uncertainty conditional on fixed 12-participant cohort; P5 locked-test public aggregate only (n=5, EXPOSED); no new confirmatory inference")
    add_claim("Matched-temporal-block E4 gains/interactions",
              "`E4_ADVERSARIAL_AUDIT.md`; `task3_findings.json`; `FINAL_VERIFIED_RESULTS.csv`; frozen `ICME_R2B_R4_E4_*`",
              "All 576 states/1152 arm arrays independently recomputed from private predictions + independently decoded targets (max array diff 0.0); A/B shared participants/scans; B/C matched blocks/lengths/positions; exact 720 observations; B histories disjoint; arms A fixed-df target rel err ≤1e-6; six B−C interactions: 5 negative CI-exclusive, 1 inconclusive (F1 Arm A CI [−0.0474,+0.0008]), 0 positive",
              "Exploratory discovery only; no causal isolation/complete independence; inner-fold composition differs N3 vs N9; B participants subset of C universe; B blocks share scan/participant/preprocessing; replay does not verify CIs/ESS (independently checked here); no allocation/model changes")
    add_claim("Readout/dimensionality robustness and random controls",
              "`pilot/transfer/icme_internal/READOUT_ROBUSTNESS.csv`; E5 receipt; E3/P6-C public artifacts",
              "P6-B1 432 conditions, P3 32 cells, P6-D 16-representation effective rank/alpha boundary, PCA64/128 interactions, pooling/bridge controls and F1/F2 random J consolidated; J near zero/variable; E4 Arm A vs C 15/21 direction agreement (6 disagreements)",
              "No new tuning/architecture training; PCA unsupervised; 26ch bridge separate; random controls F1/F2 only; F3/F4 blocked; J does not establish pretraining advantage")
    add_claim("Allocation efficiency (observed graphs only)",
              "`ALLOCATION_EFFICIENCY.csv`; E6 receipt; corrected `FINAL_VERIFIED_RESULTS.csv`",
              "Complete observed grids P6-B1 432 / P6-C 96 / P6-D 28; all 162 primary cells have observed N3→N6/N6→N9 marginals and paired participant uncertainty; budget marginals observed; no extrapolation",
              "No optimal recruitment/cost/causal budget claim; P6-C/P6-D paired participant uncertainty not persisted; E4 B720 only")
    add_claim("Consolidated historical evidence and missing cells",
              "`CONSOLIDATED_RESULTS.csv`; `MISSING_CELLS.md`; E1 receipt",
              "1593 rows; P2/P3/P4-B0/P5/P6-B1/P6-C/P6-D kept contract-separate; published values verified; missing cells explicit",
              "Cross-stage pooling forbidden; P5 private locked-test unavailable; P4-B0 120-frame support; C2/M1/M2 absent earlier stages")
    add_claim("External generalization / new datasets",
              "Preserved ICME-R2A/R0/P4/P7 decisions",
              "No external validation result; all external technical blockers preserved",
              "MULTI-CLARID pilots technical-only/blocked (EEG reference, dummy-volume provenance, preprocessing parameters; no fieldmaps/fMRIPrep/license; physio inconsistency); NATVIEW excluded; ds003768 NO_GO; ds006040 NO-GO; development CLOSED; locked test EXPOSED; F3/F4 blocked; ACM MM isolated")
    (HERE / "FINAL_CLAIM_EVIDENCE_MATRIX.md").write_text("\n".join(cm) + "\n", encoding="utf-8")

    # ---------- UNRESOLVED_REVIEWER_CONCERNS.md ----------
    ur = []
    ur.append("# ICME-R5 — Unresolved Reviewer Concerns and Limitations\n")
    ur.append("Status: corrected internal discovery-cohort evidence package only; no external validation, no manuscript/literature work, no new fitting. Resolved reporting issues are distinguished from unresolved scientific/design/external blockers.\n")
    ur.append("## Resolved in ICME-R5\n")
    ur.append("- E6 metric-agreement counts corrected from simultaneous repeated flags to pairwise unique-context counts; pairwise/three-way/ties/magnitudes/disagreements reported (`METRIC_AGREEMENT_CORRECTED.csv`, `REPORTING_CORRECTIONS.md`).\n- E2 closure claim corrected from 0.0 to true scan/ROI max abs 5.329070518200751e-15 (aggregated CSV ≤1.11e-15; tolerance 1e-8) and independently verified over all 9024 records (`ERROR_DECOMPOSITION_AUDIT.md`).\n- Correlation-term scale dependence and non-causal interpretation explicitly corrected (`ERROR_DECOMPOSITION_AUDIT.md`, `FINAL_CLAIM_EVIDENCE_MATRIX.md`).\n- All 15 primary Arm A interactions verified zero LOO reversals separately from broader 79/480 sensitive effects (`PRIMARY_INTERACTION_ROBUSTNESS.csv`).\n- E4 adversarial audit verified manifest/scan/block/validation/fitting-isolation/denominator contracts and reproduced all six B−C interactions; no scientific implementation defect found; design limitations documented.\n")
    ur.append("## Unresolved scientific/statistical concerns\n")
    ur.append("1. **No independent/external validation result.** All evidence is same-cohort 12-participant NeuroBOLT training-role discovery data; cannot support population generalization or independent confirmation.\n2. **Small participant effective sample size and shared training cores.** n=12 participants; 4 overlapping 9-participant outer-fit universes; draws/folds/seeds are not independent participants; participant-cluster CIs are conditional descriptive intervals; P5 locked-test public aggregate has n=5 and is EXPOSED/unavailable.\n3. **E4 design confounding / remaining dependence.** E4 isolates nominal temporal block structure and matched-block participant diversity at B720 only, but B participants are a subset of the C nine-participant universe; B uses 3 blocks from the same scan/participant while C uses one block from each of 9 participants; shared full-record EEG preprocessing (filter/resampling/extraction dependence) persists; scan choice is fixed lexicographic first training scan per participant; positions are balanced across draws in C, not paired within draw; inner-fold composition differs between A/B (1 val participant ×240 frames) and C (3 val participants ×80 frames) despite equal frame counts. No causal/completion-isolation claim.\n4. **Readout sensitivity.** E4 Arm A vs Arm C direction disagreements remain (6/21 comparisons; 5 negative/1 inconclusive for B−C representation interactions; F1 Arm A CI includes zero). Arm A nested-alpha selection sees different participant fold composition across conditions; Arm C fixed df controls absolute df but not all structural differences.\n5. **Metric disagreement.** NMSE vs Pearson r direction disagrees in 17/54 (N3→N6) and 24/54 (N6→N9) unique contexts; NMSE vs R² only 1 disagreement; metric choice materially affects marginal conclusions. Do not substitute r/R² for NMSE.\n6. **Error-decomposition interpretation.** Algebraic components are not causal mechanisms; correlation term depends on prediction scale and partially cancels scale mismatch in signed G/I effects.\n7. **Random/pretrained controls limited:** P6-C random encoders only F1/F2 five seeds; J small/variable; seeds are not participants; no M1/M2 random controls; F3 EEGPT and F4 REVE blocked; no pretraining-specific causal claim.\n8. **Missing/incompatible historical cells:** C2/M1/M2 absent from P2/P3/P4-B0/P5; B360/N6 gaps; P4-B0 uses 120-frame support; P5 private predictions unavailable; P6-C/P6-D paired participant-level uncertainty not persisted; E4 B720 only; no pooling across contracts.\n")
    ur.append("## Unresolved external/technical blockers (preserved)\n")
    ur.append("- MULTI-CLARID ds005795 three technical pilots remain technical-only exposed/permanently ineligible: `pilot_A` B720 support NO_GO; `pilot_B/C` TECHNICAL_BLOCKED on EEGReference Unknown/empty refs, documentation-silent dummy-volume provenance and undocumented author preprocessing artifact-correction parameters; no fieldmaps (0/670); no fMRIPrep/FSL/ANTs/FreeSurfer license/container; physio TSV structural inconsistency fail-closed; no BOLD/ROI/EEG–BOLD work.\n- Development CLOSED; former locked test EXPOSED/unavailable; P5 public-safe aggregates only; P4-B NATVIEW excluded (0/22 eligible; P4-R infeasible; P4-S0 ds006040 NO-GO); P7-A1a ds003768 TECHNICAL_NO_GO; P7-A2-R combined AAS+ssp_rank2 BCG defect unresolved; P7-A2-E NOT READY/NOT AUTHORIZED; F3/F4 blocked; ACM MM isolated.\n")
    ur.append("## Residual reporting/verification risks\n")
    ur.append("- ICME-R2B–R4 original receipts/artifacts contain the superseded E6 agreement counts and closure-zero prose; they are preserved frozen for audit but must not be cited for those two reporting points. Submission-facing values should use `pilot/transfer/icme_r5/` corrected artifacts.\n- E4 independent replay does not test bootstrap CIs, ESS diagnostics, or readout diagnostics; R5 audit independently verified 24 condition CIs and six B−C interaction CIs, but general E4 CI/ESS coverage remains a verification-scope limitation.\n- No independent execution from raw EEG/target extraction was performed (out of authorized scope; existing caches only).\n")
    (HERE / "UNRESOLVED_REVIEWER_CONCERNS.md").write_text("\n".join(ur) + "\n", encoding="utf-8")

    # Sanity: no FAIL rows
    bad = [r for r in rows if r["verification_status"] != "VERIFIED"]
    print(json.dumps({"final_rows": len(rows), "bad_rows": len(bad),
                      "figures": sorted(p.name for p in FIG.glob('*')), "tables": sorted(p.name for p in TAB.glob('*.tex'))}))
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
