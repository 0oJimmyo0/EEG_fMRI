"""ICME-R5 Task 1: independent audit/recompute of E6 metric agreement and E2 closure reporting.

Reads only committed public artifacts (P6-B1 scientific results, icme_internal E6/E2
outputs/receipts). Recomputes unique representation x arm x budget marginal metric
agreement from original condition means; writes METRIC_AGREEMENT_CORRECTED.csv and
task1_findings.json. No production analytical routine is imported.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
OLD = WT / "pilot/transfer/icme_internal"

FIELDS = [
    "row_type", "scope", "representation", "variant", "arm", "budget", "transition", "n1", "n2",
    "nmse_n1", "nmse_n2", "pearson_r_n1", "pearson_r_n2", "r2_n1", "r2_n2",
    "benefit_nmse", "benefit_pearson_r", "benefit_r2", "sign_nmse", "sign_pearson_r", "sign_r2",
    "abs_benefit_nmse", "abs_benefit_pearson_r", "abs_benefit_r2",
    "tie_nmse", "tie_pearson_r", "tie_r2",
    "pairwise_nmse_vs_r2", "pairwise_nmse_vs_r", "pairwise_r_vs_r2",
    "three_way_all_agree", "three_way_mixed", "three_way_any_tie",
    "disagreement_nmse_vs_r2", "disagreement_nmse_vs_r", "disagreement_r_vs_r2",
    "n_contexts", "agree_nmse_r2", "disagree_nmse_r2", "tie_nmse_r2",
    "agree_nmse_r", "disagree_nmse_r", "tie_nmse_r",
    "agree_r_r2", "disagree_r_r2", "tie_r_r2",
    "all_three_agree_count", "mixed_three_count", "any_tie_count",
    "mean_abs_benefit_nmse", "mean_abs_benefit_pearson_r", "mean_abs_benefit_r2",
    "min_abs_benefit_nmse", "median_abs_benefit_nmse", "max_abs_benefit_nmse",
    "source_artifact", "notes",
]


def sign(x: float) -> int:
    if x > 0:
        return 1
    if x < 0:
        return -1
    return 0


def pair(sa: int, sb: int):
    if sa == 0 or sb == 0:
        return "tie", None, False
    if sa == sb:
        return "agree", True, False
    return "disagree", False, True


def main() -> int:
    p6 = json.loads((WT / "pilot/transfer/p6/p6b1/P6B1_SCIENTIFIC_RESULTS.json").read_text())
    cs = p6["condition_summaries"]
    variants = ["C1_ordered", "C2_ordered", "F1_ordered", "F2_ordered", "M1_ordered", "M2_native"]
    arms = ["A", "C", "H"]
    budgets = [360, 720, 1440]
    transitions = [("N3_to_N6", 3, 6), ("N6_to_N9", 6, 9)]

    def metric(var, arm, budget, n, key):
        return float(cs[f"primary|{var}|{arm}|None|B{budget}|N{n}"]["metric_means"][key])

    context_rows = []
    for var in variants:
        for arm in arms:
            for budget in budgets:
                for tname, n1, n2 in transitions:
                    mn1, mn2 = metric(var, arm, budget, n1, "common_reference_nmse"), metric(var, arm, budget, n2, "common_reference_nmse")
                    rn1, rn2 = metric(var, arm, budget, n1, "pearson_r"), metric(var, arm, budget, n2, "pearson_r")
                    qn1, qn2 = metric(var, arm, budget, n1, "r2_eval"), metric(var, arm, budget, n2, "r2_eval")
                    # benefit orientation: lower NMSE better; higher r/R2 better
                    bn = mn1 - mn2
                    br = rn2 - rn1
                    bq = qn2 - qn1
                    sn, sr, sq = sign(bn), sign(br), sign(bq)
                    p_nq, agree_nq, dis_nq = pair(sn, sq)
                    p_nr, agree_nr, dis_nr = pair(sn, sr)
                    p_rq, agree_rq, dis_rq = pair(sr, sq)
                    tie_any = (sn == 0 or sr == 0 or sq == 0)
                    all3 = (sn != 0 and sr != 0 and sq != 0 and sn == sr == sq)
                    mixed3 = (not tie_any) and (not all3)
                    context_rows.append({
                        "row_type": "context", "scope": "all_primary_arms" if True else "",
                        "representation": var.split("_")[0], "variant": var, "arm": arm,
                        "budget": budget, "transition": tname, "n1": n1, "n2": n2,
                        "nmse_n1": mn1, "nmse_n2": mn2, "pearson_r_n1": rn1, "pearson_r_n2": rn2,
                        "r2_n1": qn1, "r2_n2": qn2,
                        "benefit_nmse": bn, "benefit_pearson_r": br, "benefit_r2": bq,
                        "sign_nmse": sn, "sign_pearson_r": sr, "sign_r2": sq,
                        "abs_benefit_nmse": abs(bn), "abs_benefit_pearson_r": abs(br), "abs_benefit_r2": abs(bq),
                        "tie_nmse": sn == 0, "tie_pearson_r": sr == 0, "tie_r2": sq == 0,
                        "pairwise_nmse_vs_r2": p_nq, "pairwise_nmse_vs_r": p_nr, "pairwise_r_vs_r2": p_rq,
                        "three_way_all_agree": all3, "three_way_mixed": mixed3, "three_way_any_tie": tie_any,
                        "disagreement_nmse_vs_r2": dis_nq, "disagreement_nmse_vs_r": dis_nr,
                        "disagreement_r_vs_r2": dis_rq,
                        "source_artifact": "pilot/transfer/p6/p6b1/P6B1_SCIENTIFIC_RESULTS.json condition_summaries primary",
                        "notes": "benefit_nmse=NMSE(n1)-NMSE(n2); benefit_r/R2=metric(n2)-metric(n1); unique context",
                    })
    # Summary helper per scope/transition computed from context rows.
    summary_rows = []
    def summ(scope, arm_filter, tname):
        rows = [r for r in context_rows if r["transition"] == tname and (arm_filter is None or r["arm"] in arm_filter)]
        n = len(rows)
        def count(field, val):
            return sum(1 for r in rows if r[field] == val)
        summary_rows.append({
            "row_type": "summary", "scope": scope, "transition": tname, "n_contexts": n,
            "tie_nmse": sum(int(r["tie_nmse"]) for r in rows),
            "tie_pearson_r": sum(int(r["tie_pearson_r"]) for r in rows),
            "tie_r2": sum(int(r["tie_r2"]) for r in rows),
            "agree_nmse_r2": count("pairwise_nmse_vs_r2", "agree"),
            "disagree_nmse_r2": count("pairwise_nmse_vs_r2", "disagree"),
            "tie_nmse_r2": count("pairwise_nmse_vs_r2", "tie"),
            "agree_nmse_r": count("pairwise_nmse_vs_r", "agree"),
            "disagree_nmse_r": count("pairwise_nmse_vs_r", "disagree"),
            "tie_nmse_r": count("pairwise_nmse_vs_r", "tie"),
            "agree_r_r2": count("pairwise_r_vs_r2", "agree"),
            "disagree_r_r2": count("pairwise_r_vs_r2", "disagree"),
            "tie_r_r2": count("pairwise_r_vs_r2", "tie"),
            "all_three_agree_count": sum(1 for r in rows if r["three_way_all_agree"]),
            "mixed_three_count": sum(1 for r in rows if r["three_way_mixed"]),
            "any_tie_count": sum(1 for r in rows if r["three_way_any_tie"]),
            "mean_abs_benefit_nmse": sum(r["abs_benefit_nmse"] for r in rows) / n if n else None,
            "mean_abs_benefit_pearson_r": sum(r["abs_benefit_pearson_r"] for r in rows) / n if n else None,
            "mean_abs_benefit_r2": sum(r["abs_benefit_r2"] for r in rows) / n if n else None,
            "min_abs_benefit_nmse": min((r["abs_benefit_nmse"] for r in rows), default=None),
            "median_abs_benefit_nmse": sorted(r["abs_benefit_nmse"] for r in rows)[n // 2] if n and n % 2 else (
                (sorted(r["abs_benefit_nmse"] for r in rows)[n // 2 - 1] + sorted(r["abs_benefit_nmse"] for r in rows)[n // 2]) / 2 if n else None),
            "max_abs_benefit_nmse": max((r["abs_benefit_nmse"] for r in rows), default=None),
            "source_artifact": "computed from P6B1_SCIENTIFIC_RESULTS.json condition_summaries",
            "notes": "pairwise agreement computed separately; unique representation x arm x budget contexts (no repeated N-row duplication)",
        })
    for tname, _, _ in transitions:
        summ("all_primary_arms_A_C_H", None, tname)
        summ("arm_A_only", ["A"], tname)
    rows = context_rows + summary_rows
    with (HERE / "METRIC_AGREEMENT_CORRECTED.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in FIELDS})

    # Verification of prompt expected counts (computed counts checked, not hardcoded outputs).
    def get_summary(scope, transition):
        return next(r for r in summary_rows if r["scope"] == scope and r["transition"] == transition)
    checks = []
    def ck(name, cond, detail=""):
        checks.append({"name": name, "passed": bool(cond), "detail": str(detail)})
    s_all_36 = get_summary("all_primary_arms_A_C_H", "N3_to_N6")
    s_all_69 = get_summary("all_primary_arms_A_C_H", "N6_to_N9")
    s_a_36 = get_summary("arm_A_only", "N3_to_N6")
    s_a_69 = get_summary("arm_A_only", "N6_to_N9")
    ck("contexts_all_54_each_transition", s_all_36["n_contexts"] == 54 and s_all_69["n_contexts"] == 54)
    ck("contexts_armA_18_each_transition", s_a_36["n_contexts"] == 18 and s_a_69["n_contexts"] == 18)
    ck("all_N3N6_NMSE_R2_53_of_54", s_all_36["agree_nmse_r2"] == 53 and s_all_36["disagree_nmse_r2"] == 1 and s_all_36["tie_nmse_r2"] == 0,
       f"got {s_all_36['agree_nmse_r2']}/{s_all_36['n_contexts']}")
    ck("all_N3N6_NMSE_r_37_of_54", s_all_36["agree_nmse_r"] == 37 and s_all_36["disagree_nmse_r"] == 17 and s_all_36["tie_nmse_r"] == 0,
       f"got {s_all_36['agree_nmse_r']}/{s_all_36['n_contexts']}")
    ck("all_N6N9_NMSE_R2_54_of_54", s_all_69["agree_nmse_r2"] == 54 and s_all_69["disagree_nmse_r2"] == 0,
       f"got {s_all_69['agree_nmse_r2']}/{s_all_69['n_contexts']}")
    ck("all_N6N9_NMSE_r_30_of_54", s_all_69["agree_nmse_r"] == 30 and s_all_69["disagree_nmse_r"] == 24,
       f"got {s_all_69['agree_nmse_r']}/{s_all_69['n_contexts']}")
    ck("armA_both_NMSE_R2_18_of_18", s_a_36["agree_nmse_r2"] == 18 and s_a_69["agree_nmse_r2"] == 18)
    ck("armA_both_NMSE_r_12_of_18", s_a_36["agree_nmse_r"] == 12 and s_a_69["agree_nmse_r"] == 12)
    ck("no_exact_ties_all_contexts", all(not r["three_way_any_tie"] for r in context_rows))
    # E2 closure trace
    r2 = json.loads((OLD / "ICME_R2B_R4_E2_VERIFICATION_RECEIPT.json").read_text())
    closure_scan_roi = r2["decomposition"]["closure_scan_roi_max_abs"]
    closure_rel = r2["decomposition"]["closure_scan_roi_max_rel"]
    e2_rows = list(csv.DictReader((OLD / "ERROR_DECOMPOSITION.csv").open()))
    csv_closure_vals = [abs(float(r["component_closure_abs"])) for r in e2_rows if r["component_closure_abs"] not in ("", None)]
    csv_closure_max = max(csv_closure_vals) if csv_closure_vals else None
    # Search all public text artifacts for wrong zero-closure claims
    claim_hits = []
    old_public = OLD
    for p in sorted(old_public.glob("*")):
        if p.is_file() and p.suffix in (".md", ".json", ".csv"):
            txt = p.read_text(errors="ignore")
            for needle in ("scan/ROI closure max abs 0", "scan/ROI closure 0.0", "E2 closure 0", "closure max abs 0"):
                if needle in txt:
                    claim_hits.append({"file": p.name, "needle": needle})
    # also governance docs
    for rel in ("CURRENT_STAGE.md", "MEMORY.md", "PROJECT_SCOPE.md", "docs/EVIDENCE_REGISTRY.md", "docs/RESEARCH_HISTORY.md"):
        txt = (WT / rel).read_text(errors="ignore")
        for needle in ("closure max abs 0", "closure 0", "closure 0.0"):
            if needle in txt:
                claim_hits.append({"file": rel, "needle": needle})
    findings = {
        "schema": "icme-r5-task1-findings-v1",
        "task": "Task 1 — Correct reporting discrepancies",
        "metric_agreement": {
            "issue_A": "E6 implementation combined simultaneous three-way agreement (NMSE, r, R2) while some reporting described only NMSE-versus-R2 agreement; marginal comparisons were duplicated across N3/N6/N9 condition rows.",
            "recomputation_source": "P6B1_SCIENTIFIC_RESULTS.json condition_summaries metric_means (primary ordered 19ch; unique representation x arm x budget contexts)",
            "orientation": "NMSE benefit = NMSE(n1)-NMSE(n2); Pearson r/R2 benefit = metric(n2)-metric(n1); positive means improvement at n2",
            "all_primary_arms_summary": {"N3_to_N6": s_all_36, "N6_to_N9": s_all_69},
            "arm_A_summary": {"N3_to_N6": s_a_36, "N6_to_N9": s_a_69},
            "disagreements_NMSE_vs_R2": [
                {"variant": r["variant"], "arm": r["arm"], "budget": r["budget"], "transition": r["transition"],
                 "benefit_nmse": r["benefit_nmse"], "benefit_r2": r["benefit_r2"], "benefit_pearson_r": r["benefit_pearson_r"]}
                for r in context_rows if r["disagreement_nmse_vs_r2"]
            ],
            "disagreements_NMSE_vs_pearson_r_count": sum(1 for r in context_rows if r["disagreement_nmse_vs_r"]),
            "severity": "moderate_reporting_and_aggregation_defect (derived agreement counts; underlying condition means/marginals unchanged)",
        },
        "closure": {
            "issue_B": "E2 verification receipt reports closure_scan_roi_max_abs=5.329070518200751e-15; some summaries/claim text reported closure 0.0",
            "receipt_closure_scan_roi_max_abs": closure_scan_roi,
            "receipt_closure_scan_roi_max_rel": closure_rel,
            "receipt_closure_tolerance": r2["decomposition"]["closure_tolerance"],
            "receipt_closure_values_checked": r2["decomposition"]["closure_scan_roi_values_checked"],
            "ERROR_DECOMPOSITION_csv_aggregated_component_closure_max_abs": csv_closure_max,
            "wrong_zero_claim_hits": claim_hits,
            "severity": "minor_reporting_precision_error (within tolerance 1e-8; no scientific result change; original receipt preserved)",
        },
        "checks_total": len(checks),
        "failures_total": sum(1 for c in checks if not c["passed"]),
        "verification_passed": all(c["passed"] for c in checks),
        "checks": checks,
    }
    (HERE / "task1_findings.json").write_text(json.dumps(findings, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"checks_total": len(checks), "failures_total": findings["failures_total"],
                      "all_N3N6": [s_all_36["agree_nmse_r2"], s_all_36["agree_nmse_r"]],
                      "all_N6N9": [s_all_69["agree_nmse_r2"], s_all_69["agree_nmse_r"]],
                      "armA": [s_a_36["agree_nmse_r2"], s_a_36["agree_nmse_r"], s_a_69["agree_nmse_r2"], s_a_69["agree_nmse_r"]],
                      "closure_scan_roi": closure_scan_roi, "wrong_claims": len(claim_hits)}))
    return 0 if findings["verification_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
