"""ICME-R2B-R4 final independent verification of public-safe deliverables.

Checks artifact presence, receipt integrity, public safety, numerical closure,
cross-artifact consistency, figure/table presence, and preserved governance.
Writes ICME_R2B_R4_FINAL_VERIFICATION_RECEIPT.json. Exits nonzero on failure.
"""
from __future__ import annotations

import csv
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]


def load_json(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def load_csv(name):
    with (HERE / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> int:
    t0 = time.time()
    checks = []
    def ck(name, cond, detail=""):
        checks.append({"name": str(name), "passed": bool(cond), "detail": str(detail)})
        if not cond:
            print("FAIL", name, detail)

    required = [
        "MASTER_FROZEN_SPEC.json", "TASK_PROGRESS.json", "CONSOLIDATED_RESULTS.csv",
        "ERROR_DECOMPOSITION.csv", "PARTICIPANT_ROBUSTNESS.csv", "TEMPORAL_BLOCK_RESULTS.csv",
        "READOUT_ROBUSTNESS.csv", "ALLOCATION_EFFICIENCY.csv", "METRIC_AGREEMENT.csv",
        "REVIEWER_CHECKLIST_UPDATED.md", "CLAIM_EVIDENCE_MATRIX.md", "RESOURCE_LEDGER.md",
        "ICME_R2B_R4_E1_VERIFICATION_RECEIPT.json", "ICME_R2B_R4_E2_VERIFICATION_RECEIPT.json",
        "ICME_R2B_R4_E3_VERIFICATION_RECEIPT.json", "ICME_R2B_R4_E4_SYNTHETIC_TEST_REPORT.json",
        "ICME_R2B_R4_E4_QUALIFICATION_RECEIPT.json", "ICME_R2B_R4_E4_EXECUTION_RECEIPT.json",
        "ICME_R2B_R4_E4_INDEPENDENT_REPLAY_RECEIPT.json", "ICME_R2B_R4_E5_VERIFICATION_RECEIPT.json",
        "ICME_R2B_R4_E6_VERIFICATION_RECEIPT.json", "ICME_R2B_R4_E4_FROZEN_CONFIG.json",
        "ICME_R2B_R4_E4_ALLOCATIONS.json", "ICME_R2B_R4_REPAIR_RECORD.md",
    ]
    for name in required:
        ck(f"required_file_{name}", (HERE / name).is_file())
    for stem in ("fig1_allocation_design_schematic", "fig2_allocation_curves",
                 "fig3_absolute_and_interaction_forest", "fig4_pretrained_vs_random_controls",
                 "fig5_temporal_block_comparison", "fig6_error_decomposition_metric_agreement"):
        for ext in ("pdf", "svg"):
            p = HERE / "figures" / f"{stem}.{ext}"
            ck(f"figure_present_{stem}_{ext}", p.is_file() and p.stat().st_size > 500)
        pdf = HERE / "figures" / f"{stem}.pdf"
        if pdf.is_file():
            ck(f"figure_vector_pdf_{stem}", pdf.read_bytes()[:4] == b"%PDF")
        svg = HERE / "figures" / f"{stem}.svg"
        if svg.is_file():
            ck(f"figure_vector_svg_{stem}", b"<svg" in svg.read_text(errors="ignore")[:2000].encode() or "<svg" in svg.read_text(errors="ignore"))
    for stem in ("table_consolidated_sources", "table_primary_interactions", "table_error_decomposition",
                 "table_allocation_efficiency", "table_temporal_block", "table_readout_controls"):
        p = HERE / "tables" / f"{stem}.tex"
        ck(f"table_present_{stem}", p.is_file() and p.stat().st_size > 100 and "\\begin{table}" in p.read_text())

    # Receipts verification counts.
    receipts = {
        "E1": "ICME_R2B_R4_E1_VERIFICATION_RECEIPT.json",
        "E2": "ICME_R2B_R4_E2_VERIFICATION_RECEIPT.json",
        "E3": "ICME_R2B_R4_E3_VERIFICATION_RECEIPT.json",
        "E4_synthetic": "ICME_R2B_R4_E4_SYNTHETIC_TEST_REPORT.json",
        "E4_qual": "ICME_R2B_R4_E4_QUALIFICATION_RECEIPT.json",
        "E5": "ICME_R2B_R4_E5_VERIFICATION_RECEIPT.json",
        "E6": "ICME_R2B_R4_E6_VERIFICATION_RECEIPT.json",
    }
    receipt_checks = {}
    for key, fname in receipts.items():
        if not (HERE / fname).is_file():
            continue
        r = load_json(fname)
        ck(f"receipt_pass_{key}", r.get("verification_passed") is True and int(r.get("failures_total", r.get("failures", 1))) == 0)
        if "checks" in r and isinstance(r["checks"], list):
            ck(f"receipt_check_list_{key}",
               len(r["checks"]) == int(r["checks_total"]) and all(x.get("passed") for x in r["checks"]))
        receipt_checks[key] = int(r.get("checks_total", 0))
    r_e4r = load_json("ICME_R2B_R4_E4_INDEPENDENT_REPLAY_RECEIPT.json")
    ck("E4_replay_pass", r_e4r.get("verification_passed") is True and r_e4r.get("failures_total") == 0 and r_e4r.get("decision") == "E4_INDEPENDENT_REPLAY_PASS")
    ck("E4_replay_max_pred_tol", r_e4r["max_differences"]["held_prediction_abs"] <= 1e-5 and r_e4r["max_differences"]["held_prediction_rel"] <= 1e-5)
    ck("E4_replay_max_curve_tol", r_e4r["max_differences"]["inner_curve_abs"] <= 1e-6)
    ck("E4_replay_max_df_tol", r_e4r["max_differences"]["achieved_df_abs"] <= 1e-8)
    ck("E4_replay_max_public_tol", r_e4r["max_differences"]["public_summary_mean_abs"] <= 1e-10)
    r_e4x = load_json("ICME_R2B_R4_E4_EXECUTION_RECEIPT.json")
    ck("E4_execution_complete_counts", r_e4x["counts"]["outer_fit_states"] == 576 and r_e4x["counts"]["arm_configurations"] == 1152 and r_e4x["counts"]["held_scan_predictions_scored"] == 4320)

    # E4 manifest/config integrity.
    cfg = load_json("ICME_R2B_R4_E4_FROZEN_CONFIG.json")
    import hashlib
    def sha(p):
        h = hashlib.sha256()
        with p.open("rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        return h.hexdigest()
    ck("E4_manifest_hash_matches_config", sha(HERE / "ICME_R2B_R4_E4_ALLOCATIONS.json") == cfg["bindings"]["e4_public_manifest_sha256"])
    for name, expected in cfg["bindings"]["implementation_sha256"].items():
        ck(f"E4_implementation_hash_{name}", sha(HERE / name) == expected)
    man = load_json("ICME_R2B_R4_E4_ALLOCATIONS.json")
    ck("E4_manifest_144_entries", len(man["allocations"]) == 144)
    ck("E4_manifest_all_720", all(int(e["total_frames"]) == 720 for e in man["allocations"]))
    ck("E4_manifest_A_B_shared_slots", all(
        next(e for e in man["allocations"] if e["condition"] == "A" and e["universe"] == u and e["draw"] == d)["sorted_slots"] ==
        next(e for e in man["allocations"] if e["condition"] == "B" and e["universe"] == u and e["draw"] == d)["sorted_slots"]
        for u in range(4) for d in range(12)))
    ck("E4_manifest_B_C_9_blocks_each", all(
        sum(len(seg["blocks"]) for seg in next(e for e in man["allocations"] if e["condition"] == c and e["universe"] == u and e["draw"] == d)["slot_blocks"]) == 9
        for c in ("B", "C") for u in range(4) for d in range(12)))
    # All B blocks histories disjoint per frozen geometry.
    def hist_gap(prev_start, prev_len, next_start):
        return (next_start - (prev_start + prev_len - 1)) * 420 >= 3200
    ok_hist = True
    for e in man["allocations"]:
        if e["condition"] == "B":
            for seg in e["slot_blocks"]:
                bs = sorted(seg["blocks"], key=lambda b: b["start"])
                for a, b in zip(bs, bs[1:]):
                    if not hist_gap(a["start"], a["length"], b["start"]):
                        ok_hist = False
    ck("E4_manifest_B_histories_disjoint", ok_hist)

    # E1 checks
    e1 = load_csv("CONSOLIDATED_RESULTS.csv")
    r1 = load_json("ICME_R2B_R4_E1_VERIFICATION_RECEIPT.json")
    ck("E1_rows_match_receipt", len(e1) == r1["counts"]["total_csv_rows"])
    ck("E1_missing_cells_explicit", sum(1 for r in e1 if r["record_type"] == "missing_cell") >= 8)
    ck("E1_sources_cover_P2_to_P6", all(s in {r["source_stage"] for r in e1} for s in ("P2", "P3", "P4-B0", "P5-B1", "P6-B1", "P6-C", "P6-D")))
    p6b1_pub = json.loads((WT / "pilot/transfer/p6/p6b1/P6B1_SCIENTIFIC_RESULTS.json").read_text())
    p6_rows = [r for r in e1 if r["source_stage"] == "P6-B1" and r["record_type"] == "condition"]
    ck("E1_P6B1_condition_count_432", len(p6_rows) == 432)
    # spot-check 12 P6B1 conditions against published mean
    ok_spot = True
    for r in p6_rows[:12]:
        key = r["notes"].split("condition key ")[1].split(";")[0]
        pub = p6b1_pub["condition_summaries"][key]["condition_nmse_mean"]
        if abs(float(r["nmse_mean"]) - float(pub)) > 1e-10:
            ok_spot = False
    ck("E1_P6B1_spot_check_values", ok_spot)
    # E2 checks
    e2 = load_csv("ERROR_DECOMPOSITION.csv")
    r2 = load_json("ICME_R2B_R4_E2_VERIFICATION_RECEIPT.json")
    ck("E2_closure_tol", r2["decomposition"]["closure_scan_roi_max_abs"] <= 1e-8)
    ck("E2_rows_match_receipt", len(e2) == r2["counts"]["condition_rows"] + r2["counts"]["effect_rows"])
    num_cols2 = [c for c in e2[0].keys() if c not in ("record_type", "source_stage", "contract_id", "representation", "representation_group", "variant", "arm", "effect_type", "effect_name", "reference", "notes")]
    bad2 = 0
    for r in e2:
        for c in num_cols2:
            try:
                if r[c] not in ("", None) and not math.isfinite(float(r[c])):
                    bad2 += 1
            except Exception:
                bad2 += 1
    ck("E2_csv_numeric_finite", bad2 == 0, f"bad={bad2}")
    # E3 checks
    e3 = load_csv("PARTICIPANT_ROBUSTNESS.csv")
    r3 = load_json("ICME_R2B_R4_E3_VERIFICATION_RECEIPT.json")
    ck("E3_rows_match_receipt", len(e3) == r3["counts"]["effect_rows"])
    ck("E3_bootstrap_frozen", all(r["bootstrap_seed"] == "20261222" and r["bootstrap_resamples"] == "10000" for r in e3))
    ck("E3_signflip_reproduced_count", r3["counts"]["signflip_effects_reproduced"] == 14)  # 10 P6B1 + 4 P5 configs
    ck("E3_Holm_10", r3["counts"]["P6B1_Holm_primary_contrasts_reproduced"] == 10)
    # E4 public result checks
    e4 = load_csv("TEMPORAL_BLOCK_RESULTS.csv")
    e4j = load_json("ICME_R2B_R4_E4_RESULTS.json")
    ck("E4_public_csv_condition_rows", sum(1 for r in e4 if r["row_type"] == "condition") == 3 * 4 * 2 * 7)
    ck("E4_public_csv_gain_rows", sum(1 for r in e4 if r["row_type"] == "gain") == 3 * 4 * 2 * 7)
    ck("E4_public_csv_interaction_rows", sum(1 for r in e4 if r["row_type"] == "interaction_vs_C1") == 3 * 3 * 2 * 7)
    ck("E4_public_json_status", e4j["status"] == "E4_PRODUCTION_COMPLETE_PENDING_INDEPENDENT_REPLAY")
    ck("E4_public_no_history_overlap", e4j["temporal_diagnostics"]["history_overlap_count_all_conditions"] == 0)
    ok_a = True
    for var in ("C1_ordered", "C2_ordered", "F1_ordered", "F2_ordered"):
        for arm in ("A", "C"):
            a_val = float(e4j["condition_summaries"][f"A|{var}|{arm}"]["common_reference_nmse"]["mean"])
            b_val = float(p6b1_pub["condition_summaries"][f"primary|{var}|{arm}|None|B720|N3"]["condition_nmse_mean"])
            if abs(a_val - b_val) > 1e-10:
                ok_a = False
    ck("E4_condition_A_matches_published_P6B1_B720_N3", ok_a)
    # E5 checks
    e5 = load_csv("READOUT_ROBUSTNESS.csv")
    r5 = load_json("ICME_R2B_R4_E5_VERIFICATION_RECEIPT.json")
    ck("E5_rows_match_receipt", len(e5) == r5["counts"]["rows"])
    item_types = {r["item_type"] for r in e5}
    for t in ("primary_regularization_condition", "matched_pca_interaction", "pooling_control_condition",
              "montage_bridge_condition", "effective_rank_geometry", "alpha_df_boundary_overall",
              "random_control_separation", "E4_arm_agreement", "E4_readout_diagnostic"):
        ck(f"E5_item_type_{t}", t in item_types)
    p6d_pub = json.loads((WT / "pilot/transfer/p6/p6d/P6DA_GEOMETRY_RESULTS.json").read_text())
    expected_geom_rows = sum(len(v["by_budget_N"]) for v in p6d_pub["fit_geometry"]["representations"].values())
    ck("E5_effective_rank_present",
       sum(1 for r in e5 if r["item_type"] == "effective_rank_geometry") == expected_geom_rows
       and len({r["variant"] for r in e5 if r["item_type"] == "effective_rank_geometry"}) == 16,
       f"expected={expected_geom_rows}")
    ck("E5_alpha_boundary_present", any(r["alpha_upper_boundary_1e5_rate"] not in ("", None) for r in e5 if r["item_type"] == "alpha_df_boundary_overall"))
    # E6 checks
    e6 = load_csv("ALLOCATION_EFFICIENCY.csv")
    r6 = load_json("ICME_R2B_R4_E6_VERIFICATION_RECEIPT.json")
    ck("E6_rows_match_receipt", len(e6) == r6["counts"]["rows"])
    ck("E6_complete_grids", sum(1 for r in e6 if r["source_stage"] == "P6-B1") == 432 and sum(1 for r in e6 if r["source_stage"] == "P6-C") == 96 and sum(1 for r in e6 if r["source_stage"] == "P6-D") == 28)
    prim = [r for r in e6 if r["source_stage"] == "P6-B1" and r["group"] == "primary"]
    ck("E6_primary_marginals_complete", all(r["marginal_N3_to_N6_nmse"] not in ("", None) and r["marginal_N6_to_N9_nmse"] not in ("", None) and r["marginal_B360_to_B720_nmse"] not in ("", None) and r["marginal_B720_to_B1440_nmse"] not in ("", None) for r in prim))
    ma = load_csv("METRIC_AGREEMENT.csv")
    ck("MA_E2_rows_present", any(r["analysis_task"] == "E2" for r in ma))
    ck("MA_E6_rows_present", any(r["analysis_task"] == "E6" for r in ma))
    # E7 report content checks
    for fname, terms in (
        ("REVIEWER_CHECKLIST_UPDATED.md", ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "UNCHANGED BLOCKER", "12 discovery participants"]),
        ("CLAIM_EVIDENCE_MATRIX.md", ["Claim", "Evidence", "Limitations", "NO external validation result", "causal"]),
        ("RESOURCE_LEDGER.md", ["CPU", "GPU", "Incremental private storage", "Failed", "64"]),
        ("ICME_R2B_R4_REPAIR_RECORD.md", ["Attempt", "17184cc7"]),
    ):
        txt = (HERE / fname).read_text()
        ck(f"report_content_{fname}", all(t in txt for t in terms))
    # Public-safety scan of all public files.
    forbidden = ["/pan" + "fs/", ".wo" + "rk/runs", "/data/" + "neurogroup", "BEGIN " + "PRIVATE KEY"]
    import re
    id_patterns = [re.compile(r"\bsub\d{2}-scan\d{2}\b"), re.compile(r"\bsub\d{2}\b")]
    forbidden_hits = []
    disallowed_ext = []
    allowed_ext = {".py", ".json", ".csv", ".md", ".pdf", ".svg", ".tex"}
    for dp, _, fn in os.walk(HERE):
        for n in fn:
            p = Path(dp) / n
            if p.suffix.lower() not in allowed_ext:
                disallowed_ext.append(str(p.relative_to(HERE)))
            if p.suffix.lower() in (".py", ".json", ".csv", ".md", ".tex"):
                txt = p.read_text(errors="ignore")
                for f in forbidden:
                    if f in txt:
                        forbidden_hits.append((str(p.relative_to(HERE)), f))
                for rx in id_patterns:
                    if rx.search(txt):
                        forbidden_hits.append((str(p.relative_to(HERE)), rx.pattern))
    ck("public_no_private_paths_ids", len(forbidden_hits) == 0, str(forbidden_hits[:5]))
    ck("public_only_safe_extensions", len(disallowed_ext) == 0, str(disallowed_ext[:5]))
    # TASK_PROGRESS complete check
    prog = load_json("TASK_PROGRESS.json")
    ck("task_progress_E1_E6_verified", all(prog["tasks"][t].get("verified") is True for t in ("E1", "E2", "E3", "E4", "E5", "E6")))
    ck("task_progress_E7_complete_or_verified", str(prog["tasks"]["E7"].get("status", "")).startswith("complete"))
    ck("task_progress_E4_all_steps", all(prog["tasks"]["E4"]["steps"].values()))
    # Governance docs updated.
    for rel in ("CURRENT_STAGE.md", "MEMORY.md", "PROJECT_SCOPE.md", "docs/EVIDENCE_REGISTRY.md",
                "docs/RESEARCH_HISTORY.md", "docs/SCRIPT_REGISTRY.md", "pilot/transfer/TRANSFER_PROGRESS.md"):
        txt = (WT / rel).read_text()
        ck(f"governance_updated_{rel}", "ICME-R2B-R4" in txt)

    failures = sum(1 for x in checks if not x["passed"])
    cpu_s = float(time.process_time())
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    receipt = {
        "schema": "icme-r2b-r4-final-verification-receipt-v1",
        "stage": "ICME-R2B-R4",
        "decision": "ICME_R2B_R4_COMPLETE_INDEPENDENTLY_VERIFIED" if failures == 0 else "ICME_R2B_R4_VERIFICATION_FAIL",
        "verification_passed": failures == 0,
        "checks_total": len(checks), "failures_total": failures,
        "receipt_check_counts": receipt_checks,
        "counts": {
            "csv_rows": {"E1": len(e1), "E2": len(e2), "E3": len(e3), "E4": len(e4), "E5": len(e5), "E6": len(e6), "METRIC_AGREEMENT": len(ma)},
            "figures_pdf_svg": 12,
            "tables_tex": 6,
        },
        "resource_accounting_verifier": {
            "wall_seconds": float(time.time() - t0),
            "process_cpu_seconds": cpu_s,
            "max_rss_kb": rss,
        },
        "preserved_blockers": [
            "development CLOSED", "former locked test EXPOSED/unavailable; P5 public-safe aggregates only",
            "ICME-R2A MULTI-CLARID pilots technical-only technical_pilot_A NO_GO support_B720; pilots B/C TECHNICAL_BLOCKED provenance; no fieldmaps/fMRIPrep/license; physio TSV inconsistency",
            "NATVIEW excluded; ds003768 TECHNICAL_NO_GO; ds006040 NO-GO; P7-A2-R BCG defect; P7-A2-E not authorized; F3/F4 blocked; ACM MM isolated",
        ],
        "checks": checks,
    }
    (HERE / "ICME_R2B_R4_FINAL_VERIFICATION_RECEIPT.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"decision": receipt["decision"], "checks_total": len(checks), "failures_total": failures}))
    for x in checks:
        if not x["passed"]:
            print("FAIL", x["name"], x["detail"])
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
