#!/usr/bin/env python3
"""Independent verifier for the P6-B0-A approved versioned protocol amendment.

Public-safe synthetic/planning verification only. Independently checks:
- P6-B0 and P6-B0-R byte preservation (git diff + pinned hashes)
- required amended deliverables and schema completeness
- unchanged allocation manifest reuse and preserved primary methodology sections
- A1 decision-rule exact boundary cases with an independent oracle and no p/FWER gate
- A2 calibration intervention removal entirely (no 52-frame substitute) and P6-D recalc
- A3 bridge-inclusive counts and full P6-B1/C/D storage reconciliation
- frozen smoke-gate extraction/readout requirements and exact numeric tolerances
- role/exposure guards, claim boundaries, cross-document consistency, public safety
- fresh execution of the production synthetic test suite
Writes a public-safe receipt with decision READY_FOR_P6_B1_AUTHORIZATION or NOT_READY.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
P6B0 = REPO / "pilot/transfer/p6/p6b0"
P6B0R = REPO / "pilot/transfer/p6/p6b0-review"
RECEIPT = HERE / "P6B0A_VERIFICATION_RECEIPT.json"
CFG_PATH = HERE / "P6B0A_FROZEN_CONFIG.json"
LEDGER_PATH = HERE / "P6B0A_RESOURCE_LEDGER.json"
DECISION_OK = "READY_FOR_P6_B1_AUTHORIZATION"
DECISION_BAD = "NOT_READY"
BASE_COMMIT = "a0300e5e0d12ad8361e6fadbc20fecd522948782"
BASE_CFG_SHA = "3ef118584accb3e46152afc2d6a12351edb150bb0a41ce3a47529c476f3bab92"
BASE_MANIFEST_SHA = "692ff8d12b58274d1e4c2ac905ab1c0bd8f951e79edae36676e0f6f7ae44215b"
BASE_RECEIPT_SHA = "0431d133569fa71966cd28fdade71678349513aaa0f541d5412d830e8c4ade1f"
REQUIRED = [
    "P6B0A_FROZEN_CONFIG.json",
    "P6B0A_STATISTICAL_ANALYSIS_PLAN.md",
    "P6B0A_RESEARCH_PLAN.md",
    "P6B0A_MECHANISTIC_ANALYSIS_PLAN.md",
    "P6B0A_RESOURCE_LEDGER.json",
    "P6B0A_RESOURCE_LEDGER.md",
    "P6B0A_P6B1_EXECUTION_PROPOSAL.md",
    "P6B0A_AMENDMENT_RECORD.md",
    "P6B0A_VERIFICATION_REPORT.md",
    "P6B0A_VERIFICATION_RECEIPT.json",
]
EXTRA = [
    "p6b0a_reference.py",
    "test_p6b0a.py",
    "p6b0a_independent_verify.py",
]

checks = 0
failures: list[str] = []
categories: dict[str, int] = {}


def check(cond: bool, label: str, cat: str = "general") -> None:
    global checks
    checks += 1
    categories[cat] = categories.get(cat, 0) + 1
    if not cond:
        failures.append(label)


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_text(name: str) -> str:
    p = HERE / name
    return p.read_text(encoding="utf-8", errors="replace") if p.is_file() else ""


def independent_resource_arithmetic() -> dict[str, int]:
    ordered = {"C1": 380, "C2": 1140, "F1": 800, "F2": 800, "M1": 1536, "M2": 256}
    glob = {"C1": 95, "C2": 285, "F1": 200, "F2": 200, "M1": 768}
    bridge = {"C1": 520, "C2": 1924, "F1": 800, "F2": 800}
    budgets = (1440, 720, 360)
    primary_budgets = (1440, 720)
    folds, draws, scans, frames, rois, b4, b8, meta = 4, 12, 15, 501, 64, 4, 8, 12000
    alloc = folds * draws * len(budgets) * 3
    prim, glob_n, pca = alloc * 6, alloc * 5, alloc * 6 * 2
    base_outer = prim * 3 + glob_n * 2 + pca
    base_inner = prim * 3 + glob_n * 3 + pca * 3
    base_solves = prim * 40 + prim + prim + pca * 40 + glob_n * 40 + glob_n
    bcell = alloc * 4
    bridge_outer = bcell * 2
    bridge_inner = bcell * 3
    bridge_solves = bcell * 40 + bcell

    def art(d: int, B: int, K: int | None = None) -> int:
        if K is None:
            elems = 2 * d + d * 64 + 64 + min(B, d)
        else:
            elems = 2 * d + d * K + K * 64 + 64 + min(B, K)
        return elems * b8 + meta

    cache19 = (sum(ordered.values()) + sum(glob.values())) * frames * b4 * scans
    cache26 = sum(bridge.values()) * frames * b4 * scans
    cache = cache19 + cache26
    pred_cond = scans * frames * rois * b4
    cond_base = 6 * 3 * 3 * 12 * 3 + 5 * 3 * 3 * 12 * 2 + 2 * 6 * 3 * 3 * 12
    cond_bridge = 4 * 3 * 3 * 12 * 2
    base_pred = cond_base * pred_cond
    bridge_pred = cond_bridge * pred_cond
    cpb = folds * draws * 3
    base_fit = (
        sum(art(d, B) for B in budgets for d in ordered.values()) * cpb * 3
        + sum(art(d, B) for B in budgets for d in glob.values()) * cpb * 2
        + sum(art(d, B, K) for B in budgets for d in ordered.values() for K in (64, 128)) * cpb
    )
    bridge_fit = sum(art(d, B) for B in budgets for d in bridge.values()) * cpb * 2
    raw = cache + base_pred + bridge_pred + base_fit + bridge_fit
    p6c_plan_fit = 1737216000
    p6c_fit = 1920 * (art(800, 1440) + art(800, 720))
    p6c_cache = 1000 * frames * b4 * scans * 10
    p6c_pred = 960 * pred_cond
    p6c_raw_plan = p6c_cache + p6c_pred + p6c_plan_fit
    p6c_raw = p6c_cache + p6c_pred + p6c_fit
    trans_fit = sum(art(d, B) for B in primary_budgets for d in ordered.values()) * 96
    trans_pred = 288 * pred_cond
    ubm_cache = 1536 * frames * b4 * scans
    ubm_pred = 48 * pred_cond
    ubm_fit = 96 * (art(1536, 1440) + art(1536, 720))
    p6d_raw = trans_pred + trans_fit + ubm_cache + ubm_pred + ubm_fit
    p6d_p6b0style = trans_pred + 1152 * 462256 + ubm_cache + ubm_pred + 192 * (1536 * 64 * 8 + 2 * 1536 * 8 + 30000)
    removed = 18862080 + 554065920 + 532518912
    return {
        "base_outer": base_outer, "base_inner": base_inner, "base_solves": base_solves,
        "bridge_outer": bridge_outer, "bridge_inner": bridge_inner, "bridge_solves": bridge_solves,
        "total_outer": base_outer + bridge_outer, "total_inner": base_inner + bridge_inner, "total_solves": base_solves + bridge_solves,
        "cache19": cache19, "cache26": cache26, "cache": cache, "pred_cond": pred_cond,
        "cond_base": cond_base, "cond_bridge": cond_bridge,
        "base_pred": base_pred, "bridge_pred": bridge_pred, "base_fit": base_fit, "bridge_fit": bridge_fit,
        "raw": raw, "headroom": 40000000000 - raw,
        "bridge_correction": bridge_fit - 1597556736, "base_refinement": base_fit - 8167875840,
        "net_discrepancy": raw - 20054369376,
        "p6c_fit": p6c_fit, "p6c_plan_fit": p6c_plan_fit, "p6c_cache": p6c_cache, "p6c_pred": p6c_pred,
        "p6c_raw": p6c_raw, "p6c_raw_plan": p6c_raw_plan, "p6c_label_disc": 3840 * 462256 - p6c_plan_fit,
        "trans_fit": trans_fit, "trans_pred": trans_pred, "ubm_cache": ubm_cache, "ubm_pred": ubm_pred,
        "ubm_fit": ubm_fit, "p6d_raw": p6d_raw, "p6d_p6b0style": p6d_p6b0style, "removed": removed,
        "p6d_headroom": 10000000000 - p6d_raw,
    }


def independent_oracle(i1440: float, i720: float, participants: list[float], folds: list[float], invalid: bool = False) -> str:
    if invalid:
        return "TECHNICAL_INVALID_OR_BLOCKED"
    if not (i1440 <= -0.01):
        return "NOT_DISCOVERY_COHORT_SUPPORTED_EXPLORATORY"
    if not (i720 < 0.0):
        return "NOT_DISCOVERY_COHORT_SUPPORTED_EXPLORATORY"
    if sum(1 for x in participants if x < 0.0) < 9:
        return "NOT_DISCOVERY_COHORT_SUPPORTED_EXPLORATORY"
    if len(folds) != 4 or any(not (x < 0.0) for x in folds):
        return "NOT_DISCOVERY_COHORT_SUPPORTED_EXPLORATORY"
    return "DISCOVERY_COHORT_SUPPORTED_EXPLORATORY"


def check_preservation() -> None:
    for fn, exp in [
        ("P6B0_FROZEN_CONFIG.json", BASE_CFG_SHA),
        ("P6B0_ALLOCATION_MANIFEST.json", BASE_MANIFEST_SHA),
        ("P6B0_VERIFICATION_RECEIPT.json", BASE_RECEIPT_SHA),
    ]:
        p = P6B0 / fn
        check(p.is_file() and sha_file(p) == exp, f"P6-B0 preserved hash {fn}", "preservation")
    for label, base_path in [
        ("P6-B0 directory", "pilot/transfer/p6/p6b0"),
        ("P6-B0-R directory", "pilot/transfer/p6/p6b0-review"),
    ]:
        try:
            diff = subprocess.check_output(
                ["git", "diff", "--name-only", BASE_COMMIT, "--", base_path],
                cwd=str(REPO), text=True,
            ).strip()
            check(diff == "", f"{label} byte-identical to verified base commit", "preservation")
        except Exception:
            check(False, f"git preservation check failed for {label}", "preservation")
    check(not any(p.is_dir() and p.name == "__pycache__" for p in HERE.iterdir()), "no public __pycache__ in amendment dir", "preservation")
    # No copied manifest artifact in amendment directory
    manifest_like = [p.name for p in HERE.iterdir() if "MANIFEST" in p.name.upper()]
    check(manifest_like == [], "no copied/revised allocation manifest in amendment dir", "preservation")


def check_deliverables_and_schema() -> dict:
    for name in REQUIRED + EXTRA:
        p = HERE / name
        check(p.is_file() and p.stat().st_size > 0, f"required deliverable nonempty: {name}", "deliverables")
    cfg = json.loads(CFG_PATH.read_text()) if CFG_PATH.is_file() else {}
    ledger = json.loads(LEDGER_PATH.read_text()) if LEDGER_PATH.is_file() else {}
    check(cfg.get("schema") == "p6b0a-frozen-config-v1" and cfg.get("stage") == "P6-B0-A", "amended config schema/stage", "schema")
    check(cfg.get("starting_commit") == BASE_COMMIT, "amended config starting commit", "schema")
    check(cfg.get("amendment_lineage", {}).get("base_config_sha256") == BASE_CFG_SHA, "lineage base config hash", "schema")
    check(cfg.get("amendment_lineage", {}).get("base_manifest_sha256") == BASE_MANIFEST_SHA, "lineage base manifest hash", "schema")
    check(cfg.get("amendment_lineage", {}).get("base_receipt_sha256") == BASE_RECEIPT_SHA, "lineage base receipt hash", "schema")
    check(cfg.get("amendment_lineage", {}).get("reused_allocation_manifest", {}).get("byte_identical_reuse") is True, "lineage byte-identical manifest reuse", "schema")
    check(cfg.get("amendment_lineage", {}).get("reused_allocation_manifest", {}).get("new_manifest_created") is False, "no new manifest created", "schema")
    check(cfg.get("amendment_lineage", {}).get("reused_allocation_manifest", {}).get("path") == "pilot/transfer/p6/p6b0/P6B0_ALLOCATION_MANIFEST.json", "manifest reference path", "schema")
    # Original P6-B0 config preserved unchanged as reference and amended preserved sections equal exact copies
    base = json.loads((P6B0 / "P6B0_FROZEN_CONFIG.json").read_text())
    for key in cfg.get("amendment_lineage", {}).get("preserved_unchanged_sections", []):
        check(cfg.get(key) == base.get(key), f"preserved unchanged section {key}", "preservation")
    # line: amendment record cites current config hash
    record = read_text("P6B0A_AMENDMENT_RECORD.md")
    check(sha_file(CFG_PATH) in record, "amendment record binds current amended config hash", "schema")
    # verification report decision and key evidence
    report = read_text("P6B0A_VERIFICATION_REPORT.md")
    check(DECISION_OK in report, "verification report contains final decision", "decision")
    check("AMENDMENT_REQUIRED" in report or "P6-B0-R" in report, "verification report references amendment input", "decision")
    check("NOT AUTHORIZED" in report.upper(), "verification report states execution not authorized", "decision")
    return cfg


def check_calibration_and_p6d(cfg: dict, ledger: dict) -> None:
    active = [
        "P6B0A_FROZEN_CONFIG.json", "P6B0A_STATISTICAL_ANALYSIS_PLAN.md", "P6B0A_RESEARCH_PLAN.md",
        "P6B0A_MECHANISTIC_ANALYSIS_PLAN.md", "P6B0A_RESOURCE_LEDGER.json", "P6B0A_RESOURCE_LEDGER.md",
        "P6B0A_P6B1_EXECUTION_PROPOSAL.md", "P6B0A_AMENDMENT_RECORD.md",
    ]
    banned = ["calib64_" + "disjoint", "calib52"]
    for name in active:
        txt = read_text(name)
        for token in banned:
            check(token not in txt, f"removed calibration token absent from {name}", "calibration")
    mech = read_text("P6B0A_MECHANISTIC_ANALYSIS_PLAN.md")
    for phrase in ["transductive_full501", "UBM_fullrecord_vs_training_scaler", "no 52-frame substitute", "1,152", "192", "NOT AUTHORIZED"]:
        check(phrase in mech, f"mechanistic plan retains/declares: {phrase}", "calibration")
    mp = cfg["mechanistic_plan"]["calibration_intervention_removal"]
    check(mp["removed_entirely"] is True and mp["substitute_52_frame_alternative_created"] is False, "config A2 removal/no substitute", "calibration")
    check(cfg["mechanistic_plan"]["p6d_proposed_outer_fit_counts"] == {"transductive_full501": 1152, "ubm_alternative_scaler": 192, "total": 1344}, "config P6-D fit counts", "calibration")
    ar = independent_resource_arithmetic()
    p6d = cfg["planned_stage_resource_projections"]["P6_D"]
    check(p6d["outer_fit_configurations_total"] == 1344, "config P6-D total 1344", "resource")
    check(p6d["estimated_raw_total_bytes_refined"] == ar["p6d_raw"] == 1371128832, "config P6-D refined raw total", "resource")
    check(p6d["estimated_raw_total_bytes_p6b0_style_retained_comparison"] == ar["p6d_p6b0style"] == 1386574848, "config P6-D p6b0style raw", "resource")
    check(p6d["removed_calibration_resources_bytes"]["total_removed"] == ar["removed"] == 1105446912, "config P6-D removed calibration bytes", "resource")
    check(ledger["P6_D"]["storage_line_items"]["estimated_raw_total_bytes_refined"] == ar["p6d_raw"], "ledger P6-D refined raw", "resource")
    check(ledger["P6_D"]["proposed_storage_headroom_bytes_refined"] == ar["p6d_headroom"], "ledger P6-D headroom", "resource")
    check(ledger["P6_D"]["recalculation_from_p6b0"]["total_removed_bytes"] == ar["removed"], "ledger P6-D removed bytes", "resource")
    check(ledger["P6_D"]["calibration_intervention_removed"] is True and ledger["P6_D"]["substitute_52_frame_alternative_created"] is False, "ledger A2 state", "calibration")


def check_resources(cfg: dict, ledger: dict) -> None:
    ar = independent_resource_arithmetic()
    check((ar["base_outer"], ar["base_inner"], ar["base_solves"]) == (17280, 29808, 404784), "independent base counts", "resource")
    check((ar["bridge_outer"], ar["bridge_inner"], ar["bridge_solves"]) == (3456, 5184, 70848), "independent bridge counts", "resource")
    check((ar["total_outer"], ar["total_inner"], ar["total_solves"]) == (20736, 34992, 475632), "independent bridge-inclusive counts", "resource")
    check((ar["cache19"], ar["cache26"], ar["cache"]) == (194187600, 121562640, 315750240), "independent cache bytes", "resource")
    check((ar["base_pred"], ar["bridge_pred"], ar["cond_base"], ar["cond_bridge"]) == (8310988800, 1662197760, 4320, 864), "independent prediction bytes/conditions", "resource")
    check((ar["base_fit"], ar["bridge_fit"]) == (7915221504, 1905776640), "independent refined fit artifacts", "resource")
    check(ar["raw"] == 20109934944, "independent refined bridge-inclusive raw total", "resource")
    check(ar["bridge_correction"] == 308219904, "independent bridge fit correction", "resource")
    check(ar["base_refinement"] == -252654336, "independent base fit refinement", "resource")
    check(ar["net_discrepancy"] == 55565568 == (-252654336 + 308219904), "independent net discrepancy equation", "resource")
    check(ar["headroom"] == 19890065056, "independent P6-B1 headroom", "resource")
    check(ar["p6c_label_disc"] == 37847040, "independent P6-C table label discrepancy", "resource")
    check((ar["p6c_fit"], ar["p6c_raw_plan"], ar["p6c_raw"]) == (1693409280, 3884702400, 3840895680), "independent P6-C refined arithmetic", "resource")
    check((ar["trans_fit"], ar["trans_pred"], ar["ubm_cache"], ar["ubm_pred"], ar["ubm_fit"]) == (518771712, 554065920, 46172160, 92344320, 159774720), "independent P6-D retained components", "resource")
    # Config P6_B1
    b1 = cfg["planned_stage_resource_projections"]["P6_B1"]
    check(b1["matrix_counts_bridge_inclusive"] == {"outer_fit_configurations": 20736, "inner_fit_partitions": 34992, "estimated_ridge_solves_or_equivalent": 475632}, "config bridge-inclusive counts", "resource")
    check(b1["matrix_counts_base_reference"] == {"outer_fit_configurations": 17280, "inner_fit_partitions": 29808, "estimated_ridge_solves_or_equivalent": 404784}, "config base counts reference", "resource")
    check(b1["matrix_counts_bridge_component"] == {"outer_fit_configurations": 3456, "inner_fit_partitions": 5184, "estimated_ridge_solves_or_equivalent": 70848}, "config bridge counts reference", "resource")
    check(b1["feature_cache_raw_bytes"] == ar["cache"], "config cache total", "resource")
    check(b1["estimated_prediction_float32_bytes_base"] == ar["base_pred"], "config base predictions", "resource")
    check(b1["estimated_prediction_float32_bytes_bridge"] == ar["bridge_pred"], "config bridge predictions", "resource")
    check(b1["estimated_prediction_float32_bytes_total"] == ar["base_pred"] + ar["bridge_pred"], "config total predictions", "resource")
    check(b1["estimated_fit_artifact_bytes_refined_total"] == ar["base_fit"] + ar["bridge_fit"], "config total refined fit artifacts", "resource")
    check(b1["estimated_raw_total_bytes_refined"] == ar["raw"], "config refined raw total", "resource")
    check(b1["raw_total_difference_refined_minus_p6b0_stated_bytes"] == ar["net_discrepancy"], "config net discrepancy", "resource")
    check(b1["proposed_storage_headroom_bytes"] == ar["headroom"], "config P6-B1 headroom", "resource")
    check(b1["proposed_caps"] == {"cpu_core_hours": 24.0, "gpu_hours_a6000": 6.0, "peak_storage_bytes": 40000000000, "new_payload_bytes": 0, "new_checkpoints": 0, "new_source_dependency_bytes": 0, "concurrent_a6000": 1, "max_gpu_job_walltime_minutes": 30, "authorization_status": "PROPOSED_NOT_AUTHORIZED"}, "config P6-B1 proposed caps/status", "resource")
    # Ledger JSON consistency
    lb1 = ledger["P6_B1"]
    check(lb1["matrix_counts_bridge_inclusive"] == {"outer_fits": 20736, "inner_partitions": 34992, "ridge_solves_or_equivalent": 475632}, "ledger bridge-inclusive counts", "resource")
    check(lb1["storage_line_items"]["estimated_raw_total_bytes_refined"] == ar["raw"], "ledger raw total", "resource")
    check(lb1["reconciliation"]["bridge_fit_correction_magnitude_bytes"] == ar["bridge_correction"], "ledger bridge correction", "resource")
    check(lb1["reconciliation"]["base_fit_refinement_vs_stated_bytes"] == ar["base_refinement"], "ledger base refinement", "resource")
    check(lb1["reconciliation"]["net_difference_refined_minus_p6b0_stated_bytes"] == ar["net_discrepancy"], "ledger net discrepancy", "resource")
    check(lb1["reconciliation"]["proposed_storage_headroom_bytes"] == ar["headroom"], "ledger headroom", "resource")
    check(lb1["proposed_caps"]["authorization_status"] == "PROPOSED_NOT_AUTHORIZED", "ledger P6-B1 caps not authorized", "resource")
    # P6-C config/ledger consistency
    c = cfg["planned_stage_resource_projections"]["P6_C"]
    check(c["estimated_raw_total_bytes_refined"] == ar["p6c_raw"], "config P6-C refined raw", "resource")
    check(c["estimated_raw_total_bytes_planning"] == ar["p6c_raw_plan"], "config P6-C planning raw", "resource")
    check(c["fit_artifact_reconciliation"]["p6b0_label_multiplier_discrepancy_bytes"] == ar["p6c_label_disc"], "config P6-C label discrepancy", "resource")
    check(ledger["P6_C"]["estimated_raw_total_bytes_refined"] == ar["p6c_raw"], "ledger P6-C refined raw", "resource")
    # P6-B0-R profile anchor matches config/ledger
    results = json.loads((P6B0R / "P6B0R_SYNTHETIC_AUDIT_RESULTS.json").read_text())
    prof = results["runtime_estimate_from_profile"]
    rp = b1["runtime_profile"]
    check(abs(rp["total_fit_svd_reuse_cpu_s"] - prof["total_fit_svd_reuse_cpu_s"]) < 1e-9, "config profile total matches P6-B0-R results", "resource")
    check(abs(rp["conservative_p6b1_total_cpu_h_estimate"] - prof["conservative_p6b1_total_cpu_h_estimate"]) < 1e-12, "config conservative CPU estimate matches P6-B0-R results", "resource")
    check(abs(ledger["P6_B1"]["runtime_profile_from_p6b0r_synthetic_profile"]["total_fit_svd_reuse_cpu_h"] - prof["total_fit_svd_reuse_cpu_h"]) < 1e-12, "ledger fit CPU-hours match P6-B0-R results", "resource")
    # P6-C/P6-D caps not authorized
    check(cfg["planned_stage_resource_projections"]["P6_C"]["proposed_caps"]["authorization_status"] == "PROPOSED_NOT_AUTHORIZED", "config P6-C caps not authorized", "resource")
    check(cfg["planned_stage_resource_projections"]["P6_D"]["proposed_caps"]["authorization_status"] == "PROPOSED_NOT_AUTHORIZED", "config P6-D caps not authorized", "resource")


def check_decision_rule(cfg: dict) -> None:
    a1 = cfg["statistical_analysis_amendment_A1"]
    cls = a1["classification"]
    sc = cls["supported_criteria"]
    check(cls["supported_label"] == "DISCOVERY_COHORT_SUPPORTED_EXPLORATORY" and cls["not_supported_label"] == "NOT_DISCOVERY_COHORT_SUPPORTED_EXPLORATORY" and cls["technical_invalid_label"] == "TECHNICAL_INVALID_OR_BLOCKED", "A1 labels exact", "decision_rule")
    check(sc["c1_I_B1440_le_minus_0.01"]["operator"] == "<=" and sc["c1_I_B1440_le_minus_0.01"]["threshold"] == -0.01 and sc["c1_I_B1440_le_minus_0.01"]["inclusive_boundary"] is True, "A1 c1 exact rule", "decision_rule")
    check(sc["c2_I_B720_lt_0"]["operator"] == "<" and sc["c2_I_B720_lt_0"]["threshold"] == 0.0 and sc["c2_I_B720_lt_0"]["inclusive_boundary"] is False, "A1 c2 exact rule", "decision_rule")
    check(sc["c3_negative_participants_B1440_ge_9_of_12"]["minimum_negative_participants"] == 9 and sc["c3_negative_participants_B1440_ge_9_of_12"]["total_participants"] == 12 and sc["c3_negative_participants_B1440_ge_9_of_12"]["negative_rule"] == "strictly_less_than_zero", "A1 c3 exact rule", "decision_rule")
    check(sc["c4_all_four_outer_fold_mean_B1440_negative"]["expected_fold_count"] == 4 and sc["c4_all_four_outer_fold_mean_B1440_negative"]["strict_negative_all_folds"] is True, "A1 c4 exact rule", "decision_rule")
    check(sc["c5_no_technical_invalidation"]["required"] is True, "A1 c5 technical invalidation required", "decision_rule")
    check(cls["no_significance_or_fwer_gate"] is True and cls["sign_flip_holm_not_used_for_classification_or_progression"] is True, "A1 no p/FWER gate flags", "decision_rule")
    check(a1["formal_significance_or_fwer_gates_removed"] is True and a1["confirmatory_inference_claimed"] is False and a1["guaranteed_fwer_control_claimed"] is False and a1["post_hoc_rescue_prohibited"] is True, "A1 removed gates/no confirmatory/control/rescue", "decision_rule")
    contrasts = a1["primary_contrast_family"]
    check(contrasts["family_size"] == 10 and len(contrasts["contrasts"]) == 10 and contrasts["all_contrasts_always_reported"] is True, "A1 10 primary contrasts retained", "decision_rule")
    check(sorted((x["representation"], x["budget"]) for x in contrasts["contrasts"]) == sorted((r, b) for r in ("C2", "F1", "F2", "M1", "M2") for b in (1440, 720)), "A1 contrast grid exact", "decision_rule")
    diag = a1["assumption_conditional_sign_flip_holm_diagnostics"]
    check(diag["retained_as_diagnostics"] is True and diag["not_a_significance_or_fwer_gate"] is True and diag["not_used_for_supported_classification"] is True and diag["not_used_for_progression"] is True and diag["not_confirmatory"] is True, "A1 diagnostics retained but not gates", "decision_rule")
    check("2^12=4096" in diag["enumeration"], "A1 sign-flip diagnostics enumerate 4096", "decision_rule")
    check("not justified" in diag["dependence_and_validity_caveat"], "A1 dependence caveat present", "decision_rule")
    check("hypotheses_multiplicity_and_progression" not in cfg, "old P6-B0 primary gate section absent in amended config", "decision_rule")
    # Independent boundary oracle probes
    base_parts = [-0.05] * 9 + [0.01, 0.02, 0.03]
    base_folds = [-0.1, -0.1, -0.1, -0.1]
    probes = [
        ("base", -0.02, -0.001, base_parts, base_folds, False),
        ("c1_exact_pass", -0.01, -0.001, base_parts, base_folds, False),
        ("c1_nextabove_fail", float(np.nextafter(-0.01, 0.0)), -0.001, base_parts, base_folds, False),
        ("c1_fail", -0.009999, -0.001, base_parts, base_folds, False),
        ("c2_tiny_pass", -0.02, float(np.nextafter(0.0, -1.0)), base_parts, base_folds, False),
        ("c2_zero_fail", -0.02, 0.0, base_parts, base_folds, False),
        ("c2_pos_fail", -0.02, 1e-12, base_parts, base_folds, False),
        ("c3_9pass", -0.02, -0.01, [-0.05] * 9 + [0.0, 0.01, 0.02], base_folds, False),
        ("c3_8fail", -0.02, -0.01, [-0.05] * 8 + [0.0, 0.01, 0.02, 0.03], base_folds, False),
        ("c3_zero_not_neg", -0.02, -0.01, [-0.05] * 8 + [0.0, 0.0, 0.0, 0.0], base_folds, False),
        ("c4_pass", -0.02, -0.01, base_parts, [-0.1, -0.01, -0.2, -0.3], False),
        ("c4_zero_fail", -0.02, -0.01, base_parts, [-0.1, 0.0, -0.2, -0.3], False),
        ("c4_pos_fail", -0.02, -0.01, base_parts, [-0.1, 0.01, -0.2, -0.3], False),
        ("invalid_overrides", -1.0, -1.0, [-1.0] * 12, [-1.0] * 4, True),
    ]
    for _, a, b, p, f, inv in probes:
        expected = independent_oracle(a, b, p, f, inv)
        # verify oracle expected labels manually for boundary probes
        if _ == "c1_exact_pass" or _ == "c2_tiny_pass" or _ == "c3_9pass" or _ == "c4_pass" or _ == "base":
            check(expected == "DISCOVERY_COHORT_SUPPORTED_EXPLORATORY", f"oracle probe expected supported: {_}", "decision_rule")
        elif _ == "invalid_overrides":
            check(expected == "TECHNICAL_INVALID_OR_BLOCKED", "oracle invalid overrides", "decision_rule")
        else:
            check(expected == "NOT_DISCOVERY_COHORT_SUPPORTED_EXPLORATORY", f"oracle probe expected not supported: {_}", "decision_rule")
    # Cross check production reference on the same boundary probes
    try:
        sys.path.insert(0, str(HERE))
        import p6b0a_reference as refmod
        for name, a, b, p, f, inv in probes:
            got = refmod.classify_representation(a, b, p, f, inv)["label"]
            want = independent_oracle(a, b, p, f, inv)
            check(got == want, f"reference classifier matches independent oracle: {name}", "decision_rule")
        # exhaustive grid cross-check independent oracle vs reference
        mismatches = 0
        for a in (-1.0, -0.01, float(np.nextafter(-0.01, 0.0)), 0.0):
            for b in (-1.0, float(np.nextafter(0.0, -1.0)), 0.0):
                for p in ([-0.1] * 9 + [0.0, 0.0, 0.0], [-0.1] * 8 + [0.0, 0.0, 0.0, 0.1]):
                    for f in ([-0.1] * 4, [-0.1, 0.0, -0.1, -0.1]):
                        if refmod.classify_representation(a, b, p, f)["label"] != independent_oracle(a, b, p, f):
                            mismatches += 1
        check(mismatches == 0, "exhaustive boundary grid reference matches independent oracle", "decision_rule")
    except Exception as e:
        check(False, f"reference classifier cross-check exception: {type(e).__name__}", "decision_rule")
    # Docs retain exact rule tokens
    for name in ("P6B0A_STATISTICAL_ANALYSIS_PLAN.md", "P6B0A_RESEARCH_PLAN.md", "P6B0A_P6B1_EXECUTION_PROPOSAL.md", "P6B0A_AMENDMENT_RECORD.md"):
        t = read_text(name)
        for phrase in ("DISCOVERY_COHORT_SUPPORTED_EXPLORATORY", "−0.01", "9/12", "four"):
            check(phrase in t, f"{name} contains decision-rule token {phrase}", "decision_rule")


def check_smoke_gate(cfg: dict) -> None:
    sg = cfg["smoke_gate"]
    check(sg["mandatory"] is True and sg["executed_in_p6b0a"] is False, "smoke gate mandatory/not executed", "smoke_gate")
    ex = sg["extraction_smoke"]
    scope = ex["minimum_predeclared_scope"]
    check(scope["all_six_19ch_ordered_and_supporting_families_plus_26ch_bridge_C1_C2_F1_F2_on_at_least_one_predeclared_training_role_scan"] is True, "extraction smoke all-family scope", "smoke_gate")
    check(scope["second_distinct_predeclared_training_role_scan_required_for"] == ["F1", "F2", "M1", "M2"], "extraction smoke second scan scope", "smoke_gate")
    check(scope["no_target_decode_in_extraction_smoke"] is True and ex["no_full_cohort_extraction_before_smoke_pass"] is True, "extraction smoke no target/full cohort", "smoke_gate")
    tols = ex["repeat_determinism_tolerances_from_p6a1"]
    check(tols["C1"]["repeat_exact"] is True and tols["C2"]["repeat_exact"] is True, "C1/C2 repeat exact", "smoke_gate")
    expected_tols = {
        "F1": {"repeat_atol": 0.0001, "repeat_rtol": 0.001, "batch_atol": 0.005, "batch_rtol": 0.01, "historical26_atol": 2e-05, "historical26_rtol": 0.0002, "official_vs_adapter_atol": 0.0001, "official_vs_adapter_rtol": 0.001},
        "F2": {"repeat_atol": 0.0001, "repeat_rtol": 0.001, "batch_atol": 0.02, "batch_rtol": 0.02, "historical26_atol": 0.001, "historical26_rtol": 0.001, "official_vs_adapter_atol": 0.0001, "official_vs_adapter_rtol": 0.001},
        "M1": {"repeat_atol": 1e-06, "repeat_rtol": 1e-05, "batch_atol": 0.02, "batch_rtol": 0.01, "pooling_ref_atol": 1e-06, "pooling_ref_rtol": 1e-05},
        "M2": {"repeat_atol": 1e-06, "repeat_rtol": 1e-05, "batch_atol": 0.0001, "batch_rtol": 0.001},
    }
    for fam, exp in expected_tols.items():
        for k, v in exp.items():
            check(tols[fam][k] == v, f"extraction smoke tolerance {fam}.{k}", "smoke_gate")
    ro = sg["readout_smoke"]
    check(ro["alpha_candidates"] == 13 and ro["svd_reuse_required"] is True, "readout smoke 13 alphas/SVD reuse", "smoke_gate")
    expected_nt = {
        "scaler_mean_max_abs": 1e-10, "scaler_scale_max_abs": 1e-10, "coefficient_max_abs": 1e-6,
        "intercept_max_abs": 1e-8, "prediction_max_abs": 1e-5, "prediction_max_rel": 1e-5,
        "selection_curve_max_abs": 1e-6, "selected_alpha": "exact equality", "achieved_df_max_abs": 1e-8,
        "arm_c_target_df_max_rel": 1e-6, "alpha_normalized_max_rel": 1e-7,
        "pca_explained_variance_ratio_max_abs": 1e-10, "pca_prediction_max_abs": 1e-5,
        "common_reference_counterfactual_fit_change_max_abs": 1e-12,
    }
    check(ro["numeric_tolerances"] == expected_nt, "readout smoke exact numeric tolerances", "smoke_gate")
    check(ro["pca_requirements"]["ranks"] == [64, 128] and "fail closed" in ro["pca_requirements"]["rank_cap_rule"], "PCA smoke ranks/rank-cap fail closed", "smoke_gate")
    check(ro["pca_requirements"]["explained_variance_max_abs"] == 1e-10 and ro["pca_requirements"]["prediction_max_abs"] == 1e-5, "PCA smoke exact tolerances", "smoke_gate")
    cre = ro["common_reference_requirements"]
    check("never passed to fitting" in cre["computed_once_per_fold"] and "1e-12" in cre["counterfactual_invariance_rule"] and "inversely" in cre["counterfactual_invariance_rule"], "common-reference smoke requirements", "smoke_gate")
    req = " ".join(ro["required_identity_and_guard_checks"])
    for phrase in ["432", "100", "nonfinite", "out-of-support", "2B/3", "B/3", "20,736", "34,992", "475,632"]:
        check(phrase in req, f"readout smoke requirement contains {phrase}", "smoke_gate")
    vg = sg["verification_and_gating"]
    check(vg["independent_verification_of_smoke_required"] is True and vg["fresh_readiness_receipt_and_explicit_authorization_required_before_full_run"] is True and vg["stop_if_smoke_fails_or_exceeds_caps"] is True, "smoke gating requirements", "smoke_gate")
    prop = read_text("P6B0A_P6B1_EXECUTION_PROPOSAL.md")
    for phrase in ["1e-10", "1e-6", "1e-8", "1e-5", "1e-12", "ranks 64/128", "20,736", "34,992", "475,632", "NOT EXECUTED"]:
        check(phrase in prop, f"execution proposal contains smoke/resource detail {phrase}", "smoke_gate")


def check_roles_and_claims(cfg: dict) -> None:
    auth = cfg["authorization"]
    check(auth["cpu_core_hours_cap"] == 4.0 and auth["new_private_storage_bytes_cap"] == 500000000 and auth["gpu_hours_cap"] == 0.0, "P6-B0-A resource caps exact", "roles")
    for key in ("real_feature_extraction", "bold_target_decoding", "scientific_fitting_or_scoring", "shared_environment_modifications", "p6_b1_p6_c_p6_d_p7_authorized", "acmmm_modification"):
        check(auth[key] is False, f"P6-B0-A authorization flag false: {key}", "roles")
    check(auth["new_neural_payload_bytes"] == 0 and auth["new_checkpoint_downloads"] == 0, "zero payload/checkpoints", "roles")
    g = cfg["role_and_exposure_guards"]
    for phrase in ["training role only", "CLOSED", "EXPOSED", "ACM MM", "TECHNICAL_NO_GO", "deferred", "F3_EEGPT", "F4_REVE", "fail closed", "outer-held participants never enter"]:
        check(phrase in json.dumps(g), f"role guard contains {phrase}", "roles")
    check(cfg["dataset_and_roles"]["discovery_cohort"]["participants"] == 12 and cfg["dataset_and_roles"]["discovery_cohort"]["training_scans"] == 15, "dataset role counts", "roles")
    check(cfg["preserved_governance_and_scope"]["p7_a1a_decision_accepted"] == "TECHNICAL_NO_GO", "P7-A1a NO_GO preserved", "roles")
    a4 = cfg["claim_boundaries_A4"]
    check("bundled representation-family pipelines" in a4["primary_contrast_interpretation"], "A4 bundled pipeline claim", "claims")
    ac = a4["architecture_matched_pretraining_controls"]
    check(ac["allowed_families_for_future_claims"] == ["F1", "F2"] and ac["seeds"] == [11, 23, 47, 89, 137], "A4 F1/F2 seeds restriction", "claims")
    check(ac["M1_M2_pretraining_specific_claim_permitted"] is False and ac["four_architecture_random_control_claim_permitted"] is False, "A4 no M1/M2/four-arch pretraining claim", "claims")
    lim = json.dumps(a4["limited_and_blocked_families"])
    for phrase in ["UNKNOWN_INSUFFICIENT_DISCLOSURE", "Track B", "CC BY-NC", "dataset-count discrepancy", "F3_EEGPT", "F4_REVE"]:
        check(phrase in lim, f"A4 limitations contain {phrase}", "claims")
    check(any("same-cohort" in x for x in a4["independent_generalization_and_inference_limits"]), "A4 same-cohort limit", "claims")
    check(any("No confirmatory" in x for x in a4["independent_generalization_and_inference_limits"]), "A4 no confirmatory limit", "claims")
    # cross-document key claims/terms
    for name in ("P6B0A_STATISTICAL_ANALYSIS_PLAN.md", "P6B0A_RESEARCH_PLAN.md", "P6B0A_MECHANISTIC_ANALYSIS_PLAN.md", "P6B0A_RESOURCE_LEDGER.md", "P6B0A_P6B1_EXECUTION_PROPOSAL.md", "P6B0A_AMENDMENT_RECORD.md"):
        t = read_text(name)
        check("NOT AUTHORIZED" in t.upper(), f"{name} explicitly not authorized", "roles")
    research = read_text("P6B0A_RESEARCH_PLAN.md")
    for phrase in ["bundled", "F1", "F2", "M1", "M2", "TECHNICAL_NO_GO", "692ff8d12b58274d1e4c2ac905ab1c0bd8f951e79edae36676e0f6f7ae44215b"]:
        check(phrase in research, f"research plan contains {phrase}", "claims")
    prop = read_text("P6B0A_P6B1_EXECUTION_PROPOSAL.md")
    for phrase in ["NOT AUTHORIZED", "20,109,934,944", "55,565,568", "308,219,904", "F1 CBraMod", "F2 LaBraM", "M1", "M2", "692ff8d12b58274d1e4c2ac905ab1c0bd8f951e79edae36676e0f6f7ae44215b"]:
        check(phrase in prop, f"execution proposal contains {phrase}", "cross_doc")
    for name in ("P6B0A_RESOURCE_LEDGER.md", "P6B0A_AMENDMENT_RECORD.md", "P6B0A_P6B1_EXECUTION_PROPOSAL.md"):
        t = read_text(name)
        for phrase in ["20,736", "34,992", "475,632", "20,109,934,944", "55,565,568"]:
            check(phrase in t, f"{name} binds resource figure {phrase}", "cross_doc")


def check_public_safety() -> None:
    patterns = [r"/panfs/", r"\.work/runs", r"\b(?:sub|Sub)-\d+\b", r"private_allowlist", r"private_frozen", r"c605cdf8f842fd", r"BEGIN PRIVATE KEY"]
    binary_ext = {".npz", ".nii", ".gz", ".eeg", ".vhdr", ".vmrk", ".pkl", ".pyc", ".pt", ".pth", ".npy"}
    for p in sorted(HERE.iterdir()):
        if not p.is_file():
            continue
        if p.name == "p6b0a_independent_verify.py":
            continue  # verifier itself contains detection patterns; still public-safe by inspection
        if p.suffix.lower() in binary_ext:
            check(False, f"unexpected binary/data file in public amendment dir: {p.name}", "public_safety")
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        for pat in patterns:
            if re.search(pat, txt, flags=re.IGNORECASE):
                check(False, f"public-safety pattern matched in {p.name}: {pat[:14]}", "public_safety")
    check(True, "public-safety scan executed on amendment artifacts", "public_safety")


def run_production_tests() -> bool:
    env = {
        "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1", "PATH": "/usr/bin:/bin",
    }
    t = subprocess.run([sys.executable, str(HERE / "test_p6b0a.py")], cwd=str(HERE), env=env, capture_output=True, text=True, timeout=120)
    out = t.stderr + t.stdout
    ok = t.returncode == 0 and "OK" in out and "Ran " in out
    check(ok, "production P6-B0-A synthetic test suite fresh PASS", "synthetic")
    return ok


def write_receipt(pub_files: list[Path], test_ok: bool | None, cfg: dict) -> int:
    passed = len(failures) == 0
    decision = DECISION_OK if passed else DECISION_BAD
    hashes = {}
    for p in sorted(pub_files):
        if p.name == RECEIPT.name:
            continue
        hashes[p.name] = {"bytes": p.stat().st_size, "sha256": sha_file(p)}
    rec = {
        "schema": "p6b0a-verification-receipt-v1",
        "stage": "P6-B0-A",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verification_passed": bool(passed),
        "checks": int(checks),
        "failures_count": len(failures),
        "failures": failures[:100],
        "category_check_counts": categories,
        "decision": decision,
        "production_synthetic_test_suite_pass": test_ok,
        "p6b0_preserved_config_sha256": sha_file(P6B0 / "P6B0_FROZEN_CONFIG.json"),
        "p6b0_preserved_manifest_sha256": sha_file(P6B0 / "P6B0_ALLOCATION_MANIFEST.json"),
        "p6b0_preserved_receipt_sha256": sha_file(P6B0 / "P6B0_VERIFICATION_RECEIPT.json"),
        "amended_config_sha256": sha_file(CFG_PATH),
        "resource_ledger_sha256": sha_file(LEDGER_PATH),
        "verifier_script_sha256": sha_file(HERE / "p6b0a_independent_verify.py"),
        "public_artifact_hashes_excluding_this_receipt": hashes,
        "public_safe_receipt": True,
        "scope": "P6-B0-A approved versioned protocol amendment A1-A4 readiness verification; planning/source/metadata-reuse/synthetic checks only; no real feature extraction, target decode, scientific fitting/scoring, GPU, payload, checkpoints or shared-environment edits; P6-B1/P6-C/P6-D/P7 NOT AUTHORIZED",
    }
    RECEIPT.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(f"P6B0A VERIFICATION {'PASS' if passed else 'FAIL'} checks={checks} failures={len(failures)} decision={decision}")
    for f in failures[:40]:
        print("FAIL:", f)
    return 0 if passed else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-subprocess", action="store_true")
    args = ap.parse_args()
    check_preservation()
    cfg = check_deliverables_and_schema()
    if cfg:
        try:
            ledger = json.loads(LEDGER_PATH.read_text())
            check_calibration_and_p6d(cfg, ledger)
            check_resources(cfg, ledger)
            check_decision_rule(cfg)
            check_smoke_gate(cfg)
            check_roles_and_claims(cfg)
        except Exception as e:
            check(False, f"independent verification exception: {type(e).__name__}: {e}", "general")
    else:
        check(False, "amended config could not be loaded", "schema")
    check_public_safety()
    test_ok = None if args.no_subprocess else run_production_tests()
    pub_files = [p for p in HERE.iterdir() if p.is_file()]
    return write_receipt(pub_files, test_ok, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
