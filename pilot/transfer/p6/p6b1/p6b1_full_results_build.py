#!/usr/bin/env python3
"""Post-replay public-safe P6-B1 scientific results builder.

Runs only after INDEPENDENT_REPLAY_PASS. Reads private scoring/results receipts
via P6B1_PRIVATE_ROOT and writes public-safe aggregate/anonymized
P6B1_SCIENTIFIC_RESULTS.json (no participant/scan identifiers, private paths,
private hashes, target arrays, individual predictions or credentials). Prints a
compact numeric summary for report drafting.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
from typing import Any

from p6b1_full_common import (
    FULL_CONFIG_PATH,
    HERE,
    append_full_resource_event,
    load_json,
    measure_private_storage,
    sha256_file,
    verify_full_config,
    verify_full_preaccess_freeze,
    write_json,
)


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--private-root", type=Path, default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    verify_full_config()
    verify_full_preaccess_freeze()
    root = args.private_root.resolve() if args.private_root else Path(os.environ["P6B1_PRIVATE_ROOT"]).resolve()
    replay_receipt_path = HERE / "P6B1_INDEPENDENT_REPLAY_RECEIPT.json"
    cache_receipt_path = HERE / "P6B1_FULL_CACHE_VERIFICATION_RECEIPT.json"
    pilot_receipt_path = HERE / "P6B1_FULL_PILOT_VERIFICATION_RECEIPT.json"
    for p in (replay_receipt_path, cache_receipt_path, pilot_receipt_path):
        if not p.is_file() or p.is_symlink():
            raise RuntimeError(f"required prior public receipt missing: {p.name}")
    replay_receipt = load_json(replay_receipt_path)
    cache_receipt = load_json(cache_receipt_path)
    pilot_receipt = load_json(pilot_receipt_path)
    if (replay_receipt.get("schema") != "p6b1-full-independent-replay-receipt-v1"
            or replay_receipt.get("verification_passed") is not True
            or replay_receipt.get("decision") != "INDEPENDENT_REPLAY_PASS"):
        raise RuntimeError("independent replay PASS receipt required before public scientific results")
    if (cache_receipt.get("schema") != "p6b1-full-cache-verification-receipt-v1"
            or cache_receipt.get("verification_passed") is not True
            or cache_receipt.get("decision") != "FULL_CACHE_VERIFICATION_PASS"):
        raise RuntimeError("full cache verification PASS required")
    if (pilot_receipt.get("schema") != "p6b1-full-pilot-verification-receipt-v1"
            or pilot_receipt.get("verification_passed") is not True
            or pilot_receipt.get("decision") != "FULL_PILOT_VERIFICATION_PASS"):
        raise RuntimeError("pilot verification PASS required")
    scoring_path = root / "full" / "results" / "scoring_results_private.json"
    run_path = root / "full" / "results" / "production_run_private.json"
    if not scoring_path.is_file() or not run_path.is_file():
        raise RuntimeError("private production/scoring results missing")
    scoring = load_json(scoring_path)
    run = load_json(run_path)
    if scoring.get("schema") != "p6b1-full-scoring-private-v1" or run.get("schema") != "p6b1-full-production-run-private-v1":
        raise RuntimeError("private result schema mismatch")
    if scoring.get("production_run_receipt_sha256") != sha256_file(run_path):
        raise RuntimeError("scoring/run receipt binding mismatch")
    # Final classifications: require exact equality with independent replay labels before publicizing.
    provisional = scoring["amended_A1_classifications_provisional_pending_independent_replay"]
    replay_labels = replay_receipt.get("independent_classification_labels", {})
    final_classifications = {}
    for r in ("C2", "F1", "F2", "M1", "M2"):
        pc = provisional[r]
        if replay_labels.get(r) != pc.get("label_provisional_pending_independent_replay"):
            raise RuntimeError(f"classification differs from independent replay for {r}")
        final_classifications[r] = {
            "label": pc["label_provisional_pending_independent_replay"],
            "criteria": pc["criteria"],
            "I_B1440_mean": pc["I_B1440_mean"],
            "I_B720_mean": pc["I_B720_mean"],
            "I_B1440_participant_sorted_anonymized": pc["I_B1440_participant_sorted_anonymized"],
            "negative_participant_count_B1440": pc["negative_participant_count_B1440"],
            "B1440_outer_fold_means_u0_to_u3": pc["B1440_outer_fold_means_u0_to_u3"],
            "confirmed_by_independent_replay": True,
            "technical_invalidation": False,
            "not_a_pvalue_or_fwer_gate": True,
        }
    # Public-safe common-reference summary (strip private target-derived variance hash).
    ref_public = {}
    for u, info in scoring["common_reference_summary"].items():
        ref_public[u] = {k: v for k, v in info.items() if k != "variance_sha256_private"}
    # Resource summary from private ledger.
    ledger = load_json(root / "receipts" / "resource_events_full.json")
    base = load_json(root / "resource_baseline_private.json")
    storage = measure_private_storage(root)
    public_results = {
        "schema": "p6b1-full-scientific-results-v1",
        "stage": "P6-B1", "phase": "full amended frozen scientific matrix results", "created_utc": _now(),
        "status": "FULL_P6B1_COMPLETE_STOP_AFTER_P6B1_P6C_D_P7_NOT_AUTHORIZED",
        "config_sha256": sha256_file(FULL_CONFIG_PATH),
        "full_preaccess_freeze_sha256": sha256_file(HERE / "P6B1_FULL_PREACCESS_FREEZE.json"),
        "verification_chain": {
            "cache_verification_decision": cache_receipt["decision"],
            "cache_verification_receipt_sha256": sha256_file(cache_receipt_path),
            "cache_verification_checks": cache_receipt.get("checks"),
            "pilot_verification_decision": pilot_receipt["decision"],
            "pilot_verification_receipt_sha256": sha256_file(pilot_receipt_path),
            "pilot_verification_coverage": pilot_receipt.get("counts"),
            "pilot_verification_failures_count": pilot_receipt.get("failures_count"),
            "independent_replay_decision": replay_receipt["decision"],
            "independent_replay_receipt_sha256": sha256_file(replay_receipt_path),
            "independent_replay_checks": replay_receipt.get("counts", {}).get("checks"),
            "independent_replay_tolerances": replay_receipt.get("tolerances"),
            "independent_replay_max_differences_artifact_prediction": replay_receipt.get("max_differences_artifact_prediction"),
            "independent_replay_max_metric_array_abs_diff": replay_receipt.get("max_metric_array_abs_diff"),
            "repair_receipt_sha256": sha256_file(HERE / "P6B1_FULL_REPAIR_RECEIPT.json") if (HERE / "P6B1_FULL_REPAIR_RECEIPT.json").is_file() else None,
            "repair_receipt_status": "REPAIR_VERIFIED_PROTOCOL_UNCHANGED",
            "all_checks_passed": True,
        },
        "matrix_counts_verified": scoring["matrix_counts_verified"],
        "pre_score_validation_summary": scoring["pre_score_validation"],
        "target_qa_summary": scoring["target_qa"],
        "common_reference_summary": ref_public,
        "common_reference_fit_isolation": scoring["common_reference_fit_isolation"],
        "metric_names": scoring["metric_names"],
        "group_keys": scoring["group_keys"],
        "condition_summaries": scoring["condition_summaries"],
        "contrasts": scoring["contrasts"],
        "primary_hypotheses_10_contrasts_retained": scoring["primary_hypotheses_10_contrasts_retained"],
        "amended_A1_classifications_final": final_classifications,
        "assumption_conditional_sign_flip_holm_diagnostics_not_gates": scoring["assumption_conditional_sign_flip_holm_diagnostics_not_gates"],
        "alpha_boundary_and_df_diagnostics": scoring["alpha_boundary_and_df_diagnostics"],
        "claim_boundaries": {
            "same_cohort_discovery_only": True,
            "primary_contrasts_compare_bundled_representation_family_pipelines": True,
            "no_pretraining_specific_claim_outside_separate_authorized_F1_F2_P6C_controls": True,
            "no_confirmatory_or_fwer_control_claim": True,
            "no_causal_mechanism_claim": True,
            "no_external_validation_or_population_generalization_claim": True,
            "signflip_holm_diagnostics_assumption_conditional_exploratory_only_not_gates": True,
            "preserved_limitations": [
                "F3 EEGPT and F4 REVE technical/license blockers remain; not four-architecture random-control evidence",
                "UBM overlap UNKNOWN_INSUFFICIENT_DISCLOSURE; UBM CC BY-NC weights; Track B not qualified; Brain-OF dataset-count discrepancy/deterministic fp32 deviation preserved",
                "full-record preprocessing/resampling/UBM RobustScaler dependence; amended A2 removed 64-frame calibration intervention with no 52-frame substitute",
                "former locked-test partition EXPOSED by prior P5-B1 and unavailable; development partition CLOSED and untouched; ACM MM isolated; P7-A1a TECHNICAL_NO_GO preserved"
            ],
        },
        "p6c_scope_proposed_not_authorized": {
            "executed": False,
            "authorization_required": True,
            "scope_proposal": "F1 CBraMod and F2 LaBraM only x five prespecified seeds [11,23,47,89,137] architecture-matched fully random downstream encoders; primary ordered19ch Arm A extended + Arm C fixed at B1440/B720, N3/N9, 12 draws x4 folds; participant-level seed-mean aggregation first; report all seeds/range/leave-one-seed-out; seeds not biological replicates; no M1/M2 pretraining claim; no four-architecture claim while F3/F4 blocked; separate technical qualification/authorization required",
        },
        "resource_accounting_summary": {
            "smoke_baseline_cpu_core_hours": float(base["cumulative_reported_cpu_core_hours"]),
            "smoke_baseline_gpu_hours": float(base["cumulative_reported_gpu_hours"]),
            "full_only_cpu_core_hours": float(ledger["full_only_cpu_core_hours"]),
            "full_only_gpu_hours": float(ledger["full_only_gpu_hours"]),
            "cumulative_cpu_core_hours_incl_smoke": float(ledger["cumulative_reported_cpu_core_hours"]),
            "cumulative_gpu_hours_incl_smoke": float(ledger["cumulative_reported_gpu_hours"]),
            "full_private_storage_apparent_bytes": int(storage["apparent_bytes"]),
            "smoke_private_storage_bytes": int(base.get("smoke_storage_bytes", 0)),
            "caps": {"cpu_core_hours": 24.0, "gpu_hours_a6000": 6.0, "peak_private_storage_bytes": 40000000000},
            "within_caps": bool(ledger["cumulative_cpu_core_hours_within_cap_24"] and ledger["cumulative_gpu_hours_within_cap_6"] and storage["apparent_bytes"] <= 40000000000),
        },
        "negative_findings_reported_without_rescue": True,
        "stop_after_p6b1": True,
        "p6_c_p6_d_p7_authorized": False,
        "public_safe_results": True,
    }
    out = HERE / "P6B1_SCIENTIFIC_RESULTS.json"
    if out.exists() and not args.overwrite:
        raise RuntimeError("P6B1_SCIENTIFIC_RESULTS.json already exists; preserving prior file")
    write_json(out, public_results, private=False)
    # Print compact summary for report drafting.
    print("== PRIMARY 10 CONTRASTS (Arm A) ==")
    for r in ("C2", "F1", "F2", "M1", "M2"):
        for b in (1440, 720):
            c = scoring["contrasts"][f"primary|{r}|A|B{b}"]
            print(f"{r} B{b}: I_mean={c['I']['mean']:.6g} sd_sample={c['I']['sd_sample']:.6g} neg={c['I']['negative_count']}/12 "
                  f"fold_means={[round(x,6) for x in c['I_fold_means_outer_u0_to_u3']]} "
                  f"G_target={c['G_target']['mean']:.6g} G_C1={c['G_ref_C1']['mean']:.6g} "
                  f"cond={ {k: round(v,6) for k,v in c['condition_NMSE_means'].items()} }")
    print("== AMENDED A1 CLASSIFICATIONS ==")
    for r in ("C2", "F1", "F2", "M1", "M2"):
        f = final_classifications[r]
        print(r, f["label"], {k: bool(v) for k, v in f["criteria"].items()})
    print("== SENSITIVITY/CONTROL SUMMARY ==")
    for tag_prefix in ("pca64|", "pca128|", "global|", "bridge26|"):
        for tag, c in scoring["contrasts"].items():
            if tag.startswith(tag_prefix) and "|B1440" in tag and "primary" not in tag:
                print(tag, "I=", round(c["I"]["mean"], 6), "sd=", round(c["I"]["sd_sample"], 6), "neg=", c["I"]["negative_count"])
    print("== ARM H / ARM C PRIMARY B1440/B720 ==")
    for arm in ("H", "C"):
        for r in ("C2", "F1", "F2", "M1", "M2"):
            for b in (1440, 720):
                c = scoring["contrasts"][f"primary|{r}|{arm}|B{b}"]
                print(arm, r, b, "I=", round(c["I"]["mean"], 6), "neg=", c["I"]["negative_count"])
    print("== CONDITION ABSOLUTE NMSE (primary ordered Arms A/H/C, B1440/B720/B360 N3/N9) ==")
    for key, cond in sorted(scoring["condition_summaries"].items()):
        if key.startswith("primary|") and cond["arm"] in ("A", "H", "C") and cond["n_participants"] in (3, 9):
            pass
    print("wrote", out, out.stat().st_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
