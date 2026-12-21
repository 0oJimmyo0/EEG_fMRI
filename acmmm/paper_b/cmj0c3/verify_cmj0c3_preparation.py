#!/usr/bin/env python3
"""CMJ-0C3-P preparation-only verifier (public artifacts only; no real-data access).

Checks consistency of the historical audit, literature review, mathematical analysis,
protocol proposal and gap report, historical public hashes/results, proposal counts/
unresolved decisions/resource projections, and public-safety constraints. Writes a
machine-readable preparation verification receipt. Does not execute CMJ-0C3-E.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER_B = HERE.parent
EXPECTED_BASE_HEAD = "ede556d37c26b83cfc89884277a623df35fad506"
EXPECTED_CMJ0C2_PROTOCOL_SHA = "221dcadf609d029ada1347330f22ff2a832e694ed7d76b5111340886f1d4a8c8"
EXPECTED_ROLE_MANIFEST_SHA = "4ee7d8025cc47a26ac37f80544d6ddbbd994cc6f5054f459662421ebc2a504e2"
EXPECTED_UNRESOLVED = {
    "CORR-PERM-01", "CORR-DESYNC-01", "CORR-EPOCH-01", "CORR-GAIN-01", "CORR-BAND-01",
    "MATCH-FPR-01", "PAIR-GRAPH-01", "ATTR-DICT-01", "ATTR-SOLVE-01", "FUSE-01",
    "GATE-01", "RIDGEGRID-01",
}
ARM_IDS = ["C0", "C1", "C2", "C3", "C4", "C5"]
POLICIES_LOC = ["residual_ridge", "residual_mlp", "quality"]
CONDITIONS = [
    "EEG_dropout", "EOG_dropout", "EMG_dropout", "ECG_dropout",
    "EEG_noise", "EOG_noise", "EMG_noise", "ECG_noise",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "CMJ_0C3_PREPARATION_VERIFICATION.json"))
    args = ap.parse_args()
    t0 = time.perf_counter()
    checks = []

    def check(cid, desc, ok, detail=None):
        checks.append({"id": cid, "description": desc, "passed": bool(ok), "detail": detail})
        if not ok:
            raise AssertionError(f"CHECK FAILED {cid}: {desc} :: {detail}")

    # Load artifacts.
    required = {
        "audit_json": HERE / "CMJ_0C3_HISTORICAL_AUDIT.json",
        "audit_md": HERE / "CMJ_0C3_HISTORICAL_AUDIT.md",
        "lit_md": HERE / "CMJ_0C3_LITERATURE_REVIEW.md",
        "math_md": HERE / "CMJ_0C3_MATHEMATICAL_ANALYSIS.md",
        "protocol_json": HERE / "CMJ_0C3_PROTOCOL_PROPOSAL.json",
        "protocol_md": HERE / "CMJ_0C3_PROTOCOL_PROPOSAL.md",
        "gap_md": HERE / "CMJ_0C3_GAP_REPORT.md",
    }
    try:
        missing = [k for k, p in required.items() if not p.is_file() or p.stat().st_size == 0]
        check("V01", "required preparation artifacts exist and are non-empty", not missing, {"missing": missing})
        audit = json.loads(required["audit_json"].read_text())
        proto = json.loads(required["protocol_json"].read_text())
        check("V02", "audit and protocol proposal JSON parse", isinstance(audit, dict) and isinstance(proto, dict),
              {"audit_keys": len(audit), "proto_keys": len(proto)})
    except AssertionError:
        raise
    except Exception as exc:
        check("V02", "audit and protocol proposal JSON parse", False, repr(exc))

    texts = {k: p.read_text() for k, p in required.items() if k.endswith("_md")}

    # Historical provenance and byte preservation.
    check("V03", "expected base HEAD and verified remote match",
          audit.get("start_head") == EXPECTED_BASE_HEAD and audit.get("start_remote_head") == EXPECTED_BASE_HEAD,
          {"start_head": audit.get("start_head"), "start_remote_head": audit.get("start_remote_head")})
    check("V04", "historical CMJ-0C2 protocol/role hashes match expected frozen values",
          audit.get("historical_hashes", {}).get("cmj0c2_protocol_sha256") == EXPECTED_CMJ0C2_PROTOCOL_SHA
          and audit.get("historical_hashes", {}).get("cmj0c2_protocol_sha256") == sha256_file(PAPER_B / "cmj0c2" / "CMJ_0C2_PROTOCOL_FROZEN.json"),
          {"protocol_sha256": audit.get("historical_hashes", {}).get("cmj0c2_protocol_sha256")})
    hm = {
        "cmj0b_protocol_sha256": PAPER_B / "cmj0b" / "CMJ_0B_PROTOCOL_FROZEN.json",
        "cmj0b_report_sha256": PAPER_B / "cmj0b" / "CMJ_0B_FINAL_REPORT.md",
        "cmj0c1_protocol_sha256": PAPER_B / "cmj0c1" / "CMJ_0C1_PROTOCOL_FROZEN.json",
        "cmj0c1_report_sha256": PAPER_B / "cmj0c1" / "CMJ_0C1_FINAL_REPORT.md",
        "cmj0c2_protocol_sha256": PAPER_B / "cmj0c2" / "CMJ_0C2_PROTOCOL_FROZEN.json",
        "cmj0c2_protocol_freeze_verification_sha256": PAPER_B / "cmj0c2" / "CMJ_0C2_PROTOCOL_FREEZE_VERIFICATION.json",
        "cmj0c2_final_report_sha256": PAPER_B / "cmj0c2" / "CMJ_0C2_FINAL_REPORT.md",
        "cmj0c2_results_sha256": PAPER_B / "cmj0c2" / "CMJ_0C2_VALIDATION_RESULTS.json",
        "cmj0c2_results_table_sha256": PAPER_B / "cmj0c2" / "CMJ_0C2_VALIDATION_RESULTS_TABLE.csv",
        "cmj0c2_model_freeze_receipt_sha256": PAPER_B / "cmj0c2" / "CMJ_0C2_MODEL_FREEZE_RECEIPT.json",
        "cmj0c2_score_freeze_receipt_sha256": PAPER_B / "cmj0c2" / "CMJ_0C2_SCORE_FREEZE_RECEIPT.json",
        "cmj0c2_replay_receipt_sha256": PAPER_B / "cmj0c2" / "CMJ_0C2_INDEPENDENT_REPLAY_RECEIPT.json",
        "cmj0c2_resource_receipt_sha256": PAPER_B / "cmj0c2" / "CMJ_0C2_RESOURCE_CONSUMPTION_RECEIPT.json",
    }
    bad_hashes = {k: {"recorded": audit.get("historical_hashes", {}).get(k), "actual": sha256_file(p)}
                  for k, p in hm.items() if not p.is_file() or audit.get("historical_hashes", {}).get(k) != sha256_file(p)}
    check("V05", "historical public artifact hashes unchanged and verified against files", not bad_hashes, bad_hashes)
    check("V06", "historical CMJ-0C2 gate outcomes preserved P/R/D PASS and L/E/S FAIL",
          audit.get("historical_gates") == {"P": True, "R": True, "D": True, "L": False, "E": False, "S": False},
          audit.get("historical_gates"))
    check("V07", "audit states no refit/rescoring/new feature extraction and historical results byte-identical",
          audit.get("audit_scope", {}).get("new_predictor_fitting_performed") is False
          and audit.get("audit_scope", {}).get("validation_rescoring_performed") is False
          and audit.get("audit_scope", {}).get("new_real_data_feature_extraction_performed") is False
          and audit.get("audit_scope", {}).get("historical_results_byte_identical") is True,
          audit.get("audit_scope"))

    # Ridge audit.
    ridge = audit.get("ridge", {})
    check("V08", "audit includes all 12 seed x modality ridge predictors selecting lambda=1000 at grid boundary",
          len(ridge) == 12 and all(abs(v["selected_lambda"] - 1000.0) < 1e-12 for v in ridge.values())
          and all(len(v["curve"]) == 6 for v in ridge.values())
          and all(all(v["curve"][i] > v["curve"][i + 1] for i in range(5)) for v in ridge.values())
          and all(v["monotone_decreasing"] for v in ridge.values()),
          {"n": len(ridge), "selected": sorted(set(v["selected_lambda"] for v in ridge.values()))})
    check("V09", "audit reports ridge grid-boundary status and positive lambda=1000 margins",
          audit.get("key_findings", {}).get("ridge_selected_lambda_1000_count") == 12
          and audit.get("key_findings", {}).get("ridge_total_count") == 12
          and audit.get("key_findings", {}).get("ridge_grid_boundary_effect") is True
          and len(audit.get("key_findings", {}).get("ridge_margin_1000_minus_100", {})) == 12
          and all(float(x) > 0 for x in audit["key_findings"]["ridge_margin_1000_minus_100"].values()),
          {"min_margin": min(float(x) for x in audit["key_findings"]["ridge_margin_1000_minus_100"].values())})
    svd = audit.get("ridge_weight_svd", {})
    conds = [v["cond"] for v in svd.values()]
    check("V10", "ridge weight SVD diagnostics complete (12 rank-128 weight matrices) and summary matches",
          len(svd) == 12 and all(v["rank"] == 128 for v in svd.values())
          and abs(min(conds) - audit["key_findings"]["ridge_weight_svd_condition"]["condition_number_min"]) < 1e-6
          and abs(max(conds) - audit["key_findings"]["ridge_weight_svd_condition"]["condition_number_max"]) < 1e-6,
          {"condition_min": min(conds), "condition_max": max(conds)})

    # MLP audit.
    mlp = audit.get("mlp_predictors", {})
    best0_keys = sorted(k for k, v in mlp.items() if v["best_epoch"] == 0)
    check("V11", "MLP predictor histories: 12/12 saved best matches history argmin; epoch-0 best semantics documented",
          len(mlp) == 12 and all(v["checkpoint_matches_argmin"] for v in mlp.values())
          and sum(v["best_epoch"] == 0 for v in mlp.values()) == 6
          and best0_keys == audit["key_findings"]["mlp_predictor_best_epoch0_keys"]
          and len(audit["key_findings"]["mlp_predictor_best_epoch0_keys"]) == 6
          and all(v["n_epochs"] >= 1 and v["best_epoch"] >= 0 for v in mlp.values()),
          {"best_epoch0_keys": best0_keys, "best_epochs": [v["best_epoch"] for v in mlp.values()]})
    check("V12", "secondary remaining classifiers/probes epoch-zero counts and model counts match audit",
          audit["mlp_remaining_classifiers_summary"]["n_models"] == 24
          and audit["mlp_remaining_classifiers_summary"]["n_best_epoch0"] == 2
          and audit["probes_summary"]["n_models"] == 12
          and audit["probes_summary"]["n_best_epoch0"] == 5,
          {"remaining": {k: v for k, v in audit["mlp_remaining_classifiers_summary"].items() if k != "models"},
           "probes": {k: v for k, v in audit["probes_summary"].items() if k != "models"}})

    # Localization audit consistency with public CMJ-0C2 results.
    pub = json.loads((PAPER_B / "cmj0c2" / "CMJ_0C2_VALIDATION_RESULTS.json").read_text())
    loc_audit = audit.get("localization_decomposition", {})
    loc_ok = True
    loc_mismatch = []
    for pol in POLICIES_LOC:
        for cond in CONDITIONS:
            a = loc_audit.get(pol, {}).get("conditions", {}).get(cond)
            p = pub.get("localization", {}).get(pol, {}).get("conditions", {}).get(cond)
            if a is None or p is None:
                loc_ok = False
                loc_mismatch.append((pol, cond, "missing"))
                continue
            pairs = [("correct", "correct_localization"), ("missed", "missed_detection"), ("wrong", "wrong_modality_intervention"),
                     ("detected", "detected_rate")]
            for ak, pk in pairs:
                if abs(a[ak] - p[pk]["point_estimate"]) > 1e-9:
                    loc_ok = False
                    loc_mismatch.append((pol, cond, ak, a[ak], p[pk]["point_estimate"]))
            if abs(a["correct"] + a["missed"] + a["wrong"] - 1.0) > 1e-6:
                loc_ok = False
                loc_mismatch.append((pol, cond, "partition_sum", a["correct"] + a["missed"] + a["wrong"]))
        fp_ok = abs(loc_audit.get(pol, {}).get("clean_false_positive", -1) - pub["localization"][pol]["clean_false_positive"]["point_estimate"]) <= 1e-9
        if not fp_ok:
            loc_ok = False
            loc_mismatch.append((pol, "clean_fp"))
    check("V13", "localization decomposition matches public CMJ-0C2 results and partitions sum to 1",
          loc_ok, loc_mismatch[:10])
    kf = audit.get("key_findings", {}).get("localization_failure_decomposition", {})
    lrr = loc_audit["residual_ridge"]["conditions"]["EEG_noise"]
    p_noise = pub["localization"]["residual_ridge"]["conditions"]["EEG_noise"]
    check("V14", "localization failure shares correctly identify missed-detection dominance for EEG_noise",
          abs(lrr["missed"] - p_noise["missed_detection"]["point_estimate"]) < 1e-9
          and abs(lrr["wrong"] - p_noise["wrong_modality_intervention"]["point_estimate"]) < 1e-9
          and lrr["missed"] > lrr["wrong"] > 0
          and abs(kf["residual_ridge_EEG_noise_missed_detection_fraction"] - lrr["missed"]) < 1e-9
          and abs(kf["residual_ridge_EEG_noise_wrong_modality_fraction"] - lrr["wrong"]) < 1e-9
          and abs(kf["residual_ridge_EEG_noise_missed_share_of_failures"] - round(lrr["missed"] / (1.0 - lrr["correct"]), 6)) < 1e-9
          and abs(kf["residual_ridge_EEG_noise_wrong_modality_share_of_failures"] - round(lrr["wrong"] / (1.0 - lrr["correct"]), 6)) < 1e-9,
          {"EEG_noise_missed": lrr["missed"], "EEG_noise_wrong": lrr["wrong"]})

    # Protocol proposal structure and counts.
    check("V15", "protocol status is draft proposal not frozen; preparation-only; execution unauthorized",
          proto.get("schema") == "cmj0c3-protocol-proposal-v1"
          and proto.get("status") == "DRAFT_PROPOSAL_NOT_FROZEN_AWAITING_RESEARCHER_APPROVAL"
          and proto.get("preparation_only") is True and proto.get("execution_authorized") is False,
          {"status": proto.get("status"), "preparation_only": proto.get("preparation_only"),
           "execution_authorized": proto.get("execution_authorized")})
    corp = proto.get("corruptions", {})
    breakdown = corp.get("total_condition_count_breakdown", {})
    newc = corp.get("new_corruptions", {})
    check("V16", "protocol defines arms C0-C5 and all six corruption families with exact counts",
          list(proto.get("arms", {}).keys()) == ARM_IDS
          and len(corp.get("existing_corruptions", {}).get("conditions", [])) == 8
          and len(corp.get("existing_corruptions", {}).get("conditions", [])) == breakdown.get("existing")
          and len(newc.get("channel_permutation", {}).get("conditions", [])) == 3 == breakdown.get("channel_permutation")
          and len(newc.get("temporal_desynchronization", {}).get("conditions", [])) == 16 == breakdown.get("temporal_desynchronization")
          and len(newc.get("same_subject_epoch_substitution", {}).get("conditions", [])) == 8 == breakdown.get("same_subject_epoch_substitution")
          and len(newc.get("gradual_gain_drift", {}).get("conditions", [])) == 12 == breakdown.get("gradual_gain_drift")
          and len(newc.get("band_limited_interference", {}).get("conditions", [])) == 12 == breakdown.get("band_limited_interference")
          and breakdown.get("total") == 59 == corp.get("total_conditions"),
          {"arms": list(proto.get("arms", {}).keys()), "breakdown": breakdown, "total": corp.get("total_conditions")})
    required_op_fields = ["operator", "severity_levels", "marginal_statistics_checks", "conditions"]
    ops_ok = all(all(k in newc.get(name, {}) and newc[name][k] for k in required_op_fields) for name in
                 ["channel_permutation", "temporal_desynchronization", "same_subject_epoch_substitution",
                  "gradual_gain_drift", "band_limited_interference"])
    check("V17", "each proposed corruption specifies operator, severities, conditions and marginal-statistics checks", ops_ok)
    check("V18", "protocol gates define proposed exploratory gates D3/L3/I3/E3/S3 and quality-insensitive suite Q=27",
          all(g in proto.get("gates", {}).get("proposed_exploratory_gates", {}) for g in ["D3", "L3", "I3", "E3", "S3"])
          and len(proto["gates"]["quality_insensitive_suite_Q"]["conditions"]) == 27
          and proto["gates"]["quality_insensitive_suite_Q"]["count"] == 27
          and len(set(proto["gates"]["quality_insensitive_suite_Q"]["conditions"])) == 27
          and all(c in proto["gates"]["quality_insensitive_suite_Q"]["conditions"]
                  for c in newc["channel_permutation"]["conditions"] + newc["temporal_desynchronization"]["conditions"] + newc["same_subject_epoch_substitution"]["conditions"]),
          {"Q_count": len(proto["gates"]["quality_insensitive_suite_Q"]["conditions"]),
           "gates": list(proto.get("gates", {}).get("proposed_exploratory_gates", {}).keys())})
    dec = proto.get("unresolved_decisions", {})
    bad_dec = {k: v.get("status") for k, v in dec.items() if v.get("status") != "UNRESOLVED_PENDING_RESEARCHER_APPROVAL" or not v.get("why_unresolved") or not v.get("alternatives")}
    check("V19", "all 12 unresolved decisions present and none silently resolved",
          set(dec.keys()) == EXPECTED_UNRESOLVED and len(dec) == 12
          and proto.get("unresolved_decision_count") == 12 and proto.get("all_decisions_unresolved") is True
          and not bad_dec, {"count": len(dec), "bad": bad_dec})
    res = proto.get("resources", {})
    prep_a = res.get("preparation_actual", {})
    caps = res.get("proposed_execution_caps", {})
    proj = res.get("proposed_execution_projection", {})
    proj_ok = (
        prep_a.get("gpu_hours") == 0.0 and prep_a.get("new_dataset_acquisition_bytes") == 0
        and 0 <= prep_a.get("cpu_core_hours_conservative_accounting", 1) <= prep_a.get("cpu_core_hours_cap", 0)
        and caps.get("max_concurrent_gpus") == 2 and caps.get("aggregate_gpu_hours_max") == 2.0
        and caps.get("cpu_core_hours_max") == 8.0 and caps.get("storage_bytes_max") == 2000000000
        and caps.get("new_dataset_acquisition_bytes") == 0
        and proj["gpu_hours"] <= 0.8 * caps["aggregate_gpu_hours_max"]
        and proj["cpu_core_hours"] <= 0.8 * caps["cpu_core_hours_max"]
        and proj["storage_bytes"] <= 0.8 * caps["storage_bytes_max"]
        and proj["max_concurrent_gpus_planned"] <= caps["max_concurrent_gpus"]
        and abs(proj["projected_fraction_of_caps"]["gpu_hours"] - proj["gpu_hours"] / caps["aggregate_gpu_hours_max"]) < 1e-9
        and abs(proj["projected_fraction_of_caps"]["storage_bytes"] - proj["storage_bytes"] / caps["storage_bytes_max"]) < 1e-9
    )
    check("V20", "preparation accounting and proposed execution caps/projection satisfy 80% rule", proj_ok,
          {"preparation": prep_a, "caps": caps, "projection": proj})
    check("V21", "ridge-grid expansion is explicitly separate from reliability comparisons with its own decision",
          proto.get("ridge_grid_expansion_separate", {}).get("status") == "SEPARATE_SOURCE_ONLY_SUBSTUDY_NOT_PART_OF_RELIABILITY_COMPARISONS"
          and proto["ridge_grid_expansion_separate"].get("pending_decision") == "RIDGEGRID-01"
          and "RIDGEGRID-01" in dec,
          proto.get("ridge_grid_expansion_separate", {}).get("status"))
    mandatory_gates = proto.get("gates", {}).get("mandatory_verification_gates", [])
    check("V22", "verification plan includes profile-first, label-free score freeze, independent replay, private-data guards and stop state",
          all(k in proto.get("verification_plan", {}) for k in ["pre_freeze", "during_execution", "independent_replay", "git_and_private"])
          and len(mandatory_gates) == 5
          and all(prefix in " ".join(mandatory_gates) for prefix in ["P0", "P1", "P2", "P3", "P4"])
          and "P0" in mandatory_gates[0] and "P4" in mandatory_gates[-1]
          and "80%" in mandatory_gates[0],
          {"plan_keys": list(proto.get("verification_plan", {}).keys()),
           "mandatory_gates": mandatory_gates})

    # Document cross-consistency.
    combined_dec_ok = all(did in texts["protocol_md"] and did in texts["gap_md"] for did in EXPECTED_UNRESOLVED)
    check("V23", "protocol proposal MD and gap report enumerate all 12 unresolved decisions",
          combined_dec_ok and "DRAFT_PROPOSAL_NOT_FROZEN_AWAITING_RESEARCHER_APPROVAL" in texts["protocol_md"]
          and "UNRESOLVED_PENDING_RESEARCHER_APPROVAL" in texts["gap_md"]
          and all(a in texts["protocol_md"] for a in ARM_IDS),
          {"all_decision_ids_present": combined_dec_ok})
    check("V24", "documents include required quantitative audit findings and concepts",
          "12/12" in texts["audit_md"] and "λ = 1000" in texts["audit_md"]
          and "0.976303" in texts["audit_md"] and "0.638021" in texts["audit_md"]
          and "epoch 0" in texts["audit_md"].lower()
          and "common-mode" in texts["math_md"].lower()
          and "block-sparse" in texts["math_md"].lower()
          and "covariance" in texts["math_md"].lower()
          and "counterexample" in texts["math_md"].lower()
          and "physiological disagreement" in texts["math_md"].lower()
          and "identifiability" in texts["math_md"].lower()
          and "10.1016/j.jprocont.2004.10.005" in texts["lit_md"]
          and "2609.16314" in texts["lit_md"]
          and "github.com/pliang279/MultiBench" in texts["lit_md"],
          {"audit_numbers": True})
    prov = proto.get("provenance", {})
    file_hashes = {
        "historical_audit_sha256": sha256_file(required["audit_json"]),
        "literature_review_sha256": sha256_file(required["lit_md"]),
        "mathematical_analysis_sha256": sha256_file(required["math_md"]),
    }
    check("V25", "protocol provenance hashes match current supporting documents",
          all(prov.get(k) == v for k, v in file_hashes.items()), {"provenance": prov, "actual": file_hashes})

    # Public-safety scan and artifact inventory.
    forbidden_tokens = ["/" + "panfs", "acmmm" + "-data/", "source_train" + "_embeddings", "validation_arm" + "_logits", "validation_detection" + "_ratios"]
    known_allowed = {
        "CMJ_0C3_HISTORICAL_AUDIT.json", "CMJ_0C3_HISTORICAL_AUDIT.md",
        "CMJ_0C3_LITERATURE_REVIEW.md", "CMJ_0C3_MATHEMATICAL_ANALYSIS.md",
        "CMJ_0C3_PROTOCOL_PROPOSAL.json", "CMJ_0C3_PROTOCOL_PROPOSAL.md",
        "CMJ_0C3_GAP_REPORT.md", "verify_cmj0c3_preparation.py",
    }
    if Path(args.out).resolve().parent == HERE.resolve():
        known_allowed.add(Path(args.out).name)
    files = sorted(p for p in HERE.iterdir() if p.is_file())
    unexpected = [p.name for p in files if p.name not in known_allowed]
    symlinks = [p.name for p in files if p.is_symlink()]
    leaks = {}
    for p in files:
        if p.suffix in {".json", ".md", ".py", ".txt"} and p.name not in {Path(args.out).name, Path(__file__).name}:
            txt = p.read_text(errors="ignore")
            found = [tok for tok in forbidden_tokens if tok in txt]
            if found:
                leaks[p.name] = found
    check("V26", "public-safety scan: only allowed public artifacts, no symlinks/private paths/raw feature names",
          not unexpected and not symlinks and not leaks,
          {"unexpected": unexpected, "symlinks": symlinks, "leaks": leaks, "files": [p.name for p in files]})
    check("V27", "audit JSON is public-safe aggregate evidence and contains no private path/data identifiers",
          all(tok not in required["audit_json"].read_text() for tok in forbidden_tokens)
          and all(isinstance(v, dict) and "state_dict" not in v for v in [audit]),
          {"audit_json_bytes": required["audit_json"].stat().st_size})

    elapsed = time.perf_counter() - t0
    # Public artifact hashes for receipt (excluding receipt itself).
    artifact_hashes = {p.name: sha256_file(p) for p in files if p.name != Path(args.out).name}
    public_bytes_excl_receipt = sum(p.stat().st_size for p in files if p.name != Path(args.out).name)
    receipt = {
        "schema": "cmj0c3-preparation-verification-v1",
        "stage": "CMJ-0C3-P — Structured Cross-Modal Reliability Qualification (preparation only)",
        "status": "VERIFIED_PREPARATION_ONLY_AWAITING_RESEARCHER_APPROVAL",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_head_expected": EXPECTED_BASE_HEAD,
        "preparation_only": True,
        "execution_authorized": False,
        "verification_scope": {
            "public_artifacts_only": True,
            "real_data_accessed": False,
            "feature_extraction_performed": False,
            "predictor_refitting_performed": False,
            "validation_scoring_performed": False,
            "gpu_hours": 0.0,
            "new_dataset_acquisition_bytes": 0,
            "cpu_core_hours_conservative_accounting": 0.1,
            "cpu_core_hours_cap": 0.5,
            "verification_script_elapsed_seconds": round(elapsed, 4),
            "public_artifact_bytes_excluding_receipt": public_bytes_excl_receipt,
        },
        "check_count": len(checks),
        "failure_count": sum(1 for c in checks if not c["passed"]),
        "all_checks_passed": all(c["passed"] for c in checks),
        "checks": checks,
        "key_verified_facts": {
            "historical_gates": audit.get("historical_gates"),
            "ridge_selected_lambda_1000_count": 12,
            "mlp_predictor_checkpoint_matches_argmin_count": 12,
            "mlp_predictor_best_epoch0_count": 6,
            "proposed_conditions_total": 59,
            "quality_insensitive_suite_Q_count": 27,
            "unresolved_decision_count": 12,
            "unresolved_decision_ids": sorted(dec.keys()),
            "proposed_execution_caps": caps,
            "proposed_execution_projection": {"gpu_hours": proj["gpu_hours"], "cpu_core_hours": proj["cpu_core_hours"],
                                               "storage_bytes": proj["storage_bytes"], "max_concurrent_gpus_planned": proj["max_concurrent_gpus_planned"]},
            "stop_state": "Stop for researcher approval; do not initiate CMJ-0C3-E, CMJ-0M or CMJ-1."
        },
        "public_artifact_hashes_excluding_receipt": artifact_hashes,
        "supporting_document_hashes": file_hashes,
    }
    out_path = Path(args.out)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"status": receipt["status"], "check_count": receipt["check_count"],
                      "failure_count": receipt["failure_count"], "all_checks_passed": receipt["all_checks_passed"],
                      "receipt": str(out_path)}, indent=2))


if __name__ == "__main__":
    main()
