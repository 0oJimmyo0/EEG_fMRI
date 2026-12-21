#!/usr/bin/env python3
"""Verify CMJ-0C3-H-E frozen protocol, amendments, action/gate formulas and code hashes before scoring."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
EXPECTED_BASE_HEAD = "5dc10c9033e3d92ad67d4b1b5fbaaf844ab9e764"
ORIGINAL_PROTOCOL_SHA256 = "25a10688e4e66d4103407317422142c823bde17e0f814fca211e955807415b7d"
V2_PROTOCOL_SHA256 = "3ff5f604c2e069ffa180417357cd4f26a51dc97bde4eb2df21dcc3eff136dd33"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(HERE / "CMJ_0C3H_PROTOCOL_FROZEN_V2_1.json"))
    ap.add_argument("--out", default=str(HERE / "CMJ_0C3H_PROTOCOL_FREEZE_VERIFICATION_V2_1.json"))
    args = ap.parse_args()
    checks = []

    def check(cid, desc, ok, detail=None):
        checks.append({"id": cid, "description": desc, "passed": bool(ok), "detail": detail})
        if not ok:
            raise AssertionError(f"FAILED {cid}: {desc} :: {detail}")

    pp = Path(args.protocol)
    proto = json.loads(pp.read_text())
    check("P01", "re-frozen protocol V2.1 schema/status/base head/superseded V2 hash and action-logit freeze binding correct",
          proto.get("schema") == "cmj0c3h-protocol-frozen-v2-1"
          and proto.get("status") == "FROZEN_BEFORE_ACTION_LOGIT_SCORING"
          and proto.get("base_head") == EXPECTED_BASE_HEAD
          and proto.get("supersedes_protocol_sha256") == V2_PROTOCOL_SHA256
          and proto.get("action_logits_frozen_under_protocol_sha256") == V2_PROTOCOL_SHA256
          and proto.get("original_protocol_sha256") == ORIGINAL_PROTOCOL_SHA256,
          {"schema": proto.get("schema"), "status": proto.get("status"), "base_head": proto.get("base_head"),
           "supersedes_protocol_sha256": proto.get("supersedes_protocol_sha256"),
           "action_logits_frozen_under_protocol_sha256": proto.get("action_logits_frozen_under_protocol_sha256"),
           "original_protocol_sha256": proto.get("original_protocol_sha256")})
    bad_code = {rel: {"expected": h, "actual": sha(REPO / rel) if (REPO / rel).is_file() else None}
                for rel, h in proto.get("code_hashes", {}).items()
                if not (REPO / rel).is_file() or sha(REPO / rel) != h}
    check("P02", "all frozen code hashes match files", not bad_code, {"n_code_hashes": len(proto.get("code_hashes", {})), "bad": bad_code})
    exp_actions = ["source_only"]
    for m in ["EEG", "EOG", "EMG", "ECG"]:
        exp_actions += [f"mask__{m}", f"full_replace__{m}", f"partial__{m}__a025", f"partial__{m}__a050", f"partial__{m}__a075"]
    acts = proto.get("action_space", {}).get("primary_unique_actions", [])
    check("P03", "21 unique primary actions and canonical order/tie rule frozen",
          acts == exp_actions and len(set(acts)) == 21
          and proto["action_space"].get("primary_unique_action_count") == 21
          and "canonical" in proto["action_space"].get("tie_rule", "").lower()
          and proto["action_space"].get("external_reference_actions") == ["mean_impute__EEG", "mean_impute__EOG", "mean_impute__EMG", "mean_impute__ECG"],
          {"n": len(acts)})
    formulas = proto.get("formulas", {})
    check("P04", "exact formulas frozen for observed latent, mask, ridge replacement, partial blend, mean reference, CE loss and metrics",
          all(k in formulas for k in ["observed_latent_reconstruction", "mask", "full_replace", "partial_blend", "mean_impute_reference",
                                       "natural_log_ce", "primary_f1", "bootstrap", "interior_retention_task_utility"])
          and "(1-alpha)" in formulas["partial_blend"].replace("α", "alpha")
          and "nats" in formulas["natural_log_ce"].lower()
          and "zero_division=0" in formulas["primary_f1"],
          {"formula_keys": list(formulas.keys())})
    sel = proto.get("selection_procedure", {})
    check("P05", "leave-one-participant-out CFFA/interior selection, global procedure, no post hoc condition exclusions and fold-dependence disclosure frozen",
          "19" in sel.get("cffa", "") and "excluded participant" in sel.get("cffa", "")
          and "12 interior" in sel.get("interior_cffa", "").lower()
          and "max(Source-Only, full_replace_m" in sel.get("interior_cffa", "")
          and sel.get("no_condition_exclusions") is True
          and "identical" in sel.get("global_selection_procedure", "").lower()
          and "overlap" in sel.get("crossfit_dependence_disclosure", "").lower()
          and "fixed-selected-action" in sel.get("same_cohort_bootstrap_distinction", "").lower()
          and "selection-recomputed" in sel.get("same_cohort_bootstrap_distinction", "").lower()
          and "participant" in sel.get("aggregation", "").lower() and "seed" in sel.get("aggregation", "").lower(),
          {"keys": list(sel.keys())})
    orc = proto.get("oracles", {})
    check("P06", "separate pointwise CE, stream-global CE and stream-global Macro-F1 oracles; label oracle not deployable; corruption oracle not upper bound",
          "pointwise" in orc.get("pointwise_ce_oracle", "").lower()
          and "stream-global" in orc.get("stream_global_ce_oracle", "").lower()
          and "Macro-F1" in orc.get("stream_global_macrof1_oracle", "")
          and "zero_division=0" in orc.get("stream_global_macrof1_oracle", "")
          and "distinct" in orc.get("ce_vs_macrof1_distinction", "").lower()
          and "not deployable" in orc.get("label_oracle_status", "").lower()
          and "not a theoretical upper bound" in orc.get("corruption_oracle_status", "").lower()
          and "known synthetic corruption" in orc.get("corruption_oracle_definition", "").lower(),
          {"oracle_keys": list(orc.keys())})
    gates = proto.get("scientific_gates", {})
    check("P07", "scientific gates H1-H4 exact rules frozen",
          gates.get("H1", "").startswith("Cross-fitted fixed-action selection") and ">=0.03" in gates.get("H1", "")
          and "95% CI lower >0" in gates.get("H1", "") and "equal-weight across 8 corruptions" in gates.get("H1", "")
          and gates.get("H2", "").startswith("Cross-fitted interior interpolation") and ">=0.03" in gates.get("H2", "")
          and "max(Source-Only, full_replace_m" in gates.get("H2", "") and "equal-weight across 8 corruptions" in gates.get("H2", "")
          and gates.get("H3", "").startswith("Stream-global Macro-F1 label oracle") and "diagnostic only" in gates.get("H3", "")
          and "cross-fitted fixed-action selection CFFA" in gates.get("H3", "") and ">=0.03" in gates.get("H3", "")
          and gates.get("H4", "").startswith("Clean preservation constraint") and "<=0.01" in gates.get("H4", "")
          and "quality-guided ridge" in gates.get("H4", "") and "cross-fitted fixed-action selection" in gates.get("H4", "")
          and "ORACLE_ONLY_HEADROOM — PRACTICAL OPPORTUNITY_NOT_QUALIFIED" in gates.get("classification_rule", "")
          and "Pointwise label-oracle gains alone cannot qualify practical method development" in gates.get("pointwise_warning", ""),
          {"gates": list(gates.keys())})
    am = proto.get("amendments_applied", {})
    check("P08", "all approved amendments explicitly recorded (21 actions/raw blend/frozen ridge, three oracles, CFFA, global procedure, bootstrap dependence, retention interpretation, deferred ridge-grid, pointwise warning)",
          len(am) >= 8
          and any("21 unique" in v for v in am.values())
          and any("pointwise" in v.lower() and "stream-global" in v.lower() and "macro" in v.lower() for v in am.values())
          and any("leave-one-participant-out" in v.lower() for v in am.values())
          and any("no post hoc" in v.lower() for v in am.values())
          and any("overlap" in v.lower() or "dependence" in v.lower() for v in am.values())
          and any("selection-recomputed" in v.lower() for v in am.values())
          and any("private-information" in v.lower() or "task utility" in v.lower() for v in am.values())
          and any("defer" in v.lower() and "ridge-grid" in v.lower() for v in am.values())
          and any("cannot qualify practical" in v.lower() for v in am.values()),
          {"keys": list(am.keys())})
    res = proto.get("resources", {})
    caps = res.get("caps", {})
    check("P09", "amended resource caps/profile-first stop rule frozen (private cap 1,000,000,000 B; 80% threshold 800,000,000 B), other caps unchanged",
          caps.get("gpu_hours") == 0.0 and caps.get("cpu_core_hours") == 0.25
          and caps.get("private_storage_bytes") == 1000000000 and caps.get("public_soft_cap_bytes") == 2000000
          and caps.get("new_dataset_acquisition_bytes") == 0
          and "0.20" in res.get("profile_stop_rule", "") and "800" in res.get("profile_stop_rule", "")
          and "1,000,000,000" in res.get("profile_stop_rule", "")
          and "80%" in res.get("profile_stop_rule", "") and "cumulative" in res.get("profile_stop_rule", "").lower()
          and "previous failed" in res.get("profile_stop_rule", "").lower()
          and "no silent coverage reductions" in res.get("profile_stop_rule", "").lower(),
          {"caps": caps, "stop_rule": res.get("profile_stop_rule")})
    hist_bad = {rel: h for rel, h in proto.get("historical_artifact_hashes", {}).items()
                if not (REPO / rel).is_file() or sha(REPO / rel) != h}
    check("P10", "historical artifacts preserved/hashes verified and checkpoint hashes present",
          not hist_bad and len(proto.get("checkpoint_hashes", {})) == 3, {"historical_bad": hist_bad})
    check("P11", "proposal defaults approval/ridge-grid deferral and no refit/feature extraction/no new scoring safeguards recorded",
          "deferred" in proto.get("ridge_grid_expansion", "").lower() and "no refitting" in proto.get("ridge_grid_expansion", "").lower()
          and "labels_loaded_before_freeze" in proto.get("safeguards", {}).get("freeze_order", "").lower()
          and "history" in proto.get("safeguards", {}).get("historical_preservation", "").lower()
          and "no private" in proto.get("safeguards", {}).get("private_data", "").lower(),
          {"safeguards": list(proto.get("safeguards", {}).keys())})
    pa = proto.get("parity_amendment", {})
    check("P12", "approved V2 historical numerical parity amendment recorded fully (allclose atol=1e-5 rtol=1e-6 equal_nan False, global max_abs<=3e-5, exact argmax, shapes/ordering/finite, per-group max/mean/percentile, normalized violations, root-cause verification, historical-only scope)",
          pa.get("applies_exclusively_to") == "historical_CPU_vs_GPU_logit_comparisons"
          and pa.get("allclose_atol") == 1e-5 and pa.get("allclose_rtol") == 1e-6
          and pa.get("equal_nan") is False and pa.get("global_max_abs_limit") == 3e-5
          and pa.get("require_exact_argmax_parity") is True
          and pa.get("require_identical_shapes_and_ordering") is True
          and pa.get("require_all_logits_finite") is True
          and pa.get("require_per_group_max_mean_percentile_errors") is True
          and pa.get("require_normalized_tolerance_violation_counts") is True
          and pa.get("require_independent_numerical_root_cause_verification") is True
          and pa.get("all_other_tolerances_and_requirements_unchanged") is True,
          {"parity_amendment": pa})
    sa = proto.get("storage_amendment", {})
    check("P13", "approved V2 private storage amendment recorded fully (cap 1,000,000,000 B; 800,000,000 B 80% threshold; preserve failed evidence; filesystem capacity/quota/cumulative peak incl temp; other caps unchanged) and amendment file hash-bound",
          sa.get("previous_private_storage_cap_bytes") == 500000000
          and sa.get("private_storage_cap_bytes") == 1000000000
          and sa.get("profiling_80pct_threshold_bytes") == 800000000
          and sa.get("preserve_failed_arrays_logs_protocol_hashes_receipts_unchanged") is True
          and sa.get("no_compression_or_deletion_required") is True
          and sa.get("verify_filesystem_capacity_quota_cumulative_peak_including_temp") is True
          and sa.get("all_other_resource_limits_unchanged") is True
          and (REPO / proto.get("amendment_v2_file", "")).is_file()
          and sha(REPO / proto.get("amendment_v2_file", "")) == proto.get("amendment_v2_sha256"),
          {"storage_amendment": sa, "amendment_file": proto.get("amendment_v2_file"),
           "amendment_sha256": proto.get("amendment_v2_sha256")})
    fix = proto.get("implementation_fix", {})
    check("P14", "documented pre-analysis implementation fix V2.1 recorded (interior CFFA numpy indexing bug fixed in analyzer and independent replay; no methodology change; action logits already frozen under V2 preserved; failed logs preserved)",
          fix.get("fix_version") == "v2.1"
          and fix.get("scope") == "pre_analysis_implementation_correctness_fix_only_no_scientific_methodology_change"
          and fix.get("analyzer_interior_selection_fix") == "F[interior_idx, sti, sdi, mask] -> F[interior_idx, sti, sdi][:, mask] (intended 12-action selection over 19 training participants)"
          and fix.get("independent_replay_interior_selection_fix") == "F[int_idx, sti, sdi, msk] -> F[int_idx, sti, sdi][:, msk] (same intended selection)"
          and fix.get("action_logits_frozen_before_fix") is True
          and fix.get("action_logits_freeze_receipt_sha256") == proto.get("action_logits_freeze_receipt_sha256")
          and fix.get("no_scientific_methodology_change") is True
          and fix.get("failed_analyzer_logs_preserved") is True
          and (REPO / proto.get("implementation_fix_file", "")).is_file()
          and sha(REPO / proto.get("implementation_fix_file", "")) == proto.get("implementation_fix_sha256"),
          {"implementation_fix": fix, "fix_file": proto.get("implementation_fix_file"),
           "fix_sha256": proto.get("implementation_fix_sha256")})
    receipt = {
        "schema": "cmj0c3h-protocol-freeze-verification-v2-1",
        "status": "VERIFIED_PROTOCOL_FROZEN_BEFORE_ACTION_LOGIT_SCORING",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol_sha256": sha(pp),
        "check_count": len(checks), "failure_count": sum(1 for c in checks if not c["passed"]),
        "all_checks_passed": all(c["passed"] for c in checks), "checks": checks,
    }
    Path(args.out).write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"status": receipt["status"], "protocol_sha256": receipt["protocol_sha256"],
                      "check_count": receipt["check_count"], "failure_count": receipt["failure_count"]}, indent=2))


if __name__ == "__main__":
    main()
