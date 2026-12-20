#!/usr/bin/env python3
"""Independent resolution check for CMJ-0B final protocol freeze (no data access)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

DECISION_IDS = [
    "ARCH-01", "ARCH-02", "ARCH-03", "ARCH-04", "TRAIN-01", "TRAIN-02", "TRAIN-03", "TRAIN-04",
    "PREP-01", "PREP-02", "PREP-03", "PREP-04", "PREP-05", "PREP-06", "ADAPT-01", "ADAPT-02",
    "ADAPT-03", "ADAPT-04", "REGIME-01", "CORR-01", "CORR-02", "CORR-03", "CORR-04",
    "METRIC-01", "METRIC-02", "METRIC-03", "METRIC-04", "DIAG-01", "GATE-01",
]


def independent_param_count():
    def conv(cin, cout, k, bias=False):
        return cin * cout * k + (cout if bias else 0)
    branches = {}
    for name, cin in [("EEG", 4), ("EOG", 2), ("EMG", 1), ("ECG", 1)]:
        p = conv(cin, 32, 15) + 2 * 32
        p += conv(32, 32, 5) + 2 * 32 + conv(32, 32, 5) + 2 * 32 + conv(32, 32, 1) + 2 * 32
        p += conv(32, 64, 5) + 2 * 64 + conv(64, 64, 5) + 2 * 64 + conv(32, 64, 1) + 2 * 64
        p += conv(64, 128, 5) + 2 * 128 + conv(128, 128, 5) + 2 * 128 + conv(64, 128, 1) + 2 * 128
        branches[name] = p
    fusion = 4 * (128 * 32 + 32 + 32 * 1)
    classifier = 128 * 5 + 5
    return {"branches": branches, "fusion": fusion, "classifier": classifier, "total": sum(branches.values()) + fusion + classifier}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(Path(__file__).resolve().with_name("CMJ_0B_PROTOCOL_FROZEN.json")))
    ap.add_argument("--partition-manifest", default=str(Path(__file__).resolve().parent.parent / "cmj0a/HMC_FROZEN_PARTITION_MANIFEST.json"))
    ap.add_argument("--output", default=None)
    args = ap.parse_args()
    p = Path(args.protocol)
    d = json.loads(p.read_text())
    checks = []; failures = []

    def check(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            failures.append(f"{name}: {detail}")

    check("schema_status", d.get("schema") == "cmj0b-protocol-frozen-v1" and d.get("protocol_status") == "FROZEN_RESEARCHER_APPROVED_AMENDMENTS_RESOLVED", str(d.get("protocol_status")))
    check("researcher_approved", d.get("approval", {}).get("researcher_approved") is True and d.get("approval", {}).get("real_data_execution_authorized_after_freeze") is True, str(d.get("approval")))
    resolved = d.get("resolved_decision_ids", {})
    check("all_29_decision_ids_resolved", sorted(resolved) == sorted(DECISION_IDS) and all(isinstance(resolved[k], str) and len(resolved[k]) > 20 for k in DECISION_IDS), f"count={len(resolved)}")
    pm = Path(args.partition_manifest)
    check("partition_manifest_hash", hashlib.sha256(pm.read_bytes()).hexdigest() == d["dataset_partition"]["partition_manifest_sha256"] == "d530c490162761aaccf1cd9abd71f9613f639dc1848527a1f9aed5c63e5c9d07", hashlib.sha256(pm.read_bytes()).hexdigest())
    check("partition_counts", d["dataset_partition"]["counts"] == {"source_train": 90, "validation": 20, "dev_test": 20, "sealed_final_test": 21} and d["dataset_partition"]["all_130_authorized_subjects_retained"] is True, str(d["dataset_partition"]["counts"]))
    pc = independent_param_count()
    frozen_pc = d["architecture"]["frozen_parameter_count"]
    check("parameter_count_independent", frozen_pc["total"] == pc["total"] == 727173 and frozen_pc["branches"] == pc["branches"] and frozen_pc["fusion"] == pc["fusion"] and frozen_pc["classifier"] == pc["classifier"], json.dumps(pc))
    check("architecture_fixed", d["architecture"]["branch_encoders"]["stem"]["kernel_size"] == 15 and d["architecture"]["branch_encoders"]["stem"]["stride"] == 5 and [b["out_channels"] for b in d["architecture"]["branch_encoders"]["residual_blocks"]] == [32, 64, 128] and d["architecture"]["fusion"]["classifier"] == "Linear(128,5,bias=True)", "stem/blocks/fusion")
    tr = d["training"]
    check("training_fixed", tr["optimizer"].startswith("AdamW") and tr["batch_size"] == 128 and tr["max_epochs"] == 30 and tr["early_stopping_patience"] == 7 and tr["seeds"] == [2027, 2028, 2029] and tr["gradient_clipping"]["max_norm"] == 5.0 and tr["retain_partial_batches"] is True, "AdamW/batch/epochs/patience/seeds/clip")
    pr = d["preprocessing"]
    check("preprocessing_fixed", pr["filter"]["bands_hz"] == {"EEG": [0.3, 35.0], "EOG": [0.3, 35.0], "EMG": [10.0, 45.0], "ECG": [0.5, 40.0]} and pr["resampling"]["up"] == 25 and pr["resampling"]["down"] == 64 and pr["resampling"]["output_samples"] == 3000 and pr["source_statistics"]["clip"] == [-20.0, 20.0], "bands/resample/stats")
    check("diagnostic_metadata_fixed", pr["diagnostic_metadata_raw"]["high_clipping_flag"].startswith("uint8 = raw_clipped_fraction >= 0.05") and "raw_max_adjacent_jump" in pr["diagnostic_metadata_raw"], "jump/clip metadata")
    check("cache_layout_fixed", "lzf" in pr["cache_layout"]["signals_dataset"].lower() and "separate from label files" in pr["cache_layout"]["signal_files"].lower(), pr["cache_layout"]["signal_files"])
    me = d["methods"]
    check("methods_only_allowed", me["allowed"] == ["Source-Only", "BN-Adapt", "Tent-PU"] and all(x not in me["allowed"] for x in ["CM-JEPA-TTA", "SIGReg adaptation", "SAR", "EATA", "READ", "ATTA"]), str(me["allowed"]))
    check("block_partial_policy", me["block_online"]["block_size_epochs"] == 16 and "retain all partial blocks" in me["block_online"]["final_partial_block_policy"], me["block_online"]["final_partial_block_policy"])
    sc = d["streams_corruption"]
    check("corruption_conditions_fixed", sc["conditions"]["primary_qualifying_conditions"] == ["EEG_dropout", "EEG_noise"] and len(sc["conditions"]["secondary_conditions"]) == 6 and sc["conditions"]["noise"]["operator"].find("sigma=3.0") >= 0, str(sc["conditions"]))
    check("corruption_seed_sha256", "cmj0b_noise_v1" in sc["noise_seed_law"] and "sha256" in sc["noise_seed_law"] and "cmj0b_shuffle_v1" in sc["shuffle_seed_law"], "SHA-256 seed laws")
    mi = d["metrics_inference"]
    check("bootstrap_fixed", mi["bootstrap"]["replicates"] == 10000 and mi["bootstrap"]["seed"] == 2030 and "PCG64(2030)" in mi["bootstrap"]["rng"] and mi["bootstrap"]["ci_method"].startswith("percentile"), str(mi["bootstrap"]))
    check("multiplicity_fixed", mi["multiplicity"]["primary_family_size"] == 6 and mi["multiplicity"]["secondary_family_size"] == 12 and "0.05/6" in mi["multiplicity"]["primary_adjusted_two_sided_level"], str(mi["multiplicity"]))
    check("metrics_convention_fixed", "classes present in each subject's ground truth" in mi["primary_metric"]["eligible_classes"] and mi["natural_saturation_diagnostic_slice"]["eligibility"].find(">= 0.01") >= 0, "primary/saturation")
    check("progression_gates_fixed", ">= 0.70" in mi["progression_gates"]["gate_1_source_competence"] and "<= -0.02" in mi["progression_gates"]["gate_3_failure_mechanism_any"][0] and "<= -0.02" in mi["progression_gates"]["gate_3_failure_mechanism_any"][1] and "EEG_dropout or EEG_noise" in mi["progression_gates"]["gate_3_failure_mechanism_any"][1], "thresholds")
    out = {"status": "VERIFIED" if not failures else "FAILED", "check_count": len(checks), "failure_count": len(failures), "failures": failures,
           "checks": checks, "protocol_sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "parameter_count": pc}
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
