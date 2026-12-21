#!/usr/bin/env python3
"""Verify CMJ-0C2 frozen protocol, role manifest, code/profile/fixture hashes and checkpoint provenance."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[2]
sys.path.insert(0, str(_HERE))
import cmj0c2_common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(_HERE / "CMJ_0C2_PROTOCOL_FROZEN.json"))
    ap.add_argument("--private-root", default="/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0c2")
    ap.add_argument("--public-output", default=str(_HERE / "CMJ_0C2_PROTOCOL_FREEZE_VERIFICATION.json"))
    ap.add_argument("--private-output", default=None)
    args = ap.parse_args()
    proto_path = Path(args.protocol); proto = json.loads(proto_path.read_text())
    priv = Path(args.private_root)
    checks = []; failures = []
    def check(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": str(detail)[:2000]})
        if not ok:
            failures.append(f"{name}: {str(detail)[:500]}")
    proto_sha = C.sha256_file(proto_path)
    check("schema_status", proto.get("schema") == "cmj0c2-protocol-frozen-v1"
          and proto.get("status") == "FROZEN_BEFORE_SOURCE_FEATURE_EXTRACTION_AND_PREDICTOR_FITTING",
          f"{proto.get('schema')}/{proto.get('status')}")
    required = ["stage", "base_head", "decision_resolution", "source_provenance", "data",
                "exact_hyperparameters", "candidate_models", "metric_formulas", "tie_rules",
                "gates", "resource_caps", "verification_plan", "code_hashes", "role_manifest",
                "profile_receipt", "fixture_receipt", "preparation_verification_v2",
                "historical_receipts", "execution_sequence"]
    missing = [k for k in required if k not in proto]
    check("required_sections", not missing, f"missing={missing}")
    # Decisions resolved 17/17 with amendments.
    dr = proto.get("decision_resolution", {})
    resolved = dr.get("resolved_decisions", {})
    check("all_17_decisions_resolved",
          dr.get("all_17_resolved") is True and sorted(resolved.keys()) == sorted([
              "SPLIT-01", "SEED-01", "FEAT-01", "PRED-01", "PRED-02", "PRED-03", "CTRL-01",
              "CAL-01", "CAL-02", "DET-01", "DET-02", "DET-03", "REC-01", "REC-GUIDE-01",
              "LAT-01", "SCR-01", "STAT-01"])
          and all(isinstance(v, dict) and v.get("resolved") is True for v in resolved.values()),
          f"n={len(resolved)}")
    amendments = dr.get("researcher_amendments", [])
    amend_text = " ".join(str(x) for x in amendments).lower()
    amend_checks = ["sklearn ridge", "ties favor larger", "±64", "synchronized donors", "clean-calibrated residual",
                    "no synthetic corruption supervision", "source-synthetic-supervised logistic",
                    "maximum score/threshold ratio", "localization accuracy", "384→256→5", "constant-signal kurtosis",
                    "held-out-clean-mean", "fit-source-mean", "participant-level", "tautology"]
    check("researcher_amendments_included",
          len(amendments) >= 9 and all(s in amend_text for s in amend_checks),
          f"n={len(amendments)} missing={[s for s in amend_checks if s not in amend_text]}")
    # Role manifest and partition isolation.
    rm_path = _HERE / "CMJ_0C2_ROLE_MANIFEST.json"; rm = json.loads(rm_path.read_text())
    check("role_manifest_hash", C.sha256_file(rm_path) == proto.get("role_manifest", {}).get("sha256")
          == rm.get("sha256", C.sha256_file(rm_path)), C.sha256_file(rm_path))
    manifest_path = _REPO / "acmmm/paper_b/cmj0a/HMC_FROZEN_PARTITION_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text())
    src_ids = sorted(manifest["partitions"]["source_train"]["subject_ids"])
    val_ids = sorted(manifest["partitions"]["validation"]["subject_ids"])
    sig_ids = set(manifest["partitions"]["sealed_final_test"]["subject_ids"])
    expected_roles = C.make_roles(src_ids)
    check("role_manifest_reconstructed_disjoint",
          rm["fit"] == expected_roles["fit"] and rm["select"] == expected_roles["select"]
          and rm["calibrate"] == expected_roles["calibrate"] and rm["validation"] == val_ids
          and len(rm["fit"]) == 54 and len(rm["select"]) == 18 and len(rm["calibrate"]) == 18 and len(val_ids) == 20
          and not (set(rm["fit"]) & set(rm["select"]) or set(rm["fit"]) & set(rm["calibrate"]) or set(rm["select"]) & set(rm["calibrate"]))
          and not (set(src_ids) & set(val_ids)) and not ((set(src_ids) | set(val_ids)) & sig_ids),
          f"counts fit={len(rm['fit'])} select={len(rm['select'])} calibrate={len(rm['calibrate'])} val={len(rm['validation'])}")
    # Checkpoint hashes.
    ckpt_bad = []
    for seed in C.SEEDS:
        p = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0b/checkpoints") / f"source_seed{seed}.pt"
        pe = proto["source_provenance"]["checkpoint_hashes"][str(seed)]
        if not p.is_file() or C.sha256_file(p) != pe["sha256"] or p.stat().st_size != int(pe["bytes"]):
            ckpt_bad.append(seed)
    check("checkpoint_hashes", not ckpt_bad, f"bad={ckpt_bad}")
    # Code hashes.
    bad_code = []
    for rel, h in proto.get("code_hashes", {}).items():
        p = _REPO / rel
        if not p.is_file() or C.sha256_file(p) != h:
            bad_code.append(rel)
    need_code = ["acmmm/paper_b/cmj0c2/cmj0c2_common.py", "acmmm/paper_b/cmj0c2/cmj0c2_train.py",
                 "acmmm/paper_b/cmj0c2/extract_embeddings.py", "acmmm/paper_b/cmj0c2/extract_quality_features.py",
                 "acmmm/paper_b/cmj0c2/fit_predictors.py", "acmmm/paper_b/cmj0c2/extract_supervised_source.py",
                 "acmmm/paper_b/cmj0c2/fit_supervised_detector.py", "acmmm/paper_b/cmj0c2/freeze_models.py",
                 "acmmm/paper_b/cmj0c2/score_validation.py", "acmmm/paper_b/cmj0c2/analyze_validation.py",
                 "acmmm/paper_b/cmj0c2/independent_replay.py", "acmmm/paper_b/cmj0c2/verify_cmj0c2_protocol.py",
                 "acmmm/paper_b/cmj0c2/profile_cmj0c2.py", "acmmm/paper_b/cmj0c2/make_cmj0c2_fixtures.py",
                 "acmmm/paper_b/cmj0c2/make_role_manifest.py", "acmmm/paper_b/cmj0c2/test_cmj0c2_core.py",
                 "acmmm/paper_b/cmj0b/model.py", "acmmm/paper_b/cmj0b/tta.py", "acmmm/paper_b/cmj0b/metrics.py",
                 "acmmm/paper_b/cmj0b/stream_engine.py", "acmmm/paper_b/cmj0b/cmj0b_access.py"]
    missing_code = [f for f in need_code if f not in proto.get("code_hashes", {})]
    check("frozen_code_hashes", not bad_code and not missing_code, f"bad={bad_code} missing={missing_code}")
    # Profile receipt with <=80% caps.
    prof_path = _HERE / "CMJ_0C2_WORKLOAD_PROFILE.json"; prof = json.loads(prof_path.read_text())
    pr = proto.get("profile_receipt", {})
    check("profile_receipt", C.sha256_file(prof_path) == pr.get("sha256")
          and prof.get("within_80pct_all_caps") is True
          and prof["projected"]["gpu_hours"] <= 0.8 * prof["caps"]["aggregate_gpu_hours_max"]
          and prof["projected"]["cpu_core_hours"] <= 0.8 * prof["caps"]["cpu_core_hours_max"]
          and prof["projected"]["storage_bytes"] <= 0.8 * prof["caps"]["storage_bytes_max"],
          f"gpu={prof['projected']['gpu_hours']} cpu={prof['projected']['cpu_core_hours']} storage={prof['projected']['storage_bytes']}")
    # Fixture receipt.
    fr = proto.get("fixture_receipt", {})
    fj = Path(fr.get("json_path", "")); fn = Path(fr.get("npz_path", ""))
    f_ok = fj.is_file() and fn.is_file()
    if f_ok:
        fm = json.loads(fj.read_text())
        f_ok = (C.sha256_file(fj) == fr.get("json_sha256") and C.sha256_file(fn) == fr.get("npz_sha256")
                and fm.get("npz_sha256") == fr.get("npz_sha256")
                and fm["extraction_parity"]["max_abs_logit_diff"] <= 1e-6
                and fm["extraction_parity"]["max_abs_gate_weight_diff"] <= 1e-6
                and fm["extraction_parity"]["argmax_mismatch"] == 0)
    check("fixture_receipt", f_ok, f"{fj} {fn}")
    # Preparation verification v2 corrected + historical v1 preserved.
    p2 = _HERE / "CMJ_0C2_PREPARATION_VERIFICATION_V2.json"
    v2 = json.loads(p2.read_text()) if p2.is_file() else {}
    pv = proto.get("preparation_verification_v2", {})
    hist = proto.get("historical_receipts", {})
    hist_ok = True
    for rel, h in hist.items():
        pp = _REPO / rel
        if not pp.is_file() or C.sha256_file(pp) != h:
            hist_ok = False
    check("preparation_v2_and_historical_receipts",
          p2.is_file() and C.sha256_file(p2) == pv.get("sha256") and v2.get("status") == "VERIFIED"
          and v2.get("failure_count") == 0 and v2.get("v2_correction") and hist_ok,
          f"v2={pv.get('sha256')} hist={list(hist.keys())}")
    # Resource caps/gates/tie rules key checks.
    caps = proto.get("resource_caps", {})
    check("resource_caps", caps.get("max_concurrent_gpus") == 2 and caps.get("aggregate_gpu_hours_max") == 2.0
          and caps.get("cpu_core_hours_max") == 8.0 and caps.get("storage_bytes_max") == 2000000000
          and caps.get("new_dataset_acquisition_bytes") == 0, json.dumps(caps))
    gates = proto.get("gates", {})
    check("gates_present", all(k in gates for k in ["P", "R", "D", "L", "E", "S"])
          and gates["R"]["threshold"] == 0.03 and gates["D"]["threshold"] == 0.80
          and gates["L"]["threshold"] == 0.80 and gates["E"]["threshold"] == 0.03
          and gates["E"]["clean_deficit_max"] == 0.01 and gates["S"]["threshold"] == 0.03
          and gates["S"]["max_loss"] == 0.02, "P/R/D/L/E/S")
    check("tie_rules_present", all(k in proto.get("tie_rules", {}) for k in [
        "ridge_lambda", "weight_decay_grid", "early_stop_epoch", "argmax_modality_ratio",
        "threshold_trigger", "auroc_ties", "auprc_ties"]), "tie rules")
    # Task 1 extraction outputs may already exist when a pre-scoring implementation fix is re-frozen;
    # require that no validation scoring outputs exist before the updated protocol freeze.
    no_score_outputs = (not (priv / "evaluation/validation_arm_logits_v1.npz").exists()
                        and not (priv / "evaluation/validation_score_metadata_v1.json").exists()
                        and not (_REPO / "acmmm/paper_b/cmj0c2/CMJ_0C2_SCORE_FREEZE_RECEIPT.json").exists())
    check("no_validation_scoring_outputs_before_freeze", no_score_outputs,
          "no validation score outputs at updated pre-scoring protocol freeze")
    out = {
        "schema": "cmj0c2-protocol-freeze-verification-v1",
        "status": "VERIFIED" if not failures else "FAILED",
        "check_count": len(checks), "failure_count": len(failures), "failures": failures, "checks": checks,
        "protocol_sha256": proto_sha,
        "role_manifest_sha256": C.sha256_file(rm_path),
        "profile_sha256": C.sha256_file(prof_path),
        "verified_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    pub = Path(args.public_output); pub.parent.mkdir(parents=True, exist_ok=True)
    pub.write_text(json.dumps(out, indent=2) + "\n")
    if args.private_output:
        pp = Path(args.private_output); pp.parent.mkdir(parents=True, exist_ok=True)
        pp.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"status": out["status"], "check_count": out["check_count"],
                      "failure_count": out["failure_count"], "failures": failures,
                      "protocol_sha256": proto_sha}, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
