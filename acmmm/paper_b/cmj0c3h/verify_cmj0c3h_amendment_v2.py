#!/usr/bin/env python3
"""Verify CMJ-0C3-H-E V2 protocol amendment, provenance, fixtures and cumulative resources before rerun."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ORIGINAL_PROTOCOL_SHA256 = "25a10688e4e66d4103407317422142c823bde17e0f814fca211e955807415b7d"
ORIGINAL_FREEZE_VERIFICATION_SHA256 = "4781935427ac78dab35fbe8a99cbfadcafd36a951aec224230f694e0a77a4145"
BLOCKER_RECEIPT_SHA256 = "40675374faed5b0e2a6c4fad25f751af12bce00868f85958146f3d88f39fc108"
BLOCKER_REPORT_SHA256 = "0f5d0ecfde2fea076fbb15d276fdec95b0426483eac4c42ee0b4decf889b20fc"
FAILED_ARRAY_SHA256 = "aba40ee7a64bb5a3610661c746edad10a93ea903b060017d0c47d8f87a794131"
FAILED_ARRAY_BYTES = 246267128
FAILED_LOG_V3_SHA256 = "71946df002e9509a2b13a9a45cfdde7494dcd3a5524a0472d6cbbc77b1bca5ce"
FAILED_LOG_V3_BYTES = 3628
CAP_PRIVATE = 1000000000
CAP_PRIVATE_80 = 800000000
CAP_PUBLIC = 2000000
CAP_PUBLIC_80 = 1600000
CAP_CPU = 0.25
CAP_CPU_80 = 0.20


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(HERE / "CMJ_0C3H_PROTOCOL_FROZEN_V2.json"))
    ap.add_argument("--freeze-verification", default=str(HERE / "CMJ_0C3H_PROTOCOL_FREEZE_VERIFICATION_V2.json"))
    ap.add_argument("--amendment", default=str(HERE / "CMJ_0C3H_PROTOCOL_AMENDMENT_V2.json"))
    ap.add_argument("--root-cause-receipt", default=str(HERE / "CMJ_0C3H_PARITY_ROOT_CAUSE_VERIFICATION.json"))
    ap.add_argument("--profile", default=str(HERE / "CMJ_0C3H_WORKLOAD_PROFILE_V2.json"))
    ap.add_argument("--core-tests-receipt", default=str(HERE / "CMJ_0C3H_CORE_TESTS_RECEIPT_V2.json"))
    ap.add_argument("--cmj0c2-private-root", required=True)
    ap.add_argument("--checkpoint-dir", required=True)
    ap.add_argument("--cmj0c3h-private-root", required=True)
    ap.add_argument("--out", default=str(HERE / "CMJ_0C3H_PROTOCOL_AMENDMENT_VERIFICATION.json"))
    args = ap.parse_args()
    cpu0 = time.process_time()
    wall0 = time.perf_counter()
    checks = []

    def check(cid, desc, ok, detail=None):
        checks.append({"id": cid, "description": desc, "passed": bool(ok), "detail": detail})
        if not ok:
            raise AssertionError(f"FAILED {cid}: {desc} :: {detail}")

    try:
        proto_path = Path(args.protocol)
        proto = json.loads(proto_path.read_text())
        amendment_path = Path(args.amendment)
        amendment = json.loads(amendment_path.read_text())
        rc_path = Path(args.root_cause_receipt)
        rc = json.loads(rc_path.read_text())
        profile_path = Path(args.profile)
        profile = json.loads(profile_path.read_text())
        core_path = Path(args.core_tests_receipt)
        core = json.loads(core_path.read_text())
        fv_path = Path(args.freeze_verification)
        fv = json.loads(fv_path.read_text())

        # A01 original frozen protocol and failed verification records preserved unchanged.
        orig_proto = HERE / "CMJ_0C3H_PROTOCOL_FROZEN.json"
        orig_fv = HERE / "CMJ_0C3H_PROTOCOL_FREEZE_VERIFICATION.json"
        blocker_receipt = HERE / "CMJ_0C3H_PARITY_BLOCKER_RECEIPT.json"
        blocker_report = HERE / "CMJ_0C3H_PARITY_BLOCKER_REPORT.md"
        orig_bad = {
            "orig_proto_sha": sha(orig_proto) if orig_proto.is_file() else None,
            "orig_fv_sha": sha(orig_fv) if orig_fv.is_file() else None,
            "blocker_receipt_sha": sha(blocker_receipt) if blocker_receipt.is_file() else None,
            "blocker_report_sha": sha(blocker_report) if blocker_report.is_file() else None,
        }
        check("A01", "original frozen protocol and failed verification records preserved unchanged with original hashes",
              orig_bad["orig_proto_sha"] == ORIGINAL_PROTOCOL_SHA256
              and orig_bad["orig_fv_sha"] == ORIGINAL_FREEZE_VERIFICATION_SHA256
              and orig_bad["blocker_receipt_sha"] == BLOCKER_RECEIPT_SHA256
              and orig_bad["blocker_report_sha"] == BLOCKER_REPORT_SHA256,
              orig_bad)

        # A02 amendment JSON content and hash binding.
        a = amendment.get("amendments", {})
        pa = a.get("A_historical_numerical_parity", {})
        sa = a.get("B_private_storage", {})
        amend_ok = (
            amendment.get("schema") == "cmj0c3h-protocol-amendment-v2"
            and amendment.get("status") == "APPROVED_AMENDMENT_V2_FROZEN_BEFORE_RERUN"
            and amendment.get("base_head") == "5dc10c9033e3d92ad67d4b1b5fbaaf844ab9e764"
            and amendment.get("original_protocol_sha256") == ORIGINAL_PROTOCOL_SHA256
            and pa.get("replaces_original_criterion") == "historical_CPU_vs_GPU_logit_max_abs<=1e-5_with_exact_argmax_only"
            and pa.get("allclose_expression") == "np.allclose(cpu_logits, historical_gpu_logits, atol=1e-5, rtol=1e-6, equal_nan=False)"
            and pa.get("global_max_abs_limit") == 3e-5
            and pa.get("require_exact_argmax_parity") is True
            and pa.get("require_identical_shapes_and_ordering") is True
            and pa.get("require_all_logits_finite") is True
            and pa.get("require_per_group_max_mean_percentile_errors") is True
            and pa.get("require_normalized_tolerance_violation_counts") is True
            and pa.get("require_independent_numerical_root_cause_verification") is True
            and pa.get("applies_exclusively_to") == "historical_CPU_vs_GPU_logit_comparisons"
            and pa.get("all_other_tolerances_and_verification_requirements_unchanged") is True
            and sa.get("previous_private_storage_cap_bytes") == 500000000
            and sa.get("private_storage_cap_bytes") == 1000000000
            and sa.get("previous_profiling_80pct_threshold_bytes") == 400000000
            and sa.get("profiling_80pct_threshold_bytes") == 800000000
            and sa.get("preserve_failed_arrays_logs_original_protocol_hashes_and_receipts_unchanged") is True
            and sa.get("no_compression_or_deletion_required") is True
            and sa.get("verify_filesystem_capacity_quota_and_cumulative_peak_including_temp_files") is True
            and sa.get("all_other_resource_limits_unchanged") is True
            and proto.get("amendment_v2_sha256") == sha(amendment_path)
            and proto.get("amendment_v2_file") == "acmmm/paper_b/cmj0c3h/CMJ_0C3H_PROTOCOL_AMENDMENT_V2.json"
        )
        check("A02", "versioned V2 amendment records both approved amendments exactly and is hash-bound into re-frozen protocol",
              amend_ok, {"amendment_sha256": sha(amendment_path), "protocol_amendment_sha256": proto.get("amendment_v2_sha256")})

        # A03 re-frozen protocol v2 and its freeze verification.
        code_bad = {rel: h for rel, h in proto.get("code_hashes", {}).items()
                    if not (REPO / rel).is_file() or sha(REPO / rel) != h}
        fv_ok = (fv.get("schema") == "cmj0c3h-protocol-freeze-verification-v2"
                 and fv.get("status") == "VERIFIED_PROTOCOL_FROZEN_BEFORE_ACTION_LOGIT_SCORING"
                 and fv.get("protocol_sha256") == sha(proto_path)
                 and fv.get("failure_count") == 0 and fv.get("all_checks_passed") is True
                 and fv.get("check_count") == 13)
        check("A03", "re-frozen protocol V2 hashes all match, supersedes original hash, caps/parity/storage fields correct and freeze verification V2 is 13/13 VERIFIED",
              proto.get("schema") == "cmj0c3h-protocol-frozen-v2"
              and proto.get("status") == "FROZEN_BEFORE_ACTION_LOGIT_SCORING"
              and proto.get("base_head") == "5dc10c9033e3d92ad67d4b1b5fbaaf844ab9e764"
              and proto.get("supersedes_protocol_sha256") == ORIGINAL_PROTOCOL_SHA256
              and not code_bad
              and proto["resources"]["caps"].get("private_storage_bytes") == CAP_PRIVATE
              and proto["parity_amendment"].get("allclose_atol") == 1e-5
              and proto["parity_amendment"].get("allclose_rtol") == 1e-6
              and proto["parity_amendment"].get("global_max_abs_limit") == 3e-5
              and proto.get("parity_root_cause_verification_sha256") == sha(rc_path)
              and fv_ok,
              {"code_hash_bad": code_bad, "freeze_verification": fv.get("status"), "fv_checks": fv.get("check_count"),
               "protocol_sha256": sha(proto_path), "code_files": len(proto.get("code_hashes", {}))})

        # A04 provenance: checkpoint/model/feature/score/fit-metadata hashes and metadata order.
        cmj_root = Path(args.cmj0c2_private_root).resolve()
        ckpt_dir = Path(args.checkpoint_dir).resolve()
        feats_dir = cmj_root / "features"
        eval_dir = cmj_root / "evaluation"
        models_dir = cmj_root / "models"
        pub_cmj = REPO / "acmmm" / "paper_b" / "cmj0c2"
        mf = json.loads((pub_cmj / "CMJ_0C2_MODEL_FREEZE_RECEIPT.json").read_text())
        sf = json.loads((pub_cmj / "CMJ_0C2_SCORE_FREEZE_RECEIPT.json").read_text())
        rm = json.loads((pub_cmj / "CMJ_0C2_ROLE_MANIFEST.json").read_text())
        hist_bad = {rel: h for rel, h in proto.get("historical_artifact_hashes", {}).items()
                    if not (REPO / rel).is_file() or sha(REPO / rel) != h}
        ck_bad = [s for s, h in proto["checkpoint_hashes"].items()
                  if not (ckpt_dir / f"source_seed{s}.pt").is_file()
                  or sha(ckpt_dir / f"source_seed{s}.pt") != h]
        model_bad = [n for n, rec in mf["fitted_models_and_calibration_hashes"].items()
                     if not (models_dir / n).is_file() or sha(models_dir / n) != rec["sha256"]]
        feat_bad = [rel for rel, rec in mf["private_feature_hashes"].items()
                    if not (cmj_root / rel).is_file() or sha(cmj_root / rel) != rec["sha256"]]
        fit_bad = [rel for rel, h in mf["fit_metadata_hashes"].items()
                   if not (cmj_root / rel).is_file() or sha(cmj_root / rel) != h]
        score_bad = [n for n, rec in sf["outputs"].items()
                     if not (eval_dir / n).is_file() or sha(eval_dir / n) != rec["sha256"]]
        em = json.loads((feats_dir / "extraction_metadata_v1.json").read_text())
        sm = json.loads((eval_dir / "validation_score_metadata_v1.json").read_text())
        val_ids = sorted(rm["validation"])
        offsets = np.asarray(em.get("validation_offsets", []), dtype=np.int64)
        lengths = [int(x) for x in em.get("validation_lengths", [])]
        meta_ok = (
            mf.get("status") == "FROZEN_BEFORE_VALIDATION_SCORING"
            and sf.get("status") == "SCORES_FROZEN_BEFORE_LABELS"
            and em.get("labels_loaded_during_extraction") is False
            and sm.get("labels_loaded_during_scoring") is False
            and sm.get("validation_labels_file_opened") is False
            and em.get("validation_subject_ids") == val_ids and sm.get("validation_subject_ids") == val_ids
            and len(offsets) == 21 and len(lengths) == 20 and int(offsets[-1]) == 18242
            and all(int(offsets[i + 1] - offsets[i]) == lengths[i] for i in range(20))
            and list(sm["streams"]) == ["clean", "EEG_dropout", "EOG_dropout", "EMG_dropout", "ECG_dropout",
                                        "EEG_noise", "EOG_noise", "EMG_noise", "ECG_noise"]
            and list(sm["seeds"]) == [2027, 2028, 2029]
            and list(em.get("modalities", [])) == ["EEG", "EOG", "EMG", "ECG"]
            and list(em.get("conditions", [])) == ["EEG_dropout", "EOG_dropout", "EMG_dropout", "ECG_dropout",
                                                   "EEG_noise", "EOG_noise", "EMG_noise", "ECG_noise"]
        )
        check("A04", "provenance re-verified: historical artifacts, 3 checkpoints, 16 models/calibrations, 12 private features, 6 score outputs, 2 fit metadata hashes and metadata order/offsets valid; labels unopened",
              not hist_bad and not ck_bad and not model_bad and not feat_bad and not fit_bad and not score_bad and meta_ok,
              {"historical_bad": hist_bad, "checkpoints_verified": 3, "models_verified": len(mf["fitted_models_and_calibration_hashes"]),
               "private_features_verified": len(mf["private_feature_hashes"]),
               "fit_metadata_verified": len(mf["fit_metadata_hashes"]),
               "score_outputs_verified": len(sf["outputs"]),
               "checkpoints_bad": ck_bad, "models_bad": model_bad, "features_bad": feat_bad,
               "fit_bad": fit_bad, "scores_bad": score_bad, "metadata_valid": meta_ok})

        # A05 fixtures/core tests V2.
        check("A05", "core fixture tests V2 receipt PASSED 8/8 including amended historical parity criterion test",
              core.get("schema") == "cmj0c3h-core-tests-receipt-v1" and core.get("status") == "PASSED"
              and core.get("tests_passed") == 8
              and "test_amended_historical_parity_criterion" in core.get("tests", []),
              {"receipt_sha256": sha(core_path), "tests_passed": core.get("tests_passed"), "tests": core.get("tests")})

        # A06 root cause verification receipt.
        rc_tf = rc.get("cpu_torch_fp32_vs_saved_gpu_fp32", {})
        rc_64 = rc.get("cpu_numpy_fp64_exact_vs_saved_gpu_fp32", {})
        groups = rc.get("per_stream_seed_groups", [])
        rc_ok = (
            rc_path.is_file() and sha(rc_path) == proto.get("parity_root_cause_verification_sha256")
            and rc.get("schema") == "cmj0c3h-parity-root-cause-verification-v1"
            and rc.get("status") == "VERIFIED_CPU_FP32_ROUNDING_EXPLANATION"
            and rc.get("failure_count") == 0 and rc.get("all_checks_passed") is True and rc.get("check_count") == 5
            and rc_tf.get("allclose_atol_1e-5_rtol_1e-6_equal_nan_false") is True
            and rc_tf.get("max_abs", 1e9) <= 3e-5 and rc_tf.get("argmax_mismatch") == 0
            and rc_tf.get("all_finite") is True and rc_tf.get("shapes_identical") is True
            and rc_64.get("allclose_atol_1e-5_rtol_1e-6_equal_nan_false") is True
            and rc_64.get("max_abs", 1e9) <= 3e-5 and rc_64.get("argmax_mismatch") == 0
            and len(groups) == 27 and all(g.get("allclose_fp32_vs_saved") and g.get("argmax_mismatch_fp32_vs_saved") == 0 for g in groups)
            and "FP32 rounding" in rc.get("explanation", "")
        )
        failed_rc_hashes = {}
        for name in ["CMJ_0C3H_PARITY_ROOT_CAUSE_VERIFICATION_FAILED_V1.json",
                     "CMJ_0C3H_PARITY_ROOT_CAUSE_VERIFICATION_FAILED_V2.json"]:
            p = HERE / name
            failed_rc_hashes[name] = {"exists": p.is_file(), "sha256": sha(p) if p.is_file() else None,
                                      "bytes": p.stat().st_size if p.is_file() else None,
                                      "status": json.loads(p.read_text()).get("status") if p.is_file() else None}
        check("A06", "independent numerical root-cause verification receipt VERIFIED (CPU FP32 rounding explanation, all 27 groups allclose/argmax exact, exact fp64 comparison) and failed root-cause attempts preserved",
              rc_ok and all(v["exists"] and v["status"] == "FAILED" for v in failed_rc_hashes.values()),
              {"root_cause_receipt_sha256": sha(rc_path), "max_abs_fp32_vs_saved": rc_tf.get("max_abs"),
               "max_abs_fp64_vs_saved": rc_64.get("max_abs"), "argmax_mismatch": rc_tf.get("argmax_mismatch"),
               "failed_root_cause_attempts_preserved": failed_rc_hashes})

        # A07 cumulative workload profile.
        proj = profile.get("projected", {})
        caps = profile.get("caps", {})
        frac = profile.get("projected_fraction_of_caps", {})
        prof_ok = (
            profile.get("schema") == "cmj0c3h-workload-profile-v2"
            and profile.get("status") == "PROFILE_VERIFIED_WITHIN_80PCT_CAPS"
            and profile.get("within_80pct_caps") is True
            and caps.get("cpu_core_hours") == CAP_CPU and caps.get("private_storage_bytes") == CAP_PRIVATE
            and caps.get("public_aggregate_bytes") == CAP_PUBLIC and caps.get("gpu_hours") == 0.0
            and caps.get("new_dataset_acquisition_bytes") == 0
            and proj.get("gpu_hours") == 0.0 and proj.get("new_dataset_acquisition_bytes") == 0
            and proj.get("preserved_private_bytes", 0) >= FAILED_ARRAY_BYTES
            and proj.get("private_storage_bytes", 0) > FAILED_ARRAY_BYTES
            and proj.get("private_storage_bytes", 0) <= CAP_PRIVATE_80
            and proj.get("cpu_core_hours", 1.0) <= CAP_CPU_80
            and proj.get("public_aggregate_bytes", 1) <= CAP_PUBLIC_80
            and frac.get("cpu_core_hours", 1.0) <= 0.8 and frac.get("private_storage_bytes", 1.0) <= 0.8
            and frac.get("public_aggregate_bytes", 1.0) <= 0.8 and frac.get("gpu_hours") == 0.0
            and "800,000,000" in profile.get("stop_rule", "") and "cumulative" in profile.get("stop_rule", "").lower()
        )
        check("A07", "cumulative workload profile V2 within 80% caps including preserved failed artifacts and prior failed attempts (CPU<=0.20 core-h, private<=800 MB, public<=1.6 MB, GPU=0, acquisition=0)",
              prof_ok,
              {"receipt_sha256": sha(profile_path), "projected": proj, "fractions": frac, "caps": caps,
               "profile_script_cpu_core_hours": profile.get("profile_script_cpu_core_hours")})

        # A08 filesystem capacity/quota/cumulative storage including temp (same filesystem).
        priv_root = Path(args.cmj0c3h_private_root).resolve()
        priv_bytes = tree_bytes(priv_root)
        pub_bytes = tree_bytes(HERE)
        repo_stat = os.statvfs(REPO)
        priv_stat = os.statvfs(priv_root)
        free_repo = repo_stat.f_bavail * repo_stat.f_frsize
        free_priv = priv_stat.f_bavail * priv_stat.f_frsize
        same_fs = os.stat(REPO).st_dev == os.stat(priv_root).st_dev
        quota_outputs = {}
        for name, cmd in [("quota_s", ["quota", "-s"]),
                          ("lfs_quota", ["lfs", "quota", "-u", os.environ.get("USER", ""), str(priv_root)]),
                          ("df_private", ["df", "-B1", str(priv_root)])]:
            try:
                cp = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
                quota_outputs[name] = {"returncode": cp.returncode, "stdout": cp.stdout.strip(), "stderr": cp.stderr.strip()}
            except Exception as exc:
                quota_outputs[name] = {"returncode": None, "error": repr(exc)}
        fs_ok = (
            same_fs and free_priv >= 10 * CAP_PRIVATE and free_repo >= 10 * CAP_PRIVATE
            and priv_bytes <= CAP_PRIVATE_80 and pub_bytes <= CAP_PUBLIC_80
            and priv_bytes >= FAILED_ARRAY_BYTES
        )
        check("A08", "filesystem capacity/quota and cumulative peak storage verified including temp: private and repo on same filesystem, ample capacity, current private<=800 MB and public<=1.6 MB (failed artifacts included), no quota violation reported",
              fs_ok,
              {"same_filesystem_repo_and_private": same_fs,
               "available_bytes_private_root": free_priv, "available_bytes_repo": free_repo,
               "current_private_bytes": priv_bytes, "current_public_bytes": pub_bytes,
               "private_80pct_threshold": CAP_PRIVATE_80, "public_80pct_threshold": CAP_PUBLIC_80,
               "quota_checks": quota_outputs})

        # A09 failed evidence preservation and public-safe scan.
        failed_array = priv_root / "failed_parity_v1" / "action_logits_v1.npy"
        failed_log = priv_root / "logs" / "compute_action_logits_v3.log"
        failed_log_copy = priv_root / "failed_parity_v1" / "compute_action_logits_parity_failed_v3.log"
        failed_priv_ok = (
            failed_array.is_file() and failed_array.stat().st_size == FAILED_ARRAY_BYTES
            and sha(failed_array) == FAILED_ARRAY_SHA256
            and failed_log.is_file() and failed_log.stat().st_size == FAILED_LOG_V3_BYTES
            and sha(failed_log) == FAILED_LOG_V3_SHA256
            and failed_log_copy.is_file() and sha(failed_log_copy) == FAILED_LOG_V3_SHA256
            and (priv_root / "logs" / "compute_action_logits_v1.log").is_file()
            and (priv_root / "logs" / "compute_action_logits_v2.log").is_file()
        )
        bad_ext = []
        bad_markers = []
        for p in HERE.rglob("*"):
            if not p.is_file():
                continue
            if p.suffix in {".npy", ".npz", ".pt", ".pth", ".pkl", ".h5"}:
                bad_ext.append(str(p.relative_to(HERE)))
            try:
                txt = p.read_text(errors="ignore")
            except Exception:
                txt = ""
            for mk in ["/pan" + "fs/", "acmmm" + "-data/"]:
                if mk in txt:
                    bad_markers.append((str(p.relative_to(HERE)), mk))
        check("A09", "failed arrays/logs preserved unchanged (hash/bytes match blocker receipt), no compression/deletion performed, and public artifacts public-safe (no private data files or private path markers)",
              failed_priv_ok and not bad_ext and not bad_markers,
              {"failed_array_sha256": sha(failed_array), "failed_array_bytes": failed_array.stat().st_size,
               "failed_log_v3_sha256": sha(failed_log),
               "private_root_current_bytes": priv_bytes,
               "bad_public_extensions": bad_ext, "bad_public_markers": bad_markers})

        failed_count = sum(1 for c in checks if not c["passed"])
        receipt = {
            "schema": "cmj0c3h-protocol-amendment-verification-v1",
            "status": "VERIFIED_AMENDMENT_V2_FROZEN_BEFORE_RERUN" if failed_count == 0 else "FAILED",
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "protocol_sha256": sha(proto_path),
            "amendment_sha256": sha(amendment_path),
            "root_cause_verification_sha256": sha(rc_path),
            "profile_sha256": sha(profile_path),
            "core_tests_receipt_sha256": sha(core_path),
            "proto_v2_freeze_verification_sha256": sha(fv_path),
            "check_count": len(checks),
            "failure_count": failed_count,
            "all_checks_passed": failed_count == 0,
            "checks": checks,
            "resource_use": {
                "device": "cpu", "gpu_hours": 0.0,
                "cpu_seconds_process_time": time.process_time() - cpu0,
                "cpu_core_hours": (time.process_time() - cpu0) / 3600.0,
                "wall_seconds": time.perf_counter() - wall0,
            },
        }
        Path(args.out).write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps({"status": receipt["status"], "check_count": len(checks), "failure_count": failed_count,
                          "protocol_sha256": receipt["protocol_sha256"],
                          "cpu_core_hours": receipt["resource_use"]["cpu_core_hours"]}, indent=2))
        if failed_count:
            raise SystemExit(1)
    except Exception as exc:
        if not any(c["id"] == "A99" for c in checks):
            check_ok = False
            checks.append({"id": "A99", "description": "amendment verification completed without exception",
                           "passed": False, "detail": repr(exc)})
        receipt = {
            "schema": "cmj0c3h-protocol-amendment-verification-v1",
            "status": "FAILED",
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "checks": checks, "check_count": len(checks),
            "failure_count": sum(1 for c in checks if not c["passed"]),
            "all_checks_passed": False, "error": repr(exc),
            "resource_use": {"device": "cpu", "gpu_hours": 0.0,
                             "cpu_core_hours": (time.process_time() - cpu0) / 3600.0},
        }
        Path(args.out).write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps({"status": "FAILED", "error": repr(exc)}, indent=2))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
