#!/usr/bin/env python3
"""ICME-R11D final independent verification of protocol, pilots, stop, fallback,
privacy, resources and preserved R11B/R11C boundaries. Writes public-safe receipt."""
from __future__ import annotations
import hashlib, json, os, pathlib, re, subprocess, sys, time
HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(os.environ.get("ICME_R11D_PRIVATE_ROOT", WT.parent / "runs/icme-r11d-internal"))
BASE = "a5cdb158357742a48e434c9613b6ff4114c4c9e2"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    checks = []
    def add(name, ok, detail=None):
        checks.append({"name": name, "pass": bool(ok), "detail": detail})
    sys.path.insert(0, str(HERE))
    from r11d_common import check_freeze
    try:
        cfg, man = check_freeze(); ok = True
    except Exception as e:
        ok = False; man = {}; add("check_freeze", False, repr(e))
    if ok: add("freeze_manifest_config_protocol_scripts_intact", True)
    # Task1
    t1 = json.loads((HERE / "R11D_TASK1_XP2_AUDIT.json").read_text())
    t1r = json.loads((HERE / "R11D_TASK1_INDEPENDENT_VERIFICATION_RECEIPT.json").read_text())
    add("task1_public_audit_present", (HERE / "R11D_TASK1_XP2_AUDIT.md").exists() and t1["mi_pre_availability"]["full_author_derivative_320s_8block"] == 14 and t1["inventory"]["total_files"] == 1006)
    add("task1_verification_pass36", t1r["status"] == "PASS" and t1r["n_checks"] >= 36 and t1r["n_pass"] == t1r["n_checks"] and all(t1["audit_checks"].values()))
    add("task1_paper_and_release_resolution", t1["paper"]["reports_xp2_17_subjects"] and t1["release"]["latest_tag"] == "2.0.2" and t1["release"]["snapshot_commit"].startswith("35382db9"))
    # Task2
    syn = json.loads((HERE / "R11D_SYNTHETIC_QUALIFICATION_RESULTS.json").read_text())
    add("task2_synthetic_pass2of2", syn["status"] == "PASS" and len(syn["fixtures"]) == 2 and all(r["ok"] for r in syn["fixtures"]))
    order = json.loads((PRIV / "outputs/r11d_order_private.json").read_text())
    add("roles_14_pool_2_pilots_12_eval", order["pool_n"] == 14 and len(order["pilot_aliases"]) == 2 and len(order["eval_aliases"]) == 12 and len(order["participant_by_alias"]) == 14)
    add("role_freeze_summary_public_counts", json.loads((HERE / "R11D_ROLE_FREEZE_SUMMARY.json").read_text())["pool_n"] == 14)
    # payload & acquisition
    acq_total = 0; p_ok = True; n_files = 0
    for alias in ["ds002338_pilot_A", "ds002338_pilot_B"]:
        pub = json.loads((HERE / "results" / f"ACQUIRE_{alias}.json").read_text())
        priv = json.loads((PRIV / "receipts" / f"R11D_ACQ_{alias}_PRIVATE.json").read_text())
        pdir = PRIV / "payload/pilot" / alias
        for rec in priv["records"]:
            rel = rec["key"].split("ds002338/", 1)[1]
            p = pdir / rel
            if not p.exists() or p.stat().st_size != int(rec["size"]) or sha(p) != rec["sha256"]:
                p_ok = False
            n_files += 1
        acq_total += int(priv["new_participant_bytes"])
        if pub["bytes_in_alias_scope"] != priv["new_participant_bytes"] or pub["scope"] != "pilot":
            p_ok = False
    add("pilot_acquisition_10_files_each_hash_verified", p_ok and n_files == 20)
    payload_actual = sum(p.stat().st_size for p in (PRIV / "payload").rglob("*") if p.is_file())
    add("xp2_signal_payload_exact_and_cap", acq_total == 691865134 and payload_actual == 691869000 and payload_actual <= 20000000000,
        {"participant_files_bytes": acq_total, "payload_with_root_metadata_bytes": payload_actual})
    eval_files = sum(1 for p in (PRIV / "payload/eval").rglob("*") if p.is_file()) if (PRIV / "payload/eval").exists() else 0
    add("no_nonpilot_cohort_payload_acquired", eval_files == 0 and len(list((HERE / "results").glob("*eval*"))) == 0)
    # pilots public/private
    pubA = json.loads((HERE / "results/EEG_STAGE_ds002338_pilot_A.json").read_text())
    pubB = json.loads((HERE / "results/EEG_STAGE_ds002338_pilot_B.json").read_text())
    privA = json.loads((PRIV / "outputs/eeg/ds002338_pilot_A/eeg_stage_metrics_private.json").read_text())
    privB = json.loads((PRIV / "outputs/eeg/ds002338_pilot_B/eeg_stage_metrics_private.json").read_text())
    add("pilot_A_eeg_all_gates_pass", pubA["status"] == "PASS_EEG_STAGE" and all(pubA["gates"].values()) and privA["all_gates_pass"] is True)
    add("pilot_B_eeg_expected_confirmed_gate_failure", pubB["status"] == "FAIL_EEG_GATES" and pubB["gates"]["bcg_cross_suppression"] is False and pubB["gates"]["raw_rail_all"] is False and
        privB["cross_bcg"]["matched_domain_template_residual_ratio"] > 0.30 and privB["cross_bcg"]["inps_harmonic_power_ratio"] < 4.0 and
        privB["raw_rail"]["bcg_raw_own"]["matched_domain_template_residual_ratio"] > 0.30 and privB["raw_rail"]["bcg_raw_own"]["inps_harmonic_power_ratio"] < 4.0 and
        privB["raw_rail"]["channel_qc"]["n_bad_channels"] == 2)
    rep = json.loads((HERE / "R11D_PILOT_FAILURE_REPRODUCTION.json").read_text())
    add("pilot_B_failure_independently_reproduced_participant_level", rep["status"] == "CONFIRMED_PARTICIPANT_LEVEL_FAILURE" and rep["pilot_A"]["independent_status"] == "PASS_CONTROL" and rep["pilot_B"]["source_integrity_ok"] and len(rep["pilot_B"]["independent_failure_reasons"]) >= 4)
    spA = json.loads((HERE / "results/SPATIAL_STAGE_ds002338_pilot_A.json").read_text())
    add("pilot_A_spatial_failed_frozen_epi_t1_qc", spA["status"] == "FAIL_SPATIAL_GATES" and spA["gates"]["motion"] is True and spA["gates"]["t1_registration"] is True and spA["gates"]["epi_t1_rigid"] is False and spA["gates"]["coordinate_equivalence"] is True and spA["gates"]["nuisance"] is True)
    add("pilot_B_spatial_not_run_after_eeg_fail", (PRIV / "outputs/spatial/ds002338_pilot_B").exists() is False and not (HERE / "results/SPATIAL_STAGE_ds002338_pilot_B.json").exists())
    t3r = json.loads((HERE / "R11D_TASK3_INDEPENDENT_VERIFICATION_RECEIPT.json").read_text())
    add("task3_verification_pass27", t3r["status"] == "PASS" and t3r["n_checks"] == 27 and t3r["n_pass"] == 27)
    priv_both = json.loads((PRIV / "outputs/PILOTS_BOTH_PASS.json").read_text())
    add("private_both_pass_false_and_cohort_blocked", priv_both["both_pass"] is False and priv_both["cohort_triggered"] is False and priv_both["cohort_payload_acquired"] is False)
    # fallback ds002158 independent recompute from inventory + public fallback artifact
    fb = json.loads((HERE / "R11D_TASK4_FALLBACK_DS002158_METADATA_REASSESSMENT.json").read_text())
    meta158 = PRIV / "metadata/ds002158"
    inv158 = json.loads((meta158 / "ds002158_inventory.json").read_text())
    subs158 = sorted({x["key"].split("/")[1] for x in inv158 if x["key"].startswith("ds002158/sub-")})
    raw_eeg158 = [x for x in inv158 if "/eeg/" in x["key"] and "/derivatives/" not in x["key"] and "_task-main_" in x["key"] and x["key"].endswith("_eeg.eeg")]
    raw_bold158 = [x for x in inv158 if "/func/" in x["key"] and "/derivatives/" not in x["key"] and "_task-main_" in x["key"] and x["key"].endswith("_bold.nii.gz")]
    t1_img158 = [x for x in inv158 if "T1w" in x["key"] and x["key"].endswith((".nii", ".nii.gz"))]
    relmeta = meta158 / "release_metadata"
    sig_private = [p for p in relmeta.rglob("*") if p.is_file() and p.suffix.lower() in {".eeg", ".nii", ".gz", ".fdt", ".set", ".dat", ".mat", ".fif", ".edf"}]
    add("fallback_ds002158_metadata_only_no_signal_payload", fb["scope_guards"]["no_signal_payload_acquired"] and len(sig_private) == 0 and fb["private_metadata_download_audit"]["signal_extension_files_present_in_private_metadata"] == 0)
    add("fallback_ds002158_counts_recomputed_match", len(subs158) == 20 and len(raw_eeg158) == 119 and len(raw_bold158) == 118 and len(t1_img158) == 0 and len(inv158) == 1340 and sum(int(x["size"]) for x in inv158) == 459937925722 and fb["participants_and_runs"]["paired_run_labels_exact_sum"] == 117)
    add("fallback_ds002158_declared_not_qualified", fb["fallback_assessment"]["decision"] == "DS002158_METADATA_ONLY_REASSESSMENT_NOT_QUALIFIED_NO_SIGNAL_PAYLOAD_AUTHORIZED" and fb["fallback_assessment"]["fallback_signal_acquisition"] is False)
    add("fallback_report_md_exists", (HERE / "R11D_TASK4_FALLBACK_DS002158_METADATA_REASSESSMENT.md").exists())
    # final report/resources/progress
    fin = (HERE / "R11D_FINAL_REPORT.md").read_text()
    add("final_report_decision_and_stop", "XP2_NOT_QUALIFIED" in fin and "CONFIRMED_PARTICIPANT_LEVEL_FAILURE" in fin and "Explicit STOP after ICME-R11D" in fin and "NOT_QUALIFIED" in fin)
    prog = json.loads((HERE / "R11D_TASK_PROGRESS.json").read_text())
    add("task_progress_final_state", prog["completion"] if "completion" in prog else "ICME-R11D COMPLETE" in prog["status"] and prog["tasks"]["task4_cohort"]["status"] == "NOT_TRIGGERED_BOTH_PILOTS_FAILED" and prog["tasks"]["task4_fallback_ds002158"]["signal_payload_acquired"] is False)
    ledger = (HERE / "R11D_RESOURCE_LEDGER.md").read_text()
    add("resource_ledger_caps_and_payload", "691,869,000" in ledger and "767,695,438" in ledger and "20 GB" in ledger and "45 GB" in ledger)
    actual_priv_bytes = sum(p.stat().st_size for p in PRIV.rglob("*") if p.is_file())
    add("r11d_private_root_size_recorded", actual_priv_bytes == 767695438 and actual_priv_bytes <= 45000000000)
    # preserved R11B/R11C unchanged vs starting commit
    out = subprocess.run(["git", "diff", "--name-only", BASE, "--", "pilot/transfer/icme_r11b", "pilot/transfer/icme_r11c", "pilot/transfer/icme_r8", "pilot/transfer/icme_r11"], cwd=str(WT), capture_output=True, text=True)
    add("r11b_r11c_r8_reference_artifacts_unchanged", out.returncode == 0 and out.stdout.strip() == "")
    # privacy & no raw signal files committed in R11D
    privpat = re.compile(r"sub-xp\d+|/panfs/|jiangm5|runs/icme-r11d-internal")
    scan_files = []
    for p in HERE.rglob("*"):
        if not p.is_file(): continue
        if "attempts" in p.parts: continue
        if p.suffix in (".json", ".md", ".csv", ".tsv"):
            scan_files.append(p)
    leak = [str(p.relative_to(HERE)) for p in scan_files if privpat.search(p.read_text(errors="ignore"))]
    add("public_reports_and_json_no_ids_or_private_paths", len(leak) == 0, leak[:5])
    raw_ext = {".eeg", ".dat", ".nii", ".gz", ".fdt", ".set", ".fif", ".edf", ".mat"}
    raw_in_git = [str(p.relative_to(HERE)) for p in HERE.rglob("*") if p.is_file() and p.suffix.lower() in raw_ext]
    add("no_raw_signal_or_payload_files_in_public_r11d_tree", len(raw_in_git) == 0)
    add("public_safe_all_expected_reports_present", all((HERE / f).exists() for f in ["R11D_FINAL_REPORT.md", "R11D_RESOURCE_LEDGER.md", "R11D_TASK_PROGRESS.json", "R11D_REPAIR_RECORD.md", "R11D_TASK3_PILOTS_REPORT.md", "R11D_PILOT_FAILURE_REPRODUCTION.json"]))
    npass = sum(1 for c in checks if c["pass"])
    receipt = {
        "schema": "icme-r11d-final-independent-verification-receipt-v1",
        "stage": "ICME-R11D final",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "PASS" if npass == len(checks) else "FAIL",
        "n_checks": len(checks), "n_pass": npass, "n_fail": len(checks) - npass,
        "checks": checks,
        "final_decision": "XP2_NOT_QUALIFIED_UNDER_FROZEN_R11D_PROTOCOL; STOP_AT_PILOTS; DS002158_METADATA_ONLY_REASSESSMENT_NOT_QUALIFIED",
        "explicit_stop": "STOP after ICME-R11D; no R12 experiments or further dataset searches; no ds002158 signal payload without separate explicit authorization.",
        "public_artifact_sha256": {p.name: sha(p) for p in [HERE / "R11D_FINAL_REPORT.md", HERE / "R11D_RESOURCE_LEDGER.md", HERE / "R11D_TASK_PROGRESS.json", HERE / "R11D_TASK4_FALLBACK_DS002158_METADATA_REASSESSMENT.json", HERE / "R11D_PILOT_FAILURE_REPRODUCTION.json", HERE / "R11D_TASK3_PILOT_OUTCOME_SUMMARY.json"]},
        "resources": {"xp2_signal_payload_bytes": int(payload_actual), "r11d_private_root_bytes": int(actual_priv_bytes), "metadata_ds002158_bytes": 28147796, "gpu": 0},
    }
    (HERE / "R11D_FINAL_INDEPENDENT_VERIFICATION_RECEIPT.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": receipt["status"], "n_pass": npass, "n_checks": len(checks),
                      "failures": [c for c in checks if not c["pass"]]}, indent=2))
    if receipt["status"] != "PASS":
        raise SystemExit(2)

if __name__ == "__main__":
    main()
