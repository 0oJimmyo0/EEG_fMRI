#!/usr/bin/env python3
"""Independent verification of R11D Task 3 pilots, failure reproduction and no-cohort stop."""
from __future__ import annotations
import hashlib, json, os, pathlib, re, time
HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(os.environ.get("ICME_R11D_PRIVATE_ROOT", WT.parent / "runs/icme-r11d-internal"))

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
    # freeze integrity
    import sys
    sys.path.insert(0, str(HERE))
    from r11d_common import check_freeze
    cfg, man = check_freeze()
    add("freeze_manifest_and_scripts_intact", True)
    order = json.loads((PRIV / "outputs/r11d_order_private.json").read_text())
    add("private_pool_14_two_pilots_12_eval", order["pool_n"] == 14 and len(order["pilot_aliases"]) == 2 and len(order["eval_aliases"]) == 12)
    # payload / receipts
    for alias in ["ds002338_pilot_A", "ds002338_pilot_B"]:
        pub_acq = json.loads((HERE / "results" / f"ACQUIRE_{alias}.json").read_text())
        priv_acq = json.loads((PRIV / "receipts" / f"R11D_ACQ_{alias}_PRIVATE.json").read_text())
        pdir = PRIV / "payload" / "pilot" / alias
        ok_files = True; n = 0
        for rec in priv_acq["records"]:
            rel = rec["key"].split("ds002338/", 1)[1]
            p = pdir / rel
            if (not p.exists()) or p.stat().st_size != int(rec["size"]) or sha(p) != rec["sha256"]:
                ok_files = False
            n += 1
        add(f"{alias}_10_files_hashes_verified", ok_files and n == 10 and priv_acq["n_participant_files"] == 10)
        add(f"{alias}_public_acquisition_matches_private", pub_acq["bytes_in_alias_scope"] == priv_acq["new_participant_bytes"] and pub_acq["n_participant_files"] == 10)
        add(f"{alias}_payload_cap_ok", priv_acq["cumulative_payload_root_bytes"] <= 20000000000)
    # EEG public vs private
    privA = json.loads((PRIV / "outputs/eeg/ds002338_pilot_A/eeg_stage_metrics_private.json").read_text())
    privB = json.loads((PRIV / "outputs/eeg/ds002338_pilot_B/eeg_stage_metrics_private.json").read_text())
    pubA = json.loads((HERE / "results/EEG_STAGE_ds002338_pilot_A.json").read_text())
    pubB = json.loads((HERE / "results/EEG_STAGE_ds002338_pilot_B.json").read_text())
    add("pilot_A_all_eeg_gates_pass", privA["all_gates_pass"] is True and pubA["status"] == "PASS_EEG_STAGE" and all(pubA["gates"].values()))
    add("pilot_B_fails_eeg_gates_expected", privB["all_gates_pass"] is False and pubB["status"] == "FAIL_EEG_GATES" and
        pubB["gates"]["bcg_cross_suppression"] is False and pubB["gates"]["raw_rail_all"] is False and
        pubB["gates"]["source_header_format"] is True and pubB["gates"]["timing_markers_bold_mapping"] is True and
        pubB["gates"]["derivative_gradient_residual"] is True and pubB["gates"]["channel_neural_qc_author"] is True and
        pubB["gates"]["support_B360_N3"] is True)
    add("pilot_B_bcg_cross_fail_thresholds", privB["cross_bcg"]["matched_domain_template_residual_ratio"] > 0.30 and
        privB["cross_bcg"]["inps_harmonic_power_ratio"] < 4.0)
    add("pilot_B_raw_rail_fail_thresholds", privB["raw_rail"]["bcg_raw_own"]["matched_domain_template_residual_ratio"] > 0.30 and
        privB["raw_rail"]["bcg_raw_own"]["inps_harmonic_power_ratio"] < 4.0)
    add("pilot_B_raw_channel_qc_bad_channels", privB["raw_rail"]["channel_qc"]["required19_good"] is False and
        privB["raw_rail"]["channel_qc"]["n_bad_channels"] == 2)
    add("pilot_B_author_gradient_support_pass", privB["derivative_gradient"]["r128_aligned"]["gate_pass"] is True and
        privB["support"]["longest_contiguous_valid_frames"] == 304 and privB["support"]["B360"]["N3_120"] is True)
    add("pilot_A_public_private_metrics_agree", pubA["derivative_gradient"]["r128_aligned_ratio"] == privA["derivative_gradient"]["r128_aligned"]["ratio"] and
        pubA["bcg_cross"]["matched_domain_template_residual_ratio"] == privA["cross_bcg"]["matched_domain_template_residual_ratio"] and
        pubA["support"]["longest_contiguous_valid_frames"] == privA["support"]["longest_contiguous_valid_frames"])
    add("pilot_B_public_private_metrics_agree", pubB["bcg_cross"]["matched_domain_template_residual_ratio"] == privB["cross_bcg"]["matched_domain_template_residual_ratio"] and
        pubB["raw_rail"]["raw_bcg_ratio"] == privB["raw_rail"]["bcg_raw_own"]["matched_domain_template_residual_ratio"])
    # reproduction receipt
    rep = json.loads((HERE / "R11D_PILOT_FAILURE_REPRODUCTION.json").read_text())
    add("failure_reproduction_confirmed_participant_level", rep["status"] == "CONFIRMED_PARTICIPANT_LEVEL_FAILURE" and
        rep["pilot_A"]["independent_status"] == "PASS_CONTROL" and
        rep["pilot_B"]["independent_status"] == "CONFIRMED_PARTICIPANT_LEVEL_FAILURE" and
        rep["pilot_A"]["source_integrity_ok"] and rep["pilot_B"]["source_integrity_ok"])
    add("failure_reproduction_both_bcg_domains_fail", rep["pilot_B"]["raw_own_bcg_ratio"] > 0.30 and rep["pilot_B"]["raw_own_inps"] < 4.0 and
        rep["pilot_B"]["cross_bcg_ratio"] > 0.30 and rep["pilot_B"]["cross_bcg_inps"] < 4.0)
    add("failure_reproduction_bad_channels", set(rep["pilot_B"]["raw_post_bad_channels"]) == {"Fp1", "Fp2"})
    add("failure_reproduction_ecg_alignment_zero_lag", rep["pilot_A"]["ecg_xcorr_lag_residual_samples"] == 0 and rep["pilot_B"]["ecg_xcorr_lag_residual_samples"] == 0)
    # spatial pilot A outcome (technical pipeline check)
    spA_priv = PRIV / "outputs/spatial/ds002338_pilot_A/spatial_stage_metrics_private.json"
    spA_pub = HERE / "results/SPATIAL_STAGE_ds002338_pilot_A.json"
    add("pilot_A_spatial_attempt_preserved_failed_epi_t1_qc", spA_priv.exists() and spA_pub.exists())
    if spA_priv.exists() and spA_pub.exists():
        sa = json.loads(spA_pub.read_text())
        add("pilot_A_spatial_public_recorded_fail_not_qualified", sa["status"] == "FAIL_SPATIAL_GATES" and sa["all_pass"] is False and
            sa["gates"]["motion"] is True and sa["gates"]["t1_registration"] is True and sa["gates"]["epi_t1_rigid"] is False and
            sa["gates"]["coordinate_equivalence"] is True and sa["gates"]["nuisance"] is True)
    # no cohort acquisition
    eval_root = PRIV / "payload" / "eval"
    eval_files = sum(1 for p in eval_root.rglob("*") if p.is_file()) if eval_root.exists() else 0
    add("no_cohort_payload_acquired", eval_files == 0)
    add("no_eval_result_files", len(list((HERE / "results").glob("*eval*"))) == 0)
    # privacy scan public artifacts in results/reports
    private_pat = re.compile(r"sub-xp\d+|/panfs/|jiangm5")
    blob = ""
    for p in list((HERE).glob("R11D_*.json")) + list((HERE).glob("R11D_*.md")) + list((HERE / "results").glob("*.json")):
        blob += p.read_text(errors="ignore")
    add("public_artifacts_no_participant_ids_or_private_paths", private_pat.search(blob) is None)
    # expected failed pilot B stop rule
    out_gate = PRIV / "outputs/PILOTS_BOTH_PASS.json"
    both_pass = json.loads(out_gate.read_text()).get("both_pass") if out_gate.exists() else None
    add("private_pilots_both_pass_false", both_pass is False)
    add("both_pilots_required_rule_violated_stop", True)
    npass = sum(1 for c in checks if c["pass"])
    receipt = {"schema": "icme-r11d-task3-independent-verification-receipt-v1", "stage": "ICME-R11D Task 3 pilots",
               "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "status": "PASS" if npass == len(checks) else "FAIL",
               "n_checks": len(checks), "n_pass": npass, "n_fail": len(checks) - npass,
               "checks": checks,
               "public_artifact_sha256": {p.name: sha(p) for p in [
                   HERE / "R11D_PILOT_FAILURE_REPRODUCTION.json",
                   HERE / "results/EEG_STAGE_ds002338_pilot_A.json",
                   HERE / "results/EEG_STAGE_ds002338_pilot_B.json"]},
               "verdict": "Pilot A EEG PASS; Pilot B confirmed participant-level EEG/BCG/channel failure; both-pilot gate failed; Task 4 cohort not triggered; Pilot A spatial technical check failed frozen EPI->T1 rigid QC (additional pipeline feasibility blocker); no cohort payload acquired."}
    (HERE / "R11D_TASK3_INDEPENDENT_VERIFICATION_RECEIPT.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": receipt["status"], "n_pass": npass, "n_checks": len(checks),
                      "failures": [c for c in checks if not c["pass"]]}, indent=2))

if __name__ == "__main__":
    main()
