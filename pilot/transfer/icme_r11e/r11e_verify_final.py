#!/usr/bin/env python3
"""ICME-R11E final independent public/private boundary verification (no new signal processing)."""
from __future__ import annotations
import hashlib, json, os, pathlib, re, subprocess, sys, time
HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = WT.parent / 'runs' / 'icme-r11e-internal'
def sha(p): return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def load(name): return json.loads((HERE / name).read_text())
checks = {}
def ck(name, cond):
    checks[name] = bool(cond)
# 1-3 Task1
t1r = load('R11E_TASK1_INDEPENDENT_VERIFICATION_RECEIPT.json')
ck('task1_receipt_pass_16', t1r.get('status') == 'PASS' and t1r.get('n_checks') == 16 and t1r.get('n_pass') == 16)
t1j = load('R11E_TASK1_SOURCE_AUDIT.json')
ck('task1_audit_unavailable_recorded', 'unavailable' in json.dumps(t1j).lower())
ck('task1_audit_md_present', (HERE / 'R11E_TASK1_SOURCE_AUDIT.md').stat().st_size > 1000)
# 4-11 Task2
m2 = load('R11E_DS002158_FREEZE_MANIFEST.json')
h2ok = all(sha(WT / rel) == h for rel, h in m2.get('frozen_files', {}).items()) and all(sha(WT / rel) == h for rel, h in m2.get('script_hashes', {}).items())
ck('task2_freeze_manifest_hashes_match', h2ok)
m2a = load('R11E_TASK2_DS002158_METADATA_AUDIT.json')
ck('task2_tr_1_28_and_111_runs_20_participants', m2a['tr_reconciliation']['actual_raw_bold_tr_s'].get('1.28') == 118 and m2a['run_pairing_and_eligibility']['strict_metadata_eligible_runs'] == 111 and m2a['run_pairing_and_eligibility']['strict_metadata_eligible_participants'] == 20)
syn = load('R11E_DS002158_SYNTHETIC_QUALIFICATION_RESULTS.json')
ck('task2_synthetic_pass_2_of_2', syn.get('status') == 'PASS' and len(syn.get('fixtures', [])) == 2 and all(f.get('ok') for f in syn['fixtures']))
pa = load('results/DS002158_STAGE_ds002158_pilot_A.json'); pb = load('results/DS002158_STAGE_ds002158_pilot_B.json')
ck('task2_pilot_A_fail_only_channel', pa['status'] == 'FAIL_EEG_GATES' and pa['eeg']['gates']['channel_neural'] is False and all(v for k, v in pa['eeg']['gates'].items() if k != 'channel_neural'))
ck('task2_pilot_B_fail_only_bcg', pb['status'] == 'FAIL_EEG_GATES' and pb['eeg']['gates']['bcg'] is False and all(v for k, v in pb['eeg']['gates'].items() if k != 'bcg'))
aca = load('results/DS002158_ACQUIRE_ds002158_pilot_A.json'); acb = load('results/DS002158_ACQUIRE_ds002158_pilot_B.json')
ck('task2_payload_total_7021891552', aca['bytes_in_alias_scope'] + acb['bytes_in_alias_scope'] == 7021891552 and acb['cumulative_payload_bytes'] == 7021891552)
bd = load('R11E_TASK2_DS002158_BOLD_DIAGNOSTIC.json')
ck('task2_bold_diagnostic_coverage_fail_ls_verified', all(v['atlas_coverage_min'] < 1.0 and v['independent_ls']['status'] == 'verified' and v['nuisance']['rank'] >= 20 for v in bd['tests'].values()))
ck('task2_repair001_original_preserved', (HERE / 'attempts_bold_v1_before_repair001.py').exists() and any(r.get('id') == '001_bold_headmove_shape_tuple' for r in m2.get('repairs', [])))
# 12-18 Task3
m3 = load('R11E_DS003768_FREEZE_MANIFEST.json')
ck('task3_manifest_hashes_match', all(sha(WT / rel) == h for rel, h in m3['frozen_files'].items()) and sha(HERE / 'R11E_DS003768_EXPOSED_PILOT_EVALUATION.json') == m3['result_sha256'])
e3 = load('R11E_DS003768_EXPOSED_PILOT_EVALUATION.json')['evaluation']
ck('task3_raw_flat_T8_diagnostic', e3['pilot_B']['obs3']['raw_integrity']['flat_channel_names'] == ['T8'] and e3['pilot_B']['ssp2']['raw_integrity']['flat_channel_names'] == ['T8'] and e3['pilot_A']['obs3']['raw_integrity']['pass'] and e3['pilot_C']['ssp2']['raw_integrity']['pass'])
ck('task3_obs3_only_A_passes', e3['pilot_A']['obs3']['all_pass'] and not e3['pilot_B']['obs3']['all_pass'] and not e3['pilot_C']['obs3']['all_pass'])
ck('task3_ssp2_only_C_passes', e3['pilot_C']['ssp2']['all_pass'] and not e3['pilot_A']['ssp2']['all_pass'] and not e3['pilot_B']['ssp2']['all_pass'])
ck('task3_repair_attempts_preserved', all((HERE / f).exists() for f in ['attempts_ds003768_evaluate_v1_before_repair001.py','attempts_ds003768_config_v1_before_repair001.json','attempts_ds003768_evaluation_v1_before_repair001.json','attempts_ds003768_evaluate_v2_branch_typo_before_repair002.py','attempts_ds003768_evaluate_v3_label_mismatch_before_repair003.py','attempts_ds003768_config_v3_before_repair003.json','attempts_ds003768_evaluation_v3_label_mismatch_before_repair003.json']))
ap = load('R11E_TASK3_DS003768_ALTERNATIVE_RUN_POLICY.json')
ck('task3_alt_run_policy_metadata_only', ap['dataset']['rest_eeg_runs_total'] == 66 and ap['exposure_status']['run_2_signal_accessed_in_r11e'] is False and ap['outcome'].startswith('NO_ADDITIONAL_DATASET_QUALIFIED'))
ck('task3_report_present', (HERE / 'R11E_TASK3_DS003768_RECOVERY_REPORT.md').stat().st_size > 1000)
# 19-24 Task4
m4 = load('R11E_DS002725_PROVENANCE_FREEZE_MANIFEST.json')
ck('task4_manifest_hashes_match', all(sha(WT / rel) == h for rel, h in m4['frozen_files'].items()))
a4 = load('R11E_DS002725_PROVENANCE_AUDIT.json'); r4 = a4['results']
ck('task4_replay_all_ok', all(r['aas_plus_ssp2_replay']['replay_ok'] for r in r4.values()) and a4['replay_all_ok'] is True)
ck('task4_raw_unfiltered_gradient_present_all', all(r['raw_native_1000hz']['gradient_unfiltered_template']['ratio'] > 0.10 for r in r4.values()))
ck('task4_raw_bcg_present_all', all(r['raw_native_1000hz']['bcg_template_over_signal_fraction'] > 0.05 for r in r4.values()))
ck('task4_double_correction_not_supported_no_acquisition', all(not r['frozen_classification']['double_correction_supported'] for r in r4.values()) and a4['further_participant_acquisition_authorized'] is False)
ck('task4_source_audit_summary_present', all(k in a4['source_audit_summary'] for k in ['paper_preprocessing_text','provider_documentation','software_availability']) and (HERE / 'R11E_TASK4_DS002725_PROVENANCE_AUDIT.md').stat().st_size > 1000)
# 25-27 Task5 + resources
t5 = load('R11E_TASK5_TIER_FREEZE_AND_OUTCOME.json')
ck('task5_tiers_frozen_not_triggered', all(t5['tier_authorization'][k] == 'NOT_TRIGGERED_UNQUALIFIED' for k in ['Tier_A','Tier_B','Tier_C']) and t5['cohort_acquisition_performed'] is False)
ck('task5_zero_cohort_caches_manifests', t5['private_verified_caches_prepared']['cohort_caches'] == 0 and t5['private_verified_caches_prepared']['analysis_ready_cohort_manifests'] == 0)
priv_bytes = sum(f.stat().st_size for f in PRIV.rglob('*') if f.is_file())
ledger = (HERE / 'R11E_RESOURCE_LEDGER.md').read_text()
ck('resources_payload_and_private_within_caps', '7,021,891,552' in ledger and '7,360,736,605' in ledger and priv_bytes <= 65_000_000_000 and 7_021_891_552 <= 35_000_000_000)
# 28-30 public safety/progress/report
public_files = [f for f in HERE.rglob('*') if f.is_file() and f.suffix in ('.json','.md','.py') and '__pycache__' not in f.parts]
unsafe = []
for f in public_files:
    t = f.read_text(errors='ignore')
    if (os.sep + 'panfs' + os.sep) in t or re.search(r'sub-\d+', t):
        unsafe.append(f.name)
ck('public_safety_no_private_paths_or_participant_ids', len(unsafe) == 0)
prog = load('R11E_TASK_PROGRESS.json')
ck('progress_final_no_dataset_qualified', prog['status'] == 'COMPLETE_NO_ADDITIONAL_DATASET_QUALIFIED_STOP_AFTER_R11E' and prog['tasks']['task2_ds002158_recovery']['cohort_authorized'] is False and prog['tasks']['task3_ds003768_recovery']['cohort_authorized'] is False and prog['tasks']['task5_cohort_preparation']['cohort_caches'] == 0)
rep = (HERE / 'R11E_FINAL_REPORT.md').read_text()
ck('final_report_decision_present', 'NO ADDITIONAL DATASET QUALIFIED' in rep and 'STOP AFTER ICME-R11E' in rep)
# 31-32 preservation + receipt count
diff = subprocess.run(['git','-C',str(WT),'diff','--quiet','HEAD','--','pilot/transfer/icme_r11b','pilot/transfer/icme_r11c','pilot/transfer/icme_r11d'], capture_output=True)
ck('prior_r11bcd_artifacts_unchanged_in_worktree', diff.returncode == 0)
ck('task4_raw_bcg_larger_than_ssp_post_all', all(r['raw_native_1000hz']['bcg_1_35hz_template']['template_rms'] > r['aas_plus_ssp2_replay']['bcg']['post_template']['template_rms'] for r in r4.values()))
# receipt
n = len(checks); npass = sum(1 for v in checks.values() if v)
receipt = {
    'schema': 'icme-r11e-final-independent-verification-receipt-v1',
    'stage': 'ICME-R11E final public/private verification',
    'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    'status': 'PASS' if npass == n else 'FAIL',
    'n_checks': n, 'n_pass': npass, 'n_fail': n - npass,
    'checks': checks,
    'private_storage_bytes_observed': priv_bytes,
    'public_safety_unsafe_files': unsafe,
    'note': 'Independent read-only verification of frozen file hashes, public aggregates, private-safe boundaries, replay/audit claims and preservation of R11B/C/D public/private-stage artifacts; no new signal processing or scientific outcome access.'
}
(HERE / 'R11E_FINAL_INDEPENDENT_VERIFICATION_RECEIPT.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps({'status': receipt['status'], 'n_checks': n, 'n_pass': npass, 'n_fail': n - npass, 'failures': [k for k, v in checks.items() if not v], 'priv_bytes': priv_bytes}, indent=2))
sys.exit(0 if npass == n else 1)
