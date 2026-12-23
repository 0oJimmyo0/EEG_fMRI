#!/usr/bin/env python3
"""ICME-R11F final independent public/private verification receipt."""
from __future__ import annotations
import hashlib, json, os, pathlib, re, subprocess, sys, time
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = WT.parent / 'runs' / 'icme-r11f-internal'
def sha(p): return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def load(name): return json.loads((HERE / name).read_text())
def longest(mask):
    best = cur = 0
    for v in np.asarray(mask, dtype=bool):
        if v: cur += 1; best = max(best, cur)
        else: cur = 0
    return best
checks = {}
def ck(k, v): checks[k] = bool(v)
man = load('R11F_FREEZE_MANIFEST.json')
ck('freeze_manifest_hashes_match', all(sha(WT / rel) == h for rel, h in man['frozen_files'].items()))
cfg = load('R11F_FROZEN_CONFIG.json')
ck('dataset_pin_and_freeze_status', cfg['dataset']['openneuro_id'] == 'ds003768' and cfg['dataset']['tag'] == '1.0.13' and cfg['dataset']['snapshot_commit'] == 'a3b1ccbc491ab764618bda8611311eb710ebbe38' and cfg['status'] == 'FROZEN_BEFORE_NEW_SIGNAL_ACCESS' and man['status'] == 'FROZEN_BEFORE_NEW_SIGNAL_ACCESS')
sel = load('R11F_TASK1_SELECTION_AND_ALLOWLIST_SUMMARY.json')
ck('selection_counts_30_6_24_excluded3', sel['selection']['unexposed_rest_run2_participants'] == 30 and sel['selection']['screening_participants'] == 6 and sel['selection']['continuation_participants'] == 24 and sel['selection']['prior_exposed_pilots_excluded'] == 3)
ck('preflight_payload_bytes_match', sel['allowlist_preflight']['bytes_task2_six'] == 1677616016 and sel['allowlist_preflight']['bytes_all30'] == 8410069838 and sel['allowlist_preflight']['bytes_task3_remaining24'] == 6732459327 and sel['allowlist_preflight']['all30_within_payload_cap'] is True)
# private selection/order consistency
priv_sel = json.loads((PRIV / 'metadata/selection_input_private.json').read_text())
order = json.loads((PRIV / 'outputs/r11f_order_private.json').read_text())
un = [x for x in priv_sel['unexposed_participants'] if x not in set(priv_sel['exposed_prior_pilots'])]
recomputed = sorted(un, key=lambda s: hashlib.sha256(('icme-r11f-screen|20261223|' + s).encode()).hexdigest())
ck('selection_order_recomputed_from_private_ids', [order['alias_to_participant'][f'ds003768_run2_{i:02d}'] for i in range(1, 31)] == recomputed and len(set(priv_sel['exposed_prior_pilots'])) == 3 and not (set(priv_sel['exposed_prior_pilots']) & set(un)))
ck('screen_continuation_partition', order['stage_aliases']['task2_screen'] == [f'ds003768_run2_{i:02d}' for i in range(1, 7)] and order['stage_aliases']['task3_continuation'] == [f'ds003768_run2_{i:02d}' for i in range(7, 31)] and len(order['alias_to_participant']) == 30)
# allowlists and acquisition
a2 = json.loads((PRIV / 'receipts/R11F_ALLOWLIST_TASK2_SCREEN_PRIVATE.json').read_text()); a3 = json.loads((PRIV / 'receipts/R11F_ALLOWLIST_TASK3_CONTINUATION_PRIVATE.json').read_text()); aa = json.loads((PRIV / 'receipts/R11F_ALLOWLIST_ALL30_PRIVATE.json').read_text())
ck('private_allowlists_exact_counts_bytes', a2['allowlist_objects'] == 58 and a2['allowlist_bytes'] == 1677616016 and a3['allowlist_objects'] == 220 and a3['allowlist_bytes'] == 6732459327 and aa['allowlist_objects'] == 274 and aa['allowlist_bytes'] == 8410069838)
acq = json.loads((PRIV / 'receipts/R11F_ACQ_TASK2_SCREEN_PRIVATE.json').read_text())
ck('task2_acquisition_exact_verified', acq['allowlist_objects'] == 58 and acq['transferred_objects'] == 58 and acq['transferred_bytes'] == 1677616016 and acq['pre_transfer_provider_verification_passed'] and acq['post_transfer_size_and_checksum_verification_passed'] and acq['post_transfer_exact_allowlist_match'])
t2raw = PRIV / 'payload/task2_screen'
files_t2 = [p for p in t2raw.rglob('*') if p.is_file()]
ck('task2_payload_files_match_58_no_extra', len(files_t2) == 58 and sum(p.stat().st_size for p in files_t2) == 1677616016)
ck('task3_remaining_payload_not_acquired', not (PRIV / 'receipts/R11F_ACQ_TASK3_CONTINUATION_PRIVATE.json').exists() and not (PRIV / 'payload/task3_continuation').exists())
# synthetic
syn = load('R11F_SYNTHETIC_QUALIFICATION_RESULTS.json')
o = syn['arm_summary']['obs3']; s = syn['arm_summary']['ssp2']
ck('synthetic_obs3_fails_retention_preserved', o['synthetic_pass_all_seeds'] is False and o['synthetic_neural_retention_pass_all_seeds'] is False and all(x < 0.85 for x in o['broadband_slopes']) and all(x < 0.85 for x in o['alpha_slopes']))
ck('synthetic_ssp2_passes_all_seeds', s['synthetic_pass_all_seeds'] is True and s['synthetic_neural_retention_pass_all_seeds'] is True and all(0.85 <= x <= 1.15 for x in s['broadband_slopes']) and all(0.85 <= x <= 1.15 for x in s['alpha_slopes']))
# public results
arms = ['obs3', 'ssp2']; aliases = [f'ds003768_run2_{i:02d}' for i in range(1, 7)]
pub_ok = True; recomputed_counts = {a: [] for a in arms}; common_real = []
support_ok = True; gate_consistent = True
for al in aliases:
    sp = load(f'results/SPATIAL_STAGE_{al}.json')
    pub_ok &= bool(sp.get('all_spatial_core_pass'))
    common = True
    for arm in arms:
        r = load(f'results/EEG_STAGE_{al}_{arm}.json')
        private_r = json.loads((PRIV / 'outputs/eeg' / al / arm / 'metrics_private.json').read_text())
        pub_ok &= (bool(r['all_eeg_pass']) == bool(private_r.get('all_eeg_pass')))
        # recompute support longest from saved valid mask
        npz = np.load(str(PRIV / 'outputs/eeg' / al / arm / 'eeg_processed_private.npz'))
        lm = longest(npz['valid_mask'])
        support_ok &= (lm == int(r['support']['longest_contiguous_valid_frames']) and bool(r['support']['B360']['N3_120']) == bool(lm >= 120))
        gates = r['gates']
        recomputed_gate = bool(all(gates.values()))
        gate_consistent &= (recomputed_gate == bool(r['all_eeg_pass']))
        sp_arm = bool(sp['arms'][arm]['all_pass'])
        real = bool(r['all_eeg_pass'] and sp_arm)
        if real: recomputed_counts[arm].append(al)
        common &= real
    if common: common_real.append(al)
ck('public_results_12_eeg_6_spatial_exist_consistent', pub_ok and gate_consistent)
ck('support_masks_recompute_all_12_matches', support_ok)
ck('obs3_real_pass_3_aliases_02_04_06', recomputed_counts['obs3'] == ['ds003768_run2_02', 'ds003768_run2_04', 'ds003768_run2_06'])
ck('ssp2_real_pass_2_aliases_02_06', recomputed_counts['ssp2'] == ['ds003768_run2_02', 'ds003768_run2_06'])
ck('common_real_passing_2_aliases_02_06', common_real == ['ds003768_run2_02', 'ds003768_run2_06'])
# per-arm failure reasons from private/public metrics (spot checks)
r01o = load('results/EEG_STAGE_ds003768_run2_01_obs3.json'); r01s = load('results/EEG_STAGE_ds003768_run2_01_ssp2.json')
r03o = load('results/EEG_STAGE_ds003768_run2_03_obs3.json'); r03s = load('results/EEG_STAGE_ds003768_run2_03_ssp2.json')
r04s = load('results/EEG_STAGE_ds003768_run2_04_ssp2.json'); r05o = load('results/EEG_STAGE_ds003768_run2_05_obs3.json'); r05s = load('results/EEG_STAGE_ds003768_run2_05_ssp2.json')
ck('obs3_failures_bcg_inps_or_support', (r01o['bcg']['inps_harmonic_power_ratio'] < 4.0) and (r03o['bcg']['inps_harmonic_power_ratio'] < 4.0 and r03o['support']['longest_contiguous_valid_frames'] < 120) and (r05o['bcg']['inps_harmonic_power_ratio'] < 4.0 and r05o['support']['longest_contiguous_valid_frames'] < 120))
ck('ssp2_failures_bcg_channel_support', (r01s['bcg']['matched_domain_template_residual_ratio'] > 0.30) and (r03s['channel_qc_standard19']['n_bad_channels'] >= 1 and 'Fp1' in r03s['channel_qc_standard19']['bad_channels'] and 'Fp2' in r03s['channel_qc_standard19']['bad_channels']) and (r04s['support']['longest_contiguous_valid_frames'] < 120) and (r05s['support']['longest_contiguous_valid_frames'] < 120))
sp_all = [load(f'results/SPATIAL_STAGE_{al}.json') for al in aliases]
ck('spatial_all6_core_pass_motion_reg_ls_nuisance', all(x['all_spatial_core_pass'] and x['motion_qc']['all_pass'] and x['registration_qc']['all_pass'] and x['independent_ls_recompute']['status'] == 'verified' and x['roi_metrics']['zero_variance_rois'] == 0 and x['nuisance_summary']['rank'] == 27 and x['roi_metrics']['shape'] == [265, 64] for x in sp_all))
ck('spatial_runtime_versions_recorded', all(x.get('runtime_versions',{}).get('SimpleITK','').startswith('2.5.7') and x.get('runtime_versions',{}).get('nilearn') == '0.12.0' for x in sp_all))
ck('spatial_no_sdc_no_slice_timing_disclosed', all('not applied' in x['anatomy_checks']['sdc_status'] and 'not interpolated' in x['anatomy_checks']['slice_timing_status'] and x['anatomy_checks']['fieldmap_matches_bold_grid'] and x['anatomy_checks']['t1_finite'] and x['anatomy_checks']['fieldmap_finite'] for x in sp_all))
# private spatial caches targets finite/shape
cache_ok = True; motion_ok = True; nuisance_ok = True
for al in aliases:
    c = PRIV / 'analysis_ready' / al
    tr = np.load(str(c / 'difumo64_targets_raw_private.npy')); te = np.load(str(c / 'difumo64_targets_resid_private.npy'))
    nu = np.load(str(c / 'nuisance_matrix_private.npy')); mp = np.load(str(c / 'motion_params_private.npy'))
    cache_ok &= (tr.shape == (265, 64) and te.shape == (265, 64) and bool(np.isfinite(tr).all()) and bool(np.isfinite(te).all()))
    motion_ok &= (mp.shape == (265, 6) and bool(np.isfinite(mp).all()))
    nuisance_ok &= (nu.shape == (265, 27) and bool(np.isfinite(nu).all()))
ck('private_caches_targets_finite_265x64', cache_ok)
ck('private_motion_params_finite_265x6', motion_ok)
ck('private_nuisance_finite_265x27', nuisance_ok)
# aggregation decision
agg = load('R11F_TASK2_SCREEN_RESULTS.json')
ck('aggregate_qualified_counts_0_and_2_common_0', agg['arm_summary']['obs3']['qualified_pass_count'] == 0 and agg['arm_summary']['ssp2']['qualified_pass_count'] == 2 and agg['common_real_passing_count'] == 2 and agg['common_qualified_passing_count'] == 0 and agg['progression_decision'] == 'STOP_NO_GO_TASK2_SCREEN')
ck('aggregate_real_counts_3_and_2', agg['arm_summary']['obs3']['real_pass_count'] == 3 and agg['arm_summary']['ssp2']['real_pass_count'] == 2)
ck('no_task3_public_or_private_cohort_manifest', not (HERE / 'R11F_TASK3_COHORT_RESULTS.json').exists() and not (PRIV / 'outputs/eligibility_manifests').exists() and not (PRIV / 'receipts/R11F_TASK3_COHORT_SUMMARY_PRIVATE.json').exists())
# resources
priv_bytes = sum(f.stat().st_size for f in PRIV.rglob('*') if f.is_file())
ledger = (HERE / 'R11F_RESOURCE_LEDGER.md').read_text()
ck('payload_cap_and_ledger_match', 1677616016 <= 25_000_000_000 and '1,677,616,016' in ledger and '8,410,069,838' in ledger)
ck('private_storage_cap_and_ledger_match', priv_bytes <= 50_000_000_000 and f'{priv_bytes:,}' in ledger)
ck('resource_limits_recorded_gpu0', '120 core-hours' in ledger and '48 GB' in ledger and 'GPU 0' in ledger and '≤8' in ledger)
# progress/reports/repairs
prog = load('R11F_TASK_PROGRESS.json')
ck('progress_final_stop_no_go', prog['status'] == 'COMPLETE_STOP_NO_GO_TASK2_SCREEN' and prog['tasks']['task2_six_participant_screen']['progression_decision'] == 'STOP_NO_GO_TASK2_SCREEN' and prog['tasks']['task3_conditional_cohort']['status'] == 'NOT_TRIGGERED_TASK2_NO_GO')
rep = (HERE / 'R11F_FINAL_REPORT.md').read_text(); rep2 = (HERE / 'R11F_TASK2_SCREEN_REPORT.md').read_text()
ck('final_reports_decision_and_limitations', 'NO-GO_TASK2_SCREEN' in rep and 'STOP AFTER ICME-R11F' in rep and 'STOP_NO_GO_TASK2_SCREEN' in rep2 and 'synthetic' in rep.lower())
ck('repair_attempts_and_records_preserved', (HERE / 'attempts_r11f_eeg_lib_v1_before_repair001.py').exists() and (HERE / 'attempts_r11f_eeg_stage_v1_before_repair002.py').exists() and (HERE / 'R11F_REPAIR_RECORD.md').exists() and len(man.get('repair_records', [])) >= 3)
# public safety
bad = []
for f in HERE.rglob('*'):
    if not f.is_file() or '__pycache__' in f.parts or f.suffix not in ('.json','.md','.py'): continue
    t = f.read_text(errors='ignore')
    if (os.sep + 'panfs' + os.sep) in t or re.search(r'sub-\d+', t): bad.append(f.name)
ck('public_safety_no_private_paths_or_participant_ids', len(bad) == 0)
prior = subprocess.run(['git','-C',str(WT),'diff','--quiet','HEAD','--','pilot/transfer/icme_r11b','pilot/transfer/icme_r11c','pilot/transfer/icme_r11d','pilot/transfer/icme_r11e'], capture_output=True)
ck('prior_r11bcde_artifacts_unchanged', prior.returncode == 0)
ck('task1_allowlist_preflight_objects_root4_perparticipant9', sel['allowlist_preflight']['root_metadata_objects'] == 4 and sel['allowlist_preflight']['per_participant_objects'] == 9 and len(priv_sel['exposed_prior_pilots']) == 3)
n = len(checks); npass = sum(1 for v in checks.values() if v)
receipt = {'schema':'icme-r11f-final-independent-verification-receipt-v1','stage':'ICME-R11F final public/private verification',
           'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'status':'PASS' if npass == n else 'FAIL',
           'n_checks':n,'n_pass':npass,'n_fail':n-npass,'checks':checks,'private_storage_bytes_observed':priv_bytes,
           'decision':'STOP_NO_GO_TASK2_SCREEN','public_safety_unsafe_files':bad,
           'note':'Independent read-only verification of frozen hashes, deterministic selection, exact acquisition allowlist/checksums, synthetic and real gate outcomes, support recomputation, spatial caches/targets, no Task3 payload/manifest, resource caps, prior-stage preservation and public safety; no new signal processing.'}
(HERE / 'R11F_FINAL_INDEPENDENT_VERIFICATION_RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps({'status':receipt['status'],'n_checks':n,'n_pass':npass,'n_fail':n-npass,'failures':[k for k,v in checks.items() if not v],'priv_bytes':priv_bytes},indent=2))
sys.exit(0 if npass == n else 1)
