#!/usr/bin/env python3
"""ICME-R11F Task2 screen aggregation / Task3 cohort eligibility and frozen roles.

Public artifacts are alias-only aggregate summaries; participant mappings,
private manifests, caches and checksums remain in the isolated private root.
"""
from __future__ import annotations
import argparse, hashlib, json, math, pathlib, sys, time
import numpy as np
from r11f_common import PRIV, HERE, utc, check_freeze
FOLDS_B = 5; FOLDS_C = 3

def wilson(k, n, z=1.959963984540054):
    if n == 0: return [None, None]
    p = k / n; den = 1 + z*z/n; c = (p + z*z/(2*n)) / den
    h = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return [max(0.0, c-h), min(1.0, c+h)]

def load_arm_result(alias, arm):
    ep = HERE / 'results' / f'EEG_STAGE_{alias}_{arm}.json'; sp = HERE / 'results' / f'SPATIAL_STAGE_{alias}.json'
    e = json.loads(ep.read_text()) if ep.exists() else None; s = json.loads(sp.read_text()) if sp.exists() else None
    eeg_pass = bool(e and e.get('all_eeg_pass'))
    spatial_pass = bool(s and s.get('arms',{}).get(arm,{}).get('all_pass'))
    real_pass = bool(eeg_pass and spatial_pass)
    gates = e.get('gates') if e else None
    fail = []
    if not e: fail.append('missing_eeg_result')
    else:
        for k,v in (e.get('gates') or {}).items():
            if not v: fail.append('eeg_' + k)
    if not s: fail.append('missing_spatial_result')
    else:
        spcore = s.get('all_spatial_core_pass', False)
        if not spcore: fail.append('spatial_core')
        if not spatial_pass: fail.append('arm_spatial_combined')
    return {'real_pass': real_pass, 'eeg_pass': eeg_pass, 'spatial_pass': spatial_pass,
            'eeg_gates': gates, 'spatial_core_pass': bool(s and s.get('all_spatial_core_pass')),
            'support': (e or {}).get('support'), 'failure_reasons': fail}

def collect(aliases, arms, qualified_arm):
    out = {}; counts = {a: 0 for a in arms}; real_counts = {a: 0 for a in arms}; common_real = 0; common_q = 0
    for al in aliases:
        row = {'alias': al, 'arms': {}}
        all_real = True; all_q = True
        for arm in arms:
            rr = load_arm_result(al, arm); qp = bool(rr['real_pass'] and qualified_arm[arm])
            rr['qualified_pipeline'] = bool(qualified_arm[arm]); rr['qualified_pass'] = qp
            row['arms'][arm] = rr
            if rr['real_pass']: real_counts[arm] += 1
            if qp: counts[arm] += 1
            all_real &= rr['real_pass']; all_q &= qp
        row['common_real_pass'] = bool(all_real); row['common_qualified_pass'] = bool(all_q)
        if all_real: common_real += 1
        if all_q: common_q += 1
        out[al] = row
    return out, counts, real_counts, common_real, common_q

def build_arm_meta(arms, qualified_arm, counts, real_counts, n):
    m = {}
    for arm in arms:
        k = counts[arm]; kr = real_counts[arm]; ci = wilson(k, n); cir = wilson(kr, n)
        p = k / n if n else None; pr = kr / n if n else None
        m[arm] = {'qualified_pipeline': bool(qualified_arm[arm]), 'qualified_pass_count': k, 'real_pass_count': kr,
                  'n_screened': n, 'qualified_fraction': p, 'real_fraction': pr,
                  'qualified_wilson_95ci': ci, 'real_wilson_95ci': cir,
                  'projected_30_total_qualified_point': (k + 24*p) if n == 6 else None,
                  'projected_30_total_qualified_wilson_range': ([k + 24*ci[0], k + 24*ci[1]] if (n == 6 and ci[0] is not None) else None),
                  'projected_30_total_real_point': (kr + 24*pr) if n == 6 else None,
                  'projected_30_total_real_wilson_range': ([kr + 24*cir[0], kr + 24*cir[1]] if (n == 6 and cir[0] is not None) else None)}
    return m

def assign_roles(eligible_aliases, order, arms_label):
    # deterministic by participant ID; private output only
    p_by_alias = order['alias_to_participant']; screen = set(order['stage_aliases']['task2_screen'])
    elig = sorted(eligible_aliases); n = len(elig); pids = [p_by_alias[a] for a in elig]
    def hk(seed, a): return hashlib.sha256((seed + '|' + p_by_alias[a]).encode()).hexdigest()
    res = {'set_label': arms_label, 'n_eligible': n, 'eligible_aliases': elig}
    if n >= 20:
        tier = 'Tier_A'
        core = sorted([a for a in elig if a in screen], key=lambda a: hk('icme-r11f-role-screen|20261223', a))
        cont = [a for a in elig if a not in screen]
        cont_sorted = sorted(cont, key=lambda a: hk('icme-r11f-role-core|20261223', a))
        for a in cont_sorted:
            if len(core) < 10: core.append(a)
        core_set = set(core); ev = [a for a in cont_sorted if a not in core_set]
        if len(core) < 10 or len(ev) < 10:
            tier = 'NO_GO_INSUFFICIENT_CORE_OR_UNTOUCHED_EVAL'
        res.update({'tier': tier, 'training_core_aliases': core, 'untouched_evaluation_aliases': ev,
                    'n_training_core': len(core), 'n_untouched_evaluation': len(ev),
                    'rule': 'eligible screen aliases training-core only; deterministic continuation core fill to 10; remaining eligible continuation untouched evaluation; require >=10 untouched'})
    elif 14 <= n <= 19:
        tier = 'Tier_B'; sorted_all = sorted(elig, key=lambda a: hk('icme-r11f-tier-b-fold-order|20261223', a))
        folds = [sorted_all[i::FOLDS_B] for i in range(FOLDS_B)]
        res.update({'tier': tier, 'outer_cv_folds': folds, 'n_folds': FOLDS_B,
                    'technical_screen_exposed_aliases': sorted([a for a in elig if a in screen]),
                    'continuation_aliases': sorted([a for a in elig if a not in screen]),
                    'rule': 'all eligible used in 5-fold balanced participant-disjoint outer CV; screen exposure disclosed; no untouched-evaluation claim'})
    elif 10 <= n <= 13:
        tier = 'Tier_C'; sorted_all = sorted(elig, key=lambda a: hk('icme-r11f-tier-c-fold-order|20261223', a))
        folds = [sorted_all[i::FOLDS_C] for i in range(FOLDS_C)]
        res.update({'tier': tier, 'outer_cv_folds': folds, 'n_folds': FOLDS_C,
                    'reduced_allocation': 'exploratory B360 N3/N6 primary; N9 report-only; B720 not primary; no confirmatory/untouched claim',
                    'technical_screen_exposed_aliases': sorted([a for a in elig if a in screen]),
                    'rule': '10-13 eligible exploratory 3-fold participant-disjoint outer CV only'})
    else:
        tier = 'NO_GO_BELOW_10'
        res.update({'tier': tier, 'rule': 'below 10 eligible: NO-GO'})
    res['private_roles_by_alias'] = {a: {'participant_private': p_by_alias[a], 'technical_screen_exposed': a in screen} for a in elig}
    return res

def duplicate_check(aliases):
    hashes = {}; eeg_hashes = {}; bold_hashes = {}; fp = {}
    for rec_name in ['R11F_ACQ_TASK2_SCREEN_PRIVATE.json','R11F_ACQ_TASK3_CONTINUATION_PRIVATE.json']:
        p = PRIV / 'receipts' / rec_name
        if p.exists():
            d = json.loads(p.read_text())
            for obj in d.get('objects', []):
                path = obj['path']; sh = obj['sha256']
                if path.endswith('_eeg.eeg'): eeg_hashes[path] = sh
                if path.endswith('_bold.nii.gz'): bold_hashes[path] = sh
    for al in aliases:
        sp = PRIV / 'outputs/spatial' / al / 'spatial_metrics_private.json'
        if sp.exists(): fp[al] = json.loads(sp.read_text()).get('bold_mean_fingerprint')
    eeg_unique = len(set(eeg_hashes.values())) == len(eeg_hashes)
    bold_unique = len(set(bold_hashes.values())) == len(bold_hashes)
    fp_unique = len(set(fp.values())) == len(fp) if fp else None
    # pairwise raw ROI target correlation check
    targets = []
    for al in aliases:
        p = PRIV / 'analysis_ready' / al / 'difumo64_targets_raw_private.npy'
        if p.exists():
            arr = np.load(str(p)); targets.append(arr.reshape(-1).astype(np.float64))
    max_corr = None; flagged = False
    if len(targets) > 1:
        M = np.stack(targets); C = np.corrcoef(M); np.fill_diagonal(C, 0.0); max_corr = float(np.nanmax(np.abs(C)))
        flagged = bool(max_corr > 0.999)
    return {'eeg_raw_object_hashes_checked': len(eeg_hashes), 'eeg_raw_hashes_unique': bool(eeg_unique),
            'bold_raw_object_hashes_checked': len(bold_hashes), 'bold_raw_hashes_unique': bool(bold_unique),
            'bold_mean_fingerprints_checked': len(fp), 'bold_mean_fingerprints_unique': fp_unique,
            'n_target_series_compared': len(targets), 'pairwise_target_abs_corr_max_offdiag': max_corr,
            'possible_signal_duplicate_flag': bool(flagged), 'pass': bool(eeg_unique and bold_unique and (fp_unique is not False) and not flagged)}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--mode', required=True, choices=['task2','task3']); args = ap.parse_args()
    cfg, man = check_freeze(); order = json.loads((PRIV / 'outputs/r11f_order_private.json').read_text())
    arms = ['obs3','ssp2']; syn_path = HERE / 'R11F_SYNTHETIC_QUALIFICATION_RESULTS.json'
    syn = json.loads(syn_path.read_text()) if syn_path.exists() else None
    qual_arm = {arm: bool(syn and syn.get('arm_summary',{}).get(arm,{}).get('synthetic_pass_all_seeds')) for arm in arms}
    if args.mode == 'task2':
        aliases = order['stage_aliases']['task2_screen']; rows, counts, real_counts, common_real, common_q = collect(aliases, arms, qual_arm)
        meta = build_arm_meta(arms, qual_arm, counts, real_counts, len(aliases))
        progress = bool(any(qual_arm[a] and counts[a] >= 3 for a in arms))
        decision = 'CONTINUE_TO_TASK3' if progress else 'STOP_NO_GO_TASK2_SCREEN'
        out = {'schema':'icme-r11f-task2-screen-results-v1','created_utc':utc(),'stage':'Task2 initial six-participant screen',
               'screened_alias_count':len(aliases),'synthetic_arm_qualification':qual_arm,
               'arm_summary':meta,'common_real_passing_count':common_real,'common_qualified_passing_count':common_q,
               'per_alias_results':rows,'progression_rule':'either synthetic-qualified arm passing >=3/6 permits Task3 continuation under frozen specs',
               'progression_decision':decision,'no_participant_specific_pipeline_selection':True,
               'yield_uncertainty_note':'Wilson 95% CI for screen pass fraction; projected 30 total = observed 6-screen passes + 24*pass_fraction, range uses Wilson CI; technical yield only'}
        (HERE / 'R11F_TASK2_SCREEN_RESULTS.json').write_text(json.dumps(out,indent=2,default=str)+'\n')
        priv = {'schema':'icme-r11f-task2-private-v1','created_utc':utc(),'alias_to_participant':order['alias_to_participant'],
                'rows':rows,'arm_counts':counts,'real_arm_counts':real_counts,'common_real':common_real,'common_qualified':common_q,
                'progress':progress,'decision':decision}
        (PRIV / 'receipts/R11F_TASK2_SCREEN_SUMMARY_PRIVATE.json').write_text(json.dumps(priv,indent=2,default=str)+'\n')
        print(json.dumps({'decision':decision,'qualified_arm':qual_arm,'counts':counts,'real_counts':real_counts,'common_real':common_real,'common_qualified':common_q,'arm_summary':meta},indent=2,default=str))
    else:
        aliases = order['stage_aliases']['task2_screen'] + order['stage_aliases']['task3_continuation']
        rows, counts, real_counts, common_real, common_q = collect(aliases, arms, qual_arm)
        meta = build_arm_meta(arms, qual_arm, counts, real_counts, len(aliases))
        dup = duplicate_check(aliases)
        eligible = {arm: [a for a in aliases if rows[a]['arms'][arm]['qualified_pass']] for arm in arms}
        real_elig = {arm: [a for a in aliases if rows[a]['arms'][arm]['real_pass']] for arm in arms}
        sets = {}
        for arm in arms:
            sets[arm + '_qualified'] = assign_roles(eligible[arm], order, arm + '_qualified')
            sets[arm + '_real'] = assign_roles(real_elig[arm], order, arm + '_real')
        common_q_set = [a for a in aliases if rows[a]['common_qualified_pass']]
        common_r_set = [a for a in aliases if rows[a]['common_real_pass']]
        sets['common_qualified'] = assign_roles(common_q_set, order, 'common_qualified')
        sets['common_real'] = assign_roles(common_r_set, order, 'common_real')
        out = {'schema':'icme-r11f-task3-cohort-results-v1','created_utc':utc(),'stage':'Task3 conditional cohort preparation',
               'n_aliases_processed':len(aliases),'synthetic_arm_qualification':qual_arm,
               'arm_summary':meta,'common_real_passing_count':common_real,'common_qualified_passing_count':common_q,
               'sets':{k:{kk:vv for kk,vv in v.items() if kk!='private_roles_by_alias'} for k,v in sets.items()},
               'duplicate_verification':dup,'per_alias_results':rows,
               'eligibility_manifests_private':True,'caches_private':True,'roles_frozen_before_analysis':True,
               'note':'No scientific prediction, representation extraction or outcome inspection performed.'}
        (HERE / 'R11F_TASK3_COHORT_RESULTS.json').write_text(json.dumps(out,indent=2,default=str)+'\n')
        priv = {'schema':'icme-r11f-task3-private-v1','created_utc':utc(),'aliases_processed':aliases,
                'alias_to_participant':order['alias_to_participant'],'rows':rows,'arm_counts':counts,'real_arm_counts':real_counts,
                'common_real':common_real,'common_qualified':common_q,'sets_full_private':sets,'duplicate_verification':dup}
        (PRIV / 'receipts/R11F_TASK3_COHORT_SUMMARY_PRIVATE.json').write_text(json.dumps(priv,indent=2,default=str)+'\n')
        # private eligibility manifests per alias/arm
        man_dir = PRIV / 'outputs/eligibility_manifests'; man_dir.mkdir(parents=True, exist_ok=True)
        for al in aliases:
            (man_dir / f'{al}_eligibility_private.json').write_text(json.dumps(
                {'alias':al,'participant_private':order['alias_to_participant'][al],
                 'arms':{arm:rows[al]['arms'][arm] for arm in arms},
                 'common_real_pass':rows[al]['common_real_pass'],'common_qualified_pass':rows[al]['common_qualified_pass']},
                indent=2,default=str)+'\n')
        print(json.dumps({'n_processed':len(aliases),'qualified_arm':qual_arm,'counts':counts,'real_counts':real_counts,
                          'common_qualified':common_q,'common_real':common_real,
                          'tiers':{k:v['tier'] for k,v in sets.items()},'duplicate_pass':dup['pass']},indent=2,default=str))
if __name__ == '__main__': main()
