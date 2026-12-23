#!/usr/bin/env python3
"""ICME-R11F EEG stage for one/two frozen arms and one alias."""
from __future__ import annotations
import argparse, json, pathlib, sys, time
import numpy as np
import nibabel as nib
from r11f_common import PRIV, HERE, utc, check_freeze
from r11f_eeg_lib import process_run

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--alias', required=True); ap.add_argument('--stage', required=True, choices=['task2_screen','task3_continuation'])
    ap.add_argument('--arm', default='all', choices=['obs3','ssp2','all']); args = ap.parse_args()
    cfg, man = check_freeze()
    order = json.loads((PRIV / 'outputs/r11f_order_private.json').read_text())
    if args.alias not in order['alias_to_participant']: raise RuntimeError('unknown alias')
    if args.alias not in order['stage_aliases'][args.stage]: raise RuntimeError('alias not in frozen stage')
    participant = order['alias_to_participant'][args.alias]
    pdir = PRIV / 'payload' / args.stage / participant
    if not pdir.exists(): raise RuntimeError(f'payload directory missing for alias stage')
    raw_eeg = next(pdir.rglob('*_task-rest_run-2_eeg.eeg')); vhdr = next(pdir.rglob('*_task-rest_run-2_eeg.vhdr')); vmrk = next(pdir.rglob('*_task-rest_run-2_eeg.vmrk'))
    bold = next(pdir.rglob('*_task-rest_run-2_bold.nii.gz')); bold_json = next(pdir.rglob('*_task-rest_run-2_bold.json'))
    img = nib.load(str(bold)); nvol = int(img.shape[3]); tr = float(json.loads(bold_json.read_text()).get('RepetitionTime'))
    if list(img.shape[:3]) != [80,80,35] or tr != 2.1:
        raise RuntimeError(f'unexpected BOLD header {img.shape} TR={tr}')
    arms = ['obs3','ssp2'] if args.arm == 'all' else [args.arm]
    # surface wrapper metadata-validation failures as failed stage (no hidden pass)
    outdir = PRIV / 'outputs/eeg' / args.alias
    pubdir = HERE / 'results'; pubdir.mkdir(exist_ok=True)
    for arm in arms:
        t0 = time.time(); print('EEG_RUN', args.alias, arm, flush=True)
        res = process_run(raw_eeg, vhdr, vmrk, nvol, arm, cfg)
        metrics = res.get('metrics', {})
        if 'arm' not in metrics:
            metrics = {'schema':'icme-r11f-eeg-stage-private-v1','arm':arm,'failure_stage':res.get('failure_stage','pre_sync'),
                       'vhdr_checks':res.get('checks'),'sync':res.get('sync'),'raw_integrity':res.get('raw_integrity'),
                       'gates':res.get('gates',{'sync':False}),'all_eeg_pass':False}
        metrics.update({'alias':args.alias,'stage':args.stage,'created_utc':utc(),'wall_seconds':round(time.time()-t0,2),
                        'bold_nvol':nvol,'bold_tr_s':tr})
        adir = outdir / arm; adir.mkdir(parents=True, exist_ok=True)
        (adir / 'metrics_private.json').write_text(json.dumps(metrics,indent=2,default=str)+'\n')
        if 'arrays' in res:
            npz = {k:v for k,v in res['arrays'].items()}
            np.savez_compressed(str(adir / 'eeg_processed_private.npz'), **npz)
        # public safe alias summary
        pub = {'alias':args.alias,'arm':arm,'stage':args.stage,'status':'PASS_EEG_STAGE' if metrics.get('all_eeg_pass') else 'FAIL_EEG_GATES',
               'all_eeg_pass':bool(metrics.get('all_eeg_pass')),'bold_nvol':nvol,'bold_tr_s':tr,
               'gates':metrics.get('gates'),'raw_integrity':metrics.get('raw_integrity'),
               'gradient':metrics.get('gradient'),'bcg':metrics.get('bcg'),'qrs':metrics.get('qrs'),
               'ica':metrics.get('ica'),'arm_meta':metrics.get('arm_meta'),
               'channel_qc_standard19':metrics.get('channel_qc_standard19'),
               'support':metrics.get('support'),'sync':metrics.get('sync'),'timing':metrics.get('timing'),
               'lowpass':metrics.get('lowpass'),'wall_seconds':metrics.get('wall_seconds')}
        (pubdir / f'EEG_STAGE_{args.alias}_{arm}.json').write_text(json.dumps(pub,indent=2,default=str,sort_keys=True)+'\n')
        print(args.alias,arm,metrics.get('status','FAIL_EEG_GATES'),'gates',metrics.get('gates'),'wall',metrics.get('wall_seconds'),flush=True)
if __name__ == '__main__': main()
