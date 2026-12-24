#!/usr/bin/env python3
"""Create/freeze ICME-R12H-R v2 fast execution addendum manifest."""
from __future__ import annotations
import pathlib,sys
HERE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import r12h_common as rc
orig=rc.load_json(HERE/'R12H_PROTOCOL_FREEZE_MANIFEST.json')
v1=rc.load_json(HERE/'R12H_R_REPAIR_MANIFEST.json')
for n,h in orig['frozen_files_sha256'].items():
    if rc.sha_file(HERE/n)!=h: raise SystemExit('original frozen changed: '+n)
for n,h in v1['repair_files_sha256'].items():
    if rc.sha_file(HERE/n)!=h: raise SystemExit('v1 repair file changed: '+n)
parity=rc.load_json(HERE/'R12H_R_V2_PARITY_TEST.json')
if not parity.get('pass'): raise SystemExit('v2 parity not PASS')
files=['R12H_R_REPAIR_V2_ADDENDUM.md','r12h_engine_fast.py','r12h_sim_repair_v2.py','r12h_repair_v2_parity.py','R12H_R_V2_PARITY_TEST.json']
man={'schema':'icme-r12h-r-repair-v2-manifest-v1','stage':'ICME-R12H-R','created_utc':rc.now_utc(),
     'starting_head':'67df88057db83ab56236402409a565d902c0b23f',
     'original_freeze_manifest_sha256':rc.sha_file(HERE/'R12H_PROTOCOL_FREEZE_MANIFEST.json'),
     'v1_repair_manifest_sha256':rc.sha_file(HERE/'R12H_R_REPAIR_MANIFEST.json'),
     'frozen_before_v2_execution':True,'v2_files_sha256':{n:rc.sha_file(HERE/n) for n in files},
     'parity_test_status':parity['status'] if 'status' in parity else ('PASS' if parity['pass'] else 'FAIL'),
     'change_scope':'exact-equivalent algebraic metric aggregation only; no methodology changes'}
rc.write_json(HERE/'R12H_R_REPAIR_V2_MANIFEST.json',man)
print('wrote v2 manifest with',len(files),'files')
