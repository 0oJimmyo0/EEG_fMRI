#!/usr/bin/env python3
"""Prepare private R11F ds003768 run-2 allowlists from pinned provider metadata.

Reads a private selection input (participant IDs/order) from the isolated R11F
private root. Fetches only pinned provider metadata/annex pointer text and
small JSON sidecar checksums; never downloads signal-extension payload bytes.
"""
from __future__ import annotations
import concurrent.futures, hashlib, json, pathlib, re, sys, time, urllib.request
from r11f_common import PRIV, HERE, utc

DATASET = 'ds003768'; TAG = '1.0.13'; COMMIT = 'a3b1ccbc491ab764618bda8611311eb710ebbe38'; DOI = '10.18112/openneuro.ds003768.v1.0.13'
GQL = 'https://openneuro.org/crn/graphql'
RAW = 'https://raw.githubusercontent.com/OpenNeuroDatasets/ds003768/' + COMMIT + '/'
ROOTS = ['CHANGES','README','dataset_description.json','task-rest_eeg.json']

def post_json(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
        headers={'Content-Type':'application/json','User-Agent':'icme-r11f-allowlist/1.0'})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.load(r)

def get_bytes(url, tries=4):
    last = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent':'icme-r11f-allowlist/1.0'})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as e:
            last = e; time.sleep(1.5 * (k + 1))
    raise RuntimeError(f'GET failed {url}: {last!r}')

def per_participant_paths(s):
    xx = int(s.split('-')[1]); suf = 'task-rest_run-2'
    return [f'{s}/eeg/{s}_{suf}_eeg.eeg', f'{s}/eeg/{s}_{suf}_eeg.vhdr', f'{s}/eeg/{s}_{suf}_eeg.vmrk',
            f'{s}/func/{s}_{suf}_bold.nii.gz', f'{s}/func/{s}_{suf}_bold.json',
            f'{s}/anat/{s}_T1w.nii.gz', f'{s}/anat/{s}_T1w.json',
            f'sourcedata/fMRI_field_map/Sub-{xx:02d}/anat/Sub-{xx:02d}_fieldmap.nii',
            f'sourcedata/fMRI_field_map/Sub-{xx:02d}/anat/Sub-{xx:02d}_fieldmap.json']

def main():
    sel = json.loads((PRIV / 'metadata/selection_input_private.json').read_text())
    inv = json.loads((PRIV / 'metadata/ds003768_inventory_r11e_reuse.json').read_text())
    size_by = {x['key'].split('/',1)[1]: x['size'] for x in inv}
    # pinned provider validation (metadata only)
    q = """query($id:ID!,$tag:String!){dataset(id:$id){id latestSnapshot{tag hexsha}}
      snapshot(datasetId:$id,tag:$tag){tag hexsha size files(recursive:true){filename size urls}}}"""
    d = post_json(GQL, {'query': q, 'variables': {'id': DATASET, 'tag': TAG}})
    if d.get('errors'): raise RuntimeError(d['errors'])
    snap = d['data']['snapshot']
    if snap['tag'] != TAG or snap['hexsha'] != COMMIT: raise RuntimeError('pinned snapshot mismatch')
    provider = {f['filename']: f for f in snap['files'] if not f.get('directory') and f.get('urls')}
    order = list(sel['alias_order'].keys())
    all_paths = list(ROOTS)
    for alias in order:
        all_paths.extend(per_participant_paths(sel['alias_order'][alias]))
    missing = [p for p in all_paths if p not in provider]
    if missing: raise RuntimeError(f'missing provider paths: {missing[:5]}')

    def check_item(path):
        size = int(provider[path]['size']); annexed = path not in ('CHANGES','README','dataset_description.json') and not path.endswith('.json')
        raw = get_bytes(RAW + path)
        if annexed:
            m = re.search(rb'MD5E-s(\d+)--([0-9a-f]{32})', raw)
            if not m or int(m.group(1)) != size: raise RuntimeError(f'annex pointer parse/size mismatch {path}')
            return {'path':path,'size':size,'annexed':True,'expected_checksum_type':'md5',
                    'expected_checksum':m.group(2).decode(),'pointer_size':size,'annex_pointer_text':''}
        if len(raw) != size: raise RuntimeError(f'raw metadata size mismatch {path}: {len(raw)} != {size}')
        return {'path':path,'size':size,'annexed':False,'expected_checksum_type':'sha256_raw_github_at_pinned_commit',
                'expected_checksum':hashlib.sha256(raw).hexdigest()}

    items = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for it in ex.map(check_item, all_paths):
            items.append(it)
    by_path = {it['path']: it for it in items}
    all_items = [by_path[ROOTS[0]], by_path[ROOTS[1]], by_path[ROOTS[2]], by_path[ROOTS[3]],
                 *[it for it in items if it['path'] not in ROOTS]]
    # deterministic order root then alias order
    ordered = []
    for r in ROOTS: ordered.append(by_path[r])
    for alias in order:
        for p in per_participant_paths(sel['alias_order'][alias]): ordered.append(by_path[p])
    screen_aliases = sel['screen_aliases']; cont_aliases = sel['continuation_aliases']
    def subset(aliases, label):
        paths = list(ROOTS) + [p for a in aliases for p in per_participant_paths(sel['alias_order'][a])]
        its = [by_path[p] for p in paths]
        return {'schema':'icme-r11f-private-allowlist-v1','stage':label,
                'pinned':{'dataset':DATASET,'tag':TAG,'commit':COMMIT,'doi':DOI},
                'selection_rule':{'seed':'icme-r11f-screen|20261223','run':'rest run-2 only',
                    'exposed_prior_pilots_excluded':True,'screen_aliases':screen_aliases,'continuation_aliases':cont_aliases},
                'allowlist_objects':len(its),'allowlist_bytes':sum(x['size'] for x in its),'items':its}
    all_allow = subset(order,'all30_metadata_preflight')
    screen_allow = subset(screen_aliases,'task2_six_screen')
    cont_allow = subset(cont_aliases,'task3_remaining24')
    (PRIV/'receipts/R11F_ALLOWLIST_ALL30_PRIVATE.json').write_text(json.dumps(all_allow,indent=2)+'\n')
    (PRIV/'receipts/R11F_ALLOWLIST_TASK2_SCREEN_PRIVATE.json').write_text(json.dumps(screen_allow,indent=2)+'\n')
    (PRIV/'receipts/R11F_ALLOWLIST_TASK3_CONTINUATION_PRIVATE.json').write_text(json.dumps(cont_allow,indent=2)+'\n')
    # public alias-only preflight summary (no IDs/checksums/private paths)
    per_alias = {a: sum(by_path[p]['size'] for p in per_participant_paths(sel['alias_order'][a])) for a in order}
    pub = {'schema':'icme-r11f-selection-and-allowlist-summary-v1','created_utc':utc(),
           'dataset':{'openneuro_id':DATASET,'tag':TAG,'commit':COMMIT,'doi':DOI,'license':'CC0'},
           'selection':{'unexposed_rest_run2_participants':30,'prior_exposed_pilots_excluded':3,
                        'screening_participants':6,'continuation_participants':24,'run':'rest run-2 exclusively',
                        'screening_order_rule':'SHA256("icme-r11f-screen|20261223|"+participant_id) ascending',
                        'exposed_pilots_permanently_ineligible_for_new_cohort':True},
           'allowlist_preflight':{'objects_all30':all_allow['allowlist_objects'],'bytes_all30':all_allow['allowlist_bytes'],
               'objects_task2_six':screen_allow['allowlist_objects'],'bytes_task2_six':screen_allow['allowlist_bytes'],
               'bytes_task3_remaining24':cont_allow['allowlist_bytes'],
               'per_participant_objects':9,'root_metadata_objects':4,
               'payload_cap_bytes':25_000_000_000,'all30_within_payload_cap':all_allow['allowlist_bytes'] <= 25_000_000_000},
           'alias_only_sizes':{'task2_screen':{a:per_alias[a] for a in screen_aliases},
               'task3_continuation_count':len(cont_aliases),'task3_continuation_bytes':sum(per_alias[a] for a in cont_aliases)},
           'note':'Exact participant mapping and checksums remain private; no signal-extension payload downloaded for this summary.'}
    (HERE/'R11F_TASK1_SELECTION_AND_ALLOWLIST_SUMMARY.json').write_text(json.dumps(pub,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'all30_objects':all_allow['allowlist_objects'],'all30_bytes':all_allow['allowlist_bytes'],
                      'task2_objects':screen_allow['allowlist_objects'],'task2_bytes':screen_allow['allowlist_bytes'],
                      'task3_bytes':cont_allow['allowlist_bytes']},indent=2))
if __name__ == '__main__': main()
