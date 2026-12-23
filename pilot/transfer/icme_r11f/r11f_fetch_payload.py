#!/usr/bin/env python3
"""ICME-R11F bounded allowlist-only ds003768 run-2 selective downloader.

Reads a private allowlist prepared/frozen before transfer and the pinned
OpenNeuro GraphQL snapshot to resolve exact provider URLs; verifies pinned
identity, exact paths/sizes/checksums before/after transfer. No public IDs or
private checksums are embedded in this script.
"""
from __future__ import annotations
import argparse, hashlib, json, pathlib, sys, time, urllib.request

GQL_URL = 'https://openneuro.org/crn/graphql'
DATASET_ID = 'ds003768'; SNAPSHOT_TAG = '1.0.13'; SNAPSHOT_COMMIT = 'a3b1ccbc491ab764618bda8611311eb710ebbe38'
DOI = '10.18112/openneuro.ds003768.v1.0.13'; MAX_PAYLOAD_BYTES = 25_000_000_000

def post_json(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
        headers={'Content-Type':'application/json','User-Agent':'icme-r11f-fetch/1.0'})
    with urllib.request.urlopen(req, timeout=180) as r: return json.load(r)

def get_provider_files():
    query = """query($id:ID!,$tag:String!){dataset(id:$id){id latestSnapshot{tag hexsha}
      snapshots{tag hexsha}} snapshot(datasetId:$id,tag:$tag){tag hexsha size
      files(recursive:true){filename size urls}}}"""
    d = post_json(GQL_URL, {'query':query,'variables':{'id':DATASET_ID,'tag':SNAPSHOT_TAG}})
    if d.get('errors'): raise RuntimeError(f'GraphQL errors: {d["errors"]}')
    snap = d['data']['snapshot']
    if snap['tag'] != SNAPSHOT_TAG or snap['hexsha'] != SNAPSHOT_COMMIT:
        raise RuntimeError(f'Pinned snapshot mismatch: {snap["tag"]} {snap["hexsha"]}')
    return {f['filename']: f for f in snap['files'] if not f.get('directory') and f.get('urls')}

def stream_download(url, dest):
    req = urllib.request.Request(url, headers={'User-Agent':'icme-r11f-fetch/1.0'})
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(req, timeout=180) as resp, open(dest, 'wb') as out:
        while True:
            c = resp.read(1 << 20)
            if not c: break
            out.write(c)

def file_hashes(path):
    md5 = hashlib.md5(); sha = hashlib.sha256(); size = 0
    with open(path, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            size += len(c); md5.update(c); sha.update(c)
    return size, md5.hexdigest(), sha.hexdigest()

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--allowlist', required=True)
    ap.add_argument('--raw-root', required=True); ap.add_argument('--receipt-out', required=True)
    args = ap.parse_args()
    allow = json.loads(pathlib.Path(args.allowlist).read_text()); pin = allow['pinned']
    if (pin['dataset'], pin['tag'], pin['commit'], pin['doi']) != (DATASET_ID, SNAPSHOT_TAG, SNAPSHOT_COMMIT, DOI):
        raise RuntimeError('Private allowlist pinned identity mismatch')
    items = allow['items']
    if len(items) != int(allow['allowlist_objects']) or sum(it['size'] for it in items) != int(allow['allowlist_bytes']):
        raise RuntimeError('Allowlist aggregate does not match item list')
    if sum(it['size'] for it in items) > MAX_PAYLOAD_BYTES:
        raise RuntimeError('Allowlist exceeds 25 GB payload cap')
    provider = get_provider_files(); raw_root = pathlib.Path(args.raw_root); raw_root.mkdir(parents=True, exist_ok=True)
    pre = []
    for it in items:
        fn = it['path']
        if fn not in provider: raise RuntimeError(f'Allowlisted object absent from pinned provider snapshot: {fn}')
        pf = provider[fn]; urls = pf.get('urls') or []
        if int(pf.get('size')) != int(it['size']) or len(urls) != 1:
            raise RuntimeError(f'Provider size/url mismatch before transfer: {fn}')
        pre.append({'path':fn,'size':int(pf['size']),'url':urls[0]})
    allowset = {it['path'] for it in items}
    existing = {str(p.relative_to(raw_root)) for p in raw_root.rglob('*') if p.is_file()}
    if existing - allowset: raise RuntimeError(f'Unexpected pre-existing files: {sorted(existing-allowset)[:5]}')
    post = []; total = 0; t0 = time.time()
    for it, pi in zip(items, pre):
        dest = raw_root / it['path']; stream_download(pi['url'], dest)
        size, md5, sha = file_hashes(dest); total += size
        if size != it['size']: raise RuntimeError(f'Size mismatch after transfer for {it["path"]}: {size} != {it["size"]}')
        et = it['expected_checksum_type']; eh = it['expected_checksum']
        if et == 'md5' and md5 != eh: raise RuntimeError(f'MD5 mismatch for {it["path"]}')
        elif et == 'sha256_raw_github_at_pinned_commit' and sha != eh: raise RuntimeError(f'SHA256 mismatch for {it["path"]}')
        elif et not in ('md5','sha256_raw_github_at_pinned_commit'): raise RuntimeError('unknown checksum type')
        post.append({'path':it['path'],'size':size,'md5':md5,'sha256':sha,'verified':True})
    actual = {str(p.relative_to(raw_root)) for p in raw_root.rglob('*') if p.is_file()}
    if actual != allowset: raise RuntimeError('Post-transfer exact allowlist mismatch')
    if total != int(allow['allowlist_bytes']) or total > MAX_PAYLOAD_BYTES: raise RuntimeError('Payload aggregate cap mismatch')
    receipt = {'schema':'icme-r11f-private-acquisition-receipt-v1','stage':allow.get('stage'),'dataset':DATASET_ID,
               'tag':SNAPSHOT_TAG,'snapshot_commit':SNAPSHOT_COMMIT,'doi':DOI,'allowlist_objects':len(items),
               'transferred_objects':len(post),'transferred_bytes':total,'elapsed_seconds':time.time()-t0,
               'pre_transfer_provider_verification_passed':True,'post_transfer_size_and_checksum_verification_passed':True,
               'post_transfer_exact_allowlist_match':True,'payload_cap_bytes_decimal':MAX_PAYLOAD_BYTES,'objects':post}
    pathlib.Path(args.receipt_out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.receipt_out).write_text(json.dumps(receipt,indent=2)+'\n')
    print(f'ACQUISITION PASS: stage={receipt["stage"]} objects={len(post)} bytes={total} elapsed={receipt["elapsed_seconds"]:.1f}s')
if __name__ == '__main__':
    main()
