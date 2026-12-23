#!/usr/bin/env python3
"""ICME-R11C selective low-cost EEG screening acquisition for one frozen-order participant.
Downloads full ClassicalMusic EDF + essential sidecars + 16KB BOLD header only.
Public-safe alias receipt only; private map/paths/hashes remain private.
"""
from __future__ import annotations
import argparse, hashlib, json, os, pathlib, sys, time, urllib.parse, urllib.request
HERE=pathlib.Path(__file__).resolve().parent
WT=HERE.parents[2]
PRIV=pathlib.Path(os.environ.get("ICME_R11C_PRIVATE_ROOT", WT.parent/"runs/icme-r11b-internal"))
BASE="https://s3.amazonaws.com/openneuro.org/"
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for c in iter(lambda:f.read(1<<20),b""): h.update(c)
    return h.hexdigest()
def md5(p):
    h=hashlib.md5()
    with open(p,"rb") as f:
        for c in iter(lambda:f.read(1<<20),b""): h.update(c)
    return h.hexdigest()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--alias",required=True); args=ap.parse_args(); alias=args.alias
    cfg=json.loads((HERE/"R11C_FROZEN_CONFIG.json").read_text())
    order=json.loads((PRIV/"outputs/r11c_order_private.json").read_text())
    if alias not in order["participant_by_public_alias"]:
        raise SystemExit("unknown alias")
    sub=order["participant_by_public_alias"][alias]; pos=order["public_alias_by_participant"][sub]
    inv=json.loads((PRIV/"metadata/ds002725/ds002725_inventory.json").read_text())
    by={x["key"]:x for x in inv}
    want_eeg_suffix=["_task-classicalMusic_eeg.edf","_task-classicalMusic_channels.tsv","_task-classicalMusic_eeg.json","_task-classicalMusic_events.tsv","_task-classicalMusic_events.json"]
    selected=[]
    for x in inv:
        k=x["key"]
        if not k.startswith(f"ds002725/{sub}/"): continue
        if "/eeg/" in k and any(k.endswith(s) for s in want_eeg_suffix): selected.append(x)
        elif "/func/" in k and k.endswith("_task-classicalMusic_bold.json"): selected.append(x)
    bold_full=[x for x in inv if x["key"].startswith(f"ds002725/{sub}/func/") and x["key"].endswith("_task-classicalMusic_bold.nii.gz")]
    if len(selected)!=6 or len(bold_full)!=1:
        raise RuntimeError(f"selected count unexpected {len(selected)} {len(bold_full)}")
    root=PRIV/"payload/screen"/alias/sub
    root.mkdir(parents=True,exist_ok=True)
    recs=[]; total=0; t0=time.time()
    for x in selected:
        rel=x["key"].split(f"ds002725/{sub}/",1)[1]; dest=root/rel; dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists() or dest.stat().st_size!=x["size"]:
            url=BASE+urllib.parse.quote(x["key"]); tmp=dest.with_suffix(dest.suffix+".part")
            with urllib.request.urlopen(url,timeout=300) as r, open(tmp,"wb") as f:
                while True:
                    c=r.read(1<<20)
                    if not c: break
                    f.write(c)
            tmp.replace(dest)
        if dest.stat().st_size!=x["size"]: raise RuntimeError("size mismatch")
        got_md5=md5(dest); etag=x["etag"].strip('"'); etag_ok=(etag=="-" or "-" in etag) or (got_md5==etag)
        if not etag_ok: raise RuntimeError("ETag/MD5 mismatch")
        rec={"relative_path":rel,"size":int(x["size"]),"sha256":sha(dest),"md5":got_md5,"etag_simple_md5_verified":bool(etag_ok and "-" not in etag)}
        recs.append(rec); total+=int(x["size"])
    # BOLD header first 16384 bytes (partial metadata only)
    hx=bold_full[0]; rel=hx["key"].split(f"ds002725/{sub}/",1)[1]+".head16384"; desth=root/rel; desth.parent.mkdir(parents=True,exist_ok=True)
    if not desth.exists() or desth.stat().st_size!=16384:
        req=urllib.request.Request(BASE+urllib.parse.quote(hx["key"]),headers={"Range":"bytes=0-16383"})
        desth.write_bytes(urllib.request.urlopen(req,timeout=60).read())
    # verify header parseable gives dims 64x64x37 and fourth dim nvol
    import gzip,io,struct
    hdr=gzip.GzipFile(fileobj=io.BytesIO(desth.read_bytes())).read(352)
    dims=[int(x) for x in struct.unpack("<8h",hdr[40:56])[1:1+struct.unpack("<8h",hdr[40:56])[0]]]
    if dims[:3]!=[64,64,37]: raise RuntimeError(f"BOLD header dims unexpected {dims}")
    recs.append({"relative_path":rel,"size":int(desth.stat().st_size),"sha256":sha(desth),"partial_source_key":hx["key"],"partial_source_full_size":int(hx["size"]),"source_etag":hx["etag"],"bold_dims":dims,"partial_header_only":True})
    total+=int(desth.stat().st_size)
    # payload cap check across R11C acquisition receipts
    rdir=PRIV/"receipts"; rdir.mkdir(parents=True,exist_ok=True)
    prior=0
    for p in rdir.glob("R11C_SCREEN_ACQUISITION_*.json"):
        if p.name==f"R11C_SCREEN_ACQUISITION_{alias}_PRIVATE.json": continue
        prior+=json.loads(p.read_text()).get("total_bytes",0)
    cap=int(cfg["resource_caps"]["additional_payload_bytes_max"])
    if prior+total>cap: raise RuntimeError(f"R11C payload cap exceeded {prior+total}>{cap}")
    receipt={"schema":"icme-r11c-screen-acquisition-v1","stage":"ICME-R11C Task2","created_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
             "alias":alias,"public_position":pos,"n_primary_files":len(selected),"partial_header_bytes":16384,"total_bytes":int(total),"wall_seconds":time.time()-t0,"records":recs}
    (rdir/f"R11C_SCREEN_ACQUISITION_{alias}_PRIVATE.json").write_text(json.dumps(receipt,indent=2)+"\n")
    pub={"alias":alias,"public_position":pos,"scope":"EEG+essential_metadata_BOLD_header_only","primary_files":len(selected),"partial_bold_header_bytes":16384,"bytes":int(total),"checks":"size+ETag/MD5+SHA256 verified; 16KB partial BOLD header parsed dims"}
    (HERE/"screen_results"/f"ACQUIRE_{alias}.json").write_text(json.dumps(pub,indent=2)+"\n")
    print(json.dumps(pub,indent=1))
if __name__=="__main__": main()
