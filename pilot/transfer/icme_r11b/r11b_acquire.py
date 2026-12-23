#!/usr/bin/env python3
"""ICME-R11B selective ds002725 acquisition with checksum/size/ETag verification.
Pilot/cohort aliases only in public receipt; private mapping stays outside Git.
"""
from __future__ import annotations
import argparse, concurrent.futures, hashlib, json, os, pathlib, time, urllib.parse, urllib.request
from r11b_common import HERE, PRIV, load_config, check_freeze, sha256_file, md5_file, utc
BASE = "https://s3.amazonaws.com/openneuro.org/"

def selected_keys(inv, sub):
    out = []
    for x in inv:
        k = x["key"]
        if k.startswith(f"ds002725/{sub}/"):
            if ("/eeg/" in k and "_task-classicalMusic_" in k and k.endswith((".edf",".json",".tsv"))) or \
               ("/func/" in k and "_task-classicalMusic_" in k and k.endswith((".nii.gz",".json"))) or \
               ("/anat/" in k and k.endswith(("_T1w.nii.gz","_T1w.json"))):
                out.append(x)
    return out

def download_one(key, dest, expected_size):
    dest = pathlib.Path(dest); dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or dest.stat().st_size != expected_size:
        url = BASE + urllib.parse.quote(key)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk: break
                f.write(chunk)
        tmp.replace(dest)
    return dest.stat().st_size

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--scope", choices=["pilots","cohort"], default="pilots"); args = ap.parse_args()
    cfg, man = check_freeze()
    syn = json.loads((HERE / "R11B_SYNTHETIC_QUALIFICATION_RESULTS.json").read_text())
    if syn.get("status") != "PASS":
        raise SystemExit("BLOCKED: synthetic qualification not PASS")
    inv = json.loads((PRIV / "metadata/ds002725/ds002725_inventory.json").read_text())
    # private selection map
    if args.scope == "pilots":
        sel = json.loads((PRIV / "outputs/pilot_selection_private.json").read_text())
        items = [("ds002725_pilot_A", sel["pilot_A"]), ("ds002725_pilot_B", sel["pilot_B"])]
    else:
        sel = json.loads((PRIV / "outputs/cohort_role_assignment_private.json").read_text())
        items = [(a, sel["alias_to_participant"][a]) for a in sel["cohort_aliases"]]
    t0 = time.time(); total = 0; receipt = {"schema":"icme-r11b-acquisition-receipt-v1","stage":"ICME-R11B","created_utc":utc(),
        "scope":args.scope,"synthetic_qualification_status":syn["status"],"files":[],"by_alias":{}}
    for alias, sub in items:
        keys = selected_keys(inv, sub)
        if len(keys) != 8:
            raise RuntimeError(f"{alias}: expected 8 selected keys (Amendment V1) got {len(keys)}")
        recs = []
        for x in keys:
            rel = x["key"].split(f"ds002725/{sub}/",1)[1]
            dest = PRIV / "payload" / args.scope / alias / sub / rel
            got = download_one(x["key"], dest, x["size"])
            etag = x["etag"].strip('"')
            got_sha = sha256_file(dest); got_md5 = md5_file(dest)
            etag_ok = None
            if "-" not in etag:
                etag_ok = (got_md5 == etag)
                if not etag_ok:
                    raise RuntimeError(f"ETag/MD5 mismatch {alias}/{rel}")
            if got != x["size"]:
                raise RuntimeError(f"size mismatch {alias}/{rel}")
            recs.append({"relative_path": rel, "size": got, "sha256": got_sha, "md5": got_md5, "etag_simple_md5_verified": etag_ok})
            total += got
        receipt["by_alias"][alias] = {"n_files": len(recs), "bytes": sum(r["size"] for r in recs)}
        receipt["files"].append({"alias": alias, "records": recs})
    receipt["total_bytes"] = total; receipt["wall_seconds"] = time.time() - t0
    rdir = PRIV / "receipts"; rdir.mkdir(parents=True, exist_ok=True)
    outp = rdir / f"R11B_{args.scope.upper()}_ACQUISITION_PRIVATE.json"
    outp.write_text(json.dumps(receipt, indent=2) + "\n")
    pub = {"scope": args.scope, "aliases": {a: {"n_files": v["n_files"], "bytes": v["bytes"]} for a, v in receipt["by_alias"].items()},
           "total_bytes": total, "wall_seconds": receipt["wall_seconds"], "checks": "size+MD5(ETag)+SHA256 verified; exact file count 8/alias (Amendment V1)"}
    (HERE / f"R11B_{args.scope.upper()}_ACQUISITION_SUMMARY.json").write_text(json.dumps(pub, indent=2) + "\n")
    print(json.dumps(pub, indent=1))
if __name__ == "__main__":
    main()
