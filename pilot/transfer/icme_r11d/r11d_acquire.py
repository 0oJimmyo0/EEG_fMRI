#!/usr/bin/env python3
"""ICME-R11D selective acquisition for one frozen alias (pilots or conditional cohort).
Downloads only predeclared MIpre raw/derivative/BOLD/T1w files into private root;
verifies size, simple-MD5 ETag and SHA256; writes private receipt + public alias receipt.
"""
from __future__ import annotations
import argparse, json, os, pathlib, shutil, time, urllib.parse, urllib.request
from r11d_common import HERE, PRIV, META_R11B, check_freeze, sha256_file, md5_file, utc

BASE = "https://s3.amazonaws.com/openneuro.org/"


def copy_root_metadata(inv_by_key):
    root_dir = PRIV / "payload/root"
    root_dir.mkdir(parents=True, exist_ok=True)
    keys = ["ds002338/task-MIpre_events.tsv", "ds002338/task-MIpre_bold.json",
            "ds002338/task-MIpre_eeg.json", "ds002338/task-MIpre_channels.tsv"]
    recs = []; new_bytes = 0
    for k in keys:
        src = META_R11B / "release" / k.split("ds002338/", 1)[1]
        dst = root_dir / pathlib.Path(k).name
        if not src.exists():
            raise RuntimeError(f"root metadata missing in cache: {src}")
        x = inv_by_key[k]
        if not dst.exists() or dst.stat().st_size != int(x["size"]):
            shutil.copyfile(src, dst); new_bytes += int(x["size"])
        if dst.stat().st_size != int(x["size"]):
            raise RuntimeError(f"root metadata size mismatch {k}")
        recs.append({"key": k, "size": int(x["size"]), "sha256": sha256_file(dst), "md5": md5_file(dst)})
    (root_dir / "root_metadata_receipt_private.json").write_text(json.dumps({"created_utc": utc(), "records": recs, "new_bytes": new_bytes}, indent=2) + "\n")
    return new_bytes


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--alias", required=True); args = ap.parse_args(); alias = args.alias
    cfg, man = check_freeze()
    order = json.loads((PRIV / "outputs/r11d_order_private.json").read_text())
    if alias not in order["participant_by_alias"]:
        raise SystemExit("unknown alias")
    sub = order["participant_by_alias"][alias]
    scope = "pilot" if alias in order["pilot_aliases"] else "eval"
    if scope == "eval":
        gate = PRIV / "outputs/PILOTS_BOTH_PASS.json"
        if not gate.exists() or not json.loads(gate.read_text()).get("both_pass", False):
            raise SystemExit("Task4 cohort acquisition blocked: both pilot gate receipt not PASS")
    inv = json.loads((META_R11B / "ds002338_inventory.json").read_text())
    by = {x["key"]: x for x in inv}
    root_new = copy_root_metadata(by)
    prefix = f"ds002338/{sub}/"
    selected = []
    for x in inv:
        k = x["key"]
        if k.startswith(prefix + "eeg/") and k.endswith(("_task-MIpre_eeg.eeg", "_task-MIpre_eeg.vhdr", "_task-MIpre_eeg.vmrk")):
            selected.append(x)
        elif k.startswith(f"ds002338/derivatives/{sub}/eeg_pp/") and "_task-MIpre_" in k and k.endswith(("_eeg_pp.dat", "_eeg_pp.vhdr", "_eeg_pp.vmrk")):
            selected.append(x)
        elif k.startswith(prefix + "func/") and "_task-MIpre_" in k and k.endswith(("_bold.nii.gz", "_bold.json")):
            selected.append(x)
        elif k.startswith(prefix + "anat/") and k.endswith(("_T1w.nii.gz", "_T1w.json")):
            selected.append(x)
    if len(selected) != 10:
        raise RuntimeError(f"expected 10 selective participant files, got {len(selected)}: {[x['key'] for x in selected]}")
    pdir = PRIV / "payload" / scope / alias
    pdir.mkdir(parents=True, exist_ok=True)
    recs = []; downloaded_bytes = 0; t0 = time.time()
    for x in selected:
        k = x["key"]; rel = k.split("ds002338/", 1)[1]; dest = pdir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists() or dest.stat().st_size != int(x["size"]):
            url = BASE + urllib.parse.quote(k)
            tmp = dest.with_suffix(dest.suffix + ".part")
            with urllib.request.urlopen(url, timeout=600) as r, open(tmp, "wb") as f:
                while True:
                    c = r.read(1 << 20)
                    if not c:
                        break
                    f.write(c)
            tmp.replace(dest)
            downloaded_bytes += int(x["size"])
        if dest.stat().st_size != int(x["size"]):
            raise RuntimeError(f"size mismatch {rel}")
        got_md5 = md5_file(dest)
        etag = str(x.get("etag", "")).strip('"')
        etag_ok = (etag == "-" or "-" in etag) or (got_md5 == etag)
        if not etag_ok:
            raise RuntimeError(f"ETag/MD5 mismatch {rel}")
        recs.append({"key": k, "relative_path": rel, "size": int(x["size"]),
                     "md5": got_md5, "sha256": sha256_file(dest),
                     "etag_simple_md5_verified": bool("-" not in etag and etag != "-")})
    # payload cap across full payload root after download
    total_root = sum(p.stat().st_size for p in (PRIV / "payload").rglob("*") if p.is_file())
    cap = int(cfg["resource_caps"]["additional_payload_bytes_max"])
    if total_root > cap:
        raise RuntimeError(f"R11D payload cap exceeded {total_root}>{cap}")
    rdir = PRIV / "receipts"; rdir.mkdir(parents=True, exist_ok=True)
    priv = {
        "schema": "icme-r11d-acquisition-private-v1", "created_utc": utc(), "alias": alias, "scope": scope,
        "participant_id": sub, "n_participant_files": len(selected), "n_root_metadata_files": 4,
        "new_participant_bytes": int(sum(int(x["size"]) for x in selected)),
        "new_downloaded_bytes_this_attempt": int(downloaded_bytes),
        "new_root_metadata_bytes_this_attempt": int(root_new),
        "cumulative_payload_root_bytes": int(total_root), "payload_cap_bytes": cap,
        "wall_seconds": time.time() - t0, "records": recs,
    }
    (rdir / f"R11D_ACQ_{alias}_PRIVATE.json").write_text(json.dumps(priv, indent=2) + "\n")
    pub = {
        "schema": "icme-r11d-acquisition-v1", "created_utc": utc(), "alias": alias, "scope": scope,
        "dataset": "OpenNeuro ds002338 XP2 MIpre", "n_participant_files": 10,
        "bytes_in_alias_scope": priv["new_participant_bytes"], "cumulative_payload_bytes": int(total_root),
        "payload_cap_bytes": cap, "checks": "size + simple-MD5 ETag + SHA256 verified; private receipt retained",
        "files": "raw MIpre eeg/vhdr/vmrk + derivative eeg_pp dat/vhdr/vmrk + BOLD nii.gz/json + T1w nii.gz/json",
    }
    pubdir = HERE / "results"; pubdir.mkdir(exist_ok=True)
    (pubdir / f"ACQUIRE_{alias}.json").write_text(json.dumps(pub, indent=2, sort_keys=True) + "\n")
    print(json.dumps(pub, indent=2, sort_keys=True))

if __name__ == "__main__":
    main()
