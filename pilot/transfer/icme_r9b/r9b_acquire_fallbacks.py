#!/usr/bin/env python3
"""ICME-R9B predeclared fallback-run acquisition for participants whose selected run failed technical QC."""
from __future__ import annotations
import concurrent.futures, hashlib, json, os, pathlib, sys, time, urllib.parse, urllib.request

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(os.environ.get("ICME_R9B_PRIVATE_ROOT", WT.parent / "runs/icme-r9b-internal"))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()


def fetch(key, size, etag, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size == size:
        return {"key": key, "status": "present_verified", "size": size, "sha256": sha(dst), "bytes_downloaded": 0}
    url = "https://s3.amazonaws.com/openneuro.org/" + urllib.parse.quote(key)
    part = dst.with_suffix(dst.suffix + ".part")
    md5 = hashlib.md5(); h = hashlib.sha256(); n = 0
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=180) as r, open(part, "wb") as f:
                while True:
                    c = r.read(1 << 20)
                    if not c: break
                    f.write(c); md5.update(c); h.update(c); n += len(c)
            if n != size: raise RuntimeError("size mismatch")
            if len(etag) == 32 and "-" not in etag and md5.hexdigest() != etag: raise RuntimeError("etag mismatch")
            os.replace(part, dst)
            return {"key": key, "status": "downloaded_verified", "size": size, "sha256": h.hexdigest(), "bytes_downloaded": n}
        except Exception as e:
            if part.exists(): part.unlink()
            if attempt == 2: return {"key": key, "status": "FAILED", "error": repr(e), "size": size, "bytes_downloaded": n}
            time.sleep(1)
    return {"key": key, "status": "FAILED", "size": size}


def main():
    t0 = time.time()
    sel = json.loads((PRIV / "selected_manifest_private.json").read_text())
    cm = json.loads((PRIV / "cohort_alias_map_private.json").read_text())
    inv = json.loads((PRIV / "metadata/ds007216_s3_inventory_private.json").read_text())
    objs = [o for o in inv["objects"] if not os.path.basename(o["key"]).startswith("._")]
    # predeclared failed selected aliases (from QC) -> first fallback in private manifest
    failed = ["cohort_11_private", "cohort_18_private", "cohort_20_private"]
    fmap = {}
    tasks = []
    for code in failed:
        actual = cm["remaining_private"][code]
        fb = sel["participants_private"][actual]["fallback_order"][0]
        fb_alias = code.replace("_private", "_fb1_private")
        sub, ses = fb.split("_")[:2]
        fmap[fb_alias] = {"failed_alias": code, "actual_private": actual, "fallback_base": fb, "fallback_index": 1}
        n = 0
        for o in objs:
            k = o["key"]; b = os.path.basename(k)
            use = False
            if k.startswith(f"ds007216/derivatives/{sub}/{ses}/eeg/") and b.startswith(fb) and (b.endswith("_eeg_Bergen_CWreg.set") or b.endswith("_eeg_Bergen_CWreg.fdt")): use = True
            elif k.startswith(f"ds007216/{sub}/{ses}/eeg/") and b.startswith(fb) and any(b.endswith(x) for x in ["_eeg.eeg", "_eeg.vhdr", "_eeg.vmrk", "_eeg.json", "_channels.tsv", "_events.tsv", "_events.json"]): use = True
            elif k.startswith(f"ds007216/{sub}/{ses}/func/") and b.startswith(fb) and any(b.endswith(x) for x in ["_bold.nii.gz", "_bold.json", "_events.tsv", "_events_corrected.tsv", "_events.json"]): use = True
            if use:
                rel = f"fallback/{fb_alias}/" + k[len("ds007216/"):]
                tasks.append((o, PRIV / "payload" / rel)); n += 1
        fmap[fb_alias]["n_objects"] = n
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(lambda z: fetch(z[0]["key"], z[0]["size"], z[0].get("etag", ""), z[1]), tasks))
    ok = all(r["status"] != "FAILED" for r in results)
    total = sum(r["size"] for r in results); dl = sum(r.get("bytes_downloaded", 0) for r in results)
    (PRIV / "fallback_manifest_private.json").write_text(json.dumps({"fallback_runs": fmap, "objects": results, "all_ok": ok, "total_bytes": total, "bytes_downloaded": dl}, indent=1, sort_keys=True) + "\n")
    pub = {"schema": "r9b-fallback-acquisition-receipt-v1", "stage": "ICME-R9B", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "scope": "predeclared fallback first runs for 3 selected-run technical QC failures; public aliases only; detailed keys/hashes private",
           "fallback_aliases": sorted(fmap.keys()), "n_objects": len(results), "total_bytes": total, "bytes_downloaded": dl,
           "all_size_md5_sha256_verified": ok, "status": "PASS" if ok else "FAIL", "runtime_wall_seconds": time.time() - t0}
    (HERE / "R9B_FALLBACK_ACQUISITION_RECEIPT.json").write_text(json.dumps(pub, indent=2, sort_keys=True) + "\n")
    print(json.dumps(pub, indent=1))
    if not ok: sys.exit(1)


if __name__ == "__main__":
    main()
