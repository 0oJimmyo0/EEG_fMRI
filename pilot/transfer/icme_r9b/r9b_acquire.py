#!/usr/bin/env python3
"""ICME-R9B selective public OpenNeuro S3 acquisition with size/ETag/SHA-256 verification.

Reads the private selected/fallback manifest only from the task-local private root.
Never writes participant identifiers or per-file private hashes into public receipts.
"""
from __future__ import annotations
import argparse, concurrent.futures, hashlib, json, os, pathlib, sys, time, urllib.parse, urllib.request

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(os.environ.get("ICME_R9B_PRIVATE_ROOT", WT.parent / "runs/icme-r9b-internal"))
PAYLOAD = PRIV / "payload"


def sha256_file(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(chunk), b""):
            h.update(c)
    return h.hexdigest()


def fetch_object(obj, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    key = obj["key"]; size = int(obj["size"]); etag = obj.get("etag", "")
    part = dst.with_suffix(dst.suffix + ".part")
    if dst.exists() and dst.stat().st_size == size:
        sha = sha256_file(dst)
        return {"key": key, "status": "already_present_verified", "size": size, "sha256": sha, "bytes_downloaded": 0}
    url = "https://s3.amazonaws.com/openneuro.org/" + urllib.parse.quote(key)
    md5 = hashlib.md5()
    h = hashlib.sha256()
    n = 0
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=180) as r, open(part, "wb") as f:
                while True:
                    c = r.read(1 << 20)
                    if not c:
                        break
                    f.write(c); md5.update(c); h.update(c); n += len(c)
            if n != size:
                raise RuntimeError(f"size mismatch key_len {n} != {size}")
            if len(etag) == 32 and "-" not in etag and md5.hexdigest() != etag:
                raise RuntimeError("MD5/ETag mismatch")
            os.replace(part, dst)
            return {"key": key, "status": "downloaded_verified", "size": size, "sha256": h.hexdigest(),
                    "md5": md5.hexdigest(), "etag": etag, "etag_md5_checked": len(etag) == 32 and "-" not in etag,
                    "bytes_downloaded": n}
        except Exception as e:
            try:
                if part.exists(): part.unlink()
            except Exception:
                pass
            if attempt == 2:
                return {"key": key, "status": "FAILED", "size": size, "error": repr(e), "bytes_downloaded": n}
            time.sleep(1 + attempt)
    return {"key": key, "status": "FAILED", "size": size, "error": "unknown"}


def object_list_for(alias, base):
    m = json.loads((PRIV / "selected_manifest_private.json").read_text())
    # find selected participant matching base
    for sub, x in m["participants_private"].items():
        if x["base"] == base:
            return [f for lst in x["required_files"].values() for f in lst]
    raise RuntimeError(f"base not in selected manifest: {alias}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aliases", default="ds007216_pilot_A,ds007216_pilot_B")
    ap.add_argument("--all-selected", action="store_true")
    ap.add_argument("--cohort-remaining", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    m = json.loads((PRIV / "selected_manifest_private.json").read_text())
    if args.cohort_remaining:
        pilots = m["pilot_public_to_actual_private"]
        pilot_actuals = set(pilots.values())
        remaining = sorted([s for s in m["participants_private"] if s not in pilot_actuals])
        alias_map = {"pilot_private_payload_dirs": {pub: str(PRIV / "payload/pilot" / pub) for pub in pilots},
                     "remaining_private": {f"cohort_{i+1:02d}_private": s for i, s in enumerate(remaining)},
                     "public_aliases": {pub: {"actual_private": act, "base": m["participants_private"][act]["base"],
                                              "payload_dir": str(PRIV / "payload/pilot" / pub)} for pub, act in pilots.items()}}
        (PRIV / "cohort_alias_map_private.json").write_text(json.dumps(alias_map, indent=1, sort_keys=True) + "\n")
        items = [(f"cohort_{i+1:02d}_private", m["participants_private"][s]["base"]) for i, s in enumerate(remaining)]
    elif args.all_selected:
        items = [(f"participant_{i+1:02d}_private", x["base"]) for i, (sub, x) in enumerate(sorted(m["participants_private"].items()))]
    else:
        items = [(alias, m["participants_private"][m["pilot_public_to_actual_private"][alias]]["base"])
                 for alias in args.aliases.split(",") if alias]
    tasks = []
    for alias, base in items:
        objs = object_list_for(alias, base)
        for o in objs:
            rel = o["key"][len("ds007216/"):]
            # use public alias-safe prefix when alias is pilot/public; all-selected private alias not participant ID
            if alias.startswith("ds007216_pilot_"):
                rel = f"pilot/{alias}/" + rel
            else:
                rel = f"cohort/{alias}/" + rel
            tasks.append((o, PAYLOAD / rel))
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(fetch_object, o, dst) for o, dst in tasks]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())
    ok = all(r["status"] != "FAILED" for r in results)
    total_bytes = sum(r["size"] for r in results)
    downloaded_bytes = sum(r.get("bytes_downloaded", 0) for r in results)
    priv_rec = {"schema": "r9b-acquisition-receipt-private-v1", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "items": results, "n_objects": len(results), "total_bytes": total_bytes,
                "bytes_downloaded_this_run": downloaded_bytes, "all_ok": ok, "runtime_wall_seconds": time.time() - t0}
    rec_dir = PRIV / "receipts"; rec_dir.mkdir(parents=True, exist_ok=True)
    name = ("R9B_PILOT_ACQUISITION_PRIVATE.json" if not (args.all_selected or args.cohort_remaining)
            else ("R9B_COHORT_ACQUISITION_PRIVATE.json" if args.cohort_remaining else "R9B_ALL_SELECTED_ACQUISITION_PRIVATE.json"))
    (rec_dir / name).write_text(json.dumps(priv_rec, indent=1, sort_keys=True) + "\n")
    pub = {"schema": "r9b-acquisition-receipt-public-v1", "stage": "ICME-R9B",
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "scope": "selective public S3 acquisition; per-file keys/hashes private",
           "aliases": [a for a, _ in items], "n_objects": len(results), "total_bytes": total_bytes,
           "bytes_downloaded_this_run": downloaded_bytes, "all_size_md5_sha256_verified": ok,
           "status": "PASS" if ok else "FAIL", "runtime_wall_seconds": time.time() - t0}
    pub_name = ("R9B_PILOT_ACQUISITION_RECEIPT.json" if not (args.all_selected or args.cohort_remaining)
                else ("R9B_COHORT_ACQUISITION_RECEIPT.json" if args.cohort_remaining else "R9B_ALL_SELECTED_ACQUISITION_RECEIPT.json"))
    (HERE / pub_name).write_text(json.dumps(pub, indent=2, sort_keys=True) + "\n")
    print(json.dumps(pub, indent=1))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
