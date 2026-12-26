"""ICME-R8 Task 2: complete bounded acquisition of 6 ds002739 EEG_data files + 3 T1maps (3 pilots) under 6 GB cap."""
from __future__ import annotations
import concurrent.futures, hashlib, json, os, pathlib, subprocess, threading, time, urllib.request

HERE = pathlib.Path(__file__).resolve().parent
PRIV = pathlib.Path(os.environ["ICME_R8_PRIVATE_ROOT"])
PAY = PRIV / "payload/ds002739"
CAP = 6_000_000_000

def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()

def md5_file(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()

def get_with_retry(url, timeout=180):
    last = None
    for a in range(4):
        try: return urllib.request.urlopen(url, timeout=timeout)
        except Exception as e:
            last = e; time.sleep(2 * (a + 1))
    raise last

def download(e, counter, lock):
    alias = e["public_alias"]
    # private local destination uses alias path; never writes accession labels into public artifacts
    rel = e["path_public"].replace(f"{alias}/", "", 1)
    dest = PAY / alias / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return {"public_alias": alias, "path_public": e["path_public"], "status": "already_present", "bytes": dest.stat().st_size}
    tmp = dest.with_suffix(dest.suffix + ".part")
    url = "https://s3.amazonaws.com/openneuro.org/" + e["s3_key"]
    t0 = time.time(); n = 0
    resp = get_with_retry(url)
    etag = (resp.headers.get("ETag") or "").strip('"')
    with open(tmp, "wb") as f:
        while True:
            c = resp.read(1 << 20)
            if not c: break
            f.write(c); n += len(c)
            with lock: counter["bytes"] += len(c)
            if counter["bytes"] > CAP:
                raise RuntimeError(f"cap exceeded while downloading {e['path_public']}")
    os.replace(tmp, dest)
    md5 = md5_file(dest); sha = sha_file(dest)
    ok = n == e["size_bytes"] and md5 == e["md5"] and etag == e["md5"]
    return {"public_alias": alias, "path_public": e["path_public"], "status": "ok", "bytes": n, "expected_size": e["size_bytes"],
            "md5": md5, "expected_md5": e["md5"], "etag": etag, "sha256": sha, "size_md5_etag_match": ok,
            "wall_seconds": time.time() - t0, "source_url_pattern": "https://s3.amazonaws.com/openneuro.org/ds002739/<private_accession>/<relative_path>"}

def main():
    t0 = time.time(); cpu0 = time.process_time()
    spec = json.loads((HERE / "FROZEN_R8_SPEC.json").read_text())
    man = json.loads((HERE / "SOURCE_MANIFEST_R8.json").read_text())
    assert spec["source_manifest_sha256"] == hashlib.sha256((HERE / "SOURCE_MANIFEST_R8.json").read_bytes()).hexdigest()
    task1 = json.loads((HERE / "R8_TASK1_SOURCE_AUDIT.json").read_text())
    allow = json.loads((PRIV / "acquisition_allowlist_private.json").read_text())
    entries = allow["allowlist"]
    md5_counts = {}
    for e in entries: md5_counts[e["md5"]] = md5_counts.get(e["md5"], 0) + 1
    assert all(v == 1 for v in md5_counts.values()), "checksum-identical objects should be deduplicated"
    assert sum(e["size_bytes"] for e in entries) == allow["total_bytes"] <= CAP
    quota_before = subprocess.run(["quota", "-s"], capture_output=True, text=True).stdout
    du_before = int(subprocess.run(["du", "-sb", str(PRIV)], capture_output=True, text=True).stdout.split()[0])
    counter = {"bytes": 0}; lock = threading.Lock(); results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(download, e, counter, lock) for e in entries]
        for f in concurrent.futures.as_completed(futs):
            r = f.result(); results.append(r)
            print("DL", r["path_public"], r["bytes"], r.get("size_md5_etag_match"), flush=True)
    results = sorted(results, key=lambda x: x["path_public"])
    all_ok = all(r.get("size_md5_etag_match") for r in results) and len(results) == len(entries)
    receipt = {
        "schema": "icme-r8-ds002739-acquisition-receipt-v1", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "task": "complete EEG_data + T1map acquisition for three existing exposed pilots",
        "n_objects": len(entries), "n_eeg_data": 6, "n_t1maps": 3, "n_unique_md5": len(md5_counts),
        "redundant_checksum_identical_downloads": 0, "objects": results,
        "payload_bytes_this_run": counter["bytes"], "allowlist_total_bytes": allow["total_bytes"],
        "cap_bytes": CAP, "within_cap": counter["bytes"] <= CAP, "all_checksums_verified": all_ok,
        "task1_metadata_bytes": task1["full_cohort_authoritative_bytes"],
        "quota_before": quota_before, "private_root_du_before": du_before,
        "private_root_du_after": int(subprocess.run(["du", "-sb", str(PRIV)], capture_output=True, text=True).stdout.split()[0]),
        "runtime": {"wall_seconds": time.time() - t0, "process_cpu_seconds": time.process_time() - cpu0},
        "no_new_bold_or_events_downloaded": True,
        "public_safety": {"paths_aliases_only": True, "raw_payload_private_only": True},
    }
    (PRIV / "receipts" / "R8_DS002739_ACQUISITION_RECEIPT.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    if not all_ok:
        (PRIV / "receipts" / "FAILED_R8_DS002739_ACQUISITION_RECEIPT.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        raise SystemExit("acquisition verification failed; preserved privately")
    prog_p = HERE / "TASK_PROGRESS.json"; prog = json.loads(prog_p.read_text())
    prog["tasks"]["Task1_ds002739_duplication_audit"]["status"] = "complete_pending_full_signal_analysis"
    prog["tasks"]["Task2_ds002739_full_eeg_acquisition_qc"] = {"status": "acquisition_complete_pending_parsing_qc", "payload_bytes": counter["bytes"], "n_objects": len(entries)}
    prog_p.write_text(json.dumps(prog, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"decision": "R8_DS002739_ACQUISITION_COMPLETE", "bytes": counter["bytes"], "objects": len(results), "all_checksums": all_ok, "wall_seconds": time.time() - t0}))

if __name__ == "__main__":
    main()
