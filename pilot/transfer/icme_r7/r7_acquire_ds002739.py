"""ICME-R7 Task 2: acquisition of frozen ds002739 allowlist under the 2 GB pilot payload cap.

Full: selected BOLD, BOLD event TSVs, EEG event MAT files, electrode_info.elp.
Bounded ranges only: EEG_data MATLAB files (full six-file payload exceeds cap).
All raw payload stays in private task-local storage outside Git.
"""
from __future__ import annotations
import concurrent.futures, hashlib, json, os, pathlib, shutil, subprocess, threading, time, urllib.request

HERE = pathlib.Path(__file__).resolve().parent
PRIV = pathlib.Path(os.environ["ICME_R7_PRIVATE_ROOT"])
PAYLOAD = PRIV / "payload"
RECEIPTS = PRIV / "receipts"
LOGS = PRIV / "logs"
CAP = 2_000_000_000
BUDGET = 1_900_000_000
PREFIX = 32 * 1024 * 1024
SUFFIX = 4 * 1024 * 1024

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()

def md5_file(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()

def git_blob_sha1(p):
    data = pathlib.Path(p).read_bytes()
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()

def get_with_retry(url, headers=None, timeout=120):
    last = None
    for a in range(4):
        try:
            req = urllib.request.Request(url, headers=headers or {})
            return urllib.request.urlopen(req, timeout=timeout)
        except Exception as e:
            last = e; time.sleep(2 * (a + 1))
    raise last

def resolve_entry(entry):
    """Resolve public alias path to private accession path and official S3 URL."""
    pm = json.loads((PRIV / "pilot_map_private.json").read_text())
    rel_pub = entry["path"]; rel_actual = rel_pub
    for alias, actual in pm.items():
        if alias.startswith("pilot_"):
            if rel_pub == alias or rel_pub.startswith(alias + "/"):
                rel_actual = rel_pub.replace(alias, actual, 1 if rel_pub == alias else 1)
                # also replace alias embedded in filenames for that subject
                rel_actual = rel_pub.replace(alias, actual)
                break
    root = "https://s3.amazonaws.com/openneuro.org/"
    url = root + ("ds002739/" + rel_actual if rel_pub.startswith("additional_files/") else "ds002739/" + rel_actual)
    return rel_pub, rel_actual, url

def download_full(entry, counter, lock):
    rel_pub, rel_actual, url = resolve_entry(entry)
    rel = rel_pub; dest = PAYLOAD / rel_actual
    dest.parent.mkdir(parents=True, exist_ok=True)
    # HEAD not counted as payload (metadata)
    if dest.exists():
        return {"path": rel, "status": "already_present", "bytes": dest.stat().st_size}
    tmp = dest.with_suffix(dest.suffix + ".part")
    t0 = time.time(); n = 0; etag = None
    resp = get_with_retry(url)
    etag = (resp.headers.get("ETag") or "").strip('"')
    with open(tmp, "wb") as f:
        while True:
            c = resp.read(1 << 20)
            if not c: break
            f.write(c); n += len(c)
            with lock: counter["bytes"] += len(c)
            if counter["bytes"] > BUDGET:
                raise RuntimeError(f"budget exceeded while downloading {rel}")
    os.replace(tmp, dest)
    out = {"path": rel, "status": "ok", "bytes": n, "expected_size": entry["size_bytes"], "size_match": n == entry["size_bytes"],
           "sha256": sha256_file(dest), "md5": md5_file(dest), "etag": etag, "wall_seconds": time.time() - t0}
    if "md5" in entry:
        out["expected_md5"] = entry["md5"]; out["md5_match"] = out["md5"] == entry["md5"]; out["etag_match_md5"] = etag == entry["md5"]
        if not (out["size_match"] and out["md5_match"]): raise RuntimeError(f"checksum failure {rel}: {out}")
    elif "git_blob_sha1" in entry:
        out["expected_git_blob_sha1"] = entry["git_blob_sha1"]; out["git_blob_sha1"] = git_blob_sha1(dest)
        out["git_blob_sha1_match"] = out["git_blob_sha1"] == entry["git_blob_sha1"]
        if not (out["size_match"] and out["git_blob_sha1_match"]): raise RuntimeError(f"git blob checksum failure {rel}: {out}")
    return out

def fetch_range(entry, start, end, label, counter, lock):
    rel_pub, rel_actual, url = resolve_entry(entry)
    rel = rel_pub; base = PAYLOAD / "eeg_ranges" / pathlib.Path(rel_actual).name
    base.parent.mkdir(parents=True, exist_ok=True)
    dest = base.with_suffix(base.suffix + f".{label}.bin")
    headers = {"Range": f"bytes={start}-{end}"}
    t0 = time.time()
    resp = get_with_retry(url, headers=headers)
    status = resp.status
    data = resp.read()
    with lock: counter["bytes"] += len(data)
    if counter["bytes"] > BUDGET:
        raise RuntimeError(f"budget exceeded while fetching range {rel} {label}")
    dest.write_bytes(data)
    cr = resp.headers.get("Content-Range", "")
    etag = (resp.headers.get("ETag") or "").strip('"')
    expected_len = end - start + 1
    return {"path": rel, "chunk_label": label, "range_start": start, "range_end": end, "http_status": status,
            "content_range": cr, "bytes": len(data), "expected_range_bytes": expected_len,
            "range_length_match": len(data) == expected_len, "sha256": hashlib.sha256(data).hexdigest(),
            "etag": etag, "etag_matches_manifest_md5": etag == entry.get("md5"), "wall_seconds": time.time() - t0,
            "magic_hex": data[:16].hex()}

def main():
    t0 = time.time()
    manifest = json.loads((HERE / "SOURCE_MANIFEST.json").read_text())
    syn = json.loads((HERE / "R7_SYNTHETIC_TEST_REPORT.json").read_text())
    if not syn.get("verification_passed"):
        raise SystemExit("synthetic tests did not pass; acquisition refused")
    if sha256_file(HERE / "SOURCE_MANIFEST.json") != json.loads((HERE / "FROZEN_TECHNICAL_SPEC.json").read_text())["source_manifest_sha256"]:
        raise SystemExit("SOURCE_MANIFEST hash does not match frozen spec")
    PAYLOAD.mkdir(parents=True, exist_ok=True); RECEIPTS.mkdir(parents=True, exist_ok=True); LOGS.mkdir(parents=True, exist_ok=True)
    quota_before = subprocess.run(["quota", "-s"], capture_output=True, text=True).stdout
    du_before = int(subprocess.run(["du", "-sb", str(PRIV)], capture_output=True, text=True).stdout.split()[0])
    full = [e for e in manifest["acquisition_allowlist"] if e["acquisition_mode"] == "full"]
    eeg = [e for e in manifest["acquisition_allowlist"] if e["acquisition_mode"].startswith("bounded_http_ranges")]
    planned_initial = sum(e["size_bytes"] for e in full) + sum(min(PREFIX, e["size_bytes"] - min(SUFFIX, e["size_bytes"])) + min(SUFFIX, e["size_bytes"]) for e in eeg)
    if planned_initial > BUDGET:
        raise SystemExit(f"planned initial acquisition {planned_initial} exceeds protocol budget {BUDGET}")
    counter = {"bytes": 0}; lock = threading.Lock(); results = {"full": [], "eeg_ranges": []}
    # Full files in bounded parallel pool
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(download_full, e, counter, lock): e for e in full}
        for f in concurrent.futures.as_completed(futs):
            r = f.result(); results["full"].append(r)
            print("FULL", r["path"], r["bytes"], r.get("md5_match", r.get("git_blob_sha1_match")), flush=True)
    # Bounded EEG ranges: prefix + suffix per session file
    for e in eeg:
        sz = e["size_bytes"]
        p_end = min(PREFIX, sz) - 1
        results["eeg_ranges"].append(fetch_range(e, 0, p_end, "prefix", counter, lock))
        s_start = max(p_end + 1, sz - SUFFIX)
        if s_start < sz:
            results["eeg_ranges"].append(fetch_range(e, s_start, sz - 1, "suffix", counter, lock))
        print("EEG_RANGES", e["path"], counter["bytes"], flush=True)
    receipt = {
        "schema": "icme-r7-ds002739-acquisition-receipt-v1",
        "dataset_id": "ds002739", "snapshot": "1.0.0", "source_commit": manifest["providers"]["github_master_commit"],
        "selected_pilots": manifest["selected_technical_pilots"],
        "technical_pilot_status": "PERMANENTLY_EXCLUDED_FROM_UNTOUCHED_EVALUATION",
        "acquisition_mode": "Selective: full BOLD/events/electrode; bounded HTTP ranges only for EEG data due to 2 GB payload cap.",
        "full_files": sorted(results["full"], key=lambda x: x["path"]),
        "eeg_ranges": sorted(results["eeg_ranges"], key=lambda x: (x["path"], x["range_start"])),
        "all_full_checks_passed": all(r.get("size_match") and (r.get("md5_match") is True if "expected_md5" in r else r.get("git_blob_sha1_match") is True) for r in results["full"]),
        "all_ranges_206_and_etag_match": all(r["http_status"] == 206 and r["range_length_match"] and r["etag_matches_manifest_md5"] for r in results["eeg_ranges"]),
        "payload_bytes_this_run": counter["bytes"],
        "planned_initial_bytes": planned_initial,
        "remaining_budget_bytes": BUDGET - counter["bytes"],
        "payload_cap_bytes": CAP,
        "within_payload_cap": counter["bytes"] <= CAP,
        "private_root_du_bytes_before": du_before,
        "private_root_du_bytes_after": int(subprocess.run(["du", "-sb", str(PRIV)], capture_output=True, text=True).stdout.split()[0]),
        "wall_seconds": time.time() - t0,
        "full_file_count": len(results["full"]), "bounded_range_chunk_count": len(results["eeg_ranges"]),
        "no_full_eeg_data_downloaded": all(r["bytes"] < e["size_bytes"] for r in results["eeg_ranges"] for e in eeg if e["path"] == r["path"]),
        "private_storage_note": "Raw payload remains in private task-local storage; only this public-safe receipt/hashes are committed.",
    }
    if not (receipt["all_full_checks_passed"] and receipt["all_ranges_206_and_etag_match"] and receipt["within_payload_cap"]):
        (RECEIPTS / "failed_acquisition_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        raise SystemExit("acquisition verification failed; preserved privately")
    (RECEIPTS / "DS002739_ACQUISITION_RECEIPT.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    (HERE / "DS002739_ACQUISITION_RECEIPT.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "ACQUISITION_COMPLETE", "payload_bytes": counter["bytes"], "full": len(results["full"]), "ranges": len(results["eeg_ranges"]), "fits_cap": counter["bytes"] <= CAP}))

if __name__ == "__main__":
    main()
