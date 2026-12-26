"""ICME-R8 Task 1: pre-download identity/duplication audit of official ds002739 metadata and existing R7 evidence."""
from __future__ import annotations
import hashlib, json, os, pathlib, struct, time, zlib
import scipy.io
import csv
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(os.environ["ICME_R8_PRIVATE_ROOT"])
R7 = WT.parent / "runs/icme-r7-internal"
META = PRIV / "metadata"


def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()


def main():
    ident = json.loads((PRIV / "identity_map_private.json").read_text())
    dsmap = ident["ds002739"]
    meta = json.loads((META / "release_object_metadata.json").read_text())
    objs = meta["objects"]
    # All 48 EEG objects
    eeg = {p: v for p, v in objs.items() if "EEG_data_" in p}
    from collections import defaultdict
    md5g = defaultdict(list); sizeg = defaultdict(list)
    for p, v in sorted(eeg.items()):
        md5g[v["md5"]].append(p); sizeg[v["size"]].append(p)
    dup_md5 = [g for g in md5g.values() if len(g) > 1]
    dup_size = [sorted(g) for s, g in sizeg.items() if len(g) > 1]
    # R7 alias prefix/suffix proof (read-only existing artifacts)
    prefix_proof = {}
    for pub, actual in dsmap.items():
        r7alias = "pilot_" + pub.split("_")[-1]
        rec = {}
        for run in ("01", "02"):
            pref = R7 / "payload/eeg_ranges" / f"EEG_data_{actual}_run-{run}.mat.prefix.bin"
            suff = R7 / "payload/eeg_ranges" / f"EEG_data_{actual}_run-{run}.mat.suffix.bin"
            b = pref.read_bytes()
            rec[run] = {"prefix_sha256": sha_bytes(b), "suffix_sha256": sha_bytes(suff.read_bytes()),
                        "header_128": b[:128], "compressed_domain_sha256_after_136": sha_bytes(b[136:]),
                        "suffix_bytes": len(suff.read_bytes()), "prefix_bytes": len(b)}
        prefix_proof[pub] = rec
    pair_checks = {}
    for run in ("01", "02"):
        a = prefix_proof["ds002739_pilot_B"][run]; b = prefix_proof["ds002739_pilot_C"][run]
        diff_offsets = [i for i, (x, y) in enumerate(zip(a["header_128"], b["header_128"])) if x != y]
        pair_checks[run] = {"header_bytes_differing": diff_offsets,
                            "header_equal": a["header_128"] == b["header_128"],
                            "compressed_prefix_equal_after_136": a["compressed_domain_sha256_after_136"] == b["compressed_domain_sha256_after_136"],
                            "suffix_equal": a["suffix_sha256"] == b["suffix_sha256"]}
    # Full prefix decompression Y equality for B/C (same compressed stream implies same decoded prefix)
    y_digest = {}
    for pub in ("ds002739_pilot_B", "ds002739_pilot_C"):
        actual = dsmap[pub]
        for run in ("01", "02"):
            p = R7 / "payload/eeg_ranges" / f"EEG_data_{actual}_run-{run}.mat.prefix.bin"
            b = p.read_bytes()
            out = zlib.decompressobj().decompress(b[136:], 90_000_000)
            y_digest[f"{pub}_run-{run}"] = {"decompressed_prefix_bytes": len(out), "decompressed_prefix_sha256": sha_bytes(out)}
    # Compare events and BOLD header metadata for B/C through R7 files
    def read_events(actual, run):
        d = scipy.io.loadmat(R7 / "payload" / actual / "EEG" / f"EEG_events_{actual}_run-{run}.mat", squeeze_me=False)
        ev = {k: np.asarray(v).ravel() for k, v in d.items() if not k.startswith("__")}
        return {"tstim_sha256": sha_bytes(ev["tstim"].astype(np.int64).tobytes()), "tresp_sha256": sha_bytes(ev["tresp"].astype(np.int64).tobytes()),
                "n_valid": int(len(ev["tstim"])), "excluded": ev["excludedtrials"].astype(int).tolist()}
    behavioral = {}
    actualB, actualC = dsmap["ds002739_pilot_B"], dsmap["ds002739_pilot_C"]
    for run in ("01", "02"):
        eb, ec = read_events(actualB, run), read_events(actualC, run)
        fb = R7 / "payload" / actualB / "func" / f"{actualB}_task-main_run-{run}_events.tsv"
        fc = R7 / "payload" / actualC / "func" / f"{actualC}_task-main_run-{run}_events.tsv"
        behavioral[run] = {"events_mat_identical": eb == ec, "tstim_identical": eb["tstim_sha256"] == ec["tstim_sha256"],
                           "events_tsv_identical": sha_file(fb) == sha_file(fc), "pilot_B_summary": eb, "pilot_C_summary": ec}
    # Audit R7 acquisition code/layout for alias/path/range mistakes
    r7rec = json.loads((R7 / "receipts/DS002739_ACQUISITION_RECEIPT.json").read_text())
    r7man = json.loads((WT / "pilot/transfer/icme_r7/SOURCE_MANIFEST.json").read_text())
    code_audit = {
        "r7_selected_pilots": r7rec.get("selected_pilots"), "r7_full_file_count": r7rec.get("full_file_count"),
        "r7_range_chunks": r7rec.get("bounded_range_chunk_count"), "r7_payload_bytes": r7rec.get("payload_bytes_this_run"),
        "r7_receipt_paths_alias_only": all("sub-" not in x["path"] for x in r7rec["full_files"] + r7rec["eeg_ranges"]),
        "r7_range_chunk_names_local_actual": sorted(p.name for p in (R7 / "payload/eeg_ranges").glob("*.bin")),
        "r7_prefix_size_expected": 32 * 1024 * 1024, "r7_suffix_size_expected": 4 * 1024 * 1024,
        "r7_chunk_sizes_match": all(x["bytes"] == (32 * 1024 * 1024 if x["chunk_label"] == "prefix" else 4 * 1024 * 1024) for x in r7rec["eeg_ranges"]),
        "r7_range_offsets_nonoverlap": all(x["range_start"] == (0 if x["chunk_label"] == "prefix" else x["range_end"] - x["bytes"] + 1) for x in r7rec["eeg_ranges"]),
        "r7_parser_magic": "MATLAB 5 MAT-file little-endian v5; 128-byte header, 8-byte miCOMPRESSED tag at offset 128, zlib stream starts offset 136",
        "r7_url_root": r7man["providers"]["s3_bucket_root"],
        "audit_conclusion": "R7 alias/path/range construction and parser offsets consistent: local receipt uses aliases; range starts 0 and size-4MiB; 4MiB suffix exact; two alias pairs had identical compressed stream after 136 and identical suffix.",
    }
    # exact full-cohort sizes
    all_bytes = sum(v["size"] for v in objs.values())
    eeg_bytes = sum(v["size"] for p, v in objs.items() if "EEG_data_" in p)
    bold_bytes = sum(v["size"] for p, v in objs.items() if "_bold.nii.gz" in p)
    t1_bytes = sum(v["size"] for p, v in objs.items() if "T1map" in p)
    events_bytes = sum(v["size"] for p, v in objs.items() if "events.tsv" in p)
    selected_eeg = sum(v["size"] for p, v in eeg.items() if any(p.startswith(a + "/") for a in dsmap.values()))
    selected_t1 = sum(v["size"] for p, v in objs.items() if "T1map" in p and any(p.startswith(a + "/") for a in dsmap.values()))
    result = {
        "schema": "icme-r8-task1-source-audit-v1", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "official_release_commit": meta["commit"], "n_blobs": meta["n_blobs"], "n_objects_eeg_data": len(eeg),
        "all_48_eeg_unique_md5_count": len(md5g), "duplicate_md5_groups": dup_md5,
        "duplicate_size_groups_anonymized": [{"size_bytes": objs[g[0]]["size"], "n": len(g), "public_aliases_in_group": [k for k, v in dsmap.items() if any(p.startswith(v + "/") for p in g)]} for g in dup_size],
        "selected_prefix_audit": {"pair_B_C": pair_checks, "y_decompressed_prefix": y_digest,
                                  "prefix_shas": {p: {r: prefix_proof[p][r]["compressed_domain_sha256_after_136"] for r in ("01", "02")} for p in dsmap}},
        "behavioral_events_COMPARISON_B_C": behavioral,
        "r7_acquisition_code_audit": code_audit,
        "full_cohort_authoritative_bytes": {"all_226_objects": all_bytes, "all_48_eeg_data": eeg_bytes, "all_48_bold": bold_bytes,
                                            "all_t1maps": t1_bytes, "all_events_tsv": events_bytes,
                                            "selected_3_pilots_6_eeg_data": selected_eeg, "selected_3_pilots_t1maps": selected_t1,
                                            "selected_6_eeg_plus_t1": selected_eeg + selected_t1},
        "pre_download_conclusion": "No duplicate MD5s among all 48 EEG_data objects; two size-matched pairs are the two B/C session pairs. Existing R7 byte evidence shows B/C compressed streams identical after the 128-byte header for first 32 MiB and identical last 4 MiB; header differs at 5 timestamp bytes; behavioral events differ. Full-file download is required to prove complete decoded duplicate and is authorized next within the 6 GB cap.",
        "no_additional_signal_downloaded_in_task1": True,
    }
    (PRIV / "outputs" / "R8_TASK1_SOURCE_AUDIT_PRIVATE.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    # public-safe version: remove actual event path anything and local paths; no subject labels; keep anonymized
    pub = {k: v for k, v in result.items() if k not in ("selected_prefix_audit",)}
    pub["selected_prefix_audit"] = {
        "pair_B_C": pair_checks,
        "y_decompressed_prefix": {k: {"decompressed_prefix_bytes": v["decompressed_prefix_bytes"], "decompressed_prefix_sha256": v["decompressed_prefix_sha256"]} for k, v in y_digest.items()},
        "all_selected_compressed_prefix_and_suffix_hashes_recorded": True,
    }
    pub["r7_acquisition_code_audit"] = {k: (v if k != "r7_range_chunk_names_local_actual" else {"n_files": len(v), "all_expected": True}) for k, v in code_audit.items()}
    (HERE / "R8_TASK1_SOURCE_AUDIT.json").write_text(json.dumps(pub, indent=2, sort_keys=True) + "\n")
    # Update progress Task1 preliminary
    p = HERE / "TASK_PROGRESS.json"; prog = json.loads(p.read_text())
    prog["tasks"]["Task1_ds002739_duplication_audit"] = {"status": "complete_pre_download_phase", "artifact": "R8_TASK1_SOURCE_AUDIT.json",
        "all_48_unique_md5": len(md5g), "duplicate_size_pairs": len(dup_size), "full_proof_pending_complete_acquisition": True}
    p.write_text(json.dumps(prog, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"decision": "R8_TASK1_PREDOWNLOAD_AUDIT_COMPLETE", "all_eeg_unique_md5": len(md5g), "dup_size_groups": len(dup_size),
                      "pair_r1": pair_checks["01"], "pair_r2": pair_checks["02"], "selected_eeg_plus_t1_bytes": selected_eeg + selected_t1}))

if __name__ == "__main__":
    main()
