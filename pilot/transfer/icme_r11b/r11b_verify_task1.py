#!/usr/bin/env python3
"""Independent verification of ICME-R11B Task 1 Gallego screening artifacts.
Recomputes facts directly from private metadata headers and checks public JSON/MD
for schema consistency, required facts, and public-safety constraints.
"""
import collections, glob, json, os, pathlib, re, scipy.io, numpy as np, time
HERE = pathlib.Path(__file__).resolve().parent
PRIV = pathlib.Path(os.environ.get("ICME_R11B_PRIVATE_ROOT", HERE.parents[2].parent / "runs/icme-r11b-internal"))
META = PRIV / "metadata"
def main():
    checks = []
    def add(name, ok, detail=""):
        checks.append({"name": name, "passed": bool(ok), "detail": str(detail)})
    pubp = HERE / "R11B_GALLEGO_SCREENING_SUMMARY.json"
    mdp = HERE / "R11B_TASK1_GALLEGO_SCREENING.md"
    pub = json.loads(pubp.read_text())
    md = mdp.read_text()
    # recompute from private metadata
    sets = sorted((META / "gallego_sets").rglob("*.set"))
    rows = []
    for p in sets:
        e = scipy.io.loadmat(str(p), squeeze_me=True, struct_as_record=False)["EEG"]
        ev, ur = e.event, e.urevent
        n_ev = 0 if (isinstance(ev, np.ndarray) and ev.size == 0) else len(ev)
        n_ur = 0 if (isinstance(ur, np.ndarray) and ur.size == 0) else len(ur)
        rel = str(p.relative_to(META / "gallego_sets"))
        typ = "derivative" if "derivatives" in rel else "raw"
        labs = [str(getattr(c, "labels")) for c in e.chanlocs]
        nod = getattr(e.chaninfo, "nodatchans", None)
        sfp = [str(x).split("\t")[0] for x in np.atleast_1d(e.chaninfo.filecontent)]
        rows.append((typ, int(e.nbchan), int(e.srate), float(e.xmax), n_ev, n_ur, tuple(labs), str(getattr(nod, "labels", "")), len(sfp), len(e.chanlocs)))
    n_sets = len(rows)
    n_raw = sum(1 for r in rows if r[0] == "raw")
    n_der = sum(1 for r in rows if r[0] == "derivative")
    layouts = set(r[6] for r in rows)
    expected_labs = tuple([f"E{i}" for i in range(1, 33)] + ["ECG"])
    hdr = json.loads((META / "gal_nifti_headers.json").read_text())["headers"]
    bold = collections.defaultdict(list)
    for name, h in hdr.items():
        if "func" in name.split("/") and name.endswith("_bold.nii.gz"):
            fn = name.split("/")[-1]
            bold[(fn.split("_")[1], fn.split("_task-")[1].split("_")[0])].append(h)
    files = json.loads((META / "gal_allfiles.json").read_text())
    raw_fdt = collections.Counter(); der_fdt = collections.Counter()
    for x in files:
        if x["filename"].endswith(".fdt"):
            task = x["filename"].split("_task-")[1].split("_")[0]
            (der_fdt if "derivatives" in x["folder_path"] else raw_fdt)[task] += 1
    meta = json.loads((META / "gal_meta.json").read_text())
    ee = pub["embedded_eeglab_headers"]; bm = pub["bold_and_structural"]; rp = pub["release_pin"]
    add("public_summary_schema", pub.get("schema") == "icme-r11b-gallego-screening-v1")
    add("public_summary_stage", pub.get("stage") == "ICME-R11B Task1")
    add("set_count_160", n_sets == 160 and ee["n_sets"] == 160, n_sets)
    add("raw_100_derivative_60", n_raw == 100 and n_der == 60 and ee["raw_sets"] == 100 and ee["gradient_corrected_derivative_sets"] == 60)
    add("all_33_channels", all(r[1] == 33 for r in rows) and ee["nbchan_values"] == [33])
    add("all_1000hz", all(r[2] == 1000 for r in rows) and ee["sampling_hz_values"] == [1000])
    add("single_generic_layout", len(layouts) == 1 and expected_labs in layouts and ee["label_layouts"] == 1 and ee["channel_labels_generic_egi"] is True)
    add("all_nodatchan_cz", all(r[7] == "Cz" for r in rows) and ee["nodatchans_reference_only"] == ["Cz"])
    add("loc_file_gsn32_36_lines", all(r[8] == 36 for r in rows) and ee["loc_file_labels_count"] == [36] and ee["chaninfo_loc_file"] == ["GSN-HydroCel-32.sfp"])
    add("zero_events_all_sets", sum(r[4] for r in rows) == 0 and sum(r[5] for r in rows) == 0 and ee["event_rows_total"] == 0 and ee["urevent_rows_total"] == 0 and ee["sets_with_any_event_or_urevent"] == 0)
    add("events_in_md_zero_claim", "0 event rows and 0 urevent rows" in md)
    add("bold_counts", sum(len(v) for v in bold.values()) == 59 and bm["bold_runs_total"] == 59)
    add("rest_session1_19", sum(len(v) for k, v in bold.items() if k == ("ses-001", "rest")) == 19 and bm["rest_runs_session1_concurrent_with_eeg"] == 19)
    add("rest_session2_20", sum(len(v) for k, v in bold.items() if k == ("ses-002", "rest")) == 20 and bm["rest_runs_session2_without_eeg"] == 20)
    add("eoec_20", sum(len(v) for k, v in bold.items() if k == ("ses-001", "eoec")) == 20 and bm["eoec_runs_session1"] == 20)
    add("bold_shapes", bm["rest_volume_count_values"] == [300] and bm["eoec_volume_count_values"] == [120] and bm["tr_s_values"] == [2.0])
    add("t1w_40", sum(1 for n in hdr if "T1w.nii.gz" in n) == 40 and bm["t1w_series_count"] == 40)
    add("raw_fdt_counts", ee["raw_fdt_files_by_task"] == dict(sorted(raw_fdt.items())) and ee["raw_fdt_files_by_task"]["fmrirestingec"] == 15)
    add("derivative_fdt_counts", ee["derivative_fdt_files_by_task"] == dict(sorted(der_fdt.items())) and all(v == 20 for v in der_fdt.values()))
    add("release_metadata_facts", rp["dataset_id"] == meta["id"] and rp["version"] == meta["version"] == 2 and rp["doi"] == meta["doi"]["id"] and rp["repository_license_label"] == meta["data_licence"]["short_name"] and rp["file_count"] == len(files) == 859 and rp["uncompressed_bytes"] == sum(x["size"] for x in files))
    add("license_conflict_flag", rp["license_or_release_label_conflict"] is True and ("Public Domain Dedication and License v1.0" in rp["embedded_bids_license"] or "PDDL v1.0" in rp["embedded_bids_license"]))
    add("classification_no_go", pub["qualification_assessment"]["classification"] == "TECHNICAL_NO_GO_SCREENING_BLOCKERS")
    add("markdown_decision_matches", "TECHNICAL_NO_GO_SCREENING_BLOCKERS" in md and "standard-19" in md.lower())
    # public safety: no participant IDs, private paths, or raw payload files in public folder
    pubtext = pubp.read_text() + "\n" + md
    add("no_participant_identifiers_in_public", re.search(r"sub-\d+", pubtext) is None)
    add("no_private_paths_in_public", ("/panfs/" not in pubtext) and (".work/runs" not in pubtext) and ("icme-r11b-internal" not in pubtext))
    files_pub = sorted(p.name for p in HERE.iterdir() if p.is_file())
    add("no_private_payload_files_committed", not any(x.endswith((".fdt",".nii.gz",".mat",".edf",".eeg",".vhdr",".vmrk",".npz",".npy")) for x in files_pub))
    add("no_private_hash_or_credentials", ("sha256" not in pubtext.lower()) and ("password" not in pubtext.lower()) and ("token" not in pubtext.lower()))
    passed = sum(1 for c in checks if c["passed"]); failed = [c for c in checks if not c["passed"]]
    receipt = {"schema": "icme-r11b-task1-verification-v1", "stage": "ICME-R11B Task1", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "status": "PASS" if not failed else "FAIL", "n_checks": len(checks), "n_passed": passed, "n_failed": len(failed), "checks": checks}
    out = HERE / "R11B_TASK1_INDEPENDENT_VERIFICATION_RECEIPT.json"
    out.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"status": receipt["status"], "n_checks": len(checks), "n_passed": passed, "n_failed": len(failed), "failed": [c["name"] for c in failed]}, indent=1))
    if failed: raise SystemExit(1)
if __name__ == "__main__":
    main()
