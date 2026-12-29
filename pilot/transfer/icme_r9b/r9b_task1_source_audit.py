#!/usr/bin/env python3
"""ICME-R9B Task 1: metadata-only source and feasibility audit for ds007216 v1.2.0.

Reads cached release metadata/headers from the private task root (no raw signal
or BOLD payload is read here). Produces a private detailed run audit and a
public-safe aggregate summary with alias-mapped run codes only.
"""
from __future__ import annotations
import collections, csv, hashlib, json, os, pathlib, re, time

HERE = pathlib.Path(__file__).resolve().parent
PRIV = pathlib.Path(os.environ.get("ICME_R9B_PRIVATE_ROOT", HERE.parents[2].parent / "runs/icme-r9b-internal"))
META = PRIV / "metadata"
MRELEASE = META / "ds007216_release_metadata"
INV = META / "ds007216_s3_inventory_private.json"
HDRS = META / "ds007216_nifti_headers_private.json"
STD19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8",
         "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]


def parse_run_key(rel):
    m = re.match(r"(sub-\d+)/(ses-\d+)/(?:eeg|func)/(.+?)_task-([^_]+)_run-(\d+)_(eeg|bold)", rel)
    if not m:
        return None
    return {"sub": m.group(1), "ses": m.group(2), "base": f"{m.group(1)}_{m.group(2)}_task-{m.group(4)}_run-{m.group(5)}",
            "task": m.group(4), "run": m.group(5)}


def parse_vmrk(p):
    lines = p.read_text(errors="ignore").splitlines()
    markers = []
    for l in lines:
        if not l.startswith("Mk") or "=" not in l:
            continue
        right = l.split("=", 1)[1]
        parts = right.split(",")
        if len(parts) < 3:
            continue
        typ, desc = parts[0], parts[1]
        try:
            pos = int(parts[2])
        except Exception:
            continue
        markers.append({"type": typ, "desc": desc, "position_1based": pos})
    return markers


def main():
    t0 = time.time()
    inv = json.loads(INV.read_text())
    hdrs = json.loads(HDRS.read_text())["headers"]
    objs = [o for o in inv["objects"] if not os.path.basename(o["key"]).startswith("._")]
    by_key = {o["key"]: o for o in objs}
    # enumerate runs
    raw_bases = {}; bold_bases = {}
    for o in objs:
        k = o["key"]
        m = re.match(r"ds007216/(sub-\d+)/(ses-\d+)/(eeg|func)/(.+?)_task-([^_]+)_run-(\d+)_(eeg\.eeg|bold\.nii\.gz)$", k)
        if not m:
            continue
        sub, ses, mod, base, task, run, kind = m.groups()
        rec = {"sub": sub, "ses": ses, "base": f"{sub}_{ses}_task-{task}_run-{run}", "task": task, "run": run}
        if kind == "eeg.eeg":
            raw_bases[rec["base"]] = rec
        else:
            bold_bases[rec["base"]] = rec
    all_bases = sorted(set(raw_bases) | set(bold_bases))
    # session list
    sessions = sorted(set(f"{r['sub']}/{r['ses']}" for r in list(raw_bases.values()) + list(bold_bases.values())))
    subjects = sorted(set(r["sub"] for r in list(raw_bases.values()) + list(bold_bases.values())))
    # output map: private actual base -> public run code
    pub_code = {b: f"ds007216_run_{i+1:03d}" for i, b in enumerate(all_bases)}
    # reports
    reports = {}
    for p in MRELEASE.rglob("eeg_preproc_report.csv"):
        rel = p.relative_to(MRELEASE)
        sess = "/".join(rel.parts[1:3])
        with p.open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                eeg_file = row.get("eeg_files", "")
                b = re.sub(r"_eeg(?:_events)?\.set$", "", eeg_file)
                b = re.sub(r"_eeg\.eeg$", "", b)
                reports[b] = dict(row)
    # standard 19 order check per channels file
    channels_info = {}
    for p in MRELEASE.rglob("*_channels.tsv"):
        if "/eeg/" not in str(p):
            continue
        rows = list(csv.DictReader(p.open(encoding="utf-8-sig"), delimiter="\t"))
        names = [r["name"] for r in rows]
        types = [r["type"] for r in rows]
        units = [r["units"] for r in rows]
        channels_info[p.name] = {"names": names, "types": types, "units": units}
    layouts = collections.Counter(tuple(v["names"]) for v in channels_info.values())
    layout = layouts.most_common(1)[0][0]
    std19_exact = all(x in layout for x in STD19)
    std19_indexes = [layout.index(x) for x in STD19] if std19_exact else []
    chan_types = collections.Counter(zip(layout, next(iter(channels_info.values()))["types"]))
    # all eeg json etc
    records = {}
    for b in all_bases:
        rec = dict(raw_bases.get(b) or bold_bases.get(b))
        sub, ses = rec["sub"], rec["ses"]
        # raw eeg metadata if present
        eeg_json_p = MRELEASE / sub / ses / "eeg" / f"{b}_eeg.json"
        vhdr_p = MRELEASE / sub / ses / "eeg" / f"{b}_eeg.vhdr"
        vmrk_p = MRELEASE / sub / ses / "eeg" / f"{b}_eeg.vmrk"
        ev_p = MRELEASE / sub / ses / "eeg" / f"{b}_events.tsv"
        ch_p = MRELEASE / sub / ses / "eeg" / f"{b}_channels.tsv"
        bold_json_p = MRELEASE / sub / ses / "func" / f"{b}_bold.json"
        bold_ev_p = MRELEASE / sub / ses / "func" / f"{b}_events.tsv"
        raw_present = b in raw_bases
        bold_present = b in bold_bases
        r = {"public_run_code": pub_code[b], "task": rec["task"], "run": rec["run"], "session_alias_private": f"{sub}/{ses}",
             "raw_eeg_present": raw_present, "bold_present": bold_present}
        # BOLD header/JSON
        bold_hdr_key = f"ds007216/{sub}/{ses}/func/{b}_bold.nii.gz"
        if bold_hdr_key in hdrs:
            h = hdrs[bold_hdr_key]
            r["bold_shape"] = h["shape"]; r["bold_n_volumes"] = int(h["shape"][3]); r["bold_zooms"] = h["zooms"]
            r["bold_qform_code"] = h["qform_code"]; r["bold_sform_code"] = h["sform_code"]
            r["bold_affine_sha256"] = hashlib.sha256(json.dumps(h["affine"]).encode()).hexdigest()
        if bold_json_p.exists():
            bj = json.loads(bold_json_p.read_text())
            r["bold_tr"] = bj.get("RepetitionTime"); r["bold_ef"] = bj.get("EchoTime")
            r["bold_pe"] = bj.get("PhaseEncodingDirection"); r["bold_slice_timing_n"] = len(bj.get("SliceTiming", []))
            r["bold_est_dur"] = bj.get("EstimatedAcquisitionDuration")
            r["bold_slice_thickness"] = bj.get("SliceThickness"); r["bold_multiband"] = bj.get("MultibandAccelerationFactor")
        if bold_ev_p.exists():
            rows = list(csv.DictReader(bold_ev_p.open(encoding="utf-8-sig"), delimiter="\t"))
            r["bold_events_n"] = len(rows); r["bold_events_columns"] = rows[0].keys().__iter__().__length_hint__() if rows else 0
            r["bold_events_trial_values"] = sorted(set(str(x.get("trial", "")) for x in rows))[:5]
        # raw EEG metadata
        if raw_present:
            ej = json.loads(eeg_json_p.read_text()) if eeg_json_p.exists() else {}
            r["eeg_sfreq"] = ej.get("SamplingFrequency"); r["eeg_recording_duration_s"] = ej.get("RecordingDuration")
            r["eeg_ref"] = ej.get("EEGReference"); r["eeg_channel_count_json"] = ej.get("EEGChannelCount")
            r["eeg_misc_count_json"] = ej.get("MiscChannelCount"); r["eeg_ecg_count_json"] = ej.get("ECGChannelCount")
            r["eeg_trig_count_json"] = ej.get("TriggerChannelCount")
            if ch_p.exists():
                rows = list(csv.DictReader(ch_p.open(encoding="utf-8-sig"), delimiter="\t"))
                r["channels_n"] = len(rows); r["channels_layout_identical"] = tuple(x["name"] for x in rows) == layout
                r["standard19_exact"] = all(x in {x2["name"] for x2 in rows} for x in STD19)
                r["units_all_uv"] = all(x["units"] == "µV" for x in rows)
                r["raw_status_all_good"] = all(x.get("status") == "good" for x in rows)
            if vhdr_p.exists():
                txt = vhdr_p.read_text(errors="ignore")
                def hget(k):
                    m = re.search(k + r"=([^\r\n]+)", txt); return m.group(1).strip() if m else None
                r["vhdr_sampling_interval_us"] = hget("SamplingInterval")
                r["vhdr_data_points"] = int(float(hget("DataPoints"))) if hget("DataPoints") else None
                r["vhdr_n_channels_header"] = hget("NumberOfChannels")
                r["vhdr_binary_format"] = hget("BinaryFormat")
                r["vhdr_orientation"] = hget("Orientation")
                r["vhdr_data_file"] = hget("DataFile")
                r["eeg_file_size"] = by_key.get(f"ds007216/{sub}/{ses}/eeg/{b}_eeg.eeg", {}).get("size")
                if r.get("vhdr_data_points") and r.get("vhdr_n_channels_header") and r.get("eeg_file_size"):
                    r["eeg_size_matches_int16"] = int(r["eeg_file_size"]) == int(r["vhdr_data_points"]) * int(r["vhdr_n_channels_header"]) * 2
            if vmrk_p.exists():
                markers = parse_vmrk(vmrk_p)
                tr = [m for m in markers if m["type"].strip() == "Tr"]
                other = collections.Counter(m["type"].strip() for m in markers if m["type"].strip() != "Tr")
                r["vmrk_n_markers"] = len(markers); r["vmrk_tr_count"] = len(tr); r["vmrk_other_types"] = dict(other)
                r["vmrk_tr_positions_1based_first_last"] = [tr[0]["position_1based"], tr[-1]["position_1based"]] if tr else None
                r["vmrk_tr_positions_strictly_increasing"] = all(tr[i]["position_1based"] < tr[i + 1]["position_1based"] for i in range(len(tr) - 1)) if len(tr) > 1 else True
                r["vmrk_tr_positions_within_data"] = all(1 <= m["position_1based"] <= (r.get("vhdr_data_points") or 10**12) for m in tr)
            if ev_p.exists():
                rows = list(csv.DictReader(ev_p.open(encoding="utf-8-sig"), delimiter="\t"))
                tr_rows = [x for x in rows if x.get("trial_type", "").startswith("Tr/")]
                r["eeg_events_n"] = len(rows); r["eeg_events_tr_n"] = len(tr_rows)
                r["eeg_events_tr_samples_first_last"] = [int(float(tr_rows[0]["sample"])), int(float(tr_rows[-1]["sample"]))] if tr_rows else None
                r["eeg_events_tr_samples_strictly_increasing"] = all(int(float(tr_rows[i]["sample"])) < int(float(tr_rows[i + 1]["sample"])) for i in range(len(tr_rows) - 1)) if len(tr_rows) > 1 else True
                r["eeg_events_trial_types_top"] = dict(collections.Counter(x.get("trial_type", "") for x in rows).most_common(5))
                if tr and tr_rows:
                    # compare event sample (likely 0-based) with vmrk position-1
                    ev_s = [int(float(x["sample"])) for x in tr_rows]
                    vk_s = [m["position_1based"] - 1 for m in tr]
                    r["events_vs_vmrk_tr_samples_equal_all"] = ev_s == vk_s
                    r["events_vs_vmrk_tr_samples_max_abs_diff"] = max(abs(a - b2) for a, b2 in zip(ev_s, vk_s)) if len(ev_s) == len(vk_s) else None
        # derivatives inventory
        der_dir = ""
        for o in objs:
            k = o["key"]
            if not k.startswith(f"ds007216/derivatives/{sub}/{ses}/eeg/"):
                continue
            if os.path.basename(k).startswith(b + "_"):
                suffix = os.path.basename(k)[len(b) + 1:]
                r.setdefault("derivative_files", {})[suffix] = o["size"]
        # report row
        rep = reports.get(b)
        if rep:
            try:
                r["report_eeg_markers"] = int(float(rep.get("eeg_markers", "")))
                r["report_fmri_volumes"] = int(float(rep.get("fmri_volumes", "")))
                r["report_marker_minus_volume"] = r["report_eeg_markers"] - r["report_fmri_volumes"]
                r["report_rp_thresh"] = rep.get("rp_thresh"); r["report_skipped_runs"] = rep.get("skipped_runs")
                r["report_eeg_file_field"] = rep.get("eeg_files")
            except Exception:
                r["report_parse_error"] = True
        else:
            r["report_missing"] = True
        # T1w/fmap session availability
        r["t1w_session_available"] = f"ds007216/{sub}/{ses}/anat/{sub}_{ses}_T1w.nii.gz" in by_key
        r["fmap_phasediff_available"] = f"ds007216/{sub}/{ses}/fmap/{sub}_{ses}_phasediff.nii.gz" in by_key
        r["fmap_magnitude1_available"] = f"ds007216/{sub}/{ses}/fmap/{sub}_{ses}_magnitude1.nii.gz" in by_key
        r["fmap_magnitude2_available"] = f"ds007216/{sub}/{ses}/fmap/{sub}_{ses}_magnitude2.nii.gz" in by_key
        records[b] = r
    # README documented terminal marker discrepancies list
    readme = (MRELEASE / "README").read_text()
    # parse named runs in README marker paragraphs manually via regex actual sub/ses/run combos; keep in private detail only
    # aggregate summary
    es = {b: r for b, r in records.items() if r["task"] == "ExperienceSampling"}
    gp = {b: r for b, r in records.items() if r["task"] == "GradCPT"}
    def dist(d, field):
        return dict(collections.Counter(str(r.get(field)) for r in d.values()))
    # differences raw vmrk Tr - bold volumes, events Tr - volumes, report markers - volumes
    for b, r in records.items():
        if r.get("raw_eeg_present") and r.get("bold_present"):
            if r.get("bold_n_volumes") is not None and r.get("vmrk_tr_count") is not None:
                r["vmrk_tr_minus_bold_volumes"] = r["vmrk_tr_count"] - r["bold_n_volumes"]
            if r.get("bold_n_volumes") is not None and r.get("eeg_events_tr_n") is not None:
                r["events_tr_minus_bold_volumes"] = r["eeg_events_tr_n"] - r["bold_n_volumes"]
            if r.get("bold_n_volumes") is not None and r.get("report_fmri_volumes") is not None:
                r["report_fmri_volumes_minus_bold_n"] = r["report_fmri_volumes"] - r["bold_n_volumes"]
    summary = {
        "schema": "r9b-ds007216-metadata-run-audit-v1",
        "stage": "ICME-R9B", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "release": {"tag": "1.2.0", "commit": "b39a218f49dc980913abcb28a841987014b07832", "license": "CC0"},
        "input_summary": {"clean_objects": len(objs), "total_bytes": sum(o["size"] for o in objs),
                          "raw_eeg_runs": len(raw_bases), "bold_runs": len(bold_bases),
                          "es_raw_runs": sum(1 for r in raw_bases.values() if r["task"] == "ExperienceSampling"),
                          "es_bold_runs": sum(1 for r in bold_bases.values() if r["task"] == "ExperienceSampling"),
                          "gradcpt_raw_runs": sum(1 for r in raw_bases.values() if r["task"] == "GradCPT"),
                          "gradcpt_bold_runs": sum(1 for r in bold_bases.values() if r["task"] == "GradCPT")},
        "subjects_n": len(subjects), "sessions_n": len(sessions),
        "channel_layout": {"n_files": len(channels_info), "n_unique_layouts": len(layouts), "layout": list(layout),
                           "standard19_exact_present": std19_exact, "standard19_indices": std19_indexes,
                           "types": sorted(set(x["types"][i] for x in channels_info.values() for i in range(len(x["names"])))),
                           "units": sorted(set(u for x in channels_info.values() for u in x["units"]))},
        "anomalies": {
            "bold_only_runs": [pub_code[b] for b in sorted(set(bold_bases) - set(raw_bases))],
            "raw_only_runs": [pub_code[b] for b in sorted(set(raw_bases) - set(bold_bases))],
            "zero_vmrk_tr_runs": [r["public_run_code"] for r in records.values() if r.get("raw_eeg_present") and r.get("vmrk_tr_count") == 0],
            "missing_report_runs_n": sum(1 for r in records.values() if r.get("report_missing")),
            "missing_report_sessions_n": len(set(s for s in sessions if not (MRELEASE / "derivatives" / s / "eeg/eeg_preproc_report.csv").exists())),
            "special_derivative_event_run_codes": [r["public_run_code"] for r in records.values() if any("events" in k for k in r.get("derivative_files", {}))],
            "t1w_sessions_available": sum(1 for r in records.values() if r.get("t1w_session_available")),
            "t1w_sessions_missing": len(sessions) - sum(1 for s in sessions if (MRELEASE / "derivatives" / s).exists() and False),
            "fmap_phasediff_sessions_available": len(set(f"{r.get('session_alias_private')}" for r in records.values() if r.get("fmap_phasediff_available"))),
        },
        "distributions": {
            "raw_vmrk_tr_minus_bold_volumes": dict(collections.Counter(str(r.get("vmrk_tr_minus_bold_volumes")) for r in records.values() if r.get("raw_eeg_present") and r.get("bold_present"))),
            "events_tr_minus_bold_volumes": dict(collections.Counter(str(r.get("events_tr_minus_bold_volumes")) for r in records.values() if r.get("raw_eeg_present") and r.get("bold_present"))),
            "report_marker_minus_volume": dict(collections.Counter(str(r.get("report_marker_minus_volume")) for r in records.values() if "report_marker_minus_volume" in r)),
            "report_fmri_volumes_minus_bold_n": dict(collections.Counter(str(r.get("report_fmri_volumes_minus_bold_n")) for r in records.values() if "report_fmri_volumes_minus_bold_n" in r)),
            "bold_n_volumes_range": [min(r["bold_n_volumes"] for r in records.values() if "bold_n_volumes" in r), max(r["bold_n_volumes"] for r in records.values() if "bold_n_volumes" in r)],
            "eeg_recording_duration_range": [min(r["eeg_recording_duration_s"] for r in records.values() if r.get("eeg_recording_duration_s")), max(r["eeg_recording_duration_s"] for r in records.values() if r.get("eeg_recording_duration_s"))],
        },
        "run_records_public": records,  # private detail file only; public summary written separately later
    }
    # Canonicalize numpy types / keys
    def clean(o):
        if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [clean(x) for x in o]
        return o
    (PRIV / "outputs/R9B_DS007216_RUN_AUDIT_PRIVATE.json").write_text(json.dumps(clean(summary), indent=1, sort_keys=True) + "\n")
    (PRIV / "outputs/R9B_DS007216_PUBLIC_RUN_CODE_MAP_PRIVATE.json").write_text(json.dumps({pub_code[b]: b for b in all_bases}, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"input": summary["input_summary"], "channels": {k: v for k, v in summary["channel_layout"].items() if k != "layout"},
                      "anomalies": summary["anomalies"], "distributions": summary["distributions"],
                      "runtime_wall_seconds": time.time() - t0}, indent=1))


if __name__ == "__main__":
    main()
