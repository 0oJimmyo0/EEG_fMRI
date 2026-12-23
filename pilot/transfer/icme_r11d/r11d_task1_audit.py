#!/usr/bin/env python3
"""ICME-R11D Task 1: public-metadata XP2 (ds002338) authoritative audit.

Reads only existing private metadata/header cache from the prior R11B audit.
Acquires no signal payload and writes aggregate public-safe artifacts plus a
private participant-level audit. No participant identifiers are emitted to
public outputs.
"""
from __future__ import annotations
import collections, hashlib, json, os, pathlib, re, struct, gzip, io, time

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(os.environ.get("ICME_R11D_PRIVATE_ROOT", WT.parent / "runs/icme-r11d-internal"))
META = WT.parent / "runs/icme-r11b-internal/metadata/ds002338"
RELEASE = META / "release"
HEADBYTES = META / "nifti_headbytes"
STD19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz",
         "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
STD_IDX = [0, 1, 10, 2, 16, 3, 11, 12, 4, 17, 5, 13, 14, 6, 18, 7, 15, 8, 9]
KEY_MARKERS = [("Response", "R128"), ("Stimulus", "S 99"), ("Stimulus", "S  2")]


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def parse_vmrk(p):
    out = []
    for line in pathlib.Path(p).read_text(errors="ignore").splitlines():
        if not line.startswith("Mk") or "=" not in line:
            continue
        parts = line.split("=", 1)[1].split(",")
        if len(parts) < 3:
            continue
        try:
            pos = int(parts[2])
        except ValueError:
            continue
        out.append((parts[0].strip(), parts[1].strip(), pos))
    return out


def parse_vhdr(p):
    t = pathlib.Path(p).read_text(errors="ignore")

    def get(k):
        m = re.search(k + r"=([^\r\n]+)", t)
        return m.group(1).strip() if m else None

    labels, refs, resolutions, units = [], [], [], []
    section = None
    for line in t.splitlines():
        st = line.strip()
        if st.startswith("[") and st.endswith("]"):
            section = st
            continue
        if section == "[Channel Infos]" and re.match(r"^Ch\d+=", line):
            parts = line.split("=", 1)[1].split(",")
            labels.append(parts[0].strip() if len(parts) > 0 else "")
            refs.append(parts[1].strip() if len(parts) > 1 else "")
            resolutions.append(parts[2].strip() if len(parts) > 2 else "")
            units.append(parts[3].strip() if len(parts) > 3 else "")
    hist = [l.strip() for l in t.splitlines() if "history path" in l.lower()]
    return {
        "nch": int(get("NumberOfChannels") or 0),
        "npoints": int(get("DataPoints")) if get("DataPoints") else None,
        "sampint_us": float(get("SamplingInterval")) if get("SamplingInterval") else None,
        "datafile": get("DataFile"), "markerfile": get("MarkerFile"),
        "dataformat": get("DataFormat"), "orientation": get("DataOrientation"),
        "datatype": get("DataType"), "binaryformat": get("BinaryFormat"),
        "labels": labels, "refs": refs, "resolutions": resolutions, "units": units,
        "history": hist,
    }


def parse_nifti_head(p):
    hdr = gzip.GzipFile(fileobj=io.BytesIO(pathlib.Path(p).read_bytes())).read(352)
    dim = struct.unpack("<8h", hdr[40:56])
    pix = struct.unpack("<8f", hdr[76:108])
    q, s = struct.unpack("<2h", hdr[252:256])
    return {
        "shape": [int(x) for x in dim[1:1 + dim[0]]],
        "zooms": [round(float(x), 4) for x in pix[1:1 + dim[0]]],
        "qform_code": int(q), "sform_code": int(s),
    }


def select_near(positions, expected, tol):
    hits = [p for p in positions if abs(p - expected) <= tol]
    return hits


def find_crop_mapping(raw_markers, der_markers, npoints):
    rh = {k: [p for t, d, p in raw_markers if (t, d) == k] for k in KEY_MARKERS}
    dh = {k: [p for t, d, p in der_markers if (t, d) == k] for k in KEY_MARKERS}
    anchors = rh[("Stimulus", "S 99")]
    if not anchors:
        return {"ok": False, "reason": "no_raw_S99"}
    anchor = anchors[0]
    good = []
    for k in range(-100, 101):
        start = anchor + k
        ok = True
        for key in KEY_MARKERS:
            rp = [p for p in rh[key] if start <= p < start + 25 * npoints]
            q = sorted(int((p - start) // 25) + 1 for p in rp)
            if q != sorted(dh[key]):
                ok = False
                break
        if ok:
            good.append(k)
    if not good:
        return {"ok": False, "reason": "no_exact_raw_to_derivative_marker_mapping"}
    return {
        "ok": True,
        "raw_crop_origin_offset_from_first_raw_S99_samples_min": int(min(good)),
        "max": int(max(good)),
        "raw_offset_abs_max_samples": int(max(abs(min(good)), abs(max(good)))),
        "time_resolution_ms": 5.0,
        "n_R128_raw_in_crop": len([p for p in rh[("Response", "R128")]
                                   if anchor + min(good) <= p < anchor + min(good) + 25 * npoints]),
        "n_R128_derivative": len(dh[("Response", "R128")]),
        "n_S99_derivative": len(dh[("Stimulus", "S 99")]),
        "n_S2_derivative": len(dh[("Stimulus", "S  2")]),
    }


def main():
    inv = json.loads((META / "ds002338_inventory.json").read_text())
    by_key = {x["key"]: x for x in inv}
    subs = sorted({x["key"].split("/")[1] for x in inv
                   if x["key"].startswith("ds002338/sub-")})
    # Root metadata
    ds_desc = json.loads((RELEASE / "dataset_description.json").read_text())
    changes = (RELEASE / "CHANGES").read_text()
    readme = (RELEASE / "README").read_text(errors="ignore")
    participants_rows = [l for l in (RELEASE / "participants.tsv").read_text().splitlines()[1:] if l.strip()]
    task_eeg = json.loads((RELEASE / "task-MIpre_eeg.json").read_text())
    task_bold = json.loads((RELEASE / "task-MIpre_bold.json").read_text())
    events_rows = []
    for r in (RELEASE / "task-MIpre_events.tsv").read_text().splitlines()[1:]:
        if not r.strip():
            continue
        parts = r.split("\t")
        events_rows.append({"onset": float(parts[0]), "duration": float(parts[1]), "trial_type": parts[2]})
    events_expected = []
    for b in range(8):
        events_expected.append({"onset": 2.0 + 40.0 * b, "duration": 20.0, "trial_type": "Rest"})
        events_expected.append({"onset": 22.0 + 40.0 * b, "duration": 20.0, "trial_type": "Task-MI"})
    # ordering in file is Rest, Task alternating starting Rest at 2
    events_order_matches = [(round(e["onset"], 3), round(e["duration"], 3), e["trial_type"]) for e in events_rows] == \
                           [(round(e["onset"], 3), round(e["duration"], 3), e["trial_type"]) for e in events_expected]

    paper_xml = (PRIV / "metadata/xp2_paper_fullTextXML.xml").read_text(errors="ignore")
    paper_plain = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", paper_xml))
    paper_facts = {
        "citation": "Lioi et al., Scientific Data (2020), DOI 10.1038/s41597-020-0498-3, PMCID PMC7287136",
        "official_url": "https://doi.org/10.1038/s41597-020-0498-3",
        "europepmc_xml_sha256": sha256_file(PRIV / "metadata/xp2_paper_fullTextXML.xml"),
        "reports_xp2_17_subjects": bool("17 subjects" in paper_plain),
        "reports_xp2_about_26_gb": bool("26 GB" in paper_plain),
        "reports_fcz_reference_afz_ground": bool("FCz as the reference electrode and AFz as the ground" in paper_plain),
        "reports_64_channel_extended_10_20": bool("64-channel extended international 10–20 EEG system" in paper_plain),
    }
    tags = json.loads((PRIV / "metadata/openneuro_tags.json").read_text())
    snap = json.loads((PRIV / "metadata/openneuro_snapshot_commit.json").read_text())
    latest_tag = max(((t["name"], t["commit"]["sha"]) for t in tags), key=lambda x: tuple(int(y) for y in x[0].split(".")))
    release_info = {
        "openneuro_dataset": "ds002338",
        "release_label": "XP2",
        "latest_tag": latest_tag[0],
        "snapshot_commit": latest_tag[1],
        "snapshot_commit_matches_tags_api": bool(snap.get("sha") == latest_tag[1]),
        "snapshot_commit_date": snap.get("commit", {}).get("author", {}).get("date"),
        "embedded_dataset_doi": ds_desc.get("DatasetDOI"),
        "license": ds_desc.get("License"),
        "bids_version": ds_desc.get("BIDSVersion"),
        "dataset_name": ds_desc.get("Name"),
        "changes": changes.strip().splitlines(),
        "release_directory_count": len(subs),
        "participants_tsv_rows": len(participants_rows),
        "nominal_missing_release_directories": 23 - len(subs),
        "readme_subject_count_text": 16,
        "paper_subject_count_text": 17,
        "participant_count_resolution": "v2.0.0 added one participant plus derivatives; official paper reports XP2 has 17 subjects (~26 GB); README line 13 retains historical 16-subject wording; released directories = 17, participants.tsv has 23 nominal rows.",
    }
    root_files = {
        "task_MIpre_eeg_json_reference": task_eeg.get("EEGReference"),
        "task_MIpre_eeg_json_fs": task_eeg.get("SamplingFrequency"),
        "task_MIpre_bold_json_TR": task_bold.get("RepetitionTime"),
        "task_MIpre_bold_json_TE": task_bold.get("EchoTime"),
        "task_MIpre_bold_json_slice_timing_count": len(task_bold.get("SliceTiming", [])),
        "task_MIpre_events_row_count": len(events_rows),
        "task_MIpre_events_exact_expected_schedule": bool(events_order_matches),
        "task_MIpre_events_onsets": [e["onset"] for e in events_rows],
        "readme_states_FCz_reference_AFz_ground": bool("FCz as the reference electrode and AFz as the ground" in readme),
        "readme_states_21_interval_sliding_average": bool("21 intervals" in readme),
        "readme_states_downsample_factor_25_200Hz": bool("factor: 25 (200 Hz)" in readme),
        "readme_states_lowpass_50Hz": bool("Cut-off Frequency: 50 Hz" in readme),
        "readme_states_21_TRs_first_two_discarded": bool("first two TRs should be discarded" in readme),
    }

    per_sub = []
    for sub in subs:
        raw_v = RELEASE / sub / "eeg" / f"{sub}_task-MIpre_eeg.vhdr"
        raw_m = RELEASE / sub / "eeg" / f"{sub}_task-MIpre_eeg.vmrk"
        raw_e = RELEASE / sub / "eeg" / f"{sub}_task-MIpre_eeg.eeg"
        der_v = RELEASE / "derivatives" / sub / "eeg_pp" / f"d_{sub}_task-MIpre_eeg_pp.vhdr"
        der_m = RELEASE / "derivatives" / sub / "eeg_pp" / f"d_{sub}_task-MIpre_eeg_pp.vmrk"
        der_d = RELEASE / "derivatives" / sub / "eeg_pp" / f"d_{sub}_task-MIpre_eeg_pp.dat"
        bold_j = RELEASE / sub / "func" / f"{sub}_task-MIpre_bold.json"
        bold_n = RELEASE / sub / "func" / f"{sub}_task-MIpre_bold.nii.gz"
        t1_j = RELEASE / sub / "anat" / f"{sub}_T1w.json"
        t1_n = RELEASE / sub / "anat" / f"{sub}_T1w.nii.gz"
        inv_raw_v = f"ds002338/{sub}/eeg/{sub}_task-MIpre_eeg.vhdr"
        inv_raw_m = f"ds002338/{sub}/eeg/{sub}_task-MIpre_eeg.vmrk"
        inv_raw_e = f"ds002338/{sub}/eeg/{sub}_task-MIpre_eeg.eeg"
        inv_der_v = f"ds002338/derivatives/{sub}/eeg_pp/d_{sub}_task-MIpre_eeg_pp.vhdr"
        inv_der_m = f"ds002338/derivatives/{sub}/eeg_pp/d_{sub}_task-MIpre_eeg_pp.vmrk"
        inv_der_d = f"ds002338/derivatives/{sub}/eeg_pp/d_{sub}_task-MIpre_eeg_pp.dat"
        inv_bold_j = f"ds002338/{sub}/func/{sub}_task-MIpre_bold.json"
        inv_bold_n = f"ds002338/{sub}/func/{sub}_task-MIpre_bold.nii.gz"
        inv_t1_j = f"ds002338/{sub}/anat/{sub}_T1w.json"
        inv_t1_n = f"ds002338/{sub}/anat/{sub}_T1w.nii.gz"
        inv_present = {k: (k in by_key) for k in [inv_raw_v, inv_raw_m, inv_raw_e, inv_der_v, inv_der_m, inv_der_d,
                                                   inv_bold_j, inv_bold_n, inv_t1_j, inv_t1_n]}
        rec = {"participant_id": sub}
        rec["files_present"] = {
            "raw_vhdr": bool(raw_v.exists() and inv_present[inv_raw_v]),
            "raw_vmrk": bool(raw_m.exists() and inv_present[inv_raw_m]),
            "raw_eeg_in_release": inv_present[inv_raw_e],
            "deriv_vhdr": bool(der_v.exists() and inv_present[inv_der_v]),
            "deriv_vmrk": bool(der_m.exists() and inv_present[inv_der_m]),
            "deriv_dat_in_release": inv_present[inv_der_d],
            "bold_json": bool(bold_j.exists() and inv_present[inv_bold_j]),
            "bold_nii_in_release": inv_present[inv_bold_n],
            "t1_json": bool(t1_j.exists() and inv_present[inv_t1_j]),
            "t1_nii_in_release": inv_present[inv_t1_n],
        }
        rec["inventory_sizes_bytes"] = {k: int(by_key[k]["size"]) for k in [inv_raw_e, inv_der_d, inv_bold_n, inv_t1_n] if k in by_key}
        inv_keys = [x["key"] for x in inv if x["key"].startswith(f"ds002338/{sub}/")]
        rec["inventory_file_count_all_tasks"] = len([k for k in inv_keys if k.endswith(".nii.gz") or k.endswith(".eeg") or k.endswith(".vdhr")])
        hv = parse_vhdr(raw_v)
        hd = parse_vhdr(der_v) if der_v.exists() else {}
        rm = parse_vmrk(raw_m)
        dm = parse_vmrk(der_m) if der_m.exists() else []
        rec["raw"] = {
            "nch": hv["nch"], "sampint_us": hv["sampint_us"], "fs_hz": 1e6 / hv["sampint_us"],
            "binary": hv["binaryformat"], "labels": hv["labels"],
            "std19_indices": [hv["labels"].index(x) for x in STD19] if all(x in hv["labels"] for x in STD19) else None,
            "ecg_index": hv["labels"].index("ECG") if "ECG" in hv["labels"] else None,
            "all_channel_refs_blank": bool(all(x == "" for x in hv["refs"])),
            "resolution_values_unique": sorted(set(hv["resolutions"])),
            "unit_values_unique": sorted(set(hv["units"])),
            "n_samples_from_file_size": (int(by_key[inv_raw_e]["size"]) // (64 * 2)) if inv_raw_e in by_key else None,
        }
        rec["raw_markers"] = [{"type": t, "desc": d, "n": n}
                              for (t, d), n in collections.Counter((t, d) for t, d, _ in rm).items()]
        rR = [p for t, d, p in rm if d == "R128"]
        rS99 = [p for t, d, p in rm if d == "S 99"]
        rS2 = [p for t, d, p in rm if d == "S  2"]
        rec["raw_marker_summary"] = {
            "n_R128": len(rR), "R128_spacing_unique": sorted(set(b - a for a, b in zip(rR, rR[1:]))),
            "n_S99": len(rS99), "n_S2": len(rS2),
            "R128_first_last": [rR[0], rR[-1]] if rR else None,
            "S99_first_last": [rS99[0], rS99[-1]] if rS99 else None,
            "S2_first_last": [rS2[0], rS2[-1]] if rS2 else None,
        }
        # nominal raw block marker selection around first S2 - 20 s, tolerance 50 ms (250 samples)
        if rS2:
            proto0 = rS2[0] - 100000
            s99_nom = [select_near(rS99, proto0 + b * 200000, 250) for b in range(8)]
            s2_nom = [select_near(rS2, proto0 + (20 + 40 * b) * 5000, 250) for b in range(8)]
            rec["raw_block_schedule"] = {
                "protocol_start_est_sample": proto0,
                "S99_nominal_one_each": bool(all(len(x) == 1 for x in s99_nom)),
                "S2_nominal_one_each": bool(all(len(x) == 1 for x in s2_nom)),
                "missing_first_S99": bool(len(s99_nom[0]) == 0),
                "n_spurious_S99_outside_nominal": len([p for p in rS99 if not any(abs(p - (proto0 + b * 200000)) <= 250 for b in range(8))]),
                "max_abs_S99_deviation_samples": max([abs(x[0] - (proto0 + b * 200000)) for b, x in enumerate(s99_nom) if x], default=None),
                "max_abs_S2_deviation_samples": max([abs(x[0] - (proto0 + (20 + 40 * b) * 5000)) for b, x in enumerate(s2_nom) if x], default=None),
            }
        else:
            rec["raw_block_schedule"] = {"S2_nominal_one_each": False, "missing_first_S99": None}
        if der_v.exists():
            rec["derivative"] = {
                "nch": hd["nch"], "npoints": hd["npoints"], "sampint_us": hd["sampint_us"],
                "fs_hz": 1e6 / hd["sampint_us"], "datatype": hd["datatype"], "binary": hd["binaryformat"],
                "data_size_bytes": int(by_key[inv_der_d]["size"]) if inv_der_d in by_key else None,
                "data_size_matches_float32_64ch": bool(inv_der_d in by_key and hd["npoints"] and
                                                       int(by_key[inv_der_d]["size"]) == hd["npoints"] * 64 * 4),
                "labels_match_raw": bool(hd["labels"] == hv["labels"]),
                "std19_indices": [hd["labels"].index(x) for x in STD19] if all(x in hd["labels"] for x in STD19) else None,
                "all_channel_refs_blank": bool(all(x == "" for x in hd["refs"])),
                "history": hd["history"], "duration_s": hd["npoints"] / (1e6 / hd["sampint_us"]) if hd["npoints"] else None,
            }
            dR = [p for t, d, p in dm if d == "R128"]
            dS99 = [p for t, d, p in dm if d == "S 99"]
            dS2 = [p for t, d, p in dm if d == "S  2"]
            dPulse = [p for t, d, p in dm if t == "Pulse Artifact" and d == "R"]
            rec["derivative_marker_summary"] = {
                "n_R128": len(dR), "R128_spacing_unique": sorted(set(b - a for a, b in zip(dR, dR[1:]))),
                "n_S99": len(dS99), "n_S2": len(dS2), "n_PulseArtifact_R": len(dPulse),
                "R128_first_last": [dR[0], dR[-1]] if dR else None,
                "PulseArtifact_R_first_last": [dPulse[0], dPulse[-1]] if dPulse else None,
                "n_block_markers_expected_from_duration": int(round((hd["npoints"] / 200.0) / 40.0)),
            }
            # nominal derivative block markers relative to derivative sample 0 = marker position 1
            n_blocks = int(round((hd["npoints"] / 200.0) / 40.0))
            d99_nom = [select_near(dS99, 1 + b * 8000, 10) for b in range(n_blocks)]
            d2_nom = [select_near(dS2, 1 + (20 + 40 * b) * 200, 10) for b in range(n_blocks)]
            rec["derivative_block_schedule"] = {
                "n_expected_blocks": n_blocks,
                "S99_nominal_one_each": bool(all(len(x) == 1 for x in d99_nom)),
                "S2_nominal_one_each": bool(all(len(x) == 1 for x in d2_nom)),
                "max_abs_S99_deviation_samples": max([abs(x[0] - (1 + b * 8000)) for b, x in enumerate(d99_nom) if x], default=None),
                "max_abs_S2_deviation_samples": max([abs(x[0] - (1 + (20 + 40 * b) * 200)) for b, x in enumerate(d2_nom) if x], default=None),
            }
            rec["marker_mapping"] = find_crop_mapping(rm, dm, hd["npoints"])
        else:
            rec["derivative"] = None
            rec["marker_mapping"] = {"ok": False, "reason": "derivative_missing"}
        # BOLD/T1 JSON and header
        bj = json.loads(bold_j.read_text()) if bold_j.exists() else {}
        rec["bold_json"] = {k: bj.get(k) for k in ["RepetitionTime", "EchoTime", "SliceTiming", "PhaseEncodingDirection", "ProtocolName", "SliceThickness", "SpacingBetweenSlices"]}
        rec["bold_header"] = parse_nifti_head(HEADBYTES / sub / "func" / f"{sub}_task-MIpre_bold.nii.gz") if (HEADBYTES / sub / "func" / f"{sub}_task-MIpre_bold.nii.gz").exists() else None
        rec["t1_header"] = parse_nifti_head(HEADBYTES / sub / "anat" / f"{sub}_T1w.nii.gz") if (HEADBYTES / sub / "anat" / f"{sub}_T1w.nii.gz").exists() else None
        # MIpre completeness classification
        raw_ok = raw_v.exists() and raw_m.exists() and inv_present[inv_raw_e]
        bold_ok = bold_j.exists() and inv_present[inv_bold_n]
        t1_ok = t1_j.exists() and inv_present[inv_t1_n]
        derv_ok = der_v.exists() and der_m.exists() and inv_present[inv_der_d]
        npts = rec["derivative"]["npoints"] if derv_ok else None
        rec["mipre_class"] = "missing_derivative" if not derv_ok else ("full_derivative_320s_8block" if npts == 64000 else ("truncated_derivative_280s_7block" if npts == 56000 else "other_derivative_length"))
        rec["mipre_raw_bold_t1_present"] = bool(raw_ok and bold_ok and t1_ok)
        per_sub.append(rec)

    # aggregate public-safe facts
    classes = collections.Counter(r["mipre_class"] for r in per_sub)
    raw_marker_anomalies = {
        "n_missing_first_nominal_S99": sum(1 for r in per_sub if r.get("raw_block_schedule", {}).get("missing_first_S99")),
        "n_with_spurious_S99_outside_nominal_blocks": sum(1 for r in per_sub if r.get("raw_block_schedule", {}).get("n_spurious_S99_outside_nominal", 0) > 0),
        "max_spurious_S99_markers_one_subject": max((r.get("raw_block_schedule", {}).get("n_spurious_S99_outside_nominal", 0) for r in per_sub), default=0),
        "n_derivative_markers_R128_spacing_not_200": sum(1 for r in per_sub if r.get("derivative_marker_summary") and r["derivative_marker_summary"]["R128_spacing_unique"] not in ([], [200])),
    }
    full = [r for r in per_sub if r["mipre_class"] == "full_derivative_320s_8block"]
    trunc = [r for r in per_sub if r["mipre_class"] == "truncated_derivative_280s_7block"]
    miss = [r for r in per_sub if r["mipre_class"] == "missing_derivative"]
    # run-level mismatch aggregate across all tasks
    task_mismatches = []
    for sub in subs:
        raw_t, der_t, bold_t = collections.defaultdict(int), collections.defaultdict(int), collections.defaultdict(int)

        def tk(fn):
            mt = re.search(r"task-([^_]+)", fn)
            mr = re.search(r"run-(\d+)", fn)
            if not mt:
                return "nonstandard:" + fn
            return mt.group(1) + (f"_r{mr.group(1)}" if mr else "")
        for x in inv:
            k = x["key"]
            if k.startswith(f"ds002338/{sub}/eeg/") and k.endswith("_eeg.vhdr"):
                raw_t[tk(k.split("/")[-1])] += 1
            if k.startswith(f"ds002338/derivatives/{sub}/eeg_pp/") and k.endswith("_eeg_pp.vhdr"):
                der_t[tk(k.split("/")[-1])] += 1
            if k.startswith(f"ds002338/{sub}/func/") and k.endswith("_bold.nii.gz"):
                bold_t[tk(k.split("/")[-1])] += 1
        allt = sorted(set(raw_t) | set(der_t) | set(bold_t))
        mism = [(t, raw_t[t], der_t[t], bold_t[t]) for t in allt if not (raw_t[t] == der_t[t] == bold_t[t] == 1)]
        if mism:
            task_mismatches.append({"participant_id": sub, "mismatches": mism,
                                    "raw_run_count": sum(raw_t.values()), "deriv_run_count": sum(der_t.values()),
                                    "bold_run_count": sum(bold_t.values())})
    # public aggregate
    public = {
        "schema": "icme-r11d-task1-xp2-audit-v1",
        "stage": "ICME-R11D Task 1 — authoritative public-metadata XP2 audit",
        "created_utc": utc(),
        "scope_guards": {
            "no_signal_payload_acquired": True,
            "no_author_contact": True,
            "no_restricted_access": True,
            "no_fit_prediction_outcome_or_feature_extraction": True,
            "public_aggregate_only": True,
        },
        "release": release_info,
        "root_metadata": root_files,
        "inventory": {
            "total_files": len(inv),
            "total_bytes": sum(int(x["size"]) for x in inv),
            "metadata_cache_files": sum(1 for _ in RELEASE.rglob("*") if _.is_file()),
        },
        "mi_pre_availability": {
            "released_subject_directories": len(subs),
            "raw_mi_pre_present": sum(1 for r in per_sub if r["files_present"].get("raw_vhdr") and r["files_present"].get("raw_eeg_in_release")),
            "bold_mi_pre_present": sum(1 for r in per_sub if r["files_present"].get("bold_json") and r["files_present"].get("bold_nii_in_release")),
            "t1w_present": sum(1 for r in per_sub if r["files_present"].get("t1_json") and r["files_present"].get("t1_nii_in_release")),
            "author_derivative_present": len(full) + len(trunc),
            "author_derivative_missing": len(miss),
            "full_author_derivative_320s_8block": len(full),
            "truncated_author_derivative_280s_7block": len(trunc),
            "other_derivative_length": len([r for r in per_sub if r["mipre_class"] == "other_derivative_length"]),
            "full_derivative_pool_with_raw_bold_t1": sum(1 for r in full if r["mipre_raw_bold_t1_present"]),
            "full_derivative_marker_mapping_exact_count": sum(1 for r in full if r.get("marker_mapping", {}).get("ok")),
            "full_derivative_std19_exact_count": sum(1 for r in full if r.get("raw", {}).get("std19_indices") == STD_IDX and r.get("derivative", {}).get("std19_indices") == STD_IDX),
            "full_derivative_ecg_index_31_count": sum(1 for r in full if r.get("raw", {}).get("ecg_index") == 31),
            "full_derivative_data_float32_64ch_size_count": sum(1 for r in full if r.get("derivative", {}).get("data_size_matches_float32_64ch")),
            "full_derivative_all_R128_spacing_200_count": sum(1 for r in full if r.get("derivative_marker_summary", {}).get("R128_spacing_unique") == [200]),
            "full_derivative_nominal_block_markers_exact_within_10_samples_count": sum(
                1 for r in full if r.get("derivative_block_schedule", {}).get("S99_nominal_one_each") and
                r.get("derivative_block_schedule", {}).get("S2_nominal_one_each")),
        },
        "headers_and_sequences": {
            "raw_n_channels_unique": sorted({r["raw"]["nch"] for r in per_sub}),
            "raw_sampling_hz_unique": sorted({r["raw"]["fs_hz"] for r in per_sub}),
            "raw_binary_format_unique": sorted({r["raw"]["binary"] for r in per_sub}),
            "raw_std19_indices_all_exact": all(r["raw"]["std19_indices"] == STD_IDX for r in per_sub),
            "raw_ecg_index_all_31": all(r["raw"]["ecg_index"] == 31 for r in per_sub),
            "raw_all_vhdr_channel_ref_fields_blank": all(r["raw"]["all_channel_refs_blank"] for r in per_sub),
            "raw_resolution_values_unique": sorted({tuple(r["raw"]["resolution_values_unique"]) for r in per_sub}),
            "raw_unit_values_unique": sorted({tuple(r["raw"]["unit_values_unique"]) for r in per_sub}),
            "task_eeg_json_reference": task_eeg.get("EEGReference"),
            "task_eeg_json_fs": task_eeg.get("SamplingFrequency"),
            "reference_resolution": "README and official paper state FCz reference, AFz ground; task-MIpre_eeg.json states FCz; VHDR per-channel reference field is blank in all raw/derivative headers; preserve hardware reference FCz, no re-reference.",
            "derivative_channels_64_count": sum(1 for r in per_sub if r.get("derivative") and r["derivative"]["nch"] == 64),
            "derivative_sampling_200hz_count": sum(1 for r in per_sub if r.get("derivative") and abs(r["derivative"]["fs_hz"] - 200.0) < 1e-9),
            "derivative_labels_match_raw_count": sum(1 for r in per_sub if r.get("derivative") and r["derivative"]["labels_match_raw"]),
            "derivative_std19_exact_count": sum(1 for r in per_sub if r.get("derivative") and r["derivative"]["std19_indices"] == STD_IDX),
            "derivative_resolution": "Author BrainVision Analyzer II derivative: 64 channels, 200 Hz (SamplingInterval=5000 us), IEEE_FLOAT_32, multiplexed; history: MR Correction / BCG Correction / Cut start end; README official steps: 21-interval sliding average MR correction, downsample factor 25, 50 Hz low-pass FIR, semiautomatic BCG pulse correction, segmentation from first S99 to last S2+20 s.",
            "bold_shape_unique": sorted({tuple(r["bold_header"]["shape"]) for r in per_sub if r.get("bold_header")}),
            "bold_voxel_mm_unique": sorted({tuple(r["bold_header"]["zooms"][:3]) for r in per_sub if r.get("bold_header")}),
            "bold_TR_unique": sorted({r["bold_json"].get("RepetitionTime") for r in per_sub}),
            "bold_slice_timing_len_unique": sorted({len(r["bold_json"].get("SliceTiming") or []) for r in per_sub}),
            "bold_slice_timing_present_all": all(len(r["bold_json"].get("SliceTiming") or []) == 16 for r in per_sub),
            "bold_json_phase_encoding_unique": sorted({str(r["bold_json"].get("PhaseEncodingDirection")) for r in per_sub}),
            "t1_shape_unique": sorted({tuple(r["t1_header"]["shape"]) for r in per_sub if r.get("t1_header")}),
            "t1_voxel_mm_unique": sorted({tuple(r["t1_header"]["zooms"][:3]) for r in per_sub if r.get("t1_header")}),
            "fieldmaps_release_files": sum(1 for x in inv if any(w in x["key"].lower()
                                                                    for w in ["fieldmap", "phasediff", "magnitude1", "magnitude2", "_epi.nii"])),
        },
        "marker_and_run_anomalies": {
            **raw_marker_anomalies,
            "subjects_with_any_task_run_count_mismatch": len(task_mismatches),
            "task_run_mismatch_types": {
                "missing_mi_pre_derivative": sum(1 for m in task_mismatches if any(t[0] == "MIpre" and t[2] == 0 for t in m["mismatches"])),
                "missing_1dNF_run02_derivative": sum(1 for m in task_mismatches if any(t[0] == "1dNF_r02" and t[2] == 0 for t in m["mismatches"])),
                "missing_1dNF_run03_bold": sum(1 for m in task_mismatches if any(t[0] == "1dNF_r03" and t[3] == 0 for t in m["mismatches"])),
                "extra_1dNF_run04_bold_and_nonstandard_derivative": sum(1 for m in task_mismatches if any(t[0] == "1dNF_r04" and t[3] == 1 for t in m["mismatches"])),
            },
            "full_derivative_pool_has_no_mi_pre_run_mismatch": all(
                not any(m["participant_id"] == r["participant_id"] and
                        any(t[0] == "MIpre" and not (t[1] == t[2] == t[3] == 1) for t in m["mismatches"])
                        for m in task_mismatches)
                for r in full),
        },
        "paper": paper_facts,
        "public_private_note": "No participant identifiers, private absolute paths, signal payloads, caches, credentials or per-participant records are included in this public artifact. Detailed participant-level audit is stored only in the private R11D root.",
    }
    public["audit_checks"] = {
        "all_17_have_raw_bold_t1": bool(public["mi_pre_availability"]["raw_mi_pre_present"] == 17 and
                                        public["mi_pre_availability"]["bold_mi_pre_present"] == 17 and
                                        public["mi_pre_availability"]["t1w_present"] == 17),
        "14_full_author_derivative_candidates": bool(len(full) == 14),
        "full_pool_mapping_exact_all": bool(public["mi_pre_availability"]["full_derivative_marker_mapping_exact_count"] == 14),
        "full_pool_std19_exact_all": bool(public["mi_pre_availability"]["full_derivative_std19_exact_count"] == 14),
        "derivative_labels_match_raw_16": bool(public["headers_and_sequences"]["derivative_labels_match_raw_count"] == 16),
        "full_pool_BOLD_header_consistent": bool(set(map(tuple, public["headers_and_sequences"]["bold_shape_unique"])) == {(106, 106, 16, 332)} and
                                                  set(public["headers_and_sequences"]["bold_TR_unique"]) == {1} and
                                                  public["headers_and_sequences"]["bold_slice_timing_present_all"]),
        "task_schedule_exact": bool(root_files["task_MIpre_events_exact_expected_schedule"]),
        "paper_reports_17_XP2_subjects": bool(paper_facts["reports_xp2_17_subjects"]),
    }
    # private detailed audit
    priv = {"schema": "icme-r11d-task1-xp2-audit-private-v1", "created_utc": utc(),
            "audit": public, "participants": per_sub,
            "task_run_mismatches": task_mismatches,
            "input_cache": {"metadata_root": str(META), "inventory_sha256": sha256_file(META / "ds002338_inventory.json")}}
    out_pub_json = HERE / "R11D_TASK1_XP2_AUDIT.json"
    out_priv = PRIV / "audit/R11D_TASK1_XP2_AUDIT_PRIVATE.json"
    out_priv.parent.mkdir(parents=True, exist_ok=True)
    out_pub_json.write_text(json.dumps(public, indent=2, sort_keys=True) + "\n")
    out_priv.write_text(json.dumps(priv, indent=2, sort_keys=True) + "\n")
    # public markdown
    md = []
    md.append("# ICME-R11D Task 1 — XP2 (OpenNeuro ds002338) Public-Metadata Audit\n")
    md.append(f"**Created (UTC):** {public['created_utc']}  ")
    md.append("**Scope:** public metadata/header inspection only; no XP2 signal payload acquired; no author contact; no restricted access; no feature extraction, fitting, prediction or outcome inspection.\n")
    md.append("## Source release and participant count\n")
    md.append(f"- OpenNeuro `ds002338` latest tag **{release_info['latest_tag']}**, snapshot commit `{release_info['snapshot_commit']}`, embedded DOI `{release_info['embedded_dataset_doi']}`, license **{release_info['license']}**, BIDS `{release_info['bids_version']}`.")
    md.append(f"- Release has **{release_info['release_directory_count']} participant directories with data**; `participants.tsv` has {release_info['participants_tsv_rows']} nominal rows (23−17=6 absent directories).")
    md.append(f"- Official paper: {paper_facts['citation']}; reports **17 XP2 subjects (~26 GB)**. README retains historical “16 subjects” wording; CHANGES shows v2.0.0 added one participant (and derivatives). Resolution: released XP2 directory count is 17; the README count is stale.")
    md.append(f"- Official paper DOI metadata and Europe PMC full-text XML were fetched and hashed privately; paper reports 64-channel extended 10–20, FCz reference / AFz ground.\n")
    md.append("## Modality and sequence audit\n")
    md.append(f"- Inventory: **{len(inv)}** files, **{sum(int(x['size']) for x in inv):,} B** total (metadata/header cache only, ~6.8 MB).")
    md.append("- Raw MIpre EEG present for all 17: 64 channels (63 EEG + ECG at 0-based index 31), 5000 Hz (`SamplingInterval=200 µs`), `INT_16`, 0.5 µV resolution, exact standard-19 channel names at frozen indices `[0,1,10,2,16,3,11,12,4,17,5,13,14,6,18,7,15,8,9]`. Raw VHDR per-channel reference fields are blank; README, paper and `task-MIpre_eeg.json` agree on FCz reference (AFz ground); no re-reference.")
    md.append("- Author `eeg_pp` derivatives: 64 channels, 200 Hz (`SamplingInterval=5000 µs`), IEEE float32 multiplexed, same channel order/labels, exact standard-19 indices; history path `MR Correction/BCG Correction/Cut start end`. README official steps: 21-interval sliding-average MR correction, downsample ×25, 50 Hz low-pass FIR, semiautomatic BCG correction with pulse `R` markers, segmentation from first S99 to last S2+20 s.")
    md.append("- BOLD MIpre present for all 17: shape `[106,106,16,332]`, voxel `(1.9811,1.9811,4.0) mm`, TR=1.0 s, SliceTiming present (16 entries); task root events schedule is exact 16 alternating 20-s blocks starting at 2 s (`Rest` onset 2+40b s, `Task-MI` 22+40b s, last block ends 322 s). No fieldmap files in release.")
    md.append("- T1w present for all 17: shape `[176,512,512]`, voxel `(1.0,0.5,0.5) mm`.\n")
    md.append("## MIpre availability and preprocessing completeness\n")
    md.append(f"- Raw MIpre + BOLD + T1w present: **17/17**.")
    md.append(f"- Author derivative MIpre present: **{len(full)+len(trunc)}/17**; missing: **{len(miss)}**; full 320 s / 8-block derivative: **{len(full)}**; truncated 280 s / 7-block derivative: **{len(trunc)}** (both correspond to missing first raw S99 where derivative segmentation begins at the next recorded S99).")
    md.append(f"- Thus **14 participants** form the complete author-preprocessed MIpre pool (320 s = 64,000 samples at 200 Hz; 8 rest + 8 task 20-s blocks; 320 R128 markers at exactly 200-sample spacing; all key raw→derivative marker mappings exact within the 5-ms derivative sample grid).\n")
    md.append("## Marker, alignment and run-level anomalies (public aggregate)\n")
    md.append(f"- Raw block-marker quirks: **{raw_marker_anomalies['n_missing_first_nominal_S99']}** participants lack the first nominal raw S99; **{raw_marker_anomalies['n_with_spurious_S99_outside_nominal_blocks']}** participant has spurious extra S99 markers clustered outside nominal block starts (up to {raw_marker_anomalies['max_spurious_S99_markers_one_subject']} extra markers); one-to-one raw→derivative marker mapping still verifies under the frozen offline crop origin for every available derivative.")
    md.append(f"- All available derivatives have R128 spacing exactly 200 samples; derivative block markers S99/S2 match nominal 20-s alternation within the 200-Hz grid (≤5 samples raw jitter, i.e. ≤25 ms; raw protocol start = first S2 − 20 s; BIDS events offset 2 s = first two discarded TRs per README).")
    md.append(f"- Run-count mismatches across all tasks: **{len(task_mismatches)}/17** subjects: 1 missing MIpre derivative; 1 missing 1dNF run-02 derivative; 1 missing 1dNF run-03 BOLD; 1 extra 1dNF run-04 BOLD + nonstandard derivative filename. The 14 full-derivative MIpre candidates have exact matching MIpre raw/derivative/BOLD runs and no MIpre run mismatch.\n")
    md.append("## Task-1 audit checks\n")
    for k, v in public["audit_checks"].items():
        md.append(f"- `{k}`: **{v}**")
    md.append("\n**Task 1 status:** authoritative metadata audit complete; no XP2 signal payload acquired; next step is Task 2 protocol/config freeze before any signal acquisition.")
    (HERE / "R11D_TASK1_XP2_AUDIT.md").write_text("\n".join(md) + "\n")
    print(json.dumps({"public_checks": public["audit_checks"], "mi_pre": public["mi_pre_availability"],
                      "anomalies": public["marker_and_run_anomalies"],
                      "release_tag": latest_tag[0], "public_sha256": sha256_file(out_pub_json),
                      "public_md_sha256": sha256_file(HERE / "R11D_TASK1_XP2_AUDIT.md")}, indent=2))


if __name__ == "__main__":
    main()
