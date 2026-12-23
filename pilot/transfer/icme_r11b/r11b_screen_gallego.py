#!/usr/bin/env python3
"""ICME-R11B Task 1: close Gallego-Rudolf Mendeley public screening.

Reads only private metadata/headers already extracted under ICME_R11B_PRIVATE_ROOT
(no raw signal or imaging voxel payload is read) and emits a public-safe aggregate
screening summary with no participant identifiers or private paths.
"""
from __future__ import annotations
import collections, json, os, pathlib, scipy.io, numpy as np, time, hashlib
HERE = pathlib.Path(__file__).resolve().parent
PRIV = pathlib.Path(os.environ.get("ICME_R11B_PRIVATE_ROOT", HERE.parents[2].parent / "runs/icme-r11b-internal"))
META = PRIV / "metadata"
STD19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]

def main():
    t0 = time.time()
    files = json.loads((META / "gal_allfiles.json").read_text())
    meta = json.loads((META / "gal_meta.json").read_text())
    hdrs = json.loads((META / "gal_nifti_headers.json").read_text())["headers"]
    descs = {}
    for side in ("EEG", "MRI"):
        p = META / "gallego_zip_meta" / f"BIDS_dataset_{side}" / "dataset_description.json"
        descs[side] = json.loads(p.read_text())
    sets = sorted((META / "gallego_sets").rglob("*.set"))
    rows = []
    for p in sets:
        e = scipy.io.loadmat(str(p), squeeze_me=True, struct_as_record=False)["EEG"]
        ev, ur = e.event, e.urevent
        n_ev = 0 if (isinstance(ev, np.ndarray) and ev.size == 0) else len(ev)
        n_ur = 0 if (isinstance(ur, np.ndarray) and ur.size == 0) else len(ur)
        rel = str(p.relative_to(META / "gallego_sets"))
        typ = "derivative" if "derivatives" in rel else "raw"
        fn = p.name
        sub = fn.split("_")[0]
        task = fn.split("_task-")[1].split("_")[0]
        labs = [str(getattr(c, "labels")) for c in e.chanlocs]
        nod = getattr(e.chaninfo, "nodatchans", None)
        nodlab = str(getattr(nod, "labels", "")) if nod is not None else ""
        sfp = [str(x).split("\t")[0] for x in np.atleast_1d(e.chaninfo.filecontent)]
        rows.append(dict(typ=typ, sub=sub, task=task, nbchan=int(e.nbchan), srate=int(e.srate),
                         dur=float(e.xmax), pnts=int(e.pnts), n_ev=n_ev, n_ur=n_ur,
                         labels=labs, nodlab=nodlab, chaninfo=pathlib.Path(str(e.chaninfo.filename)).name,
                         sfp=sfp, ref=str(e.ref), condition=str(e.condition)))
    raw_rows = [r for r in rows if r["typ"] == "raw"]
    der_rows = [r for r in rows if r["typ"] == "derivative"]
    raw_fdt = collections.Counter(); deriv_fdt = collections.Counter()
    for x in files:
        fp, fn = x["folder_path"], x["filename"]
        if fn.endswith(".fdt"):
            task = fn.split("_task-")[1].split("_")[0]
            if "derivatives" in fp: deriv_fdt[task] += 1
            else: raw_fdt[task] += 1
    bold = collections.defaultdict(list)
    t1s = []
    for name, h in sorted(hdrs.items()):
        parts = name.split("/")
        if "func" in parts and name.endswith("_bold.nii.gz"):
            fn = parts[-1]
            bold[(fn.split("_")[1], fn.split("_task-")[1].split("_")[0])].append(h)
        if "T1w.nii.gz" in name:
            t1s.append(h)
    durations = {}
    for task in ("fmrirestingec", "fmrirestingeo", "fmrieoec", "inside", "outside"):
        vals = sorted(r["dur"] for r in raw_rows if r["task"] == task)
        durations[task] = {"n": len(vals), "min_s": vals[0], "max_s": vals[-1], "median_s": float(np.median(vals))}
    summary = {
        "schema": "icme-r11b-gallego-screening-v1",
        "stage": "ICME-R11B Task1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": "Gallego-Rudolf et al. simultaneous EEG-fMRI Mendeley Data",
        "release_pin": {
            "provider": "Mendeley Data", "dataset_id": "crhybxpdy6", "version": 2,
            "doi": meta.get("doi", {}).get("id"), "publish_date": meta.get("publish_date"),
            "repository_license_label": meta.get("data_licence", {}).get("short_name"),
            "embedded_bids_license": descs["EEG"].get("License"),
            "embedded_bids_doi": descs["EEG"].get("DatasetDOI"),
            "license_or_release_label_conflict": True,
            "file_count": len(files), "uncompressed_bytes": sum(x["size"] for x in files),
            "zip_bytes": json.loads((META / "gal_nifti_headers.json").read_text())["zip_size"],
        },
        "nominal_participants": 20,
        "embedded_eeglab_headers": {
            "n_sets": len(rows), "raw_sets": len(raw_rows), "gradient_corrected_derivative_sets": len(der_rows),
            "nbchan_values": sorted(set(r["nbchan"] for r in rows)),
            "sampling_hz_values": sorted(set(r["srate"] for r in rows)),
            "ref_header_values": sorted(set(r["ref"] for r in rows)),
            "label_layouts": len(set(tuple(r["labels"]) for r in rows)),
            "channel_labels_generic_egi": all(r["labels"] == [f"E{i}" for i in range(1, 33)] + ["ECG"] for r in rows),
            "nodatchans_reference_only": sorted(set(r["nodlab"] for r in rows)),
            "chaninfo_loc_file_count": len(set(r["chaninfo"] for r in rows)),
            "chaninfo_loc_file": sorted(set(r["chaninfo"] for r in rows)),
            "loc_file_labels_count": sorted(set(len(r["sfp"]) for r in rows)),
            "exact_standard19_names_present_in_loc_file": [x for x in STD19 if all(x in r["sfp"] for r in rows)],
            "event_rows_total": sum(r["n_ev"] for r in rows),
            "urevent_rows_total": sum(r["n_ur"] for r in rows),
            "sets_with_any_event_or_urevent": sum(1 for r in rows if r["n_ev"] or r["n_ur"]),
            "raw_fdt_files_by_task": dict(sorted(raw_fdt.items())),
            "derivative_fdt_files_by_task": dict(sorted(deriv_fdt.items())),
            "raw_task_duration_summary_s": durations,
        },
        "bold_and_structural": {
            "bold_runs_total": sum(len(v) for v in bold.values()),
            "rest_runs_total": sum(len(v) for k, v in bold.items() if k[1] == "rest"),
            "rest_runs_session1_concurrent_with_eeg": sum(len(v) for k, v in bold.items() if k == ("ses-001", "rest")),
            "rest_runs_session2_without_eeg": sum(len(v) for k, v in bold.items() if k == ("ses-002", "rest")),
            "eoec_runs_session1": sum(len(v) for k, v in bold.items() if k == ("ses-001", "eoec")),
            "rest_volume_count_values": sorted(set(v[0]["shape"][-1] for k, v in bold.items() if k[1] == "rest")),
            "eoec_volume_count_values": sorted(set(v[0]["shape"][-1] for k, v in bold.items() if k[1] == "eoec")),
            "tr_s_values": sorted(set(v[0]["tr"] for v in bold.values())),
            "t1w_series_count": len(t1s),
            "t1w_shape": sorted(set(tuple(h["shape"]) for h in t1s)),
            "t1w_zoom_mm": sorted(set(tuple(round(float(x), 6) for x in h["zooms"][:3]) for h in t1s)),
        },
        "qualification_assessment": {
            "standard19_exact_channel_preservation": "FAIL",
            "standard19_note": "Embedded loc file contains only fiducials, E1..E32 and reference Cz; no exact standard-19 named EEG channel set; Cz is reference-only nodatchan; BIDS sidecars use generic labels.",
            "embedded_trigger_or_event_alignment": "FAIL",
            "trigger_note": "All 160 EEGLAB header files contain 0 event and 0 urevent entries; paper describes internal Net Station TR pulses for gradient template alignment but no exported trigger labels/timing exist.",
            "simultaneous_session1_participant_count": 19,
            "target_20_eligible_participants": "FAIL",
            "participant_note": "Only 19/20 have session-1 resting BOLD concurrent with EEG; target >=20 eligible with 10 training-core and >=10 untouched evaluation cannot be met.",
            "license_consistency": "FAIL",
            "raw_derivative_completeness_note": "Gradient-corrected derivative .fdt complete 20/20 for three simultaneous tasks; raw resting-EC .fdt present 15/20.",
            "classification": "TECHNICAL_NO_GO_SCREENING_BLOCKERS",
            "action": "Do not acquire or process Gallego payload; proceed to ds002725.",
        },
        "scope_guards": {"no_signal_payload_read": True, "no_outcome_or_prediction": True, "no_author_contact": True},
    }
    out = HERE / "R11B_GALLEGO_SCREENING_SUMMARY.json"
    out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print("wrote", out.name, "sets", len(rows), "runtime_s", round(time.time() - t0, 2))
if __name__ == "__main__":
    main()
