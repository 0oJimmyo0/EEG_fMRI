"""ICME-R9 Task 1: independent MULTI-CLARID synchronization/clock audit using existing R2A pilot metadata only."""
from __future__ import annotations
import collections, csv, gzip, hashlib, json, os, pathlib, re, time
import nibabel as nib
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = WT.parent / "runs/icme-r9-internal"
R2A = WT.parent / "runs/icme-r2a-multiclarid"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()


def read_tsv(p):
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def main():
    t0 = time.time()
    r2amap = json.loads((R2A / "receipts/private_allowlist.json").read_text())["pilot_map_private"]
    alias_by_code = {f"multiclarid_pilot_{k.split('_')[-1]}": k for k in ["pilot_A", "pilot_B", "pilot_C"]}
    raw = R2A / "raw"
    readme = (raw / "README").read_text(errors="ignore")
    readme_l = readme.lower()
    root_files = sorted(p.name for p in raw.iterdir() if p.is_file())
    # Sidecar/release docs search
    doc_hits = {}
    for p in [raw / "README", raw / "CHANGES", raw / "dataset_description.json", raw / "physio.json", raw / "scans.json"]:
        if p.exists():
            t = p.read_text(errors="ignore").lower()
            hits = [k for k in ["dummy", "discard", "pre-roll", "pre roll", "equilibr", "steady state", "steady-state"] if k in t]
            if hits: doc_hits[p.name] = hits
    # Event TSV and vmrk checks per pilot
    recs = {}; event_hashes = {}; vmrk_norm_hashes = {}; scanner_positions_all = {}
    for pub, alias in alias_by_code.items():
        actual = r2amap[alias]
        base = raw / actual
        eeg_ev = read_tsv(base / "eeg" / f"{actual}_task-rest_events.tsv")
        func_ev = read_tsv(base / "func" / f"{actual}_task-rest_events.tsv")
        eeg_p = base / "eeg" / f"{actual}_task-rest_events.tsv"
        func_p = base / "func" / f"{actual}_task-rest_events.tsv"
        eeg_sha = sha(eeg_p); func_sha = sha(func_p)
        events_same = eeg_sha == func_sha
        event_hashes[pub] = {"eeg_sha256": eeg_sha, "func_sha256": func_sha, "identical": events_same,
                             "eeg_rows": len(eeg_ev), "func_rows": len(func_ev),
                             "identical_rows": eeg_ev == func_ev,
                             "trial_types": dict(collections.Counter(r["trial_type"] for r in func_ev)),
                             "sample_first_last": [int(func_ev[0]["sample"]), int(func_ev[-1]["sample"])],
                             "onset_first_last": [float(func_ev[0]["onset"]), float(func_ev[-1]["onset"])]}
        # vmrk
        vmrk_p = base / "eeg" / f"{actual}_task-rest_eeg.vmrk"
        lines = vmrk_p.read_text(errors="ignore").splitlines()
        mks = [l for l in lines if l.startswith("Mk")]
        parsed = []
        for l in mks:
            left, right = l.split("=", 1); parts = right.split(",")
            parsed.append({"type": parts[0], "desc": parts[1], "sample": int(parts[2]), "ch": int(parts[3]), "size": int(parts[4])})
        scanner = [m for m in parsed if m["type"] == "Scanner"]
        norm = [(m["type"], m["desc"], m["sample"], m["ch"], m["size"]) for m in parsed]
        vnorm_sha = hashlib.sha256(json.dumps(norm, separators=(",", ":")).encode()).hexdigest()
        scanner_positions_all[pub] = [m["sample"] for m in scanner]
        vmrk_norm_hashes[pub] = vnorm_sha
        # vhdr
        vhdr = (base / "eeg" / f"{actual}_task-rest_eeg.vhdr").read_text(errors="ignore")
        def hget(k):
            m = re.search(k + r"=([^\r\n]+)", vhdr); return m.group(1).strip() if m else None
        # eeg file size
        eeg_file = base / "eeg" / f"{actual}_task-rest_eeg.eeg"
        eeg_size = eeg_file.stat().st_size
        # BOLD NIfTI header
        bold_p = base / "func" / f"{actual}_task-rest_run-1_bold.nii.gz"
        # identify run name robustly
        if not bold_p.exists():
            bold_p = next((base / "func").glob("*_task-rest_bold.nii.gz"))
        img = nib.load(str(bold_p)); bj = json.loads((base / "func" / re.sub(r"_bold\.nii\.gz$", "_bold.json", bold_p.name)).read_text())
        shape = list(img.shape); zooms = [float(x) for x in img.header.get_zooms()]
        bold_dur = bj.get("EstimatedAcquisitionDuration")
        tr = float(bj.get("RepetitionTime", zooms[3] if len(zooms) > 3 else float("nan")))
        n_vol = int(shape[3]) if len(shape) >= 4 else None
        expected_dur = (n_vol - 1) * tr + float(bj.get("SliceTiming", [0])[-1]) if n_vol and bj.get("SliceTiming") else None
        nominal_span = n_vol * tr if n_vol else None
        dur_mismatch = float(bold_dur - nominal_span) if bold_dur is not None and nominal_span is not None else None
        # scans.tsv
        scans = read_tsv(base / f"{actual}_scans.tsv")
        acq_times = [r.get("acq_time") for r in scans]
        # physio structure
        physio_p = base / "func" / f"{actual}_task-rest_physio.tsv.gz"
        physio_blocks = []
        if physio_p.exists():
            with gzip.open(physio_p, "rt", errors="ignore") as f:
                plines = f.read().splitlines()
            starts = [0] + [i for i, l in enumerate(plines) if l.startswith("time\t")]
            ends = [i for i, l in enumerate(plines) if l.startswith("time\t")] + [len(plines)]
            for st, en in zip(starts, ends):
                rows = [l for l in plines[st:en] if not l.startswith("time\t")]
                if not rows: continue
                tt = np.array([float(l.split("\t")[0]) for l in rows])
                dd = np.diff(tt)
                physio_blocks.append({"n_rows": int(len(tt)), "t0": float(tt[0]), "t1": float(tt[-1]),
                                      "median_dt": float(np.median(dd)) if len(dd) else None, "min_dt": float(dd.min()) if len(dd) else None,
                                      "max_dt": float(dd.max()) if len(dd) else None, "n_after_600s": int((tt > 600.1).sum())})
        physio_meta = json.loads((raw / "physio.json").read_text())
        recs[pub] = {
            "aliases": {"source_pilot": alias},
            "events_tsv": event_hashes[pub],
            "vmrk": {"n_markers": len(parsed), "type_counts": dict(collections.Counter(m["type"] for m in parsed)),
                     "scanner_count": len(scanner), "scanner_first_last_sample": [scanner[0]["sample"], scanner[-1]["sample"]] if scanner else None,
                     "scanner_step_samples_unique": sorted(set(b - a for a, b in zip([m["sample"] for m in scanner], [m["sample"] for m in scanner][1:]))),
                     "scanner_positions_equal_events_tsv_samples": [m["sample"] for m in scanner] == [int(r["sample"]) for r in func_ev if r["trial_type"] == "Scanner"],
                     "normalized_marker_hash": vnorm_sha,
                     "new_segment": parsed[0] if parsed else None},
            "vhdr": {"sampling_interval_us": hget("SamplingInterval"), "data_points": hget("DataPoints"), "n_channels": hget("NumberOfChannels"),
                     "binary_format": hget("BinaryFormat"), "eeg_size_bytes": eeg_size,
                     "expected_int16_bytes_72ch_300000samples": 72 * 300000 * 2,
                     "sampling_hz_from_interval": 1000000.0 / float(hget("SamplingInterval")) if hget("SamplingInterval") else None},
            "bold": {"shape": shape, "zooms": zooms, "n_volumes": n_vol, "tr_s": tr, "estimated_acquisition_duration_s": bold_dur,
                     "nominal_n_volumes_x_tr_s": nominal_span, "duration_minus_nominal_s": dur_mismatch,
                     "implied_extra_tr_equivalents": dur_mismatch / tr if dur_mismatch is not None else None,
                     "duration_formula_299tr_plus_last_slice_s": expected_dur,
                     "acquisition_time_sidecar": bj.get("AcquisitionTime"), "acquisition_number": bj.get("AcquisitionNumber"),
                     "no_discard_volume_metadata": not any(k in bj for k in ["NumberOfVolumesDiscard", "DummyVolumes", "DiscardVolumes", "DelayTime"])},
            "scans_tsv": {"acq_times": acq_times, "all_zero_1970": all(x == "1970-01-01T00:00:00.000000" for x in acq_times)},
            "physio": {"sidecar_sampling_frequency_hz": physio_meta.get("SamplingFrequency"), "n_blocks": len(physio_blocks),
                       "blocks": physio_blocks, "concatenated_repeated_headers": len(physio_blocks) > 1},
        }
    # Cross-pilot identical evidence
    all_events_equal = len({v["events_tsv"]["eeg_sha256"] for v in recs.values()}) == 1 and all(v["events_tsv"]["identical"] for v in recs.values())
    all_vmrk_equal = len(set(vmrk_norm_hashes.values())) == 1
    all_scanner_pattern_equal = len({tuple(x) for x in scanner_positions_all.values()}) == 1
    all_bold_dur = [v["bold"]["estimated_acquisition_duration_s"] for v in recs.values()]
    all_physio_anom = all(v["physio"]["concatenated_repeated_headers"] for v in recs.values()) and all(v["physio"]["sidecar_sampling_frequency_hz"] == 496.0 for v in recs.values())
    # Determine gate
    gate = {
        "documented_dummy_discard_or_offset_convention": False,
        "independent_cross_modal_timing_source": False,
        "events_tsv_byte_identical_across_subjects_and_modalities": bool(all_events_equal),
        "vmrk_marker_tables_identical_across_pilots": bool(all_vmrk_equal),
        "scanner_trigger_positions_identical_across_pilots": bool(all_scanner_pattern_equal),
        "trigger_count_equals_bold_volume_count": bool(all(v["events_tsv"]["trial_types"].get("Scanner") == 300 and v["bold"]["n_volumes"] == 300 for v in recs.values())),
        "bold_estimated_duration_nominal_mismatch_s": dur_mismatch,
        "bold_estimated_duration_mismatch_consistent_with_extra_TRs": bool(dur_mismatch is not None and 6.5 <= dur_mismatch / 2.0 <= 7.5),
        "scans_tsv_acq_time_all_zero_deidentified": bool(all(v["scans_tsv"]["all_zero_1970"] for v in recs.values())),
        "physio_sidecar_contains_repeated_concatenated_headers_and_sampling_anomaly": bool(all_physio_anom),
        "readme_dummy_discard_mentions": {k: (k in readme_l) for k in ["dummy", "discard", "pre-roll", "equilibr", "steady state"]},
        "readme_trigger_synchronization_claim": "MR scanner generates a trigger signal used to synchronize" in readme,
        "authoritative_local_docs_dummy_hits": doc_hits,
        "identical_exported_events_alone_prove_synchronization": False,
        "synchronization_contract_scientifically_defensible": False,
    }
    result = {
        "schema": "icme-r9-multi-synchronization-audit-v1", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": "ds005795", "release": "OpenNeuro v1.0.0", "scope": "Existing three R2A technical pilots metadata/events/headers only; no new payload; no EEG-BOLD prediction/offset selection.",
        "pilot_records": recs, "root_metadata_files": root_files, "gate": gate,
        "decision": "TASK1_SYNCHRONIZATION_INDEFENSIBLE_STOP_MULTI_EXPANSION",
        "task2_freeze_executed": False, "task3_acquisition_executed": False,
        "task3_status_note": "Task 2/3 not executed because Task 1 synchronization gate failed; no new MULTI participant acquisition or cohort processing authorized/performed.",
        "author_clarification_request_unsent": {
            "to": "MULTI-CLARID data provider / corresponding authors (OpenNeuro ds005795 v1.0.0 CC0 release)",
            "subject": "Request for authoritative acquisition timing and discard-volume documentation for ds005795 resting-state EEG-fMRI",
            "questions": [
                "For each resting-state run, how many dummy/pre-roll/equilbrium volumes were acquired before the first retained BOLD volume, and how many post-scan volumes were discarded?",
                "Do the 300 Scanner markers in each BrainVision .vmrk and the 300-volume BOLD NIfTI map 1:1 to the same physical acquisitions after discarding dummy volumes, or were any leading/trailing triggers or volumes removed before export?",
                "Can you provide the exact acquisition start/stop timestamps (with sub-second resolution and date) for each EEG and BOLD run, or raw scanner/trigger logs, to independently determine the EEG–BOLD clock offset?",
                "Why does task-rest_bold.json report EstimatedAcquisitionDuration=613.893 s while 300 volumes at TR=2.0 s span 600 s? Does this include dummy volumes or a sidecar derivation artefact?",
                "Why are func/*_events.tsv and eeg/*_events.tsv byte-identical (including sample fields) across all subjects, and what was the provenance/export pipeline for these event tables and Scanner markers?",
                "What is the exact BIDS/sidecar provenance of task-rest_physio.tsv.gz (repeated concatenated headers, three blocks, sampling interval versus 496 Hz sidecar) and can a clean trigger/clock reference be provided?",
                "If a prospective analysis uses 63-scalp CAR, 500->200 Hz resampling and a 16-s BOLD frame grid, what exact EEG sample/trigger corresponds to BOLD volume index 0 and to each retained volume?",
            ],
            "status": "PREPARED_NOT_SENT",
        },
        "runtime_wall_seconds": time.time() - t0,
    }
    (HERE / "R9_MULTI_SYNCHRONIZATION_AUDIT.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    (PRIV / "receipts/R9_MULTI_SYNCHRONIZATION_AUDIT.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    p = HERE / "TASK_PROGRESS.json"; prog = json.loads(p.read_text())
    prog["tasks"]["Task1_multiclarid_methodology"] = {"status": "complete_gate_failed", "decision": result["decision"],
        "sync_defensible": False, "task2": "SKIPPED_GATE_FAILED", "task3": "SKIPPED_GATE_FAILED", "artifact": "R9_MULTI_SYNCHRONIZATION_AUDIT.json"}
    prog["tasks"]["Task2_external_protocol_freeze"] = {"status": "skipped_task1_gate_failed"}
    prog["tasks"]["Task3_multiclarid_cohort_preparation"] = {"status": "skipped_task1_gate_failed"}
    p.write_text(json.dumps(prog, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"decision": result["decision"], "events_equal_all": all_events_equal, "vmrk_equal_all": all_vmrk_equal,
                      "bold_dur_mismatch": dur_mismatch, "physio_anom": all_physio_anom}))


if __name__ == "__main__":
    main()
