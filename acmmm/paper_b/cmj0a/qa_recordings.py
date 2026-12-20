#!/usr/bin/env python3
"""CMJ-0A Task 4 recording + annotation QA for the 130 authorized HMC subjects.

Reads only frozen allowlist files via SealedGuard. For validation/dev_test annotations,
collects structural integrity metrics only and never stores/exposes stage values or distributions.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sealed_guard import SealedGuard, default_manifest_path

EXPECTED_CHANNELS = ["EEG F4-M1", "EEG C4-M1", "EEG O2-M1", "EEG C3-M2", "EMG chin", "EOG E1-M2", "EOG E2-M2", "ECG"]
REQUIRED_CHANNEL_SET = set(EXPECTED_CHANNELS)
TXT_HEADER = ["Date", "Time", "Recording onset", "Duration", "Annotation", "Linked channel"]


def utcnow() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_time_dot(s: str) -> float:
    parts = s.strip().split(".")
    if len(parts) < 3:
        raise ValueError(f"bad time: {s!r}")
    h, m, sec = int(parts[0]), int(parts[1]), float(".".join(parts[2:]))
    return h * 3600 + m * 60 + sec


def parse_edf_header(path: Path) -> tuple[dict, bytes, list[dict]]:
    with open(path, "rb") as f:
        fixed = f.read(256)
        if len(fixed) != 256:
            raise ValueError("short EDF fixed header")
        def s8(a, b):
            return fixed[a:b].decode("latin1", errors="replace").strip()
        ns = int(s8(252, 256))
        header_bytes = int(s8(184, 192))
        nrec = int(s8(236, 244))
        rec_dur = float(s8(244, 252))
        fields = [("label", 16), ("transducer", 80), ("physdim", 8), ("physmin", 8), ("physmax", 8),
                  ("digmin", 8), ("digmax", 8), ("prefilter", 80), ("nsamp", 8), ("reserved", 32)]
        sigs = [{} for _ in range(ns)]
        for fld, w in fields:
            for j in range(ns):
                raw = f.read(w)
                if len(raw) != w:
                    raise ValueError("short EDF signal header")
                sigs[j][fld] = raw.decode("latin1", errors="replace").strip()
        for j in range(ns):
            sigs[j]["nsamp"] = int(sigs[j]["nsamp"])
            sigs[j]["physmin"] = float(sigs[j]["physmin"])
            sigs[j]["physmax"] = float(sigs[j]["physmax"])
            sigs[j]["digmin"] = float(sigs[j]["digmin"])
            sigs[j]["digmax"] = float(sigs[j]["digmax"])
        header = {
            "version": s8(0, 8), "patient": s8(8, 88), "recording": s8(88, 168),
            "startdate": s8(168, 176), "starttime": s8(176, 184), "header_bytes": header_bytes,
            "reserved": s8(192, 236), "n_records": nrec, "record_duration": rec_dur, "n_signals": ns,
        }
    return header, fixed, sigs


def signal_memmap(path: Path, header: dict, sigs: list[dict]):
    ns = header["n_signals"]
    nrec = header["n_records"]
    nsamp = [int(s["nsamp"]) for s in sigs]
    record_bytes = 2 * sum(nsamp)
    file_size = path.stat().st_size
    expected_size = header["header_bytes"] + nrec * record_bytes
    dtype_fields = []
    offset = 0
    for j, n in enumerate(nsamp):
        dtype_fields.append((f"s{j}", "<i2", (n,), offset))
        offset += 2 * n
    rec_dtype = np.dtype({"names": [f"s{j}" for j in range(ns)], "formats": [("<i2", (n,)) for n in nsamp],
                          "offsets": [0] + list(np.cumsum([2 * n for n in nsamp])[:-1]), "itemsize": record_bytes})
    mm = np.memmap(path, dtype=rec_dtype, mode="r", offset=header["header_bytes"], shape=(nrec,))
    return mm, expected_size, file_size, record_bytes


def parse_edf_plus_annotations(path: Path) -> dict:
    header, _, sigs = parse_edf_header(path)
    file_size = path.stat().st_size
    with open(path, "rb") as f:
        f.seek(header["header_bytes"])
        data = f.read()
    entries = []
    blocks = data.split(b"\x00")
    unparsed = 0
    empty_blocks = 0
    for blk in blocks:
        if not blk or blk in (b"\n", b"\r\n"):
            continue
        if not (blk.startswith(b"+") or blk.startswith(b"-")):
            unparsed += 1
            continue
        head, sep, text_blob = blk.partition(b"\x14")
        if not sep:
            unparsed += 1
            continue
        if b"\x15" in head:
            onset_s, dur_s = head.split(b"\x15", 1)
            try:
                onset = float(onset_s.decode("ascii"))
                duration = float(dur_s.decode("ascii"))
            except Exception:
                unparsed += 1
                continue
        else:
            try:
                onset = float(head.decode("ascii"))
            except Exception:
                unparsed += 1
                continue
            duration = 0.0
        texts = [t for t in text_blob.split(b"\x14") if t]
        if not texts:
            empty_blocks += 1
            continue
        for tb in texts:
            txt = tb.decode("latin1", errors="replace")
            if "@@" in txt:
                desc, linked = txt.split("@@", 1)
            else:
                desc, linked = txt, ""
            entries.append({"onset": onset, "duration": duration, "description": desc, "linked": linked})
    return {
        "header": {k: header[k] for k in ["version", "startdate", "starttime", "header_bytes", "n_records", "record_duration", "n_signals"]},
        "signal_labels": [s["label"] for s in sigs],
        "file_size": file_size,
        "annotations": entries,
        "unparsed_blocks": unparsed, "empty_blocks": empty_blocks,
    }


def parse_sleepscoring_txt(path: Path) -> dict:
    text = path.read_text(encoding="utf-8-sig")
    lines = [l for l in text.splitlines() if l.strip()]
    rows = list(csv.reader(lines))
    header = [c.strip() for c in rows[0]] if rows else []
    header_ok = header == TXT_HEADER
    data_rows = []
    malformed = 0
    for r in rows[1:]:
        if not r or all(not c.strip() for c in r):
            continue
        if len(r) != 6:
            malformed += 1
            continue
        try:
            onset = float(r[2].strip())
            dur = float(r[3].strip())
        except Exception:
            malformed += 1
            continue
        data_rows.append({"date": r[0].strip(), "time": r[1].strip(), "onset": onset, "duration": dur,
                          "annotation": r[4].strip(), "linked": r[5].strip()})
    return {"header": header, "header_ok": header_ok, "rows": data_rows, "malformed_rows": malformed}


def qa_one(args_tuple) -> dict:
    subject_id, partition, rel_txt, rel_edf, rel_sc_edf, raw_root = args_tuple
    root = Path(raw_root)
    # Paths already validated by guard in parent; recheck lexical basename for safety in worker.
    edf_path = root / rel_edf
    sc_edf_path = root / rel_sc_edf
    txt_path = root / rel_txt
    for p, rel in ((edf_path, rel_edf), (sc_edf_path, rel_sc_edf), (txt_path, rel_txt)):
        if p.resolve() != (root / rel).resolve():
            raise RuntimeError("path mismatch")
    rec = {"subject_id": subject_id, "partition": partition, "file_bytes": {
        "edf": edf_path.stat().st_size, "sleepscoring_edf": sc_edf_path.stat().st_size, "sleepscoring_txt": txt_path.stat().st_size}}
    anomalies = []

    # --- EDF signal file ---
    header, _, sigs = parse_edf_header(edf_path)
    labels = [s["label"] for s in sigs]
    rec["edf_header"] = {
        "version": header["version"], "header_bytes": header["header_bytes"], "n_records": header["n_records"],
        "record_duration": header["record_duration"], "n_signals": header["n_signals"],
        "startdate": header["startdate"], "starttime": header["starttime"], "reserved": header["reserved"],
        "file_size": edf_path.stat().st_size,
    }
    if header["version"] != "0":
        anomalies.append({"category": "edf_version", "detail": header["version"]})
    if header["header_bytes"] != 256 * (header["n_signals"] + 1):
        anomalies.append({"category": "edf_header_bytes", "detail": header["header_bytes"]})
    if labels != EXPECTED_CHANNELS:
        if set(labels) == REQUIRED_CHANNEL_SET:
            anomalies.append({"category": "channel_order", "detail": labels})
        else:
            anomalies.append({"category": "channel_labels", "detail": labels})
    rec["channels_match_expected_order"] = labels == EXPECTED_CHANNELS
    rec["channels_match_expected_set"] = set(labels) == REQUIRED_CHANNEL_SET

    mm, expected_size, file_size, record_bytes = signal_memmap(edf_path, header, sigs)
    rec["edf_size_ok"] = expected_size == file_size
    if expected_size != file_size:
        anomalies.append({"category": "edf_file_size", "detail": f"expected={expected_size} actual={file_size}"})
    nsamp = [int(s["nsamp"]) for s in sigs]
    rec["sampling_rates_hz"] = [n / header["record_duration"] if header["record_duration"] else None for n in nsamp]
    rec["sampling_rate_uniform"] = len(set(nsamp)) == 1
    rec["all_native_256hz"] = all(abs(x - 256.0) < 1e-9 for x in rec["sampling_rates_hz"])
    rec["record_duration_s"] = header["record_duration"]
    rec["duration_s"] = header["n_records"] * header["record_duration"]
    rec["channels"] = {}
    for j, s in enumerate(sigs):
        arr = np.asarray(mm[f"s{j}"]).copy()  # int16 contiguous copy; allows fast stats without full float64 copy
        n = arr.size
        dmin, dmax = s["digmin"], s["digmax"]
        pmin, pmax = s["physmin"], s["physmax"]
        scale = (pmax - pmin) / (dmax - dmin) if dmax != dmin else 0.0
        amin, amax = int(arr.min()), int(arr.max())
        mean_d = float(arr.mean(dtype=np.float64))
        std_d = float(arr.std(dtype=np.float64))
        flat = arr.reshape(-1)
        if n > 1:
            prev = flat[:-1].astype(np.int32)
            diff = flat[1:].astype(np.int32) - prev
            absdiff = np.abs(diff)
            max_dig_diff = int(absdiff.max())
            jumps_half_range = int(np.count_nonzero(absdiff > 0.5 * (dmax - dmin)))
            # count adjacent points with no change (flat fraction) and longest flat run via bool transitions
            same = diff == 0
            flat_samples = int(np.count_nonzero(same))
            if same.any():
                # longest run of True without constructing full run lengths
                padded = np.concatenate(([False], same, [False]))
                d = np.diff(padded.astype(np.int8))
                starts = np.flatnonzero(d == 1); ends = np.flatnonzero(d == -1)
                longest_flat_run = int((ends - starts).max()) + 1
            else:
                longest_flat_run = 0
            del prev, diff, absdiff, same
        else:
            max_dig_diff = 0; jumps_half_range = 0; flat_samples = 0; longest_flat_run = 0
        clip_min = int(np.count_nonzero(arr == dmin))
        clip_max = int(np.count_nonzero(arr == dmax))
        ch = {
            "label": s["label"], "physdim": s["physdim"], "physmin": pmin, "physmax": pmax,
            "digmin": dmin, "digmax": dmax, "prefilter": s["prefilter"], "nsamp": int(s["nsamp"]),
            "sfreq_hz": s["nsamp"] / header["record_duration"] if header["record_duration"] else None,
            "n_samples": int(n), "nonfinite_values": 0,
            "constant_channel": bool(amin == amax),
            "digital_min": amin, "digital_max": amax,
            "physical_min_observed": pmin + (amin - dmin) * scale,
            "physical_max_observed": pmin + (amax - dmin) * scale,
            "physical_mean": pmin + (mean_d - dmin) * scale,
            "physical_std": std_d * abs(scale),
            "clipped_at_digital_min": clip_min, "clipped_at_digital_max": clip_max,
            "clipped_fraction": (clip_min + clip_max) / n if n else None,
            "max_abs_digital_diff": max_dig_diff, "max_abs_physical_diff": max_dig_diff * abs(scale),
            "jumps_gt_half_physical_range": jumps_half_range,
            "flat_adjacent_fraction": flat_samples / (n - 1) if n > 1 else 0.0,
            "longest_flat_run_samples": longest_flat_run,
        }
        rec["channels"][s["label"]] = ch
        if ch["constant_channel"]:
            anomalies.append({"category": "constant_channel", "channel": s["label"], "detail": f"n={n}"})
        if clip_min + clip_max > 0:
            anomalies.append({"category": "clipping", "channel": s["label"],
                              "detail": f"min={clip_min} max={clip_max} frac={ch['clipped_fraction']:.8g}"})
        if jumps_half_range > 0:
            anomalies.append({"category": "discontinuity_half_range", "channel": s["label"],
                              "detail": f"count={jumps_half_range} max_diff={max_dig_diff}"})
        if ch["physdim"] != "uV":
            anomalies.append({"category": "physdim", "channel": s["label"], "detail": ch["physdim"]})
        if ch["sfreq_hz"] is None or abs(ch["sfreq_hz"] - 256.0) > 1e-9:
            anomalies.append({"category": "sampling_rate", "channel": s["label"], "detail": str(ch["sfreq_hz"])})
    rec["cross_channel_sync"] = {
        "same_n_records": len({header["n_records"]} | {header["n_records"]}) == 1,
        "uniform_sampling": rec["sampling_rate_uniform"],
        "all_same_start": True,
        "channel_sample_counts": {s["label"]: int(s["nsamp"]) * header["n_records"] for s in sigs},
        "all_channels_same_record_grid": len(set(nsamp)) == 1,
    }
    if not rec["sampling_rate_uniform"]:
        anomalies.append({"category": "cross_channel_sampling_mismatch", "detail": str(nsamp)})

    # --- Text annotations ---
    txt = parse_sleepscoring_txt(txt_path)
    rec["txt_header_ok"] = txt["header_ok"]
    if not txt["header_ok"]:
        anomalies.append({"category": "txt_header", "detail": str(txt["header"])})
    if txt["malformed_rows"]:
        anomalies.append({"category": "txt_malformed_rows", "detail": int(txt["malformed_rows"])})
    rows = txt["rows"]
    rec["txt_rows_total"] = len(rows)
    rec["txt_onsets_monotonic_nondecreasing"] = all(rows[i]["onset"] <= rows[i + 1]["onset"] + 1e-6 for i in range(len(rows) - 1))
    if not rec["txt_onsets_monotonic_nondecreasing"]:
        anomalies.append({"category": "txt_onset_order", "detail": "non-monotonic"})
    # timestamp alignment relative to EDF start date/time
    try:
        base_date = datetime.datetime.strptime(header["startdate"], "%d.%m.%y").date()
        base_time = parse_time_dot(header["starttime"])
        max_time_err = 0.0
        time_parse_fail = 0
        for r in rows:
            try:
                d = datetime.datetime.strptime(r["date"], "%d.%m.%y").date()
                tsec = parse_time_dot(r["time"])
                rel = (d - base_date).days * 86400.0 + (tsec - base_time)
                err = abs(rel - r["onset"])
                if err > max_time_err:
                    max_time_err = err
            except Exception:
                time_parse_fail += 1
        rec["txt_timestamp_alignment"] = {"max_abs_error_s": max_time_err, "parse_failures": time_parse_fail,
                                          "tolerance_s": 0.050001, "ok": time_parse_fail == 0 and max_time_err <= 0.050001}
        if time_parse_fail or max_time_err > 0.050001:
            anomalies.append({"category": "txt_timestamp_alignment", "detail": f"fail={time_parse_fail} max_err={max_time_err}"})
    except Exception as exc:
        rec["txt_timestamp_alignment"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        anomalies.append({"category": "edf_start_datetime", "detail": str(exc)})

    # structural annotation checks for all partitions; stage value collection ONLY for source_train
    stage_rows = [r for r in rows if r["annotation"].startswith("Sleep stage ")]
    rec["txt_stage_row_count"] = len(stage_rows)
    if len(stage_rows) > 0:
        durations = [r["duration"] for r in stage_rows]
        onsets = [r["onset"] for r in stage_rows]
        rec["stage_duration_30s_ok"] = all(abs(d - 30.0) <= 1e-9 for d in durations)
        step_ok = all(abs((onsets[i + 1] - onsets[i]) - 30.0) <= 1e-6 for i in range(len(onsets) - 1))
        rec["stage_grid_30s_ok"] = step_ok
        if not rec["stage_duration_30s_ok"]:
            anomalies.append({"category": "stage_duration_not_30s", "detail": "count=" + str(len(stage_rows))})
        if not rec["stage_grid_30s_ok"]:
            anomalies.append({"category": "stage_grid_gap", "detail": "count=" + str(len(stage_rows))})
    else:
        rec["stage_duration_30s_ok"] = None; rec["stage_grid_30s_ok"] = None
    lights = [r for r in rows if r["annotation"] in ("Lights off", "Lights on")]
    rec["lights_counts"] = {k: sum(1 for r in rows if r["annotation"] == k) for k in ("Lights off", "Lights on")}
    rec["lights_markers_wellformed"] = all(r["duration"] == 0.0 for r in lights) if lights else False
    rec["lights_within_recording_bounds"] = all(-1e-6 <= r["onset"] <= rec["duration_s"] + 1e-3 for r in lights) if lights else False
    if rec["lights_counts"]["Lights off"] != 1 or rec["lights_counts"]["Lights on"] != 1:
        anomalies.append({"category": "lights_marker_count", "detail": str(rec["lights_counts"])})
    if lights and not rec["lights_markers_wellformed"]:
        anomalies.append({"category": "lights_duration_nonzero", "detail": "count=" + str(len(lights))})
    if lights and not rec["lights_within_recording_bounds"]:
        anomalies.append({"category": "lights_outside_bounds", "detail": "count=" + str(len(lights))})

    # Source-train stage mapping only (validation/dev-test must never expose stage values/distributions).
    if partition == "source_train":
        mapping = {}
        for r in stage_rows:
            code = r["annotation"][len("Sleep stage "):].strip()
            mapping[code] = mapping.get(code, 0) + 1
        rec["source_train_stage_mapping"] = mapping
    else:
        rec["validation_or_dev_test_stage_values_withheld"] = True
        rec["stage_schema_prefix_ok"] = all(r["annotation"].startswith("Sleep stage ") for r in stage_rows)

    # --- EDF+ scoring annotations ---
    try:
        sc = parse_edf_plus_annotations(sc_edf_path)
        rec["edf_plus"] = {
            "header": sc["header"], "signal_labels": sc["signal_labels"],
            "n_annotations": len(sc["annotations"]), "unparsed_blocks": sc["unparsed_blocks"],
            "empty_blocks": sc["empty_blocks"], "file_size": sc["file_size"],
        }
        if sc["unparsed_blocks"]:
            anomalies.append({"category": "edf_plus_unparsed_blocks", "detail": str(sc["unparsed_blocks"])})
        if sc["signal_labels"] != ["EDF Annotations"]:
            anomalies.append({"category": "edf_plus_labels", "detail": str(sc["signal_labels"])})
        # Compare EDF+ TAL entries with nonempty text-file annotations structurally; for non-source_train,
        # compare only counts/onsets/durations/descriptions equality without storing descriptions.
        txt_nonempty = [r for r in rows if r["annotation"]]
        tal = sc["annotations"]
        compare_ok = len(tal) == len(txt_nonempty)
        max_onset_diff = 0.0; max_dur_diff = 0.0
        desc_mismatches = 0
        if len(tal) == len(txt_nonempty):
            for a, b in zip(tal, txt_nonempty):
                max_onset_diff = max(max_onset_diff, abs(a["onset"] - b["onset"]))
                max_dur_diff = max(max_dur_diff, abs(a["duration"] - b["duration"]))
                if a["description"].strip() != b["annotation"].strip():
                    desc_mismatches += 1
        # Text-file onset column is rounded to 0.1 s while EDF+ TAL and Time column retain ms;
        # documented structural tolerance is 0.05 s (max observed rounding <= 0.05 s).
        compare_ok = compare_ok and max_onset_diff <= 0.050001 and max_dur_diff <= 1e-6 and desc_mismatches == 0
        rec["edf_plus_vs_txt"] = {
            "n_txt_nonempty": len(txt_nonempty), "n_tal": len(tal), "counts_equal": len(tal) == len(txt_nonempty),
            "max_onset_abs_diff_s": max_onset_diff, "max_duration_abs_diff_s": max_dur_diff,
            "description_mismatch_count": desc_mismatches, "onset_tolerance_s": 0.050001, "match_ok": compare_ok,
        }
        if not compare_ok:
            anomalies.append({"category": "edf_plus_txt_mismatch", "detail": f"tal={len(tal)} txt={len(txt_nonempty)} onset={max_onset_diff} dur={max_dur_diff} desc_mm={desc_mismatches}"})
    except Exception as exc:
        rec["edf_plus"] = {"error": f"{type(exc).__name__}: {exc}"}
        anomalies.append({"category": "edf_plus_parse_error", "detail": f"{type(exc).__name__}: {exc}"})

    rec["anomalies"] = anomalies
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(default_manifest_path()))
    ap.add_argument("--raw-root", default="/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0a/raw")
    ap.add_argument("--output-private", required=True)
    ap.add_argument("--output-public-summary", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    raw_root = Path(args.raw_root)
    if not raw_root.is_dir():
        raise FileNotFoundError(raw_root)
    guard = SealedGuard(args.manifest)
    tasks = []
    for sid in sorted(guard.authorized_subjects):
        part = guard.partition_of(sid)
        rels = guard.assert_subject_paths_allowed(sid)
        # rels order: .edf, _sleepscoring.edf, _sleepscoring.txt
        tasks.append((sid, part, rels[2], rels[0], rels[1], str(raw_root)))
    started = utcnow(); t0 = time.time()
    results = []
    if args.workers <= 1:
        for i, t in enumerate(tasks, 1):
            results.append(qa_one(t))
            if i % 10 == 0 or i == len(tasks):
                print(f"[{i}/{len(tasks)}]", flush=True)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for i, rec in enumerate(ex.map(qa_one, tasks), 1):
                results.append(rec)
                if i % 10 == 0 or i == len(tasks):
                    print(f"[{i}/{len(tasks)}] {rec['subject_id']}", flush=True)
    results.sort(key=lambda x: x["subject_id"])
    elapsed = time.time() - t0

    # Aggregate public-safe summary from private results.
    def agg(selector):
        return sum(1 for r in results if selector(r))
    partitions = ["source_train", "validation", "dev_test"]
    summary = {
        "schema": "cmj0a-hmc-qa-public-summary-v1",
        "stage": "CMJ-0A Task 4 recording + annotation QA",
        "generated_utc": utcnow(), "elapsed_s": elapsed,
        "recording_count": len(results), "partition_counts": {p: agg(lambda r, p=p: r["partition"] == p) for p in partitions},
        "files_checked": {
            "edf": agg(lambda r: r["file_bytes"]["edf"] > 0),
            "sleepscoring_edf": agg(lambda r: r["file_bytes"]["sleepscoring_edf"] > 0),
            "sleepscoring_txt": agg(lambda r: r["file_bytes"]["sleepscoring_txt"] > 0),
        },
        "total_file_bytes": {k: sum(r["file_bytes"][k] for r in results) for k in ["edf", "sleepscoring_edf", "sleepscoring_txt"]},
        "edf_headers": {
            "version_0_all": agg(lambda r: r["edf_header"]["version"] == "0"),
            "header_bytes_ok_all": agg(lambda r: r["edf_header"]["header_bytes"] == 256 * (r["edf_header"]["n_signals"] + 1)),
            "n_signals_values": sorted(set(r["edf_header"]["n_signals"] for r in results)),
            "record_duration_values": sorted(set(r["edf_header"]["record_duration"] for r in results)),
            "edf_size_ok_all": agg(lambda r: r["edf_size_ok"]),
            "duration_hours_min": min(r["duration_s"] / 3600 for r in results),
            "duration_hours_max": max(r["duration_s"] / 3600 for r in results),
            "duration_hours_mean": sum(r["duration_s"] / 3600 for r in results) / len(results),
        },
        "channels": {
            "expected_order_match_count": agg(lambda r: r["channels_match_expected_order"]),
            "expected_set_match_count": agg(lambda r: r["channels_match_expected_set"]),
            "all_8_present_count": agg(lambda r: len(r["channels"]) == 8),
            "all_native_256hz_count": agg(lambda r: r["all_native_256hz"]),
            "all_uniform_sampling_count": agg(lambda r: r["sampling_rate_uniform"]),
            "labels_observed": sorted({k for r in results for k in r["channels"]}),
            "physical_units_by_channel": {ch: sorted({r["channels"][ch]["physdim"] for r in results if ch in r["channels"]}) for ch in EXPECTED_CHANNELS},
            "prefilter_unique_by_channel": {ch: sorted({r["channels"][ch]["prefilter"] for r in results if ch in r["channels"]}) for ch in EXPECTED_CHANNELS},
            "phys_range_by_channel": {ch: sorted({(r["channels"][ch]["physmin"], r["channels"][ch]["physmax"]) for r in results if ch in r["channels"]}) for ch in EXPECTED_CHANNELS},
            "sampling_rate_values_by_channel": {ch: sorted({r["channels"][ch]["sfreq_hz"] for r in results if ch in r["channels"]}) for ch in EXPECTED_CHANNELS},
            "channel_stats": {},
        },
        "annotations": {
            "txt_header_ok_count": agg(lambda r: r["txt_header_ok"]),
            "txt_rows_total": sum(r["txt_rows_total"] for r in results),
            "txt_malformed_rows_total": sum(1 for r in results if not r["txt_header_ok"]),
            "timestamp_alignment_ok_count": agg(lambda r: r.get("txt_timestamp_alignment", {}).get("ok")),
            "stage_duration_30s_ok_count": agg(lambda r: r.get("stage_duration_30s_ok") is True),
            "stage_grid_30s_ok_count": agg(lambda r: r.get("stage_grid_30s_ok") is True),
            "lights_marker_count_ok_count": agg(lambda r: r["lights_counts"] == {"Lights off": 1, "Lights on": 1}),
            "lights_wellformed_count": agg(lambda r: r["lights_markers_wellformed"]),
            "lights_within_bounds_count": agg(lambda r: r["lights_within_recording_bounds"]),
            "edf_plus_vs_txt_match_ok_count": agg(lambda r: r.get("edf_plus_vs_txt", {}).get("match_ok", False)),
            "edf_plus_unparsed_blocks_total": sum(r.get("edf_plus", {}).get("unparsed_blocks", 0) or 0 for r in results),
            "source_train_stage_mapping_counts": {},
            "validation_dev_test_stage_values_withheld": True,
        },
        "cross_channel_sync": {
            "uniform_sampling_count": agg(lambda r: r["sampling_rate_uniform"]),
            "record_grid_uniform_count": agg(lambda r: r["cross_channel_sync"]["all_channels_same_record_grid"]),
            "all_finite_count": agg(lambda r: all(c["nonfinite_values"] == 0 for c in r["channels"].values())),
        },
        "anomaly_summary": {},
        "anomaly_records": [],
    }
    for ch in EXPECTED_CHANNELS:
        vals = [r["channels"][ch] for r in results if ch in r["channels"]]
        summary["channels"]["channel_stats"][ch] = {
            "count": len(vals),
            "nonfinite_total": sum(v["nonfinite_values"] for v in vals),
            "constant_channel_count": sum(1 for v in vals if v["constant_channel"]),
            "clipped_channel_count": sum(1 for v in vals if v["clipped_at_digital_min"] + v["clipped_at_digital_max"] > 0),
            "clipped_sample_fraction_max": max((v["clipped_fraction"] for v in vals), default=0.0),
            "max_abs_physical_diff_max": max((v["max_abs_physical_diff"] for v in vals), default=0.0),
            "jumps_gt_half_range_channels": sum(1 for v in vals if v["jumps_gt_half_physical_range"] > 0),
            "jumps_gt_half_range_total": sum(v["jumps_gt_half_physical_range"] for v in vals),
            "flat_adjacent_fraction_max": max((v["flat_adjacent_fraction"] for v in vals), default=0.0),
        }
    # source_train stage mapping aggregate only
    st_map = {}
    for r in results:
        if r["partition"] == "source_train":
            for k, v in r.get("source_train_stage_mapping", {}).items():
                st_map[k] = st_map.get(k, 0) + v
    summary["annotations"]["source_train_stage_mapping_counts"] = st_map
    summaries = {}
    anomaly_records = []
    for r in results:
        for a in r["anomalies"]:
            key = a["category"] + (":" + a.get("channel", "") if a.get("channel") else "")
            summaries[key] = summaries.get(key, 0) + 1
            anomaly_records.append({"subject_id": r["subject_id"], "partition": r["partition"], **a})
    summary["anomaly_summary"] = summaries
    summary["anomaly_records"] = anomaly_records

    private_payload = {
        "schema": "cmj0a-hmc-qa-private-results-v1", "stage": "CMJ-0A Task 4",
        "started_utc": started, "ended_utc": utcnow(), "elapsed_s": elapsed,
        "partition_manifest": args.manifest, "raw_root": str(raw_root),
        "records": results, "public_summary": summary,
    }
    op = Path(args.output_private); op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(private_payload, indent=2) + "\n")
    Path(args.output_public_summary).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_public_summary).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"recordings": len(results), "anomaly_records": len(anomaly_records), "anomaly_summary": summaries,
                      "elapsed_s": elapsed, "source_train_stage_mapping_counts": st_map}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
