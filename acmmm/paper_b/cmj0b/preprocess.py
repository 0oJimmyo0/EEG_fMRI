#!/usr/bin/env python3
"""CMJ-0B deterministic epoch-local preprocessing and HDF5 cache builder."""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime
import hashlib
import json
import os
import resource
import shutil
import sys
import time
from pathlib import Path

import h5py
import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cmj0b_access import (DEFAULT_CACHE_ROOT, DEFAULT_PRIVATE_ROOT, load_guard, protocol,
                          protocol_sha256, signals_path, labels_path)

EXPECTED_CHANNELS = ["EEG F4-M1", "EEG C4-M1", "EEG O2-M1", "EEG C3-M2", "EOG E1-M2", "EOG E2-M2", "EMG chin", "ECG"]
MODALITY_SLICE = {"EEG": [0, 4], "EOG": [4, 6], "EMG": [6, 7], "ECG": [7, 8]}
STAGE_CODES = ["W", "N1", "N2", "N3", "R"]
STAGE_MAP = {f"Sleep stage {c}": i for i, c in enumerate(STAGE_CODES)}
BANDS_HZ = {"EEG": [0.3, 35.0], "EOG": [0.3, 35.0], "EMG": [10.0, 45.0], "ECG": [0.5, 40.0]}
CHANNEL_BANDS = ["EEG", "EEG", "EEG", "EEG", "EOG", "EOG", "EMG", "ECG"]
NATIVE_SR = 256
TARGET_SR = 100
EPOCH_SEC = 30
NATIVE_NSAMP = NATIVE_SR * EPOCH_SEC
TARGET_NSAMP = TARGET_SR * EPOCH_SEC
UP, DOWN = 25, 64
SOS = {m: butter(4, b, btype="bandpass", fs=NATIVE_SR, output="sos") for m, b in BANDS_HZ.items()}


def utcnow() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def preprocessing_hash() -> str:
    blob = (Path(__file__).resolve().read_bytes() + protocol().get("schema", "").encode()
            + protocol_sha256().encode())
    return hashlib.sha256(blob).hexdigest()


def parse_edf_header(path: Path):
    with open(path, "rb") as f:
        fixed = f.read(256)
        if len(fixed) != 256:
            raise ValueError("short EDF fixed header")
        def s(a, b):
            return fixed[a:b].decode("latin1", "replace").strip()
        ns = int(s(252, 256))
        header = {"version": s(0, 8), "startdate": s(168, 176), "starttime": s(176, 184),
                  "header_bytes": int(s(184, 192)), "n_records": int(s(236, 244)),
                  "record_duration": float(s(244, 252)), "n_signals": ns}
        fields = [("label", 16), ("transducer", 80), ("physdim", 8), ("physmin", 8), ("physmax", 8),
                  ("digmin", 8), ("digmax", 8), ("prefilter", 80), ("nsamp", 8), ("reserved", 32)]
        sigs = [{} for _ in range(ns)]
        for fld, w in fields:
            for j in range(ns):
                raw = f.read(w)
                if len(raw) != w:
                    raise ValueError("short EDF signal header")
                sigs[j][fld] = raw.decode("latin1", "replace").strip()
        for j in range(ns):
            sigs[j]["nsamp"] = int(sigs[j]["nsamp"])
            sigs[j]["physmin"] = float(sigs[j]["physmin"])
            sigs[j]["physmax"] = float(sigs[j]["physmax"])
            sigs[j]["digmin"] = float(sigs[j]["digmin"])
            sigs[j]["digmax"] = float(sigs[j]["digmax"])
    return header, sigs


def signal_memmap(path: Path, header: dict, sigs: list[dict]):
    ns = header["n_signals"]; nrec = header["n_records"]
    nsamp = [int(s["nsamp"]) for s in sigs]
    record_bytes = 2 * sum(nsamp)
    offsets = [0] + list(np.cumsum([2 * n for n in nsamp])[:-1])
    rec_dtype = np.dtype({"names": [f"s{j}" for j in range(ns)],
                          "formats": [("<i2", (n,)) for n in nsamp],
                          "offsets": offsets, "itemsize": record_bytes})
    mm = np.memmap(path, dtype=rec_dtype, mode="r", offset=header["header_bytes"], shape=(nrec,))
    expected_size = header["header_bytes"] + nrec * record_bytes
    if expected_size != path.stat().st_size:
        raise ValueError(f"EDF size mismatch {expected_size} != {path.stat().st_size}")
    return mm


def parse_tal_annotations(path: Path):
    header, sigs = parse_edf_header(path)
    with open(path, "rb") as f:
        f.seek(header["header_bytes"])
        data = f.read()
    entries = []
    for blk in data.split(b"\x00"):
        if not blk or not (blk.startswith(b"+") or blk.startswith(b"-")):
            continue
        head, sep, rest = blk.partition(b"\x14")
        if not sep:
            raise ValueError("malformed TAL block")
        if b"\x15" in head:
            o, d = head.split(b"\x15", 1)
            onset, dur = float(o), float(d)
        else:
            onset, dur = float(head), 0.0
        for tb in rest.split(b"\x14"):
            if not tb:
                continue
            txt = tb.decode("latin1", "replace")
            desc, linked = txt.split("@@", 1) if "@@" in txt else (txt, "")
            entries.append({"onset": onset, "duration": dur, "description": desc, "linked": linked})
    return entries


def parse_txt_rows(path: Path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    header = [c.strip() for c in rows[0]] if rows else []
    if header != ["Date", "Time", "Recording onset", "Duration", "Annotation", "Linked channel"]:
        raise ValueError(f"unexpected txt header: {header}")
    out = []
    for r in rows[1:]:
        if not r or all(not c.strip() for c in r):
            continue
        if len(r) != 6:
            raise ValueError("malformed txt row")
        out.append({"onset": float(r[2].strip()), "duration": float(r[3].strip()), "description": r[4].strip()})
    return out


def validate_txt_tal(tal_entries, txt_rows):
    nonempty_txt = [r for r in txt_rows if r["description"]]
    if len(tal_entries) != len(nonempty_txt):
        raise ValueError(f"TAL/txt count mismatch {len(tal_entries)} vs {len(nonempty_txt)}")
    max_onset = 0.0; max_dur = 0.0
    for a, b in zip(tal_entries, nonempty_txt):
        max_onset = max(max_onset, abs(a["onset"] - b["onset"]))
        max_dur = max(max_dur, abs(a["duration"] - b["duration"]))
        if a["description"] != b["description"]:
            raise ValueError(f"TAL/txt description mismatch {a['description']} vs {b['description']}")
    if max_onset > 0.050001 or max_dur > 1e-6:
        raise ValueError(f"TAL/txt timing mismatch onset={max_onset} dur={max_dur}")
    return {"tal_txt_count": len(tal_entries), "max_onset_diff_s": max_onset, "max_duration_diff_s": max_dur}


def extract_stage_epochs(scoring_edf_path: Path, scoring_txt_path: Path, recording_duration_s: float):
    tal = parse_tal_annotations(scoring_edf_path)
    txt = parse_txt_rows(scoring_txt_path)
    cross = validate_txt_tal(tal, txt)
    rows = []
    for e in tal:
        if e["description"] in STAGE_MAP:
            if abs(e["duration"] - 30.0) > 1e-9:
                raise ValueError(f"stage duration not 30s: {e}")
            if abs(e["onset"] * NATIVE_SR - round(e["onset"] * NATIVE_SR)) > 1e-6:
                raise ValueError(f"non-integer sample onset: {e['onset']}")
            start = int(round(e["onset"] * NATIVE_SR)); end = start + NATIVE_NSAMP
            if start < 0 or end > int(round(recording_duration_s * NATIVE_SR)):
                raise ValueError(f"stage epoch out of recording bounds: onset={e['onset']} dur={recording_duration_s}")
            rows.append({"onset": float(e["onset"]), "sample_start": start, "code": e["description"].split()[-1],
                         "label": STAGE_MAP[e["description"]]})
        else:
            if e["description"].startswith("Sleep stage "):
                raise ValueError(f"unexpected sleep stage description: {e['description']}")
    if not rows:
        raise ValueError("no stage epochs found")
    rows.sort(key=lambda r: r["sample_start"])
    for i in range(len(rows) - 1):
        if rows[i]["sample_start"] + NATIVE_NSAMP > rows[i + 1]["sample_start"]:
            raise ValueError("overlapping stage epochs")
    for i, r in enumerate(rows):
        r["original_index"] = i
    return rows, cross


def extract_raw_epoch(mm, sigs, header, sample_start: int):
    ns = header["n_signals"]; nrec = header["n_records"]; nsamp = int(sigs[0]["nsamp"])
    r0 = sample_start // nsamp; local = sample_start % nsamp
    need_recs = (local + NATIVE_NSAMP + nsamp - 1) // nsamp
    r1 = r0 + need_recs
    if r0 < 0 or r1 > nrec:
        raise ValueError("epoch sample bounds outside EDF records")
    out = np.empty((ns, NATIVE_NSAMP), dtype=np.int16)
    for j in range(ns):
        flat = np.asarray(mm[f"s{j}"][r0:r1]).reshape(-1)
        seg = flat[local:local + NATIVE_NSAMP]
        if seg.size != NATIVE_NSAMP:
            raise ValueError("short epoch sample read")
        out[j] = seg
    return out


def filter_resample_epoch(raw_phys: np.ndarray) -> np.ndarray:
    out = np.empty((raw_phys.shape[0], TARGET_NSAMP), dtype=np.float32)
    for j in range(raw_phys.shape[0]):
        y = sosfiltfilt(SOS[CHANNEL_BANDS[j]], raw_phys[j], axis=-1)
        z = resample_poly(y, UP, DOWN, axis=-1)
        if z.shape[-1] != TARGET_NSAMP:
            raise ValueError(f"resampled length {z.shape[-1]} != {TARGET_NSAMP}")
        if not np.isfinite(z).all():
            raise ValueError("nonfinite filtered/resampled output")
        out[j] = z.astype(np.float32)
    return out


def recording_clipped_fractions(mm, sigs, header):
    out = []
    for j, s in enumerate(sigs):
        arr = np.asarray(mm[f"s{j}"])
        n = arr.size
        c = int(np.count_nonzero((arr == s["digmin"]) | (arr == s["digmax"])))
        out.append(float(c) / float(n) if n else 0.0)
    return out


def build_subject_cache(subject_id: str, split: str, raw_root: Path, cache_root: Path, stats: dict | None,
                        write: bool = True, normalized_target: bool = True, source_stats_sha: str | None = None):
    guard = load_guard()
    guard.assert_authorized_subject(subject_id, split)
    rec_dir = raw_root / "recordings"
    edf_path = rec_dir / f"{subject_id}.edf"
    sc_edf_path = rec_dir / f"{subject_id}_sleepscoring.edf"
    sc_txt_path = rec_dir / f"{subject_id}_sleepscoring.txt"
    for p in (edf_path, sc_edf_path, sc_txt_path):
        if not p.is_file():
            raise FileNotFoundError(p)
    t0 = time.time()
    header, file_sigs = parse_edf_header(edf_path)
    raw_labels = [s["label"] for s in file_sigs]
    if set(raw_labels) != set(EXPECTED_CHANNELS):
        raise ValueError(f"unexpected channel labels {raw_labels}")
    # HMC raw EDF order is EEG4, EMG, EOG2, ECG; cache canonical order is protocol channel_order.
    channel_reorder = [raw_labels.index(lab) for lab in EXPECTED_CHANNELS]
    sigs = [file_sigs[i] for i in channel_reorder]
    if header["version"] != "0" or header["n_signals"] != 8 or header["record_duration"] != 1.0:
        raise ValueError("unexpected EDF header")
    if not all(int(s["nsamp"]) == 256 for s in file_sigs):
        raise ValueError("unexpected native samples per record")
    if any(s["physdim"] != "uV" for s in file_sigs):
        raise ValueError("unexpected physical units")
    duration_s = header["n_records"] * header["record_duration"]
    rows, cross = extract_stage_epochs(sc_edf_path, sc_txt_path, duration_s)
    mm = signal_memmap(edf_path, header, file_sigs)
    rec_clip_file = recording_clipped_fractions(mm, file_sigs, header)
    rec_clip = [rec_clip_file[i] for i in channel_reorder]
    n_epochs = len(rows)
    signals = np.empty((n_epochs, 8, TARGET_NSAMP), dtype=np.float32)
    max_jump = np.empty((n_epochs, 8), dtype=np.float32)
    clip_frac = np.empty((n_epochs, 8), dtype=np.float32)
    high_clip = np.empty((n_epochs, 8), dtype=np.uint8)
    scale = np.array([(s["physmax"] - s["physmin"]) / (s["digmax"] - s["digmin"]) for s in sigs], dtype=np.float64)
    pmin = np.array([s["physmin"] for s in sigs], dtype=np.float64)
    dmin = np.array([s["digmin"] for s in sigs], dtype=np.float64)
    dmax = np.array([s["digmax"] for s in sigs], dtype=np.float64)
    for i, row in enumerate(rows):
        raw_dig_file = extract_raw_epoch(mm, file_sigs, header, row["sample_start"])
        raw_dig = raw_dig_file[channel_reorder]
        raw_phys = pmin[:, None] + (raw_dig.astype(np.float64) - dmin[:, None]) * scale[:, None]
        max_jump[i] = np.max(np.abs(np.diff(raw_phys, axis=1)), axis=1).astype(np.float32)
        cf = np.mean((raw_dig == dmin[:, None]) | (raw_dig == dmax[:, None]), axis=1)
        clip_frac[i] = cf.astype(np.float32)
        high_clip[i] = (cf >= 0.05).astype(np.uint8)
        filt = filter_resample_epoch(raw_phys)
        if stats is not None and normalized_target:
            med = np.asarray(stats["median"], dtype=np.float64)[:, None]
            iqr = np.asarray(stats["iqr"], dtype=np.float64)[:, None]
            norm = (filt.astype(np.float64) - med) / np.maximum(iqr, 1e-6)
            signals[i] = np.clip(norm, -20.0, 20.0).astype(np.float32)
        else:
            signals[i] = filt
    elapsed = time.time() - t0
    onsets = np.array([r["onset"] for r in rows], dtype=np.float64)
    orig_idx = np.array([r["original_index"] for r in rows], dtype=np.int32)
    lab = np.array([r["label"] for r in rows], dtype=np.int8)
    h5_bytes = None
    if write:
        cache_root = Path(cache_root)
        s_path = signals_path(cache_root, split, subject_id)
        l_path = labels_path(cache_root, split, subject_id)
        s_path.parent.mkdir(parents=True, exist_ok=True); l_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_s = s_path.with_name(s_path.name + ".tmp")
        tmp_l = l_path.with_name(l_path.name + ".tmp")
        with h5py.File(tmp_s, "w") as f:
            f.create_dataset("signals", data=signals, dtype="float32", compression="lzf", chunks=(1, 8, TARGET_NSAMP))
            f.create_dataset("epoch_onsets_seconds", data=onsets)
            f.create_dataset("epoch_original_index", data=orig_idx)
            f.create_dataset("raw_max_adjacent_jump", data=max_jump)
            f.create_dataset("raw_clipped_fraction", data=clip_frac)
            f.create_dataset("high_clipping_flag", data=high_clip)
            f.attrs["subject_id"] = subject_id
            f.attrs["partition"] = split
            f.attrs["source_manifest_sha256"] = sha256_file(Path(raw_root) / "recordings" / f"{subject_id}.edf")
            f.attrs["partition_manifest_sha256"] = "d530c490162761aaccf1cd9abd71f9613f639dc1848527a1f9aed5c63e5c9d07"
            f.attrs["channel_order"] = EXPECTED_CHANNELS
            f.attrs["modality_slices"] = json.dumps(MODALITY_SLICE)
            f.attrs["native_sr"] = NATIVE_SR
            f.attrs["target_sr"] = TARGET_SR
            f.attrs["filter_bands"] = json.dumps(BANDS_HZ)
            f.attrs["resample_up"] = UP
            f.attrs["resample_down"] = DOWN
            f.attrs["source_stats_sha256"] = source_stats_sha or ""
            f.attrs["preprocessing_hash"] = preprocessing_hash()
            f.attrs["class_map"] = json.dumps({c: i for i, c in enumerate(STAGE_CODES)})
            f.attrs["recording_channel_clipped_fraction"] = np.asarray(rec_clip, dtype=np.float64)
            f.attrs["normalized"] = bool(stats is not None and normalized_target)
            f.attrs["epoch_count"] = int(n_epochs)
            f.attrs["tal_txt_crosscheck"] = json.dumps(cross)
        os.replace(tmp_s, s_path)
        with open(tmp_l, "wb") as lf:
            np.save(lf, lab, allow_pickle=False)
        os.replace(tmp_l, l_path)
        h5_bytes = s_path.stat().st_size
    return {"subject_id": subject_id, "partition": split, "epochs": int(n_epochs), "elapsed_s": elapsed,
            "h5_bytes": int(h5_bytes) if h5_bytes is not None else None,
            "uncompressed_signal_bytes": int(signals.nbytes),
            "signal_sha256": hashlib.sha256(signals.tobytes()).hexdigest(),
            "labels_sha256": hashlib.sha256(lab.tobytes()).hexdigest(),
            "recording_channel_clipped_fraction": rec_clip,
            "crosscheck": cross}


def profile_subjects(subjects, raw_root, profile_dir):
    profile_dir = Path(profile_dir); profile_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for sid, split in subjects:
        r = build_subject_cache(sid, split, Path(raw_root), profile_dir, stats=None, write=True, normalized_target=False)
        results.append(r)
        # remove profile h5/npy after measuring to avoid storage retention
        sp = signals_path(profile_dir, split, sid); lp = labels_path(profile_dir, split, sid)
        if sp.exists(): sp.unlink()
        if lp.exists(): lp.unlink()
    return results


def _worker_source_unnormalized(task):
    sid, raw_root, cache_root = task
    return build_subject_cache(sid, "source_train", Path(raw_root), Path(cache_root), stats=None, write=True, normalized_target=False)


def _worker_normalize_source(task):
    sid, cache_root, stats = task
    p = signals_path(cache_root, "source_train", sid)
    with h5py.File(p, "r") as f:
        if bool(f.attrs.get("normalized", False)):
            return {"subject_id": sid, "skipped": True}
        signals = f["signals"][:]
        attrs = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in f.attrs.items()}
        meta = {name: f[name][:] for name in ["epoch_onsets_seconds", "epoch_original_index", "raw_max_adjacent_jump", "raw_clipped_fraction", "high_clipping_flag"]}
    med = np.asarray(stats["median"], dtype=np.float64)[:, None]
    iqr = np.asarray(stats["iqr"], dtype=np.float64)[:, None]
    norm = (signals.astype(np.float64) - med) / np.maximum(iqr, 1e-6)
    signals_norm = np.clip(norm, -20.0, 20.0).astype(np.float32)
    tmp = p.with_name(p.name + ".tmp")
    with h5py.File(tmp, "w") as f:
        f.create_dataset("signals", data=signals_norm, dtype="float32", compression="lzf", chunks=(1, 8, TARGET_NSAMP))
        for name, val in meta.items():
            f.create_dataset(name, data=val)
        for k, v in attrs.items():
            if k == "source_stats_sha256":
                v = stats["source_stats_sha256"]
            elif k == "normalized":
                v = True
            elif isinstance(v, list) and k in ("filter_bands",):
                v = json.dumps({m: BANDS_HZ[m] for m in BANDS_HZ})
            f.attrs[k] = v
        f.attrs["source_stats_sha256"] = stats["source_stats_sha256"]
        f.attrs["normalized"] = True
    os.replace(tmp, p)
    return {"subject_id": sid, "skipped": False, "h5_bytes": int(p.stat().st_size)}


def _worker_other_split(task):
    sid, split, raw_root, cache_root, stats = task
    return build_subject_cache(sid, split, Path(raw_root), Path(cache_root), stats=stats, write=True, normalized_target=True,
                               source_stats_sha=stats["source_stats_sha256"])


def benchmark_quantile(n_epochs=80698, samples=3000, temp_root=None):
    """Measure exact np.quantile requirement on one full source_train channel-sized float32 array."""
    temp_root = Path(temp_root or "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0b/tmp")
    temp_root.mkdir(parents=True, exist_ok=True)
    p = temp_root / "quantile_benchmark_channel.dat"
    rng = np.random.Generator(np.random.PCG64(2027))
    arr = np.memmap(p, dtype=np.float32, mode="w+", shape=(n_epochs, samples))
    t0 = time.time()
    for start in range(0, n_epochs, 2048):
        end = min(n_epochs, start + 2048)
        arr[start:end] = rng.standard_normal((end - start, samples), dtype=np.float32)
    arr.flush()
    write_s = time.time() - t0
    t1 = time.time()
    q = np.quantile(arr, [0.25, 0.5, 0.75], method="linear", axis=None)
    q_s = time.time() - t1
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    nbytes = arr.nbytes
    del arr
    if p.exists(): p.unlink()
    return {"n_epochs": n_epochs, "samples": samples, "float32_bytes": int(nbytes),
            "write_s": write_s, "quantile_seconds": q_s, "quantiles": [float(x) for x in q],
            "peak_rss_kb": int(rss)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["profile", "source_unnormalized", "compute_stats", "normalize_source", "other_splits"], required=True)
    ap.add_argument("--raw-root", default="/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0a/raw")
    ap.add_argument("--cache-root", default=str(DEFAULT_CACHE_ROOT))
    ap.add_argument("--temp-root", default="/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0b/tmp")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()
    cache_root = Path(args.cache_root); temp_root = Path(args.temp_root)
    temp_root.mkdir(parents=True, exist_ok=True)
    started = utcnow(); t0 = time.time()
    if args.phase == "profile":
        guard = load_guard()
        subjects = []
        for split in ["source_train", "validation", "dev_test"]:
            sid = sorted(guard.partitions[split]["subject_ids"])[0]
            subjects.append((sid, split))
        res = profile_subjects(subjects, Path(args.raw_root), temp_root / "profile")
        qbench = benchmark_quantile(temp_root=temp_root)
        out = {"phase": "profile", "started_utc": started, "ended_utc": utcnow(), "elapsed_s": time.time() - t0,
               "subjects": res, "quantile_benchmark": qbench,
               "representative_h5_bytes": sum(r["h5_bytes"] for r in res),
               "representative_uncompressed_bytes": sum(r["uncompressed_signal_bytes"] for r in res),
               "profile_cache_removed": True}
        if args.output: Path(args.output).write_text(json.dumps(out, indent=2) + "\n")
        print(json.dumps(out, indent=2)); return 0
    guard = load_guard(); raw_root = Path(args.raw_root); cache_root.mkdir(parents=True, exist_ok=True)
    if args.phase == "source_unnormalized":
        sids = sorted(guard.partitions["source_train"]["subject_ids"])
        # skip already present unnormalized/normalized files to support resume
        todo = [s for s in sids if not signals_path(cache_root, "source_train", s).is_file()]
        tasks = [(sid, str(raw_root), str(cache_root)) for sid in todo]
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(_worker_source_unnormalized, tasks)) if tasks else []
    elif args.phase == "compute_stats":
        sids = sorted(guard.partitions["source_train"]["subject_ids"])
        files = [signals_path(cache_root, "source_train", s) for s in sids]
        for p in files:
            if not p.is_file(): raise FileNotFoundError(p)
        total_epochs_per_file = []
        for p in files:
            with h5py.File(p, "r") as f:
                total_epochs_per_file.append(int(f["signals"].shape[0]))
        total_epochs = sum(total_epochs_per_file)
        stats = {"schema": "cmj0b-source-channel-stats-v1", "fit_partition": "source_train",
                 "source_subjects": len(sids), "total_epochs": total_epochs, "samples_per_channel": total_epochs * TARGET_NSAMP,
                 "channel_order": EXPECTED_CHANNELS, "quantile_method": "numpy.quantile method='linear'",
                 "values_dtype": "float32", "median": [], "iqr": [], "q25": [], "q50": [], "q75": [],
                 "per_channel_seconds": [], "temp_bytes_max": 0}
        tq = time.time()
        for ch in range(8):
            dat = temp_root / f"source_quantile_ch{ch}.dat"
            arr = np.memmap(dat, dtype=np.float32, mode="w+", shape=(total_epochs, TARGET_NSAMP))
            arc = 0
            for p in files:
                with h5py.File(p, "r") as f:
                    n = int(f["signals"].shape[0])
                    for start in range(0, n, 64):
                        end = min(n, start + 64)
                        arr[arc:arc + (end - start)] = f["signals"][start:end, ch, :]
                        arc += end - start
            if arc != total_epochs: raise ValueError("channel epoch count mismatch")
            arr.flush()
            t1 = time.time()
            q25, q50, q75 = [float(x) for x in np.quantile(arr, [0.25, 0.5, 0.75], method="linear", axis=None)]
            dt = time.time() - t1
            stats["q25"].append(q25); stats["q50"].append(q50); stats["q75"].append(q75)
            stats["median"].append(q50); stats["iqr"].append(q75 - q25)
            stats["per_channel_seconds"].append(dt); stats["temp_bytes_max"] = max(stats["temp_bytes_max"], int(arr.nbytes))
            del arr
            if dat.exists(): dat.unlink()
        stats["quantile_total_seconds"] = time.time() - tq
        stats_blob = json.dumps({"median": stats["median"], "iqr": stats["iqr"], "q25": stats["q25"], "q50": stats["q50"], "q75": stats["q75"], "total_epochs": total_epochs}, sort_keys=True, separators=(",", ":")).encode()
        stats["source_stats_sha256"] = hashlib.sha256(stats_blob).hexdigest()
        sp = cache_root / "source_channel_stats.json"
        sp.write_text(json.dumps(stats, indent=2) + "\n")
        out = {"phase": "compute_stats", "status": "VERIFIED", "stats_path": str(sp), "stats_sha256": stats["source_stats_sha256"],
               "total_epochs": total_epochs, "elapsed_s": time.time() - t0, "stats": stats}
        if args.output: Path(args.output).write_text(json.dumps(out, indent=2) + "\n")
        print(json.dumps(out, indent=2)); return 0
    elif args.phase == "normalize_source":
        stats = json.loads((cache_root / "source_channel_stats.json").read_text())
        sids = sorted(guard.partitions["source_train"]["subject_ids"])
        tasks = [(sid, str(cache_root), stats) for sid in sids]
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(_worker_normalize_source, tasks))
    else:  # other_splits
        stats = json.loads((cache_root / "source_channel_stats.json").read_text())
        stats_sha = stats["source_stats_sha256"]
        tasks = []
        for split in ["validation", "dev_test"]:
            for sid in sorted(guard.partitions[split]["subject_ids"]):
                if not signals_path(cache_root, split, sid).is_file():
                    tasks.append((sid, split, str(raw_root), str(cache_root), stats))
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(_worker_other_split, tasks)) if tasks else []
    out = {"phase": args.phase, "results": results, "started_utc": started, "ended_utc": utcnow(), "elapsed_s": time.time() - t0}
    if args.output: Path(args.output).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"phase": args.phase, "n_results": len(results), "elapsed_s": out["elapsed_s"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
