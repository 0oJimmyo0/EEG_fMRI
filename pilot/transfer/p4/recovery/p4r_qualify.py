#!/usr/bin/env python3
"""P4-R independent CPU-only technical recovery audit for acquired NATVIEW data.

This script does NOT modify the original P4-B1 qualification implementation or
receipts, does not extract EEG features or BOLD targets, does not assign roles
or fit models, and writes detailed participant/session diagnostics only under
the isolated P4-R private path. Public output contains anonymized aggregates.
"""
from __future__ import annotations

import argparse
import ast
import collections
import datetime as dt
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import shutil
import sys
import time

import numpy as np
import scipy.io as sio

RECOVERY_DIR = Path(__file__).resolve().parent
P4_DIR = RECOVERY_DIR.parent
WORKTREE = P4_DIR.parents[2]
PRIVATE_P4 = WORKTREE.parent / "runs/p4-external-validation"
PRIVATE = PRIVATE_P4 / "recovery"
RAW = PRIVATE_P4 / "raw"
ACQ = PRIVATE_P4 / "acquisition"
PRIVATE_OUT = PRIVATE / "p4r_diagnostics_private.json"
PUBLIC_OUT = RECOVERY_DIR / "P4R_JOINT_ELIGIBILITY.json"
READINESS = P4_DIR / "P4B_ACQUISITION_READINESS_RECEIPT.json"
ACQ_RECEIPT = P4_DIR / "P4B_ACQUISITION_RECEIPT.json"
ORIGINAL_QUAL = P4_DIR / "P4B_B1_QUALIFICATION_RECEIPT.json"

RATE_NATIVE = 250.0
RATE_TARGET = 200.0
TR_SECONDS = 2.1
TR_SAMPLES_250 = TR_SECONDS * RATE_NATIVE  # 525
WINDOW_SAMPLES_200 = 3200
EXTENDED_SAMPLES_200 = 3201
SUPPORT_FRAMES = 120
N9_FRAMES = 40
MIN_PARTICIPANTS = 20
MIN_EVALUATION = 10
EXPECTED_SESSIONS = 40
EXPECTED_PARTICIPANTS = 22
EXPECTED_UREV_R128 = 288
BOLD_SHAPE = (61, 73, 61, 288)
BOLD_ZOOMS = (3.0, 3.0, 3.0, 2.1)
BOLD_AFFINE = np.asarray([
    [-3.0, 0.0, 0.0, 90.0],
    [0.0, 3.0, 0.0, -126.0],
    [0.0, 0.0, 3.0, -72.0],
    [0.0, 0.0, 0.0, 1.0],
], dtype=np.float64)
# MNE 1.12.1 default FIR high-pass (0.5 Hz, 200 Hz, auto length) is 1321
# samples; zero-phase half-length is 660 samples = 3.3 s.
HIGH_PASS_FILTER_LENGTH_200 = 1321
HIGH_PASS_HALF_SECONDS = (HIGH_PASS_FILTER_LENGTH_200 - 1) / 2.0 / RATE_TARGET
TIMING_TOLERANCE_SECONDS = 0.05
RESAMPLE_ROUND_GUARD_SECONDS = 2.0 / RATE_NATIVE  # 2 raw samples
PREPROC_MARGIN_SECONDS = HIGH_PASS_HALF_SECONDS + TIMING_TOLERANCE_SECONDS + RESAMPLE_ROUND_GUARD_SECONDS
MARGINS = {
    "base_exact_16s": 0.0,
    "timing_0p05s": TIMING_TOLERANCE_SECONDS,
    "preproc_edges": PREPROC_MARGIN_SECONDS,
}

FROZEN_26 = (
    "FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T7", "T8", "P7", "P8", "FPZ", "FZ", "CZ", "PZ",
    "POZ", "OZ", "FT9", "FT10", "TP9", "TP10",
)
STANDARD_10_20_19 = (
    "FP1", "FP2", "F7", "F3", "FZ", "F4", "F8", "T7", "C3", "CZ", "C4",
    "T8", "P7", "P3", "PZ", "P4", "P8", "O1", "O2",
)
STANDARD_10_20_PLUS_OZ = STANDARD_10_20_19 + ("OZ",)
MONTAGES = {
    "frozen_26_reference": FROZEN_26,
    "standard_10_20_19": STANDARD_10_20_19,
    "standard_10_20_19_plus_oz": STANDARD_10_20_PLUS_OZ,
}
CANDIDATE_MONTAGES = ("standard_10_20_19", "standard_10_20_19_plus_oz")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, payload: dict, mode: int = 0o600) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.chmod(tmp, mode)
    os.replace(tmp, path)
    os.chmod(path, mode)


def _scalar_number(value):
    if isinstance(value, np.ndarray):
        if value.size != 1:
            return None
        value = value.reshape(-1)[0]
    if isinstance(value, (int, float, np.integer, np.floating)):
        try:
            return float(value)
        except Exception:
            return None
    return None


def _scalar_text(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return ""
        if value.size == 1:
            return str(value.reshape(-1)[0])
        return ""
    return str(value)


def normalize_events(raw_events) -> list[dict]:
    out = []
    for e in raw_events:
        if isinstance(e, dict):
            out.append(dict(e))
            continue
        out.append({
            "type": _scalar_text(getattr(e, "type", "")),
            "latency": _scalar_number(getattr(e, "latency", None)),
            "duration": _scalar_number(getattr(e, "duration", None)),
            "duration_raw": getattr(e, "duration", None),
            "code": _scalar_text(getattr(e, "code", "")),
            "urevent_raw": getattr(e, "urevent", None),
        })
    return out


def normalize_urevent(raw_urevent) -> list[dict]:
    out = []
    for e in raw_urevent:
        if isinstance(e, dict):
            out.append(dict(e))
            continue
        out.append({
            "type": _scalar_text(getattr(e, "type", "")),
            "latency": _scalar_number(getattr(e, "latency", None)),
        })
    return out


def parse_urevent_link(ev: dict):
    raw = ev.get("urevent_raw", ev.get("urevent"))
    if raw is None:
        return None
    if isinstance(raw, np.ndarray):
        if raw.size != 1:
            return None
        raw = raw.reshape(-1)[0]
    if not isinstance(raw, (int, float, np.integer, np.floating)):
        return None
    val = float(raw)
    if not math.isfinite(val) or val < 1 or abs(val - round(val)) > 1e-6:
        return None
    return int(round(val)) - 1  # EEGLAB urevent links are 1-based


def boundary_analysis(events: list[dict], pnts: int) -> dict:
    """Independent boundary parsing and EEGLAB eeg_insertbound semantics.

    Official EEGLAB inserts a boundary with latency region_start - 0.5 in the
    compacted data and duration = removed samples. The cut lies between raw
    compacted samples; in continuous raw sample-grid time its coordinate is
    latency - 1.0. A New Segment boundary with NaN duration is a recording
    start marker, not a data-removal boundary, and is allowed only at latency ~1.
    """
    issues: list[str] = []
    cuts: list[float] = []
    boundary_rows = []
    start_markers = 0
    for idx, e in enumerate(events):
        if e.get("type") != "boundary":
            continue
        lat = e.get("latency")
        dur = e.get("duration")
        code = str(e.get("code", "") or "")
        is_start_marker = (code == "New Segment" and (dur is None or not math.isfinite(dur)))
        if is_start_marker:
            start_markers += 1
            if lat is None or abs(lat - 1.0) > 1e-3:
                issues.append(f"new_segment_not_at_start:{idx}:{lat}")
            continue
        if lat is None or not math.isfinite(lat):
            issues.append(f"boundary_nonfinite_latency:{idx}")
            continue
        if dur is None or not math.isfinite(dur) or dur <= 0:
            issues.append(f"boundary_invalid_duration:{idx}:{dur}")
            continue
        if lat < 0 or lat > pnts + 1:
            issues.append(f"boundary_latency_out_of_range:{idx}:{lat}")
            continue
        boundary_rows.append({"latency": float(lat), "duration": float(dur), "index": idx})
        cuts.append(float(lat) - 1.0)
    lats = [r["latency"] for r in boundary_rows]
    if any(b <= a for a, b in zip(lats, lats[1:])):
        issues.append("boundary_latencies_not_strictly_increasing")
    return {
        "valid": len(issues) == 0,
        "issues": issues,
        "start_marker_count": start_markers,
        "removal_boundaries": boundary_rows,
        "cuts_raw_coordinate": cuts,
    }


def analyze_r128_timing(events: list[dict], urevent: list[dict], srate: float, boundary: dict) -> dict:
    u_r128 = [(i, float(u["latency"])) for i, u in enumerate(urevent)
              if u.get("type") == "R128" and u.get("latency") is not None]
    u_lats = [lat for _, lat in u_r128]
    uid_to_ord = {uid: o for o, (uid, _) in enumerate(u_r128)}
    u_mono = all(b > a for a, b in zip(u_lats, u_lats[1:]))
    u_unique = len(set(u_lats)) == len(u_lats)
    gaps = np.diff(np.asarray(u_lats, dtype=np.float64)) if len(u_lats) > 1 else np.asarray([])
    regular_gap = bool(len(gaps) > 0 and np.max(np.abs(gaps - TR_SAMPLES_250)) <= 1.0)
    urevent_ok = (
        len(u_r128) == EXPECTED_UREV_R128 and u_unique and u_mono and regular_gap
    )

    issues: list[str] = []
    retained_events = []
    retained_ordinals: dict[int, float] = {}
    seen_ordinals = set()
    seen_latencies = set()
    residual_values = []
    prev_lat = -float("inf")
    prev_ord = -1
    link_ok = True
    order_ok = True
    residual_usable = boundary["valid"]

    for idx, e in enumerate(events):
        if e.get("type") != "R128":
            continue
        lat = e.get("latency")
        if lat is None or not math.isfinite(lat):
            issues.append(f"r128_nonfinite_latency:{idx}")
            link_ok = False
            continue
        uid = parse_urevent_link(e)
        if uid is None or uid < 0 or uid >= len(urevent) or uid not in uid_to_ord:
            issues.append(f"r128_invalid_urevent_link:{idx}:{e.get('urevent_raw')}")
            link_ok = False
            continue
        orig = float(urevent[uid]["latency"])
        if str(urevent[uid].get("type")) != "R128":
            issues.append(f"r128_link_wrong_type:{idx}")
            link_ok = False
            continue
        ordn = uid_to_ord[uid]
        if ordn in seen_ordinals:
            issues.append(f"r128_duplicate_ordinal:{idx}:{ordn}")
            link_ok = False
        if lat in seen_latencies:
            issues.append(f"r128_duplicate_latency:{idx}:{lat}")
            order_ok = False
        if lat <= prev_lat:
            issues.append(f"r128_latency_not_increasing:{idx}:{lat}")
            order_ok = False
        if ordn <= prev_ord:
            issues.append(f"r128_ordinal_not_increasing:{idx}:{ordn}")
            order_ok = False
        prev_lat = lat
        prev_ord = ordn
        seen_ordinals.add(ordn)
        seen_latencies.add(lat)
        retained_events.append({"event_index": idx, "uid": uid, "ordinal": ordn,
                                "latency": float(lat), "orig_latency": orig})
        if 0 <= ordn < EXPECTED_UREV_R128:
            retained_ordinals[ordn] = float(lat)
        if residual_usable:
            shift = sum(b["duration"] for b in boundary["removal_boundaries"]
                        if lat > b["latency"] + 0.5)
            pred = lat + shift
            residual_values.append(orig - pred)

    residual_range = (
        float(max(residual_values) - min(residual_values)) if residual_values else None
    )
    residual_median = float(np.median(residual_values)) if residual_values else None
    residual_consistent = bool(
        residual_usable and residual_values and residual_range is not None
        and residual_range <= 0.5
    )
    return {
        "urevent_r128_count": len(u_r128),
        "urevent_r128_unique": u_unique,
        "urevent_r128_monotonic": u_mono,
        "urevent_r128_regular_525_samples": regular_gap,
        "urevent_ok": bool(urevent_ok),
        "retained_r128_count": len(retained_events),
        "link_ok": bool(link_ok),
        "order_ok": bool(order_ok),
        "issues": sorted(set(issues)),
        "retained_events": retained_events,
        "ordinal_to_latency": {str(k): v for k, v in sorted(retained_ordinals.items())},
        "residual_median_samples": residual_median,
        "residual_range_samples": residual_range,
        "residual_max_abs_deviation_samples": (
            float(max(abs(x - residual_median) for x in residual_values))
            if residual_values and residual_median is not None else None
        ),
        "residual_consistent_constant_crop": residual_consistent,
        "mapping_issues": sorted(set(issues)),
    }


def trigger_cluster_analysis(rows: list[tuple[float, float]], urevent_r128_latencies: list[float],
                             srate: float, gap_threshold: float = 1.0,
                             tolerance_seconds: float = TIMING_TOLERANCE_SECONDS) -> dict:
    issues: list[str] = []
    if not rows:
        return {"valid": False, "issues": ["trigger_rows_empty"], "clusters": 0}
    times = np.asarray([r[0] for r in rows], dtype=np.float64)
    values = np.asarray([r[1] for r in rows], dtype=np.float64)
    if not np.isfinite(times).all() or not np.isfinite(values).all():
        issues.append("trigger_nonfinite")
    if np.any(np.diff(times) <= 0):
        issues.append("trigger_times_not_increasing")
    if len(set(np.unique(values).tolist())) != 1:
        issues.append("trigger_values_not_constant")
    starts = [float(times[0])] + [
        float(times[i + 1]) for i in range(len(times) - 1)
        if times[i + 1] - times[i] > gap_threshold
    ]
    if len(urevent_r128_latencies) != EXPECTED_UREV_R128:
        issues.append("urevent_r128_count_for_alignment")
    if len(starts) != len(urevent_r128_latencies):
        issues.append(f"trigger_cluster_count:{len(starts)}")
        return {"valid": False, "issues": issues, "clusters": len(starts),
                "rows": len(rows), "cluster_starts_private": starts}
    orig = np.asarray(urevent_r128_latencies, dtype=np.float64) / srate
    offsets = orig - np.asarray(starts)
    median_offset = float(np.median(offsets))
    residuals = offsets - median_offset
    max_abs = float(np.max(np.abs(residuals)))
    if max_abs > tolerance_seconds:
        issues.append(f"trigger_clock_residual:{max_abs:.6f}s")
    return {
        "valid": len(issues) == 0,
        "issues": issues,
        "rows": len(rows),
        "clusters": len(starts),
        "trigger_value_unique_count": len(set(np.unique(values).tolist())),
        "trigger_value": float(values[0]) if len(values) else None,
        "clock_offset_median_s": median_offset,
        "clock_residual_max_s": max_abs,
        "tolerance_s": tolerance_seconds,
    }


def raw_window_bounds(event_latency: float, pnts: int, n200: int | None = None) -> dict:
    """MNE read_raw_eeglab -> events_from_annotations -> resample event mapping.

    MNE 1.12.1 uses onset=(latency-1)/sfreq, sample=round(onset*sfreq), then
    resampled event sample=round(sample250*200/250) (ratio=0.8). The upstream
    centered epoch uses windows(eeg, ends+1, 3201), i.e. 200-Hz samples
    [end-3200, end] inclusive (3201 samples). In native 250-Hz sample-grid
    coordinates the covered time interval is [t0, t1] = 1.25*[end-3200, end].
    """
    if n200 is None:
        n200 = max(int(round(pnts * RATE_TARGET / RATE_NATIVE)), 1)
    sample250 = int(np.round(float(event_latency) - 1.0))
    end200 = int(np.round(sample250 * (RATE_TARGET / RATE_NATIVE)))
    end200 = min(end200, n200 - 1)
    t0 = (end200 - WINDOW_SAMPLES_200) * (RATE_NATIVE / RATE_TARGET)
    t1 = end200 * (RATE_NATIVE / RATE_TARGET)
    return {"sample250": sample250, "end200": end200, "n200": n200,
            "t0_raw_grid": float(t0), "t1_raw_grid": float(t1)}


def frame_window_valid(event_latency: float, pnts: int, cuts: list[float],
                       margin_seconds: float = 0.0, n200: int | None = None) -> tuple[bool, dict]:
    b = raw_window_bounds(event_latency, pnts, n200=n200)
    end200 = b["end200"]
    n200 = b["n200"]
    bounds_ok = bool(end200 >= WINDOW_SAMPLES_200 and end200 <= n200 - 1)
    margin_raw = margin_seconds * RATE_NATIVE
    a = b["t0_raw_grid"] - margin_raw
    z = b["t1_raw_grid"] + margin_raw
    edges_ok = bool(a >= 0.0 and z <= pnts - 1.0)
    crossing = any(a <= c <= z for c in cuts)
    info = dict(b)
    info.update({"bounds_ok": bounds_ok, "edges_ok": edges_ok, "boundary_crossing": bool(crossing),
                 "margin_seconds": margin_seconds, "margin_raw_samples": margin_raw,
                 "valid": bool(bounds_ok and edges_ok and not crossing)})
    return info["valid"], info


def blocks_from_valid(valid: np.ndarray | list[bool]) -> list[dict]:
    out = []
    start = None
    for i, ok in enumerate(valid):
        if ok and start is None:
            start = i
        elif not ok and start is not None:
            out.append({"start": start, "end": i - 1, "length": i - start})
            start = None
    if start is not None:
        out.append({"start": start, "end": len(valid) - 1, "length": len(valid) - start})
    return out


def compute_temporal_support(ordinal_to_latency: dict[int, float], pnts: int,
                             cuts: list[float], margin_seconds: float) -> dict:
    n200 = max(int(round(pnts * RATE_TARGET / RATE_NATIVE)), 1)
    valid = np.zeros(EXPECTED_UREV_R128, dtype=bool)
    details = {}
    for ordn, lat in ordinal_to_latency.items():
        if not (0 <= int(ordn) < EXPECTED_UREV_R128):
            continue
        ok, info = frame_window_valid(float(lat), pnts, cuts, margin_seconds, n200=n200)
        valid[int(ordn)] = bool(ok)
        details[str(ordn)] = info
    blocks = blocks_from_valid(valid)
    lengths = sorted([b["length"] for b in blocks], reverse=True)
    hist = collections.Counter(lengths)
    return {
        "n200": n200,
        "valid_total_frames": int(valid.sum()),
        "longest_contiguous_block": int(lengths[0]) if lengths else 0,
        "n_blocks": len(blocks),
        "block_length_histogram": {str(k): int(v) for k, v in sorted(hist.items())},
        "blocks": blocks,
        "valid_ordinals": [int(i) for i in np.flatnonzero(valid)],
        "contiguous_support_ge_40": bool(lengths and lengths[0] >= N9_FRAMES),
        "contiguous_support_ge_120": bool(lengths and lengths[0] >= SUPPORT_FRAMES),
        "fragmented_support_ge_40": bool(int(valid.sum()) >= N9_FRAMES),
        "fragmented_support_ge_120": bool(int(valid.sum()) >= SUPPORT_FRAMES),
    }


def select_fragmented_support_120(blocks: list[dict]) -> list[int] | None:
    """Deterministic outcome-blind Hamilton/centered fragmented support rule.

    Allocate 120 slots across maximal valid blocks proportionally to block
    length (largest-remainder rounding, ties earliest block); inside each block
    take a centered contiguous sub-block of that allocation. This preserves
    total support, uses all valid blocks proportionally for temporal coverage,
    and has no dependence on signals or outcomes.
    """
    total_slots = SUPPORT_FRAMES
    if not blocks:
        return None
    lengths = [int(b["length"]) for b in blocks]
    total_valid = sum(lengths)
    if total_valid < total_slots:
        return None
    quotas = [total_slots * x / total_valid for x in lengths]
    alloc = [int(math.floor(q)) for q in quotas]
    remainder = total_slots - sum(alloc)
    order = sorted(range(len(blocks)),
                   key=lambda i: (-(quotas[i] - alloc[i]), i))
    for i in order[:remainder]:
        alloc[i] += 1
    if any(a < 0 or a > l for a, l in zip(alloc, lengths)) or sum(alloc) != total_slots:
        raise AssertionError("invalid Hamilton allocation")
    frames: list[int] = []
    for b, a in zip(blocks, alloc):
        if a == 0:
            continue
        start = int(b["start"]) + (int(b["length"]) - a) // 2
        frames.extend(range(start, start + a))
    frames = sorted(frames)
    if len(frames) != total_slots or len(set(frames)) != total_slots:
        raise AssertionError("invalid fragmented support selection")
    return frames


def select_nested_40(support_frames: list[int], q: float) -> list[int]:
    if len(support_frames) != SUPPORT_FRAMES:
        raise ValueError("support must contain 120 frames")
    if not 0.0 <= q < 1.0:
        raise ValueError("q must be in [0,1)")
    start = int(math.floor(q * (SUPPORT_FRAMES - N9_FRAMES + 1)))
    return list(support_frames[start:start + N9_FRAMES])


def adjacency_metrics(frames: list[int]) -> dict:
    frames = sorted(int(x) for x in frames)
    if not frames:
        return {"n": 0, "n_selected_blocks": 0, "adjacent_lag1_pairs": 0,
                "adjacent_fraction": 0.0, "max_gap_frames": None, "mean_gap_frames": None,
                "block_lengths": []}
    blocks = []
    st = prev = frames[0]
    for x in frames[1:]:
        if x == prev + 1:
            prev = x
        else:
            blocks.append(prev - st + 1)
            st = prev = x
    blocks.append(prev - st + 1)
    gaps = np.diff(frames) if len(frames) > 1 else np.asarray([1])
    adjacent = sum(1 for a, b in zip(frames, frames[1:]) if b == a + 1)
    return {
        "n": len(frames),
        "n_selected_blocks": len(blocks),
        "block_lengths": blocks,
        "adjacent_lag1_pairs": int(adjacent),
        "adjacent_fraction": float(adjacent / max(len(frames) - 1, 1)),
        "max_gap_frames": int(gaps.max()) if len(gaps) else None,
        "mean_gap_frames": float(gaps.mean()) if len(gaps) else None,
    }


def ar1_effective_n(frames: list[int], rho: float) -> float:
    """Illustrative AR(1) design-based n_eff using only selected frame ordinals.

    This is NOT an empirical autocorrelation estimate; no BOLD targets are read.
    """
    n = len(frames)
    if n == 0:
        return 0.0
    x = np.asarray(sorted(frames), dtype=np.int64)
    lags = np.abs(x[:, None] - x[None, :])
    corr = np.power(float(rho), lags.astype(np.float64))
    design_effect = float(np.sum(corr) / n)
    return float(n / design_effect)


def parse_channels_tsv(path: Path):
    lines = path.read_text().splitlines()
    if not lines:
        return [], []
    hdr = lines[0].split("\t")
    rows = [dict(zip(hdr, l.split("\t"))) for l in lines[1:] if l.strip()]
    names = [r.get("name", "") for r in rows]
    units = sorted({r.get("units", "") for r in rows})
    sfreqs = sorted({r.get("sampling_frequency", "") for r in rows})
    return names, {"units": units, "sampling_frequencies": sfreqs}


def channel_montage_audit(session_dir: Path, set_chanlocs_labels: list[str] | None = None) -> dict:
    sub = session_dir.parent.name
    ses = session_dir.name
    ch_path = session_dir / "eeg" / f"{sub}_{ses}_task-rest_channels.tsv"
    names, meta = parse_channels_tsv(ch_path)
    upper = {x.upper() for x in names}
    if set_chanlocs_labels is None:
        set_labels = list(names)
        chanlocs_match = None
    else:
        set_labels = list(set_chanlocs_labels)
        chanlocs_match = (set_labels == names)
    out = {
        "channel_count": len(names),
        "channel_names_private": names,
        "set_chanlocs_exact_match_tsv_order": chanlocs_match,
        "units": meta["units"],
        "sampling_frequencies": meta["sampling_frequencies"],
        "metadata_uV_250hz": meta["units"] == ["uV"] and meta["sampling_frequencies"] == ["250"],
        "montages": {},
    }
    for mname, channels in MONTAGES.items():
        missing = sorted(c for c in channels if c not in upper)
        out["montages"][mname] = {
            "complete": len(missing) == 0,
            "missing_channels": missing,
            "n_channels": len(channels),
        }
    return out


def audit_bold_motion(session_dir: Path) -> dict:
    sub = session_dir.parent.name
    ses = session_dir.name
    bold = session_dir / "func" / f"{sub}_{ses}_task-rest_bold/func_preproc/func_pp_nofilt_sm0.mni152.3mm.nii.gz"
    motion = session_dir / "func" / f"{sub}_{ses}_task-rest_bold/func_nuisance/func_mcdt.1D"
    import nibabel as nib
    img = nib.load(str(bold))
    shape = tuple(int(x) for x in img.shape)
    zooms = tuple(float(x) for x in img.header.get_zooms())
    affine_ok = bool(np.allclose(img.affine, BOLD_AFFINE, atol=1e-4, rtol=0))
    marr = np.loadtxt(str(motion))
    rows = int(marr.shape[0]) if marr.ndim == 2 else (1 if marr.ndim == 1 else 0)
    cols = int(marr.shape[1]) if marr.ndim == 2 else 0
    return {
        "bold_shape": list(shape),
        "bold_zooms": list(zooms),
        "bold_affine_expected_mni_3mm": affine_ok,
        "bold_ok": bool(shape == BOLD_SHAPE and affine_ok and all(
            abs(a - b) < 1e-5 for a, b in zip(zooms, BOLD_ZOOMS))),
        "motion_rows": rows,
        "motion_cols": cols,
        "motion_finite": bool(np.isfinite(marr).all()),
        "motion_ok": bool(rows == 288 and cols == 6 and np.isfinite(marr).all()),
        "volumes": shape[-1] if shape else None,
    }


def parse_trigger_sidecars(session_root: Path) -> dict:
    sub = session_root.parent.name
    ses = session_root.name
    raw_ses = RAW / "raw_data" / sub / ses
    json_paths = sorted(raw_ses.rglob("*task-rest_recording-trigger_physio.json"))
    gz_paths = sorted(raw_ses.rglob("*task-rest_recording-trigger_physio.tsv.gz"))
    errors = []
    if len(json_paths) != 2:
        errors.append(f"trigger_json_count:{len(json_paths)}")
    if len(gz_paths) != 2:
        errors.append(f"trigger_tsv_count:{len(gz_paths)}")
    metadata = []
    for p in json_paths:
        try:
            j = json.loads(p.read_text())
        except Exception as exc:
            errors.append(f"trigger_json_unreadable:{exc}")
            continue
        metadata.append({
            "SamplingFrequency": j.get("SamplingFrequency"),
            "StartTime": j.get("StartTime"),
            "Columns": j.get("Columns"),
            "Manufacturer": j.get("Manufacturer"),
            "ManufacturersModelName": j.get("ManufacturersModelName"),
        })
        if not (j.get("SamplingFrequency") == 62.5 and j.get("StartTime") == 0
                and j.get("Columns") == ["time", "trigger"]):
            errors.append("trigger_json_metadata_mismatch")
    if len(metadata) == 2 and metadata[0] != metadata[1]:
        errors.append("trigger_json_copies_differ")
    hashes = [sha256_file(p) for p in gz_paths]
    if len(hashes) == 2 and hashes[0] != hashes[1]:
        errors.append("trigger_tsv_copies_differ")
    rows = []
    if gz_paths:
        try:
            with gzip.open(gz_paths[0], "rt") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 2:
                        rows.append((float(parts[0]), float(parts[1])))
        except Exception as exc:
            errors.append(f"trigger_tsv_unreadable:{exc}")
    return {
        "errors": sorted(set(errors)),
        "json_count": len(json_paths),
        "tsv_count": len(gz_paths),
        "metadata": metadata[0] if metadata else None,
        "metadata_identical": len(metadata) == 2 and metadata[0] == metadata[1],
        "tsv_hashes_identical": len(hashes) == 2 and hashes[0] == hashes[1],
        "rows": rows,
    }


def parse_session_set(session_dir: Path) -> dict:
    sub = session_dir.parent.name
    ses = session_dir.name
    p = session_dir / "eeg" / f"{sub}_{ses}_task-rest_eeg.set"
    mat = sio.loadmat(
        str(p),
        variable_names=["chanlocs", "event", "urevent", "nbchan", "srate", "pnts"],
        struct_as_record=False, squeeze_me=True,
    )
    chan = mat.get("chanlocs")
    chan_labels = []
    if chan is not None:
        for c in np.atleast_1d(chan):
            if hasattr(c, "labels"):
                chan_labels.append(str(c.labels))
            elif isinstance(c, dict):
                chan_labels.append(str(c.get("labels", "")))
    events = normalize_events(np.atleast_1d(mat["event"]))
    urevent = normalize_urevent(np.atleast_1d(mat["urevent"]))
    return {
        "chanlocs_labels": chan_labels,
        "events": events,
        "urevent": urevent,
        "nbchan": int(np.asarray(mat["nbchan"]).reshape(-1)[0]),
        "srate": float(np.asarray(mat["srate"]).reshape(-1)[0]),
        "pnts": int(np.asarray(mat["pnts"]).reshape(-1)[0]),
    }


def hash_tree_against_manifest(objects: list[dict], raw_dir: Path) -> dict:
    checked = matches = size_matches = 0
    total_bytes = 0
    mismatches = []
    expected_rels = set()
    for obj in objects:
        rel = obj["relative_path"]
        expected_rels.add(rel)
        p = Path(raw_dir) / rel
        expected_size = int(obj["bytes"])
        expected_sha = obj["sha256"]
        checked += 1
        if not p.is_file():
            mismatches.append({"rel_hash": hashlib.sha256(rel.encode()).hexdigest()[:12],
                               "reason": "missing"})
            continue
        actual_size = p.stat().st_size
        if actual_size == expected_size:
            size_matches += 1
        else:
            mismatches.append({"rel_hash": hashlib.sha256(rel.encode()).hexdigest()[:12],
                               "reason": "size", "expected": expected_size, "actual": actual_size})
        actual_sha = sha256_file(p)
        if actual_sha == expected_sha:
            matches += 1
        else:
            mismatches.append({"rel_hash": hashlib.sha256(rel.encode()).hexdigest()[:12],
                               "reason": "sha256"})
        total_bytes += actual_size
    actual_rels = {str(p.relative_to(Path(raw_dir))) for p in Path(raw_dir).rglob("*") if p.is_file()}
    extra = actual_rels - expected_rels
    missing = expected_rels - actual_rels
    return {
        "objects_checked": checked,
        "sha256_matches": matches,
        "size_matches": size_matches,
        "total_bytes": total_bytes,
        "expected_total_bytes": sum(int(o["bytes"]) for o in objects),
        "extra_files": len(extra),
        "missing_files": len(missing),
        "mismatches": mismatches,
        "all_exact": bool(checked == len(objects) and matches == checked
                          and size_matches == checked and len(extra) == 0 and len(missing) == 0),
    }


def verify_local_raw_manifest() -> dict:
    """Independently recompute SHA-256 for every local raw manifest entry."""
    lm_path = ACQ / "local_raw_manifest_private.json"
    acq = json.loads(ACQ_RECEIPT.read_text())
    if not lm_path.is_file():
        raise RuntimeError("private local raw manifest missing")
    manifest_sha = sha256_file(lm_path)
    manifest = json.loads(lm_path.read_text())
    objects = manifest.get("objects", [])
    hashed = hash_tree_against_manifest(objects, RAW)
    result = {
        "manifest_path_private": str(lm_path),
        "manifest_sha256": manifest_sha,
        "manifest_sha_matches_acquisition_receipt": bool(
            manifest_sha == acq.get("local_raw_manifest_sha256")),
        **hashed,
        "all_pass": bool(hashed["all_exact"] and len(objects) == 436
                         and hashed["total_bytes"] == int(manifest.get("total_bytes", 0))
                         and manifest_sha == acq.get("local_raw_manifest_sha256")),
    }
    return result


def audit_official_model_semantics() -> dict:
    """Static official-source/checkpoint metadata audit; no dataset inference."""
    import torch
    cbramod_root = WORKTREE.parent / "working/CBraMod"
    labram_root = WORKTREE.parents[1] / "LaBraM"
    cbramod_ckpt = WORKTREE.parent / "weights/cbramod/pretrained_weights.pth"
    labram_ckpt = labram_root / "checkpoints/labram-base.pth"
    cbra_src = (cbramod_root / "models/cbramod.py").read_text()
    criss_src = (cbramod_root / "models/criss_cross_transformer.py").read_text()
    labram_src = (labram_root / "modeling_finetune.py").read_text()
    labram_utils = (labram_root / "utils.py").read_text()
    m = re.search(r"standard_1020\s*=\s*(\[.*?\])\s*\n", labram_utils, re.S)
    standard_1020 = ast.literal_eval(m.group(1)) if m else []
    cb_state = torch.load(cbramod_ckpt, map_location="cpu", weights_only=True)
    cbra_pos_shape = tuple(cb_state["patch_embedding.positional_encoding.0.weight"].shape)
    import argparse
    import torch as _torch
    with _torch.serialization.safe_globals([
        argparse.Namespace,
        (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
        np.dtype, np.dtypes.Float64DType, np.dtypes.Float32DType,
    ]):
        obj = _torch.load(labram_ckpt, map_location="cpu", weights_only=True)
    state = obj["model"]
    lab_pos_shape = tuple(state["student.pos_embed"].shape)
    lab_time_shape = tuple(state["student.time_embed"].shape)
    vocab_indices = {}
    for mname, channels in MONTAGES.items():
        missing = [c for c in channels if c not in standard_1020]
        indices = [standard_1020.index(c) + 1 for c in channels if c in standard_1020]
        vocab_indices[mname] = {
            "missing_in_standard_1020": missing,
            "all_present": not missing,
            "max_input_chan_index": max(indices) if indices else None,
            "within_pos_embed_128_supported": bool(indices and max(indices) <= 128),
        }
    return {
        "cbramod_revision": __import__("subprocess").check_output(
            ["git", "-C", str(cbramod_root), "rev-parse", "HEAD"], text=True).strip(),
        "labram_revision": __import__("subprocess").check_output(
            ["git", "-C", str(labram_root), "rev-parse", "HEAD"], text=True).strip(),
        "cbramod_checkpoint_sha256": sha256_file(cbramod_ckpt),
        "labram_checkpoint_sha256": sha256_file(labram_ckpt),
        "cbramod_without_channel_identity_embedding": bool(
            "def forward(self, x, mask=None)" in cbra_src and "input_chans" not in cbra_src),
        "cbramod_positional_kernel_shape": list(cbra_pos_shape),
        "cbramod_channel_axis_mixed_in_attention": bool(
            "xs = x[:, :, :, :patch_size // 2]" in criss_src and "xt = x[:, :, :, patch_size // 2:]" in criss_src),
        "cbramod_variable_channel_count_supported_by_architecture": True,
        "labram_uses_channel_identity_pos_embed": bool(
            "self.pos_embed[:, input_chans]" in labram_src),
        "labram_pos_embed_shape": list(lab_pos_shape),
        "labram_time_embed_shape": list(lab_time_shape),
        "labram_standard_1020_count": len(standard_1020),
        "labram_candidate_channel_indices": vocab_indices,
        "notes": [
            "CBraMod has no per-electrode identity embedding; channel axis is mixed by CrissCross attention and a channel-axis positional convolution. Any reduced/reordered montage is a new feature-extraction contract.",
            "LaBraM selects learned electrode positional embeddings by explicit input_chans indices (standard_1020). Input tensor order must match input_chans exactly; candidate montages use valid indices <=128 and all labels exist in standard_1020.",
        ],
    }


def build_session_row(session_dir: Path, montage_audit: dict, bold_motion: dict,
                      trigger_sidecar: dict, timing: dict, trigger_clusters: dict,
                      c0_counts: dict, p4b_style_timing: bool) -> dict:
    sub = session_dir.parent.name
    ses = session_dir.name
    pnts = timing["_pnts"]
    cuts = timing["_cuts"]
    support = {}
    for label, margin in MARGINS.items():
        support[label] = compute_temporal_support(
            {int(k): float(v) for k, v in timing["ordinal_to_latency"].items()},
            pnts, cuts, margin,
        )
    # Fragmented support rule audit (outcome-blind, metadata only)
    frag = {}
    for label in MARGINS:
        blocks = support[label]["blocks"]
        support_frames = select_fragmented_support_120(blocks)
        entries = {"support_120_frames_private": support_frames}
        if support_frames is not None:
            adj = adjacency_metrics(support_frames)
            nested = select_nested_40(support_frames, 0.5)
            entries.update({
                "support_120_adjacency": {k: v for k, v in adj.items() if k != "block_lengths"},
                "support_120_block_lengths_private": adj["block_lengths"],
                "nested_40_q0p5_adjacency": {
                    k: v for k, v in adjacency_metrics(nested).items() if k != "block_lengths"},
                "ar1_effective_n_illustrative": {
                    "rho_0": ar1_effective_n(support_frames, 0.0),
                    "rho_0p3": ar1_effective_n(support_frames, 0.3),
                    "rho_0p6": ar1_effective_n(support_frames, 0.6),
                },
            })
        frag[label] = entries
    row = {
        "subject": sub,
        "session": ses,
        "channel_montage": montage_audit,
        "bold_motion": bold_motion,
        "trigger_sidecar": {k: v for k, v in trigger_sidecar.items() if k != "rows"},
        "trigger_clusters": trigger_clusters,
        "timing": {k: v for k, v in timing.items()
                   if not k.startswith("_") and k not in ("retained_events",)},
        "c0_volume_counts": c0_counts,
        "c0_policy_status": "count_consistent_only_not_independently_established",
        "p4b_original_timing_logic_valid": bool(p4b_style_timing),
        "timing_mapping_valid_independent": bool(timing["_timing_valid"]),
        "temporal_support": {
            label: {k: v for k, v in s.items()
                    if k not in ("valid_ordinals", "blocks")}
            | {"blocks_private": s["blocks"]}
            for label, s in support.items()
        },
        "fragmented_support_design_audit": frag,
    }
    return row


def summarize_distribution(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    a = np.asarray(values, dtype=np.float64)
    return {
        "n": int(len(a)),
        "min": float(a.min()),
        "p25": float(np.percentile(a, 25)),
        "median": float(np.median(a)),
        "p75": float(np.percentile(a, 75)),
        "max": float(a.max()),
        "mean": float(a.mean()),
    }


def participant_eligible_set(rows: list[dict], predicate) -> tuple[list[str], dict]:
    by_sub = collections.defaultdict(list)
    for r in rows:
        by_sub[r["subject"]].append(r)
    eligible = []
    chosen = {}
    for sub, rs in sorted(by_sub.items()):
        ok = sorted([r for r in rs if predicate(r)],
                    key=lambda x: x["session"])
        if ok:
            eligible.append(sub)
            chosen[sub] = ok[0]["session"]
    return eligible, chosen


def build_public_summary(rows: list[dict], integrity: dict, model_semantics: dict,
                         original_receipt: dict, elapsed: float) -> dict:
    # Channel/montage
    montage_summary = {}
    by_sub_channels: dict[str, list[tuple[str, set[str]]]] = collections.defaultdict(list)
    for r in rows:
        by_sub_channels[r["subject"]].append((
            r["session"],
            {str(x).upper() for x in r["channel_montage"]["channel_names_private"]},
        ))
    for mname, channels in MONTAGES.items():
        sess_complete = [r for r in rows if r["channel_montage"]["montages"][mname]["complete"]]
        eligible_parts, chosen = participant_eligible_set(
            rows, lambda r, m=mname: r["channel_montage"]["montages"][m]["complete"])
        missing_session = collections.Counter()
        for r in rows:
            for c in r["channel_montage"]["montages"][mname]["missing_channels"]:
                missing_session[c] += 1
        union_participants = 0
        union_missing_participants = collections.Counter()
        for sub, sess_list in by_sub_channels.items():
            union = set().union(*[av for _, av in sess_list])
            miss = [c for c in channels if c not in union]
            if miss:
                for c in miss:
                    union_missing_participants[c] += 1
            else:
                union_participants += 1
        montage_summary[mname] = {
            "n_channels": len(channels),
            "sessions_complete": len(sess_complete),
            "participants_complete": len(eligible_parts),
            "participants_complete_any_single_run": len(eligible_parts),
            "participants_all_channels_in_union_of_sessions": union_participants,
            "participant_union_missing_channel_counts": dict(
                union_missing_participants.most_common()),
            "first_eligible_session_index_histogram": {
                str(int(ses_name.split("-")[-1])): int(count)
                for ses_name, count in sorted(collections.Counter(chosen.values()).items())
            },
            "missing_channel_session_counts": dict(missing_session.most_common()),
        }
    # Timing audit counts
    invalid_duration_sessions = sum(
        1 for r in rows if any("invalid_duration" in x for x in r["timing"]["issues"]))
    residual_constant = sum(
        1 for r in rows if r["timing"]["residual_consistent_constant_crop"])
    trigger_valid = sum(1 for r in rows if r["trigger_clusters"].get("valid"))
    sidecar_present = sum(1 for r in rows if r["trigger_sidecar"]["json_count"] == 2
                          and r["trigger_sidecar"]["tsv_count"] == 2)
    c0_counts_ok = sum(1 for r in rows if all(v == 288 for v in r["c0_volume_counts"].values()))
    timing_valid = sum(1 for r in rows if r["timing_mapping_valid_independent"])
    p4b_logic_valid = sum(1 for r in rows if r["p4b_original_timing_logic_valid"])
    timing_fail_counts = collections.Counter()
    for r in rows:
        if not r["timing_mapping_valid_independent"]:
            t = r["timing"]
            if not t["urevent_ok"]:
                timing_fail_counts["urevent_r128_structure"] += 1
            if not t["link_ok"]:
                timing_fail_counts["event_urevent_link_duplicate"] += 1
            if not t["order_ok"]:
                timing_fail_counts["retained_event_order"] += 1
            if not t["residual_consistent_constant_crop"]:
                timing_fail_counts["boundary_reconstruction_residual_inconsistent"] += 1
            if not r["trigger_clusters"].get("valid"):
                timing_fail_counts["trigger_sidecar_clock_or_cluster"] += 1
            if not (r["bold_motion"]["bold_ok"] and r["bold_motion"]["motion_ok"]):
                timing_fail_counts["bold_or_motion_meta"] += 1
    # Temporal support aggregate by margin
    temporal_summary = {}
    for label in MARGINS:
        totals = [r["temporal_support"][label]["valid_total_frames"] for r in rows]
        maxblk = [r["temporal_support"][label]["longest_contiguous_block"] for r in rows]
        nblocks = [r["temporal_support"][label]["n_blocks"] for r in rows]
        temporal_summary[label] = {
            "margin_seconds": MARGINS[label],
            "valid_total_frames_distribution": summarize_distribution(totals),
            "longest_block_frames_distribution": summarize_distribution(maxblk),
            "n_blocks_distribution": summarize_distribution(nblocks),
            "sessions_valid_total_ge_40": sum(x >= 40 for x in totals),
            "sessions_valid_total_ge_120": sum(x >= 120 for x in totals),
            "sessions_longest_block_ge_40": sum(x >= 40 for x in maxblk),
            "sessions_longest_block_ge_120": sum(x >= 120 for x in maxblk),
            "participants_fragmented_ge_120": len(participant_eligible_set(
                rows, lambda r, l=label: r["temporal_support"][l]["fragmented_support_ge_120"])[0]),
            "participants_contiguous_ge_120": len(participant_eligible_set(
                rows, lambda r, l=label: r["temporal_support"][l]["contiguous_support_ge_120"])[0]),
        }
    # Strict timing session support summaries (anonymized aggregate only)
    strict_rows = [r for r in rows if r["timing_mapping_valid_independent"]]
    strict_summary = {}
    for label in MARGINS:
        strict_summary[label] = {
            "n_sessions": len(strict_rows),
            "valid_total_frames": sorted(r["temporal_support"][label]["valid_total_frames"]
                                         for r in strict_rows),
            "longest_block_frames": sorted(r["temporal_support"][label]["longest_contiguous_block"]
                                           for r in strict_rows),
            "n_blocks": sorted(r["temporal_support"][label]["n_blocks"] for r in strict_rows),
            "sessions_valid_total_ge_120": sum(
                r["temporal_support"][label]["fragmented_support_ge_120"] for r in strict_rows),
            "sessions_longest_block_ge_120": sum(
                r["temporal_support"][label]["contiguous_support_ge_120"] for r in strict_rows),
        }
    # Montage + strict timing + temporal joint counts
    joint = {}
    combos = [
        ("montage19_only", lambda r: r["channel_montage"]["montages"]["standard_10_20_19"]["complete"]),
        ("strict_timing_only", lambda r: r["timing_mapping_valid_independent"]),
        ("montage19_and_strict_timing",
         lambda r: r["channel_montage"]["montages"]["standard_10_20_19"]["complete"]
         and r["timing_mapping_valid_independent"]),
    ]
    for label in MARGINS:
        combos.append((f"montage19_and_strict_timing_and_fragmented_120_{label}",
                       lambda r, l=label: r["channel_montage"]["montages"]["standard_10_20_19"]["complete"]
                       and r["timing_mapping_valid_independent"]
                       and r["temporal_support"][l]["fragmented_support_ge_120"]))
        combos.append((f"montage19_and_strict_timing_and_contiguous_120_{label}",
                       lambda r, l=label: r["channel_montage"]["montages"]["standard_10_20_19"]["complete"]
                       and r["timing_mapping_valid_independent"]
                       and r["temporal_support"][l]["contiguous_support_ge_120"]))
    for name, pred in combos:
        parts, chosen = participant_eligible_set(rows, pred)
        joint[name] = {
            "participants": len(parts),
            "sessions": sum(1 for r in rows if pred(r)),
            "sufficient_min20_min10eval": bool(len(parts) >= MIN_PARTICIPANTS
                                               and len(parts) - 10 >= MIN_EVALUATION),
        }
    # Fragmented design structural audit on diagnostic runs with >=120 valid
    # frames (explicitly includes timing-invalid diagnostic supports; reported
    # separately and not protocol eligibility).
    frag_audit = {}
    for label in MARGINS:
        entries = []
        for r in rows:
            if r["temporal_support"][label]["fragmented_support_ge_120"]:
                fa = r["fragmented_support_design_audit"][label]
                if "support_120_adjacency" in fa:
                    entries.append(fa)
        if entries:
            frag_audit[label] = {
                "n_runs_diagnostic": len(entries),
                "n_selected_blocks": summarize_distribution(
                    [e["support_120_adjacency"]["n_selected_blocks"] for e in entries]),
                "adjacent_lag1_pairs": summarize_distribution(
                    [e["support_120_adjacency"]["adjacent_lag1_pairs"] for e in entries]),
                "adjacent_fraction": summarize_distribution(
                    [e["support_120_adjacency"]["adjacent_fraction"] for e in entries]),
                "max_gap_frames": summarize_distribution(
                    [e["support_120_adjacency"]["max_gap_frames"] for e in entries]),
                "ar1_effective_n_rho0p3": summarize_distribution(
                    [e["ar1_effective_n_illustrative"]["rho_0p3"] for e in entries]),
                "ar1_effective_n_rho0p6": summarize_distribution(
                    [e["ar1_effective_n_illustrative"]["rho_0p6"] for e in entries]),
                "note": "Illustrative AR(1) n_eff uses selected frame ordinals only; no BOLD/target signal or outcome was read.",
            }
    feasible_montage = max(montage_summary[m]["participants_complete"] for m in CANDIDATE_MONTAGES)
    feasible_joint = max(joint[n]["participants"] for n in joint if "and_strict_timing" in n)
    verdict = "INFEASIBLE_UNDER_FROZEN_ELIGIBILITY" if (
        feasible_montage < MIN_PARTICIPANTS or feasible_joint < MIN_PARTICIPANTS
    ) else "FEASIBLE_FOR_REVIEW"
    integrity_public = {
        k: v for k, v in integrity.items()
        if k not in ("manifest_path_private", "mismatches")
    }
    integrity_public["mismatch_count"] = len(integrity.get("mismatches", []))
    public = {
        "schema": "p4r-joint-eligibility-v1",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "base_commit": __import__("subprocess").check_output(
            ["git", "-C", str(WORKTREE), "rev-parse", "HEAD"], text=True).strip(),
        "script_sha256": sha256_file(Path(__file__)),
        "independent_file_integrity": integrity_public,
        "channel_parity": {
            "sessions_set_chanlocs_exact_order_match_tsv": sum(
                1 for r in rows if r["channel_montage"]["set_chanlocs_exact_match_tsv_order"] is True),
            "sessions_units_uV_250hz": sum(
                1 for r in rows if r["channel_montage"]["metadata_uV_250hz"]),
            "sessions_total": len(rows),
        },
        "official_model_semantics": model_semantics,
        "montage_feasibility": {
            "universally_absent_from_official_cap": ["FT9", "FT10"],
            "candidate_montages": montage_summary,
            "max_candidate_participants": feasible_montage,
            "min_required_participants": MIN_PARTICIPANTS,
        },
        "timing_audit": {
            "original_p4b_reported_timing_valid_sessions": original_receipt.get(
                "summary", {}).get("timing_mapping_valid_sessions"),
            "independent_recreation_p4b_logic_valid_sessions": p4b_logic_valid,
            "corrected_strict_timing_valid_sessions": timing_valid,
            "corrected_strict_timing_valid_participants": len(participant_eligible_set(
                rows, lambda r: r["timing_mapping_valid_independent"])[0]),
            "residual_constant_across_retained_r128_sessions": residual_constant,
            "residual_median_samples_distribution": summarize_distribution(
                [r["timing"]["residual_median_samples"] for r in rows]),
            "residual_range_samples_distribution": summarize_distribution(
                [r["timing"]["residual_range_samples"] for r in rows]),
            "retained_r128_count_distribution": summarize_distribution(
                [r["timing"]["retained_r128_count"] for r in rows]),
            "boundary_start_marker_sessions": sum(
                1 for r in rows if r["timing"]["boundary_start_markers"] > 0),
            "boundary_issues_sessions": sum(
                1 for r in rows if not r["timing"]["boundary_valid"]),
            "boundary_invalid_duration_sessions": invalid_duration_sessions,
            "trigger_sidecar_present_two_copy_sessions": sidecar_present,
            "trigger_sidecar_valid_sessions": trigger_valid,
            "trigger_sidecar_error_sessions": sum(
                1 for r in rows if r["trigger_sidecar"].get("errors")),
            "c0_count_consistent_sessions": c0_counts_ok,
            "c0_established": False,
            "c0_status": "count_consistent_only_not_independently_established",
            "strict_failure_reason_session_counts": dict(timing_fail_counts.most_common()),
        },
        "temporal_support_feasibility": {
            "margins": MARGINS,
            "preprocessing_edge_basis": {
                "highpass_0p5hz_fir_length_200hz_samples": HIGH_PASS_FILTER_LENGTH_200,
                "zero_phase_half_length_seconds": HIGH_PASS_HALF_SECONDS,
                "timing_tolerance_seconds": TIMING_TOLERANCE_SECONDS,
                "resample_rounding_guard_seconds": RESAMPLE_ROUND_GUARD_SECONDS,
            },
            "all_runs_conditioned_on_boundary_cuts": temporal_summary,
            "strict_timing_valid_sessions_only": strict_summary,
            "fragmented_design_structural_audit_diagnostic_runs": frag_audit,
        },
        "joint_eligibility": {
            "table": joint,
            "min_required_participants": MIN_PARTICIPANTS,
            "min_required_evaluation": MIN_EVALUATION,
            "verdict": verdict,
            "stop_required_before_any_revised_experiment": True,
            "role_assignment_executed": False,
            "target_extraction_executed": False,
            "feature_extraction_executed": False,
            "scientific_fitting_executed": False,
            "outcome_scoring_executed": False,
            "gpu_jobs_launched": 0,
        },
        "resource": {
            "wall_seconds": round(elapsed, 3),
            "process_max_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            "audit_cpu_core_hours_cap": 2.0,
            "note": "CPU-only metadata/header/event/hash audit; no new data transfer, GPU job, feature/target extraction, fitting or outcome scoring.",
        },
    }
    return public


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-integrity", action="store_true",
                        help="skip full SHA-256 verification (tests only; not for production run)")
    args = parser.parse_args()
    start = time.monotonic()
    original_receipt = json.loads(ORIGINAL_QUAL.read_text()) if ORIGINAL_QUAL.is_file() else {}
    events = []
    # Independent full raw-file integrity verification.
    if args.skip_integrity:
        integrity = {"all_pass": None, "skipped": True}
    else:
        integrity = verify_local_raw_manifest()
        if not integrity["all_pass"]:
            raise RuntimeError("independent SHA-256 integrity verification failed")
    # Official model semantics/static source + checkpoint metadata audit.
    model_semantics = audit_official_model_semantics()
    # MNE filter parameter sanity check (no data inference).
    import mne
    filt = mne.filter.create_filter(np.zeros(4000), RATE_TARGET, 0.5, None, verbose="ERROR")
    if len(filt) != HIGH_PASS_FILTER_LENGTH_200:
        raise AssertionError(f"MNE high-pass filter length changed: {len(filt)}")
    sessions = sorted((RAW / "preproc_data").glob("sub-*/ses-*"))
    if len(sessions) != EXPECTED_SESSIONS:
        raise RuntimeError(f"unexpected session count {len(sessions)}")
    rows = []
    for idx, session_dir in enumerate(sessions, 1):
        sub = session_dir.parent.name
        ses = session_dir.name
        parsed = parse_session_set(session_dir)
        montage_audit = channel_montage_audit(session_dir, parsed["chanlocs_labels"])
        bold_motion = audit_bold_motion(session_dir)
        sidecar = parse_trigger_sidecars(session_dir)
        boundary = boundary_analysis(parsed["events"], parsed["pnts"])
        timing_core = analyze_r128_timing(parsed["events"], parsed["urevent"],
                                          parsed["srate"], boundary)
        urev_lats = [float(u["latency"]) for u in parsed["urevent"] if u.get("type") == "R128"]
        clusters = trigger_cluster_analysis(sidecar["rows"], urev_lats, parsed["srate"])
        trigger_ok = bool(clusters.get("valid") and not sidecar["errors"])
        c0_counts = {
            "bold_volumes": bold_motion["volumes"],
            "motion_rows": bold_motion["motion_rows"],
            "trigger_clusters": clusters.get("clusters"),
            "urevent_r128": timing_core["urevent_r128_count"],
        }
        p4b_style_timing = bool(
            timing_core["urevent_r128_count"] == 288
            and timing_core["urevent_r128_unique"] is True
            and timing_core["link_ok"] and timing_core["order_ok"]
            and boundary["valid"] and trigger_ok
            and timing_core["retained_r128_count"] > 0
            and bold_motion["bold_ok"] and bold_motion["motion_ok"]
            and all(v == 288 for v in c0_counts.values())
        )
        independent_timing_valid = bool(
            timing_core["urevent_ok"] and timing_core["link_ok"] and timing_core["order_ok"]
            and boundary["valid"] and timing_core["residual_consistent_constant_crop"]
            and trigger_ok and bold_motion["bold_ok"] and bold_motion["motion_ok"]
            and all(v == 288 for v in c0_counts.values())
        )
        timing = dict(timing_core)
        timing["boundary_valid"] = boundary["valid"]
        timing["boundary_issues"] = boundary["issues"]
        timing["boundary_start_markers"] = boundary["start_marker_count"]
        timing["trigger_sidecar_ok"] = trigger_ok
        timing["_pnts"] = parsed["pnts"]
        timing["_cuts"] = boundary["cuts_raw_coordinate"]
        timing["_timing_valid"] = independent_timing_valid
        row = build_session_row(session_dir, montage_audit, bold_motion, sidecar,
                                timing, clusters, c0_counts, p4b_style_timing)
        rows.append(row)
        if idx % 5 == 0 or idx == len(sessions):
            print(f"audited {idx}/{len(sessions)} sessions; strict timing valid="
                  f"{sum(r['timing_mapping_valid_independent'] for r in rows)}", flush=True)
    public = build_public_summary(rows, integrity, model_semantics, original_receipt,
                                  time.monotonic() - start)
    private_payload = {
        "schema": "p4r-diagnostics-private-v1",
        "created_utc": public["created_utc"],
        "sessions": rows,
        "integrity": integrity,
        "official_model_semantics": model_semantics,
    }
    write_json(PRIVATE_OUT, private_payload, mode=0o600)
    write_json(PUBLIC_OUT, public, mode=0o644)
    print(json.dumps({
        "verdict": public["joint_eligibility"]["verdict"],
        "montage19_participants": public["montage_feasibility"]["candidate_montages"][
            "standard_10_20_19"]["participants_complete"],
        "strict_timing_valid_sessions": public["timing_audit"][
            "corrected_strict_timing_valid_sessions"],
        "strict_timing_valid_participants": public["timing_audit"][
            "corrected_strict_timing_valid_participants"],
        "joint": public["joint_eligibility"]["table"],
        "wall_seconds": public["resource"]["wall_seconds"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"P4-R QUALIFICATION AUDIT FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
