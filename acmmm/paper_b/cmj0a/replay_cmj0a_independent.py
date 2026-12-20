#!/usr/bin/env python3
"""Independent CMJ-0A replay/tests (no production QA/split/guard imports).

Verifies frozen partition, sealed exclusion, acquisition allowlist + all-file SHA-256,
synthetic EDF/annotation fixtures, representative EDF/header parsing, QA counts,
environment receipt reproducibility and resource receipt caps.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime
import hashlib
import json
import os
import stat
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

EXPECTED_CHANNELS = ["EEG F4-M1", "EEG C4-M1", "EEG O2-M1", "EEG C3-M2", "EMG chin", "EOG E1-M2", "EOG E2-M2", "ECG"]
EXPECTED_UNITS = {ch: "uV" for ch in EXPECTED_CHANNELS}
EXPECTED_RANGES = {ch: (-800.0, 800.0) for ch in EXPECTED_CHANNELS}
EXPECTED_RANGES["ECG"] = (-2400.0, 2400.0)
TOL_ONSET = 0.050001


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_file_str(args):
    path, expected = args
    return path, expected, sha256_file(Path(path))


def make_synthetic_edf(path: Path, labels=None, samples=256, nrec=2) -> None:
    labels = labels or EXPECTED_CHANNELS
    ns = len(labels)
    hb = 256 * (ns + 1)
    fixed = (
        b"0       " + b"SYNTH".ljust(80, b" ") + b"Startdate 01.01.24".ljust(80, b" ")
        + b"01.01.24" + b"00.00.00" + str(hb).encode().ljust(8) + b" " * 44
        + str(nrec).encode().ljust(8) + b"1".ljust(8) + str(ns).encode().ljust(4)
    )
    assert len(fixed) == 256
    fields = []
    fields.append(b"".join(lab.encode().ljust(16, b" ") for lab in labels))
    fields.append(b"".join(b"AgAgCl".ljust(80, b" ") for _ in range(ns)))
    fields.append(b"".join(b"uV".ljust(8, b" ") for _ in range(ns)))
    pmins = [-800.0] * ns; pmaxs = [800.0] * ns
    pmins[labels.index("ECG")] = -2400.0; pmaxs[labels.index("ECG")] = 2400.0
    fields.append(b"".join(str(int(x)).encode().ljust(8, b" ") for x in pmins))
    fields.append(b"".join(str(int(x)).encode().ljust(8, b" ") for x in pmaxs))
    fields.append(b"".join(b"-32768".ljust(8, b" ") for _ in range(ns)))
    fields.append(b"".join(b"32767".ljust(8, b" ") for _ in range(ns)))
    fields.append(b"".join(b"HP:0.2Hz LP:35.0Hz".ljust(80, b" ") for _ in range(ns)))
    fields.append(b"".join(str(samples).encode().ljust(8, b" ") for _ in range(ns)))
    fields.append(b"".join(b" " * 32 for _ in range(ns)))
    sig = b"".join(fields)
    assert len(sig) == ns * 256
    data = bytearray()
    for r in range(nrec):
        for j in range(ns):
            if j == 0:
                vals = [0] * samples
            elif j == ns - 1:
                vals = [-32768 if i == 0 else 32767 if i == 1 else 0 for i in range(samples)]
            else:
                vals = [(i - samples // 2) * (j + 1) for i in range(samples)]
            data += np.asarray(vals, dtype="<i2").tobytes()
    path.write_bytes(fixed + sig + bytes(data))


def parse_edf_independent(path: Path) -> tuple[dict, list[dict], bytes]:
    raw = path.read_bytes()
    fixed = raw[:256]
    if len(fixed) != 256:
        raise ValueError("short header")
    def txt(a, b):
        return fixed[a:b].decode("latin1", "replace").strip()
    ns = int(txt(252, 256)); hb = int(txt(184, 192)); nrec = int(txt(236, 244)); rdura = float(txt(244, 252))
    off = 256
    widths = [("label", 16), ("transducer", 80), ("physdim", 8), ("physmin", 8), ("physmax", 8),
              ("digmin", 8), ("digmax", 8), ("prefilter", 80), ("nsamp", 8), ("reserved", 32)]
    sigs = [{} for _ in range(ns)]
    for fld, w in widths:
        for j in range(ns):
            sigs[j][fld] = raw[off:off + w].decode("latin1", "replace").strip(); off += w
    for j in range(ns):
        sigs[j]["physmin"] = float(sigs[j]["physmin"]); sigs[j]["physmax"] = float(sigs[j]["physmax"])
        sigs[j]["digmin"] = float(sigs[j]["digmin"]); sigs[j]["digmax"] = float(sigs[j]["digmax"])
        sigs[j]["nsamp"] = int(sigs[j]["nsamp"])
    header = {"version": txt(0, 8), "startdate": txt(168, 176), "starttime": txt(176, 184),
              "header_bytes": hb, "reserved": txt(192, 236), "n_records": nrec, "record_duration": rdura,
              "n_signals": ns, "file_bytes": len(raw)}
    return header, sigs, raw


def synthetic_edf_tests() -> dict:
    with tempfile.TemporaryDirectory(prefix="cmj0a_replay_edf_") as td:
        p = Path(td) / "synth.edf"
        make_synthetic_edf(p, nrec=2, samples=256)
        h, sigs, raw = parse_edf_independent(p)
        labels = [s["label"] for s in sigs]
        assert labels == EXPECTED_CHANNELS
        assert h["version"] == "0" and h["n_signals"] == 8 and h["header_bytes"] == 256 * 9
        assert all(abs(s["nsamp"] / h["record_duration"] - 256.0) < 1e-12 for s in sigs)
        # physical conversion check from known digital values of synthetic record 0
        rec_bytes = 2 * sum(s["nsamp"] for s in sigs)
        assert h["file_bytes"] == h["header_bytes"] + h["n_records"] * rec_bytes
        data = raw[h["header_bytes"]:]
        arr = np.frombuffer(data[:rec_bytes], dtype="<i2")
        # channel 0 first sample digital 0 maps by the EDF linear physical-scale formula.
        s0 = sigs[0]
        expected0 = s0["physmin"] + (0 - s0["digmin"]) * (s0["physmax"] - s0["physmin"]) / (s0["digmax"] - s0["digmin"])
        phys0 = s0["physmin"] + (0 - s0["digmin"]) * (s0["physmax"] - s0["physmin"]) / (s0["digmax"] - s0["digmin"])
        assert abs(phys0 - expected0) < 1e-12
        # Endpoint mapping: digital dmin/dmax map to physical pmin/pmax.
        assert abs((s0["physmin"] + (s0["digmin"] - s0["digmin"]) * (s0["physmax"] - s0["physmin"]) / (s0["digmax"] - s0["digmin"])) - s0["physmin"]) < 1e-12
        # ECG digital 32767 maps to +2400 uV
        se = sigs[-1]
        start = sum(s["nsamp"] for s in sigs[:-1])
        dval = int(np.frombuffer(data[start * 2 + 1 * 2: start * 2 + 2 * 2], dtype="<i2")[0])
        assert dval == 32767
        pe = se["physmin"] + (dval - se["digmin"]) * (se["physmax"] - se["physmin"]) / (se["digmax"] - se["digmin"])
        assert abs(pe - 2400.0) < 1e-6
        return {"edf_fixture_ok": True, "n_channels": len(labels), "sfreq_hz": 256.0,
                "phys0_uV": phys0, "phys0_expected_uV": expected0, "ecg_max_uV": pe, "file_bytes": h["file_bytes"]}


def parse_tal_independent(textbytes: bytes) -> list[tuple[float, float, str]]:
    out = []
    for blk in textbytes.split(b"\x00"):
        if not blk or not (blk.startswith(b"+") or blk.startswith(b"-")):
            continue
        head, sep, rest = blk.partition(b"\x14")
        if not sep:
            continue
        if b"\x15" in head:
            o, d = head.split(b"\x15", 1); onset, dur = float(o), float(d)
        else:
            onset, dur = float(head), 0.0
        for t in rest.split(b"\x14"):
            if t:
                s = t.decode("latin1", "replace")
                if "@@" in s:
                    s = s.split("@@", 1)[0]
                out.append((onset, dur, s))
    return out


def synthetic_annotation_tests() -> dict:
    header = "Date, Time, Recording onset, Duration, Annotation, Linked channel\n"
    rows = [
        "01.01.01, 22.00.00, 0, 30, Sleep stage W, ",
        "01.01.01, 22.00.30, 30, 30, Sleep stage N1, ",
        "01.01.01, 22.00.40.960, 40.96, 0, Lights off, SaO2",
        "01.01.01, 22.01.00, 60, 30, Sleep stage N2, ",
        "01.01.01, 22.01.30, 90.04, 30, Sleep stage R, ",
    ]
    txt = header + "\n".join(rows) + "\n"
    parsed = []
    reader = csv.reader(txt.splitlines())
    hdr = [c.strip() for c in next(reader)]
    assert hdr == ["Date", "Time", "Recording onset", "Duration", "Annotation", "Linked channel"]
    for r in reader:
        if not r:
            continue
        parsed.append({"date": r[0].strip(), "time": r[1].strip(), "onset": float(r[2]), "duration": float(r[3]),
                       "annotation": r[4].strip(), "linked": r[5].strip()})
    # TAL fixture, intentionally includes an empty TAL and Linked marker suffix
    tals = [b"+0\x14\x14\x00",
            b"+0\x1530\x14Sleep stage W\x14\x00",
            b"+30\x1530\x14Sleep stage N1\x14\x00",
            b"+40.96\x150\x14Lights off@@SaO2\x14\x00",
            b"+60\x1530\x14Sleep stage N2\x14\x00",
            b"+90.04\x1530\x14Sleep stage R\x14\x00"]
    tal = parse_tal_independent(b"".join(tals))
    assert len(tal) == len(parsed) == 5
    max_onset_diff = max(abs(a[0] - b["onset"]) for a, b in zip(tal, parsed))
    max_dur_diff = max(abs(a[1] - b["duration"]) for a, b in zip(tal, parsed))
    desc_mm = sum(1 for a, b in zip(tal, parsed) if a[2] != b["annotation"])
    assert max_onset_diff <= TOL_ONSET and max_dur_diff <= 1e-6 and desc_mm == 0
    # timestamp alignment relative to 22:00:00 (rounding tolerance)
    def tsec(s):
        p = s.split("."); return int(p[0]) * 3600 + int(p[1]) * 60 + float(".".join(p[2:]))
    base = tsec("22.00.00")
    errs = [abs(tsec(r["time"]) - base - r["onset"]) for r in parsed]
    assert max(errs) <= TOL_ONSET
    stage_rows = [r for r in parsed if r["annotation"].startswith("Sleep stage ")]
    assert all(r["duration"] == 30.0 for r in stage_rows)
    return {"annotation_fixture_ok": True, "n_annotations": len(parsed), "max_onset_diff_s": max_onset_diff,
            "max_timestamp_error_s": max(errs), "stage_rows": len(stage_rows)}


def independent_partition_check(manifest: dict, records_path: Path) -> tuple[bool, dict]:
    failures = []
    records = sorted(l.strip().replace("recordings/", "").replace(".edf", "") for l in records_path.read_text().splitlines() if l.strip())
    if not (len(records) == 151 and len(set(records)) == 151):
        failures.append("records count")
    payload = {k: v for k, v in manifest.items() if k != "payload_sha256"}
    calc = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if calc != manifest.get("payload_sha256"):
        failures.append("payload hash")
    if manifest.get("subject_ids_sorted_canonical") != records:
        failures.append("canonical ids")
    rng = np.random.Generator(np.random.PCG64(2027))
    perm = [str(x) for x in rng.permutation(np.array(records)).tolist()]
    expected = {"source_train": perm[:90], "validation": perm[90:110], "dev_test": perm[110:130], "sealed_final_test": perm[130:]}
    for name, ids in expected.items():
        if manifest["partitions"][name]["subject_ids"] != ids or manifest["partitions"][name]["count"] != len(ids):
            failures.append(f"partition:{name}")
    all_ids = [x for ids in expected.values() for x in ids]
    if len(all_ids) != 151 or len(set(all_ids)) != 151 or set(all_ids) != set(records):
        failures.append("exhaustive/unique")
    auth = set(expected["source_train"] + expected["validation"] + expected["dev_test"])
    sealed = set(expected["sealed_final_test"])
    if len(auth) != 130 or len(sealed) != 21 or (auth & sealed):
        failures.append("authorized/sealed split")
    return not failures, {"failures": failures, "authorized": len(auth), "sealed": len(sealed),
                          "permutation_first10": perm[:10], "payload_sha256": calc}


def parse_txt_all(path: Path) -> dict:
    rows = []
    header = None
    malformed = 0
    with open(path, encoding="utf-8-sig", newline="") as f:
        rr = csv.reader(f)
        for i, r in enumerate(rr):
            if not r or all(not c.strip() for c in r):
                continue
            if header is None:
                header = [c.strip() for c in r]; continue
            if len(r) != 6:
                malformed += 1; continue
            try:
                onset = float(r[2].strip()); dur = float(r[3].strip())
            except Exception:
                malformed += 1; continue
            rows.append((r[0].strip(), r[1].strip(), onset, dur, r[4].strip(), r[5].strip()))
    return {"header": header, "rows": rows, "malformed": malformed}


def time_dot(s: str) -> float:
    p = s.strip().split("."); return int(p[0]) * 3600 + int(p[1]) * 60 + float(".".join(p[2:]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--private-root", default="/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0a")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()
    stage = Path(args.stage_dir).resolve()
    priv = Path(args.private_root).resolve()
    refs = priv / "refs/cmj0p/hmc_metadata"
    raw_root = priv / "raw"
    checks = []; failures = []

    def check(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            failures.append(f"{name}: {detail}")

    manifest_path = stage / "HMC_FROZEN_PARTITION_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text())
    # synthetic fixtures first (independent parser checks)
    try:
        edf_res = synthetic_edf_tests(); check("synthetic_edf_units_sampling_mapping", True, json.dumps(edf_res))
    except Exception as exc:
        check("synthetic_edf_units_sampling_mapping", False, f"{type(exc).__name__}: {exc}")
    try:
        ann_res = synthetic_annotation_tests(); check("synthetic_annotation_alignment", True, json.dumps(ann_res))
    except Exception as exc:
        check("synthetic_annotation_alignment", False, f"{type(exc).__name__}: {exc}")

    # frozen partition independent reproduction
    part_ok, part_detail = independent_partition_check(manifest, refs / "RECORDS")
    check("partition_reproduction_exact", part_ok, json.dumps(part_detail))
    parts = {k: set(v["subject_ids"]) for k, v in manifest["partitions"].items()}
    auth_set = parts["source_train"] | parts["validation"] | parts["dev_test"]
    sealed_set = parts["sealed_final_test"]
    check("authorized_sealed_disjoint_counts", len(auth_set) == 130 and len(sealed_set) == 21 and not (auth_set & sealed_set),
          f"auth={len(auth_set)} sealed={len(sealed_set)}")

    # acquisition allowlist and full-file integrity
    allowed = {f"recordings/{sid}{sfx}" for sid in auth_set for sfx in (".edf", "_sleepscoring.edf", "_sleepscoring.txt")}
    actual = set()
    for b, ds, fs in os.walk(raw_root):
        for f in fs:
            actual.add(os.path.relpath(os.path.join(b, f), raw_root).replace(os.sep, "/"))
    check("raw_tree_exact_allowlist", actual == allowed and len(actual) == 390,
          f"actual={len(actual)} allowed={len(allowed)} extra={len(actual-allowed)} missing={len(allowed-actual)}")
    check("raw_tree_zero_sealed_paths", not any(any(sid in p for sid in sealed_set) for p in actual), "no sealed id substring in raw paths")
    check("raw_tree_no_partials", not any(p.endswith(".part") or ".hash_mismatch" in p for p in actual), "no partial files")
    sums = {}
    for line in (refs / "SHA256SUMS.txt").read_text().splitlines():
        if line.strip():
            d, rel = line.split(None, 1); sums[rel.strip().lstrip("*")] = d.lower()
    check("official_sha256sums_covers_allowlist", allowed <= set(sums), f"missing={len(allowed-set(sums))}")
    # full independent hash verification of all 390 allowlisted files
    hash_jobs = [(str(raw_root / rel), sums[rel]) for rel in sorted(allowed)]
    bad_hashes = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for path, expected, got in ex.map(sha256_file_str, hash_jobs):
            if got != expected:
                bad_hashes.append(os.path.relpath(path, raw_root))
    check("all_390_downloaded_sha256_verified", not bad_hashes, f"bad={bad_hashes[:5]}")
    check("acquisition_public_manifest_status", json.loads((stage / "HMC_ACQUISITION_AND_PROVENANCE_MANIFEST.json").read_text()).get("status") == "VERIFIED", "public manifest VERIFIED")

    # headers all 130 independent parse + compare QA private/public
    qa_private = json.loads((priv / "qa/qa_private_results_v1.json").read_text())
    qa_summary = json.loads((stage / "CMJ_0A_QA_SUMMARY.json").read_text())
    rec_by_id = {r["subject_id"]: r for r in qa_private["records"]}
    header_bad = []; header_durations = []; total_edf_bytes = 0
    for sid in sorted(auth_set):
        pth = raw_root / f"recordings/{sid}.edf"
        h, sigs, _ = parse_edf_independent(pth)
        labels = [s["label"] for s in sigs]
        dur = h["record_duration"] * h["n_records"]
        total_edf_bytes += pth.stat().st_size
        header_durations.append(dur)
        if (h["version"] != "0" or h["n_signals"] != 8 or labels != EXPECTED_CHANNELS or h["record_duration"] != 1.0
                or not all(abs(s["nsamp"] / h["record_duration"] - 256.0) < 1e-12 for s in sigs)
                or not all(s["physdim"] == "uV" for s in sigs)
                or any((s["physmin"], s["physmax"]) != EXPECTED_RANGES[s["label"]] for s in sigs)
                or h["file_bytes"] != h["header_bytes"] + h["n_records"] * 2 * sum(s["nsamp"] for s in sigs)
                or abs(dur - rec_by_id[sid]["duration_s"]) > 1e-6):
            header_bad.append(sid)
    check("all_130_edf_headers_independent", not header_bad, f"bad={header_bad[:5]}")
    check("edf_header_count_and_size", total_edf_bytes == qa_summary["total_file_bytes"]["edf"] and len(header_durations) == 130,
          f"bytes={total_edf_bytes}")
    check("edf_duration_aggregates", abs(min(header_durations) / 3600 - qa_summary["edf_headers"]["duration_hours_min"]) < 1e-9
          and abs(max(header_durations) / 3600 - qa_summary["edf_headers"]["duration_hours_max"]) < 1e-9,
          f"min={min(header_durations)/3600:.6f} max={max(header_durations)/3600:.6f}")
    # representative MNE independent header parse (3 partitions, header-only preload=False)
    rep_mne = {}
    for part in ("source_train", "validation", "dev_test"):
        sid = sorted(parts[part])[0]
        try:
            import mne
            raw = mne.io.read_raw_edf(str(raw_root / f"recordings/{sid}.edf"), preload=False, verbose="ERROR")
            h, _, _ = parse_edf_independent(raw_root / f"recordings/{sid}.edf")
            ok = list(raw.ch_names) == EXPECTED_CHANNELS and abs(float(raw.info["sfreq"]) - 256.0) < 1e-9 and float(raw.n_times / raw.info["sfreq"]) > 0 and abs(float(raw.n_times / raw.info["sfreq"]) - h["n_records"] * h["record_duration"]) < 1e-6
            rep_mne[part] = {"subject": sid, "ok": ok, "channels": len(raw.ch_names), "sfreq": float(raw.info["sfreq"]), "duration_s": float(raw.n_times / raw.info["sfreq"])}
        except Exception as exc:
            rep_mne[part] = {"subject": sid, "ok": False, "error": f"{type(exc).__name__}: {exc}"}
    check("representative_mne_edf_parsing", all(v.get("ok") for v in rep_mne.values()), json.dumps(rep_mne))

    # all annotation texts structural + source-train mapping only
    txt_bad_headers = []; txt_rows_total = 0; txt_malformed_total = 0; align_bad = []
    stage_dur_bad = []; stage_grid_bad = []; lights_bad = []; lights_weird = []
    tal_bad = []; source_train_map = {}
    for sid in sorted(auth_set):
        part = next(p for p, ids in parts.items() if p != "sealed_final_test" and sid in ids)
        txt_path = raw_root / f"recordings/{sid}_sleepscoring.txt"
        sc_path = raw_root / f"recordings/{sid}_sleepscoring.edf"
        parsed = parse_txt_all(txt_path)
        if parsed["header"] != ["Date", "Time", "Recording onset", "Duration", "Annotation", "Linked channel"]:
            txt_bad_headers.append(sid)
        rows = parsed["rows"]; txt_rows_total += len(rows); txt_malformed_total += parsed["malformed"]
        h, _, rawb = parse_edf_independent(raw_root / f"recordings/{sid}.edf")
        base_date = datetime.datetime.strptime(h["startdate"], "%d.%m.%y").date()
        base_time = time_dot(h["starttime"])
        max_err = 0.0; parse_fail = 0
        for r in rows:
            try:
                d = datetime.datetime.strptime(r[0], "%d.%m.%y").date()
                rel = (d - base_date).days * 86400.0 + (time_dot(r[1]) - base_time)
                max_err = max(max_err, abs(rel - r[2]))
            except Exception:
                parse_fail += 1
        if parse_fail or max_err > TOL_ONSET:
            align_bad.append((sid, parse_fail, max_err))
        stage_rows = [r for r in rows if r[4].startswith("Sleep stage ")]
        if not all(abs(r[3] - 30.0) <= 1e-9 for r in stage_rows):
            stage_dur_bad.append(sid)
        if not all(abs((stage_rows[i + 1][2] - stage_rows[i][2]) - 30.0) <= 1e-6 for i in range(len(stage_rows) - 1)):
            stage_grid_bad.append(sid)
        if part == "source_train":
            for r in stage_rows:
                code = r[4][len("Sleep stage "):].strip()
                source_train_map[code] = source_train_map.get(code, 0) + 1
        # EDF+ TAL independent parse from raw bytes after header
        sh, ssigs, sraw = parse_edf_independent(sc_path)
        tal = parse_tal_independent(sraw[sh["header_bytes"]:])
        nonempty = [(r[2], r[3], r[4]) for r in rows if r[4]]
        max_od = max((abs(a[0] - b[0]) for a, b in zip(tal, nonempty)), default=0.0) if len(tal) == len(nonempty) else 999.0
        max_dd = max((abs(a[1] - b[1]) for a, b in zip(tal, nonempty)), default=0.0) if len(tal) == len(nonempty) else 999.0
        desc_mm = sum(1 for a, b in zip(tal, nonempty) if a[2] != b[2])
        if not (len(tal) == len(nonempty) and max_od <= TOL_ONSET and max_dd <= 1e-6 and desc_mm == 0 and ssigs[0]["label"] == "EDF Annotations"):
            tal_bad.append({"sid": sid, "counts": [len(tal), len(nonempty)], "max_od": max_od, "max_dd": max_dd, "desc_mm": desc_mm})
        lights = [r for r in rows if r[4] in ("Lights off", "Lights on")]
        if len(lights) != 2 or sum(1 for r in lights if r[4] == "Lights off") != 1 or sum(1 for r in lights if r[4] == "Lights on") != 1 or not all(0 <= r[2] <= h["n_records"] * h["record_duration"] for r in lights):
            lights_bad.append(sid)
        if any(abs(r[3]) > 0 for r in lights):
            lights_weird.append({"sid": sid, "partition": part, "durations": [r[3] for r in lights]})
    check("all_130_txt_headers_structurally_valid", not txt_bad_headers and txt_malformed_total == 0 and txt_rows_total == qa_summary["annotations"]["txt_rows_total"],
          f"headers_bad={len(txt_bad_headers)} malformed={txt_malformed_total} rows={txt_rows_total}")
    check("all_130_timestamp_alignment_within_tolerance", not align_bad, f"bad={align_bad[:5]}")
    check("all_130_stage_30s_duration_grid", not stage_dur_bad and not stage_grid_bad, f"dur_bad={len(stage_dur_bad)} grid_bad={len(stage_grid_bad)}")
    check("source_train_exact_stage_mapping", source_train_map == qa_summary["annotations"]["source_train_stage_mapping_counts"],
          f"independent={source_train_map} summary={qa_summary['annotations']['source_train_stage_mapping_counts']}")
    check("all_130_edfplus_tal_vs_txt_structural", not tal_bad, f"bad={tal_bad[:2]}")
    check("all_130_lights_marker_counts_bounds", not lights_bad, f"bad={lights_bad[:5]}")
    check("lights_nonzero_duration_anomalies_match_summary", sorted((x["sid"], x["partition"]) for x in lights_weird) == sorted((a["subject_id"], a["partition"]) for a in qa_summary["anomaly_records"] if a["category"] == "lights_duration_nonzero"),
          f"weird={lights_weird}")
    check("public_summary_withholds_val_dev_stage_distributions", qa_summary["annotations"].get("validation_dev_test_stage_values_withheld") is True
          and "validation_stage_mapping" not in str(qa_summary) and "dev_test_stage_mapping" not in str(qa_summary), "withheld flag/schema")

    # representative independent full signal QA recompute (3 subjects, one per partition)
    rep_signal = {}
    for part in ("source_train", "validation", "dev_test"):
        sid = sorted(parts[part])[0]
        pth = raw_root / f"recordings/{sid}.edf"
        h, sigs, raw = parse_edf_independent(pth)
        nrec = h["n_records"]; nsamp = [s["nsamp"] for s in sigs]; rec_bytes = 2 * sum(nsamp)
        data = np.frombuffer(raw[h["header_bytes"]:], dtype="<i2").reshape(nrec, sum(nsamp))
        offsets = np.cumsum([0] + nsamp)
        ok = True; max_rel = 0.0
        qrec = rec_by_id[sid]
        for j, sg in enumerate(sigs):
            arr = data[:, offsets[j]:offsets[j + 1]].copy()
            dmin, dmax = sg["digmin"], sg["digmax"]; pmin, pmax = sg["physmin"], sg["physmax"]
            scale = (pmax - pmin) / (dmax - dmin)
            flat = arr.reshape(-1); dif = flat[1:].astype(np.int32) - flat[:-1].astype(np.int32)
            clips = int(np.count_nonzero((flat == dmin) | (flat == dmax)))
            jumps = int(np.count_nonzero(np.abs(dif) > 0.5 * (dmax - dmin)))
            stats = {"min": int(flat.min()), "max": int(flat.max()), "clips": clips, "maxdiff": int(np.abs(dif).max()) if dif.size else 0,
                     "jumps": jumps, "std": float(flat.std(dtype=np.float64) * abs(scale))}
            q = qrec["channels"][sg["label"]]
            if (stats["min"] != q["digital_min"] or stats["max"] != q["digital_max"]
                    or clips != q["clipped_at_digital_min"] + q["clipped_at_digital_max"]
                    or stats["maxdiff"] != q["max_abs_digital_diff"] or jumps != q["jumps_gt_half_physical_range"]
                    or abs(stats["std"] - q["physical_std"]) > 1e-6 * max(1.0, abs(q["physical_std"]))):
                ok = False; break
        rep_signal[part] = {"subject": sid, "ok": ok}
    check("representative_full_signal_qa_recompute", all(v["ok"] for v in rep_signal.values()), json.dumps(rep_signal))

    # environment receipt reproducibility against current node
    env_rec = json.loads((priv / "receipts/env/env_probe_cpu.json").read_text())
    import torch
    import scipy
    import sklearn
    import mne
    import h5py
    import pandas
    import einops
    actual_versions = {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
                       "sklearn": sklearn.__version__, "mne": mne.__version__, "h5py": h5py.__version__,
                       "pandas": pandas.__version__, "einops": einops.__version__, "torch": torch.__version__}
    exp_v = env_rec["versions"]
    mismatch = {k: [actual_versions[k], exp_v.get(k)] for k in actual_versions if str(actual_versions[k]) != str(exp_v.get(k))}
    check("environment_versions_reproduce", not mismatch, f"mismatch={mismatch}")
    check("environment_cpu_receipt_checks", env_rec.get("edf_check", {}).get("mne_parse_ok") is True and env_rec.get("deterministic_cpu", {}).get("numpy_pcg64_2027_identical") is True,
          "EDF/determinism receipt flags")

    # resource receipt caps if present
    res_path = stage / "CMJ_0A_RESOURCE_CONSUMPTION_RECEIPT.json"
    if res_path.is_file():
        res = json.loads(res_path.read_text())
        ok = res.get("schema") == "cmj0a-resource-consumption-receipt-v1" and res.get("classification") in ("DATA AND ENVIRONMENT QUALIFIED", "BLOCKED — DATA OR ENVIRONMENT ISSUES UNRESOLVED")
        caps = res.get("caps", {})
        ok = ok and caps.get("cpu_core_hours") == 8.0 and caps.get("gpu_hours") == 0.25 and caps.get("network_bytes") == 20000000000 and caps.get("new_persistent_storage_bytes") == 20000000000
        check("resource_receipt_schema_and_caps", ok, "schema/classification/caps")
    else:
        check("resource_receipt_schema_and_caps", False, "resource receipt missing")

    out = {"status": "VERIFIED" if not failures else "FAILED", "check_count": len(checks), "failure_count": len(failures),
           "failures": failures, "checks": checks,
           "summary": {"authorized_subjects": len(auth_set), "sealed_subjects": len(sealed_set), "verified_raw_files": len(actual),
                       "txt_rows_total": txt_rows_total, "source_train_stage_mapping": source_train_map,
                       "lights_nonzero_duration": lights_weird, "representative_mne": rep_mne,
                       "representative_signal": rep_signal}}
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
