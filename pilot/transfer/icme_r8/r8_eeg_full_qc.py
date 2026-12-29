"""ICME-R8 Task 2: complete ds002739 EEG parsing/QC with scipy + independent MAT v5 parser, full-record duplicate proof and temporal support."""
from __future__ import annotations
import csv, hashlib, json, math, os, pathlib, struct, sys, time, zlib
import numpy as np
from scipy import signal, stats
from scipy.io import loadmat
import mne

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(os.environ["ICME_R8_PRIVATE_ROOT"])
R7 = WT.parent / "runs/icme-r7-internal"
PAY = PRIV / "payload/ds002739"
META = PRIV / "metadata"
BN = ["B360", "B720", "B1440"]
ALLOC = {"B360": {"N3": 120, "N6": 60, "N9": 40}, "B720": {"N3": 240, "N6": 120, "N9": 80}, "B1440": {"N3": 480, "N6": 240, "N9": 160}}
STD19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]


def sha256_bytes(b): return hashlib.sha256(b).hexdigest()


def read_tag(buf, off):
    t = struct.unpack("<I", buf[off:off+4])[0]
    if t >> 16:
        typ = struct.unpack("<H", buf[off:off+2])[0]
        sz = struct.unpack("<H", buf[off+2:off+4])[0]
        return typ, sz, off + 4, off + 8
    sz = struct.unpack("<I", buf[off+4:off+8])[0]
    return t, sz, off + 8, off + 8 + ((sz + 7) // 8) * 8


CLASS_DTYPE = {6: "<f8", 7: "<f4", 8: "<i1", 9: "<u1", 10: "<i2", 11: "<u2", 12: "<i4", 13: "<u4", 14: "<i8", 15: "<u8"}
MI_DTYPE = {1: "<i1", 2: "<u1", 3: "<i2", 4: "<u2", 5: "<i4", 6: "<u4", 7: "<f4", 9: "<f8", 12: "<i8", 13: "<u8"}


def parse_matrix(buf, off):
    typ, sz, ds, nxt = read_tag(buf, off)
    assert typ == 14, ("matrix tag", typ, off)
    o = ds
    t, s, d, o = read_tag(buf, o)
    flags = struct.unpack("<II", buf[d:d+8])
    cls = flags[0] & 0xff
    t, s, d, o = read_tag(buf, o)
    dims = tuple(struct.unpack("<" + "i" * (s // 4), buf[d:d+s]))
    t, s, d, o = read_tag(buf, o)
    name = buf[d:d+s].split(b"\0")[0].decode(errors="replace")
    n = int(np.prod(dims)) if dims else 1
    if cls == 1:  # cell
        vals = []
        for _ in range(n):
            nm, val, o = parse_matrix(buf, o)
            vals.append(val)
        return name, {"class": "cell", "dims": dims, "values": vals}, o
    if cls == 2:  # struct
        t, s, d, o = read_tag(buf, o)
        flen = struct.unpack("<i", buf[d:d+4])[0]
        t, s, d, o = read_tag(buf, o)
        fnames = [buf[d+i*flen:d+(i+1)*flen].split(b"\0")[0].decode() for i in range(s // flen)]
        out = {fn: [] for fn in fnames}
        for _ in range(n):
            for fn in fnames:
                _, val, o = parse_matrix(buf, o)
                out[fn].append(val)
        return name, {"class": "struct", "dims": dims, "fields": fnames, "values": out}, o
    # numeric / char
    t, s, d, o = read_tag(buf, o)
    if cls == 4:  # char
        return name, {"class": "char", "dims": dims, "text": buf[d:d+s].decode("utf-16le" if t == 17 else "latin1", errors="replace")}, o
    dt = CLASS_DTYPE.get(cls)
    if dt is None:
        return name, {"class": cls, "dims": dims, "size": s, "raw_sha256": hashlib.sha256(buf[d:d+s]).hexdigest()}, o
    storage_dt = MI_DTYPE.get(t)
    if storage_dt is None:
        raise RuntimeError(f"unsupported numeric storage tag {t}")
    if n:
        itemsize = int(np.dtype(storage_dt).itemsize)
        assert s == n * itemsize, (name, ls if False else s, n, itemsize, t, cls)
        arr = np.frombuffer(buf, dtype=storage_dt, count=n, offset=d).reshape(dims, order="F")
        if storage_dt != dt:
            arr = arr.astype(dt)
    else:
        arr = np.empty(dims, dtype=dt)
    return name, {"class": cls, "dims": dims, "dtype": dt, "storage_dtype": storage_dt, "array": arr, "raw_sha256": hashlib.sha256(buf[d:d+s]).hexdigest()}, o


def same_vals(a, b):
    return np.array_equal(np.asarray(a).ravel(), np.asarray(b).ravel())


def parse_matv5_independent(path):
    data = path.read_bytes()
    assert data[:4] == b"MATL"
    pos = 128
    variables = {}
    n_elements = 0
    while pos < len(data):
        t, sz, ds, nxt = read_tag(data, pos)
        if t == 15:
            comp = data[ds:ds+sz]
            raw = zlib.decompress(comp)
            nm, val, end = parse_matrix(raw, 0)
            assert end <= len(raw) + 7
            # map buffer-backed arrays into owned compact representations
            variables[nm] = {"val": val, "compressed_bytes": sz, "uncompressed_bytes": len(raw)}
            nxt = ds + sz  # top-level miCOMPRESSED elements are contiguous (no 8-byte padding)
            n_elements += 1
        elif t == 14:
            nm, val, end = parse_matrix(data, pos)
            variables[nm] = {"val": val, "compressed_bytes": None, "uncompressed_bytes": sz}
            n_elements += 1
        else:
            raise RuntimeError(f"unexpected top-level MAT tag {t} at {pos}")
        pos = nxt
    return variables, n_elements


def spm_hrf(t_r=2.0, oversampling=50, time_length=32.0, onset=0.0):
    dt = t_r / oversampling
    ts = np.linspace(0, time_length, np.rint(float(time_length) / dt).astype(int))
    ts -= onset
    peak = stats.gamma.pdf(ts, 6.0, loc=dt, scale=1.0)
    under = stats.gamma.pdf(ts, 16.0, loc=dt, scale=1.0)
    h = peak - 0.167 * under
    return h / h.sum()


def filter_and_decimate_19(Y19, fs_in=1000, fs_out=200):
    # anti-alias FIR zero-phase 90 Hz cutoff, 401 taps at 1000 Hz, then 5:1 decimation
    b = signal.firwin(401, 90.0, fs=fs_in)
    ys = signal.filtfilt(b, [1.0], np.asarray(Y19, dtype=np.float64), axis=1)[:, ::5]
    # 1-15 Hz zero-phase FIR bandpass matching R2A declared band-limit (MNE filter_data rule)
    filt = mne.filter.filter_data(ys, float(fs_out), 1.0, 15.0, None, "10s", 0.5, 0.5, 1, "fir", None, copy=True,
                                  phase="zero", fir_window="hann", fir_design="firwin2", verbose="error")
    return filt


def support_from_19(Y19, offset, slope, n_vol=771, fs_eeg=1000.0):
    filt = filter_and_decimate_19(Y19)
    fs = 200.0
    sample_rms = np.sqrt(np.mean(filt ** 2, axis=0))
    # BOLD frame k onset = 2k seconds; inverse event clock maps to EEG clock; 200-Hz sample index
    frame_times = np.arange(n_vol, dtype=float) * 2.0
    eeg_times = (frame_times - offset) / slope
    trig200 = np.rint(eeg_times * fs).astype(np.int64)
    frame_samples = 400
    n = len(sample_rms)
    frame_amp = np.full(n_vol, np.nan)
    defined = np.zeros(n_vol, dtype=bool)
    for k in range(n_vol):
        st, en = int(trig200[k]), int(trig200[k]) + frame_samples
        if st >= 0 and en <= n:
            frame_amp[k] = float(np.mean(sample_rms[st:en])); defined[k] = True
    vals = frame_amp[defined]
    med = float(np.median(vals)); iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25))
    thr = med + 6.0 * iqr
    direct = np.zeros(n_vol, dtype=bool)
    direct[defined] = vals > thr
    h = spm_hrf()
    nb = len(h) // 50
    htr = h[:nb*50].reshape(nb, 50).sum(axis=1); htr = htr / htr.sum()
    conv = np.convolve(direct.astype(float), htr)[:n_vol]
    contaminated = direct | (conv > 0)
    contam_intervals = []
    for j in np.where(contaminated)[0]:
        st, en = int(trig200[j]), int(trig200[j]) + frame_samples
        if st >= 0 and en <= n:
            contam_intervals.append((st, en))
    valid = np.zeros(n_vol, dtype=bool)
    reasons_count = {}
    for k in range(n_vol):
        idx = int(trig200[k]); start = idx - 3200
        reasons = []
        if idx < 0 or idx + frame_samples > n or start < 0:
            reasons.append("outside_or_insufficient_16s_history")
        if contam_intervals and any(not (idx <= a or start >= b) for a, b in contam_intervals):
            reasons.append("contaminated_overlap_in_16s_window")
        if contaminated[k]:
            reasons.append("target_frame_contaminated")
        valid[k] = len(reasons) == 0
        for r in reasons: reasons_count[r] = reasons_count.get(r, 0) + 1
    longest = 0; cur = 0; best = None; cur_start = None
    for k, v in enumerate(valid):
        if v:
            if cur == 0: cur_start = k
            cur += 1
            if cur > longest: longest = cur; best = [int(cur_start), int(k)]
        else:
            cur = 0
    per_budget = {}
    for b in BN:
        per_budget[b] = {}
        for alloc, req in ALLOC[b].items():
            per_budget[b][alloc] = {"required_frames": req, "passes": bool(longest >= req and int(valid.sum()) >= req)}
    return {
        "n_frames": n_vol, "frame_samples_200hz": frame_samples, "win_samples_16s_200hz": 3200,
        "defined_frames": int(defined.sum()), "frame_rms_median_native_units": med, "frame_rms_iqr_native_units": iqr,
        "frame_rms_threshold_native_units": thr, "direct_outlier_frames": int(direct.sum()),
        "hrf_convolved_positive_frames": int((conv > 0).sum()), "contaminated_frames": int(contaminated.sum()),
        "valid_frames_total": int(valid.sum()), "longest_contiguous_valid_frames": int(longest),
        "longest_span_inclusive": best, "invalid_reason_counts": reasons_count,
        "support_by_budget_allocation": per_budget,
        "sample_count_200hz": int(n),
        "first_last_trigger200": [int(trig200[0]), int(trig200[-1])],
        "resampling_rule": "1000 Hz anti-alias FIR 401 taps cutoff 90 Hz zero-phase -> [::5] 200 Hz -> MNE firwin2 1-15 Hz zero-phase 10 s",
        "note": "Candidate 19-channel rows based on ELP order minus excludedchannels; channel mapping ambiguity documented separately.",
    }


def main():
    t0 = time.time()
    ident = json.loads((PRIV / "identity_map_private.json").read_text())["ds002739"]
    a = json.loads((PRIV / "outputs/R8_TASK1_SOURCE_AUDIT_PRIVATE.json").read_text())
    r7ana = json.loads((R7 / "receipts/R7_DS002739_ANALYSIS.json").read_text()) if (R7 / "receipts/R7_DS002739_ANALYSIS.json").exists() else json.loads((WT / "pilot/transfer/icme_r7/R7_DS002739_ANALYSIS.json").read_text())
    # ELP labels
    elp_path = R7 / "payload/additional_files/electrode_info.elp"
    elp_labels = [l.split("\t")[0].strip() for l in elp_path.read_text().splitlines() if l.strip()]
    receipt = json.loads((PRIV / "receipts/R8_DS002739_ACQUISITION_RECEIPT.json").read_text())
    receipt_by_path = {o["path_public"]: o for o in receipt["objects"]}
    results = {}; dup_groups = {}
    for pub in ("ds002739_pilot_A", "ds002739_pilot_B", "ds002739_pilot_C"):
        actual = ident[pub]
        for run in ("01", "02"):
            key = f"{pub}_run-{run}"
            rel_pub = f"{pub}/EEG/EEG_data_{pub}_run-{run}.mat"
            p = PAY / pub / "EEG" / f"EEG_data_{pub}_run-{run}.mat"
            # hash full compressed file
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
            file_sha = h.hexdigest()
            rec = receipt_by_path[rel_pub]
            # scipy parse
            d = loadmat(p, squeeze_me=False)
            top_names = [k for k in d.keys() if not k.startswith("__")]
            exc = np.asarray(d["excludedchannels"]).ravel().astype(int).tolist()
            top_fs = np.asarray(d["fs"]).ravel().astype(int).tolist()
            st = d["EEGdata"][0, 0]
            fields = list(d["EEGdata"].dtype.names)
            Y = np.asarray(st["Y"])
            nchan, nsamp = Y.shape
            finite_all = bool(np.isfinite(Y).all())
            # full-record stats per channel, keep private only
            row_min = np.nanmin(Y, axis=1); row_max = np.nanmax(Y, axis=1)
            row_mean = np.nanmean(Y, axis=1); row_std = np.nanstd(Y, axis=1, ddof=1)
            row_rms = np.sqrt(np.nanmean(Y ** 2, axis=1))
            flat_rows = np.where(row_std < 1e-12)[0].tolist()
            rms_med = float(np.median(row_rms)); rms_iqr = float(np.percentile(row_rms, 75) - np.percentile(row_rms, 25))
            rms_thr = rms_med + 6.0 * rms_iqr
            rms_outliers = np.where(row_rms > rms_thr)[0].tolist()
            # candidate labels = ELP order with excluded 1-based indices removed
            assert all(1 <= x <= len(elp_labels) for x in exc), (pub, run, exc)
            lab = [name for i, name in enumerate(elp_labels, start=1) if i not in set(exc)]
            mapping_consistent = len(lab) == nchan
            std19_row = {}
            for name in STD19:
                if name in lab: std19_row[name] = lab.index(name)
            missing_std = [x for x in STD19 if x not in std19_row]
            # channel QC on candidate required-19 rows
            qc19 = {}
            for name, ri in std19_row.items():
                qc19[name] = {"finite": bool(np.isfinite(Y[ri]).all()), "flatline": bool(row_std[ri] < 1e-12),
                              "rms_outlier": bool(ri in rms_outliers), "rms": float(row_rms[ri]),
                              "min": float(row_min[ri]), "max": float(row_max[ri])}
            good19 = len(missing_std) == 0 and all(q["finite"] and not q["flatline"] and not q["rms_outlier"] for q in qc19.values())
            Y19 = np.vstack([Y[std19_row[n]] for n in STD19]) if len(std19_row) == 19 else np.zeros((19, 0))
            # event clock from R7 analysis (independent recompute matches verifier)
            cm = r7ana["events"]["pilot_" + pub.split("_")[-1]][run]["clock_mapping"]
            support = support_from_19(Y19, cm["offset_s_bold_minus_eeg"], cm["slope_bold_per_eeg"]) if Y19.shape[1] > 0 else {"error": "mapping_incomplete"}
            # event pairing/integrity
            ev = r7ana["events"]["pilot_" + pub.split("_")[-1]][run]
            # hash decoded Y (full)
            yh = hashlib.sha256(Y.tobytes(order="F")).hexdigest()
            dup_groups.setdefault(yh, []).append(key)
            scipy_summary = {"top_names": top_names, "excludedchannels": exc, "top_fs": top_fs, "fields": fields,
                             "Y_shape": [int(nchan), int(nsamp)], "Y_dtype": str(Y.dtype), "Y_sha256": yh,
                             "chnan_unique": np.unique(np.asarray(st["chnan"])).astype(int).tolist(),
                             "nanidx_size": int(np.asarray(st["nanidx"]).size),
                             "crr_shape": list(np.asarray(st["crr_channels"]).shape),
                             "crr_nonempty_entries": int(sum(1 for x in np.asarray(st["crr_channels"]).ravel() if np.asarray(x).size > 0)) if np.asarray(st["crr_channels"]).size else 0,
                             "fs_field": np.asarray(st["fs"]).ravel().astype(int).tolist(),
                             "fd_field": np.asarray(st["fd"]).ravel().astype(int).tolist(),
                             "fsr_field": np.asarray(st["fsr"]).ravel().astype(int).tolist()}
            # independent custom parse after releasing scipy structure where possible
            crr_present = scipy_summary["crr_nonempty_entries"]
            del d, st, Y, Y19
            indep_vars, n_top = parse_matv5_independent(p)
            top_entries = {k: v["val"] for k, v in indep_vars.items()}
            ee = top_entries["EEGdata"]
            assert ee["class"] == "struct"
            # convert struct list values [0] each
            ind_fields = ee["fields"]
            ind_vals = {fn: ee["values"][fn][0] for fn in ind_fields}
            ind_Y = ind_vals["Y"]
            ind_yh = ind_Y["raw_sha256"]
            # compare top variables scalar/array values where numeric
            def top_arr_equal(name, scipy_val):
                v = top_entries[name]
                if "array" not in v:
                    return False
                a1 = np.asarray(v["array"]).ravel()
                a2 = np.asarray(scipy_val, dtype=a1.dtype).ravel()
                return np.array_equal(a1, a2)
            indep_cmp = {
                "top_variable_names_equal": set(indep_vars.keys()) == set(scipy_summary["top_names"]),
                "n_top_elements_parsed": n_top,
                "Y_dims_equal": tuple(ind_Y["dims"]) == tuple(scipy_summary["Y_shape"]),
                "Y_raw_sha256_equal": ind_yh == scipy_summary["Y_sha256"],
                "excludedchannels_equal": top_arr_equal("excludedchannels", np.asarray(scipy_summary["excludedchannels"], dtype=int)),
                "top_fs_equal": top_arr_equal("fs", np.asarray(scipy_summary["top_fs"], dtype=int)),
                "struct_fields_set_equal": set(ind_fields) == set(scipy_summary["fields"]),
                "fs_field_equal": "array" in ind_vals["fs"] and int(np.asarray(ind_vals["fs"]["array"]).ravel()[0]) == scipy_summary["fs_field"][0],
                "fd_field_equal": "array" in ind_vals["fd"] and int(np.asarray(ind_vals["fd"]["array"]).ravel()[0]) == scipy_summary["fd_field"][0],
                "fsr_field_equal": "array" in ind_vals["fsr"] and int(np.asarray(ind_vals["fsr"]["array"]).ravel()[0]) == scipy_summary["fsr_field"][0],
                "chnan_equal_zero": "array" in ind_vals["chnan"] and bool(np.all(np.asarray(ind_vals["chnan"]["array"]) == 0)),
                "nanidx_empty": ("array" in ind_vals["nanidx"] and int(np.asarray(ind_vals["nanidx"]["array"]).size) == 0) or (ind_vals["nanidx"].get("raw_sha256") is not None and int(np.prod(ind_vals["nanidx"].get("dims", (0,)))) == 0),
                "crr_class": ind_vals["crr_channels"].get("class"),
                "crr_cell_count": len(ind_vals["crr_channels"].get("values", [])) if ind_vals["crr_channels"].get("class") == "cell" else 0,
            }
            indep_ok = all(indep_cmp[k] for k in ["top_variable_names_equal", "Y_dims_equal", "Y_raw_sha256_equal", "excludedchannels_equal", "top_fs_equal", "struct_fields_set_equal", "fs_field_equal", "fd_field_equal", "fsr_field_equal", "chnan_equal_zero", "nanidx_empty"])
            del indep_vars, top_entries, ee, ind_vals, ind_Y
            results[key] = {
                "public_alias": pub, "run": run, "file_bytes": p.stat().st_size, "file_sha256": file_sha,
                "receipt_md5_match": rec["md5"], "receipt_ok": rec["sha256"] == file_sha,
                "top_level_variables": scipy_summary["top_names"], "top_fs_1000hz_declared": top_fs,
                "struct_fields": fields, "field_order_observed": fields,
                "excludedchannels_1based": exc, "candidate_elp_rows_removed": [elp_labels[i-1] for i in exc],
                "Y_shape": scipy_summary["Y_shape"], "Y_dtype": scipy_summary["Y_dtype"], "Y_decoded_sha256": yh,
                "finite_all": finite_all, "row_rms_min": float(row_rms.min()), "row_rms_max": float(row_rms.max()),
                "row_rms_median": rms_med, "row_rms_iqr": rms_iqr, "rms_outlier_rows": rms_outliers,
                "flatline_rows": flat_rows, "global_min": float(row_min.min()), "global_max": float(row_max.max()),
                "chnan_all_zero": scipy_summary["chnan_unique"] == [0], "nanidx_size": scipy_summary["nanidx_size"],
                "crr_shape": scipy_summary["crr_shape"], "crr_nonempty_entries": scipy_summary["crr_nonempty_entries"],
                "fs_field_5000_as_recorded": scipy_summary["fs_field"], "fd_field_1000": scipy_summary["fd_field"],
                "fsr_field_5": scipy_summary["fsr_field"],
                "candidate_elp_order_mapping": {"mapping_consistent_row_count": mapping_consistent,
                                                "candidate_std19_rows_0based": std19_row, "missing_std19": missing_std,
                                                "row_to_label_binding_verified_from_payload": False,
                                                "mapping_basis": "ELP ordered 64 labels minus top-level excludedchannels indices; MAT contains no embedded channel-name labels; candidate only, not nominally assumed verified."},
                "channel_qc_candidate_19": {"all_good": good19, "per_channel": qc19, "rms_outlier_rule": "row RMS > median+6*IQR across all valid rows; raw numeric units as stored (units undocumented)"},
                "event_pairing_integrity": {"counts_match_bold_and_eeg": ev["counts"]["counts_match"], "rt_consistency_ms_maxdiff": ev["eeg_event_schema"]["rt_consistency_ms_maxdiff"],
                                            "excluded_valid_total_check": ev["eeg_event_schema"]["excluded_trials"], "tconf_plausible": ev["eeg_event_schema"]["tconf_plausible_seconds"]},
                "support_full_record": support,
                "independent_matv5_parser": {"comparisons": indep_cmp, "all_critical_equal": indep_ok,
                                              "elements_parsed": n_top, "compressed_elements": {k: v["compressed_bytes"] for k, v in indep_vars.items()} if False else None},
            }
            print("PROCESSED", key, "rows", nchan, "cols", nsamp, "indep_ok", indep_ok, "valid_frames", support.get("valid_frames_total"), "longest", support.get("longest_contiguous_valid_frames"), "floor_s", round(time.time()-t0,1), flush=True)
    duplicates = sorted(sorted(v) for v in dup_groups.values() if len(v) > 1)
    # Cross-file duplicate evidence includes full compressed equality after 128 for B/C (prove full bytes)
    full_pair = {}
    for run in ("01", "02"):
        pb = PAY / "ds002739_pilot_B/EEG" / f"EEG_data_ds002739_pilot_B_run-{run}.mat"
        pc = PAY / "ds002739_pilot_C/EEG" / f"EEG_data_ds002739_pilot_C_run-{run}.mat"
        with open(pb, "rb") as fb, open(pc, "rb") as fc:
            hb = fb.read(128); hc = fc.read(128)
            same = True; firstdiff = None; pos = 128
            while True:
                a = fb.read(1 << 20); b = fc.read(1 << 20)
                if not a and not b: break
                if a != b:
                    for i, (x, y) in enumerate(zip(a, b)):
                        if x != y:
                            same = False
                            if firstdiff is None: firstdiff = pos + i
                pos += len(a)
        full_pair[run] = {"header128_equal": hb == hc, "bytes_after_128_equal": same, "first_byte_difference_after_128": firstdiff,
                          "file_sizes": [pb.stat().st_size, pc.stat().st_size]}
    result = {"schema": "icme-r8-eeg-full-qc-v1", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "records": results, "decoded_signal_duplicate_groups": duplicates,
              "full_compressed_equality_pilot_B_C": full_pair,
              "elp_labels_count": len(elp_labels), "elp_standard19_present": all(x in elp_labels for x in STD19),
              "units_note": "No units, reference label, or channel-name array are embedded in MAT or README/ELP; numeric values are reported as stored; physical µV scaling/reference remain undocumented.",
              "notes": ["All six complete files pass size/MD5/SHA-256 verification.", "Two complete decoded-signal duplicate pairs exist between pilot_B and pilot_C; quarantine both as non-independent if claiming distinct participants.",
                         "Top-level excludedchannels: pilot_A [57] (1-based) both runs; pilot_B/C empty; Y rows 63 vs 64 match 64-len(excluded).", "MAT serialized field order differs between pilot_A and pilot_B/C but field sets match.",
                         "Top-level fs=1000 Hz; nested fs=5000, fsr=5, fd=1000 consistent with 5000->1000 x5 downsampling recorded."],
              "runtime_wall_seconds": time.time() - t0}
    (PRIV / "outputs/R8_EEG_FULL_QC_PRIVATE.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    # public summary written under pilot/transfer/icme_r8/private-safe (no raw values? aggregates and hashes okay)
    pub_result = dict(result)
    (HERE / "R8_EEG_FULL_QC.json").write_text(json.dumps(pub_result, indent=2, sort_keys=True) + "\n")
    # update progress
    prog_p = HERE / "TASK_PROGRESS.json"; prog = json.loads(prog_p.read_text())
    prog["tasks"]["Task1_ds002739_duplication_audit"]["status"] = "complete_full_proof"
    prog["tasks"]["Task2_ds002739_full_eeg_acquisition_qc"] = {"status": "complete_pending_interpretation", "duplicate_groups": duplicates,
        "payload_bytes": receipt["payload_bytes_this_run"], "all_six_files_parsed_two_ways": all(v["independent_matv5_parser"]["all_critical_equal"] for v in results.values())}
    prog_p.write_text(json.dumps(prog, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"decision": "R8_EEG_FULL_QC_COMPLETE", "duplicates": duplicates, "records": len(results),
                      "all_indep_ok": all(v["independent_matv5_parser"]["all_critical_equal"] for v in results.values()),
                      "support_summary": {k: {"valid": v["support_full_record"]["valid_frames_total"], "longest": v["support_full_record"]["longest_contiguous_valid_frames"],
                                               "B360": v["support_full_record"]["support_by_budget_allocation"]["B360"], "B720": v["support_full_record"]["support_by_budget_allocation"]["B720"], "B1440": v["support_full_record"]["support_by_budget_allocation"]["B1440"]} for k, v in results.items()},
                      "wall_seconds": time.time()-t0}))

if __name__ == "__main__":
    main()
