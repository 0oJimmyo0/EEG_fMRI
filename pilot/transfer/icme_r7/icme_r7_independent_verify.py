"""ICME-R7 independent verification of deliverables, hashes, event alignment, spatial gate and public safety."""
from __future__ import annotations
import csv, hashlib, json, math, os, pathlib, re, struct, subprocess, sys, time, zlib
import numpy as np
import scipy.io
import nibabel as nib

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(os.environ["ICME_R7_PRIVATE_ROOT"])
PAY = PRIV / "payload"

def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()

def md5_file(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()

def load(p): return json.loads(pathlib.Path(p).read_text(encoding="utf-8"))
def load_csv(p):
    with open(p, newline="", encoding="utf-8") as f: return list(csv.DictReader(f))

def resolve_alias_path(rel, pm):
    for alias, actual in pm.items():
        if alias.startswith("pilot_") and (rel == alias or rel.startswith(alias + "/")):
            return rel.replace(alias, actual)
    return rel

def parse_y(prefix_path, max_uncomp=80_000_000):
    b = prefix_path.read_bytes()
    out = zlib.decompressobj().decompress(b[136:], max_uncomp)
    def rt(buf, off):
        t = struct.unpack("<I", buf[off:off+4])[0]
        if t >> 16:
            return struct.unpack("<H", buf[off:off+2])[0], struct.unpack("<H", buf[off+2:off+4])[0], off+4, off+8
        sz = struct.unpack("<I", buf[off+4:off+8])[0]
        return t, sz, off+8, off+8+((sz+7)//8)*8
    typ, sz, ds, _ = rt(out, 0); assert typ == 14
    off = 8
    for _ in range(3): typ, sz, ds, off = rt(out, off)
    typ, sz, ds, off = rt(out, off); flen = struct.unpack("<i", out[ds:ds+4])[0]
    typ, sz, ds, off = rt(out, off); names = [out[ds+i*flen:ds+(i+1)*flen].split(b"\0")[0].decode() for i in range(sz//flen)]
    for n in names:
        typ, sz, ds, noff = rt(out, off)
        if n == "Y":
            o = ds
            t1, s1, d1, o = rt(out, o)  # flags
            t1, s1, d1, o = rt(out, o)  # dims
            dims = tuple(struct.unpack("<" + "i" * (s1 // 4), out[d1:d1+s1]))
            t1, s1, d1, o = rt(out, o)  # name
            t1, s1, d1, o = rt(out, o)  # numeric payload header
            nchan, nsamp = dims
            avail = len(out) - d1; ncols = min(nsamp, avail // (8 * nchan))
            vals = np.frombuffer(out[d1:d1+ncols*nchan*8], dtype="<f8").reshape((nchan, ncols), order="F")
            return {"fields": names, "dims": dims, "ncols": int(ncols), "finite": bool(np.isfinite(vals).all()),
                    "hash": hashlib.sha256(np.ascontiguousarray(vals).tobytes()).hexdigest(), "flatline": int((np.std(vals, axis=1) == 0).sum())}
        if noff > len(out): break
        off = noff
    raise RuntimeError("Y field not found")

def main():
    t0 = time.time(); checks = []
    def ck(name, cond, detail=""):
        checks.append({"name": str(name), "passed": bool(cond), "detail": str(detail)})
        if not cond: print("FAIL", name, detail)
    pm = load(PRIV / "pilot_map_private.json")
    aliases = ["pilot_A", "pilot_B", "pilot_C"]
    required = ["FROZEN_TECHNICAL_SPEC.json", "SOURCE_MANIFEST.json", "DS002739_ACQUISITION_RECEIPT.json",
                "DS002739_TECHNICAL_QC.csv", "EVENT_ALIGNMENT_AUDIT.md", "ROI_EXTRACTION_AUDIT.md",
                "MULTICLARID_RECOVERY.md", "THREE_DATASET_COMPATIBILITY.csv", "RESOURCE_ESTIMATES.md",
                "TASK_PROGRESS.json", "R7_SYNTHETIC_TEST_REPORT.json", "R7_DS002739_ANALYSIS.json",
                "r7_freeze.py", "r7_synthetic_tests.py", "r7_acquire_ds002739.py", "r7_ds002739_analysis.py",
                "r7_reports.py", "icme_r7_independent_verify.py"]
    for n in required:
        ck(f"required_{n}", (HERE / n).is_file() and (HERE / n).stat().st_size > 0)
    # manifest/spec/hash
    spec = load(HERE / "FROZEN_TECHNICAL_SPEC.json"); man = load(HERE / "SOURCE_MANIFEST.json")
    ck("manifest_hash_matches_frozen_spec", sha_file(HERE / "SOURCE_MANIFEST.json") == spec["source_manifest_sha256"])
    ck("source_identity_pinned", man["providers"]["github_master_commit"] == "f71dbc400bbbfb803e5330ec8673ef77e5909fb7" and man["providers"]["doi"].endswith("v1.0.0") and man["license"] == "CC0")
    ck("source_release_inventory_24x2", man["release_inventory"]["n_subjects"] == 24 and man["release_inventory"]["runs_per_subject"] == 2 and man["release_inventory"]["n_bold_runs"] == 48 and man["release_inventory"]["n_annex_pointer_records"] == 170)
    ck("selected_three_aliases_only", man["selected_technical_pilots"] == aliases and spec["datasets"]["ds002739"]["selected_subjects"] == aliases)
    for name, meta in man["source_hashes"].items():
        p = PRIV / "metadata" / name
        ck(f"metadata_hash_{name}", p.exists() and sha_file(p) == meta["sha256"])
    # synthetic report
    syn = load(HERE / "R7_SYNTHETIC_TEST_REPORT.json")
    ck("synthetic_43_pass", syn["verification_passed"] is True and syn["checks_total"] == 43 and syn["failures_total"] == 0)
    # acquisition receipt
    rec = load(HERE / "DS002739_ACQUISITION_RECEIPT.json")
    ck("receipt_integrity_flags", rec["all_full_checks_passed"] and rec["all_ranges_206_and_etag_match"] and rec["within_payload_cap"] and rec["payload_bytes_this_run"] <= 2_000_000_000)
    ck("receipt_counts", rec["full_file_count"] == 19 and rec["bounded_range_chunk_count"] == 12 and len(rec["full_files"]) == 19 and len(rec["eeg_ranges"]) == 12)
    ck("receipt_selected_aliases", rec["selected_pilots"] == aliases)
    total = 0; full_ok = True; range_ok = True
    man_allow = {e["path"]: e for e in man["acquisition_allowlist"]}
    for x in rec["full_files"]:
        rel_actual = resolve_alias_path(x["path"], pm); p = PAY / rel_actual
        ok = p.exists() and p.stat().st_size == x["bytes"] and sha_file(p) == x["sha256"]
        if "expected_md5" in x:
            ok = ok and md5_file(p) == x["expected_md5"] and man_allow[x["path"]]["md5"] == x["expected_md5"]
        if "git_blob_sha1" in x:
            data = p.read_bytes(); ok = ok and hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest() == x["git_blob_sha1"]
        full_ok &= ok; total += x["bytes"]
    for x in rec["eeg_ranges"]:
        rel_actual = resolve_alias_path(x["path"], pm)
        p = PAY / "eeg_ranges" / (pathlib.Path(rel_actual).name + f".{x['chunk_label']}.bin")
        data = p.read_bytes() if p.exists() else b""
        ok = p.exists() and len(data) == x["bytes"] and hashlib.sha256(data).hexdigest() == x["sha256"] and x["http_status"] == 206 and x["range_length_match"] and x["etag_matches_manifest_md5"] and x["magic_hex"] == data[:16].hex()
        range_ok &= ok; total += x["bytes"]
    ck("receipt_full_files_hashes_recomputed", full_ok)
    ck("receipt_ranges_hashes_magic_recomputed", range_ok)
    ck("receipt_payload_sum_matches", total == rec["payload_bytes_this_run"] and total <= 2_000_000_000)
    # no full EEG files in private payload
    full_eeg_files = [p for p in PAY.rglob("*.mat") if "EEG_data_" in p.name]
    ck("no_full_eeg_data_payload", len(full_eeg_files) == 0 and len(list((PAY / "eeg_ranges").glob("*.prefix.bin"))) == 6 and len(list((PAY / "eeg_ranges").glob("*.suffix.bin"))) == 6)
    ck("no_t1map_payload", len([p for p in PAY.rglob("*.nii.gz") if "bold" not in p.name]) == 0)
    # independent BOLD header recompute
    ana = load(HERE / "R7_DS002739_ANALYSIS.json")
    bold_ok = True
    for a in aliases:
        actual = pm[a]
        for run in ("01", "02"):
            p = PAY / actual / "func" / f"{actual}_task-main_run-{run}_bold.nii.gz"
            img = nib.load(str(p)); h = img.header; A = img.affine
            b = ana["bold"][f"{a}_run-{run}"]
            ok = list(img.shape) == b["shape"] and img.shape[-1] == 771 and abs(float(h.get_zooms()[3]) - 2.0) < 1e-6 and int(h["qform_code"]) == 1 and int(h["sform_code"]) == 1 and list(nib.aff2axcodes(A)) == ["L", "A", "S"] and np.allclose(A, b["affine"], atol=1e-8) and len(b["shape"]) == 4
            bold_ok &= ok
    ck("bold_headers_recomputed_771_tr2_xform1_LAS_oblique", bold_ok)
    ck("spatial_gate_fails_and_roi_not_executed", ana["gates"]["bold_771_volumes_tr2_headers"] == "PASS" and ana["gates"]["bold_mni_registration_verified"] == "FAIL" and ana["gates"]["difumo64_direct_grid_compatibility"] == "FAIL" and ana["gates"]["roi_target_extraction"] == "BLOCKED" and ana["roi_extraction_executed"] is False and ana["classification"] == "PARTIALLY_QUALIFIED")
    # atlas asset check
    atl = ana["difumo64_atlas_existing_asset"]
    ck("difumo64_pinned_grid_properties", atl["shape"] == [104, 123, 104, 64] and atl["zooms"] == [2.0, 2.0, 2.0, 1.0] and atl["axcodes"] == ["R", "A", "S"] and atl["sform_code"] == 2 and atl["sha256"] == "c16cd4d84d648be1d6c09719def825fc0028d852b4302e2e4784739f3ee0f0f5")
    # independent EEG event alignment recompute
    ev_ok = True; max_event_diff = 0.0
    for a in aliases:
        actual = pm[a]
        for run in ("01", "02"):
            d = scipy.io.loadmat(PAY / actual / "EEG" / f"EEG_events_{actual}_run-{run}.mat", squeeze_me=False)
            ev = {k: np.asarray(v).ravel() for k, v in d.items() if not k.startswith("__")}
            rows = list(csv.DictReader(open(PAY / actual / "func" / f"{actual}_task-main_run-{run}_events.tsv", encoding="utf-8"), delimiter="\t"))
            ons = lambda t: np.array([float(r["onset"]) for r in rows if r["trial_type"] == t])
            sb, rb = ons("dot_stim_validtrials"), ons("dot_resp_validtrials")
            ts, tr = ev["tstim"].astype(float) / 1000.0, ev["tresp"].astype(float) / 1000.0
            if not (len(sb) == len(rb) == len(ts) == len(tr)): ev_ok = False; continue
            X = np.column_stack([np.ones(len(ts)), ts]); beta = np.linalg.lstsq(X, sb, rcond=None)[0]
            resid_max = float(np.max(np.abs(sb - X @ beta)) * 1000.0)
            resp_max = float(np.max(np.abs(rb - (beta[0] + beta[1] * tr))) * 1000.0)
            fold = np.arange(len(ts)) % 4; ho = []
            for f in range(4):
                trn, tes = fold != f, fold == f
                bf = np.linalg.lstsq(X[trn], sb[trn], rcond=None)[0]; ho.extend((sb[tes] - X[tes] @ bf).tolist())
            ho_max = float(np.max(np.abs(ho)) * 1000.0)
            cm = ana["events"][a][run]["clock_mapping"]
            diffs = [abs(beta[0] - cm["offset_s_bold_minus_eeg"]), abs(beta[1] - cm["slope_bold_per_eeg"]), abs(resid_max - cm["stim_resid_max_ms"]) / 1000.0, abs(resp_max - cm["resp_resid_max_ms"]) / 1000.0, abs(ho_max - cm["heldout_stim_resid_max_ms"]) / 1000.0]
            max_event_diff = max(max_event_diff, max(diffs))
            ev_ok &= max(diffs) < 1e-7 and resid_max <= 60 and resp_max <= 60 and ho_max <= 60
            plausible = int(ev["tconf"].astype(float).min()) > 1000
            ev_ok &= plausible == ana["events"][a][run]["eeg_event_schema"]["tconf_plausible_seconds"]
    ck("event_clock_mapping_independently_recomputed", ev_ok, f"max_diff={max_event_diff:.3e}")
    ck("event_gates_and_audit_consistent", ana["gates"]["eeg_clock_event_alignment"] == "PASS" and ana["gates"]["confidence_event_timing_all_runs"] == "BLOCKED" and "tconf" in (HERE / "EVENT_ALIGNMENT_AUDIT.md").read_text())
    # independent EEG prefix dims/hash recompute and duplicate check
    prefix_ok = True; groups = {}
    for a in aliases:
        actual = pm[a]
        for run in ("01", "02"):
            r = parse_y(PAY / "eeg_ranges" / f"EEG_data_{actual}_run-{run}.mat.prefix.bin")
            stored = ana["eeg"][f"{a}_run-{run}"]["y"]
            ok = tuple(stored["y_dims"]) == r["dims"] and stored["sample_values_sha256"] == r["hash"] and stored["sampled_columns"] == r["ncols"] and r["finite"] and r["flatline"] == 0
            prefix_ok &= ok; groups.setdefault(r["hash"], []).append(f"{a}_run-{run}")
    dup = sorted(sorted(v) for v in groups.values() if len(v) > 1)
    ck("eeg_prefix_headers_finite_unique_recomputed", prefix_ok)
    ck("duplicate_prefix_anomaly_recomputed", dup == [["pilot_B_run-01", "pilot_C_run-01"], ["pilot_B_run-02", "pilot_C_run-02"]] and dup == sorted(ana["duplicate_decompressed_eeg_prefix_groups"]))
    ck("channel_mapping_and_full_qc_blocked", ana["gates"]["eeg_exact_19_channel_row_mapping"] == "BLOCKED" and ana["gates"]["eeg_full_record_artifact_and_flatline_qc"] == "BLOCKED" and ana["electrode_elp"]["n_labels"] == 64 and ana["electrode_elp"]["exact_standard_19_present"] is True and ana["unresolved_requirements"] and len(ana["unresolved_requirements"]) >= 6)
    # QC CSV
    qc = load_csv(HERE / "DS002739_TECHNICAL_QC.csv")
    ck("technical_qc_93_rows_columns", len(qc) == 93 and set(["record_type", "dataset", "pilot", "run", "domain", "metric", "value", "status", "detail"]).issubset(qc[0].keys()))
    ck("technical_qc_blocked_fail_statuses_present", any(r["status"] == "FAIL" for r in qc) and any(r["status"] == "BLOCKED" for r in qc) and any(r["status"] == "PASS" for r in qc) and any(r["metric"] == "mni_registration" and r["status"] == "FAIL" for r in qc) and any(r["metric"] == "difumo64_extraction" and r["status"] == "BLOCKED" for r in qc))
    # Compatibility CSV
    comp = load_csv(HERE / "THREE_DATASET_COMPATIBILITY.csv")
    ck("compatibility_3_datasets", len(comp) == 3 and {r["dataset"] for r in comp} >= {"NeuroBOLT", "ds002739"} and any("MULTI-CLARID" in r["dataset"] for r in comp))
    req_cols = ["rest_or_task", "budget_support_B360", "budget_support_B720", "budget_support_B1440", "allocation_support_N3_N6_N9", "standard19_montage", "C1_bandpower", "C2_bandpower_plus_covariance", "covariance_only", "CBraMod_frozen", "LaBraM_frozen", "DiFuMo64_targets", "participant_disjoint_design", "observation_count_vs_duration", "rest_vs_task_state", "task_event_nuisance_and_temporal_shift_controls", "exact_unresolved_requirements_or_notes"]
    ck("compatibility_required_columns_nonempty", all(c in comp[0] and all(r[c].strip() for r in comp) for c in req_cols))
    byd = {r["dataset"]: r for r in comp}
    ck("compatibility_classifications", byd["ds002739"]["technical_classification"] == "PARTIALLY_QUALIFIED" and byd["MULTI-CLARID (ds005795)"]["technical_classification"] == "BLOCKED" and "TECHNICALLY_QUALIFIED" in byd["NeuroBOLT"]["technical_classification"])
    # reports content
    eva = (HERE / "EVENT_ALIGNMENT_AUDIT.md").read_text(); roi = (HERE / "ROI_EXTRACTION_AUDIT.md").read_text(); mul = (HERE / "MULTICLARID_RECOVERY.md").read_text(); res = (HERE / "RESOURCE_ESTIMATES.md").read_text()
    ck("event_audit_content", all(x in eva.replace("−", "-") for x in ["-50.503", "-30.078", "55.4", "held-out", "0.1 s", "volume", "no EEG–BOLD association"]))
    ck("roi_audit_content", all(x in roi for x in ["NOT executed", "qform_code=1", "sform_code=1", "104×123×104", "70×70×32×771", "DiFuMo"]))
    ck("multiclarid_recovery_content", all(x in mul.lower() for x in ["dummy", "common-average", "author-preprocessed", "preprocessed bold derivatives", "lightweight", "blocked", "technical_no_go", "technical_blocked"]))
    ck("resource_estimates_content", all(x in res.lower() for x in ["2,000,000,000", "1,221,822,402", "24 cpu-hours", "8 gb", "failed", "gpu", "52", "0 external participants are currently technically qualified"]))
    # task progress
    prog = load(HERE / "TASK_PROGRESS.json")
    ck("task_progress_tasks0_to_5_complete", all(prog["tasks"][t]["status"].startswith("complete") for t in ["Task0_freeze", "Task1_synthetic_tests", "Task2_ds002739_acquisition_qualification", "Task4_multiclarid_recovery", "Task5_compatibility"]) and prog["tasks"]["Task3_ds002739_roi_extraction"]["status"] == "blocked_not_executed" and prog.get("failed_attempts_recorded") == 8)
    # governance
    for rel in ["CURRENT_STAGE.md", "MEMORY.md", "PROJECT_SCOPE.md", "docs/EVIDENCE_REGISTRY.md", "docs/RESEARCH_HISTORY.md", "docs/SCRIPT_REGISTRY.md", "pilot/transfer/TRANSFER_PROGRESS.md"]:
        ck(f"governance_ICME_R7_{rel}", "ICME-R7" in (WT / rel).read_text())
    # public safety and allowed extensions
    forbidden = ["/pan" + "fs/", "/data/" + "neurogroup", ".wo" + "rk/runs", "BEGIN " + "PRIVATE KEY"]
    bad_ext = {".mat", ".eeg", ".vhdr", ".vmrk", ".nii", ".nii.gz", ".npz", ".npy", ".bin", ".pkl", ".h5", ".sqlite"}
    leaks = []; raw = []
    for p in HERE.rglob("*"):
        if not p.is_file(): continue
        if p.suffix.lower() in bad_ext: raw.append(str(p.relative_to(HERE)))
        if p.suffix.lower() in (".json", ".csv", ".md", ".py", ".txt"):
            txt = p.read_text(errors="ignore")
            for f in forbidden:
                if f in txt: leaks.append((p.name, f))
            if re.search(r"sub-\d{2}", txt): leaks.append((p.name, "subject_label"))
    ck("public_safety_no_private_paths_or_labels", len(leaks) == 0, str(leaks[:5]))
    ck("public_tree_has_no_raw_signal_or_matrix_files", len(raw) == 0, str(raw[:5]))
    # frozen originals unchanged
    old = ["pilot/transfer/icme_internal", "pilot/transfer/icme_r5", "pilot/transfer/icme_r6", "pilot/transfer/icme_r2a", "pilot/transfer/p7"]
    try:
        out = subprocess.check_output(["git", "diff", "--name-only", "HEAD", "--"] + old, cwd=WT, text=True).strip()
        ck("prior_frozen_public_artifacts_unchanged", out == "", out[:200])
    except Exception as e:
        ck("prior_frozen_public_artifacts_unchanged", False, str(e))
    failures = sum(1 for c in checks if not c["passed"])
    receipt = {"schema": "icme-r7-independent-verification-receipt-v1", "stage": "ICME-R7",
               "decision": "ICME_R7_COMPLETE_INDEPENDENTLY_VERIFIED" if failures == 0 else "ICME_R7_INDEPENDENT_VERIFICATION_FAIL",
               "verification_passed": failures == 0, "checks_total": len(checks), "failures_total": failures,
               "counts": {"synthetic_checks": 43, "ds002739_qc_rows": len(qc), "compatibility_rows": len(comp),
                          "receipt_full_files_reverified": 19, "receipt_range_chunks_reverified": 12, "final_verifier_checks": len(checks)},
               "key_verified_values": {"payload_bytes": total, "duplicate_prefix_groups": dup, "max_event_clock_diff_ms": max_event_diff,
                                       "bold_native_shape": [70, 70, 32, 771], "difumo_archive_sha256": atl["sha256"],
                                       "ds002739_classification": "PARTIALLY_QUALIFIED", "multiclarid_classification": "BLOCKED"},
               "runtime": {"wall_seconds": time.time() - t0}, "checks": checks}
    (HERE / "ICME_R7_INDEPENDENT_VERIFICATION_RECEIPT.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    (PRIV / "receipts" / "ICME_R7_INDEPENDENT_VERIFICATION_RECEIPT.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    if failures == 0:
        prog["status"] = "R7_COMPLETE_INDEPENDENTLY_VERIFIED"
        prog["final_verification"] = {"receipt": "ICME_R7_INDEPENDENT_VERIFICATION_RECEIPT.json", "decision": receipt["decision"], "checks_total": len(checks), "failures_total": 0}
        prog["tasks"]["Task6_verify_deliverables"]["status"] = "complete_verified"
        prog["tasks"]["Task6_verify_deliverables"]["checks_total"] = len(checks)
        (HERE / "TASK_PROGRESS.json").write_text(json.dumps(prog, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"decision": receipt["decision"], "checks_total": len(checks), "failures_total": failures}))
    for c in checks:
        if not c["passed"]: print("FAIL", c["name"], c["detail"])
    return 0 if failures == 0 else 1

if __name__ == "__main__":
    raise SystemExit(main())
