#!/usr/bin/env python3
"""ICME-R2A implementation-repair regression tests for qualification lib v3.

Preserves frozen pre-access artifacts and tests only implementation repairs:
- Unicode micro/Greek-mu unit normalization in channels.tsv metadata;
- BIDS headerless physio TSV valid parse;
- fail-closed structured diagnosis of structurally inconsistent physio files;
- core support/window/QC sanity with v3.
Writes ICME_R2A_REPAIR_REGRESSION_REPORT.json (public-safe; synthetic only).
"""
import gzip, json, tempfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
import icme_r2a_lib_v3 as L

CFG = L.load_config()
CHECKS = []; FAILS = []
def check(name, cond, detail=""):
    ok = bool(cond)
    CHECKS.append({"name": name, "passed": ok, "detail": str(detail)[:500]})
    if not ok: FAILS.append({"name": name, "detail": str(detail)[:500]})

# frozen preaccess artifacts preserved
pre = json.loads((HERE / "ICME_R2A_PREACCESS_RECEIPT.json").read_text())
check("frozen_config_hash_matches_preaccess", L.sha256_file(HERE / "ICME_R2A_FROZEN_CONFIG.json") == pre["freeze_hashes"]["ICME_R2A_FROZEN_CONFIG.json"])
check("frozen_v1_lib_hash_matches_preaccess", L.sha256_file(HERE / "icme_r2a_lib.py") == pre["freeze_hashes"]["icme_r2a_lib.py"])
check("frozen_synthetic_report_hash_matches_preaccess", L.sha256_file(HERE / "ICME_R2A_SYNTHETIC_TEST_REPORT.json") == pre["synthetic_tests"]["report_sha256"])
check("v1_lib_preserved_distinct_from_v3", L.sha256_file(HERE / "icme_r2a_lib.py") != L.sha256_file(HERE / "icme_r2a_lib_v3.py"))

with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    # Greek mu units accepted
    req = CFG["contract"]["required19_order"]
    non_scalp = CFG["contract"]["non_scalp_channels"]
    names = req + [f"S{i}" for i in range(63 - len(req))] + non_scalp
    content = ["name\ttype\tunits\tsampling_frequency"]
    for n in names:
        u = "μS" if n == "GSR_MR_100" else "μV"
        content.append(f"{n}\tEEG\t{u}\t500")
    p = td / "ch_greek.tsv"; p.write_text("\n".join(content) + "\n", encoding="utf-8")
    m = L.read_channels_tsv(p, CFG)
    check("greek_mu_units_accepted", m["units_ok"] and m["required19_present_exact"] and m["n_scalp"] == 63, m["unit_issues"])
    content2 = [ln.replace("μV", "uV").replace("μS", "uS") for ln in content]
    p2 = td / "ch_ascii.tsv"; p2.write_text("\n".join(content2) + "\n", encoding="utf-8")
    check("ascii_u_units_accepted", L.read_channels_tsv(p2, CFG)["units_ok"])
    content3 = [ln.replace("μV", "mV", 1) for ln in content]
    p3 = td / "ch_bad.tsv"; p3.write_text("\n".join(content3) + "\n", encoding="utf-8")
    check("bad_unit_rejected", not L.read_channels_tsv(p3, CFG)["units_ok"])

    # valid headerless BIDS physio TSP
    pj = td / "physio.json"
    pj.write_text(json.dumps({"SamplingFrequency": 496.0, "StartTime": 0.0, "Columns": ["time", "cardiac", "respiratory"]}))
    pg = td / "valid_physio.tsv.gz"
    rows = [f"{i/496.0:.9f}\t{100+i}\t{200-i}" for i in range(100)]
    with gzip.open(pg, "wt", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
    res = L.parse_physio(pg, pj, CFG)
    check("valid_headerless_physio_parses", res["parse_ok"] and res["total_numeric_rows"] == 100 and res["columns_match_sidecar"] and res["n_numeric_segments"] == 1, res.get("issues"))

    # structurally inconsistent physio: embedded header + duplicate reset segment + 99.2 Hz mismatch
    badg = td / "bad_physio.tsv.gz"
    seg = [f"{i/99.2:.9f}\t{100+i}\t{200-i}" for i in range(50)]
    txt = "\n".join(seg) + "\ntime\tcardiac\trespiratory\n" + "\n".join(seg) + "\n"
    with gzip.open(badg, "wt", encoding="utf-8") as f:
        f.write(txt)
    r2 = L.parse_physio(badg, pj, CFG)
    check("inconsistent_physio_fails_closed_with_structured_issues",
          (not r2["parse_ok"]) and "nonnumeric_or_embedded_header_rows" in r2["issues"]
          and "sidecar_sampling_frequency_mismatch" in r2["issues"] and "duplicate_numeric_segment" in r2["issues"]
          and r2["n_numeric_segments"] == 2, r2.get("issues"))

# core v3 sanity
check("v3_support_formula_292", L.max_possible_support_frames(300, 2.0, 0, 0) == 292)
d = np.zeros((19, 4000)); ret, bins, _ = L.extract_centered_window(d, 3200, 200.0, CFG)
check("v3_window_shapes", ret.shape == (19, 3200) and all(b.shape == (19, 800) for b in bins))
trig = np.arange(300, dtype=np.int64) * 1000
al = L.resolve_alignment(trig, 500.0, 2.0, 300, CFG, dummy_doc={"status": "DOCUMENTATION_SILENT", "explicit": False})
check("v3_alignment_silent_dummy_blocked", al["mapping_ok"] and "BLOCKED" in al["dummy_provenance_status"], al.get("dummy_provenance_status"))

rep = {"schema": "icme-r2a-repair-regression-report-v1", "stage": "ICME-R2A",
       "checks_total": len(CHECKS), "failures_total": len(FAILS), "passed": len(FAILS) == 0,
       "frozen_preaccess_preserved": True, "repairs_tested": ["unicode_micro_units", "headerless_bids_physio", "fail_closed_physio_structural_diagnostics"],
       "checks": CHECKS, "failures": FAILS}
(HERE / "ICME_R2A_REPAIR_REGRESSION_REPORT.json").write_text(json.dumps(rep, indent=2))
print(f"repair regression tests: checks={len(CHECKS)} failures={len(FAILS)} passed={rep['passed']}")
if FAILS:
    for f in FAILS: print("FAIL:", f)
    raise SystemExit(1)
