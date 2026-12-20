#!/usr/bin/env python3
"""Independent verification for CMJ-0P audit artifacts (no production adaptation imports).

Checks pinned source provenance manifest against a transient source/metadata cache,
validates HMC metadata invariants, scans public-safe deliverables for forbidden raw
artifacts, optionally probes the official LeJEPA/SIGReg code on synthetic CPU tensors,
and prints a JSON receipt. No physiological recordings or checkpoints are read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

EXPECTED_REPOS = {
    "lejepa": ("https://github.com/galilai-group/lejepa", "c293d291ca87cd4fddee9d3fffe4e914c7272052"),
    "tent": ("https://github.com/DequanWang/tent", "e9e926a668d85244c66a6d5c006efbd2b82e83e8"),
    "SAR": ("https://github.com/mr-eggplant/SAR", "20f6e24b17525f34503510afccedc0629b67b7c4"),
    "EATA": ("https://github.com/mr-eggplant/EATA", "f739b3668cc7617e9b9f1979c1a358497a3472c3"),
    "READ": ("https://github.com/XLearning-SCU/2024-ICLR-READ", "2f11912fe6959535928ba5754ce4d5a2cb2661b7"),
    "ATTA": ("https://github.com/ziyujia/ATTA", "adb3b4aeb1b12ed648d2177f619204112c362182"),
}
FOLDERS = {"lejepa": "LeJEPA", "tent": "tent", "SAR": "SAR", "EATA": "EATA", "READ": "READ", "ATTA": "ATTA"}
HMC_EXPECTED_CHANNELS = [
    "EEG F4-M1", "EEG C4-M1", "EEG O2-M1", "EEG C3-M2",
    "EMG chin", "EOG E1-M2", "EOG E2-M2", "ECG",
]
FORBIDDEN_SUFFIXES = {".edf", ".edfplus", ".bdf", ".npz", ".npy", ".pth", ".pt", ".ckpt", ".pkl", ".pickle", ".h5", ".hdf5"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--cache-root", default="/panfs/accrepfs.vampire/home/jiangm5/.cache/codex-tmp/opencode")
    ap.add_argument("--with-sigreg-probe", action="store_true")
    args = ap.parse_args()
    stage = Path(args.stage_dir).resolve()
    cache = Path(args.cache_root).resolve()
    refs = cache / "cmj0p_refs"
    meta = cache / "cmj0p_meta"
    checks = []
    failures = []

    def check(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            failures.append(f"{name}: {detail}")

    # Required public-safe deliverables
    deliverables = [
        "CMJ_0P_HMC_TECHNICAL_CONTRACT.md",
        "CMJ_0P_OFFICIAL_REFERENCE_IMPLEMENTATION_AUDIT.md",
        "CMJ_0P_SOURCE_PROVENANCE_MANIFEST.json",
        "CMJ_0P_IMPLEMENTATION_READINESS_REPORT.md",
        "CMJ_0P_INDEPENDENT_VERIFICATION_REPORT.md",
        "CMJ_0P_RESOURCE_CONSUMPTION_RECEIPT.json",
    ]
    for name in deliverables:
        p = stage / name
        check(f"deliverable_exists:{name}", p.is_file() and p.stat().st_size > 0,
              f"exists={p.is_file()} bytes={p.stat().st_size if p.is_file() else 0}")

    manifest_path = stage / "CMJ_0P_SOURCE_PROVENANCE_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    check("manifest_schema", manifest.get("schema") == "cmj0p-source-provenance-v1", str(manifest.get("schema")))
    hmc = manifest.get("hmc_sleep_staging", {})
    check("hmc_version_doi", hmc.get("version") == "1.1" and hmc.get("doi") == "10.13026/t79q-fr32", "v1.1/DOI")
    check("hmc_license", "CC BY 4.0" in str(hmc.get("license")), str(hmc.get("license")))
    check("hmc_no_recordings", hmc.get("physiological_recordings_downloaded") == 0 and hmc.get("annotation_files_downloaded") == 0, "zero recording/annotation downloads")

    # HMC metadata invariants + hash verification against manifest
    hmc_manifest = {x["path"]: x for x in hmc.get("downloaded_metadata_files", [])}
    for name in ["RECORDS", "Subjects_info_aggregated.txt", "HMCdatabase_quickcheck.xml"]:
        p = meta / name
        ok = p.is_file() and name in hmc_manifest
        if ok:
            rec = hmc_manifest[name]
            ok = p.stat().st_size == rec["bytes"] and sha256(p) == rec["sha256"]
            check(f"hmc_metadata_hash:{name}", ok, f"bytes={p.stat().st_size} sha256={sha256(p)}")
        else:
            check(f"hmc_metadata_hash:{name}", False, "missing cache file or manifest entry")
    records_path = meta / "RECORDS"
    if records_path.is_file():
        records = [l.strip().replace("recordings/", "").replace(".edf", "") for l in records_path.read_text().splitlines() if l.strip()]
        missing = sorted(set(f"SN{i:03d}" for i in range(1, 155)) - set(records))
        check("hmc_record_count_unique", len(records) == 151 and len(set(records)) == 151, f"count={len(records)} unique={len(set(records))}")
        check("hmc_v11_exclusions", missing == ["SN014", "SN064", "SN135"] and all(x not in records for x in missing), f"absent={missing}")
    subjects_path = meta / "Subjects_info_aggregated.txt"
    if subjects_path.is_file():
        txt = subjects_path.read_text()
        check("hmc_demographics_sum_151", bool(re.search(r"85 M / 66 F", txt)) and bool(re.search(r"Age 53\.9 \(15\.4\)", txt)), "85M/66F, 53.9(15.4)")
    qc_path = meta / "HMCdatabase_quickcheck.xml"
    if qc_path.is_file():
        root = ET.parse(qc_path).getroot()
        files = root.findall(".//OpenFileList/File")
        labels = [x.text for x in files[0].findall("SignalLabelList/SignalLabel")] if files else []
        check("hmc_quickcheck_channels", labels == HMC_EXPECTED_CHANNELS, f"n={len(labels)} labels={labels}")

    # Reference repo pins + selected file hashes
    for name, (url, commit) in EXPECTED_REPOS.items():
        rec = manifest.get("reference_implementations", {}).get(name, {})
        check(f"pin:{name}", rec.get("url") == url and rec.get("commit") == commit, f"{rec.get('url')} @ {rec.get('commit')}")
        expected_files = rec.get("selected_files", [])
        bad = []
        total = 0
        for f in expected_files:
            p = refs / FOLDERS[name] / f["path"]
            if not p.is_file():
                bad.append(f"{f['path']}:missing")
                continue
            total += p.stat().st_size
            if p.stat().st_size != f["bytes"] or sha256(p) != f["sha256"]:
                bad.append(f"{f['path']}:hash/size")
        check(f"source_files_hash:{name}", len(expected_files) > 0 and not bad and total == rec.get("selected_bytes", -1),
              f"files={len(expected_files)} bytes={total} bad={bad[:5]}")
        check(f"repo_urls_https:{name}", str(rec.get("url", "")).startswith("https://github.com/"), str(rec.get("url")))

    # Static SIGReg source assertions from pinned official files
    ep = refs / "LeJEPA/lejepa/univariate/epps_pulley.py"
    sl = refs / "LeJEPA/lejepa/multivariate/slicing.py"
    if ep.is_file() and sl.is_file():
        e = ep.read_text(); s = sl.read_text()
        static_ok = all(tok in e for tok in [
            "t = torch.linspace(0, t_max, n_points", "dt = t_max / (n_points - 1)",
            "weights = torch.full((n_points,), 2 * dt", "weights[[0, -1]] = dt",
            "exp_()", "cos_vals.mean(-3)", "sin_vals.mean(-3)",
            "(cos_mean - self.phi).square() + sin_mean.square()", "(err @ self.weights) * N * self.world_size",
        ]) and all(tok in s for tok in [
            "A = torch.randn(proj_shape", "A /= A.norm(p=2, dim=0)", "self.global_step.add_(1)",
            "with torch.no_grad():", "self.univariate_test(x @ A)", "stats.mean()",
        ])
        check("sigreg_static_contract", static_ok, "projection/quadrature/normalization/N-scaling tokens present")
    else:
        check("sigreg_static_contract", False, "pinned LeJEPA source files missing from cache")

    # Public-safe stage directory: no forbidden raw/checkpoint suffix files
    forbidden = []
    for p in stage.rglob("*"):
        if p.is_file() and p.suffix.lower() in FORBIDDEN_SUFFIXES:
            forbidden.append(str(p.relative_to(stage)))
    check("no_forbidden_artifacts_in_stage_dir", not forbidden, f"forbidden={forbidden}")

    # HMC contract / audit docs required content sanity
    hmc_doc = (stage / "CMJ_0P_HMC_TECHNICAL_CONTRACT.md").read_text() if (stage / "CMJ_0P_HMC_TECHNICAL_CONTRACT.md").is_file() else ""
    for token in ["10.13026/t79q-fr32", "CC BY 4.0", "151", "256 Hz", "SN014", "F4-M1", "E1-M2", "chin EMG", "90 + 20 + 20 + 21"]:
        check(f"hmc_contract_token:{token}", token in hmc_doc, token)
    audit_doc = (stage / "CMJ_0P_OFFICIAL_REFERENCE_IMPLEMENTATION_AUDIT.md").read_text() if (stage / "CMJ_0P_OFFICIAL_REFERENCE_IMPLEMENTATION_AUDIT.md").is_file() else ""
    for token in ["2511.08544", "10.24963/ijcai.2024/650", "c293d291", "e9e926a6", "20f6e24b", "f739b366", "2f11912f", "adb3b4ae", "CC BY-NC 4.0", "epoch"]:
        check(f"audit_token:{token}", token in audit_doc, token)

    sigreg_probe = None
    if args.with_sigreg_probe:
        try:
            sys.path.insert(0, str(refs / "LeJEPA"))
            import torch
            import lejepa
            EP = lejepa.univariate.EppsPulley
            S = lejepa.multivariate.SlicingUnivariateTest
            g = torch.Generator().manual_seed(0)
            x = torch.randn(32, 8, generator=g)
            test = EP(t_max=3, n_points=17)
            val = test(x)
            check("sigreg_probe_epps_shape_finite", tuple(val.shape) == (8,) and bool(torch.isfinite(val).all()), f"shape={tuple(val.shape)}")
            x2 = torch.randn(32, 8, generator=torch.Generator().manual_seed(1), requires_grad=True)
            loss_fn = S(univariate_test=test, num_slices=8, reduction="mean")
            loss = loss_fn(x2)
            loss.backward()
            grad_ok = bool(torch.isfinite(x2.grad).all()) and float(x2.grad.norm()) > 0
            check("sigreg_probe_gradient_to_x", grad_ok, f"grad_norm={float(x2.grad.norm()):.6g}")
            a = S(univariate_test=test, num_slices=8)
            b = S(univariate_test=test, num_slices=8)
            xdet = torch.randn(32, 8, generator=torch.Generator().manual_seed(3))
            l0a, l0b = a(xdet), b(xdet)
            check("sigreg_probe_seed_determinism", bool(torch.equal(l0a.detach(), l0b.detach())) and int(a.global_step) == 1, f"step={int(a.global_step)}")
            sigreg_probe = {
                "epps_mean": float(val.mean().detach()), "slice_loss": float(loss.detach()),
                "grad_norm": float(x2.grad.norm()), "global_step": int(a.global_step),
            }
        except Exception as exc:  # pragma: no cover
            check("sigreg_probe_exception", False, f"{type(exc).__name__}: {exc}")

    out = {
        "status": "VERIFIED" if not failures else "FAILED",
        "check_count": len(checks),
        "failure_count": len(failures),
        "failures": failures,
        "checks": checks,
        "sigreg_probe": sigreg_probe,
        "manifest_selected_bytes": manifest.get("totals", {}),
    }
    print(json.dumps(out, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
