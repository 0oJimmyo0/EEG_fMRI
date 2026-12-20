#!/usr/bin/env python3
"""Portable CMJ-0P replay using persistent private, hash-verified reference artifacts.

Replaces CMJ-0P's transient cache dependency with an explicit configurable persistent
reference root. Does not import production QA/split or adaptation modules; optionally
imports the pinned official LeJEPA/SIGReg code for a tiny CPU synthetic probe only.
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

DEFAULT_REFERENCE_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0a/refs/cmj0p"
EXPECTED_REPOS = {
    "lejepa": ("https://github.com/galilai-group/lejepa", "c293d291ca87cd4fddee9d3fffe4e914c7272052"),
    "tent": ("https://github.com/DequanWang/tent", "e9e926a668d85244c66a6d5c006efbd2b82e83e8"),
    "SAR": ("https://github.com/mr-eggplant/SAR", "20f6e24b17525f34503510afccedc0629b67b7c4"),
    "EATA": ("https://github.com/mr-eggplant/EATA", "f739b3668cc7617e9b9f1979c1a358497a3472c3"),
    "READ": ("https://github.com/XLearning-SCU/2024-ICLR-READ", "2f11912fe6959535928ba5754ce4d5a2cb2661b7"),
    "ATTA": ("https://github.com/ziyujia/ATTA", "adb3b4aeb1b12ed648d2177f619204112c362182"),
}
FOLDERS = {"lejepa": "LeJEPA", "tent": "tent", "SAR": "SAR", "EATA": "EATA", "READ": "READ", "ATTA": "ATTA"}
EXPECTED_CMJ0P_FILES = {
    "CMJ_0P_HMC_TECHNICAL_CONTRACT.md": "6fea0d82740074161875d1f581ff78e713d81451ae499448ba835fd606f8a7c5",
    "CMJ_0P_OFFICIAL_REFERENCE_IMPLEMENTATION_AUDIT.md": "4e64241147eb0152128c0c690dc20cc9f6f6adab4e48442ca86c344b0d1fd8aa",
    "CMJ_0P_SOURCE_PROVENANCE_MANIFEST.json": "2abc2aea8fb4491ce2bd57052eef927c486c33af138b3e6bb6be65d42c6519c7",
    "CMJ_0P_IMPLEMENTATION_READINESS_REPORT.md": "dee9c69a83166ec030ce1d5a47bb4bb712264af7985095f723807a1710a00c9f",
    "CMJ_0P_INDEPENDENT_VERIFICATION_REPORT.md": "d1a1e2544c26bc390097370404cdaccec2cf9f629f9026de205e35bae789d0c2",
    "CMJ_0P_RESOURCE_CONSUMPTION_RECEIPT.json": "3af710553e5aad1ba9103cff095fb30a0d856a435cb7d6a80e6a59165f54c335",
    "verify_cmj0p.py": "9b8dda1ecdc28df82a5499204813f141c715c7da2033b860cfadc9d3142dfc25",
}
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
    ap.add_argument("--cmj0p-dir", default=str(Path(__file__).resolve().parent.parent / "cmj0p"))
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--reference-root", default=os.environ.get("CMJ0P_REFERENCE_ROOT", DEFAULT_REFERENCE_ROOT))
    ap.add_argument("--with-sigreg-probe", action="store_true")
    args = ap.parse_args()
    stage = Path(args.stage_dir).resolve()
    cmj0p_dir = Path(args.cmj0p_dir).resolve()
    manifest_path = Path(args.manifest).resolve() if args.manifest else cmj0p_dir / "CMJ_0P_SOURCE_PROVENANCE_MANIFEST.json"
    ref_root = Path(args.reference_root).resolve()
    checks = []
    failures = []

    def check(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            failures.append(f"{name}: {detail}")

    # 1. Original CMJ-0P deliverables preserved byte-for-byte
    for name, expected in EXPECTED_CMJ0P_FILES.items():
        p = cmj0p_dir / name
        ok = p.is_file() and sha256(p) == expected
        check(f"cmj0p_original_preserved:{name}", ok, f"bytes={p.stat().st_size if p.is_file() else 0}")

    # 2. Explicit configurable persistent reference root; no transient-cache dependency
    check("reference_root_absolute", ref_root.is_absolute(), str(ref_root))
    check("reference_root_not_transient_cache",
          not any(tok in str(ref_root) for tok in ["codex-tmp", "cmj0p_refs", "cmj0p_meta", "/.cache/"]),
          str(ref_root))
    check("reference_root_layout",
          (ref_root / "hmc_metadata").is_dir() and (ref_root / "reference_implementations").is_dir(),
          "hmc_metadata + reference_implementations present")

    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    check("manifest_schema", manifest.get("schema") == "cmj0p-source-provenance-v1", str(manifest.get("schema")))
    hmc = manifest.get("hmc_sleep_staging", {})
    check("hmc_version_doi", hmc.get("version") == "1.1" and hmc.get("doi") == "10.13026/t79q-fr32", "v1.1/DOI")
    check("hmc_license", "CC BY 4.0" in str(hmc.get("license")), str(hmc.get("license")))
    check("hmc_no_recordings", hmc.get("physiological_recordings_downloaded") == 0 and hmc.get("annotation_files_downloaded") == 0,
          "zero recording/annotation downloads")

    # 3. Persistent HMC metadata hash/invariant checks
    meta = ref_root / "hmc_metadata"
    hmc_manifest = {x["path"]: x for x in hmc.get("downloaded_metadata_files", [])}
    for name in ["RECORDS", "Subjects_info_aggregated.txt", "HMCdatabase_quickcheck.xml"]:
        p = meta / name
        ok = p.is_file() and name in hmc_manifest
        if ok:
            rec = hmc_manifest[name]
            ok = p.stat().st_size == rec["bytes"] and sha256(p) == rec["sha256"]
            check(f"hmc_metadata_hash:{name}", ok, f"bytes={p.stat().st_size} sha256={sha256(p)}")
        else:
            check(f"hmc_metadata_hash:{name}", False, "missing persistent file or manifest entry")
    sums = meta / "SHA256SUMS.txt"
    if sums.is_file():
        lines = [l for l in sums.read_text().splitlines() if l.strip()]
        check("hmc_SHA256SUMS_structure", len(lines) == 457, f"lines={len(lines)} bytes={sums.stat().st_size}")
    else:
        check("hmc_SHA256SUMS_structure", False, "persistent official SHA256SUMS.txt missing")
    records_path = meta / "RECORDS"
    if records_path.is_file():
        records = [l.strip().replace("recordings/", "").replace(".edf", "") for l in records_path.read_text().splitlines() if l.strip()]
        missing = sorted(set(f"SN{i:03d}" for i in range(1, 155)) - set(records))
        check("hmc_record_count_unique", len(records) == 151 and len(set(records)) == 151,
              f"count={len(records)} unique={len(set(records))}")
        check("hmc_v11_exclusions", missing == ["SN014", "SN064", "SN135"] and all(x not in records for x in missing),
              f"absent={missing}")
    subjects_path = meta / "Subjects_info_aggregated.txt"
    if subjects_path.is_file():
        txt = subjects_path.read_text()
        check("hmc_demographics_sum_151",
              bool(re.search(r"85 M / 66 F", txt)) and bool(re.search(r"Age 53\.9 \(15\.4\)", txt)),
              "85M/66F, 53.9(15.4)")
    qc_path = meta / "HMCdatabase_quickcheck.xml"
    if qc_path.is_file():
        root = ET.parse(qc_path).getroot()
        files = root.findall(".//OpenFileList/File")
        labels = [x.text for x in files[0].findall("SignalLabelList/SignalLabel")] if files else []
        check("hmc_quickcheck_channels", labels == HMC_EXPECTED_CHANNELS, f"n={len(labels)} labels={labels}")

    # 4. Persistent reference source hashes
    refs = ref_root / "reference_implementations"
    for name, (url, commit) in EXPECTED_REPOS.items():
        rec = manifest.get("reference_implementations", {}).get(name, {})
        check(f"pin:{name}", rec.get("url") == url and rec.get("commit") == commit,
              f"{rec.get('url')} @ {rec.get('commit')}")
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

    # 5. Static SIGReg source contract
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
        check("sigreg_static_contract", False, "persistent LeJEPA source files missing")

    # 6. No forbidden raw/checkpoint artifacts in public-safe stage or CMJ-0P dirs
    forbidden = []
    for base_dir in (stage, cmj0p_dir):
        for p in base_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in FORBIDDEN_SUFFIXES:
                forbidden.append(str(p))
    check("no_forbidden_artifacts_in_public_stage_dirs", not forbidden, f"forbidden={forbidden}")

    # 7. Document content sanity tokens
    hmc_doc = (cmj0p_dir / "CMJ_0P_HMC_TECHNICAL_CONTRACT.md").read_text() if (cmj0p_dir / "CMJ_0P_HMC_TECHNICAL_CONTRACT.md").is_file() else ""
    for token in ["10.13026/t79q-fr32", "CC BY 4.0", "151", "256 Hz", "SN014", "F4-M1", "E1-M2", "chin EMG", "90 + 20 + 20 + 21"]:
        check(f"hmc_contract_token:{token}", token in hmc_doc, token)
    audit_doc = (cmj0p_dir / "CMJ_0P_OFFICIAL_REFERENCE_IMPLEMENTATION_AUDIT.md").read_text() if (cmj0p_dir / "CMJ_0P_OFFICIAL_REFERENCE_IMPLEMENTATION_AUDIT.md").is_file() else ""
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
            check("sigreg_probe_epps_shape_finite", tuple(val.shape) == (8,) and bool(torch.isfinite(val).all()),
                  f"shape={tuple(val.shape)}")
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
            check("sigreg_probe_seed_determinism",
                  bool(torch.equal(l0a.detach(), l0b.detach())) and int(a.global_step) == 1,
                  f"step={int(a.global_step)}")
            sigreg_probe = {
                "epps_mean": float(val.mean().detach()), "slice_loss": float(loss.detach()),
                "grad_norm": float(x2.grad.norm()), "global_step": int(a.global_step),
            }
        except Exception as exc:
            check("sigreg_probe_exception", False, f"{type(exc).__name__}: {exc}")

    out = {
        "status": "VERIFIED" if not failures else "FAILED",
        "check_count": len(checks), "failure_count": len(failures), "failures": failures,
        "checks": checks, "sigreg_probe": sigreg_probe,
        "reference_root": str(ref_root),
        "manifest": str(manifest_path),
        "original_cmj0p_preserved": all(c["ok"] for c in checks if c["name"].startswith("cmj0p_original_preserved:")),
    }
    print(json.dumps(out, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
