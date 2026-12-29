#!/usr/bin/env python3
"""Independent verifier for P6-B0-R statistical/calibration/implementation/resource audit.

Public-safe synthetic-only verifier. Recomputes key counts/support overlap/
readout parity independently, verifies P6-B0 byte preservation and decision
`AMENDMENT_REQUIRED`, checks reports/amendments contain required evidence and
proposed-only language, runs the production synthetic tests fresh, scans public
files for private data, and writes a public-safe verification receipt.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
P6B0_DIR = REPO / "pilot/transfer/p6/p6b0"
RECEIPT = HERE / "P6B0R_VERIFICATION_RECEIPT.json"
DECISION = "AMENDMENT_REQUIRED"
RESULTS_PATH = HERE / "P6B0R_SYNTHETIC_AUDIT_RESULTS.json"

REQUIRED = [
    "P6B0R_STATISTICAL_VALIDITY_AUDIT.md",
    "P6B0R_CALIBRATION_SUPPORT_AUDIT.md",
    "P6B0R_IMPLEMENTATION_RESOURCE_AUDIT.md",
    "P6B0R_PROPOSED_PROTOCOL_AMENDMENTS.md",
    "P6B0R_VERIFICATION_REPORT.md",
    "P6B0R_VERIFICATION_RECEIPT.json",
    "P6B0R_NEXT_STAGE_PROPOSAL.md",
]
EXTRA = [
    "P6B0R_SCIENTIFIC_CLAIM_AUDIT.md",
    "P6B0R_SOURCE_REFERENCES.md",
    "P6B0R_SYNTHETIC_AUDIT_RESULTS.json",
    "p6b0r_audit_core.py",
    "test_p6b0r.py",
    "p6b0r_independent_verify.py",
]
EXPECTED_P6B0_HASHES = {
    "P6B0_FROZEN_CONFIG.json": "3ef118584accb3e46152afc2d6a12351edb150bb0a41ce3a47529c476f3bab92",
    "P6B0_ALLOCATION_MANIFEST.json": "692ff8d12b58274d1e4c2ac905ab1c0bd8f951e79edae36676e0f6f7ae44215b",
    "P6B0_VERIFICATION_RECEIPT.json": "0431d133569fa71966cd28fdade71678349513aaa0f541d5412d830e8c4ade1f",
}
EXPECTED_RESULTS_SHA = "5466a7c19c4d2577bc59df587225d120067f40fb773671f7de592d1b03a14b8e"

checks = 0
failures = []
categories: dict[str, int] = {}


def check(cond: bool, label: str, cat: str = "general"):
    global checks
    checks += 1
    categories[cat] = categories.get(cat, 0) + 1
    if not cond:
        failures.append(label)


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_text(name: str) -> str:
    p = HERE / name
    return p.read_text(encoding="utf-8", errors="replace") if p.is_file() else ""


def independent_signflip_count(x: np.ndarray) -> tuple[int, int]:
    x = np.asarray(x, float)
    signs = np.array(list(itertools.product((-1.0, 1.0), repeat=len(x))), float)
    obs = float(x.sum())
    flips = signs @ x
    tol = 1e-12 * max(1.0, abs(obs))
    cle = int(np.sum(flips <= obs + tol))
    cage = int(np.sum(np.abs(flips) >= abs(obs) - tol))
    return cle, cage


def independent_calibration_overlap(one_step: bool = False):
    def trig(label):
        return label * 420 - (1 if (one_step and label >= 101) else 0)
    sup_start = trig(41) - 3200
    sup_end = trig(541)
    proposed = list(range(8, 40)) + list(range(542, 574))
    overlap = []
    for lab in proposed:
        w0, w1 = trig(lab) - 3200, trig(lab)
        lo, hi = max(w0, sup_start), min(w1, sup_end)
        if hi >= lo:
            overlap.append(lab)
    disjoint = [lab for lab in range(8, 575) if lab not in proposed and 8 <= lab <= 574]
    # All off-support labels
    off = list(range(8, 41)) + list(range(542, 575))
    off_disjoint = []
    for lab in off:
        w0, w1 = trig(lab) - 3200, trig(lab)
        if min(w1, sup_end) < max(w0, sup_start):
            off_disjoint.append(lab)
    return overlap, off_disjoint, proposed


def independent_counts_and_storage():
    folds, draws, budgets, Ns = 4, 12, [1440, 720, 360], [3, 6, 9]
    alloc = folds * draws * len(budgets) * len(Ns)
    primary = alloc * 6; glob = alloc * 5; pca = alloc * 6 * 2
    base_outer = primary * 3 + glob * 2 + pca
    base_inner = primary * 3 + glob * 3 + pca * 3
    base_solves = primary * 40 + primary + primary + pca * 40 + glob * 40 + glob
    bridge_cells = alloc * 4
    bridge_outer = bridge_cells * 2
    bridge_inner = bridge_cells * 3
    bridge_solves = bridge_cells * 40 + bridge_cells
    dims = [380, 1140, 800, 800, 1536, 256]
    gdims = [95, 285, 200, 200, 768]
    bdims = [520, 1924, 800, 800]
    cache = (sum(dims) + sum(gdims) + sum(bdims)) * 501 * 4 * 15
    # Predictions
    pred_cond = 15 * 501 * 64 * 4
    conds_base = 6 * 3 * 3 * 12 * 3 + 5 * 3 * 3 * 12 * 2 + 2 * 6 * 3 * 3 * 12
    conds_bridge = 4 * 3 * 3 * 12 * 2

    def art(d, B, k=None):
        elems = (2 * d + d * 64 + 64 + min(B, d)) if k is None else (2 * d + d * k + k * 64 + 64 + min(B, k))
        return elems * 8 + 12000

    base_fit = 0
    bridge_fit = 0
    for B in budgets:
        cpb = 4 * 12 * 3
        for d in dims:
            base_fit += cpb * 3 * art(d, B)
        for d in gdims:
            base_fit += cpb * 2 * art(d, B)
        for d in dims:
            for k in (64, 128):
                base_fit += cpb * art(d, B, k)
        for d in bdims:
            bridge_fit += cpb * 2 * art(d, B)
    base_raw = cache + conds_base * pred_cond + base_fit
    bridge_raw = base_raw + bridge_fit + conds_bridge * pred_cond
    return {
        "base_outer": base_outer, "base_inner": base_inner, "base_solves": base_solves,
        "bridge_outer": bridge_outer, "bridge_inner": bridge_inner, "bridge_solves": bridge_solves,
        "total_outer": base_outer + bridge_outer,
        "total_inner": base_inner + bridge_inner,
        "total_solves": base_solves + bridge_solves,
        "cache": cache, "pred_cond": pred_cond,
        "base_fit": base_fit, "bridge_fit": bridge_fit,
        "base_raw": base_raw, "bridge_raw": bridge_raw,
    }


def check_deliverables_and_reports():
    pub_files = sorted(p for p in HERE.iterdir() if p.is_file())
    for name in REQUIRED + EXTRA:
        p = HERE / name
        check(p.is_file() and p.stat().st_size > 0, f"required deliverable nonempty: {name}", "deliverables")
    check(DECISION in read_text("P6B0R_VERIFICATION_REPORT.md"), "verification report contains decision", "decision")
    check(DECISION in read_text("P6B0R_PROPOSED_PROTOCOL_AMENDMENTS.md"), "proposed amendments contains decision", "decision")
    check(DECISION in read_text("P6B0R_NEXT_STAGE_PROPOSAL.md"), "next-stage proposal contains decision", "decision")
    nsp = read_text("P6B0R_NEXT_STAGE_PROPOSAL.md")
    check("NOT AUTHORIZED" in nsp.upper() or "not authorized" in nsp, "next-stage proposal explicitly not authorized", "decision")
    pa = read_text("P6B0R_PROPOSED_PROTOCOL_AMENDMENTS.md")
    check("NOT APPLIED" in pa.upper() and "researcher" in pa.lower(), "proposed amendments not applied, require researcher approval", "decision")
    for name in ("P6B0R_PROPOSED_PROTOCOL_AMENDMENTS.md", "P6B0R_SCIENTIFIC_CLAIM_AUDIT.md"):
        t = read_text(name)
        check("F1" in t and "F2" in t and "M1" in t and "M2" in t, f"{name} distinguishes F1/F2 vs M1/M2", "claim")
        check("P7-A1a" in t and "TECHNICAL_NO_GO" in t, f"{name} preserves P7-A1a NO_GO", "claim")
    # Required evidence strings in audits
    stat = read_text("P6B0R_STATISTICAL_VALIDITY_AUDIT.md")
    for phrase in ("Bengio", "Nadeau", "Holm", "Phipson", "exact enumeration", "correlated-null", "AMENDMENT_REQUIRED"):
        check(phrase.lower() in stat.lower(), f"statistical audit references/contains: {phrase}", "statistical")
    cal = read_text("P6B0R_CALIBRATION_SUPPORT_AUDIT.md")
    for phrase in ("13 overlapping", "51", "52", "34..39", "542..548", "calib64_disjoint", "INFEASIBLE", "full-record", "RobustScaler"):
        check(phrase.lower() in cal.lower(), f"calibration audit contains: {phrase}", "calibration")
    imp = read_text("P6B0R_IMPLEMENTATION_RESOURCE_AUDIT.md")
    for phrase in ("20,736", "34,992", "475,632", "20,109,934,944", "308,219,904", "SVD reuse", "smoke gate"):
        check(phrase.lower() in imp.lower(), f"implementation audit contains: {phrase}", "implementation")
    amendments = pa
    for phrase in ("A1", "A2", "A3", "A4", "calib52_edge_rawwindow_nonindependent", "20,736", "34,992", "475,632", "predeclared"):
        check(phrase.lower() in amendments.lower(), f"proposed amendments contains: {phrase}", "amendments")
    # Public safety scan
    patterns = [r"/panfs/", r"/home/", r"\.work/runs", r"\b(?:sub|Sub)-\d+\b", r"private_allowlist", r"c605cdf8f842fd", r"BEGIN PRIVATE KEY"]
    for p in pub_files:
        if p.name == "p6b0r_independent_verify.py":
            continue
        if p.suffix in (".npz", ".nii", ".gz", ".eeg", ".vhdr", ".vmrk", ".pkl", ".pyc", ".pt", ".pth"):
            check(False, f"unexpected private/data file in public review dir: {p.name}", "public_safety")
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        for pat in patterns:
            if re.search(pat, txt, flags=re.IGNORECASE):
                check(False, f"public-safety pattern matched in {p.name}: {pat[:12]}", "public_safety")
    check(True, "public-safety scan executed", "public_safety")
    return pub_files


def check_p6b0_preservation():
    for fn, exp in EXPECTED_P6B0_HASHES.items():
        p = P6B0_DIR / fn
        check(sha_file(p) == exp, f"P6-B0 preserved hash: {fn}", "preservation")
    # Git diff against the verified P6-B0 closeout commit must show no P6-B0 modifications.
    try:
        out = subprocess.check_output(["git", "diff", "--name-only", "82d7e102b787932a010ec5d8ecf5ec9e5b538866", "--", str(P6B0_DIR)], cwd=str(REPO), text=True)
        check(out.strip() == "", "P6-B0 directory byte-identical to closeout commit", "preservation")
    except Exception:
        check(False, "git preservation check execution failed", "preservation")
    check("TECHNICAL_NO_GO" in (REPO / "pilot/transfer/p7/p7a1a/P7A1A_SCIENTIFIC_DECISION.md").read_text(), "P7-A1a NO_GO preserved", "preservation")


def check_synthetic_results_and_independent():
    res = json.loads(RESULTS_PATH.read_text())
    check(res.get("schema") == "p6b0r-synthetic-audit-results-v1" and res.get("stage") == "P6-B0-R", "audit results schema/stage", "results")
    check(res.get("synthetic_only_no_participant_data") is True, "audit results synthetic-only flag", "results")
    check(sha_file(RESULTS_PATH) == EXPECTED_RESULTS_SHA, "audit results hash bound", "results")
    check(res["statistical_correlated_null_simulation"][0]["rho_within_fold"] == 0.0, "simulation includes independent-null sanity rho=0", "statistical")
    stat_by = {r["rho_within_fold"]: r for r in res["statistical_correlated_null_simulation"]}
    for rho in (0.0, 0.5, 0.8, 0.95):
        check(rho in stat_by, f"simulation rho={rho} present", "statistical")
    check(abs(stat_by[0.0]["single_test_rejection_rate_mean_across_hypotheses"] - 0.0494) < 1e-9, "reported rho0 single rejection rate exact", "statistical")
    check(abs(stat_by[0.5]["single_test_rejection_rate_mean_across_hypotheses"] - 0.1310) < 1e-9 and abs(stat_by[0.5]["holm_fwer_rejection_rate"] - 0.2792) < 1e-9, "reported rho0.5 inflation values exact", "statistical")
    check(abs(stat_by[0.8]["single_test_rejection_rate_mean_across_hypotheses"] - 0.17332) < 1e-9 and abs(stat_by[0.8]["holm_fwer_rejection_rate"] - 0.4824) < 1e-9, "reported rho0.8 inflation values exact", "statistical")
    check(abs(stat_by[0.95]["single_test_rejection_rate_mean_across_hypotheses"] - 0.19876) < 1e-9 and abs(stat_by[0.95]["holm_fwer_rejection_rate"] - 0.6012) < 1e-9, "reported rho0.95 inflation values exact", "statistical")
    # Independent exact enumeration arithmetic check on fixed vectors.
    x5 = np.array([-0.04, -0.03, -0.02, -0.01, -0.015])
    cle, cage = independent_signflip_count(x5)
    check(cle == 1 and cage == 2, "independent exact sign-flip n=5 counts 1/32, 2/32", "statistical")
    x12 = np.full(12, -0.02)
    cle12, cage12 = independent_signflip_count(x12)
    check(cle12 == 1 and cage12 == 2, "independent exact sign-flip n=12 counts 1/4096, 2/4096", "statistical")
    # Calibration independent overlap
    for step in (False, True):
        overlap, off_disjoint, proposed = independent_calibration_overlap(step)
        check(overlap == list(range(34, 40)) + list(range(542, 549)), "independent calibration overlap labels exact", "calibration")
        check(len(overlap) == 13, "independent calibration overlap count 13", "calibration")
        check(len([l for l in proposed if l not in overlap]) == 51, "independent proposed raw-window disjoint 51", "calibration")
        check(off_disjoint == list(range(8, 34)) + list(range(549, 575)), "independent optimal raw-window disjoint 52 labels exact", "calibration")
        check(len(off_disjoint) == 52, "independent optimal raw-window disjoint count 52", "calibration")
    c = res["calibration_support_geometry"]
    check(c["False"]["proposed_overlapping_frame_count"] == 13 and c["True"]["proposed_overlapping_frame_count"] == 13, "results JSON overlap invariant to 419 step", "calibration")
    check(c["False"]["all_off_support_raw_window_disjoint_count"] == 52 and c["True"]["all_off_support_raw_window_disjoint_count"] == 52, "results JSON 52 disjoint invariant", "calibration")
    # Counts/storage independent
    ind = independent_counts_and_storage()
    check((ind["base_outer"], ind["base_inner"], ind["base_solves"]) == (17280, 29808, 404784), "independent base matrix counts", "resource")
    check((ind["bridge_outer"], ind["bridge_inner"], ind["bridge_solves"]) == (3456, 5184, 70848), "independent bridge counts", "resource")
    check((ind["total_outer"], ind["total_inner"], ind["total_solves"]) == (20736, 34992, 475632), "independent bridge-inclusive matrix counts", "resource")
    check((ind["cache"], ind["base_fit"], ind["bridge_fit"], ind["bridge_raw"]) == (315750240, 7915221504, 1905776640, 20109934944), "independent storage arithmetic matches audited values", "resource")
    mr = res["matrix_resource_audit"]
    check(mr["bridge_inclusive"]["outer_fits"] == 20736 and mr["bridge_inclusive"]["inner_partitions"] == 34992 and mr["bridge_inclusive"]["ridge_solves_or_equivalent"] == 475632, "results JSON bridge-inclusive counts", "resource")
    check(mr["storage"]["bridge_fit_underestimate_bytes"] == 308219904, "results JSON bridge artifact underestimate", "resource")
    check(mr["storage"]["bridge_inclusive_raw_bytes_refined"] == 20109934944, "results JSON refined raw total", "resource")
    check(mr["storage"]["bridge_inclusive_raw_bytes_refined"] < mr["storage"]["p6b0_proposed_storage_cap"], "refined raw total below proposed 40 GB cap", "resource")
    cfg = json.loads((P6B0_DIR / "P6B0_FROZEN_CONFIG.json").read_text())
    b1 = cfg["planned_stage_resource_projections"]["P6_B1"]
    check(b1["outer_fit_configurations"] == 17280 and b1["estimated_ridge_solves_or_equivalent"] == 404784, "audit detects frozen config base-only projection", "resource")
    # Independent readout parity/PCA/train-only/fixed-df synthetic checks
    rng = np.random.default_rng(20261222)
    X = rng.normal(size=(100, 30)); X[:, 0] = 2.0; Y = rng.normal(size=(100, 4))
    mean = X.mean(0); scale = X.std(0, ddof=0); scale[scale == 0] = 1.0
    Xs = (X - mean) / scale; xc = Xs - Xs.mean(0)
    U, s, Vt = np.linalg.svd(xc, full_matrices=False)
    proj = U.T @ (Y - Y.mean(0)); Ym = Y.mean(0); Xm = Xs.mean(0)
    scaler = StandardScaler(); Xs_sk = scaler.fit_transform(X)
    Xtest = rng.normal(size=(20, 30))
    max_pred = 0.0
    for a in (1e-7, 1.0, 1e5):
        t = a * len(X)
        beta = Vt.T @ ((s / (s * s + t))[:, None] * proj)
        inter = Ym - Xm @ beta
        pred = ((Xtest - mean) / scale) @ beta + inter
        sk = Ridge(alpha=t, fit_intercept=True, solver="svd").fit(Xs_sk, Y)
        max_pred = max(max_pred, float(np.max(np.abs(pred - sk.predict(scaler.transform(Xtest))))))
    check(max_pred < 1e-8, "independent SVD-reuse path parity vs sklearn <1e-8", "readout")
    # fixed-df trace/bisection independent
    fit_df = float(np.sum(s * s / (s * s + 10.0 * len(X))))
    check(abs(fit_df - float(np.trace(xc @ np.linalg.solve(xc.T @ xc + 10.0 * len(X) * np.eye(30), xc.T)))) < 1e-8, "independent effective-df trace identity", "readout")
    # PCA training-only invariance
    pca1 = PCA(n_components=12, svd_solver="full").fit(scaler.transform(X))
    pca2 = PCA(n_components=12, svd_solver="full").fit(scaler.transform(X))
    _ = pca1.transform(scaler.transform(Xtest))
    check(np.array_equal(pca1.components_, pca2.components_), "independent PCA train-only state invariant to test transform", "readout")
    check(res["ridge_profile_and_parity"]["cases"][0]["max_abs_pred_diff_overall"] <= 1e-10, "profile parity recorded <=1e-10", "readout")
    check(res["fixed_df_stability"]["max_achieved_rel_error"] <= 1e-10, "fixed-df stability recorded <=1e-10", "readout")
    check(res["runtime_estimate_from_profile"]["total_fit_svd_reuse_cpu_h"] > 0 and res["runtime_estimate_from_profile"]["conservative_p6b1_total_cpu_h_estimate"] < 24.0, "profile-derived CPU estimate within proposed 24h cap", "resource")


def run_production_tests():
    env = {"PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PATH": "/usr/bin:/bin"}
    t = subprocess.run([sys.executable, str(HERE / "test_p6b0r.py")], cwd=str(HERE), env=env, capture_output=True, text=True, timeout=120)
    ok = t.returncode == 0 and "OK" in (t.stderr + t.stdout)
    check(ok, "production P6-B0-R synthetic test suite fresh PASS", "synthetic")
    return ok


def write_receipt(pub_files, test_ok=None):
    passed = len(failures) == 0
    hashes = {}
    for p in pub_files:
        if p.name == RECEIPT.name:
            continue
        hashes[p.name] = {"bytes": p.stat().st_size, "sha256": sha_file(p)}
    rec = {
        "schema": "p6b0r-verification-receipt-v1",
        "stage": "P6-B0-R",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verification_passed": bool(passed),
        "checks": int(checks),
        "failures_count": len(failures),
        "failures": failures[:100],
        "category_check_counts": categories,
        "decision": DECISION,
        "production_synthetic_test_suite_pass": test_ok,
        "p6b0_preserved_config_sha256": sha_file(P6B0_DIR / "P6B0_FROZEN_CONFIG.json"),
        "p6b0_preserved_manifest_sha256": sha_file(P6B0_DIR / "P6B0_ALLOCATION_MANIFEST.json"),
        "p6b0_preserved_receipt_sha256": sha_file(P6B0_DIR / "P6B0_VERIFICATION_RECEIPT.json"),
        "synthetic_audit_results_sha256": sha_file(RESULTS_PATH) if RESULTS_PATH.is_file() else None,
        "verifier_script_sha256": sha_file(HERE / "p6b0r_independent_verify.py") if (HERE / "p6b0r_independent_verify.py").is_file() else None,
        "public_artifact_hashes_excluding_this_receipt": hashes,
        "public_safe_receipt": True,
        "scope": "P6-B0-R targeted statistical/calibration/implementation/resource/claim audit; planning/source/metadata-allocation/synthetic verification only; no real feature extraction, target decode, scientific fitting/scoring, GPU, payload, checkpoints or shared-environment edits; P6-B1/C/D/P7 not authorized",
    }
    RECEIPT.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"P6B0R VERIFICATION {'PASS' if passed else 'FAIL'} checks={checks} failures={len(failures)} decision={DECISION}")
    for f in failures[:30]:
        print("FAIL:", f)
    return 0 if passed else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-subprocess", action="store_true")
    args = ap.parse_args()
    check_p6b0_preservation()
    try:
        check_synthetic_results_and_independent()
    except Exception as e:
        check(False, f"synthetic/results check exception: {type(e).__name__}: {e}", "results")
    pub_files = check_deliverables_and_reports()
    test_ok = None if args.no_subprocess else run_production_tests()
    return write_receipt(pub_files, test_ok)


if __name__ == "__main__":
    raise SystemExit(main())
