#!/usr/bin/env python3
"""Independent synthetic implementation verification for P6-B1 production stack.

Runs BEFORE any real-data access. Independently recomputes matrix accounting,
decision-rule boundaries, Ridge/PCA/fixed-df/common-reference math against
scikit-learn/NumPy references, verifies frozen/preserved bindings, public
safety, extraction target-free import separation and fresh production tests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
P6B0 = REPO / "pilot/transfer/p6/p6b0"
P6B0R = REPO / "pilot/transfer/p6/p6b0-review"
P6BOA = REPO / "pilot/transfer/p6/p6b0-amendment"
RECEIPT = HERE / "P6B1_IMPLEMENTATION_VERIFICATION_RECEIPT.json"
BASE_COMMIT = "2e20af3bb4ab69158841a812d0dc7db28e311770"
DECISION_OK = "IMPLEMENTATION_READY_FOR_REAL_DATA_SMOKE"
DECISION_BAD = "NOT_READY"
EXPECTED = {
    "P6B0A_CONFIG": ("pilot/transfer/p6/p6b0-amendment/P6B0A_FROZEN_CONFIG.json", "94118b5733d1aa03c431898f80f2f19630c9e77dbc62718316bf26e98a95cb75"),
    "P6B0A_LEDGER": ("pilot/transfer/p6/p6b0-amendment/P6B0A_RESOURCE_LEDGER.json", "582805335c0c55e5f56f682aa9569a84604bff7bb3a3384795420cf0b04484f0"),
    "P6B0_CONFIG": ("pilot/transfer/p6/p6b0/P6B0_FROZEN_CONFIG.json", "3ef118584accb3e46152afc2d6a12351edb150bb0a41ce3a47529c476f3bab92"),
    "MANIFEST": ("pilot/transfer/p6/p6b0/P6B0_ALLOCATION_MANIFEST.json", "692ff8d12b58274d1e4c2ac905ab1c0bd8f951e79edae36676e0f6f7ae44215b"),
    "P6B1_CONFIG": ("pilot/transfer/p6/p6b1/P6B1_FROZEN_CONFIG.json", "5877eff773b5bbb6aa0bb39c2e228de0762d500c760a5e9698d0413878d93ade"),
}
REQUIRED = [
    "P6B1_FROZEN_CONFIG.json",
    "p6b1_common.py", "p6b1_data.py", "p6b1_targets.py", "p6b1_fitting.py",
    "p6b1_extract.py", "p6b1_extract_smoke.py", "p6b1_readout_smoke.py",
    "test_p6b1.py", "P6B1_IMPLEMENTATION_VERIFICATION_REPORT.md",
]
checks = 0
failures: list[str] = []
categories: dict[str, int] = {}


def check(cond: bool, label: str, cat: str = "general") -> None:
    global checks
    checks += 1
    categories[cat] = categories.get(cat, 0) + 1
    if not cond:
        failures.append(label)


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def independent_matrix_counts() -> dict[str, int]:
    allocations = 4 * 12 * 3 * 3
    base_outer = 0; base_inner = 0; base_solves = 0
    bridge_outer = 0; bridge_inner = 0; bridge_solves = 0
    for _ in range(allocations):
        for _fam in range(6):  # primary ordered A/H/C
            base_outer += 3; base_inner += 3; base_solves += 40 + 1 + 1
        for _fam in range(5):  # global A/C
            base_outer += 2; base_inner += 3; base_solves += 40 + 1
        for _fam in range(6):
            for _rank in (64, 128):
                base_outer += 1; base_inner += 3; base_solves += 40
        for _fam in range(4):  # bridge A/C
            bridge_outer += 2; bridge_inner += 3; bridge_solves += 40 + 1
    return {
        "base_outer": base_outer, "base_inner": base_inner, "base_solves": base_solves,
        "bridge_outer": bridge_outer, "bridge_inner": bridge_inner, "bridge_solves": bridge_solves,
        "total_outer": base_outer + bridge_outer, "total_inner": base_inner + bridge_inner, "total_solves": base_solves + bridge_solves,
    }


def independent_bisection(s: np.ndarray, target: float, iterations: int = 300) -> float:
    s2 = np.asarray(s, float) ** 2
    rank = int(np.sum(np.asarray(s) > 0))
    if not (0 < target < rank):
        raise ValueError("target outside range")
    def df(t: float) -> float:
        return float(np.sum(s2 / (s2 + t))) if t > 0 else float(rank)
    lo, hi = 0.0, 1.0
    while df(hi) > target:
        hi *= 4.0
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        if df(mid) > target:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def independent_oracle(i1440, i720, parts, folds, invalid=False):
    if invalid:
        return "TECHNICAL_INVALID_OR_BLOCKED"
    ok = (i1440 <= -0.01) and (i720 < 0.0) and (sum(x < 0.0 for x in parts) >= 9) and all(x < 0.0 for x in folds)
    return "DISCOVERY_COHORT_SUPPORTED_EXPLORATORY" if ok else "NOT_DISCOVERY_COHORT_SUPPORTED_EXPLORATORY"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-subprocess", action="store_true")
    args = ap.parse_args()
    started = time.monotonic()
    # preservation
    for key, (rel, exp) in EXPECTED.items():
        p = REPO / rel
        check(p.is_file() and sha_file(p) == exp, f"preserved/frozen hash {key}", "preservation")
    for label, rel in [("P6-B0", "pilot/transfer/p6/p6b0"), ("P6-B0-R", "pilot/transfer/p6/p6b0-review"), ("P6-B0-A", "pilot/transfer/p6/p6b0-amendment")]:
        try:
            diff = subprocess.check_output(["git", "diff", "--name-only", BASE_COMMIT, "--", rel], cwd=str(REPO), text=True).strip()
            check(diff == "", f"{label} byte-identical to base commit", "preservation")
        except Exception:
            check(False, f"git preservation failed {label}", "preservation")
    # deliverables/public safety
    for name in REQUIRED:
        p = HERE / name
        check(p.is_file() and p.stat().st_size > 0, f"required file nonempty: {name}", "deliverables")
    report = (HERE / "P6B1_IMPLEMENTATION_VERIFICATION_REPORT.md").read_text() if (HERE / "P6B1_IMPLEMENTATION_VERIFICATION_REPORT.md").is_file() else ""
    check(DECISION_OK in report, "implementation report contains decision", "decision")
    report_safety_ok = True
    patterns = ["/" + "panfs/", "." + "work" + "/runs", r"\b(?:sub|Sub)" + r"-\d+\b", r"\b(?:sub|Sub)\d+" + r"(?:-scan\d+)?\b", "private" + "_allowlist", "private" + "_frozen", "BEGIN " + "PRIVATE KEY"]
    binary_ext = {".npz", ".npy", ".nii", ".gz", ".eeg", ".vhdr", ".vmrk", ".pkl", ".pyc", ".pt", ".pth"}
    for p in sorted(HERE.iterdir()):
        if not p.is_file() or p.name in ("p6b1_impl_independent_verify.py", RECEIPT.name):
            continue
        if p.suffix.lower() in binary_ext:
            check(False, f"unexpected binary/data public file: {p.name}", "public_safety")
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        for pat in patterns:
            if re.search(pat, txt, flags=re.IGNORECASE):
                check(False, f"public-safety pattern in {p.name}", "public_safety")
    check(True, "public-safety scan executed on P6-B1 public files", "public_safety")
    # config smoke gate exact copy of P6-B0-A smoke gate tolerances
    cfg = json.loads((HERE / "P6B1_FROZEN_CONFIG.json").read_text())
    b0a = json.loads((REPO / EXPECTED["P6B0A_CONFIG"][0]).read_text())
    check(cfg["smoke_predeclaration"]["predeclared_tolerances_from_A3_smoke_gate"]["readout_numeric_tolerances"] == b0a["smoke_gate"]["readout_smoke"]["numeric_tolerances"], "smoke readout tolerances equal P6-B0-A", "config")
    check(cfg["smoke_predeclaration"]["predeclared_tolerances_from_A3_smoke_gate"]["extraction_repeat_tolerances"] == b0a["smoke_gate"]["extraction_smoke"]["repeat_determinism_tolerances_from_p6a1"], "smoke extraction tolerances equal P6-B0-A", "config")
    check(cfg["smoke_predeclaration"]["allocation_id"] == "u1-d00-B360-N3", "predeclared allocation id", "config")
    manifest = json.loads((REPO / EXPECTED["MANIFEST"][0]).read_text())
    alloc = [a for a in manifest["allocations"] if a["allocation_id"] == "u1-d00-B360-N3"][0]
    check(cfg["smoke_predeclaration"]["allocation"] == alloc, "predeclared allocation matches manifest", "config")
    check(cfg["smoke_predeclaration"]["inner_partition"] == manifest["inner_partitions"][alloc["inner_partition_key"]], "predeclared inner partition matches manifest", "config")
    # independent math + production parity
    sys.path.insert(0, str(HERE))
    import p6b1_common as common
    import p6b1_fitting as fit
    im = independent_matrix_counts()
    check((im["base_outer"], im["base_inner"], im["base_solves"]) == (17280, 29808, 404784), "independent base matrix counts", "matrix")
    check((im["bridge_outer"], im["bridge_inner"], im["bridge_solves"]) == (3456, 5184, 70848), "independent bridge counts", "matrix")
    check((im["total_outer"], im["total_inner"], im["total_solves"]) == (20736, 34992, 475632), "independent bridge-inclusive counts", "matrix")
    pm = fit.enumerate_full_matrix()
    check(pm["bridge_inclusive_outer_fits"] == im["total_outer"] and pm["bridge_inclusive_inner_partitions"] == im["total_inner"] and pm["bridge_inclusive_ridge_solves_or_equivalent"] == im["total_solves"], "production matrix enumeration matches independent", "matrix")
    # production config consistent with matrix immutable arrays
    check(len(manifest["allocations"]) == 432 and len(manifest["inner_partitions"]) == 100, "manifest 432/100", "matrix")
    rng = np.random.default_rng(20261220)
    X = rng.normal(size=(240, 80)); X[:, 0] = 3.0; X[:, 1] = X[:, 2]
    Y = rng.normal(size=(240, 6))
    Xe = rng.normal(size=(40, 80))
    state = fit.prepare_design_state(X, Y)
    sc = StandardScaler().fit(X); Xs = sc.transform(X)
    for alpha in (1e-7, 1e-4, 1e-2, 1.0, 1e3, 1e5):
        params = fit.ridge_params(state, alpha * 240)
        pred = fit.predict_params(state, params, Xe)
        sk = Ridge(alpha=alpha * 240, fit_intercept=True, solver="svd").fit(Xs, Y)
        check(float(np.max(np.abs(pred - sk.predict(sc.transform(Xe))))) <= 1e-8, f"independent sklearn ridge prediction parity alpha={alpha}", "readout")
        check(float(np.max(np.abs(params["coef"] - sk.coef_.T))) <= 1e-8, f"independent sklearn coef parity alpha={alpha}", "readout")
    # fixed df independent bisection
    for target in (0.01 * 240, 7.2, 2.4):
        sol = fit.solve_alpha_actual_for_df(state["singular_values"], target)
        t_ind = independent_bisection(state["singular_values"], target)
        check(abs(sol["alpha_actual"] - t_ind) / t_ind <= 1e-9 and abs(sol["achieved_df"] - target) / target <= 1e-8, f"independent fixed-df parity target={target}", "readout")
    # PCA parity/train invariance/rank cap
    for K in (64,):
        sp = fit.prepare_design_state(X, Y, pca_rank=K)
        pca = PCA(n_components=K, svd_solver="full").fit(Xs)
        check(float(np.max(np.abs(sp["pca"]["explained_variance_ratio"] - pca.explained_variance_ratio_))) <= 1e-10, "independent PCA explained ratio parity", "readout")
        params = fit.ridge_params(sp, 10.0 * 240)
        pred = fit.predict_params(sp, params, Xe)
        sk = Ridge(alpha=10.0 * 240, fit_intercept=True, solver="svd").fit(pca.transform(Xs), Y)
        check(float(np.max(np.abs(pred - sk.predict(pca.transform(sc.transform(Xe)))))) <= 1e-5, "independent PCA prediction parity", "readout")
        before = {k: np.asarray(sp["pca"][k]).copy() for k in ("components", "explained_variance_ratio", "pca_mean")}
        _ = fit.transform_design(sp, Xe); _ = fit.transform_design(sp, Xe + 1.0)
        check(all(np.array_equal(sp["pca"][k], v) for k, v in before.items()), "PCA fitted state train-only invariant", "readout")
        try:
            fit.prepare_design_state(X, Y, pca_rank=241)
            check(False, "PCA rank cap fail-closed", "readout")
        except common.P6B1Error:
            check(True, "PCA rank cap fail-closed", "readout")
    # common reference inverse
    tg = {f"s{i}": rng.normal(size=(501, 64)) for i in range(11)}
    ref = fit.common_reference_variance_from_targets(tg)
    pred = rng.normal(size=(501, 64))
    m1 = fit.scan_metrics(pred, tg["s0"], ref["variance"]); m2 = fit.scan_metrics(pred, tg["s0"], ref["variance"] * 1000.0)
    check(abs(m2["common_reference_nmse_roi_macro"] / m1["common_reference_nmse_roi_macro"] * 1000.0 - 1.0) <= 1e-10, "independent common-reference inverse scaling", "readout")
    # decision boundary oracle exhaustive
    mm = 0
    for a in (-1.0, -0.01, float(np.nextafter(-0.01, 0.0)), 0.0):
        for b in (-1.0, float(np.nextafter(0.0, -1.0)), 0.0):
            for parts in ([-0.1] * 9 + [0.0, 0.0, 0.0], [-0.1] * 8 + [0.0, 0.0, 0.0, 0.1]):
                for folds in ([-0.1] * 4, [-0.1, 0.0, -0.1, -0.1]):
                    if fit.classify_representation(a, b, parts, folds)["label"] != independent_oracle(a, b, parts, folds):
                        mm += 1
    check(mm == 0, "amended decision boundary oracle exhaustive parity", "decision")
    check(fit.classify_representation(-1, -1, [-1] * 12, [-1] * 4, technical_invalidation=True)["label"] == "TECHNICAL_INVALID_OR_BLOCKED", "technical invalidation override", "decision")
    diag = fit.exact_signflip_holm_diagnostics({f"h{i}": [-0.02] * 12 for i in range(10)})
    check(diag["not_a_significance_or_fwer_gate"] and not diag["used_for_supported_classification"] and diag["n_sign_assignments"] == 4096, "sign-flip/Holm diagnostics non-gating", "decision")
    # extraction isolation / guards
    extract_text = (HERE / "p6b1_extract.py").read_text() + (HERE / "p6b1_extract_smoke.py").read_text()
    check("p6b1_targets" not in extract_text, "extraction source does not import/call target loader", "roles")
    old = __import__("os").environ.pop("P6B1_PRIVATE_ROOT", None)
    try:
        try:
            common.private_root_from_env()
            check(False, "private root fails closed without env", "roles")
        except common.P6B1Error:
            check(True, "private root fails closed without env", "roles")
    finally:
        if old is not None:
            __import__("os").environ["P6B1_PRIVATE_ROOT"] = old
    # fresh production synthetic suite
    test_ok = None
    if not args.no_subprocess:
        env = {"PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PATH": "/usr/bin:/bin"}
        t = subprocess.run([sys.executable, str(HERE / "test_p6b1.py")], cwd=str(HERE), env=env, capture_output=True, text=True, timeout=180)
        out = t.stderr + t.stdout
        test_ok = bool(t.returncode == 0 and "OK" in out and "Ran " in out)
        check(test_ok, "production P6-B1 synthetic test suite fresh PASS", "tests")
    # receipt
    passed = len(failures) == 0
    decision = DECISION_OK if passed else DECISION_BAD
    post_artifacts = {"P6B1_PREACCESS_FREEZE.json", "P6B1_SMOKE_RESULTS.json", "P6B1_SMOKE_GATE_REPORT.md", "P6B1_SMOKE_GATE_RECEIPT.json"}
    pub_files = sorted(p for p in HERE.iterdir() if p.is_file())
    hashes = {p.name: {"bytes": p.stat().st_size, "sha256": sha_file(p)} for p in pub_files if p.name != RECEIPT.name and p.name not in post_artifacts}
    rec = {
        "schema": "p6b1-implementation-verification-receipt-v1",
        "stage": "P6-B1",
        "phase": "pre_real_data_implementation_verification",
        "created_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verification_passed": bool(passed),
        "checks": int(checks),
        "failures_count": len(failures),
        "failures": failures[:100],
        "category_check_counts": categories,
        "decision": decision,
        "production_synthetic_test_suite_pass": test_ok,
        "config_sha256": sha_file(HERE / "P6B1_FROZEN_CONFIG.json"),
        "verifier_script_sha256": sha_file(HERE / "p6b1_impl_independent_verify.py"),
        "public_artifact_hashes_excluding_this_receipt": hashes,
        "public_safe_receipt": True,
        "scope": "P6-B1 Task 1 production implementation synthetic/independent verification only; zero real-data access before this receipt; full scientific run not authorized",
    }
    RECEIPT.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(f"P6B1 IMPLEMENTATION VERIFICATION {'PASS' if passed else 'FAIL'} checks={checks} failures={len(failures)} decision={decision}")
    for f in failures[:30]:
        print("FAIL:", f)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
