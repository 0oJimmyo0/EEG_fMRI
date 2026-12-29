#!/usr/bin/env python3
"""Fresh public-safe CPU contract tests for P6-D-A (no real data access)."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[3]
for _d in (str(HERE), str(WORKTREE / "pilot/transfer/p6/p6b1"), str(WORKTREE / "pilot/transfer/p6/p6a1")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from p6da_common import P6DA_CONFIG_PATH, assert_public_safe_text, load_json, p6d_allocations, sha256_file, verify_p6da_config


def test_config_and_manifest_contract():
    cfg = verify_p6da_config()
    assert cfg["schema"] == "p6da-frozen-config-v1" and cfg["stage"] == "P6-D-A"
    assert cfg["amendment_A1_transductive"]["outer_models"] == 4320
    assert cfg["amendment_A2_UBM_alternative"]["outer_models"] == 192
    assert cfg["authorization"]["p7_authorized"] is False
    assert cfg["authorization"]["cumulative_caps"]["cpu_core_hours"] == 24.0
    assert cfg["authorization"]["cumulative_caps"]["gpu_hours_a6000"] == 3.0
    assert cfg["authorization"]["cumulative_caps"]["peak_new_p6d_private_storage_bytes"] == 20000000000
    manifest = load_json(WORKTREE / "pilot/transfer/p6/p6b0/P6B0_ALLOCATION_MANIFEST.json")
    assert len(p6d_allocations(manifest)) == 192


def test_public_safety_patterns():
    assert_public_safe_text("P6-D-A public-safe aggregate result 0.123 sample 15")
    bad = ["/" + "panfs/x", "." + "work" + "/runs/x", "sub" + "-001", "private" + "_allowlist"]
    for b in bad:
        try:
            assert_public_safe_text(b)
            raise AssertionError(f"public safety accepted {b}")
        except Exception as exc:
            assert "public-safety" in str(exc)


def test_decomposition_and_ess_fixtures():
    import p6da_score_interventions as sc
    import p6da_task1_diagnostics as diag
    rng = np.random.default_rng(3)
    P = rng.normal(size=(501, 64)); Y = P + rng.normal(scale=0.5, size=(501, 64))
    ref = np.ones(64); fitv = np.ones(64)
    md, dg, _ = sc._scan_metrics(P, Y, ref, fitv)
    for key in ("B2_var", "A2_var", "U_var", "S2_var", "R_var", "common_reference_nmse"):
        assert np.isfinite(md[key])
    assert abs(md["B2_var"] + md["A2_var"] + md["U_var"] - md["common_reference_nmse"]) < 1e-10
    assert abs(md["B2_var"] + md["S2_var"] + md["R_var"] - md["common_reference_nmse"]) < 1e-10
    const = diag._autocorr_ess(np.ones((501, 2)), (5, 10, 20))
    assert const["constant_roi_count"] == 2 and const["K10"]["tau_raw_mean"] is None
    x = rng.normal(size=(501, 2)); ess = diag._autocorr_ess(x, (5, 10, 20))
    assert ess["K10"]["ess_clamped_mean"] is not None and 0 < ess["K10"]["ess_clamped_mean"] <= 501


def test_transductive_and_geometry_fixtures():
    import p6da_transductive_run as tr
    import p6da_task1_diagnostics as diag
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    rng = np.random.default_rng(4)
    Xtr = rng.normal(size=(140, 9)); Xtr[:, 4] = 1.0; Ytr = rng.normal(size=(140, 12)); Xev = rng.normal(size=(40, 9)); Xev[:, 4] = 2.0
    arr, res = tr._transductive_fit_predict(Xtr, Ytr, Xev, 0.1)
    sc = StandardScaler().fit(Xev); rg = Ridge(alpha=0.1 * 140, solver="svd", fit_intercept=True).fit(sc.transform(Xtr), Ytr)
    assert np.allclose(arr["feature_mean"], sc.mean_, atol=1e-10, rtol=0)
    assert np.allclose(arr["feature_scale"], sc.scale_, atol=1e-10, rtol=0)
    assert np.allclose(arr["coef"], rg.coef_.T, atol=1e-6, rtol=0)
    assert np.allclose(arr["intercept"], rg.intercept_, atol=1e-8, rtol=0)
    assert np.allclose(res["prediction"], rg.predict(sc.transform(Xev)), atol=1e-5, rtol=1e-5)
    assert arr["feature_scale"][4] == 1.0
    Z = rng.normal(size=(90, 5)); Z[:, 4] = 0.0
    g = diag._prepare_scan_geometry(Z, (2, 4, 5))
    assert g["bases"][2] is not None and g["bases"][4] is not None and g["bases"][5] is None and g["pr"] > 0


def test_ubm_union_and_window_fixtures():
    import p6da_ubm_extract as ubm
    from sklearn.preprocessing import RobustScaler
    rng = np.random.default_rng(5)
    n_samp = 9000; ends = 5200 + np.arange(501, dtype=np.int64) * 6
    base = rng.normal(scale=8.0, size=(19, n_samp)).astype(np.float32)
    items = [{"slot": 0, "alias": "scan_A", "start": 20, "end": 30}]
    umap, udiag = ubm.allocation_union_intervals({"scan_A": ends}, items)
    scaler = ubm.fit_allocation_scaler({"scan_A": base}, {"scan_A": ends}, items)
    mask = np.zeros(n_samp, dtype=bool); raw = 0
    for j in range(20, 30):
        e = int(ends[j]); mask[e - 3200:e - 1600] = True; mask[e - 1600:e] = True; raw += 3200
    uniq = int(mask.sum()); rs = RobustScaler().fit(base[:, mask].T.astype(np.float64))
    assert udiag["unique_sample_count"] == uniq and udiag["overlap_duplicates_removed"] == raw - uniq > 0
    assert np.allclose(scaler["center"], rs.center_, atol=1e-12, rtol=0)
    assert np.allclose(scaler["scale"], rs.scale_, atol=1e-12, rtol=0)
    mask2 = np.zeros(n_samp, dtype=bool)
    for a, b in umap["scan_A"]:
        mask2[a:b] = True
    assert np.array_equal(mask, mask2)
    w = ubm.make_scaled_windows((np.ones((19, 8000), dtype=np.float32) * 50.0), np.asarray([4200] * 501), [0], np.zeros(19), np.ones(19))
    assert w.shape == (2, 19, 1600) and w.dtype == np.float32 and np.all(w == 20.0)


def main() -> int:
    tests = [test_config_and_manifest_contract, test_public_safety_patterns,
             test_decomposition_and_ess_fixtures, test_transductive_and_geometry_fixtures,
             test_ubm_union_and_window_fixtures]
    failures = []
    for t in tests:
        try:
            t()
        except Exception as exc:
            failures.append(f"{t.__name__}: {type(exc).__name__}: {exc}")
    print(json.dumps({"status": "PASS" if not failures else "FAIL", "tests": len(tests), "failures": len(failures),
                      "failure_details": failures}, sort_keys=True))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
