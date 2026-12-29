#!/usr/bin/env python3
"""Fresh CPU contract tests for P6-C code (no real data/targets)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[3]
P6B1_DIR = WORKTREE / "pilot/transfer/p6/p6b1"
P6A1_DIR = WORKTREE / "pilot/transfer/p6/p6a1"
for _d in (str(HERE), str(P6B1_DIR), str(P6A1_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from p6c_common import (
    ENCODER_IDS,
    RANDOM_SEEDS,
    assert_public_safe_text,
    load_json,
    sha256_file,
    verify_p6c_config,
)
import p6c_analysis as ana
import p6c_independent_replay as rp
import p6c_store as store
import p6b1_fitting as fit


def test_config_freeze_contract():
    cfg = verify_p6c_config()
    assert cfg["stage"] == "P6-C"
    assert cfg["authorization"]["p6_d_p7_authorized"] is False
    assert tuple(cfg["random_encoder_contract"]["seeds"]) == RANDOM_SEEDS
    assert cfg["authorization"]["cumulative_resource_caps"]["cpu_core_hours"] == 12.0
    assert cfg["authorization"]["cumulative_resource_caps"]["gpu_hours_a6000"] == 4.0
    assert cfg["full_matrix_scope"]["expected_counts"]["random_outer_fit_configurations"] == 3840
    assert cfg["full_matrix_scope"]["expected_counts"]["random_inner_fit_partitions"] == 5760
    assert cfg["full_matrix_scope"]["expected_counts"]["random_ridge_solves_or_equivalent"] == 78720


def test_public_safety_patterns():
    assert_public_safe_text("F1_random_seed11 architecture-matched random control")
    for bad in ["/" + "panfs/data", "." + "work" + "/runs/foo", "sub" + "123-scan1"]:
        try:
            assert_public_safe_text(bad)
            raise AssertionError("unsafe text was accepted")
        except Exception:
            pass


def test_group_keys_and_analysis_invariants():
    keys = ana.build_group_keys()
    assert len(keys) == 96
    assert sum(1 for k in keys if k["group"] == "random") == 80
    assert sum(1 for k in keys if k["group"] == "pretrained_reused") == 16
    gindex = {}
    for i, k in enumerate(keys):
        gindex[(k["group"], k["variant"], k["architecture"], k["seed"], k["arm"], k["budget"], k["n_participants"])] = i
    metric_arrays = {n: np.full((96, 12, 12), 0.5, dtype=np.float64) for n in ana.METRIC_NAMES}
    diag_arrays = {n: np.zeros((96, 12, 12), dtype=np.float64) for n in ana.DIAG_NAMES}
    for i, k in enumerate(keys):
        if k["n_participants"] == 3:
            metric_arrays["common_reference_nmse"][i] = 0.8
        else:
            metric_arrays["common_reference_nmse"][i] = 0.9
    pu = {p: p // 3 for p in range(12)}
    alpha_diag = {}
    for k in keys:
        ck = ana.group_key_string(k)
        alpha_diag[ck] = {"n_fits": 48, "boundary_lower_1e-7_count": 0, "boundary_historical_upper_1e3_count": 0,
                          "boundary_intermediate_1e4_count": 0, "boundary_extended_upper_1e5_count": 0,
                          "interior_count": 48, "achieved_df_min": 1.0, "achieved_df_max": 2.0,
                          "achieved_df_median": 1.5, "achieved_df_fraction_min": 0.1,
                          "achieved_df_fraction_max": 0.2, "selected_alpha_min": 0.01,
                          "selected_alpha_max": 0.1, "selected_alpha_median": 0.05, "selected_alpha_q25": 0.02,
                          "selected_alpha_q75": 0.08, "selected_alpha_sorted": [0.05] * 48,
                          "alpha_actual_min": 10.0, "alpha_actual_max": 100.0,
                          "pca_total_explained_variance_ratio_min": None,
                          "pca_total_explained_variance_ratio_max": None,
                          "pca_total_explained_variance_ratio_mean": None,
                          "arm_c_target_rel_error_max": None}
    out = ana.compute_analysis(metric_arrays, diag_arrays, keys, pu, alpha_diag)
    assert out["all_seeds_reported"] == list(RANDOM_SEEDS)
    assert out["seed_selection_applied"] is False and out["n_60_seed_inflation_used"] is False
    for arch in ("F1", "F2"):
        for b in (1440, 720):
            for arm in ("A", "C"):
                a = out["architectures"][arch]["budgets"][f"B{b}"]["arms"][arm]
                # Synthetic G_pretrained = 0.8 - 0.9 = -0.1; G_random = 0.8 - 0.9 = -0.1; J = 0.
                assert abs(a["G_pretrained"]["mean"] + 0.1) < 1e-12
                assert abs(a["G_random_by_seed"]["11"]["G_random"]["mean"] + 0.1) < 1e-12
                assert abs(a["J"]["mean"]) < 1e-12
                assert len(a["G_random_by_seed"]) == 5
                assert a["seed_selection_applied"] is False
                # Independent analysis implementation must agree.
                rp_keys = rp.build_group_keys()
                rp_out = rp.rp_compute_analysis(metric_arrays, diag_arrays, rp_keys, pu, alpha_diag)
                assert abs(rp_out["architectures"][arch]["budgets"][f"B{b}"]["arms"][arm]["J"]["mean"]) < 1e-12


def test_fitting_independent_parity_synthetic():
    rng = np.random.default_rng(12345)
    X = rng.normal(size=(60, 20)).astype(np.float64)
    Y = rng.normal(size=(60, 4)).astype(np.float64)
    st_prod = fit.prepare_design_state(X, Y)
    st_own = rp.rp_prepare(X, Y)
    assert np.max(np.abs(st_prod["feature_mean"] - st_own["feature_mean"])) < 1e-12
    assert np.max(np.abs(st_prod["feature_scale"] - st_own["feature_scale"])) < 1e-12
    assert np.max(np.abs(st_prod["singular_values"] - st_own["singular_values"])) < 1e-10
    for alpha_norm in (1e-4, 0.01, 1.0, 100.0):
        p_prod = fit.ridge_params(st_prod, alpha_norm * 60)
        p_own = rp.rp_params(st_own, alpha_norm * 60)
        assert np.max(np.abs(p_prod["coef"] - p_own["coef"])) < 1e-10
        assert np.max(np.abs(p_prod["intercept"] - p_own["intercept"])) < 1e-10
        pp = fit.predict_params(st_prod, p_prod, X[:10])
        po = rp.rp_predict(st_own, p_own, X[:10])
        assert np.max(np.abs(pp - po)) < 1e-10
    mp = fit.fixed_df_mapping(st_prod, 0.01)
    mo = rp.rp_bisect_fixed_df(st_own["singular_values"], 60, 0.01)
    assert abs(mp["alpha_actual"] - mo["alpha_actual"]) / max(mp["alpha_actual"], 1e-300) < 1e-7
    assert abs(mp["achieved_df"] - mo["achieved_df"]) < 1e-8
    # Metric/diagnostic parity.
    Yt = rng.normal(size=(501, 64)); Pt = rng.normal(size=(501, 64))
    ref = Yt.var(axis=0) + 0.1; fitv = Yt.var(axis=0) + 0.2
    m_own, d_own = rp.rp_metrics(Pt, Yt, ref, fitv)
    m_prod = fit.scan_metrics(Pt, Yt, ref)
    assert abs(m_own["common_reference_nmse"] - m_prod["common_reference_nmse_roi_macro"]) < 1e-12
    assert abs(m_own["pearson_r"] - m_prod["pearson_r_roi_macro"]) < 1e-12
    assert abs(m_own["raw_mse"] - m_prod["raw_mse"]) < 1e-12


def test_store_roundtrip_temporary():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        w = store.P6CShardWriter(root, "F1_random_seed11", 0)
        meta = {"schema": "test-meta", "encoder_id": "F1_random_seed11", "universe": 0}
        arr = {"feature_mean": np.zeros(800, dtype=np.float64), "coef": np.ones((800, 64), dtype=np.float64)}
        pred = np.zeros((3, 501, 64), dtype=np.float32)
        w.add_record(meta, arr, pred)
        rc = w.finalize()
        assert rc["record_count"] == 1
        idx = load_json(root / rc["artifact_index_relative"])
        assert idx["schema"] == "p6c-random-artifact-shard-index-v1"
        assert len(idx["records"]) == 1
        pidx = load_json(root / rc["prediction_index_relative"])
        assert pidx["prediction_bytes"] == pred.nbytes
        assert (root / rc["artifact_bin_relative"]).stat().st_size == arr["feature_mean"].nbytes + arr["coef"].nbytes
        try:
            store.P6CShardWriter(root, "F1_random_seed11", 0)
            raise AssertionError("store overwrite was allowed")
        except FileExistsError:
            pass


def main() -> int:
    tests = [test_config_freeze_contract, test_public_safety_patterns, test_group_keys_and_analysis_invariants,
             test_fitting_independent_parity_synthetic, test_store_roundtrip_temporary]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(json.dumps({"status": "PASS", "tests": len(tests), "failures": 0}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
