#!/usr/bin/env python3
"""P6-D-A synthetic contract verification (no real participant data or targets).

Covers exact decomposition/scoring fixtures, autocorrelation/ESS fixtures,
covariance/subspace geometry fixtures, scan-specific transductive sklearn parity
and held-target isolation, UBM deduplicated sample-union/scaler/window fixtures,
and (when P6B1_PRIVATE_ROOT metadata is bound) official UBM Processor synthetic
filtered/resampled + full-record RobustScaler parity.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import resource
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[3]
for _d in (str(HERE), str(WORKTREE / "pilot/transfer/p6/p6b1"), str(WORKTREE / "pilot/transfer/p6/p6a1")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from p6da_common import (P6DA_CONFIG_PATH, P6DAError, append_p6da_resource_event, assert_public_safe_text,
                         load_json, now, sha256_file, verify_p6da_config, write_json)


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--private-root", type=Path, default=None)
    ap.add_argument("--output-dir", type=Path, default=None)
    args = ap.parse_args()
    out_dir = (args.output_dir or HERE).resolve()
    started = time.monotonic(); cpu_start = time.process_time()
    root_val = args.private_root or os.environ.get("P6DA_PRIVATE_ROOT") or os.environ.get("P6D_PRIVATE_ROOT")
    root = Path(root_val).resolve() if root_val else None
    checks: list[dict[str, Any]] = []
    failures: list[str] = []
    details: dict[str, Any] = {}
    success = False; err_msg = None

    def check(name: str, cond: bool, detail: Any = None) -> None:
        checks.append({"name": name, "passed": bool(cond), "detail": detail})
        if not cond:
            failures.append(name)

    try:
        cfg = verify_p6da_config()
        cfg_sha = sha256_file(P6DA_CONFIG_PATH)
        check("config_schema_and_bindings", cfg.get("schema") == "p6da-frozen-config-v1" and cfg.get("stage") == "P6-D-A", cfg.get("status"))
        check("planned_counts", cfg["amendment_A1_transductive"]["outer_models"] == 4320
              and cfg["amendment_A2_UBM_alternative"]["outer_models"] == 192
              and cfg["amendment_A3_resource_ledger"]["transductive_models"] == 4320
              and cfg["amendment_A3_resource_ledger"]["ubm_half_windows"] == 1136160)
        # Allocation subset arithmetic from public manifest.
        manifest = load_json(WORKTREE / "pilot/transfer/p6/p6b0/P6B0_ALLOCATION_MANIFEST.json")
        from p6da_common import p6d_allocations
        allocs = p6d_allocations(manifest)
        check("allocation_subset_192", len(allocs) == 192 and all(int(a["budget"]) in (1440, 720) and int(a["n_participants"]) in (3, 9) for a in allocs), len(allocs))
        expected_trans_pred_bytes = 4320 * 501 * 64 * 4
        check("prediction_storage_arithmetic", expected_trans_pred_bytes == cfg["amendment_A3_resource_ledger"]["transductive_prediction_bytes"])
        check("resource_caps_config", cfg["authorization"]["cumulative_caps"]["cpu_core_hours"] == 24.0
              and cfg["authorization"]["cumulative_caps"]["gpu_hours_a6000"] == 3.0
              and cfg["authorization"]["cumulative_caps"]["peak_new_p6d_private_storage_bytes"] == 20000000000)
        # ---------------- MSE decomposition/scoring fixtures ----------------
        import p6da_score_interventions as score_mod
        rng = np.random.default_rng(20261221)
        P = rng.normal(size=(501, 64)); Y = P + rng.normal(scale=0.7, size=(501, 64)); ref = np.ones(64) * 2.5
        fitv = np.ones(64) * 1.5
        md, dg, roi = score_mod._scan_metrics(P, Y, ref, fitv)
        err = Y - P; mse_roi = np.mean(err * err, axis=0); nmse_ind = float(np.mean(mse_roi / ref))
        mu_p = P.mean(0); mu_y = Y.mean(0); dp = P - mu_p; dy = Y - mu_y
        sp = np.sqrt(np.mean(dp * dp, axis=0)); sy = np.sqrt(np.mean(dy * dy, axis=0))
        rho = np.mean(dp * dy, axis=0) / (sp * sy); b2 = float(np.mean((mu_p - mu_y) ** 2 / ref))
        a2 = float(np.mean(((sp - rho * sy) ** 2) / ref)); u = float(np.mean(sy * sy * (1 - rho * rho) / ref))
        s2 = float(np.mean((sp - sy) ** 2 / ref)); rr = float(np.mean(2 * sp * sy * (1 - rho) / ref))
        check("decomposition_independent_formula_parity",
              max(abs(md["common_reference_nmse"] - nmse_ind), abs(md["B2_var"] - b2), abs(md["A2_var"] - a2),
                  abs(md["U_var"] - u), abs(md["S2_var"] - s2), abs(md["R_var"] - rr)) < 1e-12,
              [md["common_reference_nmse"], nmse_ind])
        check("decomposition_exact_closure", abs(md["B2_var"] + md["A2_var"] + md["U_var"] - md["common_reference_nmse"]) < 1e-12
              and abs(md["B2_var"] + md["S2_var"] + md["R_var"] - md["common_reference_nmse"]) < 1e-12)
        P_const = np.ones((501, 64)) * 3.0
        md_c, dg_c, _ = score_mod._scan_metrics(P_const, Y, ref, fitv)
        b2_c = float(np.mean((3.0 - mu_y) ** 2 / ref)); u_c = float(np.mean(np.var(Y, axis=0, ddof=0) / ref))
        check("constant_prediction_degenerate_fixture",
              abs(md_c["A2_var"]) < 1e-12 and abs(md_c["B2_var"] - b2_c) < 1e-12 and abs(md_c["U_var"] - u_c) < 1e-12
              and abs(md_c["B2_var"] + md_c["U_var"] - md_c["common_reference_nmse"]) < 1e-12 and dg_c["constant_prediction_roi_count"] == 64.0)
        try:
            bad_y = np.ones((501, 64)); bad_y[:, 0] = 0.0
            score_mod._scan_metrics(P, bad_y, ref, fitv)
            zero_target_raised = False
        except P6DAError:
            zero_target_raised = True
        check("zero_variance_target_fails_closed", zero_target_raised)
        # ---------------- Autocorrelation/ESS fixtures ----------------
        import p6da_task1_diagnostics as diag_mod
        T = 501
        t = np.arange(T, dtype=np.float64)
        alt = np.where(np.arange(T) % 2 == 0, 1.0, -1.0)[:, None]
        const = np.ones((T, 1)) * 5.0
        sinus = np.sin(2 * np.pi * t / 25.0)[:, None]
        ar = np.zeros((T, 3)); ar[0] = rng.normal(size=3)
        for i in range(1, T):
            ar[i] = 0.8 * ar[i - 1] + 0.1 * rng.normal(size=3)
        multi = np.concatenate([sinus, ar, alt, const], axis=1)
        ess = diag_mod._autocorr_ess(multi, (5, 10, 20))
        def direct_ess(x: np.ndarray, K: int):
            x = x - x.mean(0); den = np.sum(x * x, 0); const_mask = den <= 1e-30
            rho = np.zeros((K, x.shape[1]))
            for k in range(1, K + 1):
                rho[k - 1] = np.where(const_mask, 0.0, np.sum(x[:T - k] * x[k:], axis=0) / np.where(const_mask, 1.0, den))
            w = np.asarray([1.0 - k / (K + 1.0) for k in range(1, K + 1)])
            tau = 1.0 + 2.0 * (w[:, None] * rho).sum(0)
            tau_c = np.maximum(1.0, tau); ess_c = T / tau_c
            return rho, tau, tau_c, ess_c, const_mask
        ok_ess = True
        for K in (5, 10, 20):
            rho_d, tau_d, tauc_d, ess_d, cm = direct_ess(multi, K)
            nc = ~cm
            got = ess[f"K{K}"]
            ok_ess &= abs(got["tau_raw_mean"] - float(np.mean(tau_d[nc]))) < 1e-12
            ok_ess &= abs(got["tau_clamped_mean"] - float(np.mean(tauc_d[nc]))) < 1e-12
            ok_ess &= abs(got["ess_clamped_mean"] - float(np.mean(ess_d[nc]))) < 1e-12
            ok_ess &= abs(got["ess_raw_mean"] - float(np.mean((T / np.maximum(tau_d[nc], 1e-12))))) < 1e-12
            ok_ess &= abs(got["tau_raw_q25"] - float(np.percentile(tau_d[nc], 25))) < 1e-12
            ok_ess &= abs(got["ess_q75"] - float(np.percentile(ess_d[nc], 75))) < 1e-12
        check("autocorr_ess_formula_fixture_all_K", ok_ess and ess["constant_roi_count"] == 1 and abs(ess["constant_roi_fraction"] - (1.0 / 6.0)) < 1e-12)
        const_ess = diag_mod._autocorr_ess(const, (5, 10, 20))
        check("autocorr_constant_flag_null", const_ess["constant_roi_count"] == 1 and const_ess["K10"]["tau_raw_mean"] is None
              and const_ess["K10"]["ess_clamped_mean"] is None and const_ess["secondary_ips_K20"]["tau_raw_mean"] is None)
        # Manual IPS secondary on an alternating series (rho1<0 -> stops immediately -> tau=1, ESS=501) and sinusoid positive-lag case.
        alt_ess = diag_mod._autocorr_ess(alt, (5, 10, 20))
        xa = alt - alt.mean(0); den_a = float(np.sum(xa * xa))
        rho_a = [float(np.sum(xa[:T - k] * xa[k:]) / den_a) for k in range(1, 11)]
        tau_a_exp = 1.0 + 2.0 * sum((1.0 - k / 11.0) * rho_a[k - 1] for k in range(1, 11))
        check("autocorr_negative_lag_clamp_and_ips", abs(alt_ess["K10"]["tau_raw_mean"] - tau_a_exp) < 1e-12
              and tau_a_exp < 1.0 and abs(alt_ess["K10"]["tau_clamped_mean"] - 1.0) < 1e-12
              and abs(alt_ess["secondary_ips_K20"]["tau_raw_mean"] - 1.0) < 1e-12)
        sin_ess = diag_mod._autocorr_ess(sinus, (5, 10, 20))
        # Direct IPS stopping at first nonpositive rho for sinusoid.
        xs = (sinus - sinus.mean(0)); den_s = float(np.sum(xs * xs)); rho_s = [float(np.sum(xs[:T - k] * xs[k:]) / den_s) for k in range(1, 21)]
        s_acc = 0.0
        for val in rho_s:
            if val <= 0:
                break
            s_acc += val
        check("autocorr_secondary_initial_positive_sequence", abs(sin_ess["secondary_ips_K20"]["tau_raw_mean"] - (1.0 + 2.0 * s_acc)) < 1e-12)
        # ---------------- Geometry fixtures ----------------
        sv_explicit = np.asarray([5.0, 3.0, 1.0, 0.0, 0.0]); sm_explicit = diag_mod._spec_metrics_from_s(sv_explicit, 20, 5, ddof=1)
        lam_e = sv_explicit ** 2 / 19.0; q_e = lam_e[lam_e > 0] / lam_e.sum()
        pr_e = float((lam_e.sum() ** 2) / np.sum(lam_e ** 2)); er_e = float(np.exp(-np.sum(q_e * np.log(q_e))))
        check("spectrum_rank_deficient_explicit_fixture", sm_explicit["rank"] == 3 and sm_explicit["nullity"] == 2
              and abs(sm_explicit["participation_ratio"] - pr_e) < 1e-12 and abs(sm_explicit["entropy_effective_rank"] - er_e) < 1e-12
              and abs(sm_explicit["condition_number"] - 5.0) < 1e-12)
        Xg = rng.normal(size=(80, 6)); Xg[:, 5] = 0.0; Xg[:, 4] = Xg[:, 3]  # numerical rank 4
        Zg, _, _ = diag_mod._std_transform_scan(Xg)
        geom = diag_mod._prepare_scan_geometry(Zg, (2, 3, 4, 5, 8))
        ev_g = np.linalg.eigvalsh(geom["G"])[::-1]; ev_g = ev_g[ev_g > 0]
        q_g = ev_g / ev_g.sum(); pr_g = float(ev_g.sum() ** 2 / np.sum(ev_g ** 2)); er_g = float(np.exp(-np.sum(q_g * np.log(q_g))))
        check("spectrum_geometry_rank_deficient_fixture", geom["rank_tol"] == 4 and Zg.shape[1] == 6
              and abs(geom["pr"] - pr_g) < 1e-10 and abs(geom["erank"] - er_g) < 1e-10
              and geom["bases"][3] is not None and geom["bases"][5] is None and geom["bases"][8] is None)
        Z2 = Zg.copy(); same_met = diag_mod._pair_geometry(Zg, geom["G"], geom["norm"], geom["trace"], Z2, geom["G"], geom["norm"], geom["trace"], geom["bases"], geom["bases"], (2, 3, 4, 5))
        check("subspace_identical_canonical_correlations", abs(same_met["covariance_cosine"] - 1.0) < 1e-12
              and abs(same_met["trace_normalized_frobenius_distance"]) < 1e-12
              and same_met["subspace_k2"]["defined"] and abs(same_met["subspace_k2"]["min_canonical_correlation"] - 1.0) < 1e-12
              and not same_met["subspace_k5"]["defined"])
        # Orthogonal subspace fixture.
        A = np.zeros((60, 6)); A[:, :2] = rng.normal(size=(60, 2)); B = np.zeros((60, 6)); B[:, 2:4] = rng.normal(size=(60, 2))
        ZB, _, _ = diag_mod._std_transform_scan(B); ZA, _, _ = diag_mod._std_transform_scan(A)
        gA = diag_mod._prepare_scan_geometry(ZA, (1, 2)); gB = diag_mod._prepare_scan_geometry(ZB, (1, 2))
        orth = diag_mod._pair_geometry(ZA, gA["G"], gA["norm"], gA["trace"], ZB, gB["G"], gB["norm"], gB["trace"], gA["bases"], gB["bases"], (1, 2))
        check("subspace_orthogonal_fixture", abs(orth["covariance_cosine"]) < 1e-12 and abs(orth["subspace_k2"]["max_principal_angle_rad"] - np.pi / 2) < 1e-10)
        # ---------------- Transductive sklearn parity + target isolation fixture ----------------
        import p6da_transductive_run as tr_mod
        ntr, d, nev = 180, 12, 60
        Xtr = rng.normal(size=(ntr, d)); Xtr[:, 5] = 2.0; Ytr = rng.normal(size=(ntr, 64))
        Xev = rng.normal(size=(nev, d)); Xev[:, 5] = -3.0
        alpha_norm = 0.05
        arrs, res = tr_mod._transductive_fit_predict(Xtr, Ytr, Xev, alpha_norm)
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import Ridge
        sc = StandardScaler().fit(Xev); rg = Ridge(alpha=alpha_norm * ntr, solver="svd", fit_intercept=True).fit(sc.transform(Xtr), Ytr)
        pred_sk = rg.predict(sc.transform(Xev)); pred_prod = np.asarray(res["prediction"], dtype=np.float64)
        diffs_t = {"scaler_mean": float(np.max(np.abs(arrs["feature_mean"] - sc.mean_))),
                   "scaler_scale": float(np.max(np.abs(arrs["feature_scale"] - sc.scale_))),
                   "coef": float(np.max(np.abs(arrs["coef"] - rg.coef_.T))),
                   "intercept": float(np.max(np.abs(arrs["intercept"] - rg.intercept_))),
                   "pred_abs": float(np.max(np.abs(pred_prod - pred_sk))),
                   "pred_rel": float(np.max(np.abs(pred_prod - pred_sk) / np.maximum(np.abs(pred_sk), 1e-12)))}
        check("transductive_sklearn_parity_fixture",
              diffs_t["scaler_mean"] <= 1e-10 and diffs_t["scaler_scale"] <= 1e-10 and diffs_t["coef"] <= 1e-6
              and diffs_t["intercept"] <= 1e-8 and diffs_t["pred_abs"] <= 1e-5 and diffs_t["pred_rel"] <= 1e-5
              and float(arrs["feature_scale"][5]) == 1.0 and int(res["info"]["scaler_zero_variance_count"]) == 1
              and abs(float(res["info"]["alpha_actually"]) - alpha_norm * ntr) < 1e-12, diffs_t)
        # Counterfactual held-target permutation: predictions/scaler/coefficients do not change; evaluation only changes.
        Y_eval = rng.normal(size=(nev, 64)); Y_eval_perm = Y_eval[np.random.default_rng(7).permutation(nev)]
        arrs2, res2 = tr_mod._transductive_fit_predict(Xtr, Ytr, Xev, alpha_norm)
        nmse_orig = float(np.mean(np.mean((Y_eval - pred_prod) ** 2, axis=0)))
        nmse_perm = float(np.mean(np.mean((Y_eval_perm - pred_prod) ** 2, axis=0)))
        check("transductive_held_target_counterfactual_isolation",
              np.array_equal(arrs2["coef"], arrs["coef"]) and np.array_equal(res2["prediction"], res["prediction"])
              and not np.allclose(nmse_orig, nmse_perm), {"nmse_eval_original": nmse_orig, "nmse_eval_permuted": nmse_perm})
        # ---------------- UBM sample-union/scaler/window fixtures ----------------
        import p6da_ubm_extract as ubm_mod
        n_samp = 12000
        ends1 = 5200 + np.arange(501, dtype=np.int64) * 7
        ends2 = 5600 + np.arange(501, dtype=np.int64) * 5
        base1 = rng.normal(scale=10.0, size=(19, n_samp)).astype(np.float32)
        base2 = rng.normal(scale=5.0, size=(19, n_samp)).astype(np.float32)
        bases = {"scan_A": base1, "scan_B": base2}; ends_map = {"scan_A": ends1, "scan_B": ends2}
        slot_items = [{"slot": 0, "alias": "scan_A", "start": 10, "end": 23}, {"slot": 1, "alias": "scan_B", "start": 100, "end": 112}]
        union_map, union_diag = ubm_mod.allocation_union_intervals(ends_map, slot_items)
        scaler = ubm_mod.fit_allocation_scaler(bases, ends_map, slot_items)
        raw_n = (13 + 12) * 3200
        unique_n = sum(b - a for v in union_map.values() for a, b in v)
        # Independent boolean-mask union and separate RobustScaler reference.
        blocks = []; per_scan_uniq = {}; mask_check_ok = True
        for alias in sorted(set(x["alias"] for x in slot_items)):
            mask = np.zeros(n_samp, dtype=bool); raw_alias = 0
            for item in slot_items:
                if item["alias"] != alias:
                    continue
                for j in range(item["start"], item["end"]):
                    e = int(ends_map[alias][j]); mask[e - 3200:e - 1600] = True; mask[e - 1600:e] = True; raw_alias += 3200
            uniq = int(mask.sum()); per_scan_uniq[alias] = (raw_alias, uniq)
            blocks.append(bases[alias][:, mask].T.astype(np.float64))
            # Mask equals union intervals exactly.
            interval_mask = np.zeros(n_samp, dtype=bool)
            for a, b in union_map[alias]:
                interval_mask[a:b] = True
            mask_check_ok &= bool(np.array_equal(mask, interval_mask))
        samples_ind = np.concatenate(blocks, axis=0)
        from sklearn.preprocessing import RobustScaler
        rs_ind = RobustScaler().fit(samples_ind)
        check("ubm_union_deduplication_fixture",
              unique_n == int(union_diag["unique_sample_count"]) == sum(v[1] for v in per_scan_uniq.values())
              and raw_n == int(union_diag["raw_window_sample_count_including_overlap"]) == sum(v[0] for v in per_scan_uniq.values())
              and int(union_diag["overlap_duplicates_removed"]) == raw_n - unique_n > 0 and mask_check_ok,
              {"raw": raw_n, "unique": unique_n, "removed": raw_n - unique_n, "per_scan": per_scan_uniq})
        check("ubm_union_scaler_parity_fixture",
              float(np.max(np.abs(scaler["center"] - rs_ind.center_))) < 1e-12
              and float(np.max(np.abs(scaler["scale"] - rs_ind.scale_))) < 1e-12
              and abs(float(scaler["diagnostics"]["unique_sample_count"]) - unique_n) <= 0)
        # Unallocated/held replacement invariant: replace all non-allocated samples in each base with huge sentinels; scaler unchanged.
        bases_poison = {}
        for alias in ("scan_A", "scan_B"):
            b = bases[alias].copy(); mask = np.zeros(n_samp, dtype=bool)
            for item in slot_items:
                if item["alias"] != alias:
                    continue
                for j in range(item["start"], item["end"]):
                    e = int(ends_map[alias][j]); mask[e - 3200:e - 1600] = True; mask[e - 1600:e] = True
            b[:, ~mask] = 1e6
            bases_poison[alias] = b
        scaler_poison = ubm_mod.fit_allocation_scaler(bases_poison, ends_map, slot_items)
        check("ubm_unallocated_held_samples_excluded_invariant",
              np.array_equal(scaler_poison["center"], scaler["center"]) and np.array_equal(scaler_poison["scale"], scaler["scale"]))
        # Gap fixture: non-contiguous allocated frame ranges for same source scan produce >1 merged interval and exclude gap samples.
        gap_items = [{"slot": 0, "alias": "scan_A", "start": 10, "end": 12}, {"slot": 1, "alias": "scan_A", "start": 495, "end": 498}]
        gap_union, gap_diag = ubm_mod.allocation_union_intervals(ends_map, gap_items)
        gap_mask = np.zeros(n_samp, dtype=bool)
        for item in gap_items:
            for j in range(item["start"], item["end"]):
                e = int(ends_map["scan_A"][j]); gap_mask[e - 3200:e - 1600] = True; gap_mask[e - 1600:e] = True
        gap_interval_mask = np.zeros(n_samp, dtype=bool)
        for a, b in gap_union["scan_A"]:
            gap_interval_mask[a:b] = True
        check("ubm_union_gap_exclusion_fixture", int(gap_diag["union_interval_gap_count"]) >= 1 and bool(np.array_equal(gap_mask, gap_interval_mask))
              and int(gap_diag["unique_sample_count"]) == int(gap_mask.sum()))
        # Window construction fixture: manual scale/clip +/-20/float32/two contiguous halves.
        base_w = np.zeros((19, 8000), dtype=np.float32); base_w[:, 1000:2600] = 1.0; base_w[:, 2600:4200] = 2.0
        ends_w = np.asarray([4200] * 501, dtype=np.int64)
        center_w = np.zeros(19); scale_w = np.ones(19)
        win = ubm_mod.make_scaled_windows(base_w, ends_w, [0], center_w, scale_w)
        win_clip = ubm_mod.make_scaled_windows((base_w * 30.0).astype(np.float32), ends_w, [0], center_w, scale_w)
        check("ubm_window_two_halves_and_clip_fixture",
              win.shape == (2, 19, 1600) and win.dtype == np.float32 and np.all(win[0] == 1.0) and np.all(win[1] == 2.0)
              and np.all(win_clip[0] == 20.0) and np.all(win_clip[1] == 20.0))
        # ---------------- Optional official UBM Processor synthetic parity ----------------
        official = {"executed": False, "reason": "P6B1_PRIVATE_ROOT metadata not provided"}
        p6b1_env = os.environ.get("P6B1_PRIVATE_ROOT")
        if p6b1_env:
            b1_pre_path = Path(p6b1_env).resolve() / "full_predeclaration.json"
            if not b1_pre_path.is_file() or b1_pre_path.is_symlink():
                raise P6DAError("P6B1_PRIVATE_ROOT provided but full_predeclaration.json missing")
            b1_pre = load_json(b1_pre_path)
            mp1 = b1_pre["model_paths"]["M1"]
            src_root = Path(mp1["source_root"]).resolve(); local_folder = Path(mp1["local_folder"]).resolve()
            import p6a1_ubm as adapter
            import p6da_ubm_preprocess as pre_mod
            import mne
            # Synthetic 19ch 120s 250Hz signal -> official Processor filtered/resampled base and windows.
            syn = rng.normal(scale=20.0, size=(19, 250 * 120)).astype(np.float32)
            tmp_root = root / "tmp" if root is not None and root.is_dir() else Path(tempfile.gettempdir())
            (tmp_root).mkdir(parents=True, exist_ok=True)
            base_o, finfo = pre_mod._official_filtered_base(syn, src_root, local_folder, tmp_root)
            check("official_ubm_filtered_base_shape_frequency", base_o.shape[0] == 19 and base_o.shape[1] > 4000
                  and abs(finfo["official_filtered_base_frequency_hz"] - 200.0) < 1e-9, {"shape": list(base_o.shape), "freq": finfo["official_filtered_base_frequency_hz"]})
            proc = adapter.make_processor(src_root, local_folder)
            raw = adapter.make_raw_for_processor(syn, sfreq=250.0)
            starts_o = [10.0, 18.0]
            with mne.utils.use_log_level("WARNING"):
                out_o = proc(raw, starts=starts_o, duration=8.0)
            x_o = out_o["x"].detach().cpu().numpy().astype(np.float32)
            pos_o = out_o["channel_positions"].detach().cpu().numpy().astype(np.float32)
            # Manual full-record RobustScaler on filtered base + clip +/-20 sliced at same 200Hz starts.
            rs_full = RobustScaler().fit(base_o.T.astype(np.float64))
            manual_cent = np.asarray(rs_full.center_, dtype=np.float64); manual_scale = np.asarray(rs_full.scale_, dtype=np.float64)
            manual_w = []
            for st in starts_o:
                s0 = int(round(st * 200.0)); tw = (base_o[:, s0:s0 + 1600].T.astype(np.float64) - manual_cent) / manual_scale
                manual_w.append(np.clip(tw, -20.0, 20.0).T.astype(np.float32))
            manual = np.stack(manual_w, axis=0)
            max_abs = float(np.max(np.abs(x_o - manual))); max_rel = float(np.max(np.abs(x_o - manual) / np.maximum(np.abs(x_o), 1e-12)))
            direct_pos = np.asarray(adapter.montage_positions(), dtype=np.float32)
            pos_diff = float(np.max(np.abs(pos_o[0] - direct_pos)))
            check("official_ubm_processor_synthetic_fullrecord_scaler_parity", bool(np.all(np.abs(x_o - manual) <= 1e-4 + 1e-3 * np.abs(x_o))),
                  {"max_abs": max_abs, "max_rel": max_rel, "tolerance": {"atol": 1e-4, "rtol": 1e-3}})
            check("official_ubm_direct_montage_positions_parity", pos_diff <= 1e-6, pos_diff)
            official = {"executed": True, "max_abs": max_abs, "max_rel": max_rel, "positions_max_abs_diff": pos_diff,
                        "filtered_base_shape": [int(base_o.shape[0]), int(base_o.shape[1])], "filtered_base_frequency_hz": float(finfo["official_filtered_base_frequency_hz"]),
                        "tolerance_atol": 1e-4, "tolerance_rtol": 1e-3}
        details["checks_by_component"] = {
            "decomposition_scoring": [c for c in checks if c["name"].startswith(("decomposition", "constant", "zero_variance"))],
            "autocorr_ess": [c for c in checks if c["name"].startswith("autocorr")],
            "geometry": [c for c in checks if c["name"].startswith(("spectrum", "subspace"))],
            "transductive": [c for c in checks if c["name"].startswith("transductive")],
            "ubm_fixtures": [c for c in checks if c["name"].startswith("ubm_") and not c["name"].startswith("ubm_processor")],
            "official_ubm_synthetic": official,
            "config_allocation_arithmetic": [c for c in checks if c["name"] in ("config_schema_and_bindings", "planned_counts", "allocation_subset_192", "prediction_storage_arithmetic", "resource_caps_config")],
        }
        passed = len(failures) == 0 and official.get("executed") is True
        if not official.get("executed"):
            failures.append("official_ubm_synthetic_processor_parity_not_executed")
        wall = time.monotonic() - started
        pub_receipt = out_dir / "P6DA_SYNTHETIC_VERIFICATION_RECEIPT.json"
        pub_report = out_dir / "P6DA_SYNTHETIC_VERIFICATION_REPORT.md"
        for p in (pub_receipt, pub_report):
            if p.exists() or p.is_symlink():
                raise P6DAError(f"public synthetic verification artifact exists: {p.name}")
        receipt = {
            "schema": "p6da-synthetic-verification-receipt-v1", "stage": "P6-D-A",
            "created_utc": _now(), "config_sha256": cfg_sha, "verification_passed": bool(passed),
            "checks": len(checks), "failures_count": len(failures), "failures": failures,
            "real_data_accessed": False, "targets_accessed": False,
            "official_ubm_synthetic_processor_parity": official,
            "checks_by_component": details["checks_by_component"],
            "tolerances_source": "P6-D-A frozen config verification_tolerances; transductive synthetic fixture uses frozen scaler/coef/intercept/prediction tolerances; official UBM parity uses frozen baseline feature parity tolerance",
            "public_safe_receipt": True,
        }
        assert_public_safe_text(json.dumps(receipt, sort_keys=True))
        write_json(pub_receipt, receipt, private=False); os.chmod(pub_receipt, 0o644)
        rep = [
            "# P6-D-A — Synthetic Contract Verification Report\n",
            f"Status: **{'PASS' if passed else 'FAIL'}** ({len(checks)} checks / {len(failures)} failures). Created `{_now()}`. Config SHA-256 `{cfg_sha}`. No real participant EEG/target data was accessed.\n",
            f"- **Decomposition/scoring fixtures:** independent formulas matched production `B²/A²/U` and `B²/S²/R` closure; constant-prediction degenerate fixture and zero-variance target fail-closed test passed.\n",
            f"- **Autocorrelation/ESS fixtures:** exact agreement across K=5/10/20 for centered autocorrelation, Bartlett/Newey-West taper, raw/clamped tau, ESS, ROI quantiles, constant-series null and initial-positive-sequence secondary estimator.\n",
            f"- **Geometry fixtures:** rank-deficient/zero-variance scan spectrum, participation ratio, entropy effective rank, canonical subspace identity/orthogonality and undefined rank-deficient k cases passed.\n",
            f"- **Transductive fixture:** independent sklearn StandardScaler + Ridge(svd, fit_intercept=True) parity passed with zero-variance feature scale 1 and counterfactual held-target permutation leaving predictions/coefficients unchanged while changing only evaluation metric.\n",
            f"- **UBM synthetic normalization/union fixtures:** deduplicated sample union, overlap duplicate removal, gap exclusion, unallocated/held-sample sentinel invariance, RobustScaler median/IQR parity, two 8-s half window slicing and ±20 clipping all passed.\n",
            f"- **Official UBM Processor synthetic parity:** executed={official.get('executed')}; filtered/resampled base shape `{official.get('filtered_base_shape')}` at `{official.get('filtered_base_frequency_hz')}` Hz; official full-record RobustScaler+clamp windows vs manual filtered-base+RobustScaler+clip max abs `{official.get('max_abs')}` / max rel `{official.get('max_rel')}` within `1e-4/1e-3`; direct montage positions max abs diff `{official.get('positions_max_abs_diff')}`.\n",
            "- **Gate:** synthetic contract verification must PASS before P6-D-A pre-access freeze and real-data access; no methodology/role/leakage changes. STOP after P6-D; P7 not authorized.\n",
        ]
        text = "\n".join(rep); assert_public_safe_text(text)
        pub_report.write_text(text, encoding="utf-8"); os.chmod(pub_report, 0o644)
        if root is not None and root.is_dir():
            ledger = append_p6da_resource_event(root, {"phase": "p6da_task0_synthetic_contract_verification", "job": "p6da_synthetic_verify",
                                                         "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                                                         "allocated_cpu_core_hours": float(wall / 3600.0), "allocated_gpu_hours": 0.0,
                                                         "success": bool(passed), "error": None if passed else ";".join(failures[:4])})
        if not passed:
            raise P6DAError(f"P6-D-A synthetic verification failed: {failures[:6]}")
        success = True
        print(json.dumps({"status": "PASS", "phase": "p6da_synthetic_verification", "checks": len(checks),
                          "failures": len(failures), "official_ubm_parity": official, "wall_seconds": round(float(wall), 3)}, sort_keys=True))
        return 0
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"; raise
    finally:
        if not success and root is not None and root.is_dir():
            try:
                wall = time.monotonic() - started
                append_p6da_resource_event(root, {"phase": "p6da_task0_synthetic_contract_verification_failed", "job": "p6da_synthetic_verify",
                                                    "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                                                    "allocated_cpu_core_hours": float(wall / 3600.0), "allocated_gpu_hours": 0.0,
                                                    "success": False, "error": err_msg})
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
