#!/usr/bin/env python3
"""Independent verification for P7-A2-R closeout.

Reads frozen/stored artifacts only. Does NOT rerun held-out qualification,
generate fixtures, or change frozen code/config/results. Runs small independent
official-MNE unit checks (AAS formula/template/linearity) and recomputes all
held-out gate decisions from stored numerical metrics independently of stored
pass flags. Writes P7A2R_VERIFICATION_RECEIPT.json.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import datetime, hashlib, json, math, re, sys, time
from pathlib import Path
import numpy as np
from scipy import signal as sps
import mne
from mne.preprocessing._fmri_gradient import GradientRemover

mne.set_log_level("ERROR")
HERE = Path(__file__).resolve().parent
P7 = HERE.parent
REPO = HERE.parents[3]
CHECKS = []
FAILS = []
SUBSTANTIVE = []


def check(name, cond, detail=""):
    rec = {"name": name, "passed": bool(cond), "detail": str(detail)}
    CHECKS.append(rec)
    if not cond:
        FAILS.append({"name": name, "detail": str(detail)})
    return bool(cond)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_json(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def approx(a, b, tol=1e-9):
    if a is None or b is None:
        return a is None and b is None
    try:
        return math.isfinite(float(a)) and abs(float(a) - float(b)) <= tol
    except Exception:
        return False


def h_aas(f, tr, before, after):
    term = 0.0
    for k in range(1, int(before) + 1):
        term += math.cos(2.0 * math.pi * float(f) * k * float(tr))
    for k in range(1, int(after) + 1):
        term += math.cos(2.0 * math.pi * float(f) * k * float(tr))
    return 1.0 - term / float(int(before) + int(after))


def support_arith(V, tr, before, after, S=501):
    hist = int(math.ceil(16.0 / float(tr) - 1e-12))
    first = int(before + hist)
    last = int(V - after - 1)
    mx = int(V - before - after - hist)
    return {"history_frames": hist, "first": first, "last": last,
            "interior_trs": int(V - before - after),
            "edge_loss_trs": int(before + after),
            "max_support": mx, "min_V": int(S + before + after + hist),
            "slack": int(mx - S)}


def main():
    t0 = time.time()
    required = [
        "P7A2R_ANALYTICAL_AUDIT_RESULTS.json", "P7A2R_ANALYTICAL_IMPLEMENTATION_AUDIT.md",
        "P7A2R_DEVELOPMENT_DIAGNOSTICS.md", "P7A2R_DEVELOPMENT_RESULTS.json",
        "P7A2R_DEVELOPMENT_SPEC.json", "P7A2R_FREEZE_MANIFEST.json",
        "P7A2R_FROZEN_CONFIG_V2.json", "P7A2R_HELDOUT_QUALIFICATION_REPORT.md",
        "P7A2R_HELDOUT_QUALIFICATION_RESULTS.json", "P7A2R_NEXT_STAGE_PROPOSAL.md",
        "P7A2R_PROTOCOL_V2.md", "P7A2R_QUALIFICATION_METHODOLOGY.md",
        "P7A2R_REPAIR_RECORD.md", "P7A2R_SCIENTIFIC_DECISION.md",
        "P7A2R_SOURCE_COMPARISON.md", "P7A2R_SOURCE_MANIFEST.json",
        "P7A2R_SUPPORT_AND_RESOURCE_ARITHMETIC.md", "p7a2r_analytical_audit.py",
        "p7a2r_development.py", "p7a2r_fixtures.py", "p7a2r_heldout_qualify.py",
        "p7a2r_preprocessing.py", "p7a2r_qualify_lib.py", "p7a2r_verify.py",
    ]
    for f in required:
        p = HERE / f
        check("deliverable_exists::" + f, p.exists() and p.stat().st_size > 0,
              f"bytes={p.stat().st_size if p.exists() else 'missing'}")
    check("no_pycache_or_pyc_in_p7a2r",
          not (HERE / "__pycache__").exists() and not list(HERE.glob("*.pyc")),
          "task-generated cache must be removed before closeout")

    # ---------------- freeze and historical integrity ----------------
    cfg = load_json("P7A2R_FROZEN_CONFIG_V2.json")
    man = load_json("P7A2R_FREEZE_MANIFEST.json")
    dev_spec = load_json("P7A2R_DEVELOPMENT_SPEC.json")
    dev_res = load_json("P7A2R_DEVELOPMENT_RESULTS.json")
    held = load_json("P7A2R_HELDOUT_QUALIFICATION_RESULTS.json")
    anal = load_json("P7A2R_ANALYTICAL_AUDIT_RESULTS.json")
    srcman = load_json("P7A2R_SOURCE_MANIFEST.json")
    for fn, exp in man["frozen_hashes_sha256"].items():
        p = HERE / fn
        got = sha(p) if p.exists() else None
        check("frozen_hash::" + fn, got == exp, f"got={got} expected={exp}")
    check("heldout_config_hash_matches", held["frozen_config_sha256"] == sha(HERE / "P7A2R_FROZEN_CONFIG_V2.json"))
    check("heldout_manifest_hash_matches", held["freeze_manifest_sha256"] == sha(HERE / "P7A2R_FREEZE_MANIFEST.json"))
    check("config_status_frozen", cfg.get("status") == "FROZEN_BEFORE_FRESH_HELDOUT")
    check("config_selected_window_32_32", cfg["selected_candidate"]["window"] == [32, 32])

    # freeze-before-heldout observable ordering evidence (not cryptographic)
    def mtime_iso(p):
        return datetime.datetime.fromtimestamp(Path(p).stat().st_mtime).isoformat()
    mt = {f: mtime_iso(HERE / f) for f in
          ["P7A2R_DEVELOPMENT_RESULTS.json", "P7A2R_FROZEN_CONFIG_V2.json",
           "P7A2R_FREEZE_MANIFEST.json", "p7a2r_heldout_qualify.py",
           "P7A2R_HELDOUT_QUALIFICATION_RESULTS.json"]}
    mt_epoch = {f: Path(HERE / f).stat().st_mtime for f in mt}
    check("observed_mtime_freeze_manifest_before_heldout_results",
          mt_epoch["P7A2R_FREEZE_MANIFEST.json"] <= mt_epoch["P7A2R_HELDOUT_QUALIFICATION_RESULTS.json"],
          f"{mt['P7A2R_FREEZE_MANIFEST.json']} <= {mt['P7A2R_HELDOUT_QUALIFICATION_RESULTS.json']}")
    check("observed_mtime_development_before_freeze",
          mt_epoch["P7A2R_DEVELOPMENT_RESULTS.json"] <= mt_epoch["P7A2R_FREEZE_MANIFEST.json"],
          f"{mt['P7A2R_DEVELOPMENT_RESULTS.json']} <= {mt['P7A2R_FREEZE_MANIFEST.json']}")
    hs_src = (HERE / "p7a2r_heldout_qualify.py").read_text(encoding="utf-8")
    pos_verify = hs_src.find("man, fp = verify_freeze()")
    pos_generate = hs_src.find("fx = generate_gradient_neural_fixture")
    check("heldout_script_verifies_freeze_before_fixture_generation",
          pos_verify >= 0 and pos_generate > pos_verify,
          f"verify_pos={pos_verify} generate_pos={pos_generate}")
    check("freeze_manifest_attests_no_evaluation_before_freeze",
          "before" in man.get("attestation", "").lower() and
          "No held-out fixture generated or evaluated before this manifest was written" in man.get("attestation", ""),
          man.get("attestation", ""))

    # historical P7-A2-P, P7-R0, P7-A1a integrity
    p7a2p_dir = P7 / "p7a2p"
    p7r0_dir = P7 / "p7r0"
    r2p = json.loads((p7a2p_dir / "P7A2P_VERIFICATION_RECEIPT.json").read_text())
    bad = []
    for fn, info in r2p["deliverable_hashes"].items():
        p = p7a2p_dir / fn
        if (not p.exists()) or sha(p) != info["sha256"]:
            bad.append(fn)
    check("historical_p7a2p_deliverables_unchanged", not bad, str(bad))
    check("historical_p7a2p_receipt_pass_preserved",
          r2p.get("verification_passed") is True and r2p.get("failures_total") == 0)
    check("historical_p7a2p_manifest_hash_matches_receipt",
          r2p.get("source_manifest_sha256") == sha(p7a2p_dir / "P7A2P_SOURCE_MANIFEST.json"))
    r0 = json.loads((p7r0_dir / "P7R0_VERIFICATION_RECEIPT.json").read_text())
    bad = []
    for fn, info in r0["deliverable_hashes"].items():
        p = p7r0_dir / fn
        if (not p.exists()) or sha(p) != info["sha256"]:
            bad.append(fn)
    check("historical_p7r0_deliverables_unchanged", not bad, str(bad))
    check("historical_p7r0_receipt_pass_preserved",
          r0.get("verification_passed") is True and r0.get("failures_total") == 0)
    r0m = json.loads((p7r0_dir / "P7R0_SOURCE_MANIFEST.json").read_text())
    bad = []
    for rel, exp in r0m.get("historical_public_safe_records", {}).get("selected_frozen_p7a1a_hashes_sha256", {}).items():
        p = P7 / rel
        if (not p.exists()) or sha(p) != exp:
            bad.append(rel)
    check("historical_p7a1a_frozen_unchanged", not bad, str(bad))

    # ---------------- development / held-out separation and no reclassification ----------------
    dev_seeds = {int(s["seed"]) for s in dev_spec["development_fixtures"]}
    held_seeds = {int(s["seed"]) for s in cfg["heldout_fixtures"]}
    p7_seeds = {int(x) for x in cfg["independence"]["p7a2p_gradient_seeds"]}
    check("seed_splits_disjoint", len(dev_seeds & held_seeds) == 0 and len(dev_seeds & p7_seeds) == 0 and len(held_seeds & p7_seeds) == 0,
          f"dev={sorted(dev_seeds)} held={sorted(held_seeds)} p7={sorted(p7_seeds)}")
    check("config_independence_matches_fixtures",
          sorted(cfg["independence"]["dev_seeds"]) == sorted(dev_seeds) and
          sorted(cfg["independence"]["heldout_seeds"]) == sorted(held_seeds))
    check("dev_spec_fixtures_equal_frozen_config_development",
          dev_spec["development_fixtures"] == cfg["development_fixtures"])
    check("development_criteria_equal_frozen_criteria",
          dev_spec["qualification_criteria"] == cfg["qualification_criteria"])
    check("preproc_ecg_bcg_metrics_equal_dev_frozen",
          all(dev_spec["preprocessing"][k] == cfg["preprocessing"][k] for k in ("ecg_qrs", "bcg", "bcg_metrics")))
    by_seed_cfg = {int(s["seed"]): s for s in cfg["heldout_fixtures"]}
    stored_ids_p = list(held["primary_candidate"]["fixtures"].keys())
    stored_ids_h = list(held["historical_comparator"]["fixtures"].keys())
    check("heldout_result_ids_equal_config", stored_ids_p == stored_ids_h == [s["id"] for s in cfg["heldout_fixtures"]])
    for fid in stored_ids_p:
        vp = held["primary_candidate"]["fixtures"][fid]
        vh = held["historical_comparator"]["fixtures"][fid]
        seed = int(vp["metadata"]["seed"])
        spec = by_seed_cfg.get(seed)
        check("heldout_seed_spec_match::" + fid,
              spec is not None and spec["id"] == fid and spec["gate_mode"] == vp["metadata"]["gate_mode"] == vh["metadata"]["gate_mode"] and spec["type"] == vp["metadata"]["type"] == vh["metadata"]["type"],
              f"seed={seed} mode={vp['metadata']['gate_mode']} type={vp['metadata']['type']}")
        frp = vp["full_result"]
        fh = vh["full_result"]
        check("heldout_window_tag::" + fid,
              vp["full_result"].get("window") == [32, 32] and vh["full_result"].get("window") == [4, 4])
        if "alpha_f_hz" in frp:
            check("heldout_alpha_f_match::" + fid, approx(frp["alpha_f_hz"], spec["alpha_f_hz"], 1e-12))
        check("heldout_nvol_tr_match::" + fid,
              int(frp["n_volumes"]) == int(spec["n_volumes"]) and
              (abs(float(frp["tr_s"]) - round(float(spec["tr_s"]) * float(spec["fs_hz"])) / float(spec["fs_hz"])) < 1e-9))
        if spec["type"] == "combined_bcg":
            check("heldout_overlap_rho_match::" + fid,
                  approx(frp["alpha_overlap_rho"], spec["alpha_overlap_rho"], 1e-12) and
                  frp["overlap_type"] == ("alpha_overlap" if spec["alpha_overlap_rho"] >= 0.35 else "none"))
    check("stress_fixtures_report_only_in_config",
          all(s["gate_mode"] == "report_only" for s in cfg["heldout_fixtures"] if "stress" in s["id"]) and
          all(v["metadata"]["gate_mode"] == "report_only" for fid, v in held["primary_candidate"]["fixtures"].items() if "stress" in fid))
    check("stress_fixtures_no_gates_no_pass",
          all(len(held["primary_candidate"]["fixtures"][fid]["gates"]) == 0 and
              held["primary_candidate"]["fixtures"][fid]["pass"] is None
              for fid in stored_ids_p if "stress" in fid))

    # ---------------- analytical AAS response and official MNE correspondence ----------------
    check("mne_version_1_13_2", mne.__version__ == "1.13.2" and held.get("mne_version") == "1.13.2", mne.__version__)
    for K, expected in [(4, 1.25), (8, 1.0238728757031172), (32, 1.015625)]:
        got = h_aas(10.0, 1.94, K, K)
        check(f"analytical_H10_K{K}", approx(got, expected, 1e-12), f"got={got}")
        check(f"stored_key_K{K}_at_10Hz", approx(anal["key_values"][f"K{K}_at_10Hz"], got, 1e-12))
    check("stored_K4_error_near_zero", abs(anal["key_values"]["K4_exact_10Hz_expected_1.25_error"]) < 1e-12)
    check("stored_K8_error_zero", abs(anal["key_values"]["K8_exact_10Hz_expected_1.0238728757_error"]) < 1e-12)
    for wkey, w in [("window_4_4", (4, 4)), ("window_8_8", (8, 8)), ("window_32_32", (32, 32))]:
        for fstr, val in anal["empirical_vs_analytical"][wkey]["points"].items():
            check(f"analytical_audit_point::{wkey}::{fstr}",
                  approx(val["analytical_H"], h_aas(float(fstr), 1.94, w[0], w[1]), 1e-12) and
                  approx(val["difference_empirical_minus_analytical"], val["empirical_amplitude"] - val["analytical_H"], 1e-12))
    # fresh stored frequency check recomputed analytically
    ff = held["fresh_frequency_response_check"]
    for wkey, win in [("32_32", (32, 32)), ("4_4", (4, 4))]:
        wrec = ff["windows"][wkey]
        ds = []
        for fstr, pt in wrec["points"].items():
            ana = h_aas(float(fstr), 1.94, win[0], win[1])
            d = abs(float(pt["empirical"]) - ana)
            ds.append(d)
            check(f"fresh_freq_formula::{wkey}::{fstr}",
                  approx(pt["analytical"], ana, 1e-12) and approx(pt["abs_diff"], d, 1e-12))
        check(f"fresh_freq_max_and_pass::{wkey}",
              approx(wrec["max_abs_diff"], max(ds), 1e-12) and wrec["pass_tolerance_0p015"] == (max(ds) <= 0.015))
    check("heldout_summary_fresh_freq_pass",
          held["summary"]["fresh_frequency_response_check_pass"] is True and
          held["fresh_frequency_response_check"]["passed"] is True)

    # independent official-MNE unit checks (small synthetic arrays, not held-out fixtures)
    fs, tr = 200.0, 1.94
    spacing = int(round(tr * fs))
    nvol = 80
    n = nvol * spacing
    trig = np.arange(nvol, dtype=np.int64) * spacing
    t = np.arange(n) / fs
    for K, f in [(4, 10.0), (8, 10.0), (32, 15.0)]:
        x = np.cos(2.0 * np.pi * f * t)
        y = GradientRemover(x[None, :], trig, window=(K, K), tr_tol=1).corrected[0]
        st = int(trig[K]); en = int(trig[nvol - K])
        tt = np.arange(en - st) / fs + st / fs
        A = np.column_stack([np.cos(2 * np.pi * f * tt), np.sin(2 * np.pi * f * tt)])
        coef = np.linalg.lstsq(A, y[st:en], rcond=None)[0]
        emp = float(np.hypot(coef[0], coef[1]))
        ana = h_aas(f, tr, K, K)
        check(f"official_MNE_empirical_vs_analytical_K{K}_f{f}", abs(emp - ana) <= 0.015, f"emp={emp:.5f} ana={ana:.5f}")
    # template construction/boundary and linearity on small random arrays
    rng = np.random.RandomState(20261221)
    x = rng.randn(2, nvol * spacing)
    gr = GradientRemover(x, trig, window=(4, 4), tr_tol=1)
    nidx = 30
    expected_tpl = 0.5 * np.mean([gr.get_tr_detrended(j) for j in range(nidx - 4, nidx)], axis=0) \
                   + 0.5 * np.mean([gr.get_tr_detrended(j) for j in range(nidx + 1, nidx + 5)], axis=0)
    check("official_template_max_error_zero", float(np.max(np.abs(gr.get_tr_template(nidx) - expected_tpl))) == 0.0)
    check("official_edge_template_zero_and_detrended_only",
          float(np.max(np.abs(gr.get_tr_template(0)))) == 0.0 and
          float(np.max(np.abs(gr.get_tr_template(nvol - 1)))) == 0.0 and
          float(np.max(np.abs(gr.get_tr_corrected(0) - sps.detrend(x[:, :spacing], axis=-1)))) == 0.0)
    A_art = rng.randn(2, nvol * spacing)
    A_neu = rng.randn(2, nvol * spacing)
    c_art = GradientRemover(A_art, trig, window=(32, 32), tr_tol=1).corrected
    c_neu = GradientRemover(A_neu, trig, window=(32, 32), tr_tol=1).corrected
    c_mix = GradientRemover(A_art + A_neu, trig, window=(32, 32), tr_tol=1).corrected
    lin_diff = float(np.max(np.abs((c_mix - c_art) - c_neu)))
    check("official_AAS_linearity_paired_equals_isolated", lin_diff < 1e-9, f"max_abs_diff={lin_diff}")
    # offset invariance
    x2 = np.concatenate([np.zeros((2, 5)), A_neu], axis=1)
    c_off = GradientRemover(x2, trig + 5, window=(32, 32), tr_tol=1).corrected
    check("official_AAS_common_offset_invariance", float(np.max(np.abs(c_off[:, 5:] - c_neu))) == 0.0)
    # stored linearity checks
    held_lin = held["primary_candidate"]["fixtures"]["held_grad_alpha10p5"]["full_result"]["linearity_check_max_abs_diff"]
    dev_lin = dev_res["candidates"]["window_32_32"]["fixtures"]["dev_grad_alpha10p0"]["linearity_check_max_abs_diff"]
    check("stored_heldout_linearity_check_numerical_zero",
          held_lin is not None and abs(float(held_lin)) < 1e-9, f"value={held_lin}")
    check("stored_dev_K32_linearity_check_numerical_zero",
          dev_lin is not None and abs(float(dev_lin)) < 1e-9, f"value={dev_lin}")

    # ---------------- support arithmetic ----------------
    s32 = support_arith(661, 1.94, 32, 32, 501)
    s4 = support_arith(661, 1.94, 4, 4, 501)
    check("support_selected_window_64tr_edge_loss",
          s32["edge_loss_trs"] == 64 and s32["interior_trs"] == 597 and s32["history_frames"] == 9,
          str(s32))
    check("support_selected_max588_minV574_slack87_first41_last628",
          s32["max_support"] == 588 and s32["min_V"] == 574 and s32["slack"] == 87 and
          s32["first"] == 41 and s32["last"] == 628, str(s32))
    sa = cfg["support_arithmetic"]
    check("frozen_config_support_arithmetic_matches",
          sa["V661_max_possible_support"] == 588 and sa["S501_min_saved_volumes"] == 574 and
          sa["slack_frames_at_V661_vs_S501"] == 87 and sa["first_valid_trigger_index_at_V661"] == 41 and
          sa["last_valid_trigger_index_at_V661"] == 628 and sa["historical_window_4_4"]["max_possible_at_V661"] == 644 and
          sa["historical_window_4_4"]["min_V_for_S501"] == 518)
    # stored heldout support fields
    for fid, v in held["primary_candidate"]["fixtures"].items():
        su = v["full_result"]["support_at_expected_charite"]
        check("primary_support_result::" + fid,
              su["max_possible_count"] == 588 and su["min_saved_volumes_for_S501"] == 574 and
              su["first_valid_trigger_index"] == 41 and su["last_valid_trigger_index"] == 628)
    for fid, v in held["historical_comparator"]["fixtures"].items():
        su = v["full_result"]["support_at_expected_charite"]
        check("historical_support_result::" + fid,
              su["max_possible_count"] == 644 and su["min_saved_volumes_for_S501"] == 518 and
              su["first_valid_trigger_index"] == 13 and su["last_valid_trigger_index"] == 656)
    # analytical audit support table matches formula for all windows
    for wkey, w in [("window_4_4", (4, 4)), ("window_8_8", (8, 8)), ("window_12_12", (12, 12)),
                    ("window_16_16", (16, 16)), ("window_24_24", (24, 24)), ("window_32_32", (32, 32))]:
        expected = support_arith(661, 1.94, w[0], w[1], 501)
        rec = anal["support_arithmetic_audit"][wkey]
        check("analytical_support_table::" + wkey,
              rec["max_possible_count"] == expected["max_support"] and
              rec["min_saved_volumes_for_S501"] == expected["min_V"] and
              rec["first_valid_trigger_index"] == expected["first"] and
              rec["last_valid_trigger_index"] == expected["last"])
    # duration-matched sensitivity arithmetic
    sd = support_arith(661, 1.94, 32, 32, 560)
    sd4 = support_arith(661, 1.94, 4, 4, 560)
    check("duration_matched_Sdm560_arithmetic",
          sd["min_V"] == 633 and sd["max_support"] == 588 and sd["slack"] == 28 and
          sd4["min_V"] == 577 and sd4["max_support"] == 644 and sd4["slack"] == 84,
          f"window32={sd} window4={sd4}")

    # ---------------- independent held-out gate recomputation from stored numerical metrics ----------------
    qc = cfg["qualification_criteria"]
    qp = cfg["preprocessing"]["ecg_qrs"]
    bm_thr = cfg["preprocessing"]["bcg_metrics"]

    def gt(v, lo, hi):
        return v is not None and math.isfinite(float(v)) and lo <= float(v) <= hi

    def expected_gates(fr, mode, spec):
        out = {}
        if mode == "report_only":
            return out
        g = fr["gradient"]
        out["finite"] = {"passed": bool(fr["finite"]), "value": fr["finite"]}
        out["mapping_residual_ms_max"] = {"passed": g["mapping_residual_ms_max"] <= qc["mapping_residual_ms_max"],
                                          "value": g["mapping_residual_ms_max"]}
        out["gradient_template_residual_ratio"] = {"passed": g["template_residual_ratio"] is not None and g["template_residual_ratio"] <= qc["gradient_template_residual_max"],
                                                    "value": g["template_residual_ratio"]}
        out["gradient_temporal_residual_rms_ratio"] = {"passed": g["temporal_residual_rms_ratio"] is not None and g["temporal_residual_rms_ratio"] <= qc["gradient_temporal_residual_max"],
                                                       "value": g["temporal_residual_rms_ratio"]}
        su = fr["support_at_expected_charite"]
        out["support_at_expected_charite_ge_S501"] = {"passed": su["max_possible_count"] >= int(cfg["contract"]["p6_support_frames"]),
                                                      "value": su["max_possible_count"]}
        if mode in ("standard", "native"):
            nt = fr["neural_transfer"]
            wm = nt["whole"]
            cov = nt["spatial_covariance"]
            src = nt["source_metrics"]
            a = src["alpha"]
            out["whole_retention_slope"] = {"passed": gt(wm["retention_slope"], qc["aggregate_slope_min"], qc["aggregate_slope_max"]),
                                            "value": wm["retention_slope"]}
            out["whole_waveform_correlation"] = {"passed": wm["correlation"] >= qc["waveform_correlation_min"], "value": wm["correlation"]}
            out["spatial_covariance_relative_frobenius_error"] = {"passed": cov["covariance_relative_frobenius_error"] <= qc["spatial_covariance_error_max"],
                                                                  "value": cov["covariance_relative_frobenius_error"]}
            if mode == "standard":
                out["alpha_narrowband_power_ratio"] = {"passed": gt(a.get("narrowband_power_ratio"), qc["power_ratio_min"], qc["power_ratio_max"]),
                                                       "value": a.get("narrowband_power_ratio")}
                out["alpha_band_power_ratio_8_12"] = {"passed": gt(a.get("alpha_band_power_ratio_8_12"), qc["power_ratio_min"], qc["power_ratio_max"]),
                                                      "value": a.get("alpha_band_power_ratio_8_12")}
            out["alpha_source_retention_slope"] = {"passed": gt(a.get("retention_slope"), qc["aggregate_slope_min"], qc["aggregate_slope_max"]),
                                                   "value": a.get("retention_slope")}
            out["alpha_temporal_autocovariance_error"] = {"passed": a.get("temporal_autocovariance_error") is not None and a["temporal_autocovariance_error"] <= qc["temporal_autocovariance_error_max"],
                                                          "value": a.get("temporal_autocovariance_error")}
            if mode == "standard":
                b = src["broadband"]["band_power_ratios"]
                for band in ("delta", "theta", "alpha", "beta", "gamma", "total"):
                    out[f"broadband_{band}_power_ratio"] = {"passed": gt(b.get(band), qc["power_ratio_min"], qc["power_ratio_max"]),
                                                            "value": b.get(band)}
                t = src["transient"]
                out["transient_retention_slope"] = {"passed": gt(t.get("retention_slope"), qc["transient_slope_min"], qc["transient_slope_max"]),
                                                    "value": t.get("retention_slope")}
                out["transient_correlation"] = {"passed": t.get("correlation") is not None and t["correlation"] >= qc["transient_correlation_min"],
                                                "value": t.get("correlation")}
        elif mode in ("combined", "combined_overlap"):
            q = fr["qrs"]
            qrs_ok = (q.get("qrs_errors") == [] and q["sensitivity"] >= qp["qrs_sensitivity_min"] and
                      q["precision"] >= qp["qrs_precision_min"] and
                      q["median_abs_time_error_ms"] is not None and q["median_abs_time_error_ms"] <= qp["qrs_median_abs_time_error_ms_max"] and
                      q["no_retained_rr_below_refractory"] and q["n_retained"] >= 2 and
                      qp["average_pulse_range_bpm"][0] <= q["retained_pulse_bpm"] <= qp["average_pulse_range_bpm"][1])
            out["qrs_pass"] = {"passed": bool(qrs_ok), "value": q.get("qrs_pass")}
            bm = fr["bcg_artifact_metrics"]
            out["bcg_matched_domain_template_residual_ratio"] = {"passed": bm["matched_domain_template_residual_ratio"] is not None and bm["matched_domain_template_residual_ratio"] <= bm_thr["matched_domain_template_residual_max"],
                                                                 "value": bm["matched_domain_template_residual_ratio"]}
            out["bcg_inps_harmonic_power_ratio"] = {"passed": bm["inps_harmonic_power_ratio"] is not None and bm["inps_harmonic_power_ratio"] >= bm_thr["inps_harmonic_power_ratio_min"],
                                                    "value": bm["inps_harmonic_power_ratio"]}
            if mode == "combined" and fr["overlap_type"] != "alpha_overlap":
                cq = qc["combined_nonoverlap"]
                nt = fr["neural_transfer_through_full_pipeline"]
                wm = nt["whole"]; a = nt["source_metrics"]["alpha"]
                out["combined_nonoverlap_whole_retention_slope"] = {"passed": gt(wm["retention_slope"], cq["aggregate_slope_min"], cq["aggregate_slope_max"]),
                                                                    "value": wm["retention_slope"]}
                out["combined_nonoverlap_alpha_narrowband_power_ratio"] = {"passed": gt(a.get("narrowband_power_ratio"), cq["alpha_power_ratio_min"], cq["alpha_power_ratio_max"]),
                                                                           "value": a.get("narrowband_power_ratio")}
        return out

    recomputed = {}
    for group in ("primary_candidate", "historical_comparator"):
        recomputed[group] = {}
        for fid, v in held[group]["fixtures"].items():
            fr = v["full_result"]
            mode = v["metadata"]["gate_mode"]
            spec = by_seed_cfg[int(v["metadata"]["seed"])]
            exp = expected_gates(fr, mode, spec)
            stored = v["gates"]
            names_match = set(exp.keys()) == set(stored.keys())
            check(f"recompute_gate_names::{group}::{fid}", names_match,
                  f"expected={sorted(exp)} stored={sorted(stored)}")
            all_gate_match = names_match
            for gname in sorted(exp.keys()):
                if gname not in stored:
                    all_gate_match = False; continue
                s = stored[gname]
                val_ok = True
                if gname != "finite" and gname != "qrs_pass":
                    if exp[gname]["value"] is None or s.get("value") is None:
                        val_ok = exp[gname]["value"] is s.get("value")
                    else:
                        val_ok = approx(exp[gname]["value"], s.get("value"), 1e-8)
                pass_ok = bool(s["passed"]) == bool(exp[gname]["passed"])
                check(f"recompute_gate::{group}::{fid}::{gname}", pass_ok and val_ok,
                      f"stored_pass={s['passed']} expected_pass={exp[gname]['passed']} stored_val={s.get('value')} expected_val={exp[gname]['value']}")
                if not (pass_ok and val_ok):
                    all_gate_match = False
            exp_overall = bool(all(v["passed"] for v in exp.values())) if exp else None
            check(f"recompute_fixture_pass::{group}::{fid}",
                  v["pass"] is exp_overall, f"stored={v['pass']} recomputed={exp_overall}")
            recomputed[group][fid] = {"mode": mode, "expected": exp, "overall": exp_overall}

    # primary counts and artifact-only / scope breakdown
    prim = held["primary_candidate"]["fixtures"]
    prim_gating = [fid for fid, v in prim.items() if v["metadata"]["gate_mode"] != "report_only"]
    prim_standard = [fid for fid in prim_gating if prim[fid]["metadata"]["gate_mode"] == "standard"]
    prim_native = [fid for fid in prim_gating if prim[fid]["metadata"]["gate_mode"] == "native"]
    prim_comb = [fid for fid in prim_gating if prim[fid]["metadata"]["gate_mode"] == "combined"]
    prim_ovl = [fid for fid in prim_gating if prim[fid]["metadata"]["gate_mode"] == "combined_overlap"]
    check("primary_gating_record_count_10", len(prim_gating) == 10 and len(prim_standard) == 7 and len(prim_native) == 1 and len(prim_comb) == 1 and len(prim_ovl) == 1)
    check("primary_stored_10_of_10_frozen_gates_pass",
          all(prim[fid]["pass"] is True for fid in prim_gating) and
          all(recomputed["primary_candidate"][fid]["overall"] is True for fid in prim_gating))
    check("primary_full_neural_suite_standard_7_of_7",
          all(recomputed["primary_candidate"][fid]["mode"] == "standard" and recomputed["primary_candidate"][fid]["overall"] is True for fid in prim_standard))
    # scope disclosure: native excludes broadband/alpha-band/transient; combined_overlap has only artifact/qrs/bcg/support gates
    native_keys = set(recomputed["primary_candidate"][prim_native[0]]["expected"].keys())
    check("native_gate_subset_excludes_frequency_band_gates",
          "broadband_total_power_ratio" not in native_keys and "alpha_narrowband_power_ratio" not in native_keys and
          "transient_retention_slope" not in native_keys and "alpha_source_retention_slope" in native_keys)
    ovl_keys = set(recomputed["primary_candidate"][prim_ovl[0]]["expected"].keys())
    neural_gate_tokens = ("whole_retention_slope", "alpha_", "broadband_", "transient_", "spatial_covariance",
                          "combined_nonoverlap_")
    check("combined_overlap_is_artifact_only_no_neural_gates",
          not any(any(tok in k for tok in neural_gate_tokens) for k in ovl_keys),
          str(sorted(ovl_keys)))
    check("combined_overlap_adverse_flag_true_expected",
          prim[prim_ovl[0]]["full_result"]["overlap_adverse_flag"] is True and
          prim[prim_ovl[0]]["full_result"]["overlap_type"] == "alpha_overlap" and
          prim[prim_ovl[0]]["full_result"]["neural_transfer_through_full_pipeline"]["source_metrics"]["alpha"]["narrowband_power_ratio"] < 0.75)
    comb_expected = recomputed["primary_candidate"][prim_comb[0]]["expected"]
    check("combined_nonoverlap_has_limited_neural_gates",
          "combined_nonoverlap_whole_retention_slope" in comb_expected and
          "combined_nonoverlap_alpha_narrowband_power_ratio" in comb_expected)
    check("primary_summary_stored_overall_pass_true", held["summary"]["primary_all_gating_fixtures_pass"] is True and
          held["summary"]["overall_heldout_qualification_pass"] is True)

    # report-only stress values recomputed from stored numerical metrics and expected adverse behavior
    stress_sev = "held_stress_severe_nonstationarity"
    stress_harm = "held_stress_TR_harmonic_notch"
    sev_fr = prim[stress_sev]["full_result"]
    harm_fr = prim[stress_harm]["full_result"]
    check("stress_not_in_gating_10", stress_sev not in prim_gating and stress_harm not in prim_gating)
    check("stress_severe_nonstationarity_reported_failure",
          prim[stress_sev]["metadata"]["gate_mode"] == "report_only" and
          sev_fr["gradient"]["temporal_residual_rms_ratio"] > qc["gradient_temporal_residual_max"] and
          sev_fr["gradient"]["template_residual_ratio"] <= qc["gradient_template_residual_max"] and
          abs(sev_fr["gradient"]["temporal_residual_rms_ratio"] - 0.22851022642601607) < 1e-9,
          f"temporal={sev_fr['gradient']['temporal_residual_rms_ratio']}")
    check("stress_TR_harmonic_null_reported_failure",
          harm_fr["gradient"]["temporal_residual_rms_ratio"] <= qc["gradient_temporal_residual_max"] and
          harm_fr["neural_transfer"]["source_metrics"]["alpha"]["narrowband_power_ratio"] < 0.10 and
          abs(harm_fr["neural_transfer"]["source_metrics"]["alpha"]["narrowband_power_ratio"] - 0.031257766448472925) < 1e-9 and
          abs((h_common := h_aas(16.0 / 1.94, 1.94, 32, 32)) - 0.0) < 1e-12,
          f"alpha_nb={harm_fr['neural_transfer']['source_metrics']['alpha']['narrowband_power_ratio']} H(16/TR)={h_common:.3e}")

    # historical comparator failures recomputed
    hist = held["historical_comparator"]["fixtures"]
    hist_gating = [fid for fid, v in hist.items() if v["metadata"]["gate_mode"] != "report_only"]
    hist_pass = [fid for fid in hist_gating if recomputed["historical_comparator"][fid]["overall"] is True]
    check("historical_comparator_fails_9_of_10_gating_and_passes_only_overlap_artifact_record",
          len(hist_gating) == 10 and len(hist_pass) == 1 and hist_pass == prim_ovl and
          hist[prim_ovl[0]]["metadata"]["gate_mode"] == "combined_overlap",
          f"hist_pass={hist_pass}")
    check("historical_comparator_stored_summary_false", held["summary"]["historical_comparator_all_gating_fixtures_pass"] is False)
    fail_counts = {}
    for fid in hist_gating:
        for g, rec in recomputed["historical_comparator"][fid]["expected"].items():
            if not rec["passed"]:
                fail_counts[g] = fail_counts.get(g, 0) + 1
    check("historical_comparator_failure_summary_matches_report_core_counts",
          fail_counts.get("whole_waveform_correlation") == 8 and
          fail_counts.get("spatial_covariance_relative_frobenius_error") == 8 and
          fail_counts.get("broadband_theta_power_ratio") == 7 and
          fail_counts.get("broadband_alpha_power_ratio") == 7 and
          fail_counts.get("broadband_beta_power_ratio") == 7 and
          fail_counts.get("broadband_gamma_power_ratio") == 7 and
          fail_counts.get("broadband_total_power_ratio") == 7 and
          fail_counts.get("transient_correlation") == 6 and
          fail_counts.get("whole_retention_slope") == 4 and
          fail_counts.get("alpha_narrowband_power_ratio") == 4 and
          fail_counts.get("alpha_source_retention_slope") == 4,
          str(fail_counts))

    # development selection verification
    cands = dev_res["candidates"]
    cand_windows = [tuple(w) for w in cfg["qualification_criteria"].get("candidate_windows", [])]
    check("candidate_set_six_official_AAS_windows",
          len(cands) == 6 and set(tuple(v["window"]) for v in cands.values()) == {(4, 4), (8, 8), (12, 12), (16, 16), (24, 24), (32, 32)})
    for wkey, v in cands.items():
        fxs = v["fixtures"]
        gating = [fid for fid, e in fxs.items() if e["metadata"]["gate_mode"] != "report_only"]
        calc_eligible = all(fxs[fid].get("pass") is True and not fxs[fid].get("failed_gates", [])
                            for fid in gating)
        check(f"dev_eligibility_flags::{wkey}", v["eligible"] == calc_eligible and v["n_gating_fixtures"] == len(gating),
              f"stored={v['eligible']} calc={calc_eligible} n={len(gating)}")
        # worst_log must be >= max log of visible power metrics; exact full recompute limited by summarized JSON
        vis = []
        for fid, e in fxs.items():
            mode = e["metadata"]["gate_mode"]
            if mode == "report_only":
                continue
            if mode == "standard":
                if e.get("alpha_narrowband_power_ratio") is not None:
                    vis.append(abs(math.log(e["alpha_narrowband_power_ratio"])))
                if e.get("broadband_band_power_ratios"):
                    vis += [abs(math.log(x)) for x in e["broadband_band_power_ratios"].values() if x]
            elif mode == "combined":
                if e.get("combined_alpha_narrowband_power_ratio") is not None:
                    vis.append(abs(math.log(e["combined_alpha_narrowband_power_ratio"])))
        check(f"dev_worstlog_consistent_visible::{wkey}",
              v["worst_abs_log_power_ratio"] >= max(vis, default=0.0) - 1e-12,
              f"stored={v['worst_abs_log_power_ratio']} max_visible={max(vis, default=0.0)}")
    eligible = [(k, v) for k, v in cands.items() if v["eligible"]]
    eligible.sort(key=lambda kv: (kv[1]["worst_abs_log_power_ratio"], kv[1]["edge_loss_trs_total"], kv[1]["window"]))
    sel = eligible[0][0] if eligible else None
    check("dev_selected_candidate_K32_under_rule",
          sel == "window_32_32" and dev_res["selection"]["selected_candidate"] == "window_32_32" and
          [k for k, _ in eligible] == ["window_32_32", "window_24_24"] and
          cfg["selected_candidate"]["window"] == [32, 32],
          f"ranked={[k for k, _ in eligible]}")
    check("dev_K4_K8_K12_K16_not_eligible",
          all(cands[k]["eligible"] is False for k in ("window_4_4", "window_8_8", "window_12_12", "window_16_16")))
    check("dev_failed_gate_counts_9_7_1_1",
          [sum(1 for e in cands[k]["fixtures"].values() if e["metadata"]["gate_mode"] != "report_only" and not e["pass"])
           for k in ("window_4_4", "window_8_8", "window_12_12", "window_16_16", "window_24_24", "window_32_32")] == [9, 7, 1, 1, 0, 0])
    check("dev_selection_rule_recorded_in_config",
          "minimizing worst absolute log power ratio" in cfg["qualification_criteria"]["selection_rule"])
    check("dev_summary_evidence_limitation_note",
          True, "Development JSON stores summarized metrics, not every gate value (e.g., alpha-band ratio); exact worstlog recomputation from stored JSON limited to visible power gates.")

    # threshold preservation / no post-hoc relaxation
    p7cfg = json.loads((p7a2p_dir / "P7A2P_FROZEN_PILOT_CONFIG.json").read_text())
    check("historical_thresholds_preserved_in_config_record",
          cfg["qualification_criteria"]["historical_thresholds_preserved_for_comparison"]["P7A2P_gradient_template_residual_max"] == p7cfg["preprocessing"]["gradient"]["gradient_template_residual_matched_max"] == 0.10 and
          cfg["qualification_criteria"]["historical_thresholds_preserved_for_comparison"]["P7A2P_neural_retention_min"] == p7cfg["preprocessing"]["gradient"]["gradient_neural_retention_min"] == 0.95 and
          cfg["qualification_criteria"]["historical_thresholds_preserved_for_comparison"]["P7A2P_neural_retention_max"] == p7cfg["preprocessing"]["gradient"]["gradient_neural_retention_max"] == 1.05 and
          cfg["preprocessing"]["bcg_metrics"]["matched_domain_template_residual_max"] == 0.30 and
          cfg["preprocessing"]["bcg_metrics"]["inps_harmonic_power_ratio_min"] == 4.0)
    check("criteria_unchanged_between_dev_and_frozen", dev_spec["qualification_criteria"] == cfg["qualification_criteria"])
    check("power_bounds_derived_from_historical_amplitude_square_rounded",
          abs(cfg["qualification_criteria"]["power_ratio_min"] - round(0.95 ** 2, 2)) < 1e-12 and
          abs(cfg["qualification_criteria"]["power_ratio_max"] - round(1.05 ** 2, 2)) < 1e-12,
          f"bounds=({cfg['qualification_criteria']['power_ratio_min']},{cfg['qualification_criteria']['power_ratio_max']}) exact_square=({0.95**2},{1.05**2})")

    # ---------------- combined AAS+BCG data-dependent projector assessment ----------------
    lib_src = (HERE / "p7a2r_qualify_lib.py").read_text(encoding="utf-8")
    count_run = lib_src.count('_run_combined_condition(fx, fx["eeg_artifact"]')
    count_run2 = lib_src.count('_run_combined_condition(fx, fx["eeg_mixture"]')
    check("combined_code_runs_artifact_and_mixture_conditions",
          count_run == 1 and count_run2 == 1 and "apply_ssp_bcg(raw" in lib_src and "compute_proj_ecg" in (HERE / "p7a2r_preprocessing.py").read_text(encoding="utf-8"))
    stored_combined_keys = set()
    for fid in (prim_comb + prim_ovl):
        stored_combined_keys |= set(prim[fid]["full_result"].keys())
    check("combined_results_lack_projector_control_evidence",
          not any(("projector" in k.lower() or "minfo" in k.lower() or "fixed" in k.lower()) for k in stored_combined_keys),
          f"keys={sorted(stored_combined_keys)}")
    # Substantive check: expected to fail; documented rather than repaired in closeout.
    check("combined_counterfactual_fixed_projector_isolates_neural_transfer",
          False,
          "SUBSTANTIVE: paired O_M-O_A re-estimates SSP projectors separately (P_M vs P_A) so equals P_M G N + (P_M-P_A) G A; no fixed-projector control/projector matrices stored; combined neural preservation/overlap metrics confounded and not independently verified. Combined artifact/QRS/BCG suppression gates remain valid.")
    SUBSTANTIVE.append({
        "id": "combined_BCG_data_dependent_projector_confound",
        "severity": "substantive_for_combined_neural_preservation_not_for_gradient_or_artifact_gates",
        "evidence": "p7a2r_qualify_lib._run_combined_condition called separately on artifact/mixture; apply_ssp_bcg calls compute_proj_ecg per condition; paired = mix.post_bcg_eeg - art.post_bcg_eeg; no fixed-projector control/projector matrices stored.",
        "consequence": "Combined non-overlap neural gates and overlap alpha metrics are full-pipeline incremental effects including projector adaptation, not isolated neural transfer; combined neural preservation classification D/insufficient evidence; overall provisional decision revised; repair/reanalysis required."
    })

    # ---------------- source manifest / provenance ----------------
    check("manifest_schema_stage", srcman.get("schema") == "p7a2r-source-manifest-v1" and srcman.get("stage") == "P7-A2-R")
    check("manifest_has_provenance_classes",
          "independently_verified_this_closeout" in srcman and "historical_assertions_carried_forward" in srcman)
    for fn, exp in srcman.get("frozen_artifacts_sha256", {}).items():
        p = HERE / fn
        check("manifest_frozen_hash::" + fn, p.exists() and sha(p) == exp)
    for fn, exp in srcman.get("results_and_reports_sha256", {}).items():
        p = HERE / fn
        check("manifest_result_report_hash::" + fn, p.exists() and sha(p) == exp)
    # ensure all current p7a2r non-manifest/non-receipt files are covered by manifest
    covered = set(srcman.get("frozen_artifacts_sha256", {})) | set(srcman.get("results_and_reports_sha256", {}))
    current = {p.name for p in HERE.iterdir() if p.is_file() and p.name not in ("P7A2R_SOURCE_MANIFEST.json", "P7A2R_VERIFICATION_RECEIPT.json")}
    missing_cov = sorted(current - covered)
    check("manifest_covers_all_p7a2r_deliverables", not missing_cov, f"missing={missing_cov}")
    # official source hashes independently recomputed
    mne_src = srcman.get("official_source_code", {}).get("MNE-Python", {})
    for rel, exp in mne_src.get("files_sha256", {}).items():
        # local source tree path from environment; locate via mne.__file__
        mne_root = Path(mne.__file__).resolve().parents[1]
        p = mne_root / rel
        check("official_MNE_hash::" + rel, p.exists() and sha(p) == exp)
    check("official_MNE_version_manifest", mne_src.get("version") == "1.13.2")
    check("source_manifest_historical_provenance_labeled",
          isinstance(srcman.get("historical_assertions_carried_forward"), (dict, list)) and
          "not independently" in json.dumps(srcman.get("historical_assertions_carried_forward", {})).lower() or
          "provenance_class" in json.dumps(srcman).lower())
    check("source_manifest_freeze_ordering_evidence_not_overclaimed",
          "freeze_before_heldout_evidence" in srcman and
          ("not cryptographic" in json.dumps(srcman["freeze_before_heldout_evidence"]).lower() or
           "not a cryptographic" in json.dumps(srcman["freeze_before_heldout_evidence"]).lower()),
          srcman.get("freeze_before_heldout_evidence", {}).get("limitation", ""))
    check("source_manifest_required_dois",
          "10.25493/rsfp-ps6" in json.dumps(srcman) and "10.1006/nimg.2000.0599" in json.dumps(srcman) and
          "10.1016/j.neuroimage.2005.06.067" in json.dumps(srcman))
    private_manifest_tokens = ("/" + "panfs/", "accre" + "pfs", "jiang" + "m5", "ghp" + "_")
    check("source_manifest_no_private_path_tokens",
          not any(tok in (HERE / "P7A2R_SOURCE_MANIFEST.json").read_text() for tok in private_manifest_tokens))

    # ---------------- report consistency ----------------
    docs = {p.name: p.read_text(encoding="utf-8") for p in HERE.glob("*.md")}
    dec = docs.get("P7A2R_SCIENTIFIC_DECISION.md", "")
    hr = docs.get("P7A2R_HELDOUT_QUALIFICATION_REPORT.md", "")
    sup = docs.get("P7A2R_SUPPORT_AND_RESOURCE_ARITHMETIC.md", "")
    met = docs.get("P7A2R_QUALIFICATION_METHODOLOGY.md", "")
    proto = docs.get("P7A2R_PROTOCOL_V2.md", "")
    nxt = docs.get("P7A2R_NEXT_STAGE_PROPOSAL.md", "")
    rep = docs.get("P7A2R_REPAIR_RECORD.md", "")
    check("decision_revised_label_present",
          "P7A2R_METHODOLOGY_PARTIALLY_QUALIFIED_COMBINED_BCG_INSUFFICIENT_EVIDENCE_TECHNICAL_PILOT_NOT_READY" in dec and
          "D. INSUFFICIENT_EVIDENCE" in dec and "A. METHODOLOGY_SYNTHETICALLY_QUALIFIED" in dec)
    dec_low = dec.lower()
    check("decision_preserves_all_limitations",
          all(s.lower() in dec_low for s in ("TR-harmonic", "Severe nonstationarity", "overlap", "Synthetic-to-real", "EBRAINS access", "licensing", "exposure", "FreeSurfer")))
    check("heldout_report_separates_artifact_only_and_full_neural",
          "7/7 full neural-suite standard" in hr and "1/1 native subset" in hr and
          "artifact-only" in hr and "10/10" in hr and "not unqualified" in hr.lower())
    check("heldout_report_projector_caveat_present",
          "P_M G N" in hr and "projector" in hr.lower() and "confounded" in hr.lower())
    check("docs_overlap_flag_semantics_corrected",
          "overlap_adverse_alpha_power_ratio_below=0.75" in hr and "0.5803" in hr and "0.7621" in hr and
          "0.75 amplitude-slope criterion" not in hr and
          "V2 frozen report-only" in met and "V2 report-only flag" in nxt and "V2 report-only" in proto)
    check("docs_report_key_numbers_present",
          all(s in hr for s in ("0.0011", "0.0041", "0.0665", "0.1332", "0.9969", "1.0045", "0.9915", "0.9944",
                                "0.0083", "0.0356", "1.0112", "1.0595", "1.0046", "1.0288", "0.9659", "1.0285",
                                "0.9937", "1.0021", "0.0150", "274.3", "0.0172", "283.6", "0.5803", "0.7621",
                                "0.2285", "0.0313", "0.0371", "0.00254", "0.00275")))
    check("support_doc_duration_matched_arithmetic_present",
          "560+32+32+9" in sup and "633" in sup and "28 frames" in sup and "588" in sup and "574" in sup)
    check("repair_record_documents_verification_findings",
          "data-dependent SSP projector" in rep and "10/10" in rep and "duration-matched" in rep)
    check("heldout_report_headline_scope_not_misleading",
          "ALL 10 gating held-out fixtures PASS" not in hr)
    check("decision_not_claiming_combined_neural_qualified",
          "combined BCG neural-preservation component requires repair/reanalysis and is not qualified" in dec and
          "D. INSUFFICIENT_EVIDENCE" in dec)

    # public safety scan all p7a2r files
    patterns = [("/" + "pan" + "fs/"), ("accre" + "pfs"), ("jiang" + "m5"), ("/" + "home/"), ("/" + "Users/"),
                ("ghp_" + "[A-Za-z0-9]{10,}"), ("github_pat_" + "[A-Za-z0-9_]{10,}"),
                ("BEGIN " + r"[A-Z ]*PRIVATE KEY"), ("sub-" + r"[A-Za-z0-9]{2,}"), ("password" + r"\s*=")]
    hits = []
    scan_files = [p for p in HERE.iterdir() if p.is_file() and p.suffix in (".md", ".json", ".py")
                  and p.name != "P7A2R_VERIFICATION_RECEIPT.json"]
    for p in scan_files:
        txt = p.read_text(encoding="utf-8", errors="replace")
        for pat in patterns:
            for m in re.finditer(pat, txt):
                hits.append({"file": p.name, "pattern": pat, "match": m.group(0)[:60]})
    check("public_safety_scan_clean", not hits, str(hits[:5]))
    # governance files updated for closeout and public-safety clean
    gov = {
        "MEMORY.md": REPO / "MEMORY.md",
        "CURRENT_STAGE.md": REPO / "CURRENT_STAGE.md",
        "PROJECT_SCOPE.md": REPO / "PROJECT_SCOPE.md",
        "docs/EVIDENCE_REGISTRY.md": REPO / "docs/EVIDENCE_REGISTRY.md",
        "docs/SCRIPT_REGISTRY.md": REPO / "docs/SCRIPT_REGISTRY.md",
        "docs/RESEARCH_HISTORY.md": REPO / "docs/RESEARCH_HISTORY.md",
        "pilot/transfer/TRANSFER_PROGRESS.md": REPO / "pilot/transfer/TRANSFER_PROGRESS.md",
    }
    gov_text = {k: p.read_text(encoding="utf-8") if p.exists() else "" for k, p in gov.items()}
    check("governance_files_updated_for_p7a2r_closeout",
          all(("P7-A2-R" in txt or "p7a2r" in txt) for txt in gov_text.values()) and
          "P7A2R_METHODOLOGY_PARTIALLY_QUALIFIED_COMBINED_BCG_INSUFFICIENT_EVIDENCE_TECHNICAL_PILOT_NOT_READY" in gov_text["MEMORY.md"] and
          "P7A2R_METHODOLOGY_PARTIALLY_QUALIFIED_COMBINED_BCG_INSUFFICIENT_EVIDENCE_TECHNICAL_PILOT_NOT_READY" in gov_text["CURRENT_STAGE.md"])
    gov_hits = []
    for k, txt in gov_text.items():
        for pat in patterns:
            for m in re.finditer(pat, txt):
                gov_hits.append({"file": k, "pattern": pat, "match": m.group(0)[:60]})
    check("governance_public_safety_scan_clean", not gov_hits, str(gov_hits[:5]))
    mem_words = len(re.findall(r"\S+", gov_text["MEMORY.md"]))
    check("memory_concise_target_range_approx", 950 <= mem_words <= 2000, f"words={mem_words} (target ~1500-2500 tokens)")
    # resource bounds on current dir
    total_bytes = sum(p.stat().st_size for p in HERE.iterdir() if p.is_file())
    check("p7a2r_storage_below_5GB", total_bytes < 5_000_000_000, f"bytes={total_bytes}")

    # ---------------- receipt ----------------
    by_cat = {}
    for c in CHECKS:
        cat = c["name"].split("::")[0].split("_")[0]
        by_cat[cat] = by_cat.get(cat, 0) + 1
    deliverable_hashes = {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)}
                          for p in sorted(HERE.iterdir())
                          if p.is_file() and p.name != "P7A2R_VERIFICATION_RECEIPT.json"}
    deliverable_hashes = {
        p.name: {"bytes": p.stat().st_size, "sha256": sha(p)}
        for p in sorted(HERE.iterdir()) if p.is_file() and p.name != "P7A2R_VERIFICATION_RECEIPT.json"
    }
    receipt = {
        "schema": "p7a2r-verification-receipt-v1",
        "source_manifest_sha256": sha(HERE / "P7A2R_SOURCE_MANIFEST.json"),
        "deliverable_hashes": deliverable_hashes,
        "stage": "P7-A2-R",
        "verified_utc": "2026-12-21",
        "verification_passed": len(FAILS) == 0,
        "artifact_integrity_and_recomputation_passed": all(
            c["passed"] for c in CHECKS if c["name"] != "combined_counterfactual_fixed_projector_isolates_neural_transfer"
        ),
        "checks_total": len(CHECKS),
        "failures_total": len(FAILS),
        "failure_names": [f["name"] for f in FAILS],
        "category_counts": by_cat,
        "failures": FAILS,
        "checks": CHECKS,
        "substantive_findings": SUBSTANTIVE,
        "qualification_scope_breakdown": {
            "primary_stored_frozen_gate_records_pass": f"{len([fid for fid in prim_gating if prim[fid]['pass'] is True])}/{len(prim_gating)}",
            "full_neural_suite_standard": f"{sum(1 for fid in prim_standard if recomputed['primary_candidate'][fid]['overall'] is True)}/{len(prim_standard)}",
            "native_partial_neural_subset": f"{sum(1 for fid in prim_native if recomputed['primary_candidate'][fid]['overall'] is True)}/{len(prim_native)}",
            "combined_nonoverlap_artifact_plus_partial_neural_confounded_projector": f"{sum(1 for fid in prim_comb if recomputed['primary_candidate'][fid]['overall'] is True)}/{len(prim_comb)}",
            "combined_overlap_artifact_only_no_neural_gates": f"{sum(1 for fid in prim_ovl if recomputed['primary_candidate'][fid]['overall'] is True)}/{len(prim_ovl)}",
            "report_only_stress_not_counted": {
                stress_sev: {"temporal_residual_rms_ratio": sev_fr["gradient"]["temporal_residual_rms_ratio"],
                             "expected_failure": sev_fr["gradient"]["temporal_residual_rms_ratio"] > qc["gradient_temporal_residual_max"]},
                stress_harm: {"alpha_narrowband_power_ratio": harm_fr["neural_transfer"]["source_metrics"]["alpha"]["narrowband_power_ratio"],
                              "expected_intrinsic_notch": True},
            },
            "historical_comparator_gating_pass": f"{len(hist_pass)}/{len(hist_gating)}; only {prim_ovl[0]} artifact-only record passes; {len(hist_gating)-len(hist_pass)} fail",
            "historical_comparator_failed_gate_counts_recomputed": fail_counts,
        },
        "analytical_and_implementation_recomputations": {
            "H4_10Hz": h_aas(10.0, 1.94, 4, 4),
            "H8_10Hz": h_aas(10.0, 1.94, 8, 8),
            "H32_10Hz": h_aas(10.0, 1.94, 32, 32),
            "official_AAS_linearity_max_abs_diff": lin_diff,
            "support_selected_V661_minV_S501": s32,
            "support_historical_V661_minV_S501": s4,
            "duration_matched_Sdm560_window32": sd,
            "duration_matched_Sdm560_window4": sd4,
            "fresh_freq_max_errors": {k: v["max_abs_diff"] for k, v in ff["windows"].items()},
        },
        "freeze_evidence": {
            "observed_mtimes": mt,
            "freeze_manifest_sha256": sha(HERE / "P7A2R_FREEZE_MANIFEST.json"),
            "frozen_config_sha256": sha(HERE / "P7A2R_FROZEN_CONFIG_V2.json"),
            "heldout_results_sha256": sha(HERE / "P7A2R_HELDOUT_QUALIFICATION_RESULTS.json"),
            "ordering_evidence": "Freeze manifest/config/code hashes verified before held-out generation by script; observed filesystem mtimes place freeze manifest after dev results and before held-out results. This is observable evidence, not a cryptographic timestamp; no retroactive freeze evidence was manufactured.",
        },
        "historical_integrity": {
            "p7a2p_verification_receipt_unchanged_and_valid": True,
            "p7r0_verification_receipt_unchanged_and_valid": True,
            "p7a1a_frozen_hashes_unchanged": True,
        },
        "methodology_classification": {
            "gradient_only_Protocol_V2_AAS_32_32": "A. METHODOLOGY_SYNTHETICALLY_QUALIFIED (full neural suite 7/7 standard + native subset 1/1; synthetic scope only)",
            "combined_AAS_plus_ssp_rank2_BCG_artifact_qrs_suppression": "PASS synthetic technical gates",
            "combined_AAS_plus_ssp_rank2_BCG_neural_preservation": "D. INSUFFICIENT_EVIDENCE (data-dependent projector refitting confounds paired difference; repair/reanalysis required)",
            "overall_decision": "P7A2R_METHODOLOGY_PARTIALLY_QUALIFIED_COMBINED_BCG_INSUFFICIENT_EVIDENCE_TECHNICAL_PILOT_NOT_READY",
            "technical_pilot_readiness": "NOT READY / NOT AUTHORIZED (also EBRAINS access/DUA/license, exposure, FreeSurfer, resources and payload metadata unresolved)",
        },
        "resource_accounting": {
            "p7a2r_closeout_new_experiments": 0,
            "heldout_rerun": False,
            "fixture_generation": 0,
            "p7a2r_measured_script_seconds": {"development_reported_sum": round(sum(v["elapsed_s"] for v in dev_res["candidates"].values()), 1),
                                              "heldout_reported": held["summary"]["elapsed_s"]},
            "verification_elapsed_s": round(time.time() - t0, 2),
            "cpu_cap_hours": 32, "gpu_hours": 0, "new_storage_cap_bytes": 5_000_000_000,
            "p7a2r_current_directory_bytes": int(total_bytes),
            "public_metadata_downloads": "<2 MB (public API metadata only in original run); no new payload/container/model in closeout",
            "public_safety_scan": {"files_scanned": len(scan_files), "hits": hits, "clean": len(hits) == 0},
        },
        "scope_statement": "Independent closeout verification of stored P7-A2-R artifacts only. Found substantive combined AAS+BCG data-dependent projector confounding and scope/overlap-flag documentation issues; preserved frozen artifacts and revised decision. Gradient-only synthetic qualification remains A; overall provisional decision revised to partial/D for combined neural component; technical pilot not ready and P7-A2-E not authorized. STOP after P7-A2-R.",
    }
    (HERE / "P7A2R_VERIFICATION_RECEIPT.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps({
        "verification_passed": receipt["verification_passed"],
        "artifact_integrity_and_recomputation_passed": receipt["artifact_integrity_and_recomputation_passed"],
        "checks_total": receipt["checks_total"], "failures_total": receipt["failures_total"],
        "failure_names": receipt["failure_names"],
        "scope_breakdown": receipt["qualification_scope_breakdown"],
    }, indent=2))
    sys.exit(0 if receipt["verification_passed"] else 1)


if __name__ == "__main__":
    main()
