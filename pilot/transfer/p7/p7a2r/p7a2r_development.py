#!/usr/bin/env python3
"""P7-A2-R Task 3 development diagnostics (development fixtures only).

This script reads only P7A2R_DEVELOPMENT_SPEC.json; it never generates or reads
held-out fixtures. After development selection, Protocol V2 is frozen and a
separate held-out script is run once.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import json, math, time
from pathlib import Path
import numpy as np
from p7a2r_fixtures import generate_gradient_neural_fixture, generate_combined_bcg_fixture
from p7a2r_qualify_lib import evaluate_gradient_neural_fixture, evaluate_combined_fixture

HERE = Path(__file__).resolve().parent


def summarize(res):
    failed = [k for k, v in res.get("gates", {}).items() if not v["passed"]]
    return {
        "pass": res.get("pass"),
        "n_gates": len(res.get("gates", {})),
        "failed_gates": failed,
        "gradient_template_residual_ratio": res.get("gradient", {}).get("template_residual_ratio"),
        "gradient_temporal_residual_rms_ratio": res.get("gradient", {}).get("temporal_residual_rms_ratio"),
    }


def main():
    cfg = json.loads((HERE / "P7A2R_DEVELOPMENT_SPEC.json").read_text(encoding="utf-8"))
    required19 = cfg["contract"]["required19"]
    results = {
        "schema": "p7a2r-development-results-v1",
        "stage": "P7-A2-R",
        "note": "Development split only. Held-out fixtures not generated/evaluated here.",
        "candidates": {},
    }
    power_gate_values = {}
    for win in cfg["candidate_windows"]:
        K = tuple(win)
        wkey = f"window_{K[0]}_{K[1]}"
        results["candidates"][wkey] = {"window": list(K), "fixtures": {}}
        t0 = time.time()
        for spec in cfg["development_fixtures"]:
            fid = spec["id"]
            if spec["type"] == "gradient_neural":
                fx = generate_gradient_neural_fixture(spec, required19)
                # explicit linearity verification on one standard 200 Hz dev fixture per candidate
                chk = bool(fid == "dev_grad_alpha10p0")
                res = evaluate_gradient_neural_fixture(fx, K, cfg, check_linearity=chk)
                entry = summarize(res)
                entry["linearity_check_max_abs_diff"] = res["linearity_check_max_abs_diff"]
                if "alpha" in res["neural_transfer"]["source_metrics"]:
                    a = res["neural_transfer"]["source_metrics"]["alpha"]
                    entry["alpha_narrowband_power_ratio"] = a.get("narrowband_power_ratio")
                    entry["alpha_slope"] = a.get("retention_slope")
                entry["whole_slope"] = res["neural_transfer"]["whole"]["retention_slope"]
                entry["spatial_cov_error"] = res["neural_transfer"]["spatial_covariance"]["covariance_relative_frobenius_error"]
                if "broadband" in res["neural_transfer"]["source_metrics"]:
                    entry["broadband_band_power_ratios"] = res["neural_transfer"]["source_metrics"]["broadband"].get("band_power_ratios")
                results["candidates"][wkey]["fixtures"][fid] = {"metadata": {"gate_mode": spec["gate_mode"], "seed": spec["seed"]}, **entry}
                if spec["gate_mode"] not in ("report_only",):
                    for gname, gv in res.get("gates", {}).items():
                        if (gname.startswith(("alpha_", "broadband_", "combined_nonoverlap_alpha_"))
                                and "power_ratio" in gname and gv["value"] is not None):
                            power_gate_values.setdefault(wkey, []).append(abs(math.log(float(gv["value"]))))
            else:
                fx = generate_combined_bcg_fixture(spec, required19)
                res = evaluate_combined_fixture(fx, K, cfg)
                entry = summarize(res)
                entry["bcg_matched_ratio"] = res["bcg_artifact_metrics"]["matched_domain_template_residual_ratio"]
                entry["bcg_inps"] = res["bcg_artifact_metrics"]["inps_harmonic_power_ratio"]
                entry["qrs_pass"] = res["qrs"]["qrs_pass"]
                entry["overlap_type"] = res["overlap_type"]
                entry["overlap_adverse_flag"] = res["overlap_adverse_flag"]
                if "alpha" in res["neural_transfer_through_full_pipeline"]["source_metrics"]:
                    a = res["neural_transfer_through_full_pipeline"]["source_metrics"]["alpha"]
                    entry["combined_alpha_narrowband_power_ratio"] = a.get("narrowband_power_ratio")
                    entry["combined_alpha_slope"] = a.get("retention_slope")
                results["candidates"][wkey]["fixtures"][fid] = {"metadata": {"gate_mode": spec["gate_mode"], "seed": spec["seed"]}, **entry}
                if spec["gate_mode"] not in ("report_only",):
                    for gname, gv in res.get("gates", {}).items():
                        if (gname.startswith(("alpha_", "broadband_", "combined_nonoverlap_alpha_"))
                                and "power_ratio" in gname and gv["value"] is not None):
                            power_gate_values.setdefault(wkey, []).append(abs(math.log(float(gv["value"]))))
        # eligibility and selection score
        gating = cfg["qualification_criteria"]["selection_rule"]
        all_pass = True
        n_gating = 0
        for fid, entry in results["candidates"][wkey]["fixtures"].items():
            if entry["metadata"]["gate_mode"] != "report_only":
                n_gating += 1
                if not entry["pass"]:
                    all_pass = False
        worst_log = max(power_gate_values.get(wkey, [0.0])) if power_gate_values.get(wkey) else None
        results["candidates"][wkey]["eligible"] = bool(all_pass)
        results["candidates"][wkey]["n_gating_fixtures"] = n_gating
        results["candidates"][wkey]["worst_abs_log_power_ratio"] = worst_log
        results["candidates"][wkey]["edge_loss_trs_total"] = int(K[0] + K[1])
        results["candidates"][wkey]["elapsed_s"] = round(time.time() - t0, 2)
    eligible = [(k, v) for k, v in results["candidates"].items() if v["eligible"]]
    eligible.sort(key=lambda kv: (kv[1]["worst_abs_log_power_ratio"], kv[1]["edge_loss_trs_total"], kv[1]["window"]))
    results["selection"] = {
        "selection_rule": cfg["qualification_criteria"]["selection_rule"],
        "eligible_candidates": [k for k, v in eligible],
        "selected_candidate": eligible[0][0] if eligible else None,
        "ranked_eligible": [{"candidate": k, "worst_abs_log_power_ratio": v["worst_abs_log_power_ratio"],
                             "edge_loss_trs_total": v["edge_loss_trs_total"]} for k, v in eligible],
    }
    (HERE / "P7A2R_DEVELOPMENT_RESULTS.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    compact = {
        "selection": results["selection"],
        "candidates": {k: {"eligible": v["eligible"], "worst_abs_log_power_ratio": v["worst_abs_log_power_ratio"],
                           "failed": {fid: e["failed_gates"] for fid, e in v["fixtures"].items() if e["failed_gates"]}}
                       for k, v in results["candidates"].items()},
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
