#!/usr/bin/env python3
"""P7-A2-R Task 4 fresh held-out qualification (single pre-registered run).

Verifies the frozen manifest hashes BEFORE generating/evaluating held-out
fixtures. No tuning, seed replacement, threshold change or fixture edit.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import hashlib, json, math, sys, time
from pathlib import Path
import numpy as np
from scipy import signal as sps
from mne.preprocessing._fmri_gradient import GradientRemover

from p7a2r_preprocessing import analytical_aas_response
from p7a2r_fixtures import generate_gradient_neural_fixture, generate_combined_bcg_fixture
from p7a2r_qualify_lib import evaluate_gradient_neural_fixture, evaluate_combined_fixture

HERE = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verify_freeze():
    fp = HERE / "P7A2R_FREEZE_MANIFEST.json"
    if not fp.exists():
        raise RuntimeError("freeze manifest missing")
    man = json.loads(fp.read_text(encoding="utf-8"))
    bad = []
    for fn, expected in man["frozen_hashes_sha256"].items():
        p = HERE / fn
        if not p.exists() or sha(p) != expected:
            bad.append({"file": fn, "expected": expected, "actual": sha(p) if p.exists() else None})
    if bad:
        raise RuntimeError(f"freeze manifest hash mismatch: {bad}")
    return man, fp


def fresh_frequency_check(cfg):
    fs = 200.0
    tr = 1.94
    spacing = int(round(tr * fs))
    nvol = 90
    n = nvol * spacing
    t = np.arange(n) / fs
    freqs = [3.37, 8.73, 10.0, 13.42, 28.6]
    out = {"freqs_hz": freqs, "fs_hz": fs, "n_volumes": nvol, "windows": {}}
    for win in [tuple(cfg["selected_candidate"]["window"]),
                tuple(cfg["selected_candidate"]["historical_comparator_window"])]:
        Kb, Ka = int(win[0]), int(win[1])
        pts = {}
        for f in freqs:
            x = np.cos(2.0 * np.pi * f * t)
            trig = np.arange(nvol, dtype=np.int64) * spacing
            y = GradientRemover(x[None, :], trig, window=(Kb, Ka), tr_tol=1).corrected[0]
            st = int(trig[Kb]); en = int(trig[nvol - Ka])
            tt = np.arange(en - st) / fs + st / fs
            A = np.column_stack([np.cos(2 * np.pi * f * tt), np.sin(2 * np.pi * f * tt)])
            coef = np.linalg.lstsq(A, y[st:en], rcond=None)[0]
            emp = float(np.hypot(coef[0], coef[1]))
            ana = float(analytical_aas_response([f], tr, Kb, Ka)[0])
            pts[str(f)] = {"empirical": emp, "analytical": ana,
                           "abs_diff": abs(emp - ana)}
        out["windows"][f"{Kb}_{Ka}"] = {
            "points": pts,
            "max_abs_diff": max(v["abs_diff"] for v in pts.values()),
            "pass_tolerance_0p015": max(v["abs_diff"] for v in pts.values()) <= 0.015,
        }
    out["passed"] = all(v["pass_tolerance_0p015"] for v in out["windows"].values())
    return out


def main():
    t_start = time.time()
    man, fp = verify_freeze()
    cfg = json.loads((HERE / "P7A2R_FROZEN_CONFIG_V2.json").read_text(encoding="utf-8"))
    if cfg["status"] != "FROZEN_BEFORE_FRESH_HELDOUT":
        raise RuntimeError("config not frozen")
    dev_seeds = {int(x) for x in cfg["independence"]["dev_seeds"]}
    held_seeds = {int(x) for x in cfg["independence"]["heldout_seeds"]}
    p7_seeds = {int(x) for x in cfg["independence"]["p7a2p_gradient_seeds"]}
    if (dev_seeds & held_seeds) or (held_seeds & p7_seeds):
        raise RuntimeError("seed overlap between splits/historical fixtures")
    if sorted(held_seeds) != sorted(int(s["seed"]) for s in cfg["heldout_fixtures"]):
        raise RuntimeError("heldout seed inventory mismatch")

    primary_win = tuple(cfg["selected_candidate"]["window"])
    hist_win = tuple(cfg["selected_candidate"]["historical_comparator_window"])
    required19 = cfg["contract"]["required19"]
    freq_check = fresh_frequency_check(cfg)

    results = {
        "schema": "p7a2r-heldout-qualification-results-v1",
        "stage": "P7-A2-R",
        "freeze_manifest_sha256": sha(fp),
        "frozen_config_sha256": sha(HERE / "P7A2R_FROZEN_CONFIG_V2.json"),
        "mne_version": __import__("mne").__version__,
        "primary_candidate": {"name": cfg["selected_candidate"]["name"], "window": list(primary_win), "fixtures": {}},
        "historical_comparator": {"name": "AAS_window_4_4_historical", "window": list(hist_win), "fixtures": {}},
        "fresh_frequency_response_check": freq_check,
    }
    all_primary_pass = True
    all_primary_gating = []
    all_comparator_pass = True
    for spec in cfg["heldout_fixtures"]:
        fid = spec["id"]
        if spec["type"] == "gradient_neural":
            fx = generate_gradient_neural_fixture(spec, required19)
            res_p = evaluate_gradient_neural_fixture(
                fx, primary_win, cfg,
                check_linearity=bool(fid == "held_grad_alpha10p5")
            )
            res_h = evaluate_gradient_neural_fixture(fx, hist_win, cfg, check_linearity=False)
        else:
            fx = generate_combined_bcg_fixture(spec, required19)
            res_p = evaluate_combined_fixture(fx, primary_win, cfg)
            res_h = evaluate_combined_fixture(fx, hist_win, cfg)

        def compact(r):
            failed = [k for k, v in r.get("gates", {}).items() if not v["passed"]]
            return {
                "metadata": {"seed": spec["seed"], "gate_mode": spec["gate_mode"], "type": spec["type"]},
                "pass": r.get("pass"), "gates": r.get("gates", {}),
                "failed_gates": failed,
                "full_result": r,
            }
        cp = compact(res_p); ch = compact(res_h)
        results["primary_candidate"]["fixtures"][fid] = cp
        results["historical_comparator"]["fixtures"][fid] = ch
        if spec["gate_mode"] != "report_only":
            all_primary_gating.append({"fixture": fid, "gate_mode": spec["gate_mode"],
                                       "pass": bool(res_p.get("pass")),
                                       "failed_gates": cp["failed_gates"]})
            if not res_p.get("pass"):
                all_primary_pass = False
            if not res_h.get("pass"):
                all_comparator_pass = False
        del fx

    results["summary"] = {
        "primary_all_gating_fixtures_pass": bool(all_primary_pass and len(all_primary_gating) > 0),
        "primary_gating_fixture_results": all_primary_gating,
        "historical_comparator_all_gating_fixtures_pass": bool(all_comparator_pass),
        "fresh_frequency_response_check_pass": bool(freq_check["passed"]),
        "overall_heldout_qualification_pass": bool(all_primary_pass and freq_check["passed"]),
        "elapsed_s": round(time.time() - t_start, 2),
    }
    (HERE / "P7A2R_HELDOUT_QUALIFICATION_RESULTS.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({
        "overall_heldout_qualification_pass": results["summary"]["overall_heldout_qualification_pass"],
        "primary_all_gating_fixtures_pass": results["summary"]["primary_all_gating_fixtures_pass"],
        "historical_comparator_all_gating_fixtures_pass": results["summary"]["historical_comparator_all_gating_fixtures_pass"],
        "fresh_frequency_response_check_pass": results["summary"]["fresh_frequency_response_check_pass"],
        "primary_failed": {x["fixture"]: x["failed_gates"] for x in all_primary_gating if x["failed_gates"]},
        "primary_report_only": {fid: {"failed_gates": v["failed_gates"],
                                      "gradient_temporal_residual_rms_ratio": v["full_result"].get("gradient", {}).get("temporal_residual_rms_ratio"),
                                      "alpha_nb": v["full_result"].get("neural_transfer", {}).get("source_metrics", {}).get("alpha", {}).get("narrowband_power_ratio")}
                                for fid, v in results["primary_candidate"]["fixtures"].items()
                                if v["metadata"]["gate_mode"] == "report_only"},
        "fresh_freq": {k: round(v["max_abs_diff"], 5) for k, v in freq_check["windows"].items()},
    }, indent=2))
    sys.exit(0 if results["summary"]["overall_heldout_qualification_pass"] else 1)


if __name__ == "__main__":
    main()
