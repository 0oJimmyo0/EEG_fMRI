#!/usr/bin/env python3
"""ICME-R11G Task 3a: Independent audit of the 6 R11F ds003768 run-2 aliases.

Uses SSP2+ICA ONLY (OBS3+ICA remains disqualified from R11F synthetic neural
retention failure). Distinguishes signal-integrity failures from support-only
failures and evaluates B180/B270/B360 eligibility. All passing aliases among
these 6 are strictly dev/training-only (never untouched evaluation).
"""
from __future__ import annotations

import json
import pathlib
import sys
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from r11g_common import PRIV_R11F, longest_true_span, support_budget_flags, utc  # noqa: E402


def main():
    order = json.loads((PRIV_R11F / "outputs/r11f_order_private.json").read_text())
    aliases = list(order["stage_aliases"]["task2_screen"])
    rows = []
    for a in aliases:
        eeg_m = json.loads((PRIV_R11F / "outputs/eeg" / a / "ssp2/metrics_private.json").read_text())
        sp_m = json.loads((PRIV_R11F / "outputs/spatial" / a / "spatial_metrics_private.json").read_text())
        # Independently replay longest contiguous valid span from saved valid_mask_ssp2_private.npy
        vm = np.load(PRIV_R11F / "analysis_ready" / a / "valid_mask_ssp2_private.npy")
        re_longest, re_span, re_total = longest_true_span(vm)
        rep_longest = int(eeg_m["support"]["longest_contiguous_valid_frames"])
        assert re_longest == rep_longest, f"support replay mismatch {a}: {re_longest} != {rep_longest}"
        assert re_total == int(eeg_m["support"]["valid_frames_total"]), f"valid total mismatch {a}"

        gates = eeg_m["gates"]
        sig_gates = ["sync", "timing_resample", "qrs", "gradient", "bcg", "channel_neural", "lowpass"]
        sig_fail = [g for g in sig_gates if not bool(gates.get(g, False))]
        sig_pass = len(sig_fail) == 0
        spatial_pass = bool(sp_m.get("spatial_core_pass", False))
        # Verify analysis-ready target/nuisance arrays are finite and right shape
        tr = np.load(PRIV_R11F / "analysis_ready" / a / "difumo64_targets_resid_private.npy")
        nm = np.load(PRIV_R11F / "analysis_ready" / a / "nuisance_matrix_private.npy")
        cache_ok = bool(tr.shape == (265, 64) and np.isfinite(tr).all() and nm.shape == (265, 27) and np.isfinite(nm).all())

        bflags = support_budget_flags(re_longest)
        elig = {
            "B180": bool(sig_pass and spatial_pass and cache_ok and bflags["B180"]["N3_60"]),
            "B270": bool(sig_pass and spatial_pass and cache_ok and bflags["B270"]["N3_90"]),
            "B360": bool(sig_pass and spatial_pass and cache_ok and bflags["B360"]["N3_120"]),
        }
        if not sig_pass:
            cat = "SIGNAL_INTEGRITY_FAILURE_EXCLUDED"
        elif not (spatial_pass and cache_ok):
            cat = "SPATIAL_OR_CACHE_FAILURE_EXCLUDED"
        elif not bflags["B180"]["N3_60"]:
            cat = "SUPPORT_ONLY_BELOW_B180"
        elif not bflags["B270"]["N3_90"]:
            cat = "SUPPORT_ONLY_PASS_B180"
        elif not bflags["B360"]["N3_120"]:
            cat = "SUPPORT_ONLY_PASS_B180_B270"
        else:
            cat = "PASS_B180_B270_B360"

        rows.append({
            "alias": a,
            "exposure_status": "r11f_screen_exposed_dev_training_only_if_qualified",
            "evaluation_eligible": False,
            "eeg_arm": "ssp2",
            "signal_integrity_pass": sig_pass,
            "signal_integrity_failures": sig_fail,
            "spatial_core_pass": spatial_pass,
            "cache_integrity_ok": cache_ok,
            "longest_contiguous_valid_frames": re_longest,
            "longest_span_inclusive": re_span,
            "valid_frames_total": re_total,
            "bcg_ratio": eeg_m["bcg"].get("matched_domain_template_residual_ratio"),
            "bcg_inps": eeg_m["bcg"].get("inps_harmonic_power_ratio"),
            "gradient_ratio": eeg_m["gradient"].get("template_residual_ratio"),
            "bad_channels_std19": eeg_m["channel_qc_standard19"].get("bad_channels"),
            "support_flags": bflags,
            "eligible_by_budget": elig,
            "classification": cat,
        })

    summary = {
        "schema": "icme-r11g-ds003768-r11f6-audit-v1",
        "created_utc": utc(),
        "eeg_arm": "ssp2",
        "obs3_ica_status": "DISQUALIFIED_SYNTHETIC_NEURAL_RETENTION_PRESERVED",
        "total_audited": len(rows),
        "signal_integrity_pass_count": sum(1 for r in rows if r["signal_integrity_pass"]),
        "signal_integrity_fail_count": sum(1 for r in rows if not r["signal_integrity_pass"]),
        "spatial_core_pass_count": sum(1 for r in rows if r["spatial_core_pass"]),
        "eligible_dev_only_counts": {
            b: sum(1 for r in rows if r["eligible_by_budget"][b]) for b in ("B180", "B270", "B360")
        },
        "eligible_dev_only_aliases": {
            b: [r["alias"] for r in rows if r["eligible_by_budget"][b]] for b in ("B180", "B270", "B360")
        },
        "excluded_signal_integrity_aliases": [r["alias"] for r in rows if not r["signal_integrity_pass"]],
        "rows": rows,
    }
    (HERE / "R11G_DS003768_R11F6_AUDIT.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({
        "total": summary["total_audited"],
        "sig_pass": summary["signal_integrity_pass_count"],
        "sig_fail": summary["signal_integrity_fail_count"],
        "spatial_pass": summary["spatial_core_pass_count"],
        "dev_eligible_counts": summary["eligible_dev_only_counts"],
        "excluded_sig": summary["excluded_signal_integrity_aliases"],
    }, indent=2))


if __name__ == "__main__":
    main()
