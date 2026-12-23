#!/usr/bin/env python3
"""ICME-R11G Task 4: Aggregate eligibility, assign frozen roles, prepare summary.

Reads verified EEG & spatial records for ds002725 (Pilot A dev-only + screen_02..19)
and ds003768 (R11F 6 audited dev-only + run2_07..30 SSP2+ICA only).
Computes per-budget (B360, B270, B180) qualification tiers, sampling designs,
deterministic exposure-safe roles (private manifests with participant IDs; public
reports with aliases/counts only), and failure breakdowns.
Never fits predictive models, extracts features, or accesses outcomes.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from r11g_common import BUDGETS, PRIV, PRIV_R11B, PRIV_R11F, check_freeze, evaluate_tier_and_roles, load_cfg, utc  # noqa: E402


def wilson_95(k: int, n: int) -> dict | None:
    if n <= 0:
        return None
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return {"k": k, "n": n, "p": round(p, 4), "ci_low": round(max(0.0, center - half), 4), "ci_high": round(min(1.0, center + half), 4)}


def choose_primary_budget(by_budget: dict) -> str:
    tier_rank = {"A": 4, "B": 3, "C": 2, "D": 1, "NONE": 0}
    order_pref = {"B360": 3, "B270": 2, "B180": 1}
    return max(BUDGETS, key=lambda b: (tier_rank[by_budget[b]["tier"]], order_pref[b]))


def main():
    cfg = load_cfg()
    check_freeze()

    # ---------- ds002725 ----------
    order_25 = json.loads((PRIV_R11B / "outputs/r11c_order_private.json").read_text())
    pilot_a_id = order_25["pilot_A_retained_training_only"]
    pa_sp = json.loads((PRIV_R11B / "outputs/spatial/ds002725_pilot_A/spatial_metrics_private.json").read_text())
    pa_longest = int(pa_sp["support_qc"]["primary"]["longest_contiguous_valid_frames"])
    assert pa_sp["all_pass"] and pa_longest >= 120, "Pilot A cache unexpected"

    ds25_rows = []
    ds25_dev_by_b = {b: [pilot_a_id] for b in BUDGETS}
    ds25_evc_by_b = {b: [] for b in BUDGETS}
    ds25_alias_by_id = {pilot_a_id: "ds002725_pilot_A"}
    ds25_fail_counts: dict[str, int] = {}
    ds25_eeg_qual = {b: 1 for b in BUDGETS}  # Pilot A
    ds25_sp_qual = {b: 1 for b in BUDGETS}   # Pilot A
    ds25_screened = 0

    for alias in cfg["datasets"]["ds002725"]["unattempted_aliases"]:
        ep = HERE / "results/ds002725" / f"EEG_{alias}.json"
        if not ep.exists():
            continue
        ds25_screened += 1
        ej = json.loads(ep.read_text())
        sp_p = HERE / "results/ds002725" / f"SPATIAL_{alias}.json"
        sj = json.loads(sp_p.read_text()) if sp_p.exists() else None
        pid = order_25["participant_by_public_alias"][alias]
        ds25_alias_by_id[pid] = alias
        sig_ok = bool(ej["signal_integrity_pass"])
        longest = int(ej["support"]["longest_contiguous_valid_frames"])
        sp_core = bool(sj["spatial_core_pass"]) if sj else False
        row = {
            "alias": alias, "signal_integrity_pass": sig_ok,
            "signal_integrity_failures": ej.get("signal_integrity_failures", []),
            "failure_class": ej.get("failure_class"),
            "longest_contiguous_valid_frames": longest,
            "spatial_acquired": sj is not None,
            "spatial_core_pass": sp_core if sj else None,
            "bcg_ratio": ej.get("bcg", {}).get("matched_domain_template_residual_ratio"),
            "bcg_inps": ej.get("bcg", {}).get("inps_harmonic_power_ratio"),
            "gradient_ratio": ej.get("gradient_ratio"),
            "bad_channels": ej.get("channel_qc", {}).get("bad_channels"),
            "eligible_by_budget": {},
        }
        if not sig_ok:
            key = "sig_fail:" + ",".join(sorted(ej.get("signal_integrity_failures", ["unknown"])))
            ds25_fail_counts[key] = ds25_fail_counts.get(key, 0) + 1
        elif sj is not None and not sp_core:
            ds25_fail_counts["spatial_core_fail"] = ds25_fail_counts.get("spatial_core_fail", 0) + 1
        elif longest < 60:
            ds25_fail_counts["support_only_below_B180"] = ds25_fail_counts.get("support_only_below_B180", 0) + 1
        for b, thr in [("B360", 120), ("B270", 90), ("B180", 60)]:
            eeg_ok_b = sig_ok and (longest >= thr)
            sp_ok_b = eeg_ok_b and sp_core
            if eeg_ok_b:
                ds25_eeg_qual[b] += 1
            if sp_ok_b:
                ds25_sp_qual[b] += 1
                ds25_evc_by_b[b].append(pid)
            row["eligible_by_budget"][b] = sp_ok_b
        ds25_rows.append(row)

    ds25_tiers = {}
    priv_roles_25 = {}
    for b in BUDGETS:
        res = evaluate_tier_and_roles(ds25_dev_by_b[b], ds25_evc_by_b[b], "ds002725", b, cfg)
        priv_roles_25[b] = res
        ds25_tiers[b] = {
            "tier": res["tier"], "tier_label": res["tier_label"], "reason": res["reason"],
            "eeg_qualified_total_incl_dev": ds25_eeg_qual[b],
            "spatially_qualified_total_incl_dev": ds25_sp_qual[b],
            "dev_training_only_count": res["k_dev_eligible"],
            "untouched_eval_candidates_count": res["k_eval_candidates_eligible"],
            "sampling_design": res["sampling_design"],
            "train_core_aliases": [ds25_alias_by_id[p] for p in res["train_core_ids"]],
            "untouched_eval_aliases": [ds25_alias_by_id[p] for p in res["untouched_eval_ids"]],
            "screened18_pass_wilson95": wilson_95(len(ds25_evc_by_b[b]), ds25_screened),
        }

    # ---------- ds003768 ----------
    order_68 = json.loads((PRIV_R11F / "outputs/r11f_order_private.json").read_text())
    audit6 = json.loads((HERE / "R11G_DS003768_R11F6_AUDIT.json").read_text())
    ds68_dev_by_b = {b: [order_68["alias_to_participant"][a] for a in audit6["eligible_dev_only_aliases"][b]] for b in BUDGETS}
    ds68_evc_by_b = {b: [] for b in BUDGETS}
    ds68_alias_by_id = {order_68["alias_to_participant"][r["alias"]]: r["alias"] for r in audit6["rows"]}
    ds68_fail_counts: dict[str, int] = {}
    ds68_eeg_qual = {b: len(ds68_dev_by_b[b]) for b in BUDGETS}
    ds68_sp_qual = {b: len(ds68_dev_by_b[b]) for b in BUDGETS}
    ds68_rows = []
    ds68_screened = 0

    for alias in order_68["stage_aliases"]["task3_continuation"]:
        ep = HERE / "results/ds003768" / f"EEG_{alias}.json"
        if not ep.exists():
            continue
        ds68_screened += 1
        ej = json.loads(ep.read_text())
        sp_p = HERE / "results/ds003768" / f"SPATIAL_{alias}.json"
        sj = json.loads(sp_p.read_text()) if sp_p.exists() else None
        pid = order_68["alias_to_participant"][alias]
        ds68_alias_by_id[pid] = alias
        sig_ok = bool(ej["signal_integrity_pass"])
        longest = int(ej["longest_contiguous_valid_frames"])
        sp_core = bool(sj["spatial_core_pass"]) if sj else False
        row = {
            "alias": alias, "signal_integrity_pass": sig_ok,
            "signal_integrity_failures": ej.get("signal_integrity_failures", []),
            "failure_class": ej.get("failure_class"),
            "longest_contiguous_valid_frames": longest,
            "spatial_acquired": sj is not None,
            "spatial_core_pass": sp_core if sj else None,
            "bcg_ratio": ej.get("bcg", {}).get("matched_domain_template_residual_ratio"),
            "bcg_inps": ej.get("bcg", {}).get("inps_harmonic_power_ratio"),
            "bad_channels_std19": ej.get("channel_qc_standard19", {}).get("bad_channels"),
            "eligible_by_budget": {},
        }
        if not sig_ok:
            key = "sig_fail:" + ",".join(sorted(ej.get("signal_integrity_failures", ["unknown"])))
            ds68_fail_counts[key] = ds68_fail_counts.get(key, 0) + 1
        elif sj is not None and not sp_core:
            ds68_fail_counts["spatial_core_fail"] = ds68_fail_counts.get("spatial_core_fail", 0) + 1
        elif longest < 60:
            ds68_fail_counts["support_only_below_B180"] = ds68_fail_counts.get("support_only_below_B180", 0) + 1
        for b, thr in [("B360", 120), ("B270", 90), ("B180", 60)]:
            eeg_ok_b = sig_ok and (longest >= thr)
            sp_ok_b = eeg_ok_b and sp_core
            if eeg_ok_b:
                ds68_eeg_qual[b] += 1
            if sp_ok_b:
                ds68_sp_qual[b] += 1
                ds68_evc_by_b[b].append(pid)
            row["eligible_by_budget"][b] = sp_ok_b
        ds68_rows.append(row)

    ds68_tiers = {}
    priv_roles_68 = {}
    for b in BUDGETS:
        res = evaluate_tier_and_roles(ds68_dev_by_b[b], ds68_evc_by_b[b], "ds003768", b, cfg)
        priv_roles_68[b] = res
        ds68_tiers[b] = {
            "tier": res["tier"], "tier_label": res["tier_label"], "reason": res["reason"],
            "eeg_qualified_total_incl_dev": ds68_eeg_qual[b],
            "spatially_qualified_total_incl_dev": ds68_sp_qual[b],
            "dev_training_only_count": res["k_dev_eligible"],
            "untouched_eval_candidates_count": res["k_eval_candidates_eligible"],
            "sampling_design": res["sampling_design"],
            "train_core_aliases": [ds68_alias_by_id[p] for p in res["train_core_ids"]],
            "untouched_eval_aliases": [ds68_alias_by_id[p] for p in res["untouched_eval_ids"]],
            "screened24_pass_wilson95": wilson_95(len(ds68_evc_by_b[b]), ds68_screened),
            "combined30_pass_wilson95": wilson_95(ds68_sp_qual[b], 6 + ds68_screened),
        }

    # Save PRIVATE manifests (contain participant IDs; strictly outside Git!)
    mdir = PRIV / "manifests"
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "ds002725_roles_and_eligibility_private.json").write_text(json.dumps({
        "schema": "icme-r11g-private-role-manifest-v1", "dataset": "ds002725", "created_utc": utc(),
        "excluded_permanent": {"pilot_B": order_25["pilot_B_permanently_excluded"],
                               "screen_01": order_25["participant_by_public_alias"]["ds002725_screen_01"]},
        "pilot_A_dev_only": pilot_a_id,
        "by_budget": priv_roles_25,
    }, indent=2) + "\n")
    (mdir / "ds003768_roles_and_eligibility_private.json").write_text(json.dumps({
        "schema": "icme-r11g-private-role-manifest-v1", "dataset": "ds003768", "created_utc": utc(),
        "eeg_arm": "ssp2",
        "excluded_prior_p7a1a_pilots": order_68["exposed_prior_pilots_excluded"],
        "r11f_6_dev_only_exposed": order_68["stage_aliases"]["task2_screen"],
        "by_budget": priv_roles_68,
    }, indent=2) + "\n")

    # Save PUBLIC aggregate summary (alias-only, zero participant IDs/private paths)
    summary = {
        "schema": "icme-r11g-cohort-feasibility-summary-v1",
        "created_utc": utc(),
        "ds002725": {
            "task": "classicalMusic",
            "prior_dev_retained": "ds002725_pilot_A (B180/B270/B360 PASS, training-only)",
            "prior_excluded": ["ds002725_pilot_B", "ds002725_screen_01"],
            "new_screened_count": ds25_screened,
            "new_failure_counts": ds25_fail_counts,
            "primary_budget": choose_primary_budget(ds25_tiers),
            "by_budget": ds25_tiers,
            "new_alias_rows": ds25_rows,
        },
        "ds003768": {
            "task": "rest_run-2",
            "eeg_arm": "ssp2",
            "obs3_ica_status": "DISQUALIFIED_SYNTHETIC_NEURAL_RETENTION_PRESERVED",
            "prior_p7a1a_pilots_excluded": 3,
            "r11f_6_audited": {"total": 6, "sig_pass": audit6["signal_integrity_pass_count"],
                               "sig_fail": audit6["signal_integrity_fail_count"],
                               "dev_eligible_counts": audit6["eligible_dev_only_counts"]},
            "new_screened_count": ds68_screened,
            "new_failure_counts": ds68_fail_counts,
            "primary_budget": choose_primary_budget(ds68_tiers),
            "by_budget": ds68_tiers,
            "new_alias_rows": ds68_rows,
        },
    }
    (HERE / "R11G_FEASIBILITY_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({
        "ds002725_primary": summary["ds002725"]["primary_budget"],
        "ds002725_tiers": {b: (ds25_tiers[b]["tier"], ds25_tiers[b]["spatially_qualified_total_incl_dev"], ds25_tiers[b]["untouched_eval_candidates_count"]) for b in BUDGETS},
        "ds003768_primary": summary["ds003768"]["primary_budget"],
        "ds003768_tiers": {b: (ds68_tiers[b]["tier"], ds68_tiers[b]["spatially_qualified_total_incl_dev"], ds68_tiers[b]["untouched_eval_candidates_count"]) for b in BUDGETS},
    }, indent=2))


if __name__ == "__main__":
    main()
