#!/usr/bin/env python3
"""ICME-R13A Task 1: Audit R11G cross-budget role switches and lock R13A roles.

Preserves original R11G manifests byte-identically (SHA-256 recorded).
Freezes additive R13A primary roles:
  - ds003768 B270: 10 train (incl 4 R11F dev) + 12 untouched eval;
                   B180 sensitivity uses the EXACT SAME 10 / 12 roles.
  - ds002725 B360: 6 train (incl Pilot A) + 5 untouched eval;
                   B180 (and B270) sensitivity uses the EXACT SAME 6 / 5 roles.
Zero fMRI target access.
"""
from __future__ import annotations

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from r13a_common import (  # noqa: E402
    PRIV, PRIV_R11B, PRIV_R11F, PRIV_R11G,
    centered_window_from_span, load_cfg, load_eeg_only_ds002725,
    load_eeg_only_ds003768, longest_true_span, sha256_file, utc, write_json,
)


def audit_r11g_switches(m: dict) -> dict:
    bb = m["by_budget"]
    out = {}
    for b1, b2 in (("B360", "B270"), ("B270", "B180"), ("B360", "B180")):
        tr1, ev1 = set(bb[b1]["train_core_ids"]), set(bb[b1]["untouched_eval_ids"])
        tr2, ev2 = set(bb[b2]["train_core_ids"]), set(bb[b2]["untouched_eval_ids"])
        out[f"{b1}_vs_{b2}"] = {
            "train_to_eval_switches": len(tr1 & ev2),
            "eval_to_train_switches": len(ev1 & tr2),
            "common_train": len(tr1 & tr2),
            "common_eval": len(ev1 & ev2),
            "newly_eligible_in_smaller_budget": len((tr2 | ev2) - (tr1 | ev1)),
            "newly_eligible_to_train": len(tr2 - (tr1 | ev1)),
            "newly_eligible_to_eval": len(ev2 - (tr1 | ev1)),
        }
    return out


def verify_support_windows(loader, pids, alias_by_pid, dev_set, primary_len, sens_len, history=3200):
    supports_primary = {}
    supports_sens = {}
    spans = {}
    longest_by_pid = {}
    for pid in sorted(pids):
        alias = alias_by_pid[pid]
        d = loader(alias, pid in dev_set)
        lg, span, _ = longest_true_span(d["valid_mask"])
        if span is None or lg < primary_len:
            raise RuntimeError(f"participant {alias} longest {lg} < primary {primary_len}")
        p_idx = centered_window_from_span(span, primary_len)
        # Sensitivity window strictly nested centered inside the primary window!
        p_span = (p_idx[0], p_idx[-1])
        s_idx = centered_window_from_span(p_span, sens_len)
        assert set(s_idx) <= set(p_idx), "sensitivity window not nested in primary"
        # Check EEG history bounds & contiguity
        ends_p = d["triggers200"][p_idx]
        if int(ends_p.min()) < history or int(ends_p.max()) + 1 > d["eeg"].shape[1]:
            raise RuntimeError(f"history bounds violated for {alias}")
        if not all(d["valid_mask"][i] for i in p_idx):
            raise RuntimeError(f"primary support includes invalid frame for {alias}")
        supports_primary[pid] = p_idx
        supports_sens[pid] = s_idx
        spans[pid] = [int(span[0]), int(span[1])]
        longest_by_pid[pid] = int(lg)
    return supports_primary, supports_sens, spans, longest_by_pid


def main():
    cfg = load_cfg()
    r11g_m25_p = PRIV_R11G / "manifests/ds002725_roles_and_eligibility_private.json"
    r11g_m68_p = PRIV_R11G / "manifests/ds003768_roles_and_eligibility_private.json"
    m25_sha = sha256_file(r11g_m25_p)
    m68_sha = sha256_file(r11g_m68_p)
    m25 = json.loads(r11g_m25_p.read_text())
    m68 = json.loads(r11g_m68_p.read_text())
    order_25 = json.loads((PRIV_R11B / "outputs/r11c_order_private.json").read_text())
    order_68 = json.loads((PRIV_R11F / "outputs/r11f_order_private.json").read_text())

    # Audit cross-budget switches in original R11G manifests
    sw68 = audit_r11g_switches(m68)
    sw25 = audit_r11g_switches(m25)

    # ---------- ds003768 primary lock from R11G B270 ----------
    b270 = m68["by_budget"]["B270"]
    tr68 = sorted(b270["train_core_ids"])
    ev68 = sorted(b270["untouched_eval_ids"])
    r11f6_map = {a: order_68["alias_to_participant"][a] for a in m68["r11f_6_dev_only_exposed"]}
    dev68 = {r11f6_map[a] for a in ("ds003768_run2_02", "ds003768_run2_04", "ds003768_run2_05", "ds003768_run2_06")}
    excl68 = set(m68["excluded_prior_p7a1a_pilots"]) | {r11f6_map["ds003768_run2_01"], r11f6_map["ds003768_run2_03"]}
    assert len(tr68) == 10 and len(ev68) == 12
    assert dev68 <= set(tr68) and not (dev68 & set(ev68))
    assert not ((set(tr68) | set(ev68)) & excl68)
    assert not (set(tr68) & set(ev68))

    alias68_by_pid = {v: k for k, v in order_68["alias_to_participant"].items()}
    sup68_270, sup68_180, span68, lg68 = verify_support_windows(
        load_eeg_only_ds003768, tr68 + ev68, alias68_by_pid, dev68, primary_len=90, sens_len=60
    )
    b360_tr_in_primary = sum(1 for p in tr68 if lg68[p] >= 120)
    b360_ev_in_primary = sum(1 for p in ev68 if lg68[p] >= 120)

    # ---------- ds002725 primary lock from R11G B360 ----------
    b360 = m25["by_budget"]["B360"]
    tr25 = sorted(b360["train_core_ids"])
    ev25 = sorted(b360["untouched_eval_ids"])
    pilot_a = m25["pilot_A_dev_only"]
    dev25 = {pilot_a}
    excl25 = {m25["excluded_permanent"]["pilot_B"], m25["excluded_permanent"]["screen_01"]}
    assert len(tr25) == 6 and len(ev25) == 5
    assert pilot_a in tr25 and pilot_a not in ev25
    assert not ((set(tr25) | set(ev25)) & excl25)
    assert not (set(tr25) & set(ev25))

    alias25_by_pid = {pilot_a: "ds002725_pilot_A", **{v: k for k, v in order_25["participant_by_public_alias"].items()}}
    sup25_360, sup25_180, span25, lg25 = verify_support_windows(
        load_eeg_only_ds002725, tr25 + ev25, alias25_by_pid, dev25, primary_len=120, sens_len=60
    )

    priv_roles = {
        "schema": "icme-r13a-locked-roles-private-v1",
        "created_utc": utc(),
        "original_r11g_manifest_sha256_preserved": {"ds002725": m25_sha, "ds003768": m68_sha},
        "ds003768": {
            "primary_budget": "B270",
            "sensitivity_budget": "B180",
            "same_roles_across_primary_and_sensitivity": True,
            "train_core_ids": tr68,
            "dev_only_ids": sorted(dev68),
            "untouched_eval_ids": ev68,
            "excluded_ids": sorted(excl68),
            "alias_by_pid": {p: alias68_by_pid[p] for p in tr68 + ev68},
            "longest_valid_frames": lg68,
            "longest_spans_inclusive": span68,
            "support_indices_B270": sup68_270,
            "support_indices_B180": sup68_180,
            "b360_coverage_within_locked_roles": {"train_b360": b360_tr_in_primary, "eval_b360": b360_ev_in_primary},
        },
        "ds002725": {
            "primary_budget": "B360",
            "sensitivity_budget": "B180",
            "same_roles_across_primary_and_sensitivity": True,
            "train_core_ids": tr25,
            "dev_only_ids": sorted(dev25),
            "untouched_eval_ids": ev25,
            "excluded_ids": sorted(excl25),
            "alias_by_pid": {p: alias25_by_pid[p] for p in tr25 + ev25},
            "longest_valid_frames": lg25,
            "longest_spans_inclusive": span25,
            "support_indices_B360": sup25_360,
            "support_indices_B180": sup25_180,
        },
    }
    write_json(PRIV / "manifests/r13a_roles_private.json", priv_roles, private=True)

    pub = {
        "schema": "icme-r13a-task1-role-audit-and-lock-v1",
        "created_utc": utc(),
        "r11g_manifests_preserved_unchanged": True,
        "r11g_cross_budget_role_switches_audited": {"ds003768": sw68, "ds002725": sw25},
        "r13a_locked_roles": {
            "ds003768": {
                "primary_budget": "B270", "sensitivity_budget": "B180",
                "train_core_n": 10, "dev_only_in_train_n": 4, "untouched_eval_n": 12,
                "same_roles_B270_B180": True, "all_22_verified_B270_and_B180_eeg_support": True,
                "b360_coverage_within_locked_roles": {"train_b360": b360_tr_in_primary, "eval_b360": b360_ev_in_primary},
                "train_core_aliases": [alias68_by_pid[p] for p in tr68],
                "untouched_eval_aliases": [alias68_by_pid[p] for p in ev68],
                "longest_valid_min_median_max": [min(lg68.values()), sorted(lg68.values())[len(lg68)//2], max(lg68.values())],
                "zero_role_crossing": True, "zero_target_access": True,
            },
            "ds002725": {
                "primary_budget": "B360", "sensitivity_budget": "B180",
                "train_core_n": 6, "dev_only_in_train_n": 1, "untouched_eval_n": 5,
                "same_roles_B360_B180": True, "all_11_verified_B360_B270_B180_eeg_support": True,
                "train_core_aliases": [alias25_by_pid[p] for p in tr25],
                "untouched_eval_aliases": [alias25_by_pid[p] for p in ev25],
                "longest_valid_min_median_max": [min(lg25.values()), sorted(lg25.values())[len(lg25)//2], max(lg25.values())],
                "zero_role_crossing": True, "zero_target_access": True,
            },
        },
    }
    write_json(HERE / "R13A_TASK1_ROLE_AUDIT_AND_LOCK.json", pub)
    print(json.dumps(pub["r13a_locked_roles"], indent=2))


if __name__ == "__main__":
    main()
