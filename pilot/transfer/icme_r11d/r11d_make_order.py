#!/usr/bin/env python3
"""Create private deterministic R11D pilot/evaluation order from Task1 full-derivative pool.
Writes an aggregate public-safe role summary and a private alias map."""
from __future__ import annotations
import hashlib, json, pathlib
from r11d_common import HERE, PRIV, utc

def h(prefix, pid):
    return hashlib.sha256((prefix + pid).encode("utf-8")).hexdigest()

def main():
    cfg = json.loads((HERE / "R11D_FROZEN_CONFIG.json").read_text())
    audit = json.loads((PRIV / "audit/R11D_TASK1_XP2_AUDIT_PRIVATE.json").read_text())
    pool = sorted([r["participant_id"] for r in audit["participants"]
                   if r["mipre_class"] == "full_derivative_320s_8block"])
    if len(pool) != 14:
        raise SystemExit(f"expected 14 full-derivative participants, got {len(pool)}")
    pprefix = cfg["participant_pool_and_roles"]["pilot_selection_key_prefix"]
    ep = "icme-r11d-eval-order|20261223|"
    porder = sorted(pool, key=lambda pid: h(pprefix, pid))
    pilots = porder[:2]
    rest = sorted([pid for pid in pool if pid not in set(pilots)], key=lambda pid: h(ep, pid))
    if len(rest) != 12:
        raise SystemExit("expected 12 non-pilot evaluation candidates")
    alias_by_pid = {}
    pid_by_alias = {}
    for alias, pid in zip(["ds002338_pilot_A", "ds002338_pilot_B"], pilots):
        alias_by_pid[pid] = alias; pid_by_alias[alias] = pid
    eval_aliases = []
    for i, pid in enumerate(rest, 1):
        alias = f"ds002338_eval_{i:02d}"
        alias_by_pid[pid] = alias; pid_by_alias[alias] = pid
        eval_aliases.append(alias)
    out = {
        "schema": "icme-r11d-order-private-v1", "created_utc": utc(),
        "pool_n": len(pool), "pool": pool,
        "pilot_key_prefix": pprefix, "eval_order_key_prefix": ep,
        "pilot_aliases": ["ds002338_pilot_A", "ds002338_pilot_B"],
        "pilot_participants_in_alias_order": pilots,
        "eval_aliases": eval_aliases,
        "participant_by_alias": pid_by_alias,
        "alias_by_participant": alias_by_pid,
        "pilot_scoring": {pid: h(pprefix, pid) for pid in pilots},
        "eval_order_scoring": {alias_by_pid[pid]: h(ep, pid) for pid in rest},
    }
    ppath = PRIV / "outputs/r11d_order_private.json"
    ppath.parent.mkdir(parents=True, exist_ok=True)
    ppath.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    pub = {
        "schema": "icme-r11d-role-freeze-summary-v1", "created_utc": utc(),
        "pool_n": 14, "pilot_count": 2, "nonpilot_evaluation_count": 12,
        "pilot_alias_rule": "SHA256('icme-r11d-pilot|20261223|' + participant_id) ascending, first two -> ds002338_pilot_A/B",
        "eval_alias_rule": "remaining 12 sorted by SHA256('icme-r11d-eval-order|20261223|' + participant_id) ascending -> ds002338_eval_01..12",
        "private_map_created": True, "participant_identifiers_in_public": False,
        "roles": "pilots training-only never evaluation; all 12 non-pilots untouched evaluation if all 14 pass; future per-fold 10-person training cores from other 13 eligible by SHA256('icme-r11d-train-core|20261223|' + participant_id)",
    }
    (HERE / "R11D_ROLE_FREEZE_SUMMARY.json").write_text(json.dumps(pub, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"pool_n": len(pool), "pilot_aliases": out["pilot_aliases"], "eval_aliases_n": len(eval_aliases)}, indent=2))

if __name__ == "__main__":
    main()
