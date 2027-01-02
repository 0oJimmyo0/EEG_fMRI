#!/usr/bin/env python3
"""Merge GRU + TCN PB-NEURO-3A results into public aggregate JSON and CSV tables."""
from __future__ import annotations

import csv
import json
from pathlib import Path

_HERE = Path(__file__).resolve().parent
PRIV = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbneuro3a")
PUB = _HERE


def _wcsv(path: Path, rows: list[dict]):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    fams = {fam: json.loads((PRIV / "results" / f"{fam}_results.json").read_text()) for fam in ("GRU", "TCN")}
    merged = {
        "schema": "pbneuro3a-results-v1",
        "head_level_crossfit_only_disclosure": (
            "Frozen upstream CMJ-0B encoders saw source_train participants during historical training; "
            "validation informed historical checkpoint selection. Cross-fitting is head-level only."
        ),
        "families": fams,
    }
    (PUB / "PB_NEURO3A_RESULTS.json").write_text(json.dumps(merged, indent=2))

    hr_rows, comp_rows, contr_rows, sw_rows, rc_rows = [], [], [], [], []
    for fam, fd in fams.items():
        for sp, sd in fd["headroom"].items():
            for pair, d in sd.items():
                hr_rows.append({"family": fam, "split": sp, "pair": pair, **d})
        for arm, ad in fd["arms"].items():
            for mk, s in ad["metrics"].items():
                comp_rows.append({
                    "family": fam, "arm": arm, "metric": mk,
                    "point": s["point"], "ci_low": s.get("ci_low"), "ci_high": s.get("ci_high"),
                    "pos": s.get("positive_participants"), "neg": s.get("negative_participants"), "tie": s.get("tie_participants"),
                    "seed_min": s.get("seed_min"), "seed_max": s.get("seed_max"),
                    "ckpt_min": s.get("checkpoint_min"), "ckpt_max": s.get("checkpoint_max"),
                })
        for ckey, cdict in fd["contrasts"].items():
            for mk, s in cdict.items():
                contr_rows.append({
                    "family": fam, "contrast": ckey, "metric": mk,
                    "delta": s["delta"], "ci_low": s["ci_low"], "ci_high": s["ci_high"],
                    "p_two_sided": s["p_two_sided_bootstrap"], "p_holm_4_key": s.get("p_holm_4_key"),
                    "pos": s["positive_participants"], "neg": s["negative_participants"], "tie": s["tie_participants"],
                })
        for arm, sd in fd["switch_diagnostics"].items():
            for sp, d in sd.items():
                sw_rows.append({"family": fam, "arm": arm, "scope": sp, **d})
        for arm, rd in fd["risk_coverage_curves"].items():
            for _, d in rd.items():
                rc_rows.append({"family": fam, "arm": arm, **d})

    _wcsv(PUB / "PB_NEURO3A_HEADROOM_TABLE.csv", hr_rows)
    _wcsv(PUB / "PB_NEURO3A_COMPARISON_TABLE.csv", comp_rows)
    _wcsv(PUB / "PB_NEURO3A_CONTRASTS_TABLE.csv", contr_rows)
    _wcsv(PUB / "PB_NEURO3A_SWITCH_TABLE.csv", sw_rows)
    _wcsv(PUB / "PB_NEURO3A_RISK_COVERAGE_TABLE.csv", rc_rows)
    print(json.dumps({
        "status": "MERGE_3A_COMPLETE",
        "hr": len(hr_rows), "comp": len(comp_rows), "contr": len(contr_rows),
        "sw": len(sw_rows), "rc": len(rc_rows),
    }, indent=2))


if __name__ == "__main__":
    main()
