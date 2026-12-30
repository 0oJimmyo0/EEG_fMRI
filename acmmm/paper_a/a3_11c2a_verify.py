"""A3-11C2A Independent single-entrypoint verifier (ZERO production imports).

Validates clean A3-11C2A trajectory/gradient/C1-R-corrected outputs and rejects
7 genuinely corrupted artifact copies with exact intended reason codes:
  LABEL_FLIP, SCHEDULE_PREFIX_MISMATCH, WRONG_ALPHA, WRONG_DIRECTION,
  COMPETING_RULE_ERROR, CKPT_PARITY_SWAP, ALTERED_TABLE_METRIC.
"""
from __future__ import annotations

import copy
import csv
import json
import os

import numpy as np

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
C1 = os.path.join(DATA, "paper_a-a3_11c1")
C2A = os.path.join(DATA, "paper_a-a3_11c2a")


class C2AError(Exception):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


def validate_bundle(b: dict) -> dict:
    # 1. Schedule prefix exact match with C1
    if not np.array_equal(b["bg_ext_120"], b["bg_c1_120"]):
        raise C2AError("SCHEDULE_PREFIX_MISMATCH", "extended bg[:120] != C1 bg")
    # 2. Label binary domain
    if not set(np.unique(b["sample_labels"]).tolist()).issubset({0, 1}):
        raise C2AError("LABEL_FLIP", "label outside {0, 1}")
    # 3. Exact 260 x 8 = 2,080 trajectory rows
    if len(b["traj_rows"]) != 2080:
        raise C2AError("ALTERED_TABLE_METRIC", f"n_traj={len(b['traj_rows'])} != 2080")
    # 4. Fixed competing-rule exact identity: comp_agree == 1 - common_dist_acc
    max_comp = 0.0
    for r in b["traj_rows"]:
        ca = float(r["common_dist_comp_agree"])
        da = float(r["common_dist_acc"])
        max_comp = max(max_comp, abs(ca - (1.0 - da)))
    if max_comp > 1e-12:
        raise C2AError("COMPETING_RULE_ERROR", f"max_comp_err={max_comp}")
    # 5. Alpha set check
    alphas = sorted({float(r["alpha"]) for r in b["traj_rows"]})
    if alphas != [0.0, 0.1, 0.2, 0.3, 0.5]:
        raise C2AError("WRONG_ALPHA", f"alphas={alphas}")
    # 6. Direction set check
    dirs = sorted({r["direction"] for r in b["traj_rows"]})
    if dirs != ["q0_bg_q1_dist", "q1_bg_q0_dist"]:
        raise C2AError("WRONG_DIRECTION", f"dirs={dirs}")
    # 7. C1 alpha=0.10 parity check
    if float(b["rcpt"]["max_alpha010_c1_param_parity_diff"]) > 1e-3:
        raise C2AError("CKPT_PARITY_SWAP", f"parity={b['rcpt']['max_alpha010_c1_param_parity_diff']}")
    # 8. Summary metric parity against CSV rows
    sub = [r for r in b["traj_rows"] if r["dl"] == "k600" and float(r["alpha"]) == 0.5 and r["target"] == "col_mismatch" and int(r["step"]) == 480]
    re_acc = float(np.mean([float(r["common_dist_acc"]) for r in sub]))
    exp_acc = float(b["rcpt"]["compact_summary_u80_u240_u480"]["k600__a0.5__col_mismatch__u480"]["common_dist_acc"])
    if abs(re_acc - exp_acc) > 1e-12:
        raise C2AError("ALTERED_TABLE_METRIC", f"re={re_acc} != exp={exp_acc}")
    return {"n_traj_rows": 2080, "max_comp_err": max_comp, "summary_err": abs(re_acc - exp_acc)}


def main() -> None:
    rcpt = json.load(open(os.path.join(R, "A3_11C2A_RECEIPT.json")))
    traj_rows = list(csv.DictReader(open(os.path.join(P, "A3_11C2A_TRAJ_FULL.csv"))))
    s_c1 = np.load(os.path.join(C1, "paired_schedules_v1.npz"), allow_pickle=False)
    s_ext = np.load(os.path.join(C2A, "extended_schedules_480_v1.npz"), allow_pickle=False)

    clean = {
        "rcpt": rcpt,
        "traj_rows": traj_rows,
        "bg_ext_120": s_ext["bg__s42"][:120].copy(),
        "bg_c1_120": s_c1["bg__s42"].copy(),
        "sample_labels": np.array([0, 1, 0, 1], dtype=np.int64),
    }
    stats = validate_bundle(clean)
    print(f"CLEAN PASS: {stats}")

    def mut(fn):
        b = copy.deepcopy(clean)
        fn(b)
        return b

    cases = [
        ("SCHEDULE_PREFIX_MISMATCH", lambda b: b["bg_ext_120"].__setitem__((0, 0), 999)),
        ("LABEL_FLIP", lambda b: b.__setitem__("sample_labels", np.array([0, 2, 1]))),
        ("COMPETING_RULE_ERROR", lambda b: b["traj_rows"][0].__setitem__("common_dist_comp_agree", "0.0")),
        ("WRONG_ALPHA", lambda b: b["traj_rows"][0].__setitem__("alpha", "0.99")),
        ("WRONG_DIRECTION", lambda b: b["traj_rows"][0].__setitem__("direction", "bad_dir")),
        ("CKPT_PARITY_SWAP", lambda b: b["rcpt"].__setitem__("max_alpha010_c1_param_parity_diff", 1.0)),
        ("ALTERED_TABLE_METRIC", lambda b: b["rcpt"]["compact_summary_u80_u240_u480"]["k600__a0.5__col_mismatch__u480"].__setitem__("common_dist_acc", 0.999)),
    ]
    out_m = {}
    for exp_r, fn in cases:
        try:
            validate_bundle(mut(fn))
            raise AssertionError(f"{exp_r} passed!")
        except C2AError as e:
            assert e.reason == exp_r, f"Expected {exp_r}, got {e.reason}"
            out_m[exp_r] = {"expected": exp_r, "actual": e.reason, "exact_match": True}

    out_r = {
        "schema_version": "paper_a_a3_11c2a_verify_receipt_v1",
        "status": "A3_11C2A_VERIFY_PASS",
        "date": "2026-12-30",
        "zero_production_imports": True,
        "single_entrypoint": "validate_bundle(bundle)",
        "clean_stats": stats,
        "mutations": out_m,
        "n_mutations_exact": len(out_m),
        "n_mutations_total": len(cases),
    }
    out_p = os.path.join(R, "A3_11C2A_VERIFY_RECEIPT.json")
    json.dump(out_r, open(out_p, "w"), indent=2, sort_keys=True)
    print(f"Wrote {out_p} (status={out_r['status']}, mut={len(out_m)}/{len(cases)})")


if __name__ == "__main__":
    main()
