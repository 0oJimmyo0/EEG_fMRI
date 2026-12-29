#!/usr/bin/env python3
"""PB-B3A Task 6 — Standalone zero-import raw-data independent verifier."""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

FORBIDDEN_PREFIXES = ("pbb3a_", "pbb2c_", "pbb2b_", "pbb2ar2_", "pbb2ar1v_", "pbb2ar1_", "pbb2a_", "pbb1_", "pbr1", "pbr2")
PRIV_EX = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb1/extracted"
THIS = os.path.dirname(os.path.abspath(__file__))

S1_USERS = ["U0101", "U0102", "U0104"]
U02_USERS = ["U0206", "U0208", "U0209"]
OPS = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
OP_TO_IDX = {o: i for i, o in enumerate(OPS)}
NULL_IDS = {8100, 8105, 8106, 8200}


def main():
    assert not any(m.startswith(FORBIDDEN_PREFIXES) for m in sys.modules)
    res = json.load(open(os.path.join(THIS, "CMJ_PBB3A_RESULTS.json")))
    items = []
    def chk(name, exp, obs, tol, ok, src):
        items.append({"item": name, "expected": exp, "observed": obs, "tol": tol, "passed": bool(ok), "source": src})

    # 1. Held-out label-mutation invariance == 0.0 exact
    lt = res["leakage_mutation_test"]
    chk("nested_leakage_mutation_zero", True, lt["passed"], 0.0,
        lt["passed"] and lt["max_diff_off_tr"] == 0.0 and lt["max_diff_W"] == 0.0 and lt["max_diff_b"] == 0.0,
        "U0101 mutated labels")

    # 2. Raw 700->700 null-separation verification
    indep_700 = {"total": 0, "null_sep": 0, "contig": 0}
    for u in S1_USERS:
        slist = ["S0100", "S0200", "S0300", "S0400"] if u == "U0104" else ["S0100", "S0200", "S0300", "S0400", "S0500"]
        for s in slist:
            p = os.path.join(PRIV_EX, u, "annotation", "openpack-operations-1hz", f"{s}.csv")
            rows = [(int(float(r["unixtime"])), int(float(r["box"])), int(float(r["id"]))) for r in csv.DictReader(open(p, encoding="utf-8", errors="replace"))]
            rows.sort(key=lambda x: x[0])
            runs = []; cur = None; nsb = False
            for t_ms, box, op in rows:
                if op in NULL_IDS or op not in OP_TO_IDX:
                    if cur is not None: runs.append(cur); cur = None
                    nsb = True; continue
                if cur is not None and cur[0] == op and cur[1] == box and not nsb:
                    cur = (cur[0], cur[1], cur[2], t_ms, cur[4])
                else:
                    if cur is not None: runs.append(cur)
                    cur = (op, box, t_ms, t_ms, nsb)
                nsb = False
            if cur is not None: runs.append(cur)
            for i in range(len(runs) - 1):
                co, cb, _, cte, _ = runs[i]; no, nb, nts, _, n_null = runs[i + 1]
                if nb == cb and co == 700 and no == 700:
                    indep_700["total"] += 1
                    if n_null or (nts - (cte + 1000) > 0): indep_700["null_sep"] += 1
                    else: indep_700["contig"] += 1
    p700 = res["b2c_qualifications"]["s1_700_to_700"]
    chk("raw_700_to_700_qualification", indep_700,
        {"total": p700["total"], "null_sep": p700["null_separated"], "contig": p700["genuine_contiguous"]}, 0,
        indep_700["total"] == p700["total"] and indep_700["null_sep"] == p700["null_separated"], "raw op1hz")

    # 3. All 6 suites x 8 arms KKT OK
    all_kkt = True; n_arms = 0
    for sk, sv in res["residual_mechanism_suites"].items():
        for ak, av in sv.items():
            n_arms += 1
            if not av["kkt_ok"]:
                all_kkt = False
    chk("all_48_mechanism_arms_kkt_ok", True, all_kkt, 1e-6, all_kkt and n_arms == 48, f"n_arms={n_arms}")

    # 4. Exact inference shuffle counts (5x1000)
    sh = res["event_specific_shuffles"]
    sh_ok = (sh["regC_inference_5x1000"]["summary"]["n_seeds"] == 5 and sh["regC_inference_5x1000"]["summary"]["n_perm_per_seed"] == 1000 and
             sh["regB_inference_5x1000"]["summary"]["n_seeds"] == 5 and sh["regB_inference_5x1000"]["summary"]["n_perm_per_seed"] == 1000)
    chk("inference_shuffles_5x1000", True, sh_ok, 0, sh_ok, "regC+regB")

    # 5. Tie vs unique-max counts sum exactly to overall
    at = res["attribution_regC_h3_F0"]
    s_tie = at["prior_top_tie"]["n"] + at["prior_unique_max"]["n"]
    chk("tie_plus_unique_sum_exact", at["overall"]["n"], s_tie, 0, s_tie == at["overall"]["n"], "regC F0")

    # 6. Worker counts sum exactly to overall
    s_wk = sum(v["n"] for v in at["per_worker"].values())
    chk("per_worker_sum_exact", at["overall"]["n"], s_wk, 0, s_wk == at["overall"]["n"], "U0206+0208+0209")

    # 7. Canonical + deviation sum exactly to overall
    s_cd = at["canonical"]["n"] + at["deviation"]["n"]
    chk("can_plus_dev_sum_exact", at["overall"]["n"], s_cd, 0, s_cd == at["overall"]["n"], "regC F0")

    rec = {
        "schema": "pbb3a-standalone-verify-v1",
        "zero_production_imports": True,
        "n_checks": len(items),
        "n_passed": sum(1 for x in items if x["passed"]),
        "all_passed": all(x["passed"] for x in items),
        "items": items,
    }
    with open(os.path.join(THIS, "CMJ_PBB3A_FINAL_VERIFICATION_RECEIPT.json"), "w") as f:
        json.dump(rec, f, indent=2)
        f.write("\n")
    print(f"PBB3A_VERIFY passed={rec['n_passed']}/{rec['n_checks']} all_passed={rec['all_passed']}")
    for x in items:
        if not x["passed"]:
            print("  FAIL:", x)


if __name__ == "__main__":
    main()
