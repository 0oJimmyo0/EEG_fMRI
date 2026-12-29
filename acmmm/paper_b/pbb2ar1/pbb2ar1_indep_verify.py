#!/usr/bin/env python3
"""PB-B2A-R1 Task 6 — Zero-production-import independent verification."""
from __future__ import annotations

import json
import os
import sys

FORBIDDEN_PREFIXES = ("pbb2ar1_", "pbb2a_", "pbb1_", "pbr1", "pbr2")
THIS = os.path.dirname(os.path.abspath(__file__))
PBB2A_DIR = os.path.join(os.path.dirname(THIS), "pbb2a")


def main():
    assert not any(m.startswith(FORBIDDEN_PREFIXES) for m in sys.modules)
    checks = []

    def chk(name, ok, detail=""):
        checks.append({"check": name, "passed": bool(ok), "detail": str(detail)})

    syn = json.load(open(os.path.join(THIS, "CMJ_PBB2AR1_SYNTHETIC_TESTS.json")))
    chk("synthetic_all_passed", syn["all_passed"], f"{sum(syn['checks'].values())}/{len(syn['checks'])}")

    bc = json.load(open(os.path.join(THIS, "CMJ_PBB2AR1_BOUNDED_CHECKS.json")))
    hist_b2a = json.load(open(os.path.join(PBB2A_DIR, "CMJ_PBB2A_RESULTS.json")))

    # 1) Optimizer KKT convergence verified
    ah, ahv = bc["logreg_kkt_audits_h3_C1"]["history"], bc["logreg_kkt_audits_h3_C1"]["history_visual"]
    chk("logreg_h_kkt_converged", ah["success"] and ah["grad_inf"] <= 1e-6, f"grad={ah['grad_inf']:.2e}")
    chk("logreg_hv_kkt_converged", ahv["success"] and ahv["grad_inf"] <= 1e-6, f"grad={ahv['grad_inf']:.2e}")

    # 2) Exact 5-way LL decomposition identity & parity with historical PB-B2A (+0.1384)
    ld = bc["exact_ll_decomposition_h3_hv_minus_h"]
    chk("ll_decomp_identities_exact", ld["identity_err_can_dev"] < 1e-12 and ld["identity_err_support"] < 1e-12,
        f"{ld['identity_err_can_dev']:.2e}/{ld['identity_err_support']:.2e}")
    hist_d = round(hist_b2a["horizon_results"]["3"]["source_only_visual_probes"]["history_visual"]["u02_all"]["log_loss"] -
                   hist_b2a["horizon_results"]["3"]["source_only_visual_probes"]["history"]["u02_all"]["log_loss"], 4)
    chk("ll_decomp_matches_pbb2a_delta", abs(ld["d_all"] - hist_d) <= 5e-4, f"{ld['d_all']:.5f} vs {hist_d:.5f}")

    # 3) Confirm ISS-03: seen edges drive majority (~76%) of deterioration
    seen_pct = ld["by_s1_support"]["seen_all"]["pct_of_total"]
    chk("iss03_seen_majority_confirmed", 70.0 <= seen_pct <= 82.0, f"seen_pct={seen_pct}%")

    # 4) Regime ordering: C <= B <= A for every horizon
    rc = bc["regime_counts_by_horizon"]
    reg_ok = all(rc[h]["C_full_window_cur_op"] <= rc[h]["B_cutoff_valid"] <= rc[h]["A_historical_oracle"] for h in ("1", "3", "5"))
    chk("regime_monotonic_C_le_B_le_A", reg_ok, str({h: (rc[h]["C_full_window_cur_op"], rc[h]["B_cutoff_valid"], rc[h]["A_historical_oracle"]) for h in ("1", "3", "5")}))

    # 5) Consistent n_perm = 1000 across repaired stats
    sa = bc["within_worker_node_perm_h3_regime_A"]
    chk("consistent_n_perm_1000", sa["n_perm"] == 1000, f"n_perm={sa['n_perm']}")

    # 6) Issue matrix completeness
    im = json.load(open(os.path.join(THIS, "CMJ_PBB2AR1_ISSUE_MATRIX.json")))
    allowed = {"RESOLVED", "VERIFIED_CORRECT", "EXTERNAL_PROVENANCE_UNAVAILABLE", "UNRESOLVED"}
    chk("issue_matrix_valid_statuses", len(im["issues"]) >= 12 and all(i["status"] in allowed for i in im["issues"]), f"n={len(im['issues'])}")

    rec = {
        "schema": "pbb2ar1-indep-verify-v1",
        "zero_production_imports": True,
        "n_checks": len(checks),
        "n_passed": sum(1 for c in checks if c["passed"]),
        "all_passed": all(c["passed"] for c in checks),
        "checks": checks,
    }
    with open(os.path.join(THIS, "CMJ_PBB2AR1_FINAL_VERIFICATION_RECEIPT.json"), "w") as f:
        json.dump(rec, f, indent=2)
        f.write("\n")
    print(f"PBB2AR1_VERIFY passed={rec['n_passed']}/{rec['n_checks']} all_passed={rec['all_passed']}")
    for c in checks:
        if not c["passed"]:
            print("  FAIL:", c)


if __name__ == "__main__":
    main()
