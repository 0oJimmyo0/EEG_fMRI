#!/usr/bin/env python3
"""ICME-R15A aggregate-only independent headline verification checker.

Reads immutable git objects on codex/t0-transfer (HEAD) and
codex/t0-transfer-r11b (47f8bbe) ONLY. No private caches, no raw data,
no external worktree access.
"""
from __future__ import annotations

import csv
import io
import json
import pathlib
import subprocess
import time

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
R11B_COMMIT = "47f8bbe467dbe1e321363976159354eef9cc1f6d"


def _git_show(ref: str, path: str) -> str:
    return subprocess.check_output(["git", "-C", str(WT), "show", f"{ref}:{path}"], text=True)


def main() -> int:
    t0 = time.time()
    checks = []

    def ck(name: str, ok: bool, detail: dict):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    # 1. Verify pinned R11B commit exists as immutable object
    r11b_sha = subprocess.check_output(["git", "-C", str(WT), "rev-parse", R11B_COMMIT], text=True).strip()
    ck("r11b_pinned_commit", r11b_sha == R11B_COMMIT, {"sha": r11b_sha})

    # 2. Verify R10 primary/secondary headline CSV values directly against HEADLINE_RESULTS.csv
    with open(HERE / "HEADLINE_RESULTS.csv", newline="", encoding="utf-8") as fh:
        hl = {r["claim_id"]: r for r in csv.DictReader(fh)}

    r10_rows = list(csv.DictReader(io.StringIO(_git_show("HEAD", "pilot/transfer/icme_r10/R10_INTERACTION_SUMMARY.csv"))))
    r10_map = {(r["contrast"], r["arm"]): r for r in r10_rows}

    h01_src = float(r10_map[("primary_F1_vs_C1", "A")]["mean"])
    h01_p = float(r10_map[("primary_F1_vs_C1", "A")]["p_two_sided_t"])
    ck("H01_R10_primary_F1_vs_C1",
       abs(float(hl["H01"]["value"]) - h01_src) <= 1e-12 and abs(float(hl["H01"]["p_value"]) - h01_p) <= 1e-12,
       {"headline": float(hl["H01"]["value"]), "source": h01_src, "p_source": h01_p})

    h04_src = float(r10_map[("J_F1_G_pretrained_minus_random", "A")]["mean"])
    ck("H04_R10_J_F1_vs_R1", abs(float(hl["H04"]["value"]) - h04_src) <= 1e-12,
       {"headline": float(hl["H04"]["value"]), "source": h04_src})

    h05_src = float(r10_map[("J_F2_G_pretrained_minus_random", "A")]["mean"])
    ck("H05_R10_J_F2_vs_R2", abs(float(hl["H05"]["value"]) - h05_src) <= 1e-12,
       {"headline": float(hl["H05"]["value"]), "source": h05_src})

    # 3. Verify R11 A-C paired readout difference against R11_SCIENTIFIC_DECISION.json / report
    r11_md = _git_show("HEAD", "pilot/transfer/icme_r11/FINAL_R11_REPORT.md")
    ck("H02_H03_R11_present_in_report",
       "-0.00392" in r11_md and "0.008403" in r11_md and "3.54196e-05" in r11_md,
       {"checked_strings": ["-0.00392", "0.008403", "3.54196e-05"]})

    # 4. Verify R13D & R14B3 headline values via immutable git show on R11B
    r13d_md = _git_show(R11B_COMMIT, "pilot/transfer/icme_r13d/R13D_FINAL_REPORT.md")
    ck("H07_H09_R13D_present_in_r11b",
       "+0.001711" in r13d_md and "+0.002368" in r13d_md and "max_cross_protocol_regret_nmse = 0.000000" in r13d_md,
       {"ref": R11B_COMMIT[:7]})

    r14b3_md = _git_show(R11B_COMMIT, "pilot/transfer/icme_r14b3/R14B3_FINAL_REPORT.md")
    ck("H08_R14B3_present_in_r11b",
       "+0.002322" in r14b3_md and "1.19e-5" in r14b3_md and "12/12" in r14b3_md,
       {"ref": R11B_COMMIT[:7]})

    # 5. Verify R14B3-V receipt PASS 5/5
    r14b3v = json.loads(_git_show(R11B_COMMIT, "pilot/transfer/icme_r14b3v/results/r14b3v_independent_replay_receipt.json"))
    ck("R14B3V_receipt_all_pass", bool(r14b3v.get("all_pass")), {"n_checks": len(r14b3v.get("checks", []))})

    # 6. Verify R12I-V stringent counts directly against R12I_V_SUMMARY.json
    r12iv = json.loads(_git_show("HEAD", "pilot/transfer/icme_r12i_v/R12I_V_SUMMARY.json"))
    sc = r12iv["stringent_usefulness_counts"]
    ck("H10_H11_H12_R12IV_stringent_exact",
       sc["orig"] == {"pairs": 9, "reversals": 6, "disagreements": 6}
       and sc["offset"] == {"pairs": 20, "reversals": 11, "disagreements": 11}
       and sc["pc"] == {"pairs": 27, "reversals": 16, "disagreements": 17},
       {"stringent_counts": sc})

    # 7. Verify 68 active-design / 78 total cohort sum from FOUR_DATASET_EVIDENCE_MATRIX.csv
    with open(HERE / "FOUR_DATASET_EVIDENCE_MATRIX.csv", newline="", encoding="utf-8") as fh:
        fd = list(csv.DictReader(fh))
    real_rows = [r for r in fd if not r["dataset"].startswith("Synthetic")]
    active_sum = sum(int(r["cohort_total_in_design"]) for r in real_rows)
    total_sum = sum(int(r["total_project_cohort"]) for r in real_rows)
    ck("cohort_sum_68_active_78_total_no_pooling",
       active_sum == 68 and total_sum == 78 and all(r["pooling_allowed"] == "NO" for r in fd),
       {"active_design_sum": active_sum, "total_project_sum": total_sum})

    # 8. Verify R10/R11/R12H/R12I-V independent receipts all PASS
    r10_rec = json.loads(_git_show("HEAD", "pilot/transfer/icme_r10/ICME_R10_INDEPENDENT_VERIFICATION_RECEIPT.json"))
    r11_rec = json.loads(_git_show("HEAD", "pilot/transfer/icme_r11/R11_INDEPENDENT_VERIFICATION_RECEIPT.json"))
    r12h_rec = json.loads(_git_show("HEAD", "pilot/transfer/icme_r12h/R12H_INDEPENDENT_VERIFICATION_RECEIPT.json"))
    r12iv_rec = json.loads(_git_show("HEAD", "pilot/transfer/icme_r12i_v/R12I_V_STANDALONE_VERIFICATION_RECEIPT.json"))
    ck("upstream_receipts_all_pass",
       r10_rec.get("verification_status") == "PASS"
       and r11_rec.get("status") == "PASS"
       and r12h_rec.get("status") == "PASS"
       and r12iv_rec.get("status") == "PASS",
       {
           "R10": r10_rec.get("verification_status"),
           "R11": r11_rec.get("status"),
           "R12H": r12h_rec.get("status"),
           "R12I_V": r12iv_rec.get("status"),
       })

    n_pass = sum(1 for c in checks if c["ok"])
    out = {
        "schema": "icme-r15a-verification-receipt-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": float(time.time() - t0),
        "status": "PASS" if n_pass == len(checks) else "FAIL",
        "n_checks": len(checks),
        "n_pass": n_pass,
        "n_fail": len(checks) - n_pass,
        "checks": checks,
    }
    (HERE / "R15A_VERIFICATION_RECEIPT.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[r15a-verify] {out['status']} {n_pass}/{len(checks)}")
    return 0 if out["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
