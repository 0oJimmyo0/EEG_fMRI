"""Generate public aggregate comparison CSV from A3-5 Gate 3 results receipt."""
from __future__ import annotations

import csv
import json
import os

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RECEIPTS = os.path.join(WORKTREE, "acmmm/paper_a/receipts")


def main() -> None:
    r = json.load(open(os.path.join(RECEIPTS, "A3_5_GATE3_RESULTS_RECEIPT.json"), "r", encoding="utf-8"))
    out = os.path.join(WORKTREE, "acmmm/paper_a/A3_5_AGGREGATE_TABLE.csv")
    cols = ["domain", "budget", "task", "arm", "raw_nll", "cal_nll", "raw_acc", "cal_acc",
            "raw_macro_f1", "cal_macro_f1", "raw_ece", "cal_ece", "logit_norm", "temp",
            "both_wrong_frac", "cond_recovery", "epoch"]
    rows = []
    for dom, bd in r["aggregate"].items():
        for b, td in bd.items():
            for t, ad in td.items():
                for arm, vals in ad.items():
                    row = {"domain": dom, "budget": b, "task": t, "arm": arm}
                    for c in cols[4:]:
                        row[c] = vals.get(c, "")
                    rows.append(row)
    with open(out, "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print("wrote", out, len(rows), "rows")


if __name__ == "__main__":
    main()
