"""Compare A2-S7A mechanism historical vs corrected-D4 receipts."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from acmmm.paper_a import a2s7cr_common as r


def is_d4_row(row: dict[str, Any]) -> bool:
    for k, v in row.items():
        if isinstance(v, str) and "D4" in v:
            return True
    return False


def numeric_diff(a: Any, b: Any) -> float:
    if isinstance(a, bool) or isinstance(b, bool):
        return 0.0 if a == b else 1.0
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not math.isfinite(float(a)) or not math.isfinite(float(b)):
            return 0.0 if a == b else 1.0
        return abs(float(a) - float(b))
    return 0.0 if a == b else 1.0


def compare_rows(hlist, clist):
    changed = []
    maxdiff = 0.0
    for i, (h, c) in enumerate(zip(hlist, clist)):
        if not isinstance(h, dict) or not isinstance(c, dict):
            continue
        keys = sorted(set(h) | set(c))
        diffs = {}
        for k in keys:
            if k in h and k in c:
                if isinstance(h[k], dict) and isinstance(c[k], dict):
                    if h[k] != c[k]:
                        diffs[k] = {"hist": h[k], "corr": c[k]}
                else:
                    d = numeric_diff(h[k], c[k])
                    if d > 1e-12:
                        diffs[k] = {"hist": h[k], "corr": c[k], "diff": d}
                        maxdiff = max(maxdiff, d)
            else:
                diffs[k] = {"hist": h.get(k), "corr": c.get(k), "issue": "key_presence"}
        if diffs:
            ident = {k0: h.get(k0) for k0 in ("task", "arch", "projection", "estimand", "condition",
                                               "contrast", "stratum", "dim", "index", "component")
                     if k0 in h}
            changed.append({"index": i, "identity": ident, "d4_related": is_d4_row(h),
                            "changed_fields": diffs})
    return changed, maxdiff


def main() -> None:
    hist = r.read_json(r.PUBLIC_RECEIPT_DIR / "A2S7A_MECHANISM_RESULTS_RECEIPT.json")
    corr = r.read_json(r.PUBLIC_RECEIPT_DIR / "A2S7CR_CORRECTED_A2S7A_MECHANISM_RESULTS_RECEIPT.json")
    out_dir = r.stage() / "task2_comparison_v1"; out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    changed_d4_rows = []
    non_d4_changed = []
    max_numeric_diff_non_d4 = 0.0
    for k in sorted(set(hist) | set(corr)):
        if k in ("schema_version", "correction_version", "historical_receipt_sha256", "note",
                 "starting_head", "date", "timing", "private_artifact_hashes",
                 "protocol_freeze_receipt_sha256", "math_verification_receipt_sha256"):
            continue
        hv = hist.get(k); cv = corr.get(k)
        if isinstance(hv, list) and isinstance(cv, list):
            if hv and isinstance(hv[0], dict) and cv and isinstance(cv[0], dict):
                ch, md = compare_rows(hv, cv)
                d4ch = [x for x in ch if x["d4_related"]]
                non = [x for x in ch if not x["d4_related"]]
                summary[k] = {"n_hist": len(hv), "n_corr": len(cv), "n_changed_rows": len(ch),
                              "n_changed_d4_rows": len(d4ch), "n_changed_non_d4_rows": len(non),
                              "max_numeric_diff_changed": float(md)}
                changed_d4_rows.extend([{"field": k, **x} for x in d4ch])
                non_d4_changed.extend([{"field": k, **x} for x in non[:10]])
                if non:
                    max_numeric_diff_non_d4 = max(max_numeric_diff_non_d4,
                                                  max(x["changed_fields"][f].get("diff", 0.0)
                                                      for x in non for f in x["changed_fields"]))
            else:
                if hv != cv:
                    summary[k] = {"n_hist": len(hv), "n_corr": len(cv), "changed": True,
                                  "d4_related": any("D4" in str(x) for x in hv[:5])}
        elif isinstance(hv, dict) and isinstance(cv, dict):
            if hv != cv:
                # count changed scalar leaves
                keys = sorted(set(hv) | set(cv))
                ch = [x for x in keys if hv.get(x) != cv.get(x)]
                summary[k] = {"changed_keys": ch[:20], "n_changed_keys": len(ch)}
        else:
            d = numeric_diff(hv, cv)
            if d > 1e-12:
                summary[k] = {"hist": hv, "corr": cv, "diff": d}
    rec = {"schema_version": "paper_a_a2s7cr_a2s7a_comparison_v1",
           "status": "A2S7A_CORRECTED_COMPARISON_COMPUTED",
           "all_checks_passed": bool(max_numeric_diff_non_d4 <= 1e-12),
           "max_numeric_diff_non_d4_rows": float(max_numeric_diff_non_d4),
           "n_changed_d4_rows": len(changed_d4_rows),
           "n_changed_non_d4_rows_sample": len(non_d4_changed),
           "by_field": summary,
           "changed_d4_rows_sample": changed_d4_rows[:80],
           "changed_non_d4_rows_sample": non_d4_changed[:20],
           "checks": {
               "non_d4_outputs_unchanged": bool(max_numeric_diff_non_d4 <= 1e-12),
               "corrected_A2S7A_receipt_status": corr.get("status"),
               "corrected_A2S7A_all_checks_passed": corr.get("all_checks_passed"),
           }}
    md_lines = ["\n## 6. A2-S7A corrected D4 references (historical vs corrected)\n",
                "| A2-S7A output field | Historical rows | Corrected rows | Changed rows | Changed D4 rows | Changed non-D4 rows | Max numeric diff |",
                "|---|---:|---:|---:|---:|---:|---:|"]
    for k, v in summary.items():
        if "n_changed_rows" in v:
            md_lines.append(f"| {k} | {v['n_hist']} | {v['n_corr']} | {v['n_changed_rows']} | "
                            f"{v['n_changed_d4_rows']} | {v['n_changed_non_d4_rows']} | "
                            f"{v['max_numeric_diff_changed']:.3g} |")
    md_path = r.WORKTREE / "acmmm/paper_a/A2S7CR_HISTORICAL_VS_CORRECTED_TABLES.md"
    if md_path.is_file() and "## 6. A2-S7A corrected D4 references" not in md_path.read_text():
        with open(md_path, "a", encoding="utf-8") as f:
            f.write("\n".join(md_lines) + "\n")
    rec["tables_sha256"] = r.sha_file(md_path)
    priv = out_dir / "a2s7a_comparison.json"; r.write_json(priv, rec)
    pub = r.PUBLIC_RECEIPT_DIR / "A2S7CR_A2S7A_D4_REFERENCE_COMPARISON_RECEIPT.json"
    pub_out = dict(rec); pub_out["private_summary_sha256"] = r.sha_file(priv)
    r.write_json(pub, pub_out)
    print(json.dumps({"status": rec["status"], "max_non_d4_diff": rec["max_numeric_diff_non_d4_rows"],
                      "n_changed_d4_rows": rec["n_changed_d4_rows"],
                      "by_field": summary, "receipt_sha256": r.sha_file(pub)}, indent=2))


if __name__ == "__main__":
    main()
