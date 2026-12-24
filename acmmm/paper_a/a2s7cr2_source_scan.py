"""Task 1 source scan audit for modality/transform mapping defects."""

from __future__ import annotations

import json
import re
from pathlib import Path

from acmmm.paper_a import a2s7cr2_common as c

CHECKS = [
    ("acmmm/paper_a/a2s4_pipeline.py", 186, "fit_pca_pair_features inner train/val modality mapping"),
    ("acmmm/paper_a/a2s4_pipeline.py", 188, "inner Z2_val uses Z2_train_all[p_va[:,1]]"),
    ("acmmm/paper_a/a2s4_pipeline.py", 197, "outer Z1/Z2 train mapping"),
    ("acmmm/paper_a/a2s4_pipeline.py", 198, "outer eval Z1/Z2 mapping"),
    ("acmmm/paper_a/a2s7c_core.py", 70, "CoMM outer Z1/Z2 train mapping"),
    ("acmmm/paper_a/a2s7c_core.py", 71, "CoMM outer Z2 train mapping"),
    ("acmmm/paper_a/a2s7c_core.py", 72, "CoMM outer Z1 eval mapping"),
    ("acmmm/paper_a/a2s7c_core.py", 73, "CoMM outer Z2 eval mapping"),
    ("acmmm/paper_a/a2s7c_core.py", 85, "CoMM inner Z1 train mapping"),
    ("acmmm/paper_a/a2s7c_core.py", 86, "CoMM inner Z2 train mapping"),
    ("acmmm/paper_a/a2s7c_core.py", 87, "CoMM inner Z1 val mapping"),
    ("acmmm/paper_a/a2s7c_core.py", 88, "CoMM inner Z2 val HISTORICAL DEFECT: Z1 basis"),
    ("acmmm/paper_a/a2s7cr_core.py", 117, "audit-only historical replication helper Z1 basis (intentional defect replica)"),
    ("acmmm/paper_a/a2s7cr_core.py", 122, "audit helper corrected Z2 val uses Z2 basis"),
    ("acmmm/paper_a/a2s7cr2_comm_v2.py", 46, "new additive v2 loader corrected Z2 val uses Z2_train_all"),
]


def main() -> None:
    stage = c.stage()
    findings = []
    for rel, line_no, note in CHECKS:
        p = c.WORKTREE / rel
        lines = p.read_text(encoding="utf-8").splitlines()
        line = lines[line_no - 1].strip() if 1 <= line_no <= len(lines) else None
        findings.append({"file": rel, "line": line_no, "source_line": line, "note": note})
    # Scan all PCA transform call sites in relevant source files
    files = sorted((c.WORKTREE / "acmmm/paper_a").glob("a2s[4567]*.py"))
    patterns = re.compile(r"Z1_train_all|Z2_train_all|Z1_test_all|Z2_test_all|pca1\.transform|pca2\.transform|preprocess_outer|def _preprocess")
    scan = []
    for p in files:
        if p.name.startswith("a2s7cr2_independent") or p.name.startswith("test"):
            continue
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if patterns.search(line):
                scan.append({"file": str(p.relative_to(c.WORKTREE)), "line": i, "text": line.strip()[:200]})
    defect_confirmed = any(x["file"].endswith("a2s7c_core.py") and x["line"] == 88 and
                           "Z1_train_all" in (x["source_line"] or "") for x in findings)
    v2_fixed = any(x["file"].endswith("a2s7cr2_comm_v2.py") and "Z2_train_all" in (x["source_line"] or "")
                   for x in findings)
    other_defects = []
    for x in scan:
        if x["file"].endswith("a2s7c_core.py") and x["line"] == 88:
            continue
        if x["file"].endswith("a2s7cr_core.py") and x["line"] == 117:
            continue
        # Reference pattern: any *_val line indexing Z1_train_all with modality-2 column is suspicious.
        t = x["text"]
        if "val" in t.lower() and "Z1_train_all" in t and "[:, 1]" in t and "a2s7cr2" not in x["file"]:
            other_defects.append(x)
    rec = {"schema_version": "paper_a_a2s7cr2_task1_source_scan_v1",
           "status": "A2S7CR2_SOURCE_SCAN_COMPLETED",
           "starting_head": c.AUDIT_START_HEAD,
           "confirmed_defect": defect_confirmed, "v2_fix_present": v2_fixed,
           "other_analogous_defects_in_scanned_code": other_defects,
           "verified_call_sites": findings,
           "scan_matches": scan}
    priv = stage / "task1_gate_v1" / "source_scan.json"; c.safe_write_json(priv, rec, stage)
    pub = c.PUBLIC_RECEIPT_DIR / "A2S7CR2_TASK1_SOURCE_SCAN_RECEIPT.json"
    pub_out = dict(rec); pub_out["private_summary_sha256"] = c.sha_file(priv)
    c.write_json(pub, pub_out)
    print(json.dumps({"status": rec["status"], "confirmed_defect": defect_confirmed,
                      "v2_fix_present": v2_fixed, "other_defects": len(other_defects),
                      "scan_matches": len(scan), "receipt_sha256": c.sha_file(pub)}, indent=2))
    if not (defect_confirmed and v2_fixed and not other_defects):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
