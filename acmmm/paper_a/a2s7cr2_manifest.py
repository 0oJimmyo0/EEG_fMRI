"""Freeze/verify SHA-256 preservation manifests for A2-S7C-R2 historical artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from acmmm.paper_a import a2s7cr2_common as c

PUBLIC_TARGETS = ["acmmm/paper_a", "acmmm/planning"]
MUTABLE_GOVERNANCE = {
    "acmmm/planning/HANDOFF.md", "acmmm/planning/DECISION_LOG.md",
    "acmmm/planning/PROGRESS_TRACKER.md", "acmmm/planning/DATA_STORAGE_LEDGER.md",
}
PRIVATE_ROOT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PRIVATE_NAMES = ("paper_a-a2s6b", "paper_a-a2s7c", "paper_a-a2s7a", "paper_a-a2s7cr")


def is_ignored_public(rel: str) -> bool:
    rl = rel.lower()
    return ("__pycache__" in rel or rel.endswith(".pyc") or "a2s7cr2" in rl or rel in MUTABLE_GOVERNANCE)


def collect_public() -> dict[str, str]:
    out = {}
    for rel in PUBLIC_TARGETS:
        root = c.WORKTREE / rel
        for p in sorted(root.rglob("*")):
            if p.is_file():
                k = str(p.relative_to(c.WORKTREE))
                if not is_ignored_public(k):
                    out[k] = c.sha_file(p)
    return out


def collect_private(include_tree: bool = True) -> dict[str, dict]:
    out = {}
    for name in PRIVATE_NAMES:
        root = PRIVATE_ROOT / name
        tree = c.tree_manifest(root)
        out[name] = {"files": len(tree), "digest": c.canon(tree)}
        if include_tree:
            out[name]["tree"] = tree
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", choices=["freeze", "verify"], required=True)
    args = ap.parse_args()
    stage = c.stage()
    man_dir = stage / "manifests_v1"; man_dir.mkdir(parents=True, exist_ok=True)
    path = man_dir / "historical_manifest_v1.json"
    if args.action == "freeze":
        pub = collect_public(); priv = collect_private(True)
        rec = {"schema_version": "paper_a_a2s7cr2_preservation_manifest_v1",
               "starting_head": c.AUDIT_START_HEAD, "public_files": len(pub),
               "public_digest": c.canon(pub), "public": pub, "private_stages": priv,
               "ignored_public": "new A2S7CR2 files, __pycache__/.pyc and four mutable governance planning records"}
        c.write_json(path, rec)
        print(json.dumps({"status": "manifest_frozen", "sha256": c.sha_file(path),
                          "public_files": len(pub), "public_digest": rec["public_digest"],
                          "private_stages": {k: {"files": v["files"], "digest": v["digest"]}
                                             for k, v in priv.items()}}, indent=2))
    else:
        old = c.read_json(path)
        pub = collect_public()
        changed = sorted(k for k, v in old["public"].items() if k not in pub or pub[k] != v)
        added = sorted(k for k in pub if k not in old["public"])
        priv_changed = {}
        for name in PRIVATE_NAMES:
            tree = c.tree_manifest(PRIVATE_ROOT / name)
            old_tree = old["private_stages"][name]["tree"]
            ch = sorted(k for k, v in old_tree.items() if k not in tree or tree[k] != v)
            ad = sorted(k for k in tree if k not in old_tree)
            priv_changed[name] = {"changed_or_missing": len(ch), "added": len(ad),
                                  "digest_now": c.canon(tree),
                                  "digest_old": old["private_stages"][name]["digest"]}
        ok = (not changed and all(v["changed_or_missing"] == 0 and v["added"] == 0
                                  for v in priv_changed.values()))
        rec = {"schema_version": "paper_a_a2s7cr2_preservation_check_v1",
               "status": "HISTORICAL_PRESERVED" if ok else "HISTORICAL_MODIFIED",
               "all_checks_passed": bool(ok), "changed_public": changed[:20],
               "added_public_new_allowed": added[:20], "private": priv_changed,
               "mutable_governance_excluded": sorted(MUTABLE_GOVERNANCE)}
        out = c.PUBLIC_RECEIPT_DIR / "A2S7CR2_PRESERVATION_RECEIPT.json"
        c.write_json(out, rec)
        print(json.dumps({"status": rec["status"], "all_checks_passed": rec["all_checks_passed"],
                          "changed_public": len(changed), "added_public": len(added),
                          "private": priv_changed, "receipt_sha256": c.sha_file(out)}, indent=2))
        if not ok:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
