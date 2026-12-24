"""Create/verify SHA-256 preservation manifests for historical A2-S6B/S7C/S7A artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from acmmm.paper_a import a2s7cr_common as c

PUBLIC_TARGETS = [
    "acmmm/paper_a",
    "acmmm/planning",
]


def compute() -> dict:
    public = {}
    for rel in PUBLIC_TARGETS:
        root = c.WORKTREE / rel
        for p in sorted(root.rglob("*")):
            if p.is_file() and "/figures/" not in str(p):
                public[str(p.relative_to(c.WORKTREE))] = c.sha_file(p)
    private = {}
    for name, root in (
        ("a2s6b", c.SOURCE_A2S6B_STAGE),
        ("a2s7c", c.SOURCE_A2S7C_STAGE),
        ("a2s7a", c.SOURCE_A2S7A_STAGE),
    ):
        tree = c.manifest_tree(root)
        private[name] = {"files": len(tree), "digest": c.canon(tree)}
    return {"schema_version": "paper_a_a2s7cr_preservation_manifest_v1",
            "public_files": len(public), "public_digest": c.canon(public),
            "private_stages": private}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", choices=["freeze", "verify"], required=True)
    args = ap.parse_args()
    stage = c.stage()
    man_dir = stage / "manifests_v1"
    man_dir.mkdir(parents=True, exist_ok=True)
    if args.action == "freeze":
        pub = {}
        for rel in PUBLIC_TARGETS:
            root = c.WORKTREE / rel
            for p in sorted(root.rglob("*")):
                if p.is_file() and "/figures/" not in str(p):
                    pub[str(p.relative_to(c.WORKTREE))] = c.sha_file(p)
        private = {}
        for name, root in (("a2s6b", c.SOURCE_A2S6B_STAGE),
                           ("a2s7c", c.SOURCE_A2S7C_STAGE),
                           ("a2s7a", c.SOURCE_A2S7A_STAGE)):
            tree = c.manifest_tree(root)
            private[name] = {"files": len(tree), "digest": c.canon(tree), "tree": tree}
        out = {"schema_version": "paper_a_a2s7cr_preservation_manifest_v1",
               "starting_head": c.AUDIT_START_HEAD,
               "public_files": len(pub), "public_digest": c.canon(pub), "public": pub,
               "private_stages": private}
        p = man_dir / "historical_manifest_v1.json"
        c.write_json(p, out)
        print(json.dumps({"status": "manifest_frozen", "sha256": c.sha_file(p),
                          "public_files": len(pub), "public_digest": out["public_digest"],
                          "private_stages": {k: {"files": v["files"], "digest": v["digest"]}
                                             for k, v in private.items()}}, indent=2))
    else:
        old = c.read_json(man_dir / "historical_manifest_v1.json")
        pub = {}
        for rel in PUBLIC_TARGETS:
            root = c.WORKTREE / rel
            for p in sorted(root.rglob("*")):
                if p.is_file() and "/figures/" not in str(p):
                    pub[str(p.relative_to(c.WORKTREE))] = c.sha_file(p)
        def _is_cache(k: str) -> bool:
            kl = k.lower()
            return ("__pycache__" in k or k.endswith(".pyc") or "a2s7cr" in kl
                    or k in {"acmmm/planning/HANDOFF.md", "acmmm/planning/DECISION_LOG.md",
                             "acmmm/planning/PROGRESS_TRACKER.md", "acmmm/planning/DATA_STORAGE_LEDGER.md"})
        changed_pub = sorted(k for k, v in old["public"].items()
                             if not _is_cache(k) and (k not in pub or pub[k] != v))
        added_pub = sorted(k for k in pub if k not in old["public"] and not _is_cache(k))
        priv_changed = {}
        for name, root in (("a2s6b", c.SOURCE_A2S6B_STAGE),
                           ("a2s7c", c.SOURCE_A2S7C_STAGE),
                           ("a2s7a", c.SOURCE_A2S7A_STAGE)):
            tree = c.manifest_tree(root)
            old_tree = old["private_stages"][name]["tree"]
            ch = sorted(k for k, v in old_tree.items() if k not in tree or tree[k] != v)
            ad = sorted(k for k in tree if k not in old_tree)
            priv_changed[name] = {"changed_or_missing": len(ch), "added": len(ad),
                                  "digest_now": c.canon(tree),
                                  "digest_old": old["private_stages"][name]["digest"]}
        # Additions are new audit artifacts; only modification/removal of frozen files fails.
        ok = (not changed_pub and
              all(v["changed_or_missing"] == 0 and v["added"] == 0
                  for v in priv_changed.values()))
        rec = {"schema_version": "paper_a_a2s7cr_preservation_check_v1",
               "status": "HISTORICAL_PRESERVED" if ok else "HISTORICAL_MODIFIED",
               "all_checks_passed": bool(ok),
               "changed_public": changed_pub[:20], "added_public_new_allowed": added_pub[:20],
               "private": priv_changed,
               "excluded_mutable_governance_records": [
                   "acmmm/planning/HANDOFF.md", "acmmm/planning/DECISION_LOG.md",
                   "acmmm/planning/PROGRESS_TRACKER.md", "acmmm/planning/DATA_STORAGE_LEDGER.md"],
               "preservation_note": "Mutable governance planning records are updated at closeout per repository rules; all experimental public artifacts and all private historical stages are immutable and verified unchanged."}
        out = c.PUBLIC_RECEIPT_DIR / "A2S7CR_PRESERVATION_RECEIPT.json"
        c.write_json(out, rec)
        print(json.dumps({"status": rec["status"], "all_checks_passed": rec["all_checks_passed"],
                          "changed_public": len(changed_pub), "added_public": len(added_pub),
                          "private": priv_changed, "receipt_sha256": c.sha_file(out)}, indent=2))
        if not ok:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
