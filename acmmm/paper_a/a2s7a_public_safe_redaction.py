"""Public-safe redaction of local private filesystem path strings from A2-S7A receipts.

Only path metadata fields are removed; statuses, checks, hashes, numerical results,
and frozen protocol content are unchanged. Original receipts are preserved privately
outside Git.
"""

from __future__ import annotations

import json
from pathlib import Path

from acmmm.paper_a import a2s7a_common as c


def main() -> None:
    P = c.PUBLIC_RECEIPT_DIR
    stage_backup = c.stage() / "logs_v1/public_unsafe_originals"
    stage_backup.mkdir(parents=True, exist_ok=True)
    names = ["A2S7A_PREFLIGHT_RECEIPT.json", "A2S7A_MATH_VERIFICATION_RECEIPT.json",
             "A2S7A_PROTOCOL_FREEZE_RECEIPT.json"]
    originals = {}
    for name in names:
        p = P / name
        b = stage_backup / name
        if not b.exists():
            b.write_bytes(p.read_bytes())
        originals[name] = c.sha_file(b)

    pre = c.read_json(P / names[0])
    removed_fields = []
    for label, entry in pre["details"]["official_references"].items():
        if "path_local" in entry:
            entry["reference_file"] = Path(entry["path_local"]).name
            del entry["path_local"]
            removed_fields.append(f"details.official_references.{label}.path_local")
    pre["public_safe_redaction_note"] = (
        "Local private filesystem path metadata was removed; status, checks, hashes, and numerical content unchanged."
    )
    c.write_json(P / names[0], pre)

    mathr = c.read_json(P / names[1])
    if "path_private" in mathr["official_emap"]:
        mathr["official_emap"]["reference_file"] = "EMAP_EMNLP2020/emap.py"
        del mathr["official_emap"]["path_private"]
        removed_fields.append("official_emap.path_private")
    mathr["public_safe_redaction_note"] = (
        "Local private filesystem path metadata was removed; status, checks, hashes, and numerical content unchanged."
    )
    c.write_json(P / names[1], mathr)

    new_hashes = {
        names[0]: c.sha_file(P / names[0]),
        names[1]: c.sha_file(P / names[1]),
    }
    redaction = {
        "schema_version": "paper_a_a2s7a_public_safe_redaction_receipt_v1",
        "status": "A2S7A_PUBLIC_SAFE_REDACTED",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "redacted_fields": sorted(removed_fields),
        "original_receipt_sha256": originals,
        "redacted_preflight_math_sha256": new_hashes,
        "methodology_status_checks_numbers_unchanged": True,
        "private_originals_preserved_external_git": True,
    }
    red_path = P / "A2S7A_PUBLIC_SAFE_REDACTION_RECEIPT.json"
    c.write_json(red_path, redaction)

    freeze = c.read_json(P / names[2])
    freeze["preflight_receipt_sha256"] = new_hashes[names[0]]
    freeze["math_verification_receipt_sha256"] = new_hashes[names[1]]
    freeze["public_safe_redaction_note"] = (
        "Local private filesystem path metadata was removed from preflight/math receipts after freeze; "
        "protocol config, statuses, checks, and all numbers unchanged. See A2S7A_PUBLIC_SAFE_REDACTION_RECEIPT.json."
    )
    c.write_json(P / names[2], freeze)
    print(json.dumps({"status": redaction["status"],
                      "preflight_sha256": new_hashes[names[0]],
                      "math_sha256": new_hashes[names[1]],
                      "freeze_sha256": c.sha_file(P / names[2])}, indent=2))


if __name__ == "__main__":
    main()
