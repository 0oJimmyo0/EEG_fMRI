#!/usr/bin/env python3
"""P4-S0 public-safe static verification (standard library only).

Checks the eight P4-S0 deliverables for:
- presence/no dataset payload files in the alternative directory;
- internal links resolve;
- required invariant strings, arithmetic and privacy constraints;
- no participant-level identifiers, credentials or signed provider URLs in
  P4-S0 documents;
- authorization stop records in CURRENT_STAGE.md.

This script performs no network access, dataset acquisition, feature/target
extraction, fitting or outcome scoring.
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
ALT = ROOT / "pilot" / "transfer" / "p4" / "alternative"
REQUIRED = [
    "P4S0_DATASET_QUALIFICATION.md",
    "P4S0_SOURCE_MAP.md",
    "P4S0_INDEPENDENCE_AUDIT.md",
    "P4S0_MINIMAL_ACQUISITION_PLAN.md",
    "P4S0_PROPOSED_PROTOCOL.md",
    "P4S0_RESOURCE_PLAN.md",
    "P4S0_VERIFICATION_REPORT.md",
    "P4S0_SCIENTIFIC_DECISION.md",
]
FORBIDDEN_PAYLOAD_SUFFIXES = (
    ".set", ".fdt", ".nii", ".nii.gz", ".edf", ".vhdr", ".vmrk", ".eeg",
    ".mat", ".tsv", ".csv", ".bdf", ".zip", ".tar", ".gz",
)


def read(name: str) -> str:
    return (ALT / name).read_text(encoding="utf-8")


def check_links(name: str, text: str, failures: list[str]) -> int:
    count = 0
    for target in re.findall(r"\[[^\]]+\]\(([^)]+)\)", text):
        target = target.strip()
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        path_part = target.split("#", 1)[0]
        if not path_part:
            continue
        resolved = (ALT / path_part).resolve()
        count += 1
        if not resolved.exists():
            failures.append(f"{name}: unresolved link target {target}")
    return count


def main() -> int:
    failures: list[str] = []
    checks: list[str] = []

    for name in REQUIRED:
        p = ALT / name
        if not p.is_file():
            failures.append(f"missing required deliverable {name}")
        elif p.stat().st_size == 0:
            failures.append(f"empty deliverable {name}")
    checks.append(f"required deliverables present: {len(REQUIRED)}")

    for p in ALT.iterdir():
        if p.is_file() and p.name not in REQUIRED + ["p4s0_verify.py"]:
            failures.append(f"unexpected file in alternative dir: {p.name}")
        if p.is_file() and p.name.endswith(FORBIDDEN_PAYLOAD_SUFFIXES):
            failures.append(f"forbidden payload-like file in alternative dir: {p.name}")
    checks.append("no dataset payload/extra files in alternative dir")

    docs = {name: read(name) for name in REQUIRED}
    link_total = sum(check_links(n, t, failures) for n, t in docs.items())
    checks.append(f"internal links checked: {link_total}")

    # Required concepts and cross-document facts.
    required_substrings = {
        "P4S0_DATASET_QUALIFICATION.md": [
            "VERIFIED", "FAILED", "UNKNOWN",
            "70db5b19189043462a46772e814d70d252e8844d",
            "729,766,797,903", "185,217,929,633",
            "NO-GO", "No dataset files were acquired",
        ],
        "P4S0_SOURCE_MAP.md": [
            "70db5b19189043462a46772e814d70d252e8844d",
            "a3b1ccbc491ab764618bda8611311eb710ebbe38",
            "8e389b131a54d1b996174d75cfb52b0702a81b1f",
            "1f751e0d1a0154bf64a5951156a49a78453028d6",
            "221c5efc78e78bcef0d31d03df5672a3598a2a0b0ebabe9ad7275dd10015b9df",
        ],
        "P4S0_INDEPENDENCE_AUDIT.md": [
            "16/28", "12", "sealed", "UNKNOWN",
            "8e389b131a54d1b996174d75cfb52b0702a81b1f",
            "cannot be described as untouched", "FAILED",
        ],
        "P4S0_MINIMAL_ACQUISITION_PLAN.md": [
            "16,190,249,905", "466,843,377", "32,391,483,479",
            "125,345,344,631", "729,766,797,903", "224", "644",
            "40,000,000,000", "PROPOSAL ONLY", "NOT AUTHORIZED",
            "desc-anc0qrsrm", "EOON",
        ],
        "P4S0_PROPOSED_PROTOCOL.md": [
            "B_ext=360", "N=3", "N=9", "120", "40", "19",
            "TR 2.0", "matched", "3.358",
            "does not prove physical", "whole-recording", "three tested",
            "changed montage requires a matched", "NATVIEW",
            "≥20", "≥10", "0.01", "75%",
        ],
        "P4S0_RESOURCE_PLAN.md": [
            "16,190,249,905", "40,000,000,000", "0.5 A6000",
            "PROPOSAL ONLY", "NOT SPENT", "no new checkpoints",
            "729,766,797,903", "125,345,344,631",
        ],
        "P4S0_VERIFICATION_REPORT.md": [
            "P4-S0", "VERIFIED", "FAILED", "UNKNOWN", "NO-GO",
            "p4s0_verify.py", "authorization",
        ],
        "P4S0_SCIENTIFIC_DECISION.md": [
            "NO-GO", "16/28", "UNKNOWN", "FAILED", "STOP",
            "external validation result", "ds003768",
        ],
    }
    for name, needles in required_substrings.items():
        text = docs[name]
        for needle in needles:
            # case-insensitive fallback for sentence-like phrases only
            if needle in text:
                continue
            if needle.lower() in text.lower():
                continue
            failures.append(f"{name}: missing required text {needle!r}")

    # Arithmetic invariants.
    comps = [462_657_640, 14_097_536_000, 11_620, 1_612_866_489,
             4_964, 80_060, 15_140_077, 1_953_055]
    if sum(comps) != 16_190_249_905:
        failures.append("EOON component arithmetic mismatch")
    if sum(comps) + 16_201_233_574 != 32_391_483_479:
        failures.append("combined allowlist arithmetic mismatch")
    if 4_185_737 + 462_657_640 != 466_843_377:
        failures.append("Q0 arithmetic mismatch")
    if 28 * 8 != 224:
        failures.append("object count mismatch")
    if 14_097_536_000 + 1_612_866_489 != 15_710_402_489:
        failures.append("signal payload accounting mismatch")
    checks.append("allowlist/Q0/Q1 arithmetic invariants verified")

    # Privacy/safety constraints across deliverables.
    all_text = "\n".join(docs.values())
    if re.search(r"\bsub-\d{2,3}\b", all_text):
        failures.append("participant-level numeric sub-* identifier found in P4-S0 docs")
    for pat in [r"versionId=", r"X-Amz-", r"ghp_[A-Za-z0-9]", r"password\s*[:=]",
                r"private_result.*json", r"BEGIN PRIVATE KEY"]:
        if re.search(pat, all_text, flags=re.I):
            failures.append(f"forbidden sensitive/provider-url pattern found: {pat}")
    checks.append("privacy/signed-URL scan clean")

    # Authorization stop record.
    stage = (ROOT / "CURRENT_STAGE.md").read_text(encoding="utf-8")
    if "P4-S0" not in stage or "NO-GO" not in stage or "STOP" not in stage.upper():
        failures.append("CURRENT_STAGE.md lacks P4-S0 NO-GO/STOP record")
    if "P4-S0 COMPLETE" not in stage:
        failures.append("CURRENT_STAGE.md lacks P4-S0 COMPLETE status")
    checks.append("CURRENT_STAGE.md authorization stop record verified")

    if failures:
        print(f"P4-S0 VERIFY FAIL ({len(failures)} failures)")
        for f in failures:
            print(" -", f)
        return 1
    digest = hashlib.sha256(all_text.encode("utf-8")).hexdigest()[:16]
    print("P4-S0 VERIFY PASS")
    print(f"checks: {len(checks)}; docs: {len(REQUIRED)}; internal_links: {link_total}; text_sha256_prefix: {digest}")
    for c in checks:
        print(" -", c)
    return 0


if __name__ == "__main__":
    sys.exit(main())
