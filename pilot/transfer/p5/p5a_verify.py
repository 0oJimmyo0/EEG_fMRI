#!/usr/bin/env python3
"""P5-A public-safe static verification (standard library only).

Checks the eight P5-A deliverables and supporting planning arithmetic:
- required files present, no dataset payload-like files in p5/;
- internal Markdown links resolve;
- required protocol/SAP/exposure/authorization strings;
- exact-test/resource arithmetic invariants;
- privacy/signed-URL/private-identifier scan;
- CURRENT_STAGE.md P5-A complete/stop record.

Performs no network access, locked/development data access, extraction,
fitting or outcome scoring.
"""
from __future__ import annotations

import hashlib
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
P5 = ROOT / "pilot" / "transfer" / "p5"
REQUIRED = [
    "P5A_VALIDATION_STRATEGY.md",
    "P5A_LOCKED_TEST_EXPOSURE_AUDIT.md",
    "P5A_PROPOSED_INTERNAL_PROTOCOL.md",
    "P5A_STATISTICAL_ANALYSIS_PLAN.md",
    "P5A_EXTERNAL_ROLE_FEASIBILITY.md",
    "P5A_RESOURCE_PLAN.md",
    "P5A_VERIFICATION_REPORT.md",
    "P5A_SCIENTIFIC_DECISION.md",
]
FORBIDDEN_PAYLOAD_SUFFIXES = (
    ".set", ".fdt", ".nii", ".nii.gz", ".edf", ".vhdr", ".vmrk", ".eeg",
    ".mat", ".tsv", ".csv", ".bdf", ".zip", ".tar", ".gz", ".npz", ".npy",
    ".pkl",
)


def read(name: str) -> str:
    return (P5 / name).read_text(encoding="utf-8")


def check_links(name: str, text: str, failures: list[str]) -> int:
    count = 0
    for target in re.findall(r"\[[^\]]+\]\(([^)]+)\)", text):
        target = target.strip()
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        path_part = target.split("#", 1)[0]
        if not path_part:
            continue
        resolved = (P5 / path_part).resolve()
        count += 1
        if not resolved.exists():
            failures.append(f"{name}: unresolved link target {target}")
    return count


def main() -> int:
    failures: list[str] = []
    checks: list[str] = []

    for name in REQUIRED:
        p = P5 / name
        if not p.is_file():
            failures.append(f"missing required deliverable {name}")
        elif p.stat().st_size == 0:
            failures.append(f"empty deliverable {name}")
    checks.append(f"required deliverables present: {len(REQUIRED)}")

    for p in P5.iterdir():
        if p.is_file() and p.name not in REQUIRED + ["p5a_verify.py"]:
            failures.append(f"unexpected file in p5 dir: {p.name}")
        if p.is_file() and p.name.endswith(FORBIDDEN_PAYLOAD_SUFFIXES):
            failures.append(f"forbidden payload-like file in p5 dir: {p.name}")
    checks.append("no dataset payload/extra files in p5 dir")

    docs = {name: read(name) for name in REQUIRED}
    link_total = sum(check_links(n, t, failures) for n, t in docs.items())
    checks.append(f"internal links checked: {link_total}")

    required_substrings = {
        "P5A_VALIDATION_STRATEGY.md": [
            "Strategy A", "Strategy B", "Strategy C", "P5-B",
            "5 locked-test", "NO-GO", "exact authorization",
            "not an independent external cohort", "P5-A stops here",
        ],
        "P5A_LOCKED_TEST_EXPOSURE_AUDIT.md": [
            "12", "15", "5", "6", "8", "development",
            "locked-test", "no committed report", "P0 role manifest",
            "dc542c4fd490ddb9304e3060a8611cabe709d2770369dbe9fcfdd4e1dc9bc120",
            "Residual limitation", "feature", "target",
        ],
        "P5A_PROPOSED_INTERNAL_PROTOCOL.md": [
            "B=1440", "B=720", "N=3", "N=9", "480", "160", "240", "80",
            "26-channel", "band_power", "pretrained_cbramod",
            "BIBD", "full-support", "rho=0.01", "training-only",
            "common-reference", "I_confirm", "discovery-informed",
            "PROPOSED ONLY", "NOT AUTHORIZED", "exact",
        ],
        "P5A_STATISTICAL_ANALYSIS_PLAN.md": [
            "n=5", "2^5 = 32", "0.03125", "0.0625", "126",
            "0.0631", "0.0510", "bootstrap", "adequate",
            "INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED",
            "PROPOSED ONLY", "no adequate",
        ],
        "P5A_EXTERNAL_ROLE_FEASIBILITY.md": [
            "16/28", "12", "sealed", "training-core", "≥10",
            "deterministic ascending", "selection", "NO-GO",
            "continuing scientific need", "attrition", "P4-S0",
        ],
        "P5A_RESOURCE_PLAN.md": [
            "354,483,104", "1,000,000,000", "5 GiB", "8 CPU-core-hours",
            "0.5 A6000", "0", "768", "1,152", "466,843,377",
            "16,190,249,905", "PROPOSED ONLY", "NOT SPENT",
        ],
        "P5A_VERIFICATION_REPORT.md": [
            "P4-S0", "p4s0_verify.py", "documentation consistency",
            "hardcoded arithmetic", "does not", "p5a_verify.py",
            "authorization", "NO-GO", "P5-A VERIFY PASS",
        ],
        "P5A_SCIENTIFIC_DECISION.md": [
            "P5-A COMPLETE", "P5-B", "NO-GO", "STOP", "n=5",
            "not an independent external cohort", "adequate-power",
            "P5-A stops here", "authorization",
        ],
    }
    def normalize(s: str) -> str:
        return re.sub(r"\s+", " ", re.sub(r"[*`_]", "", s)).lower()

    for name, needles in required_substrings.items():
        text = normalize(docs[name])
        for needle in needles:
            if normalize(needle) in text:
                continue
            failures.append(f"{name}: missing required text {needle!r}")

    # Arithmetic invariants.
    if 2 ** 5 != 32:
        failures.append("sign pattern arithmetic mismatch")
    if 1 / 32 != 0.03125 or 2 / 32 != 0.0625:
        failures.append("exact p arithmetic mismatch")
    if math.comb(9, 5) != 126:
        failures.append("bootstrap resample count mismatch")
    if 4 * 12 * 2 * 2 * 2 * 2 != 768:
        failures.append("outer fit count mismatch")
    if 4 * 12 * 2 * 2 * 2 * 3 != 1152:
        failures.append("inner partition count mismatch")
    if 8 * (5_516_104 + 38_640_000 + 154_284) != 354_483_104:
        failures.append("test raw bytes arithmetic mismatch")
    if 3 * 15 * 501 != 22_545 or 8 * 567 * 3 != 13_608:
        failures.append("feature row arithmetic mismatch")
    if 4_185_737 + 462_657_640 != 466_843_377:
        failures.append("Q0 external arithmetic mismatch")
    comps = [462_657_640, 14_097_536_000, 11_620, 1_612_866_489,
             4_964, 80_060, 15_140_077, 1_953_055]
    if sum(comps) != 16_190_249_905:
        failures.append("Q1 external arithmetic mismatch")
    if sum(comps) + 16_201_233_574 != 32_391_483_479:
        failures.append("Q1+ECON arithmetic mismatch")
    checks.append("planning/exact-test/resource arithmetic invariants verified")

    all_text = "\n".join(docs.values())
    if re.search(r"\bsub-\d{2,3}\b", all_text):
        failures.append("participant-level numeric sub-* identifier found in P5-A docs")
    for pat in [r"versionId=", r"X-Amz-", r"ghp_[A-Za-z0-9]", r"password\s*[:=]",
                r"BEGIN PRIVATE KEY"]:
        if re.search(pat, all_text, flags=re.I):
            failures.append(f"forbidden sensitive/provider-url pattern found: {pat}")
    checks.append("privacy/signed-URL scan clean")

    stage = (ROOT / "CURRENT_STAGE.md").read_text(encoding="utf-8")
    if "P5-A COMPLETE" not in stage or "STOP after P5-A" not in stage:
        failures.append("CURRENT_STAGE.md lacks P5-A COMPLETE/STOP after P5-A record")
    if "P4-S0" not in stage or "NO-GO" not in stage:
        failures.append("CURRENT_STAGE.md lacks preserved P4-S0 NO-GO record")
    checks.append("CURRENT_STAGE.md P5-A stop/preservation record verified")

    if failures:
        print(f"P5-A VERIFY FAIL ({len(failures)} failures)")
        for f in failures:
            print(" -", f)
        return 1
    digest = hashlib.sha256(all_text.encode("utf-8")).hexdigest()[:16]
    print("P5-A VERIFY PASS")
    print(f"checks: {len(checks)}; docs: {len(REQUIRED)}; internal_links: {link_total}; text_sha256_prefix: {digest}")
    for c in checks:
        print(" -", c)
    return 0


if __name__ == "__main__":
    sys.exit(main())
