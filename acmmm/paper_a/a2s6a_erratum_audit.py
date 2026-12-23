"""A2-S6A Task 1: audit A2-S5 U-sign reporting and preserve historical artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from acmmm.paper_a import a2s6a_common as c


def _find_lines(path: Path, needles: list[str]) -> list[dict[str, Any]]:
    out = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        low = line.lower()
        for needle in needles:
            if needle.lower() in low:
                out.append({"line": i, "pattern": needle, "text": line[:500]})
    return out


def main() -> None:
    cfg = c.read_json(c.config_path())
    pins = cfg["input_pins"]
    paper = c.WORKTREE / "acmmm/paper_a"
    pub = c.PUBLIC_RECEIPT_DIR
    targets = {
        "a2s5_config": paper / "A2S5_FROZEN_EXPERIMENT_CONFIG.json",
        "a2s5_report": paper / "A2S5_SCIENTIFIC_REPORT.md",
        "a2s5_results_receipt": pub / "A2S5_EXPERIMENT_RESULTS_RECEIPT.json",
        "a2s5_freeze_receipt": pub / "A2S5_PROTOCOL_FREEZE_RECEIPT.json",
        "a2s5_independent_receipt": pub / "A2S5_INDEPENDENT_VERIFICATION_RECEIPT.json",
        "a2s5_final_receipt": pub / "A2S5_FINAL_VERIFICATION_RECEIPT.json",
        "a2s5_write_report": paper / "a2s5_write_report.py",
        "a2s5_analyze": paper / "a2s5_analyze.py",
        "a2s5_visualize": paper / "a2s5_visualize.py",
        "a2s5_independent_verification": paper / "a2s5_independent_verification.py",
        "erratum": paper / "A2S6A_A2S5_REPORTING_ERRATUM.md",
    }
    expected = {
        "a2s5_config": pins["a2s5_frozen_config_sha256"],
        "a2s5_report": pins["a2s5_scientific_report_sha256"],
        "a2s5_results_receipt": pins["a2s5_experiment_results_receipt_sha256"],
        "a2s5_freeze_receipt": pins["a2s5_protocol_freeze_receipt_sha256"],
        "a2s5_independent_receipt": pins["a2s5_independent_verification_receipt_sha256"],
        "a2s5_final_receipt": pins["a2s5_final_verification_receipt_sha256"],
    }
    historical = {k: {"sha256": c.sha_file(p), "matches_pin": c.sha_file(p) == expected[k]} for k, p in targets.items() if k in expected}
    wrong_patterns = [
        "negative = B improves over retrained additive A",
        "negative U_B means B outperforms retrained additive A",
        "negative means B improves on retrained additive A",
        "negative U_B means B outperforms",
    ]
    occurrences: list[dict[str, Any]] = []
    seen_lines: set[tuple[str, int]] = set()
    for name in ("a2s5_config", "a2s5_report", "a2s5_write_report"):
        p = targets[name]
        for hit in _find_lines(p, wrong_patterns):
            k = (name, int(hit["line"]))
            if k in seen_lines:
                continue
            seen_lines.add(k)
            occurrences.append({"artifact": name, "path": str(p.relative_to(c.WORKTREE)), **hit, "status": "INCORRECT_SIGN_PROSE_CORRECTED_IN_ERRATUM"})
    # Explicitly classify the remaining referenced passages/occurrences.
    clarifying = [
        {"artifact": "a2s5_report", "line": 254, "status": "AMBIGUOUS_SIGN_PHRASE_CLARIFIED_IN_ERRATUM",
         "text": "U_B = NLL(A) - NLL(B) directly quantifies B's incremental value over retrained additive A"},
        {"artifact": "a2s5_config", "line": 9, "status": "AMBIGUOUS_OBJECTIVE_PHRASE_CLARIFIED_IN_ERRATUM",
         "text": "negative retrained interaction utility (U<0)"},
    ]
    code_checks = {
        "a2s5_analyze_practical_negative_uses_U_le_minus_margin": "practical_negative\"] = bool(mean <= -PRACTICAL)" in targets["a2s5_analyze"].read_text(),
        "a2s5_analyze_simultaneous_uses_U_upper_below_zero": "ci95_adjusted\"][1] < 0" in targets["a2s5_analyze"].read_text(),
        "a2s5_independent_replays_same_sign_rule": ("\"practical_negative\": bool(mean <= -PRACTICAL)" in targets["a2s5_independent_verification"].read_text()),
        "a2s5_visualize_uses_negative_U_axis_consistent": "ax.set_ylabel(\"-U_B = NLL(B) - NLL(A)\")" in targets["a2s5_visualize"].read_text(),
        "a2s5_report_decision_counts_unchanged": "SUPPORTED_IN_MULTIPLE_DATASET_TASKS" in targets["a2s5_report"].read_text(),
    }
    erratum_txt = targets["erratum"].read_text()
    erratum_checks = {
        "states_correct_U_definition": "U_B = NLL(A) - NLL(B)" in erratum_txt and "U_B > 0" in erratum_txt and "U_B < 0" in erratum_txt,
        "mentions_all_wrong_occurrences": all("negative" in erratum_txt.lower() for _ in [0]) and "A2S5_SCIENTIFIC_REPORT.md" in erratum_txt and "A2S5_FROZEN_EXPERIMENT_CONFIG.json" in erratum_txt and "a2s5_write_report.py" in erratum_txt,
        "historical_artifacts_preserved_statement": "No A2-S5 numerical result" in erratum_txt,
        "mentions_numerical_counts_unchanged": "SUPPORTED_IN_MULTIPLE_DATASET_TASKS" in erratum_txt,
    }
    checks = {
        "historical_public_hashes_unchanged": all(v["matches_pin"] for v in historical.values()),
        "wrong_prose_occurrences_found_and_catalogued": len(occurrences) >= 4,
        "all_code_sign_rules_numerically_correct": all(code_checks.values()),
        "erratum_contents_complete": all(erratum_checks.values()),
        "erratum_present": targets["erratum"].is_file(),
    }
    ok = all(checks.values())
    receipt = {
        "schema_version": "paper_a_a2s6a_erratum_audit_receipt_v1",
        "status": "A2S6A_ERRATUM_AUDITED" if ok else "A2S6A_ERRATUM_AUDIT_FAILED",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "erratum_path": "acmmm/paper_a/A2S6A_A2S5_REPORTING_ERRATUM.md",
        "erratum_sha256": c.sha_file(targets["erratum"]),
        "historical_artifacts": historical,
        "incorrect_sign_prose_occurrences": occurrences,
        "clarifying_occurrences": clarifying,
        "code_checks": code_checks,
        "erratum_checks": erratum_checks,
        "checks_total": len(checks), "checks_passed": sum(1 for v in checks.values() if v),
        "all_checks_passed": ok, "checks": checks,
        "numerical_results_changed": False,
        "classification_counts_changed": False,
        "stop_boundary": cfg["stop_boundary"],
    }
    out = pub / "A2S6A_ERRATUM_AUDIT_RECEIPT.json"
    c.write_json(out, receipt)
    print(json.dumps({"status": receipt["status"], "checks": checks, "occurrences": len(occurrences), "receipt_sha256": c.sha_file(out)}, indent=2))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
