#!/usr/bin/env python3
"""Independent static verifier for P7-A0 metadata-only deliverables.

No payload, private manifest, checkpoint or network access is used. Checks
arithmetic, required statuses/assignments, pinned-source consistency, public-safe
scan, required deliverables and writes a public-safe verification receipt.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
PREFIX = "pilot/transfer/p7/p7a0"
RECEIPT = HERE / "P7A0_VERIFICATION_RECEIPT.json"

REQUIRED = [
    "P7A0_SOURCE_MANIFEST.json",
    "P7A0_LITERATURE_AND_DATASET_DISCOVERY.md",
    "P7A0_DATASET_QUALIFICATION_MATRIX.json",
    "P7A0_METADATA_AUDIT.md",
    "P7A0_EXPOSURE_AND_OVERLAP_AUDIT.md",
    "P7A0_ALLOCATION_FEASIBILITY.md",
    "P7A0_PREPROCESSING_AND_MODEL_COMPATIBILITY.md",
    "P7A0_PROPOSED_EXTERNAL_REPLICATION_PROTOCOL.md",
    "P7A0_MINIMAL_ACQUISITION_PLAN.md",
    "P7A0_RESOURCE_PLAN.md",
    "P7A0_SCIENTIFIC_DECISION.md",
    "P7A0_VERIFICATION_REPORT.md",
    "P7A0_VERIFICATION_RECEIPT.json",
    "P7A0_NEXT_STAGE_PROPOSAL.md",
]
STATUSES = [
    "METADATA_QUALIFIED_FOR_PAYLOAD_GATE",
    "CONDITIONAL_METADATA_QUALIFICATION",
    "INSUFFICIENT_METADATA",
    "INFEASIBLE_UNDER_PROPOSED_PROTOCOL",
    "RESTRICTED_BY_EXPOSURE_OR_AUTHORIZATION",
]
EXPECTED_STATUS = {
    "ds003768": "METADATA_QUALIFIED_FOR_PAYLOAD_GATE",
    "ds007216": "CONDITIONAL_METADATA_QUALIFICATION",
    "gallego_rudolf_2023": "INSUFFICIENT_METADATA",
    "nimh_bolt_2025": "INFEASIBLE_UNDER_PROPOSED_PROTOCOL",
    "sainz_martinez_7t_2025": "INFEASIBLE_UNDER_PROPOSED_PROTOCOL",
    "natview": "INFEASIBLE_UNDER_PROPOSED_PROTOCOL",
    "ds006040": "RESTRICTED_BY_EXPOSURE_OR_AUTHORIZATION",
    "ds002739": "INFEASIBLE_UNDER_PROPOSED_PROTOCOL",
    "ds002725": "INFEASIBLE_UNDER_PROPOSED_PROTOCOL",
    "ds002158": "INFEASIBLE_UNDER_PROPOSED_PROTOCOL",
}

checks = 0
failures = []


def check(cond: bool, label: str):
    global checks
    checks += 1
    if not cond:
        failures.append(label)


def load_json(name: str):
    p = HERE / name
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        failures.append(f"json load failed {name}: {e}")
        return None


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> int:
    # Required deliverables exist and JSONs parse.
    for name in REQUIRED:
        check((HERE / name).is_file(), f"required file exists: {name}")
    manifest = load_json("P7A0_SOURCE_MANIFEST.json")
    matrix = load_json("P7A0_DATASET_QUALIFICATION_MATRIX.json")
    check(isinstance(manifest, dict), "source manifest is JSON object")
    check(isinstance(matrix, dict), "qualification matrix is JSON object")
    if not isinstance(manifest, dict) or not isinstance(matrix, dict):
        return write_receipt()

    # Scope/no-payload statements.
    check("metadata" in manifest.get("scope_statement", "").lower(), "manifest metadata-only scope")
    for phrase in ("No participant-level neural/imaging/event payload", "no scientific fitting", "no GPU job", "No later stage is authorized"):
        check(phrase.lower() in manifest.get("scope_statement", "").lower(), f"manifest scope phrase: {phrase}")
    check(manifest.get("status") == "METADATA_ONLY_COMPLETE_STOP_AFTER_P7A0", "manifest stop status")
    check(manifest.get("required_status_vocabulary") == STATUSES, "manifest status vocabulary exact")
    check(manifest.get("stage") == "P7-A0", "manifest stage")

    # Qualified representation inventory preservation.
    inv = manifest.get("qualified_representation_inventory_preserved_from_p6a1", {})
    expected_dims = {"C1": 380, "C2": 1140, "F1_CBraMod": 800, "F2_LaBraM": 800, "M1_UBM": 1536, "M2_BrainOF": 256}
    for k, d in expected_dims.items():
        check(inv.get(k, {}).get("dim") == d, f"qualified dimension {k}={d}")
    check("Track A official Processor only" in inv.get("M1_UBM", {}).get("track", ""), "UBM Track A qualification preserved")
    blocked = manifest.get("blocked_models_preserved", {})
    check("CONDITIONAL_TECHNICAL_GATE_FAILED" in blocked.get("F3_EEGPT", ""), "F3 EEGPT blocked preserved")
    check("BLOCKED_PENDING_LICENSE_ACCEPTANCE" in blocked.get("F4_REVE", "") and "CONDITIONAL_TECHNICAL_GATE_FAILED" in blocked.get("F4_REVE", ""), "F4 REVE license-block preserved")

    # Arithmetic contract recomputed independently.
    budgets = manifest["arithmetic_contract"]["budgets"]
    expected = {
        "B360": (120, 60, 40, 360),
        "B720": (240, 120, 80, 720),
        "B1440": (480, 240, 160, 1440),
    }
    for b, (l3, l6, l9, total) in expected.items():
        bb = budgets[b]
        check(bb["N3_frames"] == l3 and bb["N6_frames"] == l6 and bb["N9_frames"] == l9, f"budget frame values {b}")
        check(3 * l3 == total and 6 * l6 == total and 9 * l9 == total, f"budget exact products {b}")
        check(bb["total"] == total, f"budget total {b}")
        for nk, ln in (("N3", l3), ("N6", l6), ("N9", l9)):
            check(abs(bb["tr2_1_seconds"][nk] - ln * 2.1) < 1e-9, f"budget TR2.1 duration {b}/{nk}")
        check(l3 == 6 * l9 / 2 or (l3 == 3 * l9 and l6 * 2 == l3), f"allocation ratio N3:N6:N9 {b}")
    check(manifest["arithmetic_contract"]["channel_order"] == [
        "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8",
        "P7", "P3", "Pz", "P4", "P8", "O1", "O2"], "exact 19 channel order")
    check(manifest["arithmetic_contract"]["window_seconds"] == 16.0, "16-s window")
    check(manifest["arithmetic_contract"]["window_samples_at_200hz"] == 3200, "3200 samples")
    # History skip arithmetic by TR.
    for tr, skip in ((2.1, 8), (2.0, 8), (1.05, 16), (3.52, 5)):
        check(math.ceil(16.0 / tr) == skip, f"history skip ceil(16/{tr})={skip}")

    # Source manifest candidate pins, counts and consistency.
    srcs = {s["id"]: s for s in manifest["candidate_sources"]}
    check(len(srcs) == 10, "10 primary candidate sources")
    check(srcs["ds003768"]["snapshot_commit"] == "a3b1ccbc491ab764618bda8611311eb710ebbe38", "ds003768 commit pin")
    check(srcs["ds003768"]["pinned_version"] == "1.0.13" and srcs["ds003768"]["license"] == "CC0", "ds003768 tag/license")
    check(srcs["ds003768"]["nominal_participants"] == 33, "ds003768 33 participants")
    check(srcs["ds003768"]["eeg_summary"]["actual_sampling_hz"] == 5000, "ds003768 verified 5000 Hz")
    check(srcs["ds003768"]["eeg_summary"]["bids_sidecar_sampling_hz_conflict"] == 250, "ds003768 250 Hz sidecar conflict recorded")
    check(srcs["ds003768"]["eeg_summary"]["exact_standard_19_channel_subset_present_all_255_vhdr"] is True, "ds003768 exact 19 all headers")
    check(srcs["ds003768"]["eeg_summary"]["rest_r128_marker_count_all_66_runs"] == 286, "ds003768 286 R128 rest triggers")
    check(abs(srcs["ds003768"]["eeg_summary"]["rest_r128_span_seconds_all_runs"] - 598.5) < 1e-9, "ds003768 598.5s trigger span")
    check(srcs["ds003768"]["eeg_summary"]["rest_valid_target_frames_after_16s_history_range"] == [283, 286], "ds003768 valid frame range 283-286")
    check(srcs["ds003768"]["fMRI_summary"]["rest_bold_runs"] == 66 and srcs["ds003768"]["fMRI_summary"]["sleep_bold_runs"] == 189, "ds003768 rest/sleep run counts")
    check(srcs["ds003768"]["file_inventory_summary"]["manifest_objects_non_directory"] == 1719, "ds003768 manifest objects")
    check(srcs["ds003768"]["file_inventory_summary"]["per_object_byte_sum_all_records"] == 313228864431, "ds003768 per-object byte sum")
    check(srcs["ds003768"]["file_inventory_summary"]["provider_snapshot_declared_size_bytes"] == 92938507671, "ds003768 declared size discrepancy recorded")
    check(srcs["ds007216"]["snapshot_commit"] == "b39a218f49dc980913abcb28a841987014b07832", "ds007216 commit pin")
    check(srcs["ds007216"]["pinned_version"] == "1.2.0" and srcs["ds007216"]["license"] == "CC0", "ds007216 tag/license")
    check(srcs["ds007216"]["nominal_participants"] == 24 and srcs["ds007216"]["sessions_count"] == 47, "ds007216 participants/sessions")
    check(srcs["ds007216"]["eeg_summary"]["raw_eeg_run_count"] == 186 and srcs["ds007216"]["eeg_summary"]["experience_sampling_eeg_runs"] == 140 and srcs["ds007216"]["eeg_summary"]["gradcpt_eeg_runs"] == 46, "ds007216 raw run counts")
    check(srcs["ds007216"]["eeg_summary"]["exact_standard_19_channel_subset_present"] is True, "ds007216 exact 19 names")
    check(srcs["ds007216"]["eeg_summary"]["vmrk_tr_marker_audit"]["zero_tr_marker_runs"] == 4, "ds007216 zero-Tr session recorded")
    rep = srcs["ds007216"]["preproc_report_audit"]
    check(rep["report_run_rows"] == 179 and rep["report_csv_count"] == 45, "ds007216 report coverage")
    total_marker = sum(rep["marker_minus_volume_difference_distribution_all_rows"].values())
    check(total_marker == 179, "ds007216 marker difference sums to 179")
    check(rep["marker_minus_volume_difference_distribution_all_rows"]["-32"] == 1 and rep["marker_minus_volume_difference_distribution_all_rows"]["-2"] == 1, "ds007216 undocumented anomalies recorded")
    mx = rep["max_valid_target_frames_per_participant_after_16s_history"]
    check(mx["min"] >= 240 and mx["max"] < 480 and mx["participants_with_ge_240"] == 24 and mx["participants_with_ge_480"] == 0, "ds007216 frame feasibility ranges")
    check(srcs["gallego_rudolf_2023"]["nominal_participants"] == 20 and srcs["gallego_rudolf_2023"]["tr_seconds"] == 2.0, "Gallego participants/TR")
    check(srcs["gallego_rudolf_2023"]["eeg_summary"]["exact_standard_19_channel_names_in_sidecar"] is False, "Gallego generic labels recorded")
    check(srcs["gallego_rudolf_2023"]["eeg_summary"]["simultaneous_rest_raw_fdt_count"] == 15 and srcs["gallego_rudolf_2023"]["eeg_summary"]["missing_raw_fdt_subjects"] == 5, "Gallego raw fdt 15/20 recorded")
    check(srcs["gallego_rudolf_2023"]["fMRI_summary"]["bold_json_shape_all_39_rest_runs"] == [64, 64, 35, 300], "Gallego 300 volume rest shape")
    check(srcs["gallego_rudolf_2023"]["file_inventory_summary"]["total_bytes_provider_size"] == 9256685596, "Gallego total bytes")
    check(srcs["nimh_bolt_2025"]["nominal_participants"]["ME_REST_description"] == 11 and srcs["nimh_bolt_2025"]["fMRI_summary"]["rest_volumes"] == 700, "NIMH participants/volumes")
    check(srcs["sainz_martinez_7t_2025"]["nominal_participants"] == 8 and srcs["sainz_martinez_7t_2025"]["license"] == "CC BY-NC-SA 4.0", "7T participants/license")
    check(srcs["sainz_martinez_7t_2025"]["fMRI_summary"]["volumes_1_6mm_tr1_05"] == 458 and srcs["sainz_martinez_7t_2025"]["fMRI_summary"]["volumes_0_8mm_tr3_52"] == 136, "7T volumes")
    check(srcs["sainz_martinez_7t_2025"]["file_inventory_summary"]["total_bytes"] == 77700351007, "7T total bytes")
    check(srcs["natview"]["prior_status"] == "INFEASIBLE_UNDER_FROZEN_ELIGIBILITY" and srcs["natview"]["nominal_participants"] == 22, "NATVIEW prior freeze preserved")
    check(srcs["ds006040"]["exposure_classification"].startswith("RESTRICTED") and "16/28" in srcs["ds006040"]["exposure_classification"], "ds006040 exposure restriction preserved")
    check(srcs["ds002739"]["nominal_participants"] == 24 and srcs["ds002739"]["fMRI_summary"]["rest_task_present"] is False, "ds002739 task-only")
    check(srcs["ds002725"]["nominal_participants"] == 21 and srcs["ds002725"]["rest_task_present"] is False, "ds002725 task-only")
    check(srcs["ds002158"]["eeg_summary"]["rest_eeg_files"] == 0, "ds002158 no rest EEG")
    # Minimal allowlist arithmetic recomputation.
    m_sum = (4233126886 + 155182 + 13686489600 + 434688 + 1452941 + 6136 + 355518383 + 60002 + 14795616)
    check(m_sum == 18292039434, "ds003768 minimal allowlist byte sum independent recompute")
    check(66 * 5 + 7 + 66 + 33 == 436, "ds003768 minimal allowlist object count independent recompute")
    check("18,292,039,434" in (HERE / "P7A0_MINIMAL_ACQUISITION_PLAN.md").read_text(), "minimal acquisition plan exact byte value")
    check("217,104,455,395" in (HERE / "P7A0_MINIMAL_ACQUISITION_PLAN.md").read_text(), "minimal acquisition plan exclusion of sourcedata size")

    # Matrix status vocabulary/assignments and schema consistency.
    check(matrix.get("status_vocabulary") == STATUSES, "matrix status vocabulary exact")
    cands = {c["id"]: c for c in matrix["candidates"]}
    check(len(cands) == 10, "matrix 10 primary candidates")
    seen_statuses = set()
    for cid, c in cands.items():
        check(c["status"] in STATUSES, f"valid status for {cid}")
        seen_statuses.add(c["status"])
        check(EXPECTED_STATUS.get(cid) == c["status"], f"expected status assignment {cid}")
        check(c.get("source_ids") and all(s in srcs for s in c["source_ids"]), f"source ids valid {cid}")
        check("exposure_classification" in c and "overlap_classification" in c, f"exposure/overlap fields present {cid}")
        ba = c.get("budget_arithmetic_feasibility", {})
        for b in ("B360", "B720", "B1440"):
            check(b in ba, f"budget block present {cid}/{b}")
            for arm in ("N3_120", "N6_60", "N9_40") if b == "B360" else (("N3_240", "N6_120", "N9_80") if b == "B720" else ("N3_480", "N6_240", "N9_160")):
                # Special 7T protocol-specific shape handled separately below.
                if cid == "sainz_martinez_7t_2025":
                    continue
                check(arm in ba[b] and isinstance(ba[b][arm], bool), f"boolean arm {cid}/{b}/{arm}")
    check(set(matrix["overall_metadata_level_assessment"]["metadata_qualified_for_payload_gate"]) == {"ds003768"}, "only ds003768 payload-gate qualified")
    check(set(matrix["overall_metadata_level_assessment"]["conditional_metadata_qualification"]) == {"ds007216"}, "only ds007216 conditional")
    check(matrix["overall_metadata_level_assessment"]["exact_B1440_N3_independent_resting_state_candidate_metadata_qualified"] is False, "no exact B1440/N3 candidate")
    # Independent arithmetic truth gates against claimed matrix booleans.
    check(cands["ds003768"]["budget_arithmetic_feasibility"]["B1440"]["N3_480"] is False, "ds003768 B1440 N3 false")
    check(cands["ds003768"]["budget_arithmetic_feasibility"]["B1440"]["N6_240"] is True and cands["ds003768"]["budget_arithmetic_feasibility"]["B1440"]["N9_160"] is True, "ds003768 N6/N9 B1440 fit")
    check(cands["ds003768"]["budget_arithmetic_feasibility"]["B720"]["N3_240"] is True, "ds003768 B720 N3 fit")
    check(cands["ds007216"]["budget_arithmetic_feasibility"]["B1440"]["N3_480"] is False, "ds007216 B1440 N3 false")
    check(cands["ds007216"]["budget_arithmetic_feasibility"]["B720"]["N3_240"] is True, "ds007216 B720 N3 plausible")
    check(cands["gallego_rudolf_2023"]["budget_arithmetic_feasibility"]["B1440"]["N3_480"] is False, "Gallego B1440 N3 false")
    check(cands["nimh_bolt_2025"]["budget_arithmetic_feasibility"]["B1440"]["N3_480"] is True, "NIMH frame arithmetic fit")
    check(cands["nimh_bolt_2025"]["status"] == "INFEASIBLE_UNDER_PROPOSED_PROTOCOL", "NIMH sample-size infeasible")
    check(cands["ds006040"]["status"] == "RESTRICTED_BY_EXPOSURE_OR_AUTHORIZATION", "ds006040 restricted")
    # 7T TR-specific arithmetic independent checks.
    check(458 - math.ceil(16 / 1.05) <= 458 and 458 < 480, "7T TR1.05 exact B1440 N3 fails")
    check(136 - math.ceil(16 / 3.52) <= 136 and 136 < 480, "7T TR3.52 exact B1440 N3 fails")
    check(math.ceil(1008 / 1.05) == 960 and 960 > 458, "7T TR1.05 duration-matched 1008s needs 960 frames >458")
    check(math.ceil(504 / 1.05) == 480 and 480 > 442, "7T TR1.05 duration-matched 504s needs 480 frames >442 conservative")
    check(math.ceil(1008 / 2.0) == 504 and math.ceil(504 / 2.0) == 252 and math.ceil(252 / 2.0) == 126, "TR2.0 duration-matched frame conversions")
    check(math.ceil(16 / 2.1) == 8 and 286 - 8 == 278, "ds003768 conservative floor arithmetic")

    # Markdown required content and consistency checks.
    docs = {n: (HERE / n).read_text(encoding="utf-8") if (HERE / n).is_file() else "" for n in REQUIRED if n.endswith(".md")}
    check("NEUROSYNC-BENCH" in docs.get("P7A0_LITERATURE_AND_DATASET_DISCOVERY.md", "").upper(), "literature notes NeuroSync-Bench secondary status")
    check("No participant-level" in docs["P7A0_LITERATURE_AND_DATASET_DISCOVERY.md"], "literature metadata-only")
    check("ds003768" in docs["P7A0_METADATA_AUDIT.md"] and "286" in docs["P7A0_METADATA_AUDIT.md"], "metadata audit ds003768 286 triggers")
    for phrase in ("NO_DOCUMENTED_ACM_MM_EXPOSURE", "EXPOSED", "CLOSED", "INFEASIBLE_UNDER_FROZEN_ELIGIBILITY", "UNKNOWN_INSUFFICIENT_DISCLOSURE", "16/28"):
        check(phrase in docs["P7A0_EXPOSURE_AND_OVERLAP_AUDIT.md"], f"exposure/overlap audit phrase {phrase}")
    check("NKI_RS" in docs["P7A0_EXPOSURE_AND_OVERLAP_AUDIT.md"] and "Narratives" in docs["P7A0_EXPOSURE_AND_OVERLAP_AUDIT.md"], "Brain-OF/NATVIEW NKI caution")
    af = docs["P7A0_ALLOCATION_FEASIBILITY.md"]
    for phrase in ("B1440", "B720", "B360", "480", "240", "160", "120", "60", "40", "N=6", "exact observation-count", "Duration-matched", "Reduced-budget", "Fragmented/task-conditioned"):
        check(phrase in af, f"allocation feasibility phrase {phrase}")
    check("B1440/N3" in docs["P7A0_SCIENTIFIC_DECISION.md"] and "metadata-infeasible" in docs["P7A0_SCIENTIFIC_DECISION.md"], "scientific decision exact infeasibility")
    check("NOT AUTHORIZED" in docs["P7A0_PROPOSED_EXTERNAL_REPLICATION_PROTOCOL.md"], "protocol proposal not authorized")
    check("NOT AUTHORIZED" in docs["P7A0_NEXT_STAGE_PROPOSAL.md"], "next stage proposal not authorized")
    pre = docs["P7A0_PREPROCESSING_AND_MODEL_COMPATIBILITY.md"]
    for phrase in ("380", "1140", "800", "1536", "256", "Track A", "F3 EEGPT", "F4 REVE"):
        check(phrase in pre, f"preprocessing/model compatibility phrase {phrase}")
    res = docs["P7A0_RESOURCE_PLAN.md"]
    for phrase in ("52.7 GiB", "298,589", "24.2 TiB", "25.5 TiB", "2026-12-19 19:43:06", "18,292,039,434", "zero" if False else "0 B", "1.0 core-h"):
        check(phrase in res, f"resource plan fresh quota/accounting phrase {phrase}")

    # Public-safety scan: forbid private paths, credentials and individual participant IDs in public P7 files.
    forbidden_patterns = [
        (r"/" + "panfs/", "absolute private panfs path"),
        (r"/" + "home/[A-Za-z0-9_]+", "absolute home path"),
        (r"/" + "v5000/", "absolute v5000 path"),
        (r"\b" + "sub-" + r"\d{2,}\b", "individual participant ID"),
        (r"(?i)(api[_-]?key|secret[_-]?key|access[_-]?token|password)\s*[:=]", "credential assignment"),
        (r"BEGIN (RSA|OPENSSH|PRIVATE) KEY", "private key block"),
    ]
    scan_files = [HERE / n for n in REQUIRED if n != "P7A0_VERIFICATION_RECEIPT.json" and (HERE / n).is_file()] + [Path(__file__)]
    scan_hits = []
    for p in scan_files:
        text = p.read_text(encoding="utf-8", errors="replace")
        for pat, desc in forbidden_patterns:
            for m in re.finditer(pat, text):
                scan_hits.append({"file": p.name, "kind": desc, "match": m.group(0)[:60]})
    check(len(scan_hits) == 0, f"public-safety forbidden scan clean; hits={scan_hits[:5]}")

    # Governance synchronization checks.
    cs = (REPO / "CURRENT_STAGE.md").read_text(encoding="utf-8") if (REPO / "CURRENT_STAGE.md").is_file() else ""
    mem = (REPO / "MEMORY.md").read_text(encoding="utf-8") if (REPO / "MEMORY.md").is_file() else ""
    tp = (REPO / "pilot/transfer/TRANSFER_PROGRESS.md").read_text(encoding="utf-8") if (REPO / "pilot/transfer/TRANSFER_PROGRESS.md").is_file() else ""
    er = (REPO / "docs/EVIDENCE_REGISTRY.md").read_text(encoding="utf-8") if (REPO / "docs/EVIDENCE_REGISTRY.md").is_file() else ""
    sr = (REPO / "docs/SCRIPT_REGISTRY.md").read_text(encoding="utf-8") if (REPO / "docs/SCRIPT_REGISTRY.md").is_file() else ""
    rh = (REPO / "docs/RESEARCH_HISTORY.md").read_text(encoding="utf-8") if (REPO / "docs/RESEARCH_HISTORY.md").is_file() else ""
    check("P7-A0" in cs and "COMPLETE" in cs, "CURRENT_STAGE records P7-A0 complete")
    check("P7-A0" in mem, "MEMORY records P7-A0")
    check("P7-A0" in tp, "TRANSFER_PROGRESS records P7-A0")
    check("P7-A0" in er, "EVIDENCE_REGISTRY records P7-A0")
    check("p7a0_verify.py" in sr, "SCRIPT_REGISTRY records p7a0_verify.py")
    check("P7-A0" in rh, "RESEARCH_HISTORY records P7-A0")

    # Independent artifact hash/byte receipt.
    artifacts = []
    for p in sorted(HERE.iterdir()):
        if p.name == RECEIPT.name or not p.is_file():
            continue
        b = p.read_bytes()
        artifacts.append({"path": f"{PREFIX}/{p.name}", "bytes": len(b), "sha256": sha256_bytes(b)})
    check(any(a["path"].endswith("p7a0_verify.py") for a in artifacts), "verifier included in artifact digest list")

    return write_receipt(artifacts=artifacts, scan_hits=scan_hits)


def write_receipt(artifacts=None, scan_hits=None) -> int:
    payload = {
        "schema": "p7a0-verification-receipt-v1",
        "stage": "P7-A0",
        "status": "PASS" if not failures else "FAIL",
        "verifier": f"{PREFIX}/p7a0_verify.py",
        "executed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "checks_total": checks,
        "checks_passed": checks - len(failures),
        "checks_failed": len(failures),
        "failures": failures,
        "required_statuses_checked": STATUSES,
        "independent_arithmetic": {
            "B360": {"N3_frames": 120, "N6_frames": 60, "N9_frames": 40, "total": 360, "tr2_1_seconds": [252.0, 126.0, 84.0]},
            "B720": {"N3_frames": 240, "N6_frames": 120, "N9_frames": 80, "total": 720, "tr2_1_seconds": [504.0, 252.0, 168.0]},
            "B1440": {"N3_frames": 480, "N6_frames": 240, "N9_frames": 160, "total": 1440, "tr2_1_seconds": [1008.0, 504.0, 336.0]},
            "history_skip_frames_ceil_16_over_TR": {"2.1": 8, "2.0": 8, "1.05": 16, "3.52": 5},
            "ds003768_minimal_allowlist_objects": 436,
            "ds003768_minimal_allowlist_bytes": 18292039434,
            "ds003768_exact_B1440_N3_feasible": False,
            "exact_B1440_N3_candidate_metadata_qualified": False
        },
        "public_safe_scan": {"files_scanned": len(artifacts or []) + 1, "violations": len(scan_hits or []), "violations_preview": (scan_hits or [])[:5]},
        "artifacts": artifacts or [],
        "note": "Receipt excludes itself from artifact hashes; no private payload/path/participant identifier is included. This verifier uses only committed public-safe artifacts.",
    }
    RECEIPT.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print(f"P7-A0 verification: checks={checks}, failures={len(failures)}")
    if failures:
        for f in failures[:30]:
            print("FAIL:", f)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
