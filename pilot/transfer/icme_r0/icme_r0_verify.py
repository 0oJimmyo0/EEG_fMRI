#!/usr/bin/env python3
"""Independent public-safe verifier for ICME-R0 deliverables.

No network access, no participant payload access, no private outcome access,
no model fitting/scoring. Recomputes:
- dataset support/budget arithmetic under Protocol V2 AAS (32,32), distributed
  preprocessed-EEG (no own AAS edge), and historical (4,4) reference;
- P1/P2/P3/P4-B0/P5-B1/P6-B1/P6-C/P6-D-A headline metrics from committed
  public-safe JSON artifacts (signs, denominators/structure, participant counts,
  aggregation, montage separation, uncertainty);
- required deliverable presence/content, CSV integrity, historical artifact
  hashes, allowed git changes, public-safety scan, and ICME-R0 resource use.

Writes ICME_R0_VERIFICATION_RECEIPT.json next to this script.
"""
import csv
import hashlib
import itertools
import json
import math
import re
import statistics
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
START_WALL = time.time()
START_CPU = time.process_time()

CHECKS = []
FAILURES = []
CATEGORY_COUNTS = Counter()
RECOMP = {}


def check(name, cond, detail="", category="general"):
    ok = bool(cond)
    CHECKS.append({"name": name, "passed": ok, "detail": str(detail)[:800], "category": category})
    CATEGORY_COUNTS[category] += 1
    if not ok:
        FAILURES.append({"name": name, "detail": str(detail)[:800], "category": category})
    return ok


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(rel):
    return json.loads((REPO / rel).read_text(encoding="utf-8"))


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def fmt(x):
    return f"{x:.12g}"


def parse_leading_int(s):
    m = re.search(r"-?\d+", str(s))
    return int(m.group(0)) if m else None


def mean(xs):
    return math.fsum(xs) / len(xs)


def sample_sd(xs):
    m = mean(xs)
    return math.sqrt(math.fsum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def signflip_exact(xs):
    """Return one-sided/two-sided extreme counts over all 2^n sign patterns."""
    n = len(xs)
    obs = math.fsum(xs)
    obs_abs = abs(obs)
    one = 0
    two = 0
    for signs in itertools.product((1, -1), repeat=n):
        s = math.fsum(sg * x for sg, x in zip(signs, xs))
        if s <= obs + 1e-12:
            one += 1
        if abs(s) >= obs_abs - 1e-12:
            two += 1
    return one, two, 2 ** n


# ------------------------- deliverable checks -------------------------
required = [
    "ASSET_INVENTORY.md",
    "REVIEWER_CHECKLIST.md",
    "VERIFIED_EVIDENCE_TABLE.csv",
    "DATASET_FEASIBILITY_MATRIX.csv",
    "BUDGET_SUPPORT_ARITHMETIC.md",
    "RESOURCE_ESTIMATES.md",
    "MULTICLARID_TECHNICAL_PREREQUISITES.md",
    "icme_r0_verify.py",
]
for f in required:
    p = HERE / f
    check(f"deliverable_exists_nonempty::{f}", p.is_file() and p.stat().st_size > 0,
          f"bytes={p.stat().st_size if p.is_file() else 'missing'}", "deliverable")

try:
    inventory = (HERE / "ASSET_INVENTORY.md").read_text(encoding="utf-8")
    checklist = (HERE / "REVIEWER_CHECKLIST.md").read_text(encoding="utf-8")
    budget_md = (HERE / "BUDGET_SUPPORT_ARITHMETIC.md").read_text(encoding="utf-8")
    resource_md = (HERE / "RESOURCE_ESTIMATES.md").read_text(encoding="utf-8")
    clarid_md = (HERE / "MULTICLARID_TECHNICAL_PREREQUISITES.md").read_text(encoding="utf-8")
except Exception as e:
    inventory = checklist = budget_md = resource_md = clarid_md = ""
    check("deliverable_markdown_readable", False, repr(e), "deliverable")

for phrase in [
    "PHYSICALLY PRESENT", "HISTORICALLY DOCUMENTED", "INCOMPLETE", "UNAVAILABLE",
    "RESTRICTED", "FreeSurfer license", "ABSENT/UNREADABLE", "accre_storage",
    "CBraMod", "LaBraM", "ds005795", "ds003768", "Charité", "ATR", "NATVIEW",
    "ds006040", "LEMON", "0.837 GB" if False else "836,738,141",
]:
    check("inventory_contains::" + phrase, phrase in inventory, "", "deliverable")

checklist_items = [
    "1. Novelty", "2. Independent dataset generalization", "3. Participant-level statistical power",
    "4. Temporal redundancy and effective sample size", "5. Readout complexity and regularization",
    "6. Pretraining versus architecture", "7. NMSE, correlation and R² disagreement",
    "8. Cross-dataset preprocessing comparability", "9. Practical allocation implications",
    "10. N3/N6/N9 and budget sensitivity", "11. Multiplicity and selective reporting",
    "12. Observation budget versus acquisition cost", "13. Reproducibility and implementation fidelity",
]
for item in checklist_items:
    check("checklist_item::" + item, item in checklist, "", "deliverable")
for phrase in [
    "P3", "P5", "P6", "P6-C", "P6-D-A", "0.02318298", "-0.039104",
    "26-channel", "19-channel", "combined AAS+`ssp_rank2`", "TECHNICAL_NO_GO",
    "NO-GO", "INFEASIBLE", "researcher-owned", "no p/FWER gate",
]:
    check("checklist_contains::" + phrase, phrase in checklist, "", "deliverable")

for phrase in [
    "max_support_frames", "min_V_for_support", "ceil(16 / t_r)", "32,32", "4,4",
    "588", "228", "292", "214", "118", "FAIL(-12)", "FAIL(-2)", "FAIL(-9)",
    "Duration-matched", "S = 501", "distributed author-preprocessed EEG",
]:
    check("budget_md_contains::" + phrase, phrase in budget_md, "", "deliverable")

for phrase in [
    "Measured historical anchors", "6,887,944,978", "3,680,911,050", "300 CPU-h",
    "100 GB", "no payload", "No payload acquisition", "Peak storage", "Additional acquisition",
]:
    check("resource_md_contains::" + phrase, phrase in resource_md, "", "deliverable")

for phrase in [
    "edge = 0 TRs", "292", "228", "509", "B720", "B360", "S=501", "FreeSurfer license",
    "unverified", "NONE YET", "not authorized", "19-channel ordered", "EEGReference = `Unknown`",
]:
    check("multiclarid_md_contains::" + phrase, phrase in clarid_md, "", "deliverable")

# ------------------------- evidence table checks -------------------------
try:
    with open(HERE / "VERIFIED_EVIDENCE_TABLE.csv", newline="", encoding="utf-8") as f:
        ev_rows = list(csv.DictReader(f))
        ev_cols = f.seek(0) or None
    with open(HERE / "VERIFIED_EVIDENCE_TABLE.csv", newline="", encoding="utf-8") as f:
        ev_header = next(csv.reader(f))
    expected_ev_cols = ["evidence_id", "stage", "status_or_decision", "scope", "artifact_path",
                        "metric", "value", "unit", "denominator_or_comparison", "participant_count",
                        "aggregation", "montage_or_preprocessing", "uncertainty_or_gate",
                        "sign_convention", "verification"]
    check("evidence_csv_columns", ev_header == expected_ev_cols, str(ev_header), "evidence_csv")
    check("evidence_csv_rows_ge_50", len(ev_rows) >= 50, str(len(ev_rows)), "evidence_csv")
    ev_empty = [(r.get("evidence_id"), c) for r in ev_rows for c in expected_ev_cols if not r.get(c)]
    check("evidence_csv_no_empty_cells", not ev_empty, str(ev_empty[:5]), "evidence_csv")
    bad_paths = []
    for r in ev_rows:
        ap = r.get("artifact_path", "")
        if ap and not (REPO / ap).exists():
            bad_paths.append((r.get("evidence_id"), ap))
    check("evidence_csv_artifact_paths_exist", not bad_paths, str(bad_paths[:5]), "evidence_csv")
    ev_by_id = {r["evidence_id"]: r for r in ev_rows}
    check("evidence_csv_unique_ids", len(ev_by_id) == len(ev_rows), f"{len(ev_by_id)}/{len(ev_rows)}", "evidence_csv")
except Exception as e:
    ev_rows = []
    ev_by_id = {}
    check("evidence_csv_readable", False, repr(e), "evidence_csv")

# ------------------------- feasibility matrix checks -------------------------
try:
    with open(HERE / "DATASET_FEASIBILITY_MATRIX.csv", newline="", encoding="utf-8") as f:
        m_rows = list(csv.DictReader(f))
    with open(HERE / "DATASET_FEASIBILITY_MATRIX.csv", newline="", encoding="utf-8") as f:
        m_cols = next(csv.reader(f))
    check("matrix_columns_54", len(m_cols) == 54, str(len(m_cols)), "matrix")
    check("matrix_rows_7", len(m_rows) == 7, str(len(m_rows)), "matrix")
    m_by = {r["dataset_id"]: r for r in m_rows}
    expected_ids = ["NeuroBOLT-REF", "ds005795", "ds003768", "EBRAINS-10.25493/rsfp-ps6",
                    "ATR-atr-EfP-2025", "NATVIEW-INDI", "ds006040"]
    check("matrix_required_ids", all(x in m_by for x in expected_ids), str(list(m_by)), "matrix")
    m_empty = [(r["dataset_id"], c) for r in m_rows for c in m_cols if not r.get(c)]
    check("matrix_no_empty_cells", not m_empty, str(m_empty[:5]), "matrix")

    budgets = [1440, 720, 360]
    Ns = [3, 6, 9]
    L = {(1440, 3): 480, (1440, 6): 240, (1440, 9): 160,
         (720, 3): 240, (720, 6): 120, (720, 9): 80,
         (360, 3): 120, (360, 6): 60, (360, 9): 40}

    def status_of(maxsup, l):
        d = maxsup - l
        return f"FIT(+{d})" if d >= 0 else f"FAIL({d})"

    def verify_status_row(row, col_suffix, maxsup, track_name):
        mism = []
        for b in budgets:
            for n in Ns:
                col = f"b{b}_n{n}_{col_suffix}"
                exp = status_of(maxsup, L[(b, n)])
                if row[col] != exp:
                    mism.append((col, row[col], exp))
        check(f"matrix_statuses::{row['dataset_id']}::{track_name}", not mism, str(mism[:5]), "matrix")

    # NeuroBOLT reference
    r = m_by["NeuroBOLT-REF"]
    check("neurobolt_support_501", parse_leading_int(r["max_support_preprocessed_no_aas_frames"]) == 501 and "501" in r["max_support_historical4_frames"], r["max_support_preprocessed_no_aas_frames"], "matrix")
    verify_status_row(r, "no_aas", 501, "frozen_reference")
    check("neurobolt_aas_na", all(r[f"b{b}_n{n}_aas32"] == "N/A_reference" for b in budgets for n in Ns) and r["max_support_aas32_frames"] == "N/A_reference", "", "matrix")
    check("neurobolt_training_only_roles", "12 training participants / 15 scans usable" in r["documented_available_participants"] and "CLOSED" in r["documented_available_participants"] and "EXPOSED" in r["documented_available_participants"], "", "matrix")

    # Charite
    r = m_by["EBRAINS-10.25493/rsfp-ps6"]
    h = math.ceil(16 / 1.94 - 1e-12)
    max_aas = 661 - 64 - h
    check("charite_tr_history", r["tr_s"] == "1.94" and r["history_frames_16s"] == str(h), f"{r['tr_s']}/{r['history_frames_16s']}/{h}", "matrix")
    check("charite_max_support_aas32_588", parse_leading_int(r["max_support_aas32_frames"]) == max_aas == 588, r["max_support_aas32_frames"], "matrix")
    check("charite_historical4_644", parse_leading_int(r["max_support_historical4_frames"]) == 644, r["max_support_historical4_frames"], "matrix")
    check("charite_minV_slack", parse_leading_int(r["min_volumes_for_S501_aas32"]) == 574 and parse_leading_int(r["slack_S501_aas32"]) == 87, r["slack_S501_aas32"], "matrix")
    verify_status_row(r, "aas32", 588, "aas32")
    check("charite_no_aas_na", all(r[f"b{b}_n{n}_no_aas"] == "N/A_RAW_ONLY" for b in budgets for n in Ns), "", "matrix")
    check("charite_access_blocker", "EBRAINS restricted access" in r["access_state"] and "DUA" in r["access_licensing_timing_blockers"], "", "matrix")

    # MULTI-CLARID
    r = m_by["ds005795"]
    h = math.ceil(16 / 2.0 - 1e-12)
    check("multi_max_support_tracks", r["tr_s"] == "2.0" and r["history_frames_16s"] == str(h) and parse_leading_int(r["max_support_preprocessed_no_aas_frames"]) == 300 - h == 292 and parse_leading_int(r["max_support_aas32_frames"]) == 300 - 64 - h == 228 and parse_leading_int(r["max_support_historical4_frames"]) == 300 - 8 - h == 284, r["max_support_preprocessed_no_aas_frames"], "matrix")
    check("multi_minV_slack", parse_leading_int(r["min_volumes_for_S501_preprocessed_no_aas"]) == 509 and parse_leading_int(r["min_volumes_for_S501_aas32"]) == 573 and parse_leading_int(r["slack_S501_preprocessed_no_aas"]) == -209 and parse_leading_int(r["slack_S501_aas32"]) == -273, r["slack_S501_aas32"], "matrix")
    verify_status_row(r, "no_aas", 292, "preprocessed_no_aas")
    verify_status_row(r, "aas32", 228, "raw_aas32")
    check("multi_key_flips", r["b1440_n3_no_aas"] == "FAIL(-188)" and r["b1440_n6_no_aas"] == "FIT(+52)" and r["b720_n3_no_aas"] == "FIT(+52)" and r["b1440_n6_aas32"] == "FAIL(-12)" and r["b720_n3_aas32"] == "FAIL(-12)", "", "matrix")
    check("multi_distributed_vs_raw", "No for distributed preprocessed track" in r["raw_requires_aas_protocol_v2"] and "32,32 if raw track" in r["aas_window_before_after"] and "CC0" in r["license"], "", "matrix")

    # ds003768
    r = m_by["ds003768"]
    h = math.ceil(16 / 2.1 - 1e-12)
    check("ds003768_support_tracks", r["tr_s"] == "2.1" and r["history_frames_16s"] == str(h) and parse_leading_int(r["max_support_aas32_frames"]) == 286 - 64 - h == 214 and parse_leading_int(r["max_support_historical4_frames"]) == 286 - 8 - h == 270, r["max_support_aas32_frames"], "matrix")
    check("ds003768_minV_slack", parse_leading_int(r["min_volumes_for_S501_aas32"]) == 573 and parse_leading_int(r["slack_S501_aas32"]) == -287, r["slack_S501_aas32"], "matrix")
    verify_status_row(r, "aas32", 214, "aas32")
    check("ds003768_key_flips", r["b1440_n6_aas32"] == "FAIL(-26)" and r["b720_n3_aas32"] == "FAIL(-26)" and r["b1440_n9_aas32"] == "FIT(+54)" and r["b360_n3_aas32"] == "FIT(+94)", "", "matrix")
    check("ds003768_no_go_and_exposure", "TECHNICAL_NO_GO" in r["access_state"] and "3 pilots exposed" in r["documented_available_participants"] and "115/0/238" in r["support_S501_contract"], "", "matrix")

    # ATR
    r = m_by["ATR-atr-EfP-2025"]
    h_p = math.ceil(16 / 0.8 - 1e-12)
    h_v = math.ceil(16 / 2.5 - 1e-12)
    prisma_max = 694 - 64 - h_p
    verio_max = 222 - 64 - h_v
    check("atr_history_and_support", f"{h_p} (Prisma" in r["history_frames_16s"] and "7 (Verio" in r["history_frames_16s"] and prisma_max == 610 and verio_max == 151 and "610 (Prisma" in r["max_support_aas32_frames"] and "151 (Verio" in r["max_support_aas32_frames"], r["max_support_aas32_frames"], "matrix")
    check("atr_minV_slack", "585 (Prisma)" in r["min_volumes_for_S501_aas32"] and "572 (Verio)" in r["min_volumes_for_S501_aas32"] and "109 (Prisma)" in r["slack_S501_aas32"] and "-350 (Verio)" in r["slack_S501_aas32"], r["slack_S501_aas32"], "matrix")
    mism = []
    for b in budgets:
        for n in Ns:
            col = f"b{b}_n{n}_aas32"
            exp = f"Prisma:{status_of(prisma_max, L[(b, n)])}; Verio:{status_of(verio_max, L[(b, n)])}"
            if r[col] != exp:
                mism.append((col, r[col], exp))
    check("atr_statuses_prisma_verio", not mism, str(mism[:5]), "matrix")
    check("atr_key_verio_flip", "Verio:FAIL(-9)" in r["b1440_n9_aas32"] and "Verio:FIT(+31)" in r["b720_n6_aas32"] and "Prisma:FIT(+130)" in r["b1440_n3_aas32"], r["b1440_n9_aas32"], "matrix")
    check("atr_noncommercial_application", "noncommercial" in r["license"] and "registration" in r["access_state"].lower(), "", "matrix")

    # NATVIEW
    r = m_by["NATVIEW-INDI"]
    check("natview_excluded_all_tracks", all(r[f"b{b}_n{n}_no_aas"] == "EXCLUDED_FROZEN_ELIGIBILITY_FAILURE" and r[f"b{b}_n{n}_aas32"] == "EXCLUDED_FROZEN_ELIGIBILITY_FAILURE" for b in budgets for n in Ns) and "EXCLUDED" in r["role_or_priority"], "", "matrix")
    check("natview_frozen_infeasibility", "0/22" in r["documented_available_participants"] and "163" in r["max_support_preprocessed_no_aas_frames"] and "P4-R INFEASIBLE" in r["support_S501_contract"], "", "matrix")

    # ds006040
    r = m_by["ds006040"]
    h = math.ceil(16 / 2.0 - 1e-12)
    check("ds006040_support_tracks", r["tr_s"] == "2.0" and parse_leading_int(r["max_support_aas32_frames"]) == 190 - 64 - h == 118 and parse_leading_int(r["max_support_historical4_frames"]) == 190 - 8 - h == 174, r["max_support_aas32_frames"], "matrix")
    check("ds006040_minV_slack", parse_leading_int(r["min_volumes_for_S501_aas32"]) == 573 and parse_leading_int(r["slack_S501_aas32"]) == -383, r["slack_S501_aas32"], "matrix")
    verify_status_row(r, "aas32", 118, "aas32")
    check("ds006040_key_flips", r["b1440_n9_aas32"] == "FAIL(-42)" and r["b720_n6_aas32"] == "FAIL(-2)" and r["b360_n3_aas32"] == "FAIL(-2)" and r["b720_n9_aas32"] == "FIT(+38)", "", "matrix")
    check("ds006040_exposure_no_go", "16/28 exposed" in r["documented_available_participants"] and "12 sealed/unavailable" in r["documented_available_participants"] and "NO-GO" in r["access_licensing_timing_blockers"], "", "matrix")
    check("matrix_no_historical_4_4_as_current_raw",
          all("historical" in m_by[x]["max_support_historical4_frames"].lower() for x in ["EBRAINS-10.25493/rsfp-ps6", "ATR-atr-EfP-2025", "ds003768", "ds006040"])
          and parse_leading_int(m_by["EBRAINS-10.25493/rsfp-ps6"]["max_support_aas32_frames"]) == 588
          and parse_leading_int(m_by["ds003768"]["max_support_aas32_frames"]) == 214,
          "", "matrix")
except Exception as e:
    check("matrix_readable_and_arithmetic", False, repr(e), "matrix")

# ------------------------- P3 reconstruction -------------------------
try:
    p3 = load_json("pilot/transfer/p3/P3_RESULTS.json")
    p3c = load_json("pilot/transfer/p3/P3_CONFIG.json")
    check("p3_config_contract",
          p3c["support_frame_count"] == 501 and p3c["tr_seconds"] == 2.1
          and p3c["families"] == ["band_power", "pretrained_cbramod"]
          and p3c["family_dimensions"] == {"band_power": 520, "pretrained_cbramod": 800}
          and p3c["n_participants"] == [3, 9]
          and p3c["frames_per_participant"] == {"720": {"3": 240, "9": 80}, "1440": {"3": 480, "9": 160}},
          str(p3c.get("family_dimensions")), "p3")
    check("p3_cell_count_32", len(p3["cells"]) == 32, str(len(p3["cells"])), "p3")
    max_formula_err = 0.0
    max_pmean_err = 0.0
    max_cond_mean_err = 0.0
    max_loo_err = 0.0
    max_draw_mean_err = 0.0
    max_fold_mean_err = 0.0
    form_fail = []
    pmean_fail = []
    neg_count_fail = []
    screen_fail = []
    cond_meta_fail = []
    for cid, c in p3["cells"].items():
        cond = c["conditions"]
        formula = ((cond["N9_band_power"]["primary_common_nmse"]["mean"]
                    - cond["N9_pretrained_cbramod"]["primary_common_nmse"]["mean"])
                   - (cond["N3_band_power"]["primary_common_nmse"]["mean"]
                      - cond["N3_pretrained_cbramod"]["primary_common_nmse"]["mean"]))
        err = abs(formula - c["interaction"]["interaction"])
        max_formula_err = max(max_formula_err, err)
        if err > 1e-8:
            form_fail.append((cid, formula, c["interaction"]["interaction"]))
        pl = c["interaction"]["participant_level"]
        vals = pl["values_anonymized_sorted"]
        if len(vals) != 12:
            cond_meta_fail.append((cid, "n_values", len(vals)))
        e2 = abs(mean(vals) - pl["mean"])
        max_pmean_err = max(max_pmean_err, e2)
        if e2 > 1e-8:
            pmean_fail.append((cid, e2))
        neg = sum(1 for x in vals if x < 0)
        if neg != pl["negative_count"] or pl["n"] != 12:
            neg_count_fail.append((cid, neg, pl["negative_count"], pl["n"]))
        if not (c["interaction"]["interaction"] < 0 and abs(c["interaction"]["interaction"]) >= 0.01 and neg >= 9 and c["screen_descriptive"]["pass"]):
            screen_fail.append(cid)
        loo = [(sum(vals) - x) / 11.0 for x in vals]
        loo_min, loo_max = min(loo), max(loo)
        rep_loo = c["interaction"]["leave_one_participant_out_mean"]
        max_loo_err = max(max_loo_err, abs(loo_min - rep_loo["min"]), abs(loo_max - rep_loo["max"]), abs((loo_max - loo_min) - rep_loo["range"]))
        draw_mean = mean([float(v) for v in c["interaction"]["per_draw_interaction"].values()])
        max_draw_mean_err = max(max_draw_mean_err, abs(draw_mean - c["interaction"]["interaction"]))
        fold_mean = mean([float(v) for v in c["interaction"]["per_fold_interaction"].values()])
        max_fold_mean_err = max(max_fold_mean_err, abs(fold_mean - c["interaction"]["interaction"]))
        # condition metadata and participant sorted means
        b = int(c["budget"])
        for ck, cv in cond.items():
            fam = cv["family"]
            n = cv["n_participants"]
            exp_frames = p3c["frames_per_participant"][str(b)][str(n)]
            if cv["frames_per_participant"] != exp_frames or cv["n_participants"] not in (3, 9) or cv["budget"] != b:
                cond_meta_fail.append((cid, ck, cv["frames_per_participant"], exp_frames))
            pmean = cv["primary_common_nmse"]["mean"]
            sv = cv["primary_common_nmse"]["values_anonymized_sorted"]
            if len(sv) != 12:
                cond_meta_fail.append((cid, ck, "sv_len", len(sv)))
            e3 = abs(mean(sv) - pmean)
            max_cond_mean_err = max(max_cond_mean_err, e3)
    check("p3_all_cell_interaction_formula", not form_fail, f"max_err={max_formula_err}", "p3")
    check("p3_all_cell_participant_mean", not pmean_fail, f"max_err={max_pmean_err}", "p3")
    check("p3_all_cell_negative_counts_n12", not neg_count_fail, str(neg_count_fail[:3]), "p3")
    check("p3_all_cells_negative_and_screen_pass", not screen_fail, str(screen_fail[:3]), "p3")
    check("p3_all_cell_loo_consistent", max_loo_err < 1e-8, f"max_err={max_loo_err}", "p3")
    check("p3_all_cell_draw_mean_equals_interaction", max_draw_mean_err < 1e-8, f"max_err={max_draw_mean_err}", "p3")
    check("p3_all_cell_fold_mean_equals_interaction", max_fold_mean_err < 1e-8, f"max_err={max_fold_mean_err}", "p3")
    check("p3_condition_means_and_metadata", not cond_meta_fail and max_cond_mean_err < 1e-8, f"{cond_meta_fail[:3]} max_cond_err={max_cond_mean_err}", "p3")
    negs = [c["interaction"]["participant_level"]["negative_count"] for c in p3["cells"].values()]
    ints = [c["interaction"]["interaction"] for c in p3["cells"].values()]
    draw_vals = [float(v) for c in p3["cells"].values() for v in c["interaction"]["per_draw_interaction"].values()]
    neg_draws = sum(1 for x in draw_vals if x < 0)
    check("p3_global_ranges_and_draw_fraction",
          min(negs) == 9 and max(negs) == 12 and min(ints) == -0.072831618314979 and max(ints) == -0.026640305522859398
          and len(draw_vals) == 384 and neg_draws == 380,
          f"neg={min(negs)}..{max(negs)} I={min(ints)}..{max(ints)} draws={neg_draws}/{len(draw_vals)}", "p3")
    check("p3_denominator_is_common_reference_contract",
          "common-reference" in p3c["endpoints"]["primary_metric"].lower()
          and p3["verification_note"]["participant_identifiers_removed"] is True
          and p3["verification_note"]["private_predictions_not_public"] is True,
          p3c["endpoints"]["primary_metric"], "p3")
    RECOMP["p3"] = {
        "cells": len(p3["cells"]), "I_range": [min(ints), max(ints)],
        "negative_participants_range": [min(negs), max(negs)],
        "per_draw_negative": f"{neg_draws}/384",
        "max_formula_err": max_formula_err, "max_participant_mean_err": max_pmean_err,
        "max_loo_err": max_loo_err, "max_cond_mean_err": max_cond_mean_err,
    }
except Exception as e:
    check("p3_reconstruction", False, repr(e), "p3")

# ------------------------- P5 reconstruction -------------------------
try:
    p5 = load_json("pilot/transfer/p5/P5B1_RESULTS.json")
    p5cfg = load_json("pilot/transfer/p5/P5B0Q_EVALUATION_CONFIG.json")
    p5b0 = load_json("pilot/transfer/p5/P5B0_CONFIG.json")
    check("p5_config_contract",
          p5cfg["support_frame_count"] == 501 and p5cfg["roi_count"] == 64
          and p5cfg["primary_budget"] == 1440 and p5cfg["supporting_budget"] == 720
          and p5b0["eeg_contract"]["channels"] == 26
          and p5b0["family_dimensions"] == {"band_power": 520, "pretrained_cbramod": 800}
          and p5b0["n_participants"] == [3, 9],
          str(p5b0["eeg_contract"].get("channels")), "p5")
    check("p5_flags_and_classification",
          p5["classification"]["classification"] == "INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED"
          and p5["locked_test_access"] is True and p5["one_shot"] is True
          and p5["one_shot_state_status"] == "SCORING_COMPLETE"
          and p5["adequate_power_claim"] is False and p5["external_cohort_claim"] is False
          and p5["no_retuning"] is True and p5["no_rescue_or_alternate_endpoint"] is True
          and p5["prediction_freeze_verified_before_first_target_access"] is True,
          str(p5["classification"]["classification"]), "p5")
    blocks = [("primary", p5["primary"])] + [(f"control::{k}", v) for k, v in p5["controls"].items()]
    for bname, blk in blocks:
        cm = blk["condition_nmse_mean"]
        formula = (cm["BP_N9"] - cm["PT_N9"]) - (cm["BP_N3"] - cm["PT_N3"])
        check(f"p5_formula::{bname}", close(formula, blk["interaction"], 1e-12), f"{formula} vs {blk['interaction']}", "p5")
        # condition secondary metrics equal condition mean
        csm = blk["condition_secondary_metrics"]
        cok = all(close(csm[ck]["normalized_mse"], cm[ck], 1e-12) for ck in cm)
        check(f"p5_condition_secondary_matches::{bname}", cok, "", "p5")
        vals = blk["participant_interactions_sorted"]
        pmean = mean(vals)
        check(f"p5_participant_stats::{bname}",
              len(vals) == 5 and close(pmean, blk["interaction"], 1e-12)
              and blk["negative_participant_count"] == sum(1 for x in vals if x < 0)
              and blk["participant_count"] == 5
              and close(sample_sd(vals), blk["participant_summary"]["sample_sd_df1"], 1e-10)
              and close(statistics.median(vals), blk["participant_summary"]["median"], 1e-12)
              and close(min(vals), blk["participant_summary"]["min"], 1e-15)
              and close(max(vals), blk["participant_summary"]["max"], 1e-15),
              f"mean={pmean} n={len(vals)}", "p5")
        # exact sign flip 2^5
        one, two, pat = signflip_exact(vals)
        sf = blk["exact_sign_flip"]
        check(f"p5_exact_signflip::{bname}",
              pat == 32 and sf["pattern_count"] == 32
              and sf["one_sided_count"] == one and sf["two_sided_count"] == two
              and close(sf["one_sided_p"], one / 32.0, 1e-15)
              and close(sf["two_sided_p"], two / 32.0, 1e-15)
              and close(sf["observed_mean"], pmean, 1e-12),
              f"one={one} two={two} stored={sf['one_sided_count']}/{sf['two_sided_count']}", "p5")
        # LOO, t CI, bootstrap sanity
        loo = [(sum(vals) - x) / 4.0 for x in vals]
        ps = blk["participant_summary"]
        tci = ps["t_ci95_df4_nonconfirmatory"]
        sd = sample_sd(vals)
        se = sd / math.sqrt(5)
        tcrit = tci["t_critical"]
        check(f"p5_loo_and_t_ci::{bname}",
              all(close(x, y, 1e-11) for x, y in zip(sorted(loo), sorted(ps["leave_one_participant_out_means"])))
              and close(max(loo) - min(loo), ps["leave_one_participant_out_mean_range"], 1e-11)
              and tci["df"] == 4 and close(tci["standard_error"], se, 1e-10)
              and close(tci["lower"], pmean - tcrit * se, 1e-10)
              and close(tci["upper"], pmean + tcrit * se, 1e-10),
              f"sd={sd} se={se}", "p5")
        bs = blk["participant_bootstrap_descriptive"]
        check(f"p5_bootstrap_descriptive::{bname}",
              bs["n_participants"] == 5 and bs["n_resamples"] == 10000 and bs["descriptive_only"] is True
              and min(vals) <= bs["percentile_2p5"] <= bs["mean"] <= bs["percentile_97p5"] <= max(vals)
              and bs["unique_resample_multisets_observed"] == 126 and bs["theoretical_unique_multisets"] == 126,
              str({k: bs.get(k) for k in ["mean", "percentile_2p5", "percentile_97p5"]}), "p5")
        # aggregation: per-universe and per-draw interactions average to overall
        uni_mean = mean([float(x) for x in blk["per_universe_interaction"].values()])
        draw_mean = mean([float(x) for x in blk["per_draw_interaction"].values()])
        check(f"p5_aggregation_universe_draw::{bname}",
              close(uni_mean, blk["interaction"], 1e-11) and close(draw_mean, blk["interaction"], 1e-11),
              f"univ={uni_mean} draw={draw_mean}", "p5")
        if bname == "primary":
            # per-universe condition normalized_mse average equals overall condition mean
            agg_ok = True
            max_agg_err = 0.0
            for ck in cm:
                uvals = [blk["per_universe_condition_metrics"][u][ck]["normalized_mse"] for u in ["0", "1", "2", "3"]]
                e = abs(mean(uvals) - cm[ck])
                max_agg_err = max(max_agg_err, e)
                if e > 1e-11:
                    agg_ok = False
            check("p5_per_universe_condition_aggregation", agg_ok, f"max_err={max_agg_err}", "p5")
            # target variance constant; normalized MSE differs from mse/target_variance (common-ref evaluator variance)
            tvs = [csm[ck]["target_variance"] for ck in cm]
            check("p5_denominator_structure",
                  close(tvs[0], 0.988128926289088, 1e-12) and max(tvs) - min(tvs) < 1e-12
                  and len(p5.get("reference_variances_sha256", "")) == 64
                  and all(csm[ck]["normalized_mse"] != csm[ck]["mse"] / csm[ck]["target_variance"] for ck in cm),
                  f"target_var={tvs[0]}", "p5")
    RECOMP["p5"] = {
        "primary_interaction": p5["primary"]["interaction"],
        "participant_count": 5,
        "exact_signflip_primary": {"one_sided_count": 1, "two_sided_count": 2, "patterns": 32},
        "condition_means_primary": p5["primary"]["condition_nmse_mean"],
        "classification": p5["classification"]["classification"],
    }
except Exception as e:
    check("p5_reconstruction", False, repr(e), "p5")

# ------------------------- P6-B1 reconstruction -------------------------
try:
    p6 = load_json("pilot/transfer/p6/p6b1/P6B1_SCIENTIFIC_RESULTS.json")
    p6cfg = load_json("pilot/transfer/p6/p6b1/P6B1_FULL_CONFIG.json")
    check("p6b1_config_scope",
          p6cfg["full_matrix_scope"]["cohort"] == "12 discovery participants/15 training-role scans"
          and p6cfg["full_matrix_scope"]["allocations"] == 432
          and p6cfg["full_matrix_scope"]["unique_inner_partitions"] == 100
          and p6cfg["full_matrix_scope"]["primary_ordered_19ch_families"] == ["C1", "C2", "F1", "F2", "M1", "M2"]
          and p6cfg["full_matrix_scope"]["historical_26ch_bridge_families"] == ["C1", "C2", "F1", "F2"]
          and p6cfg["full_matrix_scope"]["expected_counts"]["outer_fit_configurations"] == 20736,
          str(p6cfg["full_matrix_scope"].get("allocations")), "p6b1")
    check("p6b1_result_counts",
          len(p6["group_keys"]) == 432 and len(p6["condition_summaries"]) == 432
          and len(p6["contrasts"]) == 207 and len(p6["metric_names"]) == 13,
          f"groups={len(p6['condition_summaries'])} contrasts={len(p6['contrasts'])}", "p6b1")
    # group counts by namespace/family/arm
    gcount = Counter((g["group"], g["variant"], g["arm"]) for g in p6["group_keys"])
    check("p6b1_group_namespace_counts",
          sum(gcount.values()) == 432
          and sum(v for (grp, var, arm), v in gcount.items() if grp == "primary") == 162
          and sum(v for (grp, var, arm), v in gcount.items() if grp == "global") == 90
          and sum(v for (grp, var, arm), v in gcount.items() if grp == "bridge26") == 72
          and sum(v for (grp, var, arm), v in gcount.items() if grp == "pca") == 108,
          str(Counter({g: sum(v for (grp, _, _), v in gcount.items() if grp == g) for g in ["primary", "global", "bridge26", "pca"]})), "p6b1")
    # common-reference summary
    cr = p6["common_reference_summary"]
    check("p6b1_common_reference_denominator_structure",
          len(cr) == 4
          and all(cr[u]["evaluator_only"] is True and cr[u]["used_for_fitting_or_selection"] is False
                  and cr[u]["variance_ddof"] == 0 and cr[u]["fit_participant_count"] == 9
                  and cr[u]["support_frames"] == 501
                  and cr[u]["joined_frames"] == cr[u]["fit_scan_count"] * 501
                  and cr[u]["fit_scan_count"] in (11, 12) for u in cr)
          and p6["common_reference_fit_isolation"]["used_for_fitting_or_selection"] is False
          and p6["common_reference_fit_isolation"]["reference_variance_argument_in_fitting_functions"] is False
          and p6["common_reference_fit_isolation"]["reference_variance_persisted_in_shards"] is False,
          str({u: (cr[u]["fit_scan_count"], cr[u]["joined_frames"]) for u in cr}), "p6b1")
    # all 432 condition summaries integrity
    cond_bad = []
    for gk, cs in p6["condition_summaries"].items():
        mm = cs.get("metric_means", {})
        if len(mm) != 13 or any(not isinstance(mm[m], (int, float)) or not math.isfinite(mm[m]) for m in p6["metric_names"]):
            cond_bad.append((gk, "metrics"))
        pv = cs.get("condition_nmse_participant_values_sorted_anonymized")
        if not isinstance(pv, list) or len(pv) != 12:
            cond_bad.append((gk, "participant_values"))
        elif not close(mean(pv), cs["condition_nmse_mean"], 1e-9):
            cond_bad.append((gk, "mean"))
        if cs.get("n_participants") not in (3, 6, 9):
            cond_bad.append((gk, "n_participants"))
    check("p6b1_all_432_conditions_integrity", not cond_bad, str(cond_bad[:5]), "p6b1")
    # primary contrasts
    fam_labels = {"C2": "C2_ordered", "F1": "F1_ordered", "F2": "F2_ordered", "M1": "M1_ordered", "M2": "M2_native"}
    I_mat = {}
    contrast_rows_for_holm = []
    primary_ok = True
    primary_details = []
    for fam in ["C2", "F1", "F2", "M1", "M2"]:
        for b in [1440, 720]:
            k = f"primary|{fam}|A|B{b}"
            v = p6["contrasts"][k]
            # condition means from stored conditions
            vref, vtgt = v["variant_ref"], v["variant_target"]
            ckeys = {
                "ref_N_first": f"primary|{vref}|A|None|B{b}|N{v['N_first']}",
                "ref_N_second": f"primary|{vref}|A|None|B{b}|N{v['N_second']}",
                "target_N_first": f"primary|{vtgt}|A|None|B{b}|N{v['N_first']}",
                "target_N_second": f"primary|{vtgt}|A|None|B{b}|N{v['N_second']}",
            }
            cmeans = {kk: p6["condition_summaries"][ck]["condition_nmse_mean"] for kk, ck in ckeys.items()}
            cm_ok = all(close(cmeans[kk], v["condition_NMSE_means"][kk], 1e-11) for kk in cmeans)
            gref = cmeans["ref_N_first"] - cmeans["ref_N_second"]
            gtgt = cmeans["target_N_first"] - cmeans["target_N_second"]
            ival = gtgt - gref
            vals = v["I"]["sorted_anonymized_values"]
            stat_ok = (
                cm_ok and close(gref, v["G_ref_C1"]["mean"], 1e-10)
                and close(gtgt, v["G_target"]["mean"], 1e-10)
                and close(ival, v["I"]["mean"], 1e-10)
                and len(vals) == 12
                and close(mean(vals), v["I"]["mean"], 1e-9)
                and close(sample_sd(vals), v["I"]["sd_sample"], 1e-9)
                and v["I"]["negative_count"] == sum(1 for x in vals if x < 0)
                and v["I"]["n"] == 12
                and close(mean(v["I_fold_means_outer_u0_to_u3"]), v["I"]["mean"], 1e-9)
                and all(x < 0 for x in v["I_fold_means_outer_u0_to_u3"])
            )
            # LOO range
            loo = [(sum(vals) - x) / 11.0 for x in vals]
            stat_ok = stat_ok and close(min(loo), v["leave_one_participant_out_mean_range"][0], 1e-9) \
                and close(max(loo), v["leave_one_participant_out_mean_range"][1], 1e-9)
            # paired t CI
            tci = v["paired_t_ci95"]
            se = sample_sd(vals) / math.sqrt(12)
            tcrit = 2.200985160082949  # t_{0.975, df=11}
            stat_ok = stat_ok and close(tci["mean"], v["I"]["mean"], 1e-10) and tci["df"] == 11 and tci["n"] == 12 \
                and close(tci["se"], se, 1e-9) and close(tci["ci95"][0], mean(vals) - tcrit * se, 1e-8) \
                and close(tci["ci95"][1], mean(vals) + tcrit * se, 1e-8)
            # bootstrap descriptive sanity
            bc = v["participant_bootstrap_ci95"]
            bs_ok = bc["n_participants"] == 12 and bc["descriptive_only"] is True and bc["ci95_percentile"][0] <= v["I"]["mean"] <= bc["ci95_percentile"][1]
            stat_ok = stat_ok and bs_ok
            # per-draw values mean equals I mean
            stat_ok = stat_ok and len(v["I_per_draw_values"]) == 12 and close(mean(v["I_per_draw_values"]), v["I"]["mean"], 1e-8)
            # sign flip exact 2^12
            obs = math.fsum(vals)
            obs_abs = abs(obs)
            one = two = 0
            for signs in itertools.product((1, -1), repeat=12):
                s = math.fsum(sg * x for sg, x in zip(signs, vals))
                if s <= obs + 1e-12:
                    one += 1
                if abs(s) >= obs_abs - 1e-12:
                    two += 1
            diag_id = f"I_{fam}({b})"
            diag = next(r for r in p6["assumption_conditional_sign_flip_holm_diagnostics_not_gates"]["rows"] if r["contrast_id"] == diag_id)
            sf_ok = (diag["observed_mean"] == v["I"]["mean"] or close(diag["observed_mean"], v["I"]["mean"], 1e-12)) \
                and diag["one_sided_extreme_count_of_4096"] == one and diag["two_sided_extreme_count_of_4096"] == two \
                and close(diag["one_sided_signflip_p_arithmetic"], one / 4096.0, 1e-15) \
                and close(diag["two_sided_signflip_p_arithmetic"], two / 4096.0, 1e-15)
            stat_ok = stat_ok and sf_ok
            contrast_rows_for_holm.append((diag_id, one / 4096.0, diag["holm_stepdown_value_arithmetic"]))
            if not stat_ok:
                primary_ok = False
                primary_details.append((k, cm_ok, sf_ok))
            I_mat[(fam, b)] = v["I"]["mean"]
    check("p6b1_ten_primary_contrasts_reconstructed", primary_ok, str(primary_details[:5]), "p6b1")
    # Holm step-down over 10 contrasts with ties
    p_sorted = sorted(contrast_rows_for_holm, key=lambda x: x[1])
    m = len(p_sorted)
    holm_vals = {}
    running = 0.0
    for idx, (cid, p, stored) in enumerate(p_sorted, start=1):
        adj = min(1.0, (m - idx + 1) * p)
        running = max(running, adj)
        holm_vals[cid] = running
    holm_ok = all(close(holm_vals[cid], stored, 1e-12) for cid, p, stored in contrast_rows_for_holm)
    check("p6b1_holm_stepdown_independently_reproduced", holm_ok, str({k: (round(holm_vals[k], 6), round(next(s for i, _, s in contrast_rows_for_holm if i == k), 6)) for k in holm_vals}), "p6b1")
    # amended A1 classifications
    a1_ok = True
    a1_detail = {}
    for fam in ["C2", "F1", "F2", "M1", "M2"]:
        entry = p6["amended_A1_classifications_final"][fam]
        i1440, i720 = I_mat[(fam, 1440)], I_mat[(fam, 720)]
        v1440 = p6["contrasts"][f"primary|{fam}|A|B1440"]
        neg = v1440["I"]["negative_count"]
        folds = v1440["I_fold_means_outer_u0_to_u3"]
        criteria = {
            "c1_I_B1440_le_minus_0.01": i1440 <= -0.01,
            "c2_I_B720_lt_0": i720 < 0,
            "c3_negative_participants_B1440_ge_9_of_12": neg >= 9,
            "c4_all_four_outer_fold_mean_B1440_negative": all(x < 0 for x in folds),
            "c5_no_technical_invalidation": not entry["technical_invalidation"],
        }
        exp_label = "DISCOVERY_COHORT_SUPPORTED_EXPLORATORY" if all(criteria.values()) else "NOT_SUPPORTED_OR_TECHNICAL_INVALID"
        ok = (close(entry["I_B1440_mean"], i1440, 1e-12) and close(entry["I_B720_mean"], i720, 1e-12)
              and entry["negative_participant_count_B1440"] == neg
              and entry["criteria"] == criteria
              and entry["label"] == exp_label
              and close(mean(entry["I_B1440_participant_sorted_anonymized"]), i1440, 1e-9)
              and all(close(a, b, 1e-12) for a, b in zip(entry["B1440_outer_fold_means_u0_to_u3"], folds)))
        a1_ok = a1_ok and ok
        a1_detail[fam] = (exp_label, entry["label"])
    check("p6b1_amended_A1_criteria_recomputed", a1_ok and all(v[0] == v[1] for v in a1_detail.values()), str(a1_detail), "p6b1")
    # montage namespaces separate and expected values
    montage_targets = {
        "bridge26|C2|A|B1440": -0.030260168567964308,
        "bridge26|F1|A|B1440": -0.04243279240354744,
        "bridge26|F2|A|B1440": -0.04197813707255683,
        "global|C2|A|B1440": 0.00021199262108217987,
        "global|F1|A|B1440": -0.006286927579230041,
        "global|F2|A|B1440": -0.00608211995957586,
    }
    mon_ok = all(k in p6["contrasts"] and close(p6["contrasts"][k]["I"]["mean"], val, 1e-12) for k, val in montage_targets.items())
    mon_ok = mon_ok and all(abs(p6["contrasts"][f"primary|{fam}|A|B1440"]["I"]["mean"] - p6["contrasts"][f"bridge26|{fam}|A|B1440"]["I"]["mean"]) > 1e-6 for fam in ["C2", "F2"])
    check("p6b1_montage_separation_primary_bridge26_global", mon_ok, "", "p6b1")
    RECOMP["p6b1"] = {
        "I_means": {f"{fam}_{b}": val for (fam, b), val in I_mat.items()},
        "G_C1_1440": p6["contrasts"]["primary|C2|A|B1440"]["G_ref_C1"]["mean"],
        "G_C1_720": p6["contrasts"]["primary|C2|A|B720"]["G_ref_C1"]["mean"],
        "amend_labels": {fam: p6["amended_A1_classifications_final"][fam]["label"] for fam in ["C2", "F1", "F2", "M1", "M2"]},
        "holm_recomputed": holm_vals,
    }
except Exception as e:
    check("p6b1_reconstruction", False, repr(e), "p6b1")

# ------------------------- P6-C reconstruction -------------------------
try:
    p6c = load_json("pilot/transfer/p6/p6c/P6C_SCIENTIFIC_RESULTS.json")
    ar = p6c["analysis_results"]["architectures"]
    check("p6c_flags",
          p6c["analysis_results"]["all_seeds_reported"] == [11, 23, 47, 89, 137]
          and p6c["analysis_results"]["seed_selection_applied"] is False
          and p6c["analysis_results"]["n_60_seed_inflation_used"] is False
          and p6c["analysis_results"]["confirmatory_gate_or_fwer_claim_made"] is False
          and p6c["development_access"] is False and p6c["locked_test_access"] is False
          and len(p6c["condition_summaries"]) == 96,
          "", "p6c")
    p6c_ok = True
    p6c_vals = {}
    p6c_details = []
    for arch in ["F1", "F2"]:
        for B in ["B1440", "B720"]:
            for arm in ["A", "C"]:
                cell = ar[arch]["budgets"][B]["arms"][arm]
                bnum = int(B[1:])
                pre_n3 = p6c["condition_summaries"][f"pretrained_reused|{arch}_ordered|{arm}|None|{B}|N3"]["condition_nmse_mean"]
                pre_n9 = p6c["condition_summaries"][f"pretrained_reused|{arch}_ordered|{arm}|None|{B}|N9"]["condition_nmse_mean"]
                gpre = pre_n3 - pre_n9
                gpre_ok = close(gpre, cell["G_pretrained"]["mean"], 1e-10)
                vals_j = cell["J"]["sorted_anonymized_values"]
                seed_means = []
                seed_ok = True
                for s in [11, 23, 47, 89, 137]:
                    rn3 = p6c["condition_summaries"][f"random|{arch}_random_seed{s}|{arm}|None|{B}|N3"]["condition_nmse_mean"]
                    rn9 = p6c["condition_summaries"][f"random|{arch}_random_seed{s}|{arm}|None|{B}|N9"]["condition_nmse_mean"]
                    gs = rn3 - rn9
                    seed_means.append(gs)
                    seed_ok = seed_ok and close(gs, cell["G_random_by_seed"][str(s)]["G_random"]["mean"], 1e-10)
                    # absolute metrics check for pretrained/random common_reference_nmse
                    abs_pre = cell["absolute_metrics"]["N3"]["pretrained"]["common_reference_nmse"]["mean"]
                    abs_rand = cell["absolute_metrics"]["N3"]["random_by_seed"][str(s)]["common_reference_nmse"]["mean"]
                    seed_ok = seed_ok and close(abs_pre, pre_n3, 1e-10) and close(abs_rand, rn3, 1e-10)
                    abs_pre9 = cell["absolute_metrics"]["N9"]["pretrained"]["common_reference_nmse"]["mean"]
                    abs_rand9 = cell["absolute_metrics"]["N9"]["random_by_seed"][str(s)]["common_reference_nmse"]["mean"]
                    seed_ok = seed_ok and close(abs_pre9, pre_n9, 1e-10) and close(abs_rand9, rn9, 1e-10)
                mean_seed = mean(seed_means)
                j_expect = gpre - mean_seed
                j_stats_ok = (
                    len(vals_j) == 12 and close(mean(vals_j), cell["J"]["mean"], 1e-9)
                    and close(sample_sd(vals_j), cell["J"]["sd_sample"], 1e-9)
                    and cell["J"]["negative_count"] == sum(1 for x in vals_j if x < 0)
                    and cell["J"]["n"] == 12
                    and close(mean(cell["J_fold_means_universe0_to3"]), cell["J"]["mean"], 1e-8)
                    and close(mean(cell["J_per_draw_values"]), cell["J"]["mean"], 1e-8)
                    and close(cell["G_pretrained"]["mean"] - cell["mean_seed_G_random_participant_values"]["mean"], cell["J"]["mean"], 1e-10)
                )
                # seed J means = Gpre - Gseed
                sjm = cell["seed_J_seed_means"]
                sj_ok = len(sjm) == 5 and all(close(sjm[i], gpre - seed_means[i], 1e-9) for i in range(5))
                sj_ok = sj_ok and all(close(cell["seed_G_random_means"][i], seed_means[i], 1e-9) for i in range(5))
                # leave-one-seed-out J range from seed_J means
                loo_seed = [(sum(sjm) - sjm[i]) / 4.0 for i in range(5)]
                loo_ok = close(min(loo_seed), cell["leave_one_seed_out"]["J_loo_mean_range"][0], 1e-9) \
                    and close(max(loo_seed), cell["leave_one_seed_out"]["J_loo_mean_range"][1], 1e-9)
                ok = gpre_ok and seed_ok and j_stats_ok and sj_ok and loo_ok and close(j_expect, cell["J"]["mean"], 1e-9)
                if not ok:
                    p6c_ok = False
                    p6c_details.append((arch, B, arm, gpre_ok, seed_ok, j_stats_ok, sj_ok, loo_ok))
                p6c_vals[f"{arch}|{B}|{arm}"] = {
                    "J_mean": cell["J"]["mean"], "neg": cell["J"]["negative_count"],
                    "G_pretrained": cell["G_pretrained"]["mean"],
                }
    check("p6c_eight_cells_reconstructed", p6c_ok, str(p6c_details[:5]), "p6c")
    RECOMP["p6c"] = {
        "cells": p6c_vals,
        "all_seeds_reported": [11, 23, 47, 89, 137],
        "seed_selection_applied": False,
        "n_60_seed_inflation_used": False,
        "|J|<0.01_all": all(abs(v["J_mean"]) < 0.01 for v in p6c_vals.values()),
        "negative_cells_Negative_J": sum(1 for v in p6c_vals.values() if v["J_mean"] < 0),
    }
except Exception as e:
    check("p6c_reconstruction", False, repr(e), "p6c")

# ------------------------- P6-D-A reconstruction -------------------------
try:
    g = load_json("pilot/transfer/p6/p6d/P6DA_GEOMETRY_RESULTS.json")
    iv = load_json("pilot/transfer/p6/p6d/P6DA_INTERVENTION_RESULTS.json")
    md = g["mse_decomposition"]
    prim = md["primary_decomposition_contrasts"]
    rand = md["random_encoder_interaction_contrasts"]
    # orientation audit
    nmse_neg = raw_same = r2_agree = r_agree = 0
    disagreements = []
    for k, v in prim.items():
        inm = v["common_reference_nmse"]["I"]["mean"]
        raw = v["raw_mse"]["I"]["mean"]
        r = v["pearson_r"]["I"]["mean"]
        r2 = v["r2_eval"]["I"]["mean"]
        if inm < 0:
            nmse_neg += 1
        if (raw < 0) == (inm < 0):
            raw_same += 1
        if (-r2 < 0) == (inm < 0):
            r2_agree += 1
        if (-r < 0) == (inm < 0):
            r_agree += 1
        else:
            disagreements.append((k, inm, r, r2, raw))
    nmse_neg_r = r2_agree_r = r_agree_r = 0
    for k, v in rand.items():
        inm = v["common_reference_nmse"]["I"]["mean"]
        r = v["pearson_r"]["I"]["mean"]
        r2 = v["r2_eval"]["I"]["mean"]
        if inm < 0:
            nmse_neg_r += 1
        if (-r2 < 0) == (inm < 0):
            r2_agree_r += 1
        if (-r < 0) == (inm < 0):
            r_agree_r += 1
    orient_ok = (len(prim) == 30 and len(rand) == 40 and nmse_neg == 30 and raw_same == 30
                 and r2_agree == 30 and r_agree == 29 and len(disagreements) == 1
                 and disagreements[0][0] == "M1|C|B720"
                 and close(disagreements[0][1], -0.0023405416051670014, 1e-12)
                 and close(disagreements[0][2], -0.0016797667132862175, 1e-12)
                 and nmse_neg_r == 40 and r2_agree_r == 40 and r_agree_r == 40)
    check("p6da_metric_orientation_audit_reconstructed", orient_ok,
          f"primary nmse{nmse_neg}/raw{raw_same}/r2{r2_agree}/r{r_agree} random nmse{nmse_neg_r}/r2{r2_agree_r}/r{r_agree_r} dis={disagreements}", "p6da")
    # transductive condition changes
    ar = iv["analysis_results"]
    tvals = [v["common_reference_nmse"]["delta"]["mean"] for v in ar["transductive_condition_change_vs_baseline_ArmA"].values()]
    trans_ok = (len(tvals) == 24 and close(min(tvals), -6.39887119148382e-05, 1e-12)
                and close(max(tvals), 0.0212482551072465, 1e-12)
                and close(mean(tvals), 0.00792127469727419, 1e-12)
                and sum(1 for x in tvals if x < 0) == 1
                and sum(1 for k in ar["condition_summaries"] if k.startswith("transductive|")) == 24)
    check("p6da_transductive_changes_reconstructed", trans_ok, f"n={len(tvals)} range={min(tvals)}..{max(tvals)} mean={mean(tvals)}", "p6da")
    # UBM alternative deltas from condition summaries vs P6B1 baseline
    cs = ar["condition_summaries"]
    base = p6["condition_summaries"] if "p6" in globals() else load_json("pilot/transfer/p6/p6b1/P6B1_SCIENTIFIC_RESULTS.json")["condition_summaries"]
    pairs = [
        ("ubm_alternative|M1_ordered|A|None|B1440|N3", "primary|M1_ordered|A|None|B1440|N3"),
        ("ubm_alternative|M1_ordered|A|None|B1440|N9", "primary|M1_ordered|A|None|B1440|N9"),
        ("ubm_alternative|M1_ordered|A|None|B720|N3", "primary|M1_ordered|A|None|B720|N3"),
        ("ubm_alternative|M1_ordered|A|None|B720|N9", "primary|M1_ordered|A|None|B720|N9"),
    ]
    ud = [cs[a]["condition_nmse_mean"] - base[b]["condition_nmse_mean"] for a, b in pairs]
    # M1 interaction deltas using baseline C1 reference
    def nmse(group, var, B, N):
        key = f"{group}|{var}|A|None|B{B}|N{N}"
        return cs[key]["condition_nmse_mean"] if group == "ubm_alternative" else base[key]["condition_nmse_mean"]
    m1_delta = {}
    for B in [1440, 720]:
        g_m1_alt = nmse("ubm_alternative", "M1_ordered", B, 3) - nmse("ubm_alternative", "M1_ordered", B, 9)
        g_m1_base = nmse("primary", "M1_ordered", B, 3) - nmse("primary", "M1_ordered", B, 9)
        g_c1 = nmse("primary", "C1_ordered", B, 3) - nmse("primary", "C1_ordered", B, 9)
        m1_delta[B] = (g_m1_alt - g_c1) - (g_m1_base - g_c1)
    ubm_ok = (len(ud) == 4 and close(min(ud), 0.00032647323547507767, 1e-12)
              and close(max(ud), 0.0011378765826592918, 1e-12)
              and close(mean(ud), 0.0007320302197464101, 1e-12)
              and close(m1_delta[1440], 0.0005637745875609612, 1e-12)
              and close(m1_delta[720], -0.0005631958302778628, 1e-12)
              and sum(1 for k in cs if k.startswith("ubm_alternative|")) == 4)
    check("p6da_ubm_alternative_deltas_reconstructed", ubm_ok, f"ud={ud} m1delta={m1_delta}", "p6da")
    # geometry PR/erank/standardization
    fg = g["fit_geometry"]["representations"]
    pr_means = [mean([x["PR"]["mean"] for x in v["by_budget_N"].values()]) for v in fg.values()]
    er_means = [mean([x["entropy_erank"]["mean"] for x in v["by_budget_N"].values()]) for v in fg.values()]
    ss = g["standardization_sensitivity_scan_level"]
    geom_ok = (len(fg) == 16 and close(min(pr_means), 3.0386188522346935, 1e-9)
               and close(max(pr_means), 146.06696528996818, 1e-9)
               and close(min(er_means), 8.116294354704241, 1e-9)
               and close(max(er_means), 261.3807229994558, 1e-9)
               and close(ss["raw_PR_summary"]["mean"], 47.59008234159378, 1e-9)
               and close(ss["std_PR_summary"]["mean"], 54.31318275722853, 1e-9))
    check("p6da_geometry_and_standardization_reconstructed", geom_ok, f"PR {min(pr_means)}..{max(pr_means)} erank {min(er_means)}..{max(er_means)}", "p6da")
    # weak/constant diagnostics and scope flags
    weak_means = [v["diagnostic_summaries"]["weak_pearson_roi_count"]["mean_per_scan_roi_count"] for v in cs.values()]
    const_means = [v["diagnostic_summaries"]["constant_prediction_roi_count"]["mean_per_scan_roi_count"] for v in cs.values()]
    scope = ar["labels_and_scope"]
    diag_ok = (len(cs) == 28 and close(mean(weak_means), 9.177703373015875, 1e-9)
               and close(mean(const_means), 0.0, 1e-12)
               and scope["transductive_models"] == 4320 and scope["ubm_alternative_models"] == 192
               and scope["descriptive_only_no_confirmatory_causal_external_claim"] is True
               and scope["ubm_non_primary_non_deployable_training_only_scaler_sensitivity"] is True)
    check("p6da_diagnostics_and_scope", diag_ok, f"weak_mean={mean(weak_means)} const_mean={mean(const_means)}", "p6da")
    RECOMP["p6da"] = {
        "orientation": {"primary_nmse_neg": nmse_neg, "raw_same": raw_same, "r2_agree": r2_agree,
                        "pearson_agree": r_agree, "random_nmse_neg": nmse_neg_r,
                        "random_r2_agree": r2_agree_r, "random_pearson_agree": r_agree_r,
                        "single_disagreement": disagreements[0][0] if disagreements else None},
        "transductive": {"n": len(tvals), "min": min(tvals), "max": max(tvals), "mean": mean(tvals), "negative": 1},
        "ubm_alternative": {"min": min(ud), "max": max(ud), "mean": mean(ud), "m1_delta_B1440": m1_delta[1440], "m1_delta_B720": m1_delta[720]},
        "geometry_PR_range": [min(pr_means), max(pr_means)],
        "geometry_erank_range": [min(er_means), max(er_means)],
        "raw_PR_mean": ss["raw_PR_summary"]["mean"], "std_PR_mean": ss["std_PR_summary"]["mean"],
        "weak_pearson_roi_mean": mean(weak_means), "constant_prediction_roi_mean": mean(const_means),
    }
except Exception as e:
    check("p6da_reconstruction", False, repr(e), "p6da")

# ------------------------- P1/P2/P4 lightweight reconstruction -------------------------
try:
    p1 = load_json("pilot/transfer/p1/P1_RESULTS.json")
    p2 = load_json("pilot/transfer/p2/P2_RESULTS.json")
    p4 = load_json("pilot/transfer/p4/P4B_BRIDGE_RESULTS.json")
    ok = True
    for B in ["B1440", "B720"]:
        v = p1["primary_analysis"]["interactions"][B]
        vals = v["participant_level"]["values_anonymized_sorted"]
        ok = ok and len(vals) == 12 and close(mean(vals), v["interaction"], 1e-9) and v["participant_level"]["negative_count"] == sum(1 for x in vals if x < 0)
        v2 = p2["p2b"]["interactions"][B]
        vals2 = v2["participant_level"]["values_anonymized_sorted"]
        ok = ok and len(vals2) == 12 and close(mean(vals2), v2["interaction"], 1e-9) and v2["participant_level"]["negative_count"] == sum(1 for x in vals2 if x < 0)
    for arm, exp in [("A_selected_alpha", -0.03874953708458547), ("C_fixed_complexity", -0.005155327536705047)]:
        v = p4["interactions"][arm]
        vals = v["participant_level"]["values_anonymized_sorted"]
        ok = ok and len(vals) == 12 and close(mean(vals), v["interaction"], 1e-9) and close(v["interaction"], exp, 1e-12)
        ok = ok and v["participant_level"]["negative_count"] == sum(1 for x in vals if x < 0)
    check("p1_p2_p4b0_participant_interactions_reconstructed", ok, "", "p1_p2_p4")
    RECOMP["p1_p2_p4b0"] = {
        "P1_B1440": p1["primary_analysis"]["interactions"]["B1440"]["interaction"],
        "P1_B720": p1["primary_analysis"]["interactions"]["B720"]["interaction"],
        "P2B_B1440": p2["p2b"]["interactions"]["B1440"]["interaction"],
        "P2B_B720": p2["p2b"]["interactions"]["B720"]["interaction"],
        "P4B0_A_B360": p4["interactions"]["A_selected_alpha"]["interaction"],
        "P4B0_Cfixed_B360": p4["interactions"]["C_fixed_complexity"]["interaction"],
    }
except Exception as e:
    check("p1_p2_p4b0_reconstruction", False, repr(e), "p1_p2_p4")

# ------------------------- evidence CSV value consistency -------------------------
try:
    def ev_float(eid):
        return float(ev_by_id[eid]["value"])

    csv_ok = True
    csv_details = []
    p1 = load_json("pilot/transfer/p1/P1_RESULTS.json")
    p2 = load_json("pilot/transfer/p2/P2_RESULTS.json")
    p3 = load_json("pilot/transfer/p3/P3_RESULTS.json")
    p4 = load_json("pilot/transfer/p4/P4B_BRIDGE_RESULTS.json")
    p5 = load_json("pilot/transfer/p5/P5B1_RESULTS.json")
    p6 = load_json("pilot/transfer/p6/p6b1/P6B1_SCIENTIFIC_RESULTS.json")
    p6c = load_json("pilot/transfer/p6/p6c/P6C_SCIENTIFIC_RESULTS.json")
    expected_vals = {
        "P1-B1440-primary-I": p1["primary_analysis"]["interactions"]["B1440"]["interaction"],
        "P1-B720-primary-I": p1["primary_analysis"]["interactions"]["B720"]["interaction"],
        "P2B-B1440-primary-I": p2["p2b"]["interactions"]["B1440"]["interaction"],
        "P2B-B720-primary-I": p2["p2b"]["interactions"]["B720"]["interaction"],
        "P3-B1440_anchor_bibd_A_selected_alpha": p3["cells"]["B1440_anchor_bibd_A_selected_alpha"]["interaction"]["interaction"],
        "P3-B720_anchor_bibd_C_fixed_complexity": p3["cells"]["B720_anchor_bibd_C_fixed_complexity"]["interaction"]["interaction"],
        "P4B0-A_selected_alpha-I-bridge": p4["interactions"]["A_selected_alpha"]["interaction"],
        "P4B0-C_fixed_complexity-I-bridge": p4["interactions"]["C_fixed_complexity"]["interaction"],
        "P5B1-primary-I": p5["primary"]["interaction"],
        "P5B1-primary-cond-BP_N3": p5["primary"]["condition_nmse_mean"]["BP_N3"],
        "P5B1-primary-cond-PT_N9": p5["primary"]["condition_nmse_mean"]["PT_N9"],
        "P6B1-C2-B1440-A": p6["contrasts"]["primary|C2|A|B1440"]["I"]["mean"],
        "P6B1-F1-B1440-A": p6["contrasts"]["primary|F1|A|B1440"]["I"]["mean"],
        "P6B1-F2-B720-A": p6["contrasts"]["primary|F2|A|B720"]["I"]["mean"],
        "P6B1-M2-B1440-A": p6["contrasts"]["primary|M2|A|B1440"]["I"]["mean"],
        "P6B1-C1-ref-G-B1440": p6["contrasts"]["primary|C2|A|B1440"]["G_ref_C1"]["mean"],
        "P6B1-montage-bridge26-C2-B1440": p6["contrasts"]["bridge26|C2|A|B1440"]["I"]["mean"],
        "P6B1-montage-global-F1-B1440": p6["contrasts"]["global|F1|A|B1440"]["I"]["mean"],
    }
    for fam in ["C2", "F1", "F2", "M1", "M2"]:
        for b in [1440, 720]:
            expected_vals[f"P6B1-{fam}-B{b}-A"] = p6["contrasts"][f"primary|{fam}|A|B{b}"]["I"]["mean"]
    for arch in ["F1", "F2"]:
        for B in ["B1440", "B720"]:
            for arm in ["A", "C"]:
                expected_vals[f"P6C-{arch}-{B}-{arm}-J"] = p6c["analysis_results"]["architectures"][arch]["budgets"][B]["arms"][arm]["J"]["mean"]
    for eid, exp in expected_vals.items():
        if eid not in ev_by_id:
            csv_ok = False; csv_details.append((eid, "missing"))
        else:
            try:
                if not close(ev_float(eid), exp, 1e-8):
                    csv_ok = False; csv_details.append((eid, ev_float(eid), exp))
            except Exception as e:
                csv_ok = False; csv_details.append((eid, "parse", str(e)))
    # check P6DA/decision rows reference expected artifacts/phrases
    for eid in ["P6DA-metric-orientation-audit", "P6DA-transductive-NMSE-change", "P6DA-UBM-alternative-NMSE-change",
                "P6DA-geometry-standardization", "P7A1a-ds003768", "P7A2R-combined-BCG", "P7R0-external"]:
        if eid not in ev_by_id:
            csv_ok = False; csv_details.append((eid, "missing"))
    if "P6DA-metric-orientation-audit" in ev_by_id:
        v = ev_by_id["P6DA-metric-orientation-audit"]["value"]
        csv_ok = csv_ok and "30/30" in v and "29/30" in v and "40/40" in v
    if "P6DA-transductive-NMSE-change" in ev_by_id:
        v = ev_by_id["P6DA-transductive-NMSE-change"]["value"]
        csv_ok = csv_ok and "-6.39887119148e-05" in v and "0.00792127469727" in v and "1/24" in v
    if "P6DA-UBM-alternative-NMSE-change" in ev_by_id:
        v = ev_by_id["P6DA-UBM-alternative-NMSE-change"]["value"]
        csv_ok = csv_ok and "0.000326473235475" in v and "0.000732030219746" in v
    if "P6DA-geometry-standardization" in ev_by_id:
        v = ev_by_id["P6DA-geometry-standardization"]["value"]
        csv_ok = csv_ok and "3.0386" in v and "146.067" in v and "47.590" in v and "54.313" in v
    check("evidence_csv_values_match_committed_artifacts", csv_ok, str(csv_details[:5]), "evidence_csv")
except Exception as e:
    check("evidence_csv_value_checks", False, repr(e), "evidence_csv")

# ------------------------- historical integrity -------------------------
try:
    hist_ok = True
    hist_details = []
    p7a2r = load_json("pilot/transfer/p7/p7a2r/P7A2R_SOURCE_MANIFEST.json")
    for section in ["results_and_reports_sha256", "frozen_artifacts_sha256"]:
        for fname, expected in p7a2r[section].items():
            p = REPO / "pilot/transfer/p7/p7a2r" / fname
            if not p.exists():
                hist_ok = False; hist_details.append((fname, "missing")); continue
            actual = sha256_file(p)
            if actual != expected:
                hist_ok = False; hist_details.append((fname, actual[:12], expected[:12]))
    p7a2p = load_json("pilot/transfer/p7/p7a2p/P7A2P_SOURCE_MANIFEST.json")
    for fname, expected in p7a2p["frozen_config_and_results_hashes_sha256"].items():
        p = REPO / "pilot/transfer/p7/p7a2p" / fname
        if not p.exists():
            hist_ok = False; hist_details.append((fname, "missing")); continue
        if sha256_file(p) != expected:
            hist_ok = False; hist_details.append((fname, "hash_mismatch"))
    p7r0 = load_json("pilot/transfer/p7/p7r0/P7R0_VERIFICATION_RECEIPT.json")
    for fname, expected in p7r0["deliverable_hashes"].items():
        p = REPO / "pilot/transfer/p7/p7r0" / fname
        if not p.exists():
            hist_ok = False; hist_details.append((fname, "missing")); continue
        exp_hash = expected.get("sha256") if isinstance(expected, dict) else expected
        if sha256_file(p) != exp_hash:
            hist_ok = False; hist_details.append((fname, "hash_mismatch"))
    p5_hash = sha256_file(REPO / "pilot/transfer/p5/P5B1_RESULTS.json")
    p5_doc = (REPO / "pilot/transfer/p5/P5B1_RESULTS.md").read_text(encoding="utf-8")
    check("historical_artifact_hashes_verified", hist_ok, str(hist_details[:5]), "history")
    check("p5_results_hash_matches_manifest_md", p5_hash in p5_doc, p5_hash, "history")
    # receipts present and decisions preserved
    p7a1a_sum = load_json("pilot/transfer/p7/p7a1a/P7A1A_PUBLIC_SUMMARY.json")
    p7a2r_receipt = load_json("pilot/transfer/p7/p7a2r/P7A2R_VERIFICATION_RECEIPT.json")
    p7a2p_receipt = load_json("pilot/transfer/p7/p7a2p/P7A2P_VERIFICATION_RECEIPT.json")
    p4s0 = (REPO / "pilot/transfer/p4/alternative/P4S0_SCIENTIFIC_DECISION.md").read_text(encoding="utf-8")
    p4r_joint = load_json("pilot/transfer/p4/recovery/P4R_JOINT_ELIGIBILITY.json")
    check("historical_decisions_preserved",
          p7a1a_sum["participant_count"] == 3 and p7a1a_sum["all_runs_support_gate_pass"] is False
          and p7a2r_receipt.get("verification_passed") is False
          and p7a2r_receipt.get("failures_total") == 1
          and p7a2p_receipt.get("verification_passed") is True
          and "NO-GO" in p4s0 and p4r_joint["joint_eligibility"].get("verdict") == "INFEASIBLE_UNDER_FROZEN_ELIGIBILITY",
          f"p7a2r_passed={p7a2r_receipt.get('verification_passed')} failures={p7a2r_receipt.get('failures_total')}", "history")
    # Git integrity: only allowed paths changed/added vs expected base; no deletions
    base = "d27ff9d96bec94ab5c5f134a6ad65284c7218012"
    allowed_prefix = "pilot/transfer/icme_r0/"
    allowed_files = {
        "MEMORY.md", "CURRENT_STAGE.md", "PROJECT_SCOPE.md",
        "pilot/transfer/TRANSFER_PROGRESS.md",
        "docs/EVIDENCE_REGISTRY.md", "docs/SCRIPT_REGISTRY.md", "docs/RESEARCH_HISTORY.md",
    }
    try:
        diff_out = subprocess.check_output(["git", "-C", str(REPO), "diff", "--name-status", base], text=True)
        status_out = subprocess.check_output(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=all"], text=True)
        changed = []
        for line in diff_out.splitlines():
            parts = line.split("\t")
            if len(parts) >= 2:
                changed.append((parts[0], parts[-1]))
        untracked = []
        for line in status_out.splitlines():
            if line.startswith("?? "):
                untracked.append(line[3:])
            elif line.strip():
                # modified/staged already appears in diff; capture path too
                path = line[3:].split(" -> ")[-1]
                untracked.append(path)
        bad = []
        for st, path in changed:
            if not (path.startswith(allowed_prefix) or path in allowed_files) or st.startswith("D"):
                bad.append((st, path))
        for path in untracked:
            if not (path.startswith(allowed_prefix) or path in allowed_files):
                bad.append(("??", path))
        check("git_changes_limited_to_icme_r0_and_governance_no_deletions", not bad, str(bad[:5]), "history")
    except Exception as e:
        check("git_integrity_check", False, repr(e), "history")
    RECOMP["history"] = {"p7a2r_verification_passed": p7a2r_receipt.get("verification_passed"),
                          "p7a2r_failures_total": p7a2r_receipt.get("failures_total"),
                          "p7a2p_verification_passed": p7a2p_receipt.get("verification_passed"),
                          "verified_hash_groups": 3}
except Exception as e:
    check("historical_integrity", False, repr(e), "history")

# ------------------------- public-safety scan -------------------------
try:
    forbidden_patterns = [
        "/" + "panfs/", "/data/neuro" + "group", "/home/" + "jiang", "/ro" + "ot/",
        r"\bsub-\d+", r"\bghp_[A-Za-z0-9]+", r"\bhf_[A-Za-z0-9]{8,}",
        r"password\s*=", r"api[_-]?key\s*=", r"token\s*=",
    ]
    files_to_scan = [HERE / f for f in required]
    hits = []
    for p in files_to_scan:
        txt = p.read_text(encoding="utf-8", errors="replace")
        for pat in forbidden_patterns:
            for m in re.finditer(pat, txt):
                hits.append((p.name, pat, m.group(0)[:40]))
    check("public_safety_scan_clean", not hits, str(hits[:5]), "public_safety")
    # no unexpected payload/data files in deliverable dir (ignore receipt being written)
    allowed_ext = {".md", ".csv", ".py", ".json"}
    bad_files = []
    total_bytes = 0
    for p in HERE.iterdir():
        if p.is_file():
            total_bytes += p.stat().st_size
            if p.name == "ICME_R0_VERIFICATION_RECEIPT.json":
                continue
            if p.suffix not in allowed_ext:
                bad_files.append(p.name)
    check("public_safety_deliverable_file_types", not bad_files, str(bad_files), "public_safety")
    check("public_safety_new_storage_within_2GB", total_bytes < 2_000_000_000, f"bytes={total_bytes}", "public_safety")
    RECOMP["public_safety"] = {"files_checked": len(files_to_scan), "hits": len(hits),
                               "deliverable_bytes_excl_receipt": total_bytes}
except Exception as e:
    check("public_safety_scan", False, repr(e), "public_safety")

# ------------------------- write receipt -------------------------
elapsed_wall = time.time() - START_WALL
self_cpu = time.process_time() - START_CPU
deliverable_hashes = {}
for f in required:
    p = HERE / f
    if p.is_file():
        deliverable_hashes[f] = sha256_file(p)
receipt = {
    "schema": "icme-r0-verification-receipt-v1",
    "stage": "ICME-R0",
    "verified_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "verification_passed": len(FAILURES) == 0,
    "checks_total": len(CHECKS),
    "failures_total": len(FAILURES),
    "category_counts": dict(CATEGORY_COUNTS),
    "failures": FAILURES,
    "checks": CHECKS,
    "independent_recomputations": RECOMP,
    "deliverable_hashes": deliverable_hashes,
    "public_safety_scan": {**RECOMP.get("public_safety", {}), "note": "Public-safe scan of deliverables only; no payload/outcome access."},
    "resource_accounting_icme_r0": {
        "self_verifier_cpu_seconds": round(self_cpu, 6),
        "self_verifier_wall_seconds": round(elapsed_wall, 6),
        "conservative_total_cpu_core_hours_including_session_exploration": "<1",
        "gpu_hours": 0,
        "new_storage_bytes_receipt_excluded": RECOMP.get("public_safety", {}).get("deliverable_bytes_excl_receipt", None),
        "new_storage_cap_bytes": 2000000000,
        "public_source_metadata_downloads_bytes": 0,
        "neural_payload_downloads": 0,
        "private_outcome_access": 0,
        "model_fitting_scoring": 0,
        "checkpoints_created": 0,
    },
    "scope_statement": "Verification PASS confirms public-safe deliverable/arithmetic/reconstruction/hash/public-safety consistency only; it does not authorize payload acquisition, preprocessing execution, GPU/container jobs, model fitting/scoring, external replication or any stage beyond ICME-R0. STOP after ICME-R0.",
}
(HERE / "ICME_R0_VERIFICATION_RECEIPT.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"ICME-R0 verifier: checks={len(CHECKS)} failures={len(FAILURES)} passed={receipt['verification_passed']}")
if FAILURES:
    for f in FAILURES[:20]:
        print("FAIL:", f["name"], "-", f["detail"])
    sys.exit(1)
print(f"Receipt written: ICME_R0_VERIFICATION_RECEIPT.json ({len(CHECKS)} checks, 0 failures)")
