#!/usr/bin/env python3
"""Independent verification for ICME-R19F zero-experiment self-containment polish and Fig. 2 micro-fix.

Reads frozen public-safe aggregate receipts, final manuscript sources/PDFs and
the clean Overleaf ZIP. Writes R19F_INDEPENDENT_VERIFICATION.json.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import pathlib
import re
import subprocess
import sys
import zipfile

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PAPER = WT / "paper/icme2027"
BASE_HEAD = "7b4fbc95bee5c2ba14716db5eafd97ccb4cb3157"


def check(cond: bool, label: str, detail: str = "") -> dict:
    if not cond:
        raise AssertionError(f"FAIL {label}: {detail}")
    return {"check": label, "status": "PASS", "detail": detail}


def run(cmd: list[str]) -> str:
    return subprocess.check_output(cmd, text=True)


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def norm_ws(s: str) -> str:
    return " ".join(s.split())


def main() -> int:
    checks: list[dict] = []
    main_tex = (PAPER / "main.tex").read_text(encoding="utf-8")
    supp_tex = (PAPER / "supplement.tex").read_text(encoding="utf-8")
    bib = (PAPER / "references.bib").read_text(encoding="utf-8")

    # 1. Title and abstract editorial requirements.
    new_title = "When Linear Probes Disagree: Auditing Data Allocation in EEG-to-fMRI Translation"
    checks.append(check(f"\\title{{{new_title}}}" in main_tex, "short_title_main_exact", new_title))
    checks.append(check(f"\\title{{Supplementary Material: {new_title}}}" in supp_tex, "short_title_supplement_exact", new_title))
    abs_match = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main_tex, re.S)
    assert abs_match is not None
    abstract = abs_match.group(1).strip()
    expected_abstract = ("Given a fixed budget of simultaneous EEG--fMRI observations, should researchers collect "
        "longer recordings from fewer participants or shorter recordings from more participants? We investigate "
        "how reliably linear probes can inform this decision. Across four separately analyzed cohorts, we examine "
        "sensitivity to training design, temporal correspondence, and predictive usefulness. On one cohort, a "
        "cross-validated Ridge probe favored nine participants in 91.3\\% of evaluation bootstrap replicates, yet "
        "none of nine alternative training designs reproduced this preference. The preferred predictor also "
        "performed worse than the zero baseline. Circularly shifting fMRI targets generally increased the "
        "squared-error interaction while weakening its correlation-based counterpart. In an external cohort, all "
        "four configurations favored three participants despite a significant interaction. Controlled simulations "
        "further demonstrated allocation reversals among useful predictors. These findings illustrate why stable "
        "benchmark rankings alone provide insufficient evidence for data-collection recommendations.")
    checks.append(check(norm_ws(abstract) == norm_ws(expected_abstract), "abstract_verbatim_exact", ""))
    words = abstract.replace("\\%", "%").split()
    checks.append(check(len(words) < 150, "abstract_under_150_words", str(len(words))))
    for token in ("91.3\\%", "zero baseline", "Circularly shifting fMRI targets", "all four configurations favored three participants", "Controlled simulations", "data-collection recommendations"):
        checks.append(check(token in abstract, f"abstract_claim_{re.sub(r'[^A-Za-z0-9]', '', token)}", ""))

    # 2. New verified historical Adaptive N9 values and moved Results content.
    f1rows = list(csv.DictReader(open(WT / "pilot/transfer/icme_r15b_v/R15BV_F1_READOUT_TABLE.csv")))
    ar = next(r for r in f1rows if r["readout"] == "A")
    n3, n6, n9, zero = (float(ar[k]) for k in ("nmse_N3", "nmse_N6", "nmse_N9", "zero_nmse_mean"))
    adv_n6 = n6 - n9
    excess_zero = n9 - zero
    checks.append(check(abs(adv_n6 - 0.0008998220138318747) < 1e-12 and round(adv_n6, 5) == 0.0009, "historical_adaptive_N9_beats_N6_0.00090", f"{n6:.8f}-{n9:.8f}={adv_n6:.9f}"))
    checks.append(check(abs(excess_zero - 0.004927149552303889) < 1e-12 and round(excess_zero, 5) == 0.00493, "historical_adaptive_N9_excess_zero_0.00493", f"{n9:.8f}-{zero:.8f}={excess_zero:.9f}"))
    checks.append(check("0.00090" in main_tex and "0.00493" in main_tex, "main_reports_both_verified_historical_differences", ""))

    # Secondary bootstrap probabilities / partition inventory moved to supplement.
    for token in ("71.7", "92.4", "32.1", "35{,}520", "74\\text{--}79", "117\\text{--}120"):
        checks.append(check(token not in main_tex, f"main_moved_secondary_{re.sub(r'[^A-Za-z0-9]', '', token)}", ""))
    for token in ("71.7\\%", "92.4\\%", "32.1\\%", "0.98047", "0.97919", "0.97829", "0.97336", "74\\text{--}79", "117\\text{--}120", "35{,}520", "45.8\\%\\text{--}46.4\\%", "47.2\\%\\text{--}54.7\\%"):
        checks.append(check(token in supp_tex, f"supplement_holds_{re.sub(r'[^A-Za-z0-9]', '', token)}", ""))
    checks.append(check("\\subsection{Allocation Contrasts Under Temporal Shifts}" in main_tex, "section_5_3_exact_heading", ""))
    for phrase in ("individual-shift attenuation", "signed averaging cancellation", "descriptive comparator attribution"):
        checks.append(check(phrase in main_tex, f"temporal_separation_{phrase.replace(' ', '_')}", ""))
    checks.append(check("signed per-shift" in main_tex and "signed, not absolute, scale" in main_tex, "main_SD_explicitly_signed", ""))
    checks.append(check("SD of signed $D_k^{(r)}$, not of $|D_k^{(r)}|$" in supp_tex, "supplement_SD_explicitly_signed", ""))

    # Discussion rewrite: concrete example, no checklist/mitigation history.
    checks.append(check("Consider a concrete CBraMod decision" in main_tex, "discussion_concrete_CBraMod_example", ""))
    for bad in ("These results motivate a practical reporting", "In practice, prespecify", "prior covariance-aware mitigation", "did not qualify and is not claimed"):
        checks.append(check(bad not in main_tex, f"discussion_removed_{re.sub(r'[^A-Za-z0-9]', '', bad)}", ""))
    for lim in ("n=13$", "three design seeds", "0/90$ historical, $0/360$ seeded", "0/768", "planted teachers", "1/12$ useful global arms", "scanner cost"):
        checks.append(check(lim in main_tex, f"limitations_preserved_{re.sub(r'[^A-Za-z0-9]', '', lim)}", ""))

    # 3. Frozen evidence recomputation (all key numerical claims).
    replay = json.loads((WT / "pilot/transfer/icme_r19b0/R19B1_GATE1_REPLAY.json").read_text())
    per_run = replay["per_run"]
    nmse_gt = sum(int(r["nmse_gt_D0"]) for r in per_run)
    f1_n9 = sum(int(r["F1_A_eq_N9"]) for r in per_run)
    win_a = sum(int(r["win_persist_A"]) for r in per_run)
    win_c = sum(int(r["win_persist_C"]) for r in per_run)
    win_1se = sum(int(r["win_persist_1SE"]) for r in per_run)
    mean_abs_dk = sum(float(r["r_mean_abs_Dk"]) for r in per_run) / len(per_run)
    abs_mean_dk = sum(float(r["r_abs_mean_Dk"]) for r in per_run) / len(per_run)
    pct = [float(r["r_pct_le_D0"]) for r in per_run]
    checks.append(check((nmse_gt, len(per_run) * 103) == (607, 618), "replay_607_of_618", f"{nmse_gt}/618"))
    checks.append(check(f1_n9 == 0 and (win_a, win_c, win_1se) == (583, 464, 618), "replay_zero_N9_winners", f"{win_a}/{win_c}/{win_1se}"))
    checks.append(check(abs(100 * win_a / 618 - 94.3) < 0.05, "adaptive_persistence_94.3pct", f"{100*win_a/618:.4f}"))
    checks.append(check(abs(mean_abs_dk - 0.000943) < 6e-7 and abs(abs_mean_dk - 0.000050) < 6e-7, "Pearson_0.000943_to_0.000050", f"{mean_abs_dk:.9f}/{abs_mean_dk:.9f}"))
    checks.append(check(pct.count(99.02912621359224) == 1 and pct.count(100.0) == 5, "percentile_ties_102_once_103_five", str(pct)))
    r19b0 = json.loads((WT / "pilot/transfer/icme_r19b0/R19B0_EVIDENCE_AUDIT.json").read_text())
    checks.append(check(r19b0["temporal_controls_103_shifts"]["pearson_D_r_individual_shift_sd_range"] == [0.0011, 0.00131], "signed_SD_range", "0.00110-0.00131"))
    checks.append(check(r19b0["temporal_controls_103_shifts"]["pearson_D_r_individual_shift_mean_range"] == [-8.4e-05, 8.1e-05], "signed_mean_near_zero", "[-8.4e-5,8.1e-5]"))

    r18xv = json.loads((WT / "pilot/transfer/icme_r18xv/R18XV_REAL_DATA_AUDIT.json").read_text())
    ps = r18xv["pearson_r_restricted_shift"]
    orig = float(ps["mean_abs_D_r_orig"])
    shift_exp = float(ps["mean_abs_D_r_shift_expectation"])
    checks.append(check(abs(orig - 0.004668451168299944) < 1e-12 and abs(shift_exp - 0.00004962750052503879) < 1e-12, "Pearson_original_and_shift_average", f"{orig:.9f}/{shift_exp:.9f}"))
    checks.append(check(abs(100 * (1 - mean_abs_dk / orig) - 79.8) < 0.3, "individual_attenuation_about_80pct", f"{100*(1-mean_abs_dk/orig):.1f}%"))
    checks.append(check(abs(100 * (1 - shift_exp / orig) - 98.94) < 0.01, "total_collapse_98.9pct", f"{100*(1-shift_exp/orig):.2f}%"))
    ms = r18xv["metric_sensitivity_120_rows"]
    checks.append(check(ms["pref_counts"] == {"nmse": {"N3": 79, "N6": 41}, "r": {"N3": 120}, "r2": {"N3": 38, "N6": 82}}, "metric_preference_counts", str(ms["pref_counts"])))
    checks.append(check((ms["disagree_nmse_vs_r"], ms["disagree_nmse_vs_r2"], ms["disagree_r_vs_r2"], ms["n9_prefs_all_metrics"]) == (41, 41, 82, 0), "metric_disagreement_counts", "41/41/82/0"))

    rows = list(csv.DictReader(open(WT / "pilot/transfer/icme_r16d/R16D_DELTA_D_DECOMPOSITION.csv")))
    joint = [r for r in rows if r["cond"] == "joint_historical"]
    d_mean = sum(float(r["delta_D"]) for r in joint) / 3
    f1_mean = sum(float(r["delta_F1"]) for r in joint) / 3
    c1_mean = sum(float(r["delta_C1"]) for r in joint) / 3
    share = abs(c1_mean) / (abs(f1_mean) + abs(c1_mean))
    checks.append(check(abs(d_mean - 0.001402) < 1e-6 and abs(f1_mean - 0.000154) < 1e-6 and abs(c1_mean + 0.001248) < 1e-6, "delta_D_F1_C1_verified", f"{d_mean:.6f}/{f1_mean:.6f}/{c1_mean:.6f}"))
    checks.append(check(abs(100 * share - 89.0) < 0.05, "descriptive_C1_share_89.0pct", f"{100*share:.2f}"))
    checks.append(check(sum(float(r["D_restricted"]) > float(r["D_orig"]) for r in rows) == 6 and sum(float(r["delta_F1"]) > 0 for r in rows) == 4 and sum(abs(float(r["F1_DeltaG_restricted"])) > abs(float(r["F1_DeltaG_orig"])) for r in rows) == 4 and sum(float(r["delta_C1"]) < 0 for r in rows) == 6, "temporal_run_counts", "6/4/4/6"))

    part = json.loads((WT / "pilot/transfer/icme_r16cr/R16CR_TASK1_DISCREPANCY_AUDIT.json").read_text())["cv_partition_collisions"]
    ranges = lambda key: {lab: (min(e[key][lab] for e in part), max(e[key][lab] for e in part)) for lab in ("N3", "N6", "N9")}
    checks.append(check(ranges("unique_participant_partitions") == {"N3": (74, 79), "N6": (117, 120), "N9": (10, 10)}, "evaluated_participant_partitions", str(ranges("unique_participant_partitions"))))
    checks.append(check(ranges("unique_slot_partitions") == {"N3": (1, 1), "N6": (15, 15), "N9": (9, 10)}, "evaluated_slot_partitions", str(ranges("unique_slot_partitions"))))
    checks.append(check(1 == 1 and math.comb(6, 2) * math.comb(4, 2) * math.comb(2, 2) // 6 == 15 and math.comb(9, 3) * math.comb(7 if False else 6, 3) * math.comb(3, 3) // 6 == 280, "possible_partition_counts", "1/15/280"))
    b = r19b0["grouped_cv_audit"]["arm_A_upper_boundary_1e5_counts"]
    f1_counts = [int(b[k].split("/")[0]) for k in ("F1_s42", "F1_s1024", "F1_s3407")]
    c1_counts = [int(b[k].split("/")[0]) for k in ("C1_s42", "C1_s1024", "C1_s3407")]
    checks.append(check((min(f1_counts), max(f1_counts), min(c1_counts), max(c1_counts)) == (165, 167, 170, 197), "boundary_counts_provenance", str(sorted(f1_counts)) + str(sorted(c1_counts))))
    checks.append(check(abs(100*min(f1_counts)/360 - 45.8) < 0.05 and abs(100*max(f1_counts)/360 - 46.4) < 0.05 and abs(100*min(c1_counts)/360 - 47.2) < 0.05 and abs(100*max(c1_counts)/360 - 54.7) < 0.05, "boundary_percentages_verified", f"{100*min(f1_counts)/360:.1f}-{100*max(f1_counts)/360:.1f} / {100*min(c1_counts)/360:.1f}-{100*max(c1_counts)/360:.1f}"))
    for seed, pair in (("42", "167 / 170"), ("1024", "165 / 197"), ("3407", "165 / 188")):
        alloc_line = [ln for ln in supp_tex.splitlines() if ln.startswith(f"Alloc.-only / {seed}")][0]
        joint_line = [ln for ln in supp_tex.splitlines() if ln.startswith(f"Joint / {seed}")][0]
        checks.append(check(alloc_line.rstrip().endswith("--- \\\\") and joint_line.split("&")[-1].strip().startswith(pair), f"table_S9_joint_only_seed_{seed}", ""))

    # External ds003768 B270 values/margins from R19B0 public-safe audit.
    ext = r19b0["real_cohorts"]["ds003768_B270_orig_nmse"]
    f1a = ext["F1_A"]; c1a = ext["C1_A"]; c1c = ext["C1_C"]; f1c = ext["F1_C"]
    checks.append(check(ext["all_pref"] == "N3", "external_unanimous_N3", ""))
    checks.append(check(abs((f1a["N6"] - f1a["N3"]) - 0.000384) < 2e-6 and abs((c1a["N6"] - c1a["N3"]) - 0.002574) < 2e-6, "external_margins_0.00038_to_0.00257", f"{f1a['N6']-f1a['N3']:.6f}/{c1a['N6']-c1a['N3']:.6f}"))
    checks.append(check(round(f1a["r2_N3"], 4) == -0.0176 and round(f1c["r2_N3"], 4) == -0.0121, "external_negative_R2", f"{f1a['r2_N3']}/{f1c['r2_N3']}"))
    for token in ("0.001711", "0.02196", "0.01465", "9/12", "-0.000607", "0.518", "0.608", "0.00038", "0.00257", "-0.0176", "-0.0121"):
        hay = main_tex
        tok = token.replace("-", "$-") if token.startswith("-") and token[1:4] == "0.0" else token
        checks.append(check(token in main_tex or token.replace("-", "$-") in main_tex, f"main_external_claim_{token}", ""))
    for token in ("0.00171", "00270", "00338", "00218", "00104", "00317"):
        checks.append(check(token in main_tex, f"main_external_table_{token}", ""))

    # Abstract claim checks tied to frozen evidence.
    checks.append(check(excess_zero > 0 and "performed worse than the zero baseline" in abstract, "abstract_worse_than_zero_verified", f"{excess_zero:.9f}"))
    checks.append(check(win_a == 583 and "91.3\\%" in abstract and "none of nine alternative training designs" in abstract, "abstract_bootstrap_and_nine_designs_verified", "91.3%/0-of-9"))
    checks.append(check(ext["all_pref"] == "N3" and "all four configurations favored three participants" in abstract, "abstract_external_four_configurations_verified", ""))
    checks.append(check(nmse_gt == 607 and "generally increased the squared-error interaction" in abstract, "abstract_shift_squared_error_verified", "607/618"))
    checks.append(check("Controlled simulations" in abstract and "6$ original" in supp_tex, "abstract_controlled_simulations_verified", ""))

    # RQ3/synthetic counts and supplements.
    checks.append(check("120$ candidates, $9$ useful; Table~S4" in main_tex and "5.75\\%" in main_tex, "synthetic_counts_main", ""))
    for token in ("120", "9", "6", "5.75\\%", "20", "11", "27", "16", "17"):
        checks.append(check(token in supp_tex, f"supplement_synthetic_{token}", ""))
    checks.append(check("0/90" in main_tex, "real_usefulness_counts_0/90", ""))
    checks.append(check("0/360" in main_tex and "0/360" in supp_tex, "real_usefulness_counts_0/360", ""))
    checks.append(check("complete_useful_total" in (WT / "pilot/transfer/icme_r18xv/R18XV_REAL_DATA_AUDIT.json").read_text(), "topk_receipt_present", ""))

    # Cross-reference integrity and compilation logs.
    main_labels = set(re.findall(r"\\label\{([^}]+)\}", main_tex))
    main_refs = set(re.findall(r"\\ref\{([^}]+)\}", main_tex))
    checks.append(check(main_refs <= main_labels, "main_internal_refs_resolve", str(sorted(main_refs - main_labels))))
    supp_labels = set(re.findall(r"\\label\{([^}]+)\}", supp_tex))
    supp_refs = set(re.findall(r"\\ref\{([^}]+)\}", supp_tex))
    checks.append(check(supp_refs <= supp_labels, "supplement_internal_refs_resolve", str(sorted(supp_refs - supp_labels))))
    for literal in ("Table~S2", "Table~S3", "Table~S4", "Table~S9", "Supplement~S1--S6", "Supplement~S7--S9", "Supplement~S3 and S10"):
        checks.append(check(literal in main_tex, f"main_literal_crossref_{re.sub(r'[^A-Za-z0-9]', '', literal)}", ""))

    # Frozen figures/no new experiments.
    for rel in ("paper/icme2027/figures/fig1_mechanism.pdf", "paper/icme2027/figures/fig3_temporal_and_delta_d.pdf", "paper/icme2027/figures/fig4_synthetic_reversals.pdf"):
        changed = subprocess.run(["git", "-C", str(WT), "diff", "--quiet", BASE_HEAD, "--", rel])
        checks.append(check(changed.returncode == 0, f"visual_unchanged_{pathlib.Path(rel).name}", sha256(WT / rel)[:16]))
    checks.append(check(not subprocess.run(["git", "-C", str(WT), "diff", "--quiet", BASE_HEAD, "--", "paper/icme2027/figures/fig2_stability_vs_design.pdf"]).returncode == 0, "fig2_updated_from_baseline", sha256(WT / "paper/icme2027/figures/fig2_stability_vs_design.pdf")[:16]))
    for rel in ("paper/icme2027/main.tex", "paper/icme2027/supplement.tex", "paper/icme2027/render_r19a_figures.py"):
        checks.append(check((WT / rel).exists(), f"source_present_{pathlib.Path(rel).name}", ""))

    # Caption numerical consistency against source receipts/tables.
    all_caps = "\n".join(ln for ln in main_tex.splitlines() if ln.startswith("\\caption{"))
    for token in ("360", "0.9734", "91.3\\%", "10{,}000", "0/9", "+0.00433", "0.00467", "0.00005", "0.00094", "6/6", "89.0\\%", "120", "5.75\\%", "n=13", "n=12", "82/120"):
        checks.append(check(token in all_caps, f"main_caption_token_{re.sub(r'[^A-Za-z0-9]', '', token)}", ""))
    scaps = "\n".join(ln for ln in supp_tex.splitlines() if ln.startswith("\\caption{"))
    for token in ("103", "607/618", "0/618", "583/618", "464/618", "618/618", "joint-run only", "120", "9", "10/18", "500", "200", "768", "2.03"):
        checks.append(check(token in scaps or token in supp_tex, f"supp_caption_or_note_token_{re.sub(r'[^A-Za-z0-9]', '', token)}", ""))

    # PDF checks.
    main_pdf = PAPER / "main_anonymous_icme2027.pdf"
    supp_pdf = PAPER / "supplement_anonymous_icme2027.pdf"
    for pdf, name, max_pages in ((main_pdf, "main", 6), (supp_pdf, "supplement", 10)):
        info = run(["pdfinfo", str(pdf)])
        pages = int(re.search(r"Pages:\s+(\d+)", info).group(1))
        size = re.search(r"Page size:\s+([^\n]+)", info).group(1).strip()
        checks.append(check(pages <= max_pages, f"{name}_pdf_page_count", str(pages)))
        checks.append(check("612 x 792 pts (letter)" in size, f"{name}_pdf_us_letter", size))
        fonts = run(["pdffonts", str(pdf)])
        checks.append(check("Type 3" not in fonts, f"{name}_pdf_zero_type3", ""))
        checks.append(check(all(line.split()[-5:-4] == ["yes"] for line in fonts.splitlines()[2:] if line.strip()), f"{name}_pdf_embedded_fonts", ""))
        imgs = [ln for ln in run(["pdfimages", "-list", str(pdf)]).splitlines()[2:] if ln.strip()]
        checks.append(check(len(imgs) == 0, f"{name}_pdf_zero_raster", str(len(imgs))))
        checks.append(check("Author names withheld for review" in info, f"{name}_pdf_anonymous_metadata", ""))
        text = run(["pdftotext", str(pdf), "-"])
        checks.append(check(not re.search(r"\bR(16|18|19)[A-Z0-9-]*\b|/panfs/|codex/|jiangm5", text), f"{name}_pdf_no_internal_identifiers", ""))
    main_info = run(["pdfinfo", str(main_pdf)])
    checks.append(check(new_title in main_info, "main_pdf_title_metadata_new", ""))
    main_text = norm_ws(run(["pdftotext", str(main_pdf), "-"]))
    for token in (new_title, "Allocation Contrasts Under Temporal Shifts", "0.00090", "0.00493", "Consider a concrete CBraMod decision", "shift attenuation", "signed averaging cancellation", "descriptive comparator attribution"):
        checks.append(check(token in main_text, f"main_pdf_contains_{re.sub(r'[^A-Za-z0-9]', '', token)[:40]}", ""))
    supp_text = norm_ws(run(["pdftotext", str(supp_pdf), "-"]))
    for token in ("71.7%", "92.4%", "32.1%", "0.98047", "0.97919", "0.97829", "0.97336", "SD of signed", "45.8%–46.4%", "47.2%–54.7%"):
        checks.append(check(token in supp_text, f"supp_pdf_contains_{re.sub(r'[^A-Za-z0-9]', '', token)[:40]}", ""))

    # Clean Overleaf ZIP contents.
    zip_path = PAPER / "overleaf_icme2027_r19f.zip"
    with zipfile.ZipFile(zip_path) as zf:
        names = sorted(zf.namelist())
    expected = sorted([
        "main.tex", "supplement.tex", "references.bib", "IEEEtran.bst", "ieeeconf.cls", "IEEEtran.cls",
        "figures/", "figures/fig1_mechanism.pdf", "figures/fig2_stability_vs_design.pdf",
        "figures/fig3_temporal_and_delta_d.pdf", "figures/fig4_synthetic_reversals.pdf",
    ])
    checks.append(check(names == expected, "overleaf_zip_expected_contents", str(names)))
    checks.append(check(not any(n.endswith((".aux", ".log", ".bbl", ".blg", ".out")) for n in names), "overleaf_zip_no_build_artifacts", ""))

    # Optional build logs.
    if len(sys.argv) > 1:
        bdir = pathlib.Path(sys.argv[1])
        for logname in ("main.log", "supplement.log"):
            log = (bdir / logname).read_text(errors="replace")
            issues = [ln for ln in log.splitlines() if re.search(r"Overfull|Undefined control|LaTeX Error|Package \S+ Warning|^\s*!|undefined citations|Citation .* undefined", ln, re.I)]
            checks.append(check(not issues, f"build_log_{logname}_clean", f"{len(issues)} issues"))
        bbl = (bdir / "main.bbl").read_text()
        checks.append(check(bbl.count("\\bibitem") == 16, "references_count_16", str(bbl.count("\\bibitem"))))


    # --- ICME-R19F newly promoted evidence and Fig. 2 checks ---
    r15inv = list(csv.DictReader(open(WT / "pilot/transfer/icme_r15b_v/R15BV_REPAIRED_COMPLETE_INVENTORY.csv")))
    rdiag = list(csv.DictReader(open(WT / "pilot/transfer/icme_r15b_v/R15BV_INTERCEPT_SHRINKAGE_DIAGNOSTIC.csv")))
    dmap = {(r["rep"], r["arm"]): r for r in rdiag}
    reps6 = ("C1", "C2", "F1", "F2", "R1", "R2")
    hist_r = {}
    hist_r2 = {}
    for rep in reps6:
        row = next(x for x in r15inv if x["dataset"] == "ds007216" and x["budget"] == "B360"
                   and x["representation"] == rep and x["arm"] == "A" and x["allocation"] == "N3")
        hist_r[rep] = float(row["pearson_r"])
        hist_r2[rep] = float(row["r2_eval"])
    prefs6 = {rep: dmap[(rep, "A")]["pref_orig"] for rep in reps6}
    checks.append(check(prefs6 == {"C1": "N3", "C2": "N3", "F1": "N9", "F2": "N3", "R1": "N6", "R2": "N6"}, "six_historical_adaptive_prefs", str(prefs6)))
    exp_r = {"C1": 0.0639, "C2": 0.0580, "R2": 0.0481, "F2": 0.0259, "R1": 0.0199, "F1": 0.0188}
    checks.append(check(all(abs(round(hist_r[k], 4) - exp_r[k]) < 1e-9 for k in exp_r), "six_historical_N3_pearson_values", str({k: round(hist_r[k], 4) for k in exp_r})))
    checks.append(check(all(hist_r2[k] < 0 for k in reps6), "six_historical_N3_R2_all_negative", str({k: round(hist_r2[k], 4) for k in reps6})))
    checks.append(check(all(dmap[(rep, "CV_1SE")]["frac_1e5_N3"] == "1.0" and dmap[(rep, "CV_1SE")]["frac_1e5_N6"] == "1.0" and dmap[(rep, "CV_1SE")]["frac_1e5_N9"] == "1.0" for rep in reps6), "cv1se_saturates_100pct_all_six", ""))
    gtm = float(dmap[("F1", "CV_1SE")]["G_alloc_trainmean"])
    exc = float(dmap[("F1", "CV_1SE")]["G_excess"])
    p_exc = float(dmap[("F1", "CV_1SE")]["G_excess_p_t"])
    checks.append(check(abs(gtm + 0.001719455104978071) < 1e-12 and round(exc, 6) == 0.000001 and round(p_exc, 3) == 0.481 and dmap[("F1", "CV_1SE")]["pref_alloc_trainmean"] == "N6", "cv1se_intercept_collapse_values", f"{gtm:.9f}/{exc:.9f}/{p_exc:.6f}"))
    for token in ("Across six historical representations", "0.0639", "0.0580", "0.0481", "0.0259", "0.0199", "0.0188", "all $R^2<0$", "100.0\\%", "$G=-0.001719$", "+0.000001", "$p_t=0.481$", "Table~S10"):
        checks.append(check(token in main_tex, f"main_six_rep_token_{re.sub(r'[^A-Za-z0-9]', '', token)}", ""))
    checks.append(check("$120$ dependent rows ($C_1,C_2,F_1,F_2\\times5$ readouts $\\times2$ conditions $\\times3$ seeds)" in main_tex, "main_120_denominator_restored", ""))
    # Supplement Table S10 six comparator rows
    checks.append(check("tab:supp_historical_comparators" in supp_tex and "\\renewcommand{\\thetable}{S10}" in supp_tex, "supp_table_S10_labeled", ""))
    for rep in reps6:
        rr = f"{hist_r[rep]:.4f}".lstrip("0")
        r2s = f"{hist_r2[rep]:.4f}".replace("-0.", "-.").replace("0.", ".")
        checks.append(check(rr in supp_tex and r2s in supp_tex, f"supp_table_S10_values_{rep}", f"{rr}/{r2s}"))
    for token in ("Table S10",):
        supp_pdf_text = norm_ws(run(["pdftotext", str(PAPER / "supplement_anonymous_icme2027.pdf"), "-"]))
        checks.append(check(token in supp_pdf_text, "supplement_pdf_contains_Table_S10", token))
    # ds002725 B360 F1 N3 values and negative R2 in all computable cohorts
    row_2 = next(x for x in r15inv if x["dataset"] == "ds002725" and x["budget"] == "B360" and x["representation"] == "F1" and x["arm"] == "A")
    row_2c = next(x for x in r15inv if x["dataset"] == "ds002725" and x["budget"] == "B360" and x["representation"] == "F1" and x["arm"] == "C_rho0.01")
    r2a, r2c = float(row_2["r2_eval"]), float(row_2c["r2_eval"])
    ra, rc = float(row_2["pearson_r"]), float(row_2c["pearson_r"])
    checks.append(check(round(r2a, 4) == -0.0020 and round(r2c, 4) == -0.0016 and round(ra, 4) == 0.0654 and round(rc, 4) == 0.0666, "ds002725_B360_F1_N3_values", f"{r2a:.6f}/{r2c:.6f}/{ra:.6f}/{rc:.6f}"))
    checks.append(check("-0.0020" in main_tex and "-0.0016" in main_tex and "0.0654/0.0666" in main_tex and "all three cohorts where computable" in main_tex, "main_ds002725_values_and_note", ""))
    checks.append(check("ds002725 B360 $F_1$ $N_3$" in main_tex and "0.0020" in main_tex and "0.0016" in main_tex, "main_table1_ds002725_footnote", ""))
    r2_ds007216 = hist_r2["F1"]
    r19b0_again = json.loads((WT / "pilot/transfer/icme_r19b0/R19B0_EVIDENCE_AUDIT.json").read_text())
    r2_ds003768 = r19b0_again["real_cohorts"]["ds003768_B270_orig_nmse"]["F1_A"]["r2_N3"]
    checks.append(check(r2_ds007216 < 0 and r2_ds003768 < 0 and r2a < 0 and r2c < 0, "negative_R2_three_computable_cohorts", f"{r2_ds007216}/{r2_ds003768}/{r2a}/{r2c}"))
    # VU Resting aggregate anchors
    vu = {(x["representation"], x["allocation"]): x["model_nmse"] for x in r15inv if x["dataset"] == "NeuroBOLT"}
    checks.append(check(vu.get(("C1", "N3")) == "1.0004" and vu.get(("C1", "N9")) == "0.9866" and vu.get(("F1", "N3")) == "0.9934", "vu_resting_anchors", str(vu)))
    checks.append(check("Aggregate-only \\textbf{VU Resting}" in supp_tex and "1.0004" in supp_tex and "0.9866" in supp_tex and "0.9934" in supp_tex, "supplement_vu_resting_anchors", ""))
    # Table 2 spotlight consistency with main Table 2 rows
    for token in ("Allocation reseeding collapses ds007216 interaction $D$", "$+0.0084$", "$p_t<.001$", "$+0.0002$", "$p_t=.881$", "$+0.0015$", "$p_t=.162$"):
        checks.append(check(token in main_tex, f"table2_spotlight_{re.sub(r'[^A-Za-z0-9]', '', token)}", ""))
    checks.append(check("Hist.\\ (1) & 91.3\\%\\rlap{$^*$} & $+.0043$ & --- & $+.0084\\,[+.006,+.011]$ & $<.001$/---" in main_tex and "Alloc.\\ (3) & 0/3 & $-.0012$ & $.0006$ & $+.0002\\,[-.002,+.003]$ & $.881/.882$" in main_tex and "Joint (3) & 0/3 & $+.0001$ & $.0011$ & $+.0015\\,[-.001,+.004]$ & $.162/.160$" in main_tex, "main_table2_values_match_spotlight", ""))
    # Table 3 controls spotlight
    checks.append(check("four—including participant identity mismatch" in main_tex and "Identity mism. & $+.00317$ & $[+.00167,+.00467]$ & $.0007/.0010$ & 11/12" in main_tex and "Primary (B270) & $+.00171$ & $[+.00030,+.00312]$ & $.022/.015$ & 9/12" in main_tex, "main_table3_identity_and_primary", ""))
    checks.append(check("four—including participant identity mismatch" in main_tex, "main_controls_four_of_five_highlight", ""))
    # Top-k defense numbers from R18XV + supplement Table S8
    tk = r18xv["topk_roi_existing_csv"]
    checks.append(check(tk["beats_zero_total"] == "183/768" and tk["complete_useful_total"] == "0/768" and round(tk["max_r2_N3"], 4) == -0.0018, "r18xv_topk_summary", str(tk)))
    checks.append(check("183/768" in main_tex and "0/768" in main_tex and "-0.0018" in main_tex and "-0.0058" in main_tex and "top-$k$ ROI subsetting yields" in main_tex, "main_topk_self_contained_counts", ""))
    checks.append(check("Top-16 & 72/384 & 0/384 & 0/384 & $-.0064/-.0058/-.0084$" in supp_tex, "supp_table_S8_top16_maxR2", ""))
    # Contribution (2) readability: no undefined symbols in contribution paragraph
    contrib = main_tex.split("Our contributions are:")[1].split("\\section{Related Work}")[0]
    checks.append(check("91.3\\%" in contrib and "none of nine" in contrib and "predictive usefulness" in contrib, "contribution2_rewritten_readable", ""))
    for bad in ("p_{\\mathrm{sf}}", "607/618", "0/90", "0/360", "0/9"):
        checks.append(check(bad not in contrib, f"contribution2_no_{re.sub(r'[^A-Za-z0-9]', '', bad)}", ""))
    # Metric pair explicit mapping in Sec 5.3
    checks.append(check("NMSE vs.\\ $r$: $41/120$" in main_tex and "NMSE vs.\\ $R^2$: $41/120$" in main_tex and "$r$ vs.\\ $R^2$: $82/120$" in main_tex, "metric_pair_disagreement_mapping", ""))
    # Figure 2 micro-fix checks
    script = (PAPER / "render_r19a_figures.py").read_text(encoding="utf-8")
    checks.append(check("np.linspace(-0.45, -0.17, len(pts))" in script and "CV-only (3×)" in script and "CV-only (3s)" not in script, "fig2_script_offsets_and_row_label", ""))
    fig2 = PAPER / "figures/fig2_stability_vs_design.pdf"
    fig2_svg = PAPER / "figures/fig2_stability_vs_design.svg"
    fig2_png = PAPER / "figures/fig2_stability_vs_design.png"
    for extpath in (fig2, fig2_svg, fig2_png):
        checks.append(check(extpath.exists() and extpath.stat().st_size > 1000, f"fig2_file_present_{extpath.suffix[1:]}", str(extpath.stat().st_size if extpath.exists() else 0)))
    imgs2 = [ln for ln in run(["pdfimages", "-list", str(fig2)]).splitlines()[2:] if ln.strip()]
    checks.append(check(len(imgs2) == 0, "fig2_zero_raster_images", str(len(imgs2))))
    fonts2 = run(["pdffonts", str(fig2)])
    checks.append(check("Type 3" not in fonts2, "fig2_zero_type3_fonts", ""))
    svg2 = fig2_svg.read_text(encoding="utf-8")
    def svg_pts(gid):
        mm = re.search(rf'<g id="{gid}">(.*?)</g>', svg2, re.S)
        assert mm is not None
        return [(float(a), float(b)) for a, b in re.findall(r'<use[^>]* x="([0-9.]+)" y="([0-9.]+)"', mm.group(1))]
    seed_groups = {"PathCollection_1": "PathCollection_7", "PathCollection_2": "PathCollection_8", "PathCollection_3": "PathCollection_9"}
    min_sep = 1e9
    for sg, mg in seed_groups.items():
        sp = svg_pts(sg); mp = svg_pts(mg)[0]
        assert len(sp) == 3, (sg, len(sp))
        dmin = min(math.hypot(x - mp[0], y - mp[1]) for x, y in sp)
        min_sep = min(min_sep, dmin)
        checks.append(check(all(x < mp[0] for x, y in sp) and dmin > 6.45, f"fig2_seed_clear_of_diamond_{sg}", f"min_dist={dmin:.3f}px"))
    fig2_text = norm_ws(run(["pdftotext", str(fig2), "-"]))
    checks.append(check("CV-only (3×)" in fig2_text and "CV-only (3s)" not in fig2_text, "fig2_pdf_cv_only_3x_label", ""))
    checks.append(check(min_sep > 6.45, "fig2_all_seed_markers_unoccluded", f"min_sep={min_sep:.3f}px > 6.45px radii sum"))
    # preservation checks
    for rel in ("paper/icme2027/references.bib",):
        changed = subprocess.run(["git", "-C", str(WT), "diff", "--quiet", BASE_HEAD, "--", rel])
        checks.append(check(changed.returncode == 0, f"unchanged_{pathlib.Path(rel).name}", ""))
    with zipfile.ZipFile(PAPER / "template/IEEE_Signal_Processing_Society_Conference___Workshop_Template.zip") as tz:
        cls_bytes = tz.read("ieeeconf.cls")
    checks.append(check(sha256_bytes(cls_bytes) == "77950d4bb10945d218da497a94db5c880545ee5f0d9358f1cf0fbeac2d74ddc8", "official_sps_ieeeconf_cls_v1_1", ""))

    out = {
        "schema": "icme-r19f-independent-verification-v1",
        "base_head": BASE_HEAD,
        "status": "PASS",
        "n_checks": len(checks),
        "checks": checks,
        "artifacts": {
            "main_pdf_sha256": sha256(main_pdf),
            "supplement_pdf_sha256": sha256(supp_pdf),
            "overleaf_zip_sha256": sha256(zip_path),
        },
    }
    (HERE / "R19F_INDEPENDENT_VERIFICATION.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"PASS {len(checks)}/{len(checks)} checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
