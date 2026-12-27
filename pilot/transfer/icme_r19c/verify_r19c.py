#!/usr/bin/env python3
"""Independent verification for ICME-R19C rewrite/consistency corrections.

Reads frozen public-safe aggregate receipts and the final manuscript/build
artifacts only. Writes R19C_INDEPENDENT_VERIFICATION.json next to this script.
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
BASE_HEAD = "0512afe5ae0890fe474a38ab2723ddbb6504fa6c"


def check(cond: bool, label: str, detail: str = "") -> dict:
    if not cond:
        raise AssertionError(f"FAIL {label}: {detail}")
    return {"check": label, "status": "PASS", "detail": detail}


def run(cmd: list[str]) -> str:
    return subprocess.check_output(cmd, text=True)


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    checks: list[dict] = []
    main_tex = (PAPER / "main.tex").read_text(encoding="utf-8")
    supp_tex = (PAPER / "supplement.tex").read_text(encoding="utf-8")
    bib = (PAPER / "references.bib").read_text(encoding="utf-8")

    # 1. Source-evidence recomputation (cached public-safe aggregate receipts).
    replay = json.loads(
        (WT / "pilot/transfer/icme_r19b0/R19B1_GATE1_REPLAY.json").read_text()
    )
    per_run = replay["per_run"]
    nmse_gt = sum(int(r["nmse_gt_D0"]) for r in per_run)
    f1_n9 = sum(int(r["F1_A_eq_N9"]) for r in per_run)
    win_a = sum(int(r["win_persist_A"]) for r in per_run)
    win_c = sum(int(r["win_persist_C"]) for r in per_run)
    win_1se = sum(int(r["win_persist_1SE"]) for r in per_run)
    mean_abs_dk = sum(float(r["r_mean_abs_Dk"]) for r in per_run) / len(per_run)
    abs_mean_dk = sum(float(r["r_abs_mean_Dk"]) for r in per_run) / len(per_run)
    pct = [float(r["r_pct_le_D0"]) for r in per_run]
    checks.append(check((nmse_gt, len(per_run) * 103) == (607, 618), "replay_nmse_gt_D0_607_of_618", f"{nmse_gt}/618 = {100*nmse_gt/618:.1f}%"))
    checks.append(check(f1_n9 == 0, "replay_F1_A_eq_N9_0_of_618", str(f1_n9)))
    checks.append(check((win_a, win_c, win_1se) == (583, 464, 618), "replay_winner_persistence", f"{win_a}/{win_c}/{win_1se}"))
    checks.append(check(abs(100 * win_a / 618 - 94.3) < 0.05, "adaptive_persistence_94.3pct", f"{100*win_a/618:.4f}%"))
    checks.append(check(abs(mean_abs_dk - 0.000943) < 0.0000006, "individual_shift_mean_magnitude_0.000943", f"{mean_abs_dk:.9f}"))
    checks.append(check(abs(abs_mean_dk - 0.000050) < 0.0000006, "signed_shift_average_magnitude_0.000050", f"{abs_mean_dk:.9f}"))
    checks.append(check(abs(pct.count(99.02912621359224) - 1) == 0 and pct.count(100.0) == 5, "percentile_ties_102_of_103_once_103_of_103_five_times", str(pct)))
    r19b0 = json.loads((WT / "pilot/transfer/icme_r19b0/R19B0_EVIDENCE_AUDIT.json").read_text())
    checks.append(check(r19b0["temporal_controls_103_shifts"]["pearson_D_r_individual_shift_sd_range"] == [0.0011, 0.00131], "individual_shift_sd_range", "0.00110-0.00131"))

    # Original Pearson magnitude and metric sensitivity from R18XV real-data audit.
    r18xv = json.loads((WT / "pilot/transfer/icme_r18xv/R18XV_REAL_DATA_AUDIT.json").read_text())
    ps = r18xv["pearson_r_restricted_shift"]
    orig = float(ps["mean_abs_D_r_orig"])
    shift_exp = float(ps["mean_abs_D_r_shift_expectation"])
    checks.append(check(abs(orig - 0.004668451168299944) < 1e-12, "original_pearson_magnitude_0.004668", f"{orig:.9f}"))
    checks.append(check(abs(shift_exp - 0.00004962750052503879) < 1e-12, "shift_expectation_0.000050", f"{shift_exp:.9f}"))
    checks.append(check(abs(100 * (1 - shift_exp / orig) - 98.93696005942992) < 1e-9, "total_collapse_98.9pct", "98.94%"))
    checks.append(check(abs(mean_abs_dk / orig - 0.202) < 0.002, "individual_attenuation_about_80pct", f"{100*(1-mean_abs_dk/orig):.1f}% lower"))
    ms = r18xv["metric_sensitivity_120_rows"]
    checks.append(check(ms["pref_counts"] == {"nmse": {"N3": 79, "N6": 41}, "r": {"N3": 120}, "r2": {"N3": 38, "N6": 82}}, "metric_preferences_79_41_120_38_82", str(ms["pref_counts"])))
    checks.append(check((ms["disagree_nmse_vs_r"], ms["disagree_nmse_vs_r2"], ms["disagree_r_vs_r2"], ms["n9_prefs_all_metrics"]) == (41, 41, 82, 0), "metric_disagreements_41_41_82_0_N9", "PASS"))

    # deltaD decomposition from frozen per-seed CSV.
    rows = list(csv.DictReader(open(WT / "pilot/transfer/icme_r16d/R16D_DELTA_D_DECOMPOSITION.csv")))
    joint = [r for r in rows if r["cond"] == "joint_historical"]
    d_mean = sum(float(r["delta_D"]) for r in joint) / 3
    f1_mean = sum(float(r["delta_F1"]) for r in joint) / 3
    c1_mean = sum(float(r["delta_C1"]) for r in joint) / 3
    share = abs(c1_mean) / (abs(f1_mean) + abs(c1_mean))
    checks.append(check(abs(d_mean - 0.001402) < 1e-6 and abs(f1_mean - 0.000154) < 1e-6 and abs(c1_mean + 0.001248) < 1e-6, "joint_delta_D_F1_C1", f"{d_mean:.6f}/{f1_mean:.6f}/{c1_mean:.6f}"))
    checks.append(check(abs(100 * share - 89.0) < 0.05, "descriptive_C1_share_89.0pct", f"{100*share:.2f}%"))
    checks.append(check(sum(float(r["D_restricted"]) > float(r["D_orig"]) for r in rows) == 6, "D_rises_6_of_6", "PASS"))
    checks.append(check(sum(float(r["delta_F1"]) > 0 for r in rows) == 4 and sum(abs(float(r["F1_DeltaG_restricted"])) > abs(float(r["F1_DeltaG_orig"])) for r in rows) == 4 and sum(float(r["delta_C1"]) < 0 for r in rows) == 6, "F1_signed_and_abs_4_of_6_C1_falls_6_of_6", "PASS"))

    # Grouped CV possible vs evaluated partition counts.
    part = json.loads((WT / "pilot/transfer/icme_r16cr/R16CR_TASK1_DISCREPANCY_AUDIT.json").read_text())["cv_partition_collisions"]
    def ranges(key):
        return {lab: (min(e[key][lab] for e in part), max(e[key][lab] for e in part)) for lab in ("N3", "N6", "N9")}
    exp_pid = ranges("unique_participant_partitions")
    exp_slot = ranges("unique_slot_partitions")
    checks.append(check(exp_pid == {"N3": (74, 79), "N6": (117, 120), "N9": (10, 10)}, "evaluated_participant_partitions", str(exp_pid)))
    checks.append(check(exp_slot == {"N3": (1, 1), "N6": (15, 15), "N9": (9, 10)}, "evaluated_slot_partitions", str(exp_slot)))
    checks.append(check(math.comb(3, 1) * math.comb(2, 1) * math.comb(1, 1) // 6 == 1 and math.comb(6, 2) * math.comb(4, 2) * math.comb(2, 2) // 6 == 15 and math.comb(9, 3) * math.comb(6, 3) * math.comb(3, 3) // 6 == 280, "possible_balanced_partitions_1_15_280", "PASS"))

    # S9 provenance: joint-only boundary counts, alloc-only unavailable.
    b = r19b0["grouped_cv_audit"]["arm_A_upper_boundary_1e5_counts"]
    checks.append(check(b == {"F1_s42": "167/360", "F1_s1024": "165/360", "F1_s3407": "165/360", "C1_s42": "170/360", "C1_s1024": "197/360", "C1_s3407": "188/360"}, "joint_boundary_counts_provenance", str(b)))
    for seed, pair in (("42", "167 / 170"), ("1024", "165 / 197"), ("3407", "165 / 188")):
        alloc_line = [ln for ln in supp_tex.splitlines() if ln.startswith(f"Alloc.-only / {seed}")][0]
        joint_line = [ln for ln in supp_tex.splitlines() if ln.startswith(f"Joint / {seed}")][0]
        checks.append(check(alloc_line.rstrip().endswith("--- \\\\"), f"S9_alloc_only_{seed}_boundary_dash", alloc_line.split("&")[-1].strip()))
        checks.append(check(joint_line.split("&")[-1].strip().startswith(pair), f"S9_joint_{seed}_boundary_values", joint_line.split("&")[-1].strip()))

    # Definitions present in manuscript and match production source code.
    lib = (WT / "pilot/transfer/icme_r10/r10_readout_lib.py").read_text()
    hardened = (WT / "pilot/transfer/icme_r16c_audit/r16c_hardened.py").read_text()
    prod = (WT / "pilot/transfer/icme_r16cr/r16cr_production_and_temporal.py").read_text()
    checks.append(check("r2 = 1.0 - np.sum((Y - P) ** 2, axis=0) / np.sum((Y - mu_y) ** 2, axis=0)" in lib, "R2_definition_matches_code", "participant-ROI eval mean"))
    checks.append(check("scores[fi, gi] = float(np.mean(np.mean((Yv - pv) ** 2, axis=0) / var_in))" in hardened, "CV_loss_definition_matches_code", "fold/ROI MSE / inner-train variance"))
    checks.append(check("se_best = float(np.std(scores[:, idx_A], ddof=1) / math.sqrt(float(len(folds))))" in hardened and "idx_1se = int(np.where(curve <= curve[idx_A] + se_best)[0].max())" in hardened, "CV1SE_definition_matches_code", "ddof=1 fold SD/sqrt(3), largest grid alpha <= min+SE"))
    checks.append(check("pm_r[ai, li] += r_pr.mean(axis=1) / 120.0" in prod and "pm_r2[ai, li] += r2_pr.mean(axis=1) / 120.0" in prod and "pm_nmse[ai, li] += nm_p / 120.0" in prod, "aggregation_order_matches_code", "ROI -> allocations -> participants"))
    checks.append(check("evaluation $R^2_{p,r}=1-\\sum_t (Y_{p,t,r}-P_{p,t,r})^2/\\sum_t (Y_{p,t,r}-\\bar{Y}_{p,r})^2$" in main_tex, "R2_definition_in_main", "participant-ROI evaluation temporal mean"))
    checks.append(check("standard error the sample SD ($\\mathrm{ddof}=1$) of the three fold losses at the minimum divided by $\\sqrt{3}$" in main_tex, "CV1SE_definition_in_main", "PASS"))
    checks.append(check("CV loss is the mean over folds and 64 ROIs of validation MSE divided by inner training-fold ROI target variance" in main_tex, "CV_loss_definition_in_main", "PASS"))

    # Scientific consistency and requested rewrites in main/supplement.
    for bad in ("three-gate", "RQ1", "RQ2", "RQ3", "adopt", "frozen Ridge linear probes", "diagnostic extensions", "intervention variant"):
        checks.append(check(bad not in main_tex, f"absent_terminology_{bad.replace(' ', '_')}", ""))
    checks.append(check(main_tex.count("three-part") == 3, "three_part_audit_language", str(main_tex.count("three-part"))))
    checks.append(check("Only the usefulness criterion is a pass/fail gate" in main_tex, "usefulness_gate_only_in_intro", ""))
    checks.append(check("Only the usefulness criterion is a pass/fail gate" in main_tex and "only pass/fail gate" in main_tex, "usefulness_gate_only_in_caption", ""))
    checks.append(check("a design count, not an equivalent probability" in main_tex and "not a comparable probability" in main_tex, "91.3pct_vs_0_over_9_not_equivalent_probability", ""))
    checks.append(check("0/9" in main_tex, "0_over_9_design_realizations", ""))
    checks.append(check("0.004668" in main_tex and "0.000943" in main_tex and "0.000050" in main_tex, "Pearson_three_magnitudes_in_main", ""))
    checks.append(check("individual-shift attenuation" in main_tex and "signed averaging cancellation" in main_tex, "attenuation_vs_signed_cancellation", ""))
    checks.append(check("at or above $99.0\\%\\text{--}100.0\\%$" in main_tex and "ties counted as $\\le$" in main_tex, "tie_respecting_percentiles_in_main", ""))
    checks.append(check("Table~S3" in main_tex and "Table~S9" in main_tex, "temporal_tables_S3_S9_referenced", ""))
    metric_refs = [ln for ln in main_tex.splitlines() if "\\ref{tab:metric_sens}" in ln]
    checks.append(check(len(metric_refs) == 1 and "Metric choice" in metric_refs[0], "metric_Table4_reference_only_metric_ranking", str(len(metric_refs))))
    checks.append(check("607/618" in main_tex and "94.3" in main_tex, "promoted_607_of_618_and_94.3_pct", ""))
    checks.append(check("unanimous $N_3$ preference" in main_tex and "negative CBraMod $R^2$" in main_tex and "Table~\\ref{tab:external_controls}" in main_tex, "external_unanimous_N3_negative_R2_controls", ""))
    checks.append(check("depending on teacher specification" in main_tex and "not population prevalence" in main_tex, "synthetic_dependence", ""))
    checks.append(check("descriptive $89.0\\%$" in main_tex and "not causal" in main_tex, "descriptive_89pct_qualification", ""))
    checks.append(check("Additional sensitivity analyses (Supplement~S7--S9, Tables~S5--S8)" in main_tex, "diagnostic_extensions_compressed_to_pointer", ""))
    checks.append(check("74\\text{--}79" in supp_tex and "117\\text{--}120" in supp_tex and "9\\text{--}10" in supp_tex, "possible_vs_evaluated_separated_in_supplement", ""))
    checks.append(check("Joint $A@10^5$" in supp_tex and "joint-run only" in supp_tex, "S9_joint_only_header_and_note", ""))

    # New primary references and verified metadata.
    for key in ("bouthillier2021accounting", "hewitt2019designing", "gauran2024exhaustive"):
        checks.append(check(key in bib and f"\\cite{{{key}}}" in main_tex, f"cited_new_reference_{key}", ""))
    checks.append(check("Accounting for Variance in Machine Learning Benchmarks" in bib and "Proceedings of Machine Learning and Systems (MLSys)" in bib and "year={2021}" in bib, "bouthillier_metadata", ""))
    checks.append(check("Designing and Interpreting Probes with Control Tasks" in bib and "EMNLP-IJCNLP" in bib and "pages={2733--2743}" in bib and "10.18653/v1/D19-1275" in bib, "hewitt_liang_metadata", ""))
    checks.append(check("Predictive Performance Test based on the Exhaustive Nested Cross-Validation for High-dimensional data" in bib and "arXiv:2408.03138" in bib and "year={2024}" in bib, "gauran_metadata", ""))

    # Frozen visuals and no new experiments/data.
    for rel in (
        "paper/icme2027/figures/fig1_mechanism.pdf",
        "paper/icme2027/figures/fig2_stability_vs_design.pdf",
        "paper/icme2027/figures/fig3_temporal_and_delta_d.pdf",
        "paper/icme2027/figures/fig4_synthetic_reversals.pdf",
    ):
        changed = subprocess.run(["git", "-C", str(WT), "diff", "--quiet", BASE_HEAD, "--", rel])
        checks.append(check(changed.returncode == 0, f"visual_unchanged_{pathlib.Path(rel).name}", sha256(WT / rel)[:16]))

    # Build/PDF checks.
    main_pdf = PAPER / "main_anonymous_icme2027.pdf"
    supp_pdf = PAPER / "supplement_anonymous_icme2027.pdf"
    for pdf, name, max_pages in ((main_pdf, "main", 6), (supp_pdf, "supplement", 10)):
        info = run(["pdfinfo", str(pdf)])
        pages = int(re.search(r"Pages:\s+(\d+)", info).group(1))
        size = re.search(r"Page size:\s+([^\n]+)", info).group(1).strip()
        checks.append(check(pages <= max_pages, f"{name}_pdf_page_count", str(pages)))
        checks.append(check("612 x 792 pts (letter)" in size, f"{name}_pdf_us_letter", size))
        fonts = run(["pdffonts", str(pdf)])
        checks.append(check("Type 3" not in fonts, f"{name}_pdf_zero_type3_fonts", ""))
        checks.append(check(all(line.split()[-5:-4] == ["yes"] for line in fonts.splitlines()[2:] if line.strip()), f"{name}_pdf_fonts_embedded", ""))
        imgs = [ln for ln in run(["pdfimages", "-list", str(pdf)]).splitlines()[2:] if ln.strip()]
        checks.append(check(len(imgs) == 0, f"{name}_pdf_zero_raster_images", str(len(imgs))))
        text = run(["pdftotext", str(pdf), "-"])
        checks.append(check("Author names withheld for review" in info, f"{name}_pdf_anonymous_metadata", ""))
        checks.append(check(not re.search(r"\bR(16|18|19)[A-Z0-9-]*\b|/panfs/|codex/|jiangm5", text), f"{name}_pdf_no_internal_identifiers", ""))
    main_text = run(["pdftotext", str(main_pdf), "-"])
    for token in ("three-part", "607/618", "94.3", "0.004668", "0.000943", "0.000050", "0.001711", "Bouthillier", "Gauran", "Hewitt"):
        checks.append(check(token in main_text, f"main_pdf_contains_{token}", ""))
    supp_text = " ".join(run(["pdftotext", str(supp_pdf), "-"]).split())
    for token in ("74–79", "117–120", "Joint A@10", "joint-run only"):
        checks.append(check(token in supp_text, f"supp_pdf_contains_{token}", ""))

    zip_path = PAPER / "overleaf_icme2027_r19c.zip"
    with zipfile.ZipFile(zip_path) as zf:
        names = sorted(zf.namelist())
    expected = sorted([
        "main.tex", "supplement.tex", "references.bib", "IEEEtran.bst", "ieeeconf.cls", "IEEEtran.cls",
        "figures/", "figures/fig1_mechanism.pdf", "figures/fig2_stability_vs_design.pdf",
        "figures/fig3_temporal_and_delta_d.pdf", "figures/fig4_synthetic_reversals.pdf",
    ])
    checks.append(check(names == expected, "overleaf_zip_clean_expected_contents", str(names)))
    checks.append(check(not any(n.endswith((".aux", ".log", ".bbl", ".blg", ".out")) for n in names), "overleaf_zip_no_build_artifacts", ""))

    # Optional build-log check if a build directory is passed.
    if len(sys.argv) > 1:
        bdir = pathlib.Path(sys.argv[1])
        for logname in ("main.log", "supplement.log"):
            log = (bdir / logname).read_text(errors="replace")
            issues = [ln for ln in log.splitlines() if re.search(r"Overfull|Undefined control|LaTeX Error|Package .* Warning|Error", ln)]
            checks.append(check(not issues, f"build_log_{logname}_clean", f"{len(issues)} issues"))

    out = {
        "schema": "icme-r19c-independent-verification-v1",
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
    (HERE / "R19C_INDEPENDENT_VERIFICATION.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"PASS {len(checks)}/{len(checks)} checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
