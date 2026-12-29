#!/usr/bin/env python3
"""ICME-R23B independent verification of figures, text, build, ZIP, and preservation."""
from __future__ import annotations

import csv
import hashlib
import json
import pathlib
import re
import shutil
import subprocess
import tempfile
import zipfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
P = WT / "pilot/transfer"
PAPER = WT / "paper/icme2027"
TEMPLATE = PAPER / "template/IEEE_Signal_Processing_Society_Conference___Workshop_Template.zip"
ZIP = PAPER / "overleaf_icme2027_r23b.zip"
BASE = "9b62a844b4c78d1f878b64dd4a8ae56e0edce745"


def nws(s: str) -> str:
    return " ".join(s.split())


def read_json(path: pathlib.Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: pathlib.Path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(cmd, cwd=None):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


def close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)), abs(float(b)))


def feat(fn, *args):
    return (fn(*args) if callable(fn) else fn)


def main() -> int:
    checks, ledger = [], []

    def add(cid, cond, section, loc, claim, source, verified, detail=""):
        status = "PASS" if bool(cond) else "FAIL"
        checks.append({"id": cid, "status": status, "detail": str(detail)})
        ledger.append({
            "claim_id": cid, "section": section, "manuscript_location": loc,
            "claim_text": claim, "source_artifact": source,
            "verified_value": str(verified), "status": status,
        })

    main_text = (PAPER / "main.tex").read_text(encoding="utf-8")
    supp_text = (PAPER / "supplement.tex").read_text(encoding="utf-8")
    main_n = nws(main_text)
    supp_n = nws(supp_text)
    main_pdf = PAPER / "main_anonymous_icme2027.pdf"
    supp_pdf = PAPER / "supplement_anonymous_icme2027.pdf"
    main_pt = run(["pdftotext", str(main_pdf), "-"]).stdout
    supp_pt = run(["pdftotext", str(supp_pdf), "-"]).stdout
    main_pn = nws(main_pt)
    supp_pn = nws(supp_pt)
    old_main = run(["git", "show", f"{BASE}:paper/icme2027/main.tex"], cwd=WT).stdout
    old_supp = run(["git", "show", f"{BASE}:paper/icme2027/supplement.tex"], cwd=WT).stdout

    data = read_json(HERE / "R23B_FIGURE_DATA.json")
    assert data.get("stage") == "ICME-R23B"

    # prior verification receipts -------------------------------------------
    r23a = read_json(P / "icme_r23a/R23A_INDEPENDENT_VERIFICATION.json")
    r20c = read_json(P / "icme_r20c/R20C_INDEPENDENT_VERIFICATION_RECEIPT.json")
    r16d = read_json(P / "icme_r16d/R16D_INDEPENDENT_VERIFICATION_RECEIPT.json")
    add("S01", r23a.get("status") == "PASS" and r23a.get("n_fail", 0) == 0 and
        r20c.get("status") == "PASS" and r16d.get("status") == "PASS",
        "sources", "prior receipts", "R23A, R20C, and R16D verification receipts pass",
        "R23A/R20C/R16D receipts", "PASS")

    # text, terminology, and semantics --------------------------------------
    old_title = re.search(r"\\title\{(.*?)\}", old_main).group(1)
    new_title = re.search(r"\\title\{(.*?)\}", main_text).group(1)
    abs_match = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main_text, re.S)
    abs_raw = abs_match.group(1) if abs_match else ""
    dd = re.sub(r"\$[^$]*\$", "X", abs_raw)
    dd = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?(?:\{[^{}]*\})?", " ", dd)
    dd = re.sub(r"[{}]", " ", dd)
    abs_words = len([w for w in dd.split() if re.search(r"[A-Za-z0-9]", w)])
    add("T01", new_title == old_title and 100 <= abs_words <= 150 and
        not re.search(r"ds007216|B360|B720|B1440|N_?[369]\b|F_?[12]\b|C_?[12]\b", abs_raw),
        "text", "title; abstract", "Title preserved; abstract 100-150 words without internal dataset/budget notation",
        "main.tex", f"words={abs_words}; title_preserved={new_title == old_title}")

    add("T02",
        "the CBraMod-minus-band-power allocation-gain interaction ($+0.004487$), distinct from $\\Delta G$ and $D$, was opposite the historical expectation" in main_n and
        "A separate prospective ds007216 comparison (Adaptive CV, $B=360$) tested the CBraMod-versus-band-power difference in the $N_3$-versus-$N_9$ allocation gain" in supp_n and
        "mean $+0.004487$" in supp_n and "distinct from the readout contrasts $\\Delta G$ and $D$" in supp_n and
        "Arm A" not in main_text and "Arm A" not in supp_text,
        "semantics", "RQ1; Supplement S1", "+0.004487 is the Adaptive-CV CBraMod-minus-band-power N3-versus-N9 allocation-gain interaction, distinct from Delta-G and D",
        "main.tex; supplement.tex; R10 primary_result", "+0.004487; distinct estimand wording present")

    add("T03",
        "Window redraws create new partitions" in main_n and
        "inner-CV variation changes folds or penalty paths with allocation windows fixed" in main_n and
        "Evaluation bootstrap resamples held-out participants with design and fitted probe fixed" in main_n and
        "varied inner-CV folds (three seeds)" in main_n and
        "redrawn training windows with historical inner-CV (three seeds)" in main_n and
        "both redrawn (three seeds)" in main_n and
        "30 pre-specified inner-CV seeds on fixed historical allocations" in main_n,
        "semantics", "Framework; Experimental Design", "Training-window redraws, inner-CV variation, and evaluation bootstrap are separately defined; three-seed alternatives and 30 fixed-allocation seeds are distinguished",
        "main.tex", "verified")

    add("T04",
        "$D^{(r)}$ is the Pearson interaction contrast (a contrast of allocation gains, not a raw correlation)" in main_n and
        "built from correlation-based allocation gains rather than a raw correlation" in main_n and
        "not raw correlation" in main_n and
        "Fig.~\\ref{fig:temporal}D" not in main_text and
        "Fig.~\\ref{fig:temporal}C" in main_text,
        "semantics", "Framework; RQ2; Fig.3 caption", "D^(r) is explicitly a Pearson interaction contrast, not a raw correlation; panel references point to Fig.3C",
        "main.tex", "verified")

    forbidden = ["ordered", "bridge26", "complete-useful", "read-only", "Arm A", "Arm-A",
                 "9-fit", "3-held", "training-core", "single-arm", "unqualified"]
    hits = {t: len(re.findall(re.escape(t), main_pn + " " + supp_pn, re.I)) for t in forbidden}
    add("T05", all(v == 0 for v in hits.values()) and "Arm A" not in main_text and "Arm A" not in supp_text,
        "terminology", "main.pdf; supplement.pdf", "Unexplained project/preprocessing jargon is absent from both rendered documents",
        "pdftotext main/supp", str(hits))

    # tables and captions ---------------------------------------------------
    table1_tokens = ["ds007216 (quasi-rest, OpenNeuro)", "Historical design audit",
                     "ds003768 (resting run 2, OpenNeuro)", "Prospective external check",
                     "ds002725 (music, OpenNeuro)", "Exploratory check",
                     "VU Resting (NeuroBOLT~\\cite{li2024neurobolt})", "Retrospective discovery"]
    t1_block_m = re.search(r"\\caption\{Four non-pooled.*?\\end\{table\*", main_text, re.S)
    t1_block = t1_block_m.group(0) if t1_block_m else ""
    pos = [t1_block.find(x) for x in ["ds007216", "ds003768", "ds002725", "VU Resting (NeuroBOLT"]]
    add("T06", all(x in t1_block for x in table1_tokens) and pos == sorted(pos) and min(pos) >= 0,
        "tables", "Table 1", "Table 1 is ordered by results role and uses plain-language roles and outcomes",
        "main.tex Table 1", f"order_positions={pos}")

    t2_rows = [
        ("+.00171", "[+.00030,+.00312]", ".022/.015", "9/12"),
        ("-.00061", "[-.00261,+.00139]", ".518/.608", "6/12"),
        ("+.00270", "[+.00151,+.00389]", ".0004/.0005", "12/12"),
        ("+.00338", "[+.00221,+.00455]", ".0001/.0005", "12/12"),
        ("+.00218", "[+.00135,+.00301]", ".0001/.0005", "12/12"),
        ("+.00104", "[+.00020,+.00188]", ".020/.024", "9/12"),
        ("+.00317", "[+.00167,+.00467]", ".0007/.0010", "11/12"),
    ]
    table2_ok = all(all(tok in main_n for tok in row) for row in t2_rows)
    table2_defs = all(x in main_n for x in [
        "five negative controls", "evaluation-only cyclic target shifts with predictions fixed",
        "full-refit cyclic shifts of features and targets",
        "participant-mismatch derangement rotating targets across participants",
        "Key takeaway: primary $D$ is positive ($0.00171$) but models fail the usefulness gate",
        "four controls exceed it and no strict reversal arises",
    ])
    add("T07", table2_ok and table2_defs,
        "tables", "Table 2", "Table 2 retains all primary/sensitivity/negative-control values and defines negative controls and key takeaway",
        "main.tex Table 2; R23A base table", "7/7 value rows preserved; definitions present")

    cap_checks = {
        "fig1": ["Three-question overview", "$B=360$", "20 $N_6$ and 5 $N_9$",
                 "retrospective 95\\% cutoff", "91.3\\% $N_9$", "separate design",
                 "NeuroBOLT discovery", "$B=1440$", "0.773\\%", "different cohorts"],
        "fig2": ["Design sensitivity on ds007216", "$0.9734$; not 1", "training-mean baseline",
                 "30 inner-CV seeds on fixed historical allocations", "sorted by $G_{69}$",
                 "solid bars have $\\geq95\\%$ retrospective support", "hatched bars are 5 $N_6$ seeds below cutoff",
                 "historical seed is shown separately", "dashed line is the retrospective 95\\% cutoff",
                 "historical 91.3\\% $N_9$ support is a separate design"],
        "fig3": ["Temporal specificity and Pearson interaction", "$+0.00433$", "$+0.00138$", "$+0.00376$",
                 "$+0.00514$", "$-0.00004$", "$-0.00076$", "$-0.00081$", "six nested runs",
                 "restricted shifts", "$k=9\\dots111$", "historical reference (separate)", "$+0.00840$",
                 "$+0.01005$", "$|D^{(r)}|$", "not raw correlation", "log scale", "Supplement Fig.~S1"],
        "fig4": ["Useful disagreement in retrospective discovery and synthetic data", "NeuroBOLT discovery",
                 "$B=1440$", "retrospective, no external validation", "Adaptive CV (circles)",
                 "matched-df (squares)", "95\\% participant CIs", "19-channel", "26-channel",
                 "max regret 0.773\\%", "Synthetic endpoint reversals", "$\\pm1.96$ SE",
                 "six pairs across three synthetic target/noise settings", "dagger: offset-dependent",
                 "Synthetic directional regret", "max 5.75\\%", "Real and synthetic results are not comparable"],
    }
    cap_ok = all(all(tok in main_n for tok in toks) for toks in cap_checks.values())
    add("T08", cap_ok, "captions", "Figs. 1-4", "All four figure captions are short, self-contained, define cohorts/endpoints/CIs, distinguish real/synthetic and historical/retrospective scope",
        "main.tex captions", "all required tokens present")

    add("T09", "\\includegraphics[width=\\textwidth]{figures/fig1_questions_r23b.pdf}" in main_text and
        "\\includegraphics[width=\\textwidth]{figures/fig2_allocation_evidence_r23b.pdf}" in main_text and
        "\\includegraphics[width=\\textwidth]{figures/fig3_energy_alignment_r23b.pdf}" in main_text and
        "\\includegraphics[width=\\textwidth]{figures/fig4_useful_disagreement_r23b.pdf}" in main_text and
        "\\includegraphics[width=\\columnwidth]{figures/figS1_delta_d_comparator_r23b.pdf}" in supp_text and
        "figures/fig1_mechanism.pdf" not in main_text and "figures/fig2_stability_vs_design.pdf" not in main_text,
        "assets", "main.tex; supplement.tex", "Main uses only the four new R23B figure PDFs; Supplement uses Fig. S1; old main figure assets are not referenced",
        "main.tex; supplement.tex", "verified")

    # independent plotted-data verification --------------------------------
    curves = read_csv(P / "icme_r16a/FIG1_F1_ALLOC_CURVES.csv")
    orig_curves = [r for r in curves if r["mode"] == "orig"]
    seeds_raw = read_csv(P / "icme_r20c/R20C_DS007216_PER_SEED.csv")
    summary = read_json(P / "icme_r20c/R20C_DS007216_SUMMARY.json")
    r16cr = read_json(P / "icme_r16cr/R16CR_SUMMARY.json")
    anchors = r16cr["historical_r16c_anchors"]
    f1ac = next(r for r in read_csv(P / "icme_r16a/FIG2B_F1_4TERM_DECOMP.csv")
                if r["rep"] == "F1" and r["arm_a"] == "A" and r["arm_b"] == "C_rho0.01")
    pair_rows = read_csv(P / "icme_r20c/R20C_P6B1_PAIR_AUDIT.csv")
    focus_rows = [r for r in pair_rows if r["focus_A_vs_C_B1440"] == "True"]
    prefs = {k: int(v) for k, v in summary["new_30_seeds"]["pref_counts"].items()}
    support = {int(r["seed"]): (r["pref"], float(r["boot_pref_rate_" + r["pref"]])) for r in seeds_raw}
    ge95 = {k: sum(1 for p, s in support.values() if p == k and s >= 0.95) for k in ("N6", "N9")}
    below_n6 = sum(1 for p, s in support.values() if p == "N6" and s < 0.95)
    hist = summary["historical_comparison"]
    hist_support = 100.0 * float(hist["historical_conditional_bootstrap_N9_preference_stability"])
    z = float(next(r for r in orig_curves if r["arm"] == "A" and r["allocation"] == "N3")["zero_nmse"])
    hist_vals = {k: float(anchors[k]["D_F1_C1_AC"]) for k in ("orig_k0", "full_circ", "restricted_9_111")}
    real_regret = 100.0 * max(float(r["max_rel_regret_global"]) for r in focus_rows)

    f1 = data["fig1"]
    f1_ok = (
        f1["budget"] == 360 and f1["allocations"] == {"N3": [3, 120], "N6": [6, 60], "N9": [9, 40]} and
        int(f1["preference_counts"]["N3"]) == prefs.get("N3", 0) and
        int(f1["preference_counts"]["N6"]) == prefs["N6"] and int(f1["preference_counts"]["N9"]) == prefs["N9"] and
        f1["high_support"]["N6"] == ge95["N6"] and f1["high_support"]["N9"] == ge95["N9"] and
        f1["high_support"]["N6_below"] == below_n6 and close(f1["high_support"]["cutoff"], 0.95) and
        close(f1["historical_bootstrap_N9"] * 100.0, hist_support, 1e-12) and
        close(f1["zero_predictor_nmse"], z) and
        close(f1["historical_D"]["original"], hist_vals["orig_k0"]) and
        close(f1["historical_D"]["full_circular"], hist_vals["full_circ"]) and
        close(f1["historical_D"]["restricted"], hist_vals["restricted_9_111"]) and
        f1["real_focus_pairs"] == len(focus_rows) == 4 and
        close(f1["real_max_relative_regret_pct"], real_regret, 1e-12) and
        close(f1["energy_terms"]["mean_energy"], float(f1ac["Gdiff_mean_energy"])) and
        close(f1["energy_terms"]["temp_variance"], float(f1ac["Gdiff_temp_energy"])) and
        close(f1["energy_terms"]["mean_alignment"], float(f1ac["Gdiff_mean_align"])) and
        close(f1["energy_terms"]["temp_alignment"], float(f1ac["Gdiff_temp_align"]))
    )
    add("F01", f1_ok, "figures", "Fig. 1", "All Fig. 1 plotted values and annotations match R16A/R20C/R16CR sources",
        "FIG1_F1_ALLOC_CURVES.csv; R20C summary/per-seed/P6B1; R16CR; FIG2B_F1_4TERM_DECOMP.csv",
        f"prefs={prefs}; ge95={ge95}; below={below_n6}; hist_boot={hist_support:.4f}; regret={real_regret:.6f}")

    # Fig. 2 curves and all 30 sorted seeds
    f2 = data["fig2"]
    arm_map = {"A": "A", "C_rho0.01": "C_rho0.01", "CV_1SE": "CV_1SE"}
    f2_curves_ok = True
    for arm in arm_map:
        sub = {r["allocation"]: r for r in orig_curves if r["arm"] == arm}
        for k in ("N3", "N6", "N9"):
            got = f2["historical_curves"][arm][k]
            f2_curves_ok &= close(got["nmse"], float(sub[k]["nmse_mean"]))
            f2_curves_ok &= close(got["tm"], float(sub[k]["trainmean_nmse"]))
            f2_curves_ok &= close(got["zero"], float(sub[k]["zero_nmse"]))
    expected_seeds = []
    for r in seeds_raw:
        p = r["pref"]
        expected_seeds.append({
            "seed": int(r["seed"]), "pref": p, "d69": float(r["d69_mean"]),
            "G39": float(r["G39_mean"]), "support": float(r["boot_pref_rate_" + p]),
            "margin": float(r["preference_margin"]),
        })
    expected_seeds.sort(key=lambda x: x["d69"])
    got_seeds = f2["seeds_sorted_by_d69"]
    seeds_ok = len(got_seeds) == len(expected_seeds) == 30 and all(
        int(a["seed"]) == b["seed"] and a["pref"] == b["pref"] and
        close(a["d69"], b["d69"]) and close(a["G39"], b["G39"]) and
        close(a["support"], b["support"]) and close(a["margin"], b["margin"])
        for a, b in zip(got_seeds, expected_seeds)
    ) and all(got_seeds[i]["d69"] <= got_seeds[i + 1]["d69"] for i in range(29))
    f2_ref = f2["historical_reference"]
    f2_ok = (
        f2_curves_ok and seeds_ok and
        f2_ref["seed"] == int(hist["historical_seed"]) and close(f2_ref["d69"], float(hist["historical_d69"])) and
        close(f2_ref["boot_N9_support"] * 100.0, hist_support, 1e-12) and f2_ref["pref"] == "N9" and
        close(f2["zero_predictor_nmse"], z) and
        f2["seed_preferences"]["N6"] == prefs["N6"] and f2["seed_preferences"]["N9"] == prefs["N9"] and
        f2["support_ge_95_by_pref"]["N6"] == ge95["N6"] and f2["support_ge_95_by_pref"]["N9"] == ge95["N9"]
    )
    add("F02", f2_ok, "figures", "Fig. 2", "All Fig. 2 historical curves, all 30 sorted seed bars/supports, preference counts, and historical reference match sources",
        "FIG1_F1_ALLOC_CURVES.csv; R20C summary/per-seed", f"30 seeds sorted; prefs={prefs}; ge95={ge95}")

    # Fig. 3
    dec = f1ac
    dd_rows = read_csv(P / "icme_r16d/R16D_DELTA_D_DECOMPOSITION.csv")
    replay = read_json(P / "icme_r19b0/R19B1_GATE1_REPLAY.json")["per_run"]
    ver16d = read_json(P / "icme_r16d/R16D_INDEPENDENT_VERIFICATION_RECEIPT.json")
    jp = ver16d["pooled_delta_D_3seed_participant_avg"]["joint_historical"]
    orig_abs = float(np.mean([float(r["r_abs_D0"]) for r in replay]))
    mean_indiv = float(np.mean([float(r["r_mean_abs_Dk"]) for r in replay]))
    signed_avg = float(np.mean([float(r["r_abs_mean_Dk"]) for r in replay]))
    f3 = data["fig3"]
    f3_energy_ok = all(close(f3["energy_terms"][k], float(dec[col])) for k, col in [
        ("mean_energy", "Gdiff_mean_energy"), ("temp_variance", "Gdiff_temp_energy"),
        ("mean_alignment", "Gdiff_mean_align"), ("temp_alignment", "Gdiff_temp_align"),
        ("total_delta_G", "Gdiff_nmse"),
    ])
    got_runs = f3["D_runs"]
    runs_ok = len(got_runs) == len(dd_rows) == 6 and all(
        a["cond"] == b["cond"] and int(a["seed"]) == int(b["seed"]) and
        close(a["D_orig"], float(b["D_orig"])) and close(a["D_restricted"], float(b["D_restricted"]))
        for a, b in zip(got_runs, dd_rows)
    ) and all(a["D_restricted"] > a["D_orig"] for a in got_runs)
    jd = f3["delta_D_joint"]
    f3_joint_ok = (
        close(jd["delta_D"], jp["delta_D"]["mean"]) and
        close(jd["delta_D_ci"][0], jp["delta_D"]["ci_low"]) and close(jd["delta_D_ci"][1], jp["delta_D"]["ci_high"]) and
        close(jd["delta_F1"], jp["delta_F1"]["mean"]) and
        close(jd["delta_F1_ci"][0], jp["delta_F1"]["ci_low"]) and close(jd["delta_F1_ci"][1], jp["delta_F1"]["ci_high"]) and
        close(jd["delta_C1"], jp["delta_C1"]["mean"]) and
        close(jd["delta_C1_ci"][0], jp["delta_C1"]["ci_low"]) and close(jd["delta_C1_ci"][1], jp["delta_C1"]["ci_high"]) and
        close(jd["c1_share"], jp["descriptive_signed_C1_share"])
    )
    fp = f3["pearson"]
    f3_pearson_ok = (
        close(fp["original_abs_D_r"], orig_abs) and
        close(fp["mean_individual_abs_D_r"], mean_indiv) and
        close(fp["signed_average_abs_D_r"], signed_avg) and
        close(fp["attenuation_pct"], 100.0 * (1.0 - mean_indiv / orig_abs)) and
        close(fp["cancellation_pct"], 100.0 * (1.0 - signed_avg / orig_abs)) and
        close(fp["beyond_attenuation_pct"], 100.0 * (1.0 - signed_avg / mean_indiv))
    )
    add("F03", f3_energy_ok and runs_ok and f3_joint_ok and f3_pearson_ok,
        "figures", "Fig. 3", "Fig. 3 energy decomposition, six-run shift pairs, historical anchors, joint delta estimates/CIs, and Pearson attenuation match sources",
        "FIG2B_F1_4TERM_DECOMP.csv; R16D decomposition/receipt; R19B0 replay; R16CR anchors",
        f"pearson={orig_abs:.6f}->{mean_indiv:.6f}->{signed_avg:.6f}")

    # Fig. 4 and Fig. S1
    syn = read_csv(P / "icme_r16a/FIG3_SYNTHETIC_REVERSALS_REGRET.csv")
    focus_order = ["F1_ordered", "F2_ordered", "F1_bridge26", "F2_bridge26"]
    focus = {r["variant"]: r for r in focus_rows}
    labels = {"F1_ordered": "CBraMod 19-channel", "F2_ordered": "LaBraM 19-channel",
              "F1_bridge26": "CBraMod 26-channel", "F2_bridge26": "LaBraM 26-channel"}
    f4 = data["fig4"]
    real_ok = len(f4["real"]) == 4
    for i, v in enumerate(focus_order):
        got = f4["real"][i]
        src = focus[v]
        real_ok &= got["variant"] == v and got["label"] == labels[v] and got["pref_x"] == "N" + src["pref_x"] and got["pref_y"] == "N" + src["pref_y"]
        for gk, sk in [("gx", "G69_x_mean"), ("gx_lo", "G69_x_ci95_t_low"), ("gx_hi", "G69_x_ci95_t_high"),
                       ("gy", "G69_y_mean"), ("gy_lo", "G69_y_ci95_t_low"), ("gy_hi", "G69_y_ci95_t_high")]:
            real_ok &= close(got[gk], float(src[sk]))
        real_ok &= close(got["regret"], 100.0 * float(src["max_rel_regret_global"]))
    syn_ok = len(f4["synthetic"]) == len(syn) == 6
    for got, src in zip(f4["synthetic"], syn):
        for gk, sk in [("condition", "condition"), ("teacher", "teacher"), ("snr", "snr_stratum"),
                       ("arm_a", "arm_a"), ("arm_b", "arm_b"), ("mechanism_class", "mechanism_class")]:
            syn_ok &= got[gk] == src[sk]
        for gk, sk in [("ga_orig", "ga_orig"), ("gb_orig", "gb_orig"),
                       ("ga_se_orig", "ga_se_orig"), ("gb_se_orig", "gb_se_orig"),
                       ("rel_min_ab_orig", "rel_min_ab_orig"), ("rel_min_ba_orig", "rel_min_ba_orig")]:
            syn_ok &= close(got[gk], float(src[sk]))
    max_syn = 100.0 * max(max(float(r["rel_min_ab_orig"]), float(r["rel_min_ba_orig"])) for r in syn)
    f4_ok = (real_ok and syn_ok and close(f4["real_max_relative_regret_pct"], real_regret, 1e-12) and
             close(f4["max_synthetic_regret_pct"], max_syn) and
             close(real_regret, 0.7734992609137235) and close(max_syn, 5.748801626172442))
    add("F04", f4_ok, "figures", "Fig. 4", "All Fig. 4 real-data estimates/CIs/regret and synthetic endpoint/regret values match sources; real max 0.773% and synthetic max 5.75%",
        "R20C_P6B1_PAIR_AUDIT.csv; FIG3_SYNTHETIC_REVERSALS_REGRET.csv",
        f"real_max={real_regret:.6f}%; synthetic_max={max_syn:.6f}%")

    fs1 = data["figS1"]
    fs1_ok = (
        fs1["delta_D"] == jp["delta_D"]["mean"] and
        close(fs1["delta_D_ci"][0], jp["delta_D"]["ci_low"]) and close(fs1["delta_D_ci"][1], jp["delta_D"]["ci_high"]) and
        close(fs1["delta_F1"], jp["delta_F1"]["mean"]) and
        close(fs1["delta_F1_ci"][0], jp["delta_F1"]["ci_low"]) and close(fs1["delta_F1_ci"][1], jp["delta_F1"]["ci_high"]) and
        close(fs1["delta_C1"], jp["delta_C1"]["mean"]) and
        close(fs1["minus_delta_C1"], -jp["delta_C1"]["mean"]) and
        close(fs1["minus_delta_C1_ci"][0], -jp["delta_C1"]["ci_high"]) and
        close(fs1["minus_delta_C1_ci"][1], -jp["delta_C1"]["ci_low"]) and
        close(fs1["c1_share"], jp["descriptive_signed_C1_share"])
    )
    add("F05", fs1_ok, "figures", "Supplement Fig. S1", "Supplement Fig. S1 joint three-seed delta-D/F1/C1 values and CIs match R16D; descriptive share is not causal",
        "R16D_INDEPENDENT_VERIFICATION_RECEIPT.json", "verified")

    # +0.004487 original evidence and scientific rounding ---------------
    r10_rows = read_csv(P / "icme_r10/R10_PAIRWISE_CONTRASTS.csv")
    r10_row = next(r for r in r10_rows if r["rep_a"] == "C1" and r["rep_b"] == "F1" and r["arm"] == "A"
                   and r["contrast_type"] == "N3-N9" and r["metric"] == "common_reference_nmse")
    r10_dec = read_json(P / "icme_r10/R10_SCIENTIFIC_DECISION.json")["primary_result"]
    add("M01", close(-float(r10_row["mean"]), 0.004486806557020062, 1e-12) and
        close(r10_dec["mean"], 0.004486806557020062, 1e-12) and
        close(r10_dec["ci95_t"][0], 0.0028185892579252678, 1e-12) and
        close(r10_dec["ci95_t"][1], 0.006155023856114857, 1e-12) and
        close(r10_dec["p_two_sided_t"], 7.715910927834883e-05, 1e-12) and
        r10_dec["positive_count"] == 13 and
        "I_F1_vs_C1 Arm A B360 N3-N9 common-reference NMSE" in r10_dec["contrast"],
        "evidence", "RQ1; Supplement S1", "+0.004487 equals F1-C1 in R10 primary evidence and is the Arm A B360 N3-N9 common-reference interaction",
        "R10_PAIRWISE_CONTRASTS.csv; R10_SCIENTIFIC_DECISION.json",
        f"F1-C1={-float(r10_row['mean']):.12f}; n={r10_dec['n']}")

    # citations / references ------------------------------------------------
    bib = (PAPER / "references.bib").read_text(encoding="utf-8")
    keys = re.findall(r"@\w+\{([^,]+),", bib)
    cite_keys = set()
    for m in re.finditer(r"\\cite\{([^}]*)\}", main_text):
        cite_keys.update(k.strip() for k in m.group(1).split(","))
    add("R01", len(keys) == 15 and len(set(keys)) == 15 and len(cite_keys) == 15 and all(k in keys for k in cite_keys) and
        all(f"[{i}]" in main_pt for i in range(1, 16)) and "??" not in main_pt and "??" not in supp_pt,
        "citations", "main references", "All 15 bibliography entries are unique, cited, rendered, and all cross-references resolve",
        "references.bib; main.pdf; supplement.pdf", f"bib={len(keys)}; cited={len(cite_keys)}")

    add("R02", all(x in main_n for x in ["Supplement Fig.~S1", "Supplement~S1", "Supplement~S11", "Supplement~S12"]) and
        "Supplement Fig. S1" in main_pn and "Fig. S1" in supp_pn,
        "cross-references", "main and supplement", "New Supplement Fig. S1 and existing supplement pointers resolve and appear in rendered PDFs",
        "main.tex; supplement.tex; PDF text", "verified")

    # official template / PDF checks ---------------------------------------
    def pdf_stats(path: pathlib.Path):
        info = run(["pdfinfo", str(path)]).stdout
        pages = int(re.search(r"Pages:\s+(\d+)", info).group(1))
        size = re.search(r"Page size:\s+(.*)", info).group(1).strip()
        fonts = run(["pdffonts", str(path)]).stdout
        frows = [ln for ln in fonts.splitlines()[2:] if ln.strip()]
        embedded = all(("yes" in ln.split()) for ln in frows)
        type3 = sum(1 for ln in frows if "Type 3" in ln)
        raster = len([ln for ln in run(["pdfimages", "-list", str(path)]).stdout.splitlines()[2:] if ln.strip()])
        text = run(["pdftotext", str(path), "-"]).stdout
        return {"pages": pages, "size": size, "font_rows": len(frows), "fonts_embedded": embedded,
                "type3": type3, "raster": raster, "text": text, "info": info}

    sm, ss = pdf_stats(main_pdf), pdf_stats(supp_pdf)
    anon_hits = [x for x in ["Mingyang Jiang", "Vanderbilt", "0oJimmy", "github.com", "/panfs/"]
                 if x.lower() in (sm["text"] + "\n" + ss["text"]).lower()]
    add("L01", sm["pages"] == 6 and ss["pages"] == 9 and "612 x 792" in sm["size"] and "612 x 792" in ss["size"] and
        sm["fonts_embedded"] and ss["fonts_embedded"] and sm["type3"] == 0 and ss["type3"] == 0 and
        sm["raster"] == 0 and ss["raster"] == 0 and not anon_hits and
        "Author names and affiliations withheld for review" in sm["text"] and "Anonymous" in ss["text"],
        "layout", "delivered PDFs", "Delivered PDFs are 6/9 pages, US Letter, embedded fonts, zero Type 3/raster, anonymous metadata/text",
        "pdfinfo/pdffonts/pdfimages/pdftotext", f"main={sm['pages']}p/{sm['raster']}r; supp={ss['pages']}p/{ss['raster']}r; anon_hits={anon_hits}")

    # clean official build and ZIP build -----------------------------------
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="r23b_verify_"))
    try:
        build = tmp / "workspace_build"
        build.mkdir()
        for fn in ["main.tex", "supplement.tex", "references.bib", "IEEEtran.bst", "IEEEtran.cls"]:
            shutil.copy2(PAPER / fn, build / fn)
        with zipfile.ZipFile(TEMPLATE) as zf:
            (build / "ieeeconf.cls").write_bytes(zf.read("ieeeconf.cls"))
        (build / "figures").mkdir()
        for stem in ["fig1_questions_r23b", "fig2_allocation_evidence_r23b", "fig3_energy_alignment_r23b",
                     "fig4_useful_disagreement_r23b", "figS1_delta_d_comparator_r23b"]:
            shutil.copy2(PAPER / "figures" / f"{stem}.pdf", build / "figures" / f"{stem}.pdf")
        for cmd in [["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                    ["bibtex", "main"],
                    ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                    ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                    ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "supplement.tex"],
                    ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "supplement.tex"],
                    ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "supplement.tex"]]:
            r = run(cmd, cwd=build)
            if r.returncode != 0:
                raise RuntimeError(f"build failed {cmd}: {r.stdout[-500:]} {r.stderr[-500:]}")
        bm = run(["pdftotext", str(build / "main.pdf"), "-"]).stdout
        bs = run(["pdftotext", str(build / "supplement.pdf"), "-"]).stdout
        logs = (build / "main.log").read_text(errors="ignore") + "\n" + (build / "supplement.log").read_text(errors="ignore")
        hard_issues = [ln for ln in logs.splitlines() if re.search(r"Overfull|Undefined|LaTeX Warning|Package .* Warning|! ", ln)]
        add("L02", bm.split() == sm["text"].split() and bs.split() == ss["text"].split() and not hard_issues and
            len(run(["pdftotext", str(build / "main.pdf"), "-"]).stdout.split()) == 5163,
            "build", "clean official-template build", "Clean build from workspace sources uses official ieeeconf.cls, yields 6/9 pages with matching text and no hard LaTeX warnings/overfull/undefined errors",
            "pdflatex/bibtex build", f"hard_issues={len(hard_issues)}")

        zipdir = tmp / "zip"
        with zipfile.ZipFile(ZIP) as zf:
            names = sorted(zf.namelist())
            zf.extractall(zipdir)
        expected = sorted(["main.tex", "supplement.tex", "references.bib", "IEEEtran.bst", "IEEEtran.cls",
                           "ieeeconf.cls", "figures/fig1_questions_r23b.pdf",
                           "figures/fig2_allocation_evidence_r23b.pdf", "figures/fig3_energy_alignment_r23b.pdf",
                           "figures/fig4_useful_disagreement_r23b.pdf", "figures/figS1_delta_d_comparator_r23b.pdf"])
        for cmd in [["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                    ["bibtex", "main"],
                    ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                    ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                    ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "supplement.tex"],
                    ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "supplement.tex"],
                    ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "supplement.tex"]]:
            r = run(cmd, cwd=zipdir)
            if r.returncode != 0:
                raise RuntimeError(f"zip build failed {cmd}: {r.stdout[-500:]}")
        zm = run(["pdftotext", str(zipdir / "main.pdf"), "-"]).stdout
        zs = run(["pdftotext", str(zipdir / "supplement.pdf"), "-"]).stdout
        zp = (run(["pdfinfo", str(zipdir / "main.pdf")]).stdout, run(["pdfinfo", str(zipdir / "supplement.pdf")]).stdout)
        add("L03", names == expected and zm.split() == sm["text"].split() and zs.split() == ss["text"].split() and
            "Pages:           6" in zp[0] and "Pages:           9" in zp[1],
            "package", "overleaf_icme2027_r23b.zip", "ZIP contains the 11 expected files and independently clean-compiles to matching 6/9-page PDFs",
            "ZIP manifest + clean unzip build", f"files={len(names)}; text_match=True")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # preservation and layout anchors --------------------------------------
    old_changed = run(["git", "diff", "--name-only", BASE, "--",
                       "pilot/transfer/icme_r10", "pilot/transfer/icme_r16a", "pilot/transfer/icme_r16cr",
                       "pilot/transfer/icme_r16d", "pilot/transfer/icme_r19b0", "pilot/transfer/icme_r20c",
                       "pilot/transfer/icme_r22", "pilot/transfer/icme_r23a",
                       "paper/icme2027/figures/fig1_mechanism.pdf",
                       "paper/icme2027/figures/fig2_stability_vs_design.pdf",
                       "paper/icme2027/figures/fig3_temporal_and_delta_d.pdf",
                       "paper/icme2027/figures/fig4_synthetic_reversals.pdf",
                       "paper/icme2027/render_r21b_figures.py"], cwd=WT).stdout.strip()
    legacy = run(["git", "diff", "--name-only", BASE, "--", "paper/icme2027/render_r19a_figures.py"], cwd=WT).stdout.strip()
    add("L04", old_changed == "" and legacy == "paper/icme2027/render_r19a_figures.py",
        "preservation", "repository", "Old R22/R23A evidence and old figure assets are untouched; legacy render_r19a_figures.py user edit is preserved",
        "git diff against base HEAD", f"old_changed={old_changed!r}; legacy={legacy!r}")

    p5 = run(["pdftotext", "-f", "5", "-l", "5", str(main_pdf), "-"]).stdout
    p6 = run(["pdftotext", "-f", "6", "-l", "6", str(main_pdf), "-"]).stdout
    add("L05", all(x in p5 for x in ["Fig. 3", "Fig. 4"]) and
        all(x in p6 for x in ["6. Discussion and Conclusion", "Limitations.", "scanner cost.",
                              "Generative AI Use Disclosure", "References"]) and "??" not in p5 + p6,
        "layout", "main pages 5-6", "Page 5 contains Figs. 3-4 and RQ3; page 6 contains complete Discussion/Limitations, disclosure, and references",
        "pdftotext pages 5-6", "page anchors present")

    # final figure asset presence and grayscale/contact-sheet QA
    assets_ok = all((PAPER / "figures" / f"{stem}.{ext}").exists()
                    for stem in ["fig1_questions_r23b", "fig2_allocation_evidence_r23b",
                                 "fig3_energy_alignment_r23b", "fig4_useful_disagreement_r23b",
                                 "figS1_delta_d_comparator_r23b"] for ext in ["pdf", "svg", "png"])
    add("L06", assets_ok and (PAPER / "R23B_BEFORE_AFTER_CONTACT_SHEET.png").exists() and
        (HERE / "R23B_GRAYSCALE_CHECK.png").exists(),
        "visual", "figure assets and QA sheets", "All five R23B vector/PNG figure assets, before/after contact sheet, and grayscale check exist",
        "filesystem", "present")

    n_fail = sum(1 for c in checks if c["status"] == "FAIL")
    receipt = {
        "stage": "ICME-R23B", "status": "PASS" if n_fail == 0 else "FAIL",
        "n_pass": len(checks) - n_fail, "n_fail": n_fail, "n_checks": len(checks),
        "base_head": BASE, "delivered_pdf_sha256": {
            "main": sha(main_pdf), "supplement": sha(supp_pdf), "zip": sha(ZIP),
        },
        "checks": checks,
    }
    (HERE / "R23B_INDEPENDENT_VERIFICATION.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    with open(HERE / "R23B_CLAIM_EVIDENCE_LEDGER.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["claim_id", "section", "manuscript_location", "claim_text",
                                           "source_artifact", "verified_value", "status"])
        w.writeheader()
        w.writerows(ledger)
    print(json.dumps({"status": receipt["status"], "n_pass": receipt["n_pass"],
                      "n_fail": n_fail, "n_checks": len(checks),
                      "failed": [c for c in checks if c["status"] == "FAIL"]}, indent=2))
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
